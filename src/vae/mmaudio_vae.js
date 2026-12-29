// @ts-check
import {AudioModel,checkAudio} from './audio_gpu.js';
import {DATA_MEAN_128D,DATA_STD_128D} from '../io/audio_io.js';

const kernels=['normalizeChannels','logits','softmax','attend'];
const mp={mp:true};

async function normalize(g,x,c,t,parts=1,heads=1) {
  const out=g.alloc(c*t*parts);
  await g.run('normalizeChannels',heads*t*parts,[t,c/heads,parts],[x],out,c/heads*4);
  g.release(x);
  return out;
}

async function residual(g,x,name,ic,oc,t) {
  x=await normalize(g,x,ic,t);
  const a=await g.point(0,ic*t,x);
  const h=await g.conv(a,name+'.conv1',ic,oc,t,3,mp);
  g.release(a);
  const b=await g.point(0,oc*t,h);
  g.release(h);
  const y=await g.conv(b,name+'.conv2',oc,oc,t,3,mp);
  g.release(b);
  if (ic!==oc) {
    const skip=await g.conv(x,name+'.nin_shortcut',ic,oc,t,1,mp);
    g.release(x);
    x=skip;
  }
  const out=await g.point(1,oc*t,x,y);
  g.release(x,y);
  return out;
}

async function attention(g,x,name,c,t,heads) {
  const packed=await g.conv(x,name+'.qkv',c,3*c,t,1,mp);
  // [1,H,D,3,T] stays interleaved, including V, throughout SDPA.
  const d=c/heads, qkv=await normalize(g,packed,c,t,3,heads);
  const scores=g.alloc(heads*t*t,4), h=g.alloc(c*t);
  await g.run('logits',heads*t*t,[t,d],[qkv],h,2*d,scores);
  await g.run('softmax',heads*t,[t],[],h,6*t,scores);
  await g.run('attend',c*t,[t,d],[qkv],h,2*t,scores);
  g.release(scores,qkv);
  const y=await g.conv(h,name+'.proj_out',c,c,t,1,mp);
  g.release(h);
  const out=await g.point(1,c*t,x,y);
  g.release(x,y);
  return out;
}

async function network(g,input,{dim,heads},t,encode) {
  const root=encode?'encoder':'decoder';
  let c=encode?128:40, x=g.put(input);
  async function conv(name,oc,k=3,gain=1) {
    const y=await g.conv(x,root+'.'+name,c,oc,t,k,{mp:true,gain});
    g.release(x);
    x=y;
    c=oc;
  }
  async function point(mode) {
    const y=await g.point(mode,c*t,x);
    g.release(x);
    x=y;
  }
  async function levels() {
    for (const i of encode?[0,1,2]:[2,1,0]) {
      const prefix=(encode?'down.':'up.')+i, oc=dim*(1<<i);
      for (let j=0;j<(encode?2:3);j++) {
        x=await residual(g,x,root+'.'+prefix+'.block.'+j,c,oc,t);
        c=oc;
        await point(2);
      }
      if (encode && i===0) {
        await conv(prefix+'.downsample.conv1',c,1);
        t/=2;
        await point(3);
        await conv(prefix+'.downsample.conv2',c,1);
      } else if (!encode && i===1) {
        t*=2;
        await point(4);
        await conv(prefix+'.upsample.conv',c);
      }
    }
  }
  await conv('conv_in',encode?dim:4*dim);
  if (encode) await levels();
  x=await residual(g,x,root+'.mid.block_1',c,c,t);
  x=await attention(g,x,root+'.mid.attn_1',c,t,heads);
  x=await residual(g,x,root+'.mid.block_2',c,c,t);
  await point(2);
  if (!encode) await levels();
  await point(0);
  await conv('conv_out',encode?80:128,3,1+g.values(root+'.learnable_gain',1)[0]);
  return g.read(x,c*t);
}

function transform(g,data,t,inverse) {
  const mean=g.weights?.data_mean ? g.values('data_mean',128) : DATA_MEAN_128D;
  const std=g.weights?.data_std ? g.values('data_std',128) : DATA_STD_128D;
  return Float32Array.from(data,(v,i)=>{
    const c=Math.floor(i/t);
    return inverse?v*std[c]+mean[c]:(v-mean[c])/std[c];
  });
}

/** Input/output mel [B,128,T], DiT latents [B,T/2,40]. */
export class MMAudioVAE extends AudioModel {
  constructor(options) {
    if (options.weights?.['vae.data_mean'] || options.weights?.['vae.decoder.conv_in.weight']) {
      const weights=Object.fromEntries(Object.entries(options.weights)
        .filter(([k])=>k.startsWith('vae.')).map(([k,v])=>[k.slice(4),v]));
      options={...options,weights};
    }
    super(options);
    const {config={},encodeOnly,decodeOnly}=options;
    if (encodeOnly && decodeOnly) throw RangeError('Conflicting VAE stages');
    this.encodeOnly=encodeOnly;
    this.decodeOnly=decodeOnly;
    this.dim=options.hiddenDim??config.hiddenDim??config.hidden_dim
      ??options.weights?.['encoder.conv_in.weight']?.shape?.[0]
      ??options.weights?.['decoder.conv_out.weight']?.shape?.[1]
      ??(options.weights?.['decoder.conv_in.weight']?.shape?.[0]/4 || (options.tiny?8:512));
    this.heads=config.numHeads??config.num_heads??1;
    this.scalingFactor=options.scalingFactor??config.scaling_factor??0.5302;
    if (![this.dim,this.heads].every(v=>Number.isSafeInteger(v)&&v>0) ||
        4*this.dim%this.heads || !Number.isFinite(this.scalingFactor) || this.scalingFactor<=0)
      throw RangeError('Invalid MMAudioVAE configuration');
  }

  async encode(mel,{normalize=true}={}) {
    if (this.decodeOnly) throw Error('Decoder-only MMAudioVAE');
    const [batch,t]=checkAudio(mel,128);
    if (t%2) throw RangeError('Expected even mel length');
    const a=t/2, mean=new Float32Array(batch*a*40), logvar=new Float32Array(mean.length);
    return this.execute(kernels,async g=>{
      for (let b=0;b<batch;b++) {
        const input=mel.data.subarray(b*t*128,(b+1)*t*128);
        const stats=await network(g,normalize?transform(g,input,t,false):input,this,t,true);
        for (let j=0;j<a;j++) for (let c=0;c<40;c++) {
          const i=(b*a+j)*40+c;
          mean[i]=stats[c*a+j];
          logvar[i]=Math.max(-30,Math.min(20,stats[(40+c)*a+j]));
        }
      }
      return {shape:[batch,a,40],data:mean.map(v=>v*this.scalingFactor),mean,logvar};
    });
  }

  async decode({shape,data:latent},{unnormalize=true}={}) {
    if (this.encodeOnly) throw Error('Encoder-only MMAudioVAE');
    const [batch,a,c]=shape;
    if (shape.length!==3) throw RangeError('Expected BTC latent');
    checkAudio({shape:[batch,c,a],data:latent},40);
    const t=2*a, data=new Float32Array(batch*128*t);
    return this.execute(kernels,async g=>{
      for (let b=0;b<batch;b++) {
        const z=new Float32Array(40*a);
        for (let j=0;j<a;j++) for (let k=0;k<40;k++)
          z[k*a+j]=latent[(b*a+j)*40+k]/this.scalingFactor;
        const mel=await network(g,z,this,a,false);
        data.set(unnormalize?transform(g,mel,t,true):mel,b*128*t);
      }
      return {shape:[batch,128,t],data};
    });
  }
}
