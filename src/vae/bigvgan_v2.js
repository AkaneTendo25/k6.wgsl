// @ts-check
import {AudioModel,checkAudio} from './audio_gpu.js';

const defaultRates=[8,4,2,2,2,2];
// Fixed FP32 kaiser_sinc_filter1d(cutoff=0.25, half_width=0.3, kernel_size=12).
const half=[0.0020289646927267313,0.009389465674757957,-0.0255434587597847,
  -0.057657383382320404,0.12857258319854736,0.44320979714393616];
const taps=new Float32Array([...half,...half.toReversed()]);

async function snake(g,x,name,c,t) {
  const up=g.alloc(2*c*t), y=g.alloc(c*t);
  const a=g.param(name+'.act.alpha',c), b=g.param(name+'.act.beta',c);
  await g.run('snakeUp',2*c*t,[t],[x,g.filter,a,b],up,24);
  await g.run('lowpass',c*t,[t],[up,g.filter],y,16);
  g.release(up);
  return y;
}

async function amp(g,input,index,c,t,k,dilations) {
  const name='resblocks.'+index;
  let x=input;
  for (const [i,dilation] of dilations.entries()) {
    const a=await snake(g,x,name+'.activations.'+(2*i),c,t);
    const h=await g.conv(a,name+'.convs1.'+i,c,c,t,k,{dilation});
    g.release(a);
    const b=await snake(g,h,name+'.activations.'+(2*i+1),c,t);
    g.release(h);
    const y=await g.conv(b,name+'.convs2.'+i,c,c,t,k);
    g.release(b);
    const sum=await g.point(5,c*t,x,y);
    if (x!==input) g.release(x);
    g.release(y);
    x=sum;
  }
  return x;
}

export class BigVGANv2 extends AudioModel {
  constructor(options) {
    super(options);
    const {config={}}=options;
    this.rates=config.upsample_rates??config.upsampleRates??defaultRates;
    this.kernels=config.upsample_kernel_sizes??config.upsampleKernelSizes??this.rates.map(s=>2*s);
    this.blocks=config.resblock_kernel_sizes??[3,7,11];
    this.dilations=config.resblock_dilation_sizes??this.blocks.map(()=>[1,3,5]);
    this.channels=options.initialChannels??config.upsample_initial_channel??config.upsampleInitialChannel
      ??options.weights?.['conv_pre.bias']?.shape?.[0]??(options.tiny?64:1536);
    const positive=n=>Number.isSafeInteger(n)&&n>0;
    if (!positive(this.channels) || this.channels%2**this.rates.length || !this.rates.length ||
        this.kernels.length!==this.rates.length ||
        this.rates.some((s,i)=>!positive(s)||s<2||!positive(this.kernels[i])||
          this.kernels[i]<s||(this.kernels[i]-s)%2) ||
        this.blocks.length!==3 || this.blocks.some(k=>!positive(k)||k%2===0) ||
        this.dilations.length!==3 || this.dilations.some(ds=>!ds.length||!ds.every(positive)))
      throw RangeError('Invalid BigVGAN-v2 upsampling or AMPBlock1 configuration');
  }

  async decode(mel) {
    const [batch,frames]=checkAudio(mel,128);
    if (batch!==1) throw RangeError('Expected one mono clip');
    return this.execute(['snakeUp','lowpass'],async g=>{
      g.filter??=g.put(taps);
      let c=this.channels;
      let t=frames;
      const input=g.put(mel.data);
      let x=await g.conv(input,'conv_pre',128,c,t,7);
      g.release(input);
      for (const [i,stride] of this.rates.entries()) {
        const up=await g.conv(x,'ups.'+i+'.0',c,c/2,t,this.kernels[i],{stride});
        g.release(x);
        c/=2;
        t*=stride;
        const branches=[];
        for (const [j,k] of this.blocks.entries())
          branches.push(await amp(g,up,3*i+j,c,t,k,this.dilations[j]));
        x=await g.point(6,c*t,...branches);
        g.release(up,...branches);
      }
      const h=await snake(g,x,'activation_post',c,t);
      g.release(x);
      const y=await g.conv(h,'conv_post',c,1,t,7,{bias:false});
      g.release(h);
      const pcm=await g.point(7,t,y);
      g.release(y);
      return g.read(pcm,t);
    });
  }
}
