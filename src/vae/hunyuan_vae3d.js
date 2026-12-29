// @ts-check
import { VideoGPU, volume, checkVideo } from './video_gpu.js';

// Tiles and strides in pixels. Each spatial span ends on the last pixel.
// The widest feature map is the 256-channel output of the last upsampler.
export function hqTiles(device) {
  const bytes=device.features.has('shader-f16')?2:4;
  const limit=Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,2**31);
  for (const [tile,stride] of [
    [[13,384,352],[12,384,288]],
    [[17,224,352],[16,160,288]],
    [[17,384,160],[16,384,120]],
    [[9,224,256],[4,160,192]],
    [[17,144,160],[16,120,120]],
    [[5,144,352],[4,120,288]],
    [[5,384,64],[4,384,48]],
  ]) {
    if (volume(tile)*256*bytes<=limit) return {tile,stride};
  }
  throw RangeError('Insufficient storage for HQ decode');
}

// OITHW -> THWIO. Consecutive lanes load adjacent output channels.
function packConv(values,C,O,K,Type) {
  const result=new Type(values.length);
  // Keep a small strip of destination rows hot across output channels.
  for(let start=0;start<C;start+=8) {
    const end=Math.min(C,start+8);
    for(let o=0;o<O;o++) for(let c=start;c<end;c++) {
      const src=(o*C+c)*K;
      for(let k=0,dst=c*O+o;k<K;k++,dst+=C*O) result[dst]=values[src+k];
    }
  }
  return result;
}

const SCALE = 0.476986;

// Host-side tiling operates on dense NTCHW, one batch element at a time.
function slice(x, axis, start, count) {
  const shape=x.shape.slice();
  const width=shape[axis];
  shape[axis]=Math.min(count,width-start);
  const inner=volume(shape.slice(axis+1));
  const size=shape[axis]*inner;
  if(!start&&shape[axis]===width) return x;
  if(axis===0||(axis===1&&shape[0]===1)) {
    const pos=start*inner;
    return {shape,data:x.data.subarray(pos,pos+size)};
  }
  const data=new Float32Array(volume(shape));
  for (let i=0;i*size<data.length;i++) {
    const pos=(i*width+start)*inner;
    data.set(x.data.subarray(pos,pos+size),i*size);
  }
  return {shape,data};
}

function join(parts,axis) {
  if(parts.length===1) return parts[0];
  const shape=parts[0].shape.slice();
  shape[axis]=parts.reduce((s,x)=>s+x.shape[axis],0);
  const data=new Float32Array(volume(shape));
  const outer=volume(shape.slice(0,axis));
  let pos=0;
  for (let i=0;i<outer;i++) for (const x of parts) {
    const size=x.data.length/outer;
    data.set(x.data.subarray(i*size,(i+1)*size),pos);
    pos+=size;
  }
  return {shape,data};
}

function blend(a,b,axis,extent) {
  const A=a.shape[axis], B=b.shape[axis];
  const n=Math.min(extent,A,B);
  const inner=volume(b.shape.slice(axis+1));
  const outer=volume(b.shape.slice(0,axis));
  for (let j=0;j<outer;j++) for (let i=0;i<n;i++) {
    const weight=i/n, from=(j*A+A-n+i)*inner, to=(j*B+i)*inner;
    for (let k=0;k<inner;k++)
      b.data[to+k]=a.data[from+k]*(1-weight)+b.data[to+k]*weight;
  }
}

async function tiled(input,decode,tile,stride,run) {
  if (!tile) return run(input);
  const [ft,h,w]=tile, [fs,hs,ws]=stride;
  if (![ft-1,fs,h,w,hs,ws].every((v,i)=>Number.isInteger(v)&&v>0&&v%(i<2?4:8)===0)
      || fs>=ft || hs>h || ws>w) throw RangeError('Invalid tile or stride');
  const a=decode?8:1, b=decode?1:8, t=decode?4:1, u=decode?1:4;
  async function spatial(x) {
    const H=x.shape[3],W=x.shape[4];
    if (H<=h/a && W<=w/a) return run(x);
    // Like tiled_encode / tiled_decode, visit only complete spatial windows.
    const th=Math.min(h/a,H), tw=Math.min(w/a,W);
    const rows=[];
    let above=[];
    for (let y=0;y+th<=H;y+=hs/a) {
      const strip=slice(x,3,y,th), row=[], parts=[];
      for (let j=0;j+tw<=W;j+=ws/a) {
        const part=await run(slice(strip,4,j,tw));
        if (y) blend(above[row.length],part,3,(h-hs)/b);
        if (j) blend(row.at(-1),part,4,(w-ws)/b);
        row.push(part);
        const cut=y+hs/a+th<=H ? slice(part,3,0,hs/b) : part;
        parts.push(j+ws/a+tw<=W ? slice(cut,4,0,ws/b) : cut);
      }
      rows.push(join(parts,4));
      above=row;
    }
    return join(rows,3);
  }
  const span=(ft-1)/t, step=fs/t;
  if (input.shape[1]<=span+1) return spatial(input);
  const parts=[];
  let previous;
  // A one-step decode window at the final latent contains only the shared
  // frame. Dropping it would leave an empty part.
  const length=input.shape[1];
  const hasWindow=i=>i+span<=length && (!decode || i+1<length);
  for (let i=0;hasWindow(i);i+=step) {
    let part=await spatial(slice(input,1,i,span+1));
    if (i) {
      part=slice(part,1,1,part.shape[1]-1);
      blend(previous,part,1,(ft-1-fs)/u);
    }
    previous=part;
    const limit=!i ? fs/u+1 : hasWindow(i+step) ? fs/u : (ft-1)/u;
    parts.push(slice(part,1,0,limit));
  }
  return join(parts,1);
}

/** HunyuanVideo state_dict keys, dense NTCHW tensors and scaled DiT latents.
 * Pass tile:null to disable tiling. Tile and stride are in pixel units. */
export class HunyuanVae3D {
  constructor({device,weights,channels=[128,256,512,512],numGroups=32,layers=2,
               signal,onTile,latentChannels=16,tile=[9,128,128],stride=[4,96,96],
               encodeOnly=false,decodeOnly=false,half=channels[0]===128 && device.features.has('shader-f16')}) {
    if (channels.length!==4 || channels.some(c=>c%numGroups) || (encodeOnly&&decodeOnly))
      throw RangeError('Invalid Hunyuan configuration');
    Object.assign(this,{signal,onTile,channels,numGroups,layers,latentChannels,tile,stride,encodeOnly,decodeOnly});
    this.gpu=new VideoGPU(device,weights,half);
    this.gpu.signal=signal;
    // A full GEMM workgroup computes 128*128 outputs per 64 dispatch units.
    // ~18 ms at 10 TFLOP/s. Charge scalar fallbacks more per MAC.
    // Leave room for weight uploads and activation clears on the first tile.
    if (channels[0]>=128) {
      this.gpu.workBudget=half?9e10:6e10;
      // A 128x128x(512*27) GEMM group alone costs 226M units.
      // Avoid serializing a full tile into one fence per group after a stall.
      this.gpu.minWorkBudget=half?4e9:2e9;
    }
  }
  get maxSubmitWallMs() { return this.gpu.maxSubmitWallMs; }
  destroy() { this.gpu.destroy(); }

  async encode(video,{eps,sample=true}={}) {
    const stats=await this.process(video,false);
    const mean=slice(stats,2,0,this.latentChannels);
    const logvar=slice(stats,2,this.latentChannels,this.latentChannels);
    const noise=eps?.data ?? eps;
    if (noise && (noise.length!==mean.data.length || (eps.shape && String(eps.shape)!==String(mean.shape))))
      throw RangeError('Posterior noise shape');
    const data=new Float32Array(mean.data.length);
    for (let i=0;i<data.length;i++) {
      const v=logvar.data[i]=Math.max(-30,Math.min(20,logvar.data[i]));
      if (!noise && !sample) { data[i]=mean.data[i]*SCALE; continue; }
      const e=noise ? noise[i] : Math.sqrt(-2*Math.log(1-Math.random()))*Math.cos(2*Math.PI*Math.random());
      data[i]=(mean.data[i]+Math.exp(v/2)*e)*SCALE;
    }
    return {mean,logvar,latent:{shape:mean.shape,data}};
  }

  async decode(z,{raw=false}={}) {
    const rgb=await this.process(z,true);
    if (!raw) for (let i=0;i<rgb.data.length;i++) rgb.data[i]=Math.max(-1,Math.min(1,rgb.data[i]));
    return rgb;
  }

  async process(input,decode) {
    if (decode ? this.encodeOnly : this.decodeOnly) throw Error('VAE direction not loaded');
    checkVideo(input,decode?this.latentChannels:3);
    this.ready ??= this.gpu.init('conv3d_vae',['conv','rgb',
      'gemm',
      'moments','stats','normalize','norm','dotProduct','softmax','attend','qk','pv']);
    await this.ready;
    if (this.gpu.destroyed) throw Error('VideoGPU destroyed');
    const batches=[];
    for (let i=0;i<input.shape[0];i++)
      batches.push(await tiled(slice(input,0,i,1),decode,this.tile,this.stride,x=>{
        this.signal?.throwIfAborted();
        this.onTile?.();
        return this.network(x,decode);
      }));
    return join(batches,0);
  }

  async network(input,decode) {
    const {gpu:g,numGroups,channels,layers,latentChannels}=this;
    const root=decode?'decoder':'encoder';
    const widths=decode?[...channels].reverse():channels;
    const [_,T,C,H,W]=input.shape;
    let x={buf:g.put(decode?input.data.map(v=>v/SCALE):input.data),t:T,c:C,h:H,w:W};

    async function conv(a,key,c,{k=3,dt=1,ds=1,ut=1,us=1,skip=null,keep=false}={}) {
      const t=Math.floor((a.t-1)*ut/dt)+1;
      const h=Math.ceil(a.h*us/ds), w=Math.ceil(a.w*us/ds);
      const n=t*c*h*w, cost=a.c*k**3;
      const buf=g.alloc(n);
      const fast=a.c%16===0 && c%128===0 && w%4===0 && g.pipelines.has('gemm');
      const weight=g.weight(key+'.weight',cost*c,false,fast?v=>packConv(v,a.c,c,k**3,g.Type):null);
      const inputs=[a.buf,weight,g.weight(key+'.bias',c),skip?.buf];
      const args=[a.c,a.h,a.w,c,h,w,k,dt,ds,ut,us,+!!skip];
      if (fast) {
        const groups=t*Math.ceil(h*w/128)*(c/128);
        await g.run('gemm',groups*64,args,inputs,buf,cost*256);
      } else if (c===3 && k===3 && w%4===0 && dt*ds*ut*us===1 && !skip) {
        await g.run('rgb',n/12,args,inputs,buf,cost*96);
      } else await g.run('conv',n,args,inputs,buf,cost*32);
      if (!keep) g.release(a.buf);
      if (skip) g.release(skip.buf);
      return {buf,t,c,h,w};
    }

    async function norm(a,key,silu=true,keep=false) {
      const {t,c,h,w}=a, n=t*c*h*w, buf=g.alloc(n);
      const chunks=Math.ceil(n/numGroups/4096);
      const args=[h*w,c,numGroups,t,+silu,chunks];
      const inputs=[a.buf,g.weight(key+'.weight',c),g.weight(key+'.bias',c)];
      if (chunks<4) {
        await g.run('norm',numGroups*64,args,inputs,buf,Math.ceil(n*3/numGroups/64));
      } else {
        const temp=g.alloc(numGroups*(chunks+2),4);
        // A second pass over centered values avoids cancellation in E[x²]-E[x]².
        for (const variance of [0,1]) {
          await g.run('moments',numGroups*chunks*64,[...args,variance],inputs,buf,4096,temp);
          await g.run('stats',numGroups*64,[...args,variance],inputs,buf,chunks,temp);
        }
        await g.run('normalize',n,args,inputs,buf,64,temp);
        g.release(temp);
      }
      if (!keep) g.release(a.buf);
      return {...a,buf};
    }

    async function residual(key,c) {
      let a=await norm(x,key+'.norm1',true,true);
      a=await conv(a,key+'.conv1.conv',c);
      a=await norm(a,key+'.norm2');
      const skip=x.c===c?x:await conv(x,key+'.conv_shortcut.conv',c,{k:1});
      x=await conv(a,key+'.conv2.conv',c,{skip});
    }

    async function mid() {
      const base=root+'.mid_block', key=base+'.attentions.0';
      const {c,t,h,w}=x, length=t*h*w, args=[h*w,c,length];
      await residual(base+'.resnets.0',c);
      const a=await norm(x,key+'.group_norm',false,true);
      const q=await conv(a,key+'.to_q',c,{k:1,keep:true});
      const k=await conv(a,key+'.to_k',c,{k:1,keep:true});
      const v=await conv(a,key+'.to_v',c,{k:1});
      const fast=c%16===0 && h*w%16===0;
      const align=fast?16:1;
      const rows=Math.min(length,align*Math.floor(Math.min(128<<20,g.device.limits.maxStorageBufferBindingSize,
        g.device.limits.maxBufferSize)/(4*length*align)));
      if (!rows) throw RangeError('Attention row too large');
      const scores=g.alloc(rows*length,4,128<<20);
      const buf=g.alloc(length*c);
      for (let first=0;first<length;first+=rows) {
        const count=Math.min(rows,length-first), params=[...args,first];
        if (fast) await g.run('qk',count*length/4,params,[q.buf,k.buf],buf,c*32,scores);
        else await g.run('dotProduct',count*length,params,[q.buf,k.buf],buf,c*16,scores);
        await g.run('softmax',count,params,[],buf,64*length,scores);
        if (fast) await g.run('pv',count*c/4,params,[v.buf],buf,length*32,scores);
        else await g.run('attend',count*c,params,[v.buf],buf,length*16,scores);
      }
      g.release(q.buf,k.buf,v.buf,scores);
      x=await conv({...x,buf},key+'.to_out.0',c,{k:1,skip:x});
      await residual(base+'.resnets.1',c);
    }

    if (decode) x=await conv(x,'post_quant_conv',latentChannels,{k:1});
    x=await conv(x,root+'.conv_in.conv',widths[0]);
    if (decode) await mid();
    const dir=decode?'up':'down';
    for (let i=0;i<4;i++) {
      const block=root+'.'+dir+'_blocks.'+i;
      for (let j=0;j<layers+(+decode);j++) await residual(block+'.resnets.'+j,widths[i]);
      if (i<3) {
        const factor=i===0?1:2;
        x=await conv(x,block+'.'+dir+'samplers.0.conv.conv',x.c,
          decode?{ut:factor,us:2}:{dt:factor,ds:2});
      }
    }
    if (!decode) await mid();
    x=await norm(x,root+'.conv_norm_out');
    x=await conv(x,root+'.conv_out.conv',decode?3:2*latentChannels);
    if (!decode) x=await conv(x,'quant_conv',x.c,{k:1});
    const shape=[1,x.t,x.c,x.h,x.w];
    const data=await g.read(x.buf,volume(shape));
    if (decode && channels[0]>=128) g.pipelineTiles=true;
    return {shape,data};
  }
}
