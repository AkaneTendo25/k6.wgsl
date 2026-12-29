// @ts-check
import { VideoGPU, checkVideo } from './video_gpu.js';

/** Standard madebyollin/taehv decoder. Input and output use NTCHW. */
export class TaehvDecoder {
  constructor({device, weights, signal, workBudget=8e9, widths=[256,128,64,64], latentChannels=16,
               timeUpscale=[false,true,true], spaceUpscale=[true,true,true],
               half=widths[0]===256 && device.features.has('shader-f16')}) {
    this.gpu = new VideoGPU(device,weights,half);
    this.gpu.signal=signal;
    if (widths[0] >= 256) this.gpu.workBudget = workBudget;
    this.widths = widths;
    this.latentChannels = latentChannels;
    this.time = timeUpscale;
    this.space = spaceUpscale;
    this.framesToTrim = 2 ** timeUpscale.filter(Boolean).length - 1;
  }
  get maxSubmitWallMs() { return this.gpu.maxSubmitWallMs; }
  destroy() { this.gpu.destroy(); }

  async decode(z,{stream=this.widths[0]===256}={}) {
    checkVideo(z,this.latentChannels);
    const g=this.gpu;
    this.ready ??= g.init('taehv_ops',['conv']);
    await this.ready;
    if (!stream||z.shape[1]===1) return this.chunk(z,null,this.framesToTrim);

    // Bound the live feature maps independently of the length of the clip.
    const [n,t,c,h,w]=z.shape, size=c*h*w;
    const scale=2 ** this.space.filter(Boolean).length;
    const shape=[n,(t-1)*(this.framesToTrim+1)+1,3,h*scale,w*scale];
    const data=new Float32Array(shape.reduce((a,b)=>a*b));
    let pos=0;
    for (let batch=0;batch<n;batch++) {
      const history=new Map();
      for (let i=0;i<t;i++) {
        const start=(batch*t+i)*size;
        const frame={shape:[1,1,c,h,w],data:z.data.subarray(start,start+size)};
        const chunk=await this.chunk(frame,history,i===0?this.framesToTrim:0);
        data.set(chunk.data,pos);
        pos+=chunk.data.length;
      }
      g.release(...history.values());
    }
    return {shape,data};
  }

  async chunk(z,history,trim) {
    const g=this.gpu;
    if (g.destroyed) throw Error('VideoGPU destroyed');
    let [n,t,c,h,w]=z.shape;
    let x=g.put(z.data);
    async function conv(index,out,{past=false,bias=true,clamp=false,skip=null,relu=false,
                                   final=false,grow=0,scale=1,keep=false}={}) {
      const key='decoder.'+index;
      const k=grow ? 1 : 3;
      const cost=k*k*c*(past?2:1);
      const weight=g.weight(key+'.weight',cost*out,!!grow);
      const offset=bias ? g.weight(key+'.bias',out) : null;
      const previous=past && history?.get(index);
      const flags=+past+2*(+bias)+4*(+clamp)+8*(+!!skip)+16*(+relu)+32*(+final)+64*(+!!previous);
      const size=n*t*out*h*w*scale*scale;
      const y=g.alloc(size);
      const lanes=out%4===0?4:1;
      await g.run('conv',size/(scale*scale*lanes),[t,c,h,w,out,k,scale,flags],
        [x,weight,offset,previous||skip],y,cost*lanes);
      if (!keep) g.release(x);
      if (previous) g.release(previous);
      if (past && history) history.set(index,x);
      if (skip && !history) g.release(skip);
      x=y;
      c=out/(grow||1);
      t*=grow||1;
      h*=scale;
      w*=scale;
    }
    await conv(1,this.widths[0],{clamp:true,relu:true});
    for (let stage=0;stage<3;stage++) {
      const base=3+stage*6;
      for (let j=base;j<base+3;j++) {
        const skip=x;
        await conv(j+'.conv.0',c,{past:true,relu:true,keep:true});
        await conv(j+'.conv.2',c,{relu:true});
        await conv(j+'.conv.4',c,{skip,relu:true});
      }
      const grow=this.time[stage]?2:1;
      await conv((base+4)+'.conv',c*grow,{bias:false,grow,scale:this.space[stage]?2:1});
      await conv(base+5,this.widths[stage+1],{bias:false,relu:stage===2});
    }
    await conv(22,3,{final:true});
    const frame=c*h*w, count=t-trim;
    const raw=await g.read(x,n*t*frame);
    const data=new Float32Array(n*count*frame);
    for (let i=0;i<n;i++)
      data.set(raw.subarray((i*t+trim)*frame,(i+1)*t*frame),i*count*frame);
    return {shape:[n,count,c,h,w],data};
  }
}
