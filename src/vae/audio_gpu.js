// @ts-check
import {initWebGPU} from '../webgpu/device.js';
import {VideoGPU} from './video_gpu.js';

export function checkAudio({shape,data}, channels) {
  const [batch,c,t]=shape.length===2?[1,...shape]:shape;
  if (![2,3].includes(shape.length) || c!==channels || !Number.isSafeInteger(batch) || batch<1 ||
      !Number.isSafeInteger(t) || t<1 || data.length!==batch*c*t) throw RangeError('Invalid audio shape');
  return [batch,t];
}

// All convolutions use dim 0 as the independent row, including [in,out,k] transpose weights.
function fold(values, rows, gains, gain, out=new Float32Array(values.length)) {
  const size=values.length/rows;
  for (let r=0;r<rows;r++) {
    const start=r*size, end=start+size;
    let norm=0;
    for (let i=start;i<end;i++) norm+=values[i]*values[i];
    const factor=gains ? gains[r]/Math.sqrt(norm) : gain/(Math.sqrt(norm)+1e-4*Math.sqrt(size));
    for (let i=start;i<end;i++) out[i]=values[i]*factor;
  }
  return out;
}

class AudioGPU extends VideoGPU {
  constructor(device, {weights,seed=42,half=false,workBudget,signal}) {
    super(device,weights,half);
    this.seed=seed;
    this.signal=signal;
    this.workBudget=workBudget??(weights?2e9:64e6);
    // Keep BigVGAN/MMAudio convTile above 1-workgroup serialization after transient stalls.
    if(this.workBudget>=512e6) this.minWorkBudget=Math.min(this.workBudget,256e6);
  }

  values(key, size, scale=0) {
    if (!this.weights) {
      // Derive each tiny tensor independently of encode/decode order.
      let s=this.seed;
      for (const ch of key) s=Math.imul(s^ch.charCodeAt(0),16777619);
      return Float32Array.from({length:size},()=>{
        s=(Math.imul(s,1664525)+1013904223)>>>0;
        return (s/2147483648-1)*scale;
      });
    }
    const v=this.weights[key]?.data??this.weights[key];
    if (v?.length!==size) throw Error('Missing or incompatible audio weight '+key);
    return v;
  }

  param(key,size,scale=0) {
    if (!this.cache.has(key)) this.cache.set(key,this.put(this.values(key,size,scale)));
    return this.cache.get(key);
  }

  putMp(values,rows,gain) {
    // Keep the FP32 rounding step before conversion to half precision.
    if (this.Type!==Float32Array) return this.put(fold(values,rows,null,gain));
    // Fold directly into the upload mapping, excluding arena alignment padding.
    const buf=this.arena.alloc(values.length*4,undefined,true);
    try {
      fold(values,rows,null,gain,new Float32Array(buf.getMappedRange(),0,values.length));
    } finally { buf.unmap(); }
    return buf;
  }

  async conv(input,name,ic,oc,t,k,{stride=1,dilation=1,mp=false,gain=1,bias=!mp}={}) {
    const key=name+'.weight', size=ic*oc*k;
    if (!this.cache.has(key)) {
      let buffer;
      if (mp) buffer=this.putMp(this.values(key,size,1),oc,gain);
      else if (!this.weights || this.weights[key]) buffer=this.put(this.values(key,size,1/Math.sqrt(ic*k)));
      else {
        const rows=stride===1?oc:ic, prefix=name+'.parametrizations.weight.original';
        buffer=this.put(fold(this.values(prefix+'1',size),rows,this.values(prefix+'0',rows),1));
      }
      this.cache.set(key,buffer);
    }
    const n=oc*t*stride, out=this.alloc(n);
    const inputs=[input,this.cache.get(key),bias?this.param(name+'.bias',oc,0.02):null];
    const args=[t,ic,oc,k,dilation,stride,+bias];
    if (oc>=16 && ic>=16 && t>=32 && k%stride===0) {
      // Each phase has the same reduction length and contiguous input times.
      const tiles=Math.ceil(t/64)*Math.ceil(oc/32)*stride;
      await this.run('convTile',tiles*64,args,inputs,out,64*ic*k/stride);
    } else await this.run('conv',n,args,inputs,out,ic*k*2);
    return out;
  }

  async point(mode,n,...inputs) {
    const out=this.alloc(n);
    await this.run('point',n,[mode],inputs,out,4);
    return out;
  }
}

export class AudioModel {
  constructor(options) {
    if (!options.tiny && !options.weights) throw Error('Audio weights required');
    this.options=options;
    this.maxSubmitWallMs=0;
  }

  async execute(names,forward) {
    if (this.busy || !this.options) throw Error('Audio model busy or destroyed');
    this.busy=true;
    try {
      if (!this.gpu) {
        if (!this.options.device) this.context=await initWebGPU();
        this.gpu=new AudioGPU(this.options.device??this.context.device,this.options);
        await this.gpu.init('audio_ops',['conv','convTile','point',...names]);
      }
      const result=await forward(this.gpu);
      this.maxSubmitWallMs=this.gpu.maxSubmitWallMs;
      return result;
    } catch (e) {
      this.destroy();
      throw e;
    } finally { this.busy=false; }
  }

  destroy() {
    this.gpu?.destroy();
    this.context?.destroy();
    this.gpu=this.context=this.options=null;
  }
}
