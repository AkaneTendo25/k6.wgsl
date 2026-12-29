// @ts-check
import { transform } from './text_transformer.js';

export class ClipLEncoder {
  constructor(options) {
    this.options={heads:12,headDim:64,layers:12,intermediateSize:3072,eps:1e-5,...options};
  }

  async encode(inputIds,{batchSize:B=1,attentionMask}={}) {
    const ids=Uint32Array.from(inputIds);
    const result=await transform(this.options,ids,attentionMask,B,true);
    const {data,shape:[,L,h]}=result;
    const pooled=new Float32Array(B*h);
    const lastHiddenState=Array.from({length:B},(_,b)=>{
      let best=b*L;
      for (let j=best+1;j<(b+1)*L;j++) if (ids[j]>ids[best]) best=j;
      pooled.set(data.subarray(best*h,(best+1)*h),b*h);
      return Array.from({length:L},(_,i)=>data.subarray((b*L+i)*h,(b*L+i+1)*h));
    });
    return {...result,pooled,lastHiddenState};
  }
}
