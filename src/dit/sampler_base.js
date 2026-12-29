// @ts-check
import { withBlockCache } from '../webgpu/ops.js';
import { ditForward } from './forward.js';

const f=Math.fround;
export const sigma=(t,s)=>f(f(s*f(t))/f(1+f((s-1)*f(t))));

// The reference tail is immutable and rebuilt in patches() on every call.
// Remove it independently from each item (and each PiFlow grid point).
export function generated(data,o) {
  if(!o.firstFrame) return data;
  const [B,T,H,W,C]=o.videoShape;
  const frame=H*W*C,n=T*frame;
  const out=new Float32Array(B*o.config.nGrid*n);
  for(let i=0;i<B*o.config.nGrid;i++) out.set(data.subarray(i*(n+frame),i*(n+frame)+n),i*n);
  return out;
}

export async function sampleBaseCFG(o) {
  // Large CFG branches share no scratch across predictions. Release each before the next.
  return o.predict?sample(o):withBlockCache(o.config,cache=>sample({...o,cache}),o.weights,o.residency);
}

async function sample(o) {
  const {config:c,steps=c?.numSteps,shift=c?.shift,guidance=c?.guidanceWeight}=o;
  if(c?.piFlow||!Number.isInteger(steps)||steps<1||!(shift>0)) throw RangeError('Base schedule');
  let video=(o.x??o.video).slice(),audio=o.audio?.slice();
  async function predict(cond,time) {
    if(o.predict) return {video:await o.predict(cond,video,time)};
    if(!cond&&!o.unconditional) throw Error('CFG needs unconditional text');
    // A compact block cache assumes a fixed allocation order. CFG prompts
    // of different lengths can even omit different transpose dispatches.
    const cache=!cond && o.cache ? key=>o.cache('negative.'+key) : o.cache;
    const branch=cond?{}:{attentionMask:null,audioText:undefined,audioPooled:undefined,...o.unconditional};
    const y=await ditForward({...o,...branch,cache,video,audio,time,saveCheckpoints:false});
    if(c.modelDim>128) o.cache.reset();
    return {video:generated(y.video,o),audio:y.audio};
  }
  for(let i=0;i<steps;i++) {
    o.signal?.throwIfAborted();
    const t=sigma((steps-i)/steps,shift),dt=sigma((steps-i-1)/steps,shift)-t;
    const pos=await predict(true,f(t*1000)),neg=guidance===1?pos:await predict(false,f(t*1000));
    const update=(x,a,b)=>x.map((v,j)=>v+dt*(b[j]+guidance*(a[j]-b[j])));
    const prevVideo=video;
    video=update(video,pos.video,neg.video);
    if(audio) audio=update(audio,pos.audio,neg.audio);
    let previewVideo;
    if(o.onStep) {
      previewVideo=i===steps-1?video
        :prevVideo.map((v,j)=>v-t*(neg.video[j]+guidance*(pos.video[j]-neg.video[j])));
    }
    await o.onStep?.({step:i+1,video,previewVideo,audio,time:t*1000});
  }
  return o.x?video:{video,audio,audioScaling:c.audioScalingFactor};
}

