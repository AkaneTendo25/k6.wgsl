// @ts-check
import { withBlockCache } from '../webgpu/ops.js';
import { ditForward } from './forward.js';
import { generated,sigma } from './sampler_base.js';

const f=Math.fround;
async function rollout(x,grid,c,B,src,dst,segment,count,signal) {
  const {shift,eps,nGrid}=c;
  const size=x.length/B,initial=sigma(src,shift);
  const unwarp=s=>f(s/f(shift+f((1-shift)*s)));
  const end=Math.max(0,f(unwarp(initial)-segment));
  const span=Math.max(eps,f(unwarp(initial)-end));
  const delta=f(f(src-dst)/count);
  const y=x.slice();
  let tau=src,s=initial,last=performance.now();
  for(let i=0;i<count;i++) {
    const u=Math.min(1,Math.max(0,(unwarp(s)-end)/span))*(nGrid-1);
    const lo=Math.min(nGrid-2,Math.floor(u)),frac=u-lo;
    tau=Math.max(0,f(tau-delta));
    const next=sigma(tau,shift);
    for(let b=0;b<B;b++) for(let j=b*size;j<(b+1)*size;j++) {
      const k=(b*(nGrid-1)+lo)*size+j;
      const left=x[j]-initial*grid[k],right=x[j]-initial*grid[k+size];
      const x0=left*(1-frac)+right*frac;
      y[j]+=(next-s)*(y[j]-x0)/Math.max(s,eps);
    }
    s=next;
    if(performance.now()-last>16) {
      await (globalThis.scheduler?.yield()??new Promise(resolve=>setTimeout(resolve,0)));
      signal?.throwIfAborted();
      last=performance.now();
    }
  }
  return y;
}

export async function samplePiFlow(o) {
  return withBlockCache(o.config,cache=>sample({...o,cache}),o.weights,o.residency);
}

async function sample(o) {
  const {config:c,videoShape:[B]}=o;
  if(c.isMultimodal!==true||!o.audio||!c.piFlow||c.nGrid!==10||c.numSteps!==10)
    throw Error('PiFlow Lite requires fused AV and 10 grid points/steps');
  let video=o.video,audio=o.audio,tau=1,substeps=0,videoGridShape,audioGridShape;
  const base=1/(c.numSteps-1+c.finalStepSizeScale);
  for(let i=0;i<c.numSteps;i++) {
    o.signal?.throwIfAborted();
    const segment=f(base*(i===c.numSteps-1?c.finalStepSizeScale:1));
    const dst=Math.max(f(c.eps),f(tau-segment));
    const count=Math.max(1,Math.round((tau-dst)*c.numPolicySubsteps));
    const time=f(sigma(tau,c.shift)*1000);
    const pred=await ditForward({...o,video,audio,time,audioTime:time,saveCheckpoints:false});
    videoGridShape=pred.video.shape;
    audioGridShape=pred.audio.shape;
    const prevVideo=video;
    const vidGrid=generated(pred.video,o);
    video=await rollout(video,vidGrid,c,B,tau,dst,segment,count,o.signal);
    audio=await rollout(audio,pred.audio,c,B,tau,dst,segment,count,o.signal);
    substeps+=count;
    let previewVideo;
    if(o.onStep) {
      if(i===c.numSteps-1) previewVideo=video;
      else {
        const initial=sigma(tau,c.shift), size=prevVideo.length/B;
        previewVideo=new Float32Array(prevVideo.length);
        for(let b=0;b<B;b++) for(let p=0;p<size;p++)
          previewVideo[b*size+p]=prevVideo[b*size+p]-initial*vidGrid[b*c.nGrid*size+p];
      }
    }
    tau=dst;
    await o.onStep?.({step:i+1,video,previewVideo,audio,time,substeps});
  }
  return {video,audio,videoGridShape,audioGridShape,substeps,audioScaling:c.audioScalingFactor};
}

