// @ts-check
import { ditForward } from './forward.js';
import { ditBackwardLoRA } from './backward.js';
import { generated,sigma } from './sampler_base.js';
import { LoraAdapter } from './lora.js';
import { adamwStep,flowMatchingLoss,runBlock,withBlockCache } from '../webgpu/ops.js';

async function optimize(adapter,step,options,cache) {
  // Bound optimizer working storage independently of the model depth.
  const modules=[...adapter.modules.values()].filter(m=>!m.frozen);
  for(let i=0;i<modules.length;i+=64) {
    const group=modules.slice(i,i+64);
    const result=await runBlock(async batch=>{
      const outputs={};
      for(const [index,m] of group.entries()) for(const key of ['A','B']) {
        const updated=await adamwStep({...options,batch,step,param:m[key],
          grad:m['d'+key],m:m['m'+key],v:m['v'+key]});
        for(const [prefix,x] of Object.entries(updated))
          outputs[index+'.'+(prefix==='param'?'':prefix)+key]=x;
      }
      return outputs;
    },cache?.("adam"+i));
    for(const [name,data] of Object.entries(result)) {
      const [index,key]=name.split('.');
      group[index][key].set(data);
    }
  }
}

export async function trainLoRASteps(o) {
  return withBlockCache(o.config,cache=>train({...o,cache}),o.weights,o.residency);
}

async function train(o) {
  const {config:c,steps=20,lr=0.005,overfit=false}=o;
  const adapter=o.adapter??new LoraAdapter(c,{...o,videoOnly:o.audioLoss===false});
  let seed=o.seed??42;
  const uniform=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)+0.5)/2**32;
  const gaussian=()=>Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform());
  const logitNormal=()=>Math.min(0.98,Math.max(0.02,1/(1+Math.exp(-gaussian()))));
  const items=o.examples?.length?o.examples:[o];
  function example(item) {
    const s=o.sigma??(o.shift?sigma(uniform(),o.shift):logitNormal());
    const mix=(x,noise=x.map(gaussian))=>({
      input:x.map((v,i)=>(1-s)*v+s*noise[i]),target:x.map((v,i)=>noise[i]-v),
    });
    return {item,time:s*1000,v:mix(item.video,item.videoNoise),a:item.audio&&mix(item.audio,item.audioNoise)};
  }
  const losses=[];
  const fixed=overfit?items.map(example):null;
  let lastShape='';
  for(let step=1;step<=steps;step++) {
    o.signal?.throwIfAborted();
    const tStep=performance.now();
    const idx=(step-1)%items.length;
    const {item,time,v,a}=fixed?fixed[idx]:example(items[idx]);
    const stepOpts=item===o?o:{...o,...item};
    const shapeKey=String(stepOpts.videoShape)+':'+(a?.input.length??0);
    if(lastShape && shapeKey!==lastShape && c.modelDim>128) o.cache?.reset();
    lastShape=shapeKey;
    const out=await ditForward({...stepOpts,adapter,time,audioTime:time,video:v.input,audio:a?.input,saveCheckpoints:true});
    const {lv,la,dVideo,dAudio}=await runBlock(async batch=>{
      const video=await flowMatchingLoss({batch,v:generated(out.video,stepOpts),target:v.target});
      const result={lv:video.loss,dVideo:video.dv};
      if(a&&o.audioLoss!==false) {
        const audio=await flowMatchingLoss({batch,v:out.audio,target:a.target});
        Object.assign(result,{la:audio.loss,dAudio:audio.dv});
      }
      return result;
    },o.cache?.('loss'));
    const loss=lv[0]+(la?.[0]??0);
    if(!Number.isFinite(loss)) throw Error('Nonfinite loss');
    losses.push(loss);
    await ditBackwardLoRA({checkpoints:out.checkpoints,dVideo,dAudio:a?(dAudio??new Float32Array(a.input.length)):undefined});
    await optimize(adapter,step,{lr,...o.optimizer},o.cache);
    await o.onStep?.({step,loss,time,stepMs:performance.now()-tStep});
    await new Promise(resolve=>setTimeout(resolve,0));
  }
  return {losses,adapter};
}

