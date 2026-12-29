// @ts-check
import { compact, executeBlock } from './block.js';
import { runBlock } from '../webgpu/ops.js';

/** Upstream video gradient covers generated frames only. */
export async function ditBackwardLoRA({checkpoints,dVideo,dAudio,accumulate=false}) {
  const {model,boundaries,convert}=checkpoints;
  const {adapter,videoShape:[B,T,H,W,C],firstFrame,config}=model;
  if(!adapter||config.piFlow) throw Error('Backward requires a Base LoRA adapter');
  const n=T*H*W*C;
  if(dVideo.length!==B*n||dAudio?.length!==model.audio?.length) throw RangeError('Loss gradient shape');
  if(firstFrame) {
    const padded=new Float32Array(B*(n+H*W*C));
    for(let i=0;i<B;i++) padded.set(dVideo.subarray(i*n,i*n+n),i*(n+H*W*C));
    dVideo=padded;
  }
  const grads={video:convert(dVideo,true),audio:dAudio};
  function store(result) {
    for(const [name,data] of Object.entries(result)) {
      if(!name.includes('.')) { grads[name]=data; continue; }
      const target=adapter.modules.get(name.slice(0,-3))[name.slice(-2)];
      if(accumulate) for(let j=0;j<data.length;j++) target[j]+=data[j];
      else target.set(data);
    }
  }
  async function reverse(batch) {
    const updates={};
    for(let i=boundaries.length-1;i>=0;i--) {
      const {inputs,fn,slotKey}=boundaries[i];
      const slot=!batch&&model.cache?model.cache('bwd_'+(slotKey??i)):undefined;
      const result=await executeBlock(model,inputs,fn,grads,slot,batch);
      if(!batch) store(result);
      else for(const [key,value] of Object.entries(result)) {
        if(key.includes('.')) updates[key]=value;
        else grads[key]=value;
      }
    }
    return updates;
  }
  if(compact(model)) store(await runBlock(reverse,model.cache?.('backward')));
  else await reverse(null);
  return adapter;
}

