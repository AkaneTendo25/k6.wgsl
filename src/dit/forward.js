// @ts-check
import { compact, executeBlock } from './block.js';
import { ditLayout, ropeTable, timeEmbeddings, activations, runBlock, withBlockCache } from '../webgpu/ops.js';

const range=n=>Array.from({length:n},(_,i)=>i);
const shaped=(data,shape)=>Object.assign(data,{shape});

// Latents are flat FP32 in BTHWC order. firstFrame is separate, so the
// sampler never integrates a reference frame into the generated sequence.
function patches(o) {
  const {video,videoShape:[B,T,H,W,C],firstFrame,config:c}=o;
  const [pt,ph,pw]=c.patchSize;
  const frames=T+Number(!!firstFrame), h=H/ph,w=W/pw,t=frames/pt;
  if(![t,h,w].every(Number.isInteger)||C!==c.inVisualDim||video.length!==B*T*H*W*C||
    (firstFrame&&(pt!==1||!c.visualCond||firstFrame.length!==B*H*W*C)))
    throw RangeError('Invalid video or reference shape');
  const temporalPositions=range(t).map(i=>i*pt===T?0:i);
  const ids=o.visualTokenTypeIds??range(B*t).map(i=>Number((i%t)*pt===T));
  const position=[];
  for(const z of temporalPositions) for(let y=0;y<h;y++) for(let x=0;x<w;x++) position.push(z,y,x);
  const channels=c.visualCond?2*C+1:C;
  const size=pt*ph*pw;
  const packed=new Float32Array(B*frames*H*W*channels);
  // For each spatial sample store its token and offset within the patch.
  const index=new Uint32Array(packed.length/channels);
  for(let i=0;i<index.length;i++) {
    const x=i%W,y=Math.floor(i/W)%H,z=Math.floor(i/(W*H))%frames,b=Math.floor(i/(frames*H*W));
    const token=((b*t+Math.floor(z/pt))*h+Math.floor(y/ph))*w+Math.floor(x/pw);
    const j=index[i]=token*size+((z%pt)*ph+y%ph)*pw+x%pw;
    const tail=z===T,src=tail?firstFrame:video;
    const start=((tail?b:b*T+z)*H*W+y*W+x)*C;
    packed.set(src.subarray(start,start+C),j*channels);
    if(c.visualCond) {
      if(!firstFrame&&o.cond) packed.set(o.cond.subarray(start,start+C),j*channels+C);
      packed[j*channels+2*C]=firstFrame?+tail:o.mask?.[i]??0;
    }
  }
  // The head is [token, grid, channel, pT, pH, pW].
  function convert(data,reverse=false) {
    const n=c.outVisualDimBase,g=c.nGrid,L=frames*H*W;
    if(data.length!==B*L*g*n) throw RangeError('Video head width');
    const out=new Float32Array(data.length);
    for(let i=0;i<index.length;i++) {
      const j=index[i],b=Math.floor(i/L);
      let a=Math.floor(j/size)*g*n*size+j%size;
      for(let u=0;u<g;u++) {
        let k=((b*g+u)*L+i%L)*n;
        for(let ch=0;ch<n;ch++,a+=size,k++) {
          if(reverse) out[a]=data[k]; else out[k]=data[a];
        }
      }
    }
    return shaped(out,[B,...(c.piFlow?[g]:[]),frames,H,W,n]);
  }
  return {packed,convert,ids,temporalPositions,spatial:h*w,width:size*channels,
    rope:{position,axesDims:c.axesDims,scaleFactor:c.scaleFactor}};
}

function audioOutput(x,c,B) {
  const g=c.nGrid,d=c.outAudioDimBase,L=x.length/(g*d*B);
  if(!Number.isInteger(L)) throw RangeError('Audio head width');
  if(!c.piFlow) return shaped(x,[B,L,d]);
  const out=new Float32Array(x.length);
  for(let i=0;i<x.length;i+=d) {
    const j=i/d,b=Math.floor(j/(g*L)),l=Math.floor(j/g)%L;
    out.set(x.subarray(i,i+d),((b*g+j%g)*L+l)*d);
  }
  return shaped(out,[B,g,L,d]);
}

function decoder(c,i,vr,ar,mask) {
  const root='visual_transformer_blocks.'+i;
  const v=c.modelDim,a=c.modelDimA;
  return async ({modulation,attention,adapt,residual,ff},s)=>{
    async function branch(path,x,d,t,text,rope) {
      const m=await modulation(path+'.visual_modulation',t,d);
      const q=await adapt(x,d,m);
      x=await residual(x,await attention(path+'.self_attention',q,d,q,d,rope),m[2]);
      const pre=await adapt(x,d,m,3);
      x=await residual(x,await attention(path+'.cross_attention',pre,d,text,d,null,null,mask),m[5]);
      return {x,pre,m,path};
    }
    const V=await branch(c.isMultimodal?root+'.video_dec_block':root,s.v,v,s.tv,s.cv,vr);
    const out={};
    if(c.isMultimodal) {
      const A=await branch(root+'.audio_dec_block',s.a,a,s.ta,s.ca,ar);
      const va=await modulation(root+'.va_modulation',s.tv,v);
      const av=await modulation(root+'.av_modulation',s.ta,a);
      // Queries see the text residual. Keys/values use the saved pre-residual inputs.
      const dv=await attention(root+'.va_cross_attention',await adapt(V.x,v,va),v,A.pre,a,vr,ar);
      const da=await attention(root+'.av_cross_attention',await adapt(A.x,a,av),a,V.pre,v,ar,vr);
      V.x=await residual(V.x,dv,av[2]);
      A.x=await residual(A.x,da,va[2]);
      out.a=await ff(A.path,A.x,a,c.ffDimA,A.m,6);
    }
    out.v=await ff(V.path,V.x,v,c.ffDim,V.m,6);
    return out;
  };
}

/** weights uses PyTorch state_dict paths. A matrix is Float32Array or
 * {weight,shape:[out,in],dtype,scales,blockSize?,groupSize?} as in ops.js.
 * text and pooled are shared unless audioText/audioPooled are provided. */
export async function ditForward(o) {
  if(!compact(o)||(!o.saveCheckpoints&&o.resident===true)) {
    if(o.saveCheckpoints || o.resident===false) return forward(o,null);
    const resident=cache=>forward({...o,cache},null,cache('state'));
    return o.cache?resident(o.cache):withBlockCache(o.config,resident);
  }
  let boundaries,patch,captures;
  const outputs=await runBlock(async batch=>{
    const graph=await forward(o,batch);
    boundaries=graph.boundaries;
    patch=graph.p;
    const tensors={video:graph.state.video};
    if(o.audio) tensors.audio=graph.state.audio;
    captures=new Map();
    for(const {inputs} of boundaries) for(const x of Object.values(inputs)) {
      if(!captures.has(x)) {
        const key='checkpoint'+captures.size;
        tensors[key]=x;
        captures.set(x,key);
      }
    }
    return tensors;
  },o.cache?.('forward'));
  for(const boundary of boundaries) {
    const inputs={};
    for(const [name,x] of Object.entries(boundary.inputs)) inputs[name]=outputs[captures.get(x)];
    boundary.inputs=inputs;
  }
  return finish(o,outputs,patch,boundaries);
}

async function forward(o,batch,resident) {
  const {config:c,weights,videoShape:[B],audio,saveCheckpoints}=o;
  let {attentionMask}=o;
  // Only keys participate in the text mask. Right-padded queries never
  // become visible keys in later blocks. Keep whole softmax tiles.
  if(o.trimText!==false && B===1 && !o.audioText &&
     attentionMask?.length===o.text.length/c.inTextDim && attentionMask.length%16===0) {
    let end=attentionMask.length;
    while(end>16 && !attentionMask[end-1]) end--;
    end=Math.ceil(end/16)*16;
    if(end<attentionMask.length) {
      attentionMask=attentionMask.slice(0,end);
      o={...o,text:o.text.subarray(0,end*c.inTextDim)};
    }
  }
  if(c.piFlow&&(c.isMultimodal!==true||!audio)) throw Error('PiFlow requires fused AV');
  if(c.isMultimodal!==!!audio) throw Error('Audio/config mismatch');
  const p=patches(o);
  // Embedding stages have dedicated slots, unlike the recycled decoder
  // scratch. Their tables live until this forward pass finishes.
  const cacheAngles=!saveCheckpoints && c.headDim===64 && (resident||batch);
  const ar=audio&&{position:range(audio.length/B/c.inAudioDim),audioFreqsScaling:c.audioFreqsScaling};
  const boundaries=[];
  let state={};
  let index=0;
  async function step(fn,save=true,slot=undefined,final=false,slotKey=undefined) {
    o.signal?.throwIfAborted();
    if(resident) slot??=o.cache('stage'+index++);
    else if(o.cache && !batch) slot??=o.cache(slotKey??('stage'+index++));
    if(saveCheckpoints&&save) boundaries.push({inputs:state,fn,slotKey:slotKey??'stage'+boundaries.length});
    state={...state,...await executeBlock(o,state,fn,null,slot,batch,final?undefined:resident)};
  }
  for(const audioBranch of c.isMultimodal?[false,true]:[false]) {
    const prefix=c.isMultimodal?(audioBranch?'audio_':'video_'):'';
    const d=audioBranch?c.modelDimA:c.modelDim,f=audioBranch?c.ffDimA:c.ffDim;
    const td=audioBranch?c.timeDimA:c.timeDim;
    const text=audioBranch?o.audioText??o.text:o.text;
    const pooled=audioBranch?o.audioPooled??o.pooled:o.pooled;
    const tm=audioBranch?'ta':'tv',ctx=audioBranch?'ca':'cv';
    const rope={position:range(text.length/B/c.inTextDim)};
    await step(async ({linear,norm,add,batch})=>{
      if(cacheAngles) rope.table=await ropeTable(batch,rope);
      const time=audioBranch?o.audioTime??o.time:o.time;
      const t=await timeEmbeddings(typeof time==='number'?new Float32Array(B).fill(time):time,d,{batch});
      const path=prefix+'time_embeddings.timestep_embedder.linear_';
      const h=await linear(path+'1',t,d);
      const y=await linear(path+'2',(await activations({x:h,kind:'silu',batch})).y,td);
      const project=async (name,x,k,n)=>norm(await linear(prefix+name+'.in_layer',x,k),n,prefix+name+'.norm');
      const pe=await project('pooled_text_embeddings',pooled,c.inTextDim2,td);
      return {[tm]:await add(y,pe),[ctx]:await project('text_embeddings',text,c.inTextDim,d)};
    },false);
    const textSlotKey=audioBranch?'text_a':'text_v';
    for(let i=0;i<c.numTextBlocks;i++) {
      const path=(prefix?prefix+'text_transformer_blocks.':'text_blocks.')+i;
      await step(async ({modulation,attention,residual,adapt,ff},s)=>{
        const m=await modulation(path+'.text_modulation',s[tm],d);
        const q=await adapt(s[ctx],d,m);
        const y=await attention(path+'.attn',q,d,q,d,rope,rope,attentionMask);
        return {[ctx]:await ff(path,await residual(s[ctx],y,m[2]),d,f,m,3)};
      },true,undefined,false,textSlotKey);
    }
  }
  await step(async ({linear,norm,batch})=>{
    if(cacheAngles) {
      p.rope.table=await ropeTable(batch,p.rope);
      if(ar) ar.table=await ropeTable(batch,ar);
    }
    let v=await linear('visual_embeddings.in_layer',p.packed,p.width);
    const table=weights['visual_token_type_embeddings.weight'];
    if(table) {
      // Upload one type embedding per temporal patch, shared by its spatial tokens.
      const types=new Float32Array(v.length/p.spatial),d=c.modelDim;
      for(let j=0;j<types.length;j+=d) {
        const start=p.ids[j/d]*d;
        if(!(start>=0&&start+d<=table.length)) throw RangeError('Invalid token type');
        types.set(table.subarray(start,start+d),j);
      }
      v=await ditLayout(batch,v,3,p.spatial,1,d,types,B);
    }
    if(!audio) return {v};
    const h=await linear('audio_embeddings.in_layer',audio,c.inAudioDim);
    return {v,a:await norm(h,c.modelDimA,'audio_embeddings.norm')};
  },false);
  const scratch=(resident||(!batch&&o.cache&&c.modelDim>128))?o.cache?.('decoder'):undefined;
  for(let i=0;i<c.numVisualBlocks;i++) {
    await step(decoder(c,i,p.rope,ar,attentionMask),true,scratch,false,'decoder');
    o.onBlock?.(i+1);
  }
  await step(async ({adapt,modulation,linear,norm},s)=>{
    async function head(path,x,t,d,double=false) {
      const y=await adapt(x,d,await modulation(path+'.modulation',t,d));
      return linear(path+'.out_layer',double?await norm(y,d):y,d);
    }
    const video=await head('out_layer',s.v,s.tv,c.modelDim);
    return audio?{video,audio:await head('audio_out_layer',s.a,s.ta,c.modelDimA,true)}:{video};
  },true,undefined,true,'head');
  return batch?{state,p,boundaries}:finish(o,state,p,boundaries);
}

function finish(o,state,p,boundaries) {
  const {config:c,videoShape:[B],audio,saveCheckpoints}=o;
  return {video:p.convert(state.video),audio:audio&&audioOutput(state.audio,c,B),
    temporalPositions:p.temporalPositions,visualTokenTypeIds:p.ids,
    checkpoints:saveCheckpoints?{model:o,boundaries,convert:p.convert}:undefined};
}

