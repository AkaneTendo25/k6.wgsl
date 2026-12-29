// @ts-check
import * as ops from '../webgpu/ops.js';

function descriptor(value) {
  if (value?.weight) return value;
  if (value instanceof Float32Array) return {weight:value,dtype:'FP32'};
  if (value instanceof Uint16Array || value?.constructor.name==='Float16Array')
    return {weight:value,dtype:'FP16'};
  throw TypeError('Expected typed weights or a packed matrix descriptor');
}

function vector(value) {
  const {weight,dtype}=descriptor(value);
  if (dtype==='FP16') return Float32Array.from(new Float16Array(weight.buffer,weight.byteOffset,weight.length));
  if (!(weight instanceof Float32Array)) throw TypeError('Expected floating point vector');
  return weight;
}

// Gather bytes before upload so the full vocabulary never consumes a GPU binding.
async function lookup(batch, table, ids, width) {
  const {weight,dtype='FP32',scales,groupSize=width}=descriptor(table);
  const type=['FP32','FP16','INT8','Q4_0'].indexOf(dtype);
  const group=type===3?32:groupSize;
  if (type<0 || width%group) throw RangeError('Embedding format');
  function rows(data,stride) {
    const out=new data.constructor(ids.length*stride);
    ids.forEach((id,i)=>{
      if ((id+1)*stride>data.length) throw RangeError('Embedding row '+id);
      out.set(data.subarray(id*stride,(id+1)*stride),i*stride);
    });
    return out;
  }
  const bytes=new Uint8Array(weight.buffer,weight.byteOffset,weight.byteLength);
  const packed=rows(bytes,width*4/2**type);
  if (!type) return batch.put(new Float32Array(packed.buffer));
  const n=ids.length*width, out=batch.alloc(n);
  await batch.dispatch('text_encoder',Math.ceil(n/128),[n,type,group],
    [batch.put(packed),type<2?batch.dummy:batch.put(rows(scales,width/group)),out]);
  return out;
}

async function layout(batch,x,other,rows=1,cols=1,width=1) {
  const y=batch.alloc(x.length);
  await batch.dispatch('dit_layout',Math.ceil(x.length/128),[x.length,other?0:2,rows,cols,width],
    [batch.put(x),other?batch.put(other,x.length):batch.dummy,y]);
  return y;
}

/** weights is a flat state dict. Alternatively provide loadLayer(index) returning
 * one HF state dict and loadEmbedding(ids) returning pre-gathered rows in input
 * order. In that case weights needs only final norm and CLIP position weights.
 * Packed matrices follow qmatmulFwd's {weight,dtype,scales,groupSize} convention. */
export async function transform(options,ids,mask,B,clip) {
  const {weights,heads,kvHeads=heads,headDim:d,layers,intermediateSize:ff}=options;
  const L=ids.length/B, h=heads*d, m=ids.length;
  if (!Number.isInteger(L)||L<1||!Number.isInteger(B)||B<1||(mask!=null&&mask.length!==m))
    throw RangeError('Expected rectangular input and matching mask');
  const roots=clip?['text_model.','']:['model.language_model.','model.'];
  function get(state,name) {
    for (const root of roots) if (state?.[root+name]!=null) return state[root+name];
    throw Error('Missing text weight '+name);
  }
  const telemetry={residentLayers:0,maxResidentLayers:0,peakBytes:0,residentBytes:0,layersLoaded:0};
  const run=fn=>ops.runBlock(fn,undefined,telemetry);
  const position=Float32Array.from({length:L},(_,i)=>i);
  const norm=async (batch,state,path,x)=>(await (clip?ops.layernorm:ops.rmsnorm)({
    batch,x,shape:[h],weight:vector(get(state,path+'.weight')),
    bias:clip?vector(get(state,path+'.bias')):undefined,eps:options.eps
  })).y;
  let {x}=await run(async batch=>{
    const rows=options.loadEmbedding&&await options.loadEmbedding(ids);
    const tokens=rows instanceof Float32Array?batch.put(rows,ids.length*h):options.loadEmbedding
      ? await lookup(batch,rows,ids.map((_,i)=>i),h)
      : await lookup(batch,get(weights,clip?'embeddings.token_embedding.weight':'embed_tokens.weight'),ids,h);
    if (!clip) return {x:tokens};
    const pos=await lookup(batch,get(weights,'embeddings.position_embedding.weight'),ids.map((_,i)=>i%L),h);
    return {x:await layout(batch,tokens,pos)};
  });
  for (let i=0;i<layers;i++) {
    const state=options.loadLayer?await options.loadLayer(i):weights;
    const prefix=(clip?'encoder.layers.':'layers.')+i+'.';
    telemetry.layersLoaded++;
    telemetry.maxResidentLayers=Math.max(telemetry.maxResidentLayers,++telemetry.residentLayers);
    try {
      // One arena per layer, destroyed in runBlock's finally before requesting i+1.
      ({x}=await run(async batch=>{
        function linear(path,input,k,n,bias=clip) {
          const key=prefix+path;
          return ops.qmatmulFwd({...descriptor(get(state,key+'.weight')),batch,x:input,shape:[m,k,n],
            bias:bias?vector(get(state,key+'.bias')):undefined});
        }
        const pre=await norm(batch,state,prefix+(clip?'layer_norm1':'input_layernorm'),x);
        async function project(name,count) {
          const y=await linear('self_attn.'+name+'_proj',pre,h,count*d,true);
          const z=await layout(batch,y,null,L,count,d);
          return clip||name==='v'?z:ops.applyRoPE(z,{batch,shape:[d],position,neox:true,theta:1e6});
        }
        const q=await project('q',heads), k=await project('k',kvHeads), v=await project('v',kvHeads);
        const attn=await ops.flashAttentionFwd({batch,q,k,v,shape:[B,heads,L,d],kvHeads,causal:true,keyMask:mask});
        const branch=await linear(clip?'self_attn.out_proj':'self_attn.o_proj',
          await layout(batch,attn,null,heads,L,d),h,h);
        const residual=await layout(batch,x,branch);
        const mid=await norm(batch,state,prefix+(clip?'layer_norm2':'post_attention_layernorm'),residual);
        const gate=await linear(clip?'mlp.fc1':'mlp.gate_proj',mid,h,ff);
        const up=clip?batch.dummy:await linear('mlp.up_proj',mid,h,ff);
        await batch.dispatch('text_encoder',Math.ceil(gate.length/128),[gate.length,+!clip,0],
          [null,up,gate],128,'activate');
        const delta=await linear(clip?'mlp.fc2':'mlp.down_proj',gate,ff,h);
        return {x:await layout(batch,residual,delta)};
      }));
    } finally {
      telemetry.residentLayers--;
      if (options.loadLayer && state !== weights) state?.[Symbol.dispose]?.();
    }
  }
  const {data}=await run(async batch=>({data:await norm(batch,weights,clip?'final_layer_norm':'norm',x)}));
  return {data,telemetry,shape:[B,L,h]};
}
