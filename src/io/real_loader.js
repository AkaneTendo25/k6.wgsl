import {parseSafetensorsHeader,decodeTensor} from './safetensors.js';
import {createQuantizeSession,quantizeBatchGPU} from './quantize_gpu.js';
import {OpfsShardStore} from './opfs_store.js';
import {GpuArena} from '../webgpu/tensor.js';
import {getRuntime,prepareDiTKernels} from '../webgpu/ops.js';
import {K6LiteConfig,K6PiFlowConfig} from '../dit/config.js';
import {QwenBpeTokenizer,QWEN_MAX_CROPPED_LENGTH} from '../tokenizers/bpe_qwen.js';
import {ClipBpeTokenizer} from '../tokenizers/bpe_clip.js';
import {loadPrompt,Qwen25VLEncoder} from '../encoders/qwen25_vl.js';
import {ClipLEncoder} from '../encoders/clip_l.js';

const tokenizerCache=new Map();
const previewCache=new WeakMap();
const identity=file=>[file.webkitRelativePath||file.name,file.size,file.lastModified];
const codecCache=new Map();
let codecExpiry;
const codecLimit=1792*2**20;
function rememberCodec(stage,key,weights) {
  // Retain at most one decoder set on desktops, never GPU buffers or encoders.
  if((navigator.deviceMemory??0)<8) return;
  const buffers=new Set(Object.values(weights).map(x=>x.buffer));
  const size=[...buffers].reduce((n,b)=>n+b.byteLength,0);
  codecCache.delete(stage);
  let bytes=size;
  for(const entry of codecCache.values()) bytes+=entry.size;
  while(bytes>codecLimit&&codecCache.size) {
    const [old,entry]=codecCache.entries().next().value;
    bytes-=entry.size;
    codecCache.delete(old);
  }
  if(bytes>codecLimit) return;
  codecCache.set(stage,{key,weights,size});
  clearTimeout(codecExpiry);
  codecExpiry=setTimeout(()=>codecCache.clear(),300000);
}
const promptCache=new Map();
const PROMPT_CACHE_LIMIT=8;

function cachePrompt(key,value) {
  promptCache.delete(key);
  promptCache.set(key,value);
  while(promptCache.size>PROMPT_CACHE_LIMIT) promptCache.delete(promptCache.keys().next().value);
}

function decodeFloats(buffer,byteOffset,byteLength,dtype) {
  if(dtype==='F32') return byteOffset%4===0
    ?new Float32Array(buffer,byteOffset,byteLength/4)
    :new Float32Array(buffer.slice(byteOffset,byteOffset+byteLength));
  if(dtype!=='BF16'&&dtype!=='F16') throw Error(dtype);
  if(byteOffset%2||(dtype==='F16'&&typeof Float16Array==='undefined'))
    return decodeTensor(buffer.slice(byteOffset,byteOffset+byteLength),dtype);
  if(dtype==='F16') return new Float32Array(new Float16Array(buffer,byteOffset,byteLength/2));
  const x=new Uint16Array(buffer,byteOffset,byteLength/2), y=new Uint32Array(x.length);
  for(let i=0;i<x.length;i++) y[i]=x[i]<<16;
  return new Float32Array(y.buffer);
}

// Native Blob.slice discards its origin. Keep offsets for local file picks too.
function sliceFile(file,start,end) {
  if(file.url) return file.slice(start,end);
  return {file,offset:start,size:end-start,
    arrayBuffer:()=>file.slice(start,end).arrayBuffer(),
    openStream:async()=>({body:file.slice(start,end).stream(),size:end-start}),
    slice:(a,b)=>sliceFile(file,start+a,Math.min(end,start+b))};
}

function coalesceRuns(items,signal,maxGap=1<<20,maxSpan=Infinity) {
  const sourceIds=new Map();
  const keyOf=blob=>{
    if(blob.url) return 'u:'+blob.url;
    if(blob.file) {
      let id=sourceIds.get(blob.file);
      if(id===undefined) { id=sourceIds.size; sourceIds.set(blob.file,id); }
      return 'f:'+id;
    }
    return '';
  };
  const ordered=items.slice().sort((a,b)=>keyOf(a.blob).localeCompare(keyOf(b.blob))||
    (a.blob.offset??0)-(b.blob.offset??0));
  const runs=[];
  for(let i=0;i<ordered.length;) {
    const first=ordered[i].blob,start=first.offset??0;
    let end=start+first.size,j=i+1;
    while((first.url||first.file)&&j<ordered.length) {
      const next=ordered[j].blob;
      if(next.file!==first.file||next.url!==first.url||next.offset-end>maxGap||next.offset+next.size-start>maxSpan) break;
      end=Math.max(end,next.offset+next.size);
      j++;
    }
    const source=j===i+1?first:first.file?sliceFile(first.file,start,end)
      :new RemoteSliceFile({...first,size:end-start},signal??first.signal);
    runs.push({source,start,end,items:ordered.slice(i,j)});
    i=j;
  }
  return runs;
}

// Group neighboring tensors by source, never by state_dict enumeration order.
// Keep views into each response for F32 and packed quantizer inputs.
async function readRanges(items,signal,consume,maxGap=1<<20,onProgress) {
  const runs=coalesceRuns(items,signal,maxGap,64<<20);
  for(let r=0;r<runs.length;r++) {
    signal?.throwIfAborted();
    const {source,start,items:group}=runs[r];
    onProgress?.(r+1,runs.length);
    const buf=await source.arrayBuffer();
    for(const item of group) consume(item,buf,(item.blob.offset??0)-start);
  }
}

async function readUnpacked(items,weights,signal,onProgress) {
  await readRanges(items,signal,({key,dtype,blob},buf,offset)=>{
    weights[key]=decodeFloats(buf,offset,blob.size,dtype);
  },1<<20,onProgress);
}

export function isPiFlow(transformer,rows,scheduler={}) {
  return transformer.out_visual_dim===160||rows===640||
    /^piflow/i.test(scheduler._class_name)||scheduler.n_grid===10;
}

export class RemoteSliceFile {
  constructor({path,url,size,lastModified,offset=0,totalSize=size},signal) {
    if(!url.startsWith('/weights/')) throw Error('Invalid local weight URL');
    if(![size,offset,totalSize].every(n=>Number.isSafeInteger(n)&&n>=0)||offset+size>totalSize)
      throw RangeError('Invalid slice');
    Object.assign(this,{path,url,size,lastModified,offset,totalSize,signal,name:path.split('/').pop(),webkitRelativePath:path});
  }
  withSignal(signal) { return new RemoteSliceFile(this,signal??this.signal); }
  slice(start=0,end=this.size) {
    const clamp=n=>n<0?Math.max(0,this.size+Math.trunc(n)):Math.min(Math.trunc(n),this.size);
    start=clamp(start);
    return new RemoteSliceFile({...this,offset:this.offset+start,size:Math.max(0,clamp(end)-start)},this.signal);
  }
  async arrayBuffer({timeoutMs=25000,retries=2}={}) {
    this.signal?.throwIfAborted();
    if(!this.size) return new ArrayBuffer(0);
    const range=this.offset+'-'+(this.offset+this.size-1);
    let lastError;
    for(let attempt=0;attempt<=retries;attempt++) {
      this.signal?.throwIfAborted();
      const ac=new AbortController();
      let timedOut=false;
      let timer;
      const bump=()=>{
        clearTimeout(timer);
        if(timeoutMs>0) timer=setTimeout(()=>{ timedOut=true; ac.abort(new Error('Weight fetch stalled: '+this.name+' ('+range+')')); },timeoutMs);
      };
      const sig=this.signal?AbortSignal.any([this.signal,ac.signal]):ac.signal;
      let reader;
      try {
        bump();
        const r=await fetch(this.url,{signal:sig,headers:{Range:'bytes='+range}});
        if(r.status!==206||r.headers.get('Content-Range')!=='bytes '+range+'/'+this.totalSize) {
          await r.body?.cancel().catch(()=>{});
          throw Error('Invalid weight range '+this.name);
        }
        if(!r.body?.getReader) {
          const data=await r.arrayBuffer();
          if(data.byteLength!==this.size) throw Error('Truncated '+this.name);
          return data;
        }
        const out=new Uint8Array(this.size);
        let pos=0;
        reader=r.body.getReader();
        for(;;) {
          bump();
          const {done,value}=await reader.read();
          if(done) break;
          if(pos+value.byteLength>this.size) throw Error('Oversized weight range '+this.name);
          out.set(value,pos);
          pos+=value.byteLength;
        }
        if(pos!==this.size) throw Error('Truncated '+this.name);
        return out.buffer;
      } catch(e) {
        if(reader) await reader.cancel().catch(()=>{});
        if(this.signal?.aborted) throw this.signal.reason??e;
        lastError=timedOut?new Error('Weight fetch stalled after '+timeoutMs+'ms: '+this.name+' ('+range+')'):e;
        if(attempt<retries && (timedOut || /Truncated|Failed to fetch|network|ECONN|socket/i.test(String(lastError.message)))) {
          console.warn('Retrying weight range',{name:this.name,range,attempt:attempt+1,reason:lastError.message});
          await new Promise(r=>setTimeout(r,250*(attempt+1)));
          continue;
        }
        throw lastError;
      } finally {
        clearTimeout(timer);
      }
    }
    throw lastError;
  }
  async openStream({timeoutMs=25000}={}) {
    this.signal?.throwIfAborted();
    if(!this.size) return {body:new ReadableStream({start(c){c.close();}}),size:0};
    const range=this.offset+'-'+(this.offset+this.size-1);
    const ac=new AbortController();
    let timedOut=false;
    const timer=timeoutMs>0?setTimeout(()=>{ timedOut=true; ac.abort(new Error('Weight stream stalled: '+this.name)); },timeoutMs):null;
    const sig=this.signal?AbortSignal.any([this.signal,ac.signal]):ac.signal;
    try {
      const r=await fetch(this.url,{signal:sig,headers:{Range:'bytes='+range}});
      clearTimeout(timer);
      if(r.status!==206||r.headers.get('Content-Range')!=='bytes '+range+'/'+this.totalSize||!r.body) {
        await r.body?.cancel().catch(()=>{});
        throw Error('Invalid weight range '+this.name);
      }
      return {body:r.body,size:this.size};
    } catch(e) {
      clearTimeout(timer);
      if(this.signal?.aborted) throw this.signal.reason??e;
      throw timedOut?new Error('Weight stream stalled after '+timeoutMs+'ms: '+this.name+' ('+range+')'):e;
    }
  }
  async text() { return new TextDecoder().decode(await this.arrayBuffer()); }
}

export async function fetchLocalWeights(signal) {
  const r=await fetch('/api/local-weights',{signal});
  if(r.status===404) return null;
  if(!r.ok) throw Error('Local weights '+r.status);
  const {files,checkpoints,taehv,lora}=await r.json();
  const remote=item=>new RemoteSliceFile(item,signal);
  const group=dir=>files.filter(f=>f.path.split('/').slice(0,-2).join('/')===dir).map(remote);
  const special=f=>['scheduler','transformer'].includes(f.path.split('/').at(-2));
  let base=[],distill=[];
  for(const dir of checkpoints) {
    const groupFiles=group(dir);
    const json=async path=>{
      const file=groupFiles.find(f=>f.path.endsWith(path));
      return file?JSON.parse(await file.text()):{};
    };
    const pi=isPiFlow(await json('transformer/config.json'),undefined,await json('scheduler/scheduler_config.json'));
    if(pi||/distill/i.test(dir)) {
      if(!distill.length) distill=groupFiles;
    } else if(!base.length) base=groupFiles;
  }
  const combined=!base.length?distill:distill.length?[...base.filter(f=>!special(f)),...distill.filter(special)]:base;
  return {checkpoints,base,distill,combined,taehv:taehv.map(remote),lora:lora.map(remote)};
}

export async function taehvWeights(file,signal) {
  signal?.throwIfAborted();
  const cached=previewCache.get(file);
  if(cached) return cached;
  const source=file.withSignal?.(signal)??file;
  const {dataOffset,tensors}=await parseSafetensorsHeader(source);
  const weights={},items=[];
  for(const [key,{dtype,data_offsets:[a,b]}] of Object.entries(tensors))
    if(key.startsWith('decoder.')) items.push({key,dtype,blob:sliceFile(source,dataOffset+a,dataOffset+b)});
  if(!items.length) throw Error('Missing TAEHV decoder');
  await readUnpacked(items,weights,signal);
  for(const {key} of items) if(!weights[key].every(Number.isFinite)) throw Error('Invalid '+key);
  previewCache.set(file,weights);
  return weights;
}

export async function openLite(files,progress=()=>{},precision,signal) {
  signal?.throwIfAborted();
  progress('Indexing checkpoint headers…');
  files=Array.from(files,f=>f.withSignal?.(signal)??f);
  const paths=new Map(Array.from(files,f=>[(f.webkitRelativePath||f.name).split('/').slice(-2).join('/'),f]));
  const json=async path=>JSON.parse(await paths.get(path).text());
  const audio=await json('audio_vae/config.json'), transformer=await json('transformer/config.json');
  const index={};
  for(const [path,file] of paths) {
    const [stage,name]=path.split('/');
    if(!['transformer','vae','audio_vae','vocoder','text_encoder','text_encoder_2'].includes(stage)||
      !name.endsWith('.safetensors')||name.startsWith('model-00005-')) continue;
    const {dataOffset,tensors}=await parseSafetensorsHeader(file);
    const entries=index[stage]??=new Map();
    for(const [k,{shape,dtype,data_offsets:[a,b]}] of Object.entries(tensors)) {
      if(stage==='text_encoder'&&!k.startsWith('model.')) continue;
      if(stage==='audio_vae'&&!k.startsWith('vae.')) continue;
      if(entries.has(k)) throw Error('Duplicate '+k);
      entries.set(k,{shape,dtype,blob:sliceFile(file,dataOffset+a,dataOffset+b)});
    }
  }
  const scheduler=paths.has('scheduler/scheduler_config.json')?await json('scheduler/scheduler_config.json'):{};
  const head=key=>index.transformer.get(key+'.out_layer.weight')?.shape;
  const pi=isPiFlow(transformer,head('out_layer')?.[0],scheduler);
  const config=pi?new K6PiFlowConfig():new K6LiteConfig({audioScalingFactor:audio.scaling_factor});
  if(String(head('out_layer'))!==String([config.outVisualDimExpanded*4,config.modelDim])||
    String(head('audio_out_layer'))!==String([config.outAudioDimExpanded,config.modelDimA])||
    audio.scaling_factor!==config.audioScalingFactor||(await json('vae/config.json')).scaling_factor!==config.videoScalingFactor)
    throw Error('Incompatible Lite heads or VAE scales');
  for(const [key,value] of Object.entries({...transformer,...(pi?scheduler:{})})) {
    const field=({out_visual_dim:'outVisualDimExpanded',out_audio_dim:'outAudioDimExpanded'})[key]??
      key.replace(/_(\w)/g,(_,s)=>s.toUpperCase());
    if(field in config && JSON.stringify(config[field])!==JSON.stringify(value)) throw Error('Unsupported '+key);
  }
  precision=(precision??(pi?'int8':'q4_0')).toLowerCase();
  if(!['int8','q4_0'].includes(precision)) throw Error('Unsupported DiT precision');
  const runtime=await getRuntime(), {gpu}=runtime;
  const source=paths.get('transformer/diffusion_pytorch_model.safetensors');
  const store=new OpfsShardStore('lite-v1-'+precision+'-'+source.size+'-'+source.lastModified);
  const qwenShards=[...paths]
    .filter(([p])=>p.startsWith('text_encoder/')&&p.endsWith('.safetensors')&&!p.startsWith('text_encoder/model-00005-'))
    .sort(([a],[b])=>a.localeCompare(b))
    .map(([,f])=>f.size+'-'+f.lastModified).join('_');
  const qwenStore=new OpfsShardStore('qwen-v2-q4_0-'+qwenShards);
  const clipShard=paths.get('text_encoder_2/model.safetensors');
  const stats={hits:0,quantized:0,cacheBytes:0,blocks:0,qwenHits:0,writeFailures:0,quantizeMs:0,maxQuantizeSubmitMs:0};
  let caching=false;
  async function cachedBlock(target,name) {
    try {
      const file=await target.read(name);
      return await file.arrayBuffer();
    } catch(e) {
      signal?.throwIfAborted();
      if(e.name!=='NotFoundError') console.warn('Skipping unreadable cache entry',name);
      return null;
    }
  }
  async function load(entries,pack=()=>false,cacheKey=null,writes=null,{format=cacheKey?precision:'q4_0',targetStore=store,prefetched,onProgress}={}) {
    signal?.throwIfAborted();
    const weights={},matrices=[],arena=new GpuArena(gpu.device);
    let cached=prefetched===undefined&&cacheKey?await cachedBlock(targetStore,cacheKey):prefetched;
    let offset=0;
    const unpacked=[];
    for(const [key,{shape,dtype,blob,prepared}] of entries) {
      if(!pack(key,shape)) {
        if(prepared) weights[key]=prepared;
        else unpacked.push({key,dtype,blob});
        continue;
      }
      const n=shape[0]*shape[1], bytes=format==='int8'?n:n/2;
      const item={key,shape,dtype:dtype.toLowerCase(),format,offset,n,bytes};
      matrices.push(item);
      item.input=prepared??blob;
      offset+=bytes+n/8;
    }
    const existing=cached?.byteLength===offset?cached:null;
    if(cacheKey&&!existing&&!caching&&!stats.writeFailures) {
      caching=true;
      progress('First run · caching to OPFS');
    }
    if(!existing&&matrices.some(m=>m.input.url||m.input.file)) {
      const sources=matrices.map(matrix=>({matrix,blob:matrix.input}));
      await readRanges([...unpacked,...sources],signal,({matrix,key,dtype,blob},buf,off)=>{
        if(matrix) matrix.input=new Uint8Array(buf,off,blob.size);
        else {
          const values=decodeFloats(buf,off,blob.size,dtype);
          // Don't pin the original BF16 matrices via a tiny F32 bias view.
          weights[key]=values.buffer===buf&&blob.size<buf.byteLength?values.slice():values;
        }
      });
    } else await readUnpacked(unpacked,weights,signal,onProgress);
    signal?.throwIfAborted();
    if(cacheKey&&targetStore===store) { stats.blocks++; stats.cacheBytes+=offset; }
    if(!matrices.length) return weights;
    let keep=false;
    try {
      const t=performance.now();
      const q=existing?null:await quantizeBatchGPU(arena,matrices,!!cacheKey);
      if(existing&&targetStore===qwenStore) stats.qwenHits++;
      if(q) {
        stats.quantizeMs+=performance.now()-t;
        stats.maxQuantizeSubmitMs=Math.max(stats.maxQuantizeSubmitMs,...q.submitWallMs);
        runtime.peakBytes=Math.max(runtime.peakBytes??0,q.peakBytes);
        runtime.maxBufferBytes=Math.max(runtime.maxBufferBytes??0,q.maxBufferBytes);
        runtime.maxSubmitWallMs=Math.max(runtime.maxSubmitWallMs??0,...q.submitWallMs);
        if(targetStore===store) stats.quantized+=matrices.length;
      } else if(targetStore===store) stats.hits+=matrices.length;
      // A cold Qwen layer already has GPU buffers. Use the readback only
      // for OPFS and dispose these buffers as soon as the encoder returns.
      const direct=!!q&&targetStore===qwenStore;
      const data=direct?null:existing??q.data;
      for(const [i,{key,shape,offset,n,bytes}] of matrices.entries()) {
        const weight=data?new Uint32Array(data,offset,bytes/4):
          Object.assign(q.outputs[i].weights,{length:bytes/4,byteLength:bytes});
        const scales=data?new Float32Array(data,offset+bytes,n/32):
          Object.assign(q.outputs[i].scales,{length:n/32});
        weights[key]={shape,weight,scales,dtype:format.toUpperCase(),groupSize:32};
      }
      if(!cacheKey||direct) {
        weights[Symbol.dispose]=()=>arena.destroyAll();
      }
      if(cacheKey&&!existing&&!stats.writeFailures) {
        const write=targetStore.write(cacheKey,q.data,{},{transfer:direct}).catch(()=>{
          stats.writeFailures++;
          progress('OPFS unavailable · streaming');
        });
        writes.push(write);
        if(writes.length===2) await writes.shift();
      }
      keep=!!weights[Symbol.dispose];
      return weights;
    } finally { if(!keep) arena.destroyAll(); }
  }
  async function encode(prompt) {
    if(typeof prompt!=='string') {
      const {data:text,pooled,attentionMask,shape}=await loadPrompt({read:()=>prompt},'input.k6prompt');
      if(shape.length!==3||shape[0]!==1||shape[2]!==config.inTextDim||pooled.length!==config.inTextDim2||
         attentionMask&&attentionMask.length!==shape[1]||!text.every(Number.isFinite)||!pooled.every(Number.isFinite))
        throw Error('Expected K6Lite prompt embeddings');
      return {text,pooled,attentionMask,shape};
    }
    signal?.throwIfAborted();
    if(pi) {
      // Compile concurrently with tokenizer and first-layer I/O. Failed
      // speculative compilations are retried on demand by PipelineCache.
      prepareDiTKernels().catch(()=>{});
    }
    const promptKey=JSON.stringify([qwenShards,identity(clipShard),
      identity(paths.get('tokenizer/tokenizer.json')),identity(paths.get('tokenizer_2/tokenizer.json')),
      pi&&config.textTokenPadding?'pad':'raw',prompt]);
    const cachedPrompt=promptCache.get(promptKey);
    if(cachedPrompt) {
      cachePrompt(promptKey,cachedPrompt);
      progress('Prompt cache (0 ms)');
      return {
        ...cachedPrompt,
        text:new Float32Array(cachedPrompt.text),
        pooled:new Float32Array(cachedPrompt.pooled),
        attentionMask:cachedPrompt.attentionMask?new Uint8Array(cachedPrompt.attentionMask):null,
      };
    }
    const result={};
    for(const clip of [false,true]) {
      const dict=clip?index.text_encoder_2:index.text_encoder;
      const prefix=clip?'encoder.layers.':'model.layers.';
      const table=clip?'embeddings.token_embedding.weight':'model.embed_tokens.weight';
      const qwenLayerKey=i=>'qwen_layer_'+i+'.k6w';
      const qwenWrites=[];
      const streamBuf=clip?null:new Uint8Array(16<<20);
      function describeQwenLayer(i) {
        const entries=[...dict].filter(([k])=>k.startsWith(prefix+i+'.'));
        const matrices=[],items=[];
        let expected=0;
        for(const [key,{shape,dtype,blob}] of entries) {
          if(shape.length===2) {
            const n=shape[0]*shape[1], bytes=n/2;
            const matrixIndex=matrices.length;
            matrices.push({key,shape,dtype:dtype.toLowerCase(),format:'q4_0',offset:expected,n,bytes});
            items.push({key,shape,dtype,blob,matrix:true,matrixIndex});
            expected+=bytes+n/8;
          } else {
            items.push({key,shape,dtype,blob,matrix:false});
          }
        }
        const matrixBytes=expected;
        for(const item of items) if(!item.matrix) {
          item.offset=expected;
          expected+=item.shape[0]*4;
        }
        return {matrices,items,expected,matrixBytes};
      }
      // Check OPFS for the next layer and, on a cold miss, open its first
      // contiguous Range response while the current layer finishes readback
      // and forward — keeping the disk busy without buffering 466 MB in RAM.
      async function preopenQwenLayer(i) {
        const desc=describeQwenLayer(i);
        const packed=await cachedBlock(qwenStore,qwenLayerKey(i));
        const cached=packed?.byteLength===desc.expected?packed:null;
        if(cached) return {desc,cached,runs:null,firstStream:null};
        const runs=coalesceRuns(desc.items,signal,1<<20,Infinity);
        const firstStream=runs.length&&runs[0].source.openStream?runs[0].source.openStream():null;
        firstStream?.catch(()=>{});
        return {desc,cached:null,runs,firstStream};
      }
      async function cancelPreopen(promise) {
        if(!promise) return;
        const p=await promise.catch(()=>null);
        const s=await p?.firstStream?.catch(()=>null);
        await s?.body?.cancel?.().catch(()=>{});
      }
      let nextPreopen=null;
      async function loadQwenLayerStream(i) {
        const state=await (nextPreopen??preopenQwenLayer(i));
        nextPreopen=null;
        const {desc,cached,runs,firstStream}=state;
        const {matrices,items}=desc;
        if(cached) {
          const weights={};
          for(const {matrix,key,shape,offset} of items) if(!matrix)
            weights[key]=new Float32Array(cached,offset,shape[0]);
          stats.qwenHits++;
          for(const {key,shape,offset,n,bytes} of matrices) {
            weights[key]={
              shape,dtype:'Q4_0',groupSize:32,
              weight:new Uint32Array(cached,offset,bytes/4),
              scales:new Float32Array(cached,offset+bytes,n/32),
            };
          }
          // Materializing the next OPFS shard during a GPU fence
          // can delay its completion callback. Keep cached layers serial.
          return weights;
        }
        if(!caching&&!stats.writeFailures) {
          caching=true;
          progress('First run · caching to OPFS');
        }
        const weights={}, arena=new GpuArena(gpu.device);
        let session=null, quantMs=0, keep=false, usedFirst=false;
        try {
          session=await createQuantizeSession(arena,matrices,true);
          for(let r=0;r<runs.length;r++) {
            signal?.throwIfAborted();
            const run=runs[r];
            let stream;
            if(r===0&&firstStream) { usedFirst=true; stream=await firstStream; }
            else stream=await run.source.openStream();
            const reader=stream.body.getReader();
            let streamPos=run.start, totalRead=0, itemIdx=0, itemPos=0, chunkPos=0, matSent=0;
            try {
              for(;;) {
                signal?.throwIfAborted();
                const {done,value}=await reader.read();
                if(done) break;
                totalRead+=value.byteLength;
                let valPos=0;
                while(valPos<value.byteLength&&itemIdx<run.items.length) {
                  const cur=run.items[itemIdx];
                  const curStart=cur.blob.offset;
                  if(streamPos<curStart) {
                    const skip=Math.min(value.byteLength-valPos,curStart-streamPos);
                    valPos+=skip;
                    streamPos+=skip;
                    continue;
                  }
                  const take=Math.min(value.byteLength-valPos,cur.blob.size-itemPos);
                  if(!cur.matrix) {
                    cur.raw??=new Uint8Array(cur.blob.size);
                    cur.raw.set(value.subarray(valPos,valPos+take),itemPos);
                    valPos+=take;
                    streamPos+=take;
                    itemPos+=take;
                    if(itemPos===cur.blob.size) {
                      weights[cur.key]=decodeFloats(cur.raw.buffer,0,cur.raw.byteLength,cur.dtype);
                      cur.raw=null;
                      itemIdx++;
                      itemPos=0;
                    }
                  } else {
                    const copy=Math.min(take,streamBuf.byteLength-chunkPos);
                    streamBuf.set(value.subarray(valPos,valPos+copy),chunkPos);
                    valPos+=copy;
                    streamPos+=copy;
                    itemPos+=copy;
                    chunkPos+=copy;
                    const doneItem=itemPos===cur.blob.size;
                    if(chunkPos===streamBuf.byteLength||doneItem) {
                      const tPush=performance.now();
                      await session.push(cur.matrixIndex,matSent,streamBuf.subarray(0,chunkPos));
                      quantMs+=performance.now()-tPush;
                      matSent+=chunkPos;
                      chunkPos=0;
                      if(doneItem) {
                        itemIdx++;
                        itemPos=0;
                        matSent=0;
                      }
                    }
                  }
                }
              }
            } finally {
              await reader.cancel().catch(()=>{});
            }
            if(totalRead!==run.end-run.start) throw Error('Truncated layer stream');
          }
          // Pre-open layer i+1 before readback & forward so HDD never stalls between layers.
          if(i+1<28) {
            nextPreopen=preopenQwenLayer(i+1);
            nextPreopen.catch(()=>{});
          }
          const tFin=performance.now();
          const q=await session.finish(desc.expected-desc.matrixBytes);
          quantMs+=performance.now()-tFin;
          session=null;
          stats.quantizeMs+=quantMs;
          stats.maxQuantizeSubmitMs=Math.max(stats.maxQuantizeSubmitMs,...q.submitWallMs);
          runtime.peakBytes=Math.max(runtime.peakBytes??0,q.peakBytes);
          runtime.maxBufferBytes=Math.max(runtime.maxBufferBytes??0,q.maxBufferBytes);
          runtime.maxSubmitWallMs=Math.max(runtime.maxSubmitWallMs??0,...q.submitWallMs);
          for(const [idx,{key,shape,n,bytes}] of matrices.entries()) {
            const weight=Object.assign(q.outputs[idx].weights,{length:bytes/4,byteLength:bytes});
            const scales=Object.assign(q.outputs[idx].scales,{length:n/32});
            weights[key]={shape,weight,scales,dtype:'Q4_0',groupSize:32};
          }
          weights[Symbol.dispose]=()=>arena.destroyAll();
          if(!stats.writeFailures) {
            for(const {matrix,key,shape,offset} of items) if(!matrix)
              new Float32Array(q.data,offset,shape[0]).set(weights[key]);
            const write=qwenStore.write(qwenLayerKey(i),q.data,{},{transfer:true}).catch(()=>{
              stats.writeFailures++;
              progress('OPFS unavailable · streaming');
            });
            qwenWrites.push(write);
            if(qwenWrites.length>=2) await qwenWrites.shift();
          }
          keep=true;
          return weights;
        } finally {
          if(!usedFirst&&firstStream) firstStream.then(s=>s?.body?.cancel?.(),()=>{}).catch(()=>{});
          if(session) session.abort();
          if(!keep) arena.destroyAll();
        }
      }
      let y,inputIds,attentionMask,cropStart;
      if(!clip) {
        nextPreopen=preopenQwenLayer(0);
        nextPreopen.catch(()=>{});
      }
      try {
        const tokPath=clip?'tokenizer_2/tokenizer.json':'tokenizer/tokenizer.json';
        const tokFile=paths.get(tokPath);
        const tokKey=JSON.stringify([clip,identity(tokFile)]);
        let tok=tokenizerCache.get(tokKey);
        if(!tok) {
          progress(clip?'Loading CLIP tokenizer…':'Loading Qwen tokenizer…');
          tok=new (clip?ClipBpeTokenizer:QwenBpeTokenizer)(await json(tokPath));
          if(tokenizerCache.size>=2) tokenizerCache.delete(tokenizerCache.keys().next().value);
          tokenizerCache.set(tokKey,tok);
        } else {
          progress(clip?'Using cached CLIP tokenizer…':'Using cached Qwen tokenizer…');
        }
        ({inputIds,attentionMask,cropStart}=tok.encodePrompt(prompt,{padToMax:false}));
        const {blob,dtype,shape:[rows]}=dict.get(table),stride=blob.size/rows;
        const shared=[...dict].filter(([k])=>k!==table&&!k.startsWith(prefix));
        async function loadShared() {
          if(clip||shared.length!==1||shared[0][0]!=='model.norm.weight') return load(shared);
          const name='qwen_shared.k6w', key=shared[0][0];
          const cached=await cachedBlock(qwenStore,name);
          if(cached?.byteLength===shared[0][1].shape[0]*4) return {[key]:new Float32Array(cached)};
          const weights=await load(shared);
          qwenWrites.push(qwenStore.write(name,weights[key]).catch(()=>{stats.writeFailures++;}));
          return weights;
        }
        const encoder=new (clip?ClipLEncoder:Qwen25VLEncoder)({
          weights:await loadShared(),
          async loadEmbedding(ids) {
            const width=stride/(dtype==='F32'?4:2);
            const data=new Float32Array(ids.length*width),map=new Map();
            // Cache only the fixed template vocabulary. Match by ID even if the
            // tokenizer or template changes, never persist user prompt tokens.
            const name='qwen_template.k6w';
            const template=clip?[]:[...new Set(tok.encodePrompt('',{padToMax:false}).inputIds)];
            const cached=clip?null:await cachedBlock(qwenStore,name);
            const size=template.length*(width+1);
            const hit=cached?.byteLength===size*4 &&
              new Uint32Array(cached,0,template.length).every((id,i)=>id===template[i]);
            if(hit) template.forEach((id,i)=>map.set(id,new Float32Array(cached,4*(template.length+i*width),width)));
            const unique=[...new Set(ids)].filter(id=>!map.has(id)).sort((a,b)=>a-b);
            const items=unique.map(id=>{
              if(!Number.isInteger(id)||id<0||id>=rows) throw RangeError('Token '+id);
              return {id,blob:blob.slice(id*stride,(id+1)*stride)};
            });
            await readRanges(items,signal,({id},buf,offset)=>map.set(id,decodeFloats(buf,offset,stride,dtype)),256<<10);
            if(!clip&&!hit&&template.every(id=>map.has(id))) {
              const packed=new Float32Array(size);
              new Uint32Array(packed.buffer,0,template.length).set(template);
              template.forEach((id,i)=>packed.set(map.get(id),template.length+i*width));
              qwenWrites.push(qwenStore.write(name,packed).catch(()=>{stats.writeFailures++;}));
            }
            ids.forEach((id,i)=>data.set(map.get(id),i*width));
            return data;
          },
          async loadLayer(i) {
            signal?.throwIfAborted();
            progress((clip?'CLIP ':'Qwen ')+(i+1));
            if(clip) {
              // Cache one layer at a time. Token rows remain prompt-local.
              const layer=[...dict].filter(([k])=>k.startsWith(prefix+i+'.'));
              return unpackedWeights('text_encoder_2',layer.map(([key,{dtype,blob}])=>({key,dtype,blob})));
            }
            return loadQwenLayerStream(i);
          }
        });
        y=await encoder.encode(inputIds,{attentionMask});
      } finally {
        await cancelPreopen(nextPreopen);
        await Promise.all(qwenWrites);
      }
      if(!y.data.every(Number.isFinite)||y.telemetry.maxResidentLayers!==1) throw Error('Text encoder');
      if(clip) Object.assign(result,{pooled:y.pooled,clipIds:[...inputIds]});
      else {
        // Qwen is causal. Right padding cannot affect valid states, so append
        // masked rows after the encoder and keep the fixed DiT context.
        const length=pi&&config.textTokenPadding?QWEN_MAX_CROPPED_LENGTH:y.shape[1];
        const text=new Float32Array(length*config.inTextDim);
        text.set(y.data);
        const mask=pi?new Uint8Array(length).fill(1,0,y.shape[1]):null;
        Object.assign(result,{text,attentionMask:mask,shape:[1,length,config.inTextDim],
          valid:y.shape[1],ids:[...inputIds],cropStart,telemetry:y.telemetry});
      }
    }
    cachePrompt(promptKey,{
      ...result,
      text:new Float32Array(result.text),
      pooled:new Float32Array(result.pooled),
      attentionMask:result.attentionMask?new Uint8Array(result.attentionMask):null,
    });
    return result;
  }
  // Read ahead two shards in file order. Only the consumer may quantize,
  // publish or advance progress. Drain pending reads on abort or failure.
  async function prefetch(target,shards,consume) {
    const pending=[];
    let next=0;
    try {
      for(const shard of shards) {
        signal?.throwIfAborted();
        while(next<shards.length && pending.length<3)
          pending.push(cachedBlock(target,shards[next++].name).catch(error=>({error})));
        const data=await pending.shift();
        if(data?.error) throw data.error;
        signal?.throwIfAborted();
        await consume(shard,data);
      }
    } finally { await Promise.all(pending); }
  }

  // v2 complements the immutable v1 quantized blocks with dense, source-
  // precision sidecars shared by Q4 and INT8. A missing part only invalidates
  // its own shard. Do not retain gaps between tensors from Range responses.
  async function unpackedWeights(stage,items,onProgress) {
    const weights={};
    if(!items.length) return weights;
    const files=[...paths].filter(([p])=>p.startsWith(stage+'/')&&p.endsWith('.safetensors'));
    const layout=[files.map(([p,f])=>[p,f.size,f.lastModified]),
      items.map(({key,dtype,blob})=>[key,dtype,blob.offset,blob.size])];
    const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(JSON.stringify(layout)));
    const id=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');
    const target=new OpfsShardStore('lite-v2-'+stage+'-'+id);
    const shards=[];
    let shard;
    for(const item of items) {
      if(!shard||shard.size+item.blob.size>64<<20) {
        shard={name:shards.length+'.k6w',size:0,items:[]};
        shards.push(shard);
      }
      shard.items.push({...item,pos:shard.size});
      shard.size+=item.blob.size;
    }
    let done=0;
    await prefetch(target,shards,async ({name,size,items},data)=>{
      onProgress?.(++done,shards.length);
      const hit=data?.byteLength===size;
      if(!hit) {
        data=new ArrayBuffer(size);
        await readRanges(items,signal,({blob,pos},buf,off)=>{
          new Uint8Array(data,pos,blob.size).set(new Uint8Array(buf,off,blob.size));
        });
      }
      const mixed=items.some(x=>x.dtype!=='F32');
      for(const {key,dtype,blob,pos} of items) {
        const view=decodeFloats(data,pos,blob.size,dtype);
        weights[key]=mixed && view.buffer===data ? view.slice() : view;
      }
      if(!hit&&!stats.writeFailures) {
        try { await target.write(name,data); }
        catch { stats.writeFailures++; progress('OPFS unavailable · streaming'); }
      }
    });
    return weights;
  }

  async function dit() {
    const blocks=new Map(),floats=[];
    const pack=(k,s)=>s.length===2&&!/modulation|embedding/.test(k);
    for(const entry of index.transformer) {
      const [key,{shape,dtype,blob}]=entry;
      if(!pack(key,shape)) {
        floats.push({key,dtype,blob});
        continue;
      }
      const name=(key.match(/^\w+_blocks\.\d+\./)?.[0]??'root.')+'k6w';
      if(!blocks.has(name)) blocks.set(name,{name,entries:[]});
      blocks.get(name).entries.push(entry);
    }
    const weights=await unpackedWeights('transformer',floats,
      (i,n)=>progress('Loading unpacked weights '+i+' / '+n));
    const writes=[];
    let loaded=0;
    try {
      await prefetch(store,[...blocks.values()],async ({name,entries},prefetched)=>{
        progress('Loading weights '+(++loaded)+' / '+blocks.size);
        Object.assign(weights,await load(entries,pack,name,writes,{prefetched}));
      });
    } finally { await Promise.all(writes); }
    return weights;
  }
  async function codec(stage,{encodeOnly=false,onProgress}={}) {
    signal?.throwIfAborted();
    const key=JSON.stringify([...paths].filter(([p])=>p.startsWith(stage+'/')).map(([,f])=>identity(f)));
    const hit=codecCache.get(stage);
    if(!encodeOnly&&hit?.key===key) {
      codecCache.delete(stage);
      codecCache.set(stage,hit);
      clearTimeout(codecExpiry);
      codecExpiry=setTimeout(()=>codecCache.clear(),300000);
      return hit.weights;
    }
    const entries=[...index[stage]].filter(([k])=>{
      const path=k.replace(/^vae\./,'');
      return encodeOnly ? /^(encoder\.|quant_conv\.|data_mean$|data_std$)/.test(path)
        : !/^(encoder|quant_conv)\./.test(path);
    });
    const weights=await unpackedWeights(stage,entries.map(([key,{dtype,blob}])=>({key,dtype,blob})),onProgress);
    if(!encodeOnly) rememberCodec(stage,key,weights);
    return weights;
  }
  return {config,precision,encode,dit,stats,json,device:gpu.device,codec};
}
