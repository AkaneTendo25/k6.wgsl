import assert from 'node:assert/strict';
import suite from './index.js';

suite.contract('webgpu/device', 'initWebGPU', async init => {
  const ctx = await init();
  try {
    const { GpuArena, align256 } = await import('/src/webgpu/tensor.js');
    const arena = new GpuArena(ctx.device);
    const buf = await arena.upload(new Uint8Array([9, 8, 7]));
    const data = [...new Uint8Array(await arena.readback(buf, 3))];
    let rejected = 0;
    for (const probe of [
      () => arena.binding(buf, 4, 4),
      () => arena.alloc(ctx.limits.maxBufferSize + 1),
      () => arena.alloc(ctx.limits.maxStorageBufferBindingSize + 4),
    ]) {
      try { probe(); } catch (e) { if (e instanceof RangeError) rejected++; }
    }
    const live = arena.allocatedBytes;
    arena.destroyAll();
    const limits = {};
    for (const key in ctx.limits) if (typeof ctx.limits[key] === 'number') limits[key] = ctx.limits[key];
    return { fallback: ctx.info.isFallbackAdapter, vendor: ctx.info.vendor, limits,
      features: [...ctx.features], data, rejected, live, peak: arena.peakBytes,
      remaining: arena.allocatedBytes, aligned: align256(2 ** 31 - 1) };
  } finally { ctx.destroy(); }
}, result => {
  console.log(JSON.stringify(result));
  assert.equal(result.fallback, false);
  assert.ok(result.vendor && result.limits.maxBufferSize >= 2 ** 31);
  assert.deepEqual(result.data, [9, 8, 7]);
  assert.deepEqual([result.rejected, result.live, result.peak, result.remaining, result.aligned],
    [3, 256, 512, 0, 2 ** 31]);
});

suite.contract('dit/config', 'K6LiteConfig', (Lite, { K6PiFlowConfig }) =>
  [new Lite(), new K6PiFlowConfig()], configs => {
  for (const [i, c] of configs.entries()) {
    assert.ok(c.fixModulation && c.crossGates && c.caRope);
    assert.deepEqual(c.axesDims, [16, 24, 24]);
    assert.deepEqual(c.scaleFactor, [1, 2, 2]);
    assert.equal(c.audioFreqsScaling, 0.144);
    assert.deepEqual([c.outVisualDimBase, c.outAudioDimBase, c.outVisualDimExpanded,
      c.outAudioDimExpanded, c.audioScalingFactor, c.nGrid],
      i ? [16, 40, 160, 400, 0.417, 10] : [16, 40, 16, 40, 0.5302, 1]);
  }
});

suite.contract('io/safetensors', 'parseSafetensorsHeader', async (parse, io) => {
  const { OpfsShardStore } = await import('/src/io/opfs_store.js');
  const store = new OpfsShardStore(crypto.randomUUID(), { maxShardBytes: 37 });
  const metadata = { source: 'проверка', seed: '42' };
  const blob = io.serializeSafetensors({
    x: { dtype: 'F32', shape: [3], data: new Float32Array([1.25, -2, 3]) },
    y: { dtype: 'BF16', shape: [2], data: new Uint16Array([0x3f80, 0xc020]) },
  }, metadata);
  try {
    const header = await parse(blob);
    const manifest = await store.write('layer.k6w', blob, header);
    const reopened = new OpfsShardStore(store.namespace);
    const restored = await reopened.read('layer.k6w');
    const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    const bytes = async b => [...new Uint8Array(await b.arrayBuffer())];
    const chunks = [];
    await io.streamSafetensorsTensors(restored, c => chunks.push([c.name, c.byteOffset, ...c.data]),
      { chunkBytes: 5 });
    const exact = equal(await parse(restored), header) && equal(await bytes(blob), await bytes(restored));
    const copy = await reopened.manifest('layer.k6w');
    const names = await reopened.list();
    await reopened.delete('layer.k6w');
    let rejected = 0;
    for (const invalid of [blob.slice(0, 7), blob.slice(0, -1), new Blob([blob, 'x'])]) {
      try { await parse(invalid); } catch (e) { if (e instanceof RangeError) rejected++; }
    }
    return { header, chunks, names, remaining: await reopened.list(), rejected,
      split: manifest.parts.length === Math.ceil(blob.size / 37) && manifest.parts.length > 1,
      exact: exact && equal(copy.metadata, header) };
  } finally { await store.clear(); }
}, ({ header, chunks, names, remaining, rejected, split, exact }) => {
  assert.ok(split && exact);
  assert.equal(rejected, 3);
  assert.deepEqual(names, ['layer.k6w']);
  assert.deepEqual(remaining, []);
  assert.equal(header.headerSize % 8, 0);
  assert.equal(header.dataOffset, header.headerSize + 8);
  assert.deepEqual(header.metadata, { source: 'проверка', seed: '42' });
  assert.deepEqual(header.tensors, {
    x: { dtype: 'F32', shape: [3], data_offsets: [0, 12] },
    y: { dtype: 'BF16', shape: [2], data_offsets: [12, 16] },
  });
  assert.deepEqual(chunks, [['x', 0, 1.25], ['x', 4, -2], ['x', 8, 3], ['y', 0, 1, -2.5]]);
});

suite.contract('io/quantize_gpu','quantizeBatchGPU',async quantize=>{
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const {GpuArena}=await import('/src/webgpu/tensor.js');
  const gpu=await initWebGPU(),arena=new GpuArena(gpu.device);
  try {
    const n=(16<<20)/4;
    const values=new Float32Array(n+33);
    values.fill(8,1,n+1);
    values.fill(-16,n+1);
    const {data,submitWallMs}=await quantize(arena,[
      {input:values.subarray(1),shape:[n+32],format:'q4_0'},
      {input:new Float32Array(32).fill(127),shape:[32],format:'int8'},
    ],true);
    const scales=new Float32Array(data,(n+32)/2,n/32+1);
    return [submitWallMs.length>=2,scales[0],scales.at(-2),scales.at(-1),
      new Uint8Array(data)[n/2],new Uint8Array(data).at(-5),new Float32Array(data).at(-1)];
  } finally {arena.destroyAll();gpu.destroy();}
},result=>assert.deepEqual(result,[true,-1,-1,2,136,127,1]));

suite.contract('io/quantize_gpu', 'quantizeTensorGPU', async quantize => {
  const { initWebGPU } = await import('/src/webgpu/device.js');
  const { GpuArena } = await import('/src/webgpu/tensor.js');
  const { OpfsShardStore } = await import('/src/io/opfs_store.js');
  const io = await import('/src/io/safetensors.js');
  let seed = 42;
  const random = () => ((seed = Math.imul(1664525, seed) + 1013904223 >>> 0) + 0.5) / 2 ** 32;
  const x = Float32Array.from({ length: 256 ** 2 }, () =>
    Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random()));
  const shape = [256, 256];
  const blob = io.serializeSafetensors({
    f32: { dtype: 'F32', shape, data: x },
    bf16: { dtype: 'BF16', shape, data: Uint16Array.from(new Uint32Array(x.buffer), n => n >>> 16) },
    f16: { dtype: 'F16', shape, data: Float16Array.from(x) },
  });
  const ctx = await initWebGPU(), arena = new GpuArena(ctx.device);
  const store = new OpfsShardStore(crypto.randomUUID());
  const scores = {};
  try {
    await io.streamSafetensorsTensors(blob, async ({ name: dtype, data }) => {
      for (const format of ['q4_0', 'int8']) {
        const packed = await quantize(ctx, data, { shape, format, dtype, groupSize: 32 });
        try {
          const decoded = await packed.dequantize();
          const power = x.reduce((s, v) => s + v ** 2, 0);
          const noise = x.reduce((s, v, i) => s + (v - decoded[i]) ** 2, 0);
          scores[dtype + '/' + format] = 10 * Math.log10(power / noise);
          const bytes = new Blob([await arena.readback(packed.weights, packed.weightBytes),
            await arena.readback(packed.scales, packed.scaleBytes)]);
          const path = dtype + '-' + format + '.k6cache';
          await store.write(path, bytes, { shape, format, dtype });
          const copy = new Uint8Array(await (await store.read(path)).arrayBuffer());
          if (copy.length !== bytes.size || new Uint8Array(await bytes.arrayBuffer()).some((v,i) => v !== copy[i])) {
            throw new Error('OPFS packed bytes differ');
          }
        } finally { packed.destroy(); }
      }
    }, { output: 'raw' });
    return scores;
  } finally { arena.destroyAll(); ctx.destroy(); await store.clear(); }
}, scores => {
  console.log('SQNR dB', scores);
  for (const dtype of ['f32', 'bf16', 'f16']) {
    assert.ok(scores[dtype + '/q4_0'] >= 18);
    assert.ok(scores[dtype + '/int8'] >= 40);
  }
});

suite.contract('io/quantize_gpu', 'runKernelBenchmark', async run => {
  const { initWebGPU } = await import('/src/webgpu/device.js');
  const ctx = await initWebGPU();
  ctx.device.pushErrorScope('validation');
  try {
    const result = await run(ctx);
    const error = await ctx.device.popErrorScope();
    if (error) throw new Error(error.message);
    return result;
  } finally { ctx.destroy(); }
}, ({ results, hasTimestampQuery, deviceLost }) => {
  assert.equal(deviceLost, false);
  console.log(JSON.stringify(results.map(({ submitWallMs, ...stats }) => stats)));
  assert.equal(results.length, 6);
  for (const length of [1280, 3136]) {
    for (const op of ['q4_0', 'int8', 'flashAttention']) {
      const r = results.find(r => r.length === length && r.op === op);
      assert.equal(r.heads, op === 'flashAttention' ? 16 : 1);
      assert.equal(r.nonFinite, 0);
      assert.ok(r.maxSampleError < 1e-3, JSON.stringify(r));
      assert.equal(r.submitWallMs.length, r.batches);
      assert.equal(r.maxSubmitWallMs, Math.max(...r.submitWallMs));
      assert.ok(r.maxSubmitWallMs > 0 && r.maxSubmitWallMs < 100, JSON.stringify(r));
      assert.ok(Number.isFinite(r.tflops) && r.tflops > 0);
      if (hasTimestampQuery) assert.ok(r.gpuTimestampMs > 0);
      else assert.equal(r.gpuTimestampMs, null);
    }
  }
});


suite.contract('webgpu/ops','withBlockCache',async (withCache,{getRuntime,releaseRuntime,runBlock})=>{
  const runtime=getRuntime(),ctx=await runtime,{device}=ctx.gpu;
  const inputs=[new Float32Array([1,2,3,4]),new Float32Array([5,6,7,8])];
  const weights=Object.fromEntries(inputs.map((data,i)=>['visual_transformer_blocks.'+i+'.weight',data]));
  const results=[];
  try {
    for(const budget of [0,256,512,1024]) {
      const stats={},values=[];
      ctx.weightBudget=budget;
      let slot,allocations=0;
      const create=device.createBuffer.bind(device);
      if(budget===1024) device.createBuffer=options=>{
        if(++allocations===2) throw new RangeError('allocation failed');
        return create(options);
      };
      try {
        await withCache({modelDim:256},async cache=>{
          slot=cache('decoder');
          for(let step=0;step<2;step++) for(const data of inputs) {
            const {x}=await runBlock(({put})=>({x:put(data)}),slot);
            values.push(...x);
          }
        },weights,stats);
      } finally { if(budget===1024) delete device.createBuffer; }
      results.push({...stats,values,remaining:slot.arena.allocatedBytes});
    }
    return results;
  } finally { releaseRuntime(runtime); }
},results=>{
  assert.deepEqual(results.map(x=>[x.mode,x.residentBytes,x.uploadBytes]),[
    ['stream',0,64],['partial',256,48],['resident',512,32],['stream',0,64],
  ]);
  assert.equal(results[3].fallback,'RangeError');
  for(const x of results) {
    assert.equal(x.remaining,0);
    assert.deepEqual(x.values,[1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8]);
  }
});

suite.contract('io/real_loader','taehvWeights',async (load,{RemoteSliceFile})=>{
  const {serializeSafetensors}=await import('/src/io/safetensors.js');
  const names=Array.from({length:80},(_,i)=>'decoder.'+(79-i));
  const file=serializeSafetensors(Object.fromEntries(names.map((name,i)=>
    [name,{dtype:'F32',shape:[512],data:new Float32Array(512).fill(i)}])));
  const remote=new RemoteSliceFile({path:'test',url:'/weights/test',size:file.size});
  const fetch=globalThis.fetch;
  let calls=0,active=0,peak=0,bad=false;
  try {
    globalThis.fetch=async (_,options)=>{
      calls++;
      peak=Math.max(peak,++active);
      const [start,end]=options.headers.Range.slice(6).split('-').map(Number);
      const body=await file.slice(start,end+1).arrayBuffer();
      active--;
      return new Response(body,{status:206,headers:{
        'Content-Range':'bytes '+start+'-'+end+'/'+(file.size+Number(bad)),
      }});
    };
    const weights=await load(remote);
    const cached=await load(remote);
    const picked=await load(file);
    const match=names.every((name,i)=>weights[name][511]===i&&picked[name][511]===i);
    const count=calls;
    bad=true;
    const rejected=await remote.slice(-4).arrayBuffer().then(()=>false,e=>/Invalid weight range/.test(e.message));
    bad=false;
    // Verify inactivity timeout + automatic retry recovers cleanly from a stalled first attempt.
    let stallCalls=0;
    const origWarn=console.warn;
    console.warn=()=>{};
    try {
      globalThis.fetch=async (_,options)=>{
        stallCalls++;
        const [start,end]=options.headers.Range.slice(6).split('-').map(Number);
        if(stallCalls===1) {
          return new Promise((_,reject)=>{
            options.signal?.addEventListener('abort',()=>reject(options.signal.reason),{once:true});
          });
        }
        return new Response(await file.slice(start,end+1).arrayBuffer(),{status:206,headers:{
          'Content-Range':'bytes '+start+'-'+end+'/'+file.size,
        }});
      };
      const recovered=await remote.slice(0,16).arrayBuffer({timeoutMs:60,retries:1});
      return {match,count,peak,same:cached===weights,rejected,recoveredBytes:recovered.byteLength,stallCalls};
    } finally { console.warn=origWarn; }
  } finally { globalThis.fetch=fetch; }
},r=>assert.deepEqual(r,{match:true,count:2,peak:1,same:true,rejected:true,recoveredBytes:16,stallCalls:2}));

suite.contract('io/quantize_gpu','createQuantizeSession',async (createSession,{quantizeBatchGPU})=>{
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const {GpuArena}=await import('/src/webgpu/tensor.js');
  const {OpfsShardStore}=await import('/src/io/opfs_store.js');
  const ctx=await initWebGPU(), a1=new GpuArena(ctx.device), a2=new GpuArena(ctx.device);
  const store=new OpfsShardStore(crypto.randomUUID());
  try {
    const raw=new Uint16Array(256*256);
    for(let i=0;i<raw.length;i++) raw[i]=((i*2654435761)>>>16)&0x7fff;
    const bytes=new Uint8Array(raw.buffer);
    const batch=await quantizeBatchGPU(a1,[
      {input:bytes,shape:[256,256],format:'q4_0',dtype:'bf16'},
      {input:bytes.subarray(0,64*128*2),shape:[64,128],format:'q4_0',dtype:'bf16'},
    ],true);
    const session=await createSession(a2,[
      {shape:[256,256],format:'q4_0',dtype:'bf16'},
      {shape:[64,128],format:'q4_0',dtype:'bf16'},
    ],true);
    const step=4096*4; // 16 KiB aligned chunks (< full matrix)
    for(let off=0;off<bytes.byteLength;off+=step)
      await session.push(0,off,bytes.subarray(off,Math.min(bytes.byteLength,off+step)));
    await session.push(1,0,bytes.subarray(0,64*128*2));
    const streamed=await session.finish();
    const u1=new Uint8Array(batch.data), u2=new Uint8Array(streamed.data);
    const bitExact=u1.length===u2.length&&u1.every((v,i)=>v===u2[i]);
    const copy=streamed.data.slice(0);
    await store.write('streamed.k6w',copy,{},{transfer:true});
    const restored=new Uint8Array(await (await store.read('streamed.k6w')).arrayBuffer());
    const opfsExact=restored.length===u1.length&&restored.every((v,i)=>v===u1[i]);
    return {bitExact,opfsExact,transferred:copy.byteLength===0};
  } finally { a1.destroyAll(); a2.destroyAll(); ctx.destroy(); await store.clear(); }
},r=>assert.deepEqual(r,{bitExact:true,opfsExact:true,transferred:true}));

suite.contract('io/quantize_gpu','createQuantizeSession',async createSession=>{
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const {GpuArena}=await import('/src/webgpu/tensor.js');
  const {OpfsShardStore}=await import('/src/io/opfs_store.js');
  const gpu=await initWebGPU(),arena=new GpuArena(gpu.device);
  const store=new OpfsShardStore(crypto.randomUUID());
  try {
    const n=32*32, matrixBytes=n/2+n/8;
    const vectors=Float32Array.from({length:64},(_,i)=>(i-17)/16);
    const session=await createSession(arena,[{shape:[32,32],format:'q4_0'}],true);
    await session.push(0,0,new Uint8Array(new Float32Array(n).fill(1).buffer));
    const {data}=await session.finish(vectors.byteLength);
    new Float32Array(data,matrixBytes).set(vectors);
    const key='qwen_layer_0.k6w';
    await store.write(key,data,{},{transfer:true});
    const cached=await (await new OpfsShardStore(store.namespace).read(key)).arrayBuffer();
    return cached.byteLength===matrixBytes+vectors.byteLength &&
      new Uint32Array(cached,0,n/8).every(w=>w===0x88888888) &&
      new Float32Array(cached,n/2,n/32).every(s=>s===-.125) &&
      new Float32Array(cached,matrixBytes).every((v,i)=>v===vectors[i]);
  } finally { arena.destroyAll();gpu.destroy();await store.clear(); }
},ok=>assert.equal(ok,true));

suite.contract('io/real_loader','openLite',async (open,{RemoteSliceFile})=>{
  const {serializeSafetensors}=await import('/src/io/safetensors.js');
  const {OpfsShardStore}=await import('/src/io/opfs_store.js');
  const matrix=(m,n)=>({shape:[m,n],dtype:'BF16',data:new Uint16Array(m*n)});
  const file=serializeSafetensors({
    'out_layer.out_layer.weight':matrix(64,1792),
    'audio_out_layer.out_layer.weight':matrix(40,896),
    'visual_blocks.0.norm':{dtype:'BF16',shape:[3],data:new Uint16Array([0x8000,0x3fc0,0xc040])},
    'visual_blocks.0.bias':{dtype:'F16',shape:[2],data:new Uint16Array([0x3c00,0x8000])},
    'modulation.weight':{dtype:'F32',shape:[1,2],data:new Float32Array([-0,Math.PI])}
  });
  const remote=new RemoteSliceFile({path:'transformer/diffusion_pytorch_model.safetensors',
    url:'/weights/test',size:file.size,lastModified:Date.now()});
  const config=(name,json)=>new File([JSON.stringify(json)],name+'/config.json');
  const files=[remote,config('transformer',{}),config('vae',{scaling_factor:0.476986}),
    config('audio_vae',{scaling_factor:0.5302})];
  const store=new OpfsShardStore('lite-v1-q4_0-'+file.size+'-'+remote.lastModified);
  const bytes=new Uint8Array((64*1792+40*896)*5/8);
  bytes.forEach((_,i)=>bytes[i]=i%127);
  const fetch=globalThis.fetch;
  let calls=0;
  try {
    await store.write('root.k6w',bytes);
    globalThis.fetch=async (url,options)=>{
      if(url!==remote.url) return fetch(url,options);
      calls++;
      const [a,b]=options.headers.Range.slice(6).split('-').map(Number);
      return new Response(file.slice(a,b+1),{status:206,headers:{'Content-Range':'bytes '+a+'-'+b+'/'+file.size}});
    };
    const results=[];
    for(let i=0;i<2;i++) {
      const lite=await open(files);
      calls=0;
      const w=await lite.dit();
      const bits=k=>Array.from(new Uint32Array(w[k].buffer,w[k].byteOffset,w[k].length));
      const packed=new Uint8Array(w['out_layer.out_layer.weight'].weight.buffer);
      results.push([calls,lite.stats.hits,lite.stats.quantized,
        packed.length===bytes.length&&bytes.every((x,j)=>packed[j]===x),
        bits('visual_blocks.0.norm'),bits('visual_blocks.0.bias'),bits('modulation.weight')]);
    }
    return results;
  } finally {globalThis.fetch=fetch;await store.clear();}
},rows=>{
  assert.ok(rows[0][0]>0);
  for(const [i,row] of rows.entries()) assert.deepEqual(row,[i?0:rows[0][0],2,0,true,
    [0x80000000,0x3fc00000,0xc0400000],[0x3f800000,0x80000000],[0x80000000,0x40490fdb]]);
});

suite.contract('io/real_loader','openLite',async (open,{RemoteSliceFile})=>{
  const {serializeSafetensors}=await import('/src/io/safetensors.js');
  const {Qwen25VLEncoder}=await import('/src/encoders/qwen25_vl.js');
  const {ClipLEncoder}=await import('/src/encoders/clip_l.js');
  const {QwenBpeTokenizer}=await import('/src/tokenizers/bpe_qwen.js');
  const {ClipBpeTokenizer}=await import('/src/tokenizers/bpe_clip.js');
  const matrix=(m,n)=>({shape:[m,n],dtype:'BF16',data:new Uint16Array(m*n)});
  const tensorFile=(path,tensors)=>new File([serializeSafetensors(tensors)],path);
  const json=(path,value)=>new File([JSON.stringify(value)],path);
  const files=[
    json('transformer/config.json',{}),json('vae/config.json',{scaling_factor:0.476986}),
    json('audio_vae/config.json',{scaling_factor:0.5302}),
    ...['tokenizer','tokenizer_2'].map(path=>json(path+'/tokenizer.json',{vocab:{},merges:[]})),
    tensorFile('transformer/diffusion_pytorch_model.safetensors',{
      'out_layer.out_layer.weight':matrix(64,1792),'audio_out_layer.out_layer.weight':matrix(40,896)
    }),
    tensorFile('text_encoder/model.safetensors',{'model.embed_tokens.weight':matrix(2,2)})
  ];
  const layer='encoder.layers.0.weight';
  const file=serializeSafetensors({'embeddings.token_embedding.weight':matrix(2,2),
    [layer]:{shape:[2],dtype:'F32',data:new Float32Array([1,-3])}});
  const path='text_encoder_2/model.safetensors',url='/weights/clip',stamp=Date.now();
  const fetch=globalThis.fetch, saved=[];
  function replace(proto,key,fn) {
    const old=proto[key];
    saved.push(()=>proto[key]=old);
    proto[key]=fn;
  }
  let reads=0;
  try {
    // Exercise the real layer loader without running either transformer.
    for(const Tokenizer of [QwenBpeTokenizer,ClipBpeTokenizer])
      replace(Tokenizer.prototype,'encodePrompt',()=>({inputIds:[0]}));
    replace(Qwen25VLEncoder.prototype,'encode',async()=>({shape:[1,1,1],data:[0],telemetry:{maxResidentLayers:1}}));
    replace(ClipLEncoder.prototype,'encode',async function(){
      const pooled=(await this.options.loadLayer(0))[layer];
      return {data:pooled,pooled,telemetry:{maxResidentLayers:1}};
    });
    globalThis.fetch=async (u,o)=>{
      if(u!==url) return fetch(u,o);
      reads++;
      const [a,b]=o.headers.Range.slice(6).split('-').map(Number);
      return new Response(file.slice(a,b+1),{status:206,headers:{'Content-Range':'bytes '+a+'-'+b+'/'+file.size}});
    };
    const results=[];
    for(const [i,lastModified] of [stamp,stamp,stamp+1].entries()) {
      const lite=await open([...files,new RemoteSliceFile({path,url,size:file.size,lastModified})]);
      reads=0;
      const {pooled}=await lite.encode('prompt '+i);
      results.push([reads,...pooled]);
    }
    return results;
  } finally {globalThis.fetch=fetch;for(const restore of saved) restore();}
},rows=>assert.deepEqual(rows,[[1,1,-3],[0,1,-3],[1,1,-3]]));
