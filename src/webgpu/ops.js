// @ts-check
import { initWebGPU } from './device.js';
import { align256, GpuArena } from './tensor.js';
import { PipelineCache } from './pipeline_cache.js';

let runtime;
const uniformParams = new WeakMap();
export function getRuntime() {
  if (runtime) return runtime;
  const reset = () => { if (runtime === pending) runtime = undefined; };
  const pending = initWebGPU().then(gpu => {
    gpu.device.lost.then(reset);
    return {gpu, cache:new PipelineCache(gpu.device)};
  }, error => { reset(); throw error; });
  return runtime = pending;
}

export function releaseRuntime(current) {
  if (current === runtime) runtime = undefined;
  current.then(({gpu}) => gpu.destroy(), () => {});
}

const tiledAttention = gpu => gpu.hasSubgroups && gpu.limits.maxComputeWorkgroupStorageSize >= 16384;
// Two FP32 panels plus the workgroup row allocator.
const attentionPanel = gpu => gpu.limits.maxComputeWorkgroupStorageSize >= 16400 ? 512 : 256;
// The reduction kernel maps exactly one 32-lane subgroup to each workgroup.
const warp32 = gpu => gpu.hasSubgroups && gpu.info?.subgroupMinSize===32 && gpu.info.subgroupMaxSize===32;
// Two padded vec4 arrays. Keep the masked depth-16 path for partial blocks.
function thinOptions(gpu,TILE,inner) {
  const capacity=gpu.limits.maxComputeWorkgroupStorageSize;
  const fits=depth=>inner%depth===0 && 2*16*(TILE/4+1)*depth<=capacity;
  const DEPTH=fits(32)?32:16;
  return {TILE,DEPTH};
}
const fitsGemm = gpu => gpu.limits.maxComputeWorkgroupStorageSize >= 2*528*16;

export async function prepareDiTKernels() {
  const {cache,gpu}=await getRuntime();
  await Promise.all([
    ...['qmatmul_fwd','qmatmul_bwd','norms_adaln','activations','rope','adamw','dit_layout']
      .map(shader=>cache.get(shader+'.wgsl')),
    warp32(gpu) && cache.get('qmatmul_warp.wgsl'),
    cache.get('lora_grad.wgsl'),
    ...[0,1].map(TRANSPOSE=>cache.get('lora_projection.wgsl',{constants:{TRANSPOSE}})),
    cache.get('dit_layout.wgsl',{entryPoint:'vectors'}),
    ...['ln_adaln','residual','rms_transpose'].map(entryPoint=>cache.get('dit_fused.wgsl',{entryPoint})),
    cache.get('activations.wgsl',{entryPoint:'mean'}),
    cache.get('activations.wgsl',{entryPoint:'gelu'}),
    ...[0,1,2,3].flatMap(TYPE=>fitsGemm(gpu) ? [
      cache.get('qmatmul_tiled.wgsl',{constants:{TYPE,ROW_SCALE:0}}),
      ...(TYPE===3 ? [32,64,128] : [64,128]).map(TILE=>
        cache.get('qmatmul_tiled_bwd.wgsl',{constants:{TYPE,GROUP32:+(TYPE===2),TILE}})),
    ] : []),
    fitsGemm(gpu) && cache.get('qmatmul_tiled.wgsl',{constants:{TYPE:2,ROW_SCALE:1}}),
    ...[32,64].map(TILE=>fitsGemm(gpu) &&
      cache.get('qmatmul_thin.wgsl',{constants:thinOptions(gpu,TILE,3584)})),
    cache.get('flash_attn_fwd.wgsl',{constants:{BLOCKS:1}}),
    ...[16,32].flatMap(WIDTH=>[0,1,2,3].map(MASKED=>tiledAttention(gpu) &&
      cache.get('flash_attn_tiled.wgsl',{constants:{WIDTH,MASKED,PANEL:attentionPanel(gpu)}}))),
    ...['delta','main'].map(entryPoint=>cache.get('flash_attn_bwd.wgsl',{entryPoint,constants:{BLOCKS:1}})),
  ]);
}
const ceil = Math.ceil;
const f = value => new Uint32Array(new Float32Array([value]).buffer)[0];
const check = condition => { if (!condition) throw new RangeError('Invalid tensor shape or options'); };

// One arena per call. Intermediate projections, normalized QKV and softmax
// statistics stay on the GPU. Only requested results cross the readback boundary.
async function run(options, operation) {
  if (options.batch) return operation(options.batch);
  const context = await getRuntime();
  const { gpu, cache } = context;
  const { device } = gpu;
  const slot = options.slot;
  const arena = slot?.arena ?? new GpuArena(device);
  if(slot) slot.arena=arena;
  let allocation=0, command=0, stream=0;
  function reserve(bytes,usage,streamed=false) {
    if(!slot) return arena.alloc(bytes,usage);
    const pool=streamed?slot.stream:slot.buffers;
    const i=streamed?stream++:allocation++;
    const old=pool[i];
    if(old && old.bytes===bytes && old.usage===usage) return old.buffer;
    if(old) arena.destroy(old.buffer);
    const buffer=arena.alloc(bytes,usage);
    pool[i]={buffer,bytes,usage};
    return buffer;
  }
  const sizes = new Map();
  const times = [];
  const uploads = new Map();
  let externalBytes=0;
  let encoder, pass, cost = 0;
  // Keep only one submission in flight, including the final state copies.
  // Reusing a resident slot must not extend the preceding GPU workload.
  const recovery=slot?.recovery ?? options.resident?.recovery;
  const budgetFor = target => options.resident ? Math.min(target,recovery?.resident ?? 1e9) : target;
  let lastShader, uploadBytes=0;
  function observe(wallMs,charged=cost) {
    const hidden=globalThis.document?.hidden===true;
    if(recovery) {
      const {stats}=recovery;
      stats.submits=(stats.submits??0)+1;
      // Start resident blocks conservatively. Grow only after a sustained
      // run of fast compute submits, including underfilled range tails.
      const current=budgetFor(context.workBudget);
      const limit=options.resident ? Math.min(1.5e9,recovery.limit) : recovery.limit;
      if(hidden || wallMs>=40) recovery.fast=0;
      else if(charged>0 && current<limit && ++recovery.fast>=32) {
        const next=Math.min(limit,Math.floor(current*1.25));
        if(options.resident) recovery.resident=Math.max(recovery.resident,next);
        if(context.workBudget<next) context.workBudget=next;
        recovery.fast=0;
        stats.recoveries=(stats.recoveries??0)+1;
      }
    }
    if(context.maxSubmitWallMs!==undefined)
      context.maxSubmitWallMs=Math.max(context.maxSubmitWallMs,wallMs);
    context.maxComputeSubmitMs=Math.max(context.maxComputeSubmitMs??0,wallMs);
    // The fence includes preceding queue writes and host callback latency.
    // A large first-use upload is not a sample of steady-state compute.
    const uploading=uploadBytes>=1<<20;
    uploadBytes=0;
    if(hidden || (uploading && wallMs<=300)) return;
    if(recovery && recovery.probe) {
      // A single late callback provisionally halves the next range. Restore
      // promptly on a fast, nonempty probe. Repeated delays keep the cut.
      if(!charged && wallMs<=300) return;
      if(wallMs<40) {
        context.workBudget=recovery.probe;
        recovery.fast=0;
      }
      recovery.probe=0;
      if(wallMs<=300) return;
    }
    if(wallMs>=90) {
      if(recovery && wallMs<=300 && context.workBudget>32e6) recovery.probe=context.workBudget;
      if(recovery) recovery.stats.throttles=(recovery.stats.throttles??0)+1;
      const active = budgetFor(context.workBudget ?? 32e6);
      context.workBudget = Math.max(32e6, Math.floor(active * 0.5));
      console.warn('Slow GPU submit',{wallMs,shader:lastShader,workBudget:context.workBudget});
    }
  }
  async function submit(commands,charged=cost) {
    const start=performance.now();
    device.queue.submit([commands]);
    await device.queue.onSubmittedWorkDone();
    const elapsed=performance.now()-start;
    observe(elapsed,charged);
    if(gpu.lost) throw new Error('WebGPU device lost: '+gpu.lost.message);
    return elapsed;
  }
  async function flush() {
    if (!encoder) return;
    pass.end();
    await submit(encoder.finish());
    encoder = undefined;
    cost = 0;
  }
  function alloc(n) {
    const buffer = reserve(n * 4,undefined);
    sizes.set(buffer, n);
    if (options.record) Object.assign(buffer, { length:n });
    return buffer;
  }
  function put(data, count = data.length) {
    check(data.length === count && count > 0);
    if (sizes.has(data)) return data;
    if (data instanceof GPUBuffer) {
      // The layer loader owns these packed buffers until runBlock completes.
      if(options.memory && !uploads.has(data)) {
        externalBytes+=data.size;
        uploads.set(data,data);
      }
      return data;
    }
    const persistent=slot?.weights?.get(data);
    if(persistent?.buffer) {
      if(!persistent.ready) {
        device.queue.writeBuffer(persistent.buffer,0,data);
        uploadBytes+=data.byteLength;
        persistent.ready=true;
        persistent.buffer.length=data.length;
        slot.stats.uploadBytes+=data.byteLength;
      }
      return persistent.buffer;
    }
    if (uploads.has(data)) return uploads.get(data);
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const buffer = persistent?reserve(bytes.length,undefined,true):alloc(ceil(bytes.length / 4));
    if(persistent) {
      buffer.length=data.length;
      slot.stats.uploadBytes+=bytes.length;
    }
    if (bytes.length % 4) {
      const padded = new Uint8Array(ceil(bytes.length / 4) * 4);
      padded.set(bytes);
      device.queue.writeBuffer(buffer, 0, padded);
    } else device.queue.writeBuffer(buffer, 0, bytes);
    uploadBytes+=bytes.length;
    if (options.record) uploads.set(data,buffer);
    return buffer;
  }
  const dummy = alloc(1);
  async function dispatch(shader, groups, params, buffers, work = 128, entryPoint = 'main', constants = {}) {
    const pipeline = await cache.get(shader + '.wgsl', { entryPoint, constants });
    // Bound both the workgroup count and the inner-loop work per submission.
    const budget=()=>budgetFor(context.workBudget ?? 32e6);
    const chunk=()=>Math.max(1,Math.min(65535,Math.floor(budget()/work)));
    // Re-evaluate the range after each wait. For small budgets or very
    // large portable kernels, reuse one uniform across completed submits.
    // The 65535 workgroup limit alone never requires a queue wait. Keep
    // cheap ranges together even after recovering from a throttle.
    const record=options.record && (groups*work<=budget() ||
      (context.workBudget>=4e9 && shader!=='qmatmul_fwd' && shader!=='flash_attn_bwd'));
    if(!record) {
      await flush();
      return recordRange(0,groups);
    }
    for(let start=0;start<groups;) {
      if(cost+Math.min(chunk(),groups-start)*work>budget()) await flush();
      const count=Math.min(chunk(),groups-start);
      await recordRange(start,count);
      start+=count;
    }
    async function recordRange(base,groups) {
      const uniform = reserve(256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const index=command++;
      const old=slot?.commands[index];
      let bindGroup=old?.bindGroup;
      if(!old||old.pipeline!==pipeline||old.uniform!==uniform||
         old.buffers.length!==buffers.length||buffers.some((b,i)=>b!==old.buffers[i])) {
        const entries = [{ binding: 0, resource: { buffer: uniform } }];
        buffers.forEach((buffer, i) => {
          if (buffer) entries.push({ binding: i + 1, resource: arena.binding(buffer) });
        });
        bindGroup=device.createBindGroup({ layout:pipeline.getBindGroupLayout(0),entries });
        if(slot) slot.commands[index]={pipeline,uniform,buffers,bindGroup};
      }
      if (record) {
        lastShader=shader;
        if(!encoder) {
          encoder=device.createCommandEncoder();
          pass=encoder.beginComputePass();
        }
        const last=uniformParams.get(uniform);
        if(!last||last.length!==params.length+1||last[0]!==base||params.some((p,i)=>p!==last[i+1])) {
          const values=new Uint32Array([base,...params]);
          device.queue.writeBuffer(uniform,0,values);
          if(slot) uniformParams.set(uniform,values);
        }
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,bindGroup);
        pass.dispatchWorkgroups(groups);
        cost += groups*work;
        return;
      }
      lastShader=shader;
      uniformParams.delete(uniform);
      for(let start=0;start<groups;) {
        const count=Math.min(chunk(),groups-start);
        const encoder=device.createCommandEncoder();
        device.queue.writeBuffer(uniform,0,new Uint32Array([start,...params]));
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,bindGroup);
        pass.dispatchWorkgroups(count);
        pass.end();
        times.push(await submit(encoder.finish(),count*work));
        start+=count;
      }
      if(!slot) arena.destroy(uniform);
    }
  }
  try {
    const outputs = await operation({ gpu, alloc, put, dummy, dispatch });
    const result = {};
    if(options.resident) {
      // Copy after all reads of the previous state, before recycling scratch.
      const state=options.resident;
      state.arena??=new GpuArena(device);
      state.outputs??=new Map();
      if(encoder) pass.end();
      const copy=encoder??device.createCommandEncoder();
      for(const [name,b] of Object.entries(outputs)) {
        let target=state.outputs.get(name);
        if(target?.length!==b.length) {
          if(target) state.arena.destroy(target);
          target=Object.assign(state.arena.alloc(b.length*4),{length:b.length});
          state.outputs.set(name,target);
        }
        copy.copyBufferToBuffer(put(b),0,target,0,b.length*4);
        result[name]=target;
      }
      await submit(copy.finish());
      return result;
    }
    if (options.record) {
      // One map per block, even when returning all adapter gradients.
      const entries = Object.entries(outputs);
      const bytes = entries.reduce((sum,[,b]) => sum + b.length*4,0);
      if (encoder && bytes > (16 << 20)) await flush();
      if (encoder) pass.end();
      const staging = reserve(bytes,GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      const copy = encoder ?? device.createCommandEncoder();
      let offset = 0;
      for (const [,b] of entries) {
        copy.copyBufferToBuffer(put(b),0,staging,offset,b.length*4);
        offset += b.length*4;
      }
      const commands = copy.finish();
      const start = performance.now();
      device.queue.submit([commands]);
      await staging.mapAsync(GPUMapMode.READ);
      if (context.maxSubmitWallMs!==undefined) {
        times.push(performance.now()-start);
        observe(times.at(-1));
      }
      const data = staging.getMappedRange();
      offset = 0;
      for (const [name,b] of entries) {
        result[name] = new Float32Array(data.slice(offset,offset+b.length*4));
        offset += b.length*4;
      }
      staging.unmap();
      if (gpu.lost) throw new Error(gpu.lost.message);
      return result;
    }
    for (const [name, buffer] of Object.entries(outputs)) {
      result[name] = new Float32Array(await arena.readback(buffer, sizes.get(buffer) * 4));
    }
    if (gpu.lost) throw new Error(gpu.lost.message);
    if (options.metrics) Object.assign(options.metrics, {
      maxSubmitWallMs: Math.max(...times), submits: times.length, peakBytes: arena.peakBytes,
    });
    return result;
  } finally {
    if (context.maxSubmitWallMs!==undefined)
      context.maxSubmitWallMs = Math.max(context.maxSubmitWallMs,...times);
    context.peakBytes=Math.max(context.peakBytes??0,slot?.totalBytes?.()??arena.peakBytes+externalBytes);
    context.maxBufferBytes=Math.max(context.maxBufferBytes??0,arena.maxBufferBytes??0);
    if(!slot) arena.destroyAll();
    if(options.memory) {
      options.memory.peakBytes=Math.max(options.memory.peakBytes,arena.peakBytes+externalBytes);
      options.memory.residentBytes=arena.allocatedBytes;
    }
  }
}

// Weights live for one sampler invocation. Keep streaming uploads separate
// from activations so a cache miss doesn't shift the decoder scratch slots.
export async function withBlockCache(config,fn,modelWeights,stats={}) {
  const slots=new Map(),weights=new Map();
  const context=await getRuntime(),{device}=context.gpu;
  const frozen=new GpuArena(device);
  function reset() {
    for(const slot of slots.values()) slot.arena?.destroyAll();
    slots.clear();
  }
  try {
    if(modelWeights && config.modelDim>128) {
      // WebGPU exposes binding limits but no free-VRAM counter. Reserve a
      // bounded prefix of whole blocks. An actual OOM releases the entire
      // optional reservation, leaving room for scratch and one streamed block.
      const budget=context.weightBudget??Math.min(3*device.limits.maxBufferSize,5632*2**20);
      const groups=new Map();
      Object.assign(stats,{budget,weightBytes:0,uploadBytes:0,residentBytes:0});
      for(const [name,value] of Object.entries(modelWeights)) {
        const key=name.match(/^.*?_blocks\.\d+\./)?.[0]??'shared';
        for(const x of [value.weight??value,value.scales]) {
          if(!ArrayBuffer.isView(x)||!x.byteLength||x.byteLength%4||weights.has(x)) continue;
          if(!groups.has(key)) groups.set(key,[]);
          groups.get(key).push(x);
          weights.set(x,{});
          stats.weightBytes+=x.byteLength;
        }
      }
      device.pushErrorScope('out-of-memory');
      let failed;
      try {
        for(const group of groups.values()) {
          const size=group.reduce((n,x)=>n+align256(x.byteLength),0);
          if(frozen.allocatedBytes+size>budget) continue;
          for(const x of group) weights.get(x).buffer=frozen.alloc(x.byteLength);
        }
      } catch(error) {
        if(!(error instanceof RangeError||error instanceof DOMException||error instanceof GPUOutOfMemoryError)) throw error;
        failed=error;
      } finally {
        failed=(await device.popErrorScope())??failed;
      }
      if(failed) {
        frozen.destroyAll();
        for(const item of weights.values()) item.buffer=null;
        stats.fallback=failed.name??'GPUOutOfMemoryError';
      }
      stats.residentBytes=frozen.allocatedBytes;
      stats.mode=!frozen.buffers.size?'stream':frozen.buffers.size===weights.size?'resident':'partial';
      context.maxBufferBytes=Math.max(context.maxBufferBytes??0,frozen.maxBufferBytes??0);
    }
    function totalBytes() {
      let bytes=frozen.allocatedBytes;
      for(const slot of slots.values()) bytes+=slot.arena?.allocatedBytes??0;
      return bytes;
    }
    // A transient throttle can predate this cache. Keep a recovery target
    // independent of a stale floor, also for the low-budget training path.
    const limit=context.recoveryLimit!=null?context.recoveryLimit:Math.max(256e6,Math.min(2e9,context.workBudget??0));
    const recovery={fast:0,probe:0,resident:1e9,limit,stats};
    function cache(key) {
      if(!slots.has(key)) slots.set(key,{buffers:[],stream:[],commands:[],weights,totalBytes,stats,recovery});
      return slots.get(key);
    }
    cache.reset=reset;
    return await fn(cache);
  } finally {
    reset();
    frozen.destroyAll();
  }
}
export const runBlock = (operation,slot=undefined,memory=undefined,resident=undefined) =>
  run({ record:true,slot,memory,resident },operation);

async function rotate(ctx, x, n, width, regular) {
  check(width >= 1 && width <= 4096 && n % width === 0 &&
    Number.isInteger(Math.log2(width) / (regular ? 2 : 1)));
  const y = ctx.alloc(n);
  await ctx.dispatch('hadamard', n / width, [width, +regular], [x, y], width * 12);
  return y;
}

export async function hadamardTransform(x, options = {}) {
  const width = options.blockSize ?? options.shape?.at(-1) ?? x.length;
  return (await run(options, async ctx => ({
    y: await rotate(ctx, ctx.put(x), x.length, width, options.regular ?? false),
  }))).y;
}

// shape [M,K,N], weight [N,K]. FP16 uses packed IEEE half words.
// INT8 accepts scalar, per-row or per-group scales. Q4_0 uses signed
// low-nibble-first words with one FP32 scale per 32 weights.
async function linear(o, backward) {
  const [m, k, n] = o.shape;
  const { dtype = 'FP32', rank = o.a?.length / k || 0 } = o;
  const conv = dtype === 'ConvRot INT8';
  const type = ['FP32', 'FP16', 'INT8', 'Q4_0'].indexOf(conv ? 'INT8' : dtype);
  const scales = o.scales ?? o.scale;
  const group = type === 3 ? 32 : o.groupSize ?? (typeof scales === 'number' ? n*k : k);
  const block = o.blockSize ?? 64;
  check(type >= 0 && o.weight.byteLength === n*k*4 / (2 ** type) &&
    (!conv || k % block === 0) && (!rank || Number.isInteger(rank)));
  return run(o, async ctx => {
    const { alloc, put, dispatch, dummy } = ctx;
    const weight = put(o.weight);
    const scale = type < 2 ? dummy : put(typeof scales === 'number'
      ? new Float32Array(n*k/group).fill(scales) : scales, n*k/group);
    const x = !backward || rank ? put(o.x, m*k) : null;
    const dy = backward ? put(o.dy, m*n) : null;
    const bias = !backward && o.bias ? put(o.bias, n) : null;
    const s = rank ? (o.alpha ?? rank) / rank : 1;
    async function gemm(a, b, rows, cols, inner, transpose, add = null, offset = null) {
      const out = add ?? alloc(rows*cols);
      const packedScale = b === weight && type >= 2 && !transpose ? 4 : 1;
      const kind = b === weight ? type : 0;
      const params = [rows, cols, inner, 0, +transpose, kind, group, +!!offset, f(add ? s : 1), +!!add];
      const buffers = [a, b, scale, offset ?? dummy, out];
      const narrow = transpose && kind===3 && rows<=256 && inner%8===0;
      if (narrow && warp32(ctx.gpu) && (rows<=4 || (rows<32 && cols<=512))) {
        await dispatch('qmatmul_warp',ceil(rows/4)*cols,params,buffers,inner/64);
      } else if (b!==weight && cols===16 && inner%16===0 && !add && !offset) {
        await dispatch('lora_projection',ceil(rows/2),[rows,inner],[a,b,out],
          inner*32,'main',{TRANSPOSE:+transpose});
      } else if ((rows>=32 || (narrow && cols>=1024)) && cols>=32 && cols%4===0 && inner%4===0 &&
          (kind!==2 || group%4===0) && (kind!==3 || (transpose?inner:cols)%8===0) && fitsGemm(ctx.gpu)) {
        const thin = kind===3 && (rows<=64 || (narrow && cols>=512));
        // Small backward tiles omit K and N bounds checks. M may have a tail.
        const small = rows*cols<=2048*2048 && cols%64===0 && inner%16===0;
        let TILE = 128;
        if (transpose && thin) TILE = rows<32 || cols<=4096 ? 32 : 64;
        if (!transpose && small) TILE = thin ? 32 : 64;
        const rowScale = transpose && kind===2 && (group===inner || group===cols*inner);
        const shader = !transpose ? 'qmatmul_tiled_bwd' : thin ? 'qmatmul_thin' : 'qmatmul_tiled';
        const constants = !transpose ? {TYPE:kind,TILE,GROUP32:+(kind===2 && group===32)}
          : thin ? thinOptions(ctx.gpu,TILE,inner) : {TYPE:kind,ROW_SCALE:+rowScale};
        await dispatch(shader,
          ceil(rows/TILE)*ceil(cols/TILE),params,buffers,inner*TILE*TILE/256,'main',constants);
      } else {
        await dispatch('qmatmul_fwd',ceil(rows/16)*ceil(cols/16),params,buffers,inner*256*packedScale);
      }
      return out;
    }
    const a = rank ? put(o.a, rank*k) : null;
    const b = rank ? put(o.b, n*rank) : null;
    // During checkpoint replay, dB can reuse X @ A from this same batch.
    const xa = !rank ? null : backward && o.savedXA
      ? put(o.savedXA, m*rank) : await gemm(x, a, m, rank, k, true);
    if (!backward) {
      const base = conv ? await rotate(ctx, x, m*k, block, true) : x;
      const y = await gemm(base, weight, m, n, k, true, null, bias);
      if (rank) await gemm(xa, b, m, n, rank, true, y);
      return o.saveXA && rank ? { y, xa } : { y };
    }
    const raw = await gemm(dy, weight, m, k, n, false);
    const dx = conv ? await rotate(ctx, raw, m*k, block, true) : raw;
    if (!rank) return { dx };
    const dbInput = await gemm(dy, b, m, rank, n, false);
    async function grad(mode, left, right, count) {
      const out = alloc(count);
      if (mode && rank%4===0 && (mode===1 ? k : n)%4===0) {
        const rows = mode===1 ? rank : n;
        const cols = mode===1 ? k : rank;
        await dispatch('lora_grad',ceil(count/(32*16)),[m,rows,cols,f(s)],
          [left,right,out],32*16*m);
        return out;
      }
      await dispatch('qmatmul_bwd', ceil(count/128), [m,n,k,rank,f(s),mode],
        [left,right,out,dx], 128*(mode ? m : rank));
      return out;
    }
    return { dx, dxLora: await grad(0, dbInput, a, m*k),
      da: await grad(1, dbInput, x, rank*k), db: await grad(2, dy, xa, n*rank) };
  });
}
export async function qmatmulFwd(o) {
  const result = await linear(o, false);
  return o.saveXA ? result : result.y;
}
export function qmatmulBwd(o) { return linear(o, true); }

// Last-axis RMS/Layer/Pixel. GroupNorm uses contiguous [B,C,T,H,W].
// Supplying dy requests derivatives. Modulation broadcasts over token rows.
async function norm(ctx, o, mode, x, rows, width, upstream, plane = 0, time = 0) {
  const { alloc, put, dummy, dispatch } = ctx;
  const n = rows*width;
  const w = o.weight ?? o.scale ?? o.gate;
  const b = o.bias ?? o.shift ?? o.y;
  const channels = mode === 2 ? o.shape[1] : width;
  const spatial = mode === 2 ? n/o.shape[0]/channels : 1;
  const repeat = mode >= 4 ? n/w.length : rows;
  const eps = o.eps ?? [2**-23,1e-5,1e-6,1e-4,0,0][mode];
  check(Number.isInteger(repeat) && rows % repeat === 0 && Number.isInteger(width));
  const args = [width,mode,f(eps),+!!w,+!!upstream,channels,spatial,repeat,plane,time,rows];
  const y = alloc(n);
  if(mode===5 && !upstream && width%4===0) {
    await dispatch('dit_fused',ceil(n/512),[width/4,repeat,rows,0],
      [x,put(w),put(b,n),y],512,'residual');
    return {y};
  }
  const dx = upstream ? alloc(n) : alloc(1);
  const aux = upstream ? alloc(n) : alloc(1);
  const wc = mode >= 4 ? n/repeat : channels;
  const wb = w ? put(w,wc) : dummy;
  const bb = b ? put(b,mode === 5 ? n : wc) : w ? alloc(wc) : dummy;
  await dispatch('norms_adaln', rows, args, [x,wb,bb,upstream ?? dummy,y,dx,aux], width*6);
  if (!upstream) return { y };
  const result = { y, dx };
  if (mode === 5) Object.assign(result,{ dyBranch:aux });
  if (!o.frozen && w && mode !== 2 && mode !== 3) {
    const dw = alloc(wc), db = alloc(wc);
    await dispatch('norms_adaln', ceil(wc/128), args,
      [mode === 5 ? bb : mode === 4 ? x : aux,,,upstream,,,,dw,db], repeat*128, 'params');
    Object.assign(result, mode === 5 ? { dgate: dw, dyBranch: aux } :
      mode === 4 ? { dscale: dw, dshift: db } : b ? { dw, db } : { dw });
  }
  return result;
}
function normalization(o, mode) {
  const rows = mode === 2 ? o.shape[0]*32 : o.x.length/o.shape.at(-1);
  check(Number.isInteger(rows) && (mode !== 2 || o.shape[1]%32 === 0));
  return run(o, ctx => norm(ctx, o, mode, ctx.put(o.x), rows, o.x.length/rows,
    o.dy && ctx.put(o.dy, o.x.length)));
}
export const rmsnorm = o => normalization(o,0);
export const layernorm = o => normalization(o,1);
export const groupnorm3d = o => normalization(o,2);
export const pixelNorm1d = o => normalization(o,3);
export const adaln = o => normalization(o,o.gate ? 5 : 4);

export async function ditLayout(batch,x,mode,rows,cols,width,z,batchSize) {
  check(mode===0 ? z?.length===x.length :
    mode===1 ? rows*batchSize===x.length && cols>=0 && cols+width<=rows :
    mode===2 ? rows*cols*width*batchSize===x.length :
    mode===3 && rows>0 && width>0 && z?.length*rows===x.length && z.length%width===0);
  const n=mode===1?batchSize*width:x.length;
  const out=batch.alloc(n);
  const vector=mode===0?n%4===0:width%4===0&&(mode!==1||(rows%4===0&&cols%4===0));
  const unit=vector?4:1;
  const args=mode===1?[rows/unit,cols/unit,width/unit]:[rows,cols,mode===0?1:width/unit];
  await batch.dispatch('dit_layout',ceil(n/(128*unit)),[n/unit,mode,...args],
    [batch.put(x),z?batch.put(z,mode===3?n/rows:n):batch.dummy,out],
    128*unit,vector?'vectors':'main');
  return out;
}

export async function fusedLnAdaLN({batch,x,shape,scale,shift}) {
  const width=shape.at(-1),rows=x.length/width,repeat=x.length/scale.length;
  check(width>0 && Number.isInteger(rows) && Number.isInteger(repeat) && rows%repeat===0);
  if(width%128 || width>1792) {
    const {y}=await layernorm({batch,x,shape});
    return (await adaln({batch,x:y,shape,scale,shift})).y;
  }
  const y=batch.alloc(x.length);
  await batch.dispatch('dit_fused',rows,[width/4,repeat,rows,0],
    [batch.put(x),batch.put(scale),batch.put(shift,scale.length),y],width*6,'ln_adaln');
  return y;
}

export const ropeTable = (batch,rope) => angles(batch.dummy,{...rope,batch,shape:[64]},3);

export async function fusedRmsTranspose({batch,x,heads,len,weight,table}) {
  const rows=x.length/64;
  check(Number.isInteger(heads) && heads>0 && Number.isInteger(len) && len>0 &&
    rows%(heads*len)===0 && (!table||table.length===len*64));
  const y=batch.alloc(x.length);
  const w=batch.put(weight,64);
  await batch.dispatch('dit_fused',ceil(rows/8),[heads,len,rows,+!!table],
    [batch.put(x),w,table??batch.dummy,y],512*6,'rms_transpose');
  return y;
}

async function angles(x, o, mode) {
  const width = o.shape.at(-1);
  const axes = mode===1 || mode===2 ? [width] : o.axesDims ?? [width];
  const pos = o.position;
  const count = pos.length/axes.length;
  const rows = mode===3 ? count : mode===2 ? x.length : x.length/width;
  check(rows % count === 0 && Number.isInteger(count) &&
    axes.reduce((a,b) => a+b,0) === width && axes.every(d => d%2 === 0));
  const positions = new Float32Array(count*3);
  for (let i=0;i<pos.length;i++) positions[Math.floor(i/axes.length)*3+i%axes.length] = pos[i];
  const freq = [];
  const log = Math.fround(-Math.log(o.theta ?? (mode === 1 ? 1e6 : 1e4)));
  axes.forEach((d,axis) => {
    for (let j=0;j<d/2;j++) {
      const rate = mode === 1 ? Math.fround(1 / Math.fround((o.theta ?? 1e6)**(2*j/d)))
        : Math.fround(Math.exp(Math.fround(Math.fround(log*j)/(d/2))));
      freq.push(rate*Math.fround(o.audioFreqsScaling ?? 1)/(o.scaleFactor?.[axis] ?? 1), axis);
    }
  });
  return (await run(o, async ({ put, alloc, dispatch }) => {
    const y = alloc(rows*width);
    await dispatch('rope', ceil(rows*width/256), [rows*width/2,width/2,mode,count,f(o.backward ? -1 : 1)],
      [put(x),put(positions),put(new Float32Array(freq)),y]);
    return { y };
  })).y;
}
export const applyRoPE = (x,o) => angles(x,o,o.neox ? 1 : 0);
export const timeEmbeddings = (x,width,o = {}) => angles(x,{ ...o, shape:[width], position:x },2);

export function activations(o) {
  const mode = ['gelu','quick_gelu','silu','swiglu','mp_silu','mp_sum','mse'].indexOf(o.kind);
  const n = o.x.length;
  check(mode >= 0 && (![3,5,6].includes(mode) || o.b));
  return run(o, async ({ alloc,put,dispatch,dummy }) => {
    const y = alloc(n);
    const args = [n,mode,f(o.t ?? 0.5)];
    if(mode===0 && !o.dy) {
      await dispatch('activations',ceil(n/128),args,[put(o.x),,,y],128,'gelu');
      return {y};
    }
    const dx = alloc(n), db = alloc(n);
    await dispatch('activations',ceil(n/128),args,
      [put(o.x),o.b ? put(o.b,n) : dummy,o.dy ? put(o.dy,n) : alloc(n),y,dx,db]);
    if (mode === 6) {
      const loss = alloc(1);
      await dispatch('activations',1,args,[y,,,loss],n,'mean');
      return { loss, dv: dx };
    }
    return !o.dy ? { y } : mode === 3 || mode === 5 ? { y,dx,db } : { y,dx };
  });
}
export const flowMatchingLoss = o => activations({ ...o, kind:'mse', x:o.v, b:o.target });

export function adamwStep(o) {
  const { step, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0 } = o;
  check(Number.isInteger(step) && step > 0);
  return run(o, async ({ put,dispatch }) => {
    const n = o.param.length;
    const param = put(o.param), m = put(o.m,n), v = put(o.v,n);
    await dispatch('adamw',ceil(n/128),
      [n,...[o.lr,beta1,beta2,eps,weight_decay,1-beta1**step,1-beta2**step].map(f)],
      [param,put(o.grad,n),m,v]);
    return { param,m,v };
  });
}

// [B,Hq,Lq,D], K/V [B,Hkv,Lk,D]. Masks use 1 for valid entries and
// broadcast over heads. Audio qkv [B,1,D,3,T] also returns raw input grads.
function attention(o, backward) {
  const [batch, heads, nq, d] = o.shape;
  const { kvHeads = heads, nk = nq, frameSize = o.causal ? 1 : 0 } = o;
  const rows = batch*heads*nq, cols = batch*kvHeads*nk;
  check([64,128,512,2048].includes(d) && heads%kvHeads === 0 && nk > 0 && nq > 0);
  return run(o, async ctx => {
    const { alloc,put,dispatch } = ctx;
    const mask = [0];
    function append(data, size) {
      if (!data) return 0;
      check(data.length === size || data.length === batch*size);
      const offset = mask.length;
      for (let i=0;i<batch*size;i++) mask.push(data[i%data.length]);
      return offset;
    }
    const args = [heads,kvHeads,nq,nk,d/4,frameSize,append(o.mask,nq*nk),
      append(o.queryMask,nq),append(o.keyMask,nk)];
    const masks = mask.length===1 ? ctx.dummy : put(new Uint32Array(mask));
    let q,k,v,raw;
    if (o.qkv) {
      check(d === 2048 && heads === 1 && nk === nq);
      raw = put(o.qkv,rows*d*3);
      const planes = [];
      for (let i=0;i<3;i++) planes.push((await norm(ctx,{},3,raw,rows,d,null,i,nq)).y);
      [q,k,v] = planes;
    } else {
      q = put(o.q,rows*d); k = put(o.k,cols*d); v = put(o.v,cols*d);
    }

    const constants = { BLOCKS: ceil(d/256) };
    const inputs = [q,k,v,masks];
    if (backward && o.saved) {
      if (o.savedStats) return gradients(put(o.saved,rows*d),put(o.savedStats,rows*2));
      check(o.saved.length === rows*d && o.saved.lse.length === rows);
      const packed = new Float32Array(rows*2);
      for (let i=0;i<rows;i++) packed[i*2] = o.saved.lse[i];
      const saved = put(o.saved), savedStats = put(packed);
      return gradients(saved,savedStats);
    }
    const y = alloc(rows*d), stats = alloc(rows*2);
    if (d<=128 && tiledAttention(ctx.gpu)) {
      const MASKED = frameSize || o.mask || o.queryMask ? 2
        : o.keyMask ? 1 : nk%16 ? 3 : 0;
      await dispatch('flash_attn_tiled',batch*heads*ceil(nq/64),[...args,0],[...inputs,y,stats],
        nk*d,'main',{WIDTH:d/4,MASKED,PANEL:attentionPanel(ctx.gpu)});
    } else {
      await dispatch('flash_attn_fwd',rows,[...args,0],[...inputs,y,stats],nk*d,'main',constants);
    }
    if (!backward) return { y, stats };
    return gradients(y,stats);

    async function gradients(output, savedStats) {
      const dy = put(o.dy,rows*d);
      const dq = alloc(rows*d), dk = alloc(cols*d), dv = alloc(cols*d);
      await dispatch('flash_attn_bwd',rows,[...args,0],[output,,,,dy,savedStats],d,'delta');
      if (d<=128 && tiledAttention(ctx.gpu)) {
        const MASKED=+(!!frameSize || masks!==ctx.dummy);
        const tile=(COLUMN,groups,length,out)=>dispatch('flash_attn_tiled_bwd',groups,
          [...args,COLUMN],[...inputs,dy,savedStats,out,dv],length*d*2,
          'main',{WIDTH:d/4,COLUMN,MASKED});
        await tile(0,batch*heads*ceil(nq/32),nk,dq);
        await tile(1,batch*kvHeads*ceil(nk/32),nq*heads/kvHeads,dk);
      } else {
        await dispatch('flash_attn_bwd',rows,[...args,0],
          [...inputs,dy,savedStats,dq,dv],nk*d*2,'main',constants);
        await dispatch('flash_attn_bwd',cols,[...args,1],
          [...inputs,dy,savedStats,dk,dv],nq*d*2*heads/kvHeads,'main',constants);
      }
      if (!raw) return { dq,dk,dv };
      const planes = [];
      for (const grad of [dq,dk,dv]) {
        planes.push((await norm(ctx,{},3,raw,rows,d,grad,planes.length,nq)).dx);
      }
      const dqkv = alloc(rows*d*3);
      await dispatch('norms_adaln',ceil(rows*d/128),[d,0,0,0,0,0,0,0,0,nq,rows],
        [...planes,,dqkv],128,'interleave');
      return { dq,dk,dv,dqkv };
    }
  });
}
export async function flashAttentionFwd(o) {
  const { y,stats } = await attention(o,false);
  if (o.returnStats) return { y,stats };
  if (o.batch) return y;
  return Object.assign(y,{ lse: stats.filter((_,i) => i%2 === 0) });
}
export const flashAttentionBwd = o => attention(o,true);

