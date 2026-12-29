// @ts-check
import { GpuArena, align256, submitAndWait, submitChunks } from '../webgpu/tensor.js';
import { PipelineCache } from '../webgpu/pipeline_cache.js';

/** @typedef {Awaited<ReturnType<typeof import('../webgpu/device.js').initWebGPU>>} Context */
const caches = new WeakMap();
function cache(device) {
  if (!caches.has(device)) caches.set(device, new PipelineCache(device));
  return caches.get(device);
}

function bind(device, pipeline, resources) {
  return device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: Object.entries(resources).map(([binding, resource]) => ({ binding: Number(binding), resource })),
  });
}

/** Words contain consecutive two's-complement codes, low bits first.
 * @param {Context} ctx
 * @param {ArrayBuffer|ArrayBufferView} input
 * @param {{shape:number[],format:'q4_0'|'int8',dtype?:'f32'|'bf16'|'f16',groupSize?:number}} options */
export async function quantizeTensorGPU(ctx, input, { shape, format, dtype = 'f32', groupSize = 32 }) {
  const arena = new GpuArena(ctx.device);
  try {
    const {outputs:[{weights,scales,weightBytes,scaleBytes}],submitWallMs} =
      await quantizeBatchGPU(arena,[{input,shape,format,dtype,groupSize}]);
    const bits = format === 'int8' ? 8 : 4;
    const count = shape.reduce((a,b)=>a*b);
    return {
      weights, scales, weightBytes, scaleBytes, shape: [...shape], format, dtype, groupSize, submitWallMs,
      async dequantize() {
        const words = new Uint32Array(await arena.readback(weights, weightBytes));
        const factors = new Float32Array(await arena.readback(scales, scaleBytes));
        const result = new Float32Array(count);
        const perWord = 32 / bits;
        for (let i = 0; i < count; i++) {
          const word = words[Math.floor(i / perWord)];
          const code = (word << (32 - bits - i % perWord * bits)) >> (32 - bits);
          result[i] = code * factors[Math.floor(i / 32)];
        }
        return result;
      },
      destroy: () => arena.destroyAll(),
    };
  } catch (error) {
    arena.destroyAll();
    throw error;
  }
}

function validateLayout({shape,format,dtype='f32',groupSize=32,input}) {
  const bits = format === 'q4_0' ? 4 : format === 'int8' ? 8 : 0;
  const sourceType = ['f32', 'bf16', 'f16'].indexOf(dtype);
  const count = shape.reduce((a, b) => a * b, 1);
  const expected = count * (sourceType ? 2 : 4);
  const length = input !== undefined ? (input.size ?? input.byteLength) : expected;
  if (!bits || sourceType < 0 || groupSize !== 32 || !shape.length ||
      !shape.every(d => Number.isSafeInteger(d) && d > 0) || shape.at(-1) % 32 ||
      length !== expected) throw new RangeError('Invalid quantization layout');
  return {input,length,bits,sourceType,count,stride:sourceType?64:128};
}

// Double-buffered staging overlaps GPU copy with CPU copy into the shard buffer.
async function readbackQuantized(device, scratch, outputs, bytes, submitWallMs, pendingEncoder, tailBytes = 0) {
  // Reserve the CPU-only vector tail without copying a whole layer.
  const data = new Uint8Array(bytes + tailBytes);
  const capacity = Math.min(bytes, 32 << 20, Math.floor(device.limits.maxBufferSize / 256) * 256);
  const slots = [scratch.alloc(capacity, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)];
  if (bytes > capacity) slots.push(scratch.alloc(capacity, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ));
  let encoder = pendingEncoder ?? device.createCommandEncoder();
  let slot = 0, used = 0, nextOffset = 0, inFlight = null;
  async function drain() {
    if (!inFlight) return;
    const { staging, start, offset: dstOffset, size, promise } = inFlight;
    inFlight = null;
    await promise;
    submitWallMs.push(performance.now() - start);
    try {
      data.set(new Uint8Array(staging.getMappedRange(), 0, size), dstOffset);
    } finally {
      staging.unmap();
    }
  }
  async function flushSlot(size) {
    const staging = slots[slot];
    const start = performance.now();
    device.queue.submit([encoder.finish()]);
    const promise = staging.mapAsync(GPUMapMode.READ);
    encoder = device.createCommandEncoder();
    const prev = inFlight;
    inFlight = { staging, start, offset: nextOffset, size, promise };
    nextOffset += size;
    used = 0;
    slot = (slot + 1) % slots.length;
    if (prev) {
      await prev.promise;
      submitWallMs.push(performance.now() - prev.start);
      try {
        data.set(new Uint8Array(prev.staging.getMappedRange(), 0, prev.size), prev.offset);
      } finally {
        prev.staging.unmap();
      }
    }
  }
  try {
    for (const { weights, scales, weightBytes, scaleBytes } of outputs) {
      for (const [buffer, size] of [[weights, weightBytes], [scales, scaleBytes]]) {
        for (let start = 0; start < size;) {
          const n = Math.min(size - start, capacity - used);
          encoder.copyBufferToBuffer(buffer, start, slots[slot], used, n);
          start += n;
          used += n;
          if (used === capacity || nextOffset + used === bytes) {
            await flushSlot(used);
          }
        }
      }
    }
    await drain();
    return data.buffer;
  } catch (error) {
    if (inFlight) await inFlight.promise.then(() => inFlight.staging.unmap(), () => {});
    throw error;
  }
}

// Streaming GPU quantizer: accepts aligned chunks as they arrive from HTTP/File
// streams, overlapping double-buffered GPU quantization with disk/network I/O.
export async function createQuantizeSession(arena, entries, readback = false) {
  const { device } = arena, scratch = new GpuArena(device);
  const outputs = [], allocated = [], submitWallMs = [];
  let closed = false, bytes = 0;
  try {
    const layouts = entries.map(validateLayout);
    const pipelines = new Map();
    for (const { bits, sourceType } of layouts) {
      const key = bits + ':' + sourceType;
      if (!pipelines.has(key)) {
        pipelines.set(key, await cache(device).get('quantize.wgsl', { constants: { bits, sourceType } }));
      }
    }
    const received = new Int32Array(layouts.length);
    for (let i = 0; i < layouts.length; i++) {
      const { bits, count } = layouts[i];
      const blocks = count / 32, weightBytes = blocks * bits * 4, scaleBytes = blocks * 4;
      const weights = arena.alloc(weightBytes);
      allocated.push(weights);
      const scales = arena.alloc(scaleBytes);
      allocated.push(scales);
      outputs[i] = { weights, scales, weightBytes, scaleBytes };
      bytes += weightBytes + scaleBytes;
    }
    const totalIn = layouts.reduce((n, x) => n + align256(x.length), 0);
    const chunk = Math.min(16 << 20, totalIn);
    const sources = chunk ? [scratch.alloc(chunk), scratch.alloc(chunk)] : [];
    let slot = 0, pending = 0, encoder = device.createCommandEncoder();
    const slotInFlight = [null, null];
    async function drainSlot(s) {
      if (!slotInFlight[s]) return;
      const p = slotInFlight[s];
      slotInFlight[s] = null;
      submitWallMs.push(await p);
    }
    async function submitSlot() {
      if (!pending) return;
      const other = slot ^ 1;
      await drainSlot(other);
      slotInFlight[slot] = submitAndWait(device, encoder);
      encoder = device.createCommandEncoder();
      pending = 0;
      slot = other;
    }
    function cleanup(destroyOutputs) {
      if (closed) return;
      closed = true;
      scratch.destroyAll();
      if (destroyOutputs) for (const b of allocated) arena.destroy(b);
    }
    return {
      chunkBytes: chunk || (16 << 20),
      async push(index, byteOffset, view) {
        if (closed) throw Error('Quantize session closed');
        const { length, bits, sourceType, stride } = layouts[index];
        const { weights, scales } = outputs[index];
        const pipeline = pipelines.get(bits + ':' + sourceType);
        const align = stride * 64; // 64 groups => 256-byte scale/weight binding alignment.
        if (byteOffset % align || byteOffset < 0 || byteOffset + view.byteLength > length ||
            (byteOffset + view.byteLength < length && view.byteLength % align) ||
            view.byteLength % stride) {
          throw RangeError('Unaligned quantization stream chunk');
        }
        const maxStep = Math.floor(chunk / align) * align || chunk;
        for (let pos = 0; pos < view.byteLength;) {
          const size = Math.min(view.byteLength - pos, maxStep);
          if (pending + size > chunk) await submitSlot();
          await drainSlot(slot);
          const sub = view.subarray(pos, pos + size);
          device.queue.writeBuffer(sources[slot], pending, sub);
          const first = (byteOffset + pos) / stride, n = size / stride;
          const params = scratch.alloc(8, GPUBufferUsage.UNIFORM, true);
          new Uint32Array(params.getMappedRange()).set([0, n]);
          params.unmap();
          const group = bind(device, pipeline, {
            0: scratch.binding(sources[slot], pending, size),
            1: arena.binding(weights, first * bits * 4, n * bits * 4),
            2: arena.binding(scales, first * 4, n * 4),
            3: { buffer: params },
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(Math.ceil(n / 64));
          pass.end();
          pending += align256(size);
          pos += size;
          // Submit full upload chunks immediately so GPU overlaps with the next stream read.
          if (pending + align > chunk) await submitSlot();
        }
        received[index] += view.byteLength;
      },
      async finish(tailBytes = 0) {
        if (closed) throw Error('Quantize session closed');
        try {
          for (let i = 0; i < layouts.length; i++) {
            if (received[i] !== layouts[i].length) throw Error('Truncated quantization input');
          }
          await drainSlot(0);
          await drainSlot(1);
          let data;
          if (!readback || !bytes) {
            if (pending) {
              submitWallMs.push(await submitAndWait(device, encoder));
              pending = 0;
            }
            data = readback ? new ArrayBuffer(0) : undefined;
          } else {
            data = await readbackQuantized(device, scratch, outputs, bytes, submitWallMs, pending ? encoder : null, tailBytes);
            pending = 0;
          }
          const res = {
            outputs, submitWallMs,
            peakBytes: arena.allocatedBytes + scratch.peakBytes,
            maxBufferBytes: Math.max(arena.maxBufferBytes ?? 0, scratch.maxBufferBytes ?? 0),
            data,
          };
          cleanup(false);
          return res;
        } catch (error) {
          await Promise.allSettled(slotInFlight.filter(Boolean));
          cleanup(true);
          throw error;
        }
      },
      abort() {
        for (const p of slotInFlight) p?.catch(() => {});
        cleanup(true);
      },
    };
  } catch (error) {
    for (const buffer of allocated) arena.destroy(buffer);
    scratch.destroyAll();
    throw error;
  }
}

// The caller owns the output arena. Optional readback interleaves each
// matrix and its scales in the same order as the OPFS shard format.
export async function quantizeBatchGPU(arena, entries, readback=false) {
  const {device}=arena, scratch=new GpuArena(device);
  const outputs=[], allocated=[], submitWallMs=[];
  let encoder=device.createCommandEncoder(), pending=0, bytes=0;
  async function submit() {
    submitWallMs.push(await submitAndWait(device,encoder));
    encoder=device.createCommandEncoder();
    pending=0;
  }
  try {
    const layouts=entries.map(validateLayout);
    // Limit uploads as well as dispatches. A full BF16 matrix can be
    // substantially larger than a single submission's compute budget.
    // Order file reads by offset, but preserve the caller's shard layout.
    const order=layouts.map(({input},index)=>({input,index})).sort((a,b)=>
      (a.input.path??'').localeCompare(b.input.path??'')||((a.input.offset??0)-(b.input.offset??0)));
    const chunk=Math.min(16<<20,layouts.reduce((n,x)=>n+align256(x.length),0));
    const source=chunk?scratch.alloc(chunk):null;
    for(const {input,index} of order) {
      const {length,bits,sourceType,count}=layouts[index];
      const pipeline=await cache(device).get('quantize.wgsl',{constants:{bits,sourceType}});
      const blocks=count/32, weightBytes=blocks*bits*4, scaleBytes=blocks*4;
      const weights=arena.alloc(weightBytes);
      allocated.push(weights);
      const scales=arena.alloc(scaleBytes);
      allocated.push(scales);
      outputs[index]={weights,scales,weightBytes,scaleBytes};
      bytes+=weightBytes+scaleBytes;
      const stride=sourceType?64:128;
      for(let offset=0;offset<length;offset+=chunk) {
        const size=Math.min(length-offset,chunk);
        if(pending+size>chunk) await submit();
        const data=input.size!==undefined
          ?new Uint8Array(await input.slice(offset,offset+size).arrayBuffer())
          :new Uint8Array(input.buffer??input,(input.byteOffset??0)+offset,size);
        if(data.byteLength!==size) throw Error('Truncated quantization input');
        device.queue.writeBuffer(source,pending,data);
        // Full chunks contain a multiple of 64 groups, keeping every
        // output binding aligned to 256 bytes without padding the shard.
        const first=offset/stride, n=size/stride;
        const params=scratch.alloc(8,GPUBufferUsage.UNIFORM,true);
        new Uint32Array(params.getMappedRange()).set([0,n]);
        params.unmap();
        const group=bind(device,pipeline,{
          0:scratch.binding(source,pending,size),1:arena.binding(weights,first*bits*4,n*bits*4),
          2:arena.binding(scales,first*4,n*4),3:{buffer:params},
        });
        const pass=encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(n/64));
        pass.end();
        pending+=align256(size);
      }
    }
    if(!readback || !bytes) {
      if(pending) await submit();
      return {outputs,submitWallMs,peakBytes:arena.allocatedBytes+scratch.peakBytes,maxBufferBytes:Math.max(arena.maxBufferBytes??0,scratch.maxBufferBytes??0),data:readback?new ArrayBuffer(0):undefined};
    }
    const data=await readbackQuantized(device,scratch,outputs,bytes,submitWallMs,pending?encoder:null);
    return {outputs,submitWallMs,peakBytes:arena.allocatedBytes+scratch.peakBytes,maxBufferBytes:Math.max(arena.maxBufferBytes??0,scratch.maxBufferBytes??0),data};
  } catch(error) {
    for(const buffer of allocated) arena.destroy(buffer);
    throw error;
  } finally { scratch.destroyAll(); }
}

// Independent scalar checks cover both ends of the output and the last head.
function referenceAttention(q, k, v, length, row, dim) {
  const base = Math.floor(row / length) * length;
  let sum = 0, norm = 0;
  for (let j = base; j < base + length; j++) {
    let dot = 0;
    for (let d = 0; d < 64; d++) dot += q[row * 64 + d] * k[j * 64 + d];
    const p = Math.exp(dot / 8);
    sum += p * v[j * 64 + dim];
    norm += p;
  }
  return sum / norm;
}

async function measure(ctx, length, op, random, rowsPerSubmit) {
  const { device } = ctx, arena = new GpuArena(device);
  const attention = op === 'flashAttention';
  const width = attention ? 64 : 2048, heads = attention ? 16 : 1;
  const count = length * width * heads;
  const generate = n => Float32Array.from({ length: n }, random);
  const x = generate(count);
  const w = generate(attention ? count : width * width);
  const v = attention ? generate(count) : null;
  let quant, queries;
  try {
    const pipeline = await cache(device).get('bench_kernels.wgsl', {
      entryPoint: attention ? 'attention' : 'matmul',
      constants: attention ? {} : { bits: op === 'q4_0' ? 4 : 8 },
    });
    const output = arena.alloc(count * 4);
    const params = arena.alloc(8, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const resources = {
      0: arena.binding(await arena.upload(x)), 3: arena.binding(output), 4: { buffer: params },
    };
    if (attention) {
      resources[5] = arena.binding(await arena.upload(w));
      resources[6] = arena.binding(await arena.upload(v));
    } else {
      quant = await quantizeTensorGPU(ctx, w, { shape: [width, width], format: op });
      resources[1] = arena.binding(quant.weights);
      resources[2] = arena.binding(quant.scales);
    }
    const group = bind(device, pipeline, resources);
    const batches = Math.ceil(length / rowsPerSubmit);
    let resolve;
    if (ctx.hasTimestampQuery) {
      queries = device.createQuerySet({ type: 'timestamp', count: 2 * batches });
      resolve = arena.alloc(16 * batches, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
    }
    const submitWallMs = await submitChunks(device, length, rowsPerSubmit, (encoder, start, n) => {
      device.queue.writeBuffer(params, 0, new Uint32Array([start, length]));
      const index = 2 * (start / rowsPerSubmit);
      const pass = encoder.beginComputePass(queries ? { timestampWrites: {
        querySet: queries, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1,
      } } : {});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      if (attention) pass.dispatchWorkgroups(n / 32, heads);
      else pass.dispatchWorkgroups(width / 32, n / 32);
      pass.end();
      if (queries && start + n === length) encoder.resolveQuerySet(queries, 0, batches * 2, resolve, 0);
    });
    let gpuTimestampMs = null;
    if (queries) {
      const stamps = new BigUint64Array(await arena.readback(resolve, batches * 16));
      gpuTimestampMs = 0;
      for (let i = 0; i < stamps.length; i += 2) {
        if (stamps[i+1] < stamps[i]) throw new Error('Invalid GPU timestamps');
        gpuTimestampMs += Number(stamps[i+1] - stamps[i]) / 1e6;
      }
    }
    const result = new Float32Array(await arena.readback(output));
    let nonFinite = 0;
    for (let i = 0; i < count; i++) if (!Number.isFinite(result[i])) nonFinite++;
    const decoded = await quant?.dequantize();
    let maxSampleError = 0;
    for (const i of [0, Math.floor(count / 2) + 17, count - 1]) {
      const row = Math.floor(i / width), col = i % width;
      let ref = 0;
      if (attention) ref = referenceAttention(x, w, v, length, row, col);
      else for (let j = 0; j < width; j++) ref += x[row * width + j] * decoded[col * width + j];
      maxSampleError = Math.max(maxSampleError, Math.abs(result[i] - ref));
    }
    const wallMs = submitWallMs.reduce((a, b) => a + b, 0);
    const flops = attention ? 4 * count * length : 2 * count * width;
    return {
      op, length, heads, batches, nonFinite, maxSampleError, submitWallMs,
      maxSubmitWallMs: Math.max(...submitWallMs), wallMs, gpuTimestampMs,
      tflops: flops / ((gpuTimestampMs ?? wallMs) * 1e9),
    };
  } finally {
    queries?.destroy();
    quant?.destroy();
    arena.destroyAll();
  }
}

/** @param {Context} ctx */
export async function runKernelBenchmark(ctx, { lengths = [1280, 3136], seed = 42, rowsPerSubmit = 128 } = {}) {
  if (!Number.isSafeInteger(rowsPerSubmit) || rowsPerSubmit < 32 || rowsPerSubmit % 32 ||
      !lengths.every(n => Number.isSafeInteger(n) && n > 0 && n % 32 === 0)) {
    throw new RangeError('Expected positive multiples of 32');
  }
  const random = () => ((seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 2 ** 31) - 1;
  const results = [];
  for (const length of lengths) {
    for (const op of ['q4_0', 'int8', 'flashAttention']) {
      const stats = await measure(ctx, length, op, random, rowsPerSubmit);
      if (ctx.lost || stats.nonFinite) throw new Error('Invalid GPU output or lost device: ' + op);
      results.push(stats);
    }
  }
  return { deviceLost: !!ctx.lost, hasTimestampQuery: ctx.hasTimestampQuery, results };
}
