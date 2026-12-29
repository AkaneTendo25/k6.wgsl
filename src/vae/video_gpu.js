// @ts-check
import { GpuArena, submitAndWait } from '../webgpu/tensor.js';

export const volume = shape => shape.reduce((a,b) => a*b, 1);

function raceLost(device, promise) {
  if (!device?.lost) return promise;
  let active = true;
  const onLost = device.lost.then(info => {
    if (active) throw new Error('WebGPU device lost: ' + (info?.message || info?.reason || 'unknown'));
  });
  return Promise.race([promise, onLost]).finally(() => { active = false; });
}

function recordSubmit(gpu,ms,cost) {
  gpu.maxSubmitWallMs = Math.max(gpu.maxSubmitWallMs, ms);
  const hidden = globalThis.document?.hidden === true;
  const budget = gpu.workBudget ?? 64e6;
  gpu.maxWorkBudget ??= budget;
  if (ms > 300) {
    gpu.fastSubmits = 0;
    if (!hidden) {
      gpu.workBudget = Math.max(gpu.minWorkBudget ?? 32e6, Math.floor(budget * 0.5));
      console.warn('Slow VideoGPU submit', { wallMs: ms, workBudget: gpu.workBudget });
    }
  } else if (hidden || ms >= 80) {
    gpu.fastSubmits = 0;
  } else if (ms < 40 && budget < gpu.maxWorkBudget && cost >= budget * 0.5) {
    if (++gpu.fastSubmits >= 8) {
      gpu.workBudget = Math.min(gpu.maxWorkBudget, Math.floor(budget * 1.5));
      gpu.fastSubmits = 0;
    }
  }
  gpu.flushes++;
}

async function finishChunk(gpu,pending) {
  try {
    const result=await pending;
    if ('error' in result) throw result.error;
    recordSubmit(gpu,result.ms,result.cost);
  } finally {
    if (gpu.pending===pending) gpu.pending=null;
  }
}

export function checkVideo({shape,data}, channels) {
  if (shape.length !== 5 || shape[2] !== channels || !shape.every(x => Number.isInteger(x) && x > 0)
      || data.length !== volume(shape)) throw RangeError('Expected dense NTCHW video');
}

// One persistent buffer per requested state_dict entry. Scratch is recycled in
// command order, even within a submission. All bindings start at byte zero.
export class VideoGPU {
  constructor(device, weights, half = false) {
    this.device = device;
    this.weights = weights;
    this.Type = half ? Float16Array : Float32Array;
    this.arena = new GpuArena(device);
    this.cache = new Map();
    this.free = [];
    this.params = [];
    this.reading = null;
    this.flushes = 0;
    this.fastSubmits = 0;
    this.used = 0;
    this.maxSubmitWallMs = 0;
    this.cost = 0;
    this.dummy = this.arena.alloc(4);
  }

  async init(file, names) {
    const d = this.device;
    const source = await (await fetch(new URL('../shaders/'+file+'.wgsl', import.meta.url))).text();
    const prefix = this.Type === Float32Array ? 'alias Scalar = f32;' : 'enable f16; alias Scalar = f16;';
    // Two padded 128-wide FP32 panels, with a shallower tile for 16 KiB devices.
    const depth = d.limits.maxComputeWorkgroupStorageSize >= 2*33*16*16 ? 16 : 8;
    const module = d.createShaderModule({code:prefix + `
      @group(0) @binding(0) var<storage,read> x: array<Scalar>;
      @group(0) @binding(1) var<storage,read> w: array<Scalar>;
      @group(0) @binding(2) var<storage,read> b: array<Scalar>;
      @group(0) @binding(3) var<storage,read> skip: array<Scalar>;
      @group(0) @binding(4) var<storage,read_write> y: array<Scalar>;
      @group(0) @binding(5) var<storage,read> p: array<u32>;
      @group(0) @binding(6) var<storage,read_write> scores: array<f32>;
    ` + (file==='conv3d_vae' ? `const DEPTH = ${depth}u;` : '') + source});
    this.layout = d.createBindGroupLayout({entries:Array.from({length:7}, (_,binding) => ({
      binding, visibility:GPUShaderStage.COMPUTE,
      buffer:{type:binding===4 || binding===6 ? 'storage' : 'read-only-storage'}
    }))});
    const layout = d.createPipelineLayout({bindGroupLayouts:[this.layout]});
    this.pipelines = new Map(await Promise.all(names.map(async entryPoint =>
      [entryPoint, await d.createComputePipelineAsync({layout,compute:{module,entryPoint}})])));
    if (this.destroyed) throw Error('VideoGPU destroyed');
    this.spare = this.arena.alloc(4);
  }

  alloc(n, bytes = this.Type.BYTES_PER_ELEMENT, limit = n*bytes*2+255) {
    const size = n*bytes;
    let i = -1;
    for (let j=0;j<this.free.length;j++) {
      const capacity = this.free[j].size;
      if (capacity>=size && capacity<=limit && (i<0 || capacity<this.free[i].size)) i=j;
    }
    return i < 0 ? this.arena.alloc(size) : this.free.splice(i,1)[0];
  }

  put(values) {
    const buf = this.arena.alloc(values.length*this.Type.BYTES_PER_ELEMENT, undefined, true);
    new this.Type(buf.getMappedRange()).set(values);
    buf.unmap();
    return buf;
  }

  weight(key, size, tail = false, pack = null) {
    const generated = typeof this.weights === 'function';
    const cacheKey = pack ? 'packed:'+key : key;
    if (this.cache.has(cacheKey)) return this.cache.get(cacheKey);
    const source = generated ? this.weights(key,size) : this.weights[key]?.data ?? this.weights[key];
    if (!source || (source.length !== size && !(tail && source.length > size && source.length % size === 0)))
      throw Error('Missing or incompatible VAE weight '+key);
    const values = source.subarray(source.length-size);
    this.cache.set(cacheKey, this.put(pack ? pack(values) : values));
    return this.cache.get(cacheKey);
  }

  release(...buffers) { this.free.push(...buffers); }

  // Queue a second chunk only when tile weights are resident. Measure both
  // from submission to completion, including time queued behind the first.
  async submitChunk() {
    this.signal?.throwIfAborted();
    this.pass.end();
    this.pass=null;
    const prior=this.pending;
    const cost=this.cost;
    const done=raceLost(this.device,submitAndWait(this.device,this.encoder));
    this.pending=done.then(ms=>({ms,cost}),error=>({error}));
    this.encoder=null;
    this.used=this.cost=0;
    if (prior) await finishChunk(this,prior);
  }

  async flush(staging) {
    this.signal?.throwIfAborted();
    if (this.pending) await finishChunk(this,this.pending);
    if (!this.encoder) return;
    this.pass?.end();
    this.pass = null;
    const encoder=this.encoder, cost=this.cost;
    this.encoder=null;
    this.cost=this.used=0;
    let ms;
    if(staging) {
      const commands=encoder.finish();
      const start=performance.now();
      this.device.queue.submit([commands]);
      await raceLost(this.device, staging.mapAsync(GPUMapMode.READ));
      ms=performance.now()-start;
    } else ms=await raceLost(this.device, submitAndWait(this.device, encoder));
    recordSubmit(this,ms,cost);
    // Only completed commands may relinquish their scratch to the driver.
    let cached = 0;
    this.free = this.free.filter(buf => {
      if (cached + buf.size <= 2**31) { cached += buf.size; return true; }
      this.arena.destroy(buf);
      return false;
    });
  }

  // p[0:2] is the absolute dispatch interval. Dispatch units are 64 logical items per workgroup.
  async run(name, count, args, inputs, out, cost = 1, scores = this.spare) {
    const d = this.device;
    for (let start=0; start<count;) {
      const budget = this.workBudget ?? 64e6;
      const step = Math.min(65535*64, Math.max(64, Math.floor(budget/cost/64)*64));
      const end = Math.min(count,start+step);
      if (this.encoder && this.cost+(end-start)*cost > budget) {
        if (this.pipelineTiles) await this.submitChunk();
        else await this.flush();
        continue; // A slow submit may have reduced the next dispatch size.
      }
      // Queue writes are ordered after all prior submits using this slot.
      const params = this.params[this.used++] ??= this.arena.alloc(256);
      d.queue.writeBuffer(params,0,new Uint32Array([start,end,...args]));
      const buffers = [0,1,2,3].map(i => inputs[i] ?? this.dummy).concat(out,params,scores);
      const bind = d.createBindGroup({layout:this.layout,entries:buffers.map((buffer,binding) =>
        ({binding,resource:{buffer}}))});
      this.encoder ??= d.createCommandEncoder();
      const pass = this.pass ??= this.encoder.beginComputePass();
      pass.setPipeline(this.pipelines.get(name));
      pass.setBindGroup(0,bind);
      pass.dispatchWorkgroups(Math.ceil((end-start)/64));
      this.cost += (end-start)*cost;
      start = end;
    }
  }

  async read(buf,n) {
    // Only the owner drains pending work. Waiters observe completion even on failure.
    while (this.reading) await this.reading;
    if (this.destroyed) throw new DOMException('Destroyed','AbortError');
    const {promise:cur,resolve}=Promise.withResolvers();
    this.reading=cur;
    try {
      while (this.pending) {
        await finishChunk(this,this.pending);
        if (this.destroyed) throw new DOMException('Destroyed','AbortError');
      }
      return await this.readBuffer(buf,n);
    } finally {
      if (this.reading===cur) this.reading=null;
      resolve();
    }
  }

  async readBuffer(buf,n) {
    this.pass?.end();
    this.pass=null;
    const bytes = n*this.Type.BYTES_PER_ELEMENT;
    let staging=this.staging;
    this.staging=null;
    if (!staging || staging.size<bytes) {
      if (staging) this.arena.destroy(staging);
      staging=this.arena.alloc(bytes,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    }
    try {
      this.encoder ??= this.device.createCommandEncoder();
      this.encoder.copyBufferToBuffer(buf,0,staging,0,Math.ceil(bytes/4)*4);
      await this.flush(staging);
      return new Float32Array(new this.Type(staging.getMappedRange(),0,n));
    } finally {
      staging.unmap();
      if (!this.destroyed && !this.staging) this.staging=staging;
      else if (!this.destroyed) this.arena.destroy(staging);
      if (!this.destroyed) this.release(buf);
    }
  }

  destroy() {
    this.destroyed = true;
    this.staging = null;
    this.arena.destroyAll();
    this.cache.clear();
    this.free.length = this.params.length = 0;
    this.weights = null;
  }
}
