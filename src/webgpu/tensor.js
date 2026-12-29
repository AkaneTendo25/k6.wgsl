// @ts-check

/** @param {number} bytes */
export function align256(bytes) {
  const size = Math.ceil(bytes / 256) * 256;
  if (!Number.isSafeInteger(bytes) || bytes < 0 || !Number.isSafeInteger(size)) {
    throw new RangeError('Invalid byte length');
  }
  return size;
}

/** @param {GPUDevice} device @param {GPUCommandEncoder} encoder */
export async function submitAndWait(device, encoder) {
  const commands = encoder.finish();
  const start = performance.now();
  device.queue.submit([commands]);
  await device.queue.onSubmittedWorkDone();
  return performance.now() - start;
}

/** @param {GPUDevice} device @param {number} total @param {number} chunk
 * @param {(encoder:GPUCommandEncoder, start:number, count:number)=>void} encode */
export async function submitChunks(device, total, chunk, encode) {
  if (!Number.isSafeInteger(chunk) || chunk < 1) throw new RangeError('Invalid chunk');
  const times = [];
  for (let start = 0; start < total; start += chunk) {
    const encoder = device.createCommandEncoder();
    encode(encoder, start, Math.min(chunk, total - start));
    times.push(await submitAndWait(device, encoder));
  }
  return times;
}

export class GpuArena {
  allocatedBytes = 0;
  peakBytes = 0;
  buffers = new Set();

  /** @param {GPUDevice} device */
  constructor(device) { this.device = device; }

  /** @param {number} bytes */
  alloc(bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        mappedAtCreation = false) {
    const size = align256(bytes);
    if (!size || size > this.device.limits.maxBufferSize) throw new RangeError('maxBufferSize');
    if ((usage & GPUBufferUsage.STORAGE) && size > this.device.limits.maxStorageBufferBindingSize) {
      throw new RangeError('maxStorageBufferBindingSize');
    }
    const buffer = this.device.createBuffer({ size, usage, mappedAtCreation });
    this.maxBufferBytes=Math.max(this.maxBufferBytes??0,size);
    this.buffers.add(buffer);
    this.allocatedBytes += size;
    this.peakBytes = Math.max(this.peakBytes, this.allocatedBytes);
    return buffer;
  }

  /** @param {GPUBuffer} buffer */
  binding(buffer, offset = 0, size = buffer.size - offset) {
    if (align256(offset) !== offset || !Number.isSafeInteger(size) || size <= 0 ||
        size % 4 || offset + size > buffer.size || size > this.device.limits.maxStorageBufferBindingSize) {
      throw new RangeError('Invalid storage binding');
    }
    return { buffer, offset, size };
  }

  /** @param {GPUBuffer} buffer */
  destroy(buffer) {
    if (this.buffers.delete(buffer)) {
      this.allocatedBytes -= buffer.size;
      buffer.destroy();
    }
  }

  destroyAll() {
    for (const buffer of this.buffers) this.destroy(buffer);
  }

  /** @param {ArrayBufferView} data */
  async upload(data) {
    const bytes = data.byteLength;
    const staging = this.alloc(bytes, GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, true);
    let dst;
    try {
      new Uint8Array(staging.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, bytes));
      staging.unmap();
      dst = this.alloc(bytes);
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(staging, 0, dst, 0, Math.ceil(bytes / 4) * 4);
      await submitAndWait(this.device, encoder);
      return dst;
    } catch (error) {
      if (dst) this.destroy(dst);
      throw error;
    } finally { this.destroy(staging); }
  }

  /** @param {GPUBuffer} buffer */
  async readback(buffer, bytes = buffer.size, offset = 0) {
    if (offset % 4 || offset < 0 || offset + bytes > buffer.size) throw new RangeError('Read range');
    const staging = this.alloc(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, offset, staging, 0, Math.ceil(bytes / 4) * 4);
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const data = staging.getMappedRange().slice(0, bytes);
      staging.unmap();
      return data;
    } finally { this.destroy(staging); }
  }
}
