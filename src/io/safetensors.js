// @ts-check

const widths = new Map(Object.entries({ F32: 4, F16: 2, BF16: 2, I8: 1, U8: 1 }));
const maxHeader = 100_000_000;

/** @typedef {{dtype:string, shape:number[], data_offsets:[number,number]}} Descriptor */

function checkMetadata(metadata) {
  if (!metadata || typeof metadata !== 'object' || Array.isArray(metadata) ||
      Object.values(metadata).some(v => typeof v !== 'string')) throw new TypeError('Invalid metadata');
}

/** @param {Descriptor} tensor */
function byteSize({ dtype, shape }) {
  const width = widths.get(dtype);
  if (!width || !Array.isArray(shape) || !shape.every(d => Number.isSafeInteger(d) && d >= 0)) {
    throw new TypeError('Invalid dtype or shape');
  }
  const bytes = shape.reduce((a, b) => a * b, width);
  if (!Number.isSafeInteger(bytes)) throw new RangeError('Tensor too large');
  return bytes;
}

/** @param {Blob} file */
export async function parseSafetensorsHeader(file) {
  if (file.size < 8) throw new RangeError('Truncated safetensors prefix');
  // Cover small remote headers in one Range request. Never reread the prefix.
  const first = await file.slice(0,file.url?Math.min(file.size,65536):8).arrayBuffer();
  const prefix = new DataView(first);
  const headerSize = Number(prefix.getBigUint64(0, true));
  const dataOffset = headerSize + 8;
  if (!headerSize || headerSize > maxHeader || dataOffset > file.size) {
    throw new RangeError('Invalid safetensors header length');
  }
  let header = new Uint8Array(first,8,Math.min(first.byteLength-8,headerSize));
  if (dataOffset>first.byteLength) {
    const rest = new Uint8Array(await file.slice(first.byteLength,dataOffset).arrayBuffer());
    if (!header.length) header=rest;
    else {
      const joined=new Uint8Array(headerSize);
      joined.set(header);
      joined.set(rest,header.length);
      header=joined;
    }
  }
  const json = new TextDecoder('utf-8', { fatal: true }).decode(header);
  if (!json.startsWith('{')) throw new TypeError('Invalid safetensors header');
  const { __metadata__: metadata = {}, ...tensors } = JSON.parse(json);
  checkMetadata(metadata);
  /** @type {[string,Descriptor][]} */
  const entries = Object.entries(tensors);
  for (const [name, t] of entries) {
    const range = t.data_offsets;
    if (!Array.isArray(range) || range.length !== 2 || !range.every(Number.isSafeInteger) ||
        range[0] < 0 || range[1] > file.size - dataOffset || range[1] - range[0] !== byteSize(t)) {
      throw new RangeError('Invalid tensor range: ' + name);
    }
  }
  entries.sort(([, a], [, b]) => a.data_offsets[0] - b.data_offsets[0] ||
    a.data_offsets[1] - b.data_offsets[1]);
  let cursor = 0;
  for (const [, { data_offsets: [start, end] }] of entries) {
    if (start !== cursor) throw new RangeError('Gap or overlap in tensor ranges');
    cursor = end;
  }
  if (cursor !== file.size - dataOffset) throw new RangeError('Trailing tensor data');
  return { headerSize, dataOffset, metadata, tensors: Object.fromEntries(entries) };
}

/** @param {ArrayBuffer} buffer @param {string} dtype */
export function decodeTensor(buffer, dtype) {
  if (dtype === 'F32') return new Float32Array(buffer);
  if (dtype === 'I8') return Float32Array.from(new Int8Array(buffer));
  if (dtype === 'U8') return Float32Array.from(new Uint8Array(buffer));
  const words = new Uint16Array(buffer);
  if (dtype === 'BF16') {
    const bits=new Uint32Array(words.length);
    for(let i=0;i<words.length;i++) bits[i]=words[i]<<16;
    return new Float32Array(bits.buffer);
  }
  if (typeof Float16Array!=='undefined') return new Float32Array(new Float16Array(buffer));
  return Float32Array.from(words, x => {
    const sign = x & 32768 ? -1 : 1;
    const exp = (x >> 10) & 31, mantissa = x & 1023;
    if (exp === 31) return mantissa ? NaN : sign * Infinity;
    return sign * (exp ? (1024 + mantissa) * 2 ** (exp - 25) : mantissa * 2 ** -24);
  });
}

/** Chunks are element-aligned. byteOffset is relative to the original tensor.
 * @param {Blob} file
 * @param {(chunk:Descriptor & {name:string,byteOffset:number,last:boolean,data:Float32Array|Uint8Array|ArrayBuffer})=>unknown} onTensor
 * @param {{chunkBytes?:number, output?:'f32'|'raw'|'arrayBuffer',header?:Awaited<ReturnType<typeof parseSafetensorsHeader>>}} [options] */
export async function streamSafetensorsTensors(file, onTensor, { chunkBytes = 16 << 20, output = 'f32', header } = {}) {
  if (!Number.isSafeInteger(chunkBytes) || chunkBytes < 1 ||
      !['f32', 'raw', 'arrayBuffer'].includes(output)) throw new RangeError('Invalid stream options');
  header ??= await parseSafetensorsHeader(file);
  for (const [name, tensor] of Object.entries(header.tensors)) {
    const [start, end] = tensor.data_offsets;
    const width = widths.get(tensor.dtype);
    const step = Math.max(1, Math.floor(Math.min(chunkBytes, 256 << 20) / width)) * width;
    let pos = start;
    do {
      const next = Math.min(end, pos + step);
      const buffer = await file.slice(header.dataOffset + pos, header.dataOffset + next).arrayBuffer();
      const data = output === 'f32' ? decodeTensor(buffer, tensor.dtype) :
        output === 'raw' ? new Uint8Array(buffer) : buffer;
      await onTensor({ ...tensor, name, byteOffset: pos - start, last: next === end, data });
      pos = next;
    } while (pos < end);
  }
  return header;
}

/** Data is already encoded in the declared dtype, little-endian.
 * @param {Record<string,{dtype:string,shape:number[],data:ArrayBuffer|ArrayBufferView}>} tensors
 * @param {Record<string,string>} [metadata] */
export function serializeSafetensors(tensors, metadata = {}) {
  checkMetadata(metadata);
  const header = Object.create(null);
  header.__metadata__ = metadata;
  const parts = [];
  let pos = 0;
  for (const [name, { dtype, shape, data }] of Object.entries(tensors)
    .sort(([, a], [, b]) => widths.get(b.dtype) - widths.get(a.dtype))) {
    const end = pos + data.byteLength;
    const descriptor = { dtype, shape, data_offsets: /** @type {[number,number]} */ ([pos, end]) };
    if (name === '__metadata__' || byteSize(descriptor) !== data.byteLength) {
      throw new TypeError('Invalid tensor: ' + name);
    }
    header[name] = descriptor;
    parts.push(data);
    pos = end;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const size = Math.ceil(json.length / 8) * 8;
  if (size > maxHeader) throw new RangeError('Header too large');
  const prefix = new DataView(new ArrayBuffer(8));
  prefix.setBigUint64(0, BigInt(size), true);
  return new Blob([prefix, json, ' '.repeat(size - json.length), ...parts]);
}
