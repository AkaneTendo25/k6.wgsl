// @ts-check

function validate(name) {
  if (!/^[\w.-]+\.k6(w|cache|prompt)$/.test(name)) throw new TypeError('Invalid shard name');
}

let syncWorker = null;
let syncWorkerState = 'unknown'; // 'unknown' | 'ready' | 'unsupported'
let syncProbePromise = null;
let syncIdleTimer = null;
let nextWorkerReq = 1;
const workerPending = new Map();

function scheduleWorkerIdle() {
  clearTimeout(syncIdleTimer);
  if (!workerPending.size && syncWorker) {
    syncIdleTimer = setTimeout(() => {
      if (!workerPending.size && syncWorker) {
        syncWorker.terminate();
        syncWorker = null;
      }
    }, 15000);
  }
}

function rejectAllWorker(reason) {
  for (const [, { reject }] of workerPending) reject(reason);
  workerPending.clear();
  if (syncWorker) {
    syncWorker.terminate();
    syncWorker = null;
  }
  syncWorkerState = 'unsupported';
}

function ensureWorker() {
  if (syncWorkerState === 'unsupported' || typeof Worker === 'undefined') return null;
  if (syncWorker) return syncWorker;
  try {
    const w = new Worker(new URL('./opfs_worker.js', import.meta.url), { type: 'module' });
    w.onmessage = ({ data }) => {
      const entry = workerPending.get(data.id);
      if (!entry) return;
      workerPending.delete(data.id);
      scheduleWorkerIdle();
      if (data.error) {
        const err = new Error(data.error.message);
        err.name = data.error.name || 'Error';
        err.code = data.error.code;
        entry.reject(err);
      } else {
        entry.resolve(data);
      }
    };
    w.onerror = ev => rejectAllWorker(new Error(ev.message || 'OPFS worker failed'));
    syncWorker = w;
    return w;
  } catch {
    syncWorkerState = 'unsupported';
    return null;
  }
}

async function workerReady() {
  if (syncWorkerState === 'ready') return ensureWorker() !== null;
  if (syncWorkerState === 'unsupported') return false;
  if (!syncProbePromise) {
    syncProbePromise = (async () => {
      const w = ensureWorker();
      if (!w) return false;
      const id = nextWorkerReq++;
      try {
        const res = await new Promise((resolve, reject) => {
          workerPending.set(id, { resolve, reject });
          w.postMessage({ id, type: 'probe' });
        });
        syncWorkerState = res.ok ? 'ready' : 'unsupported';
        if (!res.ok && syncWorker) {
          syncWorker.terminate();
          syncWorker = null;
        }
        return res.ok;
      } catch {
        syncWorkerState = 'unsupported';
        return false;
      } finally {
        syncProbePromise = null;
      }
    })();
  }
  return syncProbePromise;
}

/** Each shard has a manifest published only after all of its parts are closed. */
export class OpfsShardStore {
  /** @param {string} namespace */
  constructor(namespace, { maxShardBytes = 512 * 2 ** 20 } = {}) {
    if (!/^[\w-]+$/.test(namespace) || !Number.isSafeInteger(maxShardBytes) || maxShardBytes < 1) {
      throw new TypeError('Invalid namespace or part size');
    }
    this.namespace = namespace;
    this.maxShardBytes = maxShardBytes;
    this.root = Promise.resolve().then(()=>navigator.storage.getDirectory());
    this.dir = this.root.then(root => root.getDirectoryHandle(namespace, { create: true }));
    this.dir.catch(()=>{}); // Deferred readers handle denied or unavailable storage.
  }

  getQuotaEstimate() { return navigator.storage.estimate(); }

  async manifest(name) {
    validate(name);
    const handle = await (await this.dir).getFileHandle(name + '.json');
    return JSON.parse(await (await handle.getFile()).text());
  }

  async list() {
    const names = [];
    for await (const name of (await this.dir).keys()) {
      if (name.endsWith('.json')) names.push(name.slice(0, -5));
    }
    return names.sort();
  }

  /** @param {string} name @param {Blob|ArrayBuffer|ArrayBufferView} data @param {Record<string,unknown>} [metadata] @param {{transfer?:boolean}} [options] */
  async write(name, data, metadata = {}, options = {}) {
    validate(name);
    // Serialize updates from same-origin tabs so a losing writer cannot
    // orphan its parts or remove the previous generation twice.
    const save=()=>this.writeParts(name,data,metadata,options);
    return navigator.locks?navigator.locks.request(this.namespace+'/'+name,save):save();
  }

  async writeParts(name,data,metadata,{transfer=false}={}) {
    if (await workerReady()) {
      const w = ensureWorker();
      if (w) {
        const id = nextWorkerReq++;
        const partId = crypto.randomUUID();
        const isBuffer = data instanceof ArrayBuffer;
        const isFullView = ArrayBuffer.isView(data) && data.byteOffset === 0 && data.byteLength === data.buffer.byteLength;
        const transferList = transfer && isBuffer ? [data]
          : transfer && isFullView ? [data.buffer] : [];
        clearTimeout(syncIdleTimer);
        try {
          const { manifest } = await new Promise((resolve, reject) => {
            workerPending.set(id, { resolve, reject });
            w.postMessage({
              id, namespace: this.namespace, name, partId,
              maxShardBytes: this.maxShardBytes, metadata, payload: data,
            }, transferList);
          });
          return manifest;
        } catch (error) {
          if (error?.code !== 'UNSUPPORTED') throw error;
          syncWorkerState = 'unsupported';
        }
      }
    }
    const dir = await this.dir;
    const old = await this.manifest(name).catch(error => {
      if (error.name !== 'NotFoundError') throw error;
    });
    const blob = typeof data?.arrayBuffer === "function" ? data : new Blob([data]);
    const id = crypto.randomUUID();
    const parts = [];
    async function save(path, content) {
      const handle = await dir.getFileHandle(path, { create: true });
      const writer = await handle.createWritable();
      try {
        await writer.write(content);
        await writer.close();
      } catch (error) {
        await writer.abort().catch(() => {});
        throw error;
      }
    }
    const manifest = { name, size: blob.size, metadata, parts };
    let wroteManifest = false;
    try {
      for (let i = 0; i < blob.size; i += this.maxShardBytes) {
        const part = name + '.' + id + '.' + parts.length;
        parts.push(part);
        const chunk=blob.slice(i,i+this.maxShardBytes);
        await save(part,chunk instanceof Blob?chunk:await chunk.arrayBuffer());
      }
      wroteManifest = true;
      await save(name + '.json', JSON.stringify(manifest));
    } catch (error) {
      for (const part of parts) await dir.removeEntry(part).catch(() => {});
      if (!old && wroteManifest) await dir.removeEntry(name + '.json').catch(() => {});
      throw error;
    }
    if (old) for (const part of old.parts) await dir.removeEntry(part);
    return manifest;
  }

  /** @param {string} name @returns {Promise<Blob>} */
  async read(name) {
    const { parts, size } = await this.manifest(name);
    const dir = await this.dir;
    const files = [];
    for (const part of parts) files.push(await (await dir.getFileHandle(part)).getFile());
    const blob = new Blob(files);
    if (blob.size !== size) throw new Error('Incomplete OPFS shard: ' + name);
    return blob;
  }

  async delete(name) {
    const { parts } = await this.manifest(name);
    const dir = await this.dir;
    await dir.removeEntry(name + '.json');
    for (const part of parts) await dir.removeEntry(part);
  }

  /** Remove the whole namespace and retire this store. */
  async clear() {
    await this.dir;
    await (await this.root).removeEntry(this.namespace, { recursive: true });
  }
}
