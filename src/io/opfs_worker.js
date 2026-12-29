// @ts-check
const encoder = new TextEncoder();

function supportsSyncHandle() {
  return typeof FileSystemFileHandle !== 'undefined' &&
    typeof FileSystemFileHandle.prototype.createSyncAccessHandle === 'function';
}

async function writeFileSync(dir, path, bytes, flush = false) {
  const handle = await dir.getFileHandle(path, { create: true });
  const access = await handle.createSyncAccessHandle();
  try {
    access.truncate(0);
    let written = 0;
    while (written < bytes.byteLength) {
      const n = access.write(bytes.subarray(written), { at: written });
      if (!n) throw new Error('Short OPFS write: ' + path);
      written += n;
    }
    if (flush) access.flush();
  } finally {
    access.close();
  }
}

async function readManifest(dir, name) {
  try {
    const handle = await dir.getFileHandle(name + '.json');
    return JSON.parse(await (await handle.getFile()).text());
  } catch (error) {
    if (error?.name !== 'NotFoundError') throw error;
    return null;
  }
}

let chain = Promise.resolve();

self.onmessage = ({ data }) => {
  const { id, type } = data;
  if (type === 'probe') {
    self.postMessage({ id, ok: supportsSyncHandle() });
    return;
  }
  chain = chain.then(() => handleWrite(data), () => handleWrite(data));
};

async function handleWrite(data) {
  const { id, namespace, name, partId, maxShardBytes, metadata, payload } = data;
  if (!supportsSyncHandle()) {
    self.postMessage({ id, error: { name: 'NotSupportedError', message: 'SyncAccessHandle unavailable', code: 'UNSUPPORTED' } });
    return;
  }
  const parts = [];
  let dir, old = null, wroteManifest = false;
  try {
    const root = await navigator.storage.getDirectory();
    dir = await root.getDirectoryHandle(namespace, { create: true });
    old = await readManifest(dir, name);
    const isBlob = typeof payload?.arrayBuffer === 'function';
    const view = isBlob ? null : payload instanceof ArrayBuffer
      ? new Uint8Array(payload)
      : new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength);
    const size = isBlob ? payload.size : view.byteLength;
    const manifest = { name, size, metadata, parts };
    for (let i = 0; i < size; i += maxShardBytes) {
      const part = name + '.' + partId + '.' + parts.length;
      parts.push(part);
      const chunk = isBlob
        ? new Uint8Array(await payload.slice(i, Math.min(size, i + maxShardBytes)).arrayBuffer())
        : view.subarray(i, Math.min(size, i + maxShardBytes));
      await writeFileSync(dir, part, chunk, false);
    }
    wroteManifest = true;
    await writeFileSync(dir, name + '.json', encoder.encode(JSON.stringify(manifest)), true);
    if (old) {
      for (const part of old.parts) await dir.removeEntry(part).catch(() => {});
    }
    self.postMessage({ id, manifest });
  } catch (error) {
    if (dir) {
      for (const part of parts) await dir.removeEntry(part).catch(() => {});
      if (!old && wroteManifest) await dir.removeEntry(name + '.json').catch(() => {});
    }
    self.postMessage({
      id,
      error: { name: error?.name || 'Error', message: error?.message || String(error), code: error?.code || '' },
    });
  }
}
