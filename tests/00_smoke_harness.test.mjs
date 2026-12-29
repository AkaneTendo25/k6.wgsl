import assert from 'node:assert/strict';
import { get } from 'node:http';
import suite from './index.js';

function request(origin, path) {
  return new Promise((resolve, reject) => {
    get(origin, { path }, res => {
      res.resume();
      resolve(res);
    }).on('error', reject);
  });
}

suite.browserTest('Offline server, browser ES modules and hardware WebGPU', async browser => {
  const js = await request(browser.origin, '/src/errors.js');
  assert.equal(js.statusCode, 200);
  assert.match(js.headers['content-type'], /^text\/javascript/);
  for (const route of ['/.private/secret.txt',
    '/.git/config', '/../', '/%2e%2e/src/errors.js', '/.PRIVATE%5csecret.txt', '/%2egit/config']) {
    assert.ok([403, 404].includes((await request(browser.origin, route)).statusCode), route);
  }

  const gpu = await browser.evaluateAsync(`(async () => {
    const mod = await import('/src/errors.js');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No GPU adapter');
    const { vendor, architecture, description, device, isFallbackAdapter } = adapter.info;
    return {
      browser: navigator.userAgent,
      errorClass: mod.NotImplementedError.name,
      info: { vendor, architecture, description, device, isFallbackAdapter },
      maxBufferSize: adapter.limits.maxBufferSize,
    };
  })()`);
  console.log(JSON.stringify(gpu));
  assert.match(gpu.browser, /Chrome\//);
  assert.equal(gpu.errorClass, 'NotImplementedError');
  assert.equal(gpu.info.isFallbackAdapter, false);
  assert.ok(gpu.info.vendor);
  assert.doesNotMatch(Object.values(gpu.info).join(' '), /swiftshader|\bwarp\b|software/i);
  assert.ok(gpu.maxBufferSize >= 2 ** 31);
  const workerUrl = browser.origin + '/src/errors.js?worker';
  const status = await browser.evaluateAsync(`(async () => {
    const source = "fetch('" + location.origin + "/src/errors.js?worker').then(r => postMessage(r.status))";
    const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
    const worker = new Worker(url);
    try {
      return await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Worker fetch timeout')), 5000);
        worker.onmessage = e => { clearTimeout(timer); resolve(e.data); };
        worker.onerror = e => reject(new Error(e.message));
      });
    } finally {
      worker.terminate();
      URL.revokeObjectURL(url);
    }
  })()`);
  assert.equal(status, 200);
  assert.ok(browser.requests.includes(workerUrl));
  assert.deepEqual(browser.errors, []);
  assert.deepEqual(browser.leaks, []);
});
