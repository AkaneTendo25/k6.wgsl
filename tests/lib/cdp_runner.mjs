import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import path from 'node:path';
import { rm } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { findChrome, testTempDir } from './env.mjs';

const chrome = findChrome();

function deadline(promise, label, ms = 10000) {
  let timer;
  return Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error('Timeout: ' + label)), ms);
  })]).finally(() => clearTimeout(timer));
}

function connect(child) {
  return new Promise((resolve, reject) => {
    let output = '';
    child.once('error', reject);
    child.once('exit', code => reject(new Error('Chrome exited: ' + code)));
    child.stderr.setEncoding('utf8').on('data', chunk => {
      output = (output + chunk).slice(-4096);
      const endpoint = output.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/devtools\/browser\/[\da-f-]{36})/i);
      if (endpoint) resolve(endpoint[1]);
    });
  });
}

function transport(socket, event) {
  let id = 0;
  const pending = new Map();
  socket.onmessage = ({ data }) => {
    const msg = JSON.parse(data);
    if (!msg.id) return event(msg);
    const call = pending.get(msg.id);
    if (!call) return;
    if (msg.error) call.reject(new Error(call.method + ': ' + msg.error.message));
    else call.resolve(msg.result);
    pending.delete(msg.id);
  };
  socket.onclose = () => {
    for (const call of pending.values()) call.reject(new Error('Chrome disconnected'));
    pending.clear();
  };
  return (method, params = {}, sessionId) => {
    const n = ++id;
    return deadline(new Promise((resolve, reject) => {
      pending.set(n, { resolve, reject, method });
      socket.send(JSON.stringify({ id: n, method, params, sessionId }));
    }), method, method === 'Runtime.evaluate' ? 120000 : 10000)
      .finally(() => pending.delete(n));
  };
}

export async function launchChrome(origin, directory = undefined) {
  const parent = directory ?? testTempDir();
  mkdirSync(parent, { recursive: true });
  const profile = mkdtempSync(path.join(parent, 'k6-cdp-'));
  const child = spawn(chrome, [
    '--headless=new', '--enable-gpu', '--disable-software-rasterizer',
    '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0',
    '--user-data-dir=' + profile, '--no-first-run', '--no-default-browser-check',
    '--disable-background-networking', '--disable-component-update', '--disable-sync',
    '--disable-extensions', '--disable-default-apps', '--disable-quic',
    '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
    'about:blank',
  ], { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] });
  const exited = new Promise(resolve => child.once('exit', resolve));
  function running() {
    if (!child.pid || child.exitCode !== null || child.signalCode) return false;
    try { process.kill(child.pid, 0); return true; }
    catch (e) { if (e.code === 'ESRCH') return false; throw e; }
  }
  let socket, send, session, loaded;
  const errors = [], leaks = [], requests = [];
  function killTree() {
    if (running()) {
      const kill = spawnSync('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'],
        { windowsHide: true, timeout: 3000 });
      if (kill.status !== 0) child.kill();
    }
  }
  const transient = new Set(['EBUSY', 'EPERM', 'ENOTEMPTY', 'EACCES']);
  function cleanup() {
    killTree();
    try { rmSync(profile, { recursive: true, force: true }); }
    catch (e) { if (!transient.has(e.code)) throw e; }
  }
  const interrupt = () => process.exit(130);
  process.once('exit', cleanup);
  process.once('SIGINT', interrupt);
  process.once('SIGTERM', interrupt);
  async function close() {
    try {
      if (send && child.exitCode === null) {
        send('Browser.close').catch(() => {});
        await deadline(exited, 'Browser.close', 2000).catch(() => {});
      }
      // Only a live parent reliably identifies the isolated tree. Descendants
      // can release their Windows profile locks after the parent has exited.
      killTree();
      socket?.close();
      // On a saturated Windows host libuv can deliver exit well after the
      // process has gone. Still fail if a live browser survives termination.
      const stopBy = Date.now() + 20000;
      while (running()) {
        if (Date.now() >= stopBy) throw new Error('Chrome survived tree termination');
        await Promise.race([exited, delay(150)]);
      }
      const until = Date.now() + 8000;
      for (;;) {
        try { await rm(profile, { recursive: true, force: true }); break; }
        catch (e) {
          if (!transient.has(e.code)) throw e;
          if (Date.now() >= until) break;
          await delay(100);
        }
      }
    } finally {
      process.off('exit', cleanup);
      process.off('SIGINT', interrupt);
      process.off('SIGTERM', interrupt);
    }
  }

  const command = (method, params) => send(method, params, session);
  async function protect(id, type = 'page') {
    // Dedicated workers share the page's Fetch interceptor in Chrome 159.
    if (type !== 'worker') await send('Fetch.enable', { patterns: [{ urlPattern: '*' }] }, id);
    await send('Network.enable', {}, id);
    await send('Runtime.enable', {}, id);
    await send('Log.enable', {}, id);
    await send('Target.setAutoAttach', {
      autoAttach: true, waitForDebuggerOnStart: true, flatten: true,
    }, id);
  }
  function allowed(url) {
    const u = new URL(url);
    if (['data:', 'about:', 'blob:'].includes(u.protocol) || u.hostname === '127.0.0.1') return true;
    leaks.push(u.origin);
    return false;
  }
  async function event({ method, params: p, sessionId: id }) {
    if (method === 'Target.attachedToTarget') {
      await protect(p.sessionId, p.targetInfo.type);
      await send('Runtime.runIfWaitingForDebugger', {}, p.sessionId);
    } else if (method === 'Fetch.requestPaused') {
      const requestId = p.requestId;
      requests.push(p.request.url);
      if (!allowed(p.request.url)) {
        await send('Fetch.failRequest', { requestId, errorReason: 'BlockedByClient' }, id);
      } else if (p.resourceType === 'Document' && new URL(p.request.url).origin === origin) {
        // Serve the local server's original HTML directly to the test page.
        const response = await fetch(p.request.url, { redirect: 'manual', headers: { connection: 'close' } });
        await send('Fetch.fulfillRequest', {
          requestId, responseCode: response.status,
          responseHeaders: Array.from(response.headers, ([name, value]) => ({ name, value })),
          body: Buffer.from(await response.arrayBuffer()).toString('base64'),
        }, id);
      } else await send('Fetch.continueRequest', { requestId }, id);
    } else if (method === 'Network.webSocketCreated') allowed(p.url);
    else if (method === 'Runtime.exceptionThrown') errors.push(p.exceptionDetails.exception?.description ?? p.exceptionDetails.text);
    else if (method === 'Runtime.consoleAPICalled' && ['error', 'assert'].includes(p.type)) {
      errors.push(p.args.map(a => a.value ?? a.description).join(' '));
    } else if (method === 'Log.entryAdded' && p.entry.level === 'error') errors.push(p.entry.text);
    else if (method === 'Page.loadEventFired' && id === session) loaded?.();
  }
  async function navigate(route) {
    const url = new URL(route, origin);
    if (url.origin !== origin) throw new Error('Invalid origin');
    const ready = new Promise(resolve => { loaded = resolve; });
    const result = await command('Page.navigate', { url: url.href });
    if (result.errorText) throw new Error(result.errorText);
    await deadline(ready, 'navigation');
  }
  async function evaluateAsync(expression) {
    const { result, exceptionDetails } = await command('Runtime.evaluate', {
      expression, awaitPromise: true, returnByValue: true,
    });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  }
  try {
    socket = new WebSocket(await deadline(connect(child), 'Chrome startup'));
    await deadline(new Promise((resolve, reject) => {
      socket.onopen = resolve;
      socket.onerror = () => reject(new Error('CDP connection failed'));
    }), 'CDP connection');
    send = transport(socket, msg => event(msg).catch(e => errors.push(e.message)));
    const { targetInfos } = await send('Target.getTargets');
    const { targetId } = targetInfos.find(t => t.type === 'page');
    ({ sessionId: session } = await send('Target.attachToTarget', { targetId, flatten: true }));
    await command('Page.enable');
    await protect(session);
    await navigate('/tests/harness.html');
    const resize=(width,height)=>command('Emulation.setDeviceMetricsOverride', {
      width,height,deviceScaleFactor:1,mobile:false,
    });
    return { command, origin, navigate, evaluateAsync, errors, leaks, requests, close, resize };
  } catch (error) {
    await close();
    throw error;
  }
}
