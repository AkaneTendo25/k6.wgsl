import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

function firstExisting(candidates) {
  for (const candidate of candidates) {
    if (candidate && existsSync(candidate)) return candidate;
  }
  return null;
}

export function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const candidates = process.platform === 'win32'
    ? [
        path.join(process.env.PROGRAMFILES ?? '', 'Google', 'Chrome', 'Application', 'chrome.exe'),
        path.join(process.env['PROGRAMFILES(X86)'] ?? '', 'Google', 'Chrome', 'Application', 'chrome.exe'),
        path.join(process.env.LOCALAPPDATA ?? '', 'Google', 'Chrome', 'Application', 'chrome.exe'),
      ]
    : process.platform === 'darwin'
      ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
      : ['/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser'];
  const found = firstExisting(candidates);
  if (found) return found;
  for (const cmd of ['google-chrome', 'chromium', 'chromium-browser', 'chrome']) {
    const probe = spawnSync(process.platform === 'win32' ? 'where' : 'which', [cmd], { encoding: 'utf8', windowsHide: true });
    if (probe.status === 0 && probe.stdout.trim()) return probe.stdout.trim().split(/\r?\n/)[0];
  }
  throw new Error('Chrome/Chromium binary not found; set CHROME_PATH');
}

export function findPython() {
  if (process.env.PYTHON) return process.env.PYTHON;
  if (process.platform === 'win32') {
    const win = firstExisting([
      path.join(process.env.PROGRAMFILES ?? '', 'Python310', 'python.exe'),
      path.join(process.env.PROGRAMFILES ?? '', 'Python311', 'python.exe'),
      path.join(process.env.PROGRAMFILES ?? '', 'Python312', 'python.exe'),
      path.join(process.env.LOCALAPPDATA ?? '', 'Programs', 'Python', 'Python310', 'python.exe'),
      path.join(process.env.LOCALAPPDATA ?? '', 'Programs', 'Python', 'Python311', 'python.exe'),
      path.join(process.env.LOCALAPPDATA ?? '', 'Programs', 'Python', 'Python312', 'python.exe'),
    ]);
    if (win) return win;
  }
  for (const cmd of ['python3', 'python']) {
    const probe = spawnSync(cmd, ['--version'], { encoding: 'utf8', windowsHide: true });
    if (probe.status === 0) return cmd;
  }
  throw new Error('Python interpreter not found; set PYTHON');
}

export function testTempDir(sub = '') {
  const base = process.env.K6_TEST_DIR ?? path.join(os.tmpdir(), 'k6-wgsl-tests');
  return sub ? path.join(base, sub) : base;
}
