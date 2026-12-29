// @ts-check
const { before, after, test } = require('node:test');
const assert = require('node:assert/strict');
const { startServer } = require('../server.mjs');
const { launchChrome } = require('./lib/cdp_runner.mjs');

let server, browser;
before(async () => {
  server = await startServer();
  browser = await launchChrome('http://127.0.0.1:' + server.address().port);
});

after(async () => {
  try {
    await browser?.close();
    if (browser) {
      assert.deepEqual(browser.leaks, []);
      assert.deepEqual(browser.errors, []);
    }
  } finally {
    if (server) await new Promise(resolve => server.close(resolve));
  }
});

exports.browserTest = (name, check) => test(name, () => check(browser));

// Run each contract independently so an earlier missing export cannot mask it.
exports.contract = (module, symbol, probe, check) => {
  exports.browserTest(symbol, async browser => {
    const result = await browser.evaluateAsync(
      "import('/src/" + module + ".js').then(async m => (" + probe + ")(m." + symbol + ", m))"
    );
    check(result);
  });
};

// Finish CJS initialization before the ES modules import this shared fixture.
if (require.main === module) queueMicrotask(() => {
  require('./00_smoke_harness.test.mjs');
  require('./01_storage_and_bench.test.mjs');
  require('./02_kernels_and_attention.test.mjs');
  require('./03_dit_and_lora.test.mjs');
  require('./04_text_encoders.test.mjs');
  require('./05_video_vae.test.mjs');
  require('./06_audio_codec.test.mjs');
  require('./07_studio_ui_offline.test.mjs');
});
