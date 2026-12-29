// @ts-check
const paths={
  gate:'M3 5h18v14H3zM7 5v14M17 5v14M3 9h4M17 9h4M3 15h4M17 15h4',
  sliders:'M4 7h10m4 0h2M4 12h4m4 0h8M4 17h12m4 0h0M14 5v4M8 10v4M16 15v4',
  upload:'M4 15v5h16v-5M12 16V3m-5 5 5-5 5 5',
  download:'M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5',
  play:'M6 4v16l13-8z',
  reset:'M4 5v6h6M4 11a8 8 0 1 1 2 7',
  folder:'M3 6h6l2 2h10v11H3z',
  wave:'M2 12h2m3-5v10M12 3v18m5-15v12m4-8v4',
  stop:'M6 6h12v12H6z',
  close:'M6 6l12 12M18 6 6 18',
};
const icon=k=>`<svg aria-hidden="true" viewBox="0 0 24 24"><path d="${paths[k]}"/></svg>`;
const number=(id,label,value,min,max,step=1)=>`<label><span>${label}</span><input type="number" id="${id}" value="${value}" min="${min}" max="${max}" step="${step}" required></label>`;
const metric=(id,label)=>`<div><span>${label}</span><strong id="${id}">—</strong></div>`;

export const markup=`
<header class="topbar">
  <div class="brand">
    ${icon('gate')}
    <h1>K6.WGSL</h1>
    <span class="status-pill">
      <span class="led" id="readyLed" data-state="idle"></span>
      <span id="model">No weights</span>
    </span>
    <span class="lora-chip" id="badge" hidden></span>
  </div>

  <nav class="mode-switch" aria-label="Studio workspace">
    <button type="button" id="generateTab" aria-pressed="true">Studio</button>
    <button type="button" id="trainTab" aria-pressed="false">Train LoRA</button>
  </nav>

  <div class="top-right">
    <button type="button" id="settingsBtn" class="ghost" aria-expanded="false" aria-controls="settingsDrawer">
      ${icon('sliders')}<span>Settings</span>
    </button>
  </div>
</header>

<div class="workspace">
  <main class="stage">
    <div id="output" class="cinema">
      <div class="screen">
        <canvas id="preview" width="960" height="540" aria-label="Cinema viewport"></canvas>
        <video hidden controls playsinline></video>
        <div id="overlay" hidden>
          <div class="hud-row"><span id="phase">Starting…</span><span id="eta">00:00</span></div>
          <span id="cacheStatus" class="mono-dim"></span>
          <progress id="timeline" value="0"></progress>
        </div>
        <div id="mountBay" class="mount-bay">
          <p class="mount-kicker">KANDINSKY 6.0 LITE · 3.18B · WEBGPU</p>
          <h2>Mount Real Checkpoint</h2>
          <p id="empty" class="mount-copy">Connect a local Diffusers folder, reload OPFS cache, or start the server with <code>--weights-dir</code>.</p>
          <div class="mount-actions">
            <button type="button" id="mountConnect" class="amber" hidden>Connect Local Server</button>
            <button type="button" id="mountFolder" class="solid">${icon('folder')}Select Diffusers Folder</button>
            <button type="button" id="mountOpfs" class="ghost">Use OPFS Cache</button>
          </div>
          <div class="mount-cmd"><code>node server.mjs --weights-dir /path/to/weights</code></div>
        </div>
      </div>

      <div id="resultsTray" class="results-tray" hidden>
        <div id="filmstrip" aria-label="Keyframes">
          ${Array.from({length:5},(_,i)=>`<button type="button" aria-label="Frame ${i+1}"><canvas width="96" height="54"></canvas><span>0${i+1}</span></button>`).join('')}
        </div>
        <div class="audiobar">
          <div class="audio-meta">${icon('wave')}<span>44.1 kHz</span></div>
          <div class="wave-wrap">
            <canvas id="wave" width="900" height="64" aria-label="Audio waveform"></canvas>
            <audio controls hidden></audio>
          </div>
          <div class="transport">
            <select id="display" aria-label="Preview layer">
              <option value="live">Live RGB</option>
              <option value="taehv">TAEHV</option>
              <option value="final">Final HQ</option>
            </select>
            <button type="button" id="play" disabled>${icon('play')}<span>Play</span></button>
            <button type="button" id="webm" disabled>${icon('download')}<span>WebM</span></button>
            <button type="button" id="wav" disabled>${icon('download')}<span>WAV</span></button>
          </div>
        </div>
      </div>

      <div id="errorBanner" class="error-banner" role="alert" hidden>
        <span id="errorText"></span>
        <div class="error-actions">
          <button type="button" id="errorLogs" class="ghost">Logs</button>
          <button type="button" id="errorDismiss" class="icon-btn" aria-label="Dismiss error">${icon('close')}</button>
        </div>
      </div>

      <form id="generation" class="composer">
        <progress id="genProgress" value="0"></progress>
        <textarea id="prompt" rows="2" placeholder="Describe the shot, camera motion, lighting, and sound…">Close-up of a vintage steam locomotive rolling past a misty mountain bridge at golden hour, rhythmic chugging</textarea>
        <div class="composer-bar">
          <div class="composer-controls">
            <div class="seg" role="group" aria-label="Output type">
              <button type="button" id="modeVideo" aria-pressed="true">Video + Audio</button>
              <button type="button" id="t2i" data-preset="t2i" aria-pressed="false">Image</button>
            </div>
            <div class="seg" role="group" aria-label="Quality preset">
              <button type="button" id="fast" data-preset="fast" aria-pressed="true">Fast</button>
              <button type="button" id="hq" data-preset="hq" aria-pressed="false">HQ</button>
            </div>
            <span id="formatSummary" class="mono-dim">480×288 · 33f</span>
          </div>
          <div class="composer-actions">
            <button type="button" id="cancel" class="danger" hidden>${icon('stop')}<span>Stop</span></button>
            <button type="submit" id="generate" class="amber">Generate</button>
          </div>
        </div>
      </form>
    </div>

    <div id="metrics" class="train-workspace" hidden>
      <div class="train-main">
        <div class="slate">
          <div class="slate-left">
            <strong>K6Lite 3.18B · LoRA Training</strong>
            <span class="mono-dim" id="active">No active adapter</span>
          </div>
          <div class="slate-right">
            <span id="iteration" class="mono-dim">Awaiting training</span>
            <button type="button" id="cancelTrain" class="danger" disabled>${icon('stop')}<span>Stop</span></button>
          </div>
        </div>
        <div class="loss-well">
          <canvas id="loss" width="840" height="400" aria-label="Training loss"></canvas>
        </div>
        <div class="stats">
          ${metric('last','Last loss')}${metric('min','Min loss')}${metric('drop','Reduction')}
          ${metric('modules','Modules')}${metric('dims','Rank / Alpha')}${metric('duration','Step time')}
        </div>
        <div class="train-exports">
          <button type="button" id="export" disabled>${icon('download')}<span>Export LoRA (.safetensors)</span></button>
          <button type="button" id="reload" disabled class="amber-outline">${icon('reset')}<span>Attach to Studio</span></button>
        </div>
      </div>

      <form id="training" class="train-form">
        <h2>Training Setup</h2>
        <label><span>Training source</span>
          <select id="source">
            <option value="last">Last generated clip (up to 256×256)</option>
            <option value="file">Local .mp4, images, or .k6cache</option>
          </select>
        </label>
        <label id="datasetRow" class="file-label" hidden>
          <span>Clip or image dataset</span>
          <input type="file" id="dataset" multiple accept=".mp4,.png,.jpg,.jpeg,.webp,.txt,.k6cache">
        </label>
        <div id="datasetThumbs" class="dataset-thumbs" hidden></div>
        <label><span>Caption</span>
          <textarea id="caption" rows="3" placeholder="Describe the clip for Qwen2.5-VL + CLIP conditioning"></textarea>
        </label>
        <div class="grid-2">
          <label><span>Mode</span>
            <select id="trainMode">
              <option value="av">Multimodal AV</option>
              <option value="video">Video-Only</option>
            </select>
          </label>
          ${number('trainSteps','Steps',20,1,500)}
        </div>
        <div class="grid-3">
          ${number('rank','Rank',8,1,64)}
          ${number('alpha','Alpha',8,0.1,128,'any')}
          ${number('trainSeed','Seed',42,0,4294967295)}
        </div>
        ${number('lr','Learning rate',0.00005,0.000001,1,'any')}
        <button type="submit" id="train" class="amber">Start Training</button>
        <div class="row-2">
          <button type="button" id="weights" disabled>${icon('download')}<span>Download</span></button>
          <label class="inline-picker btn-like">Load .safetensors<input id="adapterFile" type="file" accept=".safetensors"></label>
        </div>
      </form>
    </div>
  </main>

  <aside id="settingsDrawer" class="settings-drawer" aria-label="Studio settings" hidden>
    <div class="drawer-head">
      <h2>Settings</h2>
      <button type="button" id="settingsClose" class="icon-btn" aria-label="Close settings">${icon('close')}</button>
    </div>

    <div class="drawer-scroll">
      <section class="panel">
        <div class="panel-head">
          <h3>Weights &amp; Adapters</h3>
          <select aria-label="Precision" id="precision">
            <option value="int8">INT8</option>
            <option value="q4_0" selected>Q4_0</option>
          </select>
        </div>

        <div id="localWeightsRow" class="local-row" hidden>
          <select id="localWeights" aria-label="Local checkpoint">
            <option value="combined">PiFlow Distill</option>
            <option value="base">Base Pretrain</option>
          </select>
          <button type="button" id="connect" class="solid">Connect</button>
        </div>
        <div id="localLoras" class="chip-row" hidden></div>

        <div class="attach-row">
          <span id="taehvStatus" class="mono-dim">Live RGB only</span>
          <div class="attach-actions">
            <label class="inline-picker">+ TAEHV<input id="taehvFile" type="file" accept=".safetensors"></label>
            <label class="inline-picker">+ LoRA<input id="liteLoraFile" type="file" accept=".safetensors"></label>
            <button type="button" id="removeLora" class="link-btn" hidden>Detach</button>
          </div>
        </div>

        <details id="foldersDrawer" class="drawer">
          <summary><span>Folders, Drop &amp; OPFS</span><span id="shards" class="mono-dim">0 shards</span></summary>
          <div class="drawer-body">
            <label class="file-label"><span>Diffusers folder</span><input type="file" id="liteFolder" webkitdirectory multiple></label>
            <label class="file-label"><span>Optional distill folder</span><input type="file" id="distillFolder" webkitdirectory multiple></label>
            <div class="row-2">
              <button type="button" id="cacheLite">${icon('upload')}<span>Copy to OPFS</span></button>
              <button type="button" id="readLite">Use OPFS</button>
            </div>
            <label id="dropzone">
              ${icon('upload')}<span>Drop files or <u>browse</u><small>.safetensors · .k6prompt · .k6cache · .mp4</small></span>
              <input id="files" type="file" multiple accept=".safetensors,.k6prompt,.k6cache,.mp4">
            </label>
            <progress id="importProgress" value="0"></progress>
            <ul id="list"></ul>
          </div>
        </details>
      </section>

      <section class="panel" id="genInspector">
        <div class="panel-head">
          <h3>Generation</h3>
          <label class="inline-picker" title="Load .k6prompt embeddings">+ .k6prompt<input id="promptFile" type="file" accept=".k6prompt"></label>
        </div>

        <div class="grid-2">
          <label><span>Mode</span>
            <select id="mode">
              <option value="t2av">T2AV</option>
              <option value="ti2av">TI2AV</option>
              <option value="t2v">T2V</option>
              <option value="t2i">T2I</option>
            </select>
          </label>
          <label><span>Sampler</span>
            <select id="sampler">
              <option value="piflow">PiFlow 10-step</option>
              <option value="base">Base CFG</option>
            </select>
          </label>
        </div>

        <div class="grid-2">
          ${number('seed','Seed',42,0,4294967295)}
          <label><span>Decode</span>
            <select id="quality">
              <option value="hq">HQ 3D VAE</option>
              <option value="live">TAEHV Live</option>
            </select>
          </label>
        </div>

        <label id="reference" class="file-label" hidden>
          <span>First frame (TI2AV)</span>
          <input id="first" type="file" accept="image/*">
          <img hidden id="thumb" alt="First frame preview">
        </label>

        <div class="grid-3">
          ${number('width','Width',480,128,768,16)}
          ${number('height','Height',288,128,768,16)}
          ${number('frames','Frames',33,1,121,4)}
        </div>
        <div class="grid-2">
          ${number('steps','Steps',10,1,100)}
          ${number('cfg','CFG scale',3,0,20,.1)}
        </div>
        <label><span>Negative prompt</span><input id="negative" placeholder="Blur, flicker, distortion"></label>
      </section>

      <section class="panel telemetry">
        <div class="panel-head">
          <h3>Hardware</h3>
          <button type="button" id="reset" class="ghost" title="Release GPU runtime and reset">${icon('reset')}<span>Unload</span></button>
        </div>
        <div class="kv"><span>GPU</span><strong id="gpu">WebGPU · Standby</strong></div>
        <div class="kv"><span>Caps</span><small id="features">Initializes on run</small></div>
        <div class="kv"><span>Stage</span><strong id="stage">Idle</strong></div>
        <div class="kv"><span>Status</span><small id="step">Idle</small></div>
        <div class="kv"><span>Submit</span><small id="timing">WALL —</small></div>
        <div class="kv"><span>OPFS</span><small id="quota">Checking storage…</small></div>
      </section>

      <section class="panel log-panel">
        <div class="panel-head">
          <h3>Stage Log</h3>
          <span id="latest" class="mono-dim log-latest"></span>
        </div>
        <div id="log" role="log"></div>
      </section>
    </div>
  </aside>
</div>`;
