// @ts-check
import { getRuntime, releaseRuntime } from './webgpu/ops.js';
import { OpfsShardStore } from './io/opfs_store.js';
import { parseSafetensorsHeader } from './io/safetensors.js';
import { playPcm44k } from './io/audio_io.js';
import { K6LiteConfig, K6PiFlowConfig } from './dit/config.js';
import { LoraAdapter } from './dit/lora.js';
import { cachedLiteFiles, cacheLiteFolder, liteFiles, importShards, asBlob } from './studio/shards.js';
import { idle, plot, wave } from './studio/plots.js';
import { markup } from './studio/view.js';

let mounted;
const size=n=>n>=2**30?(n/2**30).toFixed(2)+' GiB':(n/2**20).toFixed(1)+' MiB';
const nextFrame=()=>new Promise(r=>typeof requestAnimationFrame==='function'?requestAnimationFrame(()=>r()):setTimeout(r,0));

export class K6StudioApp {
  events=new AbortController();
  store=new OpfsShardStore('k6-studio');
  urls=new Set();
  maxSubmitWallMs=0;
  slowestStage='';
  qualityPreset='fast';

  constructor(container) {
    mounted?.destroy();
    mounted=this;
    this.root=document.createElement('div');
    this.root.innerHTML=markup;
    container.replaceChildren(this.root);
    this.$=id=>this.root.querySelector('#'+id);
    this.video=this.root.querySelector('video');
    this.audio=this.root.querySelector('audio');
    this.bind();
    this.settings();
    plot(this.$('loss'),[],Number(this.$('trainSteps').value));
    this.clearOutput();
    idle(this.$('preview'));
    this.log('Studio ready · Mount Kandinsky 6.0 Lite (3.18B) weights');
    if (!globalThis.navigator?.gpu) {
      this.showError('WebGPU is not available in this browser — open in Chrome/Edge 136+ with hardware GPU enabled');
    }
    this.discoverPromise=this.discover().catch(e=>{
      this.log(e.message,true);
      this.showError(e.message);
    });
    this.refresh().catch(e=>this.log(e.message,true));
  }

  log(message,error=false) {
    const row=document.createElement('div'), time=document.createElement('time');
    time.textContent=new Date().toTimeString().slice(0,8);
    row.append(time,String(message));
    if (error) row.className='error';
    const log=this.$('log');
    log.append(row);
    this.$('latest').textContent=String(message);
    if (log.children.length>120) log.firstChild.remove();
    log.scrollTop=log.scrollHeight;
  }

  showError(message) {
    this.$('errorText').textContent=String(message);
    this.$('errorBanner').hidden=false;
    this.$('settingsBtn').dataset.hasError='true';
    this.$('readyLed').dataset.state='error';
    this.$('step').textContent='Error';
  }

  clearError() {
    this.$('errorBanner').hidden=true;
    delete this.$('settingsBtn').dataset.hasError;
    this.updateMountState();
  }

  toggleSettings(open) {
    const drawer=this.$('settingsDrawer');
    const next=open??drawer.hidden;
    drawer.hidden=!next;
    this.$('settingsBtn').setAttribute('aria-expanded',String(next));
  }

  updateMountState() {
    const ready=this.hasWeights();
    this.$('mountBay').hidden=ready||!!this.webm||this.running;
    if (!this.$('errorBanner').hidden) this.$('readyLed').dataset.state='error';
    else this.$('readyLed').dataset.state=this.running?'busy':ready?'ready':'idle';
  }

  hasWeights() {
    return !!(this.liteSource?.length||this.$('liteFolder').files?.length);
  }

  async refresh() {
    const [names,{usage,quota}]=await Promise.all([this.store.list(),this.store.getQuotaEstimate()]);
    this.$('quota').textContent=size(usage)+' / '+size(quota);
    this.$('shards').textContent=names.length+' shards';
    this.$('list').replaceChildren(...names.map(name=>{
      const li=document.createElement('li');
      li.textContent=name;
      return li;
    }));
    return names;
  }

  checkAlive() {
    if (this.events.signal.aborted) throw Error('Studio destroyed');
  }

  async init() {
    this.checkAlive();
    if (this.runtime?.gpu.lost) this.pending=this.runtime=null;
    const runtime=await (this.pending??=getRuntime()).catch(error=>{
      this.pending=null;
      throw error;
    });
    this.checkAlive();
    this.runtime=runtime;
    this.runtime.maxSubmitWallMs??=0;
    const {info,limits,hasF16,hasSubgroups}=this.runtime.gpu;
    this.$('gpu').textContent=(info.vendor||'WebGPU')+(info.architecture?' · '+info.architecture:'');
    this.$('features').textContent='maxBuf '+size(limits.maxBufferSize)+
      (hasF16?' · f16':'')+(hasSubgroups?' · sg':'');
  }

  async importSafetensors(input,{precision='int8'}={}) {
    await this.init();
    const file=asBlob(input);
    this.$('importProgress').value=0;
    this.$('stage').textContent='Quantize '+precision.toUpperCase();
    try {
      const names=await importShards(this.runtime,this.store,file,precision,f=>this.$('importProgress').value=f);
      this.maxSubmitWallMs=Math.max(this.maxSubmitWallMs,this.runtime?.maxSubmitWallMs??0);
      this.$('timing').textContent='WALL '+this.maxSubmitWallMs.toFixed(1)+'ms';
      await this.refresh();
      this.log(names.length+' OPFS shards saved ('+precision.toUpperCase()+')');
      return names;
    } finally {
      this.$('stage').textContent='Idle';
    }
  }

  async #run(fn) {
    this.checkAlive();
    if (this.running) throw Error('Studio operation already in progress');
    this.running=true;
    this.updateMountState();
    const exec=()=>fn();
    try {
      // Holding a Web Lock exempts the active generation tab from Chromium background tab freezing.
      if (globalThis.navigator?.locks?.request) {
        return await navigator.locks.request('k6-studio-active', exec);
      }
      return await exec();
    } finally {
      this.running=false;
      this.updateMountState();
    }
  }

  setBusy(busy) {
    this.busy=busy;
    if (busy) {
      const keep=new Set(['cancel','cancelTrain','settingsBtn','settingsClose','errorLogs','errorDismiss']);
      this.locked=[...this.root.querySelectorAll('header button, .settings-drawer :is(button,input,textarea,select), #generation :is(button,input,textarea,select), #training :is(button,input,textarea,select)')]
        .filter(el=>!keep.has(el.id)&&!el.disabled);
      for (const el of this.locked) el.disabled=true;
    } else {
      for (const el of this.locked??[]) el.disabled=false;
      this.locked=null;
      this.settings();
    }
  }

  generate(options={}) {
    return this.#run(async()=>{
      const own=!this.busy;
      if (own) this.setBusy(true);
      let signal, ticker;
      try {
        this.clearError();
        this.controller=new AbortController();
        signal=options.signal?AbortSignal.any([options.signal,this.controller.signal]):this.controller.signal;
        const startedAt=Date.now();
        this.$('generate').textContent='Generating…';
        this.$('cancel').hidden=false;
        this.$('cancel').disabled=false;
        this.$('overlay').hidden=false;
        this.$('phase').textContent='Initializing WebGPU…';
        this.$('step').textContent='Starting…';
        this.$('stage').textContent='Initializing';
        this.$('eta').textContent='00:00';
        this.$('timeline').value=0;
        this.$('timeline').classList.add('indeterminate');
        this.$('genProgress').classList.add('indeterminate');
        ticker=setInterval(()=>{
          if (!this.$('eta').textContent.startsWith('ETA ')) {
            const sec=Math.floor((Date.now()-startedAt)/1000);
            this.$('eta').textContent=String(Math.floor(sec/60)).padStart(2,'0')+':'+String(sec%60).padStart(2,'0');
          }
        },1000);
        await nextFrame();
        signal.throwIfAborted();
        return await this.#generate({...options,signal});
      } finally {
        clearInterval(ticker);
        this.controller=null;
        this.$('generate').textContent='Generate';
        this.$('cancel').hidden=true;
        this.$('cancel').disabled=true;
        this.$('overlay').hidden=true;
        this.$('timeline').classList.remove('indeterminate');
        this.$('genProgress').classList.remove('indeterminate');
        this.$('genProgress').value=0;
        this.$('stage').textContent='Idle';
        if (signal?.aborted) this.$('step').textContent='Cancelled';
        if (own) this.setBusy(false);
      }
    });
  }

  trainLoRA(options={}) {
    return this.#run(async()=>{
      const own=!this.busy;
      if (own) this.setBusy(true);
      let signal;
      try {
        this.clearError();
        this.controller=new AbortController();
        signal=options.signal?AbortSignal.any([options.signal,this.controller.signal]):this.controller.signal;
        this.$('cancelTrain').disabled=false;
        signal.throwIfAborted();
        return await this.#trainLoRA({...options,signal});
      } finally {
        this.controller=null;
        this.$('cancelTrain').disabled=true;
        this.$('stage').textContent='Idle';
        if (own) this.setBusy(false);
      }
    });
  }

  startPreviewLoop() {
    this.stopPreviewLoop();
    if (!this.previewClip?.length || this.previewClip.length<=1) return;
    this.previewTimer=setInterval(()=>{
      if (document.hidden || this.$('display').value!=='taehv' || this.webm || !this.previewClip?.length) return;
      this.previewFrame=(this.previewFrame+1)%this.previewClip.length;
      this.draw(this.$('preview'),this.previewClip[this.previewFrame]);
    },Math.round(1000/12));
  }

  stopPreviewLoop() {
    if (this.previewTimer) {
      clearInterval(this.previewTimer);
      this.previewTimer=null;
    }
  }

  preview({step,steps,strip,stripImages,image,clipFrames,etaMs}) {
    this.strip=strip;
    this.stripImages=stripImages??null;
    this.liveImage=image;
    this.previewClip=clipFrames??null;
    this.previewFrame=0;
    this.$('resultsTray').hidden=false;
    this.$('timeline').value=this.$('genProgress').value=this.controller ? .3+.6*step/steps : step/steps;
    if (!clipFrames?.length) {
      this.$('step').textContent=this.$('phase').textContent='Step '+step+' / '+steps;
      this.$('eta').textContent='ETA '+Math.ceil(etaMs/1000)+'s';
    } else if (this.$('eta').textContent.startsWith('ETA ')) {
      this.$('eta').textContent='';
    }
    for (const [i,btn] of [...this.$('filmstrip').children].entries()) {
      const canvas=btn.querySelector('canvas'), tag=btn.querySelector('span');
      if (strip[i]) {
        this.draw(canvas,stripImages?.[i]??strip[i]);
        tag.textContent=String(strip[i].frame+1).padStart(2,'0');
      }
    }
    this.display();
  }

  draw(canvas,frame) {
    canvas.width=frame.width;
    canvas.height=frame.height;
    canvas.getContext('2d').putImageData(frame.rgba?new ImageData(frame.rgba,frame.width,frame.height):frame,0,0);
  }

  async #generate(options={}) {
    if (!this.hasWeights()&&this.discoverPromise) await this.discoverPromise;
    if (!this.hasWeights()) throw Error('Mount Kandinsky 6.0 Lite (3.18B) weights first');
    const sampler=options.sampler??this.$('sampler').value;
    const files=this.liteInputs(sampler);
    const display=this.$('display').value;
    const {generate}=await import('./studio/real.js');
    this.clearOutput();
    this.$('mountBay').hidden=true;
    this.$('display').value=display==='final'?(this.taehv?'taehv':'live'):display;
    if (this.$('display').value==='taehv'&&!this.taehv) this.display();
    await this.init();
    const report=this.report={};
    this.$('genProgress').value=0;
    const $=this.$;
    const progress=s=>{
      this.checkAlive();
      if (s.startsWith('{')||s.includes(' {')) return;
      if (!s.includes(' · Block ')) this.log(s);
      if (s.startsWith('First run')||s.startsWith('OPFS unavailable')) {
        $('cacheStatus').textContent=s;
        return;
      }
      if (s.startsWith('TAEHV →')) {
        $('display').value='live';
        $('taehvStatus').textContent='Preview unavailable · Live RGB';
        this.display();
        return;
      }
      let stage='Text', label=s, value=0;
      const layer=/^(Qwen|CLIP) (\d+)$/.exec(s);
      const fraction=/(\d+) \/ (\d+)/.exec(s);
      const ratio=fraction?+fraction[1]/+fraction[2]:0;
      if(layer) {
        const qwen=layer[1]==='Qwen';
        label+=qwen?' / 28':' / 12';
        value=qwen ? .15*+layer[2]/28:.15+.05*+layer[2]/12;
      } else if(s.startsWith('Prompt cache')) value=.2;
      else if(s.startsWith('Loading weights')) {
        stage='DiT'; value=.2+.1*ratio;
      } else if(s.startsWith('DiT loaded')||s.startsWith('Step ')) {
        stage='DiT';
        if(s.startsWith('DiT loaded')) label='Starting sampler…';
        else {
          const block=/Block (\d+) \/ (\d+)/.exec(s);
          const done=block?(+fraction[1]-1+(+block[1]-1)/+block[2])/+fraction[2]:ratio;
          value=.3+.6*done;
        }
        $('cacheStatus').textContent='';
      } else if(s==='TAEHV clip preview…') {
        stage='Preview'; label=s; value=.9;
      } else if(s==='vae'||s.startsWith('vae ')||s.startsWith('Tile ')||s==='Video encoder') {
        stage='VAE 3D';
        if(s==='vae') label='Loading weights';
        else if(s.startsWith('vae load ')) label='Loading '+s.slice('vae load '.length);
        else if(s==='vae decode') label='Decoding video…';
        if(s!=='Video encoder') value=.9+.06*(s.startsWith('Tile ')?ratio:0);
      } else if(s==='audio_vae'||s.startsWith('audio_vae ')||s==='vocoder'||s.startsWith('vocoder ')) {
        stage='Audio';
        const isVoc=s==='vocoder'||s.startsWith('vocoder ');
        const base=isVoc?'Vocoder':'Audio VAE';
        if(s.includes(' load ')) label=base+' · loading '+s.split(' load ')[1];
        else if(s.endsWith(' decode')) label=base+' · decoding…';
        else label=base;
        value=isVoc ? .98:.96;
      } else if(s.startsWith('Encoding WebM')) {
        stage='Export'; value=.99;
      }
      if(stage!=='DiT'&&$('eta').textContent.startsWith('ETA ')) $('eta').textContent='';
      $('stage').textContent=stage;
      $('step').textContent=label;
      $('phase').textContent=/^(Step |Encoding WebM)/.test(label)?label:stage+' · '+label;
      if(value) for(const bar of [$('timeline'),$('genProgress')]) {
        bar.classList.remove('indeterminate');
        bar.value=Math.max(bar.value,value);
      }
    };
    try {
      const result=await generate(files,options.prompt??this.$('prompt').value,{
        precision:this.$('precision').value,
        adapter:this.liteAdapter,
        taehv:this.taehv,
        display:()=>this.$('display').value,
        ...options,
        progress,
        report,
        onPreview:async info=>{this.preview(info);await options.onPreview?.(info);},
      });
      options.signal.throwIfAborted();
      this.lastLatents=result.latents;
      if (!this.$('caption').value.trim()) this.$('caption').value=typeof (options.prompt??this.$('prompt').value)==='string'?(options.prompt??this.$('prompt').value):'';
      this.maxSubmitWallMs=Math.max(report.text.maxSubmitWallMs,report.ditMaxSubmitWallMs,
        report.vae.maxSubmitWallMs,report.audio_vae?.maxSubmitWallMs??0,report.vocoder?.maxSubmitWallMs??0,
        report.encoder?.maxSubmitWallMs??0,report.taehv?.maxSubmitWallMs??0);
      this.$('timing').textContent='WALL '+this.maxSubmitWallMs.toFixed(1)+'ms';
      const {width,height,frames}=report.settings;
      await this.present(result.webm,result.wav,result.pcm,!!result.wav,report.settings.mode,width,height,frames,options.signal);
      this.$('genProgress').value=1;
      return result;
    } finally {
      this.$('stage').textContent='Idle';
      this.pending=this.runtime=null;
      await this.refresh();
    }
  }

  async #trainLoRA(options={}) {
    if (!this.hasWeights()&&this.discoverPromise) await this.discoverPromise;
    if (!this.hasWeights()) throw Error('Mount Kandinsky 6.0 Lite (3.18B) weights first');
    const files=this.liteInputs(this.liteModes?.base?'base':this.$('sampler').value);
    await this.init();
    const steps=options.steps??Number(this.$('trainSteps').value);
    const rank=options.rank??Number(this.$('rank').value);
    const alpha=options.alpha??Number(this.$('alpha').value);
    const lr=options.lr??Number(this.$('lr').value);
    const seed=options.seed??Number(this.$('trainSeed').value);
    const mode=options.mode??this.$('trainMode').value;
    const caption=options.caption??this.$('caption').value;
    const {trainLiteStudio}=await import('./studio/real_train.js');
    const history=[];
    let stepStart=performance.now();
    this.$('stage').textContent='LoRA · 3.18B';
    this.$('iteration').textContent='Preparing…';
    this.$('dims').textContent=rank+' / '+alpha;
    const dsCount=options.dataset?.length;
    const dsHasVideo=Boolean(options.dataset?.some(d=>d.still===false));
    this.$('active').textContent='Training '+(dsCount?dsCount+(dsHasVideo?' clips · ':' images · ')+(dsHasVideo&&mode==='av'?'AV':'Video-Only'):mode==='av'?'Multimodal AV':'Video-Only')+' LoRA…';
    const progress=s=>{
      this.checkAlive();
      this.$('stage').textContent=s.slice(0,26);
      if (!history.length) this.$('iteration').textContent=s;
      this.log(s);
    };
    try {
      const result=await trainLiteStudio(files,{
        mode,caption,rank,alpha,lr,steps,seed,
        precision:this.$('precision').value,
        mp4Blob:options.mp4Blob,
        imageBlob:options.imageBlob,
        cacheBlob:options.cacheBlob,
        lastLatents:options.lastLatents??this.lastLatents,
        dataset:options.dataset,
        width:options.width,
        height:options.height,
        overfit:options.overfit,
        sigma:options.sigma,
        signal:options.signal,
        progress,
        onStep:async ({step,loss,stepMs})=>{
          const ms=stepMs??(performance.now()-stepStart);
          history.push(loss);
          plot(this.$('loss'),history,steps);
          this.$('iteration').textContent='Step '+step+' / '+steps;
          this.$('last').textContent=loss.toFixed(4);
          this.$('min').textContent=Math.min(...history).toFixed(4);
          this.$('drop').textContent=((1-loss/history[0])*100).toFixed(1)+'%';
          this.$('duration').textContent=ms>=1000?(ms/1000).toFixed(1)+' s':Math.round(ms)+' ms';
          stepStart=performance.now();
          await options.onStep?.({step,loss,stepMs:ms});
          this.checkAlive();
        },
      });
      this.maxSubmitWallMs=Math.max(this.maxSubmitWallMs,result.maxSubmitWallMs??0);
      this.$('timing').textContent='WALL '+this.maxSubmitWallMs.toFixed(1)+'ms';
      this.activateTrained(result.adapter,result.av);
      return result;
    } finally {
      this.pending=this.runtime=null;
      await this.refresh();
    }
  }

  activateTrained(adapter,av=true) {
    this.trainedAdapter=adapter;
    this.trainedAV=av;
    this.$('active').textContent=adapter?(av?'AV':'Video')+' LoRA ready · r'+adapter.rank:'No active adapter';
    this.$('modules').textContent=adapter?.modules.size??'—';
    this.$('dims').textContent=adapter?adapter.rank+' / '+adapter.alpha:'—';
    for (const id of ['weights','export','reload']) this.$(id).disabled=!adapter;
    if (adapter) {
      this.setLiteAdapter(adapter,'Trained LoRA r'+adapter.rank);
      this.log('Real 3.18B LoRA trained & attached ('+adapter.modules.size+' modules)');
    }
  }

  async exportLoRA() {
    if (!this.trainedAdapter) throw Error('Train or load a LoRA adapter first');
    return this.trainedAdapter.exportSafetensors({ss_k6_mode:this.trainedAV?'av':'video'});
  }

  async loadLoRA(input) {
    const file=asBlob(input);
    const {tensors}=await parseSafetensorsHeader(file);
    const av=Object.keys(tensors).some(k=>k.includes('_audio_dec_block_')||k.includes('_video_dec_block_'));
    const pi=this.$('sampler').value==='piflow'&&av;
    const config=pi?new K6PiFlowConfig():new K6LiteConfig({isMultimodal:av});
    const adapter=await LoraAdapter.fromSafetensors(config,file,{partial:true});
    this.trainedAdapter=adapter;
    this.trainedAV=av;
    this.$('active').textContent=(file.name||'Loaded LoRA')+' · r'+adapter.rank;
    this.$('modules').textContent=String(adapter.modules.size);
    this.$('dims').textContent=adapter.rank+' / '+adapter.alpha;
    for (const id of ['weights','export','reload']) this.$(id).disabled=false;
    this.setLiteAdapter(file,file.name||'LoRA r'+adapter.rank);
    return adapter;
  }

  async present(webm,wav,pcm,av,mode,width,height,frames,signal) {
    signal?.throwIfAborted();
    this.checkAlive();
    await new Promise((resolve,reject)=>{
      const src=this.url(webm);
      const timer=setTimeout(()=>done(Error('WebM decode timeout')),10000);
      const done=error=>{
        clearTimeout(timer);
        this.events.signal.removeEventListener('abort',abort);
        signal?.removeEventListener('abort',onAbort);
        this.video.onloadeddata=this.video.onerror=this.video.onabort=null;
        if (error) {
          this.video.pause();
          this.video.removeAttribute('src');
          this.video.load();
          if (this.urls.delete(src)) URL.revokeObjectURL(src);
          reject(error);
        } else resolve();
      };
      const abort=()=>done(Error('Studio destroyed'));
      this.events.signal.addEventListener('abort',abort);
      const onAbort=()=>done(signal.reason??new DOMException('Aborted','AbortError'));
      signal?.addEventListener('abort',onAbort,{once:true});
      this.video.onloadeddata=()=>done(null);
      this.video.onerror=()=>done(Error(this.video.error.message));
      this.video.onabort=()=>done(Error('Video loading aborted'));
      this.video.src=src;
    });
    this.checkAlive();
    signal?.throwIfAborted();
    this.stopPreviewLoop();
    this.previewClip=this.stripImages=null;
    Object.assign(this,{pcm,wav,webm});
    this.$('resultsTray').hidden=false;
    if (wav) {
      this.audio.src=this.url(wav);
      this.audio.hidden=false;
      wave(this.$('wave'),pcm);
    }
    this.$('step').textContent=mode.toUpperCase()+' · '+width+'×'+height+' · '+frames+'f';
    this.$('display').value='final';
    this.display();
    this.$('webm').disabled=false;
    this.$('play').disabled=this.$('wav').disabled=!av;
    this.log(mode.toUpperCase()+' · '+width+' × '+height+' · '+frames+(frames===1?' frame':' frames')+' · '+(av?'VP8 + Opus':'VP8'));
  }

  async exportWebM() {
    if (!this.webm) throw Error('Generate a clip first');
    return this.webm;
  }

  async exportWav() {
    if (!this.wav) throw Error('No audio track available');
    return this.wav;
  }

  url(blob) {
    this.checkAlive();
    const url=URL.createObjectURL(blob);
    this.urls.add(url);
    return url;
  }

  display() {
    const selector=this.$('display');
    if (selector.value==='taehv'&&!this.taehv) {
      selector.value='live';
      this.log('TAEHV not attached · using Live RGB');
    }
    const live=selector.value!=='final'||!this.webm;
    if (live&&this.strip) {
      const frame=selector.value==='taehv'&&this.previewClip?.length
        ?this.previewClip[this.previewFrame%this.previewClip.length]
        :selector.value==='taehv'&&this.liveImage||this.strip[Math.floor(this.strip.length/2)];
      this.draw(this.$('preview'),frame);
    }
    if (live&&selector.value==='taehv'&&this.previewClip?.length) this.startPreviewLoop();
    else this.stopPreviewLoop();
    this.video.hidden=live;
    this.$('preview').hidden=!live;
    if (live) this.video.pause();
  }

  clearOutput() {
    this.stopPreviewLoop();
    this.strip=this.stripImages=this.liveImage=this.previewClip=null;
    for (const [i,btn] of [...this.$('filmstrip').children].entries()) {
      const canvas=btn.querySelector('canvas');
      canvas.width=96; canvas.height=54;
      btn.querySelector('span').textContent='0'+(i+1);
    }
    this.stop();
    for (const media of [this.video,this.audio]) {
      media.pause();
      media.removeAttribute('src');
      media.load();
    }
    for (const url of this.urls) URL.revokeObjectURL(url);
    this.urls.clear();
    this.webm=this.wav=this.pcm=null;
    this.$('resultsTray').hidden=true;
    this.$('display').value=this.taehv?'taehv':'live';
    this.$('cacheStatus').textContent='';
    this.display();
    this.audio.hidden=true;
    this.$('play').disabled=this.$('wav').disabled=this.$('webm').disabled=true;
    this.$('genProgress').value=0;
    wave(this.$('wave'),[]);
    this.updateMountState();
  }

  stop() {
    this.source?.stop();
    this.source=null;
    const span=this.$('play').querySelector('span');
    if (span) span.textContent='Play';
  }

  destroy() {
    if (this.events.signal.aborted) return;
    this.events.abort();
    this.controller?.abort();
    if (this.thumb) URL.revokeObjectURL(this.thumb);
    for (const u of this.datasetThumbUrls??[]) URL.revokeObjectURL(u);
    this.datasetThumbUrls=[];
    this.clearOutput();
    this.context?.close();
    if (this.pending) releaseRuntime(this.pending);
    this.liteAdapter=this.trainedAdapter=this.lastLatents=this.runtime=this.pending=null;
    this.promptFile=this.dataset=this.datasetFiles=this.context=null;
    this.root.remove();
    if (mounted===this) mounted=null;
  }

  async discover() {
    const signal=this.events.signal;
    if (!(await fetch('/',{method:'HEAD',signal})).headers.has('X-Local-Weights')) return;
    const {fetchLocalWeights}=await import('./io/real_loader.js');
    const local=await fetchLocalWeights(signal);
    if (!local?.checkpoints.length) return;
    this.local=local;
    this.$('localWeightsRow').hidden=false;
    this.$('mountConnect').hidden=false;
    const hasBase=local.base.length>0, hasPi=local.distill.length>0;
    const select=this.$('localWeights');
    select.options[0].disabled=!hasPi;
    select.options[1].disabled=!hasBase;
    select.value=hasPi?'combined':'base';
    if (local.taehv.length&&!this.taehv) this.setTaehv(local.taehv[0]);
    const loraRow=this.$('localLoras');
    loraRow.replaceChildren();
    loraRow.hidden=!local.lora.length;
    for (const file of local.lora) {
      const button=document.createElement('button');
      button.type='button';
      button.className='ghost';
      button.textContent='+ '+file.name;
      button.onclick=()=>{ if (!this.busy) this.setLiteAdapter(file); };
      loraRow.append(button);
    }
    if (!this.busy&&!this.liteSource) this.connectLocal();
  }

  connectLocal() {
    const $=this.$, base=$('localWeights').value==='base';
    const local=this.local;
    if (!local) throw Error('No local weights server detected');
    this.liteSource=local.base.length?local.base:local.distill;
    this.distill=local.base.length?local.distill:[];
    this.liteModes={base:!!local.base.length,pi:!!local.distill.length};
    $('sampler').value=base?'base':'piflow';
    if (base&&$('steps').value==='10') $('steps').value=20;
    if (base&&['1','3'].includes($('cfg').value)) $('cfg').value=5;
    this.preset('fast');
    $('model').textContent=base?'K6Lite Base':'K6Lite PiFlow';
    $('step').textContent='Ready';
    this.clearError();
    this.log($('model').textContent+' mounted');
    this.settings();
  }

  setTaehv(file) {
    this.taehv=file;
    this.$('taehvStatus').textContent=file?'TAEHV · '+file.name:'Live RGB only';
    if(this.$('display').value!=='final') {
      this.$('display').value=file?'taehv':'live';
      this.display();
    }
  }

  setLiteAdapter(file,label) {
    this.liteAdapter=file;
    this.$('badge').hidden=this.$('removeLora').hidden=!file;
    this.$('badge').textContent=file?'LoRA · '+(label??file.name??'attached'):'';
  }

  liteInputs(sampler) {
    const base=this.liteSource??this.$('liteFolder').files;
    return liteFiles(base,sampler==='base'?[]:this.distill??this.$('distillFolder').files);
  }

  preset(name) {
    const base=this.liteModes?.base&&this.$('sampler').value==='base';
    if (name==='fast'||name==='hq') this.qualityPreset=name;
    const isImage=name==='t2i'||(name!=='video'&&this.$('mode').value==='t2i');
    const fast=name==='t2i'?false:(name==='fast'||(name==='video'&&this.qualityPreset==='fast'));
    const values={
      width:fast?480:640,
      height:fast?288:384,
      frames:isImage?1:fast?33:49,
      mode:isImage?'t2i':'t2av',
      sampler:base?'base':'piflow',
      precision:fast?'q4_0':'int8',
      quality:'hq',
    };
    for (const [id,value] of Object.entries(values)) this.$(id).value=value;
    this.settings();
  }

  settings() {
    const $=this.$, mode=$('mode').value;
    $('reference').hidden=mode!=='ti2av';
    $('frames').disabled=mode==='t2i';
    if (mode==='t2i') $('frames').value=1;
    $('quality').value='hq';
    $('quality').disabled=true;
    const modes=this.liteModes;
    $('sampler').disabled=!!modes&&!(modes.base&&modes.pi);
    const pi=$('sampler').value==='piflow';
    $('cfg').disabled=$('negative').disabled=$('steps').disabled=pi;
    if (pi) $('steps').value='10';
    if (this.distill?.length) $('localWeights').value=pi?'combined':'base';
    $('datasetRow').hidden=$('source').value!=='file';
    $('datasetThumbs').hidden=$('source').value!=='file'||!this.datasetFiles?.length;
    for (const id of ['weights','export','reload']) $(id).disabled=!this.trainedAdapter;

    // Keep minimal composer pills & readout synced with detailed settings
    const isImage=mode==='t2i';
    const w=Number($('width').value), h=Number($('height').value), f=Number($('frames').value);
    const isFast=w<=480&&h<=288;
    $('modeVideo').setAttribute('aria-pressed',String(!isImage));
    $('t2i').setAttribute('aria-pressed',String(isImage));
    $('fast').setAttribute('aria-pressed',String(isFast));
    $('hq').setAttribute('aria-pressed',String(!isFast));
    $('formatSummary').textContent=(isImage?'Image':mode.toUpperCase())+' · '+w+'×'+h+(isImage?'':' · '+f+'f')+' · '+$('precision').value.toUpperCase();
    this.updateMountState();
  }

  tab(train) {
    this.$('output').hidden=train;
    this.$('metrics').hidden=!train;
    this.$('generateTab').setAttribute('aria-pressed',String(!train));
    this.$('trainTab').setAttribute('aria-pressed',String(train));
    if (train) { this.video.pause(); this.audio.pause(); this.stop(); this.stopPreviewLoop(); }
  }

  bind() {
    const $=this.$, value=id=>$(id).value, num=id=>Number(value(id));
    const on=(id,type,fn)=>$(id).addEventListener(type,fn,{signal:this.events.signal});
    const action=fn=>async event=>{
      event.preventDefault();
      if (this.busy) return;
      this.setBusy(true);
      try { await fn(event); }
      catch (error) {
        if (error.name==='AbortError') {
          this.log('Cancelled · Idle');
        } else {
          this.log(error.message,true);
          this.showError(error.message);
        }
      } finally { this.setBusy(false); }
    };
    const click=(id,fn)=>on(id,'click',action(fn));
    const download=(blob,name)=>{
      const link=document.createElement('a');
      const url=this.url(blob);
      link.href=url;
      link.download=name;
      link.click();
      setTimeout(()=>{ if (this.urls.delete(url)) URL.revokeObjectURL(url); },1000);
    };
    on('settingsBtn','click',()=>this.toggleSettings());
    on('settingsClose','click',()=>this.toggleSettings(false));
    on('errorDismiss','click',()=>this.clearError());
    on('errorLogs','click',()=>{
      this.toggleSettings(true);
      $('log').scrollIntoView({block:'end'});
    });
    document.addEventListener('keydown',e=>{
      if (e.key==='Escape'&&!$('settingsDrawer').hidden) this.toggleSettings(false);
    },{signal:this.events.signal});

    click('reset',()=>new K6StudioApp(this.root.parentElement));
    const connect=()=>this.connectLocal();
    click('connect',connect);
    click('mountConnect',connect);
    on('mountFolder','click',()=>{
      $('liteFolder').click();
    });
    click('mountOpfs',async()=>{
      this.liteSource=await cachedLiteFiles();
      $('liteFolder').value='';
      $('distillFolder').value='';
      this.distill=null;
      await detect();
    });
    on('localWeights','change',action(connect));
    on('cancel','click',()=>this.controller?.abort());
    on('cancelTrain','click',()=>this.controller?.abort());
    on('first','change',()=>{
      if (this.thumb) URL.revokeObjectURL(this.thumb);
      const file=$('first').files[0];
      $('thumb').hidden=!file;
      if (file) $('thumb').src=this.thumb=URL.createObjectURL(file);
    });
    on('modeVideo','click',()=>this.preset('video'));
    for (const id of ['fast','hq','t2i']) on(id,'click',()=>this.preset(id));
    for (const [i,button] of [...$('filmstrip').children].entries()) button.onclick=()=>{
      if (value('display')!=='final'&&(this.stripImages?.[i]||this.strip?.[i])) {
        this.stopPreviewLoop();
        this.draw($('preview'),value('display')==='taehv'&&this.stripImages?.[i]||this.strip[i]);
      }
    };
    click('removeLora',()=>this.setLiteAdapter(null));

    const detectPi=async files=>{
      const config=files.find(f=>f.webkitRelativePath.endsWith('transformer/config.json'));
      const {isPiFlow}=await import('./io/real_loader.js');
      const scheduler=files.find(f=>f.webkitRelativePath.endsWith('scheduler/scheduler_config.json'));
      const source=files.find(f=>f.webkitRelativePath.endsWith('transformer/diffusion_pytorch_model.safetensors'));
      const {tensors}=await parseSafetensorsHeader(source);
      return isPiFlow(JSON.parse(await config.text()),tensors['out_layer.out_layer.weight']?.shape[0],
        scheduler?JSON.parse(await scheduler.text()):{});
    };
    const detect=async()=>{
      this.liteModes=null;
      const pi=await detectPi(this.liteInputs());
      const base=!pi||!!$('distillFolder').files.length&&!await detectPi(this.liteInputs('base'));
      this.liteModes={base,pi};
      $('sampler').value=pi?'piflow':'base';
      if (!pi) { $('steps').value=20; $('cfg').value=5; }
      $('model').textContent=pi?'K6Lite PiFlow':'K6Lite Base';
      $('step').textContent='Ready';
      this.clearError();
      this.preset('fast');
    };
    on('liteFolder','change',action(()=>{
      this.liteSource=this.distill=null;
      return detect();
    }));
    on('distillFolder','change',action(()=>{
      this.distill=null;
      return detect();
    }));
    click('cacheLite',async()=>{
      await cacheLiteFolder(this.liteInputs(value('sampler')),path=>this.log('Copying '+path));
      this.log('K6Lite folder saved in OPFS');
      await this.refresh();
    });
    click('readLite',async()=>{
      this.liteSource=await cachedLiteFiles();
      $('liteFolder').value='';
      $('distillFolder').value='';
      this.distill=null;
      await detect();
    });
    on('generateTab','click',()=>{ if (!this.busy) this.tab(false); });
    on('trainTab','click',()=>{ if (!this.busy) this.tab(true); });
    for (const id of ['mode','sampler','source','width','height','frames','precision']) on(id,'change',()=>this.settings());
    on('display','change',()=>this.display());

    const setDatasetFiles=async list=>{
      for (const u of this.datasetThumbUrls??[]) URL.revokeObjectURL(u);
      this.datasetThumbUrls=[];
      const all=Array.from(list);
      const captions=new Map();
      for (const f of all) if (/\.txt$/i.test(f.name)) {
        const stem=f.name.replace(/\.txt$/i,'').toLowerCase();
        captions.set(stem,(await f.text()).trim());
      }
      const mediaItems=all.filter(f=>/\.(mp4|png|jpe?g|webp)$/i.test(f.name)).sort((a,b)=>a.name.localeCompare(b.name));
      const cacheClip=all.find(f=>/\.k6cache$/i.test(f.name));
      if (mediaItems.length) {
        const hasVideo=mediaItems.some(f=>/\.mp4$/i.test(f.name));
        const hasImage=mediaItems.some(f=>!/\.mp4$/i.test(f.name));
        const kind=hasVideo&&hasImage?'items':hasVideo?'clips':'images';
        this.dataset=mediaItems[0];
        this.datasetFiles=mediaItems.map(f=>({
          file:f,
          still:!/\.mp4$/i.test(f.name),
          caption:captions.get(f.name.replace(/\.[^.]+$/,'').toLowerCase())??null,
        }));
        const strip=$('datasetThumbs');
        strip.replaceChildren(...this.datasetFiles.slice(0,8).map(({file,still,caption})=>{
          const fig=document.createElement('figure');
          const el=document.createElement(still?'img':'video');
          const u=URL.createObjectURL(file);
          this.datasetThumbUrls.push(u);
          el.src=u;
          if (still) el.alt=caption||file.name;
          else { el.muted=true; el.playsInline=true; el.preload='metadata'; }
          const cap=document.createElement('figcaption');
          cap.textContent=file.name.replace(/\.[^.]+$/,'');
          fig.title=caption||file.name;
          fig.append(el,cap);
          return fig;
        }));
        this.tab(true);
        $('source').value='file';
        $('source').options[1].textContent=mediaItems.length>1?'Dataset · '+mediaItems.length+' '+kind:'File · '+mediaItems[0].name;
        if (!hasVideo) $('trainMode').value='video';
        if (!$('caption').value.trim()) {
          const firstCap=this.datasetFiles.find(x=>x.caption)?.caption;
          if (firstCap) $('caption').value=firstCap;
        }
        this.settings();
        this.log(mediaItems.length>1?'Dataset selected · '+mediaItems.length+' '+kind:'Training file selected · '+mediaItems[0].name);
      } else if (cacheClip) {
        this.dataset=cacheClip;
        this.datasetFiles=null;
        $('datasetThumbs').replaceChildren();
        this.tab(true);
        $('source').value='file';
        $('source').options[1].textContent='File · '+cacheClip.name;
        this.settings();
        this.log('Training clip selected · '+cacheClip.name);
      }
    };

    const files=async list=>{
      const all=Array.from(list);
      const media=all.filter(f=>/\.(mp4|k6cache|png|jpe?g|webp|txt)$/i.test(f.name));
      if (media.some(f=>/\.(mp4|k6cache|png|jpe?g|webp)$/i.test(f.name))) await setDatasetFiles(media);
      for (const file of all) {
        const name=file.name.toLowerCase();
        if (name.endsWith('.safetensors')) {
          if (name.includes('taehv')) {
            this.setTaehv(file);
            this.log('TAEHV attached · '+file.name);
          } else {
            const {tensors}=await parseSafetensorsHeader(file);
            if (Object.keys(tensors).some(k=>k.startsWith('lora_unet_'))) {
              await this.loadLoRA(file);
              this.log('LoRA attached · '+file.name);
            } else {
              await this.importSafetensors(file,{precision:value('precision')});
            }
          }
        } else if (name.endsWith('.k6prompt')) {
          this.promptFile=file;
          this.tab(false);
          $('prompt').value=file.name;
          this.log('Prompt embeddings loaded · '+file.name);
        }
      }
    };
    for (const id of ['files','promptFile','adapterFile','dataset']) on(id,'change',action(async()=>{
      await files(Array.from($(id).files));
      if (id!=='dataset') $(id).value='';
    }));
    on('taehvFile','change',()=>{
      const file=$('taehvFile').files[0];
      if (file) { this.setTaehv(file); this.log('TAEHV attached · '+file.name); }
      $('taehvFile').value='';
    });
    on('liteLoraFile','change',action(async()=>{
      const file=$('liteLoraFile').files[0];
      if (file) await this.loadLoRA(file);
      $('liteLoraFile').value='';
    }));
    on('prompt','input',()=>{ this.promptFile=null; });
    on('prompt','keydown',e=>{
      if ((e.ctrlKey||e.metaKey)&&e.key==='Enter') {
        e.preventDefault();
        $('generation').requestSubmit();
      }
    });
    on('dropzone','dragover',e=>{ e.preventDefault(); $('dropzone').classList.add('over'); });
    on('dropzone','dragleave',()=>$('dropzone').classList.remove('over'));
    on('dropzone','drop',action(e=>{
      $('dropzone').classList.remove('over');
      return files(e.dataTransfer.files);
    }));
    on('generation','submit',action(async()=>{
      await this.generate({
        mode:value('mode'),
        sampler:value('sampler'),
        prompt:this.promptFile??value('prompt'),
        negativePrompt:value('negative'),
        quality:value('quality'),
        firstFrame:value('mode')==='ti2av'?$('first').files[0]:null,
        steps:num('steps'),
        seed:num('seed'),
        cfgScale:num('cfg'),
        frames:num('frames'),
        width:num('width'),
        height:num('height'),
      });
    }));
    on('training','submit',action(async()=>{
      const useFile=value('source')==='file';
      const multi=useFile&&this.datasetFiles?.length>1?this.datasetFiles:null;
      const file=useFile?this.dataset:null;
      if (useFile&&!file&&!multi) throw Error('Select a local .mp4, image(s), or .k6cache file first');
      const fallbackCaption=value('caption');
      const sourceOpts=multi
        ? {dataset:multi.map(item=>({blob:item.file,caption:item.caption||fallbackCaption,still:item.still}))}
        : file
          ? (/\.k6cache$/i.test(file.name)?{cacheBlob:file}:/\.(png|jpe?g|webp)$/i.test(file.name)?{imageBlob:file,caption:this.datasetFiles?.[0]?.caption||fallbackCaption}:{mp4Blob:file,caption:this.datasetFiles?.[0]?.caption||fallbackCaption})
          : {};
      await this.trainLoRA({
        mode:value('trainMode'),
        caption:fallbackCaption,
        rank:num('rank'),
        alpha:num('alpha'),
        lr:num('lr'),
        steps:num('trainSteps'),
        seed:num('trainSeed'),
        ...sourceOpts,
      });
    }));
    click('webm',async()=>download(await this.exportWebM(),'k6.webm'));
    click('wav',async()=>download(await this.exportWav(),'k6.wav'));
    for (const id of ['weights','export']) click(id,async()=>download(await this.exportLoRA(),'k6lite-lora.safetensors'));
    click('reload',async()=>{
      if (this.trainedAdapter) this.setLiteAdapter(this.trainedAdapter,'Trained LoRA r'+this.trainedAdapter.rank);
      this.tab(false);
    });
    click('play',async()=>{
      if (this.source) return this.stop();
      this.context??=new AudioContext({sampleRate:44100});
      await this.context.resume();
      this.audio.pause();
      this.video.pause();
      const source=this.source=playPcm44k(this.context,this.pcm);
      const span=$('play').querySelector('span');
      if (span) span.textContent='Stop';
      source.onended=()=>{ if (this.source===source) this.stop(); };
    });
  }
}

const root=globalThis.document?.getElementById('studio-root');
if (root) new K6StudioApp(root);
