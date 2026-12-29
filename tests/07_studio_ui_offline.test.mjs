import assert from 'node:assert/strict';
import suite from './index.js';
import { testTempDir } from './lib/env.mjs';

function layout() {
  const stage=document.querySelector('.workspace > .stage')?.getBoundingClientRect();
  const drawer=document.getElementById('settingsDrawer');
  const text=document.body.innerText;
  return {
    centered:!!(stage&&stage.width>300&&drawer?.hidden===true),
    overflow:document.documentElement.scrollWidth>innerWidth,
    hasPlaceholder:/synthetic|placeholder/i.test(text)||!!document.getElementById('checkpoint')||!!document.getElementById('demo'),
    mountVisible:!document.getElementById('mountBay')?.hidden,
    resultsHidden:document.getElementById('resultsTray')?.hidden===true,
    ui:['generateTab','trainTab','mountFolder','settingsBtn'].map(id=>document.getElementById(id)?.innerText.trim()),
  };
}

async function lifecycle() {
  const { K6StudioApp }=await import('/src/main.js');
  const { K6PiFlowConfig }=await import('/src/dit/config.js');
  const { loraName }=await import('/src/dit/lora.js');
  const { serializeSafetensors,parseSafetensorsHeader }=await import('/src/io/safetensors.js');
  const { sampleFilmstripLatents }=await import('/src/vae/latent_preview.js');
  const { muxMp4,decodeMp4Frames }=await import('/src/io/video_io.js');
  const { inputClip }=await import('/src/studio/media.js');
  const app=new K6StudioApp(document.body);
  const $=app.$;
  function check(condition,message) { if (!condition) throw Error(message); }
  function drawn(id) {
    const canvas=$(id);
    const pixels=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
    return pixels.some((v,i)=>i%4!==3 && v>0);
  }
  try {
    check(!$('mountBay').hidden&&$('settingsDrawer').hidden&&$('resultsTray').hidden,'Minimal cold state');
    await app.generate().then(()=>check(false,'Unmounted generate'),
      e=>check(e.message.includes('Mount Kandinsky 6.0 Lite'),e.message));
    await app.trainLoRA().then(()=>check(false,'Unmounted train'),
      e=>check(e.message.includes('Mount Kandinsky 6.0 Lite'),e.message));

    // Submitting generate without weights shows visible error banner
    $('generate').click();
    while (app.busy) await new Promise(r=>setTimeout(r,10));
    check(!$('errorBanner').hidden&&$('errorText').textContent.includes('Mount Kandinsky 6.0 Lite'),'Visible error banner');
    $('errorDismiss').click();
    check($('errorBanner').hidden,'Dismiss error banner');

    $('settingsBtn').click();
    check(!$('settingsDrawer').hidden&&$('settingsBtn').getAttribute('aria-expanded')==='true','Open settings drawer');
    $('settingsClose').click();
    check($('settingsDrawer').hidden,'Close settings drawer');

    for (const [id,w,h,n] of [['fast',480,288,33],['hq',640,384,49],['t2i',640,384,1]]) {
      $(id).click();
      check(+$('width').value===w&&+$('height').value===h&&+$('frames').value===n&&
        $('mode').value===(n===1?'t2i':'t2av')&&$('precision').value===(id==='fast'?'q4_0':'int8')&&
        !$('precision').disabled&&$('sampler').value==='piflow'&&
        $(id).getAttribute('aria-pressed')==='true','Preset '+id);
    }

    $('fast').click();
    for(const precision of ['int8','q4_0']) {
      $('precision').value=precision;
      $('precision').dispatchEvent(new Event('change'));
      check($('formatSummary').textContent.endsWith(precision.toUpperCase()),'Manual precision');
    }
    app.setTaehv(new File([],'taehv.safetensors'));
    app.clearOutput();
    check($('display').value==='taehv','Attached preview');
    app.setTaehv(null);
    check($('display').value==='live','Detached preview');
    $('mode').value='ti2av';
    $('mode').dispatchEvent(new Event('change'));
    check(!$('reference').hidden,'TI2AV reference picker');

    const latents=new Float32Array(13*16*24*16).fill(0.35);
    const strip=sampleFilmstripLatents(latents,[1,13,16,24,16]);
    app.preview({step:5,steps:10,strip,image:strip[2],etaMs:35000});
    check(!$('resultsTray').hidden&&$('genProgress').value===0.5&&$('eta').textContent==='ETA 35s'&&drawn('preview'),'Live preview & filmstrip');
    app.setTaehv(new File([],'taehv.safetensors'));
    app.preview({step:10,steps:10,strip,stripImages:strip,image:strip[0],clipFrames:strip,etaMs:0});
    check(!!app.previewTimer&&$('eta').textContent==='','Animated TAEHV clip preview loop');
    app.$('filmstrip').children[0].click();
    check(!app.previewTimer,'Filmstrip click pauses preview loop on selected frame');
    app.setTaehv(null);

    const matrix=serializeSafetensors({probe:{shape:[32,32],dtype:'F32',data:new Float32Array(1024).fill(.25)}});
    const [int8Name]=await app.importSafetensors(await matrix.arrayBuffer(),{precision:'int8'});
    const [q4Name]=await app.importSafetensors(await matrix.arrayBuffer(),{precision:'q4_0'});
    const shards=await app.store.list();
    const int8=await app.store.read(int8Name);
    check(int8.size===1152&&new Int8Array(await int8.arrayBuffer())[0]===127,'INT8 packing');
    const q4Manifest=await app.store.manifest(q4Name);
    check(q4Manifest.metadata.entries.some(e=>e.format==='q4_0'),'Q4_0 shard');
    check($('list').textContent.includes(int8Name)&&$('quota').textContent.includes('/')&&
      $('importProgress').value===1&&$('gpu').textContent.length>0,'Storage & GPU UI');

    // Real 3.18B K6PiFlow LoRA hot-load & re-export contract
    const cfg=new K6PiFlowConfig(), d=cfg.modelDim;
    const key='visual_transformer_blocks.0.video_dec_block.self_attention.to_query', p=loraName(key);
    const loraBlob=serializeSafetensors({
      [p+'.lora_down.weight']:{dtype:'F32',shape:[4,d],data:new Float32Array(4*d).fill(0.1)},
      [p+'.lora_up.weight']:{dtype:'F32',shape:[d,4],data:new Float32Array(d*4).fill(0.2)},
      [p+'.alpha']:{dtype:'F32',shape:[],data:new Float32Array([4])},
    });
    const loaded=await app.loadLoRA(new File([loraBlob],'k6lite_test.safetensors'));
    check(loaded.rank===4&&!$('badge').hidden&&!$('removeLora').hidden&&!$('export').disabled,'Real LoRA attach');
    const exported=await app.exportLoRA();
    const {metadata,tensors}=await parseSafetensorsHeader(exported);
    check(metadata['modelspec.architecture']&&metadata.ss_network_dim==='4'&&
      Object.keys(tensors).every(k=>k.startsWith('lora_unet_')),'LoRA export');
    $('removeLora').click();
    while (app.busy) await new Promise(r=>setTimeout(r,10));
    check($('badge').hidden&&!app.liteAdapter,'LoRA detach');

    $('trainTab').click();
    check(!$('metrics').hidden&&$('output').hidden,'Training workspace switch');
    $('source').value='file';
    $('source').dispatchEvent(new Event('change'));
    check(!$('datasetRow').hidden,'Training dataset picker');
    const dt=new DataTransfer();
    const imgCanvas=new OffscreenCanvas(16,16);
    imgCanvas.getContext('2d').fillRect(0,0,16,16);
    const pngBlob=await imgCanvas.convertToBlob({type:'image/png'});
    dt.items.add(new File([pngBlob],'01_a.png',{type:'image/png'}));
    dt.items.add(new File(['caption one'],'01_a.txt',{type:'text/plain'}));
    dt.items.add(new File([pngBlob],'02_b.png',{type:'image/png'}));
    $('dataset').files=dt.files;
    $('dataset').dispatchEvent(new Event('change'));
    while (app.busy) await new Promise(r=>setTimeout(r,10));
    check(app.datasetFiles?.length===2&&app.datasetFiles[0].caption==='caption one'&&
      !$('datasetThumbs').hidden&&$('datasetThumbs').children.length===2&&
      $('trainMode').value==='video','Multi-image dataset selection & sidecar captions');
    check($('training').checkValidity(),'Default training form validity (lr=0.00005)');
    $('lr').value='0.00025';
    check($('training').checkValidity(),'Custom training lr validity (lr=0.00025)');
    $('generateTab').click();
    check(!$('output').hidden&&$('metrics').hidden,'Generate workspace switch');

    const canvas=new OffscreenCanvas(32,32);
    canvas.getContext('2d').fillRect(0,0,32,32);
    const mp4Blob=await muxMp4({frames:Array(11).fill(canvas),width:32,height:32,fps:60});
    const limited=await decodeMp4Frames(mp4Blob,{maxDurationUs:3*Math.round(1e6/60),allowFallback:false});
    limited.forEach(f=>f.close());
    check(limited.length===4&&(await inputClip(mp4Blob,32,32)).shape[1]===5,'MP4 timestamps');

    return {shards:shards.length,loraBytes:exported.size,maxSubmitWallMs:app.maxSubmitWallMs};
  } finally {
    app.destroy();
    check(!app.urls.size&&!app.root.isConnected,'Teardown');
  }
}

suite.browserTest('K6StudioApp Screening Room UI and offline contracts', async browser => {
  const start=performance.now(), request=browser.requests.length;
  await browser.resize(1280,800);
  await browser.navigate('/');
  assert.ok(browser.requests.slice(request).includes(browser.origin+'/'));
  const desktop=await browser.evaluateAsync('('+layout+')()');
  assert.ok(desktop.centered&&!desktop.overflow,'Desktop minimal cinema layout');
  assert.equal(desktop.hasPlaceholder,false,'No synthetic/placeholder model traces in DOM');
  assert.equal(desktop.mountVisible,true,'Mount bay visible when no local weights');
  assert.equal(desktop.resultsHidden,true,'Results tray hidden when idle');
  assert.deepEqual(desktop.ui.slice(0,2),['Studio','Train LoRA']);
  assert.match(desktop.ui[2],/Select Diffusers Folder/);
  assert.equal(desktop.ui[3],'Settings');
  for(const [w,h] of [[1280,720],[1360,820]]) {
    await browser.resize(w,h);
    const fits=await browser.evaluateAsync(`(()=>{
      const $=id=>document.getElementById(id);
      const stage=document.querySelector('.stage');
      const ids=['cancel','resultsTray','overlay'];
      ids.forEach(id=>$(id).hidden=false);
      $('mountBay').hidden=true;
      $('generate').textContent='Generating…';
      const visible=['generate','cancel','filmstrip','prompt','overlay'].every(id=>{
        const r=$(id).getBoundingClientRect();
        return r.height>0&&r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth;
      });
      const fits=visible&&stage.scrollHeight<=stage.clientHeight+1&&document.documentElement.scrollHeight<=innerHeight;
      ids.forEach(id=>$(id).hidden=true);
      $('mountBay').hidden=false;
      $('generate').textContent='Generate';
      return fits;
    })()`);
    assert.ok(fits,'Full generation controls at '+w+'×'+h);
  }
  await browser.resize(375,812);
  const mobile=await browser.evaluateAsync('('+layout+')()');
  assert.ok(mobile.centered&&!mobile.overflow,'Mobile responsive layout');
  await browser.resize(1280,800);
  assert.deepEqual(browser.leaks,[]);
  assert.deepEqual(browser.errors,[]);
  const result=await browser.evaluateAsync('('+lifecycle+')()');
  const ms=Math.round(performance.now()-start);
  console.log('ScreeningRoom',JSON.stringify({...result,ms,leaks:browser.leaks.length,errors:browser.errors.length}));
  assert.ok(result.maxSubmitWallMs>0&&result.maxSubmitWallMs<100);
  assert.ok(ms<=30000);
  assert.deepEqual(browser.leaks,[]);
  assert.deepEqual(browser.errors,[]);
});

suite.browserTest('Local weight catalog, bounds and streaming',async browser=>{
  const {startServer}=await import('../server.mjs');
  const {mkdtemp,mkdir,writeFile}=await import('node:fs/promises');
  const root=testTempDir('weights');
  await mkdir(root,{recursive:true});
  const weightsDir=await mkdtemp(root+'/weights-');
  await mkdir(weightsDir+'/transformer');
  await writeFile(weightsDir+'/transformer/a b.safetensors','0123456789');
  await writeFile(weightsDir+'/taehv.safetensors','a');
  await writeFile(weightsDir+'/lora.safetensors','b');
  for(const path of ['/api/local-weights','/weights/test'])
    assert.equal((await fetch(browser.origin+path)).status,404);
  const server=await startServer({weightsDir});
  try {
    const get=(path,options)=>fetch('http://127.0.0.1:'+server.address().port+path,options);
    const catalog=await (await get('/api/local-weights')).json();
    assert.deepEqual(catalog.checkpoints,['']);
    const localhostRes=await fetch('http://localhost:'+server.address().port+'/api/local-weights');
    assert.equal(localhostRes.status,200);
    assert.equal(catalog.taehv.length,1);
    assert.equal(catalog.lora.length,1);
    const {url,size}=catalog.files.find(f=>f.path.startsWith('transformer/'));
    assert.equal(size,10);
    const head=await get(url,{method:'HEAD'});
    assert.equal(head.status,200);
    assert.equal(head.headers.get('accept-ranges'),'bytes');
    const part=await get(url,{headers:{Range:'bytes=2-5'}});
    assert.equal(part.status,206);
    assert.equal(part.headers.get('content-range'),'bytes 2-5/10');
    assert.equal(part.headers.get('content-length'),'4');
    assert.equal(await part.text(),'2345');
    for(const Range of ['bytes=10-','bytes=6-2','bytes=-','bad'])
      assert.equal((await get(url,{headers:{Range}})).status,416);
    for(const name of ['..%2Fsecret','.git/config','%00','%2eprivate/test'])
      assert.equal((await get('/weights/'+name)).status,403);
  } finally {await new Promise(resolve=>server.close(resolve));}
});

suite.contract('vae/latent_preview','projectLatent',(project,{sampleFilmstripLatents})=>{
  const shape=[1,13,48,80,16],v=new Float32Array(13*48*80*16).fill(.25);
  for(let i=0;i<10;i++) project(v,shape);
  const start=performance.now();
  for(let i=0;i<50;i++) project(v,shape);
  const ms=(performance.now()-start)/50;
  const strip=sampleFilmstripLatents(v,shape);
  return {ms,frames:strip.map(f=>f.frame),pixel:[...strip[0].rgba.slice(0,3)],
    single:sampleFilmstripLatents(v.subarray(0,48*80*16),[1,1,48,80,16]).length};
},r=>{
  console.log('RGB ms',r.ms);
  assert.ok(r.ms<5&&r.pixel.some(x=>x>0&&x!==128));
  assert.deepEqual(r.frames,[0,3,6,9,12]);
  assert.equal(r.single,1);
});

suite.contract('dit/lora','LoraAdapter',async(Adapter,{loraName})=>{
  const {K6PiFlowConfig}=await import('/src/dit/config.js');
  const {serializeSafetensors}=await import('/src/io/safetensors.js');
  const config=new K6PiFlowConfig(),d=config.modelDim;
  const key='visual_transformer_blocks.0.video_dec_block.self_attention.to_query',p=loraName(key);
  const result=[];
  for(const dtype of ['F32','BF16','F16']) {
    const tensor=shape=>{
      const values=new Float32Array(shape.reduce((a,b)=>a*b,1)).fill(1);
      const data=dtype==='F32'?values:dtype==='F16'?Float16Array.from(values):
        Uint16Array.from(new Uint32Array(values.buffer),v=>v>>>16);
      return {dtype,shape,data};
    };
    const f=serializeSafetensors({[p+'.lora_down.weight']:tensor([2,d]),[p+'.lora_up.weight']:tensor([d,2]),[p+'.alpha']:tensor([])});
    const a=await Adapter.fromSafetensors(config,f,{partial:true});
    result.push(a.modules.get(key).B[0]*a.scale);
    let rejected=false;
    try {await Adapter.fromSafetensors(config,f);} catch {rejected=true;}
    if(!rejected) throw Error('Strict LoRA accepted a subset');
  }
  return result;
},r=>assert.deepEqual(r,[.5,.5,.5]));

suite.contract('webgpu/ops','qmatmulFwd',async mul=>{
  const m=40,k=64,n=64,rank=32;
  const x=new Float32Array(m*k).fill(.25);
  const a=new Float32Array(rank*k).fill(.125);
  const b=new Float32Array(n*rank).fill(.0625);
  const deltas=[];
  for(const dtype of ['INT8','Q4_0']) {
    const weight=new Uint32Array(k*n/(dtype==='INT8'?4:8)).fill(0x11111111);
    const scales=new Float32Array(k*n/32).fill(.125);
    const options={x,shape:[m,k,n],dtype,weight,scales,groupSize:32};
    const base=await mul(options);
    const adapted=await mul({...options,a,b,alpha:16});
    deltas.push(adapted.every((v,i)=>v-base[i]===2));
  }
  return deltas;
},values=>assert.deepEqual(values,[true,true]));
