// @ts-check
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import suite from './index.js';
import { findPython, testTempDir } from './lib/env.mjs';

suite.contract('io/audio_io', 'computeSlaneyLogMel', async mel => {
  const out = await mel(new Float32Array(4096), { sampleRate: 44100, mean: 0, std: 1 });
  return [out.shape, Array.from(out.data)];
}, ([shape, values]) => {
  assert.deepEqual(shape, [128, 8]);
  assert.equal(values.length, 128 * 8);
  assert.ok(values.every(x => Math.abs(x - Math.log(1e-5)) < 1e-5));
});

suite.contract('vae/mmaudio_vae', 'MMAudioVAE', async Codec => {
  const codec = new Codec({ tiny: true, seed: 42, scalingFactor: 0.417 });
  try {
    const out = await codec.encode({ shape: [1, 128, 8], data: new Float32Array(1024) });
    if (!(codec.maxSubmitWallMs<100)) throw Error('VAE submit '+codec.maxSubmitWallMs);
    return [out.shape, Array.from(out.data), Array.from(out.mean)];
  } finally { codec.destroy(); }
}, ([shape, values, mean]) => {
  assert.deepEqual(shape, [1, 4, 40]);
  assert.equal(values.length, 160);
  assert.ok(values.every((x, i) => Math.abs(x - mean[i] * 0.417) < 2e-3));
});

suite.contract('vae/audio_gpu', 'AudioModel', async AudioModel => {
  const weights=new Float32Array([3,4,0,0,-5,12]);
  const model=new AudioModel({weights:{'test.weight':weights}});
  try {
    return await model.execute([],async g=>{
      const input=g.put(new Float32Array([1,0,0]));
      let copies=0;
      const put=g.put.bind(g);
      g.put=values=>{ copies++; return put(values); };
      const run=()=>g.conv(input,'test',3,2,1,1,{mp:true,gain:0.75});
      await run();
      const buffer=g.cache.get('test.weight');
      await run();
      const same=g.cache.get('test.weight')===buffer;
      const folded=await g.read(buffer,weights.length);
      return {copies,same,folded:Array.from(folded),source:Array.from(weights)};
    });
  } finally { model.destroy(); }
},({copies,same,folded,source})=>{
  assert.deepEqual(source,[3,4,0,0,-5,12]);
  assert.deepEqual(folded,source.map((x,i)=>Math.fround(x*(0.75/((i<3?5:13)+1e-4*Math.sqrt(3))))));
  assert.ok(same);
  assert.equal(copies,0);
});

suite.contract('vae/bigvgan_v2', 'BigVGANv2', async Vocoder => {
  const model = new Vocoder({ tiny: true, seed: 42 });
  try {
    const audio=await model.decode({ shape: [1, 128, 8], data: new Float32Array(1024) });
    if (!(model.maxSubmitWallMs<100)) throw Error('BigVGAN submit '+model.maxSubmitWallMs);
    return Array.from(audio);
  } finally { model.destroy(); }
}, audio => {
  assert.equal(audio.length, 4096);
  assert.ok(audio.every(x => Math.abs(x) <= 1));
});

async function wavHeader(encode) {
  const wav = await encode(new Float32Array(1024));
  const view = new DataView(await new Blob([wav]).arrayBuffer());
  return [view.getUint32(0), view.getUint32(8), view.getUint16(22, true), view.getUint32(24, true)];
}

async function probe(packet) {
  const io=await import('/src/io/audio_io.js');
  const {muxWebM}=await import('/src/io/video_io.js');
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const {MMAudioVAE}=await import('/src/vae/mmaudio_vae.js');
  const {BigVGANv2}=await import('/src/vae/bigvgan_v2.js');
  const unpack=x=>({shape:x.shape,data:new Float32Array(Uint8Array.fromBase64(x.data).buffer)});
  const weights=obj=>Object.fromEntries(Object.entries(obj).map(([k,v])=>[k,unpack(v)]));
  const stats={};
  function compare(name,actual,ref=packet[name]) {
    const expected=unpack(ref);
    if (String(actual.shape)!==String(expected.shape) || actual.data.length!==expected.data.length)
      throw Error(name+' shape '+actual.shape+' vs '+expected.shape);
    let dot=0,xx=0,yy=0,max=0;
    for (let i=0;i<actual.data.length;i++) {
      const x=actual.data[i],y=expected.data[i];
      max=Math.max(max,Math.abs(x-y));
      dot+=x*y; xx+=x*x; yy+=y*y;
    }
    stats[name]={max,cos:dot/Math.sqrt(xx*yy)};
  }
  const wave=unpack(packet.wave).data;
  if (io.computeAudioLatentLength(2)!==4 || io.computeAudioSampleLength(2)!==wave.length ||
      Math.max(...wave)<=1 || Math.min(...wave)>=-1) throw Error('Audio fixture');
  compare('bank',{shape:[128,1025],data:io.createSlaneyMelFilterbank()});
  compare('band',{shape:[32,513],data:io.createSlaneyMelFilterbank({
    sampleRate:48000,nFft:1024,nMels:32,fMin:80,fMax:16000
  })});
  const mel=io.computeSlaneyLogMel(wave);
  compare('mel',{shape:[1,...mel.shape],data:mel.data});
  const normalized=io.computeSlaneyLogMel(wave,{mean:io.DATA_MEAN_128D,std:io.DATA_STD_128D});
  compare('normalized',{shape:[1,...normalized.shape],data:normalized.data});
  const ctx=await initWebGPU(), {device}=ctx;
  const submitMs={};
  try {
    const params=weights(packet.vae);
    for (const key of ['base','piflow']) {
      const options={device,weights:params,config:{hidden_dim:8},...(key==='base'?{}:{scalingFactor:0.417})};
      const encoder=new MMAudioVAE({...options,encodeOnly:true});
      try {
        const z=await encoder.encode(unpack(packet.mel));
        for (const field of ['mean','logvar']) compare(key+'.'+field,{shape:z.shape,data:z[field]},packet[field]);
        compare(key,z);
        submitMs[key+'.encode']=encoder.maxSubmitWallMs;
      } finally { encoder.destroy(); }
      const decoder=new MMAudioVAE({...options,decodeOnly:true});
      try {
        compare(key+'.decoded',await decoder.decode(unpack(packet[key])),packet.decoded);
        submitMs[key+'.decode']=decoder.maxSubmitWallMs;
      } finally { decoder.destroy(); }
    }
    const multi=new MMAudioVAE({device,weights:params,config:{num_heads:2},encodeOnly:true});
    try {
      compare('twoHeads',await multi.encode(unpack(packet.mel)));
      submitMs.twoHeads=multi.maxSubmitWallMs;
    } finally { multi.destroy(); }
    for (const key of ['raw','folded']) {
      const model=new BigVGANv2({device,weights:weights(packet[key]),config:packet.config});
      try {
        const data=await model.decode(unpack(packet.mel));
        compare(key,{shape:[1,1,data.length],data},packet.pcm);
        submitMs[key]=model.maxSubmitWallMs;
      } finally { model.destroy(); }
    }
    if (ctx.lost) throw Error('Lost GPU device');
  } finally { ctx.destroy(); }

  const {data:samples,sampleRate,channels}=io.decodeWav(io.encodeWav44k(wave));
  if (sampleRate!==44100 || channels!==1 || samples.length!==wave.length) throw Error('WAV format');
  const wavError=wave.reduce((m,x,i)=>Math.max(m,Math.abs(samples[i]-Math.max(-1,Math.min(1,x)))),0);
  const context=new OfflineAudioContext(1,samples.length,44100);
  io.playPcm44k(context,samples);
  const rendered=(await context.startRendering()).getChannelData(0);
  const playbackError=samples.reduce((m,x,i)=>Math.max(m,Math.abs(rendered[i]-x)),0);

  const signal=Float32Array.from({length:17640},(_,i)=>0.5*Math.sin(i*(0.03+i*0.000002)));
  const audioTrack=await io.encodeOpusAudioTrack(signal);
  const frames=Array.from({length:4},(_,i)=>new VideoFrame(new Uint8Array(32*32*4).fill(i*50),
    {format:'RGBA',codedWidth:32,codedHeight:32,timestamp:i*100000}));
  const video=document.createElement('video');
  video.muted=true;
  let timer,url;
  try {
    const blob=await muxWebM({frames,width:32,height:32,fps:10,audioTrack});
    const bytes=await blob.arrayBuffer();
    if (!new TextDecoder().decode(bytes).includes('A_OPUS')) throw Error('Missing A_OPUS');
    const decoded=await context.decodeAudioData(bytes);
    const pcm=decoded.getChannelData(0);
    let xy=0,xx=0,yy=0;
    for (let i=0;i<Math.min(pcm.length,signal.length);i++) {
      xy+=signal[i]*pcm[i]; xx+=signal[i]**2; yy+=pcm[i]**2;
    }
    video.src=url=URL.createObjectURL(blob);
    await new Promise((resolve,reject)=>{
      timer=setTimeout(()=>reject(Error('WebM playback timeout')),5000);
      video.onerror=()=>reject(Error(video.error?.message));
      video.onended=resolve;
      video.play().catch(reject);
    });
    return {stats,submitMs,maxSubmitWallMs:Math.max(...Object.values(submitMs)),wavError,playbackError,webm:{
      samples:pcm.length,channels:decoded.numberOfChannels,cos:xy/Math.sqrt(xx*yy),
      packets:audioTrack.packets.length,duration:video.duration,frames:video.getVideoPlaybackQuality().totalVideoFrames,
      audioBytes:video.webkitAudioDecodedByteCount,ended:video.ended}};
  } finally {
    clearTimeout(timer);
    frames.forEach(f=>f.close());
    video.removeAttribute('src');
    video.load();
    if (url) URL.revokeObjectURL(url);
  }
}

// Exercise the WAV header contract and the full codec roundtrip in one test.
suite.browserTest('encodeWav44k and audio codec parity, playback and WebM',async browser=>{
  const fields=await browser.evaluateAsync(
    "import('/src/io/audio_io.js').then(m=>(" + wavHeader + ")(m.encodeWav44k))"
  );
  assert.deepEqual(fields, [0x52494646, 0x57415645, 1, 44100]);
  const start=performance.now();
  const result=spawnSync(findPython(),[
    '-B',fileURLToPath(new URL('../tools/oracle_audio_parity.py',import.meta.url))
  ],{encoding:'utf8',timeout:15000,maxBuffer:16<<20,windowsHide:true,
    env:{...process.env,NUMBA_CACHE_DIR:testTempDir('numba')}});
  assert.equal(result.status,0,result.error?.message??result.stderr);
  const oracleMs=performance.now()-start;
  console.log('Audio oracle ms',Math.round(oracleMs));
  assert.ok(oracleMs<15000);
  const report=await browser.evaluateAsync('('+probe+')('+result.stdout+')');
  console.log('Audio codec',JSON.stringify(report));
  const {stats,submitMs,maxSubmitWallMs,wavError,playbackError,webm}=report;
  assert.ok(Object.values(submitMs).every(ms=>ms>0 && ms<100));
  for (const [name,{max,cos}] of Object.entries(stats)) {
    const limit=['bank','band'].includes(name)?1e-6:['mel','normalized'].includes(name)?1e-5:2e-3;
    assert.ok(Number.isFinite(max) && max<limit && cos>0.999,name);
  }
  assert.ok(maxSubmitWallMs>0 && maxSubmitWallMs<100);
  assert.ok(Number.isFinite(wavError) && wavError<=1/32768);
  assert.equal(playbackError,0);
  assert.ok(webm.ended && webm.frames===4 && webm.packets>0 && webm.channels===1 && webm.audioBytes>0);
  assert.equal(webm.samples,17640);
  assert.ok(webm.cos>0.99 && Math.abs(webm.duration-0.4)<0.03);
});

suite.contract('vae/video_gpu','VideoGPU',async VideoGPU=>{
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const {BigVGANv2}=await import('/src/vae/bigvgan_v2.js');
  const ctx=await initWebGPU();
  const vg=new VideoGPU(ctx.device,null,false);
  const bg=new BigVGANv2({device:ctx.device,tiny:true,seed:42,workBudget:2e9});
  const origNow=performance.now.bind(performance);
  try {
    // Check VideoGPU recovers workBudget after a transient slow submit.
    vg.workBudget=2e9;
    vg.minWorkBudget=256e6;
    await vg.init('audio_ops',['point']);
    const buf=vg.alloc(64);
    let fakeStep=0;
    performance.now=()=>{ fakeStep++; return fakeStep%2===0 ? 400 : 0; };
    await vg.run('point',64,[5],[buf,buf],buf,1);
    await vg.flush();
    const afterSlow=vg.workBudget;
    performance.now=()=>0;
    for(let i=0;i<8;i++) {
      await vg.run('point',64,[5],[buf,buf],buf,vg.workBudget/64);
      await vg.flush();
    }
    const afterRecover=vg.workBudget;
    performance.now=origNow;
    await bg.decode({shape:[1,128,8],data:new Float32Array(1024)});
    return {afterSlow,afterRecover,audioMin:bg.gpu?.minWorkBudget??null};
  } finally { performance.now=origNow; vg.destroy(); bg.destroy(); ctx.destroy(); }
},({afterSlow,afterRecover,audioMin})=>{
  assert.equal(afterSlow,1e9);
  assert.equal(afterRecover,1.5e9);
  assert.equal(audioMin,256e6);
});

suite.contract('vae/video_gpu','VideoGPU',async VideoGPU=>{
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const gpu=await initWebGPU(), g=new VideoGPU(gpu.device,{});
  try {
    await g.init('audio_ops',['conv','convTile']);
    const data=n=>Float32Array.from({length:n},(_,i)=>(i%17-8)/16);
    const ic=19,oc=35,t=67;
    for(const [k,dilation,stride,bias] of [[11,3,1,1],[3,1,1,0],[8,1,4,1]]) {
      const inputs=[g.put(data(ic*t)),g.put(data(ic*oc*k)),g.put(data(oc))];
      const args=[t,ic,oc,k,dilation,stride,bias], n=oc*t*stride;
      async function run(name,count) {
        const out=g.alloc(n);
        await g.run(name,count,args,inputs,out);
        return g.read(out,n);
      }
      const ref=await run('conv',n);
      g.workBudget=128;
      const tiled=await run('convTile',Math.ceil(t/64)*Math.ceil(oc/32)*stride*64);
      if(!ref.every((x,i)=>x===tiled[i])) return false;
      g.workBudget=64e6;
    }
    return true;
  } finally {g.destroy();gpu.destroy();}
},ok=>assert.equal(ok,true));
