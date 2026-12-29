// @ts-check
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { decodeTiles, decodeVideo } from '../src/studio/real_decode.js';
import { HunyuanVae3D, hqTiles } from '../src/vae/hunyuan_vae3d.js';
import suite from './index.js';
import { findPython } from './lib/env.mjs';
import { VideoGPU } from '../src/vae/video_gpu.js';

test('VideoGPU halves slow submits, respects the floor and never ramps back up', async t => {
  let now=0, elapsed=300;
  t.mock.method(performance,'now',()=>now);
  const warn=t.mock.method(console,'warn',()=>{});
  const queue={submit(){},async onSubmittedWorkDone(){now+=elapsed;}};
  const gpu={device:{queue},free:[],maxSubmitWallMs:0,flushes:0,workBudget:128e6};
  for (const [ms,budget] of [[300,128e6],[301,64e6],[10,64e6],[301,32e6],[400,32e6]]) {
    elapsed=ms;
    await VideoGPU.prototype.flush.call(Object.assign(gpu,{encoder:{finish(){}}}));
    assert.equal(gpu.workBudget,budget);
  }
  assert.equal(gpu.maxSubmitWallMs,400);
  assert.equal(warn.mock.callCount(),3);
  assert.deepEqual(warn.mock.calls[0].arguments,['Slow VideoGPU submit',{wallMs:301,workBudget:64e6}]);
});

test('VideoGPU preserves workBudget when document is hidden and fails fast on device.lost', async t => {
  let now=0;
  t.mock.method(performance,'now',()=>now);
  const warn=t.mock.method(console,'warn',()=>{});
  const origDoc=globalThis.document;
  Object.defineProperty(globalThis,'document',{value:{hidden:true},configurable:true});
  try {
    const queue={submit(){},async onSubmittedWorkDone(){now+=850;}};
    const gpu={device:{queue,lost:new Promise(()=>{})},free:[],maxSubmitWallMs:0,flushes:0,workBudget:2e9};
    await VideoGPU.prototype.flush.call(Object.assign(gpu,{encoder:{finish(){}}}));
    assert.equal(gpu.workBudget,2e9);
    assert.equal(warn.mock.callCount(),0);
  } finally {
    if(origDoc===undefined) delete globalThis.document;
    else Object.defineProperty(globalThis,'document',{value:origDoc,configurable:true});
  }
  const lostQueue={submit(){},onSubmittedWorkDone(){return new Promise(()=>{});}};
  const lostGpu={device:{queue:lostQueue,lost:Promise.resolve({reason:'unknown',message:'simulated loss'})},
    free:[],maxSubmitWallMs:0,flushes:0,workBudget:2e9};
  await assert.rejects(
    VideoGPU.prototype.flush.call(Object.assign(lostGpu,{encoder:{finish(){}}})),
    /WebGPU device lost: simulated loss/,
  );
});

test('Full video decoder keeps a bounded number of fences after repeated stalls',async t=>{
  let now=0;
  t.mock.method(performance,'now',()=>now);
  t.mock.method(console,'warn',()=>{});
  const queue={submit(){},async onSubmittedWorkDone(){now+=310;}};
  for(const [half,floor] of [[true,4e9],[false,2e9]]) {
    const gpu={device:{queue},free:[],maxSubmitWallMs:0,flushes:0,workBudget:half?1.25e11:6e10,minWorkBudget:floor};
    for(let i=0;i<12;i++)
      await VideoGPU.prototype.flush.call(Object.assign(gpu,{encoder:{finish(){}}}));
    assert.equal(gpu.workBudget,floor);
  }
});

test('VAE decode windows cover the last pixel and frame', async () => {
  for(const half of [true,false]) {
    const limit=half?2**31-4:128<<20;
    const device={features:new Set(half?['shader-f16']:[]),
      limits:{maxBufferSize:limit,maxStorageBufferBindingSize:limit}};
    for(const [width,height,frames] of [[480,288,33],[640,384,1],[640,384,49],
      [16,16,1],[256,256,17],[512,304,21],[1008,592,77]]) {
      const plan=decodeTiles(device,{width,height,frames});
      if(frames===49) assert.deepEqual(plan,hqTiles(device));
      const {tile,stride}=plan;
      assert.ok(Math.min(frames,tile[0])*tile[1]*tile[2]*256*(half?2:4)<=limit);
      for(const [axis,size] of [frames-1,height,width].entries()) {
        const span=tile[axis]-Number(axis===0);
        assert.ok(stride[axis]>0 && stride[axis]<=span);
        assert.equal(Math.max(0,size-span)%stride[axis],0);
      }
      if(!half || frames===49 || width>640) continue;
      // Exercise the real slicer, overlap blending and concatenation with
      // a shape-only upsampler in place of the GPU network.
      const model={...plan,ready:true,gpu:{},latentChannels:1,
        network({shape:[,t,,h,w]}) {
          const shape=[1,4*(t-1)+1,1,h*8,w*8];
          return {shape,data:new Float32Array(shape.reduce((a,b)=>a*b)).fill(1)};
        }};
      const shape=[1,(frames-1)/4+1,1,height/8,width/8];
      const rgb=await HunyuanVae3D.prototype.process.call(model,
        {shape,data:new Float32Array(shape.reduce((a,b)=>a*b))},true);
      assert.deepEqual(rgb.shape,[1,frames,1,height,width]);
      assert.ok(rgb.data.every(v=>v===1));
    }
  }
});

async function probe(packet) {
  const {initWebGPU}=await import('/src/webgpu/device.js');
  const {TaehvDecoder}=await import('/src/vae/taehv.js');
  const {HunyuanVae3D}=await import('/src/vae/hunyuan_vae3d.js');
  const ctx=await initWebGPU(), {device}=ctx;
  const unpack=x=>({shape:x.shape,data:new Float32Array(Uint8Array.fromBase64(x.data).buffer)});
  const weights=obj=>Object.fromEntries(Object.entries(obj).map(([k,v])=>[k,unpack(v)]));
  function error(actual,ref) {
    if (String(actual.shape)!==String(ref.shape)) throw Error('Shape '+actual.shape+' vs '+ref.shape);
    const expected=unpack(ref).data;
    if (!expected.length || expected.length!==actual.data.length) throw Error('Tensor length');
    return actual.data.reduce((max,v,i)=>Math.max(max,Math.abs(v-expected[i])),0);
  }
  const metrics=[];
  const {tae}=packet;
  const config={device,weights:weights(packet.weights),channels:packet.channels,
                latentChannels:4,numGroups:2,layers:1};
  try {
    // Exercise the production widths without requiring a local checkpoint.
    const full=new TaehvDecoder({device,weights:(_,size)=>new Float32Array(size)});
    try {
      if(full.gpu.workBudget!==8e9) throw Error('TAEHV preview budget');
      const rgb=await full.decode({shape:[1,1,16,2,2],data:new Float32Array(64)});
      if(String(rgb.shape)!=='1,1,3,16,16'||!rgb.data.every(Number.isFinite)||
         full.gpu.flushes!==1) throw Error('TAEHV preview dispatch batching');
    } finally { full.destroy(); }
    const preview=new TaehvDecoder({device,widths:tae.widths,weights:weights(tae.weights)});
    try {
      const rgb=await preview.decode(unpack(tae.z));
      const streamed=await preview.decode(unpack(tae.z),{stream:true});
      metrics.push({name:'TAEHV',shape:rgb.shape,errors:{rgb:error(rgb,tae.rgb),
        streamed:error(streamed,tae.rgb)},ms:preview.maxSubmitWallMs});
    } finally { preview.destroy(); }
    for (const [i,ref] of packet.cases.entries()) {
      const opts={...config,tile:i?ref.tile:null,stride:ref.stride};
      const encoder=new HunyuanVae3D({...opts,encodeOnly:true});
      const errors={};
      try {
        const stats=await encoder.encode(unpack(packet.pixels),{eps:unpack(packet.eps)});
        for (const key of ['mean','logvar','latent']) errors[key]=error(stats[key],ref[key]);
      } finally { encoder.destroy(); }
      const decoder=new HunyuanVae3D({...opts,decodeOnly:true});
      try {
        const rgb=await decoder.decode(unpack(ref.latent),{raw:true});
        errors.raw=error(rgb,ref.raw);
        rgb.data=rgb.data.map(v=>Math.max(-1,Math.min(1,v)));
        errors.rgb=error(rgb,ref.rgb);
        metrics.push({name:i?'tiled':'untiled',shape:rgb.shape,errors,
          ms:Math.max(encoder.maxSubmitWallMs,decoder.maxSubmitWallMs)});
      } finally { decoder.destroy(); }
    }
    const {muxMp4,decodeMp4Frames,muxWebM}=await import('/src/io/video_io.js');
    const width=32,height=32,fps=10,count=9,plane=width*height;
    const canvas=new OffscreenCanvas(width,height);
    const brush=canvas.getContext('2d',{willReadFrequently:true});
    const frames=[], outputs=[];
    const owned=[];
    try {
      for (let i=0;i<count;i++) {
        brush.fillStyle='rgb('+i*28+',60,100)';
        brush.fillRect(0,0,width,height);
        frames.push(new VideoFrame(canvas,{timestamp:i*100000}));
      }
      const mp4=await muxMp4({frames,width,height,fps});
      const decoded=await decodeMp4Frames(mp4,{allowFallback:false});
      owned.push(...decoded);
      const data=new Float32Array(count*3*plane);
      const red=[];
      decoded.forEach((frame,i)=>{
        if (frame.displayWidth!==width || frame.displayHeight!==height) throw Error('MP4 dimensions');
        brush.drawImage(frame,0,0);
        const rgba=brush.getImageData(0,0,width,height).data;
        red.push(rgba[0]);
        for (let c=0;c<3;c++) for (let j=0;j<plane;j++)
          data[(i*3+c)*plane+j]=rgba[4*j+c]/127.5-1;
      });
      const model=new HunyuanVae3D(config);
      let rgb;
      try {
        const {latent}=await model.encode({shape:[1,count,3,height,width],data},
          {eps:new Float32Array(3*4*4*4)});
        rgb=await model.decode(latent);
        if (!rgb.data.every(x=>x>=-1&&x<=1)) throw Error('RGB range');
      } finally { model.destroy(); }
      for (let i=0;i<rgb.shape[1];i++) {
        const rgba=new Uint8ClampedArray(plane*4).fill(255);
        for (let c=0;c<3;c++) for (let j=0;j<plane;j++)
          rgba[4*j+c]=(rgb.data[(i*3+c)*plane+j]+1)*127.5;
        outputs.push(new VideoFrame(rgba,{format:'RGBA',codedWidth:width,codedHeight:height,timestamp:i*100000}));
      }
      const blob=await muxWebM({frames:outputs,fps,width,height});
      const video=document.createElement('video');
      const url=URL.createObjectURL(blob);
      video.muted=true;
      try {
        await new Promise((resolve,reject)=>{
          video.onloadeddata=resolve;
          video.onerror=()=>reject(Error(video.error?.message));
          video.src=url;
        });
        const ended=new Promise((resolve,reject)=>{
          video.onended=resolve;
          video.onerror=()=>reject(Error(video.error?.message));
        });
        await video.play();
        await ended;
        brush.clearRect(0,0,width,height);
        brush.drawImage(video,0,0);
        const pixels=brush.getImageData(0,0,width,height).data;
        return {metrics,video:{red,encoded:outputs.length,mp4:decoded.length,
          webm:video.getVideoPlaybackQuality().totalVideoFrames,
          width:video.videoWidth,height:video.videoHeight,duration:video.duration,
          ready:video.readyState,range:Math.max(...pixels.filter((_,i)=>i%4!==3))-
            Math.min(...pixels.filter((_,i)=>i%4!==3)),ms:model.maxSubmitWallMs}};
      } finally { URL.revokeObjectURL(url); }
    } finally { for (const f of [...frames,...owned,...outputs]) f.close(); }
  } finally { ctx.destroy(); }
}

suite.browserTest('Video VAEs and offline codecs',async browser=>{
  const start=performance.now();
  const result=spawnSync(findPython(),[
    fileURLToPath(new URL('../tools/oracle_video_vae_parity.py',import.meta.url))
  ],{encoding:'utf8',timeout:15000,maxBuffer:16<<20,windowsHide:true});
  assert.equal(result.status,0,result.error?.message??result.stderr);
  console.log('Video VAE oracle ms',Math.round(performance.now()-start));
  const report=await browser.evaluateAsync('('+probe+')('+result.stdout+')');
  console.log('Video VAE',JSON.stringify(report));
  const v=report.video;
  assert.deepEqual([v.mp4,v.encoded,v.webm,v.width,v.height],[9,9,9,32,32]);
  assert.ok(v.ready>=2 && Math.abs(v.duration-.9)<.02 && v.range>10 && v.ms<100);
  assert.ok(v.red.every((x,i)=>Math.abs(x-i*28)<12));
  assert.equal(report.metrics.length,3);
  for (const {name,shape,errors,ms} of report.metrics) {
    assert.deepEqual(shape,name==='TAEHV'?[2,9,3,24,32]:[1,13,3,32,32]);
    for (const [key,v] of Object.entries(errors))
      assert.ok(Number.isFinite(v)&&v<2e-3,name+' '+key+' '+v);
    assert.ok(ms>0&&ms<100);
  }
});

// Single black H.264 frame, 16x16 at 24 fps, fragmented MP4.
suite.contract('io/video_io', 'decodeMp4Frames', async decode => {
  const bytes = Uint8Array.fromBase64('AAAAJGZ0eXBpc29tAAACAGlzb21pc282aXNvMmF2YzFtcDQxAAACyG1vb3YAAABsbXZoZAAAAAAAAAAAAAAAAAAAA+gAAAAAAAEAAAEAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAHvdHJhawAAAFx0a2hkAAAAAwAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAQAAAAEAAAAAABi21kaWEAAAAgbWRoZAAAAAAAAAAAAAAAAAAAMAAAAAAAVcQAAAAAAC1oZGxyAAAAAAAAAAB2aWRlAAAAAAAAAAAAAAAAVmlkZW9IYW5kbGVyAAAAATZtaW5mAAAAFHZtaGQAAAABAAAAAAAAAAAAAAAkZGluZgAAABxkcmVmAAAAAAAAAAEAAAAMdXJsIAAAAAEAAAD2c3RibAAAAKpzdHNkAAAAAAAAAAEAAACaYXZjMQAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAQABAASAAAAEgAAAAAAAAAAQxMYXZjIGxpYngyNjQAAAAAAAAAAAAAAAAAAAAAAAAAABj//wAAADRhdmNDAWQACv/hABdnZAAKrNlewEQAAAMABAAAAwDAPEiWWAEABmjr48siwP34+AAAAAAQcGFzcAAAAAEAAAABAAAAEHN0dHMAAAAAAAAAAAAAABBzdHNjAAAAAAAAAAAAAAAUc3RzegAAAAAAAAAAAAAAAAAAABBzdGNvAAAAAAAAAAAAAAAobXZleAAAACB0cmV4AAAAAAAAAAEAAAABAAAAAAAAAAAAAAAAAAAAPXVkdGEAAAA1bWV0YQAAAAAAAAAhaGRscgAAAAAAAAAAbWRpcmFwcGwAAAAAAAAAAAAAAAAIaWxzdAAAAHBtb29mAAAAEG1maGQAAAAAAAAAAQAAAFh0cmFmAAAAJHRmaGQAAAA5AAAAAQAAAAAAAALsAAACAAAAABMBAQAAAAAAFHRmZHQBAAAAAAAAAAAAAAAAAAAYdHJ1bgAAAAUAAAABAAAAeAIAAAAAAAAbbWRhdAAAAA9liIQAK//+9nN8CmttsYEAAABDbWZyYQAAACt0ZnJhAQAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAuwBAQEAAAAQbWZybwAAAAAAAABD');
  const frames = await decode(new Blob([bytes], { type: 'video/mp4' }));
  return frames.map(frame => {
    const size = [frame.displayWidth, frame.displayHeight];
    frame.close();
    return size;
  });
}, sizes => assert.deepEqual(sizes, [[16, 16]]));

suite.contract('io/video_io', 'muxWebM', async mux => {
  const frame = new VideoFrame(new Uint8Array(16 * 16 * 4), {
    format: 'RGBA', codedWidth: 16, codedHeight: 16, timestamp: 0, duration: 41667,
  });
  try {
    const blob = await mux([frame], { fps: 24 });
    const video = document.createElement('video');
    video.src = URL.createObjectURL(blob);
    try {
      await new Promise((resolve, reject) => {
        video.onloadeddata = resolve;
        video.onerror = () => reject(video.error);
      });
      return [video.videoWidth, video.videoHeight];
    } finally {
      URL.revokeObjectURL(video.src);
    }
  } finally {
    frame.close();
  }
}, size => assert.deepEqual(size, [16, 16]));

const longClip={frames:121,width:512,height:320};
const fullPlan={tile:[25,320,512],stride:[16,320,512]};
const smallPlan={tile:[17,176,192],stride:[8,144,160]};
const tileDevice={features:new Set(['shader-f16']),
  limits:{maxBufferSize:2**31,maxStorageBufferBindingSize:2**31}};

test('Only long clips default to full frames on capable devices',t=>{
  assert.deepEqual(decodeTiles(tileDevice,longClip),fullPlan);
  assert.deepEqual(decodeTiles(tileDevice,longClip,false),smallPlan);
  assert.deepEqual(decodeTiles({...tileDevice,features:new Set()},longClip),smallPlan);
  for(const key of ['maxBufferSize','maxStorageBufferBindingSize']) {
    for(const limit of [2**30,2**27]) {
      const device={...tileDevice,limits:{...tileDevice.limits,[key]:limit}};
      const plan=decodeTiles(device,longClip);
      assert.deepEqual(plan,decodeTiles(device,longClip,false));
      assert.ok(plan.tile.reduce((a,b)=>a*b)*512<=limit);
    }
  }
  assert.deepEqual(decodeTiles(tileDevice,{frames:33,width:480,height:288}),
    {tile:[17,288,256],stride:[8,288,224]});
  assert.deepEqual(decodeTiles(tileDevice,{frames:49,width:640,height:384}),hqTiles(tileDevice));
  const original=Object.getOwnPropertyDescriptor(navigator,'deviceMemory');
  t.after(()=>{
    if(original) Object.defineProperty(navigator,'deviceMemory',original);
    else Reflect.deleteProperty(navigator,'deviceMemory');
  });
  Object.defineProperty(navigator,'deviceMemory',{value:4,configurable:true});
  assert.deepEqual(decodeTiles(tileDevice,longClip),smallPlan);
  assert.deepEqual(decodeTiles(tileDevice,longClip,true),fullPlan);
});

test('VAE releases the large attempt before retrying a scoped OOM with fresh progress',async t=>{
  const events=[],messages=[],report={settings:longClip,vae:{}};
  let pops=0;
  const device={...tileDevice,pushErrorScope:type=>events.push(type),
    async popErrorScope(){events.push('pop');return ++pops===1?{message:'OOM'}:null;}};
  t.mock.method(console,'warn',()=>{});
  const result=await decodeVideo(device,{report,progress:m=>messages.push(m)},async ({onTile,...plan})=>{
    const large=events.length===1;
    assert.deepEqual(plan,large?fullPlan:smallPlan);
    events.push('start');
    try {
      for(let i=0;i<(large?1:84);i++) onTile();
      return large?'invalid':'rgb';
    } finally {events.push('release');}
  });
  assert.equal(result,'rgb');
  assert.deepEqual(events,['out-of-memory','start','release','pop','out-of-memory','start','release','pop']);
  assert.deepEqual(messages.slice(0,2),['Tile 1 / 7','Tile 1 / 84']);
  assert.equal(messages.at(-1),'Tile 84 / 84');
  assert.equal(report.vaeFallback,true);
  assert.deepEqual(report.vae,{...smallPlan,tiles:84});
});

test('VAE balances scopes on thrown errors and never retries cancellation or device loss',async t=>{
  t.mock.method(console,'warn',()=>{});
  for(const kind of ['range','mapping','abort','lost','other']) {
    const controller=new AbortController();
    let calls=0,pops=0;
    const device={...tileDevice,pushErrorScope(){},lost:kind==='lost'?Promise.resolve({message:'lost'}):undefined,
      async popErrorScope(){pops++;if(kind==='abort') controller.abort();return ['abort','lost'].includes(kind)?{}:null;}};
    const run=decodeVideo(device,{report:{settings:longClip,vae:{}},signal:controller.signal},async ()=>{
      if(++calls>1) return 'rgb';
      if(kind==='mapping') throw new DOMException('mapAsync failed','OperationError');
      if(kind==='other') throw Error('bad weights');
      throw RangeError('allocation failed');
    });
    if(kind==='range'||kind==='mapping') assert.equal(await run,'rgb');
    else {
      await assert.rejects(run,/AbortError|device lost|bad weights/);
      assert.equal(calls,1);
    }
    assert.equal(pops,calls);
  }
});

test('VAE rejects zero output on scoped OOM with or without a fallback',async t=>{
  t.mock.method(console,'warn',()=>{});
  for(const features of [tileDevice.features,new Set()]) {
    let calls=0,pushes=0,pops=0;
    const device={...tileDevice,features,
      pushErrorScope(type){assert.equal(type,'out-of-memory');pushes++;},
      async popErrorScope(){pops++;return {message:'OOM'};}};
    await assert.rejects(decodeVideo(device,{report:{settings:longClip,vae:{}}},async ()=>{
      calls++;
      return new Float32Array(4);
    }),/Video VAE out of memory/);
    assert.equal(calls,features.has('shader-f16')?2:1);
    assert.equal(pushes,calls);
    assert.equal(pops,calls);
  }
});

test('Full-frame decode windows preserve coverage and respect storage limits',()=>{
  const device={features:new Set(['shader-f16']),
    limits:{maxBufferSize:2**31,maxStorageBufferBindingSize:2**31-4}};
  for(const [frames,width,height,count] of [[121,512,320,7],[49,640,384,3],[33,480,288,2]]) {
    const shape={frames,width,height};
    const {tile,stride}=decodeTiles(device,shape,true);
    assert.deepEqual(tile.slice(1),[height,width]);
    assert.equal(tile[0]+(count-1)*stride[0],frames);
    assert.ok(tile[0]*height*width*256*2<=device.limits.maxStorageBufferBindingSize);
    for(const fallback of [{...device,features:new Set()},
        {...device,limits:{...device.limits,maxStorageBufferBindingSize:1<<30}}])
      assert.deepEqual(decodeTiles(fallback,shape,true),decodeTiles(fallback,shape));
  }
});

suite.contract('vae/video_gpu','VideoGPU',async GPU=>{
  const device=await (await navigator.gpu.requestAdapter()).requestDevice();
  const g=new GPU(device,{});
  try {
    g.encoder=device.createCommandEncoder();
    g.pass=g.encoder.beginComputePass();
    await g.submitChunk();
    const [a,b]=await Promise.all([g.read(g.put([1,2,3]),3),g.read(g.put([4,5]),2)]);
    return [[...a],[...b],g.flushes];
  } finally {g.destroy();device.destroy();}
},result=>assert.deepEqual(result,[[1,2,3],[4,5],3]));

suite.contract('vae/video_gpu','VideoGPU',async GPU=>{
  const device=await (await navigator.gpu.requestAdapter()).requestDevice();
  const g=new GPU(device,{}),alloc=g.arena.alloc.bind(g.arena);
  let allocations=0;
  g.arena.alloc=(size,usage,mapped)=>{
    if(usage & GPUBufferUsage.MAP_READ) allocations++;
    return alloc(size,usage,mapped);
  };
  const read=(n,v)=>g.read(g.put(new Float32Array(n).fill(v)),n);
  device.pushErrorScope('validation');
  try {
    await read(4,1);
    await read(4,2);
    if(allocations!==1) throw Error('Staging reuse');
    for(const n of [4,16]) {
      const [x,y]=await Promise.all([read(4,3),read(n,4)]);
      if(x.length!==4 || y.length!==n || !x.every(v=>v===3) || !y.every(v=>v===4))
        throw Error('Concurrent read');
      if(g.arena.allocatedBytes!==g.dummy.size+g.staging.size+g.free.reduce((sum,b)=>sum+b.size,0))
        throw Error('Staging leak');
    }
    const pending=read(4,5);
    g.destroy();
    await pending.catch(e=>{if(e.name!=='AbortError') throw e;});
    return [g.staging,g.arena.allocatedBytes,g.free.length,(await device.popErrorScope())?.message??null];
  } finally {g.destroy();device.destroy();}
},result=>assert.deepEqual(result,[null,0,0,null]));

suite.contract('vae/video_gpu','VideoGPU',async GPU=>{
  const adapter=await navigator.gpu.requestAdapter();
  const device=await adapter.requestDevice({requiredLimits:{maxComputeWorkgroupStorageSize:16384}});
  const g=new GPU(device,{});
  try {
    await g.init('conv3d_vae',['gemm']);
    const x=g.put(Float32Array.from({length:64},(_,i)=>i%4+1));
    const filters=g.put(new Float32Array(16*128).fill(1));
    const bias=g.put(new Float32Array(128).fill(3));
    const out=g.alloc(512);
    await g.run('gemm',64,[16,1,4,128,1,4,1,1,1,1,1,0],[x,filters,bias],out);
    const y=await g.read(out,512);
    return [device.limits.maxComputeWorkgroupStorageSize,y.every((v,i)=>v===16*(i%4+1)+3)];
  } finally {g.destroy();device.destroy();}
},result=>assert.deepEqual(result,[16384,true]));
