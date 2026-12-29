import {HunyuanVae3D,hqTiles} from '../vae/hunyuan_vae3d.js';
import {MMAudioVAE} from '../vae/mmaudio_vae.js';
import {BigVGANv2} from '../vae/bigvgan_v2.js';
import {finite,transpose,pixels,render} from './media.js';
import {waitMedia} from '../io/media_wait.js';
import {encodeWav44k} from '../io/audio_io.js';

// Hunyuan visits only complete windows. Choose a constant stride and
// absorb the remainder into the tile so the final window ends exactly.
function fitAxis(size,cap,unit,overlap=0) {
  if(size<=cap) return [size,size];
  for(let step=cap-overlap;step>=unit;step-=unit) {
    const span=step+overlap+(size-overlap)%step;
    if(span<=cap) return [span,step];
  }
  throw RangeError('Invalid tile extent');
}

export function decodeTiles(device,{frames,height,width},largeTiles) {
  const bytes=device.features.has('shader-f16')?2:4;
  const limit=Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,2**31);
  // Keep the normalization windows of short reference clips unchanged.
  const lowMemory=typeof navigator!=='undefined' && typeof navigator.deviceMemory==='number' && navigator.deviceMemory<8;
  const full=largeTiles===true || (largeTiles===undefined && frames>49 && !lowMemory);
  const hq=(frames===49 || frames===1) && height===384 && width===640;
  if(full && frames>17 && bytes===2 && height%16===0 && width%16===0) {
    // Prefer a whole spatial frame. Only accept exact temporal coverage,
    // with at least four shared intervals outside the HQ preset.
    for(let span=24;span>=16;span-=4) {
      if((span+1)*height*width*256*bytes>limit || span>=frames) continue;
      for(let step=span-(hq?0:4);step>=span/2;step-=4) {
        if((frames-1-span)%step===0)
          return {tile:[span+1,height,width],stride:[step,height,width]};
      }
    }
  }
  if(hq) return hqTiles(device);
  const caps=[[16,144,144],[8,144,144],[4,128,128]];
  // Use wider overlap and full-tile normalization for clips <= 256px.
  if(height>256 || width>256) caps.unshift([16,288,256]);
  for(const [time,h,w] of caps) {
    // Time strides count intervals. Keep >=4-frame overlap on multi-window clips to avoid 0.5s VAE seam jumps.
    const [span,fs]=fitAxis(Math.max(4,frames-1),time,4,time>=8&&frames>17?4:0);
    const [th,hs]=fitAxis(height,h,8,32);
    const [tw,ws]=fitAxis(width,w,8,32);
    if(Math.min(frames,span+1)*th*tw*256*bytes<=limit)
      return {tile:[span+1,th,tw],stride:[fs,hs,ws]};
  }
  throw RangeError('Insufficient storage for video decode');
}

function statistics(values) {
  let min=Infinity,max=-Infinity,sum=0,squares=0;
  for(const x of finite(values)) {
    min=Math.min(min,x);max=Math.max(max,x);sum+=x;squares+=x*x;
  }
  return summary(min,max,sum,squares,values.length);
}

function summary(min,max,sum,squares,n) {
  const rms=Math.sqrt(squares/n);
  return {min,max,rms,peak:Math.max(-min,max),std:Math.sqrt(Math.max(0,rms*rms-(sum/n)**2))};
}

export async function decodeVideo(device,{report,progress,signal,largeTiles},run) {
  const {frames,height,width}=report.settings;
  const primary=decodeTiles(device,report.settings,largeTiles);
  const fallback=decodeTiles(device,report.settings,false);
  const windows=(size,span,step)=>1+Math.max(0,Math.floor((size-span)/step));
  async function attempt({tile,stride}) {
    let tiles=0;
    const count=windows(frames,tile[0],stride[0])*windows(height,tile[1],stride[1])*windows(width,tile[2],stride[2]);
    const rgb=await run({tile,stride,onTile:()=>progress('Tile '+(++tiles)+' / '+count)});
    Object.assign(report.vae,{tile,stride,tiles});
    return rgb;
  }
  const scope=!!(device?.pushErrorScope && device?.popErrorScope);
  let lost;
  device.lost?.then(info=>{lost=info;});
  const plans=String(primary.tile)===String(fallback.tile)?[fallback]:[primary,fallback];
  for(const plan of plans) {
    // The stage destroys its arena before the scope is popped, even on failure.
    let scoped,error,rgb,failed=false;
    if(scope) device.pushErrorScope('out-of-memory');
    try {
      rgb=await attempt(plan);
    } catch(e) {
      failed=true;
      error=e;
    } finally {
      if(scope) scoped=await device.popErrorScope();
    }
    signal?.throwIfAborted();
    if(lost) throw Error('WebGPU device lost: '+(lost.message||lost.reason));
    if(!scoped && !failed) return rgb;
    if(/device (?:was |is )?lost/i.test(error?.message) || error?.name==='AbortError') throw error;
    if(plan===fallback) {
      if(scoped) throw new Error('Video VAE out of memory');
      throw error;
    }
    const mapping=error instanceof DOMException && error.name==='OperationError' && /map|memory/i.test(error.message);
    if(!scoped && !mapping && error?.name!=='GPUOutOfMemoryError' && !(error instanceof RangeError) &&
        !/out[- ]of[- ]memory|allocation failed|mapAsync|\bOOM\b/i.test(error?.message)) throw error;
    console.warn('Video VAE ran out of memory with large tiles. Retrying with smaller tiles.',scoped||error);
    report.vaeFallback=true;
  }
}

export async function decode(lite,{video,audio},{progress,report,save,signal,largeTiles}) {
  const {device}=lite;
  async function stage(name,Model,input,options={}) {
    signal?.throwIfAborted();
    progress(name);
    const start=performance.now();
    const weights=await lite.codec(name,{onProgress:(done,total)=>progress(name+' load '+done+' / '+total)});
    const model=new Model({device,signal,weights,decodeOnly:true,config:await lite.json(name+'/config.json'),
      ...options,...(name==='vae'?{}:{workBudget:8e9})});
    try {
      const loaded=performance.now();
      progress(name+' decode');
      const result=await model.decode(input,name==='vae'?{raw:true}:undefined);
      signal?.throwIfAborted();
      report[name]={loadMs:loaded-start,decodeMs:performance.now()-loaded,ms:performance.now()-start,maxSubmitWallMs:model.gpu.maxSubmitWallMs,
        submits:model.gpu.flushes,peakBytes:model.gpu.arena.peakBytes,maxBufferBytes:model.gpu.arena.maxBufferBytes};
      progress(name+' '+JSON.stringify(report[name]));
      return result;
    } finally {model.destroy();}
  }
  const {videoShape,frames,height,width,audioLength}=report.settings;
  if(lite.config.piFlow&&save) {
    save('video.bin',video);
    save('audio.bin',audio);
  }
  const input=transpose(video,videoShape);
  const rgb=await decodeVideo(device,{report,progress,signal,largeTiles},
    options=>stage('vae',HunyuanVae3D,input,options));
  if(String(rgb.shape)!==String([1,frames,3,height,width])) throw Error('RGB shape '+rgb.shape);
  const started=performance.now();
  report.rgb=[];
  report.motion=[];
  report.adjacent=[];
  const rows=new Float64Array(height),cols=new Float64Array(width);
  const canvas=save&&new OffscreenCanvas(width,height),size=3*width*height;
  let lastYield=performance.now();
  for(let i=0;i<frames;i++) {
    const frame=rgb.data.subarray(i*size,(i+1)*size);
    signal?.throwIfAborted();
    let first=0,previous=0,min=Infinity,max=-Infinity,sum=0,squares=0;
    for(let y=0,j=0;y<height*3;y++) {
      const row=y%height;
      let edge=0;
      for(let x=0;x<width;x++,j++) {
        const raw=frame[j];
        if(!Number.isFinite(raw)) throw Error('Nonfinite model output');
        const v=frame[j]=Math.max(-1,Math.min(1,raw));
        min=Math.min(min,v);max=Math.max(max,v);sum+=v;squares+=v*v;
        first+=Math.abs(v-rgb.data[j]);
        if(i) previous+=Math.abs(v-rgb.data[(i-1)*size+j]);
        if(x) cols[x]+=Math.abs(v-frame[j-1]);
        if(row) edge+=Math.abs(v-frame[j-width]);
      }
      rows[row]+=edge;
    }
    report.rgb.push(summary(min,max,sum,squares,size));
    if(performance.now()-lastYield>16) {
      await (globalThis.scheduler?.yield()??new Promise(resolve=>setTimeout(resolve,0)));
      lastYield=performance.now();
    }
    report.motion.push(first/size);
    report.adjacent.push(previous/size);
    if(canvas&&i%Math.max(1,Math.round((frames-1)/4))===0) {
      canvas.getContext('2d').putImageData(pixels(rgb,i,true),0,0);
      save('frame_'+String(i).padStart(2,'0')+'.png',await canvas.convertToBlob());
    }
  }
  report.edgeMAE={x:Array.from(cols,v=>v/(frames*3*height)),y:Array.from(rows,v=>v/(frames*3*width))};
  report.framesMs=performance.now()-started;
  signal?.throwIfAborted();
  if(['t2i','t2v'].includes(report.settings.mode)) {
    progress('Encoding WebM…');
    const start=performance.now();
    const webm=await render(rgb,null,true,frames,signal);
    report.webmMs=performance.now()-start;
    signal?.throwIfAborted();
    save?.(report.settings.mode+'.webm',webm);
    return {webm,wav:null,pcm:null,rgb};
  }
  const mel=await stage('audio_vae',MMAudioVAE,{shape:[1,audioLength,40],data:audio});
  if(String(mel.shape)!==String([1,128,audioLength*2])) throw Error('Mel shape '+mel.shape);
  report.mel={...statistics(mel.data),shape:mel.shape};
  const samples=await stage('vocoder',BigVGANv2,mel);
  if(samples.length!==audioLength*1024) throw Error('PCM length');
  const muxStart=performance.now();
  const pcm=finite(samples).slice(0,Math.round(frames*44100/24));
  report.audio={...statistics(pcm),rawSamples:samples.length,samples:pcm.length,seconds:pcm.length/44100};
  const wav=new Blob([encodeWav44k(pcm)],{type:'audio/wav'});
  const name=lite.config.piFlow?'k6_piflow':'k6_t2av';
  save?.(name+'.wav',wav);
  progress('Encoding WebM…');
  const start=performance.now();
  const webm=await render(rgb,pcm,true,frames,signal);
  report.webmMs=performance.now()-start;
  signal?.throwIfAborted();
  save?.(name+'.webm',webm);
  report.exportMs=performance.now()-muxStart;
  const player=document.createElement('video');
  player.muted=true;
  player.src=URL.createObjectURL(webm);
  try {
    await waitMedia(player.play(),signal);
    signal?.throwIfAborted();
    if(player.readyState<4) {
      await waitMedia(new Promise((resolve,reject)=>{
        player.oncanplaythrough=resolve;
        player.onerror=()=>reject(player.error);
      }),signal);
    }
    report.duration=player.duration;
    report.readyState=player.readyState;
    if(player.readyState!==4||!Number.isFinite(player.duration)) throw Error('Invalid WebM playback');
  } finally {
    player.oncanplaythrough=player.onerror=null;
    player.pause();
    URL.revokeObjectURL(player.src);
    player.removeAttribute('src');
    player.load();
  }
  return {webm,wav,pcm,rgb};
}
