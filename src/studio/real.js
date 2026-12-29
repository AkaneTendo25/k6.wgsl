import {HunyuanVae3D} from '../vae/hunyuan_vae3d.js';
import {TaehvDecoder} from '../vae/taehv.js';
import {LoraAdapter} from '../dit/lora.js';
import {sampleFilmstripLatents} from '../vae/latent_preview.js';
import {decodeTiles} from './real_decode.js';
import {inputClip,transpose,pixels} from './media.js';
import {openLite,taehvWeights} from '../io/real_loader.js';
import {getRuntime,releaseRuntime} from '../webgpu/ops.js';
import {sampleBaseCFG} from '../dit/sampler_base.js';
import {samplePiFlow} from '../dit/sampler_piflow.js';
import {finite} from './media.js';

export function gaussian(seed,n) {
  const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)+1)/4294967297;
  return Float32Array.from({length:n},()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand()));
}

export async function generate(files,prompt,{progress=()=>{},report={},save,train=false,steps=20,cfgScale=5,seed=42,negativePrompt='',precision,width,height,frames,audioSeed=seed+81,
  firstFrame,adapter,signal,largeTiles,mode=firstFrame?'ti2av':'t2av',sampler,onStep,onPreview,taehv,display=()=> 'live' }={}) {
  const now=()=>performance.now(), start=now();
  const runtime=getRuntime(), ctx=await runtime;
  let preview;
  try {
    signal?.throwIfAborted();
    ctx.peakBytes=ctx.maxBufferBytes=ctx.maxSubmitWallMs=0;
    const lite=await openLite(files,progress,precision,signal),{config,device}=lite;
    const pi=config.piFlow;
    if(sampler&&sampler!==(pi?'piflow':'base')) throw Error('Sampler incompatible with checkpoint');
    if(mode==='ti2av'&&!firstFrame) throw Error('Select a first frame');
    if(mode==='t2i') frames=1;
    ctx.workBudget=pi?4e9:750e6;
    ctx.recoveryLimit=Math.min(2e9,ctx.workBudget);
    width??=pi?640:256;
    height??=pi?384:256;
    frames??=pi?49:17;
    if(![width,height,frames].every(n=>Number.isSafeInteger(n)&&n>0)||width<128||height<128||width>768||height>768||frames>121||width%16||height%16||(frames-1)%4)
      throw RangeError('Invalid Lite video dimensions');
    const videoShape=[1,(frames-1)/4+1,height/8,width/8,16];
    const audioLength=Math.ceil(frames*44100/(24*1024));
    report.settings={mode,width,height,frames,fps:24,videoShape,audioLength,seed,audioSeed,precision:lite.precision,
      sampler:pi?'PiFlow':'CFG',steps:pi?config.numSteps:steps,guidance:pi?config.guidanceWeight:cfgScale,
      shift:config.shift,eps:config.eps,nGrid:config.nGrid,finalStepSizeScale:config.finalStepSizeScale,
      numPolicySubsteps:config.numPolicySubsteps,maxBufferSize:device.limits.maxBufferSize};
    report.agent=navigator.userAgent;
    report.vendor=ctx.gpu.info.vendor;
    report.scale=config.audioScalingFactor;
    if(adapter&&!(adapter instanceof LoraAdapter))
      adapter=await LoraAdapter.fromSafetensors(config,adapter.withSignal?.(signal)??adapter,{partial:true});
    if(firstFrame) {
      progress('Video encoder');
      const clip=firstFrame instanceof Float32Array?{data:firstFrame,shape:[1,1,3,height,width]}:
        await inputClip(firstFrame,width,height,true,signal);
      const codec=new HunyuanVae3D({device,weights:await lite.codec('vae',{encodeOnly:true}),
        encodeOnly:true,signal,...decodeTiles(device,{frames:1,height,width})});
      try {
        const {latent}=await codec.encode(clip,{sample:false});
        firstFrame=transpose(finite(latent.data),[1,1,height/8,width/8,16],true).data;
        report.encoder={shape:latent.shape,maxSubmitWallMs:codec.maxSubmitWallMs};
      } finally {codec.destroy();}
    }
    const positive=await lite.encode(prompt), unconditional=pi?undefined:await lite.encode(negativePrompt);
    const {text,pooled,attentionMask,...details}=positive;
    report.text={...details,maxComputeSubmitMs:ctx.maxComputeSubmitMs??0,
      quantizeMs:lite.stats.quantizeMs,maxQuantizeSubmitMs:lite.stats.maxQuantizeSubmitMs,passes:pi?1:2,peakBytes:ctx.peakBytes,maxBufferBytes:ctx.maxBufferBytes,pooled:[1,pooled.length],ms:now()-start,maxSubmitWallMs:ctx.maxSubmitWallMs};
    progress(JSON.stringify(report.text));
    ctx.maxComputeSubmitMs=ctx.maxSubmitWallMs=0;
    lite.stats.maxQuantizeSubmitMs=lite.stats.quantizeMs=0;
    ctx.peakBytes=ctx.maxBufferBytes=0;
    const loadStart=now(),before=lite.stats.quantized;
    const model={config,adapter,text,pooled,attentionMask,residency:{},weights:await lite.dit(),videoShape};
    report.cache={...lite.stats,quantized:lite.stats.quantized-before};
    report.loadMs=now()-loadStart;
    report.loadMaxSubmitWallMs=ctx.maxSubmitWallMs;
    ctx.maxSubmitWallMs=0;
    progress('DiT loaded '+report.loadMs.toFixed(1)+' ms');
    const samplingStart=now();
    let last=samplingStart;
    report.steps=[];
    const latents=await (pi?samplePiFlow:sampleBaseCFG)({...model,signal,firstFrame,unconditional,steps,guidance:cfgScale,
      video:gaussian(seed,videoShape.reduce((a,b)=>a*b)),audio:gaussian(audioSeed,audioLength*40),
      onBlock:i=>{
        progress('Step '+(report.steps.length+1)+' / '+report.settings.steps+' · Block '+i+' / '+config.numVisualBlocks);
      },
      async onStep({step,video,previewVideo,audio,time}) {
        signal?.throwIfAborted();
        finite(video);finite(audio);
        report.steps.push(now()-last);
        progress('Step '+step+' / '+report.settings.steps);
        const steps=report.settings.steps, elapsedMs=now()-samplingStart;
        const info={step,steps,video,audio,time,elapsedMs,etaMs:elapsedMs*(steps-step)/step};
        await onStep?.(info);
        signal?.throwIfAborted();
        if(onPreview) {
          const vis=previewVideo??video;
          const strip=sampleFilmstripLatents(vis,videoShape);
          let image;
          if(taehv&&display()==='taehv') {
            try {
              preview??=new TaehvDecoder({device,signal,workBudget:4e9,weights:await taehvWeights(taehv,signal)});
              const [, ,h,w]=videoShape;
              const start=strip[Math.floor(strip.length/2)].frame*h*w*16;
              const rgb=await preview.decode(transpose(vis.subarray(start,start+h*w*16),[1,1,h,w,16]));
              finite(rgb.data);
              if(String(rgb.shape)!==String([1,1,3,height,width])) throw Error('TAEHV shape');
              image=pixels(rgb,0,false);
              report.taehv={maxSubmitWallMs:preview.maxSubmitWallMs,submits:preview.gpu.flushes,peakBytes:preview.gpu.arena.peakBytes};
            } catch(error) {
              signal?.throwIfAborted();
              report.previewError=error.message;
              progress('TAEHV → Live RGB');
              taehv=null;
              preview?.destroy();
              preview=null;
            }
          }
          await onPreview({...info,strip,image});
        }
        last=now();
      }});
    signal?.throwIfAborted();
    if(onPreview && taehv && display()==='taehv') {
      try {
        progress('TAEHV clip preview…');
        preview??=new TaehvDecoder({device,signal,workBudget:4e9,weights:await taehvWeights(taehv,signal)});
        const rgb=await preview.decode(transpose(latents.video,videoShape));
        finite(rgb.data);
        if(String(rgb.shape)!==String([1,frames,3,height,width])) throw Error('TAEHV clip shape');
        const clipFrames=Array.from({length:frames},(_,i)=>pixels(rgb,i,false));
        const strip=sampleFilmstripLatents(latents.video,videoShape);
        const stripImages=strip.map(({frame})=>clipFrames[Math.min(frames-1,Math.round(frame*(frames-1)/Math.max(1,videoShape[1]-1)))]);
        report.taehv={maxSubmitWallMs:Math.max(report.taehv?.maxSubmitWallMs??0,preview.maxSubmitWallMs),
          peakBytes:Math.max(report.taehv?.peakBytes??0,preview.gpu.arena.peakBytes),clipFrames:frames};
        await onPreview({step:report.settings.steps,steps:report.settings.steps,strip,stripImages,
          image:clipFrames[Math.floor(frames/2)],clipFrames,etaMs:0});
      } catch(error) {
        signal?.throwIfAborted();
        report.previewError=error.message;
        progress('TAEHV → Live RGB');
      }
    }
    preview?.destroy();
    preview=null;
    report.samplingMaxSubmitWallMs=ctx.maxSubmitWallMs;
    report.ditMaxSubmitWallMs=Math.max(report.loadMaxSubmitWallMs,report.samplingMaxSubmitWallMs);
    report.samplingMs=now()-samplingStart;
    report.dit={residency:model.residency,peakBytes:ctx.peakBytes+(report.taehv?.peakBytes??0),maxBufferBytes:ctx.maxBufferBytes,substeps:latents.substeps,
      videoGrid:latents.videoGridShape,audioGrid:latents.audioGridShape};
    model.weights=null;
    if(train&&save) {save('video.bin',latents.video);save('audio.bin',latents.audio);}
    const media=await (await import('./real_decode.js')).decode(lite,latents,{progress,report,save,signal,largeTiles});
    if(train) await (await import('./real_train.js')).trainLite(lite,model,latents,{progress,report,save:save??(()=>{})});
    const stages=[report.text,report.dit,report.vae,report.audio_vae,report.vocoder,report.encoder,report.taehv];
    report.maxSubmitWallMs=Math.max(report.ditMaxSubmitWallMs,...stages.map(x=>x?.maxSubmitWallMs??0));
    report.peakBytes=Math.max(...stages.map(x=>x?.peakBytes??0));
    report.totalMs=now()-start;
    return {...media,latents:{video:latents.video,audio:latents.audio,videoShape,audioLength}};
  } finally {preview?.destroy();releaseRuntime(runtime);}
}
