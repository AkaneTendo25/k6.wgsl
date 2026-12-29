// @ts-check
import {trainLoRASteps} from '../dit/trainer.js';
import {LoraAdapter} from '../dit/lora.js';
import {HunyuanVae3D} from '../vae/hunyuan_vae3d.js';
import {MMAudioVAE} from '../vae/mmaudio_vae.js';
import {openLite} from '../io/real_loader.js';
import {getRuntime,releaseRuntime} from '../webgpu/ops.js';
import {decodeTiles} from './real_decode.js';
import {cachedClip,finite,inputClip,inputMel,transpose} from './media.js';

function centerCropLatent(latents, maxSide=32) {
  const [,t,h,w]=latents.videoShape;
  const ch=Math.min(h,maxSide), cw=Math.min(w,maxSide);
  if (t===1 && ch===h && cw===w) return {videoShape:latents.videoShape,video:latents.video,audio:latents.audio};
  const y0=(h-ch)>>1, x0=(w-cw)>>1;
  const video=new Float32Array(t*ch*cw*16);
  for(let f=0;f<t;f++) {
    for(let y=0;y<ch;y++) {
      const src=((f*h+y+y0)*w+x0)*16;
      const dst=((f*ch+y)*cw)*16;
      video.set(latents.video.subarray(src,src+cw*16),dst);
    }
  }
  return {videoShape:[1,t,ch,cw,16],video,audio:latents.audio};
}

export async function trainLite(lite,model,latents,{progress,report,save}) {
  const started=performance.now(), runtime=await getRuntime();
  runtime.workBudget=128e6;
  runtime.recoveryLimit=256e6;
  runtime.maxSubmitWallMs=0;
  const before={...lite.stats};
  const weights=await lite.dit();
  if(lite.stats.quantized!==before.quantized||lite.stats.hits-before.hits!==922) throw Error('DiT cache miss');
  const crop=centerCropLatent({...latents,videoShape:[1,1,latents.videoShape[2],latents.videoShape[3],16]},8);
  const adapter=new LoraAdapter(model.config,{rank:8});
  const stats=report.training={loss:[],gradientMax:[],cacheHits:lite.stats.hits-before.hits,loadMs:performance.now()-started};
  await trainLoRASteps({...model,weights,adapter,videoShape:crop.videoShape,video:crop.video,
    audio:crop.audio,steps:20,lr:0.00005,overfit:true,sigma:0.5,
    onStep({step,loss}) {
      let peak=0;
      for(const m of adapter.modules.values()) {
        if(m.frozen) continue;
        for(const g of [m.dA,m.dB]) for(const v of finite(g)) peak=Math.max(peak,Math.abs(v));
      }
      if(!peak) throw Error('Zero gradients');
      stats.loss.push(loss);
      stats.gradientMax.push(peak);
      stats.maxSubmitWallMs=runtime.maxSubmitWallMs;
      stats.ms=performance.now()-started;
      progress('LoRA '+step+' '+loss+' peak '+peak);
    }});
  save('real_k6lite_lora.safetensors',adapter.exportSafetensors());
  if(!(stats.loss.at(-1)<stats.loss[0])) throw Error('Loss did not decrease');
}

export async function trainLiteStudio(files,{
  mode='av',caption='',rank=8,alpha=rank,lr=0.00005,steps=20,seed=42,
  precision,mp4Blob,imageBlob,cacheBlob,lastLatents,dataset,
  width,height,maxLatentSide=32,overfit=false,sigma,
  signal,progress=()=>{},onStep,
}={}) {
  if(!['av','video'].includes(mode)||!Number.isInteger(steps)||steps<1||!(lr>0)||!Number.isInteger(rank)||rank<1)
    throw Error('Invalid LoRA training settings');
  const runtime=getRuntime(), ctx=await runtime;
  const prevBudget=ctx.workBudget, prevRecovery=ctx.recoveryLimit;
  try {
    signal?.throwIfAborted();
    ctx.maxSubmitWallMs=0;
    ctx.workBudget=2e9;
    ctx.recoveryLimit=2e9;
    const lite=await openLite(files,progress,precision,signal);
    const {device}=lite;
    if(lite.config.piFlow)
      throw Error('LoRA training requires the K6Lite Base (pretrain-5s) transformer; trained LoRAs work for both Base and PiFlow inference');
    const stillOnly=!!imageBlob||(dataset?.length&&dataset.every(d=>d.still!==false&&!d.audio));
    const hasDatasetVideo=Boolean(dataset?.length&&dataset.some(d=>d.still===false));
    const tw=width??256, th=height??(hasDatasetVideo?160:256);
    const av=stillOnly?false:mode==='av';
    const config=lite.config;
    const dummyAudio=videoShape=>{
      if(!config.isMultimodal) return undefined;
      const frames=(videoShape[1]-1)*4+1;
      return new Float32Array(Math.ceil(frames*44100/(24*1024))*40);
    };
    const encodeOneImageOrMp4=async(blob,still,vae)=>{
      const input=await inputClip(blob,tw,th,still,signal);
      const frames=input.shape[1];
      const {latent}=await vae.encode(input,{sample:false});
      const vShape=[1,latent.shape[1],latent.shape[3],latent.shape[4],16];
      const videoLatent={videoShape:vShape,video:transpose(finite(latent.data),vShape,true).data};
      return {clip:centerCropLatent(videoLatent,maxLatentSide),frames};
    };
    let examples;
    if(dataset?.length) {
      progress('Encoding dataset ('+dataset.length+(hasDatasetVideo?' clips)':' items)'));
      const vae=new HunyuanVae3D({device,weights:await lite.codec('vae',{encodeOnly:true}),
        encodeOnly:true,signal,...decodeTiles(device,{frames:hasDatasetVideo?17:1,height:th,width:tw})});
      const encodedClips=[];
      try {
        for(const [i,item] of dataset.entries()) {
          progress('Video encoder · item '+(i+1)+' / '+dataset.length);
          const {clip,frames}=await encodeOneImageOrMp4(item.blob,item.still!==false,vae);
          encodedClips.push({clip,frames,blob:item.blob,still:item.still!==false,caption:item.caption??caption});
        }
      } finally {vae.destroy();}
      let audioCodec=null;
      try {
        if(av&&hasDatasetVideo) {
          audioCodec=new MMAudioVAE({device,weights:await lite.codec('audio_vae',{encodeOnly:true}),
            encodeOnly:true,signal,scalingFactor:config.audioScalingFactor});
        }
        for(const entry of encodedClips) {
          if(audioCodec&&!entry.still) {
            const mel=await inputMel(entry.blob,entry.frames,signal).catch(()=>null);
            if(mel) entry.clip.audio=finite((await audioCodec.encode(mel)).data);
          }
        }
      } finally {audioCodec?.destroy();}
      examples=[];
      for(const [i,{clip,caption:cap}] of encodedClips.entries()) {
        progress('Text encoder · item '+(i+1)+' / '+encodedClips.length);
        const cond=await lite.encode(cap||'Cinematic motion scene');
        signal?.throwIfAborted();
        examples.push({
          videoShape:clip.videoShape,video:clip.video,audio:clip.audio??dummyAudio(clip.videoShape),
          text:cond.text,pooled:cond.pooled,attentionMask:cond.attentionMask,
        });
      }
    } else {
      const condition=await lite.encode(caption||'Cinematic motion scene');
      signal?.throwIfAborted();
      let clip;
      if(cacheBlob) {
        progress('Loading .k6cache latents');
        clip=await cachedClip(cacheBlob,av);
      } else if(imageBlob) {
        progress('Video encoder · image');
        const vae=new HunyuanVae3D({device,weights:await lite.codec('vae',{encodeOnly:true}),
          encodeOnly:true,signal,...decodeTiles(device,{frames:1,height:th,width:tw})});
        try {
          ({clip}=await encodeOneImageOrMp4(imageBlob,true,vae));
        } finally {vae.destroy();}
      } else if(mp4Blob) {
        progress('Video encoder · MP4');
        const input=await inputClip(mp4Blob,tw,th,false,signal);
        const frames=input.shape[1];
        const vae=new HunyuanVae3D({device,weights:await lite.codec('vae',{encodeOnly:true}),
          encodeOnly:true,signal,...decodeTiles(device,{frames,height:th,width:tw})});
        let videoLatent;
        try {
          const {latent}=await vae.encode(input,{sample:false});
          const vShape=[1,latent.shape[1],latent.shape[3],latent.shape[4],16];
          videoLatent={videoShape:vShape,video:transpose(finite(latent.data),vShape,true).data};
        } finally {vae.destroy();}
        clip=centerCropLatent(videoLatent,maxLatentSide);
        if(av) {
          progress('MMAudio encoder · MP4');
          const mel=await inputMel(mp4Blob,frames,signal).catch(()=>{
            signal?.throwIfAborted();
            throw Error('MP4 has no decodable audio track. Switch to Video-Only mode.');
          });
          signal?.throwIfAborted();
          const audioCodec=new MMAudioVAE({device,weights:await lite.codec('audio_vae',{encodeOnly:true}),
            encodeOnly:true,signal,scalingFactor:config.audioScalingFactor});
          try {
            clip.audio=finite((await audioCodec.encode(mel)).data);
          } finally {audioCodec.destroy();}
        }
      } else if(lastLatents?.video) {
        progress('Preparing last real clip latents');
        clip=centerCropLatent(lastLatents,maxLatentSide);
        if(av&&!clip.audio) throw Error('Last clip has no audio latent. Switch to Video-Only mode.');
        if(!av) clip.audio=undefined;
      } else {
        throw Error('Generate a real clip first or select a local .mp4, image, or .k6cache file');
      }
      examples=[{
        videoShape:clip.videoShape,video:clip.video,audio:av?clip.audio:dummyAudio(clip.videoShape),
        text:condition.text,pooled:condition.pooled,attentionMask:condition.attentionMask,
      }];
    }
    signal?.throwIfAborted();
    progress('Loading K6Lite Base DiT weights');
    const weights=await lite.dit();
    signal?.throwIfAborted();
    const adapter=new LoraAdapter(config,{rank,alpha,videoOnly:!av});
    const first=examples[0];
    const result=await trainLoRASteps({
      config,weights,adapter,
      text:first.text,pooled:first.pooled,attentionMask:first.attentionMask,
      videoShape:first.videoShape,video:first.video,audio:first.audio,
      audioLoss:av,
      examples:examples.length>1?examples:undefined,
      steps,lr,seed,overfit,sigma,signal,
      onStep:async info=>{
        progress('LoRA '+info.step+' / '+steps+' · loss '+info.loss.toFixed(4));
        await onStep?.(info);
      },
    });
    return {losses:result.losses,adapter,av,maxSubmitWallMs:ctx.maxSubmitWallMs};
  } finally {
    ctx.workBudget=prevBudget;
    ctx.recoveryLimit=prevRecovery;
    releaseRuntime(runtime);
  }
}
