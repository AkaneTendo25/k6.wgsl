// @ts-check
import { decodeMp4Frames, muxWebM } from '../io/video_io.js';
import { computeAudioSampleLength, computeSlaneyLogMel, encodeOpusAudioTrack } from '../io/audio_io.js';
import { streamSafetensorsTensors } from '../io/safetensors.js';

import {waitMedia} from '../io/media_wait.js';

export const fps=24;

export function finite(data) {
  if (!data.every(Number.isFinite)) throw Error('Nonfinite model output');
  return data;
}

// Convert DiT BTHWC to codec BTCHW, or back. Studio processes one clip.
export function transpose(data,[,t,h,w,c],inverse=false) {
  if(![t,h,w,c].every(x=>Number.isSafeInteger(x)&&x>0)||data.length!==t*h*w*c)
    throw RangeError('Invalid clip shape');
  const out=new Float32Array(data.length);
  const size=h*w;
  for(let base=0;base<data.length;base+=size*c) {
    for(let k=0;k<c;k++) {
      const row=base+k*size;
      if(inverse) for(let j=0;j<size;j++) out[base+k+j*c]=data[row+j];
      else for(let j=0;j<size;j++) out[row+j]=data[base+k+j*c];
    }
  }
  return {data:out,shape:[1,t,c,h,w]};
}

export function pixels({data,shape:[,,,h,w]},frame,hq) {
  const image=new ImageData(w,h), size=h*w;
  const rgba=image.data, scale=hq?127.5:255, bias=hq?1:0;
  for(let i=3*frame*size,j=0;j<rgba.length;i++,j+=4) {
    rgba[j]=(data[i]+bias)*scale;
    rgba[j+1]=(data[i+size]+bias)*scale;
    rgba[j+2]=(data[i+2*size]+bias)*scale;
    rgba[j+3]=255;
  }
  return image;
}

export async function render(rgb,pcm,hq,count,signal) {
  const [,,,height,width]=rgb.shape;
  const frames={length:count,makeFrame(i,init) {
    const data=pixels(rgb,i,hq).data;
    return new VideoFrame(data,{...init,format:'RGBA',codedWidth:width,codedHeight:height,
      transfer:[data.buffer]});
  }};
  return muxWebM({frames,width,height,fps,signal,audioTrack:pcm&&await encodeOpusAudioTrack(pcm,{signal})});
}

export async function inputClip(blob,width,height,still=false,signal) {
  signal?.throwIfAborted();
  const frames=still?[await createImageBitmap(blob)]:await decodeMp4Frames(blob,{maxDurationUs:1e6,signal});
  try {
    signal?.throwIfAborted();
    if (!frames.length) throw Error('Empty clip');
    const sampled=[frames[0]], t0=frames[0].timestamp??0, last=frames.at(-1);
    const end=last.timestamp+(last.duration||1);
    for (let i=1,j=0;!still && i<17;i++) {
      const target=t0+Math.round(i*1e6/fps);
      if (target>=end) break;
      while (j+1<frames.length && target-frames[j].timestamp>frames[j+1].timestamp-target) j++;
      sampled.push(frames[j]);
    }
    const t=still?1:1+4*Math.floor((sampled.length-1)/4), size=width*height;
    const data=new Float32Array(size*t*3);
    const ctx=new OffscreenCanvas(width,height).getContext('2d',{willReadFrequently:true});
    for (let i=0;i<t;i++) {
      const sw=sampled[i].displayWidth??sampled[i].width, sh=sampled[i].displayHeight??sampled[i].height;
      if (sw>0 && sh>0) {
        const s=Math.max(width/sw,height/sh), cw=width/s, ch=height/s;
        ctx.drawImage(sampled[i],(sw-cw)/2,(sh-ch)/2,cw,ch,0,0,width,height);
      } else {
        ctx.drawImage(sampled[i],0,0,width,height);
      }
      const rgba=ctx.getImageData(0,0,width,height).data;
      for (let j=0;j<size;j++) for (let c=0;c<3;c++)
        data[(3*i+c)*size+j]=rgba[4*j+c]/127.5-1;
    }
    return {shape:[1,t,3,height,width],data};
  } finally { frames.forEach(f=>f.close()); }
}

export async function inputMel(blob,frames,signal) {
  const pcm=new Float32Array(computeAudioSampleLength(frames,fps));
  const ctx=new OfflineAudioContext(1,pcm.length,44100);
  const buffer=await waitMedia(ctx.decodeAudioData(await blob.arrayBuffer()),signal);
  for (let c=0;c<buffer.numberOfChannels;c++) {
    const channel=buffer.getChannelData(c);
    for (let j=0;j<Math.min(pcm.length,channel.length);j++) pcm[j]+=channel[j]/buffer.numberOfChannels;
  }
  return computeSlaneyLogMel(pcm);
}

// .k6cache stores scaled latents as safetensors video [1,T,H,W,16]
// and optional audio [1,L,40], in DiT layout.
export async function cachedClip(blob,av) {
  const result={};
  await streamSafetensorsTensors(blob,({name,data,shape,byteOffset})=>{
    if (name!=='video' && name!=='audio') return;
    if (byteOffset || shape[0]!==1 || !shape.every(x=>x>0) ||
        (name==='video' ? shape.length!==5 || shape[4]!==16 || shape[2]%2 || shape[3]%2
          : shape.length!==3 || shape[2]!==40)) throw Error('Invalid cached latent shape');
    if (name==='video') result.videoShape=shape;
    if (av || name==='video') result[name]=finite(data);
  });
  if (!result.video || av&&!result.audio) throw Error('Missing clip latents');
  return result;
}
