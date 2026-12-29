// @ts-check
import {waitMedia} from './media_wait.js';
const rate = 44100, n = 2048, bins = 1025;
const clip = x => Math.max(-1, Math.min(1, x));

export function computeAudioLatentLength(numVideoFrames, fps = 24) {
  if (!Number.isSafeInteger(numVideoFrames) || numVideoFrames < 0 || !Number.isFinite(fps) || fps <= 0)
    throw RangeError('Invalid video duration');
  return Math.ceil(numVideoFrames / fps * rate / 1024);
}

export function computeAudioSampleLength(frames, fps = 24) {
  return 1024 * computeAudioLatentLength(frames, fps);
}

/** Row-major [nMels, 1 + floor(nFft/2)]. Slaney switches to log at 1 kHz. */
export function createSlaneyMelFilterbank({
  sampleRate=rate, nFft=n, nMels=128, fMin=0, fMax=sampleRate/2
}={}) {
  if (!Number.isSafeInteger(nFft) || nFft<2 || !Number.isSafeInteger(nMels) || nMels<1 ||
      !Number.isFinite(sampleRate) || !(0<=fMin && fMin<fMax && fMax<=sampleRate/2))
    throw RangeError('Invalid Slaney filterbank dimensions or frequency range');
  const width = 1 + Math.floor(nFft/2);
  const step = Math.log(6.4) / 27;
  const mel = f => f<1000 ? f*3/200 : 15+Math.log(f/1000)/step;
  const low = mel(fMin), high = mel(fMax);
  const edges = Array.from({length:nMels+2}, (_, i) => {
    const m = low+i*(high-low)/(nMels+1);
    return m < 15 ? m * 200 / 3 : 1000 * Math.exp(step * (m - 15));
  });
  const bank = new Float32Array(nMels * width);
  for (let i=0; i<nMels; ++i) {
    const [a,b,c] = edges.slice(i,i+3);
    for (let j=Math.ceil(a*nFft/sampleRate); j<width && j*sampleRate/nFft<c; ++j) {
      const f = j*sampleRate/nFft;
      bank[i*width+j] = Math.fround(Math.max(0,Math.min((f-a)/(b-a),(c-f)/(c-b)))) * 2/(c-a);
    }
  }
  return bank;
}

export { createSlaneyMelFilterbank as buildSlaneyMelFilterbank };

const cos = Float64Array.from({length:n}, (_,i)=>Math.cos(2*Math.PI*i/n));
const sin = Float64Array.from({length:n}, (_,i)=>-Math.sin(2*Math.PI*i/n));
const reverse = new Uint16Array(n);
for (let i=1;i<n;i++) reverse[i] = (reverse[i>>1]>>1) | ((i&1)<<10);

function fft(re, im) {
  for (let h=1; h<n; h*=2) {
    for (let base=0; base<n; base+=2*h) {
      for (let i=base; i<base+h; i++) {
        const j=i+h, k=(i-base)*n/(2*h);
        const r=re[j]*cos[k]-im[j]*sin[k], v=re[j]*sin[k]+im[j]*cos[k];
        re[j]=re[i]-r; im[j]=im[i]-v;
        re[i]+=r; im[i]+=v;
      }
    }
  }
}

/** Defaults to raw log-mel for MMAudioVAE.encode. With stats use encode(...,{normalize:false}). */
export function computeSlaneyLogMel(waveform, {
  sampleRate=rate, normalize=false, mean=normalize?DATA_MEAN_128D:0, std=normalize?DATA_STD_128D:1
}={}) {
  if (sampleRate!==rate || waveform.length<=768) throw RangeError('Expected 44.1 kHz mono, >768 samples');
  const means=typeof mean==='number'?new Float64Array(128).fill(mean):mean;
  const deviations=typeof std==='number'?new Float64Array(128).fill(std):std;
  if (means.length!==128 || deviations.length!==128 || !means.every(Number.isFinite) ||
      !deviations.every(v=>Number.isFinite(v)&&v>0)) throw RangeError('Invalid mel statistics');
  const T=Math.floor(waveform.length/512), data=new Float32Array(128*T);
  const bank=createSlaneyMelFilterbank(), re=new Float64Array(n), im=new Float64Array(n);
  const bands=Array.from({length:128}, (_,i)=>{
    const row=bank.subarray(i*bins,(i+1)*bins);
    return [row.findIndex(x=>x>0),row.findLastIndex(x=>x>0)];
  });
  for (let t=0;t<T;t++) {
    im.fill(0);
    for (let j=0;j<n;j++) {
      const k=Math.abs(t*512+j-768);
      re[reverse[j]]=clip(waveform[k<waveform.length?k:2*waveform.length-2-k])*(0.5-0.5*cos[j]);
    }
    fft(re,im);
    for (let i=0;i<bins;i++) re[i]=Math.sqrt(re[i]*re[i]+im[i]*im[i]+1e-9);
    for (let m=0;m<128;m++) {
      let sum=0;
      const [first,last]=bands[m];
      for (let j=first;j<=last;j++) sum+=bank[m*bins+j]*re[j];
      data[m*T+t]=(Math.log(Math.max(1e-5,sum))-means[m])/deviations[m];
    }
  }
  return {shape:[128,T],data};
}

function validatePcm(samples, sampleRate, channels) {
  if (![1,2].includes(channels) || samples.length%channels ||
      !Number.isSafeInteger(sampleRate) || sampleRate<=0 || sampleRate*channels*2>0xffffffff)
    throw RangeError('Expected interleaved mono or stereo PCM');
}

export function encodeWav44k(samples, {sampleRate=rate,channels=1}={}) {
  validatePcm(samples,sampleRate,channels);
  if (samples.length*2+36>0xffffffff) throw RangeError('WAV format');
  const bytes=new Uint8Array(44+2*samples.length), v=new DataView(bytes.buffer);
  v.setUint32(0,0x52494646);
  v.setUint32(4,bytes.length-8,true);
  v.setUint32(8,0x57415645);
  v.setUint32(12,0x666d7420);
  v.setUint32(16,16,true);
  v.setUint16(20,1,true);
  v.setUint16(22,channels,true);
  v.setUint32(24,sampleRate,true);
  v.setUint32(28,sampleRate*channels*2,true);
  v.setUint16(32,channels*2,true);
  v.setUint16(34,16,true);
  v.setUint32(36,0x64617461);
  v.setUint32(40,samples.length*2,true);
  for (let i=0;i<samples.length;i++)
    v.setInt16(44+2*i,Math.min(32767,Math.round(32768*clip(samples[i]))),true);
  return bytes;
}

export function decodeWav(buffer) {
  const v=ArrayBuffer.isView(buffer)?new DataView(buffer.buffer,buffer.byteOffset,buffer.byteLength):new DataView(buffer);
  const end=v.getUint32(4,true)+8;
  if (v.getUint32(0)!==0x52494646 || v.getUint32(8)!==0x57415645 || end>v.byteLength)
    throw Error('Invalid RIFF/WAVE');
  let channels=0,sampleRate=0;
  for (let i=12;i+8<=end;) {
    const id=v.getUint32(i), size=v.getUint32(i+4,true);
    i+=8;
    if (i+size>end) throw Error('Truncated WAV chunk');
    if (id===0x666d7420) {
      if (size<16 || v.getUint16(i,true)!==1 || v.getUint16(i+14,true)!==16)
        throw Error('Expected PCM16');
      channels=v.getUint16(i+2,true);
      sampleRate=v.getUint32(i+4,true);
      if (v.getUint16(i+12,true)!==2*channels || v.getUint32(i+8,true)!==2*channels*sampleRate)
        throw Error('Invalid WAV block alignment or byte rate');
    }
    if (id===0x64617461 && channels && size%(2*channels)===0) {
      const samples=Float32Array.from({length:size/2},(_,j)=>v.getInt16(i+2*j,true)/32768);
      validatePcm(samples,sampleRate,channels);
      return {sampleRate,channels,data:samples,samples};
    }
    i+=size+(size&1);
  }
  throw Error('Missing or incomplete PCM16 data');
}

export function createAudioBuffer(context, samples, {sampleRate=rate,channels=1}={}) {
  validatePcm(samples,sampleRate,channels);
  const buffer=context.createBuffer(channels,samples.length/channels,sampleRate);
  for (let c=0;c<channels;c++) {
    const plane=buffer.getChannelData(c);
    for (let i=0;i<plane.length;i++) plane[i]=samples[i*channels+c];
  }
  return buffer;
}

export function playPcm44k(context, samples, options={}) {
  const source=context.createBufferSource();
  source.buffer=createAudioBuffer(context,samples,options);
  source.connect(context.destination);
  source.start();
  return source;
}

/** Opus for muxWebM. Packet timestamps and track duration are microseconds. */
export async function encodeOpusAudioTrack(samples, {sampleRate=rate,channels=1,bitrate=96000,signal}={}) {
  validatePcm(samples,sampleRate,channels);
  const length=Math.ceil(samples.length/channels*48000/sampleRate);
  const context=new OfflineAudioContext(channels,length,48000);
  playPcm44k(context,samples,{sampleRate,channels});
  const pcm=await waitMedia(context.startRendering(),signal);
  const packets=[];
  let description, failure, origin;
  const encoder=new AudioEncoder({
    output(chunk,metadata) {
      description ??= metadata?.decoderConfig?.description;
      origin ??= chunk.timestamp;
      const data=new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      packets.push({data,timestamp:chunk.timestamp-origin});
    },
    error(e) { failure=e; }
  });
  try {
    encoder.configure({codec:'opus',sampleRate:48000,numberOfChannels:channels,bitrate,
      opus:{frameDuration:20000}});
    for (let i=0;i<length;i+=960) {
      signal?.throwIfAborted();
      const count=Math.min(length-i,960), data=new Float32Array(count*channels);
      for (let c=0;c<channels;c++) pcm.copyFromChannel(data.subarray(c*count,(c+1)*count),c,i);
      const frame=new AudioData({format:'f32-planar',sampleRate:48000,numberOfChannels:channels,
        numberOfFrames:count,timestamp:Math.round(i*1e6/48000),data});
      try { encoder.encode(frame); } finally { frame.close(); }
    }
    await waitMedia(encoder.flush(),signal);
    if (failure || !description || !packets.length) throw failure??Error('Missing Opus track');
    // WebM CodecDelay removes the Opus pre-skip. Trim only the trailing part
    // of the last 20 ms packet, preserving the original PCM duration.
    const head=new Uint8Array(description);
    const padding=packets.length*960-(head[10]+256*head[11])-length;
    if (padding>0) packets.at(-1).discardPaddingNs=Math.round(padding*1e9/48000);
    return {channels,description,packets,duration:Math.round(samples.length/channels*1e6/sampleRate)};
  } finally { if (encoder.state!=='closed') encoder.close(); }
}

export { encodeOpusAudioTrack as encodeOpusTrack };

// Mean and standard deviation by mel band from MMAudio VAE (44 kHz).
export const DATA_MEAN_128D = new Float32Array([
  -3.3462, -2.6723, -2.4893, -2.3143, -2.2664, -2.3317, -2.1802, -2.4006,
  -2.2357, -2.4597, -2.3717, -2.4690, -2.5142, -2.4919, -2.6610, -2.5047,
  -2.7483, -2.5926, -2.7462, -2.7033, -2.7386, -2.8112, -2.7502, -2.9594,
  -2.7473, -3.0035, -2.8891, -2.9922, -2.9856, -3.0157, -3.1191, -2.9893,
  -3.1718, -3.0745, -3.1879, -3.2310, -3.1424, -3.2296, -3.2791, -3.2782,
  -3.2756, -3.3134, -3.3509, -3.3750, -3.3951, -3.3698, -3.4505, -3.4509,
  -3.5089, -3.4647, -3.5536, -3.5788, -3.5867, -3.6036, -3.6400, -3.6747,
  -3.7072, -3.7279, -3.7283, -3.7795, -3.8259, -3.8447, -3.8663, -3.9182,
  -3.9605, -3.9861, -4.0105, -4.0373, -4.0762, -4.1121, -4.1488, -4.1874,
  -4.2461, -4.3170, -4.3639, -4.4452, -4.5282, -4.6297, -4.7019, -4.7960,
  -4.8700, -4.9507, -5.0303, -5.0866, -5.1634, -5.2342, -5.3242, -5.4053,
  -5.4927, -5.5712, -5.6464, -5.7052, -5.7619, -5.8410, -5.9188, -6.0103,
  -6.0955, -6.1673, -6.2362, -6.3120, -6.3926, -6.4797, -6.5565, -6.6511,
  -6.8130, -6.9961, -7.1275, -7.2457, -7.3576, -7.4663, -7.6136, -7.7469,
  -7.8815, -8.0132, -8.1515, -8.3071, -8.4722, -8.7418, -9.3975, -9.6628,
  -9.7671, -9.8863, -9.9992, -10.0860, -10.1709, -10.5418, -11.2795, -11.3861,
]);
export const DATA_STD_128D = new Float32Array([
  2.3804, 2.4368, 2.3772, 2.3145, 2.2803, 2.2510, 2.2316, 2.2083,
  2.1996, 2.1835, 2.1769, 2.1659, 2.1631, 2.1618, 2.1540, 2.1606,
  2.1571, 2.1567, 2.1612, 2.1579, 2.1679, 2.1683, 2.1634, 2.1557,
  2.1668, 2.1518, 2.1415, 2.1449, 2.1406, 2.1350, 2.1313, 2.1415,
  2.1281, 2.1352, 2.1219, 2.1182, 2.1327, 2.1195, 2.1137, 2.1080,
  2.1179, 2.1036, 2.1087, 2.1036, 2.1015, 2.1068, 2.0975, 2.0991,
  2.0902, 2.1015, 2.0857, 2.0920, 2.0893, 2.0897, 2.0910, 2.0881,
  2.0925, 2.0873, 2.0960, 2.0900, 2.0957, 2.0958, 2.0978, 2.0936,
  2.0886, 2.0905, 2.0845, 2.0855, 2.0796, 2.0840, 2.0813, 2.0817,
  2.0838, 2.0840, 2.0917, 2.1061, 2.1431, 2.1976, 2.2482, 2.3055,
  2.3700, 2.4088, 2.4372, 2.4609, 2.4731, 2.4847, 2.5072, 2.5451,
  2.5772, 2.6147, 2.6529, 2.6596, 2.6645, 2.6726, 2.6803, 2.6812,
  2.6899, 2.6916, 2.6931, 2.6998, 2.7062, 2.7262, 2.7222, 2.7158,
  2.7041, 2.7485, 2.7491, 2.7451, 2.7485, 2.7233, 2.7297, 2.7233,
  2.7145, 2.6958, 2.6788, 2.6439, 2.6007, 2.4786, 2.2469, 2.1877,
  2.1392, 2.0717, 2.0107, 1.9676, 1.9140, 1.7102, 0.9101, 0.7164,
]);
