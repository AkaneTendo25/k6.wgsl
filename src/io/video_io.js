// @ts-check
import {waitMedia} from './media_wait.js';
// Offline WebCodecs I/O. Callers own input and returned VideoFrames.
const bytes=(...v)=>Uint8Array.of(...v);
const text=s=>new TextEncoder().encode(s);
function concat(...parts) {
  const out=new Uint8Array(parts.reduce((n,a)=>n+a.length,0));
  let pos=0;
  for (const a of parts) { out.set(a,pos); pos+=a.length; }
  return out;
}
const u16=n=>bytes(n>>>8,n);
const u32=n=>bytes(n>>>24,n>>>16,n>>>8,n);
const zeros=n=>new Uint8Array(n);

async function encode({frames,fps,width,height,signal},codec) {
  if (!frames.length || !(fps>0 && fps<=1000) || !width || !height) throw RangeError('Video parameters');
  const chunks=[];
  let description, failure;
  const encoder=new VideoEncoder({
    output(chunk,meta) {
      const data=zeros(chunk.byteLength);
      chunk.copyTo(data);
      if (meta?.decoderConfig?.description) description=new Uint8Array(meta.decoderConfig.description);
      chunks.push({data,key:chunk.type==='key',timestamp:chunk.timestamp});
    },
    error(e) { failure=e; }
  });
  const avc=codec.startsWith('avc1');
  try {
    encoder.configure({codec,width,height,framerate:fps,bitrate:Math.max(250000,width*height*fps*.2),
      latencyMode:'realtime',...(avc?{avc:{format:'avc'}}:{})});
    for (let i=0;i<frames.length;i++) {
      signal?.throwIfAborted();
      const init={timestamp:Math.round(i*1e6/fps),duration:Math.round(1e6/fps)};
      const frame=frames.makeFrame?frames.makeFrame(i,init):new VideoFrame(frames[i],init);
      try { encoder.encode(frame,{keyFrame:i%Math.max(1,Math.round(2*fps))===0}); }
      finally { frame.close(); }
      if (encoder.encodeQueueSize>8) await waitMedia(encoder.flush(),signal);
    }
    await waitMedia(encoder.flush(),signal);
    if (failure) throw failure;
    if (chunks.length!==frames.length) throw Error('Encoder dropped frames');
    return {chunks,description};
  } finally { if (encoder.state!=='closed') encoder.close(); }
}

function box(id,...parts) {
  return concat(u32(8+parts.reduce((n,a)=>n+a.length,0)),text(id),...parts);
}
const full=(id,...parts)=>box(id,u32(0),...parts);
const matrix=concat(u32(65536),zeros(12),u32(65536),zeros(12),u32(1<<30));

/** Single AVC track, constant frame rate, one chunk, no B frames. */
export async function muxMp4(options) {
  const {fps,width,height}=options;
  const {chunks,description}=await encode(options,'avc1.42001E');
  if (!description) throw Error('Missing avcC');
  const n=chunks.length, delta=Math.round(1e6/fps), duration=n*delta;
  const ftyp=box('ftyp',text('isom'),u32(512),text('isomiso2avc1mp41'));
  const entry=box('avc1',zeros(6),u16(1),zeros(16),u16(width),u16(height),
    u32(72<<16),u32(72<<16),zeros(4),u16(1),zeros(32),u16(24),u16(65535),box('avcC',description));
  const keys=chunks.flatMap((c,i)=>c.key?[u32(i+1)]:[]);
  const stbl=box('stbl',full('stsd',u32(1),entry),full('stts',u32(1),u32(n),u32(delta)),
    full('stsc',u32(1),u32(1),u32(n),u32(1)),
    full('stsz',u32(0),u32(n),...chunks.map(c=>u32(c.data.length))),
    full('stco',u32(1),u32(ftyp.length+8)),full('stss',u32(keys.length),...keys));
  const minf=box('minf',box('vmhd',u32(1),zeros(8)),
    box('dinf',full('dref',u32(1),box('url ',u32(1)))),stbl);
  const timing=concat(zeros(8),u32(1e6),u32(duration));
  const mdia=box('mdia',full('mdhd',timing,u16(0x55c4),u16(0)),
    full('hdlr',zeros(4),text('vide'),zeros(12),text('Video\0')),minf);
  const trak=box('trak',box('tkhd',u32(7),zeros(8),u32(1),zeros(4),u32(duration),
    zeros(16),matrix,u32(width<<16),u32(height<<16)),mdia);
  const moov=box('moov',full('mvhd',timing,u32(65536),u16(256),zeros(10),matrix,zeros(24),u32(2)),trak);
  const size=chunks.reduce((s,c)=>s+c.data.length,8);
  return new Blob([ftyp,u32(size),text('mdat'),...chunks.map(c=>c.data),moov],{type:'video/mp4'});
}

function demux(buffer) {
  const view=new DataView(buffer), data=new Uint8Array(buffer);
  const read=i=>view.getUint32(i);
  const wide=i=>Number(view.getBigUint64(i));
  const tag=i=>String.fromCharCode(...data.subarray(i,i+4));
  function boxes({start=0,end=data.length}={},skip=0) {
    const list=[];
    for (let i=start+skip;i+8<=end;) {
      const size=read(i), len=size===1?wide(i+8):size||end-i, header=size===1?16:8;
      if (len<header || i+len>end) throw Error('Invalid MP4 box');
      list.push({type:tag(i+4),start:i+header,end:i+len});
      i+=len;
    }
    return list;
  }
  function child(parent,type) {
    const found=boxes(parent).find(b=>b.type===type);
    if (!found) throw Error('Missing '+type);
    return found;
  }
  const moov=child(undefined,'moov');
  const mdia=boxes(moov).filter(b=>b.type==='trak').map(b=>child(b,'mdia'))
    .find(m=>tag(child(m,'hdlr').start+8)==='vide');
  if (!mdia) throw Error('Missing video track');
  const mdhd=child(mdia,'mdhd').start;
  const scale=read(mdhd+(data[mdhd]?20:12));
  const stbl=child(child(mdia,'minf'),'stbl');
  const table=Object.fromEntries(boxes(stbl).map(b=>[b.type,b]));
  const [entry]=boxes(table.stsd,8);
  const config={codedWidth:view.getUint16(entry.start+24),codedHeight:view.getUint16(entry.start+26)};
  const ext=boxes(entry,78);
  const avc=ext.find(b=>b.type==='avcC'), vp=ext.find(b=>b.type==='vpcC');
  if (avc) {
    config.description=data.slice(avc.start,avc.end);
    config.codec='avc1.'+config.description.slice(1,4).toHex();
  } else if (vp) {
    config.codec=entry.type==='vp08'?'vp8':'vp09.'+
      [data[vp.start+4],data[vp.start+5],data[vp.start+6]>>4].map(v=>String(v).padStart(2,'0')).join('.');
  } else throw Error('Unsupported video codec');
  const sz=table.stsz.start, fixed=read(sz+4), n=read(sz+8);
  if (!scale || !n || n>data.length || (!fixed && sz+12+n*4>table.stsz.end)) throw Error('Unsupported sample table');
  function rows(box,stride) {
    const count=read(box.start+4);
    if (box.start+8+count*stride>box.end) throw Error('Truncated sample table');
    return Array.from({length:count},(_,i)=>box.start+8+i*stride);
  }
  function timing(box) {
    const out=[];
    for (const pos of rows(box,8)) {
      const count=read(pos);
      if (out.length+count>n) throw Error('Sample timing overflow');
      const value=data[box.start]?view.getInt32(pos+4):read(pos+4);
      for (let i=0;i<count;i++) out.push(value);
    }
    if (out.length!==n) throw Error('Missing timing');
    return out;
  }
  const durations=timing(table.stts), offsets=table.ctts?timing(table.ctts):null;
  const sync=table.stss?new Set(rows(table.stss,4).map(read)):null;
  const mapping=rows(table.stsc,12);
  const chunks=table.co64?rows(table.co64,8).map(wide):rows(table.stco,4).map(read);
  const samples=[];
  let run=0,time=0;
  const us=v=>Math.round(v*1e6/scale);
  for (let i=0;i<chunks.length;i++) {
    while (run+1<mapping.length && read(mapping[run+1])<=i+1) run++;
    let pos=chunks[i];
    const count=read(mapping[run]+4);
    for (let j=0;j<count;j++) {
      const index=samples.length, size=fixed||read(sz+12+index*4);
      if (index>=n || !size || pos+size>data.length) throw Error('Bad sample bounds');
      samples.push({data:data.subarray(pos,pos+size),timestamp:us(time+(offsets?.[index]??0)),
        duration:us(durations[index]),type:!sync||sync.has(index+1)?'key':'delta'});
      time+=durations[index];
      pos+=size;
    }
  }
  if (samples.length!==n) throw Error('Incomplete video track');
  return {config,samples};
}

async function fallback(blob,fps,maxDurationUs,signal) {
  const video=document.createElement('video'), frames=[];
  const url=URL.createObjectURL(blob);
  function event(name) {
    return new Promise((resolve,reject)=>{
      video['on'+name]=resolve;
      video.onerror=()=>reject(Error(video.error?.message));
    });
  }
  try {
    const loaded=event('loadeddata');
    video.src=url;
    await waitMedia(loaded,signal);
    if (!Number.isFinite(video.duration) || !(fps>0 && fps<=1000)) throw Error('Invalid video duration or fps');
    const canvas=new OffscreenCanvas(video.videoWidth,video.videoHeight), ctx=canvas.getContext('2d');
    for (let i=0;i<Math.max(1,Math.round(video.duration*fps)) && i*1e6/fps<=maxDurationUs;i++) {
      if (i) {
        const ready=event('seeked');
        video.currentTime=i/fps;
        await waitMedia(ready,signal);
      }
      ctx.drawImage(video,0,0);
      frames.push(new VideoFrame(canvas,{timestamp:Math.round(i*1e6/fps)}));
    }
    return frames;
  } catch (e) { frames.forEach(f=>f.close()); throw e; }
  finally {
    video.onloadeddata=video.onseeked=video.onerror=null;
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

export async function decodeMp4Frames(blob,{fps=24,allowFallback=true,maxDurationUs=Infinity,signal}={}) {
  signal?.throwIfAborted();
  const frames=[];
  let decoder, failure;
  try {
    const {config,samples}=demux(await blob.arrayBuffer());
    signal?.throwIfAborted();
    let fed=0, seen=0;
    decoder=new VideoDecoder({output:f=>{
      seen++;
      if (f.timestamp>maxDurationUs) f.close(); else frames.push(f);
    },error:e=>{failure=e;}});
    decoder.configure(config);
    for (const sample of samples) {
      if (sample.type==='key' && sample.timestamp>maxDurationUs) break;
      decoder.decode(new EncodedVideoChunk(sample));
      fed++;
    }
    await waitMedia(decoder.flush(),signal);
    if (failure || seen!==fed) throw failure??Error('Incomplete decode');
    return frames.sort((a,b)=>a.timestamp-b.timestamp);
  } catch (e) {
    frames.forEach(f=>f.close());
    signal?.throwIfAborted();
    if (!allowFallback) throw e;
    return fallback(blob,fps,maxDurationUs,signal);
  } finally { if (decoder?.state==='configured') decoder.close(); }
}

// EBML unsigned integers and finite-size elements.
function uint(n) {
  const a=[];
  do { a.unshift(n%256); n=Math.floor(n/256); } while (n);
  return bytes(...a);
}
function float64(v) {
  const a=zeros(8);
  new DataView(a.buffer).setFloat64(0,v);
  return a;
}
function el(id,...children) {
  const payload=concat(...children);
  let length=1;
  while (payload.length>=2**(length*7)-1) length++;
  return concat(uint(id),uint(payload.length+2**(length*7)),payload);
}
const num=(id,v)=>el(id,uint(v));

/** Optional audioTrack accepts WebCodecs Opus packets {data,timestamp} in
 * microseconds, an OpusHead description, channels and optional duration (us). */
export async function muxWebM(options,legacy={}) {
  if (Array.isArray(options)) options={frames:options,width:options[0].displayWidth,
    height:options[0].displayHeight,...legacy};
  const {fps,width,height,audioTrack,codec='vp8'}=options;
  if (!['vp8','vp09.00.10.08'].includes(codec)) throw RangeError('WebM codec');
  const {chunks}=await encode(options,codec);
  const header=el(0x1a45dfa3,num(0x4286,1),num(0x42f7,1),num(0x42f2,4),num(0x42f3,8),
    el(0x4282,text('webm')),num(0x4287,4),num(0x4285,2));
  const duration=Math.max(chunks.length*1000/fps,(audioTrack?.duration??0)/1000);
  // Opus pre-skip is typically 6.5 ms. Keep it representable in cluster ticks.
  const ticksPerMs=audioTrack?10:1;
  const info=el(0x1549a966,num(0x2ad7b1,1000000/ticksPerMs),el(0x4489,float64(duration*ticksPerMs)),
    el(0x4d80,text('k6.wgsl')),el(0x5741,text('k6.wgsl')));
  const tracks=[el(0xae,num(0xd7,1),num(0x73c5,1),num(0x83,1),
    el(0x86,text(codec==='vp8'?'V_VP8':'V_VP9')),num(0x23e383,Math.round(1e9/fps)),
    el(0xe0,num(0xb0,width),num(0xba,height)))];
  const packets=chunks.map(c=>({...c,track:1}));
  if (audioTrack) {
    const {channels,description,packets:opus}=audioTrack;
    const head=new Uint8Array(description);
    if (head.length<19 || head[9]!==channels) throw Error('Invalid OpusHead');
    const delay=Math.round((head[10]+256*head[11])*1e9/48000);
    tracks.push(el(0xae,num(0xd7,2),num(0x73c5,2),num(0x83,2),el(0x86,text('A_OPUS')),
      el(0x63a2,head),num(0x56aa,delay),num(0x56bb,80000000),
      el(0xe1,el(0xb5,float64(48000)),num(0x9f,channels))));
    for (const packet of opus) packets.push({...packet,key:true,track:2});
    packets.sort((a,b)=>a.timestamp-b.timestamp);
  }
  const parts=[header,uint(0x18538067),bytes(1,255,255,255,255,255,255,255),info,el(0x1654ae6b,...tracks)];
  let base=0,blocks=[];
  for (const {timestamp,track,key,data,discardPaddingNs} of packets) {
    const ticks=Math.round(timestamp*ticksPerMs/1000);
    if (!Number.isSafeInteger(ticks) || ticks<0) throw RangeError('Packet timestamp');
    if (blocks.length && (ticks-base>30000 || (track===1 && key))) {
      parts.push(el(0x1f43b675,num(0xe7,base),...blocks));
      blocks=[];
      base=ticks;
    }
    const prefix=concat(bytes(0x80|track),u16(ticks-base));
    if (discardPaddingNs) {
      // DiscardPadding is a signed EBML integer in a BlockGroup.
      const padding=zeros(8);
      new DataView(padding.buffer).setBigInt64(0,BigInt(discardPaddingNs));
      blocks.push(el(0xa0,el(0xa1,prefix,bytes(0),data),el(0x75a2,padding)));
    } else blocks.push(el(0xa3,prefix,bytes(key?128:0),data));
  }
  parts.push(el(0x1f43b675,num(0xe7,base),...blocks));
  return new Blob(parts,{type:'video/webm'});
}
