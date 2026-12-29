import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import suite from './index.js';
import { findPython, testTempDir } from './lib/env.mjs';

function metric(a,b) {
  if(!a.length||a.length!==b.length) throw Error('Shape mismatch');
  let aa=0,bb=0,ab=0,diff=0,max=0;
  for(let i=0;i<a.length;i++) {
    aa+=a[i]*a[i]; bb+=b[i]*b[i]; ab+=a[i]*b[i];
    diff+=(a[i]-b[i])**2;
    max=Math.max(max,Math.abs(a[i]-b[i]));
  }
  if(!Number.isFinite(aa+bb)) throw Error('Nonfinite output');
  return {max,cos:aa&&bb?ab/Math.sqrt(aa*bb):null,rel:bb?Math.sqrt(diff/bb):null};
}

async function probe(packet,metric) {
  const start=performance.now();
  const {K6LiteConfig,K6PiFlowConfig}=await import('/src/dit/config.js');
  const {ditForward}=await import('/src/dit/forward.js');
  const {sampleBaseCFG,generated}=await import('/src/dit/sampler_base.js');
  const {samplePiFlow}=await import('/src/dit/sampler_piflow.js');
  const {LoraAdapter,enumerateK6LoraTargets,isVideoOnlyLoraPath,loraName}=await import('/src/dit/lora.js');
  const {ditBackwardLoRA}=await import('/src/dit/backward.js');
  const {trainLoRASteps}=await import('/src/dit/trainer.js');
  function decode(x) {
    if(x?.dtype==='float32') return new Float32Array(Uint8Array.fromBase64(x.data).buffer);
    if(x&&typeof x==='object') for(const k in x) x[k]=decode(x[k]);
    return x;
  }
  const {av,pi,weights,cases,data,gradients,keys}=decode(packet);
  const config=Object.assign(pi?new K6PiFlowConfig({isMultimodal:av}):new K6LiteConfig({isMultimodal:av}),{
    modelDim:128,modelDimA:64,ffDim:512,ffDimA:256,
    timeDim:64,timeDimA:64,numTextBlocks:1,numVisualBlocks:2,
    inTextDim:128,inTextDim2:64,
  });
  const result={metrics:{},grad:[]};
  for(const item of cases) {
    const o={config,weights,...item.data};
    const tail=!!o.firstFrame;
    const label=(pi?'PiFlow ':'')+(tail?'TI2AV':av?'AV':'video');
    const y=await ditForward(o);
    if(pi&&!tail) {
      const resident=await ditForward({...o,resident:true});
      if(o.videoShape[0]===1 && !o.audioText) {
        const text=new Float32Array(48*config.inTextDim);
        text.set(o.text.subarray(0,text.length));
        const attentionMask=new Uint8Array(48).fill(1,0,17);
        attentionMask[3]=0;
        const padded={...o,text,attentionMask};
        const trimmed=await ditForward(padded);
        const full=await ditForward({...padded,trimText:false});
        for(const key of ['video','audio']) {
          if(metric(trimmed[key],full[key]).max>=1e-5) throw Error('Text padding mismatch '+key);
        }
      }
      for(const key of ['video','audio']) {
        if(metric(resident[key],y[key]).max!==0) throw Error('Resident mismatch '+key);
      }
    }
    if(tail && (String(y.temporalPositions)!=='0,1,0'||String(y.visualTokenTypeIds)!=='0,0,1'))
      throw Error('TI2AV positions');
    let steps=0;
    o.onStep=({video,step})=>{
      if(step!==++steps||video.length!==o.video.length) throw Error('preview');
    };
    const sampled=pi?await samplePiFlow(o):await sampleBaseCFG({...o,steps:3,guidance:3});
    if(steps!==(pi?10:3)||sampled.audioScaling!==(pi?.417:.5302)) throw Error('schedule');
    if(pi) {
      if(sampled.substeps!==124||String(sampled.videoGridShape)!=='1,10,'+(tail?3:2)+',4,4,16'||
        String(sampled.audioGridShape)!=='1,10,8,40') throw Error('PiFlow grid');
      result.substeps=sampled.substeps;
    }
    for(const key of Object.keys(item.forward)) {
      result.metrics[label+' forward '+key]=metric(y[key],item.forward[key]);
      result.metrics[label+' loop '+key]=metric(sampled[key],item.sampled[key]);
    }
  }
  result.loopMs=performance.now()-start;
  if(pi) return result;
  const paths=enumerateK6LoraTargets(new K6LiteConfig({isMultimodal:av}));
  const actual=paths.flatMap(p=>['alpha','lora_down.weight','lora_up.weight'].map(s=>loraName(p)+'.'+s)).sort();
  if(actual.length!==keys.length||keys.some((k,i)=>k!==actual[i])) throw Error('Lite key set');
  result.modules=paths.length;
  result.keys=actual.length;
  const o={config,weights,...data};
  for(const ref of gradients) {
    const adapter=new LoraAdapter(config,{rank:2,alpha:4});
    if(adapter.modules.size!==Object.keys(ref).length) throw Error('Tiny key set');
    for(const [p,m] of adapter.modules) {
      m.A.set(ref[p].A); m.B.set(ref[p].B);
    }
    const y=await ditForward({...o,adapter,saveCheckpoints:true});
    const dv=x=>x.map(v=>2*v/x.length);
    await ditBackwardLoRA({checkpoints:y.checkpoints,dVideo:dv(generated(y.video,o)),dAudio:av?dv(y.audio):undefined});
    const stats={};
    for(const key of ['dA','dB']) {
      const rows=Array.from(adapter.modules,([path,m])=>metric(m[key],ref[path][key]));
      stats[key]={max:Math.max(...rows.map(r=>r.max)),cos:Math.min(...rows.map(r=>r.cos)),
        rel:Math.max(...rows.map(r=>r.rel))};
    }
    result.grad.push(stats);
  }
  result.gradMs=performance.now()-start;
  const trained=await trainLoRASteps({...o,steps:20,rank:16,alpha:16,overfit:true,seed:123,lr:.01});
  result.trainMs=performance.now()-start;
  result.losses=trained.losses;
  if(av) {
    const file=trained.adapter.exportSafetensors();
    const adapter=await LoraAdapter.fromSafetensors(config,file);
    for(const [p,m] of adapter.modules) for(const key of ['A','B'])
      if(metric(m[key],trained.adapter.modules.get(p)[key]).max!==0) throw Error('LoRA roundtrip');
    result.file=new Uint8Array(await file.arrayBuffer()).toBase64();
    const merged=await ditForward({...o,adapter});
    result.forward={video:Array.from(merged.video),audio:Array.from(merged.audio)};
    // Verify trimmed text backward parity and Video-Only audio LoRA isolation.
    if(o.videoShape[0]===1 && !o.audioText) {
      const text=new Float32Array(48*config.inTextDim);
      text.set(o.text.subarray(0,text.length));
      const attentionMask=new Uint8Array(48).fill(1,0,17);
      attentionMask[3]=0;
      const padded={...o,text,attentionMask};
      const a1=new LoraAdapter(config,{rank:2,alpha:4,seed:9});
      const a2=new LoraAdapter(config,{rank:2,alpha:4,seed:9});
      for(const m of a1.modules.values()) m.B.fill(0.01);
      for(const m of a2.modules.values()) m.B.fill(0.01);
      const y1=await ditForward({...padded,adapter:a1,saveCheckpoints:true});
      const y2=await ditForward({...padded,adapter:a2,saveCheckpoints:true,trimText:false});
      const dv=x=>x.map(v=>2*v/x.length);
      await ditBackwardLoRA({checkpoints:y1.checkpoints,dVideo:dv(generated(y1.video,o)),dAudio:dv(y1.audio)});
      await ditBackwardLoRA({checkpoints:y2.checkpoints,dVideo:dv(generated(y2.video,o)),dAudio:dv(y2.audio)});
      for(const [p,m] of a1.modules) for(const k of ['dA','dB'])
        if(metric(m[k],a2.modules.get(p)[k]).max>=1e-5) throw Error('Trimmed text grad mismatch '+p+'.'+k);
    }
    const vidOnly=await trainLoRASteps({...o,steps:6,rank:4,alpha:4,overfit:true,seed:99,lr:.01,audioLoss:false});
    let vNz=0, aNz=0;
    for(const [p,m] of vidOnly.adapter.modules) {
      const nz=m.B.some(v=>v!==0);
      if(isVideoOnlyLoraPath(p)) { if(nz) vNz++; }
      else { if(!m.frozen || nz) throw Error('Audio LoRA leaked in Video-Only: '+p); aNz+=nz?1:0; }
    }
    if(!vNz || aNz) throw Error('Video-Only isolation failed: vNz='+vNz+' aNz='+aNz);
    const voFile=vidOnly.adapter.exportSafetensors();
    const voReloaded=await LoraAdapter.fromSafetensors(config,voFile);
    if(voReloaded.modules.size!==vidOnly.adapter.modules.size) throw Error('Video-Only export key count');
  }
  return result;
}

suite.browserTest('DiT, samplers, LoRA gradients, overfit and strict merge',async browser=>{
  const dir=testTempDir('dit');
  mkdirSync(dir,{recursive:true});
  const file=path.join(mkdtempSync(path.join(dir,'export-')),'adapter.safetensors');
  const oracle=spawn(findPython(),[
    fileURLToPath(new URL('../tools/oracle_dit_parity.py',import.meta.url)),
    '--stage','dit_lora','--verify-lora-export',file],
    {windowsHide:true,timeout:90000,stdio:['pipe','pipe','inherit']});
  const done=new Promise(resolve=>oracle.once('close',resolve));
  const failures=[];
  let forward,count=0;
  const startOracle=performance.now();
  try {
    await browser.evaluateAsync(`Promise.all(['forward','backward','sampler_base','sampler_piflow','trainer']
      .map(name=>import('/src/dit/'+name+'.js')).concat(
        import('/src/webgpu/ops.js').then(m=>m.prepareDiTKernels()))).then(()=>true)`);
    console.log('WGSL ready ms',Math.round(performance.now()-startOracle));
    for await(const line of createInterface({input:oracle.stdout,crlfDelay:Infinity})) {
      if(!count) console.log('oracle ready ms',Math.round(performance.now()-startOracle));
      if(count++===3) {
        const {missing,unexpected,merged,count:keys}=JSON.parse(line);
        assert.deepEqual([missing,unexpected,keys],[[],[],204]);
        for(const [k,v] of Object.entries(merged)) {
          const ref=Buffer.from(v.data,'base64');
          const stats=metric(forward[k],new Float32Array(ref.buffer,ref.byteOffset,ref.length/4));
          console.log('strict merge',k,keys,JSON.stringify(stats));
          assert.ok(stats.cos>.995);
        }
        continue;
      }
      const start=performance.now();
      const {file:encoded,forward:out,losses,...r}=await browser.evaluateAsync('('+probe+')('+line+','+metric+')');
      if(encoded) {
        forward=out;
        writeFileSync(file,Buffer.from(encoded,'base64'));
        oracle.stdin.end('ready\n');
      }
      console.log('DiT',count,Math.round(performance.now()-start),'ms',JSON.stringify(r));
      for(const [key,m] of Object.entries(r.metrics)) if(!(m.max<.002&&m.cos>.9995)) failures.push(key);
      if(count===3) { assert.equal(r.substeps,124); continue; }
      assert.deepEqual([r.modules,r.keys],count===1?[332,996]:[920,2760]);
      assert.equal(r.grad.length,2);
      r.grad.forEach((g,i)=>{
        for(const [k,m] of Object.entries(g)) if(!(i===0&&k==='dA'?m.max<1e-6:m.cos>.995&&m.rel<.05))
          failures.push([count,i,k,m]);
      });
      console.log('overfit',count,JSON.stringify(losses),'drop',1-losses.at(-1)/losses[0]);
      if(losses.length!==20||!(losses.at(-1)>=0&&losses.at(-1)<.2*losses[0])) failures.push('overfit '+count);
    }
    assert.equal(await done,0);
    assert.equal(count,4);
    assert.deepEqual(failures,[]);
  } finally {
    if(oracle.exitCode===null) oracle.kill();
    await done;
  }
});

