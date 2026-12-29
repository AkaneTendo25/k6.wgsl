import {startServer} from '../server.mjs';
import {launchChrome} from '../tests/lib/cdp_runner.mjs';
import {testTempDir} from '../tests/lib/env.mjs';
import {resolve} from 'node:path';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {setTimeout as delay} from 'node:timers/promises';

const dir=resolve(process.env.K6_OUT_DIR ?? testTempDir('lite_piflow'));
const root=resolve(process.env.K6_WEIGHTS_DIR ?? 'weights/k6-lite-pretrain-5s');
mkdirSync(dir,{recursive:true});
const distill=resolve(process.env.K6_DISTILL_DIR ?? 'weights/k6-lite-distill-5s');
const prompt='Close-up of a vintage steam locomotive rolling past a misty mountain bridge at golden hour, rhythmic chugging engine, iron wheels clacking and a warm brass train whistle';
function verify(r) {
  const wav=readFileSync(resolve(dir,'k6_piflow.wav'));
  const webm=readFileSync(resolve(dir,'k6_piflow.webm'));
  if(!webm.includes('V_VP8')||!webm.includes('A_OPUS')||wav.toString('ascii',0,4)!=='RIFF'||
    wav.readUInt16LE(20)!==1||wav.readUInt16LE(22)!==1||wav.readUInt32LE(24)!==44100||
    wav.readUInt16LE(34)!==16||wav.length!==44+r.audio.samples*2) throw Error('Media format');
  let peak=0,sum=0;
  for(let i=44;i<wav.length;i+=2) {
    const x=wav.readInt16LE(i)/32768;
    peak=Math.max(peak,Math.abs(x));
    sum+=x*x;
  }
  r.wav={peak,rms:Math.sqrt(sum/r.audio.samples),rate:44100,channels:1};
  const stages=[r.text,r.dit,r.vae,r.audio_vae,r.vocoder];
  r.maxSubmitWallMs=Math.max(r.ditMaxSubmitWallMs,...stages.map(s=>s.maxSubmitWallMs??0));
  r.maxBufferBytes=Math.max(...stages.map(s=>s.maxBufferBytes));
  r.secondsPerStep=r.steps.reduce((a,b)=>a+b)/r.steps.length/1000;
  writeFileSync(resolve(dir,'telemetry.json'),JSON.stringify(r,null,2));
  const [ft,h,w]=r.vae.tile,[fs,hs,ws]=r.vae.stride;
  const expectedTiles=(Math.floor(Math.min(13-(ft-1)/4,11)/(fs/4))+1)*((384-h)/hs+1)*((640-w)/ws+1);
  if(!r.agent.includes('Chrome/')||!r.vendor||r.text.passes!==1||
    r.text.telemetry.layersLoaded!==28||r.text.cropStart!==129||r.text.shape[1]!==1024||
    r.scale!==0.417||r.settings.precision!=='int8'||r.settings.sampler!=='PiFlow'||
    r.cache.quantized+r.cache.hits!==922||r.cache.blocks!==37||r.settings.audioLength!==88||
    String(r.dit.videoGrid)!=='1,10,13,48,80,16'||String(r.dit.audioGrid)!=='1,10,88,40'||
    r.audio.rawSamples!==90112||!(r.wav.rms>0)||r.vae.tiles!==expectedTiles||
    r.steps.length!==10||r.readyState!==4||!(r.duration>=2)||r.rgb.length!==49||
    r.audio.samples!==90038||!(r.audio.rms>0)||!(r.audio.peak<=1)||r.rgb.some(x=>!(x.std>0))||
    !(r.motion.at(-1)>0)||!(r.maxBufferBytes<=2**31))
    throw Error('Distill verification failed. See telemetry.json');
  console.log('Media and model checks passed',r.duration,r.wav,r.maxBufferBytes);
  if(!(r.maxSubmitWallMs<2000)) throw Error('WebGPU queue wall time exceeded budget: '+r.maxSubmitWallMs+' ms');
}

const server=await startServer({port:0});
let chrome;
try {
  chrome=await launchChrome('http://127.0.0.1:'+server.address().port,dir);
  const {command,evaluateAsync:run}=chrome;
  await run("document.body.innerHTML='<input id=base type=file webkitdirectory><input id=dist type=file webkitdirectory>'");
  const {root:{nodeId}}=await command('DOM.getDocument');
  for(const [id,path] of [['base',root],['dist',distill]]) {
    const input=await command('DOM.querySelector',{nodeId,selector:'#'+id});
    await command('DOM.setFileInputFiles',{...input,files:[path]});
    for(let i=0;i<100&&!await run(id+'.files.length');i++) await delay(100);
  }
  await run(`window.log=[];window.filesOut={};window.report={prompt:${JSON.stringify(prompt)}};window.done=false;
    Promise.all([import('/src/studio/real.js'),import('/src/studio/shards.js')])
      .then(([m,s])=>m.generate(s.liteFiles(base.files,dist.files),report.prompt,
      {progress:s=>log.push(s),report,save:(name,data)=>filesOut[name]=new Blob([data]),
       width:640,height:384,frames:49,precision:'int8',seed:42,audioSeed:123}))
      .then(()=>window.done=true).catch(e=>window.done=String(e)+' '+e.stack);true`);
  let last=Date.now();
  for(;;) {
    await delay(1000);
    const state=await run('({done,report:done||log.length?report:null,log:log.splice(0),names:Object.keys(filesOut)})');
    if(state.log.length) {console.log(...state.log);last=Date.now();}
    if(state.report) writeFileSync(resolve(dir,'telemetry.json'),JSON.stringify(state.report,null,2));
    for(const name of state.names) {
      if(!/^[\w]+\.(png|webm|wav|safetensors|bin)$/.test(name)) throw Error(name);
      const key='filesOut['+JSON.stringify(name)+']';
      const size=await run(key+'.size');
      for(let i=0;i<size;i+=1048576) {
        const data=await run(`new Promise(resolve=>{let r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.readAsDataURL(${key}.slice(${i},${i+1048576}))})`);
        writeFileSync(resolve(dir,name),Buffer.from(data,'base64'),{flag:i?'a':'w'});
      }
      await run('delete '+key);
      console.log(name,size);
    }
    if(state.done&&state.done!==true) throw Error(state.done);
    if(chrome.errors.length||chrome.leaks.length) throw Error([...chrome.errors,...chrome.leaks].slice(0,3));
    if(state.done) {
      verify(state.report);
      break;
    }
    if(Date.now()-last>300000) throw Error('No progress');
  }
} finally {await chrome?.close();server.close();}
