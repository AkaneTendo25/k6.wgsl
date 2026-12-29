import {execFileSync} from 'node:child_process';
import {startServer} from '../server.mjs';
import {launchChrome} from '../tests/lib/cdp_runner.mjs';
import {findPython, testTempDir} from '../tests/lib/env.mjs';
import {resolve} from 'node:path';
import {mkdirSync,writeFileSync} from 'node:fs';
import {setTimeout as delay} from 'node:timers/promises';

const dir=resolve(process.env.K6_OUT_DIR ?? testTempDir('lite_base'));
const root=resolve(process.env.K6_WEIGHTS_DIR ?? 'weights/k6-lite-pretrain-5s');
mkdirSync(dir,{recursive:true});
function verify(r) {
  const maxSubmitWallMs=Math.max(r.text.maxSubmitWallMs,r.ditMaxSubmitWallMs,
    r.vae.maxSubmitWallMs,r.audio_vae.maxSubmitWallMs,r.vocoder.maxSubmitWallMs,r.training.maxSubmitWallMs);
  if(!r.agent.includes('Chrome/')||!r.vendor||r.text.cropStart!==129||
    r.text.telemetry.maxResidentLayers!==1||r.text.telemetry.layersLoaded!==28||
    String(r.text.shape)!=='1,26,3584'||String(r.text.pooled)!=='1,768'||r.scale!==0.417||
    r.steps.length!==20||r.training.loss.length!==20||r.readyState!==4||
    r.training.cacheHits!==922||r.rgb.length!==17||r.audio.samples!==31238||
    r.training.gradientMax.length!==20||!r.training.gradientMax.every(x=>Number.isFinite(x)&&x>0)||
    !r.training.loss.every(Number.isFinite)||!(r.training.loss.at(-1)<r.training.loss[0])||
    !(maxSubmitWallMs<2000)||!(r.audio.rms>0)||r.rgb.some(x=>!(x.std>0))) throw Error('Gate failed');
  r.finite={text:true,stepLatents:true,rgb:true,mel:true,pcm:true,loss:true,gradients:true};
  r.maxSubmitWallMs=maxSubmitWallMs;
  r.secondsPerStep=r.steps.reduce((a,b)=>a+b)/r.steps.length/1000;
  writeFileSync(resolve(dir,'telemetry.json'),JSON.stringify(r,null,2));
}

const server=await startServer({port:0});
let chrome;
try {
  chrome=await launchChrome('http://127.0.0.1:'+server.address().port,dir);
  const {command,evaluateAsync:run}=chrome;
  await run("document.body.innerHTML='<input id=folder type=file webkitdirectory>'");
  const {root:{nodeId}}=await command('DOM.getDocument');
  const input=await command('DOM.querySelector',{nodeId,selector:'#folder'});
  await command('DOM.setFileInputFiles',{...input,files:[root]});
  for(let i=0;i<100&&!await run('folder.files.length');i++) await delay(100);
  await run(`window.log=[];window.filesOut={};window.report={};window.done=false;
    import('/src/studio/real.js').then(m=>m.generate(folder.files,
      "A glowing red paper lantern swaying gently in evening rain over a wet cobblestone street, soft rain patter and distant thunder",
      {progress:s=>log.push(s),report,save:(name,data)=>filesOut[name]=new Blob([data]),train:true}))
      .then(()=>window.done=true).catch(e=>window.done=String(e)+' '+e.stack);true`);
  let last=Date.now();
  for(;;) {
    await delay(1000);
    const state=await run('({done,log:log.splice(0),report,names:Object.keys(filesOut)})');
    if(state.log.length) {console.log(...state.log);last=Date.now();}
    writeFileSync(resolve(dir,'telemetry.json'),JSON.stringify(state.report,null,2));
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


const check=execFileSync(findPython(),['-B','tools/verify_lite.py'],{
  env:{...process.env,HF_HUB_OFFLINE:'1',K6_OUT_DIR:dir,K6_WEIGHTS_DIR:root},encoding:'utf8',timeout:180000});
writeFileSync(resolve(dir,'tuner.log'),check);
console.log(check);
