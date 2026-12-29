import assert from 'node:assert/strict';
import suite from './index.js';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { findPython } from './lib/env.mjs';


suite.contract('webgpu/pipeline_cache','PipelineCache',async Cache=>{
  try { await new Cache({}).get('qmatmul_thin.wgsl',{constants:{DEPTH:64}}); }
  catch(e) { return e instanceof RangeError; }
  return false;
},result=>assert.equal(result,true));

suite.contract('webgpu/ops','withBlockCache',async (withCache,ops)=>{
  const ctx=await ops.getRuntime(),saved=ctx.workBudget,limit=ctx.recoveryLimit;
  let clock=0;
  try {
    ctx.workBudget=60e6;
    ctx.recoveryLimit=64e6;
    performance.now=()=>++clock;
    return await withCache({},async cache=>{
      for(let i=0;i<64;i++) {
        await ops.runBlock(async batch=>{
          const x=batch.alloc(128),y=batch.alloc(128),z=batch.alloc(128);
          await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],8e6);
          return {z};
        },cache('decoder'),undefined,cache('state'));
        if(ctx.workBudget>64e6) throw Error('Exceeded recoveryLimit');
      }
      return ctx.workBudget;
    });
  } finally {delete performance.now;ctx.workBudget=saved;ctx.recoveryLimit=limit;}
},result=>assert.equal(result,64e6));

function close(expected, tolerance = 1e-4) {
  return actual => {
    assert.equal(actual.length, expected.length);
    expected.forEach((v, i) => assert.ok(Math.abs(actual[i] - v) < tolerance, 'index ' + i));
  };
}

suite.contract('webgpu/ops', 'qmatmulFwd', async mul => Array.from(await mul({
  x: new Float32Array([1, 2]), weight: new Int8Array([2, -4, 6, 8]),
  scale: 0.5, shape: [1, 2, 2], dtype: 'INT8',
})), close([-3, 11], 1e-3));

suite.contract('webgpu/ops', 'qmatmulBwd', async mul => Array.from((await mul({
  dy: new Float32Array([1, 2]), weight: new Int8Array([2, -4, 6, 8]),
  scale: 0.5, shape: [1, 2, 2], dtype: 'INT8',
})).dx), close([7, 6], 1e-3));

suite.contract('webgpu/ops', 'hadamardTransform', async transform => {
  const x = new Float32Array(64);
  x[0] = 1;
  return Array.from(await transform(x, { normalized: true, shape: [1, 64] }));
}, close(Array(64).fill(1 / 8)));

suite.contract('webgpu/ops', 'applyRoPE', async rotate => {
  const x = new Float32Array(64);
  x[16] = 1;
  return Array.from(await rotate(x, {
    shape: [1, 1, 64], position: [0, 2, 0], axesDims: [16, 24, 24], scaleFactor: [1, 2, 2],
  }));
}, close([...Array(16).fill(0), Math.cos(1), Math.sin(1), ...Array(46).fill(0)]));

suite.contract('webgpu/ops', 'timeEmbeddings',
  async embed => Array.from(await embed(new Float32Array([0]), 4)), close([1, 1, 0, 0]));

// Compare both lane counts and natural-log LSE with an FP64 softmax.
// The final tile has only one 16-key slice, or a partially masked slice.
suite.contract('webgpu/ops', 'flashAttentionFwd', async (attention,ops) => {
  const {gpu}=await ops.getRuntime(),limits=gpu.limits;
  const nq=67, errors=[];
  for (const d of [64,128]) for (const mode of [0,1,2,3,4]) {
    const values=(n,f)=>Float32Array.from({length:n*d},(_,i)=>Math.sin(i*f));
    const q=values(nq,0.17);
    const nk=mode>=2?77:80, k=values(nk,0.23), v=values(nk,0.37);
    const keyMask=mode && mode!==3?Uint8Array.from({length:nk},(_,j)=>+(j%5!==1)):null;
    const mask=mode===2?Uint8Array.from({length:nq*nk},(_,i)=>+(i>=nk && i%3!==0)):null;
    let y;
    try {
      if(mode===4) gpu.limits={maxComputeWorkgroupStorageSize:16384};
      y=await attention({shape:[1,1,nq,d],q,k,v,nk,keyMask,mask,causal:!!mask});
    } finally {gpu.limits=limits;}
    let max=0;
    for(let i=0;i<nq;i++) {
      const z=new Float64Array(d);
      let sum=0;
      for(let j=0;j<nk;j++) {
        if((keyMask&&!keyMask[j])||(mask&&(j>i||!mask[i*nk+j]))) continue;
        let score=0;
        for(let r=0;r<d;r++) score+=q[i*d+r]*k[j*d+r];
        const w=Math.exp(score/Math.sqrt(d));
        sum+=w;
        for(let r=0;r<d;r++) z[r]+=w*v[j*d+r];
      }
      max=Math.max(max,Math.abs(y.lse[i]-(sum?Math.log(sum):0)));
      for(let r=0;r<d;r++) max=Math.max(max,Math.abs(y[i*d+r]-z[r]/(sum||1)));
    }
    errors.push(max);
  }
  return errors;
}, errors=>assert.ok(errors.every(x=>x<1e-5),String(errors)));

// Cross a query tile, a KV panel and a GQA head boundary with different
// masks per batch. Compare all three gradients against double precision.
suite.contract('webgpu/ops','flashAttentionBwd',async (backward,ops)=>{
  const errors=[];
  for(const d of [64,128]) {
    const nq=35,nk=19,heads=4,kvHeads=2;
    const values=(n,f)=>Float32Array.from({length:n*d},(_,i)=>Math.sin(i*f)*0.4);
    const q=values(2*heads*nq,.123),dy=values(2*heads*nq,.017);
    const k=values(2*kvHeads*nk,.321),v=values(2*kvHeads*nk,.037);
    const queryMask=Uint8Array.from({length:2*nq},(_,i)=>+(i%7!==0));
    const keyMask=Uint8Array.from({length:2*nk},(_,i)=>+(i%5!==0));
    const mask=Uint8Array.from({length:2*nq*nk},(_,i)=>+(i%3!==0));
    const o={shape:[2,heads,nq,d],q,k,v,nk,kvHeads,frameSize:4,queryMask,keyMask,mask};
    const saved=await ops.flashAttentionFwd(o);
    const {dq,dk,dv}=await backward({...o,dy,saved});
    const ref=[q,k,v].map(x=>new Float64Array(x.length));
    for(let row=0;row<2*heads*nq;row++){
      const b=Math.floor(row/(heads*nq)),i=row%nq;
      const base=Math.floor(row/(2*nq))*nk;
      const prob=new Float64Array(nk),dp=new Float64Array(nk);
      let sum=0,delta=0;
      for(let j=0;j<nk;j++){
        if((j>>2)>(i>>2)||!queryMask[b*nq+i]||!keyMask[b*nk+j]||!mask[(b*nq+i)*nk+j]) continue;
        let dot=0;
        for(let r=0;r<d;r++){
          dot+=q[row*d+r]*k[(base+j)*d+r];
          dp[j]+=dy[row*d+r]*v[(base+j)*d+r];
        }
        prob[j]=Math.exp(dot/Math.sqrt(d));
        sum+=prob[j];
        delta+=prob[j]*dp[j];
      }
      if(!sum) continue;
      for(let j=0;j<nk;j++){
        const w=prob[j]/sum,ds=w*(dp[j]-delta/sum)/Math.sqrt(d);
        for(let r=0;r<d;r++){
          const a=row*d+r,c=(base+j)*d+r;
          ref[0][a]+=ds*k[c];
          ref[1][c]+=ds*q[a];
          ref[2][c]+=w*dy[a];
        }
      }
    }
    for(const [idx,g] of [dq,dk,dv].entries())
      errors.push(g.reduce((m,x,i)=>Math.max(m,Math.abs(x-ref[idx][i])),0));
  }
  return errors;
},errors=>assert.ok(errors.every(x=>x<1e-5),String(errors)));

// Uniform attention has an analytic reference. Row zero is fully masked.
for (const symbol of ['flashAttentionFwd', 'flashAttentionBwd']) {
  suite.contract('webgpu/ops', symbol, async attention => {
    const size = 256 * 64;
    const mask = new Uint8Array(256 ** 2).fill(1, 256);
    const result = await attention({
      shape: [1, 1, 256, 64], q: new Float32Array(size), k: new Float32Array(size),
      v: new Float32Array(size).fill(2), dy: new Float32Array(size).fill(1), mask,
    });
    if (result.dv) return [Array.from(result.dq), Array.from(result.dk), Array.from(result.dv)];
    return Array.from(result);
  }, result => {
    const size = 256 * 64;
    if (symbol === 'flashAttentionFwd') {
      assert.deepEqual(result.slice(0, 64), Array(64).fill(0));
      close(Array(size - 64).fill(2), 2e-3)(result.slice(64));
    } else {
      close(Array(size).fill(0))(result[0]);
      close(Array(size).fill(0))(result[1]);
      close(Array(size).fill(255 / 256), 2e-3)(result[2]);
    }
  });
}


async function compare(fixture) {
  const ops = await import('/src/webgpu/ops.js');
  const { op, options: o, expected } = fixture;
  function decode(t) {
    const bytes = Uint8Array.fromBase64(t.data);
    const Type = { float32: Float32Array, float16: Uint16Array, int8: Int8Array, uint8: Uint8Array }[t.dtype];
    return new Type(bytes.buffer, bytes.byteOffset, bytes.byteLength/Type.BYTES_PER_ELEMENT);
  }
  for (const [k,v] of Object.entries(o)) if (v.data) o[k] = decode(v);
  o.metrics = {};
  let actual, firstMs = 0;
  if (op === 'linear' || op === 'attention') {
    const attn = op === 'attention';
    const y = await (attn ? ops.flashAttentionFwd : ops.qmatmulFwd)(o);
    firstMs = o.metrics.maxSubmitWallMs;
    if (attn) {
      if (!y.lse.every(Number.isFinite)) throw Error('Nonfinite LSE');
      o.saved = y;
    }
    actual = { y, ...await (attn ? ops.flashAttentionBwd : ops.qmatmulBwd)(o) };
    if (attn && o.queryMask) {
      const [,heads,n,d] = o.shape;
      for (const [a,mask,len,h] of [[y,o.queryMask,n,heads],[actual.dq,o.queryMask,n,heads],
        [actual.dk,o.keyMask,o.nk,o.kvHeads],[actual.dv,o.keyMask,o.nk,o.kvHeads]]) {
        for (let i=0;i<len*h;i++) if (!mask[i%len]) {
          for (let j=i*d;j<(i+1)*d;j++) if (a[j] !== 0) throw Error('Nonzero masked output');
        }
      }
    }
  } else if (op === 'timeEmbeddings') actual = { y: await ops[op](o.x,o.width,o) };
  else if (op === 'applyRoPE' || op === 'hadamardTransform') actual = { y: await ops[op](o.x,o) };
  else actual = await ops[op](o);

  const errors = {};
  for (const [key,tensor] of Object.entries(expected)) {
    const ref = decode(tensor), a = actual[key];
    if (a.length !== ref.length) throw Error('Shape mismatch ' + key);
    let dot = 0, aa = 0, rr = 0, diff = 0, max = 0;
    for (let i=0;i<a.length;i++) {
      const x = a[i], r = ref[i];
      if (!Number.isFinite(x+r)) throw Error('Nonfinite ' + key + ' at ' + i);
      dot += x*r; aa += x*x; rr += r*r; diff += (x-r)**2;
      max = Math.max(max,Math.abs(x-r));
    }
    errors[key] = { max, cos: rr && aa ? dot/Math.sqrt(aa*rr) : null,
      rel: rr ? Math.sqrt(diff/rr) : null };
  }
  return { errors, ms: Math.max(firstMs,o.metrics.maxSubmitWallMs) };
}

// Prepare the two CPU references sequentially while Chrome starts and runs
// the small analytic probes. Keep process errors attached to their own test.
function oracle(stage) {
  const start = performance.now();
  return new Promise(resolve => {
    execFile(findPython(),
      [fileURLToPath(new URL('../tools/oracle_dit_parity.py',import.meta.url)), '--stage',stage],
      { encoding:'utf8', windowsHide:true, maxBuffer:96*1024*1024, timeout:30000 },
      (error,data) => resolve({ error,data,ms:performance.now()-start }));
  });
}
const kernels = oracle('kernels');
const attention = kernels.then(() => oracle('attention'));
for (const [stage,reference] of Object.entries({ kernels, attention })) {
  suite.browserTest(stage + ' PyTorch parity', async browser => {
    // Finish CPU work before measuring GPU submissions.
    await attention;
    const { error,data,ms } = await reference;
    if (error) throw error;
    console.log(stage,'oracle ms',Math.round(ms));
    const fixtures = data.trim().split(/\r?\n/);
    const failures = [];
    for (const line of fixtures) {
      const { name,op } = JSON.parse(line);
      const { errors,ms } = await browser.evaluateAsync('('+compare+')('+line+')');
      console.log('parity',JSON.stringify({name,ms,errors}));
      if (!(ms < 100)) failures.push(name+' submit '+ms);
      for (const [key,{ max,cos,rel }] of Object.entries(errors)) {
        const zero = name === 'B=0' && ['da','dxLora'].includes(key);
        const lora = op === 'linear' && ['da','db','dxLora'].includes(key);
        const limit = op === 'linear' && !name.startsWith('FP') ? 1e-3 : 1e-4;
        const pass = stage === 'attention' ? cos > 0.9995 && max < 2e-3 :
          zero ? max < 1e-6 : lora ? cos > 0.999 && rel < 1e-2 : max < limit;
        if (!pass) failures.push(name+' '+key+' '+JSON.stringify(errors[key]));
      }
    }

    assert.ok(fixtures.length >= (stage === 'kernels' ? 29 : 7));
    assert.deepEqual(failures,[]);
  });
}

suite.contract('webgpu/ops', 'fusedLnAdaLN', async (fuse, ops) => {
  const values = n => Float32Array.from({length:n}, (_,i) => Math.sin(i*1.7));
  let error = 0;
  let index=0;
  function compare(a,b) {
    index++;
    if (a.length !== b.length) throw Error('Shape mismatch');
    for (let i=0;i<a.length;i++) {
      error=Math.max(error,Math.abs(a[i]-b[i]));
      if(error>=1e-5) throw Error([index,i,a[i],b[i]].join(','));
    }
  }
  for (const width of [896,1792,2048]) {
    const x=values(6*width), shape=[width], scale=values(2*width), shift=values(2*width).reverse();
    const {y}=await ops.layernorm({x,shape});
    const ref=await ops.adaln({x:y,shape,scale,shift});
    const actual=await ops.runBlock(async batch=>({
      out:await fuse({batch,x,shape,scale,shift}),
      gate:(await ops.adaln({batch,x,y,shape,gate:scale})).y,
    }));
    compare(actual.out,ref.y);
    compare(actual.gate,x.map((v,i)=>v+scale[Math.floor(i/(3*width))*width+i%width]*y[i]));
  }
  const len=7, heads=3, x=values(2*heads*len*64), weight=values(64);
  const rope={position:values(len*3).map(v=>v*1024),axesDims:[16,24,24],scaleFactor:[1,2,2],shape:[64]};
  const {y}=await ops.rmsnorm({x,weight,shape:[64]});
  const transposed=y.map((_,i)=>{
    const row=i>>6, head=Math.floor(row/len);
    return y[((Math.floor(head/heads)*len+row%len)*heads+head%heads)*64+i%64];
  });
  const result=await ops.runBlock(async batch=>{
    const params={batch,x,weight,heads,len},table=await ops.ropeTable(batch,rope);
    return {
      plain:await ops.fusedRmsTranspose(params),
      rotated:await ops.fusedRmsTranspose({...params,table}),
      again:await ops.fusedRmsTranspose({...params,table}),
      layout:await ops.ditLayout(batch,y,2,len,heads,64,null,2),
    };
  });
  compare(result.plain,transposed);
  compare(result.layout,transposed);
  compare(result.rotated,await ops.applyRoPE(transposed,rope));
  compare(result.again,result.rotated);
  for(const d of [7,64]) {
    const types=values(6*d), tokens=values(6*len*d);
    const {v}=await ops.runBlock(async batch=>({
      v:await ops.ditLayout(batch,tokens,3,len,1,d,types,2),
    }));
    compare(v,tokens.map((x,i)=>x+types[Math.floor(i/(len*d))*d+i%d]));
  }
  return error;
}, error => assert.ok(Number.isFinite(error) && error<1e-5, String(error)));

// A streaming weight upload excuses only the first fence, even within one block.
suite.contract('webgpu/ops','runBlock',async (run,ops)=>{
  const ctx=await ops.getRuntime(),warn=console.warn;
  const {workBudget,maxSubmitWallMs,maxComputeSubmitMs}=ctx;
  const warnings=[],samples=[];
  let clock=0;
  try {
    ctx.workBudget=4e9;
    ctx.maxSubmitWallMs=0;
    performance.now=()=>clock+=110;
    console.warn=(msg,...args)=>{
      if(msg==='Slow GPU submit') warnings.push(args[0].workBudget);
      else warn(msg,...args);
    };
    const sample=()=>samples.push([ctx.maxSubmitWallMs,ctx.workBudget,warnings.length]);
    await run(async batch=>{
      const x=batch.put(new Float32Array(1<<18)),y=batch.alloc(128),z=batch.alloc(128);
      await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],3e9);
      await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],3e9);
      sample();
      return {z};
    });
    sample();
    return {samples,warnings};
  } finally {
    console.warn=warn;
    delete performance.now;
    Object.assign(ctx,{workBudget,maxSubmitWallMs,maxComputeSubmitMs});
  }
},result=>assert.deepEqual(result,{samples:[[110,4e9,0],[110,2e9,1]],warnings:[2e9]}));

suite.contract('webgpu/ops', 'runBlock', async (run,ops) => {
  const ctx=await ops.getRuntime(),target=ctx.workBudget,get=ctx.cache.get;
  const proto=GPUComputePassEncoder.prototype,dispatch=proto.dispatchWorkgroups;
  const chunks=[];
  let first,clock=0;
  try {
    // Simulate one slow resident submit, then measure real range sizes on a cheap kernel.
    ctx.workBudget=4e9;
    performance.now=()=>clock+=301;
    await ops.withBlockCache({},cache=>run(()=>({}),undefined,undefined,cache('state')));
    delete performance.now;
    if(ctx.workBudget!==500e6) throw Error('Resident budget did not halve');
    ctx.cache.get=()=>get.call(ctx.cache,'dit_layout.wgsl');
    proto.dispatchWorkgroups=function(n){ first??=n; dispatch.call(this,n); };
    for(const shader of ['qmatmul_tiled','flash_attn_tiled']) {
      for(const budget of [4e9,500e6,1024e6,512e6]) {
        ctx.workBudget=budget;
        first=undefined;
        await ops.withBlockCache({},cache=>run(async batch=>{
          const x=batch.alloc(128),y=batch.alloc(128),z=batch.alloc(128);
          await batch.dispatch(shader,12,[128,0,1,1,1],[x,y,z],100e6);
          return {z};
        },undefined,undefined,budget===4e9||budget===500e6?cache('state'):undefined));
        chunks.push(first);
      }
    }
    return chunks;
  } finally {
    delete performance.now;
    proto.dispatchWorkgroups=dispatch;
    ctx.cache.get=get;
    ctx.workBudget=target;
  }
}, chunks=>assert.deepEqual(chunks,[10,5,10,5,10,5,10,5]));

suite.contract('webgpu/ops','withBlockCache',async (withCache,ops)=>{
  const ctx=await ops.getRuntime(),saved=ctx.workBudget;
  let clock=0,delay=301;
  const stats={};
  try {
    ctx.workBudget=512e6;
    performance.now=()=>clock+=delay;
    return await withCache({},async cache=>{
      const run=()=>ops.runBlock(async batch=>{
        const x=batch.alloc(128),y=batch.alloc(128),z=batch.alloc(128);
        await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],256e6);
        return {z};
      },cache('decoder'),undefined,cache('state'));
      await run();
      const slow=ctx.workBudget;
      delay=1;
      for(let i=0;i<31;i++) await run();
      const partial=ctx.workBudget;
      await run();
      return [slow,partial,ctx.workBudget,stats.throttles,stats.recoveries,stats.submits];
    },undefined,stats);
  } finally {delete performance.now;ctx.workBudget=saved;}
},result=>assert.deepEqual(result,[256e6,256e6,320e6,1,1,33]));

suite.contract('webgpu/ops','withBlockCache',async (withCache,ops)=>{
  const ctx=await ops.getRuntime(),saved=ctx.workBudget,limit=ctx.recoveryLimit;
  let clock=0,delay=1;
  try {
    ctx.workBudget=32e6;
    ctx.recoveryLimit=undefined;
    performance.now=()=>clock+=delay;
    return await withCache({},async cache=>{
      const run=()=>ops.runBlock(async batch=>{
        const x=batch.alloc(128),y=batch.alloc(128),z=batch.alloc(128);
        await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],8e6);
        return {z};
      },cache('decoder'),undefined,cache('state'));
      for(let i=0;i<31;i++) await run();
      delay=95;
      await run();
      delay=1;
      for(let i=0;i<31;i++) await run();
      const before=ctx.workBudget;
      await run();
      const after=ctx.workBudget;
      for(let i=0;i<32;i++) await run();
      return [before,after,ctx.workBudget];
    });
  } finally {delete performance.now;ctx.workBudget=saved;ctx.recoveryLimit=limit;}
},result=>assert.deepEqual(result,[32e6,40e6,50e6]));

suite.contract('webgpu/ops','withBlockCache',async (withCache,ops)=>{
  const ctx=await ops.getRuntime(),saved=ctx.workBudget,stats={};
  try {
    ctx.workBudget=32e6;
    await withCache({},cache=>ops.runBlock(async batch=>{
      const x=batch.alloc(128),y=batch.alloc(128),z=batch.alloc(128);
      // Two legal dispatch ranges fit in one submission even at the floor.
      await batch.dispatch('dit_layout',65536,[128,0,1,1,1],[x,y,z],128);
      return {z};
    },cache('decoder'),undefined,cache('state')),undefined,stats);
    return stats.submits;
  } finally {ctx.workBudget=saved;}
},submits=>assert.equal(submits,1));

suite.contract('webgpu/ops','withBlockCache',async (withCache,ops)=>{
  const ctx=await ops.getRuntime(),saved=ctx.workBudget;
  let clock=0,delay=1;
  try {
    ctx.workBudget=4e9;
    performance.now=()=>clock+=delay;
    return await withCache({},async cache=>{
      const run=()=>ops.runBlock(async batch=>{
        const x=batch.alloc(128),y=batch.alloc(128),z=batch.alloc(128);
        await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],800e6);
        return {z};
      },cache('decoder'),undefined,cache('state'));
      for(let i=0;i<32;i++) await run();
      delay=95;
      await run();
      return ctx.workBudget;
    });
  } finally {delete performance.now;ctx.workBudget=saved;}
},budget=>assert.equal(budget,625e6));

suite.contract('webgpu/ops', 'withBlockCache', async (withCache,ops) => {
  const ctx=await ops.getRuntime(),queue=ctx.gpu.device.queue;
  const target=ctx.workBudget,submit=queue.submit,done=queue.onSubmittedWorkDone;
  let count=0,completed=0;
  // Charge a small addition like a long dispatch so the test exercises
  // range splitting without having to actually saturate the device.
  const n=7*128,ones=new Float32Array(n).fill(1);
  try {
    ctx.workBudget=4e9;
    queue.submit=function(commands){
      if(count!==completed) throw Error('Overlapping resident submissions');
      count++;
      return submit.call(this,commands);
    };
    queue.onSubmittedWorkDone=function(){return done.call(this).then(()=>{completed++;});};
    return await withCache({},async cache=>{
      let x=ones;
      const counts=[];
      for(const cost of [4e8,3e8,4e8]) {
        count=completed=0;
        ({x}=await ops.runBlock(async batch=>{
          const out=batch.alloc(n);
          await batch.dispatch('dit_layout',7,[n,0,1,1,1],
            [batch.put(x),batch.put(ones),out],cost);
          return {x:out};
        },cache('decoder'),undefined,cache('state')));
        if(completed!==count) throw Error('Unfinished block at slot reuse');
        counts.push(count);
      }
      const result=await ops.runBlock(async ()=>({x}));
      if(!result.x.every(v=>v===4)) throw Error('Stale range or resident output');
      return counts;
    });
  } finally {
    ctx.workBudget=target;
    delete queue.submit;
    delete queue.onSubmittedWorkDone;
  }
}, counts=>assert.deepEqual(counts,[4,3,4]));

suite.contract('webgpu/ops', 'qmatmulFwd', async (mul,ops) => {
  const m=131,k=96,n=132;
  const x=Float32Array.from({length:m*k},(_,i)=>(i%7-3)/16);
  const weight=Uint32Array.from({length:n*k/8},(_,i)=>Math.imul(i+1,0x89765431));
  const scales=Float32Array.from({length:n*k/32},(_,i)=>(1+i%11)/128);
  let tiled=false;
  const {y}=await ops.runBlock(async ctx=>{
    const batch={...ctx,dispatch(...args){
      tiled ||= args[0]==='qmatmul_tiled' && args[6]?.TYPE===3;
      return ctx.dispatch(...args);
    }};
    const y=await mul({batch,x,shape:[m,k,n],weight,scales,dtype:'Q4_0'});
    if (ctx.gpu.limits.maxComputeWorkgroupStorageSize>=16896 && !tiled) throw Error('Missing tiled Q4_0');
    return {y};
  });
  let error=0;
  for(let i=0;i<m;i++) for(let j=0;j<n;j++){
    let sum=0;
    for(let t=0;t<k;t++){
      const a=j*k+t, code=(weight[a>>3]<<(28-4*(a%8)))>>28;
      sum+=x[i*k+t]*code*scales[a>>5];
    }
    error=Math.max(error,Math.abs(sum-y[i*n+j]));
  }
  return error;
}, error => assert.equal(error,0));

suite.contract('webgpu/ops', 'qmatmulBwd', async (back,ops) => {
  // Partial M, full tiles in N and K. Vary scales along the backward reduction.
  const m=47,k=128,n=144,shape=[m,k,n];
  const values = (size,mod) => Float32Array.from({length:size},(_,i)=>(i%mod-5)/16);
  const x=values(m*k,13),dy=values(m*n,11);
  const codes=Int8Array.from({length:n*k},(_,i)=>(i*7+Math.floor(i/k))%16-8);
  const packed=Uint8Array.from({length:n*k/2},(_,i)=>(codes[2*i]&15)|(codes[2*i+1]<<4));
  let max=0;
  for(const [dtype,groupSize] of [['FP32',k],['FP16',k],['INT8',k],['INT8',32],['INT8',16],['Q4_0',32]]){
    const scales=Float32Array.from({length:n*k/groupSize},(_,i)=>(i%13+1)/128);
    const w=Float32Array.from(codes,(q,i)=>q*scales[Math.floor(i/groupSize)]);
    const weight=dtype==='FP32'?w:dtype==='FP16'?new Float16Array(w):dtype==='INT8'?codes:packed;
    const opts={shape,dtype,groupSize,weight,scales};
    const y=await ops.qmatmulFwd({...opts,x});
    const {dx}=await back({...opts,dy});
    for(let i=0;i<m;i++){
      const expected=new Float32Array(k);
      for(let j=0;j<n;j++){
        let sum=0;
        for(let l=0;l<k;l++){
          sum+=x[i*k+l]*w[j*k+l];
          expected[l]+=dy[i*n+j]*w[j*k+l];
        }
        max=Math.max(max,Math.abs(y[i*n+j]-sum));
      }
      for(let l=0;l<k;l++)max=Math.max(max,Math.abs(dx[i*k+l]-expected[l]));
    }
  }
  return max;
}, max => assert.equal(max,0));

// Exact dyadic products cover both adapter orientations and partial workgroups.
suite.contract('webgpu/ops', 'qmatmulBwd', async (back,ops) => {
  const m=13,k=48,n=80,rank=16,alpha=8;
  const data = (size,seed) => Float32Array.from({length:size},(_,i)=>((i*seed+Math.floor(i/7))%17-8)/32);
  const x=data(m*k,3),dy=data(m*n,5),a=data(rank*k,7),b=data(n*rank,11);
  const opts={shape:[m,k,n],x,dy,a,b,alpha,rank,weight:new Float32Array(n*k)};
  const {y,xa}=await ops.qmatmulFwd({...opts,saveXA:true});
  const {da,db,dx}=await back({...opts,savedXA:xa});
  const plain=await back(opts);
  const expectedA=new Float32Array(da.length),expectedB=new Float32Array(db.length);
  const expectedX=new Float32Array(dx.length),expectedY=new Float32Array(y.length);
  for(let i=0;i<m;i++) for(let r=0;r<rank;r++){
    let xa=0,dyb=0;
    for(let j=0;j<k;j++) xa+=x[i*k+j]*a[r*k+j];
    for(let j=0;j<n;j++) dyb+=dy[i*n+j]*b[j*rank+r];
    for(let j=0;j<k;j++){
      expectedX[i*k+j]+=0.5*dyb*a[r*k+j];
      expectedA[r*k+j]+=0.5*dyb*x[i*k+j];
    }
    for(let j=0;j<n;j++){
      expectedY[i*n+j]+=0.5*xa*b[j*rank+r];
      expectedB[j*rank+r]+=0.5*xa*dy[i*n+j];
    }
  }
  return [[plain.db,db],[y,expectedY],[dx,expectedX],[da,expectedA],[db,expectedB]]
    .every(([actual,expected])=>actual.every((v,i)=>v===expected[i]));
}, ok=>assert.equal(ok,true));

suite.contract('webgpu/ops','qmatmulFwd',async (mul,ops)=>{
  // Dyadic inputs keep both subgroup and serial sums exactly representable.
  let error=0;
  for(const [m,k,n] of [[1,256,33],[13,288,68],[13,96,1024],[64,104,68],[31,104,64],[64,128,516],
                       [160,96,516],[173,256,512],[256,64,35],[37,52,40]]) {
    const x=Float32Array.from({length:m*k},(_,i)=>(i%11-5)/32);
    const weight=Uint32Array.from({length:n*k/8},(_,i)=>Math.imul(i+3,0x7654321f));
    const scales=Float32Array.from({length:n*k/32},(_,i)=>(i%7+1)/32);
    const bias=Float32Array.from({length:n},(_,i)=>(i%9-4)/8);
    const expected=new Float32Array(m*n);
    for(let i=0;i<m;i++) for(let j=0;j<n;j++){
      let sum=0;
      for(let t=0;t<k;t++){
        const w=j*k+t;
        sum+=x[i*k+t]*((weight[w>>3]<<(28-4*(w%8)))>>28)*scales[w>>5];
      }
      expected[i*n+j]=sum;
    }
    for(const portable of [false,true]){
      const {y}=await ops.runBlock(async ctx=>{
        const gpu=portable?{...ctx.gpu,hasSubgroups:false,hasF16:false}:ctx.gpu;
        const batch={...ctx,gpu,async dispatch(shader,groups,params,buffers,...rest){
          const warp=gpu.hasSubgroups&&gpu.info?.subgroupMinSize===32&&gpu.info.subgroupMaxSize===32;
          if((shader==='qmatmul_warp')!==!!(warp&&m<32&&n<=512)) throw Error('Unexpected subgroup route');
          if(n>=512&&gpu.limits.maxComputeWorkgroupStorageSize>=16896&&shader!=='qmatmul_thin')
            throw Error('Expected tiled Q4_0');
          await ctx.dispatch(shader,groups,params,buffers,...rest);
          // Exercise the same epilogue with y already initialized.
          params=params.slice();
          params[8]=new Uint32Array(new Float32Array([-.5]).buffer)[0];
          params[9]=1;
          await ctx.dispatch(shader,groups,params,buffers,...rest);
        }};
        return {y:await mul({batch,x,shape:[m,k,n],weight,scales,dtype:'Q4_0',bias:portable?null:bias})};
      });
      for(let i=0;i<y.length;i++)
        error=Math.max(error,Math.abs(y[i]-(expected[i]*.5+(portable?0:2*bias[i%n]))));
    }
  }
  return error;
},error=>assert.equal(error,0));

suite.contract('webgpu/ops','withBlockCache',async (withCache,ops)=>{
  const ctx=await ops.getRuntime(),saved=ctx.workBudget;
  let clock=0,delay=1;
  try {
    ctx.workBudget=4e9;
    performance.now=()=>clock+=delay;
    const weight=new Float32Array(1<<18);
    return await withCache({modelDim:1792},async cache=>{
      async function sample(ms) {
        delay=ms;
        await ops.runBlock(async batch=>{
          const x=batch.put(weight),y=batch.alloc(128),z=batch.alloc(128);
          await batch.dispatch('dit_layout',1,[128,0,1,1,1],[x,y,z],256e6);
          return {z};
        },cache('decoder'),undefined,cache('state'));
        return ctx.workBudget;
      }
      return [await sample(190),await sample(175),await sample(12),
        await sample(110),await sample(105),await sample(15)];
    },{weight});
  } finally {delete performance.now;ctx.workBudget=saved;}
},result=>assert.deepEqual(result,[4e9,500e6,4e9,500e6,500e6,500e6]));
