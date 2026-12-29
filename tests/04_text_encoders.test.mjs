// @ts-check
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import suite from './index.js';
import { findPython } from './lib/env.mjs';

async function tokens(packet) {
  const {QwenBpeTokenizer,QWEN_PROMPT_TEMPLATE,QWEN_CROP_START,QWEN_MAX_INPUT_LENGTH,
    QWEN_MAX_CROPPED_LENGTH}=await import('/src/tokenizers/bpe_qwen.js');
  const {ClipBpeTokenizer}=await import('/src/tokenizers/bpe_clip.js');
  const q=new QwenBpeTokenizer(packet.q), c=new ClipBpeTokenizer(packet.clip);
  const compact=new QwenBpeTokenizer({...packet.q.model,addedTokens:packet.q.added_tokens});
  const prefix=QWEN_PROMPT_TEMPLATE.split('{}')[0];
  const cases=packet.cases.map(({text})=>{
    const a=q.encodePrompt(text), b=c.encodePrompt(text);
    const raw=q.encode(text);
    return {decoded:q.decode(raw),raw:[...raw],full:[...a.inputIds],mask:[...a.attentionMask],
      unpadded:[...compact.encodePrompt(text,{padToMax:false}).inputIds],
      clip:[...c.encode(text)],clipMask:[...b.attentionMask],crop:a.cropStart};
  });
  return {template:QWEN_PROMPT_TEMPLATE,prefix:q.encode(prefix).length,
    limits:[QWEN_CROP_START,QWEN_MAX_INPUT_LENGTH,QWEN_MAX_CROPPED_LENGTH],cases};
}

async function probe(packet,cachePool) {
  const {Qwen25VLEncoder,savePrompt,loadPrompt}=await import('/src/encoders/qwen25_vl.js');
  const {ClipLEncoder}=await import('/src/encoders/clip_l.js');
  const {OpfsShardStore}=await import('/src/io/opfs_store.js');
  const {clip,dtype,state,ids,mask,heads,kvHeads,layers,intermediateSize}=packet;
  const fp=s=>new Float32Array(Uint8Array.fromBase64(s).buffer);
  const equal=(x,y)=>x.length===y.length&&x.every((v,i)=>v===y[i]);
  function metric(actual,expected) {
    if (!actual.length||actual.length!==expected.length) throw Error('Shape mismatch');
    let xx=0,yy=0,xy=0,max=0;
    for (let i=0;i<actual.length;i++) {
      const x=actual[i],y=expected[i];
      xx+=x*x; yy+=y*y; xy+=x*y;
      max=Math.max(max,Math.abs(x-y));
    }
    return {max,cos:xy/Math.sqrt(xx*yy)};
  }
  const bytes=Uint8Array.fromBase64.bind(Uint8Array);
  function decode({dtype,data,scales}) {
    if (dtype==='FP32') return fp(data);
    return {dtype,weight:bytes(data),scales:scales?fp(scales):undefined};
  }
  // Exercise both an ordinary token table and the row streaming provider.
  function scatter(table,indices,size) {
    function expand(s) {
      const src=bytes(s), stride=src.length/packet.unique.length;
      const out=new Uint8Array(size*stride);
      indices.forEach(([i,id])=>out.set(src.subarray(i*stride,(i+1)*stride),id*stride));
      return out.toBase64();
    }
    return decode({dtype,data:expand(table.data),scales:table.scales?expand(table.scales):undefined});
  }
  const table=state.selected;
  delete state.selected;
  const results=[];
  const expected=fp(packet.hidden);
  for (const prefix of clip?['','text_model.']:['model.','model.language_model.']) {
    const group=clip?'encoder.layers.':'layers.';
    const select=filter=>Object.fromEntries(Object.entries(state).filter(([k])=>filter(k))
      .map(([k,v])=>[prefix+k,decode(v)]));
    const weights=select(k=>!k.startsWith(group));
    if (clip&&!prefix) weights['embeddings.token_embedding.weight']=
      scatter(table,packet.unique.map((id,i)=>[i,id]),49408);
    const loaded=[];
    const encoder=new (clip?ClipLEncoder:Qwen25VLEncoder)({
      heads,kvHeads,layers,intermediateSize,weights,
      loadEmbedding:clip&&prefix?(input)=>scatter(table,
        Array.from(input,(id,i)=>[packet.unique.indexOf(id),i]),input.length):undefined,
      async loadLayer(i) {
        loaded.push(i);
        return select(k=>k.startsWith(group+i+'.'));
      }
    });
    const padded=prefix==='model.language_model.';
    const output=await encoder.encode(ids,{batchSize:2,attentionMask:mask,textTokenPadding:padded});
    if (loaded.join()!==Array.from({length:layers},(_,i)=>i).join()) throw Error('Provider sequence');
    const {shape,telemetry}=output;
    const item={prefix,shape,telemetry};
    if (clip) {
      item.hidden=metric(output.data,expected);
      item.pooled=metric(output.pooled,fp(packet.pooled));
      if (!equal(output.lastHiddenState[0][74],output.pooled.subarray(0,128))) throw Error('First EOS');
    } else {
      const n=padded?8:6;
      item.hidden=metric(output.data,expected.filter((_,i)=>Math.floor(i/512)%8<n));
      if (!equal(output.attentionMask,mask.filter((_,i)=>i%137>=129&&i%137<129+n))||
          !equal(output.cuSeqlens,[0,n,2*n])) throw Error('Cropped mask or lengths');
      if (dtype==='Q4_0'&&padded) {
        const single=await encoder.encode(ids.slice(0,137),{attentionMask:mask.slice(0,137)});
        if (single.attentionMask!==null||single.shape[1]!==6) throw Error('Packed Qwen');
        item.single=metric(single.data,expected.slice(0,6*512));
        const full=await encoder.encode(new Uint32Array(1153).fill(42),{textTokenPadding:true});
        if (full.shape.join()!=='1,1024,512'||!full.data.every(Number.isFinite)) throw Error('Full crop');
        const store=new OpfsShardStore('prompt_test',{maxShardBytes:8192});
        try {
          const pooled=fp(cachePool);
          await savePrompt(store,'test.k6prompt',{...output,pooled});
          const read=await loadPrompt(store,'test.k6prompt');
          if (!equal(read.data,output.data)||!equal(read.shape,shape)||!equal(read.pooled,pooled)||
              !equal(read.attentionMask,output.attentionMask)) throw Error('OPFS round trip');
          item.cache=true;
          item.fullPeak=full.telemetry.peakBytes;
        } finally { await store.clear(); }
      }
    }
    results.push(item);
  }
  return results;
}

suite.browserTest('Offline BPE, streamed Qwen, CLIP and prompt cache',async browser=>{
  const start=performance.now();
  const oracle=spawnSync(findPython(),[
    fileURLToPath(new URL('../tools/oracle_encoders_parity.py',import.meta.url))
  ],{encoding:'utf8',maxBuffer:96<<20,timeout:15000,windowsHide:true});
  assert.equal(oracle.status,0,oracle.error?.message??oracle.stderr);
  console.log('Encoders oracle ms',Math.round(performance.now()-start));
  const [first,...lines]=oracle.stdout.trim().split(/\r?\n/);
  const packet=JSON.parse(first);
  const actual=await browser.evaluateAsync('('+tokens+')('+first+')');
  assert.equal(actual.template,packet.template);
  assert.match(actual.template,/promt.*scren/s);
  assert.deepEqual(actual.limits,[129,1153,1024]);
  assert.equal(actual.prefix,129);
  for (const [i,{raw,full,clip,valid,text}] of packet.cases.entries()) {
    const a=actual.cases[i];
    assert.equal(a.crop,129);
    assert.deepEqual(a.raw,raw);
    assert.equal(a.decoded,text.normalize('NFC'));
    assert.deepEqual(a.full,[...full,...Array(1153-full.length).fill(0)]);
    assert.deepEqual(a.unpadded,full);
    assert.deepEqual(a.mask,Array.from({length:1153},(_,j)=>+(j<full.length)));
    assert.deepEqual(a.clip,clip);
    assert.deepEqual(a.clipMask,Array.from({length:77},(_,j)=>+(j<valid)));
  }
  console.log('Exact tokenizer cases',packet.cases.length);
  assert.equal(lines.length,6);
  let cached=false;
  const cachePool=lines.map(line=>JSON.parse(line)).find(p=>p.clip&&p.dtype==='Q4_0').pooled;
  for (const line of lines) {
    const {clip,dtype}=JSON.parse(line);
    const results=await browser.evaluateAsync('('+probe+')('+line+','+JSON.stringify(cachePool)+')');
    assert.equal(results.length,2);
    for (const item of results) {
      console.log('Encoders',clip?'CLIP':'Qwen',dtype,JSON.stringify(item));
      const {maxResidentLayers,residentLayers,residentBytes,peakBytes,layersLoaded}=item.telemetry;
      assert.ok(maxResidentLayers>0&&maxResidentLayers<=2&&peakBytes>0);
      assert.equal(residentLayers,0);
      assert.equal(residentBytes,0);
      assert.equal(layersLoaded,clip?2:3);
      assert.deepEqual(item.shape,clip?[2,77,128]:[2,item.prefix==='model.'?6:8,512]);
      const limit=dtype==='FP32'?(clip ? .999 : .9999):.995;
      for (const m of [item.hidden,...(clip?[item.pooled]:[]),...(item.single?[item.single]:[])])
        assert.ok(m.cos>limit&&Number.isFinite(m.max));
      cached ||= !!item.cache;
    }
  }
  assert.ok(cached);
});
