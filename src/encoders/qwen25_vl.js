// @ts-check
import { transform } from './text_transformer.js';
import { QWEN_CROP_START, QWEN_MAX_CROPPED_LENGTH } from '../tokenizers/bpe_qwen.js';
import { serializeSafetensors, streamSafetensorsTensors } from '../io/safetensors.js';

export class Qwen25VLEncoder {
  constructor(options) {
    this.options={heads:28,kvHeads:4,headDim:128,layers:28,intermediateSize:18944,eps:1e-6,...options};
  }

  async encode(inputIds,{batchSize:B=1,attentionMask,cropStart=QWEN_CROP_START,
    maxCroppedLength=QWEN_MAX_CROPPED_LENGTH,textTokenPadding=this.options.textTokenPadding??false}={}) {
    const ids=Uint32Array.from(inputIds);
    if (B>1&&!attentionMask) throw Error('Batched Qwen requires attentionMask');
    const mask=attentionMask??new Uint8Array(ids.length).fill(1);
    const L=ids.length/B, size=Math.min(L-cropStart,maxCroppedLength,QWEN_MAX_CROPPED_LENGTH);
    if (!Number.isInteger(cropStart)||cropStart<0||!Number.isInteger(size)||size<0)
      throw RangeError('Invalid Qwen crop');
    const {data:full,telemetry,shape:[,,h]}=await transform(this.options,ids,mask,B,false);
    this.peakResidentLayers=telemetry.maxResidentLayers;
    const valid=Array.from({length:B},(_,b)=>Array.from(mask.slice(b*L+cropStart,b*L+cropStart+size),Boolean));
    const packed=B===1&&!textTokenPadding;
    const length=textTokenPadding?size:Math.max(...valid.map(row=>row.filter(Boolean).length));
    const data=new Float32Array(B*length*h);
    const outputMask=packed?null:new Uint8Array(B*length);
    let dst=0;
    for (let b=0;b<B;b++) for (let t=0;t<(packed?size:length);t++) {
      if (packed&&!valid[b][t]) continue;
      if (outputMask) outputMask[dst]=+valid[b][t];
      const start=(b*L+cropStart+t)*h;
      data.set(full.subarray(start,start+h),dst++*h);
    }
    return {data,shape:[B,length,h],attentionMask:outputMask,
      cuSeqlens:Int32Array.from({length:B+1},(_,i)=>i*length),telemetry};
  }
}

export function savePrompt(store,name,{data,shape,pooled,attentionMask}) {
  const [B,L]=shape;
  return store.write(name,serializeSafetensors({
    text_embeds:{dtype:'F32',shape,data},
    pooled_embed:{dtype:'F32',shape:[B,pooled.length/B],data:pooled},
    ...(attentionMask?{attention_mask:{dtype:'U8',shape:[B,L],data:attentionMask}}:{})
  }));
}

export async function loadPrompt(store,name) {
  const tensors=Object.create(null);
  await streamSafetensorsTensors(await store.read(name),({name,shape,dtype,data,byteOffset})=>{
    const expected=name==='attention_mask'?'U8':'F32';
    if (dtype!==expected) throw TypeError('Invalid prompt dtype');
    const Type=dtype==='U8'?Uint8Array:Float32Array;
    const t=tensors[name]??={shape,data:new Type(shape.reduce((a,b)=>a*b,1))};
    t.data.set(new Type(data.buffer),byteOffset/Type.BYTES_PER_ELEMENT);
  },{output:'raw'});
  if (!tensors.text_embeds || !tensors.pooled_embed) throw Error('Prompt requires text_embeds and pooled_embed');
  const {data,shape}=tensors.text_embeds;
  return {data,shape,pooled:tensors.pooled_embed.data,attentionMask:tensors.attention_mask?.data??null};
}
