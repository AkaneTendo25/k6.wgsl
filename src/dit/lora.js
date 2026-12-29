// @ts-check
import { decodeTensor, serializeSafetensors, streamSafetensorsTensors, parseSafetensorsHeader } from '../io/safetensors.js';
import { K6LiteConfig } from './config.js';

function targets(config) {
  const c = { ...new K6LiteConfig(), ...config };
  const dims = new Map();
  function attention(p,d,kv=d) {
    for (const name of ['to_query','to_key','to_value','out_layer'])
      dims.set(p+'.'+name,[name==='to_key'||name==='to_value'?kv:d,d]);
  }
  function block(p,d,f,text=false) {
    if (text) attention(p+'.attn',d);
    else {
      attention(p+'.self_attention',d);
      attention(p+'.cross_attention',d);
    }
    dims.set(p+'.feed_forward.net.0.proj',[d,f]);
    dims.set(p+'.feed_forward.net.2',[f,d]);
  }
  const {modelDim:v,modelDimA:a,ffDim:f,ffDimA:g} = c;
  for (let i=0;i<c.numTextBlocks;i++) {
    if (c.isMultimodal) {
      block('video_text_transformer_blocks.'+i,v,f,true);
      block('audio_text_transformer_blocks.'+i,a,g,true);
    } else block('text_blocks.'+i,v,f,true);
  }
  for (let i=0;i<c.numVisualBlocks;i++) {
    const p = 'visual_transformer_blocks.'+i;
    if (c.isMultimodal) {
      block(p+'.video_dec_block',v,f);
      block(p+'.audio_dec_block',a,g);
      attention(p+'.va_cross_attention',v,a);
      attention(p+'.av_cross_attention',a,v);
    } else block(p,v,f);
  }
  return dims;
}

export const enumerateK6LoraTargets = config => [...targets(config).keys()];
export const loraName = path => 'lora_unet_'+path.replaceAll('.','_');
export const isVideoOnlyLoraPath = path =>
  path.startsWith('text_blocks.') ||
  path.startsWith('video_text_transformer_blocks.') ||
  /^visual_transformer_blocks\.\d+\.(?!audio_dec_block\.|va_cross_attention\.|av_cross_attention\.)/.test(path);

export class LoraAdapter {
  modules = new Map();
  constructor(config,{rank=4,alpha=rank,seed=42,selected,videoOnly=false}={}) {
    const alpha32=Math.fround(alpha);
    if (!Number.isSafeInteger(rank)||rank<1||!Number.isFinite(alpha32)||alpha32<=0)
      throw RangeError('Invalid LoRA rank/alpha');
    this.rank=rank;
    this.alpha=alpha32;
    this.scale=this.alpha/rank;
    const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/2**31-1);
    for (const [path,[k,n]] of targets(config)) {
      if(selected&&!selected.has(path)) continue;
      const frozen=Boolean(videoOnly && !isVideoOnlyLoraPath(path));
      const m=frozen?{k,n,frozen:true}:{k,n};
      for (const [name,size] of [['A',rank*k],['B',n*rank]]) {
        for (const prefix of (selected||frozen?['']:['','d','m','v'])) m[prefix+name]=new Float32Array(size);
      }
      if(!selected) for(let i=0;i<m.A.length;i++) m.A[i]=random()/Math.sqrt(k);
      this.modules.set(path,m);
    }
  }
  *tensors() {
    for(const [path,m] of this.modules) {
      const p=loraName(path)+'.';
      yield [p+'lora_down.weight',{shape:[this.rank,m.k],data:m.A,dtype:'F32'}];
      yield [p+'lora_up.weight',{shape:[m.n,this.rank],data:m.B,dtype:'F32'}];
      yield [p+'alpha',{shape:[],data:new Float32Array([this.alpha]),dtype:'F32'}];
    }
  }
  exportSafetensors(metadata={}) {
    return serializeSafetensors(Object.fromEntries(this.tensors()),{
      'modelspec.sai_model_spec':'1.0.0','modelspec.architecture':'kandinsky6/lora',
      'modelspec.title':'Kandinsky 6 LoRA',ss_base_model_version:'kandinsky6',
      ...metadata,ss_network_module:'networks.lora_kandinsky6',
      ss_network_dim:String(this.rank),ss_network_alpha:String(this.alpha),
    });
  }
  static async fromSafetensors(config,file,{partial=false}={}) {
    const {metadata,tensors,dataOffset}=await parseSafetensorsHeader(file);
    const dims=targets(config);
    if(partial) for(const path of dims.keys())
      if(!tensors[loraName(path)+'.lora_down.weight']) dims.delete(path);
    if(!dims.size) throw Error('Empty LoRA');
    const first=loraName(dims.keys().next().value);
    const rank=Number(metadata.ss_network_dim??tensors[first+'.lora_down.weight']?.shape[0]);
    let alpha=metadata.ss_network_alpha===undefined?undefined:Number(metadata.ss_network_alpha);
    if(Object.keys(tensors).length!==dims.size*3) throw Error('LoRA key count');
    for(const [path,[k,n]] of dims) {
      for(const [key,shape] of Object.entries({'lora_down.weight':[rank,k],'lora_up.weight':[n,rank],alpha:[]})) {
        const t=tensors[loraName(path)+'.'+key];
        if(!t||!['F32','F16','BF16'].includes(t.dtype)||JSON.stringify(t.shape)!==JSON.stringify(shape))
          throw Error('Invalid LoRA tensor '+path+'.'+key);
      }
    }
    if(alpha===undefined) {
      const t=tensors[first+'.alpha'];
      const [a,b]=t.data_offsets;
      const raw=await file.slice(dataOffset+a,dataOffset+b).arrayBuffer();
      alpha=decodeTensor(raw,t.dtype)[0];
    }
    const adapter=new LoraAdapter(config,{rank,alpha,selected:partial?dims:null});
    const expected=new Map(adapter.tensors());
    await streamSafetensorsTensors(file,({name,data,byteOffset,dtype})=>{
      const tol=dtype==='F32'?0:Math.abs(adapter.alpha)*(dtype==='BF16'?2**-7:2**-10)+2**-14;
      if(!data.every(Number.isFinite)||name.endsWith('.alpha')&&Math.abs(data[0]-adapter.alpha)>tol)
        throw Error('Invalid LoRA data '+name);
      expected.get(name).data.set(data,byteOffset/(dtype==='F32'?4:2));
    });
    return adapter;
  }
}
