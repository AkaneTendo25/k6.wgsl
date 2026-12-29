// @ts-check
import { parseSafetensorsHeader, streamSafetensorsTensors } from '../io/safetensors.js';
import { quantizeBatchGPU } from '../io/quantize_gpu.js';
import { GpuArena } from '../webgpu/tensor.js';

export const asBlob=x=>x instanceof Blob?x:new Blob([x]);

// Bound CPU staging as well as OPFS part size. Keep non-aligned projections
// in FP32, since the packed kernels require complete groups of 32 per row.
export async function importShards(runtime,store,file,precision,progress) {
  if (!['q4_0','int8'].includes(precision)) throw Error('Unsupported precision');
  const header=await parseSafetensorsHeader(file),{metadata,dataOffset}=header;
  const stem=(file.name??'weights').replace(/\.safetensors$/i,'').replace(/[^\w.-]/g,'_').slice(0,80);
  const names=[], arena=new GpuArena(runtime.gpu.device);
  let entries=[],parts=[],size=0,group;
  async function flush() {
    if (!entries.length) return;
    const name=stem+'.'+precision+'.'+names.length+'.k6w';
    await store.write(name,new Blob(parts),{precision,metadata,entries});
    names.push(name);
    entries=[]; parts=[]; size=0;
  }
  await streamSafetensorsTensors(file,async ({name,shape,data,data_offsets,byteOffset,dtype,last})=>{
    const block=name.match(/.*(?:blocks|layers)\.\d+\./)?.[0]??'shared';
    if (group!==block || size>=96*2**20) await flush();
    group=block;
    if (!data.every(Number.isFinite)) throw Error('Nonfinite weights in '+name);
    const entry={name,shape,offset:size,byteOffset,dtype,format:'f32',bytes:data.byteLength};
    if (data.length && shape.length>=2 && shape.at(-1)%32===0) {
      try {
        const q=await quantizeBatchGPU(arena,[{input:data,format:precision,shape:[data.length/32,32]}],true);
        runtime.maxSubmitWallMs=Math.max(runtime.maxSubmitWallMs,...q.submitWallMs);
        const {weightBytes,scaleBytes}=q.outputs[0];
        parts.push(q.data);
        Object.assign(entry,{format:precision,bytes:weightBytes,scaleBytes});
        size+=scaleBytes;
      } finally { arena.destroyAll(); }
    } else parts.push(data);
    entries.push(entry);
    size+=entry.bytes;
    const end=last?data_offsets[1]:data_offsets[0]+byteOffset+(4<<20);
    progress((dataOffset+end)/file.size);
  },{header,chunkBytes:4<<20});
  await flush();
  return names;
}

export function liteFiles(files,override=[]) {
  if(override.length) {
    const special=f=>['transformer','scheduler'].includes(f.webkitRelativePath.split('/').at(-2));
    files=[...Array.from(files).filter(f=>!special(f)),...Array.from(override).filter(special)];
  }
  const paths=new Set(Array.from(files,f=>f.webkitRelativePath.split('/').slice(-2).join('/')));
  for(const name of ['transformer','vae','audio_vae','vocoder']) {
    for(const file of ['config.json','diffusion_pytorch_model.safetensors']) {
      if(!paths.has(name+'/'+file)) throw Error('Missing '+name+'/'+file);
    }
  }
  for(const file of ['tokenizer/tokenizer.json','tokenizer_2/tokenizer.json','text_encoder_2/model.safetensors',
    ...[1,2,3,4].map(i=>'text_encoder/model-0000'+i+'-of-00005.safetensors')]) {
    if(!paths.has(file)) throw Error('Missing '+file);
  }
  return Array.from(files);
}

// Optional standalone copy for subsequent sessions without folder permission.
// Publish the file list only after closing every part of the checkpoint.
export async function cacheLiteFolder(files,progress) {
  const {OpfsShardStore}=await import('../io/opfs_store.js');
  const store=new OpfsShardStore('lite-source',{maxShardBytes:32<<20});
  const paths=liteFiles(files).map(file=>({file,path:file.webkitRelativePath.split('/').slice(-2).join('/')}))
    .filter(({path})=>path==='scheduler/scheduler_config.json'||
      /^(?:vae|audio_vae|vocoder|transformer)\/(?:config\.json|diffusion_pytorch_model\.safetensors)$|^tokenizer(?:_2)?\/tokenizer\.json$|^text_encoder_2\/model\.safetensors$|^text_encoder\/model-0000[1-4]-of-00005\.safetensors$/.test(path));
  const {quota,usage}=await store.getQuotaEstimate();
  if(quota-usage<paths.reduce((sum,{file})=>sum+file.size,0)) throw Error('Insufficient OPFS quota');
  const entries=[];
  const id=crypto.randomUUID();
  const old=await store.read('folder.k6cache').then(file=>file.text()).catch(e=>{if(e.name!=='NotFoundError') throw e;});
  try {
    for(const {file,path} of paths) {
      progress(path);
      const name=id+'-'+entries.length+'.k6w';
      await store.write(name,file);
      entries.push({name,path,lastModified:file.lastModified});
    }
    await store.write('folder.k6cache',new Blob([JSON.stringify(entries)]));
  } catch(e) {
    for(const {name} of entries) await store.delete(name);
    throw e;
  }
  if(old) for(const {name} of JSON.parse(old)) await store.delete(name);
}

export async function cachedLiteFiles() {
  const {OpfsShardStore}=await import('../io/opfs_store.js');
  const store=new OpfsShardStore('lite-source');
  const manifest=JSON.parse(await (await store.read('folder.k6cache')).text());
  const files=[];
  for(const {name,path,lastModified} of manifest) {
    const file=new File([await store.read(name)],path.split('/').pop(),{lastModified});
    Object.defineProperty(file,'webkitRelativePath',{value:path});
    files.push(file);
  }
  return liteFiles(files);
}
