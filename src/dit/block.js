// @ts-check
import * as ops from '../webgpu/ops.js';

// A tape exists only during recomputation of a single block. Frozen
// conditioning projections never need parameter or time derivatives.
export async function executeBlock(model, inputs, fn, upstream=null, slot=undefined, shared=null, resident=undefined) {
  const {weights,adapter,config:c,videoShape:[batchSize]}=model;
  const gradients=new Map(), tape=[], updates={};
  async function run(batch) {
    const layout=(x,mode,rows=1,cols=1,width=1,z=null)=>
      ops.ditLayout(batch,x,mode,rows,cols,width,z,batchSize);
    const inference=!upstream;
    const add=(x,y)=>layout(x,0,1,1,1,y);
    async function accumulate(x,g) {
      gradients.set(x,gradients.has(x)?await add(gradients.get(x),g):g);
    }
    function record(y,back) {
      if(upstream) tape.push(async()=>{
        if(gradients.has(y)) await back(gradients.get(y));
      });
      return y;
    }
    async function linear(path,x,k,frozen=false) {
      const w=weights[path+'.weight'];
      if(!w) throw Error('Missing weight '+path);
      const opts=w instanceof Float32Array?{weight:w}:w;
      const n=opts.shape?.[0]??opts.weight.length/k;
      const m=adapter?.modules.get(path);
      const useLora=m&&!m.frozen;
      const o={...opts,batch,x,shape:[x.length/k,k,n],bias:weights[path+'.bias'],
        ...(useLora?{a:m.A,b:m.B,alpha:adapter.alpha}:{})};
      const saveXA=upstream && useLora && !frozen;
      const {y,xa}=saveXA ? await ops.qmatmulFwd({...o,saveXA:true}) : {y:await ops.qmatmulFwd(o)};
      if(frozen) return y;
      return record(y,async dy=>{
        const {dx,da,db}=await ops.qmatmulBwd({...o,dy,savedXA:xa});
        await accumulate(x,dx);
        if(useLora) {
          updates[path+'.dA']=da;
          updates[path+'.dB']=db;
        }
      });
    }
    async function unary(op,x,options) {
      const o={...options,batch,x,frozen:true};
      const {y}=await op(o);
      return record(y,async dy=>accumulate(x,(await op({...o,dy})).dx));
    }
    const norm=(x,d,path)=>unary(ops.layernorm,x,{shape:[d],
      weight:weights[path+'.weight'],bias:weights[path+'.bias']});
    const activated=new Map();
    async function modulation(path,t,d) {
      if(!activated.has(t)) activated.set(t,(await ops.activations({batch,x:t,kind:'silu'})).y);
      const h=activated.get(t);
      const y=await linear(path+'.out_layer',h,t.length/batchSize,true);
      const stride=y.length/batchSize;
      const parts=[];
      for(let j=0;j<stride;j+=d) {
        // Cross modulation ends in one gate of the opposite width.
        const width=j===2*d && /\.(va|av)_modulation$/.test(path)?stride-j:d;
        parts.push(await layout(y,1,stride,j,width));
        if(j+width===stride) break;
      }
      return parts;
    }
    async function adapt(x,d,params,i=0) {
      if(inference) return ops.fusedLnAdaLN({batch,x,shape:[d],shift:params[i],scale:params[i+1]});
      return unary(ops.adaln,await norm(x,d),{shape:[d],shift:params[i],scale:params[i+1]});
    }
    async function residual(x,y,gate) {
      const o={batch,x,y,gate,shape:[gate.length/batchSize],frozen:true};
      return record((await ops.adaln(o)).y,async dy=>{
        const {dx,dyBranch}=await ops.adaln({...o,dy});
        await accumulate(x,dx);
        await accumulate(y,dyBranch);
      });
    }
    const hd=c.headDim;
    async function transpose(x,r,s) {
      if(r===1||s===1) return x;
      return record(await layout(x,2,r,s,hd),async dy=>accumulate(x,await layout(dy,2,s,r,hd)));
    }
    async function rotate(x,rope) {
      if(!rope) return x;
      const o={...rope,batch,shape:[hd]};
      return record(await ops.applyRoPE(x,o),async dy=>accumulate(x,
        await ops.applyRoPE(dy,{...o,backward:true})));
    }
    async function attention(p,x,d,kv=x,kd=d,rq=null,rk=rq,keyMask=null) {
      const heads=d/hd,nq=x.length/d/batchSize,nk=kv.length/kd/batchSize;
      async function project(name,input,width,len,rope) {
        let y=await linear(p+'.to_'+name,input,width);
        if(name!=='value') {
          const weight=weights[p+'.'+name+'_norm.weight'];
          if(inference&&hd===64&&weight&&(!rope||rope.table))
            return ops.fusedRmsTranspose({batch,x:y,weight,len,heads,table:rope?.table});
          y=await unary(ops.rmsnorm,y,{shape:[hd],weight});
        }
        return rotate(await transpose(y,len,heads),rope);
      }
      const q=await project('query',x,d,nq,rq);
      const k=await project('key',kv,kd,nk,rk);
      const v=await project('value',kv,kd,nk,null);
      const o={batch,q,k,v,nk,keyMask,shape:[batchSize,heads,nq,hd]};
      let y, stats;
      if (upstream) ({y, stats}=await ops.flashAttentionFwd({...o,returnStats:true}));
      else y=await ops.flashAttentionFwd(o);
      y=record(y,async dy=>{
        const {dq,dk,dv}=await ops.flashAttentionBwd({...o,dy,saved:y,savedStats:stats});
        await accumulate(q,dq);
        await accumulate(k,dk);
        await accumulate(v,dv);
      });
      return linear(p+'.out_layer',await transpose(y,heads,nq),d);
    }
    async function ff(p,x,d,f,params,i) {
      const h=await linear(p+'.feed_forward.net.0.proj',await adapt(x,d,params,i),d);
      const y=await linear(p+'.feed_forward.net.2',await unary(ops.activations,h,{kind:'gelu'}),f);
      return residual(x,y,params[i+2]);
    }
    const outputs=await fn({batch,linear,norm,modulation,adapt,attention,residual,ff,add},inputs);
    if(!upstream) return outputs;
    for(const [name,y] of Object.entries(outputs)) await accumulate(y,upstream[name]);
    for(const back of tape.reverse()) await back();
    for(const [name,x] of Object.entries(inputs)) {
      if(gradients.has(x)) updates[name]=await (upstream[name]&&!outputs[name]
        ?add(upstream[name],gradients.get(x)):gradients.get(x));
    }
    return updates;
  }
  return shared?run(shared):ops.runBlock(run,slot,undefined,resident);
}

// Coalesce short sequences only. Longer sequences release scratch at each
// boundary even if the hidden dimension is small.
export function compact(o) {
  const c=o.config;
  return c.modelDim<=128 && c.numVisualBlocks<=2 && c.numTextBlocks<=1 &&
    o.video.length<=4096 && (o.audio?.length??0)<=2048 && o.text.length<=4096;
}

