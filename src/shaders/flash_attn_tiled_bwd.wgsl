enable subgroups;

struct Params {
  start:u32, heads:u32, kvHeads:u32, nq:u32, nk:u32, width4:u32,
  frame:u32, pairMask:u32, queryMask:u32, keyMask:u32, column:u32
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> q:array<vec4f>;
@group(0) @binding(2) var<storage,read> k:array<vec4f>;
@group(0) @binding(3) var<storage,read> v:array<vec4f>;
@group(0) @binding(4) var<storage,read> mask:array<u32>;

fn valid(batch:u32,i:u32,j:u32)->bool{
  if(i>=p.nq || j>=p.nk){return false;}
  if(p.frame!=0 && j/p.frame>i/p.frame){return false;}
  if(p.queryMask!=0 && mask[p.queryMask+batch*p.nq+i]==0){return false;}
  if(p.keyMask!=0 && mask[p.keyMask+batch*p.nk+j]==0){return false;}
  return p.pairMask==0 || mask[p.pairMask+(batch*p.nq+i)*p.nk+j]!=0;
}

@group(0) @binding(5) var<storage,read> dy:array<vec4f>;
@group(0) @binding(6) var<storage,read_write> stats:array<vec2f>;
@group(0) @binding(7) var<storage,read_write> grad:array<vec4f>;
@group(0) @binding(8) var<storage,read_write> dv:array<vec4f>;

// A tile owns either query rows or KV columns. Two or four lanes cooperate on
// each dot product. The streamed panel is reused by all 32 owners.
override WIDTH:u32;
override COLUMN:u32;
override MASKED:u32;
const ROWS=32u;
const PART=8u;
const PANEL=256u;
var<workgroup> left:array<vec4f,PANEL>;
var<workgroup> right:array<vec4f,PANEL>;
var<workgroup> saved:array<vec2f,PANEL/16>;
var<workgroup> nextRow:atomic<u32>;

@compute @workgroup_size(ROWS*WIDTH/PART)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) id:u32,
        @builtin(subgroup_invocation_id) sid:u32,@builtin(subgroup_size) size:u32){
  let lanes=WIDTH/PART;
  let col=COLUMN!=0;
  let ratio=p.heads/p.kvHeads;
  let count=select(p.nq,p.nk,col);
  let length=select(p.nk,p.nq*ratio,col);
  let stride=(count+ROWS-1)/ROWS;
  let tile=p.start+g.x;
  let head=tile/stride;
  let kvHead=select(head/ratio,head,col);
  let batch=kvHead/p.kvHeads;
  let base=select(kvHead*p.nk,kvHead*ratio*p.nq,col);
  var first=0u;
  if(sid==0){first=atomicAdd(&nextRow,size/lanes);}
  let i=tile%stride*ROWS+subgroupBroadcastFirst(first)+sid/lanes;
  let owner=head*count+min(i,count-1);
  let lane=sid%lanes;
  let scale=inverseSqrt(f32(4*WIDTH));
  var a:array<vec4f,PART>;
  var b:array<vec4f,PART>;
  var acc:array<vec4f,PART>;
  var value:array<vec4f,PART>;
  var rowStats=vec2f(0);
  if(!col){rowStats=stats[owner];}
  for(var r=0u;r<PART;r++){
    let idx=owner*WIDTH+lane+r*lanes;
    if(col){a[r]=k[idx];b[r]=v[idx];}
    else{a[r]=q[idx];b[r]=dy[idx];}
  }
  // For dK/dV, consecutive query heads in the same GQA group form
  // a single stream. Mask indices restart at each query head.
  let block=PANEL/WIDTH;
  for(var t=0u;t<length;t+=block){
    let n=min(block,length-t);
    for(var r=id;r<n*WIDTH;r+=ROWS*WIDTH/PART){
      let idx=(base+t)*WIDTH+r;
      if(col){left[r]=q[idx];right[r]=dy[idx];}
      else{left[r]=k[idx];right[r]=v[idx];}
    }
    if(col && id<n){saved[id]=stats[base+t+id];}
    workgroupBarrier();
    for(var j=0u;j<n;j++){
      var sx=vec4f(0);var sy=vec4f(0);
      for(var r=0u;r<PART;r++){
        let idx=j*WIDTH+lane+r*lanes;
        sx=fma(a[r],left[idx],sx);
        sy=fma(b[r],right[idx],sy);
      }
      var z=vec2f(dot(sx,vec4f(1)),dot(sy,vec4f(1)));
      if(lanes==4){z+=subgroupShuffleXor(z,2);}
      z+=subgroupShuffleXor(z,1);
      if(col){rowStats=saved[j];}
      var prob=exp(z.x*scale-rowStats.x);
      if(MASKED!=0 && !valid(batch,select(i,(t+j)%p.nq,col),select(t+j,i,col))){prob=0;}
      let ds=prob*scale*(z.y-rowStats.y);
      for(var r=0u;r<PART;r++){
        let idx=j*WIDTH+lane+r*lanes;
        acc[r]+=ds*left[idx];
        if(col){value[r]+=prob*right[idx];}
      }
    }
    workgroupBarrier();
  }
  if(i<count){
    for(var r=0u;r<PART;r++){
      let idx=owner*WIDTH+lane+r*lanes;
      grad[idx]=acc[r];
      if(col){dv[idx]=value[r];}
    }
  }
}
