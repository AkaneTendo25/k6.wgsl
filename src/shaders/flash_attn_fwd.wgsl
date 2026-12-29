// One workgroup per owner, four lanes per score, sixteen scores per tile.
override BLOCKS:u32=1;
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

@group(0) @binding(5) var<storage,read_write> y:array<vec4f>;
@group(0) @binding(6) var<storage,read_write> stats:array<vec2f>;
var<workgroup> dots:array<f32,64>;
var<workgroup> prob:array<f32,16>;
var<workgroup> rescale:f32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let row=g.x+p.start;
  let bh=row/p.nq;
  let base=bh/(p.heads/p.kvHeads)*p.nk;
  let scale=inverseSqrt(f32(4*p.width4));
  var acc:array<vec4f,8>;
  var high=-3.402823e38;
  var denom=0.0;
  for(var t=0u;t<p.nk;t+=16){
    let j=t+lane/4;
    var sum=0.0;
    if(j<p.nk){
      for(var d=lane%4;d<p.width4;d+=4){
        sum+=dot(q[row*p.width4+d],k[(base+j)*p.width4+d]);
      }
    }
    dots[lane]=sum;
    workgroupBarrier();
    if(lane<16){
      let a=lane*4;
      let score=(dots[a]+dots[a+1]+dots[a+2]+dots[a+3])*scale;
      prob[lane]=select(-3.402823e38,score,valid(bh/p.heads,row%p.nq,t+lane));
    }
    workgroupBarrier();
    if(lane==0){
      let old=high;
      for(var s=0u;s<16;s++){high=max(high,prob[s]);}
      rescale=exp(old-high);
      denom*=rescale;
      for(var s=0u;s<16;s++){
        let w=select(exp(prob[s]-high),0.0,prob[s]==-3.402823e38);
        denom+=w; prob[s]=w;
      }
    }
    workgroupBarrier();
    for(var r=0u;r<BLOCKS;r++){
      let d=lane+r*64;
      if(d<p.width4){
        var value=acc[r]*rescale;
        for(var s=0u;s<min(16u,p.nk-t);s++){
          value+=prob[s]*v[(base+t+s)*p.width4+d];
        }
        acc[r]=value;
      }
    }
    workgroupBarrier();
  }
  if(lane==0){
    // A masked row has no valid edges. Store finite neutral statistics.
    rescale=1/max(denom,1.0);
    stats[row]=vec2f(select(0.0,high+log(max(denom,1.0)),denom>0),0);
  }
  workgroupBarrier();
  for(var r=0u;r<BLOCKS;r++){
    let d=lane+r*64;
    if(d<p.width4){y[row*p.width4+d]=acc[r]*rescale;}
  }
}
