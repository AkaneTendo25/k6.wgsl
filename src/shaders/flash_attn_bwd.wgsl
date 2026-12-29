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

@group(0) @binding(5) var<storage,read> dy:array<vec4f>;
@group(0) @binding(6) var<storage,read_write> stats:array<vec2f>;
@group(0) @binding(7) var<storage,read_write> grad:array<vec4f>;
@group(0) @binding(8) var<storage,read_write> dv:array<vec4f>;
var<workgroup> dots:array<vec2f,64>;
var<workgroup> coeff:array<vec2f,16>;

// Bind forward output at binding 1. Compute delta once per query.
@compute @workgroup_size(64)
fn delta(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let row=p.start+g.x;
  var sum=0.0;
  for(var d=lane;d<p.width4;d+=64){
    let i=row*p.width4+d;
    sum+=dot(q[i],dy[i]);
  }
  dots[lane]=vec2f(sum,0);
  workgroupBarrier();
  for(var s=32u;s>0;s/=2){
    if(lane<s){dots[lane]+=dots[lane+s];}
    workgroupBarrier();
  }
  if(lane==0){stats[row].y=dots[0].x;}
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let owner=g.x+p.start;
  let col=p.column!=0;
  let ratio=p.heads/p.kvHeads;
  let kvHead=select(owner/p.nq/ratio,owner/p.nk,col);
  let batch=kvHead/p.kvHeads;
  let len=select(p.nk,p.nq*ratio,col);
  let base=select(kvHead*p.nk,kvHead*ratio*p.nq,col);
  let scale=inverseSqrt(f32(4*p.width4));
  var acc:array<vec4f,8>;
  var value:array<vec4f,8>;
  // Column owners visit every query head in their GQA group.
  for(var t=0u;t<len;t+=16){
    let j=t+lane/4;
    let a=select(owner,base+j,col);
    let b=select(base+j,owner,col);
    var sum=vec2f(0);
    if(j<len){
      for(var d=lane%4;d<p.width4;d+=4){
        let u=a*p.width4+d; let w=b*p.width4+d;
        sum+=vec2f(dot(q[u],k[w]),dot(dy[u],v[w]));
      }
    }
    dots[lane]=sum;
    workgroupBarrier();
    if(lane%4==0){
      var c=vec2f(0);
      if(j<len && valid(batch,a%p.nq,b%p.nk)){
        let z=dots[lane]+dots[lane+1]+dots[lane+2]+dots[lane+3];
        let saved=stats[a];
        let prob=exp(z.x*scale-saved.x);
        c=vec2f(prob*scale*(z.y-saved.y),prob);
      }
      coeff[lane/4]=c;
    }
    workgroupBarrier();
    for(var r=0u;r<BLOCKS;r++){
      let d=lane+64*r;
      if(d<p.width4){
        var da=acc[r]; var db=value[r];
        for(var s=0u;s<min(16u,len-t);s++){
          let i=(base+t+s)*p.width4+d;
          if(col){da+=coeff[s].x*q[i]; db+=coeff[s].y*dy[i];}
          else{da+=coeff[s].x*k[i];}
        }
        acc[r]=da; value[r]=db;
      }
    }
    workgroupBarrier();
  }
  for(var r=0u;r<BLOCKS;r++){
    let d=lane+64*r;
    if(d<p.width4){
      grad[owner*p.width4+d]=acc[r];
      if(col){dv[owner*p.width4+d]=value[r];}
    }
  }
}
