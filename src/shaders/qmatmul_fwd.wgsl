// General [M,K] x [K,N] product. Frozen weights are stored as [N,K]
// in forward and [K,N] in backward. Packed lanes match quantize.wgsl.
struct Params {
  start:u32, m:u32, n:u32, k:u32, transA:u32, transB:u32,
  dtype:u32, groupSize:u32, hasBias:u32, factor:f32, accumulate:u32
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> a:array<f32>;
@group(0) @binding(2) var<storage,read> b:array<u32>;
@group(0) @binding(3) var<storage,read> scales:array<f32>;
@group(0) @binding(4) var<storage,read> bias:array<f32>;
@group(0) @binding(5) var<storage,read_write> y:array<f32>;

fn weight(i:u32)->f32{
  if(p.dtype==0){return bitcast<f32>(b[i]);}
  if(p.dtype==1){return unpack2x16float(b[i/2])[i%2];}
  let bits=select(8u,4u,p.dtype==3);
  let count=32u/bits;
  return f32(extractBits(bitcast<i32>(b[i/count]),bits*(i%count),bits))*scales[i/p.groupSize];
}

var<workgroup> left:array<f32,256>;
var<workgroup> right:array<f32,256>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u){
  let tile=p.start+g.x;
  let stride=(p.n+15)/16;
  let row=tile/stride*16+l.y;
  let col=tile%stride*16+l.x;
  let lane=l.y*16+l.x;
  var sum=0.0;
  for(var t=0u;t<p.k;t+=16){
    let u=t+l.x; let v=t+l.y;
    left[lane]=0; right[lane]=0;
    if(row<p.m && u<p.k){left[lane]=a[select(row*p.k+u,u*p.m+row,p.transA!=0)];}
    if(col<p.n && v<p.k){right[lane]=weight(select(v*p.n+col,col*p.k+v,p.transB!=0));}
    workgroupBarrier();
    for(var j=0u;j<16;j++){sum+=left[l.y*16+j]*right[j*16+l.x];}
    workgroupBarrier();
  }
  if(row<p.m && col<p.n){
    let i=row*p.n+col;
    sum*=p.factor;
    if(p.hasBias!=0){sum+=bias[col];}
    if(p.accumulate!=0){sum+=y[i];}
    y[i]=sum;
  }
}
