// Backward tiled GEMM (transA=0, transB=0): Y[M,N] = A[M,K] @ B[K,N],
// where B is row-major [K,N] (weights [N_out, K_in] for dx = dy @ W).
// B loads run along N. Apply each K row’s scale before reduction.
struct Params {
  start:u32, m:u32, n:u32, k:u32, transA:u32, transB:u32,
  dtype:u32, groupSize:u32, hasBias:u32, factor:f32, accumulate:u32
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> a:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<u32>;
@group(0) @binding(3) var<storage,read> scales:array<f32>;
@group(0) @binding(4) var<storage,read> bias:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> y:array<vec4f>;

override TYPE:u32;
// Each invocation computes 4x4 for thin matrices, otherwise 8x8. Pad each K slice by one vector.
const SIDE = 128u;
const BLOCKS = select(2u,1u,SIDE==32u);
const LANES = SIDE/(4u*BLOCKS);
const PITCH = SIDE/4u+1u;
override GROUP32:bool=false;
var<workgroup> left:array<vec4f,16u*PITCH>;
var<workgroup> right:array<vec4f,16u*PITCH>;

fn weights(i:u32)->vec4f {
  if(TYPE==0u){return bitcast<vec4f>(vec4u(b[i],b[i+1u],b[i+2u],b[i+3u]));}
  if(TYPE==1u){return vec4f(unpack2x16float(b[i/2u]),unpack2x16float(b[i/2u+1u]));}
  return vec4f((bitcast<vec4i>(vec4u(b[i/4u]) << vec4u(24u, 16u, 8u, 0u)) >> vec4u(24u)))*scales[select(i/p.groupSize,i/32u,GROUP32)];
}

fn nibbles(word:u32)->vec4f {
  return vec4f(bitcast<vec4i>(vec4u(word)<<vec4u(28u,24u,20u,16u))>>vec4u(28u));
}

@compute @workgroup_size(LANES*LANES)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) id:u32){
  let tile=g.x+p.start;
  let stride=(p.n+SIDE-1u)/SIDE;
  let first=tile/(stride*16u)*16u;
  let height=min(16u,(p.m+SIDE-1u)/SIDE-first);
  let local=tile-first*stride;
  let row=(first+local%height)*SIDE;
  let col=local/height*SIDE;
  let x=id%LANES;
  let z=id/LANES;
  var lo:array<vec4f,8>;
  var hi:array<vec4f,8>;
  for(var t=0u;t<p.k;t+=16u){
    // The small pipeline requires complete K and N tiles. M may have a tail.
    if(id<SIDE){
      let u=t+(id%4u)*4u;
      let j=id/4u;
      let l=(id%4u)*4u*PITCH+j;
      var a0=vec4f(0);var a1=vec4f(0);var a2=vec4f(0);var a3=vec4f(0);
      let m=row+j*4u;
      if(SIDE<128u || u<p.k){
        if(m<p.m){a0=a[(m*p.k+u)/4u];}
        if(m+1u<p.m){a1=a[((m+1u)*p.k+u)/4u];}
        if(m+2u<p.m){a2=a[((m+2u)*p.k+u)/4u];}
        if(m+3u<p.m){a3=a[((m+3u)*p.k+u)/4u];}
      }
      left[l]=vec4f(a0.x,a1.x,a2.x,a3.x);
      left[l+PITCH]=vec4f(a0.y,a1.y,a2.y,a3.y);
      left[l+2u*PITCH]=vec4f(a0.z,a1.z,a2.z,a3.z);
      left[l+3u*PITCH]=vec4f(a0.w,a1.w,a2.w,a3.w);
    }
    // In a 64x64 group every invocation loads both operands.
    if(SIDE==64u || id>=SIDE){
      if(TYPE==3u){
        let lid=id%SIDE;
        let qCol=lid%(SIDE/8u);
        let rBase=(lid/(SIDE/8u))*2u;
        let c=col+qCol*8u;
        for(var dr=0u;dr<2u;dr++){
          let t0=rBase+dr;
          let r=t+t0;
          var v0=vec4f(0);var v1=vec4f(0);
          if(SIDE<128u || (r<p.k && c<p.n)){
            let idx=r*p.n+c;
            let word=b[idx/8u];
            let sc=scales[idx/32u];
            v0=nibbles(word)*sc;
            v1=nibbles(word>>16u)*sc;
          }
          let dst=t0*PITCH+qCol*2u;
          right[dst]=v0;
          right[dst+1u]=v1;
        }
      }else{
        let lid=id%SIDE;
        let c4=lid%(SIDE/4u);
        let rBase=(lid/(SIDE/4u))*4u;
        let c=col+c4*4u;
        for(var dr=0u;dr<4u;dr++){
          let t0=rBase+dr;
          let r=t+t0;
          var v=vec4f(0);
          if(SIDE<128u || (r<p.k && c<p.n)){
            v=weights(r*p.n+c);
          }
          right[t0*PITCH+c4]=v;
        }
      }
    }
    workgroupBarrier();
    for(var t0=0u;t0<16u;t0++){
      let i=t0*PITCH;
      let b0=right[i+x];
      var b1=vec4f(0);
      if(BLOCKS==2u){b1=right[i+x+LANES];}
      for(var h=0u;h<BLOCKS;h++){
        let av=left[i+z+h*LANES];
        for(var r=0u;r<4u;r++){
          lo[h*4u+r]=fma(vec4f(av[r]),b0,lo[h*4u+r]);
          if(BLOCKS==2u){hi[h*4u+r]=fma(vec4f(av[r]),b1,hi[h*4u+r]);}
        }
      }
    }
    workgroupBarrier();
  }
  for(var r=0u;r<4u*BLOCKS;r++){
    let i=row+z*4u+r%4u+(r/4u)*SIDE/2u;
    if(i<p.m){
      for(var c=0u;c<BLOCKS;c++){
        let j=col+x*4u+c*SIDE/2u;
        if(j<p.n){
          var s=select(lo[r],hi[r],c!=0u);
          let index=(i*p.n+j)/4u;
          s*=p.factor;
          if(p.hasBias!=0u){s+=bias[j/4u];}
          if(p.accumulate!=0u){s+=y[index];}
          y[index]=s;
        }
      }
    }
  }
}
