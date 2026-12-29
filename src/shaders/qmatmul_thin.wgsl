// Thin Q4_0 forward. Transpose both inputs on the way into shared memory.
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

// Each invocation computes 4x4 at SIDE=32 or 8x8 at SIDE=64. Pad each K slice by one vector.
const SIDE = 128u;
const DEPTH = 16u;
const AV = DEPTH/4u;
const BW = DEPTH/8u;
const BLOCKS = select(2u,1u,SIDE==32u);
const LANES = SIDE/(4u*BLOCKS);
const PITCH = SIDE/4u+1u;
var<workgroup> left:array<vec4f,DEPTH*PITCH>;
var<workgroup> right:array<vec4f,DEPTH*PITCH>;

fn nibbles(word:u32)->vec4f {
  return vec4f(bitcast<vec4i>(vec4u(word)<<vec4u(28,24,20,16))>>vec4u(28));
}

fn storeB(l:u32,a0:vec4f,a1:vec4f,a2:vec4f,a3:vec4f){
  right[l]=vec4f(a0.x,a1.x,a2.x,a3.x);
  right[l+PITCH]=vec4f(a0.y,a1.y,a2.y,a3.y);
  right[l+2u*PITCH]=vec4f(a0.z,a1.z,a2.z,a3.z);
  right[l+3u*PITCH]=vec4f(a0.w,a1.w,a2.w,a3.w);
}

@compute @workgroup_size(LANES*LANES)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) id:u32){
  let tile=g.x+p.start;
  let stride=(p.n+SIDE-1u)/SIDE;
  // Visit a strip of query tiles before moving to the next weight tile.
  let first=tile/(stride*16)*16;
  let height=min(16u,(p.m+SIDE-1u)/SIDE-first);
  let local=tile-first*stride;
  let row=(first+local%height)*SIDE;
  let col=local/height*SIDE;
  let x=id%LANES;
  let z=id/LANES;
  var lo:array<vec4f,8>;
  var hi:array<vec4f,8>;
  for(var t=0u;t<p.k;t+=DEPTH){
    for(var h=id;h<SIDE*DEPTH/16u;h+=LANES*LANES){
      let u=t+h%AV*4;
      let j=h/AV;
      let l=h%AV*4*PITCH+j;
      let m=row+j*4;
      var a0=vec4f(0);var a1=vec4f(0);var a2=vec4f(0);var a3=vec4f(0);
      if(DEPTH>16u || u<p.k){
        if(m<p.m){a0=a[(m*p.k+u)/4];}
        if(m+1<p.m){a1=a[((m+1)*p.k+u)/4];}
        if(m+2<p.m){a2=a[((m+2)*p.k+u)/4];}
        if(m+3<p.m){a3=a[((m+3)*p.k+u)/4];}
      }
      left[l]=vec4f(a0.x,a1.x,a2.x,a3.x);
      left[l+PITCH]=vec4f(a0.y,a1.y,a2.y,a3.y);
      left[l+2u*PITCH]=vec4f(a0.z,a1.z,a2.z,a3.z);
      left[l+3u*PITCH]=vec4f(a0.w,a1.w,a2.w,a3.w);
    }
    if(id<SIDE*DEPTH/32u){
      let j=id/BW;
      let l=id%BW*8*PITCH+j;
      let u=t+id%BW*8;
      let n=col+j*4;
      var w=vec4u(0);
      var s=vec4f(0);
      if((DEPTH>16u || u<p.k) && n<p.n){
        for(var r=0u;r<4;r++){
          let index=(n+r)*p.k+u;
          w[r]=b[index/8];
          s[r]=scales[index/32];
        }
      }
      storeB(l,nibbles(w.x)*s.x,nibbles(w.y)*s.y,nibbles(w.z)*s.z,nibbles(w.w)*s.w);
      w>>=vec4u(16);
      storeB(l+4u*PITCH,nibbles(w.x)*s.x,nibbles(w.y)*s.y,nibbles(w.z)*s.z,nibbles(w.w)*s.w);
    }
    workgroupBarrier();
    for(var t0=0u;t0<DEPTH;t0++){
      let i=t0*PITCH;
      let b0=vec4f(right[i+x]);
      var b1=vec4f(0);
      if(BLOCKS==2u){b1=vec4f(right[i+x+LANES]);}
      for(var h=0u;h<BLOCKS;h++){
        let av=left[i+z+h*LANES];
        for(var r=0u;r<4;r++){
          lo[h*4+r]=fma(vec4f(av[r]),b0,lo[h*4+r]);
          if(BLOCKS==2u){hi[h*4+r]=fma(vec4f(av[r]),b1,hi[h*4+r]);}
        }
      }
    }
    workgroupBarrier();
  }
  for(var r=0u;r<4u*BLOCKS;r++){
    let i=row+z*4+r%4+r/4*SIDE/2u;
    if(i<p.m){
      for(var c=0u;c<BLOCKS;c++){
        let j=col+x*4+c*SIDE/2u;
        if(j<p.n){
          var s=select(lo[r],hi[r],c!=0);
          let index=(i*p.n+j)/4;
          s*=p.factor;
          if(p.hasBias!=0){s+=bias[j/4];}
          if(p.accumulate!=0){s+=y[index];}
          y[index]=s;
        }
      }
    }
  }
}
