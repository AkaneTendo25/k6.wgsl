alias Weight = f32;
// Forward only. Each invocation accumulates two groups of four rows
// and two groups of four columns. Transpose both inputs on the way in.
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
override ROW_SCALE:bool;
// K=16 slices, each padded from 32 to 33 vectors.
var<workgroup> left:array<vec4f,528>;
var<workgroup> right:array<vec4<Weight>,528>;

fn weights(i:u32)->vec4f {
  if(TYPE==0){return bitcast<vec4f>(vec4u(b[i],b[i+1],b[i+2],b[i+3]));}
  if(TYPE==1){return vec4f(unpack2x16float(b[i/2]),unpack2x16float(b[i/2+1]));}
  let w=vec4f((bitcast<vec4i>(vec4u(b[i/4]) << vec4u(24u, 16u, 8u, 0u)) >> vec4u(24u)));
  if(ROW_SCALE){return w;}
  return w*scales[i/p.groupSize];
}

fn nibbles(word:u32)->vec4f {
  return vec4f(bitcast<vec4i>(vec4u(word)<<vec4u(28,24,20,16))>>vec4u(28));
}

fn storeB(l:u32,a0:vec4f,a1:vec4f,a2:vec4f,a3:vec4f){
  right[l]=vec4<Weight>(vec4f(a0.x,a1.x,a2.x,a3.x));
  right[l+33]=vec4<Weight>(vec4f(a0.y,a1.y,a2.y,a3.y));
  right[l+66]=vec4<Weight>(vec4f(a0.z,a1.z,a2.z,a3.z));
  right[l+99]=vec4<Weight>(vec4f(a0.w,a1.w,a2.w,a3.w));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) id:u32){
  let tile=g.x+p.start;
  let stride=(p.n+127)/128;
  // Visit a strip of query tiles before moving to the next weight tile.
  let first=tile/(stride*16)*16;
  let height=min(16u,(p.m+127)/128-first);
  let local=tile-first*stride;
  let row=(first+local%height)*128;
  let col=local/height*128;
  let x=id%16;
  let z=id/16;
  var lo:array<vec4f,8>;
  var hi:array<vec4f,8>;
  for(var t=0u;t<p.k;t+=16){
    let u=t+id%4*4;
    let j=(id%128)/4;
    let l=(id%4)*132+j;
    var a0=vec4f(0);var a1=vec4f(0);var a2=vec4f(0);var a3=vec4f(0);
    if(id<128){
      let m=row+j*4;
      if(u<p.k){
        if(m<p.m){a0=a[(m*p.k+u)/4];}
        if(m+1<p.m){a1=a[((m+1)*p.k+u)/4];}
        if(m+2<p.m){a2=a[((m+2)*p.k+u)/4];}
        if(m+3<p.m){a3=a[((m+3)*p.k+u)/4];}
      }
      left[l]=vec4f(a0.x,a1.x,a2.x,a3.x);
      left[l+33]=vec4f(a0.y,a1.y,a2.y,a3.y);
      left[l+66]=vec4f(a0.z,a1.z,a2.z,a3.z);
      left[l+99]=vec4f(a0.w,a1.w,a2.w,a3.w);
    }else if(TYPE==3){
      if(id%2==0){
        let n=col+j*4;
        var w=vec4u(0);
        var s=vec4f(0);
        if(u<p.k && n<p.n){
          for(var r=0u;r<4;r++){
            let index=(n+r)*p.k+u;
            w[r]=b[index/8];
            s[r]=scales[index/32];
          }
        }
        storeB(l,nibbles(w.x)*s.x,nibbles(w.y)*s.y,nibbles(w.z)*s.z,nibbles(w.w)*s.w);
        w>>=vec4u(16);
        storeB(l+132,nibbles(w.x)*s.x,nibbles(w.y)*s.y,nibbles(w.z)*s.z,nibbles(w.w)*s.w);
      }
    }else{
      let n=col+j*4;
      if(u<p.k && n<p.n){
        a0=weights(n*p.k+u);a1=weights((n+1)*p.k+u);
        a2=weights((n+2)*p.k+u);a3=weights((n+3)*p.k+u);
      }
      storeB(l,a0,a1,a2,a3);
    }
    workgroupBarrier();
    for(var t0=0u;t0<16;t0++){
      let i=t0*33;
      let b0=vec4f(right[i+x]);
      let b1=vec4f(right[i+x+16]);
      for(var h=0u;h<2;h++){
        let av=left[i+z+h*16];
        for(var r=0u;r<4;r++){
          lo[h*4+r]=fma(vec4f(av[r]),b0,lo[h*4+r]);
          hi[h*4+r]=fma(vec4f(av[r]),b1,hi[h*4+r]);
        }
      }
    }
    workgroupBarrier();
  }
  for(var r=0u;r<8;r++){
    let i=row+z*4+r%4+r/4*64;
    if(i<p.m){
      for(var c=0u;c<2;c++){
        let j=col+x*4+c*64;
        if(j<p.n){
          var s=select(lo[r],hi[r],c!=0);
          if(ROW_SCALE){
            let h=j*p.k/p.groupSize;
            let step=p.k/p.groupSize;
            s*=vec4f(scales[h],scales[h+step],scales[h+2*step],scales[h+3*step]);
          }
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

