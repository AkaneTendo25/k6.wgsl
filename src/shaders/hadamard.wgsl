struct Params { start:u32, width:u32, regular:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
var<workgroup> h:array<f32,4096>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
  let base=(g.x+p.start)*p.width;
  for(var i=lane;i<p.width;i+=256){ h[i]=x[base+i]; }
  workgroupBarrier();
  for(var s=1u;s<p.width;s*=select(2u,4u,p.regular!=0)){
    if(p.regular!=0){
      // Kronecker factors of the symmetric regular H4 used by ConvRot.
      for(var j=lane;j<p.width/4;j+=256){
        let i=j/s*4*s+j%s;
        let a=h[i]; let b=h[i+s]; let c=h[i+2*s]; let d=h[i+3*s];
        h[i]=a+b+c-d; h[i+s]=a+b-c+d;
        h[i+2*s]=a-b+c+d; h[i+3*s]=-a+b+c+d;
      }
    }else{
      for(var j=lane;j<p.width/2;j+=256){
        let i=j/s*2*s+j%s;
        let a=h[i]; let b=h[i+s];
        h[i]=a+b; h[i+s]=a-b;
      }
    }
    workgroupBarrier();
  }
  for(var i=lane;i<p.width;i+=256){ y[base+i]=h[i]*inverseSqrt(f32(p.width)); }
}
