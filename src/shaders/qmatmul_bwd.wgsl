// dX_base and dY B use the shared tiled GEMM. Each thread here owns one
// element of dA, dB or dX_lora. Both low-rank intermediates are unscaled.
struct Params { start:u32, m:u32, n:u32, k:u32, r:u32, s:f32, mode:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> lhs:array<f32>;
@group(0) @binding(2) var<storage,read> rhs:array<f32>;
@group(0) @binding(3) var<storage,read_write> grad:array<f32>;
@group(0) @binding(4) var<storage,read_write> dx:array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  var acc=0.0;
  switch p.mode {
    case 0u: {
      if(i>=p.m*p.k){return;}
      for(var j=0u;j<p.r;j++){acc+=lhs[i/p.k*p.r+j]*rhs[j*p.k+i%p.k];}
      dx[i]+=p.s*acc;
    }
    case 1u: {
      if(i>=p.r*p.k){return;}
      for(var j=0u;j<p.m;j++){acc+=lhs[j*p.r+i/p.k]*rhs[j*p.k+i%p.k];}
    }
    default: {
      if(i>=p.n*p.r){return;}
      for(var j=0u;j<p.m;j++){acc+=lhs[j*p.n+i/p.r]*rhs[j*p.r+i%p.r];}
    }
  }
  grad[i]=p.s*acc;
}
