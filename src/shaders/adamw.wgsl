struct Params { start:u32, n:u32, lr:f32, b1:f32, b2:f32, eps:f32, decay:f32, corr1:f32, corr2:f32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read_write> param:array<f32>;
@group(0) @binding(2) var<storage,read> grad:array<f32>;
@group(0) @binding(3) var<storage,read_write> m:array<f32>;
@group(0) @binding(4) var<storage,read_write> v:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  if(i>=p.n){return;}
  let g=grad[i];
  m[i]=p.b1*m[i]+(1-p.b1)*g;
  v[i]=p.b2*v[i]+(1-p.b2)*g*g;
  param[i]=param[i]*(1-p.lr*p.decay)-p.lr*(m[i]/p.corr1)/(sqrt(v[i]/p.corr2)+p.eps);
}
