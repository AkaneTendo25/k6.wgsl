// Both adapter gradients have the form scale * lhs^T @ rhs.
// One invocation owns a 4x4 output block and reuses each input four times.
struct Params { start:u32, m:u32, rows:u32, cols:u32, scale:f32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> lhs:array<vec4f>;
@group(0) @binding(2) var<storage,read> rhs:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> grad:array<vec4f>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id:vec3u){
  let index=p.start*32u+id.x;
  let stride=p.cols/4u;
  let row=index/stride;
  let col=index%stride;
  if(row>=p.rows/4u){return;}
  var acc:array<vec4f,4>;
  var j=0u;
  for(;j+8u<=p.m;j+=8u){
    for(var h=0u;h<8u;h++){
      let a=lhs[(j+h)*(p.rows/4u)+row];
      let b=rhs[(j+h)*stride+col];
      for(var r=0u;r<4u;r++){acc[r]+=a[r]*b;}
    }
  }
  for(;j<p.m;j++){
    let a=lhs[j*(p.rows/4u)+row];
    let b=rhs[j*stride+col];
    for(var r=0u;r<4u;r++){acc[r]+=a[r]*b;}
  }
  for(var r=0u;r<4u;r++){
    grad[(row*4u+r)*stride+col]=p.scale*acc[r];
  }
}
