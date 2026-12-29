// Project a row onto a rank-16 adapter. Keep the reduction in input order.
struct Params { start:u32, rows:u32, inner:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<vec4f>;
@group(0) @binding(2) var<storage,read> w:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
override TRANSPOSE:bool;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id:vec3u){
  let index=p.start*32u+id.x;
  let row=index/16u;
  let col=index%16u;
  if(row>=p.rows){return;}
  var acc=0.0;
  let stride=p.inner/4u;
  for(var t=0u;t<stride;t+=4u){
    for(var h=0u;h<4u;h++){
      let i=t+h;
      let a=x[row*stride+i];
      var b:vec4f;
      if(TRANSPOSE){
        b=w[col*stride+i];
      }else{
        for(var j=0u;j<4u;j++){b[j]=w[(i*4u+j)*4u+col/4u][col%4u];}
      }
      for(var j=0u;j<4u;j++){acc+=a[j]*b[j];}
    }
  }
  y[index]=acc;
}
