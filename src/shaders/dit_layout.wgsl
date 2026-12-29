// Addition, batched column slice, [B,L,H,D] <-> [B,H,L,D], or row broadcast.
struct Params { start:u32, n:u32, mode:u32, rows:u32, cols:u32, width:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> z:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let i=p.start*128+id.x;
  if(i>=p.n){return;}
  if(p.mode==0){y[i]=x[i]+z[i];return;}
  if(p.mode==1){y[i]=x[i/p.width*p.rows+p.cols+i%p.width];return;}
  if(p.mode==3){y[i]=x[i]+z[i/(p.rows*p.width)*p.width+i%p.width];return;}
  let j=i/p.width;
  let row=j/p.cols%p.rows;
  let col=j%p.cols;
  let batch=j/(p.rows*p.cols);
  y[((batch*p.cols+col)*p.rows+row)*p.width+i%p.width]=x[i];
}

@group(0) @binding(1) var<storage,read> xv:array<vec4f>;
@group(0) @binding(2) var<storage,read> zv:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> yv:array<vec4f>;
@compute @workgroup_size(128)
fn vectors(@builtin(global_invocation_id) id:vec3u) {
  let i=p.start*128+id.x;
  if(i>=p.n){return;}
  if(p.mode==0){yv[i]=xv[i]+zv[i];return;}
  if(p.mode==1){yv[i]=xv[i/p.width*p.rows+p.cols+i%p.width];return;}
  if(p.mode==3){yv[i]=xv[i]+zv[i/(p.rows*p.width)*p.width+i%p.width];return;}
  let j=i/p.width;
  let row=j/p.cols%p.rows;
  let col=j%p.cols;
  let batch=j/(p.rows*p.cols);
  yv[((batch*p.cols+col)*p.rows+row)*p.width+i%p.width]=xv[i];
}
