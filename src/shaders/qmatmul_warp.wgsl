enable subgroups;

// One fixed-width subgroup owns a column and four rows. Each lane
// consumes eight consecutive weights with their shared Q4_0 scale.
struct Params {
  start:u32, m:u32, n:u32, k:u32, transA:u32, transB:u32,
  dtype:u32, groupSize:u32, hasBias:u32, factor:f32, accumulate:u32
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> a:array<vec4f>;
@group(0) @binding(2) var<storage,read> b:array<u32>;
@group(0) @binding(3) var<storage,read> scales:array<f32>;
@group(0) @binding(4) var<storage,read> bias:array<f32>;
@group(0) @binding(5) var<storage,read_write> y:array<f32>;

fn nibbles(word:u32)->vec4f {
  return vec4f(bitcast<vec4i>(vec4u(word)<<vec4u(28,24,20,16))>>vec4u(28));
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_invocation_id) lane:u32){
  let tile=p.start+g.x;
  let height=(p.m+3)/4;
  let row=tile%height*4;
  let col=tile/height;
  var sum=vec4f(0);
  for(var t=lane*8;t<p.k;t+=256){
    let idx=col*p.k+t;
    let w=b[idx/8];
    let scale=scales[idx/32];
    let lo=nibbles(w)*scale;
    let hi=nibbles(w>>16)*scale;
    for(var r=0u;r<4;r++){
      if(row+r<p.m){
        let off=((row+r)*p.k+t)/4;
        sum[r]+=dot(a[off],lo)+dot(a[off+1],hi);
      }
    }
  }
  let result=subgroupAdd(sum)*p.factor;
  if(lane==0){
    for(var r=0u;r<4;r++){
      if(row+r<p.m){
        let index=(row+r)*p.n+col;
        var value=result[r];
        if(p.hasBias!=0){value+=bias[col];}
        if(p.accumulate!=0){value+=y[index];}
        y[index]=value;
      }
    }
  }
}
