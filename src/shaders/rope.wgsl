struct Params { start:u32, pairs:u32, halfDim:u32, mode:u32, positions:u32, sign:f32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> pos:array<f32>;
@group(0) @binding(3) var<storage,read> freq:array<vec2f>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  if(i>=p.pairs){return;}
  let j=i%p.halfDim;
  let row=i/p.halfDim;
  let angle=p.sign*pos[(row%p.positions)*3+u32(freq[j].y)]*freq[j].x;
  // Reduce with a split 2*pi so the high product is exact for K6 positions.
  let turns=round(angle*0.159154943091895);
  let reduced=(angle-turns*6.28125)-turns*0.001935307179586477;
  let c=cos(reduced); let s=sin(reduced);
  let a=select(2*i,row*2*p.halfDim+j,p.mode==1 || p.mode==2);
  let b=a+select(1u,p.halfDim,p.mode==1 || p.mode==2);
  if(p.mode>=2){y[a]=c; y[b]=s;}
  else{y[a]=x[a]*c-x[b]*s; y[b]=x[a]*s+x[b]*c;}
}

