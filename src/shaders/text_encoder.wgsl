// Unpack only the selected embedding rows. Same signed lanes as qmatmul_fwd.
struct Params { start:u32, count:u32, dtype:u32, groupSize:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> packed:array<u32>;
@group(0) @binding(2) var<storage,read> scales:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let i=p.start*128+id.x;
  if(i>=p.count){return;}
  if(p.dtype==1){out[i]=unpack2x16float(packed[i/2])[i%2];return;}
  let bits=select(8u,4u,p.dtype==3);
  let lanes=32u/bits;
  out[i]=f32(extractBits(bitcast<i32>(packed[i/lanes]),bits*(i%lanes),bits))*scales[i/p.groupSize];
}

// In-place forward activation avoids allocating backward scratch for the 18944-wide MLP.
@compute @workgroup_size(128)
fn activate(@builtin(global_invocation_id) id:vec3u) {
  let i=p.start*128+id.x;
  if(i>=p.count){return;}
  let x=out[i];
  if(p.dtype==0){out[i]=x/(1+exp(-1.702*x));}
  else {out[i]=x/(1+exp(-x))*scales[i];}
}
