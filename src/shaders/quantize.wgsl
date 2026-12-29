// One invocation owns an entire group, including all its packed words.
override bits: u32 = 4;
override sourceType: u32 = 0;
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> weights: array<u32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<uniform> range: vec2u;

fn readFloat(i: u32) -> f32 {
  if (sourceType == 0) { return bitcast<f32>(source[i]); }
  let pair = source[i / 2];
  if (sourceType == 1) { return bitcast<f32>((pair >> (16 * (i % 2))) << 16); }
  return unpack2x16float(pair)[i % 2];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= range.y) { return; }
  let block = id.x + range.x;
  var peak = 0.0;
  for (var i = 0u; i < 32; i++) {
    let value = readFloat(block * 32 + i);
    if (abs(value) > abs(peak)) { peak = value; }
  }
  let limit = 1u << (bits - 1);
  let scale = select(abs(peak) / 127.0, -peak / 8.0, bits == 4);
  scales[block] = scale;
  let divisor = select(scale, 1.0, scale == 0.0);
  let perWord = 32u / bits;
  for (var w = 0u; w < bits; w++) {
    var word = 0u;
    for (var j = 0u; j < perWord; j++) {
      let x = readFloat(block * 32 + w * perWord + j);
      let q = clamp(i32(round(x / divisor)), -i32(limit), i32(limit) - 1);
      word |= (u32(q) & (2 * limit - 1)) << (j * bits);
    }
    weights[block * bits + w] = word;
  }
}

