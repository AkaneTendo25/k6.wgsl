// X[M,K] @ W[N,K]^T. A workgroup computes 32x32 outputs in 4x4 microtiles.
override bits: u32 = 4;
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4f>;
@group(0) @binding(4) var<uniform> params: vec2u; // first row, sequence length

var<workgroup> a: array<vec4f, 256>;
var<workgroup> b: array<vec4f, 256>;

fn decode(block: u32, part: u32) -> vec4f {
  let word = packed[block * bits + part * bits / 8];
  let shift = vec4u(0, 1, 2, 3) * bits + (part * bits * 4) % 32;
  let signed = bitcast<vec4i>(vec4u(word) << (vec4u(32 - bits) - shift)) >> vec4u(32 - bits);
  return vec4f(signed) * scales[block];
}

@compute @workgroup_size(8, 8)
fn matmul(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) t: vec3u,
          @builtin(local_invocation_index) lane: u32) {
  let row = params.x + g.y * 32;
  let col = g.x * 32;
  var sums: array<vec4f, 4>;
  for (var tile = 0u; tile < 64; tile++) {
    for (var p = lane; p < 256; p += 64) {
      a[p] = x[(row + p / 8) * 512 + tile * 8 + p % 8];
      b[p] = decode((col + p / 8) * 64 + tile, p % 8);
    }
    workgroupBarrier();
    for (var k = 0u; k < 8; k++) {
      let j = t.x * 32 + k;
      let w = mat4x4f(b[j], b[j+8], b[j+16], b[j+24]);
      for (var r = 0u; r < 4; r++) {
        sums[r] += a[t.y * 32 + r * 8 + k] * w;
      }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < 4; r++) {
    out[(row + t.y * 4 + r) * 512 + col / 4 + t.x] = sums[r];
  }
}

// Head-major Q,K,V. One query per lane, 16 keys and values per shared tile.
// Maintain online softmax state without ever materializing an L x L matrix.
@group(0) @binding(5) var<storage, read> keys: array<vec4f>;
@group(0) @binding(6) var<storage, read> values: array<vec4f>;

@compute @workgroup_size(32)
fn attention(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
  let head = g.y * params.y;
  let row = (head + params.x + g.x * 32 + lane) * 16;
  var q: array<vec4f, 16>;
  var acc: array<vec4f, 16>;
  for (var d = 0u; d < 16; d++) { q[d] = x[row + d]; }
  var m = -1e30;
  var denom = 0.0;
  for (var tile = 0u; tile < params.y; tile += 16) {
    for (var p = lane; p < 256; p += 32) {
      let i = (head + tile) * 16 + p;
      a[p] = keys[i];
      b[p] = values[i];
    }
    workgroupBarrier();
    var scores: array<f32, 16>;
    var next = m;
    for (var k = 0u; k < 16; k++) {
      var score = 0.0;
      for (var d = 0u; d < 16; d++) { score += dot(q[d], a[k * 16 + d]); }
      scores[k] = score * 0.125;
      next = max(next, scores[k]);
    }
    let factor = exp(m - next);
    denom *= factor;
    for (var d = 0u; d < 16; d++) { acc[d] *= factor; }
    for (var k = 0u; k < 16; k++) {
      let prob = exp(scores[k] - next);
      denom += prob;
      for (var d = 0u; d < 16; d++) { acc[d] += prob * b[k * 16 + d]; }
    }
    m = next;
    workgroupBarrier();
  }
  for (var d = 0u; d < 16; d++) { out[row + d] = acc[d] / denom; }
}
