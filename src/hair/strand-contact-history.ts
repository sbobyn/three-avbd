// Optional, short-lived orientation memory for near-coincident guide segments.
// Reconstruct prior normals from 3 pre-step poses instead of allocating a table
// proportional to the number of candidate pairs. Per-point storage is fixed.
export const HISTORY_STEPS = 3;
export const HISTORY_COUNTERS = 4;
export const historyDeclaration = /* wgsl */ `
const HISTORY = ${HISTORY_STEPS}u;
struct Trail { points: array<vec4f, HISTORY> }
@group(0) @binding(8) var<storage, read_write> trail: array<Trail>;
fn unreliable() -> bool {
  return atomicLoad(&stats.dropped) != 0u || atomicLoad(&stats.overlongSegments) != 0u;
}
fn remember(i: u32) {
  let valid = !unreliable();
  for (var k = HISTORY - 1u; k > 0u; k--) {
    trail[i].points[k] = trail[i].points[k - 1u];
  }
  trail[i].points[0] = vec4f(pos[i].xyz, select(0.0, 1.0, valid));
}
`;

export const historyStats = /* wgsl */ `
  tracked: atomic<u32>, reversals: atomic<u32>, retained: atomic<u32>, smoothed: atomic<u32>,
`;

export const clearHistoryStats = /* wgsl */ `
    atomicStore(&stats.tracked, 0u);
    atomicStore(&stats.reversals, 0u);
    atomicStore(&stats.retained, 0u);
    atomicStore(&stats.smoothed, 0u);
`;

export const historyNormal = /* wgsl */ `
fn interior(st: vec2f) -> bool {
  return all(st > vec2f(0.005)) && all(st < vec2f(0.995));
}

// A change of side is only meaningful while both features are interior.
// Let go at a tip, on separation, on fill loss, or after a large turn.
// History does not expand the live broadphase and cannot catch tunnelling
// between two samples wholly outside the contact shell.
fn heldNormal(i: u32, j: u32, st: vec2f, u: vec3f, v: vec3f, raw: vec3f, dist: f32, width: f32) -> vec4f {
  if (dist >= width || !interior(st) || unreliable()) { return vec4f(raw,0); }
  var normal = raw;
  var reversed = false;
  var observed = false;
  var widest = dist*dist;
  for (var k = 0u; k < HISTORY; k++) {
    let a = trail[i].points[k];
    if (a.w == 0.0) { break; }
    let b = trail[j].points[k].xyz;
    let s = trail[i+1u].points[k].xyz - a.xyz;
    let t = trail[j+1u].points[k].xyz - b;
    let su = dot(s,u);
    let tv = dot(t,v);
    if (su <= 0.0 || tv <= 0.0 || su*su < 0.75*dot(s,s)*dot(u,u) || tv*tv < 0.75*dot(t,t)*dot(v,v)) { break; }
    let old = params(a.xyz,s,b,t);
    if (!interior(old)) { break; }
    let d = (a.xyz - b) + (old.x * s - old.y * t);
    let sd = dot(d,d);
    if (sd >= (width+p.shell)*(width+p.shell)) { break; }
    if (sd < 1e-14) { continue; }
    observed = true;
    let earlier = d * inverseSqrt(sd);
    let align = dot(earlier,raw);
    if (k == 0u) {
      atomicAdd(&stats.tracked, 1u);
      if (align < -0.7) { atomicAdd(&stats.reversals, 1u); }
    }
    if (dist < 1e-7) {
      if (sd >= widest) { normal = earlier; }
    } else if (abs(align) < 0.7) {
      break;
    } else {
      if (k == 0u && align > 0.7 && align < 0.99995) {
        normal = normalize(mix(raw, earlier, 0.25));
      }
      // Use the widest observation, including the current one. After
      // recovery, two near-zero samples on the wrong side must not
      // reverse the impulse again when the old witness ages out.
      if (sd >= widest) {
        reversed = align < 0.0;
        normal = select(raw, -raw, reversed);
      }
    }
    widest = max(sd, widest);
    if (sd >= width*width) { break; }
  }
  // A short run of deep overlaps is an ambiguous witness, especially
  // just after recovering to the correct side. Never let a nearly spent
  // history turn an escaping pair back across the contact a second time.
  if (reversed && widest < width*width && dist > 0.1*width) {
    normal = raw;
    reversed = false;
  }
  if (reversed) { atomicAdd(&stats.retained, 1u); }
  else if (any(normal != raw)) { atomicAdd(&stats.smoothed, 1u); }
  return vec4f(normal, select(0.0, 1.0, observed));
}
`;

export const historyImpulse = /* wgsl */ `// An established interior pair on course to exchange sides in one
  // frame gets the same closure damping as three under-relaxed sweeps.
  // Keep both the penetration bias and final speed cap unchanged.
  let closing = max(0.0, -vn - max(0.0, dot(diff, n)) * p.invDt);
  let extra = p.strength * (1.0 - p.strength) * (2.0 - p.strength);
  // A crossing gets two votes among crowded neighbours. No change
  // for isolated pairs. 2 * 2 * 27 * 511 * 32768 still fits in i32.
  let priority = select(1u, 2u, witness.w > 0.0 && (closing > 0.0 || dot(diff,n) < 0.0));
  let impulse = (desired - vn) * p.strength + witness.w * extra * closing;`;
