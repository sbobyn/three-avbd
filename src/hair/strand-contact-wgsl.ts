// Guide/guide contact for StrandSolver (STE-3657). A Jacobi velocity solve before the rod dispatch.
// Every link owns one cell of a segment's expanded box. The first common cell owns the pair.
// Integer additions commute when no bucket overflows. The order of the hash chains is immaterial.
import { CLOSEST_SEGMENT_PARAMS_WGSL } from '../avbd3d/gpu/wgsl-capsule.ts';

import { historyDeclaration, historyStats, clearHistoryStats, historyNormal, historyImpulse } from './strand-contact-history.ts';

export const LINKS_PER_SEGMENT = 27;
export const MAX_BUCKET = 512;
export const CONTACT_COUNTERS = 6;
export const CONTACT_THREADS = 64;

export function contactShader(history = false) {
  const vote = history ? ', priority' : '';
  return /* wgsl */ `
struct Params {
  points: u32, verts: u32, mask: u32, maxBucket: u32,
  invCell: f32, shell: f32, invDt: f32, maxSpeed: f32,
  strength: f32, friction: f32,
}
struct Bucket { head: atomic<u32>, count: atomic<u32> }
struct Delta { x: atomic<i32>, y: atomic<i32>, z: atomic<i32>, contacts: atomic<u32> }
struct Stats {
  contacts: atomic<u32>, speculative: atomic<u32>, overflowBuckets: atomic<u32>,
  dropped: atomic<u32>, overlongSegments: atomic<u32>, correctedVertices: atomic<u32>,${history ? historyStats : ''}
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read> radius: array<f32>;
@group(0) @binding(4) var<storage, read_write> buckets: array<Bucket>;
@group(0) @binding(5) var<storage, read_write> links: array<u32>;
@group(0) @binding(6) var<storage, read_write> delta: array<Delta>;
@group(0) @binding(7) var<storage, read_write> stats: Stats;${history ? historyDeclaration : ''}

const END = 0xffffffffu;
const LINKS = ${LINKS_PER_SEGMENT}u;
// Two incident segments × 27 cells × at most 511 other links × 32768 < 2^31.
const SCALE = 32768.0;

@compute @workgroup_size(${CONTACT_THREADS})
fn clear(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i <= p.mask) {
    atomicStore(&buckets[i].head, END);
    atomicStore(&buckets[i].count, 0u);
  }
  if (i < p.points) {
    atomicStore(&delta[i].x, 0);
    atomicStore(&delta[i].y, 0);
    atomicStore(&delta[i].z, 0);
    atomicStore(&delta[i].contacts, 0u);
  }
  if (i == 0u) {
    atomicStore(&stats.contacts, 0u);
    atomicStore(&stats.speculative, 0u);
    atomicStore(&stats.overflowBuckets, 0u);
    atomicStore(&stats.dropped, 0u);
    atomicStore(&stats.overlongSegments, 0u);
    atomicStore(&stats.correctedVertices, 0u);${history ? clearHistoryStats : ''}
  }
}

fn cell(x: vec3f) -> vec3i { return vec3i(floor(x * p.invCell)); }
fn hash(c: vec3i) -> u32 {
  let u = bitcast<vec3u>(c);
  return ((u.x * 73856093u) ^ (u.y * 19349663u) ^ (u.z * 83492791u)) & p.mask;
}
fn offset(l: u32) -> vec3i { return vec3i(vec3u(l % 3u, l / 3u % 3u, l % LINKS / 9u)); }
fn slot(i: u32, c: vec3i) -> u32 { return i * LINKS + u32(c.x + 3 * c.y + 9 * c.z); }
fn pad(i: u32) -> vec3f { return vec3f(radius[i / p.verts] + 0.5 * p.shell); }
fn lower(i: u32) -> vec3i { return cell(min(pos[i].xyz, pos[i + 1u].xyz) - pad(i)); }
fn upper(i: u32) -> vec3i { return cell(max(pos[i].xyz, pos[i + 1u].xyz) + pad(i)); }
fn activeSegment(i: u32) -> bool {
  return i < p.points && i % p.verts != p.verts - 1u && radius[i / p.verts] > 0.0;
}

@compute @workgroup_size(${CONTACT_THREADS})
fn insert(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (!activeSegment(i)) { return; }
  let lo = lower(i);
  let d = upper(i) - lo;
  if (any(d > vec3i(2))) {
    atomicAdd(&stats.overlongSegments, 1u);
    return;
  }
  for (var z = 0; z <= d.z; z++) {
    for (var y = 0; y <= d.y; y++) {
      for (var x = 0; x <= d.x; x++) {
        let c = vec3i(x, y, z);
        let b = hash(lo + c);
        let l = slot(i, c);
        let n = atomicAdd(&buckets[b].count, 1u);
        if (n >= p.maxBucket) {
          if (n == p.maxBucket) { atomicAdd(&stats.overflowBuckets, 1u); }
          atomicAdd(&stats.dropped, 1u);
          links[l] = END;
        } else {
          links[l] = atomicExchange(&buckets[b].head, l);
        }
      }
    }
  }
}

${CLOSEST_SEGMENT_PARAMS_WGSL}

// The shared closest-segment routine picks one end in the parallel case. For
// parallel overlapping runs that can be two pinned roots. Use the midpoint of
// the shared extent, so the free ends of side-by-side locks also get a vote.
fn params(a: vec3f, u: vec3f, b: vec3f, v: vec3f) -> vec2f {
  let uu = dot(u, u);
  let vv = dot(v, v);
  let n = cross(u, v);
  if (uu > 1e-12 && vv > 1e-12 && dot(n, n) <= 1e-6 * uu * vv) {
    let start = dot(b - a, u) / uu;
    let end = start + dot(u, v) / uu;
    let lo = max(0.0, min(start, end));
    let hi = min(1.0, max(start, end));
    if (lo < hi) {
      let s = 0.5 * (lo + hi);
      return vec2f(s, clamp(dot(a - b + s * u, v) / vv, 0.0, 1.0));
    }
  }
  return closestSegmentParams(a, u, b, v);
}

${history ? historyNormal : ''}// At coincidence there is no separation vector. For crossed locks oppose
// the incoming motion along the common normal. For parallel locks use the
// transverse root separation, then a stable perpendicular if roots coincide.
fn escape(u: vec3f, v: vec3f, roots: vec3f, speed: vec3f) -> vec3f {
  var n = cross(u, v);
  if (dot(n, n) <= 1e-12 * dot(u, u) * dot(v, v)) {
    let d = select(u, v, dot(u, u) < dot(v, v));
    if (dot(d, d) <= 1e-12) { return vec3f(1, 0, 0); }
    n = roots - d * (dot(d, roots) / dot(d, d));
    if (dot(n, n) < 1e-14) {
      n = cross(d, select(vec3f(1, 0, 0), vec3f(0, 1, 0), d.x * d.x > 0.5 * dot(d, d)));
    }
  }
  return normalize(n) * select(1.0, -1.0, dot(n, speed) > 0.0);
}

fn addChange(i: u32, dv: vec3f, weight: f32${history ? ', priority: u32' : ''}) {
  if (weight <= 0.0) { return; }
  let q = ${history ? 'i32(priority) * ' : ''}vec3i(round(dv * (weight * SCALE / p.maxSpeed)));
  atomicAdd(&delta[i].x, q.x);
  atomicAdd(&delta[i].y, q.y);
  atomicAdd(&delta[i].z, q.z);
  atomicAdd(&delta[i].contacts, ${history ? 'priority' : '1u'});
}

// Solve on the interpolated points. Shares are barycentric weight / mass.
// The single normal impulse also limits the friction impulse to mu times it.
fn solvePair(i: u32, j: u32) {
  let a = pos[i];
  let b = pos[j];
  let c = pos[i + 1u];
  let d = pos[j + 1u];
  let width = radius[i / p.verts] + radius[j / p.verts];
  let reach = width + p.shell;
  if (any(max(min(a.xyz, c.xyz), min(b.xyz, d.xyz)) - min(max(a.xyz, c.xyz), max(b.xyz, d.xyz)) > vec3f(reach))) { return; }
  let u = c.xyz - a.xyz;
  let v = d.xyz - b.xyz;
  let st = params(a.xyz, u, b.xyz, v);
  let diff = (a.xyz - b.xyz) + (st.x * u - st.y * v);
  let d2 = dot(diff, diff);
  if (d2 >= reach * reach) { return; }
  let speed = mix(vel[i].xyz, vel[i + 1u].xyz, st.x) - mix(vel[j].xyz, vel[j + 1u].xyz, st.y);
  let dist = sqrt(d2);
  var n = diff / max(dist, 1e-7);
  if (d2 < 1e-14) { n = escape(u, v, pos[i - i%p.verts].xyz - pos[j - j%p.verts].xyz, speed); }
  ${history ? 'let witness = heldNormal(i, j, st, u, v, n, dist, width);\n  n = witness.xyz;\n  ' : ''}let vn = dot(n, speed);
  let depth = width - ${history ? 'select(dist, -dist, dot(diff, n) < 0.0)' : 'dist'};
  // Allow approach to contact in one frame. Inside, recover a fraction
  // of the overlap to avoid kicking the strands apart in dense grooms.
  let desired = depth * p.invDt * select(1.0, 0.3, depth > 0.0);
  ${history ? historyImpulse : 'let impulse = (desired - vn) * p.strength;'}
  if (impulse <= 0.0) { return; }
  let weights = vec4f(1.0 - st.x, st.x, 1.0 - st.y, st.y);
  let m = vec4f(a.w, c.w, b.w, d.w);
  let share = select(vec4f(0), weights / max(m, vec4f(1e-15)), m > vec4f(0));
  let denom = dot(share, weights);
  if (denom <= 1e-12) { return; }
  let tangent = speed - n * vn;
  let correction = impulse * n - tangent * min(1.0, p.friction * impulse / max(length(tangent), 1e-9));
  // Scale once per pair before assigning the endpoint velocities so both
  // sides share the cap, even at a grazing hit next to a pinned root.
  let largest = max(max(share.x, share.y), max(share.z, share.w));
  let scale = max(denom, length(correction) * largest / p.maxSpeed);
  let dv = correction / scale;
  addChange(i, dv, share.x${vote});
  addChange(i + 1u, dv, share.y${vote});
  addChange(j, -dv, share.z${vote});
  addChange(j + 1u, -dv, share.w${vote});
  atomicAdd(&stats.contacts, 1u);
  if (depth < 0.0) { atomicAdd(&stats.speculative, 1u); }
}

@compute @workgroup_size(${CONTACT_THREADS})
fn contacts(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (!activeSegment(i)) { return; }
  // One invocation per potential cell. Only the links written by insert
  // are valid, including after a long segment shrinks on the next step.
  let c = offset(gid.y);
  let lo = lower(i);
  let d = upper(i) - lo;
  if (any(c > d) || any(d > vec3i(2))) { return; }
  let here = lo + c;
  // Each link visits just its predecessors. No pair list is allocated.
  var l = links[i * LINKS + gid.y];
  while (l != END) {
    let j = l / LINKS;
    let other = offset(l);
    l = links[l];
    // At the first common cell, at least one of the two expanded boxes
    // begins here on each axis. Reject duplicates before loading positions.
    if (any(min(c, other) != vec3i(0)) || i / p.verts == j / p.verts) { continue; }
    // Distant cells can hash to the same bucket.
    if (all(lower(j) + other == here)) {
      solvePair(min(i, j), max(i, j));
    }
  }
}

@compute @workgroup_size(${CONTACT_THREADS})
fn applyContacts(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.points) { return; }
  ${history ? 'remember(i);\n  ' : ''}let count = atomicLoad(&delta[i].contacts);
  if (count == 0u || i % p.verts == 0u || pos[i].w <= 0.0) { return; }
  let sum = vec3f(f32(atomicLoad(&delta[i].x)), f32(atomicLoad(&delta[i].y)), f32(atomicLoad(&delta[i].z)));
  let change = sum * (p.maxSpeed / (SCALE * f32(count)));
  let old = vel[i];
  vel[i] = vec4f(old.xyz + change * min(1.0, p.maxSpeed / max(length(change), 1e-10)), old.w);
  atomicAdd(&stats.correctedVertices, 1u);
}
`;
}

export const strandContactWGSL = contactShader();
