// 3D collision detection on the GPU, structured like the 2D pipeline
// (../../avbd2d/gpu/wgsl-collision.ts):
//
// - broadphase: uniform 3D grid (counting sort by atomics + prefix scan) and pair emission,
//   oversized bodies (the ground) tested brute-force, connected pairs skipped;
// - contacts: box-box SAT with face clipping (up to 8 contacts, a port of ../ref/collide.ts)
//   and sphere contacts, written as a pair record plus its contact points. Each point is
//   warm-started from last step's point with the same feature in the same pair, found
//   through a hash table of last step's pairs.

import { BODY_LIFECYCLE_WGSL, BOX_DEPTH_WITNESS_FEATURE, C_GEOMETRY_PAIRS, C_STAGED, CONTACT_PROJECTION_WGSL, contactBasis, floorContactPenalty, PRELUDE_3D, REUSE_ANG_TOL, REUSE_LIN_TOL, SHAPE_GEOMETRY, SHAPE_PARTICLE } from './layout.ts';
import { CAPSULE_WGSL } from './wgsl-capsule.ts';
import { CAPSULE_AND_HULL_WGSL } from './wgsl-capsule-hull.ts';
import { HULL_WGSL, ROLLING_CYLINDER_WGSL } from './wgsl-hull.ts';

/**
 * Per-body reference poses for contact reuse: a body that has moved or turned beyond the
 * tolerance since its reference pose takes its current pose as the new reference and records
 * the step in inertialPos.w. A pair whose contact points were computed no earlier than both
 * bodies' last move can keep them (narrowphase, FLAG_REUSE_CONTACTS).
 */
export const refsWGSL = /* wgsl */ `
${PRELUDE_3D}
${BODY_LIFECYCLE_WGSL}

struct RefPose {
  pos: vec4f,
  rot: vec4f,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> refs: array<RefPose>;

@compute @workgroup_size(64)
fn updateRefs(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i)) { return; }
  let pos = bodies[i].pos.xyz;
  let rot = bodies[i].rot;
  let last = refs[i];
  // A zero quaternion marks a body without a reference yet
  let moved = dot(last.rot, last.rot) == 0.0
    || length(pos - last.pos.xyz) > ${REUSE_LIN_TOL}
    || length(qsub(rot, last.rot)) > ${REUSE_ANG_TOL};
  if (moved) {
    refs[i] = RefPose(vec4f(pos, 0.0), rot);
    bodies[i].inertialPos.w = bitcast<f32>(params.step);
  }
}
`;

export const IGNORE_PAIRS_WGSL = /* wgsl */ `
/** Binary search of the (hi, lo) no-collide list; false if every connecting joint has broken. */
fn ignored(hi: u32, lo: u32) -> bool {
  let base = params.largeCount;
  var first = 0u;
  var count = params.noCollideCount;
  while (count > 0u) {
    let step = count / 2u;
    let mid = first + step;
    let mh = statics[base + 3u * mid];
    let ml = statics[base + 3u * mid + 1u];
    if (mh < hi || (mh == hi && ml < lo)) {
      first = mid + 1u;
      count -= step + 1u;
    } else {
      count = step;
    }
  }
  for (var k = first; k < params.noCollideCount; k++) {
    if (statics[base + 3u * k] != hi || statics[base + 3u * k + 1u] != lo) { break; }
    let j = statics[base + 3u * k + 2u];
    if (j == 0xffffffffu) { return true; }
    if (joints[j].penLin.w != 0.0 || joints[j].penAng.w != 0.0) { return true; }
  }
  return false;
}

`;

/** The routing variant's constants (WORLD_COLLIDERS_DESIGN §4.3, STE-3343 WC-4; ./wgsl-geometry.ts). */
const GEOMETRY_ROUTING_CONSTANTS = /* wgsl */ `
const SHAPE_GEOMETRY = ${SHAPE_GEOMETRY}.0;
const C_GEOMETRY_PAIRS = ${C_GEOMETRY_PAIRS}u;
const C_STAGED = ${C_STAGED}u;`;

/** A pair with a geometry body goes to the top of the pair buffer, counted in C_GEOMETRY_PAIRS. */
const GEOMETRY_ROUTING = /* wgsl */ `
  // A geometry pair (a static mesh): geometryContacts' region, from the top of the pair buffer down
  if (bodies[a].angVel.w < SHAPE_GEOMETRY + 0.5 || bodies[b].angVel.w < SHAPE_GEOMETRY + 0.5) {
    let k = atomicAdd(&counters[C_GEOMETRY_PAIRS], 1u);
    if (k >= params.pairCapacity) {
      atomicOr(&counters[C_OVERFLOW], 1u);
      return;
    }
    pairs[params.pairCapacity - 1u - k] = vec2u(a, b);
    return;
  }`;

/**
 * The broadphase module; with `particles` (a solver with a particle region, DEFORMABLES_DESIGN §5),
 * a particle is a sphere of its radius and no pair of two particles is emitted. Without, the text
 * is what every rigid-only solver compiled before. With `speculative` (particles only; STE-3655,
 * SKELETON_COUPLING_DESIGN §3.4) a dynamic particle and a fixed body are paired within
 * Params.up.w (GpuParams3D.particleContactDistance) of touching; the host pads the grid cells by it.
 * With `geometry` (a solver that has had a geometry body, STE-3343 WC-4) pairs with one go to the
 * geometry region instead (GEOMETRY_ROUTING); without, the text is what it was.
 */
export const makeBroadphaseWGSL = (particles: boolean, speculative = false, geometry = false): string => /* wgsl */ `
${PRELUDE_3D}
${BODY_LIFECYCLE_WGSL}${particles ? `
const SHAPE_PARTICLE = ${SHAPE_PARTICLE}.0;` : ''}${geometry ? GEOMETRY_ROUTING_CONSTANTS : ''}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
// Grid: bucketStart[tableMask + 2] | cursor[tableMask + 1] | sorted[bodies] | cell[3 * bodies]
@group(0) @binding(2) var<storage, read_write> grid: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
// Static: large body indices[largeCount] | noCollide (hi, lo, joint) triples, sorted by (hi, lo)
@group(0) @binding(5) var<storage, read> statics: array<u32>;
@group(0) @binding(6) var<storage, read> joints: array<Joint>;
// Per body: its collision groups and the groups it collides with (GpuSolver3D.setFilters)
@group(0) @binding(7) var<storage, read> filters: array<vec2u>;

@compute @workgroup_size(1)
fn beginFrame() {
  // Last step's pairs and contacts become "previous" (they sit in the other ping-pong buffers)
  atomicStore(&counters[C_PREV_MANIFOLDS], min(atomicLoad(&counters[C_MANIFOLDS]), params.manifoldCapacity));
  atomicStore(&counters[C_PREV_CONTACTS], min(atomicLoad(&counters[C_CONTACTS]), params.contactCapacity));
  atomicStore(&counters[C_MANIFOLDS], 0u);
  atomicStore(&counters[C_CONTACTS], 0u);
  if ((params.flags & FLAG_REUSE_MANIFOLDS) == 0u) { atomicStore(&counters[C_PAIRS], 0u); }
  atomicStore(&counters[C_OVERFLOW], 0u);
  atomicStore(&counters[C_CLASHES], 0u);
  atomicStore(&counters[C_NUM_COLORS], 0u);${geometry ? `
  atomicStore(&counters[C_GEOMETRY_PAIRS], 0u);
  atomicStore(&counters[C_STAGED], 0u);` : ''}
}

fn radius(i: u32) -> f32 {
  return bodies[i].moment.w;
}

fn isLarge(i: u32) -> bool {
  return radius(i) > params.maxSmallRadius;
}

fn levelOf(i: u32) -> u32 {
  return select(0u, 1u, radius(i) > params.fineGrid.y);
}

fn cellAt(i: u32, level: u32) -> vec3i {
  let size = select(params.fineGrid.x, params.cellSize, level == 1u);
  return vec3i(floor(bodies[i].pos.xyz / size));
}

fn cellHash(c: vec3i, level: u32) -> u32 {
  return ((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u) ^ (level * 2654435769u)) & params.tableMask;
}

@compute @workgroup_size(64)
fn gridCount(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i) || isLarge(i)) { return; }
  let c = cellAt(i, levelOf(i));
  for (var k = 0u; k < 3u; k++) { atomicStore(&grid[params.gridCellOffset + 3u * i + k], bitcast<u32>(c[k])); }
  atomicAdd(&grid[cellHash(c, levelOf(i))], 1u);
}

@compute @workgroup_size(64)
fn gridScatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i) || isLarge(i)) { return; }
  let h = cellHash(cellAt(i, levelOf(i)), levelOf(i));
  let slot = atomicLoad(&grid[h]) + atomicAdd(&grid[params.gridCursorOffset + h], 1u);
  atomicStore(&grid[params.gridSortedOffset + slot], i);
}

${IGNORE_PAIRS_WGSL}

/** Body i as the broadphase sees it: world axes and half extents (a sphere: its radius). */
struct Shape {
  ax: array<vec3f, 3>,
  h: vec3f,
  sphere: bool,
}

fn shapeOf(i: u32) -> Shape {
  let q = bodies[i].rot;
  var s: Shape;
  s.h = bodies[i].size.xyz * 0.5;
  s.sphere = bodies[i].angVel.w == SHAPE_SPHERE${particles ? ' || bodies[i].angVel.w == SHAPE_PARTICLE' : ''};
  s.ax[0] = qrotate(q, vec3f(1.0, 0.0, 0.0));
  s.ax[1] = qrotate(q, vec3f(0.0, 1.0, 0.0));
  s.ax[2] = qrotate(q, vec3f(0.0, 0.0, 1.0));
  return s;
}

/** Half width of a shape along unit axis n. */
fn extent(s: Shape, n: vec3f) -> f32 {
  if (s.sphere) { return s.h.x; }
  return s.h.x * abs(dot(n, s.ax[0])) + s.h.y * abs(dot(n, s.ax[1])) + s.h.z * abs(dot(n, s.ax[2]));
}

/** Half extents of a shape's world-space bounding box. */
fn aabbHalf(s: Shape) -> vec3f {
  if (s.sphere) { return vec3f(s.h.x); }
  return abs(s.ax[0]) * s.h.x + abs(s.ax[1]) * s.h.y + abs(s.ax[2]) * s.h.z;
}

/**
 * A face axis of either shape separates them by more than 1 mm (d: centre A minus centre B).
 * The narrowphase rejects any pair a separating axis finds (it tests these axes and the edge
 * axes), so this only drops pairs it would drop; the millimetre keeps round-off out of it.
 */
fn faceSeparated(A: Shape, B: Shape, d: vec3f${speculative ? ', pad: f32' : ''}) -> bool {
  for (var k = 0u; k < 3u; k++) {
    if (abs(dot(d, A.ax[k])) - extent(A, A.ax[k]) - extent(B, A.ax[k]) > 1e-3${speculative ? ' + pad' : ''}) { return true; }
    if (abs(dot(d, B.ax[k])) - extent(A, B.ax[k]) - extent(B, B.ax[k]) > 1e-3${speculative ? ' + pad' : ''}) { return true; }
  }
  return false;
}

/** What the pair tests need of the body a findPairs thread starts from, loaded once. */
struct Probe {
  index: u32,
  pos: vec3f,
  radius: f32,
  aabb: vec3f,
  dynamic: bool,
  shape: Shape,
}

fn probeOf(i: u32) -> Probe {
  let shape = shapeOf(i);
  return Probe(i, bodies[i].pos.xyz, radius(i), aabbHalf(shape), bodies[i].size.w > 0.0, shape);
}

${speculative ? /* wgsl */ `/** Params.up.w for a pair of a dynamic particle and a fixed body (either way round), else 0. */
fn speculativePad(i: u32, dynamicI: bool, j: u32) -> f32 {
  let dynamicJ = bodies[j].size.w > 0.0;
  let particleI = bodies[i].angVel.w == SHAPE_PARTICLE;
  let particleJ = bodies[j].angVel.w == SHAPE_PARTICLE;
  return select(0.0, params.up.w, (particleI && dynamicI && !dynamicJ) || (particleJ && dynamicJ && !dynamicI));
}

` : ''}fn testPair(P: Probe, j: u32) {
  if (!bodyEnabled(j)) { return; }${particles ? `
  // Particles collide with rigid bodies only (particle-particle contact waits for D8)
  if (bodies[j].angVel.w == SHAPE_PARTICLE && bodies[P.index].angVel.w == SHAPE_PARTICLE) { return; }` : ''}
  if (!P.dynamic && bodies[j].size.w <= 0.0) { return; }
  // Each in a group the other collides with
  let fi = filters[P.index];
  let fj = filters[j];
  if ((fi.x & fj.y) == 0u || (fj.x & fi.y) == 0u) { return; }${speculative ? `
  // Speculative particle contacts: a dynamic particle and a fixed body are paired within Params.up.w
  let pad = speculativePad(P.index, P.dynamic, j);` : ''}
  let d = P.pos - bodies[j].pos.xyz;
  let r = P.radius + radius(j)${speculative ? ' + pad' : ''};
  if (dot(d, d) > r * r) { return; }
  // Bounding spheres of boxes overlap far more often than the boxes do (neighbouring
  // columns, rows of bricks); world AABBs are a cheap, conservative second test (with a
  // small pad for f32 round-off), and face axes a third: rings of bricks and piles sent
  // 48-72% of their pairs to the narrowphase only to be found apart.
  let B = shapeOf(j);
  if (any(abs(d) > P.aabb + aabbHalf(B) + vec3f(1e-4${speculative ? ' + pad' : ''}))) { return; }
  if (faceSeparated(P.shape, B, d${speculative ? ', pad' : ''})) { return; }
  let a = max(P.index, j);
  let b = min(P.index, j);
  if (ignored(a, b)) { return; }${geometry ? GEOMETRY_ROUTING : ''}
  let slot = atomicAdd(&counters[C_PAIRS], 1u);
  if (slot >= params.pairCapacity) {
    atomicOr(&counters[C_OVERFLOW], 1u);
    return;
  }
  pairs[slot] = vec2u(a, b);
}

/**
 * Only dynamic bodies probe: a pair with a fixed body (or one sleeping as fixed) is emitted
 * from its dynamic body. Fixed invocations return before loading shapes or scanning the grid,
 * without a probe-list allocation, atomic append or indirect-argument dispatch. Their pairs with
 * the large dynamic bodies, which scan no grid, are findFixedLarge's.
 */
@compute @workgroup_size(64)
fn findPairs(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i) || bodies[i].size.w <= 0.0) { return; }
  let small = !isLarge(i);
  let P = probeOf(i);
  if (small) {
    let ownLevel = levelOf(i);
    let lastLevel = select(0u, 1u, params.fineGrid.x < params.cellSize);
    // Same-level dynamic pairs belong to the higher index, fixed pairs to the mover;
    // cross-level pairs belong to the finer body (fixed ones use findFixedLarge). Each queried cell is at least twice the
    // largest radius in that level, so 27 cells conservatively cover every overlap.
    for (var level = ownLevel; level <= lastLevel; level++) {
      let c = cellAt(i, level);
      for (var oz = -1; oz <= 1; oz++) {
        for (var oy = -1; oy <= 1; oy++) {
          for (var ox = -1; ox <= 1; ox++) {
            let cell = c + vec3i(ox, oy, oz);
            let h = cellHash(cell, level);
            let end = atomicLoad(&grid[h + 1u]);
            for (var k = atomicLoad(&grid[h]); k < end; k++) {
              let j = atomicLoad(&grid[params.gridSortedOffset + k]);
              if (levelOf(j) != level || (j == i || (ownLevel == level && j > i && bodies[j].size.w > 0.0))) { continue; }
              let o = params.gridCellOffset + 3u * j;
              let cj = vec3i(bitcast<i32>(atomicLoad(&grid[o])), bitcast<i32>(atomicLoad(&grid[o + 1u])), bitcast<i32>(atomicLoad(&grid[o + 2u])));
              if (any(cj != cell)) { continue; }
              testPair(P, j);
            }
          }
        }
      }
    }
  }
  // Large bodies against everything: a dynamic large-large pair once (from the smaller index),
  // a fixed large body from this dynamic one
  for (var k = 0u; k < params.largeCount; k++) {
    let l = statics[k];
    if (l == i || (!small && l < i && bodies[l].size.w > 0.0)) { continue; }
    testPair(P, l);
  }
}

/** Small fixed bodies against the large dynamic ones; dispatched only while there are any. */
@compute @workgroup_size(64)
fn findFixedLarge(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i) || bodies[i].size.w > 0.0 || isLarge(i)) { return; }
  // Fine fixed bodies own their pairs with coarse movers, since fixed bodies do not
  // run findPairs and a coarse body cannot cover fine cells with just 27 probes.
  if (params.fineGrid.z > 0.0 && levelOf(i) == 0u) {
    let c = cellAt(i, 1u);
    let F = probeOf(i);
    for (var oz = -1; oz <= 1; oz++) {
      for (var oy = -1; oy <= 1; oy++) {
        for (var ox = -1; ox <= 1; ox++) {
          let cell = c + vec3i(ox, oy, oz);
          let h = cellHash(cell, 1u);
          let end = atomicLoad(&grid[h + 1u]);
          for (var k = atomicLoad(&grid[h]); k < end; k++) {
            let j = atomicLoad(&grid[params.gridSortedOffset + k]);
            if (levelOf(j) != 1u || bodies[j].size.w <= 0.0) { continue; }
            let o = params.gridCellOffset + 3u * j;
            let cj = vec3i(bitcast<i32>(atomicLoad(&grid[o])), bitcast<i32>(atomicLoad(&grid[o + 1u])), bitcast<i32>(atomicLoad(&grid[o + 2u])));
            if (any(cj != cell)) { continue; }
            testPair(F, j);
          }
        }
      }
    }
  }
  var P: Probe;
  var loaded = false;
  for (var k = 0u; k < params.largeCount; k++) {
    let l = statics[k];
    if (!bodyEnabled(l) || bodies[l].size.w <= 0.0) { continue; }
    if (!loaded) {
      P = probeOf(i);
      loaded = true;
    }
    testPair(P, l);
  }
}
`;

export const broadphaseWGSL = makeBroadphaseWGSL(false);

/**
 * The box and sphere narrowphase of the contacts module (OBB SAT and clipping, sphere-sphere, sphere-box), on Box
 * values: makeBox reads `bodies`, `collide` reads `params.flags`. Shared with the compound variant of geometryContacts
 * (./wgsl-compound.ts, STE-3343 WC-10); the contacts modules' text is what it was. `witness`: the deepest-box witness.
 */
export const makeBoxNarrowphaseWGSL = (witness: boolean): string => /* wgsl */ `// --- Narrowphase: OBB SAT + clipping (../ref/collide.ts) -----------------------------------

const MAX_CONTACTS = 8u;
const MAX_POLY = 8u;
const SAT_AXIS_EPSILON = 1.0e-6;
const PLANE_EPSILON = 1.0e-5;
const CONTACT_MERGE_DIST_SQ = 1.0e-6;
const AXIS_FACE_A = 0u;
const AXIS_FACE_B = 1u;
const AXIS_EDGE = 2u;

struct Box {
  c: vec3f,
  h: vec3f,
  ax: array<vec3f, 3>,
}

struct Sat {
  kind: u32,
  ia: u32,
  ib: u32,
  sep: f32,
  n: vec3f,  // from A towards B
  valid: bool,
}

struct Found {
  feature: array<u32, 8>,
  xA: array<vec3f, 8>,
  xB: array<vec3f, 8>,
  count: u32,
}

fn makeBox(i: u32) -> Box {
  let q = bodies[i].rot;
  var b: Box;
  b.c = bodies[i].pos.xyz;
  b.h = bodies[i].size.xyz * 0.5;
  b.ax[0] = qrotate(q, vec3f(1.0, 0.0, 0.0));
  b.ax[1] = qrotate(q, vec3f(0.0, 1.0, 0.0));
  b.ax[2] = qrotate(q, vec3f(0.0, 0.0, 1.0));
  return b;
}

fn projRadius(b: Box, n: vec3f) -> f32 {
  return b.h.x * abs(dot(n, b.ax[0])) + b.h.y * abs(dot(n, b.ax[1])) + b.h.z * abs(dot(n, b.ax[2]));
}

/** SAT test of one axis; false when it separates the boxes. Tracks the least-separated axis. */
fn testAxis(A: Box, B: Box, delta: vec3f, axis: vec3f, kind: u32, ia: u32, ib: u32, best: ptr<function, Sat>) -> bool {
  let lenSq = dot(axis, axis);
  if (lenSq < SAT_AXIS_EPSILON) { return true; }
  var n = axis * inverseSqrt(lenSq);
  if (dot(n, delta) < 0.0) { n = -n; }
  let sep = abs(dot(delta, n)) - (projRadius(A, n) + projRadius(B, n));
  if (sep > 0.0) { return false; }
  if (!(*best).valid || sep > (*best).sep) { *best = Sat(kind, ia, ib, sep, n, true); }
  return true;
}

fn support(b: Box, dir: vec3f) -> vec3f {
  let s = select(vec3f(-1.0), vec3f(1.0), vec3f(dot(dir, b.ax[0]), dot(dir, b.ax[1]), dot(dir, b.ax[2])) >= vec3f(0.0));
  return b.c + b.ax[0] * (b.h.x * s.x) + b.ax[1] * (b.h.y * s.y) + b.ax[2] * (b.h.z * s.z);
}

fn addFound(f: ptr<function, Found>, xA: vec3f, xB: vec3f, feature: u32) {
  let mid = (xA + xB) * 0.5;
  for (var i = 0u; i < (*f).count; i++) {
    let d = mid - ((*f).xA[i] + (*f).xB[i]) * 0.5;
    if (dot(d, d) < CONTACT_MERGE_DIST_SQ) { return; }
  }
  if ((*f).count >= MAX_CONTACTS) { return; }
  (*f).feature[(*f).count] = feature;
  (*f).xA[(*f).count] = xA;
  (*f).xB[(*f).count] = xB;
  (*f).count++;
}

/**
 * Sutherland-Hodgman: clip src (n verts) against dot(pn, x) <= offset into dst. A quad
 * clipped by four planes has at most 8 vertices (the reference allows 16 but never needs them),
 * and the vertex order is the reference's, so contact indices (feature keys) match.
 */
fn clipPlane(src: ptr<function, array<vec3f, 8>>, n: u32, dst: ptr<function, array<vec3f, 8>>, pn: vec3f, offset: f32) -> u32 {
  if (n == 0u) { return 0u; }
  var count = 0u;
  var a = (*src)[n - 1u];
  var da = dot(pn, a) - offset;
  for (var i = 0u; i < n; i++) {
    let b = (*src)[i];
    let db = dot(pn, b) - offset;
    let aIn = da <= PLANE_EPSILON;
    let bIn = db <= PLANE_EPSILON;
    if (aIn != bIn) {
      var t = 0.0;
      let denom = da - db;
      if (abs(denom) > SAT_AXIS_EPSILON) { t = clamp(da / denom, 0.0, 1.0); }
      if (count < MAX_POLY) { (*dst)[count] = a + (b - a) * t; count++; }
    }
    if (bIn && count < MAX_POLY) { (*dst)[count] = b; count++; }
    a = b;
    da = db;
  }
  return count;
}

/** Face-axis (u, v) extents: axis 0 -> (1, 2), 1 -> (0, 2), 2 -> (0, 1). */
fn faceU(k: u32) -> u32 { return select(0u, 1u, k == 0u); }
fn faceV(k: u32) -> u32 { return select(1u, 2u, k != 2u); }

fn faceManifold(A: Box, B: Box, refIsA: bool, refAxis: u32, nAB: vec3f) -> Found {
  var found: Found;
  var R = B;
  var I = A;
  if (refIsA) {
    R = A;
    I = B;
  }
  let outward = select(-nAB, nAB, refIsA);

  // Reference face
  let rs = select(-1.0, 1.0, dot(outward, R.ax[refAxis]) >= 0.0);
  let rn = R.ax[refAxis] * rs;
  let rc = R.c + rn * R.h[refAxis];
  let ru = R.ax[faceU(refAxis)];
  let rv = R.ax[faceV(refAxis)];
  let eu = R.h[faceU(refAxis)];
  let ev = R.h[faceV(refAxis)];

  // Incident face: the incident box's face most anti-parallel to the reference normal
  var incAxis = 0u;
  var bestDot = -1.0;
  for (var k = 0u; k < 3u; k++) {
    let d = abs(dot(I.ax[k], rn));
    if (d > bestDot) { bestDot = d; incAxis = k; }
  }
  let is = select(1.0, -1.0, dot(I.ax[incAxis], rn) > 0.0);
  let ic = I.c + I.ax[incAxis] * (is * I.h[incAxis]);
  let iu = I.ax[faceU(incAxis)] * I.h[faceU(incAxis)];
  let iv = I.ax[faceV(incAxis)] * I.h[faceV(incAxis)];
  var poly: array<vec3f, 8>;
  var tmp: array<vec3f, 8>;
  poly[0] = ic + iu + iv;
  poly[1] = ic - iu + iv;
  poly[2] = ic - iu - iv;
  poly[3] = ic + iu - iv;
  var n = 4u;
  n = clipPlane(&poly, n, &tmp, ru, dot(ru, rc) + eu);
  n = clipPlane(&tmp, n, &poly, -ru, dot(-ru, rc) + eu);
  n = clipPlane(&poly, n, &tmp, rv, dot(rv, rc) + ev);
  n = clipPlane(&tmp, n, &poly, -rv, dot(-rv, rc) + ev);
  if (n == 0u) { return found; }

  let prefix = (select(AXIS_FACE_B, AXIS_FACE_A, refIsA) << 24u) | (refAxis << 16u) | (incAxis << 8u);
  for (var i = 0u; i < n && found.count < MAX_CONTACTS; i++) {
    let p = poly[i];
    let dist = dot(p - rc, rn);
    if (dist > PLANE_EPSILON) { continue; }
    let onRef = p - rn * dist;
    addFound(&found, select(p, onRef, refIsA), select(onRef, p, refIsA), prefix | i);
  }
  if (found.count == 0u) { addFound(&found, support(A, nAB), support(B, -nAB), prefix); }${witness ? `
  var deepest = 0u;
  for (var index = 1u; index < found.count; index++) {
    if (dot(nAB, found.xA[index] - found.xB[index]) > dot(nAB, found.xA[deepest] - found.xB[deepest])) {
      deepest = index;
    }
  }
  found.feature[deepest] |= BOX_DEPTH_WITNESS_FEATURE;` : ''}
  return found;
}

fn supportEdge(b: Box, k: u32, dir: vec3f) -> array<vec3f, 2> {
  let k1 = (k + 1u) % 3u;
  let k2 = (k + 2u) % 3u;
  let s1 = select(-1.0, 1.0, dot(dir, b.ax[k1]) >= 0.0);
  let s2 = select(-1.0, 1.0, dot(dir, b.ax[k2]) >= 0.0);
  let c = b.c + b.ax[k1] * (b.h[k1] * s1) + b.ax[k2] * (b.h[k2] * s2);
  let e = b.ax[k] * b.h[k];
  return array<vec3f, 2>(c - e, c + e);
}

fn edgeContact(A: Box, B: Box, ia: u32, ib: u32, nAB: vec3f) -> Found {
  var found: Found;
  let ea = supportEdge(A, ia, nAB);
  let eb = supportEdge(B, ib, -nAB);
  // Closest points between the two segments
  let p0 = ea[0];
  let q0 = eb[0];
  let d1 = ea[1] - p0;
  let d2 = eb[1] - q0;
  let r = p0 - q0;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  var s = 0.0;
  var t = 0.0;
  if (a <= SAT_AXIS_EPSILON && e <= SAT_AXIS_EPSILON) {
    // both degenerate: s = t = 0
  } else if (a <= SAT_AXIS_EPSILON) {
    t = clamp(f / e, 0.0, 1.0);
  } else {
    let c = dot(d1, r);
    if (e <= SAT_AXIS_EPSILON) {
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      let b = dot(d1, d2);
      let denom = a * e - b * b;
      if (abs(denom) > SAT_AXIS_EPSILON) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
      }
    }
  }
  let key = (AXIS_EDGE << 24u) | (ia << 8u) | ib;
  addFound(&found, p0 + d1 * s, q0 + d2 * t, key);
  if (found.count == 0u) { addFound(&found, support(A, nAB), support(B, -nAB), key); }
  return found;
}

// --- Spheres (GPU-only extension, ../shapes.ts) -------------------------------------------

/** Sphere against sphere: one contact, normal along the centre line. */
fn sphereSphere(A: Box, B: Box, sat: ptr<function, Sat>) -> Found {
  var found: Found;
  let d = B.c - A.c;
  let dist = length(d);
  if (dist > A.h.x + B.h.x) { return found; }
  var n = vec3f(0.0, 0.0, 1.0);
  if (dist > 0.0) { n = d / dist; }
  (*sat).n = n;
  addFound(&found, A.c + n * A.h.x, B.c - n * B.h.x, SPHERE_FEATURE);
  return found;
}

struct SphereBoxHit {
  hit: bool,
  onSphere: vec3f,
  onBox: vec3f,
  n: vec3f,  // from the sphere towards the box
}

/** Sphere S against box X: closest point of the box, or the shallowest face when inside. */
fn sphereBox(S: Box, X: Box, qX: vec4f) -> SphereBoxHit {
  var out: SphereBoxHit;
  let p = qrotate(qconj(qX), S.c - X.c);
  let q = clamp(p, -X.h, X.h);
  let r = S.h.x;
  var nLocal: vec3f;  // from the box towards the sphere, box frame
  var onBox = q;
  if (any(p != q)) {
    let d = p - q;
    let dist = length(d);
    if (dist > r) { return out; }
    nLocal = d / dist;
  } else {
    // Centre inside the box: push out through the face of least penetration
    let depth = X.h - abs(p);
    var k = 0u;
    if (depth.y < depth[k]) { k = 1u; }
    if (depth.z < depth[k]) { k = 2u; }
    let s = select(-1.0, 1.0, p[k] >= 0.0);
    nLocal = vec3f(0.0);
    nLocal[k] = s;
    onBox[k] = s * X.h[k];
  }
  let n = qrotate(qX, nLocal);
  out.hit = true;
  out.n = -n;
  out.onBox = X.c + qrotate(qX, onBox);
  out.onSphere = S.c - n * r;
  return out;
}

/** Collide boxes a and b; the contact normal (B to A) is -sat.n. */
fn collide(A: Box, B: Box, sat: ptr<function, Sat>) -> Found {
  var none: Found;
  let delta = B.c - A.c;
  var face: Sat;
  var edge: Sat;
  for (var i = 0u; i < 3u; i++) { if (!testAxis(A, B, delta, A.ax[i], AXIS_FACE_A, i, 0u, &face)) { return none; } }
  for (var i = 0u; i < 3u; i++) { if (!testAxis(A, B, delta, B.ax[i], AXIS_FACE_B, 0u, i, &face)) { return none; } }
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      if (!testAxis(A, B, delta, cross(A.ax[i], B.ax[j]), AXIS_EDGE, i, j, &edge)) { return none; }
    }
  }
  if (!face.valid) { return none; }
  // Prefer a face axis unless an edge axis is clearly better (stabler manifolds). The demo
  // scales the edge separation by 0.95, which for penetrating boxes (negative separations)
  // favours the edge: a box sunk 0.7 into another, faces aligned, gets a single edge contact
  // and never recovers (docs/FINDINGS.md). FLAG_FACE_BIAS scales the face separation instead
  // (as Box2D does), so an edge must beat the face by a margin that grows with penetration.
  var best = face;
  if (edge.valid) {
    var edgeWins = 0.95 * edge.sep > face.sep + 0.01;
    if ((params.flags & FLAG_FACE_BIAS) != 0u) { edgeWins = edge.sep > 0.95 * face.sep + 0.01; }
    if (edgeWins) { best = edge; }
  }
  *sat = best;
  if (best.kind == AXIS_EDGE) { return edgeContact(A, B, best.ia, best.ib, best.n); }
  return faceManifold(A, B, best.kind == AXIS_FACE_A, select(best.ib, best.ia, best.kind == AXIS_FACE_A), best.n);
}`;

/**
 * The contacts module; with `hulls`, it also binds the hull buffer (binding 9) and collides hull
 * shapes (./wgsl-hull.ts). Without, hull bodies are written as boxes (GpuSolver3D).
 */
const makeContactsTemplate = (hulls: boolean, sensorProof: boolean, witness = false, particles = false, capsules = false, speculative = false, rolling = false): string => /* wgsl */ `
${PRELUDE_3D}${witness ? `
const BOX_DEPTH_WITNESS_FEATURE = ${BOX_DEPTH_WITNESS_FEATURE}u;` : ''}${particles ? `
const SHAPE_PARTICLE = ${SHAPE_PARTICLE}.0;` : ''}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read> prevContacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> manifolds: array<Manifold>;
@group(0) @binding(6) var<storage, read> prevManifolds: array<Manifold>;
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;
${hulls ? '@group(0) @binding(9) var<storage, read> hulls: array<vec4u>;' : ''}

fn pairHash(a: u32, b: u32) -> u32 {
  return hash32((a * 0x9e3779b1u) ^ hash32(b));
}

/**
 * Last step's pairs into the table (slot value = pair index + 1), linear probing. Slots are
 * claimed by atomicExchange, not compare-exchange (Safari's Metal backend fails to compile
 * atomicCompareExchangeWeak, github issue 1): a taken slot's occupant is swapped out and
 * carried on to the next slot, which keeps it on its own probe chain.
 */
@compute @workgroup_size(64)
fn hashInsert(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.x;
  if (m >= atomicLoad(&counters[C_PREV_MANIFOLDS])) { return; }
  let ids = prevManifolds[m].ids;
  // Rewritten slots have no contact history, even at exactly the same pose.
  if (bodies[ids.x].initialPos.w != 0.0 || bodies[ids.y].initialPos.w != 0.0) { return; }
  var h = pairHash(ids.x, ids.y) & params.hashMask;
  var value = m + 1u;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    value = atomicExchange(&table[h], value);
    if (value == 0u) { return; }
    h = (h + 1u) & params.hashMask;
  }
}

/** Index of last step's pair (a, b), or -1. */
fn hashFind(a: u32, b: u32) -> i32 {
  var h = pairHash(a, b) & params.hashMask;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    let v = atomicLoad(&table[h]);
    if (v == 0u) { return -1; }
    let ids = prevManifolds[v - 1u].ids;
    if (ids.x == a && ids.y == b) { return i32(v - 1u); }
    h = (h + 1u) & params.hashMask;
  }
  return -1;
}

${makeBoxNarrowphaseWGSL(witness)}${CONTACT_PROJECTION_WGSL}

/**
 * Keep pair (a, b)'s contact points from last step, skipping SAT and clipping, when they were
 * computed no earlier than both bodies last moved beyond the reuse tolerance (refsWGSL). The
 * points keep their warm-start data; C(x-) is recomputed from the current poses. Returns
 * false when the pair must go through the narrowphase.
 */
/**
 * A contact's least normal penalty with FLAG_MASS_PENALTY: the lighter dynamic body's mass over
 * dt², its inertia term in the primal Hessian. From the demo's PENALTY_MIN the ramp (β|C| an
 * iteration) takes many steps to catch up with a heavy body, which sinks through the floor
 * meanwhile; at m/dt² a contact removes about half its error an iteration from the start,
 * whatever the mass. Not in the paper; for unit-scale bodies it is ~10³, below where their
 * penalties settle anyway. Friction rows keep the demo's ramp (Coulomb stopping distances).
 */
fn contactPenaltyMin(a: u32, b: u32) -> f32 {
  if ((params.flags & FLAG_MASS_PENALTY) == 0u) { return PENALTY_MIN; }
  let mA = select(bodies[a].size.w, 3.4e38, bodies[a].size.w <= 0.0);
  let mB = select(bodies[b].size.w, 3.4e38, bodies[b].size.w <= 0.0);
  return clamp(min(mA, mB) / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
}

fn reuseContacts(a: u32, b: u32) -> bool {
  let pm = hashFind(a, b);
  if (pm < 0) { return false; }
  let prev = prevManifolds[pm];
  let count = pairCount(prev);
  let generated = prev.ids.w >> 4u;
  let moved = max(bitcast<u32>(bodies[a].inertialPos.w), bitcast<u32>(bodies[b].inertialPos.w));
  if (count == 0u || generated < moved) { return false; }${rolling ? `
  // Even a small turn changes the material points touching a rolling tread.
  if (isTreadKey(prevContacts[prev.ids.z].key)) { return false; }` : ''}

  copyContacts(prev);
  return true;
}

// Refresh C(x-) and warm-start values without generating a new contact set. The caller
// explicitly opts into retaining normals/anchors across the remaining substeps.
fn copyContacts(prev: Manifold) {
  let a = prev.ids.x;
  let b = prev.ids.y;
  let count = pairCount(prev);
  let m = atomicAdd(&counters[C_MANIFOLDS], 1u);
  if (m >= params.manifoldCapacity) {
    atomicOr(&counters[C_OVERFLOW], 4u);
    return;
  }
  let base = atomicAdd(&counters[C_CONTACTS], count);
  if (base + count > params.contactCapacity) {
    atomicOr(&counters[C_OVERFLOW], 2u);
    manifolds[m] = Manifold(vec4u(a, b, base, prev.ids.w & ~15u), prev.geo);
    return;
  }
  manifolds[m] = Manifold(vec4u(a, b, base, prev.ids.w), prev.geo);

  let pA = bodies[a].pos.xyz;
  let qA = bodies[a].rot;
  let pB = bodies[b].pos.xyz;
  let qB = bodies[b].rot;
  let basis = ${contactBasis('prev.geo.xyz')};${speculative ? `
  let speculative = speculativeParticle(a, b) || speculativeParticle(b, a);` : ''}
  for (var i = 0u; i < count; i++) {
    var k = prevContacts[prev.ids.z + i];
    // C(x-) at the current poses, then the usual warm start (Eq. 19)
    let d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);
    let gap = contactProjection(basis, d);
    k.c0x = gap.x + params.contactMargin;${speculative ? `
    if (speculative && gap.x > 0.0) { k.c0x = k.c0x / (1.0 - params.alpha); }` : ''}
    k.c0y = gap.y;
    k.c0z = gap.z;
    k.lam = k.lam * params.alpha * params.gamma;
    k.pen = clamp(k.pen * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));
    ${floorContactPenalty('k.pen', 'contactPenaltyMin(a, b)')}
    contacts[base + i] = k;
  }
}

${speculative ? /* wgsl */ `/**
 * Speculative particle contacts (STE-3655, SKELETON_COUPLING_DESIGN §3.4): particle i is dynamic and j
 * fixed, and Params.up.w (GpuParams3D.particleContactDistance) is above 0. Such a pair is detected with
 * the particle's radius grown by up.w, and a contact whose surfaces are apart (gap > 0) stores
 * c0x = (gap + margin) / (1 − α), so that evalContact's c0x·(1 − α) is the whole gap: no force until
 * the particle and the body close it within the step (the margin as for touching contacts).
 */
fn speculativeParticle(i: u32, j: u32) -> bool {
  return params.up.w > 0.0 && bodies[i].angVel.w == SHAPE_PARTICLE && bodies[i].size.w > 0.0 && bodies[j].size.w <= 0.0;
}

` : ''}@compute @workgroup_size(64)
fn reuseManifolds(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= min(atomicLoad(&counters[C_PREV_MANIFOLDS]), params.manifoldCapacity)) { return; }
  let prev = prevManifolds[gid.x];
  if (pairCount(prev) > 0u) { copyContacts(prev); }
}

${hulls ? HULL_WGSL : 'fn isHull(i: u32) -> bool { return false; }'}
${capsules ? (hulls ? CAPSULE_AND_HULL_WGSL : CAPSULE_WGSL) : ''}${rolling ? ROLLING_CYLINDER_WGSL : ''}
@compute @workgroup_size(64)
fn narrowphase(@builtin(global_invocation_id) gid: vec3u) {
  let p = gid.x;
  if (p >= min(atomicLoad(&counters[C_PAIRS]), params.pairCapacity)) { return; }
  let a = pairs[p].x;
  let b = pairs[p].y;
  if ((params.flags & FLAG_REUSE_CONTACTS) != 0u && reuseContacts(a, b)) { return; }
  ${speculative ? 'var' : 'let'} A = makeBox(a);
  ${speculative ? 'var' : 'let'} B = makeBox(b);
  var sat: Sat;
  var found: Found;
  let sphereA = bodies[a].angVel.w == SHAPE_SPHERE${particles ? ' || bodies[a].angVel.w == SHAPE_PARTICLE' : ''};
  let sphereB = bodies[b].angVel.w == SHAPE_SPHERE${particles ? ' || bodies[b].angVel.w == SHAPE_PARTICLE' : ''};${speculative ? `
  // A speculative particle collides as a sphere of its radius plus the pad (its sphere tests take h.x)
  let specA = speculativeParticle(a, b);
  let specB = speculativeParticle(b, a);
  let pad = select(0.0, params.up.w, specA || specB);
  let hA = A.h;
  let hB = B.h;
  if (specA) { A.h += vec3f(pad); }
  if (specB) { B.h += vec3f(pad); }` : ''}
  if (sphereA && sphereB) {
    found = sphereSphere(A, B, &sat);
  }${capsules ? /* wgsl */ ` else if (isCapsule(a) || isCapsule(b)) {
    found = capsulePair(a, b, A, B, sphereA, sphereB, &sat);
  }` : ''}${hulls ? /* wgsl */ ` else if (isHull(a) || isHull(b)) {
    if (sphereA || sphereB) {
      // sat.n points from A towards B
      if (sphereA) {
        let h = sphereHull(A.c, A.h.x, polyOf(b));
        sat.n = h.n;
        if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
      } else {
        let h = sphereHull(B.c, B.h.x, polyOf(a));
        sat.n = -h.n;
        if (h.hit) { addFound(&found, h.onBox, h.onSphere, SPHERE_FEATURE); }
      }
    }${rolling ? /* wgsl */ ` else if (
      (bodies[b].angVel.w == 0.0 && rollingTread(a, A, B, true, &sat, &found)) ||
      (bodies[a].angVel.w == 0.0 && rollingTread(b, B, A, false, &sat, &found))
    ) {
      // Tread contacts or separation. Caps and edges go through collidePoly.
    }` : ''} else {
      found = collidePoly(polyOf(a), polyOf(b), &sat);
    }
  }` : ''} else if (sphereA || sphereB) {
    // sat.n points from A towards B
    var h: SphereBoxHit;
    if (sphereA) {
      h = sphereBox(A, B, bodies[b].rot);
      sat.n = h.n;
      if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
    } else {
      h = sphereBox(B, A, bodies[a].rot);
      sat.n = -h.n;
      if (h.hit) { addFound(&found, h.onBox, h.onSphere, SPHERE_FEATURE); }
    }
  } else {
    found = collide(A, B, &sat);
  }
  if (found.count == 0u) { return; }${speculative ? `
  // Back to the particle's own surface: its point is its centre plus sat.n (A towards B) times the
  // grown radius, on A's side, or minus it on B's
  A.h = hA;
  B.h = hB;
  for (var i = 0u; i < found.count; i++) {
    if (specA) { found.xA[i] -= sat.n * pad; }
    if (specB) { found.xB[i] += sat.n * pad; }
  }` : ''}

  // Reserve the pair record and its consecutive contact points
  let m = atomicAdd(&counters[C_MANIFOLDS], 1u);
  if (m >= params.manifoldCapacity) {
    atomicOr(&counters[C_OVERFLOW], 4u);
    return;
  }
  let base = atomicAdd(&counters[C_CONTACTS], found.count);
  var count = found.count;
  if (base + count > params.contactCapacity) {
    atomicOr(&counters[C_OVERFLOW], 2u);
    count = 0u;
  }
  let n = -sat.n;
  manifolds[m] = Manifold(vec4u(a, b, base, count | (params.step << 4u)), vec4f(n, sqrt(bodies[a].pos.w * bodies[b].pos.w)));
  if (count == 0u) { return; }

  let qA = bodies[a].rot;
  let qB = bodies[b].rot;
  let basis = ${contactBasis('n')};${rolling ? `
  let onTread = isTreadKey(found.feature[0]);` : ''}
  let anySphere = sphereA || sphereB${rolling ? ' || onTread' : ''}${capsules ? ' || isCapsule(a) || isCapsule(b)' : ''};
  // Last step's contacts of this pair (at most 8, consecutive)
  var prevFirst = 0u;
  var prevCount = 0u;
  let pm = hashFind(a, b);
  if (pm >= 0) {
    prevFirst = prevManifolds[pm].ids.z;
    prevCount = pairCount(prevManifolds[pm]);
  }
  let matchNearest = (params.flags & FLAG_MATCH_NEAREST) != 0u${rolling ? `
      // Do not carry loads across a change of face or between SAT and the tread.
      && !onTread && (prevCount == 0u || !isTreadKey(prevContacts[prevFirst].key))` : ''};
  let minSide = min(min(min(A.h.x, A.h.y), A.h.z), min(min(B.h.x, B.h.y), B.h.z)) * 2.0;
  let penaltyMin = contactPenaltyMin(a, b);${rolling ? /* wgsl */ `
  var treadPenalty = 0.0;
  if (onTread && manifolds[m].geo.w > 0.0) {
    treadPenalty = rollingPenalty(select(b, a, isHull(a)), select(a, b, isHull(a)), count);
  }` : ''}

  for (var i = 0u; i < count; i++) {
    var rA = qrotate(qconj(qA), found.xA[i] - A.c);
    var rB = qrotate(qconj(qB), found.xB[i] - B.c);
    var pen = vec3f(0.0);
    var lam = vec3f(0.0);
    var stick = 0u;

    // Warm start from last step's point with this feature; with matchNearest, fall back to
    // the pair's previous point nearest in A-local anchor position
    var j = -1;
    for (var c = prevFirst; c < prevFirst + prevCount; c++) {
      if ((prevContacts[c].key & ${sensorProof ? '~(STICK_BIT | 0x04000000u)' : '~STICK_BIT'}) == found.feature[i]) { j = i32(c); break; }
    }
    if (j < 0 && matchNearest) {
      var bestDist = NEAREST_FRACTION * minSide;
      for (var c = prevFirst; c < prevFirst + prevCount; c++) {
        let dist = length(prevContacts[c].rA - rA);
        if (dist <= bestDist) {
          bestDist = dist;
          j = i32(c);
        }
      }
    }
    if (j >= 0) {
      let prev = prevContacts[j];
      pen = prev.pen;
      lam = prev.lam;
      stick = prev.key & STICK_BIT;
      // Static friction last step: keep the old anchors. Not for spheres: their contact point
      // moves over both surfaces as they roll, and pinned anchors would rotate away with them${witness ? `
      let depthWitness = !isHull(a) && !isHull(b) && (found.feature[i] & BOX_DEPTH_WITNESS_FEATURE) != 0u;` : ''}
      if (stick != 0u && !anySphere${witness ? ' && !depthWitness' : ''}) {
        rA = prev.rA;
        rB = prev.rB;
      }
    }

    // C(x-) in the contact basis, plus the collision margin on the normal row
    let d = (qrotate(qA, rA) + A.c) - (qrotate(qB, rB) + B.c);
    let gap = contactProjection(basis, d);
    ${speculative ? 'var' : 'let'} c0 = vec3f(gap.x + params.contactMargin, gap.yz);${speculative ? `
    // Surfaces apart: the whole gap, not 1 − α of it (speculativeParticle)
    if (pad > 0.0 && gap.x > 0.0) { c0.x = c0.x / (1.0 - params.alpha); }` : ''}

    // Warm start the dual variables and penalty parameters (Eq. 19)
    lam = lam * params.alpha * params.gamma;
    pen = clamp(pen * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));
    ${floorContactPenalty('pen', 'penaltyMin')}${rolling ? `
    pen = max(pen, vec3f(0.0, treadPenalty, treadPenalty));` : ''}

    contacts[base + i] = Contact(rA, found.feature[i] | stick, rB, c0.x, pen, c0.y, lam, c0.z);
  }
}
`;

export const makeContactsWGSL = (hulls: boolean): string => makeContactsTemplate(hulls, false);

export const contactsWGSL = makeContactsWGSL(false);
export const contactsHullWGSL = makeContactsWGSL(true);

/** Hull variant with finite rolling treads (STE-4406). */
export const makeRollingContactsWGSL = (sensors: boolean, witness: boolean, particles: boolean, capsules: boolean, speculative: boolean): string =>
  makeContactsTemplate(true, sensors, witness, particles, capsules, speculative, true);

/**
 * The contacts module with the opt-in deepest-box witness compiled in (GpuParams3D.deepestBoxWitness,
 * STE-3649), with or without the hull narrowphase and the sensor preparation's contact key. Only
 * its `narrowphase` entry differs from the plain module's; the plain modules above carry none of it.
 */
export const makeBoxWitnessContactsWGSL = (hulls: boolean, sensors: boolean): string => makeContactsTemplate(hulls, sensors, true);

/**
 * The contacts module of a solver with a particle region (DEFORMABLES_DESIGN §5): a particle is a
 * sphere of its radius against boxes, spheres and hulls (one SPHERE_FEATURE contact per pair), in
 * every combination of the other variants: the hull narrowphase, the sensor preparation's contact
 * key (the proof or native sensors) and the box witness. Rigid-only solvers never compile it. With
 * `speculative` (STE-3655, GpuParams3D.particleContactDistance above 0): speculativeParticle's contacts.
 */
export const makeParticleContactsWGSL = (hulls: boolean, sensors: boolean, witness: boolean, speculative = false): string => makeContactsTemplate(hulls, sensors, witness, true, false, speculative);

/**
 * The contacts module of a solver with a capsule (STE-3340, ./wgsl-capsule.ts): capsule pairs with
 * capsules, spheres, particles, box-collided bodies and (with `hulls`, STE-4440) native hulls, in every combination of the other variants
 * (the hull narrowphase, the sensors' contact key, the box witness, particles). A solver compiles it
 * when its first capsule arrives; without one, its modules are those above, unchanged. `speculative` as
 * for makeParticleContactsWGSL (particles only).
 */
export const makeCapsuleContactsWGSL = (hulls: boolean, sensors: boolean, witness: boolean, particles: boolean, speculative = false): string => {
  if (speculative && !particles) throw new Error('makeCapsuleContactsWGSL: speculative contacts are for particles');
  return makeContactsTemplate(hulls, sensors, witness, particles, true, speculative);
};

/** @internal Experimental standard-contact proof only; bit26 is occupied in SDF. */
export const sensorProofContactsWGSL = makeContactsTemplate(false, true);

// Private native activation variants; the proof retains its separate host restrictions.
export const nativeSensorContactsWGSL = makeContactsTemplate(false, true);
export const nativeSensorContactsHullWGSL = makeContactsTemplate(true, true);
