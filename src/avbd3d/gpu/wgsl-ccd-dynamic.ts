// Continuous collision between two dynamic bodies (STE-3760, opt-in: GpuSolverOptions.ccdDynamic). ./wgsl-ccd.ts
// gives a fast dynamic body a speculative contact with each FIXED body its sweep could reach; two dynamic bodies
// met only once they overlapped, by up to their closing speed × dt (docs/FINDINGS.md 2026-12-06 "Deep landings
// between moving bodies"). With the option, the same pads, grown shapes and open-gap rows apply to a pair of dynamic
// rigid bodies. STE-4492 also covers compounds, adds the partner's incoming cells at each grid level and uses
// ./wgsl-ccd-convex.ts for hull pairs and the shared impact rule. Particle pairs have their own CCD.
//
// These are rewrites of the CCD variants (ccdBroadphaseWGSL, ccdContactsWGSL): a solver without the option compiles
// the CCD text it did, byte for byte, and one without CCD compiles none of either.
//
//   broadphase  ccdPad no longer returns 0 for a dynamic partner of a built-in shape. A same-level dynamic pair is
//               emitted by its higher index, whose cell walk reaches only as far as its own sweep: when the lower
//               index's swept walk finds a partner further off than the partner walks (a fast body arriving on a
//               resting one of a higher index), the lower index emits the pair (ccdDynamicOwns).
//   contacts    ccdPad pads a dynamic pair from its higher index only (the narrowphase's a), so one shape grows, as
//               for a fixed pair. The pad adds 2·|g|·dt² (ccdDynamicSlack): ccdSweepTo gives the mover gravity's
//               share and the partner none, which is short by up to that when the partner is the one falling.
//
//   reach       relativeReachWGSL runs after particle CCD. The per-level signed mask extends both walkers,
//               including the fine owner's coarse walk. The turn check remains for fixed supports only.

import { SHAPE_PARTICLE } from './layout.ts';
import { CCD_MAX_REACH } from './wgsl-ccd.ts';
import { PCCD_COUNTER_WORDS } from './wgsl-particle-ccd.ts';

/** Replace `from` in `code` by `to`, exactly once (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, module: string): string {
  const count = code.split(from).length - 1;
  if (count !== 1) throw new Error(`ccdDynamic: the ${module} module holds ${what} ${count} times, not once; update ./wgsl-ccd-dynamic.ts`);
  return code.split(from).join(to);
}

/** Shared by both modules: which pairs, and the gravity slack. */
const PAIR_WGSL = /* wgsl */ `
/** ccdDynamic (STE-3760, ./wgsl-ccd-dynamic.ts): i and j are both dynamic bodies, including compounds. Meshes are fixed. */
fn ccdDynamicPair(i: u32, j: u32) -> bool {
  let si = bodies[i].angVel.w;
  let sj = bodies[j].angVel.w;
  return bodies[i].size.w > 0.0 && bodies[j].size.w > 0.0 && si != ${SHAPE_PARTICLE}.0 && sj != ${SHAPE_PARTICLE}.0;
}

/** A dynamic pair's pad adds 2·|g|·dt²: ccdSweepTo gives i gravity's share and j none, short by up to this when j is the one falling. */
fn ccdDynamicSlack(j: u32) -> f32 {
  return select(0.0, 2.0 * abs(params.gravity) * params.dt * params.dt, bodies[j].size.w > 0.0);
}
`;

const OWNS_WGSL = /* wgsl */ `
/**
 * ccdDynamic: whether i takes the same-level dynamic pair (i, j), j > i, found \`offset\` cells from i's. The pair is
 * j's, but j walks only as far as its own sweep: when that does not reach i's cell, i emits it.
 */
fn ccdDynamicOwns(i: u32, j: u32, level: u32, offset: vec3i) -> bool {
  if (all(abs(offset) <= vec3i(1))) { return false; }
  let reach = ccdReach(j, level);
  return any(-offset < reach[0]) || any(-offset > reach[1]);
}

`;

const FIND_PAIRS = '@compute @workgroup_size(64)\nfn findPairs(';

/** The CCD broadphase `code` (ccdBroadphaseWGSL) with dynamic pairs padded, as asked. */
export function ccdDynamicBroadphaseWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const m = 'broadphase';
  let s = rewrite(code, FIND_PAIRS, PAIR_WGSL + OWNS_WGSL + FIND_PAIRS, 'findPairs', m);
  s = rewrite(
    s,
    '  if (bodies[j].size.w > 0.0 || !ccdMoverTo(i, j)) { return 0.0; }\n  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j);\n',
    '  // ccdDynamic (STE-3760): a dynamic partner of a built-in shape is padded too\n' +
      '  if ((bodies[j].size.w > 0.0 && !ccdDynamicPair(i, j)) || !ccdMoverTo(i, j)) { return 0.0; }\n  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j) + ccdDynamicSlack(j);\n',
    'ccdPad',
    m,
  );
  s = rewrite(
    s,
    '              if (levelOf(j) != level || (j == i || (ownLevel == level && j > i && bodies[j].size.w > 0.0))) { continue; }\n',
    '              // ccdDynamic (STE-3760): a higher partner whose own walk does not reach this body leaves the pair to it\n' +
      '              if (levelOf(j) != level || (j == i || (ownLevel == level && j > i && bodies[j].size.w > 0.0 && !ccdDynamicOwns(i, j, level, vec3i(ox, oy, oz))))) { continue; }\n',
    'the pair\'s owner',
    m,
  );
  return s;
}

const REUSE = '@compute @workgroup_size(64)\nfn reuseManifolds(';

/** A CCD contacts module `code` (ccdContactsWGSL, any variant) with dynamic pairs padded, as asked. */
export function ccdDynamicContactsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const m = 'contacts';
  let s = rewrite(code, REUSE, PAIR_WGSL + REUSE, 'reuseManifolds', m);
  s = rewrite(
    s,
    '  if (bodies[j].size.w > 0.0 || bodies[j].angVel.w == -1.0 || !ccdMoverTo(i, j) || (isHull(i) && isHull(j)) || !ccdSweepHits(i, j)) { return 0.0; }\n  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j);\n',
    '  // ccdDynamic (STE-3760): a dynamic pair of built-in shapes is padded from its higher index (the narrowphase\'s a)\n' +
      '  if ((bodies[j].size.w > 0.0 && (i < j || !ccdDynamicPair(i, j))) || bodies[j].angVel.w == -1.0 || !ccdMoverTo(i, j) || (isHull(i) && isHull(j)) || !ccdSweepHits(i, j)) { return 0.0; }\n' +
      '  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j) + ccdDynamicSlack(j);\n',
    'ccdPad',
    m,
  );
  s = rewrite(s, '  e += vec3f(ccdTurnTo(i, j));\n', '  e += vec3f(ccdTurnTo(i, j) + ccdDynamicSlack(j));\n', 'the sweep test\'s turn', m);
  return s;
}

// One thermometer per signed axis and level. The two cells a body can cross
// use two bits (01 or 11). Keep this scratch word past particle CCD's counters.
export const DYNAMIC_CCD_WORDS = PCCD_COUNTER_WORDS + 1;
const REACH = /* wgsl */ `
fn ccdCells(i: u32, level: u32) -> vec3i {
  let size = select(params.fineGrid.x, params.cellSize, level == 1u);
  let p = bodies[i].pos.xyz;
  // Both targets share gravity, so these are the cells before common drag.
  return vec3i(floor((p + bodies[i].vel.xyz * params.dt) / size) - floor(p / size));
}

fn ccdLong(cells: vec3i) -> bool {
  return any(abs(cells) > vec3i(${CCD_MAX_REACH}));
}

fn ccdRecordCells(i: u32) {
  if (params.fineGrid.w <= 0.0 || bodies[i].angVel.w == ${SHAPE_PARTICLE}.0) { return; }
  let level = levelOf(i);
  let cells = ccdCells(i, level);
  if (all(cells == vec3i(0)) || ccdLong(cells)) { return; }
  var mask = 0u;
  for (var k = 0u; k < 3u; k++) {
    let bits = (1u << u32(abs(cells[k]))) - 1u;
    mask |= bits << (4u * k + select(0u, 2u, cells[k] < 0));
  }
  atomicOr(&counters[${PCCD_COUNTER_WORDS}u], mask << (12u * level));
}

// The partner can start beyond our own walk and still meet us mid-step.
// Include its travel toward us on each axis, even on the coarse level.
fn ccdReach(i: u32, level: u32) -> array<vec3i, 2> {
  var box = ccdFixedReach(i, level);
  if (params.fineGrid.w <= 0.0 || bodies[i].angVel.w == ${SHAPE_PARTICLE}.0) { return box; }
  let cells = ccdCells(i, level);
  if (ccdLong(cells)) { return box; }
  let mask = atomicLoad(&counters[${PCCD_COUNTER_WORDS}u]) >> (12u * level);
  for (var k = 0u; k < 3u; k++) {
    let m = mask >> (4u * k);
    box[0][k] = min(box[0][k], min(0, cells[k]) - 1 - i32(countOneBits(m & 3u)));
    box[1][k] = max(box[1][k], max(0, cells[k]) + 1 + i32(countOneBits(m & 12u)));
  }
  return box;
}
`;

// The regular grid walk stays bounded. An outlier owns its small rigid
// pairs directly, like a large body for this step only. Keep its grid entry
// for particles, sleep and all other users. pad0 bounds the rigid region.
const outliers = (dynamic: boolean) => /* wgsl */ `
fn ccdDirect(i: u32) -> bool {
  if (params.fineGrid.w <= 0.0 || bodies[i].angVel.w == ${SHAPE_PARTICLE}.0) { return false; }${dynamic ? '' : `
  // Without the dynamic mask a fine fixed target cannot see an incoming
  // coarse mover. Give the mover ownership instead.
  if (params.fineGrid.z > 0.0 && levelOf(i) == 1u && ccdMover(i)) { return true; }`}
  let size = select(params.fineGrid.x, params.cellSize, levelOf(i) == 1u);
  let v = bodies[i].vel.xyz * params.dt;
  let step = select(v, ccdSweep(i), bodies[i].size.w > 0.0);
  return any(max(abs(step), abs(v)) > vec3f(${CCD_MAX_REACH}.0 * size));
}

fn ccdDirectPair(i: u32, j: u32) -> bool {
  return bodies[i].angVel.w != ${SHAPE_PARTICLE}.0 && bodies[j].angVel.w != ${SHAPE_PARTICLE}.0${dynamic ? '' : ' && (bodies[i].size.w <= 0.0 || bodies[j].size.w <= 0.0)'};
}

fn ccdProbe(P: Probe) {
  let i = P.index;
  let end = select(params.bodyCount, min(params.bodyCount, u32(params.pad0)), params.pad0 > 0.0);
  let gravity = params.up.xyz * (params.gravity * params.dt * params.dt);
  for (var j = 0u; j < end; j++) {
    if (i == j || !bodyEnabled(j) || isLarge(j) || !ccdDirectPair(i, j)) { continue; }
    let moving = bodies[j].size.w > 0.0;
    if (!P.dynamic && !moving) { continue; }
    if (j > i && ccdDirect(j)) { continue; }
    // A long flight otherwise reserves pairs in a sphere as wide as the
    // flight itself. Reject centres whose segments stay farther apart than
    // the bounding radii. Spin cannot take a point outside its sphere.
    let d = P.pos - bodies[j].pos.xyz;
    var w = (bodies[i].vel.xyz - bodies[j].vel.xyz) * params.dt;
    if (P.dynamic != moving) { w += select(-gravity, gravity, P.dynamic); }
    var t = 0.0;
    if (dot(w, w) > 0.0) { t = clamp(-dot(d, w) / dot(w, w), 0.0, 1.0); }
    let near = d + w * t;
    let r = P.radius + radius(j) + 1e-5 * length(d);
    if (dot(near, near) > r * r) { continue; }
    testPair(P, j);
  }
}
`;

/** Apply last. Particle CCD has its own tube and may never emit a second
 * rigid pair already owned by the reach walk or an outlier. */
export function relativeReachWGSL(code: string, dynamic: boolean): string {
  const m = 'broadphase';
  let s = code;
  if (dynamic) {
    s = rewrite(s, 'fn beginFrame() {', `fn beginFrame() {
  atomicStore(&counters[${PCCD_COUNTER_WORDS}u], 0u);`, 'reach reset', m);
    s = rewrite(s, '  ccdMarkFixed(i);', '  ccdMarkFixed(i);\n  ccdRecordCells(i);', 'swept cells', m);
    s = rewrite(s, 'fn ccdReach(i: u32, level: u32)', 'fn ccdFixedReach(i: u32, level: u32)', 'fixed reach', m);
    // Also let a fine fixed target see an incoming coarse body.
    s = rewrite(s, '    for (var oz = -1 - ccdF; oz <= 1 + ccdF; oz++) {\n      for (var oy = -1 - ccdF; oy <= 1 + ccdF; oy++) {\n        for (var ox = -1 - ccdF; ox <= 1 + ccdF; ox++) {', `    let reach = ccdReach(i, 1u);
    let lo = min(reach[0], vec3i(-1 - ccdF));
    let hi = max(reach[1], vec3i(1 + ccdF));
    for (var oz = lo.z; oz <= hi.z; oz++) {
      for (var oy = lo.y; oy <= hi.y; oy++) {
        for (var ox = lo.x; ox <= hi.x; ox++) {`, 'coarse reach', m);
    s += REACH;
  }
  s = rewrite(s, '  if (i >= params.bodyCount || !bodyEnabled(i) || bodies[i].size.w <= 0.0) { return; }\n  let small = !isLarge(i);', `  if (i >= params.bodyCount || !bodyEnabled(i)) { return; }
  let small = !isLarge(i);
  let direct = small && ccdDirect(i);
  if (direct) { ccdProbe(probeOf(i)); }
  if (bodies[i].size.w <= 0.0) { return; }`, 'outlier probe', m);
  s = rewrite(s, '              testPair(P, j);', `              if (ccdDirectPair(i, j) && (direct || ccdDirect(j))) { continue; }
              testPair(P, j);`, 'long sweep ownership', m);
  s = rewrite(s, '            testPair(F, j);', `            if (ccdDirectPair(i, j) && (ccdDirect(i) || ccdDirect(j))) { continue; }
            testPair(F, j);`, 'fixed sweep ownership', m);
  if (s.includes('fn pccdTubeWalk(')) {
    s = rewrite(s, '          // A dynamic body whose own walk reaches back here:', `          if (bodies[i].angVel.w != SHAPE_PARTICLE && bodies[j].angVel.w != SHAPE_PARTICLE) { continue; }
          // A dynamic body whose own walk reaches back here:`, 'particle tube ownership', m);
  }
  return s + outliers(dynamic);
}
