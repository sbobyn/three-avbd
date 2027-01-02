// For the speculative contact plane and its ghost collisions see Catto, Continuous Collision (GDC 2013).
// Continuous collision for rigid bodies, first slice (STE-3343 WC-12, docs/WORLD_COLLIDERS_DESIGN.md §5):
// speculative contacts between a fast dynamic body and a fixed one, in the D2-5 form (./wgsl-collision.ts
// speculativeParticle). A solver whose GpuParams3D.ccdMinSpeed has never been above 0 compiles none of this:
// the variants are rewrites of the broadphase and contacts modules (as ./wgsl-self-collision.ts and
// ./wgsl-hull-vertices.ts rewrite theirs), so every default module is the text it was, byte for byte.
//
// Params.fineGrid.w holds the threshold (m/s; 0: off, every pad 0). A dynamic box, sail, sphere, capsule or
// hull whose last velocity is above it sweeps w = v·dt + g·dt² this step (the inertial target's move) and is
// padded by |w| against fixed bodies:
//
//   broadphase  testPair pairs it with a fixed body within |w| of touching (bounding spheres and boxes grown
//               by it, the face-axis test skipped for such pairs), and findPairs walks the grid cells the sweep
//               crosses as well as the 27 around it: up to CCD_MAX_REACH more cells along each axis the sweep
//               moves on (5 × 5 × 5 at the most). A sweep past that is cut short and reported in C_STAGED's
//               CCD_REACH_CAPPED bit (cleared by beginFrame); the large list (floors, slabs, meshes,
//               heightfields) is tested from every body, so the cap only concerns small fixed bodies.
//   contacts    narrowphase collides the pair with one shape grown by |w| (the mover; for a hull, which cannot
//               grow, the fixed box or sphere it meets instead), then moves the grown shape's points back to
//               its own surface (spheres and capsules along the normal, boxes to the box's closest point) and
//               puts the fixed body's point on the plane through it across the normal, so the two differ along
//               the normal only. A point whose surfaces are apart stores c0x = (gap + margin) / (1 − α), so the
//               row's c0x·(1 − α) is the whole gap: no force until the step would close it. Such contacts keep
//               no static-friction anchors (their points are found afresh each step). copyContacts (manifold
//               reuse) applies the same c0 rule.
//
// Meshes, heightfields and compounds (WC-13 slice 2, ccdGeometryWGSL): the geometryContacts module's sweeping
// bodies (dynamic compounds sweep too, from then on) are padded per triangle by their approach along its normal
// (on the centre's side of a double-sided one) plus their turn, when their swept bounding sphere comes within
// reach of it (ccdTriPad). Spheres and capsules grow by it (their points stay on their own surfaces). A box or
// hull keeps the triangle face's points within it of the plane; clear of the plane it meets the face only (the
// plane separates them), clipped where its sweep meets the plane. The triangle walks follow the sweep. A
// compound's children do as bodies of their shape against meshes. Against a fixed body (compoundContacts) a
// round piece of the mover grows, else the fixed piece it meets, unless that is a hull part (two hull pieces get
// no inflation). A rolling tread tests its sweep against actual faces, edges or a second roller (STE-4474).
// Each speculative manifold sets header bit 0 so emitStaged pins no static-friction
// anchors for them.
//
// The turn check (STE-3746, makeCcdTurnWGSL, its own pass after the solve): a pad holds the turn at the body's
// last angular velocity (ccdTurn), but a turn the step itself makes (the stopping step of a tilted box, a box spun up
// in a pile) is not foreseen, and its corners can end the step through a thin wall. After the solve, a box or hull
// whose turn this step moved its farthest point faster than the CCD speed has its corners (a hull's vertices) tested
// against each fixed body it has contacts with; corners that crossed that contact's plane this step are pushed back
// out. (The centre's move is the sweep's, which the pads already cover.)
//
// Turning movers (STE-3746 step 1): against a fixed body (ccdMoverTo: every pad site; the swept cell walk, ccdMover,
// follows the sweep only), a body sweeps when its speed and its farthest point's turn, |v| + |ω|·r, pass the
// threshold, as its pad holds both: a thin part turned into a surface at less than the speed is padded too.
//
// The collision stage composes the pads here with ./wgsl-ccd-dynamic.ts (incoming cells and long probes)
// and ./wgsl-ccd-convex.ts (linear SAT sweep, impact patches and compound pairs). The optional ccdDynamic
// extends rigid CCD to two moving bodies. None of these sweeps solves time of impact under full rotation.

import { BODY_LIFECYCLE_WGSL, C_STAGED, PRELUDE_3D, SHAPE_BOX, SHAPE_CAPSULE, SHAPE_GEOMETRY, SHAPE_PARTICLE } from './layout.ts';
import { rigidMarginHelper } from './wgsl-rigid-margin.ts';
import { STANDARD_SENSOR_BIT } from './sensor-preparation.ts';
import { GEOMETRY_KIND } from './geometry-buffer.ts';
import { GEOMETRY_SLOTS } from './wgsl-geometry.ts';

/** More grid cells than the 27 a swept body probes along each axis it moves on, at the most. */
export const CCD_MAX_REACH = 2;
/** C_STAGED bit: a sweep reached past CCD_MAX_REACH cells and was cut short (cleared each step by beginFrame). */
export const CCD_REACH_CAPPED = 2 ** 31;
/**
 * C_STAGED bits 27-30 (STE-3734): the cells a fast fixed body in the grid moves this step, at most CCD_MAX_REACH, a
 * thermometer of two bits a level (27 and 28 the fine level's, 29 and 30 the coarse one's), set by gridCount and read
 * by findPairs, which walks that much further around every probe. Cleared each step by beginFrame.
 */
export const CCD_FIXED_REACH_SHIFT = 27;
export const CCD_FIXED_REACH_MASK = 0xf << CCD_FIXED_REACH_SHIFT;
/**
 * Contact key bit 30 (STE-3732): a closed contact of a padded (sweeping) pair, set in the step that stops it. The next
 * step warm-starts its λ at 0, not at α·γ of the impact's push (which, with nothing left to stop, pushed the body back
 * out: the rebound). Free under CCD: only SDF vertex ids use it, and CCD refuses SDF backends. Key matching ignores it.
 * A marked SPHERE_FEATURE also carries the rolling bit so evalContact still takes step-start
 * arms. Strip that companion bit only when matching this exact native sphere feature.
 * Mesh sphere keys already carry their own rolling bit. Swept rigid patches (STE-4492) set both bits
 * even when open, to keep the same linearization arms and avoid warming from the speculative impulse.
 */
export const CCD_IMPACT_BIT = 2 ** 30;
const IMPACT = `0x${CCD_IMPACT_BIT.toString(16)}u`;
/** The impact step's push is not carried into the step after it (STE-3732). */
const IMPACT_COMMENT = '      // CCD (STE-3732): an impact\'s push is not carried into the step after it (CCD_IMPACT_BIT)\n';

/** Replace `from` (a string, or a pattern) in `code` by `to`, exactly `times` times (`what` names the site). */
function rewrite(code: string, from: string | RegExp, to: string, what: string, module: string, times = 1): string {
  const count = typeof from === 'string' ? code.split(from).length - 1 : (code.match(new RegExp(from.source, 'g')) ?? []).length;
  if (count !== times) throw new Error(`CCD: the ${module} module holds ${what} ${count} times, not ${times}; update ./wgsl-ccd.ts`);
  return typeof from === 'string' ? code.split(from).join(to) : code.replace(new RegExp(from.source, 'g'), to);
}

/** Shared by both modules: who sweeps, and how far. */
const CCD_BODY_WGSL = /* wgsl */ `
/** CCD (WC-12, ./wgsl-ccd.ts): body i's sweep this step, the inertial target's move v·dt + g·dt². */
fn ccdSweep(i: u32) -> vec3f {
  return bodies[i].vel.xyz * params.dt + params.up.xyz * (params.gravity * params.dt * params.dt);
}

/** How far body i's farthest point can turn this step at its last angular velocity: |ω|·(bounding radius)·dt. */
fn ccdTurn(i: u32) -> f32 {
  return length(bodies[i].angVel.xyz) * bodies[i].moment.w * params.dt;
}

/** Whether body i sweeps: dynamic, a box, sail, sphere, capsule, hull or compound (WC-13), faster than Params.fineGrid.w (> 0). */
fn ccdMover(i: u32) -> bool {
  let v = bodies[i].vel.xyz;
  let shape = bodies[i].angVel.w;
  return params.fineGrid.w > 0.0 && bodies[i].size.w > 0.0 && (shape == ${SHAPE_CAPSULE}.0 || shape > -0.5 || shape < ${SHAPE_GEOMETRY + 0.5}) && dot(v, v) > params.fineGrid.w * params.fineGrid.w;
}

// Against a fixed body j that moves (moveTo, Target.drive, set({ velocity, angularVelocity }); STE-3734), body i's sweep,
// turn and speed are relative to j's surface where i is: j's velocity plus its spin about its centre at i's. With j
// still, each is exactly ccdSweep(i), ccdTurn(i) and ccdMover(i)'s test.

/** Fixed body j's surface velocity at body i's centre. */
fn ccdSurface(i: u32, j: u32) -> vec3f {
  return bodies[j].vel.xyz + cross(bodies[j].angVel.xyz, bodies[i].pos.xyz - bodies[j].pos.xyz);
}

/** Body i's sweep against fixed body j: its own less j's surface's move at it this step. */
fn ccdSweepTo(i: u32, j: u32) -> vec3f {
  return ccdSweep(i) - ccdSurface(i, j) * params.dt;
}

/** Body i's turn against fixed body j: its own, and how far j's spin moves j's surface across i's bounding radius. */
fn ccdTurnTo(i: u32, j: u32) -> f32 {
  return ccdTurn(i) + length(bodies[j].angVel.xyz) * bodies[i].moment.w * params.dt;
}

/**
 * Whether body i sweeps against fixed body j: as ccdMover, at its speed relative to j's surface, and its farthest
 * point's turn (its own spin and j's across it, at its bounding radius; its own since STE-3746: a thin part turned into
 * the surface at less than the speed).
 */
fn ccdMoverTo(i: u32, j: u32) -> bool {
  let v = bodies[i].vel.xyz - ccdSurface(i, j);
  let shape = bodies[i].angVel.w;
  let t = params.fineGrid.w;
  let spin = (length(bodies[i].angVel.xyz) + length(bodies[j].angVel.xyz)) * bodies[i].moment.w;
  return t > 0.0 && bodies[i].size.w > 0.0 && (shape == ${SHAPE_CAPSULE}.0 || shape > -0.5 || shape < ${SHAPE_GEOMETRY + 0.5}) && (dot(v, v) > t * t || (spin > 0.0 && length(v) + spin > t));
}
`;

const BROADPHASE_WGSL = /* wgsl */ `${CCD_BODY_WGSL}
/** Body i's pad against j: its sweep's length (relative to j's surface) when i sweeps against j and j is fixed, else 0. */
fn ccdPad(i: u32, j: u32) -> f32 {
  if (bodies[j].size.w > 0.0 || !ccdMoverTo(i, j)) { return 0.0; }
  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j);
}

/** How far fixed body i's farthest point moves this step: its velocity and its spin at its bounding radius (STE-3734). */
fn ccdFixedTravel(i: u32) -> f32 {
  return (length(bodies[i].vel.xyz) + length(bodies[i].angVel.xyz) * bodies[i].moment.w) * params.dt;
}

/** Whether body i is a fixed body (not a particle) moving faster than Params.fineGrid.w (> 0) at its farthest point. */
fn ccdFixedFast(i: u32) -> bool {
  return params.fineGrid.w > 0.0 && bodies[i].size.w <= 0.0 && bodies[i].angVel.w != ${SHAPE_PARTICLE}.0 && ccdFixedTravel(i) > params.fineGrid.w * params.dt;
}

/** gridCount: a fast fixed body in the grid marks how many cells it moves this step at its level (C_STAGED bits 27-30). */
fn ccdMarkFixed(i: u32) {
  if (!ccdFixedFast(i)) { return; }
  let level = levelOf(i);
  let n = ceil(ccdFixedTravel(i) / select(params.fineGrid.x, params.cellSize, level == 1u));
  if (n > ${CCD_MAX_REACH}.0) { atomicOr(&counters[${C_STAGED}u], ${CCD_REACH_CAPPED}u); }
  let bits = select(1u, 3u, n > 1.0) << (${CCD_FIXED_REACH_SHIFT}u + 2u * level);
  atomicOr(&counters[${C_STAGED}u], bits);
}

/**
 * The cell offsets findPairs walks at \`level\`: the 27 around, those a sweeping body's sweep crosses, and as far
 * round as the fastest fixed body at that level moves this step (STE-3734); at most CCD_MAX_REACH more each way.
 */
fn ccdReach(i: u32, level: u32) -> array<vec3i, 2> {
  let f = i32(countOneBits((atomicLoad(&counters[${C_STAGED}u]) >> (${CCD_FIXED_REACH_SHIFT}u + 2u * level)) & 3u));
  var lo = vec3i(-1 - f);
  var hi = vec3i(1 + f);
  if (ccdMover(i)) {
    let size = select(params.fineGrid.x, params.cellSize, level == 1u);
    let w = ccdSweep(i);
    let n = min(ceil(abs(w) / size), vec3f(${CCD_MAX_REACH + 1}.0));
    if (any(n > vec3f(${CCD_MAX_REACH}.0))) { atomicOr(&counters[${C_STAGED}u], ${CCD_REACH_CAPPED}u); }
    let m = vec3i(min(n, vec3f(${CCD_MAX_REACH}.0)));
    lo -= select(vec3i(0), m, w < vec3f(0.0));
    hi += select(vec3i(0), m, w > vec3f(0.0));
    if (any(lo < vec3i(${-1 - CCD_MAX_REACH})) || any(hi > vec3i(${1 + CCD_MAX_REACH}))) { atomicOr(&counters[${C_STAGED}u], ${CCD_REACH_CAPPED}u); }
  }
  return array<vec3i, 2>(max(lo, vec3i(${-1 - CCD_MAX_REACH})), min(hi, vec3i(${1 + CCD_MAX_REACH})));
}

`;

/** polyOf(i) with a box grown by `pad` (a hull is never grown: ccdPad); hull modules only. */
const CCD_POLY_WGSL = /* wgsl */ `
/** polyOf(i) with a box grown by \`pad\` (a hull is never grown: ccdPad). */
fn ccdPoly(i: u32, pad: f32) -> Poly {
  var P = polyOf(i);
  P.h += vec3f(pad);
  return P;
}
`;

// Both hulls keep their true dimensions. The analytic tread can test its own
// sweep without displacing either support plane, unlike the general SAT path.
const TREAD_SWEEP_WGSL = /* wgsl */ `
fn ccdTreadMove(i: u32, j: u32, M: Poly, F: Poly, sign: f32) -> vec4f {
  // Spin about a circular tread's own axle moves material, but cannot
  // close a gap. Keep the tilt and any orbit of an offset child.
  let wi = bodies[i].angVel.xyz;
  var turn = length(wi) * bodies[i].moment.w;
  if (hasTread(M)) {
    let axis = qrotate(M.q, vec3f(0.0, 1.0, 0.0));
    turn = length(cross(wi, M.c - bodies[i].pos.xyz)) + length(cross(wi, axis)) * length(M.h.xy);
  }
  var sweep = ccdSweepTo(i, j);
  var wj = bodies[j].angVel.xyz;
  if (hasTread(F)) {
    let axis = qrotate(F.q, vec3f(0.0, 1.0, 0.0));
    let spin = axis * dot(axis, wj);
    sweep += cross(spin, bodies[i].pos.xyz - F.c) * params.dt;
    wj -= spin;
  }
  return vec4f(sign * sweep, (turn + length(wj) * bodies[i].moment.w) * params.dt);
}

fn ccdTreadSweep(a: u32, b: u32, A: Poly, B: Poly) -> vec4f {
  if (bodies[b].size.w <= 0.0 && ccdMoverTo(a, b)) { return ccdTreadMove(a, b, A, B, 1.0); }
  if (bodies[a].size.w <= 0.0 && ccdMoverTo(b, a)) { return ccdTreadMove(b, a, B, A, -1.0); }
  return vec4f(0.0);
}
`;

const makeContactsCcdWGSL = (hulls: boolean): string => /* wgsl */ `${CCD_BODY_WGSL}${hulls ? CCD_POLY_WGSL : ''}
/**
 * Body i's pad against j: its sweep's length when i sweeps, j is fixed, not a particle and not a hull as well
 * as i (two hulls: neither can grow), and the sweep can reach j (ccdSweepHits), else 0.
 */
fn ccdPad(i: u32, j: u32) -> f32 {
  if (bodies[j].size.w > 0.0 || bodies[j].angVel.w == -1.0 || !ccdMoverTo(i, j) || (isHull(i) && isHull(j)) || !ccdSweepHits(i, j)) { return 0.0; }
  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j);
}

/**
 * Whether body i's box (size: it holds the shape; a sphere's radius), swept along its sweep, meets fixed body j's
 * box (0.1 mm for round-off): a slab test along j's axes (conservative: other separating axes are not tried). A
 * pair whose sweep cannot reach the body gets no speculative contact (its fixed normal would stop a body passing
 * beside an edge).
 */
fn ccdSweepHits(i: u32, j: u32) -> bool {
  let q = bodies[j].rot;
  let p = qrotate(qconj(q), bodies[i].pos.xyz - bodies[j].pos.xyz);
  let w = qrotate(qconj(q), ccdSweepTo(i, j));
  // Body i's half widths along j's axes
  let hi = bodies[i].size.xyz * 0.5;
  let qi = qmul(qconj(q), bodies[i].rot);
  var e = abs(qrotate(qi, vec3f(1.0, 0.0, 0.0))) * hi.x + abs(qrotate(qi, vec3f(0.0, 1.0, 0.0))) * hi.y + abs(qrotate(qi, vec3f(0.0, 0.0, 1.0))) * hi.z;
  if (bodies[i].angVel.w == SHAPE_SPHERE) { e = vec3f(hi.x); }
  e += vec3f(ccdTurnTo(i, j));
  let h = bodies[j].size.xyz * 0.5 + e + vec3f(1e-4);
  var t0 = 0.0;
  var t1 = 1.0;
  for (var k = 0; k < 3; k++) {
    if (abs(w[k]) <= 1e-9 * h[k]) {
      if (abs(p[k]) > h[k]) { return false; }
    } else {
      let a = (-h[k] - p[k]) / w[k];
      let b = (h[k] - p[k]) / w[k];
      t0 = max(t0, min(a, b));
      t1 = min(t1, max(a, b));
    }
  }
  return t0 <= t1;
}

/** Whether body i is a sphere or capsule (grown exactly by a pad: its radius). */
fn ccdRound(i: u32) -> bool {
  return bodies[i].angVel.w == SHAPE_SPHERE || bodies[i].angVel.w == ${SHAPE_CAPSULE}.0;
}

/**
 * A point x found on body i's shape grown by \`pad\`, moved back to its own surface: a sphere's or capsule's
 * along n (from i towards the other body), a box's (or sail's) to the box's closest point.
 */
fn ccdBack(i: u32, x: vec3f, n: vec3f, pad: f32) -> vec3f {
  let shape = bodies[i].angVel.w;
  if (shape == SHAPE_SPHERE || shape == ${SHAPE_CAPSULE}.0) { return x - n * pad; }
  let q = bodies[i].rot;
  let c = bodies[i].pos.xyz;
  let h = bodies[i].size.xyz * 0.5;
  return c + qrotate(q, clamp(qrotate(qconj(q), x - c), -h, h));
}

`;

/**
 * The broadphase module `code` (makeBroadphaseWGSL, any variant, after the self-collision rewrite if any)
 * with CCD's pads and swept cell walk.
 */
export function ccdBroadphaseWGSL(code: string): string {
  const m = 'broadphase';
  let s = rewrite(code, 'fn beginFrame() {\n', 'fn beginFrame() {\n  // CCD (WC-12): no capped sweep and no fast fixed body yet this step\n' + `  atomicAnd(&counters[${C_STAGED}u], ~${(CCD_REACH_CAPPED | CCD_FIXED_REACH_MASK) >>> 0}u);\n`, 'beginFrame', m);
  s = rewrite(
    s,
    '  atomicAdd(&grid[cellHash(c, levelOf(i))], 1u);\n',
    '  atomicAdd(&grid[cellHash(c, levelOf(i))], 1u);\n  // CCD (STE-3734): a fast fixed body marks how far it moves\n  ccdMarkFixed(i);\n',
    'gridCount',
    m,
  );
  s = rewrite(
    s,
    '    let c = cellAt(i, 1u);\n    let F = probeOf(i);\n    for (var oz = -1; oz <= 1; oz++) {\n      for (var oy = -1; oy <= 1; oy++) {\n        for (var ox = -1; ox <= 1; ox++) {\n',
    '    let c = cellAt(i, 1u);\n    let F = probeOf(i);\n    // CCD (STE-3734): a fast fixed body walks the cells it moves across too\n' +
      `    let ccdF = select(0, i32(min(ceil(ccdFixedTravel(i) / params.cellSize), ${CCD_MAX_REACH}.0)), ccdFixedFast(i));\n` +
      '    for (var oz = -1 - ccdF; oz <= 1 + ccdF; oz++) {\n      for (var oy = -1 - ccdF; oy <= 1 + ccdF; oy++) {\n        for (var ox = -1 - ccdF; ox <= 1 + ccdF; ox++) {\n',
    'findFixedLarge\'s walk',
    m,
  );
  s = rewrite(s, 'fn testPair(P: Probe, j: u32) {', BROADPHASE_WGSL + 'fn testPair(P: Probe, j: u32) {', 'testPair', m);
  s = rewrite(s, '  let d = P.pos - bodies[j].pos.xyz;\n', '  // CCD (WC-12): a sweeping body and a fixed one are paired within the sweep\'s length\n  let ccd = max(ccdPad(P.index, j), ccdPad(j, P.index));\n  let d = P.pos - bodies[j].pos.xyz;\n', 'the pair offset', m);
  s = rewrite(s, /  let r = P\.radius \+ radius\(j\)( \+ pad)?;/, '  let r = P.radius + radius(j)$1 + ccd;', 'the radius sum', m);
  s = rewrite(s, 'aabbHalf(B) + vec3f(1e-4', 'aabbHalf(B) + vec3f(1e-4 + ccd', 'the box test', m);
  s = rewrite(s, '  if (faceSeparated(P.shape, B, d', '  if (ccd == 0.0 && faceSeparated(P.shape, B, d', 'the face-axis test', m);
  s = rewrite(
    s,
    '      let c = cellAt(i, level);\n      for (var oz = -1; oz <= 1; oz++) {\n        for (var oy = -1; oy <= 1; oy++) {\n          for (var ox = -1; ox <= 1; ox++) {\n',
    '      let c = cellAt(i, level);\n      // CCD (WC-12): the cells a sweep crosses too\n      let reach = ccdReach(i, level);\n' +
      '      for (var oz = reach[0].z; oz <= reach[1].z; oz++) {\n        for (var oy = reach[0].y; oy <= reach[1].y; oy++) {\n          for (var ox = reach[0].x; ox <= reach[1].x; ox++) {\n',
    'the 27-cell walk',
    m,
  );
  return s;
}

/**
 * A built-in contacts module `code` (makeContactsTemplate, any variant: hulls, sensors, witness, particles,
 * capsules, speculative) with CCD's speculative contacts in narrowphase and copyContacts.
 */
export function ccdContactsWGSL(code: string): string {
  const m = 'contacts';
  const hulls = code.includes('fn polyOf(');
  let s = rewrite(code, '@compute @workgroup_size(64)\nfn reuseManifolds(', makeContactsCcdWGSL(hulls) + '@compute @workgroup_size(64)\nfn reuseManifolds(', 'reuseManifolds', m);
  // copyContacts: an open contact of a sweeping body holds the whole gap
  s = rewrite(
    s,
    '    k.c0x = gap.x + params.contactMargin;\n',
    '    k.c0x = gap.x + params.contactMargin;\n    // CCD (WC-12): surfaces apart, the whole gap\n    if (max(ccdPad(a, b), ccdPad(b, a)) > 0.0 && gap.x > 0.0) { k.c0x = k.c0x / (1.0 - params.alpha); }\n',
    'copyContacts\' C(x-)',
    m,
  );
  s = rewrite(s, /  (let|var) A = makeBox\(a\);\n  (let|var) B = makeBox\(b\);\n/, '  var A = makeBox(a);\n  var B = makeBox(b);\n', 'the pair\'s boxes', m);
  s = rewrite(
    s,
    '  if (sphereA && sphereB) {\n',
    '  // CCD (WC-12): a sweeping body and a fixed one collide with one of them grown by the sweep\'s length: a\n' +
      '  // sphere or capsule itself; a box or hull the fixed shape it meets (whose face then clips its own points),\n' +
      '  // unless that is a hull (which cannot grow)\n' +
      '  let ccdA = ccdPad(a, b);\n  let ccdB = ccdPad(b, a);\n  let ccd = max(ccdA, ccdB);\n' +
      '  let growA = select(0.0, ccd, (ccdA > 0.0 && (ccdRound(a) || isHull(b))) || (ccdB > 0.0 && !ccdRound(b) && !isHull(a)));\n' +
      '  let growB = select(0.0, ccd, (ccdB > 0.0 && (ccdRound(b) || isHull(a))) || (ccdA > 0.0 && !ccdRound(a) && !isHull(b)));\n' +
      '  let ccdHA = A.h;\n  let ccdHB = B.h;\n  A.h += vec3f(growA);\n  B.h += vec3f(growB);\n' +
      '  if (sphereA && sphereB) {\n',
    'the sphere-sphere branch',
    m,
  );
  // The hull narrowphase reads polyOf, not A and B
  if (hulls) {
    if (s.includes('fn rollingPair(')) {
      s += TREAD_SWEEP_WGSL;
      s = rewrite(s, '  let ccd = max(ccdA, ccdB);', `  var ccd = max(ccdA, ccdB);
  if (isHull(a) && isHull(b)) { treadSweep = ccdTreadSweep(a, b, polyOf(a), polyOf(b)); }`, 'the tread sweep', m);
      // Mark the row only after the grow/back projection for ordinary shapes.
      s = rewrite(s, '  let onTread = isTreadKey(found.feature[0]);', `  let onTread = isTreadKey(found.feature[0]);
  if (onTread) { ccd = max(ccd, length(treadSweep.xyz) + treadSweep.w); }`, 'the tread gap', m);
      s = rewrite(s, 'rollingPair(polyOf(a), polyOf(b),', 'rollingPair(ccdPoly(a, growA), ccdPoly(b, growB),', 'the rolling pair', m);
    }
    s = rewrite(s, '      found = collidePoly(polyOf(a), polyOf(b), &sat);\n', '      found = collidePoly(ccdPoly(a, growA), ccdPoly(b, growB), &sat);\n', 'the poly pair', m);
  }
  s = rewrite(
    s,
    '  if (found.count == 0u) { return; }',
    '  if (found.count == 0u) { return; }\n' +
      '  // CCD (WC-12): the grown shape\'s points back to its own surface, the fixed body\'s on the plane through\n' +
      '  // them across the normal (sat.n, A towards B), so the two differ along the normal only\n' +
      '  if (ccd > 0.0) {\n    A.h = ccdHA;\n    B.h = ccdHB;\n    for (var i = 0u; i < found.count; i++) {\n' +
      '      if (growA > 0.0) { found.xA[i] = ccdBack(a, found.xA[i], sat.n, growA); }\n' +
      '      if (growB > 0.0) { found.xB[i] = ccdBack(b, found.xB[i], -sat.n, growB); }\n' +
      '      let gap = dot(found.xA[i] - found.xB[i], sat.n);\n' +
      '      if (ccdA > 0.0) { found.xB[i] = found.xA[i] - sat.n * gap; } else { found.xA[i] = found.xB[i] + sat.n * gap; }\n' +
      '    }\n  }',
    'the empty-pair return',
    m,
  );
  s = rewrite(s, '      if (stick != 0u && !anySphere', '      if (stick != 0u && ccd == 0.0 && !anySphere', 'the static-friction anchors', m);
  s = rewrite(s, 'if ((prevContacts[c].key & ', `if ((prevContacts[c].key & ~${IMPACT} & ~select(0u, SDF_ROLLING_BIT, found.feature[i] == SPHERE_FEATURE) & `, 'the warm start\'s key match', m);
  s = rewrite(s, '      lam = prev.lam;\n', IMPACT_COMMENT + `      lam = select(prev.lam, vec3f(0.0), (prev.key & ${IMPACT}) != 0u);\n`, 'the warm start', m);
  s = rewrite(
    s,
    'Contact(rA, found.feature[i] | stick, rB,',
    `Contact(rA, found.feature[i] | stick | select(0u, ${IMPACT} | select(0u, SDF_ROLLING_BIT, found.feature[i] == SPHERE_FEATURE), ccd > 0.0 && gap.x <= 0.0), rB,`,
    'the contact\'s key',
    m,
  );
  s = rewrite(
    s,
    '    k.lam = k.lam * params.alpha * params.gamma;\n',
    '    // CCD (STE-3732): an impact\'s push is not carried into the step after it; this step\'s impact marked\n' +
      `    k.lam = select(k.lam, vec3f(0.0), (k.key & ${IMPACT}) != 0u) * params.alpha * params.gamma;\n` +
      `    let sphereKey = (k.key & ~(STICK_BIT | SDF_ROLLING_BIT | ${IMPACT})) == SPHERE_FEATURE;\n` +
      `    let rolling = select(0u, SDF_ROLLING_BIT, sphereKey);\n` +
      `    k.key = (k.key & ~(${IMPACT} | rolling)) | select(0u, ${IMPACT} | rolling, max(ccdPad(a, b), ccdPad(b, a)) > 0.0 && gap.x <= 0.0);\n`,
    'copyContacts\' warm start',
    m,
  );
  s = rewrite(
    s,
    /    (let|var) c0 = vec3f\(gap\.x \+ params\.contactMargin, gap\.yz\);/,
    '    var c0 = vec3f(gap.x + params.contactMargin, gap.yz);\n' +
      '    // CCD (WC-12): surfaces apart, the whole gap, not 1 − α of it\n    if (ccd > 0.0 && gap.x > 0.0) { c0.x = c0.x / (1.0 - params.alpha); }',
    'the narrowphase\'s C(x-)',
    m,
  );
  return s;
}

/** The geometry module's CCD functions (WC-13): who sweeps, and per triangle by how much. */
const GEOMETRY_WGSL = /* wgsl */ `${CCD_BODY_WGSL}
/** The squared distance between segments p1 + s d1 and p2 + t d2 (s, t in [0, 1]; Ericson 5.1.9). */
fn ccdSegments(p1: vec3f, d1: vec3f, p2: vec3f, d2: vec3f) -> f32 {
  let r = p1 - p2;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  var s = 0.0;
  var t = 0.0;
  if (a <= 1e-12 && e <= 1e-12) { return dot(r, r); }
  if (a <= 1e-12) {
    t = clamp(f / e, 0.0, 1.0);
  } else {
    let c = dot(d1, r);
    if (e <= 1e-12) {
      s = clamp(-c / a, 0.0, 1.0);
    } else {
      let b = dot(d1, d2);
      let denom = a * e - b * b;
      if (denom > 0.0) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
      t = (b * s + f) / e;
      if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
      else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
    }
  }
  let x = p1 + d1 * s - (p2 + d2 * t);
  return dot(x, x);
}

/** Whether a sphere of radius e (0.1 mm for round-off) moving from p by w comes within reach of triangle (a, b, c): its ends, its crossing of the plane, its nearest points to the edges. */
fn ccdTriReach(p: vec3f, w: vec3f, e: f32, a: vec3f, b: vec3f, c: vec3f) -> bool {
  let r2 = (e + 1e-4) * (e + 1e-4);
  let x0 = p - closestOnTriangle(p, a, b, c).xyz;
  let x1 = p + w - closestOnTriangle(p + w, a, b, c).xyz;
  if (dot(x0, x0) <= r2 || dot(x1, x1) <= r2) { return true; }
  let n = cross(b - a, c - a);
  let s0 = dot(p - a, n);
  let s1 = dot(p + w - a, n);
  if (s0 * s1 < 0.0) {
    let x = p + w * (s0 / (s0 - s1));
    let y = x - closestOnTriangle(x, a, b, c).xyz;
    if (dot(y, y) <= r2) { return true; }
  }
  var cs = array<vec3f, 3>(a, b, c);
  for (var k = 0u; k < 3u; k++) {
    if (ccdSegments(p, w, cs[k], cs[(k + 1u) % 3u] - cs[k]) <= r2) { return true; }
  }
  return false;
}

/**
 * A sweeping shape's pad against triangle (a, b, c), all in one frame: centre p, bounding radius e, sweep w, turn
 * (0 and 0: not sweeping). Its approach along the triangle's normal (on the centre's side when \`twoSided\`) plus the
 * turn, when its swept bounding sphere (grown by the turn) comes within reach of the triangle; else 0 (a triangle
 * beside the sweep gets no speculative contact: its fixed normal would stop a body passing it).
 */
fn ccdTriPad(p: vec3f, w: vec3f, turn: f32, e: f32, a: vec3f, b: vec3f, c: vec3f, twoSided: bool) -> f32 {
  let cr = cross(b - a, c - a);
  let len = length(cr);
  if (!(len > 0.0)) { return 0.0; }
  var n = cr / len;
  if (twoSided && dot(p - a, n) < 0.0) { n = -n; }
  let pad = max(-dot(w, n), 0.0) + turn;
  if (!(pad > 0.0) || !ccdTriReach(p, w, e + turn, a, b, c)) { return 0.0; }
  return pad;
}
`;

/** Boxes and hulls against triangles: the sweep in the shape's frame (set per pair by polyContacts) and this triangle's pad (polyTriangle). */
const GEOMETRY_POLY_WGSL = /* wgsl */ `
var<private> ccdSweepS: vec3f;
var<private> ccdTurnS: f32;
var<private> ccdKeep: f32;
var<private> ccdShift: vec3f;
`;

/** Compound pieces against a fixed body's piece (compoundContacts). */
const GEOMETRY_PIECES_WGSL = /* wgsl */ `
/** Whether mover piece M's box, swept by w (grown by turn), meets fixed piece F's box (0.1 mm for round-off): a slab test along F's axes, as ccdSweepHits. */
fn ccdPiecesMeet(M: Piece, F: Piece, w: vec3f, turn: f32) -> bool {
  var t0 = 0.0;
  var t1 = 1.0;
  for (var k = 0; k < 3; k++) {
    let ax = F.b.ax[k];
    let e = abs(dot(M.b.ax[0], ax)) * M.b.h.x + abs(dot(M.b.ax[1], ax)) * M.b.h.y + abs(dot(M.b.ax[2], ax)) * M.b.h.z;
    let h = F.b.h[k] + e + turn + 1e-4;
    let p = dot(M.b.c - F.b.c, ax);
    let v = dot(w, ax);
    if (abs(v) <= 1e-9 * h) {
      if (abs(p) > h) { return false; }
    } else {
      let a = (-h - p) / v;
      let b = (h - p) / v;
      t0 = max(t0, min(a, b));
      t1 = min(t1, max(a, b));
    }
  }
  return t0 <= t1;
}

/** Whether piece P is a sphere or capsule (grown exactly by a pad: its radius). */
fn ccdRoundPiece(P: Piece) -> bool {
  return P.kind == PIECE_SPHERE || P.kind == PIECE_CAPSULE;
}

/** Whether piece P can be grown: not a hull (a hull part's kind is past PIECE_CAPSULE). */
fn ccdGrowable(P: Piece) -> bool {
  return P.kind <= PIECE_CAPSULE;
}

/** A point x found on piece P grown by \`pad\`, back on P itself: a round piece's along n (from P outwards), a box's to its closest point. */
fn ccdPieceBack(P: Piece, x: vec3f, n: vec3f, pad: f32) -> vec3f {
  if (ccdRoundPiece(P)) { return x - n * pad; }
  var y = P.b.c;
  for (var k = 0; k < 3; k++) { y += P.b.ax[k] * clamp(dot(x - P.b.c, P.b.ax[k]), -P.b.h[k], P.b.h[k]); }
  return y;
}
`;

/**
 * A geometryContacts module `code` (makeGeometryContactsWGSL, any variant) with CCD's per-triangle pads (WC-13, see
 * the file's comment) for each routine it holds: spheres, capsules, boxes and hulls, and compounds' children.
 */
export function ccdGeometryWGSL(code: string): string {
  const m = 'geometryContacts';
  const has = (name: string) => code.includes(`fn ${name}(`);
  const capsules = Number(has('capsuleContacts')) + Number(has('childCapsuleContacts'));
  const polys = Number(has('polyContacts')) + Number(has('childPolyContacts'));
  const spheres = 1 + Number(has('childSphereContacts'));
  const compounds = has('compoundContacts');
  const meshChildren = has('compoundGeometryContacts');
  const twoSided = 'meshDouble || (tv.w & TRI_DOUBLE_SIDED) != 0u';
  const sweep = (frame: string, on: string) =>
    `  // CCD (WC-13): the sweep (${frame}) and turn, when it sweeps (against the mesh's surface, STE-3734)\n  let ccdOn = ccdMoverTo(o, m);\n  let ccdW = select(vec3f(0.0), qrotate(qconj(${on}), ccdSweepTo(o, m)), ccdOn);\n  let ccdR = select(0.0, ccdTurnTo(o, m), ccdOn);\n`;
  let s = rewrite(
    code,
    '@compute @workgroup_size(64)\nfn geometryContacts(',
    GEOMETRY_WGSL + (polys > 0 ? GEOMETRY_POLY_WGSL : '') + (compounds ? GEOMETRY_PIECES_WGSL : '') + '@compute @workgroup_size(64)\nfn geometryContacts(',
    'geometryContacts',
    m,
  );

  // Spheres (bodies, compounds' sphere children): the walk covers the sweep; per triangle the radius grows by the pad,
  // the depth is the true one (its points: the sphere's own surface and the triangle)
  s = rewrite(
    s,
    /  var walk = meshBoxWalk\(h, p - vec3f\((R|r)\), p \+ vec3f\((R|r)\)\);\n/,
    sweep('mesh-local', 'qm') + '  var walk = meshBoxWalk(h, min(p, p + ccdW) - vec3f($1 + ccdR), max(p, p + ccdW) + vec3f($1 + ccdR));\n',
    'the sphere walk',
    m,
    spheres,
  );
  s = rewrite(
    s,
    /    let hit = sphereTriangle\(p, (R|r), thickness, meshVertex\(&walk, tv\.x\), meshVertex\(&walk, tv\.y\), meshVertex\(&walk, tv\.z\), tv\.w, meshDouble\);\n/,
    '    let ccdTa = meshVertex(&walk, tv.x);\n    let ccdTb = meshVertex(&walk, tv.y);\n    let ccdTc = meshVertex(&walk, tv.z);\n' +
      `    let ccdT = ccdTriPad(p, ccdW, ccdR, $1, ccdTa, ccdTb, ccdTc, ${twoSided});\n` +
      '    var hit = sphereTriangle(p, $1 + ccdT, thickness, ccdTa, ccdTb, ccdTc, tv.w, meshDouble);\n    hit.depth -= ccdT;\n',
    'the sphere-triangle test',
    m,
    spheres,
  );
  s = rewrite(s, '    staging[at] = vec4u(a, b, 1u, select(0u, 1u, pad > 0.0));\n', '    staging[at] = vec4u(a, b, 1u, select(0u, 1u, pad > 0.0 || ccdOn));\n', 'the sphere header', m);
  if (spheres > 1) s = rewrite(s, 'select(0u, STAGED_COMPOUND_A, sphereIsA)', 'select(0u, STAGED_COMPOUND_A, sphereIsA) | select(0u, 1u, ccdOn)', 'the sphere child\'s header', m);

  // Capsules (bodies, compounds' capsule children): the capsule's box and the walk cover the sweep; per triangle
  // the radius grows by the pad (the slot's depth and the staged points use the capsule's own)
  if (capsules > 0) {
    s = rewrite(
      s,
      '  let he = obbPad(vec3f(r, halfLength + r, r));\n',
      sweep('mesh-local', 'qm') + '  let he = obbPad(vec3f(r, halfLength + r, r)) + vec3f(ccdR);\n  let ccdWC = qrotate(toCapsule, ccdW);\n',
      'the capsule\'s box',
      m,
      capsules,
    );
    s = rewrite(
      s,
      '    if (!obbTouches(qrotate(toCapsule, ta - pc), qrotate(toCapsule, tb - pc), qrotate(toCapsule, tc - pc), he)) { continue; }\n',
      '    // CCD (WC-13): the box the capsule\'s box sweeps (its own axes)\n' +
        '    if (!obbTouches(qrotate(toCapsule, ta - pc) - ccdWC * 0.5, qrotate(toCapsule, tb - pc) - ccdWC * 0.5, qrotate(toCapsule, tc - pc) - ccdWC * 0.5, he + abs(ccdWC) * 0.5)) { continue; }\n',
      'the capsule\'s filter',
      m,
      capsules,
    );
    s = rewrite(
      s,
      '  var walk = meshBoxWalk(h, min(p0, p0 + d) - vec3f(r), max(p0, p0 + d) + vec3f(r));\n',
      '  var walk = meshBoxWalk(h, min(min(p0, p0 + d), min(p0, p0 + d) + ccdW) - vec3f(r + ccdR), max(max(p0, p0 + d), max(p0, p0 + d) + ccdW) + vec3f(r + ccdR));\n',
      'the capsule walk',
      m,
      capsules,
    );
    s = rewrite(
      s,
      '    let hit = capsuleTriangle(p0, d, r, thickness, ta, tb, tc, tv.w, meshDouble);\n',
      `    let ccdT = ccdTriPad(pc, ccdW, ccdR, halfLength + r, ta, tb, tc, ${twoSided});\n    let hit = capsuleTriangle(p0, d, r + ccdT, thickness, ta, tb, tc, tv.w, meshDouble);\n`,
      'the capsule-triangle test',
      m,
      capsules,
    );
    if (has('capsuleContacts')) s = rewrite(s, '    staging[at] = vec4u(a, b, count, 0u);\n', '    staging[at] = vec4u(a, b, count, select(0u, 1u, ccdOn));\n', 'the capsule header', m);
    if (has('childCapsuleContacts')) s = rewrite(s, 'select(0u, STAGED_COMPOUND_A, capsuleIsA)', 'select(0u, STAGED_COMPOUND_A, capsuleIsA) | select(0u, 1u, ccdOn)', 'the capsule child\'s header', m);
  }

  // Boxes and hulls (bodies, compounds' box children): the shape's box covers the sweep; polyTriangle keeps the
  // triangle face's points within the pad of its plane
  if (has('treadTriangle')) {
    s = rewrite(s, '  let pad = 0.0;\n  let shift = vec3f(0.0);\n  let sweep = vec2f(0.0);\n',
      '  let pad = ccdTriPad(vec3f(0.0), ccdSweepS, ccdTurnS, length(h), a, b, c, twoSided);\n' +
      '  let shift = -ccdSweepS * clamp(sep / max(-dot(ccdSweepS, n), 1e-9), 0.0, 1.0);\n' +
      '  let sweep = ccdSweepS.xz;\n',
      'the tread sweep', m);
  }
  if (polys > 0) {
    s = rewrite(
      s,
      '  let he = obbPad(P.h);\n',
      '  // CCD (WC-13): the sweep (the shape\'s frame) and turn, when it sweeps (polyTriangle reads them; against the mesh\'s surface, STE-3734)\n  let ccdOn = ccdMoverTo(o, m);\n' +
        '  ccdSweepS = select(vec3f(0.0), qrotate(qconj(qo), ccdSweepTo(o, m)), ccdOn);\n  ccdTurnS = select(0.0, ccdTurnTo(o, m), ccdOn);\n' +
        '  let he = obbPad(P.h) + vec3f(ccdTurnS);\n',
      'the shape\'s box',
      m,
      polys,
    );
    s = rewrite(
      s,
      '  var walk = meshBoxWalk(h, centre - ext, centre + ext);\n',
      '  // CCD (WC-13): the walk and the filter cover the box the shape\'s box sweeps\n  let ccdWM = qrotate(toMesh, ccdSweepS);\n' +
        '  var walk = meshBoxWalk(h, min(centre, centre + ccdWM) - ext, max(centre, centre + ccdWM) + ext);\n',
      'the shape\'s walk',
      m,
      polys,
    );
    s = rewrite(
      s,
      '    if (!obbTouches(a, b, c, he)) { continue; }\n',
      '    if (!obbTouches(a - ccdSweepS * 0.5, b - ccdSweepS * 0.5, c - ccdSweepS * 0.5, he + abs(ccdSweepS) * 0.5)) { continue; }\n',
      'the shape\'s filter',
      m,
      polys,
    );
    s = rewrite(
      s,
      '  let triSep = low - dot(a, nf);\n  if (triSep > 0.0) { return; }\n',
      '  let triSep = low - dot(a, nf);\n' +
        '  // CCD (WC-13): a shape that sweeps towards the triangle keeps the triangle face\'s points within its pad\n' +
        '  // (ccdTriPad) of the plane, not only those touching it. Clear of the plane (which then separates them, so its\n' +
        '  // normal is the speculative one), the face only, when the pad reaches it, clipped where the sweep meets the\n' +
        '  // plane (the triangle moved back along the sweep by that fraction of it, ccdShift: over a slope a body falling\n' +
        '  // plumb is over another triangle along the normal); polyPoint puts the points back on the plane itself\n' +
        '  ccdKeep = ccdTriPad(vec3f(0.0), ccdSweepS, ccdTurnS, length(P.h), a, b, c, meshDouble || (flags & TRI_DOUBLE_SIDED) != 0u);\n' +
        '  if (triSep > 0.0) {\n' +
        '    if (ccdKeep >= triSep) {\n' +
        '      ccdShift = -ccdSweepS * min(triSep / max(-dot(ccdSweepS, nf), 1e-9), 1.0);\n' +
        '      ccdKeep -= triSep - dot(ccdShift, nf);\n' +
        '      let moved = array<vec3f, 3>(a + ccdShift, b + ccdShift, c + ccdShift);\n' +
        '      if (!polyTriFace(P, moved, nf, deepest, tri, S)) { polyTriVertices(P, moved, nf, tri, S); }\n' +
        '      ccdShift = vec3f(0.0);\n    }\n' +
        '    return;\n  }\n',
      'the triangle\'s separation',
      m,
    );
    s = rewrite(
      s,
      '      let dist = dot(poly[i], nf) - off;\n      if (dist > POLY_PLANE_EPSILON) { continue; }\n',
      '      let dist = dot(poly[i], nf) - off;\n      if (dist > POLY_PLANE_EPSILON + ccdKeep) { continue; }\n',
      'polyTriFace\'s points',
      m,
    );
    s = rewrite(
      s,
      '    let dist = dot(p, nf) - off;\n    if (dist > POLY_PLANE_EPSILON) { continue; }\n',
      '    let dist = dot(p, nf) - off;\n    if (dist > POLY_PLANE_EPSILON + ccdKeep) { continue; }\n',
      'polyTriVertices\' points',
      m,
    );
    s = rewrite(
      s,
      'fn polyPoint(S: ptr<function, PolySlots>, i: u32, n: vec3f, nw: vec3f, q: vec3f, w: vec3f, key: u32) {\n',
      'fn polyPoint(S: ptr<function, PolySlots>, i: u32, n: vec3f, nw: vec3f, q: vec3f, w0: vec3f, key: u32) {\n  // CCD (WC-13): the point on the triangle itself, not on the moved one (polyTriangle)\n  let w = w0 - ccdShift;\n',
      'polyPoint',
      m,
    );
    if (has('polyContacts')) s = rewrite(s, '    staging[at] = vec4u(ia, ib, count, STAGED_LOCAL);\n', '    staging[at] = vec4u(ia, ib, count, STAGED_LOCAL | select(0u, 1u, ccdOn));\n', 'the box header', m);
    if (has('childPolyContacts')) s = rewrite(s, 'select(0u, STAGED_COMPOUND_A, shapeIsA)', 'select(0u, STAGED_COMPOUND_A, shapeIsA) | select(0u, 1u, ccdOn)', 'the box child\'s header', m);
  }

  // Compounds: against a mesh, a child within reach of the mesh's sphere and the sweep; against a fixed body, the
  // mover's round piece grows by its pad, else the fixed piece it meets, when the piece's sweep reaches it
  if (meshChildren) {
    s = rewrite(
      s,
      '    if (dot(d, d) > (C.reach + reach) * (C.reach + reach)) { continue; }\n',
      '    if (dot(d, d) > (C.reach + reach + ccdP) * (C.reach + reach + ccdP)) { continue; }\n',
      'the child reach',
      m,
    );
    s = rewrite(
      s,
      '  let reach = bodies[m].moment.w;\n  var made = 0u;\n',
      '  let reach = bodies[m].moment.w;\n  // CCD (WC-13): the sweep\'s reach\n  let ccdP = select(0.0, length(ccdSweepTo(o, m)) + ccdTurnTo(o, m), ccdMoverTo(o, m));\n  var made = 0u;\n',
      'the compound\'s reach',
      m,
    );
  }
  if (compounds) {
    s = rewrite(
      s,
      '  let capacity = arrayLength(&staging) / STAGED_VEC4S;\n  let centreB = bodies[b].pos.xyz;\n',
      '  // CCD (WC-13): a sweeping body against a fixed one (not a particle), its pad\n' +
        '  let ccdA = select(0.0, length(ccdSweepTo(a, b)) + ccdTurnTo(a, b), bodies[b].size.w <= 0.0 && bodies[b].angVel.w != SHAPE_PARTICLE && ccdMoverTo(a, b));\n' +
        '  let ccdB = select(0.0, length(ccdSweepTo(b, a)) + ccdTurnTo(b, a), bodies[a].size.w <= 0.0 && bodies[a].angVel.w != SHAPE_PARTICLE && ccdMoverTo(b, a));\n' +
        '  let capacity = arrayLength(&staging) / STAGED_VEC4S;\n  let centreB = bodies[b].pos.xyz;\n',
      'the pair\'s pads',
      m,
    );
    s = rewrite(s, '(A.reach + reachB) * (A.reach + reachB)', '(A.reach + reachB + ccdA + ccdB) * (A.reach + reachB + ccdA + ccdB)', 'the reach of B', m);
    s = rewrite(
      s,
      '      let d = A.b.c - B.b.c;\n      if (dot(d, d) > (A.reach + B.reach) * (A.reach + B.reach)) { continue; }\n      var sat: Sat;\n      var found = collidePieces(A, B, &sat);\n',
      '      // CCD (WC-13): the mover\'s round piece grown by its pad, else the fixed piece unless a hull (two hull\n' +
        '      // pieces: neither can grow), when its sweep reaches it\n' +
        '      var ccd = 0.0;\n      var ccdGrowA = false;\n' +
        '      if (ccdA > 0.0 && (ccdRoundPiece(A) || ccdGrowable(B)) && ccdPiecesMeet(A, B, ccdSweepTo(a, b), ccdTurnTo(a, b))) { ccd = ccdA; ccdGrowA = ccdRoundPiece(A); }\n' +
        '      if (ccdB > 0.0 && (ccdRoundPiece(B) || ccdGrowable(A)) && ccdPiecesMeet(B, A, ccdSweepTo(b, a), ccdTurnTo(b, a))) { ccd = ccdB; ccdGrowA = !ccdRoundPiece(B); }\n' +
        '      var ccdPA = A;\n      var ccdPB = B;\n' +
        '      if (ccd > 0.0) {\n        if (ccdGrowA) { ccdPA.b.h += vec3f(ccd); ccdPA.reach += ccd; } else { ccdPB.b.h += vec3f(ccd); ccdPB.reach += ccd; }\n      }\n' +
        '      let d = A.b.c - B.b.c;\n      if (dot(d, d) > (ccdPA.reach + ccdPB.reach) * (ccdPA.reach + ccdPB.reach)) { continue; }\n      var sat: Sat;\n      var found = collidePieces(ccdPA, ccdPB, &sat);\n',
      'the piece pair',
      m,
    );
    s = rewrite(
      s,
      '        if (particleB) { found.xB[k] += sat.n * pad; }\n',
      '        if (particleB) { found.xB[k] += sat.n * pad; }\n' +
        '        // CCD (WC-13): the grown piece\'s point back on it, the other on the plane through the mover\'s across the normal\n' +
        '        if (ccd > 0.0) {\n' +
        '          if (ccdGrowA) { found.xA[k] = ccdPieceBack(A, found.xA[k], sat.n, ccd); } else { found.xB[k] = ccdPieceBack(B, found.xB[k], -sat.n, ccd); }\n' +
        '          let gap = dot(found.xA[k] - found.xB[k], sat.n);\n' +
        '          if (ccdA > 0.0) { found.xB[k] = found.xA[k] - sat.n * gap; } else { found.xA[k] = found.xB[k] + sat.n * gap; }\n' +
        '        }\n',
      'the points moved back',
      m,
    );
    const treads = has('rollingPair');
    if (treads) {
      s += TREAD_SWEEP_WGSL;
      // One invocation tests several child pairs. Reset between pairs so a
      // hull sweep cannot leak into an inflated box test on the same body.
      s = rewrite(s, '      var ccdPB = B;', `      var ccdPB = B;
      treadSweep = vec4f(0.0);
      if (ccdA + ccdB > 0.0 && A.kind == PIECE_HULL && B.kind == PIECE_HULL && (hasTread(polyOfPiece(A)) || hasTread(polyOfPiece(B)))) {
        treadSweep = ccdTreadSweep(a, b, polyOfPiece(A), polyOfPiece(B));
        ccdPA.reach += ccdA + ccdB;
      }`, 'the compound tread sweep', m);
    }
    const swept = treads ? ' || (isTreadKey(found.feature[0]) && any(treadSweep != vec4f(0.0)))' : '';
    s = rewrite(s, 'STAGED_COMPOUND | select(0u, 1u, pad > 0.0));', `STAGED_COMPOUND | select(0u, 1u, pad > 0.0 || ccd > 0.0${swept}));`, 'the compound header', m);
  }
  return s;
}

/** The capsule slot fill's two lines (./wgsl-geometry.ts capsuleContactsText): a slot's points nearest each end of the segment. */
const SLOT_LO = '      if (fresh || ti < lt[best] || (ti == lt[best] && key < lk[best])) { lq[best] = hit.q[i]; lw[best] = hit.w[i]; lt[best] = ti; lk[best] = key; }\n';
const SLOT_HI = '      if (fresh || ti > ht[best] || (ti == ht[best] && key < hk[best])) { hq[best] = hit.q[i]; hw[best] = hit.w[i]; ht[best] = ti; hk[best] = key; }\n';

/**
 * Opt-in (GpuSolverOptions.ccdCapsuleTouchingFirst, STE-3760, 2026-12-06; docs/FINDINGS.md 2026-12-06 "Why `ccd` leaves
 * capsules deeper on terrain" and "`ccdCapsuleTouchingFirst`"): a CCD geometryContacts module `code` (ccdGeometryWGSL's)
 * with another rule in the capsule-triangle slot fill, for capsule bodies and compounds' capsule children alike; `code`
 * itself when off, or when it holds no capsule routine.
 *
 * A slot keeps two points, the lowest and highest along the capsule's segment, whatever their depth. CCD tests each
 * triangle with the radius grown by the pad, so open points (depth < 0 at the capsule's own radius) near the ends
 * displace a touching point between them, and capsules rest deeper (the 99th percentile of a pour 2.0-2.2 cm against
 * 1.3-1.6 cm). The rule: for a capsule whose own sweep is at most the CCD speed's (it is padded by its turn, not its
 * speed), a touching point is not displaced by an open one; among points of one kind, lowest and highest as before. A
 * capsule over the speed keeps every speculative point, so the tunnelling protection is CCD's own.
 */
export function ccdCapsuleTouchingFirstWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const routines = code.split(SLOT_LO).length - 1;
  if (routines === 0) return code;
  const m = 'geometryContacts (ccdCapsuleTouchingFirst)';
  if (!code.includes('let ccdW = ')) throw new Error(`CCD: ${m} needs a CCD geometry module (ccdGeometryWGSL first); update ./wgsl-ccd.ts`);
  let s = rewrite(
    code,
    SLOT_LO,
    '      // CCD (STE-3760, ccdCapsuleTouchingFirst): padded by its turn only, a touching point is not displaced by an open one\n' +
      '      let ccdOpen = select(0u, 1u, depth < 0.0 && length(ccdW) <= params.fineGrid.w * params.dt);\n' +
      '      if (fresh || ccdOpen < ccdLo[best] || (ccdOpen == ccdLo[best] && (ti < lt[best] || (ti == lt[best] && key < lk[best])))) { lq[best] = hit.q[i]; lw[best] = hit.w[i]; lt[best] = ti; lk[best] = key; ccdLo[best] = ccdOpen; }\n',
    'the slot\'s low point',
    m,
    routines,
  );
  s = rewrite(
    s,
    SLOT_HI,
    '      if (fresh || ccdOpen < ccdHi[best] || (ccdOpen == ccdHi[best] && (ti > ht[best] || (ti == ht[best] && key < hk[best])))) { hq[best] = hit.q[i]; hw[best] = hit.w[i]; ht[best] = ti; hk[best] = key; ccdHi[best] = ccdOpen; }\n',
    'the slot\'s high point',
    m,
    routines,
  );
  return s + `\n// CCD (ccdCapsuleTouchingFirst): whether a slot's low and high points are open ones\nvar<private> ccdLo: array<u32, ${GEOMETRY_SLOTS}>;\nvar<private> ccdHi: array<u32, ${GEOMETRY_SLOTS}>;\n`;
}

/** An emitStaged module `code` (makeEmitStagedWGSL, any variant): a speculative manifold's contacts pin no static-friction anchors (WC-13). */
export function ccdEmitStagedWGSL(code: string): string {
  const m = 'emitStaged';
  const compounds = code.includes('const STAGED_COMPOUND =');
  let s = rewrite(
    code,
    '      if (stick != 0u && (key & SDF_ROLLING_BIT) == 0u) {\n',
    '      // CCD (WC-13): a speculative contact\'s points are found afresh each step\n      if (stick != 0u && !speculative && (key & SDF_ROLLING_BIT) == 0u) {\n',
    'the static-friction anchors',
    m,
  );
  // STE-3732: CCD_IMPACT_BIT, as the contacts module's (a compound's reused contacts too)
  s = rewrite(s, '(prevContacts[c].key & ~STICK_BIT) == key', `(prevContacts[c].key & ~(STICK_BIT | ${IMPACT})) == key`, 'the warm start\'s key match', m);
  s = rewrite(s, '      lam = prev.lam;\n', IMPACT_COMMENT + `      lam = select(prev.lam, vec3f(0.0), (prev.key & ${IMPACT}) != 0u);\n`, 'the warm start', m);
  if (compounds) {
    s = rewrite(s, '      key = k.key & ~STICK_BIT;\n', `      key = k.key & ~(STICK_BIT | ${IMPACT});\n`, 'the reused key', m);
    s = rewrite(s, '      lam = k.lam;\n', IMPACT_COMMENT + `      lam = select(k.lam, vec3f(0.0), (k.key & ${IMPACT}) != 0u);\n`, 'the reused warm start', m);
  }
  s = rewrite(
    s,
    'Contact(rA, key | stick, rB,',
    `Contact(rA, key | stick | select(0u, ${IMPACT}, speculative && gap.x <= 0.0 && ((key & SDF_ROLLING_BIT) == 0u || bodies[other].angVel.w == SHAPE_SPHERE)), rB,`,
    'the contact\'s key',
    m,
  );
  return s;
}

/**
 * The turn check (STE-3746): one thread per body slot, after the solve (its velocities written), when CCD is on.
 *
 * A dynamic box or hull whose turn this step moved its farthest point more than the CCD speed (Params.fineGrid.w) times
 * dt (the turn, 2·acos|w| of rot·initialRot⁻¹, times its bounding radius; the centre's move is the sweep's, which the
 * pads cover) walks its adjacency (this step's, sorted, so the order is fixed). For each pair with a fixed body (not a particle), the plane is the pair's normal (out of the fixed body)
 * through the fixed body's outermost contact point. A corner crossed it this step when it started no deeper than the
 * contact margin (the overlap a resting contact keeps) and ends deeper than twice it; the body is pushed out along the
 * normal until the deepest such corner is at the margin again, and its velocity into the plane is removed. Its spin is
 * not changed, and no λ is: the push is a position correction outside the solve.
 *
 * Bindings: params, bodies (read-write), this step's contacts and manifolds, the adjacency, counters, and with `hulls`
 * the hull buffer (six storage buffers at the most).
 *
 * With `compounds` (GpuSolverOptions.ccdTurnCompounds, STE-3746; the solver's default since 2026-12-06, and off the
 * text is what it was), a
 * dynamic compound is checked too, qualified by its turn at its bounding radius (moment.w) as a box: every part's
 * points against every pair it has with a fixed body, its own child's or not. A part's points: a box child's 8 corners,
 * a hull child's vertices, a sphere or capsule child's two end centres moved r against the normal. The compound's
 * record is in the geometry buffer, which is the hull buffer, so the binding is the same sixth storage buffer.
 */
export const makeCcdTurnWGSL = (hulls: boolean, compounds = false, fraction?: number, sensors = false): string => /* wgsl */ `
${PRELUDE_3D}${fraction === undefined ? '' : rigidMarginHelper(fraction)}
${BODY_LIFECYCLE_WGSL}
const SHAPE_BOX = ${SHAPE_BOX}.0;
const SHAPE_PARTICLE = ${SHAPE_PARTICLE}.0;${compounds ? `
const SHAPE_CAPSULE = ${SHAPE_CAPSULE}.0;
const SHAPE_GEOMETRY = ${SHAPE_GEOMETRY}.0;
const COMPOUND_KIND = ${GEOMETRY_KIND.COMPOUND}u;
const CCD_NO_COMPOUND = 0xffffffffu;` : ''}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(4) var<storage, read> adj: array<u32>;
@group(0) @binding(5) var<storage, read> counters: array<u32>;
${hulls || compounds ? '@group(0) @binding(6) var<storage, read> hulls: array<vec4u>;\n' : ''}
/** Body i's corner count: 8 for a box${hulls ? ', its vertex count for a hull' : ' (a hull collides as its box)'}. */
fn ccdCornerCount(i: u32) -> u32 {
${hulls ? '  if (bodies[i].angVel.w >= SHAPE_HULL) { return hulls[u32(bodies[i].angVel.w - SHAPE_HULL + 0.5)].y; }\n' : ''}  return 8u;
}

/** Body i's corner v in its own frame. */
fn ccdCorner(i: u32, v: u32) -> vec3f {
${hulls ? `  if (bodies[i].angVel.w >= SHAPE_HULL) {
    let h = hulls[u32(bodies[i].angVel.w - SHAPE_HULL + 0.5)];
    return bitcast<vec4f>(hulls[h.x + v]).xyz;
  }
` : ''}  let e = bodies[i].size.xyz * 0.5;
  return vec3f(select(-e.x, e.x, (v & 1u) != 0u), select(-e.y, e.y, (v & 2u) != 0u), select(-e.z, e.z, (v & 4u) != 0u));
}
${compounds ? `
/** Dynamic body i's compound record header in the geometry buffer (the hull buffer), or CCD_NO_COMPOUND. */
fn ccdCompound(i: u32) -> u32 {
  if (bodies[i].angVel.w >= SHAPE_GEOMETRY + 0.5) { return CCD_NO_COMPOUND; }
  let h = u32(SHAPE_GEOMETRY - bodies[i].angVel.w + 0.5);
  if (hulls[h].x != COMPOUND_KIND) { return CCD_NO_COMPOUND; }
  return h;
}

/**
 * How deep the compound b (its record at h, its centre now at pos) must move out along n for its deepest part point
 * that crossed the plane this step to be back at the margin (0: none crossed), as ccdTurnCheck tests a box's corners.
 */
fn ccdCompoundDepth(h: u32, b: Body, pos: vec3f, n: vec3f, plane: f32, margin: f32) -> f32 {
  var depth = 0.0;
  // The normal in the body's frame at the step's start and end, then in each part's: a point's height is a dot product
  let bodyBefore = qrotate(qconj(b.initialRot), n);
  let bodyAfter = qrotate(qconj(b.rot), n);
  for (var k = 0u; k < hulls[h].y; k++) {
    let at = h + 1u + 3u * k;
    let place = bitcast<vec4f>(hulls[at]);
    let turn = qconj(bitcast<vec4f>(hulls[at + 1u]));
    let e = bitcast<vec4f>(hulls[at + 2u]).xyz * 0.5;
    // A box's 8 corners; a hull's vertices; a sphere's or capsule's two end centres (e.y = its h + r, e.x = r)
    let round = place.w == SHAPE_SPHERE || place.w == SHAPE_CAPSULE;
    let isHull = place.w >= SHAPE_HULL - 0.5;
    var record = vec4u(0u);
    if (isHull) { record = hulls[u32(place.w - SHAPE_HULL + 0.5)]; }
    let r = select(0.0, e.x, round);
    let points = select(select(8u, record.y, isHull), 2u, round);
    let partBefore = qrotate(turn, bodyBefore);
    let partAfter = qrotate(turn, bodyAfter);
    let base = vec2f(dot(n, b.initialPos.xyz) + dot(bodyBefore, place.xyz), dot(n, pos) + dot(bodyAfter, place.xyz)) - r - plane;
    for (var v = 0u; v < points; v++) {
      var p = vec3f(select(-e.x, e.x, (v & 1u) != 0u), select(-e.y, e.y, (v & 2u) != 0u), select(-e.z, e.z, (v & 4u) != 0u));
      if (round) { p = vec3f(0.0, select(-1.0, 1.0, v == 1u) * (e.y - e.x), 0.0); }
      if (isHull) { p = bitcast<vec4f>(hulls[record.x + v]).xyz; }
      let before = base.x + dot(partBefore, p);
      let after = base.y + dot(partAfter, p);
      if (before >= -margin && after < -2.0 * margin) { depth = max(depth, -after - margin); }
    }
  }
  return depth;
}
` : ''}
@compute @workgroup_size(64)
fn ccdTurnCheck(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || params.fineGrid.w <= 0.0 || !bodyEnabled(i)) { return; }
  let b = bodies[i];${compounds ? `
  let compound = ccdCompound(i);` : ''}
  if (b.size.w <= 0.0 || !(b.angVel.w == SHAPE_BOX || b.angVel.w >= SHAPE_HULL${compounds ? ' || compound != CCD_NO_COMPOUND' : ''})) { return; }
  // How far its farthest point turned this step (the turn at the bounding radius; the centre's move is the sweep's)
  let dq = qmul(b.rot, qconj(b.initialRot));
  let turn = 2.0 * acos(min(abs(dq.w), 1.0));
  if (turn * b.moment.w <= params.fineGrid.w * params.dt) { return; }
${fraction === undefined ? '  let margin = params.contactMargin;\n' : ''}  let corners = ${compounds ? 'select(ccdCornerCount(i), 0u, compound != CCD_NO_COMPOUND)' : 'ccdCornerCount(i)'};
  let manifoldCount = min(counters[C_MANIFOLDS], params.manifoldCapacity);
  var pos = b.pos.xyz;
  var vel = b.vel.xyz;
  var pushed = false;
  for (var e = adj[i]; e < adj[i + 1u]; e++) {
    let id = adj[params.adjListOffset + e];
    if (id < params.jointCount || id - params.jointCount >= manifoldCount) { continue; }
    let mf = manifolds[id - params.jointCount];
    let count = pairCount(mf);
    let isA = mf.ids.x == i;
    let j = select(mf.ids.x, mf.ids.y, isA);
    if (count == 0u || bodies[j].size.w > 0.0 || bodies[j].angVel.w == SHAPE_PARTICLE) { continue; }
${sensors ? `    if ((contacts[mf.ids.z].key & ${STANDARD_SENSOR_BIT}u) != 0u) { continue; }\n` : ''}${fraction === undefined ? '' : '    let margin = rigidMargin(i, j, params.contactMargin);\n'}    // The plane: the pair's normal out of the fixed body, through its outermost contact point
    let n = select(-mf.geo.xyz, mf.geo.xyz, isA);
    var plane = -3.0e38;
    for (var c = mf.ids.z; c < mf.ids.z + count; c++) {
      let r = select(contacts[c].rA, contacts[c].rB, isA);
      plane = max(plane, dot(n, bodies[j].pos.xyz + qrotate(bodies[j].rot, r)));
    }
    // The deepest corner that crossed it this step
    var depth = 0.0;${compounds ? `
    if (compound != CCD_NO_COMPOUND) { depth = ccdCompoundDepth(compound, b, pos, n, plane, margin); }` : ''}
    for (var v = 0u; v < corners; v++) {
      let p = ccdCorner(i, v);
      let before = dot(n, b.initialPos.xyz + qrotate(b.initialRot, p)) - plane;
      let after = dot(n, pos + qrotate(b.rot, p)) - plane;
      if (before >= -margin && after < -2.0 * margin) { depth = max(depth, -after - margin); }
    }
    if (depth > 0.0) {
      pos += n * depth;
      vel -= n * min(dot(vel, n), 0.0);
      pushed = true;
    }
  }
  if (pushed) {
    bodies[i].pos = vec4f(pos, b.pos.w);
    bodies[i].vel = vec4f(vel, b.vel.w);
  }
}
`;
