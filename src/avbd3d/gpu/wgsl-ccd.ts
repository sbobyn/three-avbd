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
// Not covered: two dynamic bodies, hull against hull, rotation (the sweep is the centre's), and meshes and
// heightfields (their pairs are padded by the broadphase but geometryContacts does not use it: the next slice).

import { C_STAGED, SHAPE_CAPSULE } from './layout.ts';

/** More grid cells than the 27 a swept body probes along each axis it moves on, at the most. */
export const CCD_MAX_REACH = 2;
/** C_STAGED bit: a sweep reached past CCD_MAX_REACH cells and was cut short (cleared each step by beginFrame). */
export const CCD_REACH_CAPPED = 2 ** 31;

/** Replace `from` (a string, or a pattern matched once) in `code` by `to`, exactly once (`what` names the site). */
function rewrite(code: string, from: string | RegExp, to: string, what: string, module: string): string {
  const count = typeof from === 'string' ? code.split(from).length - 1 : (code.match(new RegExp(from.source, 'g')) ?? []).length;
  if (count !== 1) throw new Error(`CCD: the ${module} module holds ${what} ${count} times, not once; update ./wgsl-ccd.ts`);
  return typeof from === 'string' ? code.split(from).join(to) : code.replace(from, to);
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

/** Whether body i sweeps: dynamic, a box, sail, sphere, capsule or hull, faster than Params.fineGrid.w (> 0). */
fn ccdMover(i: u32) -> bool {
  let v = bodies[i].vel.xyz;
  let shape = bodies[i].angVel.w;
  return params.fineGrid.w > 0.0 && bodies[i].size.w > 0.0 && (shape == ${SHAPE_CAPSULE}.0 || shape > -0.5) && dot(v, v) > params.fineGrid.w * params.fineGrid.w;
}
`;

const BROADPHASE_WGSL = /* wgsl */ `${CCD_BODY_WGSL}
/** Body i's pad against j: its sweep's length when i sweeps and j is fixed, else 0. */
fn ccdPad(i: u32, j: u32) -> f32 {
  if (bodies[j].size.w > 0.0 || !ccdMover(i)) { return 0.0; }
  return length(ccdSweep(i)) + ccdTurn(i);
}

/** The cell offsets findPairs walks at \`level\`: the 27 around, and those a sweeping body's sweep crosses. */
fn ccdReach(i: u32, level: u32) -> array<vec3i, 2> {
  var lo = vec3i(-1);
  var hi = vec3i(1);
  if (ccdMover(i)) {
    let size = select(params.fineGrid.x, params.cellSize, level == 1u);
    let w = ccdSweep(i);
    let n = min(ceil(abs(w) / size), vec3f(${CCD_MAX_REACH + 1}.0));
    if (any(n > vec3f(${CCD_MAX_REACH}.0))) { atomicOr(&counters[${C_STAGED}u], ${CCD_REACH_CAPPED}u); }
    let m = vec3i(min(n, vec3f(${CCD_MAX_REACH}.0)));
    lo -= select(vec3i(0), m, w < vec3f(0.0));
    hi += select(vec3i(0), m, w > vec3f(0.0));
  }
  return array<vec3i, 2>(lo, hi);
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

const makeContactsCcdWGSL = (hulls: boolean): string => /* wgsl */ `${CCD_BODY_WGSL}${hulls ? CCD_POLY_WGSL : ''}
/**
 * Body i's pad against j: its sweep's length when i sweeps, j is fixed, not a particle and not a hull as well
 * as i (two hulls: neither can grow), and the sweep can reach j (ccdSweepHits), else 0.
 */
fn ccdPad(i: u32, j: u32) -> f32 {
  if (bodies[j].size.w > 0.0 || bodies[j].angVel.w == -1.0 || !ccdMover(i) || (isHull(i) && isHull(j)) || !ccdSweepHits(i, j)) { return 0.0; }
  return length(ccdSweep(i)) + ccdTurn(i);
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
  let w = qrotate(qconj(q), ccdSweep(i));
  // Body i's half widths along j's axes
  let hi = bodies[i].size.xyz * 0.5;
  let qi = qmul(qconj(q), bodies[i].rot);
  var e = abs(qrotate(qi, vec3f(1.0, 0.0, 0.0))) * hi.x + abs(qrotate(qi, vec3f(0.0, 1.0, 0.0))) * hi.y + abs(qrotate(qi, vec3f(0.0, 0.0, 1.0))) * hi.z;
  if (bodies[i].angVel.w == SHAPE_SPHERE) { e = vec3f(hi.x); }
  e += vec3f(ccdTurn(i));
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
  let s = rewrite(code, 'fn beginFrame() {\n', 'fn beginFrame() {\n  // CCD (WC-12): no capped sweep yet this step\n' + `  atomicAnd(&counters[${C_STAGED}u], ~${CCD_REACH_CAPPED}u);\n`, 'beginFrame', m);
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
    '    k.c0x = dot(basis[0], d) + params.contactMargin;\n',
    '    k.c0x = dot(basis[0], d) + params.contactMargin;\n    // CCD (WC-12): surfaces apart, the whole gap\n    if (max(ccdPad(a, b), ccdPad(b, a)) > 0.0 && dot(basis[0], d) > 0.0) { k.c0x = k.c0x / (1.0 - params.alpha); }\n',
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
  s = rewrite(
    s,
    /    (let|var) c0 = vec3f\(dot\(basis\[0\], d\) \+ params\.contactMargin, dot\(basis\[1\], d\), dot\(basis\[2\], d\)\);/,
    '    var c0 = vec3f(dot(basis[0], d) + params.contactMargin, dot(basis[1], d), dot(basis[2], d));\n' +
      '    // CCD (WC-12): surfaces apart, the whole gap, not 1 − α of it\n    if (ccd > 0.0 && dot(basis[0], d) > 0.0) { c0.x = c0.x / (1.0 - params.alpha); }',
    'the narrowphase\'s C(x-)',
    m,
  );
  return s;
}
