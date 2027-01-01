// STE-4492. A convex polytope cannot be inflated by changing Poly.h. Clip the time
// interval against the actual supporting planes in the existing SAT traversal.
// The native and compound modules share the traversal, clipping and feature keys.
// Only the CCD variants with convex pairs pay for it.
import { SDF_ROLLING_BIT } from './layout.ts';
import { CCD_IMPACT_BIT } from './wgsl-ccd.ts';

function replace(code: string, site: string, text: string): string {
  const parts = code.split(site);
  if (parts.length !== 2) throw new Error(`convex CCD: expected one ${site.slice(0, 60)}, found ${parts.length - 1}`);
  return parts.join(text);
}

const SWEEP = /* wgsl */ `
// One invocation can test several child pairs. The caller sets travel for each
// pair, and collidePoly starts a fresh interval for every SAT traversal.
var<private> polyTravel: vec3f;
var<private> polySwept: bool;
var<private> polyEnter: f32;
var<private> polyExit: f32;
var<private> polyFirst: Sat;

// Along an outward support plane of A - B, the pair overlaps while
// gap - t * closing <= 0. Only divide when the boundary is inside the
// step. An initially overlapping axis can rule out a later hit.
fn clipPolyTime(gap: f32, n: vec3f, kind: u32, ia: u32, ib: u32) {
  let closing = dot(n, polyTravel);
  if (gap > 0.0) {
    if (closing < gap) { polyExit = -1.0; return; }
    let t = gap / closing;
    if (t > polyEnter) {
      polyEnter = t;
      polyFirst = Sat(kind, ia, ib, gap, n, true);
    }
  } else if (closing < gap) {
    polyExit = min(polyExit, gap / closing);
  }
}
`;

// The standard bias prefers faces in a resting patch. At first impact the
// last plane entered determines the normal, including edge/edge impacts.
const IMPACT = /* wgsl */ `  if (polyEnter > polyExit) { return none; }
  if (polyEnter > 0.0) {
    *sat = polyFirst;
    // Form the patch in B's translating frame. Undo just the travel on A
    // to put each anchor on its own surface at the start of the step.
    let offset = polyTravel * polyEnter;
    var moved = A;
    moved.c += offset;
    let hit = polyFirst;
    var found: Found;
    if (hit.kind == AXIS_EDGE) {
      found = hullEdgeContact(moved, B, EdgeQuery(hit.sep, hit.ia, hit.ib, hit.n, true));
    } else {
      let first = hit.kind == AXIS_FACE_A;
      found = hullFaceContact(moved, B, first, select(hit.ib, hit.ia, first));
    }
    for (var k = 0u; k < found.count; k++) { found.xA[k] -= offset; }
    return found;
  }`;

function sweptSat(code: string): string {
  let s = replace(code, 'fn queryFaces(A: Poly, B: Poly)', SWEEP + 'fn queryFaces(A: Poly, B: Poly, first: bool)');
  s = replace(s, '    if (s > out.sep) { out = FaceQuery(s, f); }', `    if (any(polyTravel != vec3f(0.0))) {
      if (first) { clipPolyTime(s, p.xyz, AXIS_FACE_A, f, 0u); }
      else { clipPolyTime(s, -p.xyz, AXIS_FACE_B, 0u, f); }
      if (polyEnter > polyExit) { break; }
    }
    if (s > out.sep) { out = FaceQuery(s, f); }`);
  s = replace(s, '      if (s > out.sep) { out = EdgeQuery(s, i, j, n, true); }', `      if (any(polyTravel != vec3f(0.0))) {
        clipPolyTime(s, n, AXIS_EDGE, i, j);
        if (polyEnter > polyExit) { return out; }
      }
      if (s > out.sep) { out = EdgeQuery(s, i, j, n, true); }`);
  s = replace(s, `  let fa = queryFaces(A, B);
  if (fa.sep > 0.0) { return none; }
  let fb = queryFaces(B, A);
  if (fb.sep > 0.0) { return none; }
  let eq = queryEdges(A, B);
  if (eq.valid && eq.sep > 0.0) { return none; }`, `  polyEnter = 0.0;
  polyExit = 1.0;
  let moving = any(polyTravel != vec3f(0.0));
  // Keep the impact rule on the step that arrests the residual closing
  // velocity, even when the surfaces already touch at the start of it.
  polySwept = moving;
  let fa = queryFaces(A, B, true);
  if (polyEnter > polyExit || (!moving && fa.sep > 0.0)) { return none; }
  let fb = queryFaces(B, A, false);
  if (polyEnter > polyExit || (!moving && fb.sep > 0.0)) { return none; }
  let eq = queryEdges(A, B);
  if (!moving && eq.valid && eq.sep > 0.0) { return none; }
${IMPACT}`);
  return s;
}

const motion = (dynamic: boolean): string => /* wgsl */ `
fn polyMotion(a: u32, b: u32) -> vec3f {
  if (bodies[b].size.w <= 0.0 && ccdMoverTo(a, b)) { return ccdSweepTo(a, b); }
  if (bodies[a].size.w <= 0.0 && ccdMoverTo(b, a)) { return -ccdSweepTo(b, a); }${dynamic ? `
  if (bodies[a].size.w > 0.0 && bodies[b].size.w > 0.0 && (ccdMoverTo(a, b) || ccdMoverTo(b, a))) {
    // Both inertial targets include the same gravity.
    return (bodies[a].vel.xyz - bodies[b].vel.xyz) * params.dt;
  }` : ''}
  return vec3f(0.0);
}
`;

/** Preserve the analytic tread test, including a moving support or second
 * roller. polyTravel already contains the orbit of each child centre. */
function treadMotion(code: string, dynamic: boolean, child: boolean): string {
  if (!code.includes('fn ccdTreadSweep(')) return code;
  let s = child
    ? replace(code, 'A.kind == PIECE_HULL && B.kind == PIECE_HULL && (hasTread(',
      '(A.kind == PIECE_HULL || B.kind == PIECE_HULL) && !ccdRoundPiece(A) && !ccdRoundPiece(B) && (hasTread(')
    : replace(code, '  if (isHull(a) && isHull(b)) { treadSweep = ccdTreadSweep(a, b, polyOf(a), polyOf(b)); }',
      `  if ((isHull(a) || isHull(b)) && !sphereA && !sphereB && !ccdRound(a) && !ccdRound(b) && (hasTread(polyOf(a)) || hasTread(polyOf(b)))) {
    treadSweep = ccdTreadSweep(a, b, polyOf(a), polyOf(b));
    ccd = 0.0;
  }`);
  if (child) s = replace(s, '        treadSweep = ccdTreadSweep(a, b, polyOfPiece(A), polyOfPiece(B));',
    '        treadSweep = ccdTreadSweep(a, b, polyOfPiece(A), polyOfPiece(B));\n        ccd = 0.0;');
  if (!dynamic) return s;
  const site = 'fn ccdTreadSweep(a: u32, b: u32, A: Poly, B: Poly) -> vec4f {';
  return replace(s, site, `fn polyTurn(i: u32, P: Poly) -> f32 {
  if (!hasTread(P)) { return ccdTurn(i); }
  let axle = qrotate(P.q, vec3f(0.0, 1.0, 0.0));
  return length(cross(bodies[i].angVel.xyz, axle)) * length(P.h.xy) * params.dt;
}

${site}
  if (bodies[a].size.w > 0.0 && bodies[b].size.w > 0.0 && (ccdMoverTo(a, b) || ccdMoverTo(b, a))) {
    return vec4f(polyTravel, polyTurn(a, A) + polyTurn(b, B));
  }`);
}

// Use the two existing marker semantics together. The normal force is an
// impact (never warm-start it again), and the arms stay at the linearization
// pose. Re-evaluating them after each body rotates feeds a tiny off-centre
// impulse back into the patch at the scale of the entire flight.
const PATCH_BITS = `${CCD_IMPACT_BIT | SDF_ROLLING_BIT}u`;

// Split the harmonic mean of two moving bodies' inertial stiffnesses
// over the patch. For equal masses the whole patch has stiffness m / dt².
// A fixed wall has no alternating solve. Start at 32× the moving body's
// inertia (a first normal correction of 32/33 for a centred hit) so even
// a clipped, slightly asymmetric patch carries the load on both edges.
const PATCH_PENALTY = /* wgsl */ `
fn polyPenalty(a: u32, b: u32, count: u32) -> f32 {
  var inverse = 0.0;
  if (bodies[a].size.w > 0.0) { inverse += 1.0 / bodies[a].size.w; }
  if (bodies[b].size.w > 0.0) { inverse += 1.0 / bodies[b].size.w; }
  let scale = select(32.0, 2.0, bodies[a].size.w > 0.0 && bodies[b].size.w > 0.0);
  return min(PENALTY_MAX, scale / (inverse * params.dt * params.dt * f32(count)));
}
`;

// A sweep's surface anchors can be separated tangentially at the start of
// the step. Cancel their pre-impact travel in C(x-) as on the normal row,
// otherwise friction opposes motion before the bodies have met.
function patchRows(code: string, active: string, staged = false): string {
  const feature = staged ? 'key' : 'found.feature[i]';
  const start = `    contacts[base + i] = Contact(rA, ${feature} | stick`;
  return replace(code, start, `    let sweptPatch = ${active};
    if (sweptPatch) {
      if (gap.x > 0.0) {
        c0.y = c0.y / (1.0 - params.alpha);
        c0.z = c0.z / (1.0 - params.alpha);
      }
      pen.x = polyPenalty(a, b, ${staged ? 'head.w >> 8u' : 'count'});
    }
${start} | select(0u, ${PATCH_BITS}, sweptPatch)`) + PATCH_PENALTY;
}

// Several children can hit at once. Share the stiffness among the points
// actually kept, including after replacing a shallow child in a full slot.
// Bits 8..15 of the transient header hold the swept point count (max 4×8).
const COUNT_POINTS = /* wgsl */ `  if (ccdA + ccdB > 0.0 && made > 1u) {
    var total = 0u;
    for (var k = 0u; k < made; k++) { total += staging[keptSlot[k] * STAGED_VEC4S].w >> 8u; }
    if (total > 0u) {
      for (var k = 0u; k < made; k++) {
        let at = keptSlot[k] * STAGED_VEC4S;
        let flags = staging[at].w;
        if ((flags >> 8u) != 0u) { staging[at].w = (flags & 255u) | (total << 8u); }
      }
    }
  }`;

/** Apply after the fixed/dynamic CCD pads and before the other contact variants. */
export function convexContactsWGSL(code: string, dynamic: boolean): string {
  const pair = 'ccd > 0.0 && ccdDynamicPair(a, b)';
  if (!code.includes('fn polyOf(')) return dynamic ? patchRows(code, pair) : code;
  let s = sweptSat(code) + motion(dynamic);
  const rolling = s.includes('fn rollingPair(');
  const pad = (rolling ? 'var' : 'let') + ' ccd = max(ccdA, ccdB);';
  s = replace(s, pad, `var ccd = max(ccdA, ccdB);
  if ((isHull(a) || isHull(b)) && !sphereA && !sphereB && !ccdRound(a) && !ccdRound(b)) {
    polyTravel = polyMotion(a, b);
    if (any(polyTravel != vec3f(0.0))) { ccd = 0.0; }
  }`);
  // These points are already on the two real shapes. Mark the gap after
  // ccdBack, so the ordinary growth correction cannot change the patch.
  s = replace(s, '  let n = -sat.n;', `  ccd = max(ccd, length(polyTravel));
  let n = -sat.n;`);
  s = replace(s, '  let count = pairCount(prev);\n  let m = atomicAdd', `  let count = pairCount(prev);
  var swept = max(ccdPad(a, b), ccdPad(b, a)) > 0.0;
  if (isHull(a) && isHull(b)) { swept = any(polyMotion(a, b) != vec3f(0.0)); }
  let m = atomicAdd`);
  s = s.replaceAll('max(ccdPad(a, b), ccdPad(b, a)) > 0.0 && gap.x', 'swept && gap.x');
  s = replace(s, '  copyContacts(prev);', `  // A fast pair needs a fresh time interval even if its previous anchors
  // still lie within the reuse tolerance.
  if ((isHull(a) || isHull(b)) && any(polyMotion(a, b) != vec3f(0.0))) { return false; }
  copyContacts(prev);`);
  return patchRows(treadMotion(s, dynamic, false), dynamic ? `polySwept || (${pair})` : 'polySwept');
}

/** CCD's geometry module. Mesh pairs have already returned before this loop. */
export function convexCompoundWGSL(code: string, dynamic: boolean): string {
  if (!code.includes('fn compoundContacts(')) return code;
  const hulls = code.includes('fn polyOfPiece(');
  let s = code;
  if (dynamic) {
    // One pad per dynamic pair. Prefer the round piece, otherwise grow
    // the box. The two hull case keeps both shapes at their real sizes.
    s = replace(s, '  let ccdA = select(0.0, length(ccdSweepTo(a, b)) + ccdTurnTo(a, b), bodies[b].size.w <= 0.0 && bodies[b].angVel.w != SHAPE_PARTICLE && ccdMoverTo(a, b));', `  let both = bodies[a].size.w > 0.0 && bodies[b].size.w > 0.0 &&
    bodies[a].angVel.w != SHAPE_PARTICLE && bodies[b].angVel.w != SHAPE_PARTICLE && (ccdMoverTo(a, b) || ccdMoverTo(b, a));
  var ccdA = select(0.0, length(ccdSweepTo(a, b)) + ccdTurnTo(a, b), bodies[b].size.w <= 0.0 && bodies[b].angVel.w != SHAPE_PARTICLE && ccdMoverTo(a, b));
  let relative = (bodies[a].vel.xyz - bodies[b].vel.xyz) * params.dt;
  let turns = ccdTurn(a) + ccdTurn(b);
  if (both) { ccdA = length(relative) + turns; }`);
    s = replace(s, '      if (ccdA > 0.0 && (ccdRoundPiece(A) || ccdGrowable(B))', `      if (both && ccdA > 0.0 && (ccdGrowable(A) || ccdGrowable(B)) && ccdPiecesMeet(A, B, relative, turns)) {
        ccd = ccdA;
        ccdGrowA = ccdRoundPiece(A) || !ccdGrowable(B);
      }
      if (!both && ccdA > 0.0 && (ccdRoundPiece(A) || ccdGrowable(B))`);
  }
  if (!hulls && !dynamic) return s;
  const active = [];
  if (dynamic) active.push('(both && ccd > 0.0)');
  if (hulls) {
    active.push('polySwept');
    if (dynamic && s.includes('fn ccdTreadSweep(')) active.push('(both && isTreadKey(found.feature[0]) && any(treadSweep != vec4f(0.0)))');
    s = sweepChildren(s, dynamic);
  }
  s = replace(s, 'found.count, STAGED_COMPOUND |', `found.count, STAGED_COMPOUND | select(0u, found.count << 8u, ${active.join(' || ')}) |`);
  const end = '  if (report != 0u) { atomicOr(&counters[C_STAGED], report); }';
  const at = s.indexOf(end, s.indexOf('fn compoundContacts('));
  if (at < 0) throw new Error('convex CCD: compound loop end missing');
  return s.slice(0, at) + COUNT_POINTS + '\n' + s.slice(at);
}

function sweepChildren(code: string, dynamic: boolean): string {
  let s = sweptSat(code) + motion(dynamic);
  s = replace(s, '      var ccdPB = B;', `      var ccdPB = B;
      polyTravel = vec3f(0.0);
      polySwept = false;
      if (ccdA + ccdB > 0.0 && (A.kind == PIECE_HULL || B.kind == PIECE_HULL) && !ccdRoundPiece(A) && !ccdRoundPiece(B)) {
        polyTravel = polyMotion(a, b);
        // Include the velocity of an offset child in its parent's frame.
        let wa = bodies[a].angVel.xyz;
        let wb = bodies[b].angVel.xyz;
        if (bodies[a].size.w > 0.0) {
          polyTravel += params.dt * cross(wa - select(wb, vec3f(0.0), bodies[b].size.w > 0.0), A.b.c - bodies[a].pos.xyz);
        }
        if (bodies[b].size.w > 0.0) {
          polyTravel -= params.dt * cross(wb - select(wa, vec3f(0.0), bodies[a].size.w > 0.0), B.b.c - bodies[b].pos.xyz);
        }
        if (any(polyTravel != vec3f(0.0))) { ccd = 0.0; ccdPA.reach += length(polyTravel); }
      }`);
  // The piece pair was swept without growth. No projection onto a grown shape.
  s = replace(s, 'pad > 0.0 || ccd > 0.0', 'pad > 0.0 || ccd > 0.0 || any(polyTravel != vec3f(0.0))');
  return treadMotion(s, dynamic, true);
}

/** Only non-mesh compound pairs can carry a swept point count. */
export function convexEmitWGSL(code: string): string {
  return patchRows(code, '(head.w >> 8u) != 0u', true);
}

/** The normal penalty is already mass scaled. Repeatedly adding β times
 * the remaining travel makes a light pair track whichever body ran first.
 * Only a moving pair shares this penalty. A fixed support does not move
 * between iterations and keeps the normal ramp. */
export function dynamicDualWGSL(code: string): string {
  return replace(code, '    if (e.F.x < 0.0) { pen.x =', `    let sweptPatch = (k.key & ${PATCH_BITS}) == ${PATCH_BITS} && params.fineGrid.w > 0.0 &&
      bodies[A.index].size.w > 0.0 && bodies[B.index].size.w > 0.0;
    if (!sweptPatch && e.F.x < 0.0) { pen.x =`);
}
