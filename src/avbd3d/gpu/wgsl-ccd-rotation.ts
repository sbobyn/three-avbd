// STE-3746. Angular CCD uses the same endpoint as qadd and follows the
// shortest arc from the initial pose. The separating plane at a trial pose
// bounds how far we can advance without skipping contact, even if both ends
// of the step are disjoint. No world substeps or intermediate GPU readbacks.
import { COMPOUND_CHILD_MASK } from './compound-keys.ts';
import { parallelTurnsWGSL } from './wgsl-ccd-children.ts';
import { roundSweepWGSL } from './wgsl-ccd-round.ts';
import { SDF_ROLLING_BIT, SHAPE_CAPSULE, SHAPE_GEOMETRY } from './layout.ts';
import { CCD_IMPACT_BIT } from './wgsl-ccd.ts';

function replace(code: string, site: string, text: string): string {
  const parts = code.split(site);
  if (parts.length !== 2) throw new Error(`rotational CCD: expected one ${site.slice(0, 65)}, found ${parts.length - 1}`);
  return parts.join(text);
}

// A raw long-clip key with reference face 60..63 cannot be produced by a
// hull (32 vertices, at most 60 faces). Keep both child indices, the three
// point bits, the separating axis kind and nine bits of impact time.
// This is transient. Impact rows never carry a warm-start impulse forward.
const TURN_TAG = 0x1800f000;
const MASK = TURN_TAG | SDF_ROLLING_BIT | CCD_IMPACT_BIT;
const TURN_MASK = `${MASK}u`;
const TICKS = 511;
const POINT = 3; // A moving rounded tip has no face to carry the other body.

export function rotationImpact(key: number): number | undefined {
  return (key & MASK) === MASK ? ((key >>> 3) & TICKS) / TICKS : undefined;
}

const ARC = /* wgsl */ `
fn turnVector(i: u32) -> vec3f {
  let v = bodies[i].angVel.xyz * params.dt;
  let w = length(v);
  if (w < 1e-5) { return v; }
  return v * (2.0 * atan(0.5 * w) / w);
}

fn turnQuat(v: vec3f, t: f32) -> vec4f {
  let a = length(v);
  if (a < 1e-5) { return normalize(vec4f(v * (t * 0.5), 1.0)); }
  let u = 0.5 * t * a;
  return vec4f(v * (sin(u) / a), cos(u));
}

fn turnFraction(key: u32) -> f32 {
  return f32((key >> 3u) & ${TICKS}u) / ${TICKS}.0;
}
`;

const FRAMES = /* wgsl */ `
// At a continuing, nearly parallel face contact a few ulps of tilt
// should not transfer the reference frame from a long blade to its load.
fn turnFace(x: Sat, y: Sat, preferB: bool) -> Sat {
  let aligned = dot(x.n, y.n) > 0.99999 && max(x.sep, y.sep) <= 0.5 * PLANE_EPSILON
    && abs(x.sep - y.sep) <= max(PLANE_EPSILON, 0.1 * params.contactMargin);
  if (select(y.sep > x.sep, preferB, aligned)) { return y; }
  return x;
}

`;

const motion = (dynamic: boolean) => /* wgsl */ `
fn turnShape(i: u32) -> bool {
  let s = bodies[i].angVel.w;
  return s >= 0.0 || s == ${SHAPE_CAPSULE}.0 || s <= ${SHAPE_GEOMETRY}.0;
}

fn turnFast(a: u32, b: u32) -> bool {
  if (params.fineGrid.w <= 0.0${dynamic ? '' : ' || (bodies[a].size.w > 0.0 && bodies[b].size.w > 0.0)'}) { return false; }
  if (!turnShape(a) || !turnShape(b)) { return false; }
  return ccdTurn(a) + ccdTurn(b) > params.fineGrid.w * params.dt;
}

fn turnTravel(a: u32, b: u32) -> vec3f {
  let delta = (bodies[a].vel.xyz - bodies[b].vel.xyz) * params.dt;
  let g = params.up.xyz * (params.gravity * params.dt * params.dt);
  return delta + (select(0.0, 1.0, bodies[a].size.w > 0.0) - select(0.0, 1.0, bodies[b].size.w > 0.0)) * g;
}
`;

// A block near a hub can be below threshold even though the tip is
// fast. A block matching the local surface velocity can also have a
// small nonzero pad. Bound centre travel separately in both cases.
// Rotation can grow an AABB half width by at most the bounding radius.
export function rotationBroadphaseWGSL(code: string, dynamic: boolean): string {
  return replace(code, '  let ccd = max(ccdPad(P.index, j), ccdPad(j, P.index));',
    `  var ccd = max(ccdPad(P.index, j), ccdPad(j, P.index));
  if (turnFast(P.index, j)) {
    let growth = min(ccdTurn(P.index), P.radius) + min(ccdTurn(j), radius(j));
    ccd = max(ccd, length(turnTravel(P.index, j)) + growth);
  }`) + motion(dynamic);
}

const BOX = /* wgsl */ `
fn turnAxis(A: Box, B: Box, axis: vec3f, kind: u32, ia: u32, ib: u32, best: ptr<function, Sat>) {
  let l2 = dot(axis, axis);
  if (l2 < 1e-10) { return; }
  var n = axis * inverseSqrt(l2);
  let d = dot(B.c - A.c, n);
  if (d < 0.0) { n = -n; }
  let gap = abs(d) - projRadius(A, n) - projRadius(B, n);
  if (!(*best).valid || gap > (*best).sep + select(0.0, 0.25 * PLANE_EPSILON, kind == AXIS_EDGE)) {
    *best = Sat(kind, ia, ib, gap, n, true);
  }
}

fn turnSeparation(A: Box, B: Box, preferB: bool) -> Sat {
  var x: Sat;
  var y: Sat;
  for (var i = 0u; i < 3u; i++) {
    turnAxis(A, B, A.ax[i], AXIS_FACE_A, i, 0u, &x);
    turnAxis(A, B, B.ax[i], AXIS_FACE_B, 0u, i, &y);
  }
  var best = turnFace(x, y, preferB);
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      turnAxis(A, B, cross(A.ax[i], B.ax[j]), AXIS_EDGE, i, j, &best);
    }
  }
  return best;
}

fn turnPatch(A: Box, B: Box, h: Sat) -> Found {
  if (h.kind == AXIS_EDGE) { return edgeContact(A, B, h.ia, h.ib, h.n); }
  return faceManifold(A, B, h.kind == AXIS_FACE_A, select(h.ib, h.ia, h.kind == AXIS_FACE_A), h.n);
}
`;

const HULL = /* wgsl */ `
fn turnSeparation(A: Poly, B: Poly, preferB: bool) -> Sat {
  let a = queryFaces(A, B, true);
  let b = queryFaces(B, A, false);
  let best = turnFace(Sat(AXIS_FACE_A, a.face, 0u, a.sep, facePlane(A, a.face).xyz, true),
    Sat(AXIS_FACE_B, 0u, b.face, b.sep, -facePlane(B, b.face).xyz, true), preferB);
  // A positive face gap already gives a valid separating plane. Try the
  // more expensive edge products only once the face tests are inconclusive.
  if (best.sep > PLANE_EPSILON) { return best; }
  let e = queryEdges(A, B);
  if (e.valid && e.sep > best.sep + 0.25 * PLANE_EPSILON) {
    return Sat(AXIS_EDGE, e.ea, e.eb, e.sep, e.n, true);
  }
  return best;
}

fn turnPatch(A: Poly, B: Poly, h: Sat) -> Found {
  if (h.kind == AXIS_EDGE) { return hullEdgeContact(A, B, EdgeQuery(h.sep, h.ia, h.ib, h.n, true)); }
  return hullFaceContact(A, B, h.kind == AXIS_FACE_A, select(h.ib, h.ia, h.kind == AXIS_FACE_A));
}
`;

function sweep(hulls: boolean, dynamic: boolean, code: string): string {
  const shape = hulls ? 'Poly' : 'Box';
  const round = roundSweepWGSL(hulls, code.includes('fn closestSegmentParams('));
  return ARC + motion(dynamic) + FRAMES + (hulls ? HULL : BOX) + round + /* wgsl */ `
// In a frame following one body, its supports are fixed. The other
// rotates at |wa-wb|. Bound the centre projection by its tangent plus
// the maximum curvature over the remaining interval. Solving
// rate*s + 1/2*accel*s² = gap avoids stalling when the velocities match.
fn turnAdvance(gap: f32, rate: f32, accel: f32, left: f32) -> f32 {
  let v = max(rate, 0.0);
  if ((v + 0.5 * accel * left) * left <= gap) { return left; }
  return 2.0 * gap / (v + sqrt(v * v + 2.0 * accel * gap));
}

// A fresh invocation (or child) starts at zero. A nonzero payload
// includes contacts already touching when the turn starts.
const TURN_MISS = 0xffffffffu;
var<private> turnBits: u32;

fn turnAt(base: ${shape}, centre: vec3f, q: vec4f, p: vec3f) -> ${shape} {
  var moved = base;
  moved.c = p + qrotate(q, base.c - centre);
  ${hulls ? 'moved.q = qmul(q, base.q);' : 'for (var j = 0u; j < 3u; j++) { moved.ax[j] = qrotate(q, base.ax[j]); }'}
  return moved;
}

fn turnSweep(a: u32, b: u32, A0: ${shape}, B0: ${shape}, roundA: bool, roundB: bool, sat: ptr<function, Sat>, found: ptr<function, Found>) {
  let wa = turnVector(a);
  let wb = turnVector(b);
  let ca = bodies[a].pos.xyz;
  let cb = bodies[b].pos.xyz;
  let travel = turnTravel(a, b);
  let translation = length(travel);
  let relativeSpin = length(wa - wb);
  let speedA = turnSpeed(A0, ca, wa, roundA, bodies[a].moment.w);
  let speedB = turnSpeed(B0, cb, wb, roundB, bodies[b].moment.w);
  let preferB = bodies[b].size.w == 0.0 || (bodies[a].size.w > 0.0 &&
    length(wb) * bodies[b].moment.w > length(wa) * bodies[a].moment.w);
  // Shift both poses into B's translating frame, near the origin. Rotate
  // each child around the parent, not the child's own centre.
  var t = 0.0;
  var last = 0.0;
  var previous: vec3f;
  for (var i = 0u; i < 40u; i++) {
    let qa = turnQuat(wa, t);
    let qb = turnQuat(wb, t);
    let offset = ca - cb + t * travel;
    let A = turnAt(A0, ca, qa, offset);
    let B = turnAt(B0, cb, qb, vec3f(0.0));
    var h: Sat;
    let epsilon = PLANE_EPSILON * select(0.5, 0.1, roundA || roundB);
    let kind = select(AXIS_FACE_A, AXIS_FACE_B, speedB > speedA);
    // Bound speculative coverage by the relative turn across a diameter,
    // capped at 35% of the smaller reach, as for a blade on a flat post.
    let reach = min(bodies[a].moment.w, bodies[b].moment.w);
    let width = reach * min(0.35, 2.0 * relativeSpin * (1.0 - t));
    (*found).count = 0u;
    if (roundA && roundB) {
      h = turnLines(turnLine(A), turnLine(B), kind, found);
    } else if (roundA || roundB) {
      // Put the spine first. The compound loop can inline this entire
      // search, so keep one face/edge walk for both body orders.
      var spine = turnLine(A);
      var solid = B;
      if (roundB) { spine = turnLine(B); solid = A; }
      h = turnLinePoly(spine, solid, roundB, kind, found);
      // Only a prescribed obstacle holds the far edge in place.
      if (h.sep <= epsilon && kind == select(AXIS_FACE_A, AXIS_FACE_B, roundB)
          && bodies[select(b, a, roundB)].size.w == 0.0) {
        turnSidePatch(spine, solid, select(h.n, -h.n, roundB), roundB, width, found);
      }
    } else {
      h = turnSeparation(A, B, preferB);
    }
    if (h.sep <= epsilon) {
      var strip = 0.0;
      if (!roundA && !roundB) {
        // Clip the opposite corner onto the incident face, then restore
        // the real separation of every anchor.
        var incident = B;
        strip = select(0.0, width, h.kind != AXIS_EDGE);
        incident.c -= h.n * strip;
        *found = turnPatch(A, incident, h);
      } else if ((speedA + speedB == 0.0) || (h.kind == AXIS_FACE_A && roundA && turnTip(turnLine(A), h.n))
          || (h.kind == AXIS_FACE_B && roundB && turnTip(turnLine(B), h.n))) {
        h.kind = ${POINT}u;
      }
      // Keep the offsets relative to the parent. Adding then subtracting
      // a distant world origin would round away the closest point.
      for (var k = 0u; k < (*found).count; k++) {
        (*found).xA[k] = qrotate(qconj(qa), (*found).xA[k] - offset);
        (*found).xB[k] = qrotate(qconj(qb), (*found).xB[k] + h.n * strip);
      }
      *sat = h;
      // Aim the impulse midway through the remaining arc when the
      // other body can move. Use the entry normal against a fixed post.
      if (h.kind == AXIS_FACE_A && bodies[b].size.w > 0.0) {
        (*sat).n = qrotate(turnQuat(wa, (1.0 - t) * 0.5), h.n);
      }
      if (h.kind == AXIS_FACE_B && bodies[a].size.w > 0.0) {
        (*sat).n = qrotate(turnQuat(wb, (1.0 - t) * 0.5), h.n);
      }
      turnBits = ${TURN_TAG}u | (h.kind << 16u) | (u32(round(t * ${TICKS}.0)) << 3u);
      return;
    }
    let da = cross(h.n, wa);
    let db = cross(h.n, wb);
    let spinA = min(speedA, length(da) * bodies[a].moment.w);
    let spinB = min(speedB, length(db) * bodies[b].moment.w);
    let left = 1.0 - t;
    // Any separating plane may turn with either body. That body then
    // contributes no change in support. Only the centre offset and the
    // other body's relative spin remain. This matters close to a hub,
    // where a fixed plane sees the speed of the far tip on every trial.
    let lever = length(offset) + left * translation;
    let carried = translation + min(length(da) * lever + relativeSpin * bodies[b].moment.w,
      length(db) * lever + relativeSpin * bodies[a].moment.w);
    let closing = min(dot(h.n, travel) + spinA + spinB, carried);
    if (closing * left < h.sep) { turnBits = TURN_MISS; return; }
    var step = h.sep / closing;
    if (step < 0.25 * left && translation > 0.0) {
      // For n carried by A, d/dt [n·offset] = n·travel - (n × wa)·offset.
      let approach = dot(h.n, travel);
      step = max(step, turnAdvance(h.sep, approach - dot(da, offset) + relativeSpin * bodies[b].moment.w,
        length(da) * (length(wa) * lever + 2.0 * translation), left));
      step = max(step, turnAdvance(h.sep, approach - dot(db, offset) + relativeSpin * bodies[a].moment.w,
        length(db) * (length(wb) * lever + 2.0 * translation), left));
    }
    // Near tangency the tip-speed bound can stall. Each vertex's
    // projection is bounded above by its tangent plus 1/2 a s².
    // The max of these quadratics is convex. The chord from -gap to
    // that upper bound therefore certifies a (usually much longer) step.
    let curve = 0.5 * (length(wa) * spinA + length(wb) * spinB);
    if (step < 0.25 * left && curve > 0.0) {
      let radii = select(0.0, A.h.x, roundA) + select(0.0, B.h.x, roundB);
      for (var j = 0u; j < 2u; j++) {
        var m = vec3f(0.0);
        if (j == 1u) {
          if (radii == 0.0 || last == t || step >= 0.25 * left) { break; }
          // A glancing spine and edge can slide past each other while
          // their tips close fast on a fixed plane. Try a plane n+s*m
          // following the recent normals. Any tangent m is safe: charge
          // for m times point travel and |n+s*m| <= 1 + |s*m|² / 2.
          let rate = (h.n - previous) / (t - last);
          m = rate - h.n * dot(h.n, rate);
        }
        let bound = curve + length(m) * (translation + speedA + speedB) + 0.5 * dot(m, m) * radii;
        let s = min(left, max(4.0 * step, sqrt(h.sep / bound)));
        let na = h.n + s * (da + m);
        let nb = -h.n - s * (db + m);
        let upper = dot(h.n, offset + s * travel) + s * dot(m, offset)
          + turnProjection(A, offset, na, roundA) + turnProjection(B, vec3f(0.0), nb, roundB) + bound * s * s;
        step = max(step, s * h.sep / (h.sep + max(0.0, upper)));
      }
    }
    previous = h.n;
    last = t;
    t = min(1.0, t + step);
  }
}
`;
}

// The transient key is independent of the ordinary feature map. A staged
// manifold must retain the high child bits for previousChildManifold.
function turnRows(code: string, staged: boolean): string {
  const feature = staged ? 'key' : 'found.feature[i]';
  // Angular rows evaluate the two tangents directly from the material
  // anchors. Carry the radii in their unused start offsets. Preserve c0x
  // for the open-row test and rA/rB for friction and contact readback.
  const radii = staged
    ? 'bitcast<f32>(staging[at + 5u].w), bitcast<f32>(staging[at + 7u].w)'
    : 'select(0.0, A.h.x, ccdRound(a)), select(0.0, B.h.x, ccdRound(b))';
  const site = '    contacts[base + i] = Contact(rA, ' + feature + ' | stick';
  return replace(code, site, `    var contactKey = ${feature};
    if (turnBits != 0u) {
      contactKey = turnBits | i${staged ? ` | (key & ${COMPOUND_CHILD_MASK}u)` : ''};
      c0 = vec3f((gap.x + params.contactMargin) / (1.0 - params.alpha), ${radii});
      lam = vec3f(0.0);
      stick = 0u;
    }
    contacts[base + i] = Contact(rA, contactKey | stick`);
}

export function rotationContactsWGSL(code: string, dynamic: boolean): string {
  const hulls = code.includes('fn polyOf(');
  const treads = code.includes('fn ccdTreadSweep(');
  const shape = hulls ? 'polyOf(a), polyOf(b)' : 'A, B';
  let s = replace(code, '  copyContacts(prev);', `  if (turnFast(a, b)) { return false; }
  copyContacts(prev);`);
  s = replace(s, '  let ccdA = ccdPad(a, b);', `  if (turnFast(a, b)${treads ? ' && !hasTread(polyOf(a)) && !hasTread(polyOf(b))' : ''}) {
    turnSweep(a, b, ${shape}, ccdRound(a), ccdRound(b), &sat, &found);
    if (turnBits == TURN_MISS) { return; }
  }
  var ccd = 0.0;
  if (turnBits == 0u) {
  let ccdA = ccdPad(a, b);`);
  s = replace(s, '  var ccd = max(ccdA, ccdB);', '  ccd = max(ccdA, ccdB);');
  s = replace(s, '  // Reserve the pair record and its consecutive contact points', `  }
  if (found.count == 0u) { return; }
  // Reserve the pair record and its consecutive contact points`);
  s = replace(s, 'found.xA[i] - A.c', 'found.xA[i] - select(A.c, vec3f(0.0), turnBits != 0u)');
  s = replace(s, 'found.xB[i] - B.c', 'found.xB[i] - select(B.c, vec3f(0.0), turnBits != 0u)');
  s = replace(s, '    let sweptPatch = ', '    let sweptPatch = turnBits != 0u || ');
  s = replace(s, '    if (j >= 0) {', '    if (j >= 0 && turnBits == 0u) {');
  return turnRows(s, false) + sweep(hulls, dynamic, s);
}

export function rotationCompoundWGSL(code: string, dynamic: boolean, parallel = false): string {
  if (!code.includes('fn compoundContacts(')) return code;
  const hulls = code.includes('fn polyOfPiece(');
  const treads = code.includes('fn ccdTreadSweep(');
  const shape = hulls ? 'polyOfPiece(A), polyOfPiece(B)' : 'A.b, B.b';
  let s = replace(code, '  let reachB = bodies[b].moment.w;', `  let turning = turnFast(a, b);
  let reachB = bodies[b].moment.w;`);
  // The early test against B sees A's child at its starting position.
  s = replace(s, '    if (dot(dB, dB) > (A.reach + reachB + ccdA + ccdB)',
    '    if (!turning && dot(dB, dB) > (A.reach + reachB + ccdA + ccdB)');
  s = replace(s, '  if (ccdA + ccdB > 0.0 && made > 1u)', '  if ((turning || ccdA + ccdB > 0.0) && made > 1u)');
  s = replace(s, '      var ccd = 0.0;\n      var ccdGrowA = false;', `      var ccd = 0.0;
      var ccdGrowA = false;
      var sat: Sat;
      var found: Found;
      turnBits = 0u;${hulls ? '\n      polyTravel = vec3f(0.0); polySwept = false;' : ''}
      if (turning${treads ? ' && !hasTread(polyOfPiece(A)) && !hasTread(polyOfPiece(B))' : ''}) {
        turnSweep(a, b, ${shape}, ccdRoundPiece(A), ccdRoundPiece(B), &sat, &found);
        if (turnBits == TURN_MISS) { continue; }
      }
      if (turnBits == 0u) {`);
  s = replace(s, '      var sat: Sat;\n      var found = collidePieces(ccdPA, ccdPB, &sat);', `      found = collidePieces(ccdPA, ccdPB, &sat);
      }`);
  s = replace(s, 'depth = max(depth, dot(found.xA[k] - found.xB[k], sat.n));',
    `let origin = select(vec3f(0.0), bodies[a].pos.xyz - bodies[b].pos.xyz, turnBits != 0u);
        depth = max(depth, dot(origin + (found.xA[k] - found.xB[k]), sat.n));`);
  s = replace(s, 'STAGED_COMPOUND | select(0u, found.count << 8u, ', 'STAGED_COMPOUND | select(0u, found.count << 8u, turnBits != 0u || ');
  s = replace(s, 'select(0u, 1u, pad > 0.0 || ccd > 0.0', 'select(0u, 1u, turnBits != 0u || pad > 0.0 || ccd > 0.0');
  // Unused w lanes of the staged B points. A slot holds at least four
  // points even when the patch has just one. Treads use the last lane.
  s = replace(s, 'vec4u(bitcast<vec3u>(found.xB[k]), 0u);\n      }',
    `vec4u(bitcast<vec3u>(found.xB[k]), 0u);
      }
      staging[at + 3u].w = turnBits;
      if (turnBits != 0u) {
        staging[at + 5u].w = bitcast<u32>(select(0.0, A.b.h.x, ccdRoundPiece(A)));
        staging[at + 7u].w = bitcast<u32>(select(0.0, B.b.h.x, ccdRoundPiece(B)));
      }`);
  return (parallel ? parallelTurnsWGSL(code, s) : s) + sweep(hulls, dynamic, s);
}

export function rotationEmitWGSL(code: string): string {
  let s = replace(code, '  if (childPm >= 0', `  let turnBits = select(0u, staging[at + 3u].w, childPair);
  if (childPm >= 0 && turnBits == 0u`);
  s = replace(s, 'stagedAnchor(pa.xyz, pA,', 'stagedAnchor(pa.xyz, select(pA, vec3f(0.0), turnBits != 0u),');
  s = replace(s, 'stagedAnchor(pb.xyz, pB,', 'stagedAnchor(pb.xyz, select(pB, vec3f(0.0), turnBits != 0u),');
  s = replace(s, '    if (j >= 0) {', '    if (j >= 0 && turnBits == 0u) {');
  return turnRows(s, true);
}

// For a spherical surface the point of support stays on the normal
// even when the material anchor rolls away. Keep that material motion
// for friction. A bare sphere's normal force passes through its centre.
const ROLLING_ARM = /* wgsl */ `
fn turnArm(i: u32, q: vec4f, arm: vec3f, n: vec3f, r: f32) -> vec3f {
  if (bodies[i].angVel.w == SHAPE_SPHERE) { return n * r; }
  return qrotate(q, arm);
}

fn turnRoll(B: PairBody, entry: vec4f, frame: vec4f, ray: vec3f, n: vec3f, r: f32) -> f32 {
  if (bodies[B.index].angVel.w == SHAPE_SPHERE) { return dot(n, qrotate(frame, ray)) - r; }
  let local = qrotate(qconj(qmul(entry, bodies[B.index].initialRot)), n);
  let axis = qrotate(qmul(frame, B.rot), local);
  return r * (dot(n, axis) - 1.0);
}
`;

export function rotationSolveWGSL(code: string): string {
  return replace(code, '  var F = k.pen * e.C + k.lam;', `  if (params.fineGrid.w > 0.0 && (k.key & ${TURN_MASK}) == ${TURN_MASK}) {
    let t = turnFraction(k.key);
    let owner = (k.key >> 16u) & 3u;
    let centre = (bodies[A.index].initialPos.xyz - bodies[B.index].initialPos.xyz) + (A.dLin - B.dLin);
    if (owner == ${POINT}u) {
      // Continue a point impact along the incoming tangent. Carrying the
      // contact plane around an orbit would push even on a grazing pass.
      let wa = turnVector(A.index);
      let wb = turnVector(B.index);
      e.rAW = turnArm(A.index, turnQuat(wa, t), e.rAW, -n, k.c0y);
      e.rBW = turnArm(B.index, turnQuat(wb, t), e.rBW, n, k.c0z);
      let da = (1.0 - t) * wa + qsub(A.rot, bodies[A.index].inertialRot);
      let db = (1.0 - t) * wb + qsub(B.rot, bodies[B.index].inertialRot);
      let d = centre + (e.rAW - e.rBW) + (cross(da, e.rAW) - cross(db, e.rBW));
      e.C = vec3f(dot(n, d) + params.contactMargin, dot(t1, d), dot(t2, d));
    } else {
      let rayA = qrotate(A.rot, k.rA);
      let rayB = qrotate(B.rot, k.rB);
      let d = centre + (rayA - rayB);
      // Transport the final gap into the face's impulse frame. Free
      // partners share the entry arms in that frame, so a late rotation
      // cannot change the torque into a kick on the opposite corner.
      let aFace = owner == 0u;
      let pivot = select(B.index, A.index, aFace);
      let carried = owner != 2u && bodies[select(A.index, B.index, aFace)].size.w > 0.0;
      var relative = vec4f(0.0, 0.0, 0.0, 1.0);
      var halfway = relative;
      if (owner != 2u) {
        let w = turnVector(pivot);
        let row = qmul(turnQuat(w, select(t, 0.5 * (1.0 + t), carried)), bodies[pivot].initialRot);
        relative = qmul(row, qconj(select(B.rot, A.rot, aFace)));
        if (carried) { halfway = turnQuat(w, 0.5 * (1.0 - t)); }
      }
      let separation = qrotate(relative, d);
      e.C = vec3f(dot(n, separation) + params.contactMargin, dot(t1, separation), dot(t2, separation));
      if (owner == 2u || carried || k.c0y > 0.0 || k.c0z > 0.0) {
        let qa = qmul(halfway, turnQuat(turnVector(A.index), t));
        let qb = qmul(halfway, turnQuat(turnVector(B.index), t));
        e.rAW = turnArm(A.index, qa, e.rAW, -n, k.c0y);
        e.rBW = turnArm(B.index, qb, e.rBW, n, k.c0z);
        if (!aFace && k.c0y > 0.0) { e.C.x += turnRoll(A, qa, relative, rayA, -n, k.c0y); }
        if (aFace && k.c0z > 0.0) { e.C.x += turnRoll(B, qb, relative, rayB, n, k.c0z); }
      } else {
        // On a free blade against a fixed point the derivative of the
        // changing plane normal puts the arm at the opposing witness.
        e.rAW = qrotate(relative, select(rayA, rayA - d, aFace));
        e.rBW = qrotate(relative, select(rayB + d, rayB, aFace));
      }
    }
  }
  var F = k.pen * e.C + k.lam;`) + ARC + ROLLING_ARM;
}

/** Keep the post-solve corner correction on a fixed support face. A
 * moving blade or edge must not turn into an infinite support plane. */
export function rotationGuardWGSL(code: string): string {
  const site = '    // The plane: the pair\'s normal';
  return replace(code, site, `    let impact = contacts[mf.ids.z].key;
    if ((impact & ${TURN_MASK}) == ${TURN_MASK}) {
      let owner = (impact >> 16u) & 3u;
      if (owner != select(0u, 1u, isA) || any(bodies[j].angVel.xyz != vec3f(0.0))) { continue; }
    }
${site}`);
}
