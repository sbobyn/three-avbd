// The capsule narrowphase (STE-3340, docs/SKELETON_COUPLING_DESIGN.md §3.3), a port of ../ref/capsule.ts
// in f32. Compiled into a contacts module only when the solver has a capsule (makeContactsTemplate's
// `capsules`), so every module a solver without capsules compiles is unchanged. Needs the contacts
// module's Box, Found, addFound, isHull and bodies.
//
// A capsule's record: angVel.w = SHAPE_CAPSULE; size = (2r, 2(h + r), 2r), its bounding box (the
// broadphase tests that box, conservatively, with no change to its text); axis local y; moment.w its
// bounding radius h + r. As a Box (makeBox): h.x = r, h.y = h + r, ax[1] the axis.

import {
  CAPSULE_BOX_EDGE, CAPSULE_BOX_FACE, CAPSULE_BOX_POINT, CAPSULE_CAPSULE, CAPSULE_FACE_TIE, CAPSULE_FEATURE, CAPSULE_PARALLEL, CAPSULE_SEARCH_STEPS,
} from '../ref/capsule.ts';
import { SHAPE_CAPSULE } from './layout.ts';

/** closestSegmentParams, shared with the capsule-triangle narrowphase (wgsl-geometry.ts). */
export const CLOSEST_SEGMENT_PARAMS_WGSL = /* wgsl */ `/** Closest points of p0 + s·d1 and q0 + t·d2 (s, t in [0, 1]); parallel relative to the lengths (../ref/capsule.ts). */
fn closestSegmentParams(p0: vec3f, d1: vec3f, q0: vec3f, d2: vec3f) -> vec2f {
  let r = p0 - q0;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  if (a <= 1e-12 && e <= 1e-12) { return vec2f(0.0); }
  if (a <= 1e-12) { return vec2f(0.0, clamp(f / e, 0.0, 1.0)); }
  let c = dot(d1, r);
  if (e <= 1e-12) { return vec2f(clamp(-c / a, 0.0, 1.0), 0.0); }
  let b = dot(d1, d2);
  let denom = a * e - b * b;
  var s = 0.0;
  if (denom > 1e-6 * a * e) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
  var t = (b * s + f) / e;
  if (t < 0.0) {
    t = 0.0;
    s = clamp(-c / a, 0.0, 1.0);
  } else if (t > 1.0) {
    t = 1.0;
    s = clamp((b - c) / a, 0.0, 1.0);
  }
  return vec2f(s, t);
}

`;

export const CAPSULE_WGSL = /* wgsl */ `
// --- Capsules (STE-3340, ../ref/capsule.ts) -------------------------------------------------------

const SHAPE_CAPSULE = ${SHAPE_CAPSULE}.0;
/** Bit 29 (lever arms at the step-start rotation, as SDF_ROLLING_BIT) and the sphere tag. */
const CAPSULE_FEATURE = ${CAPSULE_FEATURE}u;
const CAPSULE_BOX_FACE = ${CAPSULE_BOX_FACE}u;
const CAPSULE_BOX_EDGE = ${CAPSULE_BOX_EDGE}u;
const CAPSULE_BOX_POINT = ${CAPSULE_BOX_POINT}u;
const CAPSULE_CAPSULE = ${CAPSULE_CAPSULE}u;
const CAPSULE_PARALLEL = ${CAPSULE_PARALLEL};
const CAPSULE_FACE_TIE = ${CAPSULE_FACE_TIE};
const CAPSULE_SEARCH_STEPS = ${CAPSULE_SEARCH_STEPS}u;
const INV_PHI = 0.6180339887498949;

fn isCapsule(i: u32) -> bool {
  return bodies[i].angVel.w == SHAPE_CAPSULE;
}

/** A capsule's segment: centre, unit axis, half length, radius. */
struct Segment {
  c: vec3f,
  u: vec3f,
  h: f32,
  r: f32,
}

fn segmentOf(B: Box) -> Segment {
  return Segment(B.c, B.ax[1], max(B.h.y - B.h.x, 0.0), B.h.x);
}

/** Contacts of a capsule (xA) with another shape (xB); n from the capsule towards the other. */
struct CapsuleHit {
  found: Found,
  n: vec3f,
}

/** Capsule and sphere: the segment's closest point to the centre, then sphere-sphere (one SPHERE_FEATURE contact). */
fn capsuleSphere(S: Segment, centre: vec3f, radius: f32) -> CapsuleHit {
  var hit: CapsuleHit;
  let p = S.c + S.u * clamp(dot(centre - S.c, S.u), -S.h, S.h);
  let d = centre - p;
  let dist = length(d);
  if (dist > S.r + radius) { return hit; }
  var n = orthonormal(S.u)[1];
  if (dist > 0.0) { n = d / dist; }
  hit.n = n;
  addFound(&hit.found, p + n * S.r, centre - n * radius, SPHERE_FEATURE);
  return hit;
}

/** Signed distance from a box-local point to a box of half extents h (negative inside). */
fn boxSignedDistance(p: vec3f, h: vec3f) -> f32 {
  let q = abs(p) - h;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

/** A capsule-box contact at segment point pe (box frame), gap from the box, if within reach; along the normal nL. */
fn capsuleBoxContact(hit: ptr<function, CapsuleHit>, X: Box, qX: vec4f, pe: vec3f, nL: vec3f, r: f32, gap: f32, feature: u32) {
  if (gap - r > 0.0) { return; }
  addFound(&(*hit).found, X.c + qrotate(qX, pe - nL * r), X.c + qrotate(qX, pe - nL * gap), CAPSULE_FEATURE | feature);
}

/**
 * Capsule and box: the segment's point of least signed distance (golden section; convex along the
 * segment) gives the normal. On a face (or past an edge or corner with a face's clip as near:
 * CAPSULE_FACE_TIE), each end of the segment clipped to the face's side planes; along an edge, each end
 * clipped to the edge; else (and when clipping found nothing) that point alone.
 */
/** The part (t0, t1) of the segment a + t d (t in [0, 1]) between face k's side planes; t0 > t1 when none. */
fn faceClip(a: vec3f, d: vec3f, h: vec3f, k: u32) -> vec2f {
  var t0 = 0.0;
  var t1 = 1.0;
  for (var j = 0u; j < 3u; j++) {
    if (j == k) { continue; }
    if (abs(d[j]) < 1e-12) {
      if (abs(a[j]) > h[j]) { t0 = 2.0; }
      continue;
    }
    let ta = (-h[j] - a[j]) / d[j];
    let tb = (h[j] - a[j]) / d[j];
    t0 = max(t0, min(ta, tb));
    t1 = min(t1, max(ta, tb));
  }
  return vec2f(t0, t1);
}

fn capsuleBox(S: Segment, X: Box, qX: vec4f) -> CapsuleHit {
  var hit: CapsuleHit;
  let h = X.h;
  let inv = qconj(qX);
  let a = qrotate(inv, S.c - S.u * S.h - X.c);
  let d = qrotate(inv, S.u * (2.0 * S.h));
  var lo = 0.0;
  var hi = 1.0;
  var x1 = hi - INV_PHI * (hi - lo);
  var x2 = lo + INV_PHI * (hi - lo);
  var f1 = boxSignedDistance(a + d * x1, h);
  var f2 = boxSignedDistance(a + d * x2, h);
  for (var i = 0u; i < CAPSULE_SEARCH_STEPS; i++) {
    if (f1 <= f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - INV_PHI * (hi - lo);
      f1 = boxSignedDistance(a + d * x1, h);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + INV_PHI * (hi - lo);
      f2 = boxSignedDistance(a + d * x2, h);
    }
  }
  var t = 0.5 * (lo + hi);
  var best = boxSignedDistance(a + d * t, h);
  let f0 = boxSignedDistance(a, h);
  if (f0 <= best) {
    t = 0.0;
    best = f0;
  }
  if (boxSignedDistance(a + d, h) < best) { t = 1.0; }
  let p = a + d * t;
  let sd = boxSignedDistance(p, h);
  if (sd > S.r) { return hit; }

  // On a face (one coordinate clamped, or inside), an edge (two) or a corner (three)
  let q = clamp(p, -h, h);
  let outside = p != q;
  let clamped = select(0u, 1u, outside.x) + select(0u, 1u, outside.y) + select(0u, 1u, outside.z);
  var nL = vec3f(0.0);
  var face = -1;
  var edge = -1;
  if (clamped == 0u) {
    // The core enters the box: out through the face whose plane the whole segment is least past
    var least = -3.0e38;
    for (var k = 0u; k < 3u; k++) {
      for (var n = 0u; n < 2u; n++) {
        let sgn = select(-1.0, 1.0, n == 0u);
        let sep = min(sgn * a[k], sgn * (a[k] + d[k])) - h[k];
        if (sep > least) {
          least = sep;
          face = i32(k);
          nL = vec3f(0.0);
          nL[k] = sgn;
        }
      }
    }
  } else {
    let diff = p - q;
    nL = diff / length(diff);
    if (clamped == 1u) {
      face = select(select(2, 1, outside.y), 0, outside.x);
    } else if (clamped == 2u) {
      edge = select(select(2, 1, !outside.y), 0, !outside.x);
    }
    if (clamped >= 2u) {
      // Past an edge or corner: the main clamped axis's face, if its clipped segment reaches the least
      // distance (CAPSULE_FACE_TIE)
      var k = 0u;
      var most = -1.0;
      for (var c = 0u; c < 3u; c++) {
        if (outside[c] && abs(nL[c]) > most) {
          most = abs(nL[c]);
          k = c;
        }
      }
      let clip = faceClip(a, d, h, k);
      let sgn = select(-1.0, 1.0, nL[k] > 0.0);
      if (clip.x <= clip.y && min(sgn * (a[k] + d[k] * clip.x), sgn * (a[k] + d[k] * clip.y)) - h[k] <= length(diff) + CAPSULE_FACE_TIE * (max(max(h.x, h.y), h.z) + S.r)) {
        face = i32(k);
        edge = -1;
        nL = vec3f(0.0);
        nL[k] = sgn;
      }
    }
  }
  hit.n = -qrotate(qX, nL);

  let len = length(d);
  if (face >= 0) {
    let k = u32(face);
    let clip = faceClip(a, d, h, k);
    let t0 = clip.x;
    let t1 = clip.y;
    if (t0 <= t1) {
      let sgn = select(0u, 1u, nL[k] > 0.0);
      for (var e = 0u; e < 2u; e++) {
        let pe = a + d * select(t1, t0, e == 0u);
        capsuleBoxContact(&hit, X, qX, pe, nL, S.r, nL[k] * pe[k] - h[k], CAPSULE_BOX_FACE | (4u * k + 2u * sgn + e));
      }
    }
  } else if (edge >= 0 && len > 1e-9 && abs(d[u32(edge)]) > CAPSULE_PARALLEL * len) {
    let j = u32(edge);
    let ta = (-h[j] - a[j]) / d[j];
    let tb = (h[j] - a[j]) / d[j];
    let t0 = max(0.0, min(ta, tb));
    let t1 = min(1.0, max(ta, tb));
    if (t0 <= t1) {
      for (var e = 0u; e < 2u; e++) {
        let pe = a + d * select(t1, t0, e == 0u);
        capsuleBoxContact(&hit, X, qX, pe, nL, S.r, length(pe - clamp(pe, -h, h)), CAPSULE_BOX_EDGE | (2u * j + e));
      }
    }
  }
  if (face < 0 || hit.found.count == 0u) { capsuleBoxContact(&hit, X, qX, p, nL, S.r, sd, CAPSULE_BOX_POINT); }
  return hit;
}

${CLOSEST_SEGMENT_PARAMS_WGSL}/** Capsule and capsule: the closest points, and each end of a near-parallel overlap where the surfaces overlap. */
fn capsuleCapsule(A: Segment, B: Segment) -> CapsuleHit {
  var hit: CapsuleHit;
  let p0 = A.c - A.u * A.h;
  let d1 = A.u * (2.0 * A.h);
  let q0 = B.c - B.u * B.h;
  let d2 = B.u * (2.0 * B.h);
  let st = closestSegmentParams(p0, d1, q0, d2);
  let pA = p0 + d1 * st.x;
  let pB = q0 + d2 * st.y;
  let dist = length(pB - pA);
  let reach = A.r + B.r;
  if (dist > reach) { return hit; }
  var n: vec3f;
  if (dist > 1e-9) {
    n = (pB - pA) / dist;
  } else {
    // The axes meet: across both, else across A's, towards B's centre
    let c = cross(A.u, B.u);
    let lc = length(c);
    n = orthonormal(A.u)[1];
    if (lc > 1e-6) { n = c / lc; }
    if (dot(n, B.c - A.c) < 0.0) { n = -n; }
  }
  hit.n = n;
  if (A.h > 0.0 && B.h > 0.0 && abs(dot(A.u, B.u)) > CAPSULE_PARALLEL) {
    let tb0 = dot(q0 - A.c, A.u);
    let tb1 = dot(q0 + d2 - A.c, A.u);
    let lo = max(-A.h, min(tb0, tb1));
    let hi = min(A.h, max(tb0, tb1));
    if (lo <= hi) {
      for (var e = 0u; e < 2u; e++) {
        let xa = A.c + A.u * select(hi, lo, e == 0u);
        let xb = q0 + d2 * clamp(dot(xa - q0, d2) / dot(d2, d2), 0.0, 1.0);
        let gap = length(xb - xa);
        if (gap <= reach) {
          let onA = xa + n * A.r;
          addFound(&hit.found, onA, onA + n * (gap - reach), CAPSULE_FEATURE | CAPSULE_CAPSULE | (1u + e));
        }
      }
    }
  }
  let onA = pA + n * A.r;
  addFound(&hit.found, onA, onA + n * (dist - reach), CAPSULE_FEATURE | CAPSULE_CAPSULE);
  return hit;
}

/**
 * Pair (a, b) with a capsule: against a capsule, a sphere or particle, or anything else that collides as
 * a box. A capsule and a native hull make no contact (World refuses that pair; docs/API.md). Sets
 * sat.n from A towards B.
 */
fn capsulePair(a: u32, b: u32, A: Box, B: Box, sphereA: bool, sphereB: bool, sat: ptr<function, Sat>) -> Found {
  let capsuleA = isCapsule(a);
  var hit: CapsuleHit;
  if (capsuleA && isCapsule(b)) {
    hit = capsuleCapsule(segmentOf(A), segmentOf(B));
    (*sat).n = hit.n;
    return hit.found;
  }
  // The capsule first
  var C = A;
  var O = B;
  var o = b;
  var sphere = sphereB;
  if (!capsuleA) {
    C = B;
    O = A;
    o = a;
    sphere = sphereA;
  }
  if (sphere) {
    hit = capsuleSphere(segmentOf(C), O.c, O.h.x);
  } else if (!isHull(o)) {
    hit = capsuleBox(segmentOf(C), O, bodies[o].rot);
  }
  if (capsuleA) {
    (*sat).n = hit.n;
    return hit.found;
  }
  (*sat).n = -hit.n;
  var found = hit.found;
  for (var i = 0u; i < found.count; i++) {
    found.xA[i] = hit.found.xB[i];
    found.xB[i] = hit.found.xA[i];
  }
  return found;
}
`;
