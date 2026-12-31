// Capsule against convex hull (STE-4440, 2026-12-30), for modules that have both narrowphases (./wgsl-capsule.ts and
// ./wgsl-hull.ts): the contacts module of a solver with native hulls and capsules, and the compound module once a capsule
// (body or part) can meet a hull. A module without the pair is the text it was.
//
// The rules are capsuleBox's, so a box made as a hull rests a capsule as a box does. In the hull's frame, the segment from
// a to a + d against the faces and edges:
//   apart     The closest points of a segment and a convex hull are an end over a face, or on an edge (corners are an
//             edge's end). Their direction is the normal.
//   crossing  The way out that moves the segment least: past a face, or across an edge at an angle when that is clearly
//             shorter.
//   points    On a face, or past an edge with the face's clipped part as near (CAPSULE_FACE_TIE): the segment clipped to
//             the face, each end. Along an edge that holds the closest point, or whose shared length with the segment is
//             as near: each end of that length, and the closest point. Else (a corner, an edge crossed at an angle) the
//             closest point alone.
//
// Feature keys: CAPSULE_FEATURE and nine bits, face × 2 + end, CAPSULE_HULL_EDGE + edge × 2 + end, or CAPSULE_HULL_POINT.
// A hull has at most 60 faces and 90 edges (./compound-keys.ts), and the compound module's keys keep all nine bits (COMPOUND_CAPSULE_HULL_KEYS_WGSL).

import { CAPSULE_HULL_EDGE, CAPSULE_HULL_POINT } from './compound-keys.ts';
import { CAPSULE_WGSL } from './wgsl-capsule.ts';

const CAPSULE_HULL_WGSL = /* wgsl */ `
// --- Capsule against hull (./wgsl-capsule-hull.ts) -------------------------------------------------

const CAPSULE_HULL_EDGE = ${CAPSULE_HULL_EDGE}u;
const CAPSULE_HULL_POINT = ${CAPSULE_HULL_POINT}u;

/** Face f's plane in the hull's frame. */
fn hullPlane(X: Poly, f: u32) -> vec4f {
  return bitcast<vec4f>(hulls[X.fs + 2u * f]);
}

/** The t of the segment a + t d (t in [0, 1]) where s0 + t (s1 - s0) <= 0, cut from the range so far; x > y when none. */
fn rangeBehind(range: vec2f, s0: f32, s1: f32) -> vec2f {
  if (s0 > 0.0 && s1 > 0.0) { return vec2f(2.0, 0.0); }
  if (s0 > 0.0) { return vec2f(max(range.x, s0 / (s0 - s1)), range.y); }
  if (s1 > 0.0) { return vec2f(range.x, min(range.y, s0 / (s0 - s1))); }
  return range;
}

/** The part of the segment between face f's side planes (faceClip's range; x > y when none). */
fn hullFaceRange(X: Poly, a: vec3f, d: vec3f, f: u32) -> vec2f {
  let n = hullPlane(X, f).xyz;
  let k = faceVertCount(X, f);
  var centre = vec3f(0.0);
  for (var j = 0u; j < k; j++) { centre += vertLocal(X, faceVert(X, f, j)); }
  centre /= f32(k);
  var range = vec2f(0.0, 1.0);
  var v0 = vertLocal(X, faceVert(X, f, k - 1u));
  for (var j = 0u; j < k; j++) {
    let v1 = vertLocal(X, faceVert(X, f, j));
    var s = cross(v1 - v0, n);
    if (dot(s, centre - v0) > 0.0) { s = -s; }
    range = rangeBehind(range, dot(s, a - v0), dot(s, a + d - v0));
    v0 = v1;
  }
  return range;
}

/** The part of the segment beside the edge v0 + t along when nearly parallel to it (CAPSULE_PARALLEL); x > y when none. */
fn hullEdgeRange(a: vec3f, d: vec3f, v0: vec3f, along: vec3f) -> vec2f {
  let c = dot(d, along);
  if (abs(c) <= CAPSULE_PARALLEL * length(d) * length(along)) { return vec2f(2.0, 0.0); }
  let t0 = dot(v0 - a, along) / c;
  let t1 = dot(v0 + along - a, along) / c;
  return vec2f(max(0.0, min(t0, t1)), min(1.0, max(t0, t1)));
}

/** How far p is from the edge v0 + t along. */
fn hullEdgeDistance(p: vec3f, v0: vec3f, along: vec3f) -> f32 {
  return length(p - v0 - along * clamp(dot(p - v0, along) / dot(along, along), 0.0, 1.0));
}

struct HullOver { gap: f32, face: u32 }

/** The face p lies over the inside of (then the one it is farthest in front of), and how far in front; a huge gap when none. */
fn hullOver(X: Poly, p: vec3f, slack: f32) -> HullOver {
  var o = HullOver(-3.4e38, 0u);
  for (var f = 0u; f < X.nf; f++) {
    let n = hullPlane(X, f);
    let s = dot(n.xyz, p) - n.w;
    if (s > o.gap) { o = HullOver(s, f); }
  }
  let q = p - hullPlane(X, o.face).xyz * o.gap;
  var over = o.gap > 0.0;
  for (var f = 0u; f < X.nf && over; f++) {
    let m = hullPlane(X, f);
    over = dot(m.xyz, q) - m.w <= slack;
  }
  if (!over) { o.gap = 3.4e38; }
  return o;
}

/** How far p, outside the hull, is from it: over a face, or from the nearest edge. */
fn hullDistance(X: Poly, p: vec3f, slack: f32) -> f32 {
  var gap = hullOver(X, p, slack).gap;
  for (var e = 0u; e < X.ne; e++) {
    let E = edgeOf(X, e);
    let v0 = vertLocal(X, E.x);
    gap = min(gap, hullEdgeDistance(p, v0, vertLocal(X, E.y) - v0));
  }
  return gap;
}

/** A contact at segment point pe (the hull's frame), \`gap\` from the hull along nL, if within reach. */
fn capsuleHullContact(hit: ptr<function, CapsuleHit>, X: Poly, pe: vec3f, nL: vec3f, r: f32, gap: f32, feature: u32) {
  if (gap <= r) { addFound(&(*hit).found, X.c + qrotate(X.q, pe - nL * r), X.c + qrotate(X.q, pe - nL * gap), CAPSULE_FEATURE | feature); }
}

/** Capsule and native hull (the file's comment); n from the capsule towards the hull. */
fn capsuleHull(S: Segment, X: Poly) -> CapsuleHit {
  var hit: CapsuleHit;
  let inv = qconj(X.q);
  let a = qrotate(inv, S.c - S.u * S.h - X.c);
  let d = qrotate(inv, S.u * (2.0 * S.h));
  let size = max(max(X.h.x, X.h.y), X.h.z);

  // The segment's part inside the hull, and the face it is least past
  var inside = vec2f(0.0, 1.0);
  var least = -3.4e38;
  var face = 0u;
  for (var f = 0u; f < X.nf; f++) {
    let n = hullPlane(X, f);
    let s0 = dot(n.xyz, a) - n.w;
    let s1 = dot(n.xyz, a + d) - n.w;
    inside = rangeBehind(inside, s0, s1);
    if (min(s0, s1) > least) { least = min(s0, s1); face = f; }
  }

  var gap = 3.4e38;
  if (least <= S.r) {
    var nL = hullPlane(X, face).xyz;
    var p = a;
    var onFace = true;
    var edge = -1;
    if (inside.x <= inside.y) {
      gap = least;
      if (dot(nL, d) < 0.0) { p = a + d; }
      // Out across an edge instead, where that is clearly shorter (faces rest steadier)
      var shortest = 0.95 * least;
      for (var e = 0u; e < X.ne; e++) {
        let E = edgeOf(X, e);
        let v0 = vertLocal(X, E.x);
        let along = vertLocal(X, E.y) - v0;
        var n = cross(d, along);
        let l = length(n);
        if (l <= 1e-4 * length(d) * length(along)) { continue; }
        n /= l;
        // Outwards, and between the edge's two faces: elsewhere another corner of the hull is farther out
        let n1 = hullPlane(X, E.z).xyz;
        let n2 = hullPlane(X, E.w).xyz;
        if (dot(n, n1 + n2) < 0.0) { n = -n; }
        let turn = dot(cross(n1, n2), along);
        if (dot(cross(n1, n), along) * turn < 0.0 || dot(cross(n, n2), along) * turn < 0.0) { continue; }
        let sep = dot(n, a - v0);
        if (sep > shortest) {
          shortest = sep;
          gap = sep;
          nL = n;
          onFace = false;
          p = a + d * closestSegmentParams(a, d, v0, along).x;
        }
      }
    } else {
      // An end over a face
      for (var e = 0u; e < 2u; e++) {
        let o = hullOver(X, a + d * f32(e), 1e-5 * size);
        if (o.gap < gap) { gap = o.gap; p = a + d * f32(e); face = o.face; nL = hullPlane(X, face).xyz; }
      }
      var q = vec3f(0.0);
      var beside = 3.4e38;
      var besideEdge = -1;
      for (var e = 0u; e < X.ne; e++) {
        let E = edgeOf(X, e);
        let v0 = vertLocal(X, E.x);
        let along = vertLocal(X, E.y) - v0;
        let st = closestSegmentParams(a, d, v0, along);
        let ps = a + d * st.x;
        let qs = v0 + along * st.y;
        let dist = length(ps - qs);
        if (dist < gap) {
          gap = dist;
          p = ps;
          q = qs;
          onFace = false;
          edge = select(-1, i32(e), st.y > 0.0 && st.y < 1.0);
        }
        let range = hullEdgeRange(a, d, v0, along);
        if (range.x <= range.y) {
          let near = min(hullEdgeDistance(a + d * range.x, v0, along), hullEdgeDistance(a + d * range.y, v0, along));
          if (near < beside) { beside = near; besideEdge = i32(e); }
        }
      }
      if (!onFace && gap > 0.0 && gap <= S.r) {
        nL = (p - q) / gap;
        // The face most along the normal, if its part of the segment is as near (CAPSULE_FACE_TIE)
        var main = 0u;
        var most = -2.0;
        for (var f = 0u; f < X.nf; f++) {
          let c = dot(hullPlane(X, f).xyz, nL);
          if (c > most) { most = c; main = f; }
        }
        let range = hullFaceRange(X, a, d, main);
        let m = hullPlane(X, main);
        if (range.x <= range.y && min(dot(m.xyz, a + d * range.x), dot(m.xyz, a + d * range.y)) - m.w <= gap + CAPSULE_FACE_TIE * (size + S.r)) {
          face = main;
          nL = m.xyz;
          onFace = true;
        }
      }
      // At a corner, an edge the segment lies along instead
      if (edge < 0 && beside <= gap + CAPSULE_FACE_TIE * (size + S.r)) { edge = besideEdge; }
    }

    if (gap <= S.r) {
      hit.n = -qrotate(X.q, nL);
      if (onFace) {
        let range = hullFaceRange(X, a, d, face);
        for (var e = 0u; e < 2u && range.x <= range.y; e++) {
          let pe = a + d * select(range.y, range.x, e == 0u);
          capsuleHullContact(&hit, X, pe, nL, S.r, dot(nL, pe) - hullPlane(X, face).w, 2u * face + e);
        }
      } else if (edge >= 0) {
        let E = edgeOf(X, u32(edge));
        let v0 = vertLocal(X, E.x);
        let along = vertLocal(X, E.y) - v0;
        let range = hullEdgeRange(a, d, v0, along);
        for (var e = 0u; e < 2u && range.x <= range.y; e++) {
          let pe = a + d * select(range.y, range.x, e == 0u);
          capsuleHullContact(&hit, X, pe, nL, S.r, hullDistance(X, pe, 1e-5 * size), CAPSULE_HULL_EDGE + 2u * u32(edge) + e);
        }
      }
      if (!onFace || hit.found.count == 0u) { capsuleHullContact(&hit, X, p, nL, S.r, gap, CAPSULE_HULL_POINT); }
    }
  }
  return hit;
}
`;

const BOX_ONLY = `  } else if (!isHull(o)) {
    hit = capsuleBox(segmentOf(C), O, bodies[o].rot);
  }
`;
const REFUSED = ` * a box. A capsule and a native hull make no contact (World refuses that pair; docs/API.md). Sets
 * sat.n from A towards B.
`;

/** CAPSULE_WGSL whose capsulePair collides native hulls too, with capsuleHull after it (contacts modules with hulls). */
export const CAPSULE_AND_HULL_WGSL: string = (() => {
  let text = CAPSULE_WGSL;
  for (const [from, to] of [
    [BOX_ONLY, `  } else if (isHull(o)) {
    hit = capsuleHull(segmentOf(C), polyOf(o));
  } else {
    hit = capsuleBox(segmentOf(C), O, bodies[o].rot);
  }
`],
    [REFUSED, ' * a box; a native hull by capsuleHull. Sets sat.n from A towards B.\n'],
  ]) {
    if (text.split(from).length !== 2) throw new Error('capsule text: capsulePair\'s lines not found once; update ./wgsl-capsule-hull.ts');
    text = text.replace(from, to);
  }
  return text + CAPSULE_HULL_WGSL;
})();

/** capsuleHull for the compound module, whose hull records are in the geometry buffer. */
export const COMPOUND_CAPSULE_HULL_WGSL: string = CAPSULE_HULL_WGSL.replaceAll('hulls[', 'geometry[');
