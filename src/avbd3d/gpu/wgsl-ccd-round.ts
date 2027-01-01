// STE-4496. A sphere is a segment of zero length. The centre line and
// radius stay separate so spinning a sphere never changes its support.
// Both shader variants use the same finite face and edge tests.
import { CLOSEST_SEGMENT_PARAMS_WGSL } from './wgsl-capsule.ts';

const boxTopology = /* wgsl */ `
fn turnPlane(X: Box, f: u32) -> vec4f {
  let k = f / 2u;
  let n = select(X.ax[k], -X.ax[k], (f & 1u) != 0u);
  return vec4f(n, dot(n, X.c) + X.h[k]);
}

fn turnEdge(X: Box, e: u32) -> TurnLine {
  let i = e / 4u;
  let j = (i + 1u) % 3u;
  let k = (i + 2u) % 3u;
  let c = X.c + X.ax[j] * select(-X.h[j], X.h[j], (e & 1u) != 0u)
    + X.ax[k] * select(-X.h[k], X.h[k], (e & 2u) != 0u);
  return TurnLine(c - X.ax[i] * X.h[i], X.ax[i] * (2.0 * X.h[i]), 0.0);
}
`;

const hullTopology = /* wgsl */ `
fn turnEdge(X: Poly, e: u32) -> TurnLine {
  let ends = edgeOf(X, e);
  let p = vert(X, ends.x);
  return TurnLine(p, vert(X, ends.y) - p, 0.0);
}
`;

export function roundSweepWGSL(hulls: boolean, hasSegments: boolean): string {
  const shape = hulls ? 'Poly' : 'Box';
  const plane = hulls ? 'facePlane' : 'turnPlane';
  return (hasSegments ? '' : CLOSEST_SEGMENT_PARAMS_WGSL) + /* wgsl */ `
struct TurnLine {
  p: vec3f,
  d: vec3f,
  r: f32,
}

${hulls ? hullTopology : boxTopology}

fn turnLine(X: ${shape}) -> TurnLine {
  let axis = ${hulls ? 'qrotate(X.q, vec3f(0.0, 1.0, 0.0))' : 'X.ax[1]'};
  let arm = axis * max(0.0, X.h.y - X.h.x);
  return TurnLine(X.c - arm, 2.0 * arm, X.h.x);
}

fn turnTip(S: TurnLine, n: vec3f) -> bool {
  return dot(S.d, S.d) == 0.0 || abs(dot(S.d, n)) > 1e-4 * length(S.d);
}

// Only the spine endpoints can move a round support plane. This is
// zero for an axial spin or a sphere rotating about its own centre.
fn turnSpeed(X: ${shape}, pivot: vec3f, w: vec3f, rounded: bool, reach: f32) -> f32 {
  if (!rounded) { return length(w) * reach; }
  let S = turnLine(X);
  let r = X.c - pivot;
  return max(length(cross(w, r - 0.5 * S.d)), length(cross(w, r + 0.5 * S.d)));
}

fn turnProjection(X: ${shape}, pivot: vec3f, dir: vec3f, rounded: bool) -> f32 {
  if (!rounded) { return dot(dir, ${hulls ? 'polySupport' : 'support'}(X, dir) - pivot); }
  let S = turnLine(X);
  return dot(dir, S.p - pivot) + max(0.0, dot(dir, S.d)) + S.r;
}

// A normal from the spine toward the other surface. Witnesses are
// always on the original surfaces, even just before first touch.
fn turnWitness(p: vec3f, q: vec3f, n: vec3f, r: f32, s: f32, flip: bool, found: ptr<function, Found>) {
  let a = p + r * n;
  let b = q - s * n;
  if (flip) { addFound(found, b, a, 0u); }
  else { addFound(found, a, b, 0u); }
}

// As a capsule turns past a post, the far edge can take over from the
// near one. Intersect the incident face with the plane of the spine and
// contact normal. Clip that line to the face, spine and remaining turn.
fn turnSidePatch(S: TurnLine, X: ${shape}, n: vec3f, flip: bool, width: f32, found: ptr<function, Found>) {
  if ((*found).count != 1u || width == 0.0 || turnTip(S, n)) { return; }
  let q = select((*found).xB[0], (*found).xA[0], flip);
  let p = select((*found).xA[0], (*found).xB[0], flip) - S.r * n;
  let faces = ${hulls ? 'X.nf' : '6u'};
  var incident: vec3f;
  var alignment = 0.0;
  for (var i = 0u; i < faces; i++) {
    let pl = ${plane}(X, i);
    let w = -dot(n, pl.xyz);
    if (w > alignment && abs(dot(pl.xyz, q) - pl.w) < PLANE_EPSILON) {
      alignment = w;
      incident = pl.xyz;
    }
  }
  if (alignment < 1e-5) { return; }
  let forward = dot(incident, S.d) >= 0.0;
  let u = select(-1.0, 1.0, forward) * normalize(S.d);
  let slope = dot(incident, u) / alignment;
  let v = u + n * slope;
  var extent = dot(S.p + select(vec3f(0.0), S.d, forward) - p, u);
  if (extent * slope > width) { extent = width / slope; }
  for (var i = 0u; i < faces; i++) {
    let pl = ${plane}(X, i);
    let rate = dot(pl.xyz, v);
    if (rate > 1e-6) { extent = min(extent, (pl.w - dot(pl.xyz, q)) / rate); }
  }
  if (extent > 0.0) { turnWitness(p + extent * u, q + extent * v, n, S.r, 0.0, flip, found); }
}

fn turnLines(A: TurnLine, B: TurnLine, kind: u32, found: ptr<function, Found>) -> Sat {
  let st = closestSegmentParams(A.p, A.d, B.p, B.d);
  let p = A.p + A.d * st.x;
  let q = B.p + B.d * st.y;
  let d = length(q - p);
  var n = vec3f(0.0, 1.0, 0.0);
  if (d > 0.0) { n = (q - p) / d; }
  let gap = d - A.r - B.r;
  if (gap <= PLANE_EPSILON) {
    turnWitness(p, q, n, A.r, B.r, false, found);
    // Parallel capsules can transfer a load along a finite interval.
    let ss = closestSegmentParams(A.p + A.d, -A.d, B.p + B.d, -B.d);
    let u = A.p + A.d * (1.0 - ss.x);
    let v = B.p + B.d * (1.0 - ss.y);
    if (length(v - u) <= d + PLANE_EPSILON) { turnWitness(u, v, n, A.r, B.r, false, found); }
  }
  return Sat(kind, 0u, 0u, gap, n, true);
}

fn turnLinePoly(S: TurnLine, X: ${shape}, flip: bool, kind: u32, found: ptr<function, Found>) -> Sat {
  let faces = ${hulls ? 'X.nf' : '6u'};
  let edges = ${hulls ? 'X.ne' : '12u'};
  var f = 0u;
  var sep = -3.4e38;
  var face: vec4f;
  var enter = 0.0;
  var exit = 1.0;
  for (var i = 0u; i < faces; i++) {
    let pl = ${plane}(X, i);
    let start = dot(pl.xyz, S.p) - pl.w;
    let rate = dot(pl.xyz, S.d);
    let gap = start + min(0.0, rate);
    if (gap > sep) { sep = gap; face = pl; f = i; }
    if (gap > 0.0) { enter = 2.0; }
    else if (start > 0.0) { enter = max(enter, -start / rate); }
    else if (start + rate > 0.0) { exit = min(exit, -start / rate); }
  }
  let sign = select(-1.0, 1.0, flip);
  // In the far field a face gap is cheap. Near contact it can tend
  // to zero while the finite edge is still distant. Use the actual
  // closest points there so advancement does not stall.
  if (sep > 2.0 * S.r) {
    return Sat(kind, 0u, 0u, sep - S.r, face.xyz * sign, true);
  }

  // If the closest point is in the interior of a face, that face's
  // plane realizes the largest gap. Clip the projected spine to it.
  let w = dot(S.p, face.xyz) - face.w;
  let slope = dot(S.d, face.xyz);
  // A segment can straddle every face plane without entering the
  // polytope. Only a common interval qualifies as initial overlap.
  if (enter <= exit) {
    let t = 0.5 * (enter + exit);
    let p = S.p + t * S.d;
    let gap = w + slope * t;
    turnWitness(p, p - gap * face.xyz, -face.xyz, S.r, 0.0, flip, found);
    return Sat(kind, 0u, 0u, gap - S.r, face.xyz * sign, true);
  }
  let p0 = S.p - face.xyz * w;
  let delta = S.d - face.xyz * slope;
  var lo = 0.0;
  var hi = 1.0;
  for (var i = 0u; i < faces; i++) {
    if (i == f) { continue; }
    let pl = ${plane}(X, i);
    let start = dot(pl.xyz, p0) - pl.w;
    let rate = dot(pl.xyz, delta);
    if (start > 0.0 && start + rate > 0.0) { lo = 2.0; break; }
    if (start > 0.0) { lo = max(lo, -start / rate); }
    else if (start + rate > 0.0) { hi = min(hi, -start / rate); }
  }
  if (lo <= hi) {
    let first = select(lo, hi, slope < 0.0);
    let gap = w + slope * first;
    // If the segment runs along the face, rounding at the far end
    // must not reduce a line contact to one edge point.
    let parallel = abs(slope) <= 1e-4 * length(S.d);
    if (gap >= 0.0 && (gap <= sep + 0.01 * PLANE_EPSILON || (parallel && gap - S.r <= PLANE_EPSILON))) {
      if (gap - S.r <= PLANE_EPSILON) {
        turnWitness(S.p + first * S.d, p0 + first * delta, -face.xyz, S.r, 0.0, flip, found);
        let last = select(hi, lo, slope < 0.0);
        if (parallel || w + slope * last <= gap + PLANE_EPSILON) {
          turnWitness(S.p + last * S.d, p0 + last * delta, -face.xyz, S.r, 0.0, flip, found);
        }
      }
      return Sat(kind, 0u, 0u, gap - S.r, face.xyz * sign, true);
    }
  }

  // Outside the finite face, the closest point lies on an edge or
  // vertex. The segment test also handles a degenerate spine (sphere).
  var p: vec3f;
  var q: vec3f;
  var axes: vec3f;
  var best = 3.4e38;
  for (var i = 0u; i < edges; i++) {
    let E = turnEdge(X, i);
    let st = closestSegmentParams(S.p, S.d, E.p, E.d);
    let a = S.p + S.d * st.x;
    let b = E.p + E.d * st.y;
    let d2 = dot(b - a, b - a);
    if (d2 < best) {
      p = a;
      q = b;
      best = d2;
      axes = vec3f(0.0);
      if (all(st > vec2f(0.0)) && all(st < vec2f(1.0))) { axes = cross(S.d, E.d); }
    }
  }
  let dist = sqrt(best);
  var n = -face.xyz;
  if (dist > 0.0) {
    n = (q - p) / dist;
    // An interior edge pair has an exact common perpendicular. Using
    // the difference of two rounded points injects a small axial torque
    // which the very low twist inertia of a thin rotor can amplify.
    if (dot(axes, axes) > 0.0) {
      n = normalize(axes) * select(-1.0, 1.0, dot(axes, n) > 0.0);
      q = p + n * dist;
    }
  }
  if (dist - S.r <= PLANE_EPSILON) { turnWitness(p, q, n, S.r, 0.0, flip, found); }
  return Sat(kind, 0u, 0u, dist - S.r, -sign * n, true);
}
`;
}
