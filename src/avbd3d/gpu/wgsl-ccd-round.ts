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

fn turnSupport(X: ${shape}, dir: vec3f, rounded: bool) -> vec3f {
  if (!rounded) { return ${hulls ? 'polySupport' : 'support'}(X, dir); }
  let S = turnLine(X);
  return S.p + select(vec3f(0.0), S.d, dot(S.d, dir) > 0.0) + S.r * normalize(dir);
}

// A normal from the spine toward the other surface. Witnesses are
// always on the original surfaces, even just before first touch.
fn turnWitness(p: vec3f, q: vec3f, n: vec3f, r: f32, s: f32, flip: bool, found: ptr<function, Found>) {
  let a = p + r * n;
  let b = q - s * n;
  if (flip) { addFound(found, b, a, 0u); }
  else { addFound(found, a, b, 0u); }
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
  for (var i = 0u; i < faces; i++) {
    let pl = ${plane}(X, i);
    let gap = dot(pl.xyz, S.p) - pl.w + min(0.0, dot(pl.xyz, S.d));
    if (gap > sep) { sep = gap; face = pl; f = i; }
  }
  let sign = select(-1.0, 1.0, flip);
  if (sep - S.r > PLANE_EPSILON) {
    return Sat(kind, 0u, 0u, sep - S.r, face.xyz * sign, true);
  }

  // If the closest point is in the interior of a face, that face's
  // plane realizes the largest gap. Clip the projected spine to it.
  let w = dot(S.p, face.xyz) - face.w;
  let slope = dot(S.d, face.xyz);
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
    if (gap <= max(0.0, sep) + PLANE_EPSILON * 0.25 || parallel) {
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
  var best = 3.4e38;
  for (var i = 0u; i < edges; i++) {
    let E = turnEdge(X, i);
    let st = closestSegmentParams(S.p, S.d, E.p, E.d);
    let a = S.p + S.d * st.x;
    let b = E.p + E.d * st.y;
    let d2 = dot(b - a, b - a);
    if (d2 < best) { p = a; q = b; best = d2; }
  }
  let dist = sqrt(best);
  var n = -face.xyz;
  if (dist > 0.0) { n = (q - p) / dist; }
  if (dist - S.r <= PLANE_EPSILON) { turnWitness(p, q, n, S.r, 0.0, flip, found); }
  return Sat(kind, 0u, 0u, dist - S.r, -sign * n, true);
}
`;
}
