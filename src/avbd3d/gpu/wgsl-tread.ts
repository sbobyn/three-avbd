// Finite round treads on the GPU (STE-4406 / 4471 / 4474). The axle is local y.
// The prism remains the shape used for inertia, flat caps and general convex fallback.

/** Friction floor for a native wheel on terrain and for the shared tread helpers. */
export const ROLLING_PENALTY_WGSL = /* wgsl */ `
// A tangential impulse J changes tread speed by J (1/m + r²/Iaxle). Start the
// friction rows at that effective mass over dt², shared across the line. Otherwise
// under drive the load can seesaw from end to end before the slip ramp catches up.
// The normal penalty and the Coulomb force bound are unchanged.
fn rollingPenalty(c: u32, support: u32, count: u32) -> f32 {
  let m = bodies[c].size.w;
  let axle = bodies[c].moment.y;
  let r = bodies[c].size.x * 0.5;
  var inv = 0.0;
  if (m > 0.0 && axle > 0.0) { inv = 1.0 / m + r * r / axle; }
  let other = bodies[support].size.w;
  if (other > 0.0) { inv += 1.0 / other; }
  return rollingFloor(inv, count);
}

fn rollingFloor(inv: f32, count: u32) -> f32 {
  if ((params.flags & FLAG_MASS_PENALTY) == 0u || inv <= 0.0) { return 0.0; }
  return min(PENALTY_MAX, 1.0 / (params.dt * params.dt * inv * f32(count)));
}
`;

/** Shared by convex edges and triangle crests. */
export const TREAD_EDGE_WGSL = /* wgsl */ `
// At a convex crest, the support line can miss both faces. Keep the closest
// radial point on the edges inside the two cap planes. Only use it if no face
// supports the tire, so an interior diagonal can never act as a speed bump.
struct TreadEdge {
  hit: bool, covered: bool,
  radial: vec2f, lo: vec3f, hi: vec3f, keys: vec2u,
}

fn treadReaches(p: vec2f, r2: f32, sweep: vec2f) -> bool {
  if (dot(p, p) <= r2) { return true; }
  // A speculative edge must actually enter the swept circle.
  let along = dot(p, sweep);
  if (along <= 0.0) { return false; }
  let closest = p - sweep * min(along / dot(sweep, sweep), 1.0);
  return dot(closest, closest) <= r2;
}

fn treadSegment(h: vec3f, a: vec3f, b: vec3f, n: vec3f, key: u32, sweep: vec2f, ridge: ptr<function, TreadEdge>) {
  let r2 = h.x * h.x;
  if (min(a.y, b.y) > h.y || max(a.y, b.y) < -h.y) { return; }
  let e = b - a;
  var interval = vec2f(0.0, 1.0);
  if (e.y != 0.0) {
    let t = (vec2f(-h.y, h.y) - a.y) / e.y;
    interval = clamp(vec2f(min(t.x, t.y), max(t.x, t.y)), vec2f(0.0), vec2f(1.0));
  }
  let l2 = dot(e.xz, e.xz);
  var t = interval.x;
  if (l2 > 0.0) { t = clamp(-dot(a.xz, e.xz) / l2, interval.x, interval.y); }
  var lo = a + e * t;
  var hi = lo;
  let p = lo.xz;
  let d2 = dot(p, p);
  if (d2 <= 1e-12 * r2 || dot(p, n.xz) >= 0.0 || !treadReaches(p, r2, sweep)) { return; }
  // A nearly parallel crest can carry both ends. A tiny steering angle must
  // not move the whole load to one side. Test each end at its actual height.
  if (e.y * e.y >= ${Math.cos(5 * Math.PI / 180) ** 2} * dot(e, e)) {
    let ends = select(interval.yx, interval, e.y >= 0.0);
    let l = a + e * ends.x;
    let u = a + e * ends.y;
    if (treadReaches(l.xz, r2, sweep)) { lo = l; }
    if (treadReaches(u.xz, r2, sweep)) { hi = u; }
  }
  let old = (*ridge).radial;
  let eps = 1e-5 * h.x;
  if ((*ridge).hit && (length(p - old) <= eps || length(lo - (*ridge).hi) <= eps || length(hi - (*ridge).lo) <= eps)) {
    if (lo.y < (*ridge).lo.y) { (*ridge).lo = lo; (*ridge).keys.x = key; }
    if (hi.y > (*ridge).hi.y) { (*ridge).hi = hi; (*ridge).keys.y = key; }
    if (d2 < dot(old, old)) { (*ridge).radial = p; }
  } else if (!(*ridge).hit || d2 < dot(old, old)) {
    (*ridge).hit = true;
    (*ridge).radial = p;
    (*ridge).lo = lo;
    (*ridge).hi = hi;
    (*ridge).keys = vec2u(key);
  }
}
`;

// STE-4474. The same shape records and face loops serve native bodies and compound
// children. Keep the signed box face codes from STE-4406. Hull faces use 2*f + end
// (at most 60 faces). Codes 128 and 129 are the ends of two rollers' overlap.
// A convex boundary uses 256 + 2*edge + end (at most 90 edges).
export const ROLLING_CYLINDER_WGSL = /* wgsl */ `
// Relative translation of A against B and the turn allowance. Zero unless
// CCD is sweeping two hulls, which cannot use the ordinary box inflation.
var<private> treadSweep: vec4f;
const TREAD_FEATURE = SDF_ROLLING_BIT | SPHERE_FEATURE | 0x1000u;
fn isTreadKey(key: u32) -> bool {
  return (key & (SDF_ROLLING_BIT | 0x03fffe00u)) == TREAD_FEATURE;
}
fn hasTread(P: Poly) -> bool {
  return P.hull != NO_HULL && hulls[P.hull + 1u].w != 0u;
}
${ROLLING_PENALTY_WGSL}
// A wheel child can be offset or turned in its parent's principal frame. Use the
// parent's inertia about the actual rolling direction at the centre of the tread.
fn treadInverse(i: u32, P: Poly, toward: vec3f) -> f32 {
  let m = bodies[i].size.w;
  if (m <= 0.0) { return 0.0; }
  if (!hasTread(P)) { return 1.0 / m; }
  let axis = qrotate(P.q, vec3f(0.0, 1.0, 0.0));
  let t = normalize(cross(axis, toward));
  let arm = P.c - bodies[i].pos.xyz + P.h.x * cross(t, axis);
  let torque = qrotate(qconj(bodies[i].rot), cross(arm, t));
  return 1.0 / m + dot(torque, torque / max(bodies[i].moment.xyz, vec3f(1e-30)));
}

fn treadPairPenalty(a: u32, b: u32, A: Poly, B: Poly, n: vec3f, count: u32) -> f32 {
  return rollingFloor(treadInverse(a, A, n) + treadInverse(b, B, -n), count);
}

// If the radial line misses the face, its real boundary can still carry
// the tread. Transform only incident edges and clip them to the cap planes.
fn treadBoundary(C: Poly, X: Poly, face: u32, n: vec3f, first: bool, sat: ptr<function, Sat>, found: ptr<function, Found>) -> bool {
  let inv = qconj(C.q);
  let centre = qrotate(inv, X.c - C.c);
  let turn = qmul(inv, X.q);
  let outward = qrotate(turn, n);
  let sweep = qrotate(inv, select(-treadSweep.xyz, treadSweep.xyz, first));
  var ridge: TreadEdge;
  for (var i = 0u; i < X.ne; i++) {
    let edge = edgeOf(X, i);
    if (edge.z != face && edge.w != face) { continue; }
    let a = centre + qrotate(turn, vertLocal(X, edge.x));
    let b = centre + qrotate(turn, vertLocal(X, edge.y));
    treadSegment(C.h, a, b, outward, TREAD_FEATURE + 256u + 2u * i, sweep.xz, &ridge);
  }
  if (!ridge.hit) { return false; }
  let dir = normalize(vec3f(ridge.radial.x, 0.0, ridge.radial.y));
  let nw = qrotate(C.q, dir);
  (*sat).n = select(-nw, nw, first);
  for (var end = 0u; end < 2u; end++) {
    let w = select(ridge.lo, ridge.hi, end != 0u);
    let support = C.c + qrotate(C.q, w);
    let tread = C.c + qrotate(C.q, vec3f(0.0, w.y, 0.0) + C.h.x * dir);
    addFound(found, select(support, tread, first), select(tread, support, first), ridge.keys[end] + end);
    if (abs(ridge.hi.y - ridge.lo.y) <= 1e-5 * C.h.x) { break; }
  }
  return true;
}

// Work in the support's frame. Its most separating face identifies the plane
// to test. Only its actual polygon can carry the line, even on a bevel.
fn treadFace(C: Poly, X: Poly, first: bool, sat: ptr<function, Sat>, found: ptr<function, Found>) -> bool {
  let inv = qconj(X.q);
  let centre = qrotate(inv, C.c - X.c);
  let sweep = qrotate(inv, select(-treadSweep.xyz, treadSweep.xyz, first));
  let axis = qrotate(inv, qrotate(C.q, vec3f(0.0, 1.0, 0.0)));
  var best = -3.4e38;
  var face = 0u;
  var n = vec3f(0.0);
  var height = 0.0;
  for (var f = 0u; f < X.nf; f++) {
    let nf = faceNormalLocal(X, f);
    var d = 0.0;
    if (X.hull == NO_HULL) { d = X.h[f / 2u]; }
    else { d = bitcast<f32>(hulls[X.fs + 2u * f].w); }
    let side = dot(centre, nf) - d;
    let a = dot(axis, nf);
    let gap = side - (C.h.y * abs(a) + C.h.x * sqrt(max(0.0, 1.0 - a * a)));
    if (gap > max(0.0, -dot(sweep, nf)) + treadSweep.w) { return true; }
    if (gap > best) { best = gap; face = f; n = nf; height = side; }
  }
  let tilt = dot(axis, n);
  if (height < 0.0 || tilt * tilt >= 0.5) { return false; }
  let radial = -C.h.x * normalize(n - tilt * axis);
  // Clip at the predicted crossing, but keep the original lever arms and
  // the entire open gap for the speculative normal row.
  let closing = -dot(sweep, n);
  let line = centre + radial + sweep * clamp(best / max(1e-9, closing), 0.0, 1.0);
  var lo = -C.h.y;
  var hi = C.h.y;
  let count = faceVertCount(X, face);
  var outside = false;
  var prev = vertLocal(X, faceVert(X, face, count - 1u));
  for (var j = 0u; j < count; j++) {
    let v = vertLocal(X, faceVert(X, face, j));
    // Box loops have mixed winding. The inward half-space of each box
    // edge contains the centre of the box.
    var side = cross(n, v - prev);
    if (X.hull == NO_HULL && dot(side, prev) > 0.0) { side = -side; }
    let slope = dot(side, axis);
    let offset = dot(side, line - prev);
    if (slope > 0.0) { lo = max(lo, -offset / slope); }
    else if (slope < 0.0) { hi = min(hi, -offset / slope); }
    else if (offset < 0.0) { outside = true; break; }
    prev = v;
  }
  // Use one edge search below for an empty clip or a tilted line that
  // clears the face. Each call site can inline the entire edge walk.
  if (!outside && lo <= hi) {
    let nw = qrotate(X.q, n);
    (*sat).n = select(nw, -nw, first);
    let key = TREAD_FEATURE + 2u * select(face, face ^ 1u, X.hull == NO_HULL);
    for (var end = 0u; end < 2u; end++) {
      let arm = radial + axis * select(lo, hi, end != 0u);
      let gap = height + dot(arm, n);
      if (gap <= max(0.0, closing) + treadSweep.w) {
        let tread = C.c + qrotate(X.q, arm);
        let plane = tread - gap * nw;
        addFound(found, select(plane, tread, first), select(tread, plane, first), key + end);
      }
      if (lo == hi) { break; }
    }
  }
  if ((*found).count > 0u) { return true; }
  return treadBoundary(C, X, face, n, first, sat, found);
}

// Two round treads. Parallel shafts share a finite segment, skew shafts
// touch at the common perpendicular if it lies inside both cap planes.
fn treadRollers(A: Poly, B: Poly, sat: ptr<function, Sat>, found: ptr<function, Found>) -> bool {
  let u = qrotate(A.q, vec3f(0.0, 1.0, 0.0));
  let v0 = qrotate(B.q, vec3f(0.0, 1.0, 0.0));
  let v = select(v0, -v0, dot(u, v0) < 0.0);
  let delta = B.c - A.c;
  let a = dot(u, delta);
  let b = dot(v, delta);
  let d = dot(u, v);
  let divisor = dot(cross(u, v), cross(u, v));
  var lo = 0.0;
  var hi = 0.0;
  if (divisor < 1e-6) {
    lo = max(-A.h.y, (b - B.h.y) / d);
    hi = min(A.h.y, (b + B.h.y) / d);
    if (lo > hi) { return false; }
  } else {
    lo = (a - d * b) / divisor;
    hi = lo;
    if (abs(lo) > A.h.y || abs(d * lo - b) > B.h.y) { return false; }
  }
  let mid = 0.5 * (lo + hi);
  let apart = delta + v * (d * mid - b) - u * mid;
  if (dot(apart, apart) <= 1e-12 * A.h.x * A.h.x) { return false; }
  let n = normalize(apart);
  (*sat).n = n;
  let radius = A.h.x + B.h.x + treadSweep.w;
  let reach = radius + max(0.0, dot(treadSweep.xyz, n));
  // The initial tangent plane can cross the trajectory of a roller that
  // passes entirely above its neighbour. Require a radial crossing as well.
  if (divisor < 1e-6 && any(treadSweep.xyz != vec3f(0.0))) {
    let inv = qconj(A.q);
    if (!treadReaches(qrotate(inv, apart).xz, radius * radius, qrotate(inv, treadSweep.xyz).xz)) { return true; }
  }
  for (var end = 0u; end < 2u; end++) {
    let s = select(lo, hi, end != 0u);
    let t = d * s - b;
    if (dot(delta + v * t - u * s, n) <= reach) {
      addFound(found, A.c + u * s + A.h.x * n, B.c + v * t - B.h.x * n, TREAD_FEATURE + 128u + end);
    }
    if (lo == hi) { break; }
  }
  return true;
}

fn rollingPair(A: Poly, B: Poly, sat: ptr<function, Sat>, found: ptr<function, Found>) -> bool {
  let first = hasTread(A);
  let second = hasTread(B);
  if (!first && !second) { return false; }
  if (first && second) { return treadRollers(A, B, sat, found); }
  // Put the wheel first once, so both pair orders share the same face loop.
  var wheel = A;
  var support = B;
  if (!first) { wheel = B; support = A; }
  return treadFace(wheel, support, first, sat, found);
}
`;
