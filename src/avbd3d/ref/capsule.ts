// Capsules (STE-3340, docs/SKELETON_COUPLING_DESIGN.md §3.3): not in avbd-demo3d. Opt-in only: a scene
// that never constructs a Capsule runs exactly the ported code (tests/fixtures/oracle3d unchanged).
//
// A capsule is the set of points within `radius` of a segment along its local y axis, from -halfLength
// to +halfLength. Its Rigid record keeps the GPU's convention: size = (2r, 2(h + r), 2r), its bounding
// box; radius (the broadphase's bounding sphere) h + r; mass and principal moments of a solid cylinder
// with two hemispherical caps.
//
// The narrowphase here is the reference the GPU's capsule variant (gpu/wgsl-capsule.ts) is ported from,
// in f64: one normal per pair, as every manifold has (its rows are in one basis), and at most three
// contacts. Contact points are placed so that the two points of a contact differ along the normal only.
// - Capsule and sphere (or particle): the segment's closest point to the centre, then sphere-sphere.
// - Capsule and box: the segment's point of least signed distance to the box (golden-section search;
//   the signed distance of a convex set is convex along a segment) gives the normal. On a box face the
//   segment is clipped to the face's side planes and each end within reach is a contact (separation is
//   linear along the face normal, so the ends bound it); along a box edge it is clipped to the edge;
//   otherwise (a corner, or an edge crossed at an angle) that one point is the contact.
// - Capsule and capsule: the segments' closest points; when nearly parallel, also each end of their
//   overlap where the surfaces truly overlap there.
//
// Feature keys set bit 29 (SDF_ROLLING_BIT in gpu/layout.ts), so the GPU evaluates their lever arms at
// the step-start rotation as it does for spheres and rolling SDF bodies: a capsule rolls on its side.
// The reference Manifold does the same for any pair with a capsule (manifold.ts), and neither keeps a
// sticking contact's anchors for them (their contact point moves over the surface as they roll).

import { Rigid } from './body.ts';
import type { RawContact } from './collide.ts';
import { cross, dot, length, orthonormal, rotate, rotateInv, vec3, type M3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

/** Bit 29 (lever arms at the step-start rotation) and the sphere tag: 0x23000000. Low bits name the contact. */
export const CAPSULE_FEATURE = 0x20000000 | (3 << 24);
/** Capsule-box: an end of the segment clipped to face k (sign s), CAPSULE_FEATURE | 16 | (4k + 2s + end). */
export const CAPSULE_BOX_FACE = 16;
/** Capsule-box: an end of the segment clipped to the box edge along axis j, CAPSULE_FEATURE | 32 | (2j + end). */
export const CAPSULE_BOX_EDGE = 32;
/** Capsule-box: the one point of least distance (a corner, or an edge crossed at an angle). */
export const CAPSULE_BOX_POINT = 48;
/** Capsule-capsule: the closest points (| 0), or an end of a near-parallel overlap (| 1, | 2). */
export const CAPSULE_CAPSULE = 64;
/** |cos| of the angle between a segment and a box edge, or two segments, above which they count as parallel. */
export const CAPSULE_PARALLEL = 0.99;
/** Golden-section iterations of the capsule-box search (the bracket shrinks to 0.618^32 ≈ 2e-7 of the segment). */
export const CAPSULE_SEARCH_STEPS = 32;
/**
 * Capsule–box: an edge or corner point of least distance is taken as the face of its main clamped axis
 * when that face's clipped segment comes this close (relative to the box's largest half extent plus the
 * radius) to the least distance. A segment parallel to a face and past its edge has a plateau of least
 * distance ending at the edge, and the search may stop on either side of it; without this the contacts'
 * features would flip between steps and lose their warm start.
 */
export const CAPSULE_FACE_TIE = 1e-5;
/** Feature key of a sphere contact (gpu/layout.ts SPHERE_FEATURE): capsule-sphere and capsule-particle use it. */
const SPHERE_FEATURE = 3 << 24;
const INV_PHI = 0.6180339887498949;

/** Mass and principal moments (about the local x, y, z axes; y is the axis) of a solid capsule. */
export function capsuleMassProperties(radius: number, halfLength: number, density: number): { mass: number; moments: [number, number, number] } {
  const r = radius;
  const L = 2 * halfLength;
  const cylinder = density * Math.PI * r * r * L;
  const caps = density * (4 / 3) * Math.PI * r * r * r;
  const axial = cylinder * r * r / 2 + caps * (2 / 5) * r * r;
  // Each hemisphere: its own moment (83/320) m r² about its centre of mass, 3r/8 from its flat face
  const across = cylinder * (L * L / 12 + r * r / 4) + caps * ((2 / 5) * r * r + L * L / 4 + (3 / 8) * L * r);
  return { mass: cylinder + caps, moments: [across, axial, across] };
}

/** A capsule body: opt-in, never made by the demo's scenes. */
export class Capsule extends Rigid {
  readonly capsuleRadius: number;
  readonly halfLength: number;

  constructor(
    solver: Solver,
    radius: number,
    halfLength: number,
    density: number,
    friction: number,
    position: ArrayLike<number>,
    rotation: ArrayLike<number> = [0, 0, 0, 1],
    velocity: ArrayLike<number> = [0, 0, 0],
  ) {
    if (!(radius > 0) || !(halfLength >= 0) || !Number.isFinite(radius) || !Number.isFinite(halfLength)) throw new Error(`capsule: radius ${radius} must be positive and halfLength ${halfLength} nonnegative, both finite`);
    super(solver, [2 * radius, 2 * (halfLength + radius), 2 * radius], 0, friction, position, velocity);
    this.capsuleRadius = radius;
    this.halfLength = halfLength;
    this.positionAng.set([rotation[0], rotation[1], rotation[2], rotation[3]]);
    const { mass, moments } = capsuleMassProperties(radius, halfLength, Math.max(density, 0));
    this.mass = density > 0 ? mass : 0;
    this.moment.set(density > 0 ? moments : [0, 0, 0]);
    this.radius = halfLength + radius;
  }
}

export const isCapsule = (body: Rigid): body is Capsule => body instanceof Capsule;

/** A capsule's segment in world space: centre, unit axis, half length and radius. */
export interface Segment {
  c: V3;
  u: V3;
  h: number;
  r: number;
}

/** A box in world space: centre, rotation (x, y, z, w) and half extents. */
export interface BoxShape {
  c: ArrayLike<number>;
  q: ArrayLike<number>;
  half: ArrayLike<number>;
}

/** Contacts between a capsule (first) and another shape (second), in world space. */
export interface CapsuleHit {
  /** Unit normal from the first shape towards the second. */
  normal: V3;
  contacts: { feature: number; onFirst: V3; onSecond: V3 }[];
}

export function segmentOf(body: Capsule): Segment {
  return { c: vec3(body.positionLin[0], body.positionLin[1], body.positionLin[2]), u: rotate(vec3(), body.positionAng, [0, 1, 0]), h: body.halfLength, r: body.capsuleRadius };
}

const at = (s: Segment, t: number): V3 => vec3(s.c[0] + s.u[0] * t, s.c[1] + s.u[1] * t, s.c[2] + s.u[2] * t);
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => vec3(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const madd = (a: ArrayLike<number>, b: ArrayLike<number>, s: number): V3 => vec3(a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s);
const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

/** A unit vector perpendicular to u. */
function perpendicular(u: ArrayLike<number>): V3 {
  const basis = orthonormal(new Float64Array(9), u);
  return vec3(basis[3], basis[4], basis[5]);
}

/** Adds a contact unless one lies within 1 mm (the box narrowphase's merge rule). */
function addContact(hit: CapsuleHit, feature: number, onFirst: V3, onSecond: V3): void {
  for (const c of hit.contacts) {
    const d = [0, 1, 2].map((k) => (onFirst[k] + onSecond[k]) / 2 - (c.onFirst[k] + c.onSecond[k]) / 2);
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-6) return;
  }
  hit.contacts.push({ feature, onFirst, onSecond });
}

/** Capsule and sphere (centre, radius): one SPHERE_FEATURE contact, or null when apart. */
export function capsuleSphere(s: Segment, centre: ArrayLike<number>, radius: number): CapsuleHit | null {
  const p = at(s, clamp(dot(sub(centre, s.c), s.u), -s.h, s.h));
  const d = sub(centre, p);
  const dist = length(d);
  if (dist > s.r + radius) return null;
  const n = dist > 0 ? vec3(d[0] / dist, d[1] / dist, d[2] / dist) : perpendicular(s.u);
  return { normal: n, contacts: [{ feature: SPHERE_FEATURE, onFirst: madd(p, n, s.r), onSecond: madd(centre, n, -radius) }] };
}

/** Signed distance from a box-local point to a box of half extents `h` (negative inside). */
export function boxSignedDistance(p: ArrayLike<number>, h: ArrayLike<number>): number {
  const q = [Math.abs(p[0]) - h[0], Math.abs(p[1]) - h[1], Math.abs(p[2]) - h[2]];
  const outside = Math.hypot(Math.max(q[0], 0), Math.max(q[1], 0), Math.max(q[2], 0));
  return outside + Math.min(Math.max(q[0], q[1], q[2]), 0);
}

/** The t in [0, 1] of least f(t) for a convex f: golden section, then the ends win ties. */
export function minimizeConvex(f: (t: number) => number, steps = CAPSULE_SEARCH_STEPS): number {
  let lo = 0;
  let hi = 1;
  let x1 = hi - INV_PHI * (hi - lo);
  let x2 = lo + INV_PHI * (hi - lo);
  let f1 = f(x1);
  let f2 = f(x2);
  for (let i = 0; i < steps; i++) {
    if (f1 <= f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - INV_PHI * (hi - lo);
      f1 = f(x1);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + INV_PHI * (hi - lo);
      f2 = f(x2);
    }
  }
  let t = 0.5 * (lo + hi);
  let best = f(t);
  const f0 = f(0);
  if (f0 <= best) { t = 0; best = f0; }
  if (f(1) < best) t = 1;
  return t;
}

/** Capsule and box: up to three contacts sharing one normal, or null when apart. */
/** The part [t0, t1] of the segment a + t d (t in [0, 1]) between face k's side planes; t0 > t1 when none. */
function faceClip(a: V3, d: V3, h: ArrayLike<number>, k: number): [number, number] {
  let t0 = 0;
  let t1 = 1;
  for (let j = 0; j < 3; j++) {
    if (j === k) continue;
    if (Math.abs(d[j]) < 1e-12) {
      if (Math.abs(a[j]) > h[j]) t0 = 2;
      continue;
    }
    const ta = (-h[j] - a[j]) / d[j];
    const tb = (h[j] - a[j]) / d[j];
    t0 = Math.max(t0, Math.min(ta, tb));
    t1 = Math.min(t1, Math.max(ta, tb));
  }
  return [t0, t1];
}

export function capsuleBox(s: Segment, box: BoxShape): CapsuleHit | null {
  const h = box.half;
  // The segment in the box's frame, from a to a + d
  const a = rotateInv(vec3(), box.q, madd(sub(s.c, box.c), s.u, -s.h));
  const d = rotateInv(vec3(), box.q, vec3(s.u[0] * 2 * s.h, s.u[1] * 2 * s.h, s.u[2] * 2 * s.h));
  const point = (t: number): V3 => madd(a, d, t);
  const tStar = minimizeConvex((t) => boxSignedDistance(point(t), h));
  const p = point(tStar);
  if (boxSignedDistance(p, h) > s.r) return null;

  // Where the least-distance point is: on a face (one coordinate clamped, or inside), an edge (two) or a corner (three)
  const q = vec3(clamp(p[0], -h[0], h[0]), clamp(p[1], -h[1], h[1]), clamp(p[2], -h[2], h[2]));
  const clamped = [0, 1, 2].filter((k) => p[k] !== q[k]);
  let nL: V3;
  let face = -1;
  let edge = -1;
  if (clamped.length === 0) {
    // The core enters the box: out through the face whose plane the whole segment is least past (the
    // box's face axes as separating axes). Not the deepest point's nearest face: that point is where
    // two faces' depths cross, a tie f32 and f64 break differently.
    let least = -Infinity;
    nL = vec3();
    for (let k = 0; k < 3; k++) {
      for (const sign of [1, -1]) {
        const sep = Math.min(sign * a[k], sign * (a[k] + d[k])) - h[k];
        if (sep > least) {
          least = sep;
          face = k;
          nL.fill(0);
          nL[k] = sign;
        }
      }
    }
  } else {
    const diff = sub(p, q);
    const dist = length(diff);
    nL = vec3(diff[0] / dist, diff[1] / dist, diff[2] / dist);
    if (clamped.length === 1) face = clamped[0];
    else if (clamped.length === 2) edge = 3 - clamped[0] - clamped[1];
    if (clamped.length >= 2) {
      // Past an edge or corner: the main clamped axis's face, if its clipped segment reaches the least
      // distance (CAPSULE_FACE_TIE)
      let k = clamped[0];
      for (const c of clamped) if (Math.abs(nL[c]) > Math.abs(nL[k])) k = c;
      const [t0, t1] = faceClip(a, d, h, k);
      const sign = nL[k] > 0 ? 1 : -1;
      if (t0 <= t1 && Math.min(sign * point(t0)[k], sign * point(t1)[k]) - h[k] <= dist + CAPSULE_FACE_TIE * (Math.max(h[0], h[1], h[2]) + s.r)) {
        face = k;
        edge = -1;
        nL = vec3();
        nL[k] = sign;
      }
    }
  }

  const toWorld = (local: ArrayLike<number>): V3 => madd(box.c, rotate(vec3(), box.q, local), 1);
  const nW = rotate(vec3(), box.q, nL);
  // Box to capsule in the box's frame; the hit's normal is from the capsule to the box
  const hit: CapsuleHit = { normal: vec3(-nW[0], -nW[1], -nW[2]), contacts: [] };
  /** A contact at segment point pe, `gap` from the box (negative inside), if within reach, placed along the normal. */
  const contactAt = (pe: V3, feature: number, gap: number) => {
    if (gap - s.r > 0) return;
    const onCapsule = madd(pe, nL, -s.r);
    const onBox = madd(pe, nL, -gap);
    addContact(hit, CAPSULE_FEATURE | feature, toWorld(onCapsule), toWorld(onBox));
  };

  const len = length(d);
  if (face >= 0) {
    // Clip the segment to the face's side planes; its separation along the face normal is linear there
    const [t0, t1] = faceClip(a, d, h, face);
    if (t0 <= t1) {
      const sign = nL[face] > 0 ? 1 : 0;
      for (let e = 0; e < 2; e++) {
        const pe = point(e === 0 ? t0 : t1);
        contactAt(pe, CAPSULE_BOX_FACE | (4 * face + 2 * sign + e), nL[face] * pe[face] - h[face]);
      }
    }
  } else if (edge >= 0 && len > 1e-9 && Math.abs(d[edge]) > CAPSULE_PARALLEL * len) {
    // Along an edge: clip to its length, each end at its own distance
    const ta = (-h[edge] - a[edge]) / d[edge];
    const tb = (h[edge] - a[edge]) / d[edge];
    const t0 = Math.max(0, Math.min(ta, tb));
    const t1 = Math.min(1, Math.max(ta, tb));
    if (t0 <= t1) {
      for (let e = 0; e < 2; e++) {
        const pe = point(e === 0 ? t0 : t1);
        const qe = vec3(clamp(pe[0], -h[0], h[0]), clamp(pe[1], -h[1], h[1]), clamp(pe[2], -h[2], h[2]));
        contactAt(pe, CAPSULE_BOX_EDGE | (2 * edge + e), length(sub(pe, qe)));
      }
    }
  }
  // A corner, an edge crossed at an angle, or a clip that found nothing: the least-distance point itself
  if (face < 0 || hit.contacts.length === 0) contactAt(p, CAPSULE_BOX_POINT, boxSignedDistance(p, h));
  return hit.contacts.length ? hit : null;
}

/**
 * Closest points of segments p0 + s·d1 and q0 + t·d2 (s, t in [0, 1]): Ericson's, as the box edge contact's,
 * but with a point segment only when exactly one and parallel relative to the lengths (sin² of the angle
 * at most 1e-6), so short segments are not taken as parallel.
 */
export function closestSegmentParams(p0: ArrayLike<number>, d1: ArrayLike<number>, q0: ArrayLike<number>, d2: ArrayLike<number>): [number, number] {
  const EPS = 1e-12;
  const r = sub(p0, q0);
  const a = dot(d1, d1);
  const e = dot(d2, d2);
  const f = dot(d2, r);
  let s = 0;
  let t = 0;
  if (a <= EPS && e <= EPS) return [0, 0];
  if (a <= EPS) return [0, clamp(f / e, 0, 1)];
  const c = dot(d1, r);
  if (e <= EPS) return [clamp(-c / a, 0, 1), 0];
  const b = dot(d1, d2);
  const denom = a * e - b * b;
  if (denom > 1e-6 * a * e) s = clamp((b * f - c * e) / denom, 0, 1);
  t = (b * s + f) / e;
  if (t < 0) {
    t = 0;
    s = clamp(-c / a, 0, 1);
  } else if (t > 1) {
    t = 1;
    s = clamp((b - c) / a, 0, 1);
  }
  return [s, t];
}

/** Capsule and capsule: the closest points, and the ends of a near-parallel overlap; null when apart. */
export function capsuleCapsule(A: Segment, B: Segment): CapsuleHit | null {
  const p0 = madd(A.c, A.u, -A.h);
  const d1 = vec3(A.u[0] * 2 * A.h, A.u[1] * 2 * A.h, A.u[2] * 2 * A.h);
  const q0 = madd(B.c, B.u, -B.h);
  const d2 = vec3(B.u[0] * 2 * B.h, B.u[1] * 2 * B.h, B.u[2] * 2 * B.h);
  const [s, t] = closestSegmentParams(p0, d1, q0, d2);
  const pA = madd(p0, d1, s);
  const pB = madd(q0, d2, t);
  const diff = sub(pB, pA);
  const dist = length(diff);
  const reach = A.r + B.r;
  if (dist > reach) return null;
  let n: V3;
  if (dist > 1e-9) n = vec3(diff[0] / dist, diff[1] / dist, diff[2] / dist);
  else {
    // The axes meet: across both of them, else across A's, towards B's centre
    const c = cross(vec3(), A.u, B.u);
    const lc = length(c);
    n = lc > 1e-6 ? vec3(c[0] / lc, c[1] / lc, c[2] / lc) : perpendicular(A.u);
    if (dot(n, sub(B.c, A.c)) < 0) n = vec3(-n[0], -n[1], -n[2]);
  }
  const hit: CapsuleHit = { normal: n, contacts: [] };
  /** Contact between axis points xa, xb at gap `dist` between the axes, placed along the normal. */
  const contactAt = (xa: V3, gap: number, feature: number) => {
    const onA = madd(xa, n, A.r);
    addContact(hit, CAPSULE_FEATURE | feature, onA, madd(onA, n, gap - reach));
  };
  if (A.h > 0 && B.h > 0 && Math.abs(dot(A.u, B.u)) > CAPSULE_PARALLEL) {
    // B's ends along A's axis; each end of the overlap where the surfaces overlap there
    const tb0 = dot(sub(q0, A.c), A.u);
    const tb1 = dot(sub(madd(q0, d2, 1), A.c), A.u);
    const lo = Math.max(-A.h, Math.min(tb0, tb1));
    const hi = Math.min(A.h, Math.max(tb0, tb1));
    if (lo <= hi) {
      for (let e = 0; e < 2; e++) {
        const xa = at(A, e === 0 ? lo : hi);
        const xb = madd(q0, d2, clamp(dot(sub(xa, q0), d2) / dot(d2, d2), 0, 1));
        const gap = length(sub(xb, xa));
        if (gap <= reach) contactAt(xa, gap, CAPSULE_CAPSULE | (1 + e));
      }
    }
  }
  contactAt(pA, dist, CAPSULE_CAPSULE);
  return hit;
}

/** The world pose of a box-collided body (a box, or anything the reference collides as its box). */
const boxOf = (body: Rigid): BoxShape => ({ c: body.positionLin, q: body.positionAng, half: [body.size[0] / 2, body.size[1] / 2, body.size[2] / 2] });

/**
 * The reference narrowphase for a pair with a capsule (collide.ts calls it only then): the other body
 * is a capsule or collides as its box (the reference has no spheres). Writes the basis (normal from B
 * to A) and returns the contacts in each body's frame, as collide does.
 */
export function collideCapsule(bodyA: Rigid, bodyB: Rigid, basisOut: M3): RawContact[] {
  let hit: CapsuleHit | null;
  let swapped = false;
  if (isCapsule(bodyA) && isCapsule(bodyB)) hit = capsuleCapsule(segmentOf(bodyA), segmentOf(bodyB));
  else if (isCapsule(bodyA)) hit = capsuleBox(segmentOf(bodyA), boxOf(bodyB));
  else {
    hit = capsuleBox(segmentOf(bodyB as Capsule), boxOf(bodyA));
    swapped = true;
  }
  if (!hit) return [];
  // hit.normal is from the capsule (first) to the other; the basis normal points from B to A
  const n = swapped ? hit.normal : vec3(-hit.normal[0], -hit.normal[1], -hit.normal[2]);
  orthonormal(basisOut, n);
  const local = (body: Rigid, x: V3) => rotateInv(vec3(), body.positionAng, sub(x, body.positionLin));
  return hit.contacts.map((c) => ({
    feature: c.feature,
    rA: local(bodyA, swapped ? c.onSecond : c.onFirst),
    rB: local(bodyB, swapped ? c.onFirst : c.onSecond),
  }));
}
