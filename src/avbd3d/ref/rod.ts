// Cosserat rod elements (STE-3657, docs/RODS_DESIGN.md §3 c, §6 decisions 2-4, §8), not in the demo: opt-in,
// made only by a scene that asks for them, so the oracle's forces and every default result are untouched. The
// GPU variant (../gpu/wgsl-rod.ts, record T_ROD in ../gpu/layout.ts) is validated against this one.
//
// The method is Stable Cosserat Rods (Hsu, Wang, Wu and Yuksel, SIGGRAPH 2025, CC BY 4.0; read from the public
// PDF, its code was not read): positions on particles, a unit quaternion q on each segment, rotational inertia
// dropped (thin rods), so the orientations are quasi-static and each has a closed form given its two particles
// and its neighbours' orientations. Per segment i between particles x_i (bodyA) and x_{i+1} (bodyB), rest length l:
// - stretch-shear (their Eq. 1, 5): E_ss = ½ k_ss |C|², C = (x_{i+1} − x_i)/l − d₃(q), d₃ = q e₃ q̄, k_ss = k̃_ss l.
//   With q fixed it is quadratic in the positions: particle x_i stamps (k_ss/l²) I and −(k_ss/l) C, x_{i+1}
//   (k_ss/l²) I and +(k_ss/l) C (their Eqs. 28, 29). An energy element: no λ, no penalty ramp, no warm start.
// - bend-twist (their Eqs. 3-5): E_bt = ½ k_bt |q̄_i q_{i+1} − φ q⁰|², k_bt = 4 k̃_bt / l, q⁰ the rest Darboux
//   quaternion of the joint (q̄_i q_{i+1} as made), φ = ±1 the nearer pole. It acts only in the orientation update.
// - the orientation update (their Eqs. 15-18, 22 and Algorithm 2, the approximate λ): v = −2 (k_ss/l)(x_{i+1} − x_i)
//   as a pure quaternion, b = k_prev φ q_{i−1} q⁰_{i−1} + k_next φ q_{i+1} q̄⁰_i, λ = |v| + |b|,
//   q ← normalize(v b e₃ + λ b). It runs after each iteration's dual update, over the even segments of every chain
//   and then the odd ones (so no segment reads a neighbour written in the same sweep; the GPU does the same).
//
// Stretch is not this element's job (docs/RODS_DESIGN.md §6 decision 4): a rod is meant to sit beside a hard
// DistanceConstraint on the same two particles, and then C's stretch part is held by that row and k_ss acts as
// shear. A chain's first segment may take a rigid body as its parent: its orientation then joins the body's at a
// bend-twist joint (q⁰ the body's rotation to the first frame as made), which is how a root follows a head.

import { Force, type BodySystem, type Rigid } from './body.ts';
import { conjugate, cross, dot, length, qmul, qnormalize, rotate, sub3, vec3, type Quat } from './math.ts';
import type { Solver } from './solver.ts';

const E3 = vec3(0, 0, 1);
const e = vec3();
const d3 = vec3();
const c = vec3();
const qa = new Float64Array(4);
const qb = new Float64Array(4);
const qc = new Float64Array(4);
const vq = new Float64Array(4);
const bq = new Float64Array(4);
const e3q = Float64Array.of(0, 0, 1, 0);

const dot4 = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];

/** The shortest rotation taking unit vector a to unit vector b (any half turn when they are opposite). */
export function shortestArc(out: Quat, a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  const d = dot(a, b);
  if (d < -1 + 1e-12) {
    // Opposite: a half turn about any axis perpendicular to a
    const axis = Math.abs(a[0]) < 0.9 ? cross(vec3(), a, [1, 0, 0]) : cross(vec3(), a, [0, 1, 0]);
    const l = length(axis);
    out[0] = axis[0] / l;
    out[1] = axis[1] / l;
    out[2] = axis[2] / l;
    out[3] = 0;
    return out;
  }
  cross(c, a, b);
  out[0] = c[0];
  out[1] = c[1];
  out[2] = c[2];
  out[3] = 1 + d;
  return qnormalize(out, out);
}

export interface RodMaterial {
  /** k̃_ss (N): stretch-shear stiffness per unit length (E·A or G·A); the element's k_ss is k̃_ss·l. */
  stretchShear: number;
  /** k̃_bt (N·m²): bend-twist stiffness (E·I); a joint's k_bt is 4·k̃_bt/l. */
  bendTwist: number;
}

export class CosseratRod extends Force {
  /** The segment's orientation: d₃ = q e₃ q̄ is where it points (unit quaternion xyzw). */
  readonly q: Quat;
  /** Rest length l (m). */
  readonly length: number;
  /** k_ss = k̃_ss·l (J). */
  kSS: number;
  /** The previous segment of the chain, or null. */
  prev: CosseratRod | null = null;
  /** The next segment of the chain, or null. */
  next: CosseratRod | null = null;
  /** A rigid body the first segment is joined to (its root frame), or null. */
  parent: Rigid | null = null;
  /** q⁰ of the joint with the previous segment or the parent (identity when there is neither). */
  readonly restPrev: Quat = Float64Array.of(0, 0, 0, 1);
  /** q⁰ of the joint with the next segment (identity when there is none). */
  readonly restNext: Quat = Float64Array.of(0, 0, 0, 1);
  /** k_bt of the joint with the previous segment or the parent, and with the next one (J). */
  kPrev = 0;
  kNext = 0;
  /** Which sweep updates it: 0 even, 1 odd (its index along its chain modulo 2). */
  parity = 0;
  /** false: the element acts on nothing (as a stiffness 0). */
  on = true;

  constructor(solver: Solver, a: Rigid, b: Rigid, q: ArrayLike<number>, kSS: number, length?: number) {
    if (!a.particle || !b.particle) throw new Error('CosseratRod: its two bodies are particles');
    if (a === b) throw new Error('CosseratRod: two different particles');
    if (!(kSS >= 0 && Number.isFinite(kSS))) throw new RangeError(`CosseratRod: k_ss is finite and at least 0 (J), not ${kSS}`);
    const l = length ?? Math.hypot(b.positionLin[0] - a.positionLin[0], b.positionLin[1] - a.positionLin[1], b.positionLin[2] - a.positionLin[2]);
    if (!(l > 0 && Number.isFinite(l))) throw new RangeError('CosseratRod: the rest length is finite and above 0');
    super(solver, a, b);
    this.q = qnormalize(new Float64Array(4), q);
    this.length = l;
    this.kSS = kSS;
    solver.rodOrientation ??= orientRods;
  }

  /**
   * One chain of rod elements along `particles` (at least two), its frames transported along the polyline as
   * placed (no twist; the first frame's d₃ along the first segment, turned from the parent's when there is one),
   * every joint's rest the shape as placed. Returns the elements in order. The caller adds the stretch rows.
   */
  static chain(solver: Solver, particles: readonly Rigid[], material: RodMaterial, parent: Rigid | null = null): CosseratRod[] {
    if (particles.length < 2) throw new Error('CosseratRod.chain: at least two particles');
    const { stretchShear, bendTwist } = material;
    if (!(stretchShear >= 0 && Number.isFinite(stretchShear))) throw new RangeError('CosseratRod.chain: stretchShear is finite and at least 0 (N)');
    if (!(bendTwist >= 0 && Number.isFinite(bendTwist))) throw new RangeError('CosseratRod.chain: bendTwist is finite and at least 0 (N·m²)');
    const frames = transportFrames(particles.map((p) => p.positionLin), parent ? parent.positionAng : null);
    const rods: CosseratRod[] = [];
    for (let i = 0; i + 1 < particles.length; i++) {
      const a = particles[i].positionLin, b = particles[i + 1].positionLin;
      const l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      rods.push(new CosseratRod(solver, particles[i], particles[i + 1], frames[i], stretchShear * l, l));
    }
    rods.forEach((r, i) => {
      r.parity = i % 2;
      const kbt = (4 * bendTwist) / r.length;
      if (i + 1 < rods.length) {
        r.next = rods[i + 1];
        rods[i + 1].prev = r;
        r.kNext = kbt;
        rods[i + 1].kPrev = kbt;
        qmul(r.restNext, conjugate(qa, r.q), rods[i + 1].q);
        rods[i + 1].restPrev.set(r.restNext);
      }
    });
    if (parent) {
      const r = rods[0];
      r.parent = parent;
      r.kPrev = (4 * bendTwist) / r.length;
      qmul(r.restPrev, conjugate(qa, parent.positionAng), r.q);
    }
    return rods;
  }

  /** E_ss at the current positions and orientation (J). */
  stretchShearEnergy(): number {
    this.strain(c);
    return 0.5 * this.kSS * dot(c, c);
  }

  /** E_bt of the joint with the next segment, at the current orientations (J); 0 without one. */
  bendTwistEnergy(): number {
    if (!this.next) return 0;
    const d = qmul(qc, conjugate(qa, this.q), this.next.q);
    const s = dot4(d, this.restNext) >= 0 ? 1 : -1;
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += (d[k] - s * this.restNext[k]) ** 2;
    return 0.5 * this.kNext * sum;
  }

  /** E_bt of the joint with the parent (J); 0 without one. */
  parentEnergy(): number {
    if (!this.parent) return 0;
    const d = qmul(qc, conjugate(qa, this.parent.positionAng), this.q);
    const s = dot4(d, this.restPrev) >= 0 ? 1 : -1;
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += (d[k] - s * this.restPrev[k]) ** 2;
    return 0.5 * this.kPrev * sum;
  }

  /** C = (x_b − x_a)/l − d₃(q) into out. */
  strain(out: Float64Array): Float64Array {
    sub3(e, this.bodyB.positionLin, this.bodyA!.positionLin);
    rotate(d3, this.q, E3);
    out[0] = e[0] / this.length - d3[0];
    out[1] = e[1] / this.length - d3[1];
    out[2] = e[2] / this.length - d3[2];
    return out;
  }

  initialize(): boolean {
    return true;
  }

  updatePrimal(body: Rigid, _alpha: number, sys: BodySystem): void {
    if (!this.on || this.kSS <= 0) return;
    this.strain(c);
    // ∂E/∂x_a = −(k/l) C, ∂E/∂x_b = +(k/l) C; each block (k/l²) I
    const w = (body === this.bodyA ? -this.kSS : this.kSS) / this.length;
    const h = this.kSS / (this.length * this.length);
    sys.lhsLin[0] += h;
    sys.lhsLin[4] += h;
    sys.lhsLin[8] += h;
    sys.rhsLin[0] += w * c[0];
    sys.rhsLin[1] += w * c[1];
    sys.rhsLin[2] += w * c[2];
  }

  updateDual(): void {}

  /** The closed-form orientation update (their Eqs. 15-18, 22): q ← normalize(v b e₃ + λ b), λ = |v| + |b|. */
  orient(): void {
    if (!this.on) return;
    bq[0] = bq[1] = bq[2] = bq[3] = 0;
    const before = this.prev ? this.prev.q : this.parent ? this.parent.positionAng : null;
    if (before && this.kPrev > 0) {
      // Target φ q_{i−1} q⁰_{i−1}
      const s = dot4(qmul(qc, conjugate(qa, before), this.q), this.restPrev) >= 0 ? 1 : -1;
      qmul(qb, before, this.restPrev);
      for (let k = 0; k < 4; k++) bq[k] += this.kPrev * s * qb[k];
    }
    if (this.next && this.kNext > 0) {
      // Target φ q_{i+1} q̄⁰_i
      const s = dot4(qmul(qc, conjugate(qa, this.q), this.next.q), this.restNext) >= 0 ? 1 : -1;
      qmul(qb, this.next.q, conjugate(qa, this.restNext));
      for (let k = 0; k < 4; k++) bq[k] += this.kNext * s * qb[k];
    }
    const nb = Math.hypot(bq[0], bq[1], bq[2], bq[3]);
    if (!(nb > 0)) return; // no bend-twist neighbour: nothing fixes the frame's twist; keep it
    sub3(e, this.bodyB.positionLin, this.bodyA!.positionLin);
    const kv = (-2 * this.kSS) / this.length;
    vq[0] = kv * e[0];
    vq[1] = kv * e[1];
    vq[2] = kv * e[2];
    vq[3] = 0;
    const lambda = Math.hypot(vq[0], vq[1], vq[2]) + nb;
    qmul(qa, vq, bq);
    qmul(qa, qa, e3q);
    for (let k = 0; k < 4; k++) qa[k] += lambda * bq[k];
    const n = Math.hypot(qa[0], qa[1], qa[2], qa[3]);
    if (!(n > 1e-30 * lambda)) return;
    for (let k = 0; k < 4; k++) this.q[k] = qa[k] / n;
  }
}

/** The solver's per-iteration hook (Solver.rodOrientation): every enabled rod, even segments then odd ones. */
export function orientRods(solver: Solver): void {
  const rods = solver.forces.filter((f): f is CosseratRod => f instanceof CosseratRod);
  for (const parity of [0, 1]) for (const r of rods) if (r.parity === parity) r.orient();
}

/**
 * Frames along a polyline (at least two points), transported without twist: frame i's d₃ along segment i. The
 * first is the shortest turn from `root`'s d₃ (or from e₃ without one) to the first segment, times `root`.
 */
export function transportFrames(points: readonly ArrayLike<number>[], root: ArrayLike<number> | null): Float64Array[] {
  const frames: Float64Array[] = [];
  const t = vec3();
  const prevT = vec3();
  for (let i = 0; i + 1 < points.length; i++) {
    sub3(t, points[i + 1], points[i]);
    const l = length(t);
    if (!(l > 0)) throw new Error(`transportFrames: segment ${i} has length 0`);
    t[0] /= l;
    t[1] /= l;
    t[2] /= l;
    const q = new Float64Array(4);
    if (i === 0) {
      const base = root ? Float64Array.from(root) : Float64Array.of(0, 0, 0, 1);
      qnormalize(base, base);
      rotate(prevT, base, E3);
      qmul(q, shortestArc(qb, prevT, t), base);
    } else qmul(q, shortestArc(qb, prevT, t), frames[i - 1]);
    qnormalize(q, q);
    frames.push(q);
    prevT.set(t);
  }
  return frames;
}

/** One segment's record as CosseratRod.chain makes it: what a GPU record (T_ROD) holds apart from its ends and links. */
export interface RodSegmentRest {
  q: Float64Array;
  restPrev: Float64Array;
  restNext: Float64Array;
  length: number;
  kSS: number;
  kPrev: number;
  kNext: number;
  parity: number;
}

/**
 * The records CosseratRod.chain makes for a chain along `points` (each segment's frame, rests, length and
 * stiffnesses), without a solver: for a GPU World (World.addRods). `parent` is the parent body's rotation (null:
 * none); the first segment then has a bend-twist joint to it.
 */
export function chainRest(points: readonly ArrayLike<number>[], material: RodMaterial, parent: ArrayLike<number> | null): RodSegmentRest[] {
  const frames = transportFrames(points, parent);
  const out: RodSegmentRest[] = frames.map((q, i) => {
    const l = Math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1], points[i + 1][2] - points[i][2]);
    return { q, restPrev: Float64Array.of(0, 0, 0, 1), restNext: Float64Array.of(0, 0, 0, 1), length: l, kSS: material.stretchShear * l, kPrev: 0, kNext: 0, parity: i % 2 };
  });
  out.forEach((r, i) => {
    if (i + 1 < out.length) {
      const kbt = (4 * material.bendTwist) / r.length;
      r.kNext = kbt;
      out[i + 1].kPrev = kbt;
      qmul(r.restNext, conjugate(qa, r.q), out[i + 1].q);
      out[i + 1].restPrev.set(r.restNext);
    }
  });
  if (parent) {
    const p = Float64Array.from(parent);
    qnormalize(p, p);
    out[0].kPrev = (4 * material.bendTwist) / out[0].length;
    qmul(out[0].restPrev, conjugate(qa, p), out[0].q);
  }
  return out;
}
