// Swing-twist limited ball joint (STE-3697), not in avbd-demo3d: an opt-in force that no ported
// scene constructs, so the demo's scenes and the oracle fixtures are untouched. The GPU solver's
// T_SWING_TWIST rows (../gpu/wgsl-solve.ts) follow this operation for operation; docs/API.md
// describes the record.
//
// Rows, in the method's terms (AVBD, Giles et al. 2025):
// - three linear rows, the ball socket of `Joint` (hard: λ, Eq. 18 stabilization, Eq. 16 ramp),
//   operation for operation as a ball joint's (`Joint` with stiffnessAng 0), so a limited ball
//   joint whose limits do not act moves exactly as an unlimited one;
// - a swing row, C = L·(θ − θlim(φ)), one-sided (its multiplier ≥ 0, as a contact's normal),
//   stabilized only on its violation: θ the swing, the angle between the twist axis as A holds it
//   and as B holds it, and θlim the cone's half-angle in the swing's direction φ (an ellipse in the
//   swing's rotation vector with half-axes `swingY` about the joint's y and `swingZ` about its z);
// - a twist row on the twist angle τ about the axis (the hinge's limit row: one-sided on the
//   nearer bound, tracked across the ±π seam).
// L is the joint's torque arm (|size_a + size_b|², as `Joint`).
//
// The joint frame `frame` is a rotation in A's frame whose x is the twist axis (and y, z the
// swing axes). The relative rotation in that frame, q = frame⁻¹·rotA⁻¹·rotB·rest⁻¹·frame, is a
// swing after a twist, q = swing·twist: the twist τ = 2·atan2(q.x, q.w) (as the hinge's), and B's
// axis b = q·x̂ makes the swing θ = atan2(|b.yz|, b.x).
//
// Gradients, w.r.t. a small world turn ω of B (A's is the negative: the rows depend on the relative
// rotation only), worked out in the joint frame and turned to the world by rotA·frame:
// - twist: q' = ½(ω, 0)·q gives ∂τ/∂ω = (1, (q.w q.z + q.x q.y)/m, (q.x q.z − q.w q.y)/m), m = q.x² + q.w²;
// - swing: with s = (0, −b.z, b.y)/r the swing axis, t = x̂ × s and r = |b.yz| = sin θ,
//   ∂θ/∂ω = s and ∂φ/∂ω = cot θ·t + x̂, so ∂C/∂ω = L·(s − θlim'(φ)·(cot θ·t + x̂)): the cone's
//   normal (s alone for a circular cone).

import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import {
  abs3,
  addm,
  addScaled3,
  clamp,
  conjugate,
  diagonal,
  diagonalize,
  lengthSq,
  mat3,
  max,
  min,
  mul,
  mulv,
  neg3,
  qmul,
  quat,
  rotate,
  scale3,
  scalem,
  set3,
  skew,
  sub3,
  transform,
  transpose,
  vec3,
  type M3,
  type Quat,
  type V3,
} from './math.ts';
import { wrapAngle } from './hinge.ts';
import type { Solver } from './solver.ts';

const IDENTITY = quat();

// Scratch shared by the (single-threaded) primal/dual updates
const K = mat3();
const jLin = mat3();
const jAng = mat3();
const jLinT = mat3();
const jAngT = mat3();
const jAngTk = mat3();
const tmp = mat3();
const H = mat3();
const gs = mat3();
const C = vec3();
const F = vec3();
const r = vec3();
const pA = vec3();
const pB = vec3();
const ja = vec3();
const qd = quat();
const qc = quat();
const qw = quat();
const e0 = { swing: 0, swingC: 0, twist: 0, swingGrad: vec3(), twistGrad: vec3(), curvature: 0, phiGrad: vec3() };
const e1 = { swing: 0, swingC: 0, twist: 0, swingGrad: vec3(), twistGrad: vec3(), curvature: 0, phiGrad: vec3() };
type Eval = typeof e0;

/** geometricStiffnessBallSocket(k, v), as in forces.ts: -v[k]·I with v added to column k. */
function geometricStiffnessBallSocket(out: M3, k: number, v: V3): M3 {
  diagonal(out, -v[k], -v[k], -v[k]);
  out[k] += v[0];
  out[3 + k] += v[1];
  out[6 + k] += v[2];
  return out;
}

const componentMin = (out: V3, a: V3, b: number): V3 => set3(out, min(a[0], b), min(a[1], b), min(a[2], b));

/**
 * The joint frame (a unit quaternion, x, y, z, w) whose x is `axis` and whose y is `swingAxis` made
 * perpendicular to it; without `swingAxis` (or one along `axis`), the y of `orthonormal(axis)`
 * (math.ts). Both in A's frame, any length but 0.
 */
export function swingTwistFrame(axis: ArrayLike<number>, swingAxis?: ArrayLike<number>): Quat {
  const l = Math.hypot(axis[0], axis[1], axis[2]);
  if (!(l > 0) || !Number.isFinite(l)) throw new Error('swingTwistFrame: the twist axis must be a nonzero finite vector');
  const x = [axis[0] / l, axis[1] / l, axis[2] / l];
  let y: number[] | null = null;
  if (swingAxis) {
    const d = swingAxis[0] * x[0] + swingAxis[1] * x[1] + swingAxis[2] * x[2];
    const p = [swingAxis[0] - d * x[0], swingAxis[1] - d * x[1], swingAxis[2] - d * x[2]];
    const pl = Math.hypot(p[0], p[1], p[2]);
    if (pl > 1e-9 * Math.max(1, Math.hypot(swingAxis[0], swingAxis[1], swingAxis[2]))) y = [p[0] / pl, p[1] / pl, p[2] / pl];
  }
  if (!y) {
    // orthonormal(): t1 from the larger of |x.x| and |x.z|
    const t = Math.abs(x[0]) > Math.abs(x[2]) ? [-x[1], x[0], 0] : [0, -x[2], x[1]];
    const tl = Math.hypot(t[0], t[1], t[2]);
    y = [t[0] / tl, t[1] / tl, t[2] / tl];
  }
  const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  // Rotation matrix with columns x, y, z to a quaternion
  const m00 = x[0], m11 = y[1], m22 = z[2];
  const tr = m00 + m11 + m22;
  let q: number[];
  if (tr > 0) {
    const s = 2 * Math.sqrt(tr + 1);
    q = [(y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, s / 4];
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    q = [s / 4, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s];
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    q = [(y[0] + x[1]) / s, s / 4, (z[1] + y[2]) / s, (z[0] - x[2]) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    q = [(z[0] + x[2]) / s, (z[1] + y[2]) / s, s / 4, (x[1] - y[0]) / s];
  }
  const ql = Math.hypot(q[0], q[1], q[2], q[3]);
  return quat(q[0] / ql, q[1] / ql, q[2] / ql, q[3] / ql);
}

/**
 * The swing (rad, 0 to π: the angle between the twist axis as A and as B hold it) and the twist
 * (rad, wrapped into [−π, π)) of rotB relative to rotA·rest, in the joint frame `frame` (A's frame).
 */
export function swingTwistAngles(rotA: ArrayLike<number>, rotB: ArrayLike<number>, rest: ArrayLike<number>, frame: ArrayLike<number>): { swing: number; twist: number } {
  relative(qd, rotA, rotB, rest, frame);
  const bx = 1 - 2 * (qd[1] * qd[1] + qd[2] * qd[2]);
  const by = 2 * (qd[0] * qd[1] + qd[3] * qd[2]);
  const bz = 2 * (qd[0] * qd[2] - qd[3] * qd[1]);
  return { swing: Math.atan2(Math.hypot(by, bz), bx), twist: wrapAngle(2 * Math.atan2(qd[0], qd[3])) };
}

/** q = frame⁻¹·rotA⁻¹·rotB·rest⁻¹·frame (the GPU's stRelative, operation for operation). */
function relative(out: Quat, rotA: ArrayLike<number>, rotB: ArrayLike<number>, rest: ArrayLike<number>, frame: ArrayLike<number>): Quat {
  qmul(out, conjugate(qc, rotA), rotB);
  qmul(out, out, conjugate(qc, rest));
  qmul(out, conjugate(qc, frame), out);
  return qmul(out, out, frame);
}

/** Which way the twist row pushes: none, the lower bound (force ≤ 0), the upper (≥ 0), or both (lower = upper). */
const Side = { None: 0, Lower: 1, Upper: 2, Locked: 3 } as const;
type Side = (typeof Side)[keyof typeof Side];

/**
 * A ball joint between bodyA (null: the world) and bodyB at anchors rA, rB (body frames; rA a world
 * point for the world) whose turn is limited by a swing cone about the twist axis and a twist range
 * about it. `frame`: the joint frame in A's frame (x the twist axis, y and z the swing axes:
 * swingTwistFrame). `rest`: B's orientation in A's frame with no swing and no twist (rotB =
 * rotA·rest; default: as the bodies are now). Without limits (the defaults) it is a ball joint.
 */
export class SwingTwist extends Force {
  readonly rA: V3;
  readonly rB: V3;
  /** The joint frame in A's frame: x the twist axis. */
  readonly frame: Quat;
  /** B's orientation in A's frame with no swing and no twist: rotB = rotA·rest there. */
  readonly rest: Quat;
  readonly C0Lin = vec3();
  readonly penaltyLin = vec3();
  readonly lambdaLin = vec3();
  stiffnessLin: number;
  fracture: number;
  /** Also break on |λ_lin| (Joint.fractureLinear). */
  fractureLinear = false;
  torqueArm: number;
  broken = false;

  /** The swing cone's half-angles (rad, in (0, π)) about the joint's y and z; Infinity (both): no swing limit. */
  swingY = Infinity;
  swingZ = Infinity;
  /** Twist limits (rad, inside (−π, π)); ±Infinity: none on that side. */
  lower = -Infinity;
  upper = Infinity;
  penaltySwing = 0;
  lambdaSwing = 0;
  penaltyTwist = 0;
  lambdaTwist = 0;

  /** The swing (rad) as of the last dual update. */
  swing = 0;
  /** The twist (rad, unwrapped: counts turns) as of the last dual update. */
  twist = 0;

  /** Step-start values (initialize): the swing row's error, the wrapped twist and the unwrapped twist. */
  private swingC0 = 0;
  /** Whether each limit row is in contact this step (initialize): it carried force or was at or past its bound at the step start. */
  private swingTouch = false;
  private twistTouch = false;
  private raw0 = 0;
  private theta0 = 0;

  constructor(
    solver: Solver,
    bodyA: Rigid | null,
    bodyB: Rigid,
    rA: ArrayLike<number>,
    rB: ArrayLike<number>,
    frame: ArrayLike<number>,
    rest?: ArrayLike<number>,
    stiffnessLin = Infinity,
    fracture = Infinity,
  ) {
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    const fl = Math.hypot(frame[0], frame[1], frame[2], frame[3]);
    if (!(fl > 0) || !Number.isFinite(fl)) throw new Error('SwingTwist: frame must be a nonzero finite quaternion');
    this.frame = quat(frame[0] / fl, frame[1] / fl, frame[2] / fl, frame[3] / fl);
    if (rest) this.rest = quat(rest[0], rest[1], rest[2], rest[3]);
    else {
      const rotA = bodyA ? bodyA.positionAng : IDENTITY;
      this.rest = qmul(quat(), conjugate(quat(), rotA), bodyB.positionAng);
    }
    const ql = Math.hypot(this.rest[0], this.rest[1], this.rest[2], this.rest[3]);
    for (let i = 0; i < 4; i++) this.rest[i] /= ql;
    this.stiffnessLin = stiffnessLin;
    this.fracture = fracture;
    const s = bodyA ? bodyA.size : [0, 0, 0];
    this.torqueArm = lengthSq([s[0] + bodyB.size[0], s[1] + bodyB.size[1], s[2] + bodyB.size[2]]);
  }

  get swingLimited(): boolean {
    return this.swingY < Infinity;
  }

  get twistLimited(): boolean {
    return this.lower > -Infinity || this.upper < Infinity;
  }

  /** Whether a limit row carries force (as of the last dual update). */
  get atLimit(): boolean {
    return this.lambdaSwing !== 0 || this.lambdaTwist !== 0;
  }

  private rotA(): ArrayLike<number> {
    return this.bodyA ? this.bodyA.positionAng : IDENTITY;
  }

  /** Linear constraint: anchor A minus anchor B, in world space (Joint.evaluateLin). */
  evaluateLin(out: V3): V3 {
    const { bodyA, bodyB } = this;
    if (bodyA) transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    else pA.set(this.rA);
    return sub3(out, pA, transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB));
  }

  /**
   * Swing and twist at rotations rotA, rotB into `e`: the swing θ, the swing row's error over L
   * (θ − θlim, or θ − the smaller half-angle where the swing has no direction), the wrapped twist,
   * and both gradients w.r.t. a world turn of B over L, in the world (0 where undefined).
   */
  private evaluate(e: Eval, rotA: ArrayLike<number>, rotB: ArrayLike<number>): Eval {
    const q = relative(qd, rotA, rotB, this.rest, this.frame);
    const bx = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
    const by = 2 * (q[0] * q[1] + q[3] * q[2]);
    const bz = 2 * (q[0] * q[2] - q[3] * q[1]);
    const rr = Math.sqrt(by * by + bz * bz);
    e.swing = Math.atan2(rr, bx);
    qmul(qw, rotA, this.frame);
    if (this.swingLimited && rr > 1e-6) {
      // s = (0, cos φ, sin φ) = (0, -bz, by) / r, t = x̂ × s = (0, -by, -bz) / r
      const c = -bz / rr;
      const sn = by / rr;
      const iy = 1 / (this.swingY * this.swingY);
      const iz = 1 / (this.swingZ * this.swingZ);
      const lim = 1 / Math.sqrt(c * c * iy + sn * sn * iz);
      const dlim = -lim * lim * lim * c * sn * (iz - iy);
      const cot = bx / rr;
      e.swingC = e.swing - lim;
      rotate(e.swingGrad, qw, set3(e.swingGrad, -dlim, c - dlim * cot * (-by / rr), sn - dlim * cot * (-bz / rr)));
      // The cone's curvature in φ (θlim''; 0 on a circle) and φ's gradient: x̂ + cot θ·t
      const d = iz - iy;
      e.curvature = -lim * lim * lim * d * (c * c - sn * sn) + 3 * lim * lim * lim * lim * lim * d * d * c * c * sn * sn;
      rotate(e.phiGrad, qw, set3(e.phiGrad, 1, cot * (-by / rr), cot * (-bz / rr)));
    } else {
      e.swingC = e.swing - min(this.swingY, this.swingZ);
      e.swingGrad.fill(0);
      e.curvature = 0;
      e.phiGrad.fill(0);
    }
    const m = q[0] * q[0] + q[3] * q[3];
    e.twist = wrapAngle(2 * Math.atan2(q[0], q[3]));
    if (m > 1e-12) rotate(e.twistGrad, qw, set3(e.twistGrad, 1, (q[3] * q[2] + q[0] * q[1]) / m, (q[0] * q[2] - q[3] * q[1]) / m));
    else e.twistGrad.fill(0);
    return e;
  }

  /**
   * The penalty floors of the limit rows (as Hinge.penaltyFloor): the lighter dynamic end's moment
   * over dt²·L², about the twist axis for the twist row and the smaller of those about the two swing
   * axes for the swing row. x: swing, y: twist.
   */
  penaltyFloors(out: V3): V3 {
    const { bodyA, bodyB, solver } = this;
    let Is = Infinity;
    let It = Infinity;
    const moment = (body: Rigid, q: ArrayLike<number>, axis: number[]) => {
      rotate(r, q, axis);
      return body.moment[0] * r[0] * r[0] + body.moment[1] * r[1] * r[1] + body.moment[2] * r[2] * r[2];
    };
    if (bodyA && bodyA.mass > 0) {
      It = moment(bodyA, this.frame, [1, 0, 0]);
      Is = min(moment(bodyA, this.frame, [0, 1, 0]), moment(bodyA, this.frame, [0, 0, 1]));
    }
    if (bodyB.mass > 0) {
      // The joint frame as B holds it: rest⁻¹·frame
      qmul(qw, conjugate(qc, this.rest), this.frame);
      It = min(It, moment(bodyB, qw, [1, 0, 0]));
      Is = min(Is, min(moment(bodyB, qw, [0, 1, 0]), moment(bodyB, qw, [0, 0, 1])));
    }
    const L = this.torqueArm;
    const d = solver.dt * solver.dt * L * L;
    return set3(out, Is === Infinity ? PENALTY_MIN : max(PENALTY_MIN, Is / d), It === Infinity ? PENALTY_MIN : max(PENALTY_MIN, It / d), 0);
  }

  /** The twist row's side at angle θ (the nearer bound; both when they are equal). */
  private side(theta: number): Side {
    const lo = this.lower > -Infinity;
    const hi = this.upper < Infinity;
    if (!lo && !hi) return Side.None;
    if (lo && hi && this.lower === this.upper) return Side.Locked;
    if (!lo) return Side.Upper;
    if (!hi) return Side.Lower;
    return theta > 0.5 * (this.lower + this.upper) ? Side.Upper : Side.Lower;
  }

  /** The twist row's stabilized error at angle θ (Eq. 18 on its violation only), and its side. */
  private twistRow(theta: number, alpha: number): { side: Side; c: number } {
    const side = this.side(theta);
    if (side === Side.None) return { side, c: 0 };
    const bound = side === Side.Lower ? this.lower : this.upper;
    const L = this.torqueArm;
    const c = L * (theta - bound);
    const c0 = L * (this.theta0 - bound);
    const err = side === Side.Upper ? max(c0, 0) : side === Side.Lower ? min(c0, 0) : c0;
    return { side, c: c - alpha * err };
  }

  private static clampTwist(side: Side, f: number): number {
    return side === Side.Upper ? max(f, 0) : side === Side.Lower ? min(f, 0) : f;
  }

  /** The twist now, unwrapped against the step start. */
  private twistAngle(e: Eval): number {
    return this.theta0 + wrapAngle(e.twist - this.raw0);
  }

  initialize(): boolean {
    const { solver } = this;
    this.evaluateLin(this.C0Lin);
    this.evaluate(e0, this.rotA(), this.bodyB.positionAng);
    this.swingC0 = this.torqueArm * e0.swingC;
    this.raw0 = e0.twist;
    this.theta0 = this.twist + wrapAngle(this.raw0 - this.twist);
    // In contact: carried force last step, or at or past the bound now
    this.swingTouch = this.lambdaSwing !== 0 || this.swingC0 >= 0;
    const t0 = this.twistRow(this.theta0, 0);
    this.twistTouch = this.lambdaTwist !== 0 || t0.side === Side.Locked || (t0.side === Side.Upper ? t0.c >= 0 : t0.side === Side.Lower ? t0.c <= 0 : false);

    if (solver.vbd) {
      this.lambdaLin.fill(0);
      this.lambdaSwing = 0;
      this.lambdaTwist = 0;
      this.penaltyLin.fill(min(this.stiffnessLin, solver.vbdStiffness));
      this.penaltySwing = solver.vbdStiffness;
      this.penaltyTwist = solver.vbdStiffness;
      return !this.broken;
    }

    // Warm start (Eq. 19): the linear rows as Joint's, the limit rows floored at penaltyFloors
    for (let i = 0; i < 3; i++) {
      this.lambdaLin[i] = this.lambdaLin[i] * solver.alpha * solver.gamma;
      this.penaltyLin[i] = clamp(this.penaltyLin[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
    }
    componentMin(this.penaltyLin, this.penaltyLin, this.stiffnessLin);
    const floors = this.penaltyFloors(F);
    this.lambdaSwing = this.lambdaSwing * solver.alpha * solver.gamma;
    this.lambdaTwist = this.lambdaTwist * solver.alpha * solver.gamma;
    this.penaltySwing = min(max(max(this.penaltySwing * solver.gamma, PENALTY_MIN), floors[0]), PENALTY_MAX);
    this.penaltyTwist = min(max(max(this.penaltyTwist * solver.gamma, PENALTY_MIN), floors[1]), PENALTY_MAX);
    return !this.broken;
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    const isA = body === this.bodyA;

    // Linear rows: Joint.updatePrimal's, operation for operation
    if (lengthSq(this.penaltyLin) > 0) {
      diagonal(K, this.penaltyLin[0], this.penaltyLin[1], this.penaltyLin[2]);
      this.evaluateLin(C);
      if (this.stiffnessLin === Infinity) addScaled3(C, C, this.C0Lin, -alpha);
      mulv(F, K, C);
      addScaled3(F, F, this.lambdaLin, 1);
      const sgn = isA ? 1 : -1;
      diagonal(jLin, sgn, sgn, sgn);
      if (isA) skew(jAng, neg3(r, rotate(r, this.bodyA!.positionAng, this.rA)));
      else skew(jAng, rotate(r, this.bodyB.positionAng, this.rB));
      transpose(jLinT, jLin);
      transpose(jAngT, jAng);
      mul(jAngTk, jAngT, K);
      addm(sys.lhsLin, mul(tmp, mul(tmp, jLinT, K), jLin));
      addm(sys.lhsAng, mul(tmp, jAngTk, jAng));
      addm(sys.lhsCross, mul(tmp, jAngTk, jLin));
      if (isA) rotate(r, this.bodyA!.positionAng, this.rA);
      else neg3(r, rotate(r, this.bodyB.positionAng, this.rB));
      scalem(H, geometricStiffnessBallSocket(gs, 0, r), F[0]);
      addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 1, r), F[1]));
      addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 2, r), F[2]));
      addm(sys.lhsAng, diagonalize(tmp, H));
      addScaled3(sys.rhsLin, sys.rhsLin, mulv(r, jLinT, F), 1);
      addScaled3(sys.rhsAng, sys.rhsAng, mulv(r, jAngT, F), 1);
    }

    const swing = this.swingLimited;
    const twist = this.twistLimited;
    if (!swing && !twist) return;
    const L = this.torqueArm;
    // Gradient on B is +L·g, on A −L·g
    const sg = isA ? -L : L;
    const e = this.evaluate(e1, this.rotA(), this.bodyB.positionAng);
    if (swing) {
      const c = L * e.swingC - alpha * max(this.swingC0, 0);
      const f = this.penaltySwing * c + this.lambdaSwing;
      // A row clamped to 0 adds nothing, unless it is in contact this step: then its stiffness, with
      // no force (as a contact's clamped normal row), so it does not flip between acting and not
      // from one iteration to the next (a hinge's limit row does: a body light about the axis creeps through)
      if (max(f, 0) === f || this.swingTouch) stampAngular(sys, scale3(ja, e.swingGrad, sg), this.penaltySwing, max(f, 0));
      // Geometric stiffness (Sec. 3.5) of an elliptical cone's curvature in φ, -L·θlim''·∇φ∇φᵀ, lumped
      // onto the diagonal by column norms: without it the force's turn along the rim (about the twist
      // axis, where a limb is light) is explicit, and kicks the body round its axis on impact
      if (f > 0 && e.curvature !== 0) {
        const g = e.phiGrad;
        const k = f * L * Math.abs(e.curvature) * Math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        for (let i = 0; i < 3; i++) sys.lhsAng[i * 4] += k * Math.abs(g[i]);
      }
    }
    if (twist) {
      const { side, c } = this.twistRow(this.twistAngle(e), alpha);
      const f = this.penaltyTwist * c + this.lambdaTwist;
      const fc = SwingTwist.clampTwist(side, f);
      if (fc === f || this.twistTouch) stampAngular(sys, scale3(ja, e.twistGrad, sg), this.penaltyTwist, fc);
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    if (solver.vbd) return;

    // Linear rows, as Joint
    if (lengthSq(this.penaltyLin) > 0) {
      diagonal(K, this.penaltyLin[0], this.penaltyLin[1], this.penaltyLin[2]);
      this.evaluateLin(C);
      if (this.stiffnessLin === Infinity) {
        addScaled3(C, C, this.C0Lin, -alpha);
        mulv(F, K, C);
        addScaled3(this.lambdaLin, F, this.lambdaLin, 1);
      }
      addScaled3(this.penaltyLin, this.penaltyLin, abs3(r, C), solver.betaLin);
      componentMin(this.penaltyLin, this.penaltyLin, min(this.stiffnessLin, PENALTY_MAX));
    }

    // Limit rows: Eq. 11 clamped to their side, ramped only while acting
    const e = this.evaluate(e1, this.rotA(), this.bodyB.positionAng);
    const L = this.torqueArm;
    if (this.swingLimited) {
      const c = L * e.swingC - alpha * max(this.swingC0, 0);
      const lambda = max(this.penaltySwing * c + this.lambdaSwing, 0);
      this.lambdaSwing = lambda;
      if (lambda !== 0) this.penaltySwing = min(this.penaltySwing + Math.abs(c) * solver.betaAng, PENALTY_MAX);
    }
    const theta = this.twistAngle(e);
    if (this.twistLimited) {
      const { side, c } = this.twistRow(theta, alpha);
      const lambda = SwingTwist.clampTwist(side, this.penaltyTwist * c + this.lambdaTwist);
      this.lambdaTwist = lambda;
      if (lambda !== 0 || side === Side.Locked) this.penaltyTwist = min(this.penaltyTwist + Math.abs(c) * solver.betaAng, PENALTY_MAX);
    }
    this.swing = e.swing;
    this.twist = theta;

    // Fracture: on the limit rows' force, with fractureLinear the linear too
    const ang2 = this.lambdaSwing * this.lambdaSwing + this.lambdaTwist * this.lambdaTwist;
    if (ang2 > this.fracture * this.fracture || (this.fractureLinear && lengthSq(this.lambdaLin) > this.fracture * this.fracture)) {
      this.penaltyLin.fill(0);
      this.lambdaLin.fill(0);
      this.penaltySwing = 0;
      this.lambdaSwing = 0;
      this.penaltyTwist = 0;
      this.lambdaTwist = 0;
      this.broken = true;
    }
  }
}

/** One angular-only row with gradient j (this body's), stiffness k and force f: lhsAng += k j jᵀ, rhsAng += j f. */
function stampAngular(sys: BodySystem, j: V3, k: number, f: number): void {
  for (let row = 0; row < 3; row++) for (let col = 0; col < 3; col++) sys.lhsAng[row * 3 + col] += j[row] * j[col] * k;
  addScaled3(sys.rhsAng, sys.rhsAng, j, f);
}
