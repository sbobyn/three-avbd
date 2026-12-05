// Hinge joint (STE-3336 K1, with K2 limits and the K3 velocity motor), not in avbd-demo3d: an
// opt-in force that no ported scene constructs, so the demo's scenes and the oracle fixtures are
// untouched. The GPU solver's T_HINGE rows (../gpu/wgsl-solve.ts) follow this operation for
// operation; docs/API.md describes the record.
//
// Rows, all in the method's terms (AVBD, Giles et al. 2025):
// - three linear rows, the ball socket of `Joint` (hard: λ, Eq. 18 stabilization, Eq. 16 ramp);
// - two off-axis angular rows, C = L·(nA·u, nA·v): nA the hinge axis on A in the world, u and v two
//   directions perpendicular to the axis fixed in B. Both are zero exactly when the axes line up,
//   whatever the turn about the axis, and their gradient is exact (±L·nA × u), so a hinge spinning
//   any number of turns is held the same way. Hard, as the joint's angle lock;
// - a limit row on the free axis, C = L·(θ − bound), one-sided (the multiplier clamped to the side
//   that pushes back, as a contact's normal), stabilized only on its violation. While it carries
//   force (λ ≠ 0, from the warm start on) it is in contact: clamped to 0 it still adds its
//   stiffness, with no force (as a contact's clamped normal, and SwingTwist's limit rows), so it
//   does not flip between acting and not from one iteration to the next (STE-3697: a body light
//   about the axis crept through its limit at about 0.1 rad/s);
// - a velocity motor row, C = L·(Δθ − speed·dt) over the step (the 2D demo's Motor), its force
//   clamped to ± maxTorque / L;
// - or, opt-in (STE-3338, 2026-12-04: `motorPosition`), a position motor (servo) row in its place,
//   C = L·(θ − target), its force clamped the same way. Hard (`motorStiffness` Infinity): a ramped
//   penalty and a multiplier, as the velocity motor's, with no stabilization (it aims at the target
//   every step, so it holds it under load). Soft (a finite stiffness k, N·m/rad, and damping d,
//   N·m·s/rad): a PD torque −k(θ − target) − d·Δθ/dt, implicit, with no multiplier: the row's force
//   is (k/L²)·C + (d/(L²·dt))·L·Δθ and its stiffness (k + d/dt)/L². With `motorPosition` false (the
//   default) the velocity motor's operations are untouched.
// L is the joint's torque arm (|size_a + size_b|², as `Joint`), which puts angular rows in the
// linear rows' units: a row's torque is L times its force.
//
// The hinge angle θ is the twist of B relative to its rest about the axis, tracked without a wrap:
// each evaluation unwraps the twist (in (−π, π]) against the angle tracked so far, so θ counts whole
// turns and a limit near ±π is not crossed by the wrap. Limits must lie inside (−π, π) for now.

import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import {
  abs3,
  addm,
  addScaled3,
  clamp,
  conjugate,
  cross,
  diagonal,
  diagonalize,
  dot,
  lengthSq,
  mat3,
  max,
  min,
  mul,
  mulv,
  neg3,
  orthonormal,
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
import type { Solver } from './solver.ts';

const IDENTITY = quat();
const TAU = 2 * Math.PI;

/** x wrapped into [−π, π): x − 2π·floor(x/2π + ½) (the GPU's wrapAngle, operation for operation). */
export const wrapAngle = (x: number): number => x - TAU * Math.floor(x / TAU + 0.5);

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
const basis = mat3();
const C = vec3();
const F = vec3();
const r = vec3();
const pA = vec3();
const pB = vec3();
const n = vec3();
const u = vec3();
const w = vec3();
const ja = vec3();
const axisB = vec3();
// Solver.alignHinges: B's axis (world), the gradient of L·√(1 − nA·nB) on A, the rows' direction, and whether the last
// evaluateOff was past 90°
const nB = vec3();
const gAlign = vec3();
const dirAlign = [1, 0];
let aligning = false;
const qd = quat();
const qc = quat();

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
 * The twist (rad, in [−π, π)) of rotB relative to rotA·rest about `axis` (A's frame): the angle of
 * the twist part of d = rotA⁻¹·rotB·rest⁻¹, 2·atan2(d.xyz·axis, d.w), wrapped.
 */
export function hingeTwist(rotA: ArrayLike<number>, rotB: ArrayLike<number>, rest: ArrayLike<number>, axis: ArrayLike<number>): number {
  qmul(qd, conjugate(qc, rotA), rotB);
  qmul(qd, qd, conjugate(qc, rest));
  return wrapAngle(2 * Math.atan2(qd[0] * axis[0] + qd[1] * axis[1] + qd[2] * axis[2], qd[3]));
}

/** Which way a limit row pushes: none, the lower bound (force ≤ 0), the upper (≥ 0), or both (lower = upper). */
const Side = { None: 0, Lower: 1, Upper: 2, Locked: 3 } as const;
type Side = (typeof Side)[keyof typeof Side];

/**
 * A hinge between bodyA (null: the world) and bodyB at anchors rA, rB (body frames; rA a world
 * point for the world), turning about `axisA` (A's frame, normalized here), with B's orientation
 * `rest` in A's frame at angle 0 (rotB = rotA·rest; default: as the bodies are now). B's axis is
 * where `rest` takes A's: build `rest` so that is the axis meant for B.
 */
export class Hinge extends Force {
  readonly rA: V3;
  readonly rB: V3;
  /** The hinge axis in A's frame (unit). */
  readonly axisA: V3;
  /** B's orientation in A's frame at angle 0: rotB = rotA·rest there. */
  readonly rest: Quat;
  readonly C0Lin = vec3();
  readonly penaltyLin = vec3();
  readonly lambdaLin = vec3();
  /** The two off-axis rows (u, v; the third lane is unused). */
  readonly C0Ang = vec3();
  readonly penaltyAng = vec3();
  readonly lambdaAng = vec3();
  stiffnessLin: number;
  /** Off-axis stiffness: Infinity (hard), as a fixed joint's angle lock. */
  stiffnessAng = Infinity;
  fracture: number;
  /** Also break on |λ_lin| (Joint.fractureLinear). */
  fractureLinear = false;
  torqueArm: number;
  broken = false;

  /** Angle limits (rad, inside (−π, π)); ±Infinity: none on that side. */
  lower = -Infinity;
  upper = Infinity;
  penaltyLimit = 0;
  lambdaLimit = 0;

  /** Velocity motor: target speed (rad/s, B relative to A about the axis) and torque cap (N·m; 0: no motor). */
  motorSpeed = 0;
  motorMaxTorque = 0;
  penaltyMotor = 0;
  lambdaMotor = 0;
  /** Position motor (opt-in): the row holds the angle at `motorTarget` (rad, unwrapped) instead of a speed. */
  motorPosition = false;
  motorTarget = 0;
  /** Position motor gains: stiffness (N·m/rad; Infinity: hard) and damping (N·m·s/rad, with a finite stiffness). */
  motorStiffness = Infinity;
  motorDamping = 0;

  /** The hinge angle (rad, unwrapped: counts turns) as of the last evaluation in the dual update. */
  angle = 0;
  /** Its rate over the step (rad/s), as of the last dual update. */
  angularVelocity = 0;

  /** Step-start values (initialize): the wrapped twist and the unwrapped angle at x-. */
  private raw0 = 0;
  private theta0 = 0;

  constructor(
    solver: Solver,
    bodyA: Rigid | null,
    bodyB: Rigid,
    rA: ArrayLike<number>,
    rB: ArrayLike<number>,
    axisA: ArrayLike<number>,
    rest?: ArrayLike<number>,
    stiffnessLin = Infinity,
    fracture = Infinity,
  ) {
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    const l = Math.hypot(axisA[0], axisA[1], axisA[2]);
    if (!(l > 0) || !Number.isFinite(l)) throw new Error('Hinge: axisA must be a nonzero finite vector');
    this.axisA = vec3(axisA[0] / l, axisA[1] / l, axisA[2] / l);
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

  /** Whether a limit or a motor acts on the free axis. */
  get limited(): boolean {
    return this.lower > -Infinity || this.upper < Infinity;
  }

  /** The axis as B holds it, in B's frame: rest⁻¹·axisA. */
  private axisInB(out: V3): V3 {
    return rotate(out, conjugate(qc, this.rest), this.axisA);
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
   * The off-axis rows at the current poses: C = L·(nA·u, nA·v) into `out` (xy), with nA (world) in
   * `n` and u, v (world) left in `u` and `w` for the Jacobians.
   */
  private evaluateOff(out: V3): V3 {
    rotate(n, this.rotA(), this.axisA);
    orthonormal(basis, this.axisInB(axisB));
    rotate(u, this.bodyB.positionAng, basis.subarray(3, 6));
    rotate(w, this.bodyB.positionAng, basis.subarray(6, 9));
    aligning = false;
    if (this.solver.alignHinges) {
      // Past 90° the rows are dir·L·√(1 − nA·nB), 0 only when aligned (Solver.alignHinges)
      const c = dot(n, rotate(nB, this.bodyB.positionAng, basis.subarray(0, 3)));
      if (c < 0) {
        const m = Math.sqrt(1 - c);
        const L = this.torqueArm;
        cross(gAlign, n, nB);
        const flat = Math.sqrt(lengthSq(gAlign)) < 1e-4;
        const pu = dot(n, u), pw = dot(n, w);
        const len = Math.hypot(pu, pw);
        dirAlign[0] = flat ? 1 : pu / len;
        dirAlign[1] = flat ? 0 : pw / len;
        if (flat) gAlign.set(u);
        scale3(gAlign, gAlign, -L / (2 * m));
        aligning = true;
        return set3(out, dirAlign[0] * m * L, dirAlign[1] * m * L, 0);
      }
    }
    return set3(out, dot(n, u) * this.torqueArm, dot(n, w) * this.torqueArm, 0);
  }

  /** The twist about the axis at the current poses, wrapped. */
  private twist(): number {
    return hingeTwist(this.rotA(), this.bodyB.positionAng, this.rest, this.axisA);
  }

  /**
   * The penalty floor of the free-axis rows (limit and motor): the lighter dynamic end's moment
   * about the axis over dt²·L², so a row that starts acting is about as stiff as the body it stops
   * (a row that ramps from PENALTY_MIN lets a body swing through a limit for many steps).
   */
  penaltyFloor(): number {
    const { bodyA, bodyB, solver } = this;
    let I = Infinity;
    const a = this.axisA;
    if (bodyA && bodyA.mass > 0) I = bodyA.moment[0] * a[0] * a[0] + bodyA.moment[1] * a[1] * a[1] + bodyA.moment[2] * a[2] * a[2];
    if (bodyB.mass > 0) {
      const b = this.axisInB(axisB);
      I = min(I, bodyB.moment[0] * b[0] * b[0] + bodyB.moment[1] * b[1] * b[1] + bodyB.moment[2] * b[2] * b[2]);
    }
    if (I === Infinity) return PENALTY_MIN;
    const L = this.torqueArm;
    return max(PENALTY_MIN, I / (solver.dt * solver.dt * L * L));
  }

  /**
   * A hard position motor's penalty floor (STE-3338): penaltyFloor's, with each end's moment taken
   * about the hinge line rather than through its centre (parallel axes: + m·|r⊥|², r the anchor),
   * as the servo turns it about the hinge. A rod hinged at its end: 4 times penaltyFloor; from
   * penaltyFloor's, a 0.1 rad jump at 10 iterations overshot by 11 %.
   */
  servoFloor(): number {
    const { bodyA, bodyB, solver } = this;
    let I = Infinity;
    const about = (body: Rigid, n: ArrayLike<number>, r: V3) => {
      const rn = r[0] * n[0] + r[1] * n[1] + r[2] * n[2];
      return body.moment[0] * n[0] * n[0] + body.moment[1] * n[1] * n[1] + body.moment[2] * n[2] * n[2] + body.mass * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] - rn * rn);
    };
    if (bodyA && bodyA.mass > 0) I = about(bodyA, this.axisA, this.rA);
    if (bodyB.mass > 0) I = min(I, about(bodyB, this.axisInB(axisB), this.rB));
    if (I === Infinity) return PENALTY_MIN;
    const L = this.torqueArm;
    return max(PENALTY_MIN, I / (solver.dt * solver.dt * L * L));
  }

  /** The limit row's side at angle θ (the nearer bound; both when they are equal). */
  private side(theta: number): Side {
    const lo = this.lower > -Infinity;
    const hi = this.upper < Infinity;
    if (!lo && !hi) return Side.None;
    if (lo && hi && this.lower === this.upper) return Side.Locked;
    if (!lo) return Side.Upper;
    if (!hi) return Side.Lower;
    return theta > 0.5 * (this.lower + this.upper) ? Side.Upper : Side.Lower;
  }

  /** The current angle (unwrapped against the step start) and the step's turn Δθ, written to `out` (x: θ, y: Δθ). */
  private angles(out: V3): V3 {
    const d = wrapAngle(this.twist() - this.raw0);
    return set3(out, this.theta0 + d, d, 0);
  }

  initialize(): boolean {
    const { solver } = this;
    this.evaluateLin(this.C0Lin);
    this.evaluateOff(this.C0Ang);
    this.raw0 = this.twist();
    this.theta0 = this.angle + wrapAngle(this.raw0 - this.angle);

    if (solver.vbd) {
      this.lambdaLin.fill(0);
      this.lambdaAng.fill(0);
      this.lambdaLimit = 0;
      this.lambdaMotor = 0;
      this.penaltyLin.fill(min(this.stiffnessLin, solver.vbdStiffness));
      this.penaltyAng.fill(min(this.stiffnessAng, solver.vbdStiffness));
      this.penaltyLimit = solver.vbdStiffness;
      this.penaltyMotor = solver.vbdStiffness;
      return !this.broken;
    }

    // Warm start (Eq. 19), as Joint, with the free-axis rows floored at penaltyFloor
    for (let i = 0; i < 3; i++) {
      this.lambdaLin[i] = this.lambdaLin[i] * solver.alpha * solver.gamma;
      this.lambdaAng[i] = this.lambdaAng[i] * solver.alpha * solver.gamma;
      this.penaltyLin[i] = clamp(this.penaltyLin[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
      this.penaltyAng[i] = clamp(this.penaltyAng[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
    }
    componentMin(this.penaltyLin, this.penaltyLin, this.stiffnessLin);
    componentMin(this.penaltyAng, this.penaltyAng, this.stiffnessAng);
    this.penaltyAng[2] = 0;
    this.lambdaAng[2] = 0;
    const floor = this.penaltyFloor();
    this.lambdaLimit = this.lambdaLimit * solver.alpha * solver.gamma;
    this.lambdaMotor = this.lambdaMotor * solver.alpha * solver.gamma;
    this.penaltyLimit = min(max(max(this.penaltyLimit * solver.gamma, PENALTY_MIN), floor), PENALTY_MAX);
    const motorFloor = this.motorPosition && this.motorStiffness === Infinity && this.motorMaxTorque > 0 ? this.servoFloor() : floor;
    this.penaltyMotor = min(max(max(this.penaltyMotor * solver.gamma, PENALTY_MIN), motorFloor), PENALTY_MAX);
    return !this.broken;
  }

  /** The limit row's stabilized error at angle θ (Eq. 18 on its violation only), and its side. */
  private limitRow(theta: number, alpha: number): { side: Side; c: number } {
    const side = this.side(theta);
    if (side === Side.None) return { side, c: 0 };
    const bound = side === Side.Lower ? this.lower : this.upper;
    const L = this.torqueArm;
    const c = L * (theta - bound);
    const c0 = L * (this.theta0 - bound);
    const err = side === Side.Upper ? max(c0, 0) : side === Side.Lower ? min(c0, 0) : c0;
    return { side, c: c - alpha * err };
  }

  /** f clamped to the limit row's side. */
  private static clampLimit(side: Side, f: number): number {
    return side === Side.Upper ? max(f, 0) : side === Side.Lower ? min(f, 0) : f;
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

    const L = this.torqueArm;
    const sg = isA ? 1 : -1;
    // Off-axis rows: gradient ±L·(nA × u) (+ on A), angular only
    if (this.penaltyAng[0] > 0 || this.penaltyAng[1] > 0) {
      this.evaluateOff(C);
      const hard = this.stiffnessAng === Infinity;
      // Past 90° (Solver.alignHinges) the step-start error is taken by its size: its direction turns fast near the flip
      const shrink = aligning ? (Math.hypot(C[0], C[1]) - (hard ? alpha * Math.hypot(this.C0Ang[0], this.C0Ang[1]) : 0)) / Math.max(Math.hypot(C[0], C[1]), 1e-30) : 0;
      for (let i = 0; i < 2; i++) {
        const k = this.penaltyAng[i];
        const c = aligning ? C[i] * shrink : C[i] - (hard ? alpha * this.C0Ang[i] : 0);
        const f = k * c + this.lambdaAng[i];
        if (aligning) scale3(ja, gAlign, sg * dirAlign[i]);
        else scale3(ja, cross(ja, n, i === 0 ? u : w), sg * L);
        stampAngular(sys, ja, k, f);
      }
    }

    // Free axis: gradient of θ is +n on B, −n on A (B turning about the axis turns θ up)
    const limited = this.limited;
    const motor = this.motorMaxTorque > 0;
    if (!limited && !motor) return;
    rotate(n, this.rotA(), this.axisA);
    scale3(ja, n, -sg * L);
    const a = this.angles(C);
    if (limited) {
      const { side: s, c } = this.limitRow(a[0], alpha);
      const fRaw = this.penaltyLimit * c + this.lambdaLimit;
      const f = Hinge.clampLimit(s, fRaw);
      // A row clamped to 0 adds nothing, unless it carries force (λ ≠ 0): then its stiffness, with no
      // force. Not SwingTwist's "or at or past the bound at the step start": on the ragdolls that
      // drove about three times as many hinges more than 30° past (docs/FINDINGS.md 2026-12-03, hinge limit creep)
      if (f === fRaw || this.lambdaLimit !== 0) stampAngular(sys, ja, this.penaltyLimit, f);
    }
    if (motor && this.motorPosition) {
      const { f: fRaw, k } = this.servoRow(a);
      const cap = this.motorMaxTorque / L;
      const f = clamp(fRaw, -cap, cap);
      stampAngular(sys, ja, f === fRaw ? k : 0, f);
    } else if (motor) {
      const cap = this.motorMaxTorque / L;
      const c = L * (a[1] - this.motorSpeed * this.solver.dt);
      const fRaw = this.penaltyMotor * c + this.lambdaMotor;
      const f = clamp(fRaw, -cap, cap);
      // At its cap the motor is a constant torque: its force, and no stiffness
      stampAngular(sys, ja, f === fRaw ? this.penaltyMotor : 0, f);
    }
  }

  /** The position motor row at angles a (x: θ, y: Δθ): its force before the cap and its stiffness. */
  private servoRow(a: V3): { f: number; k: number } {
    const L = this.torqueArm;
    const c = L * (a[0] - this.motorTarget);
    if (this.motorStiffness === Infinity) return { f: this.penaltyMotor * c + this.lambdaMotor, k: this.penaltyMotor };
    const kr = this.motorStiffness / (L * L);
    const dr = this.motorDamping / (L * L * this.solver.dt);
    return { f: kr * c + dr * L * a[1], k: kr + dr };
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

    // Off-axis rows
    if (this.penaltyAng[0] > 0 || this.penaltyAng[1] > 0) {
      this.evaluateOff(C);
      const hard = this.stiffnessAng === Infinity;
      const shrink = aligning ? (Math.hypot(C[0], C[1]) - (hard ? alpha * Math.hypot(this.C0Ang[0], this.C0Ang[1]) : 0)) / Math.max(Math.hypot(C[0], C[1]), 1e-30) : 0;
      for (let i = 0; i < 2; i++) {
        const c = aligning ? C[i] * shrink : C[i] - (hard ? alpha * this.C0Ang[i] : 0);
        if (hard) this.lambdaAng[i] = this.penaltyAng[i] * c + this.lambdaAng[i];
        this.penaltyAng[i] = min(this.penaltyAng[i] + Math.abs(c) * solver.betaAng, min(this.stiffnessAng, PENALTY_MAX));
      }
    }

    // Free axis: the angle, the limit (Eq. 11 clamped to its side; ramped only while acting) and the motor
    const a = this.angles(C);
    if (this.limited) {
      const { side: s, c } = this.limitRow(a[0], alpha);
      const lambda = Hinge.clampLimit(s, this.penaltyLimit * c + this.lambdaLimit);
      this.lambdaLimit = lambda;
      if (lambda !== 0 || s === Side.Locked) this.penaltyLimit = min(this.penaltyLimit + Math.abs(c) * solver.betaAng, PENALTY_MAX);
    }
    if (this.motorMaxTorque > 0 && this.motorPosition) {
      // Hard: the multiplier and the ramp, as the velocity motor's; soft: none
      const L = this.torqueArm;
      const cap = this.motorMaxTorque / L;
      if (this.motorStiffness === Infinity) {
        const c = L * (a[0] - this.motorTarget);
        const lambda = clamp(this.penaltyMotor * c + this.lambdaMotor, -cap, cap);
        this.lambdaMotor = lambda;
        if (lambda > -cap && lambda < cap) this.penaltyMotor = min(this.penaltyMotor + Math.abs(c) * solver.betaAng, PENALTY_MAX);
      }
    } else if (this.motorMaxTorque > 0) {
      const L = this.torqueArm;
      const cap = this.motorMaxTorque / L;
      const c = L * (a[1] - this.motorSpeed * solver.dt);
      const lambda = clamp(this.penaltyMotor * c + this.lambdaMotor, -cap, cap);
      this.lambdaMotor = lambda;
      if (lambda > -cap && lambda < cap) this.penaltyMotor = min(this.penaltyMotor + Math.abs(c) * solver.betaAng, PENALTY_MAX);
    }
    this.angle = a[0];
    this.angularVelocity = a[1] / solver.dt;

    // Fracture: on the angular force (off-axis rows and limit), with fractureLinear the linear too
    const ang2 = this.lambdaAng[0] * this.lambdaAng[0] + this.lambdaAng[1] * this.lambdaAng[1] + this.lambdaLimit * this.lambdaLimit;
    if (ang2 > this.fracture * this.fracture || (this.fractureLinear && lengthSq(this.lambdaLin) > this.fracture * this.fracture)) {
      this.penaltyLin.fill(0);
      this.penaltyAng.fill(0);
      this.lambdaLin.fill(0);
      this.lambdaAng.fill(0);
      this.penaltyLimit = 0;
      this.lambdaLimit = 0;
      this.penaltyMotor = 0;
      this.lambdaMotor = 0;
      this.broken = true;
    }
  }

  /** The motor's torque on B about the axis (N·m; + drives the angle up), as of the last dual update. */
  get motorTorque(): number {
    if (this.motorPosition && this.motorStiffness !== Infinity) {
      // Soft: the PD torque at the last evaluation's angle and rate, capped
      const t = -this.motorStiffness * (this.angle - this.motorTarget) - this.motorDamping * this.angularVelocity;
      return clamp(t, -this.motorMaxTorque, this.motorMaxTorque);
    }
    return -this.lambdaMotor * this.torqueArm;
  }

  /** Whether the limit row carries force (as of the last dual update). */
  get atLimit(): boolean {
    return this.lambdaLimit !== 0;
  }
}

/** One angular-only row with gradient j (this body's), stiffness k and force f: lhsAng += k j jᵀ, rhsAng += j f. */
function stampAngular(sys: BodySystem, j: V3, k: number, f: number): void {
  for (let row = 0; row < 3; row++) for (let col = 0; col < 3; col++) sys.lhsAng[row * 3 + col] += j[row] * j[col] * k;
  addScaled3(sys.rhsAng, sys.rhsAng, j, f);
}
