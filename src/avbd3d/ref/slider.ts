// Slider (prismatic) joint (STE-3339 K4), not in avbd-demo3d: an opt-in force that no ported scene
// constructs, so the demo's scenes and the oracle fixtures are untouched. The GPU solver's T_SLIDER
// rows (../gpu/wgsl-slider.ts) follow this operation for operation; docs/API.md describes the record.
//
// B slides along an axis n fixed in A (or in the world) and does not turn against A. With
// d = anchor B - anchor A and (n, u, v) an orthonormal frame fixed in A, the rows are:
// - two across rows, C = d·u and d·v, hard: B's anchor stays on the axis line;
// - three angular rows, the angle lock of `Joint` (its relative rotation `rest`), hard;
// - a limit row on the free axis, C = s - bound with s = d·n the slide (m), one-sided and stabilized
//   on its violation only, as the hinge's (./hinge.ts): while it carries force (λ ≠ 0) it is in
//   contact, and clamped to 0 it still adds its stiffness with no force;
// - a motor row on the free axis, one of: a velocity motor, C = Δs - speed·dt; a hard position motor,
//   C = s - target (kept inside the limits); or a soft one, the spring and damper force -k(s - target) - c·Δs/dt, implicit
//   (stiffness k + c/dt, no multiplier). Each one's force is clamped to ± maxForce. A soft position
//   motor is a suspension strut.
// All rows are in metres and newtons but the angle lock, which `Joint` puts in length units by L.
//
// n, u and v turn with A, so a row's lever arm on A is not its own anchor but p = anchor B - x_A: the
// force on A acts where B is. That is what makes a strut push a chassis at the wheel, however far the
// wheel has travelled.

import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import {
  addScaled3, clamp, conjugate, cross, dot, length, lengthSq, mat3, max, min, neg3, orthonormal, qmul, qsub, quat, rotate, scale3, set3, sub3, transform, vec3,
  type Quat, type V3,
} from './math.ts';
import type { Solver } from './solver.ts';

/** How near a bound counts as at it (m): a position motor sent past a limit holds the slide there, with no force on the limit row. */
export const AT_LIMIT = 1e-4;

const IDENTITY = quat();
const ORIGIN = vec3();

// Scratch shared by the (single-threaded) primal/dual updates
const qRest = quat();
const basis = mat3();
const pA = vec3();
const pB = vec3();
const d = vec3();
const arm = vec3();
const dir = [vec3(), vec3(), vec3()]; // n, u, v in the world
const ang = vec3();
const F = vec3();
const j = vec3();
const slide = vec3(); // d·u, d·v, d·n

/** Which way a limit row pushes: none, the lower bound (force ≤ 0), the upper (≥ 0), or both (lower = upper). */
const Side = { None: 0, Lower: 1, Upper: 2, Locked: 3 } as const;
type Side = (typeof Side)[keyof typeof Side];

const clampLimit = (side: Side, f: number): number => (side === Side.Upper ? max(f, 0) : side === Side.Lower ? min(f, 0) : f);

/**
 * A slider between bodyA (null: the world) and bodyB: B's anchor rB (B's frame) stays on the line through
 * rA (A's frame; a world point for the world) along `axisA` (A's frame, normalized here), and B keeps its
 * orientation `rest` in A's frame (rotB = rotA·rest; default: as the bodies are now). The slide is 0 where
 * the anchors meet, and grows as B moves along the axis.
 */
export class Slider extends Force {
  readonly rA: V3;
  readonly rB: V3;
  /** The axis in A's frame (unit). */
  readonly axisA: V3;
  /** B's orientation in A's frame: rotB = rotA·rest. */
  readonly rest: Quat;
  /** The across rows (u, v; the third lane is unused). */
  readonly C0Across = vec3();
  readonly penaltyAcross = vec3();
  readonly lambdaAcross = vec3();
  /** The angle lock's rows, as Joint's. */
  readonly C0Ang = vec3();
  readonly penaltyAng = vec3();
  readonly lambdaAng = vec3();
  fracture: number;
  /** Also break on the across force |λ| (Joint.fractureLinear). */
  fractureLinear = false;
  torqueArm: number;
  broken = false;

  /** Limits of the slide (m); ±Infinity: none on that side. */
  lower = -Infinity;
  upper = Infinity;
  penaltyLimit = 0;
  lambdaLimit = 0;

  /** Motor: its force cap (N; 0: no motor) and a velocity motor's target speed (m/s, B relative to A along the axis). */
  motorMaxForce = 0;
  motorSpeed = 0;
  /** Position motor: the row holds the slide at `motorTarget` (m) instead of a speed. */
  motorPosition = false;
  motorTarget = 0;
  /** Position motor gains: stiffness (N/m; Infinity: hard) and damping (N·s/m, with a finite stiffness). */
  motorStiffness = Infinity;
  motorDamping = 0;
  penaltyMotor = 0;
  lambdaMotor = 0;

  /** The slide (m) as of the last evaluation in the dual update. */
  position = 0;
  /** Its rate over the step (m/s), as of the last dual update. */
  velocity = 0;

  /** The slide at the step start (initialize). */
  private s0 = 0;

  constructor(
    solver: Solver,
    bodyA: Rigid | null,
    bodyB: Rigid,
    rA: ArrayLike<number>,
    rB: ArrayLike<number>,
    axisA: ArrayLike<number>,
    rest?: ArrayLike<number>,
    fracture = Infinity,
  ) {
    const l = Math.hypot(axisA[0], axisA[1], axisA[2]);
    // Checked before super() registers the joint with the solver and its bodies
    if (!(l > 0) || !Number.isFinite(l)) throw new Error('Slider: axisA must be a nonzero finite vector');
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    this.axisA = vec3(axisA[0] / l, axisA[1] / l, axisA[2] / l);
    if (rest) this.rest = quat(rest[0], rest[1], rest[2], rest[3]);
    else this.rest = qmul(quat(), conjugate(quat(), bodyA ? bodyA.positionAng : IDENTITY), bodyB.positionAng);
    const ql = Math.hypot(this.rest[0], this.rest[1], this.rest[2], this.rest[3]);
    for (let i = 0; i < 4; i++) this.rest[i] /= ql;
    this.fracture = fracture;
    const s = bodyA ? bodyA.size : [0, 0, 0];
    this.torqueArm = lengthSq([s[0] + bodyB.size[0], s[1] + bodyB.size[1], s[2] + bodyB.size[2]]);
  }

  /** Whether a limit acts on the free axis. */
  get limited(): boolean {
    return this.lower > -Infinity || this.upper < Infinity;
  }

  private rotA(): ArrayLike<number> {
    return this.bodyA ? this.bodyA.positionAng : IDENTITY;
  }

  /** The frame (`dir`: n, u, v in the world), the anchors and the slide at the current poses: (d·u, d·v, d·n) into `slide`. */
  private evaluate(): V3 {
    const { bodyA, bodyB } = this;
    orthonormal(basis, this.axisA);
    for (let i = 0; i < 3; i++) rotate(dir[i], this.rotA(), basis.subarray(3 * i, 3 * i + 3));
    if (bodyA) transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    else pA.set(this.rA);
    transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB);
    sub3(d, pB, pA);
    return set3(slide, dot(d, dir[1]), dot(d, dir[2]), dot(d, dir[0]));
  }

  /** The angle lock's error: Joint.evaluateAng. */
  private evaluateAng(out: V3): V3 {
    const rotB = this.bodyB.positionAng;
    const target = qmul(qRest, this.rotA(), this.rest);
    qsub(out, target, rotB);
    if (target[0] * rotB[0] + target[1] * rotB[1] + target[2] * rotB[2] + target[3] * rotB[3] < 0) neg3(out, out);
    return scale3(out, out, this.torqueArm);
  }

  /**
   * The rows' penalty floors: the lighter dynamic end's mass over dt² (across, limit and motor), and over (dt L)² the
   * smaller of the ends' largest principal moments taken about B's anchor (the angle lock; m r² on top of the moment about
   * the centre, which is what a load through the centre of a body held at arm's length has to turn: 10 g on a 0.4 m box
   * half a metre off its rail turned it 2.4° at 10 iterations without it, 0.03° with). Call after evaluate(). From PENALTY_MIN the ramp takes many steps to catch up
   * with a load: a 64 kg body on a rail sagged 49 mm at 10 iterations before it held (0.00 mm so). The heavier
   * end's mass, which the GPU solver's massPenalty gives a hinge, holds a load as well but not two free bodies:
   * rows that much stiffer than the lighter one do not converge in 10 iterations, and a spinning pair 1:8 in mass
   * gained 73 % in energy and 20 % in momentum in 3 s (2 % lost and none, so; docs/FINDINGS.md 2026-12-29).
   */
  private floors(): { across: number; angular: number } {
    const { bodyA, bodyB, solver } = this;
    let m = Infinity;
    let I = Infinity;
    for (const body of [bodyA, bodyB]) {
      if (!body || !(body.mass > 0)) continue;
      m = min(m, body.mass);
      I = min(I, max(body.moment[0], max(body.moment[1], body.moment[2])) + body.mass * lengthSq(sub3(arm, pB, body.positionLin)));
    }
    if (m === Infinity) return { across: PENALTY_MIN, angular: PENALTY_MIN };
    const h2 = solver.dt * solver.dt;
    return { across: clamp(m / h2, PENALTY_MIN, PENALTY_MAX), angular: clamp(I / (h2 * this.torqueArm * this.torqueArm), PENALTY_MIN, PENALTY_MAX) };
  }

  /** The limit row's side at slide s (the nearer bound; both when they are equal). */
  private side(s: number): Side {
    const lo = this.lower > -Infinity;
    const hi = this.upper < Infinity;
    if (!lo && !hi) return Side.None;
    if (lo && hi && this.lower === this.upper) return Side.Locked;
    if (!lo) return Side.Upper;
    if (!hi) return Side.Lower;
    return s > 0.5 * (this.lower + this.upper) ? Side.Upper : Side.Lower;
  }

  initialize(): boolean {
    const { solver } = this;
    const at = this.evaluate();
    set3(this.C0Across, at[0], at[1], 0);
    this.s0 = at[2];
    this.evaluateAng(this.C0Ang);

    if (solver.vbd) {
      this.lambdaAcross.fill(0);
      this.lambdaAng.fill(0);
      this.lambdaLimit = 0;
      this.lambdaMotor = 0;
      set3(this.penaltyAcross, solver.vbdStiffness, solver.vbdStiffness, 0);
      this.penaltyAng.fill(solver.vbdStiffness);
      this.penaltyLimit = solver.vbdStiffness;
      this.penaltyMotor = solver.vbdStiffness;
      return !this.broken;
    }

    // Warm start (Eq. 19), as Joint, with the rows floored at floors (the free-axis rows at `across`: a row that starts
    // acting is about as stiff as the body it stops)
    const floor = this.floors();
    const decay = solver.alpha * solver.gamma;
    for (let i = 0; i < 3; i++) {
      this.lambdaAcross[i] *= decay;
      this.lambdaAng[i] *= decay;
      this.penaltyAcross[i] = clamp(this.penaltyAcross[i] * solver.gamma, floor.across, PENALTY_MAX);
      this.penaltyAng[i] = clamp(this.penaltyAng[i] * solver.gamma, floor.angular, PENALTY_MAX);
    }
    this.penaltyAcross[2] = 0;
    this.lambdaLimit *= decay;
    this.lambdaMotor *= decay;
    this.penaltyLimit = clamp(max(this.penaltyLimit * solver.gamma, floor.across), PENALTY_MIN, PENALTY_MAX);
    this.penaltyMotor = clamp(max(this.penaltyMotor * solver.gamma, floor.across), PENALTY_MIN, PENALTY_MAX);
    return !this.broken;
  }

  /** The limit row's stabilized error at slide s (Eq. 18 on its violation only), and its side. */
  private limitRow(s: number, alpha: number): { side: Side; c: number } {
    const side = this.side(s);
    if (side === Side.None) return { side, c: 0 };
    const bound = side === Side.Lower ? this.lower : this.upper;
    const c0 = this.s0 - bound;
    const err = side === Side.Upper ? max(c0, 0) : side === Side.Lower ? min(c0, 0) : c0;
    return { side, c: s - bound - alpha * err };
  }

  /**
   * Where a hard position motor holds the slide: its target, kept inside the limits. Two hard rows pulling the one
   * axis apart meet halfway until the motor reaches its cap: a lift sent 0.4 m past its stop by 40 times its weight
   * went 6.5 mm past it at 10 iterations, and nothing so.
   */
  private heldAt(): number {
    return clamp(this.motorTarget, this.lower, this.upper);
  }

  /** The motor row at slide s: its force before the cap, and its stiffness. */
  private motorRow(s: number): { f: number; k: number } {
    const step = s - this.s0;
    if (!this.motorPosition) return { f: this.penaltyMotor * (step - this.motorSpeed * this.solver.dt) + this.lambdaMotor, k: this.penaltyMotor };
    if (this.motorStiffness === Infinity) return { f: this.penaltyMotor * (s - this.heldAt()) + this.lambdaMotor, k: this.penaltyMotor };
    const c = this.motorDamping / this.solver.dt;
    return { f: this.motorStiffness * (s - this.motorTarget) + c * step, k: this.motorStiffness + c };
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    if (this.broken) return;
    const isA = body === this.bodyA;
    const sg = isA ? -1 : 1;
    const at = this.evaluate();
    // The lever arm: from this body's centre to B's anchor, on both ends (n, u and v turn with A)
    sub3(arm, pB, body.positionLin);
    F.fill(0);
    const row = (n: V3, k: number, f: number) => {
      stampRow(sys, n, cross(j, arm, n), sg, k, f);
      addScaled3(F, F, n, f);
    };
    row(dir[1], this.penaltyAcross[0], this.penaltyAcross[0] * (at[0] - alpha * this.C0Across[0]) + this.lambdaAcross[0]);
    row(dir[2], this.penaltyAcross[1], this.penaltyAcross[1] * (at[1] - alpha * this.C0Across[1]) + this.lambdaAcross[1]);
    if (this.limited) {
      const { side, c } = this.limitRow(at[2], alpha);
      const fRaw = this.penaltyLimit * c + this.lambdaLimit;
      const f = clampLimit(side, fRaw);
      if (f === fRaw || this.lambdaLimit !== 0) row(dir[0], this.penaltyLimit, f);
    }
    if (this.motorMaxForce > 0) {
      const { f: fRaw, k } = this.motorRow(at[2]);
      const f = clamp(fRaw, -this.motorMaxForce, this.motorMaxForce);
      // At its cap the motor is a constant force, with no stiffness
      row(dir[0], f === fRaw ? k : 0, f);
    }
    // Diagonally lumped geometric stiffness of the rows' force at the lever arm (Sec. 3.5), as Joint's
    const rf = dot(arm, F);
    for (let k = 0; k < 3; k++) sys.lhsAng[4 * k] += length(set3(ang, arm[0] * F[k] - (k === 0 ? rf : 0), arm[1] * F[k] - (k === 1 ? rf : 0), arm[2] * F[k] - (k === 2 ? rf : 0)));

    // The angle lock, as Joint's: Jacobian +L·I on A, -L·I on B
    this.evaluateAng(ang);
    const L = (isA ? 1 : -1) * this.torqueArm;
    for (let k = 0; k < 3; k++) {
      const f = this.penaltyAng[k] * (ang[k] - alpha * this.C0Ang[k]) + this.lambdaAng[k];
      sys.lhsAng[4 * k] += L * L * this.penaltyAng[k];
      sys.rhsAng[k] += L * f;
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    if (this.broken) return;
    const at = this.evaluate();
    this.position = at[2];
    this.velocity = (at[2] - this.s0) / solver.dt;
    if (solver.vbd) return;

    for (let i = 0; i < 2; i++) {
      const c = at[i] - alpha * this.C0Across[i];
      this.lambdaAcross[i] += this.penaltyAcross[i] * c;
      this.penaltyAcross[i] = min(this.penaltyAcross[i] + Math.abs(c) * solver.betaLin, PENALTY_MAX);
    }
    this.evaluateAng(ang);
    for (let i = 0; i < 3; i++) {
      const c = ang[i] - alpha * this.C0Ang[i];
      this.lambdaAng[i] += this.penaltyAng[i] * c;
      this.penaltyAng[i] = min(this.penaltyAng[i] + Math.abs(c) * solver.betaAng, PENALTY_MAX);
    }
    // Free axis: the limit (Eq. 11 clamped to its side; ramped only while acting) and the motor
    if (this.limited) {
      const { side, c } = this.limitRow(at[2], alpha);
      this.lambdaLimit = clampLimit(side, this.penaltyLimit * c + this.lambdaLimit);
      if (this.lambdaLimit !== 0 || side === Side.Locked) this.penaltyLimit = min(this.penaltyLimit + Math.abs(c) * solver.betaLin, PENALTY_MAX);
    }
    if (this.motorMaxForce > 0 && !(this.motorPosition && this.motorStiffness !== Infinity)) {
      const cap = this.motorMaxForce;
      const c = this.motorPosition ? at[2] - this.heldAt() : at[2] - this.s0 - this.motorSpeed * solver.dt;
      this.lambdaMotor = clamp(this.penaltyMotor * c + this.lambdaMotor, -cap, cap);
      if (this.lambdaMotor > -cap && this.lambdaMotor < cap) this.penaltyMotor = min(this.penaltyMotor + Math.abs(c) * solver.betaLin, PENALTY_MAX);
    }

    // Fracture: on the angle lock's force, with fractureLinear the across rows' too
    const limit2 = this.fracture * this.fracture;
    if (lengthSq(this.lambdaAng) > limit2 || (this.fractureLinear && lengthSq(this.lambdaAcross) > limit2)) {
      for (const lane of [this.penaltyAcross, this.lambdaAcross, this.penaltyAng, this.lambdaAng]) lane.set(ORIGIN);
      this.penaltyLimit = this.lambdaLimit = this.penaltyMotor = this.lambdaMotor = 0;
      this.broken = true;
    }
  }

  /** The motor's force on B along the axis (N; + drives the slide up), as of the last dual update. */
  get motorForce(): number {
    if (this.motorMaxForce > 0 && this.motorPosition && this.motorStiffness !== Infinity) {
      return clamp(-this.motorStiffness * (this.position - this.motorTarget) - this.motorDamping * this.velocity, -this.motorMaxForce, this.motorMaxForce);
    }
    return -this.lambdaMotor;
  }

  /** Whether it is at a limit, as of the last dual update: the limit row carries force, or the slide is within 0.1 mm of a bound. */
  get atLimit(): boolean {
    return this.lambdaLimit !== 0 || this.position <= this.lower + AT_LIMIT || this.position >= this.upper - AT_LIMIT;
  }
}

/** One row with gradient sg·(n, ja), stiffness k and force f, on one body. */
function stampRow(sys: BodySystem, n: V3, ja: V3, sg: number, k: number, f: number): void {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      sys.lhsLin[r * 3 + c] += n[r] * n[c] * k;
      sys.lhsAng[r * 3 + c] += ja[r] * ja[c] * k;
      sys.lhsCross[r * 3 + c] += ja[r] * n[c] * k;
    }
  }
  addScaled3(sys.rhsLin, sys.rhsLin, n, sg * f);
  addScaled3(sys.rhsAng, sys.rhsAng, ja, sg * f);
}
