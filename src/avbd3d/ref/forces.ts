// Joint, Spring and IgnoreCollision, ported from avbd-demo3d (joint.cpp, spring.cpp, solver.h).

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
  div3,
  length,
  lengthSq,
  mat3,
  min,
  mul,
  mulv,
  neg3,
  outer,
  qangle,
  qmul,
  qnormalize,
  qsub,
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
const qRest = quat();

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
const lamHeld = vec3(); // Joint.updateDual's λ_ang before the update (Solver.holdYield)
const pA = vec3();
const pB = vec3();

/** geometricStiffnessBallSocket(k, v): -v[k]·I with v added to column k. */
function geometricStiffnessBallSocket(out: M3, k: number, v: V3): M3 {
  diagonal(out, -v[k], -v[k], -v[k]);
  out[k] += v[0];
  out[3 + k] += v[1];
  out[6 + k] += v[2];
  return out;
}

const componentMin = (out: V3, a: V3, b: number): V3 => set3(out, min(a[0], b), min(a[1], b), min(a[2], b));

/**
 * Ball-socket joint (linear rows) plus an angle lock (angular rows), with optional fracture
 * on the angular force. Stiffness Infinity makes a row hard (dual variable + stabilization);
 * a finite stiffness makes it a spring; 0 disables it. When bodyA is null, rA is a world point.
 *
 * Two extensions the demo does not have, both opt-in (`rest` null and `yield` Infinity are the
 * demo's joint to the bit, wherever the bodies' quaternions share a hemisphere: see evaluateAng):
 * the angle lock can hold a relative rotation other than none (`rest`), and a hard one can give
 * under load and keep the bend (`yield`).
 */
export class Joint extends Force {
  readonly rA: V3;
  readonly rB: V3;
  readonly C0Lin = vec3();
  readonly C0Ang = vec3();
  readonly penaltyLin = vec3();
  readonly penaltyAng = vec3();
  readonly lambdaLin = vec3();
  readonly lambdaAng = vec3();
  stiffnessLin: number;
  stiffnessAng: number;
  fracture: number;
  torqueArm: number;
  broken = false;
  /**
   * Whether `fracture` also limits the linear force |λ_lin|, not just the angular one (the demo
   * breaks on the angular force alone: with a rigid angle lock, the torque; this is the GPU
   * solver's negative threshold, GpuSolver3D.appendJoints `linear`).
   */
  fractureLinear = false;
  /**
   * Opt-in (STE-3338, 2026-12-04; not in the demo): a pull threshold of its own (N): the joint also
   * breaks once |λ_lin|, the force holding its anchors together, passes it, apart from `fracture`
   * (then the angular force's alone). With `yield` it lets a joint bend at a torque, tear after
   * bending (`breakBend`) and tear on a pull, each in its own unit (`fractureLinear` would put the
   * pull on `fracture`, which the yield's torque would then break at). GpuSolver3D.appendJoints
   * `breakPull` writes the same (./gpu/wgsl-joint-pull.ts). Infinity: none.
   */
  fracturePull = Infinity;
  /**
   * The relative rotation the angle lock holds, B's orientation in A's frame (x, y, z, w):
   * rotB = rotA·rest. null: the identity, rotA = rotB, as in the demo. Set it before the
   * first step, or take it from the bodies as they are (holdCurrentRotation).
   */
  rest: Quat | null = null;
  /**
   * Past this angular force, |λ_ang| (as for `fracture`) on a hard angle lock, the joint yields:
   * in the dual update its rest turns to where the bodies are and λ_ang is cut back to this
   * length, so it carries no more than this and keeps the bend. Fracture still applies above it.
   * Infinity: it never yields.
   */
  yield = Infinity;
  /**
   * The rest the joint was made with, which `bend` is measured from: a yield moves `rest` away
   * from it. null: the rest the joint holds when it first yields (set then), so a joint that has
   * not yielded has not bent. A scene that makes a joint already bent sets `rest` to the bent
   * turn and this to the straight one.
   */
  restStart: Quat | null = null;
  /**
   * Past this bend (rad, see `bend`) a plastic joint breaks, in the dual update of the iteration
   * it yields in: the way a sustained overload tears it, since yielding cuts its force back
   * before the fracture test sees more than a sudden jump. Infinity: it never breaks on its bend.
   */
  breakBend = Infinity;
  /** Whether its angle lock has yielded in this step (Solver.holdYield); cleared by `initialize`. */
  private yieldedThisStep = false;

  /**
   * `initialPenalty` (opt-in, STE-3664, 2026-12-04; default 0, the demo's joint): the penalty (N/m) its
   * linear rows hold as made, from 0 to PENALTY_MAX. The first step's warm start then starts them at
   * γ times it instead of PENALTY_MIN, after which they decay and ramp as any penalty. A hard joint
   * made with its bodies at rest otherwise starts slack (1 N/m) and lets a hanging load fall for a few
   * steps before its ramp (β|C| an iteration) catches it (docs/FINDINGS.md 2026-12-04, STE-3664).
   * GpuSolver3D.appendJoints `initialPenalty` writes the same.
   */
  constructor(
    solver: Solver,
    bodyA: Rigid | null,
    bodyB: Rigid,
    rA: ArrayLike<number>,
    rB: ArrayLike<number>,
    stiffnessLin = Infinity,
    stiffnessAng = 0,
    fracture = Infinity,
    initialPenalty = 0,
  ) {
    // Checked before super() registers the joint with the solver and its bodies
    if (!(initialPenalty >= 0 && initialPenalty <= PENALTY_MAX)) throw new RangeError(`Joint: initialPenalty is a penalty from 0 to ${PENALTY_MAX} (N/m), not ${initialPenalty}`);
    super(solver, bodyA, bodyB);
    this.penaltyLin.fill(initialPenalty);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    this.stiffnessLin = stiffnessLin;
    this.stiffnessAng = stiffnessAng;
    this.fracture = fracture;
    const s = bodyA ? bodyA.size : [0, 0, 0];
    this.torqueArm = lengthSq([s[0] + bodyB.size[0], s[1] + bodyB.size[1], s[2] + bodyB.size[2]]);
  }

  /** Linear constraint: anchor A minus anchor B, in world space. */
  evaluateLin(out: V3): V3 {
    const { bodyA, bodyB } = this;
    if (bodyA) transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    else pA.set(this.rA);
    return sub3(out, pA, transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB));
  }

  /**
   * Angular constraint: relative rotation vector, scaled by torqueArm to length units: the turn
   * from rotB to the rotation B should have, rotA (no rest, the demo's lock) or rotA·rest. It is
   * taken the short way round: q and −q are one rotation, and when rotB and the one it should have
   * are in opposite hemispheres (opposite signs, or a turn of more than 180°) the demo's vector
   * is the long way, which pushes the bodies further apart (the GPU solver always takes the short
   * way). Where they share a hemisphere, as the demo's bodies do, this is the demo's lock to the bit.
   */
  evaluateAng(out: V3): V3 {
    const rotA = this.bodyA ? this.bodyA.positionAng : IDENTITY;
    const rotB = this.bodyB.positionAng;
    const target = this.rest ? qmul(qRest, rotA, this.rest) : rotA;
    qsub(out, target, rotB);
    if (target[0] * rotB[0] + target[1] * rotB[1] + target[2] * rotB[2] + target[3] * rotB[3] < 0) neg3(out, out);
    return scale3(out, out, this.torqueArm);
  }

  /** Hold the bodies' rotations as they are now: rest = rotA⁻¹·rotB (what a yield does). */
  holdCurrentRotation(): void {
    const rotA = this.bodyA ? this.bodyA.positionAng : IDENTITY;
    qnormalize(qRest, qmul(qRest, conjugate(qRest, rotA), this.bodyB.positionAng));
    (this.rest ??= quat()).set(qRest);
  }

  /** How far the joint has bent (rad, 0 to π): the turn from the rest it started with to the one it holds. */
  get bend(): number {
    return this.restStart ? qangle(this.restStart, this.rest ?? IDENTITY) : 0;
  }

  initialize(): boolean {
    const { solver } = this;
    // C(x-) at the start of the step
    this.evaluateLin(this.C0Lin);
    this.evaluateAng(this.C0Ang);
    this.yieldedThisStep = false;

    // VBD comparison mode: hard rows become springs of vbdStiffness, with no dual variable
    if (solver.vbd) {
      this.lambdaLin.fill(0);
      this.lambdaAng.fill(0);
      this.penaltyLin.fill(min(this.stiffnessLin, solver.vbdStiffness));
      this.penaltyAng.fill(min(this.stiffnessAng, solver.vbdStiffness));
      return !this.broken;
    }

    // Warm-start the dual variables and penalty parameters (Eq. 19), clamped to material stiffness
    for (let i = 0; i < 3; i++) {
      this.lambdaLin[i] = this.lambdaLin[i] * solver.alpha * solver.gamma;
      this.lambdaAng[i] = this.lambdaAng[i] * solver.alpha * solver.gamma;
      this.penaltyLin[i] = clamp(this.penaltyLin[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
      this.penaltyAng[i] = clamp(this.penaltyAng[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
    }
    componentMin(this.penaltyLin, this.penaltyLin, this.stiffnessLin);
    componentMin(this.penaltyAng, this.penaltyAng, this.stiffnessAng);

    return !this.broken;
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    const isA = body === this.bodyA;

    // Linear constraint
    if (lengthSq(this.penaltyLin) > 0) {
      diagonal(K, this.penaltyLin[0], this.penaltyLin[1], this.penaltyLin[2]);
      this.evaluateLin(C);

      // Stabilization
      if (this.stiffnessLin === Infinity) addScaled3(C, C, this.C0Lin, -alpha);

      // Force
      mulv(F, K, C);
      addScaled3(F, F, this.lambdaLin, 1);

      // Jacobians for this body
      const sgn = isA ? 1 : -1;
      diagonal(jLin, sgn, sgn, sgn);
      if (isA) skew(jAng, neg3(r, rotate(r, this.bodyA!.positionAng, this.rA)));
      else skew(jAng, rotate(r, this.bodyB.positionAng, this.rB));

      // Stamp into LHS
      transpose(jLinT, jLin);
      transpose(jAngT, jAng);
      mul(jAngTk, jAngT, K);
      addm(sys.lhsLin, mul(tmp, mul(tmp, jLinT, K), jLin));
      addm(sys.lhsAng, mul(tmp, jAngTk, jAng));
      addm(sys.lhsCross, mul(tmp, jAngTk, jLin));

      // Diagonal approximation of the higher-order (geometric stiffness) terms
      if (isA) rotate(r, this.bodyA!.positionAng, this.rA);
      else neg3(r, rotate(r, this.bodyB.positionAng, this.rB));
      scalem(H, geometricStiffnessBallSocket(gs, 0, r), F[0]);
      addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 1, r), F[1]));
      addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 2, r), F[2]));
      addm(sys.lhsAng, diagonalize(tmp, H));

      // Stamp into RHS
      addScaled3(sys.rhsLin, sys.rhsLin, mulv(r, jLinT, F), 1);
      addScaled3(sys.rhsAng, sys.rhsAng, mulv(r, jAngT, F), 1);
    }

    // Angular constraint
    if (lengthSq(this.penaltyAng) > 0) {
      diagonal(K, this.penaltyAng[0], this.penaltyAng[1], this.penaltyAng[2]);
      this.evaluateAng(C);

      if (this.stiffnessAng === Infinity) addScaled3(C, C, this.C0Ang, -alpha);

      mulv(F, K, C);
      addScaled3(F, F, this.lambdaAng, 1);

      const s = (isA ? 1 : -1) * this.torqueArm;
      diagonal(jAng, s, s, s);
      transpose(jAngT, jAng);
      addm(sys.lhsAng, mul(tmp, mul(tmp, jAngT, K), jAng));
      addScaled3(sys.rhsAng, sys.rhsAng, mulv(r, jAngT, F), 1);
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    if (solver.vbd) return; // VBD comparison mode: no dual variable, no ramp

    // Linear constraint
    if (lengthSq(this.penaltyLin) > 0) {
      diagonal(K, this.penaltyLin[0], this.penaltyLin[1], this.penaltyLin[2]);
      this.evaluateLin(C);
      if (this.stiffnessLin === Infinity) {
        addScaled3(C, C, this.C0Lin, -alpha);
        mulv(F, K, C);
        addScaled3(this.lambdaLin, F, this.lambdaLin, 1);
      }
      // Ramp the penalty, clamped to material stiffness (Eq. 16)
      addScaled3(this.penaltyLin, this.penaltyLin, abs3(r, C), solver.betaLin);
      componentMin(this.penaltyLin, this.penaltyLin, min(this.stiffnessLin, PENALTY_MAX));
    }

    // Angular constraint
    let yielded = false;
    if (lengthSq(this.penaltyAng) > 0) {
      diagonal(K, this.penaltyAng[0], this.penaltyAng[1], this.penaltyAng[2]);
      this.evaluateAng(C);
      if (this.stiffnessAng === Infinity) {
        addScaled3(C, C, this.C0Ang, -alpha);
        mulv(F, K, C);
        const held = solver.holdYield && this.yieldedThisStep;
        if (held) set3(lamHeld, this.lambdaAng[0], this.lambdaAng[1], this.lambdaAng[2]); // the direction it yielded in
        addScaled3(this.lambdaAng, F, this.lambdaAng, 1);
        // Yield (not in the demo): past `yield` but short of fracture, the bend becomes the new
        // rest (its error and the step's reference error with it) and the force is cut back
        const force2 = lengthSq(this.lambdaAng);
        // Hardening (Solver.hardening): the yield at the bend held before this update, and after a move the yield
        // at the bend the joint then holds
        const hard = solver.hardening > 0 && this.yield < Infinity;
        const yieldNow = hard ? this.yield * (1 + solver.hardening * this.bend) : this.yield;
        if (force2 > yieldNow * yieldNow && force2 <= this.fracture * this.fracture) {
          this.restStart ??= this.rest ? Float64Array.from(this.rest) : quat();
          this.holdCurrentRotation();
          this.C0Ang.fill(0);
          scale3(this.lambdaAng, this.lambdaAng, (hard ? this.yield * (1 + solver.hardening * this.bend) : this.yield) / Math.sqrt(force2));
          yielded = true;
        } else if (held && force2 <= this.fracture * this.fracture && lengthSq(lamHeld) > 0) {
          // Hold yield: having yielded in this step, it does not unload behind the rest it moved: the rest
          // follows the bodies and the force stays at the yield
          this.holdCurrentRotation();
          this.C0Ang.fill(0);
          scale3(this.lambdaAng, lamHeld, (hard ? this.yield * (1 + solver.hardening * this.bend) : this.yield) / Math.sqrt(lengthSq(lamHeld)));
          yielded = true;
        }
        if (yielded) this.yieldedThisStep = true;
      }
      // (A yielding row's penalty stays where it is: its force is at its bound, as a clamped one's)
      if (!yielded) {
        addScaled3(this.penaltyAng, this.penaltyAng, abs3(r, C), solver.betaAng);
        componentMin(this.penaltyAng, this.penaltyAng, min(this.stiffnessAng, PENALTY_MAX));
      }
    }

    // Fracture, or a joint that gave and has bent past its limit
    if (
      lengthSq(this.lambdaAng) > this.fracture * this.fracture ||
      (this.fractureLinear && lengthSq(this.lambdaLin) > this.fracture * this.fracture) ||
      lengthSq(this.lambdaLin) > this.fracturePull * this.fracturePull ||
      (yielded && this.bend > this.breakBend)
    ) {
      this.penaltyLin.fill(0);
      this.penaltyAng.fill(0);
      this.lambdaLin.fill(0);
      this.lambdaAng.fill(0);
      this.broken = true;
    }
  }
}

/** Standard spring between two anchors; rest < 0 takes the current distance. */
export class Spring extends Force {
  readonly rA: V3;
  readonly rB: V3;
  rest: number;
  stiffness: number;

  constructor(solver: Solver, bodyA: Rigid, bodyB: Rigid, rA: ArrayLike<number>, rB: ArrayLike<number>, stiffness: number, rest = -1) {
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    this.stiffness = stiffness;
    this.rest = rest;
    if (this.rest < 0) {
      transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
      transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB);
      this.rest = length(sub3(C, pA, pB));
    }
  }

  initialize(): boolean {
    return true;
  }

  updatePrimal(body: Rigid, _alpha: number, sys: BodySystem): void {
    const bodyA = this.bodyA!;
    const bodyB = this.bodyB;
    transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB);
    const d = sub3(C, pA, pB);
    const dLen = length(d);
    if (dLen <= 1.0e-6) return;

    const n = div3(F, d, dLen);
    const c = dLen - this.rest;
    const f = this.stiffness * c;

    const jl = pA;
    const ja = pB;
    if (body === bodyA) {
      rotate(r, bodyA.positionAng, this.rA);
      jl.set(n);
      cross(ja, r, n);
    } else {
      rotate(r, bodyB.positionAng, this.rB);
      neg3(jl, n);
      neg3(ja, cross(ja, r, n));
    }

    addm(sys.lhsLin, scalem(tmp, outer(tmp, jl, jl), this.stiffness));
    addm(sys.lhsAng, scalem(tmp, outer(tmp, ja, ja), this.stiffness));
    addm(sys.lhsCross, scalem(tmp, outer(tmp, ja, jl), this.stiffness));
    addScaled3(sys.rhsLin, sys.rhsLin, scale3(r, jl, f), 1);
    addScaled3(sys.rhsAng, sys.rhsAng, scale3(r, ja, f), 1);
  }

  updateDual(): void {}
}

/**
 * A distance element's strain-limit ramp, as a multiple of β (Eq. 12): the limit row ramps 100 times
 * faster than a finite element (measured: at 10 sheets stretched up to twice as far, and 1000 stretched
 * the 4 m curtain more at 20 iterations; docs/CLOTH_DESIGN.md "D3-2 progress"). The GPU variant reads it here.
 */
export const LIMIT_RAMP = 100;

/**
 * Distance element, not in the demo: one row, C = |pA − pB| − rest, between two blocks, each a
 * particle or a rigid body (anchors rA, rB in the body frame; 0 on a particle). When bodyA is
 * null, rA is a world point. Stiffness Infinity (or null) makes the row hard: a multiplier λ
 * (Eq. 11) with a penalty that ramps (Eq. 12), stabilization (Eq. 18) and warm start (Eq. 19), as a
 * hard joint row. A finite stiffness ramps the penalty up to that stiffness and keeps no λ
 * (Eq. 16), unlike `Spring`, the demo's, which applies its full stiffness at once. 0 disables it.
 * rest < 0 takes the current distance.
 *
 * Opt-in strain limit (`limit` ε > 0; STE-3653, D3-2, docs/CLOTH_DESIGN.md §1.2 E): a second,
 * one-sided row on the same Jacobian, C = |pA − pB| − (1 + ε)·rest, that only pulls: its force k_l·C
 * acts while C > 0 and is skipped (adding nothing to either side) while it is not. It keeps no
 * multiplier: its penalty is warm-started as any (Eq. 19), from PENALTY_MIN, and ramps (Eq. 12) at
 * LIMIT_RAMP·β, only while the row acts, up to PENALTY_MAX. A hard row (λ, with or without Eq. 18's
 * stabilization) was measured first: unstabilized it diverged at 10 iterations, stabilized it barely
 * limited (docs/CLOTH_DESIGN.md "D3-2 progress"). A hard element ignores its limit (it already holds
 * its length). Default 0: none, and every result is what it was without the field. Not in the VBD
 * comparison mode.
 *
 * Opt-in Rayleigh damping (`damping` β in seconds > 0; STE-3653, D3-6, docs/CLOTH_DESIGN.md §1.4):
 * stiffness-proportional damping of the stretch rate, the force −β k (n·(v_A − v_B)) n with v the
 * displacement over the step / dt, k the material stiffness. Each end stamps (β/dt) k n nᵀ and
 * (β/dt) k n (n·(Δx_A − Δx_B)) (Δx = x − x⁻) with its sign, and its force's magnitude joins the
 * geometric stiffness's (the force turns with n as the element's does; without it a stiff damped row
 * overshot and gained energy: docs/CLOTH_DESIGN.md "D3-6 progress note"). It acts on the ends' positions only (a
 * rigid end's turn is left out: the World gives damping to particles and world points only), on a
 * finite stiffness only (a hard row already holds its length), and not in the VBD comparison mode.
 * Default 0: none, and every result is what it was without the field.
 */
export class DistanceConstraint extends Force {
  readonly rA: V3;
  readonly rB: V3;
  rest: number;
  stiffness: number;
  /** Constraint at x-, for stabilization of a hard row. */
  C0 = 0;
  penalty = 0;
  lambda = 0;
  /** Strain limit ε (fraction of rest; 0: none): the limit row holds |pA − pB| ≤ (1 + ε)·rest. */
  limit = 0;
  /** The limit row's penalty. */
  penaltyLimit = 0;
  /** Rayleigh damping β (s; 0: none): the stretch rate's force is β times the material stiffness. */
  damping = 0;

  constructor(
    solver: Solver,
    bodyA: Rigid | null,
    bodyB: Rigid,
    rA: ArrayLike<number>,
    rB: ArrayLike<number>,
    stiffness: number | null = Infinity,
    rest = -1,
  ) {
    super(solver, bodyA, bodyB);
    this.rA = vec3(rA[0], rA[1], rA[2]);
    this.rB = vec3(rB[0], rB[1], rB[2]);
    this.stiffness = stiffness ?? Infinity;
    this.rest = rest < 0 ? this.evaluate() : rest;
  }

  /** |pA − pB|, with the anchors in pA and pB and the separation pA − pB in C (scratch). */
  private evaluate(): number {
    const { bodyA, bodyB } = this;
    if (bodyA) transform(pA, bodyA.positionLin, bodyA.positionAng, this.rA);
    else pA.set(this.rA);
    transform(pB, bodyB.positionLin, bodyB.positionAng, this.rB);
    return length(sub3(C, pA, pB));
  }

  initialize(): boolean {
    const { solver } = this;
    this.C0 = this.evaluate() - this.rest;
    // The limit row's warm start (Eq. 19)
    if (this.limit > 0) this.penaltyLimit = solver.vbd ? 0 : clamp(this.penaltyLimit * solver.gamma, PENALTY_MIN, PENALTY_MAX);

    // VBD comparison mode: a hard row becomes a spring of vbdStiffness, with no dual variable
    if (solver.vbd) {
      this.lambda = 0;
      this.penalty = min(this.stiffness, solver.vbdStiffness);
      return true;
    }

    // Warm-start the dual variable and penalty (Eq. 19), clamped to material stiffness
    this.lambda = this.lambda * solver.alpha * solver.gamma;
    this.penalty = min(clamp(this.penalty * solver.gamma, PENALTY_MIN, PENALTY_MAX), this.stiffness);
    return true;
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    if (this.penalty <= 0) return;
    const dLen = this.evaluate();
    if (dLen <= 1.0e-6) return; // no direction

    // Force (Eq. 9); λ is 0 on a finite-stiffness row
    let c = dLen - this.rest;
    if (this.stiffness === Infinity) c -= alpha * this.C0; // stabilization (Eq. 18)
    const k = this.penalty;
    const f = k * c + this.lambda;
    // The strain limit's force (0 while slack or without a limit)
    const fl = this.limit > 0 ? this.limitForce(dLen) : 0;

    // Jacobians for this body: ±n, and ±(r × n) for its rotation (0 on a particle)
    const isA = body === this.bodyA;
    const sgn = isA ? 1 : -1;
    const n = div3(C, C, dLen);
    if (isA) rotate(r, body.positionAng, this.rA);
    else rotate(r, body.positionAng, this.rB);
    const jl = scale3(pA, n, sgn);
    const ja = scale3(pB, cross(pB, r, n), sgn);

    // Stamp into LHS (Eq. 17) and RHS
    addm(sys.lhsLin, scalem(tmp, outer(tmp, jl, jl), k));
    addm(sys.lhsAng, scalem(tmp, outer(tmp, ja, ja), k));
    addm(sys.lhsCross, scalem(tmp, outer(tmp, ja, jl), k));
    addScaled3(sys.rhsLin, sys.rhsLin, jl, f);
    addScaled3(sys.rhsAng, sys.rhsAng, ja, f);
    // Rayleigh damping: (β/dt) k on the same row, its force fd from the ends' displacement over the step
    let fd = 0;
    if (this.damping > 0 && this.stiffness !== Infinity && !this.solver.vbd) {
      const kd = (this.damping * this.stiffness) / this.solver.dt;
      const { bodyA, bodyB } = this;
      let rate = 0;
      for (let i = 0; i < 3; i++) rate += n[i] * ((bodyA ? bodyA.positionLin[i] - bodyA.initialLin[i] : 0) - (bodyB.positionLin[i] - bodyB.initialLin[i]));
      fd = kd * rate;
      addm(sys.lhsLin, scalem(tmp, outer(tmp, jl, jl), kd));
      addScaled3(sys.rhsLin, sys.rhsLin, jl, fd);
    }
    if (fl > 0) {
      // The limit row: the same Jacobian, its own penalty and force
      const kl = this.penaltyLimit;
      addm(sys.lhsLin, scalem(tmp, outer(tmp, jl, jl), kl));
      addm(sys.lhsAng, scalem(tmp, outer(tmp, ja, ja), kl));
      addm(sys.lhsCross, scalem(tmp, outer(tmp, ja, jl), kl));
      addScaled3(sys.rhsLin, sys.rhsLin, jl, fl);
      addScaled3(sys.rhsAng, sys.rhsAng, ja, fl);
    }

    // Geometric stiffness (Sec. 3.5): f times the second derivative of C, replaced by the diagonal
    // of its column norms. With P = (I − n nᵀ)/|d| and S = skew(r), the blocks are P (linear),
    // SᵀP (angular rows, linear columns) and SᵀPS + Σ_k n_k ∂²p_k/∂θ² (angular), the last as the
    // joint's, with r negated on B; only P is nonzero on a particle.
    outer(H, n, n);
    diagonal(K, 1, 1, 1);
    scalem(K, addm(K, scalem(H, H, -1)), 1 / dLen);
    skew(jAng, r);
    transpose(jAngT, jAng);
    mul(jAngTk, jAngT, K);
    mul(H, jAngTk, jAng);
    if (!isA) neg3(r, r);
    addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 0, r), n[0]));
    addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 1, r), n[1]));
    addm(H, scalem(gs, geometricStiffnessBallSocket(gs, 2, r), n[2]));
    // Both rows share the direction, so their geometric terms add (fl is 0 without an active limit);
    // so does the damping force's, which turns with n as the element's does (none without damping)
    const af = fd !== 0 ? Math.abs(f) + fl + Math.abs(fd) : Math.abs(f) + fl;
    for (let i = 0; i < 3; i++) {
      sys.lhsLin[i * 4] += af * Math.sqrt(colSq(K, i) + colSq(jAngTk, i));
      sys.lhsAng[i * 4] += af * Math.sqrt(rowSq(jAngTk, i) + colSq(H, i));
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    if (solver.vbd || this.penalty <= 0) return; // VBD comparison mode: no dual variable, no ramp

    const len = this.evaluate();
    let c = len - this.rest;
    if (this.stiffness === Infinity) {
      c -= alpha * this.C0;
      this.lambda = this.penalty * c + this.lambda; // Eq. 11
    }
    // Ramp the penalty (Eq. 12), clamped to material stiffness (Eq. 16)
    this.penalty = min(this.penalty + solver.betaLin * Math.abs(c), min(this.stiffness, PENALTY_MAX));

    // The limit row ramps (Eq. 12, LIMIT_RAMP·β) only while it pulls
    if (this.limit > 0 && this.stiffness !== Infinity) {
      const cl = len - this.limitLength;
      if (cl > 0) this.penaltyLimit = min(this.penaltyLimit + LIMIT_RAMP * solver.betaLin * cl, PENALTY_MAX);
    }
  }

  /** The length the strain limit holds the anchors within: (1 + ε)·rest. */
  get limitLength(): number {
    return this.rest * (1 + this.limit);
  }

  /** The limit row's force at separation `len`: 0 while it would not pull, and on a hard element. */
  private limitForce(len: number): number {
    if (this.stiffness === Infinity) return 0;
    const f = this.penaltyLimit * (len - this.limitLength);
    return f > 0 ? f : 0;
  }
}

const colSq = (m: M3, c: number): number => m[c] * m[c] + m[3 + c] * m[3 + c] + m[6 + c] * m[6 + c];
const rowSq = (m: M3, i: number): number => m[i * 3] * m[i * 3] + m[i * 3 + 1] * m[i * 3 + 1] + m[i * 3 + 2] * m[i * 3 + 2];

/** No physical effect; stops the broadphase creating a contact manifold for the pair. */
export class IgnoreCollision extends Force {
  initialize(): boolean {
    return true;
  }
  updatePrimal(): void {}
  updateDual(): void {}
}
