// Contact manifold between two boxes with up to eight frictional contacts, ported from
// avbd-demo3d manifold.cpp. Each contact has three rows (normal, two tangents) evaluated in
// the manifold basis, with Taylor-expanded constraints (Sec. 4) and a friction cone.

import { COLLISION_MARGIN, Force, PENALTY_MAX, PENALTY_MIN, SLIDING_CONE_FRACTION, STICK_FORCE_FRACTION, STICK_THRESH, type BodySystem, type Rigid } from './body.ts';
import { isCapsule } from './capsule.ts';
import { collide } from './collide.ts';
import { combineFriction } from './friction-combine.ts';
import { childCount, childFriction, childRolls, childSphere, collideChildren, isCompound } from './compound.ts';
import {
  addm,
  addScaled3,
  clamp,
  cross,
  diagonal,
  mat3,
  min,
  mul,
  mulv,
  negm,
  qsub,
  rotate,
  scale3,
  sub3,
  transform,
  transpose,
  vec3,
  type M3,
  type V3,
} from './math.ts';
import type { Solver } from './solver.ts';

export interface Contact {
  feature: number;
  /** Contact offsets in each body's local frame. */
  rA: V3;
  rB: V3;
  /** Constraint at x- (normal, tangent1, tangent2), including the collision margin. */
  C0: V3;
  penalty: V3;
  lambda: V3;
  stick: boolean;
  /** The rows' penalty cap with Solver.contactPenaltyMass (not in the demo); absent otherwise. */
  cap?: number;
  /**
   * Solver.carryRoundSlip (not in the demo), a round pair's contact only: its tangential slip so far (rows 1 and 2,
   * row 0 unused), C_t + α·C0_t from its last dual; carried into the next step's C0 while it sticks. Absent otherwise.
   */
  slip?: V3;
}

// Scratch shared by the (single-threaded) primal/dual updates
/** Release sliding anchors (Solver.releaseSlidingAnchors): the last tangential force at the cone, not zero. */
function slidingAtCone(lambda: V3, friction: number): boolean {
  const t = Math.sqrt(lambda[1] * lambda[1] + lambda[2] * lambda[2]);
  return t > 0 && t >= SLIDING_CONE_FRACTION * friction * Math.abs(lambda[0]);
}

/**
 * Stick by force (Solver.stickByForce): the normal pushing and the tangential force under STICK_FORCE_FRACTION of the
 * cone. Strictly under, so a frictionless contact (a cone of zero width) never sticks.
 */
function heldByForce(lambda: V3, friction: number): boolean {
  return lambda[0] < 0 && Math.sqrt(lambda[1] * lambda[1] + lambda[2] * lambda[2]) < STICK_FORCE_FRACTION * friction * Math.abs(lambda[0]);
}

const dqALin = vec3();
const dqAAng = vec3();
const dqBLin = vec3();
const dqBAng = vec3();
const rAWorld = vec3();
const rBWorld = vec3();
const jBLin = mat3();
const jAAng = mat3();
const jBAng = mat3();
const K = mat3();
const jLinT = mat3();
const jAngT = mat3();
const jAngTk = mat3();
const tmp = mat3();
const C = vec3();
const F = vec3();
const v = vec3();
const row = vec3();
const xA = vec3();
const xB = vec3();
// Friction magnitude before the cone clamp, and the cone bound, from the last evaluate()
let frictionScale = 0;
let bounds = 0;

/** Rows cross(r, lin row k). */
function angularJacobian(out: M3, r: V3, lin: M3): M3 {
  for (let k = 0; k < 3; k++) {
    row[0] = lin[k * 3];
    row[1] = lin[k * 3 + 1];
    row[2] = lin[k * 3 + 2];
    cross(row, r, row);
    out[k * 3] = row[0];
    out[k * 3 + 1] = row[1];
    out[k * 3 + 2] = row[2];
  }
  return out;
}

export class Manifold extends Force {
  contacts: Contact[] = [];
  /** Rows: normal (pointing from B to A), then the two tangents. */
  readonly basis = mat3();
  friction = 0;
  /**
   * A pair with a capsule (./capsule.ts, not in the demo): lever arms at the step-start rotation and no
   * kept anchors, as the GPU does for sphere and capsule contacts. False for every pair of the demo's.
   */
  private rolling = false;
  /** A pair with a sensor (body.ts `sensor`, not in the demo): contacts found, no force. False for every pair of the demo's. */
  private sensor = false;

  /**
   * Compound pairs (./compound.ts, not in the demo): the child of each body this manifold is between, -1 for a
   * whole body. Both -1 for every pair of the demo's.
   */
  readonly childA: number;
  readonly childB: number;

  constructor(solver: Solver, bodyA: Rigid, bodyB: Rigid, childA = -1, childB = -1) {
    super(solver, bodyA, bodyB);
    this.childA = childA;
    this.childB = childB;
  }

  get numContacts(): number {
    return this.contacts.length;
  }

  initialize(): boolean {
    const bodyA = this.bodyA!;
    const bodyB = this.bodyB;
    const { solver } = this;
    // A compound's child pair (./compound.ts): the children's friction and shapes, and their contacts alone
    const children = this.childA >= 0 || this.childB >= 0;
    // Opt-in (Solver.frictionCombine, STE-3288): 'geometric', the default, is the ported Math.sqrt(a * b)
    this.friction = children ? combineFriction(solver.frictionCombine, childFriction(bodyA, this.childA), childFriction(bodyB, this.childB)) : combineFriction(solver.frictionCombine, bodyA.friction, bodyB.friction);
    this.rolling = children ? childRolls(bodyA, this.childA) || childRolls(bodyB, this.childB) : isCapsule(bodyA) || isCapsule(bodyB);
    this.sensor = bodyA.sensor || bodyB.sensor;
    const keep = !this.rolling;

    // New contacts; carry over state from the previous step by matching feature keys
    const old = this.contacts;
    this.contacts = (children ? collideChildren(bodyA, this.childA, bodyB, this.childB, this.basis) : collide(bodyA, bodyB, this.basis)).map((c) => {
      const prev = old.find((o) => o.feature === c.feature);
      if (!prev) return { feature: c.feature, rA: c.rA, rB: c.rB, C0: vec3(), penalty: vec3(), lambda: vec3(), stick: false };
      // Opt-in (Solver.releaseSlidingAnchors): a contact whose last tangential force was at the cone was sliding
      const stick = prev.stick && !(solver.releaseSlidingAnchors && slidingAtCone(prev.lambda, this.friction));
      // Keep the old anchors only while static friction held them in place
      const next: Contact = {
        feature: c.feature,
        rA: stick && keep ? prev.rA : c.rA,
        rB: stick && keep ? prev.rB : c.rB,
        C0: vec3(),
        penalty: prev.penalty.slice(),
        lambda: prev.lambda.slice(),
        stick,
      };
      // Opt-in (Solver.carryRoundSlip): a round pair that sticks carries its slip so far, its anchors fresh
      if (solver.carryRoundSlip && this.rolling && stick && prev.slip) next.slip = prev.slip;
      return next;
    });

    for (const c of this.contacts) {
      // Error at x-
      transform(xA, bodyA.positionLin, bodyA.positionAng, c.rA);
      transform(xB, bodyB.positionLin, bodyB.positionAng, c.rB);
      mulv(c.C0, this.basis, sub3(v, xA, xB));
      c.C0[0] += COLLISION_MARGIN;
      // Opt-in (Solver.carryRoundSlip): the tangential error is the slip carried over, not the fresh anchors' gap
      if (c.slip) {
        c.C0[1] = c.slip[1];
        c.C0[2] = c.slip[2];
      }

      // A sensor pair carries no force (as the GPU's sensor preparation): no λ, no penalty, no stick
      if (this.sensor) {
        c.lambda.fill(0);
        c.penalty.fill(0);
        c.stick = false;
        continue;
      }

      // VBD comparison mode: hard rows become springs of vbdStiffness, with no dual variable
      if (solver.vbd) {
        c.lambda.fill(0);
        c.penalty.fill(solver.vbdStiffness);
        continue;
      }

      // Warm-start the dual variables and penalty parameters (Eq. 19)
      for (let i = 0; i < 3; i++) {
        c.lambda[i] = c.lambda[i] * solver.alpha * solver.gamma;
        c.penalty[i] = clamp(c.penalty[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
      }
      // Opt-in (Solver.contactPenaltyMass): each row's penalty at most κ times its effective mass over dt²
      if (solver.contactPenaltyMass !== null) {
        const light = Math.min(bodyA.mass > 0 ? bodyA.mass : Infinity, bodyB.mass > 0 ? bodyB.mass : Infinity);
        c.cap = clamp((solver.contactPenaltyMass * light) / (solver.dt * solver.dt), PENALTY_MIN, PENALTY_MAX);
        for (let i = 0; i < 3; i++) c.penalty[i] = min(c.penalty[i], c.cap);
      }
    }

    return this.contacts.length > 0;
  }

  /**
   * Evaluate contact `c`: Jacobians into the scratch matrices, constraint into C and the
   * cone-clamped force into F, and the friction magnitude and bound into frictionScale/bounds.
   */
  private evaluate(c: Contact, alpha: number): void {
    const bodyA = this.bodyA!;
    const bodyB = this.bodyB;
    const basis = this.basis;
    // Opt-in (Solver.stepStartArms): every contact's arms at the step-start rotation, as a rolling pair's
    const start = this.rolling || this.solver.stepStartArms;
    rotate(rAWorld, start ? bodyA.initialAng : bodyA.positionAng, c.rA);
    rotate(rBWorld, start ? bodyB.initialAng : bodyB.positionAng, c.rB);

    // Taylor series approximation of C(x) (Sec. 4)
    negm(jBLin, basis);
    angularJacobian(jAAng, rAWorld, basis);
    angularJacobian(jBAng, rBWorld, jBLin);

    diagonal(K, c.penalty[0], c.penalty[1], c.penalty[2]);
    scale3(C, c.C0, 1 - alpha);
    // Opt-in (Solver.deepAlpha): the depth past deepDepth corrected at deepAlpha's rate
    const { deepAlpha, deepDepth, depenetrationSpeed } = this.solver;
    if (deepAlpha !== null && !this.solver.vbd && c.C0[0] < -deepDepth) C[0] = -deepDepth * (1 - alpha) + (c.C0[0] + deepDepth) * (1 - deepAlpha);
    // Opt-in (Solver.depenetrationSpeed): the correction asked of the normal row this step, at most that speed's
    if (depenetrationSpeed > 0) C[0] = Math.max(C[0], -depenetrationSpeed * this.solver.dt);
    addScaled3(C, C, mulv(v, basis, dqALin), 1);
    addScaled3(C, C, mulv(v, jBLin, dqBLin), 1);
    addScaled3(C, C, mulv(v, jAAng, dqAAng), 1);
    addScaled3(C, C, mulv(v, jBAng, dqBAng), 1);

    // Force, with the normal clamped to push only and friction clamped to the cone
    mulv(F, K, C);
    addScaled3(F, F, c.lambda, 1);
    F[0] = min(F[0], 0);
    bounds = Math.abs(F[0]) * this.friction;
    frictionScale = Math.sqrt(F[1] * F[1] + F[2] * F[2]);
    if (frictionScale > bounds && frictionScale > 0) {
      F[1] *= bounds / frictionScale;
      F[2] *= bounds / frictionScale;
    }
  }

  private computeDisplacements(): void {
    const bodyA = this.bodyA!;
    const bodyB = this.bodyB;
    sub3(dqALin, bodyA.positionLin, bodyA.initialLin);
    qsub(dqAAng, bodyA.positionAng, bodyA.initialAng);
    sub3(dqBLin, bodyB.positionLin, bodyB.initialLin);
    qsub(dqBAng, bodyB.positionAng, bodyB.initialAng);
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    if (this.sensor) return;
    this.computeDisplacements();
    const isA = body === this.bodyA;
    for (const c of this.contacts) {
      this.evaluate(c, alpha);

      const jLin = isA ? this.basis : jBLin;
      const jAng = isA ? jAAng : jBAng;

      // Stamp into LHS
      transpose(jLinT, jLin);
      transpose(jAngT, jAng);
      mul(jAngTk, jAngT, K);
      addm(sys.lhsLin, mul(tmp, mul(tmp, jLinT, K), jLin));
      addm(sys.lhsAng, mul(tmp, jAngTk, jAng));
      addm(sys.lhsCross, mul(tmp, jAngTk, jLin));

      // Stamp into RHS
      addScaled3(sys.rhsLin, sys.rhsLin, mulv(v, jLinT, F), 1);
      addScaled3(sys.rhsAng, sys.rhsAng, mulv(v, jAngT, F), 1);
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    if (this.sensor) return;
    this.computeDisplacements();
    for (const c of this.contacts) {
      this.evaluate(c, alpha);
      // VBD comparison mode: no dual variable, no ramp; static friction still holds the anchors
      if (solver.vbd) {
        if (frictionScale <= bounds) c.stick = Math.sqrt(C[1] * C[1] + C[2] * C[2]) < STICK_THRESH;
        continue;
      }
      c.lambda.set(F);

      // Ramp the penalty where the force is within its bounds (Eq. 12 and §3.2)
      if (F[0] < 0) c.penalty[0] = min(c.penalty[0] + solver.betaLin * Math.abs(C[0]), PENALTY_MAX);
      if (frictionScale <= bounds) {
        c.penalty[1] = min(c.penalty[1] + solver.betaLin * Math.abs(C[1]), PENALTY_MAX);
        c.penalty[2] = min(c.penalty[2] + solver.betaLin * Math.abs(C[2]), PENALTY_MAX);
        c.stick = Math.sqrt(C[1] * C[1] + C[2] * C[2]) < STICK_THRESH;
      }
      // Opt-in (Solver.stickByForce): stuck while the force is inside the cone (its last iteration's), whatever |C_t| is
      if (solver.stickByForce) c.stick = heldByForce(c.lambda, this.friction);
      // Opt-in (Solver.stickSlipLimit, with stickByForce): not stuck once its anchors are that far apart along the plane
      if (solver.stickByForce && c.stick && solver.stickSlipLimit < Infinity) {
        const s1 = C[1] + alpha * c.C0[1], s2 = C[2] + alpha * c.C0[2];
        if (Math.sqrt(s1 * s1 + s2 * s2) >= solver.stickSlipLimit) c.stick = false;
      }
      // Opt-in (Solver.carryRoundSlip): a round pair's slip so far, as kept anchors would measure it (C0 + J·Δx)
      if (solver.carryRoundSlip && this.rolling) {
        c.slip ??= vec3();
        c.slip[1] = C[1] + alpha * c.C0[1];
        c.slip[2] = C[2] + alpha * c.C0[2];
      }
      if (c.cap !== undefined) for (let i = 0; i < 3; i++) c.penalty[i] = min(c.penalty[i], c.cap);
    }
  }
}

/**
 * The broadphase of a body pair with a compound (./compound.ts; solver.ts calls it only then, after the bodies'
 * bounding spheres touched): a manifold for each child pair whose bounding spheres touch and that has none yet.
 * Nothing when a force other than a manifold (a joint) links the bodies, as constrainedTo keeps jointed bodies apart.
 */
export function compoundManifolds(solver: Solver, bodyA: Rigid, bodyB: Rigid): void {
  const have = new Set<number>();
  for (const f of bodyA.forces) {
    if (!((f.bodyA === bodyA && f.bodyB === bodyB) || (f.bodyA === bodyB && f.bodyB === bodyA))) continue;
    if (!(f instanceof Manifold)) return;
    have.add(f.bodyA === bodyA ? (f.childA + 1) * 32 + f.childB + 1 : (f.childB + 1) * 32 + f.childA + 1);
  }
  const nA = childCount(bodyA);
  const nB = childCount(bodyB);
  for (let i = 0; i < nA; i++) {
    const ca = isCompound(bodyA) ? i : -1;
    const a = childSphere(bodyA, ca);
    for (let j = 0; j < nB; j++) {
      const cb = isCompound(bodyB) ? j : -1;
      if (have.has((ca + 1) * 32 + cb + 1)) continue;
      const b = childSphere(bodyB, cb);
      const dx = a.centre[0] - b.centre[0], dy = a.centre[1] - b.centre[1], dz = a.centre[2] - b.centre[2];
      const r = a.radius + b.radius;
      if (dx * dx + dy * dy + dz * dz <= r * r) new Manifold(solver, bodyA, bodyB, ca, cb);
    }
  }
}
