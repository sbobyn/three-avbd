// Rigid body and force base, ported from avbd-demo3d (solver.h, rigid.cpp, force.cpp).
// As in the 2D port, the C++ intrusive linked lists (head insertion, newest first) become
// arrays in creation order that the solver walks in reverse where order affects the result.

import { length, mat3, quat, vec3, type M3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

export const PENALTY_MIN = 1.0; // Minimum penalty parameter
export const PENALTY_MAX = 10000000000.0; // Maximum penalty parameter
export const COLLISION_MARGIN = 0.01; // Margin to avoid flickering contacts
export const STICK_THRESH = 0.00001; // Position threshold for sticking contacts (static friction)
/**
 * Release sliding anchors (Solver.releaseSlidingAnchors, the GPU's releaseSlidingAnchors; not in the demo): the share of
 * the friction cone at which a contact's last tangential force counts as sliding. A contact held at or above 0.999 of
 * its friction limit (a box on a slope within 0.1% of tan⁻¹ μ) is treated as sliding: its anchors follow it each step,
 * so it holds only by its λ and creeps if that falls short.
 */
export const SLIDING_CONE_FRACTION = 0.999;
/**
 * Stick by force (Solver.stickByForce; not in the demo): the share of the friction cone under which a contact's last
 * force counts as holding. Under 0.99 of μ|λ_n| (λ_n pushing) the stick bit is set, whatever |C_t| is; otherwise it
 * is cleared, so a contact between 0.99 and 1 of its limit, or a frictionless one, takes fresh anchors each step.
 */
export const STICK_FORCE_FRACTION = 0.99;

export class Rigid {
  readonly solver: Solver;
  readonly forces: Force[] = [];
  readonly positionLin: V3;
  readonly positionAng = quat();
  readonly initialLin = vec3();
  readonly initialAng = quat();
  readonly inertialLin = vec3();
  readonly inertialAng = quat();
  readonly velocityLin: V3;
  readonly velocityAng = vec3();
  readonly prevVelocityLin: V3;
  /** Full widths along each local axis. */
  readonly size: V3;
  mass: number;
  readonly moment: V3;
  friction: number;
  /** Opt-in impact response (./restitution.ts). */
  restitution = 0;
  radius: number;
  /** A 3-DOF block (Particle), not in the demo: the solver updates its position only. */
  readonly particle: boolean = false;
  /**
   * A sensor, not in the demo (opt-in): its contacts are found but carry no force (the GPU's native
   * sensors zero their λ and penalty), and they join no island for sleeping (./sleep.ts).
   */
  sensor = false;
  /** Island sleeping (./sleep.ts, only with `solver.sleep` set): whether the body is asleep (frozen). */
  sleeping = false;
  /** Per-body opt-out of sleeping: false keeps the body's island awake. */
  allowSleep = true;
  /** Seconds the body has stayed below the sleep thresholds (kept only with `solver.sleep` set). */
  stillTime = 0;

  constructor(
    solver: Solver,
    size: ArrayLike<number>,
    density: number,
    friction: number,
    position: ArrayLike<number>,
    velocity: ArrayLike<number> = [0, 0, 0],
  ) {
    this.solver = solver;
    this.size = vec3(size[0], size[1], size[2]);
    this.friction = friction;
    this.positionLin = vec3(position[0], position[1], position[2]);
    this.velocityLin = vec3(velocity[0], velocity[1], velocity[2]);
    this.prevVelocityLin = vec3(velocity[0], velocity[1], velocity[2]);

    // Mass properties and bounding radius
    const [sx, sy, sz] = this.size;
    this.mass = sx * sy * sz * density;
    this.moment = vec3(((sy * sy + sz * sz) / 12) * this.mass, ((sx * sx + sz * sz) / 12) * this.mass, ((sx * sx + sy * sy) / 12) * this.mass);
    this.radius = length([sx * 0.5, sy * 0.5, sz * 0.5]);

    solver.bodies.push(this);
  }

  constrainedTo(other: Rigid): boolean {
    for (const f of this.forces) {
      if ((f.bodyA === this && f.bodyB === other) || (f.bodyA === other && f.bodyB === this)) return true;
    }
    return false;
  }
}

/**
 * A block with 3 DOF, position only (not in the demo): a mass with zero moments and identity
 * rotation, solved with the 3x3 linear part of the body system. Forces stamp it as any body
 * (a joint or distance anchor on it is 0); its angular rows are ignored. `size` is the bounding
 * cube, used for picking only: the reference has no sphere collision, so the box broadphase
 * skips particles. Mass 0 makes it static, as for a rigid body.
 */
export class Particle extends Rigid {
  override readonly particle = true;

  constructor(
    solver: Solver,
    mass: number,
    radius: number,
    position: ArrayLike<number>,
    velocity: ArrayLike<number> = [0, 0, 0],
    friction = 0.5,
  ) {
    // Density 0 leaves mass and moments 0; the mass is set alone
    super(solver, [radius * 2, radius * 2, radius * 2], 0, friction, position, velocity);
    this.mass = mass;
    this.radius = radius;
  }
}

/** The per-body 6x6 linear system (Eqs. 5, 6): [lin, crossᵀ; cross, ang]·dx = -rhs. */
export interface BodySystem {
  lhsLin: M3;
  lhsAng: M3;
  lhsCross: M3;
  rhsLin: V3;
  rhsAng: V3;
}

export const bodySystem = (): BodySystem => ({ lhsLin: mat3(), lhsAng: mat3(), lhsCross: mat3(), rhsLin: vec3(), rhsAng: vec3() });

/** Common interface for all forces. When bodyA is null the force attaches bodyB to the world. */
export abstract class Force {
  readonly solver: Solver;
  readonly bodyA: Rigid | null;
  readonly bodyB: Rigid;

  constructor(solver: Solver, bodyA: Rigid | null, bodyB: Rigid) {
    this.solver = solver;
    this.bodyA = bodyA;
    this.bodyB = bodyB;
    solver.forces.push(this);
    bodyA?.forces.push(this);
    bodyB.forces.push(this);
  }

  /** Unlink from the solver and both bodies (the C++ destructor). */
  destroy(): void {
    const list = this.solver.forces;
    const i = list.indexOf(this);
    if (i >= 0) list.splice(i, 1);
    this.unlinkFromBodies();
  }

  /** Unlink from the bodies only; used when the solver rebuilds its own list in bulk. */
  unlinkFromBodies(): void {
    for (const body of [this.bodyA, this.bodyB]) {
      if (!body) continue;
      const i = body.forces.indexOf(this);
      if (i >= 0) body.forces.splice(i, 1);
    }
  }

  /** Cache anything constant over the step and warm-start. Returning false removes the force. */
  abstract initialize(): boolean;
  /** Stamp this force's gradient and Hessian for `body` into its linear system. */
  abstract updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void;
  abstract updateDual(alpha: number): void;
}
