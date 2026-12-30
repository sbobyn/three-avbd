// AVBD solver, ported from avbd-demo3d solver.cpp. The 3D CPU reference ("oracle") that the
// 3D GPU solver is validated against, so it stays a faithful port: same iteration order and
// parameters. Unlike the 2D demo, the 3D demo has no post-stabilization and warm-starts
// inside each force's initialize.

import { bodySystem, type Force, type Rigid } from './body.ts';
import { isCompound } from './compound.ts';
import type { FrictionCombine } from './friction-combine.ts';
import { compoundManifolds, Manifold } from './manifold.ts';
import { resolveImpacts, type RestitutionCombine } from './restitution.ts';
import { SleepState, type SleepCounters, type SleepParams } from './sleep.ts';
import {
  addScaled3,
  clamp,
  cross,
  diagonal,
  div3,
  dot,
  mulv,
  neg3,
  qaddv,
  qinverse,
  qmul,
  qsub,
  rotate,
  rotateInv,
  scale3,
  set3,
  sign,
  sub3,
  vec3,
  solve3,
  solve6,
  type M3,
  type Quat,
  type V3,
} from './math.ts';

export interface SolverParams {
  dt: number;
  gravity: number;
  iterations: number;
  /** Stabilization: fraction of step-start constraint error left uncorrected (Eq. 18). */
  alpha: number;
  /** Penalty ramping rate for linear rows (Eq. 12 for hard rows, Eq. 16 for finite stiffness); the demo splits beta by units. */
  betaLin: number;
  /** Penalty ramping rate for angular rows. */
  betaAng: number;
  /** Warm-start decay of penalty and lambda (Eq. 19). */
  gamma: number;
}

export const defaultParams = (): SolverParams => ({
  dt: 1 / 60,
  gravity: -10,
  iterations: 10,
  // The paper suggests beta in [1, 1000]; the right range depends on the units of the
  // constraint. The demo uses separate values for linear and angular rows.
  betaLin: 10000,
  betaAng: 100,
  // Higher alpha = slower, smoother error correction.
  alpha: 0.99,
  // Must be < 1 so penalties can decrease over time.
  gamma: 0.999,
});

export interface PickHit {
  body: Rigid;
  /** Hit point in the body's local frame. */
  local: V3;
  /** Ray parameter of the hit. */
  t: number;
}

export class Solver implements SolverParams {
  dt = 1 / 60;
  gravity = -10;
  iterations = 10;
  alpha = 0.99;
  betaLin = 10000;
  betaAng = 100;
  gamma = 0.999;
  /**
   * Comparison mode, not in the demo (as the 2D reference's `vbd`): plain VBD. Hard rows become
   * springs of stiffness `vbdStiffness` and finite ones apply their full stiffness from the first
   * iteration: no dual variables, no penalty ramping, no error regularization (alpha 0), and no
   * joint fracture or yield. Not part of SolverParams, so the GPU solver and the apps do not see it.
   */
  vbd = false;
  vbdStiffness = 1000000;
  /**
   * Cosserat rods (STE-3657, ./rod.ts), not in the demo: null (the default) runs the ported loop; the first
   * CosseratRod sets it to the closed-form orientation pass, which then runs after each iteration's dual update.
   */
  rodOrientation: ((solver: Solver) => void) | null = null;
  /**
   * Island sleeping, not in the demo (./sleep.ts, docs/SLEEPING_AND_DISPATCH_DESIGN.md §6.1): null
   * (the default) runs the ported code; a rule (defaultSleep(), S2b's recommended one, or s2Sleep())
   * lets still islands fall asleep.
   * Not part of SolverParams. Not supported with a custom collision backend.
   */
  sleep: SleepParams | null = null;
  /**
   * Body-frame inertia (STE-3696), not in the demo: false (the default) applies each body's
   * principal moments about the world axes, as the demo does; true uses the body-frame principal
   * inertia turned into the world, R diag(I) Rᵀ with R the step-start rotation, in the primal's
   * inertial block, and predicts the rotation with an implicit gyroscopic step (`gyroscopic`).
   * A body whose three moments are equal (cube, sphere, particle) takes the default arithmetic, bit
   * for bit. Not part of SolverParams: the GPU solver takes it as GpuSolverOptions.bodyFrameInertia.
   * See docs/API.md "Body-frame inertia".
   */
  bodyFrameInertia = false;
  /**
   * With `bodyFrameInertia` only: true (the default) predicts the angular velocity with one Newton
   * step of implicit Euler on the body-frame Euler equations, I ω' + h ω' × I ω' = I ω (the GPU's
   * only mode); false keeps ω (a comparison mode, CPU only: torque-free bodies then spin about a
   * fixed world axis at constant ω, so the tennis-racket flip never shows).
   */
  gyroscopic = true;
  /**
   * With `bodyFrameInertia` and `gyroscopic` only (STE-3696 follow-on, 2026-12-04): false (the default) predicts the
   * angular velocity with one Newton step of implicit Euler, which damps a spin off a principal axis (|L| to 0.90 of
   * its value after 10 s at 3 rad/s and 60 Hz for a 1 x 2 x 3 box, with exactSpin); true uses the implicit midpoint
   * rule, I (ω' − ω) + h m × I m = 0 with m = (ω + ω') / 2, three Newton steps (gyroscopicMidpoint), which keeps |L|
   * and the energy (both quadratic in ω). The GPU solver takes it as GpuSolverOptions.gyroscopicMidpoint. See
   * docs/API.md "Gyroscopic midpoint".
   */
  gyroscopicMidpoint = false;
  /**
   * Aligned hinges (STE-3745, 2026-12-04), not in the demo: false (the default) gives a hinge's two off-axis rows as
   * L·(nA·u, nA·v), u and v across B's axis nB, which are 0 when the axes are opposite as well as aligned, so a hinge
   * bent past 90° off its axis is held flipped. true: while nA·nB < 0 the rows are dir·L·√(1 − nA·nB) (dir the unit
   * direction of (nA·u, nA·v)), with Jacobians dir·∇(L·√(1 − nA·nB)), which push the axes back together (about u when
   * exactly flipped). Within 90° the rows are the default's. The GPU solver takes it as
   * GpuSolverOptions.joints.alignHinges. See docs/API.md "Joint tuning".
   */
  alignHinges = false;
  /**
   * Hold yield (STE-3753, 2026-12-04), not in the demo: false (the default) lets a plastic angle lock (a fixed joint
   * with a finite `yield`) that has yielded in a step unload in the step's later iterations: once the bodies sit a
   * little behind the rest a yield moved, its dual update takes λ below the yield, and that weaker λ is the next
   * step's warm start, whose first iterate turns against too little torque. With a large torque arm the shortfall
   * repeats every step and a beam under a sustained overload gains energy and spins (docs/FINDINGS.md 2026-12-04 "A
   * plastic joint gains energy when its torque arm is large", and "Hold yield"). true: after a joint has yielded in
   * a step, a later dual update that would take its angular force below the yield moves the rest to where the bodies
   * are instead and keeps λ at the yield, in the direction it yielded in. The primal is untouched, and a joint that
   * never yields, or yields in every iteration, steps exactly as without it. The GPU solver takes it as
   * GpuSolverOptions.joints.holdYield. See docs/API.md "Joint tuning".
   */
  holdYield = false;
  /**
   * Hardening (STE-3664, 2026-12-05), not in the demo: h (1/rad, finite, >= 0). 0 (the default): a plastic angle
   * lock (a fixed joint with a finite `yield`) is perfectly plastic, its yield the same however far it has bent.
   * h > 0: its yield is yield·(1 + h·bend), `bend` the turn from `restStart` to `rest` (rad), so the yield has
   * doubled at a bend of 1/h. The dual update tests the force against the yield at the bend before the update, and a
   * joint that yields is cut back (or, with holdYield, held) to the yield at the bend it then holds. Joints without
   * a finite yield are untouched. The GPU solver takes it as GpuSolverOptions.joints.hardening. See docs/API.md
   * "Joint tuning".
   */
  hardening = 0;
  /**
   * Exact spin (STE-3698, 2026-12-04), not in the demo: false (the default) reads each body's angular
   * velocity back as the demo does, 2·vec(q·q⁻⁻¹)/h, which is not the inverse of the step's
   * q + ωh = normalize(q + ½(ωh, 0)·q): a free spin reads back ω / √(1 + (ωh)²/4) and decays (×0.9258 of
   * |L| after 10 s at 2 rad/s and 60 Hz). true reads it back as the step's exact inverse (exactSpin), so
   * a free body keeps its rate. Not part of SolverParams: the GPU solver takes it as
   * GpuSolverOptions.exactSpin. See docs/API.md "Exact spin".
   */
  exactSpin = false;
  /**
   * Depenetration speed cap (m/s; STE-3702), not in the demo: 0 (the default) runs the ported code. Above 0, the
   * correction a contact's normal row asks for in a step, (1 - alpha) of its step-start depth past the collision margin
   * (Eq. 18), is at most `depenetrationSpeed · dt`: other engines' maximum depenetration velocity. With alpha 0.99 it
   * binds only past `depenetrationSpeed · dt / 0.01` deep (1.7 m at 1 m/s); it is the limit for a faster correction
   * (`deepAlpha`). Box contacts (./manifold.ts) only.
   */
  depenetrationSpeed = 0;
  /**
   * Depth-dependent stabilisation (STE-3702), not in the demo: null (the default) runs the ported code. A number is the
   * alpha for the part of a contact's step-start depth (beyond the collision margin) deeper than `deepDepth`; the
   * first `deepDepth` keeps `alpha`. 0.9 removes a tenth of a deep body's excess depth a step instead of a hundredth.
   * Box contacts (./manifold.ts) only.
   */
  deepAlpha: number | null = null;
  /** With `deepAlpha`: the depth (m, beyond the collision margin) up to which `alpha` applies. */
  deepDepth = 0.01;
  /**
   * Primal trust region (STE-3702), not in the demo: null (the default) runs the ported code. Otherwise a body's update
   * in one iteration (Eq. 4) is scaled down so that it turns the body at most `rotation` radians and moves it at most
   * `translation` times its bounding radius, the turn and the move each by its own factor: a light, sharp body whose
   * contacts' linearisation fails (it turned through radians an iteration) cannot be thrown by it, and a fast spin does
   * not slow a depenetration.
   */
  trustRegion: { rotation: number; translation: number } | null = null;
  /**
   * Contact penalty relative to mass (STE-3702), not in the demo: null (the default) runs the ported code. A number κ
   * caps every row of a contact at κ m / dt² (within [PENALTY_MIN, PENALTY_MAX]), m the lighter dynamic body's mass:
   * the scale the GPU's massPenalty starts a normal row at. Manifold contacts (./manifold.ts) only.
   */
  contactPenaltyMass: number | null = null;
  /**
   * Step-start lever arms (STE-3762, 2026-12-05), not in the demo: false (the default) runs the ported code, which
   * takes a box contact's lever arms at the current rotation while the row's displacement is measured from the step
   * start. A body that turns a large angle in one step (an edge or corner landing) then keeps too much energy: at 1/30
   * and 8 m/s a box landing on an edge keeps 0.715 of its kinetic energy against the rigid no-bounce answer's 0.330,
   * the excess about halving as dt halves. true takes every manifold contact's lever arms at the step-start rotation in
   * the row and its Jacobian (the Taylor point x−), as capsule and sphere contacts already do; the stick anchors are
   * kept as without it. Landings then keep the no-bounce answer (within 0.005 at 160 iterations; two box corners
   * landing late at 1/30 below it, unexplained). It does not fix: the extra energy kept at 10 iterations, which comes
   * from a new contact's penalty starting at PENALTY_MIN; nor a corner that reaches the floor with no contact at its
   * step start (a fall-over of the L at 30°, 1/30, goes 0.064 m deep with it against 0.021 m without). Manifold
   * contacts (./manifold.ts) only. See docs/API.md "Step-start lever arms".
   */
  stepStartArms = false;
  /**
   * Release sliding anchors (STE-3764, 2026-12-05), not in the demo: false (the default) runs the ported code, which
   * keeps a contact's anchors while its stick bit is set and updates the stick bit only while the row's force is inside
   * the friction cone. A contact that slides clamped at the cone from its first iteration (a box pushed up a slope it
   * rested on) then keeps the anchors of where it rested, and once it stops its tangential rows recover (1 − α) of that
   * error a step: at 1/60 the box slides back down a 20° slope at 0.01 × C0 / dt (0.14 m/s from 0.235 m), toward where
   * it rested. true applies 2D upstream's rule (avbd-demo2d's |λ_t| < μ|λ_n|) when the contacts are carried over: a
   * contact whose last tangential force was at the cone (at least SLIDING_CONE_FRACTION, 0.999, of μ|λ_n|) was sliding,
   * so it drops its stick bit and takes the new points as anchors. A contact inside the cone keeps its anchors. A
   * contact held at or above 0.999 of its friction limit counts as sliding. Manifold contacts (./manifold.ts) only; the
   * GPU's counterpart is GpuSolverOptions.releaseSlidingAnchors. See docs/API.md "Release sliding anchors".
   */
  releaseSlidingAnchors = false;
  /**
   * Friction combine rule (STE-3288, 2026-12-10), not in the demo: how a contact's friction comes from its two bodies'
   * (a compound part's own for a part). 'geometric' (the default) runs the ported Math.sqrt(μa · μb); 'min', 'max',
   * 'average' and 'multiply' are Rapier's CoefficientCombineRule. Manifold, self-contact and SDF contacts
   * (./friction-combine.ts); the GPU's counterpart is GpuSolverOptions.frictionCombine. See docs/API.md "Friction
   * combine rule".
   */
  frictionCombine: FrictionCombine = 'geometric';
  restitutionCombine: RestitutionCombine = 'average';
  /**
   * Stick by force (STE-3767, 2026-12-05), not in the demo: false (the default) runs the ported code, which sets a
   * contact's stick bit only while its force is inside the cone and its tangential error |C_t| is under STICK_THRESH
   * (1e-5 m), and leaves the bit as it was at the cone. A body that moves more than 10 µm in a step is then never
   * stuck: its anchors are taken afresh each step, so friction resists only that step's motion and it creeps. true sets
   * the bit after each dual from the force alone: λ_n pushing and |λ_t| under STICK_FORCE_FRACTION (0.99) of μ|λ_n|;
   * otherwise it clears it, at the cone included (and always for a frictionless contact). The anchors are kept as the bit says, as without it; a round pair's
   * (capsule) anchors are still never kept, so on its own this changes nothing for a capsule (see carryRoundSlip).
   * With it, releaseSlidingAnchors changes nothing: a contact this leaves stuck is under 0.99 of the cone, below its
   * 0.999. Manifold contacts (./manifold.ts) only; not in vbd mode (no λ there). No GPU counterpart. See docs/API.md
   * "Stick by force and carried round slip".
   */
  stickByForce = false;
  /**
   * Stick slip limit (m; STE-3767, 2026-12-06), not in the demo, with stickByForce only: Infinity (the default) runs
   * stickByForce as it is. stickByForce keeps a contact's anchors while its force is inside the cone, however far the
   * anchors have come apart; a friction row whose penalty is still soft (a landing, a rocking support) lets them come
   * apart by centimetres, and the row then pulls the body back toward where it first touched, which friction cannot
   * do (docs/FINDINGS.md 2026-12-06). A finite limit clears the bit, after the force test, when the anchors' separation
   * along the contact plane at the step's end, |C_t + α·C0_t| of the last iteration, is at or over it: the contact takes
   * fresh anchors next step, as one at the cone does. Manifold contacts (./manifold.ts) only. The GPU's counterpart is
   * GpuSolverOptions.stickSlipLimit. See docs/API.md "Stick by force and carried round slip".
   */
  stickSlipLimit = Infinity;
  /**
   * Carried round slip (STE-3767, 2026-12-05), not in the demo: false (the default) runs the code above, in which a round
   * pair (a capsule on either side) takes fresh anchors every step, so the slip friction let through in one step is
   * not recovered in the next and a capsule at rest on a slope creeps (0.70-0.75 mm per 600 steps on 6°, μ 0.6). Its
   * anchors cannot simply be kept: kept anchors spin it up into a roll (docs/FINDINGS.md 2026-12-05 "Stick rules").
   * true carries the slip, not the anchors: while a round pair's contact sticks (its bit, with stickByForce or
   * without), its next step's tangential C0 is the slip so far, C_t + α·C0_t from its last dual, as kept anchors would
   * measure it; its anchors are fresh, and the normal row is as without it. A pure roll slips about nothing, so rolling
   * is unchanged. Boxes are untouched. Composes with stickByForce, stepStartArms and releaseSlidingAnchors (the bit
   * gates it after the release). Manifold contacts (./manifold.ts) only, compounds' round children included; not in
   * vbd mode. No GPU counterpart. See docs/API.md "Stick by force and carried round slip".
   */
  carryRoundSlip = false;
  private sleepBook: SleepState | null = null;

  /** In creation order; iterated newest-first to match the C++ linked lists. */
  bodies: Rigid[] = [];
  forces: Force[] = [];

  /** Optional CPU collision backend; null retains the original box oracle. */
  collisionDetection: ((solver: Solver) => void) | null = null;
  /**
   * Vertex–triangle self-contact on particle meshes (STE-3691 S1, ./self-contact.ts), not in the demo: null (the
   * default) runs the ported code. Its contacts are found each step after the broadphase.
   */
  selfContact: { detect(solver: Solver): void } | null = null;

  constructor() {
    this.defaultParams();
  }

  defaultParams(): void {
    Object.assign(this, defaultParams());
  }

  clear(): void {
    this.forces = [];
    this.bodies = [];
  }

  /** The last step's sleep counters (./sleep.ts); null until a step has run with `sleep` set. */
  get sleepCounters(): SleepCounters | null {
    return this.sleepBook?.counters ?? null;
  }

  /** The sleep bookkeeping (island membership of sleeping bodies); null until a step has run with `sleep` set. */
  get sleepState(): SleepState | null {
    return this.sleepBook;
  }

  /**
   * Wake `body`'s island at the next step's start (with sleeping on); an awake body's still time
   * restarts. Writes to a sleeping body's pose, velocity, mass, allowSleep or sensor are found without it; edits to a
   * force's parameters are not, so call this after one.
   */
  wake(body: Rigid): void {
    this.sleepBook?.wake(body);
  }

  /** Remove a body and its forces; with sleeping on, first wake every island it belonged to or touched. */
  removeBody(body: Rigid): void {
    this.sleepBook?.beforeRemoveBody(this, body);
    for (const f of [...body.forces]) f.destroy();
    const i = this.bodies.indexOf(body);
    if (i >= 0) this.bodies.splice(i, 1);
  }

  /** Remove a force; with sleeping on, first wake both endpoints' islands. */
  removeForce(force: Force): void {
    this.sleepBook?.beforeRemoveForce(force);
    force.destroy();
  }

  /** Ray-cast the dynamic bodies (slab test in each box's local frame); nearest hit wins. */
  pick(origin: ArrayLike<number>, dir: ArrayLike<number>): PickHit | null {
    const epsilon = 1.0e-6;
    let best: PickHit | null = null;
    const o = vec3();
    const d = vec3();
    for (let b = this.bodies.length - 1; b >= 0; b--) {
      const body = this.bodies[b];
      if (body.mass <= 0) continue;

      rotateInv(o, body.positionAng, sub3(o, origin, body.positionLin));
      rotateInv(d, body.positionAng, dir);
      let tEnter = 0;
      let tExit = Infinity;
      let hit = true;
      for (let i = 0; i < 3 && hit; i++) {
        const half = body.size[i] * 0.5;
        if (Math.abs(d[i]) < epsilon) {
          if (o[i] < -half || o[i] > half) hit = false;
          continue;
        }
        const invD = 1 / d[i];
        let t0 = (-half - o[i]) * invD;
        let t1 = (half - o[i]) * invD;
        if (t0 > t1) [t0, t1] = [t1, t0];
        tEnter = Math.max(tEnter, t0);
        tExit = Math.min(tExit, t1);
        if (tEnter > tExit) hit = false;
      }
      if (!hit) continue;

      const tHit = tEnter >= 0 ? tEnter : tExit;
      if (tHit < 0) continue;
      if (!best || tHit < best.t) best = { body, local: addScaled3(vec3(), o, d, tHit), t: tHit };
    }
    return best;
  }

  // Scratch storage for the per-body linear system
  private readonly sys = bodySystem();
  private readonly dxLin = vec3();
  private readonly dxAng = vec3();
  private readonly dp = vec3();
  private readonly accel = vec3();
  private readonly spin = vec3();

  step(): void {
    const { dt, gravity, bodies, sys, dp } = this;
    const alpha = this.vbd ? 0 : this.alpha;

    // Island sleeping (opt-in, ./sleep.ts): null leaves every loop below as the demo's
    if (this.sleep && this.collisionDetection) throw new Error('Solver.sleep is not supported with a custom collision backend');
    if (!this.sleep && this.sleepBook) {
      this.sleepBook.release(this);
      this.sleepBook = null;
    }
    if (this.sleep) (this.sleepBook ??= new SleepState()).begin(this);
    const sleep = this.sleepBook;
    const counters = sleep?.counters ?? null;

    if (this.collisionDetection) this.collisionDetection(this);
    // Broadphase: naive O(n^2) bounding-sphere test, sufficient for the demo scenes
    else for (let i = bodies.length - 1; i >= 0; i--) {
      const bodyA = bodies[i];
      if (bodyA.particle) continue; // the reference has no sphere collision
      for (let j = i - 1; j >= 0; j--) {
        const bodyB = bodies[j];
        if (bodyB.particle) continue;
        if (sleep?.skipPair(bodyA, bodyB)) continue;
        sub3(dp, bodyA.positionLin, bodyB.positionLin);
        const r = bodyA.radius + bodyB.radius;
        if (!(dot(dp, dp) <= r * r)) continue;
        // A pair with a compound (./compound.ts, not in the demo): a manifold a touching child pair
        if (isCompound(bodyA) || isCompound(bodyB)) compoundManifolds(this, bodyA, bodyB);
        else if (!bodyA.constrainedTo(bodyB)) new Manifold(this, bodyA, bodyB);
      }
    }

    this.selfContact?.detect(this);

    // Initialize and warm-start forces; drop the inactive ones
    const kept: Force[] = [];
    for (const force of this.forces) {
      if (sleep && !sleep.initializes(force)) {
        kept.push(force); // asleep: untouched, warm start kept
        continue;
      }
      if (counters) counters.forcesInitialized++;
      if (force.initialize()) kept.push(force);
      else force.unlinkFromBodies();
    }
    this.forces = kept;
    sleep?.afterInitialize(this);

    // Initialize and warm-start bodies (primal variables)
    for (let b = bodies.length - 1; b >= 0; b--) {
      const body = bodies[b];
      if (body.sleeping) continue; // frozen: its start pose is its pose (sleep.ts)
      if (counters) counters.integrated++;

      // Inertial position (Eq. 2); with body-frame inertia, the angular velocity predicted with the
      // gyroscopic term (the same velocity extrapolates the warm start below)
      addScaled3(body.inertialLin, body.positionLin, body.velocityLin, dt);
      if (body.mass > 0) body.inertialLin[2] += gravity * (dt * dt);
      const spin = this.bodyFrameInertia && this.gyroscopic && body.mass > 0 ? (this.gyroscopicMidpoint ? gyroscopicMidpoint : gyroscopicSpin)(this.spin, body.positionAng, body.moment, body.velocityAng, dt) : body.velocityAng;
      qaddv(body.inertialAng, body.positionAng, scaleTmp(spin, dt));

      // Adaptive warm start (see the original VBD paper)
      div3(this.accel, sub3(this.accel, body.velocityLin, body.prevVelocityLin), dt);
      const accelExt = this.accel[2] * sign(gravity);
      let accelWeight = clamp(accelExt / Math.abs(gravity), 0, 1);
      if (!Number.isFinite(accelWeight)) accelWeight = 0;

      // Save x- and compute the warm-started position
      body.initialLin.set(body.positionLin);
      body.initialAng.set(body.positionAng);
      if (body.mass > 0) {
        addScaled3(body.positionLin, body.positionLin, body.velocityLin, dt);
        body.positionLin[2] += gravity * (accelWeight * dt * dt);
        qaddv(body.positionAng, body.positionAng, scaleTmp(spin, dt));
      }
    }

    // Main solver loop
    for (let it = 0; it < this.iterations; it++) {
      // Primal update
      for (let b = bodies.length - 1; b >= 0; b--) {
        const body = bodies[b];
        if (body.mass <= 0) continue; // static / kinematic
        if (body.sleeping) continue;
        if (counters) counters.primalSolves++;

        // Left and right hand sides of the linear system (Eqs. 5, 6)
        const m = body.mass;
        const I = body.moment;
        diagonal(sys.lhsLin, m / (dt * dt), m / (dt * dt), m / (dt * dt));
        diagonal(sys.lhsAng, I[0] / (dt * dt), I[1] / (dt * dt), I[2] / (dt * dt));
        sys.lhsCross.fill(0);
        mulv(sys.rhsLin, sys.lhsLin, sub3(dp, body.positionLin, body.inertialLin));
        mulv(sys.rhsAng, sys.lhsAng, qsub(dp, body.positionAng, body.inertialAng));
        // Body-frame inertia: R diag(I) Rᵀ at the step-start rotation (x-), constant over the iterations
        if (this.bodyFrameInertia && !(I[0] === I[1] && I[1] === I[2])) {
          worldInertia(sys.lhsAng, body.initialAng, I, dt * dt);
          mulv(sys.rhsAng, sys.lhsAng, qsub(dp, body.positionAng, body.inertialAng));
        }

        // Stamp every force acting on the body
        const forces = body.forces;
        for (let f = forces.length - 1; f >= 0; f--) forces[f].updatePrimal(body, alpha, sys);

        // A particle solves the linear block alone and keeps its identity rotation
        if (body.particle) {
          solve3(sys.lhsLin, neg3(sys.rhsLin, sys.rhsLin), this.dxLin);
          addScaled3(body.positionLin, body.positionLin, this.dxLin, 1);
          continue;
        }

        // Solve the SPD system with LDLᵀ and apply the update (Eq. 4)
        solve6(sys.lhsLin, sys.lhsAng, sys.lhsCross, neg3(sys.rhsLin, sys.rhsLin), neg3(sys.rhsAng, sys.rhsAng), this.dxLin, this.dxAng);
        // Opt-in (trustRegion): the move and the turn each scaled down to at most its bound
        if (this.trustRegion) {
          const lin = Math.hypot(this.dxLin[0], this.dxLin[1], this.dxLin[2]);
          const ang = Math.hypot(this.dxAng[0], this.dxAng[1], this.dxAng[2]);
          const kLin = Math.min(1, (this.trustRegion.translation * body.radius) / lin);
          const kAng = Math.min(1, this.trustRegion.rotation / ang);
          if (kLin < 1) scale3(this.dxLin, this.dxLin, kLin);
          if (kAng < 1) scale3(this.dxAng, this.dxAng, kAng);
        }
        addScaled3(body.positionLin, body.positionLin, this.dxLin, 1);
        qaddv(body.positionAng, body.positionAng, this.dxAng);
      }

      // Dual update
      if (sleep) {
        const forces = this.forces;
        for (let f = 0; f < forces.length; f++) {
          if (!sleep.dualOn(f)) continue;
          counters!.dualUpdates++;
          forces[f].updateDual(alpha);
        }
      } else for (const force of this.forces) force.updateDual(alpha);

      // Opt-in (./rod.ts): the rods' orientations, quasi-static, with the positions fixed
      if (this.rodOrientation) this.rodOrientation(this);
    }

    // Preserve incoming angular velocity only for the optional impact pass.
    const incoming = bodies.some(b => b.restitution > 0) ? bodies.map(b => b.velocityAng.slice()) : null;

    // Velocities (BDF1) after the final iteration
    for (const body of bodies) {
      if (body.sleeping) continue;
      if (counters && body.mass > 0) counters.velocityUpdates++;
      body.prevVelocityLin.set(body.velocityLin);
      if (body.mass > 0) {
        div3(body.velocityLin, sub3(body.velocityLin, body.positionLin, body.initialLin), dt);
        if (this.exactSpin) exactSpin(body.velocityAng, body.positionAng, body.initialAng, dt);
        else div3(body.velocityAng, qsub(body.velocityAng, body.positionAng, body.initialAng), dt);
      }
    }

    if (incoming) resolveImpacts(this, incoming);
    if (sleep) sleep.end(this, this.sleep!);
  }
}

const st = vec3();
const scaleTmp = (v: V3, s: number): V3 => scale3(st, v, s);

const axes = [vec3(1, 0, 0), vec3(0, 1, 0), vec3(0, 0, 1)];
const col = [vec3(), vec3(), vec3()];

/**
 * out = R diag(I) Rᵀ / h2 = Σ_k (I_k / h2) c_k c_kᵀ (c_k = R e_k, R the unit quaternion q's rotation):
 * the body-frame principal inertia in the world, over h2. Exactly symmetric (c_i c_j = c_j c_i).
 */
export function worldInertia(out: M3, q: ArrayLike<number>, I: ArrayLike<number>, h2: number): M3 {
  out.fill(0);
  for (let k = 0; k < 3; k++) {
    const c = rotate(col[k], q, axes[k]);
    const w = I[k] / h2;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[i * 3 + j] += w * (c[i] * c[j]);
  }
  return out;
}

const wb = vec3();
const Lb = vec3();
const fb = vec3();
const j0 = vec3();
const j1 = vec3();
const j2 = vec3();
const tmp = vec3();
const midX = vec3();
const midM = vec3();

const turnTmp: Quat = new Float64Array(4);
const inverseTmp: Quat = new Float64Array(4);

/**
 * The angular velocity that turns `from` into `to` in one step of `dt` through qaddv, exactly
 * (Solver.exactSpin, STE-3698): 2·vec(Δq) / (Δq.w·dt), Δq = to·from⁻¹ with Δq.w ≥ 0, since
 * qaddv(q, ωdt) turns q by normalize(½ωdt, 1). Δq.w is floored at ½ (a turn of 120° in one step),
 * which bounds it at 4/dt. The GPU's counterpart is ../gpu/wgsl-exact-spin.ts, operation for operation.
 */
export function exactSpin(out: V3, to: ArrayLike<number>, from: ArrayLike<number>, dt: number): V3 {
  const d = qmul(turnTmp, to, qinverse(inverseTmp, from));
  const sign = d[3] < 0 ? -1 : 1;
  const k = 2 / Math.max(sign * d[3], 0.5);
  return set3(out, (sign * d[0] * k) / dt, (sign * d[1] * k) / dt, (sign * d[2] * k) / dt);
}

/**
 * The angular velocity (world) a torque-free body of principal moments I at rotation q turns at
 * after dt from ω: one Newton step from ω of implicit Euler on the body-frame Euler equations,
 * I ω' + dt ω' × I ω' = I ω (Catto, GDC 2015), so the solver's rotation keeps the body-frame
 * angular momentum instead of ω. Equal moments (no gyroscopic torque), a singular Jacobian or a
 * non-finite result give ω back; a step that would grow |I ω| is scaled back to it (implicit Euler
 * never grows it), so the term cannot add energy.
 */
export function gyroscopicSpin(out: V3, q: ArrayLike<number>, I: ArrayLike<number>, w: V3, dt: number): V3 {
  if (I[0] === I[1] && I[1] === I[2]) return w;
  rotateInv(wb, q, w);
  set3(Lb, I[0] * wb[0], I[1] * wb[1], I[2] * wb[2]);
  scale3(fb, cross(fb, wb, Lb), dt);
  // Jacobian columns: J e_k = I_k e_k + dt (ω × I_k e_k − L × e_k)
  const cols = [j0, j1, j2];
  for (let k = 0; k < 3; k++) {
    const c = cols[k];
    scale3(c, axes[k], I[k]);
    const a = cross(tmp, wb, c);
    addScaled3(c, c, a, dt);
    addScaled3(c, c, cross(tmp, Lb, axes[k]), -dt);
  }
  const det = dot(j0, cross(tmp, j1, j2));
  if (!(Math.abs(det) > 0)) return w;
  // J⁻¹ f: rows (j1 × j2, j2 × j0, j0 × j1) / det
  const x0 = dot(cross(tmp, j1, j2), fb) / det;
  const x1 = dot(cross(tmp, j2, j0), fb) / det;
  const x2 = dot(cross(tmp, j0, j1), fb) / det;
  set3(tmp, wb[0] - x0, wb[1] - x1, wb[2] - x2);
  if (!(Number.isFinite(tmp[0]) && Number.isFinite(tmp[1]) && Number.isFinite(tmp[2]))) return w;
  const before = Math.hypot(Lb[0], Lb[1], Lb[2]);
  const after = Math.hypot(I[0] * tmp[0], I[1] * tmp[1], I[2] * tmp[2]);
  if (after > before) scale3(tmp, tmp, before / after);
  return rotate(out, q, tmp);
}

/**
 * As gyroscopicSpin, by the implicit midpoint rule (Solver.gyroscopicMidpoint): three Newton steps from ω of
 * I (ω' − ω) + h m × I m = 0, m = (ω + ω') / 2, in the body frame at q. The rule keeps |I ω| and ω · I ω, both
 * quadratic in ω (three steps converge to 1e-5 up to 2 rad a step). Equal moments, a singular Jacobian or a
 * non-finite result give ω back; a result that would grow |I ω| is scaled back to it. The GPU's counterpart is
 * ../gpu/wgsl-gyroscopic-midpoint.ts, operation for operation.
 */
export function gyroscopicMidpoint(out: V3, q: ArrayLike<number>, I: ArrayLike<number>, w: V3, dt: number): V3 {
  if (I[0] === I[1] && I[1] === I[2]) return w;
  rotateInv(wb, q, w);
  set3(midX, wb[0], wb[1], wb[2]);
  const cols = [j0, j1, j2];
  for (let step = 0; step < 3; step++) {
    // Residual I (x − ω) + h m × I m at m = (ω + x) / 2, and Jacobian columns I_k e_k + h/2 (m × I_k e_k − I m × e_k)
    set3(midM, (wb[0] + midX[0]) / 2, (wb[1] + midX[1]) / 2, (wb[2] + midX[2]) / 2);
    set3(Lb, I[0] * midM[0], I[1] * midM[1], I[2] * midM[2]);
    cross(fb, midM, Lb);
    set3(fb, I[0] * (midX[0] - wb[0]) + dt * fb[0], I[1] * (midX[1] - wb[1]) + dt * fb[1], I[2] * (midX[2] - wb[2]) + dt * fb[2]);
    for (let k = 0; k < 3; k++) {
      const c = cols[k];
      scale3(c, axes[k], I[k]);
      const a = cross(tmp, midM, c);
      addScaled3(c, c, a, dt / 2);
      addScaled3(c, c, cross(tmp, Lb, axes[k]), -dt / 2);
    }
    const det = dot(j0, cross(tmp, j1, j2));
    if (!(Math.abs(det) > 0)) return w;
    const x0 = dot(cross(tmp, j1, j2), fb) / det;
    const x1 = dot(cross(tmp, j2, j0), fb) / det;
    const x2 = dot(cross(tmp, j0, j1), fb) / det;
    set3(midX, midX[0] - x0, midX[1] - x1, midX[2] - x2);
  }
  if (!(Number.isFinite(midX[0]) && Number.isFinite(midX[1]) && Number.isFinite(midX[2]))) return w;
  const before = Math.hypot(I[0] * wb[0], I[1] * wb[1], I[2] * wb[2]);
  const after = Math.hypot(I[0] * midX[0], I[1] * midX[1], I[2] * midX[2]);
  if (after > before) scale3(midX, midX, before / after);
  return rotate(out, q, midX);
}
