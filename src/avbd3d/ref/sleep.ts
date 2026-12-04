// Island sleeping in the 3D CPU reference (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.3-§4.5 and §6.1,
// step S2 of STE-3332). Not in the demo: the solver runs none of this unless `solver.sleep` is set,
// so a scene without it runs exactly the ported code (tests/fixtures/oracle3d unchanged). With it,
// this is the behaviour the GPU sleeping (S3) is validated against.
//
// Rules, in the design's terms:
// - Still time (§4.3): an awake dynamic body's still time is reset to 0 when |v| > linear or
//   |ω| > angular (or the body has allowSleep false), else advanced by dt, after the step's velocities.
// - Islands: S1's rule (./islands.ts): nodes are the awake dynamic bodies; an edge is a contact
//   manifold with contacts and no sensor, an active joint, a spring or a distance constraint
//   (`islandEdge`). A fixed body or the world joins nothing. An island falls asleep at the end of a
//   step when every member has been still for `time`, unless a member is held by an edge to a
//   sleeping body or a moving fixed body (a wake is then pending, or the island is being carried).
// - Asleep (§4.4): a sleeping body is frozen: no warm start, no primal solve, no velocity update;
//   its velocities are zeroed and its start pose set to its pose when it falls asleep. Its contact
//   manifolds with sleeping or fixed bodies are dropped then (warm-start option (a), §4.6: they are
//   found again cold on wake), or with `warm` kept where they are, untouched (option (c), S2b: see
//   below), and such pairs are not tested by the broadphase while asleep. Forces
//   with a sleeping endpoint and no awake dynamic one are neither initialized nor dual-updated, so a
//   sleeping joint keeps its λ and penalty untouched.
// - Wake (§4.5): whole islands only. An island woken at a step's start is solved in that step:
//   by a wake() or a write to a member's pose, velocity, mass, allowSleep or sensor, by a joint or other non-contact
//   force added to or removed from a member, by a parameter change (all), and by removeBody /
//   removeForce. An island touched during a step (an island edge from a member to an awake dynamic
//   body or a moving fixed body) is held as fixed for that step and woken at the next step's start,
//   the design's one-step wake latency.
// - A fixed body is moving in a step when its pose differs from its pose at the end of the previous
//   step (or it is new). Only then is it tested against sleeping bodies.
// - S2b's rule (all opt-in in SleepParams; defaultSleep() turns them on, s2Sleep() is S2's): the
//   still test uses velocities averaged over `smooth` steps; a body with a contact deeper than the
//   margin by `depth` is not still; and with a `quorum` an island whose members are all under the
//   limits sleeps once at most floor(quorum × members) of them have been still for less than `time`.
// - Spinners (opt-in, sleep payoff): with a quorum, a member under `linear` turning at most `spinners`
//   rad/s counts against the quorum instead of keeping its island awake (no rolling or spinning
//   resistance slows a sphere turning about its contact normal, so without it mixed piles never sleep).
// - Warm wake (`warm`, S2b): the parked manifolds (contacts with their feature keys, anchors, λ,
//   penalties and stick flags) stay in the force lists, skipped like a sleeping joint, so a woken
//   island's first step starts from exactly the state it fell asleep with: woken by wake() alone, it
//   continues to the bit as a solver that had kept simulating from its frozen state. Invalidation:
//   a sleeping body whose pose or size was written, and the sleeping force partners of a removed
//   body, lose their parked manifolds when their island wakes (those pairs are found again cold).

import type { Force, Rigid } from './body.ts';
import { DistanceConstraint, Joint, Spring } from './forces.ts';
import { islandLabels } from './islands.ts';
import { Manifold } from './manifold.ts';
import { dot, sub3, vec3 } from './math.ts';
import type { Solver } from './solver.ts';

/** Sleep thresholds (§4.3): per-body velocity limits and the time an island must stay below them. */
export interface SleepParams {
  /** Linear speed limit (m/s). */
  linear: number;
  /** Angular speed limit (rad/s). */
  angular: number;
  /** Seconds every member of an island must stay below both limits before it sleeps. */
  time: number;
  /**
   * Warm wake (S2b): keep a sleeping island's contact manifolds (parked, untouched) instead of
   * dropping them, so a woken island resumes from its frozen state. Absent or false: S2's cold wake.
   */
  warm?: boolean;
  /**
   * Penetration criterion (S2b): a body is not still while one of its contacts is deeper than the
   * collision margin by more than this (m), measured at the step start (the contact's C0). Without
   * it an island can fall asleep with penetration the stabilization was still recovering, at under
   * `linear`. Absent: S2's velocity-only rule.
   */
  depth?: number;
  /**
   * Quorum (S2b): an island falls asleep when every member is under the limits in this step (by the
   * smoothed velocities, with `smooth`) and allows sleep, and at most floor(quorum × members) of them
   * have been still (the velocity and `depth` tests) for less than `time`. Islands of fewer than
   * 1 / quorum bodies keep the all-members rule.
   */
  quorum?: number;
  /**
   * Smoothed velocity (S2b): the limits apply to each body's velocities averaged over
   * about this many steps (an exponential moving average, weight 1/smooth per step) instead of the
   * step's own, so step-to-step solver jitter does not reset the still time.
   */
  smooth?: number;
  /**
   * Spinners (STE-3332 sleep payoff, with `quorum`): a member under `linear` but over `angular`, with
   * its angular speed at most this (rad/s), counts against the quorum (as a member still for less
   * than `time`) instead of keeping its island awake. Absent: every member must be under both limits.
   */
  spinners?: number;
}

/**
 * S2's rule (§4.3's starting thresholds, velocity only, cold wake): what tests/sleeping.test.ts pins.
 * A 10-box stack can fall asleep with 2 cm of penetration still being recovered and wakes with a
 * jolt, and a 1,000-box pile never sleeps (docs/FINDINGS.md, 2026-12-03).
 */
export const s2Sleep = (): SleepParams => ({ linear: 0.05, angular: 0.05, time: 0.5 });

/**
 * The recommended rule (S2b, docs/SLEEPING_AND_DISPATCH_DESIGN.md §7): S2's thresholds on velocities
 * smoothed over 16 steps, no contact more than 1 cm deeper than the margin, a 5% quorum of members
 * still for less than `time`, warm wake, and (since 2026-12-04, lead decision) spinners up to 0.5 rad/s:
 * in islands of 20 or more, up to 5% of members moving under 5 cm/s lose their spin when the island
 * sleeps. What S3 reproduces.
 */
export const defaultSleep = (): SleepParams => ({ ...s2Sleep(), smooth: 16, depth: 0.01, quorum: 0.05, warm: true, spinners: 0.5 });

/** Work and state of the last step with sleeping on; each count is for that step only. */
export interface SleepCounters {
  /** Dynamic bodies awake and asleep at the end of the step. */
  awake: number;
  sleeping: number;
  /** Bodies woken at the start of the step, and put to sleep at its end. */
  woke: number;
  fellAsleep: number;
  /** Bodies warm-started (inertial and predicted pose); fixed bodies count, as the demo visits them. */
  integrated: number;
  /** Body solves, summed over the iterations. */
  primalSolves: number;
  /** Forces initialized (narrowphase and warm start), and dual updates summed over the iterations. */
  forcesInitialized: number;
  dualUpdates: number;
  /** Bodies whose velocities were updated. */
  velocityUpdates: number;
  /** Broadphase pairs not tested because both bodies are asleep, or one is and the other a resting fixed body. */
  pairsSkipped: number;
  /** Contact manifolds dropped at the end of the step because their island fell asleep. */
  manifoldsDropped: number;
  /** Warm wake: manifolds, and their contacts, parked at the end of the step (their island fell asleep). */
  manifoldsParked: number;
  contactsParked: number;
  /** Warm wake: parked manifolds of islands woken at the step's start, kept warm or invalidated (dropped). */
  manifoldsRestored: number;
  manifoldsInvalidated: number;
}

const zeroCounters = (): SleepCounters => ({
  awake: 0,
  sleeping: 0,
  woke: 0,
  fellAsleep: 0,
  integrated: 0,
  primalSolves: 0,
  forcesInitialized: 0,
  dualUpdates: 0,
  velocityUpdates: 0,
  pairsSkipped: 0,
  manifoldsDropped: 0,
  manifoldsParked: 0,
  contactsParked: 0,
  manifoldsRestored: 0,
  manifoldsInvalidated: 0,
});

/** A sleeping island: its members and the label (smallest body index) it had when it fell asleep. */
export interface SleepIsland {
  readonly members: Rigid[];
  readonly label: number;
}

/** What a sleeping body looked like when it fell asleep: a write to any of it wakes its island. */
interface Frozen {
  pose: Float64Array; // position xyz, rotation xyzw, velocity xyz, angular velocity xyz, mass, allowSleep, sensor, size xyz
  /** Non-contact forces on the body (joints, springs, distance constraints, ignore-collision). */
  links: number;
}

/** The parameters whose change wakes every island. */
const paramsOf = (s: Solver): number[] => [s.dt, s.gravity, s.iterations, s.alpha, s.betaLin, s.betaAng, s.gamma, s.vbd ? 1 : 0, s.vbdStiffness];

const POSE = 19;
function poseOf(out: Float64Array, b: Rigid): Float64Array {
  out.set(b.positionLin, 0);
  out.set(b.positionAng, 3);
  out.set(b.velocityLin, 7);
  out.set(b.velocityAng, 10);
  out[13] = b.mass;
  out[14] = b.allowSleep ? 1 : 0;
  out[15] = b.sensor ? 1 : 0;
  out.set(b.size, 16);
  return out;
}
/** Whether a write moved or resized the body (its parked contacts are then stale), not only its velocity or flags. */
const placeChanged = (a: Float64Array, b: Float64Array): boolean => !sameArray(a, b, 7) || !sameArray(a.subarray(16), b.subarray(16), 3);
const sameArray = (a: ArrayLike<number>, b: ArrayLike<number>, n: number): boolean => {
  for (let i = 0; i < n; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
};
const links = (b: Rigid): number => {
  let n = 0;
  for (const f of b.forces) if (!(f instanceof Manifold)) n++;
  return n;
};
const dynamic = (b: Rigid | null): b is Rigid => b !== null && b.mass > 0;
const awakeDynamic = (b: Rigid | null): boolean => dynamic(b) && !b.sleeping;

/**
 * Whether a force joins its endpoints into one island (S1's rule): a manifold with contacts and
 * neither body a sensor; a joint not broken and not switched off (both stiffnesses 0); a spring or a
 * distance constraint of nonzero stiffness. IgnoreCollision joins nothing.
 */
export function islandEdge(force: Force): boolean {
  if (force instanceof Manifold) return force.contacts.length > 0 && !force.bodyA!.sensor && !force.bodyB.sensor;
  if (force instanceof Joint) return !force.broken && (force.stiffnessLin > 0 || force.stiffnessAng > 0);
  if (force instanceof Spring || force instanceof DistanceConstraint) return force.stiffness !== 0;
  return false;
}

/** The solver's sleep bookkeeping; made by the solver when `sleep` is first set. */
export class SleepState {
  counters = zeroCounters();
  private readonly island = new WeakMap<Rigid, SleepIsland>();
  private readonly frozen = new WeakMap<Rigid, Frozen>();
  /** Fixed bodies' poses at the end of the last step (position xyz, rotation xyzw). */
  private readonly fixedPose = new WeakMap<Rigid, Float64Array>();
  private readonly moving = new Set<Rigid>();
  /** Islands to wake at the next step's start (insertion order, so deterministic). */
  private readonly pending = new Set<SleepIsland>();
  private params: number[] | null = null;
  /** Warm wake: sleeping bodies whose parked manifolds are stale (dropped when their island wakes). */
  private readonly cold = new Set<Rigid>();
  /** Smoothed test: each awake body's averaged linear and angular velocity. */
  private readonly ema = new WeakMap<Rigid, Float64Array>();
  /** Whether parked manifolds may exist (warm wake was on when an island fell asleep). */
  private parked = false;
  private readonly scratch = new Float64Array(POSE);
  private readonly dp = vec3();
  /** Per force of the step's list (after initialize): whether its dual update runs. */
  private dual: Uint8Array = new Uint8Array(0);

  /** The island a sleeping body belongs to; null when it is awake. */
  islandOf(body: Rigid): SleepIsland | null {
    return body.sleeping ? (this.island.get(body) ?? null) : null;
  }

  /** Wake `body`'s island at the next step's start; an awake body's still time restarts. */
  wake(body: Rigid): void {
    const isl = this.islandOf(body);
    if (isl) this.pending.add(isl);
    else body.stillTime = 0;
  }

  wakeAll(solver: Solver): void {
    for (const b of solver.bodies) if (b.sleeping) this.wake(b);
  }

  /**
   * Before removing `body`: wake its island, its force partners' and every sleeping body its bounds
   * touch. With warm wake, its sleeping partners' parked contacts are stale (their load changed).
   */
  beforeRemoveBody(solver: Solver, body: Rigid): void {
    this.wake(body);
    for (const f of body.forces) {
      const other = f.bodyA === body ? f.bodyB : f.bodyA;
      if (!other) continue;
      this.wake(other);
      if (other.sleeping && solver.sleep?.warm) this.cold.add(other);
    }
    // Leaves the solver: not counted among the bodies its island's wake wakes
    if (body.sleeping) {
      body.sleeping = false;
      this.island.delete(body);
      this.frozen.delete(body);
    }
    // A resting fixed support's contacts with sleeping bodies were dropped; find them by bounds
    for (const other of solver.bodies) {
      if (!other.sleeping || other === body) continue;
      sub3(this.dp, other.positionLin, body.positionLin);
      const r = other.radius + body.radius;
      if (dot(this.dp, this.dp) <= r * r) this.wake(other);
    }
  }

  /** Before removing `force`: wake both endpoints' islands. */
  beforeRemoveForce(force: Force): void {
    if (force.bodyA) this.wake(force.bodyA);
    this.wake(force.bodyB);
  }

  /** Wake every body and forget the state (sleeping switched off). */
  release(solver: Solver): void {
    for (const b of solver.bodies) {
      b.sleeping = false;
      b.stillTime = 0;
    }
    this.pending.clear();
    this.cold.clear();
  }

  /** Step start: apply pending and detected wakes, and find the fixed bodies that moved. */
  begin(solver: Solver): void {
    const c = (this.counters = zeroCounters());
    const params = paramsOf(solver);
    if (this.params && !sameArray(this.params, params, params.length)) this.wakeAll(solver);
    this.params = params;

    const warm = solver.sleep?.warm === true;
    for (const b of solver.bodies) {
      if (!b.sleeping) continue;
      const f = this.frozen.get(b)!;
      if (!sameArray(poseOf(this.scratch, b), f.pose, POSE) || links(b) !== f.links) {
        this.wake(b);
        if (warm && placeChanged(this.scratch, f.pose)) this.cold.add(b);
      }
    }
    const woken = new Set<Rigid>();
    for (const isl of this.pending) {
      for (const b of isl.members) {
        if (!b.sleeping || this.island.get(b) !== isl) continue;
        b.sleeping = false;
        b.stillTime = 0;
        this.island.delete(b);
        this.frozen.delete(b);
        woken.add(b);
        c.woke++;
      }
    }
    this.pending.clear();

    // Warm wake: a moved, resized or unsupported body's parked contacts are stale; found again cold
    for (const b of this.cold) {
      if (b.sleeping) continue;
      for (const f of [...b.forces]) {
        if (!(f instanceof Manifold)) continue;
        f.destroy();
        c.manifoldsInvalidated++;
      }
    }
    this.cold.clear();
    if (this.parked && woken.size > 0) {
      // Parked pairs whose bodies woke in this step (the other one woke too, or is fixed)
      for (const f of solver.forces) if (f instanceof Manifold && (woken.has(f.bodyA!) || woken.has(f.bodyB))) c.manifoldsRestored++;
    }

    this.moving.clear();
    for (const b of solver.bodies) {
      if (b.mass > 0) continue;
      const p = this.fixedPose.get(b);
      if (!p || !sameArray(p, b.positionLin, 3) || p[3] !== b.positionAng[0] || p[4] !== b.positionAng[1] || p[5] !== b.positionAng[2] || p[6] !== b.positionAng[3]) this.moving.add(b);
    }
  }

  /** Inert for the broadphase: asleep, or fixed and not moving. */
  private resting(b: Rigid): boolean {
    return b.sleeping || (b.mass <= 0 && !this.moving.has(b));
  }

  /** Whether the broadphase skips the pair: one body asleep and the other asleep or a resting fixed body. */
  skipPair(a: Rigid, b: Rigid): boolean {
    if (!a.sleeping && !b.sleeping) return false;
    if (!this.resting(a) || !this.resting(b)) return false;
    this.counters.pairsSkipped++;
    return true;
  }

  /**
   * Whether a force is initialized this step: not when it has a sleeping endpoint and no awake
   * dynamic one, except a sleeping body's contact with a moving fixed body (its narrowphase is what
   * says they touch).
   */
  initializes(force: Force): boolean {
    const { bodyA: a, bodyB: b } = force;
    if (!a?.sleeping && !b.sleeping) return true;
    if (awakeDynamic(a) || awakeDynamic(b)) return true;
    return force instanceof Manifold && ((a !== null && this.moving.has(a)) || this.moving.has(b));
  }

  /** After the forces are initialized: flag islands touched by an awake or moving body, and mark the duals that run. */
  afterInitialize(solver: Solver): void {
    const forces = solver.forces;
    if (this.dual.length < forces.length) this.dual = new Uint8Array(forces.length * 2);
    for (let i = 0; i < forces.length; i++) {
      const f = forces[i];
      const { bodyA: a, bodyB: b } = f;
      const anyAsleep = a?.sleeping || b.sleeping;
      this.dual[i] = !anyAsleep || awakeDynamic(a) || awakeDynamic(b) ? 1 : 0;
      if (!anyAsleep || !islandEdge(f)) continue;
      if (a?.sleeping && (awakeDynamic(b) || this.moving.has(b))) this.wake(a);
      if (b.sleeping && a && (awakeDynamic(a) || this.moving.has(a))) this.wake(b);
    }
  }

  /** Whether force i of the step's list is dual-updated. */
  dualOn(i: number): boolean {
    return this.dual[i] === 1;
  }

  /**
   * Awake dynamic bodies with a (non-sensor) contact whose step-start error C0 (normal, margin
   * included) is below -depth: penetration still being recovered, at (1 - alpha) of it per step.
   */
  private deepBodies(solver: Solver, index: Map<Rigid, number>, awake: Uint8Array, depth: number): Uint8Array {
    const deep = new Uint8Array(awake.length);
    for (const f of solver.forces) {
      if (!(f instanceof Manifold) || f.contacts.length === 0 || f.bodyA!.sensor || f.bodyB.sensor) continue;
      let worst = 0;
      for (const c of f.contacts) worst = Math.min(worst, c.C0[0]);
      if (worst >= -depth) continue;
      for (const b of [f.bodyA!, f.bodyB]) {
        const i = index.get(b)!;
        if (awake[i]) deep[i] = 1;
      }
    }
    return deep;
  }

  /** The body's velocities averaged over about `steps` steps (an exponential moving average, from its first awake step). */
  private smoothed(b: Rigid, steps: number): Float64Array {
    let e = this.ema.get(b);
    if (!e) {
      this.ema.set(b, (e = new Float64Array(6)));
      e.set(b.velocityLin, 0);
      e.set(b.velocityAng, 3);
      return e;
    }
    const a = 1 / Math.max(1, steps);
    for (let k = 0; k < 3; k++) {
      e[k] += (b.velocityLin[k] - e[k]) * a;
      e[3 + k] += (b.velocityAng[k] - e[3 + k]) * a;
    }
    return e;
  }

  /** Step end: still times, islands, and the islands that fall asleep. */
  end(solver: Solver, params: SleepParams): void {
    const { bodies, dt } = solver;
    const c = this.counters;
    const n = bodies.length;
    const index = new Map<Rigid, number>();
    const awake = new Uint8Array(n);
    const held = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      index.set(bodies[i], i);
      if (awakeDynamic(bodies[i])) awake[i] = 1;
    }
    // Penetration criterion (opt-in): a body with a contact deeper than the margin by `depth` is not still
    const deep = params.depth === undefined ? null : this.deepBodies(solver, index, awake, params.depth);
    const slow = new Uint8Array(n);
    const spinning = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (!awake[i]) continue;
      const b = bodies[i];
      const v = b.velocityLin;
      const w = b.velocityAng;
      let lin2: number, ang2: number;
      if (params.smooth !== undefined) {
        const e = this.smoothed(b, params.smooth);
        lin2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        ang2 = e[3] * e[3] + e[4] * e[4] + e[5] * e[5];
      } else {
        lin2 = dot(v, v);
        ang2 = dot(w, w);
      }
      const under = lin2 <= params.linear * params.linear && ang2 <= params.angular * params.angular;
      slow[i] = under ? 1 : 0;
      if (!under && params.spinners !== undefined && lin2 <= params.linear * params.linear && ang2 <= params.spinners * params.spinners) spinning[i] = 1;
      const still = b.allowSleep && under && !deep?.[i];
      b.stillTime = still ? b.stillTime + dt : 0;
    }

    const edges: [number, number][] = [];
    for (const f of solver.forces) {
      if (!f.bodyA || !islandEdge(f)) continue;
      const ia = index.get(f.bodyA);
      const ib = index.get(f.bodyB);
      if (ia === undefined || ib === undefined) continue;
      if (awake[ia] && awake[ib]) edges.push([ia, ib]);
      else if (awake[ia] && (f.bodyB.sleeping || this.moving.has(f.bodyB))) held[ia] = 1;
      else if (awake[ib] && (f.bodyA.sleeping || this.moving.has(f.bodyA))) held[ib] = 1;
    }
    const labels = islandLabels(n, (i) => awake[i] === 1, edges);

    // An island stays awake if any member is not still long enough, or is held. With a quorum, up to
    // floor(quorum · members) may have been still for less than `time` (a deep contact counts against
    // still time only), if every member is under the limits in this step
    const keep = new Uint8Array(n);
    if (params.quorum === undefined) {
      for (let i = 0; i < n; i++) if (awake[i] && (held[i] || bodies[i].stillTime < params.time)) keep[labels[i]] = 1;
    } else {
      const members = new Uint32Array(n);
      const restless = new Uint32Array(n);
      for (let i = 0; i < n; i++) {
        if (!awake[i]) continue;
        members[labels[i]]++;
        if (held[i] || !bodies[i].allowSleep || (!slow[i] && !spinning[i])) keep[labels[i]] = 1;
        else if (bodies[i].stillTime < params.time) restless[labels[i]]++;
      }
      for (let i = 0; i < n; i++) if (awake[i] && labels[i] === i && restless[i] > Math.floor(params.quorum * members[i])) keep[i] = 1;
    }
    const asleep = new Map<number, Rigid[]>();
    for (let i = 0; i < n; i++) {
      if (!awake[i] || keep[labels[i]]) continue;
      let members = asleep.get(labels[i]);
      if (!members) asleep.set(labels[i], (members = []));
      members.push(bodies[i]);
    }
    const fell = new Set<Rigid>();
    for (const [label, members] of asleep) {
      const isl: SleepIsland = { members, label };
      for (const b of members) {
        b.sleeping = true;
        b.velocityLin.fill(0);
        b.velocityAng.fill(0);
        b.prevVelocityLin.fill(0);
        b.initialLin.set(b.positionLin);
        b.initialAng.set(b.positionAng);
        this.island.set(b, isl);
        this.ema.delete(b);
        fell.add(b);
        this.frozen.set(b, { pose: poseOf(new Float64Array(POSE), b), links: 0 });
        c.fellAsleep++;
      }
    }

    // Contacts between bodies that are now all inert: with warm wake parked where they are (untouched
    // until the island wakes); without, dropped (found again, cold, on wake), also any left parked
    // by a warm wake switched off since
    const inert = (f: Force): boolean => {
      const { bodyA: a, bodyB: b } = f;
      return f instanceof Manifold && (a!.sleeping || b.sleeping) && (a!.sleeping || a!.mass <= 0) && (b.sleeping || b.mass <= 0);
    };
    if (params.warm) {
      if (asleep.size > 0) {
        this.parked = true;
        for (const f of solver.forces) {
          if (!inert(f) || !(fell.has(f.bodyA!) || fell.has(f.bodyB))) continue;
          c.manifoldsParked++;
          c.contactsParked += (f as Manifold).contacts.length;
        }
      }
    } else if (asleep.size > 0 || this.parked) {
      this.parked = false;
      const kept: Force[] = [];
      for (const f of solver.forces) {
        if (inert(f)) {
          f.unlinkFromBodies();
          c.manifoldsDropped++;
        } else kept.push(f);
      }
      solver.forces = kept;
    }
    if (asleep.size > 0) for (const members of asleep.values()) for (const b of members) this.frozen.get(b)!.links = links(b);

    for (const b of bodies) {
      if (b.mass > 0) {
        if (b.sleeping) c.sleeping++;
        else c.awake++;
        continue;
      }
      const p = this.fixedPose.get(b) ?? new Float64Array(7);
      p.set(b.positionLin, 0);
      p.set(b.positionAng, 3);
      this.fixedPose.set(b, p);
    }
  }
}
