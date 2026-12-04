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
//   found again cold on wake), and such pairs are not tested by the broadphase while asleep. Forces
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
}

/** The design's starting thresholds (§4.3): placeholders until the piles say how low creep goes. */
export const defaultSleep = (): SleepParams => ({ linear: 0.05, angular: 0.05, time: 0.5 });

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
});

/** A sleeping island: its members and the label (smallest body index) it had when it fell asleep. */
export interface SleepIsland {
  readonly members: Rigid[];
  readonly label: number;
}

/** What a sleeping body looked like when it fell asleep: a write to any of it wakes its island. */
interface Frozen {
  pose: Float64Array; // position xyz, rotation xyzw, velocity xyz, angular velocity xyz, mass, allowSleep, sensor
  /** Non-contact forces on the body (joints, springs, distance constraints, ignore-collision). */
  links: number;
}

/** The parameters whose change wakes every island. */
const paramsOf = (s: Solver): number[] => [s.dt, s.gravity, s.iterations, s.alpha, s.betaLin, s.betaAng, s.gamma, s.vbd ? 1 : 0, s.vbdStiffness];

const POSE = 16;
function poseOf(out: Float64Array, b: Rigid): Float64Array {
  out.set(b.positionLin, 0);
  out.set(b.positionAng, 3);
  out.set(b.velocityLin, 7);
  out.set(b.velocityAng, 10);
  out[13] = b.mass;
  out[14] = b.allowSleep ? 1 : 0;
  out[15] = b.sensor ? 1 : 0;
  return out;
}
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

  /** Before removing `body`: wake its island, its force partners' and every sleeping body its bounds touch. */
  beforeRemoveBody(solver: Solver, body: Rigid): void {
    this.wake(body);
    for (const f of body.forces) {
      if (f.bodyA && f.bodyA !== body) this.wake(f.bodyA);
      if (f.bodyB !== body) this.wake(f.bodyB);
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
  }

  /** Step start: apply pending and detected wakes, and find the fixed bodies that moved. */
  begin(solver: Solver): void {
    const c = (this.counters = zeroCounters());
    const params = paramsOf(solver);
    if (this.params && !sameArray(this.params, params, params.length)) this.wakeAll(solver);
    this.params = params;

    for (const b of solver.bodies) {
      if (!b.sleeping) continue;
      const f = this.frozen.get(b)!;
      if (!sameArray(poseOf(this.scratch, b), f.pose, POSE) || links(b) !== f.links) this.wake(b);
    }
    for (const isl of this.pending) {
      for (const b of isl.members) {
        if (!b.sleeping || this.island.get(b) !== isl) continue;
        b.sleeping = false;
        b.stillTime = 0;
        this.island.delete(b);
        this.frozen.delete(b);
        c.woke++;
      }
    }
    this.pending.clear();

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

  /** Step end: still times, islands, and the islands that fall asleep. */
  end(solver: Solver, params: SleepParams): void {
    const { bodies, dt } = solver;
    const c = this.counters;
    const n = bodies.length;
    const index = new Map<Rigid, number>();
    const awake = new Uint8Array(n);
    const held = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const b = bodies[i];
      index.set(b, i);
      if (!awakeDynamic(b)) continue;
      awake[i] = 1;
      const v = b.velocityLin;
      const w = b.velocityAng;
      const still = b.allowSleep && dot(v, v) <= params.linear * params.linear && dot(w, w) <= params.angular * params.angular;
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

    // An island stays awake if any member is not still long enough, or is held
    const keep = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (awake[i] && (held[i] || bodies[i].stillTime < params.time)) keep[labels[i]] = 1;
    const asleep = new Map<number, Rigid[]>();
    for (let i = 0; i < n; i++) {
      if (!awake[i] || keep[labels[i]]) continue;
      let members = asleep.get(labels[i]);
      if (!members) asleep.set(labels[i], (members = []));
      members.push(bodies[i]);
    }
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
        this.frozen.set(b, { pose: poseOf(new Float64Array(POSE), b), links: 0 });
        c.fellAsleep++;
      }
    }

    // Contacts between bodies that are now all inert are dropped (found again, cold, on wake)
    if (asleep.size > 0) {
      const kept: Force[] = [];
      for (const f of solver.forces) {
        const { bodyA: a, bodyB: b } = f;
        if (f instanceof Manifold && (a!.sleeping || b.sleeping) && (a!.sleeping || a!.mass <= 0) && (b.sleeping || b.mass <= 0)) {
          f.unlinkFromBodies();
          c.manifoldsDropped++;
        } else kept.push(f);
      }
      solver.forces = kept;
      for (const members of asleep.values()) for (const b of members) this.frozen.get(b)!.links = links(b);
    }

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
