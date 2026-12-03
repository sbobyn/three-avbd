// The backend contract (docs/BACKEND_CONTRACT.md): the one interface the harness steps a scene
// through, whatever engine is behind it. A backend is built from a scene spec, steps, and
// reports state in the spec's body order. It does no drawing and no interaction, and never
// creates a GPU device: the host supplies one. Dev-only: not part of the package.

import RAPIER from '@dimforge/rapier3d-compat';
import { Solver as Solver2D } from '../avbd2d/ref/solver.ts';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS } from '../avbd3d/gpu/layout.ts';
import { Raycaster, type Ray } from '../avbd3d/gpu/raycast.ts';
import { GpuSolver3D } from '../avbd3d/gpu/solver.ts';
import { Joint } from '../avbd3d/ref/forces.ts';
import { Solver as Solver3D } from '../avbd3d/ref/solver.ts';
import { ContactWatch } from '../lib/contacts.ts';
import { toReference2D } from '../scene/reference2d.ts';
import { addBodyInto3D, spawnInto3D, toReference3D, toSdfReference3D } from '../scene/reference3d.ts';
import { initialBodyCount, type BodySpec3D, type SceneSpec, type SceneSpec3D, type Vec3 } from '../scene/spec.ts';

/** What every backend takes; each also reads the extra settings its own documentation names. */
export type BackendSettings = { dt: number; iterations: number } & Record<string, number | boolean>;

/** What the host lends a backend. */
export interface BackendHost {
  device?: GPUDevice;
  /** A body buffer the host allocated (to draw from it with no copy); a GPU backend then uses it. */
  bodyBuffer?: GPUBuffer;
}

/**
 * Changes to a running 3D scene, for a viewer (the interaction helper, ./interaction.ts). Bodies
 * added here and the spec's spawned bodies are listed in `snapshot` in the order they came to
 * exist, so once a body is added, later spawns no longer sit at their spec index.
 */
export interface Commands3D {
  /** Add `body` now (a hull's `hull` indexes the spec's hulls). Its index in `snapshot`, or null if it did not fit. */
  addBody(body: BodySpec3D): number | null;
  /** A soft pull on body `body` from world point `target` to its local point `local`: linear stiffness, free rotation. Returns a handle. */
  pull(body: number, local: Vec3, target: Vec3, stiffness: number): number;
  movePull(handle: number, target: Vec3): void;
  release(handle: number): void;
}

export interface Backend {
  /** The settings it resolved and ran with, for the trial record. */
  readonly settings: object;
  /** Numbers per body in `snapshot`: 13 in 3D (position, rotation xyzw, velocity, angular velocity), 6 in 2D (x, y, angle and their rates). */
  readonly stateSize: number;
  /** How many of the spec's bodies exist now (more as it spawns them). */
  readonly bodyCount: number;
  /** Advance one fixed step, first adding the bodies the spec spawns before it. */
  step(): void;
  /** Resolves once the work submitted so far is done (at once on a CPU backend), so timings are honest. */
  complete(): Promise<void>;
  /** The state of the bodies that exist, in the spec's body order. */
  snapshot(): Promise<Float64Array>;
  /** Optional abilities, present only where the engine has them. */
  readonly capabilities: {
    /** Solver counters after the last step (pairs, contacts, overflow and the like). */
    counters?(): Promise<Record<string, number>>;
    /** Contact-begin events: `watch` once to start collecting, `read` to take the count since the last read. */
    contactEvents?: { watch(): void; read(): Promise<number> };
    /** Nearest hit distance per ray, null for a miss. */
    raycast?(rays: Ray[]): Promise<(number | null)[]>;
    /** GPU backends: the body-buffer slot of each of the spec's starting bodies. */
    bodySlots?: number[];
    /** 3D AVBD backends: add bodies and pulls while running. */
    commands?: Commands3D;
  };
  /** Release everything it created. */
  dispose(): void;
}

export interface BackendFactory {
  readonly id: string;
  readonly dimension: '2d' | '3d';
  readonly needsDevice: boolean;
  /** Throws if the spec uses something this engine cannot represent, rather than approximate it. */
  create(spec: SceneSpec, settings: BackendSettings, host?: BackendHost): Promise<Backend>;
}

function spec3D(spec: SceneSpec, id: string): SceneSpec3D {
  if (spec.dimension !== '3d') throw new Error(`${id}: needs a 3D scene`);
  return spec;
}

function check(settings: BackendSettings): void {
  if (!(settings.dt > 0) || !Number.isInteger(settings.iterations) || settings.iterations < 1) throw new Error('backend settings: dt must be positive and iterations a positive integer');
}

const state3D = (solver: Solver3D): Float64Array => {
  const out = new Float64Array(solver.bodies.length * 13);
  solver.bodies.forEach((b, i) => out.set([...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng], i * 13));
  return out;
};

/** The 3D CPU reference (the oracle port), with the SDF collision backend when the spec asks for it. */
export const avbdReference3D: BackendFactory = {
  id: 'avbd-ref-3d', dimension: '3d', needsDevice: false,
  async create(input, settings) {
    check(settings);
    const spec = spec3D(input, this.id);
    const solver = new Solver3D();
    const sdf = spec.sdf ? toSdfReference3D(spec, undefined, solver).adapter : null;
    if (!sdf) toReference3D(spec, solver);
    solver.dt = settings.dt;
    solver.iterations = settings.iterations;
    let step = 0;
    const pulls = new Map<number, Joint>();
    let nextPull = 0;
    return {
      settings: { dt: solver.dt, iterations: solver.iterations, alpha: solver.alpha, betaLin: solver.betaLin, betaAng: solver.betaAng, gamma: solver.gamma, sdf: sdf ? { ...sdf.params } : null },
      stateSize: 13,
      get bodyCount() { return solver.bodies.length; },
      step() {
        spawnInto3D(spec, step++, solver);
        solver.step();
      },
      complete: async () => {},
      snapshot: async () => state3D(solver),
      capabilities: {
        commands: {
          addBody(body) {
            addBodyInto3D(spec, body, solver);
            return solver.bodies.length - 1;
          },
          pull(body, local, target, stiffness) {
            const b = solver.bodies[body];
            if (!b) throw new Error(`${avbdReference3D.id}: no body ${body}`);
            pulls.set(nextPull, new Joint(solver, null, b, target, local, stiffness, 0));
            return nextPull++;
          },
          movePull: (handle, target) => pulls.get(handle)?.rA.set(target),
          release(handle) {
            pulls.get(handle)?.destroy();
            pulls.delete(handle);
          },
        },
      },
      dispose() {
        sdf?.dispose();
        solver.clear();
      },
    };
  },
};

/** The 2D CPU reference (the oracle port). Extra settings: any of its SolverParams by name. */
export const avbdReference2D: BackendFactory = {
  id: 'avbd-ref-2d', dimension: '2d', needsDevice: false,
  async create(spec, settings) {
    check(settings);
    if (spec.dimension !== '2d') throw new Error(`${this.id}: needs a 2D scene`);
    const solver = toReference2D(spec, new Solver2D());
    const { dt, iterations, ...extra } = settings;
    const known = ['alpha', 'beta', 'gamma', 'postStabilize', 'stiffnessRescale', 'vbd', 'vbdStiffness', 'matchNearest'];
    for (const k of Object.keys(extra)) if (!known.includes(k)) throw new Error(`${this.id}: unknown setting ${k}`);
    Object.assign(solver, extra, { dt, iterations });
    return {
      settings: Object.fromEntries(['dt', 'iterations', ...known].map((k) => [k, (solver as unknown as Record<string, unknown>)[k]])),
      stateSize: 6,
      get bodyCount() { return solver.bodies.length; },
      step: () => solver.step(),
      complete: async () => {},
      async snapshot() {
        const out = new Float64Array(solver.bodies.length * 6);
        solver.bodies.forEach((b, i) => out.set([...b.position, ...b.velocity], i * 6));
        return out;
      },
      capabilities: {},
      dispose: () => solver.clear(),
    };
  },
};

/**
 * The 3D GPU solver. Extra settings: `margin` (contact margin, m), `startAtRest`, `headroom`
 * (room for that many bodies added through `commands`; default 0). Storage is sized up front
 * from the body count and never adapted, so a run repeats exactly on a device.
 */
export const avbdGpu3D: BackendFactory = {
  id: 'avbd-gpu-3d', dimension: '3d', needsDevice: true,
  async create(input, settings, host) {
    check(settings);
    const spec = spec3D(input, this.id);
    if (spec.sdf) throw new Error(`${this.id}: SDF scenes are not supported through the scene spec yet`);
    const device = host?.device;
    if (!device) throw new Error(`${this.id}: needs a GPU device from the host`);
    const ref = toReference3D(spec);
    ref.dt = settings.dt;
    ref.iterations = settings.iterations;
    const n = spec.bodies.length, initial = initialBodyCount(spec);
    const headroom = settings.headroom ?? 0;
    if (typeof headroom !== 'number' || !Number.isInteger(headroom) || headroom < 0) throw new Error(`${this.id}: headroom must be a whole number of bodies`);
    const capacity = { contacts: n * 32, manifolds: n * 8, pairs: n * 32, colors: 32 };
    const solver = new GpuSolver3D(device, ref, { bodyCapacity: n + headroom, capacity, bodyBuffer: host?.bodyBuffer });
    if (typeof settings.margin === 'number') solver.params.contactMargin = settings.margin;
    if (typeof settings.startAtRest === 'boolean') solver.params.startAtRest = settings.startAtRest;
    // Where each body sits in the body buffer: the solver sorts the starting bodies spatially
    // and appends the rest (spawned or added) in the order they come
    const slot = new Int32Array(initial);
    for (let i = 0; i < initial; i++) slot[i] = solver.gpuIndex(i);
    const slotOf = (i: number) => (i < initial ? slot[i] : i);
    const scratch = new Solver3D();
    let step = 0;
    let raycaster: Raycaster | undefined;
    let watch: ContactWatch | undefined;
    const starting = Array.from(slot);
    return {
      settings: { params: { ...solver.params }, capacity, adapt: false, ...(headroom ? { headroom } : {}) },
      stateSize: 13,
      get bodyCount() { return solver.bodyCount; },
      step() {
        if (spawnInto3D(spec, step++, scratch)) {
          const first = solver.addBodies(scratch.bodies);
          if (first !== solver.bodyCount - scratch.bodies.length) throw new Error(`${avbdGpu3D.id}: spawned bodies did not fit`);
          scratch.clear();
        }
        solver.step();
        watch?.run(solver.contactStorage, solver.manifoldCapacity, step, settings.dt);
      },
      complete: () => device.queue.onSubmittedWorkDone(),
      async snapshot() {
        const raw = await solver.readBodies(), count = solver.bodyCount;
        const out = new Float64Array(count * 13);
        for (let i = 0; i < count; i++) {
          const o = slotOf(i) * BODY_FLOATS;
          out.set(raw.subarray(o + B_POS, o + B_POS + 3), i * 13);
          out.set(raw.subarray(o + B_ROT, o + B_ROT + 4), i * 13 + 3);
          out.set(raw.subarray(o + B_VEL, o + B_VEL + 3), i * 13 + 7);
          out.set(raw.subarray(o + B_ANGVEL, o + B_ANGVEL + 3), i * 13 + 10);
        }
        return out;
      },
      capabilities: {
        counters: async () => ({ ...(await solver.readCounters()) }),
        contactEvents: {
          watch() {
            if (spec.spawns?.length) throw new Error(`${avbdGpu3D.id}: contact events with spawns are not supported`);
            watch ??= new ContactWatch(device, solver.bodyBuffer, n, capacity.manifolds, n * 8);
            // Ids are nonzero; only the count is reported, so spec order + 1 will do
            watch.setWatched(starting, starting.map((_, i) => i + 1), starting.map(() => true));
          },
          async read() {
            if (!watch) return 0;
            const result = await watch.read();
            if (result.dropped || result.full) throw new Error('Contact event capacity exceeded');
            return result.events.length;
          },
        },
        async raycast(rays) {
          raycaster ??= new Raycaster(device);
          return (await raycaster.cast(solver.bodyBuffer, solver.hullStorage, solver.filterStorage, solver.bodyCount, rays)).map((hit) => hit?.distance ?? null);
        },
        bodySlots: starting,
        commands: {
          addBody(body) {
            addBodyInto3D(spec, body, scratch);
            const at = solver.addBodies(scratch.bodies);
            scratch.clear();
            return at < 0 ? null : at;
          },
          pull(body, local, target, stiffness) {
            if (!(body >= 0 && body < solver.bodyCount)) throw new Error(`${avbdGpu3D.id}: no body ${body}`);
            return solver.appendJoint(-1, slotOf(body), target, local, stiffness, 0);
          },
          movePull: (handle, target) => solver.setWorldAnchor(handle, target),
          release: (handle) => solver.disableConstraint(handle),
        },
      },
      dispose() {
        watch?.destroy();
        solver.destroy();
      },
    };
  },
};

let rapierReady: Promise<void> | undefined;
const xyz = (a: ArrayLike<number>) => ({ x: a[0], y: a[1], z: a[2] });

/**
 * Rapier (dev-only, for comparison). It represents boxes, spheres and hard ball joints between
 * two bodies whose collision is ignored; a spec with anything else is refused. Extra settings:
 * `pgsIterations`, `sleeping`, `ccd`, `ccdSubsteps`. Friction is sqrt(input) with the Multiply
 * rule, which gives sqrt(muA · muB) as in the AVBD solver; restitution is 0.
 */
export const rapier3D: BackendFactory = {
  id: 'rapier-3d', dimension: '3d', needsDevice: false,
  async create(input, settings) {
    check(settings);
    const spec = spec3D(input, this.id);
    const refuse = (what: string): never => { throw new Error(`${this.id}: cannot represent ${what}`); };
    if (spec.sdf) refuse('SDF fields');
    if (spec.spawns?.length) refuse('spawns');
    if (spec.up !== 'z') refuse(`up axis ${String(spec.up)}`);
    const ignored = new Set(spec.constraints.filter((c) => c.type === 'ignoreCollision').map((c) => `${c.a}:${c.b}`));
    const joints = spec.constraints.filter((c) => c.type !== 'ignoreCollision').map((c) => {
      if (c.type !== 'joint' || c.a === null || c.stiffnessLin !== null || c.stiffnessAng !== 0 || c.fracture !== null) return refuse(`constraint ${c.type} (only hard ball joints between two bodies)`);
      if (!ignored.delete(`${c.a}:${c.b}`)) refuse('a joint whose bodies still collide');
      return c;
    });
    if (ignored.size) refuse('ignored collisions without a joint');
    for (const b of spec.bodies) if (b.shape === 'hull' || b.sail) refuse(b.sail ? 'sails' : 'hulls');
    await (rapierReady ??= RAPIER.init());
    const world = new RAPIER.World({ x: 0, y: 0, z: spec.gravity });
    try {
      const sleeping = settings.sleeping === true, ccd = settings.ccd === true;
      world.timestep = settings.dt;
      world.numSolverIterations = settings.iterations;
      if (typeof settings.pgsIterations === 'number') world.numInternalPgsIterations = settings.pgsIterations;
      if (typeof settings.ccdSubsteps === 'number') world.integrationParameters.maxCcdSubsteps = settings.ccdSubsteps;
      const bodies = spec.bodies.map((b) => {
        const body = world.createRigidBody((b.mass > 0 ? RAPIER.RigidBodyDesc.dynamic() : RAPIER.RigidBodyDesc.fixed())
          .setTranslation(...b.position).setRotation({ ...xyz(b.rotation), w: b.rotation[3] })
          .setLinvel(...b.velocity).setAngvel(xyz(b.angularVelocity)).setCanSleep(sleeping).setCcdEnabled(ccd));
        world.createCollider((b.shape === 'sphere' ? RAPIER.ColliderDesc.ball(b.size[0] / 2) : RAPIER.ColliderDesc.cuboid(b.size[0] / 2, b.size[1] / 2, b.size[2] / 2))
          .setMassProperties(b.mass, { x: 0, y: 0, z: 0 }, xyz(b.inertia), { x: 0, y: 0, z: 0, w: 1 })
          .setFriction(Math.sqrt(b.friction)).setFrictionCombineRule(RAPIER.CoefficientCombineRule.Multiply).setRestitution(0), body);
        return body;
      });
      for (const j of joints) world.createImpulseJoint(RAPIER.JointData.spherical(xyz(j.anchorA), xyz(j.anchorB)), bodies[j.a!], bodies[j.b], true).setContactsEnabled(false);
      const p = world.integrationParameters;
      let events: RAPIER.EventQueue | undefined;
      return {
        settings: { version: RAPIER.version(), package: '@dimforge/rapier3d-compat', sleeping, dt: p.dt, iterations: p.numSolverIterations,
          internalPgsIterations: p.numInternalPgsIterations, maxCcdSubsteps: p.maxCcdSubsteps, ccdRequested: ccd, contactErp: p.contact_erp,
          allowedLinearError: p.normalizedAllowedLinearError, predictionDistance: p.normalizedPredictionDistance,
          restitution: 0, friction: 'sqrt(input) with Multiply', otherSettings: 'pinned package defaults' },
        stateSize: 13,
        bodyCount: bodies.length,
        step: () => world.step(events),
        complete: async () => {},
        async snapshot() {
          const out = new Float64Array(bodies.length * 13);
          bodies.forEach((b, i) => {
            const t = b.translation(), q = b.rotation(), v = b.linvel(), w = b.angvel();
            out.set([t.x, t.y, t.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z, w.x, w.y, w.z], i * 13);
          });
          return out;
        },
        capabilities: {
          counters: async () => ({ activeBodies: bodies.filter((b) => b.isDynamic() && !b.isSleeping()).length }),
          contactEvents: {
            watch() {
              events ??= new RAPIER.EventQueue(true);
              world.forEachCollider((c) => c.setActiveEvents(RAPIER.ActiveEvents.COLLISION_EVENTS));
            },
            async read() {
              let count = 0;
              events?.drainCollisionEvents(() => { count++; });
              return count;
            },
          },
          raycast: async (rays) => rays.map((r) => {
            const direction = Array.from(r.direction), length = Math.hypot(...direction);
            return world.castRay(new RAPIER.Ray(xyz(Array.from(r.origin)), xyz(direction.map((v) => v / length))), r.maxDistance ?? 1e30, true)?.timeOfImpact ?? null;
          }),
        },
        dispose() {
          events?.free();
          world.free();
        },
      };
    } catch (error) {
      world.free();
      throw error;
    }
  },
};

export const backends: readonly BackendFactory[] = [avbdGpu3D, avbdReference3D, avbdReference2D, rapier3D];

export function backend(id: string): BackendFactory {
  const found = backends.find((b) => b.id === id);
  if (!found) throw new Error(`unknown backend ${id}; choose ${backends.map((b) => b.id).join(', ')}`);
  return found;
}
