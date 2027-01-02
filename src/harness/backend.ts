// The backend contract (docs/BACKEND_CONTRACT.md): the one interface the harness steps a scene
// through, whatever engine is behind it. A backend is built from a scene spec, steps, and
// reports state in the spec's body order. It does no drawing and no interaction, and never
// creates a GPU device: the host supplies one. Dev-only: not part of the package.

import RAPIER from '@dimforge/rapier3d-compat';
import { Solver as Solver2D } from '../avbd2d/ref/solver.ts';
import { COLOR_WG } from '../core/gpu-layout.ts';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS } from '../avbd3d/gpu/layout.ts';
import { Raycaster, type Ray } from '../avbd3d/gpu/raycast.ts';
import { GpuSolver3D } from '../avbd3d/gpu/solver.ts';
import { DistanceConstraint, Joint, Spring } from '../avbd3d/ref/forces.ts';
import { defaultSleep } from '../avbd3d/ref/sleep.ts';
import { Solver as Solver3D } from '../avbd3d/ref/solver.ts';
import { gpuCommands3D, referenceCommands3D } from '../interaction/commands3d.ts';
import type { Commands3D } from '../interaction/interaction3d.ts';
import { ContactWatch } from '../lib/contacts.ts';
import { CCD_SWEEP } from '../lib/world-validation.ts';
import { toReference2D } from '../scene/reference2d.ts';
import { referenceUnsupported, spawnInto3D, toReference3D, toSdfReference3D } from '../scene/reference3d.ts';
import { gravityAlongZ, hasDeformables, hasSkeletonFeatures, initialBodyCount, skeletonFeatures, worldFeaturesAlongZ, type SceneSpec, type SceneSpec3D, type TwoEndedElementSpec } from '../scene/spec.ts';
import { createSceneWorld } from '../scene/world3d.ts';

/** What every backend takes; each also reads the extra settings its own documentation names. */
export type BackendSettings = { dt: number; iterations: number } & Record<string, number | boolean>;

/** What the host lends a backend. */
export interface BackendHost {
  device?: GPUDevice;
  /** A body buffer the host allocated (to draw from it with no copy); a GPU backend then uses it. */
  bodyBuffer?: GPUBuffer;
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
    /** 3D AVBD backends: add bodies and pulls while running (the interaction helper, ../interaction/interaction3d.ts). */
    commands?: Commands3D;
    /**
     * A counters readback, as a World makes after its steps: what `directPrimal` sizes its direct dispatches from
     * (avbd-gpu-3d with `directPrimal` or `sleep` only; it changes no result).
     */
    prime?(): Promise<void>;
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

/** The 3D CPU reference (the oracle port), with the SDF collision backend when the spec asks for it. A spec's particles follow its bodies in the state. */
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
        commands: referenceCommands3D(spec, solver),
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
 * from the body count and never adapted, so a run repeats exactly on a device. A version 2 spec
 * runs with its particles (in the solver's particle region, following the bodies in the state, as
 * in the reference) and its distance and attachment elements (attachments load as ball joints),
 * and its targets as kinematic targets (GpuSolverOptions.maxTargets) at their spec poses, each
 * element on a target linked to it; materials are refused, and such a spec has no `commands`.
 * Version 3 (D2-7): capsule bodies and hinges run (the solver is built from the reference, which has
 * both); what the reference has no code for (target tracks, pins, skins, drives, a speculative contact
 * distance) is refused, naming it: `avbd-world-3d` runs those.
 * Opt-in settings, each off when absent (STE-3288, for the Rapier comparison; the solver options of the same names):
 * `directPrimal` (GpuSolverOptions.directPrimal; `capabilities.prime` gives it the counts it encodes from), `sleep`
 * (GpuSolverOptions.sleep with defaultSleep(), encoded every step: the solver has no World to skip a quiescent one)
 * and `ccd` (WorldOptions.ccd: true's speed, CCD_SWEEP / dt, with GpuSolverOptions.ccdDynamic for two dynamic bodies).
 */
export const avbdGpu3D: BackendFactory = {
  id: 'avbd-gpu-3d', dimension: '3d', needsDevice: true,
  async create(input, settings, host) {
    check(settings);
    const spec = spec3D(input, this.id);
    if (spec.sdf) throw new Error(`${this.id}: SDF scenes are not supported through the scene spec yet`);
    if (spec.materials?.length) throw new Error(`${this.id}: materials are not supported through the scene spec yet`);
    const unsupported = referenceUnsupported(spec);
    if (unsupported.length) throw new Error(`${this.id}: ${unsupported.join(', ')} are not supported (the solver is built from the CPU reference, which has no code for them); use avbd-world-3d`);
    const device = host?.device;
    if (!device) throw new Error(`${this.id}: needs a GPU device from the host`);
    const ref = toReference3D(spec);
    ref.dt = settings.dt;
    ref.iterations = settings.iterations;
    const n = spec.bodies.length, initial = initialBodyCount(spec);
    const headroom = settings.headroom ?? 0;
    if (typeof headroom !== 'number' || !Number.isInteger(headroom) || headroom < 0) throw new Error(`${this.id}: headroom must be a whole number of bodies`);
    const capacity = { contacts: n * 32, manifolds: n * 8, pairs: n * 32, colors: 32 };
    // Particles take the slots from the first multiple of COLOR_WG above the bodies (GpuSolver3D's region)
    const particles = spec.particles?.length ?? 0;
    const bodyCapacity = particles ? Math.ceil((n + headroom) / COLOR_WG) * COLOR_WG + particles : n + headroom;
    const targets = spec.targets ?? [];
    // Backends are a fixed, repeatable-run contract (docs/BACKEND_CONTRACT.md): clashing colours stay serial (STE-3768)
    const directPrimal = settings.directPrimal === true, sleep = settings.sleep === true, ccd = settings.ccd === true;
    const solver = new GpuSolver3D(device, ref, { clashFallback: 'serial', bodyCapacity, capacity, bodyBuffer: host?.bodyBuffer, ...(targets.length ? { maxTargets: targets.length } : {}),
      ...(directPrimal ? { directPrimal: true } : {}), ...(sleep ? { sleep: defaultSleep() } : {}), ...(ccd ? { ccdDynamic: true } : {}) });
    if (targets.length) {
      try {
        // Static targets: the spec's poses, written once. The elements are the reference's last
        // forces, made in spec order after the constraints, and joint slots follow its table forces
        solver.writeTargets(0, targets.flatMap((t) => [...t.position, ...t.rotation]));
        const elements = (spec.elements ?? []) as TwoEndedElementSpec[]; // (bending and aero elements, version 4, were refused above)
        const table = ref.forces.filter((f) => f instanceof Joint || f instanceof Spring || f instanceof DistanceConstraint);
        const made = ref.forces.slice(ref.forces.length - elements.length);
        elements.forEach((e, k) => {
          if (e.target !== undefined) solver.linkTarget(e.target, { joint: table.indexOf(made[k] as Joint) }, { position: e.anchors?.[0] ?? [0, 0, 0] });
        });
      } catch (error) {
        solver.destroy();
        throw error;
      }
    }
    if (typeof settings.margin === 'number') solver.params.contactMargin = settings.margin;
    if (typeof settings.startAtRest === 'boolean') solver.params.startAtRest = settings.startAtRest;
    if (ccd) solver.params.ccdMinSpeed = CCD_SWEEP / settings.dt;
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
      settings: { params: { ...solver.params }, capacity, adapt: false,
        resolvedCapacity: { contacts: solver.contactCapacity, manifolds: solver.manifoldCapacity, pairs: solver.pairCapacity, colors: solver.colorCap },
        ...(headroom ? { headroom } : {}), ...(directPrimal ? { directPrimal } : {}), ...(sleep ? { sleep: defaultSleep() } : {}), ...(ccd ? { ccd, ccdDynamic: true } : {}) },
      stateSize: 13,
      get bodyCount() { return solver.bodyCount + solver.particleCount; },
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
        const [raw, region] = await Promise.all([solver.readBodies(), particles ? solver.readParticles() : null]);
        const count = solver.bodyCount;
        const out = new Float64Array((count + solver.particleCount) * 13);
        const put = (from: Float32Array, o: number, i: number) => {
          out.set(from.subarray(o + B_POS, o + B_POS + 3), i * 13);
          out.set(from.subarray(o + B_ROT, o + B_ROT + 4), i * 13 + 3);
          out.set(from.subarray(o + B_VEL, o + B_VEL + 3), i * 13 + 7);
          out.set(from.subarray(o + B_ANGVEL, o + B_ANGVEL + 3), i * 13 + 10);
        };
        for (let i = 0; i < count; i++) put(raw, slotOf(i) * BODY_FLOATS, i);
        // A spec with particles neither spawns nor takes commands: the bodies are its starting ones
        for (let k = 0; k < solver.particleCount; k++) put(region!, k * BODY_FLOATS, count + k);
        return out;
      },
      capabilities: {
        counters: async () => ({ ...(await solver.readCounters()) }),
        contactEvents: {
          watch() {
            if (spec.spawns?.length) throw new Error(`${avbdGpu3D.id}: contact events with spawns are not supported`);
            // Every slot a pair can name: particle slots stay unwatched, so their contacts never report
            watch ??= new ContactWatch(device, solver.bodyBuffer, particles ? solver.bodyCapacity : n, capacity.manifolds, n * 8);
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
        ...(directPrimal || sleep ? { prime: async () => { await solver.readCounters(); } } : {}),
        // Bodies added after the particles would come after them in the reference's order, not here
        ...(particles ? {} : { commands: gpuCommands3D(spec, solver, slotOf) }),
      },
      dispose() {
        watch?.destroy();
        solver.destroy();
      },
    };
  },
};

/**
 * The 3D GPU solver through the public World (D2-7, docs/SCENE_SPEC.md version 3): the spec is loaded
 * with the World's own calls (src/scene/world3d.ts), so it runs every feature a spec can describe: capsules,
 * hinges with limits and a motor, particle sets, distance and attachment elements, target tracks and
 * groups, drives, pins and skinned attachments, and `particleContactDistance`. Its state is the bodies
 * then the particles, read back through `World.read`. It refuses what `loadSceneIntoWorld` refuses
 * (hulls, sails, SDF fields, materials, spawns, ...), and takes no extra settings. It makes its own
 * device buffers (`bodyBuffer` from the host is refused) and has no commands, rays or contact events yet.
 */
export const avbdWorld3D: BackendFactory = {
  id: 'avbd-world-3d', dimension: '3d', needsDevice: true,
  async create(input, settings, host) {
    check(settings);
    const spec = spec3D(input, this.id);
    const { dt, iterations, ...extra } = settings;
    for (const k of Object.keys(extra)) throw new Error(`${this.id}: unknown setting ${k}`);
    const device = host?.device;
    if (!device) throw new Error(`${this.id}: needs a GPU device from the host`);
    if (host.bodyBuffer) throw new Error(`${this.id}: the World owns its body buffer; a host body buffer is not supported`);
    // As the GPU backend: a repeatable-run contract, so serial (createSceneWorld's default, stated here)
    const scene = await createSceneWorld(spec, { device, dt, iterations, clashFallback: 'serial' });
    const world = scene.world;
    const count = spec.bodies.length + (spec.particles?.length ?? 0);
    return {
      settings: { dt, iterations, maxBodies: Math.max(1, spec.bodies.length), maxParticles: spec.particles?.length ?? 0, maxTargets: spec.targets?.length ?? 0, particleContactDistance: world.particleContactDistance },
      stateSize: 13,
      bodyCount: count,
      step: () => scene.step(),
      complete: () => device.queue.onSubmittedWorkDone(),
      snapshot: () => scene.snapshot(),
      capabilities: { counters: async () => ({ ...(await world.solver.readCounters()) }) },
      dispose: () => world.destroy(),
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
    if (hasDeformables(spec)) refuse('particles, elements, materials or targets');
    if (hasSkeletonFeatures(spec)) refuse(`version 3 features (${skeletonFeatures(spec).join(', ')})`);
    const v4 = worldFeaturesAlongZ(spec);
    if (v4.length) refuse(`version 4 features (${v4.join(', ')})`);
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
    const world = new RAPIER.World({ x: 0, y: 0, z: gravityAlongZ(spec)! }); // a vector off z was refused above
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

export const backends: readonly BackendFactory[] = [avbdGpu3D, avbdReference3D, avbdReference2D, avbdWorld3D, rapier3D];

export function backend(id: string): BackendFactory {
  const found = backends.find((b) => b.id === id);
  if (!found) throw new Error(`unknown backend ${id}; choose ${backends.map((b) => b.id).join(', ')}`);
  return found;
}
