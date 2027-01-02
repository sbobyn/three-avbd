// One-way Stable Cosserat Rods. World owns the clock and device, each set owns
// its state. Keep public handles separate from the internal step/remove hooks.
import { StrandSolver, type StrandGroom, type StrandCollider } from '../hair/strand-solver.ts';
import { prepareStrandContacts, type StrandContacts, type StrandContactOptions, type StrandContactCounters } from '../hair/strand-contact.ts';
import { MAX_STRAND_COLLIDERS } from '../hair/strand-wgsl.ts';
import { unitScale, type WorldUnits } from '../avbd3d/gpu/units.ts';
import type { Body, World, Vec3, Quat } from './world.ts';

export type { StrandContactCounters } from '../hair/strand-contact.ts';
export type StrandSelfContactOptions = Omit<StrandContactOptions, 'positions' | 'verts' | 'dt'>;

export interface StrandPose { position: Vec3; rotation: Quat }
export interface StrandObstacle {
  a: Vec3;
  /** Omit for a sphere. */
  b?: Vec3;
  radius: number;
  /** Endpoints follow the root frame in local coordinates. Default false (world space). */
  attached?: boolean;
}
export interface StrandOptions extends Omit<StrandGroom, 'head'> {
  /** Rest pose of the shared root frame. Positions are always in world space. */
  pose?: StrandPose;
  /** Drive this frame from the solved body on the GPU. Pose defaults to its last known pose. */
  parent?: Body;
  colliders?: readonly StrandObstacle[];
  /** Optional guide/guide velocity contacts within this set. Radius represents a lock, separate from obstacle contactRadius. */
  selfContact?: StrandSelfContactOptions;
  contactRadius?: number;
  friction?: number;
  /** Revisit overlapping obstacles after friction on the last iteration of each substep. Default false. */
  refineContacts?: boolean;
  damping?: number;
  substeps?: number;
  iterations?: number;
  /** Optional caller-owned storage, one vec4f per vertex. */
  positionBuffer?: GPUBuffer;
}
export interface StrandRead {
  step: number;
  /** Packed xyz and mass. */
  positions: Float32Array;
  /** Packed xyz and internal history. */
  velocities: Float32Array;
  /** xyzw per segment, one unused final slot per strand. */
  orientations: Float32Array;
}
export interface StrandSet {
  readonly alive: boolean;
  readonly count: number;
  readonly verts: number;
  /** Borrow for rendering, never destroy or write while attached. */
  readonly positionBuffer: GPUBuffer;
  /** Coalesced until the next step or update that actually advances. */
  moveTo(pose: StrandPose): void;
  setColliders(colliders: readonly StrandObstacle[]): void;
  read(): Promise<StrandRead>;
  /** Last contact dispatch for this set. Returns null without selfContact. No implicit readback. */
  readContactCounters(): Promise<StrandContactCounters | null>;
  remove(): void;
}

function check(ok: boolean, what: string): asserts ok {
  if (!ok) throw new RangeError('Strands: invalid ' + what);
}
function scalar(x: number, name: string, min = 0, max = 1e6) {
  check(Number.isFinite(x) && x >= min && x <= max, name);
  return x;
}
/** A number checked in the World's units (WorldOptions.units): `unit` is what 1 of it is there. */
function measure(x: number, unit: number, name: string, min = 0) {
  scalar(x / unit, name, min);
  return x;
}
function vector(v: Vec3, metre: number): Vec3 {
  check(v?.length === 3, 'vector');
  return [measure(v[0], metre, 'x', -1e6), measure(v[1], metre, 'y', -1e6), measure(v[2], metre, 'z', -1e6)];
}
function copyPose(p: StrandPose, metre = 1): StrandPose {
  const q = p.rotation;
  check(q?.length === 4 && [q[0],q[1],q[2],q[3]].every(Number.isFinite), 'rotation');
  const len = Math.hypot(...q);
  check(len > 0 && Number.isFinite(len), 'rotation');
  return { position: vector(p.position, metre), rotation: [q[0]/len,q[1]/len,q[2]/len,q[3]/len] };
}
function obstacles(input: readonly StrandObstacle[], metre = 1): StrandCollider[] {
  check(Array.isArray(input) && input.length <= MAX_STRAND_COLLIDERS, 'collider list');
  return Array.from(input, c => {
    check(c.attached === undefined || typeof c.attached === 'boolean', 'attached');
    return { a: vector(c.a, metre), b: vector(c.b === undefined ? c.a : c.b, metre), radius: measure(c.radius, metre, 'radius'), attached: c.attached ?? false };
  });
}

export function validateStrandDt(dt: number, units?: WorldUnits | null) {
  scalar(dt / (units?.time ?? 1), 'World.dt', 1e-6, 1);
}

export function prepareStrands(o: StrandOptions, dt: number, limit: number, units?: WorldUnits | null) {
  validateStrandDt(dt, units);
  const { length: metre, mass: kilogram, time: second } = units ?? { length: 1, mass: 1, time: 1 };
  const force = units ? unitScale(units, 1, 1, -2) : 1, bend = units ? unitScale(units, 3, 1, -2) : 1;
  const { positions, masses, verts, stretchShear, bendTwist, positionBuffer } = o;
  check(Number.isInteger(verts) && verts >= 2 && verts <= 64, 'verts');
  check(positions instanceof Float32Array && masses instanceof Float32Array, 'positions or masses');
  const count = positions.length / (3 * verts);
  check(Number.isInteger(count) && count > 0 && masses.length === count * verts, 'groom size');
  const bytes = masses.length * 16;
  check(bytes <= limit, 'storage size');
  if (positionBuffer !== undefined) {
    const required = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    check(positionBuffer.size === bytes && (positionBuffer.usage & required) === required && positionBuffer.mapState === 'unmapped', 'positionBuffer');
  }
  for (let i = 0; i < masses.length; i++) {
    measure(masses[i], kilogram, 'mass', i % verts ? 1e-15 : 0);
    const k = 3*i;
    for (let j = k; j < k+3; j++) measure(positions[j], metre, 'position', -1e6);
    if (i % verts) check(Math.hypot(positions[k]-positions[k-3], positions[k+1]-positions[k-2], positions[k+2]-positions[k-1]) >= 1e-6 * metre, 'segment length');
  }
  for (const [v, unit] of [[stretchShear, force], [bendTwist, bend]] as const) {
    if (typeof v === 'number') measure(v, unit, 'material', 1e-15);
    else {
      check(v instanceof Float32Array && v.length === count, 'per-strand material');
      for (const x of v) measure(x, unit, 'material', 1e-15);
    }
  }
  const substeps = o.substeps === undefined ? Math.min(64, Math.ceil(dt / second * 960)) : o.substeps;
  check(o.refineContacts === undefined || typeof o.refineContacts === 'boolean', 'refineContacts');
  const iterations = o.iterations === undefined ? 8 : o.iterations;
  check(Number.isInteger(substeps) && substeps >= 1 && substeps <= 64, 'substeps (1–64)');
  check(Number.isInteger(iterations) && iterations >= 1 && iterations <= 64, 'iterations');
  const head = copyPose(o.pose === undefined ? { position: [0,0,0], rotation: [0,0,0,1] } : o.pose, metre);
  return {
    groom: { positions, masses, verts, stretchShear, bendTwist, head },
    options: { units, refineContacts: o.refineContacts, frameDt: dt, substeps, iterations, timestamps: false, positions: positionBuffer,
      contactRadius: measure(o.contactRadius === undefined ? 0 : o.contactRadius, metre, 'contactRadius'),
      friction: scalar(o.friction === undefined ? 0 : o.friction, 'friction'),
      damping: measure(o.damping === undefined ? 0 : o.damping, 1 / second, 'damping'),
      colliders: obstacles(o.colliders === undefined ? [] : o.colliders, metre) },
  };
}

// Only the library renderer may borrow segment orientations. A removed handle
// cannot be rebound, even if another set later occupies the same World.
export const strandSources = new WeakMap<StrandSet, { device: GPUDevice; solver: StrandSolver; releases: Set<() => void> }>();

export interface StrandGroup {
  handle: StrandSet;
  parent?: Body;
  step(remaining: number): void;
}

export function createStrands(world: World, o: StrandOptions, groups: Set<StrandGroup>): StrandSet {
  const device = world.device;
  const parent = o.parent;
  const input = parent && o.pose === undefined ? { ...o, pose: { position: parent.position, rotation: parent.rotation } } : o;
  const { groom, options } = prepareStrands(input, world.dt, Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize), world.units);
  const metre = world.units?.length ?? 1;
  if (options.positions) for (const g of groups) check(g.handle.positionBuffer !== options.positions, 'positionBuffer already in use');
  check(options.positions !== world.solver.bodyBuffer, 'body buffer alias');
  const contact = input.selfContact;
  if (contact !== undefined) {
    check(contact !== null && typeof contact === 'object' && !Array.isArray(contact), 'selfContact');
    const allowed = ['radius', 'strength', 'friction', 'maxSpeed', 'shell', 'maxBucket'];
    for (const key of Object.keys(contact)) check(allowed.includes(key), 'selfContact.' + key);
  }
  const bindContacts = contact === undefined ? undefined : prepareStrandContacts(device, {
    ...contact, positions: groom.positions, verts: groom.verts, dt: world.dt,
  });
  const solver = new StrandSolver({ ...options, device,
    parent: parent && { buffer: world.solver.bodyBuffer, index: parent.index },
  }, groom);
  let contacts: StrandContacts | undefined;
  try { contacts = bindContacts?.(solver.particles); }
  catch (error) { solver.destroy(); throw error; }
  let current = groom.head, target = current;
  let alive = true;
  function live() {
    world.assertLive('strands');
    if (!alive) throw new Error('Strands removed');
  }
  const releases = new Set<() => void>();
  const handle: StrandSet = {
    get alive() { return alive; },
    count: solver.strands,
    verts: solver.verts,
    get positionBuffer() { live(); return solver.positionBuffer; },
    moveTo(p) {
      live();
      if (parent) throw new Error('Strands: move the parent body instead');
      target = copyPose(p, metre);
    },
    setColliders(input) { live(); solver.configure({ colliders: obstacles(input, metre) }); },
    async read() {
      live();
      const step = world.stepCount;
      const { pos, vel, quat } = await solver.read();
      live();
      return { step, positions: pos, velocities: vel, orientations: quat };
    },
    async readContactCounters() {
      live();
      if (!contacts) return null;
      const counters = await contacts.readCounters();
      live();
      return counters;
    },
    remove() {
      if (!alive) return;
      alive = false;
      groups.delete(group);
      strandSources.delete(handle);
      try {
        for (const release of releases) release();
      } finally {
        contacts?.destroy();
        solver.destroy();
      }
    },
  };
  const group: StrandGroup = {
    parent,
    handle: Object.freeze(handle),
    step(remaining) {
      if (parent && !parent.enabled) return;
      // Spread one animation target across every fixed step owed by update.
      if (remaining > 1 && current !== target) {
        const q = current.rotation, r = target.rotation;
        const sign = q.reduce((d,x,i) => d+x*r[i], 0) < 0 ? -1 : 1;
        current = copyPose({
          position: current.position.map((x,i) => x+(target.position[i]-x)/remaining) as Vec3,
          rotation: q.map((x,i) => x+(sign*r[i]-x)/remaining) as Quat,
        }, metre);
      } else current = target;
      solver.configure({ gravity: world.gravity, frameDt: world.dt });
      contacts?.setDt(world.dt);
      solver.step(current, contacts?.encode);
    },
  };
  strandSources.set(handle, { device, solver, releases });
  groups.add(group);
  return group.handle;
}
