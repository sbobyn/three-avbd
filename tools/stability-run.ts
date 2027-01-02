// G7 hardware runner. S1 supplies the comparison manifests, exact final replay and geometric checks.
// The World cases also compare a batched run against a fresh per-step readback, without timing either.
import { createAdapter } from '../src/comparison/adapters.ts';
import { sanitizeMessage } from '../src/comparison/interlocking-trial.ts';
import { STATE_SIZE } from '../src/comparison/quality.ts';
import { runOne } from '../src/comparison/run.ts';
import { specHash } from '../src/comparison/scenes.ts';
import { World, type Vec3 } from '../src/lib/world.ts';
import { declaredOptions, QUATERNION_NORM_TOLERANCE, type ConfigId, type GpuSession } from './qualification-core.ts';
import {
  ARM_X, ARM_Y, FLIGHT_STEPS, G, LoadTrace, loadScene, matchedDepth, PHASES, PIVOT, RATES, RATIOS,
  RateTrace, SECONDS, SHAPES, SIDE, SPEEDS, spreads, STEPS, WallTrace, type LoadScene, type Shape, type Witness,
} from './stability-core.ts';

export const WORLD = { maxBodies: 8, iterations: 10, contactMargin: 0.01 } as const;
export const WALL_STORAGE = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;
// World refuses restitution with fixed storage. Request the same initial contact budgets.
export const RATE_STORAGE = {
  growth: 'adaptive', perBody: { pairs: 512, contacts: 1024, manifolds: 512 },
} as const;
const TIMEOUT = 300_000;
type Capacity = { pairs: number; contacts: number; manifolds: number; colors?: number };

export function validateState(state: Float64Array, n: number) {
  if (state.length !== n * STATE_SIZE || !state.every(Number.isFinite)) throw new Error('Missing or non-finite body state');
  for (let o = 3; o < state.length; o += STATE_SIZE) {
    if (Math.abs(Math.hypot(...state.subarray(o, o + 4)) - 1) > QUATERNION_NORM_TOLERANCE) {
      throw new Error('Invalid quaternion in body ' + (o - 3) / STATE_SIZE);
    }
  }
}

export class Audit {
  steps = 0;
  peakPairs = 0;
  peakContacts = 0;
  peakManifolds = 0;
  peakCcdCapped = 0;
  capacity?: Capacity;

  recordCapacity(capacity: Capacity) {
    for (const key of ['pairs', 'contacts', 'manifolds', 'colors'] as const) {
      const n = capacity[key];
      if (key === 'colors' && n === undefined && this.capacity?.colors === undefined) continue;
      if (!Number.isSafeInteger(n) || !n || n < 0 || (this.capacity && this.capacity[key] !== n)) {
        throw new Error('Missing or changed capacity for ' + key);
      }
    }
    this.capacity = capacity;
  }

  inspect(counters: object) {
    const c = counters as Record<string, number>;
    this.steps++;
    for (const key of ['overflow', 'clashes', 'overflowSteps', 'stepHeld', 'heldSteps']) {
      if (c[key] !== 0 && (key === 'overflow' || key === 'clashes' || key in c)) {
        throw new Error(`Replay step ${this.steps}: ${key}=${c[key]}`);
      }
    }
    for (const key of ['pairs', 'contacts', 'manifolds']) {
      if (!Number.isSafeInteger(c[key]) || c[key] < 0) throw new Error('Invalid counter ' + key);
    }
    this.peakPairs = Math.max(this.peakPairs, c.pairs);
    this.peakContacts = Math.max(this.peakContacts, c.contacts);
    this.peakManifolds = Math.max(this.peakManifolds, c.manifolds);
    this.peakCcdCapped = Math.max(this.peakCcdCapped, c.ccdReachCapped ?? 0);
  }
}

type Context = { gpu: GpuSession; audit: Audit; guard(): void };

async function loads({ gpu, audit, guard }: Context, name: LoadScene, config: ConfigId, ratio: number, fromA: Witness[]) {
  const scene = loadScene(name, ratio);
  const trace = new LoadTrace();
  const matches: ReturnType<typeof matchedDepth>[] = [];
  const options = { ...declaredOptions('avbd', config), steps: STEPS, timeoutMs: TIMEOUT };
  // runOne calls inspect() before each replay snapshot. The initial and repeated final reads
  // have no inspection and must not enter the trace.
  const factory: typeof createAdapter = async (...args) => {
    const adapter = await createAdapter(...args);
    try {
      audit.recordCapacity((adapter.settings as { resolvedCapacity: Capacity }).resolvedCapacity);
    } catch (e) { adapter.destroy(); throw e; }
    let pending = false;
    return { ...adapter,
      async inspect() {
        const counters = await adapter.inspect();
        audit.inspect(counters);
        pending = true;
        return counters;
      },
      async snapshot() {
        const state = await adapter.snapshot();
        validateState(state, scene.bodies.length);
        if (pending) {
          pending = false;
          trace.add(scene, state);
          for (const a of fromA) if (a.step === audit.steps) matches.push(matchedDepth(scene, state, a));
        }
        return state;
      },
    };
  };
  const r = await runOne('avbd', scene, 0, options, gpu.device, guard, factory);
  const summary = trace.summary(scene, r, options.avbdMargin);
  if (audit.steps !== STEPS || matches.length !== fromA.length) throw new Error('Incomplete replay observations');
  return { ...summary, scene: name, config, ratio, hash: r.hash, specHash: specHash(scene),
    bodies: r.bodies, margin: options.avbdMargin, ...(fromA.length ? { matches } : {}) };
}

function stateOf(world: World) {
  const bodies = world.bodies;
  const state = new Float64Array(bodies.flatMap(b => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity]));
  validateState(state, bodies.length);
  return state;
}

export function checkReplay(first: Float64Array, second: Float64Array) {
  if (first.length !== second.length || !first.every((v, i) => Object.is(v, second[i]))) {
    throw new Error('Batched and inspected final states differ');
  }
}

async function worldTrial({ gpu, audit, guard }: Context, hz: number, steps: number, ccd: boolean,
  storage: typeof WALL_STORAGE | typeof RATE_STORAGE, build: (w: World) => () => void) {
  let endpoint: Float64Array | undefined;
  for (const replay of [false, true]) {
    const w = await World.create({ ...WORLD, storage, device: gpu.device, dt: 1 / hz, gravity: [0, -G, 0],
      restitutionCombine: 'max', ccd: ccd ? { minSpeed: 2 } : null });
    try {
      const sample = build(w);
      audit.recordCapacity(w.contactStorage.capacity);
      for (let step = 1; step <= steps; step++) {
        guard();
        w.step();
        if (replay) {
          await w.read();
          audit.inspect(await w.solver.readCounters());
          stateOf(w);
          sample();
        } else if (step % 10 === 0) await gpu.settle();
        if (w.error) throw w.error;
      }
      if (!replay) await w.read();
      audit.recordCapacity(w.contactStorage.capacity);
      const state = stateOf(w);
      if (!replay) endpoint = state;
      else checkReplay(endpoint!, state);
    } finally { w.destroy(); }
  }
  if (audit.steps !== steps) throw new Error('Incomplete World replay');
}

async function wall(ctx: Context, shape: Shape, speed: number, phase: number, ccd: boolean) {
  const trace = new WallTrace();
  await worldTrial(ctx, 60, FLIGHT_STEPS, ccd, WALL_STORAGE, w => {
    w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    w.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
    const shot: { position: Vec3; velocity: Vec3 } = { position: [2 + phase * speed / 60, 2, 0], velocity: [-speed, 0, 0] };
    const body = shape === 'sphere' ? w.addSphere({ ...shot, radius: 0.05 })
      : shape === 'box' ? w.addBox({ ...shot, size: [0.1, 0.1, 0.1] })
      : w.addCapsule({ ...shot, radius: 0.05, halfLength: 0.1 });
    if (!body) throw new Error('Projectile did not fit');
    return () => trace.add(body, shape, speed);
  });
  const protection = trace.summary();
  return { shape, speed, phase, ccd, ...protection, ...(!ccd ? { controlCrossed: trace.crossed } : {}) };
}

async function rate(ctx: Context, hz: number) {
  const trace = new RateTrace();
  await worldTrial(ctx, hz, SECONDS * hz, false, RATE_STORAGE, w => {
    w.addBox({ size: [24, 1, 24], position: [0, -0.5, 0], fixed: true });
    const rest = w.addBox({ size: [1, 1, 1], position: [-3, 0.5, 0] })!;
    const ball = w.addSphere({ radius: 0.5, position: [3, 2.5, 0], restitution: 0.7 })!;
    const bob = w.addBox({ size: [SIDE, SIDE, SIDE], position: [ARM_X, PIVOT[1] - ARM_Y, 0] })!;
    w.addWorldJoint(bob, { anchorWorld: [...PIVOT], anchorBody: [-ARM_X, ARM_Y, 0] });
    return () => trace.add(hz, rest, ball, bob);
  });
  return trace.summary(hz);
}

type Observed = { verdict: string; controlCrossed?: boolean; first120?: { verdict: string } };
export type Row = Observed & { id: string; audit?: Audit; error?: string };

/** A negative control must cross. Its protection verdict still says fail. */
export function acceptable(row: Observed) {
  return row.controlCrossed ?? (row.verdict === 'pass' && (!row.first120 || row.first120.verdict === 'pass'));
}

export async function runStability(gpu: GpuSession, rows: Row[]) {
  async function trial<T extends Observed>(id: string, run: (ctx: Context) => Promise<T>) {
    gpu.guard();
    const audit = new Audit();
    const start = performance.now();
    const guard = () => {
      gpu.guard();
      if (performance.now() - start > TIMEOUT) throw new Error('Trial timed out');
    };
    try {
      const result = await run({ gpu, audit, guard });
      await gpu.settle();
      guard();
      rows.push({ id, audit, ...result });
      return result;
    } catch (e) {
      rows.push({ id, audit, verdict: 'error', error: sanitizeMessage(e) });
      gpu.guard(); // a lost device invalidates the session, not just this row
    }
  }
  for (const name of ['stack-heavy', 'chain-heavy', 'rest-grid-100', 'sphere-pile-hcp-100'] as const) {
    for (const ratio of name.endsWith('-heavy') ? RATIOS : [1]) {
      let fromA: Witness[] = [];
      for (const config of ['A', 'B'] as const) {
        if (config === 'B' && name === 'chain-heavy') continue;
        const id = [name, ratio, config].join('/');
        const row = await trial(id, ctx => loads(ctx, name, config, ratio, fromA));
        if (row?.first120 && config === 'A') {
          fromA = [row.first120.witness, row.witness].filter((a): a is Witness => !!a);
        }
      }
    }
  }
  for (const ccd of [false, true]) for (const shape of SHAPES) for (const speed of SPEEDS) for (const phase of PHASES) {
    await trial(['wall', ccd ? 'on' : 'off', shape, speed, phase].join('/'), ctx => wall(ctx, shape, speed, phase, ccd));
  }
  const rates = [];
  for (const hz of RATES) {
    const row = await trial('rate/' + hz, ctx => rate(ctx, hz));
    if (row) rates.push(row);
  }
  rows.push({ id: 'spreads', ...spreads(rates) });
}
