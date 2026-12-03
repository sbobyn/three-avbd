// The trial record (docs/BACKEND_CONTRACT.md): one shape for "this scene, on this backend, with
// these settings, measured this way, gave this". A trial definition is plain data, so a list of
// them replaces a one-off script; the record carries what is needed to run it again.
// Dev-only: not part of the package.

import { contactQuality } from '../comparison/contact-quality.ts';
import type { Scene } from '../comparison/scenes.ts';
import { sceneHash, type SceneSpec } from '../scene/spec.ts';
import { backend, type Backend, type BackendHost, type BackendSettings } from './backend.ts';
import { sceneDef } from './scenes.ts';

export const TRIAL_SCHEMA = 1;

export interface TrialDef {
  /** Unique among the trials it is listed with. */
  id: string;
  /** A scene id from ./scenes.ts, and options over its defaults. */
  scene: string;
  options?: Record<string, number>;
  /** A backend id from ./backend.ts, and its settings. */
  backend: string;
  settings: BackendSettings;
  /** Steps before measuring starts, then steps measured. */
  lead: number;
  steps: number;
  metrics: MetricId[];
}

/** What a metric sees: the backend after the lead-in, and a way to run the measured steps. */
interface MetricContext {
  def: TrialDef;
  backend: Backend;
  spec: SceneSpec;
  /** State after the lead-in (taken only when a metric reads every step). */
  initial: Float64Array;
  clock: () => number;
  /** State after the measured steps (taken once, shared by the metrics). */
  final: Float64Array;
  /** Wall time of each measured step in ms, each waited to completion. */
  stepMs: number[];
}

const median = (v: number[]): number => [...v].sort((a, b) => a - b)[v.length >> 1];

const METRICS = {
  /** Wall time per step, each step waited to completion: what one step costs in isolation. */
  timing: ({ stepMs }: MetricContext) => ({
    medianStepMs: median(stepMs), meanStepMs: stepMs.reduce((a, b) => a + b, 0) / stepMs.length, maxStepMs: Math.max(...stepMs),
  }),
  /** The final state: whether it is finite, how fast the fastest body moves, and a hash for exact repeats. */
  'final-state': ({ final, backend: b }: MetricContext) => {
    const size = b.stateSize, linear = size === 13 ? [7, 8, 9] : [3, 4];
    let maxSpeed = 0, h = 0x811c9dc5;
    const bytes = new Uint8Array(final.buffer, final.byteOffset, final.byteLength);
    for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 16777619);
    for (let i = 0; i < final.length; i += size) maxSpeed = Math.max(maxSpeed, Math.hypot(...linear.map((k) => final[i + k])));
    return { bodies: final.length / size, finite: final.every(Number.isFinite) ? 1 : 0, maxSpeed, stateHash: h >>> 0 };
  },
  /** The backend's own counters after the last step (pairs, contacts, overflow), where it has them. */
  counters: async ({ backend: b, def }: MetricContext) => {
    if (!b.capabilities.counters) throw new Error(`trial ${def.id}: backend ${def.backend} has no counters`);
    return b.capabilities.counters();
  },
} satisfies Record<string, (ctx: MetricContext) => Record<string, number> | Promise<Record<string, number>>>;

/** A metric that reads the state after every measured step, not only the last. */
interface Observer {
  observe(state: Float64Array, step: number): void;
  finish(final: Float64Array): { numbers: Record<string, number>; series?: Record<string, number[]> };
}

const OBSERVED = {
  /**
   * How a scene comes to rest (3D, no spawns, boxes and spheres): the fastest body's speed at
   * every step, where it is fastest and when it first passes 0.1 and 1 m/s (0: never), the speed
   * distribution at the halfway step and at the end, and how far the top layer and the rest
   * fell. The starting state is the one after the lead-in; a body that ends more than 0.25 m
   * below where it started has fallen. Series `maxSpeed` is m/s per measured step.
   */
  settling({ def, backend: b, spec, initial }: Omit<MetricContext, 'final' | 'stepMs'>): Observer {
    if (b.stateSize !== 13 || spec.dimension !== '3d' || spec.spawns?.length || spec.bodies.some((x) => x.shape === 'hull')) {
      throw new Error(`trial ${def.id}: settling needs a 3D scene of boxes and spheres with no spawns`);
    }
    const bodies = spec.bodies, dynamic = bodies.flatMap((x, i) => (x.mass > 0 ? [i] : []));
    const speed = (x: Float64Array, i: number) => Math.hypot(x[i * 13 + 7], x[i * 13 + 8], x[i * 13 + 9]);
    const z = (x: Float64Array, i: number) => x[i * 13 + 2];
    const top = Math.max(...dynamic.map((i) => z(initial, i)));
    const topLayer = dynamic.filter((i) => z(initial, i) > top - 0.25);
    const distribution = (x: Float64Array) => {
      const v = dynamic.map((i) => speed(x, i)), sorted = [...v].sort((a, c) => a - c);
      return { median: sorted[Math.floor(sorted.length / 2)], above1cm: v.filter((s) => s > 0.01).length, above5cm: v.filter((s) => s > 0.05).length,
        kineticEnergy: dynamic.reduce((e, i, k) => e + 0.5 * bodies[i].mass * v[k] ** 2, 0) };
    };
    const half = Math.ceil(def.steps / 2), maxSpeed: number[] = [];
    let atHalf: ReturnType<typeof distribution> | undefined;
    return {
      observe(state, step) {
        maxSpeed.push(Math.max(...dynamic.map((i) => speed(state, i))));
        if (step === half) atHalf = distribution(state);
      },
      finish(final) {
        const peak = maxSpeed.reduce((best, v, i) => (v > maxSpeed[best] ? i : best), 0);
        const first = (limit: number) => maxSpeed.findIndex((s) => s > limit) + 1;
        const topZ = topLayer.map((i) => z(final, i)), fallen = dynamic.filter((i) => z(final, i) < z(initial, i) - 0.25).length;
        const end = distribution(final), mid = atHalf!;
        // The comparison evaluator reads shape, size and mass of each body; body 0 is the ground
        const depth = contactQuality({ bodies } as unknown as Scene, initial)?.maxDepth;
        return {
          numbers: {
            dynamicBodies: dynamic.length, initialMaxPairDepth: depth ?? NaN,
            peakMaxSpeed: maxSpeed[peak], peakStep: peak + 1, finalMaxSpeed: maxSpeed[maxSpeed.length - 1],
            'firstStepAbove0.1': first(0.1), firstStepAbove1: first(1),
            topLayerBodies: topLayer.length, topLayerInitialZ: top, topLayerFinalMinZ: Math.min(...topZ),
            topLayerFinalMeanZ: topZ.reduce((a, c) => a + c, 0) / topZ.length, topLayerFinalMaxZ: Math.max(...topZ),
            finalMaxZ: Math.max(...dynamic.map((i) => z(final, i))), fallen, toppled: fallen > 0 ? 1 : 0,
            halfStep: half, halfMedian: mid.median, halfAbove1cm: mid.above1cm, halfAbove5cm: mid.above5cm, halfKineticEnergy: mid.kineticEnergy,
            finalMedian: end.median, finalAbove1cm: end.above1cm, finalAbove5cm: end.above5cm, finalKineticEnergy: end.kineticEnergy,
          },
          series: { maxSpeed },
        };
      },
    };
  },
} satisfies Record<string, (ctx: Omit<MetricContext, 'final' | 'stepMs'>) => Observer>;

export type MetricId = keyof typeof METRICS | keyof typeof OBSERVED;
export const metricIds = [...Object.keys(METRICS), ...Object.keys(OBSERVED)] as MetricId[];

export interface TrialRecord {
  schema: typeof TRIAL_SCHEMA;
  trial: TrialDef;
  status: 'completed' | 'failed';
  error?: string;
  /** The scene as run: its spec hash and how many bodies it had at the start and end. */
  sceneHash: string;
  bodies: number;
  /** The settings the backend resolved and ran with. */
  backendSettings: object | null;
  buildMs: number;
  /** Per metric id, its numbers. */
  results: Partial<Record<MetricId, Record<string, number>>>;
  /** Per metric id, any per-step series it also produced (one value per measured step); absent when no metric makes one. */
  series?: Partial<Record<MetricId, Record<string, number[]>>>;
  /** Where and when it ran, as the host reports it. */
  environment: TrialEnvironment;
}

/** Facts only the host knows. Nothing here is detected: an unknown fact is null, never guessed. */
export interface TrialEnvironment {
  date: string;
  /** Source revision (commit) the trial ran from. */
  revision: string | null;
  /** GPU adapter description, for a GPU backend. */
  adapter: string | null;
  /** How it was run: a browser's user agent, or the headless script. */
  runner: string | null;
  /** Git provenance as the comparison reports record it (scripts/git-provenance.ts): whether the tree had uncommitted changes, and `git` or `unknown: <reason>`. Absent where the host did not say. */
  dirty?: boolean | null;
  gitProvenance?: string;
}

export interface TrialHost extends BackendHost {
  environment: TrialEnvironment;
  /** Milliseconds, monotonic (default performance.now). */
  clock?: () => number;
}

export function validateTrial(def: TrialDef): void {
  if (!def.id) throw new Error('trial: id is required');
  if (!Number.isInteger(def.lead) || def.lead < 0 || !Number.isInteger(def.steps) || def.steps < 1) throw new Error(`trial ${def.id}: lead must be a whole number and steps a positive one`);
  if (!def.metrics.length || def.metrics.some((m) => !metricIds.includes(m)) || new Set(def.metrics).size !== def.metrics.length) throw new Error(`trial ${def.id}: metrics must be unique and among ${metricIds.join(', ')}`);
  const scene = sceneDef(def.scene), factory = backend(def.backend);
  if (scene.dimension !== factory.dimension) throw new Error(`trial ${def.id}: scene ${def.scene} is ${scene.dimension} and backend ${def.backend} is ${factory.dimension}`);
}

/**
 * Run one trial: build the scene's spec, create the backend, step the lead-in, measure, and
 * always dispose. A failure while running is recorded in the result, not thrown; an invalid
 * definition throws before anything is built.
 */
export async function runTrial(def: TrialDef, host: TrialHost): Promise<TrialRecord> {
  validateTrial(def);
  const clock = host.clock ?? (() => performance.now());
  const record: TrialRecord = {
    schema: TRIAL_SCHEMA, trial: structuredClone(def), status: 'failed', sceneHash: '', bodies: 0, backendSettings: null, buildMs: 0, results: {},
    environment: { ...host.environment },
  };
  let b: Backend | undefined;
  try {
    const spec: SceneSpec = sceneDef(def.scene).spec(def.options);
    record.sceneHash = sceneHash(spec);
    record.bodies = spec.bodies.length;
    const started = clock();
    b = await backend(def.backend).create(spec, def.settings, host);
    await b.complete();
    record.buildMs = clock() - started;
    record.backendSettings = b.settings;
    for (let i = 0; i < def.lead; i++) b.step();
    await b.complete();
    const observed = def.metrics.filter((m): m is keyof typeof OBSERVED => m in OBSERVED);
    const initial = observed.length ? await b.snapshot() : new Float64Array(0);
    const running = b;
    const observers = observed.map((m) => [m, OBSERVED[m]({ def, backend: running, clock, spec, initial })] as const);
    const stepMs: number[] = [];
    for (let i = 0; i < def.steps; i++) {
      const t = clock();
      b.step();
      await b.complete();
      stepMs.push(clock() - t);
      if (observers.length) {
        const state = await b.snapshot();
        for (const [, o] of observers) o.observe(state, i + 1);
      }
    }
    const final = await b.snapshot();
    const ctx: MetricContext = { def, backend: b, clock, spec, initial, final, stepMs };
    for (const m of def.metrics) {
      const watcher = observers.find(([id]) => id === m)?.[1];
      if (watcher) {
        const { numbers, series } = watcher.finish(final);
        record.results[m] = numbers;
        if (series) (record.series ??= {})[m] = series;
      } else record.results[m] = await METRICS[m as keyof typeof METRICS](ctx);
    }
    record.status = 'completed';
  } catch (e) {
    record.error = e instanceof Error ? e.message : String(e);
  } finally {
    b?.dispose();
  }
  return record;
}

/** Run trials one after another (never at once: they share the host's device). */
export async function runTrials(defs: TrialDef[], host: TrialHost, log: (text: string) => void = () => {}): Promise<TrialRecord[]> {
  if (new Set(defs.map((d) => d.id)).size !== defs.length) throw new Error('trials: ids must be unique');
  defs.forEach(validateTrial);
  const records: TrialRecord[] = [];
  for (const def of defs) {
    log(`${def.id}: ${def.scene} on ${def.backend}`);
    records.push(await runTrial(def, host));
  }
  return records;
}
