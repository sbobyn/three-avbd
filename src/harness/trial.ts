// The trial record (docs/BACKEND_CONTRACT.md): one shape for "this scene, on this backend, with
// these settings, measured this way, gave this". A trial definition is plain data, so a list of
// them replaces a one-off script; the record carries what is needed to run it again.
// Dev-only: not part of the package.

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

export type MetricId = keyof typeof METRICS;
export const metricIds = Object.keys(METRICS) as MetricId[];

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
    const stepMs: number[] = [];
    for (let i = 0; i < def.steps; i++) {
      const t = clock();
      b.step();
      await b.complete();
      stepMs.push(clock() - t);
    }
    const ctx: MetricContext = { def, backend: b, clock, final: await b.snapshot(), stepMs };
    for (const m of def.metrics) record.results[m] = await METRICS[m](ctx);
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
