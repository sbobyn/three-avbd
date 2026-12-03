// A trial record as a JSON file: its deterministic name, its text, and reading it back with a
// check of every field. No Node imports, so a page can use it too; writing to disk is
// ./trial-write.ts. Dev-only: not part of the package.

import { metricIds, TRIAL_SCHEMA, type TrialRecord } from './trial.ts';

const fail = (path: string, want: string): never => { throw new Error(`trial record: ${path} must be ${want}`); };
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const object = (v: unknown, path: string): Record<string, unknown> => isObject(v) ? v : fail(path, 'an object');
const text = (v: unknown, path: string): string => typeof v === 'string' ? v : fail(path, 'a string');
const finite = (v: unknown, path: string): number => typeof v === 'number' && Number.isFinite(v) ? v : fail(path, 'a finite number');
const whole = (v: unknown, path: string, min: number): number => Number.isInteger(v) && (v as number) >= min ? v as number : fail(path, `a whole number of at least ${min}`);
const orNull = <T>(v: unknown, path: string, read: (v: unknown, path: string) => T): T | null => v === null ? null : read(v, path);

/** JSON with object keys in sorted order, so equal data always gives equal text. */
const canonical = (v: unknown): string => JSON.stringify(v, (_, x) => isObject(x) ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)) : x);

/** FNV-1a of the text as eight hex digits (the hash trial.ts's final-state metric uses). */
function fnv(s: string): string {
  let h = 0x811c9dc5;
  for (const byte of new TextEncoder().encode(s)) h = Math.imul(h ^ byte, 16777619);
  return (h >>> 0).toString(16).padStart(8, '0');
}

const slug = (s: string): string => s.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'trial';

/**
 * The file name for a record, from the record alone: when it ran, the trial id, a hash of the
 * trial definition (so reruns of one definition sort together) and the short revision
 * (`-dirty` when the tree had changes). The same record always gets the same name.
 */
export function trialFileName(record: TrialRecord): string {
  const { trial, environment: env } = record;
  const stamp = env.date.replace(/[^0-9TZ]/g, '') || 'undated';
  const revision = env.revision ? `${slug(env.revision.slice(0, 7))}${env.dirty ? '-dirty' : ''}` : 'norev';
  return `${stamp}_${slug(trial.id)}_${fnv(canonical(trial))}_${revision}.json`;
}

/**
 * Check parsed JSON field by field and return it as a record. A number a run could not
 * represent (NaN, ±Infinity) is `null` in the file and comes back as NaN: that is lossy by
 * design, and the `final-state` metric's `finite` flag says when it happened.
 */
export function validateTrialRecord(value: unknown): TrialRecord {
  const r = object(value, 'record');
  if (r.schema !== TRIAL_SCHEMA) throw new Error(`trial record: schema ${String(r.schema)} is not supported (this reader knows ${TRIAL_SCHEMA})`);

  const t = object(r.trial, 'trial');
  text(t.id, 'trial.id') || fail('trial.id', 'not empty');
  text(t.scene, 'trial.scene');
  text(t.backend, 'trial.backend');
  if (t.options !== undefined) for (const [k, v] of Object.entries(object(t.options, 'trial.options'))) finite(v, `trial.options.${k}`);
  const settings = object(t.settings, 'trial.settings');
  if (!(finite(settings.dt, 'trial.settings.dt') > 0)) fail('trial.settings.dt', 'positive');
  whole(settings.iterations, 'trial.settings.iterations', 1);
  for (const [k, v] of Object.entries(settings)) if (typeof v !== 'number' && typeof v !== 'boolean') fail(`trial.settings.${k}`, 'a number or boolean');
  whole(t.lead, 'trial.lead', 0);
  whole(t.steps, 'trial.steps', 1);
  if (!Array.isArray(t.metrics) || !t.metrics.length || new Set(t.metrics).size !== t.metrics.length || t.metrics.some((m) => !metricIds.includes(m))) {
    fail('trial.metrics', `a list of distinct metrics among ${metricIds.join(', ')}`);
  }

  if (r.status !== 'completed' && r.status !== 'failed') fail('status', 'completed or failed');
  if (r.status === 'failed' && typeof r.error !== 'string') fail('error', 'a string when the trial failed');
  if (r.status === 'completed' && r.error !== undefined) fail('error', 'absent when the trial completed');
  text(r.sceneHash, 'sceneHash');
  whole(r.bodies, 'bodies', 0);
  if (r.backendSettings !== null) object(r.backendSettings, 'backendSettings');
  finite(r.buildMs, 'buildMs');

  const results: TrialRecord['results'] = {};
  for (const [id, numbers] of Object.entries(object(r.results, 'results'))) {
    if (!metricIds.includes(id as never) || !(t.metrics as string[]).includes(id)) fail(`results.${id}`, 'a metric the trial asked for');
    results[id as keyof TrialRecord['results']] = Object.fromEntries(Object.entries(object(numbers, `results.${id}`)).map(([k, v]) => [k, v === null ? NaN : finite(v, `results.${id}.${k}`)]));
  }
  if (r.status === 'completed') for (const m of t.metrics as string[]) if (!(m in results)) fail(`results.${m}`, 'present for a completed trial');

  let series: TrialRecord['series'];
  if (r.series !== undefined) {
    series = {};
    for (const [id, named] of Object.entries(object(r.series, 'series'))) {
      if (!(id in results)) fail(`series.${id}`, 'a metric with results');
      series[id as keyof NonNullable<TrialRecord['series']>] = Object.fromEntries(Object.entries(object(named, `series.${id}`)).map(([k, values]) => {
        if (!Array.isArray(values) || values.length !== t.steps) fail(`series.${id}.${k}`, `a list of one number per measured step (${String(t.steps)})`);
        return [k, (values as unknown[]).map((v, i) => (v === null ? NaN : finite(v, `series.${id}.${k}[${i}]`)))];
      }));
    }
  }

  const e = object(r.environment, 'environment');
  text(e.date, 'environment.date');
  for (const k of ['revision', 'adapter', 'runner'] as const) orNull(e[k], `environment.${k}`, text);
  if (e.dirty !== undefined && e.dirty !== null && typeof e.dirty !== 'boolean') fail('environment.dirty', 'a boolean or null');
  if (e.gitProvenance !== undefined) text(e.gitProvenance, 'environment.gitProvenance');

  return { ...(r as unknown as TrialRecord), results, ...(series ? { series } : {}) };
}

/** The file's text. It reads the text back first, so a record that would not parse is never written. */
export function encodeTrialRecord(record: TrialRecord): string {
  const body = `${JSON.stringify(record, null, 2)}\n`;
  parseTrialRecord(body);
  return body;
}

export function parseTrialRecord(body: string): TrialRecord {
  return validateTrialRecord(JSON.parse(body));
}
