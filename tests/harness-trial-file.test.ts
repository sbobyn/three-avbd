import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { encodeTrialRecord, parseTrialRecord, trialFileName, validateTrialRecord } from '../src/harness/trial-file.ts';
import { runTrial, validateTrial, type TrialDef, type TrialEnvironment, type TrialRecord } from '../src/harness/trial.ts';
import { readTrialRecord, writeTrialRecords } from '../src/harness/trial-write.ts';
import { trialSets } from '../src/harness/trials.ts';

const environment: TrialEnvironment = { date: '2026-12-02T10:11:12.345Z', revision: 'abcdef0123456789', adapter: null, runner: 'test', dirty: false, gitProvenance: 'git' };
const def = (over: Partial<TrialDef> = {}): TrialDef => ({
  id: 'Stack / ref', scene: 'comparison/rest-stack', backend: 'avbd-ref-3d', settings: { dt: 1 / 60, iterations: 4 }, lead: 2, steps: 5, metrics: ['timing', 'final-state'], ...over,
});
const record = (over: Partial<TrialDef> = {}, env: Partial<TrialEnvironment> = {}) => runTrial(def(over), { environment: { ...environment, ...env } });
const scratch = () => mkdtempSync(join(tmpdir(), 'trial-records-'));

test('a written record parses back to the same record and validates against the registries', async () => {
  const dir = scratch();
  try {
    const a = await record(), b = await record({ id: 'flat', scene: 'playground/2d/pyramid', backend: 'avbd-ref-2d', settings: { dt: 1 / 60, iterations: 10 } });
    assert.equal(a.status, 'completed', a.error);
    assert.equal(b.status, 'completed', b.error);
    const names = writeTrialRecords(dir, [a, b]);
    assert.deepEqual(readdirSync(dir).sort(), [...names].sort());
    const back = names.map((n) => readTrialRecord(join(dir, n)));
    assert.deepEqual(back, [a, b]);
    for (const r of back) validateTrial(r.trial);
    assert.equal(back[0].environment.revision, 'abcdef0123456789');
    assert.equal(back[0].environment.gitProvenance, 'git');
    assert.equal(parseTrialRecord(encodeTrialRecord(a)).results['final-state']!.stateHash, a.results['final-state']!.stateHash);
  } finally { rmSync(dir, { recursive: true }); }
});

test('file names are deterministic and tell records apart', async () => {
  const a = await record();
  assert.equal(trialFileName(a), trialFileName(await record()));
  assert.match(trialFileName(a), /^20261202T101112345Z_stack-ref_[0-9a-f]{8}_abcdef0\.json$/);
  assert.notEqual(trialFileName(a), trialFileName(await record({ steps: 6 })));
  assert.notEqual(trialFileName(a), trialFileName(await record({ id: 'Stack-ref' })), 'ids that slugify alike are different definitions, so the hash tells them apart');
  assert.match(trialFileName(await record({}, { dirty: true })), /_abcdef0-dirty\.json$/);
  assert.match(trialFileName(await record({}, { revision: null })), /_norev\.json$/);
  const reordered = { ...a, trial: { ...a.trial, settings: { iterations: 4, dt: 1 / 60 } } };
  assert.equal(trialFileName(reordered), trialFileName(a), 'key order does not change the name');
});

test('records are never overwritten, and nothing is written when any would clash', async () => {
  const dir = scratch();
  try {
    const a = await record(), b = await record({ id: 'second' });
    assert.throws(() => writeTrialRecords(dir, [a, a]), /two records would be written as/);
    assert.deepEqual(readdirSync(dir), []);
    writeTrialRecords(dir, [a]);
    assert.throws(() => writeTrialRecords(dir, [b, a]), /already exists/);
    assert.equal(readdirSync(dir).length, 1, 'the clash wrote nothing, not even the new record');
  } finally { rmSync(dir, { recursive: true }); }
});

test('a failed trial and a diverged run survive the file', async () => {
  const failed = await record({ backend: 'avbd-gpu-3d' });
  assert.equal(failed.status, 'failed');
  assert.deepEqual(parseTrialRecord(encodeTrialRecord(failed)), failed);
  const diverged = await record();
  diverged.results['final-state'] = { ...diverged.results['final-state']!, maxSpeed: NaN, finite: 0 };
  const back = parseTrialRecord(encodeTrialRecord(diverged));
  assert.ok(Number.isNaN(back.results['final-state']!.maxSpeed), 'NaN is null in the file and NaN again on reading');
  assert.equal(back.results['final-state']!.finite, 0);
});

test('reading refuses a record that is not valid, naming the field', async () => {
  const good = JSON.parse(encodeTrialRecord(await record()));
  const bad = (edit: (r: any) => void, pattern: RegExp) => {
    const r = structuredClone(good);
    edit(r);
    assert.throws(() => validateTrialRecord(r), pattern);
  };
  bad((r) => { r.schema = 2; }, /schema 2 is not supported/);
  bad((r) => { r.trial.steps = 0; }, /trial\.steps must be a whole number of at least 1/);
  bad((r) => { r.trial.metrics = ['speed']; }, /trial\.metrics/);
  bad((r) => { r.trial.settings.dt = 0; }, /trial\.settings\.dt must be positive/);
  bad((r) => { r.status = 'done'; }, /status/);
  bad((r) => { r.status = 'failed'; }, /error must be a string when the trial failed/);
  bad((r) => { r.error = 'x'; }, /error must be absent/);
  bad((r) => { delete r.results.timing; }, /results\.timing must be present/);
  bad((r) => { r.results.counters = { activeBodies: 1 }; }, /results\.counters must be a metric the trial asked for/);
  bad((r) => { r.results.timing.medianStepMs = 'fast'; }, /results\.timing\.medianStepMs/);
  bad((r) => { r.environment.revision = 7; }, /environment\.revision/);
  bad((r) => { r.environment.dirty = 'yes'; }, /environment\.dirty/);
  bad((r) => { delete r.environment; }, /environment must be an object/);
  assert.throws(() => parseTrialRecord('{'), SyntaxError);
  assert.throws(() => parseTrialRecord('[]'), /record must be an object/);
});

test('the runner writes records for a named set, with provenance and no overwrite', () => {
  const dir = scratch(), root = fileURLToPath(new URL('..', import.meta.url));
  try {
    const run = (...extra: string[]) => spawnSync(process.execPath, ['--experimental-transform-types', '--no-warnings', 'scripts/run-trials.ts', ...extra], { cwd: root, encoding: 'utf8' });
    const first = run('smoke', '--out', dir, '--machine', 'test machine');
    assert.equal(first.status, 0, first.stderr + first.stdout);
    const names = readdirSync(dir);
    assert.equal(names.length, trialSets.smoke.length);
    const records = names.map((n) => readTrialRecord(join(dir, n)));
    assert.deepEqual(records.map((r) => r.trial.id).sort(), trialSets.smoke.map((d) => d.id).sort());
    for (const r of records) {
      assert.equal(r.status, 'completed', r.error);
      assert.match(r.environment.date, /^\d{4}-\d\d-\d\dT/);
      assert.equal(r.environment.adapter, null, 'a CPU-only list opens no device');
      assert.match(r.environment.runner!, /^headless: Node v.*no GPU device.*machine test machine$/);
      assert.equal(typeof r.environment.dirty === 'boolean' || r.environment.dirty === null, true);
      assert.match(r.environment.gitProvenance!, /^(git|unknown: .+)$/);
      assert.equal(r.environment.revision === null, r.environment.gitProvenance !== 'git');
    }
    // refusals happen before anything is written
    const defs = join(dir, '..', `defs-${process.pid}.json`);
    writeFileSync(defs, JSON.stringify([{ ...trialSets.smoke[0], backend: 'typo' }]));
    const bad = run('--defs', defs, '--out', dir);
    rmSync(defs);
    assert.equal(bad.status, 2, bad.stderr);
    assert.match(bad.stderr, /unknown backend typo/);
    assert.equal(run('nope', '--out', dir).status, 2);
    assert.equal(readdirSync(dir).length, names.length, 'a refused run writes nothing');
    assert.match(readFileSync(join(dir, names[0]), 'utf8'), /"schema": 1/);
  } finally { rmSync(dir, { recursive: true }); }
});

test('the record type the file reader returns is the one the runner produces', async () => {
  const r: TrialRecord = parseTrialRecord(encodeTrialRecord(await record()));
  assert.equal(r.schema, 1);
});
