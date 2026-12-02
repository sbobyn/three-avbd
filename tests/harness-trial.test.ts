import assert from 'node:assert/strict';
import { test } from 'node:test';
import { runTrial, runTrials, validateTrial, type TrialDef, type TrialHost } from '../src/harness/trial.ts';

const host = (): TrialHost => {
  let t = 0;
  return { environment: { date: '2026-12-02T00:00:00Z', revision: 'abc', adapter: null, runner: 'test' }, clock: () => (t += 2) };
};
const def = (over: Partial<TrialDef> = {}): TrialDef => ({
  id: 'stack-ref', scene: 'comparison/rest-stack', backend: 'avbd-ref-3d', settings: { dt: 1 / 60, iterations: 4 }, lead: 5, steps: 10, metrics: ['timing', 'final-state'], ...over,
});

test('a trial records its scene, settings, environment and metrics, and repeats exactly', async () => {
  const a = await runTrial(def(), host()), b = await runTrial(def(), host());
  assert.equal(a.status, 'completed', a.error);
  assert.deepEqual(a, b);
  assert.deepEqual(a.trial, def());
  assert.match(a.sceneHash, /^[0-9a-f]{16}$/);
  assert.equal(a.bodies, 11);
  assert.equal(a.environment.revision, 'abc');
  assert.deepEqual(a.results.timing, { medianStepMs: 2, meanStepMs: 2, maxStepMs: 2 });
  assert.equal(a.results['final-state']!.finite, 1);
  assert.equal(a.results['final-state']!.bodies, 11);
  assert.ok(a.results['final-state']!.maxSpeed < 1);
  assert.equal((a.backendSettings as { iterations: number }).iterations, 4);
  const more = await runTrial(def({ steps: 11 }), host());
  assert.notEqual(more.results['final-state']!.stateHash, a.results['final-state']!.stateHash);
});

test('the same definition runs on another engine and in 2D', async () => {
  const rapier = await runTrial(def({ id: 'stack-rapier', backend: 'rapier-3d', metrics: ['final-state', 'counters'] }), host());
  assert.equal(rapier.status, 'completed', rapier.error);
  assert.equal(rapier.sceneHash, (await runTrial(def(), host())).sceneHash, 'both engines ran the same scene');
  assert.equal(rapier.results.counters!.activeBodies, 10);
  const flat = await runTrial(def({ id: '2d', scene: 'playground/2d/pyramid', backend: 'avbd-ref-2d', settings: { dt: 1 / 60, iterations: 10 } }), host());
  assert.equal(flat.status, 'completed', flat.error);
  assert.equal(flat.results['final-state']!.finite, 1);
});

test('invalid definitions throw before anything runs; failures while running are recorded', async () => {
  assert.throws(() => validateTrial(def({ steps: 0 })), /steps/);
  assert.throws(() => validateTrial(def({ metrics: [] })), /metrics/);
  assert.throws(() => validateTrial(def({ scene: 'comparison/typo' })), /unknown scene/);
  assert.throws(() => validateTrial(def({ backend: 'typo' })), /unknown backend/);
  assert.throws(() => validateTrial(def({ backend: 'avbd-ref-2d' })), /is 3d and backend avbd-ref-2d is 2d/);
  await assert.rejects(runTrials([def(), def()], host()), /ids must be unique/);
  const noDevice = await runTrial(def({ backend: 'avbd-gpu-3d' }), host());
  assert.equal(noDevice.status, 'failed');
  assert.match(noDevice.error!, /needs a GPU device/);
  const noCounters = await runTrial(def({ metrics: ['counters'] }), host());
  assert.match(noCounters.error!, /has no counters/);
  const unrepresentable = await runTrial(def({ scene: 'playground/3d/spring', backend: 'rapier-3d' }), host());
  assert.match(unrepresentable.error!, /cannot represent/);
  const log: string[] = [];
  const all = await runTrials([def(), def({ id: 'second', lead: 0 })], host(), (m) => log.push(m));
  assert.deepEqual(all.map((r) => r.status), ['completed', 'completed']);
  assert.equal(log.length, 2);
});
