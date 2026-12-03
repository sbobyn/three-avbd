import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { sceneDef } from '../src/harness/scenes.ts';
import { encodeTrialRecord, parseTrialRecord } from '../src/harness/trial-file.ts';
import { runTrial, type TrialDef, type TrialRecord } from '../src/harness/trial.ts';
import { trialSets } from '../src/harness/trials.ts';
import { sceneHash } from '../src/scene/spec.ts';

// The `settling` metric and the `settling-h1` trial set reproduce docs/data/settling-h1-2026-11-02.json,
// the record scripts/settling-trace.ts made (that script is gone). Checked by hand on the dev machine:
// all 20 runs, every number identical to the last bit and every per-step speed equal at the
// file's 0.1 mm/s rounding (`pnpm trials settling-h1`, about 5 minutes). Here: the 100-body runs
// at 4 iterations on the reference and Rapier (with and without jitter), and the first steps of the SDF and hcp runs.

interface Run {
  scene: string; engine: string; iterations: number; jitter: number; dynamicBodies: number; initialMaxPairDepth: number;
  peakMaxSpeed: number; peakStep: number; finalMaxSpeed: number; firstStepAbove: Record<string, number | null>;
  topLayer: Record<string, number>; finalMaxZ: number; fallen: number; toppled: boolean; maxSpeed: number[];
  speeds: { step: number; median: number; above1cm: number; above5cm: number; kineticEnergy: number; final: { median: number; above1cm: number; above5cm: number; kineticEnergy: number } };
}
const recorded: { runs: Run[] } = JSON.parse(readFileSync(new URL('../docs/data/settling-h1-2026-11-02.json', import.meta.url), 'utf8'));
const host = { environment: { date: '2026-12-02T00:00:00Z', revision: null, adapter: null, runner: 'test' } };
const trial = (id: string): TrialDef => trialSets['settling-h1'].find((d) => d.id === id) ?? assert.fail(`no trial ${id}`);
const runFor = (def: TrialDef): Run => {
  const engine = def.backend === 'rapier-3d' ? 'rapier' : def.options?.sdf ? 'ref-sdf' : 'ref';
  return recorded.runs.find((r) => `comparison/${r.scene}` === def.scene && r.engine === engine && r.iterations === def.settings.iterations && r.jitter === (def.options?.jitter ?? 0))
    ?? assert.fail(`no recorded run for ${def.id}`);
};
/** What the trial must say, from the recorded run (null for "never" is 0 in the trial). */
const expected = (r: Run) => ({
  dynamicBodies: r.dynamicBodies, initialMaxPairDepth: r.initialMaxPairDepth, peakMaxSpeed: r.peakMaxSpeed, peakStep: r.peakStep, finalMaxSpeed: r.finalMaxSpeed,
  'firstStepAbove0.1': r.firstStepAbove['0.1'] ?? 0, firstStepAbove1: r.firstStepAbove['1'] ?? 0,
  topLayerBodies: r.topLayer.bodies, topLayerInitialZ: r.topLayer.initialZ, topLayerFinalMinZ: r.topLayer.finalMinZ, topLayerFinalMeanZ: r.topLayer.finalMeanZ,
  topLayerFinalMaxZ: r.topLayer.finalMaxZ, finalMaxZ: r.finalMaxZ, fallen: r.fallen, toppled: r.toppled ? 1 : 0,
  halfStep: r.speeds.step, halfMedian: r.speeds.median, halfAbove1cm: r.speeds.above1cm, halfAbove5cm: r.speeds.above5cm, halfKineticEnergy: r.speeds.kineticEnergy,
  finalMedian: r.speeds.final.median, finalAbove1cm: r.speeds.final.above1cm, finalAbove5cm: r.speeds.final.above5cm, finalKineticEnergy: r.speeds.final.kineticEnergy,
});
const rounded = (v: number[]) => v.map((x) => Math.round(x * 1e4) / 1e4);

test('the settling trial set lists the 20 recorded runs, each matching a run in the dated record', () => {
  const set = trialSets['settling-h1'];
  assert.equal(set.length, recorded.runs.length);
  assert.equal(new Set(set.map((d) => d.id)).size, set.length);
  assert.deepEqual(set.map((d) => d.steps), recorded.runs.map((r) => r.maxSpeed.length));
  assert.deepEqual(set.map(runFor), recorded.runs, 'same runs, in the record order');
  assert.deepEqual(set.map(runFor).map((r) => r.jitter), set.map((d) => d.options?.jitter ?? 0));
});

for (const id of ['settling-sphere-pile-100-ref-4', 'settling-sphere-pile-100-rapier-4', 'settling-sphere-pile-100-rapier-4-jitter-0.001']) {
  test(`${id} reproduces the recorded run exactly`, async () => {
    const def = trial(id), run = runFor(def), result = await runTrial(def, host);
    assert.equal(result.status, 'completed', result.error);
    assert.deepEqual(result.results.settling, expected(run));
    assert.deepEqual(rounded(result.series!.settling!.maxSpeed), run.maxSpeed);
    // Written out and read back, nothing changes
    const back: TrialRecord = parseTrialRecord(encodeTrialRecord(result));
    assert.deepEqual(back.series, result.series);
    assert.deepEqual(back.results, result.results);
  });
}

test('the first steps of the SDF and hcp runs match too (a shorter run is a prefix of the recorded one)', async () => {
  // The SDF pile's columns start to topple near step 55; its full 600 steps take 22 s, so only the first 70 run here
  for (const [id, steps] of [['settling-sphere-pile-100-ref-sdf-4', 70], ['settling-sphere-pile-hcp-100-ref-sdf-10', 60], ['settling-sphere-pile-hcp-100-rapier-10-jitter-0.001', 60]] as const) {
    const def = { ...trial(id), steps }, run = runFor(def), result = await runTrial(def, host);
    assert.equal(result.status, 'completed', result.error);
    assert.deepEqual(rounded(result.series!.settling!.maxSpeed), run.maxSpeed.slice(0, steps), id);
    assert.equal(result.results.settling!.initialMaxPairDepth, run.initialMaxPairDepth, id);
  }
});

test('comparison scene options: jitter and sdf change the scene, the defaults do not', () => {
  const def = sceneDef('comparison/sphere-pile-100');
  assert.deepEqual(def.options, { jitter: 0, jitterSeed: 1, sdf: 0 });
  assert.equal(sceneHash(def.spec(def.options)), sceneHash(def.spec()));
  const jittered = def.spec({ jitter: 0.001 }), plain = def.spec();
  assert.notEqual(sceneHash(jittered), sceneHash(plain));
  assert.equal(sceneHash(jittered), sceneHash(def.spec({ jitter: 0.001, jitterSeed: 1 })));
  assert.notEqual(sceneHash(jittered), sceneHash(def.spec({ jitter: 0.001, jitterSeed: 2 })));
  const sdf = def.spec({ sdf: 1 });
  if (sdf.dimension !== '3d') throw new Error('3d scene');
  assert.equal(sdf.sdf!.fields.length, 2, 'one sphere field and one box field, shared by their bodies');
  assert.deepEqual(sdf.bodies.map((b) => b.field).filter((f) => f === undefined), []);
  assert.deepEqual(sdf.bodies.map((b) => b.position), plain.dimension === '3d' ? plain.bodies.map((b) => b.position) : []);
  assert.throws(() => def.spec({ jiter: 0.001 }), /unknown option jiter/);
  assert.throws(() => def.spec({ jitter: -1 }), /jitter must be at least 0/);
  assert.throws(() => def.spec({ sdf: 2 }), /sdf 0 or 1/);
});

test('settling refuses what it cannot measure, and a record carries no series without it', async () => {
  const twoD = await runTrial({ id: 'flat', scene: 'playground/2d/pyramid', backend: 'avbd-ref-2d', settings: { dt: 1 / 60, iterations: 10 }, lead: 0, steps: 3, metrics: ['settling'] }, host);
  assert.equal(twoD.status, 'failed');
  assert.match(twoD.error!, /settling needs a 3D scene/);
  const plain = await runTrial({ id: 'plain', scene: 'comparison/rest-stack', backend: 'avbd-ref-3d', settings: { dt: 1 / 60, iterations: 4 }, lead: 0, steps: 3, metrics: ['final-state'] }, host);
  assert.equal(plain.series, undefined);
  assert.throws(() => parseTrialRecord(JSON.stringify({ ...JSON.parse(encodeTrialRecord(plain)), series: { settling: { maxSpeed: [1, 2, 3] } } })), /series\.settling must be a metric with results/);
  const ok = await runTrial({ id: 'ok', scene: 'comparison/rest-stack', backend: 'avbd-ref-3d', settings: { dt: 1 / 60, iterations: 4 }, lead: 2, steps: 3, metrics: ['settling', 'final-state'] }, host);
  assert.equal(ok.status, 'completed', ok.error);
  assert.equal(ok.series!.settling!.maxSpeed.length, 3);
  const bad = JSON.parse(encodeTrialRecord(ok));
  bad.series.settling.maxSpeed.pop();
  assert.throws(() => parseTrialRecord(JSON.stringify(bad)), /one number per measured step/);
});
