import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { createAdapter } from '../src/comparison/adapters.ts';
import { DEFAULTS } from '../src/comparison/run.ts';
import { makeScene, specFromScene } from '../src/comparison/scenes.ts';
import { avbdGpu3D } from '../src/harness/backend.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { initialBodyCount } from '../src/scene/spec.ts';

const settings = { dt: DEFAULTS.dt, iterations: DEFAULTS.avbdIterations, margin: DEFAULTS.avbdMargin, startAtRest: DEFAULTS.avbdStartAtRest };

// The comparison adapter is now this backend behind the comparison's interface (the two were
// shown equal bit for bit, with events and rays, before the adapter was replaced: #112, #113).
gpuTest('the GPU backend repeats bit for bit and serves the comparison adapter', async (device) => {
  for (const name of ['pile-100', 'chain-20', 'sphere-pile-hcp-100']) {
    const scene = makeScene(name);
    const adapter = await createAdapter('avbd', scene, DEFAULTS, device);
    const b = await avbdGpu3D.create(specFromScene(scene), settings, { device });
    try {
      assert.deepEqual(adapter.gpuIndices, b.capabilities.bodySlots);
      b.capabilities.contactEvents!.watch();
      for (let i = 0; i < 12; i++) { adapter.step(); b.step(); }
      await b.complete();
      assert.deepEqual(await b.snapshot(), await adapter.snapshot(), name);
      assert.deepEqual(await b.capabilities.counters!(), { ...await adapter.inspect() }, name);
      const rays = [{ origin: [0, 0, 50], direction: [0, 0, -1] }, { origin: [500, 0, 50], direction: [0, 0, 1] }];
      const hits = await b.capabilities.raycast!(rays);
      assert.ok(hits[0] !== null && hits[0] >= 0 && hits[1] === null, `${name}: ${hits}`);
      assert.ok(await b.capabilities.contactEvents!.read() >= 0);
    } finally {
      adapter.destroy();
      b.dispose();
    }
  }
});

gpuTest('the GPU backend adds a spec\'s spawned bodies in the spec\'s order', async (device) => {
  const spec = sceneDef('playground/3d/starry-night-20k').spec({ bodies: 300 });
  if (spec.dimension !== '3d' || !spec.spawns) throw new Error('expected spawns');
  const b = await avbdGpu3D.create(spec, { dt: 1 / 60, iterations: 4 }, { device });
  try {
    const initial = initialBodyCount(spec), last = spec.spawns[spec.spawns.length - 1];
    assert.equal(b.bodyCount, initial);
    for (let step = 0; step <= spec.spawns[1].step; step++) b.step();
    await b.complete();
    const expected = spec.spawns.filter((w) => w.step <= spec.spawns![1].step).reduce((n, w) => n + w.count, initial);
    assert.equal(b.bodyCount, expected);
    const state = await b.snapshot();
    assert.equal(state.length, expected * 13);
    assert.ok(state.every(Number.isFinite));
    // A body spawned just now has barely moved from where the spec put it
    const k = spec.spawns[1].first, at = spec.bodies[k].position;
    for (let a = 0; a < 2; a++) assert.ok(Math.abs(state[k * 13 + a] - at[a]) < 0.05, `spawned body ${k} axis ${a}`);
    assert.ok(last.first + last.count === spec.bodies.length);
    const c = await b.capabilities.counters!();
    assert.equal(c.overflow, 0);
  } finally { b.dispose(); }
});

gpuTest('a GPU trial completes with counters and repeats its final state', async (device) => {
  const { runTrial } = await import('../src/harness/trial.ts');
  const def = { id: 'pile-gpu', scene: 'comparison/pile-100', backend: 'avbd-gpu-3d', settings: { dt: 1 / 60, iterations: 4 }, lead: 10, steps: 20, metrics: ['timing', 'final-state', 'counters'] as ('timing' | 'final-state' | 'counters')[] };
  const host = { device, environment: { date: '2026-12-02T00:00:00Z', revision: null, adapter: null, runner: 'gpu test' } };
  const a = await runTrial(def, host), b = await runTrial(def, host);
  assert.equal(a.status, 'completed', a.error);
  assert.equal(a.results.counters!.overflow, 0);
  assert.ok(a.results.counters!.contacts > 0);
  assert.ok(a.results.timing!.medianStepMs > 0);
  assert.deepEqual(b.results['final-state'], a.results['final-state']);
});
