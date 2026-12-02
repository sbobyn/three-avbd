import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { createAdapter } from '../src/comparison/adapters.ts';
import { DEFAULTS } from '../src/comparison/run.ts';
import { makeScene, specFromScene } from '../src/comparison/scenes.ts';
import { avbdGpu3D } from '../src/harness/backend.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { initialBodyCount } from '../src/scene/spec.ts';

const settings = { dt: DEFAULTS.dt, iterations: DEFAULTS.avbdIterations, margin: DEFAULTS.avbdMargin, startAtRest: DEFAULTS.avbdStartAtRest };

// The migration's premise for the comparison runner: built from the spec, the GPU backend is
// the comparison adapter to the bit.
gpuTest('the GPU backend reproduces the comparison adapter bit for bit', async (device) => {
  for (const name of ['pile-100', 'chain-20', 'sphere-pile-hcp-100']) {
    const scene = makeScene(name);
    const adapter = await createAdapter('avbd', scene, DEFAULTS, device);
    const b = await avbdGpu3D.create(specFromScene(scene), settings, { device });
    try {
      assert.deepEqual(await b.snapshot(), await adapter.snapshot(), `${name}: initial`);
      for (let i = 0; i < 12; i++) { adapter.step(); b.step(); }
      await b.complete();
      assert.deepEqual(await b.snapshot(), await adapter.snapshot(), name);
      assert.deepEqual(await b.capabilities.counters!(), { ...await adapter.inspect() }, name);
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
