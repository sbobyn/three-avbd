import assert from 'node:assert/strict';
import { test } from 'node:test';
import { scenes as scenes2D } from '../src/avbd2d/ref/scenes.ts';
import { Solver as Solver2D } from '../src/avbd2d/ref/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { createAdapter } from '../src/comparison/adapters.ts';
import { DEFAULTS } from '../src/comparison/run.ts';
import { makeScene, specFromScene } from '../src/comparison/scenes.ts';
import { avbdGpu3D, avbdReference2D, avbdReference3D, backend, backends, rapier3D } from '../src/harness/backend.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';

const SETTINGS = { dt: 1 / 60, iterations: 4 };

test('the backend list is unique and addressable', () => {
  assert.equal(new Set(backends.map((b) => b.id)).size, backends.length);
  assert.equal(backend('rapier-3d'), rapier3D);
  assert.throws(() => backend('typo'), /unknown backend/);
});

test('the 3D reference backend steps a spec as the reference solver does, spawns included', async () => {
  const emitter = { bodies: 4, spawn(step: number, s: Solver) { if (step === 2 || step === 5) for (let k = 0; k < 2; k++) sphere(s, 0.3, 1, 0.4, [k, 0, 5], [0, 0, -1]); } };
  const build = () => {
    const s = new Solver();
    new Rigid(s, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
    for (let i = 0; i < 3; i++) new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 0.5 + 1.01 * i]);
    return s;
  };
  const spec = specFromSolver3D(build(), 'stack', null, emitter);
  const b = await avbdReference3D.create(spec, SETTINGS);
  const direct = build();
  Object.assign(direct, SETTINGS);
  assert.equal(b.bodyCount, 4);
  for (let step = 0; step < 15; step++) {
    emitter.spawn(step, direct);
    direct.step();
    b.step();
  }
  await b.complete();
  assert.equal(b.bodyCount, 8);
  assert.deepEqual([...await b.snapshot()], direct.bodies.flatMap((x) => [...x.positionLin, ...x.positionAng, ...x.velocityLin, ...x.velocityAng]));
  b.dispose();
  await assert.rejects(avbdReference3D.create(sceneDef('playground/2d/pyramid').spec(), SETTINGS), /needs a 3D scene/);
  await assert.rejects(avbdReference3D.create(spec, { dt: 0, iterations: 4 }), /dt must be positive/);
});

test('the 2D reference backend steps a spec as the oracle port does', async () => {
  const scene = scenes2D.find((s) => s.name === 'Pyramid')!;
  const direct = new Solver2D();
  scene.build(direct);
  const b = await avbdReference2D.create(sceneDef('playground/2d/pyramid').spec(), { dt: direct.dt, iterations: direct.iterations });
  for (let i = 0; i < 10; i++) { direct.step(); b.step(); }
  assert.equal(b.stateSize, 6);
  assert.deepEqual([...await b.snapshot()], direct.bodies.flatMap((x) => [...x.position, ...x.velocity]));
  await assert.rejects(avbdReference2D.create(sceneDef('playground/2d/pyramid').spec(), { ...SETTINGS, typo: 1 }), /unknown setting typo/);
});

// The comparison adapter is now this backend behind the comparison's interface (shown equal bit
// for bit before the adapter was replaced: #112, #113), so this checks repeatability and the wrapper.
test('the Rapier backend repeats, serves the comparison adapter and refuses what it cannot represent', async () => {
  const rapier = { dt: DEFAULTS.dt, iterations: DEFAULTS.rapierIterations, pgsIterations: DEFAULTS.rapierPgsIterations, sleeping: DEFAULTS.rapierSleeping, ccd: DEFAULTS.rapierCcd, ccdSubsteps: DEFAULTS.rapierCcdSubsteps };
  for (const name of ['rest-stack', 'chain-20', 'sphere-pile-hcp-100', 'impact-100']) {
    const scene = makeScene(name);
    const adapter = await createAdapter('rapier', scene, DEFAULTS, null as unknown as GPUDevice);
    const b = await rapier3D.create(specFromScene(scene), rapier);
    try {
      for (let i = 0; i < 30; i++) { adapter.step(); b.step(); }
      assert.deepEqual(await b.snapshot(), await adapter.snapshot(), name);
      assert.deepEqual(await b.capabilities.counters!(), await adapter.inspect(), name);
    } finally {
      adapter.destroy();
      b.dispose();
    }
  }
  await assert.rejects(rapier3D.create(sceneDef('playground/3d/spring').spec(), SETTINGS), /cannot represent constraint spring/);
  await assert.rejects(rapier3D.create(sceneDef('playground/3d/starry-night-20k').spec({ bodies: 200 }), SETTINGS), /cannot represent spawns/);
});

test('a GPU backend asks the host for its device', async () => {
  assert.equal(avbdGpu3D.needsDevice, true);
  await assert.rejects(avbdGpu3D.create(specFromScene(makeScene('rest-stack')), SETTINGS), /needs a GPU device from the host/);
});
