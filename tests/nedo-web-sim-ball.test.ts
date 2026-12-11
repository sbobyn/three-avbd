// NeDO-Web-Sim's squishy ball on our side (examples/nedo-web-sim-ball-scene.ts, STE-3774), on the CPU: their mesh and
// masses, their material and World settings, the analytic touchdown and the state measures at rest. The physics is
// tests-gpu/nedo-web-sim-ball.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ballState, dampedDrop, GROUND, MASS, MASSES, MESH, RADIUS, REST_VOLUME, THEIRS, TOUCHDOWN, WORLD, worldOptions } from '../examples/nedo-web-sim-ball-scene.ts';
import { tetSphere } from '../examples/nedo-web-sim-meshes.ts';

test('their mesh, their rubber, their step: the ball is their benchmark ball', () => {
  assert.deepEqual([MESH.vertexCount, MESH.tetCount], [1331, 6000]);
  assert.deepEqual(MESH.positions, tetSphere({ radius: 0.15, resolution: 10, center: [0, 0.35, 0] }).positions);
  assert.deepEqual([THEIRS.density, THEIRS.youngs, THEIRS.poisson, THEIRS.friction, THEIRS.dampingRate], [1100, 1e5, 0.4, 0.6, 0.3]);
  assert.deepEqual([WORLD.dt, WORLD.iterations], [1 / 300, 5]);
  assert.equal(RADIUS, 0.002);
  assert.equal(GROUND.friction, 0.6);
  const options = worldOptions();
  assert.equal(options.maxParticles, 1331);
  assert.equal(options.startAtRest, 'rigid');
  assert.equal(worldOptions(20).iterations, 20);
});

test('the masses are a quarter of each tet\'s ρV on its corners: 15.38 kg, under a smooth 0.15 m ball\'s', () => {
  assert.ok(MASSES.every((m) => m > 0));
  assert.ok(Math.abs(MASS - THEIRS.density * REST_VOLUME) < 1e-5);
  assert.ok(Math.abs(MASS - 15.3837) < 1e-3, `${MASS}`);
  assert.ok(MASS < THEIRS.density * (4 / 3) * Math.PI * 0.15 ** 3);
});

test('at rest: no inverted tet, volume 1, lowest vertex 0.2 m up; damped free fall touches down at 0.203 s', () => {
  const s = ballState(MESH.positions);
  assert.equal(s.finite, true);
  assert.equal(s.inverted, 0);
  assert.ok(Math.abs(s.volume - 1) < 1e-12);
  assert.ok(Math.abs(s.low - 0.2) < 1e-7);
  assert.ok(Math.abs(s.com[1] - 0.35) < 1e-6);
  assert.ok(Math.abs(dampedDrop(TOUCHDOWN) - 0.198) < 1e-6);
  assert.ok(TOUCHDOWN > Math.sqrt((2 * 0.198) / 9.81) && TOUCHDOWN < 0.204, `${TOUCHDOWN}`);
  assert.ok(Math.abs(dampedDrop(0.1, 0) - 0.5 * 9.81 * 0.01) < 1e-12);
});
