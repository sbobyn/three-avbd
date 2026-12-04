// The cloth pile page's CPU side (examples/cloth-pile-scene.ts): the counts it offers, the room a count gets, and
// where the sheets start. The scene itself runs through World in tests-gpu/cloth-pile.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { BOX, COUNTS, DROP, SHEET, SHEET_PARTICLES, sheetMatrix, SPHERE, START, WORLD, worldOptions } from '../examples/cloth-pile-scene.ts';

test('cloth pile: the page starts on one of its counts, and each count gets room for its sheets and the three props', () => {
  assert.ok(COUNTS.includes(START as (typeof COUNTS)[number]));
  assert.equal(SHEET_PARTICLES, SHEET.n * SHEET.n);
  for (const count of COUNTS) {
    const options = worldOptions(count);
    assert.equal(options.maxParticles, count * SHEET_PARTICLES);
    assert.ok(options.maxBodies >= 3);
    assert.equal(options.dt, WORLD.dt);
    assert.equal(options.iterations, WORLD.iterations);
  }
});

test('cloth pile: each sheet starts flat, a step above the last, turned from it, and wholly above the sphere and the box', () => {
  const corner = new THREE.Vector3();
  const tops = Math.max(SPHERE.position[1] + SPHERE.radius, BOX.position[1] + BOX.size / 2);
  for (let k = 0; k < COUNTS[COUNTS.length - 1]; k++) {
    const m = sheetMatrix(k);
    const centre = new THREE.Vector3().setFromMatrixPosition(m);
    assert.ok(Math.abs(centre.y - (DROP.first + DROP.step * k)) < 1e-12, `sheet ${k} height`);
    // The plane's normal (+z before the turn to lie flat) points up
    const normal = new THREE.Vector3(0, 0, 1).transformDirection(m);
    assert.ok(normal.y > 1 - 1e-12, `sheet ${k} flat`);
    for (const [x, y] of [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]) {
      corner.set(x * SHEET.size, y * SHEET.size, 0).applyMatrix4(m);
      assert.ok(Math.abs(corner.y - centre.y) < 1e-12 && corner.y > tops, `sheet ${k} corner`);
    }
    if (k > 0) {
      const previous = new THREE.Vector3(1, 0, 0).transformDirection(sheetMatrix(k - 1));
      const here = new THREE.Vector3(1, 0, 0).transformDirection(m);
      assert.ok(Math.abs(previous.angleTo(here) - DROP.turn) < 1e-9 || Math.abs(previous.angleTo(here) - (2 * Math.PI - DROP.turn)) < 1e-9, `sheet ${k} turn`);
    }
  }
});
