// The NeDO sheets page's CPU side (examples/nedo-sheets-scene.ts): the counts it offers, the room a count gets, where
// the sheets start and the sphere's turn. The scene itself runs through World in tests-gpu/nedo-sheets.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { COUNTS, DURATION, LAYER, layerHeight, PARTICLES_PER_SPHERE, SHEET, sheetMatrix, SPACING, SPHERE, sphereAngleAt, sphereAt, sphereLayout, START, TIMELINE, turnAboutY, worldOptions } from '../examples/nedo-sheets-scene.ts';

test('NeDO sheets: the page starts on one sphere, and each count gets room for its spheres, sheets and the ground', () => {
  assert.equal(START, 1);
  assert.ok(COUNTS.includes(START));
  assert.equal(PARTICLES_PER_SPHERE, 5 * 51 * 51);
  for (const count of COUNTS) {
    const options = worldOptions(count);
    assert.equal(options.maxParticles, count * PARTICLES_PER_SPHERE);
    assert.equal(options.maxBodies, count + 1);
    const layout = sphereLayout(count);
    assert.ok(layout.columns * layout.rows >= count);
  }
});

test('NeDO sheets: the published scene: 1.1 m sheets of 51 × 51, 18° apart, the lowest 0.1 m over a 0.2 m sphere on the ground', () => {
  assert.deepEqual([SHEET.size, SHEET.n, SHEET.density, SHEET.friction], [1.1, 51, 0.4, 0.6]);
  assert.equal(SPHERE.radius, 0.2);
  assert.deepEqual(sphereAt(sphereLayout(1), 0), [0, 0.2, 0]);
  assert.ok(Math.abs(layerHeight(0) - 0.5) < 1e-12);
  const corner = new THREE.Vector3();
  for (let j = 0; j < LAYER.count; j++) {
    const m = sheetMatrix([0, 0.2, 0], j);
    assert.ok(new THREE.Vector3(0, 0, 1).transformDirection(m).y > 1 - 1e-12, `layer ${j} flat, facing up`);
    corner.set(SHEET.size / 2, SHEET.size / 2, 0).applyMatrix4(m);
    assert.ok(Math.abs(corner.y - (0.5 + j * LAYER.gap)) < 1e-12, `layer ${j} height`);
    if (j > 0) {
      const a = new THREE.Vector3(1, 0, 0).transformDirection(sheetMatrix([0, 0.2, 0], j - 1));
      assert.ok(Math.abs(a.angleTo(new THREE.Vector3(1, 0, 0).transformDirection(m)) - Math.PI / 10) < 1e-9, `layer ${j} turned 18°`);
    }
  }
  // Layers start two radii apart: touching, not overlapped
  assert.equal(LAYER.gap, 2 * SHEET.radius);
  // Sheets of neighbouring spheres never start over each other
  assert.ok(SPACING > SHEET.size * Math.SQRT2);
});

test('NeDO sheets: the sphere holds for 2 s, turns once about y over 2 s by smootherstep, and holds', () => {
  assert.equal(DURATION, 6);
  assert.equal(sphereAngleAt(0), 0);
  assert.equal(sphereAngleAt(TIMELINE.settle), 0);
  assert.ok(Math.abs(sphereAngleAt(3) - Math.PI) < 1e-12);
  const f = 0.25;
  assert.ok(Math.abs(sphereAngleAt(2.5) - 2 * Math.PI * (6 * f ** 5 - 15 * f ** 4 + 10 * f ** 3)) < 1e-12);
  assert.ok(Math.abs(sphereAngleAt(4) - 2 * Math.PI) < 1e-12);
  assert.equal(sphereAngleAt(10), sphereAngleAt(4));
  // The peak rate is 15/8 of the mean, at the middle
  assert.ok(Math.abs((sphereAngleAt(3.0005) - sphereAngleAt(2.9995)) / 0.001 - (15 / 8) * Math.PI) < 1e-4);
  const q = turnAboutY(Math.PI / 2);
  assert.ok(Math.abs(q[1] - Math.SQRT1_2) < 1e-12 && Math.abs(q[3] - Math.SQRT1_2) < 1e-12 && q[0] === 0 && q[2] === 0);
});
