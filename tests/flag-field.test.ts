// The flag field page's CPU side (examples/flag-field-scene.ts): what the count slider means, the
// field a count gets, and the one geometry of every flag (its pins, colours and triangles). The scene
// itself runs through World in tests-gpu/flag-field.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COUNTS, countAt, FIELD, FLAG, FLAG_PARTICLES, FLAG_TRIANGLES, fieldGeometry, fieldLayout, poleAt, POLE, positionOf, PRESETS, SLIDER_STEPS, vertexAt, WIND, windVelocity, worldOptions } from '../examples/flag-field-scene.ts';
import { buildClothTopology } from '../src/lib/cloth-topology.ts';

test('flag field: the count slider runs from one flag to the largest, and each preset is within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p++) {
    const n = countAt(p);
    assert.ok(Number.isInteger(n) && n >= last, `non-decreasing at ${p}`);
    last = n;
  }
  // A notch is a factor of 1024^(1/100) ≈ 1.07 and counts are rounded to two figures
  for (const preset of PRESETS) assert.ok(Math.abs(countAt(positionOf(preset)) / preset - 1) < 0.04, `preset ${preset}`);
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max, 'starts on a preset, below the maximum');
});

test('flag field: every count gets a near-square grid of poles, centred, with a pole each; the World holds its particles', () => {
  for (const count of [1, 2, 16, 17, 250, COUNTS.max]) {
    const l = fieldLayout(count);
    assert.ok(l.columns * l.rows >= count && l.columns * (l.rows - 1) < count, `${count}: rows`);
    assert.ok(l.rows <= l.columns && l.columns - l.rows <= 1, `${count}: near square`);
    const poles = Array.from({ length: count }, (_, k) => poleAt(l, k));
    assert.equal(new Set(poles.map((p) => p.join())).size, count);
    for (const [x, y, z] of poles) assert.ok(Math.abs(x) <= l.half[0] + 1e-9 && Math.abs(z) <= l.half[1] + 1e-9 && y === 0);
    // A flag (0.9 m) fits between poles along the wind, and the largest field stays within 40 m of the origin
    assert.ok(FLAG.width + POLE.radius < FIELD.along);
    assert.ok(Math.hypot(...l.half) < 40);
    assert.deepEqual(worldOptions(count).maxParticles, count * FLAG_PARTICLES);
  }
  assert.throws(() => fieldLayout(0), /positive integer/);
});

test('flag field: one geometry of separate flags, each pinned along its hoist, welding to one particle a vertex', () => {
  const layout = fieldLayout(5);
  const { geometry, pins } = fieldGeometry(layout);
  const position = geometry.getAttribute('position');
  assert.equal(position.count, 5 * FLAG_PARTICLES);
  assert.equal(geometry.getIndex()!.count, 3 * 5 * FLAG_TRIANGLES);
  assert.equal(geometry.getAttribute('color').count, position.count);
  assert.equal(pins.length, 5 * FLAG.ny);
  for (let f = 0; f < 5; f++) {
    const [px, , pz] = poleAt(layout, f);
    for (let j = 0; j < FLAG.ny; j++) {
      const v = vertexAt(f, 0, j);
      assert.ok(pins.includes(v));
      assert.ok(Math.abs(position.getX(v) - px - POLE.radius) < 1e-6 && Math.abs(position.getZ(v) - pz) < 1e-6, 'the hoist against the pole');
    }
    assert.ok(position.getY(vertexAt(f, 0, 0)) < POLE.height && position.getY(vertexAt(f, 0, FLAG.ny - 1)) > 0);
  }
  const topology = buildClothTopology(position.array, geometry.getIndex()!.array);
  assert.equal(topology.particleCount, position.count, 'separate flags: no vertex welds to another flag');
  assert.equal(topology.triangles.length / 3, 5 * FLAG_TRIANGLES);
  // The wind is horizontal, a little off the flags' plane, and its slider starts inside its range
  const w = windVelocity(WIND.speed);
  assert.ok(Math.abs(Math.hypot(...w) - WIND.speed) < 1e-12 && w[1] === 0 && w[2] > 0);
  assert.ok(WIND.speed > 0 && WIND.speed < WIND.max);
});
