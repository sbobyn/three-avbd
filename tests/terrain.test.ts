// The terrain page's CPU side (examples/terrain-scene.ts): what the slider means, the lattice a count gets, and
// the generated ground. The scene itself runs through World in tests-gpu/terrain.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COUNTS, countAt, PITCH, positionOf, PRESETS, SLIDER_STEPS, SPREAD, TERRAIN, terrainHeight, terrainHeights, terrainLayout, worldOptions } from '../examples/terrain-scene.ts';
import { prepareHeightfield } from '../src/queries/heightfield.ts';

test('terrain: the slider runs from the smallest count to the largest in three figures, and each preset is within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p += 25) {
    const n = countAt(p);
    assert.ok(n >= last, `non-decreasing at ${p}`);
    last = n;
  }
  for (const preset of PRESETS) assert.ok(Math.abs(countAt(positionOf(preset)) / preset - 1) < 0.01, `preset ${preset}`);
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max, 'starts on a preset, below the maximum');
  for (const p of [137, 411, 777]) assert.match(String(countAt(p)), /^\d{3}0*$/);
});

test('terrain: every count fits its lattice inside the rim, and the World holds it and the terrain', () => {
  for (const count of [1, COUNTS.min, 4_000, 15_625, 15_626, COUNTS.max]) {
    const l = terrainLayout(count);
    assert.ok(l.columns ** 2 * l.layers >= count && l.columns ** 2 * (l.layers - 1) < count, `${count}: layers`);
    assert.ok(2 * l.half + PITCH <= SPREAD, `${count}: inside the spread`);
    assert.equal(worldOptions(l).maxBodies, count + 1);
  }
  assert.throws(() => terrainLayout(0), /positive integer/);
});

test('terrain: the generated ground is a valid 513² heightfield in u16 quanta finer than 1 mm, rising to a rim at the edges', () => {
  const heights = terrainHeights();
  const n = TERRAIN.samples;
  assert.equal(heights.length, n * n);
  const hf = prepareHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size] });
  assert.equal(hf.precision, 'u16');
  assert.equal(hf.triangles, 2 * (n - 1) ** 2);
  // The rim stands above everything inside the spread, so what rolls outward is turned back
  let inner = -Infinity;
  for (let x = -SPREAD / 2; x <= SPREAD / 2; x += 2) for (let z = -SPREAD / 2; z <= SPREAD / 2; z += 2) inner = Math.max(inner, terrainHeight(x, z));
  for (const t of [-1, -0.5, 0, 0.5, 1]) {
    const e = TERRAIN.size / 2;
    for (const [x, z] of [[e, t * e], [-e, t * e], [t * e, e], [t * e, -e]]) assert.ok(terrainHeight(x, z) > inner + 2, `rim at (${x}, ${z})`);
  }
});
