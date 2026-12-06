// The compounds page's CPU side (examples/compounds-scene.ts): what the slider means, the lattice a count gets, the
// furniture, and the generated ground. The scene itself runs through World in tests-gpu/compounds-page.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COUNTS, countAt, groundHeight, groundHeights, JITTER, KINDS, MIX, PAGE_OPTIONS, pageOptions, PILE, PITCH, pileLayout, positionOf, PRESETS, SLIDER_STEPS, SPREAD, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
import { composeCompound } from '../src/lib/compound.ts';
import { prepareHeightfield } from '../src/queries/heightfield.ts';
import { shapeOf } from './helpers/compounds.ts';

test('compounds page: the slider runs from the smallest count to the largest in three figures, and each preset is within a notch of its position', () => {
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

test('compounds page: every count fits its lattice inside the spread, two layers deep until the spread is full, and the World holds it and the terrain', () => {
  for (const count of [1, COUNTS.min, 1_000, COUNTS.start, 7_200, 7_201, COUNTS.max]) {
    const l = pileLayout(count);
    assert.ok(l.columns ** 2 * l.layers >= count && l.columns ** 2 * (l.layers - 1) < count, `${count}: layers`);
    assert.ok(2 * l.half + PITCH <= SPREAD, `${count}: inside the spread`);
    assert.ok(l.layers <= 2 || l.columns === Math.floor(SPREAD / PITCH), `${count}: deeper only when the spread is full`);
    assert.equal(worldOptions(l).maxBodies, count + 1);
  }
  assert.equal(pileLayout(COUNTS.max).layers, 3);
  assert.throws(() => pileLayout(0), /positive integer/);
});

test('compounds page: the furniture composes, at most 16 parts a compound, and no two start touching whatever sits next to what', () => {
  let largest = 0;
  for (const kind of new Set(MIX)) {
    const parts = KINDS[kind];
    assert.ok(parts.length >= 2 && parts.length <= 16, `${kind}: parts`);
    const shape = shapeOf(composeCompound(parts, PILE));
    largest = Math.max(largest, shape.radius);
  }
  // Cells are PITCH apart and each moves by up to JITTER / 2 along x and z: neighbours stay more than two radii apart
  assert.ok(PITCH - JITTER > 2 * largest, `pitch ${PITCH} less jitter ${JITTER} against twice ${largest.toFixed(3)} m`);
});

test('compounds page: the generated ground is a valid 257² heightfield in u16 quanta, rising to a rim around the spread', () => {
  const heights = groundHeights();
  const n = TERRAIN.samples;
  assert.equal(heights.length, n * n);
  const hf = prepareHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size] });
  assert.equal(hf.precision, 'u16');
  assert.equal(hf.triangles, 2 * (n - 1) ** 2);
  // The rim stands above everything inside the spread, so what slides outward is turned back
  let inner = -Infinity;
  for (let x = -SPREAD / 2; x <= SPREAD / 2; x += 2) for (let z = -SPREAD / 2; z <= SPREAD / 2; z += 2) inner = Math.max(inner, groundHeight(x, z));
  for (const t of [-1, -0.5, 0, 0.5, 1]) {
    const e = TERRAIN.size / 2;
    for (const [x, z] of [[e, t * e], [-e, t * e], [t * e, e], [t * e, -e]]) assert.ok(groundHeight(x, z) > inner + 2, `rim at (${x}, ${z})`);
  }
});

test('compounds page: it runs stepStartArms and stickByForce unless the address turns one off, and the scene\'s World options hold neither', () => {
  assert.deepEqual(PAGE_OPTIONS, { stepStartArms: true, stickByForce: true });
  assert.deepEqual(pageOptions(''), PAGE_OPTIONS);
  assert.deepEqual(pageOptions('?stepStartArms=0'), { stepStartArms: false, stickByForce: true });
  assert.deepEqual(pageOptions('?stickByForce=off&stepStartArms=on'), { stepStartArms: true, stickByForce: false });
  assert.deepEqual(pageOptions('?stepStartArms=0&stickByForce=0'), { stepStartArms: false, stickByForce: false });
  assert.deepEqual(Object.keys(worldOptions(pileLayout(COUNTS.start))).sort(), ['dt', 'iterations', 'maxBodies']);
});
