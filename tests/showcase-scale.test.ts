// The scale showcase's CPU-side arithmetic (examples/showcase-scale-scene.ts): what the slider means,
// what the device's limits clamp it to, and how big an arena a count gets. The scene itself runs through
// World in tests-gpu/showcase-scale.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BODY_BYTES, clampCount, COUNTS, countAt, EXTRA_BODIES, PITCH, positionOf, PRESETS, scaleLayout, SLIDER_STEPS } from '../examples/showcase-scale-scene.ts';

const MB = 2 ** 20;

test('the slider runs from the smallest count to the largest in three figures, and each preset is within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  assert.equal(countAt(-5), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS + 5), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p += 25) {
    const n = countAt(p);
    assert.ok(n >= last, `non-decreasing at ${p}`);
    last = n;
  }
  // A notch is a factor of 500^(1/1000), about 0.6%
  for (const preset of PRESETS) assert.ok(Math.abs(countAt(positionOf(preset)) / preset - 1) < 0.01, `preset ${preset}`);
  assert.ok(Math.abs(countAt(SLIDER_STEPS / 2) / Math.sqrt(COUNTS.min * COUNTS.max) - 1) < 0.01, 'the middle is the geometric mean');
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max, 'starts on a preset, below the maximum');
  // Three significant figures: a count never reads 18,727
  for (const p of [137, 411, 777]) assert.match(String(countAt(p)), /^\d{3}0*$/);
});

test('the device clamps the count by its largest buffer binding, and says why', () => {
  const big = { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 32 };
  assert.deepEqual(clampCount(500_000, big), { count: 500_000, requested: 500_000, reason: null });
  // Whichever of the two limits is smaller decides
  const small = clampCount(500_000, { maxStorageBufferBindingSize: 32 * MB, maxBufferSize: 256 * MB });
  assert.equal(small.count, Math.floor((32 * MB) / BODY_BYTES) - EXTRA_BODIES);
  assert.match(small.reason ?? '', /32 MB/);
  assert.equal(clampCount(500_000, { maxStorageBufferBindingSize: 256 * MB, maxBufferSize: 32 * MB }).count, small.count);
  assert.ok(small.count < 500_000);
  // A request inside what the device holds is untouched; a request outside the slider's range is brought into it
  assert.equal(clampCount(20_000, { maxStorageBufferBindingSize: 32 * MB, maxBufferSize: 256 * MB }).reason, null);
  assert.equal(clampCount(10, big).count, COUNTS.min);
  assert.equal(clampCount(9e9, big).count, COUNTS.max);
  // A device too small for any pile still builds something
  assert.ok(clampCount(5_000, { maxStorageBufferBindingSize: 1024, maxBufferSize: 1024 }).count >= 1);
});

test('the arena holds the lattice, whatever the count', () => {
  for (const count of [COUNTS.min, 1_234, 20_000, 99_999, COUNTS.max]) {
    const layout = scaleLayout(count);
    assert.ok(layout.columns ** 2 * layout.layers >= count, `${count} cells`);
    assert.ok(layout.columns ** 2 * (layout.layers - 1) < count, `${count} has no empty layer`);
    // Every lattice column is inside the walls, with room for the jitter
    assert.ok(((layout.columns - 1) / 2) * PITCH + 0.1 < layout.half, `${count} columns inside the walls`);
    assert.ok(layout.wallHeight >= 4);
  }
  assert.throws(() => scaleLayout(0), /positive integer/);
});
