// The ragdoll pile's CPU side (examples/ragdoll-pile-scene.ts): the arena and rows a count gets, the
// arm's reach, the World sizing and the count slider. The scene itself runs through World in
// tests-gpu/ragdoll-pile.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ARM, BLOCK, COUNTS, countAt, pileLayout, positionOf, PRESETS, RAGDOLL_BODIES, SLIDER_STEPS, STACK, STAIRS, worldOptions } from '../examples/ragdoll-pile-scene.ts';

test('ragdoll pile: every count fits its layout, one layer up to the largest, and the arm keeps clear of walls, step and blocks', () => {
  for (const count of [1, 2, 49, 50, 200, 201, 1000, 2000, COUNTS.max]) {
    const l = pileLayout(count);
    assert.ok(l.layers * l.perLayer >= count && (l.layers - 1) * l.perLayer < count, `${count}: layers`);
    assert.ok(l.usedRows <= l.rows && l.usedRows * l.columns >= Math.min(count, l.perLayer), `${count}: rows`);
    assert.equal(l.layers, 1, `${count}: one layer`);
    // The rows stay inside the walls, the last a run from the end wall
    assert.ok((l.columns - 1) * STACK.spacing / 2 + 0.3 < l.half, `${count}: columns inside the side walls`);
    assert.ok((l.rows - 0.5) * STAIRS.run < l.end - 0.5, `${count}: rows inside the end wall`);
    // The arm: a gap from the side walls, the last step and the end wall, and from the corner blocks
    const floor = l.end - l.stairsEnd;
    assert.ok(l.armHalf > 1 && l.armHalf <= l.half - ARM.gap && l.armHalf <= floor / 2 - ARM.gap, `${count}: arm ${l.armHalf}`);
    const blockX = l.half - BLOCK.inset - BLOCK.size[0] / 2;
    const blockZ = floor / 2 - BLOCK.inset - BLOCK.size[2] / 2;
    assert.ok(Math.hypot(blockX, blockZ) - Math.hypot(BLOCK.size[0], BLOCK.size[2]) / 2 > l.armHalf + 0.5, `${count}: blocks out of the arm's reach`);
    assert.ok(l.armRate * l.armHalf <= ARM.tipSpeed + 1e-9);
    assert.ok(l.wallHeight > l.stackTop + 2);
    assert.equal(worldOptions(l).maxBodies, count * RAGDOLL_BODIES + STAIRS.steps + 10);
  }
  assert.throws(() => pileLayout(0));
  assert.throws(() => pileLayout(1.5));
});

test('ragdoll pile: the slider runs from 1 to the largest count, each preset within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p++) {
    assert.ok(countAt(p) >= last, `non-decreasing at ${p}`);
    last = countAt(p);
  }
  for (const preset of PRESETS) assert.ok(Math.abs(countAt(positionOf(preset)) / preset - 1) < 0.08, `preset ${preset}: ${countAt(positionOf(preset))}`);
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max);
});
