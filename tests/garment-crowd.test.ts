// The garment crowd page's CPU side (examples/garment-crowd-scene.ts): the count slider, World sizing,
// which figures wear skirts and where a skirt sits on the figure. The scene itself runs through World
// in tests-gpu/garment-crowd.gpu.test.ts.

import assert from 'node:assert/strict';
import test from 'node:test';
import { BONES, CAPE_PARTICLES, PROXIES } from '../examples/cape-crowd-scene.ts';
import { COUNTS, countAt, GARMENT_PARTICLES, positionOf, PRESETS, SKIRT, skirtAt, skirtLocal, SLIDER_STEPS, waistSkin, wearsSkirt, worldOptions } from '../examples/garment-crowd-scene.ts';

test('garment crowd: the slider runs 16 to 640 figures, presets sit on notches, and positionOf inverts countAt', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  assert.equal(countAt(positionOf(COUNTS.start)), COUNTS.start);
  for (const p of PRESETS) assert.equal(countAt(positionOf(p)), p, `preset ${p}`);
  for (let s = 1; s <= SLIDER_STEPS; s++) assert.ok(countAt(s) >= countAt(s - 1), `monotone at ${s}`);
});

test('garment crowd: World options hold every figure, garment and bone target, with compensated positions', () => {
  const o = worldOptions(64);
  assert.equal(o.maxParticles, 64 * GARMENT_PARTICLES);
  assert.equal(o.maxTargets, 64 * BONES.length);
  assert.equal(o.maxBodies, 64 * (PROXIES.length + 1) + 5);
  assert.equal(o.positionPrecision, 'compensated');
  assert.equal(o.dt, 1 / 120);
  assert.equal(GARMENT_PARTICLES, CAPE_PARTICLES, 'a garment has as many particles as a cape (the cost comparison)');
});

test('garment crowd: every fourth figure wears a skirt, its waistband on the hips bone below the hips proxy', () => {
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6, 7].map(wearsSkirt), [false, false, false, true, false, false, false, true]);
  const p = skirtLocal();
  const hipsHeight = 0.95;
  const hips = PROXIES.find((x) => x.bone === 'hips')!;
  const radius = 'capsule' in hips ? hips.capsule!.radius : 0;
  for (let i = 0; i < SKIRT.around; i++) {
    const k = 3 * skirtAt(i, 0);
    assert.ok(Math.abs(Math.hypot(p[k], p[k + 2]) - SKIRT.waist) < 1e-12);
    // Below the hips capsule's lowest point, so the waistband (pinned) is clear of it
    assert.ok(p[k + 1] < hipsHeight - radius, `waistband at ${p[k + 1]} m`);
  }
  const k = 3 * skirtAt(0, SKIRT.rings - 1);
  assert.ok(Math.abs(Math.hypot(p[k], p[k + 2]) - SKIRT.hem) < 1e-12);
  const skin = waistSkin();
  assert.equal(skin.bones.length, 4 * SKIRT.around);
  for (let i = 0; i < SKIRT.around; i++) assert.deepEqual(skin.weights.slice(4 * i, 4 * i + 4), [1, 0, 0, 0]);
});
