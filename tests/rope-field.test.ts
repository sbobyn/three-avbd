// The rope field page's CPU side (examples/rope-field-scene.ts): what the count slider means, the field a
// count gets, the bar's path and the throws. The scene itself runs through World in
// tests-gpu/rope-field.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BALL, BAR, barReach, barX, COUNTS, countAt, crossingSeconds, DAMPING, FIELD, fieldLayout, GROUND_BEYOND, LINK, particleAt, pinAt, positionOf, PRESETS, ROPE, ROPE_LENGTH, ROPE_PARTICLES, SLIDER_STEPS, throwAt, WORLD, worldOptions } from '../examples/rope-field-scene.ts';

test('rope field: the count slider runs from the fewest ropes to the most, and each preset is within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p++) {
    const n = countAt(p);
    assert.ok(Number.isInteger(n) && n >= last, `non-decreasing at ${p}`);
    last = n;
  }
  // A notch is a factor of 256^(1/100) ≈ 1.06 and counts are rounded to two figures
  for (const preset of PRESETS) assert.ok(Math.abs(countAt(positionOf(preset)) / preset - 1) < 0.04, `preset ${preset}`);
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max, 'starts on a preset, below the maximum');
  assert.ok(COUNTS.max * ROPE.segments >= 100_000, 'the top of the slider is at least 100,000 segments');
});

test('rope field: every count gets a near-square grid of pins, centred, a pin each; the World holds its particles', () => {
  for (const count of [1, 2, 16, 17, 250, COUNTS.max]) {
    const l = fieldLayout(count);
    assert.ok(l.columns * l.rows >= count && l.columns * (l.rows - 1) < count, `${count}: rows`);
    assert.ok(l.rows <= l.columns && l.columns - l.rows <= 1, `${count}: near square`);
    const pins = Array.from({ length: count }, (_, k) => pinAt(l, k));
    assert.equal(new Set(pins.map((p) => p.join())).size, count);
    for (const [x, y, z] of pins) assert.ok(Math.abs(x) <= l.half[0] + 1e-9 && Math.abs(z) <= l.half[1] + 1e-9 && y === FIELD.top);
    // Near the origin (f32 far from it is STE-3701's subject)
    assert.ok(Math.hypot(...l.half) < 10);
    assert.equal(worldOptions(count).maxParticles, count * ROPE_PARTICLES);
  }
  assert.equal(particleAt(3, 0), 3 * ROPE_PARTICLES);
  assert.equal(particleAt(3, ROPE.segments), 4 * ROPE_PARTICLES - 1);
  assert.throws(() => fieldLayout(0), /positive integer/);
});

test('rope field: the ropes hang clear of the ground, the bar passes through them and is wider than a segment, and a step moves nothing past what the World was told', () => {
  assert.ok(FIELD.top - ROPE_LENGTH > 2 * BALL.radius, 'a ball on the ground is under the ropes');
  assert.ok(BAR.height + BAR.radius < FIELD.top && BAR.height - BAR.radius > FIELD.top - ROPE_LENGTH, 'the bar crosses the ropes, under the pins');
  // Contact is at the particles only: nothing narrower than their spacing may be swept through a rope
  assert.ok(2 * BAR.radius > ROPE.segment && 2 * BALL.radius > ROPE.segment);
  assert.ok(2 * ROPE.radius < FIELD.spacing, 'ropes hang apart');
  // The bar's and a ball's travel in a step, against the distance contacts are made ahead
  assert.ok(BAR.speed * WORLD.dt <= WORLD.particleContactDistance);
  assert.ok(BALL.speed * WORLD.dt <= WORLD.particleContactDistance);
});

test('rope field: the bar starts and turns at rest outside the field, and never moves faster than its speed', () => {
  for (const count of [COUNTS.min, COUNTS.start, COUNTS.max]) {
    const l = fieldLayout(count);
    const T = crossingSeconds(l);
    const reach = barReach(l);
    assert.ok(reach - BAR.radius > l.half[0], 'turns clear of the ropes');
    assert.ok(Math.abs(barX(l, 0) + reach) < 1e-12 && Math.abs(barX(l, T) - reach) < 1e-9 && Math.abs(barX(l, 2 * T) + reach) < 1e-9);
    let fastest = 0;
    for (let t = 0; t < 2 * T; t += WORLD.dt) fastest = Math.max(fastest, Math.abs(barX(l, t + WORLD.dt) - barX(l, t)) / WORLD.dt);
    assert.ok(fastest <= BAR.speed * (1 + 1e-9) && fastest > 0.99 * BAR.speed, `${count}: fastest ${fastest}`);
  }
});

test('rope field: throws start outside the field at the ropes\' height, alternate sides and aim across it', () => {
  const l = fieldLayout(COUNTS.start);
  for (let k = 0; k < 24; k++) {
    const { from, velocity } = throwAt(l, k);
    assert.ok(Math.abs(from[0]) > l.half[0] + BALL.radius, 'outside');
    assert.ok(from[1] > FIELD.top - ROPE_LENGTH && from[1] < FIELD.top, 'at the ropes\' height');
    assert.ok(Math.abs(from[2]) <= l.half[1]);
    assert.equal(Math.sign(velocity[0]), -Math.sign(from[0]), 'across the field');
    assert.equal(Math.sign(from[0]), k % 2 === 0 ? -1 : 1);
    assert.equal(Math.abs(velocity[0]), BALL.speed);
  }
});

test('rope field: the parked bar is out of every rope\'s reach, a ball is removed while still on the ground, and the damping control starts inside its range', () => {
  for (const count of [COUNTS.min, COUNTS.start, COUNTS.max]) {
    const l = fieldLayout(count);
    // From the nearest pin to the parked bar's surface, against a rope at its strain limit plus a particle's radius
    const nearest = Math.hypot(barReach(l) - l.half[0], FIELD.top - BAR.height) - BAR.radius;
    assert.ok(nearest > ROPE_LENGTH * (1 + LINK.strainLimit) + ROPE.radius + 0.1, `${count}: ${nearest}`);
  }
  assert.ok(BALL.speed * BALL.life < GROUND_BEYOND, 'a ball cannot reach the ground\'s edge in its life');
  assert.ok(DAMPING.min === 0 && DAMPING.start > DAMPING.min && DAMPING.start < DAMPING.max);
});
