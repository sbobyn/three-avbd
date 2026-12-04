// The ragdolls-on-cloth page's CPU side (examples/ragdoll-cloth-scene.ts): the counts it offers, the room a count
// gets, and where the ragdolls start. The scene itself runs through World in tests-gpu/ragdoll-cloth.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COUNTS, FIXED_BODIES, LYING, RAGDOLL_BODIES, ragdollStart, SHEET, SHEET_PARTICLES, STACK, stackLayout, START, WORLD, worldOptions } from '../examples/ragdoll-cloth-scene.ts';

test('ragdolls on cloth: the page starts on one of its counts, spans §7 row 5\'s 1k to 5k bodies, and each count gets room', () => {
  assert.ok(COUNTS.includes(START as (typeof COUNTS)[number]));
  assert.ok(COUNTS.some((n) => n * RAGDOLL_BODIES <= 1_100) && COUNTS.some((n) => n * RAGDOLL_BODIES >= 4_900 && n * RAGDOLL_BODIES <= 5_000));
  assert.equal(SHEET_PARTICLES, 10_000);
  for (const count of COUNTS) {
    const options = worldOptions(count);
    assert.equal(options.maxBodies, FIXED_BODIES + count * RAGDOLL_BODIES);
    assert.equal(options.maxParticles, SHEET_PARTICLES);
    assert.equal(options.dt, WORLD.dt);
    assert.equal(options.iterations, WORLD.iterations);
    assert.equal(options.particleMarginFraction, 0.1);
  }
  assert.throws(() => stackLayout(0), /positive integer/);
});

test('ragdolls on cloth: lying ragdolls start apart, over the cloth inside its edge, each layer above the last', () => {
  for (const count of COUNTS) {
    const { perLayer, layers } = stackLayout(count);
    assert.equal(layers, Math.ceil(count / perLayer));
    const starts = Array.from({ length: count }, (_, n) => ragdollStart(n, count).at);
    for (let n = 0; n < count; n++) {
      const [x, y, z] = starts[n];
      // A lying ragdoll reaches 0.85 m towards −z (head) and 0.9 m towards +z (feet) from its pelvis, 0.3 m across
      assert.ok(Math.abs(x) + 0.3 <= SHEET.size / 2 && z - 0.85 >= -SHEET.size / 2 && z + 0.9 <= SHEET.size / 2, `${count}: ragdoll ${n} over the cloth`);
      assert.ok(y >= SHEET.height + STACK.drop, `${count}: ragdoll ${n} above the cloth`);
      assert.equal(y, starts[n % perLayer][1] + Math.floor(n / perLayer) * LYING.layer);
      for (let m = 0; m < n; m++) {
        const [x2, y2, z2] = starts[m];
        if (y2 !== y) continue;
        assert.ok(Math.abs(x2 - x) >= STACK.spacing - 1e-9 || Math.abs(z2 - z) >= LYING.along - 1e-9, `${count}: ragdolls ${m} and ${n} apart`);
      }
    }
  }
});
