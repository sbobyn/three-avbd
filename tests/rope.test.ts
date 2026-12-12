// The rope page's CPU side (examples/rope-scene.ts): the starting layout and the controls' choices. The World
// runs in tests-gpu/rope-scene.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BEAM, CRATE, layOnGround, overBeam, POST, RATIOS, ROPE, ropeMass, SEGMENTS, TIE, worldOptions } from '../examples/rope-scene.ts';

test('rope: the starting layout starts at the crate\'s tie, keeps its spacing and stays clear of the beam\'s legs and the post', () => {
  for (const segments of SEGMENTS.choices) {
    const points = layOnGround(segments);
    assert.equal(points.length, segments + 1);
    assert.deepEqual(points[0], [CRATE.x + TIE[0], ROPE.radius, 0]);
    for (let i = 1; i < points.length; i++) {
      const d = Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1], points[i][2] - points[i - 1][2]);
      // Exact along the lanes; a chord across a half-circle turn is a little shorter
      assert.ok(d <= ROPE.segment + 1e-12 && d >= 0.99 * ROPE.segment, `spacing ${d} at ${i}`);
    }
    for (const [x, y, z] of points) {
      assert.equal(y, ROPE.radius);
      assert.ok(Math.hypot(x - POST.x, z - POST.z) > POST.radius + ROPE.radius, 'clear of the post');
      // The legs stand at z = ±(halfLength + radius + leg / 2)
      const legZ = BEAM.halfLength + BEAM.radius + BEAM.leg / 2;
      assert.ok(Math.abs(z) < legZ - BEAM.leg / 2 - ROPE.radius || Math.abs(x - BEAM.x) > BEAM.leg / 2 + ROPE.radius, 'clear of the legs');
      assert.ok(Math.abs(x) < 6 && Math.abs(z) < 6, 'on the ground');
    }
  }
});

test('rope: the controls\' choices include where the page starts, and the World is sized for the rope', () => {
  assert.ok(SEGMENTS.choices.includes(SEGMENTS.start));
  assert.ok(RATIOS.choices.includes(RATIOS.start));
  assert.equal(worldOptions(120).maxParticles, 121);
  assert.ok(Math.abs(ropeMass(120) - 0.6) < 1e-12);
});

test('the pulley starts tied on top and clears the floor, crate and beam', () => {
  const { path, crateAt } = overBeam();
  assert.equal(path.length, 61);
  assert.deepEqual(path[0], [crateAt[0], crateAt[1] + TIE[0], 0]);
  assert.ok(path.at(-1)![0] > BEAM.x && path[0][0] < BEAM.x);
  for (const [i, [x,y,z]] of path.entries()) {
    assert.ok(y >= ROPE.radius - 1e-9);
    assert.ok(Math.hypot(x - BEAM.x, y - BEAM.height) >= BEAM.radius + ROPE.radius);
    assert.ok(x >= crateAt[0] + TIE[0] || y >= crateAt[1] + TIE[0]);
    if (!i) continue;
    const prev = path[i - 1];
    const distance = Math.hypot(x - prev[0], y - prev[1], z - prev[2]);
    assert.ok(distance > .98 * ROPE.segment && distance <= ROPE.segment + 1e-10);
  }
});
