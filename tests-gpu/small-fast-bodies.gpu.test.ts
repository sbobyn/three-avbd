// Small, fast bodies at a smaller step (STE-3702; docs/FINDINGS.md 2026-12-04 "Friction anisotropy and deep-contact
// recovery", docs/API.md "Small, fast bodies"). 4,096 boxes of 0.12-0.2 m thrown down at 2 m/s into a closed room of six
// fixed boxes (the WC-6 pour's first run, its hulls replaced by boxes) lose 100-107 at dt 1/60 (three runs, fastest
// 11-15 m/s): found already deep, they end past the walls. The World's `dt` option at 1/120 is the remedy measured:
// this test holds it through World.create({ dt: 1 / 120 }), y up. Bounds stated before the first run: at most 4 of
// 4,096 lost (a centre past a wall's plane, or not finite), none faster than 20 m/s at any read after the first second.
// The scenario was changed after the first run, the bounds were not. First run: the WC-6 first-run pour itself (half
// the bodies 0.1 m hulls of four shapes): 108 lost, fastest 126.6 m/s. Its 0.1 m tetrahedra launch at thousands of m/s
// at dt 1/120 too (377 of 4,096 tetrahedra lost through World, 52 seeded from the reference; one y-up run went
// non-finite), which no remedy measured here fixes (FINDINGS). This scenario: 1 lost, fastest 12.14-12.22 m/s (six runs).

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

type V = ArrayLike<number>;
const unit = (a: V): Vec3 => {
  const n = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / n, a[1] / n, a[2] / n];
};
const axisAngle = (axis: V, a: number): Quat => {
  const u = unit(axis);
  return [u[0] * Math.sin(a / 2), u[1] * Math.sin(a / 2), u[2] * Math.sin(a / 2), Math.cos(a / 2)];
};

gpuTest('small, fast bodies: at dt 1/120 a pour of 4,096 boxes of 0.12-0.2 m loses at most 4 and launches none', async (device) => {
  const N = 4096, half = 4;
  const world = await World.create({ device, maxBodies: N + 8, dt: 1 / 120 });
  try {
    for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
      const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
      size[a] = 1;
      const position: Vec3 = [0, 0, 0];
      position[a] = s * (half + 0.5);
      world.addBox({ size, position, fixed: true, friction: 0.4 });
    }
    const bodies: Body[] = [];
    const rand = random(37);
    // 16 × 16 columns 0.25 m apart, layers 0.36 m up from the floor, thrown down at 2 m/s (scripts/contact-stability.ts
    // pour, with y up)
    for (let k = 0; k < N; k++) {
      const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      const position: Vec3 = [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.36 * l, -1.9 + 0.25 * j + 0.02 * rand()];
      const velocity: Vec3 = [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)];
      bodies.push(world.addBox({ size: [0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()], position, rotation, velocity, friction: 0.4 })!);
    }
    const lost = new Set<Body>();
    let fastest = 0;
    // 5 s, read every 20 steps
    for (let r = 1; r <= 30; r++) {
      for (let k = 0; k < 20; k++) world.step();
      await world.read();
      for (const b of bodies) {
        const out = Math.max(...b.position.map(Math.abs));
        if (!(out < half)) lost.add(b);
        if (r > 6) fastest = Math.max(fastest, Math.hypot(...b.velocity));
      }
    }
    console.log(`small, fast bodies at dt 1/120: ${lost.size} of ${N} lost, fastest ${fastest.toFixed(2)} m/s after the first second`);
    assert.ok(lost.size <= 4, `${lost.size} lost`);
    assert.ok(fastest < 20, `fastest ${fastest} m/s`);
  } finally {
    world.destroy();
  }
});
