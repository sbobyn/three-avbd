// The trust region (STE-3702; docs/FINDINGS.md 2026-12-04 "Light-body launch", docs/API.md "Update guard and trust
// region"). A pour of 4,096 tetrahedra of 0.1 m (1.7e-4 kg) through World at dt 1/60, y up (the WC-6 first-run pour,
// scripts/contact-stability.ts `world --hz 60 --seed 1 --only-hulls --hull tetrahedron`): by default 123-177 of them
// are lost over 5 s in three seeds, some thrown at 1e6-1e7 m/s (M4 Max). Bound stated before the first run of this
// test: with stability.trustRegion { rotation: 0.25, translation: 0.25 }, over 2 s of each of two seeds every body
// stays finite, none is ever faster than 50 m/s, and at most 10 of 4,096 end up past a wall.

import assert from 'node:assert/strict';
import { convexHull, type Quat, type Vec3, World } from '../src/lib/index.ts';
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

gpuTest('trust region: a pour of 4,096 tetrahedra of 0.1 m at dt 1/60 throws none of them', async (device) => {
  const N = 4096, half = 4;
  const shape = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1].map((x) => x * 0.1))!;
  for (const seed of [1, 37]) {
    const world = await World.create({ device, maxBodies: N + 8, dt: 1 / 60, stability: { trustRegion: { rotation: 0.25, translation: 0.25 } } });
    try {
      for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
        const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
        size[a] = 1;
        const position: Vec3 = [0, 0, 0];
        position[a] = s * (half + 0.5);
        world.addBox({ size, position, fixed: true, friction: 0.4 });
      }
      // 16 × 16 columns 0.25 m apart, layers 0.36 m up from the floor, thrown down at 2 m/s (z up turned to y up)
      const rand = random(seed);
      const bodies = [];
      for (let k = 0; k < N; k++) {
        const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
        const r = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
        const p = [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.25 * j + 0.02 * rand(), -1.9 + 0.36 * l];
        const v = [3 * (rand() - 0.5), 3 * (rand() - 0.5), -2];
        bodies.push(world.addHull({ shape, position: [p[0], p[2], -p[1]], rotation: [r[0], r[2], -r[1], r[3]], velocity: [v[0], v[2], -v[1]], friction: 0.4 })!);
      }
      let fastest = 0, lost = 0;
      for (let read = 1; read <= 12; read++) {
        for (let k = 0; k < 10; k++) world.step();
        await world.read();
        lost = 0;
        for (const b of bodies) {
          assert.ok([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite), `seed ${seed}, read ${read}: a body is not finite`);
          fastest = Math.max(fastest, Math.hypot(...b.velocity));
          if (!(Math.max(...b.position.map(Math.abs)) < half + 0.2)) lost++;
        }
      }
      console.log(`trust region, tetrahedron pour seed ${seed}: fastest ${fastest.toFixed(1)} m/s, ${lost} of ${N} past a wall at 2 s`);
      assert.ok(fastest < 50, `seed ${seed}: a body reached ${fastest} m/s`);
      assert.ok(lost <= 10, `seed ${seed}: ${lost} past a wall`);
    } finally {
      world.destroy();
    }
  }
});
