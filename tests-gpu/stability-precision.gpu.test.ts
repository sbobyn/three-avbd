// `stability` with `positionPrecision: 'compensated'` (STE-3702; docs/FINDINGS.md 2026-12-04 "Light-body launch",
// docs/API.md "Trust region and contact penalty cap"). With compensated positions the variants test and scale the
// update before anything is written (./wgsl-stability.ts), and that text compiles to other arithmetic: not bit-identical
// to compensated alone even where they never act (measured 3.2e-9 m at the origin, 4.0e-9 m at 1e4 m, a 256-box
// pile over 300 steps; with f32 positions the same options are bit-identical there). Bounds stated before the first
// run of this test:
//   - the pile at 1e4 m, compensated, updateGuard + a trust region of 1e30: every position within 1e-6 m and every
//     rotation component within 1e-6 of compensated alone, sampled every 30 steps for 300;
//   - a World with updateGuard and a trust region of 0.25 / 0.25 that adds a bending cloth after its first step turns
//     compensated there (bending Worlds default to it) and keeps the box and the cloth finite for 120 steps, the box
//     resting within 1 cm of its height;
//   - 1,024 tetrahedra of 0.1 m poured at dt 1/60 with compensated positions and that trust region (seed 1, 2 s):
//     every body finite, none faster than 50 m/s, at most 3 past a wall.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { convexHull, type Vec3, World } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

gpuTest('stability with compensated positions: within 1e-6 of compensated alone where it never acts', async (device) => {
  const run = async (stability?: object) => {
    const w = await World.create({ device, maxBodies: 300, positionPrecision: 'compensated', ...(stability ? { stability } : {}) });
    const o = 1e4;
    w.addBox({ size: [8, 1, 8], position: [o, -0.5, -o], fixed: true });
    const rand = random(3);
    const bodies = [];
    for (let k = 0; k < 256; k++) {
      const size: Vec3 = [0.2 + 0.2 * rand(), 0.2 + 0.2 * rand(), 0.2 + 0.2 * rand()];
      bodies.push(w.addBox({ size, position: [o + (k % 8) * 0.5 - 1.75, 0.5 + Math.floor(k / 64) * 0.5 + 0.1 * rand(), -o + (Math.floor(k / 8) % 8) * 0.5 - 1.75] })!);
    }
    const samples: number[][] = [];
    for (let s = 1; s <= 300; s++) {
      w.step();
      if (s % 30 === 0) {
        await w.read();
        samples.push(bodies.flatMap((b) => [...b.position, ...b.rotation]));
      }
    }
    w.destroy();
    return samples;
  };
  // Against the guard's opt-out (2026-12-04, lead-authorised: update guard and hull vertex contacts on by default,
  // STE-3702; this was run(), the default, while the guard was off by default)
  const plain = await run({ updateGuard: false });
  const both = await run({ updateGuard: true, trustRegion: { rotation: 1e30, translation: 1e30 } });
  let worst = 0;
  both.forEach((r, i) => r.forEach((x, k) => (worst = Math.max(worst, Math.abs(x - plain[i][k])))));
  console.log(`stability with compensated positions, never acting: worst difference ${worst.toExponential(2)}`);
  assert.ok(worst < 1e-6, `${worst}`);
});

gpuTest('stability with the compensated positions a bending World turns on keeps it finite', async (device) => {
  const world = await World.create({ device, maxBodies: 8, maxParticles: 64, stability: { updateGuard: true, trustRegion: { rotation: 0.25, translation: 0.25 } } });
  try {
    world.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true });
    const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [1, 0.1, 1] })!;
    world.step();
    assert.equal(world.solver.positionPrecision, null);
    const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, 7, 7), { stretch: 2e3, pins: [0, 7], bending: 2e-3 })!;
    assert.equal(world.solver.positionPrecision, 'compensated');
    for (let s = 0; s < 120; s++) world.step();
    await world.read();
    assert.ok([...box.position, ...box.rotation, ...cloth.set.positions, ...cloth.set.velocities].every(Number.isFinite), 'finite');
    assert.ok(Math.abs(box.position[1] - 0.1) < 0.01, `box at ${box.position[1]}`);
  } finally {
    world.destroy();
  }
});

gpuTest('stability with compensated positions: a pour of 1,024 tetrahedra at dt 1/60 throws none of them', async (device) => {
  const N = 1024, half = 2;
  const shape = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1].map((x) => x * 0.1))!;
  const world = await World.create({ device, maxBodies: N + 8, dt: 1 / 60, positionPrecision: 'compensated', stability: { trustRegion: { rotation: 0.25, translation: 0.25 } } });
  try {
    for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
      const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
      size[a] = 1;
      const position: Vec3 = [0, 0, 0];
      position[a] = s * (half + 0.5);
      world.addBox({ size, position, fixed: true, friction: 0.4 });
    }
    // 8 × 8 columns 0.25 m apart, 16 layers 0.2 m apart from 0.4 m above the floor, thrown down at 2 m/s (the pour of launch.gpu.test.ts)
    const rand = random(1);
    const bodies = [];
    for (let k = 0; k < N; k++) {
      const i = k % 8, j = Math.floor(k / 8) % 8, l = Math.floor(k / 64);
      const u = [rand() - 0.5, rand() - 0.5, rand() - 0.5], a = Math.PI * rand(), n = Math.hypot(...u), sn = Math.sin(a / 2) / n;
      const p = [-0.9 + 0.25 * i + 0.02 * rand(), -1.6 + 0.2 * l, -0.9 + 0.25 * j + 0.02 * rand()];
      const v = [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)];
      bodies.push(world.addHull({ shape, position: p as Vec3, rotation: [u[0] * sn, u[1] * sn, u[2] * sn, Math.cos(a / 2)], velocity: v as Vec3, friction: 0.4 })!);
    }
    let fastest = 0, lost = 0;
    for (let read = 1; read <= 12; read++) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
      lost = 0;
      for (const b of bodies) {
        assert.ok([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite), `read ${read}: a body is not finite`);
        fastest = Math.max(fastest, Math.hypot(...b.velocity));
        if (!(Math.max(...b.position.map(Math.abs)) < half + 0.2)) lost++;
      }
    }
    console.log(`stability with compensated positions, tetrahedron pour: fastest ${fastest.toFixed(1)} m/s, ${lost} of ${N} past a wall at 2 s`);
    assert.ok(fastest < 50, `a body reached ${fastest} m/s`);
    assert.ok(lost <= 3, `${lost} past a wall`);
  } finally {
    world.destroy();
  }
});
