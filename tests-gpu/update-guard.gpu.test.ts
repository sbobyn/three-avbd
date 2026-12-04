// The update guard (STE-3702; docs/FINDINGS.md 2026-12-04 "Non-finite positions", docs/API.md "Update guard"). A pour
// of 4,096 tetrahedra of 0.1 m (1.7e-4 kg) through World at dt 1/120, y up (the WC-6 first-run pour,
// scripts/contact-stability.ts `world --hz 120 --seed 1 --only-hulls --hull tetrahedron`), launches some of them; one
// runs away by kilometres an iteration until qadd's normalize overflows to a zero quaternion and the next iteration
// makes it NaN, which the contacts carry to every body it touches. Without the guard 4 of 6 such runs of 2 s went
// non-finite (M4 Max). Bound stated before the first run: with stability.updateGuard, every body's pose and velocity
// stays finite at every read of three runs.
//
// The guard also covers the step's prediction and the particle primal (STE-3703, wgsl-stability.ts). Measured first in a
// probe, then bounded: a box set moving at 1e30 m/s in a row of four is 1e30 m away after 60 steps without the guard
// (the prediction is finite but absurd) and stays where it started with it; a particle chain whose first particle's
// m/dt² overflows f32 (mass 1e38) is NaN after one step without the guard and stays finite with it, the heavy end put
// back; where it never fires, a pinned cloth with a box hashes equal to the default's at every sample (the default form
// reads its writes back, so the arithmetic compiles as before). Not with position precision, which aero or bending turn
// on: there the guard tests before writing, and an aero cloth in wind differed by 3.2e-4 m after 2 s with or without
// this extension (finishBody's precision form alone does it; FINDINGS).

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import * as THREE from 'three/webgpu';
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

gpuTest('update guard: a pour of 4,096 tetrahedra of 0.1 m at dt 1/120 stays finite', async (device) => {
  const N = 4096, half = 4;
  const shape = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1].map((x) => x * 0.1))!;
  for (let run = 0; run < 3; run++) {
    const world = await World.create({ device, maxBodies: N + 8, dt: 1 / 120, stability: { updateGuard: true } });
    try {
      for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
        const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
        size[a] = 1;
        const position: Vec3 = [0, 0, 0];
        position[a] = s * (half + 0.5);
        world.addBox({ size, position, fixed: true, friction: 0.4 });
      }
      // 16 × 16 columns 0.25 m apart, layers 0.36 m up from the floor, thrown down at 2 m/s (z up turned to y up)
      const rand = random(1);
      const bodies = [];
      for (let k = 0; k < N; k++) {
        const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
        const r = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
        const p = [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.25 * j + 0.02 * rand(), -1.9 + 0.36 * l];
        const v = [3 * (rand() - 0.5), 3 * (rand() - 0.5), -2];
        bodies.push(world.addHull({ shape, position: [p[0], p[2], -p[1]], rotation: [r[0], r[2], -r[1], r[3]], velocity: [v[0], v[2], -v[1]], friction: 0.4 })!);
      }
      let lost = 0;
      for (let read = 1; read <= 12; read++) {
        for (let k = 0; k < 20; k++) world.step();
        await world.read();
        lost = 0;
        for (const b of bodies) {
          assert.ok([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite), `run ${run}, read ${read}: a body is not finite`);
          if (!(Math.max(...b.position.map(Math.abs)) < half + 0.2)) lost++;
        }
      }
      console.log(`update guard, tetrahedron pour run ${run}: finite at every read, ${lost} of ${N} past a wall at 2 s`);
    } finally {
      world.destroy();
    }
  }
});

const finite = (xs: ArrayLike<number>) => Array.from(xs).every(Number.isFinite);

gpuTest('update guard: a body set moving at 1e30 m/s is put back to where its step started, its neighbours untouched', async (device) => {
  const run = async (updateGuard: boolean) => {
    const world = await World.create({ device, maxBodies: 16, stability: { updateGuard } });
    try {
      world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
      const boxes = [0, 1, 2, 3].map((k) => world.addBox({ size: [0.5, 0.5, 0.5], position: [k * 0.55 - 0.8, 0.25, 0] })!);
      boxes[1].set({ velocity: [1e30, 0, 0] });
      for (let s = 0; s < 60; s++) world.step();
      await world.read();
      return boxes.map((b) => ({ position: [...b.position], velocity: [...b.velocity], rotation: [...b.rotation] }));
    } finally {
      world.destroy();
    }
  };
  const off = await run(false);
  const on = await run(true);
  console.log(`update guard, a box at 1e30 m/s: off at x ${off[1].position[0].toExponential(2)}, on at x ${on[1].position[0].toFixed(4)} (from -0.25), ${on[1].velocity[0].toExponential(2)} m/s`);
  assert.ok(off[1].position[0] > 1e20, 'without the guard the prediction runs away');
  assert.ok(on.every((b) => finite([...b.position, ...b.velocity, ...b.rotation])));
  assert.ok(Math.abs(on[1].position[0] + 0.25) < 0.01 && Math.hypot(...on[1].velocity) < 1, `the box at ${on[1].position} moving ${on[1].velocity}`);
  for (const k of [0, 2, 3]) assert.ok(Math.abs(on[k].position[0] - (k * 0.55 - 0.8)) < 0.01, `box ${k} at ${on[k].position}`);
});

gpuTest('update guard: a particle whose update is not finite is put back, and its chain stays finite', async (device) => {
  const run = async (updateGuard: boolean) => {
    const world = await World.create({ device, maxBodies: 8, maxParticles: 16, stability: { updateGuard } });
    try {
      world.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true });
      // m/dt² of 1e38 kg overflows f32: the heavy particle's system is infinite and its solve NaN
      const set = world.addParticles({ positions: [0, 1, 0, 0.2, 1, 0, 0.4, 1, 0, 0.6, 1, 0], masses: [1e38, 1, 1, 1], radius: 0.05 })!;
      world.addDistanceConstraints(set, [[0, 1], [1, 2], [2, 3]], { stiffness: 1e4 });
      const reads: number[][] = [];
      for (let s = 1; s <= 60; s++) {
        world.step();
        if (s === 1 || s === 60) {
          await world.read();
          reads.push([...set.positions, ...set.velocities]);
        }
      }
      return reads;
    } finally {
      world.destroy();
    }
  };
  const off = await run(false);
  const on = await run(true);
  console.log(`update guard, a particle of 1e38 kg: off finite after one step ${finite(off[0])}; on finite ${finite(on[0]) && finite(on[1])}, heavy end at ${on[1].slice(0, 3).map((x) => x.toFixed(4))}`);
  assert.ok(!finite(off[0]), 'without the guard the chain is not finite');
  assert.ok(finite(on[0]) && finite(on[1]));
  assert.ok(Math.hypot(on[1][0], on[1][1] - 1, on[1][2]) < 1e-3, `the heavy end at ${on[1].slice(0, 3)}`);
});

gpuTest('update guard: a cloth where it never fires runs the default\'s trajectory bit for bit', async (device) => {
  const run = async (stability?: object) => {
    const world = await World.create({ device, maxBodies: 8, maxParticles: 256, ...(stability ? { stability } : {}) });
    try {
      world.addBox({ size: [4, 0.2, 4], position: [0, -1, 0], fixed: true });
      const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [0.2, 0.3, 0.1] })!;
      const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, 9, 9), { stretch: 2e3, pins: [0, 9] })!;
      const hashes: string[] = [];
      for (let s = 1; s <= 120; s++) {
        world.step();
        if (s % 30 === 0) {
          await world.read();
          hashes.push(createHash('sha1').update(new Float64Array([...cloth.set.positions, ...box.position, ...box.rotation])).digest('hex'));
        }
      }
      return hashes;
    } finally {
      world.destroy();
    }
  };
  // Against the opt-out (2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702;
  // this compared with run(), the default, while the guard was off by default)
  assert.deepEqual(await run({ updateGuard: true }), await run({ updateGuard: false }));
  assert.deepEqual(await run(), await run({ updateGuard: true }), 'the default is the guard');
});
