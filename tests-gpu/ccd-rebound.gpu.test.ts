// No rebound from an impact's warm start (STE-3732, src/avbd3d/gpu/wgsl-ccd.ts CCD_IMPACT_BIT): with `ccd` on, a
// closed contact of a padded (sweeping) pair is marked in the step that stops it, and the next step warm-starts its λ
// at 0, not at α·γ of the impact's push, which pushed the stopped body back out (docs/FINDINGS.md 2026-12-04 "CCD
// bullets", cause 2). Bounds were stated before this file's first run (after scratch runs of scripts/ccd-bullets.ts),
// at dt 1/60 and 10 iterations:
//
// - A 10 cm box and a 10 cm hull cube, into a 2 cm fixed box wall and a static mesh wall, with the World's gravity and
//   without: at density 1 at 50, 100 and 200 m/s, and at density 1000 at 50 m/s. Each stops (its speed along the shot
//   under 10% of the shot's, its centre not past the wall's plane) and in the 12 steps after does not move away from the
//   wall faster than 0.1 m/s. On main, with gravity: 0.136-0.138 m/s at density 1 at 50 m/s, 0.053-0.055 at 100, and
//   1.79-1.82 at density 1000 at 50 m/s.
// - A resting stack of 10 boxes (0.5 m) for 2 s: with `ccd` on it is the same, bit for bit, as with it off (no pair
//   sweeps, so no contact is marked).
//
// - A sphere against either wall at 50 m/s, both densities, with and without gravity: same stop and rebound limits.
//   Before the rolling impact marker, density 1000 rebounded at 1.37-1.40 m/s on the M4 Max.
// Not asserted: Dense boxes and hulls at 100-200 m/s either pass or are spun in the impact step itself by its uneven pushes
// and leave the wall at 7.6-7.8 m/s (cause 3, not the warm start).

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const R = 0.05, S = Math.SQRT1_2, DT = 1 / 60;
const CUBE: number[] = [];
for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);

async function shot(device: GPUDevice, wall: 'box' | 'mesh', kind: 'box' | 'hull' | 'sphere', speed: number, density: number, gravity: boolean) {
  const world = await World.create({ device, maxBodies: 8, ccd: true, ...(gravity ? {} : { gravity: [0, 0, 0] as Vec3 }) });
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    if (wall === 'box') world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
    else world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: [0, 0, -S, S] as Quat });
    const common = { position: [2 + 0.5 * speed * DT, 2, 0] as Vec3, velocity: [-speed, 0, 0] as Vec3, density };
    const b: Body = kind === 'sphere' ? world.addSphere({ radius: R, ...common })! : kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], ...common })! : world.addHull({ points: CUBE, ...common })!;
    let hit = 0, passed = false, rebound = 0;
    for (let s = 1; hit === 0 ? s <= 12 : s <= hit + 12; s++) {
      world.step();
      await world.read();
      if (b.position[0] < 0) passed = true;
      if (hit === 0 && !passed && Math.abs(b.velocity[0]) < 0.1 * speed) hit = s;
      if (hit > 0) rebound = Math.max(rebound, b.velocity[0]);
    }
    return { hit, passed, rebound };
  } finally {
    world.destroy();
  }
}

gpuTest('ccd rebound: boxes and hulls stopped by a wall (light at 50-200 m/s, dense at 50) do not move back out', async (device) => {
  const rows: string[] = [];
  const failed: string[] = [];
  let worst = 0;
  for (const gravity of [true, false]) for (const wall of ['box', 'mesh'] as const) for (const kind of ['box', 'hull'] as const) {
    for (const [density, speed] of [[1, 50], [1, 100], [1, 200], [1000, 50]]) {
      const r = await shot(device, wall, kind, speed, density, gravity);
      const what = `${kind} at ${speed} m/s, density ${density}, ${wall} wall, gravity ${gravity}`;
      worst = Math.max(worst, r.rebound);
      rows.push(`${kind}/${wall}/${density}/${speed}/${gravity ? 'g' : '0'} ${r.rebound.toFixed(3)}`);
      if (r.hit === 0 || r.passed || r.rebound >= 0.1) failed.push(`${what}: hit at step ${r.hit}, passed ${r.passed}, back out at ${r.rebound} m/s`);
    }
  }
  console.log(`ccd rebound: the fastest back out ${worst.toFixed(3)} m/s (${rows.join(', ')})`);
  assert.deepEqual(failed, []);
});

gpuTest('ccd rebound: a sphere stopped by a box or mesh wall does not inherit the impact push', async device => {
  for (const wall of ['box', 'mesh'] as const) for (const gravity of [true, false]) for (const density of [1, 1000]) {
    const { hit, passed, rebound } = await shot(device, wall, 'sphere', 50, density, gravity);
    assert.ok(hit && !passed && rebound < 0.1, `${wall} gravity=${gravity} density=${density}: hit=${hit} passed=${passed} rebound=${rebound}`);
  }
});

gpuTest('ccd rebound: a resting stack is the same with ccd on as off, bit for bit', async (device) => {
  const run = async (ccd: boolean) => {
    const world = await World.create({ device, maxBodies: 16, ...(ccd ? { ccd: true } : {}) });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      const boxes: Body[] = [];
      for (let i = 0; i < 10; i++) boxes.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [0.01 * (i % 3), 0.25 + 0.5 * i, 0] })!);
      for (let s = 0; s < 120; s++) world.step();
      await world.read();
      return boxes.flatMap((b) => [...b.position, ...b.rotation, ...b.velocity]);
    } finally {
      world.destroy();
    }
  };
  const on = await run(true);
  const off = await run(false);
  assert.ok(on[9 * 10 + 1] > 4.6, `the top box at ${on[9 * 10 + 1]} m`);
  assert.deepEqual(on, off);
});
