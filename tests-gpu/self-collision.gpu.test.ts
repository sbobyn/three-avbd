// Particle self-collision C1 on the GPU (STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3 and §9): there is no
// CPU reference for collision (§8.1), so the cases are geometric, near the origin (STE-3701 covers f32
// away from it):
// - D3-7's acceptance: two sheets dropped crosswise onto a table, no non-excluded pair closer than
//   r − margin − 1 mm at any sample, and at rest no closer than the sphere-contact distance less 2 mm;
//   the same pair without selfCollision passes through itself (the control);
// - one sheet dropped edge-on, folding onto itself, at 120 Hz, with the same bound, and its control;
// - only self-colliding cloths collide with each other: a sheet without the option falls through one
//   with it, onto the table;
// - the crosswise pair with strainLimit 0.05 and bending 1e-3 N·m as well (no cross springs): finite,
//   no overflow, the same bound (stated before its first run).
// Bounds were stated before measuring (scripts/cloth-self-collision.ts' header); measured values are
// printed. 10 iterations: the crosswise case measured the same at 10, 20 and 40, and so did the fold at
// 120 Hz. The fold at 60 Hz misses the bound at every iteration count (7–11 mm): its crease closes by
// more than r + 2 × margin a step, past what detection once a step catches (the script's fold rows,
// docs/FINDINGS.md), so it runs at 120 Hz here.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import type { Cloth } from '../src/lib/cloth.ts';
import { World } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

const MARGIN = 0.01; // the default contact margin these Worlds keep

/** The closest pair of particles over the cloths that neither an edge nor a hinge (the two vertices opposite an interior edge) joins, brute force. */
function closest(cloths: Cloth[]): number {
  const pos: number[] = [];
  const joined = new Set<string>();
  let base = 0;
  for (const c of cloths) {
    const e = c.topology.edges;
    for (let k = 0; k < e.length; k += 2) joined.add(`${base + Math.min(e[k], e[k + 1])},${base + Math.max(e[k], e[k + 1])}`);
    const h = c.topology.bendPairs;
    for (let k = 0; k < h.length; k += 2) joined.add(`${base + h[k]},${base + h[k + 1]}`);
    pos.push(...c.set.positions);
    base += c.set.count;
  }
  let min = Infinity;
  const n = pos.length / 3;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(pos[3 * i] - pos[3 * j], pos[3 * i + 1] - pos[3 * j + 1], pos[3 * i + 2] - pos[3 * j + 2]);
      if (d < min && !joined.has(`${i},${j}`)) min = d;
    }
  }
  return min;
}

const flat = (h: number, turn = 0) => new THREE.Matrix4().makeTranslation(0, h, 0).multiply(new THREE.Matrix4().makeRotationY(turn)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));

async function table(device: GPUDevice, particles: number, hz = 60) {
  const world = await World.create({ device, maxBodies: 4, maxParticles: particles, dt: 1 / hz, iterations: 10 });
  world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
  return world;
}

gpuTest('self-collision: two sheets dropped crosswise keep apart (D3-7 acceptance), and pass through each other without it', async (device) => {
  for (const self of [true, false]) {
    const world = await table(device, 2 * 231);
    const sheets = [0.3, 0.45].map((h, k) => world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: flat(h, (k * Math.PI) / 2), density: 0.2, friction: 0.5, selfCollision: self })!);
    const r = sheets[0].set.radius;
    let worst = Infinity;
    let rest = Infinity;
    for (let f = 1; f <= 480; f++) {
      world.update(1 / 60);
      if (f % 15) continue;
      await world.read();
      assert.ok(sheets.every((s) => s.set.positions.every(Number.isFinite)), 'finite');
      const d = closest(sheets);
      worst = Math.min(worst, d);
      if (f >= 360) rest = Math.min(rest, d);
    }
    const counters = await world.solver.readCounters();
    world.destroy();
    assert.equal(counters.overflow, 0);
    console.log(`self-collision crosswise ${self ? 'on' : 'off'}: closest non-excluded pair ${(1e3 * worst).toFixed(1)} mm at worst, ${(1e3 * rest).toFixed(1)} mm from 6 s (r ${(1e3 * r).toFixed(1)} mm)`);
    if (self) {
      assert.ok(worst >= r - MARGIN - 1e-3, `worst ${worst} against r − margin − 1 mm`);
      assert.ok(rest >= 2 * r - MARGIN - 2e-3, `at rest ${rest} against the sphere-contact distance less 2 mm`);
    } else {
      assert.ok(worst < 0.01, `the control interpenetrates: ${worst}`);
    }
  }
});

gpuTest('self-collision: a sheet dropped edge-on folds onto itself without passing through', async (device) => {
  for (const self of [true, false]) {
    const world = await table(device, 441, 120);
    const m = new THREE.Matrix4().makeTranslation(0, 0.52, 0).multiply(new THREE.Matrix4().makeRotationX((5 * Math.PI) / 180));
    const sheet = world.addCloth(new THREE.PlaneGeometry(1, 1, 20, 20), { matrix: m, density: 0.2, friction: 0.5, selfCollision: self })!;
    const r = sheet.set.radius;
    let worst = Infinity;
    for (let f = 1; f <= 240; f++) {
      world.update(1 / 60);
      if (f % 15) continue;
      await world.read();
      worst = Math.min(worst, closest([sheet]));
    }
    world.destroy();
    console.log(`self-collision fold ${self ? 'on' : 'off'}: closest non-excluded pair ${(1e3 * worst).toFixed(1)} mm`);
    if (self) assert.ok(worst >= r - MARGIN - 1e-3, `worst ${worst}`);
    else assert.ok(worst < 0.01, `the control passes through itself: ${worst}`);
  }
});

gpuTest('self-collision: a cloth without the option does not collide with one that has it', async (device) => {
  const world = await table(device, 2 * 231);
  const lower = world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: flat(0.3), density: 0.2, selfCollision: true })!;
  const upper = world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: flat(0.45, Math.PI / 2), density: 0.2 })!;
  for (let f = 0; f < 240; f++) world.update(1 / 60);
  await world.read();
  const d = closest([lower, upper]);
  world.destroy();
  assert.ok(lower.selfCollision && !upper.selfCollision);
  assert.ok(d < 0.01, `they pass through each other: ${d}`);
});

gpuTest('self-collision with strainLimit and bending: the crosswise pair holds the same bound', async (device) => {
  const world = await table(device, 2 * 231);
  const sheets = [0.3, 0.45].map((h, k) => world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: flat(h, (k * Math.PI) / 2), density: 0.2, friction: 0.5, strainLimit: 0.05, bending: 1e-3, selfCollision: true })!);
  const r = sheets[0].set.radius;
  let worst = Infinity;
  for (let f = 1; f <= 300; f++) {
    world.update(1 / 60);
    if (f % 15) continue;
    await world.read();
    assert.ok(sheets.every((s) => s.set.positions.every(Number.isFinite)), 'finite');
    worst = Math.min(worst, closest(sheets));
  }
  const counters = await world.solver.readCounters();
  world.destroy();
  console.log(`self-collision crosswise with strainLimit and bending: closest non-excluded pair ${(1e3 * worst).toFixed(1)} mm`);
  assert.equal(counters.overflow, 0);
  assert.ok(worst >= r - MARGIN - 1e-3, `worst ${worst}`);
});
