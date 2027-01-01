// Speculative contacts for moving particle pairs on the GPU (STE-3728, src/avbd3d/gpu/wgsl-particle-ccd.ts, World
// `particleCcd`), geometric cases at 60 Hz (bounds stated before the first run, docs/FINDINGS.md):
// - one sheet dropped edge-on folds onto itself (within one set, under selfCollision): with the option, no
//   non-excluded pair closer than r − margin − 1 mm at any sample; without it this misses at 60 Hz (printed only;
//   tests-gpu/self-collision.gpu.test.ts runs it at 120 Hz for that reason);
// - two sheets of different sets dropped crosswise from 1 m (sheet on sheet): the same bound with the option, and the
//   counts of both bounds read back, finite;
// - (2026-12-04) the fold with the particle-pair scope, `particleCcd: 'particles'`: the same bound.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import type { Cloth } from '../src/lib/cloth.ts';
import { World } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

const MARGIN = 0.01; // the default contact margin these Worlds keep

/** The closest pair of particles over the cloths that neither an edge nor a hinge joins, brute force. */
function closest(cloths: Cloth[]): number {
  const pos: number[] = [];
  const joined = new Set<string>();
  let base = 0;
  for (const c of cloths) {
    const e = c.topology.edges;
    for (let k = 0; k < e.length; k += 2) joined.add(`${base + Math.min(e[k], e[k + 1])},${base + Math.max(e[k], e[k + 1])}`);
    const h = c.topology.bendPairs;
    for (let k = 0; k < h.length; k += 2) joined.add(`${base + Math.min(h[k], h[k + 1])},${base + Math.max(h[k], h[k + 1])}`);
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

async function table(device: GPUDevice, particles: number, particleCcd: boolean) {
  const world = await World.create({ device, maxBodies: 4, maxParticles: particles, dt: 1 / 60, iterations: 10, particleCcd });
  world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
  return world;
}

gpuTest('particleCcd: a sheet folding onto itself at 60 Hz keeps apart (and misses without it)', async (device) => {
  for (const on of [true, false]) {
    const world = await table(device, 441, on);
    const m = new THREE.Matrix4().makeTranslation(0, 0.52, 0).multiply(new THREE.Matrix4().makeRotationX((5 * Math.PI) / 180));
    const sheet = world.addCloth(new THREE.PlaneGeometry(1, 1, 20, 20), { matrix: m, density: 0.2, friction: 0.5, selfCollision: true })!;
    const r = sheet.set.radius;
    let worst = Infinity;
    for (let f = 1; f <= 240; f++) {
      world.update(1 / 60);
      if (f % 15) continue;
      await world.read();
      worst = Math.min(worst, closest([sheet]));
    }
    const counters = await world.solver.readCounters();
    world.destroy();
    console.log(`particleCcd fold at 60 Hz ${on ? 'on' : 'off'}: closest non-excluded pair ${(1e3 * worst).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)} mm)${on ? `; sweeps cut short ${counters.particleCcdReachCapped}, pairs capped ${counters.particleCcdCapped}` : ''}`);
    assert.equal(counters.overflow, 0);
    if (on) assert.ok(worst >= r - MARGIN - 1e-3, `worst ${worst} against r − margin − 1 mm`);
  }
});

gpuTest('particleCcd: two sheets of different sets dropped crosswise from 1 m keep apart; both counts read back', async (device) => {
  const world = await table(device, 2 * 231, true);
  const flat = (h: number, turn: number) => new THREE.Matrix4().makeTranslation(0, h, 0).multiply(new THREE.Matrix4().makeRotationY(turn)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
  const sheets = [0.3, 1.3].map((h, k) => world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: flat(h, (k * Math.PI) / 2), density: 0.2, friction: 0.5, selfCollision: true })!);
  const r = sheets[0].set.radius;
  let worst = Infinity;
  for (let f = 1; f <= 240; f++) {
    world.update(1 / 60);
    if (f % 5) continue;
    await world.read();
    assert.ok(sheets.every((s) => s.set.positions.every(Number.isFinite)), 'finite');
    worst = Math.min(worst, closest(sheets));
  }
  const counters = await world.solver.readCounters();
  world.destroy();
  console.log(`particleCcd crosswise from 1 m: closest non-excluded pair ${(1e3 * worst).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)} mm); sweeps cut short ${counters.particleCcdReachCapped}, pairs capped ${counters.particleCcdCapped}`);
  assert.equal(counters.overflow, 0);
  assert.ok(Number.isSafeInteger(counters.particleCcdReachCapped) && Number.isSafeInteger(counters.particleCcdCapped));
  assert.ok(worst >= r - MARGIN - 1e-3, `worst ${worst} against r − margin − 1 mm`);
});

// The particle-pair scope (`particleCcd: 'particles'`, 2026-12-04; bound stated before the first run): the fold at
// 60 Hz holds the same bound as `true`, since its pairs are two particles of one set
gpuTest("particleCcd 'particles': a sheet folding onto itself at 60 Hz keeps apart", async (device) => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 441, dt: 1 / 60, iterations: 10, particleCcd: 'particles' });
  world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
  const m = new THREE.Matrix4().makeTranslation(0, 0.52, 0).multiply(new THREE.Matrix4().makeRotationX((5 * Math.PI) / 180));
  const sheet = world.addCloth(new THREE.PlaneGeometry(1, 1, 20, 20), { matrix: m, density: 0.2, friction: 0.5, selfCollision: true })!;
  const r = sheet.set.radius;
  let worst = Infinity;
  for (let f = 1; f <= 240; f++) {
    world.update(1 / 60);
    if (f % 15) continue;
    await world.read();
    worst = Math.min(worst, closest([sheet]));
  }
  const counters = await world.solver.readCounters();
  world.destroy();
  console.log(`particleCcd 'particles' fold at 60 Hz: closest non-excluded pair ${(1e3 * worst).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)} mm); sweeps cut short ${counters.particleCcdReachCapped}, pairs capped ${counters.particleCcdCapped}`);
  assert.equal(counters.overflow, 0);
  assert.ok(worst >= r - MARGIN - 1e-3, `worst ${worst} against r − margin − 1 mm`);
});

gpuTest('particleCcd: destroying a World while frozen dispatch sizes map does not read the released colours', async device => {
  const world = await World.create({
    device, maxBodies: 1, maxParticles: 3, particleCcd: 'particles', clashFallback: 'serial',
    dispatch: { staticColors: true, blockPrimal: true },
  });
  try {
    const set = world.addParticles({ positions: [-1, 0, 0, 0, 0, 0, 1, 0, 0], radius: 0.1 })!;
    world.addDistanceConstraints(set, [0, 1, 1, 2], { stiffness: 50 });
    world.step();
    const first = await world.solver.readCounters();
    assert.equal(first.clashes, 0);
    assert.ok(first.colors > 0);
    world.step(); // First frozen step. The next read normally prepares the block plan.
    device.pushErrorScope('validation');
    try {
      const pending = world.solver.readCounters();
      world.destroy();
      const last = await pending;
      assert.equal(last.colors, first.colors);
      assert.equal(last.particleCcdCapped, 0);
    } finally {
      assert.equal(await device.popErrorScope(), null);
    }
  } finally { world.destroy(); }
});

gpuTest('particleCcd: a small fixed sphere keeps the same eight incoming large particles in either slot order', async device => {
  // Sixteen small spheres put the twelve movers above the large-body cutoff.
  // Only findFixedLarge can see these pairs. The nearest eight arrive in a different order.
  const arrivals = [0.89, 0.13, 0.66, 0.72, 0.23, 0.52, 0.41, 0.28, 0.38, 0.81, 0.61, 0.77];
  const incoming = arrivals.map((time, id) => ({ time, id, gap: 0.069 + 0.003 * ((id * 7) % 12) }));
  for (const order of [incoming, incoming.slice().reverse()]) {
    const world = await World.create({
      device, maxBodies: 16, maxParticles: 12, gravity: [0, 0, 0], dt: 1 / 60, iterations: 1, particleCcd: true,
    });
    try {
      world.addSphere({ radius: 0.025, fixed: true });
      for (let i = 1; i < 16; i++) world.addSphere({ radius: 0.025, fixed: true, position: [0, 2 + i, 2] });
      world.addParticles({
        radius: 0.12, positions: order.flatMap(p => [0.145 + p.gap, 0, 0]),
        velocities: order.flatMap(p => [-p.gap / (p.time * world.dt), 0, 0]),
      });
      world.step();
      const contacts = await world.solver.readContactList();
      const hits = contacts.map(({ a, b }) => {
        assert.equal(b, 0);
        return order[a - world.solver.particleBase].id;
      });
      assert.deepEqual(hits.sort((a, b) => a - b), [1, 2, 4, 5, 6, 7, 8, 10]);
      const counts = await world.solver.readCounters();
      assert.equal(counts.particleCcdCapped, 4);
      assert.equal(counts.overflow, 0);
    } finally { world.destroy(); }
  }
});

// Pinned particles lie in the path of the last particle, moving 0.3 m this step.
// Six head-on hits before x = 0.32, then three equally urgent hits there. The
// glancing candidate is closer than most but has very little closing speed.
gpuTest('particleCcd: cap by closing time, then slot, preserving touching and ordinary speculative pairs', async (device) => {
  const targets = [0.40, 0.36, 0.32, 0.32, 0.32, 0.30, 0.28, 0.26, 0.24, 0.22, 0.21, 0.19, -0.24];
  const points = [...targets.flatMap(x => [x, 0, 0]), 0.004, 0.218, 0, 0, 0, 0];
  const probe = points.length / 3 - 1;
  for (const scope of [true, 'particles'] as const) {
    const pad = scope === true ? 0.015 : 0;
    const world = await World.create({
      device, maxBodies: 4, maxParticles: probe + 1, dt: 1 / 60, iterations: 1, gravity: [0, 0, 0],
      particleCcd: scope, particleContactDistance: pad, dispatch: { directPrimal: scope === true },
    });
    try {
      const velocities = new Float32Array(points.length);
      velocities[3 * probe] = 18;
      const set = world.addParticles({ positions: points, velocities, masses: [...Array(probe).fill(0), 1], radius: 0.1 })!;
      world.setSelfCollision(set, true);
      // Read before submitting the impact, then let it land afterwards. The
      // extra CCD words must describe the same step as the regular counters.
      const before = world.solver.readCounters();
      world.step();
      assert.equal((await before).particleCcdCapped, 0);
      const base = world.solver.particleBase;
      const contacts = await world.solver.readContactList();
      const hits = contacts.map(c => {
        assert.equal(c.a, base + probe);
        return c.b - base;
      }).sort((a, b) => a - b);
      // Slot 11 touches already. With the D2-5 pad slot 10 is also outside the cap,
      // making room for the third tied partner. Slot 12 is moving apart.
      assert.deepEqual(hits, pad ? [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] : [2, 3, 5, 6, 7, 8, 9, 10, 11]);
      // Resetting the demo can release the World while this copy is mapping.
      const pending = world.solver.readCounters();
      world.destroy();
      const counters = await pending;
      assert.equal(counters.particleCcdCapped, pad ? 3 : 4);
      assert.equal(counters.particleCcdReachCapped, 0);
      assert.equal(counters.overflow, 0);
    } finally {
      world.destroy();
    }
  }
});
