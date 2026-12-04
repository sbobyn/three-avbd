// The particle contact margin on the GPU (STE-3723, WorldOptions.particleMarginFraction; the variant's text is
// checked in tests/particle-margin-variant.test.ts). Bounds were stated before measuring (scripts/particle-margin.ts
// and scripts/one-prop.ts, docs/FINDINGS.md "A particle contact margin"); measured on the M4 Max only.
//   - a sheet of 1 cm particles at rest on a fixed box rests the World's margin (1 cm) past touching by default and
//     about a tenth of the radius with the fraction 0.1 (1 mm; bound 0.5 to 2 mm), none through the box, and moves
//     no faster than without;
//   - a rigid box on such a sheet sinks into the particles by under 2 mm with the option and over 3 mm without;
//   - speculative particle contacts still stop a box swept through a hanging sheet at 12 m/s (dt 1/60, s = v·dt).

import assert from 'node:assert/strict';
import { type Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const R = 0.01;
const SPACING = 0.02;

/** An N × N sheet of R-radius particles laid at height y, stretch 2e4 N/m along edges and diagonals. */
function sheet(world: World, n: number, y: number) {
  const positions: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) positions.push((i - (n - 1) / 2) * SPACING, y, (j - (n - 1) / 2) * SPACING);
  const set = world.addParticles({ positions, mass: SPACING * SPACING * 0.2, radius: R, friction: 0.4 })!;
  const pairs: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1]]) {
    const [k, l] = [i + di, j + dj];
    if (k >= 0 && k < n && l < n) pairs.push(j * n + i, l * n + k);
  }
  world.addDistanceConstraints(set, pairs, { stiffness: 2e4 });
  return set;
}

/** 2 s on a fixed box's top at y 0, a rigid 10 cm box (300 kg/m³) laid on the sheet's middle; the last 0.5 s read. */
async function resting(device: GPUDevice, fraction: number | undefined) {
  const n = 24;
  const dt = 1 / 120;
  const world = await World.create({ device, maxBodies: 4, maxParticles: n * n, dt, ...(fraction !== undefined ? { particleMarginFraction: fraction } : {}) });
  try {
    world.addBox({ size: [2, 0.2, 2], position: [0, -0.1, 0], fixed: true, friction: 0.4 });
    const set = sheet(world, n, R + 0.005);
    const box: Body = world.addBox({ size: [0.1, 0.1, 0.1], position: [0.12, 2 * R + 0.06, 0.12], density: 300, friction: 0.4 })!;
    let overlap = 0;
    let samples = 0;
    let fastest = 0;
    let through = 0;
    let sink = 0;
    for (let k = 1; k <= 240; k++) {
      world.step();
      if (k <= 180) continue;
      await world.read();
      const p = set.positions;
      const v = set.velocities;
      let under = 0;
      let nu = 0;
      for (let i = 0; i < n * n; i++) {
        const [x, y, z] = [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
        if (y < 0) through++;
        fastest = Math.max(fastest, Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]));
        if (Math.abs(x - box.position[0]) < 0.04 && Math.abs(z - box.position[2]) < 0.04) [under, nu] = [under + y, nu + 1];
        else if (Math.abs(x) < 0.08 && Math.abs(z) < 0.08) [overlap, samples] = [overlap + R - y, samples + 1];
      }
      // The box's base against the tops of the particles under it
      sink = under / nu + R - (box.position[1] - 0.05);
    }
    assert.equal(world.error, null);
    return { overlap: overlap / samples, fastest, through, sink };
  } finally {
    world.destroy();
  }
}

gpuTest('particle margin: a sheet rests a tenth of its radius deep with fraction 0.1 (the World margin without), and a box on it sinks under 2 mm', async (device) => {
  const off = await resting(device, undefined);
  const on = await resting(device, 0.1);
  console.log(`particle margin, sheet on a box, last 0.5 s: off ${(1000 * off.overlap).toFixed(2)} mm past touching, fastest ${(1000 * off.fastest).toFixed(2)} mm/s, box ${(1000 * off.sink).toFixed(2)} mm into the particles; fraction 0.1 ${(1000 * on.overlap).toFixed(2)} mm, ${(1000 * on.fastest).toFixed(2)} mm/s, box ${(1000 * on.sink).toFixed(2)} mm`);
  assert.ok(off.overlap > 0.005, `off: ${off.overlap} m past touching`);
  assert.ok(on.overlap > 0.0005 && on.overlap < 0.002, `fraction 0.1: ${on.overlap} m past touching`);
  assert.equal(off.through + on.through, 0, 'particle centres through the box');
  assert.ok(on.fastest <= Math.max(1.1 * off.fastest, off.fastest + 0.001), `fraction 0.1 fastest ${on.fastest} m/s, off ${off.fastest}`);
  assert.ok(off.sink > 0.003, `off: the box ${off.sink} m into the particles`);
  assert.ok(on.sink < 0.002, `fraction 0.1: the box ${on.sink} m into the particles`);
});

gpuTest('particle margin: speculative contacts with fraction 0.1 still stop a box swept through a hanging sheet at 12 m/s', async (device) => {
  const n = 21;
  const dt = 1 / 60;
  const v = 12;
  const world = await World.create({ device, maxBodies: 8, maxParticles: n * n, maxTargets: 2, dt, particleContactDistance: v * dt, particleMarginFraction: 0.1 });
  try {
    const positions: number[] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) positions.push(-0.2 + i * SPACING, 1.2 - j * SPACING, 0);
    const set = world.addParticles({ positions, mass: SPACING * SPACING, radius: R, friction: 0.4 })!;
    const pairs: number[] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1]]) {
      const [k, l] = [i + di, j + dj];
      if (k >= 0 && k < n && l < n) pairs.push(j * n + i, l * n + k);
    }
    world.addDistanceConstraints(set, pairs, { stiffness: 2e4 });
    const hook = world.addTarget({ position: [0, 0, 0] })!;
    world.attach(set, Array.from({ length: n }, (_, i) => i), hook, { stiffness: 'pin' });
    const z0 = -0.25;
    const proxy = world.addBox({ size: [0.7, 0.08, 0.08], position: [0, 1, z0], fixed: true })!;
    for (let k = 0; k < 30; k++) world.update(dt);
    const steps = Math.ceil((0.1 - z0) / (v * dt));
    let crossed = 0;
    for (let k = 1; k <= steps; k++) {
      const z = z0 + v * dt * k;
      proxy.moveTo([0, 1, z]);
      world.update(dt);
      await world.read();
      const p = set.positions;
      // Behind the box's front face within its middle band: through it
      for (let i = n; i < n * n; i++) if (Math.abs(p[3 * i]) < 0.35 && Math.abs(p[3 * i + 1] - 1) < 0.02 && p[3 * i + 2] < z) crossed++;
    }
    assert.equal(world.error, null);
    console.log(`particle margin, fraction 0.1, box swept at ${v} m/s with s ${(v * dt).toFixed(2)} m: ${crossed} particle samples behind its front face`);
    assert.equal(crossed, 0);
  } finally {
    world.destroy();
  }
});
