// particleGuess (2026-12-11, STE-3657; src/avbd3d/gpu/wgsl-particle-guess.ts, World `particleGuess`, docs/API.md
// "Particle initial guess"): where a step's solve starts a particle. Headless Dawn, M4 Max only. What the option does to
// hair is scripts/strand-eval.ts (docs/RODS_DESIGN.md §8.13); module text and what a World compiles are
// tests/particle-guess-variant.test.ts.
//
// Probe (as tests-gpu/moving-support.gpu.test.ts reads a first guess): 0 iterations, so a step is its first guess, and
// the velocity after it, (x − x−)/dt, says which guess was taken. A particle and a box at rest, startAtRest off, three
// steps at dt 1/60. Bounds, stated before the first run: 'inertial' gives the particle v_y = −k·g·dt after step k
// (within 1e-4 m/s: f32 positions near y = 2 have an ulp of 2.4e-7 m, 1.4e-5 m/s over dt), the box 0 exactly; 'adaptive'
// and the option's absence give both 0 exactly (w = 0 from rest, and stays 0 when nothing moves).

import assert from 'node:assert/strict';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const DT = 1 / 60, G = 9.81;

gpuTest("particleGuess: at 0 iterations a resting particle takes the full prediction with 'inertial', none with 'adaptive'; a box keeps the adaptive guess", async (device) => {
  const probe = async (extra: Partial<WorldOptions>) => {
    const world = await World.create({ device, maxBodies: 4, maxParticles: 4, dt: DT, startAtRest: false, ...extra });
    try {
      const set = world.addParticles({ positions: [0, 2, 0], masses: [0.1], radius: 0.02 })!;
      const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [3, 2, 0] })!;
      world.solver.params.iterations = 0;
      const reads: { particle: number; box: number }[] = [];
      for (let k = 1; k <= 3; k++) {
        world.step();
        await world.read();
        reads.push({ particle: set.velocities[1], box: box.velocity[1] });
      }
      return reads;
    } finally {
      world.destroy();
    }
  };
  const inertial = await probe({ particleGuess: 'inertial' });
  console.log(`  inertial: particle v_y ${inertial.map((r) => r.particle.toFixed(6)).join(', ')} (expected ${[1, 2, 3].map((k) => (-k * G * DT).toFixed(6)).join(', ')}); box ${inertial.map((r) => r.box).join(', ')}`);
  inertial.forEach((r, i) => {
    assert.ok(Math.abs(r.particle + (i + 1) * G * DT) < 1e-4, `step ${i + 1}: the particle took the full prediction`);
    assert.equal(r.box, 0, `step ${i + 1}: the box kept the adaptive guess`);
  });
  for (const extra of [{ particleGuess: 'adaptive' as const }, {}]) {
    const reads = await probe(extra);
    assert.ok(reads.every((r) => r.particle === 0 && r.box === 0), `${JSON.stringify(extra)}: both start where they were`);
  }
});
