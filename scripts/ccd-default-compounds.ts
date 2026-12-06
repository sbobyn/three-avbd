// STE-3760, the lead's ruling of 2026-12-06, trace (d): tests-gpu/compounds.gpu.test.ts:226. A pile of 1,000 compounds
// (L-blocks and dumbbells) in a bin, three runs; the test starts geometry staging at 4 manifolds a body slot
// (storage.perBody.staged, 4,400 for its 1,100 slots) "past the pile's demand, so no step overflows and none is held".
// Under the new default one step overflowed in run 2 (overflowSteps 1). The question: capacity, or something else.
// Measurement only: no solver change, no edit to the test. Headless Dawn on the M4 Max only; counts, no timings. No
// M1 or GTX 1080 figures.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-compounds.ts
//
// The pile is copied from the test as it is at this commit (pileRun, its lines 178-209), taking World options.
// (1) As the test runs it (read every 10 steps), `ccd: false` and the default, k = 0..4: overflowSteps, heldSteps, and
//     at each read the overflow bits (1 pairs, 2 contacts, 4 manifolds, 8 geometry staging), the staged manifolds
//     wanted and the staging capacity; the first read that shows an overflow.
// (2) The staged demand itself: the same runs with staging started at 16 a slot (nothing can overflow, so nothing is
//     held and no growth matters) and the counters read after every step: the peak staged manifolds and its step.
// (3) The default with staging started at 6 a slot, read every 10 steps as the test: overflowSteps.
// Predictions (stated before the first run, 2026-12-06):
//   E1 the default overflows in at least one of the 5 runs and `ccd: false` in none; every overflow read shows bit 8
//      (geometry staging) and no other bit.
//   E2 it is capacity: in (2) the default's peak staged demand is above 4,400 in each run that overflowed in (1) (or
//      within one 10-step read of growing past it: above 0.8 × 4,400 = 3,520 at a read and above 4,400 before the
//      next), and `ccd: false`'s peak is lower than the default's in at least 4 of the 5 pairs. The reason would be
//      CCD's pads: a padded compound part stages manifolds for pairs it has not reached yet.
//   E3 the peak comes while the pile falls and lands (before step 300), not at rest.
//   E4 with 6 a slot the default overflows in none of the 5 runs.
// If E2 misses (peak under 4,400 in a run that overflowed), it is not capacity, and that is the finding.

import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { axisAngle, DUMBBELL_PARTS, L_PARTS } from '../tests/helpers/compounds.ts';
import { perturbedGravity } from '../tests-gpu/chaotic-counts.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);

/** The test's pile (copied), with World options, staging a slot, and how often it is read. */
async function pileRun(k: number, extra: Partial<WorldOptions>, staged: number, every: number) {
  const storage = { growth: 'adaptive' as const, perBody: { staged } };
  const world = await World.create({ device: gpu, maxBodies: 1100, storage, ...(k ? { gravity: perturbedGravity(k) } : {}), ...extra });
  try {
    world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
    for (const [x, z, sx, sz] of [[6.5, 0, 1, 12], [-6.5, 0, 1, 12], [0, 6.5, 12, 1], [0, -6.5, 12, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
    let seed = 29;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const bodies: Body[] = [];
    for (let i = 0; i < 1000; i++) {
      const position: Vec3 = [(i % 10) - 4.5 + (rand() - 0.5) * 0.1, 1 + Math.floor(i / 100) * 1.1, (Math.floor(i / 10) % 10) - 4.5 + (rand() - 0.5) * 0.1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as Quat;
      bodies.push(world.addCompound({ parts: i % 2 ? DUMBBELL_PARTS : L_PARTS, position, rotation, density: 500 })!);
    }
    const stagingCapacity = () => (world.solver as unknown as { storage: { stagingCapacity: number } }).storage.stagingCapacity;
    const capacity0 = stagingCapacity();
    let peak = 0, peakStep = 0, firstOverflow = '', bits = 0, lastOverflowSteps = 0;
    for (let s = 1; s <= 1200; s++) {
      world.step();
      if (s % every) continue;
      // The test reads the bodies every 10 steps; the counters ride on the World's own readback
      if (s % 10 === 0) await world.read();
      const c = await world.solver.readCounters();
      const staged = c.staged ?? 0;
      if (staged > peak) { peak = staged; peakStep = s; }
      bits |= c.overflow;
      if ((c.overflowSteps ?? 0) > lastOverflowSteps && !firstOverflow) firstOverflow = `step ${s}: bits ${c.overflow}, staged ${staged} of ${stagingCapacity()}, overflowSteps ${c.overflowSteps}`;
      lastOverflowSteps = c.overflowSteps ?? 0;
    }
    const stats = await world.readContactStorage();
    const moving = bodies.filter((b) => norm(b.velocity) > 0.02).length;
    return { capacity0, capacity: stagingCapacity(), peak, peakStep, firstOverflow, bits, overflowSteps: stats.overflowSteps, heldSteps: stats.heldSteps, moving };
  } finally {
    world.destroy();
  }
}

const ARMS: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}]];
console.log('(1) as the test runs it: staging from 4 a slot, read every 10 steps');
for (const [name, extra] of ARMS) for (let k = 0; k <= 4; k++) {
  const r = await pileRun(k, extra, 4, 10);
  console.log(`  ${name}, k = ${k}: overflowSteps ${r.overflowSteps}, heldSteps ${r.heldSteps}, bits seen at reads ${r.bits}; staging ${r.capacity0} to ${r.capacity}; largest staged at a read ${r.peak} (step ${r.peakStep}); ${r.firstOverflow || 'no overflow'}; ${r.moving} above 2 cm/s at 20 s`);
}
console.log('(2) the staged demand: staging from 16 a slot, counters read after every step');
for (const [name, extra] of ARMS) for (let k = 0; k <= 4; k++) {
  const r = await pileRun(k, extra, 16, 1);
  console.log(`  ${name}, k = ${k}: peak staged ${r.peak} at step ${r.peakStep}; overflowSteps ${r.overflowSteps}; staging ${r.capacity0} to ${r.capacity}; ${r.moving} above 2 cm/s at 20 s`);
}
console.log('(3) the default, staging from 6 a slot, read every 10 steps');
for (let k = 0; k <= 4; k++) {
  const r = await pileRun(k, {}, 6, 10);
  console.log(`  k = ${k}: overflowSteps ${r.overflowSteps}, heldSteps ${r.heldSteps}; staging ${r.capacity0} to ${r.capacity}; largest staged at a read ${r.peak} (step ${r.peakStep}); ${r.firstOverflow || 'no overflow'}`);
}
process.exit(0);
