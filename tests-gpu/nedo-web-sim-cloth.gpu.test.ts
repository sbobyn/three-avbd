// NeDO-Web-Sim's 10K hanging cloth (examples/nedo-web-sim-cloth-scene.ts, STE-3774) through the World, headless on
// Dawn: the scene the page and scripts/nedo-web-sim-cloth.ts build, at their 300 Hz and 5 iterations, 2 s, read every
// 5 steps, both contact arms. M4 Max only. Their code is not run: nothing here compares with their results.
//
// Bounds, stated 2026-12-08 after one reading of scripts/nedo-web-sim-cloth.ts at these settings (both arms: finite,
// pinned corners 0 m off, largest edge strain ever 4.39 ('off') and 4.37 ('on'): the edges at the two pinned corners
// carry the cloth's 2.8 N at 19.4 N/m; mean edge strain at 2 s 1.5% and 1.7%; lowest particle surface 11.0 and 8.2 mm
// into the plane; edges piercing triangles at 2 s 103 ('off') and 0 ('on'); no held step or overflow). A missed bound
// is recorded here with its date, never moved.
//   1. Finite at every read; the pinned corners within 1e-6 m of where they were pinned at every read.
//   2. The cloth holds together: mean edge strain at 2 s under 5%; largest edge strain ever under 6 (the corners'
//      edges; see above: their material is that soft, and the residual is in docs/FINDINGS.md).
//   3. The plane holds it: the lowest particle surface never more than 20 mm into it.
//   4. With self-collision ('on'), at most 20 edges pierce the cloth's triangles at 2 s. Without it ('off') the count is
//      recorded, not bounded: nothing keeps the cloth from passing through itself.
//   5. No held step, no contact overflow.

import assert from 'node:assert/strict';
import { type Arm, ARMS, buildCloth, clothState, SECONDS, worldOptions } from '../examples/nedo-web-sim-cloth-scene.ts';
import { countCrossings } from '../examples/nedo-twist-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

for (const arm of ['off', 'on'] as Arm[]) {
  gpuTest(`NeDO-Web-Sim 10K cloth (self-contact ${arm}): hangs from its pins, holds together and lands on the plane at their 300 Hz and 5 iterations`, async (device) => {
    const world = await World.create({ device, ...worldOptions() });
    try {
      const { cloth } = buildCloth(world, arm);
      const radius = ARMS[arm].thickness;
      let finite = true, pinDrift = 0, maxStrain = 0, low = Infinity;
      const steps = Math.round(SECONDS / world.dt);
      for (let step = 5; step <= steps; step += 5) {
        for (let k = 0; k < 5; k++) world.step();
        await world.read();
        const s = clothState(cloth, radius);
        finite &&= s.finite; pinDrift = Math.max(pinDrift, s.pinDrift); maxStrain = Math.max(maxStrain, s.maxStrain); low = Math.min(low, s.low);
      }
      const end = clothState(cloth, radius);
      const crossings = countCrossings(cloth.set.positions, cloth.topology.edges, cloth.topology.triangles);
      const counters = await world.solver.readCounters();
      const storage = await world.readContactStorage();
      if (world.error) throw world.error;
      console.log(`nedo-web-sim cloth ${arm}: pins ${pinDrift.toExponential(2)} m, largest strain ${maxStrain.toFixed(3)}, mean at 2 s ${end.meanStrain.toFixed(4)}, lowest ${(1e3 * low).toFixed(2)} mm, crossings at 2 s ${crossings}, held ${storage.heldSteps}`);
      assert.ok(finite, 'finite');
      assert.ok(pinDrift <= 1e-6, `pins ${pinDrift}`);
      assert.ok(end.meanStrain < 0.05, `mean strain ${end.meanStrain}`);
      assert.ok(maxStrain < 6, `largest strain ${maxStrain}`);
      assert.ok(low >= -0.02, `lowest ${low}`);
      if (arm === 'on') assert.ok(crossings <= 20, `crossings ${crossings}`);
      assert.equal(storage.heldSteps, 0);
      assert.equal(counters.overflow, 0);
    } finally {
      world.destroy();
    }
  });
}
