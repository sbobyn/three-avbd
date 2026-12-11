// The triangle self-contact page's scene (examples/self-contact-scene.ts) through the public World API, headless on
// Dawn (STE-3288). The page itself has not been seen in a browser; this runs the same World setup (worldOptions,
// buildSelfContact, turnSpheres, world.update(1/60) a frame) and nothing it draws. M4 Max only.
//
// Bounds, stated and committed 2026-12-10 before this test first ran (one stack, each mode, 1 s: 60 frames of 1/60 s,
// the sheets land at about 0.3 s). A missed bound is recorded here with its date, never moved.
//   1. Every mode builds and steps with no World error, every position finite at 1 s.
//   2. The last step overflows no contact storage.
//   3. At 1 s, 'triangles' and 'directional' each leave fewer than half the edges through triangles that 'off' does
//      (the measurements had about 4,600 off against 49 to 214 on at 2 s: docs/FINDINGS.md 2026-12-08 and 2026-12-09).
// Recorded, not bounded: the counts, steps held while storage grew.

import assert from 'node:assert/strict';
import { buildSelfContact, crossings, type Mode, MODES, turnSpheres, worldOptions } from '../examples/self-contact-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('self-contact page: one stack in each mode steps 1 s finite, and self-contact leaves fewer crossings than off', async (device) => {
  const counts = {} as Record<Mode, number>;
  for (const mode of MODES) {
    const world = await World.create({ device, ...worldOptions(1) });
    try {
      const scene = buildSelfContact(world, 1, mode);
      world.maxSubsteps = Math.round(1 / 60 / world.dt);
      for (let frame = 1; frame <= 60; frame++) {
        turnSpheres(scene, frame / 60);
        world.update(1 / 60);
      }
      await world.read();
      const counters = await world.solver.readCounters();
      const held = (await world.readContactStorage()).heldSteps;
      if (world.error) throw world.error;
      counts[mode] = crossings(scene, 0);
      console.log(`self-contact page, 1 stack, '${mode}': ${world.stepCount} steps, ${counts[mode]} edges through triangles at 1 s, steps held ${held}, overflow bits ${counters.overflow}`);
      assert.ok(counts[mode] >= 0, `1: '${mode}': a position is not finite`);
      assert.equal(counters.overflow, 0, `2: '${mode}': the last step overflowed`);
    } finally {
      world.destroy();
    }
  }
  assert.ok(counts.triangles < counts.off / 2, `3: 'triangles' ${counts.triangles} against 'off' ${counts.off}`);
  assert.ok(counts.directional < counts.off / 2, `3: 'directional' ${counts.directional} against 'off' ${counts.off}`);
});
