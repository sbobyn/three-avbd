// The ragdolls-on-cloth scene (examples/ragdoll-cloth-scene.ts) through the public World API, headless on Dawn
// (STE-3653 D3-11, docs/CLOTH_DESIGN.md §7 row 5). The page itself has not been seen in a browser; this runs the same
// World setup (worldOptions, buildRagdollCloth) and nothing it draws.
//
// Bounds, from §7 row 5, stated before scripts/ragdoll-cloth.ts first ran (it measures 10 to 450 ragdolls for 10 s;
// docs/measurements/ragdoll-cloth-2026-12-04.json): the loaded-sheet bench's (every body and particle finite and
// within 50 m of the origin; no contact overflow) and no body through the cloth (throughCloth: a body centre over
// the cloth's plan below its surface less a particle radius) at any read. Here: the page's start (100 ragdolls,
// 1,100 bodies) for 3 s at the page's settings, read every 0.5 s; bodies pass through when they land (the first
// standing runs did so by 1 s), and by 3 s the pile has landed.

import assert from 'node:assert/strict';
import { buildRagdollCloth, START, throughCloth, worldOptions } from '../examples/ragdoll-cloth-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('ragdolls on cloth: the page\'s 100 ragdolls land on the pinned cloth and none passes through it', async (device) => {
  const world = await World.create({ device, ...worldOptions(START) });
  try {
    const scene = buildRagdollCloth(world, START);
    let through = 0;
    let lowest = Infinity;
    let farthest = 0;
    let finite = true;
    for (let read = 1; read <= 6; read++) {
      for (let k = Math.round(0.5 / world.dt); k > 0; k--) world.step();
      await world.read();
      const c = throughCloth(scene);
      through = Math.max(through, c.through);
      lowest = Math.min(lowest, c.lowest);
      farthest = Math.max(farthest, c.farthest);
      finite &&= c.finite;
    }
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    console.log(`ragdolls on cloth ${START}: through ${through}, lowest centre − surface ${(1e3 * lowest).toFixed(1)} mm, farthest ${farthest.toFixed(1)} m, ${counters.contacts} contacts`);
    assert.ok(finite, 'every body and particle finite');
    assert.ok(farthest <= 50, `farthest ${farthest} m`);
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.equal(through, 0, 'no body through the cloth');
  } finally {
    world.destroy();
  }
});
