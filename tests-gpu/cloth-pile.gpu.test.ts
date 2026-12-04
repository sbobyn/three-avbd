// The cloth pile's scene (examples/cloth-pile-scene.ts) through the public World API, headless on Dawn (STE-3653
// D3-11, docs/CLOTH_DESIGN.md §7 row 4). The page itself has not been seen in a browser; this runs the same World
// setup (worldOptions, buildClothPile) and nothing it draws.
//
// Bounds, from §7 row 4, stated before scripts/cloth-pile.ts first ran (it measures 4 to 64 sheets;
// docs/measurements/cloth-pile-2026-12-04.json): the page's start (8 sheets) at the page's settings (dt 1/120, 10
// iterations), 10 s: no two particles that selfCollision does not exclude closer than a particle radius over the
// reads from 8 to 10 s; every particle finite at every read; no contact overflow; over the box's top, the median
// column's top layer within 0.8 to 1.2 of its stacked height (pileOverBox). The script read 22.1 mm (r 16.1 mm) and
// 0.93 at 8 sheets.

import assert from 'node:assert/strict';
import { buildClothPile, closestPair, pileOverBox, START, worldOptions } from '../examples/cloth-pile-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('cloth pile: the page\'s 8 sheets settle on the sphere and box with no pair closer than a radius, stacked to height', async (device) => {
  const world = await World.create({ device, ...worldOptions(START) });
  try {
    const pile = buildClothPile(world, START);
    const r = pile.radius;
    let settled = Infinity;
    let finite = true;
    for (let s = 1; s <= 10; s++) {
      for (let k = Math.round(1 / world.dt); k > 0; k--) world.step();
      await world.read();
      const c = closestPair(pile.sheets, 2 * r, r);
      finite &&= c.finite;
      if (s >= 8) settled = Math.min(settled, c.min);
    }
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    const ratios = pileOverBox(pile).ratios.sort((a, b) => a - b);
    const median = ratios[ratios.length >> 1];
    console.log(`cloth pile ${START} sheets: closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}), ${ratios.length} columns, height median ${median.toFixed(2)}, ${counters.contacts} contacts`);
    assert.ok(finite, 'every particle finite');
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.ok(settled >= r, `closest pair ${settled} ≥ r ${r}`);
    assert.ok(ratios.length > 0 && median >= 0.8 && median <= 1.2, `height median ${median}`);
  } finally {
    world.destroy();
  }
});
