// The garment crowd's scene (examples/garment-crowd-scene.ts; STE-3653 D3-10, docs/CLOTH_DESIGN.md §7
// row 3) through the public World API, headless on Dawn, at the page's settings: 16 walking figures
// (twelve capes, four skirts), dt 1/120, 10 iterations, compensated positions, for 2 s.
// Bounds (§7 row 3, stated in scripts/garment-crowd.ts' header before the first run): the largest
// strain of every garment edge (warp, weft and diagonal) ≤ 3%; pinned collar and waistband particles
// within 1e-6 m of their linear-blend skin; no free particle centre inside a proxy, the deepest within
// 5 mm of resting contact (D2-8's walking bound, tests-gpu/cape-crowd.gpu.test.ts); nothing
// non-finite; no contact overflow. The first measurement (4 s) read 2.42% (capes), 7.98% (skirts) and
// skirt particles 4.2 cm deep (forearms swinging through the skirts' upper rings); the skirt was then
// lowered below the hips proxy and the hands, and every bound held at 4 s (scripts/garment-crowd.ts,
// docs/measurements/garment-crowd-2026-12-04.json, which also has the run gait and step times).

import assert from 'node:assert/strict';
import { buildGarmentCrowd, worldOptions } from '../examples/garment-crowd-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';
import { check, pinLocals, worstStart } from './garment-crowd-check.ts';

gpuTest('garment crowd: 16 walking figures in capes and skirts for 2 s hold a 3% strain, pins on the skin, particles out of the proxies', async (device) => {
  const count = 16;
  const world = await World.create({ device, ...worldOptions(count) });
  try {
    const crowd = buildGarmentCrowd(world, count);
    assert.equal(crowd.counts.skirts, 4);
    assert.equal(world.solver.bendingCode, true);
    const pins = pinLocals(crowd);
    const worst = worstStart();
    for (let frame = 1; frame <= 120; frame++) {
      crowd.frame(frame / 60);
      world.update(1 / 60);
      if (frame % 5) continue;
      await world.read();
      check(crowd, pins, worst);
    }
    assert.equal(world.error, null);
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    const c = crowd.counts;
    console.log(`garment crowd ${count} walking, 2 s (${c.capes} capes, ${c.skirts} skirts; ${c.particles} particles, ${c.edges} edges, ${c.hinges} bending elements, ${c.bodies} bodies): ` +
      `strain capes ${(100 * worst.capeStrain).toFixed(2)}%, skirts ${(100 * worst.skirtStrain).toFixed(2)}%; pins ${worst.pin.toExponential(2)} m off the skin; ` +
      `deepest past resting contact ${(100 * worst.depth).toFixed(2)} cm (skirts ${(100 * worst.skirtDepth).toFixed(2)} cm), centres inside ${worst.inside}; lowest ${worst.lowest.toFixed(3)} m; overflow ${overflowSteps}/${heldSteps}`);
    assert.equal(worst.bad, 0, 'non-finite state');
    assert.ok(worst.capeStrain <= 0.03 && worst.skirtStrain <= 0.03, `strain ${worst.capeStrain}, ${worst.skirtStrain}`);
    assert.ok(worst.pin <= 1e-6, `pins ${worst.pin} m off the skin`);
    assert.equal(worst.inside, 0, 'particle centres inside a proxy');
    assert.ok(worst.depth < 0.005, `deepest past resting contact ${worst.depth} m`);
    assert.ok(worst.lowest > -0.02, `a particle ${worst.lowest} m into the ground`);
    assert.equal(overflowSteps, 0, 'contact overflow');
    assert.equal(heldSteps, 0, 'held steps');
  } finally {
    world.destroy();
  }
});
