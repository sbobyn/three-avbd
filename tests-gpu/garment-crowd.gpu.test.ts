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
//
// Read every step since 2026-12-04 (it read every 5 frames; scripts/crowd-start.ts, docs/FINDINGS.md):
// read every step, the figures were built in mid-stride with arms and legs through their garments
// (2.42 cm past resting contact, 4 centres inside a proxy before the first step), which the samples
// missed. The crowds now start standing (START, examples/cape-crowd-scene.ts), and the test poses the
// figures every step (frame(s / 120), update(1 / 120): the page on a 120 Hz display). As built, no
// free particle is past resting contact (the overlap within the 1 cm contact margin). Strain is
// bounded apart in the first second (the start into stride) and after it, each at its measured value
// plus about 10%: capes 2.44% and skirts 1.81% in the first second (bounds 2.7% and 2.0%), capes
// 2.25% and skirts 2.33% after (bounds 2.5% and 2.6%); the other bounds as above, at every step (the
// deepest 0.5 mm past resting contact, none inside). The test takes about 3 s.

import assert from 'node:assert/strict';
import { buildGarmentCrowd, worldOptions } from '../examples/garment-crowd-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';
import { check, pinLocals, type Worst, worstStart } from './garment-crowd-check.ts';

gpuTest('garment crowd: 16 figures built standing clear of their garments, then walking for 2 s read every step, hold their strain, pins on the skin, particles out of the proxies', async (device) => {
  const count = 16;
  const world = await World.create({ device, ...worldOptions(count) });
  try {
    const crowd = buildGarmentCrowd(world, count);
    assert.equal(crowd.counts.skirts, 4);
    assert.equal(world.solver.bendingCode, true);
    const pins = pinLocals(crowd);
    const built = worstStart();
    check(crowd, null, built);
    // The first second (stepping into stride) and after it, read every step
    const worst = { first: worstStart(), after: worstStart() };
    for (let s = 1; s <= 240; s++) {
      crowd.frame(s / 120);
      world.update(1 / 120);
      await world.read();
      check(crowd, pins, s <= 120 ? worst.first : worst.after);
    }
    assert.equal(world.error, null);
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    const c = crowd.counts;
    const line = (w: Worst) => `strain capes ${(100 * w.capeStrain).toFixed(2)}%, skirts ${(100 * w.skirtStrain).toFixed(2)}%; pins ${w.pin.toExponential(2)} m off the skin; ` +
      `deepest past resting contact ${(100 * w.depth).toFixed(2)} cm (skirts ${(100 * w.skirtDepth).toFixed(2)} cm), centres inside ${w.inside}; lowest ${w.lowest.toFixed(3)} m`;
    console.log(`garment crowd ${count} walking, 2 s read every step (${c.capes} capes, ${c.skirts} skirts; ${c.particles} particles, ${c.edges} edges, ${c.hinges} bending elements, ${c.bodies} bodies): ` +
      `as built: deepest past resting contact ${(100 * built.depth).toFixed(2)} cm, centres inside ${built.inside}; first second: ${line(worst.first)}; after: ${line(worst.after)}; overflow ${overflowSteps}/${heldSteps}`);
    assert.ok(built.depth <= 0 && built.inside === 0, `as built, ${built.depth} m past resting contact (${built.inside} inside)`);
    for (const [name, w, bounds] of [['first second', worst.first, [0.027, 0.020]], ['after', worst.after, [0.025, 0.026]]] as const) {
      assert.equal(w.bad, 0, `${name}: non-finite state`);
      assert.ok(w.capeStrain <= bounds[0], `${name}: cape strain ${w.capeStrain}`);
      assert.ok(w.skirtStrain <= bounds[1], `${name}: skirt strain ${w.skirtStrain}`);
      assert.ok(w.pin <= 1e-6, `${name}: pins ${w.pin} m off the skin`);
      assert.equal(w.inside, 0, `${name}: particle centres inside a proxy`);
      assert.ok(w.depth < 0.005, `${name}: deepest past resting contact ${w.depth} m`);
      assert.ok(w.lowest > -0.02, `${name}: a particle ${w.lowest} m into the ground`);
    }
    assert.equal(overflowSteps, 0, 'contact overflow');
    assert.equal(heldSteps, 0, 'held steps');
  } finally {
    world.destroy();
  }
});
