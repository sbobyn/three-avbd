// The fashion runway's scene (examples/fashion-runway-scene.ts; STE-3785) through the public World API,
// headless on Dawn: every outfit at the page's defaults (silk, cloth contact off, purse, necklace and
// earrings, walking pace, no wind) for 3 s, read every 4 steps; and the two cloth-contact methods
// (vertex spheres, triangles) with 6 m/s of wind on the dress for 2 s.
//
// Bounds are sanity bounds, set after the first measurement (scripts/fashion-runway.ts, 10 s, M4 Max:
// largest edge stretch 1.040 to 1.068 for six outfits and 1.145 for the trousers; free particles inside a
// proxy at most 10 at once, deepest 0.59 cm; farthest from the hips 1.41 m, the cape): nothing non-finite,
// no contact overflow, every outfit still on the body (no cloth particle 1.6 m or more from the hips bone),
// stretch under 1.10 (trousers 1.20), no particle more than 1 cm inside a proxy, chains under 1.10, the
// purse within 0.85 m of its strap's pin. They catch a scene that breaks, not a regression of a few percent.

import assert from 'node:assert/strict';
import { buildRunway, DEFAULTS, OUTFITS, type OutfitName, type RunwayOptions, WORLD, worldOptions } from '../examples/fashion-runway-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';
import { check, worstStart } from './fashion-runway-check.ts';

async function walk(device: GPUDevice, options: RunwayOptions, seconds: number, wind = 0) {
  const world = await World.create({ device, ...worldOptions(options) });
  try {
    const run = buildRunway(world, options);
    if (wind > 0) world.wind = { velocity: [wind, 0, 0], gust: 0.3 };
    const worst = worstStart();
    const steps = Math.round(seconds / WORLD.dt);
    for (let s = 1; s <= steps; s++) {
      run.frame(WORLD.dt);
      world.update(WORLD.dt);
      if (s % 4 === 0) {
        await world.read();
        check(run, worst);
      }
    }
    assert.equal(world.error, null);
    const { overflowSteps } = await world.readContactStorage();
    return { worst, overflowSteps, particles: run.counts.clothParticles };
  } finally {
    world.destroy();
  }
}

function bounded(label: string, outfit: OutfitName, r: Awaited<ReturnType<typeof walk>>) {
  const w = r.worst;
  console.log(`fashion runway ${label}: ${r.particles} cloth particles; stretch ${w.stretch.toFixed(4)}, inside ${w.inside} (deepest ${(100 * w.deepest).toFixed(2)} cm), farthest ${w.farthest.toFixed(2)} m, ` +
    `chains ${Object.entries(w.chain).map(([k, x]) => `${k} ${x.toFixed(3)}`).join(', ')}, purse ${w.purse.toFixed(3)} m, overflow ${r.overflowSteps}`);
  assert.equal(w.bad, 0, `${label}: non-finite state`);
  assert.equal(r.overflowSteps, 0, `${label}: contact overflow`);
  assert.ok(w.farthest < 1.6, `${label}: a particle ${w.farthest} m from the hips (fell off)`);
  assert.ok(w.stretch < (outfit === 'trousers' ? 1.2 : 1.1), `${label}: stretch ${w.stretch}`);
  assert.ok(w.deepest < 0.01, `${label}: ${w.deepest} m inside a proxy`);
  for (const [name, x] of Object.entries(w.chain)) assert.ok(x < 1.1, `${label}: ${name} chain stretch ${x}`);
  assert.ok(w.purse < 0.85, `${label}: purse ${w.purse} m from its strap's pin`);
}

gpuTest('fashion runway: every outfit walks 3 s at the page defaults, finite, on the body, within its sanity bounds', async (device) => {
  for (const outfit of Object.keys(OUTFITS) as OutfitName[]) bounded(outfit, outfit, await walk(device, { ...DEFAULTS, outfit }, 3));
});

gpuTest('fashion runway: the dress with vertex-sphere and triangle cloth contact in 6 m/s of wind stays within the same bounds', async (device) => {
  for (const method of ['vertex', 'triangles'] as const) bounded(`dress, ${method}, wind`, 'dress', await walk(device, { ...DEFAULTS, method }, 2, 6));
});
