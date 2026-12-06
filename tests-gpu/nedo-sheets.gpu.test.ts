// Five sheets on a spinning sphere (examples/nedo-sheets-scene.ts; a scene after NeDO's example,
// https://github.com/zhojyu/nedo) through the public World API, headless on Dawn (STE-3691). The page itself has not
// been seen in a browser; this runs the same World setup (worldOptions, buildNedoSheets, turnSpheres) and nothing it
// draws. M4 Max only.
//
// Bounds, stated and committed 2026-12-06 before this test or scripts/nedo-sheets.ts first ran (r is the particle
// radius, R the sphere's; one sphere, the page's start; the whole timeline, 6 s; read every 0.1 s). A missed bound
// is recorded here with its date, never moved.
//   1. Nothing non-finite at any read.
//   2. No particle centre inside the sphere or under the ground at any read; and from 1 s on (after the landing) none
//      nearer the sphere's surface or the ground than r/2 (so no particle sunk more than half its radius).
//   3. Layer order at 6 s (layerOrder: a vertex above the layer below it, where the vertical line through it crosses
//      that layer once): at least half of the vertices measured, and at least 95% of those in order.
//   4. The turn at 4 s, the end of the sphere's full turn (TurnTracker, the patch of each sheet on the sphere's cap):
//      the lowest sheet at least π rad, the top sheet at least 1 rad.
//   5. No two particles that no element joins closer than r over the reads from 5 to 6 s (closestPair).
//   6. The last step overflows no contact storage.
// Recorded, not bounded: steps held while storage grew, the turns at 6 s, the closest pair over the whole run.
//
// First run (2026-12-06, after scripts/nedo-sheets.ts' sweep chose the soft cloth, 300 Hz and 12 iterations; the
// bounds above unchanged): all six held. Nearest the sphere 8.4 mm ever and 8.7 mm from 1 s, nearest the ground 1.7 mm
// ever and 8.5 mm from 1 s (r/2 is 5.5 mm); 5,884 of 5,923 measured vertices in order (10,404 vertices); turns at 4 s
// 221, 198, 185, 174, 166° lowest first; closest pair 20.8 mm from 5 s (11.7 mm ever); 0 steps held, no overflow.

import assert from 'node:assert/strict';
import { closestPair } from '../examples/cloth-pile-scene.ts';
import { buildNedoSheets, depths, DURATION, layerOrder, SPHERE, START, TIMELINE, TurnTracker, turnSpheres, worldOptions } from '../examples/nedo-sheets-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('NeDO sheets: five sheets land on the sphere, stay in order, and are dragged round by its turn', async (device) => {
  const world = await World.create({ device, ...worldOptions(START) });
  try {
    const scene = buildNedoSheets(world, START);
    const r = scene.radius;
    const layers = scene.sheets[0];
    const trackers = layers.map((cloth) => new TurnTracker(cloth, scene.centres[0]));
    const perRead = Math.round(0.1 / world.dt);
    const reads = Math.round(DURATION / 0.1);
    let finite = true, sphereEver = -Infinity, groundEver = -Infinity, sphereLate = -Infinity, groundLate = -Infinity;
    let closestLate = Infinity, closestEver = Infinity;
    let turnsAtSpinEnd: number[] = [];
    for (let read = 1; read <= reads; read++) {
      for (let k = 0; k < perRead; k++) {
        turnSpheres(scene, world.stepCount * world.dt + world.dt);
        world.step();
      }
      await world.read();
      const t = read * 0.1;
      const d = depths(scene, 0);
      finite &&= d.finite;
      sphereEver = Math.max(sphereEver, d.sphere);
      groundEver = Math.max(groundEver, d.ground);
      if (t >= 1 - 1e-9) {
        sphereLate = Math.max(sphereLate, d.sphere);
        groundLate = Math.max(groundLate, d.ground);
      }
      const c = closestPair(layers, 2 * r, r).min;
      closestEver = Math.min(closestEver, c);
      if (t >= 5 - 1e-9) closestLate = Math.min(closestLate, c);
      for (const tracker of trackers) tracker.update();
      if (read === Math.round((TIMELINE.settle + TIMELINE.spin) / 0.1)) turnsAtSpinEnd = trackers.map((x) => x.angle);
    }
    const counters = await world.solver.readCounters();
    const held = (await world.readContactStorage()).heldSteps;
    if (world.error) throw world.error;
    const order = layerOrder(scene, 0);
    const deg = (a: number) => ((a * 180) / Math.PI).toFixed(0);
    console.log(`NeDO sheets, 1 sphere, dt 1/${Math.round(1 / world.dt)}, ${world.iterations} iterations, r ${(1e3 * r).toFixed(1)} mm: `
      + `nearest the sphere's surface ${(-1e3 * sphereEver).toFixed(1)} mm ever, ${(-1e3 * sphereLate).toFixed(1)} mm from 1 s; nearest the ground ${(-1e3 * groundEver).toFixed(1)} mm ever, ${(-1e3 * groundLate).toFixed(1)} mm from 1 s; `
      + `order ${order.ordered} of ${order.measured} measured (${order.vertices} vertices); turn at 4 s ${turnsAtSpinEnd.map(deg).join(', ')}°, at 6 s ${trackers.map((x) => deg(x.angle)).join(', ')}° (lowest first); `
      + `closest pair ${(1e3 * closestLate).toFixed(1)} mm from 5 s, ${(1e3 * closestEver).toFixed(1)} mm ever; steps held ${held}; overflow bits ${counters.overflow}`);
    assert.ok(finite, '1: every particle finite');
    assert.ok(sphereEver <= 0, `2: a particle centre ${sphereEver} m inside the sphere (R ${SPHERE.radius})`);
    assert.ok(groundEver <= 0, `2: a particle centre ${groundEver} m under the ground`);
    assert.ok(sphereLate <= -r / 2, `2: from 1 s, a centre ${-sphereLate} m from the sphere's surface, under r/2`);
    assert.ok(groundLate <= -r / 2, `2: from 1 s, a centre ${-groundLate} m over the ground, under r/2`);
    assert.ok(order.measured >= order.vertices / 2, `3: ${order.measured} of ${order.vertices} vertices measured`);
    assert.ok(order.ordered >= 0.95 * order.measured, `3: ${order.ordered} of ${order.measured} in order`);
    assert.ok(turnsAtSpinEnd[0] >= Math.PI, `4: the lowest sheet turned ${turnsAtSpinEnd[0]} rad by 4 s`);
    assert.ok(turnsAtSpinEnd[layers.length - 1] >= 1, `4: the top sheet turned ${turnsAtSpinEnd[layers.length - 1]} rad by 4 s`);
    assert.ok(closestLate >= r, `5: closest pair ${closestLate} m from 5 s, under r ${r}`);
    assert.equal(counters.overflow, 0, '6: no contact overflow');
  } finally {
    world.destroy();
  }
});
