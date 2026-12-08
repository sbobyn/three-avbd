// NeDO-Web-Sim's squishy ball (examples/nedo-web-sim-ball-scene.ts, STE-3774) through the World, headless on Dawn:
// the scene the page and scripts/nedo-web-sim-ball.ts build, at their 300 Hz and 5 iterations, 2 s, read every
// step. M4 Max only. Their code is not run: nothing here compares with their results.
//
// Bounds, stated 2026-12-08 after one reading of scripts/nedo-web-sim-ball.ts at these settings (finite, no tet
// inverted, centre's fall at 0.15 s 0.962 of damped free fall, touchdown 0.210 s against 0.203 analytic (2.1 steps
// late), lowest vertex surface 11.4 mm under the plane at worst, most squashed 0.729 of its rest height, volume 0.955
// to 1.002, first rebound with the centre at 0.260 m). A missed bound is recorded here with its date, never moved.
//   1. Finite at every read; no tet inverted at any read.
//   2. It falls: the centre's drop at 0.15 s is 0.90 to 1.02 of damped free fall; the lowest vertex reaches the
//      plane within 4 steps of the analytic time. (The report's proposed 2 steps is not met at 5 iterations: the
//      first reading was 2.1 steps late.)
//   3. It lands and holds together: the lowest vertex's surface never more than 20 mm under the plane; the height
//      squashes to 0.6 to 0.9 of rest; the volume stays 0.90 to 1.02 of rest.
//   4. It bounces and gains no energy: after landing the centre comes back up above 0.2 m and never above its 0.35 m
//      start.
//   5. No held step, no contact overflow.

import assert from 'node:assert/strict';
import { ballState, buildBall, dampedDrop, RADIUS, SECONDS, TOUCHDOWN, worldOptions } from '../examples/nedo-web-sim-ball-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('NeDO-Web-Sim squishy ball: falls on time, lands, bounces and holds together at their 300 Hz and 5 iterations', async (device) => {
  const world = await World.create({ device, ...worldOptions() });
  try {
    const ball = buildBall(world);
    await world.read();
    const start = ballState(ball.set.positions);
    const restHeight = start.high - start.low;
    let finite = true, inverted = 0, fall = NaN, touch = NaN, deepest = Infinity, squash = Infinity, least = Infinity, most = 0;
    let bottomed = false, rebound = -Infinity, highestAfter = -Infinity, previous = start.com[1];
    const steps = Math.round(SECONDS / world.dt);
    for (let step = 1; step <= steps; step++) {
      world.step();
      await world.read();
      const s = ballState(ball.set.positions);
      const t = step * world.dt;
      finite &&= s.finite;
      inverted = Math.max(inverted, s.inverted);
      least = Math.min(least, s.volume); most = Math.max(most, s.volume);
      if (step === Math.round(0.15 / world.dt)) fall = (start.com[1] - s.com[1]) / dampedDrop(t);
      if (Number.isNaN(touch) && s.low <= RADIUS) touch = t;
      deepest = Math.min(deepest, s.low - RADIUS);
      if (!Number.isNaN(touch)) {
        squash = Math.min(squash, (s.high - s.low) / restHeight);
        if (s.com[1] > previous) bottomed = true;
        if (bottomed) { rebound = Math.max(rebound, s.com[1]); highestAfter = Math.max(highestAfter, s.com[1]); }
      }
      previous = s.com[1];
    }
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    if (world.error) throw world.error;
    console.log(`nedo-web-sim ball: fall ${fall.toFixed(4)} of damped free fall, touchdown ${touch.toFixed(4)} s (analytic ${TOUCHDOWN.toFixed(4)}), deepest ${(-1e3 * deepest).toFixed(2)} mm, squash ${squash.toFixed(3)}, volume ${least.toFixed(4)}..${most.toFixed(4)}, rebound centre ${rebound.toFixed(4)} m, inverted ${inverted}, held ${storage.heldSteps}`);
    assert.ok(finite, 'finite');
    assert.equal(inverted, 0, 'no inverted tet');
    assert.ok(fall >= 0.9 && fall <= 1.02, `fall ${fall}`);
    assert.ok(Math.abs(touch - TOUCHDOWN) <= 4 * world.dt, `touchdown ${touch} against ${TOUCHDOWN}`);
    assert.ok(deepest >= -0.02, `deepest ${deepest}`);
    assert.ok(squash >= 0.6 && squash <= 0.9, `squash ${squash}`);
    assert.ok(least >= 0.9 && most <= 1.02, `volume ${least}..${most}`);
    assert.ok(rebound > 0.2 && highestAfter < start.com[1], `rebound ${rebound}`);
    assert.equal(storage.heldSteps, 0);
    assert.equal(counters.overflow, 0);
  } finally {
    world.destroy();
  }
});
