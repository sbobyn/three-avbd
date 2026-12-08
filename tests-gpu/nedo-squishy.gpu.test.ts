// The squishy ball (examples/nedo-squishy-scene.ts; a scene after NeDO's example, https://github.com/zhojyu/nedo)
// through the World, headless on Dawn (STE-3658). The page itself has not been seen in a browser; this runs the same
// World setup (worldOptions, NedoSquishy) and nothing it draws. M4 Max only.
//
// Bounds, stated and committed 2026-12-06 before this test first ran, after scripts/nedo-squishy.ts' sweep had chosen
// the scene's settings (so its readings were known: one ball at the page's settings dropped 1.005 of ½gt² at 0.25 s,
// touched at 0.317 s, its top came down to 0.215 m, its lowest point went 20 mm under the ground's surface, it came
// back up 69 mm, its volume ran 0.928 to 1.001 of rest, and at 4 s it lay with its centre at 0.126 m, fastest
// particle 0.002 m/s; 64 poured lost none, closest centres 0.237 m, volume at least 0.937). A missed bound is
// recorded here with its date, never moved.
// One ball, NeDO's drop, the page's settings, 4 s, read every step:
//   1. Nothing non-finite at any read.
//   2. It falls as gravity says: its centre's drop at 0.25 s within 5% of ½gt², and its lowest point first within
//      1 cm of the ground between 0.30 and 0.34 s (free fall: 0.319 s).
//   3. It squashes and holds together: its top comes down to between 0.18 and 0.26 m (0.3 at rest); its lowest
//      point is never more than 3 cm under the ground's surface; its tets' volume stays between 0.90 and 1.02 of
//      rest.
//   4. It comes back up and gains no energy: after landing its lowest point rises at least 3 cm above the ground,
//      and never above NeDO's 0.5 m drop.
//   5. At 4 s it lies still and whole: fastest particle under 0.1 m/s, centre between 0.11 and 0.14 m up, within
//      0.3 m of where it was dropped sideways, volume within 2% of rest.
// 64 balls poured in waves as the page pours them, to 3 s after the last, read between waves and at the end:
//   6. None lost (every ball finite, its centre above the ground and inside the box); no two centres closer than
//      0.20 m (the balls are 0.3 m across); every ball's volume at least 0.90 of rest; no contact overflow or held
//      step; the fastest particle at the end under 0.5 m/s.
// Recorded, not bounded: the time a step takes.
//
// First run (2026-12-06): all held. One ball: drop 1.0048 of ½gt², first touch 0.317 s, top down to 0.215 m, lowest
// point −20.2 mm, volume 0.928 to 1.001, back up 69 mm; at 4 s centre 0.1256 m, 0.085 m sideways, 0.002 m/s, volume
// 0.995. 64 poured: 0 lost, closest centres 0.242 m, least volume 0.939, fastest 0.0027 m/s, no overflow.

import assert from 'node:assert/strict';
import { ballState, NedoSquishy, THEIRS, worldOptions } from '../examples/nedo-squishy-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('NeDO squishy ball: one ball falls, squashes, comes back up and lies still', async (device) => {
  const world = await World.create({ device, ...worldOptions(1) });
  try {
    const scene = new NedoSquishy(world, 1);
    scene.pourWave(0);
    await world.read();
    const start = ballState(scene.balls[0]);
    const hz = Math.round(1 / world.dt);
    let finite = true, fall = NaN, touch = NaN, flattest = Infinity, lowest = Infinity, least = Infinity, most = 0, rebound = 0, highest = 0;
    for (let step = 1; step <= THEIRS.seconds * hz; step++) {
      world.step();
      await world.read();
      const s = ballState(scene.balls[0]);
      const t = step / hz;
      finite &&= s.finite;
      if (step === Math.round(0.25 * hz)) fall = (start.centre[1] - s.centre[1]) / (0.5 * 9.81 * t * t);
      if (Number.isNaN(touch) && s.low <= 0.01) touch = t;
      lowest = Math.min(lowest, s.low); least = Math.min(least, s.volume); most = Math.max(most, s.volume);
      if (!Number.isNaN(touch)) { flattest = Math.min(flattest, s.high); if (t > touch + 0.1) rebound = Math.max(rebound, s.low); }
      highest = Math.max(highest, s.low);
    }
    if (world.error) throw world.error;
    const end = ballState(scene.balls[0]);
    const sideways = Math.hypot(end.centre[0] - start.centre[0], end.centre[2] - start.centre[2]);
    console.log(`NeDO squishy ball, dt 1/${hz}, ${world.iterations} iterations: drop at 0.25 s ${fall.toFixed(4)} of ½gt², first touch ${touch.toFixed(3)} s; top down to ${flattest.toFixed(3)} m, lowest point ${(1e3 * lowest).toFixed(1)} mm, volume ${least.toFixed(3)} to ${most.toFixed(3)}; `
      + `came back up ${(1e3 * rebound).toFixed(0)} mm; at 4 s centre ${end.centre[1].toFixed(4)} m up, ${sideways.toFixed(3)} m sideways, fastest ${end.speed.toExponential(1)} m/s, volume ${end.volume.toFixed(3)}`);
    assert.ok(finite, '1: finite');
    assert.ok(Math.abs(fall - 1) <= 0.05, `2: drop at 0.25 s ${fall} of ½gt²`);
    assert.ok(touch >= 0.30 && touch <= 0.34, `2: first touch at ${touch} s`);
    assert.ok(flattest >= 0.18 && flattest <= 0.26, `3: top down to ${flattest} m`);
    assert.ok(lowest >= -0.03, `3: lowest point ${lowest} m`);
    assert.ok(least >= 0.90 && most <= 1.02, `3: volume ${least} to ${most}`);
    assert.ok(rebound >= 0.03, `4: came back up ${rebound} m`);
    assert.ok(highest <= THEIRS.drop + 1e-6, `4: lowest point as high as ${highest} m`);
    assert.ok(end.speed < 0.1, `5: fastest ${end.speed} m/s`);
    assert.ok(end.centre[1] >= 0.11 && end.centre[1] <= 0.14, `5: centre ${end.centre[1]} m up`);
    assert.ok(sideways <= 0.3, `5: ${sideways} m sideways`);
    assert.ok(Math.abs(end.volume - 1) <= 0.02, `5: volume ${end.volume}`);
  } finally {
    world.destroy();
  }
});

gpuTest('NeDO squishy ball: 64 poured into a box stay apart, whole and in it', async (device) => {
  const count = 64;
  const world = await World.create({ device, ...worldOptions(count) });
  try {
    const scene = new NedoSquishy(world, count);
    const hz = Math.round(1 / world.dt);
    let above = 0;
    while (scene.remaining > 0) {
      scene.pourWave(above);
      for (let k = 0; k < Math.round(0.75 * hz); k++) world.step();
      await world.read();
      above = scene.top();
    }
    const t = performance.now();
    for (let k = 0; k < 3 * hz; k++) world.step();
    await world.read();
    const ms = (performance.now() - t) / (3 * hz);
    if (world.error) throw world.error;
    const states = scene.balls.map(ballState);
    const half = scene.layout.inner / 2;
    const lost = states.filter((s) => !s.finite || s.centre[1] < 0 || Math.abs(s.centre[0]) > half || Math.abs(s.centre[2]) > half).length;
    let closest = Infinity;
    for (let i = 0; i < count; i++) for (let j = i + 1; j < count; j++) closest = Math.min(closest, Math.hypot(states[i].centre[0] - states[j].centre[0], states[i].centre[1] - states[j].centre[1], states[i].centre[2] - states[j].centre[2]));
    const least = Math.min(...states.map((s) => s.volume));
    const fastest = Math.max(...states.map((s) => s.speed));
    const counters = await world.solver.readCounters();
    console.log(`NeDO squishy ball, ${count} poured: ${lost} lost, closest centres ${closest.toFixed(3)} m, least volume ${least.toFixed(3)}, fastest at the end ${fastest.toExponential(1)} m/s, overflow steps ${counters.overflowSteps}, held ${counters.heldSteps}; `
      + `${ms.toFixed(2)} ms a step with the GPU waited once (M4 Max, shared GPU: not a benchmark)`);
    assert.equal(lost, 0, '6: lost');
    assert.ok(closest >= 0.20, `6: closest centres ${closest} m`);
    assert.ok(least >= 0.90, `6: least volume ${least}`);
    assert.equal(counters.overflowSteps, 0, '6: overflow');
    assert.equal(counters.heldSteps, 0, '6: held steps');
    assert.ok(fastest < 0.5, `6: fastest ${fastest} m/s`);
  } finally {
    world.destroy();
  }
});
