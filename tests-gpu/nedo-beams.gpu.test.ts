// The two NeDO beams (examples/nedo-beams-scene.ts; scenes after NeDO's examples, https://github.com/zhojyu/nedo)
// through the World, headless on Dawn (STE-3658). The page itself has not been seen in a browser; this runs the same
// World setup (worldOptions, buildNedoBeams) and nothing it draws. M4 Max only.
//
// What the beams are compared with:
// - The hanging beam: a bar's theory (hangingStretch), and REFERENCE.mass.
// - The cantilever: REFERENCE.stiffness.
// REFERENCE (in the scene module) is where the same beam rests in the CPU reference solver (src/avbd3d/ref, f64; scripts/nedo-beams-reference.ts
// `<kind> <ratio> 100 <3 or 5> 0.005 120 8`): 100 iterations at 1/120 s, with every velocity damped at NeDO's 8 /s so
// that it comes to rest (fastest particle under 4e-4 m/s at the end; 300 iterations gave 444.365 mm for the cantilever
// at 100:1 against 444.360). Too slow to run here (0.16 s a step), so the values are written down. At 1,000:1 the
// reference's cantilever was still moving at 5 s (314.9 mm, 0.05 m/s): no value.
//
// Bounds, stated and committed 2026-12-06 before this test first ran, after scripts/nedo-beams.ts' sweeps had chosen
// the scene's settings (so the script's readings at 100:1 were known: stretch 4.404 mm, deflection 430 mm over the
// last second, deepest 785 mm). One pair, the page's settings, 6 s, read every 0.25 s. A missed bound is recorded
// here with its date, never moved.
//   1. At 100:1 (the page's start, NeDO's ratio), 1:1 and 1,000:1: nothing non-finite at any read.
//   2. Hanging beam, stretch averaged over the reads from 5 to 6 s: at 100:1 within 3% of the bar theory and within
//      2% of the reference; at 1:1 within 3% of the bar theory.
//   3. Cantilever at 100:1: tip deflection averaged over the reads from 5 to 6 s within 15% of the reference; at no
//      read more than twice the reference (the swing does not gain energy without limit).
//   4. Cantilever at 1:1: tip deflection averaged from 5 to 6 s within 15% of the reference.
// Recorded, not bounded: both at 2 s (NeDO's duration; their beams are at rest by then, these are not: the header of
// the scene says why), the fastest particles at 6 s, and everything at 1,000:1 beyond finiteness.
//
// First run (2026-12-06): all held. 100:1: stretch 4.398 mm (theory 4.449, reference 4.414), tip 430.1 mm over 5–6 s
// (reference 444.4), deepest 785.1 mm (1.77 times). 1:1: stretch 7.819 mm (theory 7.848), tip 490.3 mm (reference
// 491.7). 1,000:1: finite; stretch 4.367 mm, tip 513.6 mm over 5–6 s, deepest 1,799.9 mm.

import assert from 'node:assert/strict';
import { buildNedoBeams, deflectionOf, hangingStretch, REFERENCE, stateOf, stretchOf, worldOptions } from '../examples/nedo-beams-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

async function run(device: GPUDevice, ratio: number) {
  const world = await World.create({ device, ...worldOptions(1) });
  try {
    const { mass, stiffness } = buildNedoBeams(world, 1, ratio).pairs[0];
    const perRead = Math.round(0.25 / world.dt);
    let finite = true, deepest = -Infinity, stretchLate = 0, deflectionLate = 0, late = 0;
    let at2 = { stretch: NaN, deflection: NaN };
    let fastest = [NaN, NaN];
    for (let read = 1; read <= 24; read++) {
      for (let k = 0; k < perRead; k++) world.step();
      await world.read();
      const a = stateOf(mass), b = stateOf(stiffness);
      finite &&= a.finite && b.finite;
      fastest = [a.speed, b.speed];
      const stretch = stretchOf(mass), deflection = deflectionOf(stiffness);
      deepest = Math.max(deepest, deflection);
      if (read === 8) at2 = { stretch, deflection };
      if (read > 20) { stretchLate += stretch; deflectionLate += deflection; late++; }
    }
    if (world.error) throw world.error;
    const out = { finite, stretch: stretchLate / late, deflection: deflectionLate / late, deepest, at2, fastest };
    console.log(`NeDO beams ${ratio}:1, dt 1/${Math.round(1 / world.dt)}, ${world.iterations} iterations: hanging stretch ${(1e3 * out.stretch).toFixed(3)} mm over 5–6 s (bar theory ${(1e3 * hangingStretch(ratio)).toFixed(3)}; at 2 s ${(1e3 * at2.stretch).toFixed(3)}); `
      + `cantilever tip ${(1e3 * out.deflection).toFixed(1)} mm over 5–6 s (deepest ${(1e3 * deepest).toFixed(1)}; at 2 s ${(1e3 * at2.deflection).toFixed(1)}); fastest at 6 s ${fastest.map((v) => v.toExponential(1)).join(' and ')} m/s`);
    return out;
  } finally {
    world.destroy();
  }
}
const within = (value: number, target: number, fraction: number) => Math.abs(value - target) <= fraction * Math.abs(target);

gpuTest('NeDO beams at 100:1: the hanging beam stretches as a bar\'s theory says, the cantilever hangs where the reference rests', async (device) => {
  const r = await run(device, 100);
  assert.ok(r.finite, '1: finite');
  assert.ok(within(r.stretch, hangingStretch(100), 0.03), `2: stretch ${r.stretch} m against the theory's ${hangingStretch(100)}`);
  assert.ok(within(r.stretch, REFERENCE.mass[100], 0.02), `2: stretch ${r.stretch} m against the reference's ${REFERENCE.mass[100]}`);
  assert.ok(within(r.deflection, REFERENCE.stiffness[100], 0.15), `3: deflection ${r.deflection} m against the reference's ${REFERENCE.stiffness[100]}`);
  assert.ok(r.deepest <= 2 * REFERENCE.stiffness[100], `3: deepest ${r.deepest} m, over twice the reference's ${REFERENCE.stiffness[100]}`);
});

gpuTest('NeDO beams at 1:1: one material, the same two answers', async (device) => {
  const r = await run(device, 1);
  assert.ok(r.finite, '1: finite');
  assert.ok(within(r.stretch, hangingStretch(1), 0.03), `2: stretch ${r.stretch} m against the theory's ${hangingStretch(1)}`);
  assert.ok(within(r.deflection, REFERENCE.stiffness[1], 0.15), `4: deflection ${r.deflection} m against the reference's ${REFERENCE.stiffness[1]}`);
});

gpuTest('NeDO beams at 1,000:1: both stay finite', async (device) => {
  const r = await run(device, 1000);
  assert.ok(r.finite, '1: finite');
});
