// The twisting cloth (examples/nedo-twist-scene.ts; a scene after NeDO's example, https://github.com/zhojyu/nedo)
// through the World, headless on Dawn (STE-3691). The page itself has not been seen in a browser; this runs the same
// World setup (worldOptions, buildNedoTwist) and nothing it draws. M4 Max only.
//
// This scene is a test of cloth against itself, and this library's cloth self-contact is vertex against vertex only.
// The bounds below say what holds and pin what does not, so that a self-contact slice shows here.
//
// Bounds, stated and committed 2026-12-06 before this test first ran, after scripts/nedo-twist.ts had been read (so
// these were known, one sheet at the page's settings read every 0.5 s: with self-collision no edge pierced a triangle
// up to 6 s, 2 at 6.5 s, 375 at 12 s, 4,571 at 20 s; waist 0.081 m at 6 s and 0.079 m at 12 s; without it 211
// crossings at 2 s and the waist back at 0.496 m at 6 s; the same counts in two runs). A missed bound is recorded
// here with its date, never moved.
// One sheet with self-collision (the page), 12 s (4 of the 6 turns between the ends), read every 0.5 s:
//   1. Nothing non-finite at any read; no contact overflow or held step.
//   2. The held rows are where the targets put them: at every read no held particle more than 1 mm from its place
//      on its turned row.
//   3. Contact holds for the first two turns: no edge pierces one of the sheet's triangles at any read up to 6 s.
//   4. It winds into a rope: its waist (the middle fifth's farthest particle from the axis; 0.5 m flat) under
//      0.12 m at 6 s and at 12 s.
//   5. The limit, pinned: at 12 s at least 100 edges pierce triangles. The sheet has passed through itself.
// One sheet without self-collision (a cloth's default), 6 s:
//   6. It passes through itself and never winds up: at least 50 edges through triangles at 2 s, and its waist over
//      0.4 m again at 6 s.
// Recorded, not bounded: the largest edge strain, the time a step takes.
//
// First run (2026-12-06): all held. With self-collision: crossings 0 up to 6 s, 43 at 8 s, 100 at 10 s, 375 at 12 s;
// waist 0.081 m at 6 s, 0.079 m at 12 s; largest edge strain 316%; held rows off by under 0.001 mm; no overflow.
// Without: 211 crossings at 2 s, 12 at 6 s, waist 0.496 m at 6 s, largest edge strain 95%.

import assert from 'node:assert/strict';
import { buildNedoTwist, selfIntersections, SHEET, sheetState, twistAngleAt, worldOptions } from '../examples/nedo-twist-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

async function run(device: GPUDevice, selfCollision: boolean, seconds: number) {
  const world = await World.create({ device, ...worldOptions(1) });
  try {
    const scene = buildNedoTwist(world, 1, { selfCollision });
    const cloth = scene.sheets[0];
    const hz = Math.round(1 / world.dt);
    const per = hz / 2;
    const reads: { t: number; crossings: number; waist: number; strain: number }[] = [];
    let finite = true, off = 0, steps = 0;
    const started = performance.now();
    for (let read = 1; read * per <= seconds * hz; read++) {
      for (let k = 0; k < per; k++) { scene.frame((steps + 1) / hz); world.step(); steps++; }
      await world.read();
      const t = steps / hz;
      const state = sheetState(cloth, scene.centres[0]);
      finite &&= state.finite;
      reads.push({ t, crossings: selfIntersections(cloth), waist: state.reach, strain: state.strain });
      // A held particle's place: its rest position turned about y by its row's angle (+ at the top, − at the bottom)
      const p = cloth.set.positions, rest = cloth.topology.positions, map = cloth.topology.renderToParticle;
      for (const v of scene.held) {
        const i = 3 * map[v];
        const angle = Math.sign(rest[i + 1]) * twistAngleAt(t);
        const x = rest[i] * Math.cos(angle) + rest[i + 2] * Math.sin(angle), z = -rest[i] * Math.sin(angle) + rest[i + 2] * Math.cos(angle);
        off = Math.max(off, Math.hypot(p[i] - x, p[i + 1] - rest[i + 1], p[i + 2] - z));
      }
    }
    const ms = (performance.now() - started) / steps;
    if (world.error) throw world.error;
    const counters = await world.solver.readCounters();
    const at = (t: number) => reads.find((r) => r.t === t)!;
    console.log(`NeDO twist, self-collision ${selfCollision ? 'on' : 'off'}, dt 1/${hz}, ${world.iterations} iterations, ${SHEET.n} × ${SHEET.n}: crossings ${reads.filter((r) => Number.isInteger(r.t) && r.t % 2 === 0).map((r) => `${r.t} s ${r.crossings}`).join(', ')}; `
      + `waist ${[6, seconds].map((t) => `${t} s ${at(t).waist.toFixed(3)} m`).join(', ')}; largest edge strain ${(100 * Math.max(...reads.map((r) => r.strain))).toFixed(0)}%; held rows off by at most ${(1e3 * off).toFixed(3)} mm; `
      + `overflow steps ${counters.overflowSteps}, held ${counters.heldSteps}; ${ms.toFixed(2)} ms a step with readbacks and the count (M4 Max, shared GPU: not a benchmark)`);
    return { finite, off, reads, at, counters };
  } finally {
    world.destroy();
  }
}

gpuTest('NeDO twist with self-collision: winds into a rope, holds for two turns, then passes through itself (the limit, pinned)', async (device) => {
  const r = await run(device, true, 12);
  assert.ok(r.finite, '1: finite');
  assert.equal(r.counters.overflowSteps, 0, '1: overflow');
  assert.equal(r.counters.heldSteps, 0, '1: held steps');
  assert.ok(r.off <= 1e-3, `2: a held particle ${r.off} m from its place`);
  for (const read of r.reads) if (read.t <= 6) assert.equal(read.crossings, 0, `3: ${read.crossings} crossings at ${read.t} s`);
  assert.ok(r.at(6).waist < 0.12 && r.at(12).waist < 0.12, `4: waist ${r.at(6).waist} m at 6 s, ${r.at(12).waist} m at 12 s`);
  assert.ok(r.at(12).crossings >= 100, `5: ${r.at(12).crossings} crossings at 12 s: if this is 0, cloth self-contact has changed; retake this bound with the date`);
});

gpuTest('NeDO twist without self-collision: the sheet passes through itself and never winds up', async (device) => {
  const r = await run(device, false, 6);
  assert.ok(r.finite, '1: finite');
  assert.ok(r.at(2).crossings >= 50, `6: ${r.at(2).crossings} crossings at 2 s`);
  assert.ok(r.at(6).waist > 0.4, `6: waist ${r.at(6).waist} m at 6 s`);
});
