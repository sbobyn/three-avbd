// The compounds page's scene (examples/compounds-scene.ts) through the public World API, headless on Dawn: chairs,
// tables, jacks and L-blocks, each one compound body, poured onto a 257² heightfield. At the page's starting count for
// 10 s and at the slider's largest for 3 s, each run counts the compounds lost (a non-finite pose, off the terrain, or
// a part's lowest point more than 0.2 m under the ground at any read: stricter than the terrain page's centre test,
// which a chair with one leg through the ground passes), checks that every step overflowing contact storage was held,
// and reports the step time; pour again puts every compound back where it started. The page itself has not been seen
// in a browser.
//
// Thin parts landing fast passed through the ground (one-sided by the part's centre, within its smallest half extent;
// no continuous collision yet, WC-13): the bound is at most 1 in 1,000 lost (docs/FINDINGS.md, WC-10 slice 4).
// Since WC-13 slice 2 (2026-12-04) `ccd` covers compounds against terrain, but the page leaves it off (it did not
// remove these losses). Since STE-3730 (2026-12-04) a heightfield keeps a part until all of it can be behind the
// triangle (solid heightfields, the default): three runs lose 0 of 2,000 and 2 of 10,000 (1 and 5 with
// `solidHeightfields: false`); the 2 are kept but land 0.2 m deep and come back slowly, so the bound stays
// (docs/FINDINGS.md, "Compounds sink through terrain").
//
// The loop waits for the GPU only every AWAIT steps (as tests-gpu/terrain.gpu.test.ts), so the World's own counter
// readback (every 10 steps) lands and contact storage grows.

import assert from 'node:assert/strict';
import { buildCompounds, COUNTS, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10; // steps submitted between waits for the GPU
const READ = 60; // steps between reads for lost compounds
const TIMED = 120; // the last steps, timed
const UNDER = 0.2; // m: a part's lowest point this far under the ground is lost
const LOST = 1 / 1000; // the bound, of the pour

/** World y of the ground under (x, z) (the heightfield at the origin, unturned), or null off the grid. */
function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1] + hf.center[1];
}

/** The lowest points of a compound's parts in the world: box corners, sphere and capsule-end bottoms. */
function partPoints(body: Body): number[][] {
  const out: number[][] = [];
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) out.push([...transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]))]);
      continue;
    }
    const r = x / 2;
    const h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) {
      const p = transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [0, s * h, 0]));
      out.push([p[0], p[1] - r, p[2]]);
    }
  }
  return out;
}

async function run(device: GPUDevice, count: number, steps: number, heights: Float32Array, extra: { stepStartArms?: boolean; ccd?: true; ccdTurnCompounds?: boolean } = {}) {
  const world = await World.create({ device, ...worldOptions(pileLayout(count)), ...extra });
  try {
    const scene = buildCompounds(world, count, heights);
    scene.fill();
    assert.equal(scene.pile.length, count);
    const hf = scene.terrain.heightfield!.heightfield;
    const lost = new Set<number>();
    let deepest = 0;
    const check = () => {
      deepest = 0;
      for (const b of scene.pile) {
        for (const p of partPoints(b)) {
          const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
          if (g === null || p[1] < g - UNDER) { lost.add(b.index); break; }
          deepest = Math.max(deepest, g - p[1]);
        }
      }
    };
    let timed = 0;
    for (let step = 1; step <= steps; step++) {
      if (step === steps - TIMED + 1) {
        await device.queue.onSubmittedWorkDone();
        timed = -performance.now();
      }
      world.step();
      if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      if (step % READ === 0) {
        await world.read();
        check();
      }
    }
    timed += performance.now();
    await world.read();
    check();
    assert.equal(world.error, null);
    let moving = 0;
    for (const b of scene.pile) if (Math.hypot(...b.velocity) > 0.5) moving++;
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    const counters = await world.solver.readCounters();
    // Pour again: every compound back where it started, at rest, clear of the ground
    scene.restack();
    await world.read();
    const restacked = scene.pile.filter((b) => Math.hypot(...b.velocity) === 0 && partPoints(b).every((p) => p[1] > groundY(hf, p[0], p[2])!)).length;
    return { lost: lost.size, deepest, moving, ms: timed / TIMED, heldSteps, overflowSteps, counters, restacked };
  } finally {
    world.destroy();
  }
}

gpuTest(`compounds page: ${COUNTS.start.toLocaleString('en-US')} compounds (the page's start) and ${COUNTS.max.toLocaleString('en-US')} (its largest) poured onto the 257² heightfield stay on it, and pour again restacks them`, async (device) => {
  const heights = groundHeights();
  for (const [count, steps] of [[COUNTS.start, 600], [COUNTS.max, 180]] as const) {
    const s = await run(device, count, steps, heights);
    const c = s.counters;
    console.log(`compounds ${count} for ${steps / 60} s: lost ${s.lost}, deepest part point in the ground ${s.deepest.toExponential(2)} m, ${s.moving} moving faster than 0.5 m/s at the end, ${s.ms.toFixed(2)} ms a step over the last ${TIMED} (with a wait for the GPU every ${AWAIT}); geometry pairs ${c.geometryPairs}, manifolds ${c.manifolds}, contacts ${c.contacts}, overflow ${c.overflow}, truncated ${c.geometryTruncated}; overflowing steps ${s.overflowSteps} (held ${s.heldSteps}); restacked ${s.restacked} of ${count}`);
    // Lost at most 1 in 1,000; every overflowing step held; pour again leaves every compound at rest above the
    // ground. Step time is reported (M4 Max, wall clock, shared GPU), not bounded
    assert.ok(s.lost <= count * LOST, `${count}: lost ${s.lost}`);
    assert.ok(s.heldSteps !== null && s.heldSteps === s.overflowSteps, `${count}: every overflowing step held`);
    assert.equal(s.restacked, count, `${count}: restacked`);
  }
});

// STE-3762 slice 2 (tests-gpu/step-start-arms.gpu.test.ts, bound 5), stated before the first run (2026-12-05): with
// `stepStartArms` the page's start settles with no body lost (none, where the bound above allows 1 in 1,000) and every
// overflowing step held
gpuTest(`compounds page with stepStartArms: ${COUNTS.start.toLocaleString('en-US')} compounds poured onto the heightfield, none lost`, async (device) => {
  const s = await run(device, COUNTS.start, 600, groundHeights(), { stepStartArms: true });
  console.log(`compounds ${COUNTS.start} for 10 s with stepStartArms: lost ${s.lost}, deepest part point in the ground ${s.deepest.toExponential(2)} m, ${s.moving} moving faster than 0.5 m/s at the end; overflowing steps ${s.overflowSteps} (held ${s.heldSteps}); restacked ${s.restacked} of ${COUNTS.start}`);
  assert.equal(s.lost, 0, `lost ${s.lost}`);
  assert.ok(s.heldSteps !== null && s.heldSteps === s.overflowSteps, 'every overflowing step held');
});

// STE-3746 (tests-gpu/ccd-turn-compounds.gpu.test.ts, bound 3), stated before the first run (2026-12-05): with `ccd` and
// `ccdTurnCompounds` the page's start settles with no body lost and every overflowing step held
gpuTest(`compounds page with ccd and ccdTurnCompounds: ${COUNTS.start.toLocaleString('en-US')} compounds poured onto the heightfield, none lost`, async (device) => {
  const s = await run(device, COUNTS.start, 600, groundHeights(), { ccd: true, ccdTurnCompounds: true });
  console.log(`compounds ${COUNTS.start} for 10 s with ccd and ccdTurnCompounds: lost ${s.lost}, deepest part point in the ground ${s.deepest.toExponential(2)} m, ${s.moving} moving faster than 0.5 m/s at the end; overflowing steps ${s.overflowSteps} (held ${s.heldSteps}); restacked ${s.restacked} of ${COUNTS.start}`);
  assert.equal(s.lost, 0, `lost ${s.lost}`);
  assert.ok(s.heldSteps !== null && s.heldSteps === s.overflowSteps, 'every overflowing step held');
});
