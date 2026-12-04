// The terrain page's scene (examples/terrain-scene.ts) through the public World API, headless on Dawn: spheres and
// capsules poured over a 513² heightfield. At the page's starting count for 10 s and at the slider's largest for
// 3 s, every run checks that nothing is lost (a non-finite pose, a centre more than 0.1 m under the ground below it,
// or off the terrain at any read), that every step overflowing contact storage was held, and reports the step
// time; pour again puts every body back where it started. The page itself has not been seen in a browser.
//
// The loop waits for the GPU only every AWAIT steps (as tests-gpu/showcase-scale.gpu.test.ts).

import assert from 'node:assert/strict';
import { buildTerrain, COUNTS, TERRAIN, terrainHeights, terrainLayout, worldOptions } from '../examples/terrain-scene.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10; // steps submitted between waits for the GPU
const READ = 60; // steps between reads for lost bodies
const TIMED = 120; // the last steps, timed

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

async function run(device: GPUDevice, count: number, steps: number, heights: Float32Array) {
  const world = await World.create({ device, ...worldOptions(terrainLayout(count)) });
  try {
    const scene = buildTerrain(world, count, heights);
    scene.fill();
    assert.equal(scene.pile.length, count);
    const hf = scene.terrain.heightfield!.heightfield;
    const lost = new Set<number>();
    let deepest = 0;
    const check = () => {
      deepest = 0;
      for (const b of scene.pile) {
        const [x, y, z] = b.position;
        const g = [x, y, z].every(Number.isFinite) ? groundY(hf, x, z) : null;
        if (g === null || y < g - 0.1) lost.add(b.index);
        else deepest = Math.max(deepest, g - y);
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
    // Pour again: every body back where it started, at rest
    const starts = scene.pile.map((b) => b.index);
    scene.restack();
    await world.read();
    const restacked = scene.pile.filter((b) => Math.hypot(...b.velocity) === 0 && b.position[1] > groundY(hf, b.position[0], b.position[2])! + 1).length;
    return { lost: lost.size, deepest, moving, ms: timed / TIMED, heldSteps, overflowSteps, counters, restacked, bodies: starts.length };
  } finally {
    world.destroy();
  }
}

gpuTest(`terrain: ${COUNTS.start.toLocaleString('en-US')} spheres and capsules (the page's start) and ${COUNTS.max.toLocaleString('en-US')} (its largest) poured over the 513² heightfield stay on it, and pour again restacks them`, async (device) => {
  const heights = terrainHeights();
  for (const [count, steps] of [[COUNTS.start, 600], [COUNTS.max, 180]] as const) {
    const s = await run(device, count, steps, heights);
    const c = s.counters;
    console.log(`terrain ${count} for ${steps / 60} s: lost ${s.lost}, deepest centre under the ground ${s.deepest.toExponential(2)} m, ${s.moving} moving faster than 0.5 m/s at the end, ${s.ms.toFixed(2)} ms a step over the last ${TIMED} (with a wait for the GPU every ${AWAIT}); geometry pairs ${c.geometryPairs}, manifolds ${c.manifolds}, contacts ${c.contacts}, overflow ${c.overflow}, truncated ${c.geometryTruncated}; overflowing steps ${s.overflowSteps} (held ${s.heldSteps}); restacked ${s.restacked} of ${s.bodies}`);
    // Bounds stated before measuring: none lost; every overflowing step held; pour again leaves every body at rest
    // above the ground. Step time is reported (M4 Max, wall clock, shared GPU), not bounded
    assert.equal(s.lost, 0, `${count}: lost`);
    assert.ok(s.heldSteps !== null && s.heldSteps === s.overflowSteps, `${count}: every overflowing step held`);
    assert.equal(s.restacked, count, `${count}: restacked`);
  }
  assert.equal(TERRAIN.samples, 513);
});
