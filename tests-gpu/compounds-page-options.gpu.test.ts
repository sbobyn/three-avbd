// The compounds page's options (STE-3765, 2026-12-06): the page runs its pour (examples/compounds-scene.ts) with the
// World options PAGE_OPTIONS, `stepStartArms` and `stickByForce`, both off by default in the library. Without them
// the pour of 2,000 never came to rest: about 1,850 compounds creep more than 1 mm per 10 s, and rare events gain
// energy, the largest a table and a chair spinning up to about 30 rad/s (docs/FINDINGS.md 2026-12-05, "What keeps the
// pour moving" and "`stickByForce` on the GPU"). This runs the page's start (2,000 compounds) for 40 s twice through
// the public World API, headless on Dawn: with the page's options and with neither (the World
// tests-gpu/compounds-page.gpu.test.ts runs, which is unchanged). The page itself has not been seen in a browser.
//
// Bounds, stated and committed before the first run (2026-12-06). With the page's options:
//   1. none lost: no compound non-finite, off the terrain, or with a part's lowest point more than 0.2 m under the
//      ground at any check (every 60 steps and at the end; the page test's rule, where 1 in 1,000 is allowed);
//   2. no spin-up: the largest angular speed of any compound at any read from step 600 on is at most 15 rad/s (half
//      the recorded event's 30), and below the same figure of the run without the options;
//   3. fewer bodies moving at the end: the compounds whose centre moves more than 1 mm from step 1,800 to step 2,400
//      are at most half as many as without the options (recorded with `stickByForce` alone in that window: 545
//      against 1,872);
//   4. every step that overflowed contact storage was held, in both runs.
// Logged, not bounded: the same counts above 10 mm and 100 mm, the largest move, the compounds faster than 0.5 m/s at
// the end, and both runs' largest angular speed with its step and body.
// A missed bound is recorded here with its date, never moved.
//
// Bodies are read every READ steps (World.read), so a spin lasting fewer steps than that between reads is not seen;
// the recorded event rose over 5 steps and died down over about 600. The loop waits for the GPU every AWAIT steps
// (as tests-gpu/compounds-page.gpu.test.ts), so the World's own counter readback lands and contact storage grows.

import assert from 'node:assert/strict';
import { buildCompounds, COUNTS, groundHeights, PAGE_OPTIONS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const STEPS = 2400; // 40 s
const AWAIT = 10; // steps submitted between waits for the GPU
const READ = 10; // steps between reads of the bodies
const LOST_EVERY = 60; // steps between checks for lost compounds
const SETTLED = 600; // spin is measured from this step
const WINDOW = 600; // the last steps, over which moves are measured
const UNDER = 0.2; // m: a part's lowest point this far under the ground is lost
const SPIN = 15; // rad/s, bound 2
const MOVED = 1e-3; // m, bound 3
const SHARE = 0.5; // bound 3: of the count without the options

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

async function pour(device: GPUDevice, heights: Float32Array, extra: { stepStartArms?: boolean; stickByForce?: boolean }) {
  const count = COUNTS.start;
  const world = await World.create({ device, ...worldOptions(pileLayout(count)), ...extra });
  try {
    const scene = buildCompounds(world, count, heights);
    scene.fill();
    assert.equal(scene.pile.length, count);
    const hf = scene.terrain.heightfield!.heightfield;
    const lost = new Set<number>();
    const checkLost = () => {
      for (const b of scene.pile) {
        for (const p of partPoints(b)) {
          const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
          if (g === null || p[1] < g - UNDER) { lost.add(b.index); break; }
        }
      }
    };
    const spin = { most: 0, step: 0, body: -1, kind: '' };
    let from: number[][] = [];
    for (let step = 1; step <= STEPS; step++) {
      world.step();
      if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      if (step % READ !== 0) continue;
      await world.read();
      if (step % LOST_EVERY === 0) checkLost();
      if (step >= SETTLED) scene.pile.forEach((b, k) => {
        const w = Math.hypot(...b.angularVelocity);
        // A non-finite spin counts as the largest (and bound 1 counts the body lost)
        if (!(w <= spin.most)) Object.assign(spin, { most: Number.isFinite(w) ? w : Infinity, step, body: b.index, kind: scene.kinds[k] });
      });
      if (step === STEPS - WINDOW) from = scene.pile.map((b) => [...b.position]);
    }
    checkLost();
    assert.equal(world.error, null);
    const moves = scene.pile.map((b, k) => Math.hypot(b.position[0] - from[k][0], b.position[1] - from[k][1], b.position[2] - from[k][2]));
    const over = (d: number) => moves.filter((m) => !(m <= d)).length;
    const fast = scene.pile.filter((b) => Math.hypot(...b.velocity) > 0.5).length;
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    return { lost: lost.size, spin, over1: over(MOVED), over10: over(0.01), over100: over(0.1), largest: Math.max(...moves), fast, heldSteps, overflowSteps };
  } finally {
    world.destroy();
  }
}

gpuTest(`compounds page options: ${COUNTS.start.toLocaleString('en-US')} compounds for ${STEPS / 60} s with stepStartArms and stickByForce lose none, never spin up, and half as many still move as without them`, async (device) => {
  const heights = groundHeights();
  const off = await pour(device, heights, {});
  const on = await pour(device, heights, PAGE_OPTIONS);
  for (const [name, s] of [['without the options', off], ['with stepStartArms and stickByForce', on]] as const) {
    console.log(`compounds ${COUNTS.start} for ${STEPS / 60} s ${name}: lost ${s.lost}; largest angular speed from step ${SETTLED} ${s.spin.most.toFixed(2)} rad/s (step ${s.spin.step}, ${s.spin.kind} ${s.spin.body}); moved over steps ${STEPS - WINDOW}-${STEPS}: ${s.over1} more than 1 mm, ${s.over10} more than 10 mm, ${s.over100} more than 100 mm, largest ${(s.largest * 1000).toFixed(1)} mm; ${s.fast} faster than 0.5 m/s at the end; overflowing steps ${s.overflowSteps} (held ${s.heldSteps})`);
  }
  // Bound 1
  assert.equal(on.lost, 0, `lost ${on.lost}`);
  // Bound 2
  assert.ok(on.spin.most <= SPIN, `largest angular speed ${on.spin.most} rad/s`);
  assert.ok(on.spin.most < off.spin.most, `largest angular speed ${on.spin.most} rad/s, without the options ${off.spin.most}`);
  // Bound 3
  assert.ok(on.over1 <= SHARE * off.over1, `moving more than 1 mm: ${on.over1}, without the options ${off.over1}`);
  // Bound 4
  for (const s of [off, on]) assert.ok(s.heldSteps !== null && s.heldSteps === s.overflowSteps, 'every overflowing step held');
});
