// What `ccd` on by default costs and changes (STE-3760, 2026-12-06: WorldOptions.ccd defaults to true; `ccd: false` is
// the default as it was). Headless Dawn on the M4 Max only: no M1 or GTX 1080 figures. Wall-clock step times on a GPU
// other work may share; the load average is printed with each run.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-cost.ts [cost] [lost] [scenes=a,b,...]
//
// cost: per scene three Worlds built alike through the public World API with the scene's own options: A `ccd: false`,
//   B the default (no `ccd`), A' `ccd: false` again (the A/A control). Stepped in lockstep (waiting for the GPU every 10
//   steps) to step 30, then timed: 5 rounds, each World in turn (A, B, A'), 3 batches of 30 steps with the queue
//   drained before and after each batch; the row is the median batch's ms a step. That is the early window (steps
//   31-480: a pour falling and landing). Then lockstep to step 900 and the same again, the late window (steps 901-1,350).
//   The whole thing three times (3 runs, fresh Worlds). A window's ratio B/A counts only where its A'/A is within 1%.
//   The Worlds with and without CCD take different trajectories, so a ratio is the cost of the default on that scene,
//   not of CCD's code at equal state.
//   Scenes: the example pages' scene modules at each page's starting count, and scripts/ccd-cost.ts' 10,000-box pile:
//     compounds 2,000 (10 iterations); terrain 4,000 (4); showcase-scale 20,000 (4); kinematic meshes 2,000 (10, the
//     pans driven each step); ragdoll pile 200 (10, the arm not swept); mass ratio 1,000:1 (20); cloth pile 8 sheets at
//     120 Hz (particles and one fixed box); box pile 10,000 (10).
//   The benchmark scenes of scripts/bench3d-gpu.ts are not here: they drive GpuSolver3D, whose `ccdMinSpeed` default
//   (0) this change leaves alone, so their default is unchanged.
//
// lost: bodies lost through the ground with `ccd: false` and by default, one run each, lockstep, read every 60 steps:
//   compounds 2,000 for 600 steps and 10,000 for 180 (a part's lowest point more than 0.2 m under the ground, off the
//   terrain or non-finite at any read: tests-gpu/compounds-page.gpu.test.ts' rule); terrain 4,000 for 600 steps (a
//   centre more than 0.1 m under the ground, off it or non-finite: tests-gpu/terrain.gpu.test.ts' rule).
//
// Predictions, committed before the first run (2026-12-06). From docs/FINDINGS.md: `ccd: true` cost 2-5% a step while a
// pour falls and lands and 1.00-1.04 at equal state (2026-12-05 "Deep arrivals, follow-up"); 2-3% on the compounds pour
// of 2,000 (2026-12-04); the compound turn check 0.963-1.046 over six seeds (2026-12-05).
//   P1 early window, the rigid pours (compounds, terrain, showcase-scale, kinematic meshes, ragdoll pile): B/A within
//      1.00-1.06 in every run that counts.
//   P2 late window, the same scenes: B/A within 0.98-1.03.
//   P3 mass ratio, cloth pile and the box pile (nothing fast against a fixed body after the start): B/A within
//      0.99-1.02 in both windows.
//   P4 the A/A is within 1% in at least 2 of the 3 runs of every scene and window (other workers share this GPU, so
//      this is the prediction I trust least).
//   P5 lost: compounds 2,000: 0 with `ccd: false` and 0 by default; compounds 10,000: at most 5 with `ccd: false`, and
//      by default no more than with `ccd: false`; terrain 4,000: 0 and 0.
// Results and misses: docs/FINDINGS.md 2026-12-06 "`ccd` on by default".
//
// Quiet-GPU rerun (2026-12-06, `cost` only; this worker is the only GPU job, checked with ps before the run). This
// file comes from #384's branch (ste-3760-ccd-default at 8a88646), which is not merged: on main `ccd` is still off by
// default, so an arm that leaves the option out would measure off against off here. The arms are now explicit and
// mean the same on either branch: A and A' `ccd: null` (off), B `ccd: true` (what #384 makes the default; with #382,
// `ccd: true` also runs the compound turn check). `clashFallback` is left at the default in every arm, which is
// 'parallel' since #387 (it was 'serial' when the rows above were taken). P1-P5 above stand as recorded. Predictions
// before this run:
//   P6 The A/A (A'/A) is within 1% in at least 2 of the 3 runs of every scene and window.
//   P7 Terrain 4,000: the cost is real. Early window B/A 1.10-1.22 in every run that counts; late window 1.00-1.10.
//   P8 The other rigid pours (compounds, showcase-scale, kinematic meshes, ragdoll pile): early 1.00-1.06, late
//      0.98-1.03, in every run that counts.
//   P9 Mass ratio, cloth pile, box pile: 0.99-1.02 in both windows, in every run that counts.
// Quiet-GPU rerun, results (2026-12-06, 13:13-13:18, load averages 2.1-4.1, under the workers'
// GPU lock from 13:14:52; 39 of 48 rows count):
//   P6 MISSED (2026-12-06): mass ratio has no row that counts (A'/A 0.932-0.975 in all six: the third World is the
//      faster) and the cloth pile's early window one of three; every other scene and window has at least two.
//   P7 Terrain 4,000 late 1.072-1.082: held. MISSED (2026-12-06) early: 1.255-1.256, above 1.10-1.22.
//   P8 held for compounds (0.998-1.003, 1.005-1.008), showcase-scale (1.037-1.050, 1.025-1.027) and kinematic
//      meshes (1.011-1.018, 1.012-1.014). MISSED (2026-12-06) for the ragdoll pile: 1.114-1.117 and 1.045-1.047.
//   P9 held for the cloth pile (0.992; 1.002-1.013). MISSED (2026-12-06) for the box pile: 1.060-1.081 and
//      1.046-1.055. Mass ratio: not measured (no row counts).
//
// `inert` (2026-12-08, STE-3760, branch ste-3760-ccd-inert-open-rows; added before its run): what `ccdInertOpenRows`
// does to `ccd`'s cost. Four Worlds a run: A `ccd: null`, B `ccd: true`, C `ccd: true, ccdInertOpenRows: true`, A'
// `ccd: null`; timed as `cost` (same rounds, batches, windows, 3 runs). Rows print the 1-minute load; a row taken at a
// load over 10 is discarded (the lead's rule), and a ratio counts only where A'/A is within 1%. The option adds one
// select per rigid contact row in the solve and nothing else, but B and C take different trajectories.
//   Predicted: R1 (60%) C/B within 0.98-1.02 in every counted row of terrain 4,000, ragdoll pile 200 and box pile
//      10,000, both windows. R2 (50%) every scene and window has at least 2 counted rows of 3 (shared GPU).
//   Outcome (2026-12-08, after the workers' GPU lock cleared at 12:37; load 2.6-4.1 for every row but box pile run 3,
//   whose two rows read 37-63 and are discarded). Counted rows, C/B: terrain early 1.021, 1.008, late 1.038, 1.026;
//   ragdoll pile early 1.002, 0.997, 0.995, late 0.992, 0.987, 0.990; box pile early 1.060, 1.058, late 1.040. R1
//   MISSED (2026-12-08): held for the ragdoll pile only; terrain to 1.038 and the box pile 1.040-1.060. R2 MISSED
//   (2026-12-08): the box pile's late window has 1 counted row (run 2's A'/A 1.889, run 3 over load 10); every other
//   scene and window 2 or 3. Counted B/A (`ccd`) and C/A (`ccd` + the option): terrain early 1.266, 1.249 / 1.293,
//   1.259, late 1.007, 1.036 / 1.045, 1.063; ragdoll pile early 1.114-1.118 / 1.112-1.117, late 1.046-1.050 /
//   1.036-1.039; box pile early 1.071, 1.073 / 1.135, 1.136, late 1.060 / 1.102. B and C take different trajectories;
//   the option's cost at equal state is not isolated.

import os from 'node:os';
import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUNDS, groundHeights, pileLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildPans, COUNTS as PANS, panLayout, worldOptions as panOptions } from '../examples/kinematic-meshes-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLLS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildMassRatio, worldOptions as massOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, COUNTS as SCALE, scaleLayout, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { buildTerrain, COUNTS as TERRAIN, terrainHeights, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const args = process.argv.slice(2);
const only = args.find((a) => a.startsWith('scenes='))?.slice(7).split(',');
const parts = args.filter((a) => !a.startsWith('scenes='));
const want = (p: string) => parts.length === 0 || parts.includes(p);
const load = () => os.loadavg().map((v) => v.toFixed(1)).join(' ');

/** `ccd: null` (off: main's default, and the default as it was on #384's branch) or `ccd: true` (#384's default). */
type Ccd = { ccd: null | true; ccdInertOpenRows?: true };
interface Scene { world: World; before?: (step: number) => void }
const compoundHeights = groundHeights();
const terrainGrid = terrainHeights();

const SCENES: Record<string, (ccd: Ccd) => Promise<Scene>> = {
  'compounds 2,000': async (ccd) => {
    const world = await World.create({ device: gpu, ...compoundOptions(pileLayout(COMPOUNDS.start)), ...ccd });
    buildCompounds(world, COMPOUNDS.start, compoundHeights).fill();
    return { world };
  },
  'terrain 4,000': async (ccd) => {
    const world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(TERRAIN.start)), ...ccd });
    buildTerrain(world, TERRAIN.start, terrainGrid).fill();
    return { world };
  },
  'showcase-scale 20,000': async (ccd) => {
    const world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(SCALE.start)), ...ccd });
    buildScale(world, SCALE.start).fill();
    return { world };
  },
  'kinematic meshes 2,000': async (ccd) => {
    const world = await World.create({ device: gpu, ...panOptions(panLayout(PANS.start)), ...ccd });
    const scene = buildPans(world, PANS.start);
    scene.fill();
    return { world, before: (step) => scene.drive(step) };
  },
  'ragdoll pile 200': async (ccd) => {
    const world = await World.create({ device: gpu, ...(ragdollOptions(ragdollLayout(RAGDOLLS.start)) as WorldOptions), ...ccd });
    buildRagdollPile(world, RAGDOLLS.start);
    return { world };
  },
  'mass ratio 1,000:1': async (ccd) => {
    const world = await World.create({ device: gpu, ...massOptions(), ...ccd });
    buildMassRatio(world, 1000);
    return { world };
  },
  'cloth pile 8 sheets': async (ccd) => {
    const world = await World.create({ device: gpu, ...(clothOptions(CLOTH_START) as WorldOptions), ...ccd });
    buildClothPile(world, CLOTH_START);
    return { world };
  },
  'box pile 10,000': async (ccd) => {
    const [n, layers] = [25, 16];
    const world = await World.create({ device: gpu, maxBodies: n * n * layers + 1, ...ccd });
    world.addBox({ size: [400, 1, 400], position: [0, 0, 0], fixed: true });
    let state = 1;
    const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
    for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const size: Vec3 = [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()];
      const position: Vec3 = [i * 1.2 + 0.2 * rnd(), 1 + k * 0.9, j * 1.2 + 0.2 * rnd()];
      const a = 0.3 * rnd();
      const rotation: Quat = [0, Math.sin(a / 2), 0, Math.cos(a / 2)];
      world.addBox({ size, position, rotation });
    }
    return { world };
  },
};

const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
const stepOne = (s: Scene) => {
  s.before?.(s.world.stepCount + 1);
  s.world.step();
};
/** Step the scenes in lockstep until each has taken `to` steps, waiting for the GPU every 10. */
async function lockstep(scenes: Scene[], to: number) {
  while (scenes[0].world.stepCount < to) {
    for (const s of scenes) stepOne(s);
    if (scenes[0].world.stepCount % 10 === 0) await gpu.queue.onSubmittedWorkDone();
  }
  await gpu.queue.onSubmittedWorkDone();
}
const ROUNDS = 5, BATCHES = 3, PER = 30;
/** Interleaved timed batches; the median ms a step per scene. */
async function timed(scenes: Scene[]): Promise<number[]> {
  const samples: number[][] = scenes.map(() => []);
  for (let r = 0; r < ROUNDS; r++) {
    for (const [k, s] of scenes.entries()) {
      for (let b = 0; b < BATCHES; b++) {
        await gpu.queue.onSubmittedWorkDone();
        const t = performance.now();
        for (let i = 0; i < PER; i++) stepOne(s);
        await gpu.queue.onSubmittedWorkDone();
        samples[k].push((performance.now() - t) / PER);
      }
    }
  }
  return samples.map(median);
}

async function cost() {
  console.log(`\n== cost: A ccd off (null), B ccd: true, A' ccd off; ${ROUNDS} rounds of ${BATCHES} batches of ${PER} steps per World and window; 3 runs`);
  console.log('| scene | run | window | A ms/step | B ms/step | B/A | A\'/A | counts | held A/B/A\' | load |');
  console.log('|---|---|---|---|---|---|---|---|---|---|');
  for (const [name, make] of Object.entries(SCENES)) {
    if (only && !only.some((o) => name.startsWith(o))) continue;
    for (let run = 1; run <= 3; run++) {
      const scenes = [await make({ ccd: null }), await make({ ccd: true }), await make({ ccd: null })];
      try {
        for (const [window, start] of [['early', 30], ['late', 900]] as const) {
          await lockstep(scenes, start);
          const [a, b, a2] = await timed(scenes);
          const held = await Promise.all(scenes.map(async (s) => (await s.world.readContactStorage()).heldSteps ?? 0));
          const aa = a2 / a;
          for (const s of scenes) if (s.world.error) throw s.world.error;
          console.log(`| ${name} | ${run} | ${window} (from step ${start + 1}) | ${a.toFixed(3)} | ${b.toFixed(3)} | ${(b / a).toFixed(3)} | ${aa.toFixed(3)} | ${Math.abs(aa - 1) <= 0.01 ? 'yes' : 'no'} | ${held.join('/')} | ${load()} |`);
        }
      } finally {
        for (const s of scenes) s.world.destroy();
      }
    }
  }
}

async function inert() {
  console.log(`\n== inert: A ccd off, B ccd: true, C ccd: true + ccdInertOpenRows, A' ccd off; ${ROUNDS} rounds of ${BATCHES} batches of ${PER} steps per World and window; 3 runs`);
  console.log('| scene | run | window | A ms/step | B ms/step | C ms/step | B/A | C/A | C/B | A\'/A | counts | held A/B/C/A\' | load (1, 5, 15 min) |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const [name, make] of Object.entries(SCENES)) {
    if (only && !only.some((o) => name.startsWith(o))) continue;
    for (let run = 1; run <= 3; run++) {
      const scenes = [await make({ ccd: null }), await make({ ccd: true }), await make({ ccd: true, ccdInertOpenRows: true }), await make({ ccd: null })];
      try {
        for (const [window, start] of [['early', 30], ['late', 900]] as const) {
          await lockstep(scenes, start);
          const before = os.loadavg()[0];
          const [a, b, c, a2] = await timed(scenes);
          const after = os.loadavg()[0];
          const held = await Promise.all(scenes.map(async (s) => (await s.world.readContactStorage()).heldSteps ?? 0));
          const aa = a2 / a;
          for (const s of scenes) if (s.world.error) throw s.world.error;
          const quiet = before <= 10 && after <= 10;
          console.log(`| ${name} | ${run} | ${window} (from step ${start + 1}) | ${a.toFixed(3)} | ${b.toFixed(3)} | ${c.toFixed(3)} | ${(b / a).toFixed(3)} | ${(c / a).toFixed(3)} | ${(c / b).toFixed(3)} | ${aa.toFixed(3)} | ${!quiet ? 'no (load)' : Math.abs(aa - 1) <= 0.01 ? 'yes' : 'no'} | ${held.join('/')} | ${before.toFixed(1)} → ${after.toFixed(1)}; ${load()} |`);
        }
      } finally {
        for (const s of scenes) s.world.destroy();
      }
    }
  }
}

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

async function lostIn(name: string, steps: number, build: (world: World) => { bodies: Body[]; hf: Heightfield }, options: (ccd: Ccd) => WorldOptions, isLost: (b: Body, hf: Heightfield) => boolean) {
  const counts: number[] = [];
  for (const ccd of [{ ccd: null }, { ccd: true }] as Ccd[]) {
    const world = await World.create(options(ccd));
    try {
      const { bodies, hf } = build(world);
      const lost = new Set<number>();
      for (let step = 1; step <= steps; step++) {
        world.step();
        if (step % 10 === 0) await gpu.queue.onSubmittedWorkDone();
        if (step % 60 === 0 || step === steps) {
          await world.read();
          for (const b of bodies) if (isLost(b, hf)) lost.add(b.index);
        }
      }
      if (world.error) throw world.error;
      counts.push(lost.size);
    } finally {
      world.destroy();
    }
  }
  console.log(`| ${name} | ${steps} | ${counts[0]} | ${counts[1]} |`);
}

async function lost() {
  console.log('\n== lost through the ground, one run each');
  console.log('| pour | steps | lost with ccd off | lost with ccd: true |');
  console.log('|---|---|---|---|');
  const compoundLost = (b: Body, hf: Heightfield) => partPoints(b).some((p) => {
    const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
    return g === null || p[1] < g - 0.2;
  });
  for (const [count, steps] of [[COMPOUNDS.start, 600], [COMPOUNDS.max, 180]] as const) {
    await lostIn(`compounds ${count}`, steps, (world) => {
      const scene = buildCompounds(world, count, compoundHeights);
      scene.fill();
      return { bodies: scene.pile, hf: scene.terrain.heightfield!.heightfield };
    }, (ccd) => ({ device: gpu, ...compoundOptions(pileLayout(count)), ...ccd }), compoundLost);
  }
  await lostIn(`terrain ${TERRAIN.start}`, 600, (world) => {
    const scene = buildTerrain(world, TERRAIN.start, terrainGrid);
    const bodies = scene.fill();
    return { bodies, hf: scene.terrain.heightfield!.heightfield };
  }, (ccd) => ({ device: gpu, ...terrainOptions(terrainLayout(TERRAIN.start)), ...ccd }), (b, hf) => {
    const [x, y, z] = b.position;
    const g = [x, y, z].every(Number.isFinite) ? groundY(hf, x, z) : null;
    return g === null || y < g - 0.1;
  });
}

console.log(`M4 Max, headless Dawn; load average at start ${load()}`);
if (want('lost')) await lost();
if (want('cost')) await cost();
if (parts.includes('inert')) await inert();
console.log(`load average at end ${load()}`);
process.exit(0);
