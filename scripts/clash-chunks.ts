// What the chunk fallback for clashing colours (GpuSolverOptions.clashFallback 'chunks', STE-3768,
// src/avbd3d/gpu/wgsl-clash-chunks.ts) gains at the steps that leave bodies pending, and what it costs at the others.
// M4 Max only; nothing here says anything about an M1 or a GTX 1080.
//
// Per scene, three solvers built the same way and stepped in lockstep: `off` (the option absent: the present
// fallback), `on` (the option) and `aa` (absent again: the A/A). Each step, each is timed alone (queue idle, submit
// to queue done), in an order that rotates every step; after each step the GPU is awaited and the counters read raw
// (no side effect), so every solver's own readbacks land at the same steps. The three are bit-identical by
// construction (tests-gpu/clash-chunks*.gpu.test.ts); the body words are compared at the end here too.
// Per step: a pending step is one whose counters show a body pending (C_CLASHES) or a clashing colour.
// Ratios: a step's time over its solver's median over steps 11-N (steps 1-10 include pipeline compilation); the
// gain at a step is off's time over on's. The A/A: aa's median over off's. A scene's timing counts only when its A/A
// is within 1% (2026-12-05, lead ruling on STE-3768: timing with the A/A off by more than 1% does not count).
//
//   node --experimental-transform-types --no-warnings scripts/clash-chunks.ts [gain|cost|<scene>,...]
//
// Predictions (bound 10: the design note's section 4 table, stated before the first run, 2026-12-05; step over the
// scene's median step, off ("now") and on ("chunk version")):
//   G1 Brick Ring 28k, step 231: now 7.2×, chunk version 1.0-1.15×.
//   G2 Brick Ring 110k, steps 263-482: now 8-44×, chunk version 1.0-1.7×.
//   G3 Brick Ring 110k, steps 14-20: now 20-32×, chunk version 2.5-3.5×.
//   G4 Ragdolls on Cloth, steps 101-110: now 12×, chunk version 1.0-1.1×.
//   G5 The dense landing (scripts/colour-clash.ts' pour), steps 69-70: now 4.7-5.8×, chunk version 2.1-2.6×.
//   G6 The mass-ratio showcase's steps 1-10 gain little (on within 20% of off at each pending step).
//   G7 The steps with pending bodies are the same steps, with the same counts, in off and on (bit-identical runs).
// Bound 5 (cost when nothing is pending; stated in the design note): on's median within the 1% A/A of off's on Brick
// Walls 27k, Box Pile 32k, compounds 2,000 and the cape crowd.
// A missed prediction is recorded as missed; the option being slower than the present fallback on a pending step
// outside the A/A would block the merge (lead ruling).
//
// First run (2026-12-05, added after it; stopped during Ragdolls on Cloth; load averages 15-53, other sessions' GPU
// jobs 0-6). Brick Ring 28k: the option's median over steps 11-300 was 1.0169 of off's, the A/A 1.0049: colorScatter
// walked every body's neighbours each step to find the dirty ones. Changed before the second run (commit after
// 695d21e): only a pending body walks its neighbours, marking its own chunk and theirs (the same dirty chunks; the
// tests rerun). Its figures are superseded and not used; they showed step 231 at 6.60× off and 1.50× on, and Brick
// Ring 110k (A/A 0.9870, not counted) steps 14-20 at 2.29-28.2× off and 2.09-4.50× on.
//
// Results (2026-12-05, added after the runs; docs/FINDINGS.md 'The chunk fallback'): G1, G3, G6 missed; G2 and G4
// missed at the top of the range, medians met; G5 does not count (A/A 0.9867); G7 met. Bound 5 MISSED on Box Pile 32k
// (on/off 1.0245 with A/A 1.0041, and 1.0275 with A/A 1.0044 in a repeat). No pending step was slower with the option.
//
// Second build (2026-12-05, written before any run of it; lead ruling: one attempt at making the variant run an
// ordinary colour as fast as the default). Diagnosis (scratch pipeline swaps into an off solver, Box Pile 32k, nothing
// pending; the predictions were written first): the variant's third inlined primalColor call site costs ordinary
// colours 1.6-2.3%, its 516 B of workgroup lists 0.7-0.9%, a bitmap load reachable but untaken nothing. The design:
// the dirty-chunk path calls primalColor (particleColor) from one site in one loop, as the default's serial loop does,
// so the module has the default's two call sites; it keeps its per-chunk flag and chunk count in the default's own
// serialColor and serialThreads, so it adds no workgroup memory; the clean workgroups run their one chunk through the
// same loop. Workgroup 0 now walks every chunk of a clashing colour (a bitmap test and a uniform load each) instead of
// compacting 64 at a time. Predictions:
//   Bound 5 (same four scenes, two runs each): on/off within 0.995-1.007 on each, all within the A/A's 1%.
//   Whole-run on/off of Ragdolls on Cloth and the mass ratio (2.68% and 2.57% in the first build): at most 1.01.
//   Bound 10: each focus summary's on-ratio within +0.3 of the first build's (Brick Ring 28k step 231 at most 1.7x;
//   Brick Ring 110k steps 263-482 median at most 1.35x, steps 14-20 median at most 2.9x; Ragdolls on Cloth median at
//   most 1.35x; the dense landing at most 2.6x), so gains at least 0.8 of the first build's; no pending step slower.
//
// Second build's results (2026-12-05, added after the runs; docs/FINDINGS.md 'The chunk fallback, second build'): bound
// 5 MISSED on Box Pile 32k again (1.0235 with A/A 1.0041, 1.0256 with A/A 1.0016); Brick Walls, compounds (settled) and
// the cape crowd met. Whole-run at most 1.01: missed. Bound 10: on-ratios within the predictions except the dense
// landing (2.85x); Ragdolls on Cloth's gain 8.46 just under 0.8 of 10.68 (missed).

import { buildCompounds, COUNTS as COMPOUND_COUNTS, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildCrowd, COUNTS as CAPE_COUNTS, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildMassRatio, START_RATIO, worldOptions as massRatioOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { C_CLASHING_COLORS } from '../src/avbd3d/gpu/layout.ts';
import { gpuParams3D, type GpuSolver3D, type GpuSolverOptions, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, COUNTER_WORDS } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { type Quat, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const only = (process.argv[2] ?? 'gain,cost').split(',');
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|colour-|cap-hits)' | wc -l").toString().trim()); } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const CHUNKS: GpuSolverOptions = { clashFallback: 'chunks' };

type Inner = { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer } };
interface Runner { solver: GpuSolver3D; step(): void; destroy(): void }
interface Scene { name: string; steps: number; make(options: GpuSolverOptions): Promise<Runner>; focus: [number, number][] }

async function counters(s: GpuSolver3D): Promise<Uint32Array> {
  const i = s as unknown as Inner;
  return new Uint32Array(await i.read(i.storage.counterBuffer, COUNTER_WORDS * 4));
}

async function measure(scene: Scene): Promise<void> {
  const runners = [await scene.make({}), await scene.make(CHUNKS), await scene.make({})];
  const ms: number[][] = [[], [], []];
  const pending: { step: number; clashes: number[]; colours: number[] }[] = [];
  console.log(`\n### ${scene.name}: ${runners[0].solver.bodyCount} body slots, ${scene.steps} steps (${load()}, other GPU jobs ${gpuJobs()})`);
  for (let n = 1; n <= scene.steps; n++) {
    for (let k = 0; k < 3; k++) {
      const r = (n + k) % 3;
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      runners[r].step();
      await gpu.queue.onSubmittedWorkDone();
      ms[r][n - 1] = performance.now() - t;
    }
    await new Promise((r) => setTimeout(r, 0));
    const c = await Promise.all(runners.map((x) => counters(x.solver)));
    const clashes = c.map((w) => w[C_CLASHES]);
    const colours = c.map((w) => { let b = 0; for (let v = w[C_CLASHING_COLORS] >>> 0; v; v &= v - 1) b++; for (let v = w[C_CLASHING_COLORS + 1] >>> 0; v; v &= v - 1) b++; return b; });
    if (clashes.some((x) => x > 0) || colours.some((x) => x > 0)) pending.push({ step: n, clashes, colours });
  }
  const bodies = await Promise.all(runners.map(async (r) => new Uint32Array((await r.solver.readBodies()).buffer)));
  const same = bodies[1].every((w, i) => w === bodies[0][i]) && bodies[2].every((w, i) => w === bodies[0][i]);
  runners.forEach((r) => r.destroy());
  const med = ms.map((v) => median(v.slice(10)));
  const aa = med[2] / med[0];
  const counts = (aa > 0.99 && aa < 1.01) ? 'counts' : 'DOES NOT COUNT (A/A off by more than 1%)';
  console.log(`medians (steps 11-${scene.steps}) off ${f2(med[0])} ms, on ${f2(med[1])} ms (on/off ${(med[1] / med[0]).toFixed(4)}), aa ${f2(med[2])} ms; A/A ${aa.toFixed(4)}: timing ${counts}; body words at the end ${same ? 'identical in all three' : 'DIFFER'}`);
  const agree = pending.every((p) => p.clashes[0] === p.clashes[1] && p.clashes[0] === p.clashes[2] && p.colours[0] === p.colours[1] && p.colours[0] === p.colours[2]);
  console.log(`steps with pending bodies or a clashing colour: ${pending.length} (${agree ? 'the same steps and counts in all three' : 'COUNTS DIFFER'}): ${pending.slice(0, 40).map((p) => `${p.step}:${p.clashes[0]}/${p.colours[0]}c`).join(' ')}${pending.length > 40 ? ' …' : ''}`);
  const row = (n: number) => `${n}: off ${f2(ms[0][n - 1])} ms (${f2(ms[0][n - 1] / med[0])}×), on ${f2(ms[1][n - 1])} ms (${f2(ms[1][n - 1] / med[1])}×), aa ${f2(ms[2][n - 1] / med[2])}×; gain ${f2(ms[0][n - 1] / ms[1][n - 1])}`;
  for (const [a, b] of scene.focus) {
    const steps = pending.filter((p) => p.step >= a && p.step <= b).map((p) => p.step);
    console.log(`  focus steps ${a}-${b}: ${steps.length} pending${steps.length ? '' : ' (none)'}`);
    for (const n of steps.slice(0, 30)) console.log(`    ${row(n)}`);
    if (steps.length > 30) console.log('    …');
    if (steps.length) {
      const offR = steps.map((n) => ms[0][n - 1] / med[0]), onR = steps.map((n) => ms[1][n - 1] / med[1]), gain = steps.map((n) => ms[0][n - 1] / ms[1][n - 1]);
      console.log(`    summary: off ${f2(Math.min(...offR))}-${f2(Math.max(...offR))}× (median ${f2(median(offR))}), on ${f2(Math.min(...onR))}-${f2(Math.max(...onR))}× (median ${f2(median(onR))}), gain ${f2(Math.min(...gain))}-${f2(Math.max(...gain))} (median ${f2(median(gain))})`);
    }
  }
  const late = pending.filter((p) => p.step > 10 && !scene.focus.some(([a, b]) => p.step >= a && p.step <= b)).map((p) => p.step);
  if (late.length) console.log(`  other pending steps after step 10: ${late.slice(0, 20).map(row).join('; ')}${late.length > 20 ? ' …' : ''}`);
  const slower = pending.filter((p) => ms[1][p.step - 1] > ms[0][p.step - 1] * Math.max(1.01, ms[2][p.step - 1] / ms[0][p.step - 1], ms[0][p.step - 1] / ms[2][p.step - 1]));
  console.log(`  pending steps where on is slower than off beyond that step's A/A spread: ${slower.length ? slower.map((p) => row(p.step)).join('; ') : 'none'}`);
}

// --- Scenes ------------------------------------------------------------------------------------

function playground(name: string, steps: number, focus: [number, number][]): Scene {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`no playground scene ${name}`);
  const opts = scene.options ?? {};
  const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  return {
    name: `playground: ${name}`, steps, focus,
    make: async (options) => {
      const sim = createGpuSim3D(gpu, scene.name, params, undefined, undefined, undefined, options);
      return { solver: sim.solver, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy() };
    },
  };
}
const worldScene = (name: string, steps: number, focus: [number, number][], make: (extra: Partial<WorldOptions>) => Promise<{ world: World; step: () => void }>): Scene => ({
  name, steps, focus,
  make: async (options) => {
    const { world, step } = await make(options.clashFallback ? { clashFallback: options.clashFallback } : {});
    return { solver: world.solver, step, destroy: () => world.destroy() };
  },
});

const random = (seed: number) => {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};
const axisAngle = (axis: number[], a: number): Quat => {
  const l = Math.hypot(axis[0], axis[1], axis[2]) || 1, s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};
/** scripts/colour-clash.ts' pour: a resting block of 1,024 boxes and 2,304 boxes falling onto it together. */
async function pour(extra: Partial<WorldOptions>) {
  const world = await World.create({ device: gpu, maxBodies: 1024 + 2304 + 1, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 6, contacts: 24 } }, ...extra });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  for (let k = 0; k < 4; k++) for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) {
    world.addBox({ size: [0.3, 0.3, 0.3], position: [(i - 7.5) * 0.302, 0.151 + k * 0.301, (j - 7.5) * 0.302], friction: 0.5 });
  }
  const rand = random(3766);
  for (let l = 0; l < 16; l++) for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) {
    const s = () => 0.25 * (0.9 + 0.2 * rand());
    const turn = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], 0.3 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 5.5) * 0.4, 7.4 + l * 0.4, (j - 5.5) * 0.4], rotation: turn, friction: 0.5 });
  }
  return { world, step: () => world.step() };
}

const gain: Scene[] = [
  playground('Brick Ring (28k)', 300, [[231, 231]]),
  playground('Brick Ring (110k)', 500, [[14, 20], [263, 482]]),
  playground('Ragdolls on Cloth (24k)', 200, [[101, 110]]),
  worldScene('dense landing (colour-clash pour)', 120, [[69, 70]], pour),
  worldScene('pages: showcase-mass-ratio', 60, [[1, 10]], async (extra) => {
    const world = await World.create({ device: gpu, ...massRatioOptions(), ...extra });
    buildMassRatio(world, START_RATIO);
    return { world, step: () => world.step() };
  }),
];
const cost: Scene[] = [
  playground('Brick Walls (27k)', 400, []),
  playground('Box Pile (32k)', 400, []),
  worldScene('pages: compounds 2,000', 400, [], async (extra) => {
    const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)), ...extra });
    const p = buildCompounds(world, count);
    while (p.remaining > 0) p.fill(1000);
    return { world, step: () => world.step() };
  }),
  worldScene('pages: cape crowd', 400, [], async (extra) => {
    const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start), ...extra });
    const crowd = buildCrowd(world, CAPE_COUNTS.start);
    let time = 0;
    return { world, step: () => { time += world.dt; crowd.frame(time); world.step(); } };
  }),
];

const pick = (list: Scene[], group: string) => list.filter((s) => only.includes(group) || only.some((o) => s.name.includes(o)));
for (const scene of [...pick(gain, 'gain'), ...pick(cost, 'cost')]) await measure(scene);
