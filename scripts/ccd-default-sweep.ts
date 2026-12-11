// STE-3760: `ccd` as a default candidate across the shipped scenes: what it changes, how often it runs, and what it
// costs on the GPU. The candidate is `ccd: true` with the opt-ins named by `arm=` (see below) against the default
// (`ccd` off), through the public World API for the example pages and GpuParams3D.ccdMinSpeed (CCD_SWEEP / dt, what
// `ccd: true` means) with the same GpuSolverOptions for the 3D playground's scenes. Nothing is patched and no default
// is changed. Headless Dawn on the M4 Max only: nothing here says anything about an M1 or a GTX 1080. Take the
// workers' GPU lock around `cost` (docs/FINDINGS.md 2026-12-11 "`ccd` as a default").
//
//   node --experimental-transform-types --no-warnings --import ./scripts/use-source.ts scripts/ccd-default-sweep.ts <part> [arm=skip,inert,capsule,dynamic] [only=<name part>,...] [runs=3] [steps=60]
//
// The scene lists are scripts/stick-default-gpu.ts' (copied as they are at this commit: the playground's scenes but
// Custom, the example pages at their start counts with their per-frame work), plus the cooked-props page and the
// 10,000-box pile of scripts/ccd-cost.ts.
// arm: the candidate's opt-ins beside `ccd: true`: skip `ccdSkipQuiet`, inert `ccdInertOpenRows`, capsule
//   `ccdCapsuleTouchingFirst`, dynamic `ccdDynamic`; none: `ccd: true` alone; control: no candidate (`cost` runs the
//   default three times: the session's closing control). Default: skip.
// Parts:
//   census  the candidate alone to step 600 (to=N), its counters read after every step: the steps whose collision ran CCD's
//           kernels (GpuCounters3D.ccdGate over 0; with `skip` only), the first and last such step.
//   scenes  scripts/stick-default-gpu.ts' `scenes` and its verdict rule (default, default again, the candidate; 600
//           steps; WORSE / BETTER / SAME / DIFFERENT-CHAOTIC / DIFFERENT on the rigid bodies).
//   cost    per scene three runners: default, candidate, default again (the A/A), built alike, stepped in lockstep to
//           the window, then each step of the window profiled on the GPU (profileNextStep: the step's passes, first
//           start to last end), in rounds of 10 steps a runner: `steps` (60) a window. Windows: active (from step 31)
//           and settled (from step 601). Per runner the median and the worst step; ratios over the default's; the
//           A/A's (again over default) beside them.

import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUND_COUNTS, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildCrowd, COUNTS as CAPE_COUNTS, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildFlagField, COUNTS as FLAG_COUNTS, worldOptions as flagFieldOptions } from '../examples/flag-field-scene.ts';
import { buildFlagPole, WORLD as FLAG_POLE_WORLD } from '../examples/flag-pole-scene.ts';
import { buildGarmentCrowd, COUNTS as GARMENT_COUNTS, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { JellyPour, POUR, START as JELLY_START, worldOptions as jellyOptions } from '../examples/jelly-pour-scene.ts';
import { buildPans, COUNTS as PAN_COUNTS, panLayout, worldOptions as panOptions } from '../examples/kinematic-meshes-scene.ts';
import { buildParticleSheet, WORLD as SHEET_WORLD } from '../examples/particle-sheet-scene.ts';
import { buildRagdollCloth, START as RAGDOLL_CLOTH_START, worldOptions as ragdollClothOptions } from '../examples/ragdoll-cloth-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLL_COUNTS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildMassRatio, START_RATIO, worldOptions as massRatioOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, COUNTS as SCALE_COUNTS, scaleLayout, STORAGE as SCALE_STORAGE, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { buildTablecloth, COUNTS as TABLE_COUNTS, worldOptions as tableOptions } from '../examples/tablecloth-scene.ts';
import { buildTerrain, COUNTS as TERRAIN_COUNTS, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { gpuParams3D, GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { convexHull, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { CCD_SWEEP } from '../src/lib/world-validation.ts';
import type { StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { buildModels, buildProps, cookModels, DEFAULT_LEVELS, pileLayout as propLayout, worldOptions as propOptions } from '../examples/cooked-props-scene.ts';
import { COUNTS as PROP_COUNTS } from '../examples/compounds-scene.ts';
import { execSync } from 'node:child_process';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
{
  const info = gpu.adapterInfo;
  const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
  console.log(`adapter: ${adapter}`);
  if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
    console.log('STOP: a software adapter');
    process.exit(1);
  }
}
const args = process.argv.slice(2);
const named = (k: string) => args.find((a) => a.startsWith(`${k}=`))?.slice(k.length + 1);
const parts = args.filter((a) => !a.includes('='));
const want = (p: string) => parts.includes(p);
const only = named('only')?.split(',');
const RUNS = Number(named('runs') ?? 3);
const STEPS = Number(named('steps') ?? 60);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const gpuJobs = () => { try { return Math.max(0, Number(execSync("pgrep -f 'node.*(--test|bench|scripts/)' | wc -l").toString().trim()) - 1); } catch { return NaN; } };
const ARM = (named('arm') ?? 'skip').split(',').filter((a) => a && a !== 'none');
for (const a of ARM) if (!['skip', 'inert', 'capsule', 'dynamic', 'control'].includes(a)) throw new Error(`arm: unknown ${a}`);
const solverOption = (on: boolean) => (on ? {
  ...(ARM.includes('skip') ? { ccdSkipQuiet: true } : {}),
  ...(ARM.includes('inert') ? { ccdInertOpenRows: true } : {}),
  ...(ARM.includes('capsule') ? { ccdCapsuleTouchingFirst: true } : {}),
  ...(ARM.includes('dynamic') ? { ccdDynamic: true } : {}),
} : {});
const option = (on: boolean) => (on ? { ccd: true as const, ...solverOption(on) } : {});
console.log(`candidate: ccd: true${ARM.length ? ` + ${ARM.join(', ')}` : ' alone'}`);

type V = number[];
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 3) => f(x * 1000, d);
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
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

// ---- the scene lists (as scripts/cap-hits.ts builds them) ------------------------------------------------------------------

interface Runner {
  solver: GpuSolver3D;
  world?: World;
  /** One frame's step, and whatever the page does with it. */
  step(n: number): void | Promise<void>;
  /** A playground sim's own profile (it times every 30th step itself, which takes the place of profileNextStep's callback). */
  profile?: () => StepProfile | null;
  /** Let readbacks land (a World's counters readback, a sim's adapt). */
  settle(): Promise<void>;
  destroy(): void;
}
type Make = (on: boolean) => Promise<Runner>;
const lists: { name: string; make: Make }[] = [];
const worldRunner = (world: World, step?: (n: number) => void | Promise<void>): Runner => ({
  solver: world.solver, world, step: step ?? (() => { world.step(); }), settle: async () => { await world.read(); }, destroy: () => world.destroy(),
});

for (const scene of allScenes3D) {
  if (scene.name === 'Custom') continue;
  lists.push({
    name: `playground: ${scene.name}`,
    make: async (on) => {
      const opts = scene.options ?? {};
      const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
      const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), ...(on ? { ccdMinSpeed: CCD_SWEEP / ((own ?? {}).dt ?? gpuParams3D().dt) } : {}) };
      const sim = createGpuSim3D(gpu, scene.name, params, undefined, undefined, undefined, solverOption(on));
      return { solver: sim.solver, profile: () => sim.profile, step: () => { Object.assign(sim.params, params); sim.step(); }, settle: async () => { await gpu.queue.onSubmittedWorkDone(); }, destroy: () => sim.destroy() };
    },
  });
}
const page = (name: string, make: Make) => lists.push({ name: `pages: ${name}`, make });
page('basic', async (on) => {
  const rand = random(1);
  const world = await World.create({ device: gpu, maxBodies: 4000, ...option(on) });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  for (let row = 0; row < 12; row++) for (let i = 0; i < 12 - row; i++) world.addBox({ size: [1, 1, 1], position: [i - (11 - row) / 2, 0.5 + row, 0] });
  let link = world.addBox({ size: [1, 1, 1], position: [-8, 12, 0], fixed: true })!;
  for (let k = 1; k <= 8; k++) {
    const next = world.addBox({ size: [0.6, 0.9, 0.6], position: [-8, 12 - k, 0] })!;
    world.addJoint(link, next, { anchorA: [0, -0.5, 0], anchorB: [0, 0.45, 0], breakForce: 150, breakOnPull: true });
    link = next;
  }
  const rocks = [0, 1, 2].map(() => convexHull(Array.from({ length: 36 }, () => (rand() - 0.5) * 1.6))!);
  for (let k = 0; k < 18; k++) world.addHull({ shape: rocks[k % 3], position: [6 + (k % 3) * 1.8, 1 + Math.floor(k / 3) * 1.6, (k % 2) - 0.5] });
  world.readbackEvery = 30;
  // The page's rain left out: bodies added and removed during the run would change the slots compared
  return worldRunner(world);
});
page('compounds', async (on) => {
  const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)), ...option(on) });
  const pour = buildCompounds(world, count);
  while (pour.remaining > 0) pour.fill(1000);
  return worldRunner(world);
});
page('terrain', async (on) => {
  const count = TERRAIN_COUNTS.start, world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(count)), ...option(on) });
  const pour = buildTerrain(world, count);
  while (pour.remaining > 0) pour.fill(8000);
  return worldRunner(world);
});
page('kinematic-meshes', async (on) => {
  const count = PAN_COUNTS.start, world = await World.create({ device: gpu, ...panOptions(panLayout(count)), ...option(on) });
  const pans = buildPans(world, count);
  while (pans.remaining > 0) pans.fill(2500);
  return worldRunner(world);
});
page('showcase-scale', async (on) => {
  const count = SCALE_COUNTS.start, world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(count)), storage: SCALE_STORAGE, ...option(on) });
  const pile = buildScale(world, count);
  while (pile.remaining > 0) pile.fill(25000);
  return worldRunner(world);
});
page('showcase-mass-ratio', async (on) => {
  const world = await World.create({ device: gpu, ...massRatioOptions(), ...option(on) });
  buildMassRatio(world, START_RATIO);
  return worldRunner(world);
});
page('ragdoll-pile', async (on) => {
  const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ...option(on) });
  buildRagdollPile(world, count);
  return worldRunner(world);
});
page('ragdoll-cloth', async (on) => {
  const world = await World.create({ device: gpu, ...ragdollClothOptions(RAGDOLL_CLOTH_START), ...option(on) });
  buildRagdollCloth(world, RAGDOLL_CLOTH_START);
  return worldRunner(world);
});
page('cloth-pile', async (on) => {
  const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START), ...option(on) });
  buildClothPile(world, CLOTH_START);
  return worldRunner(world);
});
page('jelly-pour', async (on) => {
  const world = await World.create({ device: gpu, ...jellyOptions(JELLY_START), ...option(on) });
  const pour = new JellyPour(world, JELLY_START);
  pour.pourWave(0);
  let lastWave = 0;
  return worldRunner(world, async (n) => {
    if (pour.remaining > 0 && (n - 1 - lastWave) * world.dt >= POUR.every) {
      await world.read();
      pour.pourWave(pour.top());
      lastWave = n - 1;
    }
    world.step();
  });
});
page('cape-crowd', async (on) => {
  const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start), ...option(on) });
  const crowd = buildCrowd(world, CAPE_COUNTS.start);
  let time = 0;
  return worldRunner(world, () => { time += world.dt; crowd.frame(time); world.step(); });
});
page('garment-crowd', async (on) => {
  const world = await World.create({ device: gpu, ...garmentOptions(GARMENT_COUNTS.start), ...option(on) });
  const crowd = buildGarmentCrowd(world, GARMENT_COUNTS.start);
  let time = 0;
  return worldRunner(world, () => { time += world.dt; crowd.frame(time); world.step(); });
});
page('flag-field', async (on) => {
  const world = await World.create({ device: gpu, ...flagFieldOptions(FLAG_COUNTS.start), ...option(on) });
  buildFlagField(world, FLAG_COUNTS.start);
  return worldRunner(world);
});
page('tablecloth', async (on) => {
  const world = await World.create({ device: gpu, ...tableOptions(TABLE_COUNTS.start), ...option(on) });
  const table = buildTablecloth(world, TABLE_COUNTS.start);
  let time = 0;
  return worldRunner(world, () => { time += world.dt; table.frame(time, null); world.step(); });
});
page('flag-pole', async (on) => {
  const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD, ...option(on) });
  buildFlagPole(world);
  return worldRunner(world);
});
page('particle-sheet', async (on) => {
  const world = await World.create({ device: gpu, ...SHEET_WORLD, ...option(on) });
  buildParticleSheet(world);
  return worldRunner(world);
});

// Added here (STE-3760): the cooked-props page (its default levels and start count) and scripts/ccd-cost.ts' pile
page('cooked-props', async (on) => {
  const count = PROP_COUNTS.start, models = buildModels();
  const world = await World.create({ device: gpu, ...propOptions(propLayout(count)), ...option(on) });
  world.maxSubsteps = 1;
  const pour = buildProps(world, count, cookModels(models, DEFAULT_LEVELS));
  return worldRunner(world, () => { if (pour.remaining > 0) pour.fill(); world.step(); });
});
lists.push({
  name: 'reference: box pile 10,000',
  make: async (on) => {
    const [n, layers] = [25, 16];
    const world = await World.create({ device: gpu, maxBodies: n * n * layers + 1, ...option(on) });
    world.addBox({ size: [400, 1, 400], position: [0, 0, 0], fixed: true });
    let state = 1;
    const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
    for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const size: [number, number, number] = [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()];
      const position: [number, number, number] = [i * 1.2 + 0.2 * rnd(), 1 + k * 0.9, j * 1.2 + 0.2 * rnd()];
      const a = 0.3 * rnd();
      world.addBox({ size, position, rotation: [0, Math.sin(a / 2), 0, Math.cos(a / 2)] });
    }
    return worldRunner(world);
  },
});
const picked = (name: string) => !only || only.some((o) => name.toLowerCase().includes(o.toLowerCase()));

// ---- scenes (scripts/stick-default-gpu.ts' part, its verdict rule unchanged) ---------------------------------------------

type Snap = { bodies: Float32Array; particles: Float32Array | null };
async function snap(r: Runner): Promise<Snap> {
  await gpu.queue.onSubmittedWorkDone();
  const bodies = new Float32Array(await r.solver.readBodies());
  let particles: Float32Array | null = null;
  if ((r.solver as unknown as { particleCount: number }).particleCount > 0) particles = new Float32Array(await r.solver.readParticles());
  return { bodies, particles };
}
const count = (a: Float32Array) => Math.floor(a.length / BODY_FLOATS);
const moved = (a: Float32Array, b: Float32Array, i: number) => Math.hypot(a[i * BODY_FLOATS] - b[i * BODY_FLOATS], a[i * BODY_FLOATS + 1] - b[i * BODY_FLOATS + 1], a[i * BODY_FLOATS + 2] - b[i * BODY_FLOATS + 2]);
function qrotInv(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const x = -q[0], y = -q[1], z = -q[2], w = q[3], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
type Stats = { dynamic: number; movers10um: number; movers1mm: number; drift: number; ke: number; fastest: number; lost: number };
function stats(s300: Float32Array, s540: Float32Array, s599: Float32Array, s600: Float32Array): Stats {
  const out: Stats = { dynamic: 0, movers10um: 0, movers1mm: 0, drift: 0, ke: 0, fastest: 0, lost: 0 };
  const n = Math.min(count(s300), count(s600));
  for (let i = 0; i < n; i++) {
    const o = i * BODY_FLOATS, m = s600[o + B_SIZE + 3];
    if (!(m > 0)) continue;
    out.dynamic++;
    const p = [s600[o + B_POS], s600[o + B_POS + 1], s600[o + B_POS + 2]];
    if (!p.every(Number.isFinite) || Math.hypot(p[0], p[1], p[2]) > 1000) { out.lost++; continue; }
    if (moved(s600, s599, i) > 1e-5) out.movers10um++;
    if (moved(s600, s540, i) > 1e-3) out.movers1mm++;
    out.drift = Math.max(out.drift, moved(s600, s300, i));
    const v = [s600[o + B_VEL], s600[o + B_VEL + 1], s600[o + B_VEL + 2]];
    const w = qrotInv(s600.subarray(o + B_ROT, o + B_ROT + 4), s600.subarray(o + B_ANGVEL, o + B_ANGVEL + 3));
    const e = 0.5 * m * dot(v, v) + 0.5 * (s600[o + B_MOMENT] * w[0] * w[0] + s600[o + B_MOMENT + 1] * w[1] * w[1] + s600[o + B_MOMENT + 2] * w[2] * w[2]);
    if (Number.isFinite(e)) out.ke += e;
    out.fastest = Math.max(out.fastest, Math.hypot(v[0], v[1], v[2]));
  }
  return out;
}
function apart(a: Float32Array, b: Float32Array): { most: number; median: number } {
  const d: number[] = [];
  const n = Math.min(count(a), count(b));
  for (let i = 0; i < n; i++) {
    if (!(a[i * BODY_FLOATS + B_SIZE + 3] > 0)) continue;
    const x = moved(a, b, i);
    if (Number.isFinite(x)) d.push(x);
  }
  return { most: d.length ? Math.max(...d.slice(0, 100000), ...d.slice(100000, 200000), ...d.slice(200000)) : 0, median: median(d) };
}
if (want('scenes')) {
  const notBuilt: string[] = [];
  for (const { name, make } of lists) {
    if (!picked(name)) continue;
    const runs: { snaps: Snap[]; rigid: Stats; parts: Stats | null }[] = [];
    try {
      for (const on of [false, false, true]) {
        const r = await make(on);
        const snaps: Snap[] = [];
        for (let n = 1; n <= 600; n++) {
          await r.step(n);
          if (n % 10 === 0) await r.settle();
          if (n === 300 || n === 540 || n === 599 || n === 600) snaps.push(await snap(r));
        }
        const [a, b, c, d] = snaps;
        runs.push({ snaps: [a, d], rigid: stats(a.bodies, b.bodies, c.bodies, d.bodies), parts: a.particles && b.particles && c.particles && d.particles ? stats(a.particles, b.particles, c.particles, d.particles) : null });
        r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
    } catch (e) {
      notBuilt.push(`${name}: ${String(e).slice(0, 200)}`);
      continue;
    }
    const line = (s: Stats) => `dynamic ${s.dynamic}, over 10 µm in the last step ${s.movers10um}, over 1 mm over 540-600 ${s.movers1mm}, largest move 300-600 ${mm(s.drift, 2)} mm, KE ${s.ke.toExponential(2)} J, fastest ${f(s.fastest, 4)} m/s, lost ${s.lost}`;
    const [A, A2, B] = runs;
    const ap = (x: typeof A, y: typeof A, k: number) => { const r = apart(x.snaps[k].bodies, y.snaps[k].bodies); const p = x.snaps[k].particles && y.snaps[k].particles ? apart(x.snaps[k].particles!, y.snaps[k].particles!) : null; return `${mm(r.most, 3)} (median ${mm(r.median, 4)})${p ? `, particles ${mm(p.most, 3)} (median ${mm(p.median, 4)})` : ''}`; };
    console.log(`\n### ${name} (${load()}, other jobs ${gpuJobs()})`);
    console.log(`  default:       ${line(A.rigid)}${A.parts ? `\n    particles:   ${line(A.parts)}` : ''}`);
    console.log(`  default again: ${line(A2.rigid)}${A2.parts ? `\n    particles:   ${line(A2.parts)}` : ''}`);
    console.log(`  candidate:     ${line(B.rigid)}${B.parts ? `\n    particles:   ${line(B.parts)}` : ''}`);
    console.log(`  apart, mm, at 300 / 600: default against default again ${ap(A, A2, 0)} / ${ap(A, A2, 1)}; default against the candidate ${ap(A, B, 0)} / ${ap(A, B, 1)}`);
    // The verdict rule of the header, on the rigid bodies
    const worse = (x: Stats, a: Stats, b: Stats) => x.lost > Math.max(a.lost, b.lost) || (x.movers1mm > 1.2 * Math.max(a.movers1mm, b.movers1mm) && x.movers1mm > Math.max(a.movers1mm, b.movers1mm) + 5) || (x.ke > 2 * Math.max(a.ke, b.ke) && x.ke > Math.max(a.ke, b.ke) + 1e-3);
    const better = (x: Stats, a: Stats, b: Stats) => x.lost < Math.min(a.lost, b.lost) || (x.movers1mm < Math.min(a.movers1mm, b.movers1mm) / 1.2 && x.movers1mm < Math.min(a.movers1mm, b.movers1mm) - 5) || (x.ke < Math.min(a.ke, b.ke) / 2 && x.ke < Math.min(a.ke, b.ke) - 1e-3);
    const dAA = apart(A.snaps[1].bodies, A2.snaps[1].bodies).most, dAB = apart(A.snaps[1].bodies, B.snaps[1].bodies).most;
    const w = worse(B.rigid, A.rigid, A2.rigid), b = better(B.rigid, A.rigid, A2.rigid);
    const verdict = w && b ? 'MIXED (worse on one count, better on another)' : w ? 'WORSE' : b ? 'BETTER' : dAB < 1e-4 && dAA < 1e-4 ? 'SAME' : dAB <= 3 * dAA ? 'DIFFERENT-CHAOTIC' : 'DIFFERENT';
    console.log(`  verdict by the header's rule (rigid bodies): ${verdict}`);
  }
  console.log(`\nscenes not built: ${notBuilt.length ? notBuilt.join('; ') : 'none'}`);
}

// ---- census --------------------------------------------------------------------------------------------------------------

if (want('census')) {
  if (!ARM.includes('skip')) throw new Error('census needs arm=skip (the gate is what it counts)');
  const TO = Number(named('to') ?? 600);
  console.log(`| scene | CCD steps of ${TO} | first | last | load |`);
  console.log('|---|---|---|---|---|');
  for (const { name, make } of lists) {
    if (!picked(name)) continue;
    let r: Runner | null = null;
    try {
      r = await make(true);
      const marked: number[] = [];
      for (let n = 1; n <= TO; n++) {
        await r.step(n);
        await gpu.queue.onSubmittedWorkDone();
        const c = await r.solver.readCounters();
        if ((c.ccdGate ?? 0) > 0) marked.push(n);
        if (!r.solver.hasCcd && n > 2) break;
      }
      console.log(`| ${name} | ${r.solver.hasCcd ? marked.length : 'ccd not compiled'} | ${marked[0] ?? '-'} | ${marked.at(-1) ?? '-'} | ${load()} |`);
    } catch (e) {
      console.log(`| ${name} | NOT BUILT: ${String(e).slice(0, 160)} | | | |`);
    } finally {
      r?.destroy();
      await gpu.queue.onSubmittedWorkDone();
    }
  }
}

// ---- cost ----------------------------------------------------------------------------------------------------------------

/** One profiled step: the GPU's time from the step's first pass's start to its last's end. */
async function profiled(r: Runner, n: number): Promise<number> {
  let got: StepProfile | null = null;
  const own = r.profile?.();
  const landed = () => got ?? (r.profile && r.profile() !== own ? r.profile() : null);
  r.solver.profileNextStep((p) => (got = p));
  await r.step(n);
  await gpu.queue.onSubmittedWorkDone();
  for (let k = 0; k < 200 && !landed(); k++) await new Promise((res) => setTimeout(res, 1));
  const p = landed();
  if (!p) throw new Error('no profile');
  return p.total;
}

if (want('cost')) {
  console.log(`cost, M4 Max only (headless Dawn): GPU ms a step, ${STEPS} profiled steps a runner a window in rounds of 10; ${RUNS} run(s)`);
  console.log('| scene | run | window | default median | candidate median | again median | C/A median | A\'/A median | default worst | candidate worst | again worst | C/A worst | A\'/A worst | C/A mean | A\'/A mean | load |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (let run = 1; run <= RUNS; run++) {
    for (const { name, make } of lists) {
      if (!picked(name)) continue;
      let rs: Runner[] = [];
      try {
        rs = [await make(false), await make(!ARM.includes('control')), await make(false)];
        const steps = rs.map(() => 0);
        const lockstep = async (to: number) => {
          while (steps[0] < to) {
            for (const [j, r] of rs.entries()) await r.step(++steps[j]);
            if (steps[0] % 10 === 0) for (const r of rs) await r.settle();
          }
          for (const r of rs) await r.settle();
          await gpu.queue.onSubmittedWorkDone();
        };
        for (const [label, start] of [['active', 30], ['settled', 600]] as const) {
          await lockstep(start);
          const l0 = load();
          const t: number[][] = rs.map(() => []);
          for (let k = 0; k < STEPS / 10; k++) for (const [j, r] of rs.entries()) {
            for (let i = 0; i < 10; i++) t[j].push(await profiled(r, ++steps[j]));
            await r.settle();
          }
          // The mean beside the median: the timestamps tick in 1/15.26 MHz (~0.066 ms) steps here, which a median keeps
          const med = t.map(median), worst = t.map((x) => Math.max(...x)), mean = t.map((x) => x.reduce((a, b) => a + b, 0) / x.length);
          console.log(`| ${name} | ${run} | ${label} (${start + 1}-${start + STEPS}) | ${med.map((x) => f(x, 3)).join(' | ')} | ${f(med[1] / med[0], 3)} | ${f(med[2] / med[0], 3)} | ${worst.map((x) => f(x, 3)).join(' | ')} | ${f(worst[1] / worst[0], 3)} | ${f(worst[2] / worst[0], 3)} | ${f(mean[1] / mean[0], 3)} | ${f(mean[2] / mean[0], 3)} | ${l0} → ${load()}, jobs ${gpuJobs()} |`);
          for (const r of rs) if (r.world?.error) throw r.world.error;
        }
      } catch (e) {
        console.log(`| ${name} | ${run} | NOT MEASURED: ${String(e).slice(0, 160)} | | | | | | | | | | | | | |`);
      } finally {
        for (const r of rs) r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
    }
  }
}

console.log(`end: ${load()}`);
process.exit(0);
