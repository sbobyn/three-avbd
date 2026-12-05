// How often the shipped scenes leave bodies pending at the colour cap, and what those steps cost (STE-3766,
// measurement only; docs/FINDINGS.md 2026-12-05, "The colour cap's protection side"). The solver and the rule are the
// shipped ones; nothing is patched. M4 Max only; nothing here says anything about an M1 or a GTX 1080.
//
// Scenes: every scene of the 3D playground (index.html; src/avbd3d/sim.ts allScenes3D, at its default options, through
// createGpuSim3D with the parameters the page sets: gpuParams3D, z up, the GPU backend's, the scene's own), and the
// example pages that run a World (examples/*.ts, at their start count and URL defaults, built by their scene modules
// as the page does). Not built: see the list printed at the end and FINDINGS.
// Per step, for 600 steps: the cap and the Jones-Plassmann rounds before the step; the step's wall time (submit to
// queue done); then the counters, read raw from the counter buffer (no side effect on the solver): bodies pending
// after the rounds (C_CLASHES), colours counted (C_NUM_COLORS), the colours dispatched serially (the clashing-colour
// mask, C_CLASHING_COLORS: every colour holding a pending body), and whether the step was held. On a step with
// pending bodies, also the bodies (and particles) in the cap's last colour, from the colour words.
// "At the cap": the mask has the cap's last colour and the colours counted reach the cap: a body found no free colour
// under the cap and took the last one. Pending bodies on other steps are the rounds' (their colouring unfinished).
// The counter counts all pending bodies of the step; on a step at the cap some of them may be the rounds'.
// Cadence: one step a "frame", the GPU awaited after each step, so a readback the solver or World starts (every 10
// steps) lands before the next step. The playground steps up to 4 times a frame at 60 Hz (one when a step costs over
// half its dt) and reads back every 10 steps; the World pages step once a frame (twice at 120 Hz) and adapt every 10
// steps. So here a readback lands up to 3 steps sooner than on the playground's fastest frames.
// Step time: the scene's median over steps 11-600 (steps 1-10 include pipeline compilation), against the steps with
// pending bodies (those in steps 1-10 are listed but not compared).
// Interactions driven from here where the page offers them (the step each is taken at is printed): Pour again / Restack
// (compounds, terrain, kinematic meshes: the pile put back where it started, bodies at rest), Drop again (ragdoll pile),
// Fire a heavy ball (showcase scale; three balls at the pile's centre from 30 m out and 20 m up, the page aiming from
// the camera), Pull out supports (showcase mass ratio, the tower nearest the middle), Pull (tablecloth, at the
// page's default speed), Throw a ball (flag pole), and the jelly pour's waves and the basic page's rain as the pages
// make them. A dense-landing reference (colour-clash.ts' pour, not a shipped scene) is run alongside for scale.
//
// Predictions, stated before the first run (2026-12-05):
//   P1 The playground's reference scenes (up to 200 bodies) never leave a body pending at the cap.
//   P2 Of the playground's GPU scenes, 0-3 leave bodies pending at the cap, only in steps 1-10 (before the first
//      readback grows the cap from its start of max(8, joint degree + 4)), in scenes whose colouring needs more than 8
//      colours at once; none later. Wall Smash's ball and the Starry Night pour leave none.
//   P3 The World pages' pours (compounds 2,000, terrain 4,000, kinematic meshes 2,000, showcase scale 20,000, ragdoll
//      pile 200, jelly 256) leave none at the cap: their bodies land a layer at a time and the cap grows ahead of them,
//      as the compound pour did in colour-cap.ts. The cloth and particle pages (cloth pile, flag field, flag pole,
//      particle sheet, cape and garment crowds, tablecloth, ragdolls on cloth, jelly) may leave some in steps 1-10
//      where a sheet's first colouring needs more than 8 colours; none later.
//   P4 Interactions: Pour again on the settled pour (cap at used + 3, rounds at 4): none at the cap; the ball, the
//      pull, the drop again and the throw: none.
//   P5 Where there are steps at the cap after step 10, they cost 2-10 times the scene's median step.
//   P6 The dense-landing reference: pending at the cap on 2-3 steps around 69-70, as in colour-clash.ts' count pass,
//      those steps 5-10 times its median; its cap's last colour holding several hundred bodies.
//
// First run (2026-12-05, every scene, load averages 3.9-6.5 with the 15-minute ones 12-17 from other sessions' work,
// no other GPU test process). Misses: P2 (5 GPU scenes at the cap, not 0-3, and two of them after step 10: Brick Ring
// 110k at steps 14-20, Custom at step 14); P5 (the steps at the cap after step 10 cost 20-32 times the median, not
// 2-10); P6's "several hundred" (52 and 96 bodies in the last colour). P1, P3 (the pours), P4 and the rest of P6 held.
// Not predicted: steps with bodies left pending by the rounds alone after step 10 in five scenes, at 6-44 times the
// median; the mass-ratio showcase at the cap in steps 1-10 (438-799 bodies). The cloth and jelly pages' cap jumps at
// step 2 and after each jelly wave are appendBends / appendTets raising the cap and rounds as constraints are added
// (solver.ts), not clashes. This run had no A/A on timing.
// Second run, predictions before it (2026-12-05): the scenes with pending steps in the first run again, as an A/A of
// the timings (a scene's median step in the two runs) and a repeat of the counts.
//   P7 Steps 1-20 repeat exactly (the same steps pending, the same counts). The later steps left pending by the rounds
//      alone (Brick Ring 28k and 110k, Brick Walls, Ragdolls on Cloth, Jointed Drop) need not: contact order is
//      thread timing, so they may move or change count, but each scene has some.
//   P8 At most half of these scenes' medians agree within 1% between the runs; the ratios of the steps that repeat
//      agree within 20%.
// Second run (2026-12-05, load averages 3.2-4.7): P7 and P8 held. Every listed step repeated with the same counts,
// the rounds' later steps too; 5 of the 12 medians agreed within 1% (docs/FINDINGS.md).
//
// Buckets (STE-3768, 2026-12-05; a count for the tail-pass design, no rule changed): with a second argument
// `buckets`, each pending step after step 10 also prints its clashing colours: bodies in the colour's bucket, the
// pending ones among them, lanes (primalLanes), and the chunks the present fallback runs one after another per
// iteration (ceil(bodies × lanes / 64)), against what a tail pass over the pending bodies alone would run (ceil(pending
// × lanes(pending) / 64)) and the 64-body blocks a scan of the colour's bucket would read. Rigid buckets only (the
// colour starts cover the rigid part); the scenes counted have no particles. Predictions before the run:
//   P9  Brick Ring 28k step 231: one clashing colour of 2,000-8,000 bodies, holding the one pending body.
//   P10 Brick Ring 110k steps 14-20: 9-11 clashing colours of 5,000-15,000 bodies each (4 lanes), 1-41 pending in
//       all, so a tail would run at most 6 chunks per colour and iteration where the present fallback runs 80-240.
//   P11 Ragdolls on Cloth steps 101-110: 1-3 clashing colours of 1,000-5,000 bodies.
//   P12 Dense landing steps 69-70: the 4 and 6 clashing colours hold 2,500-3,328 bodies between them.
//   P13 The present fallback's cost per serial chunk, (step − median) / (serial chunks × iterations), is 3-15 µs in
//       all four scenes.
//   Buckets run (2026-12-05, load averages 5.9-7.6, the 15-minute ones 17-20; one other GPU test process at Brick
//   Ring 28k's start, whose median was 7% off the earlier runs', so its timing does not count). P9 and P12 held. P10
//   missed: the clashing colours held 12-42,731 bodies (2-8 lanes), up to 1,336 chunks each, and steps 15-17 had 3, 2
//   and 1 clashing colours, not 9-11; its tail of at most 6 chunks a colour held (1-2). P11 held on 1-3 colours but
//   missed on their size (1,130-8,787 bodies). P13 missed: 12-22 µs a chunk in Brick Ring 110k, 6.5-7.9 in Ragdolls on
//   Cloth, 3.7-4.4 in the dense landing; Brick Ring 110k's step 17 (one clashing colour of 3 chunks, 24 ms) shows its
//   steps 14-20 cost more than the median for reasons other than the serial chunks.
//
//   node --experimental-transform-types --no-warnings scripts/cap-hits.ts [playground|pages|reference|<scene name>,...] [buckets]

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
import { buildTablecloth, COUNTS as TABLE_COUNTS, PULL, worldOptions as tableOptions } from '../examples/tablecloth-scene.ts';
import { buildTerrain, COUNTS as TERRAIN_COUNTS, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { C_CLASHING_COLORS, C_STEP_HELD } from '../src/avbd3d/gpu/layout.ts';
import { gpuParams3D, type GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, C_NUM_COLORS, COUNTER_WORDS } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { convexHull, type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const STEPS = 600;
const only = (process.argv[2] ?? 'playground,pages,reference').split(',');
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|colour-)' | wc -l").toString().trim()); } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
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

// --- Measuring ---------------------------------------------------------------------------------

type Inner = {
  colorCap: number; colorRounds: number; particleBase: number; particleCount: number; bodyCount: number;
  bodyCapacity: number; primalLanes: [number, number, number]; params: { iterations: number };
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer; colorBuffer: GPUBuffer };
};
interface Runner {
  label: string;
  solver: GpuSolver3D;
  /** One frame's step (and whatever the page does with it). */
  step(n: number): void | Promise<void>;
  /** Interactions: before step `at`, `act`. */
  acts?: { at: number; name: string; act(): void | Promise<void> }[];
  destroy(): void;
}
interface Row { step: number; ms: number; pending: number; colours: number; cap: number; rounds: number; serial: number; atCap: boolean; held: boolean; lastRigid: number; lastParticles: number; buckets?: Awaited<ReturnType<typeof buckets>> }

/** Bodies and particles holding colour `c` (the colour words; static and asleep slots hold none). */
async function inColour(s: Inner, c: number): Promise<[number, number]> {
  const rigid = new Uint32Array(await s.read(s.storage.colorBuffer, Math.max(1, s.bodyCount) * 4));
  let r = 0, p = 0;
  for (const w of rigid) if ((w & 0xff) === c) r++;
  if (s.particleCount > 0) {
    const part = new Uint32Array(await s.read(s.storage.colorBuffer, s.particleCount * 4, s.particleBase * 4));
    for (const w of part) if ((w & 0xff) === c) p++;
  }
  return [r, p];
}
const BUCKETS = process.argv[3] === 'buckets';
const PENDING_BIT = 256; // src/core/gpu-layout.ts PENDING
/** The clashing colours' buckets (rigid part): colour, bodies, pending among them, lanes, chunks, tail chunks, scan blocks. */
async function buckets(s: Inner, mask: number[], cap: number): Promise<{ c: number; bodies: number; pending: number; lanes: number; chunks: number; tail: number; blocks: number }[]> {
  const starts = 2 * s.bodyCapacity, list = starts + 65;
  const w = new Uint32Array(await s.read(s.storage.colorBuffer, (list + s.bodyCount) * 4));
  const lanes = (n: number) => (n >= s.primalLanes[0] ? 1 : n >= s.primalLanes[1] ? 2 : n >= s.primalLanes[2] ? 4 : 8);
  const out = [];
  for (let c = 0; c < cap; c++) {
    if (((mask[c >> 5] >>> (c & 31)) & 1) === 0) continue;
    const lo = w[starts + c], n = w[starts + c + 1] - lo;
    let p = 0;
    for (let k = 0; k < n; k++) if (w[w[list + lo + k]] & PENDING_BIT) p++;
    out.push({ c, bodies: n, pending: p, lanes: lanes(n), chunks: Math.ceil((n * lanes(n)) / 64), tail: Math.ceil((p * lanes(p)) / 64), blocks: Math.ceil(n / 64) });
  }
  return out;
}
const bits = (x: number) => { let n = 0; for (let v = x >>> 0; v; v &= v - 1) n++; return n; };

async function measure(r: Runner): Promise<void> {
  const s = r.solver as unknown as Inner;
  const rows: Row[] = [];
  const acted: string[] = [];
  for (let n = 1; n <= STEPS; n++) {
    for (const a of r.acts ?? []) if (a.at === n) { await a.act(); acted.push(`${a.name} before step ${n}`); }
    const cap = s.colorCap, rounds = s.colorRounds;
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    await r.step(n);
    await gpu.queue.onSubmittedWorkDone();
    const ms = performance.now() - t;
    const c = new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4));
    const held = c[C_STEP_HELD] !== 0;
    const pending = held ? 0 : c[C_CLASHES], colours = held ? 0 : c[C_NUM_COLORS];
    const mask = [c[C_CLASHING_COLORS], c[C_CLASHING_COLORS + 1]];
    const last = cap - 1;
    const lastBit = last < 32 ? (mask[0] >>> last) & 1 : (mask[1] >>> (last - 32)) & 1;
    const atCap = pending > 0 && lastBit === 1 && colours >= cap;
    let lastRigid = 0, lastParticles = 0;
    if (pending > 0) [lastRigid, lastParticles] = await inColour(s, last);
    const b = BUCKETS && pending > 0 && n > 10 && s.particleCount === 0 ? await buckets(s, mask, cap) : undefined;
    rows.push({ step: n, ms, pending, colours, cap, rounds, serial: held ? 0 : bits(mask[0]) + bits(mask[1]), atCap, held, lastRigid, lastParticles, buckets: b });
  }
  const bodies = s.bodyCount, particles = s.particleCount, iterations = s.params.iterations;
  r.destroy();
  const settled = rows.filter((x) => x.step > 10);
  const med = median(settled.map((x) => x.ms));
  const pend = rows.filter((x) => x.pending > 0), cap = rows.filter((x) => x.atCap);
  const late = (xs: Row[]) => xs.filter((x) => x.step > 10);
  const ratio = (xs: Row[]) => (late(xs).length ? `median ${f2(median(late(xs).map((x) => x.ms)) / med)}×, most ${f2(Math.max(...late(xs).map((x) => x.ms)) / med)}×` : '-');
  const most = (xs: Row[]) => xs.reduce((a, x) => (x.pending > a.pending ? x : a), xs[0]);
  const capPath: string[] = [];
  for (let k = 0; k < rows.length; k++) if (k === 0 || rows[k].cap !== rows[k - 1].cap || rows[k].rounds !== rows[k - 1].rounds) capPath.push(`${rows[k].step}:${rows[k].cap}/r${rows[k].rounds}`);
  const coloursSeen = settled.map((x) => x.colours).filter((x) => x > 0);
  const list = pend.slice(0, 12).map((x) => `${x.step}:${x.pending}${x.atCap ? '*' : ''}(${x.colours}/${x.cap},r${x.rounds},${x.serial} serial,last ${x.lastRigid}${particles ? `+${x.lastParticles}p` : ''},${f2(x.ms)} ms)`);
  console.log(`\n### ${r.label}: ${bodies} body slots${particles ? `, ${particles} particles` : ''} (${load()}, other GPU jobs ${gpuJobs()})`);
  if (acted.length) console.log(`interactions: ${acted.join('; ')}`);
  console.log(`steps with pending bodies ${pend.length} (at the cap ${cap.length}; after step 10: ${late(pend).length}, at the cap ${late(cap).length}); most pending ${pend.length ? `${most(pend).pending} at step ${most(pend).step}` : '-'}; most at the cap ${cap.length ? `${most(cap).pending} at step ${most(cap).step}` : '-'}; held steps ${rows.filter((x) => x.held).length}`);
  console.log(`median step ${f2(med)} ms (steps 11-${STEPS}); steps with pending bodies after step 10: ${ratio(pend)}; at the cap: ${ratio(cap)}; colours counted (steps 11-${STEPS}) ${coloursSeen.length ? `${Math.min(...coloursSeen)}-${Math.max(...coloursSeen)}` : '-'}`);
  console.log(`cap path (step:cap/rounds) ${capPath.join(' ')}`);
  if (list.length) console.log(`pending steps (* at the cap; colours/cap, rounds, colours run serially, bodies in the cap's last colour): ${list.join(' ')}${pend.length > list.length ? ' …' : ''}`);
  for (const x of rows) {
    if (!x.buckets) continue;
    const sum = (k: 'bodies' | 'pending' | 'chunks' | 'tail' | 'blocks') => x.buckets!.reduce((a, b) => a + b[k], 0);
    const perChunk = ((x.ms - med) * 1000) / (sum('chunks') * iterations);
    console.log(`  buckets step ${x.step} (${f2(x.ms)} ms, ${iterations} iterations): ${x.buckets.map((b) => `c${b.c} ${b.bodies}b/${b.pending}p ${b.lanes}l ${b.chunks}ch→${b.tail}`).join(', ')}; serial chunks ${sum('chunks')} per iteration, tail ${sum('tail')}, scan blocks ${sum('blocks')}; bodies ${sum('bodies')}, pending ${sum('pending')}; ${f2(perChunk)} µs per serial chunk`);
  }
  for (const a of r.acts ?? []) {
    const after = rows.filter((x) => x.step >= a.at && x.step < a.at + 120);
    console.log(`  ${a.name} (steps ${a.at}-${a.at + 119}): pending steps ${after.filter((x) => x.pending > 0).length}, at the cap ${after.filter((x) => x.atCap).length}, most ${Math.max(0, ...after.map((x) => x.pending))}`);
  }
}

const notBuilt: string[] = [];
async function run(label: string, make: () => Promise<Runner>): Promise<void> {
  if (!only.some((o) => label === o || label.startsWith(o + ':') || label.endsWith(`: ${o}`))) return;
  let r: Runner;
  try { r = await make(); } catch (e) { notBuilt.push(`${label}: ${String(e).slice(0, 160)}`); return; }
  await measure(r);
}

// --- The playground ----------------------------------------------------------------------------

for (const scene of allScenes3D) {
  await run(`playground: ${scene.name}`, async () => {
    const opts = scene.options ?? {};
    const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
    const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
    const sim = createGpuSim3D(gpu, scene.name, params);
    return { label: `playground: ${scene.name}`, solver: sim.solver, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy() };
  });
}

// --- The World pages ---------------------------------------------------------------------------

const worldRunner = (label: string, world: World, extra: Partial<Runner> = {}): Runner => ({
  label, solver: world.solver, step: () => { world.step(); }, destroy: () => world.destroy(), ...extra,
});
const page = (name: string, make: () => Promise<Runner>) => run(`pages: ${name}`, make);

await page('basic', async () => {
  const rand = random(1);
  const world = await World.create({ device: gpu, maxBodies: 4000 });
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
  const rain: ReturnType<World['addSphere']>[] = [];
  // A sphere every 0.15 s (9 steps at 60 Hz), the oldest taken out past 300
  return worldRunner('pages: basic', world, {
    step: (n) => {
      if (n % 9 === 1) {
        rain.push(world.addSphere({ radius: 0.35 + rand() * 0.3, position: [(rand() - 0.5) * 12, 18, (rand() - 0.5) * 6], density: 3 }));
        if (rain.length > 300) rain.shift()?.remove();
      }
      world.step();
    },
  });
});
await page('compounds', async () => {
  const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)) });
  const pour = buildCompounds(world, count);
  while (pour.remaining > 0) pour.fill(1000);
  return worldRunner('pages: compounds', world, { acts: [{ at: 301, name: 'Pour again (restack)', act: () => pour.restack() }] });
});
await page('terrain', async () => {
  const count = TERRAIN_COUNTS.start, world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(count)) });
  const pour = buildTerrain(world, count);
  while (pour.remaining > 0) pour.fill(8000);
  return worldRunner('pages: terrain', world, { acts: [{ at: 301, name: 'Pour again (restack)', act: () => pour.restack() }] });
});
await page('kinematic-meshes', async () => {
  const count = PAN_COUNTS.start, world = await World.create({ device: gpu, ...panOptions(panLayout(count)) });
  const pans = buildPans(world, count);
  while (pans.remaining > 0) pans.fill(2500);
  return worldRunner('pages: kinematic-meshes', world, { acts: [{ at: 301, name: 'Restack', act: () => pans.restack() }] });
});
await page('showcase-scale', async () => {
  const count = SCALE_COUNTS.start, world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(count)), storage: SCALE_STORAGE });
  const pile = buildScale(world, count);
  while (pile.remaining > 0) pile.fill(25000);
  const fire = () => { pile.fire([0, 20, -30], [0, 0, 0]); };
  return worldRunner('pages: showcase-scale', world, { acts: [301, 341, 381].map((at) => ({ at, name: 'Fire a heavy ball', act: fire })) });
});
await page('showcase-mass-ratio', async () => {
  const world = await World.create({ device: gpu, ...massRatioOptions() });
  const scene = buildMassRatio(world, START_RATIO);
  return worldRunner('pages: showcase-mass-ratio', world, { acts: [{ at: 301, name: 'Pull out supports', act: () => { const t = scene.nearest(0, 0); if (t) scene.knock(t); } }] });
});
await page('ragdoll-pile', async () => {
  const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)) });
  const pile = buildRagdollPile(world, count);
  return worldRunner('pages: ragdoll-pile', world, { acts: [{ at: 301, name: 'Drop again', act: () => pile.dropAgain() }] });
});
await page('ragdoll-cloth', async () => {
  const world = await World.create({ device: gpu, ...ragdollClothOptions(RAGDOLL_CLOTH_START) });
  buildRagdollCloth(world, RAGDOLL_CLOTH_START);
  return worldRunner('pages: ragdoll-cloth', world);
});
await page('cloth-pile', async () => {
  const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START) });
  buildClothPile(world, CLOTH_START);
  return worldRunner('pages: cloth-pile', world);
});
await page('jelly-pour', async () => {
  const world = await World.create({ device: gpu, ...jellyOptions(JELLY_START) });
  const pour = new JellyPour(world, JELLY_START);
  pour.pourWave(0);
  let lastWave = 0;
  return worldRunner('pages: jelly-pour', world, {
    step: async (n) => {
      // The page's next wave: POUR.every seconds after the last, placed above the cubes once a read lands
      if (pour.remaining > 0 && (n - 1 - lastWave) * world.dt >= POUR.every) {
        await world.read();
        pour.pourWave(pour.top());
        lastWave = n - 1;
      }
      world.step();
    },
  });
});
await page('cape-crowd', async () => {
  const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start) });
  const crowd = buildCrowd(world, CAPE_COUNTS.start);
  let time = 0;
  return worldRunner('pages: cape-crowd', world, { step: () => { time += world.dt; crowd.frame(time); world.step(); } });
});
await page('garment-crowd', async () => {
  const world = await World.create({ device: gpu, ...garmentOptions(GARMENT_COUNTS.start) });
  const crowd = buildGarmentCrowd(world, GARMENT_COUNTS.start);
  let time = 0;
  return worldRunner('pages: garment-crowd', world, { step: () => { time += world.dt; crowd.frame(time); world.step(); } });
});
await page('flag-field', async () => {
  const world = await World.create({ device: gpu, ...flagFieldOptions(FLAG_COUNTS.start) });
  buildFlagField(world, FLAG_COUNTS.start);
  return worldRunner('pages: flag-field', world);
});
await page('tablecloth', async () => {
  const world = await World.create({ device: gpu, ...tableOptions(TABLE_COUNTS.start) });
  const table = buildTablecloth(world, TABLE_COUNTS.start);
  let time = 0;
  let pull: { start: number; speed: number } | null = null;
  return worldRunner('pages: tablecloth', world, {
    step: () => { time += world.dt; table.frame(time, pull); world.step(); },
    acts: [{ at: 301, name: 'Pull', act: () => { pull = { start: time, speed: PULL.slow }; } }],
  });
});
await page('flag-pole', async () => {
  const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD });
  const pole = buildFlagPole(world);
  return worldRunner('pages: flag-pole', world, { acts: [301, 361].map((at) => ({ at, name: 'Throw a ball', act: () => { pole.throwBall([4, 3, 6], [0, 2.5, 0]); } })) });
});
await page('particle-sheet', async () => {
  const world = await World.create({ device: gpu, ...SHEET_WORLD });
  buildParticleSheet(world);
  return worldRunner('pages: particle-sheet', world);
});

// --- The reference: colour-clash.ts' dense landing ---------------------------------------------

await run('reference: dense landing', async () => {
  const world = await World.create({ device: gpu, maxBodies: 1024 + 2304 + 1, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 6, contacts: 24 } } });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  for (let k = 0; k < 4; k++) for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) world.addBox({ size: [0.3, 0.3, 0.3], position: [(i - 7.5) * 0.302, 0.151 + k * 0.301, (j - 7.5) * 0.302], friction: 0.5 });
  const rand = random(3766);
  const turned = (most: number): Quat => {
    const axis = [rand() - 0.5, rand() - 0.5, rand() - 0.5], a = most * rand(), l = Math.hypot(...axis) || 1, s = Math.sin(a / 2) / l;
    return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
  };
  for (let l = 0; l < 16; l++) for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) {
    const s = () => 0.25 * (0.9 + 0.2 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 5.5) * 0.4, 7.4 + l * 0.4, (j - 5.5) * 0.4], rotation: turned(0.3), friction: 0.5 });
  }
  return worldRunner('reference: dense landing', world);
});

console.log(`\nnot built: ${notBuilt.length ? notBuilt.join('; ') : 'none'}`);
