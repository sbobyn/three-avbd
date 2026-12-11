// STE-3332: `sleep: 'auto'` (the candidate for a sleeping default) against no sleep, on every shipped example page's World
// and on the reference scenes loaded into a World (src/avbd3d/ref/scenes.ts through specFromSolver3D and World.load).
// Measurement only: nothing is patched and no default is changed. Headless Dawn on the M4 Max only: nothing here says
// anything about an M1 or a GTX 1080, and every timing is the M4 Max's under the load printed beside it.
//
//   node --experimental-transform-types --no-warnings scripts/sleep-default.ts [scenes] [cost] [only=<name part>,...] [steps=1200] [runs=5]
//
// The criteria (docs/FINDINGS.md 2026-12-11 "sleep: 'auto'", written before the first run of this file):
//   (a) nothing throws: every World is made, built and stepped with `sleep: 'auto'` as without sleep.
//   (b) cost: per scene three Worlds stepped in lockstep, A no sleep, B 'auto', A' no sleep again (the A/A control);
//       every step timed alone (the queue drained after it), so a wake's steps are among them. Median and worst step
//       per World over the timed window; B/A against A'/A. Target: B/A within the A/A band, at most 2% where A'/A
//       is within 2%; B's worst step no slower than A's worst (the same allowance), or the excess stated.
//   (c) behaviour: no body asleep deeper than the stated depth past the contact margin (the deepest parked contact's
//       C0, which is what the sleep rule tests); none asleep with no contact or joint (in mid-air) or on a moving
//       fixed body; the dynamic bodies' mean and top heights against no sleep within the A/A difference plus the
//       sleep rule's allowance; Worlds where nothing can sleep (particles only) bit-identical to no sleep where no
//       sleep repeats itself to the bit (A against A').
//   (d) events, save/restore and pose playback: covered by tests (tests-gpu/sleep-auto.gpu.test.ts and the gate with
//       the default flipped), not here.
//
// scenes: per scene A, A' and B to `steps` (default 1,200) in lockstep, reading every 10 steps as a page's frame loop
//   does (the World's own readbacks land). At the end: bit-identity of body and particle records, the largest and
//   median pose differences, the dynamic bodies' mean and top heights, B's sleep counts and the three checks of (c).
// cost: lockstep A, B, A' to step 30, then `steps` steps each timed alone in rotation, the whole `runs` times (fresh
//   Worlds each run). The row is per run; a scene's verdict reads the runs whose A'/A median is within 2%.

import { execSync } from 'node:child_process';
import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUND_COUNTS, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildCrowd, COUNTS as CAPE_COUNTS, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildFlagField, COUNTS as FLAG_COUNTS, worldOptions as flagFieldOptions } from '../examples/flag-field-scene.ts';
import { buildFlagPole, WORLD as FLAG_POLE_WORLD } from '../examples/flag-pole-scene.ts';
import { buildGarmentCrowd, COUNTS as GARMENT_COUNTS, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { JellyPour, POUR, START as JELLY_START, worldOptions as jellyOptions } from '../examples/jelly-pour-scene.ts';
import { buildPans, COUNTS as PAN_COUNTS, panLayout, worldOptions as panOptions } from '../examples/kinematic-meshes-scene.ts';
import { buildNedoBeams, START as BEAMS_START, worldOptions as beamsOptions } from '../examples/nedo-beams-scene.ts';
import { buildNedoSheets, START as SHEETS_START, turnSpheres as turnSheetSpheres, worldOptions as sheetsOptions } from '../examples/nedo-sheets-scene.ts';
import { NedoSquishy, START as SQUISHY_START, worldOptions as squishyOptions } from '../examples/nedo-squishy-scene.ts';
import { buildNedoTwist, START as TWIST_START, worldOptions as twistOptions } from '../examples/nedo-twist-scene.ts';
import { buildBall as buildNwsBall, worldOptions as nwsBallOptions } from '../examples/nedo-web-sim-ball-scene.ts';
import { buildCloth as buildNwsCloth, worldOptions as nwsClothOptions } from '../examples/nedo-web-sim-cloth-scene.ts';
import { buildParticleSheet, WORLD as SHEET_WORLD } from '../examples/particle-sheet-scene.ts';
import { buildRagdollCloth, START as RAGDOLL_CLOTH_START, worldOptions as ragdollClothOptions } from '../examples/ragdoll-cloth-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLL_COUNTS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildRopeField, COUNTS as ROPE_COUNTS, worldOptions as ropeOptions } from '../examples/rope-field-scene.ts';
import { buildSelfContact, START as CONTACT_START, START_MODE as CONTACT_MODE, START_RATE as CONTACT_RATE, turnSpheres as turnContactSpheres, worldOptions as contactOptions } from '../examples/self-contact-scene.ts';
import { buildMassRatio, START_RATIO, worldOptions as massRatioOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, COUNTS as SCALE_COUNTS, scaleLayout, STORAGE as SCALE_STORAGE, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { buildTablecloth, COUNTS as TABLE_COUNTS, worldOptions as tableOptions } from '../examples/tablecloth-scene.ts';
import { buildTerrain, COUNTS as TERRAIN_COUNTS, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { bodyLifecycle } from '../examples/body-lifecycle.ts';
import { bodyPool } from '../examples/body-pool.ts';
import { B_POS, B_SIZE, B_VEL, BODY_FLOATS, CONTACT_WORDS, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { H_PARK_C, H_PARK_M, H_PM_CAP, H_STORE } from '../src/avbd3d/gpu/sleeping.ts';
import type { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { AnalyticField } from '../src/avbd3d/ref/sdf/shapes.ts';
import { scenes as refScenes } from '../src/avbd3d/ref/scenes.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import { convexHull, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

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
const want = (p: string) => parts.length === 0 || parts.includes(p);
const only = named('only')?.split(',');
const STEPS = Number(named('steps') ?? 1200);
// same=1: the Worlds without sleep take the dispatch a sleeping World defaults to (directPrimal and directDual, unless
// the page sets them), so B against A is the sleep stage alone (bit-identical dispatch paths; docs/API.md dispatch)
if (named('same') === '1') {
  const create = World.create.bind(World);
  (World as unknown as { create: typeof World.create }).create = (o) => create(o.sleep === undefined ? { ...o, dispatch: { directPrimal: true, directDual: true, ...o.dispatch } } : o);
}
const RUNS = Number(named('runs') ?? 5);
// The load average and the GPU's utilization (ioreg; the quiet lock does not see the desktop's or other users' GPU work)
const load = () => {
  let out = 'load unavailable';
  try { out = execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { /* unavailable */ }
  try { out += `, GPU ${execSync('ioreg -r -d 1 -w 0 -c AGXAccelerator').toString().match(/"Device Utilization %"=(\d+)/)?.[1] ?? '?'}%`; } catch { /* unavailable */ }
  return out;
};
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const random = (seed: number) => {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
};

type Sleep = WorldOptions['sleep'];
interface Runner {
  world: World;
  step(n: number): void | Promise<void>;
  destroy(): void;
}
type Make = (sleep: Sleep) => Promise<Runner>;
const lists: { name: string; make: Make }[] = [];
const runner = (world: World, step?: (n: number) => void | Promise<void>): Runner => ({ world, step: step ?? (() => { world.step(); }), destroy: () => world.destroy() });
const page = (name: string, make: Make) => lists.push({ name: `pages: ${name}`, make });
const S = (sleep: Sleep) => (sleep === undefined ? {} : { sleep });

// ---- the shipped pages (as scripts/stick-default-gpu.ts builds them, and the pages it leaves out) ---------------------
page('basic', async (sleep) => {
  const rand = random(1);
  const world = await World.create({ device: gpu, maxBodies: 4000, ...S(sleep) });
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
  // The page's rain left out: bodies added and removed during the run would change the slots compared
  return runner(world);
});
page('compounds', async (sleep) => {
  const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)), ...S(sleep) });
  const pour = buildCompounds(world, count);
  while (pour.remaining > 0) pour.fill(1000);
  return runner(world);
});
page('terrain', async (sleep) => {
  const count = TERRAIN_COUNTS.start, world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(count)), ...S(sleep) });
  const pour = buildTerrain(world, count);
  while (pour.remaining > 0) pour.fill(8000);
  return runner(world);
});
page('kinematic-meshes', async (sleep) => {
  const count = PAN_COUNTS.start, world = await World.create({ device: gpu, ...panOptions(panLayout(count)), ...S(sleep) });
  const pans = buildPans(world, count);
  while (pans.remaining > 0) pans.fill(2500);
  return runner(world, (n) => { pans.drive(n); world.step(); });
});
page('showcase-scale', async (sleep) => {
  const count = SCALE_COUNTS.start, world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(count)), storage: SCALE_STORAGE, ...S(sleep) });
  const pile = buildScale(world, count);
  while (pile.remaining > 0) pile.fill(25000);
  return runner(world);
});
page('showcase-mass-ratio', async (sleep) => {
  const world = await World.create({ device: gpu, ...massRatioOptions(), ...S(sleep) });
  buildMassRatio(world, START_RATIO);
  return runner(world);
});
page('ragdoll-pile', async (sleep) => {
  const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ...S(sleep) });
  buildRagdollPile(world, count);
  return runner(world);
});
page('ragdoll-cloth', async (sleep) => {
  const world = await World.create({ device: gpu, ...ragdollClothOptions(RAGDOLL_CLOTH_START), ...S(sleep) });
  buildRagdollCloth(world, RAGDOLL_CLOTH_START);
  return runner(world);
});
page('cloth-pile', async (sleep) => {
  const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START), ...S(sleep) });
  buildClothPile(world, CLOTH_START);
  return runner(world);
});
page('jelly-pour', async (sleep) => {
  const world = await World.create({ device: gpu, ...jellyOptions(JELLY_START), ...S(sleep) });
  const pour = new JellyPour(world, JELLY_START);
  pour.pourWave(0);
  let lastWave = 0;
  return runner(world, async (n) => {
    if (pour.remaining > 0 && (n - 1 - lastWave) * world.dt >= POUR.every) {
      await world.read();
      pour.pourWave(pour.top());
      lastWave = n - 1;
    }
    world.step();
  });
});
page('cape-crowd', async (sleep) => {
  const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start), ...S(sleep) });
  const crowd = buildCrowd(world, CAPE_COUNTS.start);
  let time = 0;
  return runner(world, () => { time += world.dt; crowd.frame(time); world.step(); });
});
page('garment-crowd', async (sleep) => {
  const world = await World.create({ device: gpu, ...garmentOptions(GARMENT_COUNTS.start), ...S(sleep) });
  const crowd = buildGarmentCrowd(world, GARMENT_COUNTS.start);
  let time = 0;
  return runner(world, () => { time += world.dt; crowd.frame(time); world.step(); });
});
page('flag-field', async (sleep) => {
  const world = await World.create({ device: gpu, ...flagFieldOptions(FLAG_COUNTS.start), ...S(sleep) });
  buildFlagField(world, FLAG_COUNTS.start);
  return runner(world);
});
page('tablecloth', async (sleep) => {
  const world = await World.create({ device: gpu, ...tableOptions(TABLE_COUNTS.start), ...S(sleep) });
  const table = buildTablecloth(world, TABLE_COUNTS.start);
  let time = 0;
  return runner(world, () => { time += world.dt; table.frame(time, null); world.step(); });
});
page('flag-pole', async (sleep) => {
  const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD, ...S(sleep) });
  const scene = buildFlagPole(world);
  let time = 0;
  return runner(world, () => { time += world.dt; scene.frame(time); world.step(); });
});
page('particle-sheet', async (sleep) => {
  const world = await World.create({ device: gpu, ...SHEET_WORLD, ...S(sleep) });
  const scene = buildParticleSheet(world);
  let time = 0;
  return runner(world, () => { time += world.dt; scene.frame(time); world.step(); });
});
page('rope-field', async (sleep) => {
  const world = await World.create({ device: gpu, ...ropeOptions(ROPE_COUNTS.start), ...S(sleep) });
  const field = buildRopeField(world, ROPE_COUNTS.start);
  return runner(world, () => { field.advance(world.dt); world.step(); });
});
page('self-contact', async (sleep) => {
  const world = await World.create({ device: gpu, ...contactOptions(CONTACT_START, CONTACT_RATE), ...S(sleep) });
  const scene = buildSelfContact(world, CONTACT_START, CONTACT_MODE);
  return runner(world, (n) => { turnContactSpheres(scene, n * world.dt); world.step(); });
});
page('nedo-sheets', async (sleep) => {
  const world = await World.create({ device: gpu, ...sheetsOptions(SHEETS_START), ...S(sleep) });
  const scene = buildNedoSheets(world, SHEETS_START);
  return runner(world, (n) => { turnSheetSpheres(scene, n * world.dt); world.step(); });
});
page('nedo-twist', async (sleep) => {
  const world = await World.create({ device: gpu, ...twistOptions(TWIST_START), ...S(sleep) });
  const scene = buildNedoTwist(world, TWIST_START);
  return runner(world, (n) => { scene.frame(n * world.dt); world.step(); });
});
page('nedo-beams', async (sleep) => {
  const world = await World.create({ device: gpu, ...beamsOptions(BEAMS_START), ...S(sleep) });
  buildNedoBeams(world, BEAMS_START);
  return runner(world);
});
page('nedo-squishy', async (sleep) => {
  const world = await World.create({ device: gpu, ...squishyOptions(SQUISHY_START), ...S(sleep) });
  new NedoSquishy(world, SQUISHY_START);
  return runner(world);
});
page('nedo-web-sim ball', async (sleep) => {
  const world = await World.create({ device: gpu, ...nwsBallOptions(), ...S(sleep) });
  buildNwsBall(world);
  return runner(world);
});
page('nedo-web-sim cloth', async (sleep) => {
  const world = await World.create({ device: gpu, ...nwsClothOptions(), ...S(sleep) });
  buildNwsCloth(world);
  return runner(world);
});
page('sdf (analytic fields; the SDF pages bake theirs in the browser)', async (sleep) => {
  const world = await World.create({ device: gpu, maxBodies: 16, iterations: 12, ...S(sleep) });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2, 3].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [0.1 * i, 0.4 + 0.6 * i, 0] })!);
  for (let i = 0; i < 60; i++) world.step();
  await world.enableSdfCollisions(boxes.map((body) => ({ body, field: new AnalyticField({ kind: 'box', halfExtents: [0.25, 0.25, 0.25] }) })));
  return runner(world);
});
for (const ref of refScenes) {
  if (ref.name === 'Empty') continue;
  lists.push({
    name: `reference: ${ref.name}`,
    make: async (sleep) => {
      const solver = new Solver();
      ref.build(solver);
      const { world } = await World.load(specFromSolver3D(solver, ref.name), { device: gpu, ...S(sleep) });
      return runner(world);
    },
  });
}
const picked = (name: string) => !only || only.some((o) => name.toLowerCase().includes(o.toLowerCase()));

// ---- what the scenes part reads ---------------------------------------------------------------------------------------
type Internals = { readCounters(): Promise<{ manifolds: number; contacts: number }>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number; sleepStage: { sleepBuffer: GPUBuffer; parkedBuffer: GPUBuffer; parkedManifolds: number; parkedContacts: number } | null; bodies: ({ dynamic: boolean } | undefined)[]; info: Int32Array; jointCount: number; particleCount: number; read(b: GPUBuffer, bytes: number): Promise<ArrayBuffer> };
const inner = (s: GpuSolver3D) => s as unknown as Internals;

/** Parked contacts (sleeping islands' at the step they fell asleep): each manifold's bodies, and the deepest C0. */
async function parked(solver: GpuSolver3D): Promise<{ pairs: [number, number][]; deepest: number } | null> {
  const s = inner(solver), stage = s.sleepStage;
  if (!stage) return null;
  const header = new Uint32Array(await s.read(stage.sleepBuffer, 64 * 4));
  const cur = header[H_STORE], pm = header[H_PARK_M + cur], pc = header[H_PARK_C + cur], cap = header[H_PM_CAP];
  const halfWords = (stage.parkedManifolds * MANIFOLD_WORDS + stage.parkedContacts * CONTACT_WORDS);
  const words = new Uint32Array(await s.read(stage.parkedBuffer, 2 * halfWords * 4));
  const floats = new Float32Array(words.buffer);
  const base = cur * halfWords, contacts = base + cap * MANIFOLD_WORDS;
  const pairs: [number, number][] = [];
  let deepest = -Infinity;
  for (let m = 0; m < pm; m++) {
    const o = base + m * MANIFOLD_WORDS;
    pairs.push([words[o], words[o + 1]]);
    const first = words[o + 2], count = words[o + 3] & 15;
    for (let c = first; c < first + count && c < pc; c++) deepest = Math.max(deepest, -floats[contacts + c * CONTACT_WORDS + 7]);
  }
  return { pairs, deepest };
}

/** The deepest C0 past the margin over the last step's live contacts that touch a dynamic rigid body (asleep or not). */
async function live(solver: GpuSolver3D): Promise<number> {
  const s = inner(solver), counters = await s.readCounters();
  const pairs = Math.min(counters.manifolds, s.manifoldCapacity), points = Math.min(counters.contacts, s.contactCapacity);
  if (!pairs || !points) return -Infinity;
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), cf = new Float32Array(cw);
  let deepest = -Infinity;
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (!s.bodies[mu[o]]?.dynamic && !s.bodies[mu[o + 1]]?.dynamic) continue;
    for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15) && c < points; c++) deepest = Math.max(deepest, -cf[c * CONTACT_WORDS + 7]);
  }
  return deepest;
}

interface End { asleep: number[]; bodies: Float32Array; particles: Float32Array | null; sleeping: number; awake: number; deepest: number; midAir: number; onMover: number; mean: number; top: number }
async function end(r: Runner): Promise<End> {
  const { world } = r, solver = world.solver, s = inner(solver);
  await gpu.queue.onSubmittedWorkDone();
  await world.read();
  const bodies = new Float32Array(await solver.readBodies());
  const particles = s.particleCount > 0 ? new Float32Array(await solver.readParticles()) : null;
  let sleeping = 0, awake = 0, deepest = NaN, midAir = 0, onMover = 0;
  const asleep: number[] = [];
  if (solver.sleeping) {
    const stats = await world.readSleep();
    sleeping = stats.sleeping;
    awake = stats.awake;
    const states = new Uint32Array(await s.read(s.sleepStage!.sleepBuffer, (64 + solver.bodyCount) * 4)).subarray(64);
    const p = (await parked(solver))!;
    deepest = p.deepest;
    const touching = new Set<number>(), joined = new Set<number>();
    const isMover = (i: number) => !s.bodies[i]?.dynamic && [0, 1, 2].some((k) => bodies[i * BODY_FLOATS + B_VEL + k] !== 0);
    for (const [a, b] of p.pairs) {
      touching.add(a).add(b);
      if ((states[a] & 1) && isMover(b)) onMover++;
      if ((states[b] & 1) && isMover(a)) onMover++;
    }
    for (let j = 0; j < s.jointCount; j++) for (const e of [s.info[4 * j + 1], s.info[4 * j + 2]]) if (e >= 0) joined.add(e);
    for (let i = 0; i < solver.bodyCount; i++) if ((states[i] & 1) && !touching.has(i) && !joined.has(i)) midAir++;
    for (let i = 0; i < solver.bodyCount; i++) if (states[i] & 1) asleep.push(i);
  }
  // Heights along the World's up (against gravity; the reference scenes are z-up)
  const g = world.gravity, gl = Math.hypot(g[0], g[1], g[2]) || 1, up = gl ? [-g[0] / gl, -g[1] / gl, -g[2] / gl] : [0, 1, 0];
  let sum = 0, n = 0, top = -Infinity;
  for (let i = 0; i < solver.bodyCount; i++) {
    if (!s.bodies[i]?.dynamic) continue;
    const o = i * BODY_FLOATS + B_POS;
    const y = bodies[o] * up[0] + bodies[o + 1] * up[1] + bodies[o + 2] * up[2];
    if (!Number.isFinite(y)) continue;
    sum += y; n++; top = Math.max(top, y);
  }
  return { asleep, bodies, particles, sleeping, awake, deepest, midAir, onMover, mean: n ? sum / n : NaN, top };
}
function same(a: Float32Array | null, b: Float32Array | null): boolean {
  if (!a || !b) return a === b;
  if (a.length !== b.length) return false;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}
/** Largest and median position difference over slots (bodies; and particles, stride 4 floats, when both have them). */
function apart(a: End, b: End): { most: number; median: number } {
  const d: number[] = [];
  const n = Math.min(a.bodies.length, b.bodies.length) / BODY_FLOATS;
  for (let i = 0; i < n; i++) {
    if (!(a.bodies[i * BODY_FLOATS + B_SIZE + 3] >= 0)) continue;
    const o = i * BODY_FLOATS + B_POS;
    const x = Math.hypot(a.bodies[o] - b.bodies[o], a.bodies[o + 1] - b.bodies[o + 1], a.bodies[o + 2] - b.bodies[o + 2]);
    if (Number.isFinite(x)) d.push(x);
  }
  let most = 0;
  for (const x of d) if (x > most) most = x;
  return { most, median: median(d) };
}

if (want('scenes')) {
  console.log(`\n== scenes: ${STEPS} steps, read every 10; ${load()}`);
  for (const { name, make } of lists) {
    if (!picked(name)) continue;
    const t0 = performance.now();
    const made: Runner[] = [];
    try {
      for (const sleep of [undefined, undefined, 'auto'] as const) made.push(await make(sleep));
      const deepLive = [-Infinity, -Infinity, -Infinity];
      // drain=1: the queue drained after every step, so every readback lands at the same step in all three
      const drain = named('drain') === '1';
      for (let n = 1; n <= STEPS; n++) {
        for (const r of made) {
          await r.step(n);
          if (drain) await gpu.queue.onSubmittedWorkDone();
        }
        if (n % 10 === 0) {
          await Promise.all(made.map((r) => r.world.read()));
          const d = await Promise.all(made.map((r) => live(r.world.solver)));
          for (let w = 0; w < 3; w++) deepLive[w] = Math.max(deepLive[w], d[w]);
        }
      }
      const [A, A2, B] = await Promise.all(made.map(end));
      for (const r of made) if (r.world.error) throw r.world.error;
      const aa = same(A.bodies, A2.bodies) && same(A.particles, A2.particles);
      const ab = same(A.bodies, B.bodies) && same(A.particles, B.particles);
      const dAA = apart(A, A2), dAB = apart(A, B);
      console.log(`${name}: ${made[2].world.solver.sleeping ? 'sleep stage' : 'NO sleep stage'}; A=A' ${aa ? 'bit-identical' : `differs (most ${f(dAA.most * 1000)} mm, median ${f(dAA.median * 1000, 4)} mm)`}; B=A ${ab ? 'bit-identical' : `differs (most ${f(dAB.most * 1000)} mm, median ${f(dAB.median * 1000, 4)} mm)`}`
        + `; asleep ${B.sleeping}, awake ${B.awake}; deepest asleep past the margin ${Number.isFinite(B.deepest) ? `${f(B.deepest * 1000)} mm` : '-'}; mid-air ${B.midAir}; on a mover ${B.onMover}`
        + `; deepest live contact past the margin over the run A ${f(deepLive[0] * 1000)} A' ${f(deepLive[1] * 1000)} B ${f(deepLive[2] * 1000)} mm`
        + `; dynamic mean y A ${f(A.mean, 4)} A' ${f(A2.mean, 4)} B ${f(B.mean, 4)}; top A ${f(A.top, 4)} A' ${f(A2.top, 4)} B ${f(B.top, 4)} (${f((performance.now() - t0) / 1000, 1)} s)`);
      // Asleep too soon? Every body B holds asleep is woken and all three go on 300 steps: how far those bodies move
      // in B, against how far the same slots move in A over the same steps (a body stopped part way would go on)
      if (B.asleep.length > 0) {
        for (const b of made[2].world.bodies) if (!b.fixed) b.wake();
        for (let n = STEPS + 1; n <= STEPS + 300; n++) {
          for (const r of made) await r.step(n);
          if (n % 10 === 0) await Promise.all(made.map((r) => r.world.read()));
        }
        await gpu.queue.onSubmittedWorkDone();
        const [a3, b3] = await Promise.all([made[0].world.solver.readBodies(), made[2].world.solver.readBodies()]).then((x) => x.map((y) => new Float32Array(y)));
        const moved = (before: Float32Array, after: Float32Array) => B.asleep.map((i) => Math.hypot(...[0, 1, 2].map((k) => after[i * BODY_FLOATS + B_POS + k] - before[i * BODY_FLOATS + B_POS + k]))).filter(Number.isFinite);
        const mb = moved(B.bodies, b3), ma = moved(A.bodies, a3);
        const over = (v: number[]) => v.filter((x) => x > 0.05).length;
        console.log(`  ${name}: B's ${B.asleep.length} sleepers woken, 300 steps on: moved median ${f(median(mb) * 1000)} mm, most ${f(Math.max(...mb) * 1000)} mm, ${over(mb)} over 5 cm; the same slots in A: median ${f(median(ma) * 1000)} mm, most ${f(Math.max(...ma) * 1000)} mm, ${over(ma)} over 5 cm`);
      }
    } catch (error) {
      // Thrown making the first World (no sleep): not a page the World takes at all, with or without sleep
      console.log(made.length === 0 ? `${name}: not loadable without sleep either (${(error as Error).message})` : `${name}: THREW ${(error as Error).stack?.split('\n').slice(0, 3).join(' | ')}`);
    } finally {
      for (const r of made) r.destroy();
    }
  }
  // The example functions that make their own Worlds: World.create given 'auto' where they pass no `sleep`
  const create = World.create.bind(World);
  for (const [name, run] of [['body-lifecycle', bodyLifecycle], ['body-pool (fixed storage)', bodyPool]] as const) {
    if (!picked(name)) continue;
    try {
      const a = JSON.stringify(await run(gpu));
      (World as unknown as { create: typeof World.create }).create = (o) => create({ ...o, sleep: o.sleep ?? 'auto' });
      const b = JSON.stringify(await run(gpu));
      (World as unknown as { create: typeof World.create }).create = create;
      console.log(`pages: ${name}: results ${a === b ? 'identical' : 'DIFFER'} with 'auto'${a === b ? '' : `\n  A ${a}\n  B ${b}`}`);
    } catch (error) {
      (World as unknown as { create: typeof World.create }).create = create;
      console.log(`pages: ${name}: THREW ${(error as Error).message}`);
    }
  }
}

if (want('cost')) {
  // mode=natural: B sleeps as the page lets it. mode=awake: every body of B allowSleep false (set again every 30 steps
  // for bodies added since), so the stage runs and nothing sleeps: the always-awake cost. mode=wake: as natural, and at
  // the window's half every body of B is woken (Body.wake); B's worst step of the 60 after against A's and A''s worst
  // over the whole window.
  const mode = named('mode') ?? 'natural';
  // rule=nowatch: B is 'auto''s rule without its watch (every pass every step) and without its degradations (rigid
  // pages only): what the watch saves
  const B_RULE: Sleep = named('rule') === 'nowatch' ? ({ ...defaultSleep(), depth: 0.002, strictDepth: true } as unknown as Sleep) : 'auto';
  const keepAwake = (w: World) => { for (const b of w.bodies) if (b.allowSleep) b.allowSleep = false; };
  console.log(`\n== cost (${mode}, B ${JSON.stringify(B_RULE)}${named('same') === '1' ? ', A and A\' with the direct dispatch' : ''}): ${RUNS} runs, lead 30 steps, ${STEPS} steps each timed alone; ${load()}`);
  const pct = (x: number) => `${x >= 1 ? '+' : ''}${f(100 * (x - 1), 2)}%`;
  for (const { name, make } of lists) {
    if (!picked(name) || name.startsWith('pages: sdf')) continue;
    for (let run = 0; run < RUNS; run++) {
      const made: Runner[] = [];
      try {
        for (const sleep of [undefined, B_RULE, undefined] as const) made.push(await make(sleep));
        const B = made[1].world;
        if (mode === 'awake') keepAwake(B);
        let n = 0;
        for (; n < 30; n++) {
          for (const r of made) await r.step(n + 1);
          if ((n + 1) % 10 === 0) await gpu.queue.onSubmittedWorkDone();
        }
        const times: number[][] = [[], [], []];
        // B's steps whose end passes ran (every step without the watch; while watching, the criterion's steps)
        const ran: boolean[] = [];
        const inB = B.solver as unknown as { sleepStep: number; stepCount: number };
        const half = STEPS >> 1;
        let asleepBefore = -1;
        for (let k = 0; k < STEPS; k++, n++) {
          if (mode === 'awake' && k % 30 === 0) keepAwake(B);
          if (mode === 'wake' && k === half) {
            if (B.solver.sleeping) { await B.read(); asleepBefore = (await B.readSleep()).sleeping; }
            for (const b of B.bodies) if (!b.fixed) b.wake();
          }
          for (let w = 0; w < 3; w++) {
            const order = (w + k) % 3;
            const t = performance.now();
            await made[order].step(n + 1);
            await gpu.queue.onSubmittedWorkDone();
            times[order].push(performance.now() - t);
            if (order === 1) ran.push(inB.sleepStep === inB.stepCount);
          }
          // A page's frame loop reads every few steps: the World's readbacks land (and its host-side sleep state)
          if ((k + 1) % 10 === 0) await Promise.all(made.map((r) => r.world.read()));
        }
        for (const r of made) if (r.world.error) throw r.world.error;
        const [a, b, a2] = times.map((t) => ({ median: median(t), worst: Math.max(...t), p99: [...t].sort((x, y) => x - y)[Math.floor(0.99 * t.length)] }));
        const asleep = B.sleepStats?.sleeping ?? 0;
        // The steps B ran its end passes in, against A's and A''s same steps: what a criterion step costs
        const at = (t: number[], want: boolean) => median(t.filter((_, k) => ran[k] === want));
        const split = B.solver.sleeping ? `; B's end-pass steps ${ran.filter(Boolean).length} of ${ran.length}: median B ${f(at(times[1], true))} A ${f(at(times[0], true))} A' ${f(at(times[2], true))} ms, other steps B ${f(at(times[1], false))} A ${f(at(times[0], false))} A' ${f(at(times[2], false))} ms` : '';
        const wake = mode === 'wake' ? `; wake of ${asleepBefore} asleep: B worst of the 60 after ${f(Math.max(...times[1].slice(half, half + 60)))} ms against A worst ${f(a.worst)} A' worst ${f(a2.worst)}` : '';
        console.log(`${name} run ${run + 1}: median A ${f(a.median)} B ${f(b.median)} A' ${f(a2.median)} ms (B/A ${pct(b.median / a.median)}, A'/A ${pct(a2.median / a.median)}); worst A ${f(a.worst)} B ${f(b.worst)} A' ${f(a2.worst)} (B/A ${pct(b.worst / a.worst)}, A'/A ${pct(a2.worst / a.worst)}); p99 A ${f(a.p99)} B ${f(b.p99)} A' ${f(a2.p99)}; B asleep at the end ${asleep}${wake}${split}; ${load()}`);
      } catch (error) {
        console.log(`${name}: THREW ${(error as Error).message}`);
        break;
      } finally {
        for (const r of made) r.destroy();
      }
    }
  }
}
process.exit(0);
