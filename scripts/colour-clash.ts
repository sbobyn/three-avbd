// The colour cap's protection side (STE-3766, measurement only): scenes built to raise the colours in use quickly
// between readbacks, the cap rules compared on them, and the shipped rule with sleep on. The solver is unchanged:
// GpuSolver3D.adaptColors (public; World calls it on its counters readbacks through `adapt`) is replaced per World
// instance from here, as in scripts/colour-cap.ts (docs/FINDINGS.md 2026-12-05, "The colour cap's overshoot"), whose
// copy of the method this one repeats. M4 Max only; nothing here says anything about an M1 or a GTX 1080.
//
// What a clash is (src/core/wgsl-topology.ts): after the step's Jones-Plassmann rounds, a body still pending is counted
// (C_CLASHES). Two causes: the rounds ran out before it was coloured (it keeps its old colour, shared with a
// neighbour), or its smallest free colour is at or over the cap (it takes the cap's last colour). Either way its
// colour is then solved by one workgroup, its chunks one after another (wgsl-solve.ts `primalChunks`; 64 threads in a
// chunk still run together). A clash at the cap puts a body in colour cap - 1, so the colours counted reach the cap;
// a step whose clashes come with fewer colours counted than the cap had only clashes of the rounds. That is how the
// two are told apart below ("at the cap": colours counted = cap). With sleep on (uncolouredApart), a body woken
// uncoloured is not counted.
//
// Rules, each a World of its own:
//   shipped   the solver's own method;
//   copy      this script's copy of it: the control, which must match shipped bit for bit (every cap and rounds
//             change at the same step, the body buffer identical at the end), or the run stops;
//   g2        growth max(used + 3, cap + 2): +2 without the `used + 5` term;
//   tight     growth max(used + 1, cap + 1), shrink to used + 1: one spare colour.
// Rounds (doubled on clashes, to 32) and the sleep rule are the shipped ones in every rule.
//
// Scenes (default settings, dt 1/60 and 10 iterations unless said; sleep off):
//   pour   a resting block of 1,024 boxes (16 × 16 × 4 cubes of 0.3 m, 1-2 mm apart) on a floor, and 2,304 boxes
//          (12 × 12 × 16, 0.225-0.275 m, turned up to 0.3 rad, 0.4 m apart) falling together from 6 m above it:
//          a second pour landing on a settled one, all of it within a few steps;
//   hub    a dynamic plate 5 × 0.2 × 5 m on a floor and 1,200 cubes (20 × 20 × 3, 0.19-0.21 m, turned up to 0.15 rad,
//          0.25 m apart) falling together from 5.4 m: the bottom 400 land on the plate within a step or two;
//   cloth  the cloth pile page's start (8 sheets, dt 1/120) and 128 boxes (8 × 8 × 2, 0.108-0.132 m, turned up to
//          0.3 rad, 0.18 m apart) falling from 3 m onto it once the sheets have landed.
// Two passes per scene:
//   count  shipped, copy, g2, tight stepped in lockstep 330 steps, each World's counters read after every step (so
//          its own readbacks land each step): clashes per step (bodies, and whether at the cap), the cap and rounds
//          path, the least C0 over every contact each step (the deepest penetration at the step's start), the energy
//          (as GpuSim's: ½mv² + ½Σ Iω², plus m g y) every 10 steps, bodies (and particles) lost (more than 1 m under
//          the floor, or not finite) and contacts at the end;
//   time   shipped, copy, g2, tight and an A/A (shipped again) as in colour-cap.ts: lockstep to step 30 (waiting every
//          10 steps), then interleaved 30-step batches, an early window (steps 31-180) and a late one (181-330); ratio
//          a rule's median batch over shipped's, and every early batch's ratio (the landing's batch shows there). Here
//          the readbacks land about once a batch, so `used` moves further between adaptations. A scene with the A/A
//          off by more than 1% is timed again once, then its timings dropped (its clash counts and cap paths stand).
// Sleep: the compounds page's 2,000 pour (seed 2002, as colour-cap.ts) and the 4,096 box pour (seed 39), shipped rule
// only, sleep on and sleep off, 1,800 steps waiting every 10: every readback's used, cap, rounds and sleeping count.
// With sleep on World waits for the sleep read in flight before adapting (#339 / STE-3759), and the shipped rule takes
// no shrink while any body sleeps.
//
// Predictions, stated before the first run (2026-12-05):
//   pour   The block's colours settle at 3-6 and the cap shrinks to used + 3 (tight used + 1) before the landing at
//          about step 66; every falling box holds colour 0 until then. On landing `used` jumps to 8-12 within one
//          readback (+3 to +6 over the cap): a random pile of turned boxes has 8-14 neighbours a box. Clashes in all
//          three rules on the landing steps, hundreds of bodies on the first ones, most of them the rounds' (the
//          rounds have decayed to 4-8 and every landing box shares colour 0 with its neighbours), colours counted
//          below the cap; at the cap for 2-4 readbacks in tight, 1-2 in g2, 1 in shipped. Outcome: least C0 within
//          20% of shipped's, no body lost in any rule, energy at 330 within 10% of shipped's. Time: the landing's
//          batches 5-30% slower in tight than in shipped; the early window within ±5%.
//   hub    Before landing `used` is 1 (every body alone; the floor is fixed), so the cap shrinks to 4 (2 in tight).
//          On landing `used` jumps to 4-7: clashes in all three rules. The plate itself stays pending for several
//          steps (with a hashed priority it beats few of its ~400 neighbours, so Jones-Plassmann reaches it last):
//          steps with clashes at least 3 in every rule. Outcome and time as for pour.
//   cloth  The sheets' colours at 8-9 and the cap at 12 (10 in tight) before the boxes land (about step 85); each box
//          touches tens of particles, so `used` rises by 1-3: clashes in tight for 1-3 readbacks, in shipped and g2
//          none or one. Outcome within noise. Time: tight faster than shipped except the landing's batch.
//   sleep  Compounds 2002: the growth 5 → 9 at step 90 as before; bodies asleep before step 180, so the shrink to 7
//          never comes and the cap stays 9 (and the rounds 12) for the rest of the 1,800 steps, against 7 or 6 with
//          sleep off. Box pour 39: 8 → 12 at step 60, staying 12 to the end, against 11 off. In both, the cap above
//          what a shrink would leave (used + 3) for over 80% of the steps after the growth.
//
// First run (2026-12-05, load averages 3.4-7.5 until the cloth scene, then another session's work: 38 at its end; GPU
// jobs 0, then 16 during the cloth count pass): pour and hub done (hub's timings dropped, the A/A off twice: its
// first batch is 0.6 ms a step); the cloth time pass stopped it, every World holding 7 of 330 steps (the boxes'
// particle contacts outgrow storage between the 30-step batches); sleep not run. Changes after it, no rule or
// prediction changed: the cloth World starts with per-slot storage (pairs 4, manifolds 4, contacts 8; a scene change
// only); the lost are split into those under the floor's extent (through it) and those off its edge; the least C0 at
// step 330 and the contacts under -0.05 m then are reported too (the pour's deepest contact stayed under -0.05 m from
// the landing to the end in every rule, so the run's least says little on its own).
//
// Second run (2026-12-05, load averages 14-51: another session's work, not a quiet slot; GPU jobs 0): pour (its counts
// the first run's, line for line), hub's count pass, cloth and sleep. The shipped rule clashed at the pour's landing
// (72 and 85 bodies at the cap, steps 69-70; in the time pass, where readbacks land once a batch, until the step-90
// readback) and that batch ran 17 ms a step in every World against 2.2 after it; tight's clashing batches ran 12-14
// times shipped's. Added after it, to separate the clash's cost from the landing's, and to price the cap that sleep
// keeps high:
//   roomy     growth max(used + 12, cap + 4), shrink to used + 10 (the shipped tests): room for the landing, so no
//             clash at the cap; pour only, both passes.
//   sleepCost three box pours (seed 39) with sleep on, stepped 900 steps (all 4,096 asleep by step 600 in the second
//             run, the cap 11 and `used` 0); then one World's cap set from here to used + 3 (what a shrink would
//             leave; the shipped rule neither grows it, with 3 spare, nor shrinks it, with bodies asleep), and the three
//             timed interleaved, 5 rounds of 30 steps (the third an A/A).
// Predictions, before their run: roomy counts no clash at the cap on the pour, and some of the rounds' (colours
// below the cap) on the landing's first steps; its batch over steps 61-90 0.2-0.3 of shipped's (shipped's 17 ms a step
// being mostly its clashing steps), its later batches 1.05-1.15 of shipped's (about 7 more colours, 0.08 ms each on
// a 2.2 ms step). sleepCost: the World at cap 3 0.5-0.8 of the World at 11 (8 fewer colour dispatches an iteration on
// a step with nothing awake), the A/A within 1%.
//
// Third run (2026-12-05, load averages 5-6, GPU jobs 0): roomy as below in FINDINGS. sleepCost: every World stepped
// in 0.005-0.006 ms (a quiescent World skips its step: GpuSolver3D.step returns before encoding when nothing woke
// since a readSleep found all asleep), so the cap costs nothing there; the A/A was off by 6%: does not count, and the
// prediction (0.5-0.8) missed. Added after it, where bodies stay awake under a kept cap:
//   sleepCostCompounds  as sleepCost, on the compounds pour (seed 2002; in the second run 9 of 2,000 awake from step
//             300 on, the cap 7 with `used` 2-3, so used + 3 is 5 or 6).
// Prediction, before its run: the World set to used + 3 0.90-0.98 of the World at 7 (one or two colour dispatches
// fewer an iteration on a step whose work is the few awake bodies and the per-step passes), the A/A within 1%.
//
// Fourth run (2026-12-05, load averages 3.3-3.4, GPU jobs 0): 0.980, A/A 0.998: right, at its edge.
//
//   node --experimental-transform-types --no-warnings scripts/colour-clash.ts [parts]
// `parts`: a comma list of pour, hub, cloth (each a count and a time pass), pourCount, pourTime (and so on), sleep
// (default all).

import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { DROP, groundHeights, JITTER, KINDS, MIX, PILE, PITCH, pileLayout, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_SIZE, B_VEL, BODY_FLOATS, CONTACT_WORDS, K_RB, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import type { GpuCounters3D } from '../src/avbd3d/gpu/solver.ts';
import { MAX_COLORS } from '../src/core/gpu-layout.ts';
import { type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { advance, assertFewHeld } from './held-guard.ts';
import { execSync } from 'node:child_process';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const parts = (process.argv[2] ?? 'pour,hub,cloth,sleep').split(',');
const has = (scene: string, pass: 'Count' | 'Time') => parts.includes(scene) || parts.includes(scene + pass);
const per = 30, rounds = 5, STEPS = 330;
const COLOR_SPARE = 3;
const G = 9.81;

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
const turned = (rand: () => number, most: number) => axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], most * rand());

// --- Scenes ------------------------------------------------------------------------------------

/** Per-body contact storage from the start, so no timed step is held waiting for it to grow. */
const BOX_STORAGE = { growth: 'adaptive', perBody: { pairs: 8, manifolds: 6, contacts: 24 } } as const;
interface Scene { world: World; floorY: number; floorHalf: number }

/** A resting block of 1,024 boxes and 2,304 more falling onto it together. */
async function pour(): Promise<Scene> {
  const world = await World.create({ device: gpu, maxBodies: 1024 + 2304 + 1, storage: BOX_STORAGE });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  for (let k = 0; k < 4; k++) for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) {
    world.addBox({ size: [0.3, 0.3, 0.3], position: [(i - 7.5) * 0.302, 0.151 + k * 0.301, (j - 7.5) * 0.302], friction: 0.5 });
  }
  const rand = random(3766);
  for (let l = 0; l < 16; l++) for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) {
    const s = () => 0.25 * (0.9 + 0.2 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 5.5) * 0.4, 7.4 + l * 0.4, (j - 5.5) * 0.4], rotation: turned(rand, 0.3), friction: 0.5 });
  }
  return { world, floorY: 0, floorHalf: 15 };
}
/** A dynamic plate on a floor and 1,200 cubes falling onto it together. */
async function hub(): Promise<Scene> {
  const world = await World.create({ device: gpu, maxBodies: 1200 + 2, storage: BOX_STORAGE });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  world.addBox({ size: [5, 0.2, 5], position: [0, 0.1, 0], friction: 0.5 });
  const rand = random(3767);
  for (let l = 0; l < 3; l++) for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) {
    const s = () => 0.2 * (0.95 + 0.1 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 9.5) * 0.25, 5.7 + l * 0.3, (j - 9.5) * 0.25], rotation: turned(rand, 0.15), friction: 0.5 });
  }
  return { world, floorY: 0, floorHalf: 15 };
}
/** The cloth pile page's start (8 sheets) and 128 boxes falling onto it. */
async function cloth(): Promise<Scene> {
  const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START), maxBodies: 3 + 128, storage: { growth: 'adaptive', perBody: { pairs: 4, manifolds: 4, contacts: 8 } } });
  buildClothPile(world, CLOTH_START);
  const rand = random(3768);
  for (let l = 0; l < 2; l++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
    const s = () => 0.12 * (0.9 + 0.2 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 3.5) * 0.18, 3 + l * 0.2, (j - 3.5) * 0.18], rotation: turned(rand, 0.3), friction: 0.5 });
  }
  return { world, floorY: 0, floorHalf: 2 };
}

// The sleep scenes: colour-cap.ts' compounds pour and box pour, with `sleep` as given
const heights = groundHeights();
const areaTop = (h: ArrayLike<number>, x: number, z: number, r: number) => {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
  let top = -Infinity;
  for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, h[i * n + j]);
  return top;
};
const COMPOUND_STORAGE = { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 16, staged: 4 } } as const;
async function compounds(seed: number, sleep: boolean): Promise<World> {
  const count = 2000, { columns, half } = pileLayout(count), n = TERRAIN.samples;
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), storage: COMPOUND_STORAGE, sleep });
  world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
  const rand = random(seed);
  for (let k = 0; k < count; k++) {
    const layer = Math.floor(k / (columns * columns));
    const x = (k % columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const z = Math.floor((k % (columns * columns)) / columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q) || 1;
    if (!world.addCompound({ parts: [...KINDS[MIX[k % MIX.length]]], position: [x, areaTop(heights, x, z, 0.8) + DROP + layer * PITCH, z], rotation: q.map((c) => c / l) as Quat, ...PILE })) throw new Error(`compound ${k} refused`);
  }
  return world;
}
async function boxes(seed: number, sleep: boolean): Promise<World> {
  const N = 4096, half = 4;
  const world = await World.create({ device: gpu, maxBodies: N + 8, storage: BOX_STORAGE, sleep });
  for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
    const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
    size[a] = 1;
    const position: Vec3 = [0, 0, 0];
    position[a] = s * (half + 0.5);
    world.addBox({ size, position, fixed: true, friction: 0.4 });
  }
  const rand = random(seed);
  for (let k = 0; k < N; k++) {
    const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const position: Vec3 = [-3.375 + 0.45 * i + 0.02 * rand(), -3.6 + 0.45 * l, -3.375 + 0.45 * j + 0.02 * rand()];
    const velocity: Vec3 = [3 * (rand() - 0.5), 0, 3 * (rand() - 0.5)];
    world.addBox({ size: [0.2 + 0.1 * rand(), 0.2 + 0.1 * rand(), 0.2 + 0.1 * rand()], position, rotation, velocity, friction: 0.4 });
  }
  return world;
}

// --- Rules -------------------------------------------------------------------------------------

interface Rule { grow: (used: number, cap: number) => number; votes: number; spare?: number }
const RULES: Record<string, Rule | null> = {
  shipped: null,
  copy: { grow: (used, cap) => Math.max(used + COLOR_SPARE + 2, cap + 4), votes: 3 },
  g2: { grow: (used, cap) => Math.max(used + COLOR_SPARE, cap + 2), votes: 3 },
  tight: { grow: (used, cap) => Math.max(used + 1, cap + 1), votes: 3, spare: 1 },
  roomy: { grow: (used, cap) => Math.max(used + 12, cap + 4), votes: 3, spare: 10 },
};

type Inner = {
  colorCap: number; colorRounds: number; shrinkVotes: number; tailBodies: number; fixedColors: unknown;
  sleepStage: unknown; sleepingAtLastRead: number; rotatingCompaction: boolean;
};
/** GpuSolver3D.adaptColors with the rule's growth and shrink; every other line as shipped (colour-cap.ts' copy). */
function adaptWith(s: Inner, rule: Rule, counters: GpuCounters3D): void {
  if (counters.stepHeld) return;
  s.tailBodies = counters.tailBodies ?? Infinity;
  if (s.fixedColors) return;
  const used = counters.colors;
  const minRounds = s.rotatingCompaction ? 8 : 4;
  if (counters.clashes > 0) s.colorRounds = Math.min(32, s.colorRounds * 2);
  if (counters.clashes > 0 || s.colorCap - used < 2) {
    s.colorCap = Math.min(MAX_COLORS, rule.grow(used, s.colorCap));
    s.shrinkVotes = 0;
  } else if (s.sleepStage && s.sleepingAtLastRead > 0) {
    s.shrinkVotes = 0;
  } else if (used + COLOR_SPARE + 2 < s.colorCap || s.colorRounds > minRounds) {
    if (++s.shrinkVotes >= rule.votes) {
      s.colorCap = Math.min(MAX_COLORS, used + (rule.spare ?? COLOR_SPARE));
      s.colorRounds = Math.max(minRounds, s.colorRounds - 4);
      s.shrinkVotes = 0;
    }
  } else {
    s.shrinkVotes = 0;
  }
}

interface Read { step: number; branch: 'grow' | 'shrink' | 'none'; used: number; clashes: number; sleeping: number; cap: [number, number]; rounds: [number, number] }
interface Watch { reads: Read[]; capAt: number[]; roundsAt: number[] }
/** Installs the rule (or wraps the shipped method) and logs every readback and every step's cap and rounds. */
function watch(w: World, rule: Rule | null): Watch {
  const s = w.solver as unknown as Inner & { adaptColors(c: GpuCounters3D): void };
  const out: Watch = { reads: [], capAt: [], roundsAt: [] };
  const shipped = s.adaptColors.bind(s);
  s.adaptColors = (c: GpuCounters3D) => {
    const before = [s.colorCap, s.colorRounds];
    if (rule) adaptWith(s, rule, c);
    else shipped(c);
    const branch = c.stepHeld ? 'none' : c.clashes > 0 || before[0] - c.colors < 2 ? 'grow' : s.colorCap !== before[0] || s.colorRounds !== before[1] ? 'shrink' : 'none';
    out.reads.push({ step: w.stepCount, branch, used: c.colors, clashes: c.clashes, sleeping: s.sleepingAtLastRead, cap: [before[0], s.colorCap], rounds: [before[1], s.colorRounds] });
  };
  const step = w.step.bind(w);
  w.step = (...args: Parameters<World['step']>) => {
    out.capAt[w.stepCount + 1] = s.colorCap;
    out.roundsAt[w.stepCount + 1] = s.colorRounds;
    return step(...args);
  };
  return out;
}
const capPath = (wt: Watch) => {
  const grows = wt.reads.filter((r) => r.branch === 'grow').map((r) => `${r.step} ${r.used}/${r.clashes} ${r.cap[0]}→${r.cap[1]} r${r.rounds[0]}→${r.rounds[1]}`);
  const shrinks = wt.reads.filter((r) => r.branch === 'shrink').map((r) => `${r.step} ${r.used} ${r.cap[0]}→${r.cap[1]} r${r.rounds[0]}→${r.rounds[1]}`);
  return { grows: grows.join('; ') || '-', shrinks: shrinks.join('; ') || '-' };
};

// --- Measures ----------------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
/** The least C0 (normal) over the last step's contacts: the deepest penetration at that step's start (m). */
async function leastC0(w: World, counters: GpuCounters3D): Promise<{ least: number; deep: number }> {
  const s = w.solver as unknown as Internals;
  const pairs = Math.min(counters.manifolds, s.manifoldCapacity);
  const points = Math.min(counters.contacts, s.contactCapacity);
  if (!pairs || !points) return { least: 0, deep: 0 };
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), cf = new Float32Array(cw);
  let least = Infinity, deep = 0;
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15) && c < points; c++) {
      const c0 = cf[c * CONTACT_WORDS + K_RB + 3];
      least = Math.min(least, c0);
      if (c0 < -0.05) deep++;
    }
  }
  return { least: least === Infinity ? 0 : least, deep };
}
/** Energy (J): ½mv² + ½Σ Iω² (as GpuSim's kineticEnergy) + m g y, over rigid bodies and particles; and the lost
 * (more than 1 m under the floor, or not finite): `through` those within the floor's extent, `off` the rest. */
async function energy(w: World, floorY: number, floorHalf = Infinity): Promise<{ e: number; lost: number; through: number; off: number }> {
  const sets = [await w.solver.readBodies()];
  if (w.solver.particleCount > 0) sets.push(await w.solver.readParticles());
  let e = 0, lost = 0, through = 0, off = 0;
  for (const b of sets) for (let i = 0; i < b.length / BODY_FLOATS; i++) {
    const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
    if (!(m > 0)) continue;
    const y = b[o + B_POS + 1];
    if (!Number.isFinite(y) || y < floorY - 1) {
      lost++;
      if (Number.isFinite(y) && Math.max(Math.abs(b[o + B_POS]), Math.abs(b[o + B_POS + 2])) > floorHalf) off++; else through++;
      continue;
    }
    let k = 0, r = 0;
    for (let a = 0; a < 3; a++) { k += b[o + B_VEL + a] ** 2; r += b[o + B_MOMENT + a] * b[o + B_ANGVEL + a] ** 2; }
    e += 0.5 * m * k + 0.5 * r + m * G * y;
  }
  return { e, lost, through, off };
}

const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|colour-cap)' | wc -l").toString().trim()); } catch { return NaN; } };
const f3 = (x: number) => x.toFixed(3);
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];

/** Fails the run when the copy differs from the shipped method (reads, or the body buffer at the end). */
async function control(label: string, a: World, b: World, wa: Watch, wb: Watch): Promise<void> {
  const [b0, b1] = [await a.solver.readBodies(), await b.solver.readBodies()];
  const sameReads = JSON.stringify(wa.reads) === JSON.stringify(wb.reads);
  const sameBodies = b0.length === b1.length && b0.every((x, i) => Object.is(x, b1[i]));
  if (!sameReads || !sameBodies) throw new Error(`${label}: the copy differs from the shipped method (reads ${sameReads}, bodies ${sameBodies}): stop`);
}

// --- Count pass --------------------------------------------------------------------------------

let COUNT_ORDER = ['shipped', 'copy', 'g2', 'tight'];
async function count(label: string, make: () => Promise<Scene>): Promise<void> {
  const scenes: Scene[] = [];
  for (let k = 0; k < COUNT_ORDER.length; k++) scenes.push(await make());
  const worlds = scenes.map((s) => s.world);
  const watches = worlds.map((w, k) => watch(w, RULES[COUNT_ORDER[k]]));
  const stats = worlds.map(() => ({ steps: 0, atCap: 0, bodies: 0, most: 0, mostAt: 0, first: 0, last: 0, maxUsed: 0, least: Infinity, leastAt: 0, deep: 0, energies: [] as string[], at: [] as string[], endLeast: 0, endDeep: 0 }));
  for (let st = 1; st <= STEPS; st++) {
    for (const w of worlds) w.step();
    for (const [k, w] of worlds.entries()) {
      const c = await w.solver.readCounters();
      const x = stats[k];
      const cap = watches[k].capAt[st];
      x.maxUsed = Math.max(x.maxUsed, c.colors);
      if (c.clashes > 0) {
        x.steps++; x.bodies += c.clashes;
        if (c.colors >= cap) x.atCap++;
        if (c.clashes > x.most) { x.most = c.clashes; x.mostAt = st; }
        if (!x.first) x.first = st;
        x.last = st;
        if (x.at.length < 12) x.at.push(`${st}:${c.clashes}${c.colors >= cap ? '*' : ''}(${c.colors}/${cap},r${watches[k].roundsAt[st]})`);
      }
      const d = await leastC0(w, c);
      if (d.least < x.least) { x.least = d.least; x.leastAt = st; }
      if (d.least < -0.05) x.deep++;
      if (st === STEPS) { x.endLeast = d.least; x.endDeep = d.deep; }
      if (st % 30 === 0) x.energies.push((await energy(w, scenes[k].floorY)).e.toFixed(0));
    }
  }
  await advance(worlds, 0);
  const held: string[] = [];
  for (const [k, w] of worlds.entries()) await assertFewHeld(w, { label: `${label} ${COUNT_ORDER[k]}` }).catch((e: Error) => held.push(e.message));
  await control(label, worlds[0], worlds[1], watches[0], watches[1]);
  const ends = await Promise.all(scenes.map((s) => energy(s.world, s.floorY, s.floorHalf)));
  const contacts = await Promise.all(worlds.map((w) => w.solver.readCounters().then((c) => c.contacts)));
  for (const w of worlds) w.destroy();
  if (held.length) throw new Error(held.join('; '));
  console.log(`\n### ${label}, count pass (counters read every step; ${load()}, other GPU jobs ${gpuJobs()})`);
  console.log('| rule | steps with clashes (at the cap) | bodies counted, most in a step | first, last | clash steps: step:bodies (* at the cap) (colours/cap, rounds) | growth branch: step used/clashes cap rounds | shrink branch | most colours | least C0 (step), steps under -0.05 m | least C0 at 330, contacts under -0.05 m | energy every 30 steps (J) | lost (through, off the edge) | contacts at 330 |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const [k, name] of COUNT_ORDER.entries()) {
    const x = stats[k], p = capPath(watches[k]);
    console.log(`| ${name} | ${x.steps} (${x.atCap}) | ${x.bodies}, ${x.most} at ${x.mostAt || '-'} | ${x.first || '-'}, ${x.last || '-'} | ${x.at.join(' ') || '-'}${x.steps > x.at.length ? ' …' : ''} | ${p.grows} | ${p.shrinks} | ${x.maxUsed} | ${x.least.toFixed(4)} (${x.leastAt}), ${x.deep} | ${x.endLeast.toFixed(4)}, ${x.endDeep} | ${x.energies.join(' ')} | ${ends[k].lost} (${ends[k].through}, ${ends[k].off}) | ${contacts[k]} |`);
  }
}

// --- Time pass ---------------------------------------------------------------------------------

let TIME_ORDER = ['shipped', 'copy', 'g2', 'tight', 'A/A'];
async function batches(worlds: World[]): Promise<{ ms: number[][]; from: number[] }> {
  const ms: number[][] = worlds.map(() => []);
  const from: number[] = [];
  for (let r = 0; r < rounds; r++) {
    from.push(worlds[0].stepCount + 1);
    for (const [k, w] of worlds.entries()) {
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      for (let i = 0; i < per; i++) w.step();
      await gpu.queue.onSubmittedWorkDone();
      ms[k].push((performance.now() - t) / per);
    }
  }
  return { ms, from };
}
async function timeOnce(label: string, make: () => Promise<Scene>): Promise<boolean> {
  const scenes: Scene[] = [];
  for (let k = 0; k < TIME_ORDER.length; k++) scenes.push(await make());
  const worlds = scenes.map((s) => s.world);
  const watches = worlds.map((w, k) => watch(w, TIME_ORDER[k] === 'A/A' ? null : RULES[TIME_ORDER[k]]));
  await advance(worlds, 30);
  const early = await batches(worlds);
  const late = await batches(worlds);
  await advance(worlds, 0);
  const held: string[] = [];
  for (const [k, w] of worlds.entries()) await assertFewHeld(w, { label: `${label} ${TIME_ORDER[k]}` }).catch((e: Error) => held.push(e.message));
  await control(label, worlds[0], worlds[1], watches[0], watches[1]);
  const ends = await Promise.all(scenes.map((s) => energy(s.world, s.floorY, s.floorHalf)));
  for (const w of worlds) w.destroy();
  if (held.length) throw new Error(held.join('; '));
  const base = [median(early.ms[0]), median(late.ms[0])];
  const aa = TIME_ORDER.indexOf('A/A');
  const aaOff = Math.max(Math.abs(median(early.ms[aa]) / base[0] - 1), Math.abs(median(late.ms[aa]) / base[1] - 1));
  console.log(`\n### ${label}, time pass (${load()}, other GPU jobs ${gpuJobs()})${aaOff > 0.01 ? ' — A/A off by more than 1%: timings do not count (clash counts and cap paths do)' : ''}`);
  console.log(`early batches start at steps ${early.from.join(', ')}; shipped's early batches ${early.ms[0].map(f3).join(' ')} ms/step`);
  console.log('| rule | early | late | early batches ÷ shipped\'s | readbacks with clashes: step:bodies (colours/cap) | growth branch | shrink branch | lost at 330 (through, off the edge) |');
  console.log('|---|---|---|---|---|---|---|---|');
  for (const [k, name] of TIME_ORDER.entries()) {
    const wt = watches[k], p = capPath(wt);
    const clashing = wt.reads.filter((r) => r.clashes > 0).map((r) => `${r.step}:${r.clashes}(${r.used}/${r.cap[0]})`);
    console.log(`| ${name} | ${f3(median(early.ms[k]) / base[0])} | ${f3(median(late.ms[k]) / base[1])} | ${early.ms[k].map((m, r) => f3(m / early.ms[0][r])).join(' ')} | ${clashing.join(' ') || '-'} | ${p.grows} | ${p.shrinks} | ${ends[k].lost} (${ends[k].through}, ${ends[k].off}) |`);
  }
  return aaOff <= 0.01;
}
async function time(label: string, make: () => Promise<Scene>): Promise<void> {
  if (await timeOnce(label, make)) return;
  if (await timeOnce(`${label}, again`, make)) return;
  console.log(`${label}: timings dropped (A/A off by more than 1% twice)`);
}

// --- Sleep -------------------------------------------------------------------------------------

async function sleepRun(label: string, make: (sleep: boolean) => Promise<World>, steps: number): Promise<void> {
  const worlds = [await make(true), await make(false)];
  if (!worlds[0].solver.sleeping || worlds[1].solver.sleeping) throw new Error(`${label}: sleep not as asked`);
  const watches = worlds.map((w) => watch(w, null));
  await advance(worlds, steps);
  const held: string[] = [];
  for (const [k, w] of worlds.entries()) await assertFewHeld(w, { label: `${label} ${k ? 'off' : 'on'}` }).catch((e: Error) => held.push(e.message));
  for (const w of worlds) w.destroy();
  if (held.length) throw new Error(held.join('; '));
  console.log(`\n### ${label}, shipped rule, sleep on and off, ${steps} steps waiting every 10 (${load()}, other GPU jobs ${gpuJobs()})`);
  for (const [k, wt] of watches.entries()) {
    const p = capPath(wt);
    const reads = wt.reads.filter((r) => r.branch !== 'none' || r.step % 300 === 0).map((r) => `${r.step} u${r.used} c${r.cap[0]}→${r.cap[1]} r${r.rounds[0]}→${r.rounds[1]}${k ? '' : ` s${r.sleeping}`}`);
    // Steps (from the first growth) with the cap above what a shrink would leave (used + 3 at the read before)
    const firstGrow = wt.reads.find((r) => r.branch === 'grow')?.step ?? Infinity;
    let above = 0, after = 0, blocked = 0;
    for (const r of wt.reads) {
      if (r.step <= firstGrow) continue;
      after++;
      if (r.cap[1] > r.used + COLOR_SPARE) { above++; if (r.sleeping > 0) blocked++; }
    }
    const firstSleep = wt.reads.find((r) => r.sleeping > 0)?.step;
    console.log(`sleep ${k ? 'off' : 'on'}: cap at the end ${wt.capAt[wt.capAt.length - 1]}, rounds ${wt.roundsAt[wt.roundsAt.length - 1]}; first readback with bodies asleep ${firstSleep ?? '-'}; readbacks after the first growth (${firstGrow === Infinity ? 'none' : firstGrow}) with the cap above used + 3: ${above} of ${after}${k ? '' : ` (${blocked} of them with bodies asleep)`}`);
    console.log(`  growth: ${p.grows}`);
    console.log(`  shrink: ${p.shrinks}`);
    console.log(`  reads (changes, and every 300th; u used, c cap, r rounds${k ? '' : ', s asleep'}): ${reads.join('; ')}`);
  }
}

console.log(`colour cap clash scenes, M4 Max (${load()}, other GPU jobs ${gpuJobs()})`);
for (const [name, make] of [['pour', pour], ['hub', hub], ['cloth', cloth]] as const) {
  if (has(name, 'Count')) await count(name, make);
  if (has(name, 'Time')) await time(name, make);
}
if (parts.includes('roomy')) {
  COUNT_ORDER = ['shipped', 'copy', 'roomy'];
  TIME_ORDER = ['shipped', 'copy', 'roomy', 'A/A'];
  await count('pour, roomy', pour);
  await time('pour, roomy', pour);
}
async function sleepCost(label: string, make: () => Promise<World>): Promise<void> {
  const worlds = [await make(), await make(), await make()];
  const watches = worlds.map((w) => watch(w, null));
  await advance(worlds, 900);
  const s = worlds[1].solver as unknown as Inner;
  const last = watches[1].reads[watches[1].reads.length - 1];
  const caps = worlds.map((w) => (w.solver as unknown as Inner).colorCap);
  s.colorCap = last.used + COLOR_SPARE;
  const { ms } = await batches(worlds);
  await advance(worlds, 0);
  const held: string[] = [];
  for (const [k, w] of worlds.entries()) await assertFewHeld(w, { label: `sleepCost ${k}` }).catch((e: Error) => held.push(e.message));
  const after = worlds.map((w) => (w.solver as unknown as Inner).colorCap);
  for (const w of worlds) w.destroy();
  if (held.length) throw new Error(held.join('; '));
  const m = ms.map(median);
  console.log(`\n### sleepCost: ${label}, sleep on, 900 steps then 5 rounds of 30 (${load()}, other GPU jobs ${gpuJobs()})`);
  console.log(`last readback before: used ${last.used}, asleep ${last.sleeping}; caps ${caps.join(', ')} → World 1 set to ${last.used + COLOR_SPARE}; caps after the batches ${after.join(', ')}`);
  console.log(`median ms a step: ${m.map(f3).join(', ')}; World 1 ÷ World 0 ${f3(m[1] / m[0])} (batches ${ms[1].map((x, r) => f3(x / ms[0][r])).join(' ')}); A/A ${f3(m[2] / m[0])}${Math.abs(m[2] / m[0] - 1) > 0.01 ? ' — A/A off by more than 1%: does not count' : ''}`);
}
if (parts.includes('sleepCost')) await sleepCost('box pour 4,096, seed 39', () => boxes(39, true));
if (parts.includes('sleepCostCompounds')) await sleepCost('compounds 2,000, seed 2002', () => compounds(2002, true));
if (parts.includes('sleep')) {
  await sleepRun('compounds 2,000, seed 2002', (sleep) => compounds(2002, sleep), 1800);
  await sleepRun('box pour 4,096, seed 39', (sleep) => boxes(39, sleep), 1800);
}
