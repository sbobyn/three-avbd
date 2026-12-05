// The colour cap's growth and shrink (STE-3766, measurement only): how often the cap overshoots the colours a scene
// settles at, what that costs, what the cap protects against, and what other growth or shrink rules would cost. The
// solver is unchanged: GpuSolver3D.adaptColors (public; World calls it on its counters readbacks through `adapt`) is
// replaced per World instance from here. M4 Max only; nothing here says anything about an M1 or a GTX 1080.
//
// The rule as shipped (GpuSolver3D.adaptColors, main 4202dbc): on a readback, `used` colours in use and `clashes`
// bodies left pending (a body whose smallest free colour is at or over the cap takes the cap's last colour, marked
// pending; a colour holding pending bodies is dispatched on 64 threads, its chunks one after another: deferred, a time
// cost, not a race). On clashes the Jones-Plassmann rounds double (to 32 at most). On clashes or fewer than 2 spare
// colours the cap grows to max(used + COLOR_SPARE + 2, cap + 4) (COLOR_SPARE 3). Else, three quiet readbacks in a row
// (used + 5 < cap, or rounds above the least, 4) shrink it to used + 3 and the rounds by 4. While bodies sleep, no
// shrink. So a growth sets the cap 2 above where a shrink later leaves it, by its `used + 5` term alone: in the
// overshoot seen (cap 5, used 4: 5 - 4 < 2) both terms give 9.
//
// Rules, each a World of its own (the A/A is the shipped rule again):
//   shipped   the solver's own method;
//   copy      this script's copy of it, the same constants: the control, which must match shipped bit for bit (every
//             cap and rounds change at the same step, the body buffer identical at the end), or the run stops;
//   g2lit     growth max(used + 5, cap + 2): "+2" read literally;
//   g2        growth max(used + 3, cap + 2): no headroom over the spare, a step of 2;
//   g1        growth max(used + 3, cap + 1);
//   fs        the shipped growth, shrink at the first quiet readback (instead of the third).
// Rounds and the sleep rule are the shipped ones in every rule.
//
// Scenes, default settings (sleep off in all: World.sleep is off by default, so the wait on the sleep read in flight
// that #339 / STE-3759 added never engages here; the script checks solver.sleeping):
//   compounds  the compounds page's 2,000 pour (examples/compounds-scene.ts; placement seeds 2000-2005, 2000 the
//              page's own), without `ccd`; and with `ccd` (minSpeed 4.8) for seeds 2000 and 2002, the two Worlds in which
//              STE-3746 saw the overshoot (2000 with ccdTurnCompounds, 2002 without: both are `ccd` pours);
//   boxes      4,096 boxes poured into a closed box room (scripts/ccd-cost.ts' box pour, boxes only), seeds 37, 38, 39;
//   pile       scripts/ccd-cost.ts' pile: 10,000 boxes in 16 layers falling onto a floor, generator states 1 and 2;
//   cloth      the cloth pile page's start (examples/cloth-pile-scene.ts): 8 sheets of 1,024 particles, self-collision.
// Protocol (as ccd-cost.ts): the Worlds stepped in lockstep to step 30 (waiting every 10 steps, so readbacks land),
// then timed interleaved, 30 steps a batch with the queue drained, one batch per World per round: an early window of 5
// rounds (steps 31-180) and a late one (181-330). Ratio: a rule's median batch time over the shipped World's. A scene
// whose A/A is off by more than 1% in either window is run again once, then dropped and reported. In the timed windows
// a readback lands about once a batch (30 steps; every 10 in the lead-in), as in any loop that waits for the GPU that
// seldom; a page waits every frame. Load averages are printed per scene.
// Per World: every readback's used, clashes, tail bodies and the cap and rounds before and after; the settled cap (at
// step 330) and the share of steps 1-330 above it; host ms inside step() by cap value (the encoding: a colour is a
// dispatch per iteration); readbacks with clashes and the clashes they counted. For the shipped World, also its batch
// times with the cap above the settled one against those at it (the same World, different phases of the scene: a
// rough reading; the rules' ratios at the same steps are the cleaner one).
//
// Predictions, stated before the first run (2026-12-05):
//   P1 every growth overshoots: the cap a growth sets is 2 above what the next shrink leaves (unless `used` rises), for
//      3 quiet readbacks (about 90 steps in the timed windows, 30 in the lead-in). So the overshoot is as common as
//      growth: in the pours, growths after the first shrink in at least half of the Worlds; in the cloth pile, at least
//      one; in the pile, at least one while it lands.
//   P2 cost while high: about 1.3% a step per colour over the settled cap in the compounds pour (STE-3746: 9 against 6
//      cost about 4%), less in the pile and box pour (their solves are a larger share of the step), host ms by cap
//      rising about 0.03 ms per colour.
//   P3 g2lit: the same cap changes as shipped in most growths (the `used + 5` term decides), so its ratios within the
//      A/A's.
//   P4 g2 and g1: almost always the same as each other (used + 3 decides); no overshoot; a growth that a readback later
//      finds short (cap - used < 2 again or clashes) about as often as `used` rises by 2 or more between readbacks: some
//      more readbacks with clashes than shipped in the falling pours, none at rest. Time: within ±2% of shipped,
//      faster by up to the P2 cost where shipped overshoots.
//   P5 fs: the overshoot lasts one readback; the rounds also drop sooner (by 4 a shrink), so more readbacks with
//      clashes than shipped in the falling pours, and more grow/shrink pairs. Time within ±2% of shipped.
//   What the cap protects against: clashes at the readbacks before a growth, in the tens of bodies in the pours
//      (deferred to the serial colour); their cost cannot be isolated from the windows, only seen as the rules' ratios.
//
// First run (2026-12-05), stopped after two compounds seeds for two reporting faults, no rule or scene changed: (1) it
// listed as growths the shrink branch raising the cap (a shrink sets used + 3, above the cap when the rounds, not the
// colours, voted for it: 6 → 7 with rounds 12 → 8); readbacks are now split by branch, the growth branch being clashes
// or fewer than 2 spare colours. (2) host ms by cap counted the first step's pipeline compilation (1.3-2.3 ms a step
// in the first 60); now steps from 31 only. Its figures so far: control matched; seeds 2000 and 2001 without ccd had
// no readback with clashes and no growth branch at all.
//
// Second run (2026-12-05): the compounds scenes done; the box pour stopped it, every World holding 42 of 330 steps
// (contact storage grew between readbacks that a 30-step batch does not let land). The box pour and the pile now start
// with per-body storage (pairs 8, manifolds 6, contacts 24), a scene change only; run again for those and the cloth.
//
// Third run (2026-12-05, load averages 25-41: another session's work, not a quiet slot): no readback in any World of
// any scene counted a clash; every growth was the spare test's. So the side of the trade the cap protects (bodies
// deferred to the serial colour) was not seen. Added after it: a rule meant to clash, to measure that side, on the
// scenes where the shipped cap overshot (compounds seed 2002, box pour seed 39, the cloth pile):
//   tight     growth max(used + 1, cap + 1), shrink to used + 1 (one spare colour instead of three; the shipped tests).
// Predictions, before its run: readbacks with clashes in the falling pours and the cloth (tens of bodies each), the
// rounds doubling with them; its contacts differ from shipped (the colouring changes, so the order); time: fewer
// colours save about 0.08-0.2 ms a step (the host cost per colour measured), the serial clashing colour costs more,
// so the early windows 5-20% slower than shipped where it clashes, the same or faster where it does not.
// Fourth run (2026-12-05, tight only, load averages 7-15: not a quiet slot): the tight rule counted no clash of its own
// in any scene (missed: tens predicted); its contacts at 330 equal shipped's (missed: predicted to differ); faster
// where it did not clash (right): compounds 2002 0.966 / 0.971, box pour 39 0.975 / 0.990. The cloth pile dropped
// (the A/A's late window 0.983 and 0.980); in its first attempt the shipped, copy and tight Worlds made no change at
// step 30 and at step 60 counted 5 clashes with the cap still at its start value 8 (8 in use): the only clashes seen
// in any run, before any growth, shared by the rule meant to clash and the shipped one.
//
//   node --experimental-transform-types --no-warnings scripts/colour-cap.ts [scenes] [rules]
// `rules`: a comma list from shipped, copy, g2lit, g2, g1, fs, tight (default all but tight); shipped, copy and the A/A
// are always run. `scenes` may also name compounds2002, boxes39.
// `scenes`: a comma list of compounds, compoundsCcd, boxes, pile, cloth (default all).

import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { DROP, groundHeights, JITTER, KINDS, MIX, PILE, PITCH, pileLayout, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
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
const scenes = (process.argv[2] ?? 'compounds,compoundsCcd,boxes,pile,cloth').split(',');
const per = 30, rounds = 5, minSpeed = 4.8;
const COLOR_SPARE = 3;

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

// --- Scenes ------------------------------------------------------------------------------------

const heights = groundHeights();
const areaTop = (h: ArrayLike<number>, x: number, z: number, r: number) => {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
  let top = -Infinity;
  for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, h[i * n + j]);
  return top;
};
const COMPOUND_STORAGE = { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 16, staged: 4 } } as const;
/** The compounds page's pour (buildCompounds' placement), its generator seeded with `seed`. */
async function compounds(seed: number, ccd: boolean): Promise<World> {
  const count = 2000, { columns, half } = pileLayout(count), n = TERRAIN.samples;
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), storage: COMPOUND_STORAGE, ...(ccd ? { ccd: { minSpeed } } : {}) });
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
const axisAngle = (axis: number[], a: number): Quat => {
  const l = Math.hypot(axis[0], axis[1], axis[2]), s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};
/** Box scenes' storage from the start, so the timed batches hold no steps waiting for it to grow. */
const BOX_STORAGE = { growth: 'adaptive', perBody: { pairs: 8, manifolds: 6, contacts: 24 } } as const;
/** scripts/ccd-cost.ts' box pour, boxes only: 4,096 boxes into a closed box room. */
async function boxes(seed: number): Promise<World> {
  const N = 4096, half = 4;
  const world = await World.create({ device: gpu, maxBodies: N + 8, storage: BOX_STORAGE });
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
/** scripts/ccd-cost.ts' pile: 10,000 boxes in 16 layers over a floor, its generator started at `state`. */
async function pile(seed: number): Promise<World> {
  const [n, layers] = [25, 16];
  const world = await World.create({ device: gpu, maxBodies: n * n * layers + 1, storage: BOX_STORAGE });
  world.addBox({ size: [400, 1, 400], position: [0, 0, 0], fixed: true });
  let state = seed;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const size: Vec3 = [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()];
    const position: Vec3 = [i * 1.2 + 0.2 * rnd(), 1 + k * 0.9, j * 1.2 + 0.2 * rnd()];
    const a = 0.3 * rnd();
    world.addBox({ size, position, rotation: [0, Math.sin(a / 2), 0, Math.cos(a / 2)] });
  }
  return world;
}
/** The cloth pile page's start: 8 sheets. */
async function cloth(): Promise<World> {
  const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START) });
  buildClothPile(world, CLOTH_START);
  return world;
}

// --- Rules -------------------------------------------------------------------------------------

interface Rule { grow: (used: number, cap: number) => number; votes: number; spare?: number }
const RULES: Record<string, Rule | null> = {
  shipped: null,
  copy: { grow: (used, cap) => Math.max(used + COLOR_SPARE + 2, cap + 4), votes: 3 },
  g2lit: { grow: (used, cap) => Math.max(used + COLOR_SPARE + 2, cap + 2), votes: 3 },
  g2: { grow: (used, cap) => Math.max(used + COLOR_SPARE, cap + 2), votes: 3 },
  g1: { grow: (used, cap) => Math.max(used + COLOR_SPARE, cap + 1), votes: 3 },
  fs: { grow: (used, cap) => Math.max(used + COLOR_SPARE + 2, cap + 4), votes: 1 },
  tight: { grow: (used, cap) => Math.max(used + 1, cap + 1), votes: 3, spare: 1 },
};
const chosen = (process.argv[3] ?? 'g2lit,g2,g1,fs').split(',').filter((r) => r in RULES && r !== 'shipped' && r !== 'copy');
const ORDER = ['shipped', 'copy', ...chosen, 'A/A'];

/** The solver's private fields the copy reads and writes (the same names; GpuSolver3D.adaptColors). */
type Inner = {
  colorCap: number; colorRounds: number; shrinkVotes: number; tailBodies: number; fixedColors: unknown;
  sleepStage: unknown; sleepingAtLastRead: number; rotatingCompaction: boolean;
};
/** GpuSolver3D.adaptColors with the rule's growth and shrink votes; every other line as shipped. */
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

interface Read { step: number; branch: 'grow' | 'shrink' | 'none'; used: number; clashes: number; tail: number; cap: [number, number]; rounds: [number, number] }
interface Watch { reads: Read[]; capAt: number[]; hostByCap: Map<number, { ms: number; n: number }> }
/** Installs the rule (or wraps the shipped method) and logs every readback and every step's cap and host time. */
function watch(w: World, rule: Rule | null): Watch {
  const s = w.solver as unknown as Inner & { adaptColors(c: GpuCounters3D): void };
  const out: Watch = { reads: [], capAt: [], hostByCap: new Map() };
  const shipped = s.adaptColors.bind(s);
  s.adaptColors = (c: GpuCounters3D) => {
    const before = [s.colorCap, s.colorRounds];
    if (rule) adaptWith(s, rule, c);
    else shipped(c);
    // The branch taken (adaptColors' own tests; a held step's readback adapts nothing)
    const branch = c.stepHeld ? 'none' : c.clashes > 0 || before[0] - c.colors < 2 ? 'grow' : s.colorCap !== before[0] || s.colorRounds !== before[1] ? 'shrink' : 'none';
    out.reads.push({ step: w.stepCount, branch, used: c.colors, clashes: c.clashes, tail: c.tailBodies ?? -1, cap: [before[0], s.colorCap], rounds: [before[1], s.colorRounds] });
  };
  const step = w.step.bind(w);
  w.step = (...args: Parameters<World['step']>) => {
    const cap = s.colorCap;
    const t = performance.now();
    const r = step(...args);
    if (w.stepCount >= 31) {
      const h = out.hostByCap.get(cap) ?? { ms: 0, n: 0 };
      h.ms += performance.now() - t; h.n++;
      out.hostByCap.set(cap, h);
    }
    out.capAt[w.stepCount] = cap;
    return r;
  };
  return out;
}

// --- Timing ------------------------------------------------------------------------------------

const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
/** `rounds` rounds of one 30-step batch per World, interleaved; per World its batch means and their first steps. */
async function time(worlds: World[]): Promise<{ ms: number[][]; from: number[] }> {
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

const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const f3 = (x: number) => x.toFixed(3);

async function run(label: string, make: () => Promise<World>): Promise<boolean> {
  const worlds: World[] = [];
  for (let k = 0; k < ORDER.length; k++) worlds.push(await make());
  if (worlds.some((w) => w.solver.sleeping)) throw new Error(`${label}: a World sleeps; this script assumes sleep off`);
  const watches = worlds.map((w, k) => watch(w, ORDER[k] === 'A/A' ? null : RULES[ORDER[k]]));
  await advance(worlds, 30);
  const early = await time(worlds);
  const late = await time(worlds);
  await advance(worlds, 0);
  const held: string[] = [];
  for (const [k, w] of worlds.entries()) await assertFewHeld(w, { label: `${label} ${ORDER[k]}` }).catch((e: Error) => held.push(e.message));
  // The control: the copy changes the cap and rounds at the same readbacks as the shipped method, and ends bit for bit
  const [b0, b1] = [await worlds[0].solver.readBodies(), await worlds[1].solver.readBodies()];
  const sameReads = JSON.stringify(watches[0].reads) === JSON.stringify(watches[1].reads);
  const sameBodies = b0.length === b1.length && b0.every((x, i) => Object.is(x, b1[i]));
  const contacts = await Promise.all(worlds.map((w) => w.solver.readCounters().then((c) => c.contacts)));
  for (const w of worlds) w.destroy();
  if (!sameReads || !sameBodies) throw new Error(`${label}: the copy differs from the shipped method (reads ${sameReads}, bodies ${sameBodies}): stop`);
  if (held.length) throw new Error(held.join('; '));

  const base = [median(early.ms[0]), median(late.ms[0])];
  const aa = ORDER.indexOf('A/A');
  const aaOff = Math.max(Math.abs(median(early.ms[aa]) / base[0] - 1), Math.abs(median(late.ms[aa]) / base[1] - 1));
  console.log(`\n### ${label} (${load()})${aaOff > 0.01 ? ' — A/A off by more than 1%: does not count' : ''}`);
  console.log('| rule | early | late | settled cap | steps above it (1-330) | growth branch: step used/clashes/tail cap a→b rounds a→b | shrink branch: step used cap a→b rounds a→b | readbacks with clashes, clashes | contacts at 330 |');
  console.log('|---|---|---|---|---|---|---|---|---|');
  for (const [k, name] of ORDER.entries()) {
    const wt = watches[k];
    const settled = wt.capAt[wt.capAt.length - 1];
    let above = 0;
    for (let st = 1; st < wt.capAt.length; st++) if (wt.capAt[st] > settled) above++;
    const grows = wt.reads.filter((r) => r.branch === 'grow').map((r) => `${r.step} ${r.used}/${r.clashes}/${r.tail} ${r.cap[0]}→${r.cap[1]} ${r.rounds[0]}→${r.rounds[1]}`);
    const shrinks = wt.reads.filter((r) => r.branch === 'shrink').map((r) => `${r.step} ${r.used} ${r.cap[0]}→${r.cap[1]} ${r.rounds[0]}→${r.rounds[1]}`);
    const clashing = wt.reads.filter((r) => r.clashes > 0);
    console.log(`| ${name} | ${f3(median(early.ms[k]) / base[0])} | ${f3(median(late.ms[k]) / base[1])} | ${settled} | ${above} of ${wt.capAt.length - 1} | ${grows.join('; ') || '-'} | ${shrinks.join('; ') || '-'} | ${clashing.length}, ${clashing.reduce((a, r) => a + r.clashes, 0)} | ${contacts[k]} |`);
  }
  // Host ms inside step() by cap, and the shipped World's batches above its settled cap against those at it
  const host = (k: number) => [...watches[k].hostByCap.entries()].sort((a, b) => a[0] - b[0]).map(([cap, h]) => `${cap}: ${f3(h.ms / h.n)} (${h.n})`).join(', ');
  console.log(`host ms per step() by cap (steps from 31): ${['shipped', 'g2', 'fs', 'tight'].filter((r) => ORDER.includes(r)).map((r) => `${r} ${host(ORDER.indexOf(r))}`).join('; ')}`);
  const settled0 = watches[0].capAt[watches[0].capAt.length - 1];
  const hi: number[] = [], at: number[] = [];
  for (const t of [early, late]) t.from.forEach((s0, r) => {
    const caps = watches[0].capAt.slice(s0, s0 + per);
    (caps.filter((c) => c > settled0).length > per / 2 ? hi : at).push(t.ms[0][r]);
  });
  console.log(`shipped batches above its settled cap ${settled0}: ${hi.length} (median ${hi.length ? f3(median(hi)) : '-'} ms/step), at it ${at.length} (median ${at.length ? f3(median(at)) : '-'}): ${hi.length && at.length ? f3(median(hi) / median(at)) : '-'} (different phases of the scene)`);
  return aaOff <= 0.01;
}

async function scene(label: string, make: () => Promise<World>): Promise<void> {
  if (await run(label, make)) return;
  if (await run(`${label}, again`, make)) return;
  console.log(`${label}: dropped (A/A off by more than 1% twice)`);
}

console.log(`colour cap rules, M4 Max, ${rounds} rounds of ${per} steps per window (${load()})`);
if (scenes.includes('compounds')) for (const seed of [2000, 2001, 2002, 2003, 2004, 2005]) await scene(`compounds 2,000, seed ${seed}`, () => compounds(seed, false));
if (scenes.includes('compoundsCcd')) for (const seed of [2000, 2002]) await scene(`compounds 2,000 with ccd, seed ${seed}`, () => compounds(seed, true));
if (scenes.includes('boxes')) for (const seed of [37, 38, 39]) await scene(`box pour 4,096, seed ${seed}`, () => boxes(seed));
if (scenes.includes('pile')) for (const seed of [1, 2]) await scene(`pile 10,000, state ${seed}`, () => pile(seed));
if (scenes.includes('cloth')) await scene('cloth pile, 8 sheets', cloth);
if (scenes.includes('compounds2002')) await scene('compounds 2,000, seed 2002', () => compounds(2002, false));
if (scenes.includes('boxes39')) await scene('box pour 4,096, seed 39', () => boxes(39));
