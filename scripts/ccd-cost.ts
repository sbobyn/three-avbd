// What continuous collision's first slice costs a step (STE-3343 WC-12, src/avbd3d/gpu/wgsl-ccd.ts; FINDINGS
// 2026-12-04 "Continuous collision, first slice"): the same scene made twice, without `ccd` and with
// `ccd: { minSpeed }`, stepped in lockstep, then timed in batches of `per` steps with the queue drained, interleaved
// over `rounds` rounds; per World the median ms per step and the spread (min-max of the batch means).
//
//   pile 10k      the 10,000-box pile of scripts/sleep-world.ts (no sleep), timed settled (at rest; at step 3,600 or
//                 so, after the tall stack has finished shedding boxes)
//   mesh pour     tests-gpu/box-hull-mesh.gpu.test.ts' scale case: 2,048 boxes and 2,048 hulls poured into a closed
//                 room of 10,800 triangles, timed while falling (from step 30) and settled (from step 900, at rest)
//   box pour      the same in a room of six fixed boxes (where this slice's speculative contacts act)
//   compounds     the compounds page's pour (examples/compounds-scene.ts) of 2,000 or 10,000 on its terrain, timed
//                 while falling (from step 30) and settled (from step 600, all but 0.5% at rest; WC-13 slice 2, compounds
//                 as movers).
//                 Storage starts at storage.perBody COMPOUND_STORAGE, past the pour's demand: grown on demand, the
//                 falling window's untimed waits come too late and 18 of its 90 timed steps were held (STE-3746)
//   turn2k, turn10k  (STE-3746, WorldOptions.ccdTurnCompounds) the compounds pour of 2,000 or 10,000, three Worlds all
//                 with `ccd`: without the compound turn check, with it, and without it again (the A/A control), timed
//                 while falling (from step 30, one round). Bound fixed with the lead before any run (2026-12-05): with /
//                 without ≤ 1.02 a step, measured on a quiet GPU only. First measured 2026-12-05 (4 runs at 2,000:
//                 1.042, 1.026, 1.030, 1.044, A/A within 1%; not a confirmed quiet slot): a miss. The lead's ruling the
//                 same day: one rewrite, then 4 runs at 2,000 with this protocol (5 rounds, minSpeed 4.8); a run whose
//                 A/A is off by more than 1% does not count. Expected before the rewrite's runs: each point cost 3
//                 quaternion rotations (its part's turn, then the body's start and end rotations); now the normal is
//                 turned into the body's frame twice per manifold and into each part's twice per part, and a point
//                 costs 2 dot products (a three-box L: 72 rotations a manifold before, 8 and 48 dots after). If that
//                 arithmetic is most of the 0.10-0.17 ms, the ratio becomes 1.005-1.015; if it stays ≥ 1.02, the rest
//                 is reads or divergence. Measured after the rewrite (2026-12-05, 4 runs, every A/A within 1%): 1.048,
//                 1.039, 1.026, 1.038. Missed again; the expectation was wrong (the arithmetic was not the cost).
//   where2k       (STE-3746, measurement only, the lead's request 2026-12-05) where the compound turn check's cost goes.
//                 Six Worlds of the 2,000 compounds pour, all with `ccd`: without the path; with it; three script-only
//                 variants of its turn module (patched as the device compiles it, never in src/); and the A/A control.
//                   gateoff   a compound returns right after its record and its gate are read (never passes it): the
//                             path's fixed cost per compound thread, and no push;
//                   nopush    the gate and the whole walk as shipped, the depth computed and compared with a runtime
//                             value it never equals, so nothing is pushed;
//                   walkonly  the gate and the manifold walk (plane search included), without the part points.
//                 The three variants push nothing, so they keep the trajectory of the World without the path. Timed as
//                 turn2k (from step 30, 5 rounds of 30 steps, minSpeed 4.8; the A/A: a run whose A/A is off by more
//                 than 1% does not count), then a late window (the next 5 rounds, steps 181-330: the page's pour last
//                 passes the gate at step 83). Then the GPU's own times per phase (timestamp-query, profileNextStep),
//                 fresh Worlds, every step from 31 to 180 profiled one World at a time: collision and solve (the turn
//                 check is in the solve phase).
//                 Candidates and what each predicts, stated before the first run (2026-12-05):
//                   C1 a fixed cost per compound thread (its record header read and its gate, where it returned at the
//                      shape test before): gateoff costs as the path; the late window as the early one.
//                   C2 the gated compounds' walk (a serial, latency-bound loop: adjacency, manifold, contacts for the
//                      plane, part records; the slowest thread sets the pass): gateoff ≈ 1.00, nopush ≈ the path,
//                      walkonly between; the late window ≈ 1.00; per phase, solve up by 0.10-0.19 ms, collision same.
//                   C3 the changed trajectory (+0.1-0.2% contacts): the three variants ≈ 1.00 and only the path above;
//                      per phase, collision up too.
//                   C4 more reads in the staged emit path for compound contacts: none expected, the option changes
//                      only the turn module and its bind group (the other modules' text is pinned unchanged); per
//                      phase, collision the same.
//                   C5 a branch that defeats an optimisation in the surrounding loop: cost with the gate never true
//                      (gateoff), as C1.
//                 Expected: C2 (gateoff ≤ 1.01, nopush 1.03-1.05, late window ≤ 1.01).
//                 Added after the first run (2026-12-05: the three variants ≈ 1.00, only the path that pushes costs,
//                 and its GPU passes rise less than its wall time): per World after each window, its colour cap and
//                 rounds and its storage (pairs, manifolds, contacts, staging), and the host time inside step()
//                 calls (encode and submit) per step of the window; the colour cap with its value at each step change.
//                 Measured (2026-12-05, 4 runs, M4 Max, GPU jobs 0, load averages 4.8-9.1 over 1 min, 13-19 over 5;
//                 every A/A within 1%, all count): early window, the path 1.049, 1.042, 1.041, 1.043; gateoff 0.992-
//                 1.002, nopush 1.001-1.003, walkonly 0.994-1.006. Late window, the path 1.014-1.024, the variants
//                 0.995-1.010. C2 was wrong and C3 holds: the turn check's own work costs within the A/A, and only the
//                 World that is pushed pays. Its colouring adapts differently: at the readback at step 121 its colour
//                 cap grows from 5 to 9 (6 in every other World) and its rounds stay at 12 (8), 7 against 6 from step
//                 211; host time in step() 0.86-0.87 ms against 0.76-0.77 (late 0.89-0.91 against 0.76-0.79), the GPU's
//                 solve phase +0.01-0.03 ms (steps 31-90) and +0.08-0.10 ms (91-180), collision the same within noise
//                 (C4: none). The same in all four runs.
//   seeds2k       (STE-3746) bound 8 over six pour seeds: protocol set 2026-12-05 by the lead after the single-seed
//                 figures were seen; bound unchanged. The 2,000 pour as turn2k (its terrain, kinds and layout), its
//                 placement generator seeded with 2000 (the page's own: buildCompounds seeds it with the count; the
//                 same draws, so seed 2000 is the pour timed above) and 2001, 2002, 2003, 2004, 2005. Per seed three
//                 Worlds with `ccd` (without the path, with it, without again: the A/A), the windows of where2k (early
//                 from step 30, late the next 5 rounds), 5 rounds of 30 steps, minSpeed 4.8. A seed whose A/A is off
//                 by more than 1% in either window is run again once, then dropped and reported. Per seed: with /
//                 without in both windows, every change of colour cap and colour rounds (the step it is seen after)
//                 with and without, and contacts. Bound 8 under this protocol: the median of the early-window ratios
//                 ≤ 1.02 and no more than two seeds above 1.03, both.
//                 Prediction, stated before the first run: systematic (pushes make transient deep pairs that need more
//                 colours) predicts the pushed World's cap above the other's in at least 5 of 6 seeds and never below;
//                 a draw predicts it above in about as many seeds as below or equal. I expect a draw: the pushed
//                 World's contacts differ by 0.15%, and the 10,000 pour came out 0.960. So: above in at most 3 seeds,
//                 the median early ratio 1.00-1.02; whether no more than two seeds exceed 1.03, I cannot call.
//                 Measured (2026-12-05, all six counted): early 1.046, 0.995, 0.963, 0.991, 1.007, 1.001; median 0.998,
//                 one above 1.03: met under this protocol. The cap: higher with the path in 2 seeds, lower in 2, the
//                 same in 2 (a draw, as predicted; the median a little under the predicted range).
//   platform10k   scripts/kinematic-mesh-scale.ts' moving platform: 10,000 boxes in columns of four on a 42 m mesh
//                 platform moved by moveTo along x(t) = 2 (1 - cos 2πt/8), timed moving after 120 steps of settling
//                 (STE-3734: fixed bodies' velocities enter every pad against them)
//
// "Settled" means at rest: every dynamic body under 5 cm/s (all but 0.5% for the compounds, see below), checked every
// 300 steps (the run fails if a scene is not at rest by step 6,000). Untimed steps wait for the GPU every 10, so the World's counters readback lands and contact
// storage grows (STE-3746, 2026-12-04: before, the lead-in never waited, and 543 of the pile's first 600 steps were
// held, its "settled" rows timing a pile frozen mid-fall; docs/FINDINGS.md "Step loops that never let a readback
// land"). Each row ends with the World's held steps (lead-in / timed); more than 1% of its steps held fails the run.
// Stepping, rest and the held check are scripts/held-guard.ts' (advance, atRest, assertFewHeld).
//
// Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/ccd-cost.ts [minSpeed] [rounds] [scenes]
//
// `scenes` is a comma list of pile, mesh, box, compounds2k, compounds10k, turn2k, turn10k, where2k, seeds2k and
// platform10k (default: pile, mesh, box).

import { buildCompounds, DROP, groundHeights, JITTER, KINDS, MIX, PILE, PITCH, pileLayout, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
import type { StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { addHullAt, hullOf, hullPoints } from '../tests-gpu/poly-oracle.ts';
import { gridMesh, random, roomMesh } from '../tests/helpers/meshes.ts';
import { advance, assertFewHeld, atRest, type Moving } from './held-guard.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const minSpeed = Number(process.argv[2] ?? 2);
const rounds = Number(process.argv[3] ?? 5);
const scenes = (process.argv[4] ?? 'pile,mesh,box').split(',');
const per = 30;

async function pile(ccd: boolean): Promise<World> {
  const [n, layers] = [25, 16];
  const world = await World.create({ device: gpu, maxBodies: n * n * layers + 1, ...(ccd ? { ccd: { minSpeed } } : {}) });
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
  return world;
}

const axisAngle = (axis: number[], a: number): Quat => {
  const l = Math.hypot(axis[0], axis[1], axis[2]);
  const s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};

async function pour(walls: 'mesh' | 'box', ccd: boolean): Promise<World> {
  const N = 4096, half = 4;
  const world = await World.create({ device: gpu, maxBodies: N + 8, ...(ccd ? { ccd: { minSpeed } } : {}) });
  if (walls === 'mesh') world.addStaticMesh(roomMesh([2 * half, 2 * half, 2 * half], 30), { friction: 0.4 });
  else {
    for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
      const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
      size[a] = 1;
      const position: Vec3 = [0, 0, 0];
      position[a] = s * (half + 0.5);
      world.addBox({ size, position, fixed: true, friction: 0.4 });
    }
  }
  const shapes = Object.entries(hullPoints()).filter(([name]) => name !== 'tetrahedron').map(([, p]) => hullOf(p, 0.25));
  const rand = random(37);
  const bodies: Body[] = [];
  for (let k = 0; k < N; k++) {
    const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const position: Vec3 = [-3.375 + 0.45 * i + 0.02 * rand(), -3.6 + 0.45 * l, -3.375 + 0.45 * j + 0.02 * rand()];
    const velocity: Vec3 = [3 * (rand() - 0.5), 0, 3 * (rand() - 0.5)];
    if (k % 2 === 0) bodies.push(world.addBox({ size: [0.2 + 0.1 * rand(), 0.2 + 0.1 * rand(), 0.2 + 0.1 * rand()], position, rotation, velocity, friction: 0.4 })!);
    else bodies.push(addHullAt(world, shapes[(k >> 1) % shapes.length], position, rotation, { velocity, friction: 0.4 }));
  }
  return world;
}

/** Per body slot; the pours' demand at most 3.1 manifolds and 7.8 contacts a slot (2,000 and 10,000, steps 1-900). */
const COMPOUND_STORAGE = { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 16, staged: 4 } } as const;
async function compounds(count: number, ccd: boolean, turn = false): Promise<World> {
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), storage: COMPOUND_STORAGE, ...(ccd ? { ccd: { minSpeed } } : {}), ...(turn ? { ccdTurnCompounds: true } : {}) });
  buildCompounds(world, count, groundHeights()).fill();
  return world;
}

/** The moving platform: 10,000 boxes on a mesh platform that moveTo drives each step (the World's own step count). */
async function platform(ccd: boolean): Promise<World> {
  const count = 10_000, layers = 4, box = 0.5, gap = 0.75, top = 1;
  const n = Math.ceil(Math.sqrt(count / layers));
  const half = Math.ceil((n * gap) / 2) + 2;
  const world = await World.create({ device: gpu, maxBodies: count + 2, ...(ccd ? { ccd: { minSpeed } } : {}) });
  const p = world.addStaticMesh(gridMesh(2 * half, 2 * half, 1), { position: [0, top, 0] })!;
  for (let k = 0; k < count; k++) {
    const l = k % layers, c = Math.floor(k / layers), i = c % n, j = Math.floor(c / n);
    world.addBox({ size: [box, box, box], position: [(i - (n - 1) / 2) * gap, top + box / 2 + 0.005 + l * (box + 0.01), (j - (n - 1) / 2) * gap] });
  }
  const step = world.step.bind(world);
  let steps = 0;
  world.step = (...args: Parameters<World['step']>) => {
    steps++;
    if (steps > 120) p.moveTo([2 * (1 - Math.cos((2 * Math.PI * (steps - 120)) / 60 / 8)), top, 0]);
    return step(...args);
  };
  return world;
}

const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];

/** Held steps allowed, as a share of a World's steps; more and the run fails (its timings would include held steps). */
const HELD_SHARE = 0.01;
/** At rest: at most a stated share of the dynamic bodies (settle's `share`; none by default) at or over REST (m/s). */
const REST = 0.05;

const worldsOf = (worlds: [string, World][]) => worlds.map(([, w]) => w);
const moving = (m: Moving[]) => m.map((x) => `${x.count} of ${x.bodies} at or over ${REST} m/s, fastest ${x.fastest.toFixed(3)}`).join('; ');

/**
 * Step until every World has reached step `least` and is at rest (checked every 300 steps, at most to step 6,000): at
 * most `share` of its dynamic bodies at or over REST.
 */
async function settle(worlds: [string, World][], least: number, share = 0): Promise<void> {
  const verbose = process.env.CCD_COST_VERBOSE ? (at: number, m: Moving[]) => console.log(`(step ${at}: ${moving(m)})`) : undefined;
  const rest = await atRest(worldsOf(worlds), { speed: REST, share, least, label: worlds[0][0], onCheck: verbose });
  console.log(`(${worlds.map(([name]) => name).join(' and ')}: at rest by step ${rest.step}: ${moving(rest.moving)})`);
}

/**
 * `lead` more steps in lockstep, then interleaved timed batches; per World a row: median, spread, ratio to the first,
 * counters, and its held steps (lead / timed). Fails when a World held more than HELD_SHARE of its steps.
 */
async function time(worlds: [string, World][], lead: number, batches = 3): Promise<number[]> {
  await advance(worldsOf(worlds), lead);
  const before = await Promise.all(worlds.map(([, w]) => w.readContactStorage()));
  const samples: Record<string, number[]> = Object.fromEntries(worlds.map(([name]) => [name, []]));
  for (let r = 0; r < rounds; r++) {
    for (const [name, w] of worlds) {
      for (let b = 0; b < batches; b++) {
        await gpu.queue.onSubmittedWorkDone();
        const t = performance.now();
        for (let i = 0; i < per; i++) w.step();
        await gpu.queue.onSubmittedWorkDone();
        samples[name].push((performance.now() - t) / per);
      }
    }
  }
  const base = median(samples[worlds[0][0]]);
  for (const [k, [name, w]] of worlds.entries()) {
    const v = samples[name];
    const c = await w.solver.readCounters();
    const after = await w.readContactStorage();
    const held = after.heldSteps ?? 0, timed = held - (before[k].heldSteps ?? 0);
    console.log(`| ${name} | ${median(v).toFixed(3)} | ${Math.min(...v).toFixed(3)}-${Math.max(...v).toFixed(3)} | ${(median(v) / base).toFixed(3)} | ${c.manifolds} | ${c.contacts} | ${c.ccdReachCapped ?? '-'} | ${held - timed}/${timed} |`);
  }
  // Every row printed first, then every World checked: the timings include any held steps
  const failed: string[] = [];
  for (const [name, w] of worlds) await assertFewHeld(w, { share: HELD_SHARE, label: name }).catch((e: Error) => failed.push(e.message));
  if (failed.length) throw new Error(failed.join('; '));
  return worlds.map(([name]) => median(samples[name]) / base);
}

console.log(`minSpeed ${minSpeed} m/s, ${rounds} rounds of 3 batches of ${per} steps per World\n`);
console.log('| scene, World | ms/step median | spread (min-max) | of off | manifolds | contacts | reach capped | held (lead/timed) |');
console.log('|---|---|---|---|---|---|---|---|');
if (scenes.includes('pile')) {
  const worlds: [string, World][] = [['pile 10k settled, off', await pile(false)], ['pile 10k settled, ccd', await pile(true)]];
  await settle(worlds, 600);
  await time(worlds, 0);
  for (const [, w] of worlds) w.destroy();
}
for (const walls of (['mesh', 'box'] as const).filter((w) => scenes.includes(w))) {
  // Falling: a short window from step 30 (one round, so both Worlds see the same phase of the pour)
  const falling: [string, World][] = [[`${walls} pour falling, off`, await pour(walls, false)], [`${walls} pour falling, ccd`, await pour(walls, true)]];
  await time(falling, 30, 1);
  const settled: [string, World][] = falling.map(([name, w]) => [name.replace('falling', 'settled'), w]);
  await settle(settled, 900);
  await time(settled, 0);
  for (const [, w] of falling) w.destroy();
}
if (scenes.includes('platform10k')) {
  const worlds: [string, World][] = [['platform 10k moving, off', await platform(false)], ['platform 10k moving, ccd', await platform(true)]];
  await time(worlds, 120);
  for (const [, w] of worlds) w.destroy();
}
for (const count of [2000, 10000].filter((n) => scenes.includes(`compounds${n / 1000}k`))) {
  const falling: [string, World][] = [[`compounds ${count} falling, off`, await compounds(count, false)], [`compounds ${count} falling, ccd`, await compounds(count, true)]];
  await time(falling, 30, 1);
  const settled: [string, World][] = falling.map(([name, w]) => [name.replace('falling', 'settled'), w]);
  // The 10,000 keep 10-37 compounds rocking on the terrain at up to 3.7 m/s from step 600 to 6,000 at least: at rest
  // here allows 0.5% of them at or over REST
  await settle(settled, 600, 0.005);
  await time(settled, 0);
  for (const [, w] of falling) w.destroy();
}
for (const count of [2000, 10000].filter((n) => scenes.includes(`turn${n / 1000}k`))) {
  const falling: [string, World][] = [
    [`compounds ${count} falling, ccd`, await compounds(count, true)],
    [`compounds ${count} falling, ccd + ccdTurnCompounds`, await compounds(count, true, true)],
    [`compounds ${count} falling, ccd (A/A)`, await compounds(count, true)],
  ];
  await time(falling, 30, 1);
  for (const [, w] of falling) w.destroy();
}
if (scenes.includes('where2k')) {
  // Script-only variants of the compound turn module: applied as the device compiles it, each exactly once
  const GATE = '  if (turn * b.moment.w <= params.fineGrid.w * params.dt) { return; }';
  const DEPTH = '    if (compound != CCD_NO_COMPOUND) { depth = ccdCompoundDepth(compound, b, pos, n, plane, margin); }';
  const PATCHES: Record<string, [string, string]> = {
    gateoff: [GATE, '  if (compound != CCD_NO_COMPOUND || turn * b.moment.w <= params.fineGrid.w * params.dt) { return; }'],
    nopush: [DEPTH, '    if (compound != CCD_NO_COMPOUND && ccdCompoundDepth(compound, b, pos, n, plane, margin) == -params.dt) { depth = 1.0e-30; }'],
    walkonly: [DEPTH, ''],
  };
  const make = gpu.createShaderModule.bind(gpu);
  let patch: string | null = null;
  const applied: Record<string, number> = {};
  gpu.createShaderModule = (d: GPUShaderModuleDescriptor) => {
    if (patch && d.code.includes('fn ccdTurnCheck(')) {
      const [from, to] = PATCHES[patch];
      if (d.code.split(from).length !== 2) throw new Error(`${patch}: not once in the turn module`);
      applied[patch] = (applied[patch] ?? 0) + 1;
      return make({ ...d, code: d.code.replace(from, to) });
    }
    return make(d);
  };
  const VARIANTS: [string, boolean, string | null][] = [
    ['ccd', false, null], ['ccd + ccdTurnCompounds', true, null], ['path, gateoff', true, 'gateoff'],
    ['path, nopush', true, 'nopush'], ['path, walkonly', true, 'walkonly'], ['ccd (A/A)', false, null],
  ];
  /** The six Worlds, each stepped once as it is made (the turn module compiles at the first step, under its patch). */
  const build = async (): Promise<[string, World][]> => {
    const out: [string, World][] = [];
    for (const [name, turn, p] of VARIANTS) {
      patch = p;
      const w = await compounds(2000, true, turn);
      w.step();
      await gpu.queue.onSubmittedWorkDone();
      patch = null;
      out.push([`compounds 2000, ${name}`, w]);
    }
    for (const p of Object.keys(PATCHES)) if (applied[p] !== 1) throw new Error(`${p}: applied ${applied[p] ?? 0} times`);
    for (const k of Object.keys(applied)) delete applied[k];
    return out;
  };
  let worlds = await build();
  // Host time in step() and the colour cap's changes, per World
  const host = new Map<World, { ms: number; steps: number; caps: string[] }>();
  for (const [, w] of worlds) {
    const rec = { ms: 0, steps: 0, caps: [] as string[] };
    host.set(w, rec);
    const step = w.step.bind(w);
    let cap = w.solver.colorCap;
    w.step = (...args: Parameters<World['step']>) => {
      const t = performance.now();
      const r = step(...args);
      rec.ms += performance.now() - t;
      rec.steps++;
      if (w.solver.colorCap !== cap) { cap = w.solver.colorCap; rec.caps.push(`${cap}@${w.stepCount}`); }
      return r;
    };
  }
  const state = (label: string) => {
    console.log(`${label}: | World | colorCap | colorRounds | pairs | manifolds | contacts | staging | host ms per step() | cap changes |`);
    for (const [name, w] of worlds) {
      const h = host.get(w)!, sv = w.solver;
      console.log(`| ${name} | ${sv.colorCap} | ${sv.colorRounds} | ${sv.pairCapacity} | ${sv.manifoldCapacity} | ${sv.contactCapacity} | ${(sv as unknown as { storage: { stagingCapacity: number } }).storage.stagingCapacity} | ${(h.ms / Math.max(h.steps, 1)).toFixed(3)} | ${h.caps.join(' ') || '-'} |`);
      h.ms = 0; h.steps = 0; h.caps = [];
    }
  };
  state('(made, each stepped once)');
  console.log('(early window, from step 30)');
  await time(worlds, 29, 1);
  state('(after the early window)');
  console.log('(late window, the next rounds)');
  await time(worlds, 0, 1);
  state('(after the late window)');
  for (const [, w] of worlds) w.destroy();
  // The GPU's times per phase: fresh Worlds to step 30 in lockstep, then steps 31-180 profiled one World at a time
  worlds = await build();
  await advance(worldsOf(worlds), 29);
  const sums = worlds.map(() => ({ collision: [0, 0], solve: [0, 0], total: [0, 0] }));
  let profiled = 0;
  for (let s = 31; s <= 180; s++) {
    const half = s <= 90 ? 0 : 1;
    for (const [k, [, w]] of worlds.entries()) {
      const got = new Promise<StepProfile | null>((resolve) => { w.solver.profileNextStep(resolve); setTimeout(() => resolve(null), 5000); });
      w.step();
      const p = await got;
      if (!p) throw new Error('no timestamp profile (timestamp-query unavailable?)');
      sums[k].collision[half] += p.collision; sums[k].solve[half] += p.solve; sums[k].total[half] += p.total;
      profiled++;
    }
  }
  console.log(`\nGPU ms per step by phase (timestamp-query), steps 31-90 | 91-180, ${profiled} steps profiled:`);
  console.log('| World | collision | solve | total | solve − ccd |');
  console.log('|---|---|---|---|---|');
  const per = (v: number[]) => [v[0] / 60, v[1] / 90];
  const base = per(sums[0].solve);
  for (const [k, [name]] of worlds.entries()) {
    const c = per(sums[k].collision), so = per(sums[k].solve), t = per(sums[k].total);
    console.log(`| ${name} | ${c[0].toFixed(3)} / ${c[1].toFixed(3)} | ${so[0].toFixed(3)} / ${so[1].toFixed(3)} | ${t[0].toFixed(3)} / ${t[1].toFixed(3)} | ${(so[0] - base[0]).toFixed(3)} / ${(so[1] - base[1]).toFixed(3)} |`);
  }
  for (const [, w] of worlds) w.destroy();
  gpu.createShaderModule = make;
}
if (scenes.includes('seeds2k')) {
  // The page's placement (examples/compounds-scene.ts buildCompounds), its generator seeded with `seed`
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
  const areaTop = (h: ArrayLike<number>, x: number, z: number, r: number) => {
    const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
    const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
    let top = -Infinity;
    for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, h[i * n + j]);
    return top;
  };
  const heights = groundHeights();
  const seeded = async (seed: number, turn: boolean): Promise<World> => {
    const count = 2000, { columns, half } = pileLayout(count), n = TERRAIN.samples;
    const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), storage: COMPOUND_STORAGE, ccd: { minSpeed }, ...(turn ? { ccdTurnCompounds: true } : {}) });
    world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
    const rand = random(seed);
    for (let k = 0; k < count; k++) {
      const per = columns * columns, layer = Math.floor(k / per);
      const x = (k % columns) * PITCH - half + (rand() - 0.5) * JITTER;
      const z = Math.floor((k % per) / columns) * PITCH - half + (rand() - 0.5) * JITTER;
      const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
      const l = Math.hypot(...q) || 1;
      if (!world.addCompound({ parts: [...KINDS[MIX[k % MIX.length]]], position: [x, areaTop(heights, x, z, 0.8) + DROP + layer * PITCH, z], rotation: q.map((c) => c / l) as Quat, ...PILE })) throw new Error(`compound ${k} refused`);
    }
    return world;
  };
  /** Every change of the colour cap and rounds, as value@step (the step it is seen after). */
  const watchColours = (w: World) => {
    const log = { cap: [] as string[], rounds: [] as string[] };
    let cap = w.solver.colorCap, rounds = w.solver.colorRounds;
    log.cap.push(`${cap}@0`); log.rounds.push(`${rounds}@0`);
    const step = w.step.bind(w);
    w.step = (...args: Parameters<World['step']>) => {
      const r = step(...args);
      if (w.solver.colorCap !== cap) { cap = w.solver.colorCap; log.cap.push(`${cap}@${w.stepCount}`); }
      if (w.solver.colorRounds !== rounds) { rounds = w.solver.colorRounds; log.rounds.push(`${rounds}@${w.stepCount}`); }
      return r;
    };
    return log;
  };
  const rows: string[] = [];
  const early: number[] = [];
  for (const seed of [2000, 2001, 2002, 2003, 2004, 2005]) {
    let kept = false;
    for (let attempt = 1; attempt <= 2 && !kept; attempt++) {
      const worlds: [string, World][] = [
        [`seed ${seed}, ccd`, await seeded(seed, false)],
        [`seed ${seed}, ccd + ccdTurnCompounds`, await seeded(seed, true)],
        [`seed ${seed}, ccd (A/A)`, await seeded(seed, false)],
      ];
      const logs = worlds.map(([, w]) => watchColours(w));
      console.log(`(seed ${seed}, attempt ${attempt}: early window, from step 30)`);
      const e = await time(worlds, 30, 1);
      const contacts = await Promise.all(worlds.map(([, w]) => w.solver.readCounters().then((c) => c.contacts)));
      console.log(`(seed ${seed}, attempt ${attempt}: late window, the next rounds)`);
      const l = await time(worlds, 0, 1);
      const aa = Math.max(Math.abs(e[2] - 1), Math.abs(l[2] - 1));
      kept = aa <= 0.01;
      const row = `| ${seed} | ${attempt} | ${e[1].toFixed(3)} | ${l[1].toFixed(3)} | ${e[2].toFixed(3)} / ${l[2].toFixed(3)} | ${logs[0].cap.join(' ')} | ${logs[1].cap.join(' ')} | ${logs[0].rounds.join(' ')} | ${logs[1].rounds.join(' ')} | ${contacts[0]} / ${contacts[1]} | ${kept ? 'counts' : 'A/A off by more than 1%'} |`;
      rows.push(row);
      console.log(row);
      if (kept) early.push(e[1]);
      for (const [, w] of worlds) w.destroy();
    }
  }
  console.log('\n| seed | attempt | early with / without | late | A/A early / late | cap without | cap with | rounds without | rounds with | contacts at step 180 without / with | |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of rows) console.log(r);
  const sorted = [...early].sort((a, b) => a - b);
  const med = sorted.length % 2 ? sorted[sorted.length >> 1] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
  const over = early.filter((r) => r > 1.03).length;
  console.log(`\nseeds counted ${early.length} of 6; early-window median ${med.toFixed(3)} (bound ≤ 1.02), seeds above 1.03: ${over} (bound ≤ 2): bound 8 under the seeds protocol ${med <= 1.02 && over <= 2 ? 'met' : 'missed'}`);
}
