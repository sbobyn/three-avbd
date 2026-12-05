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
// `scenes` is a comma list of pile, mesh, box, compounds2k, compounds10k, turn2k, turn10k and platform10k (default:
// pile, mesh, box).

import { buildCompounds, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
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
async function time(worlds: [string, World][], lead: number, batches = 3): Promise<void> {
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
