// STE-3763, frictionPenaltyReset as a default candidate, on the GPU: what gets better, what gets worse across the
// reference scenes and the shipped scenes, and what it costs. Default against GpuSolverOptions.frictionPenaltyReset /
// World `frictionPenaltyReset`; nothing is patched and no default is changed (measurement only). Headless Dawn on the
// M4 Max only: nothing here says anything about an M1 or a GTX 1080, and every timing is the M4 Max's under the load
// printed beside it (other sessions use the machine and the GPU).
//
// The option is GPU-only: the CPU reference has no counterpart (src/avbd3d/gpu/wgsl-friction-reset.ts), so there is
// no reference column. What a counterpart needs is in docs/FINDINGS.md (this date).
//
// `clashFallback`: every World and solver here is built as shipped, so it is the default, 'parallel' since 2026-12-06
// (the picture scenes, Starry Night and Mona Lisa Tower, are 'serial' through createGpuSim3D). A run with clashing
// bodies is then not repeatable to the bit; `scenes` runs the default twice to read that difference, and `ensemble`
// reads a spread from nudged starts. `friction` and `riders` have one or two bodies and nothing clashes.
//
//   node --experimental-transform-types --no-warnings scripts/friction-reset-default.ts [friction] [scenes] [cost] [only=<name part>,<name part>] [runs=3]
//   node --experimental-transform-types --no-warnings scripts/friction-reset-default.ts ensemble only=<name part> [n=5]
//   node --experimental-transform-types --no-warnings scripts/friction-reset-default.ts riders
//   node --experimental-transform-types --no-warnings scripts/friction-reset-default.ts pyramid
//
// The scene lists, the readouts and the single-run verdict rule are scripts/stick-default-gpu.ts' (STE-3767), kept so
// that the two candidates are read the same way; this file is that one with the option changed, its `brick` part
// left out, `ensemble` made to take any scene of the lists, and `riders` added. Scene lists: the 3D playground's
// scenes (src/avbd3d/sim.ts allScenes3D, the reference scenes among them; Custom left out), the example pages'
// Worlds at their start counts (their per-frame work kept, their button interactions not pressed; the compounds page
// twice: at the library's defaults, and as the page ships it, with stepStartArms and stickByForce), and for the cost
// the benchmark suite (src/avbd3d/bench-cases.ts BENCH_CASES).
//
// Parts, the answer each is judged against, and predictions, written 2026-12-06 before the first run of each (the
// commit that adds this file precedes every run). Known before: docs/FINDINGS.md 2026-12-05 "`frictionPenaltyReset`"
// (settled slide 0.954× Coulomb against 1.254×; the rider with startAtRest off; the 30° incline unchanged) and
// 2026-12-06 "the fresh flat push" (+78.5% by default, −11.7% with the option). Predictions that repeat those say so.
//   friction through World at dt 1/60, 10 iterations, a 0.3 m box of density 1, μ 0.5, g 9.81.
//            slopes: the box at rest on 10, 20, 25, 26, 26.45, 27, 28, 30, 35, 45° (the friction angle is 26.565°),
//            600 steps: the move down the slope over 1-600 and 300-600; above the angle the acceleration over steps
//            60-120 against Coulomb's.
//            push: rested 60 steps, then a velocity along the slope with the contact history kept, to the stop, then
//            300 steps: flat at 0.05, 0.2, 1, 2 m/s; up 20°, down 20°, up 26° at 2 m/s. Fresh pushes on the flat (no
//            rest) at 0.5, 1, 2, 4 m/s where the contact begins a step late (floor top at y = 100.5) and at 0.5, 2,
//            4 m/s where it begins at step 1 (floor top at y = 0). The stop distance against
//            v² / (2 g (μ cos θ ± sin θ)) and the largest move after it.
//            Predicted:
//            F1 slopes to 26°: both hold, the 300-600 moves within 0.05 mm of each other. 26.45° (0.2% inside the
//               cone): both under 1 mm over 300-600 (a guess: some row may reach the cone and be reset).
//            F2 slopes 27-45°: accelerations within 1% of each other and within 1.5% of Coulomb (27°: within 5%)
//               (known: the 30° incline is 0.656-0.657 both ways).
//            F3 rested flat pushes at 1 and 2 m/s: the default 20-30% long, the option within 8% of Coulomb (known at
//               2 m/s: 1.254× and 0.954×). At 0.05 and 0.2 m/s: the option nearer Coulomb than the default.
//            F4 rested pushes on the slopes (up 20°, down 20°, up 26°): the option's stop distance within 10% of
//               Coulomb and nearer it than the default's. After the stop both slide back (STE-3764's, not this
//               option's): the option no farther than the default in all three.
//            F5 fresh pushes, contact a step late: the default over +50% at all four speeds (known: +78.5% at 2 m/s);
//               the option within 15% of Coulomb at all four (known: −11.7% at 2 m/s).
//            F6 fresh pushes, contact from step 1: both within 10% of Coulomb at all three speeds, the option within
//               5% of the default (known: the default −3.8% at 2 m/s).
//   scenes   every playground scene and page World to step 600, three runs: default, default again (the run-to-run
//            difference: with 'parallel' a clash is solved in thread order), and the option. Per run from the body
//            records (and particles where a scene has them): dynamic bodies; those moving over 10 µm in the last
//            step and over 1 mm over steps 540-600; the largest move over 300-600; the kinetic energy at 600; the
//            fastest body; bodies not finite or over 1 km from the origin (lost). Between runs: the largest and
//            median pose difference at 300 and 600.
//            Verdict rule (stick-default-gpu.ts', unchanged): for a scene, WORSE if the option loses a body the
//            default does not, or its movers over 1 mm (540-600) exceed both default runs' by more than 20% and by
//            more than 5 bodies, or its kinetic energy at 600 exceeds both default runs' by more than 2× and by more
//            than 1e-3 J; BETTER on the mirror of those; DIFFERENT-CHAOTIC if neither and the option's pose
//            difference from the default is within 3× of the default's own run-to-run difference (or both under
//            0.1 mm: SAME); otherwise DIFFERENT. A single-run WORSE or BETTER is one instant on one path: each is
//            read again by `ensemble` before it is reported as such.
//            Predicted:
//            S1 at most 4 scenes WORSE by the single-run rule, and none of them WORSE by `ensemble`.
//            S2 SAME (under 0.1 mm): the scenes with no sliding contact in play: Empty, Rope, Spring, Spring Ratio,
//               pages: flag-field, pages: particle-sheet.
//            S3 no scene loses a body under the option that the default keeps.
//            S4 BETTER on movers in at least two of the six pours and piles (Box Pile (4k), pages: compounds (either
//               build), terrain, showcase-scale, ragdoll-pile): friction at Coulomb's force stops a slide sooner. A
//               guess, about even odds.
//   ensemble `only=` names the scenes; n runs a rule (default 5): run 0 as built, runs 1 to n − 1 with one dynamic
//            body (number k N / n of the N dynamic ones) built further along x by 1 µm, doubled until its f32
//            position changes (1 µm is under an f32's step past 8 m). To step 900. Per run: the kinetic energy every
//            10 steps over 300-900 (median and largest), the fastest body in any sample, bodies moving over 1 mm over
//            840-900, lost bodies; the largest pose difference from run 0 at 900. Pyramid also: the horizontal move
//            from built at 900 (largest, RMS, bricks over 10 mm, runs with a brick over 40 mm).
//            Verdict rule, fixed here: a readout separates the rules only when their ranges over the n runs do not
//            overlap. WORSE if the option has a lost body in at least 2 more runs than the default, or, with the
//            ranges apart, its median movers exceed the default's by more than 20% and 5 bodies, or its median or
//            largest kinetic-energy sample by more than 2× and 1e-3 J, or its fastest body by more than 2× and
//            0.1 m/s; BETTER on the mirror; else SAME (under 0.1 mm), DIFFERENT-CHAOTIC (run 0 of the option within 3×
//            of the default's own nudged spread) or DIFFERENT.
//            Run on: Pyramid with n = 20 (the STE-3767 count: runs with a brick over 40 mm), Bridge, and every scene
//            `scenes` reads WORSE or BETTER.
//            Predicted:
//            E1 Pyramid, 20 runs: a brick over 40 mm in 0 of the default's 20 (known: 0 of 20, largest 28 mm) and in
//               at most 1 of the option's 20; the option's median RMS within 10% of the default's.
//            E2 Bridge: DIFFERENT-CHAOTIC or SAME; no lost body under either rule.
//            E3 as S1: no scene WORSE by the ensemble rule.
//   riders   scripts/rider-reversal.ts' scene and drive (c) (a 0.3 m box on a platform moved by moveTo before each
//            step, dt 1/30), the sine drive (it reverses) and the gentle one (from rest, never over μg), 10 and 40
//            iterations, with startAtRest as shipped, with startAtRestMovingSupport, and with startAtRest off; 300
//            steps. The largest gap from the Coulomb block (a block on the platform's x as read: it sticks while
//            |Δv| ≤ μg·dt, else moves μg·dt towards the platform's velocity), the largest slip on the platform, and
//            the rider's height range.
//            Predicted:
//            R1 sine, 10 iterations, startAtRest off and startAtRestMovingSupport: the default's gap over 0.05 m
//               (known 0.071 m with startAtRest off), the option's under 0.03 m.
//            R2 sine, 10 iterations, startAtRest as shipped: the default is left behind (gap over 1 m; known 1.56 m).
//               The option: also over 1 m (the restart from the step-start pose is startAtRest's, not friction's).
//               About even odds: if the clamped row's stiffness is what loses the restart, the option carries it.
//            R3 gentle: under 2 mm of slip on the platform before its turning point in every cell, both rules.
//            R4 40 iterations: every option cell's gap at most the default's + 5 mm.
//   cost     per case three solvers: default, the option, default again (the A/A), stepped in lockstep through the
//            case's lead-in, then timed in interleaved batches (6 rounds of 20 steps each, the queue drained around
//            each batch; the median batch per solver): the early window. Then 600 more steps in lockstep and the same
//            again: the settled window. `runs` (default 3) such runs, a fresh build each. A ratio counts only where
//            that window's A/A (again / default) is within 1%; the GPU is shared, so the rest is marked and not used.
//            Cases: BENCH_CASES and the page Worlds, and the compounds pour with `sleep: true` (not a shipped setting).
//            Predicted:
//            C1 where the A/A counts: with / default within 0.98-1.02 in every window (two stores in a branch the
//               dual already takes; no binding, no pass).
//            C2 under half of the windows have an A/A within 1% (another worker is timing on this GPU).
//   pyramid  the playground's Pyramid, both rules to step 1,800: the largest and RMS horizontal move from built and
//            the bricks over 10 mm, at 300, 600, 1,200 and 1,800; the bricks moving over 10 µm in the last step.
//            Predicted:
//            P1 both at rest from 600 (RMS changes under 0.1 mm over 600-1,800); the option's RMS within 15% of the
//               default's at all four marks.
//
// Outcomes: docs/FINDINGS.md 2026-12-06 "`frictionPenaltyReset` against the default". Predictions stay as written;
// a missed one is recorded there with the date.

import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUND_COUNTS, PAGE_OPTIONS, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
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
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { gpuParams3D, GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { type Body, convexHull, type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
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
const want = (p: string) => parts.length === 0 || parts.includes(p);
const only = named('only')?.split(',');
const RUNS = Number(named('runs') ?? 3);
/** Runs a rule in `ensemble` (run 0 as built, the others nudged). */
const ENSEMBLE = Number(named('n') ?? 5);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const gpuJobs = () => { try { return Math.max(0, Number(execSync("pgrep -f 'node.*(--test|bench|scripts/)' | wc -l").toString().trim()) - 1); } catch { return NaN; } };

type V = number[];
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 3) => f(x * 1000, d);
const pct = (x: number, d = 2) => `${x >= 0 ? '+' : ''}${f(100 * x, d)}%`;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const option = (on: boolean): { frictionPenaltyReset?: true } => (on ? { frictionPenaltyReset: true } : {});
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

// ---- friction ------------------------------------------------------------------------------------------------------------

const G = 9.81, MU = 0.5, SIDE = 0.3;
type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
/** A velocity with the contact history kept: patchBody, freshContacts false (tests-gpu/stick-by-force.gpu.test.ts). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}
const makeWorld = (on: boolean) => World.create({ device: gpu, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0], ...option(on) });
/** A fixed plane turned about z by `deg` (up the slope is (cos, sin, 0)) and the box on it, optionally moving. */
function onPlane(world: World, deg: number, velocity?: [number, number, number], height = 100) {
  const th = (deg * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const along: [number, number, number] = [Math.cos(th), Math.sin(th), 0];
  const normal: [number, number, number] = [-Math.sin(th), Math.cos(th), 0];
  const centre: [number, number, number] = [0, height, 0];
  world.addBox({ size: [600, 1, 4], position: centre, rotation: q, fixed: true, friction: MU });
  const p0 = centre.map((c, i) => c + (0.5 + SIDE / 2) * normal[i]) as [number, number, number];
  const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU, ...(velocity ? { velocity } : {}) })!;
  return { box, along };
}

if (want('friction')) {
  for (const deg of [10, 20, 25, 26, 26.45, 27, 28, 30, 35, 45]) {
    const th = (deg * Math.PI) / 180, coulomb = G * (Math.sin(th) - MU * Math.cos(th));
    const out = [];
    for (const on of [false, true]) {
      const world = await makeWorld(on);
      const { box, along } = onPlane(world, deg);
      await world.read();
      const p0 = [...box.position];
      let p300: V = [], v60 = 0, v120 = 0;
      for (let k = 1; k <= 600; k++) {
        world.step();
        if (k % 10 === 0) await world.read();
        if (k === 60) v60 = -dot(box.velocity, along);
        if (k === 120) v120 = -dot(box.velocity, along);
        if (k === 300) p300 = [...box.position];
      }
      const d = (a: ArrayLike<number>, b: ArrayLike<number>) => -dot([0, 1, 2].map((i) => a[i] - b[i]), along);
      out.push({ all: d(box.position, p0), late: d(box.position, p300), a: v120 - v60 });
      world.destroy();
    }
    console.log(`friction slopes ${deg}°: down the slope over 1-600 / 300-600 mm: default ${mm(out[0].all)} / ${mm(out[0].late)}, frictionPenaltyReset ${mm(out[1].all)} / ${mm(out[1].late)}` + (coulomb > 0 ? `; acceleration 60-120: default ${f(out[0].a, 4)} m/s² (Coulomb ${f(coulomb, 4)}, ${pct(out[0].a / coulomb - 1)}), frictionPenaltyReset ${f(out[1].a, 4)} (${pct(out[1].a / coulomb - 1)}; from the default ${pct(out[1].a / out[0].a - 1, 3)})` : ' (the answer: 0)'));
  }
  // `late`: the floor's top at y = 100.5, where the box as built is not touching in f32 and its contact begins at step 2
  // (docs/FINDINGS.md 2026-12-06, "the fresh flat push"); `from step 1`: the floor's top at y = 0, touching as built
  const cases: [string, number, number, boolean, number?][] = [['flat', 0, 0.05, true], ['flat', 0, 0.2, true], ['flat', 0, 1, true], ['flat', 0, 2, true], ['up 20°', 20, 2, true], ['down 20°', 20, -2, true], ['up 26°', 26, 2, true],
    ['flat, fresh contact, late', 0, 0.5, false], ['flat, fresh contact, late', 0, 1, false], ['flat, fresh contact, late', 0, 2, false], ['flat, fresh contact, late', 0, 4, false],
    ['flat, fresh contact, from step 1', 0, 0.5, false, -0.5], ['flat, fresh contact, from step 1', 0, 2, false, -0.5], ['flat, fresh contact, from step 1', 0, 4, false, -0.5]];
  for (const [name, deg, v, rested, height] of cases) {
    const th = (deg * Math.PI) / 180, coulomb = (v * v) / (2 * G * (MU * Math.cos(th) + Math.sign(v) * Math.sin(th)));
    const out = [];
    for (const on of [false, true]) {
      const world = await makeWorld(on);
      const th0 = (deg * Math.PI) / 180, dir: [number, number, number] = [Math.cos(th0) * v, Math.sin(th0) * v, 0];
      const { box, along } = onPlane(world, deg, rested ? undefined : dir, height);
      if (rested) {
        for (let s = 1; s <= 60; s++) { world.step(); if (s % 10 === 0) await world.read(); }
        await world.read();
      } else await world.read();
      const p0 = [...box.position], sign = Math.sign(v);
      if (rested) pushKeep(world, box, dir);
      let stop = 0;
      for (let k = 1; k <= 600 && !stop; k++) {
        world.step();
        await world.read();
        if (sign * dot(box.velocity, along) <= (rested ? 0 : 1e-3)) stop = k;
      }
      const d = sign * dot([0, 1, 2].map((i) => box.position[i] - p0[i]), along), ps = [...box.position];
      let after = 0, signed = 0;
      for (let k = 1; k <= 300; k++) {
        world.step();
        await world.read();
        const m = sign * dot([0, 1, 2].map((i) => box.position[i] - ps[i]), along);
        if (Math.abs(m) > Math.abs(after)) after = m;
        signed = m;
      }
      out.push({ stop, d, after, signed });
      world.destroy();
    }
    console.log(`friction push ${name} at ${Math.abs(v)} m/s${rested ? ' (rested 60 steps)' : ''}: Coulomb ${mm(coulomb)} mm; default stops at step ${out[0].stop || 'never'}, ${mm(out[0].d)} mm (${pct(out[0].d / coulomb - 1)}), then largest move ${mm(out[0].after)} mm (at +300 ${mm(out[0].signed)}; + is onward); frictionPenaltyReset step ${out[1].stop || 'never'}, ${mm(out[1].d)} mm (${pct(out[1].d / coulomb - 1)}; from the default ${pct(out[1].d / out[0].d - 1)}), then ${mm(out[1].after)} mm (at +300 ${mm(out[1].signed)})`);
  }
}

// ---- the scene lists (as scripts/cap-hits.ts builds them) ------------------------------------------------------------------

interface Runner {
  solver: GpuSolver3D;
  world?: World;
  /** One frame's step, and whatever the page does with it. */
  step(n: number): void | Promise<void>;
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
      const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
      const sim = createGpuSim3D(gpu, scene.name, params, undefined, undefined, undefined, option(on));
      return { solver: sim.solver, step: () => { Object.assign(sim.params, params); sim.step(); }, settle: async () => { await gpu.queue.onSubmittedWorkDone(); }, destroy: () => sim.destroy() };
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
page('compounds as shipped (stepStartArms, stickByForce)', async (on) => {
  const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)), ...PAGE_OPTIONS, ...option(on) });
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
const picked = (name: string) => !only || only.some((o) => name.toLowerCase().includes(o.toLowerCase()));

// ---- scenes --------------------------------------------------------------------------------------------------------------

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
const maxOf = (d: number[]) => d.reduce((a, x) => (x > a ? x : a), 0);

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
    console.log(`  frictionPenaltyReset:  ${line(B.rigid)}${B.parts ? `\n    particles:   ${line(B.parts)}` : ''}`);
    console.log(`  apart, mm, at 300 / 600: default against default again ${ap(A, A2, 0)} / ${ap(A, A2, 1)}; default against frictionPenaltyReset ${ap(A, B, 0)} / ${ap(A, B, 1)}`);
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
void maxOf;

// ---- cost ----------------------------------------------------------------------------------------------------------------

if (want('cost')) {
  type Case = { name: string; lead: number; make: Make; sleep?: boolean };
  const cases: Case[] = [];
  for (const c of BENCH_CASES) {
    // One reference build per run, shared by the three solvers of that run (the reference is only read)
    let ref: Solver | null = null, users = 0;
    cases.push({
      name: `bench: ${c.name} (${c.tier}, ${c.iterations} iterations)`,
      lead: c.lead,
      make: async (on) => {
        if (!ref || users % 3 === 0) { ref = new Solver(); c.build(ref); ref.iterations = c.iterations; }
        users++;
        const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, ...option(on) });
        let n = 0;
        return { solver, step: () => { solver.step(); n++; }, settle: async () => { solver.adapt(await solver.readCounters()); }, destroy: () => solver.destroy() };
      },
    });
  }
  for (const l of lists) if (l.name.startsWith('pages: ')) cases.push({ name: l.name, lead: 30, make: l.make });
  cases.push({
    name: 'not shipped: the compounds pour with sleep on',
    lead: 30,
    sleep: true,
    make: async (on) => {
      const n = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(n)), sleep: true, ...option(on) });
      const pour = buildCompounds(world, n);
      while (pour.remaining > 0) pour.fill(1000);
      return worldRunner(world);
    },
  });
  const PER = 20, ROUNDS = 6;
  console.log(`cost, M4 Max only (headless Dawn): ${ROUNDS} rounds of ${PER} steps per solver per window, the queue drained around each batch; a ratio counts where the window's A/A is within 1%`);
  for (let run = 1; run <= RUNS; run++) {
    for (const c of cases) {
      if (!picked(c.name)) continue;
      let rs: Runner[] = [];
      try {
        rs = [await c.make(false), await c.make(true), await c.make(false)];
        const steps = rs.map(() => 0);
        const lockstep = async (n: number) => {
          for (let i = 1; i <= n; i++) {
            for (const [j, r] of rs.entries()) await r.step(++steps[j]);
            if (i % 10 === 0) for (const r of rs) await r.settle();
          }
          for (const r of rs) await r.settle();
          await gpu.queue.onSubmittedWorkDone();
        };
        const window = async () => {
          const samples: number[][] = rs.map(() => []);
          for (let k = 0; k < ROUNDS; k++) for (const [j, r] of rs.entries()) {
            await gpu.queue.onSubmittedWorkDone();
            const t = performance.now();
            for (let i = 0; i < PER; i++) await r.step(++steps[j]);
            await gpu.queue.onSubmittedWorkDone();
            samples[j].push((performance.now() - t) / PER);
            await r.settle();
          }
          return samples.map((s) => median(s));
        };
        const report = async (label: string, ms: number[], l0: string) => {
          const aa = ms[2] / ms[0], ratio = ms[1] / ms[0], counts = Math.abs(aa - 1) <= 0.01;
          const counters = await Promise.all(rs.map((r) => r.solver.readCounters()));
          let extra = '';
          if (c.sleep) {
            const sl = await Promise.all(rs.map((r) => r.world!.readSleep()));
            extra = `; asleep ${sl.map((s) => (s as unknown as { asleep?: number; sleeping?: number }).asleep ?? (s as unknown as { sleeping?: number }).sleeping ?? JSON.stringify(s)).join(' / ')}`;
          }
          console.log(`  run ${run}, ${c.name}, ${label} (to step ${steps[0]}): default ${f(ms[0], 3)} ms/step, frictionPenaltyReset ${f(ms[1], 3)}, default again ${f(ms[2], 3)}; with / default ${f(ratio, 3)}, A/A ${f(aa, 3)}: ${counts ? 'counts' : 'does not count'}; contacts ${counters.map((x) => x.contacts).join(' / ')}${extra}; ${l0} → ${load()}, other jobs ${gpuJobs()}`);
        };
        await lockstep(c.lead);
        let l0 = load();
        await report('early', await window(), l0);
        await lockstep(600);
        l0 = load();
        await report('settled', await window(), l0);
      } catch (e) {
        console.log(`  run ${run}, ${c.name}: NOT MEASURED: ${String(e).slice(0, 200)}`);
      } finally {
        for (const r of rs) r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
    }
  }
}

// ---- pyramid (stated in the header before its run) ---------------------------------------------------------------------------

if (parts.includes('pyramid')) {
  const make = lists.find((l) => l.name === 'playground: Pyramid')!.make;
  for (const on of [false, true]) {
    const r = await make(on);
    const built = (await snap(r)).bodies;
    let at600: Float32Array | null = null;
    for (let n = 1; n <= 1800; n++) {
      await r.step(n);
      if (n % 10 === 0) await r.settle();
      if (n === 1799 || n === 300 || n === 600 || n === 1200 || n === 1800) {
        const b = (await snap(r)).bodies;
        if (n === 1799) { at600 = at600 ?? b; (r as unknown as { prev: Float32Array }).prev = b; continue; }
        const h: number[] = [];
        for (let i = 0; i < count(b); i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0) h.push(Math.hypot(b[i * BODY_FLOATS] - built[i * BODY_FLOATS], b[i * BODY_FLOATS + 1] - built[i * BODY_FLOATS + 1]));
        const rmsH = Math.sqrt(h.reduce((a, x) => a + x * x, 0) / h.length);
        let extra = '';
        if (n === 600) at600 = b;
        if (n === 1800) {
          const prev = (r as unknown as { prev: Float32Array }).prev;
          let movers = 0, drift = 0;
          for (let i = 0; i < count(b); i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0) { if (moved(b, prev, i) > 1e-5) movers++; drift = Math.max(drift, moved(b, at600!, i)); }
          extra = `; over 10 µm in the last step ${movers}; largest move 600-1,800 ${mm(drift, 3)} mm`;
        }
        console.log(`pyramid (GPU), ${on ? 'frictionPenaltyReset' : 'default'}, step ${n}: ${h.length} bricks, built finite ${Array.from(built.subarray(0, 3)).every(Number.isFinite)}; horizontal from built largest ${mm(Math.max(...h), 2)} mm, RMS ${mm(rmsH, 2)}, over 10 mm ${h.filter((x) => x > 0.01).length}${extra}`);
      }
    }
    r.destroy();
  }
}

// ---- ensemble (stated in the header before its run) ---------------------------------------------------------------------------

if (parts.includes('ensemble')) {
  type Rule = { name: string; on: boolean };
  const rules: Rule[] = [{ name: 'default', on: false }, { name: 'frictionPenaltyReset', on: true }];
  /** 1 µm, doubled until the f32 position changes (1 µm is under an f32's step past 8 m). */
  const nudgeBy = (x: number) => { let d = 1e-6; while (Math.fround(x + d) === Math.fround(x)) d *= 2; return d; };
  type Built = { r: Runner; pyramid: boolean; nudged: number };
  // A playground scene from its own builder with the page's parameters (createGpuSim3D gives no way to move a body
  // before the solver is made); run k > 0 has dynamic body number k N / ENSEMBLE built further along x
  const playground = (name: string) => async (rule: Rule, k: number): Promise<Built> => {
    const scene = allScenes3D.find((x) => x.name === name)!;
    const opts = scene.options ?? {};
    const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
    const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
    const ref = new Solver();
    scene.build(ref, opts);
    const dyn = ref.bodies.filter((b) => b.mass > 0);
    let nudged = 0;
    if (k > 0 && dyn.length) { const b = dyn[Math.floor((k * dyn.length) / ENSEMBLE)]; nudged = nudgeBy(b.positionLin[0]); b.positionLin[0] += nudged; b.initialLin[0] += nudged; }
    const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, capacity: scene.capacity?.(opts), ...option(rule.on) });
    Object.assign(solver.params, params, { up: REF_UP });
    return { r: { solver, step: () => { Object.assign(solver.params, params, { up: REF_UP }); solver.step(); }, settle: async () => { solver.adapt(await solver.readCounters()); }, destroy: () => solver.destroy() }, pyramid: name === 'Pyramid', nudged };
  };
  // A page World from its builder above; run k > 0 has one dynamic body reset further along x before the first step
  const pageCase = (make: Make) => async (rule: Rule, k: number): Promise<Built> => {
    const r = await make(rule.on);
    let nudged = 0;
    const dyn = r.world!.bodies.filter((b) => !b.fixed);
    if (k > 0 && dyn.length) {
      const b = dyn[Math.floor((k * dyn.length) / ENSEMBLE)];
      nudged = nudgeBy(b.position[0]);
      b.reset({ position: [b.position[0] + nudged, b.position[1], b.position[2]], rotation: [...b.rotation] as Quat, velocity: [...b.velocity] as [number, number, number], angularVelocity: [...b.angularVelocity] as [number, number, number] });
    }
    return { r, pyramid: false, nudged };
  };
  const cases: [string, (rule: Rule, k: number) => Promise<Built>][] = lists.map((l) => [l.name, l.name.startsWith('playground: ') ? playground(l.name.slice('playground: '.length)) : pageCase(l.make)]);
  const energy = (b: Float32Array) => {
    let ke = 0, fastest = 0, lost = 0;
    for (let i = 0; i < count(b); i++) {
      const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
      if (!(m > 0)) continue;
      const v = [b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]];
      if (![b[o], b[o + 1], b[o + 2]].every(Number.isFinite) || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000) { lost++; continue; }
      const w = qrotInv(b.subarray(o + B_ROT, o + B_ROT + 4), b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3));
      const e = 0.5 * m * dot(v, v) + 0.5 * (b[o + B_MOMENT] * w[0] * w[0] + b[o + B_MOMENT + 1] * w[1] * w[1] + b[o + B_MOMENT + 2] * w[2] * w[2]);
      if (Number.isFinite(e)) ke += e;
      fastest = Math.max(fastest, Math.hypot(v[0], v[1], v[2]));
    }
    return { ke, fastest, lost };
  };
  type Row = { med: number; most: number; fastest: number; movers: number; lost: number; end: Float32Array; pyr: number[]; nudged: number };
  for (const [name, make] of cases) {
    if (!only || !picked(name)) continue;
    console.log(`\n### ensemble, ${name}, ${ENSEMBLE} runs a rule (${load()}, other jobs ${gpuJobs()})`);
    const all: Row[][] = [];
    for (const rule of rules) {
      const rows: Row[] = [];
      for (let k = 0; k < ENSEMBLE; k++) {
        const { r, pyramid, nudged } = await make(rule, k);
        const built = (await snap(r)).bodies;
        const ke: number[] = [];
        let fastest = 0, lost = 0, s840: Float32Array | null = null;
        for (let n = 1; n <= 900; n++) {
          await r.step(n);
          if (n % 10 === 0) await r.settle();
          if (n >= 300 && n % 10 === 0) {
            const b = (await snap(r)).bodies, e = energy(b);
            ke.push(e.ke);
            fastest = Math.max(fastest, e.fastest);
            lost = e.lost;
            if (n === 840) s840 = b;
          }
        }
        const end = (await snap(r)).bodies;
        let movers = 0;
        for (let i = 0; i < count(end); i++) if (end[i * BODY_FLOATS + B_SIZE + 3] > 0 && moved(end, s840!, i) > 1e-3) movers++;
        let pyr: number[] = [];
        if (pyramid) {
          const h: number[] = [];
          for (let i = 0; i < count(end); i++) if (end[i * BODY_FLOATS + B_SIZE + 3] > 0) h.push(Math.hypot(end[i * BODY_FLOATS] - built[i * BODY_FLOATS], end[i * BODY_FLOATS + 1] - built[i * BODY_FLOATS + 1]));
          pyr = [Math.max(...h), Math.sqrt(h.reduce((a, x) => a + x * x, 0) / h.length), h.filter((x) => x > 0.01).length, h.filter((x) => x > 0.04).length];
        }
        rows.push({ med: median(ke), most: Math.max(...ke), fastest, movers, lost, end, pyr, nudged });
        r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
      all.push(rows);
      const from0 = rows.slice(1).map((x) => apart(x.end, rows[0].end).most);
      const col = (g: (x: Row) => number, fmt: (x: number) => string) => `${fmt(median(rows.map(g)))} (${fmt(Math.min(...rows.map(g)))} to ${fmt(Math.max(...rows.map(g)))})`;
      console.log(`  ${rule.name}: median of the runs (smallest to largest): KE median over 300-900 ${col((x) => x.med, (x) => x.toExponential(2))} J; largest KE sample ${col((x) => x.most, (x) => x.toExponential(2))} J; fastest body ${col((x) => x.fastest, (x) => f(x, 3))} m/s; over 1 mm over 840-900 ${col((x) => x.movers, (x) => String(x))}; runs with a lost body ${rows.filter((x) => x.lost > 0).length} (most lost ${Math.max(...rows.map((x) => x.lost))}); nudged runs from run 0 at 900: ${mm(Math.min(...from0), 2)} to ${mm(Math.max(...from0), 2)} mm (nudges ${[...new Set(rows.slice(1).map((x) => (x.nudged * 1e6).toFixed(2)))].join(', ')} µm)${rows[0].pyr.length ? `; horizontal from built at 900: largest ${col((x) => x.pyr[0], (x) => mm(x, 1))} mm, RMS ${col((x) => x.pyr[1], (x) => mm(x, 2))} mm, bricks over 10 mm ${col((x) => x.pyr[2], String)}, runs with a brick over 40 mm ${rows.filter((x) => x.pyr[3] > 0).length} of ${rows.length}` : ''}`);
    }
    // The verdict rule of the header (ensemble): a readout counts only when the two rules' ranges do not overlap
    const [D, O] = all;
    const lo = (rows: Row[], g: (x: Row) => number) => Math.min(...rows.map(g)), hi = (rows: Row[], g: (x: Row) => number) => Math.max(...rows.map(g)), md = (rows: Row[], g: (x: Row) => number) => median(rows.map(g));
    const above = (a: Row[], b: Row[], g: (x: Row) => number, factor: number, floor: number) => lo(a, g) > hi(b, g) && md(a, g) > factor * md(b, g) && md(a, g) > md(b, g) + floor;
    const lostRuns = (rows: Row[]) => rows.filter((x) => x.lost > 0).length;
    const reasons = (a: Row[], b: Row[]) => [
      ...(lostRuns(a) > lostRuns(b) + 1 ? ['runs with a lost body'] : []),
      ...(above(a, b, (x) => x.movers, 1.2, 5) ? ['movers over 1 mm'] : []),
      ...(above(a, b, (x) => x.med, 2, 1e-3) ? ['median kinetic energy'] : []),
      ...(above(a, b, (x) => x.most, 2, 1e-3) ? ['largest kinetic-energy sample'] : []),
      ...(above(a, b, (x) => x.fastest, 2, 0.1) ? ['fastest body'] : []),
    ];
    const worse = reasons(O, D), better = reasons(D, O);
    const spread = Math.max(...D.slice(1).map((x) => apart(x.end, D[0].end).most), 0), across = apart(O[0].end, D[0].end).most;
    console.log(`  verdict by the header's ensemble rule: ${worse.length && better.length ? `MIXED (worse: ${worse.join(', ')}; better: ${better.join(', ')})` : worse.length ? `WORSE (${worse.join(', ')})` : better.length ? `BETTER (${better.join(', ')})` : across < 1e-4 && spread < 1e-4 ? 'SAME' : across <= 3 * spread ? 'DIFFERENT-CHAOTIC' : 'DIFFERENT'}; run 0 of the option from run 0 of the default at 900: ${mm(across, 2)} mm; the default's nudged runs from its run 0: at most ${mm(spread, 2)} mm`);
  }
}

// ---- riders (stated in the header before its run) -----------------------------------------------------------------------------

if (parts.includes('riders')) {
  // scripts/friction-reset.ts' rider (scripts/rider-reversal.ts' scene and its drive (c): moveTo before each step)
  const RDT = 1 / 30;
  const drives: [string, (k: number) => number][] = [['sine (reverses at step 47)', (k) => -4 + Math.sin(k / 30)], ['gentle (from rest)', (k) => -3 - Math.cos(k / 30)]];
  for (const [dname, traj] of drives) for (const iterations of [10, 40]) for (const support of ['startAtRest on (the default)', 'startAtRestMovingSupport', 'startAtRest off'] as const) {
    const cells: string[] = [];
    for (const on of [false, true]) {
      // 2026-12-08 (STE-3773, moving support default): the arms without the option pass false, as their recorded figures had it
      const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: RDT, iterations, gravity: [0, -G, 0], startAtRestMovingSupport: support === 'startAtRestMovingSupport', ...option(on) });
      if (support === 'startAtRest off') world.solver.params.startAtRest = false;
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
      const platform = world.addBox({ size: [2, 0.2, 2], position: [traj(0), 1, -4], fixed: true, friction: MU })!;
      const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [traj(0), 1.25, -4], friction: MU })!;
      const ps = [traj(0)], rs = [traj(0)];
      let low = Infinity, high = -Infinity;
      for (let k = 1; k <= 300; k++) {
        platform.moveTo([traj(k), 1, -4]);
        world.step();
        await world.read();
        ps.push(platform.position[0]);
        rs.push(box.position[0]);
        low = Math.min(low, box.position[1] - 1.25);
        high = Math.max(high, box.position[1] - 1.25);
      }
      world.destroy();
      // The Coulomb block on the platform's x as read: |Δv| ≤ μg·dt sticks, else it moves μg·dt towards the platform's velocity
      let u = 0, xb = ps[0], gap = 0, at = 0, slip = 0;
      for (let k = 1; k <= 300; k++) {
        const v = (ps[k] - ps[k - 1]) / RDT, d = v - u;
        u = Math.abs(d) <= MU * G * RDT ? v : u + Math.sign(d) * MU * G * RDT;
        xb += u * RDT;
        const g = Math.abs(rs[k] - xb);
        if (g > gap) { gap = g; at = k; }
        slip = Math.max(slip, Math.abs(rs[k] - ps[k] - (rs[0] - ps[0])));
      }
      cells.push(`${on ? 'frictionPenaltyReset' : 'default'}: largest gap from the Coulomb block ${f(gap, 4)} m (step ${at}), largest slip on the platform ${f(slip, 4)} m, height ${mm(low, 2)} to ${mm(high, 2)} mm`);
    }
    console.log(`riders, ${dname}, dt 1/30, ${iterations} it, ${support}: ${cells.join(' | ')}`);
  }
}

process.exit(0);
