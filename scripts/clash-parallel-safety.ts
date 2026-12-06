// Is `clashFallback: 'parallel'` safe as the default (STE-3768)? The owner's condition (2026-12-06): parallel becomes
// the default if it causes no catastrophic issue and its effect on realism is negligible to an observer. This script
// measures that; it changes no solver code. scripts/clash-parallel.ts (2026-12-05) compared the builds on three scenes
// for 600 steps with aggregates and a floor measure, and had no body-against-body depth. Here: every scene that left
// bodies pending in scripts/cap-hits.ts' table, scenes built to clash, 1,800 steps, and per-step measures of what an
// observer would call wrong. Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX 1080,
// and nothing is rendered: "observer-visible" is judged from the measures below, not from pictures.
//
// Scenes (as scripts/cap-hits.ts builds them: the playground's through createGpuSim3D at the page's parameters, the
// example pages' Worlds by their scene modules at the start count, the same interactions at the same steps):
//   playground  Brick Ring (28k), Brick Ring (110k), Brick Walls (27k), Ragdolls on Cloth (24k), Wall Smash (2k),
//               Jointed Drop (34k), Custom (kind 0, 20,000 bodies asked);
//   pages       showcase-mass-ratio (Pull out supports before step 301), cape-crowd, flag-pole (a ball thrown before
//               steps 301 and 361), particle-sheet;
//   reference   dense landing (colour-clash.ts' pour: 2,304 boxes landing together on a resting block of 1,024);
//               hub (colour-clash.ts' hub: 1,200 cubes landing together on a dynamic plate);
//   stress      forced: the dense landing with the colour cap held at 6 and the rounds at 2 (GpuSolver3D.adaptColors
//               wrapped per instance from here, as colour-clash.ts replaces it), so bodies are pending on most steps
//               of the run. No shipped rule does this: the shipped cap grows at the next readback. It is here to show
//               what the race does when it is never relieved.
//
// Runs per scene, 1,800 steps each, a fresh sim or World each, interleaved (serial, perturbed, parallel, three times):
//   serial     3 runs, `clashFallback: 'serial'`;
//   perturbed  3 runs, serial, one dynamic body (a different one each run: the dynamic slots at 1/4, 1/2 and 3/4 of
//              the list) moved 1 µm along x before the first step (one f32 ulp where 1 µm is under an ulp; the size
//              used is printed). [Plumbing fix after the first 120-step check, 2026-12-06: a World uploads its bodies
//              with its first step, so the body is moved after step 1, in every scene; the ground is found then too.] Serial is repeatable, so these give the scene's own sensitivity (its chaos);
//   parallel   3 runs, `clashFallback: 'parallel'`.
// "The serial family" below is the 6 serial and perturbed runs.
// Cadence: one step a "frame", the GPU awaited after every step, as cap-hits.ts (a readback the sim or World starts
// lands before the next step; on the page it can land up to 3 steps later).
//
// Measures. Every step: the counters raw (bodies pending, C_CLASHES; held), the whole body buffer (rigid bodies and
// particles) and the joint buffer.
//   non-finite     words of the body buffer that are not finite, summed over the run;
//   ground         the ground is the fixed box with the largest footprint. "Under" is a dynamic body's or particle's
//                  centre below its top face, within its edges: the most on any step, and at the end. "Lost through"
//                  is a centre over 1 m below the top within its edges at the end (off its edges is "fell off");
//   reach          the largest distance from the up axis through the origin of any dynamic body on any step (m);
//   top speed      the highest linear speed of any dynamic body or particle on any step (m/s);
//   energy         kinetic (½mv² + ½Σ Iω², as GpuSim3D's) and mechanical (kinetic + m|g|h) over the dynamic bodies
//                  and particles: the peak kinetic energy, and the largest gain of mechanical energy in one step
//                  (steps on which an interaction is driven or the dynamic count changes, and the step after, left
//                  out). Kinematic drivers and wind put energy in under serial too, so it is compared, not zero;
//   joints         hard ball rows (joints, hinges, swing-twist joints with a linear stiffness of 1e30 or more): the
//                  largest anchor separation on any step (m), and the hard rows live at the start and at the end
//                  (the difference is joints broken);
//   strain         distance rows (cloth and particle edges; stiffness not 0): the largest |pA − pB| / rest − 1 on
//                  any step;
//   depth          from the solver's own contact records read back from the GPU (the manifold and contact buffers the
//                  step just wrote: each point's C0 along the normal, the overlap at that step's start, so a step's
//                  damage shows in the next step's record), NOT a CPU narrowphase. Read on every step with pending
//                  bodies, the 10 steps after each ("clash windows"), every 20th step, and the last step.
//                  Body-against-body (both ends dynamic) and against static (one end not) apart: the deepest point
//                  (m) in the clash windows, over all sampled steps, and at the last step; and the points deeper than
//                  10 mm at the last step. A pair that no longer overlaps has no record: a body that went through
//                  another shows in the ground, reach and lost measures, not here;
//   rest           dynamic bodies and particles faster than 0.05 m/s at the end (those lost or fallen off left out);
//   divergence     dynamic bodies over 1 cm from where serial run 1 has them at the end;
//   time           the step's wall time (submit to queue done, readbacks not included): median over steps 11-1,800,
//                  the worst step, and the steps over 5 times the median. Secondary: the lead's question is safety.
//
// Bounds, fixed and committed before the first run (2026-12-06). For a measure x, F is the largest value over the
// serial family; a parallel run passes when:
//   B1 non-finite: 0.                                                                            [catastrophic]
//   B2 under the ground (most on any step, and at the end): at most F + max(1, ceil(0.00005 × dynamic)).
//      Lost through the ground: the same allowance.                                              [catastrophic]
//   B3 top speed: at most 1.5 × F.                                                               [catastrophic]
//   B4 largest one-step gain of mechanical energy: at most max(1.5 × F, 1% of the family's peak kinetic energy);
//      peak kinetic energy: at most 1.25 × F.                                                    [catastrophic]
//   B5 reach: at most 1.25 × F + 1 m.                                                            [catastrophic]
//   B6 joints: largest anchor separation at most 1.5 × F + 1 mm; joints broken at most 1.25 × F + 2.   [visible]
//   B7 strain: at most 1.25 × F + 0.005.                                                         [visible]
//   B8 depth, body-against-body and against static each: the deepest in parallel's clash windows at most
//      1.5 × F(the family's deepest over all its sampled steps) + 5 mm; at the last step the deepest at most
//      1.5 × F + 5 mm and the points deeper than 10 mm at most 1.25 × F + 5.                     [visible]
//   B9 rest: moving at the end at most 1.25 × F + max(5, ceil(0.001 × dynamic)).                 [visible]
// A scene's verdict: "catastrophic" if any parallel run misses B1-B5, "visible" if any misses B6-B9, else "clean".
// The stress scene (forced) is reported under the same bounds but is not a shipped behaviour: by the rule fixed here
// it counts against the default only if it misses B1, B3 or B4 (non-finite state or an energy or speed blow-up);
// its other bounds are reported as what an unrelieved race costs.
//
// Predictions, stated and committed before the first run (2026-12-06):
//   R1 Every shipped scene and both reference scenes are "clean": no parallel run misses a bound.
//   R2 Serial repeats itself: its 3 runs have the same pending steps and counts and end bit for bit alike (no body
//      differing at all), in every scene.
//   R3 The scenes are chaotic by themselves: in Brick Ring 28k and 110k, Brick Walls, Wall Smash, Custom, the dense
//      landing and the hub, each perturbed run ends with over 5% of the dynamic bodies over 1 cm from serial run 1;
//      and parallel's count is 0.5-2 times the perturbed runs' mean there.
//   R4 Scenes pending only in steps 1-10 (Wall Smash, showcase-mass-ratio, cape-crowd, flag-pole, particle-sheet):
//      parallel has pending bodies only in steps 1-10 too, and its top speed, peak kinetic energy and largest strain
//      are within 10% of the serial family's range.
//   R5 Depth: in every shipped and reference scene parallel's deepest body-against-body point in its clash windows is
//      at most the serial family's deepest over its sampled steps (no allowance needed); B8 is the bound I expect to
//      come closest to missing, in the dense landing and the hub.
//   R6 forced: bodies pending on over 80% of steps 11-1,800 in both builds. Parallel stays finite and within B3 and
//      B4 (no blow-up) and within B8 (depth). It misses B9: the pile does not come to rest as serial's does (a
//      Jacobi-style update of touching bodies overshoots), with over 1.25 × F + 5 bodies moving at the end.
//   R7 Timing, parallel: no step of 11-1,800 over 10 times the run's median in any scene but forced's serial runs;
//      serial has such steps in Brick Ring 110k (over 30) and Ragdolls on Cloth (at least 4).
//
// First run (2026-12-06, all 14 scenes, source 2cc2a91; load averages 2.8-4.2 at the start, then other sessions' work:
// 11-47 from Brick Ring 28k's third run on, with 3-32 other GPU test processes from showcase-mass-ratio on. Counts and
// states stand, since serial repeated bit for bit throughout; no timing from this run counts).
//   Verdicts by the rule above: clean in 12 scenes. flag-pole "catastrophic": MISSED (2026-12-06) B4 peak kinetic
//   energy (parallel 7,232, 8,476, 8,476 against a limit of 7,593), B7 strain (26.6%, 44.3%, 44.3% against 34.1%) and
//   B9 moving at the end (249, 169, 169 against 6.25; the serial family 0-1). forced: MISSED (2026-12-06) B5 reach in
//   one run of three (81.8 m against 62.5 m), which by the rule fixed above does not count against the default.
//   R1 MISSED (2026-12-06): flag-pole is not clean. The other 12 are.
//   What the flag-pole misses are, read from the run (not a rewording of the bounds): its peak kinetic energy and top
//   speed are a thrown ball's that left the 12 m slab and fell for the rest of the run (1 fell off in serial, 2 in every
//   perturbed and parallel run; the perturbed runs' peaks are 3,882-6,074 against serial's 4,259), so B4 there measures
//   how long a ball has fallen, which this script's energy measure did not exclude; the strain peak is a ball's hit.
//   B9 is not explained by that: the flag is at rest at step 1,800 in all 6 serial-family runs and 169-249 of its
//   1,000 particles move faster than 0.05 m/s in all 3 parallel runs, though bodies are pending in steps 1-10 only.
//   R2-R7: see docs/FINDINGS.md 2026-12-06 for each (R2 held; R3, R4, R5, R6 and R7 each missed in part).
//
// Second run, predictions before it (2026-12-06): flag-pole only, to find what B9's miss is. Added: `flag-pole (no
// throw)`, the same scene with no ball thrown; a fifth argument, the runs of each kind (the perturbed bodies are then
// the dynamic slots at k/(runs+1) of the list); and, printed every 150 steps for every run, the bodies moving faster
// than 0.05 m/s and the kinetic energy of the bodies not fallen off ("kept"). The bounds are not changed; "kept
// kinetic energy" is reported beside B4, not instead of it. 6 runs of each kind.
//   T1 flag-pole (no throw): parallel is clean on every bound and at most 6 bodies move at the end in every run, as
//      in serial: without the balls the flag hangs still by step 1,800 in both builds.
//   T2 flag-pole (with the throws): all 6 perturbed runs end with at most 6 moving; at least 4 of 6 parallel runs end
//      with over 6 moving. So the difference is not the scene's own chaos.
//   T3 In the parallel runs that end moving, the moving count is already over 6 at step 300, before the first throw
//      (the race in steps 1-10 leaves the flag swinging longer), and their kept kinetic energy at step 1,800 is over 10
//      times serial's.
//
// Second run (2026-12-06, source d1ad384, flag-pole (no throw) and flag-pole, 6 runs of each kind; load averages 68
// falling to 4, 0-29 other GPU test processes: no timing counts). In run two all 6 parallel runs with the throws were
// one state (169 moving); in the first run one of three differed (249).
//   T1 MISSED (2026-12-06): without a ball thrown, parallel misses B4's one-step gain in 5 of 6 runs (0.26-0.38 J
//      against a limit of 0.104 J) and, in one run, the peak kinetic energy (4.81 against 3.98) and B7 strain (27.9%
//      against 17.2%). 5 of 6 parallel runs end with 934-1,003 of the 1,004 bodies moving and a kinetic energy that
//      rose from 0.009-0.10 J at step 450 to 1.5-3.0 J at step 1,500; the sixth ends with 52 moving. B9 itself "held"
//      only because one perturbed serial run (of 6) does the same (1,001 moving, 2.1 J and rising at step 1,800),
//      which set the limit at 1,256. Serial itself ends still (0 moving, 5e-5 J).
//   T2 MISSED (2026-12-06) on the perturbed runs: 2 of 6 end with over 6 moving (31 and 1,002), so the flag swinging
//      without rest is within the scene's own chaos. Held on parallel: 6 of 6 over 6 moving (169 each: one state).
//   T3 MISSED (2026-12-06): at step 300 parallel has fewer moving than serial (340 against 979: every build's flag is
//      still settling then), and with the throws its kept kinetic energy at step 1,800 is 0.05 J against serial's
//      0.61 J (a ball still rolling on the slab in serial).
//   Reading: the flag pole has a self-excited motion that needs no ball and no pending body after step 10: its energy
//   grows over hundreds of steps from under 0.01 J. The serial family reaches it in 2 of 12 perturbed runs (and in
//   neither serial run); parallel in 5 of 6 without throws (3 distinct states, 2 of them growing) and in its one state
//   with throws. The bounds as fixed call flag-pole not clean in both runs. Whether parallel's first 10 steps make
//   the motion likelier, or 3 distinct parallel states are too few to say, is not settled here.
//
//   node --experimental-transform-types --no-warnings scripts/clash-parallel-safety.ts [scene,...] [steps] [json file] [runs]
// Scene names as printed (e.g. "Brick Ring (28k)", "cape-crowd", "dense landing", "hub", "forced"); default all.

import { buildCrowd, COUNTS as CAPE_COUNTS, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildFlagPole, WORLD as FLAG_POLE_WORLD } from '../examples/flag-pole-scene.ts';
import { buildParticleSheet, WORLD as SHEET_WORLD } from '../examples/particle-sheet-scene.ts';
import { buildMassRatio, START_RATIO, worldOptions as massRatioOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, C_MANIFOLDS, C_STEP_HELD, CONTACT_WORDS, J_DIST_REST, J_PEN_LIN, J_RA, J_RB, JOINT_FLOATS, K_RB, MANIFOLD_WORDS, SHAPE_BOX, T_DISTANCE, T_HINGE, T_JOINT, T_SWING_TWIST } from '../src/avbd3d/gpu/layout.ts';
import { type ClashFallback, type GpuCounters3D, gpuParams3D, type GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D, sceneData3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, C_CONTACTS, COUNTER_WORDS } from '../src/core/gpu-layout.ts';
import { type Quat, World } from '../src/lib/index.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const ALL = ['Brick Ring (28k)', 'Brick Ring (110k)', 'Brick Walls (27k)', 'Ragdolls on Cloth (24k)', 'Wall Smash (2k)', 'Jointed Drop (34k)', 'Custom', 'showcase-mass-ratio', 'cape-crowd', 'flag-pole', 'particle-sheet', 'dense landing', 'hub', 'forced'];
const SCENES = process.argv[2] && process.argv[2] !== 'all' ? process.argv[2].split(',') : ALL;
const STEPS = Number(process.argv[3] ?? 1800);
const JSON_OUT = process.argv[4];
const REPEATS = Number(process.argv[5] ?? 3);
const WINDOW = 10, SAMPLE = 20, DEEP = 0.01, MOVING = 0.05, HARD = 1e30;
const FORCED = { cap: 6, rounds: 2 };
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|colour-|cap-hits|clash-parallel\\.ts)' | wc -l").toString().trim()); } catch { return NaN; } };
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

// --- Scenes ------------------------------------------------------------------------------------

interface Runner {
  solver: GpuSolver3D;
  step(n: number): void | Promise<void>;
  acts?: { at: number; name: string; act(): void | Promise<void> }[];
  destroy(): void;
}
type Make = (build: ClashFallback) => Promise<Runner>;

const playground = (name: string): Make => async (build) => {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`no playground scene named ${name}`);
  const opts = scene.options ?? {};
  const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const sim = createGpuSim3D(gpu, name, params, undefined, undefined, sceneData3D(name), { clashFallback: build });
  return { solver: sim.solver, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy() };
};
const worldRunner = (world: World, extra: Partial<Runner> = {}): Runner => ({ solver: world.solver, step: () => { world.step(); }, destroy: () => world.destroy(), ...extra });
const BOX_STORAGE = { growth: 'adaptive', perBody: { pairs: 8, manifolds: 6, contacts: 24 } } as const;
const turned = (rand: () => number, most: number): Quat => {
  const axis = [rand() - 0.5, rand() - 0.5, rand() - 0.5], a = most * rand(), l = Math.hypot(...axis) || 1, s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};
/** colour-clash.ts' pour (cap-hits.ts' dense landing). */
async function denseLanding(build: ClashFallback): Promise<World> {
  const world = await World.create({ device: gpu, maxBodies: 1024 + 2304 + 1, storage: BOX_STORAGE, clashFallback: build });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  for (let k = 0; k < 4; k++) for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) world.addBox({ size: [0.3, 0.3, 0.3], position: [(i - 7.5) * 0.302, 0.151 + k * 0.301, (j - 7.5) * 0.302], friction: 0.5 });
  const rand = random(3766);
  for (let l = 0; l < 16; l++) for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) {
    const s = () => 0.25 * (0.9 + 0.2 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 5.5) * 0.4, 7.4 + l * 0.4, (j - 5.5) * 0.4], rotation: turned(rand, 0.3), friction: 0.5 });
  }
  return world;
}
/** colour-clash.ts' hub. */
async function hub(build: ClashFallback): Promise<World> {
  const world = await World.create({ device: gpu, maxBodies: 1200 + 2, storage: BOX_STORAGE, clashFallback: build });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  world.addBox({ size: [5, 0.2, 5], position: [0, 0.1, 0], friction: 0.5 });
  const rand = random(3767);
  for (let l = 0; l < 3; l++) for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) {
    const s = () => 0.2 * (0.95 + 0.1 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 9.5) * 0.25, 5.7 + l * 0.3, (j - 9.5) * 0.25], rotation: turned(rand, 0.15), friction: 0.5 });
  }
  return world;
}

const MAKERS: Record<string, Make> = {
  ...Object.fromEntries(ALL.slice(0, 7).map((name) => [name, playground(name)])),
  'showcase-mass-ratio': async (build) => {
    const world = await World.create({ device: gpu, ...massRatioOptions(), clashFallback: build });
    const scene = buildMassRatio(world, START_RATIO);
    return worldRunner(world, { acts: [{ at: 301, name: 'Pull out supports', act: () => { const t = scene.nearest(0, 0); if (t) scene.knock(t); } }] });
  },
  'cape-crowd': async (build) => {
    const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start), clashFallback: build });
    const crowd = buildCrowd(world, CAPE_COUNTS.start);
    let time = 0;
    return worldRunner(world, { step: () => { time += world.dt; crowd.frame(time); world.step(); } });
  },
  'flag-pole': async (build) => {
    const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD, clashFallback: build });
    const pole = buildFlagPole(world);
    return worldRunner(world, { acts: [301, 361].map((at) => ({ at, name: 'Throw a ball', act: () => { pole.throwBall([4, 3, 6], [0, 2.5, 0]); } })) });
  },
  'flag-pole (no throw)': async (build) => {
    const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD, clashFallback: build });
    buildFlagPole(world);
    return worldRunner(world);
  },
  'particle-sheet': async (build) => {
    const world = await World.create({ device: gpu, ...SHEET_WORLD, clashFallback: build });
    buildParticleSheet(world);
    return worldRunner(world);
  },
  'dense landing': async (build) => worldRunner(await denseLanding(build)),
  hub: async (build) => worldRunner(await hub(build)),
  forced: async (build) => {
    const world = await denseLanding(build);
    const s = world.solver as unknown as { colorCap: number; colorRounds: number; adaptColors(c: GpuCounters3D): void };
    const shipped = s.adaptColors.bind(world.solver);
    const hold = () => { s.colorCap = FORCED.cap; s.colorRounds = FORCED.rounds; };
    s.adaptColors = (c) => { shipped(c); hold(); };
    hold();
    return worldRunner(world);
  },
};

// --- Measuring ---------------------------------------------------------------------------------

type Inner = {
  bodyCount: number; particleBase: number; particleCount: number; jointCount: number; manifoldCapacity: number; contactCapacity: number;
  bodyBuffer: GPUBuffer; params: { gravity: number; up: [number, number, number] };
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; jointInfo(): Int32Array;
  storage: { counterBuffer: GPUBuffer; jointBuffer: GPUBuffer; parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] };
};
interface Depth { deepest: number; deep: number }
interface DepthSet { bodyWindow: number; bodyAll: number; bodyEnd: Depth; staticWindow: number; staticAll: number; staticEnd: Depth }
interface Run {
  kind: 'serial' | 'perturbed' | 'parallel'; note: string; load: string; jobs: number;
  slots: number; dynamic: number; pendingSteps: number; pendingLate: number; pendingList: string; pendingMost: number; held: number;
  nonFinite: number; underMost: number; underEnd: number; lostThrough: number; fellOff: number; hasGround: boolean;
  reach: number; topSpeed: number; peakKinetic: number; gain: number; gainStep: number; kineticEnd: number;
  jointGap: number; hardStart: number; hardEnd: number; strain: number; depth: DepthSet; depthReads: number;
  moving: number; series: string[]; pos: Float32Array; med: number; worst: number; worstStep: number; over5: number; over10: number;
}

const rot = (q: ArrayLike<number>, o: number, v: ArrayLike<number>, vo: number): [number, number, number] => {
  const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3], a = v[vo], b = v[vo + 1], c = v[vo + 2];
  const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
  return [a + w * tx + (y * tz - z * ty), b + w * ty + (z * tx - x * tz), c + w * tz + (x * ty - y * tx)];
};

async function one(make: Make, kind: Run['kind'], repeat: number): Promise<Run> {
  const at = load(), jobs = gpuJobs();
  const r = await make(kind === 'parallel' ? 'parallel' : 'serial');
  const s = r.solver as unknown as Inner;
  const slots = () => (s.particleCount > 0 ? s.particleBase + s.particleCount : s.bodyCount);
  const readBodies = async () => new Float32Array(await s.read(s.bodyBuffer, slots() * BODY_FLOATS * 4));
  const up = [...s.params.up], g = Math.abs(s.params.gravity);
  const axis = up.findIndex((u) => Math.abs(u) > 0.9), h1 = (axis + 1) % 3, h2 = (axis + 2) % 3;
  const sign = Math.sign(up[axis]);
  // After the first step (a World uploads its bodies with it): the ground (the fixed box with the largest footprint)
  // and the perturbed body
  let b0: Float32Array = new Float32Array(0), ground = -1, go = 0, top = -Infinity, note = '';
  const onGround = (b: Float32Array, o: number) => ground >= 0 && Math.abs(b[o + B_POS + h1] - b0[go + B_POS + h1]) < b0[go + B_SIZE + h1] / 2 && Math.abs(b[o + B_POS + h2] - b0[go + B_POS + h2]) < b0[go + B_SIZE + h2] / 2;
  const start = (b: Float32Array) => {
    b0 = b;
    let foot = 0;
    for (let i = 0; i < b0.length / BODY_FLOATS; i++) {
      const o = i * BODY_FLOATS, f = b0[o + B_SIZE + h1] * b0[o + B_SIZE + h2];
      if (!(b0[o + B_SIZE + 3] > 0) && b0[o + B_ANGVEL + 3] === SHAPE_BOX && f > foot) { ground = i; foot = f; }
    }
    go = ground * BODY_FLOATS;
    top = ground < 0 ? -Infinity : sign * b0[go + B_POS + axis] + b0[go + B_SIZE + axis] / 2;
    run.hasGround = ground >= 0;
    if (kind !== 'perturbed') return;
    const dyn: number[] = [];
    for (let i = 0; i < b0.length / BODY_FLOATS; i++) if (b0[i * BODY_FLOATS + B_SIZE + 3] > 0) dyn.push(i);
    const i = dyn[Math.floor((dyn.length * (repeat + 1)) / (REPEATS + 1))], o = i * BODY_FLOATS + B_POS;
    const was = b0[o];
    let now = Math.fround(was + 1e-6);
    if (now === was) { const f = new Float32Array([was]), u = new Uint32Array(f.buffer); u[0] += was >= 0 ? 1 : -1; now = f[0]; }
    gpu.queue.writeBuffer(s.bodyBuffer, o * 4, new Float32Array([now]));
    run.note = `slot ${i} moved ${((now - was) * 1e6).toFixed(3)} µm along x after step 1`;
  };
  const ms: number[] = [], pendingAt: [number, number][] = [];
  const run: Run = {
    kind, note, load: at, jobs, slots: 0, dynamic: 0, pendingSteps: 0, pendingLate: 0, pendingList: '', pendingMost: 0, held: 0,
    nonFinite: 0, underMost: 0, underEnd: 0, lostThrough: 0, fellOff: 0, hasGround: false, reach: 0, topSpeed: 0, peakKinetic: 0, gain: 0, gainStep: 0, kineticEnd: 0,
    jointGap: 0, hardStart: -1, hardEnd: 0, strain: 0,
    depth: { bodyWindow: 0, bodyAll: 0, bodyEnd: { deepest: 0, deep: 0 }, staticWindow: 0, staticAll: 0, staticEnd: { deepest: 0, deep: 0 } }, depthReads: 0,
    moving: 0, series: [], pos: new Float32Array(0), med: 0, worst: 0, worstStep: 0, over5: 0, over10: 0,
  };
  let lastMech = NaN, lastDynamic = -1, skipGain = 0, windowLeft = 0;
  for (let n = 1; n <= STEPS; n++) {
    for (const a of r.acts ?? []) if (a.at === n) { await a.act(); skipGain = 2; }
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    await r.step(n);
    await gpu.queue.onSubmittedWorkDone();
    ms.push(performance.now() - t);
    const [cw, b, jw] = await Promise.all([s.read(s.storage.counterBuffer, COUNTER_WORDS * 4), readBodies(), s.read(s.storage.jointBuffer, s.jointCount * JOINT_FLOATS * 4)]);
    const c = new Uint32Array(cw), j = new Float32Array(jw);
    const held = c[C_STEP_HELD] !== 0, pending = held ? 0 : c[C_CLASHES];
    if (n === 1) start(b);
    if (held) run.held++;
    if (pending > 0) { pendingAt.push([n, pending]); windowLeft = WINDOW + 1; }
    // Bodies and particles
    let dynamic = 0, under = 0, kinetic = 0, mech = 0, moving = 0, lost = 0, off = 0, kept = 0;
    for (let i = 0; i < b.length / BODY_FLOATS; i++) {
      const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
      if (!(m > 0)) continue;
      dynamic++;
      let bad = false;
      for (let k = 0; k < BODY_FLOATS; k++) if (!Number.isFinite(b[o + k])) { run.nonFinite++; bad = true; }
      if (bad) continue;
      const h = sign * b[o + B_POS + axis], on = onGround(b, o);
      if (h < top && on) under++;
      const gone = ground >= 0 && h < top - 1;
      if (gone) { if (on) lost++; else off++; }
      run.reach = Math.max(run.reach, Math.hypot(b[o + B_POS + h1], b[o + B_POS + h2]));
      const v2 = b[o + B_VEL] ** 2 + b[o + B_VEL + 1] ** 2 + b[o + B_VEL + 2] ** 2;
      const speed = Math.sqrt(v2);
      run.topSpeed = Math.max(run.topSpeed, speed);
      const k = 0.5 * m * v2 + 0.5 * (b[o + B_MOMENT] * b[o + B_ANGVEL] ** 2 + b[o + B_MOMENT + 1] * b[o + B_ANGVEL + 1] ** 2 + b[o + B_MOMENT + 2] * b[o + B_ANGVEL + 2] ** 2);
      kinetic += k;
      mech += k + m * g * h;
      if (!gone) kept += k;
      if (!gone && speed > MOVING) moving++;
    }
    if (n % 150 === 0) run.series.push(`${n}:${moving}/${kept.toPrecision(3)}`);
    run.underMost = Math.max(run.underMost, under);
    run.peakKinetic = Math.max(run.peakKinetic, kinetic);
    if (skipGain === 0 && dynamic === lastDynamic && mech - lastMech > run.gain) { run.gain = mech - lastMech; run.gainStep = n; }
    if (skipGain > 0) skipGain--;
    lastMech = mech; lastDynamic = dynamic;
    // Joints and distance rows
    const info = s.jointInfo();
    let hard = 0;
    const world = (i: number, r: number): [number, number, number] => {
      const o = i * BODY_FLOATS, p = rot(b, o + B_ROT, j, r);
      return [p[0] + b[o + B_POS], p[1] + b[o + B_POS + 1], p[2] + b[o + B_POS + 2]];
    };
    for (let q = 0; q < s.jointCount; q++) {
      const type = info[q * 4], o = q * JOINT_FLOATS;
      const ball = type === T_JOINT || type === T_HINGE || type === T_SWING_TWIST;
      if (!ball && type !== T_DISTANCE) continue;
      const stiff = j[o + J_PEN_LIN + 3];
      if (ball ? !(stiff >= HARD) : stiff === 0) continue;
      const a = info[q * 4 + 1], pa = a >= 0 ? world(a, o + J_RA) : [j[o + J_RA], j[o + J_RA + 1], j[o + J_RA + 2]], pb = world(info[q * 4 + 2], o + J_RB);
      const d = Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
      if (!Number.isFinite(d)) continue;
      if (ball) { hard++; run.jointGap = Math.max(run.jointGap, d); }
      else if (j[o + J_DIST_REST] > 0) run.strain = Math.max(run.strain, d / j[o + J_DIST_REST] - 1);
    }
    if (run.hardStart < 0) run.hardStart = hard;
    run.hardEnd = hard;
    // Contact depths: the clash windows, every SAMPLE steps, the last step
    const inWindow = windowLeft > 0;
    if (windowLeft > 0) windowLeft--;
    if (inWindow || n % SAMPLE === 0 || n === STEPS) {
      const pairs = Math.min(c[C_MANIFOLDS], s.manifoldCapacity), points = Math.min(c[C_CONTACTS], s.contactCapacity);
      const body: Depth = { deepest: 0, deep: 0 }, fixed: Depth = { deepest: 0, deep: 0 };
      if (!held && pairs && points) {
        const last = 1 - s.storage.parity;
        const [mw, kw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
        const mu = new Uint32Array(mw), kf = new Float32Array(kw);
        const mass = (i: number) => (i * BODY_FLOATS < b.length ? b[i * BODY_FLOATS + B_SIZE + 3] : 0);
        for (let m = 0; m < pairs; m++) {
          const o = m * MANIFOLD_WORDS, into = mass(mu[o]) > 0 && mass(mu[o + 1]) > 0 ? body : fixed;
          for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < points; k++) {
            const d = -kf[k * CONTACT_WORDS + K_RB + 3];
            if (!(d > 0)) continue;
            into.deepest = Math.max(into.deepest, d);
            if (d > DEEP) into.deep++;
          }
        }
        run.depthReads++;
      }
      const D = run.depth;
      D.bodyAll = Math.max(D.bodyAll, body.deepest); D.staticAll = Math.max(D.staticAll, fixed.deepest);
      if (inWindow) { D.bodyWindow = Math.max(D.bodyWindow, body.deepest); D.staticWindow = Math.max(D.staticWindow, fixed.deepest); }
      if (n === STEPS) { D.bodyEnd = body; D.staticEnd = fixed; }
    }
    if (n === STEPS) {
      run.slots = b.length / BODY_FLOATS; run.dynamic = dynamic; run.underEnd = under; run.lostThrough = lost; run.fellOff = off; run.moving = moving; run.kineticEnd = kinetic;
      run.pos = new Float32Array(run.slots * 3);
      for (let i = 0; i < run.slots; i++) {
        const o = i * BODY_FLOATS;
        if (b[o + B_SIZE + 3] > 0) run.pos.set(b.subarray(o + B_POS, o + B_POS + 3), i * 3); else run.pos[i * 3] = NaN;
      }
    }
  }
  r.destroy();
  const late = ms.slice(10);
  run.med = median(late); run.worst = Math.max(...late); run.worstStep = 11 + late.indexOf(run.worst);
  run.over5 = late.filter((x) => x > 5 * run.med).length; run.over10 = late.filter((x) => x > 10 * run.med).length;
  run.pendingSteps = pendingAt.length; run.pendingLate = pendingAt.filter(([n]) => n > 10).length;
  run.pendingMost = Math.max(0, ...pendingAt.map(([, p]) => p));
  run.pendingList = pendingAt.map(([n, p]) => `${n}:${p}`).join(' ');
  return run;
}

/** Dynamic bodies of `a` over `d` metres from where `b` has them (or not there in one of them). */
function apart(a: Run, b: Run, d: number): number {
  let n = 0;
  for (let i = 0; i < Math.min(a.pos.length, b.pos.length); i += 3) {
    if (Number.isNaN(a.pos[i]) && Number.isNaN(b.pos[i])) continue;
    if (!(Math.hypot(a.pos[i] - b.pos[i], a.pos[i + 1] - b.pos[i + 1], a.pos[i + 2] - b.pos[i + 2]) <= d)) n++;
  }
  return n;
}

// --- Bounds ------------------------------------------------------------------------------------

interface Check { bound: string; kind: 'catastrophic' | 'visible'; value: number; limit: number; ok: boolean }
function checks(p: Run, family: Run[]): Check[] {
  const F = (f: (r: Run) => number) => Math.max(...family.map(f));
  const dyn = p.dynamic;
  const few = Math.max(1, Math.ceil(0.00005 * dyn));
  const out: Check[] = [];
  const add = (bound: string, kind: Check['kind'], value: number, limit: number) => out.push({ bound, kind, value, limit, ok: value <= limit });
  add('B1 non-finite', 'catastrophic', p.nonFinite, 0);
  add('B2 under the ground, most', 'catastrophic', p.underMost, F((r) => r.underMost) + few);
  add('B2 under the ground, end', 'catastrophic', p.underEnd, F((r) => r.underEnd) + few);
  add('B2 lost through the ground', 'catastrophic', p.lostThrough, F((r) => r.lostThrough) + few);
  add('B3 top speed', 'catastrophic', p.topSpeed, 1.5 * F((r) => r.topSpeed));
  add('B4 one-step energy gain', 'catastrophic', p.gain, Math.max(1.5 * F((r) => r.gain), 0.01 * F((r) => r.peakKinetic)));
  add('B4 peak kinetic energy', 'catastrophic', p.peakKinetic, 1.25 * F((r) => r.peakKinetic));
  add('B5 reach', 'catastrophic', p.reach, 1.25 * F((r) => r.reach) + 1);
  add('B6 joint separation', 'visible', p.jointGap, 1.5 * F((r) => r.jointGap) + 0.001);
  add('B6 joints broken', 'visible', p.hardStart - p.hardEnd, 1.25 * F((r) => r.hardStart - r.hardEnd) + 2);
  add('B7 strain', 'visible', p.strain, 1.25 * F((r) => r.strain) + 0.005);
  add('B8 body depth, clash windows', 'visible', p.depth.bodyWindow, 1.5 * F((r) => r.depth.bodyAll) + 0.005);
  add('B8 body depth, end', 'visible', p.depth.bodyEnd.deepest, 1.5 * F((r) => r.depth.bodyEnd.deepest) + 0.005);
  add('B8 body points over 10 mm, end', 'visible', p.depth.bodyEnd.deep, 1.25 * F((r) => r.depth.bodyEnd.deep) + 5);
  add('B8 static depth, clash windows', 'visible', p.depth.staticWindow, 1.5 * F((r) => r.depth.staticAll) + 0.005);
  add('B8 static depth, end', 'visible', p.depth.staticEnd.deepest, 1.5 * F((r) => r.depth.staticEnd.deepest) + 0.005);
  add('B8 static points over 10 mm, end', 'visible', p.depth.staticEnd.deep, 1.25 * F((r) => r.depth.staticEnd.deep) + 5);
  add('B9 moving at the end', 'visible', p.moving, 1.25 * F((r) => r.moving) + Math.max(5, Math.ceil(0.001 * dyn)));
  return out;
}

// --- Run ---------------------------------------------------------------------------------------

const mm = (x: number) => (x * 1000).toFixed(1);
const rng = (v: number[], f: (x: number) => string = String) => (Math.min(...v) === Math.max(...v) ? f(v[0]) : `${f(Math.min(...v))}-${f(Math.max(...v))}`);
const results: Record<string, unknown> = {};
const verdicts: string[] = [];
console.log(`clash-parallel-safety: ${STEPS} steps, ${REPEATS} runs of serial, perturbed and parallel a scene; start ${load()}, other GPU jobs ${gpuJobs()}`);
for (const name of SCENES) {
  const make = MAKERS[name];
  if (!make) { console.log(`\n## ${name}: no such scene`); continue; }
  console.log(`\n## ${name}`);
  const runs: Run[] = [];
  for (let k = 0; k < REPEATS; k++) for (const kind of ['serial', 'perturbed', 'parallel'] as const) {
    const r = await one(make, kind, k);
    runs.push(r);
    const base = runs[0], D = r.depth;
    console.log(`\n${kind} ${k + 1}${r.note ? ` (${r.note})` : ''}: ${r.slots} slots, ${r.dynamic} dynamic; ${r.load}, other GPU jobs ${r.jobs}`);
    console.log(`  pending steps ${r.pendingSteps} (after step 10: ${r.pendingLate}), most ${r.pendingMost}; held ${r.held}; step:pending ${r.pendingList.length > 400 ? r.pendingList.slice(0, 400) + ' …' : r.pendingList || '-'}`);
    console.log(`  non-finite ${r.nonFinite}; under the ground most ${r.underMost}, end ${r.underEnd}${r.hasGround ? '' : ' (no ground found)'}; lost through ${r.lostThrough}, fell off ${r.fellOff}; reach ${r.reach.toFixed(2)} m; top speed ${r.topSpeed.toFixed(3)} m/s`);
    console.log(`  kinetic energy peak ${r.peakKinetic.toPrecision(5)}, end ${r.kineticEnd.toPrecision(5)}; largest one-step mechanical gain ${r.gain.toPrecision(4)} (step ${r.gainStep}); moving at the end ${r.moving}`);
    console.log(`  hard joints ${r.hardStart} → ${r.hardEnd}, largest separation ${mm(r.jointGap)} mm; largest strain ${(r.strain * 100).toFixed(3)}%`);
    console.log(`  depth (${r.depthReads} reads), body-body: windows ${mm(D.bodyWindow)} mm, all sampled ${mm(D.bodyAll)} mm, end ${mm(D.bodyEnd.deepest)} mm with ${D.bodyEnd.deep} over 10 mm; static: windows ${mm(D.staticWindow)} mm, all ${mm(D.staticAll)} mm, end ${mm(D.staticEnd.deepest)} mm with ${D.staticEnd.deep} over 10 mm`);
    console.log(`  step:moving/kept kinetic energy ${r.series.join(' ')}`);
    console.log(`  from serial 1 at the end: differing at all ${apart(r, base, 0)}, over 1 cm ${apart(r, base, 0.01)}, over 1 m ${apart(r, base, 1)}; step median ${r.med.toFixed(2)} ms, worst ${r.worst.toFixed(1)} ms (step ${r.worstStep}, ${(r.worst / r.med).toFixed(1)}×), over 5× ${r.over5}, over 10× ${r.over10}`);
  }
  const of = (kind: Run['kind']) => runs.filter((r) => r.kind === kind);
  const family = runs.filter((r) => r.kind !== 'parallel'), par = of('parallel');
  console.log(`\n### ${name}: summary`);
  for (const kind of ['serial', 'perturbed', 'parallel'] as const) {
    const rs = of(kind);
    console.log(`${kind}: pending steps ${rng(rs.map((r) => r.pendingSteps))} (late ${rng(rs.map((r) => r.pendingLate))}, most ${rng(rs.map((r) => r.pendingMost))}); non-finite ${rng(rs.map((r) => r.nonFinite))}; under most ${rng(rs.map((r) => r.underMost))}, end ${rng(rs.map((r) => r.underEnd))}; lost ${rng(rs.map((r) => r.lostThrough))}; reach ${rng(rs.map((r) => r.reach), (x) => x.toFixed(1))} m; top speed ${rng(rs.map((r) => r.topSpeed), (x) => x.toFixed(2))} m/s; peak KE ${rng(rs.map((r) => r.peakKinetic), (x) => x.toPrecision(4))}; gain ${rng(rs.map((r) => r.gain), (x) => x.toPrecision(3))}; joint ${rng(rs.map((r) => r.jointGap), mm)} mm, broken ${rng(rs.map((r) => r.hardStart - r.hardEnd))}; strain ${rng(rs.map((r) => r.strain * 100), (x) => x.toFixed(2))}%; body depth windows ${rng(rs.map((r) => r.depth.bodyWindow), mm)}, all ${rng(rs.map((r) => r.depth.bodyAll), mm)}, end ${rng(rs.map((r) => r.depth.bodyEnd.deepest), mm)} mm (${rng(rs.map((r) => r.depth.bodyEnd.deep))} over 10 mm); static depth windows ${rng(rs.map((r) => r.depth.staticWindow), mm)}, all ${rng(rs.map((r) => r.depth.staticAll), mm)}, end ${rng(rs.map((r) => r.depth.staticEnd.deepest), mm)} mm (${rng(rs.map((r) => r.depth.staticEnd.deep))}); moving ${rng(rs.map((r) => r.moving))}; over 1 cm from serial 1: ${rs.map((r) => apart(r, runs[0], 0.01)).join(', ')} of ${rs[0].dynamic}; differing at all: ${rs.map((r) => apart(r, runs[0], 0)).join(', ')}; median ${rng(rs.map((r) => r.med), (x) => x.toFixed(2))} ms, worst ${rng(rs.map((r) => r.worst), (x) => x.toFixed(1))} ms, over 10× ${rng(rs.map((r) => r.over10))}`);
  }
  const serial = of('serial');
  console.log(`serial repeats: pending lists ${serial.every((r) => r.pendingList === serial[0].pendingList) ? 'the same' : 'DIFFER'}; bodies differing at all from run 1: ${serial.map((r) => apart(r, serial[0], 0)).join(', ')}`);
  const all = par.map((p) => checks(p, family));
  const missed = all.flatMap((cs, k) => cs.filter((c) => !c.ok).map((c) => ({ ...c, run: k + 1 })));
  for (const c of all[0].map((x, i) => ({ bound: x.bound, values: all.map((cs) => cs[i].value), limit: x.limit, ok: all.every((cs) => cs[i].ok) }))) {
    console.log(`  ${c.ok ? 'held  ' : 'MISSED'} ${c.bound}: parallel ${c.values.map((v) => +v.toPrecision(4)).join(', ')}; limit ${+c.limit.toPrecision(4)}`);
  }
  const verdict = missed.some((c) => c.kind === 'catastrophic') ? 'catastrophic' : missed.length ? 'visible' : 'clean';
  const line = `${name}: ${verdict}${missed.length ? ` (${[...new Set(missed.map((c) => c.bound))].join('; ')})` : ''}`;
  console.log(`verdict ${line}`);
  verdicts.push(line);
  results[name] = { verdict, missed, runs: runs.map(({ pos: _pos, ...r }, i) => ({ ...r, apart0: apart(runs[i], runs[0], 0), apart1cm: apart(runs[i], runs[0], 0.01), apart1m: apart(runs[i], runs[0], 1) })), checks: all };
  if (JSON_OUT) writeFileSync(JSON_OUT, JSON.stringify(results, null, 1));
}
console.log(`\n## Verdicts\n${verdicts.join('\n')}\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
