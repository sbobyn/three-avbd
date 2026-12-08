// STE-3763, why `frictionPenaltyReset` throws bricks (docs/FINDINGS.md 2026-12-06 "`frictionPenaltyReset` against the
// default": a body lost in 5 of 5 nudged runs of Brick Ring (110k) and Brick Walls (27k), none by default). Headless
// Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX 1080. No timings. Nothing in `src` is
// changed by this file: variants rewrite the solve module's text as the device compiles it.
//
//   node --experimental-transform-types --no-warnings scripts/friction-reset-throws.ts find
//   node --experimental-transform-types --no-warnings scripts/friction-reset-throws.ts trace [case=<name part>]
//   node --experimental-transform-types --no-warnings scripts/friction-reset-throws.ts arms [case=<name part>]
//
// Cases (src/avbd3d/bench-scenes.ts), at the playground's parameters for Brick Walls (3 iterations) unless said:
//   one wall        brickGables(s, 1, 1, 20, [0])   210 bricks, one ball
//   four walls      brickGables(s, 1, 4, 20, [0])   840 bricks, one ball
//   gables 6.7k     brickGables(s, 4, 8, 20)        the bench case
//   Brick Walls 27k brickGables(s, 8, 16, 20, [2, 5])
//   Wall Smash 2k   wallSmash(s)                    10 iterations (the playground's)
// A run: 900 steps, bodies read every 10. THROWN: a dynamic body not finite, over 1 km from the origin, or faster
// than 100 m/s at a read (the balls enter at 30 m/s; the default's fastest body in Brick Walls is 78 m/s).
// Runs k > 0 have one brick built further along x by 1 µm (doubled until its f32 position changes).
// `clashFallback: 'serial'` throughout unless an arm says otherwise, so a run repeats.
//
// Part `find` (the smallest case that reproduces): every case, the default and the option, runs k = 0..2.
// Predictions (2026-12-06, before the first run):
//   A1 the default throws in no run of any case.
//   A2 the option throws in at least 2 of 3 runs of Brick Walls 27k (it lost bodies in 5 of 5 with 'parallel').
//   A3 the option throws in at least 1 of 3 runs of gables 6.7k. One wall and four walls: unknown, about even.
// Outcome (2026-12-06, the first run): A1 MISSED, and by the measure, not the solver: the three small cases read
// thrown under the default in 3 of 3 runs, first at reads 720-800, fastest 116-128 m/s. Those are bricks pushed off
// the edge of the ground, in free fall for 10 s and more. A2 held (3 of 3, first at read 50, 325.8 m/s; default 0,
// fastest 77.8). A3 cannot be read from that run. What is not free fall: one wall, the option, run 0 (read 40,
// 164.6 m/s); Brick Walls (read 50); Wall Smash, the option, run 1 (read 80, 218.3 m/s).
// The measure from here on (`find2` and every later part; `find` is left as it ran): THROWN is not finite, or a
// speed over 100 m/s of which over 60 m/s is not downward (z is up), which a fall cannot give.
//   node --experimental-transform-types --no-warnings scripts/friction-reset-throws.ts find2
// Predictions for `find2` (2026-12-06, before its run): A4 the default throws in no run of any case. A5 the option
// throws in 3 of 3 of Brick Walls 27k and in at least 1 of 3 of one wall (run 0).
//
// Part `trace`, on the smallest case `find` shows thrown (or `case=`): the option, run k of the first throw, bodies
// read every step. The first step a brick's speed rises by more than 20 m/s in one step: that brick, its speed before
// and after, its contacts as written by that step and the one before (partner, normal, penalties, forces, stick),
// and for the same step of the default run the same brick's contacts. Then per step from 20 before to that step, for
// both rules: contacts, contacts whose two tangential penalties are at the floor (1.0), contacts sticking, the
// largest normal penalty and the largest tangential one.
// Predictions (2026-12-06, before the first run):
//   B1 the brick that gains speed has, the step before, a contact with a normal penalty over 1e4 and a normal force
//      over 100× its weight (it is squeezed), and its tangential penalties at the floor.
//   B2 the default's same brick on that step has no row with tangential penalties at the floor among its sticking
//      contacts.
// (2026-12-06, after the first run: the 20 m/s trigger caught the ball's own blow, a brick from 0.10 to 29.42 m/s at
// step 25 against the default's 19.14: not a throw. The trigger from here on: the first step a body ends over 45 m/s,
// 1.5 times the ball's speed, having gained over 15 m/s in that step. B1-B3 stand as written and are read against it.)
//   B3 with the option at least a third of all contacts have floor tangential penalties in the 20 steps before;
//      by default under a tenth.
//
// Part `arms`, on the same case, 5 runs each (k = 0..4), thrown runs counted:
//   the option with 'serial'; with 'parallel'; with startAtRest off; with 10 iterations; and the default with
//   10 iterations.
// Predictions (2026-12-06, before the first run):
//   C1 'parallel' and 'serial' both throw (within 2 runs of each other): the throw is not the clash path.
//   C2 startAtRest off still throws (within 2 runs): not startAtRest.
//   C3 10 iterations throws in fewer runs than 3 iterations.
//
// Outcome of `trace` (2026-12-06, one wall, run 0): brick 73 goes from 10.95 to 106.14 m/s at step 34. It is pinched
// between the ball (normal force 3,115 and 3,328 N on a brick that weighs 2.45 N) and the brick under it. Under the
// option several of its rows have tangential penalties at the floor, 1.0, while carrying friction at the cone's bound
// (1,005 and 1,326 N on one row); by default the same brick on the same step has tangential penalties of 590-8,268 on
// every row. B1 held. B2 held. B3 MISSED: floor rows are 3-28% of contacts in the 20 steps before the ball's blow
// with the option, not a third, and 0-15% by default, not under a tenth in the first steps.
// Reading: a clamped row is a constant force with no stiffness. Where the bound is a squeeze's (1,000 N on 0.25 kg)
// and 3 iterations leave the rows unbalanced, the body's step is that force over m/dt² (900): metres an iteration.
//
// Part `screen`: script-only variants of what a clamped row's tangential penalties become (the option sets both to
// PENALTY_MIN, 1.0), each on Brick Walls 27k (runs k = 0..2), one wall and Wall Smash 2k (k = 0..4), 'serial',
// thrown by `find2`'s measure, beside the default and the option:
//   half      each is halved (not under 1.0) every dual iteration it is clamped.
//   floor05   each is lowered to max(1.0, bound / 0.05 m), bound = μ|F_n|: never raised; a row whose bound is small
//             (a 27 g box: 0.03 N) goes to the floor as the option's, a squeezed row keeps bound / 5 cm.
//   floor01, floor2   the same with 0.01 m and 0.2 m.
//   normal    each is lowered to max(1.0, μ × the row's normal penalty).
//   node --experimental-transform-types --no-warnings scripts/friction-reset-throws.ts screen
// Part `gains variant=<name>`: scripts/friction-reset-default.ts' `friction` and `riders` parts run with that variant
// in the option's place (its column is still printed as frictionPenaltyReset).
// Part `confirm variant=<name>`: Brick Ring 110k (4 iterations) and Brick Walls 27k, as shipped ('parallel'), 5 runs:
// the default, the option, the variant; runs with a body LOST (not finite or over 1 km out: the measure of the
// 2026-12-06 table) and runs with one thrown.
// The lead's bar for building one as an opt-in: 0 of 5 lost on both scenes AND the slide within 10% of Coulomb.
// Predictions (2026-12-06, before the first run of each):
//   D1 screen controls: the default throws nowhere; the option throws in 3 of 3 of Brick Walls and at least 1 of 5
//      of each of the others.
//   D2 `half` still throws in at least 2 of 3 of Brick Walls (at 3 iterations a squeezed row is at an eighth in a step).
//   D3 `floor05` and `floor01` throw in no run of any case; `floor2` throws in at least one.
//   D4 `normal` throws in no run.
//   D5 gains: `floor05` keeps the rested flat pushes at 1 and 2 m/s within 10% of Coulomb and the sine rider's gap at
//      10 iterations under 0.03 m in all three startAtRest cells (the bounds there are far under 1.0 × 5 cm).
//      `normal` does not (a resting row's normal penalty is about m/dt², so its tangential penalties stay near half
//      of it): the 2 m/s push over 10% long.
//   D6 confirm, for the variant that passes `screen` and `gains`: 0 of 5 lost on both scenes; the option 5 of 5.
//
// Outcomes (2026-12-06, first runs). find2: A4 held, A5 held (Brick Walls 3 of 3, one wall 1 of 3; Wall Smash 1 of 3).
// arms (run on Brick Walls 27k, where every run throws, not on one wall): C1 held, 'serial' 5 of 5 and 'parallel' 5
// of 5, the first throw at read 50 in both. C2 held, startAtRest off 5 of 5 (first at read 80). C3 MISSED: at 10
// iterations the option throws 70-175 bodies in 5 of 5, up to 60,567 m/s, from read 40; more iterations is worse.
// (The default at 10 iterations, not a shipped setting for this scene, has one body at 130 m/s at read 630 in 5 of
// 5: not looked into.)
// screen: D1 held (default 0 of 3, 0 of 5, 0 of 5; the option 3 of 3, 2 of 5, 2 of 5). D2 MISSED: `half` throws in
// 0 of 3 of Brick Walls (1 of 5 of Wall Smash). D3: `floor05` held (none); `floor01` missed (1 of 5 of Wall Smash,
// 118.5 m/s at read 770); `floor2` missed the other way (none thrown). D4 held (`normal`: none).
// gains: D5 held for `floor05` (-7.9% and -3.9%; rider gaps 0.0003 m) and MISSED for `normal`, which keeps them too:
// -4.3% and -3.6% at 1 and 2 m/s, the fresh late pushes at 2 and 4 m/s -1.4% and -1.7%, rider gaps 0.0036-0.0037 m.
// On the slopes `normal` is the default's to the digit (27 deg: +0.80% where the option and `floor05` are +7.16%).
// "lost" in the small cases counts bricks that fell off the ground's edge; it is read on the two large scenes only.
//
// confirm ('parallel', 5 runs): D6 held for both. Brick Walls 27k: default 0 of 5 lost, the option 5 of 5, `normal`
// 0 of 5, `floor05` 0 of 5. Brick Ring 110k: 0, 5, 0, 0 of 5. (Brick Walls' five runs read the same figures: the
// nudged brick is far from the balls.) `normal` is built as the opt-in `frictionPenaltyCap` (no length to choose,
// and the default's figures on the slopes).
//
// Part `piles variant=<name>`: the scenes the option left worse without throwing anything (2026-12-06 table),
// scripts/friction-reset-default.ts' `ensemble` (5 nudged runs a rule to step 900, its verdict rule) with the variant
// in the option's place: Box Pile (4k), pages: compounds as shipped, pages: ragdoll-pile, pages: showcase-scale.
// Predictions (2026-12-06, before its run), for `normal`: Q1 none of the four WORSE on energy or the fastest body
// (the cap keeps a loaded row stiff). Q2 movers over 1 mm: unknown, about even that Box Pile (4k) still reads WORSE
// (the option: 600 against 98).
//
// piles, `normal` (2026-12-06, the first run): Q1 held, none WORSE. Q2: Box Pile (4k) reads DIFFERENT-CHAOTIC (129
// movers, 86-271, against 98, 70-155). showcase-scale DIFFERENT-CHAOTIC (9,563 against 8,818), ragdoll-pile DIFFERENT
// (energy 0.051 against 0.047 J, fastest body the same 0.884 m/s). The compounds page as shipped is the default's to
// 0.00 mm: the rule is in its solve module (checked on a recording device) and changed nothing there.
//
// Outcomes: docs/FINDINGS.md 2026-12-06 "Why `frictionPenaltyReset` throws". Predictions stay as written.

import { brickGables, brickRing, wallSmash } from '../src/avbd3d/bench-scenes.ts';
import { B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type GpuContact, gpuParams3D, GpuSolver3D, type GpuSolverOptions, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const info = (gpu as unknown as { adapterInfo?: GPUAdapterInfo }).adapterInfo;
console.log(`adapter: ${info?.vendor ?? '?'} · ${info?.architecture ?? '?'} · ${info?.description ?? '?'}`);

const args = process.argv.slice(2);
const part = args[0];
const arg = (name: string) => args.find((a) => a.startsWith(`${name}=`))?.slice(name.length + 1);

// ---- Script-only variants of the reset (part `variants`; none until the trace is read) -------------------------------------
const RESET = '      pen.y = PENALTY_MIN;\n      pen.z = PENALTY_MIN;\n';
let variant = '';
const floorAt = (l: number) => `      let ccFloor = max(PENALTY_MIN, e.bounds / ${l});\n      pen.y = min(pen.y, ccFloor);\n      pen.z = min(pen.z, ccFloor);\n`;
const VARIANTS: Record<string, string> = {
  half: '      pen.y = max(PENALTY_MIN, 0.5 * pen.y);\n      pen.z = max(PENALTY_MIN, 0.5 * pen.z);\n',
  floor05: floorAt(0.05),
  floor01: floorAt(0.01),
  floor2: floorAt(0.2),
  normal: '      let ccFloor = max(PENALTY_MIN, mf.geo.w * pen.x);\n      pen.y = min(pen.y, ccFloor);\n      pen.z = min(pen.z, ccFloor);\n',
};
const applied: Record<string, number> = {};
const real = gpu.createShaderModule.bind(gpu);
gpu.createShaderModule = (d: GPUShaderModuleDescriptor) => {
  let code = d.code;
  if (variant && code.includes(RESET)) {
    if (code.split(RESET).length !== 2) throw new Error(`the reset is not there once in ${d.label}`);
    if (!(variant in VARIANTS)) throw new Error(`no variant ${variant}`);
    code = code.replace(RESET, VARIANTS[variant]);
    applied[variant] = (applied[variant] ?? 0) + 1;
  }
  return real({ ...d, code });
};

// ---- Cases -------------------------------------------------------------------------------------------------------------------
type Case = { name: string; build: (s: Solver) => void; iterations: number };
const CASES: Case[] = [
  { name: 'one wall', build: (s) => brickGables(s, 1, 1, 20, [0]), iterations: 3 },
  { name: 'four walls', build: (s) => brickGables(s, 1, 4, 20, [0]), iterations: 3 },
  { name: 'gables 6.7k', build: (s) => brickGables(s, 4, 8, 20), iterations: 3 },
  { name: 'Brick Walls 27k', build: (s) => brickGables(s, 8, 16, 20, [2, 5]), iterations: 3 },
  { name: 'Wall Smash 2k', build: (s) => wallSmash(s), iterations: 10 },
];
const RING: Case = { name: 'Brick Ring 110k', build: (s) => brickRing(s), iterations: 4 };
type Arm = { on: boolean; clash?: 'serial' | 'parallel'; startAtRest?: boolean; iterations?: number; variant?: string };
const nudgeBy = (x: number) => { let d = 1e-6; while (Math.fround(x + d) === Math.fround(x)) d *= 2; return d; };
const RUNS = 5;

function make(c: Case, arm: Arm, k: number): { solver: GpuSolver3D; step: () => void; weight: (i: number) => number } {
  const ref = new Solver();
  c.build(ref);
  const dyn = ref.bodies.filter((b) => b.mass > 0);
  if (k > 0) { const b = dyn[Math.floor((k * dyn.length) / RUNS)]; const d = nudgeBy(b.positionLin[0]); b.positionLin[0] += d; b.initialLin[0] += d; }
  variant = arm.variant ?? '';
  const options: GpuSolverOptions = { bodyCapacity: ref.bodies.length + 16, clashFallback: arm.clash ?? 'serial', ...(arm.on ? { frictionPenaltyReset: true } : {}) };
  const solver = new GpuSolver3D(gpu, ref, options);
  variant = '';
  const params = { ...gpuParams3D(), ...backendParams3D('gpu'), iterations: arm.iterations ?? c.iterations, up: REF_UP, ...(arm.startAtRest === false ? { startAtRest: false } : {}) };
  const masses = ref.bodies.map((b) => b.mass);
  return { solver, step: () => { Object.assign(solver.params, params); solver.step(); }, weight: (i) => masses[i] * 9.81 };
}

const speedOf = (b: Float32Array, i: number) => Math.hypot(b[i * BODY_FLOATS + B_VEL], b[i * BODY_FLOATS + B_VEL + 1], b[i * BODY_FLOATS + B_VEL + 2]);
const dynamic = (b: Float32Array, i: number) => b[i * BODY_FLOATS + B_SIZE + 3] > 0;
const gone = (b: Float32Array, i: number) => { const o = i * BODY_FLOATS; return ![b[o], b[o + 1], b[o + 2]].every(Number.isFinite) || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000; };

/** One run to `steps`: thrown bodies (the set over all reads), the fastest, and the first read with one thrown. */
async function run(c: Case, arm: Arm, k: number, steps = 900): Promise<{ thrown: number; fastest: number; first: number; lost: number }> {
  const { solver, step } = make(c, arm, k);
  try {
    const thrown = new Set<number>(), lost = new Set<number>();
    let fastest = 0, first = -1;
    for (let s = 1; s <= steps; s++) {
      step();
      if (s % 10) continue;
      solver.adapt(await solver.readCounters());
      const b = await solver.readBodies();
      for (let i = 0; i < Math.floor(b.length / BODY_FLOATS); i++) {
        if (!dynamic(b, i)) continue;
        const v = speedOf(b, i);
        if (gone(b, i)) lost.add(i);
        if (Number.isFinite(v)) fastest = Math.max(fastest, v);
        const o = i * BODY_FLOATS + B_VEL, notDown = Math.hypot(b[o], b[o + 1], Math.max(0, b[o + 2]));
        if (legacy ? gone(b, i) || !(v <= 100) : !Number.isFinite(v) || (v > 100 && notDown > 60)) { thrown.add(i); if (first < 0) first = s; }
      }
    }
    return { thrown: thrown.size, fastest, first, lost: lost.size };
  } finally {
    solver.destroy();
  }
}

const legacy = part === 'find';
const picked = (name: string) => { const only = arg('case'); return !only || name.toLowerCase().includes(only.toLowerCase()); };
const summary = (rs: { thrown: number; fastest: number; first: number; lost: number }[]) =>
  `lost in ${rs.filter((r) => r.lost > 0).length} of ${rs.length}; thrown in ${rs.filter((r) => r.thrown > 0).length} of ${rs.length} runs (bodies ${rs.map((r) => r.thrown).join(', ')}; first read ${rs.map((r) => r.first).join(', ')}; fastest ${rs.map((r) => r.fastest.toFixed(1)).join(', ')} m/s)`;

if (part === 'find' || part === 'find2') {
  for (const c of CASES) {
    if (!picked(c.name)) continue;
    for (const on of [false, true]) {
      const rs = [];
      for (let k = 0; k < 3; k++) rs.push(await run(c, { on }, k));
      console.log(`find, ${c.name} (${c.iterations} iterations), ${on ? 'frictionPenaltyReset' : 'default'}: ${summary(rs)}`);
    }
  }
}

if (part === 'arms') {
  const c = CASES.find((x) => picked(x.name))!;
  const arms: [string, Arm][] = [
    ["the option, 'serial'", { on: true }],
    ["the option, 'parallel'", { on: true, clash: 'parallel' }],
    ['the option, startAtRest off', { on: true, startAtRest: false }],
    ['the option, 10 iterations', { on: true, iterations: 10 }],
    ['the default, 10 iterations', { on: false, iterations: 10 }],
    ...(args.filter((a) => a.startsWith('variant=')).map((a) => [`variant ${a.slice(8)}`, { on: true, variant: a.slice(8) }] as [string, Arm])),
  ];
  for (const [name, arm] of arms) {
    const rs = [];
    for (let k = 0; k < RUNS; k++) rs.push(await run(c, arm, k));
    console.log(`arms, ${c.name}, ${name}: ${summary(rs)}`);
  }
}

if (part === 'screen') {
  const names = args.filter((a) => a.startsWith('variant=')).map((a) => a.slice(8));
  const arms: [string, Arm][] = [['default', { on: false }], ['frictionPenaltyReset', { on: true }], ...(names.length ? names : Object.keys(VARIANTS)).map((v) => [v, { on: true, variant: v }] as [string, Arm])];
  for (const [name, arm] of arms) {
    for (const [cname, n] of [['Brick Walls 27k', 3], ['one wall', 5], ['Wall Smash 2k', 5]] as [string, number][]) {
      const c = CASES.find((x) => x.name === cname)!;
      const rs = [];
      for (let k = 0; k < n; k++) rs.push(await run(c, arm, k));
      console.log(`screen, ${name}, ${cname}: ${summary(rs)}`);
    }
  }
}

if (part === 'confirm') {
  const vs = args.filter((a) => a.startsWith('variant=')).map((a) => a.slice(8));
  const arms: [string, Arm][] = [['default', { on: false, clash: 'parallel' }], ['frictionPenaltyReset', { on: true, clash: 'parallel' }], ...vs.map((v) => [v, { on: true, clash: 'parallel', variant: v }] as [string, Arm])];
  for (const c of [CASES.find((x) => x.name === 'Brick Walls 27k')!, RING]) {
    if (!picked(c.name)) continue;
    for (const [name, arm] of arms) {
      const rs = [];
      for (let k = 0; k < RUNS; k++) rs.push(await run(c, arm, k));
      console.log(`confirm, ${c.name} ('parallel'), ${name}: ${summary(rs)}`);
    }
  }
}

if (part === 'gains') {
  variant = arg('variant') ?? '';
  console.log(`gains: scripts/friction-reset-default.ts friction riders, with ${variant || 'the option itself'} in the option's place`);
  process.argv = [process.argv[0], process.argv[1], 'friction', 'riders'];
  await import('./friction-reset-default.ts');
}

if (part === 'piles') {
  variant = arg('variant') ?? '';
  console.log(`piles: scripts/friction-reset-default.ts ensemble, with ${variant || 'the option itself'} in the option's place`);
  process.argv = [process.argv[0], process.argv[1], 'ensemble', 'only=Box Pile (4k),compounds as shipped,ragdoll-pile,showcase-scale'];
  await import('./friction-reset-default.ts');
}

if (part === 'trace') {
  const c = CASES.find((x) => picked(x.name))!;
  const k = Number(arg('k') ?? 0);
  const fmt = (x: number) => (Math.abs(x) >= 1e4 || (x !== 0 && Math.abs(x) < 1e-2) ? x.toExponential(2) : x.toFixed(2));
  const row = (k: GpuContact, me: number) => `      with ${k.a === me ? k.b : k.a}: normal ${k.normal.map((x) => x.toFixed(2)).join(' ')}; pen ${k.pen.map(fmt).join(' ')}; force ${k.lam.map(fmt).join(' ')}; ${k.stick ? 'stick' : 'slide'}`;
  const stats = (list: GpuContact[]) => {
    const floor = list.filter((x) => x.pen[1] === 1 && x.pen[2] === 1).length, stick = list.filter((x) => x.stick).length;
    return `contacts ${list.length}, tangential at the floor ${floor} (${(100 * floor / Math.max(1, list.length)).toFixed(1)}%), sticking ${stick}, largest normal pen ${fmt(Math.max(0, ...list.map((x) => x.pen[0])))}, largest tangential ${fmt(Math.max(0, ...list.map((x) => Math.max(x.pen[1], x.pen[2]))))}`;
  };
  // Pass 1: the option, every step, to the first jump of over 20 m/s in one step
  let jump = -1, who = -1, before = 0, after = 0;
  {
    const { solver, step } = make(c, { on: true }, k);
    let prev = await solver.readBodies();
    for (let s = 1; s <= 900 && jump < 0; s++) {
      step();
      if (s % 10 === 0) solver.adapt(await solver.readCounters());
      const b = await solver.readBodies();
      for (let i = 0; i < Math.floor(b.length / BODY_FLOATS); i++) {
        if (!dynamic(b, i)) continue;
        const gain = speedOf(b, i) - speedOf(prev, i);
        if (!(gain <= 15) && !(speedOf(b, i) <= 45) && (jump < 0 || gain > after - before)) { jump = s; who = i; before = speedOf(prev, i); after = speedOf(b, i); }
      }
      prev = b;
    }
    solver.destroy();
  }
  if (jump < 0) { console.log(`trace, ${c.name}, run ${k}: no body ends a step over 45 m/s having gained 15 in it, in 900 steps`); process.exit(0); }
  console.log(`trace, ${c.name}, run ${k}: body ${who} goes from ${before.toFixed(2)} to ${after.toFixed(2)} m/s at step ${jump}`);
  // Pass 2: both rules to that step, with contacts
  for (const on of [true, false]) {
    const { solver, step, weight } = make(c, { on }, k);
    console.log(`  ${on ? 'frictionPenaltyReset' : 'default'} (body ${who} weighs ${weight(who).toFixed(2)} N):`);
    for (let s = 1; s <= jump; s++) {
      step();
      if (s % 10 === 0) solver.adapt(await solver.readCounters());
      if (s < jump - 20) continue;
      const list = await solver.readContactList();
      const b = await solver.readBodies();
      console.log(`    step ${s}: ${stats(list)}; body ${who} at ${speedOf(b, who).toFixed(2)} m/s, fastest ${Math.max(...Array.from({ length: Math.floor(b.length / BODY_FLOATS) }, (_, i) => (dynamic(b, i) ? speedOf(b, i) : 0))).toFixed(2)}`);
      if (s >= jump - 1) for (const x of list) if (x.a === who || x.b === who) console.log(row(x, who));
    }
    solver.destroy();
  }
}

if (Object.keys(applied).length) console.log(`modules rewritten: ${Object.entries(applied).map(([k, n]) => `${k} × ${n}`).join('; ')}`);
process.exit(0);
