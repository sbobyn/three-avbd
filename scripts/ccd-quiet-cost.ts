// Where `ccd` costs when nothing is moving fast, and what removes it (STE-3760). Headless Dawn on the M4 Max only:
// no M1 or GTX 1080 figures. Take the workers' GPU lock around every run (docs/FINDINGS.md 2026-12-11).
//
//   node --experimental-transform-types --no-warnings scripts/ccd-quiet-cost.ts <part> [scenes=a,b] [runs=N] [arms=a,b] [windows=active:30,settled:900] [steps=60]
//
// phases: per scene four Worlds built alike: A `ccd: null`; B `ccd: true`; A0 `ccd: null` whose CCD variants were
//   compiled by one step with `ccd: true` at step 1 (then off: the variants with the threshold 0, so every pad is 0);
//   B0 `ccd: true` set to null at the window's start (the variants compiled, the threshold 0, at B's state). Lockstep to
//   the window's start, then every step of the window profiled on the GPU (profileNextStep: collision, adjacency,
//   colouring, solve), one World at a time in rounds of 10 steps. Medians per phase over the window.
//   A0/A is the variants' cost at no pad (code and reads), B/B0 what the threshold adds at B's state (the turn check
//   and every pad that is not 0), B/A the setting's cost (different trajectories).
// fast: per scene one World with `ccd` and `ccdSkipQuiet`, `steps` steps a window, counters and bodies read after each:
//   how many steps ran CCD's kernels and, on the first, the body that marked it (the gate's own test).

import os from 'node:os';
import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUNDS, groundHeights, pileLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildPans, COUNTS as PANS, panLayout, worldOptions as panOptions } from '../examples/kinematic-meshes-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLLS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildMassRatio, worldOptions as massOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, COUNTS as SCALE, scaleLayout, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { buildTerrain, COUNTS as TERRAIN, terrainHeights, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import type { StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { B_ANGVEL, B_MOMENT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const args = process.argv.slice(2);
const opt = (k: string) => args.find((a) => a.startsWith(`${k}=`))?.slice(k.length + 1);
const only = opt('scenes')?.split(',');
const RUNS = Number(opt('runs') ?? 1);
const parts = args.filter((a) => !a.includes('='));
const want = (p: string) => parts.includes(p);
const load = () => os.loadavg().map((v) => v.toFixed(1)).join(' ');

type Extra = Partial<WorldOptions>;
interface Scene { world: World; before?: (step: number) => void }
const compoundHeights = groundHeights();
const terrainGrid = terrainHeights();

const SCENES: Record<string, (o: Extra) => Promise<Scene>> = {
  'box pile 10,000': async (o) => {
    const [n, layers] = [25, 16];
    const world = await World.create({ device: gpu, maxBodies: n * n * layers + 1, ...o });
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
    return { world };
  },
  'terrain 4,000': async (o) => {
    const world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(TERRAIN.start)), ...o });
    buildTerrain(world, TERRAIN.start, terrainGrid).fill();
    return { world };
  },
  'ragdoll pile 200': async (o) => {
    const world = await World.create({ device: gpu, ...(ragdollOptions(ragdollLayout(RAGDOLLS.start)) as WorldOptions), ...o });
    buildRagdollPile(world, RAGDOLLS.start);
    return { world };
  },
  'compounds 2,000': async (o) => {
    const world = await World.create({ device: gpu, ...compoundOptions(pileLayout(COMPOUNDS.start)), ...o });
    buildCompounds(world, COMPOUNDS.start, compoundHeights).fill();
    return { world };
  },
  'showcase-scale 20,000': async (o) => {
    const world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(SCALE.start)), ...o });
    buildScale(world, SCALE.start).fill();
    return { world };
  },
  'kinematic meshes 2,000': async (o) => {
    const world = await World.create({ device: gpu, ...panOptions(panLayout(PANS.start)), ...o });
    const scene = buildPans(world, PANS.start);
    scene.fill();
    return { world, before: (step) => scene.drive(step) };
  },
  'mass ratio 1,000:1': async (o) => {
    const world = await World.create({ device: gpu, ...massOptions(), ...o });
    buildMassRatio(world, 1000);
    return { world };
  },
  'cloth pile 8 sheets': async (o) => {
    const world = await World.create({ device: gpu, ...(clothOptions(CLOTH_START) as WorldOptions), ...o });
    buildClothPile(world, CLOTH_START);
    return { world };
  },
};
const scenes = () => Object.entries(SCENES).filter(([name]) => !only || only.some((o) => name.startsWith(o)));

const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
const stepOne = (s: Scene) => {
  s.before?.(s.world.stepCount + 1);
  s.world.step();
};
async function lockstep(list: Scene[], to: number) {
  while (list[0].world.stepCount < to) {
    for (const s of list) stepOne(s);
    if (list[0].world.stepCount % 10 === 0) await gpu.queue.onSubmittedWorkDone();
  }
  await gpu.queue.onSubmittedWorkDone();
}
/** One profiled step: the GPU's phase times. */
async function profiled(s: Scene): Promise<StepProfile> {
  let got: StepProfile | null = null;
  s.world.solver.profileNextStep((p) => (got = p));
  stepOne(s);
  await gpu.queue.onSubmittedWorkDone();
  for (let k = 0; k < 100 && !got; k++) await new Promise((r) => setTimeout(r, 1));
  if (!got) throw new Error('no profile');
  return got;
}
const KEYS = ['collision', 'adjacency', 'coloring', 'solve', 'total'] as const;

/** The arms by name: World options, and A0's compile-then-off. */
const ARMS: Record<string, { options: Extra; zero?: 'compile' | 'window' }> = {
  A: { options: { ccd: null } },
  'A\'': { options: { ccd: null } },
  A0: { options: { ccd: null }, zero: 'compile' },
  B: { options: { ccd: true } },
  B0: { options: { ccd: true }, zero: 'window' },
  G: { options: { ccd: true, ccdSkipQuiet: true } },
  GI: { options: { ccd: true, ccdSkipQuiet: true, ccdInertOpenRows: true } },
  GIC: { options: { ccd: true, ccdSkipQuiet: true, ccdInertOpenRows: true, ccdCapsuleTouchingFirst: true } },
  BI: { options: { ccd: true, ccdInertOpenRows: true } },
  BC: { options: { ccd: true, ccdCapsuleTouchingFirst: true } },
  D: { options: { ccd: true, ccdDynamic: true } },
  GD: { options: { ccd: true, ccdSkipQuiet: true, ccdDynamic: true } },
};

async function phases() {
  const arms = (opt('arms') ?? 'A,A0,B,B0,G,A\'').split(',');
  const WINDOWS = (opt('windows') ?? 'active:30,settled:900').split(',').map((w) => w.split(':')).map(([n, v]) => [n, Number(v)] as const);
  const STEPS = Number(opt('steps') ?? 60);
  console.log(`\n== phases: arms ${arms.join(', ')}; GPU ms a step over ${STEPS} profiled steps a window, in rounds of 10 steps an arm; ${RUNS} run(s)`);
  console.log('| scene | run | window | arm | collision | adjacency | colouring | solve | total (median) | total (worst) | median / A | worst / A | load |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const [name, make] of scenes()) {
    for (let run = 1; run <= RUNS; run++) {
      const list: Scene[] = [];
      try {
        for (const arm of arms) list.push(await make(ARMS[arm].options));
        for (const [k, arm] of arms.entries()) if (ARMS[arm].zero === 'compile') {
          // One step with ccd on compiles the variants; then off
          list[k].world.ccd = true;
          stepOne(list[k]);
          list[k].world.ccd = null;
        } else stepOne(list[k]);
        for (const [window, start] of WINDOWS) {
          await lockstep(list, start);
          for (const [k, arm] of arms.entries()) if (ARMS[arm].zero === 'window') list[k].world.ccd = null;
          const got: StepProfile[][] = list.map(() => []);
          for (let r = 0; r < STEPS / 10; r++) for (const [k, s] of list.entries()) for (let i = 0; i < 10; i++) got[k].push(await profiled(s));
          for (const [k, arm] of arms.entries()) if (ARMS[arm].zero === 'window') list[k].world.ccd = true;
          for (const s of list) if (s.world.error) throw s.world.error;
          const med = got.map((g) => median(g.map((p) => p.total)));
          const worst = got.map((g) => Math.max(...g.map((p) => p.total)));
          for (const [k, arm] of arms.entries()) {
            console.log(`| ${name} | ${run} | ${window} | ${arm} | ${KEYS.slice(0, 4).map((key) => median(got[k].map((p) => p[key])).toFixed(3)).join(' | ')} | ${med[k].toFixed(3)} | ${worst[k].toFixed(3)} | ${(med[k] / med[0]).toFixed(3)} | ${(worst[k] / worst[0]).toFixed(3)} | ${load()} |`);
          }
        }
      } finally {
        for (const s of list) s.world.destroy();
      }
    }
  }
}

/** Per window, with `ccd` and `ccdSkipQuiet`: the steps whose collision ran CCD's kernels and, the first time, the body
 * that marked it (the fastest by the gate's own test: speed plus turn times reach; any motion of a fixed body). */
async function fast() {
  const WINDOWS = (opt('windows') ?? 'active:30,settled:900').split(',').map((w) => w.split(':')).map(([n, v]) => [n, Number(v)] as const);
  const STEPS = Number(opt('steps') ?? 60);
  console.log(`\n== fast: ccd + ccdSkipQuiet, ${STEPS} steps a window, counters and bodies read after each`);
  console.log('| scene | window | CCD steps | marked by (first) | load |');
  console.log('|---|---|---|---|---|');
  for (const [name, make] of scenes()) {
    const s = await make(ARMS.G.options);
    try {
      for (const [window, start] of WINDOWS) {
        while (s.world.stepCount < start) { stepOne(s); if (s.world.stepCount % 10 === 0) await gpu.queue.onSubmittedWorkDone(); }
        let on = 0;
        let first = '-';
        for (let k = 0; k < STEPS; k++) {
          // What the gate saw: the bodies as this step begins
          const b = await s.world.solver.readBodies();
          stepOne(s);
          await gpu.queue.onSubmittedWorkDone();
          const c = await s.world.solver.readCounters();
          if ((c.ccdGate ?? 0) === 0) continue;
          on++;
          if (first !== '-') continue;
          const t = 0.08;
          const dt = s.world.solver.params.dt;
          let best = -1;
          let what = '';
          for (let i = 0; i < b.length / BODY_FLOATS; i++) {
            const o = i * BODY_FLOATS;
            const v = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]);
            const w = Math.hypot(b[o + B_ANGVEL], b[o + B_ANGVEL + 1], b[o + B_ANGVEL + 2]);
            const dynamic = b[o + B_SIZE + 3] > 0;
            const score = dynamic ? (v + w * b[o + B_MOMENT + 3]) * dt / t : v + w > 0 ? 1e9 : 0;
            if (score > best) { best = score; what = `body ${i} ${dynamic ? 'dynamic' : 'FIXED'} shape ${b[o + B_ANGVEL + 3]} v ${v.toFixed(2)} w ${w.toFixed(2)} r ${b[o + B_MOMENT + 3].toFixed(2)} y ${b[o + 1].toFixed(1)} (x threshold ${dynamic ? best.toFixed(2) : 'any'})`; }
          }
          first = `step ${s.world.stepCount}: ${what}`;
        }
        console.log(`| ${name} | ${window} | ${on} of ${STEPS} | ${first} | ${load()} |`);
      }
    } finally {
      s.world.destroy();
    }
  }
}

console.log(`M4 Max, headless Dawn; load average at start ${load()}`);
if (want('phases')) await phases();
if (want('fast')) await fast();
console.log(`load average at end ${load()}`);
process.exit(0);
