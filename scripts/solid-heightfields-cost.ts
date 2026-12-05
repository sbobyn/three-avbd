// Solid heightfields (STE-3730, 2026-12-04): the step time of heightfield pours with the default (solid heightfields)
// and with `solidHeightfields: false` (the modules of before, byte for byte), taken in turns, headless on Dawn.
//
//   compounds  the compounds page's pour (examples/compounds-scene.ts) of `count` compounds on its 257² terrain
//   bodies     4,096 boxes and hulls (hexagonal prisms) dropped 1-2 m onto a 513² heightfield over 256 m (the shape of
//              tests-gpu/heightfield-box-hull.gpu.test.ts's scale case)
//   capsules   4,096 capsules dropped the same way (a World refuses hulls beside capsules)
//
// Each run: 60 steps untimed, then `steps` timed, waiting for the GPU every 10 steps (as the page test), ms a step; and
// at the end the bodies whose centre is under the ground. Rounds alternate which rule goes first. Wall time on a
// shared GPU: each run waits until no other GPU job (another node process running a GPU test, bench or script) is
// running, and is taken again if one started during it. M4 Max numbers only.
//
// `--columns` (STE-3747, 2026-12-04): `solidHeightfields: 'columns'` against the default (true) instead. `--pairs`
// (STE-3747 PR 2): no timing; one run of each scene with 'columns', the poses read every step, counting the pairs its
// deeper heightfield box adds and how many of them found a contact (./heightfield-pairs.ts).
//
//   node --experimental-transform-types --no-warnings scripts/solid-heightfields-cost.ts [scenes] [rounds] [steps] [count] [--columns | --pairs]
//   default: compounds,bodies,capsules 3 300 2000

import { execSync } from 'node:child_process';
import { buildCompounds, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { type AddedPairs, addedPairs, countAddedPairs, poses, showAddedPairs } from './heightfield-pairs.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const pairsOnly = process.argv.includes('--pairs');
const columns = pairsOnly || process.argv.includes('--columns');
const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const scenes = (args[0] ?? 'compounds,bodies,capsules').split(',');
const rounds = Number(args[1] ?? 3);
const timed = Number(args[2] ?? 300);
const count = Number(args[3] ?? 2000);
/** The two rules timed: 'solid' and 'before' (with --columns: 'columns' and the default). */
const RULES = columns ? { solid: { solidHeightfields: 'columns' as const }, before: {} } : { solid: {}, before: { solidHeightfields: false } };

function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Other node processes running GPU tests, benches or scripts. */
function otherGpuJobs(): number {
  const lines = execSync('ps -axo pid=,comm=,args=', { encoding: 'utf8' }).split('\n');
  return lines.filter((l) => {
    const [pid, comm] = l.trim().split(/\s+/);
    return Number(pid) !== process.pid && /(^|\/)node$/.test(comm ?? '') && /tests-gpu\/|bench3d|bench2d|_bench\.ts|scripts\/[a-z0-9_-]+\.ts/.test(l);
  }).length;
}
const quiet = async () => {
  while (otherGpuJobs() > 0) await new Promise((r) => setTimeout(r, 15000));
};

const ROWS = 513, SIZE = 256;
const height = (x: number, z: number) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3);
const terrain = Array.from({ length: ROWS * ROWS }, (_, s) => height(((s % ROWS) / (ROWS - 1) - 0.5) * SIZE, (Math.floor(s / ROWS) / (ROWS - 1) - 0.5) * SIZE));
const prism = (r: number, h: number) => Array.from({ length: 12 }, (_, k) => [r * Math.cos((Math.floor(k / 2) * Math.PI) / 3), k % 2 ? h : -h, r * Math.sin((Math.floor(k / 2) * Math.PI) / 3)]).flat();

/** One run: the scene under one rule, its ms a step over `timed` steps after 60, and the bodies under the ground. */
async function run(scene: string, solid: boolean, pairs?: AddedPairs): Promise<{ ms: number; under: number }> {
  const opt = solid ? RULES.solid : RULES.before;
  const world = scene === 'compounds' ? await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...opt }) : await World.create({ device: gpu, maxBodies: 4100, ...opt });
  try {
    let ground: (x: number, z: number) => number;
    let field: Body;
    if (scene === 'compounds') {
      const s = buildCompounds(world, count, groundHeights());
      s.fill();
      field = s.terrain;
      const hf = s.terrain.heightfield!.heightfield;
      ground = (x, z) => {
        const j = Math.round((x - hf.xs[0]) / hf.cell[0]), i = Math.round((z - hf.zs[0]) / hf.cell[1]);
        return hf.local[Math.min(Math.max(i, 0), hf.rows - 1) * hf.columns + Math.min(Math.max(j, 0), hf.columns - 1)] + hf.center[1];
      };
    } else {
      field = world.addHeightfield({ heights: terrain, rows: ROWS, columns: ROWS, size: [SIZE, SIZE], friction: 0.5 })!;
      ground = height;
      const rand = random(37);
      for (let k = 0; k < 4096; k++) {
        const x = -120 + (240 * ((k % 64) + 0.5 * rand())) / 64, z = -120 + (240 * (Math.floor(k / 64) + 0.5 * rand())) / 64;
        const axis: Vec3 = [rand() - 0.5, rand() - 0.5, rand() - 0.5];
        const l = Math.hypot(...axis), a = Math.PI * rand();
        const rotation: Quat = [(axis[0] / l) * Math.sin(a / 2), (axis[1] / l) * Math.sin(a / 2), (axis[2] / l) * Math.sin(a / 2), Math.cos(a / 2)];
        const o = { position: [x, height(x, z) + 1 + rand(), z] as Vec3, rotation, velocity: [rand() - 0.5, 0, rand() - 0.5] as Vec3, friction: 0.5 };
        if (scene === 'capsules') world.addCapsule({ radius: 0.05 + 0.1 * rand(), halfLength: 0.1 + 0.2 * rand(), ...o });
        else if (k % 2 === 0) world.addBox({ size: [0.2 + 0.3 * rand(), 0.2 + 0.3 * rand(), 0.2 + 0.3 * rand()], ...o });
        else world.addHull({ points: prism(0.1 + 0.1 * rand(), 0.05 + 0.1 * rand()), ...o });
      }
    }
    // --pairs: every step's poses and manifolds read (no timing)
    const step = async () => {
      const before = poses(world);
      world.step();
      await world.read();
      await countAddedPairs(world, field, before, pairs!);
    };
    if (pairs) {
      for (let k = 1; k <= 60 + timed; k++) await step();
      return { ms: 0, under: world.bodies.filter((b) => !b.fixed && !(b.position[1] > ground(b.position[0], b.position[2]) - 0.2)).length };
    }
    for (let k = 1; k <= 60; k++) {
      world.step();
      if (k % 10 === 0) await gpu.queue.onSubmittedWorkDone();
    }
    const t0 = performance.now();
    for (let k = 1; k <= timed; k++) {
      world.step();
      if (k % 10 === 0) await gpu.queue.onSubmittedWorkDone();
    }
    await gpu.queue.onSubmittedWorkDone();
    const ms = (performance.now() - t0) / timed;
    await world.read();
    const under = world.bodies.filter((b) => !b.fixed && !(b.position[1] > ground(b.position[0], b.position[2]) - 0.2)).length;
    return { ms, under };
  } finally {
    world.destroy();
  }
}

if (pairsOnly) {
  for (const scene of scenes) {
    const t = addedPairs();
    await quiet();
    const { under } = await run(scene, true, t);
    console.log(`${scene}: pairs the deeper heightfield box adds with 'columns' (CPU estimate), 60 + ${timed} steps: ${showAddedPairs(t)}; ${under} centres 0.2 m under at the end`);
  }
  process.exit(0);
}
console.log(`${columns ? "solidHeightfields 'columns' (solid) against the default (before)" : 'solid heightfields against solidHeightfields false'}: ${scenes.join(', ')}; ${rounds} rounds, 60 + ${timed} steps (compounds: ${count}), M4 Max`);
const ms: Record<string, Record<'solid' | 'before', number[]>> = {};
for (const scene of scenes) {
  ms[scene] = { solid: [], before: [] };
  for (let r = 0; r < rounds; r++) {
    for (const solid of r % 2 === 0 ? [true, false] : [false, true]) {
      let x: { ms: number; under: number };
      for (;;) {
        await quiet();
        x = await run(scene, solid);
        if (otherGpuJobs() === 0) break;
        console.log(`${scene} round ${r + 1} ${solid ? 'solid ' : 'before'} taken again: another GPU job started during it`);
      }
      ms[scene][solid ? 'solid' : 'before'].push(x.ms);
      console.log(`${scene} round ${r + 1} ${solid ? 'solid ' : 'before'} ${x.ms.toFixed(3)} ms/step, ${x.under} centres 0.2 m under the ground`);
    }
  }
  const median = (a: number[]) => [...a].sort((p, q) => p - q)[Math.floor(a.length / 2)];
  const s = median(ms[scene].solid), b = median(ms[scene].before);
  console.log(`${scene}: median ${s.toFixed(3)} against ${b.toFixed(3)} ms/step (${(100 * (s / b - 1)).toFixed(1)}%)`);
}
process.exit(0);
