// Direct dispatch for Worlds without sleep (STE-3690, after STE-3332's direct encodings): the plain World
// (no sleep) encoded four ways (three until 2026-12-11), on the example scenes the pages build:
//
//   indirect      dispatch: { directPrimal: false, directDual: false, skipRigidPrimal: false } (the default before 2026-12-11)
//   direct        dispatch: { directPrimal: true, directDual: false, skipRigidPrimal: false } (the per-colour primal direct, the dual indirect)
//   direct+dual   dispatch: { directPrimal: true, directDual: true, skipRigidPrimal: false } (the dual direct too)
//   default       no dispatch options: whatever the World now defaults to (2026-12-11, STE-3690 default flips)
//
// Per scene, one World per variant is built from the same scene and stepped with the same calls
// (crowds: their skeletons posed every frame and World.update at 1/60, two steps at their 1/120;
// piles and ragdolls: World.step). Two phases:
//   drop     from the build, every frame timed to the queue's completion (frame, then onSubmittedWorkDone),
//            interleaved frame by frame across the variants, the World's own counters readback every 10
//            steps: the worst step after step 10 (the first steps build pipelines, and every variant
//            encodes indirectly until the first readback), where, and the means over steps 11-120 and
//            11-300 (the steps where contacts grow between readbacks, so a direct count from the last
//            readback can be short)
//   held     then blocks of 10 steps encoded without waiting (the loop holds; the World's readback is
//            issued at the block's last step and lands at the wait that ends it), interleaved across
//            the variants for `rounds` rounds: median ms per step of the blocks and their spread.
//            host: the time the frame calls themselves take (encode and submit, not waiting on the GPU), per step.
// Then one step of each is counted (src/avbd3d/dispatch-count.ts), and body, joint and particle
// records are compared word for word with the indirect World's: all have taken the same steps.
// --serial makes every World with clashFallback 'serial' (a clashing colour solved in one workgroup), so two Worlds
// given the same calls repeat to the bit and differing words mean the encodings differ (2026-12-11).
// Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first); other GPU
// processes seen before or after a scene are reported with it. M4 Max numbers only.
//
//   node --experimental-transform-types --no-warnings scripts/world-dispatch-bench.ts [scene,...] [rounds] [--serial]
//   scenes: pile1k pile10k pile100k ragdolls cape garment clothpile ragdollcloth (default: all)

import { execSync } from 'node:child_process';
import { buildCrowd, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildClothPile, worldOptions as clothPileOptions } from '../examples/cloth-pile-scene.ts';
import { buildRagdollCloth, worldOptions as ragdollClothOptions } from '../examples/ragdoll-cloth-scene.ts';
import { buildGarmentCrowd, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { buildRagdollPile, pileLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildScale, scaleLayout, STORAGE, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const serial = process.argv.includes('--serial');
const only = (positional[0] ?? 'pile1k,pile10k,pile100k,ragdolls,cape,garment,clothpile,ragdollcloth').split(',');
const rounds = Number(positional[1] ?? 5);
const DROP = 300;
const BLOCK = 10;

const VARIANTS = [
  { name: 'indirect', dispatch: { directPrimal: false, directDual: false, skipRigidPrimal: false } },
  { name: 'direct', dispatch: { directPrimal: true, directDual: false, skipRigidPrimal: false } },
  { name: 'direct+dual', dispatch: { directPrimal: true, directDual: true, skipRigidPrimal: false } },
  { name: 'default', dispatch: undefined },
] as const;
const fallback = serial ? { clashFallback: 'serial' as const } : {};

interface Scene {
  name: string;
  /** Make the World and its scene; `frame` runs one frame of it (one or more steps). */
  make(dispatch: WorldOptions['dispatch']): Promise<{ world: World; frame(i: number): void }>;
}

const pile = (count: number): Scene => ({
  name: `Showcase pile ${count / 1000}k`,
  async make(dispatch) {
    const world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(count)), storage: STORAGE, ...fallback, ...(dispatch ? { dispatch } : {}) });
    buildScale(world, count).fill();
    return { world, frame: () => world.step() };
  },
});
const SCENES: Record<string, Scene> = {
  pile1k: pile(1_000),
  pile10k: pile(10_000),
  pile100k: pile(100_000),
  ragdolls: {
    name: 'Ragdoll pile 1,000',
    async make(dispatch) {
      const world = await World.create({ device: gpu, ...ragdollOptions(pileLayout(1_000)), ...fallback, ...(dispatch ? { dispatch } : {}) });
      buildRagdollPile(world, 1_000);
      return { world, frame: () => world.step() };
    },
  },
  cape: {
    name: 'Cape crowd 256',
    async make(dispatch) {
      const world = await World.create({ device: gpu, ...capeOptions(256), ...fallback, ...(dispatch ? { dispatch } : {}) });
      const crowd = buildCrowd(world, 256);
      return { world, frame: (i) => (crowd.frame(i / 60), world.update(1 / 60)) };
    },
  },
  garment: {
    name: 'Garment crowd 256',
    async make(dispatch) {
      const world = await World.create({ device: gpu, ...garmentOptions(256), ...fallback, ...(dispatch ? { dispatch } : {}) });
      const crowd = buildGarmentCrowd(world, 256);
      return { world, frame: (i) => (crowd.frame(i / 60), world.update(1 / 60)) };
    },
  },
  // Particles only against fixed bodies (no rigid body has mass: skipRigidPrimal applies), 2026-12-11
  clothpile: {
    name: 'Cloth pile 8 sheets',
    async make(dispatch) {
      const world = await World.create({ device: gpu, ...clothPileOptions(8), ...fallback, ...(dispatch ? { dispatch } : {}) });
      buildClothPile(world, 8);
      return { world, frame: () => world.step() };
    },
  },
  // Rigid bodies with joints falling on a pinned cloth, 2026-12-11
  ragdollcloth: {
    name: 'Ragdolls on cloth 50',
    async make(dispatch) {
      const world = await World.create({ device: gpu, ...ragdollClothOptions(50), ...fallback, ...(dispatch ? { dispatch } : {}) });
      buildRagdollCloth(world, 50);
      return { world, frame: () => world.step() };
    },
  },
};

function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|tests-gpu|crowd|scaling|wake-spike|sleep-profile|direct-primal-bench"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l)).map((l) => l.slice(0, 120));
  } catch {
    return [];
  }
}

const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

console.log(`adapter: ${[gpu.adapterInfo?.vendor, gpu.adapterInfo?.architecture, gpu.adapterInfo?.description].filter(Boolean).join(' · ') || 'unknown'}${serial ? "; clashFallback 'serial'" : ''}`);
console.log('| Scene | variant | drop: worst step ms (at) | drop: mean ms, steps 11-120 | 11-300 | held: ms/step median (spread) | of indirect | held: host ms/step median | dispatches a frame (indirect) | differing words |');
console.log('|---|---|---|---|---|---|---|---|---|---|');
for (const key of only) {
  const scene = SCENES[key];
  if (!scene) throw new Error(`unknown scene ${key}`);
  const before = otherGpuWork();
  const made: { world: World; frame(i: number): void }[] = [];
  for (const v of VARIANTS) made.push(await scene.make(v.dispatch));
  const frames = made.map(() => 0);
  const stepsOf = (k: number) => made[k].world.stepCount;
  // Drop: every frame to completion, interleaved across the Worlds
  const times: { at: number; ms: number }[][] = made.map(() => []);
  while (stepsOf(0) < DROP) {
    for (let k = 0; k < made.length; k++) {
      await gpu.queue.onSubmittedWorkDone();
      const s0 = stepsOf(k);
      const t = performance.now();
      made[k].frame(++frames[k]);
      await gpu.queue.onSubmittedWorkDone();
      times[k].push({ at: stepsOf(k), ms: (performance.now() - t) / Math.max(1, stepsOf(k) - s0) });
    }
  }
  const drop = times.map((v) => {
    const late = v.filter((x) => x.at > 10);
    const worst = late.reduce((a, x) => (x.ms > a.ms ? x : a), { at: 0, ms: 0 });
    return { worst: worst.ms, at: worst.at, early: mean(late.filter((x) => x.at <= 120).map((x) => x.ms)), mean: mean(late.map((x) => x.ms)) };
  });
  // Held: blocks of BLOCK steps, interleaved
  const samples: number[][] = made.map(() => []);
  const host: number[][] = made.map(() => []);
  for (let r = 0; r < rounds; r++) {
    for (let k = 0; k < made.length; k++) {
      for (let b = 0; b < 3; b++) {
        await gpu.queue.onSubmittedWorkDone();
        const s0 = stepsOf(k);
        const t = performance.now();
        let encode = 0;
        while (stepsOf(k) - s0 < BLOCK) {
          const e = performance.now();
          made[k].frame(++frames[k]);
          encode += performance.now() - e;
        }
        await gpu.queue.onSubmittedWorkDone();
        samples[k].push((performance.now() - t) / (stepsOf(k) - s0));
        host[k].push(encode / (stepsOf(k) - s0));
      }
    }
  }
  // One counted step each (a frame: crowds run two)
  const counts: DispatchCount[] = [];
  const counter = dispatchCounter(gpu);
  try {
    for (let k = 0; k < made.length; k++) {
      await gpu.queue.onSubmittedWorkDone();
      counter.arm();
      made[k].frame(++frames[k]);
      counts.push(await counter.collect());
    }
  } finally {
    counter.restore();
  }
  // Same frames, same steps: compare records with the indirect World's
  if (new Set(frames).size !== 1 || new Set(made.map((m) => m.world.stepCount)).size !== 1) throw new Error(`steps differ: ${frames} / ${made.map((m) => m.world.stepCount)}`);
  const words = async (w: World) => {
    const s = w.solver;
    const parts = [new Uint32Array((await s.readBodies()).buffer), new Uint32Array((await s.readJoints()).buffer)];
    if (s.particleCount > 0) parts.push(new Uint32Array((await s.readParticles()).buffer));
    return parts;
  };
  const base = await words(made[0].world);
  const differing: number[] = [];
  for (const m of made) {
    const w = await words(m.world);
    let d = 0;
    w.forEach((a, j) => a.forEach((x, i) => (d += x === base[j][i] ? 0 : 1)));
    differing.push(d);
  }
  const errors = made.map((m) => m.world.error).filter(Boolean);
  const after = otherGpuWork();
  const base0 = median(samples[0]);
  VARIANTS.forEach((v, k) => {
    const s = samples[k];
    const c = counts[k];
    console.log(`| ${scene.name} | ${v.name} | ${drop[k].worst.toFixed(2)} (${drop[k].at}) | ${drop[k].early.toFixed(3)} | ${drop[k].mean.toFixed(3)} | ${median(s).toFixed(3)} (${Math.min(...s).toFixed(3)}-${Math.max(...s).toFixed(3)}) | ${(median(s) / base0).toFixed(3)} | ${median(host[k]).toFixed(3)} | ${c.dispatches} (${c.indirect}) | ${differing[k]} |`);
  });
  if (before.length || after.length || errors.length) console.log(`  [${scene.name}: other GPU work ${before.length} before, ${after.length} after${errors.length ? `; errors ${errors.join('; ')}` : ''}]`);
  for (const m of made) m.world.destroy();
}
process.exit(0);
