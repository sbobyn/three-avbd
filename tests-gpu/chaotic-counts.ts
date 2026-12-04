// Two chaotic scenes measured as counts over perturbed runs (STE-3702; docs/FINDINGS.md 2026-12-04 "Friction under
// massPenalty" and "A ball through a mesh wall ...; count-based chaotic bounds"). A single trajectory of either scene is re-rolled by any change to the
// solve or contact arithmetic, so its single-run bounds (tests-gpu/showcase-scale.gpu.test.ts,
// tests-gpu/hinges-scene.gpu.test.ts) pass or fail by chance; counts over runs k = 1, 2, ... with gravity scaled by
// 1 + (-1)^k k·1e-6 move only when the behaviour does. Used by tests-gpu/chaotic-counts.gpu.test.ts (the
// showcase) and scripts/chaotic-bounds.ts (both).

import { buildScale, scaleLayout, worldOptions } from '../examples/showcase-scale-scene.ts';
import { buildRagdollStairs, WORLD } from '../examples/hinges-scene.ts';
import { type Body, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';

/** Run k's gravity (run 0: unperturbed). */
export const perturbedGravity = (k: number): Vec3 => [0, -9.81 * (1 + (-1) ** k * k * 1e-6), 0];

/** Run k's World options: gravity perturbed, unless `jitter` (then bodies are moved instead; see perturb). */
const options = (k: number, jitter: number, extra: Partial<WorldOptions>): Partial<WorldOptions> => (jitter || k === 0 ? extra : { gravity: perturbedGravity(k), ...extra });

/** With `jitter` > 0, moves each group of bodies by one offset of up to `jitter` an axis, seeded by k (run 0: none). */
function perturb(groups: Body[][], k: number, jitter: number): void {
  if (k === 0 || !jitter) return;
  const rand = random(k);
  for (const g of groups) {
    const d = [0, 1, 2].map(() => (2 * rand() - 1) * jitter);
    for (const b of g) b.set({ position: b.position.map((x, i) => x + d[i]) as Vec3 });
  }
}

export interface ShowcaseRun {
  /** The farthest pile body from the middle in x or z after 300 steps (m). */
  farthest: number;
  /** Pile bodies past the arena's half width then. */
  out: number;
  /** Bodies the ball stirred (within 6 m of its aim, faster than 1 m/s, at step 255). */
  stirred: number;
  /** The arena's half width (m). */
  half: number;
  finite: boolean;
}

/** The 1,000-body scale showcase with the ball (tests-gpu/showcase-scale.gpu.test.ts), run k. */
export async function showcaseRun(device: GPUDevice, k: number, extra: Partial<WorldOptions> = {}, jitter = 0): Promise<ShowcaseRun> {
  const layout = scaleLayout(1_000);
  const world = await World.create({ device, ...worldOptions(layout), ...options(k, jitter, extra) });
  try {
    const scene = buildScale(world, 1_000);
    scene.fill();
    perturb(scene.pile.map((b) => [b]), k, jitter);
    const aim: Vec3 = [0, layout.latticeHeight * 0.25, 0];
    let stirred = 0;
    for (let step = 1; step <= 300; step++) {
      if (step === 181) scene.fire([0, layout.wallHeight + 6, layout.half * 0.7], aim);
      world.step();
      if (step % 10 === 0) await device.queue.onSubmittedWorkDone();
      if (step === 255) {
        await world.read();
        for (const b of scene.pile) if (Math.hypot(...b.position.map((x, i) => x - aim[i])) < 6 && Math.hypot(...b.velocity) > 1) stirred++;
      }
    }
    await world.read();
    let farthest = 0, out = 0, finite = true;
    for (const b of scene.pile) {
      const r = Math.max(Math.abs(b.position[0]), Math.abs(b.position[2]));
      finite &&= [...b.position, ...b.rotation].every(Number.isFinite);
      farthest = Math.max(farthest, r);
      if (!(r < layout.half)) out++;
    }
    return { farthest, out, stirred, half: layout.half, finite };
  } finally {
    world.destroy();
  }
}

export interface StairsRun {
  /** The largest share of bodies faster than 0.1 (m/s or rad/s) over the last second. */
  moving: number;
  /** The fastest body over the last second (m/s or rad/s). */
  fastest: number;
  /** The worst angle past a hinge limit (rad) and anchor separation (m) at any read. */
  pastLimit: number;
  separation: number;
  /** Hinges ever 30° or more past a limit, and joints ever 0.1 m or more apart. */
  overrun: number;
  apart: number;
  /** Every joint holding and every body finite at the end. */
  holding: boolean;
  finite: boolean;
}

/** 200 hinge ragdolls on stairs for 30 s (tests-gpu/hinges-scene.gpu.test.ts), run k, read every 10 steps. */
export async function stairsRun(device: GPUDevice, k: number, extra: Partial<WorldOptions> = {}, jitter = 0): Promise<StairsRun> {
  const world = await World.create({ device, maxBodies: WORLD.maxBodies, ...options(k, jitter, extra) });
  try {
    const scene = buildRagdollStairs(world);
    perturb(scene.ragdolls.map((d) => d.bodies), k, jitter);
    const bodies = scene.ragdolls.flatMap((d) => d.bodies);
    const joints = scene.ragdolls.flatMap((d) => d.joints);
    const steps = 30 * 60;
    let moving = 0, fastest = 0, pastLimit = 0, separation = 0;
    const overrun = new Set<number>(), apart = new Set<number>();
    const at = (b: Body, p: Vec3): Vec3 => {
      const [x, y, z, w] = b.rotation;
      const t = [2 * (y * p[2] - z * p[1]), 2 * (z * p[0] - x * p[2]), 2 * (x * p[1] - y * p[0])];
      return [p[0] + w * t[0] + (y * t[2] - z * t[1]) + b.position[0], p[1] + w * t[1] + (z * t[0] - x * t[2]) + b.position[1], p[2] + w * t[2] + (x * t[1] - y * t[0]) + b.position[2]];
    };
    for (let s = 1; s <= steps; s++) {
      world.step();
      if (s % 10 === 0 || (s > steps - 60 && s % 6 === 0)) {
        await world.read();
        joints.forEach((j, i) => {
          const gap = Math.hypot(...at(j.a, j.anchorA).map((x, n) => x - at(j.b, j.anchorB)[n]));
          separation = Math.max(separation, gap);
          if (gap >= 0.1) apart.add(i);
          if (j.type === 'hinge' && j.limits) {
            const past = Math.max(j.limits[0] - j.angle, j.angle - j.limits[1]);
            pastLimit = Math.max(pastLimit, past);
            if (past >= Math.PI / 6) overrun.add(i);
          }
        });
        if (s > steps - 60) {
          const v = bodies.map((b) => Math.max(Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity)));
          fastest = Math.max(fastest, ...v);
          moving = Math.max(moving, v.filter((x) => x > 0.1).length / bodies.length);
        }
      }
    }
    const finite = bodies.every((b) => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite));
    return { moving, fastest, pastLimit, separation, overrun: overrun.size, apart: apart.size, holding: joints.every((j) => j.holding), finite };
  } finally {
    world.destroy();
  }
}

/** The median of xs (the mean of the middle two for an even count). */
export const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
