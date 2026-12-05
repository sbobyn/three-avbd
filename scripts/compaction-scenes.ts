// The eight colouring scenes of STE-3748 (docs/FINDINGS.md 2026-12-04, "Colour compaction with a re-hashed priority"),
// shared by scripts/recolour-scenes.ts and scripts/compaction-trace.ts. Each scene is made by `make(rotatingCompaction)`
// at its measured size, or by `tiny` at a few hundred bodies (for dry runs of the scripts, not for numbers). The
// reference scenes run GpuSolver3D, adapting every 10 steps after an awaited readback, so they are the same every run;
// the last two run in a World, which adapts on its own readbacks.

import { boxPile, brickRing, jointedDrop, ragdollCloth } from '../src/avbd3d/bench-scenes.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';

const pause = () => new Promise((r) => setTimeout(r, 0));
const axisAngle = (axis: number[], a: number): Quat => {
  const l = Math.hypot(axis[0], axis[1], axis[2]), s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};
// tests/helpers/compounds.ts's L-block and dumbbell
const L_PARTS: CompoundPart[] = [
  { shape: 'box', size: [0.6, 0.2, 0.2], position: [0, 0, 0] },
  { shape: 'box', size: [0.2, 0.2, 0.4], position: [-0.2, 0, 0.3] },
];
const DUMBBELL_PARTS: CompoundPart[] = [
  { shape: 'sphere', radius: 0.15, position: [-0.35, 0, 0] },
  { shape: 'sphere', radius: 0.15, position: [0.35, 0, 0] },
  { shape: 'capsule', radius: 0.05, halfLength: 0.25, rotation: axisAngle([0, 0, 1], Math.PI / 2) },
];

export interface Sim { solver: GpuSolver3D; step(): void; after(i: number): Promise<void>; destroy(): void }
export type Make = (rotatingCompaction: boolean) => Promise<Sim>;

const refSim = (gpu: GPUDevice, build: (s: Solver) => void, params: Record<string, number> = {}, tweak?: (s: Solver) => void): Make => async (rotatingCompaction) => {
  const s = new Solver();
  build(s);
  tweak?.(s);
  const solver = new GpuSolver3D(gpu, s, rotatingCompaction ? { rotatingCompaction } : {});
  Object.assign(solver.params, params);
  return {
    solver,
    step: () => solver.step(),
    after: async (i) => { if (i % 10 === 0) solver.adapt(await solver.readCounters()); },
    destroy: () => solver.destroy(),
  };
};
const worldSim = (gpu: GPUDevice, n: number, fill: (w: World) => void, storage: object): Make => async (rotatingCompaction) => {
  const w = await World.create({ device: gpu, maxBodies: n + 8, storage: { growth: 'adaptive', ...storage }, ...(rotatingCompaction ? { rotatingCompaction } : {}) });
  fill(w);
  return { solver: w.solver, step: () => w.step(), after: async () => { await pause(); }, destroy: () => w.destroy() };
};
const bin = (w: World, half: number) => {
  w.addBox({ size: [2 * half, 1, 2 * half], position: [0, -0.5, 0], fixed: true });
  for (const [x, z, sx, sz] of [[half + 0.5, 0, 1, 2 * half], [-half - 0.5, 0, 1, 2 * half], [0, half + 0.5, 2 * half, 1], [0, -half - 0.5, 2 * half, 1]]) w.addBox({ size: [sx, 30, sz], position: [x, 15, z], fixed: true });
};
const lcg = (seed: number) => () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
const stopBall = (s: Solver) => { const b = s.bodies[s.bodies.length - 1]; b.velocityLin.fill(0); b.velocityAng.fill(0); };

// No capsules: a World does not collide capsules with hulls
const mixed = (n: number) => (w: World) => {
  bin(w, 16);
  const rand = lcg(7);
  const hulls = Array.from({ length: 8 }, () => convexHull(Array.from({ length: 30 }, () => (rand() - 0.5) * 0.7))!);
  for (let i = 0; i < n; i++) {
    const position: Vec3 = [((i % 25) - 12) * 1.2 + (rand() - 0.5) * 0.2, 1 + Math.floor(i / 625) * 1.1, ((Math.floor(i / 25) % 25) - 12) * 1.2 + (rand() - 0.5) * 0.2];
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI);
    const k = i % 3;
    if (k === 0) w.addBox({ size: [0.4 + 0.4 * rand(), 0.4 + 0.4 * rand(), 0.4 + 0.4 * rand()], position, rotation });
    else if (k === 1) w.addSphere({ radius: 0.2 + 0.2 * rand(), position });
    else w.addHull({ shape: hulls[i % 8], position, rotation });
  }
};
const compounds = (n: number) => (w: World) => {
  bin(w, 13);
  const rand = lcg(29);
  for (let i = 0; i < n; i++) {
    const position: Vec3 = [((i % 25) - 12) + (rand() - 0.5) * 0.1, 1 + Math.floor(i / 625) * 1.1, ((Math.floor(i / 25) % 25) - 12) + (rand() - 0.5) * 0.1];
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI);
    w.addCompound({ parts: i % 2 ? DUMBBELL_PARTS : L_PARTS, position, rotation, density: 500 });
  }
};
const MIXED_STORAGE = { perBody: { pairs: 6, manifolds: 4, contacts: 12 } };
const COMPOUND_STORAGE = { perBody: { staged: 4 } };

export interface CompactionScene { name: string; settle: number; make: Make; tiny: Make }
export const compactionScenes = (gpu: GPUDevice): CompactionScene[] => [
  { name: 'box pile 10k', settle: 1500, make: refSim(gpu, (s) => boxPile(s, 25, 16)), tiny: refSim(gpu, (s) => boxPile(s, 5, 4)) },
  { name: 'box pile 32k', settle: 1500, make: refSim(gpu, (s) => boxPile(s, 40, 20)), tiny: refSim(gpu, (s) => boxPile(s, 6, 5)) },
  { name: 'ragdolls on cloth 24k', settle: 1500, make: refSim(gpu, (s) => ragdollCloth(s)), tiny: refSim(gpu, (s) => ragdollCloth(s, 2, 1, 16)) },
  { name: 'jointed drop 34k', settle: 1500, make: refSim(gpu, (s) => jointedDrop(s)), tiny: refSim(gpu, (s) => jointedDrop(s, 2, 2, 12)) },
  { name: 'brick ring 28k', settle: 300, make: refSim(gpu, (s) => brickRing(s, 40, 20, 2, 10), { iterations: 4 }, stopBall), tiny: refSim(gpu, (s) => brickRing(s, 8, 4, 2, 2), { iterations: 4 }, stopBall) },
  { name: 'brick ring 110k', settle: 300, make: refSim(gpu, (s) => brickRing(s), { iterations: 4 }, stopBall), tiny: refSim(gpu, (s) => brickRing(s, 10, 4, 2, 2), { iterations: 4 }, stopBall) },
  { name: 'mixed shapes 10k', settle: 1500, make: worldSim(gpu, 10_000, mixed(10_000), MIXED_STORAGE), tiny: worldSim(gpu, 300, mixed(300), MIXED_STORAGE) },
  { name: 'compounds pour 10k', settle: 1500, make: worldSim(gpu, 10_000, compounds(10_000), COMPOUND_STORAGE), tiny: worldSim(gpu, 300, compounds(300), COMPOUND_STORAGE) },
];
