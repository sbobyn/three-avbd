// Colours in use and settled step time: the step-by-step colouring against colouring afresh, a cap-driven
// compaction and rotatingCompaction (STE-3748, docs/FINDINGS.md 2026-12-04). Four copies of each scene, settled
// together, then stepped interleaved (the order rotating each step) over rounds of 100 steps, each step timed to
// the queue's completion:
//   A  the default
//   B  coloured afresh: every colour word set to none at each round's start, with 32 Jones-Plassmann rounds that step
//   C  a cap-driven compaction, emulated on the host: every 10 steps, the bodies holding the top colour in use are set
//      to none, as a cap lowered to exclude that colour would (a kept colour at or above the cap counts as none)
//   D  rotatingCompaction (GpuSolverOptions, World.create), from creation
// Scenes: box piles (10k, 32k), ragdolls on a cloth (24k, jointed), a jointed drop (34k), brick rings (28k, 110k; the
// ball stopped, so the wall stands), boxes, spheres and hulls in a bin (10k), and a pour of L-block and dumbbell
// compounds (10k). The reference scenes run GpuSolver3D, adapting every 10 steps after an awaited readback, so they
// are the same every run; the last two run in a World, which adapts on its own readbacks.
// Reported per scene: colours in use, the colour histograms, the steps that end with bodies pending (A and D, read
// every step), the recolour step's cost, settled medians (steps 11-100) and worst steps, bodies that changed colour
// (A and D), and the other GPU test processes at the scene's start and end. Timing means something only when those
// are 0. M4 Max numbers in FINDINGS; nothing here is a claim for an M1 or a GTX 1080.
//
//   node --experimental-transform-types --no-warnings scripts/recolour-scenes.ts [scene prefix,...] [rounds]

import { execSync } from 'node:child_process';
import { boxPile, brickRing, jointedDrop, ragdollCloth } from '../src/avbd3d/bench-scenes.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { NO_COLOR } from '../src/core/gpu-layout.ts';
import { type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const only = process.argv[2]?.split(',');
const ROUNDS = Number(process.argv[3] ?? 3);
const WINDOW = 100;
const pause = () => new Promise((r) => setTimeout(r, 0));
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const others = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench)' | wc -l").toString().trim()); } catch { return NaN; } };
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

interface Sim { solver: GpuSolver3D; step(): void; after(i: number): Promise<void>; destroy(): void }
type Make = (rotatingCompaction: boolean) => Promise<Sim>;

const refSim = (build: (s: Solver) => void, params: Record<string, number> = {}, tweak?: (s: Solver) => void): Make => async (rotatingCompaction) => {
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
const worldSim = (n: number, fill: (w: World) => void, storage: object): Make => async (rotatingCompaction) => {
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

const SCENES: { name: string; settle: number; make: Make }[] = [
  { name: 'box pile 10k', settle: 1500, make: refSim((s) => boxPile(s, 25, 16)) },
  { name: 'box pile 32k', settle: 1500, make: refSim((s) => boxPile(s, 40, 20)) },
  { name: 'ragdolls on cloth 24k', settle: 1500, make: refSim((s) => ragdollCloth(s)) },
  { name: 'jointed drop 34k', settle: 1500, make: refSim((s) => jointedDrop(s)) },
  { name: 'brick ring 28k', settle: 300, make: refSim((s) => brickRing(s, 40, 20, 2, 10), { iterations: 4 }, stopBall) },
  { name: 'brick ring 110k', settle: 300, make: refSim((s) => brickRing(s), { iterations: 4 }, stopBall) },
  {
    // No capsules: a World does not collide capsules with hulls
    name: 'mixed shapes 10k', settle: 1500, make: worldSim(10_000, (w) => {
      bin(w, 16);
      const rand = lcg(7);
      const hulls = Array.from({ length: 8 }, () => convexHull(Array.from({ length: 30 }, () => (rand() - 0.5) * 0.7))!);
      for (let i = 0; i < 10_000; i++) {
        const position: Vec3 = [((i % 25) - 12) * 1.2 + (rand() - 0.5) * 0.2, 1 + Math.floor(i / 625) * 1.1, ((Math.floor(i / 25) % 25) - 12) * 1.2 + (rand() - 0.5) * 0.2];
        const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI);
        const k = i % 3;
        if (k === 0) w.addBox({ size: [0.4 + 0.4 * rand(), 0.4 + 0.4 * rand(), 0.4 + 0.4 * rand()], position, rotation });
        else if (k === 1) w.addSphere({ radius: 0.2 + 0.2 * rand(), position });
        else w.addHull({ shape: hulls[i % 8], position, rotation });
      }
    }, { perBody: { pairs: 6, manifolds: 4, contacts: 12 } }),
  },
  {
    name: 'compounds pour 10k', settle: 1500, make: worldSim(10_000, (w) => {
      bin(w, 13);
      const rand = lcg(29);
      for (let i = 0; i < 10_000; i++) {
        const position: Vec3 = [((i % 25) - 12) + (rand() - 0.5) * 0.1, 1 + Math.floor(i / 625) * 1.1, ((Math.floor(i / 25) % 25) - 12) + (rand() - 0.5) * 0.1];
        const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI);
        w.addCompound({ parts: i % 2 ? DUMBBELL_PARTS : L_PARTS, position, rotation, density: 500 });
      }
    }, { perBody: { staged: 4 } }),
  },
];

const colorBuffer = (s: GpuSolver3D) => (s as unknown as { storage: { colorBuffer: GPUBuffer } }).storage.colorBuffer;
const internals = (s: GpuSolver3D) => s as unknown as { colorRounds: number; colorCap: number };
async function readColours(s: GpuSolver3D): Promise<Uint32Array<ArrayBuffer>> {
  const n = s.bodyCount;
  const staging = gpu.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = gpu.createCommandEncoder();
  encoder.copyBufferToBuffer(colorBuffer(s), 0, staging, 0, n * 4);
  gpu.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}
const histogram = (words: Uint32Array) => {
  const h: number[] = [];
  for (const w of words) { const c = w & 0xff; if (c !== NO_COLOR) h[c] = (h[c] ?? 0) + 1; }
  return Array.from(h, (x) => x ?? 0).join(' ');
};
const changes = (before: Uint32Array, after: Uint32Array) => {
  let changed = 0, down = 0;
  for (let i = 0; i < before.length; i++) {
    const x = before[i] & 0xff, y = after[i] & 0xff;
    if (x !== y) { changed++; if (y < x) down++; }
  }
  return `${changed} (${down} lower)`;
};
/** Steps that ended with bodies pending at colorCount (uncoloured or clashing), from the counters read each step. */
class Pending {
  steps = 0;
  most = 0;
  at: number[] = [];
  note(clashes: number, step: number) {
    if (clashes === 0) return;
    this.steps++;
    this.most = Math.max(this.most, clashes);
    if (this.at.length < 6) this.at.push(step);
  }
  toString() { return `${this.steps} steps (most ${this.most}${this.at.length ? `, at ${this.at.join(' ')}${this.steps > this.at.length ? ' …' : ''}` : ''})`; }
}

console.log(`other GPU test processes at start: ${others()}`);
for (const scene of SCENES) {
  if (only && !only.some((o) => scene.name.startsWith(o))) continue;
  const quietAtStart = others();
  const t0 = performance.now();
  const sims = { A: await scene.make(false), B: await scene.make(false), C: await scene.make(false), D: await scene.make(true) };
  const keys = ['A', 'B', 'C', 'D'] as const;
  const settlePending = { A: new Pending(), D: new Pending() };
  let step = 0;
  for (; step < scene.settle; step++) {
    for (const k of keys) sims[k].step();
    for (const k of ['A', 'D'] as const) settlePending[k].note((await sims[k].solver.readCounters()).clashes, step + 1);
    for (const k of keys) await sims[k].after(step + 1);
  }
  const counts = async () => (await Promise.all(keys.map(async (k) => (await sims[k].solver.readCounters()).colors))).join(' ');
  console.log(`\n## ${scene.name}: ${sims.A.solver.bodyCount} bodies, settled ${scene.settle} steps (${((performance.now() - t0) / 1000).toFixed(0)} s); colours A B C D ${await counts()}; caps ${keys.map((k) => internals(sims[k].solver).colorCap).join(' ')}`);
  console.log(`  pending during the settle: A ${settlePending.A}; D ${settlePending.D}`);
  console.log(`  histograms at the settle: A ${histogram(await readColours(sims.A.solver))} | D ${histogram(await readColours(sims.D.solver))}`);
  const windowPending = { A: new Pending(), D: new Pending() };
  const worst = { A: 0, D: 0 };
  const settled: Record<'A' | 'B' | 'C' | 'D', number[]> = { A: [], B: [], C: [], D: [] };
  for (let r = 0; r < ROUNDS; r++) {
    const before = { A: await readColours(sims.A.solver), D: await readColours(sims.D.solver) };
    gpu.queue.writeBuffer(colorBuffer(sims.B.solver), 0, new Uint32Array(sims.B.solver.bodyCount).fill(NO_COLOR));
    const bRounds = internals(sims.B.solver).colorRounds;
    internals(sims.B.solver).colorRounds = 32;
    const ms: Record<'A' | 'B' | 'C' | 'D', number[]> = { A: [], B: [], C: [], D: [] };
    let bPending = 0;
    const resets: string[] = [];
    for (let s = 1; s <= WINDOW; s++) {
      for (const k of keys.map((_, i) => keys[(i + s + r) % 4])) {
        await gpu.queue.onSubmittedWorkDone();
        const t = performance.now();
        sims[k].step();
        await gpu.queue.onSubmittedWorkDone();
        ms[k].push(performance.now() - t);
      }
      step++;
      for (const k of ['A', 'D'] as const) windowPending[k].note((await sims[k].solver.readCounters()).clashes, step);
      if (s === 1) {
        bPending = (await sims.B.solver.readCounters()).clashes;
        if (internals(sims.B.solver).colorRounds === 32) internals(sims.B.solver).colorRounds = bRounds;
      }
      for (const k of keys) await sims[k].after(step);
      if (step % 10 === 0) {
        const words = await readColours(sims.C.solver);
        let top = -1;
        for (const w of words) { const c = w & 0xff; if (c !== NO_COLOR && c > top) top = c; }
        let moved = 0;
        for (let i = 0; i < words.length; i++) if ((words[i] & 0xff) === top) { words[i] = NO_COLOR; moved++; }
        gpu.queue.writeBuffer(colorBuffer(sims.C.solver), 0, words);
        resets.push(`${top}:${moved}`);
      }
    }
    for (const k of ['A', 'D'] as const) worst[k] = Math.max(worst[k], ...ms[k]);
    for (const k of keys) settled[k].push(median(ms[k].slice(10)));
    const m = (k: 'A' | 'B' | 'C' | 'D') => median(ms[k].slice(10));
    console.log(`  round ${r}: colours A B C D ${await counts()}; settled ms A ${m('A').toFixed(2)} B ${m('B').toFixed(2)} C ${m('C').toFixed(2)} D ${m('D').toFixed(2)}; ÷ A: B ${(m('B') / m('A')).toFixed(3)} C ${(m('C') / m('A')).toFixed(3)} D ${(m('D') / m('A')).toFixed(3)}; worst ms A ${Math.max(...ms.A).toFixed(2)} D ${Math.max(...ms.D).toFixed(2)}`);
    console.log(`    B's recolour step ${ms.B[0].toFixed(2)} ms against A's ${ms.A[0].toFixed(2)} (${(ms.B[0] / ms.A[0]).toFixed(2)}×), ${bPending} pending after it; changed colour: A ${changes(before.A, await readColours(sims.A.solver))}, D ${changes(before.D, await readColours(sims.D.solver))}; C's resets (top colour:bodies) ${resets.join(' ')}`);
  }
  const quietAtEnd = others();
  const ratio = (k: 'B' | 'C' | 'D') => median(settled[k].map((x, i) => x / settled.A[i])).toFixed(3);
  console.log(`  pending in the windows: A ${windowPending.A}; D ${windowPending.D}`);
  console.log(`  over ${ROUNDS} rounds: settled ÷ A (median of the rounds) B ${ratio('B')} C ${ratio('C')} D ${ratio('D')}; worst step D ${worst.D.toFixed(2)} ms, A ${worst.A.toFixed(2)} ms (${(worst.D / worst.A).toFixed(2)}×); other GPU test processes at the start and end ${quietAtStart}, ${quietAtEnd}${quietAtStart || quietAtEnd ? ' (not quiet: colour counts only)' : ''}`);
  console.log(`  histograms after: A ${histogram(await readColours(sims.A.solver))} | B ${histogram(await readColours(sims.B.solver))} | D ${histogram(await readColours(sims.D.solver))}`);
  for (const k of keys) sims[k].destroy();
}
console.log(`\nother GPU test processes at end: ${others()}`);
process.exit(0);
