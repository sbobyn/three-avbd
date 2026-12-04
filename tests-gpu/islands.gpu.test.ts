// Island labels on the GPU (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.2, §6 and §7 S1, STE-3332),
// an opt-in diagnostic (GpuSolverOptions.islands, GpuSolver3D.readIslands).
//
// Every case compares the GPU's partition with the CPU union-find (src/avbd3d/ref/islands.ts) over
// the constraints the step left on the GPU, read back independently of the island passes: the
// joint table's live slots (not released, not broken or switched off as decodeJoint reads them)
// between enabled bodies, and the step's contact manifolds; dynamic means
// mass above zero and not disabled, from the body records. Partitions are compared as partitions
// (canonical relabelling), and each case also checks what its scene must give whatever the
// contacts were: piles apart stay apart, a joint merges, a chain is one island, a fixed floor or a
// kinematic body merges nothing, a removed body splits its chain, particles join through elements.
// Bench-sized piles (1k, 10k) and a 1,000-link chain check scale, the island count and the hook
// retries; the dispatch counter checks the three added dispatches.

import assert from 'node:assert/strict';
import { boxPile, hangingRope } from '../src/avbd3d/bench-scenes.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { B_INITIAL_POS, B_SIZE, BODY_DISABLED, BODY_FLOATS, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { C_MANIFOLDS } from '../src/avbd3d/gpu/layout.ts';
import { decodeJoint } from '../src/avbd3d/gpu/joints.ts';
import { GpuSolver3D, type GpuIslands3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { islandLabels, NO_ISLAND } from '../src/avbd3d/ref/islands.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { T_NONE } from '../src/core/gpu-layout.ts';
import { gpuTest } from './device.ts';

async function readBuffer(device: GPUDevice, buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
  if (size === 0) return new ArrayBuffer(0);
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = staging.getMappedRange().slice(0);
  staging.destroy();
  return out;
}

/** The lifecycle bits of a body record's initialPos.w (layout.ts lifecycleBits). */
const lifecycle = (w: number): number => (w >= 0 && w <= 7 ? Math.trunc(w) : 0);

/** The last step's constraint graph as the GPU holds it, and the CPU union-find's labels over it. */
async function cpuIslands(device: GPUDevice, gpu: GpuSolver3D, slots: number): Promise<{ labels: Uint32Array; manifolds: [number, number][]; dynamic: boolean[] }> {
  const b = gpu.buffers();
  const bodies = new Float32Array(await readBuffer(device, b.bodies, slots * BODY_FLOATS * 4));
  const enabled = (i: number) => (lifecycle(bodies[i * BODY_FLOATS + B_INITIAL_POS + 3]) & BODY_DISABLED) === 0;
  const dynamic = Array.from({ length: slots }, (_, i) => bodies[i * BODY_FLOATS + B_SIZE + 3] > 0 && enabled(i));
  const counters = new Uint32Array(await readBuffer(device, b.counters, 64));
  const count = Math.min(counters[C_MANIFOLDS], b.capacities.manifolds);
  const words = new Uint32Array(await readBuffer(device, b.manifolds.written, count * MANIFOLD_WORDS * 4));
  const manifolds: [number, number][] = [];
  for (let m = 0; m < count; m++) manifolds.push([words[m * MANIFOLD_WORDS], words[m * MANIFOLD_WORDS + 1]]);
  const info = gpu.jointInfo();
  const records = await gpu.readJoints();
  const joints: [number, number][] = [];
  for (let j = 0; j < info.length / 4; j++) {
    const [type, a, c] = [info[4 * j], info[4 * j + 1], info[4 * j + 2]];
    if (type !== T_NONE && !decodeJoint(records, j).broken && (a < 0 || enabled(a)) && enabled(c)) joints.push([a, c]);
  }
  return { labels: islandLabels(slots, (i) => dynamic[i], [...joints, ...manifolds]), manifolds, dynamic };
}

/** Labels renumbered by first appearance (NO_ISLAND kept): equal exactly when the partitions are. */
function partition(labels: ArrayLike<number>): number[] {
  const seen = new Map<number, number>();
  return Array.from(labels, (l) => (l === NO_ISLAND ? -1 : seen.get(l) ?? (seen.set(l, seen.size), seen.size - 1)));
}

/** Steps, then checks the GPU labels against the CPU union-find; returns both. */
async function stepAndCompare(device: GPUDevice, gpu: GpuSolver3D, steps: number, adaptEvery = 10): Promise<{ gpu: GpuIslands3D; cpu: Awaited<ReturnType<typeof cpuIslands>> }> {
  for (let s = 1; s <= steps; s++) {
    gpu.step();
    if (s % adaptEvery === 0 && s < steps) gpu.adapt(await gpu.readCounters());
  }
  const got = await gpu.readIslands();
  const slots = gpu.blockSlots;
  assert.equal(got.labels.length, slots);
  const cpu = await cpuIslands(device, gpu, slots);
  assert.deepEqual(partition(got.labels), partition(cpu.labels), 'GPU and CPU partitions');
  // Deterministic labels: each island's smallest slot (design §4.2)
  for (let i = 0; i < slots; i++) if (got.labels[i] !== NO_ISLAND) assert.ok(got.labels[i] <= i && got.labels[got.labels[i]] === got.labels[i], `slot ${i}`);
  assert.equal(got.islands, new Set([...got.labels].filter((l) => l !== NO_ISLAND)).size);
  return { gpu: got, cpu };
}

/** A column of `n` unit boxes standing on z = 0 at (x, y). */
function column(ref: Solver, x: number, y: number, n: number): Rigid[] {
  return Array.from({ length: n }, (_, k) => new Rigid(ref, [1, 1, 1], 1, 0.5, [x, y, 0.5 + k]));
}

function floor(ref: Solver): Rigid {
  return new Rigid(ref, [40, 40, 1], 0, 0.5, [0, 0, -0.5]);
}

const label = (r: GpuIslands3D, gpu: GpuSolver3D, ref: Solver, body: Rigid): number => r.labels[gpu.gpuIndex(ref.bodies.indexOf(body))];

gpuTest('two separate piles on a fixed floor: the floor merges nothing, the piles stay apart', async (device) => {
  const ref = new Solver();
  const ground = floor(ref);
  const a = column(ref, -5, 0, 4);
  const b = column(ref, 5, 0, 4);
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  const { gpu: r, cpu } = await stepAndCompare(device, gpu, 20);
  assert.equal(label(r, gpu, ref, ground), NO_ISLAND);
  // Resting columns: each is one island (its boxes touch), the two are different
  for (const pile of [a, b]) assert.equal(new Set(pile.map((x) => label(r, gpu, ref, x))).size, 1);
  assert.notEqual(label(r, gpu, ref, a[0]), label(r, gpu, ref, b[0]));
  assert.equal(r.islands, 2);
  assert.ok(cpu.manifolds.some(([x, y]) => x === gpu.gpuIndex(0) || y === gpu.gpuIndex(0)), 'the floor has contacts (so it was tested)');
  gpu.destroy();
});

gpuTest('a pile joined to another by one joint is one island', async (device) => {
  const ref = new Solver();
  floor(ref);
  const a = column(ref, -1.5, 0, 3);
  const b = column(ref, 1.5, 0, 3);
  new Joint(ref, a[2], b[2], [1.5, 0, 0], [-1.5, 0, 0]);
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  const { gpu: r } = await stepAndCompare(device, gpu, 20);
  assert.equal(new Set([...a, ...b].map((x) => label(r, gpu, ref, x))).size, 1);
  assert.equal(r.islands, 1);
  gpu.destroy();
});

gpuTest('a chain is one island, its fixed mount in none', async (device) => {
  const ref = new Solver();
  hangingRope(ref, 19, 19);
  const links = ref.bodies.filter((x) => x.mass > 0);
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  const { gpu: r } = await stepAndCompare(device, gpu, 10);
  assert.equal(new Set(links.map((x) => label(r, gpu, ref, x))).size, 1);
  assert.equal(r.islands, 1);
  for (const x of ref.bodies.filter((x) => x.mass === 0)) assert.equal(label(r, gpu, ref, x), NO_ISLAND);
  gpu.destroy();
});

gpuTest('a 1,000-link chain is one island in one hook pass', async (device) => {
  const ref = new Solver();
  hangingRope(ref, 100, 1000);
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  const { gpu: r } = await stepAndCompare(device, gpu, 3);
  assert.equal(r.islands, 1);
  assert.equal([...r.labels].filter((l) => l !== NO_ISLAND).length, 1000);
  console.log(`# 1,000-link chain: 1 island, ${r.retries} hook retries`);
  gpu.destroy();
});

gpuTest('a kinematic body touching two piles merges neither', async (device) => {
  const ref = new Solver();
  floor(ref);
  const a = column(ref, -0.995, 0, 3);
  const b = column(ref, 0.995, 0, 3);
  // A fixed (mass 0) box moving along y between the columns, touching both
  const kinematic = new Rigid(ref, [1, 1, 3], 0, 0.5, [0, 0, 1.5], [0, 0.2, 0]);
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  const { gpu: r, cpu } = await stepAndCompare(device, gpu, 5);
  const k = gpu.gpuIndex(ref.bodies.indexOf(kinematic));
  const touches = (pile: Rigid[]) => cpu.manifolds.some(([x, y]) => (x === k || y === k) && pile.some((p) => gpu.gpuIndex(ref.bodies.indexOf(p)) === (x === k ? y : x)));
  assert.ok(touches(a) && touches(b), 'the kinematic body has contacts with both piles (so it was tested)');
  assert.equal(label(r, gpu, ref, kinematic), NO_ISLAND);
  assert.notEqual(label(r, gpu, ref, a[0]), label(r, gpu, ref, b[0]));
  gpu.destroy();
});

gpuTest('a removed (disabled) body splits its chain and is in no island; so does a disabled joint', async (device) => {
  const ref = new Solver();
  ref.gravity = 0;
  const links = Array.from({ length: 5 }, (_, k) => new Rigid(ref, [1, 0.4, 0.4], 1, 0.5, [k * 1.2, 0, 5]));
  for (let k = 0; k + 1 < links.length; k++) new Joint(ref, links[k], links[k + 1], [0.6, 0, 0], [-0.6, 0, 0]);
  const gpu = new GpuSolver3D(device, ref, { islands: true, spatialSort: false });
  const { gpu: before } = await stepAndCompare(device, gpu, 2);
  assert.equal(before.islands, 1);
  gpu.setLifecycle(2, BODY_DISABLED);
  const { gpu: after } = await stepAndCompare(device, gpu, 1);
  assert.equal(after.islands, 2);
  assert.deepEqual([...after.labels], [0, 0, NO_ISLAND, 3, 3]);
  // The links are 0.2 m apart: with the joint between links 3 and 4 (slot 3) disabled nothing joins them
  gpu.disableConstraint(3);
  const { gpu: cut } = await stepAndCompare(device, gpu, 1);
  assert.deepEqual([...cut.labels], [0, 0, NO_ISLAND, 3, 4]);
  gpu.destroy();
});

gpuTest('particles join islands through distance elements; a pinned particle joins none', async (device) => {
  const ref = new Solver();
  floor(ref);
  const box = new Rigid(ref, [1, 1, 1], 1, 0.5, [-3, 0, 4]);
  // A chain of particles hanging from a pinned one, the last on an element to the box
  let prev: Rigid = new Particle(ref, 0, 0.1, [0, 0, 8]);
  const pin = prev;
  const chain: Rigid[] = [];
  for (let k = 0; k < 6; k++) {
    const p = new Particle(ref, 1, 0.1, [0, 0, 7 - k]);
    new DistanceConstraint(ref, prev, p, [0, 0, 0], [0, 0, 0], 1e4, 1);
    chain.push(p);
    prev = p;
  }
  new DistanceConstraint(ref, prev, box, [0, 0, 0], [0, 0, 0], null);
  // A free pair of particles on one element, falling apart from everything
  const p = new Particle(ref, 1, 0.1, [6, 0, 6]);
  const q = new Particle(ref, 1, 0.1, [6.5, 0, 6]);
  new DistanceConstraint(ref, p, q, [0, 0, 0], [0, 0, 0], 1e3);
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  assert.ok(gpu.particleCount > 0);
  const { gpu: r } = await stepAndCompare(device, gpu, 5);
  assert.equal(label(r, gpu, ref, pin), NO_ISLAND);
  assert.equal(new Set([...chain, box].map((x) => label(r, gpu, ref, x))).size, 1);
  assert.equal(label(r, gpu, ref, p), label(r, gpu, ref, q));
  assert.notEqual(label(r, gpu, ref, p), label(r, gpu, ref, box));
  assert.equal(r.islands, 2);
  // The empty slots between the rigid bodies and the particle region are in no island
  for (let i = gpu.bodyCount; i < gpu.particleBase; i++) assert.equal(r.labels[i], NO_ISLAND);
  gpu.destroy();
});

for (const [name, n, h] of [['1k', 10, 10], ['10k', 32, 10]] as const) {
  gpuTest(`bench box pile ${name}: GPU labels equal the CPU union-find`, async (device) => {
    const ref = new Solver();
    boxPile(ref, n, h);
    ref.iterations = 4;
    const gpu = new GpuSolver3D(device, ref, { islands: true });
    // From the start (few contacts) to a landed pile (most bodies touching), then a step reusing its manifolds
    for (const steps of [1, 59, 240, 0]) {
      if (steps === 0) gpu.step({ reuseManifolds: true });
      const { gpu: r, cpu } = await stepAndCompare(device, gpu, steps);
      const sizes = new Map<number, number>();
      for (const l of r.labels) if (l !== NO_ISLAND) sizes.set(l, (sizes.get(l) ?? 0) + 1);
      const largest = Math.max(...sizes.values());
      console.log(`# box pile ${name} (${gpu.bodyCount} bodies) after ${gpu.buffers().step} steps${steps === 0 ? ' (manifold reuse)' : ''}: ${r.islands} islands, largest ${largest}, ${cpu.manifolds.length} manifolds, ${r.retries} hook retries`);
    }
    gpu.destroy();
  });
}

gpuTest('labels are the same over two runs, and the same partition in another slot order', async (device) => {
  const build = () => {
    const ref = new Solver();
    boxPile(ref, 10, 10);
    return ref;
  };
  // One step from the overlapping start: contacts come from the start poses, not a diverged trajectory
  const run = async (spatialSort: boolean) => {
    const ref = build();
    const gpu = new GpuSolver3D(device, ref, { islands: true, spatialSort });
    gpu.step();
    const r = await gpu.readIslands();
    const byRef = ref.bodies.map((_, i) => r.labels[gpu.gpuIndex(i)]);
    gpu.destroy();
    return { labels: r.labels, byRef };
  };
  const first = await run(true);
  const second = await run(true);
  assert.deepEqual(second.labels, first.labels, 'bit-identical labels');
  const other = await run(false);
  assert.deepEqual(partition(other.byRef), partition(first.byRef), 'the same partition of the reference bodies');
});

gpuTest('islands add three dispatches (one indirect) and change nothing else the step encodes', async (device) => {
  const count = async (islands: boolean) => {
    const ref = new Solver();
    boxPile(ref, 6, 4);
    const gpu = new GpuSolver3D(device, ref, { islands });
    gpu.step();
    const counter = dispatchCounter(device);
    try {
      counter.arm();
      gpu.step();
      const d = await counter.collect();
      return d;
    } finally {
      counter.restore();
      gpu.destroy();
    }
  };
  const off = await count(false);
  const on = await count(true);
  assert.equal(off.byStage.islands.dispatches, 0);
  assert.deepEqual(on.byPipeline.islandInit, 1);
  assert.equal(on.dispatches - off.dispatches, 3);
  assert.equal(on.indirect - off.indirect, 1);
  assert.equal(on.computePasses, off.computePasses);
  assert.deepEqual(on.records.filter((x) => x.stage !== 'islands').map((x) => x.pipeline), off.records.map((x) => x.pipeline));
  // Nothing after them: they close the step's pass
  assert.deepEqual(on.records.slice(-3).map((x) => x.pipeline), ['islandInit', 'islandHook', 'islandFlatten']);
});

gpuTest('readIslands refuses a solver without islands, and reports no labels before the first step', async (device) => {
  const ref = new Solver();
  floor(ref);
  column(ref, 0, 0, 2);
  const plain = new GpuSolver3D(device, ref);
  await assert.rejects(plain.readIslands(), /made without islands/);
  plain.destroy();
  const gpu = new GpuSolver3D(device, ref, { islands: true });
  const r = await gpu.readIslands();
  assert.equal(r.step, 0);
  assert.equal(r.islands, 0);
  gpu.destroy();
});
