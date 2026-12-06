// The GPU particle block (docs/DEFORMABLES_DESIGN.md §2, D1-3): particles in the body buffer's
// particle region, solved per colour by primalParticles (3x3) after the rigid primal.
//
// - Seeded single steps with fixed sequential colours against the 3D CPU reference's Particle
//   (the method of avbd3d-gpu.gpu.test.ts): springs between particles, a particle on a world ball
//   joint, and rigid bodies with particles in the same colours (ball joints and springs between them).
// - The colour split: each colour's rigid part (the colour starts, all the rigid primal sees) holds
//   rigid bodies only and its particle part particles only, every block once, with matching
//   dispatch arguments; the rigid primal alone leaves particles where the warm start put them.
// - The sparse tail (rigid-only) and clashing colours leave no particle unsolved.
// - A hanging particle chain on springs settles to its static extensions.
// - Particles make no pair or contact with each other (D1-5: only with rigid bodies), and the
//   raycast skips them.
// - An empty region (maxParticles, no particles yet) changes no rigid body's bits.

import assert from 'node:assert/strict';
import { IA_COLOR, MAX_COLORS, NO_COLOR } from '../src/core/gpu-layout.ts';
import { B_POS, BODY_FLOATS, IA_PCOLOR, C_CLASHING_COLORS } from '../src/avbd3d/gpu/layout.ts';
import { Raycaster } from '../src/avbd3d/gpu/raycast.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** A chain of `n` particles of `mass` hanging from a pinned one at `top`, `gap` apart, on springs of `k`. */
function chain(ref: Solver, n: number, k: number, mass = 1, top = [0, 0, 6], gap = 0.5): Particle[] {
  const ps = [new Particle(ref, 0, 0.05, top)];
  for (let i = 1; i <= n; i++) {
    ps.push(new Particle(ref, mass, 0.05, [top[0] + 0.1 * i, top[1], top[2] - gap * i]));
    new Spring(ref, ps[i - 1], ps[i], [0, 0, 0], [0, 0, 0], k, gap);
  }
  return ps;
}

/** Scenes for seeded parity; each returns its reference. */
const SCENES: Record<string, () => Solver> = {
  // Particles on springs, the top one pinned (mass 0)
  'spring chain': () => {
    const ref = new Solver();
    chain(ref, 6, 2000, 0.5);
    return ref;
  },
  // A particle held by a world ball joint, swinging, with one more below it on a spring
  'world joint': () => {
    const ref = new Solver();
    const p = new Particle(ref, 1, 0.05, [0.4, 0, 5], [0, 1.5, 0]);
    new Joint(ref, null, p, [0, 0, 5.3], [0, 0, 0], Infinity, 0);
    const q = new Particle(ref, 0.3, 0.05, [0.4, 0.2, 4.4]);
    new Spring(ref, p, q, [0, 0, 0], [0, 0, 0], 800, 0.5);
    return ref;
  },
  // Rigid bodies and particles in the same colours, created interleaved: a box on the ground, a box
  // on a world joint with a particle ball-jointed under it, particles on springs from it and each other
  mixed: () => {
    const ref = new Solver();
    new Rigid(ref, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
    new Rigid(ref, [1, 1, 1], 1, 0.5, [3, 0, 0.5]);
    const p0 = new Particle(ref, 0.5, 0.05, [0.2, 0, 3.4], [0.5, 0, 0]);
    const hang = new Rigid(ref, [0.6, 0.6, 0.6], 2, 0.5, [0, 0, 4]);
    new Joint(ref, null, hang, [0, 0.3, 4.6], [0, 0.3, 0.3], Infinity, 0);
    new Joint(ref, hang, p0, [0.2, 0, -0.6], [0, 0, 0], Infinity, 0);
    const p1 = new Particle(ref, 0.5, 0.05, [0.3, 0, 2.8]);
    new Spring(ref, p0, p1, [0, 0, 0], [0, 0, 0], 1500, 0.5);
    new Spring(ref, hang, p1, [-0.3, 0, -0.3], [0, 0, 0], 300, 1.4);
    new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [-3, 0, 0.25]);
    return ref;
  },
};

/**
 * `sequentialColors` packed into as few colours as keep every pair of neighbours (a joint, spring
 * or contact between them) in the same order: the same Gauss-Seidel result, with rigid bodies and
 * particles sharing colours.
 */
function layered(gpu: GpuSolver3D, ref: Solver): Uint32Array<ArrayBuffer> {
  const seq = gpu.sequentialColors();
  const slot = (b: Rigid) => gpu.gpuIndex(ref.bodies.indexOf(b));
  const out = new Uint32Array(seq.length).fill(NO_COLOR);
  const order = [...seq.keys()].filter((i) => seq[i] !== NO_COLOR).sort((a, b) => seq[a] - seq[b]);
  for (const i of order) {
    let c = 0;
    for (const f of ref.forces) {
      if (!f.bodyA) continue;
      const [a, b] = [slot(f.bodyA), slot(f.bodyB)];
      const j = a === i ? b : b === i ? a : -1;
      if (j >= 0 && out[j] !== NO_COLOR) c = Math.max(c, out[j] + 1);
    }
    out[i] = c;
  }
  return out;
}

/** A solver seeded from `ref` with the reference's exact rules and Gauss-Seidel order. */
function seeded(device: GPUDevice, ref: Solver, pack = false): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = pack ? layered(gpu, ref) : gpu.sequentialColors();
  return gpu;
}

/** Largest position difference of every block (and rotation difference of rigid ones) from the reference. */
async function poseDiff(gpu: GpuSolver3D, ref: Solver): Promise<{ rigid: number; particle: number }> {
  const [bodies, particles] = await Promise.all([gpu.readBodies(), gpu.readParticles()]);
  let rigid = 0;
  let particle = 0;
  ref.bodies.forEach((b, i) => {
    const slot = gpu.gpuIndex(i);
    if (b.particle) {
      const o = (slot - gpu.particleBase) * BODY_FLOATS;
      for (let k = 0; k < 3; k++) particle = Math.max(particle, Math.abs(particles[o + B_POS + k] - b.positionLin[k]));
      // The record keeps the identity rotation
      assert.deepEqual([...particles.subarray(o + 4, o + 8)], [0, 0, 0, 1]);
    } else {
      const o = slot * BODY_FLOATS;
      for (let k = 0; k < 3; k++) rigid = Math.max(rigid, Math.abs(bodies[o + k] - b.positionLin[k]));
      for (let k = 0; k < 4; k++) rigid = Math.max(rigid, Math.abs(bodies[o + 4 + k] - b.positionAng[k]));
    }
  });
  return { rigid, particle };
}

gpuTest('particles: seeded single step matches the CPU reference (springs, world joint, mixed colours)', async (device) => {
  for (const [name, build] of Object.entries(SCENES)) {
    for (const pack of [false, true]) {
      const ref = build();
      let frame = 0;
      for (const at of [1, 30, 90]) {
        while (frame < at) {
          ref.step();
          frame++;
        }
        const gpu = seeded(device, ref, pack);
        assert.ok(gpu.particleCount > 0 && gpu.particleBase % 256 === 0 && gpu.particleBase >= gpu.bodyCount);
        if (pack && name === 'mixed') {
          // Some colour holds a rigid body and a particle
          const colors = gpu.fixedColors!;
          const rigid = new Set([...colors.subarray(0, gpu.bodyCount)].filter((c) => c !== NO_COLOR));
          assert.ok([...colors.subarray(gpu.particleBase)].some((c) => rigid.has(c)), 'a shared colour');
        }
        gpu.step();
        ref.step();
        frame++;
        const d = await poseDiff(gpu, ref);
        const what = `${name}${pack ? ' (packed colours)' : ''} frame ${at}`;
        console.log(`${what}: rigid ${d.rigid.toExponential(2)} particle ${d.particle.toExponential(2)}`);
        // f32 on the GPU against f64 in the reference: a few ulps of the positions (|x| < 8)
        assert.ok(d.particle < 1e-5, `${what}: particle diff ${d.particle}`);
        assert.ok(d.rigid < 1e-5, `${what}: rigid diff ${d.rigid}`);
        gpu.destroy();
      }
    }
  }
});

/** A GPU buffer's words. */
async function words(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}

/**
 * Every colour below the cap: its rigid part (colour starts) and particle part (the scanned
 * histogram's second half) as the GPU left them, checked against the colours and the arguments.
 */
async function checkSplit(device: GPUDevice, gpu: GpuSolver3D, what: string): Promise<{ clashing: number; clashingParticles: number; mixed: number }> {
  const storage = (gpu as Any).storage;
  const [color, args, counters] = await Promise.all([words(device, storage.colorBuffer), words(device, storage.argsBuffer), words(device, storage.counterBuffer)]);
  const cap = gpu.bodyCapacity;
  const starts = 2 * cap;
  const buckets = starts + 65;
  const hist = 3 * cap + 65;
  const G = Math.ceil(cap / 256);
  const P = gpu.particleBase / 256;
  const lanes = (n: number) => (n >= gpu.primalLanes[0] ? 1 : n >= gpu.primalLanes[1] ? 2 : n >= gpu.primalLanes[2] ? 4 : 8);
  const groups = (n: number) => Math.ceil((n * lanes(n)) / 64);
  const seen = new Map<number, number>();
  let clashing = 0;
  let clashingParticles = 0;
  let mixed = 0;
  for (let c = 0; c < (gpu as Any).colorCap; c++) {
    const marked = (counters[C_CLASHING_COLORS + (c >>> 5)] & (1 << (c & 31))) !== 0;
    const rigid = [...color.subarray(buckets + color[starts + c], buckets + color[starts + c + 1])];
    const ps = color[hist + MAX_COLORS * P + c * (G - P)];
    const pe = color[hist + MAX_COLORS * P + (c + 1) * (G - P)];
    const particles = [...color.subarray(buckets + ps, buckets + pe)];
    // The rigid primal's bucket holds rigid bodies only, in index order; the particle part particles only
    assert.ok(rigid.every((i) => i < gpu.bodyCount), `${what}: colour ${c}'s rigid part holds ${rigid}`);
    assert.ok(particles.every((i) => i >= gpu.particleBase && i < gpu.particleBase + gpu.particleCount), `${what}: colour ${c}'s particle part holds ${particles}`);
    assert.deepEqual(rigid, [...rigid].sort((a, b) => a - b));
    assert.deepEqual(particles, [...particles].sort((a, b) => a - b));
    for (const i of [...rigid, ...particles]) {
      assert.equal(color[i] & 255, c, `${what}: block ${i} in colour ${c}'s bucket`);
      seen.set(i, (seen.get(i) ?? 0) + 1);
    }
    // Arguments: the rigid triple for the rigid part (as before), the particle triple for the particle part
    assert.equal(args[IA_COLOR + 3 * c], marked ? 1 : groups(rigid.length), `${what}: colour ${c} rigid args`);
    assert.equal(args[IA_PCOLOR + 3 * c], marked && particles.length ? 1 : groups(particles.length), `${what}: colour ${c} particle args`);
    if (marked) clashing++;
    if (marked && particles.length) clashingParticles++;
    if (rigid.length && particles.length) mixed++;
  }
  // Every dynamic block, once
  const dynamic: number[] = [];
  for (let i = 0; i < gpu.bodyCount; i++) if (gpu.bodies[i].dynamic) dynamic.push(i);
  for (let k = 0; k < gpu.particleCount; k++) if ((gpu as Any).particleInfo[k].dynamic) dynamic.push(gpu.particleBase + k);
  assert.deepEqual([...seen.keys()].sort((a, b) => a - b), dynamic, `${what}: every dynamic block is in a bucket`);
  assert.ok([...seen.values()].every((n) => n === 1), `${what}: once`);
  return { clashing, clashingParticles, mixed };
}

gpuTest('particles: every colour lists its rigid bodies apart from its particles, with matching arguments', async (device) => {
  // A lattice of particles on springs hanging under a row of boxes on world joints, coloured by the GPU
  const ref = new Solver();
  new Rigid(ref, [40, 40, 1], 0, 0.5, [0, 0, -0.5]);
  const boxes: Rigid[] = [];
  for (let x = 0; x < 6; x++) {
    const b = new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.5, [x, 0, 6]);
    new Joint(ref, null, b, [x, 0, 6.2], [0, 0, 0.2], Infinity, 0);
    boxes.push(b);
  }
  const grid: Particle[][] = [];
  for (let x = 0; x < 6; x++) {
    grid.push([]);
    for (let z = 0; z < 8; z++) {
      const p = new Particle(ref, 0.1, 0.05, [x, 0, 5.5 - 0.5 * z]);
      grid[x].push(p);
      if (z === 0) new Joint(ref, boxes[x], p, [0, 0, -0.5], [0, 0, 0], Infinity, 0);
      else new Spring(ref, grid[x][z - 1], p, [0, 0, 0], [0, 0, 0], 500, 0.5);
      if (x > 0) new Spring(ref, grid[x - 1][z], p, [0, 0, 0], [0, 0, 0], 500, 1);
    }
  }
  // clashFallback: 'serial': this pins the serial path's dispatches (lead's ruling, 2026-12-06, STE-3768)
  const gpu = new GpuSolver3D(device, ref, { clashFallback: 'serial' });
  // A colour cap too small for the graph from the first step: clashing colours, solved chunk by
  // chunk in one workgroup (lowering the cap of a coloured solver would strand colours above it)
  // clashFallback: 'serial': this pins the serial path's dispatches (lead's ruling, 2026-12-06, STE-3768)
  const clash = new GpuSolver3D(device, ref, { clashFallback: 'serial' });
  clash.colorCap = 2;
  try {
    for (let k = 0; k < 3; k++) gpu.step();
    const split = await checkSplit(device, gpu, 'lattice');
    assert.ok(split.mixed > 0, 'some colour holds both kinds');
    clash.step();
    const clashed = await checkSplit(device, clash, 'clashing');
    assert.ok(clashed.clashingParticles > 0, 'a clashing colour holds particles');
    assert.ok((await clash.readParticles()).every(Number.isFinite));
  } finally {
    gpu.destroy();
    clash.destroy();
  }
});

gpuTest('particles: the rigid primal never moves a particle, and none is left unsolved', async (device) => {
  // Particle-only: with primalParticles taken out of the list, the iterations leave the particles
  // exactly where no iterations leave them (the warm start's guess)
  const build = () => {
    const ref = new Solver();
    chain(ref, 5, 1000);
    return ref;
  };
  const read = async (configure: (gpu: GpuSolver3D) => void) => {
    const gpu = new GpuSolver3D(device, build(), { spatialSort: false });
    configure(gpu);
    gpu.step();
    const out = await gpu.readParticles();
    gpu.destroy();
    return out;
  };
  const rigidOnly = await read((gpu) => (gpu as Any).solve.primalPasses.splice(1));
  const none = await read((gpu) => (gpu.params.iterations = 0));
  const solved = await read(() => {});
  assert.deepEqual([...rigidOnly], [...none], 'the rigid primal left every particle alone');
  let moved = 0;
  for (let k = 1; k <= 5; k++) moved = Math.max(moved, Math.abs(solved[k * BODY_FLOATS + 2] - none[k * BODY_FLOATS + 2]));
  assert.ok(moved > 1e-4, `primalParticles moved them (${moved})`);
});

gpuTest('particles: the sparse tail is rigid-only, and the tail colours\' particles are still solved', async (device) => {
  // 24 particles: sequential colours 0-23, so 8 colours past SPARSE_COLOR_START are in the tail
  const ref = new Solver();
  chain(ref, 24, 3000, 0.2);
  for (let k = 0; k < 20; k++) ref.step();
  const run = async (fuse: boolean) => {
    const gpu = seeded(device, ref);
    gpu.fuseSparseColors = fuse;
    gpu.step();
    assert.equal((gpu as Any).useSparseColors, fuse, 'the tail ran');
    const out = await gpu.readParticles();
    gpu.destroy();
    return out;
  };
  const dense = await run(false);
  const tail = await run(true);
  // Same Gauss-Seidel order (no rigid body in the tail), so the same bits
  assert.deepEqual([...tail], [...dense]);
  ref.step();
  let d = 0;
  ref.bodies.forEach((b, i) => {
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(dense[i * BODY_FLOATS + k] - b.positionLin[k]));
  });
  console.log(`tail chain: ${d.toExponential(2)}`);
  assert.ok(d < 1e-5, `against the reference: ${d}`);
});

gpuTest('particles: a hanging chain on springs stays finite and settles to its static extensions', async (device) => {
  const n = 8;
  const k = 400;
  const m = 0.2;
  const ref = new Solver();
  chain(ref, n, k, m, [0, 0, 6], 0.5);
  const gpu = new GpuSolver3D(device, ref);
  const g = Math.abs(ref.gravity);
  // Spring i (from the top) holds the n - i particles below it
  const analytic = Array.from({ length: n }, (_, i) => ((n - i) * m * g) / k);
  const steps = 600;
  for (let s = 0; s < steps; s++) {
    gpu.step();
    ref.step();
  }
  const ps = await gpu.readParticles();
  assert.ok(ps.every(Number.isFinite), 'finite');
  const pos = (i: number) => [ps[i * BODY_FLOATS], ps[i * BODY_FLOATS + 1], ps[i * BODY_FLOATS + 2]];
  let worst = 0;
  let refWorst = 0;
  for (let i = 0; i < n; i++) {
    const [a, b] = [pos(i), pos(i + 1)];
    const ext = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) - 0.5;
    const ra = ref.bodies[i].positionLin;
    const rb = ref.bodies[i + 1].positionLin;
    const refExt = Math.hypot(ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]) - 0.5;
    worst = Math.max(worst, Math.abs(ext - analytic[i]) / analytic[i]);
    refWorst = Math.max(refWorst, Math.abs(refExt - analytic[i]) / analytic[i]);
  }
  console.log(`chain after ${steps} steps: GPU extensions within ${(worst * 100).toFixed(2)}% of the static ones, the reference within ${(refWorst * 100).toFixed(2)}%`);
  assert.ok(worst < 0.05, `GPU extension error ${worst}`);
  gpu.destroy();
});

gpuTest('particles: no pair or contact between particles, even overlapping; the raycast skips them', async (device) => {
  // A box on the ground, a particle inside the box and one inside the ground. Until D1-5 particles
  // made no pair at all; since, they collide with rigid bodies (tests-gpu/particle-collision.gpu.test.ts)
  // but never with each other
  const build = (particles: boolean) => {
    const ref = new Solver();
    new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
    new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, 0.49]);
    if (particles) {
      new Particle(ref, 1, 0.2, [0.1, 0, 0.5]);
      new Particle(ref, 1, 0.2, [2, 0, -0.1]);
      new Particle(ref, 1, 0.2, [2.1, 0, -0.1]);
    }
    return ref;
  };
  const gpu = new GpuSolver3D(device, build(true));
  const rigidOnly = new GpuSolver3D(device, build(false));
  try {
    const rigidPair = (a: number, b: number) => a < gpu.bodyCount && b < gpu.bodyCount;
    for (let s = 0; s < 3; s++) {
      gpu.step();
      rigidOnly.step();
      const [pairs, contacts, plain] = await Promise.all([gpu.readPairs(), gpu.readContactList(), rigidOnly.readContactList()]);
      assert.ok(contacts.some((c) => rigidPair(c.a, c.b)), 'the box rests on the ground');
      for (let k = 0; k < pairs.length; k += 2) assert.ok(pairs[k + 1] < gpu.bodyCount, `pair ${pairs[k]}, ${pairs[k + 1]}: a particle pair`);
      assert.ok(contacts.every((c) => c.b < gpu.bodyCount), 'no particle-particle contact');
      // Each particle meets the body it is in, and the two overlapping particles pass through each other
      assert.deepEqual(contacts.filter((c) => !rigidPair(c.a, c.b)).map((c) => [c.a - gpu.particleBase, c.b]).sort(), [[0, 1], [1, 0], [2, 0]]);
      if (s === 0) assert.equal(contacts.filter((c) => rigidPair(c.a, c.b)).length, plain.length, 'the rigid pairs as without the particles');
    }
    const ps = await gpu.readParticles();

    // A ray down through the first particle hits the box under it, not the particle
    const b = gpu.buffers();
    const at = [ps[0], ps[1], ps[2]];
    const caster = new Raycaster(device);
    const [hit] = await caster.cast(b.bodies, b.hulls, b.filters, gpu.blockSlots, [{ origin: [at[0], at[1], at[2] + 0.1], direction: [0, 0, -1] }]);
    assert.ok(hit && hit.index < gpu.bodyCount, `hit ${hit?.index}`);
  } finally {
    gpu.destroy();
    rigidOnly.destroy();
  }
});

gpuTest('particles: an empty particle region leaves rigid bodies bit-identical to a rigid-only solver of the same capacity', async (device) => {
  // A pile on the ground and a jointed pair: contacts, joints and several colours
  const build = () => {
    const ref = new Solver();
    new Rigid(ref, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
    for (let i = 0; i < 12; i++) new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [(i % 4) * 0.55, Math.floor(i / 4) * 0.55, 0.25 + 0.01 * i]);
    const a = new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.5, [3, 0, 3]);
    new Joint(ref, null, a, [3, 0, 3.5], [0, 0, 0.5], Infinity, 0);
    return ref;
  };
  const plain = new GpuSolver3D(device, build(), { bodyCapacity: 1344 });
  const region = new GpuSolver3D(device, build(), { bodyCapacity: 1344, maxParticles: 64 });
  try {
    assert.deepEqual([region.particleBase, region.particleCount, region.blockSlots], [1280, 0, region.bodyCount]);
    for (let s = 0; s < 30; s++) {
      plain.step();
      region.step();
    }
    const [a, b] = await Promise.all([plain.readBodies(), region.readBodies()]);
    assert.deepEqual(new Uint32Array(b.buffer, b.byteOffset, b.length), new Uint32Array(a.buffer, a.byteOffset, a.length));
  } finally {
    plain.destroy();
    region.destroy();
  }
});
