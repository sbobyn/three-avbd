// Quadratic bending on the GPU (STE-3653, D3-3 and D3-4, docs/CLOTH_DESIGN.md §8.3), against the CPU
// reference's QuadraticBending (../src/avbd3d/ref/bending.ts):
// - seeded single steps with fixed sequential colours (the method of distance.gpu.test.ts) on a
//   corner-hung triangulated sheet, soft (the penalty at the stiffness from the first step) and stiff
//   (the penalty ramping): poses, and over two steps the bending records' penalties;
// - a cantilever strip from one seed (the GPU not reseeded) against the reference: tip droop for
//   three stiffnesses, a metric envelope;
// - the GPU's own colouring with four-endpoint records: no two particles of an element share a
//   colour, and every one is coloured below the cap;
// - a World cloth with bending stepped without yielding to the event loop (so no counters readback
//   adapts the colour cap meanwhile) colours without clashes from its first step and stays finite.
// Bounds were stated before measuring; measured values are printed.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { B_POS, BODY_FLOATS, J_BEND_PENALTY, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, type Rigid } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/**
 * Triangles of an n × m grid of particles (each quad split by its (i, j)–(i+1, j+1) diagonal), hard
 * distance elements on every edge and a bending element on every interior edge at `k` (N·m).
 */
function triangulate(ref: Solver, grid: Particle[][], k: number): QuadraticBending[] {
  const tris: [Particle, Particle, Particle][] = [];
  for (let i = 0; i + 1 < grid.length; i++) {
    for (let j = 0; j + 1 < grid[i].length; j++) {
      tris.push([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1]]);
      tris.push([grid[i][j], grid[i + 1][j + 1], grid[i][j + 1]]);
    }
  }
  const ids = new Map(ref.bodies.map((b, i) => [b, i]));
  const edges = new Map<string, { a: Particle; b: Particle; opposite: Particle[] }>();
  for (const t of tris) {
    for (let e = 0; e < 3; e++) {
      const [a, b, o] = [t[e], t[(e + 1) % 3], t[(e + 2) % 3]];
      const key = [ids.get(a)!, ids.get(b)!].sort((x, y) => x - y).join(',');
      const edge = edges.get(key) ?? { a, b, opposite: [] };
      edge.opposite.push(o);
      edges.set(key, edge);
    }
  }
  const bends: QuadraticBending[] = [];
  for (const { a, b } of edges.values()) new DistanceConstraint(ref, a, b, [0, 0, 0], [0, 0, 0], Infinity);
  for (const { a, b, opposite } of edges.values()) if (opposite.length === 2) bends.push(new QuadraticBending(ref, a, b, opposite[0], opposite[1], k));
  return bends;
}

/** A reference sheet n × n at 5 cm, 0.1 kg/m², hung by its two top corners in the x–z plane, bending k. */
function hungSheet(n: number, k: number, iterations = 10) {
  const ref = new Solver();
  ref.iterations = iterations;
  const s = 0.05;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) {
    grid.push([]);
    // A slight bow out of the plane so bending acts from the first step
    for (let j = 0; j < n; j++) grid[i].push(new Particle(ref, j === 0 && (i === 0 || i === n - 1) ? 0 : 0.1 * s * s, s / 2, [i * s, 0.002 * Math.sin((Math.PI * i) / (n - 1)) * j, 1 - j * s]));
  }
  return { ref, bends: triangulate(ref, grid, k) };
}

/** A horizontal 2 × n strip at 5 cm, 4 kg/m², its first two columns pinned (a cantilever), bending k. */
function cantilever(n: number, k: number, iterations = 20) {
  const ref = new Solver();
  ref.iterations = iterations;
  const s = 0.05;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) grid.push([0, 1].map((j) => new Particle(ref, i < 2 ? 0 : 4 * s * s, s / 2, [i * s, j * s, 1])));
  return { ref, grid, bends: triangulate(ref, grid, k) };
}

function seeded(device: GPUDevice, ref: Solver, fixed = true): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  if (fixed) gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

async function particleDiff(gpu: GpuSolver3D, ref: Solver): Promise<number> {
  const particles = await gpu.readParticles();
  let d = 0;
  ref.bodies.forEach((b, i) => {
    const o = (gpu.gpuIndex(i) - gpu.particleBase) * BODY_FLOATS + B_POS;
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(particles[o + k] - b.positionLin[k]));
  });
  return d;
}

/** The joint slot of reference force f (the joint table holds the reference's table forces in order: here distance and bending elements). */
const slotOf = (ref: Solver, f: unknown) => ref.forces.filter((g) => g instanceof DistanceConstraint || g instanceof QuadraticBending).indexOf(f as Any);

gpuTest('bending: seeded single steps and two-step penalties match the CPU reference', async (device) => {
  // Bounds (stated before measuring): poses < 1e-5 m on a single step and < 2e-5 m over two (the
  // distance elements' bounds); bending penalties within 1e-3 relative (soft: exactly the stiffness).
  // Measured ≤ 3.2e-7 m, so the poses are asserted at the design's own §8.2 bound (1e-6 m a step,
  // 2e-6 over two). The first GPU version summed Σ K_l x_l over positions and missed the penalty bound
  // (1.5e-3 relative, the stiff sheet from frame 0): f32 cancelled metre-scale terms; it now sums
  // edge vectors (wgsl-bending.ts bendS), 6.5e-4 measured (docs/FINDINGS.md).
  for (const [name, k] of [['soft, 1e-4 N·m', 1e-4], ['stiff, 50 N·m (its penalty ramps from frame 0)', 50]] as const) {
    const { ref, bends } = hungSheet(8, k);
    let frame = 0;
    let worstPose = 0;
    let worstPenalty = 0;
    let ramping = false;
    for (const at of [0, 3, 15, 45]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      assert.ok(gpu.bendingCode, 'the bending variant from the reference');
      let pose = 0;
      for (let s = 0; s < 2; s++) {
        gpu.step();
        ref.step();
        frame++;
        pose = Math.max(pose, await particleDiff(gpu, ref));
        if (s === 0) assert.ok(pose < 1e-6, `${name} frame ${at}: single-step pose diff ${pose}`);
        const joints = await gpu.readJoints();
        for (const e of bends) {
          const got = joints[slotOf(ref, e) * JOINT_FLOATS + J_BEND_PENALTY];
          const rel = Math.abs(got - e.penalty) / e.penalty;
          if (k > 1 && at === 0 && s === 0) ramping ||= e.penalty < k;
          worstPenalty = Math.max(worstPenalty, rel);
          if (k < 1) assert.equal(got, Math.fround(e.penalty), `${name}: a soft element's penalty is its stiffness`);
        }
      }
      assert.ok(pose < 2e-6, `${name} frame ${at}: two-step pose diff ${pose}`);
      worstPose = Math.max(worstPose, pose);
      gpu.destroy();
    }
    assert.ok(worstPenalty < 1e-3, `${name}: penalty relative diff ${worstPenalty}`);
    if (k > 1) assert.ok(ramping, 'the stiff sheet\'s penalties are below the stiffness after its first step: the ramp is compared');
    console.log(`bending parity ${name}: pose ≤ ${worstPose.toExponential(2)} m over two steps, penalty ≤ ${worstPenalty.toExponential(2)} relative`);
  }
});

gpuTest('bending: a cantilever strip droops as the reference does, from one seed (metric envelope)', async (device) => {
  // Bound (stated before measuring): GPU tip droop within 5% or 1 mm of the reference's after 1 s
  // (60 steps) for k = 1e-4, 1e-3 and 1e-2 N·m, and the same order (stiffer droops less). A transient
  // envelope, not the static droop: at rest a stiff strip 1 m up stops short of its exact droop (f32
  // positions; 0.5627 against 0.657 mm for L 0.3 m, k 1 N·m, and nothing at 100 m), so the §8.3
  // cantilever ratios are measured at height 0 in scripts/cloth-bending.ts (docs/FINDINGS.md).
  const droops: [number, number][] = [];
  for (const k of [1e-4, 1e-3, 1e-2]) {
    const { ref, grid } = cantilever(9, k);
    const gpu = seeded(device, ref);
    for (let s = 0; s < 60; s++) {
      gpu.step();
      ref.step();
    }
    const tip = ref.bodies.indexOf(grid[8][0]);
    const particles = await gpu.readParticles();
    const gpuZ = particles[(gpu.gpuIndex(tip) - gpu.particleBase) * BODY_FLOATS + B_POS + 2];
    const [cpu, got] = [1 - grid[8][0].positionLin[2], 1 - gpuZ];
    droops.push([cpu, got]);
    assert.ok(Math.abs(got - cpu) <= Math.max(0.05 * cpu, 1e-3), `k ${k}: droop ${got} on the GPU against ${cpu}`);
    gpu.destroy();
  }
  assert.ok(droops[0][1] > droops[1][1] && droops[1][1] > droops[2][1], `GPU droop falls with stiffness: ${droops.map((d) => d[1])}`);
  console.log(`bending cantilever droop (CPU, GPU) m: ${droops.map(([c, g]) => `${c.toFixed(4)}/${g.toFixed(4)}`).join(', ')}`);
});

gpuTest('bending: the GPU colouring keeps an element\'s four particles in different colours', async (device) => {
  const { ref, bends } = hungSheet(24, 1e-3);
  const gpu = seeded(device, ref, false);
  for (let s = 0; s < 3; s++) gpu.step();
  const storage = (gpu as Any).storage;
  const staging = device.createBuffer({ size: gpu.bodyCapacity * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(storage.colorBuffer, 0, staging, 0, staging.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const color = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  const counters = await gpu.readCounters();
  const colorOf = (p: Rigid) => color[gpu.gpuIndex(ref.bodies.indexOf(p))];
  let used = 0;
  for (const e of bends) {
    const cs = e.bodies.filter((p) => p.mass > 0).map(colorOf);
    for (const c of cs) {
      assert.ok((c & 255) < (gpu as Any).colorCap, `a coloured particle (${c})`);
      used = Math.max(used, (c & 255) + 1);
    }
    assert.equal(new Set(cs.map((c) => c & 255)).size, cs.length, 'four different colours');
  }
  console.log(`bending colouring: ${bends.length} elements on ${gpu.particleCount} particles, ${used} colours, counters ${JSON.stringify(counters).slice(0, 120)}`);
  gpu.destroy();
});

gpuTest('bending: a cloth stepped without readbacks colours without clashes and stays finite', async (device) => {
  // Before appendBends raised the colour cap, a 21 × 21 sheet (hard edges, k 1e-4, two rows pinned)
  // stepped 120 frames between reads clashed from its first step (8 colours for 10) and was non-finite
  // by frame 120; read every frame, the cap adapted in time and it stayed finite (docs/FINDINGS.md).
  const n = 21;
  const world = await World.create({ device, maxBodies: 4, maxParticles: n * n, dt: 1 / 60, iterations: 20 });
  const horizontal = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
  const pins = Array.from({ length: 2 * n }, (_, v) => v);
  const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, n - 1, n - 1), { matrix: horizontal, stretch: 'hard', density: 0.1, pins, bending: 1e-4 })!;
  world.step();
  const first = await world.solver.readCounters();
  assert.equal(first.clashes, 0, `first step: ${JSON.stringify(first)}`);
  for (let f = 1; f < 120; f++) world.update(1 / 60);
  await world.read();
  assert.ok(cloth.set.positions.every(Number.isFinite) && cloth.set.velocities.every(Number.isFinite), 'finite after 120 frames without a readback');
  const counters = await world.solver.readCounters();
  assert.equal(counters.clashes, 0);
  console.log(`bending colour cap: first step ${first.colors} colours, 0 clashes; after 120 frames ${counters.colors} colours`);
  world.destroy();
});
