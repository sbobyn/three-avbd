// Cosserat rods on the GPU (STE-3657, docs/RODS_DESIGN.md §8; ../src/avbd3d/gpu/wgsl-rod.ts), against the CPU
// reference's CosseratRod (../src/avbd3d/ref/rod.ts):
// - seeded single steps with fixed sequential colours (the method of bending.gpu.test.ts) on a curved rod hung from a
//   fixed body it is parented to, under gravity: particle poses and every segment's orientation;
// - f32 over a long run: hair-like strands (the §8.3 groom's segment, stiffness and mass) hung from a fixed head
//   through World.addRods, 7,200 steps (60 s) with a readback every 10 s only: finite, | |q| − 1 | small, stretch held, and
//   settled at the end;
// - a solver without rods compiles no rod code, and addRods is refused where the design says.
// Bounds were stated before measuring; measured values are printed.

import assert from 'node:assert/strict';
import { B_POS, BODY_FLOATS, J_ROD_Q, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { CosseratRod } from '../src/avbd3d/ref/rod.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

type P = [number, number, number];

/** A curved rod of `n` segments hung from a fixed box it is parented to: particles (the first pinned), hard distance rows, rod elements. */
function curvedRod(n: number, material: { stretchShear: number; bendTwist: number }) {
  const ref = new Solver();
  ref.iterations = 10;
  const anchor = new Rigid(ref, [0.02, 0.02, 0.02], 0, 0.5, [0, 1, 0]);
  const points: P[] = [];
  // A quarter helix leaving the anchor sideways, so bend and twist both act from the first step
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    points.push([0.15 * Math.sin(1.6 * t), 1 - 0.05 * t, 0.15 * (1 - Math.cos(1.6 * t))]);
  }
  const seg = (i: number) => Math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1], points[i + 1][2] - points[i][2]);
  const particles = points.map((p, i) => new Particle(ref, i === 0 ? 0 : (0.02 * (seg(i - 1) + (i < n ? seg(i) : 0))) / 2, 0.003, p));
  for (let i = 0; i < n; i++) new DistanceConstraint(ref, particles[i], particles[i + 1], [0, 0, 0], [0, 0, 0], Infinity);
  const rods = CosseratRod.chain(ref, particles, material, anchor);
  return { ref, particles, rods };
}

function seeded(device: GPUDevice, ref: Solver): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** The joint slot of reference force f: its index among the reference's table forces (here distance and rod elements). */
const slotOf = (ref: Solver, f: unknown) => ref.forces.filter((g) => g instanceof DistanceConstraint || g instanceof CosseratRod).indexOf(f as CosseratRod);

gpuTest('rod: seeded single steps match the CPU reference (poses and orientations)', async (device) => {
  // Bounds (stated before measuring): poses < 1e-5 m and orientations < 1e-4 a component (sign-aligned) on a
  // single step from a seed, at frames 0, 5 and 40, for a soft and a stiff rod.
  for (const [name, material] of [['soft', { stretchShear: 20, bendTwist: 2e-5 }], ['stiff', { stretchShear: 400, bendTwist: 2e-3 }]] as const) {
    const { ref, rods } = curvedRod(12, material);
    let frame = 0;
    let worstPose = 0;
    let worstQ = 0;
    for (const at of [0, 5, 40]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      assert.ok(gpu.rodCode, 'the rod variant from the reference');
      gpu.step();
      ref.step();
      frame++;
      const particles = await gpu.readParticles();
      let pose = 0;
      ref.bodies.forEach((b, i) => {
        if (!b.particle) return;
        const o = (gpu.gpuIndex(i) - gpu.particleBase) * BODY_FLOATS + B_POS;
        for (let k = 0; k < 3; k++) pose = Math.max(pose, Math.abs(particles[o + k] - b.positionLin[k]));
      });
      const joints = await gpu.readJoints();
      let dq = 0;
      for (const r of rods) {
        const o = slotOf(ref, r) * JOINT_FLOATS + J_ROD_Q;
        const s = joints[o] * r.q[0] + joints[o + 1] * r.q[1] + joints[o + 2] * r.q[2] + joints[o + 3] * r.q[3] >= 0 ? 1 : -1;
        for (let k = 0; k < 4; k++) dq = Math.max(dq, Math.abs(s * joints[o + k] - r.q[k]));
      }
      gpu.destroy();
      assert.ok(pose < 1e-5, `${name} frame ${at}: single-step pose diff ${pose}`);
      assert.ok(dq < 1e-4, `${name} frame ${at}: single-step orientation diff ${dq}`);
      worstPose = Math.max(worstPose, pose);
      worstQ = Math.max(worstQ, dq);
    }
    console.log(`  ${name}: worst single-step pose diff ${worstPose.toExponential(2)} m, orientation ${worstQ.toExponential(2)}`);
  }
});

gpuTest('rod: hair-like strands stay finite, unit and held over 60 s in f32 (World.addRods)', async (device) => {
  // Bounds (stated before measuring, the §8.4 M3 gate's): every position and velocity finite; | |q| − 1 | ≤ 1e-4 on
  // every frame; no segment stretched past 2%; every particle within 1 m of its start; after the 60 s hold
  // (no motion), no particle faster than 0.05 m/s.
  const strands = 8, n = 24, L = 0.3, l = L / n;
  const world = await World.create({ device, maxBodies: 4, maxParticles: strands * (n + 1), dt: 1 / 120, iterations: 10 });
  const head = world.addSphere({ radius: 0.1, position: [0, 1.6, 0], fixed: true });
  const positions: number[] = [];
  const masses: number[] = [];
  const chains: number[][] = [];
  const pairs: [number, number][] = [];
  // Ten drawn hairs a guide (the §8.3 groom at G = 2,000): 1.5e-5 kg a strand; straight out of the scalp, then down
  for (let s = 0; s < strands; s++) {
    const psi = (2 * Math.PI * s) / strands;
    const root: P = [0.1 * Math.sin(0.6) * Math.sin(psi), 1.6 + 0.1 * Math.cos(0.6), 0.1 * Math.sin(0.6) * Math.cos(psi)];
    const out: P = [Math.sin(0.6) * Math.sin(psi), Math.cos(0.6), Math.sin(0.6) * Math.cos(psi)];
    const chain: number[] = [];
    for (let i = 0; i <= n; i++) {
      // The first two segments along the normal, the rest straight down from there
      const p: P = i <= 2 ? [root[0] + out[0] * l * i * 1.4, root[1] + out[1] * l * i * 1.4, root[2] + out[2] * l * i * 1.4] : [root[0] + out[0] * l * 2.8, root[1] + out[1] * l * 2.8 - l * (i - 2), root[2] + out[2] * l * 2.8];
      chain.push(positions.length / 3);
      positions.push(...p);
      masses.push(i === 0 ? 0 : 1.5e-5 / n);
      if (i > 0) pairs.push([chain[i - 1], chain[i]]);
    }
    chains.push(chain);
  }
  const set = world.addParticles({ positions, masses, radius: 0.003 })!;
  world.addDistanceConstraints(set, pairs, { stiffness: 'hard' });
  const rods = world.addRods(set, chains, { stretchShear: 10 * 3.8, bendTwist: 10 * 3.5e-9, parent: head! });
  assert.equal(rods.count, strands * n);
  const rest = pairs.map(([a, b]) => Math.hypot(positions[3 * b] - positions[3 * a], positions[3 * b + 1] - positions[3 * a + 1], positions[3 * b + 2] - positions[3 * a + 2]));
  let worstNorm = 0, worstStretch = 0, farthest = 0;
  for (let chunk = 0; chunk < 6; chunk++) {
    // Ten steps a frame (World.update), 120 frames: 1,200 steps
    for (let f = 0; f < 120; f++) world.update(10 / 120);
    await world.read();
    const x = set.positions, v = set.velocities;
    assert.ok(x.every(Number.isFinite) && v.every(Number.isFinite), `finite at ${(chunk + 1) * 10} s`);
    pairs.forEach(([a, b], k) => {
      const d = Math.hypot(x[3 * b] - x[3 * a], x[3 * b + 1] - x[3 * a + 1], x[3 * b + 2] - x[3 * a + 2]);
      worstStretch = Math.max(worstStretch, Math.abs(d / rest[k] - 1));
    });
    for (let i = 0; i < x.length; i++) farthest = Math.max(farthest, Math.abs(x[i] - positions[i]));
    const joints = await world.solver.readJoints();
    for (const slot of rods.slots) {
      const o = slot * JOINT_FLOATS + J_ROD_Q;
      worstNorm = Math.max(worstNorm, Math.abs(Math.hypot(joints[o], joints[o + 1], joints[o + 2], joints[o + 3]) - 1));
    }
  }
  const v = set.velocities;
  let fastest = 0;
  for (let i = 0; i < v.length; i += 3) fastest = Math.max(fastest, Math.hypot(v[i], v[i + 1], v[i + 2]));
  console.log(`  60 s: | |q| − 1 | ≤ ${worstNorm.toExponential(2)}, stretch ≤ ${(100 * worstStretch).toFixed(3)}%, farthest ${farthest.toFixed(3)} m, fastest at the end ${fastest.toExponential(2)} m/s`);
  assert.ok(worstNorm <= 1e-4, `| |q| − 1 | ${worstNorm}`);
  assert.ok(worstStretch <= 0.02, `stretch ${worstStretch}`);
  assert.ok(farthest <= 1, `moved ${farthest} m`);
  assert.ok(fastest < 0.05, `fastest ${fastest} m/s after the hold`);
  world.destroy();
});

gpuTest('rod: no rod code without rods; addRods checks its input', async (device) => {
  const plain = new Solver();
  new Particle(plain, 1, 0.01, [0, 1, 0]);
  const gpu = new GpuSolver3D(device, plain, { spatialSort: false });
  assert.equal(gpu.rodCode, false, 'a solver without rods compiles no rod code');
  gpu.destroy();
  const world = await World.create({ device, maxBodies: 4, maxParticles: 8, dt: 1 / 120, iterations: 10 });
  const set = world.addParticles({ positions: [0, 1, 0, 0, 0.9, 0, 0, 0.8, 0], radius: 0.01 })!;
  assert.equal(world.solver.rodCode, false, 'a World compiles no rod code until addRods');
  assert.throws(() => world.addRods(set, [[0]], { stretchShear: 1, bendTwist: 1 }), /two or more/);
  assert.throws(() => world.addRods(set, [[0, 1, 0]], { stretchShear: 1, bendTwist: 1 }), /repeats/);
  assert.throws(() => world.addRods(set, [[0, 1]], { stretchShear: -1, bendTwist: 1 }), /stretchShear/);
  assert.throws(() => world.addRods(set, [[0, 1]], { stretchShear: 1, bendTwist: Infinity }), /bendTwist/);
  assert.equal(world.solver.rodCode, false, 'a refused call compiles nothing');
  const rods = world.addRods(set, [[0, 1, 2]], { stretchShear: 1, bendTwist: 1e-6 });
  assert.equal(world.solver.rodCode, true);
  world.step();
  assert.equal(rods.slots.length, 2);
  rods.setEnabled(false);
  world.step();
  rods.remove();
  assert.equal(rods.holding, false);
  world.step();
  await world.read();
  assert.ok(set.positions.every(Number.isFinite));
  world.destroy();
});
