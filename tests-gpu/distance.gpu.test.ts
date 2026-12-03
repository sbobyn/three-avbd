// The GPU distance element (docs/DEFORMABLES_DESIGN.md §3, D1-4): T_DISTANCE records in the joint
// table, against the 3D CPU reference's DistanceConstraint.
//
// - Seeded single steps with fixed sequential colours (the method of avbd3d-gpu.gpu.test.ts):
//   particle chains on finite and on hard elements, world-point elements, a rigid box hung
//   off-centre below a particle chain, and two rigid bodies joined by elements.
// - Multi-step: the hanging chain with alternating stiffness settles to its analytic extensions,
//   the hard chain keeps its lengths, and the paper's stiffness-ratio case (Fig. 2) settles where
//   the reference does.
// - Disabling an element takes effect; λ and the penalty carry across steps as the reference's.
// - The harness's GPU backend runs a version 2 spec with particles and elements.

import assert from 'node:assert/strict';
import { B_POS, B_ROT, BODY_FLOATS, J_DIST_C0, J_DIST_LAMBDA, J_DIST_PENALTY, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { length, sub3, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { avbdGpu3D, avbdReference3D } from '../src/harness/backend.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';
import { gpuTest } from './device.ts';

/** A chain of particles hanging from a static one at `top`, unit rest lengths, element i of stiffness[i] (null: hard). */
function particleChain(ref: Solver, masses: number[], stiffness: (number | null)[], top = [0, 0, 10], slant = 0): DistanceConstraint[] {
  let prev = new Particle(ref, 0, 0.1, top);
  return masses.map((m, i) => {
    const p = new Particle(ref, m, 0.1, [top[0] + slant * (i + 1), top[1], top[2] - 1 - i]);
    const e = new DistanceConstraint(ref, prev, p, [0, 0, 0], [0, 0, 0], stiffness[i], 1);
    prev = p;
    return e;
  });
}

/** Current distance between an element's anchors in the reference. */
function span(e: DistanceConstraint): number {
  const a = e.bodyA ? transform(vec3(), e.bodyA.positionLin, e.bodyA.positionAng, e.rA) : e.rA;
  return length(sub3(vec3(), a, transform(vec3(), e.bodyB.positionLin, e.bodyB.positionAng, e.rB)));
}

/** Scenes for seeded parity; each returns its reference. */
const SCENES: Record<string, () => Solver> = {
  // Six particles on ramped elements, alternately 1e3 and 1e4, swinging from a slant
  'finite chain': () => {
    const ref = new Solver();
    particleChain(ref, [1, 1, 0.5, 1, 1, 2], [1e3, 1e4, 1e3, 1e4, 1e3, 1e4], [0, 0, 10], 0.2);
    return ref;
  },
  // Five particles on hard elements, released horizontally (the reference test's chain)
  'hard chain': () => {
    const ref = new Solver();
    ref.iterations = 5;
    let prev = new Particle(ref, 0, 0.1, [0, 0, 10]);
    for (let i = 0; i < 5; i++) {
      const p = new Particle(ref, 1, 0.1, [i + 1, 0, 10]);
      new DistanceConstraint(ref, prev, p, [0, 0, 0], [0, 0, 0], null, 1);
      prev = p;
    }
    return ref;
  },
  // A particle swinging on a hard element from a world point, one below it on a ramped element
  // from another world point and on a hard one from the first, its rest the distance at the start
  'world point': () => {
    const ref = new Solver();
    const p = new Particle(ref, 1, 0.1, [0.6, 0, 5], [0, 1.5, 0]);
    new DistanceConstraint(ref, null, p, [0, 0, 5.8], [0, 0, 0], null, 1);
    const q = new Particle(ref, 0.3, 0.1, [0.9, 0.2, 4.2]);
    new DistanceConstraint(ref, null, q, [2, 0, 5], [0, 0, 0], 800);
    new DistanceConstraint(ref, p, q, [0, 0, 0], [0, 0, 0], null);
    return ref;
  },
  // A 2 kg cube hung by a top edge (anchor (0.5, 0, 0.5)) below two particles: it turns under the rope
  'box under chain': () => {
    const ref = new Solver();
    const top = new Particle(ref, 0, 0.1, [0, 0, 10]);
    const p1 = new Particle(ref, 0.5, 0.1, [0, 0, 9]);
    const p2 = new Particle(ref, 0.5, 0.1, [0, 0, 8]);
    const box = new Rigid(ref, [1, 1, 1], 2, 0.5, [-0.5, 0, 6.5]);
    new DistanceConstraint(ref, top, p1, [0, 0, 0], [0, 0, 0], 1000, 1);
    new DistanceConstraint(ref, p1, p2, [0, 0, 0], [0, 0, 0], null, 1);
    new DistanceConstraint(ref, p2, box, [0, 0, 0], [0.5, 0, 0.5], 1000, 1);
    return ref;
  },
  // A box on a hard element from a static one, a second box on a ramped element off the first's corner
  'two rigid': () => {
    const ref = new Solver();
    const top = new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 10]);
    const a = new Rigid(ref, [1, 0.6, 0.8], 2, 0.5, [0.3, 0, 8], [0.5, 0, 0]);
    a.velocityAng.set([0, 0.4, 0]);
    const b = new Rigid(ref, [0.6, 0.6, 0.6], 1, 0.5, [1.2, 0.3, 6]);
    new DistanceConstraint(ref, top, a, [0, 0, -0.5], [0, 0.1, 0.4], null, 1);
    new DistanceConstraint(ref, a, b, [0.5, -0.3, -0.4], [0, 0.3, 0.3], 2000, 1.2);
    return ref;
  },
};

/** A solver seeded from `ref` with the reference's exact rules and Gauss-Seidel order. */
function seeded(device: GPUDevice, ref: Solver): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  referenceRules(gpu);
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

function referenceRules(gpu: GpuSolver3D): void {
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
}

/** Every block's position (and rigid rotation) as the GPU holds it, in the reference's body order. */
async function poses(gpu: GpuSolver3D, ref: Solver): Promise<number[][]> {
  const [bodies, particles] = await Promise.all([gpu.readBodies(), gpu.readParticles()]);
  return ref.bodies.map((b, i) => {
    const slot = gpu.gpuIndex(i);
    if (b.particle) {
      const o = (slot - gpu.particleBase) * BODY_FLOATS + B_POS;
      return [...particles.subarray(o, o + 3)];
    }
    const o = slot * BODY_FLOATS;
    return [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
  });
}

/** Largest position difference of every block (and rotation difference of rigid ones) from the reference. */
async function poseDiff(gpu: GpuSolver3D, ref: Solver): Promise<{ rigid: number; particle: number }> {
  const got = await poses(gpu, ref);
  let rigid = 0;
  let particle = 0;
  ref.bodies.forEach((b, i) => {
    const want = [...b.positionLin, ...(b.particle ? [] : b.positionAng)];
    const d = Math.max(...want.map((v, k) => Math.abs(got[i][k] - v)));
    if (b.particle) particle = Math.max(particle, d);
    else rigid = Math.max(rigid, d);
  });
  return { rigid, particle };
}

/** Each distance element's slot in the joint table: the reference's joints, springs and elements in creation order. */
const slots = (ref: Solver, elements: DistanceConstraint[]): number[] => {
  const table = ref.forces.filter((f) => !(f.constructor.name === 'IgnoreCollision' || f.constructor.name === 'Manifold'));
  return elements.map((e) => table.indexOf(e));
};

gpuTest('distance: seeded single step matches the CPU reference (particle chains, world points, rigid endpoints)', async (device) => {
  for (const [name, build] of Object.entries(SCENES)) {
    const ref = build();
    let frame = 0;
    let worst = { rigid: 0, particle: 0 };
    for (const at of [1, 30, 90]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      gpu.step();
      ref.step();
      frame++;
      const d = await poseDiff(gpu, ref);
      worst = { rigid: Math.max(worst.rigid, d.rigid), particle: Math.max(worst.particle, d.particle) };
      // f32 on the GPU against f64 in the reference: a few ulps of the positions (|x| < 11).
      // Measured: at most 8.4e-7 on particles and 8.6e-7 on rigid bodies; with the geometric
      // stiffness taken out of the shaders, 'two rigid' fails and 'hard chain' triples
      assert.ok(d.particle < 1e-5, `${name} frame ${at}: particle diff ${d.particle}`);
      assert.ok(d.rigid < 1e-5, `${name} frame ${at}: rigid diff ${d.rigid}`);
      gpu.destroy();
    }
    console.log(`${name}: rigid ${worst.rigid.toExponential(2)} particle ${worst.particle.toExponential(2)}`);
  }
});

gpuTest('distance: λ and the penalty carry across steps as the reference\'s, and the records hold them', async (device) => {
  // Two consecutive GPU steps from one seed, against two reference steps: the warm start (Eq. 19)
  // and the dual update (Eqs. 11, 12, 16) of every element, hard and ramped, particle and rigid
  for (const name of ['finite chain', 'hard chain', 'box under chain', 'two rigid']) {
    const ref = SCENES[name]();
    for (let f = 0; f < 40; f++) ref.step();
    const elements = ref.forces.filter((f): f is DistanceConstraint => f instanceof DistanceConstraint);
    const at = slots(ref, elements);
    const gpu = seeded(device, ref);
    for (let s = 0; s < 2; s++) {
      gpu.step();
      ref.step();
      const d = await poseDiff(gpu, ref);
      const joints = await gpu.readJoints();
      let lambda = 0;
      let penalty = 0;
      let c0 = 0;
      elements.forEach((e, i) => {
        const o = at[i] * JOINT_FLOATS;
        // λ relative to the larger of it and 1 N, the penalty to itself. Measured: poses 1.4e-6,
      // λ 2.4e-4, penalty 2.3e-5, C0 8.7e-7 m
        lambda = Math.max(lambda, Math.abs(joints[o + J_DIST_LAMBDA] - e.lambda) / Math.max(1, Math.abs(e.lambda)));
        penalty = Math.max(penalty, Math.abs(joints[o + J_DIST_PENALTY] - e.penalty) / e.penalty);
        c0 = Math.max(c0, Math.abs(joints[o + J_DIST_C0] - e.C0));
      });
      console.log(`${name} step ${s + 1}: pose ${Math.max(d.rigid, d.particle).toExponential(2)}, λ ${lambda.toExponential(2)}, penalty ${penalty.toExponential(2)}, C0 ${c0.toExponential(2)} (relative, relative, m)`);
      assert.ok(Math.max(d.rigid, d.particle) < 2e-5, `${name} step ${s + 1}: pose diff`);
      assert.ok(lambda < 2e-3, `${name} step ${s + 1}: λ ${lambda}`);
      assert.ok(penalty < 1e-4, `${name} step ${s + 1}: penalty ${penalty}`);
      assert.ok(c0 < 1e-5, `${name} step ${s + 1}: C0 ${c0}`);
    }
    gpu.destroy();
  }
});

gpuTest('distance: disabling an element takes effect at once and matches the reference\'s stiffness 0', async (device) => {
  // The finite chain mid-swing: cut the third element (the particles below it fall free) and
  // release the fifth's slot; the reference sets both stiffnesses to 0
  const ref = SCENES['finite chain']();
  for (let f = 0; f < 30; f++) ref.step();
  const elements = ref.forces.filter((f): f is DistanceConstraint => f instanceof DistanceConstraint);
  const [cut, released] = slots(ref, [elements[2], elements[4]]);
  const kept = seeded(device, ref);
  const gpu = seeded(device, ref);
  gpu.disableConstraint(cut);
  gpu.releaseJoints([released]);
  elements[2].stiffness = 0;
  elements[4].stiffness = 0;
  gpu.step();
  kept.step();
  ref.step();
  const d = await poseDiff(gpu, ref);
  console.log(`disabled: rigid ${d.rigid.toExponential(2)} particle ${d.particle.toExponential(2)}`);
  assert.ok(d.particle < 1e-5, `particle diff ${d.particle}`);
  // ...and it made a difference: the particle under the cut is not where the intact chain puts it
  const [a, b] = await Promise.all([poses(gpu, ref), poses(kept, ref)]);
  assert.ok(Math.abs(a[4][2] - b[4][2]) > 1e-3, `the cut changed the step (${a[4][2]} vs ${b[4][2]})`);
  // Free fall below the cut: the particles move apart from the one above (measured: 1.4e-4 m from
  // the reference 30 steps on, the swing above in its own colour order)
  for (let s = 0; s < 30; s++) {
    gpu.step();
    ref.step();
  }
  const after = await poseDiff(gpu, ref);
  console.log(`disabled, 30 steps on: particle ${after.particle.toExponential(2)}`);
  assert.ok(after.particle < 1e-3, `30 steps on: ${after.particle}`);
  assert.ok(span(elements[2]) > 1.5, `the cut element is stretched past its rest (${span(elements[2])})`);
  gpu.destroy();
  kept.destroy();
});

gpuTest('distance: a hanging chain of alternating stiffness settles to its analytic extensions', async (device) => {
  // The reference test's chain (tests/avbd3d-particles.test.ts): six unit particles, stiffness
  // alternately 1e3 / 1e4, 10 iterations, 20 s from unstretched. The reference is within 6.8e-6
  // (relative) of analytic; f32 positions between z = 3 and 10 hold 2.4e-7 to 9.5e-7 m, so the
  // stiff elements' extensions (1e-3 to 4e-3 m) cannot be read to better than a few 1e-4 of
  // themselves. Measured: 1.5e-4.
  const ref = new Solver();
  ref.iterations = 10;
  const k = [1e3, 1e4, 1e3, 1e4, 1e3, 1e4];
  const masses = [1, 1, 1, 1, 1, 1];
  const elements = particleChain(ref, masses, k);
  const gpu = new GpuSolver3D(device, ref);
  referenceRules(gpu);
  for (let f = 0; f < 1200; f++) {
    gpu.step();
    ref.step();
  }
  const ps = await gpu.readParticles();
  assert.ok(ps.every(Number.isFinite), 'finite');
  const pos = (i: number) => [ps[i * BODY_FLOATS], ps[i * BODY_FLOATS + 1], ps[i * BODY_FLOATS + 2]];
  let worst = 0;
  let refWorst = 0;
  elements.forEach((e, i) => {
    const below = masses.slice(i).reduce((a, m) => a + m, 0);
    const expected = (10 * below) / k[i];
    const [a, b] = [pos(i), pos(i + 1)];
    const ext = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) - 1;
    worst = Math.max(worst, Math.abs(ext - expected) / expected);
    refWorst = Math.max(refWorst, Math.abs(span(e) - 1 - expected) / expected);
  });
  console.log(`alternating chain: GPU extensions within ${worst.toExponential(2)} (relative) of analytic, the reference within ${refWorst.toExponential(2)}`);
  assert.ok(worst < 5e-4, `GPU extension error ${worst}`);
  gpu.destroy();
});

gpuTest('distance: a hard particle chain released horizontally keeps its lengths at 5 iterations', async (device) => {
  // The reference test's bounds: largest |length - 1| below 0.035, below 0.006 in the last 5 s
  // (reference measured 2.35e-2 and 4.48e-3). Those depend on the Gauss-Seidel order: the reference
  // with its bodies in reverse order measures 2.53e-2 and 2.53e-2. In the reference's order
  // (sequential colours) the GPU meets them (measured 2.35e-2, 4.48e-3); in its own colours (the
  // chain's two) it measured 2.25e-2 and 1.02e-2, between the two orders of the reference.
  for (const sequential of [true, false]) {
    const ref = SCENES['hard chain']();
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
    referenceRules(gpu);
    if (sequential) gpu.fixedColors = gpu.sequentialColors();
    let worst = 0;
    let late = 0;
    for (let f = 0; f < 600; f++) {
      gpu.step();
      const ps = await gpu.readParticles();
      assert.ok(ps.every(Number.isFinite), `finite at step ${f}`);
      for (let i = 0; i < 5; i++) {
        const a = i * BODY_FLOATS;
        const b = (i + 1) * BODY_FLOATS;
        const err = Math.abs(Math.hypot(ps[a] - ps[b], ps[a + 1] - ps[b + 1], ps[a + 2] - ps[b + 2]) - 1);
        worst = Math.max(worst, err);
        if (f >= 300) late = Math.max(late, err);
      }
    }
    const what = sequential ? 'reference order' : 'GPU colours';
    console.log(`hard chain, ${what}: largest length error ${worst.toExponential(2)}, ${late.toExponential(2)} in the last 5 s`);
    assert.ok(worst < 0.035, `${what}: largest length error ${worst}`);
    assert.ok(late < (sequential ? 0.006 : 0.015), `${what}: largest length error in the last 5 s ${late}`);
    gpu.destroy();
  }
});

gpuTest('distance: stiffness ratio 10,000 (paper Fig. 2) settles where the reference does, at 5 iterations', async (device) => {
  // tests/avbd3d-particles.test.ts: three unit cubes, top fixed, k = 100 above 1e6; mean extension
  // over the last second of 20 s. Reference: soft 0.20006 (analytic 0.2), stiff 4.69e-4 (analytic
  // 1e-5: the stiff penalty settles near 2.2e4, DEFORMABLES_DESIGN §3.3 note). Measured, GPU in its
  // own colours: soft 0.200042, stiff 4.711e-4 (0.4% from the reference's).
  const build = () => {
    const s = new Solver();
    s.iterations = 5;
    const top = new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 10]);
    const mid = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 8]);
    const bottom = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 6]);
    const soft = new DistanceConstraint(s, top, mid, [0, 0, -0.5], [0, 0, 0.5], 100, 1);
    const stiff = new DistanceConstraint(s, mid, bottom, [0, 0, -0.5], [0, 0, 0.5], 1e6, 1);
    return { s, soft, stiff };
  };
  const { s: ref, soft, stiff } = build();
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  referenceRules(gpu);
  let refSoft = 0;
  let refStiff = 0;
  let gpuSoft = 0;
  let gpuStiff = 0;
  // Each element's span on the GPU: the box faces it joins are at ±0.5 along the boxes' z
  const faces = (b: Float32Array, upper: number, lower: number) => {
    const at = (i: number, z: number) => transform(vec3(), b.subarray(i * BODY_FLOATS, i * BODY_FLOATS + 3), b.subarray(i * BODY_FLOATS + 4, i * BODY_FLOATS + 8), [0, 0, z]);
    return length(sub3(vec3(), at(upper, -0.5), at(lower, 0.5))) - 1;
  };
  for (let f = 0; f < 1200; f++) {
    gpu.step();
    ref.step();
    if (f < 1140) continue;
    const b = await gpu.readBodies();
    gpuSoft += faces(b, gpu.gpuIndex(0), gpu.gpuIndex(1)) / 60;
    gpuStiff += faces(b, gpu.gpuIndex(1), gpu.gpuIndex(2)) / 60;
    refSoft += (span(soft) - 1) / 60;
    refStiff += (span(stiff) - 1) / 60;
  }
  console.log(`Fig. 2 ratio 1e4: GPU soft ${gpuSoft.toFixed(6)} stiff ${gpuStiff.toExponential(3)}; reference soft ${refSoft.toFixed(6)} stiff ${refStiff.toExponential(3)}`);
  assert.ok(Math.abs(gpuSoft - 0.2) < 0.002, `soft extension ${gpuSoft}, analytic 0.2`);
  assert.ok(Math.abs(gpuSoft - refSoft) < 1e-4, `soft: GPU ${gpuSoft}, reference ${refSoft}`);
  assert.ok(Math.abs(gpuStiff - refStiff) < 0.02 * refStiff, `stiff: GPU ${gpuStiff}, reference ${refStiff}`);
  gpu.destroy();
});

/**
 * A version 2 spec, snapshotted from the reference classes: a particle chain on ramped and hard
 * elements from a static particle, a box hung off it by a top edge, and a particle pinned under a
 * static beam by an attachment (a ball joint) and held from a world point by a hard element.
 */
function elementSpec(): SceneSpec3D {
  const s = new Solver();
  const beam = new Rigid(s, [4, 1, 0.2], 0, 0.5, [2, 0, 10]);
  const box = new Rigid(s, [1, 1, 1], 2, 0.5, [-0.5, 0, 6.5]);
  const top = new Particle(s, 0, 0.1, [0, 0, 10]);
  const p1 = new Particle(s, 0.5, 0.1, [0, 0, 9], [0.3, 0, 0]);
  const p2 = new Particle(s, 0.5, 0.1, [0, 0, 8], [0, 0.2, 0]);
  const pinned = new Particle(s, 0.3, 0.1, [3, 0.2, 9.9]);
  new DistanceConstraint(s, top, p1, [0, 0, 0], [0, 0, 0], 1000, 1);
  new DistanceConstraint(s, p1, p2, [0, 0, 0], [0, 0, 0], null, 1);
  new DistanceConstraint(s, p2, box, [0, 0, 0], [0.5, 0, 0.5], 1000, 1);
  new Joint(s, beam, pinned, [1, 0, -0.1], [0, 0, 0], 1e5, 0);
  new DistanceConstraint(s, null, pinned, [4, 0, 9], [0, 0, 0], null);
  const spec = specFromSolver3D(s, 'distance elements');
  assert.deepEqual(spec.elements!.map((e) => e.type), ['distance', 'distance', 'distance', 'attachment', 'distance']);
  return spec;
}

gpuTest('harness: the GPU backend runs a version 2 spec with particles and distance elements as the reference backend does', async (device) => {
  const settings = { dt: 1 / 60, iterations: 10 };
  const spec = elementSpec();
  const gpu = await avbdGpu3D.create(spec, { ...settings, startAtRest: false }, { device });
  const ref = await avbdReference3D.create(spec, settings);
  try {
    assert.equal(gpu.bodyCount, 6);
    assert.equal(gpu.capabilities.commands, undefined, 'no commands with particles');
    // One step from the spec's state: the GPU colours in its own order, the reference body by
    // body. Measured: 6.2e-7 after one step, 1.6e-4 m after 61
    gpu.step();
    ref.step();
    await gpu.complete();
    const [a, b] = await Promise.all([gpu.snapshot(), ref.snapshot()]);
    assert.equal(a.length, 6 * 13);
    assert.equal(b.length, 6 * 13);
    let pos = 0;
    for (let i = 0; i < 6; i++) for (let k = 0; k < 7; k++) pos = Math.max(pos, Math.abs(a[i * 13 + k] - b[i * 13 + k]));
    console.log(`harness, one step: largest pose difference ${pos.toExponential(2)}`);
    assert.ok(pos < 1e-5, `pose diff ${pos}`);
    for (let s = 0; s < 60; s++) {
      gpu.step();
      ref.step();
    }
    const [c, d] = await Promise.all([gpu.snapshot(), ref.snapshot()]);
    assert.ok(c.every(Number.isFinite));
    let late = 0;
    for (let i = 0; i < 6; i++) for (let k = 0; k < 3; k++) late = Math.max(late, Math.abs(c[i * 13 + k] - d[i * 13 + k]));
    console.log(`harness, 61 steps: largest position difference ${late.toExponential(2)}`);
    assert.ok(late < 2e-3, `position diff after 61 steps ${late}`);
  } finally {
    gpu.dispose();
    ref.dispose();
  }
  // Content the GPU does not have yet is still refused
  await assert.rejects(avbdGpu3D.create({ ...spec, targets: [{ name: 'hand', position: [0, 0, 0], rotation: [0, 0, 0, 1] }] }, settings, { device }), /materials and targets are not supported/);
  await assert.rejects(avbdGpu3D.create({ ...spec, materials: [{ name: 'cloth', params: { stretch: 1 } }] }, settings, { device }), /materials and targets are not supported/);
});
