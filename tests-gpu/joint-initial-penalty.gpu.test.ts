// Joints placed with an initial penalty (STE-3664, 2026-12-04; WorldOptions.joints.initialPenalty,
// JointSpec.initialPenalty, the reference Joint's `initialPenalty`), headless on Dawn.
// - A seeded single step against the CPU reference: heavy boxes hanging sideways from a fixed one on ball
//   and fixed joints made at rest (no contacts), each joint with its own initial penalty, seeded from the
//   reference and stepped once at its exact rules. Bounds stated first: poses within 1e-5 (the seeded parity
//   test's), pull-row penalties within 1e-3 relative; and the reference's own step differs by more than 1e-4
//   from the same scene without the penalties, so the comparison sees them. |λ_lin| was first bounded at
//   1e-3 relative, which a 2.36 N force on a stiff row missed by 5.4e-3 N: λ is k·C, so an f32 pose
//   difference ε moves it by k·ε; the bound is 1e-3 relative plus k·1e-6 (k the row's penalty).
// - A wall hanging on joints, built here (the collapse building's load path, docs/FINDINGS.md 2026-12-04, STE-3664,
//   without its file): two columns standing on the ground and between them three courses, the bottom one on the
//   ground, each joined to both columns and to the course below by ball joints that break on their pull. Jointed pairs do not collide, so the
//   upper courses hang on the joints. Unbreakable, at 10 iterations, the largest joint force in the first second was
//   8,395 N from the default start and 4,735 N from 3e4 (8,890 and 5,022 at 6 iterations; 7,659 and 4,303 at 20).
//   The bound, stated from those runs before this test was: joints break at 6,500 N; at 10 iterations from the
//   default start at least one breaks; from 3e4, at 6, 10 and 20 iterations, none breaks and no course drops 3 cm.
//   The collapse building itself is checked by `scripts/collapse-bench.ts --assert-standing`, outside the gate
//   (its file is another repo's).

import assert from 'node:assert/strict';
import { BODY_FLOATS, J_LAM_LIN, J_PEN_LIN, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, type Joint as WorldJoint, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** A fixed box and `n` boxes hanging off it sideways, 1 m apart, joined by ball or fixed joints at rest; masses (10 to 1,000 kg) and initial penalties (1e4 to 1e5) from the seed. */
function hanging(seed: number, n: number, withPenalty: boolean): { ref: Solver; joints: Joint[] } {
  let s = seed;
  const rand = () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const ref = new Solver();
  let prev = new Rigid(ref, [0.4, 0.4, 0.4], 0, 0.5, [0, 0, 5]);
  const joints: Joint[] = [];
  for (let i = 1; i <= n; i++) {
    const body = new Rigid(ref, [0.4, 0.4, 0.4], 10 ** (1 + 2 * rand()) / 0.064, 0.5, [i, 0, 5]);
    const penalty = withPenalty ? 10 ** (4 + rand()) : 0;
    joints.push(new Joint(ref, prev, body, [0.5, 0, 0], [-0.5, 0, 0], Infinity, rand() < 0.5 ? 0 : Infinity, Infinity, penalty));
    prev = body;
  }
  return { ref, joints };
}

gpuTest('initialPenalty: a seeded single step matches the CPU reference', async (device) => {
  for (const seed of [1, 2, 3, 4, 5]) {
    const { ref, joints } = hanging(seed, 4, true);
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
    for (const flag of ['matchNearest', 'faceBias', 'reuseContacts', 'startAtRest', 'massPenalty'] as const) gpu.params[flag] = false;
    gpu.seedFrom(ref);
    gpu.fixedColors = gpu.sequentialColors();
    gpu.step();
    ref.step();
    const [bodies, records] = [await gpu.readBodies(), await gpu.readJoints()];
    let d = 0;
    ref.bodies.forEach((body, i) => {
      for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
      for (let k = 0; k < 4; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
    });
    assert.ok(d < 1e-5, `seed ${seed}: pose diff ${d}`);
    joints.forEach((j, k) => {
      const o = k * JOINT_FLOATS;
      for (let r = 0; r < 3; r++) {
        assert.ok(Math.abs(records[o + J_PEN_LIN + r] - j.penaltyLin[r]) <= 1e-3 * j.penaltyLin[r], `seed ${seed} joint ${k}: penalty ${records[o + J_PEN_LIN + r]} vs ${j.penaltyLin[r]}`);
      }
      const lam = Math.hypot(records[o + J_LAM_LIN], records[o + J_LAM_LIN + 1], records[o + J_LAM_LIN + 2]);
      const lamRef = Math.hypot(j.lambdaLin[0], j.lambdaLin[1], j.lambdaLin[2]);
      const stiff = Math.max(...j.penaltyLin);
      assert.ok(Math.abs(lam - lamRef) <= 1e-3 * Math.max(1, lamRef) + stiff * 1e-6, `seed ${seed} joint ${k}: |λ_lin| ${lam} vs ${lamRef} (penalty ${stiff})`);
    });
    // The penalties change the step: the same scene without them ends elsewhere
    const plain = hanging(seed, 4, false).ref;
    plain.step();
    let moved = 0;
    ref.bodies.forEach((body, i) => {
      for (let k = 0; k < 3; k++) moved = Math.max(moved, Math.abs(body.positionLin[k] - plain.bodies[i].positionLin[k]));
    });
    assert.ok(moved > 1e-4, `seed ${seed}: with and without the penalties ${moved} apart`);
    console.log(`seed ${seed}: GPU against the reference ${d.toExponential(2)}; with and without the penalties ${moved.toExponential(2)} m apart`);
    gpu.destroy();
  }
});

const BREAK = 6500;

/** The hanging wall's first second at `iterations`, with `initialPenalty` (or none): joints broken and the largest course drop (m). */
async function hangingWall(gpu: GPUDevice, iterations: number, initialPenalty?: number) {
  const world = await World.create({ device: gpu, maxBodies: 8, gravity: [0, 0, -9.81], iterations, ...(initialPenalty ? { joints: { initialPenalty } } : {}) });
  try {
    world.dt = 1 / 60;
    world.addBox({ size: [8, 4, 1], position: [0, 0, -0.5], fixed: true });
    const courses = 3, H = courses;
    const cm = 2400 * 0.45 * 0.45 * H, m = 2400 * 2 * 0.3;
    const column = (x: number) => world.addBox({ size: [0.45, 0.45, H], position: [x, 0, H / 2], friction: 0.8, massProperties: { mass: cm, moments: [cm * (0.45 ** 2 + H * H) / 12, cm * (0.45 ** 2 + H * H) / 12, cm * 2 * 0.45 ** 2 / 12] } })!;
    const left = column(-1.225), right = column(1.225);
    const blocks: Body[] = [];
    const joints: WorldJoint[] = [];
    for (let k = 0; k < courses; k++) {
      const block = world.addBox({ size: [2, 0.3, 1], position: [0, 0, 0.5 + k], friction: 0.8, massProperties: { mass: m, moments: [m * (0.09 + 1) / 12, m * (4 + 1) / 12, m * (4 + 0.09) / 12] } })!;
      for (const z of [-0.3, 0.3]) {
        joints.push(world.addJoint(left, block, { type: 'ball', anchorA: [0.225, 0, 0.5 + k + z - H / 2], anchorB: [-1, 0, z], breakForce: BREAK, breakOnPull: true }));
        joints.push(world.addJoint(block, right, { type: 'ball', anchorA: [1, 0, z], anchorB: [-0.225, 0, 0.5 + k + z - H / 2], breakForce: BREAK, breakOnPull: true }));
      }
      if (k > 0) for (const x of [-0.6, 0.6]) joints.push(world.addJoint(blocks[k - 1], block, { type: 'ball', anchorA: [x, 0, 0.5], anchorB: [x, 0, -0.5], breakForce: BREAK, breakOnPull: true }));
      blocks.push(block);
    }
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    const broken = joints.filter((j) => j.broken).length;
    const drop = Math.max(...blocks.map((b, k) => 0.5 + k - b.position[2]));
    console.log(`hanging wall, first second at ${iterations} iterations, initialPenalty ${initialPenalty ?? 'none'}: ${broken} of ${joints.length} joints broken, largest course drop ${(100 * drop).toFixed(2)} cm`);
    return { broken, drop };
  } finally {
    world.destroy();
  }
}

gpuTest('initialPenalty: a wall hanging on joints holds its first second from 3e4 and breaks from the default start', async (device) => {
  assert.ok((await hangingWall(device, 10)).broken > 0, 'the default start at 10 iterations');
  for (const iterations of [6, 10, 20]) {
    const { broken, drop } = await hangingWall(device, iterations, 3e4);
    assert.equal(broken, 0, `3e4 at ${iterations} iterations: joints broken`);
    assert.ok(drop < 0.03, `3e4 at ${iterations} iterations: a course dropped ${drop} m`);
  }
});
