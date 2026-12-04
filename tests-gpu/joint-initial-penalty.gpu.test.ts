// Joints placed with an initial penalty (STE-3664, 2026-12-04; WorldOptions.joints.initialPenalty,
// JointSpec.initialPenalty, the reference Joint's `initialPenalty`), headless on Dawn.
// - A seeded single step against the CPU reference: heavy boxes hanging sideways from a fixed one on ball
//   and fixed joints made at rest (no contacts), each joint with its own initial penalty, seeded from the
//   reference and stepped once at its exact rules. Bounds stated first: poses within 1e-5 (the seeded parity
//   test's), pull-row penalties within 1e-3 relative; and the reference's own step differs by more than 1e-4
//   from the same scene without the penalties, so the comparison sees them. |λ_lin| was first bounded at
//   1e-3 relative, which a 2.36 N force on a stiff row missed by 5.4e-3 N: λ is k·C, so an f32 pose
//   difference ε moves it by k·ε; the bound is 1e-3 relative plus k·1e-6 (k the row's penalty).
// - The three-destruction collapse building (its bench/collapse-building.json, read from the path in
//   COLLAPSE_BUILDING: the file is theirs and is not copied here; without it this test is skipped and says
//   so), made as scripts/collapse-bench.ts makes it, its first second (before the first impulse): at 10
//   iterations 66 joints break without the option (docs/FINDINGS.md 2026-12-04, STE-3664); with 3e4 none
//   break and no body drops 0.5 m at 10 and at 20 iterations; at 6 iterations 3e4 is not enough (the solve
//   diverges there: FINDINGS), and 1e5 holds it.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { BODY_FLOATS, J_LAM_LIN, J_PEN_LIN, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import type { HullShape } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, World } from '../src/lib/index.ts';
import { sceneWorldOptions } from '../src/scene/world3d.ts';
import { type SceneSpec3D, validateSceneSpec } from '../src/scene/spec.ts';
import { device, gpuTest, skip } from './device.ts';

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

const BUILDING = process.env.COLLAPSE_BUILDING;

/** The collapse building's first second at `iterations`, with `initialPenalty` (or none): joints broken and bodies down 0.5 m or more. */
async function firstSecond(gpu: GPUDevice, spec: SceneSpec3D, dt: number, iterations: number, initialPenalty?: number) {
  const world = await World.create({ device: gpu, ...sceneWorldOptions(spec), requireHulls: true, iterations, ...(initialPenalty ? { joints: { initialPenalty } } : {}) });
  try {
    world.dt = dt;
    const shapes = spec.hulls.map((h): HullShape => ({
      vertices: Float32Array.from(h.vertices),
      faces: h.faces.map((f) => ({ normal: [...f.normal], d: f.d, verts: [...f.verts] })),
      edges: h.edges.map((e) => [...e]),
      volume: h.volume, moments: [...h.moments], size: [...h.size], radius: h.radius, center: [0, 0, 0], rotation: [0, 0, 0, 1],
    }));
    const bodies = spec.bodies.map((b): Body => {
      const options = { position: b.position, rotation: b.rotation, velocity: b.velocity, angularVelocity: b.angularVelocity, friction: b.friction, ...(b.mass > 0 ? { massProperties: { mass: b.mass, moments: b.inertia } } : { fixed: true }) };
      return (b.shape === 'hull' ? world.addHull({ ...options, shape: shapes[b.hull!] }) : world.addBox({ ...options, size: b.size }))!;
    });
    const joints = spec.constraints.map((c) => {
      if (c.type !== 'joint' || c.a === null) throw new Error('only joints between bodies');
      return world.addJoint(bodies[c.a], bodies[c.b], { type: 'ball', anchorA: c.anchorA, anchorB: c.anchorB, ...(c.fracture !== null ? { breakForce: c.fracture } : {}), ...(c.fractureLinear ? { breakOnPull: true } : {}) });
    });
    for (let s = 0; s < Math.round(1 / dt); s++) world.step();
    await world.read();
    const broken = joints.filter((j) => j.broken).length;
    const down = bodies.filter((b, i) => spec.bodies[i].mass > 0 && spec.bodies[i].position[2] - b.position[2] >= 0.5).length;
    console.log(`collapse building, first second at ${iterations} iterations, initialPenalty ${initialPenalty ?? 'none'}: ${broken} joints broken, ${down} bodies down 0.5 m or more`);
    return { broken, down };
  } finally {
    world.destroy();
  }
}

test('initialPenalty: the collapse building stands its first second at 6, 10 and 20 iterations', { skip: skip || (!BUILDING && 'COLLAPSE_BUILDING (the path of three-destruction\'s bench/collapse-building.json) is not set') }, async () => {
  const file = JSON.parse(readFileSync(BUILDING!, 'utf8')) as SceneSpec3D & { destruction: { dt: number } };
  const { destruction, ...rest } = file;
  const spec = validateSceneSpec(rest) as SceneSpec3D;
  const gpu = device!;
  // Without it the building does not stand at 10 iterations
  const plain = await firstSecond(gpu, spec, destruction.dt, 10);
  assert.ok(plain.broken > 0 && plain.down > 0, `the default: ${JSON.stringify(plain)}`);
  for (const iterations of [10, 20]) assert.deepEqual(await firstSecond(gpu, spec, destruction.dt, iterations, 3e4), { broken: 0, down: 0 }, `3e4 at ${iterations} iterations`);
  // 6 iterations needs a stiffer start
  assert.ok((await firstSecond(gpu, spec, destruction.dt, 6, 3e4)).broken > 0, '3e4 at 6 iterations');
  assert.deepEqual(await firstSecond(gpu, spec, destruction.dt, 6, 1e5), { broken: 0, down: 0 }, '1e5 at 6 iterations');
});
