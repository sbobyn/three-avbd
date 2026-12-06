// Body-frame inertia on the GPU (STE-3696, GpuSolverOptions.bodyFrameInertia, WorldOptions.bodyFrameInertia),
// against the 3D CPU reference's Solver.bodyFrameInertia (src/avbd3d/ref/solver.ts) and analytic values.
//
// - Seeded single steps with fixed sequential colours (the method of hinge.gpu.test.ts) and short free runs:
//   a tumbling plank (the gyroscopic term), a rotated hinge pendulum, a swing-twist and hinge chain of turned
//   links, turned planks dropped on the ground, and a capsule rolling across a slope.
// - Equal moments: a World of cubes and spheres is bit-identical with the option on and off.
// - Analytic (World, y up, g 9.81, 60 Hz, 10 iterations): a capsule and a cylinder-like hull rolling down
//   10°, a turned long box on a hinge and on a ball joint (small-swing periods), torque-free spin about each
//   principal axis of a long box.
// - The direct primal (GpuSolverOptions.directPrimal) with the option is bit-identical to its indirect encoding.
// Bounds are stated before measuring and measured on the M4 Max only (docs/FINDINGS.md "Body-frame inertia").

import assert from 'node:assert/strict';
import { B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { qmul, qnormalize, quat, rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { SwingTwist, swingTwistFrame } from '../src/avbd3d/ref/swing-twist.ts';
import { convexHull } from '../src/avbd3d/shapes.ts';
import { capsuleMassProperties } from '../src/avbd3d/ref/capsule.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const yTurn = (angle: number): number[] => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];
const xTurn = (angle: number): number[] => [Math.sin(angle / 2), 0, 0, Math.cos(angle / 2)];

/** Reference scenes, built with body-frame inertia on. Gravity is along -z in the reference. */
const SCENES: Record<string, () => Solver> = {
  // A 0.2 x 0.5 x 1 plank turned and tumbling about no principal axis, no gravity: the gyroscopic term
  tumbling: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const b = new Rigid(ref, [0.2, 0.5, 1], 100, 0.5, [0, 0, 3]);
    b.positionAng.set(qnormalize(quat(), [0.3, -0.5, 0.2, 0.8]));
    b.velocityAng.set([3, -1, 2]);
    return ref;
  },
  // A 1 x 0.1 x 0.2 box hanging (local x down) from a world hinge about x, 20° out: it swings about its local z
  pendulum: () => {
    const ref = new Solver();
    const b = new Rigid(ref, [1, 0.1, 0.2], 100, 0.5, [0, 0, 0]);
    b.positionAng.set(qmul(quat(), xTurn(0.35), yTurn(Math.PI / 2)));
    const c = rotate(vec3(), b.positionAng, [-0.5, 0, 0]);
    b.positionLin.set([-c[0], -c[1], 3 - c[2]]);
    new Hinge(ref, null, b, [0, 0, 3], [-0.5, 0, 0], [1, 0, 0]);
    return ref;
  },
  // swing-twist.gpu.test.ts's chain with its links turned: a limited shoulder, a hinge elbow, a wrist
  chain: () => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.3, 0.3, 0.3], 0, 0.5, [0, 0, 6]);
    const l1 = new Rigid(ref, [0.15, 0.15, 0.8], 10, 0.5, [0, 0, 5.45]);
    l1.velocityAng.set([1.5, -1, 0]);
    const l2 = new Rigid(ref, [0.12, 0.3, 0.7], 10, 0.5, [0, 0, 4.7]);
    l2.positionAng.set(qnormalize(quat(), [0, 0, 0.4, 0.9]));
    const l3 = new Rigid(ref, [0.1, 0.25, 0.4], 10, 0.5, [0, 0, 4.2]);
    l3.velocityAng.set([0, 0, 3]);
    const s1 = new SwingTwist(ref, top, l1, [0, 0, -0.15], [0, 0, 0.4], swingTwistFrame([0, 0, -1], [1, 0, 0]));
    s1.swingY = 0.7;
    s1.swingZ = 0.4;
    s1.lower = -0.6;
    s1.upper = 0.6;
    const h = new Hinge(ref, l1, l2, [0, 0, -0.4], [0, 0, 0.35], [1, 0, 0]);
    h.lower = -1.5;
    h.upper = 0;
    const s3 = new SwingTwist(ref, l2, l3, [0, 0, -0.35], [0, 0, 0.2], swingTwistFrame([0, 0, -1]));
    s3.lower = -0.4;
    s3.upper = 0.4;
    return ref;
  },
  // Turned planks dropped on fixed ground (no cube: a box resting flat hits the face-face feature tie
  // that avbd3d-gpu.gpu.test.ts's parity test skips, with or without the option)
  planks: () => {
    const ref = new Solver();
    new Rigid(ref, [20, 20, 1], 0, 0.6, [0, 0, -0.5]);
    const turns = [[0.1, 0.2, 0.5, 0.8], [0.4, -0.1, 0.1, 0.9], [-0.2, 0.3, -0.6, 0.7]];
    turns.forEach((t, k) => {
      const b = new Rigid(ref, [0.2, 0.4, 1.2], 50, 0.6, [k * 1.6 - 1.6, 0, 1 + 0.3 * k]);
      b.positionAng.set(qnormalize(quat(), t));
    });
    return ref;
  },
  // A capsule (r 0.2, h 0.4) across a 10° slope (its axis on world x), rolling
  capsule: () => {
    const ref = new Solver();
    const th = (10 * Math.PI) / 180;
    const slope = new Rigid(ref, [6, 40, 1], 0, 0.8, [0, 0, 0]);
    slope.positionAng.set(xTurn(th));
    const n = rotate(vec3(), slope.positionAng, [0, 0, 1]);
    const off = 0.5 + 0.2 - 0.01;
    new Capsule(ref, 0.2, 0.4, 1, 0.8, [n[0] * off, n[1] * off, n[2] * off], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
    return ref;
  },
};

function scene(name: string): Solver {
  const ref = SCENES[name]();
  ref.bodyFrameInertia = true;
  return ref;
}

/** A solver seeded from `ref` with the reference's exact rules and Gauss-Seidel order. */
function seeded(device: GPUDevice, ref: Solver, bodyFrameInertia = true): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, bodyFrameInertia });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** Largest position and quaternion difference of every body from the reference. */
async function poseDiff(gpu: GpuSolver3D, ref: Solver): Promise<number> {
  const bodies = await gpu.readBodies();
  let worst = 0;
  ref.bodies.forEach((b, i) => {
    const o = gpu.gpuIndex(i) * BODY_FLOATS;
    const got = [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
    const want = [...b.positionLin, ...b.positionAng];
    worst = Math.max(worst, ...want.map((v, k) => Math.abs(got[k] - v)));
  });
  return worst;
}

gpuTest('body-frame inertia: seeded single step matches the CPU reference', async (device) => {
  for (const name of Object.keys(SCENES)) {
    const ref = scene(name);
    let frame = 0;
    let worst = 0;
    let without = 0;
    for (const at of [1, 20, 60, 120]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      // The default solver from the same seed, to show the scene exercises the option
      const plain = seeded(device, ref, false);
      gpu.step();
      plain.step();
      ref.step();
      frame++;
      const d = await poseDiff(gpu, ref);
      without = Math.max(without, await poseDiff(plain, ref));
      worst = Math.max(worst, d);
      gpu.destroy();
      plain.destroy();
    }
    console.log(`${name}: pose ${worst.toExponential(2)} (the default GPU module from the same seeds: ${without.toExponential(2)})`);
    // Bound stated before measuring: the hinge parity test's 2e-5
    assert.ok(worst < 2e-5, `${name}: pose diff ${worst}`);
  }
});

gpuTest('body-frame inertia: a short free run stays with the CPU reference', async (device) => {
  // Bound stated before measuring: 1e-3 in any position or quaternion component after 60 free steps
  for (const name of Object.keys(SCENES)) {
    const ref = scene(name);
    for (let f = 0; f < 20; f++) ref.step();
    const gpu = seeded(device, ref);
    for (let f = 0; f < 60; f++) {
      gpu.step();
      ref.step();
    }
    const d = await poseDiff(gpu, ref);
    console.log(`${name}: after 60 free steps, pose ${d.toExponential(2)}`);
    assert.ok(d < 1e-3, `${name}: pose diff ${d}`);
    gpu.destroy();
  }
});

// --- World: y up, g 9.81, 60 Hz, 10 iterations -----------------------------------------------------------

const G = 9.81;
const DEG = Math.PI / 180;
type V = ArrayLike<number>;
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const turned = (q: V, v: V): Vec3 => Array.from(rotate(vec3(), q, v)) as Vec3;
const unturned = (q: V, v: V): Vec3 => turned([-q[0], -q[1], -q[2], q[3]], v);
const axisAngle = (axis: Vec3, angle: number): Quat => [axis[0] * Math.sin(angle / 2), axis[1] * Math.sin(angle / 2), axis[2] * Math.sin(angle / 2), Math.cos(angle / 2)];
const mul = (a: Quat, b: Quat): Quat => Array.from(qmul(quat(), a, b)) as Quat;
/** The rotation taking local x, y, z to the world vectors x, y and x × y. */
function frame(x: Vec3, y: Vec3): Quat {
  const z: Vec3 = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  const t = x[0] + y[1] + z[2];
  let q: number[];
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; q = [(y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, s / 4]; }
  else if (x[0] > y[1] && x[0] > z[2]) { const s = Math.sqrt(1 + x[0] - y[1] - z[2]) * 2; q = [s / 4, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s]; }
  else if (y[1] > z[2]) { const s = Math.sqrt(1 + y[1] - x[0] - z[2]) * 2; q = [(y[0] + x[1]) / s, s / 4, (z[1] + y[2]) / s, (z[0] - x[2]) / s]; }
  else { const s = Math.sqrt(1 + z[2] - x[0] - y[1]) * 2; q = [(z[0] + x[2]) / s, (z[1] + y[2]) / s, s / 4, (x[1] - y[0]) / s]; }
  return Array.from(qnormalize(quat(), q)) as Quat;
}
/** A body's moment about world axis n, its principal moments I turned by its rotation. */
const momentAbout = (b: Body, I: V, n: Vec3) => [0, 1, 2].reduce((m, k) => m + I[k] * dot(turned(b.rotation, [k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0]), n) ** 2, 0);

gpuTest('body-frame inertia: cubes and spheres are bit-identical with the option on and off', async (device) => {
  const run = async (bodyFrameInertia: boolean) => {
    const world = await World.create({ device, maxBodies: 64, bodyFrameInertia });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    for (let k = 0; k < 6; k++) world.addBox({ size: [0.5, 0.5, 0.5], position: [0.02 * k, 0.25 + 0.5 * k, 0] });
    for (let k = 0; k < 5; k++) world.addSphere({ radius: 0.2, position: [2, 0.5 + 0.5 * k, 0.05 * k] });
    world.addBox({ size: [0.4, 0.4, 0.4], position: [-2, 2, 0], rotation: frame([0.6, 0.8, 0], [-0.8, 0.6, 0]), angularVelocity: [3, -2, 5], velocity: [0.5, 0, 0] } as never);
    const a = world.addBox({ size: [0.3, 0.3, 0.3], position: [-3, 0.5, 0] })!;
    const b = world.addBox({ size: [0.3, 0.3, 0.3], position: [-3, 1.2, 0] })!;
    world.addJoint(a, b, { type: 'ball', anchorA: [0, 0.35, 0], anchorB: [0, -0.35, 0] });
    for (let s = 0; s < 300; s++) world.step();
    const bodies = new Float32Array(await world.solver.readBodies());
    world.destroy();
    return bodies;
  };
  const off = await run(false);
  const on = await run(true);
  let differ = 0;
  for (let k = 0; k < off.length; k++) if (!Object.is(off[k], on[k])) differ++;
  console.log(`cubes and spheres: ${differ} of ${off.length} body floats differ after 300 steps`);
  assert.equal(differ, 0);
});

gpuTest('body-frame inertia: a capsule across a 10° slope rolls at its axial moment\'s acceleration', async (device) => {
  // capsules.gpu.test.ts's slope; bounds stated before measuring: the acceleration from the distance
  // travelled in 2 s and from the speed at 1 s within 2 % of g sin θ / (1 + I_axis / m r²), ω r / v
  // within 2 % of 1. Without the option it rolls at the transverse moment's (reported).
  const roll = async (bodyFrameInertia: boolean) => {
    const world = await World.create({ device, maxBodies: 8, bodyFrameInertia });
    const theta = 10 * DEG;
    const n = [Math.sin(theta), Math.cos(theta), 0];
    const down: Vec3 = [Math.cos(theta), -Math.sin(theta), 0];
    world.addBox({ size: [40, 1, 6], position: [0, 0, 0], rotation: [0, 0, Math.sin(-theta / 2), Math.cos(-theta / 2)], fixed: true, friction: 0.8 });
    const r = 0.2;
    const h = 0.4;
    const start: Vec3 = [n[0] * (0.5 + r - 0.01) - down[0] * 10, n[1] * (0.5 + r - 0.01) - down[1] * 10, 0];
    const cap = world.addCapsule({ radius: r, halfLength: h, position: start, rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2], friction: 0.8 })!;
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    const v1 = dot(cap.velocity, down);
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    const out = { travelled: dot(sub(cap.position, start), down), v1, v2: dot(cap.velocity, down), spin: Math.abs(cap.angularVelocity[2]), axis: turned(cap.rotation, [0, 1, 0]) };
    world.destroy();
    return out;
  };
  const { mass, moments } = capsuleMassProperties(0.2, 0.4, 1);
  const g = G * Math.sin(10 * DEG);
  const axial = g / (1 + moments[1] / (mass * 0.04));
  const transverse = g / (1 + moments[0] / (mass * 0.04));
  const on = await roll(true);
  const off = await roll(false);
  const aOn = (2 * on.travelled) / 4;
  console.log(`capsule on its side, 10°: with the option ${aOn.toFixed(4)} m/s² from the distance, ${on.v1.toFixed(4)} from the speed at 1 s, ${(on.v2 / 2).toFixed(4)} from the speed at 2 s (axial moment: ${axial.toFixed(4)}); ω r / v ${(on.spin * 0.2 / on.v2).toFixed(4)}; without ${((2 * off.travelled) / 4).toFixed(4)} and ${off.v1.toFixed(4)} (transverse moment: ${transverse.toFixed(4)})`);
  assert.ok(Math.abs(aOn / axial - 1) < 0.02, `from the distance ${aOn}`);
  assert.ok(Math.abs(on.v1 / axial - 1) < 0.02, `from the speed at 1 s ${on.v1}`);
  assert.ok(Math.abs((on.spin * 0.2) / on.v2 - 1) < 0.02, 'rolls without slipping');
  assert.ok(Math.abs(on.axis[2]) > 0.999, 'axis stays across the slope');
});

/**
 * Small swings (5°) of `body` about world x from a fixed post: the period from the zero crossings of
 * its turn about x over `seconds`, against 2π √(I_pivot / m g d) (1 + θ²/16 + 11 θ⁴/3072).
 */
async function period(world: World, body: Body, pivot: Vec3, m: number, I: number, seconds = 10) {
  await world.read();
  const d = Math.hypot(...sub(body.position, pivot));
  const amp = 5 * DEG;
  const analytic = 2 * Math.PI * Math.sqrt((I + m * d * d) / (m * G * d)) * (1 + amp ** 2 / 16 + (11 * amp ** 4) / 3072);
  const angle = () => {
    const r = sub(body.position, pivot);
    return Math.atan2(r[2], -r[1]);
  };
  let prev = angle();
  const crossings: number[] = [];
  for (let s = 1; s <= seconds * 60; s++) {
    world.step();
    await world.read();
    const a = angle();
    if ((prev > 0 && a <= 0) || (prev < 0 && a >= 0)) crossings.push((s - 1 + prev / (prev - a)) / 60);
    prev = a;
  }
  const T = (2 * (crossings[crossings.length - 1] - crossings[0])) / (crossings.length - 1);
  return { T, analytic, error: T / analytic - 1, crossings: crossings.length };
}

const tilt = axisAngle([1, 0, 0], 5 * DEG);
/** Where the anchor `local` of a body at `position` turned by `rotation` hangs from `pivot`: the body's position. */
const hangFrom = (pivot: Vec3, rotation: Quat, local: Vec3): Vec3 => sub(pivot, turned(rotation, local));

gpuTest('body-frame inertia: a turned long box on a hinge swings with its own moment: period within 1 %', async (device) => {
  // A 1 x 0.1 x 0.2 box hanging from one end (local x down, local z on world x), hinged about world x:
  // it swings about its local z (I = m (1 + 0.01) / 12), which the default applies about world x as
  // m (0.01 + 0.04) / 12. Bound stated before measuring: within 1 % with the option; without, reported.
  const swing = async (bodyFrameInertia: boolean) => {
    const world = await World.create({ device, maxBodies: 4, bodyFrameInertia });
    const pivot: Vec3 = [0, 3, 0];
    const post = world.addBox({ size: [0.1, 0.1, 0.1], position: pivot, fixed: true })!;
    const rotation = mul(tilt, frame([0, -1, 0], [0, 0, -1]));
    const box = world.addBox({ size: [1, 0.1, 0.2], position: hangFrom(pivot, rotation, [-0.5, 0, 0]), rotation, density: 100 })!;
    world.addJoint(post, box, { type: 'hinge', anchorA: [0, 0, 0], anchorB: [-0.5, 0, 0], axisA: [1, 0, 0] });
    const out = await period(world, box, pivot, 2, (2 * (1 + 0.01)) / 12);
    world.destroy();
    return out;
  };
  const on = await swing(true);
  const off = await swing(false);
  console.log(`hinge pendulum: period ${on.T.toFixed(4)} s with the option (${(100 * on.error).toFixed(3)} %), ${off.T.toFixed(4)} s without (${(100 * off.error).toFixed(2)} %), analytic ${on.analytic.toFixed(4)} s; ${on.crossings} crossings`);
  assert.ok(Math.abs(on.error) < 0.01, `${100 * on.error} %`);
});

gpuTest('body-frame inertia: a turned long box and a cylinder-like hull on ball joints swing with their own moments', async (device) => {
  // A 1 x 0.1 x 0.2 box hanging from one end with local x down and local y on world x, and a 16-sided
  // prism (radius 0.15, 1 m long: 32 vertices, a cylinder-like hull) lying with its axis on world x, turned
  // 0.4 rad about it, hung 0.5 m below a ball joint (an anchor off the hull): it swings about its axis, on its
  // axial moment. Both start 5° out about world x. Bound stated before measuring:
  // periods within 1 % of 2π √(I_pivot / m g d) with I the moment about world x from the principal
  // moments turned by each body's rotation; without the option, reported.
  const ring = (y: number) => Array.from({ length: 16 }, (_, k) => [0.15 * Math.cos((2 * Math.PI * k) / 16), y, 0.15 * Math.sin((2 * Math.PI * k) / 16)]).flat();
  const shape = convexHull([...ring(-0.5), ...ring(0.5)])!;
  const swing = async (bodyFrameInertia: boolean, kind: 'box' | 'hull') => {
    const world = await World.create({ device, maxBodies: 4, bodyFrameInertia });
    const pivot: Vec3 = [0, 3, 0];
    const post = world.addBox({ size: [0.1, 0.1, 0.1], position: pivot, fixed: true })!;
    let body: Body;
    let anchor: Vec3;
    let I: Vec3;
    let m: number;
    if (kind === 'box') {
      const rotation = mul(tilt, frame([0, -1, 0], [1, 0, 0]));
      body = world.addBox({ size: [1, 0.1, 0.2], position: hangFrom(pivot, rotation, [-0.5, 0, 0]), rotation, density: 100 })!;
      anchor = [-0.5, 0, 0];
      m = 2;
      I = [(m * 0.05) / 12, (m * 1.04) / 12, (m * 1.01) / 12];
    } else {
      // The points' axis (y) on world x, turned 0.4 rad about it; the centre 0.5 m below the pivot
      const rotation = mul(tilt, mul(axisAngle([0, 0, 1], -Math.PI / 2), axisAngle([0, 1, 0], 0.4)));
      body = world.addHull({ shape, position: sub(pivot, turned(tilt, [0, 0.5, 0])), rotation, density: 100 })!;
      await world.read();
      anchor = unturned(body.rotation, sub(pivot, body.position));
      m = shape.volume * 100;
      I = shape.moments.map((x) => x * 100) as Vec3;
    }
    world.addJoint(post, body, { type: 'ball', anchorA: [0, 0, 0], anchorB: anchor });
    await world.read();
    const out = await period(world, body, pivot, m, momentAbout(body, I, [1, 0, 0]));
    world.destroy();
    return out;
  };
  for (const kind of ['box', 'hull'] as const) {
    const on = await swing(true, kind);
    const off = await swing(false, kind);
    console.log(`${kind} on a ball joint: period ${on.T.toFixed(4)} s with the option (${(100 * on.error).toFixed(3)} %), ${off.T.toFixed(4)} s without (${(100 * off.error).toFixed(2)} %), analytic ${on.analytic.toFixed(4)} s`);
    assert.ok(Math.abs(on.error) < 0.01, `${kind}: ${100 * on.error} %`);
  }
});

gpuTest('body-frame inertia: torque-free, a long box keeps its major and minor spin axes and flips about the intermediate one', async (device) => {
  // A 0.2 x 0.5 x 1 box (moments 1.25, 1.04, 0.29 m/12 about x, y, z), turned, spun at 2 rad/s about one
  // body axis with 1 % of that about the other two, no gravity, 10 s. Bounds, with the option: about x
  // (major) and z (minor) the largest angle between the axis and the angular momentum L within 10 % of the
  // torque-free motion's (the polhode's farthest point from the axis, from |L| and the energy; first stated
  // as 2°, which was wrong: a 1 % perturbation about the minor axis nutates up to 3.27°), L's direction
  // within 1°; |L| within 1 % of 1 / √(1 + n (ω h)² / 4), the decay the quaternion step and the
  // velocity update give any spinning body, a cube too (docs/FINDINGS.md "Body-frame inertia"). About y
  // (intermediate) the tennis-racket flip shows (the axis turns against L), and neither |L| nor the energy
  // ever grows by more than 0.1 %. Without the option: reported.
  const size: Vec3 = [0.2, 0.5, 1];
  const m = 0.1 * size[0] * size[1] * size[2] * 1000;
  const I: Vec3 = [(m * (size[1] ** 2 + size[2] ** 2)) / 12, (m * (size[0] ** 2 + size[2] ** 2)) / 12, (m * (size[0] ** 2 + size[1] ** 2)) / 12];
  const w0 = 2;
  const h = 1 / 60;
  const spin = async (bodyFrameInertia: boolean, axis: number) => {
    const world = await World.create({ device, maxBodies: 2, gravity: [0, 0, 0], bodyFrameInertia });
    const rotation = Array.from(qnormalize(quat(), [0.3, -0.5, 0.2, 0.8])) as Quat;
    const wb: Vec3 = [0.01 * w0, 0.01 * w0, 0.01 * w0];
    wb[axis] = w0;
    const box = world.addBox({ size, position: [0, 0, 0], rotation, density: 100, angularVelocity: turned(rotation, wb) } as never)!;
    const e: Vec3 = [axis === 0 ? 1 : 0, axis === 1 ? 1 : 0, axis === 2 ? 1 : 0];
    const state = () => {
      const b = unturned(box.rotation, box.angularVelocity);
      const L = turned(box.rotation, [I[0] * b[0], I[1] * b[1], I[2] * b[2]]);
      return { L, n: Math.hypot(...L), E: 0.5 * (I[0] * b[0] ** 2 + I[1] * b[1] ** 2 + I[2] * b[2] ** 2), axis: turned(box.rotation, e) };
    };
    await world.read();
    const s0 = state();
    let tilt = 0;
    let lowest = 1;
    let most = 0;
    let hottest = 0;
    let flips = 0;
    let sign = 1;
    let firstFlip = NaN;
    for (let s = 0; s < 600; s++) {
      world.step();
      await world.read();
      const st = state();
      const c = dot(st.axis, st.L) / st.n;
      tilt = Math.max(tilt, Math.acos(Math.min(1, Math.abs(c))));
      lowest = Math.min(lowest, c);
      if (Math.abs(c) > 0.5 && Math.sign(c) !== sign) {
        if (!flips) firstFlip = (s + 1) * h;
        flips++;
        sign = Math.sign(c);
      }
      most = Math.max(most, st.n / s0.n);
      hottest = Math.max(hottest, st.E / s0.E);
    }
    const s1 = state();
    world.destroy();
    const drift = Math.acos(Math.min(1, dot(s0.L, s1.L) / (s0.n * s1.n)));
    // The polhode: Σ L_i² (1/I_i − 1/I_k) is constant (2E − |L|²/I_k); the other two components of L reach
    // at most that over the smaller of their coefficients
    const Lb = unturned(rotation, s0.L);
    const others = [0, 1, 2].filter((i) => i !== axis);
    const coef = others.map((i) => 1 / I[i] - 1 / I[axis]);
    const C = others.reduce((c, i, k) => c + Lb[i] ** 2 * coef[k], 0);
    const cone = Math.asin(Math.min(1, Math.sqrt(C / (Math.abs(coef[0]) < Math.abs(coef[1]) ? coef[0] : coef[1])) / s0.n));
    return { tilt, lowest, drift, ratio: s1.n / s0.n, energy: s1.E / s0.E, most, hottest, cone, flips, firstFlip };
  };
  const decay = 1 / Math.sqrt(1 + (600 * (w0 * h) ** 2) / 4);
  // The first flip about y in the torque-free Euler equations I ω̇ = (I ω) × ω (RK4, 0.1 ms): when the
  // body's y turns past 60° from its start against L (|cos| > 0.5 on the other side, as counted above)
  const oracleFlip = (() => {
    let w = [0.01 * w0, w0, 0.01 * w0];
    const f = (v: number[]) => [((I[1] - I[2]) * v[1] * v[2]) / I[0], ((I[2] - I[0]) * v[2] * v[0]) / I[1], ((I[0] - I[1]) * v[0] * v[1]) / I[2]];
    const dt = 1e-4;
    const L = Math.hypot(I[0] * w[0], I[1] * w[1], I[2] * w[2]);
    for (let t = 0; t < 20; t += dt) {
      const k1 = f(w);
      const k2 = f(w.map((x, i) => x + (dt / 2) * k1[i]));
      const k3 = f(w.map((x, i) => x + (dt / 2) * k2[i]));
      const k4 = f(w.map((x, i) => x + dt * k3[i]));
      w = w.map((x, i) => x + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
      if ((I[1] * w[1]) / L < -0.5) return t + dt;
    }
    return NaN;
  })();
  for (const axis of [0, 1, 2]) {
    const on = await spin(true, axis);
    const off = await spin(false, axis);
    const f = (r: typeof on) => `${axis === 1 ? `${r.flips} flips, the first at ${r.firstFlip.toFixed(3)} s (torque-free ${oracleFlip.toFixed(3)} s)` : `axis-L ${(r.tilt / DEG).toFixed(2)}° at most (torque-free ${(r.cone / DEG).toFixed(2)}°)`}, L turned ${(r.drift / DEG).toFixed(3)}°, |L| ×${r.ratio.toFixed(4)} (most ×${r.most.toFixed(4)}), energy ×${r.energy.toFixed(4)} (most ×${r.hottest.toFixed(4)})`;
    console.log(`spin about ${'xyz'[axis]}: with the option ${f(on)}; without ${f(off)}; quaternion-step decay ×${decay.toFixed(4)}`);
    assert.ok(on.most <= 1.001 && on.hottest <= 1.001, 'no growth');
    if (axis === 1) {
      assert.ok(on.lowest < -0.9, `the intermediate axis flips: lowest cos ${on.lowest}`);
      // Set after this measurement (4.367 s against 4.307 s): the first flip within 5 % of the torque-free time
      assert.ok(Math.abs(on.firstFlip / oracleFlip - 1) < 0.05, `first flip at ${on.firstFlip} s against ${oracleFlip} s`);
    } else {
      assert.ok(Math.abs(on.tilt / on.cone - 1) < 0.1, `axis-L ${on.tilt / DEG}° against ${on.cone / DEG}°`);
      assert.ok(on.drift < 1 * DEG, `L turned ${on.drift / DEG}°`);
      assert.ok(Math.abs(on.ratio / decay - 1) < 0.01, `|L| ×${on.ratio} against ×${decay}`);
    }
  }
});

gpuTest('body-frame inertia: the direct primal is bit-identical to the indirect encoding with the option', async (device) => {
  // tests-gpu/direct-primal.gpu.test.ts's method: two solvers from one scene with fixed capacities, both reading
  // their counters and adapting every 10 steps; the direct one then dispatches the variant's primalDirect
  for (const name of ['Wall smash 2k', 'Jointed drop 6k']) {
    const c = BENCH_CASES.find((k) => k.name === name)!;
    const make = (options: GpuSolverOptions) => {
      const ref = new Solver();
      c.build(ref);
      ref.iterations = c.iterations;
      const n = ref.bodies.length;
      // clashFallback: 'serial': this is an exact-equality test over Wall smash, which leaves bodies pending (it failed 1 gate run in 5 without it); it needs the serial path (lead's ruling, 2026-12-06, STE-3768)
      return new GpuSolver3D(device, ref, { clashFallback: 'serial', bodyCapacity: n + 64, capacity: { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 }, bodyFrameInertia: true, ...options });
    };
    const a = make({});
    const b = make({ directPrimal: true });
    const words = async (s: GpuSolver3D) => [new Uint32Array((await s.readBodies()).buffer), new Uint32Array((await s.readJoints()).buffer)];
    try {
      let direct = 0;
      for (let i = 0; i < 100; i++) {
        if (i >= 90 && i < 95) {
          const counter = dispatchCounter(device);
          try {
            counter.arm();
            b.step();
            direct += (await counter.collect()).records.filter((r) => r.stage === 'primal' && !r.indirect).length;
          } finally {
            counter.restore();
          }
        } else b.step();
        a.step();
        if (i % 10 === 9) {
          const [ca, cb] = [await a.readCounters(), await b.readCounters()];
          assert.deepEqual(cb, ca, `${name}: counters after step ${i + 1}`);
          a.adapt(ca);
          b.adapt(cb);
        }
      }
      const [x, y] = [await words(a), await words(b)];
      let differing = 0;
      x.forEach((w, k) => w.forEach((v, i) => (differing += v === y[k][i] ? 0 : 1)));
      console.log(`${name}: ${direct} direct primal dispatches over steps 91-95, ${differing} body and joint words differing`);
      assert.ok(direct > 0, `${name}: the direct encoding ran`);
      assert.equal(differing, 0, name);
    } finally {
      a.destroy();
      b.destroy();
    }
  }
});
