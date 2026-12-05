// Gyroscopic midpoint on the GPU (STE-3696 follow-on, GpuSolverOptions.gyroscopicMidpoint,
// WorldOptions.gyroscopicMidpoint), against the 3D CPU reference's Solver.gyroscopicMidpoint and an RK4 solution of
// Euler's equations. All with body-frame inertia.
//
// - Free boxes spinning off a principal axis, no gravity, 60 and 120 Hz, with exactSpin: |L| and energy kept; the
//   default implicit Euler step loses them.
// - A T-handle spun about its intermediate axis: the flip's first time and period against RK4, on the solver and as
//   a World compound.
// - Seeded single steps of scenes with contacts and joints match the reference with the option on.
// - Cubes and spheres in a World are bit-identical with the option on and off.
// Bounds are stated before measuring and measured on the M4 Max only (docs/FINDINGS.md "Gyroscopic midpoint").

import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { qnormalize, quat, rotate, rotateInv, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const DIR = [1, 2, 3].map((v) => v / Math.hypot(1, 2, 3));

/** A free reference body (body-frame inertia, no gravity) spinning at w0 (world = body frame at the start). */
function freeScene(size: [number, number, number], w0: number[], moment?: number[]): Solver {
  const ref = new Solver();
  ref.gravity = 0;
  ref.bodyFrameInertia = true;
  const b = new Rigid(ref, size, 1, 0.5, [0, 0, 3]);
  if (moment) b.moment.set(moment);
  b.velocityAng.set(w0);
  return ref;
}

/** The GPU solver over `ref` at `hz`, stepped for `seconds`; `sample` sees the body-frame ω after each step it reads. */
async function gpuSpin(device: GPUDevice, ref: Solver, hz: number, seconds: number, midpoint: boolean, every: number, sample: (t: number, wb: number[]) => void) {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, bodyFrameInertia: true, exactSpin: true, ...(midpoint ? { gyroscopicMidpoint: true } : {}) });
  gpu.params.dt = 1 / hz;
  gpu.params.gravity = 0;
  for (let n = 1; n <= seconds * hz; n++) {
    gpu.step();
    if (n % every === 0 || n === seconds * hz) {
      const bodies = await gpu.readBodies();
      const o = gpu.gpuIndex(0) * BODY_FLOATS;
      const q = bodies.subarray(o + B_ROT, o + B_ROT + 4);
      sample(n / hz, [...rotateInv(vec3(), q, bodies.subarray(o + B_ANGVEL, o + B_ANGVEL + 3))]);
    }
  }
  gpu.destroy();
}

const invariants = (I: number[], w0: number[], wb: number[]) => ({
  L: Math.hypot(...wb.map((v, i) => I[i] * v)) / Math.hypot(...w0.map((v, i) => I[i] * v)),
  E: wb.reduce((e, v, i) => e + I[i] * v * v, 0) / w0.reduce((e, v, i) => e + I[i] * v * v, 0),
});

gpuTest('gyroscopic midpoint: free boxes off a principal axis keep |L| and energy', async (device) => {
  // Bounds stated before measuring (f32, 10 s, exactSpin): with the option |L| and energy within 2e-3 of 1; the
  // default implicit Euler step under 0.99 (the reference's values: 0.47 to 0.95)
  const shapes: Record<string, [number, number, number]> = { '1 x 2 x 3': [1, 2, 3], 'plank 0.2 x 0.5 x 1': [0.2, 0.5, 1] };
  for (const [name, size] of Object.entries(shapes)) {
    for (const rate of [3, 10]) {
      for (const hz of [60, 120]) {
        const w0 = DIR.map((v) => v * rate);
        const row: string[] = [];
        for (const midpoint of [true, false]) {
          const ref = freeScene(size, w0);
          const I = [...ref.bodies[0].moment];
          let end = { L: 0, E: 0 };
          await gpuSpin(device, ref, hz, 10, midpoint, 10 * hz, (_t, wb) => (end = invariants(I, w0, wb)));
          row.push(`${midpoint ? 'midpoint' : 'implicit Euler'} |L| ${end.L.toFixed(5)} E ${end.E.toFixed(5)}`);
          if (midpoint) assert.ok(Math.abs(end.L - 1) < 2e-3 && Math.abs(end.E - 1) < 2e-3, `${name} ${rate} rad/s ${hz} Hz: ${end.L} ${end.E}`);
          else assert.ok(end.L < 0.99, `${name} ${rate} rad/s ${hz} Hz default: ${end.L}`);
        }
        console.log(`${name}, ${rate} rad/s, ${hz} Hz, 10 s: ${row.join('; ')}`);
      }
    }
  }
});

/** The T-handle of tests/gyroscopic-midpoint.test.ts: a 0.1 x 0.6 x 0.1 handle along y, a 0.6 x 0.1 x 0.1 crossbar at y = 0.35. */
function tHandleMoments(): number[] {
  const parts = [{ s: [0.1, 0.6, 0.1], y: 0 }, { s: [0.6, 0.1, 0.1], y: 0.35 }];
  const ms = parts.map((p) => p.s[0] * p.s[1] * p.s[2]);
  const cy = (ms[1] * 0.35) / (ms[0] + ms[1]);
  const I = [0, 0, 0];
  parts.forEach((p, k) => {
    const [x, y, z] = p.s;
    const d = p.y - cy;
    I[0] += (ms[k] * (y * y + z * z)) / 12 + ms[k] * d * d;
    I[1] += (ms[k] * (x * x + z * z)) / 12;
    I[2] += (ms[k] * (x * x + y * y)) / 12 + ms[k] * d * d;
  });
  return I;
}

/** Sign changes of body-frame ω's component k from w0 under Euler's equations, RK4 at 1e-5 s. */
function rk4Flips(I: number[], w0: number[], k: number, seconds: number): number[] {
  const f = (w: number[]) => {
    const L = w.map((v, i) => I[i] * v);
    const c = [w[1] * L[2] - w[2] * L[1], w[2] * L[0] - w[0] * L[2], w[0] * L[1] - w[1] * L[0]];
    return c.map((v, i) => -v / I[i]);
  };
  let w = [...w0];
  const h = 1e-5;
  const flips: number[] = [];
  let prev = w[k];
  for (let n = 1; n * h <= seconds; n++) {
    const k1 = f(w);
    const k2 = f(w.map((v, i) => v + (h / 2) * k1[i]));
    const k3 = f(w.map((v, i) => v + (h / 2) * k2[i]));
    const k4 = f(w.map((v, i) => v + h * k3[i]));
    w = w.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    if (Math.sign(w[k]) !== Math.sign(prev)) flips.push(n * h);
    prev = w[k];
  }
  return flips;
}

const summary = (flips: number[]) => ({ first: flips[0], period: ((flips[flips.length - 1] - flips[0]) / (flips.length - 1)) * 2, count: flips.length });
const pct = (a: number, b: number) => `${((a / b - 1) * 100).toFixed(2)} %`;

gpuTest('gyroscopic midpoint: a T-handle flips about its intermediate axis at the RK4 period', async (device) => {
  // Bounds stated before measuring: 10 rad/s about the intermediate axis and 0.5 rad/s about the next, 20 s, with
  // exactSpin: the first flip and the period within 5 % (60 Hz) and 2 % (120 Hz) of RK4's, the same count of sign
  // changes. Without the option, reported only.
  // First measured with 0.05 rad/s, as the reference's test (M4 Max): 60 Hz held (period −2.30 %), 120 Hz did not
  // (+11.4 %). That start lies 5.7e-6 (relative, in E·I_mid − |L|²) from the separatrix, below the f32 drift of the
  // invariants over the run (3e-5), and the period goes with the log of that distance (RK4: 4.11 s at 0.04 rad/s,
  // 3.87 s at 0.06): the f32 solve cannot resolve it; the f64 reference holds 0.07 %. 0.5 rad/s lies 5.7e-4 away
  const I = tHandleMoments();
  const k = I.indexOf([...I].sort((a, b) => a - b)[1]);
  const w0 = [0, 0, 0];
  w0[k] = 10;
  w0[(k + 1) % 3] = 0.5;
  const truth = summary(rk4Flips(I, w0, k, 20));
  for (const [hz, tol] of [[60, 0.05], [120, 0.02]]) {
    const row: string[] = [];
    for (const midpoint of [true, false]) {
      const flips: number[] = [];
      let prev = w0[k];
      let end = { L: 0, E: 0 };
      await gpuSpin(device, freeScene([0.3, 0.3, 0.3], w0, I), hz, 20, midpoint, 1, (t, wb) => {
        if (Math.sign(wb[k]) !== Math.sign(prev)) flips.push(t);
        prev = wb[k];
        end = invariants(I, w0, wb);
      });
      const got = summary(flips);
      row.push(`${midpoint ? 'midpoint' : 'implicit Euler'}: first ${got.first?.toFixed(3)} s (${pct(got.first, truth.first)}), period ${got.period.toFixed(3)} s (${pct(got.period, truth.period)}), ${got.count} sign changes, |L| ${end.L.toFixed(4)}`);
      if (midpoint) {
        assert.ok(Math.abs(got.first / truth.first - 1) < tol, `${hz} Hz first ${got.first} against ${truth.first}`);
        assert.ok(Math.abs(got.period / truth.period - 1) < tol, `${hz} Hz period ${got.period} against ${truth.period}`);
        assert.equal(got.count, truth.count, `${hz} Hz sign changes`);
      }
    }
    console.log(`T-handle, ${hz} Hz (RK4: first ${truth.first.toFixed(3)} s, period ${truth.period.toFixed(3)} s, ${truth.count} sign changes): ${row.join('; ')}`);
  }
});

gpuTest('gyroscopic midpoint: a T-handle compound thrown in a World flips at the RK4 period', async (device) => {
  // Bounds stated before measuring (y up, g 9.81, 60 Hz, 10 iterations, exactSpin, 20 s of flight): the first flip
  // and the period within 5 % of RK4's for the same moments, the same count of sign changes. First run with 0.05 rad/s
  // about the next axis (held: first +0.58 %, period −2.30 %), now 0.5 rad/s, as the solver test above and for its reason
  const I = tHandleMoments();
  const world = await World.create({ device, maxBodies: 8, bodyFrameInertia: true, exactSpin: true, gyroscopicMidpoint: true });
  const handle = world.addCompound({ parts: [{ shape: 'box', size: [0.1, 0.6, 0.1] }, { shape: 'box', size: [0.6, 0.1, 0.1], position: [0, 0.35, 0] }], position: [0, 2500, 0] })!;
  await world.read();
  const q0 = [...handle.rotation];
  // The intermediate principal axis in the world, from the body's principal frame
  const k = I.indexOf([...I].sort((a, b) => a - b)[1]);
  const axis = (q: ArrayLike<number>, j: number) => [...rotate(vec3(), q, [j === 0 ? 1 : 0, j === 1 ? 1 : 0, j === 2 ? 1 : 0])];
  const a = axis(q0, k);
  const b = axis(q0, (k + 1) % 3);
  handle.set({ angularVelocity: [a[0] * 10 + b[0] * 0.5, a[1] * 10 + b[1] * 0.5, a[2] * 10 + b[2] * 0.5] as Vec3 });
  const w0 = [0, 0, 0];
  w0[k] = 10;
  w0[(k + 1) % 3] = 0.5;
  const truth = summary(rk4Flips(I, w0, k, 20));
  const flips: number[] = [];
  let prev = 1;
  for (let n = 1; n <= 1200; n++) {
    world.step();
    await world.read();
    const wb = [...rotateInv(vec3(), handle.rotation, handle.angularVelocity)];
    if (Math.sign(wb[k]) !== Math.sign(prev)) flips.push(n / 60);
    prev = wb[k];
  }
  world.destroy();
  const got = summary(flips);
  console.log(`T-handle compound in a World, 60 Hz: first ${got.first?.toFixed(3)} s (${pct(got.first, truth.first)}), period ${got.period.toFixed(3)} s (${pct(got.period, truth.period)}), ${got.count} sign changes (RK4: ${truth.first.toFixed(3)}, ${truth.period.toFixed(3)}, ${truth.count})`);
  assert.ok(Math.abs(got.first / truth.first - 1) < 0.05, `first ${got.first}`);
  assert.ok(Math.abs(got.period / truth.period - 1) < 0.05, `period ${got.period}`);
  assert.equal(got.count, truth.count);
});

/** Reference scenes with body-frame inertia, the midpoint rule and exactSpin as given. */
const SCENES: Record<string, () => Solver> = {
  tumbling: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const b = new Rigid(ref, [0.2, 0.5, 1], 100, 0.5, [0, 0, 3]);
    b.positionAng.set(qnormalize(quat(), [0.3, -0.5, 0.2, 0.8]));
    b.velocityAng.set([3, -1, 2]);
    return ref;
  },
  planks: () => {
    const ref = new Solver();
    new Rigid(ref, [20, 20, 1], 0, 0.6, [0, 0, -0.5]);
    [[0.1, 0.2, 0.5, 0.8], [0.4, -0.1, 0.1, 0.9], [-0.2, 0.3, -0.6, 0.7]].forEach((t, k) => {
      const b = new Rigid(ref, [0.2, 0.4, 1.2], 50, 0.6, [k * 1.6 - 1.6, 0, 1 + 0.3 * k]);
      b.positionAng.set(qnormalize(quat(), t));
      b.velocityAng.set([2 - k, 1, 3 * k]);
    });
    return ref;
  },
  joined: () => {
    const ref = new Solver();
    const a = new Rigid(ref, [0.3, 0.3, 0.3], 0, 0.5, [0, 0, 4]);
    const b = new Rigid(ref, [0.2, 0.4, 0.8], 10, 0.5, [0, 0, 3.45]);
    b.velocityAng.set([0, 2, 5]);
    new Joint(ref, a, b, [0, 0, -0.15], [0, 0, 0.4]);
    return ref;
  },
};

function seeded(device: GPUDevice, ref: Solver, midpoint: boolean): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, bodyFrameInertia: true, exactSpin: ref.exactSpin, gyroscopicMidpoint: midpoint });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** Largest position and quaternion component difference, and relative angular velocity component difference. */
async function stateDiff(gpu: GpuSolver3D, ref: Solver): Promise<number> {
  const bodies = await gpu.readBodies();
  let worst = 0;
  ref.bodies.forEach((b, i) => {
    const o = gpu.gpuIndex(i) * BODY_FLOATS;
    const got = [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4), ...bodies.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)];
    const want = [...b.positionLin, ...b.positionAng, ...b.velocityAng];
    worst = Math.max(worst, ...want.map((v, k) => Math.abs(got[k] - v) / (k < 7 ? 1 : Math.max(1, Math.abs(v)))));
  });
  return worst;
}

gpuTest('gyroscopic midpoint: seeded single steps match the CPU reference', async (device) => {
  // Bound stated before measuring: the hinge parity test's 2e-5, with exactSpin on and off
  for (const exact of [true, false]) {
    for (const name of Object.keys(SCENES)) {
      const ref = SCENES[name]();
      ref.bodyFrameInertia = true;
      ref.gyroscopicMidpoint = true;
      ref.exactSpin = exact;
      let frame = 0;
      let worst = 0;
      let without = 0;
      for (const at of [1, 20, 60, 120]) {
        while (frame < at) {
          ref.step();
          frame++;
        }
        const gpu = seeded(device, ref, true);
        const plain = seeded(device, ref, false);
        gpu.step();
        plain.step();
        ref.step();
        frame++;
        worst = Math.max(worst, await stateDiff(gpu, ref));
        without = Math.max(without, await stateDiff(plain, ref));
        gpu.destroy();
        plain.destroy();
      }
      console.log(`${name}, exactSpin ${exact}: state ${worst.toExponential(2)} (the implicit Euler module from the same seeds: ${without.toExponential(2)})`);
      assert.ok(worst < 2e-5, `${name}: state diff ${worst}`);
    }
  }
});

gpuTest('gyroscopic midpoint: cubes and spheres are bit-identical with the option on and off', async (device) => {
  const run = async (gyroscopicMidpoint: boolean) => {
    const world = await World.create({ device, maxBodies: 32, bodyFrameInertia: true, gyroscopicMidpoint });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    for (let k = 0; k < 5; k++) world.addBox({ size: [0.5, 0.5, 0.5], position: [0.02 * k, 0.25 + 0.5 * k, 0] });
    for (let k = 0; k < 4; k++) world.addSphere({ radius: 0.2, position: [2, 0.5 + 0.5 * k, 0.05 * k] });
    world.addBox({ size: [0.4, 0.4, 0.4], position: [-2, 2, 0], angularVelocity: [3, -2, 5], velocity: [0.5, 0, 0] } as never);
    for (let s = 0; s < 200; s++) world.step();
    const bodies = new Float32Array(await world.solver.readBodies());
    world.destroy();
    return bodies;
  };
  const off = await run(false);
  const on = await run(true);
  let differ = 0;
  for (let k = 0; k < off.length; k++) if (!Object.is(off[k], on[k])) differ++;
  assert.equal(differ, 0);
});
