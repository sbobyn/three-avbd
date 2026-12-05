// Gyroscopic midpoint (STE-3696 follow-on, docs/API.md "Gyroscopic midpoint"), without a GPU:
//   - the reference's free spin with body-frame inertia: the default implicit Euler step loses |L| and energy off a
//     principal axis; Solver.gyroscopicMidpoint keeps both, and a T-handle flips at the period of an RK4 solution of
//     Euler's equations; equal moments are untouched;
//   - the WGSL rewrite: off, every module is returned as it is; on, every body-frame inertia solve module calls the
//     midpoint predictor once; a module without the call is refused;
//   - on a recording fake device (the pattern of tests/exact-spin.test.ts): with the option false a World or
//     GpuSolver3D logs exactly what it does without it; on, only solve module texts differ; what the option refuses.
// GPU behaviour is in tests-gpu/gyroscopic-midpoint.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { bodyFrameInertiaWGSL } from '../src/avbd3d/gpu/wgsl-body-inertia.ts';
import { GYROSCOPIC_MIDPOINT_WGSL, gyroscopicMidpointWGSL } from '../src/avbd3d/gpu/wgsl-gyroscopic-midpoint.ts';
import { tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { rotateInv, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const box = (x: number, y: number, z: number): [number, number, number] => [x, y, z];
const SHAPES: Record<string, [number, number, number]> = { '1 x 2 x 3': box(1, 2, 3), 'plank 0.2 x 0.5 x 1': box(0.2, 0.5, 1), 'long 1 x 1 x 3': box(1, 1, 3), 'flat 1 x 3 x 3': box(1, 3, 3) };
const DIR = [1, 2, 3].map((v) => v / Math.hypot(1, 2, 3));

/** A free box of the reference (density 1) spinning at `rate` along DIR in its body frame, no gravity. */
function spin(size: [number, number, number], rate: number, hz: number, seconds: number, options: { midpoint: boolean; exact?: boolean; moment?: number[]; w0?: number[] }, sample?: (t: number, wb: number[]) => void) {
  const s = new Solver();
  s.gravity = 0;
  s.dt = 1 / hz;
  s.bodyFrameInertia = true;
  s.exactSpin = options.exact ?? true;
  s.gyroscopicMidpoint = options.midpoint;
  const b = new Rigid(s, size, 1, 0.5, [0, 0, 3]);
  if (options.moment) b.moment.set(options.moment);
  const I = [...b.moment];
  const w0 = options.w0 ?? DIR.map((v) => v * rate);
  b.velocityAng.set(w0);
  const L0 = Math.hypot(...w0.map((v, i) => I[i] * v));
  const E0 = w0.reduce((e, v, i) => e + I[i] * v * v, 0);
  for (let n = 1; n <= seconds * hz; n++) {
    s.step();
    if (sample) sample(n / hz, [...rotateInv(vec3(), b.positionAng, b.velocityAng)]);
  }
  const wb = [...rotateInv(vec3(), b.positionAng, b.velocityAng)];
  return { L: Math.hypot(...wb.map((v, i) => I[i] * v)) / L0, E: wb.reduce((e, v, i) => e + I[i] * v * v, 0) / E0 };
}

test('the reference: the midpoint rule keeps |L| and energy off a principal axis, where implicit Euler loses them', () => {
  // Bounds stated before measuring (f64, 10 s, exactSpin): with the option |L| and energy within 1e-6 of 1 for four
  // aspect ratios at 3 and 10 rad/s, 60 and 120 Hz, and within 1e-4 for the plank at 120 rad/s, 60 Hz (2 rad a step);
  // the default under 0.99 in every case but the flat box at 3 rad/s, 120 Hz (0.986)
  for (const [name, size] of Object.entries(SHAPES)) {
    for (const rate of [3, 10]) {
      for (const hz of [60, 120]) {
        const on = spin(size, rate, hz, 10, { midpoint: true });
        const off = spin(size, rate, hz, 10, { midpoint: false });
        assert.ok(Math.abs(on.L - 1) < 1e-6 && Math.abs(on.E - 1) < 1e-6, `${name} ${rate} rad/s ${hz} Hz: ${on.L} ${on.E}`);
        assert.ok(off.L < 0.99, `${name} ${rate} rad/s ${hz} Hz default: ${off.L}`);
      }
    }
  }
  const fast = spin(SHAPES['plank 0.2 x 0.5 x 1'], 120, 60, 10, { midpoint: true });
  assert.ok(Math.abs(fast.L - 1) < 1e-4 && Math.abs(fast.E - 1) < 1e-4, `plank at 120 rad/s: ${fast.L} ${fast.E}`);
});

/** A T-handle: a 0.1 x 0.6 x 0.1 handle along y and a 0.6 x 0.1 x 0.1 crossbar at y = 0.35, density 1; moments about its centre of mass. */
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

/** Sign changes of body-frame ω's component k from w0 under Euler's equations, RK4 at 1e-5 s: the truth. */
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

/** First sign change and full period (two sign changes) from a list of sign-change times. */
const flipSummary = (flips: number[]) => ({ first: flips[0], period: ((flips[flips.length - 1] - flips[0]) / (flips.length - 1)) * 2, count: flips.length });

test('the reference: a T-handle spun about its intermediate axis flips at the RK4 period with the midpoint rule', () => {
  // Bounds stated before measuring: 10 rad/s about the intermediate axis with 0.05 rad/s about the next, 20 s; with the
  // option and exactSpin the first flip within 5 % (60 Hz) and 2 % (120 Hz) of RK4's, the period within the same, the
  // same count of sign changes; the default loses |L| (under 0.8 after 20 s)
  const I = tHandleMoments();
  const k = I.indexOf([...I].sort((a, b) => a - b)[1]);
  const w0 = [0, 0, 0];
  w0[k] = 10;
  w0[(k + 1) % 3] = 0.05;
  const truth = flipSummary(rk4Flips(I, w0, k, 20));
  for (const [hz, tol] of [[60, 0.05], [120, 0.02]]) {
    for (const midpoint of [true, false]) {
      const flips: number[] = [];
      let prev = w0[k];
      const r = spin([0.3, 0.3, 0.3], 0, hz, 20, { midpoint, moment: I, w0 }, (t, wb) => {
        if (Math.sign(wb[k]) !== Math.sign(prev)) flips.push(t);
        prev = wb[k];
      });
      const got = flipSummary(flips);
      if (midpoint) {
        assert.ok(Math.abs(got.first / truth.first - 1) < tol, `${hz} Hz first ${got.first} against ${truth.first}`);
        assert.ok(Math.abs(got.period / truth.period - 1) < tol, `${hz} Hz period ${got.period} against ${truth.period}`);
        assert.equal(got.count, truth.count);
      } else {
        assert.ok(r.L < 0.8, `${hz} Hz default |L| ${r.L}`);
      }
    }
  }
});

test('the reference: equal moments are bit-identical with the option on and off', () => {
  const run = (midpoint: boolean) => {
    const s = new Solver();
    s.bodyFrameInertia = true;
    s.gyroscopicMidpoint = midpoint;
    new Rigid(s, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
    const cubes = [0, 1, 2].map((k) => new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [0.1 * k, 0, 0.3 + 0.6 * k]));
    cubes[2].velocityAng.set([2, -1, 3]);
    for (let n = 0; n < 120; n++) s.step();
    return cubes.flatMap((c) => [...c.positionLin, ...c.positionAng, ...c.velocityAng]);
  };
  assert.deepEqual(run(true), run(false));
});

const SPIN_CALL = 'let spin = gyroscopicSpin(rot, bodies[i].moment.xyz, angVel, dt, dynamic);';
const MIDPOINT_CALL = 'let spin = gyroscopicMidpoint(rot, bodies[i].moment.xyz, angVel, dt, dynamic);';
const solveModule = (code: string) => code.includes('fn updateVelocities(');

/** Every built-in solve module's text through body-frame inertia, as named. */
function inertiaModules(): [string, string][] {
  const out: [string, string][] = [
    ['solveWGSL', solveWGSL],
    ['solveBodyAuxWGSL', solveBodyAuxWGSL],
    ['sensorProofSolveWGSL', sensorProofSolveWGSL],
    ['nativeSensorSolveWGSL', nativeSensorSolveWGSL],
  ];
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const sensorProof of [false, true]) {
      for (const hinge of [false, true]) {
        for (const swingTwist of [false, true]) {
          const code = solveWGSLFor(distance, hinge, sensorProof, swingTwist);
          out.push([`solveWGSLFor(${distance}, ${hinge}, ${sensorProof}, ${swingTwist})`, code]);
          out.push([`tuned ${distance} ${hinge} ${sensorProof} ${swingTwist}`, tuneJointsWGSL(code, { alpha: 0.9, loadPenalty: 1 })]);
        }
      }
    }
  }
  return out.map(([n, c]) => [n, bodyFrameInertiaWGSL(c, true)]);
}

test('the rewrite: off returns every module as it is; on, every body-frame inertia module calls the midpoint once; refusals', () => {
  for (const [name, code] of inertiaModules()) {
    assert.equal(gyroscopicMidpointWGSL(code, false), code, name);
    const on = gyroscopicMidpointWGSL(code, true);
    assert.ok(on.startsWith('// Gyroscopic midpoint (wgsl-gyroscopic-midpoint.ts)'), name);
    assert.equal(on.split(MIDPOINT_CALL).length, 2, name);
    assert.ok(!on.includes(SPIN_CALL), name);
    assert.equal(on.split('fn gyroscopicMidpoint(').length, 2, name);
  }
  // A module without body-frame inertia has no call to rewrite
  assert.throws(() => gyroscopicMidpointWGSL(solveWGSL, true), /gyroscopicMidpointWGSL: the solve module holds warmStartBodies' gyroscopicSpin call 0 times/);
});

// --- A recording fake device --------------------------------------------------------------------------

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const modules: string[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number) => log.push(`group ${i}`),
    dispatchWorkgroups: (x: number, y?: number) => log.push(`d ${x}${y === undefined ? '' : ` ${y}`}`),
    dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
    writeTimestamp() {},
    end() {},
  };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff?: number, size?: number) {
        log.push(`w ${b.label} @${off} ${[...bytes(data, dOff, size)].join(',')}`);
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), modules.push(d.code), { code: d.code }),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (d: Any) => (log.push(`bind ${d.label ?? ''}`), {}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({
      clearBuffer: (b: Any, o?: number, s?: number) => log.push(`clear ${b.label} ${o} ${s}`),
      copyBufferToBuffer() {},
      resolveQuerySet() {},
      finish: () => ({}),
      beginComputePass: (d: Any) => (log.push(`begin ${d?.label}`), pass),
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, modules };
}

/** A World of turned boxes (body-frame inertia on), a hinge and a ball joint, particles when it has a region. */
async function world(storage: number, extra: Partial<WorldOptions>) {
  const f = fakeDevice(storage);
  const w = await World.create({ device: f.device, maxBodies: 64, bodyFrameInertia: true, ...extra });
  w.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => w.addBox({ size: [0.2, 0.4, 0.8], position: [i * 0.6, 0.5, 0], rotation: [0, Math.sin(0.3), 0, Math.cos(0.3)], angularVelocity: [1, 2, 3] })!);
  if (storage === 9) w.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
  else w.addCapsule({ radius: 0.1, halfLength: 0.3, position: [2, 1, 0] });
  w.addJoint(boxes[0], boxes[1], { type: 'hinge', axisA: [0, 0, 1], anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], limits: [-1, 1] });
  w.addJoint(boxes[1], boxes[2], { type: 'ball', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], swingTwist: { axisA: [1, 0, 0], swing: 0.6, twist: [-0.4, 0.4] } });
  if (extra.maxParticles) w.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
  w.step();
  w.update(3 / 60);
  w.step({ reuseManifolds: true });
  boxes[0].remove();
  w.update(2 / 60);
  w.destroy();
  return f;
}

const WORLDS: Record<string, [number, Partial<WorldOptions>]> = {
  'hinge, swing-twist and capsule, 8 storage buffers': [8, {}],
  'exact spin, joint tuning, position precision and native hull, 9 storage buffers': [9, { exactSpin: true, joints: { alpha: 0.9, loadPenalty: 1 }, positionPrecision: 'compensated' }],
  'particles and direct primal, 8 storage buffers': [8, { maxParticles: 16, dispatch: { directPrimal: true } }],
};

/** A GpuSolver3D with body-frame inertia over a reference scene with a joint, stepped twice. */
function solverLog(midpoint?: boolean) {
  const f = fakeDevice(8);
  const scene = new Solver();
  const ground = new Rigid(scene, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const a = new Rigid(scene, [0.2, 0.8, 0.4], 1, 0.5, [0, 0, 1]);
  a.velocityAng.set([1, 2, 3]);
  new Joint(scene, ground, a, [0, 0, 2], [0, 0.4, 0]);
  const gpu = new GpuSolver3D(f.device, scene, { spatialSort: false, bodyCapacity: 512, hulls: false, directPrimal: true, bodyFrameInertia: true, ...(midpoint === undefined ? {} : { gyroscopicMidpoint: midpoint }) });
  gpu.step();
  gpu.step();
  gpu.destroy();
  return f;
}

test('a World and a GpuSolver3D with gyroscopicMidpoint false log exactly what they do without it; on, only solve modules differ', async () => {
  type Run = (midpoint?: boolean) => Promise<ReturnType<typeof fakeDevice>>;
  const scenarios: [string, Run][] = [
    ...Object.entries(WORLDS).map(([name, [storage, extra]]) => [name, (midpoint?: boolean) => world(storage, { ...extra, ...(midpoint === undefined ? {} : { gyroscopicMidpoint: midpoint }) })] as [string, Run]),
    ['solver', async (midpoint?: boolean) => solverLog(midpoint)],
  ];
  for (const [name, run] of scenarios) {
    const plain = await run();
    assert.deepEqual((await run(false)).log, plain.log, `${name}: false`);
    assert.ok(plain.modules.every((code) => !code.includes(MIDPOINT_CALL)), `${name}: no midpoint code`);
    const on = await run(true);
    assert.equal(on.log.length, plain.log.length, name);
    for (let k = 0; k < plain.log.length; k++) if (!plain.log[k].startsWith('module ')) assert.equal(on.log[k], plain.log[k], `${name}: line ${k}`);
    let solves = 0;
    for (const [k, code] of on.modules.entries()) {
      const off = plain.modules[k];
      if (!solveModule(off)) {
        assert.equal(code, off, `${name}: module ${k} (not a solve module) is unchanged`);
        continue;
      }
      solves++;
      // The module the default compiled there with the midpoint block added (later rewrites may put their own
      // helpers before it) and the one call swapped
      assert.equal(code.split(GYROSCOPIC_MIDPOINT_WGSL + '\n').length, 2, `${name}: solve module ${k} holds the predictor once`);
      assert.equal(code.replace(GYROSCOPIC_MIDPOINT_WGSL + '\n', '').replace(MIDPOINT_CALL, SPIN_CALL), off, `${name}: solve module ${k}`);
      assert.equal(code.split(MIDPOINT_CALL).length, 2, `${name}: solve module ${k} calls it once`);
    }
    assert.ok(solves >= 2, `${name}: ${solves} solve modules`);
  }
});

test('gyroscopicMidpoint refusals', async () => {
  const scene = new Solver();
  new Rigid(scene, [1, 2, 3], 1, 0.5, [0, 0, 0]);
  const make = (options: object) => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, ...options });
  assert.throws(() => make({ bodyFrameInertia: true, gyroscopicMidpoint: 1 as Any }), /gyroscopicMidpoint must be boolean/);
  assert.throws(() => make({ gyroscopicMidpoint: true }), /gyroscopicMidpoint needs bodyFrameInertia/);
  assert.throws(() => make({ bodyFrameInertia: true, gyroscopicMidpoint: true, shaders: { solve: solveWGSL } }), /needs the built-in solve shaders/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, gyroscopicMidpoint: 'yes' as Any }), /gyroscopicMidpoint must be true or false/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, gyroscopicMidpoint: true }), /gyroscopicMidpoint needs bodyFrameInertia/);
  const gpu = make({ bodyFrameInertia: true, gyroscopicMidpoint: true });
  assert.equal(gpu.gyroscopicMidpoint, true);
  gpu.destroy();
  make({ gyroscopicMidpoint: false }).destroy();
});
