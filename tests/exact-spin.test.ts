// Exact spin (STE-3698, docs/API.md "Exact spin"), without a GPU:
//   - the reference's free spin: by default it decays as upstream avbd-demo3d's (1/ω² − 1/ω0² = n h²/4, whatever
//     the iteration count); with Solver.exactSpin it keeps its rate; exactSpin inverts qaddv;
//   - the WGSL rewrite: off, every built-in solve module is returned as it is; on, each holds the exact update once
//     and not the default one; a module without the line is refused;
//   - on a recording fake device (the pattern of tests/body-frame-inertia-variant.test.ts): a World or GpuSolver3D
//     with the option false logs exactly what one without it does; on, the log differs in solve module texts only,
//     each the rewrite of the module the default compiled there; what the option refuses.
// GPU behaviour is in tests-gpu/exact-spin.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { exactSpinWGSL } from '../src/avbd3d/gpu/wgsl-exact-spin.ts';
import { tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { DIRECT_PRIMAL_WGSL, nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { qaddv, qnormalize, quat, vec3 } from '../src/avbd3d/ref/math.ts';
import { exactSpin, Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const AXIS = [1, 2, 3].map((v) => v / Math.hypot(1, 2, 3));

/** A free cube of the reference spinning at w0 along AXIS, no gravity: |ω|/w0 after 1 s and 10 s. */
function freeSpin(hz: number, iterations: number, w0: number, exact: boolean): [number, number] {
  const s = new Solver();
  s.dt = 1 / hz;
  s.iterations = iterations;
  s.gravity = 0;
  s.exactSpin = exact;
  const b = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 3]);
  b.velocityAng.set(AXIS.map((v) => v * w0));
  const out: number[] = [];
  for (let n = 1; n <= 10 * hz; n++) {
    s.step();
    if (n === hz || n === 10 * hz) out.push(Math.hypot(...b.velocityAng) / w0);
  }
  return [out[0], out[1]];
}

test('the reference: a free spin decays as upstream by default and keeps its rate with exactSpin', () => {
  // Bounds stated before measuring (f64): the default within 1e-9 of 1 / √(1 + ω0² n h² / 4); exactSpin within 1e-9 of 1
  for (const hz of [60, 120]) {
    for (const w0 of [2, 10]) {
      for (const iterations of [1, 4, 10, 20]) {
        const [one, ten] = freeSpin(hz, iterations, w0, false);
        const decay = (n: number) => 1 / Math.sqrt(1 + (w0 * w0 * n) / (4 * hz * hz));
        assert.ok(Math.abs(one - decay(hz)) < 1e-9 && Math.abs(ten - decay(10 * hz)) < 1e-9, `${hz} Hz ${w0} rad/s ${iterations}: ${one} ${ten}`);
        const [a, b] = freeSpin(hz, iterations, w0, true);
        assert.ok(Math.abs(a - 1) < 1e-9 && Math.abs(b - 1) < 1e-9, `exact ${hz} Hz ${w0} rad/s ${iterations}: ${a} ${b}`);
      }
    }
  }
});

test('exactSpin inverts qaddv below a turn of 120° in a step, and is bounded at 4/dt past it', () => {
  const dt = 1 / 60;
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let k = 0; k < 200; k++) {
    const q = qnormalize(quat(), [rand(), rand(), rand(), rand()]);
    const dir = qnormalize(quat(), [rand(), rand(), rand(), 0]);
    const rate = Math.abs(rand()) * 200; // below 2 √3 / dt = 207.8 rad/s
    const w = [dir[0] * rate, dir[1] * rate, dir[2] * rate];
    const to = qaddv(quat(), q, [w[0] * dt, w[1] * dt, w[2] * dt]);
    const got = exactSpin(vec3(), to, q, dt);
    // Either sign of the stored quaternion reads the same
    const flipped = exactSpin(vec3(), to.map((v) => -v), q, dt);
    for (let i = 0; i < 3; i++) {
      assert.ok(Math.abs(got[i] - w[i]) < 1e-9 * Math.max(1, rate), `${k}: ${got} for ${w}`);
      assert.ok(Math.abs(flipped[i] - w[i]) < 1e-9 * Math.max(1, rate), `${k} flipped`);
    }
  }
  // A half turn in one step: 4/dt, not a division by zero
  const half = exactSpin(vec3(), [1, 0, 0, 0], [0, 0, 0, 1], dt);
  assert.deepEqual([...half], [4 / dt, 0, 0]);
});

const solveModule = (code: string) => code.includes('fn updateVelocities(');
const DEFAULT_LINE = '    bodies[i].angVel = vec4f(qsub(bodies[i].rot, bodies[i].initialRot) / params.dt, bodies[i].angVel.w);\n';
const EXACT_LINE = 'bodies[i].angVel = vec4f(near.xyz * (2.0 / max(near.w, 0.5)) / params.dt, bodies[i].angVel.w);';

/** Every built-in solve module's text, as named. */
function solveModules(): [string, string][] {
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
  return out;
}

test('the rewrite: off returns every module as it is; on, every solve module holds the exact update once; refusals', () => {
  for (const [name, code] of solveModules()) {
    assert.equal(exactSpinWGSL(code, false), code, name);
    assert.ok(solveModule(code), name);
    const on = exactSpinWGSL(code, true);
    assert.equal(on.split(EXACT_LINE).length, 2, name);
    assert.ok(!on.includes(DEFAULT_LINE), name);
    const exact = /\n {4}\/\/ Exact spin[^\n]*\n {4}let q0[^\n]*\n {4}let q1[^\n]*\n {4}let close[^\n]*\n {4}let difference[^\n]*\n {4}let near[^\n]*\n {4}bodies\[i\]\.angVel = vec4f\(near[^\n]*\n/;
    assert.equal(on.replace(exact, '\n' + DEFAULT_LINE), code, `${name}: nothing else changes`);
  }
  assert.throws(() => exactSpinWGSL(solveWGSL.replace(DEFAULT_LINE, ''), true), /exactSpinWGSL: the solve module holds updateVelocities' angular velocity 0 times/);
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

/** A World with boxes, a sphere, a capsule or a hull, joints (a hinge and swing-twist limits), particles when it has a region. */
async function world(storage: number, extra: Partial<WorldOptions>) {
  const f = fakeDevice(storage);
  const w = await World.create({ device: f.device, maxBodies: 64, ...extra });
  w.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2, 3].map((i) => w.addBox({ size: [0.2, 0.2, 0.8], position: [i * 0.6, 0.5, 0], angularVelocity: [0, 2, 0] })!);
  w.addSphere({ radius: 0.2, position: [0, 1, 1] });
  if (storage === 9) w.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
  else w.addCapsule({ radius: 0.1, halfLength: 0.3, position: [2, 1, 0] });
  w.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  w.addJoint(boxes[1], boxes[2], { type: 'hinge', axisA: [0, 0, 1], anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], limits: [-1, 1] });
  w.addJoint(boxes[2], boxes[3], { type: 'ball', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], swingTwist: { axisA: [1, 0, 0], swing: 0.6, twist: [-0.4, 0.4] } });
  if (extra.maxParticles) {
    const set = w.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 })!;
    w.addDistanceConstraints([[{ set, index: 0 }, { body: boxes[3], anchor: [0, 0, 0.4] }]], { stiffness: 'hard' });
  }
  w.step();
  w.update(3 / 60);
  w.step({ reuseManifolds: true });
  boxes[0].remove();
  w.update(2 / 60);
  w.destroy();
  return f;
}

const WORLDS: Record<string, [number, Partial<WorldOptions>]> = {
  'joints and capsule, 8 storage buffers': [8, {}],
  'joint tuning, body-frame inertia, position precision and native hull, 9 storage buffers': [9, { joints: { alpha: 0.9, loadPenalty: 1 }, bodyFrameInertia: true, positionPrecision: 'compensated' }],
  'particles and direct primal, 8 storage buffers': [8, { maxParticles: 16, dispatch: { directPrimal: true } }],
};

/** A GpuSolver3D over a reference scene with a rigid distance element, a joint and a particle, stepped twice. */
function solverLog(exact?: boolean) {
  const f = fakeDevice(8);
  const scene = new Solver();
  const ground = new Rigid(scene, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const a = new Rigid(scene, [0.2, 0.8, 0.2], 1, 0.5, [0, 0, 1]);
  const b = new Rigid(scene, [0.8, 0.2, 0.2], 1, 0.5, [1, 0, 1]);
  new Joint(scene, ground, a, [0, 0, 2], [0, 0.4, 0]);
  new DistanceConstraint(scene, a, b, [0, -0.4, 0], [0.4, 0, 0], Infinity);
  new Particle(scene, 0.1, 0.05, [0, 2, 2]);
  const gpu = new GpuSolver3D(f.device, scene, { spatialSort: false, bodyCapacity: 512, hulls: false, directPrimal: true, ...(exact === undefined ? {} : { exactSpin: exact }) });
  gpu.step();
  gpu.step();
  gpu.destroy();
  return f;
}

test('a World and a GpuSolver3D with exactSpin false log exactly what they do without it; on, only solve modules differ', async () => {
  const scenarios: [string, (exact?: boolean) => Promise<ReturnType<typeof fakeDevice>>][] = [
    ...Object.entries(WORLDS).map(([name, [storage, extra]]) => [name, (exact?: boolean) => world(storage, { ...extra, ...(exact === undefined ? {} : { exactSpin: exact }) })] as [string, (exact?: boolean) => Promise<ReturnType<typeof fakeDevice>>]),
    ['solver', async (exact?: boolean) => solverLog(exact)],
  ];
  for (const [name, run] of scenarios) {
    const plain = await run();
    assert.deepEqual((await run(false)).log, plain.log, `${name}: false`);
    assert.ok(plain.modules.every((code) => !code.includes(EXACT_LINE)), `${name}: no exact spin code`);
    const on = await run(true);
    assert.equal(on.log.length, plain.log.length, name);
    for (let k = 0; k < plain.log.length; k++) if (!plain.log[k].startsWith('module ')) assert.equal(on.log[k], plain.log[k], `${name}: line ${k}`);
    assert.equal(on.modules.length, plain.modules.length, name);
    let solves = 0;
    for (const [k, code] of on.modules.entries()) {
      const off = plain.modules[k];
      if (!solveModule(off)) {
        assert.equal(code, off, `${name}: module ${k} (not a solve module) is unchanged`);
        continue;
      }
      solves++;
      const base = off.endsWith(DIRECT_PRIMAL_WGSL) ? off.slice(0, -DIRECT_PRIMAL_WGSL.length) : off;
      assert.equal(code, exactSpinWGSL(base, true) + off.slice(base.length), `${name}: solve module ${k}`);
    }
    assert.ok(solves >= 2, `${name}: ${solves} solve modules`);
  }
});

test('exactSpin refusals', async () => {
  const scene = new Solver();
  new Rigid(scene, [1, 1, 1], 1, 0.5, [0, 0, 0]);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, exactSpin: 1 as Any }), /exactSpin must be boolean/);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, exactSpin: true, shaders: { solve: solveWGSL } }), /exactSpin needs the built-in solve shaders/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, exactSpin: 'yes' as Any }), /exactSpin must be true or false/);
  const gpu = new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, exactSpin: true });
  assert.equal(gpu.exactSpin, true);
  gpu.destroy();
});
