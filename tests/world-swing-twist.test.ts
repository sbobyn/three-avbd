// Swing-twist limits' host side (STE-3697), on the recording fake device of tests/world-hinge.test.ts
// (no GPU, no shader compilation):
//   - the swing-twist rows are a solve variant: the default and hinge modules hold none of them, and a
//     World compiles the swing-twist module only when its first limited ball joint is added (a World
//     without one is pinned to origin/main by tests/world-particles.test.ts's fingerprints, unedited);
//   - with hinges too, the module holds both, compiled at whichever comes second;
//   - validation: what addJoint refuses, what it reads back; SDF collisions refuse limited ball joints.
// GPU behaviour is in tests-gpu/swing-twist.gpu.test.ts and tests-gpu/world-swing-twist.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/world.ts';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { SwingTwist, swingTwistFrame } from '../src/avbd3d/ref/swing-twist.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number) => log.push(`group ${i}`),
    dispatchWorkgroups: (x: number) => log.push(`d ${x}`),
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
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), { code: d.code }),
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
  return { device: device as GPUDevice, log };
}

const FIXED = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;

const modules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));

test('the swing-twist rows are a variant: absent from the default and hinge modules, inserted whole when enabled', () => {
  assert.equal(solveWGSLFor('none', false, false, false), solveBodyAuxWGSL);
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const sensorProof of [false, true]) {
      for (const hinge of [false, true]) {
        const off = solveWGSLFor(distance, hinge, sensorProof, false);
        const on = solveWGSLFor(distance, hinge, sensorProof, true);
        // The 3-argument call (every caller before STE-3697) is the module without the rows
        assert.equal(solveWGSLFor(distance, hinge, sensorProof), off);
        assert.ok(!off.includes('T_SWING_TWIST') && on.includes('T_SWING_TWIST') && on.length > off.length, `${distance} ${sensorProof} ${hinge}`);
        for (const fn of ['fn warmStartSwingTwist', 'fn addSwingTwistRows', 'fn dualSwingTwist', 'fn stEval']) assert.ok(on.includes(fn), fn);
        // The angle helpers once, with or without the hinge's
        assert.equal(on.split('fn wrapAngle(').length, 2);
        assert.equal(on.includes('T_HINGE'), hinge);
      }
    }
  }
});

const cone = { swingTwist: { axisA: [0, -1, 0] as [number, number, number], swing: 0.6, twist: [-0.4, 0.4] as [number, number] } };

/** A World with a ball joint, stepped; then `second` added, stepped; then `third`, stepped. */
async function scenario(second: object, third: object, extra: object = {}) {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768); INDIRECT the
  // pre-2026-12-11 dispatch encoding (STE-3690: the direct variants would add modules; `extra.dispatch` replaces it)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, ...INDIRECT, ...extra });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  const c = world.addBox({ size: [1, 1, 1], position: [2, 0, 0] })!;
  world.addJoint(a, b, { type: 'ball' });
  world.step();
  const marks = [f.log.length];
  assert.equal(world.capabilities.swingTwist, true);
  world.addJoint(b, c, second);
  world.step();
  marks.push(f.log.length);
  world.addJoint(a, c, third);
  world.step();
  world.destroy();
  return [f.log.slice(0, marks[0]), f.log.slice(marks[0], marks[1]), f.log.slice(marks[1])];
}

const limitedBall = { type: 'ball', ...cone };
const plainBall = { type: 'ball' };
const hinge = { type: 'hinge', axisA: [0, 0, 1], limits: [-1, 1] };

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. Each test below
// asserts, with the opt-outs (OPT_OUT), the module texts it asserted before, and by default their guarded variants.
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const guarded = (code: string) => stabilityWGSL(code, { updateGuard: true });
test('a World compiles the swing-twist module only once its first limited ball joint is added', async () => {
  for (const optOut of [true, false]) for (const defaults of [{}, { storage: FIXED }]) {
    const guard = optOut ? (code: string) => code : guarded;
    const variant = guard(solveWGSLFor('none', false, false, true));
    const storage = optOut ? { ...defaults, ...OPT_OUT } : defaults;
    const [before, first, second] = await scenario(limitedBall, limitedBall, storage);
    const [, controlFirst, controlSecond] = await scenario(plainBall, limitedBall, storage);
    assert.ok(modules(before).includes(guard(solveBodyAuxWGSL)) && modules(before).every((m) => !m.includes('T_SWING_TWIST')));
    // The first limited ball joint compiles the variant, once, and rebuilds the solve pipelines on it
    assert.deepEqual(modules(first).filter((m) => m.includes('T_SWING_TWIST')), [variant, movingSupportWGSL(variant)]); // until 2026-12-08 (STE-3773, moving support default): [variant]
    assert.deepEqual(modules(second).filter((m) => m.includes('T_SWING_TWIST')), []);
    assert.deepEqual(modules(controlFirst).filter((m) => m.includes('T_SWING_TWIST')), [], 'control: a plain ball joint compiles nothing new');
    assert.deepEqual(modules(controlSecond).filter((m) => m.includes('T_SWING_TWIST')), [variant, movingSupportWGSL(variant)], 'control: at its first limited ball joint'); // until 2026-12-08 (STE-3773, moving support default): [variant]
    const pipelines = first.filter((l) => l.startsWith('pipeline ')).map((l) => l.split(' ').at(-1));
    for (const entry of ['warmStartJoints', 'warmStartBodies', 'primal', 'dual', 'updateVelocities', 'primalSparse']) assert.ok(pipelines.includes(entry), `${entry} rebuilt`);
    // Every other module is what the same World with a plain ball joint there compiles
    const others = (log: string[]) => modules(log).filter((m) => !m.includes('T_SWING_TWIST'));
    assert.deepEqual(others([...first, ...second]), others([...controlFirst, ...controlSecond]));
    // A plain ball joint writes a T_JOINT record and the same buffers as before
    const writes = (log: string[]) => log.filter((l) => l.startsWith('w ') || l.startsWith('buf '));
    assert.deepEqual(writes(controlFirst).length, writes(first).length);
  }
});

test('hinges and swing-twist limits together: the module holds both, whichever comes first', async () => {
  for (const optOut of [true, false]) {
    const guard = optOut ? (code: string) => code : guarded;
    const extra = optOut ? OPT_OUT : {};
    const both = guard(solveWGSLFor('none', true, false, true));
    const [, hingeFirst, thenLimited] = await scenario(hinge, limitedBall, extra);
    assert.deepEqual(modules(hingeFirst).filter((m) => m.includes('T_HINGE') || m.includes('T_SWING_TWIST')), [guard(solveWGSLFor('none', true)), movingSupportWGSL(guard(solveWGSLFor('none', true)))]); // until 2026-12-08 (STE-3773, moving support default): [guard(solveWGSLFor('none', true))]
    assert.deepEqual(modules(thenLimited).filter((m) => m.includes('T_SWING_TWIST')), [both, movingSupportWGSL(both)]); // until 2026-12-08 (STE-3773, moving support default): [both]
    const [, limitedFirst, thenHinge] = await scenario(limitedBall, hinge, extra);
    assert.deepEqual(modules(limitedFirst).filter((m) => m.includes('T_HINGE') || m.includes('T_SWING_TWIST')), [guard(solveWGSLFor('none', false, false, true)), movingSupportWGSL(guard(solveWGSLFor('none', false, false, true)))]); // until 2026-12-08 (STE-3773, moving support default): [guard(solveWGSLFor('none', false, false, true))]
    assert.deepEqual(modules(thenHinge).filter((m) => m.includes('T_HINGE')), [both, movingSupportWGSL(both)]); // until 2026-12-08 (STE-3773, moving support default): [both]
  }
});

test('direct primal dispatch recompiles on the variant too', async () => {
  for (const optOut of [true, false]) {
    const [, first] = await scenario(limitedBall, plainBall, { dispatch: { directPrimal: true }, ...(optOut ? OPT_OUT : {}) });
    const variant = solveWGSLFor('none', false, false, true);
    const direct = modules(first).filter((m) => m.includes('fn primalDirect'));
    assert.equal(direct.length, 1);
    assert.ok(direct[0].startsWith(optOut ? variant : guarded(variant)), 'the direct variant is the swing-twist module with the direct primal');
  }
});

test('joint tuning (WorldOptions.joints) tunes the swing-twist variant as it does the others', async () => {
  // α in the warm start, the primal (through addJoint) and the dual alike; the load floor on the ball rows
  const joints = { alpha: 0.9, loadPenalty: 0.5 };
  const tuned = tuneJointsWGSL(solveWGSLFor('none', false, false, true), checkJointTuning(joints, 'test'));
  const [before, first] = await scenario(limitedBall, hinge, { joints, ...OPT_OUT });
  assert.ok(modules(before).every((m) => !m.includes('T_SWING_TWIST')));
  assert.deepEqual(modules(first).filter((m) => m.includes('T_SWING_TWIST')), [tuned, movingSupportWGSL(tuned)]); // until 2026-12-08 (STE-3773, moving support default): [tuned]
  const [, plain] = await scenario(limitedBall, hinge, { joints });
  assert.deepEqual(modules(plain).filter((m) => m.includes('T_SWING_TWIST')), [guarded(tuned), movingSupportWGSL(guarded(tuned))], 'default: the guarded variant'); // until 2026-12-08 (STE-3773, moving support default): [guarded(tuned)]
  const part = (from: string, to: string) => tuned.slice(tuned.indexOf(from), tuned.indexOf(to));
  assert.ok(part('fn warmStartSwingTwist', 'fn addSwingTwistRows').includes('let decay = JOINT_ALPHA * params.gamma;'));
  assert.ok(part('fn warmStartSwingTwist', 'fn addSwingTwistRows').includes('jointLoadFloor(k.lamLin.xyz * decay)'));
  assert.ok(tuned.slice(tuned.indexOf('fn dualSwingTwist')).includes('let alpha = JOINT_ALPHA;'));
  assert.ok(!part('fn warmStartSwingTwist', 'fn addSwingTwistRows').includes('params.alpha'));
});

test('addJoint refuses what swing-twist limits cannot be, and reads the limits back', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0] })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  const ball = (swingTwist: unknown, extra: object = {}) => () => world.addJoint(a, b, { type: 'ball', swingTwist, ...extra } as never);
  const bad: [unknown, RegExp][] = [
    [{ swing: 0.5 }, /axisA/],
    [{ axisA: [0, 0, 0], swing: 0.5 }, /axisA/],
    [{ axisA: [0, 1, Number.NaN], swing: 0.5 }, /axisA/],
    [{ axisA: [0, 1, 0] }, /give swing or twist/],
    [{ axisA: [0, 1, 0], swing: 0 }, /half-angles are in \(0, π\)/],
    [{ axisA: [0, 1, 0], swing: Math.PI }, /half-angles/],
    [{ axisA: [0, 1, 0], swing: -0.5 }, /half-angles/],
    [{ axisA: [0, 1, 0], swing: [0.5, 4] }, /half-angles/],
    [{ axisA: [0, 1, 0], swing: [0.5] }, /half-angle or \[about y, about z\]/],
    [{ axisA: [0, 1, 0], swing: Number.NaN }, /half-angles/],
    [{ axisA: [0, 1, 0], twist: [1, -1] }, /limits are angles inside/],
    [{ axisA: [0, 1, 0], twist: [-4, 0] }, /limits are angles inside/],
    [{ axisA: [0, 1, 0], twist: [0, Math.PI] }, /limits are angles inside/],
    [{ axisA: [0, 1, 0], twist: [0, 1, 2] }, /\[lower, upper\]/],
    [{ axisA: [0, 1, 0], swing: 0.5, swingAxisA: [0, 2, 0] }, /lies along axisA/],
    [{ axisA: [0, 1, 0], swing: 0.5, swingAxisA: [0, 0, 0] }, /swingAxisA/],
    [null, /swingTwist is/],
  ];
  for (const [limits, message] of bad) assert.throws(ball(limits), message, JSON.stringify(limits));
  assert.throws(() => world.addJoint(a, b, { type: 'fixed', swingTwist: cone.swingTwist }), /for ball joints/);
  assert.throws(() => world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1], swingTwist: cone.swingTwist }), /for ball joints/);
  assert.throws(() => world.addJoint(a, b, { swingTwist: cone.swingTwist }), /for ball joints/);
  assert.throws(ball(cone.swingTwist, { yieldForce: 1 }), /yieldForce/);
  assert.throws(ball(cone.swingTwist, { breakForce: -1 }), /breakForce/);
  assert.throws(ball(cone.swingTwist, { rest: [0, 0, 0, 0] }), /rotation/);
  // Without limits a ball joint still refuses a rest, as before
  assert.throws(() => world.addJoint(a, b, { type: 'ball', rest: [0, 0, 0, 1] }), /no angle lock/);
  const j = world.addJoint(a, b, { type: 'ball', swingTwist: { axisA: [0, -2, 0], swingAxisA: [1, 0.5, 0], swing: [0.8, 0.3], twist: [-Infinity, 0.5] }, breakForce: 50 });
  assert.equal(j.type, 'ball');
  const st = j.swingTwist!;
  assert.deepEqual(st.axisA, [0, -1, 0]);
  // swingAxisA made perpendicular to the axis and unit
  assert.ok(Math.abs(st.swingAxisA[0] - 1) < 1e-12 && Math.abs(st.swingAxisA[1]) < 1e-12 && Math.abs(st.swingAxisA[2]) < 1e-12, `${st.swingAxisA}`);
  assert.deepEqual(st.swing, [0.8, 0.3]);
  assert.deepEqual(st.twist, [-Infinity, 0.5]);
  assert.equal(j.breakForce, 50);
  assert.ok(Object.isFrozen(st) && Object.isFrozen(st.swing));
  assert.deepEqual(world.addJoint(a, b, { type: 'ball', swingTwist: { axisA: [1, 0, 0], swing: 0.4 } }).swingTwist!.swing, [0.4, 0.4]);
  assert.equal(world.addJoint(a, b, { type: 'ball', swingTwist: { axisA: [1, 0, 0], twist: [-1, 1] } }).swingTwist!.swing, null);
  assert.equal(world.addJoint(a, b, { type: 'ball' }).swingTwist, null);
  world.destroy();
});

test('SDF collisions refuse limited ball joints', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0] })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  world.addJoint(a, b, { type: 'ball', ...cone });
  await assert.rejects(world.enableSdfCollisions(), /swing-twist limits/);
  world.destroy();
});

test('a custom solve module refuses swing-twist joints, from the reference or appended', () => {
  const scene = (limited: boolean) => {
    const ref = new Solver();
    const a = new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
    const b = new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, -1.2]);
    if (limited) new SwingTwist(ref, a, b, [0, 0, -0.6], [0, 0, 0.6], swingTwistFrame([0, 0, -1]));
    return ref;
  };
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene(true), { bodyCapacity: 8, shaders: { solve: solveWGSL } }), /no swing-twist rows/);
  const custom = new GpuSolver3D(fakeDevice().device, scene(false), { bodyCapacity: 8, shaders: { solve: solveWGSL } });
  const spec = { a: 0, b: 1, rA: [0, 0, -0.6], rB: [0, 0, 0.6], frame: swingTwistFrame([0, 0, -1]), rest: [0, 0, 0, 1], swing: [0.5, 0.5] as const };
  assert.throws(() => custom.appendSwingTwists([spec]), /no swing-twist rows/);
  assert.equal(custom.jointCount, 0);
  // The solver checks every spec before any slot is taken
  const built = new GpuSolver3D(fakeDevice().device, scene(false), { bodyCapacity: 8 });
  assert.throws(() => built.appendSwingTwists([spec, { ...spec, swing: [0.5, 3.5] as const }]), /half-angles/);
  assert.throws(() => built.appendSwingTwists([{ ...spec, lower: 1, upper: 0 }]), /limits/);
  assert.throws(() => built.appendSwingTwists([{ ...spec, b: 0 }]), /two bodies/);
  assert.throws(() => built.appendSwingTwists([{ ...spec, frame: [0, 0, 0, 0] }]), /rotation/);
  assert.equal(built.jointCount, 0);
  assert.equal(built.swingTwistCode, false);
  assert.deepEqual(built.appendSwingTwists([spec]), [0]);
  assert.equal(built.swingTwistCode, true);
});
