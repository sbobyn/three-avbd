// Joints placed with an initial penalty (STE-3664, 2026-12-04; WorldOptions.joints.initialPenalty,
// JointSpec.initialPenalty, the reference Joint's `initialPenalty`), with no GPU: what the record holds as
// placed, that only fixed and ball joints take it, that a World with it compiles exactly the shaders a World
// without it does (it is written by the host), what is refused, and the reference's first warm start. The
// behaviour on the GPU, against the reference and on the collapse building, is in
// tests-gpu/joint-initial-penalty.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { J_PEN_LIN, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { PENALTY_MAX, PENALTY_MIN, Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint as RefJoint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** The shared fake device, keeping the joint buffer's writes (floats by byte offset) and every shader module's code. */
function recordingDevice() {
  const device = fakeDevice() as Any;
  const joints = new Map<number, number>();
  const modules: string[] = [];
  device.queue.writeBuffer = (b: Any, off: number, data: Any, dOff = 0, size?: number) => {
    if (b.label !== 'joints 3d') return;
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    const slice = bytes.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
    new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength >> 2).forEach((v, i) => joints.set(off + 4 * i, v));
  };
  const create = device.createShaderModule;
  device.createShaderModule = (d: Any) => {
    modules.push(d.code);
    return create(d);
  };
  return { device: device as GPUDevice, joints, modules };
}

/** One World of every joint kind, stepped once: the pull-row penalties as written, and the shaders compiled. */
async function everyKind(joints?: WorldOptions['joints']) {
  const r = recordingDevice();
  const world = await World.create({ device: r.device, maxBodies: 8, ...(joints ? { joints } : {}) });
  const box = (x: number, fixed = false) => world.addBox({ size: [0.5, 0.5, 0.5], position: [x, 0, 0], ...(fixed ? { fixed: true } : {}) })!;
  const a = box(0, true), b = box(1), c = box(2), d = box(3), e = box(4), f = box(5);
  const made = {
    fixed: world.addJoint(a, b, { type: 'fixed' }),
    ball: world.addJoint(b, c, { type: 'ball', breakForce: 100, breakOnPull: true }),
    hinge: world.addJoint(c, d, { type: 'hinge', axisA: [0, 0, 1] }),
    cone: world.addJoint(d, e, { type: 'ball', swingTwist: { axisA: [1, 0, 0], swing: 0.5 } }),
    spring: world.addSpring(e, f, { stiffness: 100 }),
  };
  world.step();
  const pen = (slot: number) => [0, 1, 2].map((k) => r.joints.get((slot * JOINT_FLOATS + J_PEN_LIN + k) * 4)!);
  const written = Object.fromEntries(Object.entries(made).map(([kind, j]) => [kind, { pen: pen(j.slot), initialPenalty: j.initialPenalty }]));
  world.destroy();
  return { written, modules: r.modules };
}

test('initialPenalty: fixed and ball joints are placed with their pull rows at it; nothing else is, and the shaders are the same', async () => {
  const plain = await everyKind();
  const tuned = await everyKind({ initialPenalty: 3e4 });
  for (const kind of ['fixed', 'ball'] as const) {
    assert.deepEqual(tuned.written[kind].pen, [3e4, 3e4, 3e4], `${kind}: pull-row penalty as placed`);
    assert.equal(tuned.written[kind].initialPenalty, 3e4);
    assert.deepEqual(plain.written[kind].pen, [0, 0, 0], `${kind}: without it, as before`);
    assert.equal(plain.written[kind].initialPenalty, 0);
  }
  for (const kind of ['hinge', 'cone', 'spring'] as const) {
    assert.deepEqual(tuned.written[kind].pen, plain.written[kind].pen, `${kind}: untouched`);
    assert.equal(tuned.written[kind].initialPenalty, 0);
  }
  // Written by the host: no variant, the same modules byte for byte (and with the other tuning absent, no tuning header)
  assert.equal(tuned.modules.length, plain.modules.length);
  tuned.modules.forEach((code, i) => assert.equal(code, plain.modules[i], `module ${i}`));
  assert.ok(!tuned.modules.some((code) => code.includes('Joint tuning')));
});

test('initialPenalty: what is refused', async () => {
  for (const bad of [-1, NaN, Infinity, PENALTY_MAX * 2, '1e4' as unknown as number]) {
    await assert.rejects(World.create({ device: fakeDevice(), maxBodies: 4, joints: { initialPenalty: bad } }), /joints\.initialPenalty must be a penalty from 0/, String(bad));
  }
  // The solver's spec, before any slot is taken
  const two = new Solver();
  new Rigid(two, [1, 1, 1], 1, 0.5, [0, 0, 0]);
  new Rigid(two, [1, 1, 1], 1, 0.5, [1, 0, 0]);
  const solver = new GpuSolver3D(fakeDevice(), two);
  assert.throws(() => solver.appendJoints([{ a: 0, b: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0], initialPenalty: -1 }]), /appendJoints: initialPenalty is a penalty from 0/);
  assert.equal(solver.jointCount, 0);
  // The reference refuses before the joint joins the solver
  const ref = new Solver();
  const a = new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  const b = new Rigid(ref, [1, 1, 1], 1, 0.5, [1, 0, 0]);
  const before = ref.forces.length;
  assert.throws(() => new RefJoint(ref, a, b, [0.5, 0, 0], [-0.5, 0, 0], Infinity, 0, Infinity, -1), /initialPenalty is a penalty from 0/);
  assert.equal(ref.forces.length, before);
  assert.equal(a.forces.length + b.forces.length, 0);
});

test('initialPenalty in the reference: its pull rows hold it as made and its first warm start takes γ times it', () => {
  const ref = new Solver();
  const a = new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  const b = new Rigid(ref, [1, 1, 1], 1, 0.5, [1, 0, 0]);
  const plain = new RefJoint(ref, a, b, [0.5, 0, 0], [-0.5, 0, 0], Infinity, 0);
  const tuned = new RefJoint(ref, a, b, [0.5, 0, 0], [-0.5, 0, 0], Infinity, 0, Infinity, 3e4);
  assert.deepEqual([...plain.penaltyLin], [0, 0, 0]);
  assert.deepEqual([...tuned.penaltyLin], [3e4, 3e4, 3e4]);
  plain.initialize();
  tuned.initialize();
  assert.deepEqual([...plain.penaltyLin], [PENALTY_MIN, PENALTY_MIN, PENALTY_MIN]);
  assert.deepEqual([...tuned.penaltyLin], [3e4 * ref.gamma, 3e4 * ref.gamma, 3e4 * ref.gamma]);
  // The angular rows keep the demo's start
  assert.deepEqual([...tuned.penaltyAng], [...plain.penaltyAng]);
});
