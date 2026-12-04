// Break and yield thresholds as torques (STE-3338, 2026-12-04; JointOptions.breakTorque, yieldTorque), on a
// recording fake device (no GPU): the record's threshold word is the torque over the torque arm as written
// (f32), for fixed joints, hinges and swing-twist limits; a World without them writes what it did (the
// fake-device fingerprints of tests/*-variant.test.ts and tests/world-*.test.ts pass unedited); and what
// they refuse. The applied-torque behaviour is in tests-gpu/break-torque.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { J_LAM_ANG, J_LAM_LIN, J_YIELD, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type JointOptions, World } from '../src/lib/world.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** A device that keeps what is written to the joint buffer, as floats by byte offset. */
function fakeDevice() {
  const joints = new Map<number, number>();
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: 8, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff = 0, size?: number) {
        if (b.label !== 'joints 3d') return;
        const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
        const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        const slice = bytes.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
        const f = new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength >> 2);
        f.forEach((v, i) => joints.set(off + 4 * i, v));
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) }),
    createBindGroupLayout: (d: Any) => ({ label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => ({ code: d.code }),
    createComputePipeline: (d: Any) => ({ label: d.label, entryPoint: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, joints };
}

test('breakTorque and yieldTorque: the record holds the torque over the torque arm as written, on every joint kind', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  const box = (x: number, side: number, fixed = false) => world.addBox({ size: [side, side, side], position: [x, 0, 0], ...(fixed ? { fixed: true } : {}) })!;
  const a = box(0, 0.3, true), b = box(1, 0.5), c = box(2, 1.2), d = box(4, 0.2);
  const fixed = world.addJoint(a, b, { type: 'fixed', breakTorque: 7, yieldTorque: 3 });
  const hinge = world.addJoint(b, c, { type: 'hinge', axisA: [0, 0, 1], breakTorque: 11 });
  const cone = world.addJoint(c, d, { type: 'ball', swingTwist: { axisA: [1, 0, 0], swing: 0.5 }, breakTorque: 5 });
  const plain = world.addJoint(a, d, { type: 'fixed', breakForce: 9 });
  world.step();
  const word = (slot: number, k: number) => f.joints.get((slot * JOINT_FLOATS + k) * 4)!;
  for (const [j, torque, yieldTorque] of [[fixed, 7, 3], [hinge, 11, undefined], [cone, 5, undefined]] as const) {
    const L = word(j.slot, J_LAM_ANG + 3);
    const sa = j.a.size, sb = j.b.size;
    assert.equal(L, Math.fround((sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2), `${j.type} arm`);
    assert.equal(word(j.slot, J_LAM_LIN + 3), Math.fround(torque / L), `${j.type} break word`);
    if (yieldTorque !== undefined) assert.equal(word(j.slot, J_YIELD), Math.fround(yieldTorque / L), `${j.type} yield word`);
  }
  // A force threshold is written as it was
  assert.equal(word(plain.slot, J_LAM_LIN + 3), 9);
  assert.equal(fixed.breakTorque, 7);
  assert.equal(fixed.breakForce, Infinity);
  assert.equal(plain.breakTorque, Infinity);
  world.destroy();
});

test('breakTorque and yieldTorque: what they refuse', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  const bad: [JointOptions, RegExp][] = [
    [{ breakTorque: -1 }, /breakTorque is a torque of at least 0/],
    [{ breakTorque: NaN }, /breakTorque is a torque of at least 0/],
    [{ breakTorque: 1, breakForce: 1 }, /set the same limit/],
    [{ breakTorque: 1, breakOnPull: true }, /cannot break on the pull/],
    [{ type: 'hinge', axisA: [0, 0, 1], breakTorque: 1, breakOnPull: true }, /cannot break on the pull/],
    [{ type: 'ball', breakTorque: 1 }, /without swingTwist has no angle lock/],
    [{ yieldTorque: -1 }, /yieldTorque is a torque of at least 0/],
    [{ yieldTorque: 1, yieldForce: 1 }, /set the same limit/],
    [{ yieldTorque: 1, breakForce: 2 }, /mixes units/],
    [{ type: 'ball', yieldTorque: 1 }, /'yieldTorque'/],
    [{ type: 'hinge', axisA: [0, 0, 1], yieldTorque: 1 }, /neither yields nor bends/],
    [{ type: 'ball', swingTwist: { axisA: [1, 0, 0], swing: 0.5 }, yieldTorque: 1 }, /no angle lock to bend/],
  ];
  for (const [options, message] of bad) assert.throws(() => world.addJoint(a, b, options), message, JSON.stringify(options));
  // breakBend takes yieldTorque as it takes yieldForce
  world.addJoint(a, b, { yieldTorque: 1, breakTorque: 3, breakBend: 0.5 });
  world.destroy();
});
