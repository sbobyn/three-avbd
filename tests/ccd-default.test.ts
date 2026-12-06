// `ccd` is on by default (STE-3760, 2026-12-06, the owner's decision; off before). On a recording fake device (no
// GPU, no shader compilation; every buffer, write with its bytes, module, layout, pipeline, bind group and dispatch
// is logged, so equal logs are the same programs given the same inputs):
//   1. `ccd: false` is the default as it was: tests/mesh-variant.test.ts' five scenarios (rigid bodies, native hulls,
//      fixed storage, particles, capsules), built here the same way and run with `ccd: false`, give the fingerprints
//      that file pins for the default World (its REWIND_FINGERPRINTS, lines 162-168 at main b63697c, copied below:
//      the pins the default had before this change). `ccd: null` and `{ minSpeed: 0 }` give the same logs;
//   2. the default is `ccd: true`: the same log as passing it, a different one from `ccd: false`, CCD's modules
//      compiled, `world.ccd` the recommended speed following dt;
//   3. `ccd: false` is accepted at create and by the setter; anything else that is not true, null or `{ minSpeed }`
//      is refused.
// The snapshot rule (a World whose ccd is the default takes the snapshot's),
// SDF collisions (where the default is off) and the bit-for-bit runs are tests-gpu/ccd-default.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { World, type WorldOptions } from '../src/lib/world.ts';

// tests/mesh-variant.test.ts' own recording device, copied: its pins are of this device's log
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const sha = (text: string): string => createHash('sha256').update(text).digest('hex');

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

/** tests/mesh-variant.test.ts' noMeshWorld, line for line. */
async function noMeshWorld(storage: number, extra: Partial<WorldOptions>, capsule: boolean) {
  const f = fakeDevice(storage);
  const world = await World.create({ device: f.device, maxBodies: 64, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0] })!);
  world.addSphere({ radius: 0.2, position: [0, 1, 1] });
  if (capsule) world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [-2, 1, 0] });
  else world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
  world.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  const paddle = world.addBox({ size: [1, 0.2, 1], position: [3, 0.1, 0], fixed: true })!;
  if (extra.maxParticles) world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
  world.step();
  void world.raycasts([{ origin: [0, 5, 0], direction: [0, -1, 0] }, { origin: [3, 5, 0], direction: [0, -1, 0], maxDistance: 2 }]);
  paddle.moveTo([3.5, 0.1, 0]);
  world.update(3 / 60);
  world.step({ reuseManifolds: true });
  world.solver.params.deepestBoxWitness = true;
  world.step();
  world.solver.params.deepestBoxWitness = false;
  boxes[2].remove();
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
  world.update(2 / 60);
  void world.raycast([0, 5, 0], [0, -1, 0]);
  world.destroy();
  return f;
}

const SCENARIOS: Record<string, [number, Partial<WorldOptions>, boolean]> = {
  'adaptive, 8 storage buffers': [8, {}, false],
  'adaptive, 9 storage buffers (native hulls)': [9, {}, false],
  'fixed storage, 9 storage buffers': [9, { storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } }, false],
  'particles, 8 storage buffers': [8, { maxParticles: 16 }, false],
  'capsules and particles, 8 storage buffers': [8, { maxParticles: 16 }, true],
};

/** The default World's fingerprints before this change: tests/mesh-variant.test.ts REWIND_FINGERPRINTS at main b63697c. */
const DEFAULT_BEFORE: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['33d6902aab7a8dff1e998b1e944a33dde12f95dbb250d517ccc980e4978bc259', 3052],
  'adaptive, 9 storage buffers (native hulls)': ['4b62c3b9a3e313e800aba923d014c2f688f5f5fadd24a945f6099db08d7cb04e', 3057],
  'fixed storage, 9 storage buffers': ['432d85d2faa894393f06a3003950716d807d5990132c4c3e7560ac1f96f0db99', 2964],
  'particles, 8 storage buffers': ['8b35dd2c0375d9d250040e51340912c2af54d7179be8c2d99a6d82b167fc4f97', 4939],
  'capsules and particles, 8 storage buffers': ['e75cb0663e4e59384e7fd4563fd3825367a58136c31d721b18af2a7cd208a9e9', 4943],
};

test('ccd: false is the default as it was: the fingerprints pinned for the default World before the change', async () => {
  const got: Record<string, [string, number]> = {};
  for (const [name, [storage, extra, capsule]] of Object.entries(SCENARIOS)) {
    const { log } = await noMeshWorld(storage, { ...extra, ccd: false }, capsule);
    got[name] = [sha(log.join('\n')), log.length];
    assert.deepEqual((await noMeshWorld(storage, { ...extra, ccd: null }, capsule)).log, log, `${name}: ccd null`);
    assert.deepEqual((await noMeshWorld(storage, { ...extra, ccd: { minSpeed: 0 } }, capsule)).log, log, `${name}: minSpeed 0`);
  }
  assert.deepEqual(got, DEFAULT_BEFORE);
});

test('the default is ccd: true: the same log as passing it, CCD compiled, the recommended speed following dt', async () => {
  for (const [name, [storage, extra, capsule]] of Object.entries(SCENARIOS)) {
    const { log } = await noMeshWorld(storage, extra, capsule);
    assert.deepEqual((await noMeshWorld(storage, { ...extra, ccd: true }, capsule)).log, log, `${name}: default is ccd true`);
    assert.notDeepEqual((await noMeshWorld(storage, { ...extra, ccd: false }, capsule)).log, log, `${name}: differs from ccd false`);
    assert.ok(log.some((l) => l.startsWith('module ') && l.includes('fn ccdTurnCheck(')), `${name}: the turn module`);
  }
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 4 });
  assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
  world.dt = 1 / 120;
  assert.deepEqual(world.ccd, { minSpeed: 0.08 * 120 });
  world.destroy();
});

test('ccd: false at create and on the setter turns it off, and a chosen ccd is not the default any more', async () => {
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 4, ccd: false });
  assert.equal(world.ccd, null);
  world.ccd = true;
  assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
  world.ccd = false;
  assert.equal(world.ccd, null);
  world.destroy();
  await assert.rejects(World.create({ device: fakeDevice(8).device, maxBodies: 4, ccd: 'on' as unknown as boolean }), /must be true, false, \{ minSpeed \} or null/);
});
