// World particles, distance constraints, attachments and kinematic targets' host side (D1-7,
// docs/DEFORMABLES_DESIGN.md §9), on a recording fake device (the pattern of
// tests/particle-collision.test.ts; no GPU, no shader compilation):
//   - a World made without maxParticles and maxTargets (or with both 0) makes, writes, compiles
//     and dispatches exactly what origin/main (b42e0d5) did: SHA-256 fingerprints of the whole
//     recorded log of two scenarios (adaptive and fixed storage), taken there;
//   - what World.create, the capabilities and the new calls refuse, and where;
//   - the particle region's slot allocation and the target records' reuse.
// GPU behaviour is in tests-gpu/world-particles.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { deviceCapabilities, worldCapabilities } from '../src/lib/capabilities.ts';
import * as lib from '../src/lib/index.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';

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

/**
 * A rigid World's life: bodies, a joint, a spring, a world joint, a reporting body, a kinematic
 * move, bare and reusing steps, an update, a removal and a reuse of its slot, then destroy.
 */
async function rigidWorld(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 300, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0], reportContacts: i === 0 })!);
  const ball = world.addSphere({ radius: 0.2, position: [0, 1, 1] })!;
  world.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  world.addSpring(boxes[1], boxes[2], { stiffness: 100 });
  world.addWorldJoint(ball, { anchorWorld: [0, 2, 1] });
  const paddle = world.addBox({ size: [1, 0.2, 1], position: [3, 0.1, 0], fixed: true })!;
  world.step();
  paddle.moveTo([3.5, 0.1, 0]);
  world.update(3 / 60);
  boxes[2].set({ velocity: [1, 0, 0] });
  boxes[1].applyImpulse([0, 1, 0]);
  world.step({ reuseManifolds: true });
  boxes[2].remove();
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
  world.update(2 / 60);
  world.destroy();
  return f.log;
}

/** SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at b42e0d5 (and 5241a95, the same). */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  adaptive: ['ff51f63f845be44f5f67979536bda215b467075425d8bdaf7f49d70b87be8080', 2671],
  fixed: ['24dd4b8dee0d217fca3149ba5cfe7770bda4763d99459b1dcee3deab0d7c33e4', 2656],
};

test('a World without particles or targets makes, writes, compiles and dispatches what origin/main did', async () => {
  for (const [name, storage] of [['adaptive', {}], ['fixed', { storage: FIXED }]] as const) {
    const log = await rigidWorld(storage);
    assert.deepEqual(await rigidWorld(storage), log, `${name}: deterministic`);
    assert.deepEqual([sha(log.join('\n')), log.length], MAIN_FINGERPRINTS[name], name);
    assert.deepEqual(await rigidWorld({ ...storage, maxParticles: 0, maxTargets: 0 }), log, `${name}: maxParticles and maxTargets 0 are their absence`);
  }
});

test('World.create refuses particles and targets on fixed storage, and counts that are not nonnegative integers', async () => {
  for (const extra of [{ maxParticles: 8 }, { maxTargets: 2 }]) {
    await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, storage: FIXED, ...extra }), /need adaptive storage: storage.growth 'fixed' budgets neither/);
  }
  for (const key of ['maxParticles', 'maxTargets']) {
    for (const n of [-1, 1.5, NaN, Infinity]) {
      await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, [key]: n }), new RegExp(`World.create: ${key} must be a nonnegative safe integer`));
    }
  }
});

test('a World without a particle region or targets refuses the calls that need them, naming the option', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 8 });
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0.1 }), /no particle region: create it with maxParticles/);
  assert.throws(() => world.addDistanceConstraints([[{ point: [0, 0, 0] }, { point: [1, 0, 0] }]], { stiffness: 'hard' }), /no particle region: create it with maxParticles/);
  assert.throws(() => world.addTarget({ position: [0, 0, 0] }), /no kinematic targets: create it with maxTargets/);
  assert.deepEqual([world.particleSets, world.targets], [[], []]);
  world.destroy();
});

test('capabilities report particles and targets for a World made with them, and refuse them where the solver does', async () => {
  const device = deviceCapabilities(fakeDevice().device);
  const plain = await World.create({ device: fakeDevice().device, maxBodies: 8 });
  assert.deepEqual([plain.capabilities.particles, plain.capabilities.targets], [false, false]);
  plain.destroy();
  const fixed = await World.create({ device: fakeDevice().device, maxBodies: 8, storage: FIXED });
  assert.deepEqual([fixed.capabilities.particles, fixed.capabilities.targets], [false, false]);
  fixed.destroy();
  const both = await World.create({ device: fakeDevice().device, maxBodies: 8, maxParticles: 16, maxTargets: 2 });
  assert.deepEqual([both.capabilities.particles, both.capabilities.targets], [true, true]);
  // SDF collisions are refused before anything is prepared
  await assert.rejects(both.enableSdfCollisions(), /not available in a World with particles \(maxParticles\) or kinematic targets \(maxTargets\)/);
  assert.equal(both.capabilities.backend, 'standard');
  both.destroy();
  const targetsOnly = await World.create({ device: fakeDevice().device, maxBodies: 8, maxTargets: 1 });
  assert.deepEqual([targetsOnly.capabilities.particles, targetsOnly.capabilities.targets], [false, true]);
  await assert.rejects(targetsOnly.enableSdfCollisions(), /not available in a World with particles/);
  targetsOnly.destroy();
  // The pure decision: requested, and only on the standard backend, built-in shaders and adaptive storage
  for (const [backend, custom, fixedStorage, expected] of [['standard', false, false, true], ['sdf', false, false, false], ['custom', false, false, false], ['standard', true, false, false], ['standard', false, true, false]] as const) {
    const caps = worldCapabilities(device, backend, true, custom, fixedStorage, !custom, !custom, true, true);
    assert.deepEqual([caps.particles, caps.targets], [expected, expected], `${backend} custom=${custom} fixed=${fixedStorage}`);
  }
  assert.deepEqual([worldCapabilities(device, 'standard', true).particles, worldCapabilities(device, 'standard', true).targets], [false, false]);
});

test('particle sets take first-fitting runs of the region, give them back at removal, and are null when none fits', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 300, maxParticles: 10 });
  // The region starts at the first multiple of 256 at or above maxBodies
  assert.equal(world.solver.particleBase, 512);
  assert.equal(world.solver.bodyCapacity, 522);
  const line = (n: number) => Array.from({ length: 3 * n }, (_, k) => (k % 3 === 0 ? k / 3 : 0));
  const a = world.addParticles({ positions: line(4), radius: 0.05 })!;
  const b = world.addParticles({ positions: line(3), radius: 0.05, mass: 0.5 })!;
  const c = world.addParticles({ positions: line(3), radius: 0.05, masses: [1, 0, 2] })!;
  assert.deepEqual([a.offset, b.offset, c.offset], [0, 4, 7]);
  assert.deepEqual([a.slot(0), c.slot(2)], [512, 521]);
  assert.equal(world.addParticles({ positions: line(1), radius: 0.05 }), null, 'full: null, as addBox');
  assert.deepEqual([c.isPinned(1), c.isPinned(0)], [true, false]);
  assert.throws(() => c.unpin(1), /added with mass 0: give it a mass/);
  world.step();
  assert.equal(world.solver.particleCount, 10);
  b.remove();
  assert.equal(b.alive, false);
  assert.deepEqual(world.particleSets, [a, c]);
  assert.equal(world.addParticles({ positions: line(4), radius: 0.05 }), null, 'a hole of 3 does not hold 4');
  const d = world.addParticles({ positions: line(2), radius: 0.05 })!;
  assert.equal(d.offset, 4, 'first fit into the hole');
  c.remove();
  world.step();
  assert.equal(world.solver.particleCount, 6, 'a run freed at the top lowers it');
  d.remove();
  a.remove();
  world.step();
  assert.equal(world.solver.particleCount, 0);
  assert.equal(world.addParticles({ positions: line(10), radius: 0.05 })!.offset, 0, 'every run merged back');
  assert.throws(() => a.pin(0), /the particle set was removed/);
  assert.deepEqual(Array.from(a.positions), line(4), 'a removed set keeps its last known state');
  world.destroy();
});

test('addParticles, addDistanceConstraints and attach check their inputs before taking anything', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 8, maxParticles: 8, maxTargets: 1 });
  assert.throws(() => world.addParticles({ positions: [], radius: 0.1 }), /at least one particle/);
  assert.throws(() => world.addParticles({ positions: [0, 0], radius: 0.1 }), /positions/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0.1, masses: [-1] }), /masses must be finite and at least 0/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0.1, mass: NaN }), /mass must be finite/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0 }), /radius/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0, 1, 0, 0], radius: 0.1, velocities: [0, 0, 0] }), /velocities/);
  const set = world.addParticles({ positions: [0, 0, 0, 1, 0, 0, 2, 0, 0], radius: 0.1 })!;
  assert.equal(set.offset, 0, 'nothing taken by the refusals');
  const box = world.addBox({ size: [1, 1, 1], position: [0, 3, 0] })!;
  assert.throws(() => world.addDistanceConstraints(set, [0, 0], { stiffness: 'hard' }), /a particle to itself/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 3], { stiffness: 'hard' }), /particle 3 is not one of the set's 3/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1, 2], { stiffness: 'hard' }), /two indices each/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 0 }), /stiffness/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 'hard', rest: -1 }), /rest is a finite length/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1, 1, 2], { stiffness: 'hard', rest: [1] }), /one per pair/);
  assert.throws(() => world.addDistanceConstraints([[{ body: box }, { point: [0, 0, 0] }]], { stiffness: 'hard' }), /at least one end is a particle/);
  const d = world.addDistanceConstraints(set, [[0, 1], [1, 2]], { stiffness: 'hard' });
  assert.deepEqual([d.count, Array.from(d.rest)], [2, [1, 1]], 'rest defaults to the ends\' distance');
  const e = world.addDistanceConstraints([[{ set, index: 2 }, { body: box, anchor: [0, -0.5, 0] }], [{ point: [0, 1, 0] }, { set, index: 0 }]], { stiffness: 1e4, rest: 0.5 });
  assert.deepEqual(Array.from(e.rest), [0.5, 0.5]);
  assert.throws(() => world.attach(set, 0, [0, 0, 0], { local: [0, 0, 0] }), /a world point takes no local/);
  assert.throws(() => world.attach(set, 0, box, { stiffness: -1 }), /stiffness/);
  const target = world.addTarget({ position: [0, 1, 0] })!;
  const held = world.attach(set, 0, target);
  assert.deepEqual(held.local, [0, -1, 0], 'local defaults to where the particle is in the target\'s frame');
  world.step();
  assert.ok(d.slots.length === 2 && e.slots.length === 2 && held.slot >= 0, 'placed at the step');
  world.destroy();
});

test('targets reuse freed records, are null when every record is in use, and refuse bodies that are not fixed or already driven', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 8, maxTargets: 2 });
  const t0 = world.addTarget({ position: [0, 0, 0] })!;
  const t1 = world.addTarget({ position: [1, 0, 0], rotation: [0, 0, 0, 1] })!;
  assert.equal(world.addTarget({ position: [0, 0, 0] }), null);
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0, 0] })!;
  assert.throws(() => t0.drive(box), /drives a fixed body/);
  const paddle = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  t0.drive(paddle);
  assert.throws(() => t1.drive(paddle), /already driven by a target/);
  assert.throws(() => paddle.moveTo([1, 0, 0]), /driven by a target \(Target.drive\): release it first/);
  assert.throws(() => t1.release(paddle), /not driven by this target/);
  assert.throws(() => t0.set({ position: [NaN, 0, 0] }), /Target.set/);
  world.step();
  t0.remove();
  assert.deepEqual([t0.alive, world.targets], [false, [t1]]);
  paddle.moveTo([1, 0, 0]);
  assert.throws(() => t0.set({ position: [0, 0, 0] }), /the target was removed/);
  assert.equal(world.addTarget({ position: [2, 0, 0] })!.index, t0.index, 'the freed record');
  world.destroy();
});

test('the public entry exports the particle, constraint, target and mesh classes beside the rigid ones', () => {
  assert.deepEqual(Object.keys(lib).sort(), ['Attachment', 'Body', 'BodyDisabledError', 'BodyLifecycleError', 'BodyMesh', 'DistanceConstraints', 'Joint', 'ParticleMesh', 'ParticleSet', 'QuerySnapshot', 'QuerySnapshotDisposedError', 'QuerySnapshotStaleError', 'STORAGE_FLOORS', 'StorageCapacityError', 'StorageLimitError', 'Target', 'UnsupportedLifecycleError', 'World', 'WorldJoint', 'convexHull', 'deviceCapabilities', 'hullGeometry', 'recommendedLimits']);
});
