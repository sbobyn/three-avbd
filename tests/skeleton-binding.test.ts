// The skeleton binding's host side (D2-6, docs/SKELETON_COUPLING_DESIGN.md §7.2), on a recording
// fake device (the pattern of tests/world-target-groups.test.ts; no GPU): one target per bound
// bone, uploaded with the bones' world poses (scale dropped); bone selection by index and name, and
// what is refused for unbound bones; proxies made as driven fixed bodies; remove and rebind giving
// records and slots back; null leaving nothing behind; and the per-frame update's CPU time and
// allocation. GPU behaviour is in tests-gpu/skeleton-binding.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { getHeapStatistics } from 'node:v8';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { TARGET_FLOATS, TG_POS, TG_ROT } from '../src/avbd3d/gpu/layout.ts';
import { SkeletonBinding } from '../src/lib/skeleton-binding.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { makeSkeleton, makeSkinnedMesh } from './helpers/skeleton.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Keeps every buffer write with its bytes (offset in bytes). */
function fakeDevice() {
  const writes: { label: string; offset: number; bytes: Uint8Array }[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: 8, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, offset: number, data: Any, dOff?: number, size?: number) {
        writes.push({ label: b.label, offset, bytes: bytes(data, dOff, size) });
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) }),
    createBindGroupLayout: (d: Any) => ({ label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => ({ code: d.code }),
    createComputePipeline: (d: Any) => ({ label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, writes };
}

async function make(options: Partial<WorldOptions> = {}) {
  const fake = fakeDevice();
  const world = await World.create({ device: fake.device, maxBodies: 16, maxTargets: 64, maxParticles: 128, ...options });
  /** The targets buffer as the writes so far left it. */
  const image = (records = options.maxTargets ?? 64) => {
    const out = new Uint8Array(records * TARGET_FLOATS * 4);
    for (const w of fake.writes) if (w.label === 'targets') out.set(w.bytes, w.offset);
    return new Float32Array(out.buffer);
  };
  return { world, fake, image };
}

/** A bone's world pose as Three.js decomposes it (scale dropped). */
function decompose(m: Matrix4) {
  const p = new Vector3();
  const q = new Quaternion();
  m.decompose(p, q, new Vector3());
  return { p, q };
}
/** The angle between two rotations: of conj(a) b, by atan2 (acos near 1 loses half the digits). */
const angle = (a: Quaternion, b: ArrayLike<number>) => {
  const r = new Quaternion(b[0], b[1], b[2], b[3]).premultiply(a.clone().invert());
  return 2 * Math.atan2(Math.hypot(r.x, r.y, r.z), Math.abs(r.w));
};

test('bindSkeleton: one target per bone of a 24-bone chain with a branch under a scaled parent, uploaded with each bone\'s world position and rotation (scale dropped)', async () => {
  const { world, image } = await make();
  const s = makeSkeleton({ scale: 1.3 });
  assert.equal(s.bones.length, 24);
  const binding = world.bindSkeleton({ skeleton: s.skeleton })!;
  assert.equal(binding.targets.count, 24);
  assert.equal(world.targets.length, 24);
  assert.deepEqual(binding.bound, s.bones.map((_, i) => i));
  for (let i = 0; i < 24; i++) assert.ok(binding.bone(i) === binding.targets.target(i));
  assert.ok(binding.bone('bone17') === binding.targets.target(17));
  let worstP = 0;
  let worstQ = 0;
  for (const t of [0.3, 1.1, 2.7]) {
    s.pose(t);
    binding.update();
    world.step();
    const records = image();
    s.bones.forEach((bone, k) => {
      const { p, q } = decompose(bone.matrixWorld);
      const o = (binding.targets.first + k) * TARGET_FLOATS;
      worstP = Math.max(worstP, Math.hypot(records[o + TG_POS] - p.x, records[o + TG_POS + 1] - p.y, records[o + TG_POS + 2] - p.z));
      worstQ = Math.max(worstQ, angle(q, records.subarray(o + TG_ROT, o + TG_ROT + 4)));
    });
  }
  console.log(`bindSkeleton upload vs Three.js decompose (scale 1.3 dropped): position ${worstP.toExponential(2)} m, rotation ${worstQ.toExponential(2)} rad`);
  // f32 records: positions near 1-2 m are 1.2e-7 to 2.4e-7 apart; f32 quaternion components 6e-8
  assert.ok(worstP < 1e-6 && worstQ < 1e-6, `${worstP} m, ${worstQ} rad`);
  world.destroy();
});

test('bindSkeleton: a subset by index and name; unbound bones have no target and are not read; skins on unbound bones refused or dropped', async () => {
  const { world } = await make();
  const s = makeSkeleton();
  const binding = world.bindSkeleton({ skeleton: s.skeleton, bones: [0, 'bone3', 5, 'bone20'] })!;
  assert.deepEqual(binding.bound, [0, 3, 5, 20]);
  assert.equal(binding.targets.count, 4);
  assert.ok(binding.bone(1) === null);
  assert.ok(binding.bone('bone20') === binding.targets.target(3));
  // setMatrices reads only bound bones: NaN elsewhere is never read
  const all = SkeletonBinding.matricesOf(s.skeleton, new Float64Array(16 * 24));
  all.fill(Number.NaN, 16, 48);
  binding.setMatrices(all);
  assert.throws(() => binding.setMatrices(new Float64Array(16 * 4)), /16 numbers per skeleton bone \(384\)/);
  const poses = new Float64Array(7 * 24).fill(Number.NaN);
  for (const b of [0, 3, 5, 20]) poses.set([b, 1, 2, 0, 0, 0, 1], 7 * b);
  binding.setPoses(poses);
  assert.deepEqual(binding.bone(20)!.position, [20, 1, 2]);
  // Refusals at bind
  assert.throws(() => world.bindSkeleton({ skeleton: s.skeleton, bones: [1, 'bone1'] }), /listed twice/);
  assert.throws(() => world.bindSkeleton({ skeleton: s.skeleton, bones: ['nope'] }), /no bone named 'nope'/);
  assert.throws(() => world.bindSkeleton({ skeleton: s.skeleton, bones: [24] }), /no bone 24/);
  assert.throws(() => world.bindSkeleton({ skeleton: 3 }), /needs its starting pose/);
  assert.throws(() => world.bindSkeleton({ skeleton: 3, pose: new Float64Array(48), bones: ['a'] }), /named only in a binding made from a Skeleton/);
  assert.throws(() => world.bindSkeleton({ skeleton: s.skeleton, bones: [1], proxies: [{ bone: 2, sphere: { radius: 0.1 } }] }), /proxy 0 is on bone 2, which is not bound/);
  s.bones[7].name = 'bone3';
  assert.throws(() => world.bindSkeleton({ skeleton: s.skeleton, bones: ['bone3'] }), /two bones are named 'bone3' \(3 and 7\)/);
  s.bones[7].name = 'bone7';
  assert.equal(world.targets.length, 4, 'nothing made by refused binds');
  // Particles: one bone, a skin, a mesh
  const set = world.addParticles({ positions: new Float32Array(3 * 4), mass: 0.1, radius: 0.01 })!;
  assert.throws(() => binding.attach(set, 0, { bone: 1 }), /bone 1 \('bone1'\) is not bound/);
  assert.throws(() => binding.attach(set, [0, 1], { bones: [0, 3, 0, 0, 5, 4, 0, 0], weights: [0.5, 0.5, 0, 0, 0.6, 0.4, 0, 0] }), /particle 1 is skinned to bone 4 \('bone4'\) \(weight 0\.4\), which is not bound/);
  assert.throws(() => binding.attach(set, 0, { bones: [1, 2, 0, 0], weights: [0.5, 0.5, 0, 0] }, { unbound: 'drop' }), /particle 0 has no influence on a bound bone/);
  assert.equal(world.particleSets[0].isPinned(0), false);
  const dropped = binding.pin(set, [0, 1], { bones: [0, 3, 0, 0, 5, 4, 0, 0], weights: [0.5, 0.5, 0, 0, 0.6, 0.4, 0, 0] }, { unbound: 'drop' });
  assert.deepEqual(dropped.skin!.influences[1].map((i) => [i.target, i.weight]), [[2, 1]], 'bone 4 dropped, bone 5 (target 2) renormalised');
  assert.deepEqual(dropped.skin!.influences[0].map((i) => [i.target, i.weight]), [[0, 0.5], [1, 0.5]]);
  const one = binding.attach(set, 2, { bone: 'bone5' }, { stiffness: 1e3 });
  assert.ok(one.to === binding.bone(5));
  // A mesh: its skeleton must be this one, and its vertices' bones bound
  const other = makeSkeleton();
  const mesh = makeSkinnedMesh(other);
  assert.throws(() => binding.attach(set, 3, { mesh }), /skinned to another skeleton/);
  const own = makeSkinnedMesh(s);
  assert.throws(() => binding.attach(set, 3, { mesh: own, vertices: [9] }), /particle 3 is skinned to bone 3 \('bone3'\) .*not bound|particle 3 is skinned to bone/);
  assert.throws(() => binding.attach(set, 3, { mesh: own, vertices: [1e6] }), /not a vertex of the mesh/);
  assert.throws(() => binding.attach(set, 3, { mesh: own }, { local: [0, 0, 0] }), /no local/);
  assert.ok(binding.attachments.length === 2 && binding.attachments[0] === dropped && binding.attachments[1] === one);
  world.destroy();
});

test('bindSkeleton: proxies are fixed bodies driven by their bones at their offsets; remove takes targets, proxies and attachments and gives back records and slots; a rebind reuses them; null leaves nothing', async () => {
  const { world } = await make({ maxBodies: 6, maxTargets: 24 });
  const ground = world.addBox({ size: [4, 0.2, 4], fixed: true })!;
  const s = makeSkeleton();
  const mesh = makeSkinnedMesh(s, 1);
  const proxies = [
    { bone: 2, capsule: { from: [0, 0, 0] as const, to: [0, 0.08, 0.02] as const, radius: 0.04 } },
    { bone: 'bone9', sphere: { center: [0.01, 0.02, 0] as const, radius: 0.05 }, friction: 0.2 },
    { bone: 18, box: { size: [0.05, 0.1, 0.05] as const, position: [0, 0.04, 0] as const, rotation: [0, 0, 0.3826834, 0.9238795] as const } },
  ] as Any;
  const options = { skeleton: s.skeleton, proxies, group: 2, collidesWith: 0b101 };
  const binding = world.bindSkeleton(options)!;
  assert.equal(binding.proxies.length, 3);
  const [capsule, sphere, box] = binding.proxies;
  assert.deepEqual([capsule.shape, sphere.shape, box.shape], ['capsule', 'sphere', 'box']);
  for (const b of binding.proxies) assert.ok(b.fixed && b.group === 2 && b.collidesWith === 0b101);
  assert.equal(sphere.friction, 0.2);
  assert.ok(binding.bone(2)!.driven.length === 1 && binding.bone(2)!.driven[0] === capsule);
  assert.ok(binding.bone(9)!.driven.length === 1 && binding.bone(9)!.driven[0] === sphere);
  // Each starts at its bone's pose times its offset (the capsule centred on its segment, its y along it)
  const at = (bone: number, local: Vector3) => local.clone().applyMatrix4(new Matrix4().compose(...(() => { const { p, q } = decompose(s.bones[bone].matrixWorld); return [p, q, new Vector3(1, 1, 1)] as const; })()));
  const near = (a: ArrayLike<number>, b: Vector3) => Math.hypot(a[0] - b.x, a[1] - b.y, a[2] - b.z);
  assert.ok(near(capsule.position, at(2, new Vector3(0, 0.04, 0.01))) < 1e-6);
  assert.ok(near(sphere.position, at(9, new Vector3(0.01, 0.02, 0))) < 1e-6);
  assert.ok(near(box.position, at(18, new Vector3(0, 0.04, 0))) < 1e-6);
  const axis = new Vector3(0, 1, 0).applyQuaternion(new Quaternion(...capsule.rotation));
  const want = new Vector3(0, 0.08, 0.02).normalize().applyQuaternion(decompose(s.bones[2].matrixWorld).q);
  assert.ok(axis.distanceTo(want) < 1e-6, 'capsule axis along its segment');
  // Particles pinned and attached through it
  const set = world.addParticles({ positions: new Float32Array(3 * 24), mass: 0.1, radius: 0.01 })!;
  const pins = binding.pin(set, [0, 1, 2], { mesh });
  const soft = binding.attach(set, [3, 4], { mesh }, { stiffness: 2e3 });
  const hard = binding.attach(set, 5, { bone: 4 });
  world.step();
  const records = binding.targets.first;
  const slots = binding.proxies.map((b) => b.index).sort();
  // Remove: everything it made goes; the ground and the set stay
  binding.remove();
  assert.equal(binding.alive, false);
  assert.equal(world.targets.length, 0);
  assert.ok(binding.proxies.every((b) => !b.alive));
  assert.ok([pins, soft, hard].every((a) => !a.holding));
  assert.ok(ground.alive && set.alive);
  assert.throws(() => binding.update(), /skeleton binding was removed/);
  binding.remove();
  world.step();
  // Rebind: the same records and body slots; pins again on the same particles
  const again = world.bindSkeleton(options)!;
  assert.equal(again.targets.first, records);
  assert.deepEqual(again.proxies.map((b) => b.index).sort(), slots);
  again.pin(set, [0, 1, 2], { mesh });
  world.step();
  again.remove();
  // Null: no run of records (one held elsewhere), or no body slots: nothing is left made
  const holder = world.addTarget({ position: [0, 0, 0] })!;
  world.step();
  assert.ok(world.bindSkeleton(options) === null);
  const held = world.targets;
  assert.ok(held.length === 1 && held[0] === holder);
  holder.remove();
  const filler = [0, 1, 2].map(() => world.addSphere({ radius: 0.1, fixed: true })!);
  const bodies = world.bodies.length;
  assert.ok(world.bindSkeleton(options) === null, 'only two body slots for three proxies');
  assert.equal(world.bodies.length, bodies);
  assert.equal(world.targets.length, 0);
  // A refused proxy throws and leaves nothing either
  filler.forEach((b) => b.remove());
  assert.throws(() => world.bindSkeleton({ ...options, proxies: [proxies[0], { bone: 1, sphere: { radius: -1 } }] }), /radius/);
  assert.equal(world.bodies.length, bodies - 3);
  assert.equal(world.targets.length, 0);
  assert.ok(world.addTargets(24), 'every record free again');
  world.destroy();
});

test('bindSkeleton: per-frame update time at 60 and 200 bones (median of repeated runs) and no allocation in steady state', async () => {
  const lines: string[] = [];
  for (const bones of [60, 200]) {
    const { world } = await make({ maxBodies: 1, maxTargets: 256, maxParticles: 0 });
    const s = makeSkeleton({ chain: bones - 20, branch: 20, at: 10, length: 0.02 });
    assert.equal(s.bones.length, bones);
    const binding = world.bindSkeleton({ skeleton: s.skeleton })!;
    s.pose(0.5);
    // Warm up, then 15 runs of 2,000 updates each
    for (let i = 0; i < 5000; i++) binding.update();
    const runs: number[] = [];
    for (let r = 0; r < 15; r++) {
      const t0 = performance.now();
      for (let i = 0; i < 2000; i++) binding.update();
      runs.push((performance.now() - t0) / 2000);
    }
    runs.sort((a, b) => a - b);
    // Allocation: V8's count of bytes allocated on its heap over 100,000 updates
    const calls = 100000;
    const before = getHeapStatistics().total_allocated_bytes;
    for (let i = 0; i < calls; i++) binding.update();
    const allocated = getHeapStatistics().total_allocated_bytes - before;
    // The same count of calls to a function that allocates nothing, for the measurement's noise
    const idle = { update() {} };
    for (let i = 0; i < calls; i++) idle.update();
    const quiet = getHeapStatistics().total_allocated_bytes;
    for (let i = 0; i < calls; i++) idle.update();
    const noise = getHeapStatistics().total_allocated_bytes - quiet;
    // With a step: the World's own per-step work included (for scale; not the binding's cost)
    const withStep: number[] = [];
    for (let r = 0; r < 5; r++) {
      const t0 = performance.now();
      for (let i = 0; i < 200; i++) {
        binding.update();
        world.step();
      }
      withStep.push((performance.now() - t0) / 200);
    }
    withStep.sort((a, b) => a - b);
    lines.push(`${bones} bones: update ${(runs[7] * 1e3).toFixed(2)} µs (min ${(runs[0] * 1e3).toFixed(2)}, max ${(runs[14] * 1e3).toFixed(2)}), ${(allocated / calls).toFixed(2)} B allocated per update over ${calls} (an empty call: ${(noise / calls).toFixed(2)} B); update + fake-device step ${withStep[2].toFixed(3)} ms`);
    // Nothing per call: the smallest heap object (a boxed number) is 16 B, so less than that on
    // average is no object per update; what remains is the measurement's own noise (a few B, as an
    // empty call shows). Before Math.hypot left the matrix packing (target-poses.ts) it was ~295 B per bone
    assert.ok(allocated / calls < 16, `${allocated} B over ${calls} updates`);
    world.destroy();
  }
  console.log(`SkeletonBinding.update, host JavaScript (fake device, Node ${process.version}): ${lines.join('; ')}`);
});
