// Target groups' host side (D2-1, docs/SKELETON_COUPLING_DESIGN.md §2.2 and §9.2 case 1), on a
// recording fake device (the pattern of tests/world-particles.test.ts; no GPU): what a group
// uploads (one write of its run per step in which it was set, nothing in the others), the records
// (previous and current poses, flags, the teleport per call), that the bytes equal those of the
// same poses written target by target (poses, and matrices through an independent construction),
// first-fit runs of records, what is refused (and that a refused call changes and uploads nothing),
// and group members as ordinary Targets for attach and drive. That a World without targets makes
// what it did is tests/world-particles.test.ts's fingerprint test. GPU behaviour is in
// tests-gpu/world-target-groups.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { TARGET_FLOATS, TARGET_TELEPORT, TARGET_VALID, TG_POS, TG_PREV_POS, TG_PREV_ROT, TG_ROT } from '../src/avbd3d/gpu/layout.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';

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
  const world = await World.create({ device: fake.device, maxBodies: 8, maxTargets: 16, ...options });
  const uploads = () => fake.writes.filter((w) => w.label === 'targets');
  /** The targets buffer as the writes so far left it. */
  const image = (records = 16) => {
    const out = new Uint8Array(records * TARGET_FLOATS * 4);
    for (const w of uploads()) out.set(w.bytes, w.offset);
    return new Float32Array(out.buffer);
  };
  return { world, fake, uploads, image };
}

/** A seeded generator in [0, 1). */
function lcg(seed: number) {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

const f32 = (v: number[]) => v.map(Math.fround);

const pose = (k: number, frame: number) => [k + 0.5 * frame, 2 * k, -frame, 0, 0, 0, 1];
const poses = (n: number, frame: number) => Float32Array.from({ length: 7 * n }, (_, i) => pose(Math.floor(i / 7), frame)[i % 7]);

/** A frame of three steps; the uploads it made as [first record, records]. */
async function frame(world: World, uploads: () => { offset: number; bytes: Uint8Array }[]) {
  const before = uploads().length;
  const steps = world.stepCount;
  world.update((3 + 1e-6) / 60);
  assert.equal(world.stepCount - steps, 3);
  return uploads().slice(before).map((w) => [w.offset / (TARGET_FLOATS * 4), w.bytes.length / (TARGET_FLOATS * 4)]);
}

test('a group is one upload of its run in the step where it was set, none in the steps after it, and one holding it still when not set again', async () => {
  const { world, uploads } = await make({ maxTargets: 6 });
  const solo = world.addTarget({ position: [9, 9, 9] })!;
  const group = world.addTargets(4, poses(4, 0))!;
  assert.deepEqual([solo.index, group.first, group.count], [0, 1, 4]);
  group.setPoses(poses(4, 1));
  // The first frame: the solo target's placement, the group's placement (a jump to where it was made), then its set (it moves from there)
  assert.deepEqual(await frame(world, uploads), [[0, 1], [1, 4], [1, 4]]);
  // Set once a frame: one upload of the run in the frame's first step, whatever the steps
  for (let f = 2; f < 5; f++) {
    group.setPoses(poses(4, f));
    group.setPoses(poses(4, f + 0.5));
    assert.deepEqual(await frame(world, uploads), [[1, 4]], `frame ${f}: the last call before the step wins, one upload`);
  }
  // Not set again: the frame after holds it still (previous pose becomes the current), then nothing
  assert.deepEqual(await frame(world, uploads), [[1, 4]]);
  assert.deepEqual(await frame(world, uploads), []);
  assert.deepEqual(await frame(world, uploads), []);
  // A group made without poses is a single placement
  const quiet = world.addTargets(1)!;
  assert.deepEqual(await frame(world, uploads), [[quiet.first, 1]]);
  world.destroy();
});

/** The records of the run last uploaded, as arrays per member. */
function records(image: Float32Array, first: number, count: number) {
  return Array.from({ length: count }, (_, k) => {
    const o = (first + k) * TARGET_FLOATS;
    return {
      prevPos: [...image.subarray(o + TG_PREV_POS, o + TG_PREV_POS + 3)],
      prevRot: [...image.subarray(o + TG_PREV_ROT, o + TG_PREV_ROT + 4)],
      flags: image[o + TG_PREV_POS + 3],
      pos: [...image.subarray(o + TG_POS, o + TG_POS + 3)],
      rot: [...image.subarray(o + TG_ROT, o + TG_ROT + 4)],
    };
  });
}

test('records: the previous pose is the last written, normalised quaternions, flags, and the teleport of a call (several calls before a step OR theirs)', async () => {
  const { world, uploads, image } = await make();
  const group = world.addTargets(3)!;
  const s = Math.SQRT1_2;
  const frames = [
    [1, 2, 3, 0, 0, 2, 0, /**/ 4, 5, 6, 0, 0, 0, 1, /**/ 7, 8, 9, 0, s, 0, s],
    [1.5, 2, 3, 0, 0, 1, 0, /**/ 4, 5, 7, 0, 0, 0, 3, /**/ 7, 8, 9, 0, 0, 0, 1],
  ];
  group.setPoses(frames[0]);
  world.step();
  let r = records(image(), group.first, 3);
  // The group was placed (at the origin, a jump) and then set: the previous pose is the placement
  assert.deepEqual(r[0].prevPos, [0, 0, 0]);
  assert.deepEqual(r[0].prevRot, [0, 0, 0, 1]);
  assert.equal(r[0].flags, TARGET_VALID);
  assert.deepEqual(r.map((x) => x.pos), [[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
  assert.deepEqual(r[0].rot, [0, 0, 1, 0], 'normalised');
  assert.deepEqual(r[2].rot, f32([0, s, 0, s]).map((v) => Math.fround(v / Math.hypot(0, s, 0, s))));
  group.setPoses(frames[1]);
  world.step();
  r = records(image(), group.first, 3);
  assert.deepEqual(r.map((x) => x.prevPos), [[1, 2, 3], [4, 5, 6], [7, 8, 9]], 'previous: the last written');
  assert.deepEqual(r[1].rot, [0, 0, 0, 1], 'quaternion (0, 0, 0, 3) is the identity');
  assert.ok(r.every((x) => x.flags === TARGET_VALID), 'no teleport');
  // A teleport in any call before the step is the step's, for every member
  group.setPoses(frames[0], { teleport: true });
  group.setPoses(frames[1]);
  world.step();
  r = records(image(), group.first, 3);
  assert.ok(r.every((x) => x.flags === (TARGET_VALID | TARGET_TELEPORT)));
  assert.deepEqual(r.map((x) => x.prevPos), r.map((x) => x.pos), 'both poses the last call\'s');
  assert.deepEqual(r[0].pos, [1.5, 2, 3]);
  // Then an ordinary call again
  group.setPoses(frames[0]);
  world.step();
  assert.ok(records(image(), group.first, 3).every((x) => x.flags === TARGET_VALID));
  assert.equal(uploads().at(-1)!.bytes.length, 3 * TARGET_FLOATS * 4);
  world.destroy();
});

/** A world matrix, column-major, from a unit quaternion, a position and a uniform scale (the textbook rotation matrix, independent of the library's extraction). */
function matrix(q: number[], p: number[], scale = 1): number[] {
  const [x, y, z, w] = q;
  const m = [
    1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
    2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
    2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
    p[0], p[1], p[2], 1,
  ];
  for (let i = 0; i < 12; i++) m[i] *= scale;
  return m;
}

function randomPose(rand: () => number): { q: number[]; p: number[] } {
  const q = [0, 0, 0, 0].map(() => rand() * 2 - 1);
  const n = Math.hypot(...q);
  return { q: q.map((v) => v / n), p: [0, 0, 0].map(() => Math.fround((rand() - 0.5) * 20)) };
}

test('the buffer holds the same bytes as writing the same poses target by target, at 150 and 1,500 targets, with a teleport', async () => {
  for (const n of [150, 1500]) {
    const rand = lcg(n);
    const bulk = await make({ maxTargets: n });
    const each = await make({ maxTargets: n });
    const group = bulk.world.addTargets(n)!;
    const singles = Array.from({ length: n }, () => each.world.addTarget({ position: [0, 0, 0] })!);
    assert.equal(group.first, 0);
    for (let f = 0; f < 3; f++) {
      // Quaternions that are not unit: both paths normalise
      const flat = Float32Array.from({ length: 7 * n }, (_, i) => Math.fround(i % 7 < 3 ? (rand() - 0.5) * 50 : rand() * 2 - 1));
      const teleport = f === 2;
      group.setPoses(flat, { teleport });
      singles.forEach((t, k) => t.set({ position: [...flat.subarray(7 * k, 7 * k + 3)] as [number, number, number], rotation: [...flat.subarray(7 * k + 3, 7 * k + 7)] as [number, number, number, number] }, { teleport }));
      bulk.world.step();
      each.world.step();
      assert.deepEqual(bulk.image(n), each.image(n), `${n} targets, frame ${f}`);
    }
    // The group's uploads are whole runs; the singles' are a record each
    assert.ok(bulk.uploads().every((w) => w.bytes.length === n * TARGET_FLOATS * 4));
    assert.equal(bulk.uploads().length, 4, 'the placement and three frames');
    assert.equal(each.uploads().length, 4 * n);
    bulk.world.destroy();
    each.world.destroy();
  }
});

test('setMatrices takes the rotation and position of column-major world matrices and drops a uniform scale, as the same poses through setPoses', async () => {
  const rand = lcg(7);
  const n = 64;
  const a = await make({ maxTargets: n });
  const b = await make({ maxTargets: n });
  const ga = a.world.addTargets(n)!;
  const gb = b.world.addTargets(n)!;
  const half = Math.SQRT1_2;
  for (let f = 0; f < 3; f++) {
    // Random rotations, then the four 180-degree turns (trace -1: the other branches of the extraction), a scale per matrix
    const list = Array.from({ length: n }, (_, k) => (k === 0 ? { q: [1, 0, 0, 0], p: [1, 2, 3] } : k === 1 ? { q: [0, 1, 0, 0], p: [1, 2, 3] } : k === 2 ? { q: [0, 0, 1, 0], p: [1, 2, 3] } : k === 3 ? { q: [0, 0, 0, 1], p: [1, 2, 3] } : k === 4 ? { q: [half, 0, 0, half], p: [0, 0, 0] } : randomPose(rand)));
    const scale = (k: number) => [1, 0.01, 3, 100][k % 4];
    const matrices = new Float32Array(16 * n);
    const flat = new Float32Array(7 * n);
    list.forEach(({ q, p }, k) => {
      matrices.set(matrix(q, p, scale(k)), 16 * k);
      flat.set([...p, ...q], 7 * k);
    });
    ga.setMatrices(matrices, { teleport: f === 1 });
    gb.setPoses(flat, { teleport: f === 1 });
    a.world.step();
    b.world.step();
    const ra = records(a.image(n), 0, n);
    const rb = records(b.image(n), 0, n);
    for (let k = 0; k < n; k++) {
      for (const field of ['pos', 'prevPos'] as const) assert.deepEqual(ra[k][field], rb[k][field], `frame ${f} target ${k} ${field}`);
      assert.equal(ra[k].flags, rb[k].flags);
      // The same rotation (the sign of a quaternion is free)
      for (const field of ['rot', 'prevRot'] as const) {
        const dot = ra[k][field].reduce((s, v, i) => s + v * rb[k][field][i], 0);
        assert.ok(1 - Math.abs(dot) < 1e-6, `frame ${f} target ${k} ${field}: ${ra[k][field]} vs ${rb[k][field]}`);
      }
    }
  }
  a.world.destroy();
  b.world.destroy();
});

test('a refused call changes nothing and uploads nothing: wrong lengths, values that are not finite f32, a zero quaternion, matrices with no rigid pose', async () => {
  const { world, uploads, image } = await make({ maxTargets: 4 });
  const group = world.addTargets(2, poses(2, 0))!;
  group.setPoses(poses(2, 1));
  world.step();
  world.step(); // holds it still: from here a step with nothing set uploads nothing
  const before = [uploads().length, [...image(4)], group.target(1).position];
  const bad = (what: string, call: () => void, pattern: RegExp) => assert.throws(call, pattern, what);
  const ok = poses(2, 2);
  const withValue = (i: number, v: number) => Float32Array.from(ok, (x, k) => (k === i ? v : x));
  bad('too short', () => group.setPoses(ok.subarray(0, 7)), /7 numbers per target.*2 targets take 14/);
  bad('too long', () => group.setPoses(new Float32Array(21)), /7 numbers per target/);
  bad('NaN in the second pose', () => group.setPoses(withValue(8, NaN)), /target 1: 7 finite f32/);
  bad('not f32', () => group.setPoses(Array.from(ok, (x, k) => (k === 2 ? 1e39 : x))), /target 0: 7 finite f32/);
  bad('zero quaternion in the second pose', () => group.setPoses(Float32Array.from(ok, (x, k) => (k >= 10 ? 0 : x))), /target 1: a rotation quaternion is not zero/);
  bad('not a list', () => group.setPoses(null as Any), /7 numbers per target/);
  const id = matrix([0, 0, 0, 1], [1, 2, 3]);
  const two = (second: number[]) => Float32Array.from([...id, ...second]);
  bad('too short', () => group.setMatrices(Float32Array.from(id)), /16 numbers per target.*2 targets take 32/);
  bad('non-uniform scale', () => group.setMatrices(two(id.map((v, i) => (i === 5 ? 1.01 * v : v)))), /target 1: non-uniform scale/);
  bad('a zero column', () => group.setMatrices(two(id.map((v, i) => (i >= 8 && i < 11 ? 0 : v)))), /target 1: a matrix column has no length/);
  bad('a mirror', () => group.setMatrices(two(id.map((v, i) => (i === 0 ? -v : v)))), /target 1: the matrix is a mirror/);
  bad('a skew', () => group.setMatrices(two(id.map((v, i) => (i === 4 ? 0.2 : i === 5 ? Math.sqrt(1 - 0.04) : v)))), /target 1: the matrix's columns are not orthogonal/);
  bad('NaN', () => group.setMatrices(two(id.map((v, i) => (i === 13 ? NaN : v)))), /target 1: matrix element 13 is not finite/);
  bad('translation not f32', () => group.setMatrices([...id, ...id.map((v, i) => (i === 12 ? 1e39 : v))]), /target 1: the translation is finite f32/);
  bad('a first matrix that is fine does not rescue a second', () => group.setMatrices(Float32Array.from([...matrix([0, 0, 0, 1], [9, 9, 9]), ...id.map((v, i) => (i === 5 ? 2 * v : v))])), /target 1/);
  // Nothing changed: the poses as last set, nothing to write at the next step
  assert.deepEqual(group.target(1).position, [1.5, 2, -1]);
  world.step();
  assert.equal(uploads().length, before[0] as number, 'nothing uploaded');
  assert.deepEqual([...image(4)], before[1]);
  // The bottom row is not read, and a column length within the tolerance passes
  const near = id.map((v, i) => (i === 15 ? 5 : i === 3 ? 7 : i === 5 ? v * (1 + 5e-5) : v));
  group.setMatrices(two(near));
  world.step();
  assert.deepEqual(group.target(1).position, [1, 2, 3]);
  assert.equal(uploads().length, (before[0] as number) + 1, 'one upload');
  world.destroy();
});

test('addTargets takes first-fitting runs of records, null when none fits, and a removed group gives its run back', async () => {
  const { world } = await make({ maxTargets: 10 });
  const single = world.addTarget({ position: [0, 0, 0] })!;
  const a = world.addTargets(3)!;
  const b = world.addTargets(2)!;
  assert.deepEqual([single.index, a.first, b.first], [0, 1, 4]);
  assert.deepEqual(a.targets.map((t) => t.index), [1, 2, 3]);
  assert.equal(a.target(2), a.targets[2], 'the same handle each time');
  assert.equal(world.addTargets(5), null, 'only 4 are left (6 to 9)');
  assert.equal(world.addTargets(4)!.first, 6);
  assert.equal(world.addTarget({ position: [0, 0, 0] }), null, 'full');
  a.remove();
  assert.deepEqual([a.alive, a.target(0).alive, world.targets.length], [false, false, 7]);
  assert.equal(world.addTargets(4), null, 'a hole of 3 does not hold 4');
  assert.equal(world.addTargets(2)!.first, 1, 'first fit into the hole');
  assert.equal(world.addTarget({ position: [0, 0, 0] })!.index, 3, 'then the record that is left');
  b.remove();
  assert.equal(world.addTargets(2)!.first, 4);
  world.step();
  world.destroy();
});

test('group members are Targets for attach and drive, take their poses from the group alone, and go with it', async () => {
  const { world, uploads } = await make({ maxTargets: 4, maxParticles: 4 });
  const group = world.addTargets(2, [0, 1, 0, 0, 0, 0, 1, 5, 1, 0, 0, 0, 0, 1])!;
  const [a, b] = group.targets;
  assert.deepEqual([a.group, b.group, a.alive], [group, group, true]);
  assert.deepEqual([a.position, a.rotation, b.position], [[0, 1, 0], [0, 0, 0, 1], [5, 1, 0]]);
  group.setPoses([0, 2, 0, 0, 0, 0, 1, 5, 2, 0, 0, 0, 0, 1]);
  assert.deepEqual(a.position, [0, 2, 0], 'as last set');
  // attach: local is where the particle is in the target's frame as the last step left it (the placed pose, not this frame's set)
  const set = world.addParticles({ positions: [0, 1, 0, 5, 1.5, 0], radius: 0.05 })!;
  const held = world.attach(set, 0, a);
  assert.deepEqual(held.local, [0, 0, 0]);
  world.attach(set, 1, b);
  const paddle = world.addBox({ size: [1, 1, 1], position: [0, 3, 0], fixed: true })!;
  b.drive(paddle);
  assert.deepEqual(b.driven, [paddle]);
  world.step();
  assert.equal(held.holding, true);
  group.setPoses([0, 3, 0, 0, 0, 0, 1, 5, 3, 0, 0, 0, 0, 1]);
  world.step();
  assert.deepEqual(a.position, [0, 3, 0]);
  // Refused on a member: a pose of its own, removing it alone
  assert.throws(() => a.set({ position: [0, 0, 0] }), /member of a target group/);
  assert.throws(() => a.remove(), /member of a target group: remove the group/);
  assert.throws(() => group.target(2), /no member 2/);
  assert.throws(() => world.addTargets(0), /positive integer/);
  assert.throws(() => world.addTargets(1.5), /positive integer/);
  assert.throws(() => world.addTargets(2, [0, 0, 0, 0, 0, 0, 1]), /7 numbers per target/);
  // The group is removed whole: attachments go, the driven body stops, handles report it
  const writes = uploads().length;
  group.remove();
  assert.deepEqual([group.alive, a.alive, b.alive, held.holding, b.driven], [false, false, false, false, []]);
  assert.throws(() => group.setPoses(new Float32Array(14)), /the group was removed/);
  assert.throws(() => group.setMatrices(new Float32Array(32)), /the group was removed/);
  world.step();
  assert.equal(uploads().length, writes, 'a removed group writes nothing');
  group.remove();
  world.destroy();
  assert.throws(() => group.setPoses(new Float32Array(14)), /destroyed|removed/);
});

test('addTargets needs maxTargets, and a group of another World is refused', async () => {
  const plain = await World.create({ device: fakeDevice().device, maxBodies: 8 });
  assert.throws(() => plain.addTargets(2), /no kinematic targets: create it with maxTargets/);
  plain.destroy();
  const one = await make();
  const two = await make();
  const group = one.world.addTargets(1)!;
  assert.throws(() => two.world.setTargetGroup(group, new Float32Array(7), false, false), /must belong to this World/);
  one.world.destroy();
  two.world.destroy();
});
