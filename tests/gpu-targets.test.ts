// Kinematic targets' host side (docs/DEFORMABLES_DESIGN.md §4, D1-6), on a recording fake device:
// a solver without targets (maxTargets absent or 0) makes, writes and encodes exactly the same; a
// solver with targets makes the target and link buffers, the applyTargets module, layout (four
// storage buffers) and pipeline, and encodes the pass first only while something is linked; the
// target records writeTargets uploads (previous pose, flags); the interpolation factor in
// Params.pad1; links and their growth; and what is refused. Pins (LINK_PARTICLE, D2-2): the record
// at the particle's body slot, what is refused, and that unlinking, writing or releasing the slot
// lets it go. GPU behaviour is in tests-gpu/targets.gpu.test.ts and tests-gpu/world-pins.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { SOLVER_BUFFERS_3D } from '../src/avbd3d/gpu/buffer-descriptor.ts';
import { B_ANGVEL, B_SIZE, B_VEL, BODY_FLOATS, LINK_ATTACHMENT, LINK_BODY, LINK_PARTICLE, TARGET_FLOATS, TARGET_LINK_WORDS, TARGET_TELEPORT, TARGET_VALID, TG_POS, TG_PREV_POS, TG_PREV_ROT, TG_ROT, TL_IDS, TL_LOCAL, TL_LOCAL_ROT } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { resolveFixedStorage } from '../src/avbd3d/gpu/storage-budget.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** tests/gpu-particles.test.ts's fake device: logs every buffer, write, module, layout, pipeline and dispatch; keeps each buffer's writes. */
function fakeDevice() {
  const log: string[] = [];
  const writes: { label: string; offset: number; bytes: Uint8Array }[] = [];
  const layouts: { label: string; entries: GPUBindGroupLayoutEntry[] }[] = [];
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
    limits: { maxStorageBuffersPerShaderStage: 8, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff?: number, size?: number) {
        const u = bytes(data, dOff, size);
        log.push(`w ${b.label} @${off} ${[...u].join(',')}`);
        writes.push({ label: b.label, offset: off, bytes: u });
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => {
      log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`);
      const l = { label: d.label ?? '', entries: [...d.entries] };
      layouts.push(l);
      return l;
    },
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), {}),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, getBindGroupLayout: () => ({}) };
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
  return { device: device as GPUDevice, log, writes, layouts };
}

/** Floats of a logged upload. */
const floats = (u: Uint8Array) => new Float32Array(u.buffer, u.byteOffset, u.byteLength / 4);

/**
 * A ground, a fixed paddle (slot 1 unsorted), two boxes on a joint and a spring, a box on a world
 * joint and a particle on a world-point distance element (joint slots 0 to 3: joint, spring,
 * world joint, world-point distance).
 */
function scene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(ref, [1, 1, 0.2], 0, 0.5, [3, 0, 0.5]);
  const bs = [0, 1, 2].map((i) => new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 0.6, 0, 0.3]));
  new Joint(ref, bs[0], bs[1], [0.3, 0, 0], [-0.3, 0, 0]);
  new Spring(ref, bs[1], bs[2], [0, 0, 0], [0, 0, 0], 100);
  new Joint(ref, null, bs[2], [1.2, 0, 1], [0, 0, 0], Infinity, 0);
  const p = new Particle(ref, 1, 0.05, [0, 2, 3]);
  new DistanceConstraint(ref, null, p, [0, 2, 4], [0, 0, 0], null, 1);
  return ref;
}

const steps = (gpu: GpuSolver3D) => {
  gpu.step();
  gpu.fuseSparseColors = true;
  gpu.colorCap = 20;
  gpu.step({ targetFraction: 0.5 });
  gpu.fixedColors = gpu.sequentialColors();
  gpu.step();
};

const storageBuffers = (l: { entries: GPUBindGroupLayoutEntry[] }) => l.entries.filter((e) => e.buffer && e.buffer.type !== 'uniform').length;

test('a solver without targets makes, writes and encodes the same with maxTargets 0 as without it', () => {
  const run = (options: Any) => {
    const fake = fakeDevice();
    const gpu = new GpuSolver3D(fake.device, scene(), { spatialSort: false, ...options });
    steps(gpu);
    assert.equal(gpu.targetCapacity, 0);
    assert.deepEqual([gpu.buffers().targets, gpu.buffers().targetCapacity], [null, 0]);
    assert.throws(() => gpu.writeTargets(0, [0, 0, 0, 0, 0, 0, 1]), /no kinematic targets/);
    assert.throws(() => gpu.linkTarget(0, { joint: 2 }), /no kinematic targets/);
    const caps = (gpu as Any).storage.bufferCapacities();
    assert.ok(!('targets' in caps) && !('targetLinks' in caps), 'capacities as before targets');
    return fake.log;
  };
  const plain = run({});
  assert.deepEqual(run({ maxTargets: 0 }), plain);
  assert.ok(!plain.some((l) => /applyTargets|targets 3d|buf targets|buf target links/.test(l)), 'no targets buffer, module, layout or pipeline');
  // pad1 (word 39) stays 0 in every params upload, whatever targetFraction says
  const params = plain.filter((l) => l.startsWith('w params 3d @0 '));
  assert.equal(params.length, 3);
  for (const l of params) assert.equal(Number(new Float32Array(Uint8Array.from(l.split(' ')[4].split(',').map(Number)).buffer)[39]), 0);
});

test('a solver with targets: its buffers, module, four-buffer layout and pipelines; applyTargets first and moveTargetAnchors after warmStartJoints, only while something is linked', () => {
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, scene(), { spatialSort: false, maxTargets: 3 });
  const caps = (gpu as Any).storage.bufferCapacities();
  assert.deepEqual([caps.targets, caps.targetLinks], [3, 3]);
  assert.ok(fake.log.includes(`buf targets ${SOLVER_BUFFERS_3D.targets.bytes!(caps)} ${GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST}`) || fake.log.some((l) => l.startsWith(`buf targets ${3 * TARGET_FLOATS * 4} `)));
  assert.ok(fake.log.some((l) => l.startsWith(`buf target links ${3 * TARGET_LINK_WORDS * 4} `)));
  const layout = fake.layouts.find((l) => l.label === 'targets 3d')!;
  assert.deepEqual(layout.entries.map((e) => e.buffer!.type), ['uniform', 'storage', 'storage', 'read-only-storage', 'read-only-storage']);
  assert.equal(storageBuffers(layout), 4);
  assert.ok(fake.log.includes('pipeline applyTargets applyTargets'));
  assert.ok(fake.log.includes('pipeline moveTargetAnchors moveTargetAnchors'));
  assert.equal(fake.log.filter((l) => l.startsWith('module ') && /fn moveTargetAnchors/.test(l)).length, 1, 'one module for both');
  const stage = (gpu as Any).solve;
  assert.deepEqual(stage.prePasses.map((p: Any) => p.label), ['applyTargets', 'warmStartJoints', 'moveTargetAnchors', 'prepareWorldAnchors', 'warmStartBodies']);
  assert.equal(stage.prePasses[0].layout, layout);
  assert.equal(stage.prePasses[2].layout, layout);
  assert.equal(stage.prePasses[2].group, stage.prePasses[0].group, 'one group for both');
  const b = gpu.buffers();
  assert.equal(b.targetCapacity, 3);
  assert.equal((b.targets as Any).label, 'targets');

  const solveOf = (log: string[]) => log.slice(log.lastIndexOf('begin avbd3d step'));
  const pipes = (log: string[]) => solveOf(log).filter((l) => l.startsWith('pipe ')).map((l) => l.slice(5));
  fake.log.length = 0;
  gpu.step();
  assert.ok(!pipes(fake.log).some((l) => /applyTargets|moveTargetAnchors/.test(l)), 'nothing linked: not encoded');
  gpu.writeTargets(0, [0, 0, 4, 0, 0, 0, 1]);
  gpu.linkTarget(0, { joint: 2 });
  fake.log.length = 0;
  gpu.step({ targetFraction: 0.25 });
  const p = pipes(fake.log);
  assert.equal(p.indexOf('applyTargets'), p.indexOf('warmStartJoints') - 1, 'just before warmStartJoints');
  assert.equal(p.indexOf('moveTargetAnchors'), p.indexOf('warmStartJoints') + 1, 'and the motion just after it');
  // Each: its group, pass entry 0 and one workgroup, then the solve group and entry 0 again
  for (const label of ['applyTargets', 'moveTargetAnchors']) {
    const at = solveOf(fake.log).indexOf(`pipe ${label}`);
    assert.deepEqual(solveOf(fake.log).slice(at + 1, at + 6), ['group 0', 'group 1', 'd 1', 'group 0', 'group 1'], label);
  }
  const params = fake.writes.filter((w) => w.label === 'params 3d').at(-1)!;
  assert.equal(floats(params.bytes)[39], 0.25, 'pad1: the fraction');
  gpu.step();
  assert.equal(floats(fake.writes.filter((w) => w.label === 'params 3d').at(-1)!.bytes)[39], 1, 'default 1');
  gpu.unlinkTarget({ joint: 2 });
  fake.log.length = 0;
  gpu.step();
  assert.ok(!pipes(fake.log).some((l) => /applyTargets|moveTargetAnchors/.test(l)), 'unlinked: not encoded');
});

test('writeTargets: the previous pose is the last written, the first write and teleports jump; one upload of the range', () => {
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, scene(), { spatialSort: false, maxTargets: 3 });
  const upload = () => {
    const w = fake.writes.filter((x) => x.label === 'targets').at(-1)!;
    return { offset: w.offset, f: [...floats(w.bytes)] };
  };
  const s = Math.SQRT1_2;
  gpu.writeTargets(1, [1, 2, 3, 0, 0, 2, 0, 4, 5, 6, 0, 0, 0, 1]);
  let { offset, f } = upload();
  assert.equal(offset, TARGET_FLOATS * 4);
  assert.equal(f.length, 2 * TARGET_FLOATS);
  // First write: both poses the new one (the quaternion normalised), valid and teleport
  assert.deepEqual(f.slice(TG_PREV_POS, TG_PREV_POS + 4), [1, 2, 3, TARGET_VALID | TARGET_TELEPORT]);
  assert.deepEqual(f.slice(TG_PREV_ROT, TG_PREV_ROT + 4), [0, 0, 1, 0]);
  assert.deepEqual(f.slice(TG_POS, TG_POS + 4), [1, 2, 3, 0], 'the scalar lane stays 0');
  assert.deepEqual(f.slice(TG_ROT, TG_ROT + 4), [0, 0, 1, 0]);
  gpu.writeTargets(1, [7, 8, 9, 0, 0, s, s]);
  ({ f } = upload());
  assert.equal(f.length, TARGET_FLOATS);
  assert.deepEqual(f.slice(TG_PREV_POS, TG_PREV_POS + 4), [1, 2, 3, TARGET_VALID], 'previous: the last written; no teleport');
  assert.deepEqual(f.slice(TG_PREV_ROT, TG_PREV_ROT + 4), [0, 0, 1, 0]);
  assert.deepEqual(f.slice(TG_POS, TG_POS + 3), [7, 8, 9]);
  assert.deepEqual(f.slice(TG_ROT, TG_ROT + 4), [0, 0, Math.fround(s), Math.fround(s)]);
  gpu.writeTargets(1, [-1, 0, 0, 0, 0, 0, 1], { teleport: true });
  ({ f } = upload());
  assert.deepEqual(f.slice(TG_PREV_POS, TG_PREV_POS + 4), [-1, 0, 0, TARGET_VALID | TARGET_TELEPORT]);
  // Refused, with nothing uploaded
  const before = fake.writes.length;
  assert.throws(() => gpu.writeTargets(2, [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]), /within the 3 target records/);
  assert.throws(() => gpu.writeTargets(-1, [0, 0, 0, 0, 0, 0, 1]), /within/);
  assert.throws(() => gpu.writeTargets(0, [0, 0, 0, 0, 0, 1]), /7 numbers per target/);
  assert.throws(() => gpu.writeTargets(0, []), /7 numbers per target/);
  assert.throws(() => gpu.writeTargets(0, [0, NaN, 0, 0, 0, 0, 1]), /finite/);
  assert.throws(() => gpu.writeTargets(0, [0, 0, 1e39, 0, 0, 0, 1]), /finite f32/);
  assert.throws(() => gpu.writeTargets(0, [0, 0, 0, 0, 0, 0, 0]), /not zero/);
  assert.equal(fake.writes.length, before);
});

test('links: records as written, world anchors and fixed rigid bodies only, one target per item, growth, release and unlink', () => {
  const fake = fakeDevice();
  const ref = scene();
  const gpu = new GpuSolver3D(fake.device, ref, { spatialSort: false, maxTargets: 2 });
  const link = () => {
    const w = fake.writes.filter((x) => x.label === 'target links').at(-1)!;
    return { offset: w.offset, f: [...floats(w.bytes)], i: [...new Int32Array(w.bytes.buffer, w.bytes.byteOffset, w.bytes.byteLength / 4)] };
  };
  gpu.linkTarget(1, { joint: 2 }, { position: [0, 0, -0.5] });
  let l = link();
  assert.equal(l.offset, 0);
  assert.deepEqual(l.i.slice(TL_IDS, TL_IDS + 4), [LINK_ATTACHMENT, 1, 2, 0]);
  assert.deepEqual(l.f.slice(TL_LOCAL, TL_LOCAL + 3), [0, 0, -0.5]);
  assert.deepEqual(l.f.slice(TL_LOCAL_ROT, TL_LOCAL_ROT + 4), [0, 0, 0, 1]);
  gpu.linkTarget(0, { body: 1 }, { position: [0, 0, 1], rotation: [0, 0, 0, 2] });
  l = link();
  assert.equal(l.offset, TARGET_LINK_WORDS * 4);
  assert.deepEqual(l.i.slice(TL_IDS, TL_IDS + 4), [LINK_BODY, 0, 1, 0]);
  assert.deepEqual(l.f.slice(TL_LOCAL_ROT, TL_LOCAL_ROT + 4), [0, 0, 0, 1], 'normalised');
  // The world-point distance element: a third link grows the records (a new buffer, every record written, a new group)
  const made = fake.log.length;
  gpu.linkTarget(0, { joint: 3 });
  const grown = fake.log.slice(made);
  assert.ok(grown.some((x) => x.startsWith(`buf target links ${4 * TARGET_LINK_WORDS * 4} `)));
  assert.ok(grown.includes('bind targets 3d'));
  l = link();
  assert.equal(l.offset, 0);
  assert.equal(l.i.length, 4 * TARGET_LINK_WORDS);
  assert.deepEqual([l.i[TL_IDS], l.i[TARGET_LINK_WORDS + TL_IDS], l.i[2 * TARGET_LINK_WORDS + TL_IDS + 2]], [LINK_ATTACHMENT, LINK_BODY, 3]);
  assert.equal((gpu as Any).storage.bufferCapacities().targetLinks, 4);

  // Refused, with nothing uploaded
  const before = fake.writes.length;
  assert.throws(() => gpu.linkTarget(0, { joint: 2 }), /already linked/);
  assert.throws(() => gpu.linkTarget(2, { joint: 3 }), /no target 2/);
  assert.throws(() => gpu.linkTarget(0, { joint: 0 }), /not a world joint/);
  assert.throws(() => gpu.linkTarget(0, { joint: 1 }), /not a world joint/, 'a spring');
  assert.throws(() => gpu.linkTarget(0, { joint: 9 }), /no joint slot 9/);
  assert.throws(() => gpu.linkTarget(0, { body: 2 }), /moves under forces/);
  assert.throws(() => gpu.linkTarget(0, { body: gpu.particleBase }), /no rigid body slot/, 'a particle');
  assert.throws(() => gpu.linkTarget(0, { body: 0 }, { position: [0, 0] }), /3 finite f32/);
  assert.throws(() => gpu.linkTarget(0, { body: 0 }, { rotation: [0, 0, 0, 0] }), /not zero/);
  assert.throws(() => gpu.linkTarget(1, { joint: 0 } as Any, { rotation: [0, 0, 0, 1] }), /not a world joint/);
  const world = gpu.appendWorldJoint(3, [1, 1, 1], [0, 0, 0]);
  assert.throws(() => gpu.linkTarget(1, { joint: world }, { rotation: [0, 0, 0, 1] }), /takes no rotation/);
  assert.throws(() => gpu.linkTarget(0, {} as Any), /\{ joint \} or \{ body \}/);
  assert.throws(() => gpu.unlinkTarget({ joint: 0 }), /not linked/);
  assert.equal(fake.writes.filter((w) => w.label === 'target links').length, fake.writes.slice(0, before).filter((w) => w.label === 'target links').length);

  // Unlinking a body zeroes its velocity (not its shape lane); its record is freed and reused first
  gpu.unlinkTarget({ body: 1 });
  const vel = fake.writes.slice(-3);
  assert.equal(vel[0].label, 'target links');
  assert.deepEqual(vel.slice(1).map((w) => [w.label, w.offset, [...floats(w.bytes)]]), [
    ['bodies 3d', (BODY_FLOATS + B_VEL) * 4, [0, 0, 0]],
    ['bodies 3d', (BODY_FLOATS + B_ANGVEL) * 4, [0, 0, 0]],
  ]);
  gpu.linkTarget(1, { body: 0 });
  assert.equal(link().offset, TARGET_LINK_WORDS * 4, 'the freed record');
  // A released joint loses its link (its slot's next joint must not follow the target)
  gpu.releaseJoints([3]);
  assert.throws(() => gpu.unlinkTarget({ joint: 3 }), /not linked/);
  const again = gpu.appendWorldJoint(4, [1, 2, 3], [0, 0, 0]);
  assert.equal(again, 3, 'slot reused');
  gpu.linkTarget(0, { joint: again });
  gpu.destroy();
  assert.throws(() => gpu.writeTargets(0, [0, 0, 0, 0, 0, 0, 1]), /destroyed/);
});

test('pins: a particle region slot of mass 0 is linked at its body slot; refused with mass, outside the region, with a rotation or twice; unlinking zeroes its velocity, and writing or releasing the slot drops the link', () => {
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, scene(), { spatialSort: false, maxTargets: 2 });
  const link = () => {
    const w = fake.writes.filter((x) => x.label === 'target links').at(-1)!;
    return { offset: w.offset, f: [...floats(w.bytes)], i: [...new Int32Array(w.bytes.buffer, w.bytes.byteOffset, w.bytes.byteLength / 4)] };
  };
  const base = gpu.particleBase;
  assert.ok(base >= 5, 'the particle is above the rigid bodies');
  // Refused, with nothing uploaded: the scene's particle has 1 kg
  const before = fake.writes.length;
  assert.throws(() => gpu.linkTarget(0, { particle: 0 }), /particle 0 has mass; a target drives a pinned particle/);
  assert.throws(() => gpu.linkTarget(0, { particle: 1 }), /no particle in region slot 1/);
  assert.throws(() => gpu.linkTarget(0, { particle: -1 }), /no particle in region slot -1/);
  assert.throws(() => gpu.linkTarget(0, { particle: 0.5 }), /no particle in region slot/);
  assert.equal(fake.writes.length, before);
  gpu.setParticleMass(0, 0);
  assert.throws(() => gpu.linkTarget(1, { particle: 0 }, { rotation: [0, 0, 0, 1] }), /a pin follows a point; it takes no rotation/);
  assert.throws(() => gpu.linkTarget(2, { particle: 0 }), /no target 2/);
  gpu.linkTarget(1, { particle: 0 }, { position: [0.25, -0.5, 1] });
  const l = link();
  assert.equal(l.offset, 0);
  assert.deepEqual(l.i.slice(TL_IDS, TL_IDS + 4), [LINK_PARTICLE, 1, base, 0], 'its body slot');
  assert.deepEqual(l.f.slice(TL_LOCAL, TL_LOCAL + 4), [0.25, -0.5, 1, 0]);
  assert.deepEqual(l.f.slice(TL_LOCAL_ROT, TL_LOCAL_ROT + 4), [0, 0, 0, 1]);
  assert.throws(() => gpu.linkTarget(0, { particle: 0 }), /particle 0 is already linked/);
  // A body item at the particle's slot is still refused, and a joint link beside it is its own record
  assert.throws(() => gpu.linkTarget(0, { body: base }), /no rigid body slot/);
  gpu.linkTarget(0, { joint: 2 });
  assert.equal(link().offset, TARGET_LINK_WORDS * 4);

  // Unlinked: the record freed, the particle's velocity zeroed (it stops where it is)
  gpu.unlinkTarget({ particle: 0 });
  const tail = fake.writes.slice(-2);
  assert.deepEqual([tail[0].label, tail[0].offset, [...floats(tail[0].bytes)]], ['target links', 0, new Array(TARGET_LINK_WORDS).fill(0)]);
  assert.deepEqual([tail[1].label, tail[1].offset, [...floats(tail[1].bytes)]], ['bodies 3d', (base * BODY_FLOATS + B_VEL) * 4, [0, 0, 0]]);
  assert.throws(() => gpu.unlinkTarget({ particle: 0 }), /particle 0 is not linked/);

  // A particle given a mass back keeps its link (the pass leaves it alone) until unlinked; one the slot's next particle never inherits
  gpu.linkTarget(1, { particle: 0 });
  gpu.setParticleMass(0, 2);
  assert.equal(floats(fake.writes.filter((w) => w.label === 'bodies 3d' && w.offset === (base * BODY_FLOATS + B_SIZE + 3) * 4).at(-1)!.bytes)[0], 2);
  gpu.writeParticleSlots(0, [new Particle(new Solver(), 0, 0.05, [0, 1, 0])]);
  assert.deepEqual(link().i.slice(TL_IDS, TL_IDS + 4), [0, 0, 0, 0], 'writing the slot drops its link');
  assert.throws(() => gpu.unlinkTarget({ particle: 0 }), /not linked/);
  gpu.linkTarget(1, { particle: 0 });
  gpu.releaseParticleSlots(0, 1);
  assert.throws(() => gpu.unlinkTarget({ particle: 0 }), /not linked/, 'releasing the slot drops it too');
  assert.throws(() => gpu.linkTarget(1, { particle: 0 }), /no particle in region slot 0/, 'a released slot holds no particle');
  // Encoded only while something is linked, as for the other kinds
  gpu.unlinkTarget({ joint: 2 });
  fake.log.length = 0;
  gpu.step();
  assert.ok(!fake.log.some((x) => /pipe (applyTargets|moveTargetAnchors)/.test(x)));
  gpu.destroy();
});

test('refused: maxTargets that is not a whole number, targets with fixed storage, a targetFraction outside 0 to 1', () => {
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene(), { maxTargets: 1.5 }), /maxTargets is a whole number/);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene(), { maxTargets: -1 }), /maxTargets is a whole number/);
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  const plan = resolveFixedStorage({ maxBodies: 16 }, { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 }, LIMITS);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, ref, { fixed: plan, maxTargets: 1 }), /fixed storage budgets no kinematic targets/);
  for (const options of [{}, { maxTargets: 1 }]) {
    const fake = fakeDevice();
    const gpu = new GpuSolver3D(fake.device, scene(), options);
    for (const t of [-0.1, 1.01, NaN, '0.5' as Any]) assert.throws(() => gpu.step({ targetFraction: t }), /targetFraction is from 0 to 1/);
    assert.equal(fake.log.filter((l) => l.startsWith('begin ')).length, 0, 'nothing encoded');
    gpu.step({ targetFraction: 0 });
  }
});
