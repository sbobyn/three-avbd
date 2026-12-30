// The GPU particle block's host side (docs/DEFORMABLES_DESIGN.md §2, D1-3), on a recording fake
// device: descriptor version 2 and the solver's particle fields; a rigid-only solver (no
// particles, or maxParticles 0) makes and writes exactly the same; the region's placement and
// params; the slot map for particles created between rigid bodies; what is refused (a custom
// solve module, fixed storage, particles through the rigid-body calls); and no layout past eight
// storage buffers. GPU behaviour is in tests-gpu/particles.gpu.test.ts.
//
// Distance elements (D1-4): T_DISTANCE records as written, and the solve module each solver
// compiles: rigid-only solvers the modules they compiled before, the rigid primal's distance rows
// only with an element on a rigid body. GPU behaviour is in tests-gpu/distance.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ARGS_WORDS, MAX_COLORS, NO_COLOR } from '../src/core/gpu-layout.ts';
import { BUFFER_DESCRIPTOR_VERSION, SOLVER_BUFFERS_3D } from '../src/avbd3d/gpu/buffer-descriptor.ts';
import { BODY_FLOATS, B_ANGVEL, J_DIST_C0, J_DIST_LAMBDA, J_DIST_PENALTY, J_DIST_REST, J_DIST_STIFFNESS, J_RA, J_RB, JOINT_FLOATS, SHAPE_PARTICLE, T_DISTANCE } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLWithDistance } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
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

/** Logs every buffer, write, module, layout, pipeline and dispatch; keeps each buffer's last write. */
function fakeDevice() {
  const log: string[] = [];
  const last = new Map<string, Uint8Array>();
  const layouts: { label: string; entries: GPUBindGroupLayoutEntry[] }[] = [];
  const pipelines: { entryPoint: string; layouts: unknown[] }[] = [];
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
        if (off === 0) last.set(b.label, u);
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
      pipelines.push({ entryPoint: d.compute.entryPoint, layouts: d.layout?.bindGroupLayouts ?? [] });
      return { label: d.label, entryPoint: d.compute.entryPoint, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: () => ({}),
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
  return { device: device as GPUDevice, log, last, layouts, pipelines };
}

function rigidScene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const bs = [0, 1, 2].map((i) => new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 0.6, 0, 0.3]));
  new Joint(ref, bs[0], bs[1], [0.3, 0, 0], [-0.3, 0, 0]);
  new Spring(ref, bs[1], bs[2], [0, 0, 0], [0, 0, 0], 100);
  new Joint(ref, null, bs[2], [1.2, 0, 1], [0, 0, 0], Infinity, 0);
  return ref;
}

/** Rigid bodies and particles created interleaved: box, particle, box, particle, particle. */
function mixedScene(): { ref: Solver; rigid: Rigid[]; particles: Particle[] } {
  const ref = new Solver();
  const r0 = new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const p0 = new Particle(ref, 1, 0.05, [0, 0, 3]);
  const r1 = new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [0, 0, 2]);
  const p1 = new Particle(ref, 0, 0.05, [0, 0, 4]);
  const p2 = new Particle(ref, 0.5, 0.05, [0.5, 0, 3]);
  new Joint(ref, r1, p0, [0, 0, 0.5], [0, 0, 0], Infinity, 0);
  new Spring(ref, p1, p0, [0, 0, 0], [0, 0, 0], 500, 1);
  new Spring(ref, p0, p2, [0, 0, 0], [0, 0, 0], 500, 0.5);
  return { ref, rigid: [r0, r1], particles: [p0, p1, p2] };
}

const steps = (gpu: GpuSolver3D) => {
  gpu.step();
  gpu.fuseSparseColors = true;
  gpu.colorCap = 20;
  gpu.step();
  gpu.fixedColors = gpu.sequentialColors();
  gpu.step();
};

test('descriptor version 2: the args row grows by the particle triples only with a region, and buffers() reports the region', () => {
  assert.equal(BUFFER_DESCRIPTOR_VERSION, 2);
  const args = SOLVER_BUFFERS_3D.args;
  assert.deepEqual([...args.capacity], ['particles']);
  const c = { bodies: 512, joints: 1, pairs: 1, contacts: 1, manifolds: 1, hullVec4s: 1, staticWords: 1, passEntries: 1, scannedBodies: 512 };
  assert.equal(args.bytes!(c), (ARGS_WORDS + 3) * 4, 'rigid-only: unchanged');
  assert.equal(args.bytes!({ ...c, particles: 0 }), (ARGS_WORDS + 3) * 4);
  assert.equal(args.bytes!({ ...c, particles: 3 }), (ARGS_WORDS + 3 + 3 * MAX_COLORS) * 4);
  assert.match(SOLVER_BUFFERS_3D.bodies.note ?? '', /particle/);

  const rigid = new GpuSolver3D(fakeDevice().device, rigidScene());
  const r = rigid.buffers();
  assert.deepEqual([r.particleBase, r.particleCount, r.particleCapacity], [0, 0, 0]);
  const { ref } = mixedScene();
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, ref, { maxParticles: 10 });
  const b = gpu.buffers();
  assert.deepEqual([b.particleBase, b.particleCount, b.particleCapacity], [gpu.particleBase, 3, 10]);
  assert.equal(b.particleBase % 256, 0);
  assert.ok(b.particleBase >= gpu.bodyCount && b.particleBase + 10 <= gpu.bodyCapacity);
  // The default capacity: room for 1024 more rigid bodies, then the region
  assert.equal(gpu.bodyCapacity, 1280 + 10);
  assert.equal(b.particleBase, 1280);
  // The buffers made match the descriptor's rows at the region's capacities
  const caps = (gpu as Any).storage.bufferCapacities();
  assert.equal(caps.particles, 10);
  const argsBuf = fake.log.filter((l) => l.startsWith('buf indirect args '));
  assert.deepEqual(argsBuf.map((l) => Number(l.split(' ')[3])), [args.bytes!(caps)]);
  assert.ok(fake.log.includes(`buf bodies 3d ${SOLVER_BUFFERS_3D.bodies.bytes!(caps)} ${fake.log.find((l) => l.startsWith('buf bodies 3d '))!.split(' ')[4]}`));
});

test('a rigid-only solver makes and writes the same with maxParticles 0 as without it', () => {
  const run = (options: Any) => {
    const fake = fakeDevice();
    const gpu = new GpuSolver3D(fake.device, rigidScene(), { spatialSort: false, ...options });
    steps(gpu);
    assert.equal(gpu.particleBase, 0);
    assert.equal(gpu.blockSlots, gpu.bodyCount);
    assert.ok(!fake.pipelines.some((p) => p.entryPoint === 'primalParticles'), 'no particle pipeline');
    assert.equal(Number(fake.log.find((l) => l.startsWith('buf indirect args '))!.split(' ')[3]), (ARGS_WORDS + 3) * 4);
    return fake.log;
  };
  const plain = run({});
  assert.deepEqual(run({ maxParticles: 0 }), plain);
  assert.ok(!plain.some((l) => l.includes('particleGroup') || l.includes('particleBucket')), 'no particle WGSL in any module');
});

test('a particle solver: params hold the block slots and particleBase, records are particle records, slots follow creation order within each kind', () => {
  const { ref, rigid, particles } = mixedScene();
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, ref, { spatialSort: false, maxParticles: 4 });
  // Rigid bodies from slot 0 and particles from particleBase, whatever the order they were made in
  assert.deepEqual(rigid.map((b) => gpu.gpuIndex(ref.bodies.indexOf(b))), [0, 1]);
  assert.deepEqual(particles.map((p) => gpu.gpuIndex(ref.bodies.indexOf(p))), [0, 1, 2].map((k) => gpu.particleBase + k));
  assert.equal(gpu.bodyCount, 2);
  assert.equal(gpu.particleCount, 3);
  assert.equal(gpu.blockSlots, gpu.particleBase + 3);
  // Gauss-Seidel order: the reference's, over both kinds (its last body first)
  const colors = gpu.sequentialColors();
  assert.equal(colors.length, gpu.blockSlots);
  assert.deepEqual([colors[gpu.particleBase + 2], colors[1], colors[gpu.particleBase], colors[0], colors[gpu.particleBase + 1]], [0, 1, 2, NO_COLOR, NO_COLOR]);

  gpu.step();
  const params = fake.last.get('params 3d')!;
  const u = new Uint32Array(params.buffer, params.byteOffset, params.byteLength / 4);
  const f = new Float32Array(params.buffer, params.byteOffset, params.byteLength / 4);
  assert.equal(u[7], gpu.blockSlots, 'bodyCount word: every block slot (topology and solve)');
  assert.equal(f[38], gpu.particleBase, 'pad0: particleBase');
  // The body upload: rigid records from 0, the gap disabled, particle records tagged SHAPE_PARTICLE
  const writes = fake.log.filter((l) => l.startsWith('w bodies 3d @'));
  assert.ok(writes.some((l) => l.startsWith(`w bodies 3d @${gpu.particleBase * BODY_FLOATS * 4} `)), 'particles written at particleBase');
  const at = writes.find((l) => l.startsWith(`w bodies 3d @${gpu.particleBase * BODY_FLOATS * 4} `))!;
  const rec = new Float32Array(Uint8Array.from(at.split(' ')[4].split(',').map(Number)).buffer);
  for (let k = 0; k < 3; k++) assert.equal(rec[k * BODY_FLOATS + B_ANGVEL + 3], SHAPE_PARTICLE);
  assert.deepEqual([...rec.subarray(4, 8)], [0, 0, 0, 1], 'identity rotation');
  // The particle pass follows the rigid primal in each colour
  const primal = fake.pipelines.find((p) => p.entryPoint === 'primal')!;
  const particle = fake.pipelines.find((p) => p.entryPoint === 'primalParticles')!;
  assert.deepEqual(particle.layouts, primal.layouts, 'on the solve layouts: no new binding');
  const order = fake.log.filter((l) => l === 'pipe primal' || l === 'pipe primalParticles');
  assert.ok(order.length > 0 && order.every((l, i) => l === (i % 2 ? 'pipe primalParticles' : 'pipe primal')));
});

test('no bind group layout of a particle solver has more than eight storage buffers', () => {
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, mixedScene().ref);
  steps(gpu);
  for (const l of fake.layouts) {
    const storage = l.entries.filter((e) => e.buffer && e.buffer.type !== 'uniform').length;
    assert.ok(storage <= 8, `${l.label}: ${storage} storage buffers`);
  }
});

test('refused: particles with a custom solve module or fixed storage, too few slots, particles as rigid bodies', () => {
  const device = fakeDevice().device;
  assert.throws(() => new GpuSolver3D(device, mixedScene().ref, { shaders: { solve: solveWGSL } }), /custom solve module \(shaders\.solve\) has no primalParticles/);
  // maxParticles 0 refuses a reference with particles rather than solving them as boxes
  assert.throws(() => new GpuSolver3D(device, mixedScene().ref, { maxParticles: 0 }), /3 particles, more than maxParticles \(0\)/);
  assert.throws(() => new GpuSolver3D(device, mixedScene().ref, { maxParticles: 2.5 }), /whole number/);
  assert.throws(() => new GpuSolver3D(device, rigidScene(), { maxParticles: 4, shaders: { solve: solveWGSL } }), /custom solve module/);
  assert.throws(() => new GpuSolver3D(device, mixedScene().ref, { bodyCapacity: 300, maxParticles: 100 }), /cannot hold 2 rigid bodies below 100 particle slots/);
  const plan = resolveFixedStorage({ maxBodies: 1000 }, { growth: 'fixed', pairs: 8001, contacts: 9001, manifolds: 4097, joints: 257, hullVec4s: 4097 }, LIMITS);
  assert.throws(() => new GpuSolver3D(device, mixedScene().ref, { fixed: plan }), /fixed storage budgets no particle region/);

  // (Distance elements, refused here until D1-4, are solved: see the tests below)
  const ok = mixedScene().ref;
  const gpu = new GpuSolver3D(device, ok, { spatialSort: false });

  // Particles do not go through the rigid-body calls
  const loose = new Particle(new Solver(), 1, 0.1, [0, 0, 1]);
  assert.throws(() => gpu.addBodies([loose]), /addBodies: a Particle is not a rigid body/);
  assert.throws(() => gpu.rewriteBodies([0], [loose]), /rewriteBodies: a Particle is not a rigid body/);
  // appendJoints names bodies by index below bodyCount: a particle slot is not one
  assert.throws(() => gpu.appendJoints([{ a: 1, b: gpu.particleBase, rA: [0, 0, 0], rB: [0, 0, 0] }]), /an integer below 2/);
});

test('adding bodies and changing the particle count compile nothing: every scan on a device shares two pipelines', () => {
  const { device, log } = fakeDevice();
  const compiled = () => log.filter((l) => l.startsWith('pipeline ') || l.startsWith('module '));
  const scans = (of: string[]) => of.filter((l) => /^pipeline (scanBlocks|addBlocks) /.test(l)).length;
  const gpu = new GpuSolver3D(device, mixedScene().ref, { maxParticles: 10, spatialSort: false });
  gpu.step();
  assert.equal(scans(compiled()), 2, 'grid, colour and adjacency scans');

  const before = compiled().length;
  for (let i = 0; i < 4; i++) assert.ok(gpu.addBodies([new Rigid(new Solver(), [1, 1, 1], 1, 0.5, [i * 2, 2, 5])]) >= 0);
  gpu.writeParticleSlots(3, [new Particle(new Solver(), 1, 0.05, [2, 0, 3])]);
  gpu.setParticleCount(4);
  gpu.step();
  assert.deepEqual(compiled().slice(before), []);

  new GpuSolver3D(device, rigidScene());
  assert.equal(scans(compiled()), 2, 'a second solver on the device');
  const other = fakeDevice();
  new GpuSolver3D(other.device, rigidScene());
  assert.equal(scans(other.log), 2, 'another device has its own');
});

/** mixedScene with distance elements: hard between particles and from a world point, ramped to a rigid body when `rigid`. */
function distanceScene(rigid: boolean): { ref: Solver; elements: DistanceConstraint[] } {
  const { ref, rigid: [, box], particles: [p0, p1, p2] } = mixedScene();
  const elements = [
    new DistanceConstraint(ref, p1, p2, [0, 0, 0], [0, 0, 0], null, 1.2),
    new DistanceConstraint(ref, null, p2, [1, 0, 4], [0, 0, 0], 300),
  ];
  if (rigid) elements.push(new DistanceConstraint(ref, p0, box, [0, 0, 0], [0.25, 0, 0.25], 800));
  return { ref, elements };
}

test('distance: records are T_DISTANCE in the joint table, in the reference\'s creation order, with its warm-start state', () => {
  const { ref, elements } = distanceScene(true);
  const [hard, world, ramped] = elements;
  // Mid-run warm-start state, as seedFrom would carry it
  hard.penalty = 1234;
  hard.lambda = -5.5;
  hard.C0 = 0.01;
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, ref, { spatialSort: false });
  assert.equal(gpu.jointCount, 6, 'a joint, two springs, three elements');
  const writes = fake.log.filter((l) => l.startsWith('w joints 3d @'));
  const record = (slot: number) => {
    const at = writes.find((l) => l.startsWith(`w joints 3d @${slot * JOINT_FLOATS * 4} `))!;
    return new Float32Array(Uint8Array.from(at.split(' ')[4].split(',').map(Number)).buffer);
  };
  const info = gpu.jointInfo();
  const slot = (p: Particle | Rigid | null) => (p ? gpu.gpuIndex(ref.bodies.indexOf(p)) : -1);
  for (const [k, e] of [[3, hard], [4, world], [5, ramped]] as const) {
    assert.deepEqual([...info.subarray(k * 4, k * 4 + 4)], [T_DISTANCE, slot(e.bodyA), slot(e.bodyB), 0], `slot ${k} info`);
    const o = record(k);
    const expected = new Float32Array(JOINT_FLOATS);
    expected[J_DIST_PENALTY] = e.penalty;
    expected[J_DIST_STIFFNESS] = e.stiffness === Infinity ? 3e38 : e.stiffness;
    expected[J_DIST_LAMBDA] = e.lambda;
    expected[J_DIST_C0] = e.C0;
    expected.set(e.rA, J_RA);
    expected[J_DIST_REST] = e.rest;
    expected.set(e.rB, J_RB);
    assert.deepEqual([...o], [...expected], `slot ${k} record`);
  }
  assert.equal(record(3)[J_DIST_STIFFNESS] >= 1e30, true, 'a hard row is BIG, never Infinity');
  assert.equal(record(4)[J_RA + 2], 4, 'a world element holds the world point in rA');
});

test('distance: a rigid-only solver compiles the modules it did; the rigid primal gets distance rows only with an element on a rigid body', () => {
  // The exported custom-solve source and the built-in variants are what they were (the SHA-256 of
  // solveWGSL is pinned in damping.test.ts and world-anchors.test.ts)
  assert.equal(solveWGSLWithDistance('none'), solveBodyAuxWGSL);
  assert.equal(solveWGSLWithDistance('none', true), sensorProofSolveWGSL);
  assert.ok(!solveWGSL.includes('T_DISTANCE') && !solveBodyAuxWGSL.includes('T_DISTANCE'));
  // 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702.
  // With the opt-outs the modules this test asserted before; by default their guarded variants
  for (const optOut of [true, false]) {
    const guard = optOut ? (code: string) => code : (code: string) => stabilityWGSL(code, { updateGuard: true });
    const modules = (ref: Solver) => {
      const fake = fakeDevice();
      // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
      const gpu = new GpuSolver3D(fake.device, ref, { clashFallback: 'serial', spatialSort: false, ...(optOut ? { stability: { updateGuard: false }, hullVertexContacts: false } : {}) });
      steps(gpu);
      return fake.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
    };
    const solveModule = (codes: string[]) => codes.find((c) => c.includes('fn primalSparse('))!;
    const rigid = modules(rigidScene());
    assert.equal(solveModule(rigid), guard(solveBodyAuxWGSL), 'rigid-only: the built-in module as before');
    assert.ok(!rigid.some((c) => c.includes('T_DISTANCE')), 'no distance code in any module');
    // Elements on particles and the world only: warm start and dual, and the rigid primal unchanged
    const particleOnly = solveModule(modules(distanceScene(false).ref));
    assert.equal(particleOnly, guard(solveWGSLWithDistance('particles')));
    assert.ok(particleOnly.includes('fn warmStartDistance(') && particleOnly.includes('fn dualDistance('));
    assert.ok(!particleOnly.includes('addDistance('), 'the rigid primal has no distance rows');
    const addJoint = (code: string) => code.slice(code.indexOf('fn addJoint('), code.indexOf('// --- Contacts'));
    assert.equal(addJoint(particleOnly), addJoint(solveBodyAuxWGSL));
    // An element on a rigid body: addJoint's first branch, to a function of its own
    const withRigid = solveModule(modules(distanceScene(true).ref));
    assert.equal(withRigid, guard(solveWGSLWithDistance('rigid')));
    assert.match(addJoint(withRigid), /let t = info\[j\]\.x;\n  if \(t == T_DISTANCE\) \{\n    addDistance\(acc, j, alpha, i\);\n    return;\n  \}\n  let a = info\[j\]\.y;/);
    // Two rigid bodies, no particle: the same, and no particle pipeline
    const twoRigid = rigidScene();
    new DistanceConstraint(twoRigid, twoRigid.bodies[1], twoRigid.bodies[3], [0, 0, 0], [0, 0, 0], 500);
    const rigidCodes = modules(twoRigid);
    assert.equal(solveModule(rigidCodes), guard(solveWGSLWithDistance('rigid')));
    assert.ok(!rigidCodes.some((c) => c.includes('fn primalParticles(')));
  }
});

test('distance: refused with a custom solve module, and when seeding from a reference that needs other distance code', () => {
  const device = fakeDevice().device;
  const twoRigid = rigidScene();
  new DistanceConstraint(twoRigid, twoRigid.bodies[1], twoRigid.bodies[3], [0, 0, 0], [0, 0, 0], 500);
  assert.throws(() => new GpuSolver3D(device, twoRigid, { shaders: { solve: solveWGSL } }), /custom solve module \(shaders\.solve\) has no distance elements/);
  // Built from particle-only elements, seeded from one with an element on a rigid body
  const { ref } = distanceScene(false);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  new DistanceConstraint(ref, ref.bodies[1], ref.bodies[2], [0, 0, 0], [0, 0, 0]);
  assert.throws(() => gpu.seedFrom(ref), /seedFrom: distance elements differ from the reference/);
  // and a rigid-only solver from a reference that has gained one
  const plain = rigidScene();
  const rigidGpu = new GpuSolver3D(device, plain, { spatialSort: false });
  new DistanceConstraint(plain, null, plain.bodies[2], [0, 0, 3], [0, 0, 0]);
  assert.throws(() => rigidGpu.seedFrom(plain), /distance elements differ/);
  // The same set seeds
  const same = distanceScene(true).ref;
  new GpuSolver3D(device, same, { spatialSort: false }).seedFrom(same);
});
