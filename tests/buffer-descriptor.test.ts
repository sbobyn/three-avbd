// The 3D buffer descriptor (src/avbd3d/gpu/buffer-descriptor.ts, docs/SOLVER_SPLIT.md §6 PR 1):
// on a recording fake device, every buffer GpuSolver3D makes matches a row in label, size and
// usage, at the capacities it then has, through construction, steps and every kind of growth;
// and every row is matched. Record layouts agree with the WGSL structs they describe.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { bufferLabels, bufferUsage, scanBytes, SOLVER_BUFFERS_3D, type BufferCapacities3D, type BufferSpec, type RecordLayout } from '../src/avbd3d/gpu/buffer-descriptor.ts';
import { PRELUDE_3D } from '../src/avbd3d/gpu/layout.ts';
import { refsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { resolveFixedStorage, type StorageLimits } from '../src/avbd3d/gpu/storage-budget.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS: StorageLimits = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

interface FakeBuffer { label: string; size: number; usage: number; destroyed: boolean }

/** Records every buffer made; maps never settle (a pending read keeps its staging buffer). */
function fakeDevice(options: { storage?: number; timestamps?: boolean } = {}) {
  const buffers: FakeBuffer[] = [];
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: options.storage ?? 8, ...LIMITS },
    features: new Set<string>(options.timestamps ? ['timestamp-query'] : []),
    lost: new Promise(() => undefined),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc: GPUBufferDescriptor) {
      const b: Any = { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroyed: false, destroy() { b.destroyed = true; }, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
      buffers.push(b);
      return b;
    },
    createBindGroupLayout: (desc: Any) => ({ label: desc.label, entries: [...desc.entries] }),
    createPipelineLayout: (desc: Any) => ({ bindGroupLayouts: [...desc.bindGroupLayouts] }),
    createShaderModule: (desc: Any) => ({ code: desc.code }),
    createComputePipeline: (desc: Any) => ({ label: desc.label, getBindGroupLayout: () => ({}) }),
    createBindGroup: (desc: Any) => ({ layout: desc.layout, entries: desc.entries }),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, buffers };
}
type Fake = ReturnType<typeof fakeDevice>;

const ROWS = Object.values(SOLVER_BUFFERS_3D) as BufferSpec[];
const SCAN_ROWS = ROWS.filter((r) => r.usage === 'scan');
const capacities = (solver: GpuSolver3D): BufferCapacities3D => (solver as unknown as { storage: { bufferCapacities(): BufferCapacities3D } }).storage.bufferCapacities();

/** PrefixScan scratch in creation order: per level `scan sums <k>` (STORAGE) then an unlabelled 16-byte UNIFORM. */
function scanInstances(fake: Fake): FakeBuffer[][] {
  const out: FakeBuffer[][] = [];
  fake.buffers.forEach((b, i) => {
    const level = /^scan sums (\d+)$/.exec(b.label);
    if (!level) return;
    if (level[1] === '0') out.push([]);
    const params = fake.buffers[i + 1];
    assert.equal(b.usage, GPUBufferUsage.STORAGE, `${b.label} usage`);
    assert.ok(params && params.label === '' && params.size === 16 && params.usage === GPUBufferUsage.UNIFORM, `${b.label} is followed by its level's params`);
    out[out.length - 1].push(b, params);
  });
  return out;
}

/**
 * Every live buffer matches a row at the solver's current capacities, and each applicable row
 * has its buffers live (one, or two for a ping-pong pair). Returns the rows matched.
 */
function check(fake: Fake, solver: GpuSolver3D, seen: Set<FakeBuffer>, what: string, external: FakeBuffer[] = []): Set<string> {
  const c = capacities(solver);
  const used = new Set<string>();
  const scans = scanInstances(fake);
  const scratch = new Set(scans.flat());
  const live = fake.buffers.filter((b) => !b.destroyed && !scratch.has(b) && !external.includes(b));
  const count = new Map<string, number>();
  for (const b of live) {
    const matches = ROWS.filter((r) => r.usage !== 'scan' && bufferLabels(r).includes(b.label) && bufferUsage(r.usage) === b.usage && (r.bytes === null || r.bytes(c) === b.size));
    // A sized row before the per-call staging row
    const row = matches.find((r) => r.bytes !== null) ?? matches[0];
    assert.ok(row, `${what}: a row for buffer '${b.label}' (${b.size} B, usage ${b.usage})`);
    used.add(row.name);
    seen.add(b);
    count.set(row.name, (count.get(row.name) ?? 0) + 1);
  }
  // Each scan is one instance whose buffers sum to its row's bytes
  const liveScans = scans.filter((s) => s.every((b) => !b.destroyed));
  assert.deepEqual(
    liveScans.map((s) => s.reduce((a, b) => a + b.size, 0)).sort((a, b) => a - b),
    SCAN_ROWS.map((r) => r.bytes!(c)).sort((a, b) => a - b),
    `${what}: one live scan per scan row, at its size`,
  );
  for (const s of liveScans) s.forEach((b) => seen.add(b));
  SCAN_ROWS.forEach((r) => used.add(r.name));
  const timed = fake.device.features.has('timestamp-query');
  for (const r of ROWS) {
    if (r.usage === 'scan' || r.name === 'readStaging') continue;
    if (!timed && (r.name === 'timingResolve' || r.name === 'timingRead')) continue;
    if (r.name === 'bodies' && external.length) continue;
    // An adaptive solver makes its pass constants at its first step; only a solver with targets makes their buffers
    const made = (r.name !== 'pass' || c.passEntries > 0) && (!r.capacity.some((n) => n === 'targets' || n === 'targetLinks') || (c.targets ?? 0) > 0);
    assert.equal(count.get(r.name) ?? 0, made ? (r.pingPong ? 2 : 1) : 0, `${what}: live '${r.name}' buffers`);
  }
  return used;
}

function scene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 1, 10], 0, 0.5, [0, -0.5, 0]);
  for (let i = 0; i < 3; i++) new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 2, 2, 0]);
  return ref;
}

const cube = (s: number) => convexHull([-s, -s, -s, s, -s, -s, -s, s, -s, s, s, -s, -s, -s, s, s, -s, s, -s, s, s, s, s, s])!;

test('every buffer the solver makes matches a descriptor row, through construction, steps and growth, and every row is matched', () => {
  const used = new Set<string>();
  const add = (s: Set<string>) => s.forEach((n) => used.add(n));

  // Adaptive, hulls on, timestamps: every kind of growth
  {
    const fake = fakeDevice({ storage: 9, timestamps: true });
    const seen = new Set<FakeBuffer>();
    const solver = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8 });
    assert.ok(solver.hulls);
    add(check(fake, solver, seen, 'built'));
    solver.step();
    add(check(fake, solver, seen, 'first step (pass constants)'));
    const before = capacities(solver);
    solver.appendJoints(Array.from({ length: 300 }, () => ({ a: 1, b: 2, rA: [1, 0, 0], rB: [-1, 0, 0] })));
    assert.ok(capacities(solver).joints > before.joints, 'joints grew');
    add(check(fake, solver, seen, 'joint growth'));
    solver.step();
    assert.ok(capacities(solver).staticWords > before.staticWords, 'statics grew');
    add(check(fake, solver, seen, 'statics growth'));
    solver.adapt({ contacts: 4 * before.contacts, pairs: 4 * before.pairs, manifolds: 4 * before.manifolds, overflow: 7, clashes: 1, colors: 60, tailBodies: 0 });
    assert.ok(capacities(solver).contacts > before.contacts && capacities(solver).manifolds > before.manifolds && capacities(solver).pairs > before.pairs, 'contact storage grew');
    add(check(fake, solver, seen, 'contact growth'));
    solver.step();
    assert.ok(capacities(solver).passEntries > before.passEntries, 'pass constants grew');
    add(check(fake, solver, seen, 'pass constant growth'));
    for (let k = 0; k < 120; k++) solver.pinHull(cube(0.1 + k / 1000));
    assert.ok(capacities(solver).hullVec4s > before.hullVec4s, 'hulls grew');
    add(check(fake, solver, seen, 'hull growth'));
    assert.equal(solver.addBody(new Rigid(new Solver(), [0.5, 0.5, 0.5], 1, 0.5, [9, 2, 0])), 4);
    assert.equal(capacities(solver).scannedBodies, 5);
    add(check(fake, solver, seen, 'adjacency scan remade for a new body'));
    void solver.readBodies();
    add(check(fake, solver, seen, 'a pending readback'));
    assert.ok(used.has('readStaging'));
    assert.deepEqual(fake.buffers.filter((b) => !seen.has(b)), [], 'every buffer ever made was matched while live');
    solver.destroy();
    // (Except the pending read's staging, which its settling destroys)
    assert.deepEqual(fake.buffers.filter((b) => !b.destroyed).map((b) => b.usage), [GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST], 'destroy releases every other buffer');
  }

  // Fixed storage: made once at the plan's sizes
  {
    const fake = fakeDevice();
    const seen = new Set<FakeBuffer>();
    const plan = resolveFixedStorage({ maxBodies: 16 }, { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 }, LIMITS);
    const solver = new GpuSolver3D(fake.device, scene(), { fixed: plan });
    const c = capacities(solver);
    assert.deepEqual(c, { bodies: 16, joints: 256, pairs: 4096, contacts: 8192, manifolds: 4096, hullVec4s: 4096, staticWords: plan.staticWords, passEntries: plan.passEntries, scannedBodies: 16 });
    add(check(fake, solver, seen, 'fixed'));
    solver.step();
    add(check(fake, solver, seen, 'fixed, stepped'));
    assert.deepEqual(fake.buffers.filter((b) => !seen.has(b)), []);
  }

  // A caller's body buffer is not the solver's
  {
    const fake = fakeDevice();
    const seen = new Set<FakeBuffer>();
    const own = fake.device.createBuffer({ label: 'caller bodies', size: 8 * 160, usage: 0 }) as unknown as FakeBuffer;
    const solver = new GpuSolver3D(fake.device, scene(), { bodyBuffer: own as unknown as GPUBuffer });
    add(check(fake, solver, seen, 'caller body buffer', [own]));
    assert.ok(!fake.buffers.some((b) => b.label === 'bodies 3d'));
  }

  // Kinematic targets (D1-6): the target records once, the link records replaced as they grow
  {
    const fake = fakeDevice();
    const seen = new Set<FakeBuffer>();
    const solver = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8, maxTargets: 2 });
    assert.deepEqual([capacities(solver).targets, capacities(solver).targetLinks], [2, 2]);
    add(check(fake, solver, seen, 'targets'));
    // Three world anchors on two link records
    for (let b = 1; b <= 3; b++) solver.linkTarget(0, { joint: solver.appendWorldJoint(b, [b * 2, 2, 1], [0, 0, 0]) });
    assert.equal(capacities(solver).targetLinks, 4, 'links grew');
    add(check(fake, solver, seen, 'target link growth'));
    solver.step();
    add(check(fake, solver, seen, 'targets, stepped'));
    assert.deepEqual(fake.buffers.filter((b) => !seen.has(b)), []);
  }

  assert.deepEqual(ROWS.map((r) => r.name).filter((n) => !used.has(n)), [], 'no row is unmatched');
});

test('the budget and the descriptor agree, and scan rows are their PrefixScans', () => {
  const plan = resolveFixedStorage({ maxBodies: 1000 }, { growth: 'fixed', pairs: 8001, contacts: 9001, manifolds: 4097, joints: 257, hullVec4s: 4097 }, LIMITS);
  const c: BufferCapacities3D = { bodies: 1000, joints: 257, pairs: 8001, contacts: 9001, manifolds: 4097, hullVec4s: 4097, staticWords: plan.staticWords, passEntries: plan.passEntries, scannedBodies: 1000 };
  for (const r of ROWS) {
    if (r.bytes === null || r.name.startsWith('timing')) continue;
    assert.equal(plan.buffers[r.name], r.bytes(c) * (r.pingPong ? 2 : 1), r.name);
  }
  assert.equal(SOLVER_BUFFERS_3D.adjacencyScan.bytes!(c), scanBytes(1001));
});

test('stable rows are the approved set, and labels are unique', () => {
  assert.deepEqual(ROWS.filter((r) => r.stability === 'stable').map((r) => r.name).sort(), ['bodies', 'contacts', 'counters', 'filters', 'hulls', 'jointInfo', 'joints', 'manifolds', 'targets']);
  const labels = ROWS.filter((r) => r.label && r.usage !== 'scan').flatMap(bufferLabels);
  assert.equal(new Set(labels).size, labels.length);
  for (const [name, r] of Object.entries(SOLVER_BUFFERS_3D)) {
    assert.equal(r.name, name);
    assert.ok(Object.isFrozen(r) && Object.isFrozen(r.access) && Object.isFrozen(r.capacity), name);
  }
});

/** A WGSL struct's fields as record fields (vec3 aligned to 4 words, as WGSL lays out storage). */
function structFields(wgsl: string, name: string): RecordLayout['fields'] {
  const body = new RegExp(`struct ${name} \\{([^}]*)\\}`).exec(wgsl);
  assert.ok(body, `struct ${name}`);
  const out: Record<string, { offset: number; type: string; lanes: number }> = {};
  let offset = 0;
  for (const m of body[1].matchAll(/(\w+)\s*:\s*(vec([234])([fui])|f32|u32|i32)\s*,/g)) {
    const lanes = m[3] ? Number(m[3]) : 1;
    const type = m[4] ? { f: 'f32', u: 'u32', i: 'i32' }[m[4]]! : m[2];
    const align = lanes === 1 ? 1 : lanes === 2 ? 2 : 4;
    offset = Math.ceil(offset / align) * align;
    out[m[1]] = { offset, type, lanes };
    offset += lanes;
  }
  return out as RecordLayout['fields'];
}

test('record layouts are the WGSL structs, field for field', () => {
  const D = SOLVER_BUFFERS_3D;
  assert.deepEqual({ ...D.bodies.record!.fields }, structFields(PRELUDE_3D, 'Body'));
  assert.deepEqual({ ...D.joints.record!.fields }, structFields(PRELUDE_3D, 'Joint'));
  assert.deepEqual({ ...D.manifolds.record!.fields }, structFields(PRELUDE_3D, 'Manifold'));
  assert.deepEqual({ ...D.contacts.record!.fields }, structFields(PRELUDE_3D, 'Contact'));
  assert.deepEqual({ ...D.params.record!.fields }, structFields(PRELUDE_3D, 'Params'));
  assert.deepEqual({ ...D.refs.record!.fields }, structFields(refsWGSL, 'RefPose'));
  for (const r of ROWS) {
    if (!r.record) continue;
    const words = new Set<number>();
    for (const [field, f] of Object.entries(r.record.fields)) {
      for (let w = f.offset; w < f.offset + f.lanes; w++) {
        assert.ok(w < r.record.words, `${r.name}.${field} inside the record`);
        assert.ok(!words.has(w), `${r.name}.${field} overlaps no other field`);
        words.add(w);
      }
    }
  }
});
