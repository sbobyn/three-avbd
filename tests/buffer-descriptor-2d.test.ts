// The 2D buffer descriptor (src/avbd2d/gpu/buffer-descriptor.ts, docs/SOLVER_SPLIT.md §5 PR 7), as
// tests/buffer-descriptor.test.ts holds the 3D one: on a recording fake device, every buffer
// GpuSolver2D makes matches a row in label, size and usage at the capacities it then has, through
// construction, steps and every kind of growth, and every row is matched. Record layouts agree
// with the WGSL structs they describe.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { bufferLabels, bufferUsage, SOLVER_BUFFERS_2D, type BufferCapacities2D } from '../src/avbd2d/gpu/buffer-descriptor.ts';
import { PRELUDE } from '../src/avbd2d/gpu/layout.ts';
import { GpuSolver2D } from '../src/avbd2d/gpu/solver.ts';
import { scanBytes, type RecordLayout } from '../src/core/buffer-spec.ts';
import { sceneByName } from '../src/avbd2d/ref/scenes.ts';
import { parallelParams, Solver } from '../src/avbd2d/ref/solver.ts';
import { SoaSolver2D } from '../src/avbd2d/soa/solver.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

interface FakeBuffer { label: string; size: number; usage: number; destroyed: boolean }

/** Records every buffer made; maps never settle (a pending read keeps its staging buffer). */
function fakeDevice(options: { timestamps?: boolean } = {}) {
  const buffers: FakeBuffer[] = [];
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: 8, maxStorageBufferBindingSize: 2 ** 30 },
    features: new Set<string>(options.timestamps ? ['timestamp-query'] : []),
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
  };
  return { device: device as GPUDevice, buffers };
}
type Fake = ReturnType<typeof fakeDevice>;

const ROWS = Object.values(SOLVER_BUFFERS_2D);
const SCAN_ROWS = ROWS.filter((r) => r.usage === 'scan');
const capacities = (solver: GpuSolver2D): BufferCapacities2D => (solver as unknown as { storage: { bufferCapacities(): BufferCapacities2D } }).storage.bufferCapacities();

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

/** Every live buffer matches a row at the solver's current capacities, and each applicable row has its buffers live. Returns the rows matched. */
function check(fake: Fake, solver: GpuSolver2D, seen: Set<FakeBuffer>, what: string, external: FakeBuffer[] = []): Set<string> {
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
    // The pass constants are made at the first step
    const made = r.name !== 'pass' || c.passEntries > 0;
    assert.equal(count.get(r.name) ?? 0, made ? (r.pingPong ? 2 : 1) : 0, `${what}: live '${r.name}' buffers`);
  }
  return used;
}

function scene(): SoaSolver2D {
  const ref = new Solver();
  Object.assign(ref, parallelParams());
  sceneByName('Rope').build!(ref);
  const soa = new SoaSolver2D();
  soa.loadFromReference(ref);
  return soa;
}

test('every buffer the 2D solver makes matches a descriptor row, through construction, steps and growth, and every row is matched', () => {
  const used = new Set<string>();
  const add = (s: Set<string>) => s.forEach((n) => used.add(n));
  const fake = fakeDevice({ timestamps: true });
  const seen = new Set<FakeBuffer>();
  const solver = new GpuSolver2D(fake.device, scene(), { bodyCapacity: 64 });
  add(check(fake, solver, seen, 'built'));
  solver.step();
  add(check(fake, solver, seen, 'first step (statics, pass constants)'));
  const before = capacities(solver);
  for (let k = 0; k < 300; k++) solver.appendJoint(0, 1, [0, 0], [0, 0], [1e5, 1e5, 0]);
  assert.ok(capacities(solver).joints > before.joints, 'joints grew');
  add(check(fake, solver, seen, 'joint growth'));
  solver.adapt({ contacts: 4 * before.contacts, pairs: 4 * before.pairs, overflow: 3, clashes: 1, colors: 60 });
  assert.ok(capacities(solver).contacts > before.contacts && capacities(solver).pairs > before.pairs, 'contact storage grew');
  add(check(fake, solver, seen, 'contact growth'));
  solver.step();
  assert.ok(capacities(solver).passEntries > before.passEntries, 'pass constants grew');
  add(check(fake, solver, seen, 'pass constant growth'));
  assert.equal(solver.addBody([1, 1], 1, 0.5, [9, 2, 0], [0, 0, 0]), solver.bodyCount - 1);
  assert.equal(capacities(solver).scannedBodies, solver.bodyCount);
  add(check(fake, solver, seen, 'adjacency scan remade for a new body'));
  void solver.readBodies();
  add(check(fake, solver, seen, 'a pending readback'));
  assert.deepEqual(fake.buffers.filter((b) => !seen.has(b)), [], 'every buffer ever made was matched while live');
  solver.destroy();
  // (Except the pending read's staging, which its settling destroys)
  assert.deepEqual(fake.buffers.filter((b) => !b.destroyed).map((b) => b.usage), [GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST], 'destroy releases every other buffer');

  // A caller's body buffer is not the solver's
  const other = fakeDevice();
  const own = other.device.createBuffer({ label: 'caller bodies', size: 64 * 96, usage: 0 }) as unknown as FakeBuffer;
  const borrowed = new GpuSolver2D(other.device, scene(), { bodyBuffer: own as unknown as GPUBuffer });
  add(check(other, borrowed, new Set(), 'caller body buffer', [own]));
  borrowed.destroy();
  assert.ok(!own.destroyed, 'a caller\'s body buffer is not destroyed');

  assert.deepEqual(ROWS.map((r) => r.name).filter((n) => !used.has(n)), [], 'no row is unmatched');
});

test('sizes are the arithmetic GpuSolver2D used before the descriptor, written out', () => {
  const c: BufferCapacities2D = { bodies: 1000, joints: 257, pairs: 8001, contacts: 9001, staticWords: 40, passEntries: 52, scannedBodies: 900 };
  const D = SOLVER_BUFFERS_2D;
  const table = 2048;
  const hashSlots = 65536; // the power of two at least 4 * 9001
  assert.equal(D.bodies.bytes!(c), 1000 * 24 * 4);
  assert.equal(D.grid.bytes!(c), (2 * table + 1 + 3 * 1000) * 4);
  assert.equal(D.counters.bytes!(c), 16 * 4);
  assert.equal(D.args.bytes!(c), (12 + 3 * 64) * 4);
  assert.equal(D.colors.bytes!(c), (3 * 1000 + 65 + 64 * 4 + 1) * 4);
  assert.equal(D.params.bytes!(c), 32 * 4);
  assert.equal(D.joints.bytes!(c), 257 * 36 * 4);
  assert.equal(D.jointInfo.bytes!(c), 257 * 16);
  assert.equal(D.pairs.bytes!(c), 8001 * 8);
  assert.equal(D.contactHash.bytes!(c), hashSlots * 4);
  assert.equal(D.contacts.bytes!(c), 9001 * 20 * 4);
  assert.equal(D.adjacency.bytes!(c), (2 * 1000 + 1 + 2 * (257 + 9001)) * 4);
  assert.equal(D.statics.bytes!(c), 40 * 4);
  assert.equal(D.pass.bytes!(c), 52 * 256);
  assert.equal(D.gridScan.bytes!(c), scanBytes(2049));
  assert.equal(D.colorScan.bytes!(c), scanBytes(64 * 4 + 1));
});

test('scan rows are their PrefixScans, labels are unique and rows are frozen', () => {
  const c: BufferCapacities2D = { bodies: 1000, joints: 257, pairs: 8001, contacts: 9001, staticWords: 4, passEntries: 0, scannedBodies: 1000 };
  assert.equal(SOLVER_BUFFERS_2D.adjacencyScan.bytes!(c), scanBytes(1001));
  const labels = ROWS.filter((r) => r.label && r.usage !== 'scan').flatMap(bufferLabels);
  assert.equal(new Set(labels).size, labels.length);
  for (const [name, r] of Object.entries(SOLVER_BUFFERS_2D)) {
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
  const D = SOLVER_BUFFERS_2D;
  assert.deepEqual({ ...D.bodies.record!.fields }, structFields(PRELUDE, 'Body'));
  assert.deepEqual({ ...D.joints.record!.fields }, structFields(PRELUDE, 'Joint'));
  assert.deepEqual({ ...D.contacts.record!.fields }, structFields(PRELUDE, 'Contact'));
  assert.deepEqual({ ...D.params.record!.fields }, structFields(PRELUDE, 'Params'));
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
