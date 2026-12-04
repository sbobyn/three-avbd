// The geometry buffer (docs/WORLD_COLLIDERS_DESIGN.md §4.2, STE-3343 WC-1): the hull buffer's host side
// made ready to hold more than hulls. Host only: shape codes and header kinds, the block allocator
// (against a brute-force model), `geometryVec4s` as the other name of `hullVec4s`, and the solver's
// allocateGeometry / writeGeometry / freeGeometry sharing one address space with pinned hulls, on a
// recording fake device (no GPU). That the default Worlds are untouched is the unedited
// fingerprint tests of tests/capsule-variant.test.ts and the other fake-device suites.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  GEOMETRY_KIND, GEOMETRY_OFFSET_LIMIT, GeometryAllocator, MESH_HEADER, MESH_HEADER_VEC4S, geometryKindAt, geometryOffset, geometryShapeCode, isGeometryShapeCode, meshRecordVec4s,
} from '../src/avbd3d/gpu/geometry-buffer.ts';
import { SHAPE_BOX, SHAPE_CAPSULE, SHAPE_GEOMETRY, SHAPE_HULL, SHAPE_PARTICLE, SHAPE_SAIL, SHAPE_SPHERE } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { resolveFixedStorage, StorageCapacityError, StorageLimitError, type StorageLimits } from '../src/avbd3d/gpu/storage-budget.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS: StorageLimits = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

test('SHAPE_GEOMETRY is -16 and leaves every other shape code alone', () => {
  assert.equal(SHAPE_GEOMETRY, -16);
  assert.deepEqual([SHAPE_BOX, SHAPE_SPHERE, SHAPE_SAIL, SHAPE_HULL, SHAPE_PARTICLE, SHAPE_CAPSULE], [0, 1, 2, 3, -1, -2]);
  for (const code of [SHAPE_BOX, SHAPE_SPHERE, SHAPE_SAIL, SHAPE_HULL, SHAPE_HULL + 40_000, SHAPE_PARTICLE, SHAPE_CAPSULE, -3, -15]) assert.equal(isGeometryShapeCode(code), false, String(code));
  assert.equal(GEOMETRY_KIND.MESH, 1);
  assert.equal(GEOMETRY_KIND.HEIGHTFIELD, 2);
  assert.equal(GEOMETRY_KIND.COMPOUND, 3);
  assert.ok(Object.isFrozen(GEOMETRY_KIND));
});

test('geometry codes round-trip, are exact in f32 up to the limit, and refuse past it', () => {
  assert.equal(geometryShapeCode(0), -16);
  assert.equal(geometryShapeCode(7), -23);
  for (const offset of [0, 1, 4096, 123_456, 2 ** 20, GEOMETRY_OFFSET_LIMIT - 1]) {
    const code = geometryShapeCode(offset);
    assert.ok(isGeometryShapeCode(code));
    assert.equal(geometryOffset(code), offset);
    // As the body record stores it: an f32
    assert.equal(Math.fround(code), code, `offset ${offset} survives f32`);
    assert.equal(geometryOffset(Math.fround(code)), offset);
  }
  assert.equal(GEOMETRY_OFFSET_LIMIT, 2 ** 24 - 16);
  assert.throws(() => geometryShapeCode(GEOMETRY_OFFSET_LIMIT), RangeError);
  assert.throws(() => geometryShapeCode(-1), RangeError);
  assert.throws(() => geometryShapeCode(1.5), RangeError);
  assert.throws(() => geometryShapeCode(Number.NaN), RangeError);
  assert.throws(() => geometryOffset(SHAPE_HULL + 5), RangeError);
  assert.throws(() => geometryOffset(-2), RangeError);
  // Hull and geometry codes never meet: a hull's code is at least 3, a geometry's at most -16
  assert.ok(SHAPE_HULL + 0 > SHAPE_GEOMETRY);
});

test('the mesh header is 4 vec4s, its words distinct and inside it, and a record\'s size is exact', () => {
  assert.equal(MESH_HEADER_VEC4S, 4);
  const words = [MESH_HEADER.kind, MESH_HEADER.triangleCount, MESH_HEADER.nodeCount, MESH_HEADER.vertexCount, MESH_HEADER.nodeOffset, MESH_HEADER.triangleOffset, MESH_HEADER.vertexOffset, MESH_HEADER.flags];
  assert.deepEqual(words, [0, 1, 2, 3, 4, 5, 6, 7]);
  // The two box corners: xyz each, the fourth word of their vec4 unused
  assert.deepEqual([MESH_HEADER.boxMin, MESH_HEADER.boxMax], [8, 12]);
  assert.ok(MESH_HEADER.boxMax + 3 <= MESH_HEADER_VEC4S * 4);
  // header + 2 per node + 1 per triangle + 1 per vertex (§1.1: about 40 B a triangle, welded)
  assert.equal(meshRecordVec4s(12, 5, 8), 4 + 10 + 12 + 8);
  assert.equal(meshRecordVec4s(0, 0, 0), 4);
  const buffer = new Uint32Array(64);
  buffer[3 * 4] = GEOMETRY_KIND.MESH;
  assert.equal(geometryKindAt(buffer, 3), GEOMETRY_KIND.MESH);
  assert.equal(geometryKindAt(buffer, 4), 0);
  assert.equal(geometryKindAt(buffer, 1000), 0, 'beyond the buffer: no kind');
});

// --- The allocator ---------------------------------------------------------------------------

test('allocator: the top first, then first-fit from the free list, split and merged', () => {
  const a = new GeometryAllocator();
  assert.deepEqual([a.allocate(10), a.allocate(6), a.allocate(4), a.allocate(8)], [0, 10, 16, 20]);
  assert.equal(a.top, 28);
  assert.equal(a.used, 28);
  a.release(10, 6);
  a.release(0, 10);
  assert.deepEqual(a.free, [{ offset: 0, size: 16 }], 'neighbours merge');
  assert.equal(a.used, 12);
  // First fit splits the block from its front
  assert.equal(a.allocate(5), 0);
  assert.deepEqual(a.free, [{ offset: 5, size: 11 }]);
  // An exact fit removes the block
  assert.equal(a.allocate(11), 5);
  assert.deepEqual(a.free, []);
  // Too big for any free block: the top
  a.release(16, 4);
  assert.equal(a.allocate(5), 28);
  assert.deepEqual(a.free, [{ offset: 16, size: 4 }]);
  assert.equal(a.top, 33);
  // Nothing falls back: freeing the last block leaves `top` where it was
  a.release(28, 5);
  assert.equal(a.top, 33);
  assert.deepEqual(a.free, [{ offset: 16, size: 4 }, { offset: 28, size: 5 }]);
  assert.equal(a.largest(40), 7, 'room above the top beats a free block when larger');
  assert.equal(a.largest(33), 5);
  assert.equal(a.placement(5), 28);
  assert.equal(a.placement(6), 33);
});

test('allocator: refuses sizes and releases it cannot honour, and a clone is independent', () => {
  const a = new GeometryAllocator();
  for (const bad of [0, -1, 1.5, Number.NaN]) assert.throws(() => a.allocate(bad), RangeError, String(bad));
  a.allocate(8);
  a.allocate(8);
  a.release(0, 8);
  assert.throws(() => a.release(0, 8), /double free/);
  assert.throws(() => a.release(4, 8), /overlaps/);
  assert.throws(() => a.release(12, 8), /outside/);
  assert.throws(() => a.release(-1, 2), /outside/);
  assert.throws(() => a.release(0, 0), /outside/);
  const copy = a.clone();
  copy.allocate(8);
  copy.allocate(8);
  assert.equal(copy.top, 24);
  assert.deepEqual(copy.free, []);
  assert.equal(a.top, 16);
  assert.deepEqual(a.free, [{ offset: 0, size: 8 }]);
});

test('allocator: a long random run never overlaps two live blocks, and every offset is where first-fit puts it', () => {
  // A small seeded generator, so a failure reproduces
  let state = 0x9e3779b9;
  const random = () => ((state = (Math.imul(state ^ (state >>> 15), 0x85ebca6b) + 0x6d2b79f5) | 0) >>> 0) / 2 ** 32;
  const a = new GeometryAllocator();
  const live = new Map<number, number>();
  const owner: number[] = [];
  for (let step = 0; step < 4000; step++) {
    if (live.size > 0 && random() < 0.45) {
      const offsets = [...live.keys()];
      const offset = offsets[Math.floor(random() * offsets.length)];
      const size = live.get(offset)!;
      a.release(offset, size);
      live.delete(offset);
      for (let k = offset; k < offset + size; k++) owner[k] = 0;
    } else {
      const size = 1 + Math.floor(random() * random() * 300);
      // The model of first-fit: the lowest-offset free block that holds it (the list is sorted), else the top
      const expect = a.free.find((b) => b.size >= size)?.offset ?? a.top;
      const offset = a.allocate(size);
      assert.equal(offset, expect, `step ${step}`);
      for (let k = offset; k < offset + size; k++) {
        assert.ok(!owner[k], `step ${step}: vec4 ${k} was handed out twice`);
        owner[k] = 1;
      }
      live.set(offset, size);
    }
    // The free list is sorted, disjoint, never adjacent, and below the top; used is what the model holds
    for (let i = 0; i < a.free.length; i++) {
      assert.ok(a.free[i].size > 0 && a.free[i].offset + a.free[i].size <= a.top);
      if (i > 0) assert.ok(a.free[i - 1].offset + a.free[i - 1].size < a.free[i].offset, 'merged and sorted');
    }
    assert.equal(a.used, [...live.values()].reduce((n, s) => n + s, 0));
  }
});

// --- geometryVec4s: another name for hullVec4s -------------------------------------------------

const floor = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256 } as const;

test('geometryVec4s is hullVec4s under its new name: the same plan, byte for byte', () => {
  const byHull = resolveFixedStorage({ maxBodies: 33 }, { ...floor, hullVec4s: 6000 }, LIMITS);
  const byGeometry = resolveFixedStorage({ maxBodies: 33 }, { ...floor, geometryVec4s: 6000 }, LIMITS);
  assert.equal(byHull.hullVec4s, 6000);
  assert.equal(byHull.geometryVec4s, 6000);
  assert.deepEqual(byGeometry, byHull);
  assert.equal(byGeometry.buffers.hulls, 6000 * 16);
  assert.ok(Object.isFrozen(byGeometry));
});

test('geometryVec4s: the floor, the f32 offset limit and a double setting, reported under the name used', () => {
  const rejects = (fn: () => unknown, resource: string) => assert.throws(fn, (e: unknown) => e instanceof StorageLimitError && e.resource === resource, resource);
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor, geometryVec4s: 4095 }, LIMITS), 'geometryVec4s');
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor, hullVec4s: 4095 }, LIMITS), 'hullVec4s');
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor, geometryVec4s: 2 ** 24 }, LIMITS), 'geometryOffset');
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor, hullVec4s: 2 ** 24 }, LIMITS), 'hullOffset');
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor, geometryVec4s: Number.NaN }, LIMITS), 'geometryVec4s');
  // Both at once is a mistake even when they agree, and neither is too
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor, hullVec4s: 4096, geometryVec4s: 4096 } as Any, LIMITS), 'geometryVec4s');
  rejects(() => resolveFixedStorage({ maxBodies: 33 }, { ...floor } as Any, LIMITS), 'hullVec4s');
});

// --- The solver: one address space for hulls and geometry records ---------------------------------

/** A recording fake device that keeps the bytes written to each buffer, so the hull buffer's contents can be read back. */
function fakeDevice(storage = 9) {
  interface Buf { label: string; size: number; usage: number; destroyed: boolean; data: Uint8Array }
  const buffers: Buf[] = [];
  const writes: Array<{ label: string; offset: number; bytes: number }> = [];
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Buf, offset: number, data: ArrayBufferView) {
        const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        b.data.set(bytes, offset);
        writes.push({ label: b.label, offset, bytes: bytes.length });
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(desc: GPUBufferDescriptor) {
      const b: Buf & Any = { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroyed: false, data: new Uint8Array(desc.size), destroy() { b.destroyed = true; }, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
      buffers.push(b);
      return b;
    },
    createBindGroupLayout: (desc: Any) => ({ label: desc.label, entries: [...desc.entries] }),
    createPipelineLayout: (desc: Any) => ({ bindGroupLayouts: [...desc.bindGroupLayouts] }),
    createShaderModule: (desc: Any) => ({ code: desc.code }),
    createComputePipeline: (desc: Any) => ({ label: desc.label, getBindGroupLayout: () => ({}) }),
    createBindGroup: (desc: Any) => ({ layout: desc.layout, entries: desc.entries }),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({
      clearBuffer() {},
      // The growth copy: the fake copies bytes too, so contents surviving growth is checkable
      copyBufferToBuffer(src: Buf, so: number, dst: Buf, d: number, size: number) { dst.data.set(src.data.subarray(so, so + size), d); },
      resolveQuerySet() {},
      finish: () => ({}),
      beginComputePass: () => pass,
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  const hullBuffer = () => buffers.filter((b) => b.label === 'hulls' && !b.destroyed).at(-1)!;
  return { device: device as GPUDevice, buffers, writes, hullBuffer };
}

function scene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 1, 10], 0, 0.5, [0, -0.5, 0]);
  for (let i = 0; i < 3; i++) new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 2, 2, 0]);
  return ref;
}
const cube = (s: number) => convexHull([-s, -s, -s, s, -s, -s, -s, s, -s, s, s, -s, -s, -s, s, s, -s, s, -s, s, s, s, s, s])!;
const words = (n: number, from = 1) => Uint32Array.from({ length: n * 4 }, (_, i) => from + i);
const readWords = (buffer: { data: Uint8Array }, offset: number, vec4s: number) => new Uint32Array(buffer.data.buffer.slice(offset * 16, (offset + vec4s) * 16));
const HULL_VEC4S = 2 + 8 + 12 + 6 + 12; // a cube (tests/storage-budget.test.ts)

test('solver: a geometry block and a pinned hull share the buffer and its free list', () => {
  const fake = fakeDevice();
  const solver = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8 });
  assert.ok(solver.hulls);
  const a = solver.allocateGeometry(100);
  assert.equal(a, 0);
  const b = solver.allocateGeometry(30);
  assert.equal(b, 100);
  const hull = cube(0.5);
  solver.pinHull(hull);
  const hullAt = solver.geometryUsage().top - HULL_VEC4S;
  assert.equal(hullAt, 130, 'the hull took the next vec4s above the geometry blocks');
  // Free the first block: a hull no bigger goes into its place, a geometry block takes what is left
  solver.freeGeometry(a);
  assert.deepEqual(solver.geometryUsage(), { capacity: 4096, top: 130 + HULL_VEC4S, used: 30 + HULL_VEC4S, free: 100, largestFree: 4096 - 130 - HULL_VEC4S });
  solver.pinHull(cube(0.6));
  assert.equal(solver.geometryUsage().top, 130 + HULL_VEC4S, 'the second hull went into the freed block');
  assert.equal(solver.allocateGeometry(100 - HULL_VEC4S), HULL_VEC4S, 'the rest of that block');
  assert.equal(solver.geometryUsage().free, 0);
  solver.unpinHull(hull);
  assert.equal(solver.allocateGeometry(HULL_VEC4S), 130, 'a freed hull record is reusable as geometry');
  solver.destroy();
});

test('solver: writeGeometry writes the block\'s words at the right bytes, inside the block only', () => {
  const fake = fakeDevice();
  const solver = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8 });
  const first = solver.allocateGeometry(8);
  const second = solver.allocateGeometry(5);
  solver.writeGeometry(first, words(8));
  solver.writeGeometry(second, words(2, 500));
  solver.writeGeometry(second, words(1, 900), 3);
  const hulls = fake.hullBuffer();
  assert.deepEqual([...readWords(hulls, first, 8)], [...words(8)]);
  assert.deepEqual([...readWords(hulls, second, 2)], [...words(2, 500)]);
  assert.deepEqual([...readWords(hulls, second + 3, 1)], [...words(1, 900)]);
  assert.deepEqual([...readWords(hulls, second + 2, 1)], [0, 0, 0, 0], 'untouched vec4s stay empty');
  assert.throws(() => solver.writeGeometry(first, words(9)), RangeError);
  assert.throws(() => solver.writeGeometry(second, words(1), 5), RangeError);
  assert.throws(() => solver.writeGeometry(second, new Uint32Array(3)), RangeError);
  assert.throws(() => solver.writeGeometry(second + 1, words(1)), /no geometry block/);
  solver.freeGeometry(first);
  assert.throws(() => solver.writeGeometry(first, words(1)), /no geometry block/);
  assert.throws(() => solver.freeGeometry(first), /no geometry block/);
  assert.throws(() => solver.allocateGeometry(0), RangeError);
  assert.throws(() => solver.allocateGeometry(1.5), RangeError);
  solver.destroy();
});

test('solver: an adaptive buffer grows for geometry, and what was written survives the growth', () => {
  const fake = fakeDevice();
  const solver = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8 });
  const small = solver.allocateGeometry(3000);
  solver.writeGeometry(small, words(3000, 7));
  assert.equal(solver.geometryUsage().capacity, 4096);
  const big = solver.allocateGeometry(6000);
  assert.equal(big, 3000);
  assert.equal(solver.geometryUsage().capacity, 16384, 'doubled until it holds the top');
  assert.equal(fake.hullBuffer().size, 16384 * 16);
  assert.deepEqual([...readWords(fake.hullBuffer(), small, 3000)], [...words(3000, 7)], 'copied over');
  assert.ok(solver.canAllocateGeometry(10 ** 6), 'adaptive: always');
  assert.equal(solver.canAllocateGeometry(0), false);
  solver.destroy();
});

test('solver: fixed storage refuses geometry that does not fit, naming geometryVec4s, and changes nothing', () => {
  const fake = fakeDevice();
  const plan = resolveFixedStorage({ maxBodies: 4 }, { ...floor, geometryVec4s: 4096 }, LIMITS);
  const solver = new GpuSolver3D(fake.device, scene(), { fixed: plan });
  const a = solver.allocateGeometry(3000);
  const refused = (size: number, largest: number) => assert.throws(
    () => solver.allocateGeometry(size),
    (e: unknown) => e instanceof StorageCapacityError && e.resource === 'geometryVec4s' && e.requested === size && e.capacity === largest,
  );
  assert.equal(solver.canAllocateGeometry(1096), true);
  assert.equal(solver.canAllocateGeometry(1097), false);
  refused(1097, 1096);
  assert.deepEqual(solver.geometryUsage().top, 3000, 'a refusal changes nothing');
  assert.equal(solver.allocateGeometry(1096), 3000, 'the room that was there');
  assert.equal(fake.hullBuffer().size, 4096 * 16, 'never reallocated');
  // Fragmented: free vec4s split over blocks are not a block
  solver.freeGeometry(a);
  const b = solver.allocateGeometry(1000);
  assert.equal(b, 0);
  solver.allocateGeometry(1000);
  solver.freeGeometry(b);
  refused(1500, 1000);
  assert.equal(solver.canAllocateGeometry(1500), false);
  assert.equal(solver.allocateGeometry(1000), 0);
  solver.destroy();
});

test('solver: fixed storage preflights hulls against the geometry blocks already held', () => {
  const fake = fakeDevice();
  const plan = resolveFixedStorage({ maxBodies: 4 }, { ...floor, geometryVec4s: 4096 }, LIMITS);
  const solver = new GpuSolver3D(fake.device, scene(), { fixed: plan });
  const first = solver.allocateGeometry(4096 - HULL_VEC4S + 4);
  assert.equal(solver.canPinHull(cube(0.5)), false, 'a hull needs 4 vec4s more than the geometry left');
  assert.throws(() => solver.pinHull(cube(0.5)), (e: unknown) => e instanceof StorageCapacityError && e.resource === 'hullVec4s' && e.capacity === HULL_VEC4S - 4);
  solver.freeGeometry(first);
  assert.equal(solver.canPinHull(cube(0.5)), true, 'the freed block takes it');
  solver.pinHull(cube(0.5));
  solver.destroy();
});

test('solver: hull records are the bytes they were, wherever the geometry blocks put them', () => {
  const layout = (before: number) => {
    const fake = fakeDevice();
    const solver = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8 });
    if (before > 0) solver.allocateGeometry(before);
    const hull = cube(0.5);
    solver.pinHull(hull);
    const at = solver.geometryUsage().top - HULL_VEC4S;
    const record = readWords(fake.hullBuffer(), at, HULL_VEC4S);
    solver.destroy();
    return { at, record };
  };
  const bare = layout(0);
  const shifted = layout(37);
  assert.equal(bare.at, 0);
  assert.equal(shifted.at, 37);
  // Offsets inside a hull record are absolute (vertex start, face start, ...): they move with it, and nothing else does
  const diff = [...shifted.record].map((w, i) => w - bare.record[i]);
  assert.ok(diff.every((d) => d === 0 || d === 37), 'only the absolute offsets differ, by the shift');
  assert.ok(diff.some((d) => d === 37));
});
