import assert from 'node:assert/strict';
import { test } from 'node:test';
import { prepareStrands, type StrandOptions } from '../src/lib/strands.ts';
import { StrandSolver } from '../src/hair/strand-solver.ts';

const groom = (): StrandOptions => ({
  positions: new Float32Array([0,0,0, 0,-.01,0, 0,-.02,0]),
  masses: new Float32Array([0,1e-6,1e-6]),
  verts: 3, stretchShear: 38, bendTwist: 3.5e-8,
});
const prepare = (patch: Partial<StrandOptions>) => prepareStrands({ ...groom(), ...patch }, 1/120, 48);

test('strand records validate shape, material, work bounds and device capacity before allocation', () => {
  for (const patch of [
    { refineContacts: null }, { refineContacts: 1 },
    { verts: 1 }, { verts: 2.5 }, { verts: 65 }, { masses: [0,1,1] },
    { masses: new Float32Array([0,0,1]) }, { masses: new Float32Array(2) },
    { positions: new Float32Array(9) }, { positions: groom().positions.fill(NaN) },
    { stretchShear: new Float32Array(2) }, { bendTwist: -1 }, { stretchShear: Infinity },
    { pose: { position: [0,0,0], rotation: [0,0,0,0] } }, { friction: -1 },
    { contactRadius: NaN }, { damping: Infinity }, { iterations: 65 }, { substeps: 1.1 },
    { colliders: Array(5).fill({ a: [0,0,0], radius: 1 }) },
    { colliders: [{ a: [0,0,0], b: [1,2], radius: 1 }] },
    { colliders: [{ a: [0,0,0], attached: 1, radius: 1 }] },
  ]) assert.throws(() => prepare(patch as Partial<StrandOptions>), /Strands/);
  assert.throws(() => prepareStrands(groom(), 1/120, 47), /storage size/);
});

test('strand defaults, pose normalization and copied collider endpoints', () => {
  const a: [number,number,number] = [0,1,0];
  const { options, groom } = prepare({ pose: { position: a, rotation: [0,0,0,2] },
    colliders: [{ a, radius: .2 }, { a, b: [0,2,0], radius: .1, attached: true }] });
  a.fill(7);
  assert.equal(options.substeps, 8);
  assert.equal(options.iterations, 8);
  assert.deepEqual(groom.head, { position: [0,1,0], rotation: [0,0,0,1] });
  assert.deepEqual(options.colliders[0], { a: [0,1,0], b: [0,1,0], radius: .2, attached: false });
  assert.deepEqual(options.colliders[1].b, [0,2,0]);
});

test('synchronous setup failure destroys all allocated buffers', () => {
  const buffers = new Set<object>();
  const device = {
    createBuffer({ size }: GPUBufferDescriptor) {
      const b = { getMappedRange: () => new ArrayBuffer(size), unmap() {}, destroy() { buffers.delete(b); } };
      buffers.add(b);
      return b;
    },
    createShaderModule() { throw new Error('injected failure'); },
  } as unknown as GPUDevice;
  const { groom, options } = prepare({});
  const old = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  if (!old) Object.defineProperty(globalThis,'GPUBufferUsage',{ value: { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, UNIFORM: 64 }, configurable: true });
  try {
    assert.throws(() => new StrandSolver({ ...options, device }, groom), /injected failure/);
    assert.equal(buffers.size, 0);
  } finally { if (!old) Reflect.deleteProperty(globalThis,'GPUBufferUsage'); }
});
