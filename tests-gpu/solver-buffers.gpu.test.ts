// GpuSolver3D.buffers() (docs/SOLVER_SPLIT.md §6 PR 2): the live view of the buffers the last
// submitted step used. Its contact halves follow the parity, its generation moves exactly when a
// listed buffer is replaced, and a compute pass of our own that reads the contacts through the
// descriptor's record layouts agrees with readContactList.
import assert from 'node:assert/strict';
import { BUFFER_DESCRIPTOR_VERSION, CONTACT_RECORD, COUNTER_RECORD, MANIFOLD_RECORD, type SolverBuffers3D } from '../src/avbd3d/gpu/buffer-descriptor.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

/** A resting stack: contacts from the first step. */
function stack(device: GPUDevice, boxes = 4): GpuSolver3D {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  for (let k = 0; k < boxes; k++) new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, 0.5 + k]);
  return new GpuSolver3D(device, ref, { spatialSort: false, bodyCapacity: 16 });
}

const LISTED = ['bodies', 'joints', 'jointInfo', 'counters', 'hulls', 'filters'] as const;
const sameSet = (a: GPUBuffer[], b: GPUBuffer[]) => a.length === b.length && a.every((x) => b.includes(x));

gpuTest('buffers(): written and previous follow the parity, and the existing getters agree with it', async (device) => {
  const gpu = stack(device);
  try {
    const start = gpu.buffers();
    assert.equal(start.version, BUFFER_DESCRIPTOR_VERSION);
    assert.equal(start.step, 0);
    assert.equal(start.generation, 0);
    const pairs = gpu.contactStorages();
    let last = start;
    for (let k = 1; k <= 5; k++) {
      gpu.step();
      const b = gpu.buffers();
      assert.equal(b.step, k);
      assert.equal(b.generation, 0, 'no buffer replaced by a step');
      // This step wrote the half the last one read from, and read what the last one wrote
      assert.equal(b.contacts.written, last.contacts.previous);
      assert.equal(b.contacts.previous, last.contacts.written);
      assert.equal(b.manifolds.written, last.manifolds.previous);
      assert.equal(b.manifolds.previous, last.manifolds.written);
      assert.notEqual(b.contacts.written, b.contacts.previous);
      // Half 1 − parity is written; the parity after k steps is k mod 2
      assert.equal(b.contacts.written, pairs[(k + 1) % 2].contacts);
      assert.equal(b.manifolds.written, pairs[(k + 1) % 2].manifolds);
      const view = gpu.contactStorage;
      assert.deepEqual([view.contacts, view.manifolds, view.counters], [b.contacts.written, b.manifolds.written, b.counters]);
      assert.deepEqual([gpu.bodyBuffer, gpu.hullStorage, gpu.filterStorage], [b.bodies, b.hulls, b.filters]);
      // (An adaptive solver makes its pass constants at its first step)
      if (k > 1) assert.deepEqual(b.capacities, last.capacities);
      last = b;
    }
    assert.ok((await gpu.readCounters()).contacts > 0, 'the stack touches');
  } finally {
    gpu.destroy();
  }
});

gpuTest('buffers(): generation moves on joint, contact and hull growth, and only then', async (device) => {
  const gpu = stack(device);
  const cube = (s: number) => convexHull([-s, -s, -s, s, -s, -s, -s, s, -s, s, s, -s, -s, -s, s, s, -s, s, -s, s, s, s, s, s])!;
  try {
    gpu.step();
    let last = gpu.buffers();
    /** Run `edit`; the listed handles change, and generation moves by one, exactly when `replaced`. */
    const expect = (what: string, replaced: (keyof SolverBuffers3D)[], edit: () => void) => {
      edit();
      const b = gpu.buffers();
      assert.equal(b.generation, last.generation + (replaced.length ? 1 : 0), `${what}: generation`);
      for (const k of LISTED) assert.equal(b[k] !== last[k], replaced.includes(k), `${what}: ${k}`);
      for (const k of ['contacts', 'manifolds'] as const) {
        assert.equal(!sameSet([b[k].written, b[k].previous], [last[k].written, last[k].previous]), replaced.includes(k), `${what}: ${k}`);
      }
      last = b;
    };
    // No replacement: steps, body, filter and joint edits within capacity, pass-constant and statics growth
    expect('steps', [], () => { gpu.step(); gpu.step(); });
    expect('a new body', [], () => gpu.addBody(new Rigid(new Solver(), [1, 1, 1], 1, 0.5, [3, 0, 0.5])));
    expect('filters', [], () => gpu.setFilters([1], [1], [0xffffffff]));
    expect('a joint within capacity', [], () => gpu.appendJoints([{ a: 1, b: 2, rA: [0, 0, 0.5], rB: [0, 0, -0.5] }]));
    expect('colour cap growth (pass constants)', [], () => { gpu.adaptColors({ contacts: 0, pairs: 0, manifolds: 0, overflow: 0, clashes: 1, colors: 60, tailBodies: 0 }); gpu.step(); });
    // Joint growth replaces joints and joint info, and the next step's statics growth nothing listed
    const joints = last.capacities.joints;
    expect('joint growth', ['joints', 'jointInfo'], () => gpu.appendJoints(Array.from({ length: joints }, () => ({ a: 1, b: 2, rA: [0, 0, 0.5], rB: [0, 0, -0.5] }))));
    assert.ok(last.capacities.joints > joints);
    const statics = last.capacities.staticWords;
    expect('statics growth', [], () => gpu.step());
    assert.ok(last.capacities.staticWords > statics, 'the no-collide table grew');
    // Contact growth replaces both halves of contacts and manifolds
    const contacts = last.capacities.contacts;
    expect('contact growth', ['contacts', 'manifolds'], () => gpu.reserveCollisionCapacity(2 * Math.max(contacts, last.capacities.manifolds)));
    assert.ok(last.capacities.contacts > contacts);
    expect('a step after growth', [], () => gpu.step());
    // Hull growth replaces the hull buffer (hulls collide only where the device binds nine buffers)
    if (gpu.hulls) {
      const vec4s = last.capacities.hullVec4s;
      expect('hull growth', ['hulls'], () => { for (let k = 0; k < 120; k++) gpu.pinHull(cube(0.1 + k / 1000)); });
      assert.ok(last.capacities.hullVec4s > vec4s);
    }
    expect('a last step', [], () => gpu.step());
    await gpu.readCounters();
  } finally {
    gpu.destroy();
  }
});

/**
 * A pass of our own over the last step's contacts, as a downstream engine writes one: it knows
 * nothing of the solver but the descriptor (record strides and field offsets) and the live view.
 * One thread copies, per contact point: its pair's bodies, its key, rA and lambda.
 */
const OUT_WORDS = 9;
function consumerWGSL(): string {
  const M = MANIFOLD_RECORD;
  const K = CONTACT_RECORD;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> counters: array<u32>;
@group(0) @binding(1) var<storage, read> manifolds: array<u32>;
@group(0) @binding(2) var<storage, read> contacts: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
@group(0) @binding(4) var<uniform> limits: vec4u; // manifold capacity, contact capacity

@compute @workgroup_size(1) fn main() {
  let pairs = min(counters[${COUNTER_RECORD.fields.manifolds.offset}u], limits.x);
  var n = 0u;
  for (var m = 0u; m < pairs; m++) {
    let ids = m * ${M.words}u + ${M.fields.ids.offset}u;
    let first = manifolds[ids + 2u];
    let count = manifolds[ids + 3u] & 15u;
    for (var c = first; c < first + count && c < limits.y; c++) {
      let k = c * ${K.words}u;
      let o = 1u + n * ${OUT_WORDS}u;
      out[o] = manifolds[ids];
      out[o + 1u] = manifolds[ids + 1u];
      out[o + 2u] = contacts[k + ${K.fields.key.offset}u];
      for (var i = 0u; i < 3u; i++) {
        out[o + 3u + i] = contacts[k + ${K.fields.rA.offset}u + i];
        out[o + 6u + i] = contacts[k + ${K.fields.lam.offset}u + i];
      }
      n++;
    }
  }
  out[0] = n;
}
`;
}

gpuTest('a compute pass reading the contacts through the descriptor agrees with readContactList', async (device) => {
  const gpu = stack(device);
  const module = device.createShaderModule({ code: consumerWGSL() });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  try {
    for (let step = 0; step < 3; step++) gpu.step();
    const b = gpu.buffers();
    const points = b.capacities.contacts;
    const size = (1 + points * OUT_WORDS) * 4;
    const out = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const limits = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      device.queue.writeBuffer(limits, 0, new Uint32Array([b.capacities.manifolds, b.capacities.contacts, 0, 0]));
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [b.counters, b.manifolds.written, b.contacts.written, out, limits].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(out, 0, read, 0, size);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(read.getMappedRange().slice(0));
      read.unmap();
      const f = new Float32Array(u.buffer);
      const list = await gpu.readContactList();
      assert.ok(list.length >= 4, `the stack has contacts (${list.length})`);
      assert.equal(u[0], list.length);
      list.forEach((c, i) => {
        const o = 1 + i * OUT_WORDS;
        assert.deepEqual([u[o], u[o + 1]], [c.a, c.b], `contact ${i} bodies`);
        assert.equal((u[o + 2] & 0x7fffffff) >>> 0, c.feature, `contact ${i} feature`);
        assert.equal((u[o + 2] & 0x80000000) !== 0, c.stick, `contact ${i} stick`);
        assert.deepEqual([...f.subarray(o + 3, o + 6)], c.rA, `contact ${i} rA`);
        assert.deepEqual([...f.subarray(o + 6, o + 9)], c.lam, `contact ${i} lambda`);
      });
    } finally {
      out.destroy();
      limits.destroy();
      read.destroy();
    }
  } finally {
    gpu.destroy();
  }
});
