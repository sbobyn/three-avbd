import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { B_VEL } from '../src/lib/advanced.ts';
import { gpuTest } from './device.ts';

gpuTest('contact trials preserve a discrete step and its warm start across both parities', async device => {
  const storage = { growth: 'fixed' as const, pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 };
  async function make() {
    const world = await World.create({ device, maxBodies: 4, storage, positionPrecision: 'compensated' });
    world.addBox({ size: [3, 1, 3], position: [0, -0.5, 0], fixed: true });
    world.addBox({ size: [1, 1, 1], position: [0, 0.499, 0], velocity: [0, -0.1, 0] });
    world.flushCommands();
    return world;
  }
  const plain = await make();
  const coupled = await make();
  const solver = coupled.solver;
  const { bodies, contacts } = solver.buffers();
  assert.equal(solver.contactTrialBytes, bodies.size + contacts.previous.size);
  const scratch = device.createBuffer({ size: solver.contactTrialBytes, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  try {
    const drive = device.createComputePipeline({ layout: 'auto', compute: { entryPoint: 'main', module: device.createShaderModule({ code: `
      @group(0) @binding(0) var<storage, read_write> bodies: array<f32>;
      @compute @workgroup_size(1) fn main() { bodies[${B_VEL + 1}] = 4.0; }` }) } });
    const group = device.createBindGroup({ layout: drive.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bodies } }] });
    const calls: string[] = [];
    const trials = {
      scratch, count: 3,
      before(pass: GPUComputePassEncoder, i: number) {
        calls.push('before' + i);
        if (i === 2) return;
        pass.setPipeline(drive);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(1);
      },
      after(_pass: GPUComputePassEncoder, i: number) { calls.push('after' + i); },
    };
    for (const count of [0, 9, 1.5]) assert.throws(() => solver.step({ contactTrials: { ...trials, count } }), /1 to 8/);
    assert.throws(() => solver.step({ contactTrials: { ...trials, scratch: bodies } }), /scratch/);
    assert.throws(() => solver.step({ reuseManifolds: true, contactTrials: trials }), /fresh contacts/);
    assert.throws(() => solver.step({ contactTrials: { ...trials, before() { throw new Error('abort trial'); } } }), /abort trial/);
    assert.throws(() => solver.step({ contactTrials: { ...trials, before() { solver.step(); } } }), /during contactTrials/);
    assert.equal(solver.buffers().step, 0);
    assert.deepEqual(calls, []);
    for (let step = 1; step <= 4; step++) {
      const writing = solver.buffers().contacts.previous;
      plain.solver.step();
      solver.step({ contactTrials: trials });
      assert.deepEqual(calls.splice(0), ['before0', 'after0', 'before1', 'after1', 'before2', 'after2']);
      assert.equal(solver.buffers().step, step);
      assert.equal(solver.buffers().contacts.written, writing);
      assert.deepEqual(await solver.readBodies(), await plain.solver.readBodies());
      const points = await solver.readContactList();
      assert.ok(points.length > 0);
      assert.deepEqual(points, await plain.solver.readContactList());
      assert.deepEqual(await solver.readCounters(), await plain.solver.readCounters());
    }
    // The discarded motion above actually changes the contact response
    // when accepted. A no-op drive would not exercise the rollback.
    plain.solver.step();
    solver.step({ contactTrials: { ...trials, count: 1 } });
    assert.notDeepEqual(await solver.readContactList(), await plain.solver.readContactList());
  } finally {
    scratch.destroy();
    plain.destroy();
    coupled.destroy();
  }
});
