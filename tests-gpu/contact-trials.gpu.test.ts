import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { B_VEL, CONTACT_WORDS } from '../src/lib/advanced.ts';
import { gpuTest } from './device.ts';

const storage = { growth: 'fixed' as const, pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 };

function floorDrive(device: GPUDevice, bodies: GPUBuffer) {
  const drive = device.createComputePipeline({ layout: 'auto', compute: { entryPoint: 'main', module: device.createShaderModule({ code: `
    @group(0) @binding(0) var<storage, read_write> bodies: array<f32>;
    @compute @workgroup_size(1) fn main() { bodies[${B_VEL + 1}] = 4.0; }` }) } });
  const group = device.createBindGroup({ layout: drive.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bodies } }] });
  return (pass: GPUComputePassEncoder) => {
    pass.setPipeline(drive);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
  };
}

gpuTest('contact trials preserve a discrete step and its warm start across both parities', async device => {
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
    // With two bodies only one pair can be emitted, even with warm contacts.
    // A full-capacity save would overwrite this word beyond the packed prefix.
    const tail = bodies.size + 15 * CONTACT_WORDS * 4;
    device.queue.writeBuffer(scratch, tail, new Uint32Array([0x12345678]));
    const drive = floorDrive(device, bodies);
    const calls: string[] = [];
    const trials = {
      scratch, count: 3,
      before(pass: GPUComputePassEncoder, i: number) {
        calls.push('before' + i);
        if (i !== 2) drive(pass);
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
    const read = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const e = device.createCommandEncoder();
      e.copyBufferToBuffer(scratch, tail, read, 0, 4);
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      assert.equal(new Uint32Array(read.getMappedRange())[0], 0x12345678);
    } finally { read.destroy(); }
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

gpuTest('contact trial copies grow with the active body slots and restore more than one manifold', async device => {
  const world = await World.create({ device, maxBodies: 6, storage });
  const plain = await World.create({ device, maxBodies: 6, storage });
  const solver = world.solver;
  const scratch = device.createBuffer({ size: solver.contactTrialBytes, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  try {
    for (const w of [plain, world]) {
      w.addBox({ size: [8, 1, 3], position: [0, -0.5, 0], fixed: true });
      w.flushCommands();
    }
    const drive = floorDrive(device, solver.buffers().bodies);
    const contactTrials = {
      count: 2, scratch,
      before(pass: GPUComputePassEncoder, i: number) {
        if (i === 0) drive(pass);
      },
      after() {},
    };
    plain.solver.step();
    solver.step({ contactTrials });
    assert.equal((await solver.readContactList()).length, 0);
    assert.deepEqual(await solver.readBodies(), await plain.solver.readBodies());
    for (const w of [plain, world]) {
      for (let i = -2; i <= 2; i++) w.addBox({ size: [1, 1, 1], position: [1.25 * i, 0.499, 0], velocity: [0, -0.1, 0] });
      w.flushCommands();
    }
    assert.equal(solver.contactTrialBytes, scratch.size);
    plain.solver.step();
    solver.step({ contactTrials });
    assert.deepEqual(await solver.readBodies(), await plain.solver.readBodies());
    const points = await solver.readContactList();
    const controls = await plain.solver.readContactList();
    assert.equal(points.length, 20);
    assert.equal(controls.length, 20);
    // Pairs may be emitted in a different order. Compare every point
    // with its own control at the same world coordinates.
    for (let id = 1; id <= 5; id++) {
      const hits = points.filter(p => p.a === id || p.b === id);
      assert.equal(hits.length, 4);
      assert.ok(hits.some(p => p.lam[0] !== 0));
      assert.deepEqual(hits, controls.filter(p => p.a === id || p.b === id));
    }
  } finally {
    scratch.destroy();
    plain.destroy();
    world.destroy();
  }
});
