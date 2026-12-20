// Recording-device tests cover host admission and resource lifetime. The
// segment and coupled strand tests live in tests-gpu/strand-contact.gpu.test.ts.
import assert from 'node:assert/strict';
import { World } from '../src/lib/world.ts';
import test from 'node:test';
import type { StrandSelfContactOptions } from '../src/lib/strands.ts';
import { createPersistentStrandContacts, createStrandContacts, type StrandContactOptions } from '../src/hair/strand-contact.ts';
import { fakeDevice } from './helpers/fake-device.ts';

function fixture() {
  const device = fakeDevice();
  const options: StrandContactOptions = {
    positions: new Float32Array([0, 0, 0, 0, -.01, 0, .003, 0, 0, .003, -.01, 0]),
    verts: 2, dt: 1 / 120,
  };
  const allocate = device.createBuffer.bind(device);
  const make = () => allocate({ size: 64, usage: GPUBufferUsage.STORAGE });
  const particles = { pos: make(), vel: make() };
  const owned = new Map<GPUBuffer, number>();
  let borrowedDestroyed = false;
  particles.pos.destroy = particles.vel.destroy = () => { borrowedDestroyed = true; };
  device.createBuffer = d => {
    const b = allocate(d);
    owned.set(b, 0);
    b.destroy = () => { owned.set(b, owned.get(b)! + 1); };
    return b;
  };
  return { device, particles, options, owned, get borrowedDestroyed() { return borrowedDestroyed; } };
}

test('strand contacts reject bad inputs before allocating GPU resources', () => {
  const { device, particles, options, owned } = fixture();
  const invalid: Partial<StrandContactOptions>[] = [
    { verts: 1 }, { verts: 2.5 }, { verts: 65 }, { positions: new Float32Array() }, { positions: new Float32Array(9) },
    { positions: options.positions.slice().fill(NaN, 4, 5) }, { positions: options.positions.slice().fill(1e10) },
    { radius: new Float32Array(1) },
    { radius: Float32Array.of(.01, -.01) }, { radius: NaN }, { maxBucket: 0 }, { maxBucket: 513 }, { maxBucket: 3.5 },
    { dt: 0 }, { dt: Infinity }, { maxSpeed: 0 }, { maxSpeed: NaN }, { shell: -1 }, { strength: 1.01 }, { friction: -.01 },
  ];
  for (const patch of invalid) {
    assert.throws(() => createStrandContacts(device, particles, { ...options, ...patch }), RangeError);
  }
  assert.throws(() => createStrandContacts(device, { ...particles, vel: particles.pos }, options), /distinct/);
  for (const patch of [{ size: 32 }, { usage: GPUBufferUsage.COPY_SRC }]) {
    assert.throws(() => createStrandContacts(device, { ...particles, pos: { ...particles.pos, ...patch } }, options), /vec4/);
  }
  assert.throws(() => createStrandContacts(fakeDevice(6), particles, options), /budget/);
  assert.equal(owned.size, 0);
});

test('strand contacts encode repeatedly on borrowed buffers and dispose only their resources', async () => {
  const f = fixture();
  const contacts = createStrandContacts(f.device, f.particles, f.options);
  const pass = f.device.createCommandEncoder().beginComputePass();
  const start = f.owned.size;
  assert.ok(start > 0);
  contacts.encode(pass);
  contacts.encode(pass);
  assert.equal(f.owned.size, start, 'fixed GPU memory during encoding');
  pass.end();
  contacts.destroy();
  contacts.destroy();
  assert.ok([...f.owned.values()].every(count => count === 1));
  assert.equal(f.borrowedDestroyed, false);
  assert.throws(() => contacts.encode(pass), /destroyed/);
  await assert.rejects(contacts.readCounters(), /destroyed/);
});

test('strand contacts release scratch buffers if setup or the diagnostic copy fails', async () => {
  const f = fixture();
  const group = f.device.createBindGroup;
  f.device.createBindGroup = () => { throw new Error('group failure'); };
  assert.throws(() => createStrandContacts(f.device, f.particles, f.options), /group failure/);
  assert.ok(f.owned.size > 0 && [...f.owned.values()].every(count => count === 1));
  f.device.createBindGroup = group;
  const contacts = createStrandContacts(f.device, f.particles, f.options);
  f.device.createCommandEncoder = () => { throw new Error('copy failure'); };
  await assert.rejects(contacts.readCounters(), /copy failure/);
  contacts.destroy();
  assert.ok([...f.owned.values()].every(count => count === 1));
  assert.equal(f.borrowedDestroyed, false);
});

test('World self-contact admission and construction failures leave no live group or borrowed-buffer writes on invalid input', async () => {
  const device = fakeDevice();
  const world = await World.create({ device, maxBodies: 1 });
  const source = fixture().options;
  const positionBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE });
  Object.defineProperty(positionBuffer, 'mapState', { value: 'unmapped' });
  let borrowedDestroyed = false;
  positionBuffer.destroy = () => { borrowedDestroyed = true; };
  const groom = { positions: source.positions, verts: 2, masses: Float32Array.of(0, 1, 0, 1), stretchShear: 38, bendTwist: 3.5e-8, positionBuffer };
  const allocate = device.createBuffer.bind(device);
  const bind = device.createBindGroup.bind(device);
  const owned = new Set<GPUBuffer>();
  let writes = 0;
  device.queue.writeBuffer = b => { if (b === positionBuffer) writes++; };
  device.createBuffer = d => {
    const b = allocate(d);
    owned.add(b);
    b.destroy = () => { owned.delete(b); };
    return b;
  };
  try {
    for (const selfContact of [null, true, [], { dt: 1 }, { maxBucket: -1 }, { friction: null }, { radius: [1] }, { radius: new Float32Array(1) }]) {
      assert.throws(() => world.addStrands({ ...groom, selfContact: selfContact as StrandSelfContactOptions }), RangeError);
    }
    assert.equal(writes, 0);
    assert.equal(owned.size, 0);
    device.createBindGroup = descriptor => {
      if (Array.from(descriptor.entries).length === 8) throw new Error('injected contact group failure');
      return bind(descriptor);
    };
    assert.throws(() => world.addStrands({ ...groom, selfContact: {} }), /injected contact/);
    assert.equal(owned.size, 0);
    assert.doesNotThrow(() => world.describe());
    device.createBindGroup = bind;
    const plain = world.addStrands(groom);
    assert.equal(await plain.readContactCounters(), null);
    plain.remove();
    const set = world.addStrands({ ...groom, selfContact: {} });
    assert.ok(owned.size > 0);
    set.remove();
    set.remove();
    await assert.rejects(set.readContactCounters(), /removed/);
    assert.equal(owned.size, 0);
    world.addStrands({ ...groom, selfContact: {} });
  } finally {
    world.destroy();
    assert.equal(owned.size, 0);
    assert.equal(borrowedDestroyed, false);
  }
});

test('history is opt-in, bounded per vertex and rejected on seven-storage-buffer devices', async () => {
  const f = fixture();
  const device = fakeDevice(7);
  const plain = createStrandContacts(device,f.particles,f.options);
  assert.equal('resetHistory' in plain,false);
  plain.destroy();
  assert.throws(() => createPersistentStrandContacts(device,f.particles,f.options), /budget/);
  const persistent = createPersistentStrandContacts(f.device,f.particles,f.options);
  const trail = [...f.owned.keys()].find(b => b.label === 'strand contacts trail');
  assert.equal(trail?.size, 4*3*16);
  const start = f.owned.size;
  const pass = f.device.createCommandEncoder().beginComputePass();
  for(let i=0;i<20;i++)persistent.encode(pass);
  pass.end();
  persistent.resetHistory();
  assert.equal(f.owned.size,start);
  persistent.destroy();
  persistent.destroy();
  assert.ok([...f.owned.values()].every(n=>n===1));
  assert.equal(f.borrowedDestroyed,false);
  assert.throws(()=>persistent.resetHistory(),/destroyed/);
  await assert.rejects(persistent.readHistoryCounters(),/destroyed/);
});
