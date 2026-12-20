import assert from 'node:assert/strict';
import test from 'node:test';
import { createStrandVolume, type StrandVolumeOptions } from '../src/hair/strand-volume.ts';
import { fakeDevice } from './helpers/fake-device.ts';

function fixture() {
  const device = fakeDevice();
  const allocate = device.createBuffer.bind(device);
  const make = () => allocate({ size: 64, usage: GPUBufferUsage.STORAGE });
  const particles = { pos: make(), vel: make() };
  particles.pos.destroy = particles.vel.destroy = () => { assert.fail('borrowed buffer destroyed'); };
  const options: StrandVolumeOptions = {
    positions: Float32Array.of(0, .02, 0, 0, 0, 0, .01, .02, 0, .01, 0, 0),
    verts: 2, dt: 1/120,
  };
  const owned = new Set<GPUBuffer>();
  device.createBuffer = d => {
    const b = allocate(d);
    owned.add(b);
    b.destroy = () => { assert.ok(owned.delete(b)); };
    return b;
  };
  return { device, particles, options, owned };
}

test('volume rejects invalid authoring, wind, device limits and buffer aliases before allocation', () => {
  const { device, particles, options, owned } = fixture();
  const invalid: Partial<StrandVolumeOptions>[] = [
    { verts: 1 }, { verts: 2.5 }, { verts: 65 }, { positions: new Float32Array() }, { positions: new Float32Array(10) },
    { positions: options.positions.slice().fill(NaN) }, { positions: options.positions.slice().fill(1e10) },
    { dt: 0 }, { dt: NaN }, { support: 0 }, { pressure: -1 }, { exchange: 1001 }, { drag: Infinity }, { curl: -1 },
    { wind: [NaN, 0, 0] }, { wind: [0, 0, 101] }, { maxSpeed: 0 },
  ];
  for (const patch of invalid) assert.throws(() => createStrandVolume(device, particles, { ...options, ...patch }), RangeError);
  assert.throws(() => createStrandVolume(fakeDevice(4), particles, options), /device limits/);
  assert.throws(() => createStrandVolume(device, { pos: particles.pos, vel: particles.pos }, options), /distinct/);
  for (const patch of [{ size: 32 }, { usage: GPUBufferUsage.COPY_SRC }]) {
    assert.throws(() => createStrandVolume(device, { ...particles, vel: { ...particles.vel, ...patch } }, options), /storage buffers/);
  }
  assert.equal(owned.size, 0);
});

test('disabled volume enqueues no dispatches, holds the solver buffers only while live', async () => {
  const { device, particles, options, owned } = fixture();
  let submissions = 0, dispatches = 0, writes = 0;
  device.queue.submit = () => { submissions++; };
  device.queue.writeBuffer = () => { writes++; };
  const pass = device.createCommandEncoder().beginComputePass();
  pass.dispatchWorkgroups = () => { dispatches++; };
  const volume = createStrandVolume(device, particles, options);
  volume.encode(pass);
  assert.equal(submissions + dispatches + writes, 0);
  volume.destroy();
  volume.destroy();
  assert.equal(owned.size, 0);
  assert.throws(() => volume.encode(pass), /destroyed/);
  assert.throws(() => volume.setDt(.01), /destroyed/);
  assert.throws(() => volume.setWind([0, 0, 0]), /destroyed/);
  await assert.rejects(volume.readCounters(), /destroyed/);
});

test('volume validates dynamic settings, releases the temporary rest grid and reuses its scratch', async () => {
  const { device, particles, options, owned } = fixture();
  let submissions = 0;
  const writes: Float32Array[] = [];
  device.queue.writeBuffer = (_, offset, data) => {
    assert.equal(offset, 0);
    assert.ok(data instanceof Float32Array);
    writes.push(data.slice());
  };
  device.queue.submit = () => { submissions++; };
  const wind: [number,number,number] = [.2,0,0];
  const volume = createStrandVolume(device, particles, { ...options, wind, pressure: 8, exchange: 10, drag: 2 });
  assert.equal(submissions, 1);
  assert.ok([...owned].every(b => !b.label.includes('reference')));
  wind.fill(NaN);
  assert.throws(() => volume.setWind([0, 1, NaN]), RangeError);
  assert.throws(() => volume.setWind([0, 1, 0], Infinity), RangeError);
  assert.throws(() => volume.setDt(-1), RangeError);
  assert.equal(writes.length, 0);
  volume.setDt(1/60);
  assert.equal(writes[0][8], Math.fround(.2));
  assert.equal(writes[0][4], Math.fround(8/60));
  volume.setWind([0, 1, 0], 3);
  assert.deepEqual([...writes[1].slice(8,11)], [0, 1, 0]);
  const start = owned.size;
  const pass = device.createCommandEncoder().beginComputePass();
  for(let i=0;i<10;i++) volume.encode(pass);
  assert.equal(owned.size, start);
  assert.equal(submissions, 1, 'no implicit readback');
  device.createCommandEncoder = () => { throw Error('diagnostic failure'); };
  await assert.rejects(volume.readCounters(), /diagnostic failure/);
  assert.equal(owned.size, start);
  volume.destroy();
  assert.equal(owned.size, 0);
});

test('a failed reference dispatch releases every owned buffer without touching the solver', () => {
  const { device, particles, options, owned } = fixture();
  device.queue.submit = () => { throw Error('submit failure'); };
  assert.throws(() => createStrandVolume(device, particles, { ...options, pressure: 1 }), /submit failure/);
  assert.equal(owned.size, 0);
});
