// STE-3333. Compare the public samples with both independent loads and the actual solved rows.
import assert from 'node:assert/strict';
import { World, type ContactEvent, type ContactForceEvent, type WorldOptions } from 'three-avbd';
import { BodyPool } from 'three-avbd/pool';
import { B_ROT, BODY_FLOATS, C_MANIFOLDS, C_STEP_HELD, CONTACT_WORDS, K_LAM, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { COUNTER_WORDS, C_OVERFLOW } from '../src/core/gpu-layout.ts';
import { ContactWatch } from '../src/lib/contacts.ts';
import { createGpu, gpuTest } from './device.ts';

function steps(w: World, n: number) { for (let i = 0; i < n; i++) w.step(); }
function near(actual: number, expected: number, tolerance: number) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} expected ${expected} ± ${tolerance}`);
}
async function setup(device: GPUDevice, options: Partial<WorldOptions> = {}) {
  const world = await World.create({ device, maxBodies: 8, dt: 1 / 60, gravity: [0, -9.81, 0], ...options });
  const floor = world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true })!;
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] })!;
  const force: ContactForceEvent[] = [], touch: ContactEvent[] = [];
  world.onContactForce(e => force.push(e));
  world.onContact(e => touch.push(e));
  return { world, floor, box, force, touch };
}

const fixedStorage = {
  growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096, contactForces: true,
} as const;

gpuTest('contact force: a 1 g load with scaled units and CCD fits eight storage bindings', async () => {
  const adapter = await createGpu().requestAdapter(); assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = e => errors.push(e.error.message);
  const world = await World.create({
    device, maxBodies: 4, dt: 1 / 600, gravity: [0, -9.81, 0], ccd: true,
    units: { length: 0.01, mass: 0.001, time: 0.1 },
  });
  try {
    assert.equal(world.capabilities.maxStorageBuffersPerShaderStage, 8);
    const floor = world.addBox({ size: [0.1, 0.01, 0.1], position: [0, -0.005, 0], fixed: true, reportContacts: true })!;
    world.addBox({ size: [0.01, 0.01, 0.01], position: [0, 0.005, 0], density: 1000 });
    const samples: ContactForceEvent[] = [];
    world.onContactForce(e => samples.push(e));
    steps(world, 70);
    floor.contactForceThreshold = 0.010;
    world.step();
    floor.contactForceThreshold = 0.009;
    world.step();
    await world.read();
    assert.deepEqual(samples.map(e => e.step), [72]);
    near(samples[0].force, 0.00981, 0.00008);
    near(samples[0].impulse, samples[0].force / 600, 1e-10);
    await device.queue.onSubmittedWorkDone();
    assert.deepEqual(errors, []);
  } finally { world.destroy(); device.destroy(); }
});

gpuTest('contact force: independent of begins, per-step threshold, vector and impulse at two step sizes', async device => {
  const { world, floor, box, force, touch } = await setup(device);
  try {
    assert.equal(box.contactForceThreshold, null);
    floor.reportContacts = true;
    floor.minContactImpulse = 100;
    steps(world, 70);
    await world.read();
    assert.deepEqual([force.length, touch.length], [0, 0]);
    floor.contactForceThreshold = 10;
    world.step();
    box.contactForceThreshold = 9;
    world.step();
    box.contactForceThreshold = null;
    world.step();
    box.applyForce([0, -30, 0]);
    world.step();
    floor.contactForceThreshold = null;
    await world.read([]);
    assert.deepEqual(force.map(e => e.step), [72, 74], 'the lower enabled threshold at solve time');
    assert.equal(touch.length, 0);
    for (const [i, e] of force.entries()) {
      assert.equal(e.type, 'force');
      assert.ok(e.a === box && e.b === floor);
      near(e.force, i ? 39.81 : 9.81, 0.08);
      near(e.forceOnA[1], e.force, 0.0001);
      near(e.impulse, e.force / 60, 1e-6);
      near(Math.hypot(...e.point), 0, 0.02);
    }
    floor.reportContacts = false;
    floor.contactForceThreshold = 0;
    box.contactForceThreshold = 0;
    world.dt = 1 / 120;
    steps(world, 8);
    await world.read();
    assert.equal(force.length, 10, 'one sample per step even when both request it');
    for (const e of force.slice(2)) near(e.impulse, e.force / 120, 1e-6);
    assert.equal(world.droppedContactEvents, 0);
  } finally { world.destroy(); }
});

for (const friction of [0, 0.5]) gpuTest(`contact force: two normals on a cradle with friction ${friction}`, async device => {
  const world = await World.create({ device, maxBodies: 8, gravity: [0, -9.81, 0] });
  try {
    // 3:4:5 triangle. Both normal forces point up and inwards. Parallel normals would
    // coalesce in the geometry pass, so this specifically requires two separate manifolds.
    world.addCompound({ fixed: true, friction, contactForceThreshold: 7, parts: [
      { shape: 'sphere', position: [-0.3, 0, 0], radius: 0.2 },
      { shape: 'sphere', position: [0.3, 0, 0], radius: 0.2 },
    ] });
    world.addSphere({ radius: 0.3, friction, density: 3 / (4 * Math.PI * 0.3 ** 3), position: [0, 0.4, 0] });
    const events: ContactForceEvent[] = [];
    world.onContactForce(e => events.push(e));
    steps(world, 40);
    await world.read();
    const rows = await world.solver.readContactList();
    const counters = await world.solver.readCounters();
    assert.equal(counters.manifolds, 2);
    assert.equal(rows.length, 2);
    assert.ok(rows.every(row => -row.lam[0] < 7));
    const last = events.filter(e => e.step === 40);
    assert.equal(last.length, 1);
    near(last[0].force, rows.reduce((n, k) => n - k.lam[0], 0), 1e-5);
    near(last[0].forceOnA[1], rows.reduce((n, k) => n - k.normal[1] * k.lam[0], 0), 1e-5);
    near(last[0].forceOnA[0], 0, 0.01);
    // The cradle's tangents lie in the xy plane. Friction supports part of the weight,
    // but the event reports only the normal component.
    const frictionY = rows.reduce((n, k) => n + Math.abs(k.normal[0] * k.lam[1]), 0);
    near(last[0].forceOnA[1] + frictionY, 9.81, 0.1);
    if (friction) assert.ok(frictionY > 2 && last[0].forceOnA[1] < 8);
    else {
      near(last[0].forceOnA[1], 9.81, 0.1);
      assert.ok(last[0].force > last[0].forceOnA[1] + 2);
    }
    near(last[0].point[0], 0, 0.01);
    assert.equal(world.droppedContactEvents, 0);
  } finally { world.destroy(); }
});

gpuTest('contact force: sleeping contact holds its begin and sends no phantom force until wake', async device => {
  const { world, floor, box, force, touch } = await setup(device, { sleep: true });
  try {
    floor.reportContacts = true;
    floor.contactForceThreshold = 0;
    for (let batch = 0; batch < 80 && !box.sleeping; batch++) {
      steps(world, 10);
      await world.readSleep();
    }
    await world.read();
    assert.ok(box.sleeping && force.length);
    force.length = 0;
    steps(world, 15);
    await world.read();
    assert.equal(force.length, 0);
    box.wake();
    steps(world, 4);
    await world.read();
    assert.ok(force.length > 0);
    assert.deepEqual(touch.map(e => e.type), ['begin']);
  } finally { world.destroy(); }
});

gpuTest('contact force: shared event queue counts drops and drains without replay', async device => {
  const { world, floor, touch, force } = await setup(device, { maxContactEvents: 3 });
  try {
    floor.reportContacts = true;
    floor.contactForceThreshold = 0;
    steps(world, 12);
    await world.read();
    assert.equal(touch.length, 1);
    assert.equal(force.length, 2);
    assert.equal(world.droppedContactEvents, 10);
    await world.read();
    world.step();
    await world.read();
    assert.deepEqual(force.map(e => e.step), [1, 2, 13]);
    assert.equal(world.droppedContactEvents, 10);
  } finally { world.destroy(); }
});

gpuTest('contact force: reset, disable, sensor conversion and removal keep the original identities', async device => {
  const { world, floor, box, touch, force } = await setup(device);
  try {
    floor.reportContacts = true;
    floor.contactForceThreshold = 0;
    const order: string[] = [];
    world.onContact(e => order.push(e.type));
    world.onContactForce(e => order.push(e.type));
    world.step();
    box.reset({ position: [0, 0.5, 0] });
    world.step();
    box.setEnabled(false);
    world.step();
    await world.read();
    assert.deepEqual(order, ['begin', 'force', 'force', 'end']);
    box.setEnabled(true);
    box.setSensor(true);
    box.reset({ position: [0, 0.49, 0] });
    world.step();
    box.reset({ position: [0, 3, 0] });
    world.step();
    await world.read();
    assert.deepEqual(touch.slice(2).map(e => [e.type, e.impulse]), [['begin', 0], ['end', 0]]);
    assert.deepEqual(force.map(e => e.step), [1, 2]);
    box.setSensor(false);
    box.reset({ position: [0, 0.5, 0] });
    world.step();
    box.remove();
    const next = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] })!;
    assert.equal(next.index, box.index);
    assert.notEqual(next.id, box.id);
    world.step();
    await world.read();
    assert.deepEqual(order.slice(-5), ['begin', 'force', 'end', 'begin', 'force']);
    assert.ok(force[2].a === box && force[3].a === next);
    assert.equal(world.droppedContactEvents, 0);
  } finally { world.destroy(); }
});

gpuTest('contact force: touch set overflow and resize leave every load intact, including unwatched partners', async device => {
  const world = await World.create({ device, maxBodies: 80, maxContactPairs: 1, maxContactEvents: 512 });
  try {
    world.addBox({ size: [160, 1, 10], position: [0, -0.5, 0], fixed: true, reportContacts: true, contactForceThreshold: 0 });
    for (let i = 0; i < 66; i++) world.addBox({ size: [1, 1, 1], position: [i * 2 - 65, 0.5, 0], sensor: i === 65 });
    const force: ContactForceEvent[] = [], touch: ContactEvent[] = [];
    world.onContactForce(e => force.push(e));
    world.onContact(e => touch.push(e));
    world.step();
    await world.read();
    assert.equal(world.contactSetOverflows, 1);
    assert.equal(force.length, 65);
    touch.length = 0;
    steps(world, 2);
    await world.read();
    assert.equal(world.contactSetOverflows, 1);
    assert.equal(touch.length, 66);
    assert.ok(touch.every(e => e.step === 2 && e.type === 'begin'));
    assert.equal(touch.filter(e => e.a.sensor).length, 1);
    for (const step of [1, 2, 3]) {
      const ids = force.filter(e => e.step === step).map(e => e.a.id);
      assert.deepEqual(ids, Array.from({ length: 65 }, (_, i) => i + 2));
    }
    assert.equal(world.droppedContactEvents, 0);
  } finally { world.destroy(); }
});

gpuTest('contact force: snapshot restores unread records, same thresholds and the next solved sample', async device => {
  const a = await setup(device), b = await setup(device);
  try {
    a.box.contactForceThreshold = 0;
    steps(a.world, 3);
    const saved = await a.world.save();
    await assert.rejects(b.world.restore(saved), /fingerprint/);
    b.box.contactForceThreshold = 0;
    await b.world.restore(saved);
    a.world.step();
    b.world.step();
    await Promise.all([a.world.read(), b.world.read()]);
    assert.deepEqual(a.force.map(e => e.step), [1, 2, 3, 4]);
    assert.deepEqual(b.force.map(e => [e.step, e.force, e.point]), a.force.map(e => [e.step, e.force, e.point]));
    assert.ok(b.force.every(e => e.a === b.box && e.b === b.floor));
  } finally { a.world.destroy(); b.world.destroy(); }
});

gpuTest('contact force: enable after a touch-only restore with a resized watch', async device => {
  const a = await setup(device, { maxContactPairs: 128 }), b = await setup(device, { maxContactPairs: 1 });
  try {
    a.floor.reportContacts = b.floor.reportContacts = true;
    steps(a.world, 3);
    await b.world.restore(await a.world.save());
    b.box.contactForceThreshold = 0;
    b.world.step();
    await b.world.read();
    assert.deepEqual(b.touch.map(e => e.type), ['begin']);
    assert.deepEqual(b.force.map(e => e.step), [4]);
    assert.ok(b.force[0].a === b.box && b.force[0].b === b.floor);
  } finally { a.world.destroy(); b.world.destroy(); }
});

gpuTest('contact force: a fixed world prewarms both solver buffers before late opt-in', async device => {
  const { world, floor, box, force } = await setup(device, { storage: fixedStorage });
  try {
    steps(world, 60);
    floor.contactForceThreshold = 9;
    steps(world, 2);
    floor.contactForceThreshold = null;
    world.step();
    await world.read([]);
    assert.deepEqual(force.map(e => e.step), [61, 62]);
    for (const e of force) {
      assert.ok(e.a === box && e.b === floor);
      near(e.force, 9.81, 0.05);
    }
  } finally { world.destroy(); }
});

gpuTest('contact restore: a read requested during save leaves the captured queue intact', async device => {
  const { world, floor, force } = await setup(device);
  try {
    floor.contactForceThreshold = 0;
    world.step();
    const [saved] = await Promise.all([world.save(), world.read([])]);
    assert.deepEqual(force.map(e => e.step), [1]);
    await world.restore(saved);
    await world.read([]);
    assert.deepEqual(force.map(e => e.step), [1, 1]);
    assert.equal(world.droppedContactEvents, 0);
  } finally { world.destroy(); }
});

gpuTest('contact restore: a read requested during restore drains the restored step and its retired IDs', async device => {
  const { world, floor, box, force } = await setup(device);
  try {
    floor.contactForceThreshold = 0;
    world.step();
    box.remove();
    const saved = await world.save();
    world.step();
    const [, result] = await Promise.all([world.restore(saved), world.read([])]);
    await world.read([]);
    assert.deepEqual(force.map(e => e.step), [1]);
    assert.ok(force[0].a === box && force[0].b === floor);
    assert.equal(world.droppedContactEvents, 0);
    assert.equal(result.step, 1);
  } finally { world.destroy(); }
});

gpuTest('contact restore: return to a snapshot from before the first report and re-enable', async device => {
  const { world, floor, force } = await setup(device, { maxContactEvents: 1 });
  try {
    const saved = await world.save();
    assert.equal(saved.header.world.contacts, null);
    floor.contactForceThreshold = 0;
    steps(world, 2);
    await world.read();
    assert.equal(world.droppedContactEvents, 1);
    floor.contactForceThreshold = null;
    await world.restore(saved);
    assert.equal(world.droppedContactEvents, 0);
    assert.equal((await world.save()).header.world.contacts, null);
    floor.contactForceThreshold = 0;
    world.step();
    await world.read();
    assert.deepEqual(force.map(e => e.step), [1, 1]);
  } finally { world.destroy(); }
});

async function withPool(device: GPUDevice, contactForceThreshold: number | null) {
  const world = await World.create({ device, maxBodies: 8, storage: fixedStorage });
  const p = await BodyPool.create(world, { capacity: 1,
    template: { kind: 'box', options: { size: [1, 1, 1], contactForceThreshold } } });
  assert.ok(p.ok);
  return { world, floor: () => world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true })!,
    box: () => {
      const lease = p.pool.tryAcquire({ position: [0, 0.5, 0], rotation: [0, 0, 0, 1] });
      assert.ok(lease.ok);
      return lease.body;
    } };
}

gpuTest('contact restore: matching body slots with swapped lifetime IDs cannot reverse a pending force', async device => {
  const a = await withPool(device, 0), b = await withPool(device, 0);
  try {
    const af = a.floor(), ab = a.box();
    const bb = b.box(), bf = b.floor();
    assert.deepEqual([af.index, ab.index], [bf.index, bb.index]);
    assert.deepEqual([af.id, ab.id], [bb.id, bf.id]);
    a.world.step();
    await assert.rejects(b.world.restore(await a.world.save()), /lifetime ID/);
    // Even with both slots now vacant, the queued event still names those two handles.
    af.remove(); ab.remove();
    bf.remove(); bb.remove();
    const saved = World.decodeSnapshot(World.encodeSnapshot(await a.world.save()));
    await assert.rejects(b.world.restore(saved), /removed bodies/);
  } finally { a.world.destroy(); b.world.destroy(); }
});

gpuTest('contact restore: a vacant pool must have the same force threshold on its next lease', async device => {
  const a = await withPool(device, 0), b = await withPool(device, null);
  try {
    await assert.rejects(b.world.restore(await a.world.save()), /fingerprint/);
  } finally { a.world.destroy(); b.world.destroy(); }
});

for (const ccd of [false, true]) gpuTest(`contact patches: two normals use one begin, one force slot and one end (ccd ${ccd})`, async device => {
  const world = await World.create({ device, maxBodies: 8, ccd: ccd || null, sleep: ccd, maxContactEvents: 2 });
  try {
    world.addCompound({ fixed: true, reportContacts: true, contactForceThreshold: 0, parts: [
      { shape: 'sphere', position: [-0.3, 0, 0], radius: 0.2 },
      { shape: 'sphere', position: [0.3, 0, 0], radius: 0.2 },
    ] });
    const ball = world.addSphere({ radius: 0.3, position: [0, 0.399, 0] })!;
    const events: string[] = [];
    world.onContact(e => events.push(e.type));
    world.onContactForce(e => events.push(e.type));
    world.step();
    await world.read();
    assert.equal((await world.solver.readCounters()).manifolds, 2);
    ball.remove();
    world.step();
    await world.read();
    assert.deepEqual(events, ['begin', 'force', 'end']);
    assert.equal(world.droppedContactEvents, 0);
  } finally { world.destroy(); }
});

gpuTest('contact force: a CCD stopping push belongs to its own step, never again to the next', async device => {
  const world = await World.create({ device, maxBodies: 8, gravity: [0, 0, 0], ccd: true, dt: 1 / 60 });
  try {
    const wall = world.addBox({ fixed: true, size: [0.02, 4, 4], reportContacts: true, contactForceThreshold: 0 })!;
    world.addBox({ size: [0.1, 0.1, 0.1], position: [2 + 50 / 120, 0, 0], velocity: [-50, 0, 0] });
    const force: ContactForceEvent[] = [], begins: ContactEvent[] = [];
    world.onContactForce(e => force.push(e));
    world.onContact(e => { if (e.type === 'begin') begins.push(e); });
    steps(world, 10);
    await world.read();
    assert.equal(begins.length, 1);
    const hit = begins[0], stop = force.filter(e => e.step <= hit.step);
    assert.ok(stop.length && stop[0].step < hit.step && stop[0].b === wall);
    near(stop.reduce((sum, e) => sum + e.impulse, 0), hit.impulse, 1e-6);
    near(hit.impulse, 0.05, 0.001);
  } finally { world.destroy(); }
});

gpuTest('contact force: a thrown listener and an unsubscribe affect neither its batch nor later physics', async device => {
  const { world, box, force } = await setup(device);
  try {
    box.contactForceThreshold = 0;
    const received: number[] = [];
    const off = world.onContactForce(e => {
      off();
      received.push(e.step);
      if (e.step === 1) throw new Error('load cell offline');
    });
    const late: number[] = [];
    let linked = false;
    world.onContactForce(() => {
      if (!linked) { linked = true; world.onContactForce(e => late.push(e.step)); }
    });
    steps(world, 3);
    await assert.rejects(world.read(), /load cell offline/);
    assert.equal(world.error, null);
    world.step();
    await world.read();
    assert.deepEqual(received, [1, 2, 3]);
    assert.deepEqual(late, [4]);
    assert.deepEqual(force.map(e => e.step), [1, 2, 3, 4]);
  } finally { world.destroy(); }
});

// Hand-authored rows make exact-threshold equality and the two kinds of solver overflow reproducible.
gpuTest('contact force: an exact tie, a colliding hash bucket, growth and held or incomplete rows', async device => {
  const buffers: GPUBuffer[] = [];
  function upload(words: Uint32Array<ArrayBuffer> | Float32Array<ArrayBuffer>) {
    const b = device.createBuffer({ usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE, size: words.byteLength });
    buffers.push(b);
    device.queue.writeBuffer(b, 0, words);
    return b;
  }
  const bodies = new Float32Array(5 * BODY_FLOATS);
  for (let i = 0; i < 5; i++) bodies[i * BODY_FLOATS + B_ROT + 3] = 1;
  const watch = new ContactWatch(device, upload(bodies), 5, 2, 16);
  try {
    watch.prepareForces(1);
    const reporter = { id: 20, contactForceThreshold: 7 };
    const targets = [{ id: 10 }, reporter, null, null, { id: 30, contactForceThreshold: 0 }];
    watch.setTargets(targets);
    const mf = new Uint32Array(3 * MANIFOLD_WORDS);
    const rows = new Float32Array(3 * CONTACT_WORDS);
    // Slots (1,0) and (4,0) both hash to bucket 1 modulo 3. The first pair's two
    // patches have opposite normals, so the scalar load is 7 while the resultant is 1.
    for (const [i, a, normal, f, x] of [[0, 1, 1, 4, 3], [1, 4, 1, 2, 1], [2, 1, -1, 3, -4]]) {
      mf.set([a, 0, i, 1], i * MANIFOLD_WORDS);
      new Float32Array(mf.buffer)[i * MANIFOLD_WORDS + 4] = normal;
      rows[i * CONTACT_WORDS] = x;
      rows[i * CONTACT_WORDS + K_LAM] = -f;
    }
    const counters = new Uint32Array(COUNTER_WORDS);
    counters[C_MANIFOLDS] = 3;
    const storage = { manifolds: upload(mf), contacts: upload(rows), counters: upload(counters) };
    const run = (step: number, overflow: number, held: number) => {
      counters[C_OVERFLOW] = overflow;
      counters[C_STEP_HELD] = held;
      device.queue.writeBuffer(storage.counters, 0, counters);
      watch.run(null, 3, step, 0.125, undefined, storage);
    };
    run(1, 0, 0);
    run(2, 1, 0);
    run(3, 0, 1);
    reporter.contactForceThreshold = 7.01;
    watch.setTargets(targets, [1]);
    run(4, 0, 0);
    const { events, dropped } = await watch.read();
    assert.equal(dropped, 0);
    assert.deepEqual(events.map(e => [e.a, e.b, e.step, e.force]), [[20, 10, 1, 7], [30, 10, 1, 2], [30, 10, 4, 2]]);
    assert.equal(events[0].impulse, 0.875);
    assert.deepEqual(events[0].normal, [1, 0, 0]);
    assert.deepEqual(events[0].point, [0, 0, 0]);
  } finally {
    watch.destroy();
    for (const b of buffers) b.destroy();
  }
});

gpuTest('contact force: a loaded rigid plate transmits particle weight without assigning body IDs to particles', async device => {
  const { world, floor, box, force, touch } = await setup(device, { maxParticles: 8 });
  try {
    box.contactForceThreshold = 0;
    steps(world, 60);
    await world.read();
    near(force.at(-1)!.force, 9.81, 0.05);
    const load = world.addParticles({ positions: [-0.2, 1.2, -0.2, 0.2, 1.2, -0.2, -0.2, 1.2, 0.2, 0.2, 1.2, 0.2],
      radius: 0.06, mass: 0.125 })!;
    steps(world, 120);
    await world.read();
    assert.ok(load.positions.every((v, i) => i % 3 !== 1 || v > 1));
    assert.ok(force.every(e => e.a === box && e.b === floor));
    near(force.at(-1)!.force, 1.5 * 9.81, 0.1);
    assert.equal(world.droppedContactEvents, 0);
    assert.equal(touch.length, 0);
  } finally { world.destroy(); }
});

gpuTest('contact force: combine SDF solver points and leave zero-iteration warm starts out', async device => {
  const { world, box, floor, force, touch } = await setup(device);
  try {
    box.reportContacts = true;
    floor.contactForceThreshold = 0;
    await world.enableSdfCollisions([], { skipConvexSamples: false, cacheSize: 4, randomSamples: 1 });
    steps(world, 10);
    await world.read();
    const rows = await world.solver.readContactList();
    assert.ok(rows.length > 1);
    const last = force.filter(e => e.step === 10);
    assert.equal(last.length, 1);
    near(last[0].force, rows.reduce((sum, c) => sum - c.lam[0], 0), 1e-4);
    assert.equal(touch.filter(e => e.type === 'begin').length, 1);
    world.iterations = 0;
    world.step();
    await world.read();
    assert.equal(force.at(-1)!.step, 10);
  } finally { world.destroy(); }
});

gpuTest('contact force: the point on a spinning sphere uses the solver arm, not its rotated material point', async device => {
  const world = await World.create({ device, maxBodies: 4, dt: 1 / 60 });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true, friction: 0, contactForceThreshold: 0 });
    const sphere = world.addSphere({ radius: 0.5, position: [0, 0.49, 0], angularVelocity: [0, 0, 20], friction: 0 })!;
    const force: ContactForceEvent[] = [];
    world.onContactForce(e => force.push(e));
    steps(world, 5);
    await world.read();
    assert.ok(force.length > 0 && Math.abs(sphere.rotation[2]) > 0.3);
    for (const e of force) near(e.point[0], 0, 0.001);
  } finally { world.destroy(); }
});
