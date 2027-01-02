// STE-3333. Compare the public samples with both independent loads and the actual solved rows.
import assert from 'node:assert/strict';
import { World, type ContactEvent, type ContactForceEvent, type WorldOptions } from 'three-avbd';
import { gpuTest } from './device.ts';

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

gpuTest('contact force: combine patches before thresholding a compound that straddles two supports', async device => {
  const world = await World.create({ device, maxBodies: 8, gravity: [0, -9.81, 0] });
  try {
    world.addCompound({ fixed: true, contactForceThreshold: 7, parts: [
      { shape: 'sphere', position: [-0.32, -0.2, 0], radius: 0.2 },
      { shape: 'sphere', position: [0.32, -0.2, 0], radius: 0.2 },
    ] });
    world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] });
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
