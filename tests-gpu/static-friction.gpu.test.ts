// STE-4407. Exercise the public force path, including the first step after a quiet second.
import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81, MU = 0.6, DT = 1 / 60;

async function advance(world: World, steps: number) {
  for (let i = 0; i < steps; i++) world.step();
  await world.read();
  assert.equal(world.error, null);
}

async function checkContacts(world: World) {
  const stats = await world.readContactStorage();
  assert.equal(stats.heldSteps, 0);
  assert.equal(stats.overflowSteps, 0);
}

async function push(device: GPUDevice, force: number, staticFrictionFloor: boolean) {
  const world = await World.create({ device, maxBodies: 4, staticFrictionFloor });
  try {
    world.addBox({ fixed: true, size: [100, 1, 100], position: [0, -0.5, 0], friction: MU });
    const box = world.addBox({ size: [0.8, 0.8, 0.8], position: [0, 0.4, 0], density: 1000, friction: MU })!;
    await advance(world, 60);
    const start = box.position[0], mm = new Map<number, number>();
    box.applyForce([force, 0, 0]); // persistent
    for (let step = 1; step <= 180; step++) {
      world.step();
      if (step > 10 && step % 30 !== 0) continue;
      await world.read();
      mm.set(step, 1000 * (box.position[0] - start));
    }
    assert.equal(world.error, null);
    await checkContacts(world);
    console.log(`static push ${force} N, floor ${staticFrictionFloor}, mm at 1/10/60/180: ${[1, 10, 60, 180].map(i => mm.get(i)!.toFixed(4)).join(' / ')}`);
    return { mm, mass: box.mass };
  } finally { world.destroy(); }
}

gpuTest('staticFrictionFloor: a resting box holds a sub-limit push from the first step and slides above the limit', async device => {
  for (const force of [500, 1500]) {
    const before = await push(device, force, false);
    assert.ok(before.mm.get(10)! > 10, 'the default reproduces the initial centimetre of slip');
  }
  for (const force of [500, 1500, 2900]) {
    const { mm } = await push(device, force, true);
    for (const [step, slip] of mm) assert.ok(Math.abs(slip) < 0.25, `${force} N at step ${step}: ${slip} mm`);
  }
  const { mm, mass } = await push(device, 3500, true);
  const expected = (3500 / mass - MU * G) * DT ** 2 * 180 * 181 / 2;
  assert.ok(Math.abs(mm.get(180)! / 1000 - expected) < 0.02 * expected, `above limit: ${mm.get(180)} mm, expected ${expected} m`);
});

gpuTest('staticFrictionFloor: only a prior loaded contact can use the mass floor', async device => {
  for (const massPenalty of [false, true]) {
    const world = await World.create({ device, maxBodies: 4, staticFrictionFloor: true, sleep: false });
    try {
      world.solver.params.massPenalty = massPenalty;
      world.addBox({ fixed: true, size: [10, 1, 10], position: [0, -0.5, 0], friction: MU });
      const box = world.addBox({ size: [1, 1, 1], position: [0, 0.49, 0], density: 1, friction: MU })!;
      const floor = 0.25 * box.mass / DT ** 2;
      for (const fresh of [true, false]) {
        await advance(world, fresh ? 1 : 10);
        const contacts = await world.solver.readContactList();
        assert.equal(contacts.length, 4);
        for (const { pen } of contacts) for (const tangent of pen.slice(1)) {
          if (fresh || !massPenalty) assert.ok(tangent < 0.01 * floor, `unexpected floor: ${pen}`);
          else assert.ok(Math.abs(tangent / floor - 1) < 0.001, `expected ${floor}, got ${pen}`);
        }
      }
    } finally { world.destroy(); }
  }
});

gpuTest('staticFrictionFloor: a diagonal impulse breaks grip, stops under Coulomb friction and stays there', async device => {
  const world = await World.create({ device, maxBodies: 4, staticFrictionFloor: true, sleep: false });
  try {
    world.addBox({ fixed: true, size: [10, 1, 10], position: [0, -0.5, 0], friction: MU });
    const box = world.addBox({ size: [0.8, 0.8, 0.8], position: [0, 0.4, 0], density: 1000, friction: MU })!;
    await advance(world, 60);
    const v = 3, impulse = v * box.mass, initial = box.position;
    box.applyImpulse([0.8 * impulse, 0, 0.6 * impulse]);
    let far = 0, recoil = 0;
    for (let i = 0; i < 30; i++) {
      await advance(world, 5);
      const x = box.position[0] - initial[0], z = box.position[2] - initial[2];
      const along = 0.8 * x + 0.6 * z;
      far = Math.max(far, along);
      recoil = Math.max(recoil, far - along);
      assert.ok(Math.abs(0.6 * x - 0.8 * z) < 0.001, 'within 1 mm of the impulse heading');
    }
    const stop = v ** 2 / (2 * MU * G);
    assert.ok(Math.abs(far / stop - 1) < 0.05, `travel ${far} m, continuous stop ${stop} m`);
    assert.ok(recoil < 0.0005, `spring-back ${recoil * 1000} mm`);
    assert.ok(Math.hypot(...box.velocity) < 0.002);
    await checkContacts(world);
  } finally { world.destroy(); }
});

gpuTest('staticFrictionFloor: a free platform accelerates and brakes its load without borrowing momentum from the floor', async device => {
  const world = await World.create({ device, maxBodies: 4, staticFrictionFloor: true, sleep: false, contactMargin: 0.0001 });
  try {
    world.addBox({ fixed: true, size: [20, 1, 20], position: [0, -0.5, 0], friction: 0 });
    const deck = world.addBox({ size: [3, 0.4, 3], position: [0, 0.2, 0], density: 80, friction: MU })!;
    const load = world.addBox({ size: [0.8, 0.8, 0.8], position: [0, 0.8, 0], density: 1000, friction: MU })!;
    await advance(world, 60);
    // The deck is lighter. Its contact with the load uses its mass, the frictionless support gets no floor.
    const contacts = await world.solver.readContactList();
    assert.equal(contacts.length, 8);
    for (const c of contacts) {
      if (c.b === 0 || c.a === 0) assert.ok(c.pen[1] < 10 && c.pen[2] < 10);
      else assert.ok(c.pen.slice(1).every(p => Math.abs(p / (0.25 * deck.mass / DT ** 2) - 1) < 0.001));
    }
    const mass = deck.mass + load.mass;
    let expected = 0;
    for (const acceleration of [2, -2, 0]) {
      deck.clearForces();
      if (acceleration) deck.applyForce([acceleration * mass, 0, 0]);
      for (let i = 0; i < 6; i++) {
        await advance(world, 10);
        expected += acceleration * 10 * DT;
        const velocity = (deck.velocity[0] * deck.mass + load.velocity[0] * load.mass) / mass;
        assert.ok(Math.abs(velocity - expected) < 0.002, `centre of mass: ${velocity} vs ${expected} m/s`);
        assert.ok(Math.abs(deck.position[0] - load.position[0]) < 0.0005, 'less than 0.5 mm of slip');
      }
    }
    assert.ok(Math.abs(load.position[0] - 2) < 0.002);
    await checkContacts(world);
  } finally { world.destroy(); }
});

gpuTest('staticFrictionFloor: a compound on a heightfield carries a particle through a reversing push with CCD', async device => {
  const margin = 0.0001;
  const world = await World.create({ device, maxBodies: 4, maxParticles: 1, staticFrictionFloor: true, ccd: true,
    sleep: false, contactMargin: margin, sharedFrictionPenalty: true, stickByForce: true, frictionCombine: 'min' });
  try {
    world.addHeightfield({ heights: new Float32Array(121), rows: 11, columns: 11, size: [10, 10], friction: MU });
    // Put both interfaces at their resting separation. At exact geometric tangency f32 rounding can
    // leave a gap and the particle free-falls g dt² on the first step, before the contact exists.
    const box = world.addCompound({ parts: [-0.2, 0.2].map(x => ({
      shape: 'box', size: [0.4, 0.8, 0.8], position: [x, 0, 0],
    })), position: [0, 0.4 - margin, 0], density: 1000, friction: MU })!;
    const cargo = world.addParticles({ positions: [0, 0.85 - 2 * margin, 0], radius: 0.05, masses: [5], friction: MU })!;
    await advance(world, 60);
    assert.ok(Math.abs(cargo.positions[1] - box.position[1] - 0.45) < 0.001);
    for (const sign of [1, -1, 0]) {
      box.clearForces();
      if (sign) box.applyForce([1200 * sign, 0, 900 * sign]);
      for (let i = 0; i < 6; i++) {
        await advance(world, 10);
        const [x, y, z] = box.position, p = cargo.positions;
        assert.ok(Math.hypot(x, z) < 0.0005, `carrier moved ${Math.hypot(x, z)} m`);
        assert.ok(Math.hypot(p[0] - x, p[1] - y - 0.45, p[2] - z) < 0.001, `cargo at ${p} on ${box.position}`);
      }
    }
    await checkContacts(world);
  } finally { world.destroy(); }
});
