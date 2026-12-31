// The drivable pickup and its walls (examples/car-scene.ts, STE-4404), headless on Dawn at the page's own step.
import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { buildYard, Car, CAR, type Controls, turnBy } from '../examples/car-scene.ts';
import { gpuTest } from './device.ts';

const RATE = 240, DT = 1 / RATE;
const options = { dt: DT, iterations: 5, bodyFrameInertia: true, sharedFrictionPenalty: true, startAtRestHeldUp: true };
const lean = (car: Car): number => (Math.acos(Math.min(1, turnBy(car.chassis.rotation, turnBy(car.shellTurn, [0, 1, 0]))[1])) * 180) / Math.PI;

async function yard(device: GPUDevice, maxBodies: number) {
  const world = await World.create({ device, maxBodies, ...options });
  world.addBox({ size: [400, 1, 400], position: [0, -0.5, 0], fixed: true, friction: 1 });
  return { world, car: new Car(world, [0, 0.01, 0]) };
}

gpuTest('car: powered cylinder treads carry the pickup as fast as spheres without spinning away', async (device) => {
  const launch = async (shape: 'cylinder' | 'sphere', friction: number) => {
    const world = await World.create({ device, maxBodies: 32, ...options, iterations: 8, requireHulls: true });
    try {
      world.addBox({ size: [400, 1, 400], position: [0, -0.5, 0], fixed: true, friction });
      const car = new Car(world, [0, 0.01, 0], shape);
      const input = { throttle: 1, brake: 0, steer: 0 };
      for (let i = 1; i <= 3 * RATE; i++) {
        car.drive(input, DT);
        world.step();
        if (i % 8 === 0) await world.read();
      }
      const surface = car.corners.map(({ wheel }) => wheel.angularVelocity[0] * CAR.radius);
      const slip = Math.max(...surface.map(v => Math.abs(v - car.speed)));
      const storage = await world.readContactStorage();
      assert.equal(storage.heldSteps, 0);
      assert.equal(storage.overflowSteps, 0);
      console.log(`${shape} μ=${friction}: ${car.speed.toFixed(2)} m/s, worst slip ${slip.toFixed(2)} m/s`);
      return { speed: car.speed, slip, drift: Math.abs(car.chassis.position[0]) };
    } finally {
      world.destroy();
    }
  };
  const reference = await launch('sphere', 1);
  const tread = await launch('cylinder', 1);
  assert.ok(reference.speed > 17 && Math.abs(tread.speed - reference.speed) < 0.5);
  assert.ok(tread.slip < 0.5 && tread.drift < 0.05);
  const ice = await launch('cylinder', 0);
  assert.ok(Math.abs(ice.speed) < 0.1 && ice.slip > 20);
});

gpuTest('car: it drives off, turns the way it is steered, stops, and its joints hold', async (device) => {
  const { world, car } = await yard(device, 32);
  let gap = 0, tilt = 0;
  const go = async (seconds: number, input: Controls) => {
    for (let s = 0; s < seconds * RATE; s++) {
      car.drive(input, DT);
      world.step();
      if (s % 8 !== 7) continue;
      await world.read();
      for (const { wheel, hub, carrier } of car.corners) for (const b of [wheel, carrier]) gap = Math.max(gap, Math.hypot(...[0, 1, 2].map((i) => b.position[i] - hub.position[i])));
      tilt = Math.max(tilt, lean(car));
    }
  };
  await go(2, { throttle: 1, brake: 0, steer: 0 });
  const fast = car.speed, straight = Math.abs(car.chassis.position[0]);
  await go(1.5, { throttle: 0.3, brake: 0, steer: 0.5 });
  // Right is -x, seen from behind a car that faces +z
  const right = car.forward[0];
  await go(2.5, { throttle: 0, brake: 1, steer: 0 });
  const stopped = Math.abs(car.speed);
  console.log(`${fast.toFixed(1)} m/s after 2 s, ${straight.toFixed(3)} m off line, heading x ${right.toFixed(2)}, stopped at ${stopped.toFixed(3)} m/s, joints ${(gap * 1000).toFixed(1)} mm, lean ${tilt.toFixed(1)}°`);
  assert.ok(fast > 9, `only ${fast} m/s after 2 s`);
  assert.ok(straight < 0.1 && right < -0.2);
  assert.ok(stopped < 0.05);
  assert.ok(gap < 0.01, `a wheel is ${gap} m off its hub`);
  assert.ok(tilt < 12);
  world.destroy();
});

gpuTest('car: the walls stand still until they are hit, then break into pieces', async (device) => {
  const { world, car } = await yard(device, 1400);
  const { sets } = buildYard(world), blocks = sets.flatMap((s) => s.bodies), start = blocks.map((b) => [...b.position]);
  let broken = 0;
  world.onBreak(() => broken++);
  const moved = (i: number) => Math.hypot(...[0, 1, 2].map((k) => blocks[i].position[k] - start[i][k]));
  const run = async (until: () => boolean, most: number) => {
    for (let s = 0; s < most * RATE && !until(); s++) {
      car.drive({ throttle: 1, brake: 0, steer: 0 }, DT);
      world.step();
      if (s % 8 === 7) await world.read();
    }
    await world.read();
  };
  // Up to a metre before the first wall
  await run(() => car.chassis.position[2] > 21.5, 4);
  const crept = Math.max(...blocks.map((_, i) => moved(i))), early = broken;
  await run(() => false, 1.2);
  const first = blocks.map((_, i) => i).filter((i) => start[i][2] < 30), thrown = first.filter((i) => moved(i) > 1).length;
  console.log(`crept ${(crept * 1000).toFixed(1)} mm and ${early} joints broken before the blow, then ${thrown} of ${first.length} blocks thrown and ${broken} joints broken; the car goes on at ${car.speed.toFixed(1)} m/s`);
  assert.ok(crept < 0.02 && early === 0, `the walls crept ${crept} m and broke ${early} joints by themselves`);
  assert.ok(thrown > 20 && broken > 20);
  assert.ok(car.speed > 4, 'the wall stopped the car');
  world.destroy();
});
