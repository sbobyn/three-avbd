// The drivable pickup and its walls (examples/car-scene.ts, STE-4404), headless on Dawn at the page's own step.
import assert from 'node:assert/strict';
import { convexHull, World, type Vec3 } from '../src/lib/index.ts';
import { BRIDGE, buildRoad, buildYard, Car, CAR, type Controls, turnBy } from '../examples/car-scene.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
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
  const launch = async (shape: 'cylinder' | 'sphere', friction: number, road: 'box' | 'mesh' | 'heightfield' | 'hull' | 'compound box' | 'compound hull' = 'box') => {
    const world = await World.create({ device, maxBodies: 32, ...options, iterations: 8, requireHulls: true });
    try {
      const position: [number, number, number] = [0, 0, 16];
      if (road === 'mesh') world.addStaticMesh(gridMesh(12, 44, 1, undefined, true), { position, friction });
      else if (road === 'heightfield') world.addHeightfield({ heights: new Float32Array(45 * 13), rows: 45, columns: 13, size: [12, 44], position, friction });
      else if (road === 'box') world.addBox({ size: [400, 1, 400], position: [0, -0.5, 0], fixed: true, friction });
      else {
        // A trapezoidal deck, either standalone or the second child above a narrower base.
        const points: number[] = [];
        for (const y of [-0.5, 0.5]) for (const z of [-22, 22]) for (const x of [-1, 1]) points.push(x * (y < 0 ? 6 : 5.6), y, z);
        const hull = convexHull(points)!;
        const floor = { position: [0, -0.5, 16] as Vec3, fixed: true, friction };
        if (road === 'hull') world.addHull({ ...floor, shape: hull });
        else world.addCompound({ ...floor, parts: [
          { shape: 'box', size: [2, 1, 12], position: [0, -1, 0] },
          road === 'compound box' ? { shape: 'box', size: [12, 1, 44] } : { shape: 'hull', hull },
        ] });
      }
      const car = new Car(world, [0, 0.01, 0], shape);
      const input = { throttle: 1, brake: 0, steer: 0 };
      let peakSlip = 0;
      for (let i = 1; i <= 3 * RATE; i++) {
        car.drive(input, DT);
        world.step();
        if (i % 8 !== 0) continue;
        await world.read();
        if (i >= RATE / 2) for (const { wheel } of car.corners) {
          peakSlip = Math.max(peakSlip, Math.abs(wheel.angularVelocity[0] * CAR.radius - car.speed));
        }
      }
      const surface = car.corners.map(({ wheel }) => wheel.angularVelocity[0] * CAR.radius);
      const slip = Math.max(...surface.map(v => Math.abs(v - car.speed)));
      const storage = await world.readContactStorage();
      assert.equal(storage.heldSteps, 0);
      assert.equal(storage.overflowSteps, 0);
      console.log(`${road} ${shape} μ=${friction}: ${car.speed.toFixed(2)} m/s, peak slip after launch ${peakSlip.toFixed(3)} m/s`);
      return { speed: car.speed, slip, peakSlip, drift: Math.abs(car.chassis.position[0]) };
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
  for (const road of ['mesh', 'heightfield', 'hull', 'compound box', 'compound hull'] as const) {
    const run = await launch('cylinder', 1, road);
    assert.ok(Math.abs(run.speed - tread.speed) < 0.2, road);
    assert.ok(run.peakSlip < 0.5 && run.drift < 0.05, road);
  }
  const icyDeck = await launch('cylinder', 0, 'compound hull');
  assert.ok(Math.abs(icyDeck.speed) < 0.1 && icyDeck.slip > 20);
  const icyMesh = await launch('cylinder', 0, 'mesh');
  assert.ok(Math.abs(icyMesh.speed) < 0.1 && icyMesh.slip > 20);
});

gpuTest('car: the wheel load tips a hinged compound deck and the pickup clears the exit', async device => {
  const world = await World.create({ device, maxBodies: 32, ...options, requireHulls: true });
  try {
    const road = buildRoad(world, 'bridge');
    assert.ok(road?.kind === 'bridge');
    const car = new Car(world, [0, 0.01, 0]), { deck, pivot } = road;
    const wheels = new Set(car.corners.map(c => c.wheel.index)), touched = new Set<number>();
    let anchorError = 0, low = 0, lift = 0, tip = 0;
    for (let i = 1; i <= 800; i++) {
      car.drive({ throttle: 1, brake: 0, steer: 0 }, DT);
      world.step();
      if (i % 8) continue;
      await world.read();
      anchorError = Math.max(anchorError, Math.hypot(...deck.position.map((v, k) => v - pivot.position[k])));
      const angle = 2 * Math.atan2(deck.rotation[0], deck.rotation[3]);
      if (i <= RATE) assert.ok(Math.abs(angle + BRIDGE.tilt) < 0.003, 'unloaded deck remains at the entry stop');
      tip = Math.max(tip, Math.abs(angle));
      for (const { wheel } of car.corners) {
        const [x, y, z] = wheel.position;
        const gap = y - CAR.radius - road.height(z, x);
        low = Math.min(low, gap);
        lift = Math.max(lift, gap);
      }
      if (i % 24 === 0) for (const k of await world.solver.readContactList()) {
        if (k.b === deck.index && wheels.has(k.a) && k.rolling && k.lam[0] < 0) touched.add(k.a);
      }
    }
    const p = car.chassis.position;
    console.log(`tilt bridge: ${car.speed.toFixed(2)} m/s, hinge error ${(1000 * anchorError).toFixed(3)} mm, vertical clearance ${low.toFixed(3)} to ${lift.toFixed(3)} m`);
    assert.deepEqual(touched, wheels);
    assert.ok(deck.rotation[0] > 0.04 && tip < BRIDGE.tilt + 0.01 && anchorError < 0.002);
    assert.ok(p[2] > 28 && Math.abs(p[0]) < 0.15 && car.speed > 14);
    assert.ok(low > -0.05 && lift > 0.3 && lift < 1.3);
    const storage = await world.readContactStorage();
    assert.equal(storage.heldSteps, 0);
    assert.equal(storage.overflowSteps, 0);
  } finally { world.destroy(); }
});

gpuTest('car: powered treads take both rises, land and cross back onto the flat yard', async (device) => {
  const speeds: number[] = [];
  for (const kind of ['mesh', 'heightfield'] as const) {
    const world = await World.create({ device, maxBodies: 32, ...options, requireHulls: true });
    try {
      const road = buildRoad(world, kind)!, car = new Car(world, [0, 0.01, 0]);
      let low = 0, lift = 0, drift = 0, pitch = 0, gap = 0;
      for (let i = 1; i <= 3 * RATE; i++) {
        car.drive({ throttle: 1, brake: 0, steer: 0 }, DT);
        world.step();
        if (i % 4) continue;
        await world.read();
        drift = Math.max(drift, Math.abs(car.chassis.position[0]));
        pitch = Math.max(pitch, Math.abs(car.forward[1]));
        for (const { hub, wheel } of car.corners) {
          const p = wheel.position, clear = p[1] - CAR.radius - road.height(p[2]);
          low = Math.min(low, clear);
          lift = Math.max(lift, clear);
          gap = Math.max(gap, Math.hypot(...p.map((v, k) => v - hub.position[k])));
        }
      }
      console.log(`${kind} rises: ${car.speed.toFixed(2)} m/s, ${drift.toFixed(3)} m off line, clearance ${low.toFixed(3)} to ${lift.toFixed(3)} m`);
      assert.ok(car.chassis.position[2] > 25 && car.speed > 15 && drift < 0.15, kind);
      assert.ok(pitch > 0.05 && pitch < 0.15 && gap < 0.01, kind);
      assert.ok(low > -0.025 && lift > 0.04 && lift < 0.2, kind);
      assert.ok(car.corners.every(({ wheel }) => Math.abs(wheel.position[1] - CAR.radius) < 0.02), kind);
      const stats = await world.readContactStorage();
      assert.equal(stats.heldSteps, 0);
      assert.equal(stats.overflowSteps, 0);
      speeds.push(car.speed);
    } finally {
      world.destroy();
    }
  }
  assert.ok(Math.abs(speeds[1] - speeds[0]) < 0.3);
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
