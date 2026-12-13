import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createWheelPolicy, setWheelMotors, type WheelPose, type WheelSpeeds } from '../examples/wheel-policy.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const options = { dt: 1 / 120, wheelRadius: 0.1, trackWidth: 0.36, maxWheelSpeed: 8, arrivalTolerance: 0.025 };
const origin: WheelPose = { x: 0, z: 0, heading: 0 };

/** Exact constant-speed arc for an ideal no-slip differential drive over one tick. */
function integrate(pose: WheelPose, command: WheelSpeeds): WheelPose {
  const left = command.left * options.wheelRadius;
  const right = command.right * options.wheelRadius;
  const arc = (left + right) * options.dt / 2;
  const turn = (right - left) * options.dt / options.trackWidth;
  const heading = pose.heading + turn;
  const half = turn / 2;
  const chord = half === 0 ? arc : arc * Math.sin(half) / half;
  return {
    x: pose.x + chord * Math.cos(pose.heading + half),
    z: pose.z - chord * Math.sin(pose.heading + half),
    heading,
  };
}

test('kinematic feedback visits the route in order and holds still after arrival', () => {
  const route = [{ x: 1, z: 0 }, { x: 1, z: -1 }, { x: -0.5, z: -1 }, { x: -0.5, z: 0 }];
  const policy = createWheelPolicy(route, options);
  let pose = { ...origin, heading: Math.PI };
  let visited = 0;
  let saturated = false;
  for (let tick = 0; tick < 30 / options.dt; tick++) {
    const command = policy.tick(pose);
    const peak = Math.max(Math.abs(command.left), Math.abs(command.right));
    assert.ok(peak <= options.maxWheelSpeed, `speed at tick ${tick}: ${peak}`);
    saturated ||= peak === options.maxWheelSpeed;
    if (command.waypointIndex !== visited) {
      assert.equal(command.waypointIndex, visited + 1);
      const target = route[visited];
      assert.ok(Math.hypot(pose.x - target.x, pose.z - target.z) <= options.arrivalTolerance);
      visited++;
    }
    if (visited === route.length) {
      assert.equal(peak, 0);
      assert.deepEqual(integrate(pose, command), pose);
      assert.deepEqual(policy.tick(pose), command);
      break;
    }
    pose = integrate(pose, command);
  }
  assert.equal(visited, route.length);
  assert.ok(saturated, 'the route exercised the speed limit');
});

test('turn direction wraps at the heading seam and speed saturation preserves the wheel ratio', () => {
  const target = [{ x: 1, z: -1 }];
  const unlimited = createWheelPolicy(target, { ...options, maxWheelSpeed: 100 }).tick(origin);
  const limited = createWheelPolicy(target, options).tick(origin);
  assert.ok(unlimited.right > options.maxWheelSpeed && unlimited.left > 0);
  assert.equal(limited.right, options.maxWheelSpeed);
  assert.ok(Math.abs(limited.left / limited.right - unlimited.left / unlimited.right) < 1e-12);

  const seam = createWheelPolicy([{ x: -1, z: -0.01 }], options).tick({ ...origin, heading: -Math.PI + 0.01 });
  assert.ok(seam.left > seam.right && seam.right > 0, 'small right turn across ±π');
  const behind = createWheelPolicy([{ x: -1, z: 0 }], options).tick(origin);
  assert.ok(behind.left === -behind.right && behind.left !== 0, 'turn in place toward a rear target');
});

test('unchanged feedback cannot advance a waypoint even after prolonged motor commands', () => {
  const policy = createWheelPolicy([origin, origin, { x: 1, z: 0 }], options);
  const command = policy.tick(origin);
  assert.equal(command.waypointIndex, 2);
  assert.ok(command.left > 0 && command.right > 0);
  for (let tick = 0; tick < 30 / options.dt; tick++) assert.deepEqual(policy.tick(origin), command);
  assert.deepEqual(createWheelPolicy([], options).tick(origin), { left: 0, right: 0, waypointIndex: 0 });
});

test('invalid configuration and observations are rejected without advancing the route', () => {
  for (const key of Object.keys(options)) {
    for (const value of [0, -1, NaN, Infinity]) {
      assert.throws(() => createWheelPolicy([origin], { ...options, [key]: value }), RangeError, key);
    }
  }
  assert.throws(() => createWheelPolicy([{ x: NaN, z: 0 }], options), /Waypoint coordinates/);
  const policy = createWheelPolicy([{ x: 1, z: 0 }, { x: 2, z: 0 }], options);
  assert.throws(() => policy.tick({ x: 1, z: 0, heading: Infinity }), /Pose coordinates/);
  assert.equal(policy.tick(origin).waypointIndex, 0);
});

test('World hinge adapter sets signed velocity targets and rejects invalid pairs or commands before changing either motor', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, dt: options.dt });
  try {
    const chassis = world.addBox({ size: [0.4, 0.2, 0.3] })!;
    const left = world.addSphere({ radius: 0.1, position: [0, 0, -0.18] })!;
    const right = world.addSphere({ radius: 0.1, position: [0, 0, 0.18] })!;
    const caster = world.addSphere({ radius: 0.05, position: [-0.15, -0.1, 0] })!;
    const leftHinge = world.addJoint(chassis, left, { type: 'hinge', axisA: [0, 0, -1] });
    const rightHinge = world.addJoint(chassis, right, { type: 'hinge', axisA: [0, 0, 1] });
    const ball = world.addJoint(chassis, caster, { type: 'ball' });
    const signs = { left: 1, right: -1 } as const;

    // Run the real host path for placed joints on the fake device.
    world.step();
    const command = createWheelPolicy([{ x: 1, z: -1 }], options).tick(origin);
    setWheelMotors(leftHinge, rightHinge, command, 3, signs);
    assert.deepEqual(leftHinge.motor, { type: 'velocity', speed: command.left, maxTorque: 3 });
    assert.deepEqual(rightHinge.motor, { type: 'velocity', speed: -command.right, maxTorque: 3 });

    const before = [leftHinge.motor, rightHinge.motor];
    setWheelMotors(leftHinge, rightHinge, command, 3, signs);
    assert.equal(leftHinge.motor, before[0]);
    assert.equal(rightHinge.motor, before[1]);
    assert.throws(() => setWheelMotors(leftHinge, rightHinge, { left: 1, right: 1e100 }, 3, signs), /Wheel speeds/);
    assert.throws(() => setWheelMotors(leftHinge, rightHinge, command, 0, signs), /maxTorque/);
    assert.throws(() => setWheelMotors(leftHinge, ball, command, 3, signs), /two distinct hinges/);
    assert.throws(() => setWheelMotors(leftHinge, leftHinge, command, 3, signs), /two distinct hinges/);
    assert.deepEqual([leftHinge.motor, rightHinge.motor], before);

    setWheelMotors(leftHinge, rightHinge, { left: 0, right: 0 }, 3, signs);
    const braked = { type: 'velocity', speed: 0, maxTorque: 3 };
    assert.deepEqual([leftHinge.motor, rightHinge.motor], [braked, braked]);
    rightHinge.remove();
    assert.throws(() => setWheelMotors(leftHinge, rightHinge, command, 3, signs), /two active hinges/);
    assert.deepEqual(leftHinge.motor, braked);
  } finally {
    world.destroy();
  }
});
