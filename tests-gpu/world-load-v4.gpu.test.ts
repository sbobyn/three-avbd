// Scene spec version 4 through World.load on Dawn (STE-3733 slice 1, 2026-12-04): a World loaded from a version 4
// spec's JSON holds the same body data as the same World written call by call, bit for bit, after 720 steps (the
// same device, options and calls in the loader's order). The scene uses every version 4 field: two boxes in one
// collision group that does not collide with itself, overlapping; a box with a negative gravity scale and
// damping; a sphere with gravity scale 0; a capsule that may not sleep in a World that sleeps; a fixed joint with
// torque thresholds; a ball joint with swing-twist limits; hinges with a PD and a hard position motor. The
// describe round trips and record-level identity on the fake device are tests/world-describe-v4.test.ts.

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { World, sceneSpecToJSON, type Body, type Joint, type BodySpec3D, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';

const DT = 1 / 120;
const IDENTITY: [number, number, number, number] = [0, 0, 0, 1];
const boxInertia = (m: number, [x, y, z]: Vec3): Vec3 => [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12];
const body = (shape: 'box' | 'sphere' | 'capsule', size: Vec3, position: Vec3, mass: number, extra: Partial<BodySpec3D> = {}): BodySpec3D => ({
  shape, size, position, rotation: IDENTITY, velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass,
  inertia: mass === 0 ? [0, 0, 0] : shape === 'box' ? boxInertia(mass, size) : Array(3).fill(0.1 * mass * size[0] * size[0]) as Vec3,
  friction: 0.5, radius: shape === 'sphere' ? size[0] / 2 : shape === 'capsule' ? size[1] / 2 : Math.hypot(...size) / 2, ...extra,
});
const joint = { stiffnessLin: null, fracture: null, fractureLinear: false, torqueArm: 1, restStart: null, yield: null, breakBend: null } as const;

function spec(): SceneSpec3D {
  return {
    version: 4, dimension: '3d', name: 'world-load v4', seed: null, up: 'z', gravity: -9.81, hulls: [],
    bodies: [
      body('box', [20, 20, 1], [0, 0, -0.5], 0),
      // 1, 2: group 2 that does not collide with group 2, overlapping: they pass through each other
      body('box', [0.5, 0.5, 0.5], [-3, 0, 0.25], 1, { group: 2, collidesWith: 0xfffffffd }), body('box', [0.5, 0.5, 0.5], [-3.1, 0, 0.45], 1, { group: 2, collidesWith: 0xfffffffd, velocity: [1, 0, 0] }),
      // 3: rises (gravity scale -0.25), damped; 4: floats (gravity scale 0), thrown
      body('box', [0.4, 0.4, 0.4], [-1.5, 0, 0.3], 1, { gravityScale: -0.25, damping: { linear: 0.8, angular: 0.5 }, angularVelocity: [0, 0, 3] }),
      body('sphere', [0.3, 0.3, 0.3], [-1.5, 1.5, 1], 1, { gravityScale: 0, velocity: [0.2, 0, 0] }),
      // 5: a capsule lying on the floor (its axis along x), never asleep
      body('capsule', [0.2, 0.8, 0.2], [-0.5, 2, 0.1], 1, { allowSleep: false, rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] }),
      // 6 post; 7, 8 links: a fixed joint with torque thresholds, then a ball joint with swing-twist limits
      body('box', [0.2, 0.2, 3], [1, 0, 1.5], 0),
      body('box', [0.6, 0.2, 0.2], [1.4, 0, 2.9], 3), body('box', [0.6, 0.2, 0.2], [2, 0, 2.9], 3),
      // 9, 10: doors on the post, each on a hinge with a position motor
      body('box', [0.6, 0.05, 0.8], [1.37, 1, 0.5], 2), body('box', [0.6, 0.05, 0.8], [1.37, -1, 0.5], 2),
    ],
    constraints: [
      { ...joint, type: 'joint', a: 6, b: 7, anchorA: [0.1, 0, 1.4], anchorB: [-0.3, 0, 0], stiffnessAng: null, rest: IDENTITY, fractureTorque: 400, yieldTorque: 15 },
      { ...joint, type: 'joint', a: 7, b: 8, anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], stiffnessAng: 0, rest: IDENTITY, fractureTorque: 300, swingTwist: { axisA: [1, 0, 0], swingAxisA: [0, 1, 0], swing: [0.7, 0.4], twist: [-0.3, null] } },
      { type: 'hinge', a: 6, b: 9, anchorA: [0.1, 1, -1], anchorB: [-0.27, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-1, 1], motor: { type: 'position', targetAngle: 0.8, maxTorque: 6, stiffness: 40, damping: 1 }, fracture: null, fractureLinear: false, fractureTorque: 500 },
      { type: 'hinge', a: 6, b: 10, anchorA: [0.1, -1, -1], anchorB: [-0.27, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, motor: { type: 'position', targetAngle: -0.6, maxTorque: 4 }, fracture: null, fractureLinear: false },
    ],
  };
}

/** Every body: position, rotation, velocity, angular velocity (13 numbers each). */
async function state(world: World, bodies: readonly Body[]): Promise<Float64Array> {
  await world.read();
  const out = new Float64Array(bodies.length * 13);
  bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
  return out;
}

gpuTest('World.load version 4: a World loaded from JSON steps bit for bit as the same World written call by call', async (device) => {
  const s = spec();
  const options = { device, dt: DT, iterations: 10, sleep: true } as const;
  const scene = await World.load(sceneSpecToJSON(s), options);
  const world = await World.create({ ...options, maxBodies: s.bodies.length, gravity: [0, 0, -9.81] });
  try {
    const b = s.bodies.map((x) => {
      const common = {
        position: x.position, rotation: x.rotation, velocity: x.velocity, angularVelocity: x.angularVelocity, friction: x.friction,
        ...(x.mass > 0 ? { massProperties: { mass: x.mass, moments: x.inertia } } : { fixed: true }),
        ...(x.group !== undefined ? { group: x.group } : {}), ...(x.collidesWith !== undefined ? { collidesWith: x.collidesWith } : {}),
        ...(x.gravityScale !== undefined ? { gravityScale: x.gravityScale } : {}), ...(x.damping ? { damping: x.damping } : {}),
      };
      const r = x.size[0] / 2;
      const made = (x.shape === 'sphere' ? world.addSphere({ ...common, radius: r }) : x.shape === 'capsule' ? world.addCapsule({ ...common, radius: r, halfLength: x.size[1] / 2 - r }) : world.addBox({ ...common, size: x.size }))!;
      if (x.allowSleep === false) made.allowSleep = false;
      return made;
    });
    const joints = [
      world.addJoint(b[6], b[7], { type: 'fixed', anchorA: [0.1, 0, 1.4], anchorB: [-0.3, 0, 0], rest: IDENTITY, breakTorque: 400, yieldTorque: 15 }),
      world.addJoint(b[7], b[8], { type: 'ball', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], rest: IDENTITY, breakTorque: 300, swingTwist: { axisA: [1, 0, 0], swingAxisA: [0, 1, 0], swing: [0.7, 0.4], twist: [-0.3, Infinity] } }),
      world.addJoint(b[6], b[9], { type: 'hinge', anchorA: [0.1, 1, -1], anchorB: [-0.27, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-1, 1], motor: { type: 'position', targetAngle: 0.8, maxTorque: 6, stiffness: 40, damping: 1 }, breakTorque: 500 }),
      world.addJoint(b[6], b[10], { type: 'hinge', anchorA: [0.1, -1, -1], anchorB: [-0.27, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, motor: { type: 'position', targetAngle: -0.6, maxTorque: 4 } }),
    ];
    for (let i = 0; i < 720; i++) {
      scene.step();
      world.step();
    }
    const [a, h] = [await scene.snapshot(), await state(world, b)];
    assert.equal(a.length, h.length);
    const names = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
    for (let i = 0; i < a.length; i++) if (!Object.is(a[i], h[i])) assert.fail(`bodies[${Math.floor(i / 13)}] ${names[i % 13]}: loaded ${a[i]}, by hand ${h[i]}`);
    assert.deepEqual(scene.joints.map((j) => (j as Joint).broken), joints.map((j) => j.broken));
    await Promise.all([scene.world.readSleep(), world.readSleep()]);
    const asleep = scene.bodies.map((x) => x.sleeping);
    assert.deepEqual(asleep, b.map((x) => x.sleeping));
    // The fields did something: the grouped boxes overlap, the light box rose, the floater kept its height, the doors turned their ways
    assert.ok(a.every(Number.isFinite));
    const at = (i: number, k: number) => a[13 * i + k];
    assert.ok(Math.abs(at(1, 0) - at(2, 0)) < 0.5 && Math.abs(at(1, 2) - at(2, 2)) < 0.5, `grouped boxes pass through each other: ${at(1, 0)}, ${at(1, 2)} and ${at(2, 0)}, ${at(2, 2)}`);
    assert.ok(at(3, 2) > 0.5, `the box with gravity scale -0.25 rose to z ${at(3, 2)}`);
    assert.ok(Math.abs(at(4, 2) - 1) < 1e-3, `the sphere with gravity scale 0 stays at z ${at(4, 2)}`);
    assert.ok(at(9, 5) > 0.05 && at(10, 5) < -0.05, `the doors turned towards their targets (qz ${at(9, 5)}, ${at(10, 5)})`);
    // Resting bodies fell asleep (the grouped boxes, say); the capsule resting on the floor did not
    assert.ok(asleep[1] && asleep[2], `asleep: ${asleep.join(', ')}`);
    assert.equal(asleep[5], false, 'the capsule that may not sleep is awake');
    console.log(`World.load v4: ${s.bodies.length} bodies, 4 joints, 720 steps, bit-identical; asleep: bodies ${asleep.flatMap((x, i) => (x ? [i] : [])).join(', ')}; joints broken: ${scene.joints.filter((j) => (j as Joint).broken).length}`);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});
