// World.load (STE-3346, 2026-12-04) on Dawn: a World loaded from a spec's JSON holds the same body and particle
// data as the same World written call by call, bit for bit, after 240 steps (the same device, the same calls in
// the loader's documented order: bodies, particle sets, constraints, elements). The scene mixes what the loader
// builds: a box stack and a sphere on contact, a ball joint, a fixed joint that breaks on its pull, a hinge with
// limits and a motor, a spring, and a particle rope hung from a body by a distance element and pinned at its
// end by an attachment. Refusals and the options passed through are in tests/world-load.test.ts.

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { World, type Body, type Joint, type ParticleSet, type Quat, type Vec3 } from '../src/lib/index.ts';
import { sceneSpecToJSON, type BodySpec3D, type SceneSpec3D } from '../src/lib/index.ts';

const DT = 1 / 120;
const IDENTITY: Quat = [0, 0, 0, 1];
const boxInertia = (m: number, [x, y, z]: Vec3): Vec3 => [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12];
const body = (shape: 'box' | 'sphere', size: Vec3, position: Vec3, mass: number): BodySpec3D => ({
  shape, size, position, rotation: IDENTITY, velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass,
  inertia: mass === 0 ? [0, 0, 0] : shape === 'sphere' ? Array(3).fill(0.1 * mass * size[0] * size[0]) as Vec3 : boxInertia(mass, size),
  friction: 0.5, radius: shape === 'sphere' ? size[0] / 2 : Math.hypot(...size) / 2,
});

function mixed(): SceneSpec3D {
  const rope = [0, 1, 2, 3, 4].map((k) => ({ position: [2, 0, 2.6 - 0.2 * k] as Vec3, velocity: [0.2, 0, 0] as Vec3, mass: 0.05, radius: 0.04, friction: 0.4 }));
  return {
    version: 3, dimension: '3d', name: 'world-load mixed', seed: null, up: 'z', gravity: -9.81, hulls: [],
    bodies: [
      body('box', [20, 20, 1], [0, 0, -0.5], 0),
      body('box', [0.5, 0.5, 0.5], [-2, 0, 0.25], 1), body('box', [0.5, 0.5, 0.5], [-2.05, 0, 0.75], 1), body('box', [0.5, 0.5, 0.5], [-1.95, 0, 1.25], 1),
      body('sphere', [0.4, 0.4, 0.4], [-1, 0.3, 1.5], 2),
      body('box', [0.2, 0.2, 3], [0, 0, 1.5], 0),
      body('box', [0.6, 0.2, 0.2], [0.4, 0, 2.9], 3), body('box', [0.6, 0.2, 0.2], [1, 0, 2.9], 3),
      body('box', [0.6, 0.05, 0.8], [0.37, 1, 0.5], 2),
      body('box', [0.3, 0.3, 0.3], [2, 0, 2.9], 0),
    ],
    constraints: [
      { type: 'joint', a: 5, b: 6, anchorA: [0.1, 0, 1.4], anchorB: [-0.3, 0, 0], stiffnessLin: null, stiffnessAng: 0, fracture: null, fractureLinear: false, torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null },
      { type: 'joint', a: 6, b: 7, anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], stiffnessLin: null, stiffnessAng: null, fracture: 400, fractureLinear: true, torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null },
      { type: 'hinge', a: 5, b: 8, anchorA: [0.1, 1, -1], anchorB: [-0.27, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-0.5, 0.5], motor: { type: 'velocity', speed: 1, maxTorque: 3 }, fracture: null, fractureLinear: false },
      { type: 'spring', a: 4, b: 3, anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffness: 40, rest: 1 },
    ],
    particles: rope,
    particleSets: [{ first: 0, count: 5 }],
    elements: [
      { type: 'distance', blocks: [{ body: 9 }, { particle: 0 }], anchors: [[0, 0, -0.15], [0, 0, 0]], stiffness: null },
      ...[0, 1, 2, 3].map((k) => ({ type: 'distance' as const, blocks: [{ particle: k }, { particle: k + 1 }] as [{ particle: number }, { particle: number }], stiffness: 3000 })),
      { type: 'attachment', blocks: [{ body: 7 }, { particle: 4 }], anchors: [[0.3, 0, 0], [0, 0, 0]], stiffness: 200 },
    ],
  };
}

/** Bodies then particles: position, rotation, velocity, angular velocity (13 numbers each; a particle's rotation is the identity). */
async function state(world: World, bodies: readonly Body[], set: ParticleSet): Promise<Float64Array> {
  await world.read();
  const out = new Float64Array((bodies.length + set.count) * 13);
  bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
  const p = set.positions, v = set.velocities;
  for (let k = 0; k < set.count; k++) out.set([p[3 * k], p[3 * k + 1], p[3 * k + 2], 0, 0, 0, 1, v[3 * k], v[3 * k + 1], v[3 * k + 2], 0, 0, 0], 13 * (bodies.length + k));
  return out;
}

gpuTest('World.load: a World loaded from JSON steps bit for bit as the same World written call by call', async (device) => {
  const spec = mixed();
  const scene = await World.load(sceneSpecToJSON(spec), { device, dt: DT, iterations: 10 });
  const world = await World.create({ device, dt: DT, iterations: 10, maxBodies: spec.bodies.length, maxParticles: 5, gravity: [0, 0, -9.81] });
  try {
    const b = spec.bodies.map((s) => {
      const common = { position: s.position, rotation: s.rotation, velocity: s.velocity, angularVelocity: s.angularVelocity, friction: s.friction, ...(s.mass > 0 ? { massProperties: { mass: s.mass, moments: s.inertia } } : { fixed: true }) };
      return (s.shape === 'sphere' ? world.addSphere({ ...common, radius: s.size[0] / 2 }) : world.addBox({ ...common, size: s.size }))!;
    });
    const p = spec.particles!;
    const set = world.addParticles({ positions: p.flatMap((x) => x.position), masses: p.map((x) => x.mass), velocities: p.flatMap((x) => x.velocity), radius: 0.04, friction: 0.4 })!;
    const joints = [
      world.addJoint(b[5], b[6], { type: 'ball', anchorA: [0.1, 0, 1.4], anchorB: [-0.3, 0, 0] }),
      world.addJoint(b[6], b[7], { type: 'fixed', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], breakForce: 400, breakOnPull: true }),
      world.addJoint(b[5], b[8], { type: 'hinge', anchorA: [0.1, 1, -1], anchorB: [-0.27, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-0.5, 0.5], motor: { type: 'velocity', speed: 1, maxTorque: 3 } }),
      world.addSpring(b[4], b[3], { anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffness: 40, rest: 1 }),
    ];
    world.addDistanceConstraints([[{ body: b[9], anchor: [0, 0, -0.15] }, { set, index: 0 }]], { stiffness: 'hard' });
    for (let k = 0; k < 4; k++) world.addDistanceConstraints([[{ set, index: k }, { set, index: k + 1 }]], { stiffness: 3000 });
    world.attach(set, 4, b[7], { stiffness: 200, local: [0.3, 0, 0] });

    for (let i = 0; i < 240; i++) {
      scene.step();
      world.step();
    }
    const [a, h] = [await scene.snapshot(), await state(world, b, set)];
    assert.equal(a.length, h.length);
    const names = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
    for (let i = 0; i < a.length; i++) if (!Object.is(a[i], h[i])) assert.fail(`entry ${Math.floor(i / 13)} ${names[i % 13]}: loaded ${a[i]}, by hand ${h[i]}`);
    assert.deepEqual(scene.joints.map((j) => (j as Joint).broken), joints.map((j) => j.broken));
    // The scene moved: the pendulum swung, the motor turned the door, the rope hangs below its top
    assert.ok(a.every(Number.isFinite));
    const moved = Math.hypot(a[13 * 7] - 1, a[13 * 7 + 1], a[13 * 7 + 2] - 2.9);
    assert.ok(moved > 0.1, `the pendulum's end link moved ${moved} m`);
    assert.ok(Math.abs(a[13 * 8 + 5]) > 0.01, `the hinged door turned (qz ${a[13 * 8 + 5]})`);
    assert.ok(a[13 * (10 + 4) + 2] < 2.6, 'the rope end is below its top');
    console.log(`World.load mixed scene: ${spec.bodies.length} bodies, 5 particles, 240 steps, bit-identical; fixed joint broken: ${(scene.joints[1] as Joint).broken}`);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});
