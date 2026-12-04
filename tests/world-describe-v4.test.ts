// Version 4 through the World (STE-3733 slice 1, 2026-12-04; docs/SCENE_SPEC.md "Version 4"), on the shared fake
// device (no GPU): a World with collision groups, gravity scales, damping, allowSleep false, torque thresholds,
// swing-twist limits and hinge position motors describes them, each only when not the default, and
// describe → World.load → describe is the same document, with oblique axes that a normalization could move by a
// bit; a World loaded from a version 4 spec writes the same device records, byte for byte and in the same order,
// as the same World written call by call; and a position-motored hinge turned past a half turn is refused, since
// a loaded hinge starts within one. Stepped on Dawn: tests-gpu/world-load-v4.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, type Body, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { validateSceneSpec, type JointSpec3D, type HingeSpec3D } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const G: Vec3 = [0, 0, -9.81];
const oblique = (v: Vec3): Vec3 => v.map((x) => x / 3) as Vec3; // not unit: the World scales it

/** describe → World.load → describe, on the fake device. */
async function roundTrip(spec: SceneSpec3D): Promise<SceneSpec3D> {
  const scene = await World.load(spec, { device: fakeDevice(9) });
  try {
    return scene.world.describe();
  } finally {
    scene.world.destroy();
  }
}

/** Bodies with every version 4 body field, and every version 4 joint: written by hand into `world`. */
function build(world: World): Body[] {
  const floor = world.addBox({ size: [10, 10, 1], position: [0, 0, -0.5], fixed: true, group: 1 | 4 })!;
  const a = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0, 1], density: 400, group: 2, collidesWith: 0xffffffff & ~2, gravityScale: -0.25, damping: { linear: 0.5, angular: 0 } })!;
  const b = world.addBox({ size: [0.5, 0.5, 0.5], position: [0.6, 0, 1], density: 400, damping: { linear: 0, angular: 1.5 } })!;
  const c = world.addSphere({ radius: 0.2, position: [1.2, 0.1, 1.1], massProperties: { mass: 2, moments: [0.03, 0.03, 0.03] }, gravityScale: 0 })!;
  const d = world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [1.8, 0, 1], rotation: [0, 0, Math.sin(0.2), Math.cos(0.2)], collidesWith: 1 })!;
  const e = world.addBox({ size: [0.3, 0.6, 0.3], position: [2.4, 0, 1], density: 300 })!;
  d.allowSleep = false;
  world.addJoint(floor, a, { type: 'fixed', anchorA: [0, 0, 1], anchorB: [0, 0, -0.25], breakTorque: 60, yieldTorque: 25, breakBend: 0.8 });
  world.addJoint(a, b, { type: 'ball', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], rest: [Math.sin(0.1), 0, 0, Math.cos(0.1)], breakTorque: 40, swingTwist: { axisA: oblique([1, 0.2, 0.1]), swing: [0.6, 0.35], twist: [-0.3, Infinity] } });
  world.addJoint(b, c, { type: 'ball', anchorA: [0.3, 0, 0], anchorB: [-0.25, 0, 0], swingTwist: { axisA: oblique([0.3, 1, -0.2]), swingAxisA: [0.7, 0.1, 0.7], twist: [-1, 1] } });
  world.addJoint(c, d, { type: 'hinge', anchorA: [0.25, 0, 0], anchorB: [-0.25, 0, 0], axisA: oblique([0.1, 0.3, 1]), limits: [-0.5, 0.9], motor: { type: 'position', targetAngle: 0.4, maxTorque: 5, stiffness: 80, damping: 1.5 }, breakTorque: 90 });
  world.addJoint(d, e, { type: 'hinge', anchorA: [0, 0.3, 0], anchorB: [0, -0.3, 0], axisA: [1, 0, 0], motor: { type: 'position', targetAngle: -0.2, maxTorque: 3 } });
  return [floor, a, b, c, d, e];
}

test('describe writes every version 4 field (only off its default), and describe → load → describe is the same document', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 8, gravity: G });
  try {
    build(world);
    const d = world.describe({ name: 'v4' });
    assert.equal(validateSceneSpec(d), d);
    assert.equal(d.version, 4);
    const [floor, a, b, c, cap, e] = d.bodies;
    assert.deepEqual([floor.group, floor.collidesWith, floor.gravityScale, floor.damping, floor.allowSleep], [5, undefined, undefined, undefined, undefined]);
    assert.deepEqual([a.group, a.collidesWith, a.gravityScale, a.damping], [2, 0xfffffffd, -0.25, { linear: 0.5, angular: 0 }]);
    assert.deepEqual([b.damping, c.gravityScale, cap.collidesWith, cap.allowSleep], [{ linear: 0, angular: 1.5 }, 0, 1, false]);
    assert.ok(!('group' in e) && !('collidesWith' in e) && !('gravityScale' in e) && !('damping' in e) && !('allowSleep' in e), 'defaults are not written');
    const [fixed, limited, free, servo, hard] = d.constraints as [JointSpec3D, JointSpec3D, JointSpec3D, HingeSpec3D, HingeSpec3D];
    assert.deepEqual([fixed.fracture, fixed.fractureTorque, fixed.yield, fixed.yieldTorque, fixed.breakBend], [null, 60, null, 25, 0.8]);
    assert.deepEqual([limited.stiffnessAng, limited.fractureTorque, limited.swingTwist!.swing, limited.swingTwist!.twist], [0, 40, [0.6, 0.35], [-0.3, null]]);
    assert.ok(Math.abs(Math.hypot(...limited.swingTwist!.axisA) - 1) < 1e-15, 'the twist axis as the World stores it: unit');
    assert.ok(Math.abs(limited.rest![0] - Math.sin(0.1)) < 1e-15);
    assert.deepEqual([free.swingTwist!.swing, free.swingTwist!.twist, free.fractureTorque], [undefined, [-1, 1], undefined]);
    // The swing axis as given (unit), not the frame's y; none given, none written (the load makes the solver's)
    assert.equal(limited.swingTwist!.swingAxisA, undefined);
    assert.deepEqual(free.swingTwist!.swingAxisA, [0.7, 0.1, 0.7].map((x) => x / Math.hypot(0.7, 0.1, 0.7)));
    assert.deepEqual(servo.motor, { type: 'position', targetAngle: 0.4, maxTorque: 5, stiffness: 80, damping: 1.5 });
    assert.deepEqual([servo.limits, servo.fractureTorque, servo.fracture], [[-0.5, 0.9], 90, null]);
    assert.deepEqual(hard.motor, { type: 'position', targetAngle: -0.2, maxTorque: 3 });
    assert.deepEqual(await roundTrip(d), { ...d, name: 'world' }, 'describe → load → describe');
  } finally {
    world.destroy();
  }
});

test('a World with version 4 options at their defaults describes at the version it did', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4, gravity: G });
  try {
    const floor = world.addBox({ size: [4, 4, 1], position: [0, 0, -0.5], fixed: true, group: 1, collidesWith: 0xffffffff, gravityScale: 1, damping: { linear: 0, angular: 0 } })!;
    const box = world.addBox({ size: [1, 1, 1], position: [0, 0, 1] })!;
    box.allowSleep = true;
    world.addJoint(floor, box, { type: 'ball', anchorA: [0, 0, 1], anchorB: [0, 0, -0.5] });
    world.addJoint(floor, box, { type: 'hinge', anchorA: [0, 0, 1], anchorB: [0, 0, -0.5], axisA: [0, 0, 1], motor: { type: 'velocity', speed: 1, maxTorque: 2 } });
    const d = world.describe();
    assert.equal(d.version, 3, 'a hinge with a velocity motor: version 3, not 4');
    assert.deepEqual(Object.keys(d.bodies[0]).sort(), ['angularVelocity', 'friction', 'inertia', 'mass', 'position', 'radius', 'rotation', 'shape', 'size', 'velocity']);
  } finally {
    world.destroy();
  }
});

/** A fake device that records every buffer write (label, offset, bytes) in order. */
function recording(): { device: GPUDevice; writes: string[] } {
  const device = fakeDevice(9) as Any;
  const writes: string[] = [];
  device.queue.writeBuffer = (buffer: Any, offset: number, data: Any, dataOffset = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    const slice = bytes.slice(dataOffset * unit, size === undefined ? undefined : (dataOffset + size) * unit);
    writes.push(`${buffer.label}@${offset}:${Buffer.from(slice).toString('base64')}`);
  };
  return { device, writes };
}

test('a World loaded from a version 4 spec writes the same device records, byte for byte and in order, as the World written by hand', async () => {
  const described = await World.create({ device: fakeDevice(9), maxBodies: 6, gravity: G });
  build(described);
  const spec = described.describe();
  described.destroy();
  const loaded = recording(), byHand = recording();
  const scene = await World.load(spec, { device: loaded.device, dt: 1 / 120, iterations: 10 });
  const world = await World.create({ device: byHand.device, dt: 1 / 120, iterations: 10, maxBodies: 6, gravity: G });
  try {
    // By hand, from the spec's numbers, in the loader's order (bodies, then joints)
    const bodies = spec.bodies.map((s) => {
      const common = {
        position: s.position, rotation: s.rotation, velocity: s.velocity, angularVelocity: s.angularVelocity, friction: s.friction,
        ...(s.mass > 0 ? { massProperties: { mass: s.mass, moments: s.inertia } } : { fixed: true }),
        ...(s.group !== undefined ? { group: s.group } : {}), ...(s.collidesWith !== undefined ? { collidesWith: s.collidesWith } : {}),
        ...(s.gravityScale !== undefined ? { gravityScale: s.gravityScale } : {}), ...(s.damping ? { damping: s.damping } : {}),
      };
      const r = s.size[0] / 2;
      const body = (s.shape === 'sphere' ? world.addSphere({ ...common, radius: r }) : s.shape === 'capsule' ? world.addCapsule({ ...common, radius: r, halfLength: s.size[1] / 2 - r }) : world.addBox({ ...common, size: s.size }))!;
      if (s.allowSleep === false) body.allowSleep = false;
      return body;
    });
    const [fixed, limited, free, servo, hard] = spec.constraints as [JointSpec3D, JointSpec3D, JointSpec3D, HingeSpec3D, HingeSpec3D];
    const st = (j: JointSpec3D) => ({ ...j.swingTwist!, twist: j.swingTwist!.twist?.map((x, k) => x ?? (k ? Infinity : -Infinity)) as [number, number] | undefined });
    world.addJoint(bodies[0], bodies[1], { type: 'fixed', anchorA: fixed.anchorA, anchorB: fixed.anchorB, rest: fixed.rest!, breakTorque: fixed.fractureTorque, yieldTorque: fixed.yieldTorque, breakBend: fixed.breakBend! });
    world.addJoint(bodies[1], bodies[2], { type: 'ball', anchorA: limited.anchorA, anchorB: limited.anchorB, rest: limited.rest!, breakTorque: limited.fractureTorque, swingTwist: st(limited) });
    world.addJoint(bodies[2], bodies[3], { type: 'ball', anchorA: free.anchorA, anchorB: free.anchorB, rest: free.rest!, swingTwist: st(free) });
    world.addJoint(bodies[3], bodies[4], { type: 'hinge', anchorA: servo.anchorA, anchorB: servo.anchorB, axisA: servo.axisA, rest: servo.rest, limits: [servo.limits![0]!, servo.limits![1]!], motor: servo.motor as Any, breakTorque: servo.fractureTorque });
    world.addJoint(bodies[4], bodies[5], { type: 'hinge', anchorA: hard.anchorA, anchorB: hard.anchorB, axisA: hard.axisA, rest: hard.rest, motor: hard.motor as Any });
    loaded.writes.length = byHand.writes.length = 0;
    for (let i = 0; i < 3; i++) {
      scene.step();
      world.step();
    }
    assert.ok(loaded.writes.length > 10, `${loaded.writes.length} writes`);
    assert.deepEqual(loaded.writes, byHand.writes);
    console.log(`version 4 World.load against by hand: ${loaded.writes.length} buffer writes over 3 steps, identical`);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});

test('a position-motored hinge turned past a half turn is refused: a loaded hinge starts within one', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4, gravity: G });
  try {
    const a = world.addBox({ size: [1, 1, 1], fixed: true })!;
    const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
    const j = world.addJoint(a, b, { type: 'hinge', anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0], axisA: [1, 0, 0], motor: { type: 'position', targetAngle: 7, maxTorque: 5 } });
    assert.equal(world.describe().version, 4, 'at angle 0');
    // As a readback that found the hinge two turns round would set it
    j.updateHinge({ angle: 4 * Math.PI + 0.5, angularVelocity: 0, atLimit: false, motorTorque: 0 });
    assert.throws(() => world.describe(), (e: Any) => e instanceof World.DescribeError && e.gaps.length === 1 && /has turned 13\.06\d* rad, past a half turn, with a position motor/.test(e.message));
    j.setMotor({ type: 'velocity', speed: 1, maxTorque: 5 });
    assert.equal(world.describe().version, 3, 'a velocity motor does not count turns');
  } finally {
    world.destroy();
  }
});
