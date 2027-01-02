// STE-4517. G7's original 600 steps, ten iterations and hard ball joints.
// Keep all four controls, including the two known failures on the original solver.
import assert from 'node:assert/strict';
import { loadScene, RATIOS } from '../tools/stability-core.ts';
import { traceChain } from '../tools/chain-load.ts';
import { World, type Body, type Joint, type JointOptions } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

for (const gravityWarmStart of [false, true]) gpuTest(
  `G7 suspended loads with gravityWarmStart=${gravityWarmStart}`, async device => {
    for (const ratio of RATIOS) {
      const result = await traceChain(device, ratio, { gravityWarmStart });
      const { verdict, metrics, worst, tipStep, firstGap, firstTip, lastGap, initial, final } = result;
      const label = `chain ${ratio}× support=${gravityWarmStart}`;
      console.log(label, verdict, JSON.stringify({ ...metrics, worst, tipStep, firstGap, firstTip, lastGap,
        firstN: initial[0], lastN: final[0] }));
      assert.deepEqual(result.unknown, [], label);
      assert.equal(metrics.outsideFloor, 0, label);
      assert.equal(metrics.floorFraction, 0, label);
      assert.ok(!result.failed.includes('finalSpeed'), label);
      if (ratio <= 10 || gravityWarmStart) assert.equal(verdict, 'pass', label);
      if (!gravityWarmStart) {
        // The untouched G7 witnesses. A change calls for requalification.
        if (ratio >= 100) assert.deepEqual(result.failed, ['jointGap', 'tip'], label);
        continue;
      }
      const scene = loadScene('chain-heavy', ratio);
      let weight = 0;
      for (let j = scene.joints!.length - 1; j >= 0; j--) {
        weight += Math.abs(scene.gravity) * scene.bodies[scene.joints![j].b].mass;
        for (const force of [initial[j], final[j]]) {
          assert.ok(Math.abs(force - weight) < 0.001 * weight, `${label} joint ${j + 1} carries ${force} N vs ${weight} N`);
        }
      }
    }
  });

// A 40 kg load on nineteen 40 g links. Use the public y-up path and flip
// alternate joint endpoints to test the sign as well as the magnitude.
function hang(world: World, { n = 20, tilt = 0, ratio = 1000, at = -1, joint = {} }:
  { n?: number; tilt?: number; ratio?: number; at?: number; joint?: JointOptions } = {}) {
  const pivot = world.addBox({ size: [0.2, 1, 0.2], position: [0, 10.5, 0], fixed: true })!;
  const bodies: Body[] = [], joints: Joint[] = [];
  for (let i = 0; i < n; i++) {
    const body = world.addBox({
      size: [0.2, 1, 0.2], density: i === n - 1 ? ratio : 1,
      position: [(i + 0.5) * Math.sin(tilt), 10 - (i + 0.5) * Math.cos(tilt), 0],
      rotation: [0, 0, Math.sin(tilt / 2), Math.cos(tilt / 2)],
    })!;
    const above = bodies.at(-1) ?? pivot;
    const y = i % 2 ? 0.5 : -0.5;
    joints.push(world.addJoint(i % 2 ? body : above, i % 2 ? above : body, {
      type: 'ball', anchorA: [0, y, 0], anchorB: [0, -y, 0], ...(i === at ? joint : {}),
    })!);
    bodies.push(body);
  }
  return { pivot, bodies, joints, tip: bodies.at(-1)! };
}

async function advance(world: World, count = 1) {
  for (let i = 0; i < count; i++) world.step();
  await world.read();
  await world.readJoints();
  if (world.error) throw world.error;
}

function suspended(device: GPUDevice, gravityWarmStart = true) {
  return World.create({ device, gravity: [0, -10, 0], dt: 1 / 60, iterations: 10, maxBodies: 32, gravityWarmStart });
}

// A world anchor has no fixed body slot. If the walk exceeds 64 links
// or encounters a separate anchor policy it must leave every row alone.
gpuTest('world anchors carry 64 links and skip longer paths and inertial-hard rows', async device => {
  async function first(n: number, policy: 'legacy' | 'inertial-hard', gravityWarmStart: boolean) {
    const world = await World.create({ device, gravity: [0, -10, 0], dt: 1 / 60, iterations: 1,
      maxBodies: n + 1, gravityWarmStart });
    try {
      const { pivot, bodies, joints } = hang(world, { n });
      pivot.remove();
      world.addWorldJoint(bodies[0], { anchorWorld: [0, 10, 0], anchorBody: [0, 0.5, 0], policy });
      await advance(world);
      return { speed: bodies.map(b => Math.hypot(...b.velocity)), load: joints.slice(1).map(j => j.force.linear) };
    } finally { world.destroy(); }
  }
  const supported = await first(64, 'legacy', true);
  assert.ok(supported.speed.every(v => v < 0.001));
  supported.load.forEach((f, i) => assert.ok(Math.abs(f - (400 + (62 - i) * 0.4)) < 0.01, `joint ${i + 2}: ${f} N`));
  for (const [n, policy] of [[65, 'legacy'], [6, 'inertial-hard']] as const) {
    const control = await first(n, policy, false);
    assert.ok(control.speed.at(-1)! > 0.1);
    assert.deepEqual(await first(n, policy, true), control);
  }
});

// With the weight already supported, a horizontal impulse of 40 N s gives
// the payload about 1 m/s. A 19.5 m pendulum turns near 2.2 s and returns
// through centre near 4.4 s. Enough room here for all the links to flex.
gpuTest('a suspended load swings freely after an impulse', async device => {
  const world = await suspended(device);
  try {
    const { tip } = hang(world);
    await advance(world);
    tip.applyImpulse([40, 0, 0]);
    await advance(world);
    const initial = tip.velocity[0];
    await advance(world, 119);
    const [reach, height] = tip.position;
    await advance(world, 180);
    const [back] = tip.position;
    console.log('suspended swing', { initial, reach, height, back });
    assert.ok(initial > 0.98 && initial <= 1.01, 'impulse response preserves payload mass');
    assert.ok(reach > 1.2 && reach < 1.55 && height > -9.5 && height < -9.4, 'rises toward turning point');
    assert.ok(back < -0.2 && tip.velocity[0] < -0.6, 'returns through centre');
  } finally { world.destroy(); }
});

// Cutting a joint immediately restores contact between the two touching
// links. There must be no residual 400 N tug on either side of the cut.
for (const cut of [0, 10, 19] as const) gpuTest(`suspended load releases at joint ${cut + 1}`, async device => {
  const world = await suspended(device);
  try {
    const { bodies, joints } = hang(world);
    await advance(world);
    assert.ok(Math.abs(joints[0].force.linear - 407.6) < 0.1);
    joints[cut].remove();
    let peak = 0;
    for (let step = 1; step <= 12; step++) {
      await advance(world);
      for (const [i, body] of bodies.entries()) {
        const [x, y, z] = body.velocity;
        const error = Math.hypot(x, y + (i < cut ? 0 : step / 6), z);
        peak = Math.max(peak, error);
      }
      if (cut) assert.ok(Math.abs(joints[0].force.linear - cut * 0.4) < 0.1, 'only light links remain');
      if (cut < 19) assert.ok(joints.at(-1)!.force.linear < 0.5, 'tension released on the first free step');
    }
    console.log('suspended cut', { cut, peak });
    assert.ok(peak < 0.002, `max velocity error ${peak} m/s`);
  } finally { world.destroy(); }
});

gpuTest('suspended loads follow per-body and world gravity changes, including zero', async device => {
  const world = await suspended(device);
  try {
    const { bodies, tip, joints } = hang(world);
    for (const [scale, g] of [[1, -10], [0.5, -10], [0, -10], [1, -20], [1, 0], [1, 10]]) {
      tip.setGravityScale(scale);
      world.gravity = [0, g, 0];
      await advance(world);
      const expected = (0.76 + 40 * scale) * Math.abs(g);
      assert.ok(Math.abs(joints[0].force.linear - expected) < 0.05, `${scale} × ${g}, expected ${expected} N`);
      assert.ok(bodies.every(b => Math.hypot(...b.velocity) < 0.001));
    }
  } finally { world.destroy(); }
});

// A tilted chain is released from rest, so the moment check has to reject
// it even on its first step. No row can change if a later row fails.
gpuTest('gravityWarmStart leaves a free swing and partially ineligible strands unchanged', async device => {
  async function sample(on: boolean, kind: 'tilted' | 'fixed' | 'breakable' | 'fork') {
    const world = await suspended(device, on);
    try {
      const joint: JointOptions = kind === 'fixed' ? { type: 'fixed' } :
        kind === 'breakable' ? { breakForce: 100, breakOnPull: true } : {};
      const { bodies, tip, joints } = hang(world, { n: 6, ratio: 10, tilt: kind === 'tilted' ? 0.4 : 0, at: 1, joint });
      if (kind === 'fork') {
        const side = world.addBox({ size: [0.2, 1, 0.2], position: [1, 8.5, 0] })!;
        world.addJoint(bodies[1], side, { type: 'ball', anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0] });
      }
      const frames = [];
      for (const count of kind === 'tilted' ? [1, 29, 30, 30, 30] : [1]) {
        await advance(world, count);
        frames.push([...bodies.flatMap(b => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity]),
          ...joints.map(j => j.force.linear)]);
      }
      if (kind === 'tilted') assert.ok(tip.position[0] < -1, 'crossed the vertical');
      return frames;
    } finally { world.destroy(); }
  }
  for (const kind of ['tilted', 'fixed', 'breakable', 'fork'] as const) {
    assert.deepEqual(await sample(true, kind), await sample(false, kind), kind);
  }
});

// The two free bodies must accelerate together even though gravity acts
// only on the heavier one. One iteration exposes the initial prediction.
gpuTest('a released chain balances unequal gravity scales without an internal kick', async device => {
  const world = await World.create({ device, gravity: [0, -10, 0], maxBodies: 4,
    gravityWarmStart: true, iterations: 1, dt: 1 / 60 });
  try {
    const { pivot, bodies, joints, tip } = hang(world, { n: 2, ratio: 3 });
    bodies[0].setGravityScale(0);
    tip.setGravityScale(2);
    await advance(world);
    assert.ok(Math.abs(joints[1].force.linear - 2.4) < 0.01);
    pivot.remove();
    await advance(world);
    // 2.4 N / 0.16 kg = 15 m/s². The link carries 0.04 kg × 15 m/s².
    for (const b of bodies) assert.ok(Math.abs(b.velocity[1] + 0.25) < 0.0001, b.velocity.join(', '));
    assert.ok(Math.abs(joints[1].force.linear - 0.6) < 0.01, String(joints[1].force.linear));
  } finally { world.destroy(); }
});

// Early in a swing the cut still leaves a tilted contact. Later the
// pieces are already clear. Restore in motion so this covers the saved
// warm start as well as losing the payload.
for (const step of [1, 120]) gpuTest(`moving chain drops the payload at swing step ${step}`, async device => {
  const world = await suspended(device);
  try {
    const { bodies, tip, joints } = hang(world);
    await advance(world);
    tip.applyImpulse([40, 0, 0]);
    await advance(world, step);
    const before = tip.velocity[1];
    assert.ok(joints[0].force.linear > 390);
    const snapshot = await world.save();
    await advance(world, 2);
    await world.restore(snapshot);
    joints[18].remove();
    let peak = 0;
    for (let i = 1; i <= 12; i++) {
      await advance(world);
      const force = joints[0].force.linear;
      assert.ok(force > 5 && force < 10, `step ${i} carried ${force} N for 0.72 kg`);
      assert.ok(Math.abs(tip.velocity[1] - (before - i / 6)) < 0.01, 'payload accelerates under gravity');
      peak = Math.max(peak, ...bodies.slice(0, 18).map(b => Math.hypot(...b.velocity)));
    }
    assert.ok(peak < 1.05, `unexpected recoil ${peak} m/s`);
  } finally { world.destroy(); }
});

gpuTest('a fixed support carries a box and a chain while particles fall and a hinge moves', async device => {
  const world = await World.create({ device, gravity: [0, -10, 0], dt: 1 / 60, iterations: 10,
    gravityWarmStart: true, maxBodies: 32, maxParticles: 4, positionPrecision: 'compensated',
    startAtRestHeldUp: 'loose', joints: { holdYield: true }, units: { length: 0.5, mass: 0.04 } });
  try {
    const { pivot, joints, tip } = hang(world);
    const box = world.addBox({ size: [0.2, 1, 0.2], position: [0, 11.5, 0], density: 1000,
      contactForceThreshold: 0 })!;
    let reaction = 0;
    world.onContactForce(e => {
      if (e.a === box || e.b === box) reaction = e.force;
    });
    const particle = world.addParticles({ positions: [4, 0, 0], radius: 0.05 })!;
    await advance(world);
    // Adding the first hinge recompiles warmStartJoints after it has
    // already seeded the ball joints. All three support paths share the pivot.
    const arm = world.addBox({ position: [1, 10.5, 0], size: [2, 0.1, 0.1] })!;
    world.addJoint(pivot, arm, { type: 'hinge', axisA: [0, 0, 1], anchorB: [-1, 0, 0] });
    await advance(world, 5);
    assert.ok(Math.abs(joints[0].force.linear - 407.6) < 0.1);
    assert.ok(Math.abs(tip.position[1] + 9.5) < 0.0001);
    assert.ok(Math.abs(reaction - 400) < 0.5, `box reaction ${reaction} N`);
    assert.ok(Math.abs(particle.velocities[1] + 1) < 0.001);
    assert.ok(arm.velocity[1] < -0.1);
  } finally { world.destroy(); }
});

// The payload only touches the links above it after the lower cut.
// Removing the pivot too leaves two separately accelerating free pieces.
gpuTest('two loose pieces keep their own gravity across a restored contact', async device => {
  const world = await World.create({ device, gravity: [0, -10, 0], dt: 1 / 60, iterations: 1,
    maxBodies: 4, gravityWarmStart: true });
  try {
    const { bodies, joints, pivot, tip } = hang(world, { n: 3, ratio: 1 });
    bodies[0].setGravityScale(0);
    bodies[1].setGravityScale(0);
    await advance(world);
    pivot.remove();
    joints[2].remove();
    await advance(world);
    assert.ok(Math.abs(tip.velocity[1] + 1 / 6) < 0.0001);
    for (const b of bodies.slice(0, 2)) assert.ok(Math.abs(b.velocity[1]) < 0.0001, String(b.velocity[1]));
    assert.ok(joints[1].force.linear < 0.001);
  } finally { world.destroy(); }
});

gpuTest('a cut on the step gravity vanishes releases all tension', async device => {
  const world = await suspended(device);
  try {
    const { joints, bodies } = hang(world);
    await advance(world);
    world.gravity = [0, 0, 0];
    joints[10].remove();
    await advance(world);
    assert.ok(joints[0].force.linear < 0.01, String(joints[0].force.linear));
    assert.ok(joints.at(-1)!.force.linear < 0.01);
    assert.ok(bodies.every(b => Math.hypot(...b.velocity) < 0.001));
  } finally { world.destroy(); }
});

gpuTest('after unloading at rest the remaining links swing like a fresh chain', async device => {
  async function reach(cut: boolean) {
    const world = await suspended(device);
    try {
      const { bodies, joints } = hang(world, { n: cut ? 20 : 10, ratio: cut ? 1000 : 1 });
      await advance(world);
      if (cut) joints[10].remove();
      await advance(world);
      bodies[9].applyImpulse([0.04, 0, 0]);
      await advance(world, 90);
      return bodies[9].position[0];
    } finally { world.destroy(); }
  }
  const fresh = await reach(false), unloaded = await reach(true);
  assert.ok(fresh > 0.1 && Math.abs(fresh - unloaded) < 0.001, `fresh ${fresh}, unloaded ${unloaded}`);
});
