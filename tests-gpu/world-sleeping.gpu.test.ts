// Island sleeping through the World (STE-3332 S3 part 2, docs/SLEEPING_AND_DISPATCH_DESIGN.md §5):
// WorldOptions.sleep, Body.sleeping / wake / allowSleep, capabilities.nativeSleeping, World.readSleep and
// the sleep read folded into the counters readback, a wake on every World command that changes what a
// sleeping body rests on or is tied to, what read() and querySnapshot() show, static meshes, particles
// and cloth, and the contact events contract while S4 is not done. Bounds are stated before measuring,
// for the M4 Max only (docs/FINDINGS.md 2026-12-03 "GPU sleeping through the World").

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { type Body, type ContactEvent, World, type WorldOptions } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
const bits = (v: ArrayLike<number>) => Array.from(new Uint32Array(Float32Array.from(v).buffer));
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Step until the World's own sleep read (every 10 steps) finds nothing awake; the step, or -1. */
async function settle(world: World, limit = 1200): Promise<number> {
  for (let i = 1; i <= limit; i++) {
    world.step();
    if (i % 10 === 0 && (await world.readSleep()).awake === 0) return i;
  }
  return -1;
}

/** A ground box and a column of n unit boxes on it (y up). */
function column(world: World, n = 5, x = 0): Body[] {
  return Array.from({ length: n }, (_, i) => world.addBox({ size: [1, 1, 1], position: [x, 0.5 + i, 0] })!);
}
async function stackWorld(device: GPUDevice, extra: Partial<WorldOptions> = {}): Promise<{ world: World; ground: Body; boxes: Body[] }> {
  const world = await World.create({ device, maxBodies: 64, sleep: true, ...extra });
  const ground = world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true })!;
  return { world, ground, boxes: column(world) };
}

gpuTest('World sleep: a stack falls asleep, Body.sleeping says so, poses freeze and the World stops encoding steps', async (device) => {
  const { world, boxes } = await stackWorld(device);
  assert.equal(world.capabilities.nativeSleeping, true);
  assert.equal(world.sleepStats, null);
  assert.ok(boxes.every((b) => !b.sleeping), 'nothing read yet');
  const at = await settle(world);
  console.log(`stack of 5 (World defaults): asleep at step ${at}`);
  assert.ok(at > 0 && at <= 300, `asleep at ${at} (stated: within 300 steps)`);
  assert.ok(boxes.every((b) => b.sleeping));
  assert.equal(world.sleepStats!.sleeping, 5);
  const before = await world.read();
  const poses = boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]);
  const skipped = world.solver.skippedSteps;
  steps(world, 60);
  const after = await world.read();
  assert.equal(after.step, before.step + 60);
  // Asleep, every pose is the same to the bit, every velocity zero; the steps were not encoded
  assert.deepEqual(boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]), poses);
  assert.ok(boxes.every((b) => b.velocity.every((v) => v === 0) && b.angularVelocity.every((v) => v === 0)));
  assert.ok(world.solver.skippedSteps - skipped >= 50, `skipped ${world.solver.skippedSteps - skipped} of 60`);
  // A query snapshot sees the sleeping bodies where they sleep, as read() does
  const snapshot = await world.querySnapshot();
  const hit = snapshot.raycast({ origin: [0, 10, 0], direction: [0, -1, 0] });
  assert.equal(hit?.body, boxes[4]);
  assert.ok(Math.abs(hit!.distance - (10 - boxes[4].position[1] - 0.5)) < 1e-5);
  assert.deepEqual(snapshot.overlap({ type: 'sphere', radius: 0.1 }, { position: boxes[2].position }).hits.map((h) => h.body), [boxes[2]]);
  snapshot.dispose();
  world.destroy();
});

gpuTest('World sleep: a World made without sleep compiles what it did, and the sleep API is harmless on it', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] })!;
  assert.equal(world.capabilities.nativeSleeping, false);
  assert.equal(world.solver.sleeping, false);
  box.wake();
  box.allowSleep = false;
  assert.equal(box.allowSleep, false);
  steps(world, 20);
  assert.equal(box.sleeping, false);
  assert.equal(world.sleepStats, null);
  await assert.rejects(world.readSleep(), /made without sleep/);
  world.destroy();
});

gpuTest('World sleep: refused with fixed storage and SDF collisions, bad thresholds refused before anything is made', async (device) => {
  const fixed = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 64, hullVec4s: 4096 } as const;
  await assert.rejects(World.create({ device, maxBodies: 8, sleep: true, storage: fixed }), /sleep is refused with storage.growth 'fixed'/);
  for (const bad of [{ linear: -1, angular: 0.05, time: 0.5 }, { linear: 0.05, angular: 0.05 }, { linear: 0.05, angular: 0.05, time: 0.5, quorum: 2 }, 'yes', 1]) {
    await assert.rejects(World.create({ device, maxBodies: 8, sleep: bad as never }), /sleep/, JSON.stringify(bad));
  }
  const world = await World.create({ device, maxBodies: 8, sleep: { linear: 0.05, angular: 0.05, time: 0.5 } });
  assert.deepEqual(world.solver.sleepParams, { linear: 0.05, angular: 0.05, time: 0.5, smooth: undefined, depth: undefined, quorum: undefined, warm: undefined });
  await assert.rejects(world.enableSdfCollisions(), /SDF collisions are refused in a World made with sleep/);
  world.destroy();
});

// --- Wakes -------------------------------------------------------------------------------------

/**
 * Every World command that changes what a sleeping body rests on, is tied to or carries: on a sleeping
 * stack, the command, then two steps (the island wakes at the step's start), then a sleep read: the
 * island is awake, and `effect` checks the command took (an impulse is not lost to the zero mass a
 * sleeping record holds).
 */
gpuTest('World sleep: every World command that changes a sleeping island wakes it, and takes effect', async (device) => {
  const cases: [string, (w: { world: World; ground: Body; boxes: Body[] }) => unknown, (w: { world: World; ground: Body; boxes: Body[] }) => void][] = [
    ['Body.wake', ({ boxes }) => boxes[2].wake(), () => {}],
    ['applyImpulse', ({ boxes }) => boxes[4].applyImpulse([2, 0, 0]), ({ boxes }) => assert.ok(boxes[4].velocity[0] > 1, `vx ${boxes[4].velocity[0]}`)],
    ['applyAngularImpulse', ({ boxes }) => boxes[4].applyAngularImpulse([0, 1, 0]), ({ boxes }) => assert.ok(Math.abs(boxes[4].angularVelocity[1]) > 0.5, `wy ${boxes[4].angularVelocity[1]}`)],
    ['applyForce', ({ boxes }) => boxes[4].applyForce([0, 200, 0]), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 1, `vy ${boxes[4].velocity[1]}`)],
    ['set velocity', ({ boxes }) => boxes[4].set({ velocity: [0, 3, 0] }), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 2, `vy ${boxes[4].velocity[1]}`)],
    ['set position', ({ boxes }) => boxes[4].set({ position: [0, 8, 0] }), ({ boxes }) => assert.ok(boxes[4].position[1] > 7.5)],
    ['reset', ({ boxes }) => boxes[3].reset({ velocity: [1, 0, 0] }), ({ boxes }) => assert.ok(boxes[3].velocity[0] > 0.5)],
    ['remove the bottom box', ({ boxes }) => boxes[0].remove(), ({ boxes }) => assert.ok(boxes[1].velocity[1] < -0.1, `vy ${boxes[1].velocity[1]}`)],
    ['disable the bottom box', ({ boxes }) => boxes[0].setEnabled(false), ({ boxes }) => assert.ok(boxes[1].velocity[1] < -0.1)],
    ['the ground stops colliding', ({ ground }) => ground.setCollisionGroups(2, 2), ({ boxes }) => assert.ok(boxes[0].velocity[1] < -0.1)],
    ['the ground removed', ({ ground }) => ground.remove(), ({ boxes }) => assert.ok(boxes[0].velocity[1] < -0.1)],
    ['the ground set elsewhere', ({ ground }) => ground.set({ position: [0, -0.5, 30] }), ({ boxes }) => assert.ok(boxes[0].velocity[1] < -0.1)],
    ['setFixed false on the ground', ({ ground }) => ground.setFixed(false), ({ ground }) => assert.ok(ground.velocity[1] < -0.1)],
    ['setGravityScale', ({ boxes }) => boxes[4].setGravityScale(-1), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 0.1)],
    ['setDamping', ({ boxes }) => boxes[4].setDamping({ linear: 1, angular: 1 }), () => {}],
    ['setSensor on the bottom box', ({ boxes }) => boxes[0].setSensor(true), ({ boxes }) => assert.ok(boxes[1].velocity[1] < -0.1)],
    ['reportContacts', ({ boxes }) => (boxes[4].reportContacts = true), () => {}],
    ['reportContacts on the ground', ({ ground }) => (ground.reportContacts = true), () => {}],
    ['Body.wake on the ground', ({ ground }) => ground.wake(), () => {}],
    ['allowSleep false', ({ boxes }) => (boxes[1].allowSleep = false), () => {}],
    ['a joint to a sleeping box', ({ world, boxes }) => world.addJoint(boxes[4], world.addBox({ size: [1, 1, 1], position: [1, 4.5, 0] })!, { anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0] }), ({ boxes }) => assert.ok(Math.abs(boxes[4].velocity[1]) > 0.01)],
    ['a world joint on a sleeping box', ({ world, boxes }) => world.addWorldJoint(boxes[4], { anchorWorld: [0, 7, 0] }), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 0.01)],
    ['gravity changed', ({ world }) => (world.gravity = [0, 9.81, 0]), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 0.1)],
    ['a fixed paddle moved into it', ({ world }) => {
      const paddle = world.addBox({ size: [1, 1, 1], position: [-3, 0.5, 0], fixed: true })!;
      return paddle;
    }, () => {}],
    ['a box dropped on it', ({ world }) => world.addBox({ size: [1, 1, 1], position: [0, 6.2, 0], velocity: [0, -3, 0] }), () => {}],
  ];
  for (const [name, command, effect] of cases) {
    const w = await stackWorld(device);
    // The paddle (fixed) is added before the stack sleeps, then moved into it
    const paddle = name.startsWith('a fixed paddle') ? (command(w) as Body) : null;
    const at = await settle(w.world);
    assert.ok(at > 0, `${name}: the stack slept`);
    steps(w.world, 20); // and stayed asleep, the World quiescent
    if (paddle) paddle.moveTo([-0.9, 0.5, 0]);
    else command(w);
    // A box dropped from 0.7 m above the stack's top reaches it in about 12 steps (and then wakes it)
    steps(w.world, name.startsWith('a box dropped') ? 20 : paddle ? 8 : 2);
    const r = await w.world.readSleep();
    await w.world.read();
    const live = w.boxes.filter((b) => b.alive && b.enabled);
    assert.ok(live.some((b) => !b.sleeping), `${name}: awake (${r.awake} awake, ${r.sleeping} asleep)`);
    assert.ok(live.every((b) => !b.sleeping), `${name}: the whole island awake`);
    effect(w);
    if (name === 'allowSleep false') {
      steps(w.world, 240);
      await w.world.readSleep();
      assert.ok(w.boxes.every((b) => !b.sleeping), 'allowSleep false: still awake 4 s later');
      w.boxes[1].allowSleep = true;
      assert.ok((await settle(w.world)) > 0, 'allowSleep true again: asleep');
    }
    w.world.destroy();
  }
});

gpuTest('World sleep: a wake leaves other islands asleep, and a woken stack falls asleep again', async (device) => {
  const world = await World.create({ device, maxBodies: 64, sleep: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const left = column(world, 4, -5);
  const right = column(world, 4, 5);
  assert.ok((await settle(world)) > 0);
  left[3].applyImpulse([0, 0, 0.5]);
  steps(world, 2);
  await world.readSleep();
  assert.ok(left.every((b) => !b.sleeping) && right.every((b) => b.sleeping));
  assert.ok((await settle(world)) > 0, 'asleep again');
  assert.ok([...left, ...right].every((b) => b.sleeping));
  world.destroy();
});

gpuTest('World sleep: Body.sleeping is the last read, and a body added since reads false', async (device) => {
  const { world, boxes } = await stackWorld(device);
  assert.ok((await settle(world)) > 0);
  boxes[0].wake();
  steps(world, 2);
  assert.equal(boxes[0].sleeping, true, 'the last read: still asleep there');
  await world.readSleep();
  assert.equal(boxes[0].sleeping, false);
  // Removed, and its slot reused by a new body: the new one reads false until a read covers it
  assert.ok((await settle(world)) > 0);
  const slot = boxes[2].index;
  boxes[2].remove();
  const added = world.addBox({ size: [0.2, 0.2, 0.2], position: [8, 0.1, 8] })!;
  assert.equal(added.index, slot);
  assert.equal(added.sleeping, false);
  assert.equal(boxes[2].sleeping, false, 'a removed body reads false');
  world.destroy();
});

// --- Warm wake and determinism through the World -------------------------------------------------

gpuTest('World sleep: woken after 1 or 40 asleep steps, the stack resumes the same to the bit; two Worlds agree', async (device) => {
  const run = async (asleepFor: number) => {
    const { world, boxes } = await stackWorld(device);
    const at = await settle(world);
    steps(world, asleepFor);
    boxes[4].applyImpulse([0.5, 0, 0]);
    steps(world, 90);
    await world.read();
    const out = { at, poses: boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]) };
    world.destroy();
    return out;
  };
  const a = await run(1);
  const b = await run(40);
  const c = await run(40);
  assert.equal(a.at, b.at);
  assert.deepEqual(b, c, 'two Worlds of the same commands: same sleep step and poses');
  assert.deepEqual(a.poses, b.poses, 'woken after 1 or 40 asleep steps: the same trajectory');
});

// --- Static meshes -----------------------------------------------------------------------------

/** Spheres resting on a triangulated floor (a static mesh), each alone, and a box column. */
async function meshWorld(device: GPUDevice, sleep: boolean) {
  const world = await World.create({ device, maxBodies: 32, sleep });
  world.addStaticMesh(gridMesh(20, 20, 0.5, () => 0, true), { friction: 0.6 });
  const balls = [-2, 0, 2].map((x) => world.addSphere({ radius: 0.25, position: [x, 0.24, 0], friction: 0.6 })!);
  if (!sleep) for (const b of balls) b.allowSleep = false;
  return { world, balls };
}

gpuTest('World sleep on a static mesh: spheres resting on it sleep, stay frozen, warm-wake and wake on contact', async (device) => {
  const { world, balls } = await meshWorld(device, true);
  const at = await settle(world, 1200);
  console.log(`spheres on a static mesh: asleep at step ${at}, ${world.sleepStats!.parkedManifolds} manifolds parked`);
  assert.ok(at > 0, 'asleep');
  assert.ok(world.sleepStats!.parkedManifolds >= 3, 'their mesh manifolds parked (warm wake)');
  await world.read();
  const slept = balls.map((b) => b.position);
  steps(world, 60);
  await world.read();
  assert.deepEqual(balls.map((b) => bits(b.position)), slept.map(bits), 'frozen on the mesh');
  // Warm wake: the middle ball woken (wake) and left alone stays where it slept (no sink, no jolt)
  balls[1].wake();
  steps(world, 60);
  await world.read();
  const moved = dist(balls[1].position, slept[1]);
  console.log(`woken on the mesh: moved ${(moved * 1000).toFixed(3)} mm in 60 steps, height ${balls[1].position[1].toFixed(5)}`);
  assert.ok(moved < 0.002, `woken ball moved ${moved} (stated: under 2 mm)`);
  // Contact: a ball dropped onto the left one wakes it
  assert.ok((await settle(world)) > 0, 'asleep again');
  world.addSphere({ radius: 0.25, position: [-2, 1.2, 0], velocity: [0, -2, 0] });
  steps(world, 12);
  await world.readSleep();
  assert.equal(balls[0].sleeping, false, 'woken by the dropped ball');
  assert.equal(balls[2].sleeping, true, 'the far ball sleeps on');
  world.destroy();
});

gpuTest('World sleep on a static mesh: woken after 1 or 40 asleep steps, a rolled sphere follows the same path to the bit', async (device) => {
  const run = async (asleepFor: number) => {
    const { world, balls } = await meshWorld(device, true);
    const at = await settle(world);
    steps(world, asleepFor);
    balls[1].applyImpulse([0.3, 0, 0.1]);
    steps(world, 120);
    await world.read();
    const out = { at, pose: [...bits(balls[1].position), ...bits(balls[1].rotation)] };
    world.destroy();
    return out;
  };
  const a = await run(1);
  const b = await run(40);
  assert.ok(a.at > 0);
  assert.deepEqual(a.pose, b.pose);
});

// --- Particles and cloth -----------------------------------------------------------------------

gpuTest('World sleep with particles and cloth: they never sleep, and keep what they rest on awake; other islands sleep', async (device) => {
  const world = await World.create({ device, maxBodies: 16, maxParticles: 512, sleep: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const under = world.addBox({ size: [1, 1, 1], position: [-4, 0.5, 0] })!;
  const draped = world.addBox({ size: [1.5, 1, 1.5], position: [4, 0.5, 0] })!;
  const alone = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 6] })!;
  world.addParticles({ positions: [-4, 1.06, 0], radius: 0.05 });
  const sheet = new THREE.PlaneGeometry(1, 1, 8, 8);
  sheet.rotateX(-Math.PI / 2);
  sheet.translate(4, 1.1, 0);
  world.addCloth(sheet, { stretch: 1e3, density: 0.2, thickness: 0.01 });
  steps(world, 600);
  const r = await world.readSleep();
  console.log(`particles and cloth: ${r.awake} awake, ${r.sleeping} asleep after 600 steps`);
  assert.equal(alone.sleeping, true, 'the box alone sleeps');
  assert.equal(under.sleeping, false, 'a particle rests on it: awake');
  assert.equal(draped.sleeping, false, 'cloth drapes it: awake');
  world.destroy();
});

// --- Contact events while S4 is not done ---------------------------------------------------------

gpuTest('World sleep, contact events (S4 not done): a pair ends when its island falls asleep and begins again when it wakes', async (device) => {
  const world = await World.create({ device, maxBodies: 8, sleep: true });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, reportContacts: true });
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.6, 0] })!;
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  assert.ok((await settle(world)) > 0);
  await world.read();
  const kinds = () => events.map((e) => e.type);
  assert.deepEqual(kinds(), ['begin', 'end'], 'the landing begins, falling asleep ends it');
  box.wake();
  steps(world, 3);
  await world.read();
  assert.deepEqual(kinds(), ['begin', 'end', 'begin'], 'woken, still touching: it begins again');
  world.destroy();
});
