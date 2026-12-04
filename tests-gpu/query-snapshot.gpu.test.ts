// World.querySnapshot (STE-3344) through a real World on Dawn: the step stamp, agreement with the
// GPU's own raycast at the same step, kinematic and removed bodies, subsets, particles, and age.
// The CPU agreement with brute force is in tests/query-snapshot.test.ts.

import assert from 'node:assert/strict';
import { convexHull, QuerySnapshotStaleError, World, type Body } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};

gpuTest('querySnapshot: snap.step is the read\'s stamp, and age counts the steps since', async (device) => {
  const world = await World.create({ device, maxBodies: 16 });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const box = world.addBox({ size: [1, 1, 1], position: [0, 2, 0] })!;
  steps(world, 7);
  const read = await world.read();
  const y7 = box.position[1];
  const snap = await world.querySnapshot();
  assert.equal(read.step, 7);
  assert.equal(snap.step, read.step);
  assert.equal(snap.age(world), 0);
  assert.equal(snap.bodyCount, 2);
  // A read in flight is shared when it holds every body: the same stamp
  steps(world, 3);
  const [shared, again] = await Promise.all([world.read(), world.querySnapshot()]);
  assert.equal(again.step, shared.step);
  assert.equal(again.step, 10);
  steps(world, 5);
  assert.equal(snap.age(world), 8);
  assert.equal(again.age(world), 5);
  // The snapshot is a copy: the box has fallen since, and it still answers where the box was at step 7
  await world.read();
  assert.ok(y7 - box.position[1] > 0.05, `the box has fallen on: ${y7} to ${box.position[1]}`);
  const before = snap.raycast({ origin: [0, 10, 0], direction: [0, -1, 0] })!;
  assert.equal(before.body, box);
  assert.equal(before.step, 7);
  assert.ok(Math.abs(10 - before.distance - (y7 + 0.5)) < 1e-6, `its top at step 7: ${before.distance}`);
  world.destroy();
});

gpuTest('querySnapshot: an over-age snapshot throws; dispose frees it', async (device) => {
  const world = await World.create({ device, maxBodies: 4 });
  world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true });
  const snap = await world.querySnapshot({ maxAge: 2 });
  steps(world, 2);
  assert.ok(snap.closestPoint([0, 3, 0]));
  steps(world, 1);
  assert.throws(() => snap.closestPoint([0, 3, 0]), QuerySnapshotStaleError);
  snap.dispose();
  assert.throws(() => snap.raycast({ origin: [0, 3, 0], direction: [0, -1, 0] }), /disposed/);
  await assert.rejects(world.querySnapshot({ maxAge: -1 }), RangeError);
  world.destroy();
  await assert.rejects(world.querySnapshot(), /destroy/);
});

gpuTest('querySnapshot: rays agree with the GPU raycast at the same step on a settled pile of boxes, spheres and hulls', async (device) => {
  const world = await World.create({ device, maxBodies: 128 });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [1, 3, 8], position: [-6, 1.5, 0], fixed: true });
  const hull = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0.5, 1, 0.2, 0.3, 0.2, 1.2])!;
  for (let i = 0; i < 24; i++) {
    const position: [number, number, number] = [((i * 7) % 11) * 0.8 - 4, 1 + i * 0.7, ((i * 5) % 7) * 0.7 - 2];
    if (i % 3 === 0) world.addBox({ size: [0.7 + (i % 4) * 0.15, 0.6, 0.8], position });
    else if (i % 3 === 1) world.addSphere({ radius: 0.35 + (i % 3) * 0.1, position });
    else world.addHull({ points: Array.from(hull.vertices), position, rotation: [0, 0.2, 0, Math.sqrt(1 - 0.04)] });
  }
  steps(world, 240);
  const snap = await world.querySnapshot();
  assert.equal(snap.bodyCount, 26);
  // Rays on a grid, from above and from the side, as one GPU batch at this very step
  const rays: { origin: [number, number, number]; direction: [number, number, number] }[] = [];
  for (let x = -6; x <= 6; x += 0.9) for (let z = -3; z <= 3; z += 0.75) rays.push({ origin: [x, 12, z], direction: [0.02 * x, -1, 0.01 * z] });
  for (let y = 0.2; y <= 4; y += 0.6) for (let z = -3; z <= 3; z += 0.75) rays.push({ origin: [12, y, z], direction: [-1, 0.01, 0.02] });
  const gpu = await world.raycasts(rays);
  let hits = 0;
  let worst = 0;
  rays.forEach((ray, k) => {
    const cpu = snap.raycast(ray);
    const g = gpu[k];
    if (!g) return assert.equal(cpu, null, `ray ${k}: the GPU found nothing`);
    assert.ok(cpu, `ray ${k}: the GPU found body ${g.body?.index} at ${g.distance}`);
    hits++;
    worst = Math.max(worst, Math.abs(cpu.distance - g.distance));
    assert.ok(Math.abs(cpu.distance - g.distance) < 1e-3, `ray ${k}: ${cpu.distance} vs the GPU's ${g.distance}`);
    // Ties between bodies resting on each other may pick either: the body's own distance is what matters
    if (cpu.body !== g.body) assert.ok(Math.abs(cpu.distance - g.distance) < 1e-4, `ray ${k}: other body`);
    else assert.ok(cpu.normal.every((v, i) => Math.abs(v - g.normal[i]) < 1e-2) || Math.abs(cpu.distance - g.distance) < 1e-4);
  });
  assert.ok(hits > rays.length * 0.7, `${hits} of ${rays.length} rays hit`);
  console.log(`querySnapshot vs GPU raycast: ${rays.length} rays, ${hits} hits, worst distance difference ${worst.toExponential(2)}`);
  world.destroy();
});

gpuTest('querySnapshot: kinematic bodies are where the read found them; removed and disabled bodies and particles', async (device) => {
  const world = await World.create({ device, maxBodies: 16, maxParticles: 4 });
  const platform = world.addBox({ size: [2, 0.5, 2], position: [0, 1, 0], fixed: true })!;
  const doomed = world.addSphere({ radius: 0.5, position: [5, 1, 0], fixed: true })!;
  const sleeper = world.addBox({ size: [1, 1, 1], position: [-5, 1, 0], fixed: true })!;
  world.addParticles({ positions: [0, 4, 0, 0.3, 4, 0], mass: 1, radius: 0.2 });
  platform.moveTo([0, 3, 0]);
  steps(world, 10);
  const snap = await world.querySnapshot();
  const down = { origin: [0, 10, 0] as [number, number, number], direction: [0, -1, 0] as [number, number, number] };
  const hit = snap.raycast(down)!;
  // The slide ended at the target (sphere particles above it are not hit: rays pass through them)
  assert.equal(hit.body, platform);
  assert.ok(Math.abs(hit.distance - (10 - 3.25)) < 1e-3, `the platform's top at ${hit.distance}`);
  // Removal after the snapshot: the captured handle still resolves
  doomed.remove();
  assert.equal(doomed.alive, false);
  const ball = snap.raycast({ origin: [5, 10, 0], direction: [0, -1, 0] })!;
  assert.equal(ball.body, doomed);
  assert.equal(ball.body.alive, false);
  assert.equal(ball.bodyId, doomed.id);
  // A new snapshot omits it, and a disabled body
  sleeper.setEnabled(false);
  const next = await world.querySnapshot();
  assert.equal(next.bodyCount, 1);
  assert.equal(next.raycast({ origin: [5, 10, 0], direction: [0, -1, 0] }), null);
  assert.equal(next.raycast({ origin: [-5, 10, 0], direction: [0, -1, 0] }), null);
  world.destroy();
});

gpuTest('querySnapshot: a subset of bodies reads only those; handles of another world are refused', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0], fixed: true })!;
  const b = world.addSphere({ radius: 0.5, position: [4, 0.5, 0], fixed: true })!;
  const snap = await world.querySnapshot({ bodies: [b] });
  assert.equal(snap.bodyCount, 1);
  assert.equal(snap.raycast({ origin: [0, 5, 0], direction: [0, -1, 0] }), null);
  assert.equal(snap.raycast({ origin: [4, 5, 0], direction: [0, -1, 0] })?.body, b);
  const other = await World.create({ device, maxBodies: 2 });
  const foreign = other.addBox({ size: [1, 1, 1] })! as Body;
  await assert.rejects(world.querySnapshot({ bodies: [foreign] }), /world/i);
  assert.throws(() => snap.raycast({ origin: [4, 5, 0], direction: [0, -1, 0] }, { ignore: [foreign] }), /World/);
  assert.equal(snap.raycast({ origin: [4, 5, 0], direction: [0, -1, 0] }, { ignore: [a] })?.body, b);
  other.destroy();
  world.destroy();
});
