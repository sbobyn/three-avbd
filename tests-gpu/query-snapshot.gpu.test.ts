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

gpuTest('querySnapshot: dynamic capsules with boxes and spheres, stepped: poses match the readback, queries find the expected bodies, rays agree with the GPU', async (device) => {
  const world = await World.create({ device, maxBodies: 64 });
  const ground = world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true })!;
  const capsules: { body: Body; radius: number; half: number }[] = [];
  const others: Body[] = [];
  const turns = [[0, 0, 0, 1], [0, 0, Math.SQRT1_2, Math.SQRT1_2], [Math.SQRT1_2, 0, 0, Math.SQRT1_2], [0.3, 0.1, 0.2, Math.sqrt(1 - 0.14)]] as const;
  for (let i = 0; i < 24; i++) {
    const position: [number, number, number] = [((i * 7) % 11) * 0.9 - 4.5, 1.2 + i * 0.75, ((i * 5) % 7) * 0.8 - 2.4];
    if (i % 3 === 0) {
      const radius = 0.25 + (i % 4) * 0.05;
      // One in four has no straight part: a capsule that is a sphere's shape
      const half = i % 4 === 0 ? 0 : 0.4 + (i % 5) * 0.15;
      const rotation = turns[i % turns.length] as unknown as [number, number, number, number];
      capsules.push({ body: world.addCapsule({ radius, halfLength: half, position, rotation })!, radius, half });
    } else if (i % 3 === 1) others.push(world.addBox({ size: [0.7 + (i % 4) * 0.15, 0.6, 0.8], position })!);
    else others.push(world.addSphere({ radius: 0.35 + (i % 3) * 0.1, position })!);
  }
  steps(world, 200);
  const snap = await world.querySnapshot();
  assert.equal(snap.bodyCount, 25, 'the ground, the capsules, boxes and spheres');
  // The snapshot's poses are the read's: the bodies' own (a unit rotation, so within the f32 normalisation)
  const data = (snap as unknown as { data: { pose: Float64Array } }).data;
  let worstPose = 0;
  for (let i = 0; i < snap.bodyCount; i++) {
    const body = (snap as unknown as { handles: Body[] }).handles[i];
    const p = body.position;
    const q = body.rotation;
    for (let k = 0; k < 3; k++) worstPose = Math.max(worstPose, Math.abs(data.pose[7 * i + k] - p[k]));
    for (let k = 0; k < 4; k++) worstPose = Math.max(worstPose, Math.abs(data.pose[7 * i + 3 + k] - q[k]));
  }
  assert.ok(worstPose < 1e-6, `snapshot poses against the readback: ${worstPose}`);
  // The capsules have moved from where they were dropped, and rest on something or fall (they were stepped)
  assert.ok(capsules.some((c) => c.body.position[1] < 1.2 + 0.75 * 6), 'the capsules fell');
  const everyoneElse = (c: Body) => [ground, ...capsules.map((e) => e.body), ...others].filter((b) => b !== c);
  let checked = 0;
  for (const { body, radius, half } of capsules) {
    const [x, y, z] = body.position;
    const q = body.rotation;
    // The axis in the world, and a direction across it
    const axis = turnBy(q, [0, 1, 0]);
    const across = Math.abs(axis[1]) < 0.9 ? unitOf(crossOf(axis, [0, 1, 0])) : unitOf(crossOf(axis, [1, 0, 0]));
    // Everything but this capsule (and the ground) ignored: the ray finds it at the closed-form distance
    const ignore = [...everyoneElse(body)];
    const origin: [number, number, number] = [x + across[0] * 3, y + across[1] * 3, z + across[2] * 3];
    const ray = snap.raycast({ origin, direction: [-across[0], -across[1], -across[2]] }, { ignore })!;
    assert.equal(ray?.body, body, 'a hit on the capsule');
    {
      assert.ok(Math.abs(ray.distance - (3 - radius)) < 1e-5, `across the axis: ${ray.distance} vs ${3 - radius}`);
      assert.ok(Math.abs(ray.normal[0] - across[0]) + Math.abs(ray.normal[1] - across[1]) + Math.abs(ray.normal[2] - across[2]) < 1e-5);
      // Along the axis from beyond its end: the tip, a radius past the segment's end
      const tip = [x + axis[0] * (half + radius + 2), y + axis[1] * (half + radius + 2), z + axis[2] * (half + radius + 2)] as [number, number, number];
      const along = snap.raycast({ origin: tip, direction: [-axis[0], -axis[1], -axis[2]] }, { ignore })!;
      assert.equal(along?.body, body);
      assert.ok(Math.abs(along.distance - 2) < 1e-5, `down the axis: ${along.distance}`);
      // The sphere and capsule shapes find it too, and a sphere sweep stops a radius sum short
      const sphereAtCentre = snap.overlap({ type: 'sphere', radius: 0.01 }, { position: [x, y, z] });
      assert.ok(sphereAtCentre.hits.some((h) => h.body === body), 'overlap at the centre finds the capsule');
      const capsuleAround = snap.overlap({ type: 'capsule', radius: radius + 0.05, height: 2 * half }, { position: [x, y, z], rotation: q });
      assert.ok(capsuleAround.hits.some((h) => h.body === body), 'a bigger parallel capsule overlaps it');
      const sweep = snap.sweep({ type: 'sphere', radius: 0.2 }, { position: [x + across[0] * 4, y + across[1] * 4, z + across[2] * 4] }, [-across[0], -across[1], -across[2]], 6, { ignore });
      assert.equal(sweep?.body, body);
      assert.ok(Math.abs(sweep!.distance - (4 - radius - 0.2)) < 1e-4, `sweep: ${sweep!.distance} vs ${4 - radius - 0.2}`);
      checked++;
    }
    const nearest = snap.closestPoint([x, y, z], { ignore });
    assert.ok(nearest && nearest.body === body && nearest.inside && nearest.distance === 0, 'the capsule contains its own centre');
  }
  assert.ok(checked >= 5, `${checked} capsules checked`);
  // Rays at this very step: the snapshot and the GPU agree, on capsules too
  const rays: { origin: [number, number, number]; direction: [number, number, number] }[] = [];
  for (let xx = -6; xx <= 6; xx += 0.8) for (let zz = -3.5; zz <= 3.5; zz += 0.7) rays.push({ origin: [xx, 16, zz], direction: [0.02 * xx, -1, 0.01 * zz] });
  for (let yy = 0.2; yy <= 12; yy += 0.7) for (let zz = -3; zz <= 3; zz += 0.75) rays.push({ origin: [14, yy, zz], direction: [-1, 0.01, 0.02] });
  // (Origins are up to 16 m from the hit: the GPU's f32 quadratic is off by up to ~7e-4 there on spheres as much as on capsules, hence the 1e-3 bound, the other ray test's; the snapshot is f64)
  // And rays aimed at each capsule's axis from around it (the grid mostly meets boxes and spheres)
  for (const { body, half } of capsules) {
    const axis = turnBy(body.rotation, [0, 1, 0]);
    for (let a = 0; a < 12; a++) {
      const phi = (a / 12) * 2 * Math.PI;
      const from: [number, number, number] = [body.position[0] + 4 * Math.cos(phi), body.position[1] + 1 + a * 0.2, body.position[2] + 4 * Math.sin(phi)];
      const to = [body.position[0] + axis[0] * half * 0.6, body.position[1] + axis[1] * half * 0.6, body.position[2] + axis[2] * half * 0.6];
      rays.push({ origin: from, direction: [to[0] - from[0], to[1] - from[1], to[2] - from[2]] });
    }
  }
  const gpu = await world.raycasts(rays);
  let hits = 0;
  let onCapsules = 0;
  let worst = 0;
  const isCapsule = (b: Body | null) => !!b && capsules.some((c) => c.body === b);
  rays.forEach((ray, k) => {
    const cpu = snap.raycast(ray);
    const g = gpu[k];
    if (!g) return assert.equal(cpu, null, `ray ${k}: the GPU found nothing`);
    assert.ok(cpu, `ray ${k}: the GPU found body ${g.body?.index} at ${g.distance}`);
    hits++;
    worst = Math.max(worst, Math.abs(cpu.distance - g.distance));
    assert.ok(Math.abs(cpu.distance - g.distance) < 1e-3, `ray ${k}: ${cpu.distance} vs the GPU's ${g.distance}`);
    if (cpu.body === g.body && isCapsule(cpu.body)) onCapsules++;
    if (cpu.body !== g.body) assert.ok(Math.abs(cpu.distance - g.distance) < 1e-4, `ray ${k}: another body at the same distance`);
  });
  assert.ok(hits > rays.length * 0.5 && onCapsules >= 20, `${hits} of ${rays.length} rays hit, ${onCapsules} agreed on a capsule`);
  console.log(`querySnapshot with capsules vs GPU raycast: ${rays.length} rays, ${hits} hits (${onCapsules} on capsules), worst distance difference ${worst.toExponential(2)}; snapshot poses within ${worstPose.toExponential(2)} of the readback`);
  world.destroy();
});

const turnBy = (q: ArrayLike<number>, v: [number, number, number]): [number, number, number] => {
  const t = [2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])];
  return [
    v[0] + q[3] * t[0] + q[1] * t[2] - q[2] * t[1],
    v[1] + q[3] * t[1] + q[2] * t[0] - q[0] * t[2],
    v[2] + q[3] * t[2] + q[0] * t[1] - q[1] * t[0],
  ];
};
const crossOf = (a: ArrayLike<number>, b: ArrayLike<number>): [number, number, number] => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unitOf = (a: ArrayLike<number>): [number, number, number] => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / l, a[1] / l, a[2] / l];
};
