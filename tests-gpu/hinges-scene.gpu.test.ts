// The hinge scenes (examples/hinges-scene.ts) through the public World API, headless on Dawn, at
// World defaults (60 Hz, 10 iterations): a 20-link hinged chain, and 200 ragdolls on a staircase
// (ball joints at shoulders and hips, limited hinges at spine, neck, elbows and knees). Both must
// stay finite, keep their joints together, hold their hinges within their limits, and settle.

import assert from 'node:assert/strict';
import { buildHingeChain, buildRagdollStairs, CHAIN, RAGDOLL_BODIES, RAGDOLL_JOINTS, RAGDOLLS, WORLD } from '../examples/hinges-scene.ts';
import { type Body, type Joint, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
const at = (b: Body, local: Vec3): Vec3 => rotate(b.rotation, local).map((v, k) => v + b.position[k]) as Vec3;
const dist = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const speed = (b: Body): number => Math.max(Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity));

interface Watch { separation: number; pastLimit: number; finite: boolean }

function watch(bodies: Body[], joints: Joint[], w: Watch): void {
  w.finite &&= bodies.every((b) => [...b.position, ...b.rotation, ...b.velocity].every(Number.isFinite));
  for (const j of joints) {
    w.separation = Math.max(w.separation, dist(at(j.a, j.anchorA), at(j.b, j.anchorB)));
    if (j.type === 'hinge' && j.limits) w.pastLimit = Math.max(w.pastLimit, j.limits[0] - j.angle, j.angle - j.limits[1]);
  }
}

async function run(world: World, bodies: Body[], joints: Joint[], seconds: number, label: string) {
  const w: Watch = { separation: 0, pastLimit: 0, finite: true };
  const started = performance.now();
  // Read back every 10th step (watching joints, separations and limits), the last second every 6th
  const steps = seconds * 60;
  let fastest = 0;
  let moving = 0;
  for (let s = 1; s <= steps; s++) {
    world.step();
    if (s % 10 === 0 || (s > steps - 60 && s % 6 === 0)) {
      await world.read();
      watch(bodies, joints, w);
      if (s > steps - 60) {
        const v = bodies.map(speed).sort((x, y) => y - x);
        fastest = Math.max(fastest, v[0]);
        moving = Math.max(moving, v.filter((x) => x > 0.1).length / bodies.length);
      }
    }
  }
  const ms = performance.now() - started;
  console.log(`${label}: ${bodies.length} bodies, ${joints.length} joints, ${seconds} s; finite ${w.finite}; worst anchor separation ${(w.separation * 1000).toFixed(2)} mm, worst past a limit ${((w.pastLimit * 180) / Math.PI).toFixed(3)}°; over the last second at most ${(100 * moving).toFixed(2)} % of the bodies faster than 0.1, the fastest ${fastest.toExponential(2)} (m/s or rad/s, the larger); ${(ms / steps).toFixed(2)} ms a step with readbacks (M4 Max, not a benchmark)`);
  return { ...w, fastest, moving };
}

// Gross-failure guards, not acceptance bounds: the measured values are logged and reported
const GUARD = { separation: 0.1, pastLimit: (30 * Math.PI) / 180 };

gpuTest('hinge scenes: a 20-link hinged chain stays finite and settles', async (device) => {
  const world = await World.create({ device, maxBodies: CHAIN.links + 1 });
  const chain = buildHingeChain(world, [0, 8, 0]);
  const links = chain.bodies.slice(1);
  const r = await run(world, links, chain.joints, 30, 'chain');
  assert.ok(r.finite);
  assert.equal(chain.joints.filter((j) => j.holding).length, CHAIN.links);
  assert.ok(r.separation < GUARD.separation && r.pastLimit < GUARD.pastLimit);
  // Settled: every link slower than 0.05 m/s and 0.05 rad/s over the last second
  assert.ok(r.fastest < 0.05, `still moving ${r.fastest}`);
  world.destroy();
});

gpuTest('hinge scenes: 200 ragdolls on stairs stay finite and settle', async (device) => {
  const world = await World.create({ device, maxBodies: WORLD.maxBodies });
  const scene = buildRagdollStairs(world);
  const bodies = scene.ragdolls.flatMap((d) => d.bodies);
  const joints = scene.ragdolls.flatMap((d) => d.joints);
  assert.equal(bodies.length, RAGDOLLS.count * RAGDOLL_BODIES);
  assert.equal(joints.length, RAGDOLLS.count * RAGDOLL_JOINTS);
  const r = await run(world, bodies, joints, 30, 'ragdolls');
  assert.ok(r.finite);
  assert.ok(joints.every((j) => j.holding));
  assert.ok(r.separation < GUARD.separation && r.pastLimit < GUARD.pastLimit, `separation ${r.separation}, past a limit ${r.pastLimit}`);
  // Settled: at least 98 % of the bodies slower than 0.1 m/s and 0.1 rad/s over the last second,
  // none running away. Not all at rest: about 1 % (limbs resting on step edges) keep jittering at
  // up to a few rad/s, about as many with a ball joint in place of every hinge (M4 Max,
  // 2026-12-03): the contacts' and ball joints', not the hinges'
  assert.ok(r.moving <= 0.02, `${100 * r.moving} % still moving`);
  assert.ok(r.fastest < 10, `fastest ${r.fastest}`);
  world.destroy();
});
