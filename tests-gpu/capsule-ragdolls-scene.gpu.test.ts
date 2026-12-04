// Capsule ragdolls (examples/capsule-ragdolls-scene.ts, STE-3697) through the public World API,
// headless on Dawn, at World defaults (60 Hz, 10 iterations), beside the box ragdolls of
// examples/hinges-scene.ts measured the same way; and a hinge between capsules, which the ragdolls'
// elbows and knees are, on its own.
//
// Bounds stated before measuring: finite, every joint holding, anchors within 0.1 m and no joint
// past a limit by 30° (the box scene's gross-failure guards), at most 2 % of the bodies faster than
// 0.1 m/s or rad/s over the 30th second and none faster than 10 (the box scene's settle bounds).
// The limit-violation distribution, the unsettled fraction and the step time are measured and logged
// for both scenes (docs/FINDINGS.md 2026-12-03), not bounded beyond that.

import assert from 'node:assert/strict';
import { buildCapsuleRagdollStairs, CAPSULE_RAGDOLL_BODIES, CAPSULE_RAGDOLL_JOINTS, CAPSULE_RAGDOLLS, capsuleRagdollWorld } from '../examples/capsule-ragdolls-scene.ts';
import { buildRagdollStairs, RAGDOLL_BODIES, RAGDOLL_JOINTS, RAGDOLLS, WORLD } from '../examples/hinges-scene.ts';
import { type Body, type Joint, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const DEG = Math.PI / 180;
const G = 9.81;

function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
const at = (b: Body, local: Vec3): Vec3 => rotate(b.rotation, local).map((v, k) => v + b.position[k]) as Vec3;
const dist = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const speed = (b: Body): number => Math.max(Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity));
const turn = (axis: Vec3, angle: number): Quat => [axis[0] * Math.sin(angle / 2), axis[1] * Math.sin(angle / 2), axis[2] * Math.sin(angle / 2), Math.cos(angle / 2)];

/** How far a joint is past its limits now (rad, 0 inside): a hinge's angle; a swing-twist limit's swing (from the poses) and twist. */
function pastLimit(j: Joint): number {
  if (j.type === 'hinge') return j.limits ? Math.max(0, j.limits[0] - j.angle, j.angle - j.limits[1]) : 0;
  const st = j.swingTwist;
  if (!st) return 0;
  let past = st.twist ? Math.max(0, st.twist[0] - j.twist, j.twist - st.twist[1]) : 0;
  if (st.swing) {
    const rest = j.restRotation!;
    const nA = rotate(j.a.rotation, st.axisA);
    const nB = rotate(j.b.rotation, rotate([-rest[0], -rest[1], -rest[2], rest[3]], st.axisA));
    const swing = Math.acos(Math.min(1, Math.max(-1, dot(nA, nB))));
    const y = rotate(j.a.rotation, st.swingAxisA);
    const by = dot(nB, y);
    const bz = dot(nB, cross(nA, y));
    const r = Math.hypot(by, bz);
    const lim = r < 1e-9 ? Math.min(...st.swing) : 1 / Math.sqrt((bz / r) ** 2 / st.swing[0] ** 2 + (by / r) ** 2 / st.swing[1] ** 2);
    past = Math.max(past, swing - lim);
  }
  return past;
}

/** The q-quantile of xs (nearest rank). */
function quantile(xs: number[], q: number): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.ceil(q * s.length) - 1)];
}

/**
 * Run `seconds`, reading back every 5th step (and every 6th over the last second, as the box
 * scene's test does): each joint's worst anchor separation and past-limit, finiteness, and over the
 * last second the fraction of bodies faster than 0.1 and the fastest.
 */
async function run(world: World, bodies: Body[], joints: Joint[], seconds: number) {
  const steps = seconds * 60;
  const worst = new Float64Array(joints.length);
  const now = new Float64Array(joints.length);
  let separation = 0;
  let finite = true;
  let fastest = 0;
  let moving = 0;
  const started = performance.now();
  for (let s = 1; s <= steps; s++) {
    world.step();
    if (s % 5 === 0 || (s > steps - 60 && s % 6 === 0)) {
      await world.read();
      finite &&= bodies.every((b) => [...b.position, ...b.rotation, ...b.velocity].every(Number.isFinite));
      joints.forEach((j, k) => {
        separation = Math.max(separation, dist(at(j.a, j.anchorA), at(j.b, j.anchorB)));
        now[k] = pastLimit(j);
        worst[k] = Math.max(worst[k], now[k]);
      });
      if (s > steps - 60) {
        const v = bodies.map(speed);
        fastest = Math.max(fastest, ...v);
        moving = Math.max(moving, v.filter((x) => x > 0.1).length / bodies.length);
      }
    }
  }
  const ms = (performance.now() - started) / steps;
  const of = (kind: (j: Joint) => boolean, from: Float64Array) => {
    const xs = joints.flatMap((j, k) => (kind(j) ? [from[k]] : []));
    return xs.length ? { joints: xs.length, max: Math.max(...xs), p99: quantile(xs, 0.99), p50: quantile(xs, 0.5) } : null;
  };
  const hinge = (j: Joint) => j.type === 'hinge';
  const limited = (j: Joint) => j.swingTwist !== null;
  return { finite, separation, fastest, moving, ms, hinges: of(hinge, worst), swingTwist: of(limited, worst), restHinges: of(hinge, now), restSwingTwist: of(limited, now), all: Math.max(...worst) };
}

function describe(label: string, bodies: number, joints: number, r: Awaited<ReturnType<typeof run>>): string {
  const d = (x: { joints: number; max: number; p99: number; p50: number } | null, name: string) =>
    x ? `${name} (${x.joints}) past their limits at most ${(x.max / DEG).toFixed(2)}°, 99th percentile ${(x.p99 / DEG).toFixed(2)}°, median ${(x.p50 / DEG).toFixed(3)}°` : '';
  return [
    `${label}: ${bodies} bodies, ${joints} joints, 30 s; finite ${r.finite}; worst anchor separation ${(r.separation * 1000).toFixed(2)} mm`,
    `  ${[d(r.hinges, 'hinges'), d(r.swingTwist, 'swing-twist limits')].filter(Boolean).join('; ')} (each joint's worst, sampled every 5th step)`,
    `  at 30 s: ${[d(r.restHinges, 'hinges'), d(r.restSwingTwist, 'swing-twist limits')].filter(Boolean).join('; ')}`,
    `  over the 30th second ${(100 * r.moving).toFixed(2)} % of the bodies faster than 0.1 (bound 2 %), the fastest ${r.fastest.toExponential(2)} (bound 10); ${r.ms.toFixed(2)} ms a step with readbacks (M4 Max, GPU shared with other workers' tests: not a benchmark)`,
  ].join('\n');
}

const GUARD = { separation: 0.1, pastLimit: 30 * DEG };

gpuTest('capsule ragdolls: 200 on stairs stay finite, hold every joint and settle, beside the box ragdolls', async (device) => {
  const capsules = await World.create({ device, ...capsuleRagdollWorld() });
  const scene = buildCapsuleRagdollStairs(capsules);
  const bodies = scene.ragdolls.flatMap((d) => d.bodies);
  const joints = scene.ragdolls.flatMap((d) => d.joints);
  assert.equal(bodies.length, CAPSULE_RAGDOLLS.count * CAPSULE_RAGDOLL_BODIES);
  assert.equal(joints.length, CAPSULE_RAGDOLLS.count * CAPSULE_RAGDOLL_JOINTS);
  assert.equal(joints.filter((j) => j.swingTwist).length, 6 * CAPSULE_RAGDOLLS.count);
  const r = await run(capsules, bodies, joints, 30);
  console.log(describe('capsule ragdolls', bodies.length, joints.length, r));
  assert.ok(r.finite);
  assert.ok(joints.every((j) => j.holding));
  assert.ok(r.separation < GUARD.separation && r.all < GUARD.pastLimit, `separation ${r.separation}, past a limit ${r.all / DEG}°`);
  assert.ok(r.moving <= 0.02, `${100 * r.moving} % still moving`);
  assert.ok(r.fastest < 10, `fastest ${r.fastest}`);
  capsules.destroy();

  // The box ragdolls (tests-gpu/hinges-scene.gpu.test.ts holds them to these bounds), measured as above
  const boxes = await World.create({ device, maxBodies: WORLD.maxBodies });
  const box = buildRagdollStairs(boxes);
  const boxBodies = box.ragdolls.flatMap((d) => d.bodies);
  const boxJoints = box.ragdolls.flatMap((d) => d.joints);
  assert.equal(boxBodies.length, RAGDOLLS.count * RAGDOLL_BODIES);
  assert.equal(boxJoints.length, RAGDOLLS.count * RAGDOLL_JOINTS);
  const b = await run(boxes, boxBodies, boxJoints, 30);
  console.log(describe('box ragdolls', boxBodies.length, boxJoints.length, b));
  assert.ok(b.finite);
  boxes.destroy();
});

gpuTest('capsule ragdolls: a hinge between capsules stops a falling capsule at its limit within 1°, gaining no energy', async (device) => {
  // A 2 kg capsule rod (radius 0.05, 1 m tip to tip) hinged at its end to a fixed capsule, about z,
  // released level: it swings down onto its lower limit at -1 rad (tip about 4.7 m/s), as the box
  // rod of tests-gpu/world-hinge.gpu.test.ts does
  const world = await World.create({ device, maxBodies: 4 });
  const post = world.addCapsule({ radius: 0.1, halfLength: 0.1, position: [0, 3, 0], fixed: true })!;
  const rest = turn([0, 0, 1], -Math.PI / 2);
  const mass = 2;
  const moments: Vec3 = [mass / 12, (mass * 0.05 ** 2) / 2, mass / 12];
  const rod = world.addCapsule({ radius: 0.05, halfLength: 0.45, position: [0.5, 3, 0], rotation: rest, massProperties: { mass, moments } })!;
  const hinge = world.addJoint(post, rod, { type: 'hinge', anchorA: [0, 0, 0], anchorB: [0, -0.5, 0], axisA: [0, 0, 1], rest, limits: [-1, 0.5] });
  // Kinetic (moments about the world axes, as the solver applies them) plus potential energy
  const energy = () => 0.5 * mass * Math.hypot(...rod.velocity) ** 2 + 0.5 * rod.angularVelocity.reduce((e, w, k) => e + moments[k] * w * w, 0) + mass * G * rod.position[1];
  let past = 0;
  let impact = 0;
  let before = 0;
  let after = -Infinity;
  let rate = 0;
  let last = energy();
  let separation = 0;
  for (let s = 0; s < 240; s++) {
    world.step();
    await world.read();
    past = Math.max(past, -1 - hinge.angle);
    separation = Math.max(separation, dist(at(post, [0, 0, 0]), at(rod, [0, -0.5, 0])));
    const e = energy();
    if (!impact && hinge.atLimit) {
      impact = Math.abs(rate);
      before = last;
    }
    if (impact) after = Math.max(after, e);
    rate = hinge.angularVelocity;
    last = e;
  }
  console.log(`capsule hinge: stopped at -1 rad from ${impact.toFixed(2)} rad/s: ${(past / DEG).toFixed(4)}° past it at most (bound 1°); energy ${before.toFixed(4)} J before the stop, at most ${after.toFixed(4)} J after (bound: no more); anchors within ${(separation * 1000).toFixed(2)} mm; settled at ${hinge.angle.toFixed(4)} rad`);
  assert.ok(impact > 4, `impact ${impact} rad/s`);
  assert.ok(past <= 1 * DEG, `${past / DEG}° past the limit`);
  assert.ok(after <= before, `energy ${after} J after the stop, ${before} J before`);
  assert.ok(hinge.atLimit && Math.abs(hinge.angle + 1) <= 1 * DEG);
  world.destroy();
});
