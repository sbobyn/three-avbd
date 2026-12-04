// The ragdoll pile (examples/ragdoll-pile-scene.ts, STE-3697) through the public World API, headless
// on Dawn, at World defaults (60 Hz, 10 iterations): capsule ragdolls stacked above a walled staircase,
// dropped, left to settle, then swept by the kinematic arm; "drop again" restacks them; and the
// control's largest count builds and runs.
//
// Bounds stated before measuring: finite; every joint holding; anchors within 0.1 m and no joint past
// a limit by more than 30° at any readback (the hinge scenes' gross-failure guards); no ragdoll body
// below the floor or outside the walls; no contact lost to overflow (every overflowing step held);
// at most 2 % of the bodies faster than 0.1 m/s or rad/s over the last second before the sweep and
// none faster than 10 (the ragdoll scenes' settle bounds); the arm sets ragdolls moving. The limit
// violations, the unsettled fraction and the step time are measured and logged (docs/FINDINGS.md
// 2026-12-03, "Ragdoll pile"), not bounded beyond that.
//
// Miss: "below the floor" was first a body centre below y = 0. Landing limbs sink up to about a
// radius into the floor or a step for a few steps (no continuous collision; contacts correct 1 % of
// the depth a step), a forearm's centre 5 mm below y = 0 at 4,000. The check is now how far a centre
// is below the tread or floor under it, logged, with 0.1 m as the fall-through guard.

import assert from 'node:assert/strict';
import { buildRagdollPile, COUNTS, pileLayout, type RagdollPile, RAGDOLL_BODIES, RAGDOLL_JOINTS, STAIRS, worldOptions } from '../examples/ragdoll-pile-scene.ts';
import { type Body, type Joint, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const DEG = Math.PI / 180;
const GUARD = { separation: 0.1, pastLimit: 30 * DEG };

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

/** How far a joint is past its limits now (rad, 0 inside), as tests-gpu/capsule-ragdolls-scene.gpu.test.ts measures it. */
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

/** What a run watched: per joint its worst past-limit, the worst separation, and the arena checks. */
interface Watch {
  worst: Float64Array;
  separation: number;
  finite: boolean;
  /** Deepest a ragdoll body centre is below the tread or floor under it (m; negative: all above), farthest out in x (m from the middle), least and most z. */
  sunk: number;
  reach: number;
  zMin: number;
  zMax: number;
}

function watcher(joints: Joint[]): Watch {
  return { worst: new Float64Array(joints.length), separation: 0, finite: true, sunk: -Infinity, reach: 0, zMin: Infinity, zMax: -Infinity };
}

/** The height of the tread or floor at z (m). */
function surface(z: number): number {
  const k = Math.floor(z / STAIRS.run);
  return k >= 0 && k < STAIRS.steps ? (STAIRS.steps - k) * STAIRS.rise : 0;
}

function look(w: Watch, bodies: Body[], joints: Joint[]): void {
  w.finite &&= bodies.every((b) => [...b.position, ...b.rotation, ...b.velocity].every(Number.isFinite));
  for (const b of bodies) {
    w.sunk = Math.max(w.sunk, surface(b.position[2]) - b.position[1]);
    w.reach = Math.max(w.reach, Math.abs(b.position[0]));
    w.zMin = Math.min(w.zMin, b.position[2]);
    w.zMax = Math.max(w.zMax, b.position[2]);
  }
  joints.forEach((j, k) => {
    w.separation = Math.max(w.separation, dist(at(j.a, j.anchorA), at(j.b, j.anchorB)));
    w.worst[k] = Math.max(w.worst[k], pastLimit(j));
  });
}

/** Run `steps` from `from` (the arm swept from `sweepFrom` on, if given), reading back every 5th step. */
async function run(world: World, pile: RagdollPile, joints: Joint[], w: Watch, from: number, steps: number, sweepFrom: number | null) {
  let moving = 0;
  let fastest = 0;
  for (let s = from + 1; s <= from + steps; s++) {
    if (sweepFrom !== null && s > sweepFrom) pile.sweep((s - sweepFrom) * world.dt);
    world.step();
    if (s % 5 === 0) {
      await world.read();
      look(w, pile.bodies, joints);
      if (s > from + steps - 60) {
        const v = pile.bodies.map(speed);
        fastest = Math.max(fastest, ...v);
        moving = Math.max(moving, v.filter((x) => x > 0.1).length / pile.bodies.length);
      }
    }
  }
  return { moving, fastest };
}

function limits(joints: Joint[], worst: Float64Array, kind: (j: Joint) => boolean): string {
  const xs = joints.flatMap((j, k) => (kind(j) ? [worst[k] / DEG] : []));
  if (!xs.length) return 'none';
  return `max ${Math.max(...xs).toFixed(2)}°, 99th percentile ${quantile(xs, 0.99).toFixed(2)}°, median ${quantile(xs, 0.5).toFixed(3)}°, ${xs.filter((x) => x > 10).length} of ${xs.length} past by more than 10°`;
}

function arenaChecks(w: Watch, pile: RagdollPile, what: string): void {
  const { half, end } = pile.layout;
  assert.ok(w.finite, `${what}: non-finite state`);
  assert.ok(w.separation < GUARD.separation, `${what}: separation ${w.separation}`);
  assert.ok(w.sunk < 0.1, `${what}: a ragdoll body centre ${w.sunk} m below the surface under it`);
  assert.ok(w.reach < half && w.zMin > 0 && w.zMax < end, `${what}: a ragdoll body outside the walls (|x| ${w.reach} of ${half}, z ${w.zMin} to ${w.zMax} of 0 to ${end})`);
}

const COUNT = 200;

gpuTest(`ragdoll pile: ${COUNT} ragdolls dropped, settled and swept stay finite, joined, inside the arena and within their limits; drop again restacks them`, async (device) => {
  const layout = pileLayout(COUNT);
  const world = await World.create({ device, ...worldOptions(layout) });
  const pile = buildRagdollPile(world, COUNT);
  const joints = pile.ragdolls.flatMap((d) => d.joints);
  assert.equal(pile.counts.bodies, COUNT * RAGDOLL_BODIES);
  assert.equal(pile.counts.joints, COUNT * RAGDOLL_JOINTS);
  assert.equal(pile.counts.hinges, 4 * COUNT);
  assert.equal(pile.counts.swingTwist, 6 * COUNT);

  // Drop and settle: 30 s, no arm (as the capsule ragdoll scene's test)
  const w = watcher(joints);
  const started = performance.now();
  const settle = await run(world, pile, joints, w, 0, 1800, null);
  const ms = (performance.now() - started) / 1800;
  const storage = await world.readContactStorage();
  const hinge = (j: Joint) => j.type === 'hinge';
  const limited = (j: Joint) => j.swingTwist !== null;
  console.log([
    `ragdoll pile ${COUNT}: ${pile.counts.bodies} ragdoll bodies, ${pile.counts.joints} joints, ${layout.columns} across, ${layout.layers} layer(s); 30 s dropped and settling`,
    `  finite ${w.finite}; worst anchor separation ${(w.separation * 1000).toFixed(2)} mm; deepest body centre ${(1000 * w.sunk).toFixed(1)} mm below the surface under it`,
    `  hinges, each joint's worst past its limit (every 5th step): ${limits(joints, w.worst, hinge)}`,
    `  swing-twist limits, same: ${limits(joints, w.worst, limited)}`,
    `  over the 30th second ${(100 * settle.moving).toFixed(2)} % of the bodies faster than 0.1 (bound 2 %), the fastest ${settle.fastest.toExponential(2)} (bound 10)`,
    `  contacts at the last readback ${storage.demand?.contacts}, steps overflowing ${storage.overflowSteps}, held ${storage.heldSteps}; ${ms.toFixed(2)} ms a step with readbacks every 5th (M4 Max, shared GPU: not a benchmark)`,
  ].join('\n'));
  arenaChecks(w, pile, 'settling');
  assert.ok(joints.every((j) => j.holding), 'every joint holds');
  assert.ok(Math.max(...w.worst) < GUARD.pastLimit, `past a limit ${Math.max(...w.worst) / DEG}°`);
  assert.ok(storage.overflowSteps === storage.heldSteps, 'every overflowing step was held, no contact lost');
  assert.ok(settle.moving <= 0.02, `${100 * settle.moving} % still moving`);
  assert.ok(settle.fastest < 10, `fastest ${settle.fastest}`);

  // The arm sweeps the floor for 6 s (more than a half turn): it sets ragdolls moving
  const before = pile.bodies.map((b) => [...b.position]);
  const swept = watcher(joints);
  await run(world, pile, joints, swept, 1800, 360, 1800);
  const moved = pile.bodies.filter((b, k) => dist(b.position, before[k] as Vec3) > 0.5).length;
  const after = await world.readContactStorage();
  console.log(`  swept 6 s: ${moved} bodies moved more than 0.5 m; worst separation ${(swept.separation * 1000).toFixed(2)} mm; deepest centre ${(1000 * swept.sunk).toFixed(1)} mm below; hinges ${limits(joints, swept.worst, hinge)}; swing-twist ${limits(joints, swept.worst, limited)}; contacts ${after.demand?.contacts}, overflowing ${after.overflowSteps}, held ${after.heldSteps}`);
  arenaChecks(swept, pile, 'sweeping');
  assert.ok(joints.every((j) => j.holding), 'every joint holds while swept');
  assert.ok(Math.max(...swept.worst) < GUARD.pastLimit, `swept: past a limit ${Math.max(...swept.worst) / DEG}°`);
  assert.ok(after.overflowSteps === after.heldSteps, 'every overflowing step was held while swept');
  assert.ok(moved >= 0.05 * pile.bodies.length, `the arm moved ${moved} bodies`);

  // Drop again: every ragdoll back in the stack, then it falls as before
  pile.dropAgain();
  world.step();
  await world.read();
  const startPelvis = pile.ragdolls.map((d) => d.bodies[0].position[1]);
  const highest = Math.max(...startPelvis);
  assert.ok(Math.abs(highest - layout.stackTop) < 0.02, `restacked: highest pelvis ${highest}, expected ${layout.stackTop} (less one step's fall)`);
  const again = watcher(joints);
  await run(world, pile, joints, again, 2161, 240, null);
  arenaChecks(again, pile, 'dropped again');
  assert.ok(joints.every((j) => j.holding), 'every joint holds after drop again');
  assert.ok(pile.ragdolls.every((d, n) => d.bodies[0].position[1] < startPelvis[n] - 0.3), 'every ragdoll fell after drop again');
  world.destroy();
});

gpuTest("ragdoll pile: the count control's largest count builds, drops and stays finite and inside the arena", async (device) => {
  const count = COUNTS.max;
  const layout = pileLayout(count);
  const world = await World.create({ device, ...worldOptions(layout) });
  const pile = buildRagdollPile(world, count);
  const joints = pile.ragdolls.flatMap((d) => d.joints);
  const w = watcher(joints);
  const started = performance.now();
  for (let s = 1; s <= 240; s++) {
    if (s > 120) pile.sweep((s - 120) * world.dt);
    world.step();
    if (s % 20 === 0) {
      await world.read();
      look(w, pile.bodies, joints);
    }
  }
  const ms = (performance.now() - started) / 240;
  const storage = await world.readContactStorage();
  console.log(`ragdoll pile ${count}: ${pile.counts.bodies} bodies, ${pile.counts.joints} joints, ${layout.columns} across, ${layout.layers} layers; 4 s (arm from 2 s): worst separation ${(w.separation * 1000).toFixed(2)} mm, deepest centre ${(1000 * w.sunk).toFixed(1)} mm below the surface, worst past a limit ${(Math.max(...w.worst) / DEG).toFixed(2)}°, contacts ${storage.demand?.contacts}, overflowing ${storage.overflowSteps}, held ${storage.heldSteps}; ${ms.toFixed(2)} ms a step with readbacks every 20th`);
  arenaChecks(w, pile, `${count}`);
  assert.ok(joints.every((j) => j.holding));
  assert.ok(storage.overflowSteps === storage.heldSteps, 'every overflowing step was held');
  assert.equal(world.error, null);
  world.destroy();
});

const SCALE_COUNTS = [1, 50, 200];
/** With RAGDOLL_PILE_SCALE=1: these too, in order, while a step stays under 16.6 ms. */
const SCALE_MORE = [500, 1_000, 2_000, 4_000, 8_000, 12_000, 16_000];
const AWAIT = 10; // steps submitted between waits for the GPU, as tests-gpu/showcase-scale.gpu.test.ts

gpuTest(`ragdoll pile: step time and counts at ${SCALE_COUNTS.join(', ')} ragdolls${process.env.RAGDOLL_PILE_SCALE ? ` and ${SCALE_MORE.join(', ')} while a step stays under 16.6 ms` : ''}`, async (device) => {
  const rows = ['| Ragdolls | Bodies | Joints | Contacts | ms a step (landed, arm sweeping) | ms a step (falling) | Steps overflowing / held |', '|---|---|---|---|---|---|---|'];
  const counts = process.env.RAGDOLL_PILE_SCALE ? [...SCALE_COUNTS, ...SCALE_MORE] : SCALE_COUNTS;
  for (const count of counts) {
    const layout = pileLayout(count);
    const world = await World.create({ device, ...worldOptions(layout) });
    const pile = buildRagdollPile(world, count);
    // Steps 1-30 compile and fall (timed 11-30), 31-180 land, 181-300 timed with the arm sweeping
    let falling = 0;
    let landed = 0;
    for (let s = 1; s <= 300; s++) {
      if (s === 11 || s === 181) {
        await device.queue.onSubmittedWorkDone();
        if (s === 11) falling = -performance.now();
        else landed = -performance.now();
      }
      if (s > 180) pile.sweep((s - 180) * world.dt);
      world.step();
      if (s % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      if (s === 30) falling = (falling + performance.now()) / 20;
    }
    landed = (landed + performance.now()) / 120;
    const storage = await world.readContactStorage();
    assert.equal(world.error, null);
    assert.ok(storage.overflowSteps === storage.heldSteps);
    rows.push(`| ${count.toLocaleString('en-US')} | ${pile.counts.bodies.toLocaleString('en-US')} | ${pile.counts.joints.toLocaleString('en-US')} | ${storage.demand?.contacts.toLocaleString('en-US')} | ${landed.toFixed(2)} | ${falling.toFixed(2)} | ${storage.overflowSteps} / ${storage.heldSteps} |`);
    world.destroy();
    if (landed > 16.6) break;
  }
  console.log(`ragdoll pile scale (M4 Max, Dawn; a wait for the GPU every ${AWAIT} steps; other workers may share the GPU):\n${rows.join('\n')}`);
});
