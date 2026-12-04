// Skinned links (D2-3, docs/SKELETON_COUPLING_DESIGN.md §5.2, §5.3 and §9.2 case 8) through the
// public World API, headless on Dawn: a particle attached to a skin of up to four targets lies on
// the linear blend Σ wᵢ Tᵢ(localᵢ) of its targets' interpolated poses after every step (computed
// here on the CPU, in f64, from the poses the test sets); weights summing to anything are
// normalised; a strip pinned across an elbow-like pair of bones follows the blend; a skinned hard
// anchor trails a moving skin no more than a plain hard attachment trails its target; a finite
// follow's effective stiffness at rest is recorded; teleporting one influence leaves no velocity
// spike; and removal and slot reuse leave nothing behind.

import assert from 'node:assert/strict';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { J_RA, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type ParticleSet, type Quat, type Target, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type Pose = { p: Vec3; q: Quat };

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const particle = (set: ParticleSet, i: number, field: 'positions' | 'velocities' = 'positions'): Vec3 => {
  const all = set[field];
  return [all[3 * i], all[3 * i + 1], all[3 * i + 2]];
};
const f32 = (v: Vec3): Vec3 => [Math.fround(v[0]), Math.fround(v[1]), Math.fround(v[2])];

// --- Rigid motion in f64, written here (not the library's) ------------------------------------

const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const conj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
const rotate = (q: Quat, v: Vec3): Vec3 => qmul(qmul(q, [v[0], v[1], v[2], 0]), conj(q)).slice(0, 3) as Vec3;
const axisAngle = (axis: Vec3, angle: number): Quat => {
  const n = Math.hypot(...axis);
  const s = Math.sin(angle / 2) / n;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};
/** The rotation a fraction t of the short way from a to b. */
function slerp(a: Quat, b: Quat, t: number): Quat {
  let c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const s = c < 0 ? -1 : 1;
  c = Math.abs(c);
  if (c > 1 - 1e-12) return a.map((x, k) => x + (s * b[k] - x) * t) as Quat;
  const angle = Math.acos(Math.min(c, 1));
  const [u, v] = [Math.sin((1 - t) * angle) / Math.sin(angle), (s * Math.sin(t * angle)) / Math.sin(angle)];
  return a.map((x, k) => u * x + v * b[k]) as Quat;
}
const apply = (pose: Pose, local: Vec3): Vec3 => {
  const r = rotate(pose.q, local);
  return [pose.p[0] + r[0], pose.p[1] + r[1], pose.p[2] + r[2]];
};
const inverse = (pose: Pose, world: Vec3): Vec3 => rotate(conj(pose.q), [world[0] - pose.p[0], world[1] - pose.p[1], world[2] - pose.p[2]]);
/** A target's pose a fraction t through a frame, as written: its positions f32, lerped; its rotations slerped. */
const between = (a: Pose, b: Pose, t: number): Pose => {
  const [x, y] = [f32(a.p), f32(b.p)];
  return { p: [0, 1, 2].map((c) => x[c] + (y[c] - x[c]) * t) as Vec3, q: slerp(a.q, b.q, t) };
};
/** Linear blend skinning: Σ wᵢ Tᵢ(localᵢ) / Σ wᵢ. */
function blend(poses: Pose[], weights: number[], locals: Vec3[]): Vec3 {
  const sum = weights.reduce((a, w) => a + w, 0);
  const out: Vec3 = [0, 0, 0];
  poses.forEach((pose, k) => {
    const p = apply(pose, locals[k]);
    for (let c = 0; c < 3; c++) out[c] += (weights[k] / sum) * p[c];
  });
  return out;
}

// --- Tests ---------------------------------------------------------------------------------------

/** Four bones moving differently: translating on their own paths and turning about their own axes. */
const bone = (k: number, time: number): Pose => [
  { p: [0.5 * Math.sin(2 * Math.PI * time), 3, 0] as Vec3, q: axisAngle([0, 0, 1], 0.8 * Math.sin(2 * Math.PI * time)) },
  { p: [0, 3 + 0.3 * Math.sin(3 * time), 0.2] as Vec3, q: axisAngle([1, 0, 0], 2 * time) },
  { p: [-0.4, 2.5, 0.3 * Math.cos(2 * time)] as Vec3, q: axisAngle([0, 1, 0], -3 * time) },
  { p: [0.2 * time, 3.2, -0.2] as Vec3, q: axisAngle([1, 1, 0], 1.5 * Math.sin(time)) },
][k];

gpuTest('world skinned pins: on the CPU linear blend of two and of four targets (a group set by Three.js matrices) after every step at 1, 2 and 4 steps a frame, the weights normalised', async (device) => {
  // A group of four bones posed each 60 Hz frame with Matrix4.compose matrices at scale 1.3 (dropped:
  // a target has no scale). Pin A: bones 0 and 2, weights 3 and 1 (sum 4), its points where the
  // particle starts (the World's default). Pin B: all four, weights 0.7, 0.35, 1.4 and 1.05 (sum
  // 3.5), points given. Each hangs a free particle on a hard constraint. Every step's readback is
  // compared with the blend computed here from the frame's two poses at the step's fraction
  const matrices = (time: number) => {
    const m = new Matrix4();
    const out = new Float32Array(64);
    for (let k = 0; k < 4; k++) {
      const { p, q } = bone(k, time);
      m.compose(new Vector3(...p), new Quaternion(...q), new Vector3(1.3, 1.3, 1.3));
      out.set(m.elements, 16 * k);
    }
    return out;
  };
  // f32: where the World holds the particle as added
  const startA = f32([0.1, 2.6, 0.15]);
  const localsB: Vec3[] = [[0.2, -0.3, 0.1], [-0.1, -0.2, 0.3], [0.25, 0, -0.2], [0, -0.4, 0.05]];
  const weightsA = [3, 1];
  const weightsB = [0.7, 0.35, 1.4, 1.05];
  const at0 = [0, 1, 2, 3].map((k) => bone(k, 0));
  const localsA = [inverse(at0[0], startA), inverse(at0[2], startA)];
  const results: string[] = [];
  for (const perFrame of [1, 2, 4]) {
    // maxTargets 4 starts with 4 link records: the pins need 2 + 3 and the links grow
    const world = await World.create({ device, maxBodies: 1, maxParticles: 4, maxTargets: 4, dt: 1 / 60 / perFrame });
    const startB = blend(at0, weightsB, localsB);
    const set = world.addParticles({ positions: [...startA, ...startB, startA[0], startA[1] - 0.3, startA[2], startB[0], startB[1] - 0.3, startB[2]], mass: 0.1, radius: 0.02 })!;
    world.addDistanceConstraints(set, [[0, 2], [1, 3]], { stiffness: 'hard' });
    const bones = world.addTargets(4, at0.flatMap((b) => [...b.p, ...b.q]))!;
    const a = world.attach(set, 0, { targets: bones, bones: [0, 2, 0, 0], weights: [...weightsA, 0, 0] }, { stiffness: 'pin' });
    world.attach(set, 1, { targets: bones, bones: [0, 1, 2, 3], weights: weightsB }, { stiffness: 'pin', local: localsB.flat() });
    assert.ok(dist(a.local, startA) < 1e-12, 'pin A starts where it is');
    let [errorA, errorB] = [0, 0];
    for (let frame = 1; frame <= 60; frame++) {
      const [from, to] = [(frame - 1) / 60, frame / 60];
      bones.setMatrices(matrices(to));
      for (let s = 0; s < perFrame; s++) {
        const t = (s + 1) / perFrame;
        world.step({ targetFraction: t });
        await world.read();
        const poses = [0, 1, 2, 3].map((k) => between(bone(k, from), bone(k, to), t));
        errorA = Math.max(errorA, dist(particle(set, 0), blend([poses[0], poses[2]], weightsA, localsA)));
        errorB = Math.max(errorB, dist(particle(set, 1), blend(poses, weightsB, localsB)));
      }
      assert.ok(set.positions.every(Number.isFinite), 'finite');
    }
    assert.equal(world.stepCount, 60 * perFrame);
    results.push(`${perFrame}/frame: two ${errorA.toExponential(2)} m, four ${errorB.toExponential(2)} m`);
    // f32 positions near 3 m are 2.4e-7 apart, and the matrices are f32
    assert.ok(errorA < 1e-6 && errorB < 1e-6, `${perFrame} steps a frame: pin errors ${errorA}, ${errorB}`);
    world.destroy();
  }
  console.log(`World skinned pins, largest distance from the CPU blend over 60 frames: ${results.join('; ')}`);
});

gpuTest('world skinned pins: a strip pinned across an elbow (forearm turning 90°) lies on the blend, turns where the blend turns, and hangs from it', async (device) => {
  // Upper arm along +x from the origin, forearm from the elbow at x 0.3, turning about y by 90°
  // over a second (smoothly, from rest to rest), then held a second. A 9 × 3 strip (5 cm) hangs
  // below the arm: its top row pinned to the skin (forearm weight 0 up to x 0.2, rising linearly to
  // 1 at x 0.4), the rows below free on hard constraints. Each frame: the pins against the CPU blend,
  // and the top row's turning angle at each pin (the kink) against the blend's; over the last 1.25 s
  // (two swings of a 0.1 m pendulum), the bottom row's mean offset from straight below its pin
  const world = await World.create({ device, maxBodies: 1, maxParticles: 27, maxTargets: 2, dt: 1 / 120 });
  const cols = 9;
  const xs = Array.from({ length: cols }, (_, i) => 0.1 + 0.05 * i);
  const positions: number[] = [];
  for (let j = 0; j < 3; j++) for (const x of xs) positions.push(x, 2 - 0.05 * j, 0);
  const strip = world.addParticles({ positions, mass: 0.01, radius: 0.01 })!;
  const pairs: [number, number][] = [];
  for (let j = 0; j < 3; j++) for (let i = 0; i < cols; i++) {
    if (j > 0 && i < cols - 1) pairs.push([cols * j + i, cols * j + i + 1]);
    if (j < 2) pairs.push([cols * j + i, cols * j + i + cols]);
  }
  const constraints = world.addDistanceConstraints(strip, pairs, { stiffness: 'hard' });
  const elbow: Vec3 = [0.3, 2, 0];
  const forearm = (time: number): Pose => {
    const x = Math.min(time, 1);
    return { p: elbow, q: axisAngle([0, 1, 0], (Math.PI / 2) * x * x * x * (10 - 15 * x + 6 * x * x)) };
  };
  const upper: Pose = { p: [0, 2, 0], q: [0, 0, 0, 1] };
  const arm = world.addTargets(2, [...upper.p, ...upper.q, ...forearm(0).p, ...forearm(0).q])!;
  const w = xs.map((x) => Math.min(Math.max((x - 0.2) / 0.2, 0), 1));
  world.attach(strip, xs.map((_, i) => i), { targets: arm, bones: xs.flatMap(() => [0, 1, 0, 0]), weights: w.flatMap((f) => [1 - f, f, 0, 0]) }, { stiffness: 'pin' });
  const turning = (row: Vec3[]) => row.slice(1, -1).map((p, i) => {
    const [a, b] = [[p[0] - row[i][0], p[2] - row[i][2]], [row[i + 2][0] - p[0], row[i + 2][2] - p[2]]];
    return Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]);
  });
  let pinError = 0;
  let kinkError = 0;
  let kink = 0;
  let stretch = 0;
  const hang = new Float64Array(2 * cols);
  let frames = 0;
  for (let frame = 1; frame <= 180; frame++) {
    const pose = forearm(frame / 60);
    arm.setPoses([...upper.p, ...upper.q, ...pose.p, ...pose.q]);
    world.update(1 / 60);
    await world.read();
    const expected = xs.map((x, i) => blend([upper, pose], [1 - w[i], w[i]], [inverse(upper, [x, 2, 0]), inverse(forearm(0), [x, 2, 0])]));
    const top = xs.map((_, i) => particle(strip, i));
    pinError = Math.max(pinError, ...top.map((p, i) => dist(p, expected[i])));
    const [got, want] = [turning(top), turning(expected)];
    kinkError = Math.max(kinkError, ...got.map((a, i) => Math.abs(a - want[i])));
    kink = Math.max(kink, ...got.map(Math.abs));
    for (const [k, [i, j]] of pairs.entries()) if (i >= cols) stretch = Math.max(stretch, Math.abs(dist(particle(strip, i), particle(strip, j)) - constraints.rest[k]) / constraints.rest[k]);
    assert.ok(strip.positions.every(Number.isFinite), 'finite');
    if (frame <= 105) continue;
    // The bottom row's horizontal offset from its column's pin, averaged
    for (let i = 0; i < cols; i++) {
      const [p, b] = [particle(strip, i), particle(strip, 2 * cols + i)];
      hang[2 * i] += b[0] - p[0];
      hang[2 * i + 1] += b[2] - p[2];
    }
    frames++;
  }
  let below = 0;
  for (let i = 0; i < cols; i++) below = Math.max(below, Math.hypot(hang[2 * i], hang[2 * i + 1]) / frames);
  // The blend shortens the pinned row across the elbow (the free rows below keep their length)
  const top = xs.map((_, i) => particle(strip, i));
  const span = top.slice(1).reduce((a, p, i) => a + dist(p, top[i]), 0);
  console.log(`World strip across an elbow (90°): pins within ${pinError.toExponential(2)} m of the blend; top-row turning within ${kinkError.toExponential(2)} rad of the blend's (largest turn ${kink.toFixed(3)} rad); free rows stretched ${(100 * stretch).toFixed(3)}% at most; pinned row ${span.toFixed(4)} m long (0.4 m straight); bottom row on average ${below.toExponential(2)} m from below its pin over the last 1.25 s`);
  assert.ok(pinError < 1e-6, `pins on the blend (${pinError})`);
  // The blend spreads the 90° turn over the four pins between x 0.2 and 0.4; the strip turns as it does
  assert.ok(kink > 0.3, `the strip turns at the elbow (${kink})`);
  assert.ok(kinkError < 1e-4, `no kink beyond the blend's (${kinkError})`);
  assert.ok(stretch < 2e-2, `the free rows hold together (${stretch})`);
  // The free rows keep their 0.4 m under a pinned row the blend lengthens and bends at four pins, so
  // the cloth below cannot lie exactly under each pin (bound set after the first measurement, 1.1 cm)
  assert.ok(below < 2e-2, `the strip hangs below its pins (${below})`);
  world.destroy();
});

gpuTest('world skinned anchors: a hard one trails a circling skin no more than a plain hard attachment its target; its anchor is the blend; a finite follow\'s effective stiffness at rest', async (device) => {
  // The D1-7 lag case (tests-gpu/world-particles.gpu.test.ts): a 4 × 4 sheet hung by a corner from a
  // point on a 0.5 m circle at π m/s. Plain: one target on the circle, a hard attachment. Skinned:
  // two targets 0.2 m either side of the point on a diameter turning at 3 rad/s (one also turning
  // about y), points at their origins, weights 1 and 1: a hard skinned anchor whose blend is the
  // point. Lag: the corner's distance from the point after each frame
  const centre: Vec3 = [0, 6, 0];
  const goal = (time: number): Vec3 => [centre[0] + 0.5 * Math.cos(2 * Math.PI * time), centre[1], centre[2] + 0.5 * Math.sin(2 * Math.PI * time)];
  const run = async (perFrame: number, skinned: boolean) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 16, maxTargets: 2, dt: 1 / 60 / perFrame });
    const h = 0.25 / Math.SQRT2;
    const positions: number[] = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) positions.push(goal(0)[0] + h * (i - j), 6 - h * (i + j), 0);
    const sheet = world.addParticles({ positions, mass: 0.1, radius: 0.03 })!;
    const pairs: [number, number][] = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      if (i < 3) pairs.push([4 * j + i, 4 * j + i + 1]);
      if (j < 3) pairs.push([4 * j + i, 4 * j + i + 4]);
    }
    world.addDistanceConstraints(sheet, pairs, { stiffness: 'hard' });
    const side = (time: number, s: number): Pose => {
      const g = goal(time);
      return { p: [g[0] + 0.2 * s * Math.cos(3 * time), g[1], g[2] + 0.2 * s * Math.sin(3 * time)], q: s > 0 ? axisAngle([0, 1, 0], 2 * Math.PI * time) : [0, 0, 0, 1] };
    };
    let targets: Target[];
    let locals: Vec3[] = [];
    let held = null as null | ReturnType<World['attach']>;
    if (skinned) {
      targets = [1, -1].map((s) => world.addTarget({ position: side(0, s).p, rotation: side(0, s).q })!);
      held = world.attach(sheet, 0, { targets, weights: [1, 1] }, { local: [0, 0, 0, 0, 0, 0] });
      locals = held.skin!.influences[0].map((i) => i.local);
    } else {
      targets = [world.addTarget({ position: goal(0) })!];
      world.attach(sheet, 0, targets[0]);
    }
    let lag = 0;
    let anchorError = 0;
    for (let frame = 1; frame <= 120; frame++) {
      const time = frame / 60;
      if (skinned) [1, -1].forEach((s, k) => targets[k].set({ position: side(time, s).p, rotation: side(time, s).q }));
      else targets[0].set({ position: goal(time) });
      world.update(1 / 60);
      await world.read();
      assert.ok(sheet.positions.every(Number.isFinite), 'finite');
      lag = Math.max(lag, dist(particle(sheet, 0), goal(time)));
      if (skinned && frame % 10 === 0) {
        // The world anchor (rA) as the frame's last step left it: the blend at the frame's poses
        const joints = await world.solver.readJoints();
        const o = held!.slot * JOINT_FLOATS + J_RA;
        const rA = joints.subarray(o, o + 3);
        anchorError = Math.max(anchorError, dist(rA, blend([side(time, 1), side(time, -1)], [1, 1], locals)), dist(rA, goal(time)));
      }
    }
    world.destroy();
    return { lag, anchorError };
  };
  const lines: string[] = [];
  for (const perFrame of [2, 4]) {
    const plain = await run(perFrame, false);
    const skin = await run(perFrame, true);
    lines.push(`${perFrame}/frame: plain ${plain.lag.toExponential(3)} m, skinned ${skin.lag.toExponential(3)} m (anchor within ${skin.anchorError.toExponential(2)} m of the blend)`);
    assert.ok(skin.anchorError < 2e-6, `the anchor is the blend (${skin.anchorError})`);
    // The same anchor path through two blended targets: the same lag, to f32 differences in the anchor
    assert.ok(skin.lag <= plain.lag * 1.01 + 1e-5, `${perFrame} steps a frame: skinned lag ${skin.lag} against plain ${plain.lag}`);
  }
  console.log(`World skinned hard anchor against a plain hard attachment, lag on a 0.5 m circle at π m/s: ${lines.join('; ')}`);

  // Soft follow (§5.3, §9.2 case 8): a 0.1 kg particle hung from a skinned anchor ramped to 1e3 N/m on
  // two still targets, and from a plain ramped attachment of the same stiffness on one target at the
  // blend. At rest after 5 s its sag d gives the stiffness the solver applies, m g / d
  const soft = async (skinned: boolean, stiffness = 1e3) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 1, maxTargets: 2, dt: 1 / 120 });
    const p = world.addParticles({ positions: [0, 3, 0], mass: 0.1, radius: 0.02 })!;
    if (skinned) world.attach(p, 0, { targets: [world.addTarget({ position: [-0.3, 3.2, 0], rotation: axisAngle([0, 0, 1], 0.4) })!, world.addTarget({ position: [0.3, 3, 0.1] })!], weights: [0.25, 0.75] }, { stiffness });
    else world.attach(p, 0, world.addTarget({ position: [0, 3, 0] })!, { stiffness });
    for (let k = 0; k < 600; k++) world.step();
    await world.read();
    const sag = 3 - particle(p, 0)[1];
    const drift = Math.hypot(particle(p, 0)[0], particle(p, 0)[2]);
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    const still = Math.abs(3 - particle(p, 0)[1] - sag);
    world.destroy();
    return { sag, drift, still };
  };
  const [s, q] = [await soft(true), await soft(false)];
  const kEff = (0.1 * 9.81) / s.sag;
  console.log(`World soft skinned follow at 1e3 N/m, 0.1 kg at rest: sag ${s.sag.toExponential(4)} m (plain ramped attachment ${q.sag.toExponential(4)} m), effective stiffness ${kEff.toFixed(1)} N/m (${((100 * kEff) / 1e3).toFixed(1)}% of 1e3); sideways ${s.drift.toExponential(2)} m; settled within ${s.still.toExponential(2)} m over the last 0.5 s`);
  assert.ok(s.sag > 0 && Number.isFinite(kEff), 'it sags under its weight');
  assert.ok(s.drift < 1e-5, `straight below the blend (${s.drift})`);
  assert.ok(s.still < 1e-5, `at rest (${s.still})`);
  assert.ok(Math.abs(s.sag - q.sag) <= 1e-3 * q.sag, `the plain ramped attachment's equilibrium (${s.sag} against ${q.sag})`);
  // For the record, a follow 100 times stiffer (f32 positions near 3 m resolve 2.4e-7 m of its ~1e-5 m sag)
  const [s5, q5] = [await soft(true, 1e5), await soft(false, 1e5)];
  console.log(`World soft skinned follow at 1e5 N/m: sag ${s5.sag.toExponential(3)} m (plain ${q5.sag.toExponential(3)} m), effective stiffness ${((0.1 * 9.81) / s5.sag).toExponential(3)} N/m`);
  assert.ok(s5.sag > 0 && Math.abs(s5.sag - q5.sag) <= 5e-7, `stiffer: as the plain attachment (${s5.sag} against ${q5.sag})`);
});

gpuTest('world skinned pins: teleporting one influence puts the pins on the new blend at rest and moves the sheet with no velocity spike; an ordinary set does not', async (device) => {
  const run = async (teleport: boolean) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 16, maxTargets: 2, dt: 1 / 120 });
    const positions: number[] = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) positions.push(-0.375 + 0.25 * i, 4 - 0.25 * j, 0);
    const sheet = world.addParticles({ positions, mass: 0.1, radius: 0.02 })!;
    const pairs: [number, number][] = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      if (i < 3) pairs.push([4 * j + i, 4 * j + i + 1]);
      if (j < 3) pairs.push([4 * j + i, 4 * j + i + 4]);
    }
    world.addDistanceConstraints(sheet, pairs, { stiffness: 'hard' });
    const a = world.addTarget({ position: [-0.5, 4, 0] })!;
    const b = world.addTarget({ position: [0.5, 4, 0] })!;
    // Each top particle weighted from a (left) to b (right)
    const pins = world.attach(sheet, [0, 1, 2, 3], { targets: [a, b], bones: [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], weights: [1, 0, 0, 0, 2, 1, 0, 0, 1, 2, 0, 0, 0, 1, 0, 0] }, { stiffness: 'pin' });
    for (let k = 0; k < 240; k++) world.step();
    a.set({ position: [-0.5, 4.5, 0] }, { teleport });
    world.step();
    await world.read();
    const moved: Pose = { p: [-0.5, 4.5, 0], q: [0, 0, 0, 1] };
    const still: Pose = { p: [0.5, 4, 0], q: [0, 0, 0, 1] };
    const pinGap = Math.max(...[0, 1, 2, 3].map((i) => {
      const inf = pins.skin!.influences[i];
      return dist(particle(sheet, i), blend(inf.map((x) => (x.target === 0 ? moved : still)), inf.map((x) => x.weight), inf.map((x) => x.local)));
    }));
    const pinSpeed = Math.max(...[0, 1, 2, 3].map((i) => Math.hypot(...particle(sheet, i, 'velocities'))));
    let spike = 0;
    let clothSpeed = 0;
    for (let k = 0; k < 120; k++) {
      if (k) {
        world.step();
        await world.read();
      }
      for (let i = 4; i < 16; i++) clothSpeed = Math.max(clothSpeed, Math.hypot(...particle(sheet, i, 'velocities')));
      if (k < 5) spike = clothSpeed;
    }
    assert.ok(sheet.positions.every(Number.isFinite), 'finite');
    world.destroy();
    return { pinGap, pinSpeed, spike, clothSpeed };
  };
  const jump = await run(true);
  const move = await run(false);
  console.log(`World skinned pins, one of two influences teleported 0.5 m: pins ${jump.pinGap.toExponential(2)} m from the new blend at ${jump.pinSpeed.toExponential(2)} m/s; sheet peak ${jump.spike.toExponential(3)} m/s over 5 steps, ${jump.clothSpeed.toExponential(3)} m/s over 1 s. Ordinary set: pins at ${move.pinSpeed.toExponential(3)} m/s, sheet peak ${move.spike.toExponential(3)} m/s over 5 steps`);
  assert.ok(jump.pinGap < 1e-6, `teleport: pins on the new blend (${jump.pinGap})`);
  assert.equal(jump.pinSpeed, 0, 'teleport: pins at rest');
  // The plain pins' teleport bounds (tests-gpu/world-pins.gpu.test.ts)
  assert.ok(jump.spike < 1.5, `teleport: sheet peak speed over 5 steps ${jump.spike}`);
  assert.ok(jump.clothSpeed < Math.sqrt(2 * 9.81 * 0.75), `teleport: sheet peak speed over 1 s ${jump.clothSpeed}`);
  assert.ok(move.pinSpeed > 10, `ordinary set: the pins move at the jump's speed (${move.pinSpeed})`);
  assert.ok(move.spike > 5 * jump.spike, 'ordinary set: the sheet is yanked');
});

gpuTest('world skinned pins: removing a target or the group gives the particles their mass back and they fall freely; reused particle and link slots carry nothing stale', async (device) => {
  const world = await World.create({ device, maxBodies: 1, maxParticles: 4, maxTargets: 4, dt: 1 / 60 });
  const ps = world.addParticles({ positions: [0, 5, 0, 1, 5, 0, 2, 5, 0], radius: 0.05 })!;
  const group = world.addTargets(2, [0, 5, 0, 0, 0, 0, 1, 2, 5, 0, 0, 0, 0, 1])!;
  const loose = world.addTarget({ position: [1, 6, 0] })!;
  const pins = world.attach(ps, [0, 2], { targets: group, bones: [0, 1, 0, 0, 0, 1, 0, 0], weights: [3, 1, 0, 0, 1, 3, 0, 0] }, { stiffness: 'pin' });
  const middle = world.attach(ps, 1, { targets: [group.target(0), loose], weights: [1, 1] }, { stiffness: 'pin' });
  for (let k = 0; k < 60; k++) world.step();
  await world.read();
  assert.ok([0, 1, 2].every((i) => dist(particle(ps, i), [i, 5, 0]) < 1e-6), 'held against gravity');
  loose.remove();
  assert.deepEqual([middle.holding, pins.holding], [false, true]);
  const n = 30;
  const fall = (9.81 * (1 / 60) ** 2 * (n * (n + 1))) / 2;
  for (let k = 0; k < n; k++) world.step();
  await world.read();
  const freed = dist(particle(ps, 1), [1, 5 - fall, 0]);
  const held = Math.max(dist(particle(ps, 0), [0, 5, 0]), dist(particle(ps, 2), [2, 5, 0]));
  group.remove();
  assert.equal(pins.holding, false);
  for (let k = 0; k < n; k++) world.step();
  await world.read();
  const freedAll = Math.max(dist(particle(ps, 0), [0, 5 - fall, 0]), dist(particle(ps, 2), [2, 5 - fall, 0]));
  // A new set in the same slots, and new targets in the freed records: nothing drives the set
  ps.remove();
  const again = world.addParticles({ positions: [10, 5, 0, 11, 5, 0, 12, 5, 0], radius: 0.05 })!;
  assert.equal(again.offset, ps.offset, 'the same slots');
  const bones = world.addTargets(2, [0, 5, 0, 0, 0, 0, 1, 2, 5, 0, 0, 0, 0, 1])!;
  for (let f = 1; f <= n; f++) {
    bones.setPoses([0, 5 + f / 10, 0, 0, 0, 0, 1, 2, 5 + f / 10, 0, 0, 0, 0, 1]);
    world.step();
  }
  await world.read();
  const reused = Math.max(...[0, 1, 2].map((i) => dist(particle(again, i), [10 + i, 5 - fall, 0])));
  // And a new skinned pin there follows its blend from where it is
  const pin = world.attach(again, 1, { targets: bones, weights: [1, 1] }, { stiffness: 'pin' });
  bones.setPoses([0, 9, 0, 0, 0, 0, 1, 2, 9, 1, 0, 0, 0, 1]);
  world.step();
  await world.read();
  const inf = pin.skin!.influences[0];
  const want = blend([{ p: [0, 9, 0], q: [0, 0, 0, 1] }, { p: [2, 9, 1], q: [0, 0, 0, 1] }], inf.map((i) => i.weight), inf.map((i) => i.local));
  const follows = dist(particle(again, 1), want);
  console.log(`World skinned pins removed: a freed particle falls within ${freed.toExponential(2)} m of free fall while its neighbours stay within ${held.toExponential(2)} m; all freed ${freedAll.toExponential(2)} m; reused slots ${reused.toExponential(2)} m; a new pin there ${follows.toExponential(2)} m from its blend`);
  // Implicit Euler from rest (tests-gpu/world-pins.gpu.test.ts)
  assert.ok(freed < 1e-3 && freedAll < 1e-3 && reused < 1e-3, `free fall: ${freed}, ${freedAll}, ${reused}`);
  assert.ok(held < 1e-6, `the others stay pinned (${held})`);
  assert.ok(follows < 1e-6, `the new pin holds (${follows})`);
  world.destroy();
});
