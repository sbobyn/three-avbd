// Kinematic targets on the GPU (docs/DEFORMABLES_DESIGN.md §4, D1-6): the applyTargets pre-pass
// against the host paths it replaces. The CPU reference has no moving targets, so the oracle is
// built by construction: a step whose anchors the host wrote (setWorldAnchor; the reference's
// joint anchors) or whose kinematic velocity the host wrote (the body record; World.moveTo's
// BodyMover) at the same interpolated pose.
//
// - Seeded single steps: world anchors on a target (a particle's ball joint, a world-point distance
//   element, a box's ball joint off its centre) match the host-written anchors and the reference;
//   a target-driven fixed box carrying a resting box matches host-written velocities.
// - Multi-step: a target on a circle carries a hanging particle chain; a target-driven paddle
//   pushes a resting box as World.moveTo's path does.
// - Interpolation within a frame, and teleports (no velocity spike).
// - No readback, buffer or bind group on the step path while targets drive things.
// - The harness's GPU backend runs a version 2 spec with a static target and attachments.

import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, J_RA, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { BodyMover } from '../src/avbd3d/gpu/body-mover.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { avbdGpu3D, avbdReference3D } from '../src/harness/backend.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';
import { gpuTest } from './device.ts';

type V3 = number[];
type Q = number[];

// --- Poses in f64, as applyTargets computes them in f32 (wgsl-targets.ts) -----------------------

const qmul = (a: Q, b: Q): Q => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qconj = (q: Q): Q => [-q[0], -q[1], -q[2], q[3]];
const rotate = (q: Q, v: V3): V3 => qmul(qmul(q, [...v, 0]), qconj(q)).slice(0, 3);
const axisAngle = (axis: V3, angle: number): Q => {
  const n = Math.hypot(...axis);
  const s = Math.sin(angle / 2) / n;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};
function slerp(a: Q, b: Q, t: number): Q {
  const c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const s = c < 0 ? -1 : 1;
  const d = Math.abs(c);
  if (d > 0.9995) {
    const m = a.map((x, k) => x + (s * b[k] - x) * t);
    const n = Math.hypot(...m);
    return m.map((x) => x / n);
  }
  const angle = Math.acos(d);
  return a.map((x, k) => (x * Math.sin((1 - t) * angle) + b[k] * s * Math.sin(t * angle)) / Math.sin(angle));
}
interface Pose { p: V3; q: Q }
const lerpPose = (a: Pose, b: Pose, t: number): Pose => ({ p: a.p.map((x, k) => x + (b.p[k] - x) * t), q: slerp(a.q, b.q, t) });
const apply = (pose: Pose, local: V3): V3 => rotate(pose.q, local).map((x, k) => x + pose.p[k]);
const flat = (pose: Pose): number[] => [...pose.p, ...pose.q];

/** body-mover.ts with one step left: the velocities that take a body at (x, r) onto (p, q) over dt. */
function moverVelocity(x: V3, r: Q, p: V3, q: Q, dt: number): { v: V3; w: V3 } {
  const v = p.map((pk, k) => (pk - x[k]) / dt);
  let d = qmul(q, qconj(r));
  const n = Math.hypot(...d);
  d = d.map((c) => c / n);
  if (d[3] < 0) d = d.map((c) => -c);
  const sine = Math.hypot(d[0], d[1], d[2]);
  if (!(sine > 1e-7)) return { v, w: [0, 0, 0] };
  const half = Math.atan2(sine, Math.max(d[3], 0));
  const k = (2 * Math.tan(Math.min(half, 1.5706963))) / dt / sine;
  return { v, w: [d[0] * k, d[1] * k, d[2] * k] };
}

// --- Solvers ----------------------------------------------------------------------------------

/** A solver seeded from `ref` with the reference's exact rules and Gauss-Seidel order (distance.gpu.test.ts). */
function seeded(device: GPUDevice, ref: Solver, maxTargets = 0): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, maxTargets });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** Every block's position, rotation, velocity and angular velocity (rigid bodies, then particles). */
async function state(gpu: GpuSolver3D): Promise<number[][]> {
  const [bodies, particles] = await Promise.all([gpu.readBodies(), gpu.particleCount ? gpu.readParticles() : new Float32Array(0)]);
  const out: number[][] = [];
  const take = (f: Float32Array, i: number) => {
    const o = i * BODY_FLOATS;
    out.push([...f.subarray(o + B_POS, o + B_POS + 3), ...f.subarray(o + B_ROT, o + B_ROT + 4), ...f.subarray(o + B_VEL, o + B_VEL + 3), ...f.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)]);
  };
  for (let i = 0; i < gpu.bodyCount; i++) take(bodies, i);
  for (let k = 0; k < gpu.particleCount; k++) take(particles, k);
  return out;
}

const largest = (a: number[][], b: number[][], lanes: (k: number) => boolean = () => true): number =>
  Math.max(0, ...a.flatMap((row, i) => row.map((x, k) => (lanes(k) ? Math.abs(x - b[i][k]) : 0))));
const POSE = (k: number) => k < 7;
const VELOCITY = (k: number) => k >= 7;

/** A world anchor's world point (rA xyz) as the GPU holds it. */
async function anchors(gpu: GpuSolver3D, slots: number[]): Promise<V3[]> {
  const j = await gpu.readJoints();
  return slots.map((s) => [...j.subarray(s * JOINT_FLOATS + J_RA, s * JOINT_FLOATS + J_RA + 3)]);
}

const dist = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// --- Tests ------------------------------------------------------------------------------------

/**
 * Three world anchors on one target: a particle's hard ball joint (slot 0), a hard world-point
 * distance element on a second particle (slot 1) and a box's hard ball joint at a corner (slot 2).
 */
function anchorScene(): { ref: Solver; locals: V3[]; prev: Pose; cur: Pose } {
  const ref = new Solver();
  const box = new Rigid(ref, [0.6, 0.4, 0.5], 2, 0.5, [1.6, 0.1, 5.3], [0, 0.3, 0]);
  box.velocityAng.set([0.2, -0.1, 0.4]);
  const p = new Particle(ref, 1, 0.1, [0.5, 0, 5.2], [0, 1, 0]);
  const q = new Particle(ref, 0.5, 0.1, [-0.4, 0.6, 5.1]);
  const prev: Pose = { p: [0.4, 0.1, 5.9], q: axisAngle([0, 0, 1], 0.5) };
  const cur: Pose = { p: [0.55, -0.05, 6.05], q: axisAngle([1, 0.3, 0], 0.35) };
  const locals = [[0, 0, -0.4], [-0.6, 0.3, 0], [1.1, 0, -0.5]];
  // Starting anchors where the frame starts (the target pass rewrites them each step)
  new Joint(ref, null, p, apply(prev, locals[0]), [0, 0, 0], Infinity, 0);
  new DistanceConstraint(ref, null, q, apply(prev, locals[1]), [0, 0, 0], null, 1);
  new Joint(ref, null, box, apply(prev, locals[2]), [0.3, 0.2, 0.25], Infinity, 0);
  return { ref, locals, prev, cur };
}

gpuTest('targets: a seeded step with anchors on a target matches host-written anchors and the reference', async (device) => {
  let worstHost = 0;
  let worstVel = 0;
  let worstRef = 0;
  for (const fraction of [0.5, 1]) {
    const { ref, locals, prev, cur } = anchorScene();
    for (let s = 0; s < 3; s++) ref.step();
    const driven = seeded(device, ref, 1);
    const host = seeded(device, ref);
    driven.writeTargets(0, flat(prev));
    driven.writeTargets(0, flat(cur));
    locals.forEach((local, slot) => driven.linkTarget(0, { joint: slot }, { position: local }));
    const pose = lerpPose(prev, cur, fraction);
    const want = locals.map((l) => apply(pose, l));
    want.forEach((a, slot) => host.setWorldAnchor(slot, a));
    ref.forces.filter((f) => f instanceof Joint || f instanceof DistanceConstraint).forEach((f, slot) => f.rA.set(want[slot]));
    driven.step({ targetFraction: fraction });
    host.step();
    ref.step();
    const [a, b] = await Promise.all([state(driven), state(host)]);
    const got = await anchors(driven, [0, 1, 2]);
    // The anchors are the interpolated target applied to the offsets, computed in f32 (|x| < 7)
    const anchorErr = Math.max(...got.map((g, k) => dist(g, want[k])));
    assert.ok(anchorErr < 2e-6, `fraction ${fraction}: anchor error ${anchorErr}`);
    // Host-written f32 anchors against GPU-computed ones: a few ulps of the poses, carried through
    // one step; velocities are pose differences over dt, so their tolerance is the poses' over dt
    const d = largest(a, b, POSE);
    const dv = largest(a, b, VELOCITY);
    worstHost = Math.max(worstHost, d);
    worstVel = Math.max(worstVel, dv);
    assert.ok(d < 1e-5, `fraction ${fraction}: driven vs host-written poses ${d}`);
    assert.ok(dv < 1e-5 / ref.dt, `fraction ${fraction}: driven vs host-written velocities ${dv}`);
    // And the reference with the same anchors (f64): the seeded-step tolerance of distance.gpu.test.ts
    const refState = [ref.bodies[0], ref.bodies[1], ref.bodies[2]].map((body) => [...body.positionLin, ...(body.particle ? [] : body.positionAng)]);
    const gpuState = [a[0].slice(0, 7), a[1].slice(0, 3), a[2].slice(0, 3)];
    const r = Math.max(...refState.map((row, i) => Math.max(...row.map((x, k) => Math.abs(x - gpuState[i][k])))));
    worstRef = Math.max(worstRef, r);
    assert.ok(r < 1e-5, `fraction ${fraction}: driven vs reference poses ${r}`);
    driven.destroy();
    host.destroy();
  }
  console.log(`anchors on a target, one step: vs host-written poses ${worstHost.toExponential(2)}, velocities ${worstVel.toExponential(2)}; vs reference poses ${worstRef.toExponential(2)}`);
});

/** A ground, a fixed paddle (slot 1) carrying a resting box (slot 2) and a box beside it (slot 3). */
function paddleScene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(ref, [1.2, 1.2, 0.2], 0, 0.6, [0, 0, 1]);
  new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.6, [0.1, 0, 1.35]);
  new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [1.2, 0, 0.25]);
  return ref;
}

gpuTest('targets: a seeded step with a target-driven fixed body matches host-written velocities', async (device) => {
  let worst = 0;
  let worstVel = 0;
  for (const [offset, move] of [
    [{ p: [0, 0, 0], q: [0, 0, 0, 1] }, { p: [0.05, 0.01, 0.02], q: axisAngle([0, 1, 0], 0.05) }],
    [{ p: [0.1, 0, -0.2], q: axisAngle([0, 0, 1], 0.3) }, { p: [-0.02, 0.03, 0], q: axisAngle([1, 1, 0], 0.08) }],
  ] as [Pose, Pose][]) {
    const ref = paddleScene();
    for (let s = 0; s < 20; s++) ref.step();
    const driven = seeded(device, ref, 2);
    const host = seeded(device, ref);
    const dt = ref.dt;
    // The paddle's pose is the target's times the offset: the target that holds it where it is, then one moved
    const paddle: Pose = { p: [...ref.bodies[1].positionLin], q: [...ref.bodies[1].positionAng] };
    const at = (target: Pose): Pose => ({ p: apply(target, offset.p), q: qmul(target.q, offset.q) });
    const start: Pose = { q: qmul(paddle.q, qconj(offset.q)), p: [] };
    start.p = paddle.p.map((x, k) => x - rotate(start.q, offset.p)[k]);
    const end: Pose = { p: start.p.map((x, k) => x + move.p[k]), q: qmul(move.q, start.q) };
    driven.writeTargets(1, flat(start));
    driven.writeTargets(1, flat(end));
    driven.linkTarget(1, { body: 1 }, { position: offset.p, rotation: offset.q });
    for (const t of [0.5, 1]) {
      const [cur] = (await state(host)).slice(1, 2);
      const goal = at(lerpPose(start, end, t));
      const { v, w } = moverVelocity(cur.slice(0, 3), cur.slice(3, 7), goal.p, goal.q, dt);
      device.queue.writeBuffer(host.bodyBuffer, (BODY_FLOATS + B_VEL) * 4, new Float32Array(v));
      device.queue.writeBuffer(host.bodyBuffer, (BODY_FLOATS + B_ANGVEL) * 4, new Float32Array(w));
      driven.step({ targetFraction: t });
      host.step();
      const [a, b] = await Promise.all([state(driven), state(host)]);
      const d = largest(a, b, POSE);
      const dv = largest(a, b, VELOCITY);
      worst = Math.max(worst, d);
      worstVel = Math.max(worstVel, dv);
      // f32 velocities from the GPU against f64 ones rounded once: a few ulps of the poses, and
      // velocities (pose differences over dt) within the poses' tolerance over dt
      assert.ok(d < 1e-5, `t ${t}: driven vs host-written poses ${d}`);
      assert.ok(dv < 1e-5 / dt, `t ${t}: driven vs host-written velocities ${dv}`);
      // The paddle reached the target's pose; the box on it moved with it
      const p = a[1];
      assert.ok(dist(p.slice(0, 3), goal.p) < 2e-6, `t ${t}: paddle at the target (${dist(p.slice(0, 3), goal.p)})`);
    }
    driven.destroy();
    host.destroy();
  }
  console.log(`target-driven fixed body, two steps: vs host-written velocities, poses ${worst.toExponential(2)}, velocities ${worstVel.toExponential(2)}`);
});

gpuTest('targets: a target on a circle carries a hanging particle chain, as host-written anchors do', async (device) => {
  const build = () => {
    const ref = new Solver();
    ref.dt = 1 / 120;
    let prev = new Particle(ref, 0.5, 0.05, [0.5, 0, 6]);
    new Joint(ref, null, prev, [0.5, 0, 6], [0, 0, 0], Infinity, 0);
    for (let i = 1; i <= 4; i++) {
      const p = new Particle(ref, 0.5, 0.05, [0.5, 0, 6 - 0.5 * i]);
      new DistanceConstraint(ref, prev, p, [0, 0, 0], [0, 0, 0], null, 0.5);
      prev = p;
    }
    return ref;
  };
  const target = (time: number): Pose => ({ p: [0.5 * Math.cos(2 * Math.PI * time), 0.5 * Math.sin(2 * Math.PI * time), 6], q: [0, 0, 0, 1] });
  const ref = build();
  const driven = seeded(device, ref, 1);
  const host = seeded(device, build());
  driven.writeTargets(0, flat(target(0)));
  driven.linkTarget(0, { joint: 0 });
  const perFrame = 2;
  let attach = 0;
  let stretch = 0;
  let drift = 0;
  let swing = 0;
  for (let frame = 1; frame <= 120; frame++) {
    driven.writeTargets(0, flat(target(frame / 60)));
    for (let k = 0; k < perFrame; k++) {
      const t = (k + 1) / perFrame;
      host.setWorldAnchor(0, lerpPose(target((frame - 1) / 60), target(frame / 60), t).p);
      driven.step({ targetFraction: t });
      host.step();
    }
    if (frame % 10) continue;
    const [a, b] = await Promise.all([state(driven), state(host)]);
    // The attached particle stays on the target; the hard links keep their length
    attach = Math.max(attach, dist(a[0].slice(0, 3), target(frame / 60).p));
    for (let i = 1; i < 5; i++) stretch = Math.max(stretch, Math.abs(dist(a[i].slice(0, 3), a[i - 1].slice(0, 3)) - 0.5));
    drift = Math.max(drift, largest(a, b, POSE));
    swing = Math.max(swing, Math.hypot(a[4][0] - 0.5, a[4][1]));
    assert.ok(a.every((row) => row.every(Number.isFinite)));
  }
  console.log(`circle: attachment error ${attach.toExponential(2)} m, link stretch ${stretch.toExponential(2)} m, driven vs host-written ${drift.toExponential(2)} m`);
  // The target attachment is the host-written world anchor's row, so it lags as that does: the
  // anchor's move each step (pi m/s × dt = 2.6 cm) enters C(x-), and the hard row's Eq. 18
  // stabilization keeps alpha (0.99) of it, so the particle trails by up to alpha·v·dt/(1 - alpha)
  // (2.6 m; the 0.5 m circle bounds it). Measured on the M4 Max, 2026-12-03: 0.758 m, the same on
  // both paths (docs/DEFORMABLES_DESIGN.md §4 correction). The assertions are the paths' agreement
  // and the hard links; the lag bound is the measurement with headroom, not a tracking claim
  assert.ok(drift < 1e-4, `driven vs host-written ${drift}`);
  assert.ok(stretch < 2e-2, `link stretch ${stretch}`);
  assert.ok(attach < 0.85, `attachment lag ${attach}`);
  // The chain is carried round: its bottom leaves the start's vertical line
  assert.ok(swing > 0.1, `the chain follows the target (bottom moved ${swing} m)`);
  driven.destroy();
  host.destroy();
});

gpuTest('targets: a target-driven paddle pushes a resting box as World.moveTo\'s host path does', async (device) => {
  const build = () => {
    const ref = new Solver();
    new Rigid(ref, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
    new Rigid(ref, [0.3, 1, 0.6], 0, 0.5, [-1, 0, 0.3]);
    new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [0, 0, 0.25]);
    for (let s = 0; s < 30; s++) ref.step();
    return ref;
  };
  const driven = seeded(device, build(), 1);
  const host = seeded(device, build());
  const mover = new BodyMover(device, host.bodyBuffer, host.bodyCapacity);
  const dt = 1 / 60;
  const paddle = (time: number): Pose => ({ p: [-1 + Math.min(time, 1.5), 0, 0.3], q: [0, 0, 0, 1] });
  driven.writeTargets(0, flat(paddle(0)));
  driven.linkTarget(0, { body: 1 });
  const perFrame = 2;
  for (let frame = 1; frame <= 120; frame++) {
    driven.writeTargets(0, flat(paddle(frame / 60)));
    for (let k = 0; k < perFrame; k++) {
      const t = (k + 1) / perFrame;
      const goal = lerpPose(paddle((frame - 1) / 60), paddle(frame / 60), t);
      mover.apply([{ index: 1, position: goal.p, rotation: goal.q, left: 1, dt: dt / perFrame }]);
      driven.params.dt = host.params.dt = dt / perFrame;
      driven.step({ targetFraction: t });
      host.step();
    }
  }
  const [a, b] = await Promise.all([state(driven), state(host)]);
  const d = largest(a, b, POSE);
  console.log(`paddle: box at x ${a[2][0].toFixed(4)} (host path ${b[2][0].toFixed(4)}), largest pose difference ${d.toExponential(2)}`);
  assert.ok(a[2][0] > 0.4, `the box was pushed (${a[2][0]})`);
  assert.ok(dist(a[1].slice(0, 3), paddle(2).p) < 1e-5, 'the paddle ends at the target');
  assert.ok(a[1].slice(7).every((v) => Math.abs(v) < 1e-3), 'and stops there (the target stopped)');
  assert.ok(d < 1e-3, `driven vs host path ${d}`);
  mover.destroy();
  driven.destroy();
  host.destroy();
});

gpuTest('targets: within a frame the anchor passes through the interpolated poses; a teleport jumps with no velocity', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(ref, [0.5, 0.5, 0.5], 0, 0.5, [3, 0, 2]);
  const p = new Particle(ref, 1, 0.05, [0, 0, 4]);
  new Joint(ref, null, p, [0, 0, 4], [0, 0, 0], Infinity, 0);
  const gpu = seeded(device, ref, 2);
  const a: Pose = { p: [0, 0, 4], q: [0, 0, 0, 1] };
  const b: Pose = { p: [0.4, -0.2, 4.3], q: axisAngle([0, 1, 1], 1.2) };
  const local = [0.2, 0, 0.1];
  gpu.writeTargets(0, flat(a));
  gpu.writeTargets(0, flat(b));
  gpu.linkTarget(0, { joint: 0 }, { position: local });
  const n = 4;
  let worst = 0;
  for (let k = 0; k < n; k++) {
    gpu.step({ targetFraction: (k + 1) / n });
    const [got] = await anchors(gpu, [0]);
    const err = dist(got, apply(lerpPose(a, b, (k + 1) / n), local));
    worst = Math.max(worst, err);
    assert.ok(err < 2e-6, `step ${k}: anchor ${got} off the interpolated pose by ${err}`);
  }
  console.log(`interpolation, ${n} steps: anchor error ${worst.toExponential(2)}`);

  // A fixed box on target 1: placed by its first write, then moved 3 m by a teleport and by a plain write
  const box = (pos: V3): Pose => ({ p: pos, q: axisAngle([0, 0, 1], pos[0]) });
  gpu.writeTargets(1, flat(box([3, 0, 2])));
  gpu.linkTarget(1, { body: 1 });
  gpu.step({ targetFraction: 0.25 });
  for (const teleport of [true, false]) {
    gpu.writeTargets(1, flat(box(teleport ? [6, 1, 2] : [3, 0, 2])), { teleport });
    // A teleported anchor is not interpolated either: the frame's pose from the first step
    gpu.writeTargets(0, flat(teleport ? a : b), { teleport });
    gpu.step({ targetFraction: 0.25 });
    const [s] = (await state(gpu)).slice(1, 2);
    const [anchor] = await anchors(gpu, [0]);
    const goal = box(teleport ? [6, 1, 2] : [3, 0, 2]);
    if (teleport) {
      assert.ok(dist(s.slice(0, 3), goal.p) < 1e-6, `teleported to the target (${s.slice(0, 3)})`);
      assert.ok(Math.abs(Math.abs(s.slice(3, 7).reduce((x, v, k) => x + v * goal.q[k], 0)) - 1) < 1e-6, 'and turned to it');
      assert.deepEqual(s.slice(7), [0, 0, 0, 0, 0, 0], 'with no velocity');
      assert.ok(dist(anchor, apply(a, local)) < 2e-6, 'the anchor at the frame\'s pose');
    } else {
      // Back by a plain write: a quarter of the way, at the speed that takes it there in one step
      const want = lerpPose(box([6, 1, 2]), goal, 0.25).p;
      assert.ok(dist(s.slice(0, 3), want) < 1e-5, `moved a quarter of the way (${s.slice(0, 3)} vs ${want})`);
      assert.ok(Math.hypot(...s.slice(7, 10)) > 30, `a plain write moves it by velocity (${Math.hypot(...s.slice(7, 10))} m/s)`);
    }
  }
  gpu.destroy();
});

gpuTest('targets: the step path maps nothing, reads nothing back and makes no buffer or bind group while targets drive things', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(ref, [1, 1, 0.2], 0, 0.5, [0, 0, 1]);
  new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.5, [0, 0, 1.3]);
  const p = new Particle(ref, 1, 0.05, [2, 0, 3]);
  new Joint(ref, null, p, [2, 0, 3.5], [0, 0, 0], Infinity, 0);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, maxTargets: 2 });
  gpu.writeTargets(0, [0, 0, 1, 0, 0, 0, 1, 2, 0, 3.5, 0, 0, 0, 1]);
  gpu.linkTarget(0, { body: gpu.gpuIndex(1) });
  gpu.linkTarget(1, { joint: 0 });
  for (let k = 0; k < 3; k++) gpu.step();
  await device.queue.onSubmittedWorkDone();

  const B = GPUBuffer.prototype;
  const E = GPUCommandEncoder.prototype;
  const P = GPUComputePassEncoder.prototype;
  const Q = GPUQueue.prototype;
  const saved = { mapAsync: B.mapAsync, getMappedRange: B.getMappedRange, copy: E.copyBufferToBuffer, setPipeline: P.setPipeline, writeBuffer: Q.writeBuffer, createBuffer: device.createBuffer, createBindGroup: device.createBindGroup };
  const calls: string[] = [];
  B.mapAsync = function (this: GPUBuffer, ...args: Parameters<GPUBuffer['mapAsync']>) { calls.push(`map ${this.label}`); return saved.mapAsync.apply(this, args); };
  B.getMappedRange = function (this: GPUBuffer, ...args: Parameters<GPUBuffer['getMappedRange']>) { calls.push(`range ${this.label}`); return saved.getMappedRange.apply(this, args); };
  E.copyBufferToBuffer = function (this: GPUCommandEncoder, ...args: unknown[]) { calls.push('copy'); return (saved.copy as (...a: unknown[]) => void).apply(this, args); } as GPUCommandEncoder['copyBufferToBuffer'];
  P.setPipeline = function (this: GPUComputePassEncoder, pipeline: GPUComputePipeline) { if (pipeline.label === 'applyTargets') calls.push('applyTargets'); return saved.setPipeline.call(this, pipeline); };
  Q.writeBuffer = function (this: GPUQueue, buffer: GPUBuffer, ...rest: unknown[]) { calls.push(`write ${buffer.label}`); return (saved.writeBuffer as (...a: unknown[]) => void).apply(this, [buffer, ...rest]); } as GPUQueue['writeBuffer'];
  device.createBuffer = (d: GPUBufferDescriptor) => { calls.push(`buffer ${d.label}`); return saved.createBuffer.call(device, d); };
  device.createBindGroup = (d: GPUBindGroupDescriptor) => { calls.push('group'); return saved.createBindGroup.call(device, d); };
  try {
    for (let frame = 0; frame < 4; frame++) {
      gpu.writeTargets(0, [0.1 * frame, 0, 1, 0, 0, 0, 1, 2 + 0.1 * frame, 0, 3.5, 0, 0, 0, 1]);
      for (let k = 0; k < 3; k++) gpu.step({ targetFraction: (k + 1) / 3 });
    }
  } finally {
    Object.assign(B, { mapAsync: saved.mapAsync, getMappedRange: saved.getMappedRange });
    Object.assign(E, { copyBufferToBuffer: saved.copy });
    Object.assign(P, { setPipeline: saved.setPipeline });
    Object.assign(Q, { writeBuffer: saved.writeBuffer });
    device.createBuffer = saved.createBuffer;
    device.createBindGroup = saved.createBindGroup;
  }
  assert.equal(calls.filter((c) => c === 'applyTargets').length, 12, 'the pass ran every step');
  const other = calls.filter((c) => c !== 'applyTargets');
  // Uploads only: the frame's targets, each step's params (and pass constants when alpha changes)
  const allowed = ['write params 3d', 'write pass constants', 'write targets'];
  assert.deepEqual(other.filter((c) => !allowed.includes(c)), [], 'no other call');
  assert.equal(other.filter((c) => c === 'write targets').length, 4, 'one target upload per frame');
  assert.ok(!other.some((c) => /^(map|range|copy|buffer|group)/.test(c)), `no map, readback copy, buffer or bind group: ${other.filter((c) => /^(map|range|copy|buffer|group)/.test(c))}`);
  gpu.destroy();
});

/** A version 2 spec: a turned static target holding a particle (attachment), a second particle (distance element) and a box (attachment at its corner). */
function targetSpec(): SceneSpec3D {
  const solver = new Solver();
  new Rigid(solver, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(solver, [0.6, 0.4, 0.4], 1, 0.5, [1.4, 0, 4.6], [0, 0.4, 0]);
  new Particle(solver, 1, 0.05, [0.2, 0, 4.7], [0, 0.5, 0]);
  new Particle(solver, 0.5, 0.05, [-0.6, 0.3, 4.6]);
  const spec = specFromSolver3D(solver, 'static target');
  spec.elements = [
    { type: 'attachment', blocks: [null, { particle: 0 }], target: 0, anchors: [[0.1, 0, -0.2], [0, 0, 0]], stiffness: null },
    { type: 'distance', blocks: [null, { particle: 1 }], target: 0, anchors: [[-0.5, 0.2, 0], [0, 0, 0]], stiffness: null, rest: 0.8 },
    { type: 'attachment', blocks: [null, { body: 1 }], target: 0, anchors: [[1, 0, -0.3], [0.3, 0.2, 0.2]], stiffness: null },
  ];
  spec.targets = [{ name: 'hand', position: [0.1, 0, 5], rotation: [0, 0, Math.sin(0.3), Math.cos(0.3)] }];
  return spec;
}

gpuTest('harness: the GPU backend runs a version 2 spec with a static target and attachments as the reference backend does', async (device) => {
  const settings = { dt: 1 / 60, iterations: 10 };
  const spec = targetSpec();
  const gpu = await avbdGpu3D.create(spec, { ...settings, startAtRest: false }, { device });
  const ref = await avbdReference3D.create(spec, settings);
  try {
    assert.equal(gpu.bodyCount, 4);
    gpu.step();
    ref.step();
    await gpu.complete();
    const [a, b] = await Promise.all([gpu.snapshot(), ref.snapshot()]);
    let pos = 0;
    for (let i = 0; i < 4; i++) for (let k = 0; k < 7; k++) pos = Math.max(pos, Math.abs(a[i * 13 + k] - b[i * 13 + k]));
    console.log(`harness with a target, one step: largest pose difference ${pos.toExponential(2)}`);
    assert.ok(pos < 1e-5, `pose diff ${pos}`);
  } finally {
    gpu.dispose();
    ref.dispose();
  }
  // Materials are still refused
  await assert.rejects(avbdGpu3D.create({ ...spec, materials: [{ name: 'cloth', params: { stretch: 1 } }] }, settings, { device }), /materials are not supported/);
});
