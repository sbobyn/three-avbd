// Target groups through the public World API on Dawn (D2-1, docs/SKELETON_COUPLING_DESIGN.md §9.2
// case 1): a group of 100 targets, each driving a fixed box, posed once a frame with
// `setMatrices` (Three.js world matrices, with a scale on some that must be dropped) follows the
// poses within the D1-6 bound (tests-gpu/targets.gpu.test.ts: poses within 1e-5 of the host-
// written ones), passes through the interpolated poses within a frame, and a teleport jumps every
// member with no velocity.

import assert from 'node:assert/strict';
import { Matrix4, Quaternion, Vector3 } from 'three';
import { World, type Body, type Quat, type TargetGroup, type Vec3 } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const N = 100;
/** D1-6's bound on a driven pose against the one it was told (m, and rad for rotations). */
const POSE_BOUND = 1e-5;

/** Box i rests on a 10 x 10 grid, 1 m apart; target i circles it and turns about its own axis. */
const base = (i: number): Vec3 => [(i % 10) * 1.5, 1 + Math.floor(i / 10) * 1.5, (i % 7) * 0.5];
const axis = (i: number): Vec3 => {
  const v: Vec3 = [Math.sin(i + 1), Math.cos(2 * i + 1), Math.sin(3 * i + 2)];
  const n = Math.hypot(...v);
  return [v[0] / n, v[1] / n, v[2] / n];
};
const SCALES = [1, 2, 0.5, 1.5];

/** Member i's pose at a time (s): the circle's point, the turn about its axis (rad). */
function poseAt(i: number, time: number): { p: Vec3; q: Quat } {
  const a = 4 * time + i;
  const p: Vec3 = [base(i)[0] + 0.3 * Math.cos(a), base(i)[1] + 0.2 * Math.sin(a), base(i)[2] + 0.3 * Math.sin(a * 0.5)];
  const s = Math.sin(0.5 * 3 * time + 0.1 * i);
  const ax = axis(i);
  return { p, q: [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(0.5 * 3 * time + 0.1 * i)] };
}

const lerp = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** The angle (rad) between two rotations. */
function angle(a: ArrayLike<number>, b: ArrayLike<number>): number {
  // a * conj(b): vector part and scalar part
  const w = a[3] * b[3] + a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const x = a[0] * b[3] - a[3] * b[0] - a[1] * b[2] + a[2] * b[1];
  const y = a[1] * b[3] - a[3] * b[1] - a[2] * b[0] + a[0] * b[2];
  const z = a[2] * b[3] - a[3] * b[2] - a[0] * b[1] + a[1] * b[0];
  return 2 * Math.atan2(Math.hypot(x, y, z), Math.abs(w));
}

/** The members' world matrices at a time, as Three.js builds them (compose position, rotation and a scale), into one array. */
function matrices(time: number, out: Float32Array): Float32Array {
  const m = new Matrix4();
  for (let i = 0; i < N; i++) {
    const { p, q } = poseAt(i, time);
    const s = SCALES[i % 4];
    m.compose(new Vector3(...p), new Quaternion(...q), new Vector3(s, s, s));
    for (let k = 0; k < 16; k++) out[16 * i + k] = m.elements[k];
  }
  return out;
}

async function scene(device: GPUDevice, dt: number) {
  const world = await World.create({ device, maxBodies: 128, maxTargets: N, dt });
  const start = Float32Array.from({ length: 7 * N }, (_, k) => {
    const { p, q } = poseAt(Math.floor(k / 7), 0);
    return [...p, ...q][k % 7];
  });
  const group = world.addTargets(N, start)!;
  const boxes = Array.from({ length: N }, (_, i) => {
    const { p, q } = poseAt(i, 0);
    const box = world.addBox({ size: [0.3, 0.3, 0.3], position: p, rotation: q, fixed: true })!;
    group.target(i).drive(box);
    return box;
  });
  return { world, group, boxes };
}

/** The worst position and rotation error of the boxes against the poses `at(i)` gives. */
function worst(boxes: Body[], at: (i: number) => { p: Vec3; q: Quat }) {
  let position = 0;
  let rotation = 0;
  boxes.forEach((box, i) => {
    const want = at(i);
    position = Math.max(position, dist(box.position, want.p));
    rotation = Math.max(rotation, angle(box.rotation, want.q));
  });
  return { position, rotation };
}

gpuTest('target groups: 100 boxes driven by setMatrices pass through the interpolated poses within each frame, and end each at the frame\'s pose', async (device) => {
  const { world, group, boxes } = await scene(device, 1 / 240);
  const flat = new Float32Array(16 * N);
  let mid = { position: 0, rotation: 0 };
  let end = { position: 0, rotation: 0 };
  const take = (into: { position: number; rotation: number }, w: { position: number; rotation: number }) => {
    into.position = Math.max(into.position, w.position);
    into.rotation = Math.max(into.rotation, w.rotation);
  };
  const frames = 12;
  for (let f = 1; f <= frames; f++) {
    const from = (f - 1) / 60;
    const to = f / 60;
    group.setMatrices(matrices(to, flat));
    // The frame's four steps by hand: at 1/4, 1/2, 3/4 and 1 of the way from the last frame's poses to this one's
    for (const fraction of [0.25, 0.5, 0.75, 1]) {
      world.step({ targetFraction: fraction });
      if (fraction !== 0.5 && fraction !== 1) continue;
      await world.read();
      // The target path is a chord (the position lerps between the two frames' poses) and an arc (the rotation slerps)
      take(fraction === 1 ? end : mid, worst(boxes, (i) => {
        const a = poseAt(i, from);
        const b = poseAt(i, to);
        const slerp = new Quaternion(...a.q).slerp(new Quaternion(...b.q), fraction);
        return { p: lerp(a.p, b.p, fraction), q: [slerp.x, slerp.y, slerp.z, slerp.w] };
      }));
    }
  }
  console.log(`target group of ${N}, 4 steps a frame: mid-frame error ${mid.position.toExponential(2)} m, ${mid.rotation.toExponential(2)} rad; frame end ${end.position.toExponential(2)} m, ${end.rotation.toExponential(2)} rad`);
  assert.ok(mid.position < POSE_BOUND && mid.rotation < POSE_BOUND, `mid-frame ${JSON.stringify(mid)}`);
  assert.ok(end.position < POSE_BOUND && end.rotation < POSE_BOUND, `frame end ${JSON.stringify(end)}`);
  // The boxes really moved (a bound on a motionless scene says nothing)
  assert.ok(dist(boxes[0].position, base(0)) > 0.01, 'moved');
  world.destroy();
});

gpuTest('target groups: World.update carries the boxes to each frame\'s pose over 2 and 4 steps a frame; a teleport jumps them with no velocity, an ordinary jump of the same size is a velocity', async (device) => {
  for (const perFrame of [2, 4]) {
    const { world, group, boxes } = await scene(device, 1 / (60 * perFrame));
    const flat = new Float32Array(16 * N);
    let end = { position: 0, rotation: 0 };
    for (let f = 1; f <= 30; f++) {
      group.setMatrices(matrices(f / 60, flat));
      assert.equal(world.update(1 / 60 + 1e-9), perFrame);
      await world.read();
      const w = worst(boxes, (i) => poseAt(i, f / 60));
      end = { position: Math.max(end.position, w.position), rotation: Math.max(end.rotation, w.rotation) };
    }
    console.log(`target group of ${N}, ${perFrame} steps a frame, 30 frames: ${end.position.toExponential(2)} m, ${end.rotation.toExponential(2)} rad`);
    assert.ok(end.position < POSE_BOUND && end.rotation < POSE_BOUND, `${perFrame} steps a frame: ${JSON.stringify(end)}`);

    // A jump of 3 m: an ordinary write moves the boxes there at speed within the frame, a teleport sets them there at rest
    const jumped = (time: number): Float32Array => {
      const m = matrices(time, flat);
      for (let i = 0; i < N; i++) m[16 * i + 12] += 3;
      return m;
    };
    const speeds: Record<string, number> = {};
    for (const teleport of [false, true]) {
      group.setMatrices(jumped(31 / 60 + (teleport ? 1 : 0)), { teleport });
      world.update(1 / 60 + 1e-9);
      await world.read();
      const goal = (i: number) => {
        const { p, q } = poseAt(i, 31 / 60 + (teleport ? 1 : 0));
        return { p: [p[0] + 3, p[1], p[2]] as Vec3, q };
      };
      const w = worst(boxes, goal);
      assert.ok(w.position < POSE_BOUND && w.rotation < POSE_BOUND, `${teleport ? 'teleport' : 'jump'}: ${JSON.stringify(w)}`);
      speeds[String(teleport)] = Math.max(...boxes.map((b) => Math.hypot(...b.velocity)));
    }
    console.log(`target group jump of 3 m, ${perFrame} steps a frame: largest box speed after an ordinary write ${speeds.false.toFixed(1)} m/s, after a teleport ${speeds.true.toExponential(1)} m/s`);
    assert.ok(speeds.false > 10, `an ordinary 3 m write is a velocity (${speeds.false})`);
    assert.ok(speeds.true < 1e-3, `a teleport leaves the boxes at rest (${speeds.true})`);
    world.destroy();
  }
});

gpuTest('target groups: a group removed lets its boxes go where they stopped, and its records are reused by a new group', async (device) => {
  const { world, group, boxes } = await scene(device, 1 / 120);
  const flat = new Float32Array(16 * N);
  group.setMatrices(matrices(1 / 60, flat));
  world.update(1 / 60 + 1e-9);
  await world.read();
  const stopped = boxes.map((b) => b.position);
  group.remove();
  const again: TargetGroup = world.addTargets(N)!;
  assert.equal(again.first, group.first, 'the same records');
  // The new group sits at the origin and drives nothing: the old boxes stay where they stopped
  again.setMatrices(matrices(5, flat));
  world.update(3 / 60);
  await world.read();
  boxes.forEach((b, i) => assert.ok(dist(b.position, stopped[i]) < 1e-5, `box ${i} stayed`));
  world.destroy();
});
