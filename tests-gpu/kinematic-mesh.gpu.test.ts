// Kinematic meshes (STE-3343 WC-11, docs/WORLD_COLLIDERS_DESIGN.md §10): a static mesh moves as any fixed body does,
// by Body.moveTo, Target.drive or set({ velocity, angularVelocity }), carrying what rests on it; a heightfield never
// moves. Nothing on the GPU changed for it: the geometry path reads the mesh's pose from its body record every step
// (wgsl-geometry.ts, `qm`/`cm`), its triangles stay in the mesh's own frame, and its contacts' anchors on it (rB) are
// in that frame too. Bounds were stated before this file's first run:
//
// - Carrying (2 s at 60 Hz, after 30 steps of settling): a 0.5 m box on a 4 m mesh platform (gridMesh, one-sided,
//   up) and the same box on a 4 m box platform with the same top, both translated along x(t) = 0.25 (1 - cos πt),
//   y(t) = 0.08 sin πt, z(t) = 0.15 (1 - cos πt/2) (peak acceleration 2.5 m/s², under the friction's 4.9): for each
//   of moveTo, set({ velocity }) and Target.drive, the box on the mesh is within 1 cm of the box on the box at every
//   step, and slips on its platform by under 1 cm (its position relative to the platform's).
// - A turntable: the 4 m mesh spun about y by set({ angularVelocity }), ramped to 1 rad/s over 0.5 s, then held
//   (2 s in all), carries a 0.5 m box at 1 m from its axis with a slip (its distance from where the platform's own
//   turn takes its starting point) under 2 cm, and within 1 cm of the same box on a spun box turntable.
// - moveTo then stop: a platform moved 0.5 m over 1 s and then left alone stops at its target; 1 s later the box on
//   it moves under 1 mm/s and turns under 0.01 rad/s, and it sits within 1 cm of where it was when the platform
//   stopped.
// - What the design note asked to verify:
//   - the pose is read every step, with nothing cached, and the broadphase follows the record: a mesh set 20 m away
//     (Body.set) catches a box dropped there (resting within 1 cm of its top) and drops the box that rested on it
//     where it was (below its old top by 1 m in 1 s), a small mesh (1 m: the fine grid) and a large one (8 m: the
//     large-body list) alike;
//   - static-friction anchors hold and warm starts survive: through the moveTo carry, the box's contacts with the
//     mesh, read at 10 steps, all stick, keep their keys and keep their anchors on the mesh (rB, in its frame)
//     within 0.1 mm of the first read, with their normal force summing to m (g + ÿ) within 10% (an anchor or a
//     warm start lost would have restarted rB at the contact's new point).
// - Sleeping bodies on a mesh that starts moving wake: four boxes asleep on an 8 m mesh are awake 12 steps after
//   it starts moving (each of moveTo, set({ velocity }), Target.drive) and are carried (each moved by more than
//   80% of the platform's 0.5 m in 1 s).
// - querySnapshot and World.raycast hit the moved mesh where it is (within 1 mm of its top) and miss where it was.
// - With no mesh moved, nothing changed: no module, layout or write was touched (the diff is host-side refusals
//   only), so every module-text pin and fingerprint across the suites passes unchanged.
// Corrected after the first run:
// - set({ velocity }) did not move a mesh (0.000 m; the box platform moved 0.3 m): World's record for a mesh was
//   built without its linear velocity (its angular one is set after, so the turntable turned). Fixed in world.ts;
//   no bound moved. The sleep test's set({ velocity }) case failed for the same reason.
// - "Resting within 1 cm of its top" was wrong for a box dropped 20 cm: 60 steps after the drop it is 11.6 mm under
//   it, on a mesh moved there and on one placed there from the start alike (1.23840 m both, to 10 µm; 10.3 mm under
//   at step 240: the landing's sag recovers slowly). The bound is now that comparison: the caught box within 1 mm of
//   the same drop onto a mesh added there, and under 2 cm from the top.

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const DT = 1 / 60;
const SETTLE = 30;
const STEPS = 120;
const BOX = 0.5;
const TOP = 1;

const sub = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => len(sub(a, b));
const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const conj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
function rotate(q: Quat, v: ArrayLike<number>): Vec3 {
  const r = qmul(qmul(q, [v[0], v[1], v[2], 0]), conj(q));
  return [r[0], r[1], r[2]];
}

/** The platform's offset from its start at time t (s). */
const path = (t: number): Vec3 => [0.25 * (1 - Math.cos(Math.PI * t)), 0.08 * Math.sin(Math.PI * t), 0.15 * (1 - Math.cos((Math.PI * t) / 2))];
const pathAccelY = (t: number) => -0.08 * Math.PI * Math.PI * Math.sin(Math.PI * t);

type Platform = 'mesh' | 'box';
type Driver = 'moveTo' | 'velocity' | 'target';

/** A platform whose top is at y = TOP, spanning `size` metres, centred on (x, z). */
function platform(world: World, kind: Platform, size = 4, at: [number, number] = [0, 0]): Body {
  if (kind === 'mesh') return world.addStaticMesh(gridMesh(size, size, 1), { position: [at[0], TOP, at[1]] })!;
  return world.addBox({ size: [size, 0.5, size], position: [at[0], TOP - 0.25, at[1]], fixed: true })!;
}

/** Drives a platform from its start along an offset, one call per step. */
function driver(world: World, body: Body, how: Driver): (offset: Vec3, next: Vec3) => void {
  const start = body.position;
  const at = (o: Vec3): Vec3 => [start[0] + o[0], start[1] + o[1], start[2] + o[2]];
  if (how === 'moveTo') return (_, next) => body.moveTo(at(next));
  if (how === 'velocity') return (offset, next) => body.set({ velocity: sub(next, offset).map((v) => v / DT) as Vec3 });
  const target = world.addTarget({ position: start })!;
  target.drive(body);
  return (_, next) => target.set({ position: at(next) });
}

/** A box dropped 0.2 m onto a mesh at x = 20 (set there after 30 steps, or added there): its height after 60 steps, and the box left behind. */
async function catchAt(device: GPUDevice, size: number, moved: boolean) {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const p = platform(world, 'mesh', size, [moved ? 0 : 20, 0]);
    const left = world.addBox({ size: [BOX, BOX, BOX], position: [moved ? 0 : 40, TOP + BOX / 2 + 0.005, 0] })!;
    for (let s = 0; s < SETTLE; s++) world.step();
    if (moved) p.set({ position: [20, p.position[1], p.position[2]] });
    const caught = world.addBox({ size: [BOX, BOX, BOX], position: [20, TOP + BOX / 2 + 0.2, 0] })!;
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    return { caught: caught.position[1], left: left.position[1] };
  } finally {
    world.destroy();
  }
}

async function carry(device: GPUDevice, kind: Platform, how: Driver, contacts = false) {
  const world = await World.create({ device, maxBodies: 8, maxTargets: 1 });
  try {
    const p = platform(world, kind);
    const box = world.addBox({ size: [BOX, BOX, BOX], position: [0.5, TOP + BOX / 2 + 0.005, 0.3] })!;
    for (let s = 0; s < SETTLE; s++) world.step();
    await world.read();
    const drive = driver(world, p, how);
    const p0 = p.position;
    const rel0 = sub(box.position, p0);
    const boxes: Vec3[] = [];
    let slip = 0;
    const reads: { step: number; keys: number[]; stick: boolean[]; rB: number[][]; normal: number; expected: number }[] = [];
    for (let s = 1; s <= STEPS; s++) {
      drive(path((s - 1) * DT), path(s * DT));
      world.step();
      await world.read();
      boxes.push(box.position);
      slip = Math.max(slip, dist(sub(box.position, p.position), rel0));
      if (contacts && s % 12 === 6) {
        const list = (await world.solver.readContactList()).filter((c) => c.a === box.index && c.b === p.index);
        const mass = BOX ** 3;
        reads.push({
          step: s,
          keys: list.map((c) => c.feature),
          stick: list.map((c) => c.stick),
          rB: list.map((c) => c.rB),
          normal: Math.abs(list.reduce((sum, c) => sum + c.lam[0], 0)),
          expected: mass * (9.81 + pathAccelY(s * DT)),
        });
      }
    }
    const moved = dist(p.position, p0);
    return { boxes, slip, reads, moved };
  } finally {
    world.destroy();
  }
}

gpuTest('kinematic mesh: a box carried by a translating mesh platform matches one on a box platform within 1 cm over 2 s (moveTo, set velocity, Target.drive)', async (device) => {
  const rows: string[] = [];
  const failed: string[] = [];
  for (const how of ['moveTo', 'velocity', 'target'] as Driver[]) {
    const mesh = await carry(device, 'mesh', how);
    const box = await carry(device, 'box', how);
    const apart = Math.max(...mesh.boxes.map((b, k) => dist(b, box.boxes[k])));
    rows.push(`${how}: platform moved ${mesh.moved.toFixed(3)} m, mesh vs box ${(apart * 1000).toFixed(2)} mm, slip on the mesh ${(mesh.slip * 1000).toFixed(2)} mm (on the box ${(box.slip * 1000).toFixed(2)} mm)`);
    if (!(apart < 0.01)) failed.push(`${how}: mesh vs box ${apart}`);
    if (!(mesh.slip < 0.01)) failed.push(`${how}: slip on the mesh ${mesh.slip}`);
  }
  console.log(`kinematic mesh carry: ${rows.join('; ')}`);
  assert.deepEqual(failed, []);
});

gpuTest('kinematic mesh: the carried box\'s contacts with a moving mesh stick, keep their keys and anchors, and carry its weight (warm starts survive)', async (device) => {
  const { reads } = await carry(device, 'mesh', 'moveTo', true);
  assert.equal(reads.length, 10);
  const [first] = reads;
  assert.ok(first.keys.length >= 3, `contacts: ${first.keys.length}`);
  const rows: string[] = [];
  for (const r of reads) {
    const drift = Math.max(...r.rB.map((rB, k) => dist(rB, first.rB[k] ?? [Infinity, 0, 0])));
    rows.push(`step ${r.step}: ${r.keys.length} contacts, stick ${r.stick.every(Boolean)}, rB drift ${(drift * 1000).toFixed(4)} mm, normal ${r.normal.toFixed(4)} N (m(g+a) ${r.expected.toFixed(4)})`);
    assert.deepEqual(r.keys, first.keys, `keys at step ${r.step}`);
    assert.ok(r.stick.every(Boolean), `stick at step ${r.step}`);
    assert.ok(drift < 1e-4, `anchors at step ${r.step}: ${drift}`);
    assert.ok(Math.abs(r.normal - r.expected) < 0.1 * r.expected, `normal force at step ${r.step}: ${r.normal} vs ${r.expected}`);
  }
  console.log(`kinematic mesh contacts: ${rows.join('; ')}`);
});

async function turntable(device: GPUDevice, kind: Platform) {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const p = platform(world, kind);
    const box = world.addBox({ size: [BOX, BOX, BOX], position: [1, TOP + BOX / 2 + 0.005, 0] })!;
    for (let s = 0; s < SETTLE; s++) world.step();
    await world.read();
    const c = p.position, q0 = p.rotation, rel0 = sub(box.position, c);
    let slip = 0;
    const boxes: Vec3[] = [];
    for (let s = 1; s <= STEPS; s++) {
      if (s <= 31) p.set({ angularVelocity: [0, Math.min(s / 30, 1), 0] });
      world.step();
      await world.read();
      const turned = rotate(qmul(p.rotation, conj(q0)), rel0);
      slip = Math.max(slip, dist(sub(box.position, c), turned));
      boxes.push(box.position);
    }
    const angle = 2 * Math.atan2(len(qmul(p.rotation, conj(q0))), qmul(p.rotation, conj(q0))[3]);
    return { slip, boxes, angle };
  } finally {
    world.destroy();
  }
}

gpuTest('kinematic mesh: a spun mesh turntable carries a box with under 2 cm of slip, as a box turntable does', async (device) => {
  const mesh = await turntable(device, 'mesh');
  const box = await turntable(device, 'box');
  const apart = Math.max(...mesh.boxes.map((b, k) => dist(b, box.boxes[k])));
  console.log(`kinematic mesh turntable: turned ${mesh.angle.toFixed(3)} rad (box ${box.angle.toFixed(3)}), slip ${(mesh.slip * 1000).toFixed(2)} mm (box turntable ${(box.slip * 1000).toFixed(2)} mm), mesh vs box ${(apart * 1000).toFixed(2)} mm`);
  assert.ok(mesh.angle > 1.5, `it turned: ${mesh.angle}`);
  assert.ok(mesh.slip < 0.02, `slip ${mesh.slip}`);
  assert.ok(apart < 0.01, `mesh vs box turntable ${apart}`);
});

gpuTest('kinematic mesh: moveTo then stop: the platform stops at its target and the box on it settles', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const p = platform(world, 'mesh');
    const box = world.addBox({ size: [BOX, BOX, BOX], position: [0.5, TOP + BOX / 2 + 0.005, 0.3] })!;
    for (let s = 0; s < SETTLE; s++) world.step();
    await world.read();
    const p0 = p.position;
    const goal: Vec3 = [p0[0] + 0.5, p0[1], p0[2]];
    for (let s = 1; s <= 60; s++) {
      const t = s / 60;
      p.moveTo([p0[0] + 0.5 * (t - Math.sin(2 * Math.PI * t) / (2 * Math.PI)), p0[1], p0[2]]);
      world.step();
    }
    await world.read();
    const stopped = box.position;
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    const speed = len(box.velocity), spin = len(box.angularVelocity), drift = dist(box.position, stopped);
    console.log(`kinematic mesh stop: platform at ${dist(p.position, goal).toExponential(2)} m from its goal, box ${(speed * 1000).toFixed(3)} mm/s, ${spin.toExponential(2)} rad/s, ${(drift * 1000).toFixed(2)} mm from where the platform stopped`);
    assert.ok(dist(p.position, goal) < 1e-4, 'the platform is at its target');
    assert.ok(len(p.velocity) === 0 && len(p.angularVelocity) === 0, 'and stopped');
    assert.ok(speed < 1e-3 && spin < 0.01, `settled: ${speed} m/s, ${spin} rad/s`);
    assert.ok(drift < 0.01, `where it stopped: ${drift}`);
  } finally {
    world.destroy();
  }
});

gpuTest('kinematic mesh: a mesh set 20 m away catches a box there and drops the one it carried (pose read every step, broadphase follows; small and large meshes)', async (device) => {
  for (const size of [1, 8]) {
    const moved = await catchAt(device, size, true);
    const placed = await catchAt(device, size, false);
    console.log(`kinematic mesh ${size} m set away: caught box at y ${moved.caught.toFixed(5)} (on a mesh added there ${placed.caught.toFixed(5)}; top ${TOP + BOX / 2}), left box at y ${moved.left.toFixed(3)}`);
    assert.ok(Math.abs(moved.caught - placed.caught) < 1e-3, `${size} m: caught at ${moved.caught}, ${placed.caught} on a mesh added there`);
    assert.ok(Math.abs(moved.caught - (TOP + BOX / 2)) < 0.02, `${size} m: caught at ${moved.caught}`);
    assert.ok(moved.left < TOP + BOX / 2 - 1, `${size} m: the left box fell: ${moved.left}`);
  }
});

gpuTest('kinematic mesh: sleeping boxes on a mesh that starts moving wake and are carried (moveTo, set velocity, Target.drive)', async (device) => {
  for (const how of ['moveTo', 'velocity', 'target'] as Driver[]) {
    const world = await World.create({ device, maxBodies: 16, maxTargets: 1, sleep: true });
    try {
      const p = platform(world, 'mesh', 8);
      const boxes = [[-2, -2], [2, -2], [-2, 2], [2, 2]].map(([x, z]) => world.addBox({ size: [BOX, BOX, BOX], position: [x, TOP + BOX / 2 + 0.005, z] })!);
      let asleep = -1;
      for (let s = 1; s <= 1200 && asleep < 0; s++) {
        world.step();
        if (s % 10 === 0 && (await world.readSleep()).awake === 0) asleep = s;
      }
      assert.ok(asleep > 0, `${how}: asleep`);
      await world.read();
      const before = boxes.map((b) => b.position);
      const drive = driver(world, p, how);
      const offset = (s: number): Vec3 => [0.5 * (s / 60 - Math.sin((2 * Math.PI * s) / 60) / (2 * Math.PI)), 0, 0];
      for (let s = 1; s <= 60; s++) {
        drive(offset(s - 1), offset(s));
        world.step();
        if (s === 12) {
          await world.readSleep();
          assert.ok(boxes.every((b) => !b.sleeping), `${how}: awake 12 steps after the mesh started moving`);
        }
      }
      await world.read();
      const moved = boxes.map((b, k) => b.position[0] - before[k][0]);
      console.log(`kinematic mesh wake (${how}): asleep at step ${asleep}, carried ${moved.map((m) => m.toFixed(3)).join(', ')} m of 0.5`);
      assert.ok(moved.every((m) => m > 0.4), `${how}: carried ${moved}`);
    } finally {
      world.destroy();
    }
  }
});

gpuTest('kinematic mesh: querySnapshot and World.raycast hit the moved mesh where it is and miss where it was', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const p = platform(world, 'mesh', 2);
    const p0 = p.position;
    for (let s = 1; s <= 60; s++) {
      p.moveTo([p0[0] + (5 * s) / 60, p0[1] + (0.5 * s) / 60, p0[2]]);
      world.step();
    }
    const snap = await world.querySnapshot();
    const there = snap.raycast({ origin: [5, 5, 0], direction: [0, -1, 0] });
    const was = snap.raycast({ origin: [0, 5, 0], direction: [0, -1, 0] });
    const gpu = await world.raycast([5, 5, 0], [0, -1, 0]);
    const gpuWas = await world.raycast([0, 5, 0], [0, -1, 0]);
    console.log(`kinematic mesh queries: snapshot hit at y ${there?.point[1].toFixed(5)}, World.raycast at y ${gpu ? (5 - gpu.distance).toFixed(5) : 'none'} (top ${TOP + 0.5})`);
    assert.equal(there?.body, p);
    assert.ok(Math.abs(there!.point[1] - (TOP + 0.5)) < 1e-3, `snapshot hit at ${there!.point[1]}`);
    assert.equal(was, null, 'nothing where it was (snapshot)');
    assert.equal(gpu?.body, p);
    assert.ok(Math.abs(5 - gpu!.distance - (TOP + 0.5)) < 1e-3, `World.raycast at ${5 - gpu!.distance}`);
    assert.equal(gpuWas, null, 'nothing where it was (World.raycast)');
  } finally {
    world.destroy();
  }
});

gpuTest('kinematic mesh: a heightfield refuses Target.drive (it never moves)', async (device) => {
  const world = await World.create({ device, maxBodies: 8, maxTargets: 1 });
  try {
    const hf = world.addHeightfield({ rows: 3, columns: 3, size: [2, 2], heights: new Array(9).fill(0) })!;
    const target = world.addTarget({ position: [0, 0, 0] })!;
    assert.throws(() => target.drive(hf), /Target.drive: heightfields are immovable/);
    assert.throws(() => hf.moveTo([0, 1, 0]), /Body.moveTo: heightfields are immovable/);
  } finally {
    world.destroy();
  }
});
