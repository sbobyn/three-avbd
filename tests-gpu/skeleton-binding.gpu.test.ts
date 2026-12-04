// The skeleton binding (D2-6, docs/SKELETON_COUPLING_DESIGN.md §7.2) through the public World API,
// headless on Dawn, against Three.js's own skeleton and skinning (computed here with Three.js, in
// f64): bound bones' targets follow the bones (read back through tiny proxies on every bone);
// proxies follow their bones at their offsets, push a dynamic box and hold resting particles;
// particles pinned through a SkinnedMesh's skinIndex/skinWeight land on Three.js's skinned vertex
// (SkinnedMesh.applyBoneTransform, then matrixWorld); a teleported animation cut leaves proxies and
// pins at rest on the new pose; and removing and rebinding leaves nothing behind.

import assert from 'node:assert/strict';
import { Bone, Object3D, Quaternion, Skeleton, Vector3 } from 'three';
import { type Body, type ParticleSet, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { makeSkeleton, makeSkinnedMesh, skinnedVertex, type TestSkeleton } from '../tests/helpers/skeleton.ts';
import { gpuTest } from './device.ts';

const MARGIN = 0.01;
const norm = (v: ArrayLike<number>) => Math.hypot(v[0], v[1], v[2]);
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const particle = (set: ParticleSet, i: number, field: 'positions' | 'velocities' = 'positions'): Vec3 => {
  const all = set[field];
  return [all[3 * i], all[3 * i + 1], all[3 * i + 2]];
};

/** A bone's rigid world pose (Three.js decompose, scale dropped). */
function rigid(bone: Object3D): { p: Vector3; q: Quaternion } {
  const p = new Vector3();
  const q = new Quaternion();
  bone.matrixWorld.decompose(p, q, new Vector3());
  return { p, q };
}
/** The angle between a Three.js rotation and a body's (of conj(a) b, by atan2). */
const angle = (a: Quaternion, b: Quat) => {
  const r = new Quaternion(...b).premultiply(a.clone().invert());
  return 2 * Math.atan2(Math.hypot(r.x, r.y, r.z), Math.abs(r.w));
};
/** A world point in a bone's rigid frame (where a proxy's offset puts it). */
function inBone(bone: Object3D, world: Vector3): Vec3 {
  const { p, q } = rigid(bone);
  const v = world.clone().sub(p).applyQuaternion(q.clone().invert());
  return [v.x, v.y, v.z];
}
/** A point given in a bone's rigid frame, in the world. */
function fromBone(bone: Object3D, local: Vec3): Vector3 {
  const { p, q } = rigid(bone);
  return new Vector3(...local).applyQuaternion(q).add(p);
}

gpuTest('skeleton binding: every bound bone\'s target follows its bone\'s world position and rotation (24 bones, a branch, a scaled parent; read back through a proxy on each bone)', async (device) => {
  const results: string[] = [];
  for (const scale of [1, 1.3]) {
    const s = makeSkeleton({ scale });
    const world = await World.create({ device, maxBodies: 24, maxTargets: 24, dt: 1 / 120 });
    // A 5 mm sphere on each bone's origin, colliding with nothing: its pose is its target's
    const proxies = s.bones.map((_, k) => ({ bone: k, sphere: { radius: 0.005 } }));
    const binding = world.bindSkeleton({ skeleton: s.skeleton, proxies, group: 0, collidesWith: 0 })!;
    let worstP = 0;
    let worstQ = 0;
    for (let frame = 1; frame <= 30; frame++) {
      s.pose(frame / 20);
      binding.update();
      world.update(1 / 60);
      await world.read();
      s.bones.forEach((bone, k) => {
        const { p, q } = rigid(bone);
        const body = binding.proxies[k];
        worstP = Math.max(worstP, dist(body.position, [p.x, p.y, p.z]));
        worstQ = Math.max(worstQ, angle(q, body.rotation));
      });
    }
    results.push(`scale ${scale}: ${worstP.toExponential(2)} m, ${worstQ.toExponential(2)} rad`);
    // D2-1's bound for a driven body on its target (f32 poses at 1 to 2 m)
    assert.ok(worstP < 1e-5 && worstQ < 1e-5, `scale ${scale}: ${worstP} m, ${worstQ} rad`);
    world.destroy();
  }
  console.log(`Skeleton binding, bones' targets (as driven proxies) vs Three.js bone world poses over 30 frames, 2 steps a frame: ${results.join('; ')}`);
});

/** Root → hips (turned 90° about z: its local x is world up) → chest (turned about x); both bones driven by the root's position. */
function twoBones(): { root: Object3D; hips: Bone; chest: Bone; skeleton: Skeleton } {
  const root = new Object3D();
  const hips = new Bone();
  hips.name = 'hips';
  hips.position.set(0, 0.3, 0);
  hips.quaternion.setFromAxisAngle(new Vector3(0, 0, 1), Math.PI / 2);
  const chest = new Bone();
  chest.name = 'chest';
  chest.position.set(0.3, 0, 0);
  chest.quaternion.setFromAxisAngle(new Vector3(1, 0, 0), 0.5);
  root.add(hips);
  hips.add(chest);
  root.updateMatrixWorld(true);
  return { root, hips, chest, skeleton: new Skeleton([hips, chest]) };
}

gpuTest('skeleton binding: a capsule proxy at an offset follows its bone and pushes a dynamic box along the ground (1.2 m at 0.6 m/s)', async (device) => {
  const { root, hips, skeleton } = twoBones();
  root.position.x = -0.5;
  root.updateMatrixWorld(true);
  // Lying across the push (along z, from z -0.4 to 0.4) 0.15 m below the hips (at the box's mid-height):
  // in the hips' frame (local x is up, z is z) from (-0.15, 0, -0.4) to (-0.15, 0, 0.4)
  const from: Vec3 = [-0.15, 0, -0.4];
  const to: Vec3 = [-0.15, 0, 0.4];
  const world = await World.create({ device, maxBodies: 4, maxTargets: 2, dt: 1 / 120 });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  const pushed = world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15 - MARGIN, 0], friction: 0.5 })!;
  const bound = world.bindSkeleton({ skeleton, bones: ['hips'], proxies: [{ bone: 'hips', capsule: { from, to, radius: 0.08 } }], friction: 0.5 })!;
  const capsule = bound.proxies[0];
  let follow = 0;
  let closest = Infinity;
  for (let frame = 1; frame <= 120; frame++) {
    root.position.x = -0.5 + 0.6 * (frame / 60);
    root.updateMatrixWorld(true);
    bound.update();
    world.update(1 / 60);
    await world.read();
    // The capsule's centre and axis where the hips' pose puts the segment
    const c = fromBone(hips, [-0.15, 0, 0]);
    const axis = fromBone(hips, to).sub(fromBone(hips, from)).normalize();
    follow = Math.max(follow, dist(capsule.position, [c.x, c.y, c.z]), new Vector3(0, 1, 0).applyQuaternion(new Quaternion(...capsule.rotation)).distanceTo(axis));
    if (frame > 40) closest = Math.min(closest, pushed.position[0] - capsule.position[0]);
    assert.ok([...pushed.position, ...pushed.velocity].every(Number.isFinite), 'finite');
  }
  console.log(`capsule proxy: follows its bone within ${follow.toExponential(2)} (m, and axis); pushed the box from x 0 to ${pushed.position[0].toFixed(4)} (capsule at ${capsule.position[0].toFixed(4)}), closest centre gap ${closest.toFixed(4)} m (touching: 0.08 + 0.15 = 0.23)`);
  assert.ok(follow < 1e-5, `follows its bone: ${follow}`);
  assert.ok(Math.abs(capsule.position[0] - 0.7) < 1e-5, 'moved 1.2 m');
  assert.ok(pushed.position[0] > 0.85, 'the box was pushed ahead of the capsule');
  // Never pushed through: centres stay about a capsule radius plus a half box apart (less the margin and the push's give)
  assert.ok(closest > 0.23 - 0.02, `not passed through: ${closest}`);
  assert.ok(Math.abs(pushed.position[1] - (0.15 - MARGIN)) < 0.01, 'still on the ground');
  world.destroy();
});

gpuTest('skeleton binding: box, sphere and capsule proxies on turned bones hold resting particles at their surface plus the particle radius less the margin', async (device) => {
  const { root, hips, chest, skeleton } = twoBones();
  root.position.set(0.1, 0.2, -0.1);
  root.updateMatrixWorld(true);
  // Shapes placed in the world, given to the binding in their bones' frames: a level box top at y 1.0,
  // a sphere top at y 1.2, a level capsule (along x) top at y 0.9
  const level = (bone: Object3D) => {
    const q = rigid(bone).q.invert();
    return [q.x, q.y, q.z, q.w] as Quat;
  };
  const r = 0.02;
  const R = 0.1;
  const proxies = [
    { bone: 1, box: { size: [0.4, 0.1, 0.4] as Vec3, position: inBone(chest, new Vector3(2, 0.95, 0)), rotation: level(chest) } },
    { bone: 0, sphere: { center: inBone(hips, new Vector3(-2, 1.2 - R, 0)), radius: R } },
    { bone: 1, capsule: { from: inBone(chest, new Vector3(-0.3, 0.9 - R, 2)), to: inBone(chest, new Vector3(0.3, 0.9 - R, 2)), radius: R } },
  ];
  const world = await World.create({ device, maxBodies: 3, maxParticles: 3, maxTargets: 2, dt: 1 / 120 });
  const binding = world.bindSkeleton({ skeleton, proxies, friction: 0.8 })!;
  const tops = [1.0, 1.2, 0.9];
  const set = world.addParticles({ positions: [2, tops[0] + r + 0.02, 0, -2, tops[1] + r + 0.02, 0, 0, tops[2] + r + 0.02, 2], mass: 0.05, radius: r, friction: 0.8 })!;
  for (let frame = 1; frame <= 360; frame++) {
    binding.update();
    world.update(1 / 60);
  }
  await world.read();
  const errors = tops.map((top, i) => particle(set, i)[1] - (top + r - MARGIN));
  const drift = [0, 1, 2].map((i) => Math.hypot(particle(set, i)[0] - [2, -2, 0][i], particle(set, i)[2] - [0, 0, 2][i]));
  console.log(`particles resting on proxies after 3 s (box, sphere, capsule): height errors ${errors.map((e) => e.toExponential(2)).join(', ')} m; sideways ${drift.map((e) => e.toExponential(2)).join(', ')} m; speeds ${[0, 1, 2].map((i) => norm(particle(set, i, 'velocities')).toExponential(2)).join(', ')} m/s`);
  // D2-4's bound for a particle resting on a fixed capsule (case 3): 2e-5 m
  for (const e of errors) assert.ok(Math.abs(e) < 2e-5, `rests at the surface: ${errors}`);
  for (const d of drift) assert.ok(d < 1e-4, `stays on top: ${drift}`);
  world.destroy();
});

/** Pins (vertex 3k), soft follows (3k + 1) and free particles (3k + 2) of a skinned mesh, compared with Three.js each frame. */
async function skinRun(device: GPUDevice, s: TestSkeleton, perFrame: number) {
  const mesh = makeSkinnedMesh(s, 3);
  s.pose(0);
  const n = mesh.geometry.getAttribute('position').count;
  const world = await World.create({ device, maxBodies: 1, maxParticles: n, maxTargets: s.bones.length, dt: 1 / 60 / perFrame });
  const set = world.addParticles({ positions: Array.from({ length: n }, (_, i) => skinnedVertex(mesh, i)).flat(), mass: 0.05, radius: 0.005 })!;
  const binding = world.bindSkeleton({ skeleton: s.skeleton })!;
  const pins = Array.from({ length: n / 3 }, (_, k) => 3 * k);
  const soft = pins.map((i) => i + 1);
  binding.pin(set, pins, { mesh });
  binding.attach(set, soft, { mesh }, { stiffness: 2e3 });
  let pinError = 0;
  let softError = 0;
  for (let frame = 1; frame <= 60; frame++) {
    s.pose(frame / 30);
    binding.update();
    world.update(1 / 60);
    await world.read();
    for (const i of pins) pinError = Math.max(pinError, dist(particle(set, i), skinnedVertex(mesh, i)));
    for (const i of soft) softError = Math.max(softError, dist(particle(set, i), skinnedVertex(mesh, i)));
    assert.ok(set.positions.every(Number.isFinite), 'finite');
  }
  world.destroy();
  return { pinError, softError };
}

gpuTest('skeleton binding: particles pinned through a SkinnedMesh\'s skinIndex/skinWeight land on Three.js\'s skinned vertex (applyBoneTransform) every frame; soft follows stay near it', async (device) => {
  const lines: string[] = [];
  for (const [scale, perFrame] of [[1, 1], [1, 2], [1.3, 2]]) {
    const { pinError, softError } = await skinRun(device, makeSkeleton({ scale }), perFrame);
    lines.push(`scale ${scale}, ${perFrame}/frame: pins ${pinError.toExponential(2)} m, soft (2e3 N/m) ${softError.toExponential(2)} m`);
    // The brief's bound (1e-5 m for an unscaled skeleton); a constant uniform scale is carried in the points
    assert.ok(pinError < 1e-5, `scale ${scale}, ${perFrame}/frame: pins ${pinError} m`);
    assert.ok(softError < 0.05, `soft follow within 5 cm: ${softError}`);
  }
  console.log(`Skeleton binding, pins vs Three.js skinned vertices over 60 frames (24 bones, 2 to 4 influences): ${lines.join('; ')}`);
});

gpuTest('skeleton binding: a teleported animation cut leaves proxies and pins at rest on the new pose (an ordinary write moves them at tens of m/s); remove frees everything and a rebind works', async (device) => {
  const cut = async (teleport: boolean) => {
    const s = makeSkeleton();
    const mesh = makeSkinnedMesh(s, 1);
    s.pose(0);
    const n = mesh.geometry.getAttribute('position').count;
    const world = await World.create({ device, maxBodies: 2, maxParticles: n, maxTargets: 24, dt: 1 / 120 });
    const set = world.addParticles({ positions: Array.from({ length: n }, (_, i) => skinnedVertex(mesh, i)).flat(), mass: 0.05, radius: 0.005 })!;
    const proxies = [{ bone: 4, capsule: { from: [0, 0, 0] as Vec3, to: [0, 0.1, 0] as Vec3, radius: 0.03 } }];
    const binding = world.bindSkeleton({ skeleton: s.skeleton, proxies, collidesWith: 0 })!;
    const pins = Array.from({ length: n }, (_, i) => i);
    binding.pin(set, pins, { mesh });
    for (let frame = 1; frame <= 10; frame++) {
      s.pose(frame / 30);
      binding.update();
      world.update(1 / 60);
    }
    // The cut: half a metre aside and a different time in the clip
    s.pose(2, new Vector3(0.5, 0, 0.2));
    binding.update({ teleport });
    world.update(1 / 60);
    await world.read();
    const proxy: Body = binding.proxies[0];
    const pinSpeed = Math.max(...pins.map((i) => norm(particle(set, i, 'velocities'))));
    const pinError = Math.max(...pins.map((i) => dist(particle(set, i), skinnedVertex(mesh, i))));
    const bone = rigid(s.bones[4]);
    const proxyError = dist(proxy.position, fromBone(s.bones[4], [0, 0.05, 0]).toArray()) + angle(bone.q, proxy.rotation);
    return { world, s, mesh, set, binding, pins, proxySpeed: norm(proxy.velocity), pinSpeed, pinError, proxyError };
  };
  const plain = await cut(false);
  plain.world.destroy();
  const r = await cut(true);
  console.log(`animation cut (0.54 m): teleported, proxy ${r.proxySpeed.toExponential(2)} m/s, pins ${r.pinSpeed.toExponential(2)} m/s, pins ${r.pinError.toExponential(2)} m and proxy ${r.proxyError.toExponential(2)} from the new pose; written as motion, proxy ${plain.proxySpeed.toFixed(1)} m/s, pins ${plain.pinSpeed.toFixed(1)} m/s`);
  assert.ok(r.proxySpeed < 1e-6 && r.pinSpeed < 1e-6, 'at rest after a teleport');
  assert.ok(r.pinError < 1e-5 && r.proxyError < 1e-5, 'on the new pose');
  assert.ok(plain.proxySpeed > 10 && plain.pinSpeed > 10, 'an ordinary write is motion');
  // Remove: the pins fall freely, the proxy and targets are gone
  const { world, s, mesh, set, binding, pins } = r;
  binding.remove();
  assert.equal(world.targets.length, 0);
  assert.equal(world.bodies.length, 0);
  const before = particle(set, 0);
  for (let k = 0; k < 6; k++) world.step();
  await world.read();
  const fell = before[1] - particle(set, 0)[1];
  // Implicit Euler from rest: Σ g dt² (1 + 2 + ... + 6)
  const freeFall = 9.81 * (1 / 120) ** 2 * 21;
  assert.ok(Math.abs(fell - freeFall) < 1e-4, `falls freely once let go: ${fell} vs ${freeFall}`);
  // Rebind: the same records, a proxy in the freed slot, pins back on the skin
  const again = world.bindSkeleton({ skeleton: s.skeleton, proxies: [{ bone: 4, sphere: { radius: 0.02 } }], collidesWith: 0 })!;
  assert.equal(again.targets.first, binding.targets.first);
  again.pin(set, pins, { mesh });
  s.pose(2.1, new Vector3(0.5, 0, 0.2));
  again.update();
  world.update(1 / 60);
  await world.read();
  const rebound = Math.max(...pins.map((i) => dist(particle(set, i), skinnedVertex(mesh, i))));
  console.log(`after remove: pin fell ${fell.toExponential(4)} m in 6 steps (implicit Euler ${freeFall.toExponential(4)}); rebound pins ${rebound.toExponential(2)} m from the skin`);
  assert.ok(rebound < 1e-5, `rebound pins on the skin: ${rebound}`);
  world.destroy();
});
