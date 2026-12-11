// The body-mesh rigs (examples/smpl-retarget.ts, STE-3785) against the bodies the scenes really build, read back
// from the GPU before any step: the capsule ragdoll's 11 bodies (buildCapsuleRagdoll) and a crowd figure's 11 proxies
// (World.bindSkeleton on cape-crowd-scene's skeleton and PROXIES) and the runway mannequin's 11 of its 14, each pose relative to the figure's origin. A rig
// that disagreed would draw every mesh limb off its body (or turned half a turn about it). The SMPL files are not
// used: the fitting maths is tests/smpl-retarget.test.ts. Bound, fixed before the first run: 1e-5 m and 1e-5 in
// each quaternion component (f32 records; q and -q are the same turn).

import assert from 'node:assert/strict';
import { buildCapsuleRagdoll, capsuleRagdollWorld } from '../examples/capsule-ragdolls-scene.ts';
import { makeSkeleton, PROXIES } from '../examples/cape-crowd-scene.ts';
import { makeMannequin, PROXIES as MANNEQUIN_PROXIES } from '../examples/fashion-runway-scene.ts';
import { capsuleRagdollRig, crowdRig, type HumanoidRig, skeletonRig } from '../examples/smpl-retarget.ts';
import { type Body, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

function assertRest(rig: HumanoidRig, bodies: readonly Body[], origin: Vec3, what: string) {
  assert.equal(bodies.length, rig.roles.length);
  bodies.forEach((b, k) => {
    const want = rig.rest[k];
    const at = b.position.map((x, c) => x - origin[c]);
    assert.ok(Math.hypot(at[0] - want.position[0], at[1] - want.position[1], at[2] - want.position[2]) <= 1e-5, `${what} ${rig.roles[k]}: at [${at}] not [${want.position}]`);
    const q = b.rotation;
    const sign = q[0] * want.rotation[0] + q[1] * want.rotation[1] + q[2] * want.rotation[2] + q[3] * want.rotation[3] < 0 ? -1 : 1;
    for (let c = 0; c < 4; c++) assert.ok(Math.abs(sign * q[c] - want.rotation[c]) <= 1e-5, `${what} ${rig.roles[k]}: turned [${q}] not [${want.rotation}]`);
  });
}

gpuTest('body mesh rigs: the capsule ragdoll\'s, the crowd figure\'s and the runway mannequin\'s rest poses are the bodies the scenes build', async (device) => {
  const origin: Vec3 = [1.5, 2, -3];
  const ragdolls = await World.create({ device, ...capsuleRagdollWorld(1) });
  try {
    const doll = buildCapsuleRagdoll(ragdolls, origin);
    await ragdolls.read();
    assertRest(capsuleRagdollRig(), doll.bodies, origin, 'capsule ragdoll');
  } finally {
    ragdolls.destroy();
  }
  const crowd = await World.create({ device, maxBodies: PROXIES.length, maxTargets: 16 });
  try {
    const { root, skeleton } = makeSkeleton();
    root.position.set(...origin);
    root.updateMatrixWorld(true);
    const binding = crowd.bindSkeleton({ skeleton, proxies: PROXIES })!;
    assert.ok(binding, 'bound');
    await crowd.read();
    assertRest(crowdRig(), binding.proxies, origin, 'crowd figure');
  } finally {
    crowd.destroy();
  }
  // The runway's mannequin: 14 proxies, of which the rig draws from 11 (proxyIndex)
  const runway = await World.create({ device, maxBodies: MANNEQUIN_PROXIES.length, maxTargets: 16 });
  try {
    const { root, bones, skeleton } = makeMannequin();
    const rig = skeletonRig(bones, MANNEQUIN_PROXIES);
    root.position.set(...origin);
    root.updateMatrixWorld(true);
    const binding = runway.bindSkeleton({ skeleton, proxies: MANNEQUIN_PROXIES })!;
    assert.ok(binding, 'bound');
    await runway.read();
    assertRest(rig, rig.proxyIndex.map((k) => binding.proxies[k]), origin, 'mannequin');
  } finally {
    runway.destroy();
  }
});
