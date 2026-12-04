// A hinge limit that gives under its ragdoll's weight (2026-12-04, STE-3702; docs/FINDINGS.md "A hinge limit gives
// under its ragdoll's weight"). The 200 ragdolls on stairs (examples/hinges-scene.ts), run 2 of the perturbed runs
// (tests-gpu/chaotic-counts.ts), with storage sized so that no step overflows and is held, which makes the run
// repeatable (docs/FINDINGS.md "Two chaotic tests made deterministic"). Ragdoll 131's left forearm lands on a stair
// near step 36 with its upper arm free: the torso then hangs from the elbow's limit row, whose penalty starts at the
// forearm's moment about the axis over (dt L)², about 245, against contact rows at about 5.7e3. The elbow opens to
// 66.3° past its limit by step 40. joints.limitFloor floors the limit row at s·m/dt², m the lighter end's mass.

import assert from 'node:assert/strict';
import { buildRagdollStairs, RAGDOLL_JOINTS, WORLD } from '../examples/hinges-scene.ts';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { perturbedGravity } from './chaotic-counts.ts';
import { gpuTest } from './device.ts';

const RUN = 2;
const RAGDOLL = 131;
const LEFT_ELBOW = 3;

/** The first 60 steps, read every 10th: the worst angle past each hinge limit (rad) and the steps held. */
async function stairs(device: GPUDevice, extra: Partial<WorldOptions>) {
  const world = await World.create({
    device,
    maxBodies: WORLD.maxBodies,
    gravity: perturbedGravity(RUN),
    storage: { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 12 } },
    ...extra,
  });
  try {
    const joints = buildRagdollStairs(world).ragdolls.flatMap((d) => d.joints);
    const past = joints.map(() => 0);
    for (let s = 1; s <= 60; s++) {
      world.step();
      if (s % 10) continue;
      await world.read();
      joints.forEach((j, i) => {
        if (j.type === 'hinge' && j.limits) past[i] = Math.max(past[i], j.limits[0] - j.angle, j.angle - j.limits[1]);
      });
    }
    return { past, overflowSteps: (await world.readContactStorage()).overflowSteps };
  } finally {
    world.destroy();
  }
}

const deg = (r: number) => (r * 180) / Math.PI;

gpuTest('hinge limit floor: a ragdoll hanging from its elbow opens it 66° past its limit by default; joints.limitFloor 0.25 holds every hinge within 10°', async (device) => {
  const elbow = RAGDOLL * RAGDOLL_JOINTS + LEFT_ELBOW;
  const plain = await stairs(device, {});
  const floored = await stairs(device, { joints: { limitFloor: 0.25 } });
  console.log(`stairs run ${RUN}, steps 1-60: ragdoll ${RAGDOLL}'s left elbow ${deg(plain.past[elbow]).toFixed(1)}° past its limit by default, ${deg(floored.past[elbow]).toFixed(1)}° with limitFloor 0.25; worst hinge ${deg(Math.max(...plain.past)).toFixed(1)}° and ${deg(Math.max(...floored.past)).toFixed(1)}°`);
  assert.equal(plain.overflowSteps, 0, 'a held step would make the run timing-dependent');
  assert.equal(floored.overflowSteps, 0);
  // The defect, by default (measured 66.3°, 2026-12-04, M4 Max). When a default closes it, invert this.
  assert.ok(plain.past[elbow] >= Math.PI / 6, `elbow ${deg(plain.past[elbow])}°`);
  assert.ok(Math.max(...floored.past) < Math.PI / 18, `worst ${deg(Math.max(...floored.past))}°`);
});
