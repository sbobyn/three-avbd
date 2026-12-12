import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mannequin } from '../examples/mannequin.ts';
import { capsuleRagdollRig, crowdRig, placeVertex, SKIN_FLOATS } from '../examples/smpl-retarget.ts';

for (const rig of [capsuleRagdollRig(), crowdRig()]) {
  test(`studio mannequin fits every pivot at height ${rig.points.crown[1]}`, () => {
    for (const coarse of [true, false]) {
      const { skin, positions, index } = mannequin(rig, coarse);
      const count = positions.length / 3;
      assert.equal(skin.length, count * SKIN_FLOATS);
      assert.ok(index.every(i => i < count));
      const roles = new Set<number>();
      for (let i = 0; i < count; ++i) {
        const at = placeVertex(skin, i, rig.rest);
        roles.add(skin[i * SKIN_FLOATS + 19]);
        assert.ok(at.every((x, k) => Math.abs(x - positions[3 * i + k]) < 1e-6));
        assert.ok(at[1] >= rig.points.soleL[1] - 1e-6 && at[1] <= rig.points.crown[1] + 1e-6);
      }
      assert.equal(roles.size, rig.roles.length);
    }
  });
}
