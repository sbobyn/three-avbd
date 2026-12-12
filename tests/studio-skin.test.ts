import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { outfitIndex, fitStudio, readStudio } from '../examples/studio-skin.ts';
import { capsuleRagdollRig, crowdRig, placeVertex, skeletonRig, SKIN_FLOATS, type Quat } from '../examples/smpl-retarget.ts';
import { makeMannequin, PROXIES } from '../examples/fashion-runway-scene.ts';

for (const sex of ['female','male']) {
  for (const [detail, budget] of Object.entries({ hero: 30000, standard: 9500, crowd: 3000 })) {
    test(`${sex} ${detail} loads, fits and bends on the demo rigs`, async () => {
      const file = await readFile(new URL(`../public/mannequins/${sex}-${detail}.glb`, import.meta.url));
      assert.ok(file.length < 1_000_000);
      const model = readStudio((await new GLTFLoader().parseAsync(Uint8Array.from(file).buffer, '')).scene);
      assert.ok(model.index.length / 3 <= budget && model.index.length / 3 > budget * .95);
      const count = model.positions.length / 3;
      assert.ok(model.index.every(i => i < count));
      assert.equal(new Set(model.joints).size, 11);
      assert.equal(outfitIndex(model, 'cape'), model.index);
      const cut = outfitIndex(model, 'dress');
      assert.ok(cut.length < model.index.length && cut.length > model.index.length * .3);
      assert.ok(cut.every(i => i < count));
      let referenceSpan = 0;
      for (const rig of [crowdRig(), capsuleRagdollRig(), skeletonRig(makeMannequin().bones, PROXIES)]) {
        const { skin } = fitStudio(model, rig);
        assert.ok(skin.every(Number.isFinite));
        let top = -Infinity, bottom = Infinity, left = -Infinity, right = Infinity;
        const scale = (rig.points.crown[1] - rig.points.soleL[1]) / (1.81 - .015);
        for (let i = 0; i < count; i++) {
          const start = i*SKIN_FLOATS;
          let sum = 0;
          for (let j = 0; j < 4; j++) sum += skin[start+4*j+3];
          assert.ok(Math.abs(sum-1) < 1e-5);
          const [x,y] = placeVertex(skin,i,rig.rest);
          const height = (y-rig.points.soleL[1])/scale + .015;
          if (height >= 1.35 && height <= 1.43) {
            left = Math.max(left, x);
            right = Math.min(right, x);
          }
          top = Math.max(top,y);
          bottom = Math.min(bottom,y);
        }
        // Compare outer deltoids at the same reference height across all rigs.
        const span = (left-right)/scale;
        const [min, max] = sex === 'female' ? [.39,.44] : [.445,.49];
        assert.ok(span >= min && span <= max, `shoulder span ${span}`);
        if (referenceSpan) assert.ok(Math.abs(referenceSpan-span) < .002);
        referenceSpan = span;
        assert.ok(Math.abs(top-rig.points.crown[1]) < .015 && Math.abs(bottom-rig.points.soleL[1]) < .015);
        for (const part of ['upperArmL','forearmR','shinL'] as const) {
          const slot = rig.roles.indexOf(part);
          const turned = rig.rest.map((pose,k) => k === slot ? { ...pose, rotation: [.6,0,0,.8] as Quat } : pose);
          let moved = 0, blended = 0;
          for (let i = 0; i < count; i++) {
            const before = placeVertex(skin,i,rig.rest), after = placeVertex(skin,i,turned);
            const delta = Math.hypot(...after.map((x,k) => x-before[k]));
            assert.ok(Number.isFinite(delta) && delta < 1);
            if (delta > .01) {
              moved++;
              if (skin[i*SKIN_FLOATS+7] > .01) blended++;
            }
          }
          assert.ok(moved > 5 && blended > 0, part);
        }
      }
    });
  }
}
