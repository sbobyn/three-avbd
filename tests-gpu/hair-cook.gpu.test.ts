import assert from 'node:assert/strict';
import { World } from 'three-avbd';
import { cookHairGuides, hairStrands, createHairCards, deformHairMesh } from 'three-avbd/cook';
import { gpuTest } from './device.ts';

gpuTest('cooked guides drive twist-aware cards through a moving root', async device => {
  const world = await World.create({ device, dt: 1/120, maxBodies: 4 });
  try {
    const rest = hairStrands(cookHairGuides([[0,0,0, 0,-.08,0, .02,-.12,0]], { verts: 8 }),
      { position: [.1,1,0], rotation: [0,0,0,1] });
    const set = world.addStrands(rest);
    const initial = await set.read();
    const { geometry, binding } = createHairCards({ ...rest, orientations: initial.orientations });
    try {
      const out = new Float32Array(48);
      deformHairMesh(binding, initial, out);
      geometry.attributes.position.array.forEach((v,i) => assert.ok(Math.abs(v-out[i]) < 2e-6));
      for (let i = 1; i <= 24; i++) {
        set.moveTo({ position: [.1+i*.001,1,0], rotation: [0,Math.sin(i*.01),0,Math.cos(i*.01)] });
        world.step();
      }
      const sample = await set.read();
      assert.equal(sample.step, 24);
      deformHairMesh(binding, sample, out);
      assert.ok(out.every(Number.isFinite));
      assert.ok(Math.abs((out[0]+out[3])/2-.124) < 2e-6);
      assert.ok(Math.abs(Math.hypot(out[0]-out[3],out[1]-out[4],out[2]-out[5])-.01) < 2e-6);
    } finally { geometry.dispose(); set.remove(); }
  } finally { world.destroy(); }
});
