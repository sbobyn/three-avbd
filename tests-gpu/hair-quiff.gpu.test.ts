import assert from 'node:assert/strict';
import { World, createHairDeformer } from 'three-avbd';
import { createHairFollowers } from 'three-avbd/cook';
import { quiffGroom } from '../examples/hair-quiff.ts';
import { DT, DAMPING, pivotAt, REST_POSE, strandColliders, BustMotion, headCentreAt, R } from '../examples/hair-scene.ts';
import { gpuTest } from './device.ts';

gpuTest('layered quiff follows the moving head with finite guides and followers', async device => {
  const { rest, groups } = quiffGroom();
  const world = await World.create({ device, maxBodies: 1, dt: DT });
  try {
    const set = world.addStrands({ ...rest, damping: DAMPING, contactRadius: .003,
      friction: .06, colliders: strandColliders(REST_POSE) });
    const rig = createHairFollowers({ ...rest, orientations: (await set.read()).orientations }, groups,
      { followersPerPair: 4, width: .0018, seed: 21, clumping: .68, densityVariation: .25 });
    const view = createHairDeformer(set,rig);
    const read = device.createBuffer({ size: view.output.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const motion = new BustMotion();
      motion.play('shake');
      let peak = 0, min = Infinity;
      for (let i = 1; i <= 100; i++) {
        const pose = motion.advance(DT);
        set.moveTo({ position: pivotAt(pose), rotation: pose.rotation });
        set.setColliders(strandColliders(pose));
        world.step();
        if (i%20) continue;
        view.update();
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(view.output,0,read,0,read.size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const p = new Float32Array(read.getMappedRange()), c = headCentreAt(pose);
        for (let k = 0; k < p.length; k += 4) {
          const d = Math.hypot(p[k]-c[0],p[k+1]-c[1],p[k+2]-c[2]);
          min = Math.min(min,d);
          peak = Math.max(peak,d);
        }
        read.unmap();
      }
      console.log({ min, peak, vertices: rig.blend.length });
      assert.ok(min > R-.005 && peak < .3);
    } finally { rig.geometry.dispose(); read.destroy(); view.dispose(); }
  } finally { world.destroy(); }
});
