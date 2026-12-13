import { createShellFit } from '../examples/hair-shell.ts';
import { Quaternion, Vector3 } from 'three';
import assert from 'node:assert/strict';
import { World, createHairDeformer } from 'three-avbd';
import { createHairFollowers } from 'three-avbd/cook';
import { layeredCuts } from '../examples/hair-layered.ts';
import { layeredGroom } from '../examples/hair-quiff.ts';
import { DT, DAMPING, HEAD, pivotAt, REST_POSE, strandColliders, BustMotion, headCentreAt, R } from '../examples/hair-scene.ts';
import { gpuTest } from './device.ts';

for (const cut of layeredCuts) gpuTest(cut.id + ' follows the moving head with finite guides and followers', async device => {
  const { rest, groups, pairs } = layeredGroom(cut);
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
      // Catch the settled collapse before testing the moving head.
      for (let i = 0; i < 360; i++) world.step();
      const { positions } = await set.read();
      for (const [a,b] of pairs) {
        for (let j = 0; j < rest.verts; j++) {
          const k = 4*(a*rest.verts+j), l = 4*(b*rest.verts+j);
          assert.ok(Math.hypot(positions[k]-positions[l], positions[k+1]-positions[l+1],
            positions[k+2]-positions[l+2]) < .045, 'neighbouring locks separate');
        }
      }
      const local = new Vector3();
      motion.play('shake');
      let peak = 0, min = Infinity;
      for (let i = 1; i <= 240; i++) {
        if (i === 121) motion.play('nod');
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
        const inverse = new Quaternion(...pose.rotation).invert();
        let crest = 0, width = 0, left = 0, right = 0, centre = 0;
        for (let k = 0; k < p.length; k += 4) {
          const d = Math.hypot(p[k]-c[0],p[k+1]-c[1],p[k+2]-c[2]);
          local.set(p[k]-c[0],p[k+1]-c[1],p[k+2]-c[2]).applyQuaternion(inverse);
          crest = Math.max(crest,local.y);
          width = Math.max(width,Math.abs(local.x));
          if (local.x < -.06) left = Math.max(left,local.y);
          if (local.x > .06) right = Math.max(right,local.y);
          if (Math.abs(local.x) < .025) centre = Math.max(centre,local.y);
          assert.ok(Math.abs(local.x) >= .055 || local.z <= .06 || local.y > .04, 'ribbon across the face');
          min = Math.min(min,d);
          peak = Math.max(peak,d);
        }
        read.unmap();
        if (cut.id === 'quiff') assert.ok(crest > .115, 'quiff flattened against the skull');
        if (cut.id === 'coils') assert.ok(width > .14 && crest > .15, 'coils lost volume');
        if (cut.id === 'mohawk') assert.ok(centre > .16 && width < .13, 'lost central ridge');
        if (cut.id === 'pixie') assert.ok(width < .125 && crest < .13, 'crop expanded');
        if (cut.id === 'buns') assert.ok(Math.min(left,right) > centre+.012, 'ties collapsed');
      }
      console.log({ min, peak, vertices: rig.blend.length });
      assert.ok(min > R-.005 && peak < .3);
    } finally { rig.geometry.dispose(); read.destroy(); view.dispose(); }
  } finally { world.destroy(); }
});

gpuTest('imported hair lining follows the head while outer locks retain guide motion', async device => {
  const output = device.createBuffer({ size: 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: 48, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const shell = createShellFit(device,output,[.101,HEAD[1],HEAD[2],.14,HEAD[1],HEAD[2],.14,HEAD[1],HEAD[2]]);
  try {
    device.queue.writeBuffer(output,0,new Float32Array([1,2,3,1, .86,2.02,3,1, .95,2,3,1]));
    shell.update([1,2,3],[0,0,1,0]);
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(output,0,read,0,48);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const p = new Float32Array(read.getMappedRange());
    assert.ok(Math.abs(p[0]-.899)<1e-6);
    assert.ok(p[5]>2 && p[5]<2.02);
    assert.ok(Math.abs(p[8]-.899)<1e-6);
    read.unmap();
  } finally { shell.dispose(); output.destroy(); read.destroy(); }
});
