import assert from 'node:assert/strict';
import { World, createHairDeformer, type HairRig } from 'three-avbd';
import { cookHairGuides, createHairCards, createHairFollowers, deformHairMesh, hairStrands } from 'three-avbd/cook';
import { gpuTest } from './device.ts';

gpuTest('live hair skinning agrees with CPU for cards, twist and two-guide interpolation', async device => {
  const world = await World.create({ device, dt: 1/120, maxBodies: 4 });
  const rest = hairStrands(cookHairGuides([[0,0,0, 0,-.1,0], [.02,0,0, .03,-.08,.02]], { verts: 12 }));
  try {
    const set = world.addStrands(rest);
    const frames = { ...rest, orientations: (await set.read()).orientations };
    const cards = createHairCards(rest), followers = createHairFollowers(frames, [[0,1]]);
    const run = (rig: HairRig) => ({ rig, kernel: createHairDeformer(set, rig) });
    const cases = [run(cards.binding), run(followers)];
    assert.throws(() => createHairDeformer(set, { ...followers, blend: new Float32Array([1]) }));
    assert.throws(() => createHairDeformer(set, { ...cards.binding, starts: cards.binding.starts.map(() => 11) }));
    for (let i = 1; i <= 30; i++) {
      set.moveTo({ position: [.002*i,0,0], rotation: [0, Math.sin(i*.02), 0, Math.cos(i*.02)] });
      world.step();
      for (const c of cases) c.kernel.update();
    }
    const sample = await set.read();
    for (const { kernel, rig } of cases) {
      const a = deformHairMesh('bindingA' in rig ? rig.bindingA : rig, sample);
      const b = 'bindingB' in rig ? deformHairMesh(rig.bindingB,sample) : a;
      const buffer = device.createBuffer({ size: kernel.output.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(kernel.output,0,buffer,0,buffer.size);
        device.queue.submit([encoder.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        const actual = new Float32Array(buffer.getMappedRange());
        let error = 0;
        for (let k = 0; k < a.length; k++) {
          const v = Math.floor(k/3), t = 'blend' in rig ? rig.blend[v] : 0;
          error = Math.max(error,Math.abs(actual[4*v+k%3] - ((1-t)*a[k]+t*b[k])));
        }
        console.log('skin error (m)',error);
        assert.ok(error < 2e-6);
      } finally { buffer.destroy(); }
    }
    cases[0].kernel.dispose();
    assert.throws(cases[0].kernel.update);
    cases[1].kernel.update();
    set.remove();
    assert.throws(cases[1].kernel.update);
    assert.throws(() => createHairDeformer(set, cards.binding));
    cards.geometry.dispose();
    followers.geometry.dispose();
  } finally { world.destroy(); }
});

gpuTest('Three hair bridge releases borrowed storage once and leaves source geometry intact', async device => {
  const { createHairMesh } = await import('three-avbd');
  const world = await World.create({ device, dt: 1/120, maxBodies: 4 });
  const rest = hairStrands(cookHairGuides([[0,0,0, 0,-.1,0]]));
  const cards = createHairCards(rest);
  const buffer = device.createBuffer({ size: cards.binding.starts.length*16, usage: GPUBufferUsage.STORAGE });
  let destroyed = 0, geometryReleased = false;
  cards.geometry.addEventListener('dispose', () => { geometryReleased = true; });
  const renderer = {
    backend: { device, createStorageAttribute() {}, has: () => true, get: () => ({ buffer }),
      destroyAttribute() { destroyed++; buffer.destroy(); } },
    _attributes: { delete() {} },
  } as unknown as import('three/webgpu').WebGPURenderer;
  try {
    const set = world.addStrands(rest);
    const hair = createHairMesh(renderer,set,cards.geometry,cards.binding);
    assert.ok(hair.mesh.material.positionNode);
    hair.update();
    set.remove();
    hair.dispose();
    assert.throws(hair.update);
    assert.equal(destroyed,1);
    assert.equal(geometryReleased,false);
  } finally { cards.geometry.dispose(); world.destroy(); buffer.destroy(); }
});
