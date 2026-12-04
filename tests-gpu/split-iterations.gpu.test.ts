// Separate particle and rigid iteration counts (STE-3653, World `particleIterations`) on the GPU. Three boxes
// stacked on a floor and a 12 × 12 cloth hanging from its top edge 3 m away, apart (no contact between them):
//   - more particle iterations (10 rigid, 30 particle) leave the boxes bit for bit as 10 of both do (their rows are
//     updated only in the iterations that move them), and change the cloth;
//   - fewer (30 rigid, 10 particle) leave the cloth bit for bit as 10 of both, and change the boxes;
//   - a box resting on a pinned cloth, both ways, stays finite and on the cloth.
// The fake-device encoding is in tests/split-iterations-variant.test.ts.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const STEPS = 90;

async function apart(device: GPUDevice, iterations: number, particleIterations?: number) {
  const world = await World.create({ device, maxBodies: 8, maxParticles: 144, iterations, ...(particleIterations !== undefined ? { particleIterations } : {}) });
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const boxes = [0, 1, 2].map((k) => world.addBox({ size: [0.5, 0.5, 0.5], position: [-3, 0.25 + 0.5 * k + 0.01 * k, 0], rotation: [0, Math.sin(0.1 * k), 0, Math.cos(0.1 * k)] })!);
    const geometry = new THREE.PlaneGeometry(1, 1, 11, 11);
    const pins = Array.from({ length: 12 }, (_, i) => i);
    const cloth = world.addCloth(geometry, { matrix: new THREE.Matrix4().makeTranslation(3, 2, 0), pins })!;
    for (let s = 0; s < STEPS; s++) world.step();
    await world.read();
    if (world.error) throw world.error;
    return { boxes: boxes.flatMap((b) => [...b.position, ...b.rotation]), cloth: [...cloth.set.positions] };
  } finally {
    world.destroy();
  }
}

gpuTest('split iterations: extra particle iterations leave apart rigid bodies bit for bit, and extra rigid iterations the cloth', async (device) => {
  const base = await apart(device, 10);
  const moreParticles = await apart(device, 10, 30);
  const moreRigid = await apart(device, 30, 10);
  assert.deepEqual(moreParticles.boxes, base.boxes, 'boxes with 30 particle iterations');
  assert.notDeepEqual(moreParticles.cloth, base.cloth, 'the cloth changes with 30');
  assert.deepEqual(moreRigid.cloth, base.cloth, 'cloth with 30 rigid iterations');
  assert.notDeepEqual(moreRigid.boxes, base.boxes, 'the boxes change with 30');
  assert.ok([...base.boxes, ...base.cloth, ...moreParticles.cloth, ...moreRigid.boxes].every(Number.isFinite));
  // Equal counts are the default, bit for bit
  assert.deepEqual(await apart(device, 10, 10), base);
});

gpuTest('split iterations: a box resting on a pinned cloth stays finite and on it, both ways', async (device) => {
  for (const [iterations, particleIterations] of [[10, 24], [24, 10]]) {
    const world = await World.create({ device, maxBodies: 4, maxParticles: 400, iterations, particleIterations });
    try {
      const geometry = new THREE.PlaneGeometry(1, 1, 19, 19);
      const pins: number[] = [];
      for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) if (i === 0 || j === 0 || i === 19 || j === 19) pins.push(20 * j + i);
      const cloth = world.addCloth(geometry, { matrix: new THREE.Matrix4().makeTranslation(0, 1, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2)), pins, strainLimit: 0.05 })!;
      const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1.3, 0] })!;
      for (let s = 0; s < 120; s++) world.step();
      await world.read();
      if (world.error) throw world.error;
      const p = cloth.set.positions;
      let low = Infinity;
      for (let i = 1; i < p.length; i += 3) low = Math.min(low, p[i]);
      assert.ok(p.every(Number.isFinite) && box.position.every(Number.isFinite), `${iterations}/${particleIterations}: finite`);
      assert.ok(box.position[1] > low, `${iterations}/${particleIterations}: the box ${box.position[1]} above the cloth's lowest particle ${low}`);
      assert.ok(Math.abs(box.position[0]) < 0.4 && Math.abs(box.position[2]) < 0.4, `${iterations}/${particleIterations}: on the cloth`);
    } finally {
      world.destroy();
    }
  }
});
