// A surface and its box have exactly the same relative pose here and 4 km away (STE-4444).
// A 0.31 m child offset and the contact points themselves do not round-trip via a world-space f32.
import assert from 'node:assert/strict';
import { CONTACT_WORDS, K_RB, K_PEN, K_LAM } from '../src/avbd3d/gpu/layout.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

gpuTest('local triangle anchors survive a common translation for a box on a heightfield and offset children on a mesh', async device => {
  const w = await World.create({ device, maxBodies: 12, gravity: [0, 0, 0], iterations: 0 });
  try {
    const rotation = axisAngle([0, 1, 0], 0.17) as Quat;
    const size: Vec3 = [0.26, 0.2, 0.22];
    const parts: CompoundPart[] = [-0.31, 0.31].map(x => ({ shape: 'box', position: [x, 0, 0], size, rotation }));
    for (const [x, y] of [[0, 0], [4096, 0], [4096, 4096]]) {
      w.addHeightfield({ heights: new Float32Array(9), rows: 3, columns: 3, size: [4, 4], position: [x, y, 0], rotation });
      w.addBox({ size, rotation, position: [x, y + 0.09375, 0.75] });
      // Put the compound on the other side of the pair and keep the mesh turn independent of the parts.
      w.addCompound({ parts, position: [x, y + 0.09375, 6], rotation: axisAngle([0, 1, 0], 0.31) as Quat });
      w.addStaticMesh(gridMesh(2, 2, 2), { position: [x, y, 6], rotation: axisAngle([0, 1, 0], -0.23) as Quat });
    }
    w.step();
    const contacts = await w.solver.readContactList();
    // Check the geometry independently of translation invariance. Both planes are horizontal.
    // The bottom of each box is 6.25 mm below its plane, directly below the mesh anchor.
    const bodies = w.bodies;
    // All rows are fresh. Their normal separation is known in the shape's frame,
    // even when adding both anchors to large world coordinates would change it.
    const gpu = w.solver as unknown as { read(buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> };
    const rows = new Float32Array(await gpu.read(w.solver.contactStorage.contacts, contacts.length * CONTACT_WORDS * 4));
    const expected = w.solver.params.contactMargin - 0.00625;
    for (let i = 0; i < rows.length; i += CONTACT_WORDS) {
      assert.ok(Math.abs(rows[i + K_RB + 3] - expected) < 1e-6, 'initial normal gap');
      assert.ok(Math.hypot(rows[i + K_PEN + 3], rows[i + K_LAM + 3]) < 1e-6, 'initial tangential gap');
    }
    for (const p of contacts) {
      const a = bodies[p.a], b = bodies[p.b];
      const x = transform(vec3(), a.position, a.rotation, p.rA);
      const y = transform(vec3(), b.position, b.rotation, p.rB);
      const [surface, box] = a.fixed ? [x, y] : [y, x];
      const planeY = (a.fixed ? a : b).position[1];
      assert.ok(Math.abs(surface[1] - planeY) < 1e-6 && Math.abs(box[1] - planeY + 0.00625) < 1e-6, 'surface and box heights');
      assert.ok(Math.hypot(x[0] - y[0], x[2] - y[2]) < 1e-6, 'no spurious tangential offset');
    }
    for (const a of [1, 3]) for (const offset of [4, 8]) {
      const points = (id: number) => contacts.filter(c => c.a === id).sort((p, q) => p.feature - q.feature);
      const near = points(a), far = points(a + offset);
      assert.ok(near.length >= (a === 1 ? 3 : 6), 'triangle support on each body');
      assert.deepEqual(far.map(c => c.feature), near.map(c => c.feature));
      for (const [i, p] of near.entries()) {
        for (const key of ['rA', 'rB', 'normal'] as const) {
          assert.ok(p[key].every((v, k) => Math.abs(v - far[i][key][k]) < 1e-6), `body ${a} contact ${i} ${key}`);
        }
      }
    }
  } finally {
    w.destroy();
  }
});
