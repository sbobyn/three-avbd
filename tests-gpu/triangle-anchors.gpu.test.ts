// A surface and its box have exactly the same relative pose here and 4 km away (STE-4444).
// A 0.31 m child offset and the contact points themselves do not round-trip via a world-space f32.
import assert from 'node:assert/strict';
import { CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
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

    // Load the same pairs under gravity so static friction carries the anchors into the
    // following step. Use the actual previous poses, since the solve can move the boxes.
    w.gravity = [0, -9.81, 0];
    w.iterations = 10;
    w.solver.params.contactMargin = 0.00625;
    // A small push along the plane moves the anchors within the static-friction threshold.
    for (const b of bodies) if (!b.fixed) b.applyImpulse([0, 0, b.mass * 0.0003]);
    w.step();
    await w.read();
    const holding = await w.solver.readContactList();
    for (const id of [1, 3, 5, 7, 9, 11]) assert.ok(holding.some(p => p.a === id && p.stick), `no sticking contact on pair ${id}`);
    w.step();
    const counts = await w.solver.readCounters();
    const { contacts: points, manifolds } = w.solver.contactStorage;
    const ids = new Uint32Array(await gpu.read(manifolds, counts.manifolds * MANIFOLD_WORDS * 4));
    const kept = new Float32Array(await gpu.read(points, counts.contacts * CONTACT_WORDS * 4));
    let checked = 0, maxTangent = 0;
    for (let m = 0; m < ids.length; m += MANIFOLD_WORDS) {
      const a = bodies[ids[m]], b = bodies[ids[m + 1]];
      const first = ids[m + 2], count = ids[m + 3] & 15;
      for (let k = first; k < first + count; k++) {
        const i = k * CONTACT_WORDS;
        const x = transform(vec3(), a.position, a.rotation, kept.subarray(i + K_RA, i + K_RA + 3));
        const y = transform(vec3(), b.position, b.rotation, kept.subarray(i + K_RB, i + K_RB + 3));
        const normal = (a.fixed ? y[1] - x[1] : x[1] - y[1]) + w.solver.params.contactMargin;
        const tangent = Math.hypot(x[0] - y[0], x[2] - y[2]);
        assert.ok(Math.abs(kept[i + K_RB + 3] - normal) < 1e-6, 'carried normal gap');
        assert.ok(Math.abs(Math.hypot(kept[i + K_PEN + 3], kept[i + K_LAM + 3]) - tangent) < 1e-6, 'carried tangential gap');
        maxTangent = Math.max(maxTangent, tangent);
        checked++;
      }
    }
    assert.ok(maxTangent > 1e-6, 'carried anchors retain the small tangential displacement');
    assert.equal(checked, counts.contacts);
    assert.ok(checked >= 3 * (3 + 6), 'the near set and both translations still have support');
  } finally {
    w.destroy();
  }
});
