// STE-4441. Exercise the wide and serial pipelines on the same adapter, including the partial last
// workgroup. The latter sees a smaller workgroup limit. Both run real kernels and the same scene.
import assert from 'node:assert/strict';
import { COMPOUND_CHILD_A_SHIFT, COMPOUND_CHILD_B_SHIFT, COMPOUND_HULL_VERTEX_BIT } from '../src/avbd3d/gpu/compound-keys.ts';
import { convexHull, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle, qmul } from '../tests/helpers/compounds.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

async function contacts(gpu: GPUDevice, serial: boolean) {
  let wide = false;
  const limits = new Proxy(gpu.limits, {
    get: (t, p) => serial && p === 'maxComputeWorkgroupSizeX' ? 128 : Reflect.get(t, p, t),
  });
  const device = new Proxy(gpu, {
    get(t, p) {
      if (p === 'limits') return limits;
      if (p === 'createShaderModule') return (d: GPUShaderModuleDescriptor) => {
        if (d.code.includes('fn childMask(')) wide = true;
        return t.createShaderModule(d);
      };
      const value = Reflect.get(t, p, t);
      return typeof value === 'function' ? value.bind(t) : value;
    },
  });
  const world = await World.create({ device, maxBodies: 160, maxParticles: 4, particleContactDistance: 0.02, requireHulls: true, storage: { growth: 'adaptive', perBody: { staged: 4 } } });
  try {
    const cube = convexHull(Array.from({ length: 8 }, (_, i) => [1, 2, 4].map(b => (i & b ? 0.08 : -0.08))).flat())!;
    const parts = (hulls: boolean): CompoundPart[] => Array.from({ length: 16 }, (_, i) => {
      const position: Vec3 = [(i % 4 - 1.5) * 0.55, 0.002 * i, ((i >> 2) - 1.5) * 0.55];
      return hulls ? { shape: 'hull', hull: cube, position } : { shape: 'sphere', radius: 0.08, position };
    });
    // The small boxes each meet children 5, 6, 9, 10. The big boxes touch all
    // sixteen and must keep only the highest four. Reverse the body order on alternate pairs.
    const rows = 72;
    for (let i = 0; i < rows; i++) {
      const x = 5 * (i % 9), z = 5 * Math.floor(i / 9);
      const base = () => world.addCompound({ parts: parts(i >= 4), position: [x, 0, z], fixed: true })!;
      const moving = () => {
        const span = i < 2 ? 0.72 : 2.1;
        if (i < 4) return world.addBox({ size: [span, 0.2, span], position: [x, 0.16, z] })!;
        // Face, edge and corner approaches, including narrow misses inside the part's bounding sphere.
        const position: Vec3 = [x + 0.275 + 0.01 * (i % 17), 0.117 + 0.02 * (i % 3), z + 0.275 + 0.037 * (i % 5)];
        const rotation = axisAngle([1, 0.3, 0.6], i * 0.13) as Quat;
        if (i === 4) return world.addCompound({ parts: [{ shape: 'hull', hull: cube }], position, rotation })!;
        return world.addHull({ shape: cube, position, rotation })!;
      };
      if (i % 2) { moving(); base(); } else { base(); moving(); }
    }
    // An upright capsule touches part 5. The particle is 1 cm above part 10. Only the 2 cm
    // speculative margin brings its sphere within that part's box. Include an ordinary mesh pair
    // in the same dispatch to catch work repeated by multiple lanes.
    const extra = 2 * rows;
    world.addCompound({ parts: parts(true), position: [0, 0, 45], fixed: true });
    world.addCapsule({ radius: 0.05, halfLength: 0.07, position: [-0.275, 0.18, 44.725] });
    world.addParticles({ positions: [0.275, 0.15, 45.275], radius: 0.04, mass: 0.05 });
    world.addStaticMesh(gridMesh(2, 2), { position: [5, 0, 45] });
    world.addBox({ size: [0.2, 0.2, 0.2], position: [5.25, 0.09, 45.25] });
    // Symmetric ballast inside the main part enables the wide path without moving the centre.
    const inner: CompoundPart[] = [[0.1, 0, 0], [-0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0]].map(position =>
      ({ shape: 'sphere', position: position as Vec3, radius: 0.01 }));
    const cuboid = (half: Vec3) => convexHull(Array.from({ length: 8 }, (_, i) =>
      half.map((v, k) => i & (1 << k) ? v : -v)).flat())!;
    // The long face accepts this capsule end within its side-plane slack. A bare sphere
    // against the child's box would reject the corner before the hull test saw it.
    world.addCompound({ parts: [{ shape: 'hull', hull: cuboid([128, 1, 2]) }, ...inner], fixed: true, position: [0, 0, -8] });
    world.addCapsule({ radius: 0.0014, halfLength: 0.00002, position: [128.00125, 1.00124, -5.99878] });
    // A near-parallel hull edge with a slope smaller than a world-coordinate ulp at this offset.
    const rotation = qmul(axisAngle([0, 1, 0], 0.0002), qmul(axisAngle([0, 0, 1], 0.0001), axisAngle([1, 0, 0], Math.PI / 4))) as Quat;
    world.addHull({ shape: cuboid([0.25, 0.1875, 0.1875]), position: [0, 0, 2049.5], rotation });
    world.addCompound({ parts: [{ shape: 'box', size: [1.5, 1.5, 0.5] }, ...inner], fixed: true, position: [0, 0, 2049] });
    world.step();
    const counters = await world.solver.readCounters();
    assert.equal(wide, !serial);
    assert.equal(counters.overflow, 0);
    assert.equal(counters.geometryPairs, rows + 5);
    assert.equal(counters.geometryTruncated, 2, 'only the slot budget signalled');
    const points = (await world.solver.readContactList()).sort((a, b) => a.a - b.a || a.feature - b.feature);
    for (let i = 0; i < 4; i++) {
      const shift = i % 2 ? COMPOUND_CHILD_A_SHIFT : COMPOUND_CHILD_B_SHIFT;
      const ids = points.filter(p => p.a === i * 2 + 1).map(p => (p.feature >>> shift) & 15);
      assert.deepEqual(ids, i < 2 ? [5, 6, 9, 10] : [12, 13, 14, 15]);
    }
    assert.ok(points.some(p => p.b === extra + 4), 'capsule at the hull corner');
    assert.ok(points.some(p => p.b === extra + 6), 'near-parallel overlap');
    const children = points.filter(p => p.b === extra);
    assert.ok(children.some(p => p.a === extra + 1 && ((p.feature >>> COMPOUND_CHILD_B_SHIFT) & 15) === 5), 'capsule on a hull');
    assert.ok(children.some(p => p.a === world.solver.particleBase && ((p.feature >>> COMPOUND_CHILD_B_SHIFT) & 15) === 10), 'particle in the gap');
    assert.equal(points.filter(p => p.b === extra + 2).length, 4, 'only one lane stages a plain box on a mesh');
    assert.ok(points.some(p => p.a >= 128 && p.a < extra), 'contacts beyond the first workgroup');
    assert.ok(points.some(p => p.a >= 8 && p.a < extra && !(p.feature & COMPOUND_HULL_VERTEX_BIT) && ((p.feature >>> 16) & 3) === 2), 'edge contacts');
    return points;
  } finally {
    world.destroy();
  }
}

gpuTest('wide compounds preserve serial child selection, hull features, normals and anchors', async device => {
  const expected = await contacts(device, true);
  const actual = await contacts(device, false);
  assert.equal(actual.length, expected.length);
  for (const [i, p] of actual.entries()) {
    const q = expected[i];
    assert.deepEqual([p.a, p.b, p.feature], [q.a, q.b, q.feature]);
    for (const field of ['normal', 'rA', 'rB'] as const) {
      assert.ok(p[field].every((x, k) => Math.abs(x - q[field][k]) < 1e-5), `pair ${p.a}, ${p.b}: ${field}`);
    }
  }
});
