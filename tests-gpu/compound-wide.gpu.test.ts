// STE-4441. Exercise the wide and serial pipelines on the same adapter, including the partial last
// workgroup. The latter sees a smaller workgroup limit. Both run real kernels and the same scene.
import assert from 'node:assert/strict';
import { COMPOUND_CHILD_A_SHIFT, COMPOUND_CHILD_B_SHIFT, COMPOUND_HULL_VERTEX_BIT } from '../src/avbd3d/gpu/compound-keys.ts';
import { convexHull, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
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
  const world = await World.create({ device, maxBodies: 160, requireHulls: true, storage: { growth: 'adaptive', perBody: { staged: 4 } } });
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
    world.step();
    const counters = await world.solver.readCounters();
    assert.equal(wide, !serial);
    assert.equal(counters.overflow, 0);
    assert.equal(counters.geometryPairs, rows);
    assert.equal(counters.geometryTruncated, 2, 'only the slot budget signalled');
    const points = (await world.solver.readContactList()).sort((a, b) => a.a - b.a || a.feature - b.feature);
    for (let i = 0; i < 4; i++) {
      const shift = i % 2 ? COMPOUND_CHILD_A_SHIFT : COMPOUND_CHILD_B_SHIFT;
      const ids = points.filter(p => p.a === i * 2 + 1).map(p => (p.feature >>> shift) & 15);
      assert.deepEqual(ids, i < 2 ? [5, 6, 9, 10] : [12, 13, 14, 15]);
    }
    assert.ok(points.some(p => p.a >= 128), 'contacts beyond the first workgroup');
    assert.ok(points.some(p => p.a >= 8 && !(p.feature & COMPOUND_HULL_VERTEX_BIT) && ((p.feature >>> 16) & 3) === 2), 'edge contacts');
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
