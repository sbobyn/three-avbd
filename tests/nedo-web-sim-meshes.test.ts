// NeDO-Web-Sim's meshes as ported (examples/nedo-web-sim-meshes.ts, STE-3774): the counts of their benchmark scenes
// (tests/browser/benchmark.spec.ts and README.md at v0.3.0), the facts their own unit test asserts
// (tests/unit/mesh.test.ts: 49 vertices and 72 triangles for a 6 × 6 grid, 48 tets and 0.027 m³ for a 2 × 2 × 2 box
// of 0.3 m, 6·4·4·2 surface triangles for a resolution-4 sphere), and a SHA-256 of the arrays. The hashes are of this
// port's output: their code was read and not run, so they pin the port against drift and are not a cross-check with
// theirs. Changing a hash needs a reason in the port, not a new number.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { BENCH_MESHES, clothGrid, clothMasses, tetBox, tetMasses, tetSphere, type TetMesh } from '../examples/nedo-web-sim-meshes.ts';

const sha = (...arrays: ArrayBufferView[]) => {
  const hash = createHash('sha256');
  for (const a of arrays) hash.update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
  return hash.digest('hex');
};
const volumes = (m: TetMesh) => {
  const p = m.positions, k = m.tetrahedra, out: number[] = [];
  for (let t = 0; t < k.length; t += 4) {
    const [a, b, c, d] = [0, 1, 2, 3].map((q) => 3 * k[t + q]);
    const e = [b, c, d].map((q) => [p[q] - p[a], p[q + 1] - p[a + 1], p[q + 2] - p[a + 2]]);
    out.push((e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6);
  }
  return out;
};
/** Triangles on one tet only (the boundary). */
const surfaceFaces = (m: TetMesh) => {
  const seen = new Map<string, number>();
  const k = m.tetrahedra;
  for (let t = 0; t < k.length; t += 4) {
    for (const [a, b, c] of [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]) {
      const key = [k[t + a], k[t + b], k[t + c]].sort((x, y) => x - y).join(',');
      seen.set(key, (seen.get(key) ?? 0) + 1);
    }
  }
  return [...seen.values()].filter((n) => n === 1).length;
};

test('the squishy ball: 1,331 vertices and 6,000 tets, every tet positive, its pinned hash', () => {
  const ball = tetSphere(BENCH_MESHES.ball);
  assert.equal(ball.vertexCount, 1331);
  assert.equal(ball.tetCount, 6000);
  assert.equal(ball.positions.length, 3 * 1331);
  assert.equal(ball.tetrahedra.length, 4 * 6000);
  const v = volumes(ball);
  assert.ok(v.every((x) => x > 0));
  // The tets fill the inscribed polyhedron of a 0.15 m ball: a little under the sphere's volume
  const sphere = (4 / 3) * Math.PI * 0.15 ** 3;
  const total = v.reduce((a, b) => a + b, 0);
  assert.ok(total < sphere && total > 0.985 * sphere, `${total / sphere}`);
  assert.equal(surfaceFaces(ball), 6 * 10 * 10 * 2);
  // Lowest point 0.2 m above the plane, as their benchmark drops it
  let low = Infinity;
  for (let i = 1; i < ball.positions.length; i += 3) low = Math.min(low, ball.positions[i]);
  assert.ok(Math.abs(low - 0.2) < 1e-7);
  // Masses as their World makes them for rubber (1,100 kg/m³): density × volume, a quarter per corner
  const masses = tetMasses(ball, 1100);
  assert.ok(Math.abs(masses.reduce((a, b) => a + b, 0) - 1100 * total) < 1e-5);
  assert.equal(sha(ball.positions), '1cc3bac5c88f769da578bc5d4403e6639e80dbb489aba4ca029af6ef72eea322');
  assert.equal(sha(ball.tetrahedra), '5c70259de676a02d9cb0b04c2d3051647bca64b0fff28d4d361abc234cb92b8d');
});

test('the 3-layer cloth: 2,883 vertices and 5,400 triangles in three 31 × 31 grids 8 mm apart, its pinned hash', () => {
  const layers = [0, 1, 2].map((l) => clothGrid(BENCH_MESHES.layer(l)));
  assert.equal(layers.reduce((a, g) => a + g.vertexCount, 0), 2883);
  assert.equal(layers.reduce((a, g) => a + g.triangleCount, 0), 5400);
  assert.deepEqual(layers.map((g) => g.positions[1]), [0.5, 0.508, 0.516].map(Math.fround));
  assert.equal(sha(...layers.flatMap((g) => [g.positions, g.triangles])), 'f00a7aa6c499d899801c3e5122ebb0986f8631733ec1a8a1e9b855b78987e186');
});

test('the 10K cloth: 101 × 101 vertices, 20,000 triangles on alternating diagonals, corners 0 and 100 on one edge, its pinned hash', () => {
  const g = clothGrid(BENCH_MESHES.cloth10k);
  assert.equal(g.vertexCount, 101 * 101);
  assert.equal(g.vertexCount, 10201);
  assert.equal(g.triangleCount, 20000);
  // Vertex 0 at (−0.6, 0.7, −0.6), vertex 100 at (+0.6, 0.7, −0.6): the two pinned corners share the z = −0.6 edge
  assert.deepEqual([...g.positions.subarray(0, 3)], [-0.6, 0.7, -0.6].map(Math.fround));
  assert.deepEqual([...g.positions.subarray(300, 303)], [0.6, 0.7, -0.6].map(Math.fround));
  // Cell (0, 0) is even: (a, c, d), (a, d, b); cell (1, 0) is odd: (a, c, b), (b, c, d)
  assert.deepEqual([...g.triangles.subarray(0, 12)], [0, 101, 102, 0, 102, 1, 1, 102, 2, 2, 102, 103]);
  // Every triangle faces +y and has the area of half a 12 mm cell; the masses sum to cotton's 0.2 kg/m² × 1.44 m²
  const p = g.positions, f = g.triangles;
  for (let t = 0; t < f.length; t += 3) {
    const [a, b, c] = [3 * f[t], 3 * f[t + 1], 3 * f[t + 2]];
    const ny = (p[b + 2] - p[a + 2]) * (p[c] - p[a]) - (p[b] - p[a]) * (p[c + 2] - p[a + 2]);
    assert.ok(ny > 0 && Math.abs(ny / 2 - 0.012 ** 2 / 2) < 1e-9, `triangle ${t / 3}`);
  }
  assert.ok(Math.abs(clothMasses(g, 0.2).reduce((a, b) => a + b, 0) - 0.288) < 1e-6);
  assert.equal(sha(g.positions), 'c7181da5cc81f74197e868c11be08d3e786793b6a5daa2ad7ece53c82621a1bb');
  assert.equal(sha(g.triangles), 'fd23c110b07e350a0811c245c6f1d32e1812c569e536a2471cba25b9c57af94a');
});

test('what their own unit test asserts of the generators holds for the port', () => {
  const grid = clothGrid({ width: 1, height: 1, segmentsX: 6, segmentsY: 6, center: [0, 0.5, 0] });
  assert.deepEqual([grid.vertexCount, grid.triangleCount], [49, 72]);
  const box = tetBox({ size: [0.3, 0.3, 0.3], cells: [2, 2, 2], center: [0, 0.5, 0] });
  assert.equal(box.tetCount, 48);
  assert.equal(surfaceFaces(box), 6 * 2 * 2 * 2);
  const v = volumes(box);
  assert.ok(v.every((x) => x > 0));
  assert.ok(Math.abs(v.reduce((a, b) => a + b, 0) - 0.027) < 1e-8);
  const small = tetSphere({ radius: 0.12, resolution: 4, center: [0, 0.35, 0] });
  assert.deepEqual([small.vertexCount, small.tetCount], [125, 384]);
  assert.equal(surfaceFaces(small), 6 * 4 * 4 * 2);
  assert.ok(volumes(small).every((x) => x > 0));
});
