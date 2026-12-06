// The NeDO beams page's CPU side (examples/nedo-beams-scene.ts): the mesh, the bands, the masses, the two materials
// at a ratio, the bar theory's stretch and the room a count gets. The beams run through World in
// tests-gpu/nedo-beams.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { bandMaterials, bandTets, BEAM, beamMasses, COUNTS, hangingStretch, LENGTH, MESH, PARTICLES_PER_BEAM, place, RATIO, rootsOf, START, TET_VOLUME, TETS_PER_BEAM, THEIRS, WIDTH, WORLD, worldOptions } from '../examples/nedo-beams-scene.ts';

test('NeDO beams: the published beam: 16 × 2 × 2 cells of 0.025 m, 6 tets a cell, 8 bands, pinned at one end face; dt 1/120', () => {
  assert.deepEqual([...BEAM.cells, BEAM.cell, BEAM.bands, BEAM.poisson], [16, 2, 2, 0.025, 8, 0.3]);
  assert.ok(Math.abs(LENGTH - 0.4) < 1e-12 && Math.abs(WIDTH - 0.05) < 1e-12);
  assert.equal(PARTICLES_PER_BEAM, 17 * 3 * 3);
  assert.equal(TETS_PER_BEAM, 16 * 2 * 2 * 6);
  assert.deepEqual([WORLD.dt, THEIRS.dt, THEIRS.iterations, THEIRS.dampingRate], [1 / 120, 1 / 120, 15, 8]);
  assert.equal(MESH.pinned.length, 9);
  assert.equal(MESH.tip.length, 9);
  for (const i of MESH.pinned) assert.equal(MESH.positions[3 * i], 0);
  for (const i of MESH.tip) assert.ok(Math.abs(MESH.positions[3 * i] - LENGTH) < 1e-12);
});

test('NeDO beams: every tet has the volume of a sixth of a cell, positively oriented, and the mesh is conforming', () => {
  const p = MESH.positions;
  const faces = new Map<string, number>();
  for (let t = 0; t < TETS_PER_BEAM; t++) {
    const q = [...MESH.tets.subarray(4 * t, 4 * t + 4)];
    const e = [1, 2, 3].map((l) => [0, 1, 2].map((c) => p[3 * q[l] + c] - p[3 * q[0] + c]));
    const det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
    assert.ok(Math.abs(det / 6 - TET_VOLUME) < 1e-15, `tet ${t} volume ${det / 6}`);
    for (const f of [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]) {
      const key = f.map((c) => q[c]).sort((a, b) => a - b).join(',');
      faces.set(key, (faces.get(key) ?? 0) + 1);
    }
  }
  // Every face is in one tet (the boundary: two triangles a cell face) or two
  const counts = [...faces.values()];
  assert.ok(counts.every((n) => n === 1 || n === 2));
  assert.equal(counts.filter((n) => n === 1).length, 2 * 2 * (16 * 2 + 16 * 2 + 2 * 2));
});

test('NeDO beams: 8 bands of 2 cells alternate two materials, the pinned end first; at 100:1 they are NeDO\'s', () => {
  for (let b = 0; b < BEAM.bands; b++) assert.equal(MESH.band.filter((x) => x === b).length, TETS_PER_BEAM / BEAM.bands);
  assert.equal(bandTets(0).length + bandTets(1).length, 4 * TETS_PER_BEAM);
  assert.equal(bandTets(0).length, bandTets(1).length);
  assert.equal(RATIO.start, 100);
  assert.deepEqual(bandMaterials('mass', 100), [{ density: 10, youngs: 1e5 }, { density: 1000, youngs: 1e5 }]);
  assert.deepEqual(bandMaterials('stiffness', 100), [{ density: 1000, youngs: 1e4 }, { density: 1000, youngs: 1e6 }]);
  assert.deepEqual(bandMaterials('mass', 1), [{ density: 1000, youngs: 1e5 }, { density: 1000, youngs: 1e5 }]);
  assert.throws(() => bandMaterials('mass', 0.5), RangeError);
});

test('NeDO beams: the particle masses sum to the bands\' densities times their volumes', () => {
  const sum = (m: Float64Array) => m.reduce((a, b) => a + b, 0);
  const volume = LENGTH * WIDTH * WIDTH;
  assert.ok(Math.abs(sum(beamMasses('stiffness', 100)) - 1000 * volume) < 1e-12);
  assert.ok(Math.abs(sum(beamMasses('mass', 100)) - (1000 + 10) / 2 * volume) < 1e-12);
  assert.ok(Math.abs(sum(beamMasses('mass', 1)) - 1000 * volume) < 1e-12);
  assert.ok(beamMasses('mass', 1000).every((m) => m > 0));
});

test('NeDO beams: the bar theory\'s stretch: g ρ L² / 2E for one material, and less as the bands by the pinned end lighten', () => {
  assert.ok(Math.abs(hangingStretch(1) - (9.81 * 1000 * 0.4 ** 2) / (2 * 1e5)) < 1e-15);
  assert.ok(hangingStretch(10) < hangingStretch(1) && hangingStretch(100) < hangingStretch(10) && hangingStretch(1000) < hangingStretch(100));
  assert.ok(Math.abs(hangingStretch(100) - 4.4488e-3) < 1e-6);
});

test('NeDO beams: the hanging beam runs down from its root and the cantilever along +x; each count gets room for its pairs', () => {
  const near = (a: number[], b: number[]) => assert.ok(a.every((v, i) => Math.abs(v - b[i]) < 1e-12), `${a} against ${b}`);
  near(place('mass', [1, 2, 3], LENGTH, WIDTH / 2, WIDTH / 2), [1, 2 - LENGTH, 3]);
  near(place('stiffness', [1, 2, 3], LENGTH, WIDTH / 2, WIDTH / 2), [1 + LENGTH, 2, 3]);
  assert.ok(COUNTS.includes(START));
  for (const count of COUNTS) {
    assert.equal(worldOptions(count).maxParticles, 2 * count * PARTICLES_PER_BEAM);
    const seen = new Set<string>();
    for (let k = 0; k < count; k++) {
      const roots = rootsOf(count, k);
      seen.add(roots.mass.join()).add(roots.stiffness.join());
    }
    assert.equal(seen.size, 2 * count);
  }
});
