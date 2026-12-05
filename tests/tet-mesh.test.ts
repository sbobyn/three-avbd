// TetMesh's geometry (STE-3658 D5, soft-body roadmap item 1 step one, 2026-12-05; docs/API.md "TetMesh"), on the
// CPU: tetSurface's boundary and tetGeometry's slots and rings. Bounds, stated before the first run: a 3 × 3 × 3
// lattice gives 108 triangles on 56 particles; every surface is closed (each directed edge's reverse once) and
// wound outward (its signed volume, Σ x0·(x1 × x2) / 6, equals the tets' total to 1e-12 relative); a face two tets
// share is never drawn; two separate bodies in one list give two closed surfaces; an irregular mesh (an
// octahedron of 4 tets about an axis, jittered) gives its 8 faces. The drawing itself is browser-only and has not
// been seen.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { oneRings, RING, ringNormals } from '../src/lib/cloth-topology.ts';
import { latticeTets, World } from '../src/lib/index.ts';
import { TET_ATTRIBUTES, tetGeometry } from '../src/lib/mesh.ts';
import { tetSurface } from '../src/lib/tet-surface.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const sub = (p: ArrayLike<number>, a: number, b: number) => [p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]];
const cross = (u: number[], v: number[]) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
const dot = (u: number[], v: number[]) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];

/** Σ of the tets' signed volumes. */
function tetVolume(p: ArrayLike<number>, tets: ArrayLike<number>): number {
  let v = 0;
  for (let t = 0; t < tets.length; t += 4) v += dot(sub(p, tets[t + 1], tets[t]), cross(sub(p, tets[t + 2], tets[t]), sub(p, tets[t + 3], tets[t]))) / 6;
  return v;
}

/** The closed surface's signed volume: Σ x0·(x1 × x2) / 6. */
function surfaceVolume(p: ArrayLike<number>, tris: ArrayLike<number>): number {
  let v = 0;
  const at = (i: number) => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
  for (let t = 0; t < tris.length; t += 3) v += dot(at(tris[t]), cross(at(tris[t + 1]), at(tris[t + 2]))) / 6;
  return v;
}

/** Closed and consistently wound: every directed edge once, and its reverse once. */
function assertClosed(tris: ArrayLike<number>, what: string): void {
  const directed = new Map<string, number>();
  for (let t = 0; t < tris.length; t += 3) for (let s = 0; s < 3; s++) {
    const key = `${tris[t + s]},${tris[t + ((s + 1) % 3)]}`;
    directed.set(key, (directed.get(key) ?? 0) + 1);
  }
  for (const [key, n] of directed) {
    const [a, b] = key.split(',');
    assert.equal(n, 1, `${what}: edge ${key} once`);
    assert.equal(directed.get(`${b},${a}`), 1, `${what}: edge ${key}'s reverse once`);
  }
}

/** Connected components of the triangles (by shared particles). */
function components(tris: ArrayLike<number>): number[][] {
  const parent = new Map<number, number>();
  const find = (x: number): number => {
    while (parent.get(x)! !== x) x = parent.get(x)!;
    return x;
  };
  for (let k = 0; k < tris.length; k++) if (!parent.has(tris[k])) parent.set(tris[k], tris[k]);
  for (let t = 0; t < tris.length; t += 3) for (const s of [1, 2]) parent.set(find(tris[t + s]), find(tris[t]));
  const groups = new Map<number, number[]>();
  for (let t = 0; t < tris.length; t += 3) {
    const r = find(tris[t]);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r)!.push(tris[t], tris[t + 1], tris[t + 2]);
  }
  return [...groups.values()];
}

/** A small seeded generator. */
function lcg(seed: number): () => number {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

test('tetSurface: a 3³ lattice cube, 108 triangles on 56 particles, closed and wound outward (exact volume); jittered too', () => {
  const { positions, tets } = latticeTets(3, 3, 3, 0.1 / 3);
  const s = tetSurface(tets);
  assert.equal(s.triangles.length / 3, 108);
  assert.equal(s.particles.length, 56);
  assertClosed(s.triangles, 'lattice');
  const want = tetVolume(positions, tets);
  assert.ok(Math.abs(want - 1e-3) < 1e-15, `lattice volume ${want}`);
  const got = surfaceVolume(positions, s.triangles);
  assert.ok(Math.abs(got - want) <= 1e-12 * want, `surface volume ${got} against ${want}`);
  assert.deepEqual([...s.local].map((k) => s.particles[k]), [...s.triangles], 'local names the same particles');
  // Positions jittered by up to 2 mm (every tet stays positively oriented): the same faces, the volumes still agree
  const rand = lcg(3658);
  const jittered = positions.map((v) => v + 0.004 * (rand() - 0.5));
  assert.ok(Array.from({ length: tets.length / 4 }, (_, e) => tetVolume(jittered, tets.subarray(4 * e, 4 * e + 4))).every((v) => v > 0));
  const jv = tetVolume(jittered, tets);
  assert.ok(Math.abs(surfaceVolume(jittered, s.triangles) - jv) <= 1e-12 * jv);
});

test('tetSurface: a face two tets share is never drawn', () => {
  // A triangular bipyramid: two tets on the face (0, 1, 2), apexes 3 above and 4 below
  const p = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.3, 0.3, 1, 0.3, 0.3, -1];
  const tets = [0, 1, 2, 3, 0, 2, 1, 4];
  assert.ok(tetVolume(p, tets.slice(0, 4)) > 0 && tetVolume(p, tets.slice(4)) > 0);
  const s = tetSurface(tets);
  assert.equal(s.triangles.length / 3, 6);
  const keys = Array.from({ length: 6 }, (_, t) => [...s.triangles.subarray(3 * t, 3 * t + 3)].sort().join(','));
  assert.ok(!keys.includes('0,1,2'), 'the shared face is left out');
  assertClosed(s.triangles, 'bipyramid');
  assert.ok(Math.abs(surfaceVolume(p, s.triangles) - tetVolume(p, tets)) <= 1e-12 * tetVolume(p, tets));
  assert.throws(() => tetSurface([0, 1, 2]), RangeError);
});

test('tetSurface: two separate bodies in one list give two closed surfaces', () => {
  const { positions, tets } = latticeTets(3, 3, 3, 0.1 / 3);
  const n = positions.length / 3;
  const both = new Float64Array(2 * positions.length);
  both.set(positions);
  both.set(positions.map((v, i) => (i % 3 === 0 ? v + 0.3 : v)), positions.length);
  const list = Uint32Array.from([...tets, ...tets.map((i) => i + n)]);
  const s = tetSurface(list);
  assert.equal(s.triangles.length / 3, 216);
  assert.equal(s.particles.length, 112);
  const parts = components(s.triangles);
  assert.equal(parts.length, 2);
  for (const [k, part] of parts.entries()) {
    assert.equal(part.length / 3, 108);
    assertClosed(part, `body ${k}`);
    assert.ok(Math.abs(surfaceVolume(both, part) - 1e-3) <= 1e-12 * 1e-3);
  }
});

test('tetSurface: an irregular mesh, an octahedron of 4 tets about its axis, jittered: its 8 faces', () => {
  const rand = lcg(17);
  const j = () => 0.1 * (rand() - 0.5);
  // 0 top, 1 bottom, 2..5 the equator
  const p = [j(), 1 + j(), j(), j(), -1 + j(), j(), 1 + j(), j(), j(), j(), j(), 1 + j(), -1 + j(), j(), j(), j(), j(), -1 + j()];
  const tets: number[] = [];
  for (let k = 0; k < 4; k++) {
    const q = [0, 1, 2 + k, 2 + ((k + 1) % 4)];
    tets.push(...(tetVolume(p, q) > 0 ? q : [q[0], q[2], q[1], q[3]]));
  }
  assert.ok(Array.from({ length: 4 }, (_, e) => tetVolume(p, tets.slice(4 * e, 4 * e + 4))).every((v) => v > 0));
  const s = tetSurface(tets);
  assert.equal(s.triangles.length / 3, 8);
  assert.equal(s.particles.length, 6);
  assertClosed(s.triangles, 'octahedron');
  const keys = Array.from({ length: 8 }, (_, t) => [...s.triangles.subarray(3 * t, 3 * t + 3)].sort().join(','));
  assert.ok(keys.every((k) => !(k.startsWith('0,1,'))), 'no face on the axis (each is shared)');
  const want = tetVolume(p, tets);
  assert.ok(Math.abs(surfaceVolume(p, s.triangles) - want) <= 1e-12 * want);
});

test('tetGeometry: each surface particle at its slot, rings over surface slots only; the rest normals of a lattice cube', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4, maxParticles: 256 });
  try {
    const { positions, tets } = latticeTets(3, 3, 3, 0.1 / 3);
    const a = world.addParticles({ positions, radius: 1 / 60 })!;
    const b = world.addParticles({ positions: positions.map((v, i) => (i % 3 === 0 ? v + 0.3 : v)), radius: 1 / 60 })!;
    const ta = world.addTets(a, tets, { youngs: 1e5, poisson: 0.3 });
    const tb = world.addTets(b, tets, { youngs: 1e5, poisson: 0.3 });
    const { geometry, triangles, droppedRingTriangles } = tetGeometry([ta, tb]);
    assert.equal(triangles, 216);
    assert.equal(geometry.index!.count, 3 * 216);
    const slots = geometry.getAttribute(TET_ATTRIBUTES.slot).array as Float32Array;
    assert.equal(slots.length, 112);
    const surface = tetSurface(tets);
    assert.deepEqual([...slots], [...[...surface.particles].map((p) => a.slot(p)), ...[...surface.particles].map((p) => b.slot(p))]);
    const allowed = new Set(slots);
    const ring0 = geometry.getAttribute(TET_ATTRIBUTES.ring0).array as Float32Array;
    const ring1 = geometry.getAttribute(TET_ATTRIBUTES.ring1).array as Float32Array;
    assert.ok([...ring0, ...ring1].every((s) => allowed.has(s)), 'rings name surface slots');
    // Each body's indices stay within its own vertices
    const index = geometry.index!.array as Uint32Array;
    assert.ok(index.subarray(0, 324).every((v) => v < 56) && index.subarray(324).every((v) => v >= 56 && v < 112));
    // The normals the vertex shader forms, at rest (ringNormals is its CPU twin): exact on a face, between faces at
    // an edge and a corner (smooth: the outline is sharp, the shading round)
    const p = Float64Array.from([...surface.particles].flatMap((q) => [positions[3 * q], positions[3 * q + 1], positions[3 * q + 2]]));
    const rings = oneRings({ particleCount: surface.particles.length, triangles: surface.local });
    const normals = ringNormals({ particleCount: surface.particles.length, positions: p }, rings);
    const L = 0.1;
    const angle = (k: number, axis: number[]) => (Math.acos(Math.min(1, Math.abs(dot([normals[3 * k], normals[3 * k + 1], normals[3 * k + 2]], axis)))) * 180) / Math.PI;
    const onBound = (v: number) => Math.abs(v) < 1e-9 || Math.abs(v - L) < 1e-9;
    const faceAngles: number[] = [];
    const edgeAngles: number[] = [];
    const cornerAngles: number[] = [];
    for (let k = 0; k < surface.particles.length; k++) {
      const x = [p[3 * k], p[3 * k + 1], p[3 * k + 2]];
      const bound = x.map(onBound);
      const n = bound.filter(Boolean).length;
      // Outward everywhere: the normal points away from the cube's centre
      assert.ok(dot([normals[3 * k], normals[3 * k + 1], normals[3 * k + 2]], x.map((v) => v - L / 2)) > 0, `normal ${k} outward`);
      const axis = bound.map((on, c) => (on ? Math.sign(x[c] - L / 2) : 0));
      const unit = axis.map((v) => v / Math.hypot(...axis));
      (n === 1 ? faceAngles : n === 2 ? edgeAngles : cornerAngles).push(angle(k, unit));
    }
    assert.ok(faceAngles.every((d) => d < 1e-6), 'a face vertex has the face normal');
    const span = (a: number[]) => `${Math.min(...a).toFixed(1)}–${Math.max(...a).toFixed(1)}°`;
    console.log(`tet mesh normals at rest (3³ cube): ${faceAngles.length} face vertices exact; ${edgeAngles.length} edge vertices ${span(edgeAngles)} off the edge's bisector; ${cornerAngles.length} corners ${span(cornerAngles)} off the diagonal; droppedRingTriangles ${droppedRingTriangles} (of ${3 * triangles} triangles in the vertices' fans, both cubes; RING ${RING})`);
  } finally {
    world.destroy();
  }
});
