// Cloth, host side (D3-1, 2026-12-03, STE-3653, docs/CLOTH_DESIGN.md §5 and §9): the topology
// `World.addCloth` extracts (weld, edges, hinges, areas, one-rings) against closed-form counts on
// generated geometry (a plane, a cylinder with a UV seam, a sphere, an icosahedron, a mesh with
// duplicated vertices and degenerate triangles), the mass rules, painted attributes and the checks
// `addCloth` makes before it takes a slot, on a fake device (no GPU). The GPU behaviour is in
// tests-gpu/cloth.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three';
import { buildClothTopology, oneRings, RING, ringNormals } from '../src/lib/cloth-topology.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const positionsOf = (g: THREE.BufferGeometry): Float64Array => Float64Array.from(g.getAttribute('position').array as ArrayLike<number>);
const indexOf = (g: THREE.BufferGeometry): ArrayLike<number> | null => (g.index ? (g.index.array as ArrayLike<number>) : null);
const topologyOf = (g: THREE.BufferGeometry, options = {}) => buildClothTopology(positionsOf(g), indexOf(g), options);
/** Euler characteristic V - E + F of the welded mesh. */
const euler = (t: ReturnType<typeof topologyOf>) => t.particleCount - t.edges.length / 2 + t.triangles.length / 3;

async function world(maxParticles = 4096): Promise<World> {
  return World.create({ device: fakeDevice(), maxBodies: 8, maxParticles });
}

test('a plane: particle, edge, triangle, boundary and hinge counts follow from the grid', () => {
  for (const [a, b] of [[1, 1], [4, 3], [10, 10], [7, 2]]) {
    const g = new THREE.PlaneGeometry(1, 1, a, b);
    const t = topologyOf(g);
    const V = (a + 1) * (b + 1);
    const edges = a * (b + 1) + b * (a + 1) + a * b; // horizontal, vertical, one diagonal a quad
    assert.equal(t.vertexCount, V);
    assert.equal(t.particleCount, V);
    assert.equal(t.triangles.length / 3, 2 * a * b);
    assert.equal(t.edges.length / 2, edges);
    assert.equal(t.boundaryEdges, 2 * (a + b));
    assert.equal(t.hinges.length / 4, edges - 2 * (a + b), 'one hinge per interior edge');
    assert.equal(t.bendPairs.length / 2, edges - 2 * (a + b));
    assert.equal(euler(t), 1, 'a disc');
    assert.equal(t.droppedTriangles.length, 0);
    assert.equal(t.nonManifoldEdges, 0);
    assert.equal(t.coincidentHinges, 0);
    // The map is the identity on a grid in vertex order
    for (let v = 0; v < V; v++) assert.equal(t.renderToParticle[v], v);
  }
});

test('a plane: bend pairs are the vertices across each interior edge, in each edge\'s first-appearance order', () => {
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  const t = topologyOf(g);
  const p = t.positions;
  for (let h = 0; h < t.hinges.length / 4; h++) {
    const [a, b, o0, o1] = t.hinges.subarray(4 * h, 4 * h + 4);
    // The opposite vertices lie on either side of the edge, and are not the edge's
    assert.ok(![a, b].includes(o0) && ![a, b].includes(o1) && o0 !== o1);
    const side = (o: number) => Math.sign((p[3 * b] - p[3 * a]) * (p[3 * o + 1] - p[3 * a + 1]) - (p[3 * b + 1] - p[3 * a + 1]) * (p[3 * o] - p[3 * a]));
    assert.equal(side(o0), -side(o1), `hinge ${h}: the opposite vertices are on opposite sides of the edge`);
    assert.deepEqual([...t.bendPairs.subarray(2 * h, 2 * h + 2)], [Math.min(o0, o1), Math.max(o0, o1)]);
    assert.deepEqual([...t.edges.subarray(2 * t.hingeEdges[h], 2 * t.hingeEdges[h] + 2)], [Math.min(a, b), Math.max(a, b)]);
  }
  // Edges in order of first appearance: the first triangle's three sides
  const [a, b, c] = t.triangles;
  assert.deepEqual([...t.edges.subarray(0, 6)], [Math.min(a, b), Math.max(a, b), Math.min(b, c), Math.max(b, c), Math.min(c, a), Math.max(c, a)]);
});

test('a cylinder with a UV seam: the seam welds, every render vertex keeps its own entry, and the counts are those of an annulus', () => {
  for (const [radial, rows] of [[8, 1], [12, 5], [3, 2]]) {
    const g = new THREE.CylinderGeometry(0.5, 0.5, 1, radial, rows, true);
    const t = topologyOf(g);
    const V = (radial + 1) * (rows + 1);
    const P = radial * (rows + 1);
    assert.equal(t.vertexCount, V, 'render vertices are the source\'s');
    assert.equal(t.particleCount, P, 'the seam column welds');
    assert.equal(t.triangles.length / 3, 2 * radial * rows);
    assert.equal(t.edges.length / 2, radial * (rows + 1) + 2 * radial * rows);
    assert.equal(t.boundaryEdges, 2 * radial);
    assert.equal(euler(t), 0, 'an annulus');
    // Seam vertices (the last column) share their first column's particle, and keep a distinct render index
    const columns = radial + 1;
    for (let r = 0; r <= rows; r++) assert.equal(t.renderToParticle[r * columns + radial], t.renderToParticle[r * columns], `row ${r}`);
    assert.equal(new Set(t.renderToParticle).size, P);
    // The particle's own vertex is the first of its render vertices
    for (let p = 0; p < P; p++) assert.equal(t.renderToParticle[t.particleVertex[p]], p);
    assert.ok(t.particleVertex.every((v, p) => p === 0 || v > t.particleVertex[p - 1]), 'numbered by first render vertex');
  }
});

test('a sphere and icosahedra: pole duplicates weld and Euler\'s formula gives V - E + F = 2', () => {
  for (const [w, h] of [[8, 6], [16, 12], [5, 3]]) {
    const t = topologyOf(new THREE.SphereGeometry(1, w, h));
    // Poles are single particles; the sphere omits the degenerate triangles at them
    assert.equal(t.particleCount, w * (h - 1) + 2);
    assert.equal(t.triangles.length / 3, 2 * w * (h - 1));
    assert.equal(t.edges.length / 2, 3 * w * (h - 1));
    assert.equal(euler(t), 2);
    assert.equal(t.boundaryEdges, 0);
    assert.equal(t.hinges.length / 4, t.edges.length / 2, 'every edge of a closed mesh is a hinge');
    assert.equal(t.droppedTriangles.length, 0);
    assert.equal(t.vertexCount, (w + 1) * (h + 1));
  }
  for (const detail of [0, 1, 2, 3]) {
    const g = new THREE.IcosahedronGeometry(1, detail);
    assert.equal(g.index, null, 'non-indexed: every triangle has its own vertices');
    const t = topologyOf(g);
    const k = (detail + 1) ** 2;
    assert.equal(t.vertexCount, 60 * k);
    assert.equal(t.particleCount, 10 * k + 2);
    assert.equal(t.triangles.length / 3, 20 * k);
    assert.equal(t.edges.length / 2, 30 * k);
    assert.equal(t.hinges.length / 4, 30 * k);
    assert.equal(euler(t), 2);
    assert.equal(t.boundaryEdges, 0);
  }
});

test('a mesh with duplicated vertices and degenerate triangles: welded, dropped and counted', () => {
  // Two squares, each a pair of triangles on its own four vertices (one edge shared by position),
  // plus a triangle with a repeated vertex, a collinear one, two coincident-vertex ones and one
  // vertex nothing uses
  const positions = [
    0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, // square A: vertices 0..3
    1, 0, 0, 2, 0, 0, 1, 1, 0, 2, 1, 0, // square B: 4..7 (4 and 6 repeat 1 and 3)
    5, 5, 5, // 8: unused
    0, 0, 0, 1, 0, 0, 0.5, 0, 0, // 9, 10, 11: collinear
    0, 0, 0, 0, 0, 0, 1, 1, 1, // 12, 13, 14: first two coincide
  ];
  const index = [0, 1, 2, 1, 3, 2, 4, 5, 6, 5, 7, 6, 0, 0, 1, 9, 10, 11, 12, 13, 14];
  const t = buildClothTopology(positions, index);
  assert.equal(t.vertexCount, 15);
  assert.equal(t.renderTriangleCount, 7);
  assert.deepEqual([...t.droppedTriangles], [4, 5, 6], 'repeated vertex, collinear and coincident');
  assert.equal(t.triangles.length / 3, 4);
  assert.deepEqual([...t.triangleSource], [0, 1, 2, 3]);
  assert.equal(t.particleCount, 6, 'the two squares share an edge: 4 + 4 - 2');
  assert.equal(t.renderToParticle[4], t.renderToParticle[1]);
  assert.equal(t.renderToParticle[6], t.renderToParticle[3]);
  for (const v of [8, 11, 14]) assert.equal(t.renderToParticle[v], -1, `vertex ${v} is in no kept triangle`);
  // Vertices only the dropped triangles use, but at a kept particle's position, weld to it
  assert.deepEqual([9, 10, 12, 13].map((v) => t.renderToParticle[v]), [0, 1, 0, 0].map((v) => t.renderToParticle[v]));
  assert.equal(t.edges.length / 2, 9);
  assert.equal(t.boundaryEdges, 6);
  assert.equal(t.hinges.length / 4, 3);
  assert.equal(euler(t), 1);
  assert.ok(Math.abs(t.totalArea - 2) < 1e-15);
});

test('welding: a tolerance welds closer vertices and leaves the rest, 0 welds only equal positions, and a vertex joins the first representative', () => {
  const tol = 1e-3;
  const line = (gap: number) => [0, 0, 0, gap, 0, 0, 0, 1, 0, 1, 1, 0.2, 2, 1, 0.2];
  // Vertices 0 and 1 are `gap` apart: triangles (0, 2, 3) and (1, 3, 4) share an edge once they weld
  for (const [gap, welded] of [[0.9 * tol, true], [1.1 * tol, false], [0, true]] as const) {
    const t = buildClothTopology(line(gap), [0, 2, 3, 1, 3, 4], { weld: tol });
    assert.equal(t.particleCount, welded ? 4 : 5, `gap ${gap}`);
    assert.equal(t.renderToParticle[0] === t.renderToParticle[1], welded);
  }
  // Tolerance 0: equal positions only
  assert.equal(buildClothTopology(line(0), [0, 2, 3, 1, 3, 4], { weld: 0 }).particleCount, 4);
  assert.equal(buildClothTopology(line(1e-12), [0, 2, 3, 1, 3, 4], { weld: 0 }).particleCount, 5);
  // Across cell boundaries and negative coordinates: 40 triangles, each with a copy of its first corner 0.4·tol away along every axis
  const dup: number[] = [];
  const tri: number[] = [];
  for (let k = 0; k < 40; k++) {
    const base = [(k % 7) - 3.3 + 0.0123 * k, ((k * 5) % 9) - 4.1, ((k * 3) % 5) - 2.2];
    dup.push(...base, base[0] + 0.4 * tol, base[1] - 0.4 * tol, base[2] + 0.4 * tol, base[0] + 1, base[1], base[2], base[0], base[1] + 0.5, base[2]);
    tri.push(4 * k, 4 * k + 2, 4 * k + 3, 4 * k + 1, 4 * k + 3, 4 * k + 2);
  }
  const t = buildClothTopology(dup, tri, { weld: tol });
  assert.equal(t.particleCount, 120, 'each corner and its copy weld once');
  assert.equal(buildClothTopology(dup, tri, { weld: 0.3 * tol }).particleCount, 160, 'a tolerance below the copies\' distance welds nothing');
  // The representative is the lowest-numbered vertex; welding is by distance, not by chains
  const chain = [0, 0, 0, 0.8e-3, 0, 0, 1.6e-3, 0, 0, 0, 1, 0];
  const c = buildClothTopology(chain, [0, 3, 1, 1, 3, 2], { weld: 1e-3 });
  assert.deepEqual([...c.renderToParticle], [0, 0, 1, 2], 'vertex 2 is 1.6e-3 from the first representative: not welded to it');
});

test('welding refuses what it cannot weld: bad tolerance, non-finite positions, indices out of range, no triangles, only degenerate triangles', () => {
  const quad = [0, 0, 0, 1, 0, 0, 0, 1, 0];
  assert.throws(() => buildClothTopology(quad, [0, 1, 2], { weld: -1 }), /weld is a finite tolerance/);
  assert.throws(() => buildClothTopology(quad, [0, 1, 2], { weld: NaN }), /weld is a finite tolerance/);
  assert.throws(() => buildClothTopology([0, 0, 0, 1, 0, NaN, 0, 1, 0], [0, 1, 2]), /vertex 1 has a non-finite position/);
  assert.throws(() => buildClothTopology(quad, [0, 1, 3]), /index 2 is 3, not one of the 3 vertices/);
  assert.throws(() => buildClothTopology(quad, [0, 1]), /no triangles/);
  assert.throws(() => buildClothTopology([0, 0, 0, 1, 0, 0], null), /no triangles/);
  assert.throws(() => buildClothTopology([0, 0, 0, 1, 0, 0, 2, 0, 0], [0, 1, 2]), /every triangle is degenerate/);
  assert.throws(() => buildClothTopology(quad, [0, 1, 2], { nonManifold: 'ignore' as 'error' }), /nonManifold is/);
});

test('non-manifold edges: three triangles on one edge throw naming it; allow keeps it as one edge with no bend pair', () => {
  // A book with three pages on the edge (0, 1)
  const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0];
  const index = [0, 1, 2, 1, 0, 3, 0, 1, 4];
  assert.throws(() => buildClothTopology(positions, index), /edge between particles 0 and 1 \(render vertices 0 and 1\) is shared by 3 triangles/);
  const t = buildClothTopology(positions, index, { nonManifold: 'allow' });
  assert.equal(t.nonManifoldEdges, 1);
  assert.equal(t.edges.length / 2, 7);
  assert.equal(t.hinges.length / 4, 0, 'the shared edge has no bend pair; the others are boundary');
  assert.equal(t.boundaryEdges, 6);
  assert.equal(t.edgeTriangleCount[0], 3);
  // A doubled triangle: each edge has two triangles with the same opposite vertex: kept as edges, not hinges
  const d = buildClothTopology([0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 2, 0, 2, 1]);
  assert.equal(d.edges.length / 2, 3);
  assert.equal(d.hinges.length / 4, 0);
  assert.equal(d.coincidentHinges, 3);
  assert.equal(d.nonManifoldEdges, 0);
});

test('area and lumped mass: a third of each triangle on its corners, the total area exact', () => {
  const g = new THREE.PlaneGeometry(2, 3, 5, 7);
  const t = topologyOf(g);
  // (PlaneGeometry's positions are f32, so its areas are exact to about 1e-7)
  assert.ok(Math.abs(t.totalArea - 6) < 1e-6);
  let sum = 0;
  for (const a of t.vertexArea) sum += a;
  assert.ok(Math.abs(sum - t.totalArea) / 6 < 1e-12, 'the lumped areas sum to the total (f64)');
  // Per vertex: a third of the area of the triangles touching it, summed independently
  const expected = new Float64Array(t.particleCount);
  for (let k = 0; k < t.triangles.length / 3; k++) for (let s = 0; s < 3; s++) expected[t.triangles[3 * k + s]] += t.triangleAreas[k] / 3;
  assert.deepEqual(t.vertexArea, expected);
  const cell = (2 / 5) * (3 / 7);
  // A corner vertex touches 1 or 2 triangles of a cell; an interior vertex 6; areas are half a cell each
  const interior = 3 * 6 + 2;
  assert.ok(Math.abs(t.vertexArea[interior] - (6 * cell) / 2 / 3) < 1e-6, 'interior: six triangles of half a cell');
  assert.ok(t.triangleAreas.every((a) => Math.abs(a - cell / 2) < 1e-6));
  // A sphere of unit radius: the faceted area is below 4π, approaching it
  const s = topologyOf(new THREE.SphereGeometry(1, 64, 48));
  assert.ok(s.totalArea < 4 * Math.PI && s.totalArea > 0.99 * 4 * Math.PI, `sphere area ${s.totalArea}`);
});

test('one-rings: fan order, closed fans end where they began, boundary fans are open, hubs and breaks are counted', () => {
  const g = new THREE.PlaneGeometry(1, 1, 4, 4);
  const t = topologyOf(g);
  const { ring, droppedTriangles } = oneRings(t);
  assert.equal(droppedTriangles, 0);
  const center = 2 * 5 + 2;
  const r = [...ring.subarray(RING * center, RING * center + RING)];
  assert.equal(r[0], r[6], 'an interior valence-6 fan closes: seven entries, the first again');
  assert.equal(r[7], center, 'padded with the particle itself');
  assert.equal(new Set(r.slice(0, 6)).size, 6);
  // Consecutive entries are the corners of the particle's triangles
  const own = new Set<string>();
  for (let k = 0; k < t.triangles.length / 3; k++) {
    const c = [...t.triangles.subarray(3 * k, 3 * k + 3)];
    for (let s = 0; s < 3; s++) if (c[s] === center) own.add(`${c[(s + 1) % 3]},${c[(s + 2) % 3]}`);
  }
  for (let k = 0; k < 6; k++) assert.ok(own.has(`${r[k]},${r[k + 1]}`), `ring pair ${k}`);
  // A corner touches fewer triangles; its ring is an open run
  const corner = [...ring.subarray(0, RING)];
  assert.equal(corner[0] === corner[2] || corner[1] === corner[2], false);
  assert.equal(corner[corner.length - 1], 0, 'padded with itself');
  // A cone: one hub in 12 triangles, only seven fit
  const hub: number[] = [0, 0, 1];
  const tris: number[] = [];
  for (let k = 0; k < 12; k++) {
    const a = (2 * Math.PI * k) / 12;
    hub.push(Math.cos(a), Math.sin(a), 0);
  }
  for (let k = 0; k < 12; k++) tris.push(0, 1 + k, 1 + ((k + 1) % 12));
  const cone = buildClothTopology(hub, tris);
  const rings = oneRings(cone);
  assert.equal(rings.droppedTriangles, 12 - 7, 'a closed fan of 12 holds 7 triangles in 8 entries');
  // Two fans meeting at a vertex (a bow tie) are two runs joined by the vertex itself
  const bow = buildClothTopology([0, 0, 0, 1, 1, 0, 1, -1, 0, -1, 1, 0, -1, -1, 0], [0, 1, 2, 0, 4, 3]);
  const tie = [...oneRings(bow).ring.subarray(0, RING)];
  assert.deepEqual(tie.slice(0, 5), [bow.renderToParticle[1], bow.renderToParticle[2], 0, bow.renderToParticle[4], bow.renderToParticle[3]]);
  // A huge fan takes the map path without error
  const big: number[] = [0, 0, 1];
  const bigTris: number[] = [];
  const n = 400;
  for (let k = 0; k < n; k++) big.push(Math.cos((2 * Math.PI * k) / n), Math.sin((2 * Math.PI * k) / n), 0);
  for (let k = 0; k < n; k++) bigTris.push(0, 1 + k, 1 + ((k + 1) % n));
  assert.equal(oneRings(buildClothTopology(big, bigTris)).droppedTriangles, n - 7);
});

test('one-ring normals: unit, along the winding on a flat sheet, radial on a sphere, equal across a UV seam, and the cape\'s four-neighbour direction on a grid', () => {
  // Flat: a plane's triangles wind towards +z
  const flat = topologyOf(new THREE.PlaneGeometry(1, 1, 6, 6));
  const n = ringNormals(flat, oneRings(flat));
  for (let p = 0; p < flat.particleCount; p++) {
    assert.ok(Math.abs(Math.hypot(n[3 * p], n[3 * p + 1], n[3 * p + 2]) - 1) < 1e-12, `unit at ${p}`);
    assert.ok(Math.abs(n[3 * p + 2] - 1) < 1e-12 && Math.abs(n[3 * p]) < 1e-12, `+z at ${p}`);
  }
  // Curved: a sphere's normals point outward; the faceted ring normal is within a few degrees of radial
  const sphereGeometry = new THREE.SphereGeometry(1, 48, 32);
  const sphere = topologyOf(sphereGeometry);
  const sn = ringNormals(sphere, oneRings(sphere));
  let worst = 1;
  for (let p = 0; p < sphere.particleCount; p++) {
    const [x, y, z] = [sphere.positions[3 * p], sphere.positions[3 * p + 1], sphere.positions[3 * p + 2]];
    assert.ok(Math.abs(Math.hypot(sn[3 * p], sn[3 * p + 1], sn[3 * p + 2]) - 1) < 1e-12);
    worst = Math.min(worst, sn[3 * p] * x + sn[3 * p + 1] * y + sn[3 * p + 2] * z);
  }
  assert.ok(worst > 0.995, `radial: least cosine ${worst}`);
  // The poles (24 triangles on one vertex, 8 ring entries) keep evenly spaced spokes: still on the axis to a few degrees
  const poleCosine = [0, sphere.particleCount - 1].map((p) => Math.abs(sn[3 * p + 1]));
  console.log(`sphere poles (valence 24, ring of ${RING}): normal within ${(Math.acos(Math.min(...poleCosine)) * 180 / Math.PI).toFixed(2)}° of the axis`);
  assert.ok(Math.min(...poleCosine) > 0.99, `poles ${poleCosine}`);
  // A cylinder's seam: both render vertices have one particle, hence one normal, pointing outward
  const cylinder = new THREE.CylinderGeometry(0.5, 0.5, 1, 16, 3, true);
  const c = topologyOf(cylinder);
  const cn = ringNormals(c, oneRings(c));
  for (let r = 0; r <= 3; r++) {
    const p = c.renderToParticle[r * 17 + 16];
    assert.equal(p, c.renderToParticle[r * 17]);
    const [x, , z] = [c.positions[3 * p], 0, c.positions[3 * p + 2]];
    // Outward, within a few degrees of radial (a diagonal split weights the two sides' facets unequally)
    assert.ok((cn[3 * p] * x + cn[3 * p + 2] * z) / 0.5 > 0.995, `n·x / r = ${(cn[3 * p] * x + cn[3 * p + 2] * z) / 0.5}`);
  }
  // The cape's normal, cross(right - left, up - down), on an interior vertex of the same grid: the same direction (here and on a ripple)
  const grid = new THREE.PlaneGeometry(1, 1, 8, 8);
  const ripple = positionsOf(grid);
  for (let v = 0; v < ripple.length / 3; v++) ripple[3 * v + 2] = 0.03 * Math.sin(5 * ripple[3 * v]) * Math.cos(4 * ripple[3 * v + 1]);
  const g = buildClothTopology(ripple, indexOf(grid));
  const gn = ringNormals(g, oneRings(g));
  let flatWorst = 0;
  let rippleWorst = 0;
  for (const heights of [false, true]) {
    const pos = heights ? ripple : positionsOf(grid);
    const t = heights ? g : flat0(grid);
    const nn = heights ? gn : ringNormals(t, oneRings(t));
    for (let j = 1; j < 8; j++) for (let i = 1; i < 8; i++) {
      const at = (a: number, b: number) => [pos[3 * (b * 9 + a)], pos[3 * (b * 9 + a) + 1], pos[3 * (b * 9 + a) + 2]];
      const [l, rr, d, u] = [at(i - 1, j), at(i + 1, j), at(i, j - 1), at(i, j + 1)];
      // PlaneGeometry rows run from +y down: 'up' in the cape's sense is the previous row, so the cape's cross is the winding's
      const a = rr.map((x, k) => x - l[k]);
      const b = d.map((x, k) => x - u[k]);
      const cape = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const len = Math.hypot(...cape);
      const p = j * 9 + i;
      const cos = (cape[0] * nn[3 * p] + cape[1] * nn[3 * p + 1] + cape[2] * nn[3 * p + 2]) / len;
      if (heights) rippleWorst = Math.max(rippleWorst, 1 - cos);
      else flatWorst = Math.max(flatWorst, 1 - cos);
    }
  }
  console.log(`one-ring normal against the cape's four-neighbour normal: flat 1 - cos = ${flatWorst.toExponential(2)}, 3 cm ripple on 12.5 cm cells ${rippleWorst.toExponential(2)}`);
  assert.ok(flatWorst < 1e-6, `flat grid: ${flatWorst}`);
  assert.ok(rippleWorst < 2e-3, `ripple: ${rippleWorst}`);
});

function flat0(grid: THREE.BufferGeometry) {
  return topologyOf(grid);
}

// --- World.addCloth: what it checks before a slot is taken, masses and painted attributes ------

test('addCloth: mass is area times density (f64 within 1e-9 relative, f32 within rounding), a third of the adjacent triangles per vertex, painted mass scales', async () => {
  const w = await world();
  const g = new THREE.PlaneGeometry(1.5, 2, 9, 11);
  const cloth = w.addCloth(g, { density: 0.37 })!;
  // The geometry's area, summed here from its own triangles (f64, from the f32 positions the geometry holds)
  const raw = positionsOf(g);
  const ix = g.index!.array;
  let area = 0;
  for (let k = 0; k < ix.length; k += 3) {
    const [a, b, c] = [ix[k], ix[k + 1], ix[k + 2]];
    const u = [0, 1, 2].map((i) => raw[3 * b + i] - raw[3 * a + i]);
    const v = [0, 1, 2].map((i) => raw[3 * c + i] - raw[3 * a + i]);
    area += 0.5 * Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]);
  }
  assert.ok(Math.abs(area - 3) < 1e-6);
  assert.ok(Math.abs(cloth.totalMass - 0.37 * area) / (0.37 * area) < 1e-9, `${cloth.totalMass}`);
  const t = cloth.topology;
  for (let p = 0; p < t.particleCount; p++) {
    let adjacent = 0;
    for (let k = 0; k < t.triangles.length / 3; k++) if (t.triangles.subarray(3 * k, 3 * k + 3).includes(p)) adjacent += t.triangleAreas[k] / 3;
    assert.ok(Math.abs(cloth.masses[p] - 0.37 * adjacent) <= 1e-12 * 0.37 * adjacent, `particle ${p}`);
    assert.equal(cloth.set.masses[p], Math.fround(cloth.masses[p]), 'the set holds the f32 of it');
  }
  let f32 = 0;
  for (const m of cloth.set.masses) f32 += m;
  assert.ok(Math.abs(f32 - 0.37 * area) / (0.37 * area) < 1e-6, `the f32 masses sum to within rounding: ${f32}`);
  // A fixed mass a vertex
  const fixed = w.addCloth(g, { massPerVertex: 0.02 })!;
  assert.ok(fixed.masses.every((m) => m === 0.02));
  // Painted mass: a named attribute scales each particle's mass (the mean over its render vertices)
  const heavy = new THREE.PlaneGeometry(1, 1, 4, 4);
  heavy.setAttribute('mass', new THREE.Float32BufferAttribute(Float32Array.from({ length: 25 }, (_, v) => (v === 12 ? 4 : 1)), 1));
  const plain = w.addCloth(new THREE.PlaneGeometry(1, 1, 4, 4), {})!;
  const painted = w.addCloth(heavy, { paint: { mass: 'mass' } })!;
  assert.equal(painted.masses[12], 4 * plain.masses[12]);
  assert.equal(painted.masses[11], plain.masses[11]);
  // A seam vertex takes the mean of its render vertices' paint
  const cylinder = new THREE.CylinderGeometry(0.5, 0.5, 1, 8, 2, true);
  const values = Float32Array.from({ length: 27 }, (_, v) => (v === 8 ? 3 : 1)); // the first row's seam copy
  const seam = w.addCloth(cylinder, { paint: { mass: values } })!;
  const unpainted = w.addCloth(new THREE.CylinderGeometry(0.5, 0.5, 1, 8, 2, true), {})!;
  assert.ok(Math.abs(seam.masses[0] / unpainted.masses[0] - 2) < 1e-12, '(1 + 3) / 2');
  assert.equal(seam.totalMass > unpainted.totalMass, true);
  w.destroy();
});

test('addCloth: validated before a slot is taken, with errors that name the option, the vertex or the attribute', async () => {
  const w = await world(1000);
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  const slots = () => w.particleSets.length;
  const refuses = (options: object, message: RegExp, geometry: THREE.BufferGeometry = g) => {
    assert.throws(() => w.addCloth(geometry, options), message);
    assert.equal(slots(), 0, `nothing made for ${JSON.stringify(options)}`);
  };
  refuses({ strainLimit: -0.02 }, /strainLimit is a finite fraction of at least 0/); // available since the D3-2 follow-up (tests/cloth-strain-limit.test.ts)
  refuses({ damping: -1 }, /damping is a finite time of at least 0 s/); // available since D3-6 (tests/rayleigh-damping.test.ts)
  refuses({ selfCollision: 1 }, /selfCollision is true or false/); // available since D3-7 (tests/self-collision.test.ts)
  refuses({ aero: 1 }, /aero is true, false or \{ drag\? \}/); // available since D3-5 (tests/aero.test.ts)
  refuses({ wobble: 1 }, /unknown option 'wobble'/);
  refuses({ stretch: 0 }, /stretch is 'hard' or/);
  refuses({ stretch: -5 }, /stretch is 'hard' or/);
  refuses({ bend: -1 }, /bend is a finite stiffness of at least 0/);
  refuses({ density: 0 }, /density is a finite mass per area above 0/);
  refuses({ density: 1, massPerVertex: 1 }, /density or massPerVertex, not both/);
  refuses({ thickness: 0 }, /thickness is 'auto' or/);
  refuses({ thickness: 'thick' }, /thickness is 'auto' or/);
  refuses({ weld: -1 }, /weld is a finite tolerance/);
  refuses({ matrix: [1, 2, 3] }, /matrix is a Matrix4 or 16 numbers/);
  refuses({ matrix: new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, NaN) }, /matrix holds finite numbers/);
  refuses({ paint: { stiffness: 'nope' } }, /paint\.stiffness names the geometry attribute 'nope', which it does not have/);
  refuses({ paint: { stiffness: [1, 2, 3] } }, /paint\.stiffness is an attribute name or one number per vertex \(16\)/);
  refuses({ paint: { stiffness: Array(16).fill(-1) } }, /paint\.stiffness at vertex 0 is -1: finite, at least 0/);
  refuses({ paint: { pin: Array(16).fill(1.5) } }, /paint\.pin at vertex 0 is 1\.5: finite, at least 0 and at most 1/);
  refuses({ paint: { mass: Array(16).fill(0) } }, /paint\.mass at vertex 0 is 0: finite, above 0/);
  refuses({ paint: { mass: Array(16).fill(NaN) } }, /paint\.mass at vertex 0 is NaN/);
  refuses({ pins: [99] }, /pins\[0\] is 99, not one of the 16 vertices/);
  refuses({ pins: [1.5] }, /pins\[0\] is 1\.5/);
  refuses({ followStiffness: 0 }, /followStiffness is a finite stiffness above 0/);
  refuses({ stiffnessLevels: 0 }, /stiffnessLevels is a whole number/);
  refuses({ massPerVertex: 1e-60 }, /has mass 1e-60 kg, which is not above 0 as f32/);
  refuses({ skin: { binding: {}, mesh: {} } }, /skin\.binding must be a live binding/);
  const vector = new THREE.PlaneGeometry(1, 1, 3, 3);
  vector.setAttribute('paint', new THREE.Float32BufferAttribute(new Float32Array(48), 3));
  refuses({ paint: { stiffness: 'paint' } }, /attribute 'paint' has 3 components/, vector);
  const short = new THREE.PlaneGeometry(1, 1, 3, 3);
  short.setAttribute('paint', new THREE.Float32BufferAttribute(new Float32Array(10), 1));
  refuses({ paint: { stiffness: 'paint' } }, /attribute 'paint' has 10 values for 16 vertices/, short);
  assert.throws(() => w.addCloth(null as never), /geometry is a Three.js BufferGeometry/);
  assert.throws(() => w.addCloth(new THREE.BufferGeometry()), /no position attribute/);
  const empty = new THREE.BufferGeometry();
  empty.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0], 3));
  assert.throws(() => w.addCloth(empty), /no triangles/);
  // A World without a particle region says so; destroyed worlds refuse
  const bare = await World.create({ device: fakeDevice(), maxBodies: 4 });
  assert.throws(() => bare.addCloth(g), /no particle region/);
  bare.destroy();
  // Null, with nothing made, when the particle region is full
  const small = await world(10);
  assert.equal(small.addCloth(g), null);
  assert.equal(small.particleSets.length, 0);
  small.destroy();
  w.destroy();
  assert.throws(() => w.addCloth(g), /destroyed/i);
});

test('addCloth: the cloth\'s set, edge and cross-spring constraints, radius, friction and handle', async () => {
  const w = await world();
  const g = new THREE.PlaneGeometry(1, 1, 4, 4);
  const cloth = w.addCloth(g, { stretch: 3e3, bend: 200, density: 0.5, friction: 0.7 })!;
  const t = cloth.topology;
  assert.equal(cloth.set.count, 25);
  assert.equal(cloth.set.friction, 0.7);
  assert.ok(Math.abs(cloth.radius - 0.125) < 1e-12, "'auto' thickness: half the median edge (0.25, the diagonals 0.354 are above it)");
  assert.deepEqual(cloth.groups.map((x) => [x.kind, x.constraints.stiffness, x.constraints.count, x.scale]), [['stretch', 3e3, t.edges.length / 2, 1], ['bend', 200, t.bendPairs.length / 2, 1]]);
  assert.equal(cloth.constraints.length, 2);
  assert.equal(cloth.alive, true);
  // Rests are the edges' and cross pairs' distances in the set's f32 positions
  const p = cloth.set.positions;
  const stretch = cloth.groups[0].constraints;
  for (let e = 0; e < stretch.count; e++) {
    const [a, b] = [t.edges[2 * e], t.edges[2 * e + 1]];
    assert.equal(stretch.rest[e], Math.fround(Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2])));
  }
  assert.deepEqual(w.particleSets, [cloth.set]);
  // Hard stretch, thickness given, a matrix applied (scale 2 and a lift), bend omitted
  const m = new THREE.Matrix4().makeScale(2, 2, 2).setPosition(0, 5, 0);
  const placed = w.addCloth(g, { stretch: 'hard', thickness: 0.01, matrix: m })!;
  assert.equal(placed.radius, 0.01);
  assert.equal(placed.constraints.length, 1);
  assert.equal(placed.constraints[0].stiffness, 'hard');
  assert.deepEqual([...placed.set.positions.subarray(0, 3)], [-1, 6, 0]);
  assert.ok(Math.abs(placed.topology.totalArea - 4) < 1e-12);
  // The same matrix as 16 numbers
  const same = w.addCloth(g, { matrix: m.elements as unknown as number[] })!;
  assert.deepEqual(same.set.positions, placed.set.positions);
  cloth.setEnabled(false);
  assert.equal(cloth.groups[0].constraints.enabled, false);
  cloth.remove();
  assert.equal(cloth.alive, false);
  assert.equal(cloth.groups[0].constraints.holding, false, 'the set takes its constraints with it');
  assert.equal(w.particleSets.length, 2);
  w.destroy();
});

test('addCloth: painted stiffness scales the constraints (an element takes its ends\' mean), zero leaves an element out, and many values round to levels', async () => {
  const w = await world();
  const g = new THREE.PlaneGeometry(1, 1, 4, 1);
  // Two rows of five: the left two columns soft (0.5), the right stiff (2), the middle 1, a dead vertex 0 at the far right bottom
  const scale = [0.5, 0.5, 1, 2, 2, 0.5, 0.5, 1, 2, 0];
  const cloth = w.addCloth(g, { stretch: 1000, paint: { stiffness: scale } })!;
  const t = cloth.topology;
  const mean = (e: number) => 0.5 * (scale[t.edges[2 * e]] + scale[t.edges[2 * e + 1]]);
  const expected = new Map<number, number>();
  for (let e = 0; e < t.edges.length / 2; e++) if (mean(e) > 0) expected.set(Math.fround(mean(e)), (expected.get(Math.fround(mean(e))) ?? 0) + 1);
  assert.equal(cloth.groups.length, expected.size);
  for (const grp of cloth.groups) {
    assert.equal(grp.constraints.stiffness, 1000 * grp.scale);
    assert.equal(grp.constraints.count, expected.get(grp.scale));
    for (const e of grp.elements) assert.equal(Math.fround(mean(e)), grp.scale);
  }
  // Edges with a dead end (scale 0) have mean 0.5·other, not zero: dead means both ends
  const dead = w.addCloth(new THREE.PlaneGeometry(1, 1, 4, 1), { paint: { stiffness: [1, 1, 0, 0, 0, 1, 1, 0, 0, 0] } })!;
  const dt = dead.topology;
  const none = [...Array(dt.edges.length / 2).keys()].filter((e) => dt.edges[2 * e] % 5 >= 2 && dt.edges[2 * e + 1] % 5 >= 2);
  const made = dead.groups.reduce((n, grp) => n + grp.constraints.count, 0);
  assert.equal(made, dt.edges.length / 2 - none.length, 'edges between two zero-scale vertices are left out');
  assert.ok(none.length > 0);
  // Painted hard cloth: one hard group of the elements with a positive scale
  const hard = w.addCloth(new THREE.PlaneGeometry(1, 1, 4, 1), { stretch: 'hard', paint: { stiffness: [1, 1, 0, 0, 0, 1, 1, 0, 0, 0] } })!;
  assert.equal(hard.groups.length, 1);
  assert.equal(hard.groups[0].constraints.stiffness, 'hard');
  assert.equal(hard.groups[0].constraints.count, made);
  // 200 distinct values round to 16 levels, a factor of at most (hi/lo)^(1/30) from the value
  const ramp = new THREE.PlaneGeometry(1, 1, 20, 5);
  const values = Float32Array.from({ length: 21 * 6 }, (_, v) => 0.1 * Math.exp((v / 125) * Math.log(100)));
  const rounded = w.addCloth(ramp, { stretch: 1000, paint: { stiffness: values } })!;
  assert.ok(rounded.groups.length <= 16 && rounded.groups.length > 4, `${rounded.groups.length} groups`);
  const rt = rounded.topology;
  let worst = 1;
  for (const grp of rounded.groups) for (const e of grp.elements) {
    const exact = 0.5 * (values[rt.edges[2 * e]] + values[rt.edges[2 * e + 1]]);
    worst = Math.max(worst, grp.scale / exact, exact / grp.scale);
  }
  assert.ok(worst < Math.exp(Math.log(1000) / 15 / 2) * 1.0001, `rounding factor ${worst}`);
  assert.equal(rounded.groups.reduce((n, grp) => n + grp.constraints.count, 0), rt.edges.length / 2, 'every element is in a group');
  // One level asks for one group
  const one = w.addCloth(ramp, { stretch: 1000, stiffnessLevels: 1, paint: { stiffness: values } })!;
  assert.equal(one.groups.length, 1);
  // A named geometry attribute
  const named = new THREE.PlaneGeometry(1, 1, 4, 1);
  named.setAttribute('stiff', new THREE.Float32BufferAttribute(Float32Array.from(scale), 1));
  const byName = w.addCloth(named, { stretch: 1000, paint: { stiffness: 'stiff' } })!;
  assert.deepEqual(byName.groups.map((x) => [x.scale, x.constraints.count]), cloth.groups.map((x) => [x.scale, x.constraints.count]));
  w.destroy();
});

test('addCloth: pin weights pin vertices (1) or soft-follow them (between), by index or by paint, through a seam', async () => {
  const w = await world();
  const g = new THREE.PlaneGeometry(1, 1, 4, 4);
  const pinned = w.addCloth(g, { pins: [0, 1, 2, 3, 4] })!;
  for (let p = 0; p < 25; p++) assert.equal(pinned.set.isPinned(p), p < 5);
  assert.equal(pinned.attachments.length, 0);
  assert.equal(pinned.set.masses[0] > 0, true, 'a pin keeps its mass for unpin');
  // Weights: 1 pins, 0.25 and 0.5 follow at weight × followStiffness (ramped), 0 is free
  const weights = Float32Array.from({ length: 25 }, (_, v) => (v === 0 ? 1 : v === 1 ? 0.25 : v === 2 ? 0.5 : v === 3 ? 0.25 : 0));
  const painted = w.addCloth(g, { paint: { pin: weights }, followStiffness: 4000 })!;
  assert.equal(painted.set.isPinned(0), true);
  assert.equal(painted.set.isPinned(1), false);
  // One attachment each (a world point per particle), at weight × followStiffness
  assert.deepEqual(painted.attachments.map((a) => [[...a.indices], a.stiffness]).sort((a, b) => (a[1] as number) - (b[1] as number) || (a[0] as number[])[0] - (b[0] as number[])[0]), [[[1], 1000], [[3], 1000], [[2], 2000]]);
  assert.ok(painted.attachments.every((a) => a.to === null && a.holding));
  // The pin list and paint combine (the pin list is weight 1)
  const both = w.addCloth(g, { paint: { pin: weights }, pins: [24] })!;
  assert.deepEqual([0, 24].map((p) => both.set.isPinned(p)), [true, true]);
  // The default follow is the stretch stiffness
  const stretchy = w.addCloth(g, { stretch: 777, paint: { pin: weights } })!;
  assert.deepEqual(stretchy.attachments.map((a) => a.stiffness).sort((x, y) => (x as number) - (y as number)), [Math.fround(0.25 * 777), Math.fround(0.25 * 777), Math.fround(0.5 * 777)]);
  // A seam: pinning either render vertex of a welded pair pins the particle (the largest weight)
  const cylinder = new THREE.CylinderGeometry(0.5, 0.5, 1, 8, 2, true);
  const seam = w.addCloth(cylinder, { pins: [8] })!;
  assert.equal(seam.set.isPinned(seam.renderToParticle[8]), true);
  assert.equal(seam.set.isPinned(0), true, 'vertex 8 is vertex 0\'s duplicate');
  assert.equal([...Array(seam.set.count).keys()].filter((p) => seam.set.isPinned(p)).length, 1);
  // A vertex in no kept triangle cannot be pinned
  const lonely = new THREE.BufferGeometry();
  lonely.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0, 5, 5, 5], 3));
  lonely.setIndex([0, 1, 2]);
  assert.throws(() => w.addCloth(lonely, { pins: [3] }), /pins\[0\] is vertex 3, which is in no kept triangle/);
  assert.equal(w.addCloth(lonely)!.renderToParticle[3], -1);
  w.destroy();
});

test('addCloth: removing a cloth frees its slots and its constraints; a failure while building leaves nothing', async () => {
  const w = await world(60);
  const g = new THREE.PlaneGeometry(1, 1, 4, 4);
  const a = w.addCloth(g)!;
  const b = w.addCloth(g)!;
  assert.equal(w.addCloth(g), null, 'a third of 25 does not fit 60');
  a.remove();
  const c = w.addCloth(g)!;
  assert.equal(c.set.offset, 0, 'the freed run is reused');
  assert.ok(b.alive && c.alive);
  // A failure after the set was taken (a skin whose geometry lacks skin attributes) takes the set back
  const before = w.particleSets.length;
  const skinless = new THREE.PlaneGeometry(1, 1, 2, 2);
  const fakeBinding = { world: w, alive: true, pin() { throw new Error('boom'); }, attach() { throw new Error('boom'); } };
  const mesh = { geometry: skinless };
  assert.throws(() => w.addCloth(skinless, { pins: [0], skin: { binding: fakeBinding as never, mesh: mesh as never } }), /boom/);
  assert.equal(w.particleSets.length, before, 'rolled back');
  assert.equal(w.addCloth(new THREE.PlaneGeometry(1, 1, 2, 2), { pins: [0] }) !== null, true, 'and its slots are free');
  w.destroy();
});

test('Cloth.repaint replaces the constraints at the new stiffnesses, checked first, keeping them disabled if they were', async () => {
  const w = await world();
  const g = new THREE.PlaneGeometry(1, 1, 4, 4);
  const cloth = w.addCloth(g, { stretch: 1000, bend: 50 })!;
  const before = cloth.groups;
  assert.deepEqual(before.map((x) => x.constraints.stiffness), [1000, 50]);
  const values = Float32Array.from({ length: 25 }, (_, v) => (v < 10 ? 2 : 1));
  cloth.repaint({ stiffness: values });
  assert.ok(before.every((x) => !x.constraints.holding), 'the old constraints are gone');
  assert.ok(cloth.groups.every((x) => x.constraints.holding));
  assert.deepEqual([...new Set(cloth.groups.filter((x) => x.kind === 'stretch').map((x) => x.constraints.stiffness))].sort((a, b) => (a as number) - (b as number)), [1000, 1500, 2000]);
  const t = cloth.topology;
  for (const grp of cloth.groups) if (grp.kind === 'stretch') for (const e of grp.elements) assert.equal(grp.constraints.stiffness, 1000 * 0.5 * (values[t.edges[2 * e]] + values[t.edges[2 * e + 1]]));
  assert.equal(cloth.groups.reduce((n, x) => n + (x.kind === 'stretch' ? x.constraints.count : 0), 0), t.edges.length / 2);
  // Checked before anything changes
  const same = cloth.groups;
  assert.throws(() => cloth.repaint({ stiffness: [1, 2] }), /paint\.stiffness is an attribute name or one number per vertex \(25\)/);
  assert.throws(() => cloth.repaint({ stiffness: -1 as never }), /attribute name or one number per vertex/);
  assert.throws(() => cloth.repaint({ pin: [] } as never), /paint is \{ stiffness \}/);
  assert.equal(cloth.groups, same);
  assert.ok(same.every((x) => x.constraints.holding));
  // A named attribute, and a cloth disabled stays disabled
  g.setAttribute('soft', new THREE.Float32BufferAttribute(new Float32Array(25).fill(0.5), 1));
  cloth.setEnabled(false);
  cloth.repaint({ stiffness: 'soft' });
  assert.deepEqual(cloth.groups.map((x) => [x.constraints.stiffness, x.constraints.enabled]), [[500, false], [25, false]]);
  cloth.remove();
  assert.throws(() => cloth.repaint({ stiffness: 'soft' }), /cloth was removed/);
  w.destroy();
});

test('the public entry exports Cloth and ClothMesh', async () => {
  const lib = await import('../src/lib/index.ts');
  assert.equal(typeof lib.Cloth, 'function');
  assert.equal(typeof lib.ClothMesh, 'function');
});
