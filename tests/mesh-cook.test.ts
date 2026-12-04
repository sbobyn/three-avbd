// cookTriangleMesh (src/queries/mesh-cook.ts, docs/WORLD_COLLIDERS_DESIGN.md §1.1 and §1.4, STE-3343 WC-2):
// weld, clean, adjacency, active edges and vertices, and the BVH, on CPU only.
//   - the named cases: a cube (every geometric edge active), a flat grid (boundary only), a concave L
//     (its re-entrant crease inactive), plus creases at either side of the threshold;
//   - the active-edge verdicts against an independent formulation (opposite-vertex plane test) on a
//     rough sphere with convex and concave creases;
//   - the BVH: structure, outward bounds, and traversal against a linear scan for random boxes and rays.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  cookTriangleMesh, MAX_MESH_TRIANGLES, meshBoxCandidates, meshRayCandidates, meshRayClosest, outwardDown, outwardUp, rayTouchesBox, rayTriangle, triangleBounds,
  TRI_ACTIVE_VERTEX_0, TRI_DOUBLE_SIDED, type CookedMesh,
} from '../src/queries/mesh-cook.ts';

/** Deterministic pseudo-random numbers in [0, 1). */
function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32);
}

type Mesh = { positions: number[]; indices?: number[] };

/** A cube of side 2 about (cx, cy, cz), outward-facing counter-clockwise triangles on 8 shared vertices. */
function cube(cx = 0, cy = 0, cz = 0): Required<Mesh> {
  const positions: number[] = [];
  for (let i = 0; i < 8; i++) positions.push(cx + (i & 1 ? 1 : -1), cy + (i & 2 ? 1 : -1), cz + (i & 4 ? 1 : -1));
  // Faces as quads of vertex bits, counter-clockwise seen from outside
  const quads = [[1, 3, 7, 5], [0, 4, 6, 2], [2, 6, 7, 3], [0, 1, 5, 4], [4, 5, 7, 6], [0, 2, 3, 1]];
  const indices: number[] = [];
  for (const [a, b, c, d] of quads) indices.push(a, b, c, a, c, d);
  return { positions, indices };
}

/** A grid of n × n cells in the xz plane, y = height(x, z), upward-facing. */
function grid(n: number, height: (x: number, z: number) => number = () => 0): Required<Mesh> {
  const positions: number[] = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) positions.push(i, height(i, j), j);
  const indices: number[] = [];
  const v = n + 1;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * v + i, b = a + 1, c = a + v, d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }
  return { positions, indices };
}

/** The mesh's vertex at input-frame position p, or -1. */
function vertexAt(mesh: CookedMesh, p: readonly number[]): number {
  for (let v = 0; v < mesh.vertexCount; v++) {
    if ([0, 1, 2].every((k) => Math.abs(mesh.vertices[4 * v + k] + mesh.center[k] - p[k]) < 1e-5)) return v;
  }
  return -1;
}

/** Whether the cooked edge between the vertices at p and q is active; throws if no triangle has it. */
function edgeActive(mesh: CookedMesh, p: readonly number[], q: readonly number[]): boolean {
  const a = vertexAt(mesh, p), b = vertexAt(mesh, q);
  assert.ok(a >= 0 && b >= 0, `vertices at ${p} and ${q}`);
  const flags: boolean[] = [];
  for (let t = 0; t < mesh.triangleCount; t++) {
    for (let k = 0; k < 3; k++) {
      const x = mesh.triangles[4 * t + k], y = mesh.triangles[4 * t + (k + 1) % 3];
      if ((x === a && y === b) || (x === b && y === a)) flags.push(((mesh.triangles[4 * t + 3] >> k) & 1) === 1);
    }
  }
  assert.ok(flags.length >= 1, `an edge between ${p} and ${q}`);
  assert.ok(flags.every((f) => f === flags[0]), 'both sides of an edge agree');
  return flags[0];
}

// --- Cleaning --------------------------------------------------------------------------------------

test('a cube: its twelve edges and eight vertices are active, the six diagonals of its faces are not', () => {
  const m = cookTriangleMesh(cube());
  const r = m.report;
  assert.deepEqual([r.inputTriangles, r.triangles, r.welded, r.degenerate, r.duplicate, r.vertices], [12, 12, 0, 0, 0, 8]);
  assert.deepEqual([r.edges, r.boundaryEdges, r.nonManifoldEdges, r.inconsistentEdges], [18, 0, 0, 0]);
  // The 12 geometric edges (convex, 90 degrees); the diagonals lie in a face's plane
  assert.equal(r.activeEdges, 12);
  assert.equal(r.activeVertices, 8);
  for (let a = 0; a < 8; a++) {
    for (let b = a + 1; b < 8; b++) {
      const bits = (a ^ b);
      if (bits !== 1 && bits !== 2 && bits !== 4) continue;
      const p = [a & 1 ? 1 : -1, a & 2 ? 1 : -1, a & 4 ? 1 : -1], q = [b & 1 ? 1 : -1, b & 2 ? 1 : -1, b & 4 ? 1 : -1];
      assert.equal(edgeActive(m, p, q), true, `cube edge ${p} - ${q}`);
    }
  }
  // Every triangle: vertex bits all set
  for (let t = 0; t < 12; t++) assert.equal((m.triangles[4 * t + 3] >> 3) & 7, 7);
  // Local frame: centred on the box
  assert.deepEqual([...m.center], [0, 0, 0]);
  assert.ok(m.boxMin.every((x) => x < -1) && m.boxMax.every((x) => x > 1), 'the box holds the vertices, with margin outward');
});

test('a tetrahedron and an octahedron: every edge is active', () => {
  const tet = cookTriangleMesh({ positions: [1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1], indices: [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] });
  assert.deepEqual([tet.report.edges, tet.report.activeEdges, tet.report.activeVertices], [6, 6, 4]);
  const oct = cookTriangleMesh({
    positions: [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1],
    indices: [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5],
  });
  assert.deepEqual([oct.report.edges, oct.report.activeEdges, oct.report.activeVertices], [12, 12, 6]);
});

test('a flat grid: only the boundary is active, interior vertices are not', () => {
  const n = 8;
  const m = cookTriangleMesh(grid(n));
  const r = m.report;
  assert.equal(r.triangles, 2 * n * n);
  assert.equal(r.vertices, (n + 1) ** 2);
  assert.equal(r.edges, (n + 1) ** 2 + 2 * n * n - 1, 'Euler: V - E + F = 1 for a disc');
  assert.equal(r.boundaryEdges, 4 * n);
  assert.equal(r.activeEdges, 4 * n, 'the boundary and nothing else');
  assert.equal(r.activeVertices, 4 * n);
  // The edge flags say the same thing triangle by triangle: an edge is active iff it is on the rim
  const rim = (v: number) => {
    const x = m.vertices[4 * v] + m.center[0], z = m.vertices[4 * v + 2] + m.center[2];
    return x === 0 || x === n || z === 0 || z === n;
  };
  let activeBits = 0;
  for (let t = 0; t < m.triangleCount; t++) {
    const f = m.triangles[4 * t + 3];
    for (let k = 0; k < 3; k++) {
      const a = m.triangles[4 * t + k], b = m.triangles[4 * t + (k + 1) % 3];
      const onBoundary = rim(a) && rim(b) && (
        (m.vertices[4 * a] === m.vertices[4 * b] && (m.vertices[4 * a] + m.center[0] === 0 || m.vertices[4 * a] + m.center[0] === n))
        || (m.vertices[4 * a + 2] === m.vertices[4 * b + 2] && (m.vertices[4 * a + 2] + m.center[2] === 0 || m.vertices[4 * a + 2] + m.center[2] === n)));
      assert.equal(((f >> k) & 1) === 1, onBoundary, `triangle ${t} edge ${k}`);
      activeBits += (f >> k) & 1;
      assert.equal(((f >> (3 + k)) & 1) === 1, rim(m.triangles[4 * t + k]), `triangle ${t} vertex ${k}`);
    }
  }
  assert.equal(activeBits, 4 * n, 'each boundary edge has one triangle');
});

test('gentle relief stays inactive; creases are judged by convexity and the threshold', () => {
  // A 1-in-100 slope with a twist: well under 5 degrees everywhere
  const gentle = cookTriangleMesh(grid(10, (x, z) => 0.01 * x * z / 10));
  assert.equal(gentle.report.activeEdges, gentle.report.boundaryEdges);
  // A fold along x = 4, normals pointing up: a ridge (convex) or a valley (concave), by angle
  const fold = (degrees: number, ridge: boolean) => {
    const slope = Math.tan((degrees / 2) * Math.PI / 180);
    return cookTriangleMesh(grid(8, (x) => (ridge ? -1 : 1) * Math.abs(x - 4) * slope));
  };
  const crease = (m: CookedMesh) => edgeActive(m, [4, 0, 3], [4, 0, 4]);
  // (heights at the crease are 0 in every variant)
  assert.equal(crease(fold(10, true)), true, 'a 10 degree ridge is active');
  assert.equal(crease(fold(3, true)), false, 'a 3 degree ridge is below the 5 degree threshold');
  assert.equal(crease(fold(10, false)), false, 'a 10 degree valley is concave');
  assert.equal(crease(fold(120, false)), false, 'a deep valley is concave however sharp');
  assert.equal(crease(fold(120, true)), true);
  // The threshold is an option, in degrees
  const ridge10 = (edgeAngle: number) => cookTriangleMesh(grid(8, (x) => -Math.abs(x - 4) * Math.tan(5 * Math.PI / 180)), { edgeAngle });
  assert.equal(crease(ridge10(8)), true, 'a 10 degree ridge over an 8 degree threshold');
  assert.equal(crease(ridge10(12)), false, 'and under a 12 degree one');
});

/** The profile of a solid L, extruded along z from 0 to 1: (0,0) (2,0) (2,1) (1,1) (1,2) (0,2), the re-entrant corner at (1,1). */
function lPrism(): Required<Mesh> {
  const profile = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]];
  const positions: number[] = [];
  for (const z of [0, 1]) for (const [x, y] of profile) positions.push(x, y, z); // bottom 0..5, top 6..11
  const indices: number[] = [];
  for (let i = 0; i < 6; i++) {
    const j = (i + 1) % 6;
    indices.push(i, j, 6 + j, i, 6 + j, 6 + i); // outward side faces
  }
  const fan = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
  for (const [a, b, c] of fan) indices.push(a, c, b); // the bottom cap faces -z
  for (const [a, b, c] of fan) indices.push(6 + a, 6 + b, 6 + c); // the top cap faces +z
  return { positions, indices };
}

test('a concave L: its re-entrant crease is inactive and every convex edge is active', () => {
  const m = cookTriangleMesh(lPrism());
  const r = m.report;
  assert.deepEqual([r.triangles, r.vertices, r.edges, r.boundaryEdges], [20, 12, 30, 0]);
  // 12 cap rims + 5 convex vertical edges; the concave vertical edge, 6 side diagonals and 6 cap diagonals are not
  assert.equal(r.activeEdges, 17);
  assert.equal(edgeActive(m, [1, 1, 0], [1, 1, 1]), false, 'the crease where the two arms meet (concave, 90 degrees)');
  for (const [x, y] of [[0, 0], [2, 0], [2, 1], [1, 2], [0, 2]]) assert.equal(edgeActive(m, [x, y, 0], [x, y, 1]), true, `convex vertical edge at ${x},${y}`);
  assert.equal(edgeActive(m, [1, 1, 0], [2, 1, 0]), true, 'a cap rim next to the concave corner');
  assert.equal(edgeActive(m, [0, 0, 0], [2, 1, 0]), false, 'a cap diagonal');
  // Every vertex, the re-entrant corner's included, has a cap rim and so is active
  assert.equal(r.activeVertices, 12);
});

test('a concave corner of two open planes (a room corner) has an inactive crease, and its rim is active', () => {
  // Floor y = 0 (x 0..2) and wall x = 0 (y 0..2), both z 0..1 and facing into the room: vertices 0 (0,0,0),
  // 1 (2,0,0), 2 (2,0,1), 3 (0,0,1), 4 (0,2,0), 5 (0,2,1)
  const positions = [0, 0, 0, 2, 0, 0, 2, 0, 1, 0, 0, 1, 0, 2, 0, 0, 2, 1];
  const indices = [0, 3, 2, 0, 2, 1, /* floor, facing +y */ 0, 4, 5, 0, 5, 3 /* wall, facing +x */];
  const m = cookTriangleMesh({ positions, indices });
  assert.equal(m.report.boundaryEdges, 6);
  assert.equal(edgeActive(m, [0, 0, 0], [0, 0, 1]), false, 'the room corner is concave');
  assert.equal(edgeActive(m, [0, 0, 1], [0, 2, 1]), true, 'a rim');
  // The same corner seen from outside (both flipped) is convex, and active
  const outside = cookTriangleMesh({ positions, indices: [0, 2, 3, 0, 1, 2, 0, 5, 4, 0, 3, 5] });
  assert.equal(edgeActive(outside, [0, 0, 0], [0, 0, 1]), true, 'the same crease from the other side is convex');
});

test('a thin plate (two coincident, opposite triangles) has every edge active: a fold of 180 degrees is a knife edge', () => {
  const rnd = random(77);
  for (let k = 0; k < 12; k++) {
    const p = Array.from({ length: 9 }, () => rnd() * 4 - 2);
    const plate = cookTriangleMesh({ positions: p, indices: [0, 1, 2, 0, 2, 1] }, { weld: 0 });
    assert.deepEqual([plate.report.triangles, plate.report.edges, plate.report.boundaryEdges, plate.report.activeEdges], [2, 3, 0, 3], `plate ${k}`);
  }
});

// --- Welding and cleaning ----------------------------------------------------------------------------

test('welding: a soup of 36 vertices is the same cube; nearby positions weld within the tolerance only', () => {
  const c = cube();
  const soup: number[] = [];
  for (const i of c.indices) soup.push(c.positions[3 * i], c.positions[3 * i + 1], c.positions[3 * i + 2]);
  const welded = cookTriangleMesh({ positions: soup });
  assert.deepEqual([welded.report.inputTriangles, welded.report.triangles, welded.report.welded, welded.report.vertices, welded.report.activeEdges], [12, 12, 28, 8, 12]);
  // The same, bit for bit, as the indexed cube (vertex order is by first use in leaf order, and so is the same too)
  const indexed = cookTriangleMesh(c);
  assert.deepEqual([...welded.triangles], [...indexed.triangles]);
  assert.deepEqual([...welded.vertices], [...indexed.vertices]);
  // Jitter every soup vertex by up to 1e-7 of the diagonal: welded at the default 1e-5, not at 0
  const rnd = random(3);
  const jitter = soup.map((x) => x + (rnd() - 0.5) * 2e-7);
  assert.equal(cookTriangleMesh({ positions: jitter }).report.vertices, 8);
  const exact = cookTriangleMesh({ positions: jitter }, { weld: 0 });
  assert.equal(exact.report.vertices, 36, 'no tolerance welds nothing that differs');
  assert.ok(exact.report.boundaryEdges > 0, 'and leaves the seams open');
  // A tolerance wide enough to weld the whole cube's corners together drops everything (a point)
  assert.throws(() => cookTriangleMesh(c, { weld: 2 }), /no triangles are left/);
  // Equal positions weld with weld = 0
  assert.equal(cookTriangleMesh({ positions: soup }, { weld: 0 }).report.vertices, 8);
});

test('degenerate and duplicate triangles are dropped and counted; the survivors keep their source index', () => {
  const c = cube();
  const positions = [...c.positions, 5, 5, 5, 6, 6, 6, 7, 7, 7, 1, 1, 1.0000000001];
  const indices = [...c.indices];
  indices.push(0, 0, 1); // a repeated corner
  indices.push(8, 9, 10); // collinear: zero area
  indices.push(c.indices[0], c.indices[1], c.indices[2]); // an exact duplicate of triangle 0
  indices.push(c.indices[4], c.indices[5], c.indices[3]); // triangle 1 rotated: still a duplicate
  indices.push(c.indices[0], c.indices[2], c.indices[1]); // triangle 0 reversed: kept, it is a different face
  indices.push(0, 3, 11); // vertex 11 welds onto vertex 7 (it is within the tolerance): a real, new triangle
  const m = cookTriangleMesh({ positions, indices });
  const r = m.report;
  assert.equal(r.inputTriangles, 18);
  assert.equal(r.degenerate, 2);
  assert.equal(r.duplicate, 2);
  assert.equal(r.triangles, 14);
  assert.deepEqual([...m.sourceTriangle].sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17]);
  assert.equal(r.nonManifoldEdges > 0, true, 'the reversed twin and the extra triangle make shared edges non-manifold');
  // Vertices only the dropped triangles used are gone
  assert.equal(m.vertexCount, 8);
});

test('unreferenced vertices are ignored, and an index-degenerate input fails cleanly', () => {
  const c = cube();
  const m = cookTriangleMesh({ positions: [...c.positions, 1e9, 1e9, 1e9], indices: c.indices });
  assert.equal(m.vertexCount, 8);
  assert.deepEqual([...m.center], [0, 0, 0], 'the stray vertex is not in the box');
  assert.throws(() => cookTriangleMesh({ positions: c.positions, indices: [0, 0, 1] }), /no triangles are left/);
});

test('input errors are thrown, naming the problem', () => {
  const c = cube();
  assert.throws(() => cookTriangleMesh({ positions: [] }), /3 numbers per vertex/);
  assert.throws(() => cookTriangleMesh({ positions: [0, 0, 0, 1] }), /3 numbers per vertex/);
  assert.throws(() => cookTriangleMesh({ positions: [0, 0, 0, 1, 0, 0] }), /whole triangles/);
  assert.throws(() => cookTriangleMesh({ positions: [...c.positions.slice(0, 5), Number.NaN, ...c.positions.slice(6)], indices: c.indices }), /not finite/);
  assert.throws(() => cookTriangleMesh({ positions: [...c.positions.slice(0, 5), Infinity, ...c.positions.slice(6)], indices: c.indices }), /not finite/);
  assert.throws(() => cookTriangleMesh({ positions: c.positions, indices: [0, 1, 8] }), /not a vertex/);
  assert.throws(() => cookTriangleMesh({ positions: c.positions, indices: [0, 1, -1] }), /not a vertex/);
  assert.throws(() => cookTriangleMesh({ positions: c.positions, indices: [0, 1, 1.5] }), /not a vertex/);
  assert.throws(() => cookTriangleMesh({ positions: c.positions, indices: [0, 1] }), /whole triangles/);
  assert.throws(() => cookTriangleMesh({ positions: c.positions, indices: [] }), /no triangles/);
  assert.throws(() => cookTriangleMesh({ positions: [1, 1, 1, 1, 1, 1, 1, 1, 1] }), /one position/);
  assert.throws(() => cookTriangleMesh(c, { weld: -1 }), /weld/);
  assert.throws(() => cookTriangleMesh(c, { weld: Number.NaN }), /weld/);
  assert.throws(() => cookTriangleMesh(c, { edgeAngle: 180 }), /edgeAngle/);
  assert.throws(() => cookTriangleMesh(c, { leafSize: 0 }), /leafSize/);
  assert.throws(() => cookTriangleMesh(c, { leafSize: 65 }), /leafSize/);
  assert.throws(() => cookTriangleMesh(c, { leafSize: 2.5 }), /leafSize/);
  assert.throws(() => cookTriangleMesh({ positions: [-1e300, 0, 0, 1e300, 0, 0, 0, 1, 0] }), /too large for f32/);
});

test('more than 2^21 triangles is refused, 2^21 is not', { timeout: 120_000 }, () => {
  // nx by nz cells of a grid: 2 nx nz triangles, spaced well above the weld tolerance
  const rect = (nx: number, nz: number): Required<Mesh> => {
    const positions = new Array<number>(3 * (nx + 1) * (nz + 1));
    for (let j = 0, k = 0; j <= nz; j++) for (let i = 0; i <= nx; i++, k += 3) { positions[k] = i; positions[k + 1] = 0; positions[k + 2] = j; }
    const indices = new Array<number>(6 * nx * nz);
    for (let j = 0, k = 0; j < nz; j++) {
      for (let i = 0; i < nx; i++, k += 6) {
        const a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1;
        indices[k] = a; indices[k + 1] = c; indices[k + 2] = b; indices[k + 3] = b; indices[k + 4] = c; indices[k + 5] = d;
      }
    }
    return { positions, indices };
  };
  assert.throws(() => cookTriangleMesh(rect(1025, 1024)), /at most 2097152/);
  const m = cookTriangleMesh(rect(1024, 1024), { leafSize: 8 });
  assert.equal(m.triangleCount, MAX_MESH_TRIANGLES);
  assert.equal(m.triangleCount, 2 ** 21);
  assert.ok(m.report.depth <= 32);
});

// --- Frame, flags and determinism ---------------------------------------------------------------------

test('the local frame: vertices relative to the box centre, rounded once; translating the input moves only the centre', () => {
  const a = cookTriangleMesh(cube());
  const b = cookTriangleMesh(cube(1000, -500, 20));
  assert.deepEqual([...b.center], [1000, -500, 20]);
  assert.deepEqual([...b.vertices], [...a.vertices]);
  assert.deepEqual([...b.triangles], [...a.triangles]);
  assert.deepEqual([...b.nodes], [...a.nodes]);
  // f32 rounding happens after the subtraction, in f64: a far-off mesh keeps its precision
  const far = cookTriangleMesh({ positions: [1e6, 1e6, 1e6, 1e6 + 0.001, 1e6, 1e6, 1e6, 1e6 + 0.001, 1e6] }, { weld: 0 });
  // (An f32 at 1e6 steps by 0.0625: subtracting after rounding would lose the 0.001 altogether)
  assert.ok(Math.abs(far.vertices[4 * vertexAt(far, [1e6 + 0.001, 1e6, 1e6])] - 0.0005) < 1e-9);
});

test('flags: the double-sided bit, the reserved material bits, and nothing past the vertex bits', () => {
  const plain = cookTriangleMesh(cube());
  const two = cookTriangleMesh(cube(), { doubleSided: true });
  assert.equal(two.doubleSided, true);
  for (let t = 0; t < 12; t++) {
    const f = plain.triangles[4 * t + 3];
    assert.equal(f & ~0x3f, 0, 'no bit past the six edge and vertex bits');
    assert.equal(two.triangles[4 * t + 3], f | TRI_DOUBLE_SIDED);
    assert.equal(two.triangles[4 * t + 3] >> 8, 0, 'material id reserved');
  }
  assert.equal(TRI_ACTIVE_VERTEX_0, 8);
});

test('the cook is deterministic, and its arrays are finite, sized and typed as the records are', () => {
  const rnd = random(11);
  const m0 = grid(20, () => rnd());
  const a = cookTriangleMesh(m0), b = cookTriangleMesh(m0);
  for (const key of ['vertices', 'triangles', 'nodes', 'nodeWords', 'sourceTriangle'] as const) {
    assert.deepEqual(new Uint8Array(a[key].buffer, a[key].byteOffset, a[key].byteLength), new Uint8Array(b[key].buffer, b[key].byteOffset, b[key].byteLength), key);
  }
  assert.equal(a.vertices.length, 4 * a.vertexCount);
  assert.equal(a.triangles.length, 4 * a.triangleCount);
  assert.equal(a.nodes.length, 8 * a.nodeCount);
  assert.equal(a.nodeWords.buffer, a.nodes.buffer, 'one buffer, two views');
  assert.ok(a.vertices.every(Number.isFinite));
  for (let n = 0; n < a.nodeCount; n++) for (const k of [0, 1, 2, 4, 5, 6]) assert.ok(Number.isFinite(a.nodes[8 * n + k]));
  // Every vertex's w is 0, and every vertex is used
  const used = new Set<number>();
  for (let t = 0; t < a.triangleCount; t++) for (let k = 0; k < 3; k++) used.add(a.triangles[4 * t + k]);
  assert.equal(used.size, a.vertexCount);
  for (let v = 0; v < a.vertexCount; v++) assert.equal(a.vertices[4 * v + 3], 0);
});

// --- Active edges against an independent formulation ----------------------------------------------------

/** A UV sphere of radius about 1 with random radial noise: creases of every sign and size. */
function roughSphere(rings: number, segments: number, noise: number, seed: number): Required<Mesh> {
  const rnd = random(seed);
  const positions: number[] = [0, 1 + noise * (rnd() - 0.5), 0];
  for (let i = 1; i < rings; i++) {
    for (let j = 0; j < segments; j++) {
      const phi = (Math.PI * i) / rings, theta = (2 * Math.PI * j) / segments;
      const r = 1 + noise * (rnd() - 0.5);
      positions.push(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
    }
  }
  positions.push(0, -1 + noise * (rnd() - 0.5), 0);
  const south = 1 + (rings - 1) * segments;
  const ring = (i: number, j: number) => 1 + (i - 1) * segments + (j % segments);
  const indices: number[] = [];
  for (let j = 0; j < segments; j++) indices.push(0, ring(1, j + 1), ring(1, j));
  for (let i = 1; i < rings - 1; i++) {
    for (let j = 0; j < segments; j++) indices.push(ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j));
  }
  for (let j = 0; j < segments; j++) indices.push(south, ring(rings - 1, j), ring(rings - 1, j + 1));
  return { positions, indices };
}

test('active edges agree with an independent opposite-vertex test on a rough closed surface', () => {
  const mesh = roughSphere(14, 22, 0.35, 5);
  const degrees = 5;
  const cooked = cookTriangleMesh(mesh, { edgeAngle: degrees });
  assert.equal(cooked.report.boundaryEdges, 0);
  assert.equal(cooked.report.nonManifoldEdges, 0);
  // Reference: for each input edge with two triangles, convex iff the other triangle's apex is below this
  // triangle's plane; active iff convex and the normals differ by more than the threshold. In input positions.
  const P = (i: number) => [mesh.positions[3 * i], mesh.positions[3 * i + 1], mesh.positions[3 * i + 2]];
  const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const crs = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a: number[]) => { const l = Math.hypot(...a); return a.map((x) => x / l); };
  const edges = new Map<string, Array<{ t: number; a: number; b: number; c: number }>>();
  for (let t = 0; t < mesh.indices.length / 3; t++) {
    const v = [mesh.indices[3 * t], mesh.indices[3 * t + 1], mesh.indices[3 * t + 2]];
    for (let k = 0; k < 3; k++) {
      const a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      (edges.get(key) ?? edges.set(key, []).get(key)!).push({ t, a, b, c });
    }
  }
  let active = 0, inactive = 0, ambiguous = 0, convex = 0, concave = 0;
  for (const [key, sides] of edges) {
    assert.equal(sides.length, 2);
    const [s1, s2] = sides;
    const n1 = unit(crs(sub(P(s1.b), P(s1.a)), sub(P(s1.c), P(s1.a))));
    const n2 = unit(crs(sub(P(s2.b), P(s2.a)), sub(P(s2.c), P(s2.a))));
    const angle = (Math.acos(Math.max(-1, Math.min(1, dot(n1, n2)))) * 180) / Math.PI;
    const isConvex = dot(n1, sub(P(s2.c), P(s1.a))) < 0;
    if (isConvex) convex++; else concave++;
    if (Math.abs(angle - degrees) < 0.01) { ambiguous++; continue; }
    const expected = isConvex && angle > degrees;
    expected ? active++ : inactive++;
    const [a, b] = key.split(',').map(Number);
    assert.equal(edgeActive(cooked, P(a), P(b)), expected, `edge ${key} (${angle.toFixed(2)} degrees, ${isConvex ? 'convex' : 'concave'})`);
  }
  assert.ok(active > 50 && inactive > 50 && convex > 50 && concave > 50, `a real mix (${active} active, ${inactive} inactive, ${convex} convex, ${concave} concave, ${ambiguous} too close to call)`);
});

// --- The BVH ---------------------------------------------------------------------------------------------

/** A bumpy terrain plus a cloud of random triangles at several scales: an awkward mix for a BVH. */
function mixedMesh(seed: number): Required<Mesh> {
  const rnd = random(seed);
  const terrain = grid(30, (x, z) => 2 * Math.sin(x * 0.4) * Math.cos(z * 0.3) + 0.2 * rnd());
  const positions = [...terrain.positions];
  const indices = [...terrain.indices];
  for (let t = 0; t < 1500; t++) {
    const base = positions.length / 3;
    const s = 0.2 + 6 * rnd() * rnd();
    const cx = 40 * rnd() - 5, cy = 10 * rnd() - 3, cz = 40 * rnd() - 5;
    for (let k = 0; k < 3; k++) positions.push(cx + s * (rnd() - 0.5), cy + s * (rnd() - 0.5), cz + s * (rnd() - 0.5));
    indices.push(base, base + 1, base + 2);
  }
  return { positions, indices };
}

test('BVH structure: a tree over every triangle once, in leaf order, bounds outward at every level', () => {
  for (const leafSize of [1, 2, 4, 8, 64]) {
    const m = cookTriangleMesh(mixedMesh(2), { leafSize });
    const T = m.triangleCount;
    const leaves = Math.ceil(T / leafSize);
    assert.equal(m.nodeCount, 2 * leaves - 1, `leafSize ${leafSize}: 2 * ceil(T / leaf) - 1 nodes`);
    assert.equal(m.report.leaves, leaves);
    assert.ok(m.report.depth <= Math.ceil(Math.log2(leaves)), `depth ${m.report.depth} for ${leaves} leaves`);
    const covered = new Uint8Array(T);
    const reached = new Uint8Array(m.nodeCount);
    const n = m.nodes, w = m.nodeWords;
    const walk = (node: number, parent: number): void => {
      assert.equal(reached[node], 0, 'each node is reached once');
      reached[node] = 1;
      const o = 8 * node;
      const count = w[o + 7];
      if (parent >= 0) {
        for (let k = 0; k < 3; k++) {
          assert.ok(n[o + k] >= n[8 * parent + k] && n[o + 4 + k] <= n[8 * parent + 4 + k], 'a child inside its parent');
        }
      }
      if (count > 0) {
        assert.ok(count <= leafSize);
        const box = new Float64Array(6);
        for (let t = w[o + 3]; t < w[o + 3] + count; t++) {
          assert.equal(covered[t], 0, `triangle ${t} in two leaves`);
          covered[t] = 1;
          triangleBounds(m, t, box);
          for (let k = 0; k < 3; k++) assert.ok(n[o + k] < box[k] && n[o + 4 + k] > box[3 + k], 'leaf bounds strictly outside every triangle in it (outward rounding)');
        }
      } else {
        const left = w[o + 3];
        assert.ok(left > node && left + 1 < m.nodeCount, 'children after their parent, adjacent');
        walk(left, node);
        walk(left + 1, node);
      }
    };
    walk(0, -1);
    assert.ok(covered.every((x) => x === 1), 'every triangle is in a leaf');
    assert.ok(reached.every((x) => x === 1), 'every node is in the tree');
    // The mesh box is the root's, and holds every vertex
    for (let v = 0; v < m.vertexCount; v++) for (let k = 0; k < 3; k++) assert.ok(m.vertices[4 * v + k] > m.boxMin[k] - 1e-30 && m.vertices[4 * v + k] < m.boxMax[k] + 1e-30);
    // Source triangles are a permutation of the kept input triangles
    assert.equal(new Set(m.sourceTriangle).size, T);
    // Vertices are numbered by first use in leaf order
    let next = 0;
    for (let t = 0; t < T; t++) for (let k = 0; k < 3; k++) { const v = m.triangles[4 * t + k]; if (v === next) next++; else assert.ok(v < next, 'first use order'); }
  }
});

test('outward rounding: f32, strictly beyond the f64 value, never denormal, never infinite', () => {
  const rnd = random(9);
  for (let i = 0; i < 20000; i++) {
    const x = (rnd() - 0.5) * 10 ** (Math.floor(rnd() * 20) - 10);
    const lo = outwardDown(x), hi = outwardUp(x);
    assert.equal(Math.fround(lo), lo);
    assert.equal(Math.fround(hi), hi);
    assert.ok(lo < x && hi > x, `${x}: ${lo} .. ${hi}`);
    assert.ok(Math.abs(lo) >= 1.17549435e-38 && Math.abs(hi) >= 1.17549435e-38, 'not subnormal');
    // Within two f32 steps of x
    assert.ok(x - lo <= 2.5 * Math.max(Math.abs(x), 1.17549435e-38) * 2 ** -23 + 1.2e-38);
    assert.ok(hi - x <= 2.5 * Math.max(Math.abs(x), 1.17549435e-38) * 2 ** -23 + 1.2e-38);
  }
  assert.ok(outwardDown(0) < 0 && outwardUp(0) > 0);
  assert.equal(outwardUp(3.4028234663852886e38), 3.4028234663852886e38, 'clamped, not Infinity');
  assert.equal(outwardDown(-3.4028234663852886e38), -3.4028234663852886e38);
  assert.ok(Number.isFinite(outwardUp(1e300)) && Number.isFinite(outwardDown(-1e300)));
  // An f32 value is moved off exactly one ulp, twice over: one for the rounding rule, as the design says
  assert.equal(outwardUp(1), 1 + 2 ** -23, 'exactly representable: one ulp out');
  assert.equal(outwardDown(1), 1 - 2 ** -24, 'one ulp below 1 is 2^-24');
});

test('BVH traversal returns exactly the triangles a linear scan does: random boxes', { timeout: 60_000 }, () => {
  const rnd = random(21);
  for (const leafSize of [1, 4, 16]) {
    const m = cookTriangleMesh(mixedMesh(leafSize), { leafSize });
    const T = m.triangleCount;
    const boxes = new Float64Array(6 * T);
    for (let t = 0; t < T; t++) triangleBounds(m, t, boxes.subarray(6 * t, 6 * t + 6));
    let nonEmpty = 0, total = 0;
    for (let q = 0; q < 1500; q++) {
      // Mostly near a triangle, sometimes anywhere in (and a little around) the mesh's box
      const near = rnd() < 0.75, at = Math.floor(rnd() * T);
      const c = [0, 1, 2].map((k) => near ? (boxes[6 * at + k] + boxes[6 * at + 3 + k]) / 2 + 2 * (rnd() - 0.5) : m.boxMin[k] + (m.boxMax[k] - m.boxMin[k]) * (rnd() * 1.4 - 0.2));
      const h = [0, 1, 2].map(() => 10 ** (rnd() * 3 - 2.5) * (rnd() < 0.2 ? 0 : 1));
      const lo = c.map((x, k) => x - h[k]), hi = c.map((x, k) => x + h[k]);
      const expect: number[] = [];
      for (let t = 0; t < T; t++) {
        const b = 6 * t;
        if (boxes[b] <= hi[0] && boxes[b + 3] >= lo[0] && boxes[b + 1] <= hi[1] && boxes[b + 4] >= lo[1] && boxes[b + 2] <= hi[2] && boxes[b + 5] >= lo[2]) expect.push(t);
      }
      assert.deepEqual(meshBoxCandidates(m, lo, hi), expect, `leaf ${leafSize}, box ${q}`);
      if (expect.length) nonEmpty++;
      total += expect.length;
    }
    assert.ok(nonEmpty > 600 && total > 2000, `a real test: ${nonEmpty} non-empty boxes, ${total} triangles found`);
    // Boxes exactly on a triangle's face, a corner point, and the whole mesh
    for (let t = 0; t < T; t += 37) {
      const b = boxes.subarray(6 * t, 6 * t + 6);
      const lo = [b[0], b[1], b[2]], hi = [b[3], b[4], b[5]];
      assert.ok(meshBoxCandidates(m, hi, hi).includes(t), 'a point at the box corner touches it');
      assert.ok(meshBoxCandidates(m, lo, lo).includes(t));
    }
    assert.equal(meshBoxCandidates(m, [-1e9, -1e9, -1e9], [1e9, 1e9, 1e9]).length, T);
    assert.equal(meshBoxCandidates(m, [1e8, 1e8, 1e8], [1e9, 1e9, 1e9]).length, 0);
  }
});

test('BVH traversal returns exactly the triangles a linear scan does: random rays, and the nearest hit', { timeout: 60_000 }, () => {
  const rnd = random(33);
  for (const leafSize of [1, 4, 16]) {
    const m = cookTriangleMesh(mixedMesh(100 + leafSize), { leafSize });
    const T = m.triangleCount;
    const boxes = new Float64Array(6 * T);
    for (let t = 0; t < T; t++) triangleBounds(m, t, boxes.subarray(6 * t, 6 * t + 6));
    let withCandidates = 0, withHits = 0;
    for (let q = 0; q < 1500; q++) {
      const o = [0, 1, 2].map((k) => m.boxMin[k] + (m.boxMax[k] - m.boxMin[k]) * (rnd() * 1.4 - 0.2));
      // Two thirds aimed at some triangle's centre, the rest in any direction
      const aim = Math.floor(rnd() * T);
      let d = rnd() < 0.67 ? [0, 1, 2].map((k) => (boxes[6 * aim + k] + boxes[6 * aim + 3 + k]) / 2 - o[k] + 0.3 * (rnd() - 0.5)) : [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
      // A third of the rays are axis aligned or in a coordinate plane: zero components
      const zeros = rnd();
      if (zeros < 0.15) d = [d[0], 0, 0]; else if (zeros < 0.3) d = [0, d[1], 0]; else if (zeros < 0.4) d = [d[0], 0, d[2]];
      if (d.every((x) => x === 0)) d = [0, -1, 0];
      const len = Math.hypot(...d);
      d = d.map((x) => x / len);
      const tMax = rnd() < 0.2 ? 1e9 : 2 + 40 * rnd();
      const expect: number[] = [];
      for (let t = 0; t < T; t++) {
        const b = 6 * t;
        if (rayTouchesBox(o, d, tMax, [boxes[b], boxes[b + 1], boxes[b + 2]], [boxes[b + 3], boxes[b + 4], boxes[b + 5]])) expect.push(t);
      }
      assert.deepEqual(meshRayCandidates(m, o, d, tMax), expect, `leaf ${leafSize}, ray ${q}`);
      if (expect.length) withCandidates++;
      // The nearest exact hit, pruned, against a linear Moller-Trumbore
      let best: { triangle: number; t: number } | null = null;
      for (let t = 0; t < T; t++) {
        const s = rayTriangle(o, d, m.vertices, 4 * m.triangles[4 * t], 4 * m.triangles[4 * t + 1], 4 * m.triangles[4 * t + 2]);
        if (s !== null && s <= tMax && (!best || s < best.t)) best = { triangle: t, t: s };
      }
      const fast = meshRayClosest(m, o, d, tMax);
      assert.equal(fast?.t ?? null, best?.t ?? null, `leaf ${leafSize}, ray ${q}: nearest hit`);
      if (best) {
        withHits++;
        assert.ok(expect.includes(best.triangle), 'an exact hit is always among the candidates');
      }
    }
    assert.ok(withCandidates > 600 && withHits > 300, `a real test: ${withCandidates} rays with candidates, ${withHits} with hits`);
  }
});
