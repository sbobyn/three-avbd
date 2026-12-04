// A cooked mesh as a geometry-buffer record (packMeshRecord, STE-3343 WC-3; docs/WORLD_COLLIDERS_DESIGN.md §1.1):
// the header words, the offsets relative to the header, and the cook's arrays copied in order, byte for byte.
// The GPU walk over such records is tests-gpu/mesh-traversal.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GEOMETRY_KIND, MESH_FLAG_DOUBLE_SIDED, MESH_HEADER, MESH_HEADER_VEC4S, meshRecordVec4s, packMeshRecord } from '../src/avbd3d/gpu/geometry-buffer.ts';
import { cookTriangleMesh } from '../src/queries/mesh-cook.ts';
import { gridMesh, roomMesh } from './helpers/meshes.ts';

test('packMeshRecord: header, then nodes, triangles and vertices, offsets relative to the header', () => {
  for (const doubleSided of [false, true]) {
    const mesh = cookTriangleMesh(gridMesh(7, 5, 0.5, (x, z) => 0.1 * Math.sin(x + z)), { doubleSided });
    const words = packMeshRecord(mesh);
    const floats = new Float32Array(words.buffer);
    const { triangleCount: T, nodeCount: N, vertexCount: V } = mesh;
    assert.equal(words.length, 4 * meshRecordVec4s(T, N, V));
    const h = MESH_HEADER;
    assert.deepEqual([words[h.kind], words[h.triangleCount], words[h.nodeCount], words[h.vertexCount]], [GEOMETRY_KIND.MESH, T, N, V]);
    const nodeOffset = words[h.nodeOffset], triangleOffset = words[h.triangleOffset], vertexOffset = words[h.vertexOffset];
    assert.deepEqual([nodeOffset, triangleOffset, vertexOffset], [MESH_HEADER_VEC4S, MESH_HEADER_VEC4S + 2 * N, MESH_HEADER_VEC4S + 2 * N + T]);
    assert.equal(words[h.flags], doubleSided ? MESH_FLAG_DOUBLE_SIDED : 0);
    assert.deepEqual([...floats.subarray(h.boxMin, h.boxMin + 3)], [...mesh.boxMin]);
    assert.deepEqual([...floats.subarray(h.boxMax, h.boxMax + 3)], [...mesh.boxMax]);
    assert.equal(words[h.boxMin + 3], 0);
    assert.equal(words[h.boxMax + 3], 0);
    assert.deepEqual(words.subarray(4 * nodeOffset, 4 * triangleOffset), mesh.nodeWords);
    assert.deepEqual(words.subarray(4 * triangleOffset, 4 * vertexOffset), mesh.triangles);
    assert.deepEqual(floats.subarray(4 * vertexOffset), mesh.vertices);
    // The root node's bounds are the header's box
    assert.deepEqual([...floats.subarray(4 * nodeOffset, 4 * nodeOffset + 3)], [...mesh.boxMin]);
  }
});

test('packMeshRecord refuses arrays that do not match their counts', () => {
  const mesh = cookTriangleMesh(roomMesh([2, 2, 2], 2));
  assert.throws(() => packMeshRecord({ ...mesh, nodeCount: mesh.nodeCount + 1 }), RangeError);
  assert.throws(() => packMeshRecord({ ...mesh, triangles: mesh.triangles.subarray(4) }), RangeError);
  assert.throws(() => packMeshRecord({ ...mesh, vertices: mesh.vertices.subarray(4) }), RangeError);
});

test('generated test meshes cook cleanly: consistent winding, no non-manifold edges, the room closed and facing in', () => {
  const room = cookTriangleMesh(roomMesh([20, 6, 14], 6));
  assert.equal(room.report.boundaryEdges, 0, 'closed');
  assert.equal(room.report.inconsistentEdges, 0, 'consistent winding');
  assert.equal(room.report.nonManifoldEdges, 0);
  // Facing in: the floor's triangles face +y, the ceiling's -y (one of each, by their centroids)
  const v = room.vertices, t = room.triangles;
  for (let i = 0; i < room.triangleCount; i++) {
    const p = [0, 1, 2].map((k) => [0, 1, 2].map((c) => v[4 * t[4 * i + k] + c]));
    const n = [
      (p[1][1] - p[0][1]) * (p[2][2] - p[0][2]) - (p[1][2] - p[0][2]) * (p[2][1] - p[0][1]),
      (p[1][2] - p[0][2]) * (p[2][0] - p[0][0]) - (p[1][0] - p[0][0]) * (p[2][2] - p[0][2]),
      (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]),
    ];
    const centroid = [0, 1, 2].map((c) => (p[0][c] + p[1][c] + p[2][c]) / 3);
    // Inwards: the normal points from the face towards the room's centre (the origin)
    assert.ok(n[0] * -centroid[0] + n[1] * -centroid[1] + n[2] * -centroid[2] > 0, `room triangle ${i} faces in`);
  }
  const grid = cookTriangleMesh(gridMesh(10, 10, 1, () => 0, true));
  assert.equal(grid.report.inconsistentEdges, 0);
  assert.equal(grid.report.activeEdges, grid.report.boundaryEdges, 'a flat grid: boundary edges only');
});
