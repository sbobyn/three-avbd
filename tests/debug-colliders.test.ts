// DebugColliders (STE-3288, 2026-12-10; docs/API.md "Debug render"), on a fake device (no GPU): the vertices each
// shape's outline takes, the lines following a body moved, bodies added and removed between updates, the include
// filter, and dispose. Poses are as set (no readback happens on a fake device), which is what the helper reads.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DebugColliders } from '../src/lib/debug-colliders.ts';
import { convexHull } from '../src/avbd3d/shapes.ts';
import { World, type Vec3 } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const CUBE_POINTS = [-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1];
/** A closed cube as a triangle mesh: 8 vertices, 12 triangles, 18 edges (12 sides and a diagonal a face). */
const CUBE_MESH = {
  positions: CUBE_POINTS,
  indices: [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
};

const world = () => World.create({ device: fakeDevice(), maxBodies: 16 });

/** The helper's drawn points, [x, y, z] each. */
function points(debug: DebugColliders): Vec3[] {
  const a = debug.geometry.getAttribute('position').array as Float32Array;
  return Array.from({ length: debug.vertexCount }, (_, i) => [a[3 * i], a[3 * i + 1], a[3 * i + 2]] as Vec3);
}
const bounds = (ps: Vec3[]) => [0, 1, 2].map((k) => [Math.min(...ps.map((p) => p[k])), Math.max(...ps.map((p) => p[k]))]);
const close = (a: number[][], b: number[][], what: string) => a.flat().forEach((v, i) => assert.ok(Math.abs(v - b.flat()[i]) < 1e-5, `${what}: ${a.flat()} against ${b.flat()}`));

test('vertices per shape: box 24, sphere 6 a circle segment, capsule 8 + 8 a segment, a hull two an edge, a compound its parts, mesh and heightfield edges once', async () => {
  const w = await world();
  const segments = 16;
  const hull = convexHull(CUBE_POINTS)!;
  const cases: [string, () => unknown, number][] = [
    ['box', () => w.addBox({ size: [1, 2, 3], position: [0, 5, 0] }), 24],
    ['sphere', () => w.addSphere({ radius: 0.5, position: [2, 5, 0] }), 6 * segments],
    ['capsule', () => w.addCapsule({ radius: 0.3, halfLength: 0.5, position: [4, 5, 0] }), 8 + 8 * segments],
    ['hull', () => w.addHull({ shape: hull, position: [6, 5, 0] }), 2 * hull.edges.length],
    ['compound', () => w.addCompound({ parts: [{ shape: 'box', size: [1, 1, 1] }, { shape: 'sphere', radius: 0.4, position: [0, 1, 0] }], position: [8, 5, 0] }), 24 + 6 * segments],
    ['mesh', () => w.addStaticMesh(CUBE_MESH, { position: [0, 0, 10] }), 2 * 18],
    // 3 × 3 samples: 6 row edges, 6 column edges, 4 diagonals
    ['heightfield', () => w.addHeightfield({ heights: [0, 0.1, 0, 0.2, 0.3, 0.1, 0, 0.1, 0], rows: 3, columns: 3, size: [4, 4], position: [0, 0, -10] }), 2 * 16],
  ];
  const debug = new DebugColliders(w, { segments });
  let total = 0;
  for (const [shape, add, vertices] of cases) {
    add();
    debug.update();
    total += vertices;
    assert.equal(debug.vertexCount, total, `${shape}: ${vertices} vertices`);
    const only = new DebugColliders(w, { include: [shape as never] });
    only.update();
    assert.equal(only.vertexCount, vertices, `${shape} alone`);
    assert.equal(only.bodyCount, 1);
    only.dispose();
  }
  assert.equal(hull.edges.length, 12, 'the cube hull merges its faces into squares');
  assert.equal(debug.bodyCount, cases.length);
  assert.equal(debug.geometry.drawRange.count, total);
  debug.dispose();
  w.destroy();
});

test('a heightfield hole drops the edges only its cell draws; a coarser circle has fewer segments', async () => {
  const w = await world();
  // Cell (0, 0) a hole: its first row edge, first column edge and diagonal go; the edges it shares stay
  w.addHeightfield({ heights: new Array(9).fill(0), rows: 3, columns: 3, size: [2, 2], holes: [1, 0, 0, 0] });
  const debug = new DebugColliders(w);
  debug.update();
  assert.equal(debug.vertexCount, 2 * 13);
  w.addSphere({ radius: 1, position: [0, 3, 0] });
  const coarse = new DebugColliders(w, { segments: 8, include: ['sphere'] });
  coarse.update();
  assert.equal(coarse.vertexCount, 6 * 8);
  assert.throws(() => new DebugColliders(w, { segments: 7 }), /even integer/);
  w.destroy();
});

test('outlines sit on the body: a box at its pose, a sphere of its radius, a mesh and a heightfield where their own frames were placed', async () => {
  const w = await world();
  const turn = [0, Math.SQRT1_2, 0, Math.SQRT1_2] as [number, number, number, number]; // 90° about y
  w.addBox({ size: [1, 2, 3], position: [1, 2, 3], rotation: turn });
  const box = new DebugColliders(w, { include: ['box'] });
  box.update();
  close(bounds(points(box)), [[1 - 1.5, 1 + 1.5], [1, 3], [3 - 0.5, 3 + 0.5]], 'box turned about y: x and z swap');
  w.addSphere({ radius: 0.5, position: [-4, 1, 0] });
  const sphere = new DebugColliders(w, { include: ['sphere'] });
  sphere.update();
  close(bounds(points(sphere)), [[-4.5, -3.5], [0.5, 1.5], [-0.5, 0.5]], 'sphere');
  w.addCapsule({ radius: 0.3, halfLength: 0.5, position: [0, 0, -4] });
  const capsule = new DebugColliders(w, { include: ['capsule'] });
  capsule.update();
  close(bounds(points(capsule)), [[-0.3, 0.3], [-0.8, 0.8], [-4.3, -3.7]], 'capsule: along y, end caps included');
  // The parts' frame sits at position (the body at the centre of mass, on its principal axes)
  w.addCompound({ parts: [{ shape: 'box', size: [1, 1, 1] }, { shape: 'sphere', radius: 0.4, position: [0, 1, 0] }], position: [8, 5, 0] });
  const compound = new DebugColliders(w, { include: ['compound'] });
  compound.update();
  close(bounds(points(compound)), [[7.5, 8.5], [4.5, 6.4], [-0.5, 0.5]], 'compound: its parts where they were given');
  w.addStaticMesh(CUBE_MESH, { position: [0, 0, 10] });
  const mesh = new DebugColliders(w, { include: ['mesh'] });
  mesh.update();
  close(bounds(points(mesh)), [[-1, 1], [-1, 1], [9, 11]], 'mesh: its geometry moved by position');
  w.addHeightfield({ heights: [0, 0.1, 0, 0.2, 0.3, 0.1, 0, 0.1, 0], rows: 3, columns: 3, size: [4, 4], position: [0, 5, -10] });
  const field = new DebugColliders(w, { include: ['heightfield'] });
  field.update();
  close(bounds(points(field)), [[-2, 2], [5, 5.3], [-12, -8]], 'heightfield: its grid centred on position, heights above it');
  w.destroy();
});

test('update follows a body moved, added, disabled and removed, and reads nothing from the GPU', async () => {
  const w = await world();
  const a = w.addBox({ size: [1, 1, 1], position: [0, 0, 0] })!;
  const debug = new DebugColliders(w);
  debug.update();
  close(bounds(points(debug)), [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], 'at the origin');
  a.set({ position: [3, 4, 5] });
  // Nothing moves until update
  close(bounds(points(debug)), [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]], 'before update');
  debug.update();
  close(bounds(points(debug)), [[2.5, 3.5], [3.5, 4.5], [4.5, 5.5]], 'moved');
  // A step on the fake device: the poses are still the last observation (no readback ever lands)
  w.step();
  debug.update();
  close(bounds(points(debug)), [[2.5, 3.5], [3.5, 4.5], [4.5, 5.5]], 'after a step, as last observed');
  // Added past the first capacity (256 vertices: a new, larger geometry, the old one disposed)
  const first = debug.geometry;
  let disposed = 0;
  first.addEventListener('dispose', () => disposed++);
  const spheres = Array.from({ length: 4 }, (_, k) => w.addSphere({ radius: 0.25, position: [k, 10, 0] })!);
  debug.update();
  assert.equal(debug.vertexCount, 24 + 4 * 96);
  assert.notEqual(debug.geometry, first);
  assert.equal(disposed, 1);
  // Disabled bodies are left out unless asked for
  spheres[0].setEnabled(false);
  debug.update();
  assert.equal(debug.bodyCount, 4);
  const all = new DebugColliders(w, { includeDisabled: true });
  all.update();
  assert.equal(all.bodyCount, 5);
  // Removed ones go
  spheres[1].remove();
  a.remove();
  debug.update();
  assert.equal(debug.bodyCount, 2);
  assert.equal(debug.vertexCount, 2 * 96);
  // A test picks bodies
  const picked = new DebugColliders(w, { include: (body) => body === spheres[2] });
  picked.update();
  close(bounds(points(picked)), [[1.75, 2.25], [9.75, 10.25], [-0.25, 0.25]], 'the one sphere picked');
  // A destroyed world draws nothing
  w.destroy();
  debug.update();
  assert.equal(debug.vertexCount, 0);
  assert.equal(debug.geometry.drawRange.count, 0);
});

test('dispose frees the geometry and material, leaves the parent, and makes update a no-op', async () => {
  const w = await world();
  w.addBox({ size: [1, 1, 1], position: [0, 0, 0] });
  const debug = new DebugColliders(w, { color: 0xff0000 });
  assert.equal(debug.material.color.getHex(), 0xff0000);
  const parent = new (await import('three/webgpu')).Group();
  parent.add(debug);
  debug.update();
  const events: string[] = [];
  debug.geometry.addEventListener('dispose', () => events.push('geometry'));
  debug.material.addEventListener('dispose', () => events.push('material'));
  debug.dispose();
  assert.deepEqual(events, ['geometry', 'material']);
  assert.equal(debug.parent, null);
  assert.equal(debug.vertexCount, 0);
  debug.update();
  debug.dispose();
  assert.deepEqual(events, ['geometry', 'material'], 'once');
  assert.equal(debug.vertexCount, 0);
  w.destroy();
});
