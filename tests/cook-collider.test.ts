// three-avbd/cook (docs/MESH_INGEST_DESIGN.md slices MI-1 and MI-2, STE-3770), CPU only: a mesh's mass properties
// against analytic solids, the fitted box, sphere and capsule, the hull's vertex budget, the error report against
// the design's own measurement (docs/measurements/mesh-ingest-2026-12-06.json), the World options a cooked collider
// becomes, the sidecar's round trip, determinism, and the entry's names. The pour is tests-gpu/cooked-props.gpu.test.ts.
//
// Tolerances, stated: exact solids (a box, a tetrahedron, a prism) to 1e-12 relative, the f64 rounding of the sums;
// tessellated round solids against the smooth solid's formulas within the tessellation's own error, bounded here at
// 1% for volume and 2% for moments at the segment counts used.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { buildModels } from '../examples/cooked-props-scene.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { signedDistance } from '../src/cook/report.ts';
import * as cook from '../src/lib/cook.ts';
import { addCollider, bodyMeshGeometry, bodyPose, bodySize, colliderBody, colliderGeometry, colliderPreview, colliderSidecar, ColliderSidecarError, cookCollider, meshMassProperties, poolTemplate, readColliderSidecar, sidecarName, sidecarToJSON, type CookedCollider, type CookLevel } from '../src/lib/cook.ts';
import { World, validateSceneSpec, type SceneSpec3D } from '../src/lib/index.ts';
import { principalInertia } from '../src/lib/inertia.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type V3 = [number, number, number];
type Q = [number, number, number, number];
const LEVELS: CookLevel[] = ['box', 'sphere', 'capsule', 'hull'];
const close = (a: number, b: number, rel: number, what: string) => assert.ok(Math.abs(a - b) <= rel * Math.max(Math.abs(b), 1e-300), `${what}: ${a} against ${b} (within ${rel})`);
const qrot = (q: ArrayLike<number>, v: ArrayLike<number>): V3 => {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
const toLocal = (c: CookedCollider, p: ArrayLike<number>): V3 => qrot([-c.frame.rotation[0], -c.frame.rotation[1], -c.frame.rotation[2], c.frame.rotation[3]], [p[0] - c.frame.position[0], p[1] - c.frame.position[1], p[2] - c.frame.position[2]]);
/** A three.js geometry as the arrays a page would hand over (unwelded: seams and corners repeat vertices), optionally moved. */
function arrays(geometry: THREE.BufferGeometry, matrix?: THREE.Matrix4) {
  if (matrix) geometry.applyMatrix4(matrix);
  return { positions: Array.from(geometry.getAttribute('position').array), indices: geometry.index ? Array.from(geometry.index.array) : undefined };
}
const moved = (position: V3, rotation: Q) => new THREE.Matrix4().compose(new THREE.Vector3(...position), new THREE.Quaternion(...rotation).normalize(), new THREE.Vector3(1, 1, 1));
const TURN: Q = [0.3, -0.5, 0.2, 0.7];
const without = <T extends { report: { timeMs: unknown } }>(c: T) => ({ ...c, report: { ...c.report, timeMs: null } });
const models = buildModels();
const model = (name: string) => models.find((m) => m.name === name)!;

test('mesh mass: a box and a tetrahedron away from the origin, to 1e-12', () => {
  // A 1 × 2 × 3 box centred on (10, -20, 30): volume 6, tensor diag(m/12 (b² + c²), ...)
  const box = meshMassProperties(arrays(new THREE.BoxGeometry(1, 2, 3), moved([10, -20, 30], [0, 0, 0, 1])));
  assert.deepEqual([box.closed, box.openEdges, box.nonManifoldEdges, box.inconsistentEdges, box.flipped, box.vertices, box.triangles], [true, 0, 0, 0, false, 8, 12]);
  const m = box.mass!;
  close(m.volume, 6, 1e-12, 'box volume');
  for (const [k, c] of [10, -20, 30].entries()) close(m.centerOfMass[k], c, 1e-12, `box centre ${k}`);
  for (const [k, i] of [[0, (6 / 12) * (4 + 9)], [4, (6 / 12) * (1 + 9)], [8, (6 / 12) * (1 + 4)]]) close(m.inertia[k], i, 1e-12, `box inertia ${k}`);
  for (const k of [1, 2, 3, 5, 6, 7]) assert.ok(Math.abs(m.inertia[k]) < 1e-11, `box product ${k}: ${m.inertia[k]}`);
  // The corner tetrahedron (0, a e_x, b e_y, c e_z): volume abc/6, centre (a, b, c)/4, I_xx = m (b² + c²) 3/80, I_xy = m ab/80
  const [a, b, c] = [1.5, 2, 0.7];
  const tet = meshMassProperties({ positions: [0, 0, 0, a, 0, 0, 0, b, 0, 0, 0, c], indices: [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] }).mass!;
  const mass = (a * b * c) / 6;
  close(tet.volume, mass, 1e-12, 'tetrahedron volume');
  for (const [k, e] of [a, b, c].entries()) close(tet.centerOfMass[k], e / 4, 1e-12, `tetrahedron centre ${k}`);
  close(tet.inertia[0], (3 / 80) * mass * (b * b + c * c), 1e-12, 'tetrahedron Ixx');
  close(tet.inertia[4], (3 / 80) * mass * (a * a + c * c), 1e-12, 'tetrahedron Iyy');
  close(tet.inertia[8], (3 / 80) * mass * (a * a + b * b), 1e-12, 'tetrahedron Izz');
  close(tet.inertia[1], (mass * a * b) / 80, 1e-12, 'tetrahedron Ixy');
  close(tet.inertia[5], (mass * b * c) / 80, 1e-12, 'tetrahedron Iyz');
});

test('mesh mass: a sphere, a cylinder and a torus within their tessellation error (1% volume, 2% moments)', () => {
  const r = 0.8;
  const sphere = meshMassProperties(arrays(new THREE.IcosahedronGeometry(r, 16), moved([1, 2, 3], [0, 0, 0, 1]))).mass!;
  const sv = (4 / 3) * Math.PI * r ** 3;
  close(sphere.volume, sv, 0.01, 'sphere volume');
  for (const k of [0, 4, 8]) close(sphere.inertia[k], 0.4 * sv * r * r, 0.02, `sphere inertia ${k}`);
  for (const [k, c] of [1, 2, 3].entries()) close(sphere.centerOfMass[k], c, 1e-6, `sphere centre ${k}`);

  // A cylinder along y, radius 0.5, height 2, 64 sides: the prism's volume exactly, the smooth cylinder's within tolerance
  const [cr, h, n] = [0.5, 2, 64];
  const report = meshMassProperties(arrays(new THREE.CylinderGeometry(cr, cr, h, n)));
  assert.equal(report.closed, true);
  const cylinder = report.mass!;
  close(cylinder.volume, h * (n / 2) * cr * cr * Math.sin((2 * Math.PI) / n), 1e-6, 'prism volume (three.js positions are f32)');
  const cv = Math.PI * cr * cr * h;
  close(cylinder.volume, cv, 0.01, 'cylinder volume');
  close(cylinder.inertia[4], 0.5 * cv * cr * cr, 0.02, 'cylinder axial moment');
  for (const k of [0, 8]) close(cylinder.inertia[k], (cv / 12) * (3 * cr * cr + h * h), 0.02, `cylinder transverse moment ${k}`);

  // A torus about z, R 0.5, r 0.18: volume 2π²Rr², I_z = m (R² + 3r²/4), I_x = I_y = m (R²/2 + 5r²/8)
  const [R, t] = [0.5, 0.18];
  const torus = meshMassProperties(arrays(new THREE.TorusGeometry(R, t, 32, 96))).mass!;
  const tv = 2 * Math.PI ** 2 * R * t * t;
  close(torus.volume, tv, 0.01, 'torus volume');
  close(torus.inertia[8], tv * (R * R + 0.75 * t * t), 0.02, 'torus axial moment');
  for (const k of [0, 4]) close(torus.inertia[k], tv * (R * R / 2 + 0.625 * t * t), 0.02, `torus transverse moment ${k}`);
});

test('mesh mass: open, non-manifold, inconsistently wound and inward-wound meshes are told apart; only a closed mesh has a mass', () => {
  const box = arrays(new THREE.BoxGeometry(1, 1, 1));
  const open = meshMassProperties({ positions: box.positions, indices: box.indices!.slice(3) });
  assert.deepEqual([open.closed, open.openEdges, open.mass], [false, 3, null]);
  // A fin on one edge: that edge is on three triangles
  const fin = meshMassProperties({ positions: [...box.positions, 2, 2, 0], indices: [...box.indices!, 0, 1, box.positions.length / 3] });
  assert.equal(fin.closed, false);
  assert.ok(fin.nonManifoldEdges >= 1 && fin.mass === null);
  // One triangle wound the other way: its three edges run the same way as their neighbours'
  const twisted = [...box.indices!];
  [twisted[1], twisted[2]] = [twisted[2], twisted[1]];
  const inconsistent = meshMassProperties({ positions: box.positions, indices: twisted });
  assert.deepEqual([inconsistent.closed, inconsistent.inconsistentEdges, inconsistent.mass], [false, 3, null]);
  // Every triangle wound inward: closed, counted flipped, the same mass
  const inward = box.indices!.flatMap((_, i, a) => (i % 3 === 0 ? [a[i], a[i + 2], a[i + 1]] : []));
  const flipped = meshMassProperties({ positions: box.positions, indices: inward });
  assert.equal(flipped.flipped, true);
  close(flipped.mass!.volume, 1, 1e-12, 'flipped volume');
  // No indices: every three vertices a triangle
  const soup = new THREE.BoxGeometry(1, 1, 1).toNonIndexed();
  assert.equal(meshMassProperties({ positions: soup.getAttribute('position').array }).closed, true);
  // A BufferGeometry is read as its arrays are
  assert.deepEqual(meshMassProperties(new THREE.BoxGeometry(1, 2, 3)), meshMassProperties(arrays(new THREE.BoxGeometry(1, 2, 3))));
  assert.throws(() => meshMassProperties({ positions: [0, 0, 0, 1, 0, 0] }), /three to a triangle/);
  assert.throws(() => meshMassProperties({ positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 3] }), /past the last vertex/);
  assert.throws(() => meshMassProperties({ positions: [0, 0, NaN, 1, 0, 0, 0, 1, 0] }), /not a finite number/);
});

test('fits: an oriented box, the smallest sphere and a capsule recover a turned box, a cube and a turned cylinder', () => {
  // A 1 × 2 × 3 box turned and moved: the principal fit is the box itself; the frame's own axes give a larger one
  const turned = arrays(new THREE.BoxGeometry(1, 2, 3), moved([4, 5, 6], TURN));
  const box = cookCollider(turned, { level: 'box' });
  assert.equal(box.report.fit, 'principal');
  assert.equal(box.shape.shape, 'box');
  assert.deepEqual([...bodySize(box.shape)].sort().map((s) => Number(s.toFixed(6))), [1, 2, 3]);
  close(box.report.volume.ratio!, 1, 1e-6, 'oriented box volume ratio');
  for (const [k, c] of [4, 5, 6].entries()) close(box.frame.position[k], c, 1e-6, `box centre ${k}`);
  assert.ok(box.report.surface.meshToCollider.max < 1e-6 && box.report.surface.colliderToMesh.max < 1e-6);
  assert.equal(box.report.mass.productsDropped, 0);
  assert.ok(box.report.mass.momentError! < 1e-6);
  const aligned = cookCollider(turned, { level: 'box', fit: 'axes' });
  assert.equal(aligned.report.fit, 'axes');
  assert.deepEqual(aligned.frame.rotation, [0, 0, 0, 1]);
  assert.ok(aligned.report.volume.ratio! > 1.5, `the axis-aligned box of a turned box is larger: ${aligned.report.volume.ratio}`);
  assert.ok(aligned.report.mass.productsDropped > 0.01, 'and its axes drop products of inertia');
  const best = cookCollider(turned, { level: 'box', fit: 'best' });
  assert.equal(best.report.fit, 'principal');
  // A box in its own axes: the principal frame is the mesh's frame, not a rounding-chosen one (equal moments: a cube)
  const cube = cookCollider(new THREE.BoxGeometry(1, 1, 1), { level: 'box' });
  assert.deepEqual([cube.frame.rotation, bodySize(cube.shape)], [[0, 0, 0, 1], [1, 1, 1]]);

  // The smallest sphere of a cube is through its corners; of a 3-4-5 box, half its diagonal about its centre
  const sphere = cookCollider(arrays(new THREE.BoxGeometry(3, 4, 5), moved([1, 1, 1], TURN)), { level: 'sphere' });
  assert.equal(sphere.shape.shape, 'sphere');
  if (sphere.shape.shape === 'sphere') close(sphere.shape.radius, Math.hypot(3, 4, 5) / 2, 1e-6, 'sphere radius');
  for (const k of [0, 1, 2]) close(sphere.frame.position[k], 1, 1e-6, `sphere centre ${k}`);
  // Not the centroid's sphere: a tetrahedron with one long edge is held by that edge's sphere
  const sliver = cookCollider({ positions: [-2, 0, 0, 2, 0, 0, 0, 0.3, 0, 0, 0.1, 0.4], indices: [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] }, { level: 'sphere' });
  assert.equal(sliver.shape.shape === 'sphere' && Number(sliver.shape.radius.toFixed(9)), 2);

  // A cylinder turned and moved: the capsule's y axis is the cylinder's, its radius the cylinder's, its segment the
  // cylinder's height (the caps then reach past the flat ends by the radius)
  const capsule = cookCollider(arrays(new THREE.CylinderGeometry(0.3, 0.3, 2, 48), moved([-1, 2, 0.5], TURN)), { level: 'capsule' });
  assert.equal(capsule.shape.shape, 'capsule');
  if (capsule.shape.shape === 'capsule') {
    close(capsule.shape.radius, 0.3, 1e-6, 'capsule radius');
    // A rim vertex a rounding inside the radius lets the cap reach a little along the axis: sqrt(2 r · 1e-9) ≈ 2e-5
    close(capsule.shape.halfLength, 1, 1e-4, 'capsule half length');
  }
  const axis = qrot(capsule.frame.rotation, [0, 1, 0]), wanted = qrot(new THREE.Quaternion(...TURN).normalize().toArray(), [0, 1, 0]);
  close(Math.abs(axis[0] * wanted[0] + axis[1] * wanted[1] + axis[2] * wanted[2]), 1, 1e-9, 'capsule axis');
  for (const [k, c] of [-1, 2, 0.5].entries()) assert.ok(Math.abs(capsule.frame.position[k] - c) < 1e-4, `capsule centre ${k}: ${capsule.frame.position[k]}`);
  // A capsule's frame is a rotation whichever axis it took
  for (const fit of ['principal', 'axes'] as const) for (const m of models) {
    const c = cookCollider(m, { level: 'capsule', fit, samples: 16 });
    close(Math.hypot(...c.frame.rotation), 1, 1e-12, `${m.name} capsule rotation`);
  }
});

test('fits: the box, sphere and capsule of every model hold every vertex; a hull holds them to what its simplification dropped', () => {
  for (const m of models) for (const level of LEVELS) {
    const c = cookCollider(m, { level, samples: 16 });
    let worst = -Infinity;
    for (let i = 0; i < m.positions.length; i += 3) worst = Math.max(worst, signedDistance(c.shape, toLocal(c, m.positions.subarray(i, i + 3))));
    const slack = 1e-6 * c.report.surface.diagonal;
    if (level !== 'hull' || !c.report.simplified) assert.ok(worst <= slack, `${m.name} ${level}: a vertex is ${worst} outside`);
    close(Math.max(worst, 0), c.report.surface.meshBeyondCollider, 1e-9, `${m.name} ${level}: meshBeyondCollider is the farthest vertex outside`);
    assert.ok(c.report.surface.meshBeyondCollider <= c.report.surface.meshToCollider.max + 1e-12);
    assert.ok(c.report.surface.meshToCollider.mean <= c.report.surface.meshToCollider.max && c.report.surface.colliderToMesh.mean <= c.report.surface.colliderToMesh.max);
    assert.ok(c.report.surface.colliderBeyondMesh! <= c.report.surface.colliderToMesh.max);
  }
});

test('hull: the vertex budget runs from 4 to 32, the default is byte-identical to convexHull, and the report says what simplifying lost', () => {
  const rock = model('rock');
  const full = cookCollider(rock, { level: 'hull', samples: 16 });
  // The default budget is the library's hull, to the byte
  const plain = convexHull(rock.positions)!;
  assert.deepEqual(full.hulls[0], plain);
  assert.deepEqual(convexHull(rock.positions, 32), plain);
  assert.equal(full.parts[0].shape === 'hull' && full.parts[0].hull, full.hulls[0], 'the part and the hulls list share one object');
  assert.deepEqual([full.report.hullVertices, full.report.simplified!.from, full.report.simplified!.to], [[32], 416, 32]);
  assert.match(full.report.notes.join('\n'), /hull simplified from 416 to 32 vertices by farthest-point sampling/);
  // Fewer vertices keep less of the full hull, and never more than it
  let last = full.report.simplified!.volumeKept;
  assert.ok(last < 0.95 && last > 0.85, `32 of 416 vertices keep ${last} of the full hull's volume (0.881 when written)`);
  for (const maxVertices of [16, 8, 4]) {
    const c = cookCollider(rock, { level: 'hull', maxVertices, samples: 16 });
    assert.ok(c.report.hullVertices[0] <= maxVertices && c.report.hullVertices[0] >= 4, `${maxVertices}: ${c.report.hullVertices[0]} vertices`);
    assert.ok(c.report.simplified!.volumeKept < last, `${maxVertices} keeps less than ${last}`);
    assert.ok(c.report.surface.meshBeyondCollider > full.report.surface.meshBeyondCollider, `${maxVertices}: the mesh pokes out farther`);
    last = c.report.simplified!.volumeKept;
  }
  // A box's four spread corners can lie on one plane: the budget of 4 still gives a hull
  for (const name of ['crate', 'wedge', 'bracket']) assert.equal(cookCollider(model(name), { level: 'hull', maxVertices: 4, samples: 16 }).report.hullVertices[0], 4, name);
  // A hull within the budget is not simplified
  assert.equal(cookCollider(model('crate'), { level: 'hull', samples: 16 }).report.simplified, null);
  for (const maxVertices of [3, 33, 8.5]) assert.throws(() => cookCollider(rock, { level: 'hull', maxVertices }), /maxVertices must be a whole number from 4 to 32/);
  assert.throws(() => convexHull(rock.positions, 3), /maxVertices must be a whole number from 4 to 32/);
  assert.throws(() => cookCollider({ positions: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, { level: 'hull' }), /spans no volume/);
});

test('report: volume ratio, moment error and centre shift equal the design\'s measurement on its four meshes, and the surface distances cover its samples', () => {
  const measured = JSON.parse(readFileSync(new URL('../docs/measurements/mesh-ingest-2026-12-06.json', import.meta.url), 'utf8')) as { rows: Record<string, number | string>[] };
  for (const [name, theirs] of [['rock', 'rock'], ['bracket', 'bracket'], ['ring', 'torus'], ['cup', 'cup']]) for (const level of ['box', 'hull'] as const) {
    const row = measured.rows.find((r) => r.mesh === theirs && r.level === level)!;
    const r = cookCollider(model(name), { level }).report;
    const d = r.surface.diagonal;
    const at = `${name} ${level}`;
    assert.ok(Math.abs(r.volume.ratio! - (row.volumeRatio as number)) <= 1e-3, `${at}: volume ratio ${r.volume.ratio} against ${row.volumeRatio}`);
    assert.ok(Math.abs(r.mass.momentError! - (row.momentErrorAtEqualMass as number)) <= 1e-3, `${at}: moment error ${r.mass.momentError} against ${row.momentErrorAtEqualMass}`);
    assert.ok(Math.abs(r.mass.centerOfMassShift! / d - (row.comShiftOverDiagonal as number)) <= 1e-3, `${at}: centre shift ${r.mass.centerOfMassShift! / d} against ${row.comShiftOverDiagonal}`);
    if (level === 'hull') {
      // Theirs: the farthest mesh vertex outside (the same measure), and the farthest of the hull's vertices, edge
      // midpoints and face centroids outside the mesh (ours adds area samples, so it is at least theirs)
      assert.ok(Math.abs(r.surface.meshBeyondCollider / d - (row.outsideOverDiagonal as number)) <= 1e-3, `${at}: mesh beyond collider ${r.surface.meshBeyondCollider / d} against ${row.outsideOverDiagonal}`);
      assert.ok(r.surface.colliderBeyondMesh! / d >= (row.insideOverDiagonal as number) - 1e-3, `${at}: collider beyond mesh ${r.surface.colliderBeyondMesh! / d} against ${row.insideOverDiagonal}`);
      assert.ok(r.surface.colliderBeyondMesh! / d <= (row.insideOverDiagonal as number) + 0.02, `${at}: collider beyond mesh ${r.surface.colliderBeyondMesh! / d} not far past ${row.insideOverDiagonal}`);
    }
  }
});

test('report: counts, the mass source and what an open mesh falls back to', () => {
  const crate = cookCollider(new THREE.BoxGeometry(0.8, 0.6, 0.7), { level: 'sphere' });
  const r = crate.report;
  assert.deepEqual([r.level, r.fit, r.parts, r.hullVertices, r.vertices, r.triangles], ['sphere', null, 1, [], { source: 24, welded: 8 }, { source: 12, welded: 12 }]);
  assert.deepEqual([r.mass.source, r.mass.centerOfMass, r.mesh.closed], ['mesh', 'collider', true]);
  close(r.volume.mesh!, 0.8 * 0.6 * 0.7, 1e-6, 'mesh volume (three.js positions are f32)');
  close(r.volume.ratio!, ((4 / 3) * Math.PI * (Math.hypot(0.8, 0.6, 0.7) / 2) ** 3) / (0.8 * 0.6 * 0.7), 1e-6, 'volume ratio');
  assert.equal(r.mass.massRatio, r.volume.ratio);
  // The mesh's mass and its principal moments, whatever the collider: here the box's own
  close(crate.massProperties!.volume, 0.336, 1e-6, 'mass volume');
  for (const [k, i] of [(0.336 / 12) * (0.36 + 0.49), (0.336 / 12) * (0.64 + 0.49), (0.336 / 12) * (0.64 + 0.36)].entries()) close(crate.massProperties!.moments[k], i, 1e-6, `moment ${k}`);
  assert.ok(r.timeMs.cook >= 0 && r.timeMs.report >= 0);
  assert.deepEqual(crate.source, { hash: crate.source.hash, vertices: 24, triangles: 12 });
  assert.match(crate.source.hash, /^sha256:[0-9a-f]{64}$/);
  // Asked for the collider's mass
  const own = cookCollider(new THREE.BoxGeometry(0.8, 0.6, 0.7), { level: 'sphere', mass: 'collider' });
  assert.deepEqual([own.massProperties, own.report.mass.source, own.frame.rotation], [null, 'collider', [0, 0, 0, 1]]);
  assert.ok(own.mass, 'the mesh\'s own mass is still returned');
  // An open mesh (a box without its lid): no mesh volume, the collider's mass, and the report says why
  const lidless = arrays(new THREE.BoxGeometry(1, 2, 3), moved([0, 0, 0], TURN));
  for (const level of LEVELS) {
    const c = cookCollider({ positions: lidless.positions, indices: lidless.indices!.slice(6) }, { level });
    assert.deepEqual([c.mass, c.massProperties, c.report.mass.source, c.report.volume.mesh, c.report.volume.ratio, c.report.surface.colliderBeyondMesh, c.report.mass.momentError], [null, null, 'collider', null, null, null, null], level);
    assert.match(c.report.mass.reason, /not closed \(4 open, 0 non-manifold and 0 inconsistently wound edges\)/);
    assert.equal(c.report.mesh.closed, false);
    // The open box's principal axes come from its hull: the box fit is still the box
    if (level === 'box') close(c.report.volume.collider, 6, 1e-6, 'open box volume');
  }
  // A flat open sheet has no hull: a box of some thickness, along its own axes
  const sheet = cookCollider({ positions: [0, 0, 0, 2, 0, 0, 2, 0, 1, 0, 0, 1], indices: [0, 2, 1, 0, 3, 2] }, { level: 'box' });
  assert.match(sheet.report.notes.join('\n'), /flat and open/);
  assert.match(sheet.report.notes.join('\n'), /given a thickness/);
  assert.ok(bodySize(sheet.shape).every((s) => s > 0));
  for (const bad of [{ level: 'cone' }, { level: 'box', fit: 'tight' }, { level: 'box', mass: 'heavy' }, { level: 'box', samples: 4 }, { level: 'box', seed: -1 }]) assert.throws(() => cookCollider(model('crate'), bad as never));
});

test('determinism: the same mesh and options give the same collider and report, times apart; another seed moves only the samples', () => {
  for (const level of LEVELS) {
    const a = cookCollider(model('rock'), { level }), b = cookCollider(model('rock'), { level });
    assert.deepEqual(without(a), without(b), level);
    assert.equal(sidecarToJSON(colliderSidecar(a, { name: 'rock' })), sidecarToJSON(colliderSidecar(b, { name: 'rock' })), `${level}: sidecar bytes`);
    const other = cookCollider(model('rock'), { level, seed: 7 });
    assert.notDeepEqual(other.report.surface, a.report.surface, `${level}: seed 7 samples elsewhere`);
    // The collider itself does not depend on the seed beyond rounding: the smallest sphere and circle visit the points
    // in the seed's order, and a circle through three nearly coincident points is found to about 1e-8
    assert.equal(other.shape.shape, a.shape.shape);
    close(other.report.volume.collider, a.report.volume.collider, 1e-6, `${level}: volume under another seed`);
  }
  // A plain array, a typed array and a BufferGeometry of the same numbers cook alike and hash alike
  const g = new THREE.TorusGeometry(0.5, 0.18, 8, 12);
  const typed = { positions: g.getAttribute('position').array, indices: g.index!.array };
  const viaGeometry = cookCollider(g, { level: 'hull' }), viaArrays = cookCollider(arrays(g), { level: 'hull' }), viaTyped = cookCollider(typed, { level: 'hull' });
  assert.deepEqual(without(viaGeometry), without(viaArrays));
  assert.deepEqual(without(viaTyped), without(viaArrays));
});

test('World options: a cooked collider becomes addBox, addSphere, addCapsule or addHull at the pose that puts the mesh where it was asked', async () => {
  const pose = { position: [3, 4, 5] as V3, rotation: [0.1, 0.7, -0.2, 0.67] as Q };
  const unit = new THREE.Quaternion(...pose.rotation).normalize();
  for (const level of LEVELS) {
    const c = cookCollider(model('bottle'), { level, samples: 16 });
    const { shape, options } = colliderBody(c, { ...pose, density: 500, friction: 0.6 });
    assert.equal(shape, level);
    assert.deepEqual([options.density, options.friction], [500, 0.6]);
    close(options.massProperties!.mass, 500 * c.mass!.volume, 1e-12, `${level}: mass`);
    for (const k of [0, 1, 2]) close(options.massProperties!.moments[k], 500 * c.massProperties!.moments[k], 1e-12, `${level}: moment ${k}`);
    // Where the body sits: the mesh frame's pose applied to the collider's frame
    const body = bodyPose(c, pose);
    const centre = new THREE.Vector3(...c.frame.position).applyQuaternion(unit).add(new THREE.Vector3(...pose.position));
    for (const [k, v] of centre.toArray().entries()) close(body.position[k], v, 1e-9, `${level}: body position ${k}`);
    // A real World (on the recording device, nine storage buffers so hulls are native) places the body there
    const world = await World.create({ device: fakeDevice(9), maxBodies: 4 });
    const added = addCollider(world, c, { ...pose, density: 500 })!;
    assert.equal(added.shape, level);
    for (const k of [0, 1, 2]) close(added.position[k], body.position[k], 1e-6, `${level}: World position ${k}`);
    const dot = added.rotation.reduce((sum, v, k) => sum + v * body.rotation[k], 0);
    close(Math.abs(dot), 1, 1e-6, `${level}: World rotation`);
    close(added.massProperties!.mass, 500 * c.mass!.volume, 1e-12, `${level}: World mass`);
    for (const [k, s] of bodySize(c.shape).entries()) close(added.size[k], s, 1e-6, `${level}: World size ${k}`);
    if (level === 'hull') assert.equal(added.hull, c.hulls[0], 'the body shares the cooked hull object');
    // Without the mesh's mass the override is absent and the library integrates the collider
    assert.equal(colliderBody(cookCollider(model('bottle'), { level, mass: 'collider', samples: 16 }), pose).options.massProperties, undefined);
    world.destroy();
    // The mesh's moments along the body's axes: the tensor's diagonal there
    const R = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion(...c.frame.rotation)));
    const I = new THREE.Matrix3().fromArray(c.mass!.inertia).transpose();
    const inBody = R.clone().transpose().multiply(I).multiply(R).elements;
    for (const [k, e] of [0, 4, 8].entries()) close(c.massProperties!.moments[k], inBody[e], 1e-9, `${level}: moment ${k} is the tensor's diagonal along the body's axes`);
    const principal = principalInertia(c.mass!.inertia).moments;
    close(c.massProperties!.moments.reduce((a, b) => a + b), principal.reduce((a, b) => a + b), 1e-9, `${level}: the trace is the principal moments'`);
  }
  // Pools take boxes, spheres and hulls: the template carries the mesh's mass; a capsule is refused by name
  const hull = cookCollider(model('rock'), { level: 'hull', samples: 16 });
  const template = poolTemplate(hull, { density: 500, friction: 0.6 });
  assert.equal(template.kind === 'hull' && template.shape, hull.hulls[0]);
  close(template.options!.massProperties!.mass, 500 * hull.mass!.volume, 1e-12, 'template mass');
  assert.equal(poolTemplate(cookCollider(model('rock'), { level: 'box', samples: 16 })).kind, 'box');
  assert.equal(poolTemplate(cookCollider(model('rock'), { level: 'sphere', samples: 16 })).kind, 'sphere');
  assert.throws(() => poolTemplate(cookCollider(model('rock'), { level: 'capsule', samples: 16 })), /not capsules/);
});

test('preview: the collider\'s geometry sits on the collider in the mesh\'s frame, as lines or a see-through surface, and re-expresses for BodyMesh', () => {
  for (const level of LEVELS) {
    const c = cookCollider(arrays(new THREE.BoxGeometry(1, 2, 3), moved([4, 5, 6], TURN)), { level, samples: 16 });
    const g = colliderGeometry(c);
    const p = g.getAttribute('position');
    assert.ok(p.count >= 12 && g.getAttribute('normal'), `${level}: triangles with normals`);
    // Every vertex of the preview is on the collider's surface (a round shape's facets are inside it between vertices)
    for (let i = 0; i < p.count; i++) assert.ok(Math.abs(signedDistance(c.shape, toLocal(c, [p.getX(i), p.getY(i), p.getZ(i)]))) < 1e-5, `${level}: vertex ${i} off the surface`);
    const wire = colliderPreview(c);
    assert.ok(wire instanceof THREE.LineSegments && wire.geometry.getAttribute('position').count > 0, `${level}: wireframe`);
    const solid = colliderPreview(c, { style: 'translucent', color: 0xff0000, opacity: 0.5 });
    assert.ok(solid instanceof THREE.Mesh && (solid.material as THREE.MeshBasicMaterial).transparent && (solid.material as THREE.MeshBasicMaterial).opacity === 0.5 && !(solid.material as THREE.Material).depthWrite, `${level}: translucent`);
    // For BodyMesh: scaled by the body's size and placed at the body's frame, the geometry is back where it was
    const unit = bodyMeshGeometry(c, g).getAttribute('position');
    const size = bodySize(c.shape);
    for (let i = 0; i < p.count; i += 7) {
      const back = qrot(c.frame.rotation, [unit.getX(i) * size[0], unit.getY(i) * size[1], unit.getZ(i) * size[2]]).map((v, k) => v + c.frame.position[k]);
      for (const [k, v] of [p.getX(i), p.getY(i), p.getZ(i)].entries()) assert.ok(Math.abs(back[k] - v) < 1e-5, `${level}: vertex ${i} axis ${k}`);
    }
  }
  // A box's and a hull's wireframes are their edges: 12 for a box
  assert.equal(colliderPreview(cookCollider(model('crate'), { level: 'box', samples: 16 })).geometry.getAttribute('position').count, 24);
  assert.equal(colliderPreview(cookCollider(model('crate'), { level: 'hull', samples: 16 })).geometry.getAttribute('position').count, 24);
});

test('sidecar: name.collider.json holds the scene spec\'s records, round-trips, is the same bytes twice, and refuses another mesh by name', () => {
  assert.equal(sidecarName('props/chair.glb'), 'props/chair.collider.json');
  assert.equal(sidecarName('rock'), 'rock.collider.json');
  for (const level of LEVELS) {
    const m = model('cup');
    const cooked = cookCollider(m, { level });
    const doc = colliderSidecar(cooked, { name: 'Cup', file: 'cup.glb', density: 500, friction: 0.6 });
    assert.deepEqual([doc.format, doc.version, doc.cooker, doc.source.file, doc.source.hash, doc.options.level], ['three-avbd-collider', 1, { name: 'three-avbd/cook', version: 1, decomposer: null }, 'cup.glb', cooked.source.hash, level]);
    assert.equal(doc.hulls.length, level === 'hull' ? 1 : 0);
    assert.equal('timeMs' in doc.colliders.Cup.report, false, 'times are not content');
    const text = sidecarToJSON(doc);
    assert.equal(text, sidecarToJSON(colliderSidecar(cookCollider(m, { level }), { name: 'Cup', file: 'cup.glb', density: 500, friction: 0.6 })), `${level}: cooked twice, the same bytes`);
    // Its hulls and parts are a scene spec's: they drop into `hulls` and a compound body's parts and validate
    const spec: SceneSpec3D = {
      version: 4, dimension: '3d', name: 'from a sidecar', seed: null, up: 'z', gravity: -9.81, hulls: doc.hulls, constraints: [],
      bodies: [{ shape: 'compound', size: [1, 1, 1], position: [0, 0, 1], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass: 1, inertia: [1, 1, 1], friction: 0.6, radius: 1, compound: { parts: doc.colliders.Cup.parts } }],
    };
    assert.equal(validateSceneSpec(spec), spec);
    assert.deepEqual([doc.colliders.Cup.parts[0].density, doc.colliders.Cup.parts[0].friction], [500, 0.6]);
    // Read back: the same collider (its times zero), and writing it again gives the same text
    const read = readColliderSidecar(text, { source: m });
    const back = read.colliders.Cup;
    assert.equal(JSON.stringify(without(back)), JSON.stringify(without(cooked)), `${level}: round trip`);
    assert.equal(sidecarToJSON(colliderSidecar(back, { name: 'Cup', file: 'cup.glb', density: 500, friction: 0.6 })), text);
    if (level === 'hull') {
      assert.ok(back.hulls[0].vertices instanceof Float32Array);
      assert.deepEqual(back.hulls[0], cooked.hulls[0]);
      assert.equal(back.parts[0].shape === 'hull' && back.parts[0].hull, back.hulls[0]);
    }
    // And it adds to a World as the cooked one does
    assert.deepEqual(JSON.stringify(colliderBody(back, { density: 2 })), JSON.stringify(colliderBody(cooked, { density: 2 })));
    // The parsed object reads as its text does
    assert.deepEqual(readColliderSidecar(JSON.parse(text)).colliders.Cup.frame, back.frame);
    // A different mesh: refused, naming the file
    assert.throws(() => readColliderSidecar(text, { source: model('rock') }), (e: unknown) => e instanceof ColliderSidecarError && e.reason === 'stale' && /for cup\.glb: cooked from a different mesh/.test(e.message));
    const broken = (change: (d: any) => void) => { const d = JSON.parse(text); change(d); return d; }; // eslint-disable-line @typescript-eslint/no-explicit-any
    assert.throws(() => readColliderSidecar(broken((d) => { d.format = 'gltf'; })), (e: unknown) => e instanceof ColliderSidecarError && e.reason === 'format');
    assert.throws(() => readColliderSidecar(broken((d) => { d.version = 2; })), (e: unknown) => e instanceof ColliderSidecarError && e.reason === 'version');
    assert.throws(() => readColliderSidecar(broken((d) => { d.colliders.Cup.parts[0].density = 0; })), (e: unknown) => e instanceof ColliderSidecarError && e.reason === 'invalid' && /colliders\["Cup"\].*density must be above 0/.test(e.message));
    assert.throws(() => readColliderSidecar(broken((d) => { d.colliders.Cup.parts.push(d.colliders.Cup.parts[0]); })), /one part/);
    if (level === 'hull') assert.throws(() => readColliderSidecar(broken((d) => { d.hulls[0].faces[0].verts[0] = 99; })), (e: unknown) => e instanceof ColliderSidecarError && /hulls\[0\]\.faces/.test(e.message));
  }
  assert.throws(() => readColliderSidecar('{'), (e: unknown) => e instanceof ColliderSidecarError && e.reason === 'format');
  assert.throws(() => colliderSidecar(cookCollider(model('crate'), { level: 'box' }), { name: '' }), /pass a name/);
});

test('the cook entry exports these names, and the main entry none of them', async () => {
  assert.deepEqual(Object.keys(cook).sort(), ['COOKER_VERSION', 'COOK_LEVELS', 'ColliderSidecarError', 'SIDECAR_FORMAT', 'SIDECAR_VERSION', 'addCharacterPhysics', 'addCollider', 'addPhysicsMesh', 'bindHairMesh', 'bindSurface', 'bodyMeshGeometry', 'bodyPose', 'bodySize', 'characterMaterial', 'colliderBody', 'colliderGeometry', 'colliderMass', 'colliderPreview', 'colliderSidecar', 'cookCharacter', 'cookCharacterGLB', 'cookCollider', 'cookConvexVolume', 'cookHairGuides', 'cookPhysicsGLB', 'cookRagdoll', 'createHairCards', 'createHairFollowers', 'deformHairMesh', 'fitBoneProxies', 'hairStrands', 'meshMassProperties', 'poolTemplate', 'preparePhysicsMesh', 'readColliderSidecar', 'readPhysicsMesh', 'sidecarName', 'sidecarToJSON']);
  const main = await import('../src/lib/index.ts');
  for (const name of Object.keys(cook)) assert.equal(name in main, false, `${name} is on the main entry`);
  // The package declares the entry beside the others, and the library build emits it
  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.deepEqual(pkg.exports['./cook'], { types: './build/lib/cook.d.ts', import: './build/lib/cook.js' });
  assert.ok((JSON.parse(readFileSync(new URL('../tsconfig.lib.json', import.meta.url), 'utf8').replace(/^\s*\/\/.*$/gm, '')) as { files: string[] }).files.includes('src/lib/cook.ts'));
  // Welding is what makes a generator's mesh closed: unwelded, a box's faces share no edges
  assert.equal(meshMassProperties(new THREE.BoxGeometry(1, 1, 1), { weldTolerance: 0 }).closed, true, 'exact duplicates weld at tolerance 0');
  assert.equal(mergeVertices(new THREE.BoxGeometry(1, 1, 1)).getAttribute('position').count, 24, 'three.js keeps a box\'s corners apart by their normals');
});
