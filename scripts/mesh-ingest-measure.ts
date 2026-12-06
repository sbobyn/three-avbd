// Numbers for docs/MESH_INGEST_DESIGN.md: what each rung of the collider ladder loses on meshes made in code.
// For each mesh: its own volume, centre of mass and inertia (signed tetrahedra), then a fitted box, one convex hull
// (convexHull, 32 vertices at most) and an automatic convex decomposition into at most 16 and at most 8 hulls, each
// against the mesh: volume ratio, how far the mesh pokes out of the collider and the collider out of the mesh
// (sampled, see `outside` and `inside`), centre of mass shift and principal moment error. The decomposition is
// V-HACD as the dev-only Rapier dependency ships it (parry's port, ColliderDesc.convexDecomposition): a measuring
// tool here, not a proposal to depend on it (the design compares the options). CPU only, no GPU device.
//
// Usage: node --experimental-transform-types --no-warnings scripts/mesh-ingest-measure.ts [--json docs/measurements/<file>.json]
// Times are one run on the machine named in the output, with whatever else it was doing; they say nothing about an
// M1 or a GTX 1080.

import { writeFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';
import RAPIER from '@dimforge/rapier3d-compat';
import * as THREE from 'three';
import { ConvexHull } from 'three/addons/math/ConvexHull.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import { composeCompound, type CompoundPart } from '../src/lib/compound.ts';
import { principalInertia } from '../src/lib/inertia.ts';

type V3 = [number, number, number];
interface Mesh { name: string; note: string; positions: Float32Array; indices: Uint32Array }

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const at = (p: ArrayLike<number>, i: number): V3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];

/** A welded, indexed, outward-wound mesh of a three.js geometry (flipped when its signed volume is negative). */
function meshOf(name: string, note: string, geometry: THREE.BufferGeometry): Mesh {
  const bare = new THREE.BufferGeometry();
  bare.setAttribute('position', geometry.getAttribute('position'));
  if (geometry.index) bare.setIndex(geometry.index);
  const welded = mergeVertices(bare, 1e-6);
  const positions = new Float32Array(welded.getAttribute('position').array);
  const kept: number[] = [];
  const index = welded.index!.array;
  for (let i = 0; i < index.length; i += 3) {
    const [a, b, c] = [index[i], index[i + 1], index[i + 2]];
    if (a !== b && b !== c && a !== c) kept.push(a, b, c);
  }
  const indices = new Uint32Array(kept);
  const mesh = { name, note, positions, indices };
  if (massOf(mesh).volume < 0) for (let i = 0; i < indices.length; i += 3) [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
  return mesh;
}

/** Volume, centre of mass and inertia tensor about it (unit density) of a closed mesh: signed tetrahedra from the origin. */
function massOf(mesh: Pick<Mesh, 'positions' | 'indices'>): { volume: number; com: V3; inertia: number[] } {
  let volume = 0;
  const com: V3 = [0, 0, 0];
  const C = [0, 0, 0, 0, 0, 0];
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const a = at(mesh.positions, mesh.indices[t]);
    const b = at(mesh.positions, mesh.indices[t + 1]);
    const c = at(mesh.positions, mesh.indices[t + 2]);
    const det = dot(a, cross(b, c));
    volume += det / 6;
    for (let j = 0; j < 3; j++) com[j] += (det / 24) * (a[j] + b[j] + c[j]);
    const s = (i: number, j: number) => (det / 120) * (a[i] * a[j] + b[i] * b[j] + c[i] * c[j] + (a[i] + b[i] + c[i]) * (a[j] + b[j] + c[j]));
    C[0] += s(0, 0); C[1] += s(1, 1); C[2] += s(2, 2); C[3] += s(0, 1); C[4] += s(0, 2); C[5] += s(1, 2);
  }
  for (let j = 0; j < 3; j++) com[j] /= volume;
  const cxx = C[0] - volume * com[0] * com[0], cyy = C[1] - volume * com[1] * com[1], czz = C[2] - volume * com[2] * com[2];
  const cxy = C[3] - volume * com[0] * com[1], cxz = C[4] - volume * com[0] * com[2], cyz = C[5] - volume * com[1] * com[2];
  return { volume, com, inertia: [cyy + czz, -cxy, -cxz, -cxy, cxx + czz, -cyz, -cxz, -cyz, cxx + cyy] };
}

/** How many edges are not shared by exactly two triangles in opposite directions (0: closed and consistently wound). */
function openEdges(mesh: Mesh): number {
  const seen = new Map<string, number>();
  for (let t = 0; t < mesh.indices.length; t += 3) for (let j = 0; j < 3; j++) {
    const key = `${mesh.indices[t + j]},${mesh.indices[t + (j + 1) % 3]}`;
    seen.set(key, (seen.get(key) ?? 0) + 1);
  }
  let bad = 0;
  for (const [key, n] of seen) {
    const [a, b] = key.split(',');
    if (n !== 1 || seen.get(`${b},${a}`) !== 1) bad++;
  }
  return bad;
}

function closestOnTriangle(p: V3, a: V3, b: V3, c: V3): number {
  // Ericson, Real-Time Collision Detection §5.1.5
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  let q: V3;
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  const vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
  if (d1 <= 0 && d2 <= 0) q = a;
  else if (d3 >= 0 && d4 <= d3) q = b;
  else if (d6 >= 0 && d5 <= d6) q = c;
  else if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]; }
  else if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]; }
  else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / (d4 - d3 + d5 - d6); q = [b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]; }
  else { const k = 1 / (va + vb + vc), v = vb * k, w = vc * k; q = [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]; }
  const d = sub(p, q);
  return Math.sqrt(dot(d, d));
}

/** A hull's vertices and faces back in the frame of the points it was made from. */
function hullInInput(h: HullShape): { verts: V3[]; planes: { n: V3; d: number }[]; faces: number[][] } {
  const [x, y, z, w] = h.rotation;
  const turn = (v: V3): V3 => {
    const t: V3 = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
  };
  const verts: V3[] = [];
  for (let i = 0; i < h.vertices.length / 3; i++) { const v = turn(at(h.vertices, i)); verts.push([v[0] + h.center[0], v[1] + h.center[1], v[2] + h.center[2]]); }
  const planes = h.faces.map((f) => { const n = turn(f.normal); return { n, d: f.d + dot(n, h.center) }; });
  return { verts, planes, faces: h.faces.map((f) => f.verts) };
}

interface Collider { hulls: HullShape[] }

/** Whether `p` is inside a closed mesh: its winding number (the triangles' solid angles over 4π, Van Oosterom and Strackee) is above a half. */
function insideMesh(p: V3, mesh: Mesh): boolean {
  let total = 0;
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const a = sub(at(mesh.positions, mesh.indices[t]), p), b = sub(at(mesh.positions, mesh.indices[t + 1]), p), c = sub(at(mesh.positions, mesh.indices[t + 2]), p);
    const la = Math.sqrt(dot(a, a)), lb = Math.sqrt(dot(b, b)), lc = Math.sqrt(dot(c, c));
    total += 2 * Math.atan2(dot(a, cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb);
  }
  return total > 2 * Math.PI;
}

/**
 * `outside` (the mesh beyond the collider): the farthest a mesh vertex is outside every hull, as the least over the
 * hulls of its greatest plane distance (exact over a face, a lower bound past an edge or corner). `inside` (the
 * collider beyond the mesh): the farthest a sample of a hull's surface (its vertices, face centroids and edge
 * midpoints) that lies outside the mesh is from the mesh's surface: filled hollows and corners. Samples inside the
 * mesh (the cuts between neighbouring hulls) do not count. Both in the mesh's units, both sampled, not exact.
 */
function errors(mesh: Mesh, collider: Collider): { outside: number; inside: number } {
  const parts = collider.hulls.map(hullInInput);
  let outside = 0;
  for (let i = 0; i < mesh.positions.length / 3; i++) {
    const p = at(mesh.positions, i);
    let best = Infinity;
    for (const part of parts) {
      let worst = -Infinity;
      for (const pl of part.planes) worst = Math.max(worst, dot(pl.n, p) - pl.d);
      best = Math.min(best, worst);
    }
    outside = Math.max(outside, best);
  }
  let inside = 0;
  parts.forEach((part) => {
    const samples: V3[] = [...part.verts];
    for (const f of part.faces) {
      const c: V3 = [0, 0, 0];
      f.forEach((v, j) => {
        const a = part.verts[v], b = part.verts[f[(j + 1) % f.length]];
        samples.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]);
        for (let m = 0; m < 3; m++) c[m] += a[m] / f.length;
      });
      samples.push(c);
    }
    for (const p of samples) {
      if (insideMesh(p, mesh)) continue;
      let d = Infinity;
      for (let t = 0; t < mesh.indices.length; t += 3) d = Math.min(d, closestOnTriangle(p, at(mesh.positions, mesh.indices[t]), at(mesh.positions, mesh.indices[t + 1]), at(mesh.positions, mesh.indices[t + 2])));
      inside = Math.max(inside, d);
    }
  });
  return { outside: Math.max(0, outside), inside };
}

const round = (v: number, digits = 4) => Number(v.toFixed(digits));

function report(mesh: Mesh, level: string, parts: CompoundPart[], hulls: HullShape[], ms: number, extra: Record<string, unknown> = {}) {
  const own = massOf(mesh);
  const ownMoments = principalInertia(own.inertia).moments.slice().sort((a, b) => a - b);
  // More parts than a compound holds: volume only (composeCompound refuses them, as addCompound would)
  const composed = parts.length <= 16 ? composeCompound(parts, { density: 1 }, level) : null;
  const volume = composed ? composed.volume : hulls.reduce((sum, h) => sum + h.volume, 0);
  const moments = composed ? composed.moments.slice().sort((a, b) => a - b) : null;
  const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < mesh.positions.length; i++) { lo[i % 3] = Math.min(lo[i % 3], mesh.positions[i]); hi[i % 3] = Math.max(hi[i % 3], mesh.positions[i]); }
  const diagonal = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const e = hulls.length ? errors(mesh, { hulls }) : { outside: NaN, inside: NaN };
  const shift = composed ? Math.hypot(...sub(composed.centerOfMass, own.com)) : NaN;
  return {
    mesh: mesh.name, level, parts: parts.length, fitsOneCompound: parts.length <= 16,
    hullVertices: hulls.map((h) => h.vertices.length / 3),
    volumeRatio: round(volume / own.volume, 3),
    // Density scaled so the collider weighs what the mesh does (what a cook would write as massProperties' source)
    momentErrorAtEqualMass: moments ? round(Math.max(...moments.map((m, i) => Math.abs((m / volume) / (ownMoments[i] / own.volume) - 1))), 3) : NaN,
    comShiftOverDiagonal: round(shift / diagonal),
    outsideOverDiagonal: round(e.outside / diagonal), insideOverDiagonal: round(e.inside / diagonal),
    ms: round(ms, 1), ...extra,
  };
}

/** The box of the mesh's vertices along its principal axes (the cheapest fitted primitive). */
function fittedBox(mesh: Mesh): CompoundPart {
  const own = massOf(mesh);
  const { rotation } = principalInertia(own.inertia);
  const q = new THREE.Quaternion(...rotation);
  const inverse = q.clone().invert();
  const lo = new THREE.Vector3(Infinity, Infinity, Infinity), hi = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  const v = new THREE.Vector3();
  for (let i = 0; i < mesh.positions.length / 3; i++) { v.set(...at(mesh.positions, i)).applyQuaternion(inverse); lo.min(v); hi.max(v); }
  const centre = lo.clone().add(hi).multiplyScalar(0.5).applyQuaternion(q);
  return { shape: 'box', size: [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z], position: [centre.x, centre.y, centre.z], rotation };
}

function decompose(mesh: Mesh, maxConvexHulls: number, resolution: number): { hulls: HullShape[]; raw: number[]; ms: number } {
  const t0 = performance.now();
  const desc = RAPIER.ColliderDesc.convexDecomposition(mesh.positions, mesh.indices, { maxConvexHulls, resolution });
  const ms = performance.now() - t0;
  if (!desc) return { hulls: [], raw: [], ms };
  const compound = desc.shape as RAPIER.Compound;
  const hulls: HullShape[] = [];
  const raw: number[] = [];
  compound.shapes.forEach((shape, i) => {
    const points = (shape as RAPIER.ConvexPolyhedron).vertices;
    const p = compound.positions[i], r = compound.rotations[i];
    const q = new THREE.Quaternion(r.x, r.y, r.z, r.w);
    const moved: number[] = [];
    const v = new THREE.Vector3();
    for (let k = 0; k < points.length; k += 3) { v.set(points[k], points[k + 1], points[k + 2]).applyQuaternion(q); moved.push(v.x + p.x, v.y + p.y, v.z + p.z); }
    raw.push(points.length / 3);
    const hull = convexHull(moved);
    if (hull) hulls.push(hull);
  });
  return { hulls, raw, ms };
}

// --- Meshes, all made here ---------------------------------------------------------------------------

function meshes(): Mesh[] {
  const lShape = new THREE.Shape([new THREE.Vector2(0, 0), new THREE.Vector2(1, 0), new THREE.Vector2(1, 0.25), new THREE.Vector2(0.25, 0.25), new THREE.Vector2(0.25, 1), new THREE.Vector2(0, 1)]);
  const cup: THREE.Vector2[] = [new THREE.Vector2(0, 0)];
  for (const [r, y] of [[0.4, 0], [0.45, 0.9], [0.4, 0.9], [0.36, 0.08]]) cup.push(new THREE.Vector2(r, y));
  cup.push(new THREE.Vector2(0, 0.08));
  const rock = new THREE.IcosahedronGeometry(0.5, 12);
  const p = rock.getAttribute('position');
  const v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    const bump = 1 + 0.12 * Math.sin(5 * v.x + 1) * Math.cos(4 * v.y) + 0.08 * Math.sin(7 * v.z + 2 * v.x);
    p.setXYZ(i, v.x * 0.5 * bump, v.y * 0.35 * bump, v.z * 0.45 * bump);
  }
  return [
    meshOf('rock', 'a bumpy ellipsoid, nearly convex', rock),
    meshOf('bracket', 'an L extruded 0.4 deep: one concave corner', new THREE.ExtrudeGeometry(lShape, { depth: 0.4, bevelEnabled: false })),
    meshOf('torus', 'a ring, R 0.5 r 0.18: a hole through it', new THREE.TorusGeometry(0.5, 0.18, 16, 48)),
    meshOf('cup', 'a lathed cup with a 4-5 cm wall: a cavity', new THREE.LatheGeometry(cup, 48)),
  ];
}

await RAPIER.init();
const rows: ReturnType<typeof report>[] = [];
const inputs: Record<string, unknown>[] = [];
for (const mesh of meshes()) {
  const own = massOf(mesh);
  // The uncapped hull's vertex count (three.js's ConvexHull: triangles, so a vertex on a flat face counts)
  const points: THREE.Vector3[] = [];
  for (let i = 0; i < mesh.positions.length / 3; i++) points.push(new THREE.Vector3(...at(mesh.positions, i)));
  const used = new Set<unknown>();
  for (const face of new ConvexHull().setFromPoints(points).faces) { let e = face.edge; do { used.add(e.head().point); e = e.next; } while (e !== face.edge); }
  inputs.push({ mesh: mesh.name, note: mesh.note, vertices: mesh.positions.length / 3, triangles: mesh.indices.length / 3, openEdges: openEdges(mesh), volume: round(own.volume, 5), uncappedHullVertices: used.size });
  rows.push(report(mesh, 'box', [fittedBox(mesh)], [], 0));
  let t0 = performance.now();
  const full = convexHull(mesh.positions)!;
  rows.push(report(mesh, 'hull', [{ shape: 'hull', hull: full }], [full], performance.now() - t0));
  for (const [limit, resolution] of [[8, 64], [16, 64], [16, 128]]) {
    t0 = performance.now();
    const { hulls, raw, ms } = decompose(mesh, limit, resolution);
    if (hulls.length === 0) { console.error(`${mesh.name}: decomposition into ${limit} gave no hulls`); continue; }
    rows.push(report(mesh, `decompose, asked ≤${limit} (voxels ${resolution})`, hulls.map((hull) => ({ shape: 'hull', hull })), hulls, performance.now() - t0, { decomposeMs: round(ms, 1), verticesBeforeCap: raw }));
  }
}

const out = {
  script: 'scripts/mesh-ingest-measure.ts', date: new Date().toISOString(), machine: `${cpus()[0].model} (${cpus().length} threads)`, node: process.version,
  loadAverage: loadavg().map((l) => round(l, 2)), rapier: '@dimforge/rapier3d-compat 0.21.0 (ColliderDesc.convexDecomposition)', inputs, rows,
};
console.table(inputs);
console.table(rows.map(({ hullVertices, ...row }) => ({ ...row, maxHullVertices: Math.max(0, ...hullVertices), verticesBeforeCap: 'verticesBeforeCap' in row ? Math.max(...(row.verticesBeforeCap as number[])) : '' })));
const json = process.argv.indexOf('--json');
if (json >= 0) writeFileSync(process.argv[json + 1], JSON.stringify(out, null, 1) + '\n');
