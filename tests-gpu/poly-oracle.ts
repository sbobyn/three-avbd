// The f64 oracle of geometryContacts' box and hull code (STE-3343 WC-6, ../src/avbd3d/gpu/wgsl-geometry-poly.ts),
// moved here from box-hull-mesh.gpu.test.ts unchanged so the heightfield cases (heightfield-box-hull.gpu.test.ts, WC-8)
// use the same one; plus the hulls those tests drop. Not a test file (the GPU tests are *.gpu.test.ts).
// Changed with the shader 2026-12-04 (STE-3343): a triangle face with no point takes the shape's vertices behind it
// and inside its side planes, and triangle-face points are keyed by identity (triKey), not by clip index.
// Heightfield columns (STE-3747, 2026-12-04, ../src/avbd3d/gpu/wgsl-heightfield-columns.ts): OracleMesh.columns.

import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import type { CookedMesh } from '../src/queries/mesh-cook.ts';
import type { Body, Quat, Vec3, World } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';

type V = ArrayLike<number>;
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V, b: V): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: V, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V): Vec3 => scale(a, 1 / norm(a));
const angle = (a: V, b: V) => Math.acos(Math.min(1, Math.max(-1, dot(a, b) / (norm(a) * norm(b)))));
const f32 = (a: V): Vec3 => [Math.fround(a[0]), Math.fround(a[1]), Math.fround(a[2])];
/** v turned by unit quaternion q (x, y, z, w), and by its inverse. */
const turn = (q: V, v: V): Vec3 => {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q[3])), cross(q, t));
};
const unturn = (q: V, v: V): Vec3 => turn([-q[0], -q[1], -q[2], q[3]], v);
/** a then b: the rotation b followed by a. */
const turn4 = (a: V, b: V): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const conj = (q: V): Quat => [-q[0], -q[1], -q[2], q[3]];

/** A hull body whose principal frame is at `centre`, turned by `rotation` (addHull places the points' frame). */
export function addHullAt(world: World, shape: HullShape, centre: V, rotation: Quat, options: Record<string, unknown> = {}): Body {
  const q = turn4(rotation, conj(shape.rotation));
  return world.addHull({ shape, position: sub(centre, turn(q, shape.center)), rotation: q, ...options })!;
}

/** Hulls of several shapes: a tetrahedron, an octahedron, a hexagonal prism and an irregular 20-point hull. */
export function hullPoints(): Record<string, number[]> {
  const rand = random(7);
  const prism: number[] = [];
  for (let k = 0; k < 6; k++) for (const y of [-0.6, 0.6]) prism.push(Math.cos((k * Math.PI) / 3), y, Math.sin((k * Math.PI) / 3));
  const irregular: number[] = [];
  for (let k = 0; k < 20; k++) {
    const u = unit([rand() - 0.5, rand() - 0.5, rand() - 0.5]);
    irregular.push(u[0], 0.7 * u[1], 0.9 * u[2]);
  }
  return {
    tetrahedron: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    octahedron: [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1],
    prism,
    irregular,
  };
}
export const hullOf = (points: number[], s: number): HullShape => convexHull(points.map((x) => x * s))!;

// --- The oracle (f64): a box or hull against every triangle, by the rules of wgsl-geometry-poly.ts --------------------

export const TRI_FACE = 1, SHAPE_FACE = 16, EDGE = 30;
export const PLANE_EPS = 1e-5, AXIS_EPS = 1e-6, SUPPORT_TIE = 1e-4, SAME_POINT = 1e-3, DEEPEST_MARGIN = 1e-4, FRONT = 0.01, SLOTS = 4, CAP = 64, THICKNESS = 0.1, OBB_PAD = 1e-4;
export const MERGE_COS = Math.cos((5 * Math.PI) / 180);
export const ACTIVE_EDGE_0 = 1, ACTIVE_VERTEX_0 = 8, DOUBLE_SIDED = 64;
export const BOX_FACE_VERTS = [1, 3, 7, 5, 0, 2, 6, 4, 2, 3, 7, 6, 0, 1, 5, 4, 4, 5, 7, 6, 0, 1, 3, 2];
export const BOX_EDGES = [[0, 1, 3, 5], [2, 3, 2, 5], [4, 5, 3, 4], [6, 7, 2, 4], [0, 2, 1, 5], [1, 3, 0, 5], [4, 6, 1, 4], [5, 7, 0, 4], [0, 4, 1, 3], [1, 5, 0, 3], [2, 6, 1, 2], [3, 7, 0, 2]];

export interface Poly { verts: Vec3[]; faces: { n: Vec3; d: number; verts: number[] }[]; edges: number[][]; h: Vec3; clip: number }

export function boxPoly(size: V, clip: number): Poly {
  const h = scale(f32(size), 0.5);
  const verts = Array.from({ length: 8 }, (_, v): Vec3 => [v & 1 ? h[0] : -h[0], v & 2 ? h[1] : -h[1], v & 4 ? h[2] : -h[2]]);
  const faces = Array.from({ length: 6 }, (_, f) => {
    const n: Vec3 = [0, 0, 0];
    n[f >> 1] = f & 1 ? -1 : 1;
    return { n, d: h[f >> 1], verts: BOX_FACE_VERTS.slice(4 * f, 4 * f + 4) };
  });
  return { verts, faces, edges: BOX_EDGES, h, clip };
}

export function hullPoly(shape: HullShape): Poly {
  const verts = Array.from({ length: shape.vertices.length / 3 }, (_, v): Vec3 => [shape.vertices[3 * v], shape.vertices[3 * v + 1], shape.vertices[3 * v + 2]]);
  return { verts, faces: shape.faces.map((f) => ({ n: f32(f.normal), d: Math.fround(f.d), verts: f.verts })), edges: shape.edges, h: scale(f32(shape.size), 0.5), clip: 40 };
}

/** Sutherland-Hodgman to dot(pn, x) <= offset, as polyClip. */
export function clipPoly(poly: Vec3[], pn: V, offset: number, capacity: number): Vec3[] {
  if (!poly.length) return poly;
  const out: Vec3[] = [];
  let a = poly[poly.length - 1];
  let da = dot(pn, a) - offset;
  for (const b of poly) {
    const db = dot(pn, b) - offset;
    if ((da <= PLANE_EPS) !== (db <= PLANE_EPS)) {
      const t = Math.abs(da - db) > AXIS_EPS ? Math.min(1, Math.max(0, da / (da - db))) : 0;
      if (out.length < capacity) out.push(add(a, scale(sub(b, a), t)));
    }
    if (db <= PLANE_EPS && out.length < capacity) out.push(b);
    a = b;
    da = db;
  }
  return out;
}

export interface TriPoint { q: Vec3; w: Vec3; key: number }
/** near: a decision within f32 reach of its threshold (f32 may take the other branch: the body is counted, not compared). */
export interface TriHit { n: Vec3; points: TriPoint[]; near: boolean }

export const obbTouches = (a: V, b: V, c: V, h: V) => {
  for (let k = 0; k < 3; k++) if (Math.min(a[k], b[k], c[k]) > h[k] || Math.max(a[k], b[k], c[k]) < -h[k]) return false;
  const n = cross(sub(b, a), sub(c, a));
  return Math.abs(dot(n, a)) <= Math.abs(n[0]) * h[0] + Math.abs(n[1]) * h[1] + Math.abs(n[2]) * h[2];
};

/** polyTriKey: a shape vertex's feature TRI_FACE + v mod 15, a clipped point's one of SHAPE_FACE's 14, the next free one when taken. */
export function triKey(vertex: boolean, id: number, used: Set<number>): number {
  const lo = vertex ? TRI_FACE : SHAPE_FACE, span = vertex ? 15 : 14;
  let h = id % span;
  for (let k = 0; k < span && used.has(lo + h); k++) h = (h + 1) % span;
  used.add(lo + h);
  return lo + h;
}

/** One triangle (shape frame) against the shape: the rules of polyTriangle. */
export function polyTriangle(P: Poly, a: Vec3, b: Vec3, c: Vec3, flags: number, meshDouble: boolean, thickness: number, tri: number, bias: boolean): TriHit | null {
  const cr = cross(sub(b, a), sub(c, a));
  const len = norm(cr);
  if (!(len > 0)) return null;
  let nf = scale(cr, 1 / len);
  let s = -dot(a, nf);
  let near = false;
  const close = (x: number, eps = 1e-5) => { if (Math.abs(x) < eps) near = true; };
  if ((meshDouble || flags & DOUBLE_SIDED) && s < 0) { nf = scale(nf, -1); s = -s; }
  close(s + thickness, 1e-6);
  if (s < -thickness) return null;
  const tv = [a, b, c];
  let low = Infinity, deepest = 0;
  P.verts.forEach((v, i) => { const d = dot(v, nf); if (d < low) { low = d; deepest = i; } });
  const triSep = low - dot(a, nf);
  close(triSep);
  if (triSep > 0) return null;
  let faceSep = -Infinity, face = 0, second = -Infinity;
  for (let f = 0; f < P.faces.length; f++) {
    const { n, d } = P.faces[f];
    const sep = Math.min(dot(a, n), dot(b, n), dot(c, n)) - d;
    close(sep);
    if (sep > 0) return null;
    close(dot(n, nf) - FRONT, 1e-6);
    if (!(dot(n, nf) < FRONT)) continue;
    if (sep > faceSep) { second = faceSep; faceSep = sep; face = f; } else second = Math.max(second, sep);
  }
  let separated = false;
  let edgeSep = -Infinity, edgeValid = false, edgeShape = 0, edgeTri = 0, edgeN: Vec3 = [0, 0, 0], edgeSecond = -Infinity;
  for (let j = 0; j < 3; j++) {
    const active = (flags & (ACTIVE_EDGE_0 << j)) !== 0;
    const o = tv[j];
    const e = sub(tv[(j + 1) % 3], o);
    let out = cross(e, nf);
    if (dot(out, sub(tv[(j + 2) % 3], o)) > 0) out = scale(out, -1);
    P.edges.forEach((E, i) => {
      const na = P.faces[E[2]].n, nb = P.faces[E[3]].n;
      const da = dot(na, e), db = dot(nb, e);
      if (!(da * db < 0)) return;
      const x = add(scale(na, Math.abs(db)), scale(nb, Math.abs(da)));
      if (!(dot(x, out) < 0)) return;
      const pa = P.verts[E[0]];
      const de = sub(P.verts[E[1]], pa);
      let n = cross(de, e);
      const l = norm(n);
      if (l < 1e-5 * norm(de) * norm(e)) return;
      n = scale(n, 1 / l);
      if (dot(n, x) < 0) n = scale(n, -1);
      const sep = dot(n, sub(o, pa));
      close(sep);
      if (sep > 0) separated = true;
      if (!active) return;
      close(dot(n, nf) - FRONT, 1e-6);
      if (!(dot(n, nf) < FRONT)) return;
      if (sep > edgeSep) { edgeSecond = edgeSep; edgeSep = sep; edgeValid = true; edgeShape = i; edgeTri = j; edgeN = n; } else edgeSecond = Math.max(edgeSecond, sep);
    });
  }
  if (separated) return null;
  let shapeFace = bias ? faceSep > 0.95 * triSep + 0.01 : 0.95 * faceSep > triSep + 0.01;
  close(bias ? faceSep - (0.95 * triSep + 0.01) : 0.95 * faceSep - (triSep + 0.01));
  if (shapeFace) {
    close(faceSep - second);
    const nl = P.faces[face].n;
    const ds = tv.map((p) => dot(p, nl));
    const lo = Math.min(...ds);
    const at = ds.map((x) => x <= lo + SUPPORT_TIE);
    ds.forEach((x) => close(x - (lo + SUPPORT_TIE), 1e-6));
    const count = at.filter(Boolean).length;
    if (count === 1) shapeFace = (flags & (ACTIVE_VERTEX_0 << at.indexOf(true))) !== 0;
    else if (count === 2) shapeFace = (flags & (ACTIVE_EDGE_0 << ((at.indexOf(false) + 1) % 3))) !== 0;
  }
  const faceRef = shapeFace ? faceSep : triSep;
  const edgeWins = edgeValid && (bias ? edgeSep > 0.95 * faceRef + 0.01 : 0.95 * edgeSep > faceRef + 0.01);
  if (edgeValid) close(bias ? edgeSep - (0.95 * faceRef + 0.01) : 0.95 * edgeSep - (faceRef + 0.01));
  const edgeHit = (): TriHit => {
    close(edgeSep - edgeSecond);
    const E = P.edges[edgeShape];
    const p0 = P.verts[E[0]], d1 = sub(P.verts[E[1]], p0), q0 = tv[edgeTri], d2 = sub(tv[(edgeTri + 1) % 3], q0);
    const r = sub(p0, q0);
    const A = dot(d1, d1), EE = dot(d2, d2), F = dot(d2, r), C = dot(d1, r), B = dot(d1, d2);
    const denom = A * EE - B * B;
    let s1 = 0;
    if (Math.abs(denom) > AXIS_EPS * A * EE) s1 = Math.min(1, Math.max(0, (B * F - C * EE) / denom));
    let t = (B * s1 + F) / Math.max(EE, AXIS_EPS);
    if (t < 0) { t = 0; s1 = Math.min(1, Math.max(0, -C / Math.max(A, AXIS_EPS))); }
    else if (t > 1) { t = 1; s1 = Math.min(1, Math.max(0, (B - C) / Math.max(A, AXIS_EPS))); }
    return { n: scale(edgeN, -1), points: [{ q: add(p0, scale(d1, s1)), w: add(q0, scale(d2, t)), key: (tri << 5) | EDGE }], near };
  };
  if (edgeWins) return edgeHit();
  let hit: TriHit | null = null;
  if (shapeFace) {
    const { n: nl, d, verts } = P.faces[face];
    let poly: Vec3[] = [a, b, c];
    const centre = scale(verts.reduce<Vec3>((m, v) => add(m, P.verts[v]), [0, 0, 0]), 1 / verts.length);
    for (let j = 0; j < verts.length && poly.length; j++) {
      const v0 = P.verts[verts[j]], v1 = P.verts[verts[(j + 1) % verts.length]];
      let sd = cross(sub(v1, v0), nl);
      const l = norm(sd);
      if (l < AXIS_EPS) continue;
      sd = scale(sd, 1 / l);
      if (dot(sd, sub(centre, v0)) > 0) sd = scale(sd, -1);
      poly = clipPoly(poly, sd, dot(sd, v0), P.clip);
    }
    const points: TriPoint[] = [];
    poly.forEach((p, i) => {
      const dist = dot(nl, p) - d;
      close(dist - PLANE_EPS, 1e-6);
      if (dist <= PLANE_EPS) points.push({ q: sub(p, scale(nl, dist)), w: p, key: (tri << 5) | (SHAPE_FACE + Math.min(i, 13)) });
    });
    if (points.length) hit = { n: scale(nl, -1), points, near };
  } else {
    let inc = 0, least = Infinity;
    P.faces.forEach((f, i) => {
      if (!f.verts.includes(deepest)) return;
      const d = dot(f.n, nf);
      if (d < least) { least = d; inc = i; }
    });
    let poly = P.faces[inc].verts.slice(0, P.clip).map((v) => P.verts[v]);
    for (let k = 0; k < 3 && poly.length; k++) {
      const o = tv[k];
      let m = unit(cross(sub(tv[(k + 1) % 3], o), nf));
      if (dot(m, sub(tv[(k + 2) % 3], o)) > 0) m = scale(m, -1);
      poly = clipPoly(poly, m, dot(m, o), P.clip);
    }
    const off = dot(a, nf);
    const points: TriPoint[] = [];
    // Keyed by identity (triKey): the shape's vertices first, then the clipped points
    const used = new Set<number>();
    const id = (p: Vec3) => P.faces[inc].verts.find((v) => P.verts[v][0] === p[0] && P.verts[v][1] === p[1] && P.verts[v][2] === p[2]);
    for (const round of [0, 1]) {
      poly.forEach((p, i) => {
        const dist = dot(p, nf) - off;
        if (round === 0) close(dist - PLANE_EPS, 1e-6);
        if (dist > PLANE_EPS) return;
        const v = id(p);
        if ((v !== undefined) !== (round === 0)) return;
        points.push({ q: p, w: sub(p, scale(nf, dist)), key: (tri << 5) | triKey(v !== undefined, v ?? inc * P.clip + i, used) });
      });
    }
    if (points.length) hit = { n: nf, points, near };
  }
  if (!hit && edgeValid && edgeSep >= faceRef) return edgeHit();
  if (!hit && !shapeFace) {
    // The triangle's face found no point: the shape's vertices behind it and inside its side planes (2026-12-04)
    const sides = [0, 1, 2].map((k) => {
      const o = tv[k];
      let m = unit(cross(sub(tv[(k + 1) % 3], o), nf));
      if (dot(m, sub(tv[(k + 2) % 3], o)) > 0) m = scale(m, -1);
      return { m, d: dot(m, o) };
    });
    const off = dot(a, nf);
    const points: TriPoint[] = [];
    const used = new Set<number>();
    for (const [v, p] of P.verts.entries()) {
      const dist = dot(p, nf) - off;
      close(dist - PLANE_EPS, 1e-6);
      if (dist > PLANE_EPS) continue;
      sides.forEach(({ m, d }) => close(dot(m, p) - d - PLANE_EPS, 1e-6));
      if (sides.some(({ m, d }) => dot(m, p) - d > PLANE_EPS)) continue;
      points.push({ q: p, w: sub(p, scale(nf, dist)), key: (tri << 5) | triKey(true, v, used) });
    }
    if (points.length) hit = { n: nf, points, near };
  }
  if (hit) hit.near = near;
  return hit;
}

export interface Slot { n: Vec3; depth: number; t1: Vec3; t2: Vec3; pts: (TriPoint & { score: number })[]; all: { depth: number; n: Vec3 }[]; scoreTie: boolean }
export interface OracleContact { key: number; n: Vec3; depth: number; onMesh: Vec3; tie: boolean }

/** orthonormal() of the prelude: t1 from n. */
export const tangents = (n: Vec3): [Vec3, Vec3] => {
  const t1 = unit(Math.abs(n[0]) > Math.abs(n[2]) ? [-n[1], n[0], 0] : [0, -n[2], n[1]]);
  return [t1, cross(n, t1)];
};

/**
 * Every contact geometryContacts would stage for the shape (pose: centre c and rotation q of the shape in the mesh's
 * frame), triangles in order: the walk's candidates in the shape's padded box, at most CAP.
 */
/**
 * The triangles the oracle walks: a cooked mesh's, or a heightfield's in id order (solid: not a hole). `solidBelow`: a
 * heightfield in a World with solidHeightfields (the default since 2026-12-04, STE-3730, wgsl-solid-heightfields.ts):
 * a shape is let go only once its centre is past its half diagonal behind a triangle; absent (meshes, and heightfields
 * with `solidHeightfields: false`), past its smallest half extent capped at THICKNESS. `columns`: a heightfield (up its
 * +y) in a World with `solidHeightfields: 'columns'` (with `solidBelow`): the walk's box reaches the heightfield's top,
 * and a triangle that gave no point (its box missing the shape's included) gives its face to the shape's vertices in
 * its column and behind its plane (columnHit).
 */
export type OracleMesh = Pick<CookedMesh, 'triangleCount' | 'doubleSided'> & { vertices: ArrayLike<number>; triangles: ArrayLike<number>; solid?: (t: number) => boolean; solidBelow?: boolean; columns?: boolean };

/** polyColumn: the shape's vertices in the column of triangle (a, b, c) along `up` and behind its plane (shape frame). */
export function columnHit(P: Poly, a: Vec3, b: Vec3, c: Vec3, up: Vec3, tri: number): TriHit | null {
  const cr = cross(sub(b, a), sub(c, a));
  if (!(norm(cr) > 0)) return null;
  const nf = unit(cr);
  const tv = [a, b, c];
  let near = false;
  const sides: { m: Vec3; d: number }[] = [];
  for (let k = 0; k < 3; k++) {
    const o = tv[k];
    const m0 = cross(sub(tv[(k + 1) % 3], o), up);
    if (!(norm(m0) > 0)) return null;
    let m = unit(m0);
    if (dot(m, sub(tv[(k + 2) % 3], o)) > 0) m = scale(m, -1);
    sides.push({ m, d: dot(m, o) });
  }
  const off = dot(a, nf);
  const points: TriPoint[] = [];
  const used = new Set<number>();
  for (const [v, p] of P.verts.entries()) {
    const dist = dot(p, nf) - off;
    if (Math.abs(dist - PLANE_EPS) < 1e-6) near = true;
    if (dist > PLANE_EPS) continue;
    if (sides.some(({ m, d }) => Math.abs(dot(m, p) - d - PLANE_EPS) < 1e-6)) near = true;
    if (sides.some(({ m, d }) => dot(m, p) - d > PLANE_EPS)) continue;
    points.push({ q: p, w: sub(p, scale(nf, dist)), key: (tri << 5) | triKey(true, v, used) });
  }
  return points.length ? { n: nf, points, near } : null;
}

export function oracle(mesh: OracleMesh, P: Poly, c: Vec3, q: Quat, bias: boolean) {
  const v = (i: number): Vec3 => unturn(q, sub([mesh.vertices[4 * i], mesh.vertices[4 * i + 1], mesh.vertices[4 * i + 2]], c));
  const thickness = mesh.solidBelow ? Math.hypot(...P.h) : Math.min(P.h[0], P.h[1], P.h[2], THICKNESS);
  const he = add(P.h, scale([1, 1, 1], OBB_PAD * (1 + Math.max(...P.h))));
  const slots: Slot[] = [];
  let merged = false, near = false, tested = 0, truncated = false;
  // The walk's box: the padded box turned into the mesh's frame
  const ext = [0, 1, 2].map((k) => [0, 1, 2].reduce((sum, j) => sum + Math.abs(turn(q, [j === 0 ? he[0] : 0, j === 1 ? he[1] : 0, j === 2 ? he[2] : 0])[k]), 0));
  const raw = (i: number): Vec3 => [mesh.vertices[4 * i], mesh.vertices[4 * i + 1], mesh.vertices[4 * i + 2]];
  // Columns: the walk's box up to the heightfield's top; its up in the shape's frame
  let top = -Infinity;
  if (mesh.columns) for (let i = 1; i < mesh.vertices.length; i += 4) top = Math.max(top, mesh.vertices[i]);
  const up = unturn(q, [0, 1, 0]);
  for (let t = 0; t < mesh.triangleCount; t++) {
    if (mesh.solid && !mesh.solid(t)) continue;
    const m = [0, 1, 2].map((k) => raw(mesh.triangles[4 * t + k]));
    let inWalk = true;
    for (let k = 0; k < 3; k++) {
      const hi = k === 1 && mesh.columns ? Math.max(c[k] + ext[k], top) : c[k] + ext[k];
      const gap = Math.max(Math.min(m[0][k], m[1][k], m[2][k]) - hi, c[k] - ext[k] - Math.max(m[0][k], m[1][k], m[2][k]));
      if (gap > 0) inWalk = false;
      if (Math.abs(gap) < 1e-5) near = true;
    }
    if (!inWalk) continue;
    const [a, b, cc] = [0, 1, 2].map((k) => v(mesh.triangles[4 * t + k]));
    let hit: TriHit | null = null;
    if (obbTouches(a, b, cc, he)) {
      if (tested >= CAP) { truncated = true; break; }
      tested++;
      hit = polyTriangle(P, a, b, cc, mesh.triangles[4 * t + 3], mesh.doubleSided, thickness, t, bias);
    }
    if (!hit && mesh.columns) hit = columnHit(P, a, b, cc, up, t);
    if (!hit) continue;
    near ||= hit.near;
    let best = 0, bestDot = -2;
    slots.forEach((s, i) => { const x = dot(s.n, hit.n); if (x > bestDot) { bestDot = x; best = i; } });
    let slot: Slot;
    if (!slots.length || (bestDot < MERGE_COS && slots.length < SLOTS)) {
      const [t1, t2] = tangents(hit.n);
      slots.push(slot = { n: hit.n, depth: -Infinity, t1, t2, pts: [], all: [], scoreTie: false });
    } else {
      slot = slots[best];
      if (bestDot < MERGE_COS) merged = true;
    }
    if (Math.abs(bestDot - MERGE_COS) < 1e-6) near = true;
    for (const p of hit.points) {
      const depth = dot(sub(p.w, p.q), hit.n);
      slot.all.push({ depth, n: hit.n });
      if (!slot.pts[4] || depth > slot.depth || (depth === slot.depth && p.key < slot.pts[4].key)) { slot.depth = depth; slot.n = hit.n; slot.pts[4] = { ...p, score: depth }; }
      const dirs = [slot.t1, slot.t2, scale(slot.t1, -1), scale(slot.t2, -1)];
      for (let k = 0; k < 4; k++) {
        const score = dot(p.q, dirs[k]) + 1e-3 * dot(p.q, dirs[(k + 1) % 4]);
        const cur = slot.pts[k];
        if (cur && norm(sub(cur.q, p.q)) > SAME_POINT && Math.abs(score - cur.score) < 1e-5) slot.scoreTie = true;
        if (!cur || score > cur.score || (score === cur.score && p.key < cur.key)) slot.pts[k] = { ...p, score };
      }
    }
  }
  const contacts: OracleContact[] = [];
  let scoreTie = false;
  for (const s of slots) {
    scoreTie ||= s.scoreTie;
    const tie = s.all.some((x) => x.depth >= s.depth - 1e-4 && angle(x.n, s.n) > 1e-4);
    const kept: TriPoint[] = [];
    for (const p of s.pts.slice(0, 4)) if (!kept.some((k) => norm(sub(k.q, p.q)) <= SAME_POINT)) kept.push(p);
    // The deepest only when clearly deeper than every extreme kept (a face lying flat: all as deep)
    const along = (p: TriPoint) => dot(sub(p.w, p.q), s.n);
    const margin = along(s.pts[4]) - Math.max(...kept.map(along)) - DEEPEST_MARGIN;
    if (Math.abs(margin) < 1e-5) near = true;
    if (margin > 0 && !kept.some((k) => norm(sub(k.q, s.pts[4].q)) <= SAME_POINT)) kept.push(s.pts[4]);
    for (const p of kept) {
      const along = dot(sub(p.q, p.w), s.n);
      contacts.push({ key: p.key, n: s.n, depth: -along, onMesh: sub(p.q, scale(s.n, along)), tie });
    }
  }
  return { contacts, manifolds: slots.length, merged, near, truncated, scoreTie };
}
