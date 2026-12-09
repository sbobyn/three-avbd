// Cloth self-contact diagnostics (STE-3691, docs/SELF_CONTACT_DESIGN.md §13): measurements only, no library change.
// Headless Dawn on this machine only (an M4 Max when this was written): nothing here is a claim for the M1 or the
// GTX 1080. Run it under the GPU quiet lock (a wrapper that holds it); it does not take the lock itself.
//
// Parts (`--parts`, default all):
//   passes   the 10K hanging cloth of scripts/nedo-bench.ts with self-contact τ 4 mm and edge–edge rows ('hash'),
//            stepped 1 s; then the mesh passes replayed from that state, each in its own compute pass with
//            timestamps (meshTravel, meshCandidates and the six edge–edge passes), `--repeats` times, p50 each. With
//            the longest edge, the hash cell and, on the CPU from the same positions, the edges each edge tests.
//   repeat   the 3-layer scene (scripts/self-contact-measure.ts's) twice to 0.5 s: whether two runs of one mode give
//            bitwise equal positions, and a hash of each run's positions to compare builds.
//   fold     the 3-layer scene stepped one step at a time to `--fold-to` s (default 0.5), reading every position and
//            mesh contact row after each step. For each edge through a triangle new at step k: the edge pair (the
//            edge and an edge of that triangle sharing no particle) that crosses mutually, taken at the end of k − 1
//            (s, t, |d|, cross normal, angle, the pad the candidate test used) and the rows the GPU held for it in
//            steps k − 1 to k + 2, classified by §13's signatures F1 to F5.
//   twist    the same classification for examples/nedo-twist-scene.ts (self-contact τ 4 mm), stepped to 6 s and then
//            traced from 6 s to `--twist-to` s (default 12.5).
// `--pad` (default 'relative'): the candidate tests' pad (§15). The fold and twist tallies also split the events into
// those no row held at the step they crossed and those a row held (found, crossed anyway: §15 G8).
// `--edge-rows` (default 'independent'): how an edge–edge row treats a vertex–triangle row (§20).
// The §18 α arms ran with `--mesh-alpha` and a library hook, both removed (recoverable from 251ea9b). The fold
// trace also classifies a vertex that passes a face with neither end changing side
// (§18 B: E1 to E4 over the fan edge's pairs with the face's edges) and, for an event no row held, each particle's
// travel in the step against the scene's (§18 C). §19: each V1 vertex's other rows (the squeeze along its row's normal),
// the side test against each step's own plane, and, for an event no row held, the replay of the candidate test and
// row filter for each loaded edge–edge row its fastest particle lost.
//
// Run: node --experimental-transform-types --no-warnings scripts/self-contact-diagnose.ts [--parts passes,repeat,fold,twist] [--repeats 200] [--fold-to 0.5] [--twist-to 12.5] [--pad relative|directional] [--edge-rows independent|defer|align] [--json <file>]

import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import * as THREE from 'three/webgpu';
import { create, globals } from 'webgpu';
import { WORKGROUP_SIZE } from '../src/core/gpu-layout.ts';
import { type MeshEdgeRows, type MeshPad, H_EDGE_MAX, H_TAU_MAX, H_TRAVEL, MESH_BIT, MESH_EDGE_BIT, MESH_HEADER_WORDS, MESH_SIDE_BIT } from '../src/avbd3d/gpu/wgsl-mesh-contact.ts';
import type { Cloth, World } from '../src/lib/index.ts';
import { quantile } from './nedo-web-sim-timing.ts';

Object.assign(globalThis, globals);
const { values } = parseArgs({ options: { parts: { type: 'string', default: 'passes,repeat,fold,twist' }, repeats: { type: 'string', default: '200' }, 'fold-to': { type: 'string', default: '0.5' }, 'twist-to': { type: 'string', default: '12.5' }, pad: { type: 'string', default: 'relative' }, 'edge-rows': { type: 'string', default: 'independent' }, json: { type: 'string' } } });
const parts = new Set(values.parts!.split(','));
/** The candidate tests' pad (docs/SELF_CONTACT_DESIGN.md §15). */
const pad = values.pad as MeshPad;
if (!['relative', 'directional'].includes(pad)) throw new Error(`--pad: relative or directional, not ${pad}`);
/** How an edge–edge row treats a vertex–triangle row of the same contact (docs/SELF_CONTACT_DESIGN.md §20). */
const edgeRows = values['edge-rows'] as MeshEdgeRows;
if (!['independent', 'defer', 'align'].includes(edgeRows)) throw new Error(`--edge-rows: independent, defer or align, not ${edgeRows}`);

const gpu = create([]);
const adapter = (await gpu.requestAdapter())!;
const requiredFeatures = (['timestamp-query'] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
const device = await adapter.requestDevice({
  requiredFeatures,
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
});
(globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
const errors: string[] = [];
device.onuncapturederror = (e) => { errors.push(e.error.message); };
const info = device.adapterInfo;
const out: Record<string, unknown> = { date: new Date().toISOString(), adapter: [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') };
console.log(`adapter ${out.adapter}`);

const { World: Worlds } = await import('../src/lib/index.ts');
const nws = await import('../examples/nedo-web-sim-cloth-scene.ts');
const sheets = await import('../examples/nedo-sheets-scene.ts');
const twist = await import('../examples/nedo-twist-scene.ts');
const r3 = (x: number) => Number(x.toPrecision(4));
/* eslint-disable @typescript-eslint/no-explicit-any */
type Any = any;

// ---------------------------------------------------------------------------------------------------------------
// Geometry on the CPU (f64)

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.sqrt(dot(a, a));
const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

/** Closest points of segments p1q1 and p2q2 (Ericson 5.1.9, as ../src/avbd3d/ref/self-contact.ts closestOnSegments). */
function closest(p1: V3, q1: V3, p2: V3, q2: V3): [number, number] {
  const d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
  const a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
  const EPS = 1e-12;
  if (a <= EPS && e <= EPS) return [0, 0];
  let s: number, t: number;
  if (a <= EPS) { s = 0; t = clamp01(f / e); }
  else {
    const c = dot(d1, r);
    if (e <= EPS) { t = 0; s = clamp01(-c / a); }
    else {
      const b = dot(d1, d2), denom = a * e - b * b;
      s = denom !== 0 ? clamp01((b * f - c * e) / denom) : 0;
      t = (b * s + f) / e;
      if (t < 0) { t = 0; s = clamp01(-c / a); }
      else if (t > 1) { t = 1; s = clamp01((b - c) / a); }
    }
  }
  return [s, t];
}

/** Every edge through a triangle (examples/nedo-twist-scene.ts countCrossings' test), as [i, j, a, b, c]. */
function crossingList(p: Float64Array, edges: number[], tris: number[]): [number, number, number, number, number][] {
  const T = tris.length / 3;
  const box = new Float64Array(6 * T);
  for (let t = 0; t < T; t++) {
    for (let c = 0; c < 3; c++) {
      const [a, b, d] = [p[3 * tris[3 * t] + c], p[3 * tris[3 * t + 1] + c], p[3 * tris[3 * t + 2] + c]];
      box[6 * t + c] = Math.min(a, b, d);
      box[6 * t + 3 + c] = Math.max(a, b, d);
    }
  }
  const found: [number, number, number, number, number][] = [];
  for (let e = 0; e < edges.length; e += 2) {
    const i = edges[e], j = edges[e + 1];
    const ax = p[3 * i], ay = p[3 * i + 1], az = p[3 * i + 2];
    const dx = p[3 * j] - ax, dy = p[3 * j + 1] - ay, dz = p[3 * j + 2] - az;
    const lx = Math.min(ax, ax + dx), hx = Math.max(ax, ax + dx), ly = Math.min(ay, ay + dy), hy = Math.max(ay, ay + dy), lz = Math.min(az, az + dz), hz = Math.max(az, az + dz);
    for (let t = 0; t < T; t++) {
      const o = 6 * t;
      if (hx < box[o] || lx > box[o + 3] || hy < box[o + 1] || ly > box[o + 4] || hz < box[o + 2] || lz > box[o + 5]) continue;
      const a = tris[3 * t], b = tris[3 * t + 1], c = tris[3 * t + 2];
      if (a === i || a === j || b === i || b === j || c === i || c === j) continue;
      const e1x = p[3 * b] - p[3 * a], e1y = p[3 * b + 1] - p[3 * a + 1], e1z = p[3 * b + 2] - p[3 * a + 2];
      const e2x = p[3 * c] - p[3 * a], e2y = p[3 * c + 1] - p[3 * a + 1], e2z = p[3 * c + 2] - p[3 * a + 2];
      const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (Math.abs(det) < 1e-18) continue;
      const sx = ax - p[3 * a], sy = ay - p[3 * a + 1], sz = az - p[3 * a + 2];
      const u = (sx * px + sy * py + sz * pz) / det;
      if (u <= 0 || u >= 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const v = (dx * qx + dy * qy + dz * qz) / det;
      if (v <= 0 || u + v >= 1) continue;
      const s = (e2x * qx + e2y * qy + e2z * qz) / det;
      if (s > 0 && s < 1) found.push([i, j, a, b, c]);
    }
  }
  return found;
}

// ---------------------------------------------------------------------------------------------------------------
// Scenes

/** The 3-layer scene as scripts/self-contact-measure.ts layerScene builds it (τ 4 mm; edge–edge 'hash', 'off' for vertex–triangle only, 'none' for no self-contact). */
async function layerScene(config: 'hash' | 'off' | 'none' = 'hash') {
  const world = await Worlds.create({ device, maxBodies: 3, maxParticles: 3 * 31 * 31, dt: sheets.WORLD.dt, iterations: sheets.WORLD.iterations, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } } });
  world.solver.meshEdgeMode = config === 'off' ? 'off' : 'hash';
  world.solver.meshPad = pad;
  world.solver.meshEdgeRows = edgeRows;
  world.addBox({ size: [4, sheets.GROUND.thickness, 4], position: [0, -sheets.GROUND.thickness / 2, 0], fixed: true, friction: sheets.GROUND.friction });
  world.addSphere({ radius: sheets.SPHERE.radius, position: [0, sheets.SPHERE.radius, 0], fixed: true, friction: sheets.SPHERE.friction });
  const g = new THREE.PlaneGeometry(1.1, 1.1, 30, 30);
  const cloths: Cloth[] = [];
  for (let j = 0; j < 3; j++) {
    const matrix = new THREE.Matrix4().makeTranslation(0, 2 * sheets.SPHERE.radius + sheets.LAYER.drop + j * 0.008, 0).multiply(new THREE.Matrix4().makeRotationY(sheets.LAYER.turn * j)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    cloths.push(world.addCloth(g, { matrix, density: sheets.SHEET.density, thickness: 0.002, stretch: sheets.SHEET.stretch, bending: sheets.SHEET.bending, friction: sheets.SHEET.friction, ...(config === 'none' ? {} : { selfContact: 'triangles' as const, selfThickness: 0.004 }) })!);
  }
  return { world, cloths, dt: sheets.WORLD.dt, tau: 0.004 };
}

/** Global vertex numbering over cloths (in order), their edges and triangles, and body slot → global vertex. */
function topologyOf(world: World, cloths: Cloth[]) {
  const edges: number[] = [], tris: number[] = [], start: number[] = [];
  const slot = new Map<number, number>();
  let n = 0;
  for (const c of cloths) {
    start.push(n);
    for (const e of c.topology.edges) edges.push(n + e);
    for (const t of c.topology.triangles) tris.push(n + t);
    for (let i = 0; i < c.set.count; i++) slot.set(world.solver.particleBase + c.set.offset + i, n + i);
    n += c.set.count;
  }
  // Triangles by edge "lo-hi" (to find the triangles beside an edge)
  const trisOfEdge = new Map<string, number[][]>();
  for (let t = 0; t < tris.length; t += 3) {
    const tri = [tris[t], tris[t + 1], tris[t + 2]];
    for (const [x, y] of [[tri[0], tri[1]], [tri[1], tri[2]], [tri[0], tri[2]]]) {
      const k = ekey(x, y);
      if (!trisOfEdge.has(k)) trisOfEdge.set(k, []);
      trisOfEdge.get(k)!.push(tri);
    }
  }
  return { edges, tris, slot, count: n, trisOfEdge, start };
}
const ekey = (a: number, b: number) => `${Math.min(a, b)}-${Math.max(a, b)}`;
const pkey = (e: string, f: string) => (e < f ? `${e}|${f}` : `${f}|${e}`);

function snapshot(cloths: Cloth[], n: number): { p: Float64Array; v: Float64Array } {
  const p = new Float64Array(3 * n), v = new Float64Array(3 * n);
  let o = 0;
  for (const c of cloths) {
    p.set(c.set.positions, o);
    v.set(c.set.velocities, o);
    o += 3 * c.set.count;
  }
  return { p, v };
}
const at = (a: Float64Array, i: number): V3 => [a[3 * i], a[3 * i + 1], a[3 * i + 2]];

interface EERow { s: number; t: number; n: V3; side: number; lam: number[]; pen: number[] }
/** A vertex–triangle row: its closest point's barycentric weights, normal (face to vertex), side bit, λ and penalty. */
interface VTRow { b: V3; n: V3; side: number; lam: number[]; pen: number[] }

/** Barycentric weights of the closest point on triangle (a, b, c) to p (Ericson, Real-Time Collision Detection 5.1.5). */
function closestOnTri(p: V3, a: V3, b: V3, c: V3): V3 {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [1, 0, 0];
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [0, 1, 0];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); return [1 - v, v, 0]; }
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [0, 0, 1];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); return [1 - w, 0, w]; }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return [0, 1 - w, w]; }
  const den = 1 / (va + vb + vc);
  return [1 - (vb + vc) * den, vb * den, vc * den];
}

/** The mesh contact rows of the last step: edge–edge by edge pair, and vertex–triangle by "v|t0,t1,t2" (global, sorted). */
async function rowsOf(world: World, slot: Map<number, number>) {
  const list = await world.solver.readContactList();
  const ee = new Map<string, EERow>();
  const vt = new Map<string, VTRow>();
  const all: AnyRow[] = [];
  for (const c of list) {
    if ((c.feature & MESH_BIT) === 0) {
      // A particle's row against a body (the sphere, the ground): A pushed along +n, B along −n
      const pa = slot.get(c.a), pb = slot.get(c.b);
      if (pa !== undefined || pb !== undefined) all.push({ kind: 'body', key: `${c.a}-${c.b}`, n: c.normal as V3, lam: c.lam[0], pen: c.pen[0], w: new Map([...(pa !== undefined ? [[pa, 1]] : []), ...(pb !== undefined ? [[pb, -1]] : [])] as [number, number][]) });
      continue;
    }
    if ((c.feature & MESH_EDGE_BIT) !== 0) {
      const a0 = slot.get(c.a)!, b0 = slot.get(c.b)!, a1 = slot.get(Math.round(c.rB[0]))!, b1 = slot.get(Math.round(c.rB[1]))!;
      ee.set(pkey(ekey(a0, a1), ekey(b0, b1)), { s: c.rA[0], t: c.rA[1], n: c.normal as V3, side: (c.feature & MESH_SIDE_BIT) !== 0 ? -1 : 1, lam: c.lam, pen: c.pen });
      all.push({ kind: 'ee', key: pkey(ekey(a0, a1), ekey(b0, b1)), n: c.normal as V3, lam: c.lam[0], pen: c.pen[0], w: new Map([[a0, 1 - c.rA[0]], [a1, c.rA[0]], [b0, -(1 - c.rA[1])], [b1, -c.rA[1]]]) });
    } else {
      const v = slot.get(c.a)!, t0 = slot.get(c.b)!, t1 = slot.get(Math.round(c.rB[0]))!, t2 = slot.get(Math.round(c.rB[1]))!;
      // The weights in the row's corner order (t₀, t₁, t₂), keyed by corner
      const w = new Map([[t0, c.rA[0]], [t1, c.rA[1]], [t2, c.rA[2]]]);
      const sorted = [t0, t1, t2].sort((x, y) => x - y);
      vt.set(`${v}|${sorted.join(',')}`, { b: sorted.map((t) => w.get(t)!) as V3, n: c.normal as V3, side: (c.feature & MESH_SIDE_BIT) !== 0 ? -1 : 1, lam: c.lam, pen: c.pen });
      all.push({ kind: 'vt', key: `${v}|${sorted.join(',')}`, n: c.normal as V3, lam: c.lam[0], pen: c.pen[0], w: new Map([[v, 1], [t0, -c.rA[0]], [t1, -c.rA[1]], [t2, -c.rA[2]]]) });
    }
  }
  return { ee, vt, all, eeCount: ee.size, vtCount: vt.size };
}

// ---------------------------------------------------------------------------------------------------------------
// The fold trace and classification (§13 F1 to F5)

/** §19: any row on particles: its kind, key, normal, λ and penalty (x), and each particle's weight (push on it = w · (−λ) · n). */
interface AnyRow { kind: 'vt' | 'ee' | 'body'; key: string; n: V3; lam: number; pen: number; w: Map<number, number> }
interface Frame { p: Float64Array; v: Float64Array; ee: Map<string, EERow>; vt: Map<string, VTRow>; all: AnyRow[]; dropped: number; crossings: Set<string> }

async function trace(world: World, cloths: Cloth[], dt: number, tau: number, from: number, to: number, before?: (step: number) => void) {
  const topo = topologyOf(world, cloths);
  const frames = new Map<number, Frame>();
  const events: Record<string, unknown>[] = [];
  const tally: Record<string, number> = {};
  // §15 G8: no row held at the crossing step, against a row held
  const split = { missed: 0, held: 0 };
  // §17: the vertex-through-face events by V4, V2, V3, V1 (the first that matches)
  const vertexFace: Record<string, number> = {};
  // §18 B: the fan edge's pairs with the face's edges that passed each other, for each vertex that passed a face with neither end changing side
  const slideOver: Record<string, number> = {};
  // Each edge pair (or vertex–face) once: a mutual pair is up to four edge-through-triangle events
  const seen = new Set<string>();
  const record = async () => {
    await world.read();
    const { p, v } = snapshot(cloths, topo.count);
    const { ee, vt, all } = await rowsOf(world, topo.slot);
    const dropped = (await world.solver.readMeshContactCounters())!.dropped;
    const crossings = new Set(crossingList(p, topo.edges, topo.tris).map(([i, j, a, b, c]) => `${ekey(i, j)}#${[a, b, c].sort((x, y) => x - y).join(',')}`));
    frames.set(world.stepCount, { p, v, ee, vt, all, dropped, crossings });
    for (const k of [...frames.keys()]) if (k < world.stepCount - 4) frames.delete(k);
  };
  while (world.stepCount < from) { before?.(world.stepCount); world.step(); }
  await record();
  const pending: { k: number; e: [number, number]; tri: number[] }[] = [];
  while (world.stepCount < to) {
    before?.(world.stepCount);
    world.step();
    await record();
    const k = world.stepCount;
    const now = frames.get(k)!, prev = frames.get(k - 1);
    if (prev) {
      for (const c of now.crossings) {
        if (prev.crossings.has(c)) continue;
        const [e, t] = c.split('#');
        pending.push({ k, e: e.split('-').map(Number) as [number, number], tri: t.split(',').map(Number) });
      }
    }
    // Classify each event once k + 2 is read (its later rows)
    while (pending.length && pending[0].k + 2 <= k) classify(pending.shift()!);
  }
  if (world.error) throw world.error;

  function classify(ev: { k: number; e: [number, number]; tri: number[] }) {
    const { k, e, tri } = ev;
    const f0 = frames.get(k - 1), f1 = frames.get(k), f2 = frames.get(k - 2);
    if (!f0 || !f1 || !f2) return;
    // The mutual partner: an edge of the triangle, sharing no particle with e, through a triangle beside e at k
    const triEdges: [number, number][] = [[tri[0], tri[1]], [tri[1], tri[2]], [tri[0], tri[2]]];
    const beside = topo.trisOfEdge.get(ekey(...e)) ?? [];
    let partner: [number, number] | null = null;
    for (const f of triEdges) {
      if (f.includes(e[0]) || f.includes(e[1])) continue;
      if (beside.some((b) => f1.crossings.has(`${ekey(...f)}#${[...b].sort((x, y) => x - y).join(',')}`))) { partner = f; break; }
    }
    let sig: string;
    let found = false;
    const detail: Record<string, unknown> = { step: k, t: r3(k * dt), edge: e, tri };
    if (!partner) {
      // A vertex through a face (a fan), not two edges through each other: VT's case
      const vtHeld = e.some((v) => f1.vt.has(`${v}|${[...tri].sort((x, y) => x - y).join(',')}`));
      sig = vtHeld ? 'VT row held, crossed' : 'VT no row';
      found = vtHeld;
      detail.kind = 'vertex-face';
      if (vtHeld) {
        const why = whyThrough(e, tri, f0, f1);
        Object.assign(detail, why.detail);
        if (!seen.has(`${ekey(...e)}#${tri.join(',')}`)) {
          vertexFace[why.sig] = (vertexFace[why.sig] ?? 0) + 1;
          if (why.sig.startsWith('no endpoint')) {
            const pairs = slidePairs(e, tri, f0, f1);
            detail.slideOver = pairs;
            for (const x of pairs) slideOver[x.sig] = (slideOver[x.sig] ?? 0) + 1;
            if (!pairs.length) slideOver['no pair passed'] = (slideOver['no pair passed'] ?? 0) + 1;
          }
        }
      }
    } else {
      const f = partner;
      const key = pkey(ekey(...e), ekey(...f));
      // Geometry at the end of k − 1 (what step k's detection saw); the edges in the stage's order (lower slot first)
      const [a0, a1] = [Math.min(...e), Math.max(...e)], [b0, b1] = [Math.min(...f), Math.max(...f)];
      // The GPU's first edge is the one with the lower edge index: edges sorted by lower then higher slot
      const eFirst = a0 < b0 || (a0 === b0 && a1 < b1);
      const [A0, A1, B0, B1] = eFirst ? [a0, a1, b0, b1] : [b0, b1, a0, a1];
      const geo = (fr: Frame) => {
        const pa0 = at(fr.p, A0), pa1 = at(fr.p, A1), pb0 = at(fr.p, B0), pb1 = at(fr.p, B1);
        const [s, t] = closest(pa0, pa1, pb0, pb1);
        const d = sub(add(pa0, mul(sub(pa1, pa0), s)), add(pb0, mul(sub(pb1, pb0), t)));
        const cr = cross(sub(pa1, pa0), sub(pb1, pb0));
        const cn = mul(cr, 1 / (len(cr) || 1));
        const angle = Math.acos(Math.min(1, Math.abs(dot(sub(pa1, pa0), sub(pb1, pb0))) / (len(sub(pa1, pa0)) * len(sub(pb1, pb0))))) * 180 / Math.PI;
        const va0 = at(fr.v, A0), va1 = at(fr.v, A1), vb0 = at(fr.v, B0), vb1 = at(fr.v, B1);
        const pad = Math.max(len(sub(va0, vb0)), len(sub(va0, vb1)), len(sub(va1, vb0)), len(sub(va1, vb1))) * dt;
        // The fastest endpoint's own travel (a pad that does not assume the pair keeps its relative velocity)
        const speedPad = Math.max(len(va0), len(va1), len(vb0), len(vb1)) * dt;
        const minY = Math.min(pa0[1], pa1[1], pb0[1], pb1[1]);
        return { s, t, d, dist: len(d), cn, sd: dot(cn, d), angle, pad, speedPad, minY, inside: s > 0 && s < 1 && t > 0 && t < 1 };
      };
      const g0 = geo(f0), g2 = geo(f2), g1 = geo(f1);
      const row = f1.ee.get(key), rowPrev = f0.ee.get(key);
      const later = [k + 1, k + 2].map((j) => frames.get(j)?.ee.get(key)).find(Boolean) ?? null;
      Object.assign(detail, {
        kind: 'edge-edge', partner: f,
        atKm1: { s: r3(g0.s), t: r3(g0.t), inside: g0.inside, distMm: r3(g0.dist * 1e3), gapMm: r3((g0.dist - tau) * 1e3), padMm: r3(g0.pad * 1e3), speedPadMm: r3(g0.speedPad * 1e3), minYm: r3(g0.minY), angleDeg: r3(g0.angle), cnFlipFromKm2: Math.sign(g0.sd) !== Math.sign(g2.sd) && g2.dist > 1e-4 },
        // Each endpoint's speed change over step k − 1 (m/s): a jump says the closing was not in last step's velocity
        dvKm1: [A0, A1, B0, B1].map((v) => r3(len(sub(at(f0.v, v), at(f2.v, v))))),
        atK: { distMm: r3(g1.dist * 1e3), sdAlongKm1Normal: r3(dot(g0.cn, g1.d) * 1e3) },
        // How far the closest points closed along k − 1's cross normal in step k (past 0: through)
        approachMm: r3(Math.sign(g0.sd) * (g0.sd - dot(g0.cn, g1.d)) * 1e3),
        row: row ? { ndKm1Mm: r3(dot(row.n, g0.d) * 1e3), side: row.side, lam: row.lam.map(r3), pen: row.pen.map(r3) } : null,
        rowInKm1: rowPrev ? { ndKm2Mm: r3(dot(rowPrev.n, g2.d) * 1e3) } : null,
        laterRow: later ? { ndAtKMm: r3(dot(later.n, g1.d) * 1e3) } : null,
      });
      if (!row) {
        if (!g0.inside) {
          const held = [A0, A1].some((v) => (topo.trisOfEdge.get(ekey(B0, B1)) ?? []).some((b) => f1.vt.has(`${v}|${[...b].sort((x, y) => x - y).join(',')}`)))
            || [B0, B1].some((v) => (topo.trisOfEdge.get(ekey(A0, A1)) ?? []).some((b) => f1.vt.has(`${v}|${[...b].sort((x, y) => x - y).join(',')}`)));
          sig = held ? 'F2 endpoint, VT held' : 'F2 endpoint, no VT';
          found = held;
        } else if (g0.dist - tau > g0.pad) sig = 'F1 pad miss';
        else sig = 'no row, within pad (not closing at detection)';
        if (later) sig += later && dot(later.n, g1.d) > 0 ? ' + F4 found crossed' : ' + found later';
      } else if (dot(row.n, g0.d) < 0 && g0.dist > 0.5 * tau) sig = g0.dist > tau ? 'F3 side flipped (row points through)' : 'F3? row points through, within τ';
      else sig = 'F5 row right, crossed anyway';
      if (row) found = true;
    }
    const once = partner ? pkey(ekey(...e), ekey(...partner)) : `${ekey(...e)}#${tri.join(',')}`;
    if (seen.has(once)) return;
    seen.add(once);
    tally[sig] = (tally[sig] ?? 0) + 1;
    split[found ? 'held' : 'missed']++;
    // §18 C: an event no row held: its particles' travel in step k against every particle's
    if (!found) detail.jump = jumpOf([...e, ...tri], f2, f0, f1);
    if (events.length < 400) events.push({ sig, ...detail });
  }
  return { tally, split, vertexFace, slideOver, events };

  /** §18 C: the travel in step k (mm) of `ids` and of the scene's particles (largest, p99, median); the fastest of `ids`, its travel in k − 1 and its rows. */
  function jumpOf(ids: number[], f2: Frame, f0: Frame, f1: Frame) {
    const all: number[] = [];
    for (let i = 0; i < topo.count; i++) all.push(len(sub(at(f1.p, i), at(f0.p, i))) * 1e3);
    const sorted = [...all].sort((x, y) => x - y);
    const q = (f: number) => r3(sorted[Math.min(sorted.length - 1, Math.floor(f * sorted.length))]);
    // The fastest of `ids`: its mesh rows (as a vertex, a corner or an edge end) at k − 1 and at k, with λ and penalty
    const top = ids.reduce((x, y) => (all[y] > all[x] ? y : x));
    const rowsOfParticle = (fr: Frame) => [
      ...[...fr.vt].filter(([k]) => { const [v, t] = k.split('|'); return Number(v) === top || t.split(',').map(Number).includes(top); }).map(([k, r]) => ({ vt: k, lam0: r3(r.lam[0]), pen0: r3(r.pen[0]) })),
      ...[...fr.ee].filter(([k]) => k.split(/[|-]/).map(Number).includes(top)).map(([k, r]) => ({ ee: k, lam0: r3(r.lam[0]), pen0: r3(r.pen[0]) })),
    ];
    return { particlesMm: Object.fromEntries(ids.map((i) => [i, r3(all[i])])), sceneMaxMm: r3(sorted[sorted.length - 1]), sceneP99Mm: q(0.99), sceneMedianMm: q(0.5), fastest: { particle: top, travelKm1Mm: r3(len(sub(at(f0.p, top), at(f2.p, top))) * 1e3), rowsKm1: rowsOfParticle(f0), rowsK: rowsOfParticle(f1),
      // §19: each loaded edge–edge row of it held at k − 1 and not at k, replayed
      lostEdgeRows: [...f0.ee].filter(([k, r]) => k.split(/[|-]/).map(Number).includes(top) && !f1.ee.has(k) && r.lam[0] < 0).map(([k, r]) => replayEdgeRow(k, r, f2, f0, f1)) } };
  }

  /**
   * §18 B: for the fan edge e of a vertex that passed face `tri` with neither end changing side, each edge of the face
   * sharing no particle with e whose four points' signed volume changed sign in step k with both closest points inside
   * (at k − 1 or k): E1 an edge–edge row held it in step k; no row and, at k − 1, E2 an end closest, E3 within τ plus
   * the pad (the larger of the relative and own-travel pads), E4 past it.
   */
  function slidePairs(e: [number, number], tri: number[], f0: Frame, f1: Frame) {
    const vol = (fr: Frame, a0: number, a1: number, b0: number, b1: number) => dot(cross(sub(at(fr.p, a1), at(fr.p, a0)), sub(at(fr.p, b1), at(fr.p, b0))), sub(at(fr.p, b0), at(fr.p, a0)));
    const out: ({ sig: string } & Record<string, unknown>)[] = [];
    for (const f of [[tri[0], tri[1]], [tri[1], tri[2]], [tri[0], tri[2]]] as [number, number][]) {
      if (f.includes(e[0]) || f.includes(e[1])) continue;
      const v0 = vol(f0, e[0], e[1], f[0], f[1]), v1 = vol(f1, e[0], e[1], f[0], f[1]);
      const geo = (fr: Frame) => {
        const pa0 = at(fr.p, e[0]), pa1 = at(fr.p, e[1]), pb0 = at(fr.p, f[0]), pb1 = at(fr.p, f[1]);
        const [s, t] = closest(pa0, pa1, pb0, pb1);
        const d = sub(add(pa0, mul(sub(pa1, pa0), s)), add(pb0, mul(sub(pb1, pb0), t)));
        return { s, t, d, dist: len(d), inside: s > 0 && s < 1 && t > 0 && t < 1 };
      };
      const g0 = geo(f0), g1 = geo(f1);
      if (Math.sign(v0) === Math.sign(v1) || !(g0.inside || g1.inside)) continue;
      const va = [at(f0.v, e[0]), at(f0.v, e[1])], vb = [at(f0.v, f[0]), at(f0.v, f[1])];
      const rel = Math.max(...va.flatMap((x) => vb.map((y) => len(sub(x, y))))) * dt;
      const dir = mul(g0.d, 1 / (g0.dist || 1));
      const own = Math.max(0, ...va.map((x) => -dot(x, dir)), ...vb.map((y) => dot(y, dir))) * dt;
      const key = pkey(ekey(...e), ekey(...f));
      const row = f1.ee.get(key);
      const sig = row ? 'E1 row held, crossed' : !g0.inside ? 'E2 no row, an end closest at k − 1' : g0.dist - tau <= Math.max(rel, pad === 'directional' ? own : 0) ? 'E3 no row, within τ + pad' : 'E4 no row, past τ + pad';
      out.push({ sig, faceEdge: f, atKm1: { s: r3(g0.s), t: r3(g0.t), distMm: r3(g0.dist * 1e3), relPadMm: r3(rel * 1e3), ownPadMm: r3(own * 1e3) }, atK: { s: r3(g1.s), t: r3(g1.t), distMm: r3(g1.dist * 1e3) }, rowKm1: f0.ee.has(key), row: row ? { lam: row.lam.map(r3), pen: row.pen.map(r3) } : null });
    }
    return out;
  }

  /**
   * §19: the other rows read after step k along R's normal n: their push on v (negative: into the face) and, weighted
   * by R's b, on its corners (positive: into v); squeeze = the second − the first, against R's own push −λ_R.
   */
  function squeezeOf(v: number, rKey: string, R: VTRow, corners: number[], fr: Frame) {
    const n = R.n;
    let onV = 0, onFace = 0;
    const rows: Record<string, unknown>[] = [];
    for (const r of fr.all) {
      if (r.kind === 'vt' && r.key === rKey) continue;
      const along = -r.lam * dot(r.n, n);
      const pv = (r.w.get(v) ?? 0) * along;
      const pf = corners.reduce((acc, c, i) => acc + R.b[i] * (r.w.get(c) ?? 0) * along, 0);
      if (pv === 0 && pf === 0) continue;
      onV += pv;
      onFace += pf;
      rows.push({ kind: r.kind, key: r.key, nDot: r3(dot(r.n, n)), lam: r3(r.lam), pen: r3(r.pen), onV: r3(pv), onFace: r3(pf) });
    }
    const own = -R.lam[0];
    return { own: r3(own), onV: r3(onV), onFace: r3(onFace), squeeze: r3(onFace - onV), ratio: r3((onFace - onV) / (own || 1e-12)), rows };
  }

  /**
   * §19: the replay, from the end of k − 1 (what step k read), of the candidate test and meshEdgeContact's filter for
   * edge–edge row `k` (a "lo-hi|lo-hi" key) held at k − 1: D1 an end closest, D2 past the pad, D3 the row filter, D4
   * the pool dropped candidates in step k; none: listed and kept, yet not held at k.
   */
  function replayEdgeRow(rowKey: string, prevRow: EERow, f2: Frame, f0: Frame, f1: Frame) {
    const [e1, e2] = rowKey.split('|').map((x) => x.split('-').map(Number) as [number, number]);
    // The GPU's first edge: the lower (lo, hi)
    const first = e1[0] < e2[0] || (e1[0] === e2[0] && e1[1] < e2[1]);
    const [A0, A1] = first ? e1 : e2, [B0, B1] = first ? e2 : e1;
    const geo = (fr: Frame) => {
      const pa0 = at(fr.p, A0), pa1 = at(fr.p, A1), pb0 = at(fr.p, B0), pb1 = at(fr.p, B1);
      const [s, t] = closest(pa0, pa1, pb0, pb1);
      const d = sub(add(pa0, mul(sub(pa1, pa0), s)), add(pb0, mul(sub(pb1, pb0), t)));
      const cr = cross(sub(pa1, pa0), sub(pb1, pb0));
      return { s, t, d, dist: len(d), cn: mul(cr, 1 / (len(cr) || 1)), lc: len(cr) };
    };
    const g = geo(f0);
    const va0 = at(f0.v, A0), va1 = at(f0.v, A1), vb0 = at(f0.v, B0), vb1 = at(f0.v, B1);
    const ownAlong = (dir: V3) => Math.max(0, -dot(va0, dir), -dot(va1, dir), dot(vb0, dir), dot(vb1, dir)) * dt;
    const rel = Math.max(len(sub(va0, vb0)), len(sub(va0, vb1)), len(sub(va1, vb0)), len(sub(va1, vb1))) * dt;
    const detectPad = Math.max(rel, pad === 'directional' ? ownAlong(mul(g.d, 1 / (g.dist || 1))) : 0);
    const n = mul(g.cn, prevRow.side);
    const gap = dot(n, g.d) - tau;
    const vel = sub(add(mul(va0, 1 - g.s), mul(va1, g.s)), add(mul(vb0, 1 - g.t), mul(vb1, g.t)));
    const closing = dot(n, vel) < 0;
    const own = pad === 'directional' ? ownAlong(n) : 0;
    const droppedInK = f1.dropped - f0.dropped;
    const inside = g.s > 0 && g.s < 1 && g.t > 0 && g.t < 1;
    const sig = !inside ? 'D1 detection: an end closest'
      : !(g.dist - tau <= detectPad) ? 'D2 detection: past the pad'
      : !(g.lc > 1e-14) ? 'degenerate (near parallel)'
      : gap > 0 && !closing && !(gap <= own) ? 'D3 the row filter'
      : droppedInK > 0 ? 'D4 the cap (pool dropped)'
      : 'listed and kept, yet not held (key?)';
    // Any row at k over the same four particles (another key)
    const four = new Set([A0, A1, B0, B1]);
    const sameFour = f1.all.filter((r) => r.kind === 'ee' && [...r.w.keys()].every((x) => four.has(x))).map((r) => r.key);
    const st = (fr: Frame) => { const x = geo(fr); return { s: r3(x.s), t: r3(x.t), distMm: r3(x.dist * 1e3) }; };
    return {
      sig, row: rowKey, lamKm1: r3(prevRow.lam[0]), penKm1: r3(prevRow.pen[0]),
      atKm2: st(f2), atKm1: { ...st(f0), gapMm: r3(gap * 1e3), detectPadMm: r3(detectPad * 1e3), ownPadMm: r3(own * 1e3), closing, nDotPrevNormal: r3(dot(n, prevRow.n)) }, atK: st(f1),
      droppedInK, sameFourAtK: sameFour,
    };
  }

  /** §17: which endpoint went through the face in step k, and why its row (if any) did not hold it. */
  function whyThrough(e: [number, number], tri: number[], f0: Frame, f1: Frame): { sig: string; detail: Record<string, unknown> } {
    const key = (v: number) => `${v}|${[...tri].sort((x, y) => x - y).join(',')}`;
    const T0 = tri.map((t) => at(f0.p, t)), T1 = tri.map((t) => at(f1.p, t));
    const nt = (() => { const c = cross(sub(T0[1], T0[0]), sub(T0[2], T0[0])); return mul(c, 1 / (len(c) || 1)); })();
    // Each endpoint's side of the face's own plane at the end of k − 1 and of k, k's normal turned to agree with k − 1's (§19)
    const n1o = (() => { const c = cross(sub(T1[1], T1[0]), sub(T1[2], T1[0])); const u = mul(c, 1 / (len(c) || 1)); return dot(u, nt) < 0 ? mul(u, -1) : u; })();
    const sides = e.map((v) => [Math.sign(dot(nt, sub(at(f0.p, v), T0[0]))), Math.sign(dot(n1o, sub(at(f1.p, v), T1[0])))]);
    const flipped = e.filter((_, i) => sides[i][0] !== sides[i][1] && sides[i][0] !== 0);
    const sheet = (v: number) => topo.start.filter((s0) => s0 <= v).length - 1;
    const base = { held: e.filter((v) => f1.vt.has(key(v))), sameSheet: sheet(e[0]) === sheet(tri[0]) };
    if (flipped.length !== 1) {
      // §18 B: each endpoint's signed distance (mm) to the face's own plane at k − 1 and at k, and the face's turn (degrees)
      const n1 = (() => { const c = cross(sub(T1[1], T1[0]), sub(T1[2], T1[0])); return mul(c, 1 / (len(c) || 1)); })();
      const plane = { km1Mm: e.map((v) => r3(dot(nt, sub(at(f0.p, v), T0[0])) * 1e3)), kMm: e.map((v) => r3(dot(n1, sub(at(f1.p, v), T1[0])) * 1e3)), turnDeg: r3(Math.acos(Math.min(1, Math.max(-1, dot(nt, n1)))) * 180 / Math.PI) };
      return { sig: flipped.length === 0 ? 'no endpoint changed side (moved in from the side)' : 'both endpoints changed side', detail: { why: { ...base, plane } } };
    }
    const v = flipped[0];
    const row = f1.vt.get(key(v));
    if (!row) return { sig: 'V4 the other endpoint, no row', detail: { why: { ...base, through: v } } };
    const q = (T: V3[], b: V3) => add(add(mul(T[0], b[0]), mul(T[1], b[1])), mul(T[2], b[2]));
    const sorted = [...tri].sort((x, y) => x - y).map((t) => tri.indexOf(t));
    const Ts0 = sorted.map((i) => T0[i]), Ts1 = sorted.map((i) => T1[i]);
    const q0 = q(Ts0, closestOnTri(at(f0.p, v), Ts0[0], Ts0[1], Ts0[2]));
    const d0 = sub(at(f0.p, v), q0);
    const nd0 = dot(row.n, d0);
    const qk = q(Ts1, row.b);
    const detailRow = {
      ...base, through: v, ndKm1Mm: r3(nd0 * 1e3), distKm1Mm: r3(len(d0) * 1e3), b: row.b.map(r3), side: row.side,
      depthAtKMm: r3((dot(row.n, sub(at(f1.p, v), qk)) - tau) * 1e3), approachMm: r3((dot(row.n, sub(at(f1.p, v), at(f0.p, v))) - dot(row.n, sub(qk, q(Ts0, row.b)))) * 1e3),
      lam: row.lam.map(r3), pen: row.pen.map(r3),
      // The same row a step before (warm-started from it), or none: whether the row persists and its penalty ramps
      rowKm1: (() => { const r = f0.vt.get(key(v)); return r ? { pen: r.pen.map(r3), lam: r.lam.map(r3), side: r.side } : null; })(),
      squeeze: squeezeOf(v, key(v), row, [...tri].sort((x, y) => x - y), f1),
    };
    if (nd0 < 0 && len(d0) > 0.5 * tau) return { sig: 'V2 side: the row pointed through', detail: { why: detailRow } };
    if (Math.min(...row.b) <= 1e-6) return { sig: 'V3 normal: a boundary row', detail: { why: detailRow } };
    return { sig: 'V1 strength: a right-side face row', detail: { why: detailRow } };
  }
}

// ---------------------------------------------------------------------------------------------------------------

try {
  if (parts.has('passes')) {
    const world = await Worlds.create({ device, ...nws.worldOptions() });
    world.solver.meshEdgeMode = 'hash';
    world.solver.meshPad = pad;
    world.solver.meshEdgeRows = edgeRows;
    world.addBox({ size: nws.GROUND.size, position: [0, -nws.GROUND.size[1] / 2, 0], fixed: true, friction: nws.GROUND.friction });
    const cloth = world.addCloth(nws.geometry(), { weld: 0, density: nws.THEIRS.density, stretch: nws.CALIBRATED.stretch, bending: nws.CALIBRATED.bending, friction: nws.THEIRS.friction, pins: nws.THEIRS.pins, ...nws.ARMS.off, selfContact: 'triangles', selfThickness: 0.004 })!;
    cloth.set.damping = nws.THEIRS.dampingRate;
    const steps = Math.round(1 / world.solver.params.dt);
    for (let s = 0; s < steps; s++) world.step();
    await world.read();
    await device.queue.onSubmittedWorkDone();
    const stage = (world.solver as Any).meshContact;
    const groups = (n: number) => Math.ceil(n / WORKGROUP_SIZE);
    const seq: [string, number][] = [
      ['meshTravel', Math.max(1, groups(stage.end - stage.first))],
      ['meshCandidates', groups(stage.triangles)],
      ['meshEdgeLength', groups(stage.edges)],
      ['meshHashClear', groups(stage.table + 1)],
      ['meshHashCount', groups(stage.edges)],
      ['meshHashScan', 1],
      ['meshHashScatter', groups(stage.edges)],
      ['meshEdgeHash', groups(stage.edges)],
    ];
    const repeats = Number(values.repeats);
    const qs = device.createQuerySet({ type: 'timestamp', count: 2 * seq.length });
    const resolve = device.createBuffer({ size: 16 * seq.length, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rb = device.createBuffer({ size: 16 * seq.length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const ms: number[][] = seq.map(() => []);
    for (let r = 0; r < repeats + 10; r++) {
      const enc = device.createCommandEncoder();
      seq.forEach(([entry, wg], i) => {
        const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
        pass.setPipeline(stage.pipes[entry]);
        pass.setBindGroup(0, stage.group);
        pass.dispatchWorkgroups(wg);
        pass.end();
      });
      enc.resolveQuerySet(qs, 0, 2 * seq.length, resolve, 0);
      enc.copyBufferToBuffer(resolve, 0, rb, 0, 16 * seq.length);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(rb.getMappedRange().slice(0));
      rb.unmap();
      // (The first 10 warm up, untimed)
      if (r >= 10) seq.forEach((_, i) => ms[i].push(Number(t[2 * i + 1] - t[2 * i]) / 1e6));
    }
    // The header after the replays: the longest edge, the thickness, the travel
    const staging = device.createBuffer({ size: MESH_HEADER_WORDS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(stage.buffer, 0, staging, 0, MESH_HEADER_WORDS * 4);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const hf = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    const edgeMax = hf[H_EDGE_MAX], tauMax = hf[H_TAU_MAX], travel = Math.max(hf[H_TRAVEL], hf[H_TRAVEL + 1]);
    const cell = edgeMax + tauMax + 2 * travel;
    // The hash on the CPU from the read positions: edges each edge tests (later edges in its 27 cells, as meshEdgeHash)
    const p = cloth.set.positions;
    const E = cloth.topology.edges;
    const cells = new Map<string, number[]>();
    const lengths: number[] = [];
    const cellOf = (e: number) => [0, 1, 2].map((c) => Math.floor(0.5 * (p[3 * E[2 * e] + c] + p[3 * E[2 * e + 1] + c]) / cell));
    for (let e = 0; e < E.length / 2; e++) {
      const k = cellOf(e).join(',');
      if (!cells.has(k)) cells.set(k, []);
      cells.get(k)!.push(e);
      lengths.push(Math.hypot(p[3 * E[2 * e]] - p[3 * E[2 * e + 1]], p[3 * E[2 * e] + 1] - p[3 * E[2 * e + 1] + 1], p[3 * E[2 * e] + 2] - p[3 * E[2 * e + 1] + 2]));
    }
    let tests = 0;
    for (let e = 0; e < E.length / 2; e++) {
      const [x, y, z] = cellOf(e);
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) tests += (cells.get(`${x + dx},${y + dy},${z + dz}`) ?? []).length;
    }
    lengths.sort((a, b) => a - b);
    const p50 = ms.map((m) => quantile(m, 0.5));
    const six = p50.slice(2).reduce((a, b) => a + b, 0);
    out.passes = {
      ms: Object.fromEntries(seq.map(([entry], i) => [entry, { p50: r3(p50[i]), p95: r3(quantile(ms[i], 0.95)) }])),
      sixSumMs: r3(six), shareOfSix: Object.fromEntries(seq.slice(2).map(([entry], i) => [entry, r3(p50[i + 2] / six)])),
      edges: E.length / 2, table: stage.table, edgeMaxMm: r3(edgeMax * 1e3), cellMm: r3(cell * 1e3), travelMm: r3(travel * 1e3),
      edgeLengthMm: { p50: r3(quantile(lengths, 0.5) * 1e3), p99: r3(quantile(lengths, 0.99) * 1e3), max: r3(lengths[lengths.length - 1] * 1e3), over24mm: lengths.filter((l) => l > 0.024).length },
      occupiedCells: cells.size, testsPerEdge: r3(tests / (E.length / 2) / 2), counters: await world.solver.readMeshContactCounters(),
    };
    console.log(`passes: ${JSON.stringify(out.passes)}`);
    world.destroy();
  }

  if (parts.has('repeat')) {
    // Two runs of each: no self-contact (2 mm spheres against the rigid bodies only), vertex–triangle only, and both
    const result: Record<string, unknown> = {};
    for (const config of ['none', 'off', 'hash'] as const) {
      const runs: Float64Array[] = [];
      for (let r = 0; r < 2; r++) {
        const { world, cloths } = await layerScene(config);
        for (let s = 0; s < 150; s++) world.step();
        await world.read();
        runs.push(snapshot(cloths, cloths.reduce((n, c) => n + c.set.count, 0)).p);
        world.destroy();
      }
      let diff = 0, differing = 0;
      for (let i = 0; i < runs[0].length; i++) {
        const d = Math.abs(runs[0][i] - runs[1][i]);
        diff = Math.max(diff, d);
        if (d > 0) differing++;
      }
      // A hash of each run's positions, to compare builds (§16 H2)
      const sha = runs.map((p) => createHash('sha256').update(new Uint8Array(p.buffer, p.byteOffset, p.byteLength)).digest('hex').slice(0, 16));
      result[config] = { steps: 150, maxDiffM: diff, differingCoords: differing, of: runs[0].length, sha };
      console.log(`repeat ${config}: ${JSON.stringify(result[config])}`);
    }
    out.repeat = result;
  }

  if (parts.has('fold')) {
    const { world, cloths, dt, tau } = await layerScene();
    const to = Math.round(Number(values['fold-to']) / dt);
    const result = await trace(world, cloths, dt, tau, 1, to);
    out.fold = result;
    console.log(`fold tally to ${values['fold-to']} s: ${JSON.stringify(result.tally)}; ${JSON.stringify(result.split)}; vertex-face ${JSON.stringify(result.vertexFace)}; slide-over pairs ${JSON.stringify(result.slideOver)}`);
    for (const ev of result.events.slice(0, 12)) console.log(`  ${JSON.stringify(ev)}`);
    world.destroy();
  }

  if (parts.has('twist')) {
    const world = await Worlds.create({ device, ...twist.worldOptions(1) });
    world.solver.meshEdgeMode = 'hash';
    world.solver.meshPad = pad;
    world.solver.meshEdgeRows = edgeRows;
    const scene = twist.buildNedoTwist(world, 1, { selfCollision: false });
    const cloth = scene.sheets[0];
    world.setSelfContact(cloth.set, { thickness: 0.004 });
    const dt = twist.WORLD.dt;
    const result = await trace(world, [cloth], dt, 0.004, Math.round(6 / dt), Math.round(Number(values['twist-to']) / dt), (k) => scene.frame(k * dt));
    out.twist = result;
    console.log(`twist tally 6 to ${values['twist-to']} s: ${JSON.stringify(result.tally)}; ${JSON.stringify(result.split)}`);
    for (const ev of result.events.slice(0, 12)) console.log(`  ${JSON.stringify(ev)}`);
    world.destroy();
  }

  if (errors.length) out.errors = errors;
  console.log(errors.length ? `device errors: ${errors.join(' | ')}` : 'no device errors');
} finally {
  if (values.json) writeFileSync(values.json, JSON.stringify(out, null, 2));
}
