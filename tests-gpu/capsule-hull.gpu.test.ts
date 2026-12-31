// Capsules against convex hulls (STE-4440, 2026-12-30; src/avbd3d/gpu/wgsl-capsule-hull.ts; docs/API.md "Capsules").
//
// The CPU reference has no hull narrowphase, so the contacts are checked against exact geometry in f64, slowly: the
// distance from the segment to the hull by golden section over the distance from a point to the hull's faces, and, where
// the segment enters the hull, the shortest way out over every separating axis. Bounds, written before the first run:
//   1. Random poses, a quarter of them along one of the hull's edges, five shapes and four capsules, side by side in one solver:
//      a. A contact exactly where the distance is under the radius (a band of 1e-5 m either way is not judged).
//      b. The deepest contact's depth within 2e-5 m, and with the segment outside the hull, the normal within 0.01 rad
//         of the closest points' direction (where they are over 1 mm apart), or what the face rule gives away: a face as
//         near within CAPSULE_FACE_TIE t of the size takes the normal, √(2t / gap) at most.
//      c. With the segment through the hull: a depth from the shortest way out to 1/0.95 of it.
//      d. Outside, each contact's depth is the radius less the exact distance from its own point on the segment to the
//         hull, within 2e-5 m, and its point on the hull is on it, within 2e-5 m. (The second was first written for every
//         contact. A capsule along an edge, up to 8° off it, has two at the ends of the shared length, placed along the
//         closest point's normal as capsuleBox places them, so those may be beside the edge; the first holds for them.)
//   2. A box made as a hull and the same box: the same deepest depth within 2e-5 m and the same number of contacts, for
//      every pose whose segment stays outside the box. One exception: a capsule along an edge, past the edge's end. The box
//      then keeps the corner alone however slight the angle, a hull both ends of the shared length. (First written as under
//      5% of the poses, a guess at how often; they are 75 of 989. Now each must be that case: the axis within
//      CAPSULE_PARALLEL of an edge, one corner contact on the box, both ends on one edge of the hull; 1d checks their depths.)
//   3. At rest: a capsule lying on a hull is within 0.1 mm of one on the same box after 1 s and after 3 s, and its speed is then
//      under 5 mm/s (first written as within 1 mm of touching and still; every shape rests in the contact margin, and
//      creeps the last millimetres into it, STE-3700); one on a 20° slope made of a
//      hull rolls down it as far as on the same slope made of a box, within 1%.
//   4. The same pair where either or both are parts of a compound: the lying capsule within 1 mm of a plain one on a box.
//   5. A heap of capsules, hulls, boxes and compounds of both falls into a tray, and nothing ends under its floor.
//   6. With `ccd`, bodies at 40, 90 and 200 m/s, 16 phases of a step each, stay on their side of a 2 cm hull plate (capsules) and a rod
//      3 cm in radius (hulls), as bodies and as parts of compounds; without it, more than half go through.

import assert from 'node:assert/strict';
import { CAPSULE_HULL_EDGE, CAPSULE_HULL_POINT } from '../src/avbd3d/gpu/compound-keys.ts';
import { GpuSolver3D, type GpuContact } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { CAPSULE_FACE_TIE, CAPSULE_PARALLEL, Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { hull, type HullShape } from '../src/avbd3d/shapes.ts';
import { World, type Body, type Vec3 } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { device, gpuTest } from './device.ts';
import { hullOf, hullPoints } from './poly-oracle.ts';

type V = number[];
type Q = [number, number, number, number];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mad = (a: V, b: V, s: number): V => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const dot = (a: V, b: V): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): V => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V): number => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V): V => mad([0, 0, 0], a, 1 / len(a));
const turn = (q: Q, v: V): V => { const t = mad([0, 0, 0], cross(q, v), 2); return mad(mad(v, t, q[3]), cross(q, t), 1); };
const back = (q: Q, v: V): V => turn([-q[0], -q[1], -q[2], q[3]], v);

// --- Exact geometry, in the hull's own frame ---------------------------------------------------------------------

interface Solid { v: V[]; faces: { n: V; w: number; loop: V[] }[] }
function solid(shape: HullShape): Solid {
  const v = Array.from({ length: shape.vertices.length / 3 }, (_, i) => [...shape.vertices.subarray(3 * i, 3 * i + 3)]);
  // Its planes, from its own vertices: every plane through three of them with all the others behind
  const faces: Solid['faces'] = [];
  for (let i = 0; i < v.length; i++) for (let j = i + 1; j < v.length; j++) for (let k = j + 1; k < v.length; k++) {
    let n = cross(sub(v[j], v[i]), sub(v[k], v[i]));
    if (len(n) < 1e-9) continue;
    n = unit(n);
    let w = dot(n, v[i]);
    if (v.every((p) => dot(n, p) - w > -1e-6)) { n = mad([0, 0, 0], n, -1); w = -w; }
    if (!v.every((p) => dot(n, p) - w < 1e-6) || faces.some((f) => dot(f.n, n) > 1 - 1e-9 && Math.abs(f.w - w) < 1e-6)) continue;
    const on = v.filter((p) => Math.abs(dot(n, p) - w) < 1e-6), c = on.reduce((s, p) => mad(s, p, 1 / on.length), [0, 0, 0]);
    const x = unit(sub(on[0], c)), y = cross(n, x);
    faces.push({ n, w, loop: on.sort((p, q) => Math.atan2(dot(sub(p, c), y), dot(sub(p, c), x)) - Math.atan2(dot(sub(q, c), y), dot(sub(q, c), x))) });
  }
  return { v, faces };
}
/** The hull's closest point to p, and its distance (0 and p itself inside). */
function closest(s: Solid, p: V): { d: number; q: V } {
  if (s.faces.every((f) => dot(f.n, p) <= f.w)) return { d: 0, q: p };
  let best = { d: Infinity, q: p };
  for (const f of s.faces) {
    const off = dot(f.n, p) - f.w;
    if (off <= 0) continue;
    let q = mad(p, f.n, -off), inside = true, edge = { d: Infinity, q };
    f.loop.forEach((a, i) => {
      const e = sub(f.loop[(i + 1) % f.loop.length], a);
      if (dot(cross(f.n, e), sub(q, a)) < 0) inside = false;
      const x = mad(a, e, Math.min(Math.max(dot(sub(p, a), e) / dot(e, e), 0), 1)), d = len(sub(p, x));
      if (d < edge.d) edge = { d, q: x };
    });
    if (!inside) q = edge.q;
    const d = len(sub(p, q));
    if (d < best.d) best = { d, q };
  }
  return best;
}
interface Truth { gap: number; n: V | null; crossing: boolean }
/** Segment a to a + d against the hull: the gap (negative: the shortest way out) and, apart, the direction from the hull. */
function truth(s: Solid, a: V, d: V): Truth {
  let lo = 0, hi = 1;
  const f = (t: number) => closest(s, mad(a, d, t)).d;
  for (let i = 0; i < 90; i++) { const x = hi - (hi - lo) * 0.6180339887498949, y = lo + (hi - lo) * 0.6180339887498949; if (f(x) <= f(y)) hi = y; else lo = x; }
  const t = [0, 1, (lo + hi) / 2].reduce((m, x) => (f(x) < f(m) ? x : m));
  const p = mad(a, d, t), c = closest(s, p);
  if (c.d > 1e-7) return { gap: c.d, n: unit(sub(p, c.q)), crossing: false };
  let most = -Infinity;
  const axis = (n: V) => { most = Math.max(most, Math.min(dot(n, a), dot(n, mad(a, d, 1))) - Math.max(...s.v.map((v) => dot(n, v)))); };
  for (const face of s.faces) {
    axis(face.n);
    face.loop.forEach((v, i) => { const n = cross(d, sub(face.loop[(i + 1) % face.loop.length], v)); if (len(n) > 1e-6 * len(d)) { axis(unit(n)); axis(unit(mad([0, 0, 0], n, -1))); } });
  }
  return { gap: most, n: null, crossing: true };
}

// --- Random poses, side by side ------------------------------------------------------------------------------------

const SHAPES: Record<string, HullShape> = Object.fromEntries(Object.entries(hullPoints()).map(([k, p]) => [k, hullOf(p, 0.5)]));
SHAPES.box = hullOf([-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].flatMap((z) => [0.5 * x, 0.3 * y, 0.4 * z]))), 1);
const SOLIDS: Record<string, Solid> = Object.fromEntries(Object.entries(SHAPES).map(([k, s]) => [k, solid(s)]));
const CAPSULES: [radius: number, half: number][] = [[0.15, 0.4], [0.05, 0.8], [0.3, 0.1], [0.1, 0]];

interface Pose { shape: string; r: number; h: number; hullAt: V; hullQ: Q; at: V; q: Q }
function poses(shapes: string[], per: number, seed: number): Pose[] {
  const rand = random(seed), out: Pose[] = [];
  const q = (): Q => { const u = unit([rand() - 0.5, rand() - 0.5, rand() - 0.5]), a = Math.PI * rand(); return [u[0] * Math.sin(a), u[1] * Math.sin(a), u[2] * Math.sin(a), Math.cos(a)]; };
  for (const shape of shapes) for (const [r, h] of CAPSULES) for (let i = 0; i < per; i++) {
    const k = out.length, hullAt = [3 * (k % 24) - 36, 3 * (Math.floor(k / 24) % 24) - 36, 3 * Math.floor(k / 576)];
    const pose: Pose = { shape, r, h, hullAt, hullQ: q(), at: mad(hullAt, unit([rand() - 0.5, rand() - 0.5, rand() - 0.5]), 0.9 * rand()), q: q() };
    if (i % 4 === 3) {
      // Along an edge, up to about 6° off it, outwards between its two faces
      const { faces } = SOLIDS[shape], f = faces[Math.floor(rand() * faces.length)], k = Math.floor(rand() * f.loop.length);
      const v0 = f.loop[k], v1 = f.loop[(k + 1) % f.loop.length], g = faces.find((o) => o !== f && o.loop.includes(v0) && o.loop.includes(v1))!;
      const axis = unit(mad(unit(sub(v1, v0)), unit([rand() - 0.5, rand() - 0.5, rand() - 0.5]), 0.1 * rand()));
      const out1 = unit(mad(f.n, g.n, 0.3 + rand()));
      pose.at = mad(hullAt, turn(pose.hullQ, mad(mad(v0, sub(v1, v0), rand()), out1, r * (0.4 + 0.7 * rand()))), 1);
      // The turn that takes y to the axis
      const y = turn(pose.hullQ, axis), c = cross([0, 1, 0], y), s = Math.hypot(...c, 1 + y[1]);
      pose.q = [c[0] / s, c[1] / s, c[2] / s, (1 + y[1]) / s];
    }
    out.push(pose);
  }
  return out;
}
/** One step without gravity or iterations, and each pose's contacts; \`asBox\`: the box shape as a box body. */
async function contacts(list: Pose[], asBox = false): Promise<GpuContact[][]> {
  const ref = new Solver();
  ref.gravity = 0;
  for (const p of list) {
    if (asBox) { const b = new Rigid(ref, [1, 0.6, 0.8], 0, 0.5, p.hullAt); b.positionAng.set(p.hullQ); } else hull(ref, SHAPES[p.shape], 0, 0.5, p.hullAt, p.hullQ);
    new Capsule(ref, p.r, p.h, 1, 0.5, p.at, p.q);
  }
  const gpu = new GpuSolver3D(device!, ref, { spatialSort: false });
  gpu.params.iterations = 0;
  gpu.step();
  const all = await gpu.readContactList();
  const out = list.map((_, i) => all.filter((c) => c.a === gpu.gpuIndex(2 * i + 1) || c.b === gpu.gpuIndex(2 * i + 1)));
  // Normals and arms seen from the capsule, whichever side it was
  const mine = out.map((cs, i) => cs.map((c) => (c.a === gpu.gpuIndex(2 * i + 1) ? c : { ...c, a: c.b, b: c.a, rA: c.rB, rB: c.rA, normal: c.normal.map((x) => -x) })));
  gpu.destroy();
  return mine;
}
const world = (at: V, q: Q, r: V): V => mad(at, turn(q, r), 1);
/** How deep a contact is: its two points along the normal (from the hull to the capsule). */
const depth = (p: Pose, c: GpuContact): number => dot(sub(world(p.hullAt, p.hullQ, c.rB), world(p.at, p.q, c.rA)), c.normal);

gpuTest('random poses: contacts, depths and normals against exact geometry', async () => {
  const list = poses(Object.keys(SHAPES), 100, 41);
  const found = await contacts(list);
  const worst = { depth: 0, own: 0, angle: 0, long: 1 };
  const count = { apart: 0, touching: 0, crossing: 0, two: 0, edge: 0 };
  list.forEach((p, i) => {
    const u = turn(p.q, [0, 1, 0]), a = back(p.hullQ, sub(mad(p.at, u, -p.h), p.hullAt)), d = back(p.hullQ, mad([0, 0, 0], u, 2 * p.h));
    const t = truth(SOLIDS[p.shape], a, d), cs = found[i], name = `pose ${i} (${p.shape}, r ${p.r}, h ${p.h}), gap ${t.gap}`;
    if (Math.abs(t.gap - p.r) < 1e-5) return;
    assert.equal(cs.length > 0, t.gap < p.r, `${name}: ${cs.length} contacts`);
    if (!cs.length) { count.apart++; return; }
    const deepest = Math.max(...cs.map((c) => depth(p, c)));
    if (cs.length > 1) count.two++;
    if (t.crossing) {
      count.crossing++;
      worst.long = Math.max(worst.long, (deepest - p.r) / Math.max(-t.gap, 1e-3));
      assert.ok(deepest - p.r > -t.gap - 2e-5 && deepest - p.r < -t.gap / 0.95 + 2e-5, `${name}: depth ${deepest - p.r} past the core`);
      return;
    }
    count.touching++;
    worst.depth = Math.max(worst.depth, Math.abs(deepest - (p.r - t.gap)));
    assert.ok(Math.abs(deepest - (p.r - t.gap)) < 2e-5, `${name}: depth ${deepest}, not ${p.r - t.gap}`);
    if (t.gap > 1e-3) {
      const angle = len(cross(back(p.hullQ, cs[0].normal), t.n!));
      worst.angle = Math.max(worst.angle, angle);
      const tie = Math.sqrt(2.2 * CAPSULE_FACE_TIE * (Math.max(...SHAPES[p.shape].size) / 2 + p.r) / t.gap);
      assert.ok(angle < Math.max(0.01, tie) && dot(back(p.hullQ, cs[0].normal), t.n!) > 0, `${name}: normal ${angle} rad off`);
    }
    for (const c of cs) {
      const off = Math.max(...SOLIDS[p.shape].faces.map((f) => dot(f.n, c.rB) - f.w));
      const alongEdge = (c.feature & 0x1ff) >= CAPSULE_HULL_EDGE && (c.feature & 0x1ff) < CAPSULE_HULL_POINT;
      if (alongEdge) count.edge++;
      else assert.ok(Math.abs(off) < 2e-5, `${name}: a contact ${off} off the hull`);
      // Its point on the segment: r inwards from its point on the capsule
      const core = back(p.hullQ, sub(mad(world(p.at, p.q, c.rA), c.normal, p.r), p.hullAt)), own = p.r - closest(SOLIDS[p.shape], core).d;
      worst.own = Math.max(worst.own, Math.abs(depth(p, c) - own));
      assert.ok(Math.abs(depth(p, c) - own) < 2e-5, `${name}: a contact ${depth(p, c)} deep where the hull is ${own} (key ${c.feature & 0x1ff})`);
    }
  });
  console.log('poses', JSON.stringify(count), 'worst', JSON.stringify(worst));
  assert.ok(count.apart > 200 && count.touching > 200 && count.crossing > 200 && count.two > 50 && count.edge > 10, 'the poses cover every case');
});

gpuTest('a box made as a hull meets a capsule as the box does', async () => {
  const list = poses(['box'], 700, 7), s = SOLIDS.box;
  const [asHull, asBox] = [await contacts(list), await contacts(list, true)];
  let same = 0, worst = 0, more = 0;
  const differ: string[] = [];
  list.forEach((p, i) => {
    const u = turn(p.q, [0, 1, 0]), a = back(p.hullQ, sub(mad(p.at, u, -p.h), p.hullAt)), d = back(p.hullQ, mad([0, 0, 0], u, 2 * p.h));
    const t = truth(s, a, d);
    if (t.crossing || Math.abs(t.gap - p.r) < 1e-5) return;
    const along = asHull[i].some((c) => (c.feature & 0x1ff) >= CAPSULE_HULL_EDGE && (c.feature & 0x1ff) < CAPSULE_HULL_POINT);
    if (along && asHull[i].length > asBox[i].length) {
      more++;
      const keys = asHull[i].map((c) => c.feature & 0x1ff), corner = asBox[i][0];
      assert.ok(Math.max(...d.map(Math.abs)) > CAPSULE_PARALLEL * len(d), `pose ${i}: two contacts and not along an edge`);
      assert.ok(asBox[i].length === 1 && [0.5, 0.3, 0.4].every((h, k) => Math.abs(Math.abs(corner.rB[k]) - h) < 1e-5), `pose ${i}: not at a corner of the box`);
      assert.ok(keys[0] < CAPSULE_HULL_POINT && keys[0] >> 1 === keys[1] >> 1 && (keys.length === 2 || (keys.length === 3 && keys[2] === CAPSULE_HULL_POINT)), `pose ${i}: keys ${keys}, not one edge's ends`);
    } else if (asHull[i].length !== asBox[i].length) { differ.push(`pose ${i}: ${asHull[i].length} contacts, ${asBox[i].length} on the box (gap ${t.gap})`); return; }
    if (!asBox[i].length) return;
    const off = Math.abs(Math.max(...asHull[i].map((c) => depth(p, c))) - Math.max(...asBox[i].map((c) => depth(p, c))));
    worst = Math.max(worst, off);
    same++;
    assert.ok(off < 2e-5, `pose ${i}: ${off} m apart in depth`);
  });
  console.log(`box as a hull: ${same} touching poses alike, worst ${worst} m; ${more} with more points along an edge`);
  assert.deepEqual(differ, []);
  assert.ok(same > 300 && more > 10);
});

// --- In a World ------------------------------------------------------------------------------------------------------

const points = (x: number, y: number, z: number) => [-1, 1].flatMap((i) => [-1, 1].flatMap((j) => [-1, 1].flatMap((k) => [0.5 * i * x, 0.5 * j * y, 0.5 * k * z])));
const lying: Q = [0, 0, Math.SQRT1_2, Math.SQRT1_2];
async function run(world: World, steps: number): Promise<void> { for (let i = 0; i < steps; i++) { world.step(); if (i % 10 === 9) await world.read(); } await world.read(); }

gpuTest('a capsule lies still on a hull, and rolls down one as on a box', async () => {
  const rolled: number[] = [], rest: V[] = [];
  for (const made of ['hull', 'box']) {
    const w = await World.create({ device: device!, maxBodies: 16, requireHulls: true });
    const place = { position: [0, 0, 0] as Vec3, fixed: true, friction: 1 };
    if (made === 'hull') w.addHull({ points: points(4, 1, 4), ...place }); else w.addBox({ size: [4, 1, 4], ...place });
    const c = w.addCapsule({ radius: 0.2, halfLength: 0.5, position: [0, 0.7, 0], rotation: lying, friction: 1 })!;
    await run(w, 60);
    rest.push([...c.position]);
    await run(w, 120);
    rest.push([...c.position]);
    assert.ok(len([...c.velocity]) < 5e-3, `${made}: still moving at ${[...c.velocity]}`);
    const a = Math.PI / 18, q: Q = [Math.sin(a), 0, 0, Math.cos(a)];
    const at: Vec3 = [20, 0, 0];
    if (made === 'hull') w.addHull({ points: points(4, 1, 12), position: at, rotation: q, fixed: true, friction: 1 }); else w.addBox({ size: [4, 1, 12], position: at, rotation: q, fixed: true, friction: 1 });
    const start = mad([...at], turn(q, [0, 0.7, -4]), 1) as Vec3;
    const roller = w.addCapsule({ radius: 0.2, halfLength: 0.5, position: start, rotation: lying, friction: 1 })!;
    await run(w, 90);
    rolled.push(len(sub([...roller.position], start)));
    w.destroy();
  }
  console.log(`after 3 s at ${rest[1]} on a hull, ${rest[3]} on a box; rolled ${rolled[0]} m and ${rolled[1]} m`);
  assert.ok(len(sub(rest[0], rest[2])) < 1e-4 && len(sub(rest[1], rest[3])) < 1e-4, JSON.stringify(rest));
  assert.ok(rolled[0] > 0.5 && Math.abs(rolled[0] - rolled[1]) < 0.01 * rolled[1], `${rolled}`);
});

gpuTest('compounds: capsule parts on hulls, capsules on hull parts, and part on part', async () => {
  const floor = points(4, 1, 4);
  for (const [name, base, top] of [['a capsule part on a hull', 'hull', 'part'], ['a capsule on a hull part', 'part', 'capsule'], ['a capsule part on a hull part', 'part', 'part']] as const) {
    const w = await World.create({ device: device!, maxBodies: 16, requireHulls: true });
    if (base === 'hull') w.addHull({ points: floor, position: [0, 0, 0], fixed: true }); else w.addCompound({ parts: [{ shape: 'hull', points: floor }], position: [0, 0, 0], fixed: true });
    const c = top === 'capsule' ? w.addCapsule({ radius: 0.2, halfLength: 0.5, position: [0, 0.7, 0], rotation: lying })! : w.addCompound({ parts: [{ shape: 'capsule', radius: 0.2, halfLength: 0.5 }], position: [0, 0.7, 0], rotation: lying })!;
    const plain = w.addCapsule({ radius: 0.2, halfLength: 0.5, position: [10, 0.7, 0], rotation: lying })!;
    w.addBox({ size: [4, 1, 4], position: [10, 0, 0], fixed: true });
    await run(w, 120);
    assert.ok(len(sub([...c.position], sub([...plain.position], [10, 0, 0]))) < 1e-3, `${name}: at ${[...c.position]}, on a box ${[...plain.position]}`);
    w.destroy();
  }
});

gpuTest('fast capsules stop at a thin hull plate, and fast hulls at a thin capsule rod, with ccd', async () => {
  const cube = points(0.3, 0.3, 0.3), plate = points(0.02, 4, 200), bar = { radius: 0.1, halfLength: 0.15 }, rod = { radius: 0.03, halfLength: 100 };
  const along: Q = [Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // Local y along z
  for (const [name, mover, fixed] of [['capsules at a plate', 'capsule', 'hull'], ['hulls at a rod', 'hull', 'capsule']] as const) for (const parts of [false, true]) {
    const through: number[] = [];
    for (const ccd of [true, false]) {
      const w = await World.create({ device: device!, maxBodies: 128, requireHulls: true, gravity: [0, 0, 0], ...(ccd ? { ccd: true } : {}) });
      if (fixed === 'hull') { if (parts) w.addCompound({ parts: [{ shape: 'hull', points: plate }], fixed: true }); else w.addHull({ points: plate, fixed: true }); }
      else if (parts) w.addCompound({ parts: [{ shape: 'capsule', ...rod }], rotation: along, fixed: true }); else w.addCapsule({ ...rod, rotation: along, fixed: true });
      const all: Body[] = [];
      for (const [k, speed] of [40, 90, 200].entries()) for (let i = 0; i < 16; i++) {
        const position: Vec3 = [-2 - (speed / 60) * (i / 16), 0, 2 * (16 * k + i) - 48], velocity: Vec3 = [speed, 0, 0];
        const b = mover === 'capsule'
          ? (parts ? w.addCompound({ parts: [{ shape: 'capsule', ...bar }], position, velocity }) : w.addCapsule({ ...bar, position, velocity }))
          : (parts ? w.addCompound({ parts: [{ shape: 'hull', points: cube }], position, velocity }) : w.addHull({ points: cube, position, velocity }));
        all.push(b!);
      }
      await run(w, 60);
      through.push(all.filter((b) => b.position[0] > 0).length);
      w.destroy();
    }
    console.log(`${name}${parts ? ', as parts' : ''}: ${through[0]} of 48 through with ccd, ${through[1]} without`);
    assert.equal(through[0], 0, name);
    assert.ok(through[1] > 24, `${name}: the control`);
  }
});

gpuTest('a heap of capsules, hulls, boxes and compounds of both stays in its tray', async () => {
  for (const ccd of [false, true]) {
    const w = await World.create({ device: device!, maxBodies: 160, requireHulls: true, ...(ccd ? { ccd: true } : {}) });
    w.addHull({ points: points(8, 1, 8), position: [0, -0.5, 0], fixed: true });
    for (const [x, z] of [[4, 0], [-4, 0], [0, 4], [0, -4]]) w.addBox({ size: x ? [1, 6, 9] : [9, 6, 1], position: [x * 1.12, 2.5, z * 1.12], fixed: true });
    const rand = random(3), rock = hullPoints().irregular ?? Object.values(hullPoints())[0];
    const all: Body[] = Array.from({ length: 120 }, (_, i) => {
      const position: Vec3 = [5 * (rand() - 0.5), 1 + 0.12 * i, 5 * (rand() - 0.5)], u = unit([rand() - 0.5, rand() - 0.5, rand() - 0.5]), a = 3 * rand(), rotation: Q = [u[0] * Math.sin(a), u[1] * Math.sin(a), u[2] * Math.sin(a), Math.cos(a)];
      if (i % 4 === 0) return w.addCapsule({ radius: 0.2, halfLength: 0.4, position, rotation })!;
      if (i % 4 === 1) return w.addHull({ points: rock, position, rotation })!;
      if (i % 4 === 2) return w.addBox({ size: [0.6, 0.5, 0.7], position, rotation })!;
      return w.addCompound({ parts: [{ shape: 'capsule', radius: 0.12, halfLength: 0.4 }, { shape: 'hull', points: points(0.4, 0.4, 0.4), position: [0, 0.6, 0] }], position, rotation })!;
    });
    await run(w, 480);
    const low = Math.min(...all.map((b) => b.position[1])), fast = Math.max(...all.map((b) => len([...b.velocity])));
    console.log(`heap${ccd ? ' with CCD' : ''}: lowest centre ${low}, fastest ${fast} m/s`);
    assert.ok(low > 0.05, `lowest centre at ${low}`);
    assert.ok(all.every((b) => Math.abs(b.position[0]) < 4.2 && Math.abs(b.position[2]) < 4.2), 'inside the tray');
    w.destroy();
  }
});
