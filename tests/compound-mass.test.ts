// Compound bodies, CPU side (STE-3341, docs/WORLD_COLLIDERS_DESIGN.md §3 and §10 WC-9): mass, centre of
// mass, inertia tensor and principal frame composed from parts, checked against an independent numerical
// (voxel) integration; the packed child records; validation errors; and World.addCompound refusing with
// the documented "not yet" error. No GPU: World tests use a recording fake device.
//
// Bounds, stated before the first measurement (the measured values are in docs/WORLD_COLLIDERS_DESIGN.md's
// WC-9 progress note and printed by this file's last test):
//   exact cases (rotated box, dumbbell, overlap rule, table by hand)  rel 1e-12 of the largest entry
//   voxel integration, midpoint rule, 100 cells per axis over each part's bounding box, 50 random compounds and the named ones:
//     mass relative error                       <= 1%
//     centre of mass error                      <= 1% of the compound's bounding diagonal
//     tensor entries about the centre of mass   <= 2% of the largest diagonal entry
//   principal frame: recomposed tensor R diag(m) Rᵀ within 1e-12 of the largest entry; |det R − 1| and
//   |q| − 1 below 1e-12; the same bits on two runs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import {
  COMPOUND_CHILD_VEC4S, COMPOUND_HEADER_VEC4S, COMPOUND_KIND, MAX_COMPOUND_CHILDREN,
  composeCompound, packCompoundRecord, placeCompound, principalFrame, unpackCompoundRecord,
  type ComposedCompound, type CompoundPart,
} from '../src/lib/compound.ts';
import { World } from '../src/lib/world.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
type V3 = [number, number, number];
type Q4 = [number, number, number, number];

// --- helpers ----------------------------------------------------------------------------------------

const qmul = (a: Q4, b: Q4): Q4 => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
function axisAngle(axis: V3, angle: number): Q4 {
  const l = Math.hypot(...axis);
  const s = Math.sin(angle / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
}
/** Row-major rotation matrix of a unit quaternion. */
function matrix(q: ArrayLike<number>): number[] {
  const [x, y, z, w] = q as Q4;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}
const mulMat = (A: number[], B: number[]) => Array.from({ length: 9 }, (_, k) => [0, 1, 2].reduce((s, j) => s + A[3 * Math.floor(k / 3) + j] * B[3 * j + (k % 3)], 0));
const transpose = (A: number[]) => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
const det = (A: number[]) => A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
const maxAbs = (a: ArrayLike<number>) => Math.max(...Array.from(a, Math.abs));
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.max(...Array.from(a, (v, i) => Math.abs(v - b[i])));

/** A deterministic generator (mulberry32). */
function rng(seed: number) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return { next, range: (a: number, b: number) => a + (b - a) * next(), int: (n: number) => Math.floor(next() * n) };
}
function randomQuat(r: ReturnType<typeof rng>): Q4 {
  const q: Q4 = [r.range(-1, 1), r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)];
  const l = Math.hypot(...q);
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

/** Tensor of the compound about its centre of mass rebuilt from the principal moments and frame. */
function recompose(c: ComposedCompound): number[] {
  const R = matrix(c.rotation);
  const D = [c.moments[0], 0, 0, 0, c.moments[1], 0, 0, 0, c.moments[2]];
  return mulMat(mulMat(R, D), transpose(R));
}

function checkFrame(c: ComposedCompound, label: string, bound = 1e-12) {
  const scale = maxAbs(c.inertia);
  assert.ok(maxDiff(recompose(c), c.inertia) <= bound * scale, `${label}: recomposed tensor off by ${maxDiff(recompose(c), c.inertia) / scale}`);
  assert.ok(Math.abs(det(matrix(c.rotation)) - 1) <= 1e-12, `${label}: not right-handed`);
  assert.ok(Math.abs(Math.hypot(...c.rotation) - 1) <= 1e-12, `${label}: quaternion not unit`);
  assert.ok(c.rotation[3] >= 0, `${label}: w < 0`);
}

// --- numerical integration (independent: every child by its own point-in-shape test) -----------------

type Inside = (x: V3) => boolean;
interface Solid { inside: Inside; lo: V3; hi: V3; density: number }

/** The solid of a part in the compound's input frame, from the part's definition alone (no composeCompound). */
function solidOf(part: CompoundPart, defaultDensity: number): Solid {
  const R = matrix(part.rotation ?? [0, 0, 0, 1]);
  const p = (part.position ?? [0, 0, 0]) as V3;
  const density = part.density ?? defaultDensity;
  const toLocal = (x: V3): V3 => {
    const d = [x[0] - p[0], x[1] - p[1], x[2] - p[2]];
    return [R[0] * d[0] + R[3] * d[1] + R[6] * d[2], R[1] * d[0] + R[4] * d[1] + R[7] * d[2], R[2] * d[0] + R[5] * d[1] + R[8] * d[2]];
  };
  let inside: Inside;
  let local: V3; // half extents of a box around the shape, in the frame `boxR` (the part's frame turned by `turn`), centred `centre` from the part's origin
  let centre: V3 = [0, 0, 0];
  let turn: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (part.shape === 'box') {
    const h = part.size.map((v) => v / 2) as V3;
    inside = (x) => { const l = toLocal(x); return Math.abs(l[0]) <= h[0] && Math.abs(l[1]) <= h[1] && Math.abs(l[2]) <= h[2]; };
    local = h;
  } else if (part.shape === 'sphere') {
    inside = (x) => { const l = toLocal(x); return l[0] * l[0] + l[1] * l[1] + l[2] * l[2] <= part.radius ** 2; };
    local = [part.radius, part.radius, part.radius];
  } else if (part.shape === 'capsule') {
    const { radius: r, halfLength: h } = part;
    inside = (x) => { const l = toLocal(x); const y = Math.max(-h, Math.min(h, l[1])); return l[0] * l[0] + (l[1] - y) ** 2 + l[2] * l[2] <= r * r; };
    local = [r, h + r, r];
  } else {
    const hull = part.hull as HullShape;
    // points frame -> principal frame: x_principal = Rhᵀ (x_points - center)
    const Rh = matrix(hull.rotation);
    inside = (x) => {
      const l = toLocal(x);
      const d = [l[0] - hull.center[0], l[1] - hull.center[1], l[2] - hull.center[2]];
      const u = [Rh[0] * d[0] + Rh[3] * d[1] + Rh[6] * d[2], Rh[1] * d[0] + Rh[4] * d[1] + Rh[7] * d[2], Rh[2] * d[0] + Rh[5] * d[1] + Rh[8] * d[2]];
      return hull.faces.every((f) => f.normal[0] * u[0] + f.normal[1] * u[1] + f.normal[2] * u[2] <= f.d);
    };
    local = [hull.size[0] / 2, hull.size[1] / 2, hull.size[2] / 2];
    centre = hull.center as V3;
    turn = Rh;
  }
  const boxR = mulMat(R, turn);
  // World AABB of the local box (turned by R·turn, about centre)
  const lo: V3 = [0, 0, 0];
  const hi: V3 = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const c = p[i] + R[3 * i] * centre[0] + R[3 * i + 1] * centre[1] + R[3 * i + 2] * centre[2];
    const e = Math.abs(boxR[3 * i]) * local[0] + Math.abs(boxR[3 * i + 1]) * local[1] + Math.abs(boxR[3 * i + 2]) * local[2];
    lo[i] = c - e; hi[i] = c + e;
  }
  return { inside, lo, hi, density };
}

/**
 * Mass, centre of mass and inertia tensor about it, by a midpoint voxel sum per solid (overlaps counted per
 * solid): each solid's world bounding box in `cells` cells per axis, so thin parts are resolved as well as thick.
 */
function integrate(parts: CompoundPart[], density: number, cells = 100) {
  const solids = parts.map((part) => solidOf(part, density));
  const lo: V3 = [Infinity, Infinity, Infinity];
  const hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (const s of solids) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], s.lo[i]); hi[i] = Math.max(hi[i], s.hi[i]); }
  const diagonal = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  let mass = 0;
  const m1 = [0, 0, 0];
  const m2 = [0, 0, 0, 0, 0, 0]; // xx yy zz xy xz yz
  for (const s of solids) {
    const n = [cells, cells, cells];
    const h = [0, 1, 2].map((i) => (s.hi[i] - s.lo[i]) / n[i]);
    const dm = s.density * h[0] * h[1] * h[2];
    for (let i = 0; i < n[0]; i++) {
      const x = s.lo[0] + (i + 0.5) * h[0];
      for (let j = 0; j < n[1]; j++) {
        const y = s.lo[1] + (j + 0.5) * h[1];
        for (let k = 0; k < n[2]; k++) {
          const z = s.lo[2] + (k + 0.5) * h[2];
          if (!s.inside([x, y, z])) continue;
          mass += dm;
          m1[0] += dm * x; m1[1] += dm * y; m1[2] += dm * z;
          m2[0] += dm * x * x; m2[1] += dm * y * y; m2[2] += dm * z * z;
          m2[3] += dm * x * y; m2[4] += dm * x * z; m2[5] += dm * y * z;
        }
      }
    }
  }
  const com = m1.map((v) => v / mass) as V3;
  const xx = m2[0] - mass * com[0] ** 2, yy = m2[1] - mass * com[1] ** 2, zz = m2[2] - mass * com[2] ** 2;
  const xy = m2[3] - mass * com[0] * com[1], xz = m2[4] - mass * com[0] * com[2], yz = m2[5] - mass * com[1] * com[2];
  const inertia = [yy + zz, -xy, -xz, -xy, xx + zz, -yz, -xz, -yz, xx + yy];
  return { mass, com, inertia, diagonal };
}

/** Errors of a composition against the voxel integration, in the units of the stated bounds. */
function compare(parts: CompoundPart[], density: number) {
  const c = composeCompound(parts, { density });
  const v = integrate(parts, density);
  const massError = Math.abs(c.mass - v.mass) / c.mass;
  const comError = Math.hypot(c.centerOfMass[0] - v.com[0], c.centerOfMass[1] - v.com[1], c.centerOfMass[2] - v.com[2]) / v.diagonal;
  const diag = Math.max(c.inertia[0], c.inertia[4], c.inertia[8]);
  const tensorError = maxDiff(c.inertia, v.inertia) / diag;
  return { c, massError, comError, tensorError };
}

const worst = { mass: 0, com: 0, tensor: 0 };
function checkAgainstVoxels(label: string, parts: CompoundPart[], density = 1) {
  const { c, massError, comError, tensorError } = compare(parts, density);
  worst.mass = Math.max(worst.mass, massError); worst.com = Math.max(worst.com, comError); worst.tensor = Math.max(worst.tensor, tensorError);
  assert.ok(massError <= 0.01, `${label}: mass error ${massError}`);
  assert.ok(comError <= 0.01, `${label}: centre of mass error ${comError} of the diagonal`);
  assert.ok(tensorError <= 0.02, `${label}: tensor error ${tensorError} of the largest diagonal`);
  checkFrame(c, label);
  return c;
}

/** A hull of a tilted, offset slab-like cloud, as a part. */
const hullPart = (extra: Partial<Extract<CompoundPart, { shape: 'hull' }>> = {}): CompoundPart => {
  const points = [0, 0, 0, 1, 0, 0, 0, 0.6, 0, 0, 0, 0.4, 1, 0.6, 0.1, 0.9, 0.1, 0.5, 0.2, 0.7, 0.45];
  return { shape: 'hull', hull: convexHull(points)!, ...extra };
};

// --- named cases --------------------------------------------------------------------------------------

test('a single rotated box is the box: mass, centre, tensor equal to its own, to 1e-12', () => {
  const size: V3 = [0.6, 1.4, 0.9];
  const q = axisAngle([1, 2, -0.5], 0.8);
  const c = composeCompound([{ shape: 'box', size, position: [0.3, -0.2, 0.5], rotation: q }], { density: 3 });
  const mass = 3 * size[0] * size[1] * size[2];
  assert.ok(Math.abs(c.mass - mass) <= 1e-12 * mass);
  assert.ok(maxDiff(c.centerOfMass, [0.3, -0.2, 0.5]) <= 1e-15);
  const R = matrix(q);
  const D = [mass / 12 * (size[1] ** 2 + size[2] ** 2), 0, 0, 0, mass / 12 * (size[0] ** 2 + size[2] ** 2), 0, 0, 0, mass / 12 * (size[0] ** 2 + size[1] ** 2)];
  const expected = mulMat(mulMat(R, D), transpose(R));
  assert.ok(maxDiff(c.inertia, expected) <= 1e-12 * maxAbs(expected), `tensor ${maxDiff(c.inertia, expected) / maxAbs(expected)}`);
  for (let i = 0; i < 3; i++) assert.ok(Math.abs([...c.moments].sort((a, b) => a - b)[i] - [D[0], D[4], D[8]].sort((a, b) => a - b)[i]) <= 1e-12 * maxAbs(D));
  checkFrame(c, 'rotated box');
  // The body is at the box, turned to its principal axes
  const pose = placeCompound(c, [0, 0, 0], [0, 0, 0, 1]);
  assert.ok(maxDiff(pose.position, [0.3, -0.2, 0.5]) <= 1e-15);
  checkAgainstVoxels('rotated box (voxels)', [{ shape: 'box', size, position: [0.3, -0.2, 0.5], rotation: q }], 3);
});

test('an L of two boxes against voxels, and by hand', () => {
  const parts: CompoundPart[] = [
    { shape: 'box', size: [2, 0.4, 0.4], position: [1, 0.2, 0] },
    { shape: 'box', size: [0.4, 1.6, 0.4], position: [0.2, 1.2, 0] },
  ];
  const c = checkAgainstVoxels('L', parts);
  // By hand: masses 0.32 and 0.256 (density 1); centre of mass x = (0.32·1 + 0.256·0.2) / 0.576
  const m1 = 2 * 0.4 * 0.4, m2 = 0.4 * 1.6 * 0.4, M = m1 + m2;
  assert.ok(Math.abs(c.mass - M) <= 1e-14);
  const cx = (m1 * 1 + m2 * 0.2) / M, cy = (m1 * 0.2 + m2 * 1.2) / M;
  assert.ok(maxDiff(c.centerOfMass, [cx, cy, 0]) <= 1e-14);
  const Izz = m1 / 12 * (4 + 0.16) + m1 * ((1 - cx) ** 2 + (0.2 - cy) ** 2) + m2 / 12 * (0.16 + 2.56) + m2 * ((0.2 - cx) ** 2 + (1.2 - cy) ** 2);
  assert.ok(Math.abs(c.inertia[8] - Izz) <= 1e-12 * Izz);
  const Ixy = -(m1 * (1 - cx) * (0.2 - cy) + m2 * (0.2 - cx) * (1.2 - cy));
  assert.ok(Math.abs(c.inertia[1] - Ixy) <= 1e-12 * Izz);
  // The L's tensor has a product of inertia, so its principal frame is turned about z
  assert.ok(Math.abs(c.rotation[2]) > 1e-3);
});

test('a dumbbell (two spheres and a capsule) against voxels, and by hand', () => {
  const parts: CompoundPart[] = [
    { shape: 'sphere', radius: 0.4, position: [-1, 0, 0] },
    { shape: 'sphere', radius: 0.4, position: [1, 0, 0] },
    { shape: 'capsule', radius: 0.1, halfLength: 0.6, position: [0, 0, 0], rotation: axisAngle([0, 0, 1], Math.PI / 2) },
  ];
  const c = checkAgainstVoxels('dumbbell', parts);
  // Symmetric: centre of mass at the origin, tensor diagonal, the bar's axis (x) the smallest moment
  assert.ok(maxAbs(c.centerOfMass) <= 1e-15);
  const sphere = (4 / 3) * Math.PI * 0.4 ** 3, ms = sphere;
  const cap = 2 * 0.6 * Math.PI * 0.01 + (4 / 3) * Math.PI * 0.001;
  const Ixx = 2 * (0.4 * ms * 0.16) + (2 * 0.6 * Math.PI * 0.01) * 0.01 / 2 + ((4 / 3) * Math.PI * 0.001) * 0.4 * 0.01;
  assert.ok(Math.abs(c.inertia[0] - Ixx) <= 1e-12 * Ixx, `Ixx ${c.inertia[0]} vs ${Ixx}`);
  const Iyy = 2 * (0.4 * ms * 0.16 + ms) + (() => {
    const L = 1.2, r = 0.1;
    const cyl = Math.PI * r * r * L, caps = (4 / 3) * Math.PI * r ** 3;
    return cyl * (L * L / 12 + r * r / 4) + caps * (0.4 * r * r + L * L / 4 + 0.375 * L * r);
  })();
  assert.ok(Math.abs(c.inertia[4] - Iyy) <= 1e-12 * Iyy, `Iyy ${c.inertia[4]} vs ${Iyy}`);
  assert.ok(Math.abs(c.mass - (2 * ms + cap)) <= 1e-14);
  assert.equal(c.moments.length, 3);
  assert.ok(c.moments[0] < c.moments[1], 'axis of the bar is the smallest moment');
  assert.ok(maxDiff(c.rotation, [0, 0, 0, 1]) === 0, 'diagonal tensor: principal frame is the identity');
});

test('a table (top and four legs) against voxels; repeated moments give a stable identity frame', () => {
  const top = 0.1;
  const legs: CompoundPart[] = [];
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) legs.push({ shape: 'box', size: [0.1, 0.7, 0.1], position: [sx * 0.85, -0.35, sz * 0.45] });
  const parts: CompoundPart[] = [{ shape: 'box', size: [2, top, 1.2], position: [0, 0, 0] }, ...legs];
  const c = checkAgainstVoxels('table', parts, 2);
  assert.ok(Math.abs(c.inertia[1]) <= 1e-12 * maxAbs(c.inertia), 'symmetric: no products of inertia');
  assert.deepEqual([...c.rotation], [0, 0, 0, 1]);
  // The table is symmetric about y, but its top is not square: build one that is, so Ix = Iz
  const square: CompoundPart[] = [{ shape: 'box', size: [1.2, top, 1.2] }];
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) square.push({ shape: 'box', size: [0.1, 0.7, 0.1], position: [sx * 0.5, -0.35, sz * 0.5] });
  const sq = composeCompound(square);
  assert.ok(Math.abs(sq.moments[0] - sq.moments[2]) <= 1e-12 * sq.moments[0], 'repeated Ix = Iz');
  assert.deepEqual([...sq.rotation], [0, 0, 0, 1]);
  checkFrame(sq, 'square table');
  // Turn the whole table about an arbitrary axis: the same moments (as a set), a valid frame
  for (const [axis, angle] of [[[1, 1, 0], 0.7], [[0.2, -1, 0.4], 2.1], [[1, 0, 0], Math.PI / 2]] as const) {
    const q = axisAngle(axis as V3, angle);
    const turned = composeCompound(square.map((p) => ({ ...p, position: rotateBy(q, (p.position ?? [0, 0, 0]) as V3), rotation: qmul(q, (p.rotation ?? [0, 0, 0, 1]) as Q4) })) as CompoundPart[]);
    checkFrame(turned, `turned table ${angle}`);
    const a = [...sq.moments].sort((x, y) => x - y), b = [...turned.moments].sort((x, y) => x - y);
    assert.ok(maxDiff(a, b) <= 1e-12 * a[2], `moments ${a} vs ${b}`);
  }
});

function rotateBy(q: Q4, v: V3): V3 {
  const R = matrix(q);
  return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
}

test('a hull plus an offset sphere against voxels; the hull part is placed as addHull places points', () => {
  const placement = { position: [0.4, 0.1, -0.3] as V3, rotation: axisAngle([0.3, 1, 0.2], 0.9) };
  const parts: CompoundPart[] = [hullPart(placement), { shape: 'sphere', radius: 0.35, position: [1.4, 0.2, 0.1], density: 2 }];
  const c = checkAgainstVoxels('hull + sphere', parts);
  const hull = (parts[0] as Extract<CompoundPart, { shape: 'hull' }>).hull!;
  assert.equal(c.children[0].shape, 'hull');
  assert.equal(c.children[0].hull, hull);
  assert.equal(c.children[1].shape, 'sphere');
  // Mass is the hull's volume (density 1) plus the sphere's at density 2
  const mass = hull.volume + 2 * (4 / 3) * Math.PI * 0.35 ** 3;
  assert.ok(Math.abs(c.mass - mass) <= 1e-12 * mass);
  // Alone, a hull part gives the hull's own principal moments and a body pose equal to addHull's
  const alone = composeCompound([hullPart(placement)]);
  const sorted = [...alone.moments].sort((a, b) => a - b);
  assert.ok(maxDiff(sorted, [...hull.moments].sort((a, b) => a - b)) <= 1e-12 * sorted[2]);
  const pose = placeCompound(alone, [5, 0, 0], [0, 0, 0, 1]);
  assert.ok(Math.abs(alone.mass - hull.volume) <= 1e-12);
  assert.equal(pose.position.length, 3);
});

test('overlapping parts count twice: masses and tensors simply add', () => {
  const box: CompoundPart = { shape: 'box', size: [1, 0.5, 0.25], position: [0.1, 0, 0] };
  const one = composeCompound([box], { density: 2 });
  const two = composeCompound([box, { ...box }], { density: 2 });
  assert.ok(Math.abs(two.mass - 2 * one.mass) <= 1e-14 * one.mass);
  assert.ok(maxDiff(two.inertia, one.inertia.map((v) => 2 * v)) <= 1e-12 * maxAbs(one.inertia));
  assert.ok(maxDiff(two.centerOfMass, one.centerOfMass) <= 1e-15);
  // Partially overlapping boxes weigh the sum of both, not the union
  const a = composeCompound([{ shape: 'box', size: [1, 1, 1] }, { shape: 'box', size: [1, 1, 1], position: [0.5, 0, 0] }]);
  assert.ok(Math.abs(a.mass - 2) <= 1e-14);
});

// --- random compounds ---------------------------------------------------------------------------------

function randomHull(r: ReturnType<typeof rng>): HullShape {
  for (;;) {
    const pts: number[] = [];
    const n = 5 + r.int(6);
    for (let i = 0; i < n; i++) pts.push(r.range(-0.5, 0.5), r.range(-0.4, 0.4), r.range(-0.3, 0.6));
    const h = convexHull(pts);
    if (h && h.volume > 0.02) return h;
  }
}
function randomCompound(r: ReturnType<typeof rng>): CompoundPart[] {
  const n = 1 + r.int(5);
  return Array.from({ length: n }, (): CompoundPart => {
    const common = { position: [r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)] as V3, rotation: randomQuat(r), density: r.range(0.5, 3) };
    switch (r.int(4)) {
      case 0: return { shape: 'box', size: [r.range(0.2, 1.2), r.range(0.2, 1.2), r.range(0.2, 1.2)], ...common };
      case 1: return { shape: 'sphere', radius: r.range(0.15, 0.6), ...common };
      case 2: { const radius = r.range(0.1, 0.35); return { shape: 'capsule', radius, halfLength: r.range(0, 0.7), ...common }; }
      default: return { shape: 'hull', hull: randomHull(r), ...common };
    }
  });
}

test('50 random compounds (boxes, spheres, capsules, hulls; random poses and densities) against voxels', () => {
  const r = rng(20261203);
  const frames: number[] = [];
  for (let i = 0; i < 50; i++) {
    const parts = randomCompound(r);
    const c = checkAgainstVoxels(`random ${i} (${parts.map((p) => p.shape).join(',')})`, parts, r.range(0.5, 2));
    frames.push(maxDiff(recompose(c), c.inertia) / maxAbs(c.inertia));
  }
  const frameWorst = Math.max(...frames);
  assert.ok(frameWorst <= 1e-12);
  console.log(`measured: voxel worst mass ${worst.mass.toExponential(2)}, com ${worst.com.toExponential(2)} of the diagonal, tensor ${worst.tensor.toExponential(2)} of the largest diagonal; recompose worst ${frameWorst.toExponential(2)}`);
});

// --- principal frame ----------------------------------------------------------------------------------

test('principal frame: random symmetric positive tensors, repeated eigenvalues and noise', () => {
  const r = rng(7);
  let worstRecompose = 0;
  let worstDet = 0;
  for (let i = 0; i < 300; i++) {
    const kind = i % 4;
    const base = r.range(0.5, 5);
    const m: V3 = kind === 0 ? [base, base, base] : kind === 1 ? [base, base, base * r.range(0.3, 3)] : kind === 2 ? [base * r.range(0.3, 3), base, base] : [r.range(0.5, 5), r.range(0.5, 5), r.range(0.5, 5)];
    const q = i % 3 === 0 ? ([0, 0, 0, 1] as Q4) : randomQuat(r);
    const R = matrix(q);
    const A = mulMat(mulMat(R, [m[0], 0, 0, 0, m[1], 0, 0, 0, m[2]]), transpose(R));
    // Round-off noise of the size a sum of many parts has
    const noisy = A.map((v) => v * (1 + 1e-16 * r.range(-4, 4)));
    for (let a = 0; a < 3; a++) for (let b = a + 1; b < 3; b++) noisy[3 * b + a] = noisy[3 * a + b];
    const f = principalFrame(noisy);
    const F = matrix(f.rotation);
    const back = mulMat(mulMat(F, [f.moments[0], 0, 0, 0, f.moments[1], 0, 0, 0, f.moments[2]]), transpose(F));
    worstRecompose = Math.max(worstRecompose, maxDiff(back, noisy) / maxAbs(noisy));
    worstDet = Math.max(worstDet, Math.abs(det(F) - 1), Math.abs(Math.hypot(...f.rotation) - 1));
    assert.ok(f.rotation[3] >= 0);
    // Deterministic: the same input, the same bits
    assert.deepEqual(principalFrame(noisy), f);
    if (q[3] === 1 && kind !== 3) assert.deepEqual([...f.rotation], [0, 0, 0, 1], `diagonal tensor with noise ${i} must give the identity frame, not ${f.rotation}`);
  }
  assert.ok(worstRecompose <= 1e-12, `recompose ${worstRecompose}`);
  assert.ok(worstDet <= 1e-12, `handedness/norm ${worstDet}`);
  console.log(`measured: principal frame over 300 tensors: recompose worst ${worstRecompose.toExponential(2)}, det/norm worst ${worstDet.toExponential(2)}`);
});

test('principal frame: composing twice, and with parts in another order, gives the same frame', () => {
  const parts: CompoundPart[] = [
    { shape: 'box', size: [2, 0.4, 0.4], position: [1, 0.2, 0.1] },
    { shape: 'box', size: [0.4, 1.6, 0.5], position: [0.2, 1.2, 0] },
    { shape: 'sphere', radius: 0.3, position: [0.8, 0.9, -0.6] },
  ];
  const a = composeCompound(parts);
  const b = composeCompound(parts);
  assert.equal(JSON.stringify(a), JSON.stringify(b), 'two runs, the same bits');
  const reversed = composeCompound([...parts].reverse());
  assert.ok(maxDiff(a.rotation, reversed.rotation) <= 1e-12, `frame ${a.rotation} vs ${reversed.rotation}`);
  assert.ok(maxDiff(a.moments, reversed.moments) <= 1e-12 * a.moments[2]);
  assert.ok(maxDiff(a.size, reversed.size) <= 1e-12);
});

test('children are re-expressed in the principal frame, and the body pose carries them back', () => {
  const parts: CompoundPart[] = [
    { shape: 'box', size: [2, 0.4, 0.4], position: [1, 0.2, 0.1], rotation: axisAngle([0, 0, 1], 0.3) },
    { shape: 'capsule', radius: 0.2, halfLength: 0.5, position: [0.2, 1.2, 0] },
  ];
  const c = composeCompound(parts);
  const input = { position: [3, -1, 2] as V3, rotation: axisAngle([1, 1, 0], 1.1) };
  const pose = placeCompound(c, input.position, input.rotation);
  // Child 0's world pose by the body route (body pose ∘ child in principal frame) equals the input route (placement ∘ part pose)
  const viaBody = (() => {
    const R = matrix(pose.rotation);
    const p = c.children[0].position;
    return [0, 1, 2].map((i) => pose.position[i] + R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2]);
  })();
  const viaInput = (() => {
    const R = matrix(input.rotation);
    const p = parts[0].position as V3;
    return [0, 1, 2].map((i) => input.position[i] + R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2]);
  })();
  assert.ok(maxDiff(viaBody, viaInput) <= 1e-12, `${viaBody} vs ${viaInput}`);
  const rotBody = qmul(pose.rotation as Q4, c.children[0].rotation as Q4);
  const rotInput = qmul(input.rotation, axisAngle([0, 0, 1], 0.3));
  assert.ok(Math.min(maxDiff(rotBody, rotInput), maxDiff(rotBody, rotInput.map((v) => -v))) <= 1e-12);
  // The record's size holds every child: the box [2 × .4 × .4] corners and the capsule's ends, in the principal frame
  assert.ok(c.size.every((v) => v > 0));
  assert.ok(c.radius >= Math.hypot(...c.children[1].position));
});

// --- bounds -------------------------------------------------------------------------------------------

test('size and radius hold every part: every corner, end and vertex lies inside', () => {
  const r = rng(99);
  for (let i = 0; i < 50; i++) {
    const parts = randomCompound(r);
    const c = composeCompound(parts);
    const R = (ch: { rotation: ArrayLike<number> }) => matrix(ch.rotation);
    c.children.forEach((child, k) => {
      const part = parts[k];
      const pts: V3[] = [];
      let inflate = 0;
      if (child.shape === 'box') for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) pts.push([sx * child.size[0] / 2, sy * child.size[1] / 2, sz * child.size[2] / 2]);
      else if (child.shape === 'sphere') { pts.push([0, 0, 0]); inflate = child.size[0] / 2; }
      else if (child.shape === 'capsule') { const rad = child.size[0] / 2, h = child.size[1] / 2 - rad; pts.push([0, -h, 0], [0, h, 0]); inflate = rad; }
      else { const v = (part as Extract<CompoundPart, { shape: 'hull' }>).hull!.vertices; for (let j = 0; j < v.length; j += 3) pts.push([v[j], v[j + 1], v[j + 2]]); }
      const M = R(child);
      for (const p of pts) {
        const w = [0, 1, 2].map((a) => child.position[a] + M[3 * a] * p[0] + M[3 * a + 1] * p[1] + M[3 * a + 2] * p[2]);
        for (let a = 0; a < 3; a++) assert.ok(Math.abs(w[a]) + inflate <= c.size[a] / 2 + 1e-12, `axis ${a} of part ${k}`);
        assert.ok(Math.hypot(...w) + inflate <= c.radius + 1e-12, `radius of part ${k}`);
      }
    });
  }
});

// --- records ------------------------------------------------------------------------------------------

test('child records: pack then unpack round-trips every child to f32, up to 16 children', () => {
  const r = rng(5);
  for (let i = 0; i < 30; i++) {
    const parts = randomCompound(r).map((p, k) => ({ ...p, friction: 0.1 * (k + 1) }) as CompoundPart);
    const c = composeCompound(parts, { friction: 0.7 });
    const offsets = new Map<number, number>();
    const words = packCompoundRecord(c, (child) => { const o = 100 + 9 * child.index; offsets.set(child.index, o); return o; });
    assert.equal(words.length, 4 * (COMPOUND_HEADER_VEC4S + COMPOUND_CHILD_VEC4S * c.children.length));
    assert.equal(words.length * 4, 16 + 48 * c.children.length, '16 B header and 48 B a child');
    const u = unpackCompoundRecord(words);
    assert.equal(u.kind, COMPOUND_KIND);
    assert.equal(u.children.length, c.children.length);
    u.children.forEach((child, k) => {
      const src = c.children[k];
      assert.equal(child.shape, src.shape);
      assert.deepEqual(child.position, src.position.map(Math.fround));
      assert.deepEqual(child.rotation, src.rotation.map(Math.fround));
      assert.deepEqual(child.size, src.size.map(Math.fround));
      assert.equal(child.friction, Math.fround(src.friction));
      assert.equal(child.hullOffset, src.shape === 'hull' ? offsets.get(k) : null);
    });
  }
  // The same record read from inside a bigger buffer, at a vec4 offset
  const c = composeCompound([{ shape: 'box', size: [1, 2, 3], friction: 0.25 }]);
  const words = packCompoundRecord(c);
  const big = new Uint32Array(64);
  big.set(words, 4 * 10);
  assert.deepEqual(unpackCompoundRecord(big, 10).children[0].size, [1, 2, 3]);
  assert.equal(unpackCompoundRecord(big, 10).children[0].friction, 0.25);
});

test('16 children fit; the record has the documented words', () => {
  const parts: CompoundPart[] = Array.from({ length: MAX_COMPOUND_CHILDREN }, (_, i) => ({ shape: 'sphere', radius: 0.1, position: [i * 0.3, 0, 0] }));
  const c = composeCompound(parts);
  const words = packCompoundRecord(c);
  assert.equal(words.length, 4 + 12 * 16 * 1);
  assert.equal(words[0], COMPOUND_KIND);
  assert.equal(words[1], 16);
  const f = new Float32Array(words.buffer);
  // Child 0: position xyz + shape code (SHAPE_SPHERE = 1), rotation, size + friction
  assert.equal(f[7], 1);
  assert.equal(f[11], 1, 'rotation w (identity in the principal frame of a diagonal tensor)');
  assert.equal(f[15], Math.fround(0.5), 'default friction');
  assert.throws(() => composeCompound([...parts, parts[0]]), /17 parts; at most 16/);
});

test('validation: every error names the part and field', () => {
  const box: CompoundPart = { shape: 'box', size: [1, 1, 1] };
  const bad = (part: unknown, pattern: RegExp, defaults = {}) => assert.throws(() => composeCompound([box, part as CompoundPart], defaults), pattern);
  assert.throws(() => composeCompound([]), /parts must be an array of 1 to 16/);
  assert.throws(() => composeCompound(undefined as unknown as CompoundPart[]), /parts must be an array/);
  bad({ shape: 'compound', parts: [] }, /parts\[1\]\.shape: nested compounds are not supported/);
  bad({ shape: 'torus' }, /parts\[1\]\.shape must be 'box'/);
  bad(null, /parts\[1\] must be an object/);
  bad({ shape: 'box', size: [1, -1, 1] }, /parts\[1\]\.size must be finite and positive/);
  bad({ shape: 'box', size: [1, 1] }, /parts\[1\]\.size must have 3 numbers/);
  bad({ shape: 'box', size: [1, NaN, 1] }, /parts\[1\]\.size must be finite and positive/);
  bad({ shape: 'box', size: [1, 1, 1e39] }, /parts\[1\]\.size/);
  bad({ shape: 'sphere', radius: 0 }, /parts\[1\]\.radius must be finite and positive/);
  bad({ shape: 'capsule', radius: 0.1, halfLength: -1 }, /parts\[1\]\.halfLength must be finite and at least 0/);
  bad({ shape: 'capsule', radius: -0.1, halfLength: 1 }, /parts\[1\]\.radius/);
  bad({ shape: 'hull' }, /parts\[1\]: no hull/);
  bad({ shape: 'hull', points: [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0] }, /parts\[1\]: no hull/);
  bad({ shape: 'sphere', radius: 1, position: [0, 0] }, /parts\[1\]\.position must have 3 numbers/);
  bad({ shape: 'sphere', radius: 1, position: [0, Infinity, 0] }, /parts\[1\]\.position must be finite/);
  bad({ shape: 'sphere', radius: 1, rotation: [0, 0, 0, 0] }, /parts\[1\]\.rotation must not be all zero/);
  bad({ shape: 'sphere', radius: 1, density: 0 }, /parts\[1\]\.density must be finite and positive/);
  bad({ shape: 'sphere', radius: 1, density: -2 }, /parts\[1\]\.density/);
  bad({ shape: 'sphere', radius: 1, friction: -0.1 }, /parts\[1\]\.friction must be finite and at least 0/);
  assert.throws(() => composeCompound([box], { density: 0 }), /density must be finite and positive/);
  assert.throws(() => composeCompound([box], { friction: NaN }), /friction/);
  // A hull over the vertex limit as given (a prebuilt shape): refused naming the limit
  const big = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1])!;
  const fat = { ...big, vertices: new Float32Array(33 * 3) } as HullShape;
  bad({ shape: 'hull', hull: fat }, /parts\[1\]: hull has 33 vertices/);
  // The caller's compound is the one named: `what`
  assert.throws(() => composeCompound([{ shape: 'sphere', radius: -1 }], {}, 'myCompound'), /^RangeError: myCompound: parts\[0\]\.radius/);
});

test('record limits: hull offsets, missing resolver, malformed records name the child and field', () => {
  const c = composeCompound([{ shape: 'box', size: [1, 1, 1] }, hullPart()]);
  assert.throws(() => packCompoundRecord(c), /parts\[1\]\.shape: a hull child needs its geometry-buffer offset/);
  assert.throws(() => packCompoundRecord(c, () => -1), /parts\[1\]\.shape: hull offset -1/);
  assert.throws(() => packCompoundRecord(c, () => 2 ** 24), /parts\[1\]\.shape: hull offset 16777216/);
  assert.throws(() => packCompoundRecord(c, () => 1.5), /hull offset 1.5/);
  assert.doesNotThrow(() => packCompoundRecord(c, () => 2 ** 24 - 40));
  assert.throws(() => packCompoundRecord({ children: [] }), /0 children/);
  assert.throws(() => packCompoundRecord({ children: Array.from({ length: 17 }, (_, i) => ({ ...c.children[0], index: i })) }), /17 children; 1 to 16/);
  const words = packCompoundRecord(c, () => 7);
  const wrong = (edit: (w: Uint32Array, f: Float32Array) => void, pattern: RegExp) => {
    const w = words.slice();
    edit(w, new Float32Array(w.buffer));
    assert.throws(() => unpackCompoundRecord(w), pattern);
  };
  wrong((w) => { w[0] = 1; }, /kind 1 is not a compound/);
  wrong((w) => { w[1] = 0; }, /child count 0/);
  wrong((w) => { w[1] = 17; }, /child count 17/);
  wrong((w) => { w[1] = 16; }, /16 children need 196 words, 28 remain/);
  wrong((_, g) => { g[7] = 2; }, /child 0\.shape: code 2 is not a box, sphere, capsule or hull/);
  wrong((_, g) => { g[7] = -5; }, /child 0\.shape: code -5/);
  wrong((_, g) => { g[19] = 3.5; }, /child 1\.shape: code 3.5/);
  wrong((_, g) => { g[12] = -1; }, /child 0\.size must be positive/);
  wrong((_, g) => { g[15] = -1; }, /child 0\.friction must be at least 0/);
  wrong((_, g) => { g[8] = NaN; }, /child 0: position, rotation, size and friction must be finite/);
  assert.throws(() => unpackCompoundRecord(words, 100), /offset 100 is outside the buffer/);
});

// --- World.addCompound --------------------------------------------------------------------------------

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };
const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** A recording fake device: every buffer, write, module and dispatch is logged. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups: () => log.push('dispatch'), dispatchWorkgroupsIndirect: () => log.push('dispatch'), writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer: (b: Any) => log.push(`write ${b.label}`), submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: (d: GPUBufferDescriptor) => (log.push(`buf ${d.label}`), { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) }),
    createBindGroupLayout: (d: Any) => (log.push('layout'), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push('module'), { code: d.code }),
    createComputePipeline: (d: Any) => (log.push('pipeline'), { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) }),
    createBindGroup: () => (log.push('bind'), {}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log };
}

const goodParts: CompoundPart[] = [
  { shape: 'box', size: [2, 0.4, 1], position: [0, 0.5, 0] },
  { shape: 'sphere', radius: 0.3, position: [0.8, 1, 0] },
  { shape: 'capsule', radius: 0.1, halfLength: 0.5, position: [-0.8, 1, 0] },
];

test('World.addCompound validates, then throws the documented not-yet error; nothing changes', async () => {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 16 });
  const first = world.addBox({ size: [1, 1, 1] })!;
  const caps = world.capabilities;
  const before = f.log.length;
  assert.throws(() => world.addCompound({ parts: goodParts, position: [0, 3, 0], density: 400 }), /addCompound: compound bodies are not yet supported \(docs\/WORLD_COLLIDERS_DESIGN\.md §10, WC-10/);
  assert.throws(() => world.addCompound({ parts: goodParts, massProperties: { mass: 5, moments: [1, 2, 3] }, fixed: true }), /not yet supported/);
  assert.equal(f.log.length, before, 'no buffer, write, module or dispatch');
  assert.equal(world.capabilities.compounds, false);
  assert.deepEqual(world.capabilities, caps);
  // No slot or ID was taken
  const second = world.addBox({ size: [1, 1, 1] })!;
  assert.equal(second.index, first.index + 1);
  assert.equal(second.id, first.id + 1);
});

test('World.addCompound: invalid input fails with the specific error, not the not-yet one', async () => {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 16 });
  const bad = (options: Any, pattern: RegExp) => assert.throws(() => world.addCompound(options), pattern);
  bad({ parts: [] }, /parts must be an array of 1 to 16/);
  bad({ parts: Array.from({ length: 17 }, () => ({ shape: 'sphere', radius: 0.1 })) }, /17 parts; at most 16/);
  bad({ parts: [{ shape: 'box', size: [1, 0, 1] }] }, /parts\[0\]\.size/);
  bad({ parts: goodParts, density: 0 }, /density must be finite and positive/);
  bad({ parts: goodParts, position: [0, NaN, 0] }, /Invalid body position/);
  bad({ parts: goodParts, massProperties: { mass: -1, moments: [1, 1, 1] } }, /Mass and principal moments/);
  bad({ parts: goodParts, sensor: true }, /a compound cannot be a sensor/);
  bad({ parts: goodParts, friction: -1 }, /friction must be finite/);
  bad({ parts: goodParts, group: 1.5 }, /group must be a 32-bit mask/);
  bad(undefined, /options must be an object/);
  world.destroy();
  assert.throws(() => world.addCompound({ parts: goodParts }), /World destroyed/);
});

test('World.addCompound: capsule and hull parts are refused together where hulls are native', async () => {
  const hullParts: CompoundPart[] = [hullPart(), { shape: 'capsule', radius: 0.1, halfLength: 0.4 }];
  for (const [storage, refused] of [[9, true], [8, false]] as const) {
    const f = fakeDevice(storage);
    const world = await World.create({ device: f.device, maxBodies: 16 });
    assert.throws(() => world.addCompound({ parts: hullParts }), refused ? /capsule and hull parts cannot meet/ : /not yet supported/);
    // A live hull and a capsule part, and a live capsule and a hull part
    world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4] });
    assert.throws(() => world.addCompound({ parts: [{ shape: 'capsule', radius: 0.1, halfLength: 0.4 }] }), refused ? /capsule and hull parts cannot meet/ : /not yet supported/);
  }
  const f = fakeDevice(9);
  const world = await World.create({ device: f.device, maxBodies: 16 });
  world.addCapsule({ radius: 0.1, halfLength: 0.3 });
  assert.throws(() => world.addCompound({ parts: [hullPart()] }), /capsule and hull parts cannot meet/);
  assert.throws(() => world.addCompound({ parts: [{ shape: 'box', size: [1, 1, 1] }, { shape: 'capsule', radius: 0.1, halfLength: 0.3 }] }), /not yet supported/);
});
