// Hull face contacts against exact geometry, and hull vertex contacts (STE-3702,
// ../src/avbd3d/gpu/wgsl-hull-vertices.ts, docs/FINDINGS.md 2026-12-04 "Hull face contacts drop vertices").
// z up, a box floor with its top at 0. Hull vertex contacts are on by default since 2026-12-04 (lead-authorised,
// STE-3702); "default" below is `hullVertexContacts: false`, the default when these bounds were stated, which each
// run here passes explicitly.
//
// The CPU reference has no hull narrowphase (it collides a hull as its bounding box, ../src/avbd3d/shapes.ts), so a
// hull on a box floor is checked against exact geometry: its contacts are its vertices below the floor's top, at
// their depths, normal +z. Bounds were stated from a scratch measurement over 400 poses a shape (2 mm and 3 cm into
// the floor):
// - Default: the tetrahedron, octahedron and prism find every such vertex (C0 within 6.1e-8 m of depth + margin);
//   the 20-point irregular hull misses some in 167 of 400 poses, up to 3.0 cm deep (the incident face it clips holds
//   the deepest vertex, not every vertex behind the floor).
// - hullVertexContacts: every vertex behind the floor is a contact, except where more than MAX_CONTACTS (8) are,
//   when the 8 kept include the deepest (3 poses of 400).
// Here 100 poses a shape and depth, side by side in one solver: the irregular hull misses vertices in 3 (2 mm) and
// 88 (3 cm) poses by default, none with the option (3 poses capped at 8).
// - A 256-body mixed pour (boxes and 0.1 m tetrahedra, octahedra, prisms and irregular hulls into a closed room,
//   dt 1/60, 5 s): by default 3 (seed 37) and 5 (seed 1) slow irregular hulls sink through the floor; with the
//   option none leaves the room (scratch: 85 sinkers over 20 seeds by default, 0 with it).

import assert from 'node:assert/strict';
import { B_POS, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuContact } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { hull, type HullShape } from '../src/avbd3d/shapes.ts';
import { random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';
import { hullOf, hullPoints } from './poly-oracle.ts';

type V = number[];
const MAX_CONTACTS = 8;
const unit = (a: V) => { const n = Math.hypot(a[0], a[1], a[2]); return a.map((x) => x / n); };
const axisAngle = (axis: V, a: number) => { const u = unit(axis); const s = Math.sin(a / 2); return [u[0] * s, u[1] * s, u[2] * s, Math.cos(a / 2)]; };
const turn = (q: V, v: V) => {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
const dist = (a: V, b: V) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const vertex = (shape: HullShape, k: number) => [...shape.vertices.subarray(3 * k, 3 * k + 3)];

interface Poses { missedPoses: number; missed: number; deepestMissed: number; capped: number; stray: number }

/**
 * `poses` hulls of one shape at random rotations, each with its lowest vertex `depth` into a box floor, side by side
 * (1 m apart, no gravity, no iterations): one step's contacts against the vertices behind the floor's top.
 */
async function poses(device: GPUDevice, shape: HullShape, depth: number, n: number, seed: number, hullVertexContacts: boolean): Promise<Poses> {
  const rand = random(seed);
  const ref = new Solver();
  ref.gravity = 0;
  new Rigid(ref, [n + 2, 3, 1], 0, 0.5, [0, 0, -0.5]);
  const behind: { k: number; d: number }[][] = [];
  for (let i = 0; i < n; i++) {
    const q = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const z = shape.vertices.length / 3;
    const heights = Array.from({ length: z }, (_, k) => turn(q, vertex(shape, k))[2]);
    const centre = -Math.min(...heights) - depth;
    hull(ref, shape, 1, 0.5, [i - (n - 1) / 2, 0, centre], q);
    behind.push(heights.map((h, k) => ({ k, d: h + centre })).filter((v) => v.d <= 1e-5));
  }
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, hullVertexContacts });
  gpu.params.iterations = 0;
  gpu.step();
  const contacts = await gpu.readContactList();
  gpu.destroy();
  const out: Poses = { missedPoses: 0, missed: 0, deepestMissed: 0, capped: 0, stray: 0 };
  for (let i = 0; i < n; i++) {
    const body = gpu.gpuIndex(i + 1);
    const mine = contacts.filter((c: GpuContact) => c.a === body || c.b === body);
    const local = (c: GpuContact) => (c.a === body ? c.rA : c.rB);
    const below = behind[i];
    let missed = 0;
    for (const v of below) {
      if (mine.some((c) => dist(local(c), vertex(shape, v.k)) < 1e-4)) continue;
      missed++;
      out.deepestMissed = Math.max(out.deepestMissed, -v.d);
    }
    // With the option, more vertices behind than a manifold holds: the kept ones must include the deepest
    if (hullVertexContacts && below.length > MAX_CONTACTS) {
      out.capped++;
      const deepest = below.reduce((a, b) => (b.d < a.d ? b : a));
      assert.ok(mine.some((c) => dist(local(c), vertex(shape, deepest.k)) < 1e-4), `pose ${i}: the deepest vertex is a contact`);
      assert.equal(mine.length, MAX_CONTACTS);
      missed -= below.length - MAX_CONTACTS;
    }
    if (missed > 0) { out.missedPoses++; out.missed += missed; }
    out.stray += mine.filter((c) => !below.some((v) => dist(local(c), vertex(shape, v.k)) < 1e-4)).length;
    for (const c of mine) {
      assert.ok(Math.abs(Math.abs(c.normal[2]) - 1) < 1e-6, `pose ${i}: normal ${c.normal}`);
    }
  }
  return out;
}

gpuTest('hull face contacts on a box floor: every vertex behind it is a contact, but the irregular hull\'s by default', async (device) => {
  const shapes = hullPoints();
  const rows: string[] = [];
  for (const [name, points] of Object.entries(shapes)) {
    const shape = hullOf(points, 0.1);
    for (const depth of [0.002, 0.03]) {
      const off = await poses(device, shape, depth, 100, 11, false);
      const on = await poses(device, shape, depth, 100, 11, true);
      rows.push(`${name} ${depth * 1000} mm: missed in ${off.missedPoses} / ${on.missedPoses} poses (deepest ${off.deepestMissed.toFixed(4)} / ${on.deepestMissed.toFixed(4)} m), capped ${on.capped}`);
      // Nothing that is not a vertex behind the floor, either way
      assert.equal(off.stray + on.stray, 0, `${name}: contacts off the vertices behind the floor`);
      assert.equal(on.missedPoses, 0, `${name} ${depth} m, hullVertexContacts: every vertex behind the floor (up to ${MAX_CONTACTS})`);
      if (name === 'irregular') assert.ok(off.missedPoses > 0, 'by default the irregular hull misses vertices behind the floor');
      else assert.equal(off.missedPoses, 0, `${name} ${depth} m by default`);
    }
  }
  console.log(`hull vertex contacts, exact geometry (off / hullVertexContacts): ${rows.join('; ')}`);
});

/** The 256-body mixed pour of scripts/contact-stability.ts (`pour --hulls --n 256`, z up): bodies lost (out of the room, or faster than 15 m/s). */
async function pour(device: GPUDevice, seed: number, hullVertexContacts: boolean): Promise<{ lost: number; slow: number }> {
  const N = 256;
  const names = Object.keys(hullPoints());
  const shapes = names.map((n) => hullOf(hullPoints()[n], 0.1));
  const ref = new Solver();
  const half = 4;
  for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
    const size = [2 * half + 2, 2 * half + 2, 2 * half + 2];
    size[a] = 1;
    const position = [0, 0, 0];
    position[a] = s * (half + 0.5);
    new Rigid(ref, size, 0, 0.4, position);
  }
  const rand = random(seed);
  for (let k = 0; k < N; k++) {
    const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const position = [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.25 * j + 0.02 * rand(), -1.9 + 0.36 * l];
    const velocity = [3 * (rand() - 0.5), 3 * (rand() - 0.5), -2];
    if (k % 2 === 1) hull(ref, shapes[(k >> 1) % shapes.length], 1, 0.4, position, rotation, velocity);
    else {
      const b = new Rigid(ref, [0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()], 1, 0.4, position, velocity);
      b.positionAng.set(rotation);
    }
  }
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, overflowGuard: 'hold', hullVertexContacts });
  const lost = new Map<number, boolean>();
  try {
    for (let s = 0; s < 300; s++) {
      gpu.step();
      gpu.adapt(await gpu.readCounters());
      const d = await gpu.readBodies();
      for (let b = 6; b < 6 + N; b++) {
        const o = gpu.gpuIndex(b) * BODY_FLOATS;
        const speed = Math.hypot(d[o + B_VEL], d[o + B_VEL + 1], d[o + B_VEL + 2]);
        const out = Math.max(Math.abs(d[o + B_POS]), Math.abs(d[o + B_POS + 1]), Math.abs(d[o + B_POS + 2]));
        if (!lost.has(b) && (!(speed < 15) || !(out < half + 0.2))) lost.set(b, speed < 15);
      }
    }
  } finally {
    gpu.destroy();
  }
  return { lost: lost.size, slow: [...lost.values()].filter((x) => x).length };
}

gpuTest('a mixed pour of boxes and hulls: with hullVertexContacts no irregular hull sinks through the floor', async (device) => {
  const rows: string[] = [];
  for (const seed of [37, 1]) {
    const off = await pour(device, seed, false);
    const on = await pour(device, seed, true);
    rows.push(`seed ${seed}: ${off.lost} lost (${off.slow} sinking) / ${on.lost} (${on.slow})`);
    assert.equal(on.lost, 0, `seed ${seed}: with hullVertexContacts nothing leaves the room`);
  }
  console.log(`hull vertex contacts, 256-body pour, 5 s (off / hullVertexContacts): ${rows.join('; ')}`);
});
