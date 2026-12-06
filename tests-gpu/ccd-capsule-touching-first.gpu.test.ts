// `ccdCapsuleTouchingFirst` (STE-3760, 2026-12-06, opt-in; src/avbd3d/gpu/wgsl-ccd.ts ccdCapsuleTouchingFirstWGSL): with
// `ccd` on, in a capsule's contacts with a mesh or heightfield, a touching point is not displaced from its slot by an
// open (speculative) one, for a capsule padded by its turn rather than its speed. It is the script-only variant
// `deepturn` of scripts/ccd-default-capsules.ts (docs/FINDINGS.md 2026-12-06 "Why `ccd` leaves capsules deeper on
// terrain", #390) built as an option. Headless Dawn on an M4 Max only; depths and counts, no timings.
//
// The scenes are that script's (its pour is tests-gpu/heightfield-capsule.gpu.test.ts:699's): 4,096 capsules (radius
// 0.2, half length 0.3) dropped on a 513² heightfield and on the same surface as a static mesh, 10 s; depth is how far
// a capsule's segment is inside its resting line (radius − margin from the triangles) at the end. And 256 capsules
// fired straight down at a one-sided mesh from 3 m, 40 steps: how many end more than 1 m under it.
//
// Bounds, stated before the first run (2026-12-06). #390's figures, on main at c8a7174: 99th percentile `ccd` 2.21 /
// 1.99 cm (heightfield / mesh), `deepturn` 1.74 / 1.77 cm (1.62-1.77 over three runs), no `ccd` 1.32 / 1.44 cm;
// through the mesh at 20, 40, 80 m/s: no `ccd` 28, 75, 99; `ccd` 0, 0, 1; `deepturn` 0, 0, 1.
//   T1 the pour: `ccd` alone at least 1.9 cm at the 99th percentile on both surfaces; with the option at most 1.85 cm
//      on both, and at least 2 mm under `ccd` alone on each; none lost under either.
//   T2 the shots: without `ccd` at least 10 of 256 through at 40 and at 80 m/s; with `ccd`, and with the option, 0
//      at 20 and 40 m/s and at most 2 at 80; the option at most one more than `ccd` alone at 80.
//   T3 compounds' capsule children, which #390 did not measure (so: predictions, not known figures). 1,024 rafts
//      (two parallel capsules of the pour's size, 0.5 m apart, one body) poured as the capsules are: with the option
//      the 99th percentile over the children is no more than 1 mm deeper than `ccd` alone on each surface, none lost
//      under either; and 256 rafts fired down at 40 m/s: no more than one more through with the option.
//   T4 where the rule has nothing to act on, nothing changes, bit for bit (`clashFallback: 'serial'`, so that a run
//      repeats): 20 capsule ragdolls on the staircase (boxes, no mesh) with `ccd`, 240 steps, with the option and
//      without; and the capsule pour on the mesh (512 capsules, 240 steps) without `ccd`, with the option and
//      without.

import assert from 'node:assert/strict';
import { buildCapsuleRagdollStairs, capsuleRagdollWorld } from '../examples/capsule-ragdolls-scene.ts';
import { heightfieldCorners, heightfieldSolid, heightfieldTriangles, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { gridMesh, random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

type V = ArrayLike<number>;
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V, b: V): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: V, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const turn = (q: V, v: V): Vec3 => {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q[3])), cross(q, t));
};
const axisAngle = (axis: V, a: number): Quat => {
  const l = norm(axis), s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};
const MARGIN = 0.01, R = 0.2, H = 0.3;
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
const surface = (x: number, z: number) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3);

// --- The heightfield's own distance (f64), as tests-gpu/heightfield-capsule.gpu.test.ts and the script ----------------
const corner = (hf: Heightfield, [i, j]: [number, number]): Vec3 => [hf.xs[j], hf.local[i * hf.columns + j], hf.zs[i]];
function surfaceY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  const j = Math.min(Math.max(Math.floor(u), 0), hf.columns - 2), i = Math.min(Math.max(Math.floor(v), 0), hf.rows - 2);
  if (u < 0 || v < 0 || u > hf.columns - 1 || v > hf.rows - 1 || !heightfieldSolid(hf, i, j)) return null;
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map((k) => corner(hf, k));
  const n = cross(sub(b, a), sub(c, a));
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1];
}
/** Closest point of triangle abc to p (Ericson 5.1.5, in f64). */
function closest(p: V, a: V, b: V, c: V): Vec3 {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [a[0], a[1], a[2]];
  const bp = sub(p, b);
  const d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [b[0], b[1], b[2]];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return add(a, scale(ab, d1 / (d1 - d3)));
  const cp = sub(p, c);
  const d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [c[0], c[1], c[2]];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return add(a, scale(ac, d2 / (d2 - d6)));
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return add(b, scale(sub(c, b), (d4 - d3) / (d4 - d3 + (d5 - d6))));
  const den = 1 / (va + vb + vc);
  return add(a, add(scale(ab, vb * den), scale(ac, vc * den)));
}
/** Distance (f64) from local point p to the triangles of the cells within two of it, negative below the surface. */
function surfaceDistance(hf: Heightfield, p: Vec3): number {
  const s = surfaceY(hf, p[0], p[2]);
  if (s === null) return Infinity;
  const j0 = Math.floor((p[0] - hf.xs[0]) / hf.cell[0]), i0 = Math.floor((p[2] - hf.zs[0]) / hf.cell[1]);
  let best = Infinity;
  for (let i = Math.max(0, i0 - 2); i <= Math.min(hf.rows - 2, i0 + 2); i++) for (let j = Math.max(0, j0 - 2); j <= Math.min(hf.columns - 2, j0 + 2); j++) {
    for (const t of [2 * (i * (hf.columns - 1) + j), 2 * (i * (hf.columns - 1) + j) + 1]) {
      const [a, b, c] = heightfieldCorners(hf, t).map((k) => corner(hf, k));
      best = Math.min(best, norm(sub(p, closest(p, a, b, c))));
    }
  }
  return p[1] < s ? -best : best;
}

/** A raft's two capsules in its own frame: parallel, along y, 0.5 m apart (its frame is its principal frame, its centre its centre of mass). */
const RAFT = [-0.25, 0.25];
type Kind = 'capsule' | 'raft';
const place = (world: World, kind: Kind, o: { position: Vec3; rotation: Quat; velocity: Vec3 }): Body =>
  kind === 'capsule'
    ? world.addCapsule({ radius: R, halfLength: H, friction: 0.5, ...o })!
    : world.addCompound({ parts: RAFT.map((x) => ({ shape: 'capsule' as const, radius: R, halfLength: H, position: [x, 0, 0] as Vec3 })), friction: 0.5, ...o })!;
/** Each capsule's centre and axis in the world. */
const segments = (b: Body, kind: Kind): { c: Vec3; u: Vec3 }[] => (kind === 'capsule' ? [0] : RAFT).map((x) => ({ c: add(b.position, turn(b.rotation, [x, 0, 0])), u: turn(b.rotation, [0, 1, 0]) }));

/** The script's pour (terrainPour), for N bodies of `kind`: the 99th percentile depth over their capsules, and the lost. */
async function pour(device: GPUDevice, as: 'heightfield' | 'mesh', kind: Kind, N: number, extra: Partial<WorldOptions>, seconds = 10) {
  const rows = 513, columns = 513, size: [number, number] = [256, 256];
  const heights = Array.from({ length: rows * columns }, (_, s) => surface((((s % columns) / (columns - 1)) - 0.5) * size[0], ((Math.floor(s / columns) / (rows - 1)) - 0.5) * size[1]));
  const hf = prepareHeightfield({ heights, rows, columns, size });
  const world = await World.create({ device, maxBodies: N + 4, ...extra });
  try {
    if (as === 'heightfield') world.addHeightfield({ heights, rows, columns, size, friction: 0.5 });
    else world.addStaticMesh(heightfieldTriangles(hf), { friction: 0.5 });
    const rand = random(37);
    const side = Math.round(Math.sqrt(N));
    const bodies: Body[] = [];
    for (let k = 0; k < N; k++) {
      const x = -120 + 240 * ((k % side) + 0.5 * rand()) / side, z = -120 + 240 * (Math.floor(k / side) + 0.5 * rand()) / side;
      const y = surfaceY(hf, x, z)! + hf.center[1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      bodies.push(place(world, kind, { position: [x, y + 1 + rand(), z], rotation, velocity: [rand() - 0.5, 0, rand() - 0.5] }));
    }
    const lost = new Set<Body>();
    const depths: number[] = [];
    const reads = Math.round(seconds * 60 / 100);
    for (let k = 0; k < reads; k++) {
      steps(world, 100);
      await world.read();
      for (const b of bodies) {
        const [x, y, z] = b.position;
        const s = surfaceY(hf, x, z);
        if (![x, y, z].every(Number.isFinite) || (s !== null && y - hf.center[1] < s - 0.1)) lost.add(b);
        if (k < reads - 1 || s === null) continue;
        for (const { c, u } of segments(b, kind)) {
          let mine = -Infinity;
          for (let i = 0; i <= 8; i++) mine = Math.max(mine, R - MARGIN - surfaceDistance(hf, add(sub(c, [0, hf.center[1], 0]), scale(u, H * (i / 4 - 1)))));
          depths.push(mine);
        }
      }
    }
    depths.sort((a, b) => a - b);
    return { p99: depths[Math.floor(0.99 * depths.length)], lost: lost.size, records: new Uint8Array(await world.solver.readBodies()) };
  } finally {
    world.destroy();
  }
}

/** The script's shots: 256 bodies of `kind` fired straight down at a one-sided mesh; how many end more than 1 m under it. */
async function shots(device: GPUDevice, kind: Kind, speed: number, extra: Partial<WorldOptions>): Promise<number> {
  const world = await World.create({ device, maxBodies: 300, ...extra });
  try {
    world.addStaticMesh(gridMesh(66, 66, 0.5, surface), { friction: 0.5 });
    const rand = random(41);
    const bodies: Body[] = [];
    for (let k = 0; k < 256; k++) {
      const x = -14 + 28 * ((k % 16) + 0.5 * rand()) / 16, z = -14 + 28 * (Math.floor(k / 16) + 0.5 * rand()) / 16;
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      bodies.push(place(world, kind, { position: [x, surface(x, z) + 3, z], rotation, velocity: [0, -speed, 0] }));
    }
    steps(world, 40);
    await world.read();
    return bodies.filter((b) => !(b.position[1] > surface(b.position[0], b.position[2]) - 1)).length;
  } finally {
    world.destroy();
  }
}

const CCD = { ccd: true } as const, RULE = { ccd: true, ccdCapsuleTouchingFirst: true } as const;
const cm = (x: number) => `${(100 * x).toFixed(2)} cm`;

for (const as of ['heightfield', 'mesh'] as const) {
  gpuTest(`ccdCapsuleTouchingFirst, T1: 4,096 capsules poured on a ${as} rest at most 1.85 cm deep at the 99th percentile, at least 2 mm less than with ccd alone`, async (device) => {
    const plain = await pour(device, as, 'capsule', 4096, CCD), rule = await pour(device, as, 'capsule', 4096, RULE);
    console.log(`T1 ${as}: 99th percentile ccd ${cm(plain.p99)}, with the option ${cm(rule.p99)}; lost ${plain.lost} and ${rule.lost}`);
    assert.equal(plain.lost, 0);
    assert.equal(rule.lost, 0);
    assert.ok(plain.p99 >= 0.019, `ccd alone ${cm(plain.p99)}`);
    assert.ok(rule.p99 <= 0.0185, `with the option ${cm(rule.p99)}`);
    assert.ok(rule.p99 <= plain.p99 - 0.002, `${cm(rule.p99)} against ${cm(plain.p99)}`);
  });
}

gpuTest('ccdCapsuleTouchingFirst, T2: capsules fired down at a mesh at 20, 40 and 80 m/s are stopped as ccd alone stops them', async (device) => {
  const through: Record<string, number[]> = { off: [], ccd: [], rule: [] };
  for (const speed of [20, 40, 80]) {
    through.off.push(await shots(device, 'capsule', speed, {}));
    through.ccd.push(await shots(device, 'capsule', speed, CCD));
    through.rule.push(await shots(device, 'capsule', speed, RULE));
  }
  console.log(`T2: through the mesh of 256 at 20, 40, 80 m/s: no ccd ${through.off.join(', ')}; ccd ${through.ccd.join(', ')}; with the option ${through.rule.join(', ')}`);
  assert.ok(through.off[1] >= 10 && through.off[2] >= 10, `without ccd ${through.off}`);
  for (const t of [through.ccd, through.rule]) {
    assert.deepEqual(t.slice(0, 2), [0, 0]);
    assert.ok(t[2] <= 2, `at 80 m/s ${t[2]}`);
  }
  assert.ok(through.rule[2] <= through.ccd[2] + 1);
});

gpuTest('ccdCapsuleTouchingFirst, T3: compounds\' capsule children rest no deeper with the option on either surface, and no more pass a mesh at 40 m/s', async (device) => {
  for (const as of ['heightfield', 'mesh'] as const) {
    const plain = await pour(device, as, 'raft', 1024, CCD), rule = await pour(device, as, 'raft', 1024, RULE);
    console.log(`T3 ${as}: 1,024 rafts, 99th percentile over their capsules: ccd ${cm(plain.p99)}, with the option ${cm(rule.p99)}; lost ${plain.lost} and ${rule.lost}`);
    assert.equal(plain.lost, 0);
    assert.equal(rule.lost, 0);
    assert.ok(rule.p99 <= plain.p99 + 0.001, `${cm(rule.p99)} against ${cm(plain.p99)}`);
  }
  const off = await shots(device, 'raft', 40, {}), plain = await shots(device, 'raft', 40, CCD), rule = await shots(device, 'raft', 40, RULE);
  console.log(`T3: rafts through the mesh of 256 at 40 m/s: no ccd ${off}; ccd ${plain}; with the option ${rule}`);
  assert.ok(rule <= plain + 1, `${rule} against ${plain}`);
});

gpuTest('ccdCapsuleTouchingFirst, T4: with no mesh in the scene, and without ccd, the option changes no bit', async (device) => {
  const ragdolls = async (extra: Partial<WorldOptions>) => {
    const world = await World.create({ device, ...capsuleRagdollWorld(20), clashFallback: 'serial', ...extra });
    try {
      buildCapsuleRagdollStairs(world, 20);
      steps(world, 240);
      await world.read();
      return new Uint8Array(await world.solver.readBodies());
    } finally {
      world.destroy();
    }
  };
  assert.deepEqual(await ragdolls(RULE), await ragdolls(CCD), 'capsule ragdolls on box stairs, ccd on');
  const serial = { clashFallback: 'serial' } as const;
  const a = await pour(device, 'mesh', 'capsule', 512, { ...serial, ccdCapsuleTouchingFirst: true }, 4), b = await pour(device, 'mesh', 'capsule', 512, serial, 4);
  assert.deepEqual(a.records, b.records, 'the pour on a mesh without ccd');
});
