// STE-3760, the lead's ruling of 2026-12-06, trace (c): tests-gpu/heightfield-capsule.gpu.test.ts:699. 4,096 capsules
// dropped on a 513² heightfield and on the same surface as a static mesh; the test bounds the heightfield's 99th
// percentile depth (how far a capsule is inside its resting line at 10 s) at the mesh's + 2 mm. Old default: 1.32 cm
// against 1.44 cm. New default: 2.21 cm against 1.99 cm, 2.2 mm over. Measurement only: no solver change, no edit to
// the test. Headless Dawn on the M4 Max only; depths and speeds, no timings. No M1 or GTX 1080 figures.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts
//
// The scene, its depth measure and their helpers are copied from the test as it is at this commit (its lines 17-37,
// 56-68, 76-91, 93, 96-116 and 600-670); the copy of terrainPour takes World options and also returns each capsule's
// depth, speed and whether it passes the solver's sweep test at the 10 s read.
// Runs: `ccd: false` and the default, on the heightfield and on the mesh, unperturbed and with gravity's y scaled by
// 1 + k × 1e-6 (k = 1..4): the 99th and 99.9th percentiles, the deepest, the lost, and heightfield less mesh.
// Predictions (stated before the first run, 2026-12-06):
//   C1 the unperturbed runs reproduce the test's figures (1.32 and 1.44 cm; 2.21 and 1.99 cm).
//   C2 the shift is real and on both surfaces: the default's 99th percentile is above `ccd: false`'s in at least 4 of
//      the 5 pairs on the heightfield and in at least 4 of 5 on the mesh.
//   C3 the test's bound is inside the spread: heightfield less mesh at the 99th percentile changes sign, or ranges
//      over more than 2 mm, across the 5 runs of each setting.
//   C4 (a guess at the mechanism) a capsule rolling down a slope passes the sweep test well under 4.8 m/s (its test
//      is |v| + |ω| × 0.5 m, 3.5 |v| for a capsule of radius 0.2 rolling about its axis), and a padded capsule rides
//      deeper: in the default, capsules passing the sweep test at 10 s are at least 3 times as common past the 99th
//      percentile as among all capsules. If they are no more common there, the depth is not the pad's.
//
// Part `dose` (added 2026-12-06 after the first run: C1, C2 and C3 held; C4 held for the default at 3.1 times, and
// `ccd: false` showed 2.6 times for capsules that would pass, so fast capsules are deep either way and C4 does not
// separate the pad from the speed):
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts dose
//
// The guess: a padded capsule in a closed contact carries CCD_IMPACT_BIT, so its contact starts the next step with
// no warm start (wgsl-ccd.ts), and a capsule rolling downhill is padded step after step. `ccd: false`,
// `ccd: { minSpeed }` at 1.2, 2.4, 4.8 (the default's), 9.6, 19.2 and 1000 m/s, k = 0..2, both surfaces; and the share
// past 2 cm among capsules that pass the 4.8 m/s sweep test at 10 s against the rest.
// Predictions (stated before the first run of this part, 2026-12-06):
//   D1 minSpeed 1000 gives `ccd: false`'s figures exactly at each k (CCD's modules are in, and never act).
//   D2 the mean 99th percentile over the 3 runs does not rise from one minSpeed to the next larger, on each surface,
//      and at 19.2 it is inside `ccd: false`'s range of the first run (1.32-1.63 cm heightfield, 1.38-1.45 cm mesh).
//   D3 the depth is the padded capsules': among capsules passing the 4.8 m/s test at 10 s, the share past 2 cm at
//      minSpeed 4.8 is at least twice `ccd: false`'s; among the rest the two shares are within a factor of 1.5.
// Note (2026-12-06, after the run): the `dose` lines print "passing the 4.8 m/s test", but the copy of terrainPour
// classifies by the World's own minSpeed, so in each minSpeed arm the split is by that arm's threshold (4.8 only for
// `ccd: false` and minSpeed 4.8, which is all D3 uses). The printed label is wrong for the other arms; not rerun.

import { heightfieldCorners, heightfieldSolid, heightfieldTriangles, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;

// ---- Copied from tests-gpu/heightfield-capsule.gpu.test.ts ---------------------------------------------------------------


type V = ArrayLike<number>;
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V, b: V): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: V, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V): Vec3 => scale(a, 1 / norm(a));
const angle = (a: V, b: V) => Math.acos(Math.min(1, Math.max(-1, dot(a, b) / (norm(a) * norm(b)))));
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
/** v turned by unit quaternion q (x, y, z, w), and by its inverse. */
const turn = (q: V, v: V): Vec3 => {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q[3])), cross(q, t));
};
const unturn = (q: V, v: V): Vec3 => turn([-q[0], -q[1], -q[2], q[3]], v);
const axisAngle = (axis: V, a: number): Quat => {
  const u = unit(axis);
  return [u[0] * Math.sin(a / 2), u[1] * Math.sin(a / 2), u[2] * Math.sin(a / 2), Math.cos(a / 2)];
};
const MARGIN = 0.01;
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};

/** Heights on a rows × columns grid of `size` from a function of the sample's own-frame x and z. */
function grid(rows: number, columns: number, size: [number, number], height: (x: number, z: number) => number): number[] {
  return Array.from({ length: rows * columns }, (_, s) => {
    const i = Math.floor(s / columns), j = s % columns;
    return height((j / (columns - 1) - 0.5) * size[0], (i / (rows - 1) - 0.5) * size[1]);
  });
}

const corner = (hf: Heightfield, [i, j]: [number, number]): Vec3 => [hf.xs[j], hf.local[i * hf.columns + j], hf.zs[i]];

/** Local y of the surface under (x, z) (local), or null over a hole or off the grid. */
function surfaceY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  const j = Math.min(Math.max(Math.floor(u), 0), hf.columns - 2), i = Math.min(Math.max(Math.floor(v), 0), hf.rows - 2);
  if (u < 0 || v < 0 || u > hf.columns - 1 || v > hf.rows - 1 || !heightfieldSolid(hf, i, j)) return null;
  const fu = u - j, fv = v - i;
  const t = 2 * (i * (hf.columns - 1) + j) + (fu >= fv ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map((k) => corner(hf, k));
  const n = cross(sub(b, a), sub(c, a));
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1];
}

// --- The oracle (f64): WC-5's capsule-triangle rules (wgsl-geometry.ts CAPSULE_TRIANGLE_WGSL), as written out in
// capsule-mesh.gpu.test.ts, over the heightfield's triangles -------------------------------------------------------
const FACE = 1, EDGE_0 = 2, VERTEX_0 = 5, SECOND_END = 8;
/** Closest point of triangle abc to p and its region (Ericson 5.1.5, in f64). */
function closest(p: V, a: V, b: V, c: V): [Vec3, number] {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [[a[0], a[1], a[2]], VERTEX_0];
  const bp = sub(p, b);
  const d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [[b[0], b[1], b[2]], VERTEX_0 + 1];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return [add(a, scale(ab, d1 / (d1 - d3))), EDGE_0];
  const cp = sub(p, c);
  const d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [[c[0], c[1], c[2]], VERTEX_0 + 2];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return [add(a, scale(ac, d2 / (d2 - d6))), EDGE_0 + 2];
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return [add(b, scale(sub(c, b), (d4 - d3) / (d4 - d3 + (d5 - d6)))), EDGE_0 + 1];
  const den = 1 / (va + vb + vc);
  return [add(a, add(scale(ab, vb * den), scale(ac, vc * den))), FACE];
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
      best = Math.min(best, norm(sub(p, closest(p, a, b, c)[0])));
    }
  }
  return p[1] < s ? -best : best;
}

async function terrainPour(device: GPUDevice, as: 'heightfield' | 'mesh', extra: Partial<WorldOptions>) {
  const N = 4096;
  const rows = 513, columns = 513, size: [number, number] = [256, 256];
  const heights = grid(rows, columns, size, (x, z) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3));
  const hf = prepareHeightfield({ heights, rows, columns, size });
  const world = await World.create({ device, maxBodies: N + 4, ...extra });
  try {
    if (as === 'heightfield') world.addHeightfield({ heights, rows, columns, size, friction: 0.5 });
    else world.addStaticMesh(heightfieldTriangles(hf), { friction: 0.5 });
    const rand = random(37);
    const r = 0.2, h = 0.3;
    const capsules: Body[] = [];
    for (let k = 0; k < N; k++) {
      const x = -120 + 240 * ((k % 64) + 0.5 * rand()) / 64, z = -120 + 240 * (Math.floor(k / 64) + 0.5 * rand()) / 64;
      const y = surfaceY(hf, x, z)! + hf.center[1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      capsules.push(world.addCapsule({ radius: r, halfLength: h, position: [x, y + 1 + rand(), z], rotation, velocity: [rand() - 0.5, 0, rand() - 0.5], friction: 0.5 })!);
    }
    // Lost: not finite, or a centre below the surface under it by more than the one-sided thickness (min(r, 10 cm))
    // at any read. Deepest at the end: how far a capsule's segment (9 points) is inside its resting line (r - margin
    // from the triangles)
    const lost = new Set<Body>();
    let deepest = 0;
    const depths: number[] = [];
    const perCapsule: { depth: number; speed: number; sweeps: boolean }[] = [];
    const minSpeed = world.ccd?.minSpeed ?? 4.8;
    for (let k = 0; k < 6; k++) {
      steps(world, 100);
      await world.read();
      for (const b of capsules) {
        const [x, y, z] = b.position;
        const s = surfaceY(hf, x, z);
        if (![x, y, z].every(Number.isFinite) || (s !== null && y - hf.center[1] < s - 0.1)) lost.add(b);
        if (k < 5 || s === null) continue;
        const u = turn(b.rotation, [0, 1, 0]);
        let mine = -Infinity;
        for (let i = 0; i <= 8; i++) {
          const p = add(sub(b.position, [0, hf.center[1], 0]), scale(u, h * (i / 4 - 1)));
          mine = Math.max(mine, r - MARGIN - surfaceDistance(hf, p));
        }
        depths.push(mine);
        // The solver's sweep test (wgsl-ccd.ts ccdMoverTo) at this read; the capsule's bounding radius is h + r
        const v = norm(b.velocity), w = norm(b.angularVelocity) * (h + r);
        perCapsule.push({ depth: mine, speed: v, sweeps: v > minSpeed || (w > 0 && v + w > minSpeed) });
        deepest = Math.max(deepest, mine);
      }
    }
    await device.queue.onSubmittedWorkDone();
    const t1 = performance.now();
    steps(world, 200);
    await device.queue.onSubmittedWorkDone();
    const ms = (performance.now() - t1) / 200;
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    depths.sort((a, b) => a - b);
    const percentiles = [0.5, 0.99, 0.999].map((f) => depths[Math.floor(f * depths.length)]);
    return { rows: perCapsule, lost: lost.size, deepest, percentiles, past2cm: depths.filter((x) => x > 0.02).length, ms, counters, overflowSteps: storage.overflowSteps, heldSteps: storage.heldSteps };
  } finally {
    world.destroy();
  }
}

// (Copied with their neighbours, not used here)
void [angle, clamp, unturn, SECOND_END];

// ---- The runs ----------------------------------------------------------------------------------------------------------

const cm = (x: number) => `${(100 * x).toFixed(2)}`;
if (process.argv[2] === 'dose') {
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ...[1.2, 2.4, 4.8, 9.6, 19.2, 1000].map((m) => [`minSpeed ${m}`, { ccd: { minSpeed: m } }] as [string, Partial<WorldOptions>])];
  for (const [name, extra] of arms) {
    const p99: number[][] = [[], []];
    const past = [[0, 0], [0, 0]]; // [passing the 4.8 m/s test, the rest] × [past 2 cm, all]
    for (let k = 0; k <= 2; k++) {
      const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
      for (const [s, as] of (['heightfield', 'mesh'] as const).entries()) {
        const r = await terrainPour(gpu, as, { ...extra, ...g });
        p99[s].push(r.percentiles[1]);
        for (const x of r.rows) {
          past[x.sweeps ? 0 : 1][1]++;
          if (x.depth > 0.02) past[x.sweeps ? 0 : 1][0]++;
        }
      }
    }
    const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
    console.log(`${name}: 99th percentile (cm), k = 0-2, heightfield ${p99[0].map(cm).join(' ')} (mean ${cm(mean(p99[0]))}), mesh ${p99[1].map(cm).join(' ')} (mean ${cm(mean(p99[1]))}); past 2 cm: ${past[0][0]} of ${past[0][1]} passing the 4.8 m/s test (${((100 * past[0][0]) / past[0][1]).toFixed(2)}%), ${past[1][0]} of ${past[1][1]} of the rest (${((100 * past[1][0]) / past[1][1]).toFixed(3)}%)`);
  }
  process.exit(0);
}
for (const [name, extra] of [['ccd: false', { ccd: false }], ['the default', {}]] as [string, Partial<WorldOptions>][]) {
  console.log(`\n${name}: 99th / 99.9th percentile / deepest (cm), heightfield then mesh, and heightfield less mesh at the 99th (mm)`);
  const all: { depth: number; speed: number; sweeps: boolean }[] = [];
  const deep: { depth: number; speed: number; sweeps: boolean }[] = [];
  for (let k = 0; k <= 4; k++) {
    const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
    const field = await terrainPour(gpu, 'heightfield', { ...extra, ...g });
    const mesh = await terrainPour(gpu, 'mesh', { ...extra, ...g });
    console.log(`  k = ${k}: ${cm(field.percentiles[1])} / ${cm(field.percentiles[2])} / ${cm(field.deepest)}; ${cm(mesh.percentiles[1])} / ${cm(mesh.percentiles[2])} / ${cm(mesh.deepest)}; ${((field.percentiles[1] - mesh.percentiles[1]) * 1000).toFixed(2)} mm; lost ${field.lost} and ${mesh.lost}; past 2 cm ${field.past2cm} and ${mesh.past2cm}`);
    for (const r of [field, mesh]) {
      all.push(...r.rows);
      deep.push(...r.rows.filter((x) => x.depth >= r.percentiles[1]));
    }
  }
  const share = (rows: typeof all) => rows.filter((x) => x.sweeps).length / rows.length;
  const median = (rows: typeof all) => [...rows].map((x) => x.speed).sort((a, b) => a - b)[Math.floor(rows.length / 2)];
  console.log(`  capsules passing the sweep test at 10 s (as the default would test them): ${(100 * share(all)).toFixed(2)}% of all ${all.length}, ${(100 * share(deep)).toFixed(2)}% of the ${deep.length} at or past the 99th percentile; median speed ${median(all).toFixed(3)} m/s of all, ${median(deep).toFixed(3)} m/s of those`);
}
process.exit(0);
