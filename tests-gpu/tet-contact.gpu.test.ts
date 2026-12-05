// Tet bodies in contact on the GPU (STE-3658 D5 slice 3 item 2; docs/API.md "Tet contact"): `addTets({ collide })`
// (the set self-colliding, the pairs sharing a tet kept apart while it acts) with the World's
// `particlePairMarginFraction`, against each other and against rigid bodies; and one cloth case with the pair
// margin on, so that its applying to every particle–particle pair is measured. No CPU reference for contact: the
// cases are geometric, near the origin.
//
// Bounds, stated before the first run (2026-12-05; the design note's (j)–(q), the lead's additions, and (r)).
// Material E = 1e5 Pa, ν = 0.3, ρ = 1000 kg/m³; 0.1 m cubes of 3 × 3 × 3 cells (64 particles, 135 tets, 1 kg);
// particle radius r = half a cell (16.67 mm); 20 iterations at 120 Hz; particlePairMarginFraction 0.1, so two
// particles rest 2r − m_pp apart with m_pp = 0.1 r = 1.67 mm (31.67 mm, above a lattice face's centre-to-corner
// distance cell/√2 = 23.57 mm; with the World's 1 cm margin it would be 23.33 mm, under it); particle–rigid pairs
// keep the contact margin m_pr = 10 mm (a particle centre rests r − m_pr = 6.67 mm off a rigid surface). "Cross pairs"
// are pairs of particles of different bodies; the separation bound is (2r − m_pp) − 1 mm = 30.67 mm. Every step loop
// awaits a readback each step; every test asserts 0 steps held by adaptive storage and no contact overflow.
// (j) Separation: a cube resting on a fixed box, a second dropped 2 cm onto it, offset half a cell in x and z (its
//     particles over the lower top face's square centres), gravity −10, 3 s: finite every step; over the last 0.5 s
//     every cross pair ≥ 30.67 mm and the fastest particle under 1e-2 m/s.
// (k) Stack: 4 cubes, aligned, released 1 mm above their contact distances on a fixed box, 3 s, over the last 0.5 s:
//     each cube's volume within 3% of rest; each gap between a cube's top layer and the next one's bottom layer (mean
//     heights) within 1 mm of 2r − m_pp; the top cube's top layer within 5 mm of (r − m_pr) + 4 × 0.1 m + 3 (2r − m_pp)
//     less the sag of uniaxial compression under the weight above each cube's middle, Σ h ρ g h_k / E = 8.0 mm (the
//     bottom cube at 3.5% strain); fastest particle under 1e-2 m/s; finite every step.
// (l) A cube dropped 5 cm onto a dynamic 0.1 m, 1 kg rigid box resting on a fixed box, 3 s, over the last 0.5 s: every
//     particle centre at least (r − m_pr) − 1 mm = 5.67 mm outside the dynamic box; volume loss ≤ 3%; every tet's
//     J > 0 at the end; the box and every particle under 1e-2 m/s.
// (m) The same rigid box dropped 5 cm onto a cube resting on a fixed box, 3 s, over the last 0.5 s: the same
//     clearance; the box under 1e-2 m/s and tilted under 5°; the cube's volume loss ≤ 3%.
// (n) Head-on: two cubes 2 cm beyond contact, meeting at 0.5 m/s each along x, gravity 0, 1 s: finite every step;
//     after 1 s every cross pair ≥ 30.67 mm; total momentum within 1e-3 of one cube's (5e-4 kg·m/s); closest
//     approach logged.
// (o) Deep overlap (a documented limit, logged, not asserted but for finiteness): two cubes spawned overlapping by
//     half a cube along x, gravity 0, 2 s: finite asserted; whether and when every cross pair reaches 30.67 mm, the
//     closest cross pair and the centroids' separation at the end logged.
// (p) Opt-in: a tet World without `collide` steps as before (tests-gpu/tet.gpu.test.ts' state hashes, unchanged from
//     #312's, in its runs); default texts unchanged (tests/particle-margin-variant.test.ts, the default Worlds'
//     pinned fingerprints).
// (q) The pour: 64 cubes (4 layers of 4 × 4; layers' spheres 3 cm apart, a layer's cubes 1.2 cm beyond contact;
//     seeded offsets up to 5 mm and sideways speeds up to 0.2 m/s) released into a fixed open box (0.6 × 0.6 m
//     inside, walls 0.8 m), gravity −10, 5 s: finite every step;
//     none lost (every particle inside the box's inner walls and above its floor, each widened by r, at the end);
//     over the last 0.5 s every cross pair ≥ 30.67 mm; each cube's volume within 5% of rest at the end.
// (r) Cloth with the pair margin: D3-7's two 1 × 0.5 m sheets (20 × 10, r 25 mm) dropped crosswise onto a table,
//     selfCollision, 60 Hz, 10 iterations, 6 s, particlePairMarginFraction 0.1 (m_pp = 2.5 mm), and the same
//     without it: with it, the closest non-excluded pair ≥ r − m_pp − 1 mm = 21.5 mm at every step, and from 5 s
//     ≥ 2r − m_pp − 2 mm = 45.5 mm; at rest the closest pair with it at least 5 mm farther than without (expected
//     7.5 mm: 47.5 against 40 mm, less sag).
//     First run: the every-step bound missed, 19.07 mm at step 17 (0.28 s) against 21.5 mm; the rest met (45.81 mm,
//     7.02 mm farther). A probe gave 19.07 mm at step 17 without the option too: the landing closes about 29 mm a step
//     at 60 Hz, more than a radius, before any contact exists, so the margin cannot change it (D3-7's once-a-step
//     detection limit); sampled every 15 steps, 22.60 mm with it and 21.68 mm without. Lead's ruling (2026-12-05):
//     recorded as missed, logged, not asserted; asserted instead, for both arms, D3-7's bound for this case carried
//     over as D3-7 measured it: the closest non-excluded pair, sampled every 15 steps, ≥ r − contactMargin − 1 mm =
//     14 mm. The control arm (option absent) runs and both are logged.
// Each test is run 5 times for repeatability (state hashes printed); expected bit-identical (no particleCcd).

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { TetElement } from '../src/avbd3d/ref/tet.ts';
import type { Cloth } from '../src/lib/cloth.ts';
import { latticeTets, World, type Body, type ParticleSet, type TetElements } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type P = [number, number, number];

const E = 1e5;
const NU = 0.3;
const RHO = 1000;
const SIDE = 0.1;
const CELLS = 3;
const CELL = SIDE / CELLS;
const R = CELL / 2;
const PAIR_FRACTION = 0.1;
const M_PP = PAIR_FRACTION * R;
const M_PR = 0.01;
const SEP = 2 * R - M_PP - 1e-3;
const HZ = 120;
const LATTICE = latticeTets(CELLS, CELLS, CELLS, CELL);

/** FNV-1a of float bits. */
function hash(...arrays: Float32Array[]): string {
  let h = 0x811c9dc5;
  for (const a of arrays) for (const x of new Uint32Array(a.buffer, a.byteOffset, a.length)) h = Math.imul(h ^ x, 16777619) >>> 0;
  return h.toString(16).padStart(8, '0');
}

const MASSES = (() => {
  const m = new Float64Array(LATTICE.positions.length / 3);
  const p = LATTICE.positions;
  const at = (i: number) => p.subarray(3 * i, 3 * i + 3);
  for (let t = 0; t < LATTICE.tets.length; t += 4) {
    const v = TetElement.rest(at(LATTICE.tets[t]), at(LATTICE.tets[t + 1]), at(LATTICE.tets[t + 2]), at(LATTICE.tets[t + 3])).volume;
    for (let k = 0; k < 4; k++) m[LATTICE.tets[t + k]] += (RHO * v) / 4;
  }
  return m;
})();

function signedVolume(p: ArrayLike<number>, tets: ArrayLike<number>, e: number): number {
  const [i0, i1, i2, i3] = [0, 1, 2, 3].map((k) => 3 * tets[4 * e + k]);
  const a = [p[i1] - p[i0], p[i1 + 1] - p[i0 + 1], p[i1 + 2] - p[i0 + 2]];
  const b = [p[i2] - p[i0], p[i2 + 1] - p[i0 + 1], p[i2 + 2] - p[i0 + 2]];
  const c = [p[i3] - p[i0], p[i3 + 1] - p[i0 + 1], p[i3 + 2] - p[i0 + 2]];
  return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
}
const volume = (p: ArrayLike<number>) => {
  let s = 0;
  for (let e = 0; e < LATTICE.tets.length / 4; e++) s += signedVolume(p, LATTICE.tets, e);
  return s;
};
const REST_VOLUME = volume(LATTICE.positions);
const smallestJ = (p: ArrayLike<number>) => {
  let m = Infinity;
  for (let e = 0; e < LATTICE.tets.length / 4; e++) m = Math.min(m, signedVolume(p, LATTICE.tets, e) / signedVolume(LATTICE.positions, LATTICE.tets, e));
  return m;
};

interface Cube {
  set: ParticleSet;
  elements: TetElements;
}

/** A colliding cube with its lattice's minimum corner at `at`, released at rest or with `velocity`. */
function cube(world: World, at: P, velocity: P = [0, 0, 0]): Cube {
  const positions = Float64Array.from(LATTICE.positions, (v, i) => v + at[i % 3]);
  const velocities = Float64Array.from(positions, (_, i) => velocity[i % 3]);
  const set = world.addParticles({ positions, masses: MASSES, radius: R, velocities })!;
  const elements = world.addTets(set, LATTICE.tets, { youngs: E, poisson: NU, collide: true });
  return { set, elements };
}

async function contactWorld(device: GPUDevice, gravity: P, particles: number, bodies = 8): Promise<World> {
  return World.create({ device, maxBodies: bodies, maxParticles: particles, dt: 1 / HZ, iterations: 20, gravity, particlePairMarginFraction: PAIR_FRACTION });
}

/** The closest pair of particles of different sets (a grid of cells `reach` wide), or Infinity beyond `reach`. */
function closestCross(sets: Float32Array[], reach = 0.05): number {
  const cells = new Map<string, number[]>();
  const pts: { x: number; y: number; z: number; s: number }[] = [];
  sets.forEach((p, s) => {
    for (let i = 0; i < p.length; i += 3) pts.push({ x: p[i], y: p[i + 1], z: p[i + 2], s });
  });
  const cellOf = (v: number) => Math.floor(v / reach);
  pts.forEach((q, k) => {
    const id = `${cellOf(q.x)},${cellOf(q.y)},${cellOf(q.z)}`;
    const list = cells.get(id);
    if (list) list.push(k);
    else cells.set(id, [k]);
  });
  let min = Infinity;
  pts.forEach((q, k) => {
    const [cx, cy, cz] = [cellOf(q.x), cellOf(q.y), cellOf(q.z)];
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      for (const m of cells.get(`${cx + dx},${cy + dy},${cz + dz}`) ?? []) {
        if (m <= k || pts[m].s === q.s) continue;
        min = Math.min(min, Math.hypot(q.x - pts[m].x, q.y - pts[m].y, q.z - pts[m].z));
      }
    }
  });
  return min;
}

const fastest = (v: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < v.length; i += 3) m = Math.max(m, Math.hypot(v[i], v[i + 1], v[i + 2]));
  return m;
};
const finite = (cubes: Cube[]) => cubes.every((c) => c.set.positions.every(Number.isFinite) && c.set.velocities.every(Number.isFinite));
/** Mean height of lattice layer j (particles x fastest, then y, then z). */
const layerY = (p: ArrayLike<number>, j: number) => {
  let s = 0;
  for (let k = 0; k <= CELLS; k++) for (let i = 0; i <= CELLS; i++) s += p[3 * (i + (CELLS + 1) * (j + (CELLS + 1) * k)) + 1];
  return s / (CELLS + 1) ** 2;
};

/** Every step a readback, awaited (it lands before the next step). */
async function steps(world: World, n: number, each?: (k: number) => void): Promise<void> {
  for (let k = 1; k <= n; k++) {
    world.step();
    await world.read();
    each?.(k);
  }
}

/** Overflow and held steps, asserted 0, as a line. */
async function storage(world: World): Promise<string> {
  const counters = await world.solver.readCounters();
  const held = world.contactStorage.heldSteps ?? 0;
  assert.equal(counters.overflow, 0, 'no contact overflow');
  assert.equal(held, 0, 'no steps held');
  return `${counters.colors} colours, overflow ${counters.overflow}, ${held} steps held`;
}

/** A particle centre's distance outside box `body` (size `size`); negative inside. */
function outside(body: Body, size: P, p: P): number {
  const [x, y, z, w] = body.rotation;
  const c = body.position;
  const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
  // Rotate d by the conjugate (−x, −y, −z, w)
  const u = [-x, -y, -z];
  const t = [2 * (u[1] * d[2] - u[2] * d[1]), 2 * (u[2] * d[0] - u[0] * d[2]), 2 * (u[0] * d[1] - u[1] * d[0])];
  const l = [d[0] + w * t[0] + (u[1] * t[2] - u[2] * t[1]), d[1] + w * t[1] + (u[2] * t[0] - u[0] * t[2]), d[2] + w * t[2] + (u[0] * t[1] - u[1] * t[0])];
  const q = l.map((v, k) => Math.abs(v) - size[k] / 2);
  const out = Math.hypot(...q.map((v) => Math.max(v, 0)));
  return out > 0 ? out : Math.max(...q);
}
const tilt = (body: Body) => {
  const [x, , z] = body.rotation;
  return (Math.acos(Math.min(1, 1 - 2 * (x * x + z * z))) * 180) / Math.PI;
};

gpuTest('tet contact (j): a cube dropped onto another, offset half a cell, keeps every cross pair apart', async (device) => {
  const world = await contactWorld(device, [0, -10, 0], 128);
  world.addBox({ size: [1, 0.2, 1], position: [0, -0.1, 0], fixed: true });
  const lower = cube(world, [-SIDE / 2, R, -SIDE / 2]);
  const upper = cube(world, [-SIDE / 2 + CELL / 2, R + SIDE + (2 * R - M_PP) + 0.02, -SIDE / 2 + CELL / 2]);
  const n = 3 * HZ;
  let ok = true;
  let tail = Infinity;
  let worst = Infinity;
  let speed = 0;
  await steps(world, n, (k) => {
    ok &&= finite([lower, upper]);
    const d = closestCross([lower.set.positions, upper.set.positions]);
    worst = Math.min(worst, d);
    if (k > n - HZ / 2) {
      tail = Math.min(tail, d);
      speed = Math.max(speed, fastest(lower.set.velocities), fastest(upper.set.velocities));
    }
  });
  const state = hash(lower.set.positions, upper.set.positions, upper.set.velocities);
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (j) drop onto a cube: closest cross pair ${(1e3 * tail).toFixed(2)} mm over the last 0.5 s (bound ${(1e3 * SEP).toFixed(2)} mm), ${(1e3 * worst).toFixed(2)} mm at worst over all steps (logged); fastest ${speed.toExponential(2)} m/s; ${line}; state ${state}`);
  assert.ok(ok, 'finite');
  assert.ok(tail >= SEP, `closest cross pair ${tail}`);
  assert.ok(speed < 1e-2, `speed ${speed}`);
});

gpuTest('tet contact (k): a stack of 4 cubes rests at its contact distances, keeping volume', async (device) => {
  const world = await contactWorld(device, [0, -10, 0], 256);
  world.addBox({ size: [1, 0.2, 1], position: [0, -0.1, 0], fixed: true });
  const cubes = [0, 1, 2, 3].map((k) => cube(world, [-SIDE / 2, R - M_PR + k * (SIDE + 2 * R - M_PP + 1e-3), -SIDE / 2]));
  const n = 3 * HZ;
  let ok = true;
  let speed = 0;
  const gapErr = [0, 0, 0];
  let topErr = 0;
  let volErr = 0;
  const sag = [0, 1, 2, 3].reduce((s, k) => s + (SIDE * (RHO * SIDE ** 3) * 10 * (3.5 - k)) / (SIDE * SIDE) / E, 0);
  const predicted = R - M_PR + 4 * SIDE + 3 * (2 * R - M_PP) - sag;
  let top = 0;
  const gaps = [0, 0, 0];
  await steps(world, n, (k) => {
    ok &&= finite(cubes);
    if (k <= n - HZ / 2) return;
    const p = cubes.map((c) => c.set.positions);
    for (let g = 0; g < 3; g++) {
      gaps[g] = layerY(p[g + 1], 0) - layerY(p[g], CELLS);
      gapErr[g] = Math.max(gapErr[g], Math.abs(gaps[g] - (2 * R - M_PP)));
    }
    top = layerY(p[3], CELLS);
    topErr = Math.max(topErr, Math.abs(top - predicted));
    for (const c of cubes) {
      volErr = Math.max(volErr, Math.abs(volume(c.set.positions) / REST_VOLUME - 1));
      speed = Math.max(speed, fastest(c.set.velocities));
    }
  });
  const state = hash(...cubes.map((c) => c.set.positions));
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (k) stack of 4: gaps ${gaps.map((g) => (1e3 * g).toFixed(2)).join(', ')} mm against ${(1e3 * (2 * R - M_PP)).toFixed(2)} (worst off ${(1e3 * Math.max(...gapErr)).toFixed(2)} mm, bound 1 mm); top layer at ${(1e3 * top).toFixed(2)} mm against ${(1e3 * predicted).toFixed(2)} predicted with ${(1e3 * sag).toFixed(2)} mm of sag (worst off ${(1e3 * topErr).toFixed(2)} mm, bound 5 mm); volume off rest by ${(100 * volErr).toFixed(3)}% at most (bound 3%); fastest ${speed.toExponential(2)} m/s; ${line}; state ${state}`);
  assert.ok(ok, 'finite');
  for (const e of gapErr) assert.ok(e <= 1e-3, `gap off by ${e}`);
  assert.ok(topErr <= 5e-3, `top off by ${topErr}`);
  assert.ok(volErr <= 0.03, `volume off by ${volErr}`);
  assert.ok(speed < 1e-2, `speed ${speed}`);
});

const BOX: P = [0.1, 0.1, 0.1];
const CLEAR = R - M_PR - 1e-3;

gpuTest('tet contact (l): a cube dropped onto a dynamic rigid box rests on it', async (device) => {
  const world = await contactWorld(device, [0, -10, 0], 64);
  world.addBox({ size: [1, 0.2, 1], position: [0, -0.1, 0], fixed: true });
  const box = world.addBox({ size: BOX, position: [0, 0.05, 0], density: 1000 })!;
  const c = cube(world, [-SIDE / 2, 0.1 + (R - M_PR) + 0.05, -SIDE / 2]);
  const n = 3 * HZ;
  let ok = true;
  let clearance = Infinity;
  let speed = 0;
  await steps(world, n, (k) => {
    ok &&= finite([c]);
    if (k <= n - HZ / 2) return;
    const p = c.set.positions;
    for (let i = 0; i < p.length; i += 3) clearance = Math.min(clearance, outside(box, BOX, [p[i], p[i + 1], p[i + 2]]));
    speed = Math.max(speed, fastest(c.set.velocities), Math.hypot(...box.velocity));
  });
  const p = c.set.positions;
  const loss = 1 - volume(p) / REST_VOLUME;
  const j = smallestJ(p);
  const state = hash(p, Float32Array.from(box.position));
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (l) cube onto a dynamic box: closest particle centre ${(1e3 * clearance).toFixed(2)} mm outside the box over the last 0.5 s (bound ${(1e3 * CLEAR).toFixed(2)} mm); volume loss ${(100 * loss).toFixed(3)}% (bound 3%); smallest J ${j.toFixed(4)}; fastest ${speed.toExponential(2)} m/s; ${line}; state ${state}`);
  assert.ok(ok, 'finite');
  assert.ok(clearance >= CLEAR, `clearance ${clearance}`);
  assert.ok(loss <= 0.03, `loss ${loss}`);
  assert.ok(j > 0, `J ${j}`);
  assert.ok(speed < 1e-2, `speed ${speed}`);
});

gpuTest('tet contact (m): a rigid box dropped onto a cube rests on it', async (device) => {
  const world = await contactWorld(device, [0, -10, 0], 64);
  world.addBox({ size: [1, 0.2, 1], position: [0, -0.1, 0], fixed: true });
  const c = cube(world, [-SIDE / 2, R - M_PR, -SIDE / 2]);
  const box = world.addBox({ size: BOX, position: [0, R - M_PR + SIDE + (R - M_PR) + 0.05 + 0.05, 0], density: 1000 })!;
  const n = 3 * HZ;
  let ok = true;
  let clearance = Infinity;
  let speed = 0;
  let tilted = 0;
  await steps(world, n, (k) => {
    ok &&= finite([c]);
    if (k <= n - HZ / 2) return;
    const p = c.set.positions;
    for (let i = 0; i < p.length; i += 3) clearance = Math.min(clearance, outside(box, BOX, [p[i], p[i + 1], p[i + 2]]));
    speed = Math.max(speed, Math.hypot(...box.velocity));
    tilted = Math.max(tilted, tilt(box));
  });
  const loss = 1 - volume(c.set.positions) / REST_VOLUME;
  const state = hash(c.set.positions, Float32Array.from(box.position));
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (m) box onto a cube: closest particle centre ${(1e3 * clearance).toFixed(2)} mm outside the box over the last 0.5 s (bound ${(1e3 * CLEAR).toFixed(2)} mm); box speed ${speed.toExponential(2)} m/s, tilt ${tilted.toFixed(3)}° (bounds 1e-2 m/s, 5°); cube volume loss ${(100 * loss).toFixed(3)}% (bound 3%); ${line}; state ${state}`);
  assert.ok(ok, 'finite');
  assert.ok(clearance >= CLEAR, `clearance ${clearance}`);
  assert.ok(speed < 1e-2, `box speed ${speed}`);
  assert.ok(tilted < 5, `tilt ${tilted}`);
  assert.ok(loss <= 0.03, `loss ${loss}`);
});

gpuTest('tet contact (n): two cubes meeting head-on separate, conserving momentum', async (device) => {
  const world = await contactWorld(device, [0, 0, 0], 128);
  const gap = 2 * R - M_PP + 0.02;
  const a = cube(world, [-SIDE - gap / 2, 0.5, 0], [0.5, 0, 0]);
  const b = cube(world, [gap / 2, 0.5, 0], [-0.5, 0, 0]);
  let ok = true;
  let closest = Infinity;
  await steps(world, HZ, () => {
    ok &&= finite([a, b]);
    closest = Math.min(closest, closestCross([a.set.positions, b.set.positions]));
  });
  const end = closestCross([a.set.positions, b.set.positions], 0.2);
  const momentum = [0, 1, 2].map((k) => [a, b].reduce((s, c) => {
    const v = c.set.velocities;
    for (let i = 0; i < MASSES.length; i++) s += MASSES[i] * v[3 * i + k];
    return s;
  }, 0));
  const p = Math.hypot(...momentum);
  const state = hash(a.set.positions, b.set.positions, a.set.velocities, b.set.velocities);
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (n) head-on at 0.5 m/s each: closest approach ${(1e3 * closest).toFixed(2)} mm (logged), closest cross pair after 1 s ${(1e3 * end).toFixed(2)} mm (bound ${(1e3 * SEP).toFixed(2)} mm); total momentum ${p.toExponential(2)} kg·m/s (bound 5e-4); ${line}; state ${state}`);
  assert.ok(ok, 'finite');
  assert.ok(end >= SEP, `after 1 s ${end}`);
  assert.ok(p <= 5e-4, `momentum ${p}`);
});

gpuTest('tet contact (o): two cubes spawned half overlapping (a limit: logged)', async (device) => {
  const world = await contactWorld(device, [0, 0, 0], 128);
  const a = cube(world, [0, 0.5, 0]);
  const b = cube(world, [SIDE / 2, 0.5, 0]);
  let ok = true;
  let separatedAt = 0;
  await steps(world, 2 * HZ, (k) => {
    ok &&= finite([a, b]);
    if (!separatedAt && closestCross([a.set.positions, b.set.positions]) >= SEP) separatedAt = k;
  });
  const end = closestCross([a.set.positions, b.set.positions], 0.2);
  const cx = (p: Float32Array) => p.filter((_, i) => i % 3 === 0).reduce((s, v) => s + v, 0) / 64;
  const apart = cx(b.set.positions) - cx(a.set.positions);
  const state = hash(a.set.positions, b.set.positions);
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (o) half overlapping: ${separatedAt ? `every cross pair ≥ ${(1e3 * SEP).toFixed(2)} mm from step ${separatedAt}` : 'never separated'}; closest cross pair at 2 s ${(1e3 * end).toFixed(2)} mm, centroids ${(1e3 * apart).toFixed(1)} mm apart along x (${(1e3 * SIDE / 2).toFixed(0)} at the start); ${line}; state ${state}`);
  assert.ok(ok, 'finite');
});

gpuTest('tet contact (q): 64 cubes poured into an open box', async (device) => {
  const world = await contactWorld(device, [0, -10, 0], 64 * 64, 16);
  const inner = 0.6;
  const wall = 0.1;
  const height = 0.8;
  world.addBox({ size: [inner + 2 * wall, 0.2, inner + 2 * wall], position: [0, -0.1, 0], fixed: true });
  for (const [x, z, sx, sz] of [[-(inner + wall) / 2, 0, wall, inner], [(inner + wall) / 2, 0, wall, inner], [0, -(inner + wall) / 2, inner + 2 * wall, wall], [0, (inner + wall) / 2, inner + 2 * wall, wall]]) {
    world.addBox({ size: [sx, height, sz], position: [x, height / 2, z], fixed: true });
  }
  let seed = 3658;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  const cubes: Cube[] = [];
  const pitch = SIDE + (2 * R - M_PP) + 0.012;
  for (let layer = 0; layer < 4; layer++) {
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        const at: P = [(i - 1.5) * pitch - SIDE / 2 + 0.005 * (2 * random() - 1), R + 0.02 + layer * (SIDE + 2 * R + 0.03), (j - 1.5) * pitch - SIDE / 2 + 0.005 * (2 * random() - 1)];
        cubes.push(cube(world, at, [0.2 * (2 * random() - 1), 0, 0.2 * (2 * random() - 1)]));
      }
    }
  }
  const n = 5 * HZ;
  let ok = true;
  let tail = Infinity;
  await steps(world, n, (k) => {
    ok &&= finite(cubes);
    if (k > n - HZ / 2) tail = Math.min(tail, closestCross(cubes.map((c) => c.set.positions)));
  });
  let lost = 0;
  let volErr = 0;
  let speed = 0;
  for (const c of cubes) {
    const p = c.set.positions;
    for (let i = 0; i < p.length; i += 3) if (!(Math.abs(p[i]) <= inner / 2 + R && Math.abs(p[i + 2]) <= inner / 2 + R && p[i + 1] >= -R)) lost++;
    volErr = Math.max(volErr, Math.abs(volume(p) / REST_VOLUME - 1));
    speed = Math.max(speed, fastest(c.set.velocities));
  }
  const state = hash(...cubes.map((c) => c.set.positions));
  const line = await storage(world);
  world.destroy();
  console.log(`tet contact (q) pour of 64: closest cross pair ${(1e3 * tail).toFixed(2)} mm over the last 0.5 s (bound ${(1e3 * SEP).toFixed(2)} mm); ${lost} particles outside the box; largest volume error ${(100 * volErr).toFixed(3)}% (bound 5%); fastest at the end ${speed.toExponential(2)} m/s (logged); ${line}; state ${state}`);
  assert.ok(ok, 'finite');
  assert.equal(lost, 0, 'none lost');
  assert.ok(tail >= SEP, `closest cross pair ${tail}`);
  assert.ok(volErr <= 0.05, `volume off by ${volErr}`);
});

// (r) Cloth with the pair margin ------------------------------------------------------------------------------------

/** The closest pair of particles over the cloths that neither an edge nor a hinge joins (as self-collision.gpu.test.ts). */
function closestCloth(cloths: Cloth[]): number {
  const pos: number[] = [];
  const joined = new Set<string>();
  let base = 0;
  for (const c of cloths) {
    const e = c.topology.edges;
    for (let k = 0; k < e.length; k += 2) joined.add(`${base + Math.min(e[k], e[k + 1])},${base + Math.max(e[k], e[k + 1])}`);
    const h = c.topology.bendPairs;
    for (let k = 0; k < h.length; k += 2) joined.add(`${base + h[k]},${base + h[k + 1]}`);
    pos.push(...c.set.positions);
    base += c.set.count;
  }
  let min = Infinity;
  const n = pos.length / 3;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(pos[3 * i] - pos[3 * j], pos[3 * i + 1] - pos[3 * j + 1], pos[3 * i + 2] - pos[3 * j + 2]);
      if (d < min && !joined.has(`${i},${j}`)) min = d;
    }
  }
  return min;
}

const flat = (h: number, turn = 0) => new THREE.Matrix4().makeTranslation(0, h, 0).multiply(new THREE.Matrix4().makeRotationY(turn)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));

gpuTest('tet contact (r): the pair margin applies to cloth: crosswise sheets rest farther apart with it', async (device) => {
  const rest: number[] = [];
  for (const pair of [PAIR_FRACTION, undefined]) {
    const world = await World.create({ device, maxBodies: 4, maxParticles: 2 * 231, dt: 1 / 60, iterations: 10, ...(pair !== undefined ? { particlePairMarginFraction: pair } : {}) });
    world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
    const sheets = [0.3, 0.45].map((h, k) => world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: flat(h, (k * Math.PI) / 2), density: 0.2, friction: 0.5, selfCollision: true })!);
    const r = sheets[0].set.radius;
    const mpp = pair !== undefined ? Math.min(M_PR, pair * r) : M_PR;
    let worst = Infinity;
    let sampled = Infinity;
    let atRest = Infinity;
    let ok = true;
    const n = 6 * 60;
    for (let k = 1; k <= n; k++) {
      world.step();
      await world.read();
      ok &&= sheets.every((s) => s.set.positions.every(Number.isFinite));
      const d = closestCloth(sheets);
      worst = Math.min(worst, d);
      if (k % 15 === 0) sampled = Math.min(sampled, d);
      if (k > 5 * 60) atRest = Math.min(atRest, d);
    }
    const state = hash(...sheets.map((s) => s.set.positions));
    const line = await storage(world);
    world.destroy();
    rest.push(atRest);
    console.log(`tet contact (r) crosswise sheets, particlePairMarginFraction ${pair ?? 'absent'}: closest non-excluded pair ${(1e3 * worst).toFixed(2)} mm at worst over every step${pair !== undefined ? ` (bound ${(1e3 * (r - mpp - 1e-3)).toFixed(2)} mm missed and recorded: logged, not asserted)` : ''}, ${(1e3 * sampled).toFixed(2)} mm sampled every 15 steps (D3-7's bound ${(1e3 * (r - M_PR - 1e-3)).toFixed(2)} mm), ${(1e3 * atRest).toFixed(2)} mm from 5 s${pair !== undefined ? ` (bound ${(1e3 * (2 * r - mpp - 2e-3)).toFixed(2)} mm)` : ''} (r ${(1e3 * r).toFixed(1)} mm); ${line}; state ${state}`);
    assert.ok(ok, 'finite');
    assert.ok(sampled >= r - M_PR - 1e-3, `sampled every 15 steps ${sampled}`);
    if (pair !== undefined) assert.ok(atRest >= 2 * r - mpp - 2e-3, `at rest ${atRest}`);
  }
  console.log(`tet contact (r): at rest ${(1e3 * (rest[0] - rest[1])).toFixed(2)} mm farther apart with the pair margin (bound 5 mm)`);
  assert.ok(rest[0] - rest[1] >= 5e-3, `with ${rest[0]}, without ${rest[1]}`);
});
