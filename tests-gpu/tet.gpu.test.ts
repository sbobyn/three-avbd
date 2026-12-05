// Stable Neo-Hookean tetrahedra on the GPU (STE-3658, D5 slice 2, docs/SOFT_BODY_DESIGN.md §5.2): the T_TET
// record's rows in the particle primal against the CPU reference's TetElement (../src/avbd3d/ref/tet.ts),
// then World.addTets envelopes mirroring slice 1's (tests/tet-reference.test.ts) with the ground on the
// World's real contact path (a fixed box), not the test-only ParticlePlane.
//
// Bounds, stated before the first run (2026-12-04). Material E = 1e5 Pa, ν = 0.3, ρ = 1000 kg/m³ (μ, λ from
// snhParameters); a 0.1 m cube of 3 × 3 × 3 cells (64 particles, 135 tets, 1 kg, ρV₀/4 from each tet a corner
// of); dt 1/120.
// (P) Parity, seeded single steps with fixed sequential colours (aero.gpu.test.ts' method), 10 iterations,
//     gravity −10, no ground: the cube starting deformed (every particle moved by seeded noise up to a tenth
//     of a cell, and the box's corner particle pushed through its tet's opposite face, so that tet starts
//     inverted), from frames 0, 3, 15 and 45 of the reference: poses within 1e-6 m after one step and 2e-6 m
//     after two (the bound bending and aero met; f32 near the origin, coordinates under 0.5 m).
// World envelopes at 20 iterations (slice 1's), every readback awaited each step (they land before the next):
// (b) A single tet and the cube at rest, gravity 0, 100 steps: no particle moves more than 1e-6 m (slice 1's
//     1e-10 is f64; f32 positions under 1 m have an ulp under 1.2e-7).
//     First run: the single tet missed (8.0e-6 m; 1.13e-5 m in a probe), the cube met it (6.3e-8 m in a probe).
//     The lone tet drifts as a whole at a steady ~2.6e-5 m/s² (docs/FINDINGS.md, docs/API.md "Tet elements").
//     Lead's ruling (2026-12-04): recorded as missed, logged with its drift acceleration, not asserted; the cube
//     at rest asserted at 1e-6 m (added after the single-tet miss).
//     Since the displacement-gradient form (2026-12-04, slice 3; (g) below): the single tet moves 0 m (it moved
//     8.0e-6 m under the F form), and (b) asserts it at 1e-6 m too (lead's ruling).
// (c) The cube stretched to 1.3 along x, and compressed to 0.8 in every direction (its rest shape given as
//     `rest`), released at rest, gravity 0: total volume within 1% of rest at 2 s and within 2% over the last
//     0.5 s.
// (d) A single tet with one vertex reflected through the opposite face (J = −1), and one flattened (J = 0):
//     after 2 s, J > 0 and |J − 1| ≤ 0.05.
// (e) The cube dropped from 0.05 m onto a fixed box (top at y = 0, friction default), gravity −10 along y, 3 s:
//     every particle finite at every step; the fastest particle under 1e-2 m/s over the last 0.25 s; volume
//     loss at most 3%; every tet's J > 0 at the end; no particle more than 1 mm into the box (its centre's
//     height less its radius ≥ −1 mm); no contact overflow, and steps held by adaptive storage printed.
//     First run: every bound met but the depth: 9.94 mm, the deepest over all steps. That bound was written from
//     slice 1's ParticlePlane and does not describe the real contact path: a particle rests at its radius less
//     the 1 cm contact margin (docs/API.md, World particles), here 1.7 mm of centre below the box top, and the
//     landing at 1 m/s travels 8.3 mm a step, about one radius, with no particle CCD. Lead's ruling
//     (2026-12-04): recorded as missed and logged, not asserted; the 5 cm drop and the default margin kept.
//     Added then, stated before its first run: over the last 0.5 s, the lowest particle centre no deeper below
//     the box top than (contact margin − radius) + 1 mm, and no particle faster than 1e-2 m/s.
// (f) Handles: disabled (setEnabled(false)) the stretched cube, released at rest in zero gravity, does not move
//     (no particle more than 1e-6 m in 0.5 s); enabled again it recovers as (c) does (volume within 1% of rest
//     1.5 s later). A second stretched cube, its tets removed one step after they were placed: it stops acting
//     (zero gravity, so every particle's velocity stays within 1e-6 m/s of what it had at removal for 0.5 s).
//
// The displacement-gradient form (2026-12-04, STE-3658 slice 3, item 1; lead's ruling, option 1): the shader forms
// H = F − I from each edge's change since rest (x_l − x_0 − E_l, E_l the rest edges now in the record) and
// P = μ(H + Hᵀ − tr(H) I − cof(H)) + λ(J − 1) cof(F), J − 1 = tr H + ½(tr²H − tr H²) + det H: algebraically P(F),
// but every term is 0 at rest and its rounding is relative to |H|, not |F|. Bounds, stated before its first run:
// (g) A single tet at rest, 100 steps, with positionPrecision 'compensated' (the default), 'f32' and 'displacement':
//     no particle moves more than 1e-6 m in each (b's bound, missed by the F form at 8.0e-6 m and by P-first, a
//     local hold, at 2.73e-6 m under 'compensated'). If met, (b)'s single tet becomes an assertion.
// (P) unchanged and no worse than the F form's 3.61e-8 m after one step.
//     First run: missed, 7.08e-8 m (recorded; lead's ruling 2026-12-04: the form ships). Per seed frame the worst
//     is frame 45, the cube 0.7 m from the origin where a position ulp is 5.96e-8 m: the F form's 3.61e-8 m was
//     0.6 ulp, this form's 7.08e-8 m is 1.2 ulp; at frames 0, 3, 15 (near the origin) both are under 1e-8 m,
//     within 2.6e-9 m of each other (docs/FINDINGS.md). Added then (2026-12-04, after the miss): at every seed frame, the
//     one-step pose within 2 f32 position ulps of the frame's largest coordinate. The 1e-6 m assertion stays.
// (h) Parity at large deformation, over several steps: a single tet inverted (one vertex reflected, J = −1) and one
//     flattened (J = 0), seeded from the reference with fixed sequential colours, 10 iterations, no gravity: within
//     1e-6 m after one step and 1e-5 m after 10 (it recovers through large H in those steps). Expected against the
//     F form: with |H| of order 1, H's terms are rounded relative to an O(1) size, as F's were, so large-deformation
//     results should match the F form's to rounding (same envelope figures within a few ulps of their effect);
//     neither better nor worse, unlike rest, where H's terms vanish.
// (c), (d), (e), (f) unchanged (they must pass as they are; their figures listed beside #307's in docs/FINDINGS.md).
// (i) `rest` gives the rest edges: a cube placed stretched with `rest` given, once placed, its tet records' edge words
//     equal the f32 differences of the rest positions (bit for bit), not of the placed positions.

import assert from 'node:assert/strict';
import { B_POS, BODY_FLOATS, J_TET_E1, J_TET_E2, J_TET_E3, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { latticeTets, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';
import { World, type ParticleSet, type TetElements } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type P = [number, number, number];

const E = 1e5;
const NU = 0.3;
const RHO = 1000;
const MATERIAL = snhParameters(E, NU);
const SIDE = 0.1;
const CELLS = 3;
const HZ = 120;
const RADIUS = 0.25 * (SIDE / CELLS);

/** A seeded generator (mulberry32). */
function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a of float bits: a run's state, printed so repeated runs can be compared bit for bit. */
function hash(...arrays: Float32Array[]): string {
  let h = 0x811c9dc5;
  for (const a of arrays) for (const x of new Uint32Array(a.buffer, a.byteOffset, a.length)) h = Math.imul(h ^ x, 16777619) >>> 0;
  return h.toString(16).padStart(8, '0');
}

/** Masses ρV₀/4 from each tet a corner of, at rest positions `rest`. */
function masses(rest: ArrayLike<number>, tets: ArrayLike<number>): Float64Array {
  const m = new Float64Array(rest.length / 3);
  const at = (i: number) => [rest[3 * i], rest[3 * i + 1], rest[3 * i + 2]];
  for (let t = 0; t < tets.length; t += 4) {
    const v = TetElement.rest(at(tets[t]), at(tets[t + 1]), at(tets[t + 2]), at(tets[t + 3])).volume;
    for (let k = 0; k < 4; k++) m[tets[t + k]] += (RHO * v) / 4;
  }
  return m;
}

/** Total signed volume of `tets` at `positions`. */
function volume(positions: ArrayLike<number>, tets: ArrayLike<number>): number {
  let sum = 0;
  for (let t = 0; t < tets.length; t += 4) sum += signedVolume(positions, tets, t / 4);
  return sum;
}

function signedVolume(p: ArrayLike<number>, tets: ArrayLike<number>, e: number): number {
  const [i0, i1, i2, i3] = [0, 1, 2, 3].map((k) => 3 * tets[4 * e + k]);
  const a = [p[i1] - p[i0], p[i1 + 1] - p[i0 + 1], p[i1 + 2] - p[i0 + 2]];
  const b = [p[i2] - p[i0], p[i2 + 1] - p[i0 + 1], p[i2 + 2] - p[i0 + 2]];
  const c = [p[i3] - p[i0], p[i3 + 1] - p[i0 + 1], p[i3 + 2] - p[i0 + 2]];
  return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
}

// (P) ---------------------------------------------------------------------------------------------

/** The reference cube, deformed as (P) states; gravity −10 (the reference's z). */
function referenceCube(): { ref: Solver; particles: Rigid[]; tets: TetElement[] } {
  const ref = new Solver();
  ref.dt = 1 / HZ;
  ref.iterations = 10;
  const { positions, tets } = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
  const m = masses(positions, tets);
  const particles = Array.from({ length: m.length }, (_, i) => new Particle(ref, m[i], RADIUS, positions.subarray(3 * i, 3 * i + 3)));
  const elements: TetElement[] = [];
  for (let t = 0; t < tets.length; t += 4) elements.push(new TetElement(ref, particles[tets[t]], particles[tets[t + 1]], particles[tets[t + 2]], particles[tets[t + 3]], MATERIAL));
  const random = rng(3658);
  const cell = SIDE / CELLS;
  for (const p of particles) for (let k = 0; k < 3; k++) p.positionLin[k] += (2 * random() - 1) * 0.1 * cell;
  // Particle 0 is the box's corner, in one tet only (split A's [0, 1, 2, 4]): through its opposite face x + y + z = cell
  particles[0].positionLin.set([0.6 * cell, 0.6 * cell, 0.6 * cell]);
  return { ref, particles, tets: elements };
}

function seeded(device: GPUDevice, ref: Solver): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

const parityStates: string[] = [];

async function particleDiff(gpu: GpuSolver3D, ref: Solver): Promise<number> {
  const particles = await gpu.readParticles();
  parityStates.push(hash(particles));
  let d = 0;
  ref.bodies.forEach((b, i) => {
    const o = (gpu.gpuIndex(i) - gpu.particleBase) * BODY_FLOATS + B_POS;
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(particles[o + k] - b.positionLin[k]));
  });
  return d;
}

gpuTest('tet: seeded single steps of a deformed cube, one tet inverted, match the CPU reference', async (device) => {
  const { ref, particles, tets } = referenceCube();
  const corner = tets.find((t) => t.bodies.includes(particles[0]))!;
  assert.ok(corner.volumeRatio() < 0, `the corner tet starts inverted (J ${corner.volumeRatio()})`);
  let frame = 0;
  let worst = 0;
  let worstOne = 0;
  let worstUlps = 0;
  for (const at of [0, 3, 15, 45]) {
    while (frame < at) {
      ref.step();
      frame++;
    }
    const gpu = seeded(device, ref);
    assert.ok(gpu.tetCode && gpu.bendingCode, 'the tet variant (with the four-endpoint ones) from the reference');
    let pose = 0;
    for (let s = 0; s < 2; s++) {
      gpu.step();
      ref.step();
      frame++;
      pose = Math.max(pose, await particleDiff(gpu, ref));
      if (s === 0) {
        worstOne = Math.max(worstOne, pose);
        assert.ok(pose < 1e-6, `frame ${at}: single-step pose diff ${pose}`);
        // (P)'s ulp bound (added 2026-12-04 after the 3.61e-8 m miss): 2 f32 ulps of the frame's largest coordinate
        const largest = Math.max(...ref.bodies.map((b) => Math.max(...Array.from(b.positionLin, Math.abs))));
        const ulp = 2 ** (Math.floor(Math.log2(largest)) - 23);
        worstUlps = Math.max(worstUlps, pose / ulp);
        assert.ok(pose <= 2 * ulp, `frame ${at}: single-step pose diff ${pose}, ${(pose / ulp).toFixed(2)} ulps of the largest coordinate ${largest}`);
      }
    }
    assert.ok(pose < 2e-6, `frame ${at}: two-step pose diff ${pose}`);
    worst = Math.max(worst, pose);
    gpu.destroy();
  }
  console.log(`tet parity: pose ≤ ${worstOne.toExponential(2)} m (${worstUlps.toFixed(2)} position ulps at most) after one step, ≤ ${worst.toExponential(2)} m over two; corner tet J ${corner.volumeRatio().toFixed(4)} at frame ${frame}; state ${hash(Float32Array.from(parityStates, (h) => parseInt(h, 16)))}`);
});

// World envelopes ---------------------------------------------------------------------------------

const UNIT_TET = Float64Array.of(0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1);

interface Soft {
  set: ParticleSet;
  tets: Uint32Array;
  elements: TetElements;
  restVolume: number;
}

/**
 * A soft body in `world`: particles at `place(rest)` (masses from the rest shape), tets with the rest shape
 * `rest` moved by `offset`.
 */
function soft(world: World, rest: Float64Array, tets: Uint32Array, offset: P, place = (p: P): P => p): Soft {
  const n = rest.length / 3;
  const restAt = Float64Array.from(rest, (v, i) => v + offset[i % 3]);
  const positions = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) positions.set(place([restAt[3 * i], restAt[3 * i + 1], restAt[3 * i + 2]]), 3 * i);
  const set = world.addParticles({ positions, masses: masses(rest, tets), radius: RADIUS })!;
  const elements = world.addTets(set, tets, { youngs: E, poisson: NU, rest: restAt });
  return { set, tets, elements, restVolume: volume(Float32Array.from(restAt), tets) };
}

function cubeIn(world: World, offset: P, place?: (p: P) => P): Soft {
  const { positions, tets } = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
  return soft(world, positions, tets, offset, place);
}

/** Every step a readback, awaited (it lands before the next step). */
async function steps(world: World, n: number, each?: (k: number) => void): Promise<void> {
  for (let k = 1; k <= n; k++) {
    world.step();
    await world.read();
    each?.(k);
  }
}

const world20 = (device: GPUDevice, gravity: P = [0, 0, 0]) => World.create({ device, maxBodies: 4, maxParticles: 256, dt: 1 / HZ, iterations: 20, gravity });

gpuTest('tet: a single tet and the lattice cube at rest stay at rest (World)', async (device) => {
  for (const which of ['tet', 'cube'] as const) {
    const world = await world20(device);
    const body = which === 'cube' ? cubeIn(world, [0, 0.5, 0]) : soft(world, UNIT_TET, Uint32Array.of(0, 1, 2, 3), [0, 0.5, 0]);
    await world.read();
    const start = body.set.positions;
    await steps(world, 100);
    const now = body.set.positions;
    const state = hash(now, body.set.velocities);
    let moved = 0;
    for (let i = 0; i < now.length; i++) moved = Math.max(moved, Math.abs(now[i] - start[i]));
    // The centroid's drift as a steady acceleration, 2d/t² (a lone tet's, recorded: docs/FINDINGS.md)
    let drift = 0;
    for (let a = 0; a < 3; a++) {
      let d = 0;
      for (let i = a; i < now.length; i += 3) d += (now[i] - start[i]) / (now.length / 3);
      drift += d * d;
    }
    const acceleration = (2 * Math.sqrt(drift)) / (100 / HZ) ** 2;
    const held = world.contactStorage.heldSteps;
    world.destroy();
    console.log(`tet rest (${which}, World): largest move over 100 steps ${moved.toExponential(2)} m, centroid drift as an acceleration ${acceleration.toExponential(2)} m/s²; ${held ?? 0} steps held; state ${state}`);
    assert.ok(moved <= 1e-6, `${which}: moved ${moved}`);
  }
});

gpuTest('tet: a stretched and a compressed cube return to rest volume (World)', async (device) => {
  const centre: P = [0, 0.5, 0];
  const cases: [string, (p: P) => P][] = [
    ['stretched 1.3 along x', ([x, y, z]) => [1.3 * x, y, z]],
    ['compressed 0.8', ([x, y, z]) => [0.8 * x, 0.5 + 0.8 * (y - 0.5), 0.8 * z]],
  ];
  for (const [name, place] of cases) {
    const world = await world20(device);
    const body = cubeIn(world, centre, place);
    await world.read();
    const start = volume(body.set.positions, body.tets) / body.restVolume;
    let tail = 0;
    const n = 2 * HZ;
    await steps(world, n, (k) => {
      if (k > n - HZ / 2) tail = Math.max(tail, Math.abs(volume(body.set.positions, body.tets) / body.restVolume - 1));
    });
    const end = Math.abs(volume(body.set.positions, body.tets) / body.restVolume - 1);
    const state = hash(body.set.positions, body.set.velocities);
    const held = world.contactStorage.heldSteps;
    world.destroy();
    console.log(`tet cube ${name} (World): volume ${start.toFixed(3)} of rest at release, off by ${(100 * end).toExponential(2)}% at 2 s, at most ${(100 * tail).toExponential(2)}% over the last 0.5 s; ${held ?? 0} steps held; state ${state}`);
    assert.ok(end <= 0.01, `${name}: ${end} at 2 s`);
    assert.ok(tail <= 0.02, `${name}: ${tail} over the last 0.5 s`);
  }
});

gpuTest('tet: an inverted and a flattened tet recover (World)', async (device) => {
  const cases: [string, number][] = [['inverted', -0.1], ['flattened', 0]];
  for (const [name, z] of cases) {
    const world = await world20(device);
    const body = soft(world, UNIT_TET, Uint32Array.of(0, 1, 2, 3), [0, 0.5, 0], (p) => (p[2] > 0 ? [p[0], p[1], z] : p));
    await world.read();
    const ratio = () => signedVolume(body.set.positions, body.tets, 0) / body.restVolume;
    const start = ratio();
    await steps(world, 2 * HZ);
    const j = ratio();
    const state = hash(body.set.positions, body.set.velocities);
    world.destroy();
    console.log(`tet ${name} (World): J ${start.toFixed(5)} at release, ${j.toFixed(5)} after 2 s; state ${state}`);
    assert.ok(j > 0 && Math.abs(j - 1) <= 0.05, `${name}: J ${j}`);
  }
});

gpuTest('tet: a cube dropped on a fixed box settles, keeping its volume (World, real contact path)', async (device) => {
  const world = await world20(device, [0, -10, 0]);
  world.addBox({ size: [1, 0.2, 1], position: [0, -0.1, 0], fixed: true });
  const drop = 0.05;
  const body = cubeIn(world, [-SIDE / 2, drop + RADIUS, -SIDE / 2]);
  const n = 3 * HZ;
  let finite = true;
  let tailSpeed = 0;
  let deepest = -Infinity;
  let restingDepth = -Infinity;
  let restingSpeed = 0;
  await steps(world, n, (k) => {
    const p = body.set.positions;
    const v = body.set.velocities;
    finite &&= p.every(Number.isFinite) && v.every(Number.isFinite);
    for (let i = 1; i < p.length; i += 3) deepest = Math.max(deepest, RADIUS - p[i]);
    if (k > n - HZ / 4) for (let i = 0; i < v.length; i += 3) tailSpeed = Math.max(tailSpeed, Math.hypot(v[i], v[i + 1], v[i + 2]));
    if (k > n - HZ / 2) {
      for (let i = 1; i < p.length; i += 3) restingDepth = Math.max(restingDepth, -p[i]);
      for (let i = 0; i < v.length; i += 3) restingSpeed = Math.max(restingSpeed, Math.hypot(v[i], v[i + 1], v[i + 2]));
    }
  });
  const margin = world.solver.params.contactMargin;
  const restingBound = margin - RADIUS + 1e-3;
  const p = body.set.positions;
  const loss = 1 - volume(p, body.tets) / body.restVolume;
  let minJ = Infinity;
  for (let e = 0; e < body.tets.length / 4; e++) {
    const rest = signedVolume(Float32Array.from(latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS).positions), body.tets, e);
    minJ = Math.min(minJ, signedVolume(p, body.tets, e) / rest);
  }
  // Sag (logged, not bounded): the top layer's mean height over the bottom's against ρgh²/(2E). Particles are numbered x fastest, then y, then z
  const layer = CELLS + 1;
  const meanY = (j: number) => {
    let s = 0;
    for (let k = 0; k <= CELLS; k++) for (let i = 0; i <= CELLS; i++) s += p[3 * (i + layer * (j + layer * k)) + 1];
    return s / (layer * layer);
  };
  const sag = SIDE - (meanY(CELLS) - meanY(0));
  const counters = await world.solver.readCounters();
  const held = world.contactStorage.heldSteps;
  const state = hash(p, body.set.velocities);
  world.destroy();
  console.log(`tet cube drop (World, fixed box): fastest particle over the last 0.25 s ${tailSpeed.toExponential(2)} m/s, volume loss ${(100 * loss).toFixed(3)}%, smallest J ${minJ.toFixed(4)}, deepest into the box over all steps ${(1e3 * deepest).toFixed(3)} mm (bound 1 mm missed and recorded: logged, not asserted; one radius of travel a step at landing, no particle CCD), lowest centre over the last 0.5 s ${(1e3 * restingDepth).toFixed(3)} mm below the box top (bound ${(1e3 * restingBound).toFixed(3)} mm, margin ${(1e3 * margin).toFixed(1)} mm), fastest over the last 0.5 s ${restingSpeed.toExponential(2)} m/s, sag ${(1e3 * sag).toFixed(3)} mm against ρgh²/(2E) ${((1e3 * RHO * 10 * SIDE * SIDE) / (2 * E)).toFixed(3)} mm; overflow ${counters.overflow}, ${held ?? 0} steps held; state ${state}`);
  assert.ok(finite, 'finite');
  assert.ok(tailSpeed < 1e-2, `speed ${tailSpeed}`);
  assert.ok(loss <= 0.03, `volume loss ${loss}`);
  assert.ok(minJ > 0, `smallest J ${minJ}`);
  assert.ok(restingDepth <= restingBound, `lowest centre ${restingDepth} m below the box top over the last 0.5 s`);
  assert.ok(restingSpeed < 1e-2, `speed ${restingSpeed} over the last 0.5 s`);
  assert.equal(counters.overflow, 0, 'no contact overflow');
});

gpuTest('tet: TetElements disabled, enabled again and removed (World)', async (device) => {
  const centre: P = [0, 0.5, 0];
  const stretch = ([x, y, z]: P): P => [1.3 * x, y, z];
  const largestMove = (a: Float32Array, b: Float32Array) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
  const world = await world20(device);
  const body = cubeIn(world, centre, stretch);
  body.elements.setEnabled(false);
  assert.equal(body.elements.enabled, false);
  await world.read();
  let start = body.set.positions;
  await steps(world, HZ / 2);
  const disabled = largestMove(body.set.positions, start);
  body.elements.setEnabled(true);
  await steps(world, (3 * HZ) / 2);
  const recovered = Math.abs(volume(body.set.positions, body.tets) / body.restVolume - 1);
  // Removed: a second, stretched cube whose tets are removed after they were placed
  const other = cubeIn(world, [1, 0.5, 0], ([x, y, z]) => [1 + 1.3 * (x - 1), y, z]);
  await steps(world, 1);
  other.elements.remove();
  assert.equal(other.elements.holding, false);
  await world.read();
  start = other.set.velocities;
  await steps(world, HZ / 2);
  const removed = largestMove(other.set.velocities, start);
  const state = hash(body.set.positions, other.set.positions, other.set.velocities);
  world.destroy();
  console.log(`tet handles (World): disabled, moved ${disabled.toExponential(2)} m in 0.5 s; enabled again, volume off rest by ${(100 * recovered).toExponential(2)}% 1.5 s later; removed, velocity changed by ${removed.toExponential(2)} m/s in 0.5 s; state ${state}`);
  assert.ok(disabled <= 1e-6, `disabled: moved ${disabled}`);
  assert.ok(recovered <= 0.01, `enabled again: ${recovered}`);
  assert.ok(removed <= 1e-6, `removed: velocity changed by ${removed}`);
});

// The displacement-gradient form (slice 3) -----------------------------------------------------------

gpuTest('tet: a single tet at rest stays at rest under each position precision (World)', async (device) => {
  for (const precision of ['compensated', 'f32', 'displacement'] as const) {
    const world = await World.create({ device, maxBodies: 4, maxParticles: 256, dt: 1 / HZ, iterations: 20, gravity: [0, 0, 0], positionPrecision: precision });
    const body = soft(world, UNIT_TET, Uint32Array.of(0, 1, 2, 3), [0, 0.5, 0]);
    await world.read();
    const start = body.set.positions;
    await steps(world, 100);
    const now = body.set.positions;
    let moved = 0;
    for (let i = 0; i < now.length; i++) moved = Math.max(moved, Math.abs(now[i] - start[i]));
    const held = world.contactStorage.heldSteps;
    const state = hash(now, body.set.velocities);
    world.destroy();
    console.log(`tet rest (single tet, ${precision}): largest move over 100 steps ${moved.toExponential(2)} m (bound 1e-6 m); ${held ?? 0} steps held; state ${state}`);
    assert.ok(moved <= 1e-6, `${precision}: moved ${moved}`);
  }
});

gpuTest('tet: an inverted and a flattened single tet match the CPU reference over 10 steps', async (device) => {
  const cases: [string, number][] = [['inverted', -0.1], ['flattened', 0]];
  const states: string[] = [];
  for (const [name, z] of cases) {
    const ref = new Solver();
    ref.dt = 1 / HZ;
    ref.iterations = 10;
    ref.gravity = 0;
    const rest = [[0, 0, 0.5], [0.1, 0, 0.5], [0, 0.1, 0.5], [0, 0, 0.6]];
    const m = (RHO * (0.1 * 0.1 * 0.1)) / 6 / 4;
    const particles = rest.map((p) => new Particle(ref, m, RADIUS, Float64Array.from(p)));
    const tet = new TetElement(ref, particles[0], particles[1], particles[2], particles[3], MATERIAL);
    particles[3].positionLin[2] = 0.5 + z;
    const gpu = seeded(device, ref);
    let one = 0;
    let ten = 0;
    for (let s = 1; s <= 10; s++) {
      gpu.step();
      ref.step();
      const d = await particleDiff(gpu, ref);
      if (s === 1) one = d;
      ten = Math.max(ten, d);
    }
    states.push(parityStates[parityStates.length - 1]);
    gpu.destroy();
    console.log(`tet ${name} parity: pose ${one.toExponential(2)} m after one step (bound 1e-6 m), ≤ ${ten.toExponential(2)} m over 10 (bound 1e-5 m); J ${tet.volumeRatio().toFixed(5)} after 10 steps; state ${states.at(-1)}`);
    assert.ok(one <= 1e-6, `${name}: one step ${one}`);
    assert.ok(ten <= 1e-5, `${name}: over 10 steps ${ten}`);
  }
});

gpuTest('tet: `rest` gives the records their rest edges (World)', async (device) => {
  const world = await world20(device);
  const stretch = ([x, y, z]: P): P => [1.3 * x, y, z];
  const body = cubeIn(world, [0, 0.5, 0], stretch);
  await steps(world, 1);
  const joints = await world.solver.readJoints();
  const { positions } = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
  const restAt = Float32Array.from(positions, (v, i) => v + [0, 0.5, 0][i % 3]);
  // Where the particles were placed (before the step): the rest positions stretched, as f32
  const placed = Float32Array.from(restAt, (v, i) => (i % 3 === 0 ? 1.3 * v : v));
  let differsFromPlaced = 0;
  body.elements.slots.forEach((slot, e) => {
    const q = Array.from(body.tets.subarray(4 * e, 4 * e + 4));
    [J_TET_E1, J_TET_E2, J_TET_E3].forEach((word, l) => {
      for (let k = 0; k < 3; k++) {
        const expected = Math.fround(restAt[3 * q[l + 1] + k] - restAt[3 * q[0] + k]);
        const got = joints[slot * JOINT_FLOATS + word + k];
        assert.ok(Object.is(got, expected), `tet ${e} edge ${l + 1}[${k}]: ${got} in the record, ${expected} from the rest positions`);
        if (!Object.is(got, Math.fround(placed[3 * q[l + 1] + k] - placed[3 * q[0] + k]))) differsFromPlaced++;
      }
    });
  });
  world.destroy();
  console.log(`tet rest edges: ${body.elements.slots.length} records hold the rest positions' edges bit for bit; ${differsFromPlaced} of their ${9 * body.elements.slots.length} words differ from the placed positions' edges`);
  assert.ok(differsFromPlaced > 0, 'the cube is placed stretched, so some edges differ from rest');
});
