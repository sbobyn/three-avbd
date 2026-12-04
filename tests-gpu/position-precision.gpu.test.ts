// Position precision on the GPU (2026-12-04, GpuSolverOptions.positionPrecision, WorldOptions.positionPrecision,
// docs/FINDINGS.md "f32 position precision away from the origin"), against the same scene at the origin:
// - the bending cantilever of scripts/f32-origin.ts (the cloth worker's strip) at 1 m and 100 m: by default it
//   stalls short of its droop (−16% at 1 m, never moves at 100 m); with 'compensated' it droops as at 0 m;
// - a rigid case: a 2 m ball-joint pendulum at 1,000 m in a World keeps the period and amplitude it has at 0 m;
// - Rayleigh damping (D3-6) 4 km out (2026-12-04, STE-3700's follow-up): rayleigh-damping.gpu.test.ts's swinging sheet
//   (bending, so compensated by default) at β 0 and 10 ms, at the origin and offset (4,000, 4,000, 4,000) m, for 2 s:
//   its energy (hi + lo, relative to the offset) within 1e-5 J of the origin's at 1 and 2 s, and the damping's own
//   dissipation (β 0 less β 10 ms) within 5% of the origin's. Measured before the fix (dampStep reading hi alone):
//   4.40e-4 J against 7.32e-4 at 1 s (−40%).
// Bounds are stated before measuring and measured on the M4 Max only.

import assert from 'node:assert/strict';
import { B_INERTIAL_POS, B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import type { PositionPrecision } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import * as THREE from 'three/webgpu';
import type { Cloth } from '../src/lib/cloth.ts';
import { World } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

const S = 0.05;

/**
 * The strip of scripts/f32-origin.ts: 2 particles wide at 5 cm, 0.1 kg/m², hard distance elements on every
 * edge and bending k 1 N·m on every interior edge, the first two columns pinned, L 0.3 m, 100 iterations,
 * lifted by (d, d, d). Returns the tip droop after `seconds`.
 */
async function cantilever(device: GPUDevice, d: number, seconds: number, positionPrecision?: PositionPrecision | 'f32'): Promise<number> {
  const ref = new Solver();
  ref.iterations = 100;
  const n = Math.round(0.3 / S) + 2;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) grid.push([0, 1].map((j) => new Particle(ref, i < 2 ? 0 : (0.1 * S * S) / 2, S / 2, [i * S + d, j * S + d, d])));
  const tris: [Particle, Particle, Particle][] = [];
  for (let i = 0; i + 1 < n; i++) tris.push([grid[i][0], grid[i + 1][0], grid[i + 1][1]], [grid[i][0], grid[i + 1][1], grid[i][1]]);
  const ids = new Map(ref.bodies.map((b, i) => [b, i]));
  const edges = new Map<string, { a: Particle; b: Particle; opposite: Particle[] }>();
  for (const t of tris) {
    for (let e = 0; e < 3; e++) {
      const [a, b, o] = [t[e], t[(e + 1) % 3], t[(e + 2) % 3]];
      const key = [ids.get(a)!, ids.get(b)!].sort((x, y) => x - y).join(',');
      const edge = edges.get(key) ?? { a, b, opposite: [] };
      edge.opposite.push(o);
      edges.set(key, edge);
    }
  }
  const dist = (a: Particle, b: Particle) => Math.hypot(a.positionLin[0] - b.positionLin[0], a.positionLin[1] - b.positionLin[1], a.positionLin[2] - b.positionLin[2]);
  for (const { a, b } of edges.values()) if (a.mass > 0 || b.mass > 0) new DistanceConstraint(ref, a, b, [0, 0, 0], [0, 0, 0], Infinity, dist(a, b));
  for (const { a, b, opposite } of edges.values()) if (opposite.length === 2) new QuadraticBending(ref, a, b, opposite[0], opposite[1], 1);
  const tips = grid[n - 1].map((t) => ref.bodies.indexOf(t));
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(positionPrecision ? { positionPrecision } : {}) });
  try {
    for (let s = 0; s < 60 * seconds; s++) gpu.step();
    const p = await gpu.readParticles();
    // pos, plus with 'compensated' the part below its ulp (lo, kept in inertialPos between steps): pos alone
    // resolves 7.6 µm at 100 m, 1.2% of this droop
    const z = (i: number) => {
      const o = (gpu.gpuIndex(i) - gpu.particleBase) * BODY_FLOATS;
      return p[o + B_POS + 2] + (gpu.positionPrecision === 'compensated' ? p[o + B_INERTIAL_POS + 2] : 0);
    };
    return d - (z(tips[0]) + z(tips[1])) / 2;
  } finally {
    gpu.destroy();
  }
}

gpuTest('position precision: a stiff bending cantilever 1 m and 100 m from the origin droops as it does at 0 m', async (device) => {
  // Bound (stated before measuring): with 'compensated', the tip droop at 1 m and at 100 m within 1% of the
  // droop at 0 m (the 0 m droop is within 0.01% of the exact linear droop, 0.657 mm, in scripts/f32-origin.ts).
  // Plain f32 at 100 m, the regression this guards: under 10% of it (it does not move). (Until 2026-12-04 this was
  // the solver's default; bending now turns 'compensated' on unless 'f32' is given, lead decision.)
  const seconds = 10;
  const at0 = await cantilever(device, 0, seconds, 'compensated');
  const rows: string[] = [`0 m ${(1e3 * at0).toFixed(4)} mm`];
  for (const d of [1, 100]) {
    const droop = await cantilever(device, d, seconds, 'compensated');
    rows.push(`${d} m ${(1e3 * droop).toFixed(4)} mm (${((100 * droop) / at0 - 100).toFixed(2)}%)`);
    assert.ok(Math.abs(droop / at0 - 1) < 0.01, `compensated at ${d} m: ${droop} against ${at0} at 0 m`);
  }
  const stalled = await cantilever(device, 100, seconds, 'f32');
  rows.push(`'f32' at 100 m ${(1e3 * stalled).toFixed(4)} mm`);
  assert.ok(stalled < 0.1 * at0, `plain f32 at 100 m stalls: ${stalled}`);
  // Absent, the option is 'compensated' for a solver with bending elements
  const absent = await cantilever(device, 100, seconds);
  rows.push(`absent at 100 m ${(1e3 * absent).toFixed(4)} mm`);
  assert.ok(Math.abs(absent / at0 - 1) < 0.01, `absent at 100 m: ${absent} against ${at0}`);
  console.log(`position precision cantilever after ${seconds} s: ${rows.join(', ')}`);
});

/** A 0.2 m box 2 m below a world anchor at (d, d, d) on a ball joint, released at 5°: period (s) and amplitude kept over 20 s. */
async function pendulum(device: GPUDevice, d: number, positionPrecision?: 'compensated'): Promise<{ period: number; kept: number }> {
  const w = await World.create({ device, maxBodies: 8, ...(positionPrecision ? { positionPrecision } : {}) });
  try {
    const len = 2, a = (5 * Math.PI) / 180;
    const bob = w.addBox({ size: [0.2, 0.2, 0.2], position: [d + len * Math.sin(a), d - len * Math.cos(a), d] })!;
    w.addWorldJoint(bob, { anchorWorld: [d, d, d], anchorBody: [-len * Math.sin(a), len * Math.cos(a), 0] });
    const xs: number[] = [];
    for (let s = 0; s < 1200; s++) {
      w.step();
      await w.read();
      xs.push(bob.position[0] - d);
    }
    // Downward zero crossings (interpolated) give the period; the amplitude is the largest |x| over the first and last 3 s
    const cross: number[] = [];
    for (let s = 1; s < xs.length; s++) if (xs[s - 1] > 0 && xs[s] <= 0) cross.push(s - 1 + xs[s - 1] / (xs[s - 1] - xs[s]));
    const first = Math.max(...xs.slice(0, 180).map(Math.abs)), last = Math.max(...xs.slice(-180).map(Math.abs));
    return { period: (cross[cross.length - 1] - cross[0]) / (cross.length - 1) / 60, kept: last / first };
  } finally {
    w.destroy();
  }
}

gpuTest('position precision: a slow pendulum 1,000 m from the origin keeps its period and amplitude (World)', async (device) => {
  // Bound (stated before measuring): with 'compensated', period and amplitude kept at 1,000 m within 0.5% of
  // the 0 m run's. (By default the amplitude kept is 4.7% under it there, measured in scripts/f32-origin.ts.)
  const at0 = await pendulum(device, 0, 'compensated');
  const far = await pendulum(device, 1000, 'compensated');
  console.log(`position precision pendulum: 0 m period ${at0.period.toFixed(4)} s, kept ${at0.kept.toFixed(4)}; 1,000 m period ${far.period.toFixed(4)} s, kept ${far.kept.toFixed(4)}`);
  assert.ok(Math.abs(far.period / at0.period - 1) < 0.005, `period ${far.period} against ${at0.period}`);
  assert.ok(Math.abs(far.kept / at0.kept - 1) < 0.005, `amplitude kept ${far.kept} against ${at0.kept}`);
});

gpuTest('position precision: Body.position reads the full position (f64 hi + lo) when compensated', async (device) => {
  // Bound (stated before measuring): a body drifting at 1 mm/s without gravity, 1,000 m out (ulp 61 µm), reads
  // within 1 µm of its exact travel after 1 s when compensated; plain f32 reads a multiple of 61 µm away.
  const travel = async (positionPrecision: 'compensated' | 'f32') => {
    const w = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0], positionPrecision });
    try {
      const b = w.addBox({ size: [0.2, 0.2, 0.2], position: [1000, 0, 0], velocity: [1e-3, 0, 0] })!;
      for (let s = 0; s < 60; s++) w.step();
      await w.read();
      return b.position[0] - 1000;
    } finally {
      w.destroy();
    }
  };
  const full = await travel('compensated');
  const plain = await travel('f32');
  console.log(`position precision readback at 1,000 m after 1 s at 1 mm/s: compensated ${(1e6 * full).toFixed(3)} µm, f32 ${(1e6 * plain).toFixed(3)} µm`);
  assert.ok(Math.abs(full - 1e-3) < 1e-6, `compensated: ${full}`);
  assert.equal(Math.abs(plain / 2 ** -14 - Math.round(plain / 2 ** -14)) < 1e-9, true, `f32 reads a multiple of the ulp: ${plain}`);
});

/** ulp of x (an f32's spacing at x): the bound under which a lo is valid, as the shader's. */
const ulpOf = (x: number) => Math.max(2 ** Math.floor(Math.log2(Math.abs(x) || 2 ** -126)), 2 ** -63) * 2 ** -23;

/** The sheet's mechanical energy (J) from hi + lo positions less `off`: kinetic, gravity, its edges' and bending's. */
async function sheetEnergy(world: World, cloth: Cloth, off: number): Promise<number> {
  const rec = await world.solver.readParticles();
  const n = cloth.set.count;
  const x = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) {
    const o = (cloth.set.offset + i) * BODY_FLOATS;
    for (let c = 0; c < 3; c++) {
      const [hi, lo] = [rec[o + B_POS + c], rec[o + B_INERTIAL_POS + c]];
      x[3 * i + c] = hi + (Math.abs(lo) <= 2 * ulpOf(hi) ? lo : 0) - off;
    }
  }
  const v = cloth.set.velocities;
  const m = cloth.masses;
  const g = world.gravity;
  let e = 0;
  for (let i = 0; i < m.length; i++) e += 0.5 * m[i] * (v[3 * i] ** 2 + v[3 * i + 1] ** 2 + v[3 * i + 2] ** 2) - m[i] * (g[0] * x[3 * i] + g[1] * x[3 * i + 1] + g[2] * x[3 * i + 2]);
  for (const { constraints } of cloth.groups) {
    if (constraints.stiffness === 'hard') continue;
    constraints.ends.forEach(([a, b], k) => {
      if (!('set' in a) || !('set' in b)) return;
      const [p, q] = [3 * a.index, 3 * b.index];
      e += 0.5 * (constraints.stiffness as number) * (Math.hypot(x[p] - x[q], x[p + 1] - x[q + 1], x[p + 2] - x[q + 2]) - constraints.rest[k]) ** 2;
    });
  }
  for (const { bending } of cloth.bending) {
    for (let h = 0; h < bending.count; h++) {
      const q = bending.quads.subarray(4 * h, 4 * h + 4);
      const K = bending.K.subarray(4 * h, 4 * h + 4);
      let s2 = 0;
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let l = 0; l < 4; l++) sum += K[l] * (x[3 * q[l] + c] - x[3 * q[0] + c]);
        s2 += sum * sum;
      }
      e += 0.5 * bending.stiffness * bending.c[h] * s2;
    }
  }
  return e;
}

gpuTest('position precision: Rayleigh damping 4 km from the origin dissipates as it does at the origin', async (device) => {
  const D = 4000;
  /** Energy at 1 s and 2 s of the swinging sheet offset by (off, off, off) with damping β. */
  const run = async (off: number, beta: number) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 128, dt: 1 / 60, iterations: 320 });
    try {
      const matrix = new THREE.Matrix4().makeTranslation(off, 1 + off, off).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
      const cloth = world.addCloth(new THREE.PlaneGeometry(0.5, 0.5, 10, 10), { matrix, density: 0.1, stretch: 500, bending: 1e-3, pins: [110, 120], ...(beta > 0 ? { damping: beta } : {}) })!;
      const out: number[] = [];
      for (let step = 1; step <= 120; step++) {
        world.step();
        if (step % 60 === 0) {
          await world.read();
          out.push(await sheetEnergy(world, cloth, off));
        }
      }
      assert.equal(world.solver.positionPrecision, 'compensated');
      assert.equal(world.solver.dampingCode, beta > 0);
      return out;
    } finally {
      world.destroy();
    }
  };
  const [o0, o10, f0, f10] = [await run(0, 0), await run(0, 0.01), await run(D, 0), await run(D, 0.01)];
  for (const k of [0, 1]) {
    const [atOrigin, farOut] = [o0[k] - o10[k], f0[k] - f10[k]];
    console.log(`damped sheet at ${k + 1} s: origin ${o10[k].toFixed(6)} J (damping took ${atOrigin.toExponential(3)}), 4 km ${f10[k].toFixed(6)} J (${farOut.toExponential(3)})`);
    assert.ok(Math.abs(f10[k] - o10[k]) <= 1e-5 && Math.abs(f0[k] - o0[k]) <= 1e-5, `at ${k + 1} s: ${f10[k]} against ${o10[k]}, undamped ${f0[k]} against ${o0[k]}`);
    assert.ok(Math.abs(farOut - atOrigin) <= 0.05 * atOrigin, `damping's dissipation at ${k + 1} s: ${farOut} against ${atOrigin}`);
  }
});
