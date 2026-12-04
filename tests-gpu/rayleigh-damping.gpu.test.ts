// Opt-in Rayleigh damping on the GPU (STE-3653 D3-6, docs/CLOTH_DESIGN.md §1.4, §8.3 and the D3-6 row
// of §9), against the CPU reference's (../src/avbd3d/ref/forces.ts DistanceConstraint `damping`,
// ../src/avbd3d/ref/bending.ts QuadraticBending `damping`), near the origin (STE-3701 covers f32 far
// from it). Bounds were stated before measuring; measured values are printed. Where a first bound
// failed, what it was, what was measured and what changed are written beside it.
// - Parity: seeded single steps with fixed sequential colours (the method of bending.gpu.test.ts).
//   Damped bending on a sheet of hard edges: poses within 1e-6 m a step and 2e-6 over two (§8.2's
//   bound, which bending.gpu.test.ts meets). Damped soft edges (2e3 N/m, β 10 ms), its top corners
//   held by damped edges to world points: first stated at the same 1e-6; the first run differed by
//   1.4e-5 at frame 0, from zero-length edges to the world points (their direction at the anchor is
//   f32 noise, and the damping row stamps along it), and a diagnostic variant (pinned corners, no
//   bending) by 2.4e-6. The damping is not wrong there: one iteration differs by 2e-7 to 8e-7 m against
//   a damping effect of 1.7e-3 to 3.7e-2 m a step (f32 rounding through the stiffer system the damping
//   row makes from the first step). The anchors are now 5 cm off, and, decided before the rerun, it is
//   asserted at the distance elements' bounds (tests-gpu/distance.gpu.test.ts,
//   strain-limit.gpu.test.ts): 1e-5 a step, 2e-5 over two. Measured after: 1.9e-7; 3.3e-7 once the
//   damping force joined the distance row's geometric stiffness (a later fix, docs/CLOTH_DESIGN.md
//   "D3-6 progress note"; the other two tests moved by under 1e-4 J and 2e-4 in ζ with it).
// - Energy (§8.3): a sheet released horizontal from two corners (World, addCloth with soft stretch,
//   bending and damping β of 0, 2 and 10 ms, 60 Hz, 3 s). First stated at 20 iterations: the energy
//   (kinetic, gravity, stretch and bending) never rising more than 1e-6 J a step. It rose 2.1e-2 J
//   at β = 0 (so not the damping's doing): unconverged Gauss–Seidel. Measured: 6.3e-4 J at 80
//   iterations, none at 320; hard edges at 20 iterations ended above their start (0.29 J from
//   0.245 J). Restated at 320 iterations (converged) after that diagnosis, which had already seen
//   β 0 and 10 ms there (no rise; 0.1909 and 0.1906 J at 3 s): no rise over 1e-6 J a step for each β,
//   and the energy at 3 s lower the larger β. The margin is small: this swing is mostly a rigid
//   motion, which stiffness-proportional damping leaves alone (docs/FINDINGS.md).
// - Damping ratio of a sheet's first mode against β: a 6 × 9 sheet at 5 cm hanging from its top row
//   (World particles and distance constraints of 30 N/m on rows, columns and diagonals; 240 Hz, 60
//   iterations, no gravity), started moving in its first in-plane mode's shape (inverse iteration on
//   its linear stiffness and mass) at 1 mm, and ζ from the decay of that mode's coordinate φᵀM(x − x₀).
//   Backward Euler damps the mode itself (ζ0), so the added ζ(β) − ζ(0) is compared with backward
//   Euler's prediction for the mode's ω (tests/rayleigh-damping-ref.test.ts's formula): within 15% for
//   each β, and increasing with β; the continuous βω/2 is printed beside it. That bound was stated
//   before the first try, and kept. The first two tries read the bottom row's mean height instead:
//   released under gravity it moved in two modes at once (a stretch mode gone in four swings, and a
//   slower gravity-restored sway that stiffness-proportional damping barely touches): added ζ 0.060
//   against 0.017; started in the continuous stretch mode's shape without gravity, still a mixture:
//   0.021 against 0.014, and negative over later swings. Neither is a modal coordinate.
// - Gate time (2026-12-04, STE-3653): the energy test's three sheets now share one World (same numbers to
//   five figures: converged at 320 iterations) and the mode test stops at 240 steps, once its six
//   turning points are in. The mode test keeps one World a β: sheets sharing a World were tried and
//   read more damping the later they were added (ζ 0.0459, 0.051 and 0.058 for the first, second and
//   third of three undamped sheets; 0.0459 alone): at 60 iterations the solve is unconverged, so the ratio
//   depends on the solve's order, which other sets change.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import type { Cloth } from '../src/lib/cloth.ts';
import { World } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

/**
 * A reference sheet n × n at 5 cm, 0.1 kg/m², in the x–z plane (z up), with bending. `soft`: soft
 * damped edges (2e3 N/m), its top corners held by damped edges to world points 5 cm above them; else
 * hard edges and pinned top corners. The bending is damped as well.
 */
function dampedSheet(n: number, beta: number, soft: boolean) {
  const ref = new Solver();
  ref.iterations = 10;
  const s = 0.05;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) {
    grid.push([]);
    // A slight bow out of the plane so bending acts from the first step
    for (let j = 0; j < n; j++) grid[i].push(new Particle(ref, !soft && j === 0 && (i === 0 || i === n - 1) ? 0 : 0.1 * s * s, s / 2, [i * s, 0.002 * Math.sin((Math.PI * i) / (n - 1)) * j, 1 - j * s]));
  }
  const tris: [Particle, Particle, Particle][] = [];
  for (let i = 0; i + 1 < n; i++) {
    for (let j = 0; j + 1 < n; j++) {
      tris.push([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1]]);
      tris.push([grid[i][j], grid[i + 1][j + 1], grid[i][j + 1]]);
    }
  }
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
  for (const { a, b } of edges.values()) new DistanceConstraint(ref, a, b, [0, 0, 0], [0, 0, 0], soft ? 2e3 : Infinity).damping = beta;
  for (const { a, b, opposite } of edges.values()) if (opposite.length === 2) new QuadraticBending(ref, a, b, opposite[0], opposite[1], 1e-3).damping = beta;
  if (soft) for (const c of [grid[0][0], grid[n - 1][0]]) new DistanceConstraint(ref, null, c, [c.positionLin[0], c.positionLin[1], c.positionLin[2] + s], [0, 0, 0], 2e3, s).damping = beta;
  return ref;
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

async function particleDiff(gpu: GpuSolver3D, ref: Solver): Promise<number> {
  const particles = await gpu.readParticles();
  let d = 0;
  ref.bodies.forEach((b, i) => {
    const o = (gpu.gpuIndex(i) - gpu.particleBase) * BODY_FLOATS + B_POS;
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(particles[o + k] - b.positionLin[k]));
  });
  return d;
}

gpuTest('damping: seeded single steps of a damped sheet match the CPU reference', async (device) => {
  const beta = 0.01;
  for (const [name, soft, bound] of [['damped bending, hard edges', false, 1e-6], ['damped soft edges and bending', true, 1e-5]] as const) {
    const ref = dampedSheet(8, beta, soft);
    const plain = dampedSheet(8, 0, soft);
    let frame = 0;
    let worst = 0;
    for (const at of [0, 3, 15, 45]) {
      while (frame < at) {
        ref.step();
        plain.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      assert.ok(gpu.dampingCode && gpu.bendingCode, 'the damping variant from the reference');
      let pose = 0;
      for (let s = 0; s < 2; s++) {
        gpu.step();
        ref.step();
        plain.step();
        frame++;
        pose = Math.max(pose, await particleDiff(gpu, ref));
        if (s === 0) assert.ok(pose < bound, `${name}, frame ${at}: single-step pose diff ${pose}`);
      }
      assert.ok(pose < 2 * bound, `${name}, frame ${at}: two-step pose diff ${pose}`);
      worst = Math.max(worst, pose);
      gpu.destroy();
    }
    // Damping changed the reference's motion
    let moved = 0;
    ref.bodies.forEach((b, i) => { for (let k = 0; k < 3; k++) moved = Math.max(moved, Math.abs(b.positionLin[k] - plain.bodies[i].positionLin[k])); });
    assert.ok(moved > 1e-4, `${name}: damping changes the motion (${moved} m)`);
    console.log(`damping parity, ${name}, β ${beta * 1e3} ms: pose ≤ ${worst.toExponential(2)} m over two steps (bound ${bound * 2}); ${(1e3 * moved).toFixed(2)} mm from the undamped reference at frame ${frame}`);
  }
});

/** Mechanical energy of a cloth (J): kinetic, gravity (world.gravity), its finite edges' and its bending elements'. */
function energy(world: World, cloth: Cloth): number {
  const x = cloth.set.positions;
  const v = cloth.set.velocities;
  const m = cloth.masses;
  const g = world.gravity;
  let e = 0;
  for (let i = 0; i < m.length; i++) {
    e += 0.5 * m[i] * (v[3 * i] ** 2 + v[3 * i + 1] ** 2 + v[3 * i + 2] ** 2);
    e -= m[i] * (g[0] * x[3 * i] + g[1] * x[3 * i + 1] + g[2] * x[3 * i + 2]);
  }
  for (const { constraints } of cloth.groups) {
    if (constraints.stiffness === 'hard') continue;
    constraints.ends.forEach(([a, b], k) => {
      if (!('set' in a) || !('set' in b)) return;
      const [p, q] = [3 * a.index, 3 * b.index];
      const l = Math.hypot(x[p] - x[q], x[p + 1] - x[q + 1], x[p + 2] - x[q + 2]);
      e += 0.5 * (constraints.stiffness as number) * (l - constraints.rest[k]) ** 2;
    });
  }
  for (const { bending } of cloth.bending) {
    for (let h = 0; h < bending.count; h++) {
      const q = bending.quads.subarray(4 * h, 4 * h + 4);
      const K = bending.K.subarray(4 * h, 4 * h + 4);
      let s2 = 0;
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let l = 0; l < 4; l++) s += K[l] * (x[3 * q[l] + c] - x[3 * q[0] + c]);
        s2 += s * s;
      }
      e += 0.5 * bending.stiffness * bending.c[h] * s2;
    }
  }
  return e;
}

gpuTest('damping: a swinging sheet never gains energy, and loses more the larger β', async (device) => {
  // The three sheets (β 0, 2 and 10 ms) swing side by side in one World, 1 m apart: nothing joins or
  // collides between them, so each moves as it did alone (until 2026-12-04 each had a World of its own;
  // one World runs the 320 iterations once for all three). The β-0 sheet runs in the damping variant
  // with β 0 in its records, which adds exact zeros (the default modules' arithmetic).
  const betas = [0, 0.002, 0.01];
  const world = await World.create({ device, maxBodies: 1, maxParticles: 3 * 128, dt: 1 / 60, iterations: 320 });
  try {
    // 0.5 m squares, 11 × 11, horizontal at 1 m (the plane rotated into x–z), the two corners of each at -z pinned
    const cloths = betas.map((beta, k) => {
      const g = new THREE.PlaneGeometry(0.5, 0.5, 10, 10);
      const matrix = new THREE.Matrix4().makeTranslation(k - 1, 1, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
      const cloth = world.addCloth(g, { matrix, density: 0.1, stretch: 500, bending: 1e-3, pins: [110, 120], ...(beta > 0 ? { damping: beta } : {}) })!;
      // The damping variant is compiled from the first damped cloth, not before (each World of its own checked this until 2026-12-04)
      assert.equal(world.solver.dampingCode, betas.slice(0, k + 1).some((b) => b > 0));
      return cloth;
    });
    await world.read();
    const start = cloths.map((cloth) => energy(world, cloth));
    const previous = [...start];
    const rise = betas.map(() => -Infinity);
    for (let step = 0; step < 180; step++) {
      world.step();
      await world.read();
      cloths.forEach((cloth, k) => {
        const e = energy(world, cloth);
        rise[k] = Math.max(rise[k], e - previous[k]);
        previous[k] = e;
      });
    }
    assert.equal(world.error, null);
    assert.ok(world.solver.dampingCode);
    betas.forEach((beta, k) => {
      console.log(`swinging sheet, β ${beta * 1e3} ms: energy ${start[k].toFixed(5)} J → ${previous[k].toFixed(5)} J at 3 s; largest rise in a step ${rise[k].toExponential(2)} J`);
      assert.ok(rise[k] <= 1e-6, `β ${beta}: energy rose ${rise[k]} J in a step`);
    });
    assert.ok(previous[0] > previous[1] && previous[1] > previous[2], `energy at 3 s falls with β: ${previous.join(', ')}`);
  } finally {
    world.destroy();
  }
});

/** Backward Euler's damping ratio for ẍ = −ω² x − βω² ẋ at step h (tests/rayleigh-damping-ref.test.ts's eulerZeta with m = 1). */
function eulerZeta(omega: number, beta: number, h: number): number {
  const k = omega * omega;
  const D = 1 / h + beta * k + k * h;
  const a = 1 - (h * k) / D, b = 1 / D, c = -k / D, d = 1 / (h * D);
  const tr = a + d, det = a * d - b * c;
  const re = tr / 2, im = Math.sqrt(4 * det - tr * tr) / 2;
  const s = { re: Math.log(Math.hypot(re, im)) / h, im: Math.atan2(im, re) / h };
  return -s.re / Math.hypot(s.re, s.im);
}

/**
 * The first mode of a sheet nx × ny at `spacing` in the x–y plane, its top row (j = 0) pinned, edges
 * of stiffness k along rows, columns and each quad's (i, j)–(i+1, j+1) diagonal, mass m a free
 * particle: inverse iteration on the in-plane linear stiffness K and mass M (both 2 per free
 * particle). Returns ω (rad/s) and the mode, M-normalized, as x, y per particle (0 on the pinned row).
 */
function firstMode(nx: number, ny: number, spacing: number, k: number, m: number, pairs: number[]) {
  const dof = (v: number) => (v < nx ? -1 : 2 * (v - nx));
  const N = 2 * nx * (ny - 1);
  const K = Array.from({ length: N }, () => new Float64Array(N));
  const at = (v: number) => [(v % nx) * spacing, -Math.floor(v / nx) * spacing];
  for (let e = 0; e < pairs.length; e += 2) {
    const [a, b] = [pairs[e], pairs[e + 1]];
    const [pa, pb] = [at(a), at(b)];
    const l = Math.hypot(pa[0] - pb[0], pa[1] - pb[1]);
    const n = [(pa[0] - pb[0]) / l, (pa[1] - pb[1]) / l];
    for (const [u, su] of [[a, 1], [b, -1]] as const) {
      for (const [w, sw] of [[a, 1], [b, -1]] as const) {
        if (dof(u) < 0 || dof(w) < 0) continue;
        for (let r = 0; r < 2; r++) for (let c = 0; c < 2; c++) K[dof(u) + r][dof(w) + c] += su * sw * k * n[r] * n[c];
      }
    }
  }
  // Cholesky of K (SPD: the pinned row holds the lattice), then x ← K⁻¹ M x
  const L = Array.from({ length: N }, () => new Float64Array(N));
  for (let r = 0; r < N; r++) {
    for (let c = 0; c <= r; c++) {
      let sum = K[r][c];
      for (let q = 0; q < c; q++) sum -= L[r][q] * L[c][q];
      L[r][c] = r === c ? Math.sqrt(sum) : sum / L[c][c];
    }
  }
  const solve = (b: Float64Array) => {
    const y = new Float64Array(N);
    for (let r = 0; r < N; r++) {
      let sum = b[r];
      for (let q = 0; q < r; q++) sum -= L[r][q] * y[q];
      y[r] = sum / L[r][r];
    }
    for (let r = N - 1; r >= 0; r--) {
      let sum = y[r];
      for (let q = r + 1; q < N; q++) sum -= L[q][r] * y[q];
      y[r] = sum / L[r][r];
    }
    return y;
  };
  let x = Float64Array.from({ length: N }, (_, r) => (r % 2 ? 1 : 0.1) * (1 + r / N));
  for (let it = 0; it < 2000; it++) {
    x = solve(x.map((v) => m * v));
    const norm = Math.sqrt(x.reduce((sum, v) => sum + m * v * v, 0));
    x = x.map((v) => v / norm);
  }
  let xKx = 0;
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) xKx += x[r] * K[r][c] * x[c];
  const mode = new Float64Array(2 * nx * ny);
  mode.set(x, 2 * nx);
  return { omega: Math.sqrt(xKx), mode };
}

gpuTest("damping: the damping ratio of a sheet's first mode follows β as backward Euler predicts", async (device) => {
  const h = 1 / 240;
  // Long enough for the six turning points `ratio` reads (about 0.9 s at ω 21.3; it asserts it found
  // them); 360 steps until 2026-12-04, whose last 120 were not read
  const steps = 240;
  const [nx, ny, spacing, k] = [6, 9, 0.05, 30];
  const m = 0.1 * spacing * spacing;
  const pairs: number[] = [];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const v = i + nx * j;
      if (i + 1 < nx) pairs.push(v, v + 1);
      if (j + 1 < ny) pairs.push(v, v + nx);
      if (i + 1 < nx && j + 1 < ny) pairs.push(v, v + nx + 1);
    }
  }
  const { omega, mode } = firstMode(nx, ny, spacing, k, m, pairs);
  const peak = Math.max(...mode.map(Math.abs));
  /** The modal coordinate q = φᵀ M (x − x_rest) every step after a start in the mode's shape (1 mm at its largest). */
  const run = async (beta: number) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 128, dt: h, iterations: 60, gravity: [0, 0, 0] });
    try {
      const rest: number[] = [];
      const velocities: number[] = [];
      for (let v = 0; v < nx * ny; v++) {
        rest.push((v % nx) * spacing, 1 - Math.floor(v / nx) * spacing, 0);
        velocities.push((omega * 1e-3 * mode[2 * v]) / peak, (omega * 1e-3 * mode[2 * v + 1]) / peak, 0);
      }
      const set = world.addParticles({ positions: rest, velocities, masses: Array.from({ length: nx * ny }, (_, v) => (v < nx ? 0 : m)), radius: 0.005 })!;
      world.addDistanceConstraints(set, pairs, { stiffness: k, ...(beta > 0 ? { damping: beta } : {}) });
      const q: number[] = [];
      for (let s = 0; s < steps; s++) {
        world.step();
        await world.read();
        let sum = 0;
        for (let v = nx; v < nx * ny; v++) sum += m * (mode[2 * v] * (set.positions[3 * v] - rest[3 * v]) + mode[2 * v + 1] * (set.positions[3 * v + 1] - rest[3 * v + 1]));
        q.push(sum);
      }
      assert.equal(world.error, null);
      return q;
    } finally {
      world.destroy();
    }
  };
  /** ζ from the decay of q's first `n` swings (parabola-refined turning points, each swing π of the damped phase after the last). */
  const ratio = (q: number[], n = 5) => {
    const turns: number[] = [];
    for (let s = 1; s + 1 < q.length && turns.length < n + 1; s++) {
      if ((q[s] - q[s - 1]) * (q[s + 1] - q[s]) < 0) {
        const den = q[s - 1] - 2 * q[s] + q[s + 1];
        const off = den === 0 ? 0 : (0.5 * (q[s - 1] - q[s + 1])) / den;
        turns.push(q[s] - 0.25 * (q[s - 1] - q[s + 1]) * off);
      }
    }
    assert.ok(turns.length === n + 1, `${turns.length} turning points`);
    const swings = turns.slice(1).map((y, i) => Math.abs(y - turns[i]));
    const r = Math.log(swings[0] / swings[n - 1]) / ((n - 1) * Math.PI);
    return r / Math.sqrt(1 + r * r);
  };
  const z0 = ratio(await run(0));
  const e0 = eulerZeta(omega, 0, h);
  console.log(`sheet's first mode (6 × 9 at 5 cm, 30 N/m, inverse iteration): ω ${omega.toFixed(1)} rad/s, ωh ${(omega * h).toFixed(3)} at 240 Hz; ζ(0) ${z0.toFixed(4)} measured, ${e0.toFixed(4)} backward Euler`);
  let last = 0;
  for (const beta of [0.0005, 0.001, 0.002]) {
    const zeta = ratio(await run(beta));
    const added = zeta - z0;
    const predicted = eulerZeta(omega, beta, h) - e0;
    console.log(`  β ${beta * 1e3} ms: ζ ${zeta.toFixed(4)}, added ${added.toFixed(4)} (backward Euler ${predicted.toFixed(4)}, continuous βω/2 ${((beta * omega) / 2).toFixed(4)})`);
    assert.ok(Math.abs(added - predicted) <= 0.15 * predicted, `β ${beta}: added ζ ${added} against ${predicted}`);
    assert.ok(added > last, `added ζ grows with β (${added} after ${last})`);
    last = added;
  }
});
