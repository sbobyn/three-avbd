// Calibrate this library's cloth (edge springs, N/m, and Bergou quadratic bending, N·m) to NeDO-Web-Sim's cotton
// (a membrane with triKe 10 and triKa 20 N/m, and dihedral bending edgeKe 3e-4 N; types.ts ClothPresets.cotton at
// v0.3.0, https://github.com/scottstts/NeDO-Web-Sim, Apache-2.0) on their mesh at the 10K cloth's 12 mm spacing
// (STE-3774). CPU only, analytic: their energies are evaluated here from the formulas in their docs/design.md §3.1 and
// src/core/cpu/energyRef.ts (read, not run); ours are this library's (the spring energy ½k(|d| − L0)² of a finite
// distance constraint, and QuadraticBending.weights from src/avbd3d/ref/bending.ts).
//
//   stretch  A strip of their grid (0.24 × 0.12 m, 20 × 10 cells) pulled along x by a line load σ (N/m) on its right
//            edge, its left edge held in x only (uniaxial stress), solved to static equilibrium (L-BFGS) under their
//            membrane and under our springs. The fitted k gives our strip the strain theirs has at σ, measured over
//            the middle third. Reported: k at σ = SIGMA (the 10K cloth's mean top-edge load, ρgH = 2.35 N/m) and at
//            other loads, the lateral contraction of both (their membrane's ν is 0.5 for small strain, a spring net's
//            1/3: no k matches both), and the shear and area moduli of the two at that k (small-strain theory).
//   bend     A patch of their grid (0.24 m, 20 × 20 cells) bent isometrically into a cylinder of curvature κ about
//            axes at 0°, 45°, 90° and 135°; the bending energy of the interior hinges under their dihedral energy
//            (½·edgeKe·L0·θ²) and under ours at k = 1. The fitted k is the mean of their ratio over the four axes;
//            the spread across axes is the residual anisotropy.
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-web-sim-cloth-calibrate.ts [--json <file>]
import { writeFileSync } from 'node:fs';
import { clothGrid } from '../examples/nedo-web-sim-meshes.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { buildClothTopology } from '../src/lib/cloth-topology.ts';

/** Cotton (their ClothPresets.cotton) and the 10K cloth's spacing and size. */
export const COTTON = { density: 0.2, triKe: 10, triKa: 20, edgeKe: 3e-4 } as const;
const SPACING = 0.012;
const HEIGHT_10K = 1.2;
/** The 10K cloth's mean line load on its top edge (N/m): the weight of a 1.2 m column of cotton. */
export const SIGMA = COTTON.density * 9.81 * HEIGHT_10K;

const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args[jsonAt + 1] : null;

// ---- their membrane (docs/design.md §3.1): per triangle, F = [x_j − x_i, x_k − x_i] Dm⁻¹ = [f0, f1], J = |f0 × f1|,
// Ψ = ½μ(|f0|² + |f1|² − 2J) + ½B(J − 1)², μ = triKe, B = triKa + triKe, energy A0·Ψ (no strip here nears J = 0)
interface Tri { i: number; j: number; k: number; inv: [number, number, number, number]; area: number }
function restTriangles(p: ArrayLike<number>, f: ArrayLike<number>): Tri[] {
  const out: Tri[] = [];
  for (let t = 0; t < f.length; t += 3) {
    const [i, j, k] = [f[t], f[t + 1], f[t + 2]];
    const e1 = [0, 1, 2].map((c) => p[3 * j + c] - p[3 * i + c]);
    const e2 = [0, 1, 2].map((c) => p[3 * k + c] - p[3 * i + c]);
    // Their local basis: b0 along e1, b1 = n × b0
    const l1 = Math.hypot(...e1);
    const b0 = e1.map((v) => v / l1);
    const cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const ln = Math.hypot(...cr);
    const nn = cr.map((v) => v / ln);
    const b1 = [nn[1] * b0[2] - nn[2] * b0[1], nn[2] * b0[0] - nn[0] * b0[2], nn[0] * b0[1] - nn[1] * b0[0]];
    const [a0, a1, c0, c1] = [l1, 0, e2[0] * b0[0] + e2[1] * b0[1] + e2[2] * b0[2], e2[0] * b1[0] + e2[1] * b1[1] + e2[2] * b1[2]];
    // Dm = [[a0, c0], [a1, c1]] (columns: the two edges in the basis); its inverse
    const det = a0 * c1 - c0 * a1;
    out.push({ i, j, k, inv: [c1 / det, -c0 / det, -a1 / det, a0 / det], area: 0.5 * ln });
  }
  return out;
}
function membrane(tris: Tri[], x: Float64Array, grad: Float64Array | null, mu: number, bulk: number): number {
  let energy = 0;
  for (const { i, j, k, inv, area } of tris) {
    const [d00, d01, d10, d11] = inv;
    const a = [0, 1, 2].map((c) => x[3 * j + c] - x[3 * i + c]);
    const b = [0, 1, 2].map((c) => x[3 * k + c] - x[3 * i + c]);
    const f0 = [0, 1, 2].map((c) => a[c] * d00 + b[c] * d10);
    const f1 = [0, 1, 2].map((c) => a[c] * d01 + b[c] * d11);
    const cr = [f0[1] * f1[2] - f0[2] * f1[1], f0[2] * f1[0] - f0[0] * f1[2], f0[0] * f1[1] - f0[1] * f1[0]];
    const J = Math.hypot(...cr);
    const inv2 = f0.reduce((s, v) => s + v * v, 0) + f1.reduce((s, v) => s + v * v, 0);
    energy += area * (0.5 * mu * (inv2 - 2 * J) + 0.5 * bulk * (J - 1) ** 2);
    if (!grad) continue;
    const n = cr.map((v) => v / J);
    const s = bulk * (J - 1) - mu;
    // ∂J/∂f0 = f1 × n, ∂J/∂f1 = n × f0
    const P0 = [0, 1, 2].map((c) => mu * f0[c] + s * [f1[1] * n[2] - f1[2] * n[1], f1[2] * n[0] - f1[0] * n[2], f1[0] * n[1] - f1[1] * n[0]][c]);
    const P1 = [0, 1, 2].map((c) => mu * f1[c] + s * [n[1] * f0[2] - n[2] * f0[1], n[2] * f0[0] - n[0] * f0[2], n[0] * f0[1] - n[1] * f0[0]][c]);
    for (let c = 0; c < 3; c++) {
      const ga = area * (P0[c] * d00 + P1[c] * d01), gb = area * (P0[c] * d10 + P1[c] * d11);
      grad[3 * j + c] += ga; grad[3 * k + c] += gb; grad[3 * i + c] -= ga + gb;
    }
  }
  return energy;
}

// ---- our springs: ½k(|x_a − x_b| − L0)² on every triangle edge
function springs(edges: Uint32Array, rest: Float64Array, x: Float64Array, grad: Float64Array | null, k: number): number {
  let energy = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e], b = edges[e + 1];
    const d = [0, 1, 2].map((c) => x[3 * a + c] - x[3 * b + c]);
    const len = Math.hypot(...d);
    const stretch = len - rest[e / 2];
    energy += 0.5 * k * stretch * stretch;
    if (!grad) continue;
    for (let c = 0; c < 3; c++) { const g = (k * stretch * d[c]) / len; grad[3 * a + c] += g; grad[3 * b + c] -= g; }
  }
  return energy;
}

/** Largest gradient component of each solve (N), to show it converged. */
export const residuals: number[] = [];

/**
 * Minimise f over the free coordinates (mask 1) by Newton's method from x0: the Hessian by central differences of the
 * analytic gradient (a few hundred coordinates: dense), each step halved until the gradient shrinks; stops when the
 * largest gradient component is under `tolerance` or stops shrinking.
 */
function minimise(f: (x: Float64Array, g: Float64Array) => number, x0: Float64Array, free: Uint8Array, tolerance: number): Float64Array {
  const idx: number[] = [];
  for (let q = 0; q < free.length; q++) if (free[q]) idx.push(q);
  const n = idx.length;
  const x = Float64Array.from(x0);
  const grad = (at: Float64Array) => { const g = new Float64Array(at.length); f(at, g); return Float64Array.from(idx, (q) => g[q]); };
  const norm = (g: Float64Array) => g.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  let g = grad(x), gn = norm(g);
  for (let it = 0; it < 100 && gn >= tolerance; it++) {
    const h = 1e-7, H = new Float64Array(n * n);
    for (let c = 0; c < n; c++) {
      const q = idx[c], keep = x[q];
      x[q] = keep + h; const gp = grad(x);
      x[q] = keep - h; const gm = grad(x);
      x[q] = keep;
      for (let r = 0; r < n; r++) H[r * n + c] = (gp[r] - gm[r]) / (2 * h);
    }
    for (let r = 0; r < n; r++) for (let c = r + 1; c < n; c++) { const v = 0.5 * (H[r * n + c] + H[c * n + r]); H[r * n + c] = H[c * n + r] = v; }
    const d = solve(H, Float64Array.from(g, (v) => -v), n);
    let step = 1, accepted = false;
    for (let ls = 0; ls < 30; ls++) {
      const trial = Float64Array.from(x);
      for (let r = 0; r < n; r++) trial[idx[r]] += step * d[r];
      const gt = grad(trial), nt = norm(gt);
      if (nt < gn) { x.set(trial); g = gt; gn = nt; accepted = true; break; }
      step *= 0.5;
    }
    if (!accepted) break;
  }
  residuals.push(gn);
  return x;
}
/** Solve A y = b (dense, n × n, Gaussian elimination with partial pivoting; A is overwritten). */
function solve(A: Float64Array, b: Float64Array, n: number): Float64Array {
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r * n + c]) > Math.abs(A[p * n + c])) p = r;
    if (p !== c) { for (let k = 0; k < n; k++) { const t = A[c * n + k]; A[c * n + k] = A[p * n + k]; A[p * n + k] = t; } const t = b[c]; b[c] = b[p]; b[p] = t; }
    const pivot = A[c * n + c];
    for (let r = c + 1; r < n; r++) {
      const m = A[r * n + c] / pivot;
      if (m === 0) continue;
      for (let k = c; k < n; k++) A[r * n + k] -= m * A[c * n + k];
      b[r] -= m * b[c];
    }
  }
  const y = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < n; k++) s -= A[r * n + k] * y[k]; y[r] = s / A[r * n + r]; }
  return y;
}
function dot(a: ArrayLike<number>, b: ArrayLike<number>): number { let s = 0; for (let q = 0; q < a.length; q++) s += a[q] * b[q]; return s; }

// ---- the strip
const STRIP = { width: 0.24, height: 0.12, segmentsX: 20, segmentsY: 10 } as const;
const strip = clothGrid({ ...STRIP, center: [0, 0, 0] });
const stripRest = Float64Array.from(strip.positions);
const stripTopology = buildClothTopology(stripRest, strip.triangles, { weld: 0 });
const stripEdges = stripTopology.edges;
const stripEdgeRest = Float64Array.from({ length: stripEdges.length / 2 }, (_, e) => {
  const a = stripEdges[2 * e], b = stripEdges[2 * e + 1];
  return Math.hypot(stripRest[3 * a] - stripRest[3 * b], stripRest[3 * a + 1] - stripRest[3 * b + 1], stripRest[3 * a + 2] - stripRest[3 * b + 2]);
});
const stripTris = restTriangles(stripRest, strip.triangles);
const NX = STRIP.segmentsX + 1, NY = STRIP.segmentsY + 1;
const vid = (i: number, j: number) => j * NX + i;
/** Free coordinates: everything in x and z but the left column's x and the left-middle vertex's z; y never. */
const stripFree = new Uint8Array(stripRest.length);
for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
  const v = vid(i, j);
  stripFree[3 * v] = i === 0 ? 0 : 1;
  stripFree[3 * v + 2] = i === 0 && j === (NY - 1) / 2 ? 0 : 1;
}
/** The line load σ on the right edge, as nodal forces (half at the corners). */
function load(sigma: number): Float64Array {
  const f = new Float64Array(stripRest.length);
  const h = STRIP.height / STRIP.segmentsY;
  for (let j = 0; j < NY; j++) f[3 * vid(NX - 1, j)] = sigma * h * (j === 0 || j === NY - 1 ? 0.5 : 1);
  return f;
}
/** The strip's x strain over its middle third and its contraction across its middle column. */
function measure(x: Float64Array) {
  const [c0, c1] = [Math.round(STRIP.segmentsX / 3), Math.round((2 * STRIP.segmentsX) / 3)];
  let span = 0;
  for (let j = 0; j < NY; j++) span += x[3 * vid(c1, j)] - x[3 * vid(c0, j)];
  const restSpan = stripRest[3 * vid(c1, 0)] - stripRest[3 * vid(c0, 0)];
  const mid = STRIP.segmentsX / 2;
  const across = x[3 * vid(mid, NY - 1) + 2] - x[3 * vid(mid, 0) + 2];
  return { strain: span / NY / restSpan - 1, lateral: across / STRIP.height - 1 };
}
function solveTheirs(sigma: number) {
  const f = load(sigma);
  const x = minimise((x, g) => membrane(stripTris, x, g, COTTON.triKe, COTTON.triKa + COTTON.triKe) - external(f, x, g), stripRest, stripFree, 1e-10 * sigma * SPACING);
  return measure(x);
}
function solveOurs(sigma: number, k: number) {
  const f = load(sigma);
  const x = minimise((x, g) => springs(stripEdges, stripEdgeRest, x, g, k) - external(f, x, g), stripRest, stripFree, 1e-10 * sigma * SPACING);
  return measure(x);
}
/** The external work f·x (its gradient −f added to g). */
function external(f: Float64Array, x: Float64Array, g: Float64Array): number {
  for (let q = 0; q < f.length; q++) g[q] -= f[q];
  return dot(f, x);
}
/** k (N/m) for which our strip's strain at σ equals theirs: strain is about σ/(4k/3), so k ← k·ε(k)/ε_theirs to 1e-6. */
function fitStretch(sigma: number) {
  const target = solveTheirs(sigma);
  let k = (3 * sigma) / (4 * target.strain);
  for (let it = 0; it < 30; it++) {
    const next = (k * solveOurs(sigma, k).strain) / target.strain;
    const done = Math.abs(next / k - 1) < 1e-6;
    k = next;
    if (done) break;
  }
  return { sigma, k, theirs: target, ours: solveOurs(sigma, k) };
}

// ---- bending: interior hinges of a patch, bent into a cylinder
const PATCH = { width: 0.24, height: 0.24, segmentsX: 20, segmentsY: 20 } as const;
const patch = clothGrid({ ...PATCH, center: [0, 0, 0] });
const patchRest = Float64Array.from(patch.positions);
const patchTopology = buildClothTopology(patchRest, patch.triangles, { weld: 0 });
const hinges = patchTopology.hinges;
const interior: number[] = [];
for (let h = 0; h < hinges.length; h += 4) {
  const a = hinges[h], b = hinges[h + 1];
  const mx = (patchRest[3 * a] + patchRest[3 * b]) / 2, mz = (patchRest[3 * a + 2] + patchRest[3 * b + 2]) / 2;
  if (Math.abs(mx) <= 0.08 && Math.abs(mz) <= 0.08) interior.push(h / 4);
}
const weights = interior.map((h) => {
  const at = (q: number) => [0, 1, 2].map((c) => patchRest[3 * hinges[4 * h + q] + c]);
  return QuadraticBending.weights(at(0), at(1), at(2), at(3));
});
const restLength = interior.map((h) => {
  const a = hinges[4 * h], b = hinges[4 * h + 1];
  return Math.hypot(patchRest[3 * a] - patchRest[3 * b], patchRest[3 * a + 1] - patchRest[3 * b + 1], patchRest[3 * a + 2] - patchRest[3 * b + 2]);
});
/** The patch bent to curvature κ (1/m) about an in-plane axis at angle φ (rad) from x: an isometry. */
function bent(kappa: number, phi: number): Float64Array {
  const x = new Float64Array(patchRest.length);
  const [c, s] = [Math.cos(phi), Math.sin(phi)];
  for (let v = 0; v < x.length; v += 3) {
    const along = patchRest[v] * c + patchRest[v + 2] * s, across = -patchRest[v] * s + patchRest[v + 2] * c;
    const u = Math.sin(kappa * across) / kappa, y = (1 - Math.cos(kappa * across)) / kappa;
    x[v] = along * c - u * s; x[v + 1] = y; x[v + 2] = along * s + u * c;
  }
  return x;
}
/** Their hinge energy ½·edgeKe·L0·θ² (θ the dihedral angle by atan2, as their evalHingeBending; our hinge order is edge i–j then opposite k, l). */
function theirBending(x: Float64Array): number {
  let energy = 0;
  interior.forEach((h, q) => {
    const P = (r: number) => [0, 1, 2].map((c) => x[3 * hinges[4 * h + r] + c]);
    const [x2, x3, x0, x1] = [P(0), P(1), P(2), P(3)];
    const sub = (a: number[], b: number[]) => a.map((v, c) => v - b[c]);
    const crs = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = (a: number[]) => { const l = Math.hypot(...a); return a.map((v) => v / l); };
    const n1 = unit(crs(sub(x2, x0), sub(x3, x0))), n2 = unit(crs(sub(x3, x1), sub(x2, x1))), t = unit(sub(x3, x2));
    const theta = Math.atan2(dot(t, crs(n1, n2)), dot(n1, n2));
    energy += 0.5 * COTTON.edgeKe * restLength[q] * theta * theta;
  });
  return energy;
}
/** Our hinge energy ½·k·c·|Σ K_l x_l|² at k = 1. */
function ourBending(x: Float64Array): number {
  let energy = 0;
  interior.forEach((h, q) => {
    const { K, c } = weights[q];
    const s = [0, 0, 0];
    for (let l = 0; l < 4; l++) for (let d = 0; d < 3; d++) s[d] += K[l] * x[3 * hinges[4 * h + l] + d];
    energy += 0.5 * c * dot(s, s);
  });
  return energy;
}

export function calibrate() {
  const stretch = [0.5, SIGMA, 5, 10].map(fitStretch);
  const atSigma = stretch[1];
  const k = atSigma.k;
  const theory = {
    theirs: { mu: COTTON.triKe, lambda: COTTON.triKa, areaModulus: COTTON.triKa + COTTON.triKe, youngs2d: (4 * COTTON.triKe * (COTTON.triKa + COTTON.triKe)) / (COTTON.triKa + 2 * COTTON.triKe), poisson: COTTON.triKa / (COTTON.triKa + 2 * COTTON.triKe) },
    oursAtK: { mu: k / 2, lambda: k / 2, areaModulus: k, youngs2d: (4 * k) / 3, poisson: 1 / 3 },
  };
  const bend = [0, 45, 90, 135].map((deg) => {
    const kappa = 1;
    const x = bent(kappa, (deg * Math.PI) / 180);
    return { axisDeg: deg, kappa, theirs: theirBending(x), oursAtK1: ourBending(x), ratio: theirBending(x) / ourBending(x) };
  });
  const ratios = bend.map((b) => b.ratio);
  const bending = ratios.reduce((a, b) => a + b, 0) / ratios.length;
  // Small-curvature check: the ratio at κ = 0.1 (both energies quadratic in κ)
  const small = theirBending(bent(0.1, 0)) / ourBending(bent(0.1, 0));
  return {
    stretch: stretch.map((r) => ({ sigmaNPerM: Number(r.sigma.toFixed(3)), k: Number(r.k.toFixed(3)), theirStrain: Number(r.theirs.strain.toFixed(5)), ourStrain: Number(r.ours.strain.toFixed(5)), theirLateral: Number(r.theirs.lateral.toFixed(5)), ourLateral: Number(r.ours.lateral.toFixed(5)) })),
    stretchK: Number(k.toFixed(2)),
    theory,
    bend: bend.map((b) => ({ ...b, theirs: Number(b.theirs.toExponential(4)), oursAtK1: Number(b.oursAtK1.toExponential(4)), ratio: Number(b.ratio.toExponential(4)) })),
    bendingK: Number(bending.toExponential(3)),
    bendingAnisotropy: Number(((Math.max(...ratios) - Math.min(...ratios)) / bending).toFixed(4)),
    bendingRatioAtSmallCurvature: Number(small.toExponential(4)),
    interiorHinges: interior.length,
    largestResidualN: Number(Math.max(...residuals).toExponential(2)),
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const result = calibrate();
  console.log(JSON.stringify(result, null, 2));
  if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), source: 'scripts/nedo-web-sim-cloth-calibrate.ts (CPU, analytic; their energies from their docs, not their code run)', ...result }, null, 2) + '\n');
}
