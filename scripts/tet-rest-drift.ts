// Why a lone tet at rest drifts on the GPU (STE-3658 slice 2, docs/FINDINGS.md "A lone tet at rest drifts"):
// the reference's TetElement rows and the particle primal's Gauss–Seidel step on one tet at rest, with
// every arithmetic result rounded to f32 (Math.fround), as the GPU does. Per iteration it prints
//   Σf      the four corners' elastic forces evaluated at one configuration (as if all corners shared P),
//   Σm·Δx   the momentum change the iteration's four Newton steps make (each corner at its own turn).
// and, per step, the momentum and the centroid's drift. With `--f64` the same in f64. With `--shared-p` each
// corner forms P = μF + λ(J − α) cof(F) first and then P g_i (slice 2's wgsl-tet.ts summed μ(F g_i) and
// λ(J − α)(cof(F) g_i), two large terms that cancel, rounded per corner; that is the default here). `--precise-positions`
// keeps positions in f64 (as 'compensated' does below an ulp); `--displacement-gradient` forms P from F − I (see
// below), as wgsl-tet.ts does since slice 3 (2026-12-04).
//
//   node --experimental-transform-types scripts/tet-rest-drift.ts [--f64] [--shared-p] [--precise-positions] [--displacement-gradient] [steps] [iterations]
import { snhParameters } from '../src/avbd3d/ref/tet.ts';

const args = process.argv.slice(2);
const f64 = args.includes('--f64');
const sharedP = args.includes('--shared-p');
// Positions, velocities and their updates kept in f64, edges rounded once to f32 (as 'compensated' positions keep
// the parts below an ulp and its edges are exact differences rounded once); the element's arithmetic stays f32
const precise = args.includes('--precise-positions');
// P from the displacement gradient H = F − I, H from the edges' change since rest (x_l − x_0 − E_l, rounded once),
// so at rest every term is 0 and its rounding is relative to H, not to |F| ≈ 1 (needs the rest edges E_l per tet)
const fromDisplacement = args.includes('--displacement-gradient');
const [steps = 100, iterations = 20] = args.filter((a) => !a.startsWith('--')).map(Number);
const r = f64 ? (x: number) => x : Math.fround;
const rp = precise ? (x: number) => x : r;

type V = [number, number, number];
const sub = (a: V, b: V): V => [r(a[0] - b[0]), r(a[1] - b[1]), r(a[2] - b[2])];
const cross = (a: V, b: V): V => [r(r(a[1] * b[2]) - r(a[2] * b[1])), r(r(a[2] * b[0]) - r(a[0] * b[2])), r(r(a[0] * b[1]) - r(a[1] * b[0]))];
const dot = (a: V, b: V) => r(r(r(a[0] * b[0]) + r(a[1] * b[1])) + r(a[2] * b[2]));

// The test's lone tet: 0.1 m legs at y = 0.5, E 1e5, ν 0.3, ρ 1000, a quarter of ρV₀ on each corner, 120 Hz
const { mu, lambda } = snhParameters(1e5, 0.3);
const MU = r(mu), LAMBDA = r(lambda);
const h = 1 / 120;
let x: V[] = [[0, 0.5, 0], [0.1, 0.5, 0], [0, 0.6, 0], [0, 0.5, 0.1]].map((p) => p.map(r) as V);
// D_m⁻¹ and V₀ as World.addTets makes them: in f64 from the f32 positions, then rounded
const e = [1, 2, 3].map((l) => [0, 1, 2].map((k) => x[l][k] - x[0][k]));
const det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[1][0] * (e[0][1] * e[2][2] - e[0][2] * e[2][1]) + e[2][0] * (e[0][1] * e[1][2] - e[0][2] * e[1][1]);
const c64 = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const B: V[] = [c64(e[1], e[2]), c64(e[2], e[0]), c64(e[0], e[1])].map((row) => row.map((v) => r(v / det)) as V);
const V0 = r(det / 6);
const E: V[] = [1, 2, 3].map((l) => [0, 1, 2].map((k) => x[l][k] - x[0][k]) as V);
const mass = r((1000 * (det / 6)) / 4);
const MH = r(mass / r(h * h));
const g: V[] = [[r(-r(r(B[0][0] + B[1][0]) + B[2][0])), r(-r(r(B[0][1] + B[1][1]) + B[2][1])), r(-r(r(B[0][2] + B[1][2]) + B[2][2]))], B[0], B[1], B[2]];
const ALPHA = r(1 + r(MU / LAMBDA));

/** Corner i's gradient and Hessian block at positions p, as wgsl-tet.ts addTetRows computes them. */
function block(p: V[], i: number): { f: V; H: number[] } {
  const d1 = sub(p[1], p[0]), d2 = sub(p[2], p[0]), d3 = sub(p[3], p[0]);
  const col = (k: number): V => [0, 1, 2].map((q) => r(r(r(d1[q] * B[0][k]) + r(d2[q] * B[1][k])) + r(d3[q] * B[2][k]))) as V;
  const F = [col(0), col(1), col(2)];
  const k0 = cross(F[1], F[2]), k1 = cross(F[2], F[0]), k2 = cross(F[0], F[1]);
  const J = dot(F[0], k0);
  const gi = g[i];
  const d = [0, 1, 2].map((q) => r(r(r(k0[q] * gi[0]) + r(k1[q] * gi[1])) + r(k2[q] * gi[2]))) as V;
  const s = r(LAMBDA * r(J - ALPHA));
  const Fg = [0, 1, 2].map((q) => r(r(r(F[0][q] * gi[0]) + r(F[1][q] * gi[1])) + r(F[2][q] * gi[2])));
  const kk = [k0, k1, k2];
  let P = [0, 1, 2].map((k) => [0, 1, 2].map((q) => r(r(MU * F[k][q]) + r(s * kk[k][q]))));
  if (fromDisplacement) {
    const delta = [1, 2, 3].map((l) => [0, 1, 2].map((q) => r(p[l][q] - p[0][q] - E[l - 1][q])));
    // H's column k: Σ_l δ_l B[l][k]
    const Hc = [0, 1, 2].map((k) => [0, 1, 2].map((q) => r(r(r(delta[0][q] * B[0][k]) + r(delta[1][q] * B[1][k])) + r(delta[2][q] * B[2][k]))) as V);
    const at = (row: number, c: number) => Hc[c][row];
    const tr = r(r(at(0, 0) + at(1, 1)) + at(2, 2));
    const trH2 = [0, 1, 2].reduce((a, i2) => [0, 1, 2].reduce((b, j2) => r(b + r(at(i2, j2) * at(j2, i2))), a), 0);
    const cofH = [cross(Hc[1], Hc[2]), cross(Hc[2], Hc[0]), cross(Hc[0], Hc[1])];
    const detH = dot(Hc[0], cofH[0]);
    const jm1 = r(r(tr + r(0.5 * r(r(tr * tr) - trH2))) + detH);
    const lj = r(LAMBDA * jm1);
    // P = μ(H + Hᵀ − tr(H) I − cof(H)) + λ(J − 1) cof(F), column k
    P = [0, 1, 2].map((k) => [0, 1, 2].map((q) => r(r(MU * r(r(r(at(q, k) + at(k, q)) - (q === k ? tr : 0)) - cofH[k][q])) + r(lj * kk[k][q]))));
  }
  const f = (sharedP || fromDisplacement
    ? [0, 1, 2].map((q) => r(V0 * r(r(r(P[0][q] * gi[0]) + r(P[1][q] * gi[1])) + r(P[2][q] * gi[2]))))
    : [0, 1, 2].map((q) => r(V0 * r(r(MU * Fg[q]) + r(s * d[q]))))) as V;
  const hd = r(r(V0 * MU) * dot(gi, gi));
  const w = r(V0 * LAMBDA);
  const H = [0, 1, 2].flatMap((a) => [0, 1, 2].map((b) => r(r(w * r(d[a] * d[b])) + (a === b ? hd : 0))));
  return { f, H };
}

/** Solve the symmetric 3×3 A z = b (LDLᵀ, as finishParticle; no pivot floor needed here). */
function solve(A: number[], b: V): V {
  const D1 = A[0], L21 = r(A[3] / D1), L31 = r(A[6] / D1);
  const D2 = r(A[4] - r(r(L21 * L21) * D1));
  const L32 = r(r(A[7] - r(r(L21 * L31) * D1)) / D2);
  const D3 = r(A[8] - r(r(r(L31 * L31) * D1) + r(r(L32 * L32) * D2)));
  const y1 = b[0], y2 = r(b[1] - r(L21 * y1)), y3 = r(r(b[2] - r(L31 * y1)) - r(L32 * y2));
  const v3 = r(y3 / D3), v2 = r(r(y2 / D2) - r(L32 * v3)), v1 = r(r(r(y1 / D1) - r(L21 * v2)) - r(L31 * v3));
  return [v1, v2, v3];
}

const start = x.map((p) => [...p] as V);
let v: V[] = x.map(() => [0, 0, 0]);
const norm = (a: number[]) => Math.hypot(...a);
let printedIterations = false;
for (let step = 1; step <= steps; step++) {
  const y = x.map((p, i) => [0, 1, 2].map((k) => rp(p[k] + rp(h * v[i][k]))) as V);
  const previous = x.map((p) => [...p] as V);
  x = y.map((p) => [...p] as V);
  for (let it = 0; it < iterations; it++) {
    const shared = [0, 1, 2, 3].map((i) => block(x, i).f);
    const sumF = [0, 1, 2].map((k) => shared.reduce((s, f) => s + f[k], 0));
    const largest = Math.max(...shared.map(norm));
    const momentum = [0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const { f, H } = block(x, i);
      const rhs = [0, 1, 2].map((k) => r(r(MH * r(x[i][k] - y[i][k])) + f[k])) as V;
      const A = H.map((a, n) => (n % 4 === 0 ? r(a + MH) : a));
      const dx = solve(A, rhs);
      x[i] = [0, 1, 2].map((k) => rp(x[i][k] - dx[k])) as V;
      for (let k = 0; k < 3; k++) momentum[k] -= mass * dx[k];
    }
    if (step === 1 || (step === steps && !printedIterations)) {
      if (it < 4 || it === iterations - 1) console.log(`step ${step} iteration ${it}: |Σf| ${norm(sumF).toExponential(2)} N (largest |f_i| ${largest.toExponential(2)} N), |Σm·Δx| ${norm(momentum).toExponential(2)} kg·m`);
    }
  }
  v = x.map((p, i) => [0, 1, 2].map((k) => rp(rp(p[k] - previous[i][k]) / h)) as V);
  if (step % 20 === 0 || step === 1) {
    const p = [0, 1, 2].map((k) => v.reduce((s, vi) => s + mass * vi[k], 0));
    const c = [0, 1, 2].map((k) => x.reduce((s, xi, i) => s + (xi[k] - start[i][k]) / 4, 0));
    console.log(`step ${step}: momentum ${norm(p).toExponential(2)} kg·m/s, centroid moved ${norm(c).toExponential(2)} m (as an acceleration ${((2 * norm(c)) / (step * h) ** 2).toExponential(2)} m/s²)`);
  }
}
