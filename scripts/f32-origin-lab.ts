// Which f32 add loses the bits far from the origin (2026-12-04, docs/FINDINGS.md "f32 position precision away from
// the origin"): a CPU model of the AVBD primal (per-particle Newton, Gauss–Seidel, no duals) in f64, with f32
// rounding switched on at one site at a time. A vertical chain of N particles hangs from a fixed top at height d by
// stiff springs; its equilibrium sag is known exactly. The sites, as the GPU solver has them:
//   update    x ← x − dx (finishBody / finishParticle)
//   target    x̃ = x + v h + g h² (warmStartBodies)
//   eval      the spring's x_a − x_b from f32 positions (the constraint evaluation)
//   velocity  v = (x − x⁻) / h (updateVelocities)
//   all       every site, as the GPU does
// Run: node --experimental-transform-types --no-warnings scripts/f32-origin-lab.ts

const N = 10, m = 1e-3, k = 3e3, L = 0.05, g = -9.81, h = 1 / 60, iterations = 20, steps = 1800;
const f = Math.fround;

function run(d: number, sites: Set<string>): number {
  const r = (site: string, x: number) => (sites.has(site) || sites.has('all') ? f(x) : x);
  const y = Array.from({ length: N }, (_, i) => r('update', d - (i + 1) * L)); // particle i below the top (top: d)
  const v = new Array(N).fill(0);
  const target = new Array(N).fill(0), start = new Array(N).fill(0);
  for (let s = 0; s < steps; s++) {
    for (let i = 0; i < N; i++) { start[i] = y[i]; target[i] = r('target', y[i] + v[i] * h + g * h * h); }
    for (let it = 0; it < iterations; it++) {
      for (let i = 0; i < N; i++) {
        const M = m / (h * h);
        let F = M * (y[i] - target[i]), H = M;
        // Spring to the particle above (or the top) and below: C = (above − below) − L ≥ … (stretch only matters here)
        const above = i === 0 ? d : y[i - 1];
        const stretchUp = (r('eval', above) - r('eval', y[i])) - L; // positive: stretched
        F += -k * stretchUp; H += k;
        if (i + 1 < N) { const stretchDown = (r('eval', y[i]) - r('eval', y[i + 1])) - L; F += k * stretchDown; H += k; }
        y[i] = r('update', y[i] - F / H);
      }
    }
    for (let i = 0; i < N; i++) v[i] = (r('velocity', y[i]) - r('velocity', start[i])) / h;
  }
  return d - y[N - 1];
}

// Exact sag: spring j (from the top) carries the weight of the N − j particles below it
let exact = 0;
for (let j = 0; j < N; j++) exact += L + (m * -g * (N - j)) / k;
console.log(`chain of ${N}, k ${k} N/m, ${iterations} iterations, ${steps} steps: exact stretch ${(1e6 * (exact - N * L)).toFixed(2)} µm`);
for (const sites of ['none', 'update', 'target', 'eval', 'velocity', 'all']) {
  const row = [0, 1, 10, 100, 1000].map((d) => {
    const stretch = run(d, new Set([sites])) - N * L;
    return `${d} m ${((100 * stretch) / (exact - N * L) - 100).toFixed(2)}%`;
  });
  console.log(`f32 at ${sites.padEnd(8)}: stretch against exact ${row.join(', ')}`);
}
