// Penalty-ramp policies for cloth elements, on the CPU reference (STE-3653, docs/CLOTH_DESIGN.md §3).
// The GPU sweep (scripts/cloth-stretch.ts) found that a sheet's stretch while its load changes (the first
// swing of a sheet hung from two corners) is the same at 2e4 and 2e5 N/m: the penalty, ramped from
// PENALTY_MIN by β|C| an iteration (AVBD Eq. 16) and decayed by γ a step (Eq. 19), not the material, sets
// it. This script tests that reading without touching the library: script-local subclasses of the
// reference's DistanceConstraint change only how a finite-stiffness element's penalty starts and decays,
// on the same f64 sequential Gauss-Seidel scene. Policies:
//   ramp       the reference as it is (Eq. 16 from PENALTY_MIN, Eq. 19 decay)
//   floor f    as ramp, but the penalty never below f·k* (start and decay)
//   material   the penalty is k* from the start (a VBD spring: floor 1)
//   hard       hard elements (λ, Eq. 12) for structural and shear, bend ramped
//   limit e    as ramp, plus a one-sided hard row on each structural element at rest·(1 + e): a strain
//              limit that pulls only (λ ≥ 0) and is skipped while slack (CLOTH_DESIGN §1.2 option E)
// The reference's default solver and fixtures are not changed (nothing under src/ is edited); these
// classes exist only in this script. CPU only; timings are not reported.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-ramp-ref.ts [--json <file>]
import { writeFileSync } from 'node:fs';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const jsonAt = process.argv.indexOf('--json');
const jsonPath = jsonAt > 0 ? process.argv[jsonAt + 1] : null;

/** A finite element whose penalty never drops below floor·k* (floor 0: the reference's element). */
class FlooredDistance extends DistanceConstraint {
  floor = 0;
  override initialize(): boolean {
    const ok = super.initialize();
    if (Number.isFinite(this.stiffness)) this.penalty = Math.max(this.penalty, this.floor * this.stiffness);
    return ok;
  }
}

/**
 * A one-sided hard distance row at `rest` (the limit length): it acts only while its force kC + λ would
 * pull (C > 0 beyond the limit, after Eq. 18 stabilization of the step-start excess), clamps λ ≥ 0 as a
 * contact's normal is clamped, and does not ramp while slack. Stabilization uses only an existing excess
 * (C(x⁻) clamped at 0), so a slack row is not pulled tight by α·C(x⁻).
 */
class StrainLimit extends DistanceConstraint {
  private force(alpha: number): number {
    const c = (this as unknown as { evaluate(): number }).evaluate() - this.rest - alpha * this.C0;
    return this.penalty * c + this.lambda;
  }
  override initialize(): boolean {
    const ok = super.initialize();
    this.C0 = Math.max(this.C0, 0);
    this.lambda = Math.max(this.lambda, 0);
    return ok;
  }
  override updatePrimal(body: Parameters<DistanceConstraint['updatePrimal']>[0], alpha: number, sys: Parameters<DistanceConstraint['updatePrimal']>[2]): void {
    if (this.force(alpha) > 0) super.updatePrimal(body, alpha, sys);
  }
  override updateDual(alpha: number): void {
    if (this.force(alpha) <= 0) {
      this.lambda = 0;
      return;
    }
    super.updateDual(alpha);
    this.lambda = Math.max(0, this.lambda);
  }
}

interface Case {
  pin: 'top' | 'corners';
  n: number;
  stiffness: number;
  policy: 'ramp' | 'floor' | 'material' | 'hard' | 'limit';
  floor: number;
  /** Strain limit (fraction) for policy 'limit'. */
  limit?: number;
  iterations: number;
  steps: number;
  seconds: number;
}

const SPACING = 0.05;
const DENSITY = 1;

function run(c: Case) {
  const s = new Solver();
  s.iterations = c.iterations;
  s.dt = 1 / (60 * c.steps);
  const { n } = c;
  const pinned = (i: number, j: number) => j === 0 && (c.pin === 'top' || i === 0 || i === n - 1);
  const grid: Particle[][] = [];
  const top = 1 + (n - 1) * SPACING;
  for (let i = 0; i < n; i++) {
    grid.push([]);
    for (let j = 0; j < n; j++) grid[i].push(new Particle(s, pinned(i, j) ? 0 : DENSITY * SPACING * SPACING, SPACING / 2, [(i - (n - 1) / 2) * SPACING, 0, top - j * SPACING]));
  }
  const structural: DistanceConstraint[] = [];
  const link = (i: number, j: number, di: number, dj: number, k: number | null, list?: DistanceConstraint[]) => {
    const b = grid[i + di]?.[j + dj];
    if (!b || (pinned(i, j) && pinned(i + di, j + dj))) return;
    const e = new FlooredDistance(s, grid[i][j], b, [0, 0, 0], [0, 0, 0], k);
    e.floor = c.policy === 'material' ? 1 : c.policy === 'floor' ? c.floor : 0;
    list?.push(e);
    if (list && c.policy === 'limit') new StrainLimit(s, grid[i][j], b, [0, 0, 0], [0, 0, 0], null, e.rest * (1 + (c.limit ?? 0)));
  };
  const k = c.policy === 'hard' ? null : c.stiffness;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      link(i, j, 1, 0, k, structural);
      link(i, j, 0, 1, k, structural);
      link(i, j, 1, 1, k);
      link(i, j, 1, -1, k);
      link(i, j, 2, 0, c.policy === 'hard' ? 500 : c.stiffness / 4);
      link(i, j, 0, 2, c.policy === 'hard' ? 500 : c.stiffness / 4);
    }
  }
  const strain = () => {
    let max = 0;
    for (const e of structural) {
      const a = e.bodyA!.positionLin;
      const b = e.bodyB.positionLin;
      max = Math.max(max, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / e.rest - 1);
    }
    return max;
  };
  let peak = 0;
  const total = Math.round(c.seconds * 60 * c.steps);
  let end = 0;
  let speed = 0;
  for (let k2 = 1; k2 <= total; k2++) {
    s.step();
    if (k2 % c.steps === 0) peak = Math.max(peak, (end = strain()));
  }
  for (const row of grid) for (const p of row) speed = Math.max(speed, Math.hypot(...p.velocityLin));
  return { ...c, peakStrain: peak, endStrain: end, endSpeed: speed };
}

const cases: Case[] = [];
for (const pin of ['corners', 'top'] as const) {
  for (const iterations of [10, 20]) {
    for (const stiffness of [2e4, 2e5]) {
      cases.push({ pin, n: 21, stiffness, policy: 'ramp', floor: 0, iterations, steps: 1, seconds: 4 });
      for (const floor of [0.01, 0.1]) cases.push({ pin, n: 21, stiffness, policy: 'floor', floor, iterations, steps: 1, seconds: 4 });
      cases.push({ pin, n: 21, stiffness, policy: 'material', floor: 1, iterations, steps: 1, seconds: 4 });
    }
    cases.push({ pin, n: 21, stiffness: 0, policy: 'hard', floor: 0, iterations, steps: 1, seconds: 4 });
  }
}
for (const pin of ['corners', 'top'] as const) {
  for (const iterations of [10, 20]) {
    for (const limit of [0.03, 0.01]) cases.push({ pin, n: 21, stiffness: 2e4, policy: 'limit', floor: 0, limit, iterations, steps: 1, seconds: 4 });
  }
}
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
const results = [];
const started = new Date().toISOString();
for (const c of cases) {
  const r = run(c);
  results.push(r);
  const policy = r.policy === 'floor' ? `floor ${r.floor}` : r.policy === 'limit' ? `limit ${r.limit}` : r.policy;
  console.log(`${r.pin.padEnd(8)} k=${String(r.policy === 'hard' ? 'hard' : r.stiffness).padEnd(7)} ${policy.padEnd(11)} it=${r.iterations}  peak ${pct(r.peakStrain).padStart(8)} end ${pct(r.endStrain).padStart(8)} v ${r.endSpeed.toFixed(4)}`);
}
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({ script: 'scripts/cloth-ramp-ref.ts', started, backend: 'CPU reference (f64, sequential Gauss-Seidel)', spacing: SPACING, density: DENSITY, results }, null, 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
