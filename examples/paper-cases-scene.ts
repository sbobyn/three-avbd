// The paper-cases page's cases, apart from their drawing so tests/paper-cases.test.ts runs the
// same cases and checks the numbers the page shows. They run on the 3D CPU reference
// (src/avbd3d/ref/), not the GPU World: the GPU solver has no plain-VBD mode, and the reference has
// the opt-in `vbd` switch (hard rows become springs of `vbdStiffness`, no λ, α = 0, no ramp). The
// parameters are those of tests/avbd3d-particles.test.ts (D1-1 of docs/DEFORMABLES_DESIGN.md §7).
// The reference is z-up, g = 10, dt = 1/60: one step per 60 Hz frame.

import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { length, sub3, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

export type CaseId = 'fig2' | 'fig4' | 'chain';

/** One measured line: a mean over the last second, and what it is measured against (null: nothing). */
export interface Reading {
  label: string;
  value: number;
  against: number | null;
  /** How far `value` is from `against`, as the paper's figure reads it. */
  error: number | null;
}

/** A spring drawn between two world points, and whether it is the stiff kind. */
export interface Link { a: number[]; b: number[]; stiff: boolean }

export interface CaseRun {
  readonly id: CaseId;
  readonly vbd: boolean;
  /** The solver shown, and for Fig. 4 the 100-iteration AVBD run it is measured against. */
  readonly solver: Solver;
  readonly reference: Solver | null;
  /** Steps taken (one per 1/60 s). */
  readonly steps: number;
  step(): void;
  /** The measured lines, means over the last second (or since the start, before one has passed). */
  readings(): Reading[];
  /** The one number the case is about, smaller is closer: the largest `error` of the readings. */
  headline(): number;
  links(): Link[];
}

export interface CaseInfo {
  id: CaseId;
  title: string;
  /** What is measured and against what, for the page. */
  measure: string;
  iterations: number;
  build(vbd: boolean): CaseRun;
}

/** Steps over which the readings are averaged: one second. */
export const WINDOW = 60;
/** Steps the tests (and the page's "Skip to 20 s") run before reading: 20 s, as in the D1-1 tests. */
export const SETTLE = 1200;

function solver(iterations: number, vbd: boolean): Solver {
  const s = new Solver();
  s.iterations = iterations;
  s.vbd = vbd;
  return s;
}

/** The element's current length, anchor to anchor. */
export function span(e: DistanceConstraint): number {
  return length(sub3(vec3(), ends(e)[0], ends(e)[1]));
}
function ends(e: DistanceConstraint): [number[], number[]] {
  const a = e.bodyA ? transform(vec3(), e.bodyA.positionLin, e.bodyA.positionAng, e.rA) : e.rA;
  return [[...a], [...transform(vec3(), e.bodyB.positionLin, e.bodyB.positionAng, e.rB)]];
}

/** Means over the last WINDOW samples of a vector measured each step. */
class Window {
  private readonly samples: number[][] = [];
  push(v: number[]): void {
    this.samples.push(v);
    if (this.samples.length > WINDOW) this.samples.shift();
  }
  mean(): number[] {
    const n = this.samples.length;
    return this.samples[0].map((_, k) => this.samples.reduce((a, s) => a + s[k], 0) / n);
  }
}

/** A run of `solvers` stepped together, measured each step by `sample` (the first sample at the start). */
function caseRun(id: CaseId, vbd: boolean, main: Solver, reference: Solver | null, elements: DistanceConstraint[], stiff: (e: DistanceConstraint) => boolean,
  sample: () => number[], read: (mean: number[]) => Reading[]): CaseRun {
  const window = new Window();
  window.push(sample());
  let steps = 0;
  const readings = () => read(window.mean());
  return {
    id, vbd, solver: main, reference,
    get steps() { return steps; },
    step() {
      main.step();
      reference?.step();
      steps++;
      window.push(sample());
    },
    readings,
    headline: () => Math.max(...readings().map((r) => r.error ?? 0)),
    links: () => elements.map((e) => {
      const [a, b] = ends(e);
      return { a, b, stiff: stiff(e) };
    }),
  };
}

/**
 * Paper Fig. 2 at a stiffness ratio of 10,000: three unit cubes of 1 kg in a vertical line, the top
 * one fixed, joined face to face by unit rest-length elements, k = 100 above and 1e6 below. 5
 * iterations, no substeps. Analytic: soft 20 / 100 = 0.2 m, stiff 10 / 1e6 = 1e-5 m.
 */
function fig2(vbd: boolean): CaseRun {
  const s = solver(5, vbd);
  const top = new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 10]);
  const mid = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 8]);
  const bottom = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 6]);
  const soft = new DistanceConstraint(s, top, mid, [0, 0, -0.5], [0, 0, 0.5], 100, 1);
  const stiff = new DistanceConstraint(s, mid, bottom, [0, 0, -0.5], [0, 0, 0.5], 1e6, 1);
  return caseRun('fig2', vbd, s, null, [soft, stiff], (e) => e === stiff, () => [span(soft) - 1, span(stiff) - 1], ([ext1, ext2]) => [
    { label: 'Soft spring extension (m)', value: ext1, against: 0.2, error: Math.abs(ext1 - 0.2) },
    { label: 'Stiff spring extension (m)', value: ext2, against: 1e-5, error: Math.abs(ext2 - 1e-5) },
  ]);
}

/** The Fig. 4 chain: 12 blocks of 1 × 0.75 × 0.75, the end ones fixed 33 m apart. */
function fig4Chain(iterations: number, vbd: boolean): [Solver, DistanceConstraint[]] {
  const s = solver(iterations, vbd);
  const N = 12;
  const elements: DistanceConstraint[] = [];
  let prev: Rigid | null = null;
  for (let i = 0; i < N; i++) {
    const fixed = i === 0 || i === N - 1;
    const curr: Rigid = new Rigid(s, [1, 0.75, 0.75], fixed ? 0 : 1, 0.5, [(i - (N - 1) * 0.5) * 3, 0, 12]);
    if (prev) elements.push(new DistanceConstraint(s, prev, curr, [0.5, 0, 0], [-0.5, 0, 0], i % 2 === 0 ? 100 : 1e6, 1.5));
    prev = curr;
  }
  return [s, elements];
}

/**
 * Paper Fig. 4 at a stiffness ratio of 10,000: ten blocks (0.5625 kg) between two fixed ones,
 * joined at the faces by elements of rest length 1.5 (stretched from 2), stiffness alternating 100 /
 * 1e6. 5 iterations. Its equilibrium has no closed form: block heights are measured against AVBD at
 * 100 iterations run alongside (not an independent solution).
 */
function fig4(vbd: boolean): CaseRun {
  const [s, elements] = fig4Chain(5, vbd);
  const [reference] = fig4Chain(100, false);
  const heights = (x: Solver) => x.bodies.map((b) => b.positionLin[2]);
  return caseRun('fig4', vbd, s, reference, elements, (e) => e.stiffness > 1000, () => [...heights(s), ...heights(reference)], (mean) => {
    const n = s.bodies.length;
    const diff = Math.max(...mean.slice(0, n).map((z, j) => Math.abs(z - mean[n + j])));
    const sag = 12 - Math.min(...mean.slice(n));
    return [
      { label: 'Largest block height difference (m)', value: diff, against: 0, error: diff },
      { label: 'Sag of the 100-iteration chain (m)', value: sag, against: null, error: null },
    ];
  });
}

/**
 * A hanging chain of six unit particles below a static one, unit rest lengths, stiffness alternating
 * 1e3 / 1e4, 10 iterations, started unstretched. Analytic: each element stretches by the weight
 * below it over its stiffness.
 */
function chain(vbd: boolean): CaseRun {
  const s = solver(10, vbd);
  const k = [1e3, 1e4, 1e3, 1e4, 1e3, 1e4];
  let prev = new Particle(s, 0, 0.1, [0, 0, 10]);
  const elements = k.map((stiffness, i) => {
    const p = new Particle(s, 1, 0.1, [0, 0, 9 - i]);
    const e = new DistanceConstraint(s, prev, p, [0, 0, 0], [0, 0, 0], stiffness, 1);
    prev = p;
    return e;
  });
  const analytic = k.map((stiffness, i) => (10 * (k.length - i)) / stiffness);
  return caseRun('chain', vbd, s, null, elements, (e) => e.stiffness > 1e3, () => elements.map((e) => span(e) - 1), (mean) =>
    mean.map((ext, i) => ({ label: `Element ${i + 1}, k = ${k[i] === 1e3 ? '1e3' : '1e4'} (m)`, value: ext, against: analytic[i], error: Math.abs(ext - analytic[i]) / analytic[i] })));
}

export const CASES: CaseInfo[] = [
  {
    id: 'fig2', title: 'Fig. 2: spring chain, stiffness ratio 10,000', iterations: 5, build: fig2,
    measure: 'Spring extensions against the static equilibrium (weight below over stiffness).',
  },
  {
    id: 'fig4', title: 'Fig. 4: chain between two fixed blocks, ratio 10,000', iterations: 5, build: fig4,
    measure: 'Block heights against AVBD at 100 iterations, run alongside (drawn as outlines).',
  },
  {
    id: 'chain', title: 'Hanging particle chain, stiffness ratio 10', iterations: 10, build: chain,
    measure: 'Element extensions against the analytic hanging-chain equilibrium (error relative). With finite elements only and a ratio of 10, plain VBD settles here too: the difference shows with large ratios (Figs. 2 and 4).',
  },
];

export const ITERATIONS = [5, 10, 20] as const;
export const SAMPLE_STEPS = 6;

export function startRun(info: CaseInfo, vbd: boolean, iterations = info.iterations) {
  if (!ITERATIONS.some(n => n === iterations)) throw new RangeError('Unsupported iteration count');
  const run = info.build(vbd);
  run.solver.iterations = iterations;
  return run;
}

export function caseSettings(search: string) {
  const params = new URLSearchParams(search);
  const info = CASES.find(c => c.id === params.get('case')) ?? CASES[0];
  const mode = params.get('mode');
  const iterations = ITERATIONS.find(n => String(n) === params.get('iterations')) ?? info.iterations;
  return { info, mode: mode === 'vbd' || mode === 'both' ? mode : 'avbd', iterations };
}

/** One fixed-window comparison. Both references start fresh and advance in lockstep. */
export function compareCase(id: CaseId, iterations?: number) {
  const info = CASES.find(c => c.id === id)!;
  const avbd = startRun(info, false, iterations), vbd = startRun(info, true, iterations);
  const sample = () => ({ step: avbd.steps, avbd: avbd.headline(), vbd: vbd.headline() });
  const history = [sample()];
  return {
    avbd, vbd, history,
    advance() {
      if (avbd.steps >= SETTLE) return;
      avbd.step();
      vbd.step();
      if (avbd.steps % SAMPLE_STEPS === 0) history.push(sample());
    },
    report() {
      if (avbd.steps !== SETTLE || vbd.steps !== SETTLE) throw new Error('Comparison is incomplete');
      if (history.some(h => !Number.isFinite(h.avbd) || !Number.isFinite(h.vbd))) throw new Error('Non-finite error sample');
      const result = (run: CaseRun) => {
        const readings = run.readings();
        if (readings.some(r => [r.value, r.error, r.against].some(x => x !== null && !Number.isFinite(x)))) {
          throw new Error('Non-finite comparison reading');
        }
        return { maxError: run.headline(), readings };
      };
      return {
        case: id, title: info.title, backend: '3D CPU reference', iterations: avbd.solver.iterations,
        defaultIterations: info.iterations, history, sampleEverySteps: SAMPLE_STEPS,
        avbdSettings: { alpha: avbd.solver.alpha, betaLin: avbd.solver.betaLin, betaAng: avbd.solver.betaAng, gamma: avbd.solver.gamma },
        steps: SETTLE, dt: avbd.solver.dt, gravity: avbd.solver.gravity, meanWindowSteps: WINDOW,
        vbdStiffness: vbd.solver.vbdStiffness, referenceIterations: avbd.reference?.iterations ?? null,
        measure: info.measure,
        errorUnit: id === 'chain' ? 'relative' : 'm', avbd: result(avbd), vbd: result(vbd),
      };
    },
  };
}
