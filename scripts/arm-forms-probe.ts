// Four forms of the contact row's lever arms, and what step-start arms do to resting and rotating contact (STE-3762;
// docs/FINDINGS.md 2026-12-05 "Lever arms at the step start: the safety runs"). Reference solver (src/avbd3d/ref, z
// up), M4 Max only. `start` is the reference's opt-in Solver.stepStartArms (since 2026-12-05; this script used an
// override of its own before, and prints the same figures with the option). `mid`, `geometry` and the m/dt² penalty
// start are overrides of src/avbd3d/ref/manifold.ts in this script only, not solver behaviour.
//
//   current   the default: arms at the current rotation (positionAng), Δx from the step start; C = C0(1 − α) + J·Δx.
//   start     arms at the step-start rotation (initialAng) in C and in the stamped Jacobian: Solver.stepStartArms,
//             the path capsule and sphere contacts already take (the stick anchors are kept as without it).
//   mid       arms at the mid-step rotation q½ = normalize(q− + q) (slerp at ½, q−'s sign taken to agree), in C and
//             the stamped Jacobian: during evaluate() only, `rolling` set and each body's initialAng swapped for q½
//             (evaluate reads initialAng only for the arms; the displacements were computed from the true q− before).
//   geometry  the row from the actual positions: C = [basis·(x_A(x) − x_B(x)) + (margin, 0, 0)] − α C0, with C0 = C(x−)
//             as the default measures it (the α term stays on C(x−)), and the stamped Jacobian at the current arms.
//             Done by handing evaluate() a C0' with C0'(1 − α) + J_cur·Δx equal to that C, then restoring C0.
// Penalty start: the reference's default (PENALTY_MIN, raised by βLin·|C| an iteration) everywhere, except the
// landings marked m/dt² (a new contact's rows start at the lighter body's m/dt², as the GPU's massPenalty does).
// Gravity −10 (0 for the landings), friction 0.6, bodyFrameInertia off unless stated.
//
//   check                the overrides on a box landing at 8 m/s: flat (every form must equal current) and on an
//                        edge (mid and geometry hold the real contact point at its step-start depth at 1/60).
//   landings             the landings of scripts/landing-probe.ts (box and L × edge, corner × v 2, 5, 8 × 1/30, 1/60 ×
//                        late, touching, bodyFrameInertia on): at 160 iterations (PENALTY_MIN) and 10 (m/dt²). Bound:
//                        kept within 0.005 of the sticking answer on the landing step.
//   cases [a,b,c,…]      the safety cases below, all four forms; each with its absolute bound and "no worse than
//                        current by more than X" (marked `worse`).
//   sweep                (f2) over 24 starts at 1/30 and 1/60, current and start only.
//
// The cases (10 iterations unless stated; bounds and X as written before the runs):
// (a) 10-cube stack, 600 steps, 1/60 and 1/30. Bounds: top drift < 0.01 m; |drop − n × 0.01| < 0.02 m (n the body's
//     contact layers; see below); every cube's speed < 0.05 m/s and |ω| < 0.05 rad/s over the last 60 steps.
//     X: drift and height error ≤ current + 0.002 m, late speed ≤ current + 0.01 m/s, late |ω| ≤ current + 0.01.
// (b) 3×3×3 pile, as (a), at 10, 20 and 40 iterations; the same bounds and X.
// (c) A unit cube tipping from 5° past balance on an edge, at rest, μ 0.6; t* = 0.8536 s to 40° from the rigid pivot
//     I_e θ'' = m g d sin θ (I_e = (2/3) m a², d = a/√2, RK4; the pivot needs |F_t|/F_n ≤ 0.374 up to 40°, so it
//     sticks at 0.6); 10 and 40 iterations. Bounds: |t − t*| ≤ max(2 dt, 0.05 t*); the pivot edge's slip < 0.02 m and
//     depth < 0.02 m up to 40°; energy never above its start + 1e-3 J. X: |t − t*| ≤ |t_current − t*| + dt; slip ≤
//     current + 0.005 m; energy rise ≤ current + 1e-3 J.
// (d) A unit cube sliding at 3 m/s, μ 0.6: v²/(2μg) = 0.75 m, v/(μg) = 0.5 s. Bounds: distance 0.7125-0.7875 m; stopped
//     (< 0.01 m/s) by 0.5 s + 6 dt; |ω| < 0.1 rad/s throughout. X: |d − 0.75| ≤ |current's − 0.75| + 0.01 m; stop ≤
//     current + 2 dt; max |ω| ≤ current + 0.05.
// (e) A unit cube spinning flat about z at 5 rad/s, 300 steps. Bound: no one-step rise of energy (kinetic + m g z)
//     above 1e-4 × the starting kinetic energy (2.1e-4 J). X: worst rise ≤ current's + that.
// (f1) The L of tests/helpers/compounds.ts (density 500) resting on its bar, 600 steps. Bounds: drift < 0.002 m,
//     |drop − 0.01| < 0.005 m, late speed and |ω| < 0.05. X: drift and height ≤ current + 0.001, late speed ≤ + 0.01.
// (f2) The L turned 30° about y, its lowest edge touching, at rest, falling over, 600 steps. Bounds: settled (late
//     speed < 0.02 m/s, |ω| < 0.2 rad/s), deepest point never below −0.05 m, energy never above its start + 1e-3 J.
//     X: energy rise ≤ current + 1e-3 J; deepest ≥ current − 0.01 m; late speed ≤ + 0.01; late |ω| ≤ + 0.05.
// (g) A unit cube flat on a 35° incline, μ 0.9 (> tan 35° = 0.70), given 3 rad/s about the cross-slope axis, 300 steps,
//     1/60 and 1/30. Bound: energy never above its start + 0.01 J. X: rise ≤ current + 0.01 J. Distance down the
//     slope reported, not bounded.
// sweep: the L turned 20°, 25°, 30°, 35°, 40°, 45° about y, its lowest point 0.5 mm into the floor raised by 0, 0.01,
//     0.02 or 0.03 m (24 starts), so the far corner's arrival moves across the step; 1/30 and 1/60, 600 steps. Bound
//     per run as (f2)'s depth. Decision rule for "the (f2) miss is timing, not the form", stated before the run:
//     supported if the two forms' miss counts over the 48 runs are within 3; refuted if start misses at least 4 more
//     than current (and, when current misses 4 or more, at least twice as many); otherwise inconclusive.
//
// History of the bounds and expectations (2026-12-05), wrong ones marked:
//   First round (current and start, the stop rule "stop after the first case with a missed bound"): (a)'s height
//   bound was |drop| < 0.02 m; both forms missed it (0.1106 m at 1/60, identical). It ignored the collision margin: a
//   contact row holds its points COLLISION_MARGIN (0.01 m, ref/body.ts) into each other at rest (manifold.ts
//   initialize, C0 += COLLISION_MARGIN). The replacement above (n × 0.01) was derived from that constant after the
//   first run, and accepted. (b) then missed its speed bound at 1/60 for both forms; the run stopped there.
//   Second round (four forms; stop only if start misses a bound current meets): it stopped at (f2) 1/30, start's
//   deepest −0.064 m against current's −0.021 m. (g) and the sweep ran after the stop was lifted.
//   Expectations, with the wrong ones marked:
//   - landings: start passes all; current misses all; mid and geometry pass at 1/60 and at v 2 and may miss at 1/30 by
//     0.01-0.05. (Wrong for mid and geometry: 0/48 each, up to +0.31 and +0.47.)
//   - (a): the four forms identical to round-off. (Right.)
//   - (b): the four forms alike; 1/60 at 10 iterations misses its speed bound for all. (Right for the miss; wrong
//     that they stay alike: geometry is worse than current at 1/30 and 10 iterations, mid misses at 1/60 and 20.)
//   - (c): current and geometry within the bound; start lags, the lag growing with dt; mid between. (Wrong: every
//     form passes, and start is nearest t* in every run; current and geometry tip earliest.)
//   - (d): every form passes, the same to 1e-6 m. (Wrong at 1/30: all four miss, the same 0.817 m.)
//   - (e): every form passes; spin-down near 0.196 s (I ω / (μ m g √2/2), four corner contacts). (Wrong at 1/60:
//     current, start and mid miss; the spin-down right at 1/60, 0.20 s.)
//   - (f1): identical. (Right, to 1e-5 m.)  (f2): all settle within the bounds. (Wrong: start misses depth at 1/30.)
//   - (g): every form within the bound; current tumbles farthest, start least. (Wrong on the order: geometry goes
//     farthest and current least, at both dt.)
//   - sweep: roughly equal counts, a few misses each at 1/30 and none at 1/60. (Wrong: current 26, start 15 of 48;
//     about half the runs miss at either dt.)
//
//   node --experimental-transform-types --no-warnings scripts/arm-forms-probe.ts check
//   node --experimental-transform-types --no-warnings scripts/arm-forms-probe.ts landings
//   node --experimental-transform-types --no-warnings scripts/arm-forms-probe.ts cases
//   node --experimental-transform-types --no-warnings scripts/arm-forms-probe.ts sweep
import { PENALTY_MIN, Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { qsub, rotate, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { axisAngle, L_PARTS, qmul, refCompound, turn } from '../tests/helpers/compounds.ts';

type V = number[];
type M = number[][];
const FORMS = ['current', 'start', 'mid', 'geometry'] as const;
type Form = (typeof FORMS)[number];
const MODE: { form: Form; massPenalty: boolean } = { form: 'current', massPenalty: false };
const G = 10, MU = 0.6, MARGIN = 0.01;

// ---- The overrides (this script only) ----

interface ContactState { rA: Float64Array; rB: Float64Array; C0: Float64Array; lambda: Float64Array; penalty: Float64Array }
interface ManifoldInternals {
  rolling: boolean;
  contacts: ContactState[];
  basis: Float64Array;
  bodyA: Rigid;
  bodyB: Rigid;
  solver: Solver;
  initialize(): boolean;
  evaluate(c: ContactState, alpha: number): void;
}
const proto = Manifold.prototype as unknown as ManifoldInternals;
const initialize = proto.initialize;
proto.initialize = function (this: ManifoldInternals): boolean {
  const found = initialize.call(this);
  if (MODE.massPenalty) {
    const m = Math.min(...[this.bodyA, this.bodyB].filter((b) => b && b.mass > 0).map((b) => b.mass));
    for (const c of this.contacts) if (c.lambda.every((x) => x === 0) && c.penalty.every((x) => x === PENALTY_MIN)) c.penalty.fill(m / (this.solver.dt * this.solver.dt));
  }
  return found;
};
const evaluate = proto.evaluate;
const half = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  const s = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1 : 1;
  const q = [0, 1, 2, 3].map((i) => s * a[i] + b[i]);
  const l = Math.hypot(...q);
  return q.map((x) => x / l);
};
const xA = vec3(), xB = vec3(), rA = vec3(), rB = vec3(), dqA = vec3(), dqB = vec3();
const keepA = new Float64Array(4), keepB = new Float64Array(4), keepC0 = vec3();
proto.evaluate = function (this: ManifoldInternals, c: ContactState, alpha: number): void {
  const A = this.bodyA, B = this.bodyB;
  if (MODE.form === 'mid' && !this.rolling) {
    keepA.set(A.initialAng);
    keepB.set(B.initialAng);
    A.initialAng.set(half(keepA, A.positionAng));
    B.initialAng.set(half(keepB, B.positionAng));
    this.rolling = true;
    try { evaluate.call(this, c, alpha); } finally { this.rolling = false; A.initialAng.set(keepA); B.initialAng.set(keepB); }
    return;
  }
  if (MODE.form === 'geometry' && !this.rolling) {
    if (this.solver.deepAlpha !== null || this.solver.depenetrationSpeed > 0 || alpha >= 1) throw new Error('geometry: needs deepAlpha off, no depenetrationSpeed, α < 1');
    const b = this.basis;
    transform(xA, A.positionLin, A.positionAng, c.rA);
    transform(xB, B.positionLin, B.positionAng, c.rB);
    rotate(rA, A.positionAng, c.rA);
    rotate(rB, B.positionAng, c.rB);
    qsub(dqA, A.positionAng, A.initialAng);
    qsub(dqB, B.positionAng, B.initialAng);
    keepC0.set(c.C0);
    const linA = [0, 1, 2].map((k) => A.positionLin[k] - A.initialLin[k]);
    const linB = [0, 1, 2].map((k) => B.positionLin[k] - B.initialLin[k]);
    for (let i = 0; i < 3; i++) {
      const l = [b[3 * i], b[3 * i + 1], b[3 * i + 2]];
      const d = (v: ArrayLike<number>) => l[0] * v[0] + l[1] * v[1] + l[2] * v[2];
      const cr = (r: ArrayLike<number>) => [r[1] * l[2] - r[2] * l[1], r[2] * l[0] - r[0] * l[2], r[0] * l[1] - r[1] * l[0]];
      const jdx = d(linA) - d(linB) + d3(cr(rA), dqA) - d3(cr(rB), dqB);
      const geo = d([xA[0] - xB[0], xA[1] - xB[1], xA[2] - xB[2]]) + (i === 0 ? MARGIN : 0);
      c.C0[i] = (geo - alpha * keepC0[i] - jdx) / (1 - alpha);
    }
    try { evaluate.call(this, c, alpha); } finally { c.C0.set(keepC0); }
    return;
  }
  evaluate.call(this, c, alpha);
};

// ---- Helpers ----

const d3 = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const dot = (a: V, b: V) => a.reduce((s, x, i) => s + x * b[i], 0);
const add = (a: V, b: V) => a.map((x, i) => x + b[i]);
const sub = (a: V, b: V) => a.map((x, i) => x - b[i]);
const scale = (a: V, k: number) => a.map((x) => x * k);
const crossV = (a: V, b: V) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function rotM(q: V): M {
  const [x, y, z, w] = q;
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
const mulMV = (m: M, v: V) => m.map((row) => dot(row, v));
const mulMM = (a: M, b: M) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
const transpose = (a: M) => [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[j][i]));
function inv3(a: M): M {
  const [[a0, a1, a2], [b0, b1, b2], [c0, c1, c2]] = a;
  const d = a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
  return [[(b1 * c2 - b2 * c1) / d, (a2 * c1 - a1 * c2) / d, (a1 * b2 - a2 * b1) / d], [(b2 * c0 - b0 * c2) / d, (a0 * c2 - a2 * c0) / d, (a2 * b0 - a0 * b2) / d], [(b0 * c1 - b1 * c0) / d, (a1 * c0 - a0 * c1) / d, (a0 * b1 - a1 * b0) / d]];
}
const skew = (r: V): M => [[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]];
const worldInertia = (q: V, mom: V): M => { const R = rotM(q); return mulMM(mulMM(R, [[mom[0], 0, 0], [0, mom[1], 0], [0, 0, mom[2]]]), transpose(R)); };
const kinetic = (m: number, mom: V, q: V, v: V, w: V) => 0.5 * m * dot(v, v) + 0.5 * dot(w, mulMV(worldInertia(q, mom), w));
const energy = (b: Rigid) => kinetic(b.mass, [...b.moment], [...b.positionAng], [...b.velocityLin], [...b.velocityAng]) + b.mass * G * b.positionLin[2];
type Shaped = Rigid & { shape?: { children: readonly { position: Iterable<number>; rotation: Iterable<number>; size?: Iterable<number> }[] } };
function corners(body: Shaped, pos: V = [...body.positionLin], q: V = [...body.positionAng]): V[] {
  const boxes = body.shape ? body.shape.children.map((c) => ({ c: [...c.position], r: [...c.rotation], s: [...(c.size ?? [0, 0, 0])] })) : [{ c: [0, 0, 0], r: [0, 0, 0, 1], s: [...body.size] }];
  const out: V[] = [];
  for (const b of boxes) for (let k = 0; k < 8; k++) {
    const l = [(k & 1 ? 0.5 : -0.5) * b.s[0], (k & 2 ? 0.5 : -0.5) * b.s[1], (k & 4 ? 0.5 : -0.5) * b.s[2]];
    out.push(add(pos, turn(q, add(b.c, turn(b.r, l)))));
  }
  return out;
}
const lowest = (b: Shaped) => Math.min(...corners(b).map((c) => c[2]));
function world(dt: number, its = 10, mu = MU, gravity = G, floor = 40): Solver {
  const s = new Solver();
  s.stepStartArms = MODE.form === 'start';
  s.dt = dt;
  s.gravity = -gravity;
  s.iterations = its;
  new Rigid(s, [floor, floor, 1], 0, mu, [0, 0, -0.5]);
  return s;
}
const cube = (s: Solver, p: V, v: V = [0, 0, 0], mu = MU) => new Rigid(s, [1, 1, 1], 1, mu, p, v);
/** Steps, then: largest horizontal drift, largest |drop − layers × margin|, largest |drop|, late speed and |ω|. */
function settle(bodies: Rigid[], s: Solver, steps: number, layers: number[]) {
  const start = bodies.map((b) => [...b.positionLin]);
  let lateSpeed = 0, lateOmega = 0;
  for (let k = 1; k <= steps; k++) {
    s.step();
    if (k > steps - 60) for (const b of bodies) { lateSpeed = Math.max(lateSpeed, Math.hypot(...b.velocityLin)); lateOmega = Math.max(lateOmega, Math.hypot(...b.velocityAng)); }
  }
  let drift = 0, height = 0, drop = 0;
  bodies.forEach((b, i) => {
    drift = Math.max(drift, Math.hypot(b.positionLin[0] - start[i][0], b.positionLin[1] - start[i][1]));
    height = Math.max(height, Math.abs(start[i][2] - b.positionLin[2] - layers[i] * MARGIN));
    drop = Math.max(drop, Math.abs(start[i][2] - b.positionLin[2]));
  });
  return { drift, height, drop, lateSpeed, lateOmega };
}

// ---- The landings (as scripts/landing-probe.ts, its sticking answer) ----

const POSES: Record<string, V> = { flat: [0, 0, 0, 1], edge: axisAngle([0, 1, 0], Math.PI / 6), corner: qmul(axisAngle([1, 0, 0], (20 * Math.PI) / 180), axisAngle([0, 1, 0], Math.PI / 6)) };
function sticking(m: number, mom: V, pos: V, q: V, cs: V[], v: number): number {
  const low = Math.min(...cs.map((c) => c[2]));
  const at = cs.filter((c) => c[2] < low + 1e-6);
  const r = sub(scale(at.reduce((s, c) => add(s, c), [0, 0, 0]), 1 / at.length), pos), n = [0, 0, 1];
  const Ii = inv3(worldInertia(q, mom)), SIS = mulMM(mulMM(skew(r), Ii), skew(r));
  const K = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 / m : 0) - SIS[i][j]));
  const u0 = [0, 0, -v];
  let J = mulMV(inv3(K), scale(u0, -1));
  if (Math.hypot(J[0], J[1]) > MU * J[2]) {
    const Jf = scale(n, v / dot(n, mulMV(K, n)));
    const uf = add(u0, mulMV(K, Jf)), st = Math.hypot(uf[0], uf[1]);
    const d = sub(n, [(MU * uf[0]) / st, (MU * uf[1]) / st, 0]);
    J = scale(d, v / dot(n, mulMV(K, d)));
  }
  return kinetic(m, mom, q, add(u0, scale(J, 1 / m)), mulMV(Ii, crossV(r, J))) / (0.5 * m * v * v);
}
function landing(shape: string, pose: string, v: number, dt: number, its: number, entry: string, bfi = true) {
  const s = world(dt, its, MU, 0, 10);
  s.bodyFrameInertia = bfi;
  let body: Shaped;
  if (shape === 'box') {
    body = new Rigid(s, [0.6, 0.2, 0.2], 500, MU, [0, 0, 1], [0, 0, -v]);
    body.positionAng.set(POSES[pose]);
  } else body = refCompound(s, L_PARTS, { density: 500, friction: MU, position: [0, 0, 1], rotation: POSES[pose], velocity: [0, 0, -v] });
  body.positionLin[2] += (entry === 'late' ? 0.5 * v * dt : -0.0005) - lowest(body);
  const answer = pose === 'flat' ? 0 : sticking(body.mass, [...body.moment], [...body.positionLin], [...body.positionAng], corners(body), v);
  for (let k = 0; k < (entry === 'late' ? 2 : 1); k++) s.step();
  const kept = kinetic(body.mass, [...body.moment], [...body.positionAng], [...body.velocityLin], [...body.velocityAng]) / (0.5 * body.mass * v * v);
  return { kept, answer, lowest: lowest(body), omega: Math.hypot(...body.velocityAng) };
}

// ---- (c)'s rigid answer ----

const pivot = (() => {
  const d = 1 / Math.SQRT2, Ie = 2 / 3, h = 1e-5;
  const acc = (th: number) => (G * d * Math.sin(th)) / Ie;
  let th = (5 * Math.PI) / 180, om = 0, t = 0, need = 0;
  while (th < (40 * Math.PI) / 180) {
    const k1 = [om, acc(th)], k2 = [om + (h / 2) * k1[1], acc(th + (h / 2) * k1[0])], k3 = [om + (h / 2) * k2[1], acc(th + (h / 2) * k2[0])], k4 = [om + h * k3[1], acc(th + h * k3[0])];
    th += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    om += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    t += h;
    // The centre relative to the edge (d sin θ, d cos θ): a_x = d(θ'' cos θ − θ'² sin θ), a_z = d(−θ'' sin θ − θ'² cos θ)
    const al = acc(th);
    need = Math.max(need, Math.abs(d * (al * Math.cos(th) - om * om * Math.sin(th))) / (G + d * (-al * Math.sin(th) - om * om * Math.cos(th))));
  }
  return { t, need, mu: Math.max(MU, 1.2 * need) };
})();

// ---- The cases ----

type Res = Record<string, number>;
interface Case { variants: { dt: number; its: number }[]; run(dt: number, its: number): Res; bound(r: Res, dt: number): (string | false)[]; noWorse(r: Res, c: Res, dt: number): (string | false)[] }
const at10 = [{ dt: 1 / 60, its: 10 }, { dt: 1 / 30, its: 10 }];
const restBound = (drift: number, height: number) => (r: Res) => [r.drift >= drift && 'drift', r.height >= height && 'height', r.lateSpeed >= 0.05 && 'speed', r.lateOmega >= 0.05 && 'omega'];
const restWorse = (r: Res, c: Res) => [r.drift > c.drift + 0.002 && 'drift', r.height > c.height + 0.002 && 'height', r.lateSpeed > c.lateSpeed + 0.01 && 'speed', r.lateOmega > c.lateOmega + 0.01 && 'omega'];
const CASES: Record<string, Case> = {
  a: {
    variants: at10,
    run(dt, its) {
      const s = world(dt, its);
      const bs = Array.from({ length: 10 }, (_, i) => cube(s, [0, 0, 0.5 + i]));
      return settle(bs, s, 600, bs.map((_, i) => i + 1));
    },
    bound: restBound(0.01, 0.02),
    noWorse: restWorse,
  },
  b: {
    variants: [10, 20, 40].flatMap((its) => [{ dt: 1 / 60, its }, { dt: 1 / 30, its }]),
    run(dt, its) {
      const s = world(dt, its);
      const bs: Rigid[] = [];
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) bs.push(cube(s, [i - 1, j - 1, 0.5 + k]));
      return settle(bs, s, 600, bs.map((_, i) => (i % 3) + 1));
    },
    bound: restBound(0.01, 0.02),
    noWorse: restWorse,
  },
  c: {
    variants: [10, 40].flatMap((its) => [{ dt: 1 / 60, its }, { dt: 1 / 30, its }]),
    run(dt, its) {
      const s = world(dt, its, pivot.mu);
      const b = cube(s, [0, 0, 1], [0, 0, 0], pivot.mu);
      b.positionAng.set(axisAngle([0, 1, 0], (50 * Math.PI) / 180));
      b.positionLin[2] -= lowest(b);
      const cs = corners(b), low = Math.min(...cs.map((c) => c[2]));
      const local = cs.map((c, i) => [c[2], i]).filter(([z]) => z < low + 1e-9).map(([, i]) => [i & 1 ? 0.5 : -0.5, i & 2 ? 0.5 : -0.5, i & 4 ? 0.5 : -0.5]);
      const edge = () => { const ps = local.map((l) => add([...b.positionLin], turn([...b.positionAng], l))); return [0, 1, 2].map((k) => (ps[0][k] + ps[1][k]) / 2); };
      const theta = () => { const p = edge(); return Math.atan2(Math.hypot(b.positionLin[0] - p[0], b.positionLin[1] - p[1]), b.positionLin[2] - p[2]); };
      const p0 = edge(), e0 = energy(b), target = (40 * Math.PI) / 180;
      let prev = theta(), t = NaN, slip = 0, depth = 0, rise = 0;
      for (let k = 1; k <= 600 && Number.isNaN(t); k++) {
        s.step();
        const th = theta(), p = edge();
        slip = Math.max(slip, Math.hypot(p[0] - p0[0], p[1] - p0[1]));
        depth = Math.max(depth, -p[2]);
        rise = Math.max(rise, energy(b) - e0);
        if (th >= target) t = (k - 1 + (target - prev) / (th - prev)) * dt;
        prev = th;
      }
      return { t, err: t - pivot.t, slip, depth, rise };
    },
    bound: (r, dt) => [!(Math.abs(r.err) <= Math.max(2 * dt, 0.05 * pivot.t)) && 'time', r.slip >= 0.02 && 'slip', r.depth >= 0.02 && 'depth', r.rise > 1e-3 && 'energy'],
    noWorse: (r, c, dt) => [!(Math.abs(r.err) <= Math.abs(c.err) + dt) && 'time', r.slip > c.slip + 0.005 && 'slip', r.rise > c.rise + 1e-3 && 'energy'],
  },
  d: {
    variants: at10,
    run(dt, its) {
      const s = world(dt, its);
      const b = cube(s, [0, 0, 0.5], [3, 0, 0]);
      let stop = NaN, maxOmega = 0;
      for (let k = 1; k <= Math.ceil(1.5 / dt); k++) {
        s.step();
        maxOmega = Math.max(maxOmega, Math.hypot(...b.velocityAng));
        if (Number.isNaN(stop) && Math.hypot(...b.velocityLin) < 0.01) stop = k * dt;
      }
      return { distance: b.positionLin[0], stop, maxOmega };
    },
    bound: (r, dt) => [!(r.distance > 0.7125 && r.distance < 0.7875) && 'distance', !(r.stop <= 0.5 + 6 * dt) && 'stop', r.maxOmega >= 0.1 && 'omega'],
    noWorse: (r, c, dt) => [Math.abs(r.distance - 0.75) > Math.abs(c.distance - 0.75) + 0.01 && 'distance', !(r.stop <= c.stop + 2 * dt) && 'stop', r.maxOmega > c.maxOmega + 0.05 && 'omega'],
  },
  e: {
    variants: at10,
    run(dt, its) {
      const s = world(dt, its);
      const b = cube(s, [0, 0, 0.5]);
      b.velocityAng.set([0, 0, 5]);
      let e = energy(b), worstRise = 0, stop = NaN;
      for (let k = 1; k <= 300; k++) {
        s.step();
        const e1 = energy(b);
        worstRise = Math.max(worstRise, e1 - e);
        e = e1;
        if (Number.isNaN(stop) && Math.abs(b.velocityAng[2]) < 0.01) stop = k * dt;
      }
      return { worstRise, stop };
    },
    bound: (r) => [r.worstRise > 1e-4 * (25 / 12) && 'energy'],
    noWorse: (r, c) => [r.worstRise > c.worstRise + 1e-4 * (25 / 12) && 'energy'],
  },
  f1: {
    variants: at10,
    run(dt, its) {
      const s = world(dt, its);
      const b = refCompound(s, L_PARTS, { density: 500, friction: MU, position: [0, 0, 1] });
      b.positionLin[2] -= lowest(b) + 0.0005;
      return settle([b], s, 600, [1]);
    },
    bound: restBound(0.002, 0.005),
    noWorse: (r, c) => [r.drift > c.drift + 0.001 && 'drift', r.height > c.height + 0.001 && 'height', r.lateSpeed > c.lateSpeed + 0.01 && 'speed'],
  },
  f2: {
    variants: at10,
    run: (dt, its) => fallOver(dt, its, 30, 0),
    bound: (r) => [r.lateSpeed >= 0.02 && 'speed', r.lateOmega >= 0.2 && 'omega', r.deepest <= -0.05 && 'depth', r.rise > 1e-3 && 'energy'],
    noWorse: (r, c) => [r.rise > c.rise + 1e-3 && 'energy', r.deepest < c.deepest - 0.01 && 'depth', r.lateSpeed > c.lateSpeed + 0.01 && 'speed', r.lateOmega > c.lateOmega + 0.05 && 'omega'],
  },
  g: {
    variants: at10,
    run(dt, its) {
      const s = new Solver();
      s.stepStartArms = MODE.form === 'start';
      s.dt = dt;
      s.gravity = -G;
      s.iterations = its;
      const a = (35 * Math.PI) / 180, q = axisAngle([0, 1, 0], a);
      const n = [Math.sin(a), 0, Math.cos(a)], down = [Math.cos(a), 0, -Math.sin(a)];
      const slope = new Rigid(s, [400, 6, 1], 0, 0.9, add(scale(n, -0.5), scale(down, 195)));
      slope.positionAng.set(q);
      const b = new Rigid(s, [1, 1, 1], 1, 0.9, scale(n, 0.5 - 0.0005));
      b.positionAng.set(q);
      b.velocityAng.set([0, 3, 0]);
      const p0 = [...b.positionLin], e0 = energy(b);
      let rise = 0;
      for (let k = 1; k <= 300; k++) { s.step(); rise = Math.max(rise, energy(b) - e0); }
      return { distance: dot(sub([...b.positionLin], p0), down), rise, speed: Math.hypot(...b.velocityLin), omega: Math.hypot(...b.velocityAng) };
    },
    bound: (r) => [r.rise > 0.01 && 'energy'],
    noWorse: (r, c) => [r.rise > c.rise + 0.01 && 'energy'],
  },
};

/** The L turned `tilt`° about y, its lowest point 0.5 mm into the floor raised by `h`, at rest, 600 steps. */
function fallOver(dt: number, its: number, tilt: number, h: number): Res {
  const s = world(dt, its);
  const b = refCompound(s, L_PARTS, { density: 500, friction: MU, position: [0, 0, 1], rotation: axisAngle([0, 1, 0], (tilt * Math.PI) / 180) });
  b.positionLin[2] += -0.0005 + h - lowest(b);
  const e0 = energy(b);
  let rise = 0, deepest = 0, lateSpeed = 0, lateOmega = 0;
  for (let k = 1; k <= 600; k++) {
    s.step();
    rise = Math.max(rise, energy(b) - e0);
    deepest = Math.min(deepest, lowest(b));
    if (k > 540) { lateSpeed = Math.max(lateSpeed, Math.hypot(...b.velocityLin)); lateOmega = Math.max(lateOmega, Math.hypot(...b.velocityAng)); }
  }
  return { rise, deepest, lateSpeed, lateOmega };
}

const r4 = (x: number) => (Number.isFinite(x) ? Number(x.toPrecision(4)) : x);
const hz = (dt: number) => `1/${Math.round(1 / dt)}`;
const part = process.argv[2];
if (part === 'check') {
  for (const pose of ['flat', 'edge']) for (const dt of [1 / 30, 1 / 60]) for (const form of FORMS) {
    MODE.form = form;
    const r = landing('box', pose, 8, dt, 160, 'touching');
    console.log(`box ${pose} v 8 ${hz(dt)} touching 160 its ${form.padEnd(8)} kept ${r.kept.toFixed(6)} (answer ${r.answer.toFixed(3)}), |ω| ${r.omega.toFixed(3)}, lowest point ${r.lowest.toFixed(5)}`);
  }
  MODE.form = 'current';
} else if (part === 'landings') {
  for (const [its, mass] of [[160, false], [10, true]] as const) {
    const cells: string[] = [];
    for (const form of FORMS) {
      Object.assign(MODE, { form, massPenalty: mass });
      let pass = 0, n = 0, worst = 0;
      for (const shape of ['box', 'L']) for (const pose of ['edge', 'corner']) for (const v of [2, 5, 8]) for (const dt of [1 / 30, 1 / 60]) for (const entry of ['late', 'touching']) {
        const r = landing(shape, pose, v, dt, its, entry);
        n++;
        if (Math.abs(r.kept - r.answer) <= 0.005) pass++;
        if (Math.abs(r.kept - r.answer) > Math.abs(worst)) worst = r.kept - r.answer;
      }
      cells.push(`${form} ${pass}/${n} within 0.005 (worst ${worst >= 0 ? '+' : ''}${worst.toFixed(3)})`);
    }
    Object.assign(MODE, { form: 'current', massPenalty: false });
    console.log(`landings, ${its} its, penalty start ${mass ? 'm/dt²' : 'PENALTY_MIN'}, bodyFrameInertia on: ${cells.join('; ')}`);
  }
} else if (part === 'cases') {
  for (const name of (process.argv[3] ?? 'a,b,c,d,e,f1,f2,g').split(',')) {
    const c = CASES[name];
    for (const v of c.variants) {
      const res = {} as Record<Form, Res>;
      for (const form of FORMS) { MODE.form = form; res[form] = c.run(v.dt, v.its); }
      MODE.form = 'current';
      console.log(`(${name}) ${hz(v.dt)} ${v.its} its, penalty start PENALTY_MIN`);
      for (const form of FORMS) {
        const miss = c.bound(res[form], v.dt).filter(Boolean), worse = form === 'current' ? [] : c.noWorse(res[form], res.current, v.dt).filter(Boolean);
        console.log(`  ${form.padEnd(8)} ${miss.length ? 'MISS ' + miss.join('+') : 'pass'}${worse.length ? ' WORSE ' + worse.join('+') : ''} ${JSON.stringify(Object.fromEntries(Object.entries(res[form]).map(([k, x]) => [k, r4(x)])))}`);
      }
      const startOnly = c.bound(res.start, v.dt).filter((m) => m && !c.bound(res.current, v.dt).includes(m));
      if (startOnly.length) console.log(`  start misses ${startOnly.join(', ')}, which current meets`);
    }
  }
} else if (part === 'sweep') {
  const misses: Record<string, number> = { current: 0, start: 0 };
  for (const dt of [1 / 30, 1 / 60]) for (const form of ['current', 'start'] as const) {
    MODE.form = form;
    const runs: string[] = [];
    let miss = 0, sum = 0;
    for (const tilt of [20, 25, 30, 35, 40, 45]) for (const h of [0, 0.01, 0.02, 0.03]) {
      const { deepest } = fallOver(dt, 10, tilt, h);
      if (deepest <= -0.05) miss++;
      sum += deepest;
      runs.push(`${tilt}°/${h}: ${deepest.toFixed(3)}${deepest <= -0.05 ? '*' : ''}`);
    }
    misses[form] += miss;
    console.log(`${hz(dt)} ${form.padEnd(7)} misses ${miss}/24, mean deepest ${(sum / 24).toFixed(4)}: ${runs.join(', ')}`);
  }
  MODE.form = 'current';
  const c = misses.current, s = misses.start;
  const verdict = Math.abs(s - c) <= 3 ? 'supported' : s >= c + 4 && (c < 4 || s >= 2 * c) ? 'refuted' : 'inconclusive';
  console.log(`misses over 48: current ${c}, start ${s}: "timing, not the form" ${verdict} by the rule in the header`);
} else {
  console.log('parts: check, landings, cases [a,b,c,d,e,f1,f2,g], sweep');
}
process.exit(0);
