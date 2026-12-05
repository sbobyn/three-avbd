// A controlled landing (STE-3762; docs/FINDINGS.md 2026-12-05 "A landing on an edge keeps too much energy"): one body
// landing on a flat fixed floor, away from any pour, against the no-bounce rigid-body answer. The CPU reference
// (src/avbd3d/ref, z up) builds the scene and the GPU is seeded from it (part `world`: World, y up). M4 Max only.
// Step-start arms are the reference's opt-in Solver.stepStartArms (since 2026-12-05; this script used an override of
// its own before, and prints the same figures with the option); the penalty start below is still an override.
//
// Bodies: a box 0.6 × 0.2 × 0.2 and the L compound of tests/helpers/compounds.ts (a 0.6 × 0.2 × 0.2 bar and a
// 0.2 × 0.2 × 0.4 post), density 500, friction 0.6 (the floor's too: the pair's √(0.6 · 0.6) = 0.6). Gravity 0, so a
// landing at v is a landing at v and the answer below is exact (no impulse from gravity in the step).
// Poses: flat (identity); edge (turned 30° about y: the lowest two corners make a horizontal edge along y; planar);
// corner (30° about y, then 20° about x: one lowest corner, the principal axes off the world's).
// Entry: late (the lowest point v·dt/2 above the floor: step 1 has no contact and ends v·dt/2 deep, step 2 is the
// landing step, its contact made already deep, as in the pour) or touching (the lowest point 0.5 mm into the floor at
// the start: the contact exists from step 1, the landing step).
// Measured after the landing step and the two after it: kinetic energy as a fraction of ½ m v² (½ m v² + ½ ωᵀ I_w ω,
// I_w = R diag(moments) Rᵀ at the body's current turn: the true energy, whatever inertia the solver used), |ω|, and
// the lowest point's depth.
//
// The no-bounce rigid-body answer (Newton's restitution 0 at the contact, Coulomb friction μ = 0.6), from the pose at
// arrival: r = p − c (the contact point less the centre of mass; for the edge the edge's midpoint, for the corner the
// corner), n = z, u0 = v0 + ω0 × r = (0, 0, −v) (ω0 = 0), K = (1/m) 1 − [r]× I_w⁻¹ [r]×.
//   sticking:     J = K⁻¹ (−u0)                       (used when |J_t| ≤ μ J_n)
//   sliding:      J = J_n (n − μ ŝ), J_n = v / (nᵀ K (n − μ ŝ)), ŝ the direction the contact point would slide with no
//                 friction (that solution's tangential velocity; assumed not to reverse during the impact)
//   frictionless: J = (v / nᵀ K n) n                   (the most a no-bounce landing can keep)
//   flat:         0                                   (a face under the centre of mass takes any torque)
//   after: v' = v0 + J/m, ω' = I_w⁻¹ (r × J), kept = (½ m v'² + ½ ω'ᵀ I_w ω') / (½ m v²).
//
// The two settings of the reference contact row (src/avbd3d/ref/manifold.ts) the parts compare:
//   arms start:  Solver.stepStartArms (opt-in): evaluate() takes every contact's lever arms at the step-start
//                rotation (bodyA.initialAng), as it already does for capsule and sphere contacts; the stick anchors
//                are kept as without it. The default takes a box's arms at the current one.
//   penalty m/dt²: a script-only override, NOT solver behaviour: after Manifold.initialize, a new contact (λ 0 and penalty at PENALTY_MIN after the warm start)
//                starts every row at the lighter body's m/dt², as the GPU's massPenalty does.
//
//   landing [out.jsonl]   the controlled case: box and L × flat, edge, corner × v 2, 5, 8 × dt 1/30, 1/60 × late,
//         touching × bodyFrameInertia off, on × 10, 40, 160 iterations × four solvers: ref; gpu (GpuSolver3D as a
//         World runs it: matchNearest, faceBias, reuseContacts, startAtRest, massPenalty on); gpu+ccd (the same,
//         ccdMinSpeed 0.08/dt as `ccd: true`); gpu-reflags (those five off, as the seeded single-step tests run it).
//         Filters (environment, comma lists): SHAPES, POSES, SPEEDS, HZ, ITS, SOLVERS. Each run to out.jsonl if given.
//         SOLVERS may also name gpu+ccd+turn (not in the default list): gpu+ccd with GpuSolverOptions.ccdTurnCompounds
//         (STE-3746). Stated before its first run (2026-12-05, bound 7, logged): the L's edge and corner landings at
//         v 8, 1/30 keep at most the sticking answer (edge 0.191) with it, as the box does with the turn check
//         (0.198-0.204 against 0.330), and land less deep than gpu+ccd.
//           SHAPES=L POSES=edge,corner SPEEDS=8 HZ=30 ITS=10 SOLVERS=gpu+ccd,gpu+ccd+turn node ... landing-probe.ts landing
//   sweep   ref, 160 iterations, bodyFrameInertia off: box and L × edge, corner × v 5, 8 × dt 1/30 to 1/480.
//   arms    ref, arms at the current rotation (the default) and at the step start (the override): box and L × flat,
//         edge, corner × v 2, 5, 8 × dt 1/30, 1/60 × 10, 160 iterations × bodyFrameInertia off, on.
//   penalty ref: arms current and start × penalty start PENALTY_MIN (the default) and m/dt² (the override): at 160
//         iterations, box × edge, corner × v 5 × dt 1/240, 1/480, touching (the residual at 1/480); then at 10
//         iterations, bodyFrameInertia on, box and L × edge, corner × v 2, 5, 8 × dt 1/30, 1/60 × late, touching.
//   world   World (y up, GPU defaults, 10 iterations, dt 1/60) with the compounds page's L (lBlock): a box floor and a
//         flat heightfield (`solidHeightfields` 'columns' and true) × edge (30° about z) and corner (then 20° about
//         x) × v 2, 5, 7.68, 10 × late, touching × gravity on, off.
//
// What each outcome would mean (stated 2026-12-05, before the first run of `landing`):
//   energy kept above the answer at every iteration count: the method or the contact row;
//   kept only at 10 iterations (40 and 160 near the answer): convergence;
//   kept only when the contact is late (touching near the answer): first-contact handling;
//   kept on the GPU but not on the reference: a GPU difference (gpu-reflags then says whether the GPU's own flags);
//   kept with bodyFrameInertia off but not on (the corner pose): the world-axis inertia.
// Expectations, stated before each run (2026-12-05), wrong ones marked:
//   landing: both solvers keep more than the answer at 10 iterations and come near it at 160 (a new contact's penalty
//     starts low and ramps within the step); late keeps more than touching; the GPU nearer the answer than the
//     reference at 10 (massPenalty); bodyFrameInertia matters only for the corner. (Wrong: 40 and 160 agree and keep
//     more than the sticking answer, sometimes more than the frictionless one; late and touching keep the same;
//     gpu-reflags equals the reference and the GPU's flags lower the energy kept at 10. Right: the inertia frame
//     matters only for the corner.)
//   world: if the heightfield keeps much more than the box floor, the excess comes from the heightfield contact path.
//     (It does not: the same numbers, except a late edge landing at v ≥ 7.68, which keeps less on a heightfield.)
//   sweep: if the excess comes from the linearized row and a large turn in one step, the energy kept falls towards
//     the sticking answer as dt shrinks; if it stays above it at 1/480, the row does not dissipate enough. (Right
//     from 1/30 to 1/240, the excess about halving with dt; at 1/480 it comes back, which the next two parts address.)
//   arms: if the arms at the current rotation are the leak, the energy kept at 1/30 falls to the sticking answer with
//     the arms at the step start. (Right: the answer to three decimals with bodyFrameInertia on; the corner 0.305
//     against 0.318 with it off, the world-axis inertia.)
//   penalty: if the 1/480 residual is the penalty growing too slowly against m/dt² (the reference starts a new contact
//     at PENALTY_MIN = 1 and ramps it by βLin·|C| an iteration), starting it at m/dt² removes it. (Right.) The
//     10-iteration runs were added after `arms` showed the reference at 10 iterations far above the answer with
//     either arms; no expectation was written for them before they ran.
//
//   node --experimental-transform-types --no-warnings scripts/landing-probe.ts landing
//   node --experimental-transform-types --no-warnings scripts/landing-probe.ts sweep
//   node --experimental-transform-types --no-warnings scripts/landing-probe.ts arms
//   node --experimental-transform-types --no-warnings scripts/landing-probe.ts penalty
//   node --experimental-transform-types --no-warnings scripts/landing-probe.ts world
import { appendFileSync, writeFileSync } from 'node:fs';
import { KINDS } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { PENALTY_MIN, Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { composeCompound } from '../src/lib/compound.ts';
import { type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle, L_PARTS, qmul, refCompound, turn } from '../tests/helpers/compounds.ts';
import { device, skip } from '../tests-gpu/device.ts';

type V = number[];
type M = number[][];
const MU = 0.6, DENSITY = 500, BOX: V = [0.6, 0.2, 0.2];
const f = (x: number, d = 3) => x.toFixed(d);
const sub = (a: V, b: V) => a.map((x, i) => x - b[i]);
const add = (a: V, b: V) => a.map((x, i) => x + b[i]);
const scale = (a: V, k: number) => a.map((x) => x * k);
const dot = (a: V, b: V) => a.reduce((s, x, i) => s + x * b[i], 0);
const crossV = (a: V, b: V) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mulMV = (m: M, v: V) => m.map((row) => dot(row, v));
const mulMM = (a: M, b: M) => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
const transpose = (a: M) => [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[j][i]));
function inv3(a: M): M {
  const [[a0, a1, a2], [b0, b1, b2], [c0, c1, c2]] = a;
  const d = a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
  return [[(b1 * c2 - b2 * c1) / d, (a2 * c1 - a1 * c2) / d, (a1 * b2 - a2 * b1) / d], [(b2 * c0 - b0 * c2) / d, (a0 * c2 - a2 * c0) / d, (a2 * b0 - a0 * b2) / d], [(b0 * c1 - b1 * c0) / d, (a1 * c0 - a0 * c1) / d, (a0 * b1 - a1 * b0) / d]];
}
const skew = (r: V): M => [[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]];
function rotM(q: V): M {
  const [x, y, z, w] = q;
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
const worldInertia = (q: V, moments: V): M => { const R = rotM(q); return mulMM(mulMM(R, [[moments[0], 0, 0], [0, moments[1], 0], [0, 0, moments[2]]]), transpose(R)); };
const kinetic = (m: number, moments: V, q: V, v: V, w: V) => 0.5 * m * dot(v, v) + 0.5 * dot(w, mulMV(worldInertia(q, moments), w));

interface Answer { kept: number; keptFrictionless: number; omega: number; omegaFrictionless: number; mode: string }
/**
 * The no-bounce answer (see the header) for a body of mass m and principal moments `moments` at pose (pos, q), its
 * corners `cs`, arriving at v (m/s) along −up (`up` the floor's normal axis); the contact point is the mean of its
 * lowest corners (an edge's midpoint, or one corner). `flat`: a face lands, the answer 0.
 */
function answer(m: number, moments: V, pos: V, q: V, cs: V[], v: number, up: number, flat = false): Answer {
  const height = (c: V) => c[up];
  const low = Math.min(...cs.map(height));
  const at = cs.filter((c) => height(c) < low + 1e-6);
  if (flat) return { kept: 0, keptFrictionless: 0, omega: 0, omegaFrictionless: 0, mode: 'face' };
  const p = scale(at.reduce((s, c) => add(s, c), [0, 0, 0]), 1 / at.length);
  const r = sub(p, pos);
  const n = [0, 0, 0];
  n[up] = 1;
  const Iw = worldInertia(q, moments), Ii = inv3(Iw);
  const SIS = mulMM(mulMM(skew(r), Ii), skew(r));
  const K = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 / m : 0) - SIS[i][j]));
  const u0 = scale(n, -v);
  const after = (J: V) => {
    const v1 = add(u0, scale(J, 1 / m));
    const w1 = mulMV(Ii, crossV(r, J));
    return { kept: kinetic(m, moments, q, v1, w1) / (0.5 * m * v * v), omega: Math.hypot(...w1) };
  };
  const tangential = (u: V) => sub(u, scale(n, dot(u, n)));
  const Jf = scale(n, v / dot(n, mulMV(K, n)));
  const fr = after(Jf);
  let J = mulMV(inv3(K), scale(u0, -1)), mode = 'sticking';
  if (Math.hypot(...tangential(J)) > MU * dot(J, n)) {
    // The frictionless solution's tangential contact velocity gives the slide direction
    const ut = tangential(add(u0, mulMV(K, Jf)));
    const st = Math.hypot(...ut);
    const d = sub(n, st > 0 ? scale(ut, MU / st) : [0, 0, 0]);
    J = scale(d, v / dot(n, mulMV(K, d)));
    mode = 'sliding';
  }
  const res = after(J);
  return { kept: res.kept, keptFrictionless: fr.kept, omega: res.omega, omegaFrictionless: fr.omega, mode };
}

// ---- The reference scene (z up) and the script-only overrides ----

const OVERRIDE = { armsAtStart: false, massPenalty: false };
type ContactState = { lambda: Float64Array; penalty: Float64Array };
const initialize = Manifold.prototype.initialize;
Manifold.prototype.initialize = function (this: Manifold): boolean {
  const found = initialize.call(this);
  const self = this as unknown as { contacts: ContactState[]; bodyA: Rigid | null; bodyB: Rigid; solver: Solver };
  if (OVERRIDE.massPenalty) {
    const m = Math.min(...[self.bodyA, self.bodyB].filter((b): b is Rigid => !!b && b.mass > 0).map((b) => b.mass));
    for (const c of self.contacts) if (c.lambda.every((x) => x === 0) && c.penalty.every((x) => x === PENALTY_MIN)) c.penalty.fill(m / (self.solver.dt * self.solver.dt));
  }
  return found;
};

const POSES: Record<string, V> = { flat: [0, 0, 0, 1], edge: axisAngle([0, 1, 0], Math.PI / 6), corner: qmul(axisAngle([1, 0, 0], (20 * Math.PI) / 180), axisAngle([0, 1, 0], Math.PI / 6)) };
type Shaped = Rigid & { shape?: { children: readonly { position: Iterable<number>; rotation: Iterable<number>; size?: Iterable<number> }[] } };

/** The body's corners in the world: the box's 8, or every child box's 8 (children in the principal frame). */
function corners(body: Shaped, pos: V, q: V): V[] {
  const boxes = body.shape ? body.shape.children.map((c) => ({ c: [...c.position], r: [...c.rotation], s: [...(c.size ?? [0, 0, 0])] })) : [{ c: [0, 0, 0], r: [0, 0, 0, 1], s: [...body.size] }];
  const out: V[] = [];
  for (const b of boxes) for (let k = 0; k < 8; k++) {
    const local = [(k & 1 ? 0.5 : -0.5) * b.s[0], (k & 2 ? 0.5 : -0.5) * b.s[1], (k & 4 ? 0.5 : -0.5) * b.s[2]];
    out.push(add(pos, turn(q, add(b.c, turn(b.r, local)))));
  }
  return out;
}

function build(shape: string, pose: string, v: number, dt: number, it: number, entry: string, bfi: boolean) {
  const s = new Solver();
  s.gravity = 0;
  s.dt = dt;
  s.iterations = it;
  s.bodyFrameInertia = bfi;
  s.stepStartArms = OVERRIDE.armsAtStart;
  new Rigid(s, [10, 10, 1], 0, MU, [0, 0, -0.5]);
  const q = POSES[pose];
  let body: Shaped;
  if (shape === 'box') {
    body = new Rigid(s, BOX, DENSITY, MU, [0, 0, 1], [0, 0, -v]);
    body.positionAng.set(q);
  } else body = refCompound(s, L_PARTS, { density: DENSITY, friction: MU, position: [0, 0, 1], rotation: q, velocity: [0, 0, -v] });
  const low = Math.min(...corners(body, [...body.positionLin], [...body.positionAng]).map((c) => c[2]));
  body.positionLin[2] += (entry === 'late' ? 0.5 * v * dt : -0.0005) - low;
  return { s, body };
}

interface Row { step: number; kept: number; omega: number; depth: number }
/** One run: the landing step and the two after it. `gpuMode` null runs the reference. */
async function run(shape: string, pose: string, v: number, dt: number, it: number, entry: string, bfi: boolean, gpuMode: string | null) {
  const { s, body } = build(shape, pose, v, dt, it, entry, bfi);
  const m = body.mass, moments = [...body.moment];
  const exact = answer(m, moments, [...body.positionLin], [...body.positionAng], corners(body, [...body.positionLin], [...body.positionAng]), v, 2, pose === 'flat');
  const k = s.bodies.indexOf(body);
  let gpu: GpuSolver3D | null = null;
  if (gpuMode) {
    gpu = new GpuSolver3D(device!, s, { spatialSort: false, ...(bfi ? { bodyFrameInertia: true } : {}), ...(gpuMode === 'gpu+ccd+turn' ? { ccdTurnCompounds: true } : {}) });
    if (gpuMode === 'gpu+ccd' || gpuMode === 'gpu+ccd+turn') gpu.params.ccdMinSpeed = 0.08 / dt;
    if (gpuMode === 'gpu-reflags') Object.assign(gpu.params, { matchNearest: false, faceBias: false, reuseContacts: false, startAtRest: false, massPenalty: false });
  }
  const landing = entry === 'late' ? 2 : 1;
  const rows: Row[] = [];
  for (let step = 1; step <= landing + 2; step++) {
    let pos: V, q: V, vel: V, w: V;
    if (gpu) {
      gpu.step();
      const b = await gpu.readBodies();
      const o = gpu.gpuIndex(k) * BODY_FLOATS;
      [pos, q, vel, w] = [[...b.subarray(o + B_POS, o + B_POS + 3)], [...b.subarray(o + B_ROT, o + B_ROT + 4)], [...b.subarray(o + B_VEL, o + B_VEL + 3)], [...b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)]];
    } else {
      s.step();
      [pos, q, vel, w] = [[...body.positionLin], [...body.positionAng], [...body.velocityLin], [...body.velocityAng]];
    }
    if (step >= landing) rows.push({ step, kept: kinetic(m, moments, q, vel, w) / (0.5 * m * v * v), omega: Math.hypot(...w), depth: -Math.min(...corners(body, pos, q).map((c) => c[2])) });
  }
  gpu?.destroy();
  return { exact, rows };
}

const line = (rows: Row[]) => `kept ${rows.map((r) => f(r.kept)).join(' ')}; |ω| ${f(rows[0].omega, 2)}; depth ${rows.map((r) => f(r.depth)).join(' ')}`;
const answerText = (a: Answer) => `answer ${f(a.kept)} (${a.mode}, |ω| ${f(a.omega, 2)}), frictionless ${f(a.keptFrictionless)}`;
const only = <T extends string | number>(key: string, all: T[]): T[] => (process.env[key] ? process.env[key]!.split(',').map((x) => (typeof all[0] === 'number' ? Number(x) : x) as T) : all);
const needGpu = () => {
  if (!device) {
    console.log(`skipped: ${skip}`);
    process.exit(0);
  }
  const info = device.adapterInfo;
  console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
};

const part = process.argv[2];
if (part === 'landing') {
  needGpu();
  const out = process.argv[3];
  if (out) writeFileSync(out, '');
  const solvers = only('SOLVERS', ['ref', 'gpu', 'gpu+ccd', 'gpu-reflags']);
  for (const shape of only('SHAPES', ['box', 'L'])) for (const pose of only('POSES', Object.keys(POSES))) for (const v of only('SPEEDS', [2, 5, 8])) for (const hz of only('HZ', [30, 60])) for (const entry of ['late', 'touching']) for (const bfi of [false, true]) {
    let header = false;
    for (const it of only('ITS', [10, 40, 160])) for (const solver of solvers) {
      const r = await run(shape, pose, v, 1 / hz, it, entry, bfi, solver === 'ref' ? null : solver);
      if (!header) console.log(`${shape} ${pose} v ${v} 1/${hz} ${entry} bodyFrameInertia ${bfi ? 'on' : 'off'}: ${answerText(r.exact)}`);
      header = true;
      console.log(`  ${String(it).padStart(3)} iterations ${solver.padEnd(11)} ${line(r.rows)}`);
      if (out) appendFileSync(out, JSON.stringify({ shape, pose, v, hz, entry, bfi, it, solver, ...r }) + '\n');
    }
  }
} else if (part === 'sweep') {
  for (const shape of ['box', 'L']) for (const pose of ['edge', 'corner']) for (const v of [5, 8]) for (const hz of [30, 60, 120, 240, 480]) for (const entry of ['late', 'touching']) {
    const r = await run(shape, pose, v, 1 / hz, 160, entry, false, null);
    console.log(`${shape} ${pose} v ${v} 1/${hz} ${entry.padEnd(8)} ${line(r.rows)}; ${answerText(r.exact)}`);
  }
} else if (part === 'arms') {
  for (const bfi of [false, true]) for (const shape of ['box', 'L']) for (const pose of Object.keys(POSES)) for (const v of [2, 5, 8]) for (const hz of [30, 60]) for (const entry of ['late', 'touching']) for (const it of [10, 160]) {
    const current = await run(shape, pose, v, 1 / hz, it, entry, bfi, null);
    OVERRIDE.armsAtStart = true;
    const start = await run(shape, pose, v, 1 / hz, it, entry, bfi, null);
    OVERRIDE.armsAtStart = false;
    console.log(`${shape} ${pose} v ${v} 1/${hz} ${entry.padEnd(8)} ${String(it).padStart(3)} iterations bodyFrameInertia ${bfi ? 'on ' : 'off'}: ${answerText(current.exact)}`);
    console.log(`  arms current ${line(current.rows)}`);
    console.log(`  arms start   ${line(start.rows)}`);
  }
} else if (part === 'penalty') {
  for (const pose of ['edge', 'corner']) for (const hz of [240, 480]) for (const bfi of [false, true]) for (const arms of [false, true]) for (const mass of [false, true]) {
    Object.assign(OVERRIDE, { armsAtStart: arms, massPenalty: mass });
    const r = await run('box', pose, 5, 1 / hz, 160, 'touching', bfi, null);
    Object.assign(OVERRIDE, { armsAtStart: false, massPenalty: false });
    console.log(`box ${pose} v 5 1/${hz} bodyFrameInertia ${bfi ? 'on ' : 'off'} arms ${arms ? 'start  ' : 'current'} penalty start ${mass ? 'm/dt²' : 'MIN  '}: ${line(r.rows)}; ${answerText(r.exact)}`);
  }
  for (const shape of ['box', 'L']) for (const pose of ['edge', 'corner']) for (const v of [2, 5, 8]) for (const hz of [30, 60]) for (const entry of ['late', 'touching']) for (const arms of [false, true]) for (const mass of [false, true]) {
    Object.assign(OVERRIDE, { armsAtStart: arms, massPenalty: mass });
    const r = await run(shape, pose, v, 1 / hz, 10, entry, true, null);
    Object.assign(OVERRIDE, { armsAtStart: false, massPenalty: false });
    console.log(`${shape} ${pose} v ${v} 1/${hz} ${entry.padEnd(8)} 10 iterations bodyFrameInertia on arms ${arms ? 'start  ' : 'current'} penalty start ${mass ? 'm/dt²' : 'MIN  '}: ${line(r.rows)}; ${answerText(r.exact)}`);
  }
} else if (part === 'world') {
  needGpu();
  // The compounds page's L, y up
  const parts = KINDS.lBlock.map((p) => ({ ...p }));
  const comp = composeCompound(parts, { density: 500, friction: MU });
  const lCorners = (pos: V, q: V): V[] => {
    const out: V[] = [];
    for (const c of comp.children) for (let k = 0; k < 8; k++) {
      const size = c.size ?? [0, 0, 0];
      const l = [(k & 1 ? 0.5 : -0.5) * size[0], (k & 2 ? 0.5 : -0.5) * size[1], (k & 4 ? 0.5 : -0.5) * size[2]];
      out.push(add(pos, turn(q, add([...c.position], turn([...c.rotation], l)))));
    }
    return out;
  };
  const poses: Record<string, Quat> = { edge: axisAngle([0, 0, 1], Math.PI / 6), corner: qmul(axisAngle([1, 0, 0], (20 * Math.PI) / 180), axisAngle([0, 0, 1], Math.PI / 6)) };
  const dt = 1 / 60;
  for (const floor of ['box', 'heightfield columns', 'heightfield true']) for (const pose of Object.keys(poses)) for (const v of [2, 5, 7.68, 10]) for (const entry of ['late', 'touching']) for (const gravity of [true, false]) {
    const world = await World.create({ device: device!, maxBodies: 4, dt, ...(floor === 'heightfield true' ? { solidHeightfields: true } : floor === 'heightfield columns' ? { solidHeightfields: 'columns' as const } : {}), ...(gravity ? {} : { gravity: [0, 0, 0] as Vec3 }) });
    if (floor === 'box') world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: MU });
    else world.addHeightfield({ heights: new Float32Array(33 * 33), rows: 33, columns: 33, size: [16, 16], friction: MU });
    const body = world.addCompound({ parts, position: [0, 2, 0], rotation: poses[pose], density: 500, friction: MU, velocity: [0, -v, 0] })!;
    await world.read();
    const low = Math.min(...lCorners([...body.position], [...body.rotation]).map((c) => c[1]));
    const target = entry === 'late' ? 0.5 * v * dt : -0.0005;
    body.reset({ position: [body.position[0], body.position[1] + target - low, body.position[2]], rotation: [...body.rotation] as Quat, velocity: [0, -v, 0], angularVelocity: [0, 0, 0] });
    await world.read();
    const exact = answer(comp.mass, [...comp.moments], [...body.position], [...body.rotation], lCorners([...body.position], [...body.rotation]), v, 1);
    const landing = entry === 'late' ? 2 : 1;
    const kept: number[] = [];
    let w1 = 0, deepest = 0;
    for (let s = 1; s <= landing + 2; s++) {
      world.step();
      await world.read();
      if (s < landing) continue;
      kept.push(kinetic(comp.mass, [...comp.moments], [...body.rotation], [...body.velocity], [...body.angularVelocity]) / (0.5 * comp.mass * v * v));
      deepest = Math.max(deepest, -Math.min(...lCorners([...body.position], [...body.rotation]).map((c) => c[1])));
      if (s === landing) w1 = Math.hypot(...body.angularVelocity);
    }
    console.log(`${floor.padEnd(19)} ${pose.padEnd(6)} v ${String(v).padEnd(4)} ${entry.padEnd(8)} gravity ${gravity ? 'on ' : 'off'}: kept ${kept.map((x) => f(x)).join(' ')}; |ω| ${f(w1, 2)}; deepest ${f(deepest)}; ${answerText(exact)}`);
    world.destroy();
  }
} else {
  console.log('parts: landing [out.jsonl], sweep, arms, penalty, world');
}
process.exit(0);
