// STE-3763: does the clamped friction row's Hessian penalty cause the slow sliding friction? The 3D CPU reference
// (src/avbd3d/ref, f64), with and without frictionRescale (Eq. 14 on cone-clamped tangential rows, capped at the
// penalty; a script-only override, below, not solver behaviour; docs/FINDINGS.md 2026-12-05 "frictionRescale").
// Reference only; no GPU.
//
//   node --experimental-transform-types --no-warnings scripts/friction-rescale.ts [rider] [cases] [--per-step]
//
// Stated before the first run (2026-12-05; thresholds the lead fixed with the design note, not to be reworded):
//
// rider  The GPU rider scene in the reference, z up: a 2 × 2 × 0.2 m platform, a 0.3 m box on it, friction 0.5 on
//        both (contact μ 0.5), dt 1/30, gravity 9.81, x(k) = −4 + sin(k/30) for 300 steps (drive (c)'s motion). The
//        reference moves a fixed body only between steps, so the platform is a dynamic body of 1e6 kg clear of the
//        ground, given each step its previous target as its pose and (target − previous)/dt − g·dt·ẑ as its velocity,
//        so that its inertial target is the new target. Check: it ends every step within 1e-6 m of its target; if not,
//        the script stops there.
//        Runs: A 10 iterations; B 10 with frictionRescale; T 40 (the target); BT 40 with frictionRescale.
//        Figures: slip beyond the Coulomb block over steps 200→300 (|Δ(rider − platform) − Δ(block)|; the GPU with
//        startAtRest off: 0.0842 m); effective μ over steps 1-20 (the rider's mean |Δv| a step over the steps it is
//        still slipping at their end, |v_rider − v_platform| ≥ 1e-3 m/s, divided by g·dt; the GPU: 0.19, Coulomb 0.5).
//        Precondition: A slips ≥ 0.04 m and its μ_eff ≤ 0.3; otherwise the reference does not show the defect and the
//          script stops (reported).
//        Expected: A about 0.08 m and μ_eff about 0.2; B ≤ 0.02 m and μ_eff ≥ 0.45; T ≤ 0.01 m; BT within 0.005 m of T.
//        Confirms the cause: B ≤ 0.02 m and ≤ 25% of A's slip, and B's μ_eff ≥ 0.45.
//        Refutes it: B's slip ≥ 80% of A's, or B's μ_eff < 0.3. Between: partial.
//        Mechanism (B, logged per step with --per-step, by 10-step windows otherwise): tangential stamps (both bodies'
//          primals, every iteration), how many were clamped (rescaled), how many of those the cap held at the penalty,
//          and the min and median of stiffness / penalty over the clamped ones. If over steps 1-20 and 200-300 fewer
//          than 5% of the tangential stamps were clamped, a recovery in B is not attributed to the rescale (said so).
//
// cases  What must not get worse: dt 1/60, gravity 9.81, 10 iterations, 600 steps, each without and with the option.
//        Bounds hold for both runs; a miss without the option is the default's (reported), a miss with it alone stops.
//        1. A stack of 10 one-metre boxes: the top box moves at most 5 mm horizontally and drops at most 5 mm from its
//           step-60 pose over steps 60-600; no box leaves its column (0.5 m). Logged: the top box's height at step 60,
//           with and without.
//        2. A 3 × 3 × 3 pile of one-metre boxes: no box moves more than 2 cm from its step-60 pose over steps 60-600,
//           none falls (0.5 m lower).
//        3. A box on a 20° incline, μ 0.5 (tan 20° = 0.364): it slides at most 1 cm along the slope over steps 30-330.
//        4. A box on a 30° incline, μ 0.5: Coulomb a = g(sin 30° − 0.5 cos 30°) = 0.657 m/s². With the option the mean
//           acceleration along the slope over steps 30-150 is within 10% of it. Without: expected about 2.6 m/s² (an
//           expectation about the default, not a bound; if the default is within 10% of 0.657 the reference incline
//           does not show the defect, said so).
//        5. A brick pyramid of base 5 (scenePyramid's bricks): as the pile, 2 cm and none falls.
import { Rigid, type BodySystem } from '../src/avbd3d/ref/body.ts';
import { type Contact, Manifold } from '../src/avbd3d/ref/manifold.ts';
import {
  addm,
  addScaled3,
  cross,
  diagonal,
  mat3,
  min,
  mul,
  mulv,
  negm,
  normalize3,
  qsub,
  rotate,
  scale3,
  sub3,
  transpose,
  vec3,
  type M3,
  type V3,
} from '../src/avbd3d/ref/math.ts';
import { scenePyramid } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

// ---- The rescale: a script-only override of the reference's primal stamp, NOT solver behaviour ----------------------
// (2026-12-05, after the result: the option first lived in src/avbd3d/ref as Solver.frictionRescale, branch
// ste-3763-clamped-rescale at 4b67a6f; withdrawn by the lead because the result refuted it, and moved here unchanged.)
// For a solver in `rescaled`, Manifold.updatePrimal runs the copy below of its code on main at 2851d17 (computeDisplacements,
// evaluate and the stamp, in the same floating-point order), with one insertion after evaluate: a tangential row the
// cone clamped stamps Eq. 14's |F − λ| / |C| instead of its penalty, capped at the penalty. The cap is a deviation from
// the 2D oracle's stiffnessRescale: it bites only when λ lies outside the current cone (the normal force fell since λ
// was clamped), where Eq. 14 would make the row stiffer than its penalty, without bound as C goes to 0. A row with
// C = 0 keeps its penalty. The force, the dual and the normal row are unchanged; box contacts only. Every other solver
// runs the reference's own updatePrimal. Checked: the override without the insertion reproduces the reference bit for
// bit (`check` below, run first by every part).

interface RescaleRow { clamped: boolean; capped: boolean; penalty: number; stiffness: number }

const rescaled = new WeakSet<Solver>();
let probe: ((row: RescaleRow) => void) | null = null;
let insertion = true;

const dqALin = vec3(), dqAAng = vec3(), dqBLin = vec3(), dqBAng = vec3();
const rAWorld = vec3(), rBWorld = vec3();
const jBLin = mat3(), jAAng = mat3(), jBAng = mat3(), K = mat3();
const jLinT = mat3(), jAngT = mat3(), jAngTk = mat3(), tmp = mat3();
const C = vec3(), F = vec3(), v = vec3(), row = vec3();

function angularJacobian(out: M3, r: V3, lin: M3): M3 {
  for (let k = 0; k < 3; k++) {
    row[0] = lin[k * 3];
    row[1] = lin[k * 3 + 1];
    row[2] = lin[k * 3 + 2];
    cross(row, r, row);
    out[k * 3] = row[0];
    out[k * 3 + 1] = row[1];
    out[k * 3 + 2] = row[2];
  }
  return out;
}

interface ManifoldInside { rolling: boolean; sensor: boolean; contacts: Contact[]; friction: number; bodyA: Rigid | null; bodyB: Rigid; basis: M3; solver: Solver }

const referencePrimal = Manifold.prototype.updatePrimal;
Manifold.prototype.updatePrimal = function (this: Manifold, body: Rigid, alpha: number, sys: BodySystem): void {
  if (!rescaled.has(this.solver)) return referencePrimal.call(this, body, alpha, sys);
  const m = this as unknown as ManifoldInside;
  if (m.sensor) return;
  const bodyA = m.bodyA!, bodyB = m.bodyB, basis = m.basis, solver = m.solver;
  sub3(dqALin, bodyA.positionLin, bodyA.initialLin);
  qsub(dqAAng, bodyA.positionAng, bodyA.initialAng);
  sub3(dqBLin, bodyB.positionLin, bodyB.initialLin);
  qsub(dqBAng, bodyB.positionAng, bodyB.initialAng);
  const isA = body === bodyA;
  for (const c of m.contacts) {
    // evaluate(c, alpha)
    rotate(rAWorld, m.rolling ? bodyA.initialAng : bodyA.positionAng, c.rA);
    rotate(rBWorld, m.rolling ? bodyB.initialAng : bodyB.positionAng, c.rB);
    negm(jBLin, basis);
    angularJacobian(jAAng, rAWorld, basis);
    angularJacobian(jBAng, rBWorld, jBLin);
    diagonal(K, c.penalty[0], c.penalty[1], c.penalty[2]);
    scale3(C, c.C0, 1 - alpha);
    const { deepAlpha, deepDepth, depenetrationSpeed } = solver;
    if (deepAlpha !== null && !solver.vbd && c.C0[0] < -deepDepth) C[0] = -deepDepth * (1 - alpha) + (c.C0[0] + deepDepth) * (1 - deepAlpha);
    if (depenetrationSpeed > 0) C[0] = Math.max(C[0], -depenetrationSpeed * solver.dt);
    addScaled3(C, C, mulv(v, basis, dqALin), 1);
    addScaled3(C, C, mulv(v, jBLin, dqBLin), 1);
    addScaled3(C, C, mulv(v, jAAng, dqAAng), 1);
    addScaled3(C, C, mulv(v, jBAng, dqBAng), 1);
    mulv(F, K, C);
    addScaled3(F, F, c.lambda, 1);
    F[0] = min(F[0], 0);
    const bounds = Math.abs(F[0]) * m.friction;
    const frictionScale = Math.sqrt(F[1] * F[1] + F[2] * F[2]);
    if (frictionScale > bounds && frictionScale > 0) {
      F[1] *= bounds / frictionScale;
      F[2] *= bounds / frictionScale;
    }

    // The insertion
    if (insertion) {
      const clamped = frictionScale > bounds;
      for (let i = 1; i < 3; i++) {
        const penalty = K[i * 4];
        const stiffness = clamped && C[i] !== 0 ? min(penalty, Math.abs(F[i] - c.lambda[i]) / Math.abs(C[i])) : penalty;
        K[i * 4] = stiffness;
        probe?.({ clamped, capped: clamped && stiffness === penalty, penalty, stiffness });
      }
    }

    // The stamp
    const jLin = isA ? basis : jBLin;
    const jAng = isA ? jAAng : jBAng;
    transpose(jLinT, jLin);
    transpose(jAngT, jAng);
    mul(jAngTk, jAngT, K);
    addm(sys.lhsLin, mul(tmp, mul(tmp, jLinT, K), jLin));
    addm(sys.lhsAng, mul(tmp, jAngTk, jAng));
    addm(sys.lhsCross, mul(tmp, jAngTk, jLin));
    addScaled3(sys.rhsLin, sys.rhsLin, mulv(v, jLinT, F), 1);
    addScaled3(sys.rhsAng, sys.rhsAng, mulv(v, jAngT, F), 1);
  }
};

const args = process.argv.slice(2);
const PER_STEP = args.includes('--per-step');
const parts = args.filter((a) => !a.startsWith('--'));
const want = (p: string) => parts.length === 0 || parts.includes(p);
const G = 9.81;
const MU = 0.5;
const median = (x: number[]) => (x.length ? [...x].sort((a, b) => a - b)[Math.floor(x.length / 2)] : NaN);

// --- The rider ------------------------------------------------------------------------------------------------------

const RIDER_DT = 1 / 30;
const SINE = (k: number) => -4 + Math.sin(k / 30);

interface StepRows { stamps: number; clamped: number; capped: number; ratios: number[] }

function coulomb(ps: number[]): number[] {
  let u = 0, x = ps[0];
  const rel = [0];
  for (let k = 1; k < ps.length; k++) {
    const v = (ps[k] - ps[k - 1]) / RIDER_DT;
    const d = v - u;
    u = Math.abs(d) <= MU * G * RIDER_DT ? v : u + Math.sign(d) * MU * G * RIDER_DT;
    x += u * RIDER_DT;
    rel.push(x - ps[k]);
  }
  return rel;
}

function ride(iterations: number, rescale: boolean) {
  const s = new Solver();
  s.dt = RIDER_DT;
  s.gravity = -G;
  s.iterations = iterations;
  if (rescale) rescaled.add(s);
  new Rigid(s, [40, 40, 1], 0, 0.5, [0, 0, 0]);
  const platform = new Rigid(s, [2, 2, 0.2], 1e6 / 0.8, 0.5, [SINE(0), 0, 1]);
  const rider = new Rigid(s, [0.3, 0.3, 0.3], 1, 0.5, [SINE(0), 0, 1.25]);
  const rows: StepRows[] = [];
  let now: StepRows = { stamps: 0, clamped: 0, capped: 0, ratios: [] };
  probe = (r: RescaleRow) => {
    now.stamps++;
    if (!r.clamped) return;
    now.clamped++;
    if (r.capped) now.capped++;
    now.ratios.push(r.stiffness / r.penalty);
  };
  const ps = [SINE(0)], xs = [SINE(0)], vs = [0];
  let lost = 0, worstTarget = 0;
  for (let k = 1; k <= 300; k++) {
    platform.positionLin.set([SINE(k - 1), 0, 1]);
    platform.positionAng.set([0, 0, 0, 1]);
    platform.velocityLin.set([(SINE(k) - SINE(k - 1)) / RIDER_DT, 0, G * RIDER_DT]);
    platform.velocityAng.set([0, 0, 0]);
    now = { stamps: 0, clamped: 0, capped: 0, ratios: [] };
    s.step();
    rows.push(now);
    const off = Math.hypot(platform.positionLin[0] - SINE(k), platform.positionLin[1], platform.positionLin[2] - 1);
    worstTarget = Math.max(worstTarget, off);
    if (off > 1e-6) throw new Error(`platform ${off} m from its target after step ${k} (iterations ${iterations}, rescale ${rescale}): STOP`);
    ps.push(platform.positionLin[0]);
    xs.push(rider.positionLin[0]);
    vs.push(rider.velocityLin[0]);
    if (!lost && rider.positionLin[2] < 1.1) lost = k;
  }
  const block = coulomb(ps);
  const rel = xs.map((x, k) => x - ps[k]);
  let gap = 0, at = 0;
  for (let k = 1; k <= 300; k++) if (Math.abs(rel[k] - block[k]) > gap) { gap = Math.abs(rel[k] - block[k]); at = k; }
  const slip = Math.abs(rel[300] - rel[200] - (block[300] - block[200]));
  // Effective μ over steps 1-20: the steps still slipping at their end
  const dv: number[] = [];
  for (let k = 1; k <= 20; k++) {
    const vp = (ps[k] - ps[k - 1]) / RIDER_DT;
    if (Math.abs(vs[k] - vp) >= 1e-3) dv.push(Math.abs(vs[k] - vs[k - 1]));
  }
  const mu = dv.length ? dv.reduce((t, x) => t + x, 0) / dv.length / (G * RIDER_DT) : NaN;
  return { slip, mu, slipping: dv.length, gap, at, lost, worstTarget, rows };
}

function mechanism(rows: StepRows[], from: number, to: number) {
  const w = rows.slice(from - 1, to);
  const stamps = w.reduce((t, r) => t + r.stamps, 0), clamped = w.reduce((t, r) => t + r.clamped, 0), capped = w.reduce((t, r) => t + r.capped, 0);
  const ratios = w.flatMap((r) => r.ratios);
  return { stamps, clamped, capped, min: ratios.length ? Math.min(...ratios) : NaN, median: median(ratios) };
}
const fmt = (m: ReturnType<typeof mechanism>) => `stamps ${m.stamps}, clamped ${m.clamped} (${((100 * m.clamped) / Math.max(1, m.stamps)).toFixed(1)}%), capped ${m.capped}, stiffness/penalty min ${m.min.toExponential(2)} median ${m.median.toExponential(2)}`;

// The override without its insertion is the reference, bit for bit: the rider scene (10 iterations, platform given
// 1 m/s once) and the pyramid, every body's pose and velocity at every step. A difference stops the script.
{
  const trace = (copy: boolean, build: (s: Solver) => void, steps: number) => {
    const s = new Solver();
    if (copy) rescaled.add(s);
    build(s);
    const out: number[] = [];
    insertion = !copy;
    for (let k = 0; k < steps; k++) {
      s.step();
      for (const b of s.bodies) out.push(...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng);
    }
    insertion = true;
    return out;
  };
  const riderScene = (s: Solver) => {
    s.dt = RIDER_DT;
    s.gravity = -G;
    new Rigid(s, [40, 40, 1], 0, 0.5, [0, 0, 0]);
    new Rigid(s, [2, 2, 0.2], 1e6 / 0.8, 0.5, [SINE(0), 0, 1]).velocityLin.set([1, 0, 0]);
    new Rigid(s, [0.3, 0.3, 0.3], 1, 0.5, [SINE(0), 0, 1.25]);
  };
  const pyramid = (s: Solver) => {
    scenePyramid(s, 5);
    s.dt = 1 / 60;
    s.gravity = -G;
  };
  for (const [what, build, steps] of [['rider', riderScene, 300], ['pyramid', pyramid, 600]] as const) {
    const a = trace(false, build, steps), b = trace(true, build, steps);
    const same = a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
    console.log(`override check, ${what}: ${same ? 'bit-identical to the reference' : 'DIFFERS: STOP'}`);
    if (!same) process.exit(1);
  }
}

if (want('rider')) {
  const runs = { A: ride(10, false), B: ride(10, true), T: ride(40, false), BT: ride(40, true) };
  for (const [name, r] of Object.entries(runs)) {
    console.log(`rider ${name}: slip beyond the block 200→300 ${r.slip.toFixed(4)} m; μ_eff steps 1-20 ${r.mu.toFixed(3)} (over ${r.slipping} slipping steps); largest gap ${r.gap.toFixed(4)} m at step ${r.at}; ${r.lost ? `off the platform at step ${r.lost}` : 'stays on'}; platform at most ${r.worstTarget.toExponential(1)} m from its target`);
  }
  const { A, B, T, BT } = runs;
  const pre = A.slip >= 0.04 && A.mu <= 0.3;
  console.log(`precondition (A slips ≥ 0.04 m, μ_eff ≤ 0.3): ${pre ? 'met' : 'MISSED: STOP'}`);
  const m1 = mechanism(B.rows, 1, 20), m2 = mechanism(B.rows, 200, 300);
  console.log(`B mechanism, steps 1-20: ${fmt(m1)}`);
  console.log(`B mechanism, steps 200-300: ${fmt(m2)}`);
  for (let k = 10; k <= 300; k += 10) if (!PER_STEP) console.log(`  B steps ${k - 9}-${k}: ${fmt(mechanism(B.rows, k - 9, k))}`);
  if (PER_STEP) for (let k = 1; k <= B.rows.length; k++) console.log(`  B step ${k}: ${fmt(mechanism(B.rows, k, k))}`);
  if (pre) {
    const confirm = B.slip <= 0.02 && B.slip <= 0.25 * A.slip && B.mu >= 0.45;
    const refute = B.slip >= 0.8 * A.slip || B.mu < 0.3;
    const share = (m1.clamped + m2.clamped) / Math.max(1, m1.stamps + m2.stamps);
    console.log(`verdict: ${confirm ? 'CONFIRMS' : refute ? 'REFUTES' : 'PARTIAL'} (B slip ${(B.slip / A.slip * 100).toFixed(0)}% of A's, B μ_eff ${B.mu.toFixed(3)}); clamped share of stamps over 1-20 and 200-300 ${(100 * share).toFixed(1)}%${share < 0.05 ? ': under 5%, so a recovery is NOT attributed to the rescale' : ''}`);
    console.log(`BT against T: ${Math.abs(BT.slip - T.slip).toFixed(4)} m apart (expected ≤ 0.005)`);
  }
}

// --- What must not get worse ----------------------------------------------------------------------------------------

function base(rescale: boolean): Solver {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  if (rescale) rescaled.add(s);
  return s;
}
const ground = (s: Solver) => new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
const pose = (b: Rigid) => [...b.positionLin];

/** Steps 1-600; from step 60 the largest move of any listed body from its step-60 pose, and the top body's drop. */
function settle(s: Solver, bodies: Rigid[]) {
  let at60: number[][] = [];
  let worst = 0, fell = 0;
  for (let k = 1; k <= 600; k++) {
    s.step();
    if (k === 60) at60 = bodies.map(pose);
    if (k >= 60) bodies.forEach((b, i) => {
      worst = Math.max(worst, Math.hypot(b.positionLin[0] - at60[i][0], b.positionLin[1] - at60[i][1], b.positionLin[2] - at60[i][2]));
      if (at60[i][2] - b.positionLin[2] > 0.5) fell++;
    });
  }
  return { at60, worst, fell };
}

if (want('cases')) {
  const misses: string[] = [];
  const bound = (what: string, ok: boolean, rescale: boolean) => {
    if (!ok) misses.push(`${what} ${rescale ? 'with' : 'without'} the option`);
    return ok ? 'within' : 'MISSED';
  };
  for (const rescale of [false, true]) {
    const tag = rescale ? 'with' : 'without';
    // 1. Stack of 10
    {
      const s = base(rescale);
      ground(s);
      const boxes = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1 + i]));
      const top = boxes[9];
      let top60: number[] = [], drift = 0, drop = 0, left = 0;
      for (let k = 1; k <= 600; k++) {
        s.step();
        if (k === 60) top60 = pose(top);
        if (k >= 60) {
          drift = Math.max(drift, Math.hypot(top.positionLin[0] - top60[0], top.positionLin[1] - top60[1]));
          drop = Math.max(drop, top60[2] - top.positionLin[2]);
          for (const b of boxes) if (Math.hypot(b.positionLin[0], b.positionLin[1]) > 0.5) left++;
        }
      }
      const ok = drift <= 0.005 && drop <= 0.005 && left === 0;
      console.log(`stack of 10, ${tag}: top at step 60 ${top60[2].toFixed(5)} m (built 10.00000); drift ${(drift * 1000).toFixed(3)} mm, drop ${(drop * 1000).toFixed(3)} mm over 60-600; out of column ${left}: ${bound('stack', ok, rescale)}`);
    }
    // 2. Pile 3 × 3 × 3
    {
      const s = base(rescale);
      ground(s);
      const boxes: Rigid[] = [];
      for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) boxes.push(new Rigid(s, [1, 1, 1], 1, 0.5, [x * 1.02, y * 1.02, 1 + z]));
      const r = settle(s, boxes);
      console.log(`pile 3 × 3 × 3, ${tag}: largest move from step 60 ${(r.worst * 1000).toFixed(3)} mm, fallen ${r.fell}: ${bound('pile', r.worst <= 0.02 && r.fell === 0, rescale)}`);
    }
    // 3 and 4. Inclines
    for (const degrees of [20, 30]) {
      const s = base(rescale);
      ground(s);
      const angle = (degrees * Math.PI) / 180;
      const ramp = new Rigid(s, [40, 24, 1], 0, 0.5, [0, 0, 3]);
      ramp.positionAng.set([0, Math.sin(angle * 0.5), 0, Math.cos(angle * 0.5)]);
      const down = normalize3(vec3(), rotate(vec3(), ramp.positionAng, [1, 0, 0]));
      const normal = normalize3(vec3(), rotate(vec3(), ramp.positionAng, [0, 0, 1]));
      if (down[2] > 0) down.forEach((v, i) => { down[i] = -v; });
      const at = addScaled3(vec3(), ramp.positionLin, down, -12);
      addScaled3(at, at, normal, 1.0);
      const box = new Rigid(s, [1, 1, 1], 1, 0.5, at);
      box.positionAng.set(ramp.positionAng);
      const along = () => down[0] * box.positionLin[0] + down[1] * box.positionLin[1] + down[2] * box.positionLin[2];
      const speed = () => down[0] * box.velocityLin[0] + down[1] * box.velocityLin[1] + down[2] * box.velocityLin[2];
      let s30 = 0, v30 = 0, worst = 0, v150 = 0;
      for (let k = 1; k <= 330; k++) {
        s.step();
        if (k === 30) { s30 = along(); v30 = speed(); }
        if (k >= 30) worst = Math.max(worst, Math.abs(along() - s30));
        if (k === 150) v150 = speed();
      }
      if (degrees === 20) {
        console.log(`incline 20°, ${tag}: slid ${(worst * 1000).toFixed(3)} mm along the slope over 30-330: ${bound('incline 20°', worst <= 0.01, rescale)}`);
      } else {
        const a = (v150 - v30) / (120 / 60);
        const coulombA = G * (Math.sin(angle) - MU * Math.cos(angle));
        const within = Math.abs(a - coulombA) <= 0.1 * coulombA;
        console.log(`incline 30°, ${tag}: mean acceleration over 30-150 ${a.toFixed(3)} m/s² (Coulomb ${coulombA.toFixed(3)}; ${within ? 'within' : 'not within'} 10%)${rescale ? `: ${bound('incline 30°', within, true)}` : within ? ': the default is within 10%, so the reference incline does not show the defect' : ' (expected about 2.6, not a bound)'}`);
      }
    }
    // 5. Pyramid, base 5
    {
      const s = base(rescale);
      scenePyramid(s, 5);
      s.dt = 1 / 60;
      s.gravity = -G;
      s.iterations = 10;
      if (rescale) rescaled.add(s);
      const bricks = s.bodies.filter((b) => b.mass > 0);
      const r = settle(s, bricks);
      console.log(`pyramid base 5, ${tag}: ${bricks.length} bricks, largest move from step 60 ${(r.worst * 1000).toFixed(3)} mm, fallen ${r.fell}: ${bound('pyramid', r.worst <= 0.02 && r.fell === 0, rescale)}`);
    }
  }
  const mine = misses.filter((m) => m.endsWith('with the option') && !misses.includes(m.replace('with the option', 'without the option')));
  console.log(`misses: ${misses.join('; ') || 'none'}${mine.length ? `; with the option alone: ${mine.join('; ')}: STOP` : ''}`);
}
