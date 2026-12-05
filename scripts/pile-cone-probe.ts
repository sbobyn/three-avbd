// STE-3765, second slice: why contacts that do not move end a step clamped at the friction limit with their stick bit
// set, why World's count of them keeps rising where the CPU reference's levels off, and whether any of it moves a pile
// (docs/FINDINGS.md 2026-12-05 "After a stop and in settled piles", item 3). Measurement only: no solver change; every
// run is the default solver unless a part says which parameter it flips. Headless Dawn on the M4 Max only; poses,
// velocities and contact records, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/pile-cone-probe.ts [a] [b] [c] [sink]
//
// Each part's candidates and predictions were written in this header before the part first ran (the commit that adds
// a part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "Static pile contacts at the
// friction limit".
//
// Scenes. Q: 27 cubes of 0.3 m (density 1, μ 0.6) dropped from a seeded 3 × 3 × 3 grid (0.55 m pitch, random
// rotations) onto a fixed box floor (μ 0.6), dt 1/60, 10 iterations, g 9.81, sleep off: the scene of
// scripts/after-stop-probe.ts `pile` (World y up; the CPU reference z up, the same poses turned +90° about x).
// P: the compounds page's pour of 2,000 (examples/compounds-scene.ts, its World options; sleep is off there too).
// Counted, as `pile`: stick bit set, λ_t not zero, |λ_t| ≥ SLIDING_CONE_FRACTION·μ|λ_n| (μ 0.6). Static: the contact
// point's relative tangential motion over the step at most STICK_THRESH (1e-5 m).
//
// a (question A): the reference's Q, steps 1-600. Each dual iteration of each contact is read through a wrapper of
//   Manifold.updateDual that, before the call, recomputes the row's C as Manifold.evaluate does (C0·(1 − α) + J·Δx, the
//   default options: no deepAlpha, no depenetrationSpeed, current-rotation arms) and so the force before the clamp,
//   pre = k·C + λ_old; after the call it reads λ_new. Check, before any reading: pre reproduces λ_new (the normal
//   clamped to push only, the friction rows scaled to the cone where |pre_t| > μ|pre_n|) to 1e-9 relative on every
//   row, or the part reports the mismatch and stops.
//   Readout over steps 300-600, on the counted static contacts:
//     where the bit came from (never written in the step, an earlier iteration, the last), as `pile`;
//     for those written in an earlier iteration (in the cone there) and clamped in the last: from the last in-cone
//       iteration w to the last iteration L, the change of the limit, Δln bound = ln(μ|pre_n|_L / μ|pre_n|_w), and of
//       the tangential demand, Δln demand = ln(|pre_t|_L / |pre_t|_w); the share where the limit's fall is the larger
//       part of the crossing (−Δln bound > Δln demand); the limit's change over the step, bound_L / bound_first;
//     the demand at the last iteration, split: |k_t·C_t| and |λ_old,t| as fractions of the limit, |C_t| (µm), k_t
//       (mean of the two tangent rows), the anchor share |C0_t·(1 − α)| / |C_t|, and k_t's growth over the step;
//     across steps: λ_n after the step against the step before, for contacts counted in both;
//     identity: distinct contacts counted over 300-600, the share of step 600's set counted at every step 300-600,
//       the median run (consecutive steps counted);
//   and three of step 600's counted static contacts traced per iteration. (Added 2026-12-05 after the first run, which
//   printed no size for step 600's set: that size, so the identity share can be read.)
//   Candidates (stated before the run):
//     limit falls: the normal force under the row falls between the iteration that wrote the bit and the last (the
//       Gauss-Seidel primal moves load between contacts and the dual reads it each iteration), and the unchanged
//       λ_t is clamped. Predicts the limit's fall the larger part in over half of those contacts, bound_L / bound_first
//       below 1 in over half, and λ_n after the step not trending down across steps (an iteration-scale effect).
//     demand rises: the tangential force asked rises to the limit. Predicts Δln demand > −Δln bound in over half;
//       by penalty ramp if k_t grows over the step by more than 1% and |k_t·C_t| is the larger part of the demand; by
//       anchor error if |C0_t·(1 − α)| is over half of |C_t| (the kept anchors' offset asks for a force every step).
//   For those never written in the step: the same demand split, no Δ (no in-cone iteration to compare with).
//   Identity: a fixed set (prior data: 99.8% carried step to step in `pile`): over 80% of step 600's set counted in
//   every step of 300-600.
//   My guess: limit falls.
//
// b (question B): World's Q count rose to 55 at step 538 (55 at 600, 39 at 300) where the reference's sat at 36-39 from
//   step 300. Runs, each Q 600 steps, the count every step:
//     b1 World, default: identity of the counted set: of step 600's set, the share counted without a break since
//       step 300 or before, the steps its runs began (bins 1-299, 300-399, 400-499, 500-600), the re-entries over
//       300-600 (a contact counted, not, and counted again); the contacts and the stick-bit contacts at 300 and 600.
//     b2 World with one flag off each: massPenalty, startAtRest, matchNearest, faceBias, reuseContacts (the GPU's
//       defaults the reference does not have; world.solver.params, written every step).
//     b3 the reference's own Q scene through GpuSolver3D(device, reference) (z up, GPU arithmetic and colouring),
//       with its default flags and with all five off.
//     b4 the reference with its bodies created in reverse order (another Gauss-Seidel order), and with one cube
//       moved 1 µm along x at the start: the spread of the reference's own count over equivalent piles.
//   Candidates (stated before the run):
//     another pile: the 600-step trajectories diverge (f32, colouring, order), so World and the reference end in
//       different piles with different counts, not different rules. Predicts the b4 variants' counts at 600 spread
//       wide enough to include World's 55 or another variant rising by 10 or more from 300 to 600.
//     a flag: one of the GPU's flags makes the rise. Predicts one b2 run at 600 within 36-42 with a rise under 5 from
//       300, the others as b1 within ±8.
//     GPU arithmetic or colouring: predicts b3 with all flags off still rising by 10 or more from 300 to 600 while
//       every b4 variant levels (rise under 5).
//     sleep or adaptation in World: ruled out by construction for these runs (sleep off; World has no other
//       adaptive state that b1 reads), so not tested.
//   Growing or fixed (b1): a set that grows by accrual: over 80% of step 600's set counted without a break since its
//   run began, runs beginning in every 100-step bin, re-entries under 10% of the set.
//   My guess: another pile.
//
// c (question C): Q in World and in the reference, and P in World, steps 1-3,000, read every 10 steps: per 600-step
//   window, the kinetic energy (linear and rotational) at its end and its largest sample, the largest body
//   displacement from the window's start to its end, the largest speed at its end, the count at its end and its
//   largest sample, and how many of the counted are slipping.
//   Prediction (stated before the run): bookkeeping: in the windows 1,800-2,400 and 2,400-3,000 the largest
//   displacement under 0.05 mm in all three runs and the kinetic energy under 1e-6 J (Q) while the count holds or
//   rises; creep if a window's largest displacement is over 1 mm and not falling across windows.
//
// sink (item 4's leftover, one run): the CPU reference's box flush on the 20° ramp sinks 2.56 mm in its first step at
//   the ramp's centre against 0.10 mm 5 m down it (after-stop-probe `depth`, C0 against C5). Readout: both scenes'
//   step-1 contacts (count, feature, normal, C0, λ after the step) and depth.
//   Candidate (stated before the run): a different first manifold at the centre (fewer or other contacts, or another
//   normal, from a near-tie in the reference's face choice). Predicts C0's step-1 manifold differs from C5's in count,
//   features or normal. If the two match, not found.

import type { GpuParams3D } from '../src/avbd3d/gpu/solver.ts';
import { COLLISION_MARGIN, Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { cross as cross3, qsub, rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
{
  const info = gpu.adapterInfo;
  const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
  console.log(`adapter: ${adapter}`);
  if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
    console.log('STOP: a software adapter');
    process.exit(1);
  }
}

const G = 9.81, MU = 0.6, SIDE = 0.3, CONE = 0.999, STICK = 1e-5, DT = 1 / 60;
type V = number[];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const share = (xs: boolean[]) => (xs.length ? `${((100 * xs.filter(Boolean).length) / xs.length).toFixed(1)}%` : '-');
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toPrecision(d) : String(x));
/** Rotate v by the unit quaternion q ([x, y, z, w]). */
function rotq(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const conj = (q: ArrayLike<number>) => [-q[0], -q[1], -q[2], q[3]];
const crossV = (a: V, b: V) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const qmul = (a: V, b: V) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const QX = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];

/** Q's seeded drop in World coordinates (y up, floor top at y 0), as after-stop-probe `pile`'s qDrop. */
function qDrop(): { p: V; q: V }[] {
  let seed = 0x3765;
  const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const out: { p: V; q: V }[] = [];
  for (let i = 0; i < 27; i++) {
    const u1 = rnd(), u2 = rnd(), u3 = rnd(), a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
    const q = [a * Math.sin(2 * Math.PI * u2), a * Math.cos(2 * Math.PI * u2), b * Math.sin(2 * Math.PI * u3), b * Math.cos(2 * Math.PI * u3)];
    out.push({ p: [((i % 3) - 1) * 0.55, 0.35 + Math.floor(i / 9) * 0.55, ((Math.floor(i / 3) % 3) - 1) * 0.55], q });
  }
  return out;
}

function refSolver() {
  const s = new Solver();
  s.dt = DT;
  s.gravity = -G;
  s.iterations = 10;
  return s;
}

/** The reference's Q (z up, floor top at z 0.5): its boxes in index order 0-26 whatever the creation order. */
function refQ(s: Solver, variant: 'base' | 'reversed' | 'nudge' = 'base'): Rigid[] {
  new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
  const drop = qDrop();
  const boxes: Rigid[] = new Array(27);
  const order = variant === 'reversed' ? drop.map((_, i) => 26 - i) : drop.map((_, i) => i);
  for (const i of order) {
    const d = drop[i];
    const b = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [d.p[0] + (variant === 'nudge' && i === 13 ? 1e-6 : 0), -d.p[2], d.p[1] + 0.5]);
    b.positionAng.set(qmul(QX, d.q));
    boxes[i] = b;
  }
  return boxes;
}

const ids = new Map<Rigid, number>();
const refKey = (m: Manifold, feature: number) => `${ids.get(m.bodyA!) ?? -1}:${m.bodyB ? (ids.get(m.bodyB) ?? -1) : -1}:${feature}`;
/** A reference contact's relative tangential motion over the step (basis rows 1, 2). */
function refSlip(m: Manifold, c: Manifold['contacts'][number]): number {
  const move = (body: Rigid | null, r: ArrayLike<number>) => {
    if (!body) return [0, 0, 0];
    const now = rotq(body.positionAng, r), then = rotq(body.initialAng, r);
    return [0, 1, 2].map((i) => body.positionLin[i] + now[i] - body.initialLin[i] - then[i]);
  };
  const d = sub(move(m.bodyA, c.rA), move(m.bodyB, c.rB)), b = m.basis;
  return Math.hypot(b[3] * d[0] + b[4] * d[1] + b[5] * d[2], b[6] * d[0] + b[7] * d[1] + b[8] * d[2]);
}
const atCone = (lam: ArrayLike<number>, mu: number) => { const t = Math.hypot(lam[1], lam[2]); return t > 0 && t >= CONE * mu * Math.abs(lam[0]); };

/** The reference's count per step (and the counted keys), steps 1..n. */
function refCounts(s: Solver, n: number, each?: (step: number, counted: Set<string>) => void): number[] {
  const out: number[] = [];
  for (let step = 1; step <= n; step++) {
    s.step();
    const counted = new Set<string>();
    for (const m of s.forces) if (m instanceof Manifold) for (const c of m.contacts) if (c.stick && atCone(c.lambda, m.friction)) counted.add(refKey(m, c.feature));
    out.push(counted.size);
    each?.(step, counted);
  }
  return out;
}

// ---- a ----------------------------------------------------------------------------------------------------------------

/** One dual iteration of one contact. */
type It = { lamOld: V; k: V; C: V; C0: V; pre: V; lamNew: V; bound: number; demand: number; clamped: boolean };

if (want('a')) {
  const s = refSolver();
  const boxes = refQ(s);
  ids.clear();
  boxes.forEach((b, i) => ids.set(b, i));
  const trace = new WeakMap<object, It[]>();
  let worst = 0, worstAt = '';
  const dual = Manifold.prototype.updateDual;
  const rA = vec3(), rB = vec3(), dqAa = vec3(), dqBa = vec3(), t = vec3();
  Manifold.prototype.updateDual = function (this: Manifold, alpha: number) {
    const A = this.bodyA!, B = this.bodyB!, n = this.basis;
    const dqA = sub(A.positionLin, A.initialLin), dqB = sub(B.positionLin, B.initialLin);
    qsub(dqAa, A.positionAng, A.initialAng);
    qsub(dqBa, B.positionAng, B.initialAng);
    const before = this.contacts.map((c) => {
      rotate(rA, A.positionAng, c.rA);
      rotate(rB, B.positionAng, c.rB);
      const C: V = [0, 0, 0];
      for (let i = 0; i < 3; i++) {
        const row = [n[3 * i], n[3 * i + 1], n[3 * i + 2]];
        const ja = cross3(t, rA, row as never);
        let v = c.C0[i] * (1 - alpha) + dot(row, dqA) - dot(row, dqB) + dot(ja, dqAa);
        const jb = cross3(t, rB, row.map((x) => -x) as never);
        v += dot(jb, dqBa);
        C[i] = v;
      }
      const pre = [0, 1, 2].map((i) => c.penalty[i] * C[i] + c.lambda[i]);
      return { lamOld: [...c.lambda], k: [...c.penalty], C, C0: [...c.C0], pre };
    });
    dual.call(this, alpha);
    this.contacts.forEach((c, j) => {
      const b = before[j], F0 = Math.min(b.pre[0], 0), bound = Math.abs(F0) * this.friction, demand = Math.hypot(b.pre[1], b.pre[2]);
      const clamped = demand > bound && demand > 0;
      const expect = [F0, clamped ? (b.pre[1] * bound) / demand : b.pre[1], clamped ? (b.pre[2] * bound) / demand : b.pre[2]];
      const scale = Math.max(Math.abs(F0), Math.abs(b.pre[1]), Math.abs(b.pre[2]), 1e-9);
      for (let i = 0; i < 3; i++) {
        const e = Math.abs(expect[i] - c.lambda[i]) / scale;
        if (e > worst) { worst = e; worstAt = `row ${i}, λ ${c.lambda[i]}, expected ${expect[i]}`; }
      }
      let tr = trace.get(c);
      if (!tr) trace.set(c, (tr = []));
      tr.push({ ...b, lamNew: [...c.lambda], bound, demand, clamped });
    });
  };
  type Rec = { origin: 'never written' | 'earlier iteration' | 'last iteration'; dLnBound?: number; dLnDemand?: number; boundStep: number; kC: number; lamOld: number; Cum: number; kt: number; anchor: number; kGrow: number };
  const recs: Rec[] = [];
  const lnSteps: number[] = [];
  const runs = new Map<string, number>(), runLengths: number[] = [];
  const everySince300 = new Map<string, number>();
  let prevLn = new Map<string, number>();
  let samples: { key: string; tr: It[] }[] = [];
  let last600 = 0;
  try {
    for (let step = 1; step <= 600; step++) {
      s.step();
      const counted = new Map<string, { tr: It[]; ln: number }>();
      for (const m of s.forces) {
        if (!(m instanceof Manifold)) continue;
        for (const c of m.contacts) {
          if (!(c.stick && atCone(c.lambda, m.friction)) || refSlip(m, c) > STICK) continue;
          const tr = trace.get(c);
          if (tr && tr.length === s.iterations) counted.set(refKey(m, c.feature), { tr, ln: Math.abs(c.lambda[0]) });
        }
      }
      if (step >= 300) {
        for (const [key, { tr, ln }] of counted) {
          const L = tr[tr.length - 1];
          let w = -1;
          for (let i = 0; i < tr.length; i++) if (!tr[i].clamped) w = i;
          const origin = w < 0 ? 'never written' : w === tr.length - 1 ? 'last iteration' : 'earlier iteration';
          const Ct = Math.hypot(L.C[1], L.C[2]), kt = (L.k[1] + L.k[2]) / 2;
          const rec: Rec = {
            origin, boundStep: L.bound / tr[0].bound,
            kC: Math.hypot(L.k[1] * L.C[1], L.k[2] * L.C[2]) / L.bound, lamOld: Math.hypot(L.lamOld[1], L.lamOld[2]) / L.bound,
            Cum: Ct * 1e6, kt, anchor: Math.hypot(L.C0[1], L.C0[2]) * (1 - s.alpha) / (Ct || 1), kGrow: kt / ((tr[0].k[1] + tr[0].k[2]) / 2),
          };
          if (origin === 'earlier iteration') { rec.dLnBound = Math.log(L.bound / tr[w].bound); rec.dLnDemand = Math.log(L.demand / tr[w].demand); }
          recs.push(rec);
          if (prevLn.has(key)) lnSteps.push(ln / prevLn.get(key)!);
          everySince300.set(key, (everySince300.get(key) ?? 0) + 1);
        }
        for (const key of counted.keys()) runs.set(key, (runs.get(key) ?? 0) + 1);
        for (const [key, len] of runs) if (!counted.has(key)) { runLengths.push(len); runs.delete(key); }
      }
      prevLn = new Map([...counted].map(([k, v]) => [k, v.ln]));
      if (step === 600) { samples = [...counted].slice(0, 3).map(([key, v]) => ({ key, tr: v.tr })); last600 = counted.size; }
    }
    for (const len of runs.values()) runLengths.push(len);
  } finally {
    Manifold.prototype.updateDual = dual;
  }
  console.log(`a, check: the recomputed pre-clamp force reproduces λ after each dual to ${worst.toExponential(2)} relative (worst ${worstAt || '-'})`);
  if (worst > 1e-9) {
    console.log('a: STOP, the recomputation does not reproduce the dual; no reading');
  } else {
    const by = (o: Rec['origin']) => recs.filter((r) => r.origin === o);
    const e = by('earlier iteration');
    console.log(`a, counted static contact-steps over 300-600: ${recs.length}; never written in the step ${share(recs.map((r) => r.origin === 'never written'))}, an earlier iteration ${share(recs.map((r) => r.origin === 'earlier iteration'))}, the last ${share(recs.map((r) => r.origin === 'last iteration'))}`);
    console.log(`  written earlier, clamped last (${e.length}): the limit's fall the larger part ${share(e.map((r) => -r.dLnBound! > r.dLnDemand!))}; median Δln bound ${f(median(e.map((r) => r.dLnBound!)))}, Δln demand ${f(median(e.map((r) => r.dLnDemand!)))}; bound_L/bound_first < 1 in ${share(e.map((r) => r.boundStep < 1))} (median ${f(median(e.map((r) => r.boundStep)))})`);
    for (const [name, rs] of [['written earlier', e], ['never written', by('never written')]] as const) {
      console.log(`  ${name}, at the last iteration (medians): |k_t·C_t|/limit ${f(median(rs.map((r) => r.kC)))}, |λ_old,t|/limit ${f(median(rs.map((r) => r.lamOld)))}, |C_t| ${f(median(rs.map((r) => r.Cum)))} µm, k_t ${f(median(rs.map((r) => r.kt)))} N/m, anchor share ${f(median(rs.map((r) => r.anchor)))}, k_t growth over the step ${f(median(rs.map((r) => r.kGrow)), 6)}; k_t growth > 1% in ${share(rs.map((r) => r.kGrow > 1.01))}, |k_t·C_t| > |λ_old,t| in ${share(rs.map((r) => r.kC > r.lamOld))}, anchor share > 0.5 in ${share(rs.map((r) => r.anchor > 0.5))}`);
    }
    console.log(`  across steps: λ_n after the step / the step before, median ${f(median(lnSteps), 6)}, below 1 in ${share(lnSteps.map((x) => x < 1))} (${lnSteps.length} pairs)`);
    const final = samples.length ? [...everySince300.entries()] : [];
    console.log(`  identity: ${everySince300.size} distinct contacts counted over 300-600; of the ${last600} counted at 600, in every step 300-600: ${final.filter(([, n]) => n === 301).length}; median run ${median(runLengths)} steps (${runLengths.length} runs)`);
    for (const { key, tr } of samples) {
      console.log(`  trace at step 600, contact ${key} (it: |λ_old,t| → demand |pre_t| / limit μ|pre_n|, λ_n, k_t, |C_t| µm, clamped):`);
      tr.forEach((it, i) => console.log(`    ${i}: ${f(Math.hypot(it.lamOld[1], it.lamOld[2]), 6)} → ${f(it.demand, 6)} / ${f(it.bound, 6)}, λ_n ${f(it.pre[0], 6)}, k_t ${f((it.k[1] + it.k[2]) / 2, 6)}, |C_t| ${f(Math.hypot(it.C[1], it.C[2]) * 1e6, 4)}, ${it.clamped ? 'clamped' : 'in the cone'}`));
    }
  }
}

// ---- b ----------------------------------------------------------------------------------------------------------------

type Flags = Partial<Pick<GpuParams3D, 'massPenalty' | 'startAtRest' | 'matchNearest' | 'faceBias' | 'reuseContacts'>>;
const ALL_OFF: Flags = { massPenalty: false, startAtRest: false, matchNearest: false, faceBias: false, reuseContacts: false };
const gpuCount = <T extends { stick: boolean; lam: number[] }>(cs: T[]) => cs.filter((c) => { const t = Math.hypot(c.lam[1], c.lam[2]); return c.stick && t > 0 && t >= Math.fround(CONE) * MU * Math.abs(c.lam[0]); });
const gpuKey = (c: { a: number; b: number; feature: number }) => `${c.a}:${c.b}:${c.feature}`;

async function qWorld(): Promise<World> {
  const w = await World.create({ device: gpu, maxBodies: 32, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0] });
  w.addBox({ size: [100, 1, 100], position: [0, -0.5, 0], fixed: true, friction: MU });
  for (const d of qDrop()) w.addBox({ size: [SIDE, SIDE, SIDE], position: d.p as never, rotation: d.q as never, friction: MU });
  return w;
}

const showCounts = (name: string, counts: number[]) => console.log(`${name}: at steps 100, 200, ..., 600: ${[100, 200, 300, 400, 500, 600].map((k) => counts[k - 1]).join(', ')}; peak ${Math.max(...counts)} at step ${counts.indexOf(Math.max(...counts)) + 1}; 300 → 600 ${counts[599] - counts[299] >= 0 ? '+' : ''}${counts[599] - counts[299]}`);

if (want('b')) {
  // b1, b2
  for (const flags of [{}, ...Object.keys(ALL_OFF).map((k) => ({ [k]: false }) as Flags)]) {
    const w = await qWorld();
    try {
      Object.assign(w.solver.params, flags);
      const counts: number[] = [];
      const sets: Set<string>[] = [];
      let at300 = { contacts: 0, stuck: 0 }, at600 = { contacts: 0, stuck: 0 };
      for (let step = 1; step <= 600; step++) {
        w.step();
        const cs = await w.solver.readContactList();
        const counted = new Set(gpuCount(cs).map(gpuKey));
        counts.push(counted.size);
        sets.push(counted);
        if (step === 300) at300 = { contacts: cs.length, stuck: cs.filter((c) => c.stick).length };
        if (step === 600) at600 = { contacts: cs.length, stuck: cs.filter((c) => c.stick).length };
      }
      const name = Object.keys(flags).length ? `b2 World, ${Object.keys(flags)[0]} off` : 'b1 World, default';
      showCounts(name, counts);
      if (!Object.keys(flags).length) {
        const last = sets[599];
        const runStart = (key: string) => { let k = 599; while (k > 0 && sets[k - 1].has(key)) k--; return k + 1; };
        const starts = [...last].map(runStart);
        const bins = [[1, 299], [300, 399], [400, 499], [500, 600]].map(([lo, hi]) => starts.filter((s0) => s0 >= lo && s0 <= hi).length);
        let reentries = 0;
        const seen = new Set<string>(), left = new Set<string>();
        for (let k = 299; k < 600; k++) {
          for (const key of sets[k]) { if (left.has(key)) { reentries++; left.delete(key); } seen.add(key); }
          for (const key of seen) if (!sets[k].has(key)) left.add(key);
        }
        console.log(`  b1 identity: step 600's ${last.size}: runs since ≤ 300 ${starts.filter((s0) => s0 <= 300).length}; run starts by bin 1-299, 300-399, 400-499, 500-600: ${bins.join(', ')}; re-entries over 300-600 ${reentries}; contacts ${at300.contacts} → ${at600.contacts}, with the stick bit ${at300.stuck} → ${at600.stuck} (300 → 600)`);
      }
    } finally {
      w.destroy();
    }
  }
  // b3
  const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');
  for (const flags of [{}, ALL_OFF]) {
    const s = refSolver();
    refQ(s);
    const g = new GpuSolver3D(gpu, s);
    try {
      Object.assign(g.params, flags);
      const counts: number[] = [];
      for (let step = 1; step <= 600; step++) {
        g.step();
        counts.push(gpuCount(await g.readContactList()).length);
      }
      showCounts(`b3 the reference's Q through GpuSolver3D, ${Object.keys(flags).length ? 'all five flags off' : 'its default flags'}`, counts);
    } finally {
      g.destroy();
    }
  }
  // b4 (and the base reference as the control: 18,493 counted, 36 at 300, 37 at 600 in after-stop-probe `pile`)
  for (const variant of ['base', 'reversed', 'nudge'] as const) {
    const s = refSolver();
    const boxes = refQ(s, variant);
    ids.clear();
    boxes.forEach((b, i) => ids.set(b, i));
    const counts = refCounts(s, 600);
    showCounts(`b4 reference, ${variant}${variant === 'base' ? '' : variant === 'reversed' ? ' creation order' : ' (cube 13 1 µm along x)'}; total ${counts.reduce((a, b) => a + b, 0)}`, counts);
  }
}

// ---- c ----------------------------------------------------------------------------------------------------------------

type Snap = { p: V[]; ke: number; vmax: number; count: number; slipping: number };
function windows(name: string, snaps: Map<number, Snap>) {
  console.log(`${name}:`);
  for (let w0 = 0; w0 < 3000; w0 += 600) {
    const a = snaps.get(w0 || 10)!, b = snaps.get(w0 + 600)!;
    let disp = 0;
    for (let i = 0; i < a.p.length; i++) disp = Math.max(disp, Math.hypot(...sub(b.p[i], a.p[i])));
    let keMax = 0, cMax = 0;
    for (let k = w0 + 10; k <= w0 + 600; k += 10) { keMax = Math.max(keMax, snaps.get(k)!.ke); cMax = Math.max(cMax, snaps.get(k)!.count); }
    console.log(`  ${w0}-${w0 + 600}: largest displacement ${(disp * 1000).toFixed(4)} mm; kinetic energy at the end ${b.ke.toExponential(2)} J (largest sample ${keMax.toExponential(2)}); largest speed at the end ${(b.vmax * 1000).toFixed(4)} mm/s; count at the end ${b.count} (largest sample ${cMax}), of them slipping ${b.slipping}`);
  }
}

/** World bodies' kinetic energy (box: m s²/6 about every axis; compound: its principal moments in its frame). */
function worldKe(bodies: Body[]): { ke: number; vmax: number } {
  let ke = 0, vmax = 0;
  for (const b of bodies) {
    if (b.fixed || b.shape === 'heightfield') continue;
    const comp = b.compound;
    const m = comp ? comp.mass : b.density * b.size[0] * b.size[1] * b.size[2];
    const I = comp ? comp.moments : [0, 1, 2].map(() => (m * b.size[0] * b.size[0]) / 6);
    const v = [...b.velocity], w = rotq(conj(b.rotation), [...b.angularVelocity]);
    ke += 0.5 * m * dot(v, v) + 0.5 * (I[0] * w[0] * w[0] + I[1] * w[1] * w[1] + I[2] * w[2] * w[2]);
    vmax = Math.max(vmax, Math.hypot(...v));
  }
  return { ke, vmax };
}

async function cWorld(scene: 'P' | 'Q'): Promise<Map<number, Snap>> {
  let w: World;
  let bodies: Body[];
  if (scene === 'P') {
    const { buildCompounds, COUNTS, groundHeights, pileLayout, worldOptions } = await import('../examples/compounds-scene.ts');
    w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)) });
    const sc = buildCompounds(w, COUNTS.start, groundHeights());
    sc.fill();
    bodies = sc.pile;
  } else {
    w = await qWorld();
    bodies = w.bodies.filter((b) => !b.fixed);
  }
  const snaps = new Map<number, Snap>();
  try {
    const bySlot = new Map(w.bodies.map((b) => [b.index, b]));
    for (let step = 1; step <= 3000; step++) {
      w.step();
      if (step % 10) continue;
      await w.read();
      const cs = gpuCount(await w.solver.readContactList());
      let slipping = 0;
      for (const c of cs) {
        const vel = (slot: number, r: number[]) => {
          const b = bySlot.get(slot);
          if (!b || b.fixed || b.shape === 'heightfield') return [0, 0, 0];
          const arm = rotq(b.rotation, r), wx = crossV([...b.angularVelocity], arm), v = [...b.velocity];
          return [v[0] + wx[0], v[1] + wx[1], v[2] + wx[2]];
        };
        const rel = sub(vel(c.a, c.rA), vel(c.b, c.rB)), vn = dot(rel, c.normal);
        if (Math.hypot(rel[0] - vn * c.normal[0], rel[1] - vn * c.normal[1], rel[2] - vn * c.normal[2]) * DT > STICK) slipping++;
      }
      const { ke, vmax } = worldKe(bodies);
      snaps.set(step, { p: bodies.map((b) => [...b.position]), ke, vmax, count: cs.length, slipping });
    }
  } finally {
    w.destroy();
  }
  return snaps;
}

function cRef(): Map<number, Snap> {
  const s = refSolver();
  const boxes = refQ(s);
  ids.clear();
  boxes.forEach((b, i) => ids.set(b, i));
  const snaps = new Map<number, Snap>();
  for (let step = 1; step <= 3000; step++) {
    s.step();
    if (step % 10) continue;
    let count = 0, slipping = 0;
    for (const m of s.forces) if (m instanceof Manifold) for (const c of m.contacts) if (c.stick && atCone(c.lambda, m.friction)) { count++; if (refSlip(m, c) > STICK) slipping++; }
    let ke = 0, vmax = 0;
    for (const b of boxes) {
      const w = rotq(conj(b.positionAng), b.velocityAng);
      ke += 0.5 * b.mass * dot(b.velocityLin, b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]);
      vmax = Math.max(vmax, Math.hypot(b.velocityLin[0], b.velocityLin[1], b.velocityLin[2]));
    }
    snaps.set(step, { p: boxes.map((b) => [...b.positionLin]), ke, vmax, count, slipping });
  }
  return snaps;
}

if (want('c')) {
  windows('c, Q World', await cWorld('Q'));
  windows('c, Q CPU reference', cRef());
  windows('c, P World (the pour of 2,000)', await cWorld('P'));
}

// ---- sink -------------------------------------------------------------------------------------------------------------

if (want('sink')) {
  const TH = (20 * Math.PI) / 180, MU_R = 0.5;
  for (const back of [0, 5]) {
    const s = refSolver();
    const q = [0, -Math.sin(TH / 2), 0, Math.cos(TH / 2)];
    const along = [Math.cos(TH), 0, Math.sin(TH)], normal = [-Math.sin(TH), 0, Math.cos(TH)];
    const ramp = new Rigid(s, [30, 4, 1], 0, MU_R, [0, 0, 0]);
    ramp.positionAng.set(q);
    const flush = [0, 1, 2].map((i) => -back * along[i] + (0.5 + SIDE / 2) * normal[i]);
    const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU_R, flush);
    box.positionAng.set(q);
    s.step();
    const depth = -dot(sub(box.positionLin, flush), normal);
    console.log(`sink, CPU reference, box ${back} m down the ramp: depth after step 1 ${(depth * 1000).toFixed(2)} mm (margin ${COLLISION_MARGIN * 1000} mm)`);
    for (const m of s.forces) {
      if (!(m instanceof Manifold)) continue;
      const n = [m.basis[0], m.basis[1], m.basis[2]];
      console.log(`  manifold ${m.bodyA === box ? 'box-ramp' : 'ramp-box'}: normal (${n.map((x) => x.toFixed(4)).join(', ')}), ${m.contacts.length} contacts`);
      for (const c of m.contacts) console.log(`    feature ${c.feature.toString(16)}: C0 (${[...c.C0].map((x) => (x * 1000).toFixed(3)).join(', ')}) mm, λ (${[...c.lambda].map((x) => x.toFixed(4)).join(', ')}), rA (${[...c.rA].map((x) => x.toFixed(3)).join(', ')}), rB (${[...c.rB].map((x) => x.toFixed(3)).join(', ')})`);
    }
  }
}

process.exit(0);
