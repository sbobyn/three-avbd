// STE-3767, stickByForce as a default candidate: the reference Pyramid explained. Which contacts decide differently
// from step 23, what that does to the stack, and which run is nearer an independent yardstick. Measurement only; CPU
// reference on the M4 Max: poses and contact records, no timings. Follows scripts/pyramid-stick-probe.ts (#371), which
// found where the runs part (step 23, 100 contacts kept with the option and re-anchored by default) and left the end
// state as "mixed".
//
//   node --experimental-transform-types --no-warnings scripts/stick-default-pyramid.ts [landing] [yardstick] [sensitivity] [long]
//
// The scene: scenePyramid, 136 bricks 1 × 0.5 × 0.5 (μ 0.5) at x pitch 1.01, rows 0.85 m apart, all released at once:
// the bottom row falls 0.25 m, each further row lands 0.35 m later. dt 1/60, 10 iterations, g 10 unless said.
//
// The yardsticks, stated before any run:
//   Y1 the ideal rigid answer. Every brick's load and every landing is vertical, on flat faces that contain the load
//      (a brick rests on two bricks, overlapping 0.50 and 0.49 m), so a rigid Coulomb pyramid with no bounce ends with
//      every brick at the x, y it was built at, level. Horizontal move from built and tilt are then errors, whatever
//      the rule. (The rest height is not used: the solver holds a margin and its own depth.)
//   Y2 the reference itself refined: iterations 10 → 200 at 1/60, and dt 1/60 → 1/240, compared at the same times
//      (5 s and 10 s). If both rules' refined runs agree with each other and with Y1, the yardstick does not depend on
//      the rule.
//   Y3 the default's own sensitivity: one brick moved 1 µm at the start. If that alone moves the end state by as much
//      as the option does, the 16-22 mm is the size of any change, not a property of the option.
//
// Parts and predictions, written 2026-12-06 before the first run (the commit that adds this file precedes it):
//   landing  default and stickByForce stepped together to step 120.
//            (1) At step 22 (the last step the runs are equal), every contact whose bit the two rules set differently,
//                by pair (ground-row 0, row 0-row 1), with its force as a share of the cone and its anchors' tangential
//                gap at the step's end. Predicted: all set by the option and clear by default, force under 0.1 of the
//                cone, gap over 10 µm; none the other way.
//            (2) Steps 23-120, each run on its own path: of loaded contact-steps, the share whose anchors were kept
//                from the step before, for the ground's contacts and for brick-brick contacts. Predicted: by default
//                under half kept in both groups over 23-60 (a landing moves every brick over 10 µm a step); with the
//                option over 90%.
//            (3) Mean and largest horizontal move from built, per row 0-3 and overall, at steps 22, 23, 26, 30, 40,
//                60, 90, 120. Predicted: by step 120 the default's bottom row has moved at least twice as far as the
//                option's (each landing above shifts it, and a re-taken anchor forgets the shift).
//   yardstick  both rules at (iterations, dt): (10, 1/60), (20, 1/60), (50, 1/60), (100, 1/60), (200, 1/60),
//            (10, 1/120), (10, 1/240), (50, 1/240), (200, 1/240). At 5 s and 10 s: largest and RMS horizontal move
//            from built (Y1), largest tilt, bricks over 1 mm and over 10 mm from built, deepest penetration, kinetic
//            energy; and the largest and RMS pose distance of every run from each rule's finest run (200, 1/240).
//            Predicted: Y1 holds as the limit: at (200, 1/240) both rules under 2 mm largest horizontal move at 10 s,
//            and within 1 mm of each other; the move falls monotonically with iterations at 1/60 for both rules. At
//            (10, 1/60) the option is nearer Y1 than the default in RMS horizontal move at 10 s, by under 2×
//            ("modestly better", my guess; about even odds it is the other way or a tie within 10%).
//   sensitivity  the default with brick 8 (the bottom row's middle) built 1 µm further along x, and the option the
//            same, each against its own unperturbed run: largest pose difference at steps 100, 300, 600 and the first
//            step over 1 mm. Predicted: the default's own 1 µm run ends at least 5 mm from the default at step 600
//            (within 4× of the option's 22 mm), and the option's is of the same order: the Pyramid at 10 iterations
//            is a chaotic path, and 16-22 mm is what any change gives.
//   long     both rules to step 3,000. Per 600-step window: bricks moving over 1 mm and over 10 mm, the largest
//            move; the kinetic energy every 10 steps (median and largest). At each window's end: bricks over 10 mm
//            from built, the largest horizontal move, the largest tilt, the deepest penetration, bricks that moved
//            over 10 µm in the last step. Predicted: neither stops by 3,000 (both have bricks over 10 µm a step);
//            the option has fewer bricks over 10 mm from built at every window end and a smaller largest move in at
//            least 4 of 5 windows; its kinetic-energy median is higher than the default's in at least 3 of 5 windows
//            (#371's fluctuation at the top), by under 10×.
//
// Added 2026-12-06 after `landing` and `sensitivity` first ran (outcomes at the end of this header), before `apart` ran:
//   apart    what the 16-22 mm between the runs is made of. `landing` showed the horizontal moves from built (up to
//            24 mm by step 120) are the landing's, nearly equal in both runs (row means within 0.7 mm), and
//            `sensitivity` showed neither run is chaotic at 1 µm by step 300. #371 read a 54 mm "drift" over 300-600
//            against a largest horizontal move of 27 mm, so the large moves are vertical. Both rules to step 3,000;
//            at steps 120, 300, 600, 1,200 and 3,000: the largest pose difference between the runs, its brick's row,
//            and its horizontal and vertical parts; the RMS horizontal and RMS vertical difference; and each run's
//            sag (the ideal rest height 0.25 + 0.5 row less the brick's z; the solver's own rest holds each contact
//            COLLISION_MARGIN, 10 mm, deep, so 10 mm a row is its floor): the top brick's and the RMS over bricks.
//            Predicted: at 300 and 600 the largest difference is at least 80% vertical and in the top four rows
//            (the stack's depth, summed up the rows, recovering at different rates); the RMS horizontal difference
//            is under 2 mm at every mark; both runs' top brick sags over 100 mm at step 300 and the sag falls toward
//            the margin's floor (160 mm for the top brick: so "over 100" is weak; sharper: over 250 mm at step 120,
//            under 200 mm by 3,000); the run with the smaller top sag at 600 is the option's (kept anchors, less
//            spreading: a guess, even odds).

//
// Outcomes (2026-12-06, CPU reference, M4 Max; the full figures are in docs/FINDINGS.md 2026-12-06). Predictions as
// written above; a MISSED one stays as written.
//   landing      Step 22 poses equal. 132 contacts set by the option and clear by default at step 23 (40 on the ground,
//                92 between rows 0 and 1), force 0.0008-0.0011 of the cone at the median (largest 0.0347), anchors
//                143-155 µm apart at the median (12-371); none the other way: held. Kept-anchor share: the default
//                under half early (ground 9.1%, bricks 1.5% over 23-60): held. The option "over 90%": MISSED (ground
//                82.0% then 98.9%, bricks 59.0% then 74.7%). Row 0 at step 120 "at least twice as far by default":
//                MISSED (2,052 µm against 1,679).
//   sensitivity  The default: 0.001 mm at 100 and 300, 0.928 mm at 600 (over 1 mm first at step 595). The option:
//                0.001 mm throughout. "At least 5 mm by 600 in the default": MISSED. Neither run is chaotic at 1 µm
//                over 600 steps, so the 16-22 mm between the rules is the rule, not the size of any change.
//   apart        "Mostly vertical": MISSED. Horizontal, in the upper rows: 13.15 mm at 120 (brick 134, row 14; 12.76
//                horizontal, 3.20 vertical), 16.07 at 300, 22.02 at 600 (brick 125, row 11), 21.59 at 1,200, 28.28 at
//                3,000.
//   long         Bricks over 10 mm from built at the five window ends: 42, 36, 29, 42, 45 by default; 23, 18, 19, 15,
//                14 with the option: held (fewer at every end). RMS 9.53, 9.53, 8.85, 10.31, 10.67 against 7.85, 7.41,
//                7.40, 7.03, 7.05. "KE median higher with the option in at least 3 windows": MISSED (lower in 4 of
//                5). "Largest window move smaller with the option in at least 4 of 5": MISSED (8.09, 12.27, 10.50,
//                4.84 against 8.94, 9.11, 8.32, 7.28). Neither stops (104 against 55 movers at 3,000): held.
//   yardstick    Y1 is the limit at 1/60: 200 iterations give 0.02 / 0.01 mm (largest / RMS) by default and 0.01 /
//                0.01 with the option; at (200, 1/240) 0.90 / 0.35 and 0.62 / 0.23, the two 0.84 / 0.31 mm apart.
//                "Monotone in iterations": MISSED (20 iterations are worse than 10 for both: 35.16 / 11.28 and
//                34.32 / 11.22 against 26.99 / 9.53 and 25.71 / 7.85). At 10 iterations the option is nearer Y1 at
//                every dt: 1/60 as above, 1/120 36.75 / 10.10 against 84.88 / 15.95, 1/240 39.55 / 12.74 against
//                109.61 / 32.85.

import { COLLISION_MARGIN, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold, type Contact } from '../src/avbd3d/ref/manifold.ts';
import { rotate, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenePyramid } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

type V = number[];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 2) => f(x * 1000, d);
const um = (x: number, d = 1) => f(x * 1e6, d);
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const rms = (xs: number[]) => Math.sqrt(xs.reduce((t, x) => t + x * x, 0) / Math.max(1, xs.length));
const ratio = (lam: ArrayLike<number>, mu: number) => (lam[0] < 0 && mu > 0 ? Math.hypot(lam[1], lam[2]) / (mu * Math.abs(lam[0])) : Infinity);
const label = (on: boolean) => (on ? 'stickByForce' : 'default');

const SIZE = 16;
/** Row of body index i (0 is the ground; bricks in creation order, row y has SIZE − y bricks). */
const rowOf: number[] = [-1];
for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE - y; x++) rowOf.push(y);

function pyramid(stickByForce: boolean, iterations = 10, div = 1, nudge?: (s: Solver) => void): Solver {
  const s = new Solver();
  scenePyramid(s);
  s.stickByForce = stickByForce;
  s.iterations = iterations;
  s.dt = s.dt / div;
  nudge?.(s);
  return s;
}
const index = (s: Solver) => new Map<Rigid, number>(s.bodies.map((b, i) => [b, i]));
const poses = (s: Solver) => s.bodies.map((b) => [...b.positionLin, ...b.positionAng]);
const manifolds = (s: Solver) => s.forces.filter((m): m is Manifold => m instanceof Manifold);
/** Horizontal move of every brick from where it was built (the ground left out). */
const moved = (at: V[], built: V[]) => at.slice(1).map((p, i) => Math.hypot(p[0] - built[i + 1][0], p[1] - built[i + 1][1]));
/** Tilt of each brick's z axis from vertical, degrees. */
const tilts = (s: Solver) => s.bodies.slice(1).map((b) => (Math.acos(Math.min(1, Math.abs(rotate(vec3(), b.positionAng, [0, 0, 1])[2]))) * 180) / Math.PI);
const apart = (x: V[], y: V[]) => x.map((p, i) => len3(sub(p, y[i])));
const deepest = (s: Solver) => Math.max(0, ...manifolds(s).flatMap((m) => m.contacts.map((c) => -(c.C0[0] - COLLISION_MARGIN))));
function kinetic(s: Solver): number {
  let e = 0;
  for (const b of s.bodies) {
    if (!(b.mass > 0)) continue;
    const q = b.positionAng, w = rotate(vec3(), [-q[0], -q[1], -q[2], q[3]], b.velocityAng);
    e += 0.5 * b.mass * dot(b.velocityLin, b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]);
  }
  return e;
}
/** The anchors' tangential gap at the current poses (world), a contact's slip as its kept anchors would measure it. */
function gap(m: Manifold, c: Contact): number {
  const a = transform(vec3(), m.bodyA!.positionLin, m.bodyA!.positionAng, c.rA), b = transform(vec3(), m.bodyB.positionLin, m.bodyB.positionAng, c.rB);
  const d = sub(a, b), n = [m.basis[0], m.basis[1], m.basis[2]], dn = dot(d, n);
  return len3([d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]]);
}

if (want('landing')) {
  const a = pyramid(false), b = pyramid(true);
  const ia = index(a), ib = index(b);
  const built = poses(a);
  const key = (ix: Map<Rigid, number>, m: Manifold, c: Contact) => `${ix.get(m.bodyA!)}-${ix.get(m.bodyB)}-${c.feature.toString(16)}`;
  const group = (ix: Map<Rigid, number>, m: Manifold) => { const r = [rowOf[ix.get(m.bodyA!)!], rowOf[ix.get(m.bodyB)!]].sort((x, y) => x - y); return r[0] < 0 ? 'ground' : 'brick'; };
  const keptStats = { default: { ground: [0, 0, 0, 0], brick: [0, 0, 0, 0] }, stickByForce: { ground: [0, 0, 0, 0], brick: [0, 0, 0, 0] } };
  let lastA = new Map<string, V3like>(), lastB = new Map<string, V3like>();
  type V3like = ArrayLike<number>;
  const marks = [22, 23, 26, 30, 40, 60, 90, 120];
  for (let step = 1; step <= 120; step++) {
    a.step();
    b.step();
    for (const [s, ix, last, name] of [[a, ia, lastA, 'default'], [b, ib, lastB, 'stickByForce']] as const) {
      const now = new Map<string, V3like>();
      for (const m of manifolds(s)) for (const c of m.contacts) {
        const k = key(ix, m, c);
        now.set(k, c.rA);
        if (step >= 23 && c.lambda[0] < 0) {
          const st = keptStats[name][group(ix, m)], w = step <= 60 ? 0 : 2;
          st[w + 1]++;
          if (last.get(k) === c.rA) st[w]++;
        }
      }
      if (name === 'default') lastA = now; else lastB = now;
    }
    if (step === 22) {
      const same = JSON.stringify(poses(a)) === JSON.stringify(poses(b));
      const cb = new Map<string, { m: Manifold; c: Contact }>();
      for (const m of manifolds(b)) for (const c of m.contacts) cb.set(key(ib, m, c), { m, c });
      const rows = new Map<string, { n: number; ratios: number[]; gaps: number[] }>();
      let total = 0, other = 0;
      for (const m of manifolds(a)) for (const c of m.contacts) {
        total++;
        const o = cb.get(key(ia, m, c));
        if (!o || o.c.stick === c.stick) continue;
        if (c.stick && !o.c.stick) { other++; continue; }
        const g = `${group(ia, m)} (rows ${[rowOf[ia.get(m.bodyA!)!], rowOf[ia.get(m.bodyB)!]].sort((x, y) => x - y).join('-')})`;
        const r = rows.get(g) ?? rows.set(g, { n: 0, ratios: [], gaps: [] }).get(g)!;
        r.n++;
        r.ratios.push(ratio(c.lambda, m.friction));
        r.gaps.push(gap(m, c));
      }
      console.log(`landing (1), step 22: poses ${same ? 'equal' : 'DIFFER'}; ${total} contacts; set by default and clear with the option: ${other}`);
      for (const [g, r] of rows) console.log(`  ${g}: ${r.n} set by the option, clear by default; force / cone median ${f(median(r.ratios), 4)}, largest ${f(Math.max(...r.ratios), 4)}; anchors' tangential gap median ${um(median(r.gaps))} µm, smallest ${um(Math.min(...r.gaps))}, largest ${um(Math.max(...r.gaps))}`);
    }
    if (marks.includes(step)) {
      for (const s of [a, b]) {
        const mv = moved(poses(s), built);
        const per = [0, 1, 2, 3].map((y) => { const xs = mv.filter((_, i) => rowOf[i + 1] === y); return `row ${y} ${um(xs.reduce((t, x) => t + x, 0) / xs.length)} / ${um(Math.max(...xs))}`; });
        console.log(`landing (3), step ${step}, ${label(s === b)}: horizontal move from built, mean / largest µm: ${per.join('; ')}; all ${um(mv.reduce((t, x) => t + x, 0) / mv.length)} / ${um(Math.max(...mv))}`);
      }
    }
  }
  for (const name of ['default', 'stickByForce'] as const) {
    const k = keptStats[name], pc = (n: number, d: number) => (d ? f((n / d) * 100, 1) : '-');
    console.log(`landing (2), ${name}: loaded contact-steps with kept anchors, steps 23-60 / 61-120: ground ${pc(k.ground[0], k.ground[1])}% of ${k.ground[1]} / ${pc(k.ground[2], k.ground[3])}% of ${k.ground[3]}; brick-brick ${pc(k.brick[0], k.brick[1])}% of ${k.brick[1]} / ${pc(k.brick[2], k.brick[3])}% of ${k.brick[3]}`);
  }
}

if (want('yardstick')) {
  const grid: [number, number][] = [[10, 1], [20, 1], [50, 1], [100, 1], [200, 1], [10, 2], [10, 4], [50, 4], [200, 4]];
  const out = new Map<string, { at: V[][]; line: string[] }>();
  let built: V[] = [];
  for (const [it, div] of grid) for (const on of [false, true]) {
    const s = pyramid(on, it, div);
    built = poses(s);
    const at: V[][] = [], line: string[] = [];
    for (let step = 1; step <= 600 * div; step++) {
      s.step();
      if (step === 300 * div || step === 600 * div) {
        const p = poses(s), mv = moved(p, built), t = tilts(s);
        at.push(p);
        line.push(`horizontal from built largest ${mm(Math.max(...mv))} mm, RMS ${mm(rms(mv))}; over 1 mm ${mv.filter((x) => x > 1e-3).length}, over 10 mm ${mv.filter((x) => x > 1e-2).length}; tilt largest ${f(Math.max(...t), 3)}°; deepest ${mm(deepest(s))} mm; KE ${kinetic(s).toExponential(2)} J`);
      }
    }
    out.set(`${it}/${div}/${on}`, { at, line });
    console.log(`yardstick ${label(on)}, ${it} iterations, dt 1/${60 * div}:\n  5 s: ${line[0]}\n  10 s: ${line[1]}`);
  }
  const fine = [out.get('200/4/false')!, out.get('200/4/true')!];
  const d = (x: V[], y: V[]) => { const v = apart(x, y); return `${mm(Math.max(...v))} / ${mm(rms(v))}`; };
  console.log(`yardstick, the two finest runs (200, 1/240) from each other, largest / RMS mm: 5 s ${d(fine[0].at[0], fine[1].at[0])}; 10 s ${d(fine[0].at[1], fine[1].at[1])}`);
  for (const [it, div] of grid) for (const on of [false, true]) {
    const r = out.get(`${it}/${div}/${on}`)!;
    console.log(`yardstick distance, ${label(on)} (${it}, 1/${60 * div}), largest / RMS mm at 5 s; 10 s: from the default's finest ${d(r.at[0], fine[0].at[0])}; ${d(r.at[1], fine[0].at[1])}; from the option's finest ${d(r.at[0], fine[1].at[0])}; ${d(r.at[1], fine[1].at[1])}`);
  }
}

if (want('sensitivity')) {
  for (const on of [false, true]) {
    const base = pyramid(on), nudged = pyramid(on, 10, 1, (s) => { s.bodies[8].positionLin[0] += 1e-6; s.bodies[8].initialLin[0] += 1e-6; });
    const at: string[] = [];
    let first = 0;
    for (let step = 1; step <= 600; step++) {
      base.step();
      nudged.step();
      const dmax = Math.max(...apart(poses(base), poses(nudged)));
      if (!first && dmax > 1e-3) first = step;
      if (step === 100 || step === 300 || step === 600) at.push(`step ${step} ${mm(dmax, 3)} mm`);
    }
    console.log(`sensitivity, ${label(on)} with brick 8 built 1 µm along x, from its own unperturbed run: ${at.join(', ')}; first over 1 mm at step ${first || 'never'}`);
  }
}

if (want('long')) {
  for (const on of [false, true]) {
    const s = pyramid(on);
    const built = poses(s);
    let start = poses(s), prev = start, ke: number[] = [];
    for (let step = 1; step <= 3000; step++) {
      if (step % 600 === 0) prev = poses(s);
      s.step();
      if (step % 10 === 0) ke.push(kinetic(s));
      if (step % 600 === 0) {
        const p = poses(s), win = apart(p, start).slice(1), mv = moved(p, built), last = apart(p, prev).slice(1);
        console.log(`long ${label(on)}, steps ${step - 600}-${step}: moved over 1 mm ${win.filter((x) => x > 1e-3).length}, over 10 mm ${win.filter((x) => x > 1e-2).length}, largest ${mm(Math.max(...win))} mm; KE median ${median(ke).toExponential(2)} J, largest ${Math.max(...ke).toExponential(2)}; at the end: over 10 mm from built ${mv.filter((x) => x > 1e-2).length}, largest horizontal ${mm(Math.max(...mv))} mm, RMS ${mm(rms(mv))}; tilt largest ${f(Math.max(...tilts(s)), 3)}°; deepest ${mm(deepest(s))} mm; bricks over 10 µm in the last step ${last.filter((x) => x > 1e-5).length}`);
        start = p;
        ke = [];
      }
    }
  }
}

if (want('apart')) {
  const a = pyramid(false), b = pyramid(true);
  const sag = (s: Solver) => s.bodies.slice(1).map((body, i) => 0.25 + 0.5 * rowOf[i + 1] - body.positionLin[2]);
  for (let step = 1; step <= 3000; step++) {
    a.step();
    b.step();
    if (![120, 300, 600, 1200, 3000].includes(step)) continue;
    const pa = poses(a), pb = poses(b), d = apart(pa, pb);
    const worst = d.indexOf(Math.max(...d));
    const h = pa.map((p, i) => Math.hypot(p[0] - pb[i][0], p[1] - pb[i][1])).slice(1), v = pa.map((p, i) => Math.abs(p[2] - pb[i][2])).slice(1);
    const sa = sag(a), sb = sag(b);
    console.log(`apart, step ${step}: largest difference ${mm(d[worst])} mm at brick ${worst} (row ${rowOf[worst]}): horizontal ${mm(h[worst - 1])}, vertical ${mm(v[worst - 1])}; RMS horizontal ${mm(rms(h))}, RMS vertical ${mm(rms(v))}; largest horizontal ${mm(Math.max(...h))}, largest vertical ${mm(Math.max(...v))}; sag top brick / RMS mm: default ${mm(sa[sa.length - 1])} / ${mm(rms(sa))}, stickByForce ${mm(sb[sb.length - 1])} / ${mm(rms(sb))}`);
  }
}

process.exit(0);
