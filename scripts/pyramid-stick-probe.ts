// STE-3767: why the reference Pyramid (src/avbd3d/ref/scenes.ts scenePyramid: 136 bricks 1 × 0.5 × 0.5, μ 0.5, rows
// 0.85 m apart so each row drops 0.35 m onto the one below; dt 1/60, 10 iterations, g 10) ends 16-22 mm from the
// default with Solver.stickByForce (#370). Measurement only; CPU reference on the M4 Max, poses and contact records,
// no timings.
//
//   node --experimental-transform-types --no-warnings scripts/pyramid-stick-probe.ts [first] [classes] [end] [hyst] [ke]
//
// Contacts are named by body indices (creation order) and feature key. "Kept": a contact whose anchors are last
// step's (the same rA array). The shadow bit is the ported rule's (inside the cone and |C_t| < 1e-5 m; unchanged at
// the cone) recomputed in the stickByForce run from the same iterations (C_t as evaluate() computes it), so the two
// rules are compared on one trajectory.
//
// Parts and expectations, written 2026-12-05 before the first run:
//   first    default and stickByForce stepped together: the first step whose poses differ, and the contacts whose
//            anchors were kept in one run and not the other at that step. Expected: within the first landing (rows
//            fall 0.35 m, about step 16), at a brick-on-brick contact that stickByForce keeps (its force inside the
//            cone during the landing) while the default re-anchors it (|C_t| ≥ 1e-5 m); not a 0.99 re-anchoring.
//   classes  in the stickByForce run, steps 1-600, contact-steps where its bit differs from the shadow bit: (a) set
//            by force, shadow clear (|C_t| ≥ 1e-5 inside the cone): "keeps more"; (b) cleared by force at 0.99-0.999
//            of the cone while the shadow is set: the 12° box's step-169 event; (c) cleared at ≥ 0.999. And per contact
//            the bit's toggles. Expected: (a) dominates in the landing (steps 1-60) and stays the larger class to
//            step 600; (b) present but under 10% of the differing contact-steps; a few contacts toggle often (over
//            10 times), all in band (b), hovering about 0.99.
//   end      default against stickByForce at steps 300 and 600: kinetic energy, deepest penetration at the step start
//            (−(C0_n − margin)), the largest horizontal move of any brick from where it was built and the count over
//            10 mm, the largest brick move over 300-600 (drift), and the largest pose difference between the runs.
//            Expected: just different, not better or worse: both energies under 1e-3 J, depths within 0.1 mm of each
//            other, no brick over 10 mm from where it landed in either beyond the default's own figure ± 20%, drift
//            within 2× of each other.
//   hyst     (run-time patch only; run whatever classes shows) hysteresis: the bit set under 0.99 of the cone, cleared
//            only at ≥ 0.999 (SLIDING_CONE_FRACTION) or when λ_n does not push; between, unchanged. Its toggles and
//            its end state against the default. Expected: band (b) toggles gone (none over 10); the end state still
//            16-22 mm from the default, because class (a) is what moves the Pyramid.
//
// First run (2026-12-05):
//   first    held in kind: poses first differ at step 23 (not about 16), at the bottom row's ground contacts (bodies
//            14-16 on 0) that stickByForce keeps and the default re-anchors, their force 0.0000-0.0347 of the cone,
//            the default's bit clear (|C_t| ≥ 1e-5 m); 100 contacts differ so at that step. Not a 0.99 event.
//   classes  (a) 14,672 / 115,741 contact-steps (1-60 / 61-600): held, the largest. (b) 0 / 5,992: held, 3.5% of the
//            differing contact-steps over 61-600. (c) 100 / 49,695 (29%), not predicted. Toggles MISSED: 2,119 contacts
//            toggle, 1,261 over 10 times (max 132), 4,728 toggles in the 0.98-0.999 band on 1,042 contacts; the
//            default's bit toggles as much (1,569 contacts over 10 times, max 121). Not a few contacts about 0.99.
//   end      MISSED in part. Kinetic energy default 5.39e-3 / 3.14e-5 J at 300 / 600, stickByForce 2.68e-3 / 1.96e-3
//            (60× the default's at 600). Deepest 24.55 / 12.23 mm against 24.95 / 13.41 (1.2 mm deeper at 600, not
//            within 0.1). Largest horizontal move from built 27.0 against 25.7 mm; bricks over 10 mm 42 against 23
//            (fewer with the option, not within 20%). Drift 300-600 54.4 against 48.6 mm (held, within 2×). 16.07 /
//            22.02 mm from the default, as #370.
//   hyst     MISSED: the band toggles fall from 4,728 to 3,818 (1,010 contacts), not gone; 1,200 contacts over 10.
//            End state 21.05 / 20.71 mm from the default (held: still 16-22). Kinetic 4.94e-3 / 2.36e-4 J.
// ke (written before it ran): the stickByForce run's 1.96e-3 J at step 600 is in a few bricks of the top rows: the three
//   largest hold over 90% of it, and the energy is still falling over steps 500-600 (the Pyramid has not finished
//   settling with the option by step 600; by default it has).
// ke outcome (2026-12-05): MISSED. The energy is spread: the three largest bricks hold 6.8, 6.4 and 5.4% (top rows,
//   z 7.1-7.6 m, 29-33 mm/s) with the option, 3.8, 3.1, 2.6% by default (z 5.6-6.1 m, 2.6-3.1 mm/s). It is not
//   falling: every 25 steps over 500-600 it reads 7.3e-4, 6.8e-3, 5.9e-4, 2.6e-4, 2.0e-3 J with the option and 1.5e-3,
//   3.0e-4, 5.3e-4, 4.0e-4, 3.1e-5 by default. Neither Pyramid is still at step 600; the step-600 energies are
//   snapshots of a fluctuation, an order of magnitude larger with the option at the top of the Pyramid.

import { COLLISION_MARGIN, STICK_THRESH, SLIDING_CONE_FRACTION, STICK_FORCE_FRACTION, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold, type Contact } from '../src/avbd3d/ref/manifold.ts';
import { qsub, rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenePyramid } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

type V = number[];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const ratio = (lam: ArrayLike<number>, mu: number) => (lam[0] < 0 && mu > 0 ? Math.hypot(lam[1], lam[2]) / (mu * Math.abs(lam[0])) : Infinity);

function pyramid(stickByForce: boolean): Solver {
  const s = new Solver();
  scenePyramid(s);
  s.stickByForce = stickByForce;
  return s;
}
const index = (s: Solver) => new Map<Rigid, number>(s.bodies.map((b, i) => [b, i]));
function contacts(s: Solver, ix: Map<Rigid, number>): Map<string, { m: Manifold; c: Contact }> {
  const out = new Map<string, { m: Manifold; c: Contact }>();
  for (const m of s.forces) if (m instanceof Manifold) for (const c of m.contacts) out.set(`${ix.get(m.bodyA!)}-${ix.get(m.bodyB!)}-${c.feature.toString(16)}`, { m, c });
  return out;
}
const poses = (s: Solver) => s.bodies.map((b) => [...b.positionLin, ...b.positionAng]);

// ---- the shadow bit: the ported rule on the stickByForce run's own iterations ---------------------------------------

const shadow = new WeakMap<Contact, boolean>();
const ported = Manifold.prototype.updateDual;
const portedInit = Manifold.prototype.initialize;
let hysteresis = false;
function install(): void {
  Manifold.prototype.initialize = function (this: Manifold): boolean {
    const old = new Map(this.contacts.map((c) => [c.feature, c]));
    const out = portedInit.call(this);
    // The shadow bit carries over by key, as the bit does
    for (const c of this.contacts) { const p = old.get(c.feature); shadow.set(c, p ? shadow.get(p) ?? false : false); }
    return out;
  };
  Manifold.prototype.updateDual = function (this: Manifold, alpha: number): void {
    const A = this.bodyA!, B = this.bodyB!, b = this.basis;
    const start = this.solver.stepStartArms;
    const dqA = sub(A.positionLin, A.initialLin), dqB = sub(B.positionLin, B.initialLin);
    const dqAa = qsub(vec3(), A.positionAng, A.initialAng), dqBa = qsub(vec3(), B.positionAng, B.initialAng);
    const rA = vec3(), rB = vec3();
    const pre = this.contacts.map((c) => {
      rotate(rA, start ? A.initialAng : A.positionAng, c.rA);
      rotate(rB, start ? B.initialAng : B.positionAng, c.rB);
      const Ct: V = [0, 0];
      for (let i = 1; i < 3; i++) {
        const row = [b[3 * i], b[3 * i + 1], b[3 * i + 2]];
        const ja = [rA[1] * row[2] - rA[2] * row[1], rA[2] * row[0] - rA[0] * row[2], rA[0] * row[1] - rA[1] * row[0]];
        const jb = [-(rB[1] * row[2] - rB[2] * row[1]), -(rB[2] * row[0] - rB[0] * row[2]), -(rB[0] * row[1] - rB[1] * row[0])];
        Ct[i - 1] = c.C0[i] * (1 - alpha) + dot(row, dqA) - dot(row, dqB) + dot(ja, dqAa) + dot(jb, dqBa);
      }
      return { Ct, pt: [c.penalty[1] * Ct[0] + c.lambda[1], c.penalty[2] * Ct[1] + c.lambda[2]], bit: c.stick };
    });
    ported.call(this, alpha);
    this.contacts.forEach((c, j) => {
      const { Ct, pt, bit } = pre[j];
      if (Math.hypot(pt[0], pt[1]) <= Math.abs(c.lambda[0]) * this.friction) shadow.set(c, Math.hypot(Ct[0], Ct[1]) < STICK_THRESH);
      if (hysteresis) {
        const r = ratio(c.lambda, this.friction);
        c.stick = r < STICK_FORCE_FRACTION ? true : r >= SLIDING_CONE_FRACTION ? false : bit;
      }
    });
  };
}
function restore(): void {
  Manifold.prototype.initialize = portedInit;
  Manifold.prototype.updateDual = ported;
}

// ---- end-state readouts -----------------------------------------------------------------------------------------------

function kinetic(s: Solver): number {
  let e = 0;
  for (const b of s.bodies) {
    if (!(b.mass > 0)) continue;
    // ω in the body frame: rotate by the inverse rotation
    const q = b.positionAng, inv = [-q[0], -q[1], -q[2], q[3]];
    const w = rotate(vec3(), inv, b.velocityAng);
    e += 0.5 * b.mass * dot(b.velocityLin, b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]);
  }
  return e;
}
const deepest = (s: Solver) => Math.max(0, ...s.forces.filter((m): m is Manifold => m instanceof Manifold).flatMap((m) => m.contacts.map((c) => -(c.C0[0] - COLLISION_MARGIN))));

type Run = { s: Solver; built: V[]; at300: V[]; at600: V[]; ke: number[]; depth: number[]; toggles: Map<string, number>; bandToggles: Map<string, number> };
/** One run to step 600 with the toggles of each contact's bit (and those that happen in the 0.99-0.999 band). */
function run(stickByForce: boolean, hyst: boolean, each?: (step: number, s: Solver, ix: Map<Rigid, number>) => void): Run {
  hysteresis = hyst;
  install();
  try {
    const s = pyramid(stickByForce);
    const ix = index(s);
    const built = poses(s);
    const r: Run = { s, built, at300: [], at600: [], ke: [], depth: [], toggles: new Map(), bandToggles: new Map() };
    let last = new Map<string, boolean>();
    for (let step = 1; step <= 600; step++) {
      s.step();
      const now = new Map<string, boolean>();
      for (const [key, { m, c }] of contacts(s, ix)) {
        now.set(key, c.stick);
        if (last.has(key) && last.get(key) !== c.stick) {
          r.toggles.set(key, (r.toggles.get(key) ?? 0) + 1);
          const q = ratio(c.lambda, m.friction);
          if (q >= 0.98 && q < SLIDING_CONE_FRACTION) r.bandToggles.set(key, (r.bandToggles.get(key) ?? 0) + 1);
        }
      }
      last = now;
      each?.(step, s, ix);
      if (step === 300 || step === 600) { (step === 300 ? r.at300 : r.at600).push(...poses(s)); r.ke.push(kinetic(s)); r.depth.push(deepest(s)); }
    }
    return r;
  } finally {
    restore();
    hysteresis = false;
  }
}

// ---- parts ------------------------------------------------------------------------------------------------------------

if (want('first')) {
  const a = pyramid(false), b = pyramid(true);
  const ia = index(a), ib = index(b);
  let ka = new Map<string, unknown>(), kb = new Map<string, unknown>();
  for (let step = 1; step <= 600; step++) {
    const pa = contacts(a, ia), pb = contacts(b, ib);
    a.step();
    b.step();
    const ca = contacts(a, ia), cb = contacts(b, ib);
    const same = JSON.stringify(poses(a)) === JSON.stringify(poses(b));
    if (!same) {
      const diff: string[] = [];
      for (const [key, { m, c }] of cb) {
        const o = ca.get(key);
        const keptA = o ? ka.get(key) === o.c.rA : false, keptB = kb.get(key) === c.rA;
        if (!o || keptA !== keptB) {
          const prevB = pb.get(key), prevA = pa.get(key);
          diff.push(`${key}: ${keptB ? 'kept' : 'fresh'} with stickByForce, ${keptA ? 'kept' : o ? 'fresh' : 'absent'} by default; last step's force at ${f(prevB ? ratio(prevB.c.lambda, m.friction) : NaN, 4)} of the cone (default run ${f(prevA ? ratio(prevA.c.lambda, prevA.m.friction) : NaN, 4)}), bits ${prevB?.c.stick} / ${prevA?.c.stick}`);
        }
      }
      console.log(`first: poses first differ at step ${step}; contacts kept in one run and not the other at that step (${diff.length}):\n  ${diff.slice(0, 12).join('\n  ')}`);
      break;
    }
    ka = new Map([...ca].map(([k, v]) => [k, v.c.rA]));
    kb = new Map([...cb].map(([k, v]) => [k, v.c.rA]));
  }
}

if (want('classes')) {
  const cls = { a: [0, 0], b: [0, 0], c: [0, 0], same: [0, 0] };
  const r = run(true, false, (step, s) => {
    const w = step <= 60 ? 0 : 1;
    for (const m of s.forces) if (m instanceof Manifold) for (const c of m.contacts) {
      const sh = shadow.get(c) ?? false, q = ratio(c.lambda, m.friction);
      if (c.stick === sh) cls.same[w]++;
      else if (c.stick) cls.a[w]++;
      else if (q < SLIDING_CONE_FRACTION) cls.b[w]++;
      else cls.c[w]++;
    }
  });
  const often = [...r.toggles].filter(([, n]) => n > 10);
  console.log(`classes, stickByForce run, contact-steps 1-60 / 61-600: same bit ${cls.same.join(' / ')}; (a) set by force, shadow clear ${cls.a.join(' / ')}; (b) cleared in 0.99-0.999, shadow set ${cls.b.join(' / ')}; (c) cleared at ≥ 0.999, shadow set ${cls.c.join(' / ')}`);
  console.log(`  toggles: ${r.toggles.size} contacts toggled; over 10 times ${often.length} (max ${Math.max(0, ...r.toggles.values())}); toggles in the 0.98-0.999 band ${[...r.bandToggles.values()].reduce((x, y) => x + y, 0)} on ${r.bandToggles.size} contacts`);
}

if (want('end') || want('hyst')) {
  const show = (name: string, r: Run, base?: Run) => {
    const moved = (at: V[]) => at.map((p, i) => Math.hypot(p[0] - r.built[i][0], p[1] - r.built[i][1]));
    const m600 = moved(r.at600).slice(1);
    const drift = Math.max(...r.at600.map((p, i) => len3(sub(p, r.at300[i]))));
    const apart = (x: V[], y: V[]) => Math.max(...x.map((p, i) => len3(sub(p, y[i]))));
    console.log(`end ${name}: kinetic ${r.ke.map((e) => e.toExponential(2)).join(' / ')} J at 300 / 600; deepest ${r.depth.map((d) => f(d * 1000, 3)).join(' / ')} mm; largest horizontal move from built ${f(Math.max(...m600) * 1000, 1)} mm, over 10 mm ${m600.filter((x) => x > 0.01).length} bricks; drift 300-600 ${f(drift * 1000, 3)} mm` + (base ? `; from the default ${f(apart(r.at300, base.at300) * 1000, 2)} / ${f(apart(r.at600, base.at600) * 1000, 2)} mm` : ''));
    if (base) console.log(`  toggles: ${r.toggles.size} contacts; over 10 times ${[...r.toggles.values()].filter((n) => n > 10).length} (max ${Math.max(0, ...r.toggles.values())}); in the 0.98-0.999 band ${[...r.bandToggles.values()].reduce((x, y) => x + y, 0)} on ${r.bandToggles.size} contacts`);
  };
  const base = run(false, false);
  show('default', base);
  console.log(`  toggles: ${base.toggles.size} contacts; over 10 times ${[...base.toggles.values()].filter((n) => n > 10).length} (max ${Math.max(0, ...base.toggles.values())})`);
  show('stickByForce', run(true, false), base);
  if (want('hyst')) show('stickByForce with hysteresis', run(true, true), base);
}

if (want('ke')) {
  for (const sbf of [false, true]) {
    const trend: string[] = [];
    const r = run(sbf, false, (step, s) => { if (step >= 500 && step % 25 === 0) trend.push(kinetic(s).toExponential(2)); });
    const per = r.s.bodies.map((b, i) => {
      if (!(b.mass > 0)) return { i, e: 0, v: 0, z: 0 };
      const q = b.positionAng, w = rotate(vec3(), [-q[0], -q[1], -q[2], q[3]], b.velocityAng);
      return { i, e: 0.5 * b.mass * dot(b.velocityLin, b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]), v: len3(b.velocityLin), z: b.positionLin[2] };
    }).sort((x, y) => y.e - x.e);
    const total = per.reduce((t, x) => t + x.e, 0);
    console.log(`ke ${sbf ? 'stickByForce' : 'default'}: ${total.toExponential(2)} J at step 600; trend 500-600 ${trend.join(', ')}; the three largest ${per.slice(0, 3).map((x) => `brick ${x.i} (z ${f(x.z, 2)} m) ${f((x.e / total) * 100, 1)}%, ${f(x.v * 1000, 2)} mm/s`).join('; ')}`);
  }
}

process.exit(0);
