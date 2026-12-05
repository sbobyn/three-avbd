// STE-3767: the reference's two new opt-ins, Solver.stickByForce (A) and Solver.carryRoundSlip (D)
// (src/avbd3d/ref/solver.ts, manifold.ts), on what #368's scratch patch did not cover. CPU reference only, on the M4 Max:
// poses and contact records, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/ref-stick-options.ts [slab] [scenes] [settle]
//
// Expectations, written 2026-12-05 before the first run:
//   slab    A tipped table's slab, a 1.2 × 0.8 × 0.05 m box (density 500, μ 0.6) lying flat on a fixed box turned 12°
//           (g 10, dt 1/60, 10 iterations), rested 300 steps, then nudged down the slope to 0.003 m/s (50 µm a step)
//           and, separately, 0.03 m/s (0.5 mm a step), its contacts kept; and with no nudge. "At rest from step k": every
//           step from k to 600 after the nudge moves under 1 µm. With A it is at rest within 5 steps of either nudge and
//           moves at most 0.15 mm over the 600 steps (Coulomb's stop from 0.03 m/s is 0.12 mm); by default it slides on
//           for 10-60 steps and moves 0.3-0.7 mm, as #368's 0.3 m box did (0.593 / 0.646 mm). A+D as A (no round part).
//   scenes  The reference scenes that pin friction (Static Friction, Dynamic Friction, Stack, Pyramid), at their own
//           settings, with A and with A+D against the default, steps 300 and 600. Static Friction: the same boxes hold
//           (move under 1 mm) and slide with A as by default, the held ones within 0.1 mm of the default's poses, the
//           sliding ones' distance within 1%. Dynamic Friction: every box's stop within 2% of the default's (#368's flat
//           push +0.60%). Stack within 0.05 mm; Pyramid within 1 mm (it is the largest, most order-sensitive scene).
//           A+D equal to A bit for bit in all four (no round part).
//   settle  #368's 12° box (0.3 m, density 500, μ 0.6, g 10) with no nudge, steps 300-1,500: why A settles uphill more
//           (0.104 against 0.078 mm over 600-1,200 after step 300). By default its contacts are now and then
//           re-anchored (the bit cleared when |C_t| reaches 1e-5 m during the settle), each time dropping the tangential
//           C0 gathered since; with A never (the force stays inside the cone). So A's anchors carry the landing's slip,
//           a larger |C0_t| than the default's, and the (1 − α)·C0 term draws the box back uphill toward where it
//           landed. Readout per 600-step window: re-anchored contact-steps (key matched, anchors not the last step's),
//           median |C0_t| at the step start, uphill move.
// First run (2026-12-05), stickByForce then tested ≤ 0.99 μ|λ_n|, as #368's candidate A:
//   slab  MISSED: the slab is still moving after its 300-step rest, nudge or none. Default: at rest from step 250
//         (none), 254 (0.003 m/s), 258 (0.03), 1.14-1.18 mm moved, downhill. A: from step 140, 140, 157, 0.42-0.45 mm,
//         uphill (−0.28 to −0.32). Not within 5 steps; the nudge changes little (first-step moves 34 / 307 µm).
//         A+D equal to A.
//   scenes  Static Friction: every box slides in both by step 600 (504-18,942 mm by default), so no held box to
//         compare; sliding distances within 0.16% (held: within 1%). Dynamic Friction: MISSED, the frictionless box
//         (μ 0) 158,471.6 mm against 159,216.2 (−0.47%, 955.9 mm); the others within 0.004%. Stack held (0.0000 mm).
//         Pyramid MISSED: 16.07 / 22.02 mm from the default at 300 / 600. A+D equal to A, bit for bit, in all four
//         (held). settle: did not run (the readout read the manifold before the box first touched; fixed).
// Changed after the first run: a frictionless contact counted as held (|λ_t| = 0 ≤ 0.99 · 0 · |λ_n|), so its
// anchors were kept, which the frictionless box should not feel; the test is now strictly under 0.99 μ|λ_n|, which
// differs from ≤ only there and at exact equality. Expected of the second run (written before it ran): the
// frictionless box equal to the default bit for bit... (MISSED or held, below); every other figure as in the first
// run to the digits printed.
// Second run (2026-12-05): held: the frictionless box 159,216.2 mm in both (Dynamic Friction's largest difference now
//   0.38 / 0.45 mm, the μ 0.5 box, 9,913.1 against 9,913.5 mm); every other figure as in the first run to the digits
//   printed. settle MISSED: neither re-anchors over steps 300-1,500 (0 of 4,800 matched contact-steps, both): the
//   default keeps every anchor too. A's kept anchors carry the larger tangential error, median |C0_t| 0.98 / 1.10 mm
//   against 0.71 / 0.65 mm by window; uphill −0.026 then 0.092 mm against 0.216 then 0.060.
// age (written before it ran): the step at which each contact's kept anchors were taken, read at step 300. With A,
//   within the landing's first 10 steps (the bit is set by force from the first in-cone step); by default later, the
//   first step with |C_t| under 1e-5 m. So A's anchors hold the slip of the whole landing, the default's only what
//   came after; that is the larger |C0_t| and the different settle.
// age outcome (2026-12-05): partly held. By default all four anchors date from step 39 (|C0_t| 0.730-0.732 mm at step
//   300): held, later than A's first. With A two date from step 8 (held, 0.783 mm) and two from step 169 (MISSED: those
//   two were re-anchored mid-settle, their force having passed 0.99 of the cone; 0.981 mm). So A's settle differs
//   because its contacts carry unequal errors from two anchorings, one in the landing and one at step 169, not only
//   the landing's slip.

import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

type V = number[];
type Opts = { stickByForce?: boolean; carryRoundSlip?: boolean };
const RULES: [string, Opts][] = [['default', {}], ['A', { stickByForce: true }], ['A+D', { stickByForce: true, carryRoundSlip: true }]];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };

/** A fixed 40 × 40 × 1 box turned `deg` about y, g 10, dt 1/60, 10 iterations, and a box of `size` resting on it. */
function onSlope(o: Opts, deg: number, size: V, density: number) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.iterations = 10;
  Object.assign(s, o);
  const th = (deg * Math.PI) / 180, tilt = [0, Math.sin(th / 2), 0, Math.cos(th / 2)];
  const up = [Math.sin(th), 0, Math.cos(th)], down = [Math.cos(th), 0, -Math.sin(th)];
  new Rigid(s, [40, 40, 1], 0, 0.6, up.map((u) => -0.5 * u)).positionAng.set(tilt);
  const box = new Rigid(s, size, density, 0.6, up.map((u) => u * (size[2] / 2 + 0.001)));
  box.positionAng.set(tilt);
  return { s, box, up, down };
}

if (want('slab')) {
  for (const [name, o] of RULES) for (const speed of [0, 0.003, 0.03]) {
    const { s, box, down } = onSlope(o, 12, [1.2, 0.8, 0.05], 500);
    for (let k = 0; k < 300; k++) s.step();
    box.velocityLin.set(down.map((x) => speed * x));
    const p0 = [...box.positionLin];
    let last = [...p0], rest = 0;
    const per: number[] = [];
    for (let k = 1; k <= 600; k++) {
      s.step();
      const d = len3(sub(box.positionLin, last));
      per.push(d);
      if (d >= 1e-6) rest = k + 1;
      last = [...box.positionLin];
    }
    const moved = len3(sub(box.positionLin, p0)), along = dot(sub(box.positionLin, p0), down);
    console.log(`slab ${name}, nudge ${speed} m/s: at rest from step ${rest > 600 ? 'never (by 600)' : rest}; moved ${f(moved * 1000)} mm over 600 steps (downhill ${f(along * 1000)}); first 5 steps ${per.slice(0, 5).map((x) => (x * 1e6).toFixed(1)).join(', ')} µm`);
  }
}

if (want('scenes')) {
  const run = (scene: string, o: Opts, steps: number) => {
    const s = new Solver();
    sceneByName(scene).build(s);
    Object.assign(s, o);
    const p0 = s.bodies.map((b) => [...b.positionLin]);
    const marks: V[][] = [];
    for (let k = 1; k <= steps; k++) {
      s.step();
      if (k % 300 === 0) marks.push(s.bodies.map((b) => [...b.positionLin, ...b.positionAng]));
    }
    return { p0, marks, bodies: s.bodies };
  };
  for (const scene of ['Static Friction', 'Dynamic Friction', 'Stack', 'Pyramid']) {
    const base = run(scene, {}, 600);
    for (const [name, o] of RULES.slice(1)) {
      const r = run(scene, o, 600);
      const apart = r.marks.map((m, w) => Math.max(...m.map((p, i) => len3(sub(p, base.marks[w][i])))));
      console.log(`scenes ${scene}, ${name}: largest body distance from the default ${apart.map((x) => f(x * 1000, 4)).join(' / ')} mm at steps 300 / 600; equal to A bit for bit: ${name === 'A' ? '-' : JSON.stringify(r.marks) === JSON.stringify(run(scene, RULES[1][1], 600).marks)}`);
      if (scene === 'Static Friction' || scene === 'Dynamic Friction') {
        const dyn = r.bodies.map((b, i) => ({ b, i })).filter(({ b }) => b.mass > 0);
        const dist = (marks: V[][], p0: V[], i: number) => len3(sub(marks[1][i], p0[i])) * 1000;
        console.log(`  per box at step 600, mm (default → ${name}): ${dyn.map(({ i }) => `${f(dist(base.marks, base.p0, i), 1)} → ${f(dist(r.marks, r.p0, i), 1)}`).join('; ')}`);
      }
    }
  }
}

if (want('settle')) {
  for (const [name, o] of RULES.slice(0, 2)) {
    const { s, box, down } = onSlope(o, 12, [0.3, 0.3, 0.3], 500);
    let prev = new Map<number, unknown>();
    const since = new Map<number, number>();
    const win = { re: 0, kept: 0, c0: [] as number[] };
    let p = [...box.positionLin];
    const out: string[] = [];
    for (let k = 1; k <= 1500; k++) {
      s.step();
      const m = s.forces.find((x) => x instanceof Manifold) as Manifold | undefined;
      const now = new Map<number, unknown>();
      for (const c of m?.contacts ?? []) {
        now.set(c.feature, c.rA);
        if (prev.get(c.feature) !== c.rA) since.set(c.feature, k);
        if (k > 300 && prev.has(c.feature)) {
          if (prev.get(c.feature) === c.rA) win.kept++;
          else win.re++;
          win.c0.push(Math.hypot(c.C0[1], c.C0[2]));
        }
      }
      prev = now;
      if (k === 300) {
        p = [...box.positionLin];
        out.push(`anchors at step 300 taken at steps ${(m?.contacts ?? []).map((c) => since.get(c.feature)).join(', ')}, |C0_t| ${(m?.contacts ?? []).map((c) => (Math.hypot(c.C0[1], c.C0[2]) * 1000).toFixed(3)).join(', ')} mm`);
      }
      if (k > 300 && (k - 300) % 600 === 0) {
        const d = sub(box.positionLin, p);
        out.push(`steps ${k - 600}-${k}: re-anchored ${win.re}, kept ${win.kept}, median |C0_t| ${median(win.c0).toExponential(2)} m (max ${Math.max(...win.c0).toExponential(2)}), uphill ${f(-dot(d, down) * 1000, 4)} mm`);
        win.re = 0; win.kept = 0; win.c0 = [];
        p = [...box.positionLin];
      }
    }
    console.log(`settle ${name}: ${out.join('; ')}`);
  }
}

process.exit(0);
