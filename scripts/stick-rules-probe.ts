// STE-3767: candidate stick rules against the creep, in the CPU reference (src/avbd3d/ref) only. Measurement: no
// change under src/. The rules are run-time patches of the reference's Manifold.prototype.initialize and
// .updateDual, made by this script and restored after each run; with every candidate off the prototype holds the
// ported methods themselves, so the default path is the reference's own code (bound 6).
//
//   node --experimental-transform-types --no-warnings scripts/stick-rules-probe.ts [check] [b1] [b2] [b3] [b4] [b5] [ramp] [diag] [diag2] [R2] [diag3] [D] [D2]
//
// The reading under test (#366): anchors are taken afresh each step unless the stick bit was set, and the dual sets
// the bit only inside the cone and only when |C_t| < STICK_THRESH (1e-5 m). So a body that moves more than 10 µm a
// step is damped, not held, and never sticks again. Round parts (a capsule pair: manifold.ts `keep = !this.rolling`)
// never keep their anchors, whatever the bit.
//
// Candidates (all opt-in; the patch keeps the reference's own code when off):
//   A  stick by force: after each dual, the bit is set when the last λ is strictly inside the cone,
//      λ_n < 0 and |λ_t| ≤ 0.99 μ|λ_n|, whatever |C_t| is. Anchors kept as now (bit set, not a round pair).
//   B  the error test scaled with dt: the bit (still only inside the cone) when |C_t| < v_rest · dt, v_rest = 0.01 m/s.
//      Why that speed: it is the repo's existing rest speed (src/comparison/final-window.ts REST_SPEED), not taken
//      from these scenes; at 1/60 it is 0.167 mm a step, above the creep speeds measured so far (the reference
//      capsule 0.07 mm/s, the chair 0.46 mm/s, the pour's tables' median 0.06 mm a step, 3.6 mm/s) and 1/200 of the
//      2 m/s push. It does not cover the tables' fastest steps (0.39 mm a step, #366).
//   C  keep the anchors when the key matches and the last λ was inside the cone (same test as A), without the bit.
//      In the reference the bit does nothing else, so under C it is unused.
//   R  (added; from #366's sites) the rolling case untangled: a round pair keeps its anchors under the rule in force
//      when the round side's body-local contact point moved less than ε = 1e-5 m since the last step (it is not
//      rolling). Combined with each of the above, and alone (the default bit with R).
//   Configurations: default, R, A, A+R, B, B+R, C, C+R. R changes nothing where neither body is a capsule.
//
// Patch mechanics: initialize is wrapped so the ported method always takes fresh anchors (each old contact's bit
// cleared for the call, restored after); then for every contact matched by key the wrapper sets the bit the ported
// method would have (prev.stick, released at the cone with releaseSlidingAnchors), applies the rule's keep test, and
// for a kept contact puts back the old anchors and recomputes C0 exactly as the ported method does. Check part:
// the wrapper with the default rule reproduces the unpatched reference bit for bit in every scene below. B
// recomputes C_t as evaluate() does (step-start arms for a round pair) and checks its recomputation reproduces the
// dual's λ_t inside the cone to 1e-9 relative.
//
// Scenes (dt 1/60, 10 iterations unless named; z up):
//   b1   the #364 reference scene: a 40 × 40 × 1 fixed box turned 6°, μ 0.6, g 10; a capsule (r 0.04, half length
//        0.15, density 500) lying along the fall line, and a 0.3 m box (density 500); downhill per 600-step window
//        to step 2,400. Fallback for a rule that cannot apply to round parts: the same box on 12° (μ 0.6, g 10),
//        rested 300 steps, nudged down the slope to 0.003 m/s (50 µm a step) and, separately, 0.03 m/s, keeping its
//        contacts; its move over steps 600-1200 after the nudge.
//   b2   a 0.3 m box (density 1, μ 0.5, g 9.81) on a fixed 30 × 4 × 1 box turned 35° (> atan 0.5 = 26.6°), from rest
//        at 10 m up the slope: acceleration from the velocity at steps 60 and 120; Coulomb 1.6090 m/s². The #351
//        flat push: rested 60 steps, 2 m/s along x with its contacts kept, to the first step with speed along x ≤ 0
//        (≤ 200 steps); Coulomb 4 / (2 · 0.5 · 9.81) = 407.7 mm.
//   b3   a sphere (a capsule of half length 0, r 0.04, density 500) and a capsule (r 0.04, half length 0.15, density
//        500, axis across the slope), on b1's 6° box, from rest: downhill after 300 steps.
//   b4   b2's flat push after the stop: the largest move along x over the next 300 steps, releaseSlidingAnchors off
//        and on.
//   b5   #351's stack of 10 and 3 × 3 × 3 pile (1 m cubes, density 1, μ 0.5, g 9.81, on a 100 × 100 × 1 floor):
//        the largest body distance from the default's pose at step 300.
//   ramp (not a bound; read for b4's warning) #351's bound 7: a box pushed up 20° at 2 m/s after resting 60 steps;
//        the stop (up-slope speed < 1e-3 m/s) and the largest move over the next 300 steps, release off and on.
//
// Bounds (the lead's, fixed 2026-12-05 before this ran):
//   1. b1's capsule ≤ 0.05 mm per window after step 600; or, for a rule that cannot apply to round parts, b1's
//      nudged box ≤ 0.05 mm over steps 600-1200 after the nudge.
//   2. b2's acceleration within 2% of g(sin θ − μ cos θ); b2's flat stop within 2% of v²/(2μg), default against
//      candidate. Reading taken before the run: the default itself is about 3.1× Coulomb on the reference's flat
//      (1271.7 mm, #351: its keys change at the second step, STE-3763), so the flat half is recorded twice, against
//      Coulomb as written and against the default's figure, and both are reported; the lead rules on it.
//   3. b3 within 2% of the default's distance, sphere and capsule.
//   4. b4 ≤ 0.22 mm, release off and on.
//   5. b5 within 0.05 mm of the default at step 300.
//   6. default path bit-identical: true by construction (the prototype is restored to the ported methods); the check
//      part also runs the wrapper with the default rule against it.
//   Bounds 2-5 failing rule a candidate out. At most one adjust-and-retry per candidate; first figures kept.
//
// Predictions, written 2026-12-05 before the first run (cells: default | R | A | A+R | B | B+R | C | C+R):
//   check  wrapper with the default rule: 0 m difference in every scene; B's recomputation within 1e-9.
//   b1 capsule  0.70-0.75 mm per window (measured in #364) | ≤ 0.05 (the capsule slides along its axis, so its own
//        contact points stay put and R keeps its anchors; its creep, 1.2 µm a step, is under 1e-5 m so the default
//        bit is set) | 0.70-0.75 (A cannot reach a round pair) | ≤ 0.05 | 0.70-0.75 | ≤ 0.05 | 0.70-0.75 | ≤ 0.05.
//        The box: ≤ 0.05 in every configuration.
//   b1 nudged box (for A, B, C without R): the default comes to rest within 10 steps of either nudge, so this scene
//        does not show the lock-out (its anchors were kept through the rest, and the nudge is held back by them);
//        A, B, C the same: all ≤ 0.05 mm over 600-1200.
//   b2 incline  default within 2% of Coulomb (it slides at the cone); every candidate within 2% of the default
//        (at the cone A and C release, B never sets the bit; R not in play).
//   b2 flat  default 1271.7 mm (#351), not within 2% of Coulomb. A and C: inside the cone during the under-ramped
//        slide they keep anchors, so friction builds faster: they stop sooner, between 408 and 1,272 mm, not within 2%
//        of either figure. B: within 2% of the default (2 m/s is 200× its speed; it sets the bit only in the last
//        steps).
//   b3  every configuration within 2% of the default; without R bit-identical to it (the bit does not move a round
//        pair's anchors); with R the first steps from rest keep the anchors, a second-order effect on rolling.
//   b4  default ≈ 0 mm (the reference escapes through the key change, #351), off and on. A and C: over 0.22 mm,
//        with release off (anchors kept through the slide, the stop drawn back by (1 − α)·C0 a step); on: A
//        unchanged (A already drops the bit at the cone), C likewise. B: ≤ 0.22 mm off and on (at most 0.167 mm of
//        C0 at the stop).
//   b5  every candidate within 0.05 mm of the default (resting contacts are inside the cone with |C_t| far under
//        1e-5 m, so every rule sets the same bits).
//   ramp  default as #351 (slides back 36.6 mm off; on: within 10 mm); B the same; A and C keep anchors through the
//        up-slide's under-ramped part and slide back as far as the default or farther, off; on, within 10 mm.

// First run (2026-12-05, every part but diag; figures in docs/FINDINGS.md):
//   check  held: bit for bit in every scene; B's recomputation 0 relative, 0 of 923,958 bits otherwise.
//   b1 capsule  default held (0.748, 0.712, 0.703). R, A+R, B+R, C+R: MISSED, 0.747-0.748, 0.712, 0.703 (R changes
//        nothing). A, B, C: held (unchanged). Box: held, under 0.07 mm, but moving uphill (−0.057, −0.015, −0.004).
//   b1 nudged box  MISSED: the default does not come to rest: 0.593 / 0.646 mm over 0-600 after the nudge and
//        0.076 / 0.058 over 600-1200, uphill (−0.057 / −0.039). A 0.120 / 0.129 then 0.105 / 0.096 (uphill); B 0.263
//        / 0.704 then 0.077 / 0.058; C equal to A to the digit.
//   b2 incline  held: 1.6074 m/s² everywhere, −0.09% from Coulomb.
//   b2 flat  MISSED on the default's figure: 507.8 mm at step 33 (1.245× Coulomb), not #351's 1,271.7 (that was its
//        dt 1/30 trace; #351's bound 3 gives 1.261× at 1/60). A and C: MISSED, 510.8 (+0.60% from the default, not
//        sooner); B held, equal.
//   b3  held: 0.000% everywhere (R included).
//   b4  MISSED: the default moves 0.305 / 0.307 mm (off / on), not about 0; A and C 0.307 / 0.307 (MISSED: not over
//        0.22 by a pull-back of their own); B 0.305 / 0.307 (MISSED: over 0.22, as the default).
//   b5  held: 0.0000 mm for A, B and C in both scenes.
//   ramp  default MISSED (221.40 mm off, not 36.6, which #351 measured from the rest pose; 0.01 on); B held (221.39 /
//        0.00); A and C
//        MISSED the other way: 0.00 mm off and on.
//
// diag (added after the first run; expectations written 2026-12-05 before it ran):
//   capsule  b1's capsule under the default and R, steps 600-1200: its contacts' keys match the last step's, their
//        bits are set (|C_t| under 1e-5 m), but its body-local contact points move more than ε = 1e-5 m a step, so R
//        never keeps them (the narrowphase's point turns with the capsule's small rotation).
//   control  b1's nudged box with no nudge (speed 0) moves over the same 600-1200 window within 0.01 mm of the nudged
//        default's figure, uphill: that window measures the settle on the slope, not the nudge.
//   flat  b4's 0.3 mm after the stop is backward, against the push (a pull-back of anchors kept in the last steps).
//   AC    A and C give equal poses in every box scene, bit for bit (A's bit after the last dual is C's test on the
//        same λ at the next initialize, and nothing else reads the bit in the reference).
// diag outcomes (2026-12-05):
//   capsule  MISSED: keys matched (0 of 1,200 unmatched) and every bit set, as expected; but under the default the
//        capsule's local point moves 5.7e-10 m a step (median; max 1.5e-9), and under R 1.02e-5 m (max 1.03e-5),
//        just over ε, so R keeps nothing over steps 601-1200. The points do not turn with the capsule by default.
//   control  held: unnudged 0.0776 mm (uphill 0.0595) against the nudged 0.0760 (0.0574); A 0.1044 / 0.1046, B
//        0.0776 / 0.0773. So bound 1's fallback window is the slope settle, the same without a nudge.
//   flat  held: backward, −0.305 mm (default, off), −0.307 (on; A and C both; B as the default).
//   AC    held: equal in all eight scenes.
//
// diag2 and R's one retry, R2 (written 2026-12-05 before they ran):
//   diag2  b1's capsule under R moves sideways (across the slope, y) about 1.02e-5 m a step from early on, rolling
//        about its own axis, so its contact point moves; under the default it moves sideways under 0.01 mm a window.
//        R's kept anchors started that roll (R keeps nothing after it starts).
//   R2   R with ε = v_rest · dt (0.167 mm at 1/60, B's threshold and reason) instead of 1e-5 m, the one retry for R
//        (and A+R, B+R, C+R). Predictions: b1 capsule ≤ 0.05 mm per window in every R2 combination (its sideways
//        roll, if any, is now held too); b3 within 2% of the default (a sphere's first step down 6° is 2.1e-4 m, a
//        capsule's 1.9e-4, both over ε, so neither is held), but marginal. Extra, not a bound: a sphere on 2° (first
//        step 6.9e-5 m, under ε) is held at rest by R2: under 1 mm in 300 steps against over 1 m by default.
// diag2 and R2 outcomes (2026-12-05):
//   diag2  held: under R the capsule rolls sideways −1.9, −6.1, −6.3, −6.4 mm per window, spinning 0.0163 rad/s
//        (1.09e-5 m a step at r); R kept 884 contact-steps, the last at step 557. Default: 0.000 sideways, no spin.
//   R2   b1 MISSED: the capsule still creeps 0.751-0.753, 0.717, 0.708 mm per window in all four combinations.
//        b3 held: within 0.013% (6°) of the default. The 2° sphere MISSED: not held, 2,587 mm against the default's
//        2,587 (within 0.03%).
//
// diag3 (written 2026-12-05 before it ran): b1's capsule under R2 and A+R2, steps 601-2400: the anchors are kept in
//   runs, and each run ends when the stick bit clears (R2: |C_t| reaches 1e-5 m, the lock-out again; A+R2: the rows
//   reach the cone), not because the local point moved ε; the kept anchors' tangential C0 stays under 0.1 mm, so the
//   creep is re-anchoring between runs.
// diag3 outcome (2026-12-05): MISSED. Under R2 and A+R2 no anchor is kept after step 600 (0 of 3,600 contact-steps):
//   the capsule's local point moves at least ε = 0.167 mm every step. No run, no cone, no bit: the roll again.
// diag2 for R2 (written before it ran): R2's capsule rolls sideways at over 0.167 mm a step (over 100 mm a window),
//   R2's kept anchors having started it as R's did; its last kept contact-step before step 600.
// diag2 for R2 outcome (2026-12-05): held: sideways −27.0, −100.9, −101.4, −102.0 mm per window, 1.70e-4 m a step
//   at r (ε 1.67e-4); 938 kept contact-steps, the last at step 584. Under R and R2 alike the kept anchors spin the
//   capsule up until its point moves just over ε, and the roll then runs on (nothing resists a roll across a slope).
//
// D (added after R's retry, written 2026-12-05 before it ran; why: the readouts above show that keeping a round
//   pair's anchors spins it up, while fresh anchors with step-start arms already measure the material point's slip
//   over one step, which a pure roll leaves near zero; what fresh anchors lose is the slip that friction let through,
//   so D carries that, not the anchors). For a round pair only, while the contact's bit is set under the rule in
//   force (as R would require), the next step's tangential C0 is the slip so far: C0_t' = C_t + α·C0_t, the last
//   dual's C_t and the step's C0_t (with kept anchors this is what the geometry would give: C0 + J·Δq), anchors
//   fresh. The bit clear: C0_t' fresh (zero), as now. Boxes untouched by construction (b2, b4, b5, ramp equal the
//   rule's own). Configurations D (the default bit) and A+D.
//   Predictions: b1 capsule ≤ 0.05 mm per window from step 600 in both, with no sideways roll (under 0.01 mm a
//   window); b3 within 2% of the default on 6° and on 2°.
// D outcome (2026-12-05): held. b1 capsule −0.014, −0.004, −0.001 mm per window (D), −0.016, −0.004, −0.001 (A+D),
//   sideways 0.000 in every window; b3 within 0.011% of the default on 6° and 0.010% on 2°.
//
// D2 (written 2026-12-05 before it ran): bounds 2 and 4 say nothing about D on boxes, so they are also read on a
//   capsule (r 0.04, half length 0.15, density 500, μ 0.5, g 9.81) lying along the motion, so it slides and does not
//   roll, on #351's ramp: down 35° from rest (acceleration from steps 60-120), and pushed 2 m/s along its axis on the
//   flat after resting 60 steps (the stop, then the largest move over 300 steps, release off and on). And D's box
//   scenes against the rule's own (default for D, A for A+D), bit for bit.
//   Predictions: box scenes equal bit for bit. Capsule: incline and flat stop within 2% of the default's in both.
//   After the stop: A+D ≤ 0.22 mm off and on; D over 0.22 mm off (its bit, kept at the cone as now, carries the slip
//   through the slide and draws it back after, STE-3764's mechanism) and ≤ 0.22 mm on (the release clears it).
// D2 outcome (2026-12-05): box scenes held, equal bit for bit (b1 differs as it must: it holds the capsule; listing it
//   among the box scenes was my error; its box reads −0.057, −0.015, −0.004 under D as by default). Capsule: incline
//   1.6079 m/s² in all three (0.00%; Coulomb 1.6088); flat stop at step 25, 391.5 mm in all (0.00%; Coulomb 407.7, so
//   −4.0%, the default too). After the stop: default and D 0.129 mm back, off and on; A+D 0.126 (back 0.126, forward
//   0.100). D over 0.22 mm off: MISSED (0.129, as the default); the rest held.

import { COLLISION_MARGIN, Rigid, STICK_THRESH } from '../src/avbd3d/ref/body.ts';
import { Capsule, isCapsule } from '../src/avbd3d/ref/capsule.ts';
import { Manifold, type Contact } from '../src/avbd3d/ref/manifold.ts';
import { mulv, qsub, rotate, sub3, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

type V = number[];
type Q = [number, number, number, number];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
function qmul(a: ArrayLike<number>, b: ArrayLike<number>): Q {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
const aboutZ = (a: number): Q => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
const aboutY = (a: number): Q => [0, Math.sin(a / 2), 0, Math.cos(a / 2)];

// ---- the rules ----------------------------------------------------------------------------------------------------------

type Rule = { dual: 'ported' | 'A' | 'B'; keep: 'stick' | 'cone'; R: boolean; eps?: number; carry?: boolean };
const RULES: Record<string, Rule | null> = {
  default: null,
  R: { dual: 'ported', keep: 'stick', R: true },
  A: { dual: 'A', keep: 'stick', R: false },
  'A+R': { dual: 'A', keep: 'stick', R: true },
  B: { dual: 'B', keep: 'stick', R: false },
  'B+R': { dual: 'B', keep: 'stick', R: true },
  C: { dual: 'ported', keep: 'cone', R: false },
  'C+R': { dual: 'ported', keep: 'cone', R: true },
};
/** R's one retry: ε = v_rest · dt. */
/** D: carry a round pair's tangential slip, not its anchors. */
const D: Record<string, Rule> = { D: { dual: 'ported', keep: 'stick', R: false, carry: true }, 'A+D': { dual: 'A', keep: 'stick', R: false, carry: true } };
const R2: Record<string, Rule> = Object.fromEntries(Object.entries(RULES).filter(([n]) => n.includes('R')).map(([n, r]) => [n.replace('R', 'R2'), { ...r!, eps: 0.01 / 60 }]));
const WRAP_DEFAULT: Rule = { dual: 'ported', keep: 'stick', R: false };
const INSIDE = 0.99, V_REST = 0.01, EPS = 1e-5, CONE = 0.999;

const ported = { initialize: Manifold.prototype.initialize, updateDual: Manifold.prototype.updateDual };
/** The pair's private `rolling` (a capsule on either side), read at run time. */
const rolling = (m: Manifold) => (m as unknown as { rolling: boolean }).rolling;
const inside = (lam: ArrayLike<number>, mu: number) => lam[0] < 0 && Math.hypot(lam[1], lam[2]) <= INSIDE * mu * Math.abs(lam[0]);
const atCone = (lam: ArrayLike<number>, mu: number) => { const t = Math.hypot(lam[1], lam[2]); return t > 0 && t >= CONE * mu * Math.abs(lam[0]); };
let bCheck = 0, bChecked = 0, bRan = 0;

const xA = vec3(), xB = vec3(), d = vec3();
/** diag: called for each contact matched by key in a wrapped initialize. */
/** D: each contact's C_t from the last dual of its step. */
const lastCt = new WeakMap<Contact, V>();
let onMatch: ((m: Manifold, c: Contact, prev: Contact, moved: number, keep: boolean) => void) | null = null;
function install(rule: Rule): void {
  Manifold.prototype.initialize = function (this: Manifold): boolean {
    const old = this.contacts;
    const bits = old.map((o) => o.stick);
    for (const o of old) o.stick = false;
    const out = ported.initialize.call(this);
    old.forEach((o, i) => (o.stick = bits[i]));
    const A = this.bodyA!, B = this.bodyB!, s = this.solver;
    for (const c of this.contacts) {
      const prev = old.find((o) => o.feature === c.feature);
      if (!prev) continue;
      c.stick = prev.stick && !(s.releaseSlidingAnchors && atCone(prev.lambda, this.friction));
      let keep = rule.keep === 'stick' ? c.stick : inside(prev.lambda, this.friction);
      const moved = Math.max(isCapsule(A) ? len3(sub(c.rA, prev.rA)) : 0, isCapsule(B) ? len3(sub(c.rB, prev.rB)) : 0);
      if (rolling(this)) keep &&= rule.R && moved < (rule.eps ?? EPS);
      onMatch?.(this, c, prev, moved, keep);
      const Ct = lastCt.get(prev);
      if (rule.carry && rolling(this) && c.stick && Ct) {
        c.C0[1] = Ct[0] + s.alpha * prev.C0[1];
        c.C0[2] = Ct[1] + s.alpha * prev.C0[2];
      }
      if (!keep) continue;
      c.rA = prev.rA;
      c.rB = prev.rB;
      transform(xA, A.positionLin, A.positionAng, c.rA);
      transform(xB, B.positionLin, B.positionAng, c.rB);
      mulv(c.C0, this.basis, sub3(d, xA, xB));
      c.C0[0] += COLLISION_MARGIN;
    }
    return out;
  };
  Manifold.prototype.updateDual = function (this: Manifold, alpha: number): void {
    if (rule.dual === 'ported' && !(rule.carry && rolling(this))) return ported.updateDual.call(this, alpha);
    const A = this.bodyA!, B = this.bodyB!, b = this.basis;
    let pre: { Ct: V; pt: V }[] = [];
    if (rule.dual === 'B' || rule.carry) {
      const start = rolling(this) || this.solver.stepStartArms;
      const dqA = sub(A.positionLin, A.initialLin), dqB = sub(B.positionLin, B.initialLin);
      const dqAa = qsub(vec3(), A.positionAng, A.initialAng), dqBa = qsub(vec3(), B.positionAng, B.initialAng);
      const rA = vec3(), rB = vec3();
      pre = this.contacts.map((c: Contact) => {
        rotate(rA, start ? A.initialAng : A.positionAng, c.rA);
        rotate(rB, start ? B.initialAng : B.positionAng, c.rB);
        const Ct: V = [0, 0];
        for (let i = 1; i < 3; i++) {
          const row = [b[3 * i], b[3 * i + 1], b[3 * i + 2]];
          const ja = [rA[1] * row[2] - rA[2] * row[1], rA[2] * row[0] - rA[0] * row[2], rA[0] * row[1] - rA[1] * row[0]];
          const jb = [-(rB[1] * row[2] - rB[2] * row[1]), -(rB[2] * row[0] - rB[0] * row[2]), -(rB[0] * row[1] - rB[1] * row[0])];
          Ct[i - 1] = c.C0[i] * (1 - alpha) + dot(row, dqA) - dot(row, dqB) + dot(ja, dqAa) + dot(jb, dqBa);
        }
        return { Ct, pt: [c.penalty[1] * Ct[0] + c.lambda[1], c.penalty[2] * Ct[1] + c.lambda[2]] };
      });
    }
    ported.updateDual.call(this, alpha);
    this.contacts.forEach((c: Contact, j) => {
      if (rule.carry) lastCt.set(c, pre[j].Ct);
      if (rule.dual === 'ported') return;
      if (rule.dual === 'A') { c.stick = inside(c.lambda, this.friction); return; }
      const { Ct, pt } = pre[j];
      const bound = Math.abs(c.lambda[0]) * this.friction, demand = Math.hypot(pt[0], pt[1]);
      if (!(demand <= bound)) return;
      bRan++;
      // Inside the cone the dual stored λ_t = pre-clamp force and set the bit from |C_t| < STICK_THRESH: check both
      const scale = Math.max(Math.abs(c.lambda[0]), demand, 1e-9);
      bCheck = Math.max(bCheck, Math.abs(pt[0] - c.lambda[1]) / scale, Math.abs(pt[1] - c.lambda[2]) / scale);
      if (c.stick !== Math.hypot(Ct[0], Ct[1]) < STICK_THRESH) bChecked++;
      c.stick = Math.hypot(Ct[0], Ct[1]) < V_REST * this.solver.dt;
    });
  };
}
function restore(): void {
  Manifold.prototype.initialize = ported.initialize;
  Manifold.prototype.updateDual = ported.updateDual;
}
const under_ = (rule: Rule, fn: () => void) => under(rule, fn);
function under<T>(rule: Rule | null, fn: () => T): T {
  if (rule) install(rule);
  try { return fn(); } finally { restore(); }
}

// ---- scenes ---------------------------------------------------------------------------------------------------------

/** A solver at dt 1/60, 10 iterations. */
function solver(g: number, release = false): Solver {
  const s = new Solver();
  s.dt = 1 / 60;
  s.iterations = 10;
  s.gravity = -g;
  s.releaseSlidingAnchors = release;
  return s;
}
/** A fixed 40 × 40 × 1 box turned `deg` about y: up (sin θ, 0, cos θ), downhill (cos θ, 0, −sin θ). */
function tilted(s: Solver, deg: number, mu: number) {
  const th = (deg * Math.PI) / 180, tilt = aboutY(th);
  const up = [Math.sin(th), 0, Math.cos(th)], down = [Math.cos(th), 0, -Math.sin(th)];
  const ground = new Rigid(s, [40, 40, 1], 0, mu, up.map((u) => -0.5 * u));
  ground.positionAng.set(tilt);
  const at = (h: number, y: number) => [0, 1, 2].map((i) => up[i] * h + (i === 1 ? y : 0));
  return { tilt, up, down, at };
}

/** b1: the capsule along the fall line and the box on 6°; downhill per window (mm). */
function b1(): { capsule: number[]; box: number[] } {
  const s = solver(10);
  const { tilt, down, at } = tilted(s, 6, 0.6);
  const capsule = new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.041, -2), qmul(tilt, aboutZ(-Math.PI / 2)));
  const box = new Rigid(s, [0.3, 0.3, 0.3], 500, 0.6, at(0.151, 2));
  box.positionAng.set(tilt);
  const marks: V[][] = [];
  for (let step = 1; step <= 2400; step++) {
    s.step();
    if (step % 600 === 0) marks.push([Array.from(capsule.positionLin), Array.from(box.positionLin)]);
  }
  const win = (k: number) => [1, 2, 3].map((i) => dot(sub(marks[i][k], marks[i - 1][k]), down) * 1000);
  return { capsule: win(0), box: win(1) };
}

/** b1's fallback: the box on 12°, rested 300 steps, nudged downhill to `speed`; moves (mm) over 0-600 and 600-1200 after. */
function nudge(speed: number): { first: number; second: number; secondAlong: number; p: V[] } {
  const s = solver(10);
  const { tilt, down, at } = tilted(s, 12, 0.6);
  const box = new Rigid(s, [0.3, 0.3, 0.3], 500, 0.6, at(0.151, 0));
  box.positionAng.set(tilt);
  for (let k = 0; k < 300; k++) s.step();
  box.velocityLin.set(down.map((x) => speed * x));
  const p0 = Array.from(box.positionLin);
  for (let k = 0; k < 600; k++) s.step();
  const p1 = Array.from(box.positionLin);
  for (let k = 0; k < 600; k++) s.step();
  const p2 = Array.from(box.positionLin);
  return { first: len3(sub(p1, p0)) * 1000, second: len3(sub(p2, p1)) * 1000, secondAlong: dot(sub(p2, p1), down) * 1000, p: [p0, p1, p2] };
}

const G = 9.81, MU = 0.5, SIDE = 0.3;
/** A fixed 30 × 4 × 1 box turned `deg` (#351): up-slope dir (cos, 0, sin), normal (−sin, 0, cos). */
function ramp(s: Solver, deg: number, capsule = false) {
  const th = (deg * Math.PI) / 180, q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)] as Q;
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const h = capsule ? 0.04 : SIDE / 2;
  // D2's capsule: its y turned onto x (about z by −90°), then tilted with the ramp: its axis along the motion
  const box = capsule ? new Capsule(s, 0.04, 0.15, 500, MU, [0, 0, 0.5 + h], qmul(q, aboutZ(-Math.PI / 2))) : new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 0, 0.5 + h]);
  if (!capsule) box.positionAng.set(q);
  return { box, dir, th, place: (along: number) => box.positionLin.set([0, 1, 2].map((i) => along * dir[i] + (0.5 + h) * normal[i])) };
}

/** b2's incline: acceleration down 35° (m/s²) from the velocity at steps 60 and 120. */
function incline(capsule = false): number {
  const s = solver(G);
  const { box, dir, place } = ramp(s, 35, capsule);
  place(10);
  let v60 = 0;
  for (let k = 1; k <= 120; k++) {
    s.step();
    if (k === 60) v60 = -dot(box.velocityLin, dir);
  }
  return (-dot(box.velocityLin, dir) - v60) / (60 * s.dt);
}

/** b2/b4/ramp: rested 60 steps, 2 m/s up the slope (flat when deg 0), the stop and the largest move along it over the next 300 steps. */
function push(deg: number, release: boolean, stopBelow = 0, capsule = false): { stop: number; dist: number; after: number; lo: number; hi: number; end: number } {
  const s = solver(G, release);
  const { box, dir, place } = ramp(s, deg, capsule);
  place(-5);
  for (let k = 0; k < 60; k++) s.step();
  const p0 = dot(box.positionLin, dir);
  box.velocityLin.set(dir.map((x) => 2 * x));
  let stop = 0;
  for (let k = 1; k <= 200 && !stop; k++) {
    s.step();
    const v = dot(box.velocityLin, dir);
    if (stopBelow > 0 ? v < stopBelow : v <= 0) stop = k;
  }
  const p = dot(box.positionLin, dir);
  let after = 0, lo = 0, hi = 0;
  for (let k = 1; k <= 300; k++) {
    s.step();
    const m = dot(box.positionLin, dir) - p;
    after = Math.max(after, Math.abs(m));
    lo = Math.min(lo, m);
    hi = Math.max(hi, m);
  }
  return { stop, dist: (p - p0) * 1000, after: after * 1000, lo: lo * 1000, hi: hi * 1000, end: (dot(box.positionLin, dir) - p) * 1000 };
}

/** b3: a sphere and a capsule (axis across the slope) on 6° from rest; downhill after 300 steps (mm). */
function roll(deg = 6): { sphere: number; capsule: number } {
  const s = solver(10);
  const { tilt, down, at } = tilted(s, deg, 0.6);
  const sphere = new Capsule(s, 0.04, 0, 500, 0.6, at(0.04, -2), tilt);
  const capsule = new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.04, 2), tilt);
  const s0 = Array.from(sphere.positionLin), c0 = Array.from(capsule.positionLin);
  for (let k = 0; k < 300; k++) s.step();
  return { sphere: dot(sub(sphere.positionLin, s0), down) * 1000, capsule: dot(sub(capsule.positionLin, c0), down) * 1000 };
}

/** b5: #351's resting scenes; every body's position at step 300. */
const floor = (s: Solver) => new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
const STILL: [string, (s: Solver) => Rigid[]][] = [
  ['stack of 10', (s) => { floor(s); return Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, MU, [0, 0, 1 + i])); }],
  ['pile 3 × 3 × 3', (s) => { floor(s); const out: Rigid[] = []; for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) out.push(new Rigid(s, [1, 1, 1], 1, MU, [x * 1.02, y * 1.02, 1 + z])); return out; }],
];
function still(build: (s: Solver) => Rigid[]): V[] {
  const s = solver(G);
  const bodies = build(s);
  for (let k = 0; k < 300; k++) s.step();
  return bodies.map((b) => Array.from(b.positionLin));
}
const apart = (a: V[], b: V[]) => Math.max(...a.map((p, i) => len3(sub(p, b[i]))));

// ---- parts ----------------------------------------------------------------------------------------------------------

const names = Object.keys(RULES);
const boxNames = names.filter((n) => !n.includes('R') || n === 'default');

if (want('check')) {
  const exact = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  const scenes: [string, () => unknown][] = [
    ['b1', b1], ['nudge 0.003', () => nudge(0.003)], ['b2 incline', incline], ['b2/b4 flat', () => push(0, false)],
    ['b4 flat, release', () => push(0, true)], ['b3', roll], ...STILL.map(([n, b]): [string, () => unknown] => [n, () => still(b)]),
    ['ramp', () => push(20, false, 1e-3)],
  ];
  for (const [name, run] of scenes) console.log(`check, ${name}: the wrapper with the default rule ${exact(run(), under(WRAP_DEFAULT, run)) ? 'reproduces' : 'DIFFERS FROM'} the reference bit for bit`);
}

if (want('b1')) {
  for (const n of names) {
    const r = under(RULES[n], b1);
    console.log(`b1 ${n}: capsule downhill ${r.capsule.map((x) => f(x, 3)).join(', ')} mm per window (600-2400); box ${r.box.map((x) => f(x, 3)).join(', ')}`);
  }
  for (const n of boxNames) for (const speed of [0.003, 0.03]) {
    const r = under(RULES[n], () => nudge(speed));
    console.log(`b1 nudged box ${n}, ${speed} m/s: moved ${f(r.first, 3)} mm over 0-600 after the nudge, ${f(r.second, 4)} mm over 600-1200 (downhill ${f(r.secondAlong, 4)})`);
  }
}

if (want('b2') || want('b4')) {
  const coulombA = G * (Math.sin((35 * Math.PI) / 180) - MU * Math.cos((35 * Math.PI) / 180)), coulombD = 4 / (2 * MU * G) * 1000;
  const base = { a: under(null, incline), flat: under(null, () => push(0, false)) };
  for (const n of boxNames) {
    const a = n === 'default' ? base.a : under(RULES[n], incline);
    const flat = n === 'default' ? base.flat : under(RULES[n], () => push(0, false));
    const on = under(RULES[n], () => push(0, true));
    if (want('b2')) console.log(`b2 ${n}: incline ${f(a, 4)} m/s² (Coulomb ${f(coulombA, 4)}, ${f((a / coulombA - 1) * 100, 2)}%; default ${f((a / base.a - 1) * 100, 2)}%); flat stop at step ${flat.stop}, ${f(flat.dist, 1)} mm (Coulomb ${f(coulombD, 1)}, ${f((flat.dist / coulombD - 1) * 100, 1)}%; default ${f((flat.dist / base.flat.dist - 1) * 100, 2)}%)`);
    if (want('b4')) console.log(`b4 ${n}: after the flat stop, moved ${f(flat.after, 3)} mm (release off), ${f(on.after, 3)} mm (on; stop at step ${on.stop}, ${f(on.dist, 1)} mm)`);
  }
}

if (want('b3')) {
  const base = under(null, roll);
  for (const n of names) {
    const r = n === 'default' ? base : under(RULES[n], roll);
    console.log(`b3 ${n}: sphere ${f(r.sphere, 2)} mm (${f((r.sphere / base.sphere - 1) * 100, 3)}%), capsule ${f(r.capsule, 2)} mm (${f((r.capsule / base.capsule - 1) * 100, 3)}%)`);
  }
}

if (want('b5')) {
  for (const [name, build] of STILL) {
    const base = under(null, () => still(build));
    console.log(`b5 ${name}: ${boxNames.filter((n) => n !== 'default').map((n) => `${n} ${f(apart(under(RULES[n], () => still(build)), base) * 1000, 4)} mm`).join(', ')} from the default at step 300`);
  }
}

if (want('ramp')) {
  for (const n of boxNames) {
    const r = [false, true].map((release) => under(RULES[n], () => push(20, release, 1e-3)));
    console.log(`ramp ${n}: ${r.map((x, i) => `${i ? 'on' : 'off'} stop ${x.stop}, then ${f(x.after, 2)} mm`).join('; ')}`);
  }
}

if (want('diag')) {
  for (const n of ['default', 'R']) {
    let all = 0, bit = 0, kept = 0, under = 0;
    const moves: number[] = [];
    let step = 0;
    onMatch = (m, _c, prev, moved, keep) => {
      if (step < 600 || !rolling(m)) return;
      all++;
      if (prev.stick) bit++;
      if (keep) kept++;
      if (moved < EPS) under++;
      moves.push(moved);
    };
    under_(RULES[n] ?? WRAP_DEFAULT, () => {
      const s = solver(10);
      const { tilt, at } = tilted(s, 6, 0.6);
      new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.041, -2), qmul(tilt, aboutZ(-Math.PI / 2)));
      let unmatched = 0, contacts = 0;
      for (step = 1; step <= 1200; step++) {
        const before = all;
        s.step();
        if (step > 600) { const m = s.forces.find((x) => x instanceof Manifold) as Manifold; contacts += m.contacts.length; unmatched += m.contacts.length - (all - before); }
      }
      moves.sort((a, b) => a - b);
      console.log(`diag capsule ${n}, steps 601-1200: ${contacts} contact-steps, ${unmatched} without a key match; of the matched, bit set ${bit}, local point moved < 1e-5 m ${under}, kept ${kept}; local-point move median ${moves[moves.length >> 1].toExponential(2)} m, max ${moves[moves.length - 1].toExponential(2)}`);
    });
    onMatch = null;
  }
  for (const n of boxNames) for (const speed of [0, 0.003]) {
    const r = under(RULES[n], () => nudge(speed));
    console.log(`diag control ${n}, ${speed} m/s: ${f(r.first, 3)} mm over 0-600, ${f(r.second, 4)} over 600-1200 (downhill ${f(r.secondAlong, 4)})`);
  }
  for (const n of boxNames) for (const release of [false, true]) {
    const r = under(RULES[n], () => push(0, release));
    console.log(`diag flat ${n}, release ${release ? 'on' : 'off'}: after the stop (step ${r.stop}) along the push min ${f(r.lo, 3)} mm, max ${f(r.hi, 3)}, at step 300 ${f(r.end, 3)}`);
  }
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  const scenes: [string, () => unknown][] = [['nudge 0.003', () => nudge(0.003)], ['nudge 0.03', () => nudge(0.03)], ['incline', incline], ['flat', () => push(0, false)], ['flat release', () => push(0, true)], ['ramp', () => push(20, false, 1e-3)], ...STILL.map(([n, b]): [string, () => unknown] => [n, () => still(b)])];
  console.log(`diag AC: A and C ${scenes.map(([n, run]) => `${n} ${same(under(RULES.A, run), under(RULES.C, run)) ? 'equal' : 'DIFFER'}`).join(', ')}`);
}

if (want('diag2')) {
  for (const [n, rule] of [['default', null], ['R', RULES.R], ['R2', R2.R2]] as const) under(rule, () => {
    const s = solver(10);
    const { tilt, at } = tilted(s, 6, 0.6);
    const capsule = new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.041, -2), qmul(tilt, aboutZ(-Math.PI / 2)));
    let kept = 0, last = 0;
    onMatch = (_m, _c, _p, _moved, keep) => { if (keep) { kept++; last = step; } };
    const y: number[] = [capsule.positionLin[1]];
    let step = 0;
    for (step = 1; step <= 2400; step++) { s.step(); if (step % 600 === 0) y.push(capsule.positionLin[1]); }
    onMatch = null;
    console.log(`diag2 ${n}: sideways ${y.slice(1).map((v, i) => f((v - y[i]) * 1000, 3)).join(', ')} mm per window (0-2400); spin about the axis ${f(len3(capsule.velocityAng), 5)} rad/s at step 2400 (× r = ${(len3(capsule.velocityAng) * 0.04 / 60).toExponential(2)} m a step); contact-steps kept ${kept}, the last at step ${last}`);
  });
}

if (want('R2')) {
  for (const [n, rule] of Object.entries(R2)) {
    const r = under(rule, b1);
    console.log(`R2 b1 ${n}: capsule downhill ${r.capsule.map((x) => f(x, 3)).join(', ')} mm per window (600-2400); box ${r.box.map((x) => f(x, 3)).join(', ')}`);
  }
  for (const deg of [6, 2]) {
    const base = under(null, () => roll(deg));
    for (const [n, rule] of Object.entries(R2)) {
      const r = under(rule, () => roll(deg));
      console.log(`R2 b3 ${deg}° ${n}: sphere ${f(r.sphere, 2)} mm (${f((r.sphere / base.sphere - 1) * 100, 3)}%), capsule ${f(r.capsule, 2)} mm (${f((r.capsule / base.capsule - 1) * 100, 3)}%); default ${f(base.sphere, 2)} / ${f(base.capsule, 2)}`);
    }
  }
}

if (want('diag3')) {
  for (const n of ['R2', 'A+R2']) under(R2[n], () => {
    const s = solver(10);
    const { tilt, at } = tilted(s, 6, 0.6);
    new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.041, -2), qmul(tilt, aboutZ(-Math.PI / 2)));
    const kept = new WeakSet<Contact>();
    const ends = { rolled: 0, cone: 0, inside: 0 };
    let all = 0, keptN = 0, step = 0;
    const runs: number[] = [], run = new Map<number, number>(), c0: number[] = [];
    let mu = 0;
    onMatch = (m, c, prev, moved, keep) => {
      if (step <= 600) return;
      mu = m.friction;
      all++;
      if (keep) { keptN++; kept.add(c); run.set(c.feature, (run.get(c.feature) ?? 0) + 1); return; }
      if (run.has(c.feature)) { runs.push(run.get(c.feature)!); run.delete(c.feature); }
      if (moved >= R2[n].eps!) ends.rolled++;
      else if (Math.hypot(prev.lambda[1], prev.lambda[2]) >= INSIDE * mu * Math.abs(prev.lambda[0])) ends.cone++;
      else ends.inside++;
    };
    for (step = 1; step <= 2400; step++) {
      s.step();
      if (step <= 600) continue;
      const m = s.forces.find((x) => x instanceof Manifold) as Manifold;
      for (const c of m.contacts) if (kept.has(c)) c0.push(Math.hypot(c.C0[1], c.C0[2]));
    }
    onMatch = null;
    runs.sort((a, b) => a - b);
    c0.sort((a, b) => a - b);
    console.log(`diag3 ${n}, steps 601-2400: ${all} matched contact-steps, kept ${keptN}; not kept: local point moved ≥ ε ${ends.rolled}, last λ at ≥ 0.99 of the cone ${ends.cone}, last λ inside with the bit clear ${ends.inside}; ${runs.length} runs ended, length median ${runs[runs.length >> 1] ?? '-'}, max ${runs[runs.length - 1] ?? '-'}; kept anchors' |C0_t| median ${c0.length ? c0[c0.length >> 1].toExponential(2) : '-'} m, max ${c0.length ? c0[c0.length - 1].toExponential(2) : '-'}`);
  });
}

if (want('D')) {
  for (const [n, rule] of Object.entries(D)) {
    const r = under(rule, b1);
    console.log(`D b1 ${n}: capsule downhill ${r.capsule.map((x) => f(x, 3)).join(', ')} mm per window (600-2400); box ${r.box.map((x) => f(x, 3)).join(', ')}`);
    under(rule, () => {
      const s = solver(10);
      const { tilt, at } = tilted(s, 6, 0.6);
      const capsule = new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.041, -2), qmul(tilt, aboutZ(-Math.PI / 2)));
      const y: number[] = [capsule.positionLin[1]];
      for (let step = 1; step <= 2400; step++) { s.step(); if (step % 600 === 0) y.push(capsule.positionLin[1]); }
      console.log(`D b1 ${n}: capsule sideways ${y.slice(1).map((v, i) => f((v - y[i]) * 1000, 3)).join(', ')} mm per window (0-2400)`);
    });
  }
  for (const deg of [6, 2]) {
    const base = under(null, () => roll(deg));
    for (const [n, rule] of Object.entries(D)) {
      const r = under(rule, () => roll(deg));
      console.log(`D b3 ${deg}° ${n}: sphere ${f(r.sphere, 2)} mm (${f((r.sphere / base.sphere - 1) * 100, 3)}%), capsule ${f(r.capsule, 2)} mm (${f((r.capsule / base.capsule - 1) * 100, 3)}%); default ${f(base.sphere, 2)} / ${f(base.capsule, 2)}`);
    }
  }
}

if (want('D2')) {
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  const scenes: [string, () => unknown][] = [['b1', b1], ['nudge 0.003', () => nudge(0.003)], ['incline', incline], ['flat', () => push(0, false)], ['flat release', () => push(0, true)], ['ramp', () => push(20, false, 1e-3)], ...STILL.map(([n, b]): [string, () => unknown] => [n, () => still(b)])];
  for (const [n, own] of [['D', null], ['A+D', RULES.A]] as const) console.log(`D2 ${n} against ${own ? 'A' : 'the default'}: ${scenes.map(([sn, run]) => `${sn} ${same(under(D[n], run), under(own, run)) ? 'equal' : 'DIFFER'}`).join(', ')}`);
  const base = { a: under(null, () => incline(true)), flat: [false, true].map((r) => under(null, () => push(0, r, 0, true))) };
  for (const [n, rule] of [['default', null], ['D', D.D], ['A+D', D['A+D']]] as const) {
    const a = under(rule, () => incline(true));
    const flat = [false, true].map((r) => under(rule, () => push(0, r, 0, true)));
    console.log(`D2 capsule ${n}: incline ${f(a, 4)} m/s² (${f((a / base.a - 1) * 100, 2)}% from the default); flat ${flat.map((x, i) => `${i ? 'on' : 'off'} stop at step ${x.stop}, ${f(x.dist, 1)} mm (${f((x.dist / base.flat[i].dist - 1) * 100, 2)}%), then ${f(x.after, 3)} mm (min ${f(x.lo, 3)}, max ${f(x.hi, 3)})`).join('; ')}`);
  }
}

if (bRan) console.log(`B's recomputation: λ_t inside the cone to ${bCheck.toExponential(2)} relative; bits the dual set otherwise than |C_t| < 1e-5 m: ${bChecked} of ${bRan}`);
process.exit(0);
