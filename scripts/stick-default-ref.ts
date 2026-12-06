// STE-3767, stickByForce as a default candidate: what else changes, in the CPU reference. Default against
// Solver.stickByForce on sliding that should happen, sliding that should not, and things at rest. Measurement only;
// CPU reference on the M4 Max: poses, no timings. The GPU's side: scripts/stick-default-gpu.ts. The Pyramid:
// scripts/stick-default-pyramid.ts.
//
//   node --experimental-transform-types --no-warnings scripts/stick-default-ref.ts [slopes] [push] [friction] [rest] [scenes]
//
// dt 1/60, 10 iterations throughout. slopes and push: a 0.3 m box of density 1, μ 0.5 (friction angle 26.565°; 0.99
// of the cone is 26.336°), g 9.81, on a fixed plane (tests-gpu/stick-by-force.gpu.test.ts's). "Worse" below means
// further from the stated answer than the default by more than the stated tolerance.
//
// Parts, the answer each is judged against, and predictions, written 2026-12-06 before the first run (the commit
// that adds this file precedes it):
//   slopes   the box placed at rest on 10, 20, 25, 26, 26.45, 27, 28, 30, 35 and 45°, 600 steps. The answer: below
//            26.565° it does not move; above, it accelerates at g (sin θ − μ cos θ). Readouts: the move along the
//            slope over steps 1-600 and over 300-600 (mm); above the friction angle the acceleration over steps
//            60-120 against Coulomb's.
//            Predicted: 10-26°: both hold; the option's 300-600 move within 0.05 mm of the default's. 26.45° (inside
//            the option's 0.99-1 band, where it clears the bit and takes fresh anchors each step while the default,
//            at rest under 10 µm a step, keeps them): the default holds (under 0.05 mm over 300-600) and the option
//            creeps, 0.05-5 mm over 300-600: WORSE there, a band 0.23° wide. 27°: both slide; Coulomb's 0.083 m/s²
//            is small, so either may be 10% off it; within 2% of each other. 28-45°: both within 2% of Coulomb and
//            within 0.5% of each other.
//   push     the box rested 60 steps, then given a velocity along the slope (its contact history kept), until it
//            stops (speed along the slope ≤ 0, or 600 steps), then 300 more steps. The answer: it stops after
//            v² / (2 g (μ cos θ ± sin θ)) and then stays (every slope here is under the friction angle). Cases: flat
//            at 0.05, 0.2, 1 and 2 m/s; up 20° at 2 m/s; down 20° at 2 m/s; up 26° at 2 m/s. Readouts: the stop
//            distance against Coulomb's and against the default's; the largest move from the stop over the 300 steps
//            after it.
//            Predicted: the default overshoots Coulomb on a rested push (#368: +24.5% flat at 2 m/s; STE-3763); the
//            option is within 2% of the default's distance at 1 and 2 m/s in every case, and within 10% at 0.05 and
//            0.2 m/s (distances of 0.25 and 4 mm, a few steps long). After the stop: flat, both under 0.05 mm; up 20°
//            and up 26°, the default slides back over 50 mm and the option under 1 mm (BETTER); down 20°, both under
//            1 mm.
//   friction the reference's Dynamic Friction scene (11 boxes at 10 m/s, μ 5 → 0, g 10) and Static Friction scene (11
//            boxes on a 30° ramp, μ √0.25 → √0.5 against the ramp's 1, so tan 30° = 0.577 is passed between boxes 3
//            and 4). The answers: Dynamic, the stop distance v² / (2 μ g) (no stop for μ 0); Static, a box with μ
//            under 0.577 accelerates at g (sin 30° − μ cos 30°), one with μ over it stays where it landed. Readouts
//            per box, both rules.
//            Predicted: Dynamic: stop distances within 0.5% of each other (#370: within 0.004%); both within 5% of
//            Coulomb for μ ≤ 2. Static: #370 read "every box slides by step 600 in both"; so the boxes over 0.577
//            slide in both rules, and the option does not hold more of them than the default (it sets the bit only
//            when the force is inside the cone, and these are at it): the same boxes move over 10 mm in both; sliding
//            boxes' accelerations within 1% of each other.
//   rest     things built at rest, touching, 1,200 steps: the reference's Stack (10) and Stack Ratio as the scenes
//            build them (dropped 0.5 m apart, as shipped); a 3 × 3 × 3 pile of 1 m boxes at pitch 1.02; a running-
//            bond wall 12 bricks long and 10 high (1 × 0.5 × 0.5, μ 0.5, no gaps); a pyramid of 16 rows built
//            touching (the Pyramid without its fall: the rest pose of an ideal rigid pyramid). The answer: no
//            horizontal move at all (the vertical sink to the solver's 10 mm margin is common to both rules and not
//            judged). Readouts: largest and RMS horizontal move from built at 300, 600 and 1,200; bricks moving over
//            10 µm in the last step; the kinetic energy at 1,200; the largest difference between the rules.
//            Predicted: stack, stack ratio and pile: the rules within 0.01 mm of each other (#370: 0.0000 mm). Wall
//            and rest pyramid: both rules under 0.5 mm horizontal at 1,200 and within 0.1 mm of each other; the
//            option's RMS horizontal move not over the default's by more than 0.05 mm in any of the five.
//   scenes   every scene of the reference (src/avbd3d/ref/scenes.ts) to step 600, both rules: the largest pose
//            difference between them at 300 and 600, and per rule the kinetic energy at 600, the bodies moving over
//            10 µm in the last step and the largest move over 300-600.
//            Predicted: the scenes without box contacts in play (Empty, Rope, Heavy Rope, Spring, Spring Ratio) equal
//            bit for bit; Ground, Stack, Stack Ratio within 0.01 mm; Dynamic and Static Friction within 1 mm;
//            Pyramid 16 / 22 mm (#370); Soft Body, Bridge and Breakable differ by millimetres or more (piles of
//            jointed boxes landing: a guess, no earlier figure), with no rule ending with more than twice the
//            other's movers.
//
// Added 2026-12-06 after `rest` and `scenes` first ran, before `wall2` and `chaos` ran:
//   `rest`'s wall was built wrong for its purpose: its odd rows are shifted half a brick with no half bricks at the
//   ends, so each odd row's end brick has its centre over its support's edge, and the ends fall off in both rules
//   (1.8 m). Its figures stand as a crumbling wall's, not a wall at rest.
//   wall2    the wall with half bricks (0.5 × 0.5 × 0.5) closing the odd rows' ends, nothing overhanging; as `rest`.
//            Predicted: both rules under 0.5 mm horizontal at 1,200 and within 0.1 mm of each other.
//   chaos    `scenes` showed Soft Body and Bridge ending metres apart between the rules (Bridge: the option's largest
//            move over 300-600 is 5.95 m against 0.71 m). Both are piles falling and tumbling. To tell a worse rule
//            from another path: five runs of each rule, run 0 as built and runs 1-4 with one dynamic body (the
//            middle one by index, then the three after it) built 1 µm further along x. Per rule: each perturbed
//            run's largest pose difference from run 0 at 300 and 600; and per run at 600 the kinetic energy, the
//            bodies moving over 10 µm in the last step, the largest move over 300-600, and for Bridge the dropped
//            boxes (1 m cubes) below z 8 (off the deck). The same for the Pyramid built at rest and the Pyramid.
//            Predicted: Bridge and Soft Body: the default's own 1 µm runs end over 1 m from run 0 at 600 in at
//            least 3 of 4 (chaotic), and the option's run-0 figures (kinetic energy, largest move, boxes off the
//            deck) lie inside the range of the default's five runs or the ranges overlap: different-chaotic, not
//            worse. Pyramid built at rest: 1 µm stays under 0.1 mm at 600 for both rules (not chaotic; `sensitivity`
//            read 0.93 mm and 0.001 mm for the dropped Pyramid at 600).
//
// Added 2026-12-06 after `wall2` and `chaos` ran, before `bridge` and `jitter` ran:
//   bridge   `chaos` read, for Bridge: the default's five runs within 0.14-0.20 m of each other at 600 (one 5.5 m),
//            8, 8, 8, 7, 8 boxes off the deck and no box moving over 0.72 m over 300-600; the option's five with 10,
//            8, 8, 8, 8 off the deck and a box moving 5.8-6.0 m over 300-600 in two of them (a box leaving the deck
//            late). Two of five against none of five is too few to call. Twenty runs of each rule to step 1,200 (run
//            0 as built, runs 1-19 with dynamic body k of 19 evenly spaced ones built 1 µm along x): runs with a
//            late departure (a body moving over 2 m over 300-600, and over 600-1,200), boxes off the deck (z under
//            8) at 600 and 1,200 (mean and range), the kinetic energy at 1,200 (median).
//            Predicted: the difference persists: late departures over 300-600 in at least 4 of 20 with the option
//            and at most 2 of 20 by default (about 60% confident; within 2 runs of each other would make the 2 of 5
//            chance); boxes off the deck at 1,200 within 1 of each other in the mean.
//   jitter   `rest` and `wall2` read, for things built at rest: both rules move millimetres and neither is still
//            (the option's RMS horizontal move smaller, its kinetic energy at the last step 2-4.5× the default's).
//            One step's energy is a snapshot. The wall with half bricks and the pyramid built at rest to step
//            3,000, both rules: per 600-step window the kinetic energy every 10 steps (median, largest), bodies
//            moving over 1 mm in the window and the largest move; at each window's end the largest and RMS
//            horizontal move from built.
//            Predicted: the option's median kinetic energy is within 3× of the default's in every window and above
//            it in over half of the 10 windows; its RMS horizontal move is below the default's at over half of the
//            10 window ends. Neither is at rest by 3,000 (medians over 1e-5 J).
//
// Added 2026-12-06 after `bridge` ran, before `offsets` and `limit` ran:
//   `bridge` outcome: by default no run of 20 has a body moving over 2 m over 300-600; with the option 14 of 20 do,
//   and 14 of 20 end with 3 boxes under z 8 at 1,200 against none by default. A READOUT ERROR: "off the deck" as
//   z under 8 also counts boxes riding the deck's sag at step 600 (7.7 a run by default, none of them at 1,200), so
//   the step-600 counts mean nothing; at 1,200 the deck's boxes are all over 8 and the count is of boxes on the
//   ground. `limit` counts boxes under z 3 (on the ground, 10 m below the deck's ends). The prediction (at least 4 of
//   20 against at most 2) held; this is the option WORSE on this scene, not another path.
//   The same kind of event on the GPU the same day (scripts/stick-default-gpu.ts): the playground Pyramid's brick
//   thrown 50 mm in three steps as it lands, Box Pile (4k) and Jointed Drop (34k) with 42× and 3× the default's
//   kinetic energy at step 600; and #372's pour (a 976 J sample).
//   A guess at the cause, to be tested, not a finding: the option keeps a contact's anchors while its force is
//   inside the cone however far apart the anchors are. A friction row whose penalty is soft (new in a landing, or
//   re-keyed) lets the body move centimetres while "stuck"; the row's error is then that whole offset, its penalty
//   ramps with it (β|C|), and the row pulls the body back toward where it first touched with up to μ|λ_n|: an elastic
//   pull, which friction cannot give, and it can throw a light body. The default cannot build such an offset inside
//   the cone (over 10 µm in a step it re-anchors); it can at the cone (the 222 mm slide-back, which the option
//   removes).
//   offsets  the anchors' tangential separation at the step's end (world, along the contact plane) over the loaded
//            contacts whose bit is set, per 100-step chunk to 600, both rules: the largest, and how many
//            contact-steps are over 1, 3 and 10 mm. Scenes: Bridge; the Pyramid; #370's slab (1.2 × 0.8 × 0.05 m,
//            density 500, μ 0.6, on 12°, g 10); the 0.3 m box on 20°, rested 60 steps then pushed 2 m/s up.
//            Predicted: Bridge with the option has stuck loaded contacts over 10 mm apart in the chunks before 500
//            (hundreds of contact-steps over 3 mm); by default none over 1 mm. The Pyramid with the option: over 3 mm
//            during the landings (chunks to 200), by default none over 1 mm. The slab and the pushed box with the
//            option: never over 3 mm (the slab's anchors read 0.78-0.98 mm at step 300 in #370). The pushed box by
//            default: over 100 mm (its slide-back).
//   limit    a new opt-in beside the option, Solver.stickSlipLimit (m; Infinity is the option as merged): the bit is
//            cleared, after the force test, when |C_t + α·C0_t| is at or over the limit. At ∞ (the option), 10, 3
//            and 1 mm, and the default for reference:
//            - Bridge, 20 runs as `bridge`: runs with a body moving over 2 m over 300-600; boxes under z 3 at 1,200.
//            - the slab on 12°: its move over 300-1,500 (the option held it: −0.026 then 0.092 mm in #370).
//            - slopes 20°, 26°, 26.45°: the move over 300-600. Pushes up 20°, down 20°, up 26° at 2 m/s: the stop
//              distance and the largest move after it. Flat push at 2 m/s: the stop distance.
//            - the Pyramid: largest and RMS horizontal move from built at 600, bricks over 10 mm.
//            Predicted, if the guess is right (about 60%): at 10 and 3 mm the Bridge has at most 2 of 20 runs with a
//            late departure (the option: 14) and at most 0.5 boxes on the ground a run in the mean; every limit keeps
//            the pushes' move after the stop under 1 mm and the slopes within 0.05 mm of the option's; the slab holds
//            at 10 and 3 mm (within 0.1 mm of the option's) and may not at 1 mm (its anchors sit 0.8-1.0 mm apart);
//            stop distances within 1% of the option's; the Pyramid at 10 mm within 2 mm RMS of the option's.
//
// Added 2026-12-06 while `limit` ran (its Bridge rows read: default 0 of 20, the option 14, limit 10 mm 3, limit
// 3 mm 3), before `bridgeyard` ran:
//   bridgeyard  which Bridge is right? The reference refined, as the Pyramid's Y2: Bridge at 50 iterations (dt 1/60),
//               6 runs a rule (the first 6 of `limit`'s 20: unperturbed and five 1 µm moves), default and the option;
//               boxes under z 3 at 1,200, a body moving over 2 m over 300-600, KE at 1,200. Predicted (about 65%): at
//               50 iterations no box is on the ground in any run of either rule, so the option's 14 of 20 at 10
//               iterations is the option being further from the converged answer there, not nearer.
//
// First run (2026-12-06, slopes, push, friction): outcomes in docs/FINDINGS.md 2026-12-06. A READOUT ERROR in
// `friction`'s Static part: its "down the ramp" vector was (−cos 30°, 0, −sin 30°), not the scene's downhill
// (cos 30°, 0, −sin 30°), so its Static accelerations and moves were a mix of −½ the downhill move and the normal's.
// Corrected below before the one rerun of `friction`; the prediction stands as written. The Dynamic part was right.

//
// Outcomes (2026-12-06, CPU reference, M4 Max; the full figures are in docs/FINDINGS.md 2026-12-06). Predictions as
// written above; a MISSED one stays as written. `bridgeyard`'s outcome is in FINDINGS.
//   slopes    10-26.45°: both hold, 300-600 within 0.01 mm of each other: held. "26.45°: the option creeps
//             0.05-5 mm": MISSED (0.003 mm; the default −0.005): no band where the option is worse. 27-45°: the
//             accelerations are equal (+0.000%), Coulomb −0.54% to −0.12%: held.
//   push      Stop distances: equal at 0.05, 0.2 and 1 m/s; +0.60% flat at 2 m/s, +0.84% up 20°, +0.02% down 20°,
//             +0.24% up 26°: held. After the stop: "flat, both under 0.05 mm": MISSED for both rules (−0.303 and
//             −0.305 mm at 2 m/s; −0.210 and −0.184 at 1 m/s). Up 20° the default slides back 222.202 mm and the
//             option 0.015; up 26° 202.473 against 0.007: held. "Down 20°, both under 1 mm": MISSED for the default,
//             which is pulled 1,491.800 mm back up the slope; the option 0.018 mm.
//   friction  Dynamic: stops within 0.0046% of each other: held. "Within 5% of Coulomb for μ ≤ 2": MISSED for both
//             (+7.67% at μ 1.58 to +2.48% at μ 0.707). Static (after the readout fix): the sliding boxes are equal in
//             both rules (+0.91% to +10.3% of Coulomb); the boxes that should stay slide in both (2,340 to 24 mm over
//             60-600), within 0.15% of each other: held.
//   rest      Stack, Stack Ratio and the pile: 0.0000 mm apart: held. "Wall and rest pyramid under 0.5 mm and within
//             0.1 mm of each other": MISSED (the wall crumbles in both, 1.8 m: built wrong, above; the pyramid built
//             at rest: RMS 2.24, 2.97, 4.23 mm by default and 1.60, 1.83, 3.38 with the option at 300, 600, 1,200; the
//             rules 6.6-19.8 mm apart). The option's RMS is under the default's in the pyramid: held there.
//   wall2     MISSED (RMS 5.61, 4.34, 4.17 mm by default; 1.31, 3.42, 3.04 with the option; 13.5, 24.4, 10.9 mm apart).
//   scenes    Empty, Ground, Spring, Spring Ratio equal bit for bit. "Rope and Heavy Rope bit for bit": MISSED (0.0009
//             and 6.6 mm). Stack and Stack Ratio 0.0000 mm: held. Dynamic Friction 0.45 mm: held. "Static Friction
//             within 1 mm": MISSED (2.7 and 5.5 mm). Pyramid 16.07 / 22.02 mm. Soft Body 0.69 / 7.5 m, Bridge 6.8 /
//             12.7 m, Breakable 3.99 / 3.76 mm.
//   chaos     Soft Body: chaotic in both rules (1 µm runs end 6-18 m apart): held. "Bridge chaotic in the default, at
//             least 1 m in 3 of 4": MISSED (135-202 mm, one 5.46 m). The pyramid built at rest: 0.001 mm for both:
//             held. The dropped Pyramid: 0.001 mm except one run of each rule (0.928 mm default, 5.314 mm option).
//   bridge    Above: held, and it is the option WORSE on this scene.
//   jitter    The option's median kinetic energy within 3× of the default's in all 10 windows: held; "above it in
//             over half": held narrowly (6 of 10). Its RMS horizontal move below the default's at all 10 window ends:
//             held (the wall 2.37-3.42 against 4.17-6.35 mm; the pyramid 1.83-3.76 against 2.97-7.31). Neither at
//             rest by 3,000: held.
//   offsets   Bridge with the option: 67 stuck loaded contact-steps over 10 mm in steps 0-100 (largest 45.36 mm), then
//             10.6, 12.2, 5.35, 2.78, 2.38 mm: over 10 mm before step 300 only. "By default none over 1 mm": MISSED
//             (Bridge 35.55 mm, 86 over 10 mm in 500-600; the Pyramid 6.89 mm). "The slab never over 3 mm": MISSED
//             (6.63 mm in the first 100 steps, 312 contact-steps over 3 mm). The pushed box: 235 mm by default,
//             0.02 mm with the option: held. So large offsets are not the option's alone, and the guess is weakened.
//   limit     Bridge runs of 20 with a late departure / boxes on the ground a run: default 0 / 0.00; the option 14 /
//             2.10; 10 mm 3 / 0.30; 3 mm 3 / 0.45; 1 mm 1 / 0.15. "At most 2 of 20 at 10 and 3 mm": MISSED (3 and
//             3); "at most 0.5 boxes a run": held. Every limit keeps the pushes (after the stop ≤ 0.305 mm flat,
//             ≤ 0.018 mm on the slopes, the option's own figures: "under 1 mm" held), the slopes (equal to the
//             option's) and the stop distances (equal). The slab over 300-1,500: default 1.196 mm, the option −0.300,
//             10 mm −0.300, 3 mm −0.087, 1 mm −0.035: held at every limit ("may not at 1 mm": it does). The Pyramid at
//             600 (largest / RMS / over 10 mm): default 26.99 / 9.53 / 42, the option 25.71 / 7.85 / 23, 10 mm the
//             same, 3 mm 26.73 / 7.98 / 23, 1 mm 25.82 / 7.37 / 18: held.

import { Rigid } from '../src/avbd3d/ref/body.ts';
import { rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

type V = number[];
const G = 9.81, MU = 0.5, SIDE = 0.3;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 3) => f(x * 1000, d);
const pct = (x: number, d = 2) => `${x >= 0 ? '+' : ''}${f(100 * x, d)}%`;
const rms = (xs: number[]) => Math.sqrt(xs.reduce((t, x) => t + x * x, 0) / Math.max(1, xs.length));
const label = (on: boolean) => (on ? 'stickByForce' : 'default');
const rad = (deg: number) => (deg * Math.PI) / 180;
const poses = (s: Solver) => s.bodies.map((b) => [...b.positionLin]);
function kinetic(s: Solver): number {
  let e = 0;
  for (const b of s.bodies) {
    if (!(b.mass > 0)) continue;
    const q = b.positionAng, w = rotate(vec3(), [-q[0], -q[1], -q[2], q[3]], b.velocityAng);
    e += 0.5 * b.mass * dot(b.velocityLin, b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]);
  }
  return e;
}

/** A fixed plane turned by `deg` about y (up the slope is (cos, 0, sin)) and the box on it (tests-gpu/stick-by-force.gpu.test.ts pushScene). */
function slope(deg: number, on: boolean) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  s.stickByForce = on;
  const th = rad(deg), q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const up = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [60, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  return { s, box, up };
}

if (want('slopes')) {
  for (const deg of [10, 20, 25, 26, 26.45, 27, 28, 30, 35, 45]) {
    const th = rad(deg), coulomb = G * (Math.sin(th) - MU * Math.cos(th));
    const out = [false, true].map((on) => {
      const { s, box, up } = slope(deg, on);
      const p0 = [...box.positionLin];
      let p300: V = [], v60 = 0, v120 = 0;
      for (let k = 1; k <= 600; k++) {
        s.step();
        if (k === 60) v60 = -dot(box.velocityLin, up);
        if (k === 120) v120 = -dot(box.velocityLin, up);
        if (k === 300) p300 = [...box.positionLin];
      }
      return { all: -dot(sub(box.positionLin, p0), up), late: -dot(sub(box.positionLin, p300), up), a: v120 - v60 };
    });
    const slides = coulomb > 0;
    console.log(`slopes ${deg}°: down the slope over 1-600 / 300-600 mm: default ${mm(out[0].all)} / ${mm(out[0].late)}, stickByForce ${mm(out[1].all)} / ${mm(out[1].late)}` + (slides ? `; acceleration 60-120: default ${f(out[0].a, 4)} m/s² (Coulomb ${f(coulomb, 4)}, ${pct(out[0].a / coulomb - 1)}), stickByForce ${f(out[1].a, 4)} (${pct(out[1].a / coulomb - 1)}; from the default ${pct(out[1].a / out[0].a - 1, 3)})` : ' (the answer: 0)'));
  }
}

if (want('push')) {
  const cases: [string, number, number][] = [['flat', 0, 0.05], ['flat', 0, 0.2], ['flat', 0, 1], ['flat', 0, 2], ['up 20°', 20, 2], ['down 20°', 20, -2], ['up 26°', 26, 2]];
  for (const [name, deg, v] of cases) {
    const th = rad(deg), coulomb = (v * v) / (2 * G * (MU * Math.cos(th) + Math.sign(v) * Math.sin(th)));
    const out = [false, true].map((on) => {
      const { s, box, up } = slope(deg, on);
      for (let k = 0; k < 60; k++) s.step();
      const p0 = [...box.positionLin], sign = Math.sign(v);
      box.velocityLin.set(up.map((x) => v * x));
      let stop = 0;
      for (let k = 1; k <= 600 && !stop; k++) {
        s.step();
        if (sign * dot(box.velocityLin, up) <= 0) stop = k;
      }
      const d = sign * dot(sub(box.positionLin, p0), up), ps = [...box.positionLin];
      let after = 0, signed = 0;
      for (let k = 1; k <= 300; k++) {
        s.step();
        const m = sign * dot(sub(box.positionLin, ps), up);
        if (Math.abs(m) > Math.abs(after)) after = m;
        signed = m;
      }
      return { stop, d, after, signed };
    });
    console.log(`push ${name} at ${Math.abs(v)} m/s (rested 60 steps): Coulomb ${mm(coulomb)} mm; default stops at step ${out[0].stop || 'never'}, ${mm(out[0].d)} mm (${pct(out[0].d / coulomb - 1)}), then largest move ${mm(out[0].after)} mm (at +300 ${mm(out[0].signed)}; + is onward); stickByForce step ${out[1].stop || 'never'}, ${mm(out[1].d)} mm (${pct(out[1].d / coulomb - 1)}; from the default ${pct(out[1].d / out[0].d - 1)}), then ${mm(out[1].after)} mm (at +300 ${mm(out[1].signed)})`);
  }
}

if (want('friction')) {
  const build = (name: string, on: boolean) => { const s = new Solver(); scenes.find((x) => x.name === name)!.build(s); s.stickByForce = on; return s; };
  {
    const runs = [false, true].map((on) => {
      const s = build('Dynamic Friction', on), p0 = poses(s);
      for (let k = 0; k < 900; k++) s.step();
      return s.bodies.map((b, i) => ({ d: b.positionLin[0] - p0[i][0], v: b.velocityLin[0], mu: Math.sqrt(b.friction * 0.5) }));
    });
    for (let i = 1; i < runs[0].length; i++) {
      const mu = runs[0][i].mu, coulomb = mu > 0 ? 100 / (2 * mu * 10) : Infinity;
      console.log(`friction, Dynamic box ${i} (μ ${f(mu, 3)}), 900 steps: Coulomb ${Number.isFinite(coulomb) ? mm(coulomb, 1) : 'no stop'} mm; default ${mm(runs[0][i].d, 1)} mm (${Number.isFinite(coulomb) ? pct(runs[0][i].d / coulomb - 1) : '-'}, v ${f(runs[0][i].v, 4)}), stickByForce ${mm(runs[1][i].d, 1)} mm (from the default ${pct(runs[1][i].d / runs[0][i].d - 1, 4)}, v ${f(runs[1][i].v, 4)})`);
    }
  }
  {
    // Down the ramp: the scene turns the ramp +30° about y, so its downhill tangent is (cos 30°, 0, −sin 30°)
    const th = rad(30), down = [Math.cos(th), 0, -Math.sin(th)];
    const runs = [false, true].map((on) => {
      const s = build('Static Friction', on);
      const at: V[][] = [];
      const vel: number[][] = [];
      for (let k = 1; k <= 600; k++) {
        s.step();
        if (k === 60 || k === 120 || k === 600) { at.push(poses(s)); vel.push(s.bodies.map((b) => dot(b.velocityLin, down))); }
      }
      return { s, at, vel };
    });
    for (let i = 2; i < runs[0].s.bodies.length; i++) {
      const mu = Math.sqrt(runs[0].s.bodies[i].friction * runs[0].s.bodies[1].friction), coulomb = 10 * (Math.sin(th) - mu * Math.cos(th));
      const r = runs.map((x) => ({ a: x.vel[1][i] - x.vel[0][i], d: dot(sub(x.at[2][i], x.at[0][i]), down) }));
      console.log(`friction, Static box ${i - 1} (μ ${f(mu, 3)}; ${coulomb > 0 ? `Coulomb ${f(coulomb, 4)} m/s²` : 'the answer: stays'}): acceleration 60-120 default ${f(r[0].a, 4)}${coulomb > 0 ? ` (${pct(r[0].a / coulomb - 1)})` : ''}, stickByForce ${f(r[1].a, 4)}${coulomb > 0 ? ` (${pct(r[1].a / coulomb - 1)})` : ''}; down the ramp over 60-600: default ${mm(r[0].d, 2)} mm, stickByForce ${mm(r[1].d, 2)} mm`);
    }
  }
}

// ---- things at rest -----------------------------------------------------------------------------------------------------

function ground(s: Solver): void {
  new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, -0.5]);
}
const restScenes: [string, (s: Solver) => void][] = [
  ['Stack (the scene, dropped)', (s) => scenes.find((x) => x.name === 'Stack')!.build(s)],
  ['Stack Ratio (the scene)', (s) => scenes.find((x) => x.name === 'Stack Ratio')!.build(s)],
  ['pile 3 × 3 × 3', (s) => { ground(s); for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) new Rigid(s, [1, 1, 1], 1, 0.5, [x * 1.02, y * 1.02, 0.5 + z]); }],
  ['wall 12 × 10, running bond', (s) => { ground(s); for (let r = 0; r < 10; r++) for (let x = 0; x < 12; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x + (r % 2) * 0.5 - 6, 0, 0.25 + r * 0.5]); }],
  ['pyramid built at rest, 16 rows', (s) => { ground(s); for (let y = 0; y < 16; y++) for (let x = 0; x < 16 - y; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x * 1.01 + y * 0.5 - 8, 0, y * 0.5 + 0.25]); }],
];

if (want('rest')) {
  for (const [name, build] of restScenes) {
    const runs = [false, true].map((on) => {
      const s = new Solver();
      s.clear();
      build(s);
      s.stickByForce = on;
      const built = poses(s);
      const lines: string[] = [], at: V[][] = [];
      let prev: V[] = built;
      for (let k = 1; k <= 1200; k++) {
        if (k === 1200) prev = poses(s);
        s.step();
        if (k === 300 || k === 600 || k === 1200) {
          const p = poses(s), h = p.map((x, i) => Math.hypot(x[0] - built[i][0], x[1] - built[i][1])).filter((_, i) => s.bodies[i].mass > 0);
          at.push(p);
          lines.push(`${k}: ${mm(Math.max(...h))} / ${mm(rms(h))}`);
        }
      }
      const last = poses(s).map((x, i) => len3(sub(x, prev[i])));
      return { at, text: `horizontal from built, largest / RMS mm at ${lines.join('; ')}; over 10 µm in the last step ${last.filter((x) => x > 1e-5).length}; KE ${kinetic(s).toExponential(2)} J`, rmsEnd: 0 };
    });
    const apart = runs[0].at.map((p, k) => Math.max(...p.map((x, i) => len3(sub(x, runs[1].at[k][i])))));
    console.log(`rest, ${name}:\n  default: ${runs[0].text}\n  stickByForce: ${runs[1].text}\n  the rules apart at 300 / 600 / 1,200: ${apart.map((x) => mm(x, 4)).join(' / ')} mm`);
  }
}

if (want('scenes')) {
  for (const scene of scenes) {
    const runs = [false, true].map((on) => {
      const s = new Solver();
      scene.build(s);
      s.stickByForce = on;
      let p300: V[] = [], prev: V[] = [];
      for (let k = 1; k <= 600; k++) {
        if (k === 600) prev = poses(s);
        s.step();
        if (k === 300) p300 = poses(s);
      }
      const p600 = poses(s);
      return { p300, p600, ke: kinetic(s), movers: p600.filter((x, i) => len3(sub(x, prev[i])) > 1e-5).length, drift: Math.max(0, ...p600.map((x, i) => len3(sub(x, p300[i])))), bodies: s.bodies.length };
    });
    const apart = (a: V[], b: V[]) => (a.length === b.length ? Math.max(0, ...a.map((x, i) => len3(sub(x, b[i])))) : NaN);
    const bit = JSON.stringify(runs[0].p600) === JSON.stringify(runs[1].p600);
    console.log(`scenes, ${scene.name} (${runs[0].bodies} bodies): the rules apart at 300 / 600: ${bit ? 'equal bit for bit' : `${mm(apart(runs[0].p300, runs[1].p300), 4)} / ${mm(apart(runs[0].p600, runs[1].p600), 4)} mm`}; ` + runs.map((r, k) => `${label(k === 1)}: KE ${r.ke.toExponential(2)} J, over 10 µm in the last step ${r.movers}, largest move 300-600 ${mm(r.drift, 2)} mm`).join('; '));
  }
}

if (want('wall2') || want('chaos')) {
  const wall2 = (s: Solver) => {
    ground(s);
    for (let r = 0; r < 10; r++) {
      if (r % 2 === 0) for (let x = 0; x < 12; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x - 5.5, 0, 0.25 + r * 0.5]);
      else {
        new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [-5.75, 0, 0.25 + r * 0.5]);
        for (let x = 0; x < 11; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x - 5, 0, 0.25 + r * 0.5]);
        new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [5.75, 0, 0.25 + r * 0.5]);
      }
    }
  };
  const run = (build: (s: Solver) => void, on: boolean, steps: number, nudge = -1) => {
    const s = new Solver();
    s.clear();
    build(s);
    s.stickByForce = on;
    if (nudge >= 0) { s.bodies[nudge].positionLin[0] += 1e-6; s.bodies[nudge].initialLin[0] += 1e-6; }
    const built = poses(s), at = new Map<number, V[]>();
    let prev: V[] = built;
    for (let k = 1; k <= steps; k++) {
      if (k === steps) prev = poses(s);
      s.step();
      if (k === 300 || k === 600 || k === 1200) at.set(k, poses(s));
    }
    const end = poses(s);
    return { s, built, at, end, ke: kinetic(s), movers: end.filter((x, i) => len3(sub(x, prev[i])) > 1e-5).length };
  };
  const apartMax = (a: V[], b: V[]) => Math.max(0, ...a.map((x, i) => len3(sub(x, b[i]))));
  if (want('wall2')) {
    const runs = [false, true].map((on) => run(wall2, on, 1200));
    runs.forEach((r, k) => {
      const line = [300, 600, 1200].map((t) => { const h = r.at.get(t)!.map((x, i) => Math.hypot(x[0] - r.built[i][0], x[1] - r.built[i][1])); return `${t}: ${mm(Math.max(...h))} / ${mm(rms(h.slice(1)))}`; });
      console.log(`wall2 ${label(k === 1)}: horizontal from built, largest / RMS mm at ${line.join('; ')}; over 10 µm in the last step ${r.movers}; KE ${r.ke.toExponential(2)} J`);
    });
    console.log(`wall2: the rules apart at 300 / 600 / 1,200: ${[300, 600, 1200].map((t) => mm(apartMax(runs[0].at.get(t)!, runs[1].at.get(t)!), 4)).join(' / ')} mm`);
  }
  if (want('chaos')) {
    const cases: [string, (s: Solver) => void][] = [
      ['Bridge', (s) => scenes.find((x) => x.name === 'Bridge')!.build(s)],
      ['Soft Body', (s) => scenes.find((x) => x.name === 'Soft Body')!.build(s)],
      ['pyramid built at rest', restScenes[4][1]],
      ['Pyramid', (s) => scenes.find((x) => x.name === 'Pyramid')!.build(s)],
    ];
    for (const [name, build] of cases) {
      const probe = new Solver();
      probe.clear();
      build(probe);
      const dynamic = probe.bodies.map((b, i) => (b.mass > 0 ? i : -1)).filter((i) => i >= 0);
      const mid = dynamic.length >> 1, nudges = [-1, dynamic[mid], dynamic[mid + 1], dynamic[mid + 2], dynamic[mid + 3]];
      const all = [false, true].map((on) => nudges.map((n) => run(build, on, 600, n)));
      all.forEach((runs, k) => {
        const from0 = runs.slice(1).map((r) => `${mm(apartMax(r.at.get(300)!, runs[0].at.get(300)!), 3)} / ${mm(apartMax(r.end, runs[0].end), 3)}`);
        const per = runs.map((r) => {
          const drift = apartMax(r.end, r.at.get(300)!);
          const off = name === 'Bridge' ? `, off the deck ${r.s.bodies.filter((b, i) => b.mass > 0 && b.size[0] === 1 && b.size[1] === 1 && b.size[2] === 1 && r.end[i][2] < 8).length}` : '';
          return `KE ${r.ke.toExponential(2)} J, movers ${r.movers}, largest move 300-600 ${mm(drift, 1)} mm${off}`;
        });
        console.log(`chaos, ${name}, ${label(k === 1)}: 1 µm runs from run 0 at 300 / 600 mm: ${from0.join('; ')}\n  ${per.map((x, i) => `run ${i}: ${x}`).join('\n  ')}`);
      });
      console.log(`chaos, ${name}: the rules' run 0 apart at 300 / 600: ${mm(apartMax(all[0][0].at.get(300)!, all[1][0].at.get(300)!), 3)} / ${mm(apartMax(all[0][0].end, all[1][0].end), 3)} mm`);
    }
  }
}

if (want('bridge')) {
  const build = (s: Solver) => scenes.find((x) => x.name === 'Bridge')!.build(s);
  const probe = new Solver();
  build(probe);
  const dynamic = probe.bodies.map((b, i) => (b.mass > 0 ? i : -1)).filter((i) => i >= 0);
  for (const on of [false, true]) {
    const rows: { late1: boolean; late2: boolean; off600: number; off1200: number; ke: number }[] = [];
    for (let k = 0; k < 20; k++) {
      const s = new Solver();
      build(s);
      s.stickByForce = on;
      if (k > 0) { const i = dynamic[Math.floor(((k - 1) * dynamic.length) / 19)]; s.bodies[i].positionLin[0] += 1e-6; s.bodies[i].initialLin[0] += 1e-6; }
      const at = new Map<number, V[]>();
      for (let n = 1; n <= 1200; n++) {
        s.step();
        if (n === 300 || n === 600 || n === 1200) at.set(n, poses(s));
      }
      const far = (a: number, b: number) => Math.max(...at.get(b)!.map((x, i) => len3(sub(x, at.get(a)![i])))) > 2;
      const off = (n: number) => s.bodies.filter((b, i) => b.mass > 0 && b.size[0] === 1 && b.size[1] === 1 && b.size[2] === 1 && at.get(n)![i][2] < 8).length;
      rows.push({ late1: far(300, 600), late2: far(600, 1200), off600: off(600), off1200: off(1200), ke: kinetic(s) });
    }
    const mean = (xs: number[]) => xs.reduce((a, x) => a + x, 0) / xs.length;
    const med = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];
    console.log(`bridge, ${label(on)}, 20 runs: a body moving over 2 m over 300-600 in ${rows.filter((r) => r.late1).length} runs, over 600-1,200 in ${rows.filter((r) => r.late2).length}; boxes off the deck at 600 mean ${f(mean(rows.map((r) => r.off600)), 2)} (${Math.min(...rows.map((r) => r.off600))}-${Math.max(...rows.map((r) => r.off600))}), at 1,200 mean ${f(mean(rows.map((r) => r.off1200)), 2)} (${Math.min(...rows.map((r) => r.off1200))}-${Math.max(...rows.map((r) => r.off1200))}); KE at 1,200 median ${med(rows.map((r) => r.ke)).toExponential(2)} J; per run off the deck at 1,200: ${rows.map((r) => r.off1200).join(' ')}`);
  }
}

if (want('jitter')) {
  const wall2 = (s: Solver) => {
    ground(s);
    for (let r = 0; r < 10; r++) {
      if (r % 2 === 0) for (let x = 0; x < 12; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x - 5.5, 0, 0.25 + r * 0.5]);
      else {
        new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [-5.75, 0, 0.25 + r * 0.5]);
        for (let x = 0; x < 11; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x - 5, 0, 0.25 + r * 0.5]);
        new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [5.75, 0, 0.25 + r * 0.5]);
      }
    }
  };
  const med = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];
  for (const [name, build] of [['wall with half bricks', wall2], ['pyramid built at rest', restScenes[4][1]]] as [string, (s: Solver) => void][]) for (const on of [false, true]) {
    const s = new Solver();
    s.clear();
    build(s);
    s.stickByForce = on;
    const built = poses(s);
    let start = built, ke: number[] = [];
    for (let n = 1; n <= 3000; n++) {
      s.step();
      if (n % 10 === 0) ke.push(kinetic(s));
      if (n % 600 === 0) {
        const p = poses(s), win = p.map((x, i) => len3(sub(x, start[i]))), h = p.map((x, i) => Math.hypot(x[0] - built[i][0], x[1] - built[i][1])).slice(1);
        console.log(`jitter, ${name}, ${label(on)}, steps ${n - 600}-${n}: KE median ${med(ke).toExponential(2)} J, largest ${Math.max(...ke).toExponential(2)}; moved over 1 mm ${win.filter((x) => x > 1e-3).length}, largest ${mm(Math.max(...win), 2)} mm; at the end horizontal from built largest ${mm(Math.max(...h), 2)} mm, RMS ${mm(rms(h), 2)}`);
        start = p;
        ke = [];
      }
    }
  }
}

// ---- the anchors' offsets and the slip limit (stated in the header before their runs) ------------------------------------

function slab(on: boolean): { s: Solver; box: Rigid; up: V } {
  const s = new Solver();
  s.stickByForce = on;
  const th = rad(12), q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const up = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [60, 6, 1], 0, 0.6, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [1.2, 0.8, 0.05], 500, 0.6, [0, 1, 2].map((i) => (0.5 + 0.025) * normal[i]));
  box.positionAng.set(q);
  return { s, box, up };
}

if (want('offsets')) {
  const { Manifold } = await import('../src/avbd3d/ref/manifold.ts');
  const { transform } = await import('../src/avbd3d/ref/math.ts');
  const cases: [string, (on: boolean) => { s: Solver; each?: (step: number) => void }][] = [
    ['Bridge', (on) => { const s = new Solver(); scenes.find((x) => x.name === 'Bridge')!.build(s); s.stickByForce = on; return { s }; }],
    ['Pyramid', (on) => { const s = new Solver(); scenes.find((x) => x.name === 'Pyramid')!.build(s); s.stickByForce = on; return { s }; }],
    ['slab on 12°', (on) => ({ s: slab(on).s })],
    ['box on 20°, pushed 2 m/s up at step 60', (on) => { const { s, box, up } = slope(20, on); return { s, each: (step) => { if (step === 60) box.velocityLin.set(up.map((x) => 2 * x)); } }; }],
  ];
  for (const [name, make] of cases) for (const on of [false, true]) {
    const { s, each } = make(on);
    const lines: string[] = [];
    let most = 0, n1 = 0, n3 = 0, n10 = 0, all = 0;
    for (let step = 1; step <= 600; step++) {
      s.step();
      each?.(step);
      for (const m of s.forces) {
        if (!(m instanceof Manifold)) continue;
        for (const c of m.contacts) {
          if (!c.stick || !(c.lambda[0] < 0)) continue;
          const a = transform(vec3(), m.bodyA!.positionLin, m.bodyA!.positionAng, c.rA), b = transform(vec3(), m.bodyB.positionLin, m.bodyB.positionAng, c.rB);
          const d = sub(a, b), nrm = [m.basis[0], m.basis[1], m.basis[2]], dn = dot(d, nrm);
          const g = len3([d[0] - dn * nrm[0], d[1] - dn * nrm[1], d[2] - dn * nrm[2]]);
          all++;
          most = Math.max(most, g);
          if (g > 1e-3) n1++;
          if (g > 3e-3) n3++;
          if (g > 1e-2) n10++;
        }
      }
      if (step % 100 === 0) { lines.push(`${step - 100}-${step}: ${mm(most, 2)} mm, ${n1} / ${n3} / ${n10} of ${all}`); most = 0; n1 = n3 = n10 = all = 0; }
    }
    console.log(`offsets, ${name}, ${label(on)}: stuck loaded contacts' largest anchor separation, and contact-steps over 1 / 3 / 10 mm: ${lines.join('; ')}`);
  }
}

if (want('limit')) {
  type Rule = { name: string; on: boolean; limit: number };
  const rules: Rule[] = [{ name: 'default', on: false, limit: Infinity }, { name: 'stickByForce', on: true, limit: Infinity }, { name: 'limit 10 mm', on: true, limit: 0.01 }, { name: 'limit 3 mm', on: true, limit: 0.003 }, { name: 'limit 1 mm', on: true, limit: 0.001 }];
  // limits=<m>,<m> (2026-12-06, scripts/stick-throws.ts `limits`): the rules are then stickByForce with each of those limits
  const given = parts.find((x) => x.startsWith('limits='))?.slice(7);
  if (given) rules.splice(0, rules.length, ...given.split(',').map((x) => ({ name: `limit ${Number(x) * 1000} mm`, on: true, limit: Number(x) })));
  const set = (s: Solver, r: Rule) => { s.stickByForce = r.on; s.stickSlipLimit = r.limit; };
  const mean = (xs: number[]) => xs.reduce((a, x) => a + x, 0) / xs.length;
  if (!parts.includes('nobridge')) {
    const build = (s: Solver) => scenes.find((x) => x.name === 'Bridge')!.build(s);
    const probe = new Solver();
    build(probe);
    const dynamic = probe.bodies.map((b, i) => (b.mass > 0 ? i : -1)).filter((i) => i >= 0);
    for (const r of rules) {
      const rows: { late: boolean; ground: number; ke: number }[] = [];
      for (let k = 0; k < 20; k++) {
        const s = new Solver();
        build(s);
        set(s, r);
        if (k > 0) { const i = dynamic[Math.floor(((k - 1) * dynamic.length) / 19)]; s.bodies[i].positionLin[0] += 1e-6; s.bodies[i].initialLin[0] += 1e-6; }
        let p300: V[] = [], p600: V[] = [];
        for (let n = 1; n <= 1200; n++) {
          s.step();
          if (n === 300) p300 = poses(s);
          if (n === 600) p600 = poses(s);
        }
        rows.push({ late: Math.max(...p600.map((x, i) => len3(sub(x, p300[i])))) > 2, ground: s.bodies.filter((b) => b.mass > 0 && b.positionLin[2] < 3).length, ke: kinetic(s) });
      }
      console.log(`limit, Bridge, ${r.name}, 20 runs: a body moving over 2 m over 300-600 in ${rows.filter((x) => x.late).length}; bodies under z 3 at 1,200 mean ${f(mean(rows.map((x) => x.ground)), 2)} (${rows.map((x) => x.ground).join(' ')}); KE at 1,200 median ${[...rows.map((x) => x.ke)].sort((a, b) => a - b)[10].toExponential(2)} J`);
    }
  }
  for (const r of rules) {
    const out: string[] = [];
    {
      const { s, box, up } = slab(r.on);
      set(s, r);
      let p300: V = [];
      for (let k = 1; k <= 1500; k++) { s.step(); if (k === 300) p300 = [...box.positionLin]; }
      out.push(`slab on 12°, down the slope over 300-1,500 ${mm(-dot(sub(box.positionLin, p300), up))} mm`);
    }
    for (const deg of [20, 26, 26.45]) {
      const { s, box, up } = slope(deg, r.on);
      set(s, r);
      let p300: V = [];
      for (let k = 1; k <= 600; k++) { s.step(); if (k === 300) p300 = [...box.positionLin]; }
      out.push(`${deg}° over 300-600 ${mm(-dot(sub(box.positionLin, p300), up))} mm`);
    }
    for (const [name, deg, v] of [['flat', 0, 2], ['up 20°', 20, 2], ['down 20°', 20, -2], ['up 26°', 26, 2]] as [string, number, number][]) {
      const { s, box, up } = slope(deg, r.on);
      set(s, r);
      for (let k = 0; k < 60; k++) s.step();
      const p0 = [...box.positionLin], sign = Math.sign(v);
      box.velocityLin.set(up.map((x) => v * x));
      let stop = 0;
      for (let k = 1; k <= 600 && !stop; k++) { s.step(); if (sign * dot(box.velocityLin, up) <= 0) stop = k; }
      const d = sign * dot(sub(box.positionLin, p0), up), ps = [...box.positionLin];
      let after = 0;
      for (let k = 1; k <= 300; k++) { s.step(); const m = sign * dot(sub(box.positionLin, ps), up); if (Math.abs(m) > Math.abs(after)) after = m; }
      out.push(`push ${name} stops after ${mm(d, 2)} mm, then ${mm(after)} mm`);
    }
    {
      const s = new Solver();
      scenes.find((x) => x.name === 'Pyramid')!.build(s);
      set(s, r);
      const built = poses(s);
      for (let k = 0; k < 600; k++) s.step();
      const h = poses(s).map((x, i) => Math.hypot(x[0] - built[i][0], x[1] - built[i][1])).slice(1);
      out.push(`Pyramid at 600 horizontal from built largest ${mm(Math.max(...h), 2)} mm, RMS ${mm(rms(h), 2)}, over 10 mm ${h.filter((x) => x > 0.01).length}`);
    }
    console.log(`limit, ${r.name}: ${out.join('; ')}`);
  }
}

// ---- the Bridge refined (stated in the header before its run) ------------------------------------------------------------

if (want('bridgeyard')) {
  const build = (s: Solver) => scenes.find((x) => x.name === 'Bridge')!.build(s);
  const probe = new Solver();
  build(probe);
  const dynamic = probe.bodies.map((b, i) => (b.mass > 0 ? i : -1)).filter((i) => i >= 0);
  for (const on of [false, true]) {
    const rows: { late: boolean; ground: number; ke: number }[] = [];
    for (let k = 0; k < 6; k++) {
      const s = new Solver();
      build(s);
      s.stickByForce = on;
      s.iterations = 50;
      if (k > 0) { const i = dynamic[Math.floor(((k - 1) * dynamic.length) / 19)]; s.bodies[i].positionLin[0] += 1e-6; s.bodies[i].initialLin[0] += 1e-6; }
      let p300: V[] = [], p600: V[] = [];
      for (let n = 1; n <= 1200; n++) {
        s.step();
        if (n === 300) p300 = poses(s);
        if (n === 600) p600 = poses(s);
      }
      rows.push({ late: Math.max(...p600.map((x, i) => len3(sub(x, p300[i])))) > 2, ground: s.bodies.filter((b) => b.mass > 0 && b.positionLin[2] < 3).length, ke: kinetic(s) });
    }
    console.log(`bridgeyard, 50 iterations, ${on ? 'stickByForce' : 'default'}, 6 runs: a body moving over 2 m over 300-600 in ${rows.filter((x) => x.late).length}; bodies under z 3 at 1,200: ${rows.map((x) => x.ground).join(' ')}; KE at 1,200: ${rows.map((x) => x.ke.toExponential(2)).join(' ')} J`);
  }
}

process.exit(0);
