// STE-3767, stickByForce as a default candidate, on the GPU: what else changes across the shipped scenes, and what
// it costs. Default against GpuSolverOptions.stickByForce / World `stickByForce`; nothing is patched and no default
// is changed. Headless Dawn on the M4 Max only: nothing here says anything about an M1 or a GTX 1080, and every
// timing is the M4 Max's under the load printed beside it (other sessions were using the machine and the GPU).
// The reference's side: scripts/stick-default-ref.ts. The Pyramid: scripts/stick-default-pyramid.ts.
//
//   node --experimental-transform-types --no-warnings scripts/stick-default-gpu.ts [friction] [scenes] [cost] [only=<name part>] [runs=3]
//
// Scene lists (the existing ones): the 3D playground's scenes (src/avbd3d/sim.ts allScenes3D, built as
// scripts/cap-hits.ts builds them; Custom left out: it is one of the others at a chosen size), the example pages'
// Worlds (cap-hits.ts' builders, at their start counts; their per-frame work kept, their button interactions not
// pressed), and for the cost the benchmark suite (src/avbd3d/bench-cases.ts BENCH_CASES, every tier, built as
// measureCase builds them).
//
// Parts, the answer each is judged against, and predictions, written 2026-12-06 before the first run (the commit
// that adds this file precedes it). The reference's `slopes`, `push` and `friction` had run by then (FINDINGS
// 2026-12-06), so the friction predictions are informed by them and say so.
//   friction through World at dt 1/60, 10 iterations, a 0.3 m box of density 1, μ 0.5, g 9.81 (the GPU test's scene).
//            slopes: the box at rest on 10, 20, 25, 26, 26.45, 27, 28, 30, 35, 45°, 600 steps: the move down the
//            slope over 1-600 and 300-600; above 26.565° the acceleration over steps 60-120 against Coulomb's.
//            push: rested 60 steps, then a velocity along the slope with the contact history kept, to the stop, then
//            300 steps: flat at 0.05, 0.2, 1, 2 m/s; up 20°, down 20°, up 26° at 2 m/s; and a fresh 2 m/s push on the
//            flat (no rest). The stop distance against v² / (2 g (μ cos θ ± sin θ)) and the largest move after it.
//            Predicted (after the reference, which gave these): slopes at or under 26.45°: both hold, the 300-600
//            moves within 0.05 mm of each other (the reference's 26.45° did not creep with the option: 0.003 mm);
//            27-45°: accelerations within 0.1% of each other and within 1.5% of Coulomb (27°: within 5%). push:
//            stop distances within 2% of each other in every case at 1 and 2 m/s; after the stop the default slides
//            back over 50 mm on up 20°, up 26° and down 20° (the reference: 222, 202 and 1,492 mm) and the option
//            under 1 mm; flat, both under 0.5 mm.
//   scenes   every playground scene and page World to step 600, three runs: default, default again (the GPU's own
//            run-to-run difference: contact order is thread timing), and stickByForce. Per run from the body
//            records (and particles where a scene has them): dynamic bodies; those moving over 10 µm in the last
//            step and over 1 mm over steps 540-600; the largest move over 300-600; the kinetic energy at 600
//            (½ m v² + ½ ω·Iω from the records); the fastest body; bodies not finite or over 1 km from the origin
//            (lost). Between runs: the largest and median pose difference at 300 and 600, default against default
//            again and default against the option.
//            Verdict rule, fixed here: for a scene, WORSE if the option loses a body the default does not, or its
//            movers over 1 mm (540-600) exceed both default runs' by more than 20% and by more than 5 bodies, or
//            its kinetic energy at 600 exceeds both default runs' by more than 2× and by more than 1e-3 J; BETTER on
//            the mirror of those; DIFFERENT-CHAOTIC if neither and the option's pose difference from the default
//            is within 3× of the default's own run-to-run difference (or both under 0.1 mm: SAME); otherwise
//            DIFFERENT (not chaotic by this measure, neither better nor worse), looked at by hand.
//            Predicted: no scene WORSE by that rule. SAME (under 0.1 mm): the scenes with no box, hull or compound
//            contact in play (Empty, Rope, Spring, Spring Ratio, Heavy Pendulum, the cloth-only pages: flag-field,
//            flag-pole, particle-sheet, cape-crowd, garment-crowd). BETTER: pages: compounds and pages: terrain
//            (their creep; #372: movers over 1 mm fall to 27-40%). Everything else DIFFERENT-CHAOTIC or SAME; the
//            ragdoll and cloth-on-body scenes (Ragdolls on Cloth, ragdoll-pile, ragdoll-cloth, tablecloth) among
//            them, with movers within 20% of the default's.
//   scenes ccd=1 (added 2026-12-06 for STE-3760, before its run): the same part and verdict rule with the option arm
//            `stickByForce` + `ccd: { minSpeed: 1 }` + `ccdDynamic` (playground scenes: GpuParams3D.ccdMinSpeed 1),
//            against the default twice. stickByForce alone read (FINDINGS 2026-12-06): SAME 16, BETTER 5 (Brick
//            Walls (27k), Wall Smash (2k), Breakable Wall (600), compounds, showcase-scale), WORSE 3 (Box Pile (4k),
//            Jointed Drop (34k), ragdoll-cloth), DIFFERENT 22.
//            Predicted: V1 (60%) WORSE on at most 5 scenes, Jointed Drop (34k) among them (bodies landing on
//            jointed ones: the Bridge's fault, scripts/dynamic-landings.ts `bridge-cause`); the Bridge WORSE or
//            DIFFERENT. V2 (55%) BETTER on at least 4 of stickByForce's 5. V3 (55%) at least 12 of the 16 SAME
//            stay SAME (`ccd` at 1 m/s changes any scene with a body over 1 m/s near another). V4 (70%) no scene
//            loses a body the default keeps and every scene builds.
//            Outcome (2026-12-06, one run a scene, load 55-130 with other workers' jobs; counts, not timings):
//            SAME 15, BETTER 4 (Brick Ring (28k), Flag in the Wind (1.5k), Jointed Drop (34k), compounds), WORSE 6
//            (Soft Body, Brick Walls (27k), Breakable Wall (600), Box Pile (4k), Mona Lisa Tower (50k),
//            ragdoll-pile), DIFFERENT 19, DIFFERENT-CHAOTIC 2; all 46 built, none lost. V1 MISSED (6 WORSE, and
//            Jointed Drop is BETTER, 18.8 J against 59.4; the Bridge DIFFERENT as said). V2 MISSED: 1 of the 5
//            (compounds, 137 movers against 616); Brick Walls (3,687 movers against 2,548) and Breakable Wall (434
//            against 9) are WORSE, Wall Smash and showcase-scale DIFFERENT. V3 held (15 of 16; Stack DIFFERENT).
//            V4 held.
//   scenes ccd=4.8 (added 2026-12-06 after the ccd=1 run, before its own): the same at `ccd: true`'s speed.
//            Predicted: W1 (50%) WORSE on at most 4 scenes, Brick Walls (27k) and Breakable Wall (600) not among
//            them (their bricks are hit at over 4.8 m/s only by the projectile). W2 (60%) compounds BETTER again.
//            Outcome (2026-12-06, one run a scene, load 50-130): SAME 15 (the same 15), BETTER 8 (Soft Body, Brick
//            Ring (28k), Brick Walls (27k), Box Pile (32k), compounds, showcase-scale, ragdoll-pile, ragdoll-cloth),
//            WORSE 4 (Wall Smash (2k): 1,202 movers against 934; Breakable Wall (600): 220 against 9; Box Pile (4k):
//            2,003 against 1,138 and 1.19 J against 0.064; Jointed Drop (34k): 557 J against 59.4), DIFFERENT 18,
//            DIFFERENT-CHAOTIC 1; all built, none lost. W1 MISSED: 4 WORSE as said, Brick Walls not among them,
//            but Breakable Wall is. W2 held (173 movers against 616).
//   cost     per case three solvers: default, stickByForce, default again (the A/A), stepped in lockstep through
//            the case's lead-in, then timed in interleaved batches (6 rounds of 20 steps each, the queue drained
//            around each batch; the median batch per solver): the early window. Then 600 more steps in lockstep and
//            the same again: the settled window. `runs` (default 3) such runs, a fresh build each. A ratio counts
//            only where that window's A/A (again / default) is within 1%. Cases: BENCH_CASES and the page Worlds,
//            and one that is not a shipped setting: the compounds pour with `sleep: true` (the only way "earlier
//            sleep" can show: no shipped page turns sleep on), with its bodies asleep at the settled window.
//            Predicted: early window, where the A/A counts: with / default within 0.98-1.02 in every case (four ALU
//            lines in the dual and a branch in the reuse copy; #372's pour read 0.986-1.014). Settled window: within
//            0.97-1.03 without sleep (the step's cost does not depend on whether bodies move); the compounds pour
//            with sleep FASTER with the option, at least 10% (more of it asleep: under the default most of it creeps
//            over the sleep speed). With the machine as loaded as it is (load averages 30-100 while this was written),
//            under half of the windows will have an A/A within 1%.
//
// Added 2026-12-06 after `scenes` reached the playground's Pyramid (default and default again equal to the digit;
// the option 62.6 / 57.7 mm from the default at 300 / 600, median 3.7-3.9 mm; all three at rest at 600), before
// `pyramid` ran:
//   pyramid  the playground's Pyramid (GPU, its page parameters) against the ideal rigid answer the reference's
//            refinement confirmed (scripts/stick-default-pyramid.ts Y1: no brick moves horizontally from where it was
//            built; at 200 iterations the reference's largest horizontal move is 0.01-0.03 mm under both rules). Both
//            rules to step 1,800: the largest and RMS horizontal move from built and the bricks over 10 mm, at 300,
//            600, 1,200 and 1,800; the bricks moving over 10 µm in the last step; the largest move over 600-1,800.
//            Predicted: the option's RMS horizontal move is below the default's at all four marks, by under 2× (the
//            reference at 10 iterations: 7.85 against 9.53 mm at 600); both are at rest from 600 (their RMS changes
//            under 0.1 mm over 600-1,800, no brick moving over 1 mm).
//
// Added 2026-12-06 after `pyramid` ran (the prediction MISSED: the option's RMS is 9.37 mm against the default's 8.74
// at 600, its largest 53.07 against 25.80, with 23 bricks over 10 mm against 33), before `brick` ran:
//   brick    the option's largest is one figure. Both rules again, every step to 600: for the brick that ends
//            furthest from built under the option, its height when built (its row), the steps at which its horizontal
//            move first passes 5, 10, 25 and 50 mm under each rule, and its move at 600 under each; and each rule's
//            RMS and largest without that one brick, and the five largest bricks' moves.
//            Predicted: it is one brick in the top three rows (built over 12 m up), moved within 30 steps during its
//            own landing (a slide as it lands, before step 200), not a creep; without it the option's RMS at 600 is
//            below the default's (also without that brick) and its largest within 20% of the default's.
//
// Added 2026-12-06 after `scenes` and `brick` ran, before `ensemble` ran:
//   `scenes` outcome: the GPU repeats itself exactly on every scene (default against default again 0.000 mm), so its
//   run-to-run difference gives no scale and the header's DIFFERENT-CHAOTIC never applies. WORSE by the rule: Box
//   Pile (4k), Jointed Drop (34k) and pages: ragdoll-cloth, each on its kinetic energy at step 600 (42×, 3× and 17×
//   the default's: one or a few fast bodies), a single instant on a single path. `brick`: the Pyramid's largest move
//   is one brick thrown 50 mm in three steps as it lands. The reference's Bridge (stick-default-ref.ts `bridge`) drops
//   3 boxes off the deck in 14 of 20 runs with the option and in none by default.
//   ensemble  a scale for the GPU, and the candidate fix. Rules: default; stickByForce; stickByForce with the new
//            opt-in stickSlipLimit (GpuSolverOptions / World `stickSlipLimit`, the reference's Solver.stickSlipLimit:
//            a contact whose anchors are that far apart along the plane is not stuck either) at 10 mm and at 3 mm.
//            Five runs of each: run 0 as built, runs 1-4 with one dynamic body (number k N / 5 of the N dynamic ones)
//            built 10 µm further along x (1 µm is under an f32's step at these positions). To step 900. Scenes: the
//            playground's Pyramid, Box Pile (4k) and Jointed Drop (34k), built from the scene's own builder with the
//            page's parameters; pages: ragdoll-cloth, compounds and basic.
//            Per run: the kinetic energy every 10 steps over 300-900 (median and largest), the fastest body in any
//            sample, bodies moving over 1 mm over 840-900, lost bodies; the largest pose difference from run 0 at
//            900. Pyramid also: horizontal move from built at 900 (largest, RMS, bricks over 10 mm and over 40 mm).
//            Check: run 0 of the default and of the option reproduce `scenes`' step-600 kinetic energy for the
//            playground scenes built this way, or the difference is reported.
//            Predicted: Box Pile, Jointed Drop and ragdoll-cloth are chaotic under every rule (the perturbed runs end
//            over 100 mm from run 0). The option's largest kinetic-energy sample, as the median of its five runs, is
//            over 2× the default's in at least two of those three (the sweep's WORSE is the rule's, as the Bridge's
//            was); with the 10 mm limit it is within 2× of the default's in all three (about even odds: it rests on
//            the guess in stick-default-ref.ts, which `limit` there tests first). Pyramid: a brick over 40 mm in at
//            least 3 of the option's 5 runs, in none of the default's, and in at most 1 with the 10 mm limit.
//            compounds: bodies moving over 1 mm over 840-900 under half the default's in every run with the option;
//            with the 10 mm limit within 30% of the option's; with 3 mm, more than with 10 mm.
//
// Added 2026-12-06 while `ensemble` ran (its Pyramid rows read: a brick over 40 mm in 4 of the option's 5 runs, 228 mm
// in two; in none of the default's; in 4 of 5 with the 10 mm limit; in none with 3 mm, RMS 7.66-8.00 against the
// default's 8.54-8.77) and after the reference's `limit` read (stick-default-ref.ts: Bridge runs with a late
// departure 0 of 20 by default, 14 with the option, 3 at 10 mm, 3 at 3 mm, 1 at 1 mm; the slab, the slopes, the
// pushes and the Pyramid at 3 mm as the option's), before any `limit=` run:
//   again    the candidate measured on everything again: `limit=0.003` makes "the option" stickByForce with
//            stickSlipLimit 3 mm in `friction`, `scenes`, `pyramid`, `brick`, and in scripts/gpu-stick-by-force.ts
//            `tables2`. The rules and readouts are those parts' own.
//            Predicted: friction: every slope to 26.45° holds (300-600 within 0.05 mm); stop distances within 0.1% of
//            the option's; the move after every stop at most 0.25 mm. scenes: of the option's three WORSE (Box Pile
//            (4k), Jointed Drop (34k), ragdoll-cloth) at most one is WORSE (about even odds: `ensemble` has Box Pile
//            chaotic under every rule); of its five BETTER (Brick Walls, Wall Smash, Breakable Wall, compounds,
//            showcase-scale) at least four stay BETTER; no scene SAME with the option becomes WORSE. pyramid: largest
//            under 30 mm at 600 and 1,800, RMS under the default's 8.74, at rest. brick: slot 113 does not pass
//            10 mm. tables2: the five tables' windows after 2,400 all at most 0.2 mm and at least four of the five
//            stopped by 2,400 by that part's criterion; the four controls stop.

//
// Outcomes (2026-12-06, headless Dawn on the M4 Max, load averages 4-100 while these ran, printed beside each scene;
// the full figures are in docs/FINDINGS.md 2026-12-06). Predictions as written above; a MISSED one stays as written.
// `cost`'s outcome is in FINDINGS.
//   friction  Slopes to 26.45°: both hold, 300-600 within 0.02 mm of each other: held. "Accelerations within 0.1% of
//             each other": MISSED (the option is −0.78% to +0.67% from the default, and nearer Coulomb at every
//             angle: +0.01%, −0.00%, −0.85%, −0.51%, −0.26% against +0.80%, −0.60%, −1.51%, −0.58%, −0.54%). Stop
//             distances within 0.6%: held. After the stop the default slides back 111.657 mm (up 20°), 71.352 (up
//             26°) and 1,495.238 (down 20°), the option 0.027, 0.018 and 0.032: held. "Flat, both under 0.5 mm":
//             MISSED for the default (−0.599, −1.073, −1.403 mm at 0.2, 1 and 2 m/s; the option −0.002, −0.115,
//             −0.203). The fresh flat push reads 727.814 mm in both rules, +78.5% of Coulomb: not explained here
//             (tests-gpu/stick-by-force.gpu.test.ts reads 392.37 mm for its fresh push on a 40 m floor); equal in
//             both rules to the digit.
//   scenes    The GPU repeats itself exactly (default against default again 0.000 mm on all 46), so
//             DIFFERENT-CHAOTIC never applies by the rule. "No scene WORSE": MISSED (Box Pile (4k), Jointed Drop
//             (34k), pages: ragdoll-cloth, each on its kinetic energy at step 600; `ensemble` reads them). BETTER:
//             Brick Walls (27k), Wall Smash (2k), Breakable Wall (600), pages: compounds, pages: showcase-scale.
//             "pages: terrain BETTER": MISSED (movers 3,382 against 3,407: still pouring at 600). SAME as predicted:
//             Empty, Rope, Spring, Spring Ratio, flag-field, particle-sheet; "Heavy Pendulum, flag-pole, cape-crowd,
//             garment-crowd SAME": MISSED (51.6 mm, and bodies in contact). Particles differ where the rule's bodies
//             do not (cloth-pile 100 mm, jelly-pour 328 mm).
//   pyramid   MISSED, as written above.
//   brick     Slot 113, built at 11.55 m (row 13 of 16): "over 12 m": MISSED; top three rows: held. It passes 5, 10,
//             25 and 50 mm at steps 63, 63, 64 and 66 with the option (within 30 steps, during its landing: held).
//             Without it the option's RMS is 8.22 against 8.76 mm and its largest 28.95 against 25.80: held.
//   ensemble  Chaotic under every rule (the perturbed runs end 0.6-12 m from run 0): held. "The option's largest
//             kinetic-energy sample over 2× the default's in at least two of three": MISSED, in none (Box Pile 81.1
//             against 70.0 J, Jointed Drop 708 against 695, ragdoll-cloth 224 against 229); so the sweep's three
//             WORSE were one instant on one path. With the 10 mm limit within 2×: held. What the option does show:
//             Box Pile's fastest body is 8.4-9.7 m/s in all five runs against 4.0-7.7 by default (5.3-7.2 at 10 mm,
//             5.7-7.9 at 3 mm). Pyramid: a brick over 40 mm in 4 of the option's 5 runs (228 mm in two) and in none
//             of the default's: held; "at most 1 with the 10 mm limit": MISSED (4); with 3 mm, none (largest
//             26.2-27.7 mm, RMS 7.66-8.00 against the default's 8.54-8.77). compounds: movers 112 against 538:
//             held; 115 at 10 mm, 128 at 3 mm: held; its largest sample 976 J with the option (76.0 by default),
//             111 and 110 J with the limits. pages: basic: one of the option's five runs has a body at 2.2 m/s (a
//             1.98 J sample; every default run under 4.2e-4 J); the same at 10 mm; at 3 mm one run with 0.40 m/s
//             (0.071 J). The check: run 0 reproduces `scenes`' step-600 energy except Jointed Drop's default (23.7
//             against 45.8 J), not explained.
//   again     (`limit=0.003`.) friction: equal to the option's to the digit shown: held. scenes: Box Pile (4k) and
//             Jointed Drop (34k) and ragdoll-cloth still WORSE by the step-600 rule, and Mona Lisa Tower (50k) too
//             (25.5 against 7.62 J; the option alone 12.7): "at most one of the three": MISSED; "no scene SAME
//             with the option becomes WORSE": held (Mona Lisa was DIFFERENT). Of the five BETTER, Brick Walls and
//             showcase-scale stay, Wall Smash and Breakable Wall read DIFFERENT (movers 1,112 and 5 against 1,120 and
//             9) and compounds reads mixed (movers 191 against 616, 53 J against 5.96 at that step): "at least
//             four": MISSED. pyramid: largest 26.74 and 26.85 mm at 600 and 1,800, RMS 7.67 and 7.65, at rest: held.
//             brick: the furthest brick is now slot 23 (26.74 mm; the default's own furthest, 25.80); slot 113 is not
//             among the five largest (under 17.6 mm), its 10 mm mark not read. tables2: in
//             scripts/gpu-stick-by-force.ts: four of five stop by 2,400: held; "all windows after 2,400 at most
//             0.2 mm": MISSED for 998 (14-17 mm a window); controls: held but for 548 (stops at 3,500).

import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUND_COUNTS, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildCrowd, COUNTS as CAPE_COUNTS, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildFlagField, COUNTS as FLAG_COUNTS, worldOptions as flagFieldOptions } from '../examples/flag-field-scene.ts';
import { buildFlagPole, WORLD as FLAG_POLE_WORLD } from '../examples/flag-pole-scene.ts';
import { buildGarmentCrowd, COUNTS as GARMENT_COUNTS, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { JellyPour, POUR, START as JELLY_START, worldOptions as jellyOptions } from '../examples/jelly-pour-scene.ts';
import { buildPans, COUNTS as PAN_COUNTS, panLayout, worldOptions as panOptions } from '../examples/kinematic-meshes-scene.ts';
import { buildParticleSheet, WORLD as SHEET_WORLD } from '../examples/particle-sheet-scene.ts';
import { buildRagdollCloth, START as RAGDOLL_CLOTH_START, worldOptions as ragdollClothOptions } from '../examples/ragdoll-cloth-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLL_COUNTS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildMassRatio, START_RATIO, worldOptions as massRatioOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, COUNTS as SCALE_COUNTS, scaleLayout, STORAGE as SCALE_STORAGE, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { buildTablecloth, COUNTS as TABLE_COUNTS, worldOptions as tableOptions } from '../examples/tablecloth-scene.ts';
import { buildTerrain, COUNTS as TERRAIN_COUNTS, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { gpuParams3D, GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { type Body, convexHull, type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

if (skip || !device) {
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
const args = process.argv.slice(2);
const named = (k: string) => args.find((a) => a.startsWith(`${k}=`))?.slice(k.length + 1);
const parts = args.filter((a) => !a.includes('='));
const want = (p: string) => parts.length === 0 || parts.includes(p);
const only = named('only')?.split(',');
const RUNS = Number(named('runs') ?? 3);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const gpuJobs = () => { try { return Math.max(0, Number(execSync("pgrep -f 'node.*(--test|bench|scripts/)' | wc -l").toString().trim()) - 1); } catch { return NaN; } };

type V = number[];
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 3) => f(x * 1000, d);
const pct = (x: number, d = 2) => `${x >= 0 ? '+' : ''}${f(100 * x, d)}%`;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
// limit=<metres>: "the option" is then stickByForce with that stickSlipLimit (the `again` runs, header)
const LIMIT = named('limit') === undefined ? undefined : Number(named('limit'));
// ccd=<m/s> (STE-3760, `scenes` only): "the option" is then stickByForce with `ccd` at that speed and `ccdDynamic`
const CCD = named('ccd') === undefined ? undefined : Number(named('ccd'));
if (CCD !== undefined && (!(CCD > 0) || parts.length !== 1 || parts[0] !== 'scenes')) throw new Error('ccd=<m/s> is for `scenes` alone');
const solverOption = (on: boolean): { stickByForce?: true; stickSlipLimit?: number; ccdDynamic?: true } => (on ? { stickByForce: true, ...(LIMIT === undefined ? {} : { stickSlipLimit: LIMIT }), ...(CCD === undefined ? {} : { ccdDynamic: true as const }) } : {});
const option = (on: boolean): { stickByForce?: true; stickSlipLimit?: number; ccdDynamic?: true; ccd?: { minSpeed: number } } => (on && CCD !== undefined ? { ...solverOption(on), ccd: { minSpeed: CCD } } : solverOption(on));
const random = (seed: number) => {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

// ---- friction ------------------------------------------------------------------------------------------------------------

const G = 9.81, MU = 0.5, SIDE = 0.3;
type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
/** A velocity with the contact history kept: patchBody, freshContacts false (tests-gpu/stick-by-force.gpu.test.ts). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}
const makeWorld = (on: boolean) => World.create({ device: gpu, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0], ...option(on) });
/** A fixed plane turned about z by `deg` (up the slope is (cos, sin, 0)) and the box on it, optionally moving. */
function onPlane(world: World, deg: number, velocity?: [number, number, number]) {
  const th = (deg * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const along: [number, number, number] = [Math.cos(th), Math.sin(th), 0];
  const normal: [number, number, number] = [-Math.sin(th), Math.cos(th), 0];
  const centre: [number, number, number] = [0, 100, 0];
  world.addBox({ size: [600, 1, 4], position: centre, rotation: q, fixed: true, friction: MU });
  const p0 = centre.map((c, i) => c + (0.5 + SIDE / 2) * normal[i]) as [number, number, number];
  const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU, ...(velocity ? { velocity } : {}) })!;
  return { box, along };
}

if (want('friction')) {
  for (const deg of [10, 20, 25, 26, 26.45, 27, 28, 30, 35, 45]) {
    const th = (deg * Math.PI) / 180, coulomb = G * (Math.sin(th) - MU * Math.cos(th));
    const out = [];
    for (const on of [false, true]) {
      const world = await makeWorld(on);
      const { box, along } = onPlane(world, deg);
      await world.read();
      const p0 = [...box.position];
      let p300: V = [], v60 = 0, v120 = 0;
      for (let k = 1; k <= 600; k++) {
        world.step();
        if (k % 10 === 0) await world.read();
        if (k === 60) v60 = -dot(box.velocity, along);
        if (k === 120) v120 = -dot(box.velocity, along);
        if (k === 300) p300 = [...box.position];
      }
      const d = (a: ArrayLike<number>, b: ArrayLike<number>) => -dot([0, 1, 2].map((i) => a[i] - b[i]), along);
      out.push({ all: d(box.position, p0), late: d(box.position, p300), a: v120 - v60 });
      world.destroy();
    }
    console.log(`friction slopes ${deg}°: down the slope over 1-600 / 300-600 mm: default ${mm(out[0].all)} / ${mm(out[0].late)}, stickByForce ${mm(out[1].all)} / ${mm(out[1].late)}` + (coulomb > 0 ? `; acceleration 60-120: default ${f(out[0].a, 4)} m/s² (Coulomb ${f(coulomb, 4)}, ${pct(out[0].a / coulomb - 1)}), stickByForce ${f(out[1].a, 4)} (${pct(out[1].a / coulomb - 1)}; from the default ${pct(out[1].a / out[0].a - 1, 3)})` : ' (the answer: 0)'));
  }
  const cases: [string, number, number, boolean][] = [['flat', 0, 0.05, true], ['flat', 0, 0.2, true], ['flat', 0, 1, true], ['flat', 0, 2, true], ['up 20°', 20, 2, true], ['down 20°', 20, -2, true], ['up 26°', 26, 2, true], ['flat, fresh contact', 0, 2, false]];
  for (const [name, deg, v, rested] of cases) {
    const th = (deg * Math.PI) / 180, coulomb = (v * v) / (2 * G * (MU * Math.cos(th) + Math.sign(v) * Math.sin(th)));
    const out = [];
    for (const on of [false, true]) {
      const world = await makeWorld(on);
      const th0 = (deg * Math.PI) / 180, dir: [number, number, number] = [Math.cos(th0) * v, Math.sin(th0) * v, 0];
      const { box, along } = onPlane(world, deg, rested ? undefined : dir);
      if (rested) {
        for (let s = 1; s <= 60; s++) { world.step(); if (s % 10 === 0) await world.read(); }
        await world.read();
      } else await world.read();
      const p0 = [...box.position], sign = Math.sign(v);
      if (rested) pushKeep(world, box, dir);
      let stop = 0;
      for (let k = 1; k <= 600 && !stop; k++) {
        world.step();
        await world.read();
        if (sign * dot(box.velocity, along) <= (rested ? 0 : 1e-3)) stop = k;
      }
      const d = sign * dot([0, 1, 2].map((i) => box.position[i] - p0[i]), along), ps = [...box.position];
      let after = 0, signed = 0;
      for (let k = 1; k <= 300; k++) {
        world.step();
        await world.read();
        const m = sign * dot([0, 1, 2].map((i) => box.position[i] - ps[i]), along);
        if (Math.abs(m) > Math.abs(after)) after = m;
        signed = m;
      }
      out.push({ stop, d, after, signed });
      world.destroy();
    }
    console.log(`friction push ${name} at ${Math.abs(v)} m/s${rested ? ' (rested 60 steps)' : ''}: Coulomb ${mm(coulomb)} mm; default stops at step ${out[0].stop || 'never'}, ${mm(out[0].d)} mm (${pct(out[0].d / coulomb - 1)}), then largest move ${mm(out[0].after)} mm (at +300 ${mm(out[0].signed)}; + is onward); stickByForce step ${out[1].stop || 'never'}, ${mm(out[1].d)} mm (${pct(out[1].d / coulomb - 1)}; from the default ${pct(out[1].d / out[0].d - 1)}), then ${mm(out[1].after)} mm (at +300 ${mm(out[1].signed)})`);
  }
}

// ---- the scene lists (as scripts/cap-hits.ts builds them) ------------------------------------------------------------------

interface Runner {
  solver: GpuSolver3D;
  world?: World;
  /** One frame's step, and whatever the page does with it. */
  step(n: number): void | Promise<void>;
  /** Let readbacks land (a World's counters readback, a sim's adapt). */
  settle(): Promise<void>;
  destroy(): void;
}
type Make = (on: boolean) => Promise<Runner>;
const lists: { name: string; make: Make }[] = [];
const worldRunner = (world: World, step?: (n: number) => void | Promise<void>): Runner => ({
  solver: world.solver, world, step: step ?? (() => { world.step(); }), settle: async () => { await world.read(); }, destroy: () => world.destroy(),
});

for (const scene of allScenes3D) {
  if (scene.name === 'Custom') continue;
  lists.push({
    name: `playground: ${scene.name}`,
    make: async (on) => {
      const opts = scene.options ?? {};
      const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
      const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), ...(on && CCD !== undefined ? { ccdMinSpeed: CCD } : {}) };
      const sim = createGpuSim3D(gpu, scene.name, params, undefined, undefined, undefined, solverOption(on));
      return { solver: sim.solver, step: () => { Object.assign(sim.params, params); sim.step(); }, settle: async () => { await gpu.queue.onSubmittedWorkDone(); }, destroy: () => sim.destroy() };
    },
  });
}
const page = (name: string, make: Make) => lists.push({ name: `pages: ${name}`, make });
page('basic', async (on) => {
  const rand = random(1);
  const world = await World.create({ device: gpu, maxBodies: 4000, ...option(on) });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  for (let row = 0; row < 12; row++) for (let i = 0; i < 12 - row; i++) world.addBox({ size: [1, 1, 1], position: [i - (11 - row) / 2, 0.5 + row, 0] });
  let link = world.addBox({ size: [1, 1, 1], position: [-8, 12, 0], fixed: true })!;
  for (let k = 1; k <= 8; k++) {
    const next = world.addBox({ size: [0.6, 0.9, 0.6], position: [-8, 12 - k, 0] })!;
    world.addJoint(link, next, { anchorA: [0, -0.5, 0], anchorB: [0, 0.45, 0], breakForce: 150, breakOnPull: true });
    link = next;
  }
  const rocks = [0, 1, 2].map(() => convexHull(Array.from({ length: 36 }, () => (rand() - 0.5) * 1.6))!);
  for (let k = 0; k < 18; k++) world.addHull({ shape: rocks[k % 3], position: [6 + (k % 3) * 1.8, 1 + Math.floor(k / 3) * 1.6, (k % 2) - 0.5] });
  world.readbackEvery = 30;
  // The page's rain left out: bodies added and removed during the run would change the slots compared
  return worldRunner(world);
});
page('compounds', async (on) => {
  const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)), ...option(on) });
  const pour = buildCompounds(world, count);
  while (pour.remaining > 0) pour.fill(1000);
  return worldRunner(world);
});
page('terrain', async (on) => {
  const count = TERRAIN_COUNTS.start, world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(count)), ...option(on) });
  const pour = buildTerrain(world, count);
  while (pour.remaining > 0) pour.fill(8000);
  return worldRunner(world);
});
page('kinematic-meshes', async (on) => {
  const count = PAN_COUNTS.start, world = await World.create({ device: gpu, ...panOptions(panLayout(count)), ...option(on) });
  const pans = buildPans(world, count);
  while (pans.remaining > 0) pans.fill(2500);
  return worldRunner(world);
});
page('showcase-scale', async (on) => {
  const count = SCALE_COUNTS.start, world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(count)), storage: SCALE_STORAGE, ...option(on) });
  const pile = buildScale(world, count);
  while (pile.remaining > 0) pile.fill(25000);
  return worldRunner(world);
});
page('showcase-mass-ratio', async (on) => {
  const world = await World.create({ device: gpu, ...massRatioOptions(), ...option(on) });
  buildMassRatio(world, START_RATIO);
  return worldRunner(world);
});
page('ragdoll-pile', async (on) => {
  const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ...option(on) });
  buildRagdollPile(world, count);
  return worldRunner(world);
});
page('ragdoll-cloth', async (on) => {
  const world = await World.create({ device: gpu, ...ragdollClothOptions(RAGDOLL_CLOTH_START), ...option(on) });
  buildRagdollCloth(world, RAGDOLL_CLOTH_START);
  return worldRunner(world);
});
page('cloth-pile', async (on) => {
  const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START), ...option(on) });
  buildClothPile(world, CLOTH_START);
  return worldRunner(world);
});
page('jelly-pour', async (on) => {
  const world = await World.create({ device: gpu, ...jellyOptions(JELLY_START), ...option(on) });
  const pour = new JellyPour(world, JELLY_START);
  pour.pourWave(0);
  let lastWave = 0;
  return worldRunner(world, async (n) => {
    if (pour.remaining > 0 && (n - 1 - lastWave) * world.dt >= POUR.every) {
      await world.read();
      pour.pourWave(pour.top());
      lastWave = n - 1;
    }
    world.step();
  });
});
page('cape-crowd', async (on) => {
  const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start), ...option(on) });
  const crowd = buildCrowd(world, CAPE_COUNTS.start);
  let time = 0;
  return worldRunner(world, () => { time += world.dt; crowd.frame(time); world.step(); });
});
page('garment-crowd', async (on) => {
  const world = await World.create({ device: gpu, ...garmentOptions(GARMENT_COUNTS.start), ...option(on) });
  const crowd = buildGarmentCrowd(world, GARMENT_COUNTS.start);
  let time = 0;
  return worldRunner(world, () => { time += world.dt; crowd.frame(time); world.step(); });
});
page('flag-field', async (on) => {
  const world = await World.create({ device: gpu, ...flagFieldOptions(FLAG_COUNTS.start), ...option(on) });
  buildFlagField(world, FLAG_COUNTS.start);
  return worldRunner(world);
});
page('tablecloth', async (on) => {
  const world = await World.create({ device: gpu, ...tableOptions(TABLE_COUNTS.start), ...option(on) });
  const table = buildTablecloth(world, TABLE_COUNTS.start);
  let time = 0;
  return worldRunner(world, () => { time += world.dt; table.frame(time, null); world.step(); });
});
page('flag-pole', async (on) => {
  const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD, ...option(on) });
  buildFlagPole(world);
  return worldRunner(world);
});
page('particle-sheet', async (on) => {
  const world = await World.create({ device: gpu, ...SHEET_WORLD, ...option(on) });
  buildParticleSheet(world);
  return worldRunner(world);
});
const picked = (name: string) => !only || only.some((o) => name.toLowerCase().includes(o.toLowerCase()));

// ---- scenes --------------------------------------------------------------------------------------------------------------

type Snap = { bodies: Float32Array; particles: Float32Array | null };
async function snap(r: Runner): Promise<Snap> {
  await gpu.queue.onSubmittedWorkDone();
  const bodies = new Float32Array(await r.solver.readBodies());
  let particles: Float32Array | null = null;
  if ((r.solver as unknown as { particleCount: number }).particleCount > 0) particles = new Float32Array(await r.solver.readParticles());
  return { bodies, particles };
}
const count = (a: Float32Array) => Math.floor(a.length / BODY_FLOATS);
const moved = (a: Float32Array, b: Float32Array, i: number) => Math.hypot(a[i * BODY_FLOATS] - b[i * BODY_FLOATS], a[i * BODY_FLOATS + 1] - b[i * BODY_FLOATS + 1], a[i * BODY_FLOATS + 2] - b[i * BODY_FLOATS + 2]);
function qrotInv(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const x = -q[0], y = -q[1], z = -q[2], w = q[3], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
type Stats = { dynamic: number; movers10um: number; movers1mm: number; drift: number; ke: number; fastest: number; lost: number };
function stats(s300: Float32Array, s540: Float32Array, s599: Float32Array, s600: Float32Array): Stats {
  const out: Stats = { dynamic: 0, movers10um: 0, movers1mm: 0, drift: 0, ke: 0, fastest: 0, lost: 0 };
  const n = Math.min(count(s300), count(s600));
  for (let i = 0; i < n; i++) {
    const o = i * BODY_FLOATS, m = s600[o + B_SIZE + 3];
    if (!(m > 0)) continue;
    out.dynamic++;
    const p = [s600[o + B_POS], s600[o + B_POS + 1], s600[o + B_POS + 2]];
    if (!p.every(Number.isFinite) || Math.hypot(p[0], p[1], p[2]) > 1000) { out.lost++; continue; }
    if (moved(s600, s599, i) > 1e-5) out.movers10um++;
    if (moved(s600, s540, i) > 1e-3) out.movers1mm++;
    out.drift = Math.max(out.drift, moved(s600, s300, i));
    const v = [s600[o + B_VEL], s600[o + B_VEL + 1], s600[o + B_VEL + 2]];
    const w = qrotInv(s600.subarray(o + B_ROT, o + B_ROT + 4), s600.subarray(o + B_ANGVEL, o + B_ANGVEL + 3));
    const e = 0.5 * m * dot(v, v) + 0.5 * (s600[o + B_MOMENT] * w[0] * w[0] + s600[o + B_MOMENT + 1] * w[1] * w[1] + s600[o + B_MOMENT + 2] * w[2] * w[2]);
    if (Number.isFinite(e)) out.ke += e;
    out.fastest = Math.max(out.fastest, Math.hypot(v[0], v[1], v[2]));
  }
  return out;
}
function apart(a: Float32Array, b: Float32Array): { most: number; median: number } {
  const d: number[] = [];
  const n = Math.min(count(a), count(b));
  for (let i = 0; i < n; i++) {
    if (!(a[i * BODY_FLOATS + B_SIZE + 3] > 0)) continue;
    const x = moved(a, b, i);
    if (Number.isFinite(x)) d.push(x);
  }
  return { most: d.length ? Math.max(...d.slice(0, 100000), ...d.slice(100000, 200000), ...d.slice(200000)) : 0, median: median(d) };
}
const maxOf = (d: number[]) => d.reduce((a, x) => (x > a ? x : a), 0);

if (want('scenes')) {
  const notBuilt: string[] = [];
  for (const { name, make } of lists) {
    if (!picked(name)) continue;
    const runs: { snaps: Snap[]; rigid: Stats; parts: Stats | null }[] = [];
    try {
      for (const on of [false, false, true]) {
        const r = await make(on);
        const snaps: Snap[] = [];
        for (let n = 1; n <= 600; n++) {
          await r.step(n);
          if (n % 10 === 0) await r.settle();
          if (n === 300 || n === 540 || n === 599 || n === 600) snaps.push(await snap(r));
        }
        const [a, b, c, d] = snaps;
        runs.push({ snaps: [a, d], rigid: stats(a.bodies, b.bodies, c.bodies, d.bodies), parts: a.particles && b.particles && c.particles && d.particles ? stats(a.particles, b.particles, c.particles, d.particles) : null });
        r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
    } catch (e) {
      notBuilt.push(`${name}: ${String(e).slice(0, 200)}`);
      continue;
    }
    const line = (s: Stats) => `dynamic ${s.dynamic}, over 10 µm in the last step ${s.movers10um}, over 1 mm over 540-600 ${s.movers1mm}, largest move 300-600 ${mm(s.drift, 2)} mm, KE ${s.ke.toExponential(2)} J, fastest ${f(s.fastest, 4)} m/s, lost ${s.lost}`;
    const [A, A2, B] = runs;
    const ap = (x: typeof A, y: typeof A, k: number) => { const r = apart(x.snaps[k].bodies, y.snaps[k].bodies); const p = x.snaps[k].particles && y.snaps[k].particles ? apart(x.snaps[k].particles!, y.snaps[k].particles!) : null; return `${mm(r.most, 3)} (median ${mm(r.median, 4)})${p ? `, particles ${mm(p.most, 3)} (median ${mm(p.median, 4)})` : ''}`; };
    console.log(`\n### ${name} (${load()}, other jobs ${gpuJobs()})`);
    console.log(`  default:       ${line(A.rigid)}${A.parts ? `\n    particles:   ${line(A.parts)}` : ''}`);
    console.log(`  default again: ${line(A2.rigid)}${A2.parts ? `\n    particles:   ${line(A2.parts)}` : ''}`);
    console.log(`  ${CCD === undefined ? 'stickByForce: ' : `stickByForce, ccd ${CCD} m/s, ccdDynamic:`} ${line(B.rigid)}${B.parts ? `\n    particles:   ${line(B.parts)}` : ''}`);
    console.log(`  apart, mm, at 300 / 600: default against default again ${ap(A, A2, 0)} / ${ap(A, A2, 1)}; default against stickByForce ${ap(A, B, 0)} / ${ap(A, B, 1)}`);
    // The verdict rule of the header, on the rigid bodies
    const worse = (x: Stats, a: Stats, b: Stats) => x.lost > Math.max(a.lost, b.lost) || (x.movers1mm > 1.2 * Math.max(a.movers1mm, b.movers1mm) && x.movers1mm > Math.max(a.movers1mm, b.movers1mm) + 5) || (x.ke > 2 * Math.max(a.ke, b.ke) && x.ke > Math.max(a.ke, b.ke) + 1e-3);
    const better = (x: Stats, a: Stats, b: Stats) => x.lost < Math.min(a.lost, b.lost) || (x.movers1mm < Math.min(a.movers1mm, b.movers1mm) / 1.2 && x.movers1mm < Math.min(a.movers1mm, b.movers1mm) - 5) || (x.ke < Math.min(a.ke, b.ke) / 2 && x.ke < Math.min(a.ke, b.ke) - 1e-3);
    const dAA = apart(A.snaps[1].bodies, A2.snaps[1].bodies).most, dAB = apart(A.snaps[1].bodies, B.snaps[1].bodies).most;
    const w = worse(B.rigid, A.rigid, A2.rigid), b = better(B.rigid, A.rigid, A2.rigid);
    const verdict = w && b ? 'MIXED (worse on one count, better on another)' : w ? 'WORSE' : b ? 'BETTER' : dAB < 1e-4 && dAA < 1e-4 ? 'SAME' : dAB <= 3 * dAA ? 'DIFFERENT-CHAOTIC' : 'DIFFERENT';
    console.log(`  verdict by the header's rule (rigid bodies): ${verdict}`);
  }
  console.log(`\nscenes not built: ${notBuilt.length ? notBuilt.join('; ') : 'none'}`);
}
void maxOf;

// ---- cost ----------------------------------------------------------------------------------------------------------------

if (want('cost')) {
  type Case = { name: string; lead: number; make: Make; sleep?: boolean };
  const cases: Case[] = [];
  for (const c of BENCH_CASES) {
    // One reference build per run, shared by the three solvers of that run (the reference is only read)
    let ref: Solver | null = null, users = 0;
    cases.push({
      name: `bench: ${c.name} (${c.tier}, ${c.iterations} iterations)`,
      lead: c.lead,
      make: async (on) => {
        if (!ref || users % 3 === 0) { ref = new Solver(); c.build(ref); ref.iterations = c.iterations; }
        users++;
        const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, ...solverOption(on) });
        let n = 0;
        return { solver, step: () => { solver.step(); n++; }, settle: async () => { solver.adapt(await solver.readCounters()); }, destroy: () => solver.destroy() };
      },
    });
  }
  for (const l of lists) if (l.name.startsWith('pages: ')) cases.push({ name: l.name, lead: 30, make: l.make });
  cases.push({
    name: 'not shipped: the compounds pour with sleep on',
    lead: 30,
    sleep: true,
    make: async (on) => {
      const n = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(n)), sleep: true, ...option(on) });
      const pour = buildCompounds(world, n);
      while (pour.remaining > 0) pour.fill(1000);
      return worldRunner(world);
    },
  });
  const PER = 20, ROUNDS = 6;
  console.log(`cost, M4 Max only (headless Dawn): ${ROUNDS} rounds of ${PER} steps per solver per window, the queue drained around each batch; a ratio counts where the window's A/A is within 1%`);
  for (let run = 1; run <= RUNS; run++) {
    for (const c of cases) {
      if (!picked(c.name)) continue;
      let rs: Runner[] = [];
      try {
        rs = [await c.make(false), await c.make(true), await c.make(false)];
        const steps = rs.map(() => 0);
        const lockstep = async (n: number) => {
          for (let i = 1; i <= n; i++) {
            for (const [j, r] of rs.entries()) await r.step(++steps[j]);
            if (i % 10 === 0) for (const r of rs) await r.settle();
          }
          for (const r of rs) await r.settle();
          await gpu.queue.onSubmittedWorkDone();
        };
        const window = async () => {
          const samples: number[][] = rs.map(() => []);
          for (let k = 0; k < ROUNDS; k++) for (const [j, r] of rs.entries()) {
            await gpu.queue.onSubmittedWorkDone();
            const t = performance.now();
            for (let i = 0; i < PER; i++) await r.step(++steps[j]);
            await gpu.queue.onSubmittedWorkDone();
            samples[j].push((performance.now() - t) / PER);
            await r.settle();
          }
          return samples.map((s) => median(s));
        };
        const report = async (label: string, ms: number[], l0: string) => {
          const aa = ms[2] / ms[0], ratio = ms[1] / ms[0], counts = Math.abs(aa - 1) <= 0.01;
          const counters = await Promise.all(rs.map((r) => r.solver.readCounters()));
          let extra = '';
          if (c.sleep) {
            const sl = await Promise.all(rs.map((r) => r.world!.readSleep()));
            extra = `; asleep ${sl.map((s) => (s as unknown as { asleep?: number; sleeping?: number }).asleep ?? (s as unknown as { sleeping?: number }).sleeping ?? JSON.stringify(s)).join(' / ')}`;
          }
          console.log(`  run ${run}, ${c.name}, ${label} (to step ${steps[0]}): default ${f(ms[0], 3)} ms/step, stickByForce ${f(ms[1], 3)}, default again ${f(ms[2], 3)}; with / default ${f(ratio, 3)}, A/A ${f(aa, 3)}: ${counts ? 'counts' : 'does not count'}; contacts ${counters.map((x) => x.contacts).join(' / ')}${extra}; ${l0} → ${load()}, other jobs ${gpuJobs()}`);
        };
        await lockstep(c.lead);
        let l0 = load();
        await report('early', await window(), l0);
        await lockstep(600);
        l0 = load();
        await report('settled', await window(), l0);
      } catch (e) {
        console.log(`  run ${run}, ${c.name}: NOT MEASURED: ${String(e).slice(0, 200)}`);
      } finally {
        for (const r of rs) r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
    }
  }
}

// ---- pyramid (stated in the header before its run) ---------------------------------------------------------------------------

if (parts.includes('pyramid')) {
  const make = lists.find((l) => l.name === 'playground: Pyramid')!.make;
  for (const on of [false, true]) {
    const r = await make(on);
    const built = (await snap(r)).bodies;
    let at600: Float32Array | null = null;
    for (let n = 1; n <= 1800; n++) {
      await r.step(n);
      if (n % 10 === 0) await r.settle();
      if (n === 1799 || n === 300 || n === 600 || n === 1200 || n === 1800) {
        const b = (await snap(r)).bodies;
        if (n === 1799) { at600 = at600 ?? b; (r as unknown as { prev: Float32Array }).prev = b; continue; }
        const h: number[] = [];
        for (let i = 0; i < count(b); i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0) h.push(Math.hypot(b[i * BODY_FLOATS] - built[i * BODY_FLOATS], b[i * BODY_FLOATS + 1] - built[i * BODY_FLOATS + 1]));
        const rmsH = Math.sqrt(h.reduce((a, x) => a + x * x, 0) / h.length);
        let extra = '';
        if (n === 600) at600 = b;
        if (n === 1800) {
          const prev = (r as unknown as { prev: Float32Array }).prev;
          let movers = 0, drift = 0;
          for (let i = 0; i < count(b); i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0) { if (moved(b, prev, i) > 1e-5) movers++; drift = Math.max(drift, moved(b, at600!, i)); }
          extra = `; over 10 µm in the last step ${movers}; largest move 600-1,800 ${mm(drift, 3)} mm`;
        }
        console.log(`pyramid (GPU), ${on ? 'stickByForce' : 'default'}, step ${n}: ${h.length} bricks, built finite ${Array.from(built.subarray(0, 3)).every(Number.isFinite)}; horizontal from built largest ${mm(Math.max(...h), 2)} mm, RMS ${mm(rmsH, 2)}, over 10 mm ${h.filter((x) => x > 0.01).length}${extra}`);
      }
    }
    r.destroy();
  }
}

if (parts.includes('brick')) {
  const make = lists.find((l) => l.name === 'playground: Pyramid')!.make;
  const tracks: { h: number[][]; z: number[] }[] = [];
  for (const on of [false, true]) {
    const r = await make(on);
    const built = (await snap(r)).bodies;
    const h: number[][] = [];
    for (let n = 1; n <= 600; n++) {
      await r.step(n);
      if (n % 10 === 0) await r.settle();
      const b = (await snap(r)).bodies;
      h.push(Array.from({ length: count(b) }, (_, i) => (b[i * BODY_FLOATS + B_SIZE + 3] > 0 ? Math.hypot(b[i * BODY_FLOATS] - built[i * BODY_FLOATS], b[i * BODY_FLOATS + 1] - built[i * BODY_FLOATS + 1]) : 0)));
    }
    tracks.push({ h, z: Array.from({ length: count(built) }, (_, i) => built[i * BODY_FLOATS + 2]) });
    r.destroy();
  }
  const end = tracks[1].h[599], worst = end.indexOf(Math.max(...end));
  const first = (t: number[][], x: number) => { const k = t.findIndex((row) => row[worst] > x); return k < 0 ? 'never' : String(k + 1); };
  console.log(`brick: slot ${worst}, built at height ${f(tracks[1].z[worst], 2)} m; passes 5 / 10 / 25 / 50 mm at steps: default ${[0.005, 0.01, 0.025, 0.05].map((x) => first(tracks[0].h, x)).join(' / ')}, stickByForce ${[0.005, 0.01, 0.025, 0.05].map((x) => first(tracks[1].h, x)).join(' / ')}; at 600: default ${mm(tracks[0].h[599][worst], 2)} mm, stickByForce ${mm(end[worst], 2)} mm`);
  for (const [k, t] of tracks.entries()) {
    const e = t.h[599].filter((_, i) => i !== worst && t.h[599][i] > 0), top = t.h[599].map((x, i) => ({ x, i })).sort((a, b) => b.x - a.x).slice(0, 5);
    console.log(`brick, ${k ? 'stickByForce' : 'default'}, without slot ${worst} at 600: RMS ${mm(Math.sqrt(e.reduce((a, x) => a + x * x, 0) / e.length), 2)} mm, largest ${mm(Math.max(...e), 2)}; the five largest: ${top.map((o) => `slot ${o.i} (built at ${f(t.z[o.i], 2)} m) ${mm(o.x, 2)}`).join(', ')}`);
  }
}

// ---- ensemble (stated in the header before its run) ---------------------------------------------------------------------------

if (parts.includes('ensemble')) {
  type Rule = { name: string; opts: { stickByForce?: true; stickSlipLimit?: number } };
  const rules: Rule[] = [{ name: 'default', opts: {} }, { name: 'stickByForce', opts: { stickByForce: true } }, { name: 'limit 10 mm', opts: { stickByForce: true, stickSlipLimit: 0.01 } }, { name: 'limit 3 mm', opts: { stickByForce: true, stickSlipLimit: 0.003 } }];
  // limits=<m>,<m> (2026-12-06, scripts/stick-throws.ts `limits`): the rules are then the default and stickByForce with each of those limits
  if (named('limits')) rules.splice(1, rules.length, ...named('limits')!.split(',').map((x) => ({ name: `limit ${Number(x) * 1000} mm`, opts: { stickByForce: true as const, stickSlipLimit: Number(x) } })));
  type Built = { r: Runner; pyramid: boolean };
  const playground = (name: string) => async (rule: Rule, k: number): Promise<Built> => {
    const scene = allScenes3D.find((x) => x.name === name)!;
    const opts = scene.options ?? {};
    const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
    const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
    const ref = new Solver();
    scene.build(ref, opts);
    const dyn = ref.bodies.filter((b) => b.mass > 0);
    if (k > 0) { const b = dyn[Math.floor((k * dyn.length) / 5)]; b.positionLin[0] += 1e-5; b.initialLin[0] += 1e-5; }
    const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, capacity: scene.capacity?.(opts), ...rule.opts });
    Object.assign(solver.params, params, { up: REF_UP });
    return { r: { solver, step: () => { Object.assign(solver.params, params, { up: REF_UP }); solver.step(); }, settle: async () => { solver.adapt(await solver.readCounters()); }, destroy: () => solver.destroy() }, pyramid: name === 'Pyramid' };
  };
  const nudge = (world: World, k: number) => {
    if (k === 0) return;
    const dyn = world.bodies.filter((b) => !b.fixed);
    const b = dyn[Math.floor((k * dyn.length) / 5)];
    b.reset({ position: [b.position[0] + 1e-5, b.position[1], b.position[2]], rotation: [...b.rotation] as Quat, velocity: [...b.velocity] as [number, number, number], angularVelocity: [...b.angularVelocity] as [number, number, number] });
  };
  const cases: [string, (rule: Rule, k: number) => Promise<Built>][] = [
    ['playground: Pyramid', playground('Pyramid')],
    ['playground: Box Pile (4k)', playground('Box Pile (4k)')],
    ['playground: Jointed Drop (34k)', playground('Jointed Drop (34k)')],
    ['playground: Bridge', playground('Bridge')],
    ['playground: Mona Lisa Tower (50k)', playground('Mona Lisa Tower (50k)')],
    ['pages: ragdoll-cloth', async (rule, k) => { const world = await World.create({ device: gpu, ...ragdollClothOptions(RAGDOLL_CLOTH_START), ...rule.opts }); buildRagdollCloth(world, RAGDOLL_CLOTH_START); nudge(world, k); return { r: worldRunner(world), pyramid: false }; }],
    ['pages: compounds', async (rule, k) => { const n = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(n)), ...rule.opts }); const pour = buildCompounds(world, n); while (pour.remaining > 0) pour.fill(1000); nudge(world, k); return { r: worldRunner(world), pyramid: false }; }],
    ['pages: basic', async (rule, k) => { const rand = random(1); const w = await World.create({ device: gpu, maxBodies: 4000, ...rule.opts }); w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true }); for (let row = 0; row < 12; row++) for (let i = 0; i < 12 - row; i++) w.addBox({ size: [1, 1, 1], position: [i - (11 - row) / 2, 0.5 + row, 0] }); let link = w.addBox({ size: [1, 1, 1], position: [-8, 12, 0], fixed: true })!; for (let j = 1; j <= 8; j++) { const next = w.addBox({ size: [0.6, 0.9, 0.6], position: [-8, 12 - j, 0] })!; w.addJoint(link, next, { anchorA: [0, -0.5, 0], anchorB: [0, 0.45, 0], breakForce: 150, breakOnPull: true }); link = next; } const rocks = [0, 1, 2].map(() => convexHull(Array.from({ length: 36 }, () => (rand() - 0.5) * 1.6))!); for (let j = 0; j < 18; j++) w.addHull({ shape: rocks[j % 3], position: [6 + (j % 3) * 1.8, 1 + Math.floor(j / 3) * 1.6, (j % 2) - 0.5] }); w.readbackEvery = 30; nudge(w, k); return { r: worldRunner(w), pyramid: false }; }],
  ];
  const energy = (b: Float32Array) => {
    let ke = 0, fastest = 0, lost = 0;
    for (let i = 0; i < count(b); i++) {
      const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
      if (!(m > 0)) continue;
      const v = [b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]];
      if (![b[o], b[o + 1], b[o + 2]].every(Number.isFinite) || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000) { lost++; continue; }
      const w = qrotInv(b.subarray(o + B_ROT, o + B_ROT + 4), b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3));
      const e = 0.5 * m * dot(v, v) + 0.5 * (b[o + B_MOMENT] * w[0] * w[0] + b[o + B_MOMENT + 1] * w[1] * w[1] + b[o + B_MOMENT + 2] * w[2] * w[2]);
      if (Number.isFinite(e)) ke += e;
      fastest = Math.max(fastest, Math.hypot(v[0], v[1], v[2]));
    }
    return { ke, fastest, lost };
  };
  for (const [name, make] of cases) {
    if (!picked(name)) continue;
    console.log(`\n### ensemble, ${name} (${load()}, other jobs ${gpuJobs()})`);
    for (const rule of rules) {
      const rows: { med: number; most: number; fastest: number; movers: number; lost: number; end: Float32Array; ke600: number; pyr: string }[] = [];
      for (let k = 0; k < 5; k++) {
        const { r, pyramid } = await make(rule, k);
        const built = (await snap(r)).bodies;
        const ke: number[] = [];
        let fastest = 0, lost = 0, s840: Float32Array | null = null, ke600 = NaN;
        for (let n = 1; n <= 900; n++) {
          await r.step(n);
          if (n % 10 === 0) await r.settle();
          if (n >= 300 && n % 10 === 0) {
            const b = (await snap(r)).bodies, e = energy(b);
            ke.push(e.ke);
            fastest = Math.max(fastest, e.fastest);
            lost = e.lost;
            if (n === 600) ke600 = e.ke;
            if (n === 840) s840 = b;
          }
        }
        const end = (await snap(r)).bodies;
        let movers = 0;
        for (let i = 0; i < count(end); i++) if (end[i * BODY_FLOATS + B_SIZE + 3] > 0 && moved(end, s840!, i) > 1e-3) movers++;
        let pyr = '';
        if (pyramid) {
          const h: number[] = [];
          for (let i = 0; i < count(end); i++) if (end[i * BODY_FLOATS + B_SIZE + 3] > 0) h.push(Math.hypot(end[i * BODY_FLOATS] - built[i * BODY_FLOATS], end[i * BODY_FLOATS + 1] - built[i * BODY_FLOATS + 1]));
          pyr = `${mm(Math.max(...h), 1)}/${mm(Math.sqrt(h.reduce((a, x) => a + x * x, 0) / h.length), 2)}/${h.filter((x) => x > 0.01).length}/${h.filter((x) => x > 0.04).length}`;
        }
        rows.push({ med: median(ke), most: Math.max(...ke), fastest, movers, lost, end, ke600, pyr });
        r.destroy();
        await gpu.queue.onSubmittedWorkDone();
      }
      const from0 = rows.slice(1).map((x) => mm(apart(x.end, rows[0].end).most, 2));
      const col = (g: (x: (typeof rows)[0]) => number, fmt: (x: number) => string) => `${fmt(median(rows.map(g)))} (${rows.map((x) => fmt(g(x))).join(', ')})`;
      console.log(`  ${rule.name}: KE median over 300-900, median of 5 runs (each): ${col((x) => x.med, (x) => x.toExponential(2))} J; largest KE sample ${col((x) => x.most, (x) => x.toExponential(2))} J; fastest body ${col((x) => x.fastest, (x) => f(x, 3))} m/s; over 1 mm over 840-900 ${col((x) => x.movers, (x) => String(x))}; lost ${rows.map((x) => x.lost).join(', ')}; runs 1-4 from run 0 at 900: ${from0.join(', ')} mm; run 0 KE at 600 ${rows[0].ke600.toExponential(2)} J${rows[0].pyr ? `; horizontal from built at 900, largest mm / RMS mm / over 10 mm / over 40 mm: ${rows.map((x) => x.pyr).join('  ')}` : ''}`);
    }
  }
}

process.exit(0);
