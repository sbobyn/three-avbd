// STE-3760, the lead's ruling of 2026-12-06: trace the five physics bounds that `ccd` on by default moved, before the
// default can merge. Measurement only: no solver change. Headless Dawn on the M4 Max only; poses, velocities, contacts
// and counters, no timings. No M1 or GTX 1080 figures.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-trace.ts [scale] [kick] [more] [energy] [press] [strike] [ragdolls] [ragdolls2] [ragdolls3] [ragdolls4] [pile-steps] [elbow] [elbow2]
//
// Each part's predictions are written in this header before the part first runs (the commit that adds a part precedes
// its run); results and misses are in docs/FINDINGS.md 2026-12-06 "`ccd` on by default: the five bounds traced".
//
// scale: tests-gpu/showcase-scale.gpu.test.ts:95. The test's run of 1,000 bodies (examples/showcase-scale-scene.ts,
//   its worldOptions: dt 1/60, 4 iterations), a ball fired at step 181, 300 steps, built and stepped as the test does
//   (a wait for the GPU every 10 steps); the test failed with a pile body 7.07 m from the middle (arena half-width
//   6.50 m, walls 4 m high and 2 m thick, their inner faces at ±6.50) where the old default had 6.30 m.
//   Arms: `ccd: false`; the default; `ccd: true, ccdTurnCompounds: false`.
//   Per arm: the farthest pile body at the end (slot, shape, position) and every pile body past 6.50 m. Then the arm
//   again with every body float read after each step from 181 (the read cadence is checked: the farthest body's end
//   position must match the first run's to 1e-6 m, or the mismatch is reported), and for the default's farthest body:
//     - its position, speed and spin each step, and the step it first passes 6.50 m, with its height there;
//     - `pushed`: |pos − initialPos − vel·dt| above 1e-5 m after a step. The solve sets vel = (pos − initialPos)/dt;
//       only the CCD turn check moves a body after that (wgsl-ccd.ts ccdTurnCheck), so this marks its pushes;
//     - `gate`: the turn check's gate recomputed (turn over the step × bounding radius above minSpeed·dt);
//     - `sweeping`: |v| above minSpeed at the step's start (it gets speculative pads);
//     - its contacts with fixed bodies (the floor and walls) after the step, and `speculative`: such a contact while
//       the body's surface is more than twice the contact margin from that fixed box (a pad, not an overlap);
//     - the energy (kinetic and potential, m g y) of the pile and ball each step: the largest one-step rise after the
//       ball's first contact, in both arms.
//   Then the scale of chaos: 8 more runs of `ccd: false` and of the default with the ball's start moved k µm along x
//   (k = 1..8): the farthest body and the pile bodies past 6.50 m in each.
//   Predictions (stated before the first run, 2026-12-06):
//     S1 the default reproduces the test's 7.07 m and `ccd: false` its 6.30 m; reading every step does not change
//        either (as #360 found for the compounds pour).
//     S2 the default's farthest body is not inside the wall: at the end its centre is above the wall's top (y > 4 m
//        less its own half-size) or beyond its outer face (> 8.5 m); it was thrown by the ball and landed on the
//        wall's 2 m top. If it is inside the wall (|x| or |z| within 6.5-8.5 m and y under 4 m), S2 is wrong and CCD
//        or the solve put a body through a wall face.
//     S3 no turn-check push on that body in the 5 steps before it first passes 6.50 m, and no speculative contact
//        with a wall in those steps (my guess: the difference is upstream, in how the ball's hit spread).
//     S4 no energy from nowhere: after the ball's first contact the pile-and-ball energy never rises by more than 1%
//        of its value in one step, in either arm.
//     S5 `ccd: true, ccdTurnCompounds: false` is the default bit for bit (the scene has no compound).
//     S6 chaos: with 1 µm moves of the ball, `ccd: false` puts a body past 6.50 m in at least 1 run of 8, and the
//        default in no more than 3 runs more than `ccd: false` does. If `ccd: false` never does and the default does
//        in most, the default is worse here by more than chance.
//
// kick: follows `scale`, whose first run found the default's body (slot 926) kicked at step 240 while sliding up the
//   -z wall: |v| 2.16 -> 6.40 m/s and |ω| 5.9 -> 22.6 rad/s in one step, after which it rose over the wall's top and
//   flew along it to the corner. This part asks what kicked it. The default's run again, and for steps 237 to 242 every
//   contact of that body after the step: the other body (wall, ball or pile slot), its speed at the step's start and
//   end, the contact's normal force (lam[0]) and its `pen` as read. Then the same run with `world.ccd = null` set just
//   before step 240 (the state up to 239 is the default's, bit for bit), and with it set just before step 232 (when
//   the body reached the wall): the body's |v| and |ω| after step 240 and where it ends.
//   Predictions (stated before the first run, 2026-12-06):
//     K1 the kick is an ordinary collision: with CCD turned off just before step 240 the body still leaves that step
//        above 5 m/s. If it stays near 2 m/s, CCD's contacts in that one step made the kick.
//     K2 one of its contacts at step 240 is with the ball or with a pile body that started the step above 4.8 m/s.
//     K3 with CCD off from step 232 the body does not end past the wall face (the run has diverged by 300).
//
// more: follows `kick` (the kick is an ordinary squeeze between pile body 941 and the wall: it happens with CCD turned
//   off just before that step too, and the body still ends on the wall's top). Two things left open by `scale`:
//   its 8 nudged runs put no body past the wall in either arm, and the default's largest one-step energy rise was
//   1.96% (S4 missed) against 0.62%.
//   (1) 40 more runs of each arm, the ball's start moved 9..48 µm along x: runs with a pile body past 6.50 m, and for
//       each such body whether it is on or over the wall's top (y above 4 m less 0.3) or inside the wall.
//   (2) both arms read every step from 181: the sum of the one-step energy rises after the ball's first contact, the
//       steps rising by more than 0.5%, and at each arm's largest rise the share of it in the ball and the three
//       pile bodies that gained most (slot, gain, |v| before and after, whether it began the step above minSpeed).
//   Predictions (stated before the first run, 2026-12-06):
//     M1 each arm has between 0 and 4 runs of 40 with a body past the wall face, the arms differ by at most 3 runs,
//        and every such body is on or over the top, none inside a wall.
//     M2 the sums of the energy rises differ by less than a factor of 2 between the arms.
//     M3 at the default's largest rise more than half of the gain is the ball's (a deep overlap of the 84 kg ball
//        being pushed out), not a pile body's.
//
// energy: follows `more`, where M2 missed: the default's energy rises summed to 160.3 J against 62.2 J in one run
//   each, nearly all of it the 84 kg ball's (it is pushed up out of the pile it sank into). One run each says nothing
//   about the spread, so: the same sum over 6 nudged runs of each arm (the ball's start moved 1..6 µm along x).
//   Prediction (stated before the first run, 2026-12-06):
//     E1 the two arms' ranges overlap: the default's smallest sum is below `ccd: false`'s largest. If every default
//        sum is above every `ccd: false` sum, the default adds energy to this scene and that is a finding to chase.
//
// press: the lead's question of 2026-12-06 after `energy` left it open: does `ccd` on add energy? A controlled case
//   in place of the chaotic pile. A fixed floor; 25 boxes of 0.5 m and 0.125 kg (density 1) in one 5 × 5 layer at a
//   0.55 m pitch, left 60 steps; then a sphere of radius 1 m and 84 kg (density 20), its lowest point 0.2 m above the
//   layer, moving down at 3 m/s (under the 4.8 m/s threshold, as the pile's ball was at its rises), a little off
//   centre. dt 1/60, 4 iterations, friction 0.5 (the showcase-scale scene's). 180 steps more.
//   CCD acts only on a dynamic body against a fixed one (wgsl-ccd.ts), so on the boxes against the floor here:
//     pad   a box that began the step above minSpeed and has a contact with the floor after it. Such a pair is padded:
//           no static-friction anchors, and a closed contact's λ is not warm-started in the next step (STE-3732,
//           the impact bit; readContactList strips the bit, so this is the proxy for it);
//     turn  the turn check's gate open (turn × bounding radius above minSpeed × dt), and `pushed` when it moved the
//           box (position − step-start position − velocity × dt above 10 µm).
//   Arms, stepped side by side: `ccd: false`; the default (4.8 m/s); `ccd: { minSpeed: 1000 }` (CCD compiled, nothing
//   fast enough); `{ minSpeed: 2.4 }`; `{ minSpeed: 9.6 }`.
//   Per arm: the sum of the one-step rises of the energy (boxes and sphere, kinetic plus m g y) from the sphere's
//   first contact, the largest rise, the sphere's highest point after its lowest, the fastest box, and the counts of
//   box-steps with pad, an open turn gate, a push. The first step where the default's bodies differ from
//   `ccd: false`'s, and the boxes with a CCD path that step. Each step where either of those two arms rises by more
//   than 0.5%: both arms' rise, the sphere's part, and the default's boxes with pad or a push among those touching
//   the sphere. Then the sums again for the sphere moved 1..6 µm along x, `ccd: false`, the default and 2.4 m/s.
//   Predictions (stated before the first run, 2026-12-06):
//     P1 `minSpeed: 1000` is `ccd: false` bit for bit at every step: the compiled CCD text alone changes nothing.
//     P2 the default is `ccd: false` bit for bit until a box first has a CCD path (pad or an open gate), and differs
//        from the step after at the latest.
//     P3 (a guess, from 5 of the pile's 6 default sums lying above the old default's median) CCD adds energy here:
//        the default's sum of rises is above `ccd: false`'s in at least 5 of the 7 runs (unmoved and 6 nudged), and
//        2.4 m/s is above the default in at least 4 of 7. If the sums interleave, this case shows no added energy.
//     P4 the mechanism, if P3 holds: a box squeezed out from under the sphere fast has its floor contact's λ dropped
//        each step, so the sphere sinks further and is pushed back harder. Then in the default at least 80% of the
//        steps where the sphere gains over 0.1 J have a box touching the sphere with pad, and the sphere's lowest
//        point is lower than under `ccd: false`.
//
// strike: follows `press`, which answered less than asked: no box passed 1.13 m/s, no CCD path was ever active, and all
//   five arms were bit for bit the same. It did show the rises are the solver's own: 176 J of them with CCD doing
//   nothing, 147 J to the sphere in three steps as the boxes under it push it back out. So a case where the boxes do
//   get fast against fixed bodies: the same floor, a fixed wall (inner face x = 3 m), 30 boxes (3 deep, 5 wide, 2
//   high) against it, left 60 steps; then the sphere on the floor moving at the boxes at 4.5 m/s (under 4.8). 180
//   steps more. Arms: `ccd: false`, the default (4.8 m/s), minSpeed 2.4 and 1.2.
//   (1) The sum of the rises per arm, the unmoved run and the sphere moved 1..6 µm along z.
//   (2) CCD's own part, one step at a time: for each arm with CCD and each step k of its unmoved run where a box has a
//       CCD path (pad or an open turn gate), the same run with CCD off for step k only (checked: the same bodies bit
//       for bit after step k − 1). The energy change over step k with CCD, less without: its sum over those steps, how
//       many are higher and lower, and the sum split by path (steps with a push; other steps with pad; gate only).
//   Predictions (stated before the first run, 2026-12-06):
//     T1 the case exercises CCD: a box passes 4.8 m/s and the default has box-steps with pad. (If not, the 2.4 and
//        1.2 arms carry the answer.)
//     T2 (my guess changed by `press`) the rises are the solver's, not CCD's: the medians of the sums do not rise
//        step by step as the threshold falls (off, 4.8, 2.4, 1.2), and the default's median is within 30% of
//        `ccd: false`'s.
//   Corrected 2026-12-06 after the first run (T1 missed: the fastest box was 3.93 m/s; and the default differed from
//   `ccd: false`, 146.7 J against 146.2 J, with no box on a CCD path): `pad` as first written tested |v| alone and
//   boxes alone. The solver's test (ccdMoverTo) is |v| above minSpeed, or |v| + |ω|·r above it for a spinning body,
//   and it applies to the sphere too: a sphere rolling at 2.4 m/s has |v| + |ω|·r = 4.8. `pad` now uses that test on
//   every dynamic body, the sphere included (in `press` as well), and the one-step part covers the sphere's steps.
//   The predictions stand as written; this run's figures replace the first run's.
//     T3 one step at a time, CCD's part is small and of no fixed sign: in each arm its sum is under 10% of that run's
//        sum of rises in size, and neither "higher" nor "lower" has over 80% of the steps that differ.
//
// ragdolls: tests-gpu/hinges-scene.gpu.test.ts:85. 200 ragdolls (2,200 bodies) dropped on stairs, World defaults, 30 s;
//   the test bounds the largest share of bodies faster than 0.1 (m/s or rad/s, the larger) at its reads in the last
//   second at 2%: 1.77% under the old default, 3.77% under the new. Built, stepped and read as the test does.
//   (1) The share per arm, the unmoved run and 5 runs with the first ragdoll's first body moved k µm along x (k = 1..5).
//   (2) The default again with every body read after every step: body-steps on a CCD path (pad: the solver's sweep
//       test at the step's start, |v| or |v| + |ω|·r above minSpeed, any contact or none; an open turn gate; a push),
//       per 5 s and in the last second, and how many bodies are still on a path in the last second.
//   (3) The default with `world.ccd = null` from step 1741 (the last second without CCD), and `ccd: false` with
//       `world.ccd = true` from step 1741: the share each ends with.
//   Predictions (stated before the first run, 2026-12-06):
//     R1 the unmoved runs reproduce 1.77% and 3.77%.
//     R2 CCD paths are busy in the fall (over 1,000 body-steps in the first 5 s) and idle at the end: no push and
//        under 20 body-steps with pad or an open gate in the last second.
//     R3 so the last second is not where the difference is made: the default with CCD off for the last second stays
//        above 2%, and `ccd: false` with CCD on for it stays below.
//     R4 the two arms' ranges over the 6 runs overlap, and `ccd: false` is above 2% in at least 1 of its 6 (the old
//        default's 1.77% was close to the bound). If the default's lowest is above `ccd: false`'s highest, the
//        default leaves more ragdolls unsettled and that is its cost here, not chance.
//
// pile-steps: `strike` back in the pile. One step at a time CCD's own part there was a loss (−8.1 J and −8.9 J over the
//   steps it acted, lower in 20 of 22 and 21 of 29 steps that differed; T3's "no fixed sign" missed, in CCD's favour),
//   and with the default threshold nearly nothing. The pile's sums (5 of 6 default runs above the old default's
//   median) are still unexplained, so the same measurement on the pile itself: the default's showcase-scale run, and
//   for each step k from 182 to 300 the same run with CCD off for step k only (checked: the same bodies bit for bit
//   after step k − 1). The energy change of the pile and ball over step k with CCD, less without.
//   Predictions (stated before the first run, 2026-12-06):
//     Q1 the sum over the 119 steps is below +16 J (10% of that run's 160.3 J of rises); my guess is that it is
//        negative, as in `strike`.
//     Q2 in no single step does CCD add more than 5 J.
//     Q3 at step 254 (the run's largest rise, 42.2 J, the ball's) the difference is under 1 J either way: that rise
//        is the solver's, with or without CCD.
//
// ragdolls2: follows `ragdolls`, where R4 missed: the two settings do not overlap (1.73-1.86% against 3.77-4.55% over
//   6 runs each), so this one is not chance. CCD's paths act only in the fall (7,664 body-steps with pad, 383 open
//   gates and 4 pushes in the first 5 s; 1 body-step after) and turning CCD off for the last second changes nothing
//   (3.77%): the fall with CCD leaves the ragdolls lying in a way that keeps about twice as many parts moving.
//   (1) When the difference is made: CCD on for the first 300 steps (5 s) only, and off for them then on.
//   (2) Whether it lasts: both settings run on to 60 s, the share in the last second of 30 s and of 60 s.
//   (3) What differs at 30 s, per setting: the moving parts (faster than 0.1) by kind (pelvis, torso, head, upper
//       arm, forearm, thigh, shin); the ragdolls with a moving part; ragdolls whose pelvis is on the floor (within
//       0.5 m of it) or on the steps; the moving parts that touch a step, the floor, or neither; and how many parts
//       touch a step at all.
//   Predictions (stated before the first run, 2026-12-06):
//     R5 the first 5 s decide it: CCD on for them only ends above 3%, CCD off for them then on ends below 2%.
//     R6 (a guess) the default leaves more ragdolls on the steps: at least 15 more pelvises on the steps than under
//        `ccd: false`, and in both settings at least 80% of the moving parts belong to ragdolls on the steps.
//     R7 it lasts: at 60 s the default is still above 2% and above `ccd: false`.
//
// ragdolls3: `ragdolls2` found R5 and R7 held (the first 5 s decide it: 3.77% and 1.77% whichever setting runs after;
//   at 60 s still 3.23% against 1.27%) and R6 missed (166 and 165 pelvises on the steps: not where they lie). At 30 s
//   the default has 44 moving parts in 14 ragdolls, `ccd: false` 16 in 6. That shows a weakness in `ragdolls`' 6 runs:
//   moving one ragdoll by a micrometre leaves the other 199 (which mostly never touch it) as they were, so those
//   runs are nearly one sample, and 14 against 6 ragdolls of 200 is not far outside chance. So every ragdoll
//   perturbed at once: gravity's y scaled by 1 + k × 1e-6, k = 1..6, each setting.
//   Prediction (stated before the first run, 2026-12-06):
//     R8 (unsure) the difference survives: the default's share is above `ccd: false`'s in at least 5 of the 6 pairs,
//        and over the 6 runs it has at least 1.5 times the ragdolls with a moving part. If the shares interleave,
//        the test's 1.77% and 3.77% were two draws of one distribution.
//
// ragdolls4: `ragdolls3` found R8 missed: with every ragdoll perturbed the two settings interleave, `ccd: false`
//   1.64, 2.77, 2.27, 2.23, 4.32, 2.91% and the default 2.68, 1.32, 2.64, 2.18, 2.18, 1.59% (65 and 73 ragdolls with
//   a moving part over the 6 runs). The test's 1.77% and 3.77% are two draws, and the old default is over the 2%
//   bound in 5 of its 6. The lead's question of 2026-12-06 was what CCD does in the fall that leaves twice as many
//   parts moving; there is no "twice" to explain, but which path acts and how the ragdolls end is still answered:
//   (1) The default's first 5 s read every step: body-steps passing the sweep test by kind of part, split by whether
//       the part has a contact with a step or the floor after that step (a padded pair that met) or none (in the
//       air: the test passes and nothing is padded); open turn gates by kind; each push (part, step, distance).
//       CCD pads no pair of two dynamic bodies (wgsl-ccd.ts), so limb against limb is never CCD's.
//   (2) How they end, the 6 perturbed runs of each setting again: of the moving parts at 30 s, the share touching
//       neither a step nor the floor (hanging), and the share with one of their limited hinges within 0.02 rad of
//       a limit or past it; the same hinge share over all parts, for scale.
//   Predictions (stated before the first run, 2026-12-06):
//     R9  at least 70% of the body-steps passing the sweep test are limbs' (arms, forearms, thighs, shins), and at
//         least half of all of them have no contact with the stairs in that step.
//     R10 the two settings end alike: the hanging share of the moving parts within 15 points of each other, and
//         the at-a-limit share within 15 points.
//
// elbow: trace (e), tests-gpu/hinge-limit-floor.gpu.test.ts:55. Run 2 of the ragdolls on stairs, storage sized so no
//   step is held: under the old default ragdoll 131's left forearm lands on a stair near step 36 with its upper arm
//   free, the torso hangs from the elbow's limit row and the elbow opens 66.3° past its limit; the test asserts that
//   defect ("When a default closes it, invert this"). Under the new default the elbow is 6.5° past (0.113 rad) and
//   the assertion fails. CCD does not touch joint rows, so is the defect closed, or did run 2 just stop staging it?
//   Built, stepped and stored as the test does.
//   (1) Each setting, runs k = 0..6 (the test's perturbed gravity; k = 2 is the test's), every hinge read after
//       every step of the first 60: the worst angle past a limit and whose it is, and how many hinges go more than
//       30° and more than 10° past. The test's own figure (the elbow, read every 10th step) for k = 2.
//   (2) Run 2, ragdoll 131, steps 28-46, each setting: the left forearm's speed, whether it passes the sweep test,
//       whether it and its upper arm touch a stair, any turn-check push, and the elbow's angle past its limit.
//   (3) Run 2, the default with CCD off for steps 28-46 only, and `ccd: false` with CCD on for them only: the elbow.
//   Predictions (stated before the first run, 2026-12-06):
//     H1 run 2 reproduces 66.3° under `ccd: false` and 6.5° under the default (the test's reads).
//     H2 not closed: over the 7 runs the default still has a hinge more than 30° past its limit in at least 2 runs,
//        and its count of hinges past 30° over the 7 runs is at least half of `ccd: false`'s.
//     H3 in run 2 the default's forearm is on a CCD path in steps 28-46 (passes the sweep test with a stair contact
//        in at least one step, or is pushed by the turn check), which `ccd: false`'s cannot be.
//     H4 (a guess) the staging is CCD's to undo in those steps: the default with CCD off for steps 28-46 opens the
//        elbow more than 30° again, and `ccd: false` with CCD on for them keeps it under 30°.
//
// elbow2: `elbow` found H1 held with two corrections to this header (the default's figure is 0.1°, not 6.5°: the
//   test's message is in degrees; and the part's "at the test's reads" column printed the running worst, so read
//   66.3° off the step-40 row), H2 missed (no hinge past 30° under the default in any of the 7 runs; 3 of 7 under
//   `ccd: false`, and the 7 runs are only two trajectories in 60 steps, odd k and even k), H3 missed (the forearm
//   never passes the sweep test, touches no stair and is not pushed in steps 28-46; it slows from 4.15 to 2.46 m/s
//   at step 35 with nothing touching it), H4 half missed (CCD off for steps 28-46 gives 9.2°; on for them 0.1°).
//   So something else in ragdoll 131 is caught by CCD around step 34 and the forearm never reaches the stair.
//   (1) Run 2, steps 30-40, each setting, every part of ragdoll 131: speed, the sweep test, a stair contact, a push.
//   (2) Whether the default still opens a hinge 30° past a limit anywhere: each setting, k = 0..6, every hinge read
//       after every step of the first 300 (5 s, the whole fall).
//   Predictions (stated before the first run, 2026-12-06):
//     H5 under the default a part of ragdoll 131 other than the left forearm passes the sweep test and touches a
//        stair in steps 32-35, at least one step before that part touches under `ccd: false`.
//     H6 the limit row is as weak as it was: over 300 steps the default opens a hinge more than 30° past its limit
//        in at least 2 of the 7 runs. If it does in none while `ccd: false` does in several, the default does not
//        close the defect but does keep it from being staged, and that is the finding.

import { buildRagdollStairs, WORLD as HINGE_WORLD } from '../examples/hinges-scene.ts';
import { buildScale, COUNTS, scaleLayout, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { B_ANGVEL, B_INITIAL_POS, B_INITIAL_ROT, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type Body, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const f = (v: number, d = 3) => v.toFixed(d);
const v3 = (b: Float32Array, o: number) => [b[o], b[o + 1], b[o + 2]];
const len = (v: number[]) => Math.hypot(...v);

// ---- scale ------------------------------------------------------------------------------------------------------------

const SETTLE = 180, AFTER = 120, AWAIT = 10;

interface ScaleRun {
  reach: number;
  farthest: { slot: number; k: number; position: number[] };
  past: { slot: number; position: number[] }[];
  last: Float32Array;
  log: string[];
  energyRise: { step: number; rise: number; of: number };
}

async function scaleRun(extra: Partial<WorldOptions>, every: boolean, nudge = 0, watch: number | null = null): Promise<ScaleRun> {
  const count = COUNTS.min;
  const layout = scaleLayout(count);
  const world = await World.create({ device: gpu, ...scaleOptions(layout), ...extra });
  try {
    const scene = buildScale(world, count);
    scene.fill();
    const fixed = new Set(scene.arena.map((b) => b.index));
    const aim: Vec3 = [0, layout.latticeHeight * 0.25, 0];
    const dt = world.dt, minSpeed = world.ccd?.minSpeed ?? Infinity, margin = world.solver.params.contactMargin;
    const g = Math.hypot(...world.gravity);
    const log: string[] = [];
    let previous: Float32Array | null = null;
    let energyBefore = NaN, touched = false, passedAt = 0;
    const energyRise = { step: 0, rise: 0, of: 0 };
    let ball: Body | null = null;
    const energy = (b: Float32Array) => {
      let e = 0;
      for (const body of [...scene.pile, ...(ball ? [ball] : [])]) {
        const o = body.index * BODY_FLOATS, m = b[o + B_SIZE + 3];
        const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]];
        const w = v3(b, o + B_ANGVEL);
        // ω in the body's frame: rotate by the conjugate
        const t = [2 * (-q[1] * w[2] + q[2] * w[1]), 2 * (-q[2] * w[0] + q[0] * w[2]), 2 * (-q[0] * w[1] + q[1] * w[0])];
        const wb = [w[0] + q[3] * t[0] + (-q[1] * t[2] + q[2] * t[1]), w[1] + q[3] * t[1] + (-q[2] * t[0] + q[0] * t[2]), w[2] + q[3] * t[2] + (-q[0] * t[1] + q[1] * t[0])];
        e += 0.5 * m * len(v3(b, o + B_VEL)) ** 2 + 0.5 * (b[o + B_MOMENT] * wb[0] ** 2 + b[o + B_MOMENT + 1] * wb[1] ** 2 + b[o + B_MOMENT + 2] * wb[2] ** 2) + m * g * b[o + B_POS + 1];
      }
      return e;
    };
    for (let step = 1; step <= SETTLE + AFTER; step++) {
      if (step === SETTLE + 1) ball = scene.fire([nudge, layout.wallHeight + 6, layout.half * 0.7], aim);
      world.step();
      if (step % AWAIT === 0) await gpu.queue.onSubmittedWorkDone();
      if (!every || step <= SETTLE) continue;
      const b = await world.solver.readBodies();
      // Energy: from the ball's first contact (its speed changes by more than gravity's g·dt)
      const e = energy(b);
      if (previous && ball) {
        const o = ball.index * BODY_FLOATS;
        if (!touched && Math.abs(len(v3(b, o + B_VEL)) - len(v3(previous, o + B_VEL))) > 2 * g * dt) touched = true;
        else if (touched && e - energyBefore > energyRise.rise) Object.assign(energyRise, { step, rise: e - energyBefore, of: energyBefore });
      }
      energyBefore = e;
      if (watch !== null) {
        const o = watch * BODY_FLOATS;
        const pos = v3(b, o + B_POS), vel = v3(b, o + B_VEL), start = v3(b, o + B_INITIAL_POS);
        const reach = Math.max(Math.abs(pos[0]), Math.abs(pos[2]));
        const before = previous ? len(v3(previous, o + B_VEL)) : 0;
        const pushed = len(pos.map((p, a) => p - start[a] - vel[a] * dt));
        const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]], p0 = [b[o + B_INITIAL_ROT], b[o + B_INITIAL_ROT + 1], b[o + B_INITIAL_ROT + 2], b[o + B_INITIAL_ROT + 3]];
        const turn = 2 * Math.acos(Math.min(Math.abs(q[3] * p0[3] + q[0] * p0[0] + q[1] * p0[1] + q[2] * p0[2]), 1));
        const gate = turn * b[o + B_MOMENT + 3] > minSpeed * dt;
        const walls = (await world.solver.readContactList()).filter((c) => (c.a === watch && fixed.has(c.b)) || (c.b === watch && fixed.has(c.a)));
        const radius = b[o + B_MOMENT + 3];
        // Speculative: a contact with a fixed box while the body's bounding sphere is clear of that box by 2 margins
        const speculative = walls.filter((c) => {
          const other = c.a === watch ? c.b : c.a, oo = other * BODY_FLOATS;
          const d = [0, 1, 2].map((a) => Math.max(Math.abs(pos[a] - b[oo + B_POS + a]) - b[oo + B_SIZE + a] / 2, 0));
          return len(d) - radius > 2 * margin;
        }).length;
        if (!passedAt && reach > layout.half) passedAt = step;
        log.push(`  step ${step}: pos (${pos.map((p) => f(p)).join(', ')}), reach ${f(reach)}, |v| ${f(len(vel), 2)} (start ${f(before, 2)}${before > minSpeed ? ', sweeping' : ''}), |ω| ${f(len(v3(b, o + B_ANGVEL)), 1)}, gate ${gate ? 'yes' : 'no'}, pushed ${pushed > 1e-5 ? `${(pushed * 1000).toFixed(2)} mm` : 'no'}, fixed contacts ${walls.length} (speculative ${speculative})${passedAt === step ? '  <-- first past the wall face' : ''}`);
      }
      previous = b;
    }
    await gpu.queue.onSubmittedWorkDone();
    const last = await world.solver.readBodies();
    if (world.error) throw world.error;
    let farthest = { slot: -1, k: -1, position: [0, 0, 0] }, reach = 0;
    const past: ScaleRun['past'] = [];
    scene.pile.forEach((body, k) => {
      const position = v3(last, body.index * BODY_FLOATS + B_POS);
      const r = Math.max(Math.abs(position[0]), Math.abs(position[2]));
      if (r > reach) { reach = r; farthest = { slot: body.index, k, position }; }
      if (r > layout.half) past.push({ slot: body.index, position });
    });
    return { reach, farthest, past, last, log, energyRise };
  } finally {
    world.destroy();
  }
}

async function scale() {
  const layout = scaleLayout(COUNTS.min);
  console.log(`\n== scale: 1,000 bodies, arena half-width ${layout.half} m, walls ${layout.wallHeight} m high and 2 m thick, ball fired at step ${SETTLE + 1}, ${SETTLE + AFTER} steps`);
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}], ['ccd: true, ccdTurnCompounds: false', { ccd: true, ccdTurnCompounds: false }]];
  const first: Record<string, ScaleRun> = {};
  const where = (p: number[]) => `(${p.map((v) => f(v)).join(', ')})`;
  for (const [name, extra] of arms) {
    const r = first[name] = await scaleRun(extra, false);
    console.log(`${name}: farthest ${f(r.reach, 2)} m, slot ${r.farthest.slot} (pile body ${r.farthest.k}) at ${where(r.farthest.position)}; past ${layout.half} m: ${r.past.length}${r.past.length ? ` [${r.past.map((p) => `slot ${p.slot} ${where(p.position)}`).join('; ')}]` : ''}`);
  }
  const same = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  console.log(`S5: ccd: true with ccdTurnCompounds: false is ${same(first['the default'].last, first['ccd: true, ccdTurnCompounds: false'].last) ? 'bit for bit the default' : 'NOT the default bit for bit'}`);
  for (const [name, extra] of arms.slice(0, 2)) {
    const slot = first['the default'].farthest.slot;
    const r = await scaleRun(extra, true, 0, slot);
    const d = len(r.farthest.position.map((p, a) => p - first[name].farthest.position[a]));
    console.log(`\n${name}, read every step from ${SETTLE + 1}: farthest ${f(r.reach, 2)} m, slot ${r.farthest.slot}; ${r.farthest.slot === first[name].farthest.slot && d < 1e-6 ? 'the same end position as without the reads' : `DIFFERS from the run without the reads (slot ${first[name].farthest.slot}, ${(d * 1000).toFixed(3)} mm apart)`}`);
    console.log(`  largest one-step energy rise after the ball's first contact: ${f(r.energyRise.rise, 2)} J of ${f(r.energyRise.of, 1)} J at step ${r.energyRise.step} (${f((100 * r.energyRise.rise) / (r.energyRise.of || 1), 3)}%)`);
    console.log(`  slot ${slot} (the default's farthest body), each step:`);
    for (const line of r.log) console.log(line);
  }
  console.log('\nchaos: the ball\'s start moved k µm along x');
  for (const [name, extra] of arms.slice(0, 2)) {
    const rows: string[] = [];
    let runs = 0;
    for (let k = 1; k <= 8; k++) {
      const r = await scaleRun(extra, false, k * 1e-6);
      if (r.past.length) runs++;
      rows.push(`${f(r.reach, 2)}${r.past.length ? ` (${r.past.length} past, y ${r.past.map((p) => f(p.position[1], 2)).join(' ')})` : ''}`);
    }
    console.log(`${name}: farthest per run ${rows.join(', ')}; runs with a body past ${layout.half} m: ${runs} of 8`);
  }
}

// ---- kick -------------------------------------------------------------------------------------------------------------

async function kick() {
  const SLOT = 926, FROM = 237, TO = 242;
  const count = COUNTS.min, layout = scaleLayout(count);
  console.log(`\n== kick: the default's slot ${SLOT} at steps ${FROM}-${TO}, and CCD turned off before step 240 or 232`);
  for (const off of [0, 240, 232]) {
    const world = await World.create({ device: gpu, ...scaleOptions(layout) });
    try {
      const scene = buildScale(world, count);
      scene.fill();
      const fixed = new Set(scene.arena.map((b) => b.index));
      let ball: Body | null = null, previous: Float32Array | null = null;
      console.log(off ? `\nworld.ccd = null before step ${off}:` : '\nthe default throughout:');
      for (let step = 1; step <= SETTLE + AFTER; step++) {
        if (step === SETTLE + 1) ball = scene.fire([0, layout.wallHeight + 6, layout.half * 0.7], [0, layout.latticeHeight * 0.25, 0]);
        if (step === off) world.ccd = null;
        world.step();
        if (step % AWAIT === 0) await gpu.queue.onSubmittedWorkDone();
        if (step < FROM - 1 || step > TO) continue;
        const b = await world.solver.readBodies();
        if (previous) {
          const o = SLOT * BODY_FLOATS;
          console.log(`  step ${step}: pos (${v3(b, o + B_POS).map((p) => f(p)).join(', ')}), v (${v3(b, o + B_VEL).map((p) => f(p, 2)).join(', ')}) |v| ${f(len(v3(b, o + B_VEL)), 2)}, |ω| ${f(len(v3(b, o + B_ANGVEL)), 1)}`);
          if (!off) for (const c of await world.solver.readContactList()) {
            if (c.a !== SLOT && c.b !== SLOT) continue;
            const other = c.a === SLOT ? c.b : c.a, oo = other * BODY_FLOATS;
            const kind = fixed.has(other) ? 'arena' : other === ball?.index ? 'ball' : 'pile';
            console.log(`    with slot ${other} (${kind}, mass ${f(b[oo + B_SIZE + 3], 2)} kg, at (${v3(b, oo + B_POS).map((p) => f(p, 2)).join(', ')})): its |v| ${f(len(v3(previous, oo + B_VEL)), 2)} -> ${f(len(v3(b, oo + B_VEL)), 2)}, normal (${c.normal.map((p) => f(p, 2)).join(', ')}), lam (${c.lam.map((p) => f(p, 2)).join(', ')}), pen (${c.pen.map((p) => f(p, 4)).join(', ')})`);
          }
        }
        previous = b;
      }
      await world.read();
      const p = world.solver ? v3(await world.solver.readBodies(), SLOT * BODY_FLOATS + B_POS) : [0, 0, 0];
      console.log(`  ends at (${p.map((v) => f(v)).join(', ')}): ${Math.max(Math.abs(p[0]), Math.abs(p[2])) > layout.half ? 'past the wall face' : 'inside the arena'}`);
    } finally {
      world.destroy();
    }
  }
}

// ---- more -------------------------------------------------------------------------------------------------------------

async function more() {
  const count = COUNTS.min, layout = scaleLayout(count);
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}]];
  console.log(`\n== more: 40 nudged runs of each arm (9..48 µm), then the energy rises`);
  for (const [name, extra] of arms) {
    let runs = 0;
    const found: string[] = [];
    for (let k = 9; k <= 48; k++) {
      const r = await scaleRun(extra, false, k * 1e-6);
      if (r.past.length) runs++;
      for (const p of r.past) found.push(`${k} µm: slot ${p.slot} at (${p.position.map((v) => f(v, 2)).join(', ')}), ${p.position[1] > layout.wallHeight - 0.3 ? 'on or over the top' : 'INSIDE a wall'}`);
    }
    console.log(`${name}: runs with a body past ${layout.half} m: ${runs} of 40${found.length ? `\n  ${found.join('\n  ')}` : ''}`);
  }
  for (const [name, extra] of arms) console.log(`${name}: ${(await energyRun(extra, 0)).text}`);
}

/** One run read every step from the shot: the one-step rises of the pile's and ball's energy after the ball's first contact. */
async function energyRun(extra: Partial<WorldOptions>, nudge: number): Promise<{ sum: number; over: number; text: string }> {
  const count = COUNTS.min, layout = scaleLayout(count);
  {
    const world = await World.create({ device: gpu, ...scaleOptions(layout), ...extra });
    try {
      const scene = buildScale(world, count);
      scene.fill();
      const dt = world.dt, g = Math.hypot(...world.gravity), minSpeed = world.ccd?.minSpeed ?? Infinity;
      let ball: Body | null = null, previous: Float32Array | null = null, touched = false;
      const energyOf = (b: Float32Array, slot: number) => {
        const o = slot * BODY_FLOATS, m = b[o + B_SIZE + 3];
        const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]];
        const w = v3(b, o + B_ANGVEL);
        const t = [2 * (-q[1] * w[2] + q[2] * w[1]), 2 * (-q[2] * w[0] + q[0] * w[2]), 2 * (-q[0] * w[1] + q[1] * w[0])];
        const wb = [w[0] + q[3] * t[0] + (-q[1] * t[2] + q[2] * t[1]), w[1] + q[3] * t[1] + (-q[2] * t[0] + q[0] * t[2]), w[2] + q[3] * t[2] + (-q[0] * t[1] + q[1] * t[0])];
        return 0.5 * m * len(v3(b, o + B_VEL)) ** 2 + 0.5 * (b[o + B_MOMENT] * wb[0] ** 2 + b[o + B_MOMENT + 1] * wb[1] ** 2 + b[o + B_MOMENT + 2] * wb[2] ** 2) + m * g * b[o + B_POS + 1];
      };
      let sum = 0, over = 0, top = { step: 0, rise: 0, of: 0, text: '' };
      for (let step = 1; step <= SETTLE + AFTER; step++) {
        if (step === SETTLE + 1) ball = scene.fire([nudge, layout.wallHeight + 6, layout.half * 0.7], [0, layout.latticeHeight * 0.25, 0]);
        world.step();
        if (step % AWAIT === 0) await gpu.queue.onSubmittedWorkDone();
        if (step <= SETTLE || !ball) continue;
        const b = await world.solver.readBodies();
        if (previous) {
          const slots = [...scene.pile.map((p) => p.index), ball.index];
          const o = ball.index * BODY_FLOATS;
          if (!touched) touched = Math.abs(len(v3(b, o + B_VEL)) - len(v3(previous, o + B_VEL))) > 2 * g * dt;
          else {
            const gains = slots.map((slot) => ({ slot, gain: energyOf(b, slot) - energyOf(previous!, slot) }));
            const before = slots.reduce((e, slot) => e + energyOf(previous!, slot), 0);
            const rise = gains.reduce((e, x) => e + x.gain, 0);
            if (rise > 0) sum += rise;
            if (rise > 0.005 * before) over++;
            if (rise > top.rise) {
              const pileGains = gains.filter((x) => x.slot !== ball!.index).sort((x, y) => y.gain - x.gain).slice(0, 3);
              const speed = (buf: Float32Array, slot: number) => len(v3(buf, slot * BODY_FLOATS + B_VEL));
              top = { step, rise, of: before, text: `ball ${f(gains[gains.length - 1].gain, 2)} J (|v| ${f(speed(previous, ball.index), 2)} -> ${f(speed(b, ball.index), 2)}); pile bodies ${pileGains.map((x) => `slot ${x.slot} ${f(x.gain, 2)} J (|v| ${f(speed(previous!, x.slot), 2)} -> ${f(speed(b, x.slot), 2)}${speed(previous!, x.slot) > minSpeed ? ', sweeping' : ''})`).join(', ')}` };
            }
          }
        }
        previous = b;
      }
      return { sum, over, text: `one-step energy rises after the ball's first contact sum to ${f(sum, 1)} J; ${over} steps rise by more than 0.5%; the largest ${f(top.rise, 2)} J of ${f(top.of, 1)} J at step ${top.step}: ${top.text}` };
    } finally {
      world.destroy();
    }
  }
}

// ---- energy -----------------------------------------------------------------------------------------------------------

async function energy() {
  console.log('\n== energy: the sum of the one-step energy rises, 6 nudged runs of each arm (1..6 µm)');
  for (const [name, extra] of [['ccd: false', { ccd: false }], ['the default', {}]] as [string, Partial<WorldOptions>][]) {
    const sums: number[] = [], overs: number[] = [];
    for (let k = 1; k <= 6; k++) {
      const r = await energyRun(extra, k * 1e-6);
      sums.push(r.sum);
      overs.push(r.over);
    }
    console.log(`${name}: sums ${sums.map((v) => f(v, 1)).join(', ')} J; steps rising by more than 0.5%: ${overs.join(', ')}`);
  }
}

// ---- press ------------------------------------------------------------------------------------------------------------

const PRESS = { settle: 60, after: 180 };

interface PressStep { e: number; ball: number; ballY: number; ballSlot: number; pad: number[]; gate: number[]; pushed: number[]; touching: number[]; fastest: number; bodies: Float32Array }

/**
 * `strike` (the second scene) adds a fixed wall and fires the sphere along the floor at the boxes in front of it.
 * `offAt`: CCD is turned off for that one step and back on after it. `readFrom`: steps before it are not read (their
 * records are empty), to keep a rerun short.
 */
async function pressRun(extra: Partial<WorldOptions>, nudge: number, strike = false, offAt = 0, readFrom = 1): Promise<PressStep[]> {
  const world = await World.create({ device: gpu, maxBodies: 48, dt: 1 / 60, iterations: 4, ...extra });
  try {
    const floor = world.addBox({ size: [40, 2, 40], position: [0, -1, 0], fixed: true, friction: 0.5 })!;
    const fixed = new Set([floor.index]);
    const boxes: Body[] = [];
    if (strike) {
      fixed.add(world.addBox({ size: [1, 4, 8], position: [3.5, 2, 0], fixed: true, friction: 0.5 })!.index);
      for (let i = 0; i < 3; i++) for (let j = 0; j < 5; j++) for (let l = 0; l < 2; l++) boxes.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [2.7 - i * 0.55, 0.25 + l * 0.51, (j - 2) * 0.55], density: 1, friction: 0.5 })!);
    } else for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) boxes.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [(i - 2) * 0.55, 0.25, (j - 2) * 0.55], density: 1, friction: 0.5 })!);
    const saved = world.ccd;
    const dt = world.dt, g = Math.hypot(...world.gravity), minSpeed = world.ccd?.minSpeed ?? Infinity;
    const energyOf = (b: Float32Array, slot: number) => {
      const o = slot * BODY_FLOATS, m = b[o + B_SIZE + 3];
      const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]];
      const w = v3(b, o + B_ANGVEL);
      const t = [2 * (-q[1] * w[2] + q[2] * w[1]), 2 * (-q[2] * w[0] + q[0] * w[2]), 2 * (-q[0] * w[1] + q[1] * w[0])];
      const wb = [w[0] + q[3] * t[0] + (-q[1] * t[2] + q[2] * t[1]), w[1] + q[3] * t[1] + (-q[2] * t[0] + q[0] * t[2]), w[2] + q[3] * t[2] + (-q[0] * t[1] + q[1] * t[0])];
      return 0.5 * m * len(v3(b, o + B_VEL)) ** 2 + 0.5 * (b[o + B_MOMENT] * wb[0] ** 2 + b[o + B_MOMENT + 1] * wb[1] ** 2 + b[o + B_MOMENT + 2] * wb[2] ** 2) + m * g * b[o + B_POS + 1];
    };
    const out: PressStep[] = [];
    let ball: Body | null = null, previous: Float32Array | null = null;
    for (let step = 1; step <= PRESS.settle + PRESS.after; step++) {
      if (step === PRESS.settle + 1) ball = strike ? world.addSphere({ radius: 1, density: 20, position: [0, 1, 0.07 + nudge], velocity: [4.5, 0, 0], friction: 0.5 })! : world.addSphere({ radius: 1, density: 20, position: [0.13 + nudge, 1.7, 0.07], velocity: [0, -3, 0], friction: 0.5 })!;
      if (offAt && step === offAt) world.ccd = null;
      if (offAt && step === offAt + 1) world.ccd = saved;
      world.step();
      if (step < readFrom) { out.push({ e: 0, ball: 0, ballY: NaN, ballSlot: -1, pad: [], gate: [], pushed: [], touching: [], fastest: 0, bodies: new Float32Array(0) }); continue; }
      const b = await world.solver.readBodies();
      const contacts = await world.solver.readContactList();
      const onFloor = new Set<number>(), touching = new Set<number>();
      for (const c of contacts) {
        const [x, y] = [c.a, c.b];
        if (fixed.has(x)) onFloor.add(y);
        if (fixed.has(y)) onFloor.add(x);
        if (ball && x === ball.index) touching.add(y);
        if (ball && y === ball.index) touching.add(x);
      }
      const pad: number[] = [], gate: number[] = [], pushed: number[] = [];
      let fastest = 0;
      for (const box of [...boxes, ...(ball ? [ball] : [])]) {
        const o = box.index * BODY_FLOATS;
        const pos = v3(b, o + B_POS), vel = v3(b, o + B_VEL), start = v3(b, o + B_INITIAL_POS);
        if (box !== ball) fastest = Math.max(fastest, len(vel));
        // ccdMoverTo (wgsl-ccd.ts) at the step's start: |v| above minSpeed, or spinning with |v| + |ω|·r above it
        const speed = previous ? len(v3(previous, o + B_VEL)) : 0, spin = previous ? len(v3(previous, o + B_ANGVEL)) * previous[o + B_MOMENT + 3] : 0;
        if ((speed > minSpeed || (spin > 0 && speed + spin > minSpeed)) && onFloor.has(box.index)) pad.push(box.index);
        if (box === ball) continue;
        const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]], p0 = [b[o + B_INITIAL_ROT], b[o + B_INITIAL_ROT + 1], b[o + B_INITIAL_ROT + 2], b[o + B_INITIAL_ROT + 3]];
        const turn = 2 * Math.acos(Math.min(Math.abs(q[3] * p0[3] + q[0] * p0[0] + q[1] * p0[1] + q[2] * p0[2]), 1));
        if (turn * b[o + B_MOMENT + 3] > minSpeed * dt) gate.push(box.index);
        if (len(pos.map((v, a) => v - start[a] - vel[a] * dt)) > 1e-5) pushed.push(box.index);
      }
      const slots = [...boxes.map((x) => x.index), ...(ball ? [ball.index] : [])];
      out.push({ e: slots.reduce((e, slot) => e + energyOf(b, slot), 0), ball: ball ? energyOf(b, ball.index) : 0, ballY: ball ? b[ball.index * BODY_FLOATS + B_POS + 1] : NaN, ballSlot: ball ? ball.index : -1, pad, gate, pushed, touching: [...touching].filter((x) => !fixed.has(x)), fastest, bodies: b });
      previous = b;
    }
    if (world.error) throw world.error;
    return out;
  } finally {
    world.destroy();
  }
}

/** From the sphere's first contact: the sum of the one-step rises, and the largest. */
function pressRises(run: PressStep[]) {
  const from = run.findIndex((r, k) => k >= PRESS.settle && r.touching.length > 0);
  let sum = 0, top = 0, at = 0;
  for (let k = from + 1; k < run.length; k++) {
    const rise = run[k].e - run[k - 1].e;
    if (rise > 0) sum += rise;
    if (rise > top) { top = rise; at = k + 1; }
  }
  return { from: from + 1, sum, top, at };
}

async function press() {
  console.log(`\n== press: an 84 kg sphere at 3 m/s onto 25 boxes of 0.125 kg on a floor; ${PRESS.settle} steps, then ${PRESS.after}`);
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}], ['minSpeed 1000', { ccd: { minSpeed: 1000 } }], ['minSpeed 2.4', { ccd: { minSpeed: 2.4 } }], ['minSpeed 9.6', { ccd: { minSpeed: 9.6 } }]];
  const runs: Record<string, PressStep[]> = {};
  const same = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  for (const [name, extra] of arms) {
    const run = runs[name] = await pressRun(extra, 0);
    const r = pressRises(run);
    const after = run.slice(PRESS.settle);
    const low = after.reduce((k, x, i) => (x.ballY < after[k].ballY ? i : k), 0);
    const count = (pick: (x: PressStep) => number[]) => run.reduce((n, x) => n + pick(x).length, 0);
    console.log(`${name}: first contact at step ${r.from}; rises sum to ${f(r.sum, 2)} J, the largest ${f(r.top, 2)} J at step ${r.at} (energy ${f(run[r.at - 2].e, 1)} J before it); sphere lowest ${f(after[low].ballY, 4)} m at step ${PRESS.settle + low + 1}, highest after it ${f(Math.max(...after.slice(low).map((x) => x.ballY)), 4)} m, at the end ${f(run[run.length - 1].ballY, 4)} m; fastest box ${f(Math.max(...run.map((x) => x.fastest)), 2)} m/s; box-steps with pad ${count((x) => x.pad)}, gate ${count((x) => x.gate)}, pushed ${count((x) => x.pushed)}`);
  }
  const off = runs['ccd: false'], on = runs['the default'];
  const differs = (a: PressStep[], b: PressStep[]) => a.findIndex((x, k) => !same(x.bodies, b[k].bodies)) + 1;
  const d1000 = differs(off, runs['minSpeed 1000']);
  console.log(`P1: minSpeed 1000 ${d1000 ? `differs from ccd: false at step ${d1000}` : 'is ccd: false bit for bit at every step'}`);
  const first = differs(off, on);
  const path = on.findIndex((x) => x.pad.length + x.gate.length > 0) + 1;
  console.log(`P2: the default first differs from ccd: false at step ${first || 'none'}; a box first has a CCD path at step ${path || 'none'}${path ? ` (pad ${on[path - 1].pad.join(' ') || '-'}, gate ${on[path - 1].gate.join(' ') || '-'})` : ''}`);
  console.log('steps where ccd: false or the default rises by more than 0.5%:');
  let gains = 0, withPad = 0;
  for (let k = pressRises(on).from; k < on.length; k++) {
    const ballGain = on[k].ball - on[k - 1].ball;
    const padTouching = on[k].pad.filter((x) => on[k].touching.includes(x));
    if (ballGain > 0.1) { gains++; if (padTouching.length) withPad++; }
    const rise = [off, on].map((r) => r[k].e - r[k - 1].e);
    if (rise[0] > 0.005 * off[k - 1].e || rise[1] > 0.005 * on[k - 1].e) console.log(`  step ${k + 1}: ccd: false ${f(rise[0], 2)} J (sphere ${f(off[k].ball - off[k - 1].ball, 2)}), the default ${f(rise[1], 2)} J (sphere ${f(ballGain, 2)}); the default's boxes touching the sphere ${on[k].touching.length}, of them with pad ${padTouching.length}, pushed ${on[k].pushed.filter((x) => on[k].touching.includes(x)).length}; boxes with pad anywhere ${on[k].pad.length}`);
  }
  console.log(`P4: the default's steps where the sphere gains over 0.1 J: ${gains}; with a box touching it that has pad: ${withPad}`);
  console.log('sums of the rises (J), the sphere moved k µm along x, k = 1..6:');
  for (const [name, extra] of [arms[0], arms[1], arms[3]]) {
    const sums: string[] = [];
    for (let k = 1; k <= 6; k++) sums.push(f(pressRises(await pressRun(extra, k * 1e-6)).sum, 2));
    console.log(`  ${name}: ${sums.join(', ')}`);
  }
}

// ---- strike -----------------------------------------------------------------------------------------------------------

async function strike() {
  console.log(`\n== strike: the 84 kg sphere along the floor at 4.5 m/s into 30 boxes of 0.125 kg against a fixed wall; ${PRESS.settle} steps, then ${PRESS.after}`);
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default (4.8)', {}], ['minSpeed 2.4', { ccd: { minSpeed: 2.4 } }], ['minSpeed 1.2', { ccd: { minSpeed: 1.2 } }]];
  const count = (run: PressStep[], pick: (x: PressStep) => number[]) => run.reduce((n, x) => n + pick(x).length, 0);
  const reference: Record<string, PressStep[]> = {};
  for (const [name, extra] of arms) {
    const sums: number[] = [];
    let text = '';
    for (let k = 0; k <= 6; k++) {
      const run = await pressRun(extra, k * 1e-6, true);
      const r = pressRises(run);
      sums.push(r.sum);
      if (k === 0) {
        reference[name] = run;
        text = `unmoved: first contact at step ${r.from}, the largest rise ${f(r.top, 2)} J at step ${r.at}, fastest box ${f(Math.max(...run.map((x) => x.fastest)), 2)} m/s, body-steps with pad ${count(run, (x) => x.pad)} (the sphere's ${run.filter((x) => x.pad.includes(x.ballSlot)).length}), gate ${count(run, (x) => x.gate)}, pushed ${count(run, (x) => x.pushed)}`;
      }
    }
    const sorted = [...sums].sort((a, b) => a - b);
    console.log(`${name}: sums of the rises ${sums.map((v) => f(v, 2)).join(', ')} J (unmoved, then 1..6 µm along z); median ${f(sorted[3], 2)} J; ${text}`);
  }
  // One step at a time: the same run with CCD off for step k only, for each step k where a box has a CCD path
  for (const [name, extra] of arms.slice(1)) {
    const run = reference[name];
    const active = run.map((x, k) => (x.pad.length + x.gate.length > 0 ? k + 1 : 0)).filter((k) => k > 1);
    let sum = 0, up = 0, down = 0, same = 0, top = { d: 0, step: 0, text: '' };
    const byPath = { pad: 0, gate: 0, pushed: 0, sphere: 0 };
    for (const k of active) {
      const without = await pressRun(extra, 0, true, k, k - 1);
      const before = run[k - 2].bodies, wb = without[k - 2].bodies;
      if (!(before.length === wb.length && before.every((v, i) => Object.is(v, wb[i])))) throw new Error(`step ${k}: the rerun is not the run up to step ${k - 1}`);
      const d = (run[k - 1].e - run[k - 2].e) - (without[k - 1].e - without[k - 2].e);
      sum += d;
      if (d > 1e-6) up++; else if (d < -1e-6) down++; else same++;
      if (run[k - 1].pushed.length) byPath.pushed += d; else if (run[k - 1].pad.some((x) => x !== run[k - 1].ballSlot)) byPath.pad += d; else if (run[k - 1].pad.length) byPath.sphere += d; else byPath.gate += d;
      if (Math.abs(d) > Math.abs(top.d)) top = { d, step: k, text: `pad ${run[k - 1].pad.length}, gate ${run[k - 1].gate.length}, pushed ${run[k - 1].pushed.length}` };
    }
    console.log(`${name}, CCD off for one step, each of the ${active.length} steps where a body has a CCD path: that step's energy change with CCD less without sums to ${f(sum, 2)} J (the run's rises sum to ${f(pressRises(run).sum, 1)} J); with CCD higher in ${up} steps, lower in ${down}, equal in ${same}; by path: steps with a push ${f(byPath.pushed, 2)} J, other steps with a box's pad ${f(byPath.pad, 2)} J, steps with the sphere's pad only ${f(byPath.sphere, 2)} J, gate only ${f(byPath.gate, 2)} J; the largest ${f(top.d, 2)} J at step ${top.step} (${top.text})`);
  }
}

// ---- ragdolls ---------------------------------------------------------------------------------------------------------

async function ragdollRun(extra: Partial<WorldOptions>, nudge: number, switchAt = 0, every = false) {
  const world = await World.create({ device: gpu, maxBodies: HINGE_WORLD.maxBodies, ...extra });
  try {
    const scene = buildRagdollStairs(world);
    const bodies = scene.ragdolls.flatMap((d) => d.bodies);
    if (nudge) {
      const p = bodies[0].position;
      bodies[0].set({ position: [p[0] + nudge, p[1], p[2]] });
    }
    const steps = 30 * 60, dt = world.dt;
    let moving = 0, fastest = 0, previous: Float32Array | null = null;
    const windows = Array.from({ length: 7 }, () => ({ pad: 0, gate: 0, pushed: 0 }));
    const late = new Set<number>();
    for (let s = 1; s <= steps; s++) {
      if (switchAt && s === switchAt) world.ccd = world.ccd ? null : true;
      world.step();
      if (every) {
        const minSpeed = world.ccd?.minSpeed ?? Infinity;
        const b = await world.solver.readBodies();
        const w = windows[s > steps - 60 ? 6 : Math.min(Math.floor((s - 1) / 300), 5)];
        for (const body of bodies) {
          const o = body.index * BODY_FLOATS;
          const pos = v3(b, o + B_POS), vel = v3(b, o + B_VEL), start = v3(b, o + B_INITIAL_POS);
          const speed = previous ? len(v3(previous, o + B_VEL)) : 0, spin = previous ? len(v3(previous, o + B_ANGVEL)) * previous[o + B_MOMENT + 3] : 0;
          const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]], p0 = [b[o + B_INITIAL_ROT], b[o + B_INITIAL_ROT + 1], b[o + B_INITIAL_ROT + 2], b[o + B_INITIAL_ROT + 3]];
          const turn = 2 * Math.acos(Math.min(Math.abs(q[3] * p0[3] + q[0] * p0[0] + q[1] * p0[1] + q[2] * p0[2]), 1));
          const pad = speed > minSpeed || (spin > 0 && speed + spin > minSpeed), gate = turn * b[o + B_MOMENT + 3] > minSpeed * dt, pushed = len(pos.map((v, a) => v - start[a] - vel[a] * dt)) > 1e-5;
          if (pad) w.pad++;
          if (gate) w.gate++;
          if (pushed) w.pushed++;
          if (s > steps - 60 && (pad || gate || pushed)) late.add(body.index);
        }
        previous = b;
      }
      if (s % 10 === 0 || (s > steps - 60 && s % 6 === 0)) {
        await world.read();
        if (s > steps - 60) {
          const v = bodies.map((b) => Math.max(Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity))).sort((x, y) => y - x);
          fastest = Math.max(fastest, v[0]);
          moving = Math.max(moving, v.filter((x) => x > 0.1).length / bodies.length);
        }
      }
    }
    if (world.error) throw world.error;
    return { moving, fastest, windows, late: late.size };
  } finally {
    world.destroy();
  }
}

const PARTS = ['pelvis', 'torso', 'head', 'upper arm', 'upper arm', 'forearm', 'forearm', 'thigh', 'thigh', 'shin', 'shin'];

async function ragdollLong(extra: Partial<WorldOptions>, seconds: number, switchAt = 0) {
  const world = await World.create({ device: gpu, maxBodies: HINGE_WORLD.maxBodies, ...extra });
  try {
    const scene = buildRagdollStairs(world);
    const bodies = scene.ragdolls.flatMap((d) => d.bodies);
    const floor = scene.stairs[scene.stairs.length - 1], steps = new Set(scene.stairs.slice(0, -1).map((b) => b.index));
    const floorTop = floor.position[1] + 0.5;
    const speed = (b: Body) => Math.max(Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity));
    const shares: number[] = [];
    const figures = { moving: 0, hanging: 0, movingAtLimit: 0, allAtLimit: 0, parts: 0 };
    let moving = 0, text = '';
    for (let s = 1; s <= seconds * 60; s++) {
      if (switchAt && s === switchAt) world.ccd = world.ccd ? null : true;
      world.step();
      const last = s % 1800 > 1740 || s % 1800 === 0;
      if (s % 10 === 0 || (last && s % 6 === 0)) {
        await world.read();
        if (last) moving = Math.max(moving, bodies.filter((b) => speed(b) > 0.1).length / bodies.length);
      }
      if (s % 1800 === 0) { shares.push(moving); moving = 0; }
      if (s === 1800) {
        const onStep = new Set<number>(), onFloor = new Set<number>();
        for (const c of await world.solver.readContactList()) for (const [x, y] of [[c.a, c.b], [c.b, c.a]]) {
          if (steps.has(x)) onStep.add(y);
          if (x === floor.index) onFloor.add(y);
        }
        const kinds: Record<string, number> = {};
        let dolls = 0, pelvisFloor = 0, movingOnStepDolls = 0, total = 0, touchStep = 0, touchFloor = 0, touchNeither = 0;
        const atLimit = (b: Body, d: typeof scene.ragdolls[number]) => d.joints.some((j) => (j.a === b || j.b === b) && j.type === 'hinge' && j.limits && (j.angle < j.limits[0] + 0.02 || j.angle > j.limits[1] - 0.02));
        for (const d of scene.ragdolls) for (const b of d.bodies) if (atLimit(b, d)) figures.allAtLimit++;
        figures.parts = bodies.length;
        for (const d of scene.ragdolls) {
          const low = d.bodies[0].position[1] < floorTop + 0.5;
          if (low) pelvisFloor++;
          const m = d.bodies.map((b, k) => [b, k] as const).filter(([b]) => speed(b) > 0.1);
          if (m.length) dolls++;
          for (const [b, k] of m) {
            kinds[PARTS[k]] = (kinds[PARTS[k]] ?? 0) + 1;
            total++;
            if (!low) movingOnStepDolls++;
            if (onStep.has(b.index)) touchStep++; else if (onFloor.has(b.index)) touchFloor++; else touchNeither++;
            if (atLimit(b, d)) figures.movingAtLimit++;
          }
        }
        figures.moving = total;
        figures.hanging = touchNeither;
        text = `at 30 s: ${total} moving parts (${Object.entries(kinds).map(([k, n]) => `${k} ${n}`).join(', ')}) in ${dolls} ragdolls; pelvis on the floor ${pelvisFloor}, on the steps ${scene.ragdolls.length - pelvisFloor}; moving parts of ragdolls on the steps ${movingOnStepDolls}; moving parts touching a step ${touchStep}, the floor only ${touchFloor}, neither ${touchNeither}; parts touching a step ${bodies.filter((b) => onStep.has(b.index)).length}`;
      }
    }
    if (world.error) throw world.error;
    return { shares, text, figures };
  } finally {
    world.destroy();
  }
}

async function ragdolls2() {
  console.log('\n== ragdolls2: when the difference is made, whether it lasts, and what differs');
  const pct = (x: number) => `${f(100 * x, 2)}%`;
  console.log(`CCD on for the first 300 steps only: ${pct((await ragdollLong({}, 30, 301)).shares[0])}; off for them, then on: ${pct((await ragdollLong({ ccd: false }, 30, 301)).shares[0])}`);
  for (const [name, extra] of [['ccd: false', { ccd: false }], ['the default', {}]] as [string, Partial<WorldOptions>][]) {
    const r = await ragdollLong(extra, 60);
    console.log(`${name}: ${pct(r.shares[0])} at 30 s, ${pct(r.shares[1])} at 60 s; ${r.text}`);
  }
}

async function ragdolls4() {
  console.log('\n== ragdolls4: which CCD path acts in the fall, and how the ragdolls end');
  {
    const world = await World.create({ device: gpu, maxBodies: HINGE_WORLD.maxBodies });
    try {
      const scene = buildRagdollStairs(world);
      const fixed = new Set(scene.stairs.map((b) => b.index));
      const kind = new Map<number, string>();
      for (const d of scene.ragdolls) d.bodies.forEach((b, k) => kind.set(b.index, PARTS[k]));
      const dt = world.dt, minSpeed = world.ccd!.minSpeed;
      const met: Record<string, number> = {}, air: Record<string, number> = {}, gates: Record<string, number> = {};
      const pushes: string[] = [];
      let previous: Float32Array | null = null;
      for (let s = 1; s <= 300; s++) {
        world.step();
        const b = await world.solver.readBodies();
        const touching = new Set<number>();
        for (const c of await world.solver.readContactList()) {
          if (fixed.has(c.a)) touching.add(c.b);
          if (fixed.has(c.b)) touching.add(c.a);
        }
        for (const [slot, name] of kind) {
          const o = slot * BODY_FLOATS;
          const pos = v3(b, o + B_POS), vel = v3(b, o + B_VEL), start = v3(b, o + B_INITIAL_POS);
          const speed = previous ? len(v3(previous, o + B_VEL)) : 0, spin = previous ? len(v3(previous, o + B_ANGVEL)) * previous[o + B_MOMENT + 3] : 0;
          if (speed > minSpeed || (spin > 0 && speed + spin > minSpeed)) { const into = touching.has(slot) ? met : air; into[name] = (into[name] ?? 0) + 1; }
          const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]], p0 = [b[o + B_INITIAL_ROT], b[o + B_INITIAL_ROT + 1], b[o + B_INITIAL_ROT + 2], b[o + B_INITIAL_ROT + 3]];
          if (2 * Math.acos(Math.min(Math.abs(q[3] * p0[3] + q[0] * p0[0] + q[1] * p0[1] + q[2] * p0[2]), 1)) * b[o + B_MOMENT + 3] > minSpeed * dt) gates[name] = (gates[name] ?? 0) + 1;
          const moved = len(pos.map((v, a) => v - start[a] - vel[a] * dt));
          if (moved > 1e-5) pushes.push(`${name} at step ${s}, ${(moved * 1000).toFixed(1)} mm`);
        }
        previous = b;
      }
      const list = (r: Record<string, number>) => Object.entries(r).sort((x, y) => y[1] - x[1]).map(([k, n]) => `${k} ${n}`).join(', ') || 'none';
      const sum = (r: Record<string, number>) => Object.values(r).reduce((x, y) => x + y, 0);
      console.log(`the default's first 5 s: body-steps passing the sweep test ${sum(met) + sum(air)}: with a contact on the stairs after the step ${sum(met)} (${list(met)}); with none ${sum(air)} (${list(air)}); open turn gates ${sum(gates)} (${list(gates)}); pushes: ${pushes.join('; ') || 'none'}`);
    } finally {
      world.destroy();
    }
  }
  for (const [name, extra] of [['ccd: false', { ccd: false }], ['the default', {}]] as [string, Partial<WorldOptions>][]) {
    const t = { moving: 0, hanging: 0, movingAtLimit: 0, allAtLimit: 0, parts: 0 };
    for (let k = 1; k <= 6; k++) {
      const r = await ragdollLong({ ...extra, gravity: [0, -9.81 * (1 + k * 1e-6), 0] }, 30);
      for (const key of Object.keys(t) as (keyof typeof t)[]) t[key] += r.figures[key];
    }
    console.log(`${name}, 6 perturbed runs at 30 s: ${t.moving} moving parts; hanging (touching neither a step nor the floor) ${t.hanging} (${f((100 * t.hanging) / t.moving, 0)}%); with a hinge at a limit ${t.movingAtLimit} (${f((100 * t.movingAtLimit) / t.moving, 0)}%); all parts with a hinge at a limit ${t.allAtLimit} of ${t.parts} (${f((100 * t.allAtLimit) / t.parts, 0)}%)`);
  }
}

async function ragdolls3() {
  console.log('\n== ragdolls3: every ragdoll perturbed (gravity y × (1 + k × 1e-6), k = 1..6)');
  for (const [name, extra] of [['ccd: false', { ccd: false }], ['the default', {}]] as [string, Partial<WorldOptions>][]) {
    const rows: string[] = [];
    for (let k = 1; k <= 6; k++) {
      const r = await ragdollLong({ ...extra, gravity: [0, -9.81 * (1 + k * 1e-6), 0] }, 30);
      rows.push(`${f(100 * r.shares[0], 2)}% (${r.text.match(/(\d+) moving parts/)![1]} parts in ${r.text.match(/in (\d+) ragdolls/)![1]} ragdolls at 30 s)`);
    }
    console.log(`${name}: ${rows.join(', ')}`);
  }
}

async function ragdolls() {
  console.log('\n== ragdolls: 200 ragdolls on stairs, 30 s; the largest share of bodies faster than 0.1 at the reads of the last second (the bound: 2%)');
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}]];
  const pct = (x: number) => `${f(100 * x, 2)}%`;
  for (const [name, extra] of arms) {
    const shares: string[] = [];
    for (let k = 0; k <= 5; k++) {
      const r = await ragdollRun(extra, k * 1e-6);
      shares.push(`${pct(r.moving)} (fastest ${f(r.fastest, 1)})`);
    }
    console.log(`${name}: ${shares.join(', ')} (unmoved, then 1..5 µm)`);
  }
  const r = await ragdollRun({}, 0, 0, true);
  console.log(`the default read every step: share ${pct(r.moving)}; body-steps with pad / an open gate / a push: ${r.windows.slice(0, 6).map((w, k) => `${5 * k}-${5 * k + 5} s ${w.pad}/${w.gate}/${w.pushed}`).join(', ')}; the last second ${r.windows[6].pad}/${r.windows[6].gate}/${r.windows[6].pushed}, on ${r.late} bodies`);
  const offLate = await ragdollRun({}, 0, 1741), onLate = await ragdollRun({ ccd: false }, 0, 1741);
  console.log(`the default with CCD off from step 1741: ${pct(offLate.moving)}; ccd: false with CCD on from step 1741: ${pct(onLate.moving)}`);
}

// ---- pile-steps -------------------------------------------------------------------------------------------------------

/** Kinetic energy and m g y of body `slot`. */
function bodyEnergy(b: Float32Array, slot: number, g: number): number {
  const o = slot * BODY_FLOATS, m = b[o + B_SIZE + 3];
  const q = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]];
  const w = v3(b, o + B_ANGVEL);
  const t = [2 * (-q[1] * w[2] + q[2] * w[1]), 2 * (-q[2] * w[0] + q[0] * w[2]), 2 * (-q[0] * w[1] + q[1] * w[0])];
  const wb = [w[0] + q[3] * t[0] + (-q[1] * t[2] + q[2] * t[1]), w[1] + q[3] * t[1] + (-q[2] * t[0] + q[0] * t[2]), w[2] + q[3] * t[2] + (-q[0] * t[1] + q[1] * t[0])];
  return 0.5 * m * len(v3(b, o + B_VEL)) ** 2 + 0.5 * (b[o + B_MOMENT] * wb[0] ** 2 + b[o + B_MOMENT + 1] * wb[1] ** 2 + b[o + B_MOMENT + 2] * wb[2] ** 2) + m * g * b[o + B_POS + 1];
}

async function pileSteps() {
  const count = COUNTS.min, layout = scaleLayout(count);
  const END = SETTLE + AFTER;
  console.log(`\n== pile-steps: the default's showcase-scale run with CCD off for one step, each step from ${SETTLE + 2} to ${END}`);
  /** The run; bodies after each step from `readFrom` to `readTo`; CCD off for step `offAt` only. */
  const run = async (offAt: number, readFrom: number, readTo: number) => {
    const world = await World.create({ device: gpu, ...scaleOptions(layout) });
    try {
      const scene = buildScale(world, count);
      scene.fill();
      const saved = world.ccd, g = Math.hypot(...world.gravity);
      const reads = new Map<number, Float32Array>();
      let ball: Body | null = null;
      for (let step = 1; step <= readTo; step++) {
        if (step === SETTLE + 1) ball = scene.fire([0, layout.wallHeight + 6, layout.half * 0.7], [0, layout.latticeHeight * 0.25, 0]);
        if (step === offAt) world.ccd = null;
        if (offAt && step === offAt + 1) world.ccd = saved;
        world.step();
        if (step % AWAIT === 0) await gpu.queue.onSubmittedWorkDone();
        if (step >= readFrom) reads.set(step, await world.solver.readBodies());
      }
      const slots = [...scene.pile.map((p) => p.index), ball!.index];
      const minSpeed = saved?.minSpeed ?? Infinity;
      return { reads, energy: (b: Float32Array) => slots.reduce((e, slot) => e + bodyEnergy(b, slot, g), 0), ball: ball!.index, minSpeed, slots };
    } finally {
      world.destroy();
    }
  };
  const whole = await run(0, SETTLE + 1, END);
  const same = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  let sum = 0, up = 0, down = 0, equal = 0, added = 0, removed = 0;
  const rows: { k: number; d: number; rise: number }[] = [];
  for (let k = SETTLE + 2; k <= END; k++) {
    const without = await run(k, k - 1, k);
    if (!same(whole.reads.get(k - 1)!, without.reads.get(k - 1)!)) throw new Error(`step ${k}: the rerun is not the run up to step ${k - 1}`);
    const rise = whole.energy(whole.reads.get(k)!) - whole.energy(whole.reads.get(k - 1)!);
    const d = rise - (whole.energy(without.reads.get(k)!) - whole.energy(without.reads.get(k - 1)!));
    sum += d;
    if (d > 1e-3) { up++; added += d; } else if (d < -1e-3) { down++; removed += d; } else equal++;
    rows.push({ k, d, rise });
  }
  const sweeping = (k: number) => {
    const b = whole.reads.get(k - 1)!;
    return whole.slots.filter((slot) => { const o = slot * BODY_FLOATS, v = len(v3(b, o + B_VEL)), w = len(v3(b, o + B_ANGVEL)) * b[o + B_MOMENT + 3]; return v > whole.minSpeed || (w > 0 && v + w > whole.minSpeed); });
  };
  console.log(`over ${rows.length} steps, the step's energy change with CCD less without sums to ${f(sum, 2)} J: higher in ${up} steps (+${f(added, 2)} J), lower in ${down} (${f(removed, 2)} J), within 1 mJ in ${equal}`);
  for (const r of [...rows].sort((x, y) => Math.abs(y.d) - Math.abs(x.d)).slice(0, 8)) {
    const s = sweeping(r.k);
    console.log(`  step ${r.k}: ${r.d > 0 ? '+' : ''}${f(r.d, 2)} J (the step's change with CCD ${f(r.rise, 2)} J); bodies passing the sweep test at its start ${s.length}${s.includes(whole.ball) ? ', the ball among them' : ''}`);
  }
  console.log(`  the steps where CCD adds most: ${[...rows].sort((x, y) => y.d - x.d).slice(0, 5).map((r) => `step ${r.k} +${f(r.d, 2)} J`).join(', ')}`);
  const at = rows.find((r) => r.k === 254)!;
  console.log(`  step 254: ${f(at.d, 2)} J (the step's change with CCD ${f(at.rise, 2)} J); the ball ${sweeping(254).includes(whole.ball) ? 'passes' : 'does not pass'} the sweep test`);
}

async function elbow() {
  console.log('\n== elbow: the hinge-limit-floor run (ragdolls on stairs, 60 steps)');
  const { perturbedGravity } = await import('../tests-gpu/chaotic-counts.ts');
  const deg = (r: number) => f((r * 180) / Math.PI, 1);
  const RAGDOLL = 131, LEFT_ELBOW = 3, JOINTS = 10;
  /** `window`: CCD toggled (off if on, on if off) for steps 28-46 only. `rows`: ragdoll 131's steps 28-46. */
  const run = async (k: number, extra: Partial<WorldOptions>, window = false, rows = false) => {
    const world = await World.create({ device: gpu, maxBodies: HINGE_WORLD.maxBodies, gravity: perturbedGravity(k), storage: { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 12 } }, ...extra });
    try {
      const scene = buildRagdollStairs(world);
      const fixed = new Set(scene.stairs.map((b) => b.index));
      const joints = scene.ragdolls.flatMap((d) => d.joints);
      const past = joints.map(() => 0);
      let tenth = 0;
      const mine = scene.ragdolls[RAGDOLL], fore = mine.bodies[5].index, upper = mine.bodies[3].index, e = RAGDOLL * JOINTS + LEFT_ELBOW;
      const initial = world.ccd;
      const minSpeed = 0.08 / world.dt;
      const lines: string[] = [];
      let previous: Float32Array | null = null;
      for (let s = 1; s <= 60; s++) {
        if (window && s === 28) world.ccd = initial ? null : true;
        if (window && s === 47) world.ccd = initial;
        world.step();
        await world.read();
        joints.forEach((j, i) => {
          if (j.type === 'hinge' && j.limits) past[i] = Math.max(past[i], j.limits[0] - j.angle, j.angle - j.limits[1]);
        });
        if (s % 10 === 0) tenth = past[e];
        if (!rows || s < 27 || s > 46) continue;
        const b = await world.solver.readBodies();
        if (s >= 28 && previous) {
          const touching = new Set<number>();
          for (const c of await world.solver.readContactList()) {
            if (fixed.has(c.a)) touching.add(c.b);
            if (fixed.has(c.b)) touching.add(c.a);
          }
          const o = fore * BODY_FLOATS;
          const speed = len(v3(previous, o + B_VEL)), spin = len(v3(previous, o + B_ANGVEL)) * previous[o + B_MOMENT + 3];
          const moved = len(v3(b, o + B_POS).map((v, a) => v - b[o + B_INITIAL_POS + a] - b[o + B_VEL + a] * world.dt));
          const j = joints[e];
          const now = j.type === 'hinge' && j.limits ? Math.max(j.limits[0] - j.angle, j.angle - j.limits[1]) : 0;
          lines.push(`    step ${s}: forearm ${f(speed, 2)} m/s + ${f(spin, 2)} turn${speed > minSpeed || (spin > 0 && speed + spin > minSpeed) ? ' (passes)' : ''}; on a stair: forearm ${touching.has(fore) ? 'yes' : 'no'}, upper arm ${touching.has(upper) ? 'yes' : 'no'}${moved > 1e-5 ? `; pushed ${f(moved * 1000, 1)} mm` : ''}; elbow ${deg(now)}° past`);
        }
        previous = b;
      }
      const worst = past.indexOf(Math.max(...past));
      return { past, tenth, elbow: past[e], worst: `${deg(past[worst])}° (ragdoll ${Math.floor(worst / JOINTS)}, joint ${worst % JOINTS})`, over30: past.filter((x) => x > Math.PI / 6).length, over10: past.filter((x) => x > Math.PI / 18).length, overflowSteps: (await world.readContactStorage()).overflowSteps, lines };
    } finally {
      world.destroy();
    }
  };
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}]];
  for (const [name, extra] of arms) {
    console.log(`${name}, runs k = 0..6, every hinge after every step:`);
    for (let k = 0; k <= 6; k++) {
      const r = await run(k, extra);
      console.log(`  k = ${k}: worst ${r.worst}; ${r.over30} hinges past 30°, ${r.over10} past 10°; ragdoll 131's left elbow ${deg(r.elbow)}° (at the test's reads ${deg(r.tenth)}°); overflowSteps ${r.overflowSteps}`);
    }
  }
  for (const [name, extra] of arms) {
    const r = await run(2, extra, false, true);
    console.log(`${name}, run 2, ragdoll 131's left forearm:\n${r.lines.join('\n')}`);
  }
  const off = await run(2, {}, true), on = await run(2, { ccd: false }, true);
  console.log(`run 2, the default with CCD off for steps 28-46: elbow ${deg(off.elbow)}°, worst ${off.worst}, ${off.over30} past 30°; ccd: false with CCD on for them: elbow ${deg(on.elbow)}°, worst ${on.worst}, ${on.over30} past 30°`);
}

async function elbow2() {
  console.log('\n== elbow2: what CCD catches in ragdoll 131, and whether a hinge still opens 30° past its limit');
  const { perturbedGravity } = await import('../tests-gpu/chaotic-counts.ts');
  const make = (k: number, extra: Partial<WorldOptions>) => World.create({ device: gpu, maxBodies: HINGE_WORLD.maxBodies, gravity: perturbedGravity(k), storage: { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 12 } }, ...extra });
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', { ccd: false }], ['the default', {}]];
  for (const [name, extra] of arms) {
    const world = await make(2, extra);
    try {
      const scene = buildRagdollStairs(world);
      const fixed = new Set(scene.stairs.map((b) => b.index));
      const minSpeed = 0.08 / world.dt;
      const lines: string[] = [];
      let previous: Float32Array | null = null;
      for (let s = 1; s <= 40; s++) {
        world.step();
        if (s < 29) continue;
        const b = await world.solver.readBodies();
        if (previous) {
          const touching = new Set<number>();
          for (const c of await world.solver.readContactList()) {
            if (fixed.has(c.a)) touching.add(c.b);
            if (fixed.has(c.b)) touching.add(c.a);
          }
          const cells = scene.ragdolls[131].bodies.map((body, i) => {
            const o = body.index * BODY_FLOATS;
            const speed = len(v3(previous!, o + B_VEL)), spin = len(v3(previous!, o + B_ANGVEL)) * previous![o + B_MOMENT + 3];
            const moved = len(v3(b, o + B_POS).map((v, a) => v - b[o + B_INITIAL_POS + a] - b[o + B_VEL + a] * world.dt));
            const marks = `${speed > minSpeed || (spin > 0 && speed + spin > minSpeed) ? 'P' : ''}${touching.has(body.index) ? 'T' : ''}${moved > 1e-5 ? `X${f(moved * 1000, 1)}` : ''}`;
            return marks ? `${PARTS[i]}${i} ${f(speed, 1)} ${marks}` : '';
          }).filter(Boolean);
          lines.push(`    step ${s}: ${cells.join('; ') || 'none'}`);
        }
        previous = b;
      }
      console.log(`${name}, run 2, ragdoll 131's parts that pass the sweep test (P), touch a stair (T) or are pushed (X mm), with speed at the step's start:\n${lines.join('\n')}`);
    } finally {
      world.destroy();
    }
  }
  for (const [name, extra] of arms) {
    const rows: string[] = [];
    for (let k = 0; k <= 6; k++) {
      const world = await make(k, extra);
      try {
        const joints = buildRagdollStairs(world).ragdolls.flatMap((d) => d.joints);
        const past = joints.map(() => 0);
        for (let s = 1; s <= 300; s++) {
          world.step();
          await world.read();
          joints.forEach((j, i) => {
            if (j.type === 'hinge' && j.limits) past[i] = Math.max(past[i], j.limits[0] - j.angle, j.angle - j.limits[1]);
          });
        }
        rows.push(`k = ${k}: ${past.filter((x) => x > Math.PI / 6).length} past 30°, worst ${f((Math.max(...past) * 180) / Math.PI, 1)}°, overflowSteps ${(await world.readContactStorage()).overflowSteps}`);
      } finally {
        world.destroy();
      }
    }
    console.log(`${name}, 300 steps, hinges more than 30° past a limit: ${rows.join('; ')}`);
  }
}

if (want('elbow')) await elbow();
if (want('elbow2')) await elbow2();
if (want('scale')) await scale();
if (want('ragdolls')) await ragdolls();
if (want('ragdolls2')) await ragdolls2();
if (want('ragdolls3')) await ragdolls3();
if (want('ragdolls4')) await ragdolls4();
if (want('pile-steps')) await pileSteps();
if (want('press')) await press();
if (want('strike')) await strike();
if (want('more')) await more();
if (want('energy')) await energy();
if (want('kick')) await kick();
process.exit(0);
