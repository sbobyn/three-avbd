// STE-3760, deep landings between two moving bodies: how deep, how long, what it costs in energy, and how common.
// Headless Dawn on the M4 Max only: nothing here says anything about an M1 or a GTX 1080. `ccd` covers a moving body
// against FIXED geometry; two dynamic bodies meet discretely (docs/API.md "Which pairs"). docs/FINDINGS.md 2026-12-06
// "Why `stickByForce` throws" read the GPU Pyramid's bricks 130-180 mm inside the row below at 10 m/s.
//
//   node --experimental-transform-types --no-warnings scripts/dynamic-landings.ts [drop] [stack] [margin] [first] [scenes]
//
// Parts, definitions and predictions, each written before its run (the commit that adds it precedes the run). A miss
// is recorded below with its date, never reworded.
//
// The controlled case (World defaults: dt 1/60, 10 iterations, contact margin 0.01 m, sleep off, gravity 9.81, y up).
// A fixed floor (top y = 0). The target: a Pyramid brick B, 1 × 0.5 × 1 m lying flat (0.5 m thick), settled 60
// steps. Then the mover A, the same brick, is added over it, level, moving down at v with its underside g0 above
// B's top. g0 = (p + 0.5) / 8 × v·dt for the phases p = 0..7, so the first overlap is sampled evenly over the step.
// Readouts, from the bodies' poses read after every step (A over B, both level, so the overlap is geometric):
//   overlap   0.5 − (y_A − y_B) (m). At rest it is the margin, 10 mm.
//   first     the overlap at the end of the step before the first step that has an A-B contact: the depth already
//             made when the contact first exists.
//   max       the largest overlap over the 600 steps after A is added, and the step it is reached (from first).
//   recover   steps from the first contact step until the overlap is within 5 mm of the margin and stays there for
//             30 steps (600: not recovered in the run).
//   energy    A's and B's kinetic energy (linear; both stay level) at the start of the first contact step, and the
//             largest sum over steps 3-60 after it; A's largest upward speed over those steps (the rebound); B's
//             largest overlap with the floor (it is driven down).
//   floor     B's largest overlap with the fixed floor.
//
//   drop     closing speeds v = 1, 2, 5, 10, 15, 20, 30 m/s × mass ratios m_A / m_B = 0.1, 1, 10 (A's density; B's is
//            1) × 8 phases. And three controls at ratio 1: B fixed (a brick-sized fixed box), `ccd` off and
//            `ccd: true`; and B dynamic with `ccd: true` (the pair `ccd` does not cover).
//            Predicted:
//            P1 (95%). first is kinematic: over the 8 phases its largest is within v·dt / 8 + 3 mm of v·dt and its
//               mean within 15% of v·dt / 2 (+ the margin's share is nil: overlap counts from touching), at every
//               speed, ratio and control without ccd; the mass ratio does not change it by more than 2 mm.
//            P2 (60%). The first contact step does not stop the mover: at ratio 1 and v ≥ 5 m/s the largest overlap
//               (max, worst phase) is between 1.0 and 2.5 × v·dt, reached 1-3 steps after first. (Deep arrivals,
//               2026-12-05: a box at 17 m/s on a fixed floor at 1/30 went 0.26 → 0.70 → 0.92 m.)
//            P3 (60%). Ratio 10 (heavy on light) is deeper than ratio 1 by at least 30% of v·dt at 10 m/s, and B is
//               driven over 50 mm into the floor; ratio 0.1 is within 10% of v·dt of first.
//            P4 (70%). Recovery is α's 1% a step: at ratio 1 and 10 m/s the overlap is still over 15 mm 200 steps
//               after first contact for the worst phase (ln(150 / 5) / 0.01 ≈ 340 steps).
//            P5 (65%). No rebound: A's largest upward speed is under 0.5 m/s at every speed at ratio 1, and the
//               largest kinetic energy over steps 3-60 is under 5% of the incoming.
//            P6 (90%). Controls: fixed B without ccd reads first as dynamic B does (within 2 mm); fixed B with
//               `ccd: true` (v ≥ 5 m/s, over its 4.8 m/s) has max ≤ 15 mm; dynamic B with `ccd: true` reads max
//               within 20% of dynamic B without (ccd does not cover the pair).
//            At 30 m/s (0.5 m a step, the brick's thickness) A may pass through B: reported as "through" when A's
//            centre ends a step below B's.
//   stack    the same drop on a stack of 5 settled bricks (B is the top one), v = 2, 5, 10, 20, ratio 1 and 10,
//            8 phases. Also the largest overlap between any two neighbours in the stack and the largest horizontal
//            move of any stack brick over the run.
//            Predicted: P7 (60%) max within 20% of the single target's at ratio 1; (50%) at ratio 10 the stack is
//            deeper than the single target (five soft contacts in series), and no brick moves over 5 mm sideways.
//   margin   v = 2, 5, 10 m/s, ratio 1, 8 phases, solver.params.contactMargin 0.0025, 0.005, 0.01, 0.02, 0.05
//            (B settled at each; overlap read against that margin).
//            Predicted: P8 (85%) first is unchanged by the margin (within 2 mm, largest and mean), since contacts
//            are made on overlap and the margin enters C0 only; max less the margin changes by under 10% of v·dt
//            between 0.0025 and 0.05.
//   first    option (b)'s probes, v = 5 and 10 m/s, ratio 1 and 10, 8 phases, one change at a time: 20 and 40
//            iterations; dt 1/120 and 1/240 (substeps for all, the limit of option (c)); `frictionPenaltyReset`;
//            `stepStartArms`; `deepContacts` { alpha 0.9, depth 0.05, speed 1 } (2026-12-05's); `massPenalty` off
//            (a new contact's penalty then starts at PENALTY_MIN, not m / dt²); betaLin × 10 and × 100 (the ramp);
//            alpha 0.9 (recovery).
//            Predicted: P9 (90%) none of them but dt changes first (kinematic); dt 1/120 halves it and 1/240
//            quarters it (per step of the same closing speed). P10 (60%) max: 20 / 40 iterations bring the worst
//            phase's max to within 15% of v·dt of first (the contact stops the mover in its first step when
//            converged) where 10 leave more; `massPenalty` off is deeper than the default by over 20% of v·dt
//            (the default already starts the normal penalty high, so "start it higher" is spent); betaLin × 10
//            and × 100 change max by under 10% of v·dt at ratio 1 (the start, not the ramp, carries a brick);
//            `frictionPenaltyReset` and `stepStartArms` change nothing by more than 2 mm (a level plumb drop has
//            no tangential load and no lever-arm change). P11 (75%) recover: alpha 0.9 and deepContacts cut the
//            steps to recover by over 5×, and change max by under 5 mm.
//
// `drop` outcome (2026-12-06; load 4-10). P1: the largest first held everywhere (18.3, 34.0, 80.8, 159.0, 237.1, 315.2,
// 471.5 mm for v·dt 16.7 … 500) and the mass ratio and the fixed control change it by 0.0 mm; its mean clause MISSED at
// 1 and 2 m/s (11.1 and 19.4 mm against 8.3 and 16.7: the step's gravity share, 2.7 mm, which the prediction left
// out). P2 MISSED: the first contact step stops the mover. max equals first at ratio 1 (0.94-0.97 × v·dt for the worst
// phase at 5 m/s and over, reached before the first contact step): the depth is made in the contact-free step and
// then held, not added to. P3 MISSED: ratio 10 is 1.5 mm deeper at 10 m/s (160.5 against 159.0) and drives B 2.6 mm
// past rest into the floor; its ratio-0.1 clause held (equal). P4 held: 338 steps for the worst phase at 10 m/s
// (median 283); 263 at 5 m/s, 156 at 2 m/s. P5: the energy clause held (at most 0.2% of the incoming); the rebound
// clause MISSED at 20 and 30 m/s (0.63 and 1.27 m/s; under 0.5 up to 15 m/s). P6 held: fixed B without ccd reads as
// dynamic B; fixed B with `ccd: true` stops at 10.0-10.6 mm from 5 m/s up, recovered at once, no rebound; dynamic B
// with `ccd: true` reads as without. No brick passed through at 30 m/s.
// `stack` outcome (2026-12-06; load 20-27). P7 held: at ratio 1 the stack reads as the single target (159.0 mm at
// 10 m/s); at ratio 10 it is deeper (167.1 against 160.5 at 10 m/s, 329.6 at 20) and no brick moves 0.1 mm sideways.
// Not predicted: a heavy brick on the stack rebounds at 0.56-3.58 m/s with 3-7% of its energy, and the stack's own
// neighbours overlap up to 52 mm.
// `margin` outcome (2026-12-06). P8: first is unchanged to 0.1 mm at every margin (held). Its second clause MISSED as
// written (max less the margin moves by 57-94% of v·dt): it was badly posed, the raw max is what does not move
// (80.8-80.9 and 159.0 mm at 5 and 10 m/s at every margin; at 2 m/s it is first, 34.0, until the margin itself is
// larger, 50 mm).
// `first` outcome (2026-12-06; load 9-21). P9 held: only dt changes first (80.8 → 39.7 → 19.7 mm at 5 m/s; 159.0 →
// 78.8 → 39.2 at 10). P10: "20 / 40 iterations help where 10 leave more" MISSED, 10 leave nothing more at ratio 1 and
// 2.4 mm at ratio 10; "`massPenalty` off deeper by over 20% of v·dt" MISSED (0.1 mm at ratio 1, 6.2 mm, 7%, at ratio
// 10); betaLin × 10 and × 100 within 0.1 mm (held); `frictionPenaltyReset` and `stepStartArms` equal to the default
// to the digit (held). P11: alpha 0.9 recovers in 25-32 steps against 263-338 (held) with a rebound of 0.31-0.81 m/s;
// `deepContacts` 244-257 steps ("over 5×" MISSED), rebound 0.11-0.58 m/s; max unchanged by both (held).
//
// Added 2026-12-06 while `stack`, `margin` and `first` ran, before `scenes` ran (and before `drop`'s outcome was written
// up; its output had been read: first is kinematic and the first contact step holds it):
//   scenes   how common deep arrivals between two dynamic bodies are where it matters. Four scenes at their own
//            settings: the playground's GPU Pyramid (as scripts/stick-throws.ts builds it) and Box Pile (4k), 300
//            steps; the compounds page's pour of 2,000 (PAGE_OPTIONS, filled before the first step) and the ragdoll
//            pile page's 200 ragdolls, 600 steps. Every step: the contact list and the body records.
//            Definitions. A pair is two body slots with at least one contact point in a step's list. A LANDING is
//            a pair in step k's list that was in none of the lists of steps k−10..k−1, whose bodies' centres close
//            along the manifold normal at 1 m/s or more at the start of step k (|(v_a − v_b)·n|, the records read
//            after step k−1). Dynamic-dynamic: both masses over 0; dynamic-fixed otherwise. A contact point's
//            depth is −n·(x_a − x_b) for its two anchors (body frame, from the list) at a set of poses: at rest it
//            is the margin, 10 mm. FIRST: the largest depth among the landing's points at the poses read after
//            step k−1 (what was already made when the contact first exists). MAX: the largest depth of the pair's
//            points over steps k..k+10, each list at the poses read after its own step. Both are reported PAST
//            REST (less the 10 mm margin). Counts are per 1,000 landings: past rest by over 20, 50 and 100 mm.
//            Also: the closing speed's median, 95th percentile and largest; the share of landings whose FIRST
//            is at most closing speed × dt + 5 mm; and the control below.
//            Predicted:
//            S1 (80%). Control, the readout's own check: over the last 50 steps of each run the median depth of
//               the points of pairs at least 60 steps old is 8-12 mm in every scene. A scene that misses is
//               reported as not measured by this readout (compound and capsule anchors may not follow the boxes'
//               convention).
//            S2 (70%). Pyramid: at least 150 dynamic-dynamic landings; FIRST past rest over 50 mm in 400-700 per
//               1,000 and over 100 mm in 100-400 (bricks arrive at 2.6-10 m/s, a phase even over v·dt).
//            S3 (60%). Box Pile (4k): closing speed median 6-12 m/s; FIRST over 50 mm in over 500 per 1,000 and
//               over 100 mm in over 250.
//            S4 (50%). Compounds pour: closing speed median 2-5 m/s; FIRST over 50 mm in 50-300 per 1,000, over
//               100 mm in under 50.
//            S5 (50%). Ragdoll pile: closing speed median 1-4 m/s; FIRST over 20 mm in 100-400 per 1,000 and over
//               50 mm in under 100 (limbs are thin: past half a limb the normal turns over).
//            S6 (80%). In every scene at least 90% of dynamic-dynamic landings have FIRST at most closing speed
//               × dt + 5 mm (the controlled case's kinematic bound; a turning body can pass it).
//            S7 (70%). MAX over 100 mm past rest is at least as common as FIRST over 100 mm in the Pyramid and
//               the Box Pile, by at most 1.5× (piles load a held contact; the single drop's max equalled first).

//
// `scenes` outcome (2026-12-06; load 10-22). S1 MISSED on two scenes: the control medians are 12.13 mm (Pyramid) and
// 7.81 mm (Box Pile (4k)), outside 8-12 by 0.13 and 0.19 mm; compounds 9.52 and ragdolls 9.95 held. By the rule as
// written those two scenes are "not measured by this readout"; their figures are recorded beside that, for the lead
// to rule on (the convention the control was there to check, compound and capsule anchors, is the part that held).
// RULING (lead, 2026-12-06): the Pyramid's and the Box Pile's figures below are NOT MEASURED: "read, control out of
// bound". Not rerun. Likely why, not measured separately: the control assumed pairs 60 steps old are at rest; a
// Pyramid brick's depth takes 260-340 steps to recover (`drop`), and the Box Pile still tumbles at step 250-300. The
// output line now says so itself when the control is outside 8-12 mm.
// S2 held (240 landings; 546 and 125 per 1,000). S3 MISSED three times: closing speed median 2.92 m/s (a new pair
// in a tumbling pile is mostly a slow one), FIRST over 50 / 100 mm in 188 / 57 per 1,000. S4 held (4.06 m/s; 196; 4).
// S5: speed held (1.42 m/s), "over 50 mm under 100" held (0), "over 20 mm in 100-400" MISSED (44). S6 held (100, 96.7,
// 92.6, 100%). S7: Pyramid held (125 and 125); Box Pile MISSED (MAX over 100 mm in 130 per 1,000 against 57, 2.3×).
// A caveat of the split: a body asleep reads as fixed, so a World with sleep on counts a landing on a sleeper as
// dynamic-fixed (the sims here have no sleep).
//
// Added 2026-12-06, after `ccdDynamic` (opt-in beside `ccd`, src/avbd3d/gpu/wgsl-ccd-dynamic.ts) passed its tests'
// first run (tests-gpu/ccd-dynamic.gpu.test.ts: the level drop stops at 10.1-11.3 mm) and before any part below ran.
// "The option" is `ccdDynamic: true` with `ccd` at the speed named (`ccd: true` is 4.8 m/s at 1/60).
//   option-drop    the controlled case with the option at ccd 1 m/s: `drop`'s speeds 2-30 m/s × ratios 0.1, 1, 10;
//                  the stack of 5 at 5, 10, 20 m/s, ratios 1 and 10; margins 2.5 and 50 mm at 10 m/s.
//                  Predicted: O1 (80%) max at most 15 mm in every drop row up to 20 m/s, recovered in 0 steps;
//                  (60%) at 30 m/s too (the pad is the brick's thickness there). O2 (60%) rebound at most 0.5 m/s
//                  up to 10 m/s at every ratio (the tests read 0.71 at 20). O3 (55%) the stack at ratio 10: max at
//                  most 20 mm, the stack's neighbours at most 30 mm (52 mm without). O4 (70%) margins 2.5 and
//                  50 mm: max within 5 mm of the margin.
//   option-scenes  `scenes` again under: ccd 4.8 m/s alone; the option at 4.8 m/s; the option at 1 m/s. With a
//                  speculative contact a pair is in the list a step before it touches, so FIRST is negative and MAX
//                  (the 10 steps from the pair's first list) is the measure. Also the peak pairs wanted, peak
//                  manifolds and points and the most colours of any step, against `scenes`' default run again.
//                  Predicted: Q1 (65%) Pyramid, the option at 1 m/s: MAX over 20 mm in under 50 per 1,000 (875
//                  without) and none over 50 mm; at 4.8 m/s: over 50 mm in under 150 (525 without). ccd alone:
//                  within 10% of the default's counts. Q2 (55%) Box Pile, the option at 1 m/s: MAX over 50 mm in
//                  under 100 per 1,000 (310) and over 100 mm in under 40 (130). Q3 (85%) compounds: the option's
//                  dynamic-dynamic counts equal ccd alone's exactly (compound pairs are not covered; the run
//                  repeats). Q4 (60%) ragdolls, the option at 1 m/s: MAX over 20 mm in under 20 per 1,000 (70).
//                  Q5 (60%) storage: with the option at 1 m/s the peak points are within 25% of the default's and
//                  the most colours within 2 of it, in every scene; no overflow, no held step.
//   cost           Box Pile (4k) falling and landing, steps 1-300, wall clock of the whole run (one wait at the
//                  end), 7 runs an arm in turn: A, ccd 1 m/s; A', the same again; B, the option at 1 m/s; D, no
//                  ccd. Medians. B / A counts only if A' / A is within 1%; otherwise indicative. The machine is
//                  shared (load printed). Predicted: C1 (55%) B / A at most 1.10; A / D at most 1.30.
//                  Added 2026-12-06 after `option-scenes` (the ragdoll pile's pairs wanted read 3,378 → 7,029 and
//                  its colours 5 → 9 with the option at 1 m/s), before `cost` ran: the same four arms on the
//                  ragdoll pile page (200), steps 1-600. Predicted: C2 (50%) B / A at most 1.25.
//   bridge         the playground's GPU Bridge, 5 runs a rule (run 0 as built, 1-4 one body built 10 µm along x, as
//                  scripts/stick-default-gpu.ts `ensemble`), 900 steps, the fastest body over steps 300-900 sampled
//                  every 10: runs with one over 2.6 m/s (that section's threshold: 0 of 5 by default, 4 with
//                  stickByForce). Rules: default; stickByForce; stickByForce with the option at 4.8 and at 1 m/s.
//                  Predicted: B1 (55%) the option does not fix the Bridge (it was a marginal tip on a bouncing deck,
//                  not a landing depth): at least 2 of 5 at both speeds. Default 0 and stickByForce 4 again (85%).
//   compounds      the compounds page (PAGE_OPTIONS, 2,000, 2,400 steps, records every 5, as scripts/stick-throws.ts
//                  `compounds`): the page; the page with `ccd: true`; the page with `ccd: true` and ccdDynamic.
//                  Thrown: over 3 m/s at a sample from step 600; also the largest spin from 600 and compounds
//                  moving over 1 mm in the last 600 steps; and whether the two ccd runs' body records are equal at
//                  step 2,400. Predicted: P1 (60%) the two ccd runs are bit for bit equal (no built-in dynamic
//                  pair exists on the page; if not, the option's module compiled to other arithmetic). P2 (60%)
//                  none thrown under any of the three.
//   The tipped tables: scripts/gpu-stick-by-force.ts tables2 ccd=dynamic (its option arm then also runs `ccd: true`
//                  and ccdDynamic). Predicted: T1 (60%) the five that hold (260, 1754, 530, 1112, 998) hold as
//                  without ccd (its bound, 5 of 5).
//
// `option-drop` outcome (2026-12-06; load 21-53). O1: max 10.0-13.8 mm in every drop row to 20 m/s and 10.1-13.1 at
// 30 m/s (both held); "recovered in 0 steps" MISSED at 2 m/s as written (median 0, the worst phase 9-10 steps; 0-1
// from 5 m/s). O2 held (0.00-0.02 m/s to 10 m/s). Not predicted: at 30 m/s the heavy brick (ratio 10) leaves at
// 4.92 m/s with 2.8% of its energy (1.37 m/s without the option) and the light one at 0.86. O3 MISSED twice: the
// stack at ratio 10 reads 16.0, 20.4, 27.6 mm at 5, 10, 20 m/s ("at most 20") and its neighbours 18.7, 24.8, 35.2
// ("at most 30"); without the option 85.5, 167.1, 329.6 and 18.8, 26.2, 51.9. O4 held (2.7 and 50.1 mm).
// `option-scenes` outcome (2026-12-06; load 9-47). RULING (lead, 2026-12-06): its Pyramid and Box Pile figures are
// NOT MEASURED (read, control out of bound: `scenes`' S1; the control was not read in these runs). Q1 held: Pyramid MAX over 20 / 50 / 100 mm per 1,000: 0 / 0 / 0
// at 1 m/s, 242 / 46 / 0 at 4.8 m/s, ccd alone equal to the default. Q2 held: Box Pile 151 / 50 / 12 at 1 m/s (552 /
// 310 / 130). Q3 MISSED: compounds read 949 landings against ccd alone's 948; the pour does not repeat under this
// readout (the default's own two runs read 947 and 938, its counters carrying overflow bit 8), so "exactly" had no
// basis. Q4 held: ragdolls 2 / 0 / 0 (70 / 0 / 0). Q5 MISSED on the ragdoll pile (points +32%, manifolds +49%, pairs
// wanted × 2.1, colours 5 → 9); held on the others (Box Pile points +10.7%, colours 7 → 8). No overflow bit beyond
// the default's, no held step.
// `bridge` outcome (2026-12-06; load 17-45). Both held: default 0 of 5, stickByForce 4 of 5; with the option 5 of 5
// at 4.8 m/s (fastest 2.85, 13.41, 2.79, 2.78, 3.23 m/s) and 5 of 5 at 1 m/s (4.54-14.56 m/s). Not fixed.
// `compounds` outcome (2026-12-06; load 11-44). P1 held: ccd alone and ccd with ccdDynamic are bit for bit equal at
// step 2,400. P2 held: none thrown, none lost; spin 6.7, 9.0, 9.0 rad/s; 566, 585, 585 moving.
// `tables` outcome (2026-12-06; `gpu-stick-by-force.ts tables2 ccd=dynamic`). T1 MISSED as written: 4 of 5, table
// 998 stopping at step 4,600 (one 100-step move of 0.119 mm). The prediction misquoted the bound it compared with:
// without ccd the same run reads 4 of 5 with 998 at 4,600 (that script's header, first run), and every figure here
// equals that record to the digits printed (stops at 1,800, 1,200, 1,300, 900, 4,600). The tables hold as without ccd.
// `cost` outcome (2026-12-06, two runs; load 49 and 18, other workers' jobs on the machine). C1 and C2 NOT MEASURED:
// the A / A control read 1.124 and 0.900 on the Box Pile and 1.071 and 0.936 on the ragdolls, outside 1% both times,
// so no ratio counts. Indicative only: B / A 1.286 and 1.168 on the Box Pile (11.3 → 14.5 and 5.0 → 5.8 ms a step),
// 1.469 and 1.300 on the ragdolls (9.1 → 13.4 and 2.2 → 2.8); A / D 1.155 and 1.275, 0.913 and 0.975.
// Third attempt (2026-12-06 16:18, the lead's rule: no run above load 10): started at load 8.0, ended at 59.6 and
// 30.7 (other workers' jobs began), A / A 0.961 and 1.054: DISCARDED. Read beside that: B / A 1.003 on the Box Pile,
// 1.383 on the ragdolls. No quiet window in the hour after (load 13-130); C1 and C2 stay NOT MEASURED.

// Added 2026-12-06 on the lead's follow-up, before either part ran.
//   energy         does the option add energy (the heavy brick at 30 m/s leaving at 4.92 m/s against 1.37)? Two
//                  cases over ratios 0.1, 1, 10 × 5, 10, 20, 30 m/s × 8 phases, arms default, `ccd` alone at 1 m/s
//                  and the option at 1 m/s:
//                  (floor) `drop`'s case. E = the two bricks' kinetic plus potential energy (m·(v²/2 + g·y);
//                    level bricks, spin not counted), every step for 120 steps. Reported: the largest E(k) - E(0)
//                    as a share of the incoming kinetic energy, the step it comes at and the overlap then; A's
//                    largest upward speed; B's largest depth in the floor past rest. And the option with B FIXED
//                    at ratio 10.
//                  (free) no gravity, no floor: A at v meets B at rest. Reported 30 steps after they meet: the
//                    kinetic energy over the incoming against the perfectly inelastic m_A / (m_A + m_B), the
//                    separation speed over v, the largest kinetic energy of any step over the incoming, and the
//                    pair's momentum over the incoming.
//                  Predicted: E1 (70%) in no arm and no cell does E pass its start by over 1% of the incoming
//                  kinetic energy (floor), or the kinetic energy pass the incoming by over 1% (free): the option
//                  adds none. E2 (60%) free, the option: separation speed at most 0.05 v in every cell, ratio 10
//                  at 30 m/s too, and the kinetic energy within 0.05 of the inelastic share. E3 (60%) the 4.92 m/s
//                  is the floor's: with the option at ratio 10 and 30 m/s B is pressed over 30 mm past rest into
//                  the floor (the B-floor pair is not closing at the step start, so it has no speculative row),
//                  and with B fixed A's upward speed is under 0.5 m/s.
//   bridge-cause   what throws bodies on the Bridge (40 planks on 78 joints, 50 boxes dropped 1.25 m on them) with
//                  `stickByForce`: the speculative rows against the joints, or not the landings at all? `bridge`'s
//                  5 runs a rule, rules: default; stickByForce; stickByForce with `ccd` alone at 1 m/s; the option
//                  at 1 m/s WITHOUT stickByForce; stickByForce with the option at 1 m/s. Per run: the fastest body
//                  over steps 300-900, the first sampled step with a body over 2.6 m/s and whether it is a plank or
//                  a box. Per rule, summed over the samples (every 10 steps) of steps 1-100 and 300-900: points
//                  between two dynamic bodies, those OPEN (the anchors over 1 mm apart along the normal: a
//                  speculative row), and those between two planks. And `scenes`' landing readout on the Bridge's
//                  first 300 steps for default, stickByForce and stickByForce with the option at 1 m/s.
//                  Predicted: R1 (60%) the option without stickByForce throws nothing: at most 1 of 5 over
//                  2.6 m/s and none over 4 m/s (the rows alone are not it). R2 (55%) stickByForce with `ccd`
//                  alone at 1 m/s: at least 3 of 5 (dynamic rows are not needed). R3 (65%) landings: by default
//                  MAX over 50 mm in over 100 per 1,000 dynamic-dynamic landings; with stickByForce and the option
//                  under 20 per 1,000, while its runs still read at least 3 of 5: the landing depth is not the
//                  Bridge's cause. R4 (50%) with the option, over steps 300-900 under 1% of dynamic-dynamic points
//                  are open: no speculative row is there when the bodies leave. Default 0, stickByForce at least
//                  3 of 5 again (80%).
//
// `energy` outcome (2026-12-06; load 44, other workers' jobs). E1 held: E never passes its start in any arm or cell
// (the largest E(k) - E(0) is at step 1 and is negative: 0.00 to -0.11% by default and with `ccd` alone, -0.11 to
// -9.36% with the option, which stops the brick in that step); free, the peak kinetic energy is 1.0000 of the
// incoming everywhere. The option adds no energy. E2 held: separation at most 0.006 v with the option (0.016-0.052
// without), kinetic energy within 0.046 of the inelastic share (ratio 1: 0.454-0.479 against 0.500; the default
// 0.450-0.466). Not predicted: free at ratio 0.1 the option's momentum reads 0.917-0.998 of the incoming at 30 m/s
// by phase (default 0.963-0.964). E3 MISSED in its first half: with the option at ratio 10 and 30 m/s A leaves at
// 5.24 m/s and B is 4.1 mm past rest in the floor, not over 30; its second half held (B fixed: 0.00 m/s at 5-30
// m/s). The upward speed is not the option's alone: `ccd` ALONE at 1 m/s reads 5.38 m/s at 30 m/s and 3.56 at
// 20 m/s (B 209 and 154 mm into the floor), the default 1.70 and 0.81; `option-drop`'s "1.37 without the option"
// was the default without `ccd`. It needs a heavy A, a light dynamic B and the floor under it (none with B fixed,
// none free, 0.40 m/s at ratio 1, 0.94 at 0.1); which row gives it back was not traced.
// `bridge-cause` outcome (2026-12-06; load 73, other workers' jobs). Default 0 of 5 and stickByForce 4 of 5 again
// (held). R1 MISSED: the option at 1 m/s WITHOUT stickByForce reads 5 of 5 over 2.6 m/s, 2 over 4 (3.42, 3.33, 3.67,
// 7.17, 4.86 m/s), and the first body over 2.6 is a PLANK at step 300 in every run: the option disturbs the deck by
// itself. R2 held: stickByForce with `ccd` alone 3 of 5 (13.46, 2.56, 2.62, 8.12, 2.49), a box first. With
// stickByForce and the option 5 of 5, all over 4, a plank first; with stickByForce alone a box first. R3 NOT
// MEASURED: the landing readout's control is out of bound on the Bridge in all three runs (6.36, 5.03, 5.07 mm); read,
// control out of bound: MAX over 50 mm in 354 per 1,000 by default, 266 with stickByForce, 18 with stickByForce and
// the option. R4 held: open dynamic-dynamic points over steps 300-900 are 768 of 103,924 (0.74%) with stickByForce
// and the option, 592 of 112,538 without stickByForce, 42-56 of 123,014-124,944 in the other rules; over steps 1-100
// 1,053-1,205 of 20,420-20,637 against 318-329 of 19,302-19,473. No two planks ever share a point (jointed bodies
// do not collide).
import { buildCompounds, PAGE_OPTIONS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLL_COUNTS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { B_ANGVEL, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { GpuSolver3D, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { World, type Body, type WorldOptions } from '../src/lib/index.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const f = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
if (skip || !device) { console.log(`skipped: ${skip}`); process.exit(0); }
const gpu = device;
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'} (headless Dawn; ${load()})`);

const G = 9.81, T = 0.5, SIZE: [number, number, number] = [1, T, 1], PHASES = 8, RUN = 600;
type Params = { contactMargin: number; massPenalty: boolean; betaLin: number; alpha: number };
interface Case { v: number; ratio: number; stack?: number; fixedTarget?: boolean; world?: Partial<WorldOptions>; params?: Partial<Params>; dt?: number }
interface Drop { first: number; max: number; maxAfter: number; recover: number; keIn: number; keOut: number; rebound: number; floor: number; through: boolean; stackOverlap: number; stackSide: number; firstStep: number }

/** One drop: the readouts of the header. */
async function drop(c: Case, phase: number): Promise<Drop> {
  const dt = c.dt ?? 1 / 60;
  const world = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt, iterations: 10, gravity: [0, -G, 0], ...c.world } as WorldOptions);
  const params = world.solver.params as unknown as Params;
  Object.assign(params, c.params ?? {});
  const margin = params.contactMargin;
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  const n = c.stack ?? 1;
  const stack: Body[] = [];
  for (let k = 0; k < n; k++) stack.push(world.addBox({ size: SIZE, position: [0, T / 2 + k * T - (k + 1) * margin, 0], friction: 0.5, fixed: c.fixedTarget === true })!);
  const settle = Math.round(1 / dt);
  for (let k = 0; k < settle; k++) world.step();
  await world.read();
  const B = stack[n - 1], built = stack.map((b) => [b.position[0], b.position[2]]);
  const gap = ((phase + 0.5) / PHASES) * c.v * dt;
  const A = world.addBox({ size: SIZE, position: [0, B.position[1] + T + gap, 0], friction: 0.5, density: c.ratio, velocity: [0, -c.v, 0] })!;
  const mA = c.ratio * T, mB = T;
  const out: Drop = { first: NaN, max: -Infinity, maxAfter: 0, recover: RUN, keIn: NaN, keOut: 0, rebound: 0, floor: 0, through: false, stackOverlap: 0, stackSide: 0, firstStep: 0 };
  let overlap = -gap, vA = -c.v, vB = 0, within = 0;
  for (let k = 1; k <= RUN; k++) {
    world.step();
    await world.read();
    if (!out.firstStep) {
      const cs = await world.solver.readContactList();
      if (cs.some((x) => (x.a === A.index && x.b === B.index) || (x.b === A.index && x.a === B.index))) { out.firstStep = k; out.first = overlap; out.keIn = 0.5 * mA * vA * vA + 0.5 * mB * vB * vB; }
    }
    overlap = T - (A.position[1] - B.position[1]);
    vA = A.velocity[1]; vB = B.velocity[1];
    if (A.position[1] < B.position[1]) out.through = true;
    if (overlap > out.max) { out.max = overlap; out.maxAfter = out.firstStep ? k - out.firstStep : -1; }
    out.floor = Math.max(out.floor, T / 2 - stack[0].position[1]);
    for (let i = 1; i < n; i++) out.stackOverlap = Math.max(out.stackOverlap, T - (stack[i].position[1] - stack[i - 1].position[1]));
    stack.forEach((b, i) => { out.stackSide = Math.max(out.stackSide, Math.hypot(b.position[0] - built[i][0], b.position[2] - built[i][1])); });
    if (out.firstStep) {
      const since = k - out.firstStep;
      if (since >= 3 && since <= 60) { out.keOut = Math.max(out.keOut, 0.5 * mA * vA * vA + (c.fixedTarget ? 0 : 0.5 * mB * vB * vB)); out.rebound = Math.max(out.rebound, vA); }
      if (Math.abs(overlap - margin) <= 0.005) { within++; if (within === 30 && out.recover === RUN) out.recover = since - 29; } else { within = 0; if (out.recover !== RUN && since - out.recover < 30) out.recover = RUN; }
    }
  }
  world.destroy();
  return out;
}

/** A case over its phases: one line. */
async function row(name: string, c: Case): Promise<void> {
  const dt = c.dt ?? 1 / 60, rs: Drop[] = [];
  for (let p = 0; p < PHASES; p++) rs.push(await drop(c, p));
  const mm = (x: number) => f(x * 1000, 1), worst = rs.reduce((a, b) => (b.max > a.max ? b : a)), mean = (g: (r: Drop) => number) => rs.reduce((t, r) => t + g(r), 0) / rs.length;
  const stack = c.stack ? `; stack: neighbours ${mm(Math.max(...rs.map((r) => r.stackOverlap)))} mm, sideways ${mm(Math.max(...rs.map((r) => r.stackSide)))} mm` : '';
  console.log(
    `  ${name}: v·dt ${mm(c.v * dt)} mm | first: mean ${mm(mean((r) => r.first))}, largest ${mm(Math.max(...rs.map((r) => r.first)))} | max: mean ${mm(mean((r) => r.max))}, worst ${mm(worst.max)} (${f(worst.max / (c.v * dt), 2)} × v·dt, ${worst.maxAfter} steps after first)` +
      ` | recover: median ${rs.map((r) => r.recover).sort((a, b) => a - b)[PHASES >> 1]}, worst ${Math.max(...rs.map((r) => r.recover))} steps | KE after / before: worst ${f(Math.max(...rs.map((r) => r.keOut / r.keIn)) * 100, 1)}%, rebound ${f(Math.max(...rs.map((r) => r.rebound)), 2)} m/s` +
      ` | floor ${mm(Math.max(...rs.map((r) => r.floor)))} mm${rs.some((r) => r.through) ? ` | THROUGH in ${rs.filter((r) => r.through).length} of ${PHASES}` : ''}${stack}`,
  );
}

if (want('drop')) {
  console.log(`\n### drop: one brick on one resting brick (${load()})`);
  for (const ratio of [0.1, 1, 10]) for (const v of [1, 2, 5, 10, 15, 20, 30]) await row(`dynamic B, m_A/m_B ${ratio}, ${v} m/s`, { v, ratio });
  for (const v of [1, 2, 5, 10, 15, 20, 30]) await row(`control: FIXED B, ccd off, ${v} m/s`, { v, ratio: 1, fixedTarget: true });
  for (const v of [1, 2, 5, 10, 15, 20, 30]) await row(`control: FIXED B, ccd: true, ${v} m/s`, { v, ratio: 1, fixedTarget: true, world: { ccd: true } });
  for (const v of [1, 2, 5, 10, 15, 20, 30]) await row(`control: dynamic B, ccd: true, ${v} m/s`, { v, ratio: 1, world: { ccd: true } });
}

if (want('stack')) {
  console.log(`\n### stack: one brick on a stack of 5 (${load()})`);
  for (const ratio of [1, 10]) for (const v of [2, 5, 10, 20]) await row(`stack of 5, m_A/m_B ${ratio}, ${v} m/s`, { v, ratio, stack: 5 });
}

if (want('margin')) {
  console.log(`\n### margin: the contact margin (${load()})`);
  for (const contactMargin of [0.0025, 0.005, 0.01, 0.02, 0.05]) for (const v of [2, 5, 10]) await row(`margin ${contactMargin * 1000} mm, ${v} m/s`, { v, ratio: 1, params: { contactMargin } });
}

if (want('first')) {
  console.log(`\n### first: one change at a time (${load()})`);
  const changes: [string, Partial<Case>][] = [
    ['default', {}], ['20 iterations', { world: { iterations: 20 } }], ['40 iterations', { world: { iterations: 40 } }], ['dt 1/120', { dt: 1 / 120 }], ['dt 1/240', { dt: 1 / 240 }],
    ['frictionPenaltyReset', { world: { frictionPenaltyReset: true } }], ['stepStartArms', { world: { stepStartArms: true } }],
    ['deepContacts 0.9 / 0.05 / 1', { world: { deepContacts: { alpha: 0.9, depth: 0.05, speed: 1 } } }], ['massPenalty off', { params: { massPenalty: false } }],
    ['betaLin × 10', { params: { betaLin: 1e5 } }], ['betaLin × 100', { params: { betaLin: 1e6 } }], ['alpha 0.9', { params: { alpha: 0.9 } }],
  ];
  for (const ratio of [1, 10]) for (const v of [5, 10]) for (const [name, change] of changes) await row(`m_A/m_B ${ratio}, ${v} m/s, ${name}`, { v, ratio, ...change });
}

// ---- scenes (stated in the header before its run) ---------------------------------------------------------------------------

interface Runner { name: string; solver: GpuSolver3D; step: () => void; destroy: () => void; dt: number; steps: number; peak?: { pairs: number; manifolds: number; contacts: number; colors: number; overflow: number } }
function simScene(name: string, steps: number, solverOptions: object = {}, extraParams: object = {}): Runner {
  const scene = allScenes3D.find((x) => x.name === name)!;
  const opts = scene.options ?? {};
  const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), ...extraParams };
  const sim = createGpuSim3D(gpu, scene.name, params, undefined, undefined, undefined, solverOptions);
  return { name, solver: sim.solver, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy(), dt: (params as { dt?: number }).dt ?? 1 / 60, steps };
}
async function compoundsScene(steps: number, options: object = {}): Promise<Runner> {
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(2000)), ...PAGE_OPTIONS, ...options } as WorldOptions);
  const scene = buildCompounds(world, 2000);
  while (scene.remaining > 0) scene.fill(1000);
  return { name: 'compounds pour (2,000, the page)', solver: world.solver as unknown as GpuSolver3D, step: () => world.step(), destroy: () => world.destroy(), dt: world.dt, steps };
}
async function ragdollScene(steps: number, options: object = {}): Promise<Runner> {
  const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ...options } as WorldOptions);
  buildRagdollPile(world, count);
  return { name: `ragdoll pile (${count}, the page)`, solver: world.solver as unknown as GpuSolver3D, step: () => world.step(), destroy: () => world.destroy(), dt: world.dt, steps };
}

const MARGIN = 0.01;
interface LandingCounts { landings: number; first: number[]; max: number[]; speed: number[]; kinematic: number; control: number; controlPoints: number }
/** The header's landing readout over a run: dynamic-dynamic and dynamic-fixed. */
async function landings(r: Runner): Promise<{ dd: LandingCounts; df: LandingCounts; contactsPeak: number; pairsPeak: number }> {
  const read = async () => { await gpu.queue.onSubmittedWorkDone(); return new Float32Array(await r.solver.readBodies()); };
  const anchor = (b: Float32Array, i: number, x: number[]) => {
    const o = i * BODY_FLOATS, qx = b[o + B_ROT], qy = b[o + B_ROT + 1], qz = b[o + B_ROT + 2], qw = b[o + B_ROT + 3];
    const tx = 2 * (qy * x[2] - qz * x[1]), ty = 2 * (qz * x[0] - qx * x[2]), tz = 2 * (qx * x[1] - qy * x[0]);
    return [b[o] + x[0] + qw * tx + (qy * tz - qz * ty), b[o + 1] + x[1] + qw * ty + (qz * tx - qx * tz), b[o + 2] + x[2] + qw * tz + (qx * ty - qy * tx)];
  };
  const depth = (b: Float32Array, c: { a: number; b: number; rA: number[]; rB: number[]; normal: number[] }) => {
    const xa = anchor(b, c.a, c.rA), xb = anchor(b, c.b, c.rB);
    return -(c.normal[0] * (xa[0] - xb[0]) + c.normal[1] * (xa[1] - xb[1]) + c.normal[2] * (xa[2] - xb[2]));
  };
  const empty = (): LandingCounts => ({ landings: 0, first: [], max: [], speed: [], kinematic: 0, control: NaN, controlPoints: 0 });
  const dd = empty(), df = empty();
  const lastSeen = new Map<string, number>(), born = new Map<string, number>();
  const open: { key: string; until: number; max: number; first: number; speed: number; into: LandingCounts }[] = [];
  const controlDepths: number[] = [];
  let prev = await read(), contactsPeak = 0, pairsPeak = 0;
  const peak = (r.peak = { pairs: 0, manifolds: 0, contacts: 0, colors: 0, overflow: 0 });
  for (let k = 1; k <= r.steps; k++) {
    r.step();
    const now = await read();
    const ct = await r.solver.readCounters();
    peak.pairs = Math.max(peak.pairs, ct.pairs); peak.manifolds = Math.max(peak.manifolds, ct.manifolds); peak.contacts = Math.max(peak.contacts, ct.contacts); peak.colors = Math.max(peak.colors, ct.colors); peak.overflow |= ct.overflow;
    const cs = await r.solver.readContactList();
    const byPair = new Map<string, typeof cs>();
    for (const c of cs) { const key = `${c.a}:${c.b}`; const l = byPair.get(key); if (l) l.push(c); else byPair.set(key, [c]); }
    contactsPeak = Math.max(contactsPeak, cs.length); pairsPeak = Math.max(pairsPeak, byPair.size);
    for (const [key, list] of byPair) {
      const seen = lastSeen.get(key);
      if (seen === undefined || k - seen > 1) born.set(key, k);
      if (seen === undefined || k - seen > 10) {
        const c = list[0], oa = c.a * BODY_FLOATS, ob = c.b * BODY_FLOATS;
        const speed = Math.abs((prev[oa + B_VEL] - prev[ob + B_VEL]) * c.normal[0] + (prev[oa + B_VEL + 1] - prev[ob + B_VEL + 1]) * c.normal[1] + (prev[oa + B_VEL + 2] - prev[ob + B_VEL + 2]) * c.normal[2]);
        if (speed >= 1) {
          const into = prev[oa + B_SIZE + 3] > 0 && prev[ob + B_SIZE + 3] > 0 ? dd : df;
          const first = Math.max(...list.map((x) => depth(prev, x))) - MARGIN;
          open.push({ key, until: k + 10, max: -Infinity, first, speed, into });
        }
      }
      lastSeen.set(key, k);
      if (k > r.steps - 50 && k - (born.get(key) ?? k) >= 60) for (const x of list) controlDepths.push(depth(now, x));
    }
    for (let i = open.length - 1; i >= 0; i--) {
      const o = open[i], list = byPair.get(o.key);
      if (list) o.max = Math.max(o.max, ...list.map((x) => depth(now, x) - MARGIN));
      if (k >= o.until || k === r.steps) {
        o.into.landings++; o.into.first.push(o.first); o.into.max.push(o.max); o.into.speed.push(o.speed);
        if (o.first <= o.speed * r.dt + 0.005) o.into.kinematic++;
        open.splice(i, 1);
      }
    }
    prev = now;
  }
  controlDepths.sort((a, b) => a - b);
  dd.control = df.control = controlDepths.length ? controlDepths[controlDepths.length >> 1] : NaN;
  dd.controlPoints = df.controlPoints = controlDepths.length;
  return { dd, df, contactsPeak, pairsPeak };
}
function landingLine(label: string, c: LandingCounts, dt: number): string {
  if (!c.landings) return `    ${label}: no landings at 1 m/s or more`;
  const per = (xs: number[], t: number) => Math.round((xs.filter((x) => x > t).length / c.landings) * 1000);
  const sp = [...c.speed].sort((a, b) => a - b), q = (p: number) => sp[Math.min(sp.length - 1, Math.floor(p * sp.length))];
  return `    ${label}: ${c.landings} landings; closing speed median ${f(q(0.5), 2)}, 95% ${f(q(0.95), 2)}, largest ${f(sp[sp.length - 1], 2)} m/s (median v·dt ${f(q(0.5) * dt * 1000, 0)} mm)` +
    ` | FIRST past rest over 20 / 50 / 100 mm: ${per(c.first, 0.02)} / ${per(c.first, 0.05)} / ${per(c.first, 0.1)} per 1,000, largest ${f(Math.max(...c.first) * 1000, 0)} mm` +
    ` | MAX over 20 / 50 / 100 mm: ${per(c.max, 0.02)} / ${per(c.max, 0.05)} / ${per(c.max, 0.1)} per 1,000, largest ${f(Math.max(...c.max) * 1000, 0)} mm | FIRST within v·dt + 5 mm: ${f((c.kinematic / c.landings) * 100, 1)}%`;
}

if (want('scenes')) {
  console.log(`\n### scenes: deep arrivals per 1,000 landings (${load()})`);
  const makers: (() => Runner | Promise<Runner>)[] = [() => simScene('Pyramid', 300), () => simScene('Box Pile (4k)', 300), () => compoundsScene(600), () => ragdollScene(600)];
  for (const make of makers) {
    const r = await make();
    const out = await landings(r);
    r.destroy();
    console.log(`  ${r.name}, ${r.steps} steps, dt 1/${Math.round(1 / r.dt)}: control (points of pairs 60+ steps old, last 50 steps) median depth ${f(out.dd.control * 1000, 2)} mm over ${out.dd.controlPoints} points${out.dd.control >= 0.008 && out.dd.control <= 0.012 ? '' : ' (CONTROL OUT OF BOUND, 8-12 mm: this scene is NOT MEASURED; its figures are read, control out of bound)'}; peak ${out.pairsPeak} pairs, ${out.contactsPeak} points`);
    console.log(landingLine('dynamic-dynamic', out.dd, r.dt));
    console.log(landingLine('dynamic-fixed', out.df, r.dt));
  }
}

// ---- the option (each part stated in the header before its run) ---------------------------------------------------------------

const OPTION = (v: number) => ({ ccd: { minSpeed: v }, ccdDynamic: true });

if (parts.includes('option-drop')) {
  console.log(`\n### option-drop: the controlled case with ccdDynamic at ccd 1 m/s (${load()})`);
  for (const ratio of [0.1, 1, 10]) for (const v of [2, 5, 10, 20, 30]) await row(`m_A/m_B ${ratio}, ${v} m/s`, { v, ratio, world: OPTION(1) });
  for (const ratio of [1, 10]) for (const v of [5, 10, 20]) await row(`stack of 5, m_A/m_B ${ratio}, ${v} m/s`, { v, ratio, stack: 5, world: OPTION(1) });
  for (const contactMargin of [0.0025, 0.05]) await row(`margin ${contactMargin * 1000} mm, 10 m/s`, { v: 10, ratio: 1, world: OPTION(1), params: { contactMargin } });
}

if (parts.includes('option-scenes')) {
  console.log(`\n### option-scenes: deep arrivals per 1,000 landings under ccd and the option (${load()})`);
  const settings: [string, object, object, object][] = [
    ['default', {}, {}, {}], ['ccd 4.8 m/s alone', {}, { ccdMinSpeed: 4.8 }, { ccd: true }],
    ['the option at 4.8 m/s', { ccdDynamic: true }, { ccdMinSpeed: 4.8 }, { ccd: true, ccdDynamic: true }], ['the option at 1 m/s', { ccdDynamic: true }, { ccdMinSpeed: 1 }, OPTION(1)],
  ];
  const makers: ((s: (typeof settings)[0]) => Runner | Promise<Runner>)[] = [(s) => simScene('Pyramid', 300, s[1], s[2]), (s) => simScene('Box Pile (4k)', 300, s[1], s[2]), (s) => compoundsScene(600, s[3]), (s) => ragdollScene(600, s[3])];
  for (const make of makers) for (const setting of settings) {
    const r = await make(setting);
    const out = await landings(r);
    const held = (r.solver as unknown as { skippedSteps: number }).skippedSteps;
    r.destroy();
    console.log(`  ${r.name}, ${setting[0]}: peak pairs wanted ${r.peak!.pairs}, manifolds ${r.peak!.manifolds}, points ${r.peak!.contacts}, most colours ${r.peak!.colors}, overflow bits ${r.peak!.overflow}, held steps ${held}`);
    console.log(landingLine('dynamic-dynamic', out.dd, r.dt));
    console.log(landingLine('dynamic-fixed', out.df, r.dt));
  }
}

if (parts.includes('cost')) {
  console.log(`\n### cost: wall clock of the run (${load()})`);
  const arms: [string, object, object, object][] = [['A: ccd 1 m/s', {}, { ccdMinSpeed: 1 }, { ccd: { minSpeed: 1 } }], ['A\': ccd 1 m/s', {}, { ccdMinSpeed: 1 }, { ccd: { minSpeed: 1 } }], ['B: the option at 1 m/s', { ccdDynamic: true }, { ccdMinSpeed: 1 }, OPTION(1)], ['D: no ccd', {}, {}, {}]];
  const scenes: [string, number, (a: (typeof arms)[0]) => Runner | Promise<Runner>][] = [['Box Pile (4k)', 300, (a) => simScene('Box Pile (4k)', 300, a[1], a[2])], ['ragdoll pile (200, the page)', 600, (a) => ragdollScene(600, a[3])]];
  for (const [scene, steps, make] of scenes) {
    const times: number[][] = arms.map(() => []);
    for (let rep = 0; rep < 8; rep++) for (const [i, arm] of arms.entries()) {
      const r = await make(arm);
      await gpu.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let k = 1; k <= steps; k++) { r.step(); if (k % 50 === 0) await gpu.queue.onSubmittedWorkDone(); }
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now() - t0;
      r.destroy();
      if (rep > 0) times[i].push(t / steps);  // the first round warms the pipelines
    }
    const med = times.map((t) => [...t].sort((a, b) => a - b)[t.length >> 1]);
    console.log(`  ${scene}, steps 1-${steps}:`);
    arms.forEach(([name], i) => console.log(`    ${name}: median ${f(med[i], 3)} ms a step (${times[i].map((t) => f(t, 3)).join(', ')})`));
    console.log(`    A' / A ${f(med[1] / med[0], 3)}; B / A ${f(med[2] / med[0], 3)}; A / D ${f(med[0] / med[3], 3)} (${Math.abs(med[1] / med[0] - 1) <= 0.01 ? 'the A / A control is within 1%' : 'the A / A control is NOT within 1%: indicative only'}; ${load()})`);
  }
}

if (parts.includes('bridge')) {
  console.log(`\n### bridge: the GPU Bridge, runs of 5 with a body over 2.6 m/s over steps 300-900 (${load()})`);
  const scene = allScenes3D.find((x) => x.name === 'Bridge')!;
  const opts = scene.options ?? {};
  const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
  const base = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const rules: [string, object, object][] = [['default', {}, {}], ['stickByForce', { stickByForce: true }, {}], ['stickByForce, the option at 4.8 m/s', { stickByForce: true, ccdDynamic: true }, { ccdMinSpeed: 4.8 }], ['stickByForce, the option at 1 m/s', { stickByForce: true, ccdDynamic: true }, { ccdMinSpeed: 1 }]];
  for (const [name, so, pa] of rules) {
    const fastest: number[] = [];
    for (let k = 0; k < 5; k++) {
      const ref = new Solver();
      scene.build(ref, opts);
      const dyn = ref.bodies.filter((b) => b.mass > 0);
      if (k > 0) { const b = dyn[Math.floor((k * dyn.length) / 5)]; b.positionLin[0] += 1e-5; b.initialLin[0] += 1e-5; }
      const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, capacity: scene.capacity?.(opts), ...so });
      let most = 0;
      for (let n = 1; n <= 900; n++) {
        Object.assign(solver.params, base, pa, { up: REF_UP });
        solver.step();
        if (n % 10 !== 0) continue;
        solver.adapt(await solver.readCounters());
        if (n < 300) continue;
        const b = new Float32Array(await solver.readBodies());
        for (let i = 0; i < ref.bodies.length; i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0) most = Math.max(most, Math.hypot(b[i * BODY_FLOATS + B_VEL], b[i * BODY_FLOATS + B_VEL + 1], b[i * BODY_FLOATS + B_VEL + 2]));
      }
      solver.destroy();
      fastest.push(most);
    }
    console.log(`  ${name}: ${fastest.filter((x) => x > 2.6).length} of 5 runs with a body over 2.6 m/s; fastest per run ${fastest.map((x) => f(x, 2)).join(', ')} m/s`);
  }
}

if (parts.includes('compounds')) {
  console.log(`\n### compounds: the page's pour of 2,000, 2,400 steps (${load()})`);
  const ends: Float32Array[] = [];
  for (const [name, options] of [['the page', {}], ['the page, ccd: true', { ccd: true }], ['the page, ccd: true, ccdDynamic', { ccd: true, ccdDynamic: true }]] as [string, object][]) {
    const r = await compoundsScene(2400, options);
    const thrown = new Set<number>();
    let spin = 0, from: Float32Array | null = null, end = new Float32Array(0);
    for (let k = 1; k <= 2400; k++) {
      r.step();
      if (k % 5 !== 0) continue;
      await gpu.queue.onSubmittedWorkDone();
      end = new Float32Array(await r.solver.readBodies());
      if (k === 1800) from = end;
      if (k < 600) continue;
      for (let i = 0; i < end.length / BODY_FLOATS; i++) {
        const o = i * BODY_FLOATS;
        if (!(end[o + B_SIZE + 3] > 0)) continue;
        if (Math.hypot(end[o + B_VEL], end[o + B_VEL + 1], end[o + B_VEL + 2]) > 3) thrown.add(i);
        spin = Math.max(spin, Math.hypot(end[o + B_ANGVEL], end[o + B_ANGVEL + 1], end[o + B_ANGVEL + 2]));
      }
    }
    let moving = 0, lost = 0;
    for (let i = 0; i < end.length / BODY_FLOATS; i++) {
      const o = i * BODY_FLOATS;
      if (![end[o], end[o + 1], end[o + 2]].every(Number.isFinite) || end[o + 1] < -50) { lost++; continue; }
      if (Math.hypot(end[o] - from![o], end[o + 1] - from![o + 1], end[o + 2] - from![o + 2]) > 1e-3) moving++;
    }
    const held = (r.solver as unknown as { skippedSteps: number }).skippedSteps;
    r.destroy();
    ends.push(end);
    console.log(`  ${name}: thrown (over 3 m/s from step 600) ${thrown.size}; largest spin from 600 ${f(spin, 1)} rad/s; moving over 1 mm in the last 600 steps ${moving}; lost ${lost}; held steps ${held}`);
  }
  let differ = 0;
  for (let i = 0; i < ends[1].length; i++) if (ends[1][i] !== ends[2][i] && !(Number.isNaN(ends[1][i]) && Number.isNaN(ends[2][i]))) differ++;
  console.log(`  ccd alone against ccd with ccdDynamic at step 2,400: ${differ === 0 ? 'bit for bit equal' : `${differ} of ${ends[1].length} record words differ`}`);
}


if (parts.includes('energy')) {
  console.log(`\n### energy: does the option add energy? (${load()})`);
  const arms: [string, Partial<WorldOptions>][] = [['default', {}], ['ccd alone at 1 m/s', { ccd: { minSpeed: 1 } } as Partial<WorldOptions>], ['the option at 1 m/s', OPTION(1) as Partial<WorldOptions>]];
  const dt = 1 / 60, mm = (x: number) => f(x * 1000, 1);
  const floorCase = async (world: Partial<WorldOptions>, v: number, ratio: number, phase: number, fixedTarget: boolean) => {
    const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt, iterations: 10, gravity: [0, -G, 0], ...world } as WorldOptions);
    w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const B = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5, fixed: fixedTarget })!;
    for (let k = 0; k < 60; k++) w.step();
    await w.read();
    const rest = B.position[1];
    const A = w.addBox({ size: SIZE, position: [0, B.position[1] + T + ((phase + 0.5) / PHASES) * v * dt, 0], friction: 0.5, density: ratio, velocity: [0, -v, 0] })!;
    const mA = ratio * T, mB = fixedTarget ? 0 : T;
    const energy = (va: number[], ya: number, vb: number[], yb: number) => mA * (0.5 * (va[0] ** 2 + va[1] ** 2 + va[2] ** 2) + G * ya) + mB * (0.5 * (vb[0] ** 2 + vb[1] ** 2 + vb[2] ** 2) + G * yb);
    const e0 = energy([0, -v, 0], A.position[1], [0, 0, 0], B.position[1]), keIn = 0.5 * mA * v * v;
    let gain = -Infinity, at = 0, overlapAt = 0, up = 0, floor = 0;
    for (let k = 1; k <= 120; k++) {
      w.step();
      await w.read();
      const e = energy(A.velocity as number[], A.position[1], B.velocity as number[], B.position[1]);
      if (e - e0 > gain) { gain = e - e0; at = k; overlapAt = T - (A.position[1] - B.position[1]); }
      up = Math.max(up, A.velocity[1]); floor = Math.max(floor, rest - B.position[1]);
    }
    w.destroy();
    return { gain: gain / keIn, at, overlapAt, up, floor };
  };
  const freeCase = async (world: Partial<WorldOptions>, v: number, ratio: number, phase: number) => {
    const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt, iterations: 10, gravity: [0, 0, 0], ...world } as WorldOptions);
    const B = w.addBox({ size: SIZE, position: [0, 0, 0], friction: 0.5 })!;
    const A = w.addBox({ size: SIZE, position: [0, T + ((phase + 0.5) / PHASES) * v * dt + 3 * v * dt, 0], friction: 0.5, density: ratio, velocity: [0, -v, 0] })!;
    const mA = ratio * T, mB = T, keIn = 0.5 * mA * v * v;
    let met = 0, peak = 0, ke = NaN, sep = NaN, mom = NaN;
    for (let k = 1; k <= 60 && !(met && k > met + 30); k++) {
      w.step();
      await w.read();
      const now = 0.5 * mA * A.velocity[1] ** 2 + 0.5 * mB * B.velocity[1] ** 2;
      peak = Math.max(peak, now / keIn);
      if (!met && Math.abs(A.velocity[1] + v) > 1e-3) met = k;
      if (met && k === met + 30) { ke = now / keIn; sep = (A.velocity[1] - B.velocity[1]) / v; mom = (mA * A.velocity[1] + mB * B.velocity[1]) / (-mA * v); }
    }
    w.destroy();
    return { ke, sep, peak, mom };
  };
  console.log('  floor (E = kinetic + potential of the two bricks; gain = largest E(k) - E(0) over the incoming kinetic energy, 120 steps; worst phase of 8):');
  for (const ratio of [0.1, 1, 10]) for (const v of [5, 10, 20, 30]) {
    const cells: string[] = [];
    for (const [name, world] of arms) {
      const rs: Awaited<ReturnType<typeof floorCase>>[] = [];
      for (let p = 0; p < PHASES; p++) rs.push(await floorCase(world, v, ratio, p, false));
      const worst = rs.reduce((a, b) => (b.gain > a.gain ? b : a));
      cells.push(`${name}: gain ${f(worst.gain * 100, 2)}% (step ${worst.at}, overlap ${mm(worst.overlapAt)} mm), A up ${f(Math.max(...rs.map((r) => r.up)), 2)} m/s, B in the floor ${mm(Math.max(...rs.map((r) => r.floor)))} mm`);
    }
    console.log(`    m_A/m_B ${ratio}, ${v} m/s | ${cells.join(' | ')}`);
  }
  for (const v of [5, 10, 20, 30]) {
    const rs: Awaited<ReturnType<typeof floorCase>>[] = [];
    for (let p = 0; p < PHASES; p++) rs.push(await floorCase(OPTION(1) as Partial<WorldOptions>, v, 10, p, true));
    console.log(`    B FIXED, the option at 1 m/s, density ratio 10, ${v} m/s: gain ${f(Math.max(...rs.map((r) => r.gain)) * 100, 2)}%, A up ${f(Math.max(...rs.map((r) => r.up)), 2)} m/s`);
  }
  console.log('  free (no gravity, no floor; 30 steps after they meet; worst phase of 8 for each figure):');
  for (const ratio of [0.1, 1, 10]) for (const v of [5, 10, 20, 30]) {
    const cells: string[] = [];
    for (const [name, world] of arms) {
      const rs: Awaited<ReturnType<typeof freeCase>>[] = [];
      for (let p = 0; p < PHASES; p++) rs.push(await freeCase(world, v, ratio, p));
      const span = (g: (r: (typeof rs)[number]) => number, d: number) => `${f(Math.min(...rs.map(g)), d)}-${f(Math.max(...rs.map(g)), d)}`;
      cells.push(`${name}: KE after ${span((r) => r.ke, 3)}, separation / v ${span((r) => r.sep, 3)}, peak KE ${f(Math.max(...rs.map((r) => r.peak)), 4)}, momentum ${span((r) => r.mom, 3)}`);
    }
    console.log(`    m_A/m_B ${ratio}, ${v} m/s (inelastic KE ${f(ratio / (ratio + 1), 3)}) | ${cells.join(' | ')}`);
  }
}

if (parts.includes('bridge-cause')) {
  console.log(`\n### bridge-cause: what throws bodies on the Bridge (${load()})`);
  const scene = allScenes3D.find((x) => x.name === 'Bridge')!;
  const opts = scene.options ?? {};
  const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
  const base = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const rules: [string, object, object][] = [
    ['default', {}, {}], ['stickByForce', { stickByForce: true }, {}], ['stickByForce, ccd alone at 1 m/s', { stickByForce: true }, { ccdMinSpeed: 1 }],
    ['the option at 1 m/s, no stickByForce', { ccdDynamic: true }, { ccdMinSpeed: 1 }], ['stickByForce, the option at 1 m/s', { stickByForce: true, ccdDynamic: true }, { ccdMinSpeed: 1 }],
  ];
  for (const [name, so, pa] of rules) {
    const fastest: number[] = [], firsts: string[] = [];
    const count = { early: [0, 0, 0], late: [0, 0, 0] };
    for (let k = 0; k < 5; k++) {
      const ref = new Solver();
      scene.build(ref, opts);
      const dyn = ref.bodies.filter((b) => b.mass > 0);
      if (k > 0) { const b = dyn[Math.floor((k * dyn.length) / 5)]; b.positionLin[0] += 1e-5; b.initialLin[0] += 1e-5; }
      const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, capacity: scene.capacity?.(opts), ...so });
      let most = 0, first = '';
      for (let n = 1; n <= 900; n++) {
        Object.assign(solver.params, base, pa, { up: REF_UP });
        solver.step();
        if (n % 10 !== 0) continue;
        solver.adapt(await solver.readCounters());
        const b = new Float32Array(await solver.readBodies());
        // A plank is 4 m wide, a box 1 m (whole or half extents)
        const isPlank = (i: number) => b[i * BODY_FLOATS + B_SIZE + 1] > 1.5;
        if (n <= 100 || n >= 300) {
          const into = n <= 100 ? count.early : count.late;
          const at = (i: number, x: number[]) => {
            const o = i * BODY_FLOATS, qx = b[o + B_ROT], qy = b[o + B_ROT + 1], qz = b[o + B_ROT + 2], qw = b[o + B_ROT + 3];
            const tx = 2 * (qy * x[2] - qz * x[1]), ty = 2 * (qz * x[0] - qx * x[2]), tz = 2 * (qx * x[1] - qy * x[0]);
            return [b[o] + x[0] + qw * tx + (qy * tz - qz * ty), b[o + 1] + x[1] + qw * ty + (qz * tx - qx * tz), b[o + 2] + x[2] + qw * tz + (qx * ty - qy * tx)];
          };
          for (const c of await solver.readContactList()) {
            if (!(b[c.a * BODY_FLOATS + B_SIZE + 3] > 0 && b[c.b * BODY_FLOATS + B_SIZE + 3] > 0)) continue;
            const xa = at(c.a, c.rA), xb = at(c.b, c.rB);
            into[0]++;
            if (c.normal[0] * (xa[0] - xb[0]) + c.normal[1] * (xa[1] - xb[1]) + c.normal[2] * (xa[2] - xb[2]) > 1e-3) into[1]++;
            if (isPlank(c.a) && isPlank(c.b)) into[2]++;
          }
        }
        if (n < 300) continue;
        for (let i = 0; i < ref.bodies.length; i++) {
          if (!(b[i * BODY_FLOATS + B_SIZE + 3] > 0)) continue;
          const sp = Math.hypot(b[i * BODY_FLOATS + B_VEL], b[i * BODY_FLOATS + B_VEL + 1], b[i * BODY_FLOATS + B_VEL + 2]);
          if (sp > 2.6 && !first) first = `step ${n}, a ${isPlank(i) ? 'plank' : 'box'}`;
          most = Math.max(most, sp);
        }
      }
      solver.destroy();
      fastest.push(most); firsts.push(first || 'none');
    }
    console.log(`  ${name}: ${fastest.filter((x) => x > 2.6).length} of 5 runs with a body over 2.6 m/s (${fastest.filter((x) => x > 4).length} over 4); fastest per run ${fastest.map((x) => f(x, 2)).join(', ')} m/s; first over 2.6: ${firsts.join('; ')}`);
    console.log(`    dynamic-dynamic points, all / open / plank-plank: steps 1-100 ${count.early.join(' / ')}; steps 300-900 ${count.late.join(' / ')}`);
  }
  for (const [name, so, pa] of [rules[0], rules[1], rules[4]]) {
    const r = simScene('Bridge', 300, so, pa);
    const out = await landings(r);
    r.destroy();
    console.log(`  landings, ${name}: control median depth ${f(out.dd.control * 1000, 2)} mm${out.dd.control >= 0.008 && out.dd.control <= 0.012 ? '' : ' (CONTROL OUT OF BOUND, 8-12 mm: NOT MEASURED; read, control out of bound)'}`);
    console.log(landingLine('dynamic-dynamic', out.dd, r.dt));
    console.log(landingLine('dynamic-fixed', out.df, r.dt));
  }
}

process.exit(0);
