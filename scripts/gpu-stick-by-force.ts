// stickByForce on the GPU (STE-3767, src/avbd3d/gpu/wgsl-stick-by-force.ts, World `stickByForce`): bounds 6-8 of the
// lead's list (2026-12-05), the ones that need the pour. Bounds 1-5: tests-gpu/stick-by-force.gpu.test.ts. Headless
// Dawn on the M4 Max only: no M1 or GTX 1080 figures, and every timing is the M4 Max's and labelled so.
//
//   node --experimental-transform-types --no-warnings scripts/gpu-stick-by-force.ts [tables] [pour] [cost] [runs] [trace]
//
// The bounds, expectations and readouts below were written before the script first ran (the commit that adds it
// precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "`stickByForce` on the GPU".
//
// The pour: the compounds page's 2,000 (examples/compounds-scene.ts: its World options, dt 1/60, 10 iterations, sleep
// off), all added before the first step, stepped with `await World.read()` every 10 steps (#364).
//
// tables (bound 6): #366's pick (scripts/table-creep-probe.ts `pick`, the same code): the default pour to step 1,200;
//   at step 600 its tables moving more than 10 mm over 600-1,200 whose upward support is the terrain's alone and that
//   no other compound touches with more than 1 N, the 8 moving most at least 3 m apart, and 4 controls (so supported,
//   under 1 mm). Then #366's `alone` World: those 12 tables alone on the pour's terrain at their step-600 poses, at
//   rest, 2,400 steps, once without the option and once with it. Per table the move |d| per 600-step window.
//   Bound 6 (the lead's): with the option, at least 6 of the 8 picked tables move ≤ 1 mm in each window after step
//   600 (600-1,200, 1,200-1,800, 1,800-2,400); by default they move 5-48 mm a window (#366).
//   Check: the default run reproduces #366's alone table (to 0.1 mm), or the difference is reported.
//   Expected: 8 of 8 at most 0.5 mm in each window after 600 (a tipped table's contacts are inside the cone but never
//   stuck by default, #366's lock; with the bit set by force their anchors are kept by key, as a box's on a plane);
//   over 0-600, the settle, under the default's 61-304 mm; the controls at most 0.5 mm a window after 600 (the two that
//   creep by default, 2 and 548, held too).
//
// pour (bound 7, logged except lost bodies): the pour to step 3,000, without and with the option. Per 600-step window
//   from 600 to 3,000 (as #362): compounds moving more than 1 mm, 10 mm and 100 mm from the window's start to its end
//   (and the largest); the total kinetic energy (linear and rotational, summed over the compounds) sampled every 10th
//   step: its median and largest per window; at the end of each window the contacts read from the step's buffers whose
//   stored C0_n (the normal gap plus the collision margin, 0.01 m) is under −0.05 m and under −0.10 m, and the
//   smallest C0_n (deep counts); and at step 3,000 the compounds lost: off the terrain (|x| or |z| over 64 m, or the
//   centre more than 1 m under the ground) or not finite. The overflow guard's held steps are printed.
//   Bound 7 (the lead's): lost 0 with the option. The rest is logged.
//   Check: the default run reproduces #362's > 1 mm and > 10 mm counts (1,823 and 584 over 600-1,200; 516 > 10 mm
//   over 1,800-2,400), or the difference is reported.
//   Expected with the option: lost 0; the > 10 mm movers per window under a fifth of the default's (about 500) and the
//   > 1 mm under half (about 1,860): the drift is creep of contacts inside the cone (#362: 0% of the movers' contacts
//   at the cone), which the option stops; the > 100 mm events (7-11 a window) about as many (slides and tumbles are
//   at the cone, where the option clears the bit as the default leaves it); the kinetic energy median per window
//   under the default's; the deep counts within 2× of the default's.
//
// cost (bound 8): three Worlds of the falling 2,000 pour, in this order: without the option, with it, and without it
//   again (the A/A control), as scripts/ccd-cost.ts turn2k: advanced in lockstep to step 30, then timed in interleaved
//   batches of 30 steps with the queue drained, 5 rounds; per World the median ms a step; contact storage as ccd-cost's
//   compounds (perBody pairs 6, manifolds 4, contacts 16, staged 4), more than 1% of a World's steps held fails the
//   run. `runs` (default 3) such runs.
//   Bound 8 (the lead's): with / without within the A/A. Read as: in a run that counts (the A/A, again / without,
//   within 1%), with / without within 1%; a run whose A/A is off by more than 1% does not count. M4 Max only.
//   Expected: 0.99-1.01 in every counted run (four ALU lines in the dual, a branch in copyContacts, the compound reuse
//   branch; no binding), unless the changed trajectory changes the colouring as ccdTurnCompounds' did (#356); a
//   different colour cap at the same readbacks is printed when it happens.
//
// First run (2026-12-05, M4 Max, `tables` only): bound 6 MISSED as written, 0 of 8. The default reproduces #366's alone
//   table to 0.01 mm (the pick: the same 8 tables and 4 controls). With the option, per window 0-600, 600-1,200,
//   1,200-1,800, 1,800-2,400 (mm): 260 204.89, 32.14, 2.30, 0.20; 1754 254.09, 5.77, 0.23, 0.11; 530 104.00, 4.11,
//   0.31, 0.07; 1112 84.90, 2.14, 0.27, 0.09; 998 57.07, 2.04, 0.39, 0.16; 224 89.85, 13.60, 1.55, 31.30; 1166 57.25,
//   66.10, 54.53, 36.59; 1244 78.89, 28.69, 2.15, 1.65. Controls: 2 6.09, 0.15, 0.00, 0.00; 338 0.77, 0.01, 0.01, 0.00;
//   506 0.97, 0.07, 0.02, 0.00; 548 1.11, 0.01, 0.05, 0.02. Expectations: 8 of 8 at most 0.5 mm a window after 600,
//   missed (none in 600-1,200; 5 of 8 from 1,200); the settle under the default's, missed for 530 (104.00 against
//   100.32); the controls at most 0.5 mm a window after 600, held. Stopped there under the lead's rule (a miss of 1-6):
//   `pour` (bound 7, lost bodies) and `cost` (bound 8) not run; no retry.
//
// Added 2026-12-05 after the lead's ruling on bound 6 (missed, 0 of 8, recorded as written; no replacement): `pour` and
// `cost` run as logged figures (lost bodies still bounded at 0), and a trace, stated before its first run:
//
// trace: the `tables` alone World again (the same pick, the same 12 tables, both rules, 2,400 steps, World.read() every
//   10 steps as there), its last step's contact buffers and the bodies read after every step (reads only). Check: each
//   table's |d| per window reproduces `tables` to 0.01 mm, or the difference is reported. Per table and step, for each
//   contact of the table with the terrain:
//     key persistence: the same key (child and triangle feature) among the table's terrain contacts the step before;
//     kept: its anchors bit-equal to that contact's (else taken fresh this step), and why not: a fresh key, or the
//       previous bit clear, or other; anchor age: steps since its anchors were last taken fresh;
//     the stick bit as the step left it; the force rule's bit (λ_n < 0, |λ_t| < 0.99 μ|λ_n|); the default rule's bit
//       recomputed: inside the cone (|λ_t| < (1 − 1e-4) μ|λ_n|) and |C_t| < 1e-5 m, else the bit before (C_t =
//       P_t(d_end) − α P_t(d_start), d the anchor points' separation at the step's end and start poses, P_t onto the
//       contact plane: the dual's Taylor C with exact rotations; checked against the default run's own bits);
//     |λ_t| / μ|λ_n|, |C0_t|, and the slope of the manifold's normal from vertical (the local slope under the point).
//   Shares are |λ_n|-weighted. Per 100-step chunk and table: path Σ|d| and turn Σθ, the shares at the cone (|λ_t| ≥
//   0.99 μ|λ_n|), stuck (as left), force-rule and recomputed default bits, kept, not kept by reason, kept with |C0_t|
//   ≥ 1 mm, the mean anchor age, the load-weighted slope and the largest slope of a loaded point (over 1% of the
//   load). For 1166 and 224 with the option, per 600-step window the five steps of largest |d| with every loaded
//   contact.
//   The lead's four cases for 1166 (worse than the default in every window) and 224 (worse late, 1,800-2,400), judged
//   over the steps where the table moves more than 1e-5 m, with the option:
//     (i) fresh keys: at least half the load on contacts not kept, and at least half of that on fresh keys (then what
//       makes the key change: the triangle, the feature or the child, from the keys before and after);
//     (ii) at the cone on a slope: at least half the load at the cone, and the load-weighted slope over atan 0.6 =
//       31.0° (correct behaviour: the bound was wrong for that table); at the cone on a slope under 31.0° is not (ii);
//     (iii) the option's kept anchors pull: at the five largest steps of a window, at least half the load on contacts
//       kept 60 steps or more with |C0_t| ≥ 1 mm, or released (not kept, the previous bit clear) after such an age;
//     (iv) something else (said what, from the readout).
//   Predictions: 1166 (i): #366's trace found its top's heaviest point switching between two triangles with fresh
//   keys; the triangle part of the key changes, the child's (the top) does not. 224 (iii): it held to 1.55 mm over
//   1,200-1,800 and then moved 31.3 mm, which reads as tangential offsets built under kept anchors until the cone,
//   then a release; the slope under it under 31.0°. Not confident in either (about even against (iv)).
//   The five that hold only from 1,800 (260, 1754, 530, 1112, 998), over 600-1,800 with the option, my guess: still
//   settling from being placed, as the 12° slab was: Σ|d| per chunk falling at least 10× from the first chunk after
//   600 to the last before 1,800, the turn a large part early (over 1° a chunk in the first), not a steady creep (a
//   steady rate then a sudden stop would be a lock that ended).
//
// Added 2026-12-05 after trace's first run, before its second (the one rerun):
//   Readout errors in the first run, corrected here (the first run's other figures stand):
//     - Σθ, the sum of per-step turns 2 acos|q0·q1|, is f32 noise: about 0.04° a step for a still body (the step turns
//       printed 0.000, 0.017, 0.023, 0.040, 0.047°), so 1.5-2.9° per 100 steps whatever the body did. Replaced by the
//       net turn over each chunk (start to end), and its axis's angle from vertical (a turn about the normal is a yaw).
//     - Σ|d| sums per-step moves, jitter included (998: 4.5-6.9 mm per 100 steps against 2.04 mm net over 600-1,200).
//       The net move over each chunk is added beside it.
//     - Step 1's start poses were read before the first upload (NaN): taken from the bodies' own poses now.
//   Added readouts: per contact its tangential penalty (the larger of pen.y, pen.z) and |λ_t|; per window for 1166
//   and 224 with the option, the fresh-key events by what changed against the same child's keys the step before (the
//   triangle, bits 5-21; the feature, bits 0-4; both); a per-step listing of every loaded contact (child, triangle,
//   feature, kept or why not, age, λ_n, |λ_t| / μ|λ_n|, the tangential penalty, |C0_t|) for 1166 over steps
//   1,150-1,185 and for 224 over 2,240-2,260, with the child's keys the step before when a key is fresh.
//   What the first run showed, which these predictions follow: 1166 keeps 91% of its load's anchors and is 98% stuck
//   with 2% at the cone, yet moves; its heaviest point (child 0, about 250 N, 70% of the load) is 9 steps old at each
//   of the five largest steps with |C0_t| 1.2 mm and |λ_t| 1% of μ|λ_n|. 224's late motion: one child-0 point at the
//   cone, re-anchored each step, beside kept points with |C0_t| up to 5.5 mm at 13-18% of the cone.
//   Predictions (the reference's β 1e4 ramps a friction penalty by 1e4 |C| an iteration, so a row slipping 0.1 mm a
//   step stays soft, and λ_t, warm-started at αγ = 0.989, needs a slip every step to keep its size):
//     1166: its heaviest point's key changes every 8-12 steps, the triangle alternating between two values (child and
//       feature the same), and its anchors are re-taken at each change; between changes its tangential penalty stays
//       under 1e3 and its |λ_t| under 5% of μ|λ_n| while |C0_t| grows by the body's move. That is (i) in a periodic
//       form: a contact-identity problem on that terrain (the point sits where two triangles meet).
//     224, late: the point at the cone has a tangential penalty at least 10× each kept point's: the tangential load
//       goes to the stiffest point, which slides, while the soft kept points hold little: (iv).
//     The five, over 600-1,800, the net move per 100 steps: settling, falling at least 10× from the first chunk after
//       600 (or after a slide inside 600-1,200) to the last before 1,800, for at least 4 of 5.
//
// Results (2026-12-05, M4 Max; docs/FINDINGS.md "`stickByForce` on the GPU", additions of the same date):
//   pour (logged; lost bounded): lost 0, held. The default reproduces #362 (1,823 and 584 over 600-1,200; 516 > 10 mm
//     over 1,800-2,400). With the option, > 1 mm per window 721, 577, 545, 514 (default 1,823-1,872): under half,
//     held. > 10 mm 131, 83, 63, 51 (default 584, 527, 516, 488): under a fifth MISSED in 600-1,200 (22%), held after.
//     > 100 mm 8, 8, 5, 6 (default 11, 7, 9, 7), largest 2,683 mm in 600-1,200: about as many, held. KE median per
//     window 4.12, 0.603, 0.468, 0.351 J (default 0.494, 0.420, 0.606, 0.131): under the default's MISSED in three of
//     four windows. Deep counts (C0_n < −0.05 m) 3, 2, 1, 1, 1 (default 6, 6, 4, 4, 4), none under −0.10 m in either:
//     within 2× MISSED from step 1,800 (fewer, 1 against 4).
//   cost (logged): 3 runs, every A/A within 1% (1.005, 0.999, 1.001), so all count; with / without 1.014, 0.986,
//     0.988: outside 1% in all three, in both directions; the expectation 0.99-1.01 MISSED. No other GPU process ran
//     during the runs; load averages 12-20 (CPU).
//   trace, first run: reproduces `tables` to 0.01 mm. The default rule recomputed equals the default run's bit on
//     109,786 of 110,468 loaded contact-steps (99.4%); the |P_t(d_start)| check against |C0_t| printed NaN (not
//     available). Its Σθ and Σ|d| readouts were wrong (above).
//   trace, rerun: reproduces `tables` to 0.01 mm. Against the predictions:
//     1166: its heaviest point's key changes every 10-11 steps, held; the triangle alternating between two values
//       (46836 and 47350), held; the feature the same, MISSED (28 and 29: both fields change; fresh-key events 'both'
//       107, 59, 58 a window, 'the feature' 5, 59, 58); re-taken at each change, held; penalty under 1e3 (5-190 against
//       2.2e3-5.5e3 on the other points), |λ_t| under 5% of μ|λ_n| (0.000-0.012), |C0_t| growing by the body's move
//       (0.09 to 1.24 mm over steps 1,170-1,173 as the body moved 1.33 mm), held. Not predicted: the table rocks on a
//       10-11-step cycle between 3 loaded points and 8; the lifted points have no load, so the force rule clears their
//       bit, and each landing re-anchors them; it turns 1.1-1.4° per 100 steps about an axis 7° from vertical (a yaw)
//       around its one point kept since step 1, as the default does (1.0-1.2°).
//     224: (iv) by the stated tests over 600-1,200 and 1,800-2,400, (iii) over 1,200-1,800, where it held (1.55 mm). The
//       point at the cone with a penalty at least 10× each kept point's: MISSED as written (3.3e3 against 2.4e2-5.6e2,
//       13.8× at step 2,240 falling to 5.9× at 2,260).
//     The five: net move per 100 steps falling at least 10× over 600-1,800 for 4 of 5, held (1754 155×, 530 53×, 1112
//       42×, 260 13× after its slide at 600-700; 998 7.6×). The first run's "turn over 1° in the first chunk", judged
//       with the corrected net turn: only 260 (0.89°), MISSED.
//
// Added 2026-12-05 after the lead's second ruling (the pour's kinetic energy), stated before `energy` and `seeds` first
// ran (the commit that adds them precedes their runs):
//
// energy: the pour of 2,000 (seed 2000, the page's: the same placement as buildCompounds, rebuilt here so other seeds
//   can be placed) to step 3,000, World.read() every 10 steps to 600 and every step after (as #360's probe), four
//   Worlds: default; stickByForce; stickByForce and stepStartArms; stepStartArms alone (#360's control, again). seeds:
//   seeds 2001 and 2002, default and stickByForce. Per run:
//   - #362's window table (> 1, > 10, > 100 mm, with the largest move's body) and the total KE sampled every 10th
//     step (median, largest, and its step), as `pour`, plus the largest of every step; for the largest 10th-step
//     sample, the three compounds with the most KE (KE, |v|, |ω|). Lost bodies at step 3,000.
//   - Per-body speeds: per 10th-step sample, the per-body median and 95th percentile of |v|, the median |ω|, the top
//     5 bodies' share of the total KE and the total without them; per window the median of each over its samples; and
//     at steps 900, 1,500, 2,100 and 2,700 the median, 95th and 99th percentile and largest |v|.
//   - The compounds gaining more than 1 J in one step after step 600 (#360's count: 24 in the default).
//   - #360's event readout for the five largest one-step gains, each window's largest mover and the two bodies
//     holding each window's largest sample: that body's largest one-step gain, its class by #360's rule (fixed there:
//     (a) the group's energy rising by more than 0.5 J and 1% of its KE over the step and the spin by more than 10
//     rad/s; (b) not rising so; (c) off the terrain or in flight; (d) rising without the spin jump), steps −3 to +3,
//     and its KE every 20 steps over its window.
//   Checks: the default reproduces #360 (largest moves 397.4, 1,024.8, 949.8 mm over 600-2,400; 24 compounds over
//   1 J; largest one-step gain +509 J); stepStartArms alone reproduces #360's control (> 100 mm 13, 10, 8, 2; largest
//   gain +9.2 J, the five largest all (b)); the stickByForce run reproduces `pour`'s table (721, 131, 8 over
//   600-1,200, the largest 2,683.2 mm; KE samples 4.12 J median and 976 J largest), or the difference is reported
//   (`pour` read every 10 steps throughout; #360 found that cadence change left the default's trajectory alone).
// Predictions:
//   1. The 976 J sample and the 2,683 mm move are one event: one compound (a table or a chair, with at most one
//      neighbour) holds at least 80% of the sample, mostly as spin (|ω| over 10 rad/s), and it, or its neighbour, is
//      the 2,683 mm mover. Its class: (d), as #360's table 374 and chair 1398 (the group gains energy while the spin
//      rises under 10 rad/s a step), my guess; (a) if it spins up in one step.
//   2. Not the option's: the trajectory's. With stickByForce and stepStartArms, the five largest gains all (b) and
//      the largest one-step gain under 20 J (#360: stepStartArms removed every energy-gaining event). Compounds over
//      1 J in one step after 600: within 12-48 with the option at seed 2000 (the default's 24 within 2×). Over the
//      three seeds, the option's largest every-step KE sample above the default's in about half of the 12 windows
//      (between 3 and 9). The other reading (the option's): (a) or (d) events with stepStartArms too, or the option's
//      largest above the default's in at least 10 of 12 windows, or its count over 1 J at least twice the default's
//      at all three seeds.
//   3. The median: a few fast bodies, not many slightly faster ones. With the option the per-body median |v| is
//      lower than the default's in every window at every seed, and the 95th percentile lower too; in 600-1,200 at seed
//      2000 the top 5 bodies hold over half the total KE at the median sample, and the total without them is under
//      the default's.
//   4. (Code reading, no run.)
//
// Results (2026-12-05, M4 Max; docs/FINDINGS.md "`stickByForce` on the GPU", the kinetic-energy addition): lost 0 in
//   all eight Worlds. Checks held: the default reproduces #360 (397.4, 1,024.8, 949.8 mm; 24 over 1 J; +508.6 J);
//   stepStartArms alone reproduces #360's control (13, 10, 8, 2; +9.21 J; all (b)); the option reproduces `pour` (721,
//   131, 8; 2,683.2 mm; 4.12 J and 976 J).
//   1. Table 62 and chair 1086 hold 971 of the 976 J at step 670; they spin up together over steps 640-700 (1.7-2.2
//      rad/s a step), groups +162.9 J (step 666) and +124.5 J (step 667); 62 is the 2,683 mm mover. Class (d). Held:
//      one event, it or its neighbour the mover, (d), |ω| over 10. MISSED: one compound at least 80% (54%; the pair
//      99.5%); mostly as spin (rotation 40% and 50%).
//   2. Held: with stepStartArms too, all five (b), largest +3.49 J; over 1 J 16 at seed 2000 (default 24; seeds 2001
//      18 / 3, 2002 14 / 8); the option's largest every-step sample above the default's in 3 of 12 windows.
//   3. Held: per-body median |v| 0.12-0.13 mm/s with the option against 0.69-0.72 by default, and the 95th percentile
//      lower, in all 12 windows; top 5 share 97% in 600-1,200 at seed 2000; the total without them lower in all 12.
//
// Added 2026-12-06 (STE-3767, the owner's question whether the option can be the default): `tables2`, the single-table
// measurement again with a later window. Bound 6 above stays on record as written: MISSED, 0 of 8; this does not
// replace it, and its window (from step 600) is not moved. Stated before `tables2` first ran (the commit that adds it
// precedes its run):
//
// tables2: the same pick and the same alone World (12 tables on the pour's terrain from their step-600 poses, both
//   rules), run to step 4,800 instead of 2,400, positions every 100 steps.
//   Stopped, the criterion: a table has stopped at the first step (a multiple of 100) from which every later 100-step
//   chunk's net move, to step 4,800, is at most 0.1 mm (1 µm a step on average, a tenth of the default rule's 10 µm).
//   The window: steps 2,400-4,800, four windows of 600. Why 2,400: `trace` read the five tables that hold (260, 1754,
//   530, 1112, 998) at 0.02-0.15 mm net per 100 steps over 1,700-1,800 and falling (7.6-155× over 600-1,800), so the
//   slowest two (260 at 0.15, 998 at 0.08) should be under 0.1 a few hundred steps later; 2,400 leaves 600 steps
//   beyond 1,800 and is the end of what has been seen, so nothing in the window has been looked at.
//   Bound (mine, for those five only): with the option each has stopped by step 2,400 by the criterion, and moves at
//   most 0.5 mm in each of the four windows; by default each moves at least 3 mm in each of them (it read 5-24 mm a
//   window over 1,800-2,400).
//   Logged, no bound: 1166, 224, 1244 and the four controls. Predicted: 1166 has not stopped by 4,800 with the option
//   (its rocking cycle); 1244 stops between 2,400 and 4,800 (1.65 mm over 1,800-2,400 and falling); 224 has not (it
//   started moving again at 1,800); the controls have stopped by 2,400 with the option.
//   Check: the first four windows reproduce `tables` to 0.01 mm, or the difference is reported.
//   First run (2026-12-06, M4 Max, held steps 0 of 4,800): the bound MISSED, 4 of 5. With the option 260, 1754, 530 and
//   1112 stop at steps 1,800, 1,200, 1,300 and 900 and move at most 0.09 mm in any window after 2,400; 998 moves
//   0.03, 0.02, 0.03, 0.09 mm in those windows (inside the 0.5 mm half) but has one 100-step chunk of 0.119 mm, so by
//   the criterion it stops only at 4,600. By default each of the five moves at least 5.14 mm in every window (260 up
//   to 132.58, 1754 195.38 in the last): that half held. Logged: 1166 14.45, 4.14, 3.72, 1.82 mm with the option
//   (default 9.88, 2.31, 2.70, 3.42); "has not stopped by 4,800": the criterion reads step 4,600, with a 4.220 mm
//   chunk inside the window, so the reading is of the last 200 steps only. 1244 stops at 2,600: held. 224 has not
//   (15-18 mm a window; default 16-30): held. The controls stop at 700, 400, 400, 400: held; by default controls 2,
//   338 and 548 creep (0.7-1.2 mm per 100 steps). The first four windows reproduce `tables`.
//   `limit=0.003` (2026-12-06, the option with stickSlipLimit 3 mm; scripts/stick-default-gpu.ts `again`): 260, 1754,
//   530 and 1112 stop at 1,900, 1,000, 800 and 900 and move at most 0.10 mm a window after 2,400. 998 does NOT hold:
//   14.13, 14.07, 17.00, 14.39 mm a window (the option alone 0.03-0.09; the default 19.49-26.24). 1166 12.63, 1.75,
//   0.54, 1.10; 1244 stops at 2,300; 224 17-27 mm a window; controls stop at 100, 200, 200 and (548) 3,500, 548
//   moving 0.05-0.38 mm a window.

import { buildCompounds, COUNTS, DROP, groundHeight, groundHeights, JITTER, KINDS, MIX, PILE, PITCH, pileLayout, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
import { B_POS, B_ROT, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { advance, assertFewHeld } from './held-guard.ts';

const parts = process.argv.slice(2).filter((p) => !/^\d+$/.test(p));
const runs = Number(process.argv.slice(2).find((p) => /^\d+$/.test(p)) ?? 3);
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

type V = number[];
const WIN = 600, HALF = 64;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const median = (xs: ArrayLike<number>) => { const s = Array.from(xs).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 2) => f(x * 1000, d);
const label = (on: boolean) => (on ? 'stickByForce' : 'default');
// limit=<metres> (2026-12-06, scripts/stick-default-gpu.ts's `again`): the option is then stickByForce with that stickSlipLimit
const LIMIT = process.argv.slice(2).find((x) => x.startsWith('limit='))?.slice(6);
// ccd=dynamic (2026-12-06, STE-3760, scripts/dynamic-landings.ts `tables`): the option's arm also runs `ccd: true` and `ccdDynamic`
const CCD_DYNAMIC = process.argv.slice(2).includes('ccd=dynamic');
const option = (on: boolean): { stickByForce?: true; stickSlipLimit?: number; ccd?: true; ccdDynamic?: true } => (on ? { stickByForce: true, ...(LIMIT === undefined ? {} : { stickSlipLimit: Number(LIMIT) }), ...(CCD_DYNAMIC ? { ccd: true as const, ccdDynamic: true as const } : {}) } : {});

const held = async (w: World) => { const s = await w.readContactStorage(); return `held steps ${s.heldSteps ?? '-'} of ${s.step}`; };
/** Steps from..to, reading every 10 steps (yielding: the overflow guard's storage grows from those readbacks). */
async function run(w: World, from: number, to: number, each?: (step: number) => Promise<void>) {
  for (let step = from; step <= to; step++) {
    w.step();
    if (step % 10 === 0) await w.read();
    if (each) await each(step);
  }
}
const positions = (pile: Body[]) => pile.map((b) => Array.from(b.position));

// ---- buffers (as scripts/table-creep-probe.ts) ---------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
type Pair = { a: number; b: number; n: V; lamN: number; points: { child: number; lamN: number; c0n: number }[] };
/** The last step's manifolds: pair, normal, each point's child, |λ_n| and stored C0_n. */
async function readPairs(world: World): Promise<Pair[]> {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), count = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, count) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const out: Pair[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    const points = [];
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < count; k++) {
      const wd = k * CONTACT_WORDS;
      // K_LAM's first word is λ_n; K_RA's fourth the key (the child in bits 22-25)
      points.push({ child: (cu[wd + K_RA + 3] >>> 22) & 15, lamN: Math.abs(cf[wd + K_LAM]), c0n: cf[wd + K_RB + 3] });
    }
    out.push({ a: mu[o], b: mu[o + 1], n: Array.from(mf.subarray(o + M_GEO, o + M_GEO + 3)), lamN: points.reduce((x, p) => x + p.lamN, 0), points });
  }
  return out;
}

// ---- tables (bound 6) ---------------------------------------------------------------------------------------------------

type Pick = { i: number; p: V; q: V; pourMove: number };
async function pick(): Promise<{ picked: Pick[]; controls: Pick[] }> {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)) });
  const built = buildCompounds(w, COUNTS.start, groundHeights());
  built.fill();
  const { pile, kinds, terrain } = built;
  const indexOf = new Map(pile.map((b, i) => [b.index, i]));
  try {
    let at600: V[] = [], rot600: V[] = [], ms: Pair[] = [];
    await run(w, 1, 1200, async (step) => {
      if (step === 600) {
        ms = (await readPairs(w)).filter((m) => indexOf.has(m.a) || indexOf.has(m.b));
        at600 = positions(pile);
        rot600 = pile.map((b) => Array.from(b.rotation));
      }
    });
    const at1200 = positions(pile);
    const up = new Map<number, { terrain: number; total: number; others: number }>();
    for (const m of ms) for (const [self, other, sign] of [[m.a, m.b, 1], [m.b, m.a, -1]] as const) {
      const i = indexOf.get(self);
      if (i === undefined || kinds[i] !== 'table') continue;
      const r = up.get(i) ?? up.set(i, { terrain: 0, total: 0, others: 0 }).get(i)!;
      const weight = Math.max(0, sign * m.n[1]) * m.lamN;
      r.total += weight;
      if (other === terrain.index) r.terrain += weight;
      else r.others = Math.max(r.others, m.lamN);
    }
    const rows = pile.map((_, i) => i).filter((i) => kinds[i] === 'table').map((i) => {
      const s = up.get(i);
      return { i, p: at600[i], q: rot600[i], pourMove: len(sub(at1200[i], at600[i])), alone: !!s && s.total > 0 && s.terrain >= 0.999 * s.total && s.others <= 1 };
    });
    const spaced = (list: typeof rows, n: number, taken: Pick[]) => {
      const out: Pick[] = [];
      for (const r of list) {
        if (out.length >= n) break;
        if ([...taken, ...out].every((o) => Math.hypot(o.p[0] - r.p[0], o.p[2] - r.p[2]) >= 3)) out.push(r);
      }
      return out;
    };
    const picked = spaced(rows.filter((r) => r.alone && r.pourMove > 0.01).sort((a, b) => b.pourMove - a.pourMove), 8, []);
    const controls = spaced(rows.filter((r) => r.alone && r.pourMove < 0.001), 4, picked);
    console.log(`pick, the default pour to step 1,200 (${await held(w)}): picked ${picked.map((r) => `${r.i} (${mm(r.pourMove, 1)} mm)`).join(', ')}; controls ${controls.map((r) => r.i).join(', ')}`);
    return { picked, controls };
  } finally {
    w.destroy();
  }
}

/** #366's alone World: the pour's terrain and the tables at the given poses, at rest; per table |d| per 600-step window to 2,400. */
async function alone(list: Pick[], on: boolean): Promise<number[][]> {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), maxBodies: list.length + 1, ...option(on) });
  try {
    const n = TERRAIN.samples;
    w.addHeightfield({ heights: groundHeights(), rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
    const bodies = list.map((r, k) => {
      const b = w.addCompound({ parts: [...KINDS.table], position: [0, 40 + 3 * k, 0], ...PILE })!;
      b.reset({ position: r.p as [number, number, number], rotation: r.q as Quat, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
      return b;
    });
    const at = new Map<number, V[]>([[0, positions(bodies)]]);
    await run(w, 1, 2400, async (step) => { if (step % WIN === 0) at.set(step, positions(bodies)); });
    console.log(`  (${label(on)}: ${await held(w)})`);
    return list.map((_, k) => [0, 600, 1200, 1800].map((w0) => len(sub(at.get(w0 + WIN)![k], at.get(w0)![k]))));
  } finally {
    w.destroy();
  }
}

if (want('tables')) {
  const { picked, controls } = await pick();
  const list = [...picked, ...controls];
  const off = await alone(list, false), on = await alone(list, true);
  console.log('tables alone on the pour\'s terrain from their step-600 poses, |d| per window (mm: 0-600, 600-1,200, 1,200-1,800, 1,800-2,400):');
  let holds = 0;
  list.forEach((r, k) => {
    const ok = on[k].slice(1).every((x) => x <= 0.001);
    if (k < picked.length && ok) holds++;
    console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: default ${off[k].map((x) => mm(x)).join(', ')}; stickByForce ${on[k].map((x) => mm(x)).join(', ')}${k < picked.length ? (ok ? ' (≤ 1 mm a window after 600)' : ' (OVER 1 mm in a window after 600)') : ''}`);
  });
  console.log(`bound 6: ${holds} of ${picked.length} picked tables at most 1 mm in each window after 600 with the option (bound: at least 6 of 8): ${holds >= 6 && picked.length === 8 ? 'held' : 'MISSED'}`);
}

// ---- trace (after the lead's ruling) --------------------------------------------------------------------------------------

type Pt = { key: number; child: number; rA: V; rB: V; c0t: number; lam: V; pen: V; stick: boolean };
type Mf = { a: number; b: number; n: V; mu: number; points: Pt[] };
/** The last step's manifolds with every point's anchors, C0, λ and stick bit. */
async function readFull(world: World): Promise<Mf[]> {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), count = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, count) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const out: Mf[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    const points: Pt[] = [];
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < count; k++) {
      const wd = k * CONTACT_WORDS, key = cu[wd + K_RA + 3];
      points.push({
        key: (key & ~STICK_BIT) >>> 0, child: (key >>> 22) & 15, stick: (key & STICK_BIT) !== 0,
        rA: Array.from(cf.subarray(wd + K_RA, wd + K_RA + 3)), rB: Array.from(cf.subarray(wd + K_RB, wd + K_RB + 3)),
        c0t: Math.hypot(cf[wd + K_PEN + 3], cf[wd + K_LAM + 3]), lam: Array.from(cf.subarray(wd + K_LAM, wd + K_LAM + 3)), pen: Array.from(cf.subarray(wd + K_PEN, wd + K_PEN + 3)),
      });
    }
    out.push({ a: mu[o], b: mu[o + 1], n: Array.from(mf.subarray(o + M_GEO, o + M_GEO + 3)), mu: mf[o + M_GEO + 3], points });
  }
  return out;
}
function qrot(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
type PoseT = { p: V; q: V };
const poseOf = (b: Float32Array, i: number): PoseT => ({ p: Array.from(b.subarray(i * BODY_FLOATS + B_POS, i * BODY_FLOATS + B_POS + 3)), q: Array.from(b.subarray(i * BODY_FLOATS + B_ROT, i * BODY_FLOATS + B_ROT + 4)) });
const turn = (q0: V, q1: V) => 2 * Math.acos(Math.min(1, Math.abs(q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3])));
const tangential = (v: V, n: V) => { const d = dot(v, n); return [v[0] - d * n[0], v[1] - d * n[1], v[2] - d * n[2]]; };

/** One loaded point of a table against the terrain, with what the trace derives. */
type Row = { key: number; child: number; w: number; lt: number; penT: number; ratio: number; stick: boolean; force: boolean; dflt: boolean; persisted: boolean; kept: boolean; why: 'kept' | 'fresh key' | 'bit clear' | 'other'; age: number; c0t: number; slope: number; prevAge: number };
type StepRec = { d: number; th: number; p: V; q: V; rows: Row[]; prevKeys: number[] };

async function traceAlone(list: Pick[], on: boolean) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), maxBodies: list.length + 1, ...option(on) });
  try {
    const n = TERRAIN.samples;
    const terrain = w.addHeightfield({ heights: groundHeights(), rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!;
    const bodies = list.map((r, k) => {
      const b = w.addCompound({ parts: [...KINDS.table], position: [0, 40 + 3 * k, 0], ...PILE })!;
      b.reset({ position: r.p as [number, number, number], rotation: r.q as Quat, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
      return b;
    });
    const alpha = (w.solver.params as unknown as { alpha: number }).alpha;
    const slots = bodies.map((b) => b.index), T = terrain.index;
    const recs: StepRec[][] = list.map(() => []);
    const prev: Map<number, { rA: V; rB: V; stick: boolean; age: number }>[] = list.map(() => new Map());
    let poses = await w.solver.readBodies().then((b) => [...slots, T].map((i) => poseOf(b, i)));
    // Before the first upload the records are not the bodies' yet: the tables' own poses (the terrain's from step 1)
    let first = poses.some((x) => !x.p.every(Number.isFinite));
    if (first) poses = [...bodies.map((b) => ({ p: Array.from(b.position), q: Array.from(b.rotation) })), poses[list.length]];
    const at = new Map<number, V[]>([[0, positions(bodies)]]);
    let checked = 0, agree = 0, c0worst = 0;
    for (let step = 1; step <= 2400; step++) {
      w.step();
      if (step % 10 === 0) await w.read();
      if (step % WIN === 0) at.set(step, positions(bodies));
      const [b, ms] = await Promise.all([w.solver.readBodies(), readFull(w)]);
      const now = [...slots, T].map((i) => poseOf(b, i));
      if (first) { poses[list.length] = now[list.length]; first = false; }
      const world = (pose: PoseT, r: V) => { const x = qrot(pose.q, r); return [x[0] + pose.p[0], x[1] + pose.p[1], x[2] + pose.p[2]]; };
      list.forEach((_, k) => {
        const rows: Row[] = [];
        const next = new Map<number, { rA: V; rB: V; stick: boolean; age: number }>();
        for (const m of ms) {
          const tableIsA = m.a === slots[k] && m.b === T, tableIsB = m.b === slots[k] && m.a === T;
          if (!tableIsA && !tableIsB) continue;
          const up = tableIsA ? m.n : m.n.map((x) => -x);
          const slope = (Math.acos(Math.max(-1, Math.min(1, up[1]))) * 180) / Math.PI;
          const iA = tableIsA ? k : list.length, iB = tableIsA ? list.length : k;
          for (const pt of m.points) {
            const old = prev[k].get(pt.key);
            const kept = !!old && old.rA.every((x, j) => x === pt.rA[j]) && old.rB.every((x, j) => x === pt.rB[j]);
            const age = kept ? old!.age + 1 : 0;
            next.set(pt.key, { rA: pt.rA, rB: pt.rB, stick: pt.stick, age });
            const ln = Math.abs(pt.lam[0]), lt = Math.hypot(pt.lam[1], pt.lam[2]);
            const ratio = ln > 0 ? lt / (m.mu * ln) : 0;
            // The default rule recomputed: C_t = P_t(d_end) − α P_t(d_start)
            const dEnd = sub(world(now[iA], pt.rA), world(now[iB], pt.rB)), dStart = sub(world(poses[iA], pt.rA), world(poses[iB], pt.rB));
            const tS = tangential(dStart, m.n), tE = tangential(dEnd, m.n);
            const ct = len([tE[0] - alpha * tS[0], tE[1] - alpha * tS[1], tE[2] - alpha * tS[2]]);
            const inCone = pt.lam[0] < 0 && lt < (1 - 1e-4) * m.mu * ln;
            const dflt = inCone ? ct < 1e-5 : (old?.stick ?? false);
            if (!on && ln > 0) { checked++; if (dflt === pt.stick) agree++; c0worst = Math.max(c0worst, Math.abs(len(tS) - pt.c0t)); }
            if (ln <= 0) continue;
            rows.push({
              key: pt.key, child: pt.child, w: ln, lt, penT: Math.max(pt.pen[1], pt.pen[2]), ratio, stick: pt.stick, force: pt.lam[0] < 0 && lt < 0.99 * m.mu * ln, dflt,
              persisted: !!old, kept, why: kept ? 'kept' : !old ? 'fresh key' : !old.stick ? 'bit clear' : 'other', age, c0t: pt.c0t, slope, prevAge: old?.age ?? -1,
            });
          }
        }
        recs[k].push({ d: len(sub(now[k].p, poses[k].p)), th: turn(poses[k].q, now[k].q), p: now[k].p, q: now[k].q, rows, prevKeys: [...prev[k].keys()] });
        prev[k] = next;
      });
      poses = now;
    }
    const windows = list.map((_, k) => [0, 600, 1200, 1800].map((w0) => len(sub(at.get(w0 + WIN)![k], at.get(w0)![k]))));
    console.log(`  (${label(on)}: ${await held(w)}${on ? '' : `; the default rule recomputed equals the bit on ${agree} of ${checked} loaded contact-steps; |P_t(d_start)| against |C0_t| at worst ${e(c0worst)} m`})`);
    return { recs, windows };
  } finally {
    w.destroy();
  }
}
const e = (x: number) => (Number.isFinite(x) ? x.toExponential(1) : String(x));
const pc = (x: number) => (Number.isFinite(x) ? `${(100 * x).toFixed(0)}%` : '-');

/** Load-weighted shares over a set of steps. */
function shares(steps: StepRec[]) {
  const rows = steps.flatMap((s) => s.rows);
  const W = rows.reduce((a, r) => a + r.w, 0) || NaN;
  const sh = (f: (r: Row) => boolean) => rows.filter(f).reduce((a, r) => a + r.w, 0) / W;
  const notKept = sh((r) => !r.kept);
  return {
    cone: sh((r) => r.ratio >= 0.99), stick: sh((r) => r.stick), force: sh((r) => r.force), dflt: sh((r) => r.dflt), kept: sh((r) => r.kept),
    notKept, fresh: sh((r) => r.why === 'fresh key'), bitClear: sh((r) => r.why === 'bit clear'), other: sh((r) => r.why === 'other'),
    stale: sh((r) => r.kept && r.age >= 60 && r.c0t >= 0.001), released: sh((r) => r.why === 'bit clear' && r.prevAge >= 60),
    age: rows.reduce((a, r) => a + r.w * r.age, 0) / W, slope: rows.reduce((a, r) => a + r.w * r.slope, 0) / W,
    maxSlope: Math.max(0, ...steps.flatMap((s) => { const t = s.rows.reduce((a, r) => a + r.w, 0); return s.rows.filter((r) => r.w > 0.01 * t).map((r) => r.slope); })),
  };
}
/** The net turn from q0 to q1 (degrees) and its axis's angle from vertical (degrees). */
function netTurn(q0: V, q1: V): [number, number] {
  // q1 q0⁻¹
  const [ax, ay, az, aw] = q1, [bx, by, bz, bw] = [-q0[0], -q0[1], -q0[2], q0[3]];
  const r = [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz];
  const v = Math.hypot(r[0], r[1], r[2]);
  return [(2 * Math.atan2(v, Math.abs(r[3])) * 180) / Math.PI, v > 0 ? (Math.acos(Math.min(1, Math.abs(r[1]) / v)) * 180) / Math.PI : NaN];
}
function chunkLine(steps: StepRec[], from: number, start: StepRec | undefined) {
  const s = shares(steps);
  const p0 = start?.p ?? steps[0].p, q0 = start?.q ?? steps[0].q, last = steps[steps.length - 1];
  const [nt, axis] = netTurn(q0, last.q);
  return `    ${from}-${from + steps.length}: net ${mm(len(sub(last.p, p0)), 3)} mm, turn ${f(nt, 3)}° (axis ${f(axis, 0)}° from vertical), path Σ|d| ${mm(steps.reduce((a, x) => a + x.d, 0))} mm; cone ${pc(s.cone)}, stuck ${pc(s.stick)} (force rule ${pc(s.force)}, default rule ${pc(s.dflt)}), kept ${pc(s.kept)}, not kept: fresh key ${pc(s.fresh)}, bit clear ${pc(s.bitClear)}, other ${pc(s.other)}; kept ≥ 60 steps with |C0_t| ≥ 1 mm ${pc(s.stale)}, released after ≥ 60 ${pc(s.released)}; age ${f(s.age, 0)}; slope ${f(s.slope, 1)}° (largest ${f(s.maxSlope, 1)}°)`;
}
const hex = (x: number) => `0x${(x >>> 0).toString(16)}`;

if (want('trace')) {
  const { picked, controls } = await pick();
  const list = [...picked, ...controls];
  const byId = new Map(list.map((r, k) => [r.i, k]));
  const off = await traceAlone(list, false), on = await traceAlone(list, true);
  console.log('trace: check against `tables` (|d| per window, mm):');
  for (const [k, r] of list.entries()) console.log(`  ${r.i}: default ${off.windows[k].map((x) => mm(x)).join(', ')}; stickByForce ${on.windows[k].map((x) => mm(x)).join(', ')}`);
  const atan = (Math.atan(0.6) * 180) / Math.PI;
  for (const id of [1166, 224, 260, 1754, 530, 1112, 998]) {
    const k = byId.get(id);
    if (k === undefined) { console.log(`table ${id}: not picked`); continue; }
    for (const [name, run] of [['default', off], ['stickByForce', on]] as const) {
      console.log(`table ${id}, ${name}, per 100 steps:`);
      for (let c = 0; c < 2400; c += 100) console.log(chunkLine(run.recs[k].slice(c, c + 100), c, c > 0 ? run.recs[k][c - 1] : undefined));
    }
    if (id !== 1166 && id !== 224) continue;
    for (let w0 = 600; w0 < 2400; w0 += WIN) {
      const steps = on.recs[k].slice(w0, w0 + WIN);
      const moving = steps.filter((s) => s.d > 1e-5);
      const s = shares(moving);
      const top = steps.map((x, j) => ({ x, step: w0 + j + 1 })).sort((a, b) => b.x.d - a.x.d).slice(0, 5);
      const t = shares(top.map((y) => y.x));
      const cases = [
        s.notKept >= 0.5 && s.fresh >= 0.5 * s.notKept ? '(i)' : '',
        s.cone >= 0.5 ? (s.slope > atan ? '(ii)' : 'at the cone under 31.0°, not (ii)') : '',
        t.stale + t.released >= 0.5 ? '(iii)' : '',
      ].filter(Boolean);
      console.log(`table ${id}, stickByForce, ${w0}-${w0 + WIN}: moving steps ${moving.length} of ${steps.length}; over them not kept ${pc(s.notKept)} (fresh key ${pc(s.fresh)}, bit clear ${pc(s.bitClear)}, other ${pc(s.other)}), cone ${pc(s.cone)}, slope ${f(s.slope, 1)}° (largest ${f(s.maxSlope, 1)}°, atan 0.6 ${f(atan, 1)}°); at the five largest steps kept ≥ 60 with |C0_t| ≥ 1 mm ${pc(t.stale)}, released after ≥ 60 ${pc(t.released)}: ${cases.join(', ') || '(iv) by these tests'}`);
      for (const { x, step } of top) {
        const fresh = x.rows.filter((r) => r.why === 'fresh key');
        const was = (r: Row) => { const near = x.prevKeys.filter((q) => ((q >>> 22) & 15) === r.child).map(hex); return near.length ? near.join(' ') : '-'; };
        console.log(`    step ${step}: |d| ${mm(x.d, 3)} mm, θ ${f((x.th * 180) / Math.PI, 3)}°; ${x.rows.map((r) => `[child ${r.child} key ${hex(r.key)} ${r.why}${r.why === 'kept' ? ` age ${r.age}` : r.prevAge >= 0 ? ` (was ${r.prevAge})` : ''} λn ${f(r.w, 1)} N ratio ${f(r.ratio, 3)} bit ${r.stick ? 1 : 0}/${r.dflt ? 1 : 0} |C0_t| ${mm(r.c0t, 3)} mm slope ${f(r.slope, 1)}°]`).join(' ')}${fresh.length ? `; the child's keys the step before: ${[...new Set(fresh.map((r) => `child ${r.child}: ${was(r)}`))].join('; ')}` : ''}`);
      }
      // Fresh-key events by what changed against the same child's keys the step before
      const changed = new Map<string, number>();
      steps.forEach((x) => { for (const r of x.rows) if (r.why === 'fresh key') { const was = x.prevKeys.filter((q) => ((q >>> 22) & 15) === r.child); const what = !was.length ? 'the child had none' : was.some((q) => ((q >>> 5) & 0x1ffff) === ((r.key >>> 5) & 0x1ffff)) ? 'the feature' : was.some((q) => (q & 31) === (r.key & 31)) ? 'the triangle' : 'both'; changed.set(what, (changed.get(what) ?? 0) + 1); } });
      console.log(`  fresh-key events ${[...changed].map(([w, c]) => `${w} ${c}`).join(', ') || 'none'}`);
    }
    // Per-step listing
    const [a0, a1] = id === 1166 ? [1150, 1185] : [2240, 2260];
    console.log(`table ${id}, stickByForce, every step ${a0}-${a1} (child/triangle/feature; λ_n N; ratio |λ_t|/μ|λ_n|; penalty_t; |C0_t| mm):`);
    const fk = (q: number) => `${(q >>> 22) & 15}/${(q >>> 5) & 0x1ffff}/${q & 31}`;
    for (let st = a0; st <= a1; st++) {
      const x = on.recs[k][st - 1];
      console.log(`    ${st}: |d| ${mm(x.d, 3)} mm; ${x.rows.map((r) => `[${fk(r.key)} ${r.why}${r.why === 'kept' ? ` ${r.age}` : ''} ${f(r.w, 0)} ${f(r.ratio, 3)} ${e(r.penT)} ${mm(r.c0t, 3)}]`).join(' ')}${x.rows.some((r) => r.why === 'fresh key') ? `; before: ${x.prevKeys.map(fk).join(' ')}` : ''}`);
    }
  }
}

// ---- pour (bound 7) -----------------------------------------------------------------------------------------------------

/** Linear and rotational kinetic energy of every compound (J). */
function kinetic(pile: Body[]): number {
  let e = 0;
  for (const b of pile) {
    const c = b.compound!, v = b.velocity, w = b.angularVelocity, q = b.rotation;
    // ω in the body's principal frame (q⁻¹ ω q)
    const [x, y, z, s] = [-q[0], -q[1], -q[2], q[3]], tx = 2 * (y * w[2] - z * w[1]), ty = 2 * (z * w[0] - x * w[2]), tz = 2 * (x * w[1] - y * w[0]);
    const wb = [w[0] + s * tx + (y * tz - z * ty), w[1] + s * ty + (z * tx - x * tz), w[2] + s * tz + (x * ty - y * tx)];
    e += 0.5 * c.mass * dot(v, v) + 0.5 * (c.moments[0] * wb[0] * wb[0] + c.moments[1] * wb[1] * wb[1] + c.moments[2] * wb[2] * wb[2]);
  }
  return e;
}

async function pour(on: boolean) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), ...option(on) });
  const built = buildCompounds(w, COUNTS.start, groundHeights());
  built.fill();
  const pile = built.pile;
  try {
    const at = new Map<number, V[]>();
    const ke: number[] = [];
    const deep: string[] = [];
    await run(w, 1, 3000, async (step) => {
      if (step % 10 === 0 && step > 600) ke.push(kinetic(pile));
      if (step % WIN === 0) {
        at.set(step, positions(pile));
        const c0 = (await readPairs(w)).flatMap((m) => m.points.map((p) => p.c0n));
        deep.push(`step ${step}: C0_n < −0.05 m ${c0.filter((x) => x < -0.05).length}, < −0.10 m ${c0.filter((x) => x < -0.1).length}, smallest ${mm(Math.min(...c0), 1)} mm`);
      }
    });
    const end = at.get(3000)!;
    const lost = end.filter((p) => !p.every(Number.isFinite) || Math.abs(p[0]) > HALF || Math.abs(p[2]) > HALF || p[1] < groundHeight(p[0], p[2]) - 1).length;
    console.log(`${label(on)} (${await held(w)}):`);
    console.log('  | Window | > 1 mm | > 10 mm | > 100 mm (largest) | KE per sample: median, largest |');
    console.log('  |---|---|---|---|---|');
    for (let w0 = 600; w0 < 3000; w0 += WIN) {
      const d = at.get(w0 + WIN)!.map((p, i) => len(sub(p, at.get(w0)![i])));
      const k = ke.slice(((w0 - 600) / 10), ((w0 + WIN - 600) / 10));
      console.log(`  | ${w0}–${w0 + WIN} | ${d.filter((x) => x > 0.001).length} | ${d.filter((x) => x > 0.01).length} | ${d.filter((x) => x > 0.1).length} (${mm(Math.max(...d), 1)} mm) | ${median(k).toExponential(2)} J, ${Math.max(...k).toExponential(2)} J |`);
    }
    console.log(`  deep counts: ${deep.join('; ')}`);
    console.log(`  lost at step 3,000: ${lost}`);
    return lost;
  } finally {
    w.destroy();
  }
}

if (want('pour')) {
  await pour(false);
  const lost = await pour(true);
  console.log(`bound 7: lost ${lost} with the option (bound: 0): ${lost === 0 ? 'held' : 'MISSED'}`);
}

// ---- cost (bound 8) -----------------------------------------------------------------------------------------------------

const COMPOUND_STORAGE = { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 16, staged: 4 } } as const;
async function falling(on: boolean): Promise<World> {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), storage: COMPOUND_STORAGE, ...option(on) });
  buildCompounds(w, COUNTS.start, groundHeights()).fill();
  return w;
}

if (want('cost')) {
  const per = 30, rounds = 5;
  console.log(`cost, M4 Max only: the falling 2,000 pour from step 30, ${rounds} rounds of ${per} steps per World, queue drained around each batch`);
  for (let r = 1; r <= runs; r++) {
    const worlds: [string, World][] = [['without', await falling(false)], ['with', await falling(true)], ['without again (A/A)', await falling(false)]];
    try {
      await advance(worlds.map(([, w]) => w), 30);
      const samples: number[][] = worlds.map(() => []);
      for (let k = 0; k < rounds; k++) for (const [j, [, w]] of worlds.entries()) {
        await gpu.queue.onSubmittedWorkDone();
        const t = performance.now();
        for (let i = 0; i < per; i++) w.step();
        await gpu.queue.onSubmittedWorkDone();
        samples[j].push((performance.now() - t) / per);
      }
      const ms = samples.map((s) => median(s));
      const counters = await Promise.all(worlds.map(([, w]) => w.solver.readCounters()));
      for (const [name, w] of worlds) await assertFewHeld(w, { share: 0.01, label: name });
      const aa = ms[2] / ms[0], ratio = ms[1] / ms[0];
      const counts = Math.abs(aa - 1) <= 0.01;
      console.log(`  run ${r}: without ${f(ms[0], 3)} ms/step, with ${f(ms[1], 3)}, again ${f(ms[2], 3)}; with / without ${f(ratio, 3)}, A/A ${f(aa, 3)}; contacts ${counters.map((c) => c.contacts).join(' / ')}; ${counts ? (Math.abs(ratio - 1) <= 0.01 ? 'counts, within' : 'counts, OUTSIDE') : 'does not count (A/A off by more than 1%)'}`);
    } finally {
      for (const [, w] of worlds) w.destroy();
    }
  }
}

// ---- energy (after bound 7; stated in the header before its run) -------------------------------------------------------

/** The page's placement (buildCompounds with fill()), its generator seeded with `seed` (2000 is the page's own pour). */
function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function areaTop(h: ArrayLike<number>, x: number, z: number, r: number): number {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
  let top = -Infinity;
  for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, h[i * n + j]);
  return top;
}
function placeSeeded(w: World, seed: number): { pile: Body[]; kinds: string[] } {
  const count = COUNTS.start, { columns, half } = pileLayout(count), n = TERRAIN.samples, heights = groundHeights();
  w.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
  const rand = seeded(seed), pile: Body[] = [], kinds: string[] = [];
  for (let k = 0; k < count; k++) {
    const per = columns * columns, layer = Math.floor(k / per);
    const x = (k % columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const z = Math.floor((k % per) / columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5], l = Math.hypot(...q) || 1;
    const b = w.addCompound({ parts: [...KINDS[MIX[k % MIX.length]]], position: [x, areaTop(heights, x, z, 0.8) + DROP + layer * PITCH, z], rotation: q.map((c) => c / l) as Quat, ...PILE });
    if (!b) throw new Error(`compound ${k} refused`);
    pile.push(b);
    kinds.push(MIX[k % MIX.length]);
  }
  return { pile, kinds };
}

const G = 9.81, FROM = 600, STEPS = 3000;
/** Per compound: |v|, |ω|, kinetic energy (linear and rotational, principal frame) and m g y. */
function captureAll(pile: Body[], p: Float64Array, v: Float64Array, wv: Float64Array, ke: Float64Array, pe: Float64Array) {
  pile.forEach((b, i) => {
    const c = b.compound!, pos = b.position, vel = b.velocity, w = b.angularVelocity, q = b.rotation;
    const [x, y, z, s] = [-q[0], -q[1], -q[2], q[3]], tx = 2 * (y * w[2] - z * w[1]), ty = 2 * (z * w[0] - x * w[2]), tz = 2 * (x * w[1] - y * w[0]);
    const wb = [w[0] + s * tx + (y * tz - z * ty), w[1] + s * ty + (z * tx - x * tz), w[2] + s * tz + (x * ty - y * tx)];
    for (let k = 0; k < 3; k++) p[3 * i + k] = pos[k];
    v[i] = len(vel);
    wv[i] = len(w);
    ke[i] = 0.5 * c.mass * dot(vel, vel) + 0.5 * (c.moments[0] * wb[0] * wb[0] + c.moments[1] * wb[1] * wb[1] + c.moments[2] * wb[2] * wb[2]);
    pe[i] = c.mass * G * pos[1];
  });
}
const quantile = (xs: ArrayLike<number>, q: number) => { const s = Array.from(xs).sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : NaN; };

async function energy(name: string, seed: number, extra: Record<string, unknown>) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), ...extra });
  const { pile, kinds } = placeSeeded(w, seed);
  const n = pile.length, T = STEPS - FROM + 1;
  // Per step from FROM (index step - FROM): every compound's KE, PE, |v|, |ω| and position
  const KE = new Float32Array(T * n), PE = new Float32Array(T * n), SP = new Float32Array(T * n), WS = new Float32Array(T * n);
  const P = new Float32Array(T * n * 3);
  const p = new Float64Array(3 * n), v = new Float64Array(n), wv = new Float64Array(n), ke = new Float64Array(n), pe = new Float64Array(n);
  const at = new Map<number, V[]>();
  try {
    for (let step = 1; step <= STEPS; step++) {
      w.step();
      if (step < FROM) { if (step % 10 === 0) await w.read(); continue; }
      await w.read();
      captureAll(pile, p, v, wv, ke, pe);
      const o = (step - FROM) * n;
      KE.set(ke, o); PE.set(pe, o); SP.set(v, o); WS.set(wv, o); P.set(p, 3 * o);
      if (step % WIN === 0) at.set(step, positions(pile));
    }
    const heldNote = await held(w);
    const keAt = (step: number, i: number) => KE[(step - FROM) * n + i];
    const eAt = (step: number, i: number) => KE[(step - FROM) * n + i] + PE[(step - FROM) * n + i];
    const pos = (step: number, i: number) => Array.from(P.subarray(3 * ((step - FROM) * n + i), 3 * ((step - FROM) * n + i) + 3));
    const total = (step: number) => { let s = 0; for (let i = 0; i < n; i++) s += keAt(step, i); return s; };
    const end = at.get(STEPS)!;
    const lost = end.filter((q) => !q.every(Number.isFinite) || Math.abs(q[0]) > HALF || Math.abs(q[2]) > HALF || q[1] < groundHeight(q[0], q[2]) - 1).length;
    console.log(`${name}, seed ${seed} (${heldNote}; lost at step 3,000: ${lost}):`);
    console.log('  | Window | > 1 mm | > 10 mm | > 100 mm (largest: body) | KE every 10th step: median, largest (step) | KE every step: largest (step) |');
    console.log('  |---|---|---|---|---|---|');
    const named = new Map<number, string>();
    for (let w0 = FROM; w0 < STEPS; w0 += WIN) {
      const d = at.get(w0 + WIN)!.map((q, i) => len(sub(q, at.get(w0)![i])));
      const big = d.indexOf(Math.max(...d));
      const s10: number[] = [], st10: number[] = [];
      for (let s = w0 + 10; s <= w0 + WIN; s += 10) { s10.push(total(s)); st10.push(s); }
      let maxAll = -1, maxStep = 0;
      for (let s = w0 + 1; s <= w0 + WIN; s++) { const t = total(s); if (t > maxAll) { maxAll = t; maxStep = s; } }
      const k10 = s10.indexOf(Math.max(...s10));
      console.log(`  | ${w0}–${w0 + WIN} | ${d.filter((x) => x > 0.001).length} | ${d.filter((x) => x > 0.01).length} | ${d.filter((x) => x > 0.1).length} (${mm(d[big], 1)} mm: ${big} ${kinds[big]}) | ${median(s10).toExponential(2)} J, ${s10[k10].toExponential(2)} J (${st10[k10]}) | ${maxAll.toExponential(2)} J (${maxStep}) |`);
      named.set(big, `largest move ${w0}–${w0 + WIN}`);
      // Who holds the largest every-10th sample
      const s = st10[k10], order = Array.from({ length: n }, (_, i) => i).sort((a, b) => keAt(s, b) - keAt(s, a)).slice(0, 3);
      console.log(`    the largest 10th-step sample (step ${s}, ${s10[k10].toFixed(1)} J): ${order.map((i) => `${i} ${kinds[i]} ${keAt(s, i).toFixed(1)} J (|v| ${f(SP[(s - FROM) * n + i], 2)} m/s, |ω| ${f(WS[(s - FROM) * n + i], 1)} rad/s)`).join('; ')}`);
      for (const i of order.slice(0, 2)) if (!named.has(i)) named.set(i, `holds the largest sample ${w0}–${w0 + WIN}`);
    }
    // Speed distribution: per sample (every 10th step) the per-body median and 95th percentile of |v| and median |ω|,
    // and the share of the total KE held by the 5 bodies with the most; per window the median of each over its samples
    console.log('  per-body speeds, the median over each window\'s 10th-step samples of: median |v|, 95th percentile |v|, median |ω|, the top 5 bodies\' share of the total KE, and the total KE without those 5:');
    for (let w0 = FROM; w0 < STEPS; w0 += WIN) {
      const med: number[] = [], p95: number[] = [], wm: number[] = [], top: number[] = [], rest: number[] = [];
      for (let s = w0 + 10; s <= w0 + WIN; s += 10) {
        const o = (s - FROM) * n, sp = SP.subarray(o, o + n), k = Array.from(KE.subarray(o, o + n)).sort((a, b) => b - a);
        const t = k.reduce((a, b) => a + b, 0), t5 = k.slice(0, 5).reduce((a, b) => a + b, 0);
        med.push(median(sp)); p95.push(quantile(sp, 0.95)); wm.push(median(WS.subarray(o, o + n))); top.push(t5 / t); rest.push(t - t5);
      }
      console.log(`    ${w0}–${w0 + WIN}: median |v| ${(1000 * median(med)).toFixed(2)} mm/s, 95th ${(1000 * median(p95)).toFixed(1)} mm/s, median |ω| ${median(wm).toFixed(4)} rad/s; top 5 share ${pc(median(top))}; total without them ${median(rest).toExponential(2)} J`);
    }
    for (const s of [900, 1500, 2100, 2700]) {
      const o = (s - FROM) * n, sp = SP.subarray(o, o + n);
      console.log(`    step ${s}: median |v| ${(1000 * median(sp)).toFixed(2)} mm/s, 95th ${(1000 * quantile(sp, 0.95)).toFixed(1)} mm/s, 99th ${(1000 * quantile(sp, 0.99)).toFixed(1)} mm/s, largest ${f(Math.max(...sp), 2)} m/s, total KE ${total(s).toFixed(2)} J`);
    }
    // Events (#360's: scripts/pour-unrest-probe.ts, its classes): per compound its largest one-step KE gain after FROM
    const best = new Float64Array(n).fill(-Infinity), bestStep = new Int32Array(n);
    for (let s = FROM + 1; s <= STEPS; s++) for (let i = 0; i < n; i++) { const g = keAt(s, i) - keAt(s - 1, i); if (g > best[i]) { best[i] = g; bestStep[i] = s; } }
    const over1 = Array.from(best).filter((g) => g > 1).length;
    const sumOver = (s: number) => { let a = 0; for (let i = 0; i < n; i++) { const g = keAt(s, i) - keAt(s - 1, i); if (g > 1) a++; } return a; };
    let maxPerStep = 0; for (let s = FROM + 1; s <= STEPS; s++) maxPerStep = Math.max(maxPerStep, sumOver(s));
    console.log(`  compounds gaining more than 1 J in one step after step ${FROM}: ${over1} (most in one step: ${maxPerStep})`);
    const classify = (i: number, s: number) => {
      const c = pos(s - 1, i), group = [i];
      for (let j = 0; j < n; j++) if (j !== i && len(sub(pos(s - 1, j), c)) <= 1.5) group.push(j);
      const before = group.reduce((a, j) => a + eAt(s - 1, j), 0), after = group.reduce((a, j) => a + eAt(s, j), 0);
      const keBefore = group.reduce((a, j) => a + keAt(s - 1, j), 0), dE = after - before;
      const dw = WS[(s - FROM) * n + i] - WS[(s - 1 - FROM) * n + i];
      const q = pos(s, i), off = Math.abs(q[0]) > HALF || Math.abs(q[2]) > HALF || q[1] < groundHeight(q[0], q[2]) - 1;
      const flying = group.length === 1 && q[1] - groundHeight(q[0], q[2]) > 1;
      const rises = dE > 0.5 && dE > 0.01 * keBefore;
      const cls = off || flying ? '(c) left the ground or the scene' : rises && dw > 10 ? '(a) spin and energy gain' : rises ? '(d) energy gain without a spin jump' : '(b) slide or roll';
      return `${cls}; the group of ${group.length} (it and the compounds within 1.5 m): energy ${before.toFixed(2)} → ${after.toFixed(2)} J (${dE >= 0 ? '+' : ''}${dE.toFixed(2)} J, kinetic before ${keBefore.toFixed(2)} J)`;
    };
    const line = (i: number, s: number) => {
      const q = pos(s, i), o = (s - FROM) * n + i;
      return `step ${s}: |v| ${f(SP[o], 3)} m/s, |ω| ${f(WS[o], 2)} rad/s, KE ${f(KE[o], 2)} J, PE ${f(PE[o], 2)} J, centre ${f(q[1] - groundHeight(q[0], q[2]), 3)} m above the ground at (${f(q[0])}, ${f(q[2])})`;
    };
    const top5 = Array.from({ length: n }, (_, i) => i).filter((i) => best[i] > 1).sort((a, b) => best[b] - best[a]).slice(0, 5);
    for (const i of top5) if (!named.has(i)) named.set(i, 'among the five largest gains');
    for (const [i, why] of named) {
      const s = bestStep[i];
      console.log(`  body ${i} (${kinds[i]}, ${pile[i].compound!.mass.toFixed(1)} kg; ${why}): largest one-step gain +${best[i].toFixed(2)} J at step ${s}: ${classify(i, s)}`);
      for (let d = -3; d <= 3; d++) if (s + d >= FROM && s + d <= STEPS) console.log(`    ${line(i, s + d)}`);
      // Its KE every 20 steps over its window, for the event's course
      const w0 = Math.max(FROM, Math.floor((s - 1) / WIN) * WIN), series: string[] = [];
      for (let t = w0; t <= Math.min(STEPS, w0 + WIN); t += 20) series.push(`${t} ${keAt(t, i).toFixed(1)}`);
      console.log(`    its KE (J) every 20 steps over ${w0}–${w0 + WIN}: ${series.join(', ')}`);
    }
  } finally {
    w.destroy();
  }
}

if (want('energy')) {
  await energy('default', 2000, {});
  await energy('stickByForce', 2000, { stickByForce: true });
  await energy('stickByForce and stepStartArms', 2000, { stickByForce: true, stepStartArms: true });
  await energy('default, stepStartArms', 2000, { stepStartArms: true });
}
if (want('seeds')) {
  for (const seed of [2001, 2002]) {
    await energy('default', seed, {});
    await energy('stickByForce', seed, { stickByForce: true });
  }
}

// ---- tables2 (2026-12-06; stated in the header before its run) ------------------------------------------------------------

if (want('tables2') && parts.includes('tables2')) {
  const END = 4800, CHUNK = 100;
  const { picked, controls } = await pick();
  const list = [...picked, ...controls];
  const runAlone = async (on: boolean): Promise<V[][]> => {
    const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), maxBodies: list.length + 1, ...option(on) });
    try {
      const n = TERRAIN.samples;
      w.addHeightfield({ heights: groundHeights(), rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
      const bodies = list.map((r, k) => {
        const b = w.addCompound({ parts: [...KINDS.table], position: [0, 40 + 3 * k, 0], ...PILE })!;
        b.reset({ position: r.p as [number, number, number], rotation: r.q as Quat, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
        return b;
      });
      const at: V[][] = [positions(bodies)];
      await run(w, 1, END, async (step) => { if (step % CHUNK === 0) at.push(positions(bodies)); });
      console.log(`  (${label(on)}: ${await held(w)})`);
      return at;
    } finally {
      w.destroy();
    }
  };
  const runsAt = [await runAlone(false), await runAlone(true)];
  const five = new Set([260, 1754, 530, 1112, 998]);
  let ok = 0;
  console.log('tables2, alone on the pour\'s terrain to step 4,800; |d| per 600-step window (mm), windows 0-600 … 4,200-4,800; stopped by the criterion (every later 100-step net move ≤ 0.1 mm):');
  list.forEach((r, k) => {
    const out = runsAt.map((at) => {
      const chunks = at.slice(1).map((p, c) => len(sub(p[k], at[c][k])));
      let stopped = chunks.length;
      while (stopped > 0 && chunks[stopped - 1] <= 1e-4) stopped--;
      const windows = Array.from({ length: END / WIN }, (_, i) => len(sub(at[(i + 1) * 6][k], at[i * 6][k])));
      return { windows, stopped: stopped * CHUNK, last: Math.max(...chunks.slice(-24)) };
    });
    const [d, o] = out;
    let verdict = '';
    if (five.has(r.i)) {
      const held5 = o.stopped <= 2400 && o.windows.slice(4).every((x) => x <= 5e-4) && d.windows.slice(4).every((x) => x >= 3e-3);
      if (held5) ok++;
      verdict = held5 ? ' [bound held]' : ' [bound MISSED]';
    }
    const st = (x: { stopped: number }) => (x.stopped >= END ? 'not by 4,800' : `step ${x.stopped}`);
    console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: default ${d.windows.map((x) => mm(x)).join(', ')} (stopped: ${st(d)}; largest 100-step move over 2,400-4,800 ${mm(d.last, 3)}); stickByForce ${o.windows.map((x) => mm(x)).join(', ')} (stopped: ${st(o)}; largest 100-step move over 2,400-4,800 ${mm(o.last, 3)})${verdict}`);
  });
  console.log(`tables2 bound (the five that hold): ${ok} of 5 stopped by 2,400 with the option, at most 0.5 mm in each window after, and at least 3 mm a window by default: ${ok === 5 ? 'held' : 'MISSED'}`);
}

process.exit(0);
