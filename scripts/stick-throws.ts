// STE-3767, the throws of stickByForce: is the compounds page as shipped throwing bodies, why the option throws, and
// what follows. Headless Dawn and the CPU reference on the M4 Max only: nothing here says anything about an M1 or a
// GTX 1080. Follows docs/FINDINGS.md 2026-12-06 "`stickByForce` as a default" (#386), which found the option alone
// throwing bodies as they land and measured an opt-in `stickSlipLimit`.
//
//   node --experimental-transform-types --no-warnings scripts/stick-throws.ts [compounds] [bridge] [bridge2] [brick] [brick2] [brick3] [brick4] [brick5] [push] [push2] [brick6] [brick7]
//
// Parts, criteria and predictions, each written before its run (the commit that adds it precedes the run).
//
//   compounds  the public compounds page since #379 runs PAGE_OPTIONS (examples/compounds-scene.ts): stepStartArms and
//              stickByForce, both on. #386's 976 J sample against 76 J was stickByForce ALONE (its builder used
//              worldOptions and no stepStartArms; a fact of that script, not a measurement here). Here: the page's
//              World (worldOptions, the pour filled before the first step, as the page does) under four settings:
//              both off; stickByForce alone (#386's); the page (both on); the page with stickSlipLimit 0.003. Five
//              pours each: the page seeds its pour by its count, so the counts 1,990, 1,995, 2,000 (the page's
//              start), 2,005 and 2,010 are five different pours of about the same size. 2,400 steps (40 s, as
//              tests-gpu/compounds-page-options.gpu.test.ts), body records read every 5 steps.
//              Criteria, fixed here. Settled is from step 600 (that test's). THROWN: a compound whose linear speed
//              is over 3 m/s at any sample from step 600 (a 0.46 m free fall; #386 read the default's fastest body
//              over 300-900 at 1.44 m/s and the option's at 5.08). LOST: not finite, over 1 km from the origin, or
//              under y −50. Per run also: the largest kinetic-energy sample and the fastest body from step 600, the
//              largest angular speed from step 600 (the page test's bound is 15 rad/s), compounds over 1.5 m/s from
//              600, and compounds moving over 1 mm over the last 600 steps.
//              Predicted: both off: no compound thrown in any pour, largest sample under 200 J. stickByForce alone:
//              a compound thrown in at least 2 of 5 pours and a largest sample over 300 J in at least 2. The page
//              (both on): none thrown in at least 4 of 5 pours and the largest sample within 3× of both off's in at
//              least 4 (the 976 J event is one of #360's spin-ups, which stepStartArms removes; about 65%). The
//              page with the 3 mm limit: none thrown in any pour; moving count within 30% of the page's in at least
//              4 of 5. Nothing lost under any setting.
//
// Added 2026-12-06 while `compounds` ran, before `bridge` ran:
//   bridge     why the option throws, in the CPU reference: the Bridge (src/avbd3d/ref/scenes.ts; #386: 3 boxes off
//              the deck in 14 of 20 runs with the option, none by default, none at 50 iterations), run 0 (as built),
//              default and option, 1,200 steps.
//              The measure: friction's work. For every contact, every step, the tangential rows' work on the pair,
//              W = −(λ_1 ΔC_1 + λ_2 ΔC_2), where λ is the step's final force and ΔC the anchors' relative move
//              along the tangents over the step (world anchors at the step's end minus at its start, the poses
//              saved by this script). Coulomb friction only takes energy from relative sliding: W ≤ 0. W > 0 is a
//              contact pushing its bodies along the way they slide: a spring paying back, which friction cannot do.
//              Per contact-step also: whether its anchors were kept (the bit set at the step's start), the kept
//              offset |C0_t|, the tangential penalty, λ_n, |λ_t| / (μ|λ_n|) (1 is the cone clamp), and its age (steps
//              since its feature key appeared in its manifold).
//              Readouts per rule: the sum of positive W and of negative W over 0-300, 300-600, 600-1,200; the
//              positive W split by kept / fresh and by age under 30 / from 30; the ten contact-steps with the
//              largest W, in full. Each box's mechanical energy (kinetic + m g z) per step: the ten largest
//              one-step gains. For each box that ends under z 3 with the option: the last step it has a loaded
//              contact, the positive W it took part in over the 120 steps before, and its largest such contact-step.
//              The hypothesis to test: a contact that stuck by force during a landing keeps anchors from a moment
//              when the bodies were still moving; the offset is paid back as a spring push when the normal force
//              rises (the cone, μ|λ_n|, is what bounds it).
//              Predicted (about 55% that the hypothesis is the cause): the option's positive W over 0-1,200 is at
//              least 5× the default's; at least 80% of the option's positive W is on kept anchors with an offset
//              over 1 mm; at least 7 of its ten largest are on contacts under 30 steps old, and in at least 7 the
//              force is inside the cone (ratio under 0.99: the clamp is not what applies); each fallen box takes
//              part in a contact-step of at least 0.5 J of positive W in the 120 steps before it leaves (0.5 J is a
//              1 kg box at 1 m/s). If instead the positive W is small beside the boxes' energy gains (under a tenth
//              of the ten largest gains), the cause is elsewhere (the normal rows, or the planks' joints) and this
//              part says so.
//
// `bridge` outcome (2026-12-06): the hypothesis does not hold on the Bridge. Positive W over 0-1,200: the default
// 10.728 J, the option 9.817 J ("at least 5×": MISSED; it is less). 42% of the option's is on kept anchors with an
// offset over 1 mm (4.146 J; "at least 80%": MISSED). Its ten largest: 8 under 30 steps old and 9 inside the cone
// (both held), the largest 0.088 J. The fallen boxes (43, 44, 45: the top three of the five-high column at the boxes'
// −x end) take part in 0.001 J of positive W in the 120 steps before they leave at step 352 ("at least 0.5 J":
// MISSED), and their largest one-step energy gain there is 0.1-0.5 J. The boxes' largest gains (15 J, steps 71-74)
// are the landing's bounce under both rules. So the "instead" clause applies: friction's payback is under a tenth of
// those gains, nothing kicks the three boxes, and they leave 280 steps after the landing. It is not a throw.
//
// Added 2026-12-06 after `bridge` ran, before `bridge2` ran:
//   bridge2    what the column does. A block h tall on a base w on a slope θ with friction μ topples before it slides
//              when w / h < μ and tan θ > w / h. Here μ 0.5 (slides past 26.57°); the top three boxes as one block
//              have w / h = 1/3 (topple past 18.43°), the top four 1/4 (14.04°), all five 1/5 (11.31°). A contact
//              that creeps (the default's: fresh anchors every step) lets a tall column shear slowly instead.
//              Both rules, run 0, every 10 steps over 100-400, for the column (boxes 41-45, bottom to top) and the
//              plank carrying box 41 (its largest |λ_n| contact): the plank's slope along x; each box's tilt from
//              vertical; each box's x relative to the box below (and box 41's relative to the plank, along the
//              plank). And the plank's slope at steps 200, 300 and 350 at 50 iterations (`bridgeyard`'s refinement),
//              both rules.
//              Predicted (about 50%): with the option at 10 iterations the plank under the column slopes over 14°
//              somewhere in 200-350 and the upper boxes tilt as a block (a tilt over 10° before step 352, with under
//              10 mm of sliding between them before the tilt passes 5°): it topples, as a stuck column on that
//              slope should. By default the same plank slopes within 2° of the option's at step 200, and the column
//              shears instead: over 20 mm of sliding between some pair by step 350 with every tilt under 5°. At 50
//              iterations the plank slopes under 11.31° at all three steps under both rules (the deck sags less), so
//              no column should topple there. If so, the Bridge at 10 iterations is not the option throwing: it is
//              the option holding a column that the 10-iteration deck tips, where the default's creep lets it shear.
//
// `bridge2` outcome (2026-12-06). At 10 iterations the deck bounces the column: box 41's height runs 5.9 → 8.6 → 6.9
// → 8.6 m over steps 100-350 and it is on no plank over 120-170 (in flight), under both rules; the plank's slope runs
// −2.6° to −13.9°. "Slopes over 14° in 200-350 with the option": MISSED (10.73° at most; 13.09° at 190). The upper
// four boxes (42-45) do tilt as a block with the option: 2-4° at step 100, 11-13° at 170 (the end of the flight),
// 16-18° at 200, 23-25° at 220, down at 290-330: past the block's tipping angle (four boxes on box 41: atan(0.5/2) =
// 14.04°) and over. "Under 10 mm of sliding between them before the tilt passes 5°": MISSED as measured (30-55 mm),
// but that readout is the boxes' centres along x, which a tilt alone moves by sin(tilt) × 1 m (208 mm at 12°): it
// does not tell sliding from tilting, a readout fault of mine. By default the same block tilts to 11.6-12.8° at step
// 200, under 14.04°, and rocks back (1° by 280): "the default's plank within 2° at step 200": held (−10.46° against
// −9.63°); "shears instead, every tilt under 5°": MISSED (it tilts too, 12.8°, and comes back; by that same readout
// fault nothing here measures shear). At 50 iterations the plank slopes 3.3-6.0° at the three steps, box 41 stays at
// 8.95-9.41 m (no bounce) and no tilt passes 1.9° under either rule: held.
// So the Bridge is not a throw and not friction paying back. The 10-iteration deck throws the column 2.7 m up; it
// lands rocking; with the option the block's rock peaks 5° higher (already 2-4° against 0.6-1° at step 100, after
// the first landing on a 10° plank) and passes its tipping angle, which the default's misses by 1.2°. A marginal
// event on a deck that the converged solve does not bounce.
//
// Added 2026-12-06 after `bridge2` ran, before `brick` ran:
//   brick      the GPU Pyramid's thrown brick (#386: playground Pyramid, option alone; slot 113, row 13, passing 5,
//              10, 25, 50 mm from built at steps 63, 63, 64, 66; 53 mm at 600). Built as the playground builds it,
//              run 0, the option and the default. Pass 1: the brick furthest from built at 600 with the option and
//              the step T it first passes 5 mm. Pass 2 (fresh builds; the GPU repeats itself): steps T−8 to T+6,
//              each step for that brick under each rule: its horizontal velocity and the step's change in it; and
//              every contact on it from the step's contact records: the other body, the normal's horizontal part,
//              λ_n, |λ_t| / (μ|λ_n|), the stick bit, the tangential penalty, and the anchors' separation along the
//              plane at the step's end from the poses (the offset a kept anchor carries into the next step).
//              Accounting: the horizontal velocity change the normal rows alone would give, dt Σ(λ_n n_h) / m, and
//              the most the friction rows could give, dt Σ|λ_t| / m, beside the change measured.
//              The hypothesis (the lead's): a contact that stuck by force as the brick landed keeps anchors from a
//              moment the bodies were moving, and the offset is paid back when the normal force rises. After the
//              Bridge I give it about 40%.
//              Predicted if it holds: in the step with the brick's largest gain of horizontal speed (over 0.3 m/s)
//              the normal rows account for under 30% of it and the friction rows' bound covers it; a contact on
//              the brick is stuck at the start of that step with its anchors 3-10 mm apart at the end of the step
//              before (#386: a 3 mm limit removes the throw, 10 mm does not), under 5 steps old, with a λ_n over ten
//              times the brick's weight (a landing) and its friction inside the cone; by default the same brick's
//              largest one-step gain over these steps is under a third of the option's. If instead the normal rows
//              account for over 70% (a side face pushing), the hypothesis fails here too and this part says so.
//
// `brick` outcome (2026-12-06, GPU). Slot 113 (row 13) falls at 10.3 m/s with no horizontal speed. With the option
// it touches at step 63, on slot 112 ALONE (four new contacts, two loaded at 10-11× its weight, depths 7 and 22 mm,
// two open: 112 is not level), and gains 0.744 m/s sideways in that one step; the normal rows give 0.000 of it
// (their normals are vertical) and the friction rows' bound is 0.744: all of it is friction ("normal rows under
// 30%" and "the friction bound covers it": held; "λ_n over ten times the weight" and "inside the cone" (0.41-0.43):
// held). But the contacts are NEW in that step, not stuck at its start, with no kept anchor: "a contact stuck at the
// start with anchors 3-10 mm apart, under 5 steps old": MISSED. The hypothesis fails at this brick as well: no
// stored offset is paid back. Step 64 adds 0.446 m/s, 0.316 of it from the normal rows, 112's face now tilted
// (normal (−0.051, 0.006, 0.999)), and the brick is 32 mm out; it meets slot 111 only at step 65. By default the
// same brick touches a step later (step 64, 75 mm lower), on slots 111 and 112 together (eight contacts, all
// loaded, depths 9-11 mm), and its largest one-step gain is 0.289 m/s ("under a third of the option's": MISSED,
// 0.39). A brick landing at 10 m/s on one tilted brick may take up to μ × its normal impulse sideways (2.3 m/s
// here), so 0.744 m/s is inside Coulomb. The brick is thrown because of what it lands on: under the option slot 112
// is 75 mm higher and not level at step 63. The cause is upstream of this brick.
//
// Added 2026-12-06 after `brick` ran, before `brick2` ran:
//   brick2     upstream. Both rules, the playground Pyramid, every step to T+2 (65), every brick: its tilt from
//              level, its horizontal speed, its height. Readouts: per step from 20, the bricks in contact (resting
//              rows) tilted over 2° under each rule; the first ten brick-steps, in step order, where a brick is
//              tilted over 2° under the option while under 1° by default at the same step (and the reverse); for
//              slots 112 and 111 over steps 50-63 under both rules: height, tilt, velocity. Then the first such
//              brick under the option, traced as `brick` traced slot 113, from 3 steps before its first step over
//              2° to 2 after, under both rules.
//              Predicted (about 50%): slot 112 at step 62 is tilted over 2° with the option and under 1° by
//              default; the first brick tilted over 2° under the option alone appears after step 45 (within three
//              rows below row 13: rows land about 2 steps apart by then), and it tilts in the steps after its own
//              landing while a kept-anchor contact under it (stuck at the step's start) carries a |λ_t| over half
//              its cone. If the first such brick is tilted in the same step it lands (new contacts only), the
//              option's stick bit is not what tilts it, and the difference is again upstream or in where the bricks
//              below it sit.
//
// `brick2` outcome (2026-12-06, GPU). To step 60 the rules' bricks are within 3.4 mm in height and no landed brick is
// tilted over 1° under either. "Slot 112 at step 62 tilted over 2° with the option": MISSED by a little (1.73°;
// 2.06° at 63; 0.05° by default: the under-1° half held). The first bricks tilted under the option alone are slots
// 112, 113, 114, all at step 63 ("after step 45, within three rows": held), and under the default alone none. Slot
// 112's tilt comes in the steps after it stops, but not from a kept anchor at its cone: MISSED. What the trace shows
// instead: with the option slot 112 (falling at 10.0 m/s) is STOPPED AT STEP 61 at 5.625 m, on slot 109 alone (two
// new contacts, λ_n 32× its weight), 178 mm above where the default lets it fall to in that same step (5.447 m,
// still at −10.17 m/s; it lands at step 62 at 5.450 m on 109 and 110). At step 62 it has no loaded contact (109 has
// dropped away), tilts to 1.73°, and at step 63 slots 113 and 114 land on it, tilted and in the air. So under the
// option slot 109 was 178 mm too high at step 61, or met 112 on the way up. Upstream again: slot 109.
//
// Added 2026-12-06 after `brick2` ran, before `brick3` ran:
//   brick3     slot 109 (row 11) and the row under it. Both rules, steps 54-62: for slots 109, 110 and every brick
//              that either of them touches in those steps, the height, vertical speed and tilt each step; then slot
//              109 traced as the others, steps 57-62, both rules.
//              Predicted (about 50%): with the option slot 109 moves upward at over 2 m/s at the end of step 60 or
//              61 (it rebounds from its own landing and meets 112), and by default its vertical speed after landing
//              stays under 1 m/s; the rebound follows a step in which 109 is over 30 mm deep in a brick below with
//              the contact stuck on kept anchors (the option keeps the first step's anchors where the default
//              takes the deepest points afresh), so the push-out is the normal row's, on a contact the option kept.
//              If 109 does not rebound, the 178 mm is a contact made before the bodies touch, and this part says
//              which.
//
// `brick3` outcome (2026-12-06, GPU). Slot 109 does not rebound: after landing at step 59 its vertical speed is
// 0.45, 0.69, 0.64, 0.15 m/s with the option and 0.41, 0.66, 0.56, 0.13 by default ("over 2 m/s": MISSED; "default
// under 1 m/s": held). It is 1-3 mm higher with the option (5.116 and 5.127 m at steps 60 and 61 against 5.115 and
// 5.124). What the trace shows: every landed brick in this scene, under BOTH rules, sits about 140 mm inside the
// brick below (rows rest 0.33-0.36 m apart, the bricks are 0.5 m tall; the anchors read 133-143 mm deep). A brick
// arriving at 10 m/s moves 167 mm a step; a contact is made only once it overlaps, so it is caught a step late,
// that deep, and pushed out slowly (the 0.4-0.7 m/s after landing). Slot 112 under the option is the exception: at
// step 61 it has two contacts with slot 109 (λ_n 32× its weight each) and stops ON it (depth 0.01 mm). So the
// "178 mm too high" is slot 112 landing where a brick should, and its neighbours (111, 132) landing 178 mm deep as
// usual; slots 113 and 114 then land at 10 m/s on a brick standing 178 mm proud and tilting.
//
// Added 2026-12-06 after `brick3` ran, before `brick4` ran:
//   brick4     is it the gap? Both rules, the poses at the end of step 60: for every brick of row 12 (built at
//              10.70 m) and each brick of row 11 under it (built within 1 m along x), the gap between the faces
//              (the centres' height difference minus the brick's height), and whether the upper brick is stopped
//              at step 61 (vertical speed over −1 m/s at its end) and whether that pair has a contact record in
//              step 61. The same for rows 13 on 12 at the end of step 62 and stopping at step 63.
//              Predicted (about 70%): one gap threshold separates the pairs with a contact in the next step from
//              those without, across both rules together (within 0.2 mm: a contact exists when the faces overlap
//              or nearly, whatever the rule); by default every row-12 gap is on the far side of it by under 3 mm
//              (the whole row misses together, by about 1 mm), and with the option slot 112 over 109 is on the near
//              side by under 3 mm. If so the thrown brick is a brick caught at its first touch among bricks that
//              tunnel, decided by a millimetre, and the option's part is only that its bricks stand 1-3 mm
//              differently after their own landings.
//
// `compounds` outcome (2026-12-06, GPU, M4 Max, headless Dawn; load 14-65 with other workers on the GPU). Pours of
// 1990, 1995, 2000, 2005, 2010 bodies, 2,400 steps. Pours with a thrown compound / largest KE sample (J) / largest
// spin (rad/s) / moving over 1 mm in the last 600 steps:
//   both off                    2 of 5 (0,0,2,2,0) / 74.8, 48.5, 1610, 1830, 26.9 / 5.6, 6.4, 28.4, 22.9, 6.2 / 1872-1896
//   stickByForce alone          1 of 5 (0,0,2,0,0) / 41.3, 374, 976, 14.5, 33.9   / 6.3, 10.9, 15.7, 5.5, 5.8 / 545-575
//   the page (both on)          0 of 5             / 66.1, 15.8, 4.28, 71.0, 11.5 / 5.0, 3.3, 6.7, 5.9, 5.3   / 558-580
//   the page + 3 mm slip limit  0 of 5             / 38.4, 20.6, 97.1, 56.0, 23.8 / 4.2, 4.4, 7.3, 4.6, 4.9   / 556-593
// Nothing lost anywhere (held). "Both off: none thrown, under 200 J": MISSED (2 of 5 pours throw two compounds each,
// 1.6 and 1.8 kJ: the default itself, #360's spin-ups). "stickByForce alone thrown in at least 2 of 5": MISSED (1 of
// 5); "over 300 J in at least 2": held (374, 976). "The page: none thrown in at least 4, largest sample within 3× of
// both off in at least 4": held (0 of 5; every sample at or under both off's). "The page + limit: none thrown, moving
// within 30%": held. The 976 J against 76 J of #386 was stickByForce alone, pour 2000.
//
// `brick4` outcome (2026-12-06, GPU). "One gap threshold separates contact from no contact within 0.2 mm": MISSED as
// stated: with the option slots 111 and 112 are both 0.289 mm over slot 109 at the end of step 60 and only 112 has a
// contact in step 61 (the centres' height difference does not see slot 109's tilt). What held: the one pair with a
// contact is at the smallest gap of either run (0.289 mm); by default the smallest gap is 1.559 mm and the whole row
// (gaps 1.6-5.6 mm) has no contact in step 61 and falls on at 10.17 m/s; with the option every other pair (0.9-6.4
// mm) does the same. At the end of step 62 rows 13 are 172-174 mm over row 12 under both rules, except over the
// option's slot 112: 13 mm inside it, in contact, and slowed to 5.7 m/s in a step where the default's fall on at 10.5.
//
// Added 2026-12-06 after `brick4` ran, before `brick5` ran:
//   brick5     is the caught brick the rule, over the ensemble? The ensemble of stick-default-gpu.ts (the playground's
//              Pyramid, run 0 as built and runs 1-4 with one brick built 10 µm along x), under the default,
//              stickByForce, and stickByForce with stickSlipLimit 3 mm; 900 steps, bodies read every step to 150.
//              A brick LANDS at the first step its vertical speed rises by over 2 m/s. Its depth at landing: the
//              largest overlap (brick height minus the centres' height difference) with a brick of the row below
//              built within 1 m along x, at the end of that step. CAUGHT: depth under 40 mm; TUNNELLED: over 100 mm.
//              ODD ONE OUT: a caught brick in a row where another brick tunnelled, or the reverse where the row's
//              majority is caught. THROWN run (phase 1's criterion): a brick over 40 mm from its built place,
//              horizontally, at step 900.
//              Predicted: (a, about 70%) thrown runs and runs with an odd one out are the same runs, in at least 13
//              of 15; (b, about 60%) odd ones out: none in the default's 5, at least one in at least 4 of the
//              option's 5, none in at least 4 of the 3 mm limit's 5; (c, about 50%) the first odd one out of each
//              option run was under 1 mm from the brick it lands on at the end of the step before (gap as in brick4).
//              If (a) holds but the limit's runs have odd ones out as often as the option's, the limit works after
//              the catch, not before it, and that is where to look next.
//
// `brick5` outcome (2026-12-06, GPU, load 22-47). Landings caught / tunnelled / between, over runs 0-4:
//   default                  52/20/63 in four runs, 53/20/62 in run 2; no odd one out; none thrown.
//   stickByForce             run 0 and 4: 51/21/63, odd one out slot 112 (step 61, gap before 0.289 and 0.288 mm), one
//                            brick thrown 53-54 mm; runs 1 and 3: 50/20/65, no odd one out by this criterion, six bricks
//                            thrown, largest 228 and 227 mm; run 2: 52/20/63, none thrown.
//   stickByForce, 3 mm limit 52/20/63 in all five; no odd one out; none thrown.
// (a) held at its bound, 13 of 15: the two runs that miss are the option's two largest throws, whose landings differ
// from the default's by two bricks "between" (40-100 mm) that the caught/tunnelled criterion does not flag. (b) "at
// least one odd one out in at least 4 of the option's 5": MISSED (2 of 5); the default's and the limit's none: held.
// (c) held for the two there are. What the counts show beyond the predictions: all four thrown runs have a landing
// pattern different from 52/20/63, and every run with that pattern (11 of 15) throws nothing; the 3 mm limit gives the
// default's pattern in all five runs, so it acts before the catch (it keeps the rows standing as the default's do while
// they land), not after it.
//
// Added 2026-12-06 after `brick5` ran, before any run below:
//   limits     No new rule is proposed: (2) points at the option changing how rows stand WHILE they land, and
//              `stickSlipLimit` is already the rule of that kind (no stick by force for a contact that moved over the
//              limit along the surface in the step). So the 1 and 2 mm values, on the list the 3 mm value was measured
//              on in stick-default-gpu.ts (`again`), with the readouts of those parts; no code here, the commands are:
//                stick-default-gpu.ts friction scenes pyramid brick limit=0.002 | limit=0.001
//                gpu-stick-by-force.ts tables2 limit=0.002 | limit=0.001
//                stick-default-gpu.ts ensemble limits=0.003,0.002,0.001 (the default, then the three limits; the
//                  cases as before plus the playground's Bridge and Mona Lisa Tower (50k), added to its list today)
//                stick-default-gpu.ts ensemble only=Bridge,Mona (the default, the option, 10 mm, 3 mm: the option's row)
//                stick-default-ref.ts limit limits=0.002 (the reference's Bridge, 20 runs, and its slab, slopes, pushes)
//              `basic` has no reference build (it is a World page), so its ensemble is the GPU's only.
//              Predicted. Pyramid ensemble: no brick over 40 mm at 2 mm and at 1 mm, 5 of 5 each (about 80%).
//              Reference Bridge at 2 mm: a late departure in at most 3 of 20 (3 mm: 3; 1 mm: 1). GPU Bridge: by
//              default no run with a body over 1 m/s over 300-900; with the option at least one run of 5 with one;
//              at 1 mm none (about 50%: this scene has not been run on the GPU in this work). basic: no run with a body
//              over 0.5 m/s at 2 mm and 1 mm (3 mm: one run at 0.40; the option: one at 2.2) (about 60%). Mona Lisa
//              Tower: the step-600 energy over the 5 runs of one rule spans over 2×, and every rule's range overlaps
//              the default's (the 7.62 / 12.7 / 25.5 J of single runs were inside the scene's own scatter) (about 65%).
//              tables2: at 2 mm the four tables that stop at 3 mm (260, 1754, 530, 1112) stop by 2,400 (about 70%);
//              at 1 mm at least one of them does not (about 55%: a tipped table's creep is 11-14 µm a step, far under
//              1 mm, so this may well miss). friction: every slope to 26.45° holds and the stop distances are
//              within 0.1% of the option's at both. scenes: by the step-600 rule no more scenes WORSE at 1 or 2 mm
//              than at 3 mm (4), no fewer BETTER (2) (about 50% each; single runs of scenes the ensemble shows chaotic).
//
// Added 2026-12-06 before `push` ran (item 4: stick-default-gpu.ts's fresh flat push stops 727.814 mm from its start,
// +78.50% of Coulomb's 407.747, at step 45, under both rules; tests-gpu/stick-by-force.gpu.test.ts's fresh push reads
// 392.37 mm. The two differ in the floor: 600 × 1 × 4 m centred at y = 100 with the box at its middle, against
// 40 × 1 × 40 m with its top at y = 0 and the box 10 m from its middle):
//   push       the default rule only (the two rules agree to the digit). A 0.3 m box, μ 0.5, g 9.81, 1/60 s, 10
//              iterations, built touching the floor with 2 m/s along x; the distance to the first step under 1 mm/s.
//              Floors: 40×1×40 and 600×1×4 and 600×1×40 and 40×1×4, each with its top at y = 0 and at y = 100.5;
//              the box at the floor's middle and 10 m before it. Then, for the 600×1×4 floor at y = 100 and the
//              40×1×40 at y = 0, each step to the stop: speed, the contacts, Σλ_n over the weight, the friction
//              force over μ Σλ_n, and the largest tangential penalty.
//              Predicted: (about 60%) the floor's 600 m length is the factor: every 600 m floor reads over +50% and
//              every 40 m floor within 5% of Coulomb; the height changes any reading by under 1%, the start
//              place by under 1%. (About 40%, given that) on the long floor the friction force stays under 0.9 of
//              μ Σλ_n for at least the first 20 steps while Σλ_n is within 5% of the weight from step 5: a friction
//              row whose penalty starts lower or grows slower against a large fixed body. If the normal force is
//              the low one instead, or the 4 m width is the factor, these miss and the trace says which.
//
// `push` outcome (2026-12-06, GPU, load 27-49). The floor is not the factor: every floor with its top at y = 0 reads
// 392.299 (box at the middle) or 392.361 mm (−3.79%, −3.77%), every floor with its top at y = 100.5 reads
// 727.795-727.875 mm (+78.49 to +78.51%), stopping at step 45 against 25. "The 600 m length is the factor": MISSED;
// "the height changes any reading by under 1%": MISSED (it is the whole of it); the start place: held (0.02%). The
// trace: at y = 100.5 the box has NO contact in step 1 (it falls 2.722 mm, a free step: built at 100.65 in f32 it is
// not touching), 4 contacts from step 2 with Σλ_n 1.973 × its weight in that step, and from there Σλ_n within 1% of
// the weight and the friction force at 1.000 × μΣλ_n in every step, yet it loses 0.0425 m/s a step (2.55 m/s², 0.52
// of μg); its tangential penalty is 318 from step 2 (3.3 × m/dt², m/dt² = 97.2). At y = 0 there are 4 contacts in step 1,
// the tangential penalty stays 1.00 and the box loses 0.0818 m/s a step (μg). "Friction under 0.9 of μΣλ_n for 20
// steps": MISSED (the reported force is at the cone; the motion does not follow it). This is STE-3763's ramp (the
// 2026-12-05 section "Where the GPU's slow sliding friction lives": 3.3 × m/dt², long at 10 iterations), reached here by
// a fresh contact that begins one free step late, which that section's fresh slide (overlapping from step 1) did not.
//
// Added 2026-12-06 after `push` ran, before `push2` ran:
//   push2      the same box and floor (40×1×40), the default rule; the distance from the first step with a contact
//              to the stop, against Coulomb for the speed at that step.
//              Predicted: (a, about 85%) top at y = 0 and the box built 1 µm above it: first contact at step 2,
//              tangential penalty over 100, over +50%. (b, about 85%) top at y = 100.5 and the box built 0.1 mm into
//              it: contacts in step 1, tangential penalty at most 2, within 5% of Coulomb. (c, about 65%) top at
//              100.5 as built, at 20 and at 50 iterations: 50 within 10% of Coulomb and 20 between that and the 10's
//              (the row's force is at the cone, the 10-iteration solve does not reach it against the penalty's
//              stiffness). (d, about 75%) as built at 100.5 with `frictionPenaltyReset` (STE-3763's opt-in): within
//              6% of Coulomb. (e, about 60%) top at 0, dropped from 10 mm with 2 m/s: over +50% (any landing that
//              slides).
//
// `push2` outcome (2026-12-06, GPU, load 31-46). Distance from the start of the first step with a contact, against
// Coulomb for the speed there:
//   top at 0, as built                         contact in step 1, stops at 25, 392.361 mm (−3.77%), largest penalty 24.4
//   (a) top at 0, built 1 µm above             contact in step 2, stops at 45, 694.596 mm (+70.35%), penalty 318: held
//   top at 100.5, as built                     contact in step 2, stops at 45, 694.536 mm (+70.33%), penalty 318
//   (b) top at 100.5, built 0.1 mm into it     contact in step 1, stops at 25, 393.301 mm (−3.54%): held; "penalty at
//                                              most 2": MISSED (19.6; the as-built run at 0 reaches 24.4 as well)
//   (c) as built at 100.5, 20 / 50 iterations  468.104 mm (+14.80%) / 369.091 mm (−9.48%), penalty 318 in both: held
//   (d) as built at 100.5, frictionPenaltyReset 360.218 mm (−11.66%), penalty 21.4: "within 6%": MISSED
//   (e) top at 0, dropped from 10 mm           contact in step 4, stops at 45, 632.751 mm (+55.18%), penalty 318: held;
//       the same with frictionPenaltyReset     stops at 25, 299.727 mm (−26.49%)
// So the +78.5% is not the floor and not the height as such: a box whose first contact comes after a free step (1 µm
// of air is enough; at y = 100.65 f32 leaves it not touching) gets a tangential penalty of 3.3 × m/dt² in its landing
// step and then slides at about half of μg at 10 iterations, with the row's reported force at the cone throughout. 50
// iterations bring it to −9.5%. (The drop's Coulomb figure leaves out the landing's own friction impulse, so (e)'s
// −26.49% is not a like-for-like error.)
//
// Added 2026-12-06 while `limits` ran (its Pyramid rows read: a brick over 40 mm in 0 of 5 by default, 0 of 5 at 3 mm,
// 1 of 5 at 2 mm (226 mm), 3 of 5 at 1 mm (200-205 mm): "none at 2 mm and at 1 mm" MISSED), before `brick6` ran:
//   brick6     is 3 mm's 0 of 5 the rule or the draw? The playground's Pyramid, 20 runs a rule (run 0 as built, runs
//              1-19 with brick floor(k × bricks / 20) built 10 µm along x), 900 steps; THROWN run as in brick5. Rules:
//              the default; stickByForce; the limits 10, 5, 3, 2, 1 and 0.5 mm.
//              Predicted: (about 85%) the default 0 of 20; (about 80%) the option at least 12 of 20; (about 60%)
//              3 mm at least 2 of 20, that is, no limit keeps the default's 0: any change of a millimetre in how the
//              rows stand re-draws which brick is caught at its first touch (brick4, brick5), and the 3 mm value's 0 of 5
//              was the draw. If 3 mm reads 0 of 20 with 2 and 5 mm both over 3 of 20, the value is a narrow window, which
//              is no better a basis for a default.
//
// `brick6` outcome (2026-12-06, GPU, load 19-44). Runs of 20 with a brick over 40 mm at step 900: the default 0 (largest
// 25-28 mm in every run): held; stickByForce 14 (largest 2,508 mm): held; limit 10 mm 14; 5 mm 7; 3 mm 2 (3,483 and
// 161 mm): "at least 2 of 20" held; 2 mm 7 (largest 4,260 mm); 1 mm 9; 0.5 mm 1 (221 mm). No limit keeps the default's
// 0 of 20, and the count does not fall steadily with the limit. The 3 mm value's 0 of 5 in #386 and in `brick5` was the
// draw: stickByForce with stickSlipLimit 3 mm throws a brick of the Pyramid in 2 of 20 runs, one of them 3.5 m.
//
// Added 2026-12-06 after `brick6` ran, before `brick7` ran. The rule (2) points to: the option differs from the default
// while landed bricks sit 130-180 mm inside the ones below and are pushed out (brick3, brick4); the slip limit does not
// name that state (a brick pushed straight out barely moves along the surface). A new opt-in names it: with
// stickByForce, `stickDepthLimit` (m; GpuSolverOptions and the reference's Solver, default absent / Infinity, a solver
// without it compiling what it did): a contact that deep or deeper at the step's end is not stuck.
//   brick7     brick6's 20 runs with stickByForce and stickDepthLimit 50, 20, 10, 5 and 2 mm, and 5 mm with
//              stickSlipLimit 3 mm.
//              Predicted: (about 65%) at most 1 of 20 thrown at 5 mm and at most 1 at 10 mm; (about 40%) 0 of 20 at one
//              of the five depths; (about 55%) the count does not rise as the depth falls from 50 to 2 mm by more than
//              2 anywhere (unlike the slip limit's 14, 7, 2, 7, 9, 1). If 5 mm still throws in 3 or more of 20 the
//              push-out is not where the option's difference is made, and the rule is withdrawn (its src change
//              reverted).
//
// `brick7` outcome (2026-12-06, GPU, load 39-44). Runs of 20 with a brick over 40 mm: depth limit 50 mm 0; 20 mm 2 (190,
// 176 mm); 10 mm 2 (125, 216); 5 mm 2 (41, 217); 2 mm 1 (56); 5 mm with the 3 mm slip limit 3 (224, 174, 236). "At most 1
// at 5 mm and at 10 mm": MISSED (2 and 2). "0 of 20 at one of the depths": held, at 50 mm, the loosest, which 20 runs
// cannot tell from the 2 of 20 beside it. "No rise of more than 2 as the depth falls": held. The depth limit takes the
// option's 14 of 20 to 0-2, as the slip limit's best values do, and like them does not give the default's 0 of 20 at
// any value that is not the draw: even stick by force confined to contacts under 2 mm deep throws once in 20. The rule
// is WITHDRAWN: `stickDepthLimit` existed in commit 3689220 only (src/avbd3d/gpu/wgsl-stick-by-force.ts stickDepthLimitWGSL
// and the reference's Solver.stickDepthLimit) and the commit after it restores src to main's; `brick7` runs only there.
//
// `limits` outcome (2026-12-06, GPU and reference, load 12-56).
//   Pyramid ensemble (5 runs): a brick over 40 mm in 0 by default, 0 at 3 mm, 1 at 2 mm (226 mm), 3 at 1 mm: "none at
//     2 mm and at 1 mm": MISSED (brick6 has the 20-run counts).
//   Reference Bridge at 2 mm: a late departure in 2 of 20: "at most 3": held.
//   GPU Bridge: the default's fastest body over 300-900 is 2.45-2.57 m/s in all five runs (the deck swings): "by default
//     none over 1 m/s": MISSED, so the reading is against 2.6 m/s: the option 8.4, 11.7, 5.7, 2.4, 6.5 m/s (4 of 5 over);
//     10 mm 2 of 5 (6.7, 8.6); 3 mm 1 (4.3); 2 mm 1 (3.1); 1 mm 2 (6.7, 6.9). Nothing lost, 88 movers throughout.
//   basic: fastest body over 0.5 m/s in 0 of 5 at 2 mm (largest 0.20) and 2 of 5 at 1 mm (2.6, 2.7 m/s): "none at 2 mm
//     and 1 mm": MISSED at 1 mm (3 mm: 0.40 in one run; the default 0.012-0.019).
//   Mona Lisa Tower: KE median over 300-900 per run: default 10.2-18.9 J, the option 14.8-30.2, 10 mm 14.3-22.1, 3 mm
//     13.3-22.7; "each rule spans over 2×": MISSED for all but the option (1.9×, 2.0×, 1.5×, 1.7×); "every range
//     overlaps the default's": held. Movers 27,486-28,295 by default and at 1 mm, 22,874-25,475 with the option and
//     at 10, 3 and 2 mm. Nothing lost.
//   compounds: the 10 µm nudge changes nothing there (the five runs of a rule agree to the digit), so one run a rule:
//     largest sample 76, 110, 93, 333 J and movers 538, 128, 167, 304 for the default, 3, 2, 1 mm. ragdoll-cloth: the
//     3, 2 and 1 mm rows agree to the digit shown, not explained.
//   tables2: of the four that stop at 3 mm (260, 1754, 530, 1112), stopped by 2,400 at 2 mm: 260 only (530 and 1112 at
//     4,700 and 4,600, 1754 not by 4,800): "the four stop at 2 mm": MISSED. At 1 mm none of the four stops by 4,800:
//     "at least one does not": held. The hold on the tipped tables goes as the limit falls.
//   friction: 26.45° holds (−0.018 mm over 300-600) and the rested flat stop is the option's to the digit (515.154 mm)
//     at both: held.
//   scenes (single runs, step-600 rule): 2 mm 4 WORSE (Soft Body, Box Pile (4k), Mona Lisa Tower, ragdoll-cloth), 1
//     BETTER (flag-pole); 1 mm 3 WORSE (Soft Body, Mona Lisa Tower, ragdoll-cloth), 3 BETTER (Breakable Wall, Box Pile
//     (4k), showcase-scale). "No more WORSE than 3 mm's 4": held at both; "no fewer BETTER than 2": MISSED at 2 mm. The
//     single-run Pyramid: 25.3 mm at 2 mm; at 1 mm slot 113 is thrown 204 mm.

//
// Added 2026-12-06 (STE-3760, the landing itself: docs/FINDINGS.md "Deep landings between moving bodies"), before
// `brick8` ran; `ccdDynamic` (src/avbd3d/gpu/wgsl-ccd-dynamic.ts, opt-in beside `ccd`) had by then run its tests only:
//   brick8     brick6's 20 runs (run 0 as built, runs 1-19 with one brick built 10 µm along x; thrown: a brick over
//              40 mm from its built place, horizontally, at step 900) with the landing covered. Rules: the default;
//              stickByForce; stickByForce with ccd at 4.8 m/s (`ccd: true`'s speed at 1/60) and no ccdDynamic;
//              stickByForce with ccd at 4.8, 2 and 1 m/s and ccdDynamic; and ccdDynamic with ccd at 4.8 and 1 m/s
//              without stickByForce. Also per rule: the largest move of any brick in any run, and the bricks over
//              10 mm summed over the 20 runs.
//              Predicted. The default 0 of 20 and stickByForce 14 of 20, as brick6 (the GPU repeats itself; 90%).
//              stickByForce with ccd alone: at least 8 of 20 (ccd does not cover two bricks; 75%). With ccdDynamic
//              at 4.8 m/s: at most 4 of 20 (rows 1-3 arrive at 2.6-4.5 m/s, under the speed, and keep up to 75 mm
//              of phase; 60%). At 2 m/s: at most 1 of 20 (60%). At 1 m/s: 0 of 20, the pass for "matches the
//              default" (55%), and its largest move under the default's 28 mm (50%). ccdDynamic without
//              stickByForce: 0 of 20 at both speeds (80%).
//
// `brick8` outcome (2026-12-06, GPU, load 32-59). Every prediction held. Runs of 20 with a thrown brick, the largest
// move, and bricks over 10 mm summed over the runs: default 0, 28 mm, 653; stickByForce 14, 2,508 mm, 588;
// stickByForce with ccd 4.8 m/s alone 13, 3,146 mm, 575; stickByForce with ccdDynamic at 4.8 m/s 0, 33 mm, 569; at
// 2 m/s 0, 22 mm, 726; at 1 m/s 0, 24 mm, 406; ccdDynamic without stickByForce at 4.8 m/s 0, 26 mm, 526; at 1 m/s 0,
// 27 mm, 397. With the landing covered stickByForce matches the default's 0 of 20.

import { buildCompounds, PAGE_OPTIONS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_MOMENT, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { GpuSolver3D, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { rotate, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => x.toExponential(2);

const gpuParts = ['compounds', 'brick', 'brick2', 'brick3', 'brick4', 'brick5', 'push', 'push2', 'brick6', 'brick7'];
if ((parts.length === 0 || parts.some((p) => gpuParts.includes(p))) && (skip || !device)) { console.log(`skipped: ${skip}`); process.exit(0); }
const gpu = device!;

/** A body record's kinetic energy (½ m v² + ½ ω·Iω in the principal frame), linear speed and angular speed. */
function record(b: Float32Array, i: number) {
  const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
  const v = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]);
  const q = b.subarray(o + B_ROT, o + B_ROT + 4), w = b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3);
  // ω in the body frame: rotate by the conjugate
  const x = -q[0], y = -q[1], z = -q[2], s = q[3];
  const tx = 2 * (y * w[2] - z * w[1]), ty = 2 * (z * w[0] - x * w[2]), tz = 2 * (x * w[1] - y * w[0]);
  const l = [w[0] + s * tx + (y * tz - z * ty), w[1] + s * ty + (z * tx - x * tz), w[2] + s * tz + (x * ty - y * tx)];
  const ke = 0.5 * m * v * v + 0.5 * (b[o + B_MOMENT] * l[0] * l[0] + b[o + B_MOMENT + 1] * l[1] * l[1] + b[o + B_MOMENT + 2] * l[2] * l[2]);
  const finite = [b[o], b[o + 1], b[o + 2]].every(Number.isFinite);
  const gone = !finite || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000 || b[o + 1] < -50;
  return { m, v, spin: Math.hypot(w[0], w[1], w[2]), ke, gone };
}

// ---- compounds (stated in the header before its run) ---------------------------------------------------------------------

if (want('compounds')) {
  const STEPS = 2400, SETTLED = 600, EVERY = 5;
  type Setting = { name: string; opts: Record<string, unknown> };
  const settings: Setting[] = [
    { name: 'both off', opts: {} },
    { name: 'stickByForce alone', opts: { stickByForce: true } },
    { name: 'the page (stepStartArms, stickByForce)', opts: { ...PAGE_OPTIONS } },
    { name: 'the page with stickSlipLimit 3 mm', opts: { ...PAGE_OPTIONS, stickSlipLimit: 0.003 } },
  ];
  console.log(`compounds, M4 Max, headless Dawn; ${STEPS} steps, records every ${EVERY}; thrown: over 3 m/s at a sample from step ${SETTLED}`);
  for (const setting of settings) {
    const rows: string[] = [];
    const sum = { thrown: [] as number[], most: [] as number[], fastest: [] as number[], moving: [] as number[], lost: [] as number[], spin: [] as number[] };
    for (const count of [1990, 1995, 2000, 2005, 2010]) {
      const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...setting.opts });
      const scene = buildCompounds(world, count);
      while (scene.remaining > 0) scene.fill(1000);
      let n = world.bodies.length;
      const thrown = new Set<number>(), quick = new Set<number>(), lost = new Set<number>();
      let most = 0, mostStep = 0, fastest = 0, fastStep = 0, fastBody = -1, spin = 0, from: Float32Array | null = null, end: Float32Array | null = null;
      for (let step = 1; step <= STEPS; step++) {
        world.step();
        if (step % EVERY !== 0) continue;
        const b = await world.solver.readBodies();
        n = Math.floor(b.length / BODY_FLOATS);
        let ke = 0;
        for (let i = 0; i < n; i++) {
          const r = record(b, i);
          if (!(r.m > 0)) continue;
          if (r.gone) { lost.add(i); continue; }
          if (Number.isFinite(r.ke)) ke += r.ke;
          if (step < SETTLED) continue;
          if (r.v > 3) thrown.add(i);
          if (r.v > 1.5) quick.add(i);
          if (r.v > fastest) { fastest = r.v; fastStep = step; fastBody = i; }
          spin = Math.max(spin, r.spin);
        }
        if (step >= SETTLED && ke > most) { most = ke; mostStep = step; }
        if (step === STEPS - 600) from = b.slice();
        if (step === STEPS) end = b;
      }
      let moving = 0;
      for (let i = 0; i < n; i++) {
        const o = i * BODY_FLOATS;
        if (!(end![o + B_SIZE + 3] > 0)) continue;
        if (!(Math.hypot(end![o] - from![o], end![o + 1] - from![o + 1], end![o + 2] - from![o + 2]) <= 1e-3)) moving++;
      }
      const err = world.error;
      world.destroy();
      rows.push(`  pour ${count}: thrown ${thrown.size}${thrown.size ? ` (${[...thrown].slice(0, 6).join(', ')})` : ''}; over 1.5 m/s ${quick.size}; fastest ${f(fastest)} m/s (step ${fastStep}, body ${fastBody}); largest KE sample ${e(most)} J (step ${mostStep}); largest spin ${f(spin, 2)} rad/s; lost ${lost.size}; moving over 1 mm over ${STEPS - 600}-${STEPS}: ${moving}${err ? `; ERROR ${err}` : ''}`);
      sum.thrown.push(thrown.size); sum.most.push(most); sum.fastest.push(fastest); sum.moving.push(moving); sum.lost.push(lost.size); sum.spin.push(spin);
    }
    console.log(`\n### compounds, ${setting.name} (${load()})`);
    console.log(rows.join('\n'));
    console.log(`  summary: pours with a thrown compound ${sum.thrown.filter((x) => x > 0).length} of 5 (${sum.thrown.join(', ')}); largest KE sample ${sum.most.map(e).join(', ')} J; fastest ${sum.fastest.map((x) => f(x, 2)).join(', ')} m/s; largest spin ${sum.spin.map((x) => f(x, 1)).join(', ')} rad/s; lost ${sum.lost.join(', ')}; moving ${sum.moving.join(', ')}`);
  }
}

// ---- friction's work in the reference (stated in the header before its run) ----------------------------------------------

type Row = { step: number; a: number; b: number; feature: number; kept: boolean; offset: number; pen: number; ln: number; ratio: number; age: number; w: number };

/** One reference run with every contact-step's tangential work on its pair, and every body's mechanical energy a step. */
function workRun(build: (s: Solver) => void, set: (s: Solver) => void, steps: number, g: number) {
  const s = new Solver();
  build(s);
  set(s);
  const index = new Map(s.bodies.map((b, i) => [b, i] as const));
  const rows: Row[] = [];
  const stuck = new Map<string, boolean>(), born = new Map<string, number>();
  const energy: number[][] = [], loaded: number[] = s.bodies.map(() => 0);
  const xA = vec3(), xB = vec3();
  const mech = () => s.bodies.map((b) => {
    if (!(b.mass > 0)) return 0;
    const q = b.positionAng, w = rotate(vec3(), [-q[0], -q[1], -q[2], q[3]], b.velocityAng);
    return 0.5 * b.mass * (b.velocityLin[0] ** 2 + b.velocityLin[1] ** 2 + b.velocityLin[2] ** 2) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]) + b.mass * g * b.positionLin[2];
  });
  energy.push(mech());
  for (let step = 1; step <= steps; step++) {
    const start = s.bodies.map((b) => ({ p: [...b.positionLin], q: [...b.positionAng] }));
    s.step();
    const seen = new Set<string>();
    for (const m of s.forces) {
      if (!(m instanceof Manifold)) continue;
      const a = index.get(m.bodyA!)!, b = index.get(m.bodyB)!, n = m.basis;
      for (const c of m.contacts) {
        const key = `${a}:${b}:${c.feature}`;
        seen.add(key);
        if (!born.has(key)) born.set(key, step);
        const kept = stuck.get(key) === true;
        // The anchors' relative move over the step along the tangents
        const d = [0, 0, 0];
        for (const [sign, pose] of [[1, null], [-1, start]] as const) {
          transform(xA, pose ? pose[a].p : m.bodyA!.positionLin, pose ? pose[a].q : m.bodyA!.positionAng, c.rA);
          transform(xB, pose ? pose[b].p : m.bodyB.positionLin, pose ? pose[b].q : m.bodyB.positionAng, c.rB);
          for (let k = 0; k < 3; k++) d[k] += sign * (xA[k] - xB[k]);
        }
        const d1 = n[3] * d[0] + n[4] * d[1] + n[5] * d[2], d2 = n[6] * d[0] + n[7] * d[1] + n[8] * d[2];
        const lt = Math.hypot(c.lambda[1], c.lambda[2]), bound = m.friction * Math.abs(c.lambda[0]);
        if (c.lambda[0] < 0) { loaded[a] = step; loaded[b] = step; }
        rows.push({ step, a, b, feature: c.feature, kept, offset: Math.hypot(c.C0[1], c.C0[2]), pen: Math.max(c.penalty[1], c.penalty[2]), ln: c.lambda[0], ratio: bound > 0 ? lt / bound : NaN, age: step - born.get(key)!, w: -(c.lambda[1] * d1 + c.lambda[2] * d2) });
        stuck.set(key, c.stick);
      }
    }
    for (const key of [...stuck.keys()]) if (!seen.has(key)) { stuck.delete(key); born.delete(key); }
    energy.push(mech());
  }
  return { s, rows, energy, loaded };
}

if (want('bridge')) {
  const STEPS = 1200, G = 10;
  const scene = sceneByName('Bridge');
  const probe = new Solver();
  scene.build(probe);
  const name = (i: number) => (probe.bodies[i].mass > 0 ? (probe.bodies[i].size[1] > 2 ? `plank ${i}` : `box ${i}`) : (probe.bodies[i].size[1] > 2 && probe.bodies[i].size[0] < 2 ? `end plank ${i}` : `ground ${i}`));
  const show = (r: Row) => `step ${r.step}, ${name(r.a)} on ${name(r.b)}: W ${f(r.w, 4)} J; anchors ${r.kept ? 'kept' : 'fresh'}, offset ${f(r.offset * 1000, 2)} mm, age ${r.age}, λ_n ${f(r.ln, 2)}, |λ_t| / cone ${f(r.ratio, 3)}, tangential penalty ${e(r.pen)}`;
  console.log(`bridge, CPU reference, run 0, ${STEPS} steps, gravity ${-probe.gravity} (mechanical energy uses g ${G})`);
  const fallen: number[] = [];
  for (const on of [false, true]) {
    const { s, rows, energy, loaded } = workRun((x) => scene.build(x), (x) => { x.stickByForce = on; }, STEPS, G);
    const label = on ? 'stickByForce' : 'default';
    const sum = (rs: Row[]) => rs.reduce((t, r) => t + r.w, 0);
    const pos = rows.filter((r) => r.w > 0), neg = rows.filter((r) => r.w < 0);
    const win = (rs: Row[], lo: number, hi: number) => sum(rs.filter((r) => r.step > lo && r.step <= hi));
    console.log(`\n### bridge, ${label}: contact-steps ${rows.length}, kept ${rows.filter((r) => r.kept).length}`);
    console.log(`  positive W: ${f(sum(pos), 3)} J (0-300 ${f(win(pos, 0, 300), 3)}, 300-600 ${f(win(pos, 300, 600), 3)}, 600-1,200 ${f(win(pos, 600, 1200), 3)}); negative W: ${f(sum(neg), 3)} J (${f(win(neg, 0, 300), 3)}, ${f(win(neg, 300, 600), 3)}, ${f(win(neg, 600, 1200), 3)})`);
    console.log(`  positive W on kept anchors ${f(sum(pos.filter((r) => r.kept)), 3)} J (with an offset over 1 mm ${f(sum(pos.filter((r) => r.kept && r.offset > 1e-3)), 3)}), on fresh ${f(sum(pos.filter((r) => !r.kept)), 3)}; on contacts under 30 steps old ${f(sum(pos.filter((r) => r.age < 30)), 3)}, from 30 ${f(sum(pos.filter((r) => r.age >= 30)), 3)}; inside the cone (ratio under 0.99) ${f(sum(pos.filter((r) => r.ratio < 0.99)), 3)}`);
    const top = [...pos].sort((x, y) => y.w - x.w).slice(0, 10);
    console.log(`  the ten largest W:\n${top.map((r) => `    ${show(r)}`).join('\n')}`);
    const gains: { step: number; body: number; gain: number }[] = [];
    for (let k = 1; k < energy.length; k++) energy[k].forEach((x, i) => { if (s.bodies[i].mass > 0 && s.bodies[i].size[1] <= 2) gains.push({ step: k, body: i, gain: x - energy[k - 1][i] }); });
    gains.sort((x, y) => y.gain - x.gain);
    console.log(`  boxes' ten largest one-step gains of mechanical energy: ${gains.slice(0, 10).map((x) => `${name(x.body)} step ${x.step} ${f(x.gain, 3)} J`).join('; ')}`);
    const down = s.bodies.map((b, i) => (b.mass > 0 && b.positionLin[2] < 3 ? i : -1)).filter((i) => i >= 0);
    console.log(`  bodies under z 3 at ${STEPS}: ${down.length ? down.map(name).join(', ') : 'none'}`);
    if (on) fallen.push(...down);
    for (const i of on ? down : fallen) {
      // The last step it rests on the deck's bodies: a loaded contact with a plank or a box, not the ground
      let last = 0;
      for (const r of rows) if ((r.a === i || r.b === i) && r.ln < 0 && probe.bodies[r.a].mass > 0 && probe.bodies[r.b].mass > 0 && r.step > last) last = r.step;
      const mine = pos.filter((r) => (r.a === i || r.b === i) && r.step > last - 120 && r.step <= last);
      const most = [...mine].sort((x, y) => y.w - x.w)[0];
      const gain = gains.filter((x) => x.body === i && x.step > last - 120 && x.step <= last)[0];
      console.log(`  ${name(i)}${on ? '' : ' (fallen with the option)'}: last loaded contact with a plank or box at step ${last} (any body: ${loaded[i]}); positive W it took part in over the 120 steps before: ${f(sum(mine), 3)} J; its largest: ${most ? show(most) : 'none'}; its largest one-step energy gain there: ${gain ? `step ${gain.step} ${f(gain.gain, 3)} J` : 'none'}`);
    }
  }
}

// ---- the Bridge's column (stated in the header before its run) -----------------------------------------------------------

if (want('bridge2')) {
  const scene = sceneByName('Bridge');
  const COLUMN = [41, 42, 43, 44, 45];
  const deg = (x: number) => (x * 180) / Math.PI;
  const axis = (q: ArrayLike<number>, v: number[]) => rotate(vec3(), q, v);
  const under = (s: Solver, box: number) => {
    let best = -1, most = 0;
    for (const m of s.forces) {
      if (!(m instanceof Manifold)) continue;
      const a = s.bodies.indexOf(m.bodyA!), b = s.bodies.indexOf(m.bodyB);
      if (a !== box && b !== box) continue;
      const other = a === box ? b : a;
      if (!(s.bodies[other].size[1] > 2)) continue;
      const load = m.contacts.reduce((t, c) => t + Math.abs(Math.min(c.lambda[0], 0)), 0);
      if (load > most) { most = load; best = other; }
    }
    return best;
  };
  const slope = (s: Solver, plank: number) => { const x = axis(s.bodies[plank].positionAng, [1, 0, 0]); return deg(Math.atan2(x[2], Math.abs(x[0]))); };
  for (const iterations of [10, 50]) for (const on of [false, true]) {
    const s = new Solver();
    scene.build(s);
    s.stickByForce = on;
    s.iterations = iterations;
    console.log(`\n### bridge2, ${on ? 'stickByForce' : 'default'}, ${iterations} iterations`);
    const rel0: number[] = [];
    for (let step = 1; step <= 400; step++) {
      s.step();
      const at = iterations === 10 ? step >= 100 && step % 10 === 0 : step === 200 || step === 300 || step === 350;
      if (!at) continue;
      const plank = under(s, COLUMN[0]);
      const tilts = COLUMN.map((i) => deg(Math.acos(Math.min(1, Math.abs(axis(s.bodies[i].positionAng, [0, 0, 1])[2])))));
      // Each box's centre relative to the one below, along x; box 41's relative to its plank along the plank
      const rel = COLUMN.map((i, k) => {
        if (k > 0) return s.bodies[i].positionLin[0] - s.bodies[COLUMN[k - 1]].positionLin[0];
        if (plank < 0) return NaN;
        const x = axis(s.bodies[plank].positionAng, [1, 0, 0]), d = [0, 1, 2].map((j) => s.bodies[i].positionLin[j] - s.bodies[plank].positionLin[j]);
        return d[0] * x[0] + d[1] * x[1] + d[2] * x[2];
      });
      if (!rel0.length) rel0.push(...rel);
      console.log(`  step ${step}: ${plank < 0 ? 'box 41 on no plank' : `box 41 on plank ${plank}, slope ${f(slope(s, plank), 2)}°`}; tilts 41-45 ${tilts.map((t) => f(t, 2)).join(', ')}°; x from the body below, change since the first row, mm: ${rel.map((r, k) => f((r - rel0[k]) * 1000, 1)).join(', ')}; heights ${COLUMN.map((i) => f(s.bodies[i].positionLin[2], 2)).join(', ')}`);
    }
  }
}

// ---- the GPU Pyramid's thrown brick (stated in the header before its run) ------------------------------------------------

const pyramidScene = allScenes3D.find((x) => x.name === 'Pyramid')!;
function makePyramid(on: boolean) {
  const opts = pyramidScene.options ?? {};
  const own = typeof pyramidScene.params === 'function' ? pyramidScene.params(opts) : pyramidScene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const sim = createGpuSim3D(gpu, pyramidScene.name, params, undefined, undefined, undefined, on ? { stickByForce: true } : {});
  return { sim, step: () => { Object.assign(sim.params, params); sim.step(); }, dt: (params as { dt?: number }).dt ?? 1 / 60 };
}
type Pyr = ReturnType<typeof makePyramid>;
const bodiesOf = async (r: Pyr) => { await gpu.queue.onSubmittedWorkDone(); return new Float32Array(await r.sim.solver.readBodies()); };
const fromBuilt = (b: Float32Array, built: Float32Array, i: number) => Math.hypot(b[i * BODY_FLOATS] - built[i * BODY_FLOATS], b[i * BODY_FLOATS + 1] - built[i * BODY_FLOATS + 1]);
const quatOf = (b: Float32Array, i: number) => b.subarray(i * BODY_FLOATS + B_ROT, i * BODY_FLOATS + B_ROT + 4);
const worldOf = (b: Float32Array, i: number, r: number[]) => { const p = rotate(vec3(), quatOf(b, i), r); return [p[0] + b[i * BODY_FLOATS], p[1] + b[i * BODY_FLOATS + 1], p[2] + b[i * BODY_FLOATS + 2]]; };
const tiltOf = (b: Float32Array, i: number) => (Math.acos(Math.min(1, Math.abs(rotate(vec3(), quatOf(b, i), [0, 0, 1])[2]))) * 180) / Math.PI;

/** One brick's steps `from`-`to` under a rule: its velocity, and every contact on it from the step's records. */
async function traceBrick(on: boolean, slot: number, from: number, to: number): Promise<void> {
  const r = makePyramid(on);
  const built = await bodiesOf(r);
  const m = built[slot * BODY_FLOATS + B_SIZE + 3], weight = m * 10;
  console.log(`\n### ${on ? 'stickByForce' : 'default'}: slot ${slot} (built at ${f(built[slot * BODY_FLOATS + 2], 2)} m), mass ${f(m, 3)} kg (weight ${f(weight, 2)} N at g 10), dt ${f(r.dt, 5)}`);
  let before = built;
  const stuckBefore = new Map<string, { stick: boolean; offset: number; born: number }>();
  for (let step = 1; step <= to; step++) {
    r.step();
    if (step < from - 4) continue;
    const b = await bodiesOf(r);
    const contacts = (await r.sim.solver.readContactList()).filter((c) => c.a === slot || c.b === slot);
    const v = [b[slot * BODY_FLOATS + B_VEL], b[slot * BODY_FLOATS + B_VEL + 1]], v0 = [before[slot * BODY_FLOATS + B_VEL], before[slot * BODY_FLOATS + B_VEL + 1]];
    const dv = [v[0] - v0[0], v[1] - v0[1]];
    const normal = [0, 0];
    let friction = 0;
    const lines: string[] = [];
    const seen = new Set<string>();
    for (const c of contacts) {
      const other = c.a === slot ? c.b : c.a, key = `${c.a}:${c.b}:${c.feature}`;
      seen.add(key);
      const was = stuckBefore.get(key);
      // The force on A is along +normal for a pushing λ_n (< 0); on B the opposite
      const sign = c.a === slot ? -1 : 1;
      normal[0] += sign * c.lam[0] * c.normal[0];
      normal[1] += sign * c.lam[0] * c.normal[1];
      const lt = Math.hypot(c.lam[1], c.lam[2]);
      friction += lt;
      const pa = worldOf(b, c.a, c.rA), pb = worldOf(b, c.b, c.rB), d = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
      const dn = d[0] * c.normal[0] + d[1] * c.normal[1] + d[2] * c.normal[2];
      const offset = Math.hypot(d[0] - dn * c.normal[0], d[1] - dn * c.normal[1], d[2] - dn * c.normal[2]);
      const born = was?.born ?? step;
      if (step >= from) lines.push(`      with slot ${other} (built at ${f(built[other * BODY_FLOATS + 2], 2)} m)${c.a === slot ? '' : ' [brick is B]'}: normal (${c.normal.map((x) => f(x, 3)).join(', ')}), λ_n ${f(c.lam[0], 2)} (${f(Math.abs(c.lam[0]) / weight, 1)}× weight), |λ_t| ${f(lt, 2)}, / cone ${f(lt / (0.5 * Math.abs(c.lam[0]) || NaN), 3)}; at the step's start ${was ? (was.stick ? `stuck, anchors ${f(was.offset * 1000, 2)} mm apart` : 'not stuck') : 'new'}; age ${step - born}; ends ${c.stick ? 'stuck' : 'not stuck'}, anchors ${f(offset * 1000, 2)} mm apart, depth ${f(-dn * 1000, 2)} mm; tangential penalty ${e(Math.max(c.pen[1], c.pen[2]))}`);
      stuckBefore.set(key, { stick: c.stick, offset, born });
    }
    for (const key of [...stuckBefore.keys()]) if (!seen.has(key)) stuckBefore.delete(key);
    if (step >= from) {
      const byNormal = [(r.dt * normal[0]) / m, (r.dt * normal[1]) / m];
      console.log(`  step ${step}: height ${f(b[slot * BODY_FLOATS + 2], 3)} m, vertical speed ${f(b[slot * BODY_FLOATS + B_VEL + 2], 3)}, tilt ${f(tiltOf(b, slot), 2)}°; horizontal velocity (${f(v[0], 3)}, ${f(v[1], 3)}) m/s, change (${f(dv[0], 3)}, ${f(dv[1], 3)}) = ${f(Math.hypot(dv[0], dv[1]), 3)}; from built ${f(fromBuilt(b, built, slot) * 1000, 2)} mm; the normal rows alone would give (${f(byNormal[0], 3)}, ${f(byNormal[1], 3)}) = ${f(Math.hypot(byNormal[0], byNormal[1]), 3)}; the friction rows at most ${f((r.dt * friction) / m, 3)}; contacts ${contacts.length}`);
      if (lines.length) console.log(lines.join('\n'));
    }
    before = b;
  }
  r.sim.destroy();
}

if (want('brick')) {
  // Pass 1
  let worst = -1, T = 0;
  {
    const r = makePyramid(true);
    const built = await bodiesOf(r);
    const n = Math.floor(built.length / BODY_FLOATS);
    const track: Float32Array[] = [];
    for (let k = 1; k <= 600; k++) { r.step(); if (k <= 200 || k === 600) track.push(await bodiesOf(r)); }
    const end = track[track.length - 1];
    let most = 0;
    for (let i = 0; i < n; i++) if (end[i * BODY_FLOATS + B_SIZE + 3] > 0 && fromBuilt(end, built, i) > most) { most = fromBuilt(end, built, i); worst = i; }
    T = track.findIndex((b) => fromBuilt(b, built, worst) > 0.005) + 1;
    console.log(`brick, pass 1 (the option): slot ${worst}, built at height ${f(built[worst * BODY_FLOATS + 2], 2)} m, ${f(most * 1000, 2)} mm from built at 600; first over 5 mm at step ${T}`);
    r.sim.destroy();
  }
  for (const on of [true, false]) await traceBrick(on, worst, T - 8, T + 6);
}

// ---- upstream of the thrown brick (stated in the header before its run) ----------------------------------------------------

if (want('brick2')) {
  const LAST = 65;
  const runs: Float32Array[][] = [];
  let built: Float32Array = new Float32Array(0);
  for (const on of [false, true]) {
    const r = makePyramid(on);
    built = await bodiesOf(r);
    const track: Float32Array[] = [built];
    for (let k = 1; k <= LAST; k++) { r.step(); track.push(await bodiesOf(r)); }
    runs.push(track);
    r.sim.destroy();
  }
  const n = Math.floor(built.length / BODY_FLOATS);
  const bricks = Array.from({ length: n }, (_, i) => i).filter((i) => built[i * BODY_FLOATS + B_SIZE + 3] > 0);
  // A brick has landed once its vertical speed has risen above −1 m/s after falling
  const landed = (track: Float32Array[], i: number, k: number) => { for (let j = 1; j <= k; j++) if (track[j][i * BODY_FLOATS + B_VEL + 2] > -1 && track[j - 1][i * BODY_FLOATS + B_VEL + 2] < -1) return j; return 0; };
  for (let k = 20; k <= LAST; k += 5) console.log(`brick2, step ${k}: landed bricks tilted over 2°: default ${bricks.filter((i) => landed(runs[0], i, k) && tiltOf(runs[0][k], i) > 2).length}, stickByForce ${bricks.filter((i) => landed(runs[1], i, k) && tiltOf(runs[1][k], i) > 2).length}; largest tilt ${f(Math.max(...bricks.map((i) => tiltOf(runs[0][k], i))), 2)}° / ${f(Math.max(...bricks.map((i) => tiltOf(runs[1][k], i))), 2)}°; largest height difference between the rules ${f(Math.max(...bricks.map((i) => Math.abs(runs[0][k][i * BODY_FLOATS + 2] - runs[1][k][i * BODY_FLOATS + 2]))) * 1000, 1)} mm`);
  const first: { step: number; slot: number }[][] = [[], []];
  for (const [which, other] of [[1, 0], [0, 1]] as const) {
    const seen = new Set<number>();
    for (let k = 1; k <= LAST && first[which].length < 10; k++) for (const i of bricks) {
      if (seen.has(i) || !(tiltOf(runs[which][k], i) > 2 && tiltOf(runs[other][k], i) < 1)) continue;
      seen.add(i);
      first[which].push({ step: k, slot: i });
    }
    console.log(`brick2, the first bricks tilted over 2° under ${which ? 'the option' : 'the default'} while under 1° under the other: ${first[which].map((x) => `slot ${x.slot} (built at ${f(built[x.slot * BODY_FLOATS + 2], 2)} m, landed at step ${landed(runs[which], x.slot, x.step) || 'not yet'} / ${landed(runs[other], x.slot, x.step) || 'not yet'}) at step ${x.step}: ${f(tiltOf(runs[which][x.step], x.slot), 2)}° against ${f(tiltOf(runs[other][x.step], x.slot), 2)}°`).join('; ') || 'none'}`);
  }
  for (const slot of [112, 111]) for (const [which, label] of [[0, 'default'], [1, 'stickByForce']] as const) {
    console.log(`brick2, slot ${slot}, ${label}, steps 50-63: ${Array.from({ length: 14 }, (_, j) => 50 + j).map((k) => { const b = runs[which][k], o = slot * BODY_FLOATS; return `${k}: z ${f(b[o + 2], 3)} tilt ${f(tiltOf(b, slot), 2)}° v (${f(b[o + B_VEL], 2)}, ${f(b[o + B_VEL + 1], 2)}, ${f(b[o + B_VEL + 2], 2)})`; }).join('; ')}`);
  }
  if (first[1].length) {
    const { step, slot } = first[1][0];
    console.log(`\nbrick2, tracing slot ${slot} over steps ${step - 3}-${step + 2}`);
    for (const on of [true, false]) await traceBrick(on, slot, step - 3, step + 2);
  }
}

// ---- slot 109 (stated in the header before its run) -------------------------------------------------------------------------

if (want('brick3')) {
  for (const on of [false, true]) {
    const r = makePyramid(on);
    const built = await bodiesOf(r);
    const tracks: Float32Array[] = [built];
    const touch = new Set<number>([109, 110]);
    for (let k = 1; k <= 62; k++) {
      r.step();
      tracks.push(await bodiesOf(r));
      if (k >= 54) for (const c of await r.sim.solver.readContactList()) if (c.a === 109 || c.b === 109 || c.a === 110 || c.b === 110) { touch.add(c.a); touch.add(c.b); }
    }
    r.sim.destroy();
    console.log(`\n### brick3, ${on ? 'stickByForce' : 'default'}: height, vertical speed, tilt over steps 54-62`);
    for (const i of [...touch].sort((x, y) => x - y)) console.log(`  slot ${i} (built at ${f(built[i * BODY_FLOATS + 2], 2)} m): ${Array.from({ length: 9 }, (_, j) => 54 + j).map((k) => `${k}: ${f(tracks[k][i * BODY_FLOATS + 2], 3)} ${f(tracks[k][i * BODY_FLOATS + B_VEL + 2], 2)} ${f(tiltOf(tracks[k], i), 2)}°`).join('; ')}`);
  }
  for (const on of [true, false]) await traceBrick(on, 109, 57, 62);
}

// ---- the gap at the step before (stated in the header before its run) ------------------------------------------------------

if (want('brick4')) {
  for (const on of [false, true]) {
    const r = makePyramid(on);
    const built = await bodiesOf(r);
    const n = Math.floor(built.length / BODY_FLOATS);
    const row = (z: number) => Array.from({ length: n }, (_, i) => i).filter((i) => built[i * BODY_FLOATS + B_SIZE + 3] > 0 && Math.abs(built[i * BODY_FLOATS + 2] - z) < 0.01);
    const tracks: Float32Array[] = [built];
    const pairs = new Map<number, Set<string>>();
    for (let k = 1; k <= 63; k++) {
      r.step();
      tracks.push(await bodiesOf(r));
      if (k === 61 || k === 63) pairs.set(k, new Set((await r.sim.solver.readContactList()).flatMap((c) => [`${c.a}:${c.b}`, `${c.b}:${c.a}`])));
    }
    r.sim.destroy();
    console.log(`\n### brick4, ${on ? 'stickByForce' : 'default'} (brick size record ${[0, 1, 2].map((j) => f(built[112 * BODY_FLOATS + B_SIZE + j], 3)).join(' × ')})`);
    for (const [upper, lower, at] of [[10.7, 9.85, 60], [11.55, 10.7, 62]] as const) {
      const lines: string[] = [];
      for (const i of row(upper)) for (const j of row(lower)) {
        if (!(Math.abs(built[i * BODY_FLOATS] - built[j * BODY_FLOATS]) < 1)) continue;
        const b = tracks[at], height = built[i * BODY_FLOATS + B_SIZE + 2];
        const gap = b[i * BODY_FLOATS + 2] - b[j * BODY_FLOATS + 2] - height;
        lines.push(`${i} over ${j}: gap ${f(gap * 1000, 3)} mm, ${pairs.get(at + 1)!.has(`${i}:${j}`) ? 'CONTACT' : 'no contact'} in step ${at + 1}, ${tracks[at + 1][i * BODY_FLOATS + B_VEL + 2] > -1 ? 'STOPPED' : 'falls on'} (v_z ${f(tracks[at + 1][i * BODY_FLOATS + B_VEL + 2], 2)})`);
      }
      console.log(`  rows built at ${upper} over ${lower} m, gaps at the end of step ${at}:\n    ${lines.join('\n    ')}`);
    }
  }
}

// ---- caught and tunnelled landings over the ensemble (stated in the header before its run) ----------------------------------

if (want('brick5')) {
  const rules: [string, object][] = [['default', {}], ['stickByForce', { stickByForce: true }], ['stickByForce, limit 3 mm', { stickByForce: true, stickSlipLimit: 0.003 }]];
  const opts = pyramidScene.options ?? {};
  const own = typeof pyramidScene.params === 'function' ? pyramidScene.params(opts) : pyramidScene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  for (const [name, ruleOpts] of rules) {
    console.log(`\n### brick5, ${name} (${load()})`);
    for (let k = 0; k < 5; k++) {
      const ref = new Solver();
      pyramidScene.build(ref, opts);
      const dyn = ref.bodies.filter((b) => b.mass > 0);
      if (k > 0) { const b = dyn[Math.floor((k * dyn.length) / 5)]; b.positionLin[0] += 1e-5; b.initialLin[0] += 1e-5; }
      const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, capacity: pyramidScene.capacity?.(opts), ...ruleOpts });
      const read = async () => { await gpu.queue.onSubmittedWorkDone(); return new Float32Array(await solver.readBodies()); };
      const built = await read();
      const n = ref.bodies.length, at = (b: Float32Array, i: number, j: number) => b[i * BODY_FLOATS + j];
      const bricks = Array.from({ length: n }, (_, i) => i).filter((i) => ref.bodies[i].mass > 0);
      const levels = [...new Set(bricks.map((i) => Math.round(at(built, i, 2) * 100)))].sort((a, b) => a - b);
      const rowOf = (i: number) => levels.indexOf(Math.round(at(built, i, 2) * 100));
      const under = (i: number) => bricks.filter((j) => rowOf(j) === rowOf(i) - 1 && Math.abs(at(built, i, 0) - at(built, j, 0)) < 1 && Math.abs(at(built, i, 1) - at(built, j, 1)) < 0.3);
      const landed = new Map<number, { step: number; depth: number; gapBefore: number; on: number }>();
      let prev = built;
      for (let step = 1; step <= 900; step++) {
        Object.assign(solver.params, params, { up: REF_UP });
        solver.step();
        if (step > 150) continue;
        const b = await read();
        for (const i of bricks) {
          if (landed.has(i) || rowOf(i) === 0 || !(at(b, i, B_VEL + 2) - at(prev, i, B_VEL + 2) > 2)) continue;
          const height = at(built, i, B_SIZE + 2);
          let depth = -Infinity, on = -1, gapBefore = NaN;
          for (const j of under(i)) { const d = height - (at(b, i, 2) - at(b, j, 2)); if (d > depth) { depth = d; on = j; gapBefore = at(prev, i, 2) - at(prev, j, 2) - height; } }
          landed.set(i, { step, depth, gapBefore, on });
        }
        prev = b;
      }
      const end = await read();
      solver.destroy();
      const far = bricks.filter((i) => fromBuilt(end, built, i) > 0.04);
      const odd: string[] = [];
      let caught = 0, tunnelled = 0, between = 0;
      for (let r = 1; r < levels.length; r++) {
        const row = bricks.filter((i) => rowOf(i) === r && landed.has(i));
        const c = row.filter((i) => landed.get(i)!.depth < 0.04), t = row.filter((i) => landed.get(i)!.depth > 0.1);
        caught += c.length; tunnelled += t.length; between += row.length - c.length - t.length;
        if (c.length && t.length) for (const i of c.length <= t.length ? c : t) { const l = landed.get(i)!; odd.push(`row ${r} slot ${i} (step ${l.step}, depth ${f(l.depth * 1000, 1)} mm on ${l.on}, gap before ${f(l.gapBefore * 1000, 3)} mm)`); }
      }
      console.log(`  run ${k}: thrown ${far.length ? `YES (${far.length} over 40 mm, largest ${f(Math.max(...far.map((i) => fromBuilt(end, built, i))) * 1000, 0)} mm)` : 'no'}; landings caught ${caught}, tunnelled ${tunnelled}, between ${between}, none seen ${bricks.filter((i) => rowOf(i) > 0 && !landed.has(i)).length}; odd ones out ${odd.length}${odd.length ? `: ${odd.slice(0, 4).join('; ')}${odd.length > 4 ? '; ...' : ''}` : ''}`);
    }
  }
}

// ---- the fresh flat push (stated in the header before its run) --------------------------------------------------------------

if (want('push')) {
  const G = 9.81, MU = 0.5, SIDE = 0.3, V = 2, coulomb = (V * V) / (2 * MU * G);
  const run = async (size: [number, number, number], top: number, x0: number, trace: boolean) => {
    const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0] });
    world.addBox({ size, position: [0, top - size[1] / 2, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [x0, top + SIDE / 2, 0], friction: MU, velocity: [V, 0, 0] })!;
    await world.read();
    const weight = SIDE ** 3 * G, lines: string[] = [];  // density 1
    let stop = 0;
    for (let k = 1; k <= 600 && !stop; k++) {
      world.step();
      await world.read();
      if (trace) {
        const cs = await world.solver.readContactList();
        const n = cs.reduce((t, c) => t + Math.abs(Math.min(c.lam[0], 0)), 0), t = Math.hypot(cs.reduce((a, c) => a + c.lam[1], 0), cs.reduce((a, c) => a + c.lam[2], 0));
        lines.push(`      step ${k}: v_x ${f(box.velocity[0], 4)} m/s, height ${f((box.position[1] - top - SIDE / 2) * 1000, 3)} mm, contacts ${cs.length} (stuck ${cs.filter((c) => c.stick).length}), Σλ_n ${f(n / weight, 3)} × weight, friction ${f(t / (MU * n), 3)} × μΣλ_n, largest tangential penalty ${Math.max(0, ...cs.map((c) => Math.max(c.pen[1], c.pen[2]))).toExponential(2)}, normal penalty ${Math.max(0, ...cs.map((c) => c.pen[0])).toExponential(2)}`);
      }
      if (box.velocity[0] < 1e-3) stop = k;
    }
    const d = box.position[0] - x0;
    world.destroy();
    return { stop, d, lines };
  };
  console.log(`\n### push: a fresh 2 m/s push on a flat floor, default rule; Coulomb ${f(coulomb * 1000, 3)} mm (${load()})`);
  for (const size of [[40, 1, 40], [600, 1, 4], [600, 1, 40], [40, 1, 4]] as [number, number, number][]) for (const top of [0, 100.5]) for (const x0 of [0, -10]) {
    const r = await run(size, top, x0, false);
    console.log(`  floor ${size.join('×')} m, top at y ${top}, box at x ${x0}: stops at step ${r.stop}, ${f(r.d * 1000, 3)} mm (${r.d / coulomb >= 1 ? '+' : ''}${f((r.d / coulomb - 1) * 100, 2)}%)`);
  }
  for (const [size, top, x0] of [[[600, 1, 4], 100.5, 0], [[40, 1, 40], 0, -10]] as [[number, number, number], number, number][]) {
    const r = await run(size, top, x0, true);
    console.log(`  trace, floor ${size.join('×')} m, top at y ${top}, box at x ${x0}: stops at step ${r.stop}, ${f(r.d * 1000, 3)} mm\n${r.lines.join('\n')}`);
  }
}

// ---- the fresh push that begins a step late (stated in the header before its run) -------------------------------------------

if (want('push2')) {
  const G = 9.81, MU = 0.5, SIDE = 0.3, V = 2;
  const run = async (top: number, lift: number, extra: object) => {
    const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0], ...extra });
    world.addBox({ size: [40, 1, 40], position: [0, top - 0.5, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, top + SIDE / 2 + lift, 0], friction: MU, velocity: [V, 0, 0] })!;
    await world.read();
    let stop = 0, first = 0, x1 = NaN, v1 = NaN, pen = 0;
    for (let k = 1; k <= 600 && !stop; k++) {
      const x = box.position[0], v = box.velocity[0];
      world.step();
      await world.read();
      const cs = await world.solver.readContactList();
      if (!first && cs.length) { first = k; x1 = x; v1 = v; }
      pen = Math.max(pen, ...cs.map((c) => Math.max(c.pen[1], c.pen[2])));
      if (box.velocity[0] < 1e-3) stop = k;
    }
    const d = box.position[0] - x1, coulomb = (v1 * v1) / (2 * MU * G);
    world.destroy();
    return `first contact in step ${first} (at ${f(v1, 3)} m/s), stops at step ${stop}, ${f(d * 1000, 3)} mm from the start of that step against Coulomb's ${f(coulomb * 1000, 3)} (${d >= coulomb ? '+' : ''}${f((d / coulomb - 1) * 100, 2)}%), largest tangential penalty ${pen.toExponential(2)}`;
  };
  console.log(`\n### push2 (${load()})`);
  const cases: [string, number, number, object][] = [
    ['top at 0, as built', 0, 0, {}], ['(a) top at 0, built 1 µm above', 0, 1e-6, {}], ['top at 100.5, as built', 100.5, 0, {}], ['(b) top at 100.5, built 0.1 mm into it', 100.5, -1e-4, {}],
    ['(c) top at 100.5, as built, 20 iterations', 100.5, 0, { iterations: 20 }], ['(c) top at 100.5, as built, 50 iterations', 100.5, 0, { iterations: 50 }],
    ['(d) top at 100.5, as built, frictionPenaltyReset', 100.5, 0, { frictionPenaltyReset: true }], ['(e) top at 0, dropped from 10 mm', 0, 0.01, {}], ['(e) top at 0, dropped from 10 mm, frictionPenaltyReset', 0, 0.01, { frictionPenaltyReset: true }],
  ];
  for (const [name, top, lift, extra] of cases) console.log(`  ${name}: ${await run(top, lift, extra)}`);
}

// ---- thrown runs of 20 by rule (stated in the header before its run) --------------------------------------------------------

if (want('brick6') || want('brick7') || parts.includes('brick8')) {
  const rules8: [string, object, object?][] = [
    ['default', {}], ['stickByForce', { stickByForce: true }], ['stickByForce, ccd 4.8 m/s', { stickByForce: true }, { ccdMinSpeed: 4.8 }],
    ...[4.8, 2, 1].map((v): [string, object, object] => [`stickByForce, ccd ${v} m/s, ccdDynamic`, { stickByForce: true, ccdDynamic: true }, { ccdMinSpeed: v }]),
    ...[4.8, 1].map((v): [string, object, object] => [`ccd ${v} m/s, ccdDynamic`, { ccdDynamic: true }, { ccdMinSpeed: v }]),
  ];
  const rules6: [string, object][] = [['default', {}], ['stickByForce', { stickByForce: true }], ...[10, 5, 3, 2, 1, 0.5].map((x): [string, object] => [`limit ${x} mm`, { stickByForce: true, stickSlipLimit: x / 1000 }])];
  const rules7: [string, object][] = [...[50, 20, 10, 5, 2].map((x): [string, object] => [`depth limit ${x} mm`, { stickByForce: true, stickDepthLimit: x / 1000 }]), ['depth limit 5 mm, slip limit 3 mm', { stickByForce: true, stickDepthLimit: 0.005, stickSlipLimit: 0.003 }]];
  const rules: [string, object, object?][] = [...(want('brick6') ? rules6 : []), ...(want('brick7') ? rules7 : []), ...(parts.includes('brick8') ? rules8 : [])];
  if (want('brick7') && !('stickDepthLimit' in new Solver())) { console.log('brick7: stickDepthLimit was withdrawn (header); it exists in commit 3689220 only'); process.exit(0); }
  const opts = pyramidScene.options ?? {};
  const own = typeof pyramidScene.params === 'function' ? pyramidScene.params(opts) : pyramidScene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  console.log(`\n### brick6, brick7: the Pyramid, 20 runs a rule, largest horizontal move from built at step 900 (mm) (${load()})`);
  for (const [name, ruleOpts, ruleParams] of rules) {
    const most: number[] = [];
    let over10 = 0;
    for (let k = 0; k < 20; k++) {
      const ref = new Solver();
      pyramidScene.build(ref, opts);
      const dyn = ref.bodies.filter((b) => b.mass > 0);
      if (k > 0) { const b = dyn[Math.floor((k * dyn.length) / 20)]; b.positionLin[0] += 1e-5; b.initialLin[0] += 1e-5; }
      const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, capacity: pyramidScene.capacity?.(opts), ...ruleOpts });
      const read = async () => { await gpu.queue.onSubmittedWorkDone(); return new Float32Array(await solver.readBodies()); };
      const built = await read();
      for (let step = 1; step <= 900; step++) { Object.assign(solver.params, params, ruleParams ?? {}, { up: REF_UP }); solver.step(); if (step % 50 === 0) await gpu.queue.onSubmittedWorkDone(); }
      const end = await read();
      solver.destroy();
      most.push(Math.max(...ref.bodies.map((b, i) => (b.mass > 0 ? fromBuilt(end, built, i) : 0))));
      over10 += ref.bodies.filter((b, i) => b.mass > 0 && fromBuilt(end, built, i) > 0.01).length;
    }
    console.log(`  ${name}: thrown (a brick over 40 mm) in ${most.filter((x) => x > 0.04).length} of 20; largest per run: ${most.map((x) => f(x * 1000, 0)).join(' ')}${parts.includes('brick8') ? `; bricks over 10 mm, all runs: ${over10}` : ''}`);
  }
}

process.exit(0);
