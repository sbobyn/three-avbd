// STE-3760, the heavy brick on a light one under `ccd` (the lead's follow-up to #402, 2026-12-06). With `ccd` alone a
// heavy brick (density ratio 10) dropped at 20-30 m/s on a light dynamic brick resting on the floor leaves upward at
// 3.56-5.38 m/s, against 0.81-1.70 without `ccd` (scripts/dynamic-landings.ts `energy`; no energy is added, it is a
// bounce). Which row returns it, how common the configuration is in the shipped scenes, and the narrowest change that
// removes it, as a script-only variant (the device's createShaderModule wrapped here; nothing in src changes).
// Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX 1080. No default is changed.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-heavy-on-light.ts <part>...
//
// The case (as `energy`'s floor case): World defaults (dt 1/60, 10 iterations, margin 10 mm), sleep off; a fixed floor,
// B a 1 × 0.5 × 1 m brick of density 1 at rest on it, A the same brick of density `ratio` dropped level on it at v,
// 8 phases of the step. A has the higher index.
//
// Parts and predictions, each committed before its run.
//   trace    ratio 10, 30 m/s, the phase with the largest upward speed of A under `ccd: { minSpeed: 1 }`; arms: no
//            ccd, ccd at 1 m/s. Every step from A's release for 40 steps: A's and B's height and vertical velocity,
//            the A-B overlap and B's depth in the floor (both past rest), and for each of the two pairs (A-B, B-floor)
//            its points, how many are open (anchors over 1 mm apart along the normal), the sum of the normal λ and
//            the largest normal penalty as left by the step.
//            Predicted (2026-12-06): H1 (55%) under ccd the B-floor pair's normal λ, summed, is under a tenth of the
//            A-B pair's in at least 3 of the steps in which B sinks (its push is not carried: the impact bit, set while
//            B is a mover), where without ccd it is over half; H2 (50%) A's upward speed first passes 1 m/s in a
//            step in which B's depth in the floor falls by over 50 mm (the floor throws B, and B throws A); H3 (60%)
//            in that step the B-floor points are closed, not open (it is not the speculative row).
//            Outcome (2026-12-06, load 83-167, on the stack's top b36b6bc, default text = main's): the bounce is ONE
//            step, the first in which A and B have contacts (step 2). Upward speed of A by phase under ccd 0.24-5.38
//            m/s (phases 3-7 over 1). In phase 7: without ccd A stops (0.17 m/s) and B lifts 2.4 mm; with ccd A
//            leaves at 5.38 and B at 3.08, both moved up in that one step (90 and 51 mm), and B is never below its
//            rest in that phase. H1 MISSED: B does not sink in phase 7, and in step 2 the B-floor Σλn (-1.08e4) equals
//            A-B's (-1.07e4). H2 held (B rises 51.4 mm in the step A passes 1 m/s). H3 NOT MEASURED: this readout's
//            "open" is the anchors' separation at the step's END, so it counts contacts that came apart in the step,
//            not speculative rows; `trace2` reads the stored C0 and the impact bit instead.
//   trace2   the same case, phases 7 and the one with B deepest in the floor under ccd, both arms; per step and per
//            pair (A-B, B-floor and A-floor), from the raw contact records as the step left them: points, those
//            open at the step's start (C0 normal over the margin: a speculative row), those carrying CCD_IMPACT_BIT,
//            Σ normal λ, largest normal penalty.
//            Predicted (2026-12-08, before its run): K1 (60%) under ccd, in the step A first meets B, an A-floor
//            manifold exists and every point of it is open (A's sweep reaches the floor), and no B-floor point
//            carries the impact bit. K2 (55%) in the phase where B sinks deepest, B-floor points carry the impact bit
//            in at least one step in which B sinks (B a mover toward the floor; its warm start then zeroed). K3
//            (50%) without ccd no point of any pair is open or carries the bit (the bit is ccd's; no speculative
//            rows without it).
//            Outcome (2026-12-08, load 168, on main a420556 + this script). B deepest in the floor by phase under ccd
//            16, 40, 22, 209, 154, 111, 74, 0 mm. K1 HELD: in step 2 (A first meets B) under ccd an A-floor manifold
//            exists, 4 points, all open at the step's start, no impact bit on B-floor; its λ is 0 at the end of the
//            step and its penalty 1.80e4 (phase 7) and 1.88e4 (phase 3): A's mass-penalty floor, ten times B-floor's
//            1.80e3. The solve adds a row's penalty to the body's Hessian whatever its force (wgsl-solve.ts: addRow
//            takes k.pen.x with ev.F.x clamped to 0), so this open row stiffens A along the normal by 4 × 1.8e4 with
//            no force. It is the only pair that differs in that step, and in it the solve ends differently: phase 7,
//            A 5.38 m/s up and B lifted 51 mm (without ccd 0.17 m/s, 2.4 mm); phase 3, A 1.05 and B lifted 10.7 mm
//            (0.32, 2.4 mm). K2 MISSED as written: in phase 3 the B-floor points carry the bit in step 4 (4 of 4,
//            λ 0), after B has stopped sinking; B sinks in step 3 with NO B-floor manifold at all (lifted 10.7 mm in
//            step 2, past the floor's contact range, B at 0.64 m/s is not a mover) and the A-B row drives it down at
//            13.2 m/s, 209 mm into the floor, where it then rises at 1%/step under a heavy A. K3 held.
//   variants the same drop grid as `energy` (ratios 0.1, 1, 10 × 5, 10, 20, 30 m/s × 8 phases, 120 steps), arms: no
//            ccd; ccd at 1 m/s (`plain`); and two script-only rewrites under ccd at 1 m/s (createShaderModule wrapped):
//              `inert`  in the solve, a contact row open at the step's start (c0x over the margin) whose normal force
//                       is 0 adds no stiffness (its three rows' penalty taken as 0 in the Hessian; as
//                       scripts/ccd-default-capsules.ts `inert`);
//              `warm`   the impact bit is set but never acted on (the warm start of a closed padded contact kept).
//            Readouts per cell: A's largest upward speed, B's deepest in the floor, the largest E(k) - E(0) over the
//            incoming kinetic energy. And `ccd`'s own job under each: the mesh-wall shots of
//            tests-gpu/ccd-rebound.gpu.test.ts (box and hull at 50, 100, 200 m/s, density 1, and 50 m/s at 1000; each
//            must stop, not pass, and move back out under 0.1 m/s), and a brick at 30 m/s onto the fixed floor, 8
//            phases (deepest past rest; upward speed after).
//            Predicted (2026-12-08, before its run): L1 (60%) `inert` brings A's largest upward speed at ratio 10, 20
//            and 30 m/s to no more than no ccd's + 0.3 m/s (0.81 and 1.70 there), and B's deepest in the floor under
//            20 mm in every cell. L2 (55%) `warm` alone does not: ratio 10 at 30 m/s still over 3 m/s. L3 (60%)
//            `inert` keeps ccd's job: every shot stops, none passes or moves back out at 0.1 m/s or more, and the
//            brick on the floor stops within 5 mm past rest (plain's figure to within 1 mm). L4 (70%) no arm passes
//            E(0) by over 1% of the incoming in any cell.
//   common   how often the configuration occurs in shipped scenes with `ccd: true` (4.8 m/s): playground Pyramid, Box
//            Pile (4k), Wall Smash (2k), Jointed Drop (34k), and the ragdoll pile page; 300 steps (the pile 600).
//            Counted each step from the raw records: open padded manifolds of a dynamic body with a fixed body (every
//            point open at the step's start) in a step in which that body also has a closed manifold with another
//            dynamic body: "loaded open rows", per 1,000 dynamic body-steps, and the bodies they touch. Also the
//            fastest dynamic body over the last 100 steps under `plain` and `inert`.
//            Predicted: M1 (55%) loaded open rows in every one of the five, under 50 per 1,000 body-steps in each;
//            most in Wall Smash and the Pyramid's first 60 steps (bodies falling onto bodies near the ground).
//
// `variants` outcome (2026-12-08, load 86-150, other workers' jobs; counts and speeds, no timings). `plain` reproduces
// `energy` to the digit. L1 MISSED in one clause: `inert` brings A's largest upward speed at ratio 10 to 0.78 and 1.55
// m/s at 20 and 30 m/s (no ccd 0.81 and 1.70; plain 3.56 and 5.38): held; but B's deepest in the floor is 42.0 mm at
// ratio 10, 30 m/s (no ccd 8.6, plain 209.2): "under 20 mm in every cell" missed. Ratio 1 improves too (30 m/s: 1.60
// against plain's 1.83, B 3.6 mm against 16.3); ratio 0.1 within 0.1 m/s of plain. L2 held: `warm` is plain to the
// digit on the grid. L3 held: `inert`'s shots and floor brick equal plain's to the digit (0 of 8 past the bound; 3.2
// mm, 0.002 m/s). And `warm` loses ccd's job: 4 of 8 shots back out at 0.055-1.824 m/s and the floor brick leaves at
// 1.161 m/s, which is what the impact bit is for. L4 held: no arm's energy passes its start in any cell.
// `common` outcome (2026-12-08, load 99-132; one run a scene). M1 MISSED twice: the Pyramid has none (0); "most in Wall
// Smash and the Pyramid's first 60 steps" missed (per 1,000 body-steps Box Pile (4k) 0.38, Wall Smash (2k) 0.33,
// Jointed Drop (34k) 0.16, ragdoll pile 0.15; most in total Jointed Drop, 1,655 on 1,153 bodies). "Under 50 per 1,000"
// held: 0.15-0.38. Fastest body over the last 100 steps, plain against inert (one run each, chaotic scenes): Pyramid
// 0.11 / 0.12, Box Pile 11.06 / 11.27, Wall Smash 27.39 / 27.36, Jointed Drop 15.56 / 12.90, ragdoll pile 0.37 / 1.04.
//
// Added 2026-12-08 on the lead's approval of the checks before building `inert` (branch ste-3760-ccd-inert-open-rows
// from main d2aa4a3), before either part ran.
//   ensemble the ragdoll pile page (ccd: true) and the playground's Jointed Drop (34k) (ccd at 4.8 m/s), 600 steps, 5
//            runs an arm, plain and inert, run k with gravity × (1 + k·1e-6) (a nudge; GPU runs differ anyway). Per
//            run, rigid bodies, as scripts/stick-default-gpu.ts `scenes`: movers over 1 mm over steps 540-600, kinetic
//            energy at 600 (½mv² + ½ω·Iω), lost (not finite or over 1 km out); and the fastest body over steps
//            501-600 sampled every 10 (the reading of `common`).
//            Verdict, fixed here (the `scenes` rule with each side's 5 runs for its two): WORSE if inert loses a body
//            in a run while plain loses none in any, or inert's median movers exceed plain's largest by over 20% and
//            over 5 bodies, or inert's median energy exceeds plain's largest by over 2× and 1e-3 J; BETTER on the
//            mirror against plain's smallest; SAME if neither and each of inert's medians (movers, energy, fastest)
//            lies within plain's range; else DIFFERENT.
//            Predicted: N1 (60%) the ragdoll pile is SAME or DIFFERENT, not WORSE, and inert's median fastest over
//            501-600 is within plain's 5-run range or under it (`common`'s 1.04 against 0.37 was one run's draw). N2
//            (55%) Jointed Drop is not WORSE.
//   trace42  ratio 10, 30 m/s under inert: the phase with B deepest in the floor, `trace2`'s raw records for steps
//            1-15, inert and plain.
//            Predicted: P1 (50%) it is `trace2`'s phase-3 path, smaller: in the step A meets B, B is lifted past the
//            floor's contact range (the B-floor manifold absent the step after), and the depth is made in that step.
// `trace42` outcome (2026-12-08, load 67-78). B's deepest in the floor under inert by phase 16.0, 42.0, 0, 1.9, 5.0,
// 8.8, 0, 0 mm. P1 MISSED (2026-12-08): it is not trace2's phase-3 path. In phase 1, A is first seen 399 mm into B in
// step 1 (two dynamic bodies: `ccd` alone does not pad them; `ccdDynamic` does), and B is pressed 40.2 mm into the
// floor in step 2 under inert and under plain alike (the two are the same through step 2; after it plain's B rises,
// 37.6 mm at step 3, and inert's stays at 42.0 and returns at 0.4 mm a step). The 42 mm is the dynamic-dynamic first
// contact's depth, not inert's doing.
// `ensemble` outcome (2026-12-08, load 50-78, other workers' jobs). Ragdoll pile: plain movers 446-482, KE 0.024-0.549
// J, fastest 0.18-0.49 m/s; inert movers 438-464, KE 0.020-0.239 J, fastest 0.21-1.29 m/s (0.88, 1.29, 0.21, 0.70,
// 0.37); none lost; verdict DIFFERENT (inert's median fastest 0.70 m/s above plain's range; movers and KE within or
// under it). N1: "not WORSE" held; "inert's median fastest within plain's range or under it" MISSED (2026-12-08).
// Jointed Drop (34k): plain movers 33,564-33,785, KE 89.5-259 J, fastest 6.62-9.05 m/s; inert 33,698-33,805, 61.3-175
// J, 5.81-8.10 m/s; none lost; verdict SAME. N2 held.
//
// Added 2026-12-08 after `ensemble`'s ragdoll pile (DIFFERENT, inert's median fastest 0.70 m/s against plain's
// 0.18-0.49) and before its run. `inert` tests c0x > margin, which is any row whose anchors are apart at the step's
// start, not only the rows `ccd` padded: a padded open row stores (gap + margin) / (1 − α) (α 0.99: over 1 m), an
// ordinary one gap + margin (wgsl-collision.ts makeContacts and the reuse path).
//   openrows the ragdoll pile page (ccd: true) and Jointed Drop (34k) (ccd at 4.8 m/s), plain, one run, 600 steps, read
//            every 10th step in 1-100 and 501-600: rows (points) open at the step's start, split into padded
//            (c0x·(1 − α) > margin) and ordinary (margin < c0x, c0x·(1 − α) ≤ margin), and of each how many end
//            the step with λn = 0, and how many of the ordinary ones are between two dynamic bodies.
//            Predicted: Q1 (60%) in the ragdoll pile over 501-600 ordinary open rows outnumber padded ones by over
//            10×, and over half of the ordinary ones end with λn = 0 (late in the pile `inert` acts mostly on rows
//            `ccd` did not pad). Q2 (55%) the same holds in Jointed Drop over 501-600.
// `openrows` outcome (2026-12-08, load 67-72). Rows read every 10th step. Ragdoll pile: steps 1-100, 12,943 rows,
// open at the start padded 6 (λn 0: 5), ordinary 1 (1); steps 501-600, 31,794 rows, padded 0, ordinary 6 (λn 0: 6; 3
// between two dynamic bodies). Jointed Drop (34k): steps 1-100, 894,413 rows, padded 199 (175), ordinary 180,003
// (179,036; 179,995 between two dynamic bodies); 501-600, 969,534 rows, padded 0, ordinary 3,617 (3,037; 3,610). Q1
// held as written (6 against 0, all 6 with λn 0), but on 6 rows: late in the pile `inert` has almost nothing to act
// on, so its fastest-body reading in `ensemble` is not traced to rows it changed there. Q2 held (3,617 against 0).
// So `inert` as tested acts on many rows `ccd` did not pad (Jointed Drop: about 180,000 in the samples of its first
// 100 steps). The option built from it (src/avbd3d/gpu/wgsl-ccd-inert.ts, `ccdInertOpenRows`) is narrowed to the
// rows `ccd` padded: C0·(1 − α) over the margin.
//
// Added 2026-12-08 with the option, before its run.
//   ensemble2 `ensemble` again (same scenes, runs, readouts and verdict rule), arms plain and `option`: the built
//            option's own text (ccdInertOpenRowsWGSL applied to the solve modules through the wrapper, so the
//            playground's GpuSim path takes it too).
//            Predicted: N3 (60%) the ragdoll pile is SAME or DIFFERENT, not WORSE, and the option's median fastest
//            over 501-600 is within plain's 5-run range or under it. N4 (65%) Jointed Drop is SAME.
//            Outcome (2026-12-08, load 45-59 at the start, 16 at the end). The plain arm repeats `ensemble`'s to the
//            digit (each run k is deterministic here). Ragdoll pile, option: movers 444-465, KE 0.018-0.242 J,
//            fastest 1.07, 1.29, 0.21, 0.63, 0.37 m/s (plain 0.20, 0.49, 0.38, 0.30, 0.18; higher in 4 of 5 runs),
//            none lost; verdict DIFFERENT (median fastest 0.63). N3: "not WORSE" held; "fastest within plain's range
//            or under" MISSED (2026-12-08). The option's runs are close to `inert`'s (0.88, 1.29, 0.21, 0.70, 0.37),
//            so the difference comes from the few padded rows (`openrows`: 6 in the sampled steps 1-100), not from
//            ordinary ones. What moves at about 1 m/s late in the pile is not identified. Jointed Drop: option movers
//            33,514-33,783, KE 59.4-203 J, fastest 7.36-9.84 m/s, none lost; verdict SAME. N4 held.

import { execSync } from 'node:child_process';
import { World, type Body, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { buildRagdollPile, COUNTS as RAGDOLL_COUNTS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { CCD_IMPACT_BIT } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { ccdInertOpenRowsWGSL } from '../src/avbd3d/gpu/wgsl-ccd-inert.ts';

const parts = process.argv.slice(2);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const f = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
if (skip || !device) { console.log(`skipped: ${skip}`); process.exit(0); }
const gpu = device;
console.log(`adapter: ${gpu.adapterInfo.vendor} · ${gpu.adapterInfo.architecture} · ${gpu.adapterInfo.description} (headless Dawn; ${load()})`);

const G = 9.81, T = 0.5, SIZE: [number, number, number] = [1, T, 1], MARGIN = 0.01, DT = 1 / 60, PHASES = 8;
type Row = { k: number; yA: number; vA: number; yB: number; vB: number; overlap: number; floor: number; ab: Pair; bf: Pair };
type Pair = { points: number; open: number; lam: number; pen: number };

/** One drop, every step read. `steps` after A's release. */
async function drop(world: Partial<WorldOptions>, v: number, ratio: number, phase: number, steps: number): Promise<Row[]> {
  const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ...world } as WorldOptions);
  const F = w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 })!;
  const B = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
  for (let k = 0; k < 60; k++) w.step();
  await w.read();
  const rest = B.position[1];
  const A = w.addBox({ size: SIZE, position: [0, B.position[1] + T + ((phase + 0.5) / PHASES) * v * DT, 0], friction: 0.5, density: ratio, velocity: [0, -v, 0] })!;
  const index = (b: Body) => (b as unknown as { index: number }).index;
  const rows: Row[] = [];
  for (let k = 1; k <= steps; k++) {
    w.step();
    await w.read();
    const cs = await w.solver.readContactList();
    const pair = (x: Body, y: Body): Pair => {
      const out = { points: 0, open: 0, lam: 0, pen: 0 };
      for (const c of cs) {
        if (!((c.a === index(x) && c.b === index(y)) || (c.a === index(y) && c.b === index(x)))) continue;
        const pa = (c.a === index(x) ? x : y).position, pb = (c.a === index(x) ? y : x).position;
        // Level bricks: the anchors' separation along the normal from the centres and the lever arms (no rotation)
        const d = c.normal[0] * (pa[0] + c.rA[0] - pb[0] - c.rB[0]) + c.normal[1] * (pa[1] + c.rA[1] - pb[1] - c.rB[1]) + c.normal[2] * (pa[2] + c.rA[2] - pb[2] - c.rB[2]);
        out.points++; if (Math.abs(d) > 1e-3 && d * Math.sign(c.normal[1] * (pa[1] - pb[1])) > 0) out.open++;
        out.lam += c.lam[0]; out.pen = Math.max(out.pen, c.pen[0]);
      }
      return out;
    };
    rows.push({ k, yA: A.position[1], vA: A.velocity[1], yB: B.position[1], vB: B.velocity[1], overlap: T - (A.position[1] - B.position[1]) - MARGIN, floor: rest - B.position[1], ab: pair(A, B), bf: pair(B, F) });
  }
  w.destroy();
  return rows;
}

if (parts.includes('trace')) {
  console.log(`\n### trace: ratio 10, 30 m/s (${load()})`);
  const CCD = { ccd: { minSpeed: 1 } } as Partial<WorldOptions>;
  let worst = 0, up = -Infinity;
  for (let p = 0; p < PHASES; p++) { const u = Math.max(...(await drop(CCD, 30, 10, p, 60)).map((r) => r.vA)); console.log(`  ccd at 1 m/s, phase ${p}: A's largest upward speed ${f(u, 2)} m/s`); if (u > up) { up = u; worst = p; } }
  for (const [name, world] of [['no ccd', {}], ['ccd at 1 m/s', CCD]] as [string, Partial<WorldOptions>][]) {
    console.log(`  ${name}, phase ${worst}: step | A y, v | B y, v | A-B overlap past rest mm | B in the floor mm | A-B points/open, Σλn, pen | B-floor points/open, Σλn, pen`);
    for (const r of await drop(world, 30, 10, worst, 40)) {
      const pr = (x: Pair) => `${x.points}/${x.open}, ${x.lam.toExponential(2)}, ${x.pen.toExponential(2)}`;
      console.log(`    ${r.k} | ${f(r.yA, 3)}, ${f(r.vA, 2)} | ${f(r.yB, 3)}, ${f(r.vB, 2)} | ${f(r.overlap * 1000)} | ${f(r.floor * 1000)} | ${pr(r.ab)} | ${pr(r.bf)}`);
    }
  }
}

/** The contact records as the last step left them, with the stored C0 normal and the raw key (the solver's own readout strips the impact bit). */
async function rawContacts(world: { solver: unknown }): Promise<{ a: number; b: number; key: number; c0x: number; lam: number; pen: number }[]> {
  const solver = world.solver as { readCounters(): Promise<{ manifolds: number; contacts: number }>; manifoldCapacity: number; contactCapacity: number; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; read(b: GPUBuffer, n: number): Promise<ArrayBuffer> };
  const c = await solver.readCounters();
  const pairs = Math.min(c.manifolds, solver.manifoldCapacity), points = Math.min(c.contacts, solver.contactCapacity), last = 1 - solver.storage.parity;
  const [mw, cw] = await Promise.all([solver.read(solver.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), solver.read(solver.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), cu = new Uint32Array(cw), cf = new Float32Array(cw);
  const out = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15); k++) {
      const w = k * CONTACT_WORDS;
      out.push({ a: mu[o], b: mu[o + 1], key: cu[w + K_RA + 3], c0x: cf[w + K_RB + 3], lam: cf[w + K_LAM], pen: cf[w + K_PEN] });
    }
  }
  return out;
}

// ---- variants and common (stated in the header before their run) --------------------------------------------------------

type Variant = 'plain' | 'inert' | 'warm' | 'option';
let variant: Variant = 'plain';
const applied: Record<string, number> = {};
const ROWS = '    addRow(&acc, l0, cross(r, l0), k.pen.x, ev.F.x);\n    addRow(&acc, l1, cross(r, l1), k.pen.y, ev.F.y);\n    addRow(&acc, l2, cross(r, l2), k.pen.z, ev.F.z);\n';
const IMPACT_LAM = '      lam = select(prev.lam, vec3f(0.0), (prev.key & 0x40000000u) != 0u);\n';
const IMPACT_COPY = 'select(k.lam, vec3f(0.0), (k.key & 0x40000000u) != 0u) * params.alpha * params.gamma';
const realModule = gpu.createShaderModule.bind(gpu);
gpu.createShaderModule = (d: GPUShaderModuleDescriptor) => {
  let code = d.code;
  if (variant === 'inert' && code.includes(ROWS)) {
    if (code.split(ROWS).length !== 2) throw new Error(`inert: the rows are not there once in ${d.label}`);
    code = code.replace(ROWS, '    let ccdPen = select(k.pen, vec3f(0.0), ev.F.x == 0.0 && k.c0x > params.contactMargin);\n' + ROWS.replaceAll('k.pen.', 'ccdPen.'));
    applied[`inert: ${d.label}`] = (applied[`inert: ${d.label}`] ?? 0) + 1;
  }
  if (variant === 'option' && code.includes(ROWS)) {
    code = ccdInertOpenRowsWGSL(code, true);
    applied[`option: ${d.label}`] = (applied[`option: ${d.label}`] ?? 0) + 1;
  }
  if (variant === 'warm' && (code.includes(IMPACT_LAM) || code.includes(IMPACT_COPY))) {
    code = code.replaceAll(IMPACT_LAM, '      lam = prev.lam;\n').replaceAll(IMPACT_COPY, 'k.lam * params.alpha * params.gamma');
    applied[`warm: ${d.label}`] = (applied[`warm: ${d.label}`] ?? 0) + 1;
  }
  return realModule({ ...d, code });
};

if (parts.includes('variants')) {
  console.log(`\n### variants (${load()})`);
  const { gridMesh } = await import('../tests/helpers/meshes.ts');
  const arms: [string, Variant, Partial<WorldOptions>][] = [['no ccd', 'plain', {}], ['plain', 'plain', { ccd: { minSpeed: 1 } } as Partial<WorldOptions>], ['inert', 'inert', { ccd: { minSpeed: 1 } } as Partial<WorldOptions>], ['warm', 'warm', { ccd: { minSpeed: 1 } } as Partial<WorldOptions>]];
  const R = 0.05, SQ = Math.SQRT1_2;
  const CUBE: number[] = [];
  for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);
  // Copied from scripts/ccd-default-capsules.ts (tests-gpu/ccd-rebound.gpu.test.ts's mesh wall with gravity)
  const shot = async (kind: 'box' | 'hull', speed: number, density: number) => {
    const world = await World.create({ device: gpu, maxBodies: 8, ccd: true });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: [0, 0, -SQ, SQ] });
      const common = { position: [2 + 0.5 * speed * DT, 2, 0] as [number, number, number], velocity: [-speed, 0, 0] as [number, number, number], density };
      const b: Body = kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], ...common })! : world.addHull({ points: CUBE, ...common })!;
      let hit = 0, passed = false, rebound = 0;
      for (let st = 1; hit === 0 ? st <= 12 : st <= hit + 12; st++) {
        world.step();
        await world.read();
        if (b.position[0] < 0) passed = true;
        if (hit === 0 && !passed && Math.abs(b.velocity[0]) < 0.1 * speed) hit = st;
        if (hit > 0) rebound = Math.max(rebound, b.velocity[0]);
      }
      return { hit, passed, rebound };
    } finally {
      world.destroy();
    }
  };
  for (const [name, v, world] of arms) {
    variant = v;
    console.log(`  ${name}:`);
    for (const ratio of [0.1, 1, 10]) {
      const cells: string[] = [];
      for (const speed of [5, 10, 20, 30]) {
        let up = 0, floor = 0, gain = -Infinity;
        for (let p = 0; p < PHASES; p++) {
          const rows = await drop(world, speed, ratio, p, 120);
          const mA = ratio * T, mB = T, keIn = 0.5 * mA * speed * speed;
          const e = (r: Row) => mA * (0.5 * r.vA * r.vA + G * r.yA) + mB * (0.5 * r.vB * r.vB + G * r.yB);
          const y0B = rows[0].yB + rows[0].floor, y0A = y0B + T + ((p + 0.5) / PHASES) * speed * DT;
          const e0 = mA * (0.5 * speed * speed + G * y0A) + mB * G * y0B;
          for (const r of rows) { up = Math.max(up, r.vA); floor = Math.max(floor, r.floor); gain = Math.max(gain, (e(r) - e0) / keIn); }
        }
        cells.push(`${speed} m/s: A up ${f(up, 2)}, B in the floor ${f(floor * 1000)} mm, gain ${f(gain * 100, 2)}%`);
      }
      console.log(`    ratio ${ratio} | ${cells.join(' | ')}`);
    }
    if (name === 'no ccd') continue;
    const shots: string[] = [];
    let bad = 0;
    for (const kind of ['box', 'hull'] as const) for (const [density, speed] of [[1, 50], [1, 100], [1, 200], [1000, 50]]) {
      const r = await shot(kind, speed, density);
      if (r.hit === 0 || r.passed || r.rebound >= 0.1) bad++;
      shots.push(`${kind}/${density}/${speed} ${f(r.rebound, 3)}${r.hit === 0 ? ' (never stopped)' : ''}${r.passed ? ' (passed)' : ''}`);
    }
    let deep = 0, back = 0;
    for (let p = 0; p < PHASES; p++) {
      const w = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ccd: { minSpeed: 1 } } as WorldOptions);
      w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
      const A = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN + ((p + 0.5) / PHASES) * 30 * DT, 0], friction: 0.5, velocity: [0, -30, 0] })!;
      for (let k = 1; k <= 60; k++) { w.step(); await w.read(); deep = Math.max(deep, T / 2 - MARGIN - A.position[1]); if (k > 2) back = Math.max(back, A.velocity[1]); }
      w.destroy();
    }
    console.log(`    ccd's job: shots ${bad} of 8 past the test's bound (${shots.join(', ')}); a brick at 30 m/s on the fixed floor: deepest past rest ${f(deep * 1000)} mm, up after ${f(back, 3)} m/s`);
  }
  variant = 'plain';
  console.log(`  modules rewritten: ${Object.entries(applied).map(([k, n]) => `${k} × ${n}`).join('; ')}`);
}

if (parts.includes('common')) {
  console.log(`\n### common: loaded open rows in shipped scenes with ccd at 4.8 m/s (${load()})`);
  type Run = { solver: { readBodies(): Promise<ArrayBuffer> }; step: () => void; destroy: () => void; steps: number };
  const playground = (name: string, steps: number): Run => {
    const scene = allScenes3D.find((x) => x.name === name)!;
    const opts = scene.options ?? {};
    const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
    const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), ccdMinSpeed: 0.08 / DT };
    const sim = createGpuSim3D(gpu, scene.name, params);
    return { solver: sim.solver as never, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy(), steps };
  };
  const ragdolls = async (steps: number): Promise<Run> => {
    const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ccd: true } as WorldOptions);
    buildRagdollPile(world, count);
    return { solver: world.solver as never, step: () => world.step(), destroy: () => world.destroy(), steps };
  };
  const cases: [string, () => Promise<Run> | Run][] = [['Pyramid', () => playground('Pyramid', 300)], ['Box Pile (4k)', () => playground('Box Pile (4k)', 300)], ['Wall Smash (2k)', () => playground('Wall Smash (2k)', 300)], ['Jointed Drop (34k)', () => playground('Jointed Drop (34k)', 300)], ['ragdoll pile (the page)', () => ragdolls(600)]];
  for (const [name, make] of cases) {
    const line: string[] = [];
    for (const v of ['plain', 'inert'] as Variant[]) {
      variant = v;
      const r = await make();
      let loaded = 0, bodySteps = 0, early = 0, fastest = 0;
      const touched = new Set<number>();
      for (let k = 1; k <= r.steps; k++) {
        r.step();
        const b = new Float32Array(await r.solver.readBodies());
        const dyn = (i: number) => b[i * BODY_FLOATS + B_SIZE + 3] > 0;
        let n = 0;
        for (let i = 0; i < b.length / BODY_FLOATS; i++) if (dyn(i)) { n++; if (k > r.steps - 100) fastest = Math.max(fastest, Math.hypot(b[i * BODY_FLOATS + B_VEL], b[i * BODY_FLOATS + B_VEL + 1], b[i * BODY_FLOATS + B_VEL + 2])); }
        bodySteps += n;
        if (v !== 'plain') continue;
        const cs = await rawContacts(r);
        // Per manifold (pair): every point open at the start, and the pair's kind
        const pairs = new Map<string, { a: number; b: number; open: boolean }>();
        for (const c of cs) { const key = `${c.a}:${c.b}`; const m = pairs.get(key); const open = c.c0x > MARGIN + 1e-4; if (m) m.open &&= open; else pairs.set(key, { a: c.a, b: c.b, open }); }
        const closedDyn = new Set<number>();
        for (const m of pairs.values()) if (!m.open && dyn(m.a) && dyn(m.b)) { closedDyn.add(m.a); closedDyn.add(m.b); }
        for (const m of pairs.values()) {
          if (!m.open || dyn(m.a) === dyn(m.b)) continue;
          const body = dyn(m.a) ? m.a : m.b;
          if (closedDyn.has(body)) { loaded++; touched.add(body); if (k <= 60) early++; }
        }
      }
      r.destroy();
      line.push(v === 'plain' ? `loaded open rows ${loaded} (${f((loaded / bodySteps) * 1000, 2)} per 1,000 body-steps; ${early} in steps 1-60), on ${touched.size} bodies; plain: fastest over the last 100 steps ${f(fastest, 2)} m/s` : `inert: ${f(fastest, 2)} m/s`);
    }
    variant = 'plain';
    console.log(`  ${name}: ${line.join('; ')}`);
  }
}

for (const [part, other] of [['ensemble', 'inert'], ['ensemble2', 'option']] as [string, Variant][]) if (parts.includes(part)) {
  console.log(`\n### ${part}: plain against ${other}, 5 runs an arm (${load()})`);
  type Run = { solver: { readBodies(): Promise<ArrayBuffer> }; step: () => void; destroy: () => void };
  const jointed = (k: number): Run => {
    const scene = allScenes3D.find((x) => x.name === 'Jointed Drop (34k)')!;
    const opts = scene.options ?? {};
    const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
    const base = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), ccdMinSpeed: 0.08 / DT };
    const params = { ...base, gravity: (base as { gravity: number }).gravity * (1 + k * 1e-6) };
    const sim = createGpuSim3D(gpu, scene.name, params);
    return { solver: sim.solver as never, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy() };
  };
  const ragdolls = async (k: number): Promise<Run> => {
    const count = RAGDOLL_COUNTS.start, o = ragdollOptions(ragdollLayout(count)) as WorldOptions;
    const g = (o.gravity ?? [0, -9.81, 0]) as [number, number, number];
    const world = await World.create({ device: gpu, ...o, ccd: true, gravity: g.map((x) => x * (1 + k * 1e-6)) as [number, number, number] } as WorldOptions);
    buildRagdollPile(world, count);
    return { solver: world.solver as never, step: () => world.step(), destroy: () => world.destroy() };
  };
  const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
  for (const [name, make] of [['ragdoll pile (the page)', ragdolls], ['Jointed Drop (34k)', jointed]] as [string, (k: number) => Promise<Run> | Run][]) {
    const res: Record<string, { movers: number; ke: number; lost: number; fastest: number }[]> = {};
    for (let k = 0; k < 5; k++) for (const v of ['plain', other] as Variant[]) {
      variant = v;
      const r = await make(k);
      let s540: Float32Array | null = null, s600 = new Float32Array(0), fastest = 0;
      for (let n = 1; n <= 600; n++) {
        r.step();
        if (n % 10 !== 0 && n !== 540) continue;
        await gpu.queue.onSubmittedWorkDone();
        const b = new Float32Array(await r.solver.readBodies());
        if (n === 540) s540 = b;
        if (n === 600) s600 = b;
        if (n > 500) for (let i = 0; i < b.length / BODY_FLOATS; i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0) fastest = Math.max(fastest, Math.hypot(b[i * BODY_FLOATS + B_VEL], b[i * BODY_FLOATS + B_VEL + 1], b[i * BODY_FLOATS + B_VEL + 2]));
      }
      r.destroy();
      let movers = 0, ke = 0, lost = 0;
      for (let i = 0; i < s600.length / BODY_FLOATS; i++) {
        const o = i * BODY_FLOATS, m = s600[o + B_SIZE + 3];
        if (!(m > 0)) continue;
        const p = [s600[o + B_POS], s600[o + B_POS + 1], s600[o + B_POS + 2]];
        if (!p.every(Number.isFinite) || Math.hypot(p[0], p[1], p[2]) > 1000) { lost++; continue; }
        if (Math.hypot(p[0] - s540![o], p[1] - s540![o + 1], p[2] - s540![o + 2]) > 1e-3) movers++;
        const vv = [s600[o + B_VEL], s600[o + B_VEL + 1], s600[o + B_VEL + 2]];
        const q = s600.subarray(o + B_ROT, o + B_ROT + 4), w0 = s600.subarray(o + B_ANGVEL, o + B_ANGVEL + 3);
        const x = -q[0], y = -q[1], z = -q[2], qw = q[3], tx = 2 * (y * w0[2] - z * w0[1]), ty = 2 * (z * w0[0] - x * w0[2]), tz = 2 * (x * w0[1] - y * w0[0]);
        const w = [w0[0] + qw * tx + (y * tz - z * ty), w0[1] + qw * ty + (z * tx - x * tz), w0[2] + qw * tz + (x * ty - y * tx)];
        ke += 0.5 * m * (vv[0] ** 2 + vv[1] ** 2 + vv[2] ** 2) + 0.5 * (s600[o + B_MOMENT] * w[0] ** 2 + s600[o + B_MOMENT + 1] * w[1] ** 2 + s600[o + B_MOMENT + 2] * w[2] ** 2);
      }
      (res[v] ??= []).push({ movers, ke, lost, fastest });
    }
    variant = 'plain';
    const P = res.plain, I = res[other];
    for (const [v, rs] of [['plain', P], [other, I]] as const) console.log(`  ${name}, ${v}: movers over 1 mm 540-600 ${rs.map((r) => r.movers).join(', ')}; KE at 600 ${rs.map((r) => r.ke.toExponential(2)).join(', ')} J; fastest 501-600 ${rs.map((r) => f(r.fastest, 2)).join(', ')} m/s; lost ${rs.map((r) => r.lost).join(', ')}`);
    const mx = (k: 'movers' | 'ke' | 'fastest') => Math.max(...P.map((r) => r[k])), mn = (k: 'movers' | 'ke' | 'fastest') => Math.min(...P.map((r) => r[k])), md = (k: 'movers' | 'ke' | 'fastest') => median(I.map((r) => r[k]));
    const worse = (I.some((r) => r.lost > 0) && P.every((r) => r.lost === 0)) || (md('movers') > 1.2 * mx('movers') && md('movers') > mx('movers') + 5) || (md('ke') > 2 * mx('ke') && md('ke') > mx('ke') + 1e-3);
    const better = (P.some((r) => r.lost > 0) && I.every((r) => r.lost === 0)) || (md('movers') < mn('movers') / 1.2 && md('movers') < mn('movers') - 5) || (md('ke') < mn('ke') / 2 && md('ke') < mn('ke') - 1e-3);
    const within = (['movers', 'ke', 'fastest'] as const).every((k) => md(k) >= mn(k) && md(k) <= mx(k));
    console.log(`  ${name}: verdict ${worse && better ? 'MIXED' : worse ? 'WORSE' : better ? 'BETTER' : within ? 'SAME' : 'DIFFERENT'}; ${other}'s medians: movers ${md('movers')}, KE ${md('ke').toExponential(2)} J, fastest ${f(md('fastest'), 2)} m/s`);
  }
}

if (parts.includes('trace42')) {
  console.log(`\n### trace42: ratio 10, 30 m/s under inert (${load()})`);
  const CCD = { ccd: { minSpeed: 1 } } as Partial<WorldOptions>;
  variant = 'inert';
  let deepest = 0, depth = -Infinity;
  for (let p = 0; p < PHASES; p++) { const d = Math.max(...(await drop(CCD, 30, 10, p, 120)).map((r) => r.floor)); console.log(`  inert, phase ${p}: B deepest in the floor ${f(d * 1000)} mm`); if (d > depth) { depth = d; deepest = p; } }
  for (const v of ['inert', 'plain'] as Variant[]) {
    variant = v;
    const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ...CCD } as WorldOptions);
    const F = w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 })!;
    const B = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
    for (let k = 0; k < 60; k++) w.step();
    await w.read();
    const rest = B.position[1];
    const A = w.addBox({ size: SIZE, position: [0, B.position[1] + T + ((deepest + 0.5) / PHASES) * 30 * DT, 0], friction: 0.5, density: 10, velocity: [0, -30, 0] })!;
    const ix = (b: Body) => (b as unknown as { index: number }).index;
    console.log(`  ${v}, phase ${deepest}: step | A v | B v | B in the floor mm | A-B overlap past rest mm | per pair points / open at the start / impact bit, Σλn, largest penalty: A-B | B-floor | A-floor`);
    for (let k = 1; k <= 15; k++) {
      w.step();
      await w.read();
      const cs = await rawContacts(w);
      const pr = (x: Body, y: Body) => {
        const l = cs.filter((c) => (c.a === ix(x) && c.b === ix(y)) || (c.a === ix(y) && c.b === ix(x)));
        if (!l.length) return '-';
        return `${l.length} / ${l.filter((c) => c.c0x > MARGIN + 1e-4).length} / ${l.filter((c) => (c.key & CCD_IMPACT_BIT) !== 0).length}, ${l.reduce((t, c) => t + c.lam, 0).toExponential(2)}, ${Math.max(...l.map((c) => c.pen)).toExponential(2)}`;
      };
      console.log(`    ${k} | ${f(A.velocity[1], 2)} | ${f(B.velocity[1], 2)} | ${f((rest - B.position[1]) * 1000)} | ${f((T - (A.position[1] - B.position[1]) - MARGIN) * 1000)} | ${pr(A, B)} | ${pr(B, F)} | ${pr(A, F)}`);
    }
    w.destroy();
  }
  variant = 'plain';
}

if (parts.includes('trace2')) {
  console.log(`\n### trace2: ratio 10, 30 m/s, the raw contact records (${load()})`);
  const CCD = { ccd: { minSpeed: 1 } } as Partial<WorldOptions>;
  let deepest = 0, depth = -Infinity;
  for (let p = 0; p < PHASES; p++) { const d = Math.max(...(await drop(CCD, 30, 10, p, 60)).map((r) => r.floor)); console.log(`  ccd at 1 m/s, phase ${p}: B deepest in the floor ${f(d * 1000)} mm`); if (d > depth) { depth = d; deepest = p; } }
  for (const phase of [...new Set([7, deepest])]) for (const [name, world] of [['no ccd', {}], ['ccd at 1 m/s', CCD]] as [string, Partial<WorldOptions>][]) {
    const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ...world } as WorldOptions);
    const F = w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 })!;
    const B = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
    for (let k = 0; k < 60; k++) w.step();
    await w.read();
    const rest = B.position[1];
    const A = w.addBox({ size: SIZE, position: [0, B.position[1] + T + ((phase + 0.5) / PHASES) * 30 * DT, 0], friction: 0.5, density: 10, velocity: [0, -30, 0] })!;
    const ix = (b: Body) => (b as unknown as { index: number }).index;
    console.log(`  ${name}, phase ${phase}: step | A v | B v | B in the floor mm | per pair points / open at the start / impact bit, Σλn, largest penalty: A-B | B-floor | A-floor`);
    for (let k = 1; k <= 12; k++) {
      w.step();
      await w.read();
      const cs = await rawContacts(w);
      const pr = (x: Body, y: Body) => {
        const l = cs.filter((c) => (c.a === ix(x) && c.b === ix(y)) || (c.a === ix(y) && c.b === ix(x)));
        if (!l.length) return '-';
        return `${l.length} / ${l.filter((c) => c.c0x > MARGIN + 1e-4).length} / ${l.filter((c) => (c.key & CCD_IMPACT_BIT) !== 0).length}, ${l.reduce((t, c) => t + c.lam, 0).toExponential(2)}, ${Math.max(...l.map((c) => c.pen)).toExponential(2)}`;
      };
      console.log(`    ${k} | ${f(A.velocity[1], 2)} | ${f(B.velocity[1], 2)} | ${f((rest - B.position[1]) * 1000)} | ${pr(A, B)} | ${pr(B, F)} | ${pr(A, F)}`);
    }
    w.destroy();
  }
}

if (parts.includes('openrows')) {
  console.log(`\n### openrows: rows open at the step's start, padded and ordinary, plain (${load()})`);
  const alpha = gpuParams3D().alpha, m32 = Math.fround(MARGIN);
  type Run = { solver: { readBodies(): Promise<ArrayBuffer> }; step: () => void; destroy: () => void };
  const jointed = (): Run => {
    const scene = allScenes3D.find((x) => x.name === 'Jointed Drop (34k)')!;
    const opts = scene.options ?? {};
    const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
    const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), ccdMinSpeed: 0.08 / DT };
    const sim = createGpuSim3D(gpu, scene.name, params);
    return { solver: sim.solver as never, step: () => { Object.assign(sim.params, params); sim.step(); }, destroy: () => sim.destroy() };
  };
  const ragdolls = async (): Promise<Run> => {
    const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ccd: true } as WorldOptions);
    buildRagdollPile(world, count);
    return { solver: world.solver as never, step: () => world.step(), destroy: () => world.destroy() };
  };
  for (const [name, make] of [['ragdoll pile (the page)', ragdolls], ['Jointed Drop (34k)', jointed]] as [string, () => Promise<Run> | Run][]) {
    variant = 'plain';
    const r = await make();
    const win = { early: { rows: 0, padded: 0, padded0: 0, ordinary: 0, ordinary0: 0, dynDyn: 0 }, late: { rows: 0, padded: 0, padded0: 0, ordinary: 0, ordinary0: 0, dynDyn: 0 } };
    for (let n = 1; n <= 600; n++) {
      r.step();
      if (n % 10 !== 0 || (n > 100 && n <= 500)) continue;
      const b = new Float32Array(await r.solver.readBodies());
      const dyn = (i: number) => b[i * BODY_FLOATS + B_SIZE + 3] > 0;
      const w = n <= 100 ? win.early : win.late;
      for (const c of await rawContacts(r)) {
        w.rows++;
        if (!(c.c0x > m32)) continue;
        if (c.c0x * (1 - alpha) > m32) { w.padded++; if (c.lam === 0) w.padded0++; }
        else { w.ordinary++; if (c.lam === 0) w.ordinary0++; if (dyn(c.a) && dyn(c.b)) w.dynDyn++; }
      }
    }
    r.destroy();
    for (const [k, w] of Object.entries(win)) console.log(`  ${name}, steps ${k === 'early' ? '1-100' : '501-600'} (every 10th): rows ${w.rows}; open at the start: padded ${w.padded} (λn 0: ${w.padded0}), ordinary ${w.ordinary} (λn 0: ${w.ordinary0}; between two dynamic bodies ${w.dynDyn})`);
  }
}

process.exit(0);
