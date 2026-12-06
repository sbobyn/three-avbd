// STE-3760, the lead's ruling of 2026-12-06, trace (c): tests-gpu/heightfield-capsule.gpu.test.ts:699. 4,096 capsules
// dropped on a 513² heightfield and on the same surface as a static mesh; the test bounds the heightfield's 99th
// percentile depth (how far a capsule is inside its resting line at 10 s) at the mesh's + 2 mm. Old default: 1.32 cm
// against 1.44 cm. New default: 2.21 cm against 1.99 cm, 2.2 mm over. Measurement only: no solver change, no edit to
// the test. Headless Dawn on the M4 Max only; depths and speeds, no timings. No M1 or GTX 1080 figures.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts
//
// The scene, its depth measure and their helpers are copied from the test as it is at this commit (its lines 17-37,
// 56-68, 76-91, 93, 96-116 and 600-670); the copy of terrainPour takes World options and also returns each capsule's
// depth, speed and whether it passes the solver's sweep test at the 10 s read.
// Runs: `ccd: false` and the default, on the heightfield and on the mesh, unperturbed and with gravity's y scaled by
// 1 + k × 1e-6 (k = 1..4): the 99th and 99.9th percentiles, the deepest, the lost, and heightfield less mesh.
// Predictions (stated before the first run, 2026-12-06):
//   C1 the unperturbed runs reproduce the test's figures (1.32 and 1.44 cm; 2.21 and 1.99 cm).
//   C2 the shift is real and on both surfaces: the default's 99th percentile is above `ccd: false`'s in at least 4 of
//      the 5 pairs on the heightfield and in at least 4 of 5 on the mesh.
//   C3 the test's bound is inside the spread: heightfield less mesh at the 99th percentile changes sign, or ranges
//      over more than 2 mm, across the 5 runs of each setting.
//   C4 (a guess at the mechanism) a capsule rolling down a slope passes the sweep test well under 4.8 m/s (its test
//      is |v| + |ω| × 0.5 m, 3.5 |v| for a capsule of radius 0.2 rolling about its axis), and a padded capsule rides
//      deeper: in the default, capsules passing the sweep test at 10 s are at least 3 times as common past the 99th
//      percentile as among all capsules. If they are no more common there, the depth is not the pad's.
//
// Part `dose` (added 2026-12-06 after the first run: C1, C2 and C3 held; C4 held for the default at 3.1 times, and
// `ccd: false` showed 2.6 times for capsules that would pass, so fast capsules are deep either way and C4 does not
// separate the pad from the speed):
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts dose
//
// The guess: a padded capsule in a closed contact carries CCD_IMPACT_BIT, so its contact starts the next step with
// no warm start (wgsl-ccd.ts), and a capsule rolling downhill is padded step after step. `ccd: false`,
// `ccd: { minSpeed }` at 1.2, 2.4, 4.8 (the default's), 9.6, 19.2 and 1000 m/s, k = 0..2, both surfaces; and the share
// past 2 cm among capsules that pass the 4.8 m/s sweep test at 10 s against the rest.
// Predictions (stated before the first run of this part, 2026-12-06):
//   D1 minSpeed 1000 gives `ccd: false`'s figures exactly at each k (CCD's modules are in, and never act).
//   D2 the mean 99th percentile over the 3 runs does not rise from one minSpeed to the next larger, on each surface,
//      and at 19.2 it is inside `ccd: false`'s range of the first run (1.32-1.63 cm heightfield, 1.38-1.45 cm mesh).
//   D3 the depth is the padded capsules': among capsules passing the 4.8 m/s test at 10 s, the share past 2 cm at
//      minSpeed 4.8 is at least twice `ccd: false`'s; among the rest the two shares are within a factor of 1.5.
// Note (2026-12-06, after the run): the `dose` lines print "passing the 4.8 m/s test", but the copy of terrainPour
// classifies by the World's own minSpeed, so in each minSpeed arm the split is by that arm's threshold (4.8 only for
// `ccd: false` and minSpeed 4.8, which is all D3 uses). The printed label is wrong for the other arms; not rerun.
//
// (2026-12-06, on main for part `variants`: main refuses `ccd: false`, so the arms named so are a World made without
// `ccd`, which is CCD off there. The earlier parts' figures were measured on #384's branch.)
//
// Part `variants` (2026-12-06, the lead's ruling on #384: test the candidate by a script-only override first). The
// override rewrites the geometry contacts module's text as the device compiles it (createShaderModule is wrapped here;
// nothing in src changes). `ccd: true` throughout, on main, where `ccd` is still opt-in.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants
//
//   plain    no override.
//   warm     a padded closed contact keeps its warm start: CCD_IMPACT_BIT is still set and never acted on.
//   anchors  a speculative manifold's contacts pin static-friction anchors again (the other thing a padded pair loses).
//   both     warm and anchors.
//   first    the candidate fix: the bit marks a closed padded contact only in the step it closes (its matched
//            contact of the step before was open, or there was none), so a contact that stays closed keeps its warm
//            start from its second step on.
// Each: the capsule pour on both surfaces, k = 0..2 (99th percentile, lost), and the landing protection the bit was
// made for (tests-gpu/ccd-rebound.gpu.test.ts's shot, copied, into its static mesh wall, with gravity: a box and a
// hull cube at density 1 at 50, 100 and 200 m/s and density 1000 at 50 m/s; the fastest any moves back out in the
// 12 steps after it stops, the test's bound 0.1 m/s).
// Predictions (stated before the first run of this part, 2026-12-06):
//   V1 `warm` brings the 99th percentile back inside `ccd: false`'s 1.3-1.6 cm on both surfaces in all 3 runs, none lost.
//   V2 `anchors` alone does not: at least 1.9 cm in all 3 runs on both surfaces.
//   V3 `warm` loses the landing protection: at least one shot moves back out faster than 0.1 m/s (the dense one, over
//      1 m/s); `plain` has none.
//   V4 `first` does both: 1.3-1.6 cm on both surfaces in all 3 runs, none lost, and no shot back out faster than 0.1 m/s.
//
// Part `variants2` (2026-12-06, after `variants`: V1, V2 and V4 missed, V3 held. Every variant's pours are `plain`'s to
// the digit: a capsule's geometry contacts carry SDF_ROLLING_BIT, so they never take the impact bit and never pin
// anchors. The candidate was wrong; the bit and the anchors do nothing to a capsule.) What CCD does do to a capsule
// against triangles (wgsl-ccd.ts ccdGeometryWGSL): each triangle is tested with the radius grown by the pad, so
// triangles the capsule does not touch give hits too. A pair keeps 4 slots (normals within 5 degrees share one) and
// a slot keeps two points, the lowest and highest along the capsule's segment, whatever their depth. New guess: a
// padded capsule touching mid-segment has that point displaced in its slot by open points nearer its ends, found
// only through the pad on neighbouring triangles of nearly the same normal, and sinks until those close.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants2
//
//   off      no `ccd` (for the shots only).
//   plain    `ccd: true`, no override.
//   nofat    the capsule-triangle test with the capsule's own radius (the walk and the speculative header as CCD's):
//            no speculative capsule contacts at all.
//   deep     the candidate fix: in a slot, a touching point (depth >= 0 with the capsule's own radius) is not
//            displaced by an open one; among points of one kind the lowest and highest along the segment as now.
// Each: the pour on both surfaces, k = 0..2; and what the pad is for: 256 capsules fired straight down at 20, 40 and
// 80 m/s from 3 m over a one-sided static mesh (the pour's surface function, 33 by 33 m, 0.5 m cells), 40 steps;
// how many end more than 1 m under the mesh (passed through).
// Predictions (stated before the first run of this part, 2026-12-06):
//   W1 `nofat` brings the 99th percentile back inside 1.3-1.6 cm on both surfaces in all 3 runs.
//   W2 `deep` does too, none lost.
//   W3 the shots: `off` and `nofat` let capsules through at 40 and 80 m/s (at least 10 of 256 each); `plain` and
//      `deep` let none through at any speed.
//
// Part `variants3` (2026-12-06, after `variants2`: W1 held, `nofat` is `ccd` off's pours to the digit, so the depth is
// the grown radius's hits. W2 missed narrowly: `deep` gives 1.58-1.60 cm on the heightfield and 1.57-1.67 cm on the
// mesh, two mesh runs over 1.6. W3 half held: `off` and `nofat` let 28, 75 and 99 of 256 through; `plain` lets 1
// through at 80 m/s, not none, and `deep` 6.) `deep` gives up speculative points wherever one point touches. A rule
// that gives up none:
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants3
//
//   third    a slot keeps its two points as now (lowest and highest along the segment), and its deepest point too
//            when that one touches (depth >= 0) and is neither of them: three points in that slot.
// The pours and the shots as `variants2`, for `plain` and `third`.
// Predictions (stated before the first run of this part, 2026-12-06):
//   X1 `third` brings the 99th percentile to at most 1.67 cm (`deep`'s worst) on both surfaces in all 3 runs, none lost.
//   X2 `third` lets no more capsules through than `plain` at each speed (0, 0, 1).
//
// Part `variants4` (2026-12-06, after `variants3`: X1 missed, `third` gives 1.82-1.92 cm on the heightfield and
// 1.99-2.05 cm on the mesh, so keeping the touching point is not enough; X2 held, 0, 0, 1.) `deep` works by removing
// open points, not by keeping the touching one. So the open rows themselves cost depth. Read in wgsl-solve.ts: the
// primal adds every contact row's penalty to the body's stiffness (addRow) whether or not the row pushes; an open
// row's force is clamped to 0, its stiffness is not. A capsule with open speculative rows beside a touching one is
// stiffened along their normal against its own push-out, with no force from them. (The reference does the same for
// its rows; CCD only makes open rows common, and a row that was closed a step ago carries a ramped penalty.)
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants4
//
//   inert    the solve module rewritten: a contact found open (c0x above the margin) whose normal force is 0 at the
//            body's current position adds no stiffness, on its normal row or its friction rows. Once the body's
//            position would close it the force is not 0 and the row is as now.
// The pours and the shots as `variants2`, for `inert`.
// Predictions (stated before the first run of this part, 2026-12-06):
//   Y1 `inert` brings the 99th percentile back inside 1.3-1.6 cm on both surfaces in all 3 runs, none lost.
//   Y2 `inert` lets no more capsules through than `plain` at each speed (0, 0, 1).
//
// Part `variants5` (2026-12-06, after `variants4`: Y1 missed, `inert` gives 1.98-2.04 cm and 1.96-2.20 cm, so idle
// stiffness is not the cost; Y2 held, 0, 0, 0.) What is left of an open point beside a touching one: its warm start.
// emitStaged matches a contact to last step's by key and takes its force; a point that touched last step and is open
// now (a tumbling capsule's ends alternate) starts with that push, which acts although the gap is open, and a push
// at one end levers the rest of the capsule in.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants5
//
//   nolam    a speculative contact found open starts with no force (its penalty is kept).
// The pours and the shots as `variants2`, for `nolam`.
// Predictions (stated before the first run of this part, 2026-12-06):
//   Z1 `nolam` brings the 99th percentile back inside 1.3-1.6 cm on both surfaces in all 3 runs, none lost.
//   Z2 `nolam` lets no more capsules through than `plain` at each speed (0, 0, 1).
//
// Part `variants6` (2026-12-06, after `variants5`: Z1 missed, `nolam` is `plain` nearly to the digit; Z2 held.) Read in
// emitStaged's warm start: a contact takes last step's penalty and force by key (the triangle and feature), and "a
// lone contact follows a lone contact": a manifold of one point takes over the one point of last step's whatever its
// key, so a capsule rolling from triangle to triangle keeps its ramped penalty. With the pad a manifold has open
// points beside the touching one, is not lone, and the touching point on a new triangle starts from the penalty
// floor: soft, so deeper. `deep` removes the open points and makes it lone again, which is why it works.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants6
//
//   follow   in a speculative manifold, a touching point with no key match follows last step's touching point
//            when each step has exactly one (open points not counted). Open points are all kept.
// The pours and the shots as `variants2`, for `follow`.
// Predictions (stated before the first run of this part, 2026-12-06):
//   F1 `follow` brings the 99th percentile to at most 1.67 cm (`deep`'s worst) on both surfaces in all 3 runs, none lost.
//   F2 `follow` lets no more capsules through than `plain` at each speed (0, 0, 1).
//
// Part `variants7` (2026-12-06, after `variants6`: F1 missed, `follow` gives 1.84-1.94 cm and 1.91-2.24 cm; F2 held,
// 0, 0, 0. Six guesses at why `deep` works have missed; the mechanism is not isolated.) What is measured: `nofat`
// removes the cost and capsule CCD with it; `deep` removes most of the cost and lets 6 of 256 through at 80 m/s where
// `plain` lets 1. A capsule in the pour passes the sweep test by its turn (median 1.1 m/s among the deep ones); a shot
// passes it by its speed. So `deep`'s rule only for a capsule that is under the speed threshold itself:
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts variants7
//
//   deepturn  as `deep`, where the capsule's own speed against the surface is at most minSpeed (it is padded for
//             its turn); a capsule over minSpeed keeps every speculative point, as `plain`.
// The pours and the shots as `variants2`, for `deepturn`.
// Predictions (stated before the first run of this part, 2026-12-06):
//   G1 `deepturn` gives `deep`'s depths: at most 1.67 cm on both surfaces in all 3 runs, none lost.
//   G2 `deepturn` lets through what `plain` does: 0, 0 and 1.
//
// Part `option` (2026-12-06, the lead's ruling on #390: build `deepturn` as an opt-in). It is now the World option
// `ccdCapsuleTouchingFirst` (src/avbd3d/gpu/wgsl-ccd.ts ccdCapsuleTouchingFirstWGSL); no override in this part.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts option
//
// The pours and the shots as `variants7`, with `{ ccd: true, ccdCapsuleTouchingFirst: true }`; and what #390 did not
// measure: rafts (a compound of two parallel capsules of the pour's size, 0.5 m apart), 1,024 poured on both
// surfaces, k = 0..2, without `ccd`, with it, and with the option (the 99th percentile over their capsules, lost).
// Predictions (stated before the first run of this part, 2026-12-06; tests-gpu/ccd-capsule-touching-first.gpu.test.ts
// had run at k = 0 by then: capsules 1.74 and 1.77 cm, rafts 0.58 against 0.62 cm and 0.62 against 0.63 cm):
//   O1 the option's pours are `deepturn`'s to the digit shown: heightfield 1.74, 1.65, 1.66; mesh 1.77, 1.62, 1.68;
//      none lost; through 0, 0, 1.
//   O2 rafts: `ccd` costs them no depth to begin with (within 1 mm of no `ccd` at each k on both surfaces: a raft
//      lies flat on two capsules and does not tumble), and the option is within 1 mm of `ccd` alone; none lost.
//
// Part `scenes` (2026-12-06): the scenes #390 did not measure, `ccd: true` against `ccd: true` with the option,
// `clashFallback: 'serial'` so that a run repeats.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts scenes
//
// The capsule ragdolls on the staircase (examples/capsule-ragdolls-scene.ts, 200) and the box ragdolls with the
// hinged chain's stairs (examples/hinges-scene.ts), 30 s each: the share of bodies faster than 0.1 (m/s or rad/s,
// the larger) over the last second, the fastest, and whether the two runs' body records are equal at the end.
// The terrain page (examples/terrain-scene.ts at its start count: its bodies on a heightfield), 600 steps: bodies
// moving over 1 mm over steps 540-600, lost, and the largest pose difference between the two runs.
// Predictions (stated before the first run of this part, 2026-12-06):
//   N1 both ragdoll scenes: the records are equal bit for bit (stairs are boxes; the rule is in the mesh and
//      heightfield module only), so the moving fraction is the same number.
//   N2 the terrain page: differs only if it pours capsules; then movers within 20% of `ccd` alone, none lost under
//      either.
//
// Part `why` (2026-12-06): why the rule works. Six guesses have missed, each tried alone. `third` (the touching point
// kept beside the open ones) did little, and `inert`, `nolam` and `follow` did little on `plain`, where the touching
// point is displaced, so none of the three was tried with the touching point in place. Overrides composed with `+`:
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts why [<variant>+<variant> ...]
//
//   far      a point staged open (its gap along the slot's normal over 0 at the capsule's own radius) is staged 1 m
//            further off: it is in the manifold and can never push.
//   third+follow, third+inert, third+nolam, third+far, plain+far (written `far`), third+follow+far,
//   third+follow+inert+nolam. The pours only (k = 0..2, both surfaces): the shots are not what is asked.
// Predictions (stated before the first run of this part, 2026-12-06). `deep` is 1.57-1.67 cm, `third` 1.82-2.05:
//   H1 at least one of `third+follow` and `third+far` reaches `deep`'s depths (at most 1.67 cm on both surfaces in
//      all 3 runs). If `third+follow`: the cost is the touching point starting from the penalty floor each time it
//      changes triangle, which a lone point escapes. If `third+far`: it is the open points pushing. If neither, the
//      mechanism stays unisolated.
//   H2 `far` alone stays at `plain`'s (at least 1.9 cm in all runs): the touching point is still displaced.
//   H3 `third+inert` and `third+nolam` are no better than `third` (at least 1.8 cm in all runs).
// Outcome (2026-12-06, the first run): H1 MISSED. `third+follow` 1.82-2.06, `third+far` 1.90-2.23, and no other
// composition under 1.79. Open points that cannot push, beside a kept touching point, cost as much as open points
// that can. H2 held (`far` 1.90-2.12). H3: `third+nolam` held (1.82-2.10); `third+inert` missed by one run (1.79 on
// the heightfield, the rest 1.88-2.14), which is not better than `third` by anything a run does not move.
//
// Part `why`, second round (2026-12-06, after the outcome above). What `deep` does that `third` does not: where two
// of a slot's hits touch, `deep` keeps both (the lowest and the highest touching along the segment) and `third`
// keeps one (the deepest) beside two open ones.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts why deep+one nofat+one
//
//   one      with `deep`: a slot whose two points both touch gives only the first. With `nofat`: every slot gives
//            only its first point (no pad, so this is a World without capsule CCD keeping one point a slot).
// Predictions (stated before the first run of this round, 2026-12-06):
//   I1 `deep+one` gives the depth back to `plain`: at least 1.9 cm on both surfaces in all 3 runs.
//   I2 `nofat+one` is deeper than `nofat` (1.32-1.63) by the same cost: at least 1.8 cm in all runs.
//   Both holding would say the cost is a capsule resting on one touching point a slot where it had two. Either
//   missing leaves the mechanism unisolated.
// Outcome (2026-12-06, the first run): VOID, the variant was wrong. Both arms put every capsule through the surface
// (62.9-63.0 cm on the heightfield, 18,720 and 19,752 lost): `one` kept a slot's first point, the lowest along the
// segment, so a lying capsule was held at one end only and turned through the surface about it. No compile message;
// the rewritten lines are as intended (WHY_DEBUG=1 prints them). I1 and I2 "held" by an arm that tests nothing.
//
// Third round (2026-12-06, the last): `one` now keeps the DEEPEST point (written `deepest`):
//   deepest  with `deep`: a slot whose two points both touch gives only its deepest hit. With `nofat`: every slot
//            gives only its deepest hit.
//   node --experimental-transform-types --no-warnings scripts/ccd-default-capsules.ts why deep+deepest nofat+deepest
// Predictions (stated before its first run): J1 `deep+deepest` at least 1.9 cm on both surfaces in all 3 runs, none
// lost. J2 `nofat+deepest` at least 1.8 cm in all runs, none lost. Both holding: the cost is one touching point a
// slot where there were two. Either missing: unisolated, and this script stops guessing.
// Outcome (2026-12-06, the first run): J1 and J2 held by the letter and say something else. `deep+deepest` 16.62-17.01
// cm, `nofat+deepest` 16.61-16.80 cm, none lost, 3,479-3,566 of 4,096 past 2 cm: a capsule given one point a slot
// does not rest 4 mm deeper, it lies 17 cm in. So a slot's two points are what hold a lying capsule, but that is not
// the 4 mm `ccd` costs: `third` keeps a touching point beside two others and is as deep as `plain`. NOT ISOLATED.

import { heightfieldCorners, heightfieldSolid, heightfieldTriangles, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;

// ---- Copied from tests-gpu/heightfield-capsule.gpu.test.ts ---------------------------------------------------------------


type V = ArrayLike<number>;
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V, b: V): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: V, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V): Vec3 => scale(a, 1 / norm(a));
const angle = (a: V, b: V) => Math.acos(Math.min(1, Math.max(-1, dot(a, b) / (norm(a) * norm(b)))));
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
/** v turned by unit quaternion q (x, y, z, w), and by its inverse. */
const turn = (q: V, v: V): Vec3 => {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q[3])), cross(q, t));
};
const unturn = (q: V, v: V): Vec3 => turn([-q[0], -q[1], -q[2], q[3]], v);
const axisAngle = (axis: V, a: number): Quat => {
  const u = unit(axis);
  return [u[0] * Math.sin(a / 2), u[1] * Math.sin(a / 2), u[2] * Math.sin(a / 2), Math.cos(a / 2)];
};
const MARGIN = 0.01;
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};

/** Heights on a rows × columns grid of `size` from a function of the sample's own-frame x and z. */
function grid(rows: number, columns: number, size: [number, number], height: (x: number, z: number) => number): number[] {
  return Array.from({ length: rows * columns }, (_, s) => {
    const i = Math.floor(s / columns), j = s % columns;
    return height((j / (columns - 1) - 0.5) * size[0], (i / (rows - 1) - 0.5) * size[1]);
  });
}

const corner = (hf: Heightfield, [i, j]: [number, number]): Vec3 => [hf.xs[j], hf.local[i * hf.columns + j], hf.zs[i]];

/** Local y of the surface under (x, z) (local), or null over a hole or off the grid. */
function surfaceY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  const j = Math.min(Math.max(Math.floor(u), 0), hf.columns - 2), i = Math.min(Math.max(Math.floor(v), 0), hf.rows - 2);
  if (u < 0 || v < 0 || u > hf.columns - 1 || v > hf.rows - 1 || !heightfieldSolid(hf, i, j)) return null;
  const fu = u - j, fv = v - i;
  const t = 2 * (i * (hf.columns - 1) + j) + (fu >= fv ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map((k) => corner(hf, k));
  const n = cross(sub(b, a), sub(c, a));
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1];
}

// --- The oracle (f64): WC-5's capsule-triangle rules (wgsl-geometry.ts CAPSULE_TRIANGLE_WGSL), as written out in
// capsule-mesh.gpu.test.ts, over the heightfield's triangles -------------------------------------------------------
const FACE = 1, EDGE_0 = 2, VERTEX_0 = 5, SECOND_END = 8;
/** Closest point of triangle abc to p and its region (Ericson 5.1.5, in f64). */
function closest(p: V, a: V, b: V, c: V): [Vec3, number] {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [[a[0], a[1], a[2]], VERTEX_0];
  const bp = sub(p, b);
  const d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [[b[0], b[1], b[2]], VERTEX_0 + 1];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return [add(a, scale(ab, d1 / (d1 - d3))), EDGE_0];
  const cp = sub(p, c);
  const d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [[c[0], c[1], c[2]], VERTEX_0 + 2];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return [add(a, scale(ac, d2 / (d2 - d6))), EDGE_0 + 2];
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return [add(b, scale(sub(c, b), (d4 - d3) / (d4 - d3 + (d5 - d6)))), EDGE_0 + 1];
  const den = 1 / (va + vb + vc);
  return [add(a, add(scale(ab, vb * den), scale(ac, vc * den))), FACE];
}


/** Distance (f64) from local point p to the triangles of the cells within two of it, negative below the surface. */
function surfaceDistance(hf: Heightfield, p: Vec3): number {
  const s = surfaceY(hf, p[0], p[2]);
  if (s === null) return Infinity;
  const j0 = Math.floor((p[0] - hf.xs[0]) / hf.cell[0]), i0 = Math.floor((p[2] - hf.zs[0]) / hf.cell[1]);
  let best = Infinity;
  for (let i = Math.max(0, i0 - 2); i <= Math.min(hf.rows - 2, i0 + 2); i++) for (let j = Math.max(0, j0 - 2); j <= Math.min(hf.columns - 2, j0 + 2); j++) {
    for (const t of [2 * (i * (hf.columns - 1) + j), 2 * (i * (hf.columns - 1) + j) + 1]) {
      const [a, b, c] = heightfieldCorners(hf, t).map((k) => corner(hf, k));
      best = Math.min(best, norm(sub(p, closest(p, a, b, c)[0])));
    }
  }
  return p[1] < s ? -best : best;
}

/** (Part `option`) A raft's two capsules in its own frame: parallel, along y, 0.5 m apart. */
const RAFT = [-0.25, 0.25];
async function terrainPour(device: GPUDevice, as: 'heightfield' | 'mesh', extra: Partial<WorldOptions>, kind: 'capsule' | 'raft' = 'capsule') {
  const N = kind === 'capsule' ? 4096 : 1024, side = Math.sqrt(N);
  const rows = 513, columns = 513, size: [number, number] = [256, 256];
  const heights = grid(rows, columns, size, (x, z) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3));
  const hf = prepareHeightfield({ heights, rows, columns, size });
  const world = await World.create({ device, maxBodies: N + 4, ...extra });
  try {
    if (as === 'heightfield') world.addHeightfield({ heights, rows, columns, size, friction: 0.5 });
    else world.addStaticMesh(heightfieldTriangles(hf), { friction: 0.5 });
    const rand = random(37);
    const r = 0.2, h = 0.3;
    const capsules: Body[] = [];
    for (let k = 0; k < N; k++) {
      const x = -120 + 240 * ((k % side) + 0.5 * rand()) / side, z = -120 + 240 * (Math.floor(k / side) + 0.5 * rand()) / side;
      const y = surfaceY(hf, x, z)! + hf.center[1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      const o = { position: [x, y + 1 + rand(), z] as Vec3, rotation, velocity: [rand() - 0.5, 0, rand() - 0.5] as Vec3, friction: 0.5 };
      capsules.push(kind === 'capsule' ? world.addCapsule({ radius: r, halfLength: h, ...o })! : world.addCompound({ parts: RAFT.map((px) => ({ shape: 'capsule' as const, radius: r, halfLength: h, position: [px, 0, 0] as Vec3 })), ...o })!);
    }
    // Lost: not finite, or a centre below the surface under it by more than the one-sided thickness (min(r, 10 cm))
    // at any read. Deepest at the end: how far a capsule's segment (9 points) is inside its resting line (r - margin
    // from the triangles)
    const lost = new Set<Body>();
    let deepest = 0;
    const depths: number[] = [];
    const perCapsule: { depth: number; speed: number; sweeps: boolean }[] = [];
    const minSpeed = world.ccd?.minSpeed ?? 4.8;
    for (let k = 0; k < 6; k++) {
      steps(world, 100);
      await world.read();
      for (const b of capsules) {
        const [x, y, z] = b.position;
        const s = surfaceY(hf, x, z);
        if (![x, y, z].every(Number.isFinite) || (s !== null && y - hf.center[1] < s - 0.1)) lost.add(b);
        if (k < 5 || s === null) continue;
        const u = turn(b.rotation, [0, 1, 0]);
        let mine = -Infinity;
        for (const px of kind === 'capsule' ? [0] : RAFT) {
          const c = add(b.position, turn(b.rotation, [px, 0, 0]));
          mine = -Infinity;
          for (let i = 0; i <= 8; i++) {
            const p = add(sub(c, [0, hf.center[1], 0]), scale(u, h * (i / 4 - 1)));
            mine = Math.max(mine, r - MARGIN - surfaceDistance(hf, p));
          }
          depths.push(mine);
        }
        // The solver's sweep test (wgsl-ccd.ts ccdMoverTo) at this read; the capsule's bounding radius is h + r
        const v = norm(b.velocity), w = norm(b.angularVelocity) * (h + r);
        perCapsule.push({ depth: mine, speed: v, sweeps: v > minSpeed || (w > 0 && v + w > minSpeed) });
        deepest = Math.max(deepest, mine);
      }
    }
    await device.queue.onSubmittedWorkDone();
    const t1 = performance.now();
    steps(world, 200);
    await device.queue.onSubmittedWorkDone();
    const ms = (performance.now() - t1) / 200;
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    depths.sort((a, b) => a - b);
    const percentiles = [0.5, 0.99, 0.999].map((f) => depths[Math.floor(f * depths.length)]);
    return { rows: perCapsule, lost: lost.size, deepest, percentiles, past2cm: depths.filter((x) => x > 0.02).length, ms, counters, overflowSteps: storage.overflowSteps, heldSteps: storage.heldSteps };
  } finally {
    world.destroy();
  }
}

// (Copied with their neighbours, not used here)
void [angle, clamp, unturn, SECOND_END];

// ---- The runs ----------------------------------------------------------------------------------------------------------

const cm = (x: number) => `${(100 * x).toFixed(2)}`;
if (process.argv[2] === 'variants') {
  const { gridMesh } = await import('../tests/helpers/meshes.ts');
  const IMPACT_LAM = '      lam = select(prev.lam, vec3f(0.0), (prev.key & 0x40000000u) != 0u);\n';
  const ANCHORS = 'if (stick != 0u && !speculative && (key & SDF_ROLLING_BIT) == 0u) {';
  const KEY = 'select(0u, 0x40000000u, speculative && dot(basis[0], d) <= 0.0 && (key & SDF_ROLLING_BIT) == 0u)';
  const J = '    var j = -1;\n';
  type Variant = 'plain' | 'warm' | 'anchors' | 'both' | 'first';
  let variant: Variant = 'plain';
  const applied: Record<string, number> = {};
  const real = gpu.createShaderModule.bind(gpu);
  gpu.createShaderModule = (d: GPUShaderModuleDescriptor) => {
    let code = d.code;
    if (variant !== 'plain' && code.includes(KEY)) {
      const swap = (from: string, to: string) => {
        if (code.split(from).length !== 2) throw new Error(`variants: ${JSON.stringify(from)} is not there once in ${d.label}`);
        code = code.replace(from, to);
      };
      if (variant === 'warm' || variant === 'both') swap(IMPACT_LAM, '      lam = prev.lam;\n');
      if (variant === 'anchors' || variant === 'both') swap(ANCHORS, 'if (stick != 0u && (key & SDF_ROLLING_BIT) == 0u) {');
      if (variant === 'first') {
        swap(J, J + '    var ccdWasClosed = false;\n');
        swap(IMPACT_LAM, IMPACT_LAM + '      ccdWasClosed = prev.c0x <= params.contactMargin;\n');
        swap(KEY, KEY.replace('speculative &&', 'speculative && !ccdWasClosed &&'));
      }
      applied[`${variant}: ${d.label}`] = (applied[`${variant}: ${d.label}`] ?? 0) + 1;
    }
    return real({ ...d, code });
  };
  // Copied from tests-gpu/ccd-rebound.gpu.test.ts (its lines 25-49), the mesh wall with gravity only
  const R = 0.05, S = Math.SQRT1_2, DT = 1 / 60;
  const CUBE: number[] = [];
  for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);
  const shot = async (kind: 'box' | 'hull', speed: number, density: number) => {
    const world = await World.create({ device: gpu, maxBodies: 8, ccd: true });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: [0, 0, -S, S] as Quat });
      const common = { position: [2 + 0.5 * speed * DT, 2, 0] as Vec3, velocity: [-speed, 0, 0] as Vec3, density };
      const b: Body = kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], ...common })! : world.addHull({ points: CUBE, ...common })!;
      let hit = 0, passed = false, rebound = 0;
      for (let s = 1; hit === 0 ? s <= 12 : s <= hit + 12; s++) {
        world.step();
        await world.read();
        if (b.position[0] < 0) passed = true;
        if (hit === 0 && !passed && Math.abs(b.velocity[0]) < 0.1 * speed) hit = s;
        if (hit > 0) rebound = Math.max(rebound, b.velocity[0]);
      }
      return { hit, passed, rebound };
    } finally {
      world.destroy();
    }
  };
  for (const v of ['plain', 'warm', 'anchors', 'both', 'first'] as Variant[]) {
    variant = v;
    const field: string[] = [], mesh: string[] = [];
    let lost = 0;
    for (let k = 0; k <= 2; k++) {
      const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
      const f = await terrainPour(gpu, 'heightfield', { ccd: true, ...g }), m = await terrainPour(gpu, 'mesh', { ccd: true, ...g });
      field.push(`${cm(f.percentiles[1])} (${f.past2cm})`);
      mesh.push(`${cm(m.percentiles[1])} (${m.past2cm})`);
      lost += f.lost + m.lost;
    }
    const shots: string[] = [];
    let worst = 0, failed = 0;
    for (const kind of ['box', 'hull'] as const) for (const [density, speed] of [[1, 50], [1, 100], [1, 200], [1000, 50]]) {
      const r = await shot(kind, speed, density);
      worst = Math.max(worst, r.rebound);
      if (r.hit === 0 || r.passed || r.rebound >= 0.1) failed++;
      shots.push(`${kind}/${density}/${speed} ${r.rebound.toFixed(3)}${r.hit === 0 ? ' (never stopped)' : ''}${r.passed ? ' (passed)' : ''}`);
    }
    console.log(`${v}: 99th percentile cm (past 2 cm), k = 0-2: heightfield ${field.join(', ')}; mesh ${mesh.join(', ')}; lost ${lost}; mesh-wall shots: fastest back out ${worst.toFixed(3)} m/s, ${failed} of 8 past the test's bound (${shots.join(', ')})`);
  }
  console.log(`modules rewritten: ${Object.entries(applied).map(([k, n]) => `${k} × ${n}`).join('; ')}`);
  process.exit(0);
}
if (process.argv[2] === 'variants2' || process.argv[2] === 'variants3' || process.argv[2] === 'variants4' || process.argv[2] === 'variants5' || process.argv[2] === 'variants6' || process.argv[2] === 'variants7' || process.argv[2] === 'why') {
  const why = process.argv[2] === 'why';
  const seven = process.argv[2] === 'variants7';
  const six = process.argv[2] === 'variants6';
  const LONE = '    if (j < 0 && prevCount == 1u && kept == 1u) { j = i32(prevFirst); }\n';
  const three = process.argv[2] === 'variants3', four = process.argv[2] === 'variants4', five = process.argv[2] === 'variants5';
  const OPEN = '    if (speculative && dot(basis[0], d) > 0.0) { c0.x = c0.x / (1.0 - params.alpha); }\n';
  const ROWS = '    addRow(&acc, l0, cross(r, l0), k.pen.x, ev.F.x);\n    addRow(&acc, l1, cross(r, l1), k.pen.y, ev.F.y);\n    addRow(&acc, l2, cross(r, l2), k.pen.z, ev.F.z);\n';
  const { gridMesh } = await import('../tests/helpers/meshes.ts');
  const FAT = 'capsuleTriangle(p0, d, r + ccdT,';
  const LO = '      if (fresh || ti < lt[best] || (ti == lt[best] && key < lk[best])) { lq[best] = hit.q[i]; lw[best] = hit.w[i]; lt[best] = ti; lk[best] = key; }\n';
  const HI = '      if (fresh || ti > ht[best] || (ti == ht[best] && key < hk[best])) { hq[best] = hit.q[i]; hw[best] = hit.w[i]; ht[best] = ti; hk[best] = key; }\n';
  type Variant = string;
  const DEEPEST = '      if (depth > sd[best]) { sd[best] = depth; sn[best] = hit.n; }\n';
  const COUNT = '    let count = select(1u, 2u, length(hq[i] - lq[i]) > GEOMETRY_SAME_POINT);\n';
  const Q = '      let q = select(lq[i], hq[i], j == 1u);\n', W = '      let w = select(lw[i], hw[i], j == 1u);\n', K = 'select(lk[i], hk[i], j == 1u)';
  let variant: Variant = 'plain';
  // (`why`: overrides composed with `+`)
  const has = (v: string) => variant.split('+').includes(v);
  const ON_MESH = '      let onMesh = cm + qrotate(qm, q - nl * dot(q - w, nl));\n';
  const applied: Record<string, number> = {};
  const real = gpu.createShaderModule.bind(gpu);
  gpu.createShaderModule = (d: GPUShaderModuleDescriptor) => {
    let code = d.code;
    if (has('far') && code.includes(FAT)) {
      if (code.split(ON_MESH).length !== 2) throw new Error(`why: the staged mesh point is not there once in ${d.label}`);
      code = code.replace(ON_MESH, '      let onMesh = cm + qrotate(qm, q - nl * (dot(q - w, nl) + select(0.0, 1.0, dot(q - w, nl) - r > 0.0)));\n');
      applied[`${variant}: far`] = (applied[`${variant}: far`] ?? 0) + 1;
    }
    if (has('follow') && code.includes(LONE)) {
      if (code.split(LONE).length !== 2) throw new Error(`variants6: the lone-contact line is not there once in ${d.label}`);
      code = code.replace(LONE, LONE +
        '    if (j < 0 && speculative && dot(basis[0], (qrotate(qA, rA) + pA) - (qrotate(qB, rB) + pB)) <= 0.0) {\n' +
        '      var ccdNow = 0u;\n' +
        '      for (var q = 0u; q < kept; q++) {\n' +
        '        if (dot(basis[0], bitcast<vec3f>(staging[at + 2u + 2u * q].xyz) - bitcast<vec3f>(staging[at + 3u + 2u * q].xyz)) <= 0.0) { ccdNow += 1u; }\n' +
        '      }\n' +
        '      var ccdWas = 0u;\n      var ccdAt = -1;\n' +
        '      for (var c = prevFirst; c < prevFirst + prevCount; c++) {\n' +
        '        if (prevContacts[c].c0x <= params.contactMargin) { ccdWas += 1u; ccdAt = i32(c); }\n' +
        '      }\n' +
        '      if (ccdNow == 1u && ccdWas == 1u) { j = ccdAt; }\n' +
        '    }\n');
      applied[variant] = (applied[variant] ?? 0) + 1;
    }
    if (has('nolam') && code.includes(OPEN)) {
      if (code.split(OPEN).length !== 2) throw new Error(`variants5: the open contact's line is not there once in ${d.label}`);
      code = code.replace(OPEN, OPEN + '    if (speculative && dot(basis[0], d) > 0.0) { lam = vec3f(0.0); }\n');
      applied[variant] = (applied[variant] ?? 0) + 1;
    }
    if (has('inert') && code.includes(ROWS)) {
      if (code.split(ROWS).length !== 2) throw new Error(`variants4: the rows are not there once in ${d.label}`);
      code = code.replace(ROWS, '    let ccdPen = select(k.pen, vec3f(0.0), ev.F.x == 0.0 && k.c0x > params.contactMargin);\n' + ROWS.replaceAll('k.pen.', 'ccdPen.'));
      applied[variant] = (applied[variant] ?? 0) + 1;
    }
    if ((has('nofat') || has('deep') || has('third') || has('deepturn')) && code.includes(FAT)) {
      const swap = (from: string, to: string) => {
        if (code.split(from).length !== 2) throw new Error(`variants2: ${JSON.stringify(from)} is not there once in ${d.label}`);
        code = code.replace(from, to);
      };
      if (has('nofat')) swap(FAT, 'capsuleTriangle(p0, d, r,');
      else if (has('third')) {
        swap(DEEPEST, '      if (depth > sd[best]) { sd[best] = depth; sn[best] = hit.n; ccdDq[best] = hit.q[i]; ccdDw[best] = hit.w[i]; ccdDk[best] = key; }\n');
        swap(COUNT, '    let ccdThird = sd[i] >= 0.0 && length(ccdDq[i] - lq[i]) > GEOMETRY_SAME_POINT && length(ccdDq[i] - hq[i]) > GEOMETRY_SAME_POINT;\n' +
          '    let count = select(1u, 2u, length(hq[i] - lq[i]) > GEOMETRY_SAME_POINT) + select(0u, 1u, ccdThird);\n');
        swap(Q, '      let ccdD = ccdThird && j + 1u == count;\n      let q = select(select(lq[i], hq[i], j == 1u), ccdDq[i], ccdD);\n');
        swap(W, '      let w = select(select(lw[i], hw[i], j == 1u), ccdDw[i], ccdD);\n');
        swap(K, 'select(select(lk[i], hk[i], j == 1u), ccdDk[i], ccdD)');
        code += '\nvar<private> ccdDq: array<vec3f, 4>;\nvar<private> ccdDw: array<vec3f, 4>;\nvar<private> ccdDk: array<u32, 4>;\n';
      } else {
        swap(LO, (has('deepturn') ? '      let ccdOpen = select(0u, 1u, depth < 0.0 && length(ccdW) <= params.fineGrid.w * params.dt);\n' : '      let ccdOpen = select(0u, 1u, depth < 0.0);\n') +
          '      if (fresh || ccdOpen < ccdLo[best] || (ccdOpen == ccdLo[best] && (ti < lt[best] || (ti == lt[best] && key < lk[best])))) { lq[best] = hit.q[i]; lw[best] = hit.w[i]; lt[best] = ti; lk[best] = key; ccdLo[best] = ccdOpen; }\n');
        swap(HI, '      if (fresh || ccdOpen < ccdHi[best] || (ccdOpen == ccdHi[best] && (ti > ht[best] || (ti == ht[best] && key < hk[best])))) { hq[best] = hit.q[i]; hw[best] = hit.w[i]; ht[best] = ti; hk[best] = key; ccdHi[best] = ccdOpen; }\n');
        code += '\nvar<private> ccdLo: array<u32, 4>;\nvar<private> ccdHi: array<u32, 4>;\n';
        if (has('one')) swap(COUNT, '    let count = select(1u, 2u, length(hq[i] - lq[i]) > GEOMETRY_SAME_POINT && !(ccdLo[i] == 0u && ccdHi[i] == 0u));\n');
      }
      if (has('nofat') && has('one')) swap(COUNT, '    let count = 1u;\n');
      if (has('deepest')) {
        // (the deepest hit of a slot, as `third` records it; `ccdOnly`: the slot gives that hit alone)
        swap(DEEPEST, '      if (depth > sd[best]) { sd[best] = depth; sn[best] = hit.n; ccdDq[best] = hit.q[i]; ccdDw[best] = hit.w[i]; ccdDk[best] = key; }\n');
        swap(COUNT, '    let ccdOnly = ' + (has('nofat') ? 'true' : 'ccdLo[i] == 0u && ccdHi[i] == 0u') + ';\n    let count = select(select(1u, 2u, length(hq[i] - lq[i]) > GEOMETRY_SAME_POINT), 1u, ccdOnly);\n');
        swap(Q, '      let q = select(select(lq[i], hq[i], j == 1u), ccdDq[i], ccdOnly);\n');
        swap(W, '      let w = select(select(lw[i], hw[i], j == 1u), ccdDw[i], ccdOnly);\n');
        swap(K, 'select(select(lk[i], hk[i], j == 1u), ccdDk[i], ccdOnly)');
        code += '\nvar<private> ccdDq: array<vec3f, 4>;\nvar<private> ccdDw: array<vec3f, 4>;\nvar<private> ccdDk: array<u32, 4>;\n';
      }
      applied[variant] = (applied[variant] ?? 0) + 1;
    }
    const m = real({ ...d, code });
    if (process.env.WHY_DEBUG && code !== d.code) { const A = d.code.split('\n'), B = code.split('\n'); B.forEach((l, i) => { if (l !== A[i]) console.log(d.label, i, JSON.stringify(A[i]), '=>', JSON.stringify(l)); }); }
    if (process.env.WHY_DEBUG && code !== d.code) void m.getCompilationInfo().then((info) => { for (const x of info.messages) console.log(d.label, x.type, x.lineNum, x.message, code.split('\n')[x.lineNum - 1]); });
    return m;
  };
  const shots = async (speed: number, extra: Partial<WorldOptions>) => {
    const world = await World.create({ device: gpu, maxBodies: 300, ...extra });
    try {
      const height = (x: number, z: number) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3);
      world.addStaticMesh(gridMesh(66, 66, 0.5, height), { friction: 0.5 });
      const rand = random(41);
      const capsules: Body[] = [];
      for (let k = 0; k < 256; k++) {
        const x = -14 + 28 * ((k % 16) + 0.5 * rand()) / 16, z = -14 + 28 * (Math.floor(k / 16) + 0.5 * rand()) / 16;
        const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
        capsules.push(world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [x, height(x, z) + 3, z], rotation, velocity: [0, -speed, 0], friction: 0.5 })!);
      }
      steps(world, 40);
      await world.read();
      return capsules.filter((b) => !(b.position[1] > height(b.position[0], b.position[2]) - 1)).length;
    } finally {
      world.destroy();
    }
  };
  const whyList = process.argv.length > 3 ? process.argv.slice(3) : ['third+follow', 'third+inert', 'third+nolam', 'third+far', 'far', 'third+follow+far', 'third+follow+inert+nolam'];
  for (const v of (why ? whyList : seven ? ['deepturn'] : six ? ['follow'] : five ? ['nolam'] : four ? ['inert'] : three ? ['plain', 'third'] : ['off', 'plain', 'nofat', 'deep']) as Variant[]) {
    variant = v;
    const extra: Partial<WorldOptions> = v === 'off' ? {} : { ccd: true };
    const through: string[] = [];
    if (!why) for (const speed of [20, 40, 80]) through.push(`${speed} m/s ${await shots(speed, extra)}`);
    if (v === 'off') { console.log(`off: capsules through the mesh of 256: ${through.join(', ')}`); continue; }
    const field: string[] = [], mesh: string[] = [];
    let lost = 0;
    for (let k = 0; k <= 2; k++) {
      const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
      const f = await terrainPour(gpu, 'heightfield', { ...extra, ...g }), m = await terrainPour(gpu, 'mesh', { ...extra, ...g });
      field.push(`${cm(f.percentiles[1])} (${f.past2cm})`);
      mesh.push(`${cm(m.percentiles[1])} (${m.past2cm})`);
      lost += f.lost + m.lost;
    }
    console.log(`${v}: 99th percentile cm (past 2 cm), k = 0-2: heightfield ${field.join(', ')}; mesh ${mesh.join(', ')}; lost ${lost}; capsules through the mesh of 256: ${through.join(', ')}`);
  }
  console.log(`modules rewritten: ${Object.entries(applied).map(([k, n]) => `${k} × ${n}`).join('; ')}`);
  process.exit(0);
}
if (process.argv[2] === 'option') {
  const RULE: Partial<WorldOptions> = { ccd: true, ccdCapsuleTouchingFirst: true };
  const height = (x: number, z: number) => 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3);
  const { gridMesh } = await import('../tests/helpers/meshes.ts');
  const through: number[] = [];
  for (const speed of [20, 40, 80]) {
    const world = await World.create({ device: gpu, maxBodies: 300, ...RULE });
    try {
      world.addStaticMesh(gridMesh(66, 66, 0.5, height), { friction: 0.5 });
      const rand = random(41);
      const capsules: Body[] = [];
      for (let k = 0; k < 256; k++) {
        const x = -14 + 28 * ((k % 16) + 0.5 * rand()) / 16, z = -14 + 28 * (Math.floor(k / 16) + 0.5 * rand()) / 16;
        const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
        capsules.push(world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [x, height(x, z) + 3, z], rotation, velocity: [0, -speed, 0], friction: 0.5 })!);
      }
      steps(world, 40);
      await world.read();
      through.push(capsules.filter((b) => !(b.position[1] > height(b.position[0], b.position[2]) - 1)).length);
    } finally {
      world.destroy();
    }
  }
  for (const kind of ['capsule', 'raft'] as const) {
    for (const [name, extra] of (kind === 'capsule' ? [['the option', RULE]] : [['ccd: false', {}], ['ccd', { ccd: true }], ['the option', RULE]]) as [string, Partial<WorldOptions>][]) {
      const field: string[] = [], mesh: string[] = [];
      let lost = 0;
      for (let k = 0; k <= 2; k++) {
        const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
        const f = await terrainPour(gpu, 'heightfield', { ...extra, ...g }, kind), m = await terrainPour(gpu, 'mesh', { ...extra, ...g }, kind);
        field.push(`${cm(f.percentiles[1])} (${f.past2cm})`);
        mesh.push(`${cm(m.percentiles[1])} (${m.past2cm})`);
        lost += f.lost + m.lost;
      }
      console.log(`${kind}s, ${name}: 99th percentile cm (past 2 cm), k = 0-2: heightfield ${field.join(', ')}; mesh ${mesh.join(', ')}; lost ${lost}`);
    }
  }
  console.log(`the option: capsules through the mesh of 256 at 20, 40, 80 m/s: ${through.join(', ')}`);
  process.exit(0);
}
if (process.argv[2] === 'scenes') {
  const { buildCapsuleRagdollStairs, capsuleRagdollWorld } = await import('../examples/capsule-ragdolls-scene.ts');
  const hinges = await import('../examples/hinges-scene.ts');
  const terrain = await import('../examples/terrain-scene.ts');
  const ARMS: [string, Partial<WorldOptions>][] = [['ccd', { ccd: true, clashFallback: 'serial' }], ['the option', { ccd: true, ccdCapsuleTouchingFirst: true, clashFallback: 'serial' }]];
  const rate = (b: Body) => Math.max(norm(b.velocity), norm(b.angularVelocity));
  for (const [scene, options, build] of [
    ['capsule ragdolls on the stairs (200)', capsuleRagdollWorld(), (w: World) => buildCapsuleRagdollStairs(w).ragdolls.flatMap((d) => d.bodies)],
    ['box ragdolls on the stairs (hinges page)', hinges.WORLD, (w: World) => hinges.buildRagdollStairs(w).ragdolls.flatMap((d) => d.bodies)],
  ] as [string, { maxBodies: number }, (w: World) => Body[]][]) {
    const records: Uint8Array[] = [];
    for (const [name, extra] of ARMS) {
      const world = await World.create({ device: gpu, ...options, ...extra });
      try {
        const bodies = build(world);
        steps(world, 1740);
        let worst = 0, fastest = 0;
        for (let k = 0; k < 6; k++) {
          steps(world, 10);
          await world.read();
          worst = Math.max(worst, bodies.filter((b) => rate(b) > 0.1).length / bodies.length);
          fastest = Math.max(fastest, ...bodies.map(rate));
        }
        records.push(new Uint8Array(await world.solver.readBodies()));
        console.log(`${scene}, ${name}: moving (over 0.1) in the last second, the worst of 6 reads ${(100 * worst).toFixed(1)}% of ${bodies.length}; fastest ${fastest.toFixed(2)}`);
      } finally {
        world.destroy();
      }
    }
    const same = records[0].length === records[1].length && records[0].every((x, i) => x === records[1][i]);
    console.log(`${scene}: the body records at 30 s are ${same ? 'equal bit for bit' : 'DIFFERENT'}`);
  }
  const ends: Vec3[][] = [];
  for (const [name, extra] of ARMS) {
    const layout = terrain.terrainLayout(terrain.COUNTS.start);
    const world = await World.create({ device: gpu, ...terrain.worldOptions(layout), ...extra });
    try {
      const scene = terrain.buildTerrain(world, terrain.COUNTS.start);
      const pile = scene.fill();
      const capsules = pile.filter((b) => b.shape === 'capsule').length;
      steps(world, 540);
      await world.read();
      const before = pile.map((b) => [...b.position] as Vec3);
      steps(world, 60);
      await world.read();
      const movers = pile.filter((b, i) => norm(sub(b.position, before[i])) > 1e-3).length;
      const lost = pile.filter((b) => !b.position.every(Number.isFinite) || b.position[1] < terrain.terrainHeight(b.position[0], b.position[2]) - 1).length;
      ends.push(pile.map((b) => [...b.position] as Vec3));
      console.log(`terrain page (${pile.length} bodies, ${capsules} capsules), ${name}: moving over 1 mm over steps 540-600: ${movers}; lost ${lost}`);
    } finally {
      world.destroy();
    }
  }
  console.log(`terrain page: largest difference in position between the two runs at step 600: ${Math.max(...ends[0].map((p, i) => norm(sub(p, ends[1][i])))).toExponential(2)} m`);
  process.exit(0);
}
if (process.argv[2] === 'dose') {
  const arms: [string, Partial<WorldOptions>][] = [['ccd: false', {}], ...[1.2, 2.4, 4.8, 9.6, 19.2, 1000].map((m) => [`minSpeed ${m}`, { ccd: { minSpeed: m } }] as [string, Partial<WorldOptions>])];
  for (const [name, extra] of arms) {
    const p99: number[][] = [[], []];
    const past = [[0, 0], [0, 0]]; // [passing the 4.8 m/s test, the rest] × [past 2 cm, all]
    for (let k = 0; k <= 2; k++) {
      const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
      for (const [s, as] of (['heightfield', 'mesh'] as const).entries()) {
        const r = await terrainPour(gpu, as, { ...extra, ...g });
        p99[s].push(r.percentiles[1]);
        for (const x of r.rows) {
          past[x.sweeps ? 0 : 1][1]++;
          if (x.depth > 0.02) past[x.sweeps ? 0 : 1][0]++;
        }
      }
    }
    const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
    console.log(`${name}: 99th percentile (cm), k = 0-2, heightfield ${p99[0].map(cm).join(' ')} (mean ${cm(mean(p99[0]))}), mesh ${p99[1].map(cm).join(' ')} (mean ${cm(mean(p99[1]))}); past 2 cm: ${past[0][0]} of ${past[0][1]} passing the 4.8 m/s test (${((100 * past[0][0]) / past[0][1]).toFixed(2)}%), ${past[1][0]} of ${past[1][1]} of the rest (${((100 * past[1][0]) / past[1][1]).toFixed(3)}%)`);
  }
  process.exit(0);
}
for (const [name, extra] of [['ccd: false', {}], ['the default', {}]] as [string, Partial<WorldOptions>][]) {
  console.log(`\n${name}: 99th / 99.9th percentile / deepest (cm), heightfield then mesh, and heightfield less mesh at the 99th (mm)`);
  const all: { depth: number; speed: number; sweeps: boolean }[] = [];
  const deep: { depth: number; speed: number; sweeps: boolean }[] = [];
  for (let k = 0; k <= 4; k++) {
    const g = k ? { gravity: [0, -9.81 * (1 + k * 1e-6), 0] as Vec3 } : {};
    const field = await terrainPour(gpu, 'heightfield', { ...extra, ...g });
    const mesh = await terrainPour(gpu, 'mesh', { ...extra, ...g });
    console.log(`  k = ${k}: ${cm(field.percentiles[1])} / ${cm(field.percentiles[2])} / ${cm(field.deepest)}; ${cm(mesh.percentiles[1])} / ${cm(mesh.percentiles[2])} / ${cm(mesh.deepest)}; ${((field.percentiles[1] - mesh.percentiles[1]) * 1000).toFixed(2)} mm; lost ${field.lost} and ${mesh.lost}; past 2 cm ${field.past2cm} and ${mesh.past2cm}`);
    for (const r of [field, mesh]) {
      all.push(...r.rows);
      deep.push(...r.rows.filter((x) => x.depth >= r.percentiles[1]));
    }
  }
  const share = (rows: typeof all) => rows.filter((x) => x.sweeps).length / rows.length;
  const median = (rows: typeof all) => [...rows].map((x) => x.speed).sort((a, b) => a - b)[Math.floor(rows.length / 2)];
  console.log(`  capsules passing the sweep test at 10 s (as the default would test them): ${(100 * share(all)).toFixed(2)}% of all ${all.length}, ${(100 * share(deep)).toFixed(2)}% of the ${deep.length} at or past the 99th percentile; median speed ${median(all).toFixed(3)} m/s of all, ${median(deep).toFixed(3)} m/s of those`);
}
process.exit(0);
