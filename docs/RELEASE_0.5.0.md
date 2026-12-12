# three-avbd 0.5.0-rc.1

**Unreleased candidate.** This follows 0.4.0-rc.1 and includes the work planned for 0.4.0-rc.2.
These notes cover #477, #478 and the stabilization changes based on `d07aefd0`
(2026-12-12). See the [changelog](../CHANGELOG.md) for migration details. Measurements come
from one Apple M4 Max, mostly using headless Dawn under Node.

## Try the candidate locally

From a checkout with dependencies installed, run `pnpm build:lib` and then
`npm pack --ignore-scripts`. The first command replaces the generated `build/` directory.
The second produces `three-avbd-0.5.0-rc.1.tgz` locally and skips lifecycle scripts.
Keep the archive's SHA-256 with the commit you tested. The version alone cannot distinguish
local builds. See [Fresh Three.js consumer](SETUP.md#fresh-threejs-consumer) for an example.

### Local integration check, December 12

The local pack from `da5e5bc7` had SHA-256
`b1fd7ee782d82e759266e5d146cddf8342d80e26770dcbf3d25b4a457e22a18e`.
All six entry points imported and typechecked in an isolated consumer using existing dependencies.
The standalone example built, and a moving parent drove strands for 120 steps on Apple Metal.
Three Destruction `8b944f88` typechecked against the extracted declarations and passed 216 tests
across 31 consumer files with GPU tests enabled. Its peer range accepts this exact RC and excludes
stable 0.5.0. Coordinate that change and retest the final archive before a stable release.
A registry install and browser validation remain outstanding.

A local stable-version rehearsal from `bf619495` changed only the packed manifest
version to `0.5.0` (archive SHA-256
`a4536700437c146ba947c11ee7d89472e3d2444f10aeccd05d6f45d4a182c7bb`).
The six imports, strict types, standalone build, 120-step strand check and all
216 Destruction consumer tests passed again. Direct extraction bypassed peer resolution.
[Destruction #223](https://github.com/sbobyn/three-destruction/pull/223) adds exact
stable compatibility. Recheck peer resolution and the actual final package before release.
This rehearsal left the source version at the RC.

## What's new

- **Rods and hair.** Use [`world.addRods`](API.md#cosserat-rods-2026-12-08-ste-3657) for
  coupled particle chains that bend and twist in the AVBD solver. For hair driven by a moving
  head, [`world.addStrands`](API.md#independent-strands-2026-12-11-ste-3657) runs a separate
  GPU Cosserat solver on the World's clock. Its contacts with up to four sphere or capsule
  obstacles are one-way. Strands cannot push the character back.
- **Collider tools.** Draw the collision geometry with `DebugColliders`. Create cylinders and
  cones as faceted convex hulls. Choose a friction combine rule per World and filter contact
  notifications by minimum impulse per body.
- **Soft bodies.** `world.addTets` (Stable Neo-Hookean tets on a particle set), with damping, live material changes
  and `TetMesh` to draw them.
- **Cloth self-contact** against triangles and edges (opt-in): `addCloth({ selfContact: 'triangles' })`.
- **`three-avbd/cook`** makes a box, sphere, capsule or hull collider from a mesh, and reports how close it is.
- **Other additions** include particle damping, `interpolate`, and opt-in friction, CCD and joint options.

## Upgrading a World

Coming from 0.3.0? First review the [0.4 breaking changes](RELEASE_0.4.md#breaking-changes-and-migration).
From 0.4.0-rc.1, check the following settings in both `World.create` and `World.load`.
Scene files omit solver settings, so pass them again when loading. **Sleeping and CCD still
default to off.**

- **Direct dispatch is on by default.** The GPU solver uses direct primal and dual dispatches.
  Particle worlds with no massive rigid bodies skip the rigid primal pass. To restore the
  previous encoding for a World without sleeping, use
  `dispatch: { directPrimal: false, directDual: false, skipRigidPrimal: false }`.
- **`startAtRestMovingSupport` is on.** Riders retain motion when a supporting platform
  reverses. Set `startAtRestMovingSupport: false` for the previous behaviour.
- **`clashFallback` defaults to `'parallel'`.** Since #478, the solver processes conflicting
  rigid groups of up to 256 bodies in order. Larger groups and particle conflicts can still
  produce different results between runs. For repeatable comparisons, set
  `clashFallback: 'serial'` on both the original and restored Worlds. Restoring a snapshot
  keeps the receiving World's setting. Large groups can take longer in serial mode.
- **`ccd: true` also checks rotation.** The solver corrects corners that rotate through a
  fixed body. Set `ccdTurnCompounds: false` to disable the check for compounds. Boxes and
  hulls always use it with CCD enabled.
- **Contact callbacks have a defined order.** Within each step, `onContact` delivers ends
  before begins, then sorts each group by `a.id` and `b.id`. Check any logic that acts on
  the first event.

## Scenes after papers

- **AVBD and VBD.** The playground's large scenes follow the AVBD paper's figures. "Paper cases" runs
  Fig. 2 and Fig. 4's spring-ratio cases on the CPU reference, with a switch to plain VBD. The papers' timings are not
  a claim about your device.
- **NeDO (new):** four scenes rebuilt from NeDO's published parameters (github.com/zhojyu/nedo).
  - Sheets on a spinning sphere.
  - Banded beams: the hanging beam stretches within 1.2% of a bar's theory from 1:1 to 1,000:1 (FINDINGS 2026-12-06).
  - A squishy ball: it comes back up only 7 cm from 0.5 m, because our step damps the bounce (FINDINGS 2026-12-06).
  - A twisting cloth, shown passing through itself.

  They are not NeDO's cloth model or contact.

## Side by side with NeDO-Web-Sim

NeDO-Web-Sim v0.3.0, unmodified, ran beside our port of its two benchmark scenes, each library in its own Node + Dawn
process. Both ran at dt 1/300 s and 5 iterations, though an iteration is not the same unit in the two libraries
(FINDINGS 2026-12-08, "NeDO-Web-Sim beside us"; [raw data](measurements/nedo-bench-2026-12-08.json)).

- **10K hanging cloth**, self-contact on both sides: ours takes 1.65 ms a step, against their 5.16 at fp32 and 3.01
  at f16.
  - Their cloth stays within 1 mm of the plane (ours sinks 8–11 mm); their pinned corners stretch further (strain
    14 against 4.4).
- **Squishy ball:** they are 13% faster pipelined (1.62 against 1.86 ms), and we are 18% faster on the GPU (1.23
  against 1.49).
  - Theirs lands on time and 7 mm deep. Ours lands 2 steps late and 11 mm deep, and is still moving at 2 s.
- These are Node numbers, not browser numbers.

## Against Rapier

[COMPARISON.md §3](COMPARISON.md#rerun-on-current-main--2026-12-08) reran the comparison on 2026-12-08 against Rapier
0.21.0, whose compat build uses one CPU thread. **Caveat:** the 110k ring, piles, joints, CCD and events ran on a busier
GPU, so those three-avbd times may read up to about 30% high. No speedup ratio is quoted where either engine misses the
quality target.

**Results for Rapier:**
- **Small scenes at equal quality:** 0.17 ms against our 1.37 on a 100-body grid.
- **Resting scenes with sleep:** 0.12 ms for a 1k pile.
- **Jointed chains, the heavy stack and analytic motion:** on a 20-link chain at 16 iterations it is accurate to
  0.64 mm, which none of our counts up to 32 reach.

**Results for three-avbd:**
- **Settling:** only we bring the 1k pile to the contact target.
- **Resting 10k scenes with sleep on:** 0.57 ms against 1.05 on the grid; both engines meet the target.
- **Scale:** 1.8 ms against 57 ms on a 9k ring, and 9–12 ms against 1,124 ms on a 110k ring. Both engines miss the
  target there, so these are not quality-matched.
- **The rotating-blade CCD case:** only we hit it.

## Take an example and change it

Open the site root for twelve highlights. Try grabbing a rope or throwing the crate,
dragging a jelly mould, knocking down a pre-cut marble block, or switching between
cloth and collision proxies on the runway. Hair includes six styles and brush tools.
The All demos tab exposes the searchable catalog, and Compare opens the Rapier comparisons.
Existing 3D links with a scene parameter still open that scene. Use `/index.html` for the playground.

- **Start a project.** The [standalone example](SETUP.md#fresh-threejs-consumer) uses the
  installed package. When adapting a gallery scene, also copy its local helpers and assets.
- **Edit a scene file:** `examples/scene-file.html` loads a scene file with `World.load`, lets you edit it, and saves
  the running World with `world.describe()`. docs/USER_GUIDE.md has "Make your own scene file".

## Known limits

- **Wall Smash.** One brick passed through the floor in the original parallel solver.
  After #478, the 2k wall held in [80 M4 Max trials](FINDINGS.md#2026-12-12--wall-smash-2k-order-small-clashing-rigid-colours-ste-3768).
  This result covers one fixture and does not rule out tunnelling in other scenes.

- **Independent strands require adaptive storage.** Remove live strand sets before saving,
  restoring or describing the World. Rod elements also lack a scene description format.
- **Cloth self-contact is opt-in and incomplete.**
  - Folds still cross: three stacked sheets cross at 184–214 points at 2 s (FINDINGS 2026-12-09, S2).
  - Edge–edge runs can diverge under `clashFallback: 'parallel'` when colour clashes remain.
    With `'serial'`, all five recorded runs matched on each tested pad (FINDINGS 2026-12-09, #445).
  - It is refused with CCD, sleep, islands and fixed storage.
- **Stiff cloth needs small steps.** The flag-pole example now takes four steps per 60 Hz frame.
  It settled in eight headless trials at 240 Hz. At 120 Hz it can gain energy without a throw.
- **Fast impacts.** In a 2,000-box pour at 30 Hz, one box passed through the floor with CCD off.
  With `ccd: true` the deepest corner still reached 11.8 cm below the surface. CCD reduces
  tunnelling but does not guarantee shallow contacts.
- **Hardware coverage.** These measurements do not establish browser performance or results on
  the M1 or GTX 1080.
- **Open issues from 0.4.0-rc.1:**
  - Hinge flips (opt-in `joints.alignHinges`).
  - Fast CCD tumbles at 60 Hz (the turn check now runs with `ccd`).
  - Thin compound parts sinking into heightfields (opt-in `solidHeightfields: 'columns'`).
  - Dense boxes and hulls can still spin and rebound at high speeds. The 50 m/s sphere case is fixed.
  - A roughly 3% impact rebound.
