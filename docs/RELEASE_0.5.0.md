# three-avbd 0.5.0-rc.1

**Unreleased candidate.** This follows 0.4.0-rc.1 and includes the work planned for 0.4.0-rc.2.
These notes cover changes through #519 (December 30). The archives checked below are older: the last is from
December 12 (#486), so check the exact archive again before release. See the [changelog](../CHANGELOG.md) for migration details. Measurements come
from one Apple M4 Max, mostly using headless Dawn under Node.

## Try the candidate locally

From a checkout with dependencies installed, run `pnpm build:lib` and then
`npm pack --ignore-scripts`. The first command replaces the generated `build/` directory.
The second produces `three-avbd-0.5.0-rc.1.tgz` locally and skips lifecycle scripts.
Keep the archive's SHA-256 with the commit you tested. The version alone cannot distinguish
local builds. See [Fresh Three.js consumer](SETUP.md#fresh-threejs-consumer) for an example.

### December 12 archive (historical)

The RC from #486 with the release README and changelog updates has SHA-256
`72af7480abe9a42884c6a43e1ac2209b17077d74f2acea5b849b7ffc2880e994`.
Fresh offline npm installs with strict peer resolution loaded all six entry points
on Three 0.186.0 and 0.187.0. On both, the installed CLI cooked a sample rig with
weighted pins and its JSON matched the in-memory GLTFLoader workflow.
On 0.187.0 the consumer also passed strict TypeScript checks, built with Vite
and followed a moving strand root for 120 steps on Apple Metal. These checks
reused local type packages, build tooling and Dawn.

A separate offline install with Three 0.187.0 and Three Destruction built from
`bb1679de` resolved one copy of the RC and loaded `three-destruction/avbd`.
This checks the RC peer range only. Repeat on the stable archive before publication.

Browser review is open. Check a bare root visit and a direct scene link, then all
12 gallery picks on desktop and mobile. On a narrow screen, verify that the runway
model clears the controls. In the character editor, paint a second bone, switch
material presets and continue painting. Cancel a switch to Rigid and check the
weights in the export. Also exercise both hair solvers and the fresh consumer.

### Earlier integration checks, December 12

Both archives below predate the mesh and character tools. Their checks do not cover the
frozen feature set. Retest the exact archive, including its installed CLI and peer resolution.

The local pack from `da5e5bc7` had SHA-256
`b1fd7ee782d82e759266e5d146cddf8342d80e26770dcbf3d25b4a457e22a18e`.
All six entry points imported and typechecked in an isolated consumer using existing dependencies.
The standalone example built, and a moving parent drove strands for 120 steps on Apple Metal.
Three Destruction `8b944f88` typechecked against the extracted declarations and passed 216 tests
across 31 consumer files with GPU tests enabled. Its peer range at that commit accepted this exact RC and excluded
stable 0.5.0.
A registry install and browser validation remain outstanding.

A local stable-version rehearsal from `bf619495` changed only the packed manifest
version to `0.5.0` (archive SHA-256
`a4536700437c146ba947c11ee7d89472e3d2444f10aeccd05d6f45d4a182c7bb`).
The six imports, strict types, standalone build, 120-step strand check and all
216 Destruction consumer tests passed again. Direct extraction bypassed peer resolution.
Destruction #223 merged at `7bf0448` and accepts both exact versions without changing the development pin. Recheck peer resolution and the actual final package before release.
This rehearsal left the source version at the RC.

## What's new

### Since the December 12 snapshot

A World that uses none of these runs the same shaders as before.

- **A walking character.** [`CharacterController`](API.md#walking-character--2026-12-29-ste-3787) walks, jumps, climbs steps,
  keeps to slopes, slides along walls, rides moving floors and pushes what is loose.
- **Sliders.** [`addJoint(a, b, { type: 'slider' })`](API.md#sliders-ste-3339-2026-12-29) with limits, a velocity motor, a position
  motor, or a spring and damper. A scene file cannot hold one yet.
- **Capsules and convex hulls together.** [They collide](API.md#capsules-against-hulls--2026-12-30-ste-4440), as bodies and as compound
  parts, so ragdolls and characters can share a scene with hull rocks, cylinders and cones. A World refused to hold both before.
- **Bouncing.** Set [`restitution`](API.md#rigid-contact-restitution-opt-in--2026-12-29-ste-3329) from 0 to 1 on a body. It acts on
  impacts above 1 m/s between rigid bodies.
- **Scenes of any size.** [`World.create({ units: { length: 0.01 } })`](API.md#world-units-opt-in--2026-12-30-ste-4434) makes 1 cm
  blocks stack and pile like 1 m ones. Without it they sink into each other. Shorten the time step to match.
- **Straighter sliding, and boxes that fall when they should.** `sharedFrictionPenalty` keeps a fast sliding box on its line (0.00° off against 8.64°
  at 50 m/s). `startAtRestHeldUp` lets touching boxes fall when they lose their support instead of hanging in the air. Both
  stay off: some of the settling tests do not pass with them on ([Findings](FINDINGS.md), 2026-12-30).
- **Hair and robots.** Guide cooking, cards, follower ribbons and GPU deformation ([hair authoring](HAIR_AUTHORING.md)), and
  [robot examples](ROBOTICS.md) that pick up cloth and props.

**Fixed for every World:**

- A box dropped down the side of a mesh wall could be pushed into the floor and pop out (8 of 72 drops). It now lands and stays.
- Making any body a sensor made hinge position motors let go of their load, and joints with a pull threshold stop breaking.
- Adding bodies while a simulation runs no longer compiles shaders again.

**New examples to play:** [drive through a wall](https://three-avbd.vercel.app/examples/car.html) and get out to walk,
[the same tower at any size](https://three-avbd.vercel.app/examples/any-size.html),
[a jar of sweets](https://three-avbd.vercel.app/examples/sweets.html) to tip out, and
[Rapier's own demos in both engines](https://three-avbd.vercel.app/examples/rapier-demos.html), side by side.

### Up to December 12

- **Experimental mesh and character tools (#483–486).** Use
  [addPhysicsMesh](USER_GUIDE.md#physics-for-a-loaded-mesh) from `three-avbd/cook` for a
  rigid prop. Run `three-avbd-cook` on a GLB offline to reuse the collider at spawn time.
  Recook after changing geometry or scale. `ClothMeshOptions.surface` lets a coarse simulation
  drive a detailed surface.
- **Character authoring.** The [editor and recipe workflow](USER_GUIDE.md#character-physics-from-a-recipe)
  binds regions to a shared animated skeleton. Version 2 assets carry material settings and
  weighted cloth pins. Check the fit through the full animation before shipping a garment.
  The folding lab is a demo. It does not establish general cloth manipulation accuracy.

- **Rods and hair.** Use [`world.addRods`](API.md#cosserat-rods-2026-12-08-ste-3657) for
  coupled particle chains that bend and twist in the AVBD solver. For hair driven by a moving
  head, [`world.addStrands`](API.md#independent-strands-2026-12-11-ste-3657) runs a separate
  GPU Cosserat solver on the World's clock. Its contacts with up to four sphere or capsule
  obstacles are one-way. Strands cannot push the character back.
  Use `refineContacts` for overlapping obstacles. The [hair authoring guide](HAIR_AUTHORING.md)
  covers the Blender exporter, offline cooking, binding and GPU deformation added
  after the December 12 archive.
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

- **Contact stiffness is in newtons and metres.** Bodies much smaller than 1 m sink into each other unless the World has `units`.
- **Not combined yet.** Sliders and `units` are refused with SDF collisions, and `units` with custom shaders.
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
