# Changelog

## 0.5.0-rc.1 (unreleased)

This candidate follows 0.4.0-rc.1 and includes the changes originally planned for 0.4.0-rc.2.
The comparison starts at the 0.4.0-rc.1 preparation commit (`f6d8fd5`, #287). The exact cutoff of
the published archive is unconfirmed for #288–#301, which merged later that day.

Experimental additions through #486 include `addPhysicsMesh` in `three-avbd/cook`,
the offline `three-avbd-cook` GLB command, `ClothMeshOptions.surface`, and character
recipes with materials and weighted attachments. See the [0.5 notes](docs/RELEASE_0.5.0.md)
before reusing an older RC archive. The package version is unchanged.

After the December 12 snapshot, #488–#499 added optional strand contact refinement,
[guide cooking, cards, follower ribbons and mesh binding](docs/HAIR_AUTHORING.md),
GPU deformation with `createHairDeformer` and `createHairMesh`, and the CLI's
`--hair` mode. [Robot manipulation](docs/ROBOTICS.md), selectable portraits and
local GLB fitting are examples. Earlier archives with the same version may
lack these APIs.

The package omits JavaScript and declaration maps because their TypeScript
sources were absent from the archive. Debug installed code in emitted JavaScript
or use the source checkout for TypeScript debugging.

The main additions are soft bodies, cloth self-contact, collider cooking, rods and independent
strands. **Sleeping and continuous collision detection (CCD) remain opt-in.** Measurements below
are from an Apple M4 Max using headless Dawn unless otherwise noted. They do not establish
performance on the M1 or GTX 1080.

The experimental [groom pipeline](docs/HAIR_AUTHORING.md) adds offline guide
cooking, tapered cards and hair mesh binding to the cook entry. The December 12
archives predate these additions.

The experimental groom path also includes seeded interpolated ribbons,
GPU mesh deformation and a Blender export panel. The physics lab adds
motorized cloth pickup. Serial URDF dynamics are an example-level adapter.

### Added since #510

- **Slider (prismatic) joints** (STE-3339): `addJoint(a, b, { type: 'slider', axisA, limits, motor })`. B slides along
  one axis of A and does not turn. Limits in metres; a velocity motor, a hard position motor, or a spring and damper
  (`stiffness`, `damping`: a suspension strut), each capped by `maxForce`. `Joint.position`, `velocity`, `motorForce` and
  `atLimit` read it back; `breakForce`, snapshots and sensors work with it. Not with SDF collisions, and a scene spec
  cannot hold one yet. [Measurements](docs/FINDINGS.md).
- **Example: [drive through a wall](examples/car.ts)** (STE-4404). A pickup built from joints (sliding struts, steered hubs,
  driven wheels) and walls whose mortar breaks. Press E to get out and walk with a `CharacterController`. No vehicle controller is added to the library: the car is about 80 lines
  of `examples/car-scene.ts`.

- **Walking character** (STE-3787): `CharacterController` walks, jumps, climbs steps, keeps to slopes and stairs, slides along
  walls, rides moving and turning floors, pushes what is loose and weighs on what it stands on. Give it a query snapshot
  each step. [API](docs/API.md#walking-character--2026-12-29-ste-3787).
- `QuerySnapshot.contacts` (every surface near a sphere or capsule, with its gap and direction), `QuerySnapshot.poseOf` and
  `Body.mass`.
- **Bouncing** (STE-3329): set `restitution` from 0 to 1 on a body; `World.create({ restitutionCombine })` picks how two
  bodies' values combine (`'average'` by default, or `'min'`, `'multiply'`, `'max'`). It acts on impacts above 1 m/s
  between rigid bodies, in Worlds with adaptive storage and the built-in shaders; not against particles or SDF
  collisions. Worlds that set none run the same shaders as before.
  [API](docs/API.md#rigid-contact-restitution-opt-in--2026-12-29-ste-3329).
- **Capsules and convex hulls collide** (STE-4440), as bodies and as compound parts. A World refused to hold both until now, so
  capsule ragdolls, limbs and characters could not share a scene with hull rocks, props, cylinders or cones.
  `capabilities.capsuleHullCollisions` is true where hulls are native. [Example](examples/sweets.ts),
  [API](docs/API.md#capsules-against-hulls--2026-12-30-ste-4440).
- **Scenes of any size** (STE-4434): `World.create({ units: { length: 0.01 } })` says how big an ordinary body of the scene is.
  Contact stiffness, tolerances, speed limits and soft-body constants then follow it, so 1 cm blocks stack and pile like
  1 m ones; without it they sink into each other. Also `mass` and `time`. Use a time step in proportion (1/600 s at 1 cm
  is 1/60 s at 1 m). Not with SDF collisions or custom shaders. Worlds without `units` run the same shaders as before.
  [Example](examples/any-size.ts), [API](docs/API.md#world-units-opt-in--2026-12-30-ste-4434).
- Three more of Rapier's own demos on the [side-by-side page](examples/rapier-demos.html): restitution, Newton's cradle and
  prismatic joints. Eight still wait for features.

### Changed (defaults)

- **GPU dispatch** (#461, #462, #465, STE-3690). `World` now defaults to direct primal and dual
  dispatches even with sleeping off. Particle worlds skip the rigid primal pass while no rigid
  body has mass. The tested results matched bit for bit. For the previous non-sleeping encoding,
  set `dispatch: { directPrimal: false, directDual: false, skipRigidPrimal: false }`. Worlds with
  sleeping already used both direct passes. See [dispatch measurements](docs/FINDINGS.md)
  from 2026-12-11 for host encoding costs and GPU load limitations.

- **Default change: `startAtRestMovingSupport` is on in `World.create` and `World.load`** (2026-12-08, #427, STE-3773;
  the option itself was added opt-in in #336, STE-3761). A dynamic body touching a fixed body that moves this step (a
  `moveTo` platform, a conveyor or turntable given a velocity) is no longer started at rest, so a rider is not left
  behind where its platform turns back. The rider on a reversing platform at 10 iterations ends 0.086 m from a
  Coulomb block instead of 1.56 m behind; the 40-course brick ring (9,840 bricks) still loses 0; the other
  moving-support scenes measured (conveyors, turntables, pushers, carts, glides, slow pushes, a pendulum) are within
  0.5 mm and 2% (docs/FINDINGS.md 2026-12-08, "`startAtRest` on rigid bodies"). Every World now compiles one more
  module, `warmStartBodies`' own. `GpuSolver3D`'s own option stays off. **Way back:** `startAtRestMovingSupport:
  false`, which compiles and binds exactly what the World did before, or revert #427.
- **`clashFallback` defaults to `'parallel'`** in `World.create`, `World.load`, `GpuSolver3D` with
  built-in solve shaders and the playground (#387, STE-3768). The original parallel variant
  reduced Brick Ring 110k's worst step from 410–412 ms to 39–41 ms on a quiet GPU (2026-12-06).
  Since #478 small conflicting rigid groups run in order (see Fixed). Larger groups and particle
  conflicts, including edge–edge cloth self-contact, can still give different results on repeated
  runs. For replay comparisons, pass `clashFallback: 'serial'` when creating or loading each World.
  A snapshot records the setting but restore keeps the receiving World's setting.
- **Default change for `ccd: true` users: the CCD turn check.** With `ccd` on, a pass after the solve pushes back out
  the corners of a dynamic box or hull that the step's turn took through a fixed body it touches (#293, 2026-12-04),
  and a CCD mover's pad counts its own spin (#296). Compounds get the same check (`ccdTurnCompounds`, opt-in in #361,
  following `ccd` since #382, 2026-12-06): the 10,000-compound pours' deep events with `ccd` fell from 23 and 14 to 2
  and 1 (docs/FINDINGS.md 2026-12-05, "CCD turn check for compounds"). The turn check costs 2.0% a step while a box
  pour falls and 0.8% on the mesh pour (2026-12-05, "CCD cost on a quiet GPU"). `ccd` off, the library default, is
  unchanged byte for byte. **Way back:** `ccdTurnCompounds: false` for compounds. The box and hull turn check has no
  option; turning `ccd` off is the only way back short of reverting #293 and #296.
- **Default shader change, same results word for word: a pending body does not search for a colour again in the same
  step** (2026-12-08, #421, STE-3768). A pending body that beat its pending neighbours and found no colour under the
  cap is marked SEARCHED in its colouring state word and skipped for the rest of the step's rounds. No buffer, binding
  or layout changed. Brick Ring 110k's worst step falls from 27–28 ms to 15–18 ms (docs/FINDINGS.md 2026-12-08, "A
  pending body no longer searches"); a quiet rerun found no visible cost on Brick gables 6.7k or Hanging sheet 2.5k
  (2026-12-08, #432). The module text changed, so module-text pins were retaken beside their old values. **Way
  back:** no option; revert #421.
- **Default shader change, same results word for word: the adjacency sort is no longer quadratic** (2026-12-06, #405,
  STE-3768). `sortAdjacency`, shared by the 2D and 3D GPU solvers, merge-sorts a list of over 32 constraints, stably,
  so every list comes out in the order it did. Brick Ring 110k's adjacency phase falls from 4.5–15.3 ms to 1.3–2.8 ms
  while the ball holds 387 or more constraints, and its worst step from 39–42 ms to 27–28 ms; scenes without a long
  list read 0.992–1.004 (docs/FINDINGS.md 2026-12-06, "The adjacency sort no longer costs the square"). **Way back:**
  no option; revert #405.
- **Behaviour change: contact events within a step reach `onContact` listeners in a fixed order** (2026-12-06, #392,
  STE-3772): steps in order, ends before begins as before, and now within either kind by `a.id`, then `b.id`. Before,
  the order within a kind was the GPU's storage order, so two identical runs could deliver one step's events
  differently (64 boxes landing together: 19 of 19 later runs differed before, 0 of 19 after; docs/FINDINGS.md
  2026-12-06). Which events are delivered and their contents are unchanged; the sort is CPU-side at the read. **Way
  back:** no option; revert #392.

### Added

- **Demo gallery** (#477, STE-3785). The front page opens curated highlights, with captures,
  search and comparison filters. New examples include Rope and crate, Marble collapse
  and Fashion runway. The jelly tray supports spring dragging. The humanoid examples
  use CC0 Blender Studio meshes with an option to inspect their collision proxies.

- **Rods and hair** (#476, STE-3657). Use `World.addRods` for particle chains with bend and twist in the
  coupled solve. `World.addStrands` runs independent GPU strands with animated or body-driven roots
  and up to four one-way sphere or capsule contacts. It requires adaptive storage. Save, restore and
  scene descriptions refuse live strand sets. The Hair gallery adds six styles and interactive brushes.
  See [Independent strands](docs/API.md#independent-strands-2026-12-11-ste-3657).

- **`DebugColliders`, a debug render** (STE-3288): `new DebugColliders(world, { color?, include?, includeDisabled?,
  segments? })` is a `THREE.LineSegments` of every collider's outline (box, sphere, capsule, hull, compound parts,
  static mesh and heightfield triangle edges), placed by `update()` from each body's last observed pose. It starts no
  readback and changes nothing in the solver or any default; `dispose()` frees its geometry and material. Additive
  export from `three-avbd`. docs/API.md "Debug render"; `tests/debug-colliders.test.ts` (CPU). Not checked in a
  browser.
- **Cylinders and cones** (STE-3288): `world.addCylinder({ radius, halfHeight, segments? })` and
  `world.addCone({ radius, halfHeight, segments? })`, with the shape builders `cylinderHull` and `coneHull`. They are
  **faceted** convex hulls (default 16 segments; at most 16 for a cylinder and 31 for a cone, the 32-vertex hull
  limit) added through `addHull`, so they are hull bodies: mass and inertia are the faceted solid's own, and they
  inherit the hull limits (native collision needs the ninth storage buffer, capsule–hull pairs are refused). Local y is
  the axis, as three.js `CylinderGeometry` and `ConeGeometry`; the body keeps the rotation given, and a cone's sits at
  its centre of mass. Nothing changes for existing scenes ([API](docs/API.md#bodies)).
- **`minContactImpulse`: a begin-impulse threshold on contact events** (opt-in, STE-3288). A body option (also on
  pool templates, `addStaticMesh` and `addHeightfield`) and `body.minContactImpulse`, in N·s, default 0. A begin
  below its pair's threshold (the lower one of its reporting bodies) is not delivered, and neither is that pair's
  end. Filtered on the host as events are delivered: no GPU change and no new readback, so held-back events still
  take room in `maxContactEvents`. Not kept by `World.save`: after a restore, a pair held back earlier reports its
  end. Tests: `tests/contact-min-impulse.test.ts`, `tests-gpu/contact-min-impulse.gpu.test.ts` (headless Dawn, M4
  Max). Default 0 delivers every event as before.
- **`frictionCombine`: a friction combine rule** (opt-in World option, STE-3288). It sets how a contact's friction
  comes from its two bodies': `'geometric'` (default, sqrt(μa · μb) as before), `'min'`, `'max'`, `'average'` or
  `'multiply'`. The rule is one per World, fixed at creation. It applies on the GPU at every site that combines
  friction (the narrowphase, the geometry path, compounds, cloth self-contact, the SDF bridge) and in the reference
  (`Solver.frictionCombine`). With a 30° ramp (μ 0.4) and a box (μ 0.1), every rule slides within 1.9 % of the
  analytic distance in 1 s (M4 Max, headless Dawn).
  - **The default is unchanged:** without the option, or with `'geometric'`, every module compiles byte for byte as
    before, pinned to hashes from main. The way back is to omit the option.
  - **Not with** a custom contacts module.

- **Particle prediction and scheduling** (#459, #476). `particleGuess: 'inertial'` starts particles
  with the full gravity prediction, which can help stiff rods sag. The default stays `'adaptive'`.
  For eligible particle worlds without sleeping, `dispatch.staticColors` reuses the colouring of
  a fixed constraint graph. `dispatch.greedyColors` and `dispatch.blockPrimal` can change the
  solve order and results. All three options default to false.

Soft bodies and particles
- `world.addTets(set, tets, { youngs, poisson, rest? })`: Stable Neo-Hookean tetrahedra on a particle set, with the
  `TetElements` handle, `latticeTets(nx, ny, nz, cell)` and `snhParameters(youngs, poisson)` (#307, #312; CPU reference
  in #294). With `collide: true` a body collides with other colliding bodies and with self-colliding cloth; the World
  option `particlePairMarginFraction` caps how far two particles rest into each other (#319, STE-3658).
- `addTets(..., { damping })` (opt-in, β in seconds): strain-rate damping on tet bodies (#341, reference #324). It
  never damps rigid motion. The first damped body compiles the damping variant; without one every shader is unchanged.
- `tets.setMaterial({ youngs?, poisson?, damping? })` and `set.friction = f`, live from the next step;
  `TET_ATTRIBUTES` on the main entry (#378).
- `TetMesh`: draws tet bodies as their boundary surfaces straight from the GPU (#322).
- `world.addParticles({ damping })` and `set.damping` (opt-in, default 0): a velocity damping rate in 1/s for a
  particle set, so a swinging rope or strand comes to rest (#401, STE-3657). Rate 0 is the World as before bit for bit,
  and no shader is new or changed. Scene spec `particleSets[i].damping` (version 4, no bump) records it, so
  `World.describe` writes a damped set and `World.load` restores it; a set at rate 0 writes nothing (#409).
- `World.create({ startAtRest: true | false | 'rigid' })` (default `true`, what the World did; #404, STE-3773).
  `'rigid'` keeps the rest start for rigid bodies and never applies it to particles, so a tet body or stiff cloth
  released from rest falls instead of creeping (the NeDO cantilever hangs 62 mm with the rule, 430 mm without,
  reference 444 mm; docs/FINDINGS.md 2026-12-06, "Start at rest holds a soft body up"). `false` turns it off.

Cloth self-contact (opt-in; STE-3691)
- `world.setSelfContact(set, { thickness, triangles? })` and `addCloth({ selfContact: 'triangles', selfThickness })`:
  a cloth's vertices keep a thickness from its own triangles and from those of every other set in self-contact, and
  every edge keeps it from every edge it shares no particle with (vertex–triangle rows #433, edge–edge rows #434).
  - Three 31 × 31 sheets settling on a sphere: 363 edges through triangles at 2 s with vertex–triangle rows alone,
    against 4,595 without (docs/FINDINGS.md 2026-12-08, "Vertex–triangle self-contact (S1)").
  - A wrung sheet (the twist scene built by `scripts/self-contact-measure.ts`, τ 4 mm): no crossing to 6 s and 48 to
    121 at 18 s, against 3,946 with vertex–triangle rows alone (docs/FINDINGS.md 2026-12-09, "Edge–edge
    self-contact (S2)").
  - **Caveat: fold crossings remain.** Three stacked sheets folding over a sphere still cross at the fold: 184 to 214
    at 2 s (326 without edge–edge rows), most of them two edges through each other. Later rounds (#437, #440–#442,
    #444, all 2026-12-09) found that most remaining crossings go through a vertex–triangle row the vertex held; no
    option tried met the aim of 30 crossings at 2 s.
  - **Caveat.** Edge–edge runs can diverge when colour clashes remain. See Fixed.
  - Cost on a flat cloth with nothing to hold: the edge hash adds 4.5 ms a step over vertex–triangle rows on a 10K
    hanging cloth and 6.0 ms on a 100K one (docs/FINDINGS.md 2026-12-09, S2).
  - Not with `sleep`, islands, fixed storage, vertex spheres on the same set, or CCD (`World.ccd`, `ccdMinSpeed`):
    mesh contact and a CCD contact shared a key bit, so mesh contact is refused with CCD; `readContactList` now shows
    a mesh contact's bit 30, as documented. Off, every module, buffer and pinned fingerprint is unchanged.
  - Solver level: `GpuSolver3D.setMeshContact({ edges: 'hash' | 'off', candidatesPerEdge })`,
    `readMeshContactCounters()` (with `edgeListed`), and the CPU reference's `Solver.selfContact` and
    `SelfContact.edges`; the GPU matches the reference within 2.7e-8 m (vertex–triangle) and 2.6e-7 m (edge–edge)
    over two steps.
- `GpuSolver3D.setMeshContact({ pad: 'directional' })` (`three-avbd/advanced`, experimental; default `'relative'`
  unchanged; #437): candidate tests also pad by each particle's own travel towards the other side. The 3-layer fold
  crosses at 52 points at 2 s instead of 192, short of the aim of 30; +1.1 ms a step on the 10K hanging cloth
  (docs/FINDINGS.md 2026-12-09, "A pad for when one side stops dead").

Contacts and friction (all opt-in; defaults and shaders unchanged when off)
- `World.create({ releaseSlidingAnchors: true })` (and the CPU reference's `Solver.releaseSlidingAnchors`; #351, #354):
  a contact whose friction was at its limit takes fresh anchors at the next step, so a box pushed from rest, or up a
  slope, no longer creeps back after it stops (at most 0.22 mm, against up to 353 mm). Covers meshes, heightfields and
  compounds; not SDF contacts (#355). A contact held within 0.1% of its friction limit counts as sliding (STE-3764).
- `World.create({ frictionPenaltyReset: true })` (#347, STE-3763): a cone-clamped contact drops its tangential
  stiffness to the floor, so a slide from rest stops at 0.954× Coulomb's distance at 10 iterations (against 1.254×). It
  throws bricks out of walls and rings hit by a ball (docs/FINDINGS.md 2026-12-06, "Why `frictionPenaltyReset`
  throws"); prefer the next option.
- `World.create({ frictionPenaltyCap: true })` (#410, STE-3763): a clamped contact is made no stiffer than μ × its
  normal stiffness. A settled slide stops at 0.962× Coulomb's distance against 1.254×, a rider stays within 3.6 mm of
  its platform against 86 mm, and no body is lost in 5 of 5 runs of Brick Walls 27k and Brick Ring 110k. Not together
  with `frictionPenaltyReset`; GPU only.
- `World.create({ sharedFrictionPenalty: true })` (STE-3787): friction pulls straight against a slide at every heading. A
  box at 50 m/s ends 0.00° off its line against 8.64°. GPU only.
- `World.create({ startAtRestHeldUp: true })` (STE-4395): the rest start applies only to bodies their contacts hold up.
  Touching boxes that lose their support fall freely at 240 Hz and in weak gravity instead of hanging in the air, a bent
  arm on joints falls in 1.05 s against 2.85 s, and a stiff soft beam sags as far as it should. Tall walls still stand.
  `'loose'` asks it only of bodies held by contacts alone, so chains, ropes and cloth still come to rest. GPU only.
- `World.create({ stickByForce: true })` and, with it, `stickSlipLimit` (metres) (#372, #386; reference #370,
  STE-3767): a contact stays stuck while its friction force is under 0.99 of its limit, however far it moved in the
  step, so tipped tables on a heightfield stop creeping. Not a default candidate as is: it throws bodies as they land
  (docs/FINDINGS.md 2026-12-06, "`stickByForce` as a default").
- `stepStartArms` (#345 CPU reference `Solver.stepStartArms`; #348 GPU and `WorldOptions.stepStartArms`): every
  contact row's lever arms at the step-start rotation, so a body landing on an edge or corner keeps the rigid
  no-bounce answer (a box at 8 m/s and 1/30 s keeps 0.715 of its energy against 0.330). Known limit: one contact
  pair's force in the Static Friction agreement scene misses the agreement bound slightly (STE-3762).
- `World.create({ solidHeightfields: 'columns' })` (#303, #313, STE-3747): a box's, hull's, capsule's or sphere's
  points under a heightfield triangle that made no contact take its face, and the heightfield's box reaches up to 2 m
  below its lowest sample, so a buried body is pushed back up. Four pours of 10,000 without CCD lose 0 where the
  default loses 4, at about 8.5% a step; depth bounds on landing are missed (docs/FINDINGS.md 2026-12-05, "Heightfield
  columns, acceptance").

Continuous collision (opt-in, beside `ccd`)
- `ccdDynamic` (#407, STE-3760): two dynamic bodies closing faster than the `ccd` speed also get a speculative contact
  (boxes, spheres, capsules, hulls; not hull against hull, compounds, meshes or particles). A brick at 2–30 m/s stops
  at 10–14 mm where it was first seen up to 472 mm deep. Its cost is not measured (docs/FINDINGS.md 2026-12-06,
  "`ccdDynamic` (opt-in beside `ccd`)").
- `ccdInertOpenRows` (#418, STE-3760): an open speculative row without force adds no stiffness, so a heavy body landing
  fast on a light one no longer leaves bouncing (1.55 m/s at 30 m/s, against 5.38 with `ccd` alone and 1.70 without;
  docs/FINDINGS.md 2026-12-08).
- `ccdCapsuleTouchingFirst` (#397, STE-3760): a capsule's touching contact point is not displaced by an open one. 4,096
  capsules poured on terrain rest 1.6–1.8 cm deep at the 99th percentile against 2.0–2.2 cm with `ccd` alone. Why the
  rule works is not isolated.

Joints (opt-in)
- `joints.holdYield` (#314, STE-3753): a plastic fixed joint that has yielded in a step keeps its torque at the yield
  for the rest of that step, so a large torque arm no longer gains energy under sustained overload.
- `joints.hardening: h` (#320, STE-3664): a plastic joint's yield grows with its bend, `yieldTorque · (1 + h · bend)`.
- `joints.alignHinges` (#295, STE-3745): a hinge flipped at a hard landing is turned back instead of held flipped.
  0 flips and 0 guard breaks on the ragdoll stairs over 24 runs; the stairs' settle bound is missed about as often as
  without it (docs/FINDINGS.md 2026-12-04, "Aligned hinges").

Performance options (opt-in)
- `gridLevels: 'median'` (#325, STE-3757): the broadphase's fine level from the median moving radius. Same pairs,
  contacts and bodies; a collapsing building's collision takes 0.50× the default's GPU time and the step 0.82× on the
  M4 Max (docs/FINDINGS.md 2026-12-05, "Grid levels from the median moving radius"), and 0.55× and 0.85× on an M1 Pro
  measured by a sibling project (2026-12-05, "The M1 Pro's first figures for `gridLevels`").
- `rotatingCompaction` (#297, STE-3748): colour compaction with a priority re-hashed each step, so a resting scene drops
  to about the colours a fresh colouring finds (a 34k jointed drop at rest: 30 colours to 10, its steps 0.73 of the
  time, GPU shared; docs/FINDINGS.md 2026-12-04, "Colour compaction with a re-hashed priority").

Drawing, save and solver API
- `World.create({ interpolate: true })` and `world.alpha` (#323, STE-3757): `BodyMesh` draws each body between its
  step-start pose and its pose now, for a World stepped below the display rate. Up to one step of display latency;
  rigid bodies only. `three-avbd/advanced` exports `B_INITIAL_POS` and `B_INITIAL_ROT` with the step-start pose's
  contract in docs/API.md "The step-start pose".
- `GpuSolver3D.patchBody(..., writeStart = true)` and an options form `{ mass, freshContacts, writeStart }` (#326,
  #329). With `interpolate`, a `moveTo` platform's arrival keeps the step-start pose; physics unchanged bit for bit.
- `World.save` keeps a wake or `allowSleep` change queued for the next step, which it refused before (#339,
  STE-3759). A build before this one restores such a snapshot without the queue, silently.
- `three-avbd/advanced` exports `sail(body)` and `SHAPE_SAIL` (#298, STE-3750).
- `three-avbd/cook`, a new entry point (#393, STE-3770): `cookCollider(mesh, { level })` makes a box, sphere, capsule
  or convex hull collider from a triangle mesh, with the mesh's mass and moments, an error report, `addCollider`,
  `poolTemplate`, `colliderPreview` and a `name.collider.json` sidecar (`colliderSidecar`, `readColliderSidecar`). One
  convex shape per mesh; the body sits at the collider's centre (the report gives the shift). No new dependency, no
  solver or shader change.
- `convexHull(points, maxVertices)`: an optional vertex budget from 4 to 32 (default 32, unchanged output) (#393).

Examples included in the source repository
- The gallery's library examples import `three-avbd` and its subpaths by name, so consumers can use those imports
  with the installed package. Copy any local helpers and assets the example depends on (#430, STE-3288). In this repository the names resolve to `src/lib` (Vite alias,
  `tsconfig.json` `paths`, and `--import ./scripts/use-source.ts` for Node, which `pnpm test` and `pnpm test:gpu`
  pass). A Node script that imports an example's scene file needs that flag too.
- `examples/scene-file.html`: load a scene spec as JSON with `World.load`, edit or paste it, open your own and save
  the running World with `world.describe()`; two samples in `examples/scenes/` (#430). The samples load and step on
  headless Dawn.
- NeDO scenes, after NeDO's examples (github.com/zhojyu/nedo): sheets on a spinning sphere (#396), banded beams
  (#399), the squishy ball (#406) and the twisting cloth (#411). NeDO-Web-Sim's benchmark scenes, built from their mesh
  generators: the 6,000-tet squishy ball and the 10K hanging cloth (`examples/nedo-web-sim.html`; #413, #416, #422),
  with a side-by-side harness `scripts/nedo-bench.ts` (#423).
- `examples/jelly-pour.html` (#319, #381), `examples/rope-field.html` (#398, #409), `examples/cooked-props.html`
  (#393); the cloth pile page gains a 60 Hz rate and a self-collision toggle (#288).
- `examples/self-contact.html`, "Triangle self-contact" (STE-3288): stacks of three cloth sheets fold over turning
  spheres, 1 to 4 stacks, with cloth self-contact off, on (`addCloth({ selfContact: 'triangles' })`), or on with the
  `'directional'` pad (`world.solver.meshPad`), at 120 Hz or the measured 300 Hz. Once a second it counts the first
  stack's edges through triangles. The page states the known limits: folds still cross, and clashes can break repeatability
  with `clashFallback: 'parallel'`. `scripts/self-contact-page.ts` steps it as the page does (M4 Max only). No library
  change.

### Fixed

- **Adding bodies while a simulation runs no longer compiles shaders** (STE-3003). With adaptive storage, each
  `GpuSolver3D.addBodies` call and each change of the particle count compiled the same two prefix-scan pipelines again.
  They are now made once per device and shared by its solvers.
- **Boxes and hulls beside a mesh wall** (STE-4416). A box dropped down the side of a mesh wall could be pushed into the
  floor by the wall's underside and then pop out, in 8 of 72 drops. It now lands and stays.
- **Position motors, pull thresholds and `ccdInertOpenRows` in a World with sensors.** Making any body a sensor
  compiles a second set of solve kernels, which left all three out: a hinge held by a position motor let go of its load
  (an arm set to 0.4 rad hung at -1.1), and a joint with both `breakTorque` and a pull `breakForce` no longer broke on
  its pull. Worlds without a sensor were not affected.
- **Sphere impacts** (STE-3732). A fast sphere stopped by a box or mesh wall no longer
  carries the stopping impulse into the next step with CCD enabled.
- **Flag on a jointed pole** (STE-3771). The example now uses 240 Hz to prevent a growing
  swing in the tested starts. It does twice as many steps per second as before.
- **Gallery** (STE-3785). Search from Compare can reach other topics. Hidden highlights
  no longer load at startup in All demos or Compare.

- **Wall Smash** (#478, STE-3768). Parallel mode now orders conflicting rigid groups of up to
  256 bodies. The 2k fixture lost a brick through the floor in one of 80 trials before this
  change and none of 80 after it. [Trial conditions](docs/FINDINGS.md#2026-12-12--wall-smash-2k-order-small-clashing-rigid-colours-ste-3768).
- **Particle setup** (#454). Computing default distance rests and attachment offsets now reads
  just the required particle positions instead of copying the whole set for each endpoint.
  Row values and order are unchanged.
- **Edge–edge self-contact runs repeat bit for bit when the colouring leaves no clash** (#438, STE-3691): two of a
  particle's edge–edge rows tied in the adjacency sort, so the solve summed them in atomic order; the mesh sort key
  now names all four particles. No cost, and no change to vertex–triangle-only or no-self-contact runs. **Caveat**
  (#445, docs/FINDINGS.md 2026-12-09, "Edge–edge self-contact runs that do not repeat"): edge–edge rows need 17–19
  colours against a cap of 16, and under the default `clashFallback: 'parallel'` runs still differ (3 of 3
  `'directional'`, 1 of 3 `'relative'`). With `clashFallback: 'serial'`, 5 of 5 runs were equal on both pads. Runs
  that must repeat pass `clashFallback: 'serial'`.
- `World.save` writes the contact events section in one form (#389, STE-3772). Two runs could save sections that
  differed when two events fell in one step or by records already read (seen with `ccd` and sleep). No format change.
- `World.save` writes the contact pair sets (`contactSets`, `contactHeld`, `contactPending`) in one form (#392,
  STE-3772). Two pairs that hash to one slot were stored in either order by thread timing. No format change; the
  simulation, events and shaders are unchanged.

Also in 0.4.0-rc.1 but missing from its notes
- Fixed joints: `breakBend` (radians; a joint that has yielded tears once bent this far) and `breakOnPull` (with it,
  `breakForce` is the pull in newtons that breaks the joint). Together with `yieldTorque` these are independent of body
  size (STE-3664, noted in #301).

### Docs

- docs/COMPARISON.md §3: the Rapier comparison rerun on `main` (2026-12-08, Rapier 0.21.0 on one CPU thread, M4 Max;
  #439), with its GPU-load caveat. Section 2 re-checked against the 0.4.0-rc.1 source (#428).
- docs/FINDINGS.md: the NeDO-Web-Sim side-by-side (2026-12-08, #423) and the measurement entries behind every option
  above.
- docs/USER_GUIDE.md: "Make your own scene file" (#430).
- Design notes: cloth self-contact (docs/SELF_CONTACT_DESIGN.md, #424), mesh ingest (docs/MESH_INGEST_DESIGN.md,
  #380), materials (docs/MATERIALS_DESIGN.md, #426, #429), soft bodies (#292), rods and hair (#394), and Brick Ring
  110k's worst step (#408).
- [0.5.0-rc.1 candidate notes](docs/RELEASE_0.5.0.md) cover the new APIs, measurements and known limits.

## 0.4.0-rc.1 (2026-12-04, pre-release)

This pre-release adds capsules, compounds, static meshes, heightfields, particles and cloth, hinges and joint limits, island sleeping, save/restore, scene loading and opt-in continuous collision to the 0.3.0 rigid-body solver. Several defaults changed, so a 0.3.0 scene can give different results without code changes; read "Changed defaults" and "Breaking changes" before upgrading. It is built from `main`, about 300 commits after 0.3.0. `latest` stays at 0.3.0 until 0.4.0 is released.

Install with `npm install three-avbd@next`. WebGPU is required. Peer dependency: `three >=0.186.0` (unchanged; developed against 0.187.0).

### Added

Shapes and colliders
- `world.addCapsule({ radius, halfLength })`: capsule bodies (STE-3340).
- `world.addCompound({ parts })`: compound bodies with box, sphere, capsule and hull parts (STE-3341, STE-3343).
- `world.addStaticMesh(geometry, options)`: triangle-mesh colliders, cooked once (`body.cook`). They move as fixed bodies with `moveTo` (STE-3343).
- `world.addHeightfield({ heights, rows, columns, size })`: heightfields with optional `holes` and `precision: 'u16' | 'f32'` (STE-3343).
- Boxes, hulls, capsules, spheres, compounds and particles collide with static meshes and heightfields (STE-3343).
- Body options `sensor`, `gravityScale`, `damping`, `massProperties` and `enabled`, with `body.setSensor`, `setGravityScale`, `setDamping` and `setCollisionGroups` (STE-3328, STE-3330).
- `deviceCapabilities(device)`, `world.capabilities` and `requireHulls: true` to refuse a device that cannot collide hulls natively (#51).

Particles and cloth
- `maxParticles` and `world.addParticles(options)` returning a `ParticleSet`, with `pin` and `unpin` (STE-3654).
- `world.addDistanceConstraints`, `world.addBending`, `world.addAero` and the `world.wind` setter (STE-3653, STE-3654).
- `world.addCloth(geometry, options)` returning a `Cloth`, drawn with `ClothMesh`; particles are drawn with `ParticleMesh` (STE-3653).
- `addCloth` options: `stretch`, `strainLimit`, `bend`, `bending`, `damping`, `aero`, `selfCollision`, `tethers`, `thickness`, `paint`, `pins`, `skin` (STE-3653).
- `world.setSelfCollision(set, on)`, `excludeWhileHeld` and `isSelfColliding` for per-set self-collision (STE-3737).
- `maxTargets`, `world.addTarget(pose)`, `world.addTargets(count, poses)` and `world.attach(set, index, to, options)` for kinematic targets, pins and attachments (STE-3655).
- `world.bindSkeleton(options)` returning a `SkeletonBinding` that drives targets and skinned pins from a Three.js skeleton (STE-3655).
- `Target.drive(body)` moves a fixed body with a target (STE-3655).

Joints
- `addJoint` type `'hinge'` with `axisA`, `axisB`, `limits` and `motor` (STE-3336).
- Hinge motors: `{ type: 'velocity', speed, maxTorque }` and `{ type: 'position', targetAngle, maxTorque, stiffness?, damping? }`; `joint.setMotor`, `joint.angle`, `joint.atLimit`, `joint.motorTorque` (STE-3336, STE-3338).
- `swingTwist` limits on ball joints, with `joint.swing` and `joint.twist` (STE-3697).
- `breakTorque` and `yieldTorque` thresholds in N·m (STE-3338).
- `world.addWorldJoint(body, { anchorWorld, anchorBody?, policy? })` returning a `WorldJoint`, with `setWorldAnchor` (STE-3335).

Control, sleep and state
- `body.id`: a lifetime ID that is never reused in its World (#49).
- `body.setEnabled`, `body.reset`, `world.flushCommands()` and `world.bodyStats` (426762a).
- `sleep: true | SleepParams`: island sleeping, with `body.sleeping`, `body.wake()`, `body.allowSleep`, `world.readSleep()` and `world.sleepStats` (STE-3332).
- `world.save()`, `world.restore(snapshot)`, `World.encodeSnapshot` and `World.decodeSnapshot`; errors are `World.SnapshotError` (STE-3347).
- `world.droppedTime`: seconds discarded by `update` at its catch-up clamp (STE-3328).
- `world.contactStorage`, `world.readContactStorage()`, `world.droppedContactEvents` and `world.contactSetOverflows` (STE-3695, #49).
- `storage: { growth: 'fixed', ... }`, `world.storageInfo`, `StorageLimitError`, `StorageCapacityError` and `STORAGE_FLOORS` (dbc8617).

Scene description and loading
- `World.load(spec, options)`: builds a World from a scene spec (STE-3346).
- `world.describe(options)`: writes a World back to a scene spec; errors are `World.DescribeError` (STE-3346).
- `validateSceneSpec`, `sceneSpecToJSON`, `sceneSpecFromJSON`, `sceneHash`, `sceneSpecVersion` and the `SCENE_SPEC_VERSION*` constants (STE-3346).
- Scene spec version 4: compounds, meshes and heightfields by asset id and content hash (`sceneAssetHash`, `SceneAssetError`), sensors, world joints, cloth elements, body groups, gravity as a vector (STE-3733).

Continuous collision
- `ccd: true | { minSpeed }` and the `world.ccd` setter: speculative contacts for fast dynamic bodies against fixed boxes, spheres, capsules, hulls, static meshes, heightfields and fixed compounds (STE-3343).
- `particleCcd` and `particleContactDistance` for particles (STE-3655, STE-3728).
- Contact events report a speculative contact once its gap has closed (STE-3343).

Entry points
- `three-avbd/sdf`: fields (`AnalyticField`, `VoxelField`), baking (`bakeVoxelSdf`, `bakeVoxelSdfAsync`, `bakeVoxelSdfInWorker`, `installSdfWorker`), `finalizeSdf`, `collisionParams`, `principalInertia`.
- `three-avbd/queries`: `StaticQueryScene`, `boxMesh` and `cookTriangleMesh`. CPU only; rays, overlaps and sphere and capsule sweeps against static triangle meshes (#50, #52, STE-3343).
- `three-avbd/pool`: `BodyPool.create(world, { capacity, template })`, `tryAcquire`, `release`, `stats`, `dispose`. It needs a fixed-storage World.

Other
- `world.querySnapshot(options)` returning a `QuerySnapshot` with `raycast`, `raycastAll`, `overlap`, `sweep` and `closestPoint` (STE-3344).
- `three-avbd/advanced` adds the buffer descriptor (`SOLVER_BUFFERS_3D`, record layouts, `BUFFER_DESCRIPTOR_VERSION`), hinge, swing-twist, distance and target record offsets, and `Particle`, `Hinge`, `SwingTwist`, `decodeHinge`, `decodeSwingTwist` (STE-3648).
- `convexHull` now finishes on degenerate input such as thin fracture pieces (#63).
- Demo gallery and example pages were added in the repository; they are not part of the package.

### Changed defaults (results differ from 0.3.0 without code changes)

These affect code written for 0.3.0:
- `stability.updateGuard` is on. A body whose update is not finite, or moves more than 1 km in one iteration, is put back. Opt out: `stability: { updateGuard: false }` (STE-3702).
- `hullVertexContacts` is on. Hull face contacts keep extra vertices, so irregular hulls rest differently. Opt out: `hullVertexContacts: false` (STE-3702).
- `contactOverflowGuard` is on, and is `'rewind'` on adaptive storage. A step that finds more contacts than storage holds is held and repeated after storage grows. Opt out: `contactOverflowGuard: 'hold'` for the non-rewinding guard, or `false` for no guard, as 0.3.0 had (STE-3695, STE-3729).
- `convexHull` builds in a different order. Vertex sets of normal inputs are kept; vertex and face order change. No opt-out (#63).
- `body.set` and `setFixed` write differently; see "Breaking changes".

These affect features that are new in this release:
- Heightfields are solid below the surface. Opt out: `solidHeightfields: false` (STE-3730).
- `positionPrecision` becomes `'compensated'` once a World has a bending or aero element. Opt out: `positionPrecision: 'f32'` (STE-3701).
- A World made with `sleep` uses `dispatch.directPrimal` (and `directDual`). Opt out: `dispatch: { directPrimal: false }` (STE-3332).
- A World made with `sleep` keeps its colour cap and sleeping bodies' colours through sleep. No opt-out option was found (STE-3738).
- `sleep: true` lets slow spinners (up to 0.5 rad/s) sleep. Opt out: pass your own `SleepParams` (STE-3332).

### Breaking changes and migration from 0.3.0

The behaviour changes below are taken from `docs/RELEASE_0.4.md`, which has longer migration notes. The export and option lists were compared against the 0.3.0 source.

Removed or renamed exports
- None found. Every 0.3.0 export of `three-avbd` and `three-avbd/advanced` is still exported under the same name.

Removed or renamed options
- None found. Every 0.3.0 field of `WorldOptions`, `BodyOptions`, `JointOptions`, `SpringOptions`, `RaycastOptions` and `ContactEvent` is still present.

Changed signatures
- `world.read()` resolves `{ step }` (`Promise<ReadResult>`) instead of `Promise<void>`. Code that only awaits it keeps working; a wrapper typed `Promise<void>` must change.
- `world.step()` takes an optional `StepOptions` argument. Existing calls are unaffected.

Changed behaviour of existing calls (from `docs/RELEASE_0.4.md`)
- `body.set(patch)` writes only the fields passed. In 0.3.0 it filled the rest from the last read. `set({ position })` now keeps the current GPU velocity; pass zero velocities, or use `body.reset(...)`, to stop the body.
- `body.setFixed()` keeps the current GPU pose instead of the last-read pose.
- `World.create` throws unless `maxBodies` is a positive safe integer. `dt`, `iterations` and `gravity` are validated there and in their setters.
- `addBox`, `addSphere` and `addHull` throw on non-finite or wrong-length vectors, a zero rotation, a nonpositive size or radius, a negative density or friction, or a mask that is not 32-bit.
- `world.update(seconds)` throws on a non-finite `seconds`. In 0.3.0 it stopped time.
- A body from another World, and any call after `world.destroy()`, throws.
- `BodyMesh.setColor` throws `BodyLifecycleError` for a removed body.
- A throwing `onContact` or `onBreak` listener no longer sets `world.error`; the error goes to `console.error`.
- Contact events are sorted by step, ends before begins.
- On a device below nine storage buffers per stage, hulls still collide as boxes but now warn once.

Peer dependency range
- None found. `three >=0.186.0` in both versions.

Snapshot and scene spec versions
- None found as a break. Both are new since 0.3.0.
- Scene specs are written at the lowest version that holds their content (1 to 4). This build reads versions 1, 2, 3 and 4 and refuses others by number.
- Snapshots are format version 2. A snapshot restores only into a World rebuilt with the same options and structure, including `ccd` on or off.

`three-avbd/advanced` (no stability promise in 0.x)
- No names removed. The body record's `initialPos.w` is now a flag word (`BODY_DIRTY`, `BODY_DISABLED`, `BODY_COLD`), and the params uniform carries `contactMargin`. Record strides are unchanged.

### Opt-in, experimental

Off by default and still being qualified. Names and behaviour may change.
- `ccd: true | { minSpeed }`: continuous collision for fast rigid bodies. Not covered: two dynamic bodies, hull against a fixed hull, large rotation within a step.
- `particleCcd: true`: speculative contacts for moving particle pairs and particle-rigid pairs. `particleCcd: 'particles'`: particle pairs only.
- `particleContactDistance`: speculative contacts between particles and fixed or kinematic bodies.
- `particleMarginFraction` and `particleIterations`: particle contact depth and a separate particle iteration count.
- `bodyFrameInertia`: principal moments applied about the body's own axes.
- `exactSpin`: angular velocity read back without the per-step spin decay.
- `gyroscopicMidpoint`: midpoint rule for the gyroscopic term. It needs `bodyFrameInertia`.
- `deepContacts`: `{ alpha, depth, speed }` recovery for deep contacts.
- `joints.initialPenalty`, `joints.limitFloor`, `joints.alpha`, `joints.loadPenalty`: joint tuning.
- `stability.trustRegion` and `stability.contactPenaltyMass`: contact-stability variants.
- `sleep`: island sleeping. Refused with fixed storage and with SDF collisions.
- `dispatch: { directPrimal, directDual, skipRigidPrimal }` and `storage.perBody`: dispatch and storage tuning.
- `addWorldJoint` with `policy: 'inertial-hard'`.
- SDF collisions (`three-avbd/sdf`, `world.enableSdfCollisions`, `updateSdfCollisions`, `disableSdfCollisions`): non-convex bodies from analytic or baked voxel fields. The API may change.

### Known issues

- STE-3745: a hinge limit can jump far past its angle when a ragdoll's own limbs press a joint into its limit.
- STE-3746 / STE-3743: with `ccd: true` at 60 Hz a fast box can tumble and pass a wall (120 Hz holds).
- STE-3747: thin compound parts can sink into a heightfield.
- STE-3732: spheres still rebound after a CCD impact.
- STE-3744: impacts rebound about 3% with no restitution set.
- Performance and behaviour were measured on an Apple M4 Max only, not on the M1 / GTX 1080 targets.
- No demo page has been checked in a browser by automation.

## 0.3.0 (2026-10-06)

See the git history up to 9b9c27b.
