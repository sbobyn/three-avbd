# Scene spec — design proposal, 2026-12-02, STE-3648

Status on 2026-12-08: **implemented.** `World.load(spec, options)` and `world.describe()` shipped
in 0.4.0-rc.1 with scene spec version 4 ([CHANGELOG](../CHANGELOG.md), "Scene description and
loading"; `src/lib/world.ts`). The proposal below is kept as written on 2026-12-02; the progress
log and the version sections record what was built.

Status on 2026-12-02: **direction and the four decisions below approved by Steven on 2026-12-02; not yet
implemented.** Source inspected: `main`
at `8002b4b`. It is milestone 3 of the [target architecture](API.md#target-architecture--2026-12-01-ste-3648-plan-not-yet-implemented).

## What exists today

| Registry | Scene shape | Where |
|---|---|---|
| 2D reference and 2D bench | `{ name, build(solver) }`: code that mutates a CPU reference `Solver` | `src/avbd2d/ref/scenes.ts`, `src/avbd2d/bench-scenes.ts` |
| 3D reference and 3D showcase | `Scene3D`: `build(solver, options)` plus camera, solver settings, emitter, capacity and picture | `src/avbd3d/ref/scenes.ts`, `src/avbd3d/bench-scenes.ts` |
| Comparison cases | `Scene`: plain data, hashed; boxes and spheres only, z up | `src/comparison/scenes.ts` |
| Released SDF scenes | Captures loaded from assets | `src/sdf-released/scenes.ts` |
| SDF examples and library examples | Direct `World` calls | `examples/*.ts`, `sdf.html`, `sdf-gears.html` |

The scene format in practice is **the CPU reference `Solver` object**. `GpuSolver3D` is
constructed from one, the public `World` is built on the reference classes, and every showcase
scene is code that mutates one. Only the comparison cases are data, and they cover two shapes.

## Proposal

Two layers, kept separate.

**`SceneSpec`: what is simulated. Plain data, versioned, hashed.**

- Header: `version`, `dimension` (`'2d'` or `'3d'`), `name`, `seed`, `up`, `gravity`.
- Bodies: shape (box, sphere, hull with its vertices, SDF by asset id and bake settings; 2D
  box), size, pose, velocities, mass and inertia stated explicitly, friction, collision group,
  fixed or dynamic.
- Constraints: joint, spring, motor (2D), ignore-collision, with break and plasticity settings
  and world anchors.
- Spawns: bodies added while running, as a list of `{ step, first, count }` over the body list.
  Today's emitters are already a function of the step number alone, so they expand to this.
- Large scenes hold bodies as typed arrays in memory, and the hash runs over canonical bytes,
  not `JSON.stringify` (the current comparison hash would be slow at 100k bodies).

**`SceneDef`: how a scene is authored and shown. Code, not hashed.**

- `name`, `options` with defaults, and `build(options)` returning a `SceneSpec`.
- Presentation: camera, colours, labels, picture and decor. These never affect the simulation.
- Suggested solver settings and capacity, as defaults a trial may override.

Solver settings are not part of the spec. A harness trial is spec + backend + settings + metric,
so the same spec hash can appear under different settings and engines.

**Loaders, one per consumer:** `toReference(spec)` (CPU oracle), `toGpu(spec)` (core),
`toWorld(spec)` (bindings), and `toRapier(spec)` (harness adapter, dev-only).

## Migration without rewriting scenes

1. Add `specFromSolver(solver)`: snapshot a built reference `Solver` into a `SceneSpec`.
   Every existing builder is wrapped unchanged, and `src/avbd2d/ref/` stays a faithful port.
2. Add `toReference(spec)` and test the round trip: build, snapshot, reload, and require the
   same single-step result as the original to round-off. The 2D oracle fixtures are untouched.
3. Move the comparison cases onto the spec (their type is nearly a subset already).
4. Point the playground, bench and comparison registries at one list of `SceneDef`s.
5. Later, with the solver split: the core accepts a `SceneSpec` directly, so the GPU path no
   longer needs a CPU reference object to start.

Steps 1 to 4 are behaviour-neutral and each is its own PR with the full gate.

### Progress

- 2026-12-02: steps 1 and 2 done for 3D. Types, hash, validation and JSON are in
  [`src/scene/spec.ts`](../src/scene/spec.ts); the snapshot and loader are in
  [`src/scene/reference3d.ts`](../src/scene/reference3d.ts). `tests/scene-spec.test.ts` rebuilds
  every 3D reference scene from its snapshot through JSON and requires bit-identical state after
  20 steps. Not yet covered: spawns, SDF bodies (a solver with a custom collision backend is
  refused), and typed-array storage for very large scenes (bodies are plain objects for now).
- 2026-12-02: steps 1 and 2 done for 2D in [`src/scene/reference2d.ts`](../src/scene/reference2d.ts),
  with the same test over every 2D oracle scene and the two smallest scale tests;
  `src/avbd2d/ref/` is unchanged. Not covered: the two largest 2D scale tests, which build
  straight into the SoA solver and have no reference `Solver` to snapshot.

## Decisions (approved 2026-12-02)

| Decision | Approved answer |
|---|---|
| Wrap existing builders by snapshot, or rewrite them to emit data | **Snapshot first.** Roughly 60 builders keep working; rewrite only the ones a showcase needs |
| Should a spec be saveable and loadable as a JSON file | **Yes, versioned.** It is what lets a result be re-run later and lets a game ship authored scenes |
| Public `world.load(spec)` | **Later.** Prove it in the harness and demos first, then add it as its own entry point |
| SDF scenes in the spec | **Yes, by asset id plus bake settings**, so the hash covers them without embedding grids |

## Not decided here

The exact field names, the 2D and 3D record differences, and how visuals key onto bodies
(by index today). Those are settled in the first implementation PR against real scenes.
- 2026-12-02: step 3, first part. `specFromScene` and `specHash` in
  [`src/comparison/scenes.ts`](../src/comparison/scenes.ts) convert a comparison case to a spec.
  New comparison reports record `specHash` beside `hash` in each scene manifest. The old `hash`
  is unchanged and remains what results, qualification rows and dated records are pinned to
  (Steven, 2026-12-02). The engines still build from the comparison `Scene`; they move to the
  spec with the backend contract.
- 2026-12-02: step 4, first part. [`src/harness/scenes.ts`](../src/harness/scenes.ts) is one list
  of every scene in the playground, bench and comparison registries, each with a stable id and a
  `spec()` that returns its scene spec. It adapts the registries; it does not replace them yet.
  The playground still builds from its own list because its visuals (colours, ropes, cloth,
  labels) are attached to reference objects, not body indices; that has to change before the
  playground can load a spec. Scenes that emit bodies are marked `partial: 'spawns'`.
- 2026-12-02: spawns (3D). A spec's optional `spawns` lists `{ step, first, count }` over the body
  list; `specFromSolver3D` records them from an emitter and `spawnInto3D` replays them. A test
  replays an emitter against the original for 30 steps with bit-identical state. The scene list
  no longer marks emitting scenes as partial. Emitters that add constraints are refused.
- 2026-12-02: SDF scenes (3D CPU reference). A spec's optional `sdf` holds the fields and the
  collision settings that differ from the defaults; a body names its field by index. Analytic
  fields are stored as their parameters. Mesh fields are stored as an asset id plus bake
  settings, never the grid; the caller supplies a loader. `toSdfReference3D` builds the solver
  and its SDF adapter. A test reloads a scene of analytic fields through JSON and requires
  bit-identical state after 40 steps. Not covered: a per-body field scale or rotation (the
  public `World` binding has them; the CPU adapter does not), spawns in an SDF scene, and
  loading a spec into the GPU `World`.
- 2026-12-02: looks keyed by body index. [`src/avbd3d/looks.ts`](../src/avbd3d/looks.ts) snapshots
  a built scene's visuals, cloths, ropes, labels and cuttable joints as plain data
  (`looksFromSolver`) and re-applies them to a solver built from the spec (`applyLooks`). A test
  rebuilds every 3D playground scene up to 2k bodies from spec plus looks and requires identical
  tags. The playground can therefore load a scene from data. It does not yet: its registry still
  runs the builders, because loading through a spec adds a snapshot pass at startup that has not
  been measured on the large scenes.
- 2026-12-03: the 3D playground loads every scene from its spec and looks, made in one build
  (`sceneData3D` in `src/avbd3d/sim.ts`), on both solvers; the GPU sim replays the spec's spawns.
  Startup numbers and tests are in the [backend contract](BACKEND_CONTRACT.md#progress).
- 2026-12-03: version 2 (STE-3654, D1-2 of the [deformables design](DEFORMABLES_DESIGN.md#8-scene-spec-v2)).
  A 3D spec may hold particles, elements, materials and targets; see below. `toReference3D`
  builds them and `specFromSolver3D` records them. The GPU and Rapier backends refuse such a spec;
  there is no `World` loader yet. Tests: `tests/scene-spec-v2.test.ts`.
- 2026-12-03 (D1-4): the GPU backend (`avbd-gpu-3d`) runs version 2 specs with particles,
  distance elements and attachments; it still refuses `materials` and `targets`. Rapier refuses
  version 2 as before. See the [backend contract](BACKEND_CONTRACT.md#progress).
- 2026-12-04 (STE-3346, slice 1): the public entry point is `World.load(spec, options)` (the
  "Later" of the decision on `world.load` above, approved by the lead on 2026-12-04), exported with this
  file's API from the package root. It refuses, before any World is made, what the World loader
  refuses, a 2D spec and the World options a spec sets. See [API](API.md#loading-a-scene-worldload-l1-slice-1-2026-12-04-ste-3346).
- 2026-12-04 (STE-3346, slice 2): `world.describe()` writes a World back as a spec (the lowest version that
  holds it) and refuses, listing every one, what a spec cannot hold; describe → `World.load` → describe gives
  the same document. What a version 4 should take first is ranked in [FINDINGS](FINDINGS.md) (2026-12-04,
  STE-3346). See [API](API.md#describing-a-world-worlddescribe-l1-slice-2-2026-12-04-ste-3346).
- 2026-12-04 (STE-3733, slice 1): version 4, below: a body's collision groups, gravity scale, damping and
  `allowSleep: false`; a joint's torque thresholds and swing-twist limits; hinge position motors. Gravity in
  any direction (item 1 of the ranked list) is not in it yet: the up axis appears beyond the gravity vector,
  and that decision is the lead's (FINDINGS, 2026-12-04, STE-3733).
- 2026-12-04 (STE-3733, gravity): version 4 takes gravity in any direction as a vector in world axes,
  approved by the lead: `up` stays `'z'`, writers write the number whenever gravity is `[0, 0, g]`, and the
  loaders whose gravity is a number along z refuse a vector off z by name. The default World (−y) describes.
- 2026-12-03 (D1-6): the GPU backend runs `targets` too, as kinematic targets at their spec
  poses (`GpuSolverOptions.maxTargets`), each element with a `target` linked to it, so its anchor
  is written on the GPU each step. It still refuses `materials`. A spec's targets stay static: the
  spec has no per-frame poses. See the [backend contract](BACKEND_CONTRACT.md#progress).
- 2026-12-08 (STE-3288): a page loads a scene file through the public API, `examples/scene-file.html`
  (`World.load` from JSON, `world.describe()` to save), with two samples in `examples/scenes/`; see the
  [user guide](USER_GUIDE.md#make-your-own-scene-file). **The playground's 31 scenes** (`allScenes3D`,
  `src/avbd3d/sim.ts`) are still not remixable with the public API. They are `build(solver, options)`
  code over the CPU reference `Solver`, snapshotted to a spec plus looks (`sceneData3D`), and run by
  `GpuSolver3D` (`src/app3d/main.ts`), not `World`. Not done this week (estimates are planning judgment):
  1. *Export the specs as scene files* (S): `sceneSpecToJSON(sceneData3D(name).spec)` per scene, with a
     test that `World.load` accepts each. Unmeasured: how many it accepts. It refuses `spawns` (the
     emitting scenes, `src/scene/world3d.ts:240`), SDF fields and materials by name, and scenes up to 110k
     bodies make files of tens of MB.
  2. *Looks* (S–M): colours, rope and cloth drawing and labels are keyed by body index
     (`src/avbd3d/looks.ts`); a page would apply them through `BodyMesh.setColor` and its own meshes.
  3. *A World-driven playground* (M–L): picking, dragging and shooting (`src/interaction/interaction3d.ts`),
     camera views, the per-scene options (Custom's counts) and the CPU/GPU switch run against the solver
     objects, not `World`; each would need a `World` path and its own test.
  4. *Builders over `World`* (L): rewriting the 31 builders to call the public API, so each is a short
     copyable file like the library examples, with a per-scene check against today's spec.

## Version 2: particles, elements, materials, targets (2026-12-03)

Types are in [`src/scene/spec.ts`](../src/scene/spec.ts); all four fields are optional and 3D only.

| Field | Holds |
|---|---|
| `particles` | `{ position, velocity, mass, radius, friction }`. Mass 0 pins it. A particle has 3 DOF and never rotates |
| `elements` | `distance` or `attachment`, each `{ blocks: [a or null, b], target?, anchors?, stiffness }`; a distance element also has `rest?` |
| `materials` | `{ name, params }`, named numbers for the energy elements of later phases. Nothing reads them yet |
| `targets` | `{ name, position, rotation }`: a kinematic target's starting pose |

- A block is `{ body: i }` (a starting body) or `{ particle: i }`. `blocks[0]` null is the
  world, with `anchors[0]` a world point, or, when `target` is set, that target, with
  `anchors[0]` in its frame. Anchors are body-local and must be 0 on a particle; absent, both are 0.
- `stiffness` null is hard (a multiplier λ). A number is ramped: the penalty grows up to it
  (paper Eq. 16). 0 is off. A distance element's omitted `rest` is the distance at the start.
- A **distance** element holds the distance between its anchors (`DistanceConstraint`). It may
  join any two blocks, rigid or particle.
- An **attachment** pins its anchors together, as a ball joint with no angle lock (`Joint`). It must
  touch a particle or a target; between rigid bodies, or a rigid body and the world, use a joint
  constraint. In this version a target is a fixed pose: the loader puts the attachment at the
  target's pose applied to `anchors[0]`. Targets that move each frame are the GPU targets buffer
  (D1-6, `GpuSolver3D.writeTargets`), outside the spec.
- **A particle hung from a rigid body like a rope is a distance element, not a ball joint.** A
  joint anchor off a particle holds a fixed world offset, because the particle never rotates; so
  an attachment's anchor on a particle must be 0, and `specFromSolver3D` refuses a joint with
  one.
- `constraints` keep their rigid-only meaning. Element types named for later phases (`triangle`,
  `bending`, `strainLimit`, `tet`, `rod`, `muscle`) are rejected as not supported yet.
- The reference solver holds particles after every starting body and creates elements after
  every constraint. A snapshot of a solver built in another order is refused, since it would
  load as a scene that steps differently. Not supported yet: particles together with spawns, and
  particles in an SDF scene. The CPU reference and GPU backends report particles after the bodies.

**Version and hash rule.** `version` is hashed, so raising it for every spec would change every
existing scene's hash. A writer gives version 2 only to a 3D spec with a non-empty `particles`,
`elements`, `materials` or `targets` (`sceneSpecVersion`), and otherwise writes version 1 with
the four fields absent. The validator reads both. It rejects any of the four fields under version
1, an empty one under version 2, and version 2 with none of them. So every existing scene keeps
its bytes and hash (`tests/scene-spec-v2.test.ts` pins 57 of them as they were on `main` at
`f029fc3`), and an older build reading a version 2 spec fails with the version message.

**Large meshes.** Particles and elements are plain objects and arrays, hashed by the existing
`sceneHash`, so a version 2 spec hashes the same through JSON. Typed-array storage with a hash
over canonical bytes (planned above for very large scenes) is not introduced; it is still to do
when a scene's size needs it.

## Version 3: skeleton coupling (2026-12-03, STE-3655, D2-7)

Types in [`src/scene/spec.ts`](../src/scene/spec.ts); 3D only; everything is optional and read by
version 3 documents only. Design: [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md) §8, with
the departures in its D2-7 note (§10). An example document that uses every entity is
[`examples/skeleton-sheet.scene.json`](../examples/skeleton-sheet.scene.json), built by
[`examples/skeleton-sheet-scene.ts`](../examples/skeleton-sheet-scene.ts) (a test checks they agree).

| Entity | Holds |
|---|---|
| `bodies[].shape: 'capsule'` | `size = [2r, 2(h + r), 2r]`, axis along local y; fixed, kinematic (driven) or dynamic. `radius` is not used by the World |
| `constraints[]` `type: 'hinge'` | `a`, `b`, `anchorA`, `anchorB`, `axisA`, `rest` (always explicit), `limits?: [lower or null, upper or null]` (rad), `motor?: { type: 'velocity', speed, maxTorque }`, `fracture`, `fractureLinear` |
| `particleSets` | `{ first, count }` runs of `particles` sharing a radius and friction; absent, the loader makes one set per run of equal radius and friction |
| `targets[].track` | `{ stepsPerFrame, poses (7 per frame), teleport?: frame indices }`; absent, the target is static |
| `targetGroups` | `{ first, count }` runs of `targets` posed whole each frame (equal frame counts and teleports; one `stepsPerFrame` for every track) |
| `drives` | `{ target, body, offset?: { position, rotation } }`: the target drives a fixed body |
| attachments | `stiffness: number or null or 'pin'` (a pin: mass 0, on its anchor at the end of every step); `skin?: { targets, weights, anchors }` (1 to 4 influences, replaces `target`) |
| distance elements | `stiffness: number or null` |
| `particleContactDistance` | `World` option (D2-5): speculative particle contacts against fixed bodies, metres, 0 or absent for off |

- **Version and hash rule.** A writer gives a spec the highest version whose features it uses
  (`sceneSpecVersion`: 3, then 2, then 1), so every existing document keeps its bytes and hash
  (`tests/scene-spec-v2.test.ts` still pins 57 of them). The validator reads 1, 2 and 3, refuses a
  version 3 feature in a document of version 1 or 2 listing which (`skeletonFeatures`), and a version 3
  document that uses none. An empty `particleSets`, `targetGroups` or `drives` is refused. Unknown
  fields are ignored, as in version 2. Errors name the entry and field (`targetGroups[0].count`).
- **Timing.** Frame f's poses are written before step f·n; step k of n ends (k + 1)/n of the way
  (`targetFraction`); a target past its track holds still.
- **Loaders.** `createSceneWorld` / `loadSceneIntoWorld` ([`world3d.ts`](../src/scene/world3d.ts))
  build a World through the public API and run everything above, with the `avbd-world-3d` backend.
  `toReference3D` and the `avbd-gpu-3d` backend (built from the reference) run capsules and hinges and
  refuse tracks, pins, skins, drives and `particleContactDistance`, naming the entry; the Rapier
  backend refuses version 3 features. A capsule's `halfLength` is `size[1]/2 − r`, exact for binary
  fractions and otherwise off by an ulp.
- **Not described:** skeleton structure (a skeleton is targets with tracks), `ParticleSet.transform`,
  looping tracks, per-track clocks, and, in the World loader, SDF, materials, spawns, sail bodies,
  `ignoreCollision`, world-attached constraints, hard springs, soft joints, distance elements
  on a target, rigid–rigid distance elements and particle–particle attachments.

## Version 4: World body and joint options (2026-12-04, STE-3733 slice 1)

Types in [`src/scene/spec.ts`](../src/scene/spec.ts); 3D only; every field is optional, read by version 4
documents only, and written only when it is not the World's default, so a World without them describes at
the version it did. Each is the World option of the same meaning (docs/API.md), and the validator checks the
World's bounds, so a valid document does not fail at load on them.

| Entity | Holds (World option) |
|---|---|
| `gravity` as `[x, y, z]` | m/s² in world axes (`WorldOptions.gravity`); written only when it is not `[0, 0, g]`, which stays the number along `up` (`'z'`, the axis a number gravity is along). A heightfield's own frame stays y-up whatever gravity is (its `rotation` places it) |
| `bodies[].group`, `collidesWith` | bitmasks, whole numbers 0 to 2³² − 1; absent: 1 and `0xffffffff` (`BodyOptions.group`, `collidesWith`) |
| `bodies[].gravityScale` | within [-1000, 1000]; absent: 1 |
| `bodies[].damping` | `{ linear, angular }`, each within [0, 1000] (1/s); absent: none |
| `bodies[].allowSleep` | `false` only; absent: the body may sleep (`Body.allowSleep`; without the World's `sleep` it has no effect) |
| `hulls[].rollingCylinder` | Optional `true` for a cylinder with local y axle and `size` of `[diameter, height, diameter]`. A native hull or compound hull part uses a circular tread on boxes, convex hulls, other marked treads, static meshes and heightfields. Caps, mass properties and queries keep the polygon. Absent for ordinary hulls. STE-4406, STE-4471 and STE-4474 (2026-12-31) share this version 4 field. |
| joint `fractureTorque` | N·m, at least 0, with `fracture` null and `fractureLinear` false (`breakTorque`); fixed joints, hinges, and ball joints with `swingTwist`. On a fixed joint, also with `fracture` above 0 and `fractureLinear` true (below) |
| joint `yieldTorque` | N·m, at least 0, a fixed joint's, with `yield` null and `fracture` null, or `fracture` above 0 and `fractureLinear` true (below) |
| fixed joint `fracture` + `fractureLinear: true` beside `fractureTorque` or `yieldTorque` | (STE-3338, 2026-12-04) `fracture` is the pull alone, in newtons, above 0 (`breakForce` with `breakOnPull` beside a torque threshold); the torques keep their N·m. No new field: the same fields, read so only on a fixed joint (`stiffnessAng` null, no `swingTwist`) that has a torque. Without a torque, `fracture` with `fractureLinear` is the one threshold for both, as in every version. A hinge or ball joint with a torque still refuses `fracture` and `fractureLinear` |
| joint `swingTwist` | a ball joint's (`stiffnessAng` 0): `{ axisA, swingAxisA?, swing?: [about y, about z], twist?: [lower or null, upper or null] }`, at least one of `swing` and `twist`; `rest` must be stated (their pose with no swing and no twist) |
| hinge `motor` `type: 'position'` | `{ targetAngle, maxTorque, stiffness?, damping? }`: hard without a stiffness, else a PD servo; damping above 0 needs a stiffness |

- **Version and hash rule.** A writer gives a spec the highest version whose features it uses
  (`sceneSpecVersion`: 4, then 3, 2, 1), so every existing document keeps its version, bytes and hash
  (`tests/scene-spec-v2.test.ts` still pins 57; `tests/scene-spec-v4.test.ts` checks every registered
  scene and the version 3 example document against this writer). The validator reads 1 to 4, refuses a
  later version by name (`version 5 (this build reads 1, 2, 3 and 4)`), a version 4 feature in an earlier
  document listing which (`worldFeatures`), and a version 4 document that uses none.
- **Loaders.** The World loader runs all of it; `world.describe()` writes it. `toReference3D`, the
  `avbd-gpu-3d` backend (built from the reference) and the Rapier backend refuse version 4 features,
  naming them. Their gravity is a number along z: a vector along z is taken as that number, and one off z
  is refused with its value (`gravity [0, -9.81, 0] (off z)`; `worldFeaturesAlongZ`). No 2D spec code
  changed: a 2D spec's gravity is a number along y, as before.
- **Round trips.** describe → `World.load` → describe is the same document. Axes and rests are written as a
  load stores them (settled under the World's division by their length: a value that alternates between
  two bit patterns is written as the lesser), and a swing-twist joint's `swingAxisA` is the axis it was
  given (absent when none was), not the frame's y read back, which moves by a bit on every pass. A hinge
  with a position motor that has turned past ±π is refused by describe: a loaded hinge starts within a half
  turn of its angle-0 pose, and its target would be whole turns off.
- **Gravity, exactly.** describe writes a vector gravity as the World holds it (a direction and a size,
  read back as their product), settled as axes are, and a zero read back as −0 (zero gravity is) as 0.
  A World with zero gravity takes the wind's up (`World.wind.up`, default +y) for its aero gusts since
  STE-3736 (before, it kept the previous gravity's direction); the spec writes 0.
- **Sensors, world joints and cloth:** see "Sensors, world joints and cloth elements" below (STE-3733's last slice).

### Meshes and heightfields by asset (2026-12-04, STE-3733 slice 3)

A static mesh (`World.addStaticMesh`) or heightfield (`World.addHeightfield`) is a body of `shape: 'mesh'` or
`'heightfield'` in a version 4 document. The document does not hold the triangles or heights: it names them by
asset id and content hash, and the caller hands the geometry to `World.load`.

| Field | Holds |
|---|---|
| `bodies[].shape` | `'mesh'` or `'heightfield'` (a version 4 feature, `bodies[i].shape (mesh)`) |
| `bodies[].position`, `rotation` | the pose of the geometry's own frame, as `addStaticMesh` / `addHeightfield` take it (not the body's box centre, which `Body.position` reads) |
| `bodies[].size`, `radius` | the body's box and its half diagonal, for reading only (the loader cooks the geometry again) |
| `mass`, `inertia`, `velocity`, `angularVelocity` | 0: fixed and still. A kinematic mesh (moved with `set`, `moveTo` or a drive since WC-11) is written at its pose as of the last readback; its velocity is not authored content and is written 0 |
| `friction`, `group`, `collidesWith`, `allowSleep` | as for any body; no `gravityScale`, `damping`, `hull`, `sail` or `field` |
| `bodies[].mesh` | `{ asset, hash, doubleSided?: true, edgeAngle?, weld? }`: the cook options given (absent: the World's defaults, false, 5°, 1e-5) |
| `bodies[].heightfield` | `{ asset, hash, rows, columns, size: [x, z], precision? }`: rows and columns 2 to 1025, as the asset's; `precision` `'u16'` or `'f32'` (absent: the World's choice; describe always states it) |

**The hash** (`sceneAssetHash`, exported from the package root, `src/scene/asset-hash.ts`) is `sha256:` and 64
lowercase hex digits: SHA-256 (synchronous, no dependency, the same in Node and browsers) of the asset in a fixed
layout, every count a u32 and every number little-endian:

- mesh `{ type: 'mesh', positions, indices? }`: the bytes of `"three-avbd mesh 1\0"`, the vertex count, the index
  count (0: no indices, every three vertices a triangle), positions as f64 (x, y, z per vertex), indices as u32;
- heightfield `{ type: 'heightfield', rows, columns, heights, holes? }`: `"three-avbd heightfield 1\0"`, rows,
  columns, the hole count (0: no holes, else (rows − 1) × (columns − 1)), heights as f64 row-major, holes as u8
  (1 a hole, 0 not; any nonzero value is a hole).

Numbers hash as the doubles given, so an f32 array and the same values in a plain array hash alike. Two vectors
are committed in `tests/scene-spec-assets.test.ts` (one triangle; a 2 × 3 grid with a hole) and checked against
node:crypto over bytes built from this layout, so a caller writing a spec by hand can check their hasher.

**Loading.** `World.load(spec, { assets })` takes the assets as a record, a `Map` or a resolver
`(id) => asset | Promise<asset>` (called once per id, all at once). Every asset is resolved and checked before
any World exists: an id the assets do not hold (a record's own keys only), an asset of the other type, one that
is not a valid asset, a heightfield whose rows and columns are not the spec's, a resolver that throws or rejects,
and an asset whose hash is not the spec's are each a problem, and one `SceneAssetError` lists every problem
(`problems: { at, asset, why }[]`). `loadSceneIntoWorld(world, spec, assets)` checks the same, before it touches
the World. The loader then calls `addStaticMesh` / `addHeightfield` with the spec's pose, options or grid and
the asset id. The CPU reference, `avbd-gpu-3d` and Rapier refuse mesh and heightfield bodies, naming them; the
harness's `avbd-world-3d` backend loads specs without assets, so it refuses them with a SceneAssetError.

**Describing.** `world.describe()` writes a mesh or heightfield added with the `asset` option (the id, and the
hash of the arrays it was added with, computed when it was added: `Body.asset`); one added without is a gap
(`is a static mesh added without an asset id`). The frame position is the body's position less its centre
offset turned, chosen per axis so the loader's sum gives the body's position back to the bit; where no frame
position does (the World normalizes a given rotation twice, in `addStaticMesh` and again in `add`, so a load can
place the frame with a rotation an ulp off the one the original was placed with), one the load maps to itself,
so describe → load → describe is the same document (200 random poses: 195 loaded both bodies bit for bit, the rest
within an ulp; `tests/scene-spec-assets.test.ts`).

### Compounds (2026-12-04, STE-3733 slice 4)

A compound body (`World.addCompound`) is a body of `shape: 'compound'` in a version 4 document, its parts written
inline: a box, sphere or capsule part is a few numbers, and a hull part names an entry of `hulls`, as a hull body
does.

| Field | Holds |
|---|---|
| `bodies[].shape` | `'compound'` (a version 4 feature, `bodies[i].shape (compound)`) |
| `bodies[].position`, `rotation` | the pose of the parts' frame, as `addCompound` takes it (not the body's centre of mass and principal axes, which `Body.position` and `rotation` read) |
| `velocity`, `angularVelocity` | the body's (at its centre of mass) |
| `mass`, `inertia` | its mass and principal moments, stated as for any body (0 when fixed); the loader passes them as `massProperties`, the parts' densities still placing the centre of mass and principal axes |
| `size`, `radius` | the body's box and its half diagonal, for reading only |
| `friction`, `group`, `collidesWith`, `gravityScale`, `damping`, `allowSleep` | as for any body; no `hull`, `sail` or `field` |
| `bodies[].compound` | `{ parts }`, 1 to 16 parts, each `{ shape, position, rotation, density, friction }` (the part's own frame in the parts' frame; its density and friction resolved) and its shape's fields: a box's `size` (full widths), a sphere's `radius`, a capsule's `radius` and `halfLength` (along its local y), a hull's `hull` (an index into `hulls`) |

- **Hull parts.** A hull part's `hulls` entry keeps the hull's `center` and `rotation`, which place its principal
  frame in the points' frame (as `convexHull` gives them); the part's `position` and `rotation` place that
  points' frame. A hull body's entry has none (its pose is the principal frame), so a hull shared by a hull body
  and a compound part is written twice unless its centre and rotation are none. Parts that share a hull in the
  World share one entry, and the loaded parts share one hull again.
- **Capsules and hulls** load together, as bodies or as parts, since 2026-12-30 (STE-4440). Until then the World loader
  refused a spec with both.
- **Loaders.** The CPU reference, `avbd-gpu-3d` and Rapier refuse compound bodies, naming them.
- **Describing.** `world.describe()` writes the parts and pose a compound was given (`addCompound` records them).
  While the body is where it was added, the pose is the one given, so a load composes and places it as the
  original was, to the bit. Once it has moved, the pose is its parts' frame there: the body's turn less the
  principal frame's, and per axis a frame position whose sum with the centre-of-mass offset is the body's
  position. Such a load is within an ulp of the body (46 of 50 random moves load the position to the bit), and
  is where it was added, so describe → load → describe repeats (`tests/scene-spec-compounds.test.ts`).

### Sensors, world joints and cloth elements (2026-12-04, STE-3733's last slice)

The rest of what a World holds as authored content. Types in [`src/scene/spec.ts`](../src/scene/spec.ts); all
version 4 but the legacy world joint, which version 1 already held.

| Field | Holds (World call or option) |
|---|---|
| `bodies[].sensor` | `true` only; a box, sphere or hull (`BodyOptions.sensor`). A spec with a sensor holds no mesh, heightfield or compound (the World refuses them together) |
| constraint with `a: null` | a world joint (`addWorldJoint`): `type: 'joint'`, a hard ball joint that never breaks (`stiffnessLin` null, `stiffnessAng` 0, `fracture` null, `fractureLinear` false, `rest`, `restStart`, `yield`, `breakBend` null), `anchorA` the world point, `anchorB` on body `b`, `torqueArm` its size squared. The version 1 world joint: every loader reads it, and the World's default `'legacy'` policy is that joint |
| joint `worldAnchorPolicy` | `'inertial-hard'` only (`WorldJointOptions.policy`), on a world joint |
| distance `strainLimit`, `damping` | above 0 (`DistanceOptions.strainLimit`, `damping`), with a finite stiffness, on particle or world-point ends. The rest length is the element's own `rest`, as for every distance element: a load never re-measures it from where the particles are |
| element `type: 'bending'` | `{ particles: [edge, edge, opposite, opposite], stiffness, damping?, weights? }` (`addBending`): four different particles of one set; `weights` `{ K: [4], c }` are the f32 weights of the shape it was added in (`BendingOptions.weights`, new and opt-in), absent when the particles' positions give them to the bit |
| element `type: 'aero'` | `{ particles: [3], drag? }` (`addAero`): three different particles of one set; `drag` absent: 1 |
| `wind` | `{ velocity, gust, pressure, up? }` (`World.wind`), only with aero elements; `up` only for zero gravity, and only when not +y (STE-3736) |

- **Cloth is elements.** `addCloth` builds particles, distance constraints (stretch with its strain limit and damping,
  cross springs, tethers), bending and aero elements, and pin or skin attachments; describe writes those, its paint
  and build options already resolved into them. Nothing refers to the geometry, so no per-vertex map is referenced.
- **Bending weights.** A cloth described mid-run bends about the shape it was made in: describe writes a bending
  handle's weights for all its elements unless the described positions give every one of them to the bit (a cloth
  never stepped, so it stays compact), and the loader passes them as `BendingOptions.weights`.
- **One call per run.** The solver sizes its colouring by each `addBending` and `addAero` call's elements, so the
  loader makes one call per run of consecutive bending elements on one set with the same stiffness, damping and
  weights stated in all or none (aero: the same drag), not one per element. A cloth's elements are such runs, so a
  loaded cloth steps bit for bit as the one built by hand. Two adjacent handles of the same set and parameters merge
  into one call, which can colour differently when the merged graph has a higher degree.
- **Orders.** World joints come after the other constraints, placed ones by slot (a step places world joints after
  its other joints, whatever order they were added in). Bending, then aero elements follow the distance elements
  and attachments, each kind in the order placed (a step places each kind together).
- **Loaders.** The World loader runs all of it; the CPU reference, `avbd-gpu-3d` and Rapier refuse the version 4
  fields by name (`bodies[0].sensor`, `constraints[1].worldAnchorPolicy`, `elements[7].type (bending)`, `wind`).
  The World loader also refuses, by name, an element whose particles are in two sets and a constraint on the world
  that is not a world joint.
- **Tests.** `tests/scene-spec-world-elements.test.ts` (validation, versions, refusals, describe → load → describe,
  weights) and `tests-gpu/world-load-elements.gpu.test.ts` (a sensor, two world joints and a flag with every
  element kind, in gusty wind, described and loaded from JSON: 240 steps bit for bit against the World built by hand;
  mid-run, the weights are written and describe → load → describe repeats).

### A particle set's damping (2026-12-06, STE-3657)

`particleSets[i].damping` holds a set's velocity damping rate (`addParticles({ damping })`, `set.damping`), 1/s. It
is a version 4 field (no version bump; older documents read and write as they did).

- **Describe** writes it for a set whose rate is above 0, and then writes `particleSets` (as for the self-collision
  fields below). A set at rate 0 writes nothing: an undamped World's document is byte for byte what it was.
- **The loader** passes it to `addParticles`. A World that cannot take it (a custom solve module; a `dt` whose
  product with the rate is not finite) refuses it, named (`particleSets[0].damping is refused by this World: …`).
- **Validation:** a number above 0 and at most 1000 (as f32), or absent.
- **The CPU reference** has no velocity damping: `referenceUnsupported` lists `particleSets[i].damping`.
- **Tests.** `tests/particle-damping.test.ts` (describe, load, describe again the same document; validation; the
  reference's refusal).

Source: `ParticleSetSpec`, `worldFeatures` and `checkSelfCollision` in [`spec.ts`](../src/scene/spec.ts), the loader
in [`world3d.ts`](../src/scene/world3d.ts) and [`describe.ts`](../src/lib/describe.ts); branch
`ste-3657-rope-field-damping` from `main` at `fc6daf3`.

### Self-collision per particle set (2026-12-04, STE-3737)

The World's self-collision calls are public (`setSelfCollision`, `excludeWhileHeld`, `isSelfColliding`; docs/API.md
"Self-collision"), so a set's self-collision is authored content. Both fields are version 4 (no version bump; older
documents read and write as they did).

| Field | Holds (World call) |
|---|---|
| `particleSets[i].selfCollision` | `true` only (`setSelfCollision(set, true)`): the set's particles collide with each other and with every other self-colliding set's |
| `particleSets[i].excludeWhileHeld` | `[element, a, b]` triples (`excludeWhileHeld`): particles `a` and `b` (particle indices, both in the set, different) do not collide while distance element `element` holds; a non-empty array, omitted when empty |

- **Describe** writes `particleSets` whenever a set carries either field (otherwise, as before, only when the sets
  differ from the runs of equal radius and friction). A triple's element is the one describe writes for record `k`
  of the constraint the pair was tied to; pairs tied to a constraint that no longer holds are left out. A cloth with
  `bend` 0 writes one triple a hinge; with `bend` > 0 its cross springs keep those pairs apart, and it writes none.
- **The loader** turns self-collision on and gives the triples after making the elements. Each distance element is
  its own one-record constraint, so a triple is record 0 of its element. A World made with `sleep` refuses it, named
  (`particleSets[0].selfCollision is refused by this World: …`).
- **Validation:** `selfCollision` is `true` or absent; each triple an element index of a `distance` element and two
  different particles of its set.
- **Not held (World limits too):** choosing which self-colliding sets meet which, and pairs kept apart without a
  constraint.
- **Tests.** `tests/self-collision-spec.test.ts` (validation, refusals, describe → load → describe for `bend` 0 and
  > 0, pairs dropped with their constraint and set) and `tests-gpu/world-load-self-collision.gpu.test.ts`
  (`bend` 0 and 20 at 3×3 and 20×20, a fold and a crosswise landing: 120 steps at 120 Hz bit for bit against the
  World built by hand; without either field the 20×20 `bend` 0 document steps differently).

What describe still refuses, and why none of it is authored content a spec should hold as it stands:

| Gap | Why |
|---|---|
| the gust phase | Gusts are timed by the World's step count (`params.step × dt`), which a load restarts at 0: a World described mid-run feels its gusts from their start again. Carrying it is one integer, the step count, which the loader would also need a way to start the counter at; the phase also depends on `dt`, a trial setting |
| `particleMarginFraction`, `particleIterations`, other `WorldOptions` | Solver settings of the World, as `dt` and `iterations` are (a spec holds no solver settings) |
| SDF collisions, body pools | Built from fields and reserved capacity, not bodies: the World loader builds neither |
| standing forces, unapplied impulses, `moveTo` | Commands in flight, not state |
| disabled bodies, joints and elements; removed slots | Toggles and holes: a spec's entities exist and act, numbered with no gap |
| a yielded plastic joint; a position-motor hinge past ±π | The World cannot start one bent, or whole turns off its target |
| meshes and heightfields without an asset id; compounds not made by `addCompound` | No asset or parts to name |
| distance elements between two world points, or with no particle end | The World's distance constraints need a particle end |

