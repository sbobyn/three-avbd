# three-avbd: library API

Current source targets [0.5.0-rc.1](RELEASE_0.5.0.md). See the
[user guide](USER_GUIDE.md) for the current workflows and the
[changelog](../CHANGELOG.md) for migration notes. Dated sections below
describe the revisions they name.

## Architecture and repository map

**Source inspection: 2026-11-05, branch `main`, HEAD
`afc1442e64e4b36f2d49be70bf35ea0c9b85cf6c`.** This describes the inspected source,
not a newly qualified release. The accompanying large-window metrics fix in
`src/comparison/final-window.ts` and regression in `tests/comparison-final-window.test.ts`
were subsequently covered by the November 6 gate (255 CPU and 260 GPU tests; no skips).
See [review verification](REVIEW_20261106.md) for the exact snapshot and tooling-update limits. Package metadata
says 0.4.0; that is not evidence of registry publication or downstream compatibility.

### 2026-12-13 portrait fitting on 1cae609d

The [viewer](../examples/hair.ts) chooses a portrait by collection or explicit
`?model=male` / `?model=female`. Each lazily loaded torso is paired with a
[sculpt](../examples/hair-portrait.ts) of the CC0 head. A cached
[triangle tree](../examples/hair-scalp.ts) measures root radii once per groom.
The fibre shader and layered ribbons blend from the moving scalp into the
simulation. Tied crowns use the measured hairline and retain the original tie.
Solver colliders and the imported GLB lining still use the shared sphere.

### 2026-12-13 haircut collections and shell preview on 3a00ccf7

[Collection paths](../examples/hair-collection.ts) → layered guide cooking →
World.addStrands. In [the preview](../examples/hair.ts), an optional
[local GLB](../examples/hair-glb.ts) replaces the visible ribbons and fibres.
Its triangle vertices are fitted to the selected guide bounds and bound with
bindHairMesh. The [internal mesh bridge](../src/lib/hair-mesh.ts) lends
the output to a [scalp pass](../examples/hair-shell.ts) after guide deformation
and before rendering. The pass owns its rest data and pose uniform. The bridge
owns the output and releases it after the pass is disposed. No public API change.
See [hair authoring](HAIR_AUTHORING.md) for the input contract.

### 2026-12-13 layered styles on 8a3fdd14

The gallery's `?groom=` parameter selects a [guide path and camera](../examples/hair-layered.ts).
[Layered guide cooking](../examples/hair-quiff.ts) samples each path and builds
separate interpolation groups on either side of the part. The [viewer adapter](../examples/hair-quiff-run.ts)
passes the cooked guides to World.addStrands and drives both the fine fibres
and the ribbon mesh. These presets are example data. No library defaults change.

### 2026-12-13 Quiff viewer adjustment on 0489a297

[Quiff](../examples/hair-quiff-run.ts) marks its guide paths as already styled.
The [fibre generator](../examples/hair-look-strands.ts) retains collision push-out
but skips the generic temple sweep and crop applied to other gallery cuts.
The ribbon and fibre layers follow the same simulated part.

### 2026-12-13 example and experiment paths on e2090fcd

- [Quiff](../examples/hair-quiff-run.ts) connects ordered guide sections to
  World.addStrands. One position buffer feeds fine fibres and the simulation.
  The follower mesh reads guide positions and orientations after stepping.
- [Robot import](ROBOTICS.md) takes URDF trees through forward kinematics and
  [position IK](../examples/urdf-ik.ts) to motor targets. Collision proxies
  build the dynamics separately. [Flat pickup](../examples/flat-cloth-scene.ts)
  uses a hand-built arm and a programmed gather, pinch and release.
- [Retained contacts](audits/live-gap.md) run from fixed inputs through an isolated
  WGSL kernel to an independent force check. No package entry or World state changes.

### 2026-12-13 source additions on 59739a6a

- [Guide authoring](HAIR_AUTHORING.md) now includes the [Blender sidebar](BLENDER_GROOM.md).
  `three-avbd/cook` adds [createHairFollowers](../src/cook/hair-followers.ts).
  This produces ribbon geometry and paired bindings. The main entry accepts either this
  rig or one HairBinding. StrandSet → borrowed positions and orientations →
  [createHairDeformer](../src/lib/hair-deformation.ts) → world-space vec4 storage.
  [createHairMesh](../src/lib/hair-mesh.ts) connects that storage to a Three position node.
  Strand removal releases the dependent GPU resources.
- [URDF World](../examples/urdf-world.ts) maps parsed serial chains and explicit boxes
  to World bodies and joints. [Arm cloth](../examples/arm-cloth-scene.ts) drives
  torque-limited hinges, with the lab reading the unpinned swatch at three steps.
  Both remain example code.

### 2026-12-13 source additions on a2aa38e6

- [Hair authoring](HAIR_AUTHORING.md) in `three-avbd/cook` runs from
  [Blender](../tools/export_hair_guides.py) or root-first polylines through
  [cookHairGuides → HairAsset → hairStrands](../src/cook/hair.ts) to World.addStrands.
  [createHairCards](../src/cook/hair-cards.ts) or [bindHairMesh](../src/cook/hair-binding.ts)
  supplies a HairBinding. StrandSet.read → deformHairMesh → caller-owned world-space XYZ.
  No new GPU pass. The CLI accepts `--hair <samples per guide>`.
- [Robotics](ROBOTICS.md) adds example-level data paths for motorised pickup, serial
  URDF transforms, wheel speed targets and contact forces to a pad pressure grid.
  These examples add no robot types to World.

### Boundaries and data flow

The primary product is an in-process TypeScript/WebGPU physics library. Three.js supplies
rendering and, optionally, the shared GPU device. The site, comparison tools and research
fixtures are separate consumers/validation surfaces, not a hosted physics service.
The diagram is editable Mermaid; arrows describe source-inspected responsibilities.

```mermaid
flowchart TD
  App[Consumer or examples] --> World[World / Body / Joint / WorldJoint]
  App --> Deformable[ParticleSet / DistanceConstraints / Attachment / Target / TargetGroup]
  App --> Cloth[World.addCloth: weld, edges, area mass, painted attributes]
  Cloth --> Deformable
  App --> Skeleton[SkeletonBinding: Three.js Skeleton / SkinnedMesh]
  Skeleton --> Deformable
  Skeleton --> World
  Deformable --> World
  World --> Initial["World.create · parallel pipeline requests for adaptive storage"]
  Initial --> Solve
  Initial --> Topology[GPU adjacency and coloring]
  Topology --> Solve
  Initial --> Guard
  Initial --> Collision
  Commands --> FirstShapes["First built-in step · select contact pipelines for the starting shapes"]
  FirstShapes --> Collision
  World --> Commands[Masked commands, lifetime identity, capacity checks]
  World --> TimeDebt[CPU time debt / droppedTime; not GPU timing]
  Commands --> Aux[Private scale and damping record]
  Aux --> Integrate[Built-in warm-start predictor]
  Integrate --> Solver
  Commands --> Solver[GpuSolver3D.step]
  Solver --> AnchorPrep[Optional world-anchor preparation after joint warm start]
  Commands --> HingeVariant[Hinge solve variant, compiled at the first hinge]
  HingeVariant --> Solve
  Commands --> SwingTwistVariant[Swing-twist solve variant, compiled at the first limited ball joint]
  SwingTwistVariant --> Solve
  Commands --> SliderVariant[Slider solve variant, compiled at the first slider]
  SliderVariant --> Solve
  AnchorPrep --> Solve
  Collision -. "Clashing mesh particle bucket of at most 256, STE-4435, 2027-01-02" .-> MeshOrder["Workgroup zero orders particle chunks"]
  MeshOrder --> Solve
  Solver --> Collision[Built-in broadphase and narrowphase]
  World --> Margin["contactMargin · target overlap in scene length units"]
  Margin --> Collision
  Margin -. "rigidMarginFraction, optional, STE-4519, 2027-01-02" .-> PairMargin["Min of global margin and fraction × narrower local extent"]
  PairMargin --> Collision
  PairMargin --> Solve
  PairMargin --> Events
  PairMargin -. "Loaded fixed support, STE-4519, 2027-01-02" .-> PriorLoad["Previous normal force divided by pair margin"]
  PriorLoad --> Collision
  PriorLoad -. "Release on separation" .-> Solve
  Mesh[Input triangle mesh or analytic shape] --> Bake[CPU SDF bake / optional worker]
  Bake --> Fields[Fields, seeds, mass and inertia]
  Fields --> SDF[Opt-in SDF backend: atlas, candidates, contacts]
  Solver --> SDF
  Collision --> Guard[Overflow guard: count, or hold the step until storage grows]
  Solver -. "opt-in gridLevels 'median', 2026-12-05 STE-3757 (branch ste-3757-grid-levels): uploadStatics picks the fine grid level from the median moving radius; params only, no module changes" .-> Collision
  Guard --> Solve[GPU primal / dual iterations]
  Solve -. "optional contactTrials, 2026-12-28 STE-4271" .-> Trial[Restore post-detection bodies and bounded contact prefix between responses]
  Trial --> Solve
  Commands -. "WorldOptions.particleIterations, 2026-12-04 STE-3653: split duals compiled at the first unequal step" .-> Solve
  Solve -. opt-in GpuSolverOptions.islands .-> Islands[Island labels diagnostic: union-find passes, readIslands]
  Solver -. opt-in GpuSolverOptions.sleep, 2026-12-03 S3 .-> Sleep[Island sleeping: wake, park and probe passes; readSleep, wake, setAllowSleep]
  Sleep --> Collision
  Solve --> Sleep
  Commands -. "WorldOptions.sleep, 2026-12-03 S3 part 2: wakes, allowSleep, sleeping pushes, readSleep every 10 steps" .-> Sleep
  App -. "World.save / restore, 2026-12-04 STE-3347 slice 1: every carried buffer + CPU state, fingerprinted" .-> Snapshot[WorldSnapshot: JSON header + byte sections]
  Snapshot -. restore into a World rebuilt the same way .-> Buffers
  Snapshot -. "2026-12-04 slice 2: format 2 (contact stores to their in-use ranges), particle region, target records and host poses" .-> Deformable
  Sleep -. "sleep state, 2026-12-03 S4: contact events hold pairs across sleep (holdNote, holdCarry)" .-> Events[ContactWatch event pass]
  Solve -. "STE-3333 · 2027-01-01 · contacts.ts · one closed patch per geometry pair" .-> Events
  Commands -. "STE-3333 · 2027-01-01 · world.ts · batched lifetime IDs and contactForceThreshold" .-> Load[contacts.ts · group solved rigid manifolds by pair]
  Solve -. "raw normal forces for this step" .-> Load
  Load --> QueueEvents[Bounded GPU event queue]
  Events --> QueueEvents
  QueueEvents --> Read
  Solve -. "ccd on, 2026-12-04 STE-3732 (branch ste-3732-ccd-impulse): the CCD touching pass adds speculative pushes to pending sets (eighth storage binding), carried until the begin takes them" .-> Events
  Solve -. "ccd on, 2026-12-04 STE-3746 (branch ste-3746-ccd-turn-check): turn check after the solve (CcdTurnStage3D, ccd-turn.ts) pushes boxes' and hulls' corners back out of fixed bodies' contact planes" .-> Buffers
  Solve -. "ccd on (unless WorldOptions.ccdTurnCompounds is false; opt-in 2026-12-05 STE-3746, part of ccd since 2026-12-06, branch ste-3746-ccd-includes-compounds): the turn check also pushes compounds, their parts' points against each fixed body's contact plane (records read from the hull buffer)" .-> Buffers
  Commands -. "opt-in WorldOptions.ccdCapsuleTouchingFirst with ccd, 2026-12-06 STE-3760 (branch ste-3760-capsule-touching-first): the ccd mesh and heightfield geometry module keeps a touching capsule point in its slot before an open one (text rewrite, no buffer or pass added)" .-> Collision
  Commands -. "opt-in WorldOptions.ccdInertOpenRows, 2026-12-08 STE-3760 (branch ste-3760-ccd-inert-open-rows): the solve module leaves a row ccd padded, open at the step's start and without force, out of the body's system while ccd is on (text rewrite, no buffer or pass added)" .-> Solve
  Commands -. "opt-in WorldOptions.frictionPenaltyCap, 2026-12-06 STE-3763 (branch ste-3763-reset-throws): the contact dual lowers a clamped friction row's penalties to mu times its normal penalty (solve module text only)" .-> Solve
  Commands -. "opt-in WorldOptions.staticFrictionFloor, 2026-12-31 STE-4407 (wgsl-static-friction.ts): warm-start both tangents on slow, previously held contacts and release sliding anchors" .-> Collision
  Commands -. "2026-12-31 STE-4406 (dab19765) addCylinder with rolling enabled marks the hull header" .-> Collision
  Collision -. "wgsl-hull.ts computes up to two tread points on a box face with stable end keys and step-start lever arms" .-> Solve
  Collision -. "2026-12-31 STE-4474 (f0ab72e9) wgsl-tread.ts clips the tread to a convex face, an edge or a second roller" .-> Solve
  Commands -. "opt-in WorldOptions.sharedFrictionPenalty, 2026-12-29 STE-3787 (branch ste-3787-shared-friction-stiffness): the contact dual ramps both tangential penalties together (solve module text only)" .-> Solve
  Commands -. "gravityWarmStart, opt-in, 2027-01-01, STE-4516 / STE-4518, 1922d3ba" .-> ColumnSupport["Weight and moments on flat box contacts"]
  Commands -. "gravityWarmStart, 2027-01-01, STE-4516, collision-stage.ts refreshes the reference pose of a stopped box" .-> Collision
  Collision -. "four-point patches and sorted adjacency" .-> ColumnSupport
  ColumnSupport -. "normal forces, penalty floors and release flags" .-> Integrate
  Commands -. "gravityWarmStart, 2027-01-02, STE-4517, solve-stage.ts" .-> ChainSupport["Ball joint loads in the same gravity pass"]
  Solve -. "warmStartJoints computes anchor errors before gravityWarmStart" .-> ChainSupport
  ChainSupport -. "initial joint forces, penalty floors and release flags" .-> Integrate
  Commands -. "opt-in WorldOptions.startAtRestHeldUp, 2026-12-29 STE-4395 (branch ste-4395-rest-rule): warmStartBodies reads contacts, adj and manifolds, and starts a slow body at rest only while its contacts hold half its weight ('loose', 2026-12-30: asked only of bodies held by contacts alone)" .-> Solve
  App -. "opt-in WorldOptions.units, 2026-12-30 STE-4434 (branch ste-4434-world-units): the scene's length, mass and time; every shader number and host default that has a unit is scaled to them as modules and parameters are made" .-> World
  SDF --> Solve
  Commands -. "opt-in World.setSelfContact / addCloth selfContact 'triangles', 2026-12-08 STE-3691 S1 (branch ste-3691-vt-contact): GpuSolver3D.setMeshContact; after the narrowphase meshTravel, meshCandidates (mesh buffer, pairs-buffer region) and meshContacts write one-point vertex-triangle manifolds; the topology, particle primal and dual take their four particles (text rewrites). 2026-12-09 S2 (branch ste-3691-ee-contact): edge-edge manifolds too, from meshEdgeLength and the edge hash (meshHashClear, meshHashCount, meshHashScan, meshHashScatter, meshEdgeHash) before meshContacts" .-> Collision
  Solve --> Buffers[GPU body, joint and contact buffers]
  Buffers --> Draw[BodyMesh / ParticleMesh / ClothMesh / TetMesh / Three.js zero-copy drawing]
  Buffers -. "WorldOptions.interpolate, 2026-12-05 STE-3757: BodyMesh also reads each record's initialPos and initialRot (the step-start pose) and blends to pos and rot" .-> Draw
  Commands -. "2026-12-05 STE-3757 slice 2: with interpolate, a moveTo arrival patches pos, vel and inertial but not the step-start pose (GpuSolver3D.patchBody writeStart false)" .-> Buffers
  TimeDebt -. "2026-12-05 STE-3757: world.alpha = carried time / dt, copied into BodyMesh's alpha uniform before each draw" .-> Draw
  Buffers --> Read[Explicit asynchronous readback]
  Read --> World
  World --> App
  World -. "2026-12-10 STE-3288: DebugColliders reads each body's last observed pose and shape on the CPU (no GPU buffer, no readback) and writes one LineSegments position buffer" .-> DebugDraw[DebugColliders: collider outlines]
  Read --> Snapshot[QuerySnapshot: CPU copy of poses and shapes at a stated step]
  Snapshot --> Queries2[Synchronous ray, overlap, sweep and closest-point queries]
  Queries2 --> App
  Static[Static triangle geometry] --> Queries[CPU StaticQueryScene BVH queries]
  Queries --> App
  Static --> Cook["cookTriangleMesh: weld, active edges, BVH, flat arrays (WC-2)"]
  World -- "addStaticMesh (WC-4)" --> Cook
  Cook -- "packMeshRecord (WC-3)" --> GeoBuf["Geometry buffer = hull buffer (WC-1)"]
  GeoBuf --> Walk["wgsl-mesh.ts BVH walk (WC-3)"]
  Solver --> GeoBuf
  Collision -. "first static mesh: routing broadphase (WC-4)" .-> GeoPairs["Geometry pairs, top of the pair buffer"]
  GeoPairs --> GeoContacts["geometryContacts: walk + sphere/particle-triangle (+ capsule-triangle variant, WC-5; box/hull-triangle variants, WC-6), staging buffer"]
  Poly["wgsl-geometry-poly.ts: shape-box filter, box/hull SAT and slots (WC-6)"] --> GeoContacts
  Poly -. "2026-12-31 STE-4471 (034c8d57) rolling native cylinders clip the tread to mesh and heightfield triangles, including split ridges" .-> GeoContacts
  Walk --> GeoContacts
  GeoContacts -->|"world points or local points plus gap (STE-4444, 2026-12-31)"| Emit["emitStaged on the contacts layout: manifolds, warm start"]
  Emit -. "STE-4471 (034c8d57) match tread endpoints across seams and share the tangential penalty using wgsl-hull.ts" .-> Solve
  GeoContacts -. "2026-12-31 STE-4474 (f0ab72e9) compound pairs share the tread test and stage the friction penalty computed from the parent bodies" .-> Emit
  Emit --> Guard
  Walk --> MeshRays["Raycast geometry variant (WC-4)"]
  World -- "addHeightfield (WC-8)" --> HfPrep["prepareHeightfield: u16/f32 heights, holes"]
  HfPrep -- "packHeightfieldRecord (WC-8)" --> GeoBuf
  GeoBuf --> HfWalk["wgsl-heightfield.ts cell walk, on-the-fly edges (heightfields variant of the walk)"]
  HfWalk -- "spheres, particles; capsules (capsule + heightfield variant, WC-8 2026-12-04); boxes, hulls (box/hull + heightfield variants, WC-8 2026-12-04, PR 2)" --> GeoContacts
  HfWalk --> MeshRays
  Columns["wgsl-heightfield-columns.ts: a shape's vertices under a triangle that made no point take its face; addHeightfield deepens the heightfield's box (opt-in solidHeightfields 'columns', 2026-12-04 STE-3747, #303 and branch ste-3747-pairing)"] -.-> GeoContacts
  HfPrep -. "first snapshot: query mesh" .-> Snapshot
  Oracle[Upstream C++ oracle fixtures] --> Tests[Reference parity and metric envelopes]
  Solver -. validation .-> Tests
  Fields -. validation .-> Tests
```

- **World startup** (2026-12-31, STE-4460, source inspected on `perf/first-world-pipelines`).
  [World.create](../src/lib/world.ts) collects the independent broadphase, argument, topology,
  solve and overflow guard pipelines with explicit layouts. [InitialPipelines](../src/core/initial-pipelines.ts)
  submits them together and installs them only after all requests succeed. A rejected request
  releases the new World's buffers and any new renderer attribute. The application still owns the device.
  [CollisionStage3D](../src/avbd3d/gpu/collision-stage.ts) keeps the latest contacts module during setup.
  The first built-in step creates its hash, narrowphase and reuse pipelines after applying the initial
  shapes, particle contact distance and CCD settings, before submitting forces, impulses or target
  motion. A synchronous error here leaves those commands queued for retry. Native sensors prepare
  their pipelines on activation.
  Later shape changes still work synchronously. Fixed storage, devices without
  `createComputePipelineAsync` and standalone `GpuSolver3D` construction keep eager preparation.
- **Geometry at startup** (STE-4481, 2027-01-01, `1d245ec9`). During the same setup window,
  the first mesh, heightfield or compound creates its layouts, routing broadphase, indirect
  arguments and staging storage. Shape additions update the set of required contacts.
  [CollisionStage3D.initialGeometry](../src/avbd3d/gpu/collision-stage.ts) builds
  `geometryContacts`, `emitStaged` and, where applicable, [`turnChildren`](#angular-ccd)
  from the final set. These pipelines and the native contacts are installed together.
  A synchronous compiler error leaves the first step pending. Adding a shape before retrying
  includes it in the new build. After installation, shape changes still compile immediately.
  This qualifies the first-mesh and first-compound compile times in the earlier WC notes.
- **Public state and commands:** [`World`](../src/lib/world.ts) owns body/joint handles,
  queues changes through `flush`, and advances via `step`/`update`. `read` returns
  asynchronous, step-stamped observations; CPU handle poses are not continuously synced
  GPU state. [`world-validation.ts`](../src/lib/world-validation.ts) holds the pure checks
  for body creation and step parameters (2026-11-09). [`body-commands.ts`](../src/lib/body-commands.ts),
  [`identity.ts`](../src/lib/identity.ts) and [lifecycle contracts](BODY_LIFECYCLE.md)
  define masked writes, slot reuse and lifetime identity.
  [`compound.ts`](../src/lib/compound.ts) (2026-12-03, STE-3341, WC-9) is the pure CPU side of compound
  bodies: part validation, composed mass properties and principal frame, and the packed child records.
  `World.addCompound` calls it and then refuses ([Compounds](#compounds-cpu-side-wc-9-2026-12-03-ste-3341)).
- **Compute:** [`GpuSolver3D.step`](../src/avbd3d/gpu/solver.ts) encodes collision,
  adjacency/coloring and iterative solve passes; [`layout.ts`](../src/avbd3d/gpu/layout.ts)
  is the buffer/parameter ABI. Since 2026-12-03 (STE-3648, PR 1 of the
  [solver split](SOLVER_SPLIT.md#6-migration-as-small-prs)) every buffer the solver makes is a
  row of [`buffer-descriptor.ts`](../src/avbd3d/gpu/buffer-descriptor.ts) (label, record fields,
  one size formula, usage, ping-pong, growth, stage access, stability), and both the solver's
  allocations and [`storage-budget.ts`](../src/avbd3d/gpu/storage-budget.ts) size from it.
  `WorldOptions.storage` (typed there) reaches the solver as its `fixed` plan or, with adaptive `perBody`
  (opt-in, STE-3699, 2026-12-04), as its starting `capacity` (per body slot × slots), which `World` computes;
  `perBody.staged` (2026-12-04, STE-3702) becomes `capacity.staging`, the floor `fitStaging` keeps the geometry
  staging buffer at once a static mesh, heightfield or compound stages.
  `GpuSolver3D.buffers()` (PR 2) hands out the live stable buffers with a `generation`; the
  table, records, flag and key bits and the live-view type are exported from `advanced`. Since
  PR 3 (2026-12-03) the solver holds a [`SolverStorage3D`](../src/avbd3d/gpu/solver-storage.ts)
  that makes those buffers from the descriptor's rows and owns their growth and replacement, the
  contact parity, the generation, the capacities and destroy. Since PR 4 (2026-12-03) it also
  holds a [`TopologyStage`](../src/core/topology-stage.ts) (shared host code in `src/core/`,
  3D only so far) that owns the topology layout, pipelines and bind groups and encodes the
  adjacency and colouring phases, including the `argsColors` dispatch, over the storage's
  buffers and scans. Since PR 5 (2026-12-03) it holds a
  [`SolveStage3D`](../src/avbd3d/gpu/solve-stage.ts) that owns the solve, integrate and
  pass-constant layouts, the warm-start, primal, dual and velocity pipelines, the per-parity solve
  groups, the integrate group and the pass-constant group and upload, and encodes the solve phase
  from a per-step input record, through an ordered list of pre-passes (each with its own pipeline,
  layout and group) and a list of per-colour primal passes (pipeline and args slot). As of
  2026-12-28, [GpuSolver3D.step](../src/avbd3d/gpu/solver.ts) can run one to eight
  `contactTrials` on a single detection for fixed storage, discrete rigid bodies and no joints.
  The caller supplies copy scratch for one body buffer and one contact buffer. The allocation
  remains valid across topology changes. As of 2026-12-28, [the rigid broadphase and
  narrowphase](../src/avbd3d/gpu/wgsl-collision.ts) emit at most one manifold per unordered
  pair and pack the points from offset zero. The trial copies at most 15 points per possible
  pair, bounded by the contact buffer size. The four-bit count covers reused contacts too.
  Geometry with multiple manifolds per pair retains the full-copy path. A compute pass
  can drive kinematic velocities before each solve and sample the response after it. Only the
  final solution reaches the next step. See [the equivalence test](../tests-gpu/contact-trials.gpu.test.ts).
  Since PR 6
  (2026-12-03) it holds a [`CollisionStage3D`](../src/avbd3d/gpu/collision-stage.ts) that owns the
  broadphase, contacts, args, refs and sensor-preparation layouts, their pipelines (the native-sensor
  narrowphase and preparation among them) and bind groups, and encodes the collision phase (frame
  reset, then the installed backend or the built-in broadphase, narrowphase or manifold reuse, the
  contact arguments and sensor preparation) from a per-step input record; the args kernels it owns
  include `argsColors`, which the topology encode takes from it. The remaining CPU scene, the
  broadphase configuration and statics upload, `writeParams`, the phase passes, the installed
  backend's ownership and the capacity policy (colour cap, rounds, fixed colours) stay in
  `GpuSolver3D`. Since STE-3695 (2026-12-03) an opt-in
  [`OverflowGuard3D`](../src/avbd3d/gpu/overflow-guard.ts) (`overflowGuard: 'count' | 'hold'`, its
  own module and five-binding group) runs after the collision phase and after the solve: it counts
  steps whose collision overflowed pair, manifold or contact storage in counter words 11 to 13 and,
  holding, writes the bodies' and joints' records back as the step found them. `addBodies` on
  adaptive storage sizes pairs, manifolds and contacts from the batch's overlapping pairs
  ([`overlap-estimate.ts`](../src/avbd3d/gpu/overlap-estimate.ts)); `adapt` scales the demand an
  upstream overflow hid. The World turns the guard on (`'hold'` adaptive, `'count'` fixed). Since
  STE-3729 (2026-12-04, source `main` at `c207236` plus the `ste-3729-held-step-determinism` branch) an
  opt-in `'rewind'` (`World.create({ contactOverflowGuard: 'rewind' })`; adaptive storage; with sleep
  since the `ste-3729-rewind-sleep` branch, below)
  holds as `'hold'` does and also gives back the colour state (saved after collision, before the
  colouring that starts from it) and the contact half the held step wrote (last step's half copied over
  it by a second module with one group per parity, one dispatch made indirectly with workgroups the latch
  writes, none unless held; its first thread sets the counts back). Eight bindings in the guard group,
  five in the rewind group; `'hold'` and `'count'` compile the text they did. Since 2026-12-04 (lead
  decision, STE-3729, source `main` at `587bd24` plus the `ste-3729-rewind-default` branch) the World's
  default on adaptive storage without sleep is `'rewind'`; with sleep it took `'rewind'` when asked for
  since the `ste-3729-rewind-sleep` branch (the sleep stage's end module then keeps S_FELL through a held
  step, and its island-edge passes return on one; `'hold'` compiles the text it did), and since the
  `ste-3729-sleep-rewind-default` branch (2026-12-04, lead decision, source `main` at `0618adf`) it is
  the sleep World's default too. Fixed storage keeps `'count'`, and `contactOverflowGuard: 'hold'` makes
  what the default made before. Since D1-3 (2026-12-03, STE-3654, [DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md)
  §2) a `GpuSolver3D` built from a reference holding `Particle`s reserves a particle region in
  the body buffer (`maxParticles` slots from `particleBase`, a multiple of 256, at the top of
  `bodyCapacity`; rigid bodies keep `0 .. bodyCount`); its `TopologyStage` compiles a
  rigid-first histogram so each colour has a rigid part (the colour starts, all the unchanged
  `primal` sees) and a particle part, `argsColors` writes a second triple per colour at
  `IA_PCOLOR`, and `SolveStage3D` appends `primalParticles` ([`wgsl-particles.ts`](../src/avbd3d/gpu/wgsl-particles.ts),
  same layouts) to its primal-pass list. Rigid-only solvers compile, make and write what they
  did before. Since D1-5 (2026-12-03, STE-3654, §5) a particle collides as a sphere of its radius
  with rigid boxes, spheres and hulls, never with another particle: a particle solver's
  `CollisionStage3D` compiles the particle variants of the broadphase (`makeBroadphaseWGSL(true)`:
  the sphere test, and no pair of two particles is emitted) and of every contacts module it uses
  (`makeParticleContactsWGSL(hulls, sensors, witness)`, the same composition as the box witness),
  collision is dispatched over the block slots, the particles' radii size the grid, and
  `primalParticles` gathers the contact rows (normal and friction) through the shared
  `CONTACT_EVAL_WGSL`; the rigid side, the dual and the warm start are the rigid code, unchanged.
  `readContactList` reports a particle contact with the particle's slot as `a`; the raycast skips
  particles; contact events never report them (particle slots are unwatched). Particle solvers
  refuse a custom contacts module and collision backends (SDF). Since D1-4 (2026-12-03,
  STE-3654, §3) a reference's `DistanceConstraint`s are `T_DISTANCE` records in the joint table
  (creation order with the joints and springs), and the solver picks the solve module from the
  reference at construction: rigid-only solvers the one they had; with distance elements on
  particles and the world only, one whose `warmStartJoints` and `dual` also handle them (the
  rigid `primal` text unchanged); with an element on a rigid body, also `addJoint`'s distance
  branch (`addDistance`). `primalParticles` always has the particle side. A custom solve module
  refuses distance elements. Since D1-6 (2026-12-03, STE-3654, §4) a `GpuSolver3D` made with
  `maxTargets > 0` holds a [`TargetStage3D`](../src/avbd3d/gpu/targets.ts): the storage makes a
  `targets` buffer (64-byte records, two poses) and an internal `target links` buffer, and the
  stage puts two entry points of [`wgsl-targets.ts`](../src/avbd3d/gpu/wgsl-targets.ts) (its own
  four-storage-buffer layout and group) among the solve stage's pre-passes: `applyTargets` at the
  front and `moveTargetAnchors` just after `warmStartJoints`. Each step they interpolate every
  linked target by the fraction in `Params.pad1`; `applyTargets` writes linked fixed bodies'
  velocities and teleported targets' world anchors (`rA`) before `warmStartJoints`, and
  `moveTargetAnchors` the anchors of targets that moved by an ordinary write after it has taken
  `C(x⁻)`, so the step closes the motion (DEFORMABLES_DESIGN §4 corrections); the host writes
  poses (`writeTargets`) and links (`linkTarget`) with queue writes and never reads either back.
  Solvers without targets make, compile, write and encode what they did before. Since D1-7
  (2026-12-03, STE-3654, §9) the public `World` exposes them: `World.create({ maxParticles,
  maxTargets })` builds the solver with that region (`bodyCapacity` grows to the region's top;
  `distanceElements: true` compiles the distance code up front, as no reference holds one) and that
  many target records; [`particles.ts`](../src/lib/particles.ts) holds the `ParticleSet`,
  `DistanceConstraints`, `Attachment` and `Target` handles, which `World.flush` turns into the
  solver's host-side writes (`writeParticleSlots`, `releaseParticleSlots`, `setParticleCount`,
  `setParticleMass`, `appendDistances`, `setDistanceStiffness`, `appendParticleJoints`,
  `writeTargets`, `linkTarget`, `unlinkTarget`); no WGSL changed. Since D2-1 (2026-12-03, STE-3655)
  `World.addTargets` makes a `TargetGroup` of contiguous target records that `World.writeTargetPoses`
  writes as one range (one `writeTargets` call, one upload per step in which the group was set;
  packing of 7-number poses and column-major matrices in [`target-poses.ts`](../src/lib/target-poses.ts)),
  and `TargetStage3D.write` packs poses into its host copy with no allocation per pose; no WGSL
  changed. Since STE-3690 (2026-12-03, source on branch `ste-3690-host-cost`) a group's per-frame
  writes (a set, and the hold in the step after one) are staged (`GpuSolver3D.stageTargets`,
  internal) and `writeTargetPoses` ends with `uploadStagedTargets`: one `writeBuffer` per run of
  adjacent staged records, so a crowd of skeletons in consecutive groups is one upload a step, not
  one per group. A group's placement and single targets' writes still upload at once; `step()`
  uploads anything still staged before it encodes. The records and GPU state are bit-identical
  (`tests-gpu/target-uploads.gpu.test.ts`); a World with no group or one group writes what it did. Since D2-2 (2026-12-03, STE-3655, SKELETON_COUPLING_DESIGN §5.1) the target pass has a
  third link kind, `LINK_PARTICLE` (a pin): `applyTargets` gives a linked particle of mass 0 the
  velocity that lands it on the target's pose applied to its point at the end of the step (a
  teleport sets it there at rest), and `warmStartBodies` moves it as a kinematic body; only the
  targets module's WGSL changed (compiled only with targets). `linkTarget` takes `{ particle }` (a
  region slot of mass 0), and `World.attach` makes pins (`stiffness: 'pin'`: `setParticleMass(k, 0)`
  then `linkTarget`, no joint) and batches of particles as one `Attachment`. Since D2-3 (2026-12-03,
  STE-3655, SKELETON_COUPLING_DESIGN §5.2-5.3) skinned links: `linkSkin` writes a head record
  (`LINK_SKINNED_PIN` or `LINK_SKINNED_ANCHOR`) and its `LINK_INFLUENCE` records (two influences
  each) in one run of the `target links` buffer (same 12-word stride, no new binding or descriptor
  row), and the stage switches both passes to a skinned variant of the targets module
  (`makeTargetsWGSL(true)`) at the first; the pass blends up to four interpolated targets for a pin
  or a world anchor and skips influence records. A solver without a skinned link compiles the D2-2
  module text (`targetsWGSL`; changed once, STE-3655, 2026-12-03, to normalise its interpolated rotation; hash pinned in `tests/gpu-targets.test.ts`); `World.attach`
  takes a `Skin` and calls `linkSkin`. Since D2-6 (2026-12-03, STE-3655, SKELETON_COUPLING_DESIGN §7.2)
  `World.bindSkeleton` returns a [`SkeletonBinding`](../src/lib/skeleton-binding.ts), a host-only
  composition of the public calls above (`addTargets`, `TargetGroup.setMatrices`, `addCapsule`/`addSphere`/
  `addBox` with `Target.drive`, `attach` with a target or a `Skin`) over a Three.js `Skeleton`; it adds
  no solver call, WGSL, buffer or descriptor row. [`ParticleMesh`](../src/lib/mesh.ts)
  draws the region from the body buffer. A World made without either option makes, compiles,
  writes and dispatches what it did before (fake-device fingerprint against `main`,
  `tests/world-particles.test.ts`). Since STE-3340 (2026-12-03, [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md)
  §3.3, D2-4) a body may be a capsule (`SHAPE_CAPSULE = -2` in `angVel.w`; see [Capsules](#capsules)):
  the first capsule selects the `CollisionStage3D` contacts module with
  [`wgsl-capsule.ts`](../src/avbd3d/gpu/wgsl-capsule.ts) compiled in (`makeCapsuleContactsWGSL(hulls,
  sensors, witness, particles)`, the same composition as the box witness and particle variants), and
  the World's raycasts switch to `makeRaycastWGSL(true)`; the broadphase, the solve module, the
  layouts and the buffers are unchanged (a capsule is its bounding box to the broadphase), and a
  solver or World that never has a capsule compiles, makes, writes and dispatches what it did before
  (fake-device fingerprints against `main` at `46a00a8`, `tests/capsule-variant.test.ts`). The CPU
  reference gains [`ref/capsule.ts`](../src/avbd3d/ref/capsule.ts), used only by scenes that make a
  `Capsule`. Since D2-5 (2026-12-03, STE-3655, SKELETON_COUPLING_DESIGN §3.4; see
  [Speculative particle contacts](#speculative-particle-contacts-d2-5-2026-12-03-ste-3655)) a particle
  solver's first step with `params.particleContactDistance > 0` makes `CollisionStage3D` recompile the
  broadphase (`makeBroadphaseWGSL(true, true)`) and every contacts module (`speculative` over the same
  hull, sensor, witness and capsule composition) for the solver's life; the distance rides in
  `Params.up.w` (written 0 before), and `uploadStatics` widens the grid cells by it while a small fixed
  rigid body is in the grid. No binding, layout, buffer, solve, particle or reference text changes, and a
  solver or World that never sets it compiles, makes, writes and dispatches what it did (fake-device
  fingerprints against `main` at `caf203c`, taken again at `2027347` when it was merged in,
  `tests/speculative-variant.test.ts`). Since STE-3702 (2026-12-04, source branch `ste-3702-hull-contact` from
  `main` at `b46c55f`, measured at `3d64f44`) `hullVertexContacts` (`GpuSolverOptions`, `WorldOptions`; opt-in until
  2026-12-04, then on by default: `layout.ts` `HULL_VERTEX_CONTACTS`, lead-authorised, source branch
  `ste-3702-default-guard-hull-vertices` from `main` at `98fca7d` plus `ste-3703-guard-warm-start-and-particles`) makes
  `CollisionStage3D.contactsCode` pass every contacts module that holds the hull narrowphase (plain, native-sensor,
  witness, particle and capsule compositions) through `hullVertexContactsWGSL`
  ([`wgsl-hull-vertices.ts`](../src/avbd3d/gpu/wgsl-hull-vertices.ts)), which extends `hullFaceContact`'s kept
  points in place; nothing else changes, and a solver or World with `hullVertexContacts: false` compiles what it did
  before (the contacts modules' hashes pinned in `tests/box-witness-variant.test.ts`;
  `tests/hull-vertices-variant.test.ts`). Absent with a custom contacts module, it is off (true is refused there).
  Since STE-3343 WC-12 (2026-12-04, source branch `ste-3343-wc12-speculative` from `main` at `66b31bb`, merged with
  `bff294c`) a solver's first step with `params.ccdMinSpeed > 0` makes `CollisionStage3D.useCcd` remake the broadphase
  and every contacts kernel (and the witness narrowphase if on) through `ccdBroadphaseWGSL` and `ccdContactsWGSL`
  ([`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts)): text rewrites over the current particle, speculative, geometry,
  self-collision, hull, sensor and capsule composition, each anchor matched once or the rewrite throws. The threshold
  rides in `Params.fineGrid.w` (written 0 before); no binding, layout, buffer, solve or reference text changes, and a
  solver or World without it compiles what it did (the module pins above pass unedited; checked again against `main`
  at `ba29914` on every module of 16 fake-device World scenarios; `tests/ccd-variant.test.ts`;
  [Continuous collision](#continuous-collision-first-slice-wc-12-2026-12-04-ste-3343)). Since STE-3760 (2026-12-06,
  source `main` at `5160081` plus the `ste-3760-ccd-dynamic` branch) an opt-in `ccdDynamic` passes those two results
  through `ccdDynamicBroadphaseWGSL` and `ccdDynamicContactsWGSL`
  ([`wgsl-ccd-dynamic.ts`](../src/avbd3d/gpu/wgsl-ccd-dynamic.ts)), which pad a pair of dynamic bodies too; without
  it both are the CCD text unchanged at that stage.
  **Convex sweeps** (STE-4492, 2026-12-31, `7f8182b4`). Once CCD is active,
  [`relativeReachWGSL`](../src/avbd3d/gpu/wgsl-ccd-dynamic.ts) runs after the particle broadphase
  rewrites. [`convexContactsWGSL`, `convexCompoundWGSL` and `convexEmitWGSL`](../src/avbd3d/gpu/wgsl-ccd-convex.ts)
  extend the native and staged paths. For hulls or `ccdDynamic`, `SolveStage3D.useImpactPatches`
  specializes the built-in dual with `impactDualWGSL`, including direct and split iterations.
  The dispatch order stays the same.
  **Rotating pairs** (STE-3746, 2027-01-01, `dc0bf553`). With [`ccdRotation`](#angular-ccd),
  the broadphase bounds centre travel separately from rotation. The contact kernels test intermediate
  poses and mark the resulting rows. The solve kernel measures their separation in the
  moving face's frame. Boxes use the same impact dual. Since STE-4496 (2027-01-01, `989d0429`),
  [round sweeps](../src/avbd3d/gpu/wgsl-ccd-round.ts) also supply capsule and sphere contacts.
  The solver follows a capsule's side or uses the incoming tangent at a point impact.
  On devices with 256-lane workgroups, [`turnChildren`](../src/avbd3d/gpu/wgsl-ccd-children.ts)
  handles fast compound pairs between `geometryContacts` and `stagedArgs` (`42b0b8a9`).
  Since WC-13 slice 2 (2026-12-04, source branch `ste-3343-wc13-ccd-geometry` from `main` at `578b71c`, merged with
  `e377947`) `useCcd` also remakes `geometryContacts` and `emitStaged`, when the World has them, through
  `ccdGeometryWGSL` and `ccdEmitStagedWGSL`: meshes, heightfields and compounds get the same speculative contacts,
  and dynamic compounds sweep. Without `ccd` both compile what they did.
  Since STE-3723 (2026-12-04, source branch `ste-3723-particle-margin` from `main` at `3bea34a`) opt-in
  `particleMarginFraction` (`GpuSolverOptions`, `WorldOptions`; particle solvers only) makes `CollisionStage3D` pass
  every contacts module it compiles (after `hullVertexContactsWGSL`) and both `emitStaged` variants through
  `particleMarginWGSL` ([`wgsl-particle-margin.ts`](../src/avbd3d/gpu/wgsl-particle-margin.ts)), which replaces the
  normal row's `+ params.contactMargin` with a per-pair margin (`particlePairMargin`: capped at the fraction of a
  particle's radius when exactly one body is a particle) and appends that function with the fraction as a constant;
  no binding, layout, buffer, Params word or solve module changes, and a solver or World without it compiles what it
  did (`tests/particle-margin-variant.test.ts`; the default Worlds' fingerprints in `tests/capsule-variant.test.ts`).
  Since STE-3658 D5 slice 3 (2026-12-05, source branch `ste-3658-tet-contact` from `main` at `fa8b99e`) opt-in
  `particlePairMarginFraction` (`GpuSolverOptions`, `WorldOptions`) goes through the same `particleMarginWGSL` sites:
  `particlePairMargin` then also caps a pair of two particles at the fraction of the smaller radius (with both options
  one function carries both constants); absent, every text is what it was (`particleMarginFraction` alone pinned to
  main's text in `tests/particle-margin-variant.test.ts`). `addTets({ collide })` adds no module: it uses the
  self-collision broadphase (`setSelfCollision`) and the no-collide list (`excludeParticlePairs`, one entry per pair
  sharing a tet, tied to that tet's slot). No binding, buffer or dispatch; bind groups stay at 8 storage buffers.
  Since STE-3764 (2026-12-05, source `main` at `a6600de` plus the `ste-3764-release-sliding-anchors` branch, merged
  with `main` at `2cb5adf`) opt-in `releaseSlidingAnchors` (`GpuSolverOptions`, `WorldOptions`) makes
  `CollisionStage3D` pass the first contacts module and every one `contactsCode` composes, last (after the CCD,
  particle-CCD, hull-vertex and particle-margin rewrites), through `releaseSlidingAnchorsWGSL`
  ([`wgsl-release-sliding-anchors.ts`](../src/avbd3d/gpu/wgsl-release-sliding-anchors.ts)): two lines after the
  narrowphase's stick warm start, `copyContacts`' C(x-) made a `var` with a release block, and `slidingAtCone`
  appended. Each anchor is found once or the rewrite throws. Since STE-3764 slice 2 (2026-12-05, source `main` at
  `c74f42a` plus the `ste-3764-geometry-release` branch) `emitCode` passes `emitStaged` (meshes, heightfields,
  compounds) last, after the CCD and particle-margin rewrites, through `releaseSlidingAnchorsEmitStagedWGSL`: two lines
  after its stick warm start and, in the compound variant, a release block in its reuse branch (`reuse >= 0`) after
  `pen = k.pen;`. `geometryContacts` only stages this step's points (no warm start) and is not rewritten; the SDF backend is not. No binding, layout, buffer, Params word or solve module changes; without it every module is the
  default's byte for byte (`tests/release-sliding-anchors-variant.test.ts`;
  [Release sliding anchors](#release-sliding-anchors-opt-in--2026-12-05-ste-3764)).
  Since STE-3653 (2026-12-04, source branch `ste-3653-split-iterations` from `main` at `bfee84a`) opt-in
  `particleIterations` (`WorldOptions`, `World.particleIterations`, `GpuSolver3D.particleIterations`; particle solvers
  only) changes only `SolveStage3D.encode`: with a count unequal to `iterations` the loop runs the larger, an
  iteration past the rigid count encodes the particle primal passes and `dualParticleRows`, one past the particle
  count the rigid primal, the rigid sparse tail and `dualRigidRows`. The two duals
  ([`wgsl-split-iterations.ts`](../src/avbd3d/gpu/wgsl-split-iterations.ts)) update only the rows with a dynamic body
  of that iteration's kind; they live in a second module made from the current solve module's text plus that WGSL,
  lazily at the first unequal step and again after a recompile. No binding, layout, buffer or Params word changes;
  equal, absent or null counts encode the default calls and compile nothing new (`tests/split-iterations-variant.test.ts`).
  Since STE-3690 (2026-12-03, D1 and D2 of
  [SLEEPING_AND_DISPATCH_DESIGN](SLEEPING_AND_DISPATCH_DESIGN.md) §7) two opt-in solver options
  change only the solve phase's primal encoding: `directPrimal` makes `SolveStage3D` compile a
  direct variant of each primal pass (`primalDirect`, `primalParticlesDirect`, in their own
  modules) and `GpuSolver3D.readCounters` also read the colours' dispatch arguments, from which
  later steps dispatch those variants directly; `skipRigidPrimal` leaves the rigid primal out of a
  particle solver none of whose rigid bodies has mass. Both are off by default on a `GpuSolver3D`, and off, nothing is
  compiled, written, read or encoded differently; a World turns both on by default since 2026-12-11
  ([Dispatch options](#dispatch-options-opt-in--2026-12-03-ste-3690)).
  Since STE-3336 (2026-12-03) hinges are `T_HINGE` records in
  the joint table, solved by a variant of the solve module (`solveWGSLFor(distance, true)`, the
  hinge text inserted only when enabled: `warmStartJoints`, the joint rows and the dual branch to
  it, and the joint's own functions). A `GpuSolver3D` whose reference holds a [`Hinge`](../src/avbd3d/ref/hinge.ts)
  compiles it at construction; one without compiles the module it did before, and its first
  `appendHinges` recompiles the solve stage's warm-start, primal, dual and velocity pipelines on the
  variant (`SolveStage3D.recompile`, adopting them only once all are made), the native-sensor ones
  too where those exist, and with `directPrimal` its direct variant. No binding, buffer or record stride changed. A custom solve module refuses
  hinges. Since STE-3338 (2026-12-04, source `main` at `b6cc865` plus the `ste-3338-position-motor` branch) a
  hinge with a position motor compiles the hinge variant through
  [`wgsl-hinge-servo.ts`](../src/avbd3d/gpu/wgsl-hinge-servo.ts), a text rewrite of named lines in
  `warmStartHinge`, `addHingeRows` and `dualHinge` (before the strain limit and the joint tuning): a
  reference holding one compiles it at construction, otherwise the first `appendHinges` or
  `setHingeServo` that brings one recompiles what `appendHinges` does (`enableHingeServo`). A solver
  whose hinges have none compiles byte-identical modules, and the servo adds no buffer, binding or
  stride (the motor's four record words; [Position motors](#position-motors-servo-on-hinges-ste-3338-current-source-2026-12-04)).
  Since STE-3339 (2026-12-29, `main` at `da786a9f` plus the `ste-3339-slider` branch) sliders are `T_SLIDER` records in the
  same table: [`wgsl-slider.ts`](../src/avbd3d/gpu/wgsl-slider.ts) adds their functions and one branch each in
  `warmStartJoints`, `addJoint` and `dual` to whichever solve module the solver has, the native-sensor one included
  (`enableSliders`, on the first `appendSliders` or a reference holding a [`Slider`](../src/avbd3d/ref/slider.ts)). A
  solver without one compiles byte-identical modules, and it adds no buffer, binding or stride ([Sliders](#sliders-ste-3339-2026-12-29)). Since STE-3697 (2026-12-03) an opt-in `joints` tuning compiles every
  solve module the solver makes (the hinge variant and the native-sensor ones too) through
  [`wgsl-joint-tuning.ts`](../src/avbd3d/gpu/wgsl-joint-tuning.ts), a text rewrite of named joint
  lines; without it the modules are byte-identical ([Joint tuning](#joint-tuning-opt-in--2026-12-03-ste-3697)).
  Since STE-3696 (2026-12-03, source `main` at `9c8c62b` plus the `ste-3696-body-frame-inertia` branch) an
  opt-in `bodyFrameInertia` compiles every solve module the solver makes (hinge, swing-twist, native-sensor
  and direct variants, after the joint tuning) through [`wgsl-body-inertia.ts`](../src/avbd3d/gpu/wgsl-body-inertia.ts),
  a second text rewrite of named lines in `accumulate` and `warmStartBodies`; without it every module, write,
  layout and dispatch is what `9c8c62b` made ([Body-frame inertia](#body-frame-inertia-opt-in--2026-12-03-ste-3696)).
  Since STE-3701 (2026-12-04, source `main` at `e3e305c` plus the `f32-origin-precision` branch) an opt-in
  `positionPrecision` compiles every solve module (after the body-frame inertia rewrite) and the particle primal
  through [`wgsl-position-precision.ts`](../src/avbd3d/gpu/wgsl-position-precision.ts), a third text rewrite of
  named lines. Dynamic bodies' sub-ulp position part lives in `inertialPos.xyz`, and during a step in `vel.xyz` and
  `angVel.xyz` (restored by `updateVelocities`), so no buffer, binding or dispatch is added. Without it every
  module is unchanged ([Position precision](#position-precision--2026-12-04-ste-3701)). Since the
  `ste-3701-bending-precision` branch (2026-12-04, source `main` at `f7a7491`) a solver with bending elements
  takes `'compensated'` unless `'f32'` is given: `enableBending` (and `enableAero`, through it) passes it to the
  recompile it already does, so a World without bending or aero compiles exactly what it did.
  Since STE-3702 (2026-12-04, source `main` at `2e6641e` plus the `ste-3702-light-bodies-and-friction-1-nonfinite` branch)
  `stability.updateGuard` compiles every solve module (last, after the position-precision rewrite) through
  [`wgsl-stability.ts`](../src/avbd3d/gpu/wgsl-stability.ts), a fourth text rewrite of named lines in `finishBody`
  and `warmStartBodies`, and the particle primal through `stabilityParticlesWGSL` (STE-3703); its default is
  `layout.ts` `BODY_UPDATE_GUARD`, on since 2026-12-04 (lead-authorised; source branch
  `ste-3702-default-guard-hull-vertices` from `main` at `98fca7d` plus `ste-3703-guard-warm-start-and-particles`).
  With `updateGuard: false` every module, write, layout and dispatch is what it was before
  ([Update guard](#update-guard-on-by-default--2026-12-04-ste-3702)). The same rewrite (source: the
  `ste-3702-light-bodies-and-friction-2-launch` branch, 2026-12-04) holds the opt-in `stability.trustRegion` (more lines
  after `finishBody`'s update) and `stability.contactPenaltyMass` (`dualManifold`'s ramp capped per pair); neither adds
  a buffer or binding ([Trust region](#trust-region-and-contact-penalty-cap-opt-in--2026-12-04-ste-3702)).
  Since STE-3698 (2026-12-04, source `main` at `fabd74a` plus the `ste-3698-free-spin` branch) an opt-in `exactSpin`
  compiles every solve module (last, after the stability rewrite) through
  [`wgsl-exact-spin.ts`](../src/avbd3d/gpu/wgsl-exact-spin.ts), a rewrite of `updateVelocities`' angular velocity line;
  without it every module is unchanged ([Exact spin](#exact-spin-opt-in--2026-12-04-ste-3698)).
  STE-4280 (2026-12-28, `6a911361` plus `feat/ste-4280-small-spin`) updates this same
  opt-in path to form its vector part from the difference of sign-aligned poses.
  Since STE-3761 (2026-12-05, source `main` at `795bb7b` plus the `ste-3761-moving-support` branch) an opt-in
  `startAtRestMovingSupport` makes the `warmStartBodies` pipeline alone from a module of its own,
  [`wgsl-moving-support.ts`](../src/avbd3d/gpu/wgsl-moving-support.ts)'s rewrite of its rest test in the module the
  solver would use; its integrate layout gains adjacency (5) and manifolds (8), read-only (four storage buffers), and
  its group is made per contact parity in `SolveStage3D.bind`. Without it every module, layout and group is unchanged
  ([Moving support](#moving-support-opt-in--2026-12-05-ste-3761)). Since STE-3773 (2026-12-08, source `main` at
  `ed3fa12` plus the `ste-3773-moving-support-default` branch) it is on by default in the World (every World makes
  `warmStartBodies` from its own module, with that group); `startAtRestMovingSupport: false` compiles and binds what
  the World did before. `GpuSolverOptions.startAtRestMovingSupport` stays off by default.
  Since STE-3773 (2026-12-06, source `main` at `6b2fbc1` plus the `ste-3773-start-at-rest` branch) World
  `startAtRest: 'rigid'` (`GpuSolverOptions.startAtRestRigidOnly`) likewise makes the `warmStartBodies` pipeline alone
  from a module of its own, [`wgsl-rest-start.ts`](../src/avbd3d/gpu/wgsl-rest-start.ts)'s rewrite of its slow test
  (the line before the rest test, so the two rewrites compose into one module); layout and group are the default's.
  Without it every module, layout and group is unchanged ([Start at rest](#start-at-rest-world-option--2026-12-06-ste-3773)).
  Since STE-4395 (2026-12-29, source `main` at `a0b8d587` plus the `ste-4395-rest-rule` branch) World
  `startAtRestHeldUp: true` (`GpuSolverOptions.startAtRestHeldUp`) likewise makes the `warmStartBodies` pipeline alone from
  a module of its own, [`wgsl-rest-support.ts`](../src/avbd3d/gpu/wgsl-rest-support.ts)'s rewrite of the same slow test;
  its integrate layout gains contacts (4), adjacency (5) and manifolds (8), which it only reads (five storage buffers),
  and its group is made per contact parity. Without it every module, layout and group is unchanged
  ([Rest start only where held up](#rest-start-only-where-held-up-opt-in--2026-12-29-ste-4395)).
  Since STE-3657 (2026-12-11, branch `ste-3657-strand-viewer`) World `particleGuess: 'inertial'`
  (`GpuSolverOptions.inertialParticleGuess`) likewise makes the `warmStartBodies` pipeline alone from a module of its
  own, [`wgsl-particle-guess.ts`](../src/avbd3d/gpu/wgsl-particle-guess.ts)'s added line after its adaptive weight (the
  line before the rest-start and moving-support rewrites, so all three compose into one module; with the World's default
  moving support, that module gains the line); layout and group are the default's. Without it every module, layout and
  group is unchanged ([Particle initial guess](#particle-initial-guess-world-option--2026-12-11-ste-3657)).
  Since STE-3748 (2026-12-04, source `main` at `fcccd86` plus the `ste-3748-rotating-compaction` branch) an opt-in
  `rotatingCompaction` compiles the topology module with colour compaction's priority re-hashed by the step number
  (`makeTopologyWGSL`'s eighth argument) and keeps the colour adaptation at 8 Jones-Plassmann rounds or more; without
  it the module and the adaptation are unchanged ([Colour compaction](#colour-compaction-opt-in--2026-12-04-ste-3748)).
  Since the STE-3696 follow-on (2026-12-04, source `main` at `e427901` plus the `ste-3696-gyro-damping` branch) an
  opt-in `gyroscopicMidpoint`, with `bodyFrameInertia` only, compiles every solve module through
  [`wgsl-gyroscopic-midpoint.ts`](../src/avbd3d/gpu/wgsl-gyroscopic-midpoint.ts) right after the body-frame inertia
  rewrite, swapping its one `gyroscopicSpin` call; without it every module is unchanged
  ([Gyroscopic midpoint](#gyroscopic-midpoint-opt-in--2026-12-04-ste-3696-follow-on)).
  Since STE-3739 (2026-12-04, source `main` at `619cd06` plus the `ste-3739-deep-pushout` branch) an opt-in
  `deepContacts` compiles every solve module and the particle primal (last, after the stability and exact-spin rewrites) through
  [`wgsl-deep-contacts.ts`](../src/avbd3d/gpu/wgsl-deep-contacts.ts), a fifth text rewrite: `evalContact`'s normal
  row and three constants before it. Without it every module is unchanged, and it adds no buffer, binding or pass
  ([Deep contacts](#deep-contacts-opt-in--2026-12-04-ste-3739)).
  Since STE-3763 (2026-12-05, source `main` at `5bf4740` plus the `ste-3763-friction-reset` branch) an opt-in
  `frictionPenaltyReset` compiles every solve module (last, after the deep-contacts rewrite) through
  [`wgsl-friction-reset.ts`](../src/avbd3d/gpu/wgsl-friction-reset.ts), a rewrite of `dualManifold`'s stick update that
  adds an else branch; without it every module is unchanged, and it adds no buffer, binding or pass
  ([Friction penalty reset](#friction-penalty-reset-opt-in--2026-12-05-ste-3763)).
  Since STE-3762 slice 2 (2026-12-05, source `main` at `5bf4740` plus the `ste-3762-gpu-step-start-arms` branch) an
  opt-in `stepStartArms` compiles every solve module and the particle primal (last, after the deep-contacts and friction-reset rewrites)
  through [`wgsl-step-start-arms.ts`](../src/avbd3d/gpu/wgsl-step-start-arms.ts): `evalContact`'s lever arms at the
  step-start rotation. Without it every module is unchanged, and it adds no buffer, binding or pass
  ([Step-start lever arms](#step-start-lever-arms-opt-in--2026-12-05-ste-3762)).
  Since STE-3768 (2026-12-05, source `main` at `3ba2acc` plus the `ste-3768-clash-parallel` branch) an opt-in
  `clashFallback: 'parallel'` compiles every solve module and the particle primal (last, after the step-start-arms
  rewrite) through [`wgsl-clash-parallel.ts`](../src/avbd3d/gpu/wgsl-clash-parallel.ts).
  The original variant sent every chunk to a separate workgroup. As of STE-4435 (2027-01-02),
  small clashing rigid and mesh particle buckets use ordered chunks with the same launch arguments.
  This adds no buffer, binding or pass. Since 2026-12-06 `'parallel'` is the default and `'serial'` the option ([Clashing-colour fallback](#clashing-colour-fallback-opt-in--2026-12-05-ste-3768)).
  Also since STE-3697 (2026-12-03) a ball joint with swing-twist limits is a `T_SWING_TWIST`
  record in the same table, solved by a second variant built the same way
  (`solveWGSLFor(distance, hinge, sensorProof, true)`; the angle helpers the hinge text shares are
  inserted once when either is on): a reference holding a [`SwingTwist`](../src/avbd3d/ref/swing-twist.ts)
  compiles it at construction, otherwise the first `appendSwingTwists` recompiles every pipeline
  `appendHinges` does (through the joint tuning, when set), and a solver with both compiles one
  module holding both. A World that never adds a limited ball joint compiles byte-identical modules
  to `main` at `349c626` and makes, writes and dispatches what it did (`tests/world-swing-twist.test.ts`,
  the fake-device fingerprints of `tests/world-particles.test.ts` unedited). A custom solve module
  refuses them. Since STE-3653 D3-2 (2026-12-03) a distance element may carry an opt-in one-sided
  strain limit in its own record (lane y, no new buffer, binding or stride): a solver whose reference
  holds a limited `DistanceConstraint` compiles the solve module (after the hinge and swing-twist
  variants, before the joint tuning) and the particle primal through
  [`wgsl-strain-limit.ts`](../src/avbd3d/gpu/wgsl-strain-limit.ts), a rewrite of named lines;
  otherwise the first `appendDistances` with a `limit` recompiles them (`enableStrainLimits`, through
  `SolveStage3D.recompile`, which adopts nothing until every pipeline is made). Solve and topology
  bind groups stay at 8 storage buffers. A World or solver with no limited element compiles
  byte-identical modules and makes, writes and dispatches what `main` at `21b1526` did
  (`tests/strain-limit.test.ts` pins those fingerprints; [Strain limits](#strain-limits-d3-2-2026-12-03-ste-3653)).
  Since STE-3653 D3-3/D3-4 (2026-12-03) a joint-table record may have **four endpoints**: a quadratic
  bending element (`T_BEND`) on four particles, its third and fourth particles in `restStart.xy`
  (no new buffer, binding or stride). A solver whose reference holds a `QuadraticBending`, or at its
  first `appendBends` (`enableBending`), compiles three rewrites of named lines from
  [`wgsl-bending.ts`](../src/avbd3d/gpu/wgsl-bending.ts): the solve module (warm start and dual, after
  the strain limit, before the joint tuning), the particle primal (the element's rows), and the 3D
  topology kernels (`endpoints4`: count, fill and colour over every endpoint of a record; a body's
  neighbour index covers entry e / 3 and its (e % 3)-th other endpoint), which `TopologyStage.recompile`
  adopts; the adjacency buffer is then sized for four entries a joint slot (the descriptor's optional
  `jointArity` capacity, absent: 2). Refused with fixed storage, islands, sleep (their kernels read two
  endpoints a joint) or a custom solve module. Solve and topology bind groups stay at 8 storage
  buffers. With no bending element every module and buffer size is byte-identical to `main` at
  `967ed50` (`tests/bending.test.ts` checks the cloth fingerprint pinned there; the existing
  fingerprints are unedited) ([Bending](#bending-d3-3-and-d3-4-2026-12-03-ste-3653)).
  Since STE-3653 D3-5 (2026-12-04, branch `ste-3653-aero` from `main` at `5ae4d68`) a record may have
  **three endpoints**: an aerodynamic triangle (`T_AERO`), its third particle in `restStart.x`
  (`restStart.y` −1). It is an external force, not a constraint: no λ, no penalty; warm start and dual
  skip it. A solver whose reference holds an `Aero`, or at its first `appendAeros` (`enableAero`),
  compiles the bending variants (for the four-endpoint topology) and two more rewrites of named lines
  from [`wgsl-aero.ts`](../src/avbd3d/gpu/wgsl-aero.ts): the particle primal (the element's rows, with the
  wind and gusts at its centroid) and the topology's `endpoints4` (a `T_AERO` record's three particles).
  The wind is the solver's existing `wind`/`gust` parameters plus a new `windZ` (default 0, written to a
  word that was already 0). Solve and topology bind groups stay at 8 storage buffers. With no aero
  element every module and buffer is byte-identical to `main` (`tests/aero.test.ts` checks the cloth
  fingerprint pinned on `967ed50`) ([Aerodynamics](#aerodynamics-d3-5-2026-12-04-ste-3653)).
  Since STE-3653 D3-6 (2026-12-04, branch `ste-3653-damping` on `main` at `86a2a96`) a
  distance or bending record may carry **Rayleigh damping** β (s) in `restStart.z`, a word both left 0.
  A solver whose reference holds a damped element, or at its first damped `appendDistances` or
  `appendBends` (`enableDamping`), compiles one more rewrite of named lines from
  [`wgsl-damping.ts`](../src/avbd3d/gpu/wgsl-damping.ts): the particle primal only (each damped row adds
  (β/dt) k to its Hessian and (β/dt) k ∂C·Δx to its gradient, Δx = x − x⁻, and a distance row's
  damping force joins its geometric stiffness), after the strain-limit and
  bending rewrites and before aero and position precision. No state, buffer, binding or dispatch; the
  solve and topology modules are unchanged. With no damped element every module and buffer is
  byte-identical (`tests/rayleigh-damping.test.ts` checks the cloth fingerprint pinned on `967ed50`)
  ([Damping](#rayleigh-damping-d3-6-2026-12-04-ste-3653)).
  Since STE-3653 D3-7 (2026-12-04, source: branch `ste-3653-self-collision` on `main` at `e3e305c`)
  particles may collide with each other (self-collision C1): `CollisionStage3D.useSelfCollision`
  compiles the particle broadphase (any of its speculative and geometry variants) through
  [`wgsl-self-collision.ts`](../src/avbd3d/gpu/wgsl-self-collision.ts), a rewrite of the
  particle–particle skip, and the narrowphase, solve and colouring take the particle–particle
  manifold as any other. Which particles are **self-colliding ranges** in the statics buffer, after
  the no-collide list (at `largeCount + 3 × noCollideCount`: their count, then `[first, end)` body
  indices a range, sorted and disjoint; `GpuSolver3D.setSelfCollisionRanges`, uploaded with the
  statics); a pair collides only when both particles are in a range. Element-joined pairs stay apart
  through the existing no-collide list (every record's two endpoints), plus each hinge's two opposite
  vertices held by its interior edge's record (`GpuSolver3D.excludeParticlePairs`,
  `World.excludeWhileHeld`). No new buffer, binding, record stride or dispatch. Refused with fixed
  storage, islands and sleep. With no self-colliding range the broadphase and every other module are
  byte-identical and the statics hold what they did (`tests/self-collision.test.ts`, the cloth
  fingerprint pinned on `967ed50`) ([Self-collision](#self-collision-d3-7-2026-12-04-ste-3653)).
  Since STE-3691 S1 (2026-12-08, source: branch `ste-3691-vt-contact` from `main` at `ab63c49`;
  [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §3) a manifold may be a **vertex–triangle mesh contact**
  (`GpuSolver3D.setMeshContact`, [`wgsl-mesh-contact.ts`](../src/avbd3d/gpu/wgsl-mesh-contact.ts),
  [`mesh-contact-stage.ts`](../src/avbd3d/gpu/mesh-contact-stage.ts)): ids `(v, t₀, first, 1 | step << 4)`,
  geo the normal from the triangle to the vertex and friction; its one contact point holds the barycentric
  weights in `rA`, `t₁` and `t₂` as f32 in `rB.xy`, and the key `0x40000000 | side << 27 | triangle`. Three
  passes after the narrowphase of each detecting step (`CollisionStage3D.mesh`): `meshTravel` and
  `meshCandidates` on their own layout (params, bodies, a `mesh contact 3d` buffer of ranges and triangles,
  the grid, pairs: 4 storage buffers), the candidates in a region of the pairs buffer past its pairs
  (`BufferCapacities3D.meshCandidates`: a header and three vec2u a candidate), and `meshContacts` on the
  contacts layout's bindings less the hull buffer (8 storage buffers), warm-started by a keyed walk of the
  manifold hash. The topology kernels (four-endpoint variant, `endpoints4`), particle primal
  (`addMeshContact`) and dual (`dualMesh`) take its four particles through text rewrites applied last; the
  adjacency holds four entries a manifold (`BufferCapacities3D.manifoldArity`). Since 2026-12-09 (STE-3691,
  source: branch `ste-3691-adj-key` from `main` at `7a6b717`; [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §16)
  the topology rewrite also widens the adjacency sort key (`adjKey`, `keyLess`) to four words: a mesh contact's
  `b₀` and `b₁` (`t₀` and `t₂`) after the other body and the contact key, so no two of a particle's rows tie and
  the order of edge–edge rows is stable. A stable order alone did not ensure replay when the colouring left
  a clash (2026-12-09, STE-3691, [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §21.1). Since STE-4435
  (2027-01-02) the default also orders [small clashing mesh buckets](SELF_CONTACT_DESIGN.md#small-clashing-mesh-buckets).
  For larger buckets use `clashFallback: 'serial'` where a run must repeat. Manifold reuse is off with
  it. Refused with fixed storage, islands, sleep, sensors, a backend, a custom solve or contacts module and
  self-collision ranges on the same particles; every buffer the passes bind is asserted within 128 MiB.
  Without it every module, buffer and dispatch is byte-identical (`tests/mesh-contact.test.ts`, the cloth
  fingerprints pinned in `tests/self-collision.test.ts`)
  ([Vertex–triangle self-contact](#vertextriangle-self-contact-s1-2026-12-08-ste-3691)).
  Since STE-3691 S2 (2026-12-09, source: branch `ste-3691-ee-contact` from `main` at `62623ae`;
  [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §11–12) a mesh contact may also be **edge–edge**: ids
  `(a₀, b₀, first, 1 | step << 4)`, the closest points' parameters `(s, t, 0)` in `rA`, `a₁` and `b₁` as f32 in
  `rB.xy`, the key `0x40000000 | 0x02000000 | side << 27 | edge` (the index mask now 25 bits). Between
  `meshCandidates` and `meshContacts`, on the candidate layout (no new binding): `meshEdgeLength` (the longest edge),
  then the edge hash (D2's choice by bake-off): `meshHashClear`, `meshHashCount`, `meshHashScan` (one workgroup),
  `meshHashScatter` and `meshEdgeHash` (27 cells an edge), its regions after the edges in the mesh buffer. The
  particle primal and dual take the four particles with weights `1 − s`, `s`, `−(1 − t)`, `−t`. `setMeshContact`
  now refuses CCD (an impact's key bit is the mesh bit) and `readContactList` keeps bit 30 with mesh contact.
  Opt-in since 2026-12-09 (STE-3691, source: branch `ste-3691-fold-fix` from `main` at `7a6b717`;
  [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §15): `pad: 'directional'` compiles `meshCandidatesWGSL(pad)` and
  `meshContactsWGSL(margin, pad)` (with `'relative'`, the default's text, asserted): each vertex–triangle and
  edge–edge test pads by at least `ownPad`, the pair's fastest own travel along the separation towards the other side;
  meshContact and meshEdgeContact keep a row within that pad whether closing or not; a boundary vertex–triangle row
  turns `d / |d|` towards last step's normal for the pair. Same passes, bindings and buffers. **It missed its aim**
  (§15 G3: 30 crossings or fewer at 2 s on the 3-layer scene): 192 → 52, with every crossing through a row it held
  (detection closed), for +1.1 ms a step on the 10K cloth. The bake-off's `'speed'` (the full own speed) was worse on
  every count and is not offered (measured at `f3d398f`).
  A measurement-only `GpuSolver3D.meshAlpha` (2026-12-09, STE-3691, [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §18)
  measured mesh rows at a lower α and was removed (no value won); its code is recoverable from `251ea9b`.
  An opt-in `setMeshContact({ edgeRows: 'defer' | 'align' })` (2026-12-09, STE-3691, [SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md)
  §20) changed edge–edge rows beside an interior vertex–triangle row and was removed (neither form met its aim); its code
  is recoverable from `ea0a3fb`.
  Since STE-3658 D5 slice 2 (2026-12-04, source: branch `ste-3658-gpu-tet` from `main` at `ca297b3`) a record may
  be a **Stable Neo-Hookean tetrahedron** (`T_TET`, [`layout.ts`](../src/avbd3d/gpu/layout.ts)): four particles in
  `T_BEND`'s layout (info's two, then `restStart.x/.y`), D_m⁻¹'s rows in `rA.xyz`, `rB.xyz`, `rest.xyz`, V₀, μ, λ
  in their `.w`, and an on flag in `penLin.w` (so `jointActive` and the colouring drop a disabled tet); since slice 3
  (2026-12-04, source: branch `ste-3658-tet-slice3` from `main` at `e4edc36`) also the rest edges X_l − X_0 in
  `lamLin.xyz`, `lamAng.xyz`, `c0Lin.xyz` (`J_TET_E1..E3`, words only typed joints' kernels touch). It is an
  energy, not a constraint: no λ, no penalty; warm start and dual skip it. A solver whose reference holds a
  `TetElement`, or at its first `appendTets` (`enableTets`), compiles the bending variants (for the four-endpoint
  topology) and two more rewrites of named lines from [`wgsl-tet.ts`](../src/avbd3d/gpu/wgsl-tet.ts): the particle
  primal (the element's gradient V₀ P g_i and exact block V₀(μ|g_i|² I + λ d dᵀ), after aero and before position
  precision, whose `evalAtHiLo` rewrites the tet's edge displacements too; since slice 3 P is formed from the
  displacement gradient H = F − I, H from x_l − x_0 − E_l, so it is 0 at rest to the bit) and the topology's `endpoints4`
  (a `T_TET` record's four particles). No new buffer, binding or dispatch; solve and topology bind groups stay at 8
  storage buffers. With no tet every module and buffer is byte-identical (the existing fingerprints and pins are
  unedited and pass). World side: `World.addTets` ([Tet elements](#tet-elements-d5-slice-2-2026-12-04-ste-3658)).
  Since 2026-12-05 (STE-3658 roadmap item 2, source: branch `ste-3658-tet-damping-gpu` from `main` at `9b440a5`) a
  tet record may hold a strain-rate damping β in `restStart.z` (`J_TET_DAMPING`, the word distance and bending damping
  use). A solver whose reference holds a damped `TetElement`, or at its first damped `appendTets` or `addTets`
  (`enableTetDamping`, or `enableTets(true)` when the tets come first, in one compile), compiles one more rewrite of the
  particle primal from `wgsl-tet.ts`: after the elastic rows, rows read only where β > 0 (the reference's stamp D: the
  force w F S′ g_i from the step's displacement gradient, x − x⁻ with x⁻ `initialPos`, and the block P + c I, c the
  clamped wγ, λ_min(P) by five Jacobi sweeps only where P + wγ I fails the leading-minors test); the position-precision
  variant rewrites its `tetStep` to add lo's change. No new buffer, binding or dispatch. Without a damped tet every
  module is byte-identical (pinned on `9b440a5` in `tests/tet-damping-variant.test.ts`); with one, β 0 tets step bit for
  bit as in an undamped build (`tests-gpu/tet-damping.gpu.test.ts`).
  Since 2026-12-08 (STE-3657, source: branch `ste-3657-rod-element` from `main` at `a420556`) a record may be a
  **Cosserat rod segment** (`T_ROD`, [`layout.ts`](../src/avbd3d/gpu/layout.ts); Stable Cosserat Rods, the CPU
  reference [`ref/rod.ts`](../src/avbd3d/ref/rod.ts) `CosseratRod`): two particles (info's two), its orientation q in
  `rA`, the bend-twist rests to the previous and next segment in `rest` and `rB`, the links (previous and next
  segment's slots, the parent body's slot, parity; floats, −1 for none) in `restStart`, and length, k_ss, the previous
  joint's k_bt and an on flag in `penLin`, the next joint's k_bt in `penAng.x`. It is an energy: no λ, no penalty;
  warm start and dual skip it. A solver whose reference holds a `CosseratRod`, or at its first `appendRods`
  (`enableRods`), compiles one rewrite of the particle primal from [`wgsl-rod.ts`](../src/avbd3d/gpu/wgsl-rod.ts) (the
  stretch-shear rows, after the tet rows and before position precision) and one more module on the solve stage's
  layouts: the orientation pass (`rodOrientEven`, `rodOrientOdd`, one thread a record), dispatched after each
  iteration's dual. No new buffer or binding; the pass binds the solve stage's 8 storage buffers. Refused with islands,
  sleep and custom solve shaders. Without a rod every module, buffer and the encoding are as before (the rod code is
  added only by text rewrite and a separate module; the existing pins are unedited and pass). World side:
  `World.addRods` ([Cosserat rods](#cosserat-rods-2026-12-08-ste-3657)).
  The gallery's swept style (STE-3657, 2026-12-13, based on 79c347aa) uses
  [procedural guides and a bundle bend multiplier](../examples/hair-scene.ts)
  with either solver. This is an example material only.

  [Independent strands](#independent-strands-2026-12-11-ste-3657) use the **per-strand Stable Cosserat Rods kernel**
  in [src/hair](../src/hair/strand-solver.ts) ([RODS_DESIGN §8.12](RODS_DESIGN.md)). `StrandSolver` owns its own six storage buffers and one
  uniform (positions, velocities, orientations, rest quaternions, segment records, roots) and one pipeline
  ([`strand-wgsl.ts`](../src/hair/strand-wgsl.ts)): one workgroup a strand, the strand in workgroup memory, K substeps × N
  iterations in one dispatch a frame, the root driven by a head pose and collisions against analytic spheres and capsules.
  Its frames and rests come from `chainRest` ([`ref/rod.ts`](../src/avbd3d/ref/rod.ts)); the path is
  `World.addStrands → src/lib/strands.ts → StrandSolver → positionBuffer / StrandSet.read`. Since 2026-12-11 (branch `ste-3657-strand-viewer`, stacked on
  `ste-3657-hair-perf` and `ste-3657-strand-solver`) it takes an optional caller-made positions buffer
  (`StrandSolverOptions.positions`: the hair viewer passes a three.js storage attribute's buffer, which its render-time
  hair reads directly, with no copy or readback) and `configure()` changes substeps, iterations, damping and the
  initial guess between frames. The viewer's arm S ([`examples/hair-strand-arm.ts`](../examples/hair-strand-arm.ts),
  RODS_DESIGN §8.13) uses it directly; the render-time hair reads either arm through a `HairInput`
  ([`examples/hair-look-strands.ts`](../examples/hair-look-strands.ts)).
  Since 2026-12-11 (branch `ste-3657-hair-gallery`, stacked on `ste-3657-strand-viewer`; RODS_DESIGN §8.14) the
  **Hair gallery page** ([`examples/hair.ts`](../examples/hair.ts)) also runs it directly, and three host-side changes
  came with it; no WGSL changes, and the viewer's shaders dump byte-identical:
  - `configure()` also takes `gravity` (the page's wind) and `colliders` (the bust moves under the hair), each checked
    finite, with at most `MAX_STRAND_COLLIDERS` colliders.
  - The kernel's setup moved out of the viewer's arm into `buildStrandKernel` (`examples/hair-strand-arm.ts`), which
    both pages call. Given a bare device it lets the solver own its positions buffer and makes no `HairInput`.
  - `HairInput` takes an optional vertex count a guide (`verts`, default the viewer's) and an optional `collide`, a TSL
    function each drawn point passes through (the page pushes drawn hairs out of the head and bust). The hair mesh's
    face blend (arm B) moved from `hair-look-strands.ts` to `meshSource()` in `hair-look-mesh.ts`, so a page that uses
    only guides does not import it.
  The 2D GPU solver (`GpuSolver2D`, not exported from the package) took the first
  parts of the same shape in PR 7 (2026-12-03, see the structure map below): its buffers are rows of
  [`avbd2d/gpu/buffer-descriptor.ts`](../src/avbd2d/gpu/buffer-descriptor.ts), made and grown by a
  [`SolverStorage2D`](../src/avbd2d/gpu/solver-storage.ts), and it encodes adjacency and colouring
  through the same `TopologyStage`, the solve through a [`SolveStage2D`](../src/avbd2d/gpu/solve-stage.ts) and the
  collision through a [`CollisionStage2D`](../src/avbd2d/gpu/collision-stage.ts). Custom `advanced` users must honor that ABI and ownership
  contract. Device capability validation lives in [`capabilities.ts`](../src/lib/capabilities.ts);
  optional timestamp/subgroup features cannot become mandatory. GPU buffers use finite
  sentinels, not infinity.
- **Geometry buffer (WC-1, 2026-12-03, STE-3343, [WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §4.2;
  source `main` at `543b069`, host only):** the hull buffer (`hulls`, `hullStorage`, `hullVec4s`) is also the
  *geometry buffer* that later static meshes, heightfields and compounds will share, so no layout needs a
  binding. [`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts) holds the record kinds (word 0 of a
  new record's header: `MESH` 1, `HEIGHTFIELD` 2, `COMPOUND` 3; hull records are unchanged and keep
  `SHAPE_HULL + offset`), the body code `SHAPE_GEOMETRY − offset` (`SHAPE_GEOMETRY = −16`, exact in f32 below
  offset 2²⁴ − 16), the mesh header's word layout and the `GeometryAllocator` (first-fit free list, then the
  top) that `GpuSolver3D` now uses for hulls too. The solver gains `@internal` `allocateGeometry`,
  `writeGeometry`, `freeGeometry`, `canAllocateGeometry` and `geometryUsage`: blocks share the hull buffer's
  address space, growth (adaptive) and fixed-plan accounting (`StorageCapacityError('geometryVec4s')`). The fixed
  plan option `geometryVec4s` is an alias of `hullVec4s` (one of the two, not both; the plan reports both).
  No shader, layout, buffer, descriptor row or pinned hash changed, and no body has a geometry code yet: a
  World or solver without a geometry block makes, writes and dispatches what it did (the unedited fake-device
  fingerprint tests; a hull pin/unpin churn log hashes identically on `main` and here).
- **Mesh cook (WC-2, 2026-12-03, STE-3343, §1.1, §1.4; same source, CPU only; exported from
  `three-avbd/queries` since WC-7):** [`cookTriangleMesh`](../src/queries/mesh-cook.ts) turns `{ positions, indices? }` into typed arrays
  laid out as the geometry buffer's mesh records (nodes, triangles, vertices; header kind and word layout in
  `geometry-buffer.ts`): weld by a hash grid, drop degenerate and duplicate triangles, adjacency by sorted
  half-edges, active-edge and active-vertex flags (boundary, non-manifold, inconsistent and convex creases above
  `edgeAngle` only), a median-split BVH with a leaf-size option and f32 bounds rounded outward, vertices stored
  relative to the box centre. Pure and deterministic. Consumers: the snapshot's mesh kernel and
  `StaticQueryScene.addCookedMesh` (WC-7, [below](#cooked-meshes-in-queries--2026-12-03-ste-3343-wc-7)); `World`
  and the solver are unchanged, and WC-3 (GPU traversal) and WC-4 (`addStaticMesh`) are still to come. Reference traversals (`meshBoxCandidates`, `meshRayCandidates`,
  `meshRayClosest`) are the oracle for the GPU kernel. Cook times and memory:
  [`mesh-cook-2026-12-03.json`](measurements/mesh-cook-2026-12-03.json).
- **GPU mesh traversal (WC-3, 2026-12-03, STE-3343, §1.1; source `main` at `9c8c62b`):**
  [`packMeshRecord`](../src/avbd3d/gpu/geometry-buffer.ts) turns a cooked mesh into one geometry record (header,
  nodes, triangles, vertices, offsets relative to the header) for `writeGeometry`;
  [`wgsl-mesh.ts`](../src/avbd3d/gpu/wgsl-mesh.ts) holds the WGSL walk (`meshBoxWalk` / `meshNextInBox`, a
  32-entry stack of right children, `MESH_WALK_STACK` and `MESH_WALK_BAD` flags instead of silent loss) and a
  test-only candidate dump module. No library module includes it yet: WC-4's geometry contacts and raycast variants
  will. Case 1 (GPU candidate sets equal a brute-force scan) is
  [`tests-gpu/mesh-traversal.gpu.test.ts`](../tests-gpu/mesh-traversal.gpu.test.ts).
- **Static meshes (WC-4, 2026-12-03, STE-3343, §1.3-§1.5, §4.3, §7.1; source branch `ste-3343-mesh-traversal`
  at `89535da`):** `World.addStaticMesh(geometry, options)` ([`static-mesh.ts`](../src/lib/static-mesh.ts),
  [`world.ts`](../src/lib/world.ts)) cooks a BufferGeometry or `{ positions, indices? }`, packs and writes the
  record, and adds a fixed `Body` of shape `'mesh'` at its box centre (`body.cook` reports the cook). The GPU
  marks it with a geometry code ([`shapes.ts`](../src/avbd3d/shapes.ts) `geometryOf`). The first mesh compiles,
  in [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) `useGeometry`: the routing broadphase
  variant (pairs with a geometry body go to the top of the pair buffer, counted in `C_GEOMETRY_PAIRS`), and
  from [`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts) `geometryPairArgs`/`stagedArgs` (2 storage
  buffers), `geometryContacts` (5: bodies, pairs, geometry, staging, counters; spheres and particles against
  triangles, one-sided with thickness, active edges, up to 4 manifolds a pair) and `emitStaged` (the
  unchanged contacts layout, 8 or 9, the staging buffer where the pairs are). The staging (288 B a manifold,
  kept at 1.5 a body slot and particle in use by `fitStaging` before each step since STE-3699, 2026-12-04, and
  grown past that by `adapt`) and 32 B indirect-args buffers are made then in
  [`solver-storage.ts`](../src/avbd3d/gpu/solver-storage.ts), outside the buffer descriptor. Raycasts use the
  geometry variant of [`raycast.ts`](../src/avbd3d/gpu/raycast.ts) (both sides). `capabilities.staticMeshes`.
  Refused: fixed storage, sensors, SDF, a collision backend, custom contact shaders; boxes, hulls and capsules
  did not collide with meshes yet (one warning; capsules since WC-5, boxes and hulls since WC-6, warning removed). A World without a mesh compiles, writes and dispatches what it
  did ([`tests/mesh-variant.test.ts`](../tests/mesh-variant.test.ts)); GPU cases 2-6 in
  [`tests-gpu/static-mesh.gpu.test.ts`](../tests-gpu/static-mesh.gpu.test.ts).
- **Capsules against static meshes (WC-5, 2026-12-03, STE-3343, §1.3-§1.5; source branch `ste-3343-capsule-mesh`
  on `main` at `4f90688`):** capsules collide with mesh triangles through a variant of `geometryContacts`,
  [`makeGeometryContactsWGSL(true)`](../src/avbd3d/gpu/wgsl-geometry.ts) (`CAPSULE_TRIANGLE_WGSL`,
  `capsuleContacts`), compiled by `useGeometry` when the solver already has capsules or by
  `useCapsuleNarrowphase` when the geometry path is already compiled; it replaces only the `geometryContacts`
  pipeline, on the same 5-buffer layout. `closestSegmentParams` is shared with the capsule narrowphase
  ([`wgsl-capsule.ts`](../src/avbd3d/gpu/wgsl-capsule.ts) `CLOSEST_SEGMENT_PARAMS_WGSL`, the capsule module's
  text unchanged). Staged manifolds carry up to 2 points (the slot's two extreme points along the segment); keys
  add `GEOMETRY_SECOND_END` (8) to the feature. `emitStaged`, the routing broadphase and the args kernels are
  unchanged, and a mesh World without capsules compiles WC-4's modules byte for byte (SHA-256 pinned in
  [`tests/mesh-variant.test.ts`](../tests/mesh-variant.test.ts)). GPU cases in
  [`tests-gpu/capsule-mesh.gpu.test.ts`](../tests-gpu/capsule-mesh.gpu.test.ts).
- **Boxes and hulls against static meshes (WC-6, 2026-12-04, STE-3343, §1.3-§1.6; source branch
  `ste-3343-box-hull-mesh` from `main` at `9ec4ee3`, merged with `main` at `df95f4f`):** [`wgsl-geometry-poly.ts`](../src/avbd3d/gpu/wgsl-geometry-poly.ts)
  (`makePolyTriangleWGSL`, `polyContacts`, `makePolyBranchWGSL`) adds box and native-hull triangles to
  `geometryContacts`: per pair, in the shape's own frame, SAT over the triangle's normal, the shape's faces and
  shape-edge × triangle-edge pairs whose Gauss-map arcs cross (every edge separates, only active edges are
  contact features), the face bias rule, clipping (a triangle face with no point takes the shape's vertices behind
  it and inside its side planes; its points keyed by identity, a shape vertex by its index, so static friction never
  pins one point's anchors on another: both 2026-12-04, branch `ste-3343-poly-vertex-fallback`), then up to 4 slots
  by normal of 4 extremes and the deepest
  point. `makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls)` compiles the variant the solver needs: the solver
  calls `CollisionStage.useGeometryShapes(boxes, hulls)` from `pack` when a dynamic box or hull is packed, which
  recompiles only the `geometryContacts` pipeline (same 5-buffer layout) once a mesh exists, either order
  (`prepareGeometry` calls `useGeometryMeshes`; a heightfield alone compiles none of it). The
  walk queries the shape's own box turned into the mesh's frame and `GEOMETRY_OBB_WGSL`'s `obbTouches` drops
  candidates that miss the box before they count toward the 64-triangle cap (capsules too since 2026-12-04, branch
  `ste-3343-capsule-query-volume` from `4235833`, which changed the capsule variants; before, the capsule walk kept
  its axis-aligned box). WC-6 left every variant without boxes or hulls byte-identical to its `main`; `emitStaged`, the args kernels and the routing broadphase are unchanged. Boxes and
  hulls collide with heightfields since WC-8's box and hull slice (below). Since STE-4416 (2026-12-30, source `main` at
  `b7366622` plus the `ste-4416-mesh-underside` branch) a mesh face that the shape's centre is behind but not under,
  past an outer edge of it, no longer pushes along its own normal (`polyBeside`); the pair's walk then runs a second
  time, and only for such a pair. Heightfields are unchanged. GPU cases in
  [`tests-gpu/box-hull-mesh.gpu.test.ts`](../tests-gpu/box-hull-mesh.gpu.test.ts); the f64 oracle in
  [`tests-gpu/poly-oracle.ts`](../tests-gpu/poly-oracle.ts) (moved there unchanged, 2026-12-04, for the heightfield cases).
- **Heightfields (WC-8, 2026-12-03, STE-3343, §2, §7.2; source branch `ste-3343-heightfield`
  on `main` at `4726509`):** `World.addHeightfield(options)` ([`lib/heightfield.ts`](../src/lib/heightfield.ts),
  [`world.ts`](../src/lib/world.ts)) prepares the grid ([`queries/heightfield.ts`](../src/queries/heightfield.ts):
  u16 or f32 heights, holes, on-the-fly active edges), writes one geometry record (`packHeightfieldRecord`, kind 2,
  in [`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts)) and adds a fixed `Body` of shape
  `'heightfield'` marked with a geometry code, as a mesh. The first heightfield compiles the `heightfields`
  variant of the geometry path (`useGeometry(true)`): the mesh walk dispatches on the record's kind to the cell walk
  in [`wgsl-heightfield.ts`](../src/avbd3d/gpu/wgsl-heightfield.ts), so `geometryContacts` and the geometry raycast
  (a cell DDA, both sides) serve both kinds; after a mesh only `geometryContacts` is recompiled. No layout,
  binding or buffer is added. Query snapshots answer it with the mesh kernel over a query mesh built from the grid
  on the first snapshot (`HeightfieldInfo.queryMesh`). `capabilities.heightfields`. Spheres and particles;
  capsules since the second slice (2026-12-04, source branch `ste-3343-heightfield-capsules` from `main` at
  `a53f888`): WC-5's capsule-triangle test walks heightfield records in the capsule and heightfield variant of
  `geometryContacts` only (`makeGeometryContactsWGSL(true, true)`). Boxes and hulls since the third slice
  (2026-12-04, source branch `ste-3343-heightfield-poly` from `main` at `2e6641e`): WC-6's box and hull code
  (`polyContacts`) admits heightfield records in the box and hull variants with heightfields only
  (`makePolyTriangleWGSL(hulls, slots, heightfields)`), and `CollisionStage.polyShapes` compiles them once the solver
  has a mesh or a heightfield (`useGeometry(true)` with a dynamic box or hull, or `useGeometryShapes` after a
  heightfield). The "passes through heightfields" warning is gone: every dynamic shape collides. A World without a
  heightfield compiles exactly what it did, with or without meshes, and every variant other than capsules, boxes or
  hulls with heightfields is byte-identical to `a53f888`'s (SHA-256 pinned in
  [`tests/heightfield.test.ts`](../tests/heightfield.test.ts)); GPU cases in
  [`tests-gpu/heightfield.gpu.test.ts`](../tests-gpu/heightfield.gpu.test.ts),
  [`tests-gpu/heightfield-capsule.gpu.test.ts`](../tests-gpu/heightfield-capsule.gpu.test.ts) and
  [`tests-gpu/heightfield-box-hull.gpu.test.ts`](../tests-gpu/heightfield-box-hull.gpu.test.ts).
- **Rendering and observations:** [`BodyMesh`](../src/lib/mesh.ts) reads solver-backed
  storage with the same renderer/device; `ParticleMesh`, (D3-1, 2026-12-03) `ClothMesh` and (STE-3658,
  2026-12-05, branch `ste-3658-tet-mesh`) `TetMesh` read the particle region's records the same way.
  `TetMesh`'s triangles come from [`tet-surface.ts`](../src/lib/tet-surface.ts) (`tetSurface`, no Three.js), built
  once on the CPU; no solver call, WGSL, buffer or binding. With `interpolate` (2026-12-05, STE-3757) `BodyMesh` also reads
  each record's step-start pose (`initialPos`, `initialRot`) from the same binding and a per-mesh alpha uniform
  ([Drawing between steps](#drawing-between-steps-opt-in--2026-12-05-ste-3757)). Contact events and raycasts cross the asynchronous
  observation boundary through [`contacts.ts`](../src/lib/contacts.ts) and
  [`raycast.ts`](../src/avbd3d/gpu/raycast.ts). Caller-owned renderer/materials remain separate
  from World-owned storage; see the destruction contract below. (2026-12-10, STE-3288)
  [`DebugColliders`](../src/lib/debug-colliders.ts) is the one CPU-side drawer: collider outlines from each body's
  last observation, its own geometry and material, no World-owned storage ([Debug render](#debug-render--2026-12-10-ste-3288)).
- **SDF extension:** [`src/lib/sdf.ts`](../src/lib/sdf.ts) exports analytic/voxel fields,
  baking, mass preparation and `bakeVoxelSdfInWorker`. `World.enableSdfCollisions` attaches
  [`sdf-bridge.ts`](../src/avbd3d/gpu/sdf-bridge.ts), with spatial candidate generation,
  atlas data and independent contact identities. This is opt-in and experimental; it
  replaces the built-in collision backend for that World, not a second independent world
  solver. [SDF_WORLD](SDF_WORLD.md) documents integration limits.
- **Independent CPU queries:** [`StaticQueryScene`](../src/queries/scene.ts), exported
  through [`queries`](../src/lib/queries.ts), owns a static triangle BVH. Rays and
  sphere/capsule sweeps do not automatically query dynamic GPU bodies. Since 2026-12-03
  (STE-3344) [`World.querySnapshot`](../src/lib/world.ts) reads the bodies' poses once and
  returns a [`QuerySnapshot`](../src/lib/query-snapshot.ts): a CPU copy, with a body BVH and one
  kernel per shape in [`src/queries/snapshot/`](../src/queries/snapshot), that answers rays,
  overlaps, sweeps and closest-point queries synchronously as of a stated step (see
  [Query snapshots](#query-snapshots--2026-12-03-ste-3344)). It does not touch a shader. [`BodyPool`](../src/lib/pool.ts)
  instead manages reusable body slots in a fixed-storage World.

### Target architecture — 2026-12-01, STE-3648 (plan, not yet implemented)

Source inspected: `main` at `f3d8c48cc640b8f29899e43c5655a90cebfbb4d8`. This section records the
agreed direction; the diagrams above and below still describe the code as it is. Each step lands
as its own behaviour-neutral PR, and this section is updated when a step changes the map.
Measured import graph, script/page dispositions and audit findings are in
[ARCHITECTURE_INVENTORY](ARCHITECTURE_INVENTORY.md).

```mermaid
flowchart TD
  Demos[demos: playground, showcase scenes, example games] --> Devtools
  Demos --> Bindings
  Harness[harness, dev-only: SceneSpec to backend to trial record] --> Core
  Harness -. adapters .-> External[Rapier and other engines]
  Stability["tools/stability.ts · STE-3334 · 2027-01-01"] -->|loads and matched depth samples| Harness
  Stability -->|wall and step-size trials| Bindings
  Stability --> Report["tools/stability-core.ts · measured verdicts"]
  Devtools[devtools: params, debug draw, stats, timeline; no solver imports] --> Contracts
  Bindings[three bindings: World, BodyMesh, storage sharing] --> Core
  Core[core: state, layout, collision, topology, solve; GPUDevice only] --> Contracts
  Contracts[contracts, types only: requirements, lifecycle, buffer descriptor, conventions]
  Ref[CPU reference oracle] -. validates .-> Core
```

- **Stability observations (2027-01-01).** [G7](STABILITY.md) runs the existing comparison
  adapter and public World from [one runner](../tools/stability-run.ts). [Contact quality](../src/comparison/contact-quality.ts)
  gives the manifest pair at the largest relative depth separately from the pair at the
  largest depth in metres. The [3D GPU harness](../src/harness/backend.ts) reports requested
  capacity and the solver's initial allocation (`resolvedCapacity`) separately. The
  [Dawn helper](../scripts/dawn.ts) selects hardware for the
  Node GPU tests and the G7 CLI. These tools sit outside the package and the solver.
- **One method.** The package ships AVBD. Other methods are harness backends or separate
  packages, never a public switch. A paper's change to AVBD goes behind an opt-in parameter.
- **Core takes a `GPUDevice`.** The solver stays hand-written WGSL on raw WebGPU pipelines.
  Three.js owns the device and rendering and is confined to the bindings layer; the access to
  renderer backend internals moves into one file (today [`storage.ts`](../src/lib/storage.ts) and
  `World.create`) against a pinned tested version (0.187.0 in the lockfile today).
- **Dependencies point down only.** Core does not import bindings, UI, demos or the harness.
  Done 2026-12-02: `avbd3d/gpu` no longer imports `lib` or `avbd2d`, and `ui` no longer imports
  solver directories; helpers shared by both dimensions live in `src/core/`. Still open: the
  `three` imports in `sdf-supports.ts`, and `avbd3d/gpu/sim.ts` importing the playground files.
- **Solve stage as a seam.** When `gpu/solver.ts` is split, collision and topology produce the
  contact and constraint buffers and the solve stage consumes them through `layout.ts`.
  Design approved 2026-12-03 ([SOLVER_SPLIT](SOLVER_SPLIT.md)). Done 2026-12-03: the static
  buffer descriptor (`avbd3d/gpu/buffer-descriptor.ts`) and the live `GpuSolver3D.buffers()`,
  both exported from `three-avbd/advanced`, and `SolverStorage3D` (`avbd3d/gpu/solver-storage.ts`,
  PR 3: allocation, growth, parity, generation, destroy), and `TopologyStage`
  (`core/topology-stage.ts`, PR 4: adjacency, colouring, colour args; shared with 2D since PR 7), and
  `SolveStage3D` (`avbd3d/gpu/solve-stage.ts`, PR 5: the solve phase, with pre-pass and primal-pass
  lists and a tested eight-storage-buffer budget for its layouts), and `CollisionStage3D`
  (`avbd3d/gpu/collision-stage.ts`, PR 6: the collision phase and the native sensors' collision
  side, with the SDF backend path through it unchanged). 2D adopts the shapes in PR 7, which landed
  in parts: part 1 (2026-12-03) is the shared `core/buffer-spec.ts` row type and helpers,
  `avbd2d/gpu/buffer-descriptor.ts`, `SolverStorage2D` and the shared `TopologyStage`; part 2
  (2026-12-03) is `SolveStage2D` (`avbd2d/gpu/solve-stage.ts`: the solve and pass-constant layouts,
  pipelines, groups, uploads and encode); part 3 (2026-12-03) is `CollisionStage2D`
  (`avbd2d/gpu/collision-stage.ts`: the broadphase, contacts and args layouts, pipelines, groups and
  the collision encode), which completes the 2D split (see [SOLVER_SPLIT](SOLVER_SPLIT.md#progress)).

  ```mermaid
  flowchart LR
    Spec[core/buffer-spec.ts<br/>BufferSpec, record helpers] --> D3[avbd3d buffer-descriptor]
    Spec --> D2[avbd2d buffer-descriptor]
    D3 --> S3[SolverStorage3D] --> G3[GpuSolver3D]
    D2 --> S2[SolverStorage2D] --> G2[GpuSolver2D]
    S3 --> T[core/topology-stage.ts<br/>TopologyStage]
    S2 --> T
    T --> G3
    T --> G2
    G3 --> Sv3[SolveStage3D + CollisionStage3D]
    Sv3 --> P3[primal per colour, then<br/>primalParticles if a particle region]
    G3 -->|"particle region"| C3[broadphase and contacts:<br/>particle variants]
    C3 --> Sv3
    G3 -->|"first capsule"| Cc[contacts with wgsl-capsule.ts;<br/>raycast makeRaycastWGSL true]
    Cc --> Sv3
    G3 -->|"particleContactDistance > 0"| Cs[broadphase and contacts:<br/>speculative particle variants;<br/>distance in Params.up.w]
    Cs --> Sv3
    G3 -->|"ccdMinSpeed > 0"| Cd[broadphase, contacts, geometryContacts<br/>and emitStaged: CCD rewrites, wgsl-ccd.ts;<br/>threshold in Params.fineGrid.w;<br/>with ccdDynamic (2026-12-06, STE-3760) the broadphase and contacts<br/>also pad dynamic pairs, wgsl-ccd-dynamic.ts]
    Cd --> Cv["STE-4492 (2026-12-31, 7f8182b4)<br/>relativeReachWGSL and linear hull sweeps<br/>native contacts or compound staging"]
    Cv --> Sv3
    Cv -->|"ccdDynamic"| Cvd["incoming cells per grid level in counters[18]"]
    Cvd --> Sv3
    Cv -->|"ccdRotation"| Cvr["STE-3746 (2027-01-01, dc0bf553)<br/>turnSweep in contacts or geometryContacts<br/>local anchors, time and axis kind"]
    Cvr -->|"sphere or capsule"| Crr["STE-4496 (2027-01-01, 989d0429)<br/>turnLines or turnLinePoly<br/>spine witnesses and radii"]
    Crr -->|"side or point response"| Sv3
    Cvr -->|"compound, 256 lanes"| Ctc["STE-4496 (2027-01-01, 42b0b8a9)<br/>turnChildren, one lane per child pair<br/>keep four deepest manifolds"]
    Ctc -->|"stagedArgs and emitStaged"| Sv3
    Cvr -->|"rotationSolveWGSL"| Sv3
    Cv -->|"hulls, ccdDynamic or ccdRotation"| Cvi["impactDualWGSL shares the penalty<br/>across the retained contacts"]
    Cvi --> Sv3
    G3 -->|"ccdMinSpeed > 0"| Ct[CcdTurnStage3D, ccd-turn.ts:<br/>ccdTurnCheck after the solve,<br/>makeCcdTurnWGSL in wgsl-ccd.ts]
    Sv3 -->|"after updateVelocities"| Ct
    G3 -->|"distance code from the reference"| M3[solve module:<br/>none, particles or rigid]
    M3 --> Sv3
    M3 -->|"ccdInertOpenRows (2026-12-08, STE-3760)"| Ci[solve module: padded open rows<br/>without force add no stiffness<br/>while Params.fineGrid.w > 0,<br/>wgsl-ccd-inert.ts]
    Ci --> Sv3
    G3 -->|"maxTargets > 0"| Tg[TargetStage3D<br/>applyTargets, moveTargetAnchors]
    Tg -->|"front of prePasses; after warmStartJoints"| Sv3
    S3 -->|"targets, target links"| Tg
    G2 --> Sv2[SolveStage2D + CollisionStage2D]
  ```

  Source: `main` at `8d19974` plus the PR 7 part 2 and 3 branches, 2026-12-03; arrows are imports and
  ownership. The `primalParticles` node: `main` at `03b07dc`
  plus the D1-3 branch (STE-3654), 2026-12-03. The solve-module node: `main` at `90745a7` plus
  the D1-4 branch (STE-3654), 2026-12-03. The collision-variant node: `main` at `1ec39b9` plus the
  D1-5 branch (STE-3654), 2026-12-03. The `TargetStage3D` node: `main` at `1ec39b9` plus the
  D1-6 branch (STE-3654) with its two passes, 2026-12-03. The capsule node: `main` at `46a00a8` plus
  the `ste-3340-capsule` branch (STE-3340), 2026-12-03. The speculative node: `main` at `caf203c` plus
  the `ste-3655-speculative-contacts` branch (STE-3655, D2-5), 2026-12-03. The CCD node: `main` at `bff294c` plus
  the `ste-3343-wc12-speculative` branch (STE-3343 WC-12), 2026-12-04; its geometryContacts and emitStaged: `main`
  at `e377947` plus the `ste-3343-wc13-ccd-geometry` branch (STE-3343 WC-13 slice 2), 2026-12-04. Its
  relative pads and the fast fixed bodies' reach (`gridCount` → `findPairs` through `C_STAGED` bits 27-30; no new
  module, binding or pass): `main` at `749b37a` plus the `ste-3734-ccd-moving-fixed` branch (STE-3734), 2026-12-04.
  The `CcdTurnStage3D` node (its own module, layout and pass, made with CCD's variants): `main` at `1300009` plus the
  `ste-3746-ccd-turn-check` branch (STE-3746), 2026-12-04.
- **One `SceneSpec`** (plain data, hashed, dimension-tagged) replaces the separate reference,
  bench, comparison and SDF scene registries. 2D and 3D both use it.
- **One backend contract** in the harness replaces the comparison `Adapter`. Revised
  2026-12-03 (Steven): backends stay a fixed, repeatable-run contract, and the playground keeps
  a thin live-view layer of its own (`Sim3D`, smaller), which loads scenes from specs and is
  picked, dragged and shot through the shared helper in `src/interaction/`.
- **Host owns loop, clock, renderer and device.** The library is a system a host calls; it
  publishes its buffers through a versioned descriptor for other GPU systems to read.

Non-goals of STE-3648: capability changes (per-pair SDF dispatch, static concave collider,
compounds, query and interaction gaps tracked under STE-3326), new solver methods, publication.

### Paired study consumer boundary — 2026-11-08

The Rapier-first interlocking study is an application/consumer experiment, not an AVBD public API
extension. [`interlocking-scene.ts`](../src/comparison/interlocking-scene.ts) holds shared authored
inputs and explicit convex-sector preparation; [`interlocking-rapier.ts`](../src/comparison/interlocking-rapier.ts)
owns Rapier bodies/colliders/world. [`interlocking-avbd.ts`](../src/comparison/interlocking-avbd.ts)
owns a separate public-API World with analytic SDF bindings and explicit torus mass/inertia.
The [shared view](../examples/interlocking-view.ts) owns the device/renderer/loop/UI and observation
export; only the selected engine runs. Both use ordinary meshes and CPU pose synchronization
(AVBD readback is async), so this view does not measure GPU-resident BodyMesh rendering.
The [lifecycle helper](../examples/interlocking-rapier-lifecycle.ts) bounds stepping and owns
transactional model recreation / reverse-order asynchronous teardown. Reset preserves camera/detail
and reconstructs authored inputs; observation JSON is not a restorable World. Source: PR74 base
`ec1e8c6`, branch `study/rapier-interlocking`, authored 2026-11-08; Git history identifies the
delivered revision. No solver/public interface changes.

```mermaid
flowchart LR
  Spec[Shared authored geometry / mass / timing] --> Rapier[Rapier compound model]
  Spec --> SDF[AVBD analytic SDF model]
  Rapier -->|sync poses| View[Common Three.js view / controls]
  SDF -->|async GPU pose readback| View
  View --> JSON[Observation JSON: source / settings / device / poses]
```

Physical and performance acceptance remain governed by [the paired-study protocol](PAIRED_STUDIES.md).

The optional device-free [`interlocking-quality.ts`](../src/comparison/interlocking-quality.ts)
observes shared poses against analytic geometry and predeclared guards. It does not step either
engine, read device state or change the library API. Unproven compound error bands yield `unknown`;
resolved analytic centre-circle linking is not solid-body topology certification. Qualification
remains gated; see the protocol quality contract (2026-11-08, STE-3282).
The same source file also contains **unwired research helpers** `proposedCompoundSandwich` and
`proposedRingPairDepth` (2026-11-10). Their conditional geometry model is exercised by
`tests/interlocking-compound-bounds.test.ts`; it does not feed the observer, trial JSON or solver.
The float32 wrap-seam counterexample prevents certification: `boundCertified` stays false and
compound results stay unknown. [Model, numerical domain and remaining proof gates](PAIRED_STUDIES.md#proposed-compound-geometry-model-2026-11-10-uncertified-not-wired).
The optional [bounded runner](../src/comparison/interlocking-trial.ts), invoked by
[`scripts/interlocking-trial.ts`](../scripts/interlocking-trial.ts), serializes model steps,
queue drain/readback and snapshot observers. It owns its model; the CLI owns any Dawn device.
JSON reports keep these wall spans separate and rendering unmeasured; they do not certify a
performance comparison or alter the running demo/library API.
At those snapshots only, the Rapier adapter also queries its actual attached colliders through
[`interlocking-native-contacts.ts`](../src/comparison/interlocking-native-contacts.ts) (read-only
`floor`/`peg` handles from the Rapier model; 2026-11-10, STE-3282); AVBD records that no equivalent exists.
The diagnostic [startup probe](../src/comparison/startup-profile.ts) (2026-11-10, STE-3003,
[contract](STARTUP_PROFILING.md)) times one first-on-device and up to three same-device recreate
cycles of the AVBD interlocking model through its public `step`/`readPoses`/`dispose` and
`metadata.setupMs`. Hosts own the device: [`scripts/startup-profile.ts`](../scripts/startup-profile.ts)
(Node + Dawn) and the dev-only [`examples/startup-profile.html`](../examples/startup-profile.html)
(renderer, not a build input or gallery entry). Counters shadow only the probe's own device,
queue and newly created shader-module methods, restoring their original descriptors on teardown.
Module-info request→settle wall is separate from pipeline waits and is not compilation time.
The visibility record is finalized after teardown; later tab changes cannot rewrite a finished run.
The optional dev-only `preloadSdf=1` arm moves an import outside cycle windows, without changing
the library, model or defaults. [Hardware screen and decision](STARTUP_PROFILING.md#14-hardware-attribution-and-decision--2026-11-10):
no pipeline cache or concurrency optimization justified for this measured tiny scene.

```mermaid
flowchart LR
  Host["Node/Dawn or dev browser host"] --> Device["Owned hardware device; browser owns renderer"]
  Host --> Probe["Clock + scoped device/queue/module observers"]
  Probe --> Model["Public interlocking model: create / step / read / dispose"]
  Device --> Model
  Model --> Report["Bounded diagnostic JSON; cache state unknown"]
  Probe --> Report
  Host --> Teardown["Dispose model, renderer and hooks, then device; finalize report"]
```

### Per-body gravity scale

Source qualification: 2026-11-10, STE-3328 / F2 STE-3327.

Current candidate source adds `BodyOptions.gravityScale`, `body.gravityScale` and
`body.setGravityScale(scale)`. Default1 preserves ordinary gravity;0 disables gravity for that
body; negative values reverse it. The value is rounded to f32 on upload and must be finite
within[-1000,1000] as f32. Body changes and `world.gravity` changes refuse an overflowing effective
f32 gravity product before mutation. This bound is not a stability or physical-accuracy claim.

[`world.ts`](../src/lib/world.ts) keeps the authored configuration and queues slot updates;
[`solver.ts`](../src/avbd3d/gpu/solver.ts) mirrors it in a capacity-bounded internal16B record
per slot. Only the built-in `warmStartBodies` pipeline uses the small integrate layout with
params/bodies/aux; all other solve entries retain their full layout. Body40float/filter8B
strides and exported custom-solver `solveWGSL` text remain unchanged. Custom solve shaders
retain their existing layout and refuse aux writes; their support is not inferred from a regex.
Gravity-scale capability follows the built-in integrator independently of collision geometry.
The default8-buffer device still works; native hulls still need9. Fixed-plan totals include
`buffers.bodyAux`; construction/destruction owns the new buffer.

```mermaid
flowchart LR
  Author["Body option / setGravityScale"] --> Check["Validate scale and effective gravity"]
  Check --> Queue["World: authored config + queued slot updates"]
  Queue --> Aux["Internal aux buffer: 16B per slot"]
  Aux --> Predict["Built-in warmStartBodies: small integrate layout"]
  Predict --> Solve["Existing solve entries and body buffer"]
```

[Reviewed design and compatibility decisions](BODY_AUX_DESIGN.md). M4 Max focused hardware
checks cover standard/SDF free fall, default8-buffer limits, setter, pool reuse, reset/disable,
custom shader compatibility and existing default-scene envelopes. This does not qualify
other hardware, extreme settings, performance or broad physical accuracy. Per-body damping is described below; the CPU dropped-time diagnostic remains separate.

### Per-body velocity damping — 2026-11-10, STE-3328

Source: main `095117c` plus the scoped `feat/ste-3328-damping-20261110` patch. The existing
16 B private auxiliary record now carries `(gravityScale, linearRate, angularRate, 0)`.
`BodyOptions.damping?: { linear?: number; angular?: number }` defaults each missing rate to 0.
`body.damping` is an owned frozen `BodyDamping` pair; `body.setDamping({ linear, angular })`
requires both rates and replaces the pair atomically for the next step. `DampingOptions` and
`BodyDamping` are main-entry types, with no new runtime export. Unknown keys are rejected.

Rates are nonnegative numbers in 1/s whose f32 representation is finite and at most 1000.
Their f32 product with `dt` must be finite; changing `world.dt` checks live bodies and active
pool templates before changing anything. These input bounds are not a stability guarantee.
Tiny rates may round/flush to zero; the getter preserves the accepted input precision.

Only dynamic bodies' incoming velocities decay by `exp(-rate * dt)`, once in the built-in
warm-start predictor before its inertial target, rest test and wind evaluation. The decayed
velocities also become its previous-velocity history. Gravity/constraint responses computed
after that point are not damped again there. This is phenomenological velocity decay, not a
fluid/drag model or spring damping. Fixed/kinematic motion is unaffected. Zero rates skip the
branch. Public `solveWGSL`, body/filter/joint strides, buffer/layout counts and memory budget
stay unchanged; advanced custom-solve modules refuse aux writes. `capabilities.damping`
follows the built-in integrator independently of collision shape support.

Reset/disable retain damping; a new pool lease restores its copied template, and removal/slot
reuse cannot leak rates. As with `setGravityScale`, a setter on a removed handle changes that
retired handle's configuration but cannot upload to its former slot; destroyed Worlds reject it.
See [consumer example](USER_GUIDE.md#per-body-velocity-damping) and
[lifecycle](BODY_LIFECYCLE.md). M4 Max focused numerical/lifecycle checks are feature evidence,
not a performance, large-scene, target-device or physical-correctness qualification.

### Opt-in internal sensor proof — 2026-11-10, STE-3330

Source: protocol commit `6bf85224c524ec32c69709018b2b4a5d37f45e2a` and the scoped
`feat/ste-3330-sensor-proof-20261110` patch; exact checked source hashes accompany the
[dated hardware record](measurements/sensors-proof-2026-11-10.json). This is an **internal
proof**, not public sensor support. `World`, `BodyPool`, their options and `capabilities.sensors`
are unchanged; the capability remains false.

```mermaid
flowchart LR
  Option[Explicit advanced sensorProof mode] --> Flags[CPU-owned boolean flags / numeric private aux.w]
  Detect[Fresh standard narrowphase / no reuse] --> Prepare[Five-storage-buffer sensor preparation]
  Flags --> Prepare
  Prepare -->|keep geometry; mark contacts; zero lambda and penalty| Solve[Private primal and dual guards]
  Prepare --> Watch[Existing ContactWatch / async lifetime-ID events]
  Solve --> Motion[Unconstrained motion for marked pairs]
```

[`sensor-preparation.ts`](../src/avbd3d/gpu/sensor-preparation.ts) defines numeric aux.w=0/1
and contact bit26 **only inside the explicit proof mode**. `GpuSolver3D` prewarms its parity
bind groups and dispatches preparation after standard detection. Private variants in
[`wgsl-solve.ts`](../src/avbd3d/gpu/wgsl-solve.ts) skip marked contacts before force/stiffness
and dual work; the private contact variant strips the marker for feature matching.
The standard proof decoder hides the marker; SDF decoding never does. Default exported and
built-in shader strings, buffer strides and ordinary dispatch schedules stay unchanged.
No new storage buffer or mandatory device feature is added.

The advanced option `sensorProof` and `setSensorFlags` hook are explicitly internal,
experimental spellings, visible through the advanced class/types rather than a supported
sensor API. Construction requires `hulls:false`, rejects custom shaders, and refuses non-null
collision backends before preparation or mutation. A true flag initially requires a stationary
fixed box; the current CPU dynamic-mode check also rejects a later converted slot. This does
not certify arbitrary raw advanced body edits or ongoing moving-sensor validation.
The entire proof mode disables contact/manifold reuse without mutating caller parameters,
even after flags are off. Geometry still consumes normal pair/contact/adjacency capacity.

[Design, frozen criteria and remaining public gates](SENSORS_DESIGN.md) distinguish the bounded
stationary-box/sphere proof from public lifecycle/pool/shape validation, moving and dynamic
sensors, SDF/hulls, overflow and installed-consumer acceptance. No performance, continuous
collision, broad physical-correctness, target-device or human acceptance follows.

### Lazy native activation foundation — 2026-11-10, STE-3330 A1

Source: frozen contract `ad6d75b983059be302369d5d40b0a5a438efa32d`, hardware protocol
`5632b02` and the scoped native-activation patch. [Exact checked-source hashes/results](measurements/native-sensor-activation-2026-11-10.json)
qualify this internal foundation, not a public sensor API. `World`, `BodyPool`,
`BodyOptions` and `capabilities.sensors` remain unchanged/false.

```mermaid
flowchart LR
  Call[Internal ensureNativeSensors / validated flag batch] --> Check[Current uploaded shape and mode preflight]
  Check --> Temp[Instance-local temporary pipelines / parity groups]
  Temp -->|synchronous setup succeeded| Active[Commit lazy native mode and slot flags]
  Active --> Prepare[Existing five-buffer preparation / guarded native solve]
  Replace[Full body replacement] --> Clear[Clear replaced native flags]
  Patch[Masked state or mass patch] --> Keep[Keep uploaded shape / native flags / hull lease]
```

[`GpuSolver3D.ensureNativeSensors`](../src/avbd3d/gpu/solver.ts) compiles only affected
contact/primal/dual variants and preparation, preserving the integrate group and existing
buffers. Temporary setup is committed only after synchronous construction succeeds;
WebGPU validation/device errors remain the device owner's responsibility. The internal
`setNativeSensorFlags` validates/copies the whole batch, resolves duplicates with last
assignment winning, and avoids activation for effective false-only input. Untouched
solvers keep their default generated shader strings/setup/dispatch; activated solvers
retain their resources and disable contact/manifold reuse for life. This is not a
shader-cache or startup/performance claim.

Current uploaded-shape metadata distinguishes boxes, spheres and native hulls from
sails/fallback hulls; unsupported mixing is refused before activation or full replacement.
A masked command preserves actual geometry and hull leases, even when its source Rigid
has an unuploaded shape mark. Full `rewriteBodies`, `rewriteFixed` and `seedFrom` clear
native flags in replaced slots; append starts false. A later public World implementation
must restore authored reset/pool flags after full replacement and before physics.
Aux xyz/w writes preserve one another, and existing DIRTY/DISABLED/COLD semantics remain.

Native hull contacts are selected both when a hull exists at activation and when the
first hull arrives later. Record strides/storage budgets/default exported sources remain
unchanged. **A1 refuses every non-null collision backend after activation, even when
all flags clear.** Owner-safe pipeline switching/SDF transactions remain a coupled-stage
gate; private guards must never interpret SDF bit26. The separate fixed-box proof's
restrictions remain intact. No package-barrel export or public sensor capability is added.

The [design and remaining acceptance](SENSORS_DESIGN.md) separate bounded primitive/hull
source-selection and dynamic-sphere coasting evidence from moving sensors, full native
geometry/lifecycle/pool/overflow/consumer qualification and human/release acceptance.

### Public native sensors

Source: protocol `d6ff00a28e3a4acdb3d7a75ee90fadf5fc9bf9d7` plus this scoped
`feat/ste-3330-public-sensors-20261110` patch (2026-11-10 local). [Checked-source record](measurements/public-sensors-2026-11-10.json)
separates bounded M4 Max acceptance from release/physical/performance claims. Earlier
proof/A1 sections above retain their dated support boundary; this is the current API.

```mermaid
flowchart LR
  Intent[BodyOptions.sensor / Body.setSensor] --> Preflight[Strict boolean / native geometry / ownership admission]
  Pool[Copied pool template / fresh lease ID] --> Preflight
  Preflight --> Lazy[One-time native activation]
  Intent --> Queue[Authored Body state / reauxes]
  Queue --> Flush[Full replacements, lifecycle, aux xyz, restored sensor flags]
  Flush --> Detect[Standard narrowphase / fresh detection]
  Detect --> Guard[Marked contacts / no force or stiffness]
  Detect --> Watch[Independent reportContacts / async begin-end]
  Watch --> Identity[Step-stamped lifetime-ID observations / bounded loss]
```

`BodyOptions.sensor?: boolean` defaults false; readonly `body.sensor` and
`body.setSensor(boolean)` expose authored state. Validation precedes allocation or
metadata mutation. It applies on the next submitted detecting step; flush/read do
not invent overlap events. A removed handle changes only its own validated metadata.
Reporting remains explicit/independent. Existing gravity/damping/forces/constraints
remain active; fixed-fixed and joint/group exclusions remain unchanged.

World restores current authored flags after reset/full replacement and clears parked
slots before reuse. Pool templates are copied and prewarmed, lease edits stay local,
new leases restore template intent with new IDs. `contacts.ts`/`identity.ts` retain
captured lifetime attribution and end-before-begin ordering; event body references
are handles, not historical snapshots of `body.sensor`. Sensor collision impulse is
zero, with existing geometric point/normal semantics and bounded overflow/loss.

Capability `sensors` is true only for built-in standard native support; hull sensor
pairs additionally require native negotiated hulls. Fallback hull mixing is refused
in either admission direction. SDF/custom/preparing states refuse true sensor intent.
First use locks the solver to fresh native detection and refuses non-null backends
for life, even after all sensor flags clear: use a separate/recreated World for SDF.
No new World opt-in or mandatory optional device feature is added. Default false
bodies do not activate/compile sensor pipelines. No no-reuse performance claim.

Raw advanced standard contacts now declare `STANDARD_CONTACT_METADATA_VERSION = 1`,
`STANDARD_SENSOR_BIT = 0x04000000`, and feature mask `0x03ffffff` (bits0..25). Apply
these only to standard native keys; SDF IDs occupy bit26. `readContactList` masks the
marker only on activated native/proof standard records. Body/filter/contact strides
and default/exported shader strings are unchanged.

[Trigger-zone task and reset/dispose guidance](USER_GUIDE.md#sensors-and-trigger-zones) ·
[Design, frozen fixtures and limitations](SENSORS_DESIGN.md).

### Isolated restitution research — 2026-11-10, STE-3329

[`restitution.ts`](../src/avbd2d/experiments/restitution.ts) subclasses the f64 2D reference's
Manifold through an opt-in CPU wrapper; it never edits the reference or enters the public
library/build graph. [`tools/restitution-experiment.ts`](../tools/restitution-experiment.ts)
runs fixed drop/rest cases and separates measurement-harness success from method eligibility.
Both GPU-like parameter variants failed the original height criterion. The public library had no
restitution at this checkpoint. The 3D implementation below uses a separate velocity pass. [Protocol and measured limits](RESTITUTION_DESIGN.md).

```mermaid
flowchart LR
  Contract[Predeclared CPU experiment] --> Host[Fixed drop/rest report host]
  Host --> Wrapper[Opt-in restitution Manifold subclass]
  Wrapper --> Ref[Unmodified f64 2D reference]
  Ref --> Record[Impact rows / sampled apex / exact zero control]
  Record --> Gate[Original gates / ineligible or unknown]
```

### Bounded qualification tooling — 2026-11-10, STE-3354

Source: main `f9562db` plus the protocol committed as `6d1fb00` and this scoped
`feat/ste-3354-qualification-20261110` implementation. This is a direct-solver tool,
not a package export or proof of `World`/consumer support.

```mermaid
flowchart LR
  Protocol[Predeclared rows and criteria] --> Tool[qualification CLI / pure core]
  Tool --> Runner[Existing runOne with observed adapter factory]
  Runner --> Adapters[Rapier CPU or GpuSolver3D]
  Adapters --> Replay[Timed pass and per-step validation replay]
  Replay --> Judge[Independent shape metrics / pass, fail, unknown]
  Judge --> Report[Source-qualified JSON after owned-device cleanup]
```

[`qualification.ts`](../tools/qualification.ts) owns adapter assessment, the optional Dawn
session and new-file-only JSON output. [`qualification-core.ts`](../tools/qualification-core.ts)
freezes the three small scenes, wraps only owned adapters, records separate wall intervals and
judges the existing metrics. Device errors stop later GPU rows; absent metrics stay unknown.
[Protocol, exact command, thresholds and limits](QUALIFICATION_MATRIX.md). No v0 report unlocks
a timing comparison; no broad matrix, renderer, target-device or physical qualification follows.

### Public-World repeatability diagnostic — 2026-11-10, STE-3003/F1

[`tools/world-determinism.ts`](../tools/world-determinism.ts) owns a qualified Dawn device;
its [pure runner](../tools/world-determinism-core.ts) creates two sequential fixed-storage
Worlds through the public API, takes one final body read each and compares declared float32
fields exactly. It adds no solver switch, package entry or replay guarantee. Device/cleanup
errors fail the published result even when the compared words match.
[Protocol and bounded source-qualified observation](WORLD_DETERMINISM.md).

```mermaid
flowchart LR
  Host["Qualified device; fixed authored inputs"] --> First["World1: step, final read, destroy"]
  First --> Second["World2: step, final read, destroy"]
  Second --> Compare["Compare final public body words"]
  Compare --> Finish["Drain/destroy owned device; finalize diagnostic report"]
```

### Internal native pose-cache draft — 2026-11-10, STE-3349

[`src/bake/pose-cache.ts`](../src/bake/pose-cache.ts) is pure CPU code, with no GPU/Three/DOM/Node
imports. It is an **internal v0 draft**, not a package entry, library-build output or a stable
file format. The existing pose-capture/player keeps its separate provisional JSON schema.
No recorder, DCC interchange, solver checkpoint or input replay is implied.

```mermaid
flowchart LR
  Input["Authored metadata + poses + distinct caller cacheId"] --> Validate["Counts/byte budgets, conventions, lifetimes and values"]
  Validate --> Encode["Manifest + LE chunks; header-bound frame CRC"]
  Encode --> Strict["Strict decode OR explicit verified-prefix recovery"]
  Strict --> Sample["Owned CPU arrays; bounded pose sampling"]
```

The codec validates budgets before allocating/large pose scans, copies caller data, freezes
validation constants and never returns an invalid empty-body recovered cache. Frames are tied
to their bake/chunk through a caller-assigned ID and running CRC; this is accidental integrity
at CRC-32 strength, not authentication. Reusing IDs or checksum collisions remain limits.
[Format, recovery boundary and v1 gates](POSE_CACHE.md); [review findings and lead fixes](audits/pose-cache-review-20261110.md).

### Demo gallery — 2026-11-09, STE-3288

Source base `34a8f78a1da40a69ed839bec09e44c32e6194490` plus the gallery topic overlay.

`/examples/` renders [`src/gallery/catalog.ts`](../src/gallery/catalog.ts), plain data with no imports,
through DOM-free [`filter.ts`](../src/gallery/filter.ts) and [`main.ts`](../src/gallery/main.ts). It
never loads the solver, Three.js, Rapier or a GPU device. On the 2026-12-11 release candidate
(base `45b7d1a2`), bare `/` forwards to this page before importing the viewer. Explicit
`/index.html` and viewer query links load the playground. The gallery uses WebP captures. Highlights links to twelve
live demos. All demos and Compare use the same catalog and share URL filters.
On the 2026-12-14 topic based on `b961a55d`, `?path=play|build|study` selects a gallery introduction.
The [paper cases page](../examples/paper-cases.ts) runs two fresh [CPU cases](../examples/paper-cases-scene.ts)
in lockstep for 1,200 steps. It displays the selected case and exports both sets of final-second means
to JSON on request. No GPU World or timing comparison is involved in the solve.
The `libraryExample` flag preserves the public-import checks across topic changes.
[Hair panel](../examples/hair-panel.ts) handles framing and queued style changes.
In the 2026-12-11 review build, [Hair](../examples/hair.ts) loads the CC0 head once,
uses the gallery scalp boundary for root shading and supplies the shared geometry to both
solvers. The temple sweep is a render adjustment. Collision still uses a sphere and capsules.
[Rope](../examples/rope.ts) picks against the last readback. Dragging drives the crate's
velocity or a particle target. Pulley routes the rope over a low-friction fixed guide.
The 2026-12-11 review uses a 2 m beam axis with 3.42 m of clear width.
[Portrait fitting](../examples/hair-portrait.ts) reshapes the gallery head once at load.
The visible hair follows that narrower contour in head space. Guide collisions retain the reference sphere.
The public hair page uses [gesture curves](../examples/hair-scene.ts) for Shake and Nod.
The [high and low ponytails](../examples/hair-tied.ts) fit a fixed crown to the skull and anchor
the dynamic guides at a disc inside the elastic. Both solvers step the free tail. The strand shader
adds volume at the tie and styles the waves. Show guides displays the underlying simulation.
In the December 11 portrait pass, Shake and Nod accentuate the captured head angle by 14%
before the transition blend. Drag release is underdamped. The sweater and sleeves close independently
at the waist. Crop and Shoulder keep wider ribbons through the ends without adding simulated guides.
The gallery renderer follows a single guide across divergent locks and fits drawn strands around
the cheeks, neck and sweater. Eight added neck rings blend toward the stationary collar on the CC0
upper-body mesh. Both simulation paths keep the neck capsule aligned to the chest during a nod.
In the local gallery (2026-12-11), the strand kernel runs neighbour repulsion (hair-volume.ts) and optional Grab, Comb or Wind impulses (hair-tools.ts → hair-brush.ts) before integration on the same GPU buffers. Grab selects the front layer of free guide particles once per stroke. Fixed root neighbours approximate volume and can miss crossing locks. Library rods and evaluation runs omit both passes.

The gallery strand kernel uses 0.06 contact friction on Crop and Shoulder to reduce sticking after turns, and 0.16 on the other styles. The evaluation retains its 0.5 default.
The [jelly tray](../examples/jelly-pour-scene.ts) uses 240 Hz, Poisson ratio 0.46 and
a rigid contact margin of 2% of particle radius. Larger pours retain 120 Hz.
The 2D renderer gives thin cards a two-pixel minimum on screen only. Solver dimensions stay unchanged.
The five humanoid examples load [Blender Studio GLBs](../public/mannequins/) through
[studio-skin](../examples/studio-skin.ts). [Studio contact](../examples/studio-contact.ts) estimates limb
sections from the weighted vertices. The runway uses the same posed skeleton for
[direct skinning](../examples/runway-skin.ts) and 44 collision shapes. [Pattern clearance](../examples/posed-capsules.ts)
runs before cloth creation. The procedural walk drives the public runway. The 2026-12-11 local
review uses a matte mannequin lofted from reference proportions. The
[linen shirt](../examples/runway-tailoring.ts) uses this skeleton for its collar, sleeves,
placket and buttons. The linen trousers and silk dress use the existing one-layer
cloth solver. Shirt-to-trousers contact is not simulated. The two walking crowds retain 11 shapes per figure and instanced
body-buffer skinning. Ragdolls retain their existing physical shapes.
[Jelly moulds](../examples/jelly-mould.ts) map visual vertices to eight particle slots each.
[Surface rendering](../examples/jelly-surface.ts) reads those positions on the GPU. Contacts still use the cube lattice.
In the December 11 review build, batches above 64 retain the moulds with fewer facets and alpha blending.
The old `skin=classic` switch is retired. Volume inspection shows the underlying tet surface.
[Picking](../examples/jelly-pick.ts) reads once per press and intersects the deformed surface in Jelly view
(or approximate bounds in diagnostic views). Eight nearby particles follow one damped target via finite
stiffness attachments until release. Drawing and dragging require no per-frame pose readback.
The [offline exporter](../tools/studio-mannequins.py) creates the three levels of detail.
The procedural model remains a fallback. These changes are confined to examples and their scene settings. The library interface is unchanged.
Scene links use only existing `?scene=` handling (3D `/`, `/2d.html`, `/compare-side.html`).
[Rapier's demos](../examples/rapier-demos.ts) (2026-12-29, STE-3787) build one engine-neutral scene
([scenes](../examples/rapier-demos-scenes.ts)) in Rapier, in a [worker](../examples/rapier-demos-worker.ts), and in a
[`World`](../examples/rapier-demos-avbd.ts) on the page's device, and draw both from pose buffers with one camera. The
page's links are `?demo=&n=&sleep=0`; the library interface is unchanged.
[`tests/gallery.test.ts`](../tests/gallery.test.ts) reads the real registries, menu and Vite inputs,
so a new listed scene, comparison case or page without a gallery entry fails CPU tests.

```mermaid
flowchart LR
  Registries[Scene registries / menu / CASES / Vite inputs] -.checked by tests.-> Catalog[catalog.ts data]
  Catalog --> Filter[filter.ts search + URL state] --> Page[examples/index.html]
  Page -->|links only| Demos[Existing demo pages]
```

Library examples and package names (2026-12-08, STE-3288, base `ed3fa12`): the "Build with the library"
examples import only `three-avbd`, its exported subpaths, Three.js and files beside them in `examples/`
(`tests/library-examples.test.ts`). Nothing in the package changed: `package.json` `exports` is still
the list, and in the repository each entry maps to its `src/lib` source.

```mermaid
flowchart LR
  Exports[package.json exports] --> Entries[scripts/source-entries.ts]
  Entries --> Vite[vite.config.ts alias] --> Pages[library example pages]
  Entries --> Hook[scripts/use-source.ts: Node --import] --> Tests[pnpm test / test:gpu, scripts]
  Paths[tsconfig.json paths] -.held equal by test.-> Entries
  Pages --> Load[scene-file.html: World.load / describe] --> Files[examples/scenes/*.scene.json]
```

### Demo UI consistency overlay — 2026-11-09, STE-3288

Based on gallery head `da7c6197189ae69f1970b2381219e594ea50d801`, the shared
`src/ui/tokens.css` contains namespaced light/dark primitives only. Each owning page
maps the intended set; it does not acquire a renderer or change solver settings.
`src/ui/viewer-ui.ts` supplies tested shortcut/solver-availability policies;
`src/comparison/labels.ts` names existing case IDs without changing report identity.
`examples/startup.ts` handles example startup failures/owned reverse-order cleanup,
`examples/interlocking-progress.ts` formats readback-based step status, and
`src/sdf-released/framing.ts` preserves an orbited camera across same-scene rebuilds.
These are UI contracts, not new public library APIs or physical qualification.

```mermaid
flowchart LR
  Tokens[UI brand primitives] --> Pages[Gallery / viewers / examples / SDF / comparisons]
  Policy[Viewer shortcut and backend policy] --> Viewers[2D / 3D controls]
  Cases[Stable comparison case IDs] --> Labels[Descriptive labels] --> Pages
  Study[Study pose readback] --> Progress[Quiet step status]
```

### Pose capture and playback example — 2026-11-09, STE-3003 (partial)

Source base `fc12420916470384ff5be5fce9e11f7ce5f412f4`, branch
`feat/ste-3003-pose-capture-20261109` plus the pose-example patch at qualification; Git history
identifies its delivered revision. Example flow with the
current public API only; no library, solver, package-export or serialization change. In Node with Dawn,
[`examples/pose-capture.ts`](../examples/pose-capture.ts) creates a `World` on a hardware adapter
(reusing the trial's adapter assessment), steps it, `await world.read()` after each step, and writes
one JSON track (new file only). [`examples/pose-track.ts`](../examples/pose-track.ts) is the pure
provisional schema, validator and sampler; [`examples/pose-playback.ts`](../examples/pose-playback.ts)
imports it, not the library, and draws an `InstancedMesh` per shape. The track is transforms only (no
velocities, events or restorable state) and an example-local format, not the interchange exporter or
snapshot proposed in P-2 of the maturity audit. A bounded 2026-11-09 M4 Max/Metal run captured
six dynamic bodies plus the floor for 30 steps, then loaded the resulting 31 frames in the
hardware WebGPU player. Pause/scrub/reset/reload and invalid-file preservation were observed;
this is workflow evidence, not physical correctness, deterministic replay or scale qualification.

```mermaid
flowchart LR
  World[World.create device + step + read, public API] --> Capture[pose-capture.ts CLI]
  Capture -->|new JSON file| Track[(pose track, provisional)]
  Track -->|user selects file| Playback[pose-playback.ts]
  Validator[pose-track.ts validate + sample] --> Capture
  Validator --> Playback
  Playback --> Three[Plain Three.js InstancedMesh, no World]
```

### Initialization diagnostics — local overlay, 2026-11-07

`World.create({ renderer })` wraps renderer-init rejection with hardware WebGPU / secure-origin
context and preserves the original rejection as `Error.cause`. It does not dispose the caller's
renderer or reset/reload authored state. WebGL fallback still rejects before solver allocation.
The standalone consumer owns its renderer, so a startup failure retires that renderer and any
created World and displays the failure. Its continuous loop drops hidden-tab elapsed time,
starts/resumes with a zero delta and bounds subsequent deltas to 0–0.1 seconds. Resize refreshes
DPR with a cap of 2 (invalid DPR uses 1). These are source and device-free fixture contracts,
not new device-loss recovery, runtime/visual qualification or performance claims. Existing GPU
state/lifecycle contracts are unchanged; no solver or persistence format is added.

### Entries, persistence and assets

[`package.json`](../package.json) and [`tsconfig.lib.json`](../tsconfig.lib.json) define
six ESM/type entry points: root, `advanced`, `sdf`, `queries`, `pool`, `cook` (`cook` since 2026-12-06,
STE-3770; five before). They emit to `build/`;
the package includes build output, README, license and notices, not the site's fixtures.
[`vite.config.ts`](../vite.config.ts) separately builds `dist/`: the 3D/2D demos,
SDF showcase/gears/released scenes, comparison pages, benchmarks/results and examples.
`pnpm dev` uses strict port 5317. Attribute browser evidence to the actual source
checkout serving that port; a different running checkout is not this version.

Physics state and caches live in process/GPU memory; there is no application database,
account service or server-side world persistence in this architecture. Demo-local
`localStorage` holds device/build budgets, UI state and imported benchmark reports
([device-budget](../src/ui/device-budget.ts), [build-progress](../src/ui/build-progress.ts),
[title-card](../src/ui/title-card.ts), [results](../src/results/main.ts)). These are not
world save files. Released SDF scenes fetch Vite-emitted local fixture URLs lazily via
[`readBrowserAsset`](../src/sdf-released/assets.ts). Baking workers are local computation,
not remote services. JSON measurements/source manifests are research outputs whose
device, settings and provenance must accompany performance claims.

| Area | Responsibility / representative source |
|---|---|
| `src/lib/` | Public handles, lifecycle, rendering bridge, exports and storage policy |
| `src/avbd3d/ref/`, `src/avbd2d/ref/` | Reference/oracle implementations; SDF preparation under `ref/sdf/` |
| `src/avbd3d/gpu/`, `src/avbd2d/gpu/`, `src/avbd2d/soa/` | GPU kernels/layouts and 2D CPU SoA validation path (test and benchmark only: the 2D playground offers the reference and the WebGPU solver, 2026-12-03) |
| `src/avbd3d/gpu/solve-stage.ts` | The 3D solve stage's host (layouts, pipelines, solve, integrate and pass-constant groups, pre-pass and primal-pass lists, solve encode and pass-constant upload over a `SolveStorage`; 2026-12-03) |
| `src/avbd3d/gpu/targets.ts`, `wgsl-targets.ts` | Kinematic targets (D1-6, STE-3654, 2026-12-03): the `applyTargets` (before `warmStartJoints`) and `moveTargetAnchors` (after it) pre-passes, their layout and group, and the host copies of the target and link records; link kinds world anchor, fixed body, (D2-2, STE-3655, 2026-12-03) pinned particle and (D2-3, 2026-12-03) skinned pin and anchor, a head and influence records, driven by a skinned variant of the module compiled at the first; made only with `maxTargets > 0` |
| `src/lib/target-poses.ts` | Target groups' bulk poses (D2-1, STE-3655, 2026-12-03): validation and packing of 7-number poses and column-major 4x4 matrices into a group's preallocated `Float64Array`, with no allocation per target (since D2-6, 2026-12-03: lengths by `Math.sqrt` of the sum of squares, `Math.hypot` only on over- or underflow, as `Math.hypot` boxed its arguments, ~300 B a matrix) |
| `src/lib/skeleton-binding.ts` | Skeleton binding (D2-6, STE-3655, 2026-12-03): `SkeletonBinding` (`World.bindSkeleton`), bound bones to a target group, capsule/sphere/box proxies driven by their bones, pins and attachments of particles to bones or to a SkinnedMesh's skin weights remapped to the bound targets; public World API only |
| `src/lib/cloth.ts`, `cloth-topology.ts` | Cloth (D3-1, STE-3653, 2026-12-03): `World.addCloth` and the `Cloth` handle (`cloth.ts`: option checks, painted attributes, masses, constraint groups, pins, `repaint`), and the pure host extraction behind it (`cloth-topology.ts`: weld, degenerate triangles, edges, hinges and bend pairs, area, one-rings for normals); public World API only, no solver, WGSL, buffer or descriptor row. Since D3-4 (2026-12-03) `bending` makes `World.addBending` elements on the hinges (`ClothBending` groups); the bending record, its WGSL variants (`avbd3d/gpu/wgsl-bending.ts`) and the CPU reference (`avbd3d/ref/bending.ts`) are the solver's. Since D3-5 (2026-12-04) `aero` makes `World.addAero` elements on the triangles (`cloth.aero`); the record, `avbd3d/gpu/wgsl-aero.ts` and `avbd3d/ref/aero.ts` are the solver's. Since D3-6 (2026-12-04) `damping` passes Rayleigh damping to its finite distance groups and bending groups; the record word, `avbd3d/gpu/wgsl-damping.ts` and the reference's `damping` fields are the solver's. Since 2026-12-04 (STE-3653) `tethers` makes one strain-limited `addDistanceConstraints` group from the anchors (`cloth.tethers`), its pairs from `cloth-tethers.ts` (a multi-source shortest path over the edges, host side, plain arrays); no solver change |
| `src/avbd3d/ref/hinge.ts`, the hinge text of `src/avbd3d/gpu/wgsl-solve.ts` | Hinges (STE-3336/3337/3338, 2026-12-03): the reference `Hinge` (opt-in: the oracle's forces are untouched) and the GPU variant it validates; `examples/hinges-scene.ts` (20-link chain, 200 ragdolls on stairs) through `World` |
| `src/avbd3d/ref/tet.ts` | Tetrahedral soft bodies, CPU reference (D5 slice 1, STE-3658, 2026-12-04): `TetElement` (Stable Neo-Hookean, Smith et al. 2018 Eqn. 11 without the log term; per-particle gradient and exact PSD 3 × 3 block in the particle solve; no dual), `snhParameters`/`lame`, `latticeTets` (5 tets a cell) and the test-only `ParticlePlane`; opt-in, so the oracle's forces and solver are untouched; validated by `tests/tet-reference.test.ts`. Since slice 2 (2026-12-04) the reference the GPU element is validated against; `latticeTets` and `snhParameters` are exported from the package. Since 2026-12-05 (branch `ste-3658-tet-damping`) opt-in `TetElement.damping` β: strain-rate (Kelvin–Voigt) damping, the reference for the GPU's since 2026-12-05 (branch `ste-3658-tet-damping-gpu`), validated by `tests/tet-damping-ref.test.ts` (SOFT_BODY_DESIGN §8 item 2); β finite and at least 0, a RangeError otherwise (2026-12-05, branch `ste-3658-tet-damping-check`); the stamp's geometric term, the magnitude of γ until then, is clamped since 2026-12-05 (branch `ste-3658-tet-damping-clamp`): max(wγ, −λ_min(P)), λ_min by Jacobi (FINDINGS 2026-12-05, the A-against-D comparison) |
| `src/avbd3d/gpu/wgsl-tet.ts`, `src/lib/particles.ts` `TetElements`, `World.addTets` | Tet elements on the GPU (D5 slice 2, STE-3658, 2026-12-04): the `T_TET` record (`layout.ts`), the particle-primal and topology rewrites compiled at the first tet (`GpuSolver3D.enableTets`, `appendTets`, `setTetsEnabled`), and the World's handle; validated by `tests-gpu/tet.gpu.test.ts` (single steps against `TetElement`, World envelopes); measurements in `scripts/tet-measure.ts`, the lone-tet drift and its fix (the displacement-gradient form, slice 3) emulated in `scripts/tet-rest-drift.ts`. Since 2026-12-05 (STE-3658 roadmap item 2, branch `ste-3658-tet-damping-gpu`) the opt-in damping rows (`TetOptions.damping`, `appendTets`' `damping`, `enableTetDamping`; β in `J_TET_DAMPING`), validated by `tests/tet-damping-variant.test.ts` (texts) and `tests-gpu/tet-damping.gpu.test.ts`; the jelly pour's `?damping=` (ms) |
| `World.addTets({ collide })`, `tetExclusions` (`src/lib/world.ts`), `particlePairMarginFraction` (`wgsl-particle-margin.ts`) | Tet contact (D5 slice 3, STE-3658, 2026-12-05): colliding tet bodies through the self-collision broadphase, the pairs sharing a tet kept apart through `excludeParticlePairs` (tied to the tet's slot), and the opt-in pair margin; validated by `tests/tet-contact.test.ts`, `tests-gpu/tet-contact.gpu.test.ts` and `tests/particle-margin-variant.test.ts`; the exclusions' cost in `scripts/tet-measure.ts exclusions`; page `examples/jelly-pour.html` (`jelly-pour-scene.ts`) |
| `src/avbd3d/ref/rod.ts`, `src/avbd3d/gpu/wgsl-rod.ts`, `src/lib/particles.ts` `RodElements`, `World.addRods` | Cosserat rods (STE-3657, 2026-12-08): the CPU reference element and orientation pass (`CosseratRod`, `Solver.rodOrientation`), the `T_ROD` record and its GPU variants (`GpuSolver3D.enableRods`, `appendRods`, `setRodsEnabled`), and the World's handle; validated by `tests/rod-ref.test.ts` (energy descent, a helix at rest, a cantilever against the discrete chain, a twist carried into position) and `tests-gpu/rod.gpu.test.ts` (single steps against the reference, a 60 s f32 run) |
| `src/lib/tet-surface.ts`, `src/lib/mesh.ts` `TetMesh`, `tetGeometry` | Tet bodies drawn (STE-3658, 2026-12-05, soft-body roadmap item 1 step one): `tetSurface` (boundary faces of any tet list, wound outward) and `TetMesh` (one mesh for any number of `TetElements`, each surface particle placed at its slot in the vertex shader, one-ring normals as `ClothMesh`'s, optional `offset` along the normal); validated by `tests/tet-mesh.test.ts`; used by `examples/jelly-pour.html` |
| `src/avbd3d/gpu/wgsl-joint-pull.ts` | A fixed joint's pull threshold apart from its fracture word (STE-3338, 2026-12-04): the rewrite of the fixed joint's fracture test that reads `J_PULL` (`rA.w`), compiled at the first joint with `JointSpec.breakPull`; the reference is `Joint.fracturePull`; validated by `tests-gpu/joint-pull.gpu.test.ts`, host side in `tests/joint-pull.test.ts` |
| `src/avbd3d/gpu/wgsl-gyroscopic-midpoint.ts` | Gyroscopic midpoint (STE-3696 follow-on, 2026-12-04): the opt-in rewrite of `warmStartBodies`' `gyroscopicSpin` call to `gyroscopicMidpoint` (implicit midpoint rule, three Newton steps), applied right after the body-frame inertia rewrite with `gyroscopicMidpoint`; the reference is `gyroscopicMidpoint()` in `src/avbd3d/ref/solver.ts`; validated by `tests/gyroscopic-midpoint.test.ts` and `tests-gpu/gyroscopic-midpoint.gpu.test.ts` |
| `src/avbd3d/gpu/wgsl-exact-spin.ts` | Exact spin (STE-3698, 2026-12-04): the opt-in rewrite of `updateVelocities`' angular velocity line, the exact inverse of `qadd` (`2 vec(Δq) / (Δq.w h)`, `Δq.w` floored at ½), applied last to every built-in solve module with `exactSpin`; the reference is `exactSpin()` in `src/avbd3d/ref/solver.ts`; validated by `tests/exact-spin.test.ts` and `tests-gpu/exact-spin.gpu.test.ts` |
| `src/avbd3d/gpu/wgsl-moving-support.ts` | Moving support (STE-3761, 2026-12-05; the World default since 2026-12-08, STE-3773, opt-in on `GpuSolver3D`): the rewrite of `warmStartBodies`' rest test with `startAtRestMovingSupport` (not started at rest against a fixed body moving by its velocity), compiled into `warmStartBodies`' own module, whose group gains adjacency and manifolds; no CPU reference (it has no `startAtRest`); validated by `tests/moving-support-variant.test.ts` and `tests-gpu/moving-support.gpu.test.ts`, the brick rings and cost in `scripts/moving-support.ts` |
| `src/avbd3d/gpu/wgsl-particle-guess.ts` | Inertial initial guess for particles (STE-3657, 2026-12-11): the opt-in line after `warmStartBodies`' adaptive weight with World `particleGuess: 'inertial'` (`inertialParticleGuess`: a particle starts from the full prediction, w = 1; rigid bodies keep the adaptive guess), compiled into `warmStartBodies`' own module on the default's group; composes with the rest-start and moving-support rewrites; GPU only (the CPU reference keeps the adaptive guess); validated by `tests/particle-guess-variant.test.ts` and `tests-gpu/particle-guess.gpu.test.ts`, the hair scene in `scripts/strand-eval.ts` (RODS_DESIGN §8.13) |
| `src/avbd3d/gpu/wgsl-rest-start.ts` | Rest start for rigid bodies only (STE-3773, 2026-12-06): the opt-in rewrite of `warmStartBodies`' slow test with World `startAtRest: 'rigid'` (`startAtRestRigidOnly`: a particle is never started at rest), compiled into `warmStartBodies`' own module on the default's group; composes with the moving-support rewrite; no CPU reference (it has no `startAtRest`); validated by `tests/rest-start-variant.test.ts` and `tests-gpu/rest-start.gpu.test.ts`, the scenes in `scripts/rest-start.ts` |
| `src/avbd3d/gpu/wgsl-tread.ts` | Finite rolling treads (STE-4474, 2026-12-31, `f0ab72e9`). Native and compound convex pairs share `rollingPair`. The terrain path shares the edge and friction helpers. `wgsl-ccd.ts` adds the relative sweep against a fixed hull. |
| `src/avbd3d/gpu/wgsl-ccd-convex.ts` | Linear hull sweeps for native and compound contacts, impact anchors and mass scaling (STE-4492, 2026-12-31, `7f8182b4`). The broadphase in `wgsl-ccd-dynamic.ts` supplies incoming pairs. Checked against independent projections in `tests-gpu/ccd-convex.gpu.test.ts`. |
| `src/avbd3d/gpu/wgsl-ccd-rotation.ts` | Optional angular sweeps, impact time, rotating contact frame and fixed-plane guard for boxes and hulls (STE-3746, 2027-01-01, `dc0bf553`). See [rotational CCD](#angular-ccd). |
| `src/avbd3d/gpu/wgsl-ccd-round.ts` | Sphere and capsule support, closest points and finite side contacts for the native and compound angular sweeps (STE-4496, 2027-01-01, `989d0429`). |
| `src/avbd3d/gpu/wgsl-ccd-children.ts` | Parallel angular child sweeps and per-parent contact selection, dispatched by `collision-stage.ts` (STE-4496, 2027-01-01, `42b0b8a9`). |
| `src/avbd3d/gpu/wgsl-capsule-hull.ts` | Capsule against convex hull (STE-4440, 2026-12-30): `capsuleHull` for the contacts modules with native hulls and capsules (`CAPSULE_AND_HULL_WGSL`, in place of `CAPSULE_WGSL`) and for the geometry module's compound variant (`COMPOUND_CAPSULE_HULL_WGSL`); its keys are in `compound-keys.ts` (`CAPSULE_HULL_EDGE`, `CAPSULE_HULL_POINT`). No CPU reference (it has no hull narrowphase); validated against exact geometry by `tests-gpu/capsule-hull.gpu.test.ts` |
| `src/avbd3d/gpu/units.ts`, `src/avbd3d/gpu/wgsl-units.ts` | World units (STE-4434, 2026-12-30). `units.ts` checks and completes `WorldOptions.units` and scales a module's text to them; `wgsl-units.ts` is the table of every shader constant and line that holds a number with a unit, applied last, as a module is made, and only with `units`. The collision, solve, CCD turn, restitution, mesh contact, strand and push modules go through it |
| `src/avbd3d/gpu/wgsl-rigid-margin.ts` | Optional contact margin by shape size (STE-4519, 2027-01-02). Shared by the native contact writers, gravity support, CCD, restitution and contact events. |
| `src/avbd3d/gpu/wgsl-gravity-warm-start.ts` | Optional support pass for resting boxes and the matching free-fall prediction in `warmStartBodies` (STE-4516 / STE-4518, 2027-01-01, `1922d3ba`). Uses the current contact parity and the spent topology fill counters. `collision-stage.ts` also uses its `gravityRefsWGSL` variant to refresh stopped boxes before clipping (2027-01-01, STE-4516). Also walks unbranched chains through sorted adjacency and the joint endpoint table before seeding joint forces (STE-4517, 2027-01-02). |
| `src/avbd3d/gpu/wgsl-rest-support.ts` | Rest start for held-up bodies only (STE-4395, 2026-12-29): the opt-in rewrite of `warmStartBodies`' slow test with `startAtRestHeldUp` (a slow body starts at rest only while its contacts' last forces hold half its weight; `'loose'`, 2026-12-30, asks only bodies held by contacts alone), compiled into `warmStartBodies`' own module on a group with contacts, adjacency and manifolds; composes with the rigid-only and moving-support rewrites; no CPU reference (it has no `startAtRest`); validated by `tests/rest-support-variant.test.ts` and `tests-gpu/rest-support.gpu.test.ts` |
| `src/avbd3d/gpu/wgsl-friction-reset.ts` | (2026-12-06: also the opt-in friction penalty cap, `frictionPenaltyCap`, the same branch lowering a clamped row to μ × its normal penalty.) Friction penalty reset (STE-3763, 2026-12-05): the opt-in rewrite of `dualManifold`'s stick update with `frictionPenaltyReset` (a contact the cone clamps drops its tangential penalties to `PENALTY_MIN`), applied to every solve module after the other variants; no CPU reference counterpart; validated by `tests/friction-reset-variant.test.ts` and `tests-gpu/friction-reset.gpu.test.ts`, logged cells in `scripts/friction-reset.ts` |
| `src/avbd3d/gpu/wgsl-static-friction.ts` | Static friction floor (STE-4407, 2026-12-31). `CollisionStage3D` applies the opt-in warm start in the built-in narrowphase, `copyContacts` and `emitStaged`, after the anchor rules and before friction combining and unit scaling. |
| `src/avbd3d/gpu/wgsl-shared-friction.ts` | Shared friction penalty (STE-3787, 2026-12-29): the opt-in rewrite of `dualManifold`'s two tangential ramp lines with `sharedFrictionPenalty` (both rows ramp by β times the length of the slip), applied to every solve module after the friction reset or cap; no CPU reference counterpart; validated by `tests/shared-friction-variant.test.ts` and `tests-gpu/shared-friction.gpu.test.ts` |
| `src/avbd3d/gpu/wgsl-release-sliding-anchors.ts` | Release sliding anchors (STE-3764, 2026-12-05): the opt-in rewrite of the built-in contacts module with `releaseSlidingAnchors` (a contact whose last tangential force was at the cone, `SLIDING_CONE_FRACTION` of μ\|λ_n\|, takes fresh anchors in the narrowphase and has its stick bit cleared and its B anchor moved in `copyContacts`), applied last to every contacts module, and since slice 2 (2026-12-05) `releaseSlidingAnchorsEmitStagedWGSL`, the same two edits in `emitStaged` (meshes, heightfields, compounds: the stick warm start and the compound reuse branch), applied last in `emitCode`; not SDF; the reference is `Solver.releaseSlidingAnchors` (`src/avbd3d/ref/manifold.ts` `initialize`); validated by `tests/release-sliding-anchors-variant.test.ts`, `tests/release-sliding-anchors-ref.test.ts`, `tests-gpu/release-sliding-anchors.gpu.test.ts` and `tests-gpu/release-sliding-anchors-geometry.gpu.test.ts`, the mechanism in `scripts/release-sliding-anchors.ts` and the pours in `scripts/release-sliding-anchors-geometry.ts` |
| `src/avbd3d/gpu/wgsl-stick-by-force.ts` | Stick by force (STE-3767, 2026-12-05): the opt-in rewrites with `stickByForce`. In `dualManifold` the stick bit is set from the force (\|λ_t\| < `STICK_FORCE_FRACTION` μ\|λ_n\|, λ_n pushing) and cleared otherwise. In `copyContacts` and `emitStaged`'s compound reuse, a contact whose bit is clear has its B anchor moved under A's along the tangents. Applied last to every solve module, contacts module and `emitStaged`. The reference is `Solver.stickByForce`. Validated by `tests/stick-by-force-variant.test.ts` and `tests-gpu/stick-by-force.gpu.test.ts`; the tables, pour and cost are in `scripts/gpu-stick-by-force.ts`. Bound 6 was missed (FINDINGS). Added 2026-12-06: `stickSlipLimitWGSL`, the opt-in `stickSlipLimit` beside it (the bit is also cleared when the anchors are that far apart along the plane; one line of the dual; `tests/stick-slip-limit.test.ts`, `tests-gpu/stick-slip-limit.gpu.test.ts`). |
| `src/avbd3d/ref/slider.ts`, `src/avbd3d/gpu/wgsl-slider.ts` | Sliders (STE-3339, 2026-12-29): the reference `Slider` (opt-in: the oracle's forces are untouched) and the GPU rows it validates (`tests-gpu/slider.gpu.test.ts`); through `World` in `tests-gpu/world-slider.gpu.test.ts`, host side in `tests/world-slider.test.ts` |
| `src/avbd3d/gpu/wgsl-hinge-servo.ts` | Position motors on hinges (STE-3338, 2026-12-04): the rewrite of the hinge variant for `Hinge.motorPosition` (reference, opt-in) and `servoWords`, the motor's four record words; validated by `tests-gpu/hinge-servo.gpu.test.ts`, host side and acceptance in `tests/hinge-servo.test.ts` |
| `src/avbd3d/ref/swing-twist.ts`, the swing-twist text of `src/avbd3d/gpu/wgsl-solve.ts` | Swing-twist limits on ball joints (STE-3697, 2026-12-03): the reference `SwingTwist` (opt-in: the oracle's forces are untouched) and the GPU variant it validates (`tests-gpu/swing-twist.gpu.test.ts`); `examples/capsule-ragdolls-scene.ts` (200 capsule ragdolls on the hinge scenes' stairs) through `World` |
| `src/avbd3d/gpu/collision-stage.ts` | The 3D collision stage's host (broadphase, contacts, args, refs and sensor layouts, pipelines and groups, collision encode over a `CollisionStorage`, the backend's context built there; 2026-12-03). Initial geometry and native contacts use the final shape mix together (STE-4481, 2027-01-01, `1d245ec9`). |
| `src/avbd3d/gpu/wgsl-hull.ts` | `polyAxis` chooses a reference face or edge pair. Native hulls and compound parts call `polyPatch` to form the contact points. Linear CCD selects the axis at entry, clips in the translating frame and returns anchors on the initial surfaces. Angular CCD supplies the trial pose to the same clipper (STE-4481, 2027-01-01, `1d245ec9`). |
| `src/core/` | Dimension-neutral GPU helpers shared by the 2D and 3D pipelines: shared layout constants and WGSL, prefix scan, topology kernels (2026-12-02; colour compaction's opt-in re-hashed priority, `rotatingCompaction`, 3D only, STE-3748, 2026-12-04; the adjacency sort, `sortAdjacency`, gives every body's constraint list the stable order by `adjKey`: lists of up to 32 by insertion sort, longer ones by insertion-sorted runs of 16 merged pairwise through the adjacency buffer's fill counters, which nothing reads after the fill, so no buffer or binding was added; the order is the insertion sort's for every list, STE-3768, 2026-12-06, source `src/core/wgsl-topology.ts`); `topology-stage.ts`, the topology stage's host (layout, pipelines, bind groups, adjacency and colouring encode over a `TopologyStorage`; used by the 3D and 2D solvers, 2D since PR 7 part 1, 2026-12-03); `buffer-spec.ts`, the buffer descriptor's row type, record helpers and label, usage and scan-size functions that both dimensions' descriptor tables use (2026-12-03) |
| `src/scene/` | Scene spec: plain versioned scene data, hash and JSON (`spec.ts`, no solver imports), and the reference snapshots and loaders (`reference3d.ts`, `reference2d.ts`). Not a package entry point of its own (2026-12-02; see [SCENE_SPEC](SCENE_SPEC.md)); since STE-3346 (2026-12-04) the root entry exports `spec.ts`'s API and types and `World.load` (`world3d.ts` `loadWorld`), and `world.describe()` writes a World back as a spec (`src/lib/describe.ts`, slice 2). Version 2 adds optional 3D `particles`, `elements` (`distance`, `attachment`), `materials` and `targets`, built by the 3D reference loader only; the Rapier backend refuses them, and the GPU backend refuses `materials` and `targets` since D1-4 and only `materials` since D1-6 (2026-12-03, STE-3654); version 3 (D2-7, 2026-12-03, STE-3655) adds capsule bodies, hinges, `particleSets`, target `track`s, `targetGroups`, `drives`, `'pin'` and skinned attachments and `particleContactDistance`; `world3d.ts` (`createSceneWorld`, `loadSceneIntoWorld`) builds a spec into a `World` through the public API, and `reference3d.ts` builds capsules and hinges and refuses the rest, naming the entry |
| `src/harness/` | Dev-only harness. `backend.ts`: the backend contract and the AVBD GPU, AVBD reference and Rapier backends ([BACKEND_CONTRACT](BACKEND_CONTRACT.md)). `trial.ts`: the trial definition, record and runner; metrics `timing`, `final-state`, `counters` and `settling` (per-step speed series, kept in the record's optional `series`). `trial-file.ts`: a record's JSON text (the optional `series` is checked too), deterministic file name and field-by-field reader (no Node imports). `trial-write.ts`: writes records to a directory, never overwriting (Node only). `trials.ts`: named lists of trial definitions, run by `pnpm trials` (`scripts/run-trials.ts`, which fills the record's environment from `scripts/git-provenance.ts` and the Dawn adapter and writes to the untracked `trials/`). `scenes.ts`: one list of every playground, bench and comparison scene, each producing a scene spec; comparison scenes take the options `jitter`, `jitterSeed` and `sdf` (2026-12-02). `avbd-world-3d` (D2-7, 2026-12-03, STE-3655): the backend that loads a scene spec into a `World` (`src/scene/world3d.ts`) and steps it on the spec's track clock, for the version 3 features `avbd-gpu-3d` refuses. `interaction.ts`: the interaction helper over a backend (`BackendInteraction3D`: picks from its snapshot, adds through its `commands` capability) (2026-12-03) |
| `src/interaction/` | Dev-only pick, drag and shoot for a running 3D scene, written once (2026-12-03, STE-3648). `interaction3d.ts`: `Interaction3D` over any `Interactive3D` (poses, body sizes and masses, `Commands3D`), `pickBodies`, `ball`, `box`; no solver imports. `commands3d.ts`: `Commands3D` on the CPU reference and the GPU solver, shared by the harness's backends and the playground's sims. Moved out of `src/harness/` so the playground's sims (in `src/avbd3d/`) do not import the harness |
| `src/queries/` | Independent CPU triangle BVH and shape queries |
| `examples/physics-lab.ts`, `src/cook/{surface-binding,bone-proxies,soft-volume}.ts` | [Mesh physics authoring](#mesh-physics-authoring-ste-3790-2026-12-12), 2026-12-12, STE-3790. GLB part assignments, character and volume recipes, detailed cloth. |
| `src/cook/` | `three-avbd/cook` (2026-12-06, STE-3770): a collider cooked from a triangle mesh on the CPU, its mass, error report, preview and sidecar; reaches the World only through its public `add*` calls ([Colliders from a mesh](#colliders-from-a-mesh-three-avbdcook-mi-1-2026-12-06-ste-3770)) |
| `src/bake/` | Internal CPU pose-cache draft; no public export or emitted library entry yet |
| `src/app3d/`, `src/app2d/`, `src/ui/` | Interactive solver demos and shared controls/calibration. The 3D playground loads every scene from its spec and looks, made in one build (`src/avbd3d/sim.ts` `sceneData3D`), into its live sims (`RefSim3D`, `GpuSim3D`: live settings, adaptive GPU storage, HUD stats, cuts, debug geometry), and picks, drags and shoots through `src/interaction/` (2026-12-03). The 2D playground's solver menu is the reference and the WebGPU solver (`PLAYGROUND_BACKENDS`, `playgroundBackend` in `src/avbd2d/sim.ts`); without WebGPU it runs the reference; the SoA solvers are not reachable from it (2026-12-03, STE-3648) |
| `src/sdf-showcase/`, `src/sdf-released/`, `src/sdf-gears/` | Bounded SDF demos; reference metrics and playback queue policy |
| `src/comparison/`, `src/results/`, `scripts/` | AVBD/Rapier adapters, quality metrics, benchmark and provenance tools |
| `examples/` | Public API consumer journeys, including lifecycle/pool/SDF and pose capture/playback; `examples/index.html` is the gallery. Since 2026-12-08 (STE-3288) the library examples import `three-avbd` and its subpaths by name, resolved to `src/lib` by `scripts/source-entries.ts` (Vite alias, `tsconfig.json` `paths`, and `scripts/use-source.ts` for Node); `scene-file.html` loads scene files with `World.load` |
| `src/gallery/`, `public/captures/` | Static demo gallery with a dependency-free catalog, filters and WebP captures ([design](GALLERY_DESIGN.md)) |
| `src/avbd3d/gpu/world-anchor-policy.ts`, `wgsl-world-anchor-policy.ts` | Private opt-in admission and preparation; `WorldJoint` commands own target/lifetime, legacy rows unchanged |
| `src/avbd3d/gpu/sensor-preparation.ts`, native activation in `solver.ts` | Lazy native setup, current slot metadata and guarded contacts; public intent is owned by World/Body/pool |
| `src/avbd2d/experiments/restitution.ts`, `tools/restitution-experiment.ts` | Isolated f64 research wrapper and report; not a public feature or GPU qualification |
| `tools/qualification*.ts` | Opt-in predeclared three-scene direct-solver observations; separate timers, missing metrics unknown, no timing comparison |
| `tools/world-determinism*.ts` | Opt-in public-World repeatability diagnostic; fixed-storage final fields only, no hidden-state replay guarantee |
| `tests/`, `tests-gpu/`, `tools/cpp-oracle*/` | CPU/GPU checks and upstream-generated oracle fixtures; never regenerate fixtures to hide failures |
| `docs/data/`, `docs/measurements/`, `research/` | Dated raw results and retained experiments; not automatically accepted runtime behavior |
| `public/`, `tools/trailer/` | Demo assets and capture tooling; licenses/provenance remain attached |

### Related repositories, reuse and gaps

These are distinct repositories, not a proposed consolidation:

| Repository / boundary | Observed relationship and limits |
|---|---|
| [three-avbd](https://github.com/sbobyn/three-avbd) | Library and reference/demo infrastructure described here; MIT package, Three peer `>=0.186.0`, development baseline Three 0.187.0. Peer range is not proof of every version being tested. |
| [three-destruction](https://github.com/sbobyn/three-destruction) | Separate consumer. Its inspected `packages/destruction/package.json` pins dev AVBD 0.3.0 and optional peer `>=0.3.0 <0.4.0`; the 0.4.0 pair needs exact-artifact qualification, not a silent dependency bump. |
| [avbd-ship-demo](https://github.com/sbobyn/avbd-ship-demo) | Separate Windward demo. Inspected main `83b25adb24f671e93a55683913ca9a794dc0f613` vendors solver revision `b3675de` plus ship changes, and uses Three 0.186.0. It is not a consumer of this HEAD's package; its README defines the approximation and asset limits. |

**Reuse candidates, not integration commitments:** CPU `queries` can serve static scene
queries without a GPU; cost is explicit geometry ownership/updates and no dynamic-body
coupling. `sdf` preparation/worker utilities can serve mesh-field workflows; cost is
baking memory/time, units/inertia decisions and experimental API compatibility. `pool`
and lifetime-safe readback can support destruction churn; downstream packed-consumer
tests must establish version/ABI compatibility. Do not replace Windward's vendored engine
without separate rigging/cloth/rendering qualification.

Licensing follows [`LICENSE`](../LICENSE) and [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md),
including upstream research/assets and the development-only Rapier comparison dependency.
Windward's asset manifest/notices remain in its own repo. Shared capability does not grant
asset redistribution rights. Local recovery logs, deployment association files and captures
are not public package inputs; keep them out of documentation uploads and releases.

Known gaps: #70's witness protection and #71's start-at-rest trials remain experimental;
large-scene quality/performance and current canonical interactive use are not established
by this static map. The [reconciliation](SDF_RECONCILIATION.md),
[release handoff](RELEASE_0.4.md) and [comparison status](COMPARISON_TEST_STATUS.md)
remain the detailed evidence, with their dates and limits intact. November release direction
is draft until Steven's hands-on use. No new architecture or service is proposed by this map.

## Goal

Let a Three.js WebGPU project add GPU rigid-body physics in a few lines: boxes and spheres,
joints that can break, tens of thousands of bodies drawn straight from the solver's buffer. 3D
only. The 2D solvers and reference demos stay in the repo. The advanced entry point and SDF
preparation API also include the reference utilities they depend on.

## Package

- `three-avbd` on npm. ESM only, with type declarations. Peer dependency `three >= 0.186` (it
  uses `three/webgpu` and `three/tsl`). No other runtime dependencies.
- **`three-avbd`**: the stable surface described below (`World`, body and joint handles,
  `BodyMesh`; `DebugColliders` since 2026-12-10, STE-3288, additive). Since STE-3346 (2026-12-04, additive) it also exports `World.load` and the scene
  spec API: `validateSceneSpec`, `sceneSpecToJSON`, `sceneSpecFromJSON`, `sceneHash`,
  `sceneSpecVersion`, `SCENE_SPEC_VERSION*` and the spec and loader types (see "Loading a scene"); slice 2
  adds `world.describe()`, `World.DescribeError` and the `DescribeOptions` and `DescribeGap` types.
  STE-3733 slice 1 (2026-12-04, additive) adds `SCENE_SPEC_VERSION_WORLD` (4) and the `SwingTwistSpec`
  type (see "Scene spec version 4").
- **`three-avbd/advanced`**: the escape hatch. It exports `GpuSolver3D` (with the reference
  `Solver`, `Rigid` and `sphere` it's seeded from), the body and joint buffer layout, the contact and manifold record layout and the counters, hull shapes (`hull`, `convexHull`, `hullFromTriangles`), a decoder for a joint read back (`decodeJoint`), and the device and buffers of a `World`, for people writing their own compute
  passes over the bodies (the voxel city's blast shader). No stability promise in 0.x.
  **Sails (unreleased, 2026-12-04, STE-3750; additive):** `sail(body)` marks a thin reference box as a sail, which the
  solver's wind (`params.windSpeed`, `windAngle`, `windGust`) pushes on its local z faces, and `SHAPE_SAIL` (2) is
  that body's `angVel.w` tag in the body record.
  **Buffer descriptor (added after 0.4.0, 2026-12-03, STE-3648; additive, no existing name
  changed):** `SOLVER_BUFFERS_3D` (one row per solver buffer: GPU label, record fields, size
  formula, usage, ping-pong, replaced-on-growth, stage access, `stable` or `internal`), the record
  layouts (`BODY_RECORD`, `JOINT_RECORD`, `JOINT_INFO_RECORD`, `CONTACT_RECORD`,
  `MANIFOLD_RECORD`, `COUNTER_RECORD`, `FILTER_RECORD`), the Params flag and contact key bits in
  use (`PARAMS_FLAG_BITS_3D`, `CONTACT_KEY_BITS_3D`), `BUFFER_DESCRIPTOR_VERSION` and the
  types. `solver.buffers()` returns the last submitted step's `bodies`, `joints`, `jointInfo`,
  `counters`, `contacts` and `manifolds` (`{ written, previous }`), `hulls`, `filters` and
  `capacities`, with `step` and a `generation` that increases exactly when one of those buffers
  is replaced (joint, contact or hull growth): rebuild bind groups when it changes. Stable rows:
  bodies, joints, joint info, contacts, manifolds, counters, hulls, filters; the rest are visible
  without a promise. `contactStorage`, `contactStorages()`, `hullStorage`, `filterStorage` and
  `bodyBuffer` are unchanged and return the same handles.
  **Descriptor version 2 (2026-12-03, STE-3654, D1-3; additive):** a body slot may hold a
  particle: `buffers()` adds `particleBase`, `particleCount` and `particleCapacity` (all 0 for a
  rigid-only solver), particles sit at `particleBase + k` with `angVel.w` = `SHAPE_PARTICLE`
  (-1, exported, as is the reference `Particle`), and code reading bodies as rigid ones reads
  `0 .. bodyCount` or skips that tag. `BufferCapacities3D` gains an optional `particles`, present
  only with a region; the internal `args` row grows by `3 · MAX_COLORS` words only then. Nothing
  else about a rigid-only solver's buffers changed.
  **Distance elements (2026-12-03, STE-3654, D1-4; additive, version stays 2):** a joint slot may
  hold type `T_DISTANCE` (3) in joint info's first word. Its record is the 40-float joint record
  read as `DISTANCE_RECORD`: `J_DIST_PENALTY` (penalty), `J_DIST_STIFFNESS` (material stiffness,
  BIG for hard, 0 off), `J_DIST_LAMBDA` (λ, the force it carries), `J_DIST_C0`, `J_RA`/`J_RB`
  anchors and `J_DIST_REST` (rest length), every other word 0. `T_JOINT`, `T_SPRING` and
  `T_DISTANCE` are exported beside these. `decodeJoint` reads such a record as a joint: `linear`
  is |λ|, `broken` that it was switched off. Version 2 already allowed joint types a version 1
  reader does not know, and no version 2 field changed meaning, so `BUFFER_DESCRIPTOR_VERSION`
  stays 2.
  **Strain limits (2026-12-03, STE-3653, D3-2; additive, version stays 2):** a `T_DISTANCE` record
  may use two words that were 0: `J_DIST_LIMIT` (`rB.w`, ε; 0: none) and `J_DIST_LIMIT_PENALTY`
  (`penLin.y`, the limit row's penalty). The row keeps no multiplier and no C0 (`lamLin.y` and
  `c0Lin.y` stay 0). `DISTANCE_RECORD` gains `limit` and `limitPenalty`; both constants are exported
  from `advanced`.
  **Bending elements (2026-12-03, STE-3653, D3-3/D3-4; additive, version stays 2):** joint type
  `T_BEND` (6): info `(T_BEND, x0, x1, 0)` (the shared edge), `J_BEND_ENDS` (`restStart.x`, `.y`) the
  opposite vertices x2 and x3 as floats of their slots (exact below 2^24, checked on the host),
  `J_BEND_K` (`rA`) the cotangent weights, `J_BEND_C` (`rB.x`) c = 3 / (A0 + A1), `J_BEND_PENALTY`
  (`penLin.x`) the penalty and `J_BEND_STIFFNESS` (`penLin.w`) k in N·m (0: off); every other word 0.
  The constants are in `avbd3d/gpu/layout.ts`, not yet exported from `advanced`. A reader that does
  not know `T_BEND` must not take its record for a two-endpoint joint: `restStart.xy` are endpoints.
  The adjacency row takes an optional `jointArity` capacity (4 with bending elements).
  **Aero elements (2026-12-04, STE-3653, D3-5; additive, version stays 2):** joint type `T_AERO` (7):
  info `(T_AERO, x0, x1, 0)`, `J_AERO_ENDS` (`restStart.x`) the third particle x2 as a float of its slot
  and `restStart.y` −1, `J_AERO_DRAG` (`penLin.w`) the scale on the wind's pressure coefficient (0:
  off); every other word 0. Constants in `avbd3d/gpu/layout.ts`, not yet exported from `advanced`.
  **Rayleigh damping (2026-12-04, STE-3653, D3-6; additive, version stays 2):** `J_DIST_DAMPING` on a
  `T_DISTANCE` record and `J_BEND_DAMPING` on a `T_BEND` record, both `restStart.z`: β in seconds, 0
  none (the word every existing record holds). Acts on a distance record only while its stiffness is
  below HARD. Constants in `avbd3d/gpu/layout.ts`, not yet exported from `advanced`.
  **Particle CCD counts (2026-12-04, STE-3728; additive, version stays 2):** with
  `GpuSolverOptions.particleCcd`, the stable `counters` row is two words longer (18, not `COUNTER_WORDS` 16):
  word 16 counts probes whose sweep was cut short, word 17 padded pairs dropped past the cap, both cumulative
  (`C_PCCD_REACH`, `C_PCCD_CAPPED` in `wgsl-particle-ccd.ts`). `BufferCapacities3D` gains an optional
  `counterWords`. Words 0–15 retain their meaning.
  **Dynamic CCD reach** (STE-4492, 2026-12-31, `7f8182b4`, version 2). With `ccdDynamic` the row has
  19 words. Slots 16 and 17 stay reserved for particle CCD. Word 18 is scratch space cleared by `beginFrame`.
  It holds incoming travel in cells for each signed axis, two bits per direction and 12 bits per grid level.
  With neither option the row stays at 16 words and `counterWords` is absent.
  **Particle contacts (2026-12-03, STE-3654, D1-5; version stays 2):** a manifold may name a
  particle slot, always as its higher slot (`ids.x`, since `particleBase` is above every rigid
  body), with a rigid body as `ids.y`, and one `SPHERE_FEATURE` contact point; never two
  particles. Record layouts are unchanged; a body slot holding a particle was already version 2.

  **Kinematic targets (2026-12-03, STE-3654, D1-6; additive, version stays 2):** with
  `GpuSolverOptions.maxTargets > 0`, `buffers()` adds `targets` (else null) and `targetCapacity`
  (else 0). It is a stable row of `TARGET_FLOATS` = 16-float records (`TARGET_RECORD`: `prevPos`,
  `prevRot`, `pos`, `rot`; `prevPos.w` the flags `TARGET_VALID` | `TARGET_TELEPORT` as a float of
  that value, `pos.w` reserved for D7 activation), never replaced and never read back, written by
  `GpuSolver3D.writeTargets` or by a pass of the application's own. `target links`
  (`TARGET_LINK_RECORD`) is internal and grows by replacement. `BufferCapacities3D` gains optional
  `targets` and `targetLinks`, present only with targets. `GpuStepOptions.targetFraction` (0 to 1,
  default 1) is where the step ends within the frame. `linkTarget(target, { joint } | { body },
  offset)` drives a world joint's or world-point distance element's anchor, or a fixed rigid
  body's velocity; `unlinkTarget` stops it. No existing row, field or bit changed meaning.
  **Hinges (2026-12-03, STE-3336/3337/3338; additive, version stays 2):** a joint slot may hold
  type `T_HINGE` (4). Its record is the 40-float joint record (`JOINT_FLOATS` unchanged), read as
  `HINGE_RECORD`: the joint's linear rows and anchors where a joint's are (`J_PEN_LIN`,
  `J_LAM_LIN`, `J_C0_LIN`, `J_RA`, `J_RB`; `J_PEN_LIN + 3` BIG: hard), `J_REST` the angle-0 pose
  (`rotB = rotA·rest`); the two off-axis rows in `J_PEN_ANG` and `J_LAM_ANG` x and y (`J_PEN_ANG + 3`
  BIG, `J_LAM_ANG + 3` the torque arm, `J_LAM_LIN + 3` the signed fracture threshold, as a
  joint's); the limit row's penalty and multiplier at `J_HINGE_LIMIT_PENALTY` (= `J_PEN_ANG + 2`)
  and `J_HINGE_LIMIT_LAMBDA` (= `J_LAM_ANG + 2`), its bounds at `J_HINGE_LOWER` (= `J_RA + 3`) and
  `J_HINGE_UPPER` (= `J_RB + 3`), ±BIG for none; the motor's multiplier `J_HINGE_MOTOR_LAMBDA`
  (= `J_C0_LIN + 3`), penalty `J_HINGE_MOTOR_PENALTY` (= `J_C0_ANG`), speed `J_HINGE_MOTOR_SPEED`
  (= `J_C0_ANG + 1`) and cap `J_HINGE_MOTOR_MAX_TORQUE` (= `J_C0_ANG + 2`, 0: no motor); the angle,
  written by the dual, at `J_HINGE_ANGLE` (= `J_C0_ANG + 3`) and its rate at
  `J_HINGE_ANGULAR_VELOCITY` (= `J_REST_START + 3`); the axis in a's frame at `J_HINGE_AXIS`
  (= `J_REST_START`, xyz). `decodeHinge(joints, slot)` reads `{ angle, angularVelocity, atLimit,
  motorTorque }`; `decodeJoint` reads a hinge's `linear` and `angular` (|λ| of the linear and of
  the off-axis and limit rows: x, y and the limit's in `J_LAM_ANG`), and its `bend` means nothing
  (the axis sits where a joint's start rest does). `GpuSolver3D.appendHinges(specs)` (`HingeSpec`:
  `{ a, b, rA, rB, axis, rest, fracture?, linear?, lower?, upper?, motor? }`) and
  `setHingeMotor(slot, speed, maxTorque)` write them. Version 2 already allowed joint types a
  version 1 reader does not know, so `BUFFER_DESCRIPTOR_VERSION` stays 2.
  **Sliders (2026-12-29, STE-3339; additive, version stays 2):** type `T_SLIDER` (10), read as `SLIDER_RECORD`: the same
  40 floats, whose lanes `layout.ts` lists. `decodeSlider(joints, slot)` reads `{ position, velocity, atLimit, motorForce }`;
  `GpuSolver3D.appendSliders(specs)` (`SliderSpec`) and `setSliderMotor(slot, motor, keep)` write them.
  **Position motors (2026-12-04, STE-3338; additive, version stays 2):** a negative
  `J_HINGE_MOTOR_MAX_TORQUE` is a position motor, its cap the magnitude (positive: the velocity
  motor, as before); `J_HINGE_MOTOR_SPEED` then holds the target angle (rad, unwrapped as
  `J_HINGE_ANGLE`). A hard one keeps its ramped penalty and multiplier in `J_HINGE_MOTOR_PENALTY`
  (≥ 0) and `J_HINGE_MOTOR_LAMBDA`, as the velocity motor; a soft (PD) one holds −k/L² in
  `J_HINGE_MOTOR_PENALTY` (< 0) and d/L² in `J_HINGE_MOTOR_LAMBDA` (L the torque arm), which the
  warm start keeps as written. `decodeHinge` reads a soft one's torque from the angle and rate.
  `HingeSpec.motor` takes `{ targetAngle, maxTorque, stiffness?, damping? }` and
  `setHingeServo(slot, motor, keep?)` writes one (`keep`: only the target and cap, a hard one keeping
  its multiplier and penalty). A reader that knows only velocity motors sees a negative cap.
  **Swing-twist limits (2026-12-03, STE-3697; additive, version stays 2):** a joint slot may hold
  type `T_SWING_TWIST` (5), a ball joint whose turn is limited, read as `SWING_TWIST_RECORD`. Its
  ball-socket lanes are a ball joint's (`J_PEN_LIN`, `J_LAM_LIN`, `J_C0_LIN` xyz, `J_RA` and `J_RB`
  xyz, the fracture threshold at `J_LAM_LIN + 3`, the torque arm at `J_LAM_ANG + 3`); the limits
  take the lanes a ball joint never uses:

  | Lane | Constant | Holds |
  |---|---|---|
  | `J_PEN_ANG` x, y | `J_ST_SWING_PENALTY`, `J_ST_TWIST_PENALTY` | the swing and twist rows' penalties (z 0; w BIG, 0 once broken) |
  | `J_LAM_ANG` x, y | `J_ST_SWING_LAMBDA`, `J_ST_TWIST_LAMBDA` | their multipliers (z 0): `atLimit` while either is not 0 |
  | `J_C0_ANG` x, y | `J_ST_SWING_Y`, `J_ST_SWING_Z` | the cone's half-angles about the joint frame's y and z (rad; BIG: no swing limit) |
  | `J_C0_ANG` z | `J_ST_SWING` | the swing (rad, 0 to π), written by the dual |
  | `J_C0_ANG` w | `J_ST_TWIST` | the twist (rad, tracked across the ±π seam), written by the dual |
  | `J_RA + 3`, `J_RB + 3` | `J_ST_TWIST_LOWER`, `J_ST_TWIST_UPPER` | the twist limits (rad; ∓BIG: none) |
  | `J_REST` | — | b's orientation in a's frame with no swing and no twist |
  | `J_REST_START` | `J_ST_FRAME` | the joint frame in a's frame (unit quaternion, x the twist axis, y the first swing axis) |
  | `J_C0_LIN + 3` | `J_ST_TOUCH` | which limit rows are in contact this step (bit 1 swing, 2 twist, as a float), set by the warm start |

  `decodeSwingTwist(joints, slot)` reads `{ swing, twist, atLimit }`; `decodeJoint` reads its
  `linear` and `angular` (|λ| of the ball rows and of the two limit rows). `GpuSolver3D.appendSwingTwists(specs)`
  (`SwingTwistSpec`: `{ a, b, rA, rB, frame, rest, fracture?, linear?, swing?: [y, z], lower?,
  upper? }`) writes them; `swingTwistFrame(axis, swingAxis?)` makes the frame.
  **Pins (2026-12-03, STE-3655, D2-2; additive):** `linkTarget(target, { particle: k }, { position })`
  drives particle region slot `k` (mass 0 when linked: `setParticleMass(k, 0)` first) onto the
  target's pose applied to `position`, by its velocity (no rotation; a teleport sets it there at
  rest); a link record of kind `LINK_PARTICLE` (3, exported from `three-avbd/advanced`) naming the
  particle's body slot, `localRot` identity. One given a mass later is left alone; `unlinkTarget`
  zeroes its velocity; writing or releasing the slot (`writeParticleSlots`, `releaseParticleSlots`)
  drops its link. `{ body }` still refuses a particle's slot.
  **Skinned links (2026-12-03, STE-3655, D2-3; additive):** `linkSkin({ joint } | { particle },
  influences)` with 1 to `SKIN_INFLUENCES` (4) `{ target, weight, position? }` drives a world anchor
  or a pin to the linear blend Σ wᵢ Tᵢ(positionᵢ), each target interpolated before blending; weights
  finite and at least 0, normalised (a sum of 0 throws), weight-0 influences left out. Records: a
  head (`ids`: kind `LINK_SKINNED_PIN` 4 or `LINK_SKINNED_ANCHOR` 5, its first influence record,
  the item slot, the count) followed by `LINK_INFLUENCE` (6) records (`ids`: kind, target a, target
  b, 0; `local`: a's point and weight; `localRot`: b's), all exported from `three-avbd/advanced`
  with `SKIN_INFLUENCES`. `unlinkTarget` frees every record of a skinned link; the same refusals and
  slot rules as `linkTarget` (a body is refused).
  **Island labels (2026-12-03, STE-3332 S1, source at this change; additive, an opt-in
  diagnostic, not the public `World` API):** `new GpuSolver3D(device, ref, { islands: true })`
  labels every dynamic block slot with its island at the end of each step, and
  `await solver.readIslands()` returns `{ step, labels, islands, retries }` (type `GpuIslands3D`):
  `labels` has one `u32` per block slot (`blockSlots` at that step), the smallest slot of the
  slot's island, or `0xffffffff` for a slot in no island (fixed, kinematic, disabled, an empty
  slot below `particleBase`); `islands` counts them; `step` is the step they belong to (0 before
  the first); `retries` counts hooks retried after a lost compare-and-swap race (contention only).
  An island is a connected set of dynamic blocks under the constraints the colouring adjacency
  uses: active joints, springs and distance elements, and the step's contact manifolds (a
  sensor's manifolds included, as in the adjacency today). Fixed and kinematic bodies join
  nothing. Three dispatches per step (`islandInit`, `islandHook` indirect over the constraint
  arguments, `islandFlatten`), after `updateVelocities` in the step's pass, on their own layout
  (7 bindings, 6 storage) and a label buffer of body capacity + 1 words
  ([`islands.ts`](../src/avbd3d/gpu/islands.ts)); the CPU union-find they are tested against is
  [`ref/islands.ts`](../src/avbd3d/ref/islands.ts). Without the option nothing is made, compiled,
  bound or dispatched (fake-device fingerprints pinned in `tests/islands.test.ts`).
  `islands: true` with fixed storage throws. Nothing sleeps: the labels are a readout for the
  sleeping work (docs/SLEEPING_AND_DISPATCH_DESIGN.md §7). The dispatch counter
  (`src/avbd3d/dispatch-count.ts`) reports these as stage `islands`.
  **Island sleeping on the solver (2026-12-03, STE-3332 S3, source at this change; additive,
  opt-in, not yet the public `World` API):** `new GpuSolver3D(device, ref, { sleep: defaultSleep() })`
  (or any `SleepParams` of [`ref/sleep.ts`](../src/avbd3d/ref/sleep.ts): `linear`, `angular`,
  `time`, optional `smooth`, `depth`, `quorum`, `warm`) puts whole islands of resting dynamic
  bodies to sleep by the reference's rule and wakes them as it does. New on `GpuSolver3D`:
  `sleeping` and `sleepParams`; `wake(slots)` and `wakeAll()` (the islands of those block slots
  wake at the next step); `setAllowSleep(slots, allow)` (false keeps the slots' islands awake);
  `await readSleep({ states? })`, type `GpuSleep3D` (`step`, `awake`, `sleeping`, `woke`,
  `fellAsleep`, parked manifolds and contacts, `restored`, `dropped`, park and restore overflows,
  `movers`, `retries`, `skipped`, and with `states` one state word per block slot:
  `GpuSolver3D.asleep(states, i)`); `skippedSteps`. A read that finds every block asleep and
  nothing moving makes the solver quiescent: `step()` then encodes nothing until the host changes
  anything (any write, wake, target, joint, parameter). While a body sleeps its record holds mass 0
  (`size.w`; its mass is kept by the sleep stage and put back when it wakes), zero velocity and its
  frozen pose, so readers of `buffers().bodies` see it as a fixed body; its joints carry
  `JOINT_PARKED` (0x100) in their info type word. Refused (throws): with fixed storage, custom
  shaders, `sensorProof`, fixed colours (at `step`), and installing a collision backend (SDF).
  Ignored: `reuseManifolds` (every step detects). Particles never sleep, and an island with a
  particle stays awake; a body on a target-driven world anchor never sleeps while linked. Own
  layouts (storage buffers: start 7, end 8, probe 4, args 3) and buffers (`sleep state`,
  `sleep args`, `parked contacts`); the solve and topology layouts are unchanged
  ([`sleeping.ts`](../src/avbd3d/gpu/sleeping.ts)). Without the option nothing is made,
  compiled, bound or dispatched (fake-device fingerprints pinned from `main` 6613509 in
  `tests/sleeping-gpu-host.test.ts`). The dispatch counter reports these as stage `sleep`.
  The public `World` API came with S3 part 2 ([Island sleeping](#island-sleeping-opt-in--2026-12-03-ste-3332)).
  **Breaking in 0.3:** a joint record is `JOINT_FLOATS` = 40 floats, not 32 (it gained the rest
  rotation, `J_REST`, the rest it started with, `J_REST_START`, a yield word, `J_YIELD`, and a bend
  limit, `J_BREAK_BEND`): code reading the raw joint buffer (`readJoints`) must stride by the
  exported constant.
- **`three-avbd/sdf`**: experimental analytic/voxel fields, baking, curvature seeds, mass/inertia
  preparation and collision parameters; see [baking](SDF_BAKING.md) and [World integration](SDF_WORLD.md).
- **`three-avbd/queries`** (new in 0.4.0): CPU-only static triangle queries (`StaticQueryScene`,
  `boxMesh`): nearest rays, sphere/capsule overlaps and translational sweeps, with no GPU or Three
  runtime import; see [static queries](QUERIES.md).
- **`three-avbd/pool`** (new in 0.4.0): `BodyPool`, fixed-template
  pools in a fixed-storage World (`WorldOptions.storage`); see [Body pools](BODY_LIFECYCLE.md#body-pools).
- **`three-avbd/cook`** (unreleased, 2026-12-06, STE-3770): `cookCollider`, a box, sphere, capsule or
  convex hull collider from a triangle mesh, with the mesh's mass, an error report, a preview mesh and
  a sidecar file; see [Colliders from a mesh](#colliders-from-a-mesh-three-avbdcook-mi-1-2026-12-06-ste-3770).
  No new dependency; the preview helpers import `three`, the rest does not.
- Built by `tsc` from the six public entry points and their transitive dependencies into `build/`
  (the site builds to `dist/`). The tarball includes that runtime, declarations, README, license
  and third-party notices. Demo assets, benchmarks and test fixtures are excluded.

## Core API

```ts
import * as THREE from 'three/webgpu';
import { World, BodyMesh } from 'three-avbd';

const renderer = new THREE.WebGPURenderer();
await renderer.init();
const world = await World.create({ renderer, maxBodies: 50_000 }); // y-up, gravity [0, -9.81, 0]

const ground = world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
const crate = world.addBox({ size: [1, 1, 1], position: [0, 5, 0], density: 1, friction: 0.5 });
const ball = world.addSphere({ radius: 0.5, position: [0, 8, 0], velocity: [0, 0, -3] });
const weld = world.addJoint(crate, ball, { anchorA: [0, 0.5, 0], anchorB: [0, -0.5, 0], breakForce: 500 });

scene.add(new BodyMesh(world, { material: new THREE.MeshStandardNodeMaterial() }));
let previous = performance.now(); // THREE.Clock is deprecated: use the loop's timestamp (ms)
renderer.setAnimationLoop((now) => {
  world.update(Math.min((now - previous) / 1000, 0.1)); // fixed steps from an accumulator; the gap is capped at 0.1 s
  previous = now;
  renderer.render(scene, camera);
});
```

### World

Activation/reset (new in 0.4.0) and its GPU/lifetime semantics are described in
[Body lifecycle](BODY_LIFECYCLE.md).

- `World.load(spec, { renderer | device, ... })`: a new World holding a scene spec, with its handles
  (STE-3346, 2026-12-04; see "Loading a scene"). `world.describe()` is the reverse: the World as a spec,
  or `World.DescribeError` listing what a spec cannot hold (see "Describing a World").
- `World.create({ renderer | device, maxBodies, gravity?, dt?, iterations? })`. With a renderer,
  it uses the renderer's GPUDevice, which zero-copy drawing requires. With a bare `device` it
  runs headless (Node with Dawn, tests, workers).
- `maxBodies` fixes the body buffer's size; adds past it fail and return `null`. Contacts,
  pairs, joints and colours grow on their own, through the existing `adapt()` readbacks.
- Contact storage (STE-3695, 2026-12-03): bodies added before a step size pair, manifold and contact
  storage from their overlapping pairs; after that it grows from a counters readback every 10
  steps, which lands only when the application yields to the event loop. A step whose collision
  finds more than storage holds is **held** on the GPU (adaptive storage): its bodies and joints are
  left exactly as the step found them, so no contact is lost, and steps keep being held until a
  readback has grown the storage (the World reads again at the next step once it has seen an
  overflow). The cost: simulation time pauses for those steps (in a loop that awaits every step,
  usually one to ten steps of a scene that outgrows its storage at once, such as a pour landing; a
  loop that never yields holds until it does), plus a second copy of the body buffer (160 bytes a
  `maxBodies` slot) and of the joint buffer, and four early-exit dispatches a step. Contact events
  of a held step come from its incomplete contact set. Fixed storage, SDF collisions, and adaptive
  storage that has reached the device's storage-binding limit are not held: those steps are solved
  with the records that fit, as before, and counted (`overflowSteps` above `heldSteps`).
  `World.create({ contactOverflowGuard: false })` turns the guard off: no guard module, passes or
  copies are made (the World makes, writes and dispatches exactly what it did before STE-3695), the
  sizing from added bodies and the one-readback growth still apply, and what is lost is the guarantee
  and the count: an overflowing step is solved with the records that fit, so bodies can sink into or
  pass through each other until a readback grows storage, and `overflowSteps` / `heldSteps` are null.
  `contactOverflowGuard: 'rewind'` (STE-3729, 2026-12-04: opt-in at `587bd24`, the default on adaptive
  storage without sleep since the `ste-3729-rewind-default` branch; not with fixed storage; with sleep
  when asked for since the `ste-3729-rewind-sleep` branch, FINDINGS 2026-12-04 "The rewinding overflow
  guard with sleep", and by default since the `ste-3729-sleep-rewind-default` branch):
  which records fit an overflowing step depends on thread timing, and a held step leaves the next step
  its contact half (read as last step's: warm start and reuse) and its colours, so under `'hold'` a run
  with a held step diverges from another of the same scene from that step on. `'rewind'` gives both
  back: a run repeats bit for bit through held steps (the ccd pour and the compound pile at default
  storage, `tests-gpu/overflow-rewind.gpu.test.ts`), and a held step's contacts no longer carry its
  incomplete solve's penalties forward (with growth withheld, the pour's largest penalty stays at 2.0e3
  where `'hold'` ramps it about 7e3 every 10 held steps; the rare run-away that lost hundreds of boxes
  held 2.6e7). `contactOverflowGuard: 'hold'` is the opt-out (the default with sleep until the
  `ste-3729-sleep-rewind-default` branch; `true` is the default for the World's storage). Its readback reports the held step's manifold and contact counts
  where no storage upstream overflowed, and otherwise bounds that do not depend on thread timing (one
  manifold a pair at most, at the points a manifold the storage was sized for; since the
  `ste-3729-rewind-default` branch, where it was last step's counts, which took three readbacks to
  grow a woken pile), and adapts no colours. FINDINGS
  2026-12-04 "Held steps leave nothing behind"; M4 Max only.
  Geometry Worlds (STE-3699, 2026-12-04, source branch `ste-3699-held-steps` from `main` at `dd337c8`): with a
  static mesh or heightfield, each step first keeps the geometry staging buffer at 1.5 staged manifolds a body slot
  and particle in use (`STAGING_PER_BODY` in [`solver.ts`](../src/avbd3d/gpu/solver.ts) `fitStaging`), and manifold
  storage at max(4,096, `maxBodies`) plus that, growing both by at least 1.25 when bodies are added; `adapt` still
  grows them past it. Before, the staging buffer started at 1,024 manifolds and grew only from readbacks, two to
  five rounds a pour, each holding steps until it landed (118 to 371 held steps in a loop yielding every 100
  steps). Now the WC-5 pour, the 513² heightfield scale cases and the terrain page at 4,000 and 64,000 hold none in
  that loop. Cost: 432 B of staging and 96 B of manifold storage a body slot or particle, nothing below 683 (where
  the 1,024-manifold staging buffer still covers them; such Worlds allocate exactly as before); 4,096 bodies: 1.69
  MiB of staging; 64,000: 26.4 MiB. Worlds without geometry do none of this. Measured: [FINDINGS](FINDINGS.md)
  "Held steps in geometry Worlds".
  Worlds without geometry (STE-3699, 2026-12-04, source branch `ste-3699-contact-presize` from `main` at `c4c4528`):
  storage starts at max(4,096 pairs, 4 a slot), max(4,096 manifolds, 1 a slot) and max(8,192 contacts, 4 a slot),
  and grows only from readbacks. A pour that spreads over a second outgrows manifolds first (the scale showcase's
  settled pile needs 2.7 a body, 2.9 pairs and 3.8 contacts), so it is held for two growth rounds: 321 and 317 of the
  first 600 steps at 10,000 and 100,000 bodies in a loop yielding every 100 steps, 173 and 230 in one yielding every
  step without waiting for the GPU, 4 and 2 in one awaiting the GPU each step. Opt-in
  `storage: { growth: 'adaptive', perBody: { pairs?, manifolds?, contacts? } }` starts each count at that many a body
  slot (`maxBodies`, plus `maxParticles`) where that is more than the above (World passes it as the solver's
  `capacity`; manifolds are capped at the pairs). It is a starting size only: `adapt` still grows storage past it, and
  absent, the World allocates and runs exactly as before. `perBody.staged` (2026-12-04, STE-3702) does the same for the
  geometry staging buffer (manifolds staged a step by static meshes, heightfields and compounds; default 1,024, or 1.5 a
  body in use). A run in which no step overflows holds none. Use `clashFallback: 'serial'` as well for
  same-device replay (see "Clashing-colour fallback" and "Particle CCD"). A held
  step keeps the contact records that fitted, which depend on thread timing (FINDINGS 2026-12-04 "Two chaotic tests
  made deterministic"). The scale showcase page uses `{ manifolds: 4, contacts: 6 }`
  (its `STORAGE`): no step held at 10,000 or 100,000 in any of the three loops, and no reallocation. Cost against
  the default's start: nothing at 1,000 bodies (the minimums cover it), +4.9 MiB at 10,000, +48 MiB at 100,000; against
  the default after it has grown in the pour, 1.2 MiB and 13 MiB less (10.9 against 12.1 MiB, 107.8 against 121.2).
  Pairs, manifolds (64 B double-buffered, 8 B of adjacency, the hash's 8 to 16 B) and contacts (128 B) only.
  Not the default: forced on every World it fails no pinned fingerprint, but costs about 0.5 KiB a slot past 1,024
  whether the slots fill or not, and three GPU tests whose subject is a held pour no longer hold. Measured:
  [FINDINGS](FINDINGS.md) "Held steps in Worlds without geometry".
  `world.contactStorage` gives `{ growth, capacity: { pairs, manifolds, contacts }, demand, overflowSteps,
  heldSteps, step }` as of the last readback (`demand`: what that step asked for, records that did
  not fit included); `await world.readContactStorage()` reads it now. The counts are kept on the
  GPU every step, so no overflow between readbacks is missed.
- `step()` advances one fixed step. `update(seconds)` runs the steps that time is owed, at
  most `maxSubsteps` (default 4). A non-finite `seconds` (`NaN`, `undefined`, ±Infinity) throws
  before the time owed changes; a negative one still counts as no time. Time owed beyond
  `maxSubsteps` steps is dropped (at most one step's worth carries over). The return value counts
  completed steps. Read-only `world.droppedTime` accumulates the seconds that this existing clamp
  discarded, starting at 0 for each World. It excludes simulated/carried time and any time an app
  clamps or never passes to `update`. A failed update does not record a discard it never reached.
  Bare `step`, body reset and destruction do not reset this World-lifetime diagnostic. It is CPU
  accounting, not GPU elapsed time; no capability flag or readback is needed. Normal JS number
  precision applies, with +Infinity if the cumulative total exceeds its finite range.
- `dt` must be positive and finite as f32, `iterations` a nonnegative safe integer (0 integrates
  without solving), and `gravity` three numbers with finite f32 components and magnitude, in
  `World.create` and their setters alike. Set `world.maxSubsteps` to a positive safe integer
  after creation. Invalid values throw before changing the previous value.
- For explicitly managed substeps, `step({ reuseManifolds: true })` skips new collision
  detection and refreshes the preceding contact set's separation and warm-start data.
  Call ordinary `step()` at the start of **every frame**, e.g. with `dt = 1/120`,
  `world.step(); world.step({ reuseManifolds: true });` advances 1/60 s. `update()`
  continues detecting on every step. This opt-in changes results: new impacts and changing
  contact normals wait until the next detecting step. It is not continuous collision
  detection; leave it off for fast projectiles or rapidly rotating contacts. Body/filter/
  constraint rewrites and queued kinematic moves force fresh detection. Advanced callers
  writing GPU buffers directly must request a detecting step themselves. The same option
  is available on `GpuSolver3D.step`. During reuse, `readPairs()` and the `pairs` counter
  retain the last detecting step's broadphase results; contact counts describe the current step.
- `params`: `gravity` (a vector, default `[0, -9.81, 0]`), `dt`, `iterations`, and the solver's stiffness
  terms (`alpha`, `betaLin`, `betaAng`, `gamma`), with the paper's defaults.
- `wind` (2026-12-04, STE-3653 D3-5): `{ velocity, gust, pressure }`, felt only by aero elements
  ([Aerodynamics](#aerodynamics-d3-5-2026-12-04-ste-3653)); default still air.
- `save()` / `restore(snapshot)` (2026-12-04, STE-3347 slices 1 to 4): the simulation's state as plain data,
  restored into a World built the same way ([Save and restore](#save-and-restore-l2-slice-1-2026-12-04-ste-3347));
  `World.encodeSnapshot` / `World.decodeSnapshot` turn it into bytes and back; `World.SnapshotError`.
- `destroy()` releases the GPU buffers. After it, `step`, `update`, adding or removing bodies and
  joints (also through retained `Body`/`Joint` handles), `read`, `readJoints` and `raycasts`
  throw or reject with "World destroyed"; a read in flight at `destroy()` rejects without
  applying anything. Calling `destroy()` again does nothing. Handle setters (`body.set`,
  `applyImpulse`, ...) also throw before changing CPU-side state. Raycasts submitted before
  destruction may still resolve with their captured inputs and body identity.
- `error` is null until device loss or an automatic counter/body read fails. Automatic reads
  retain the failure instead of rejecting without a caller; later GPU work throws or rejects.
  If an `onContact`, `onContactForce` or `onBreak` listener throws, the readback still
  gives every listener (as subscribed when its callbacks begin) every event and finishes its
  bookkeeping. An explicit `read()` (and any read sharing it) then rejects with the first
  listener error; an automatic readback reports it with `console.error` and leaves `error` null.
  Further listener errors in the same readback go to `console.error`.
  Applications should check `world.error` even while paused, show the error, destroy the old
  world and recreate the device/renderer and world. There is no automatic device recovery.
- Renderer-backed body storage is owned by World. `destroy()` also releases BodyMesh ID and
  colour storage; disposing a mesh's `geometry` releases its ID/colour storage earlier.
  Both disposal orders are safe and idempotent. Remove meshes from the scene before reuse;
  caller-provided geometry/materials and the shared device/renderer remain caller-owned.
  The renderer bridge uses Three's attribute disposal/cache path (r186 and r187); it does not
  infer storage release from geometry or texture counters.

### Choosing settings

- **`iterations`** (default 10): more is stiffer and costs more. Tall stacks and walls hold best at
  10; 4 is the paper's large-scene setting, where walls stand unhit but fall more under impact
  ([FINDINGS 8m](FINDINGS.md#2026-09-24--stage-8m-tall-brick-walls-at-4-iterations-slow-bodies-start-at-rest)).
  `world.iterations` can change between steps. A World with particles can give the cloth its own count
  (`particleIterations`, "Particle iterations" below).
- **Contact margin** (2026-12-31, STE-4405, [World](../src/lib/world.ts) on `physics/ste-4405-world-margin`).
  `World.create({ device, maxBodies, contactMargin: 0.001 })` asks built-in contacts to rest
  1 mm deep in a metre scene. The default is 0.01 times `units.length` (0.01 m without units).
  An explicit value must be nonnegative and finite as f32. It is already in scene length units.
  Read the value before [rigid pair caps](#rigid-contact-margins) or particle caps with
  `world.contactMargin`. It is the solver's existing
  `params.contactMargin` uniform, saved and restored with the other solver settings.
  `World.load` takes it as an option. The scene spec does not store solver settings.
  SDF contacts have their own penetration setting. The [marble block](../examples/marble-collapse-scene.ts)
  uses 1 mm with a 60 Hz step for ten layers and 120 Hz for deeper stacks. See the
  [measured limits](FINDINGS.md#when-the-stack-gets-deeper).

  Allow for a solver residual. One box on a floor rested 1.9 mm deep with a 1 mm margin and
  10.4 mm deep with the default (M4 Max). In a [15-course wall](../tests-gpu/contact-margin.gpu.test.ts)
  the top course lost 15.7 mm and 150.8 mm respectively at 240 Hz. At 60 Hz even a zero margin
  left 5.7 mm of settling across the wall. See [measurements](FINDINGS.md#2026-12-31--resting-overlap-in-a-wall-and-a-pile-ste-4405).
  It is reached slowly (2026-12-04, STE-3700): each step closes (1 − α) of what is left of the margin, so a body
  that arrives touching sinks 6 mm/s at first (α 0.99, 60 Hz), 2.6 mm deep at 0.5 s and 9.5 mm at 5 s, on a box,
  a static mesh or a heightfield alike, as the CPU reference does. A body placed a margin deep (its lowest point
  `contactMargin` into the surface) rests at once (`tests-gpu/resting-gap.gpu.test.ts`).
  `particleMarginFraction` caps it for rigid–particle contacts and `particlePairMarginFraction`
  caps it for particle–particle contacts. Each uses the smaller of the World margin and its radius-based cap.
- **Small, fast bodies** (2026-12-04, STE-3702): a body that travels more than its own thickness in a step (a
  0.1 m box or hull falling at 6-8 m/s at dt 1/60) can tunnel through the floor or, squeezed in a pile, leave at
  tens of m/s; the CPU reference does the same (contacts come from the step's start; there are no speculative
  contacts yet, WC-12). For boxes, `World.create({ dt: 1 / 120 })` (twice the steps) is the remedy: 4,096 boxes of
  0.12-0.2 m poured into a closed room lose 1 instead of 100-107 (`tests-gpu/small-fast-bodies.gpu.test.ts`).
  It does **not** fix 0.1 m hulls as light as a 0.1 m tetrahedron (1.7e-4 kg): those still launch at thousands of
  m/s at dt 1/120 (the WC-6 first-run pour through World: 87-178 lost; the 4,096-body pour seeded from the reference
  lost 0-1, an earlier version of this note quoted that one), and no default does (FINDINGS
  2026-12-04 "Friction anisotropy and deep-contact recovery"). Such a pour could also turn the World's buffers non-finite;
  `stability.updateGuard` (on by default since 2026-12-04) prevents that ([Update guard](#update-guard-on-by-default--2026-12-04-ste-3702)), and
  `stability.trustRegion` (opt-in) stops the launches: 0-1 lost of the tetrahedra at dt 1/60
  ([Trust region](#trust-region-and-contact-penalty-cap-opt-in--2026-12-04-ste-3702)). `world.solver.params.alpha` (default 0.99, the share
  of a step's starting penetration left uncorrected) at 0.95 recovers a box that lands 2-3 cm deep within 1 s
  instead of several. The CPU reference has opt-in deep-contact recovery for measurement (`Solver.deepAlpha`,
  `deepDepth`, `depenetrationSpeed`; ../src/avbd3d/ref/solver.ts), not on the GPU. [FINDINGS](FINDINGS.md#2026-12-04--hull-and-box-contact-stability-small-fast-bodies-deep-landings-and-the-y-up-contact-basis-ste-3702);
  `scripts/contact-stability.ts` reproduces each case.
- **Contact basis** (2026-12-04, STE-3702): `layout.ts` `UP_AWARE_CONTACT_BASIS` (off) builds every contact's
  tangent basis in a frame whose z is the solver's up (`params.up`), so a y-up World's resting normals are not on
  `orthonormal()`'s branch boundary; with z up (reference-seeded scenes) it is `orthonormal()` bit for bit. Off
  until its fingerprint changes are authorised (same FINDINGS entry). On its own it makes sliding friction
  direction-dependent in a y-up World as it already is with z up: with `massPenalty` (default on) friction rows ramp
  per tangent axis from a penalty far below the normal row's, so a box at 3 m/s on a floor stops after 1.12-1.32 m
  depending on its heading (Coulomb: 0.90 m); see FINDINGS 2026-12-04 "Friction anisotropy and deep-contact
  recovery".
- **Friction floor** (2026-12-04, STE-3702): `layout.ts` `FRICTION_MASS_PENALTY` (off) makes the `massPenalty`
  warm start floor a contact's two friction rows too, at `FRICTION_PENALTY_SCALE` (0.1) of the normal row's m/dt², in
  the four places contacts are warm-started (`floorContactPenalty`: contact reuse and the narrowphase in
  `wgsl-collision.ts`, staged geometry contacts in `wgsl-geometry.ts`; the SDF bridge). With it and
  `UP_AWARE_CONTACT_BASIS`, the box above stops at 0.8744 m at every heading, with y up or z up, on a fixed floor
  or a dynamic slab: the reference's 0.8747 m. It also fails ten GPU settling tests (the chair pile, the tilted
  cylinder and the stairs ragdolls among them), so it stays off; false gives the shader text and traces of before.
  See FINDINGS 2026-12-04 "Friction under massPenalty".
- **Hull vertex contacts** (`hullVertexContacts`, 2026-12-04, STE-3702; `WorldOptions` and `GpuSolverOptions`;
  on by default since 2026-12-04, lead-authorised, `hullVertexContacts: false` to opt out). A hull's face contact
  clips one face of the other shape (the most anti-parallel of those holding its deepest vertex) and keeps the
  clipped points behind the reference face. An irregular hull's lowest vertices
  need not share a face, so the rest are dropped: a 20-point hull 2 mm or 3 cm into a box floor lost vertices in
  167 of 400 poses, up to 3.0 cm deep, and in a pour of 4,096 boxes and hulls at dt 1/60, 48-76 slow irregular
  hulls sank through the floor per seed. With the option, the other vertices behind the reference face and inside
  its side planes are contacts too (at most 8, deepest first): every such vertex is found and none sank over 16
  seeds. Tetrahedra, octahedra, prisms and box-shaped hulls already find every vertex. Launches from crowds (a
  separate property) stay chaotic either way; with the trust region (`stability: { trustRegion }`) as well, 0-1
  bodies of 4,096 were lost per seed, against 13-15 sinking with the trust region alone. Hulls against boxes, spheres
  and hulls only: hull-triangle contacts (meshes, heightfields) are WC-6's code and unchanged. Compound hull parts
  (WC-10, `geometryContacts`' own hull narrowphase) were left out when this was written; since 2026-12-04 (STE-3343)
  the same option rewrites that narrowphase too ([Compound hull vertex
  contacts](#compound-hull-vertex-contacts-wc-10-2026-12-04-ste-3343)). **This changed the
  default behaviour of hull bodies** on 2026-12-04: a default World's hulls rest on their lowest vertices instead of
  sinking (FINDINGS 2026-12-04 "Update guard and hull vertex contacts on by default"). Measured on an M4 Max only.
  The CPU reference collides a hull as its bounding box, so it is no oracle here; `tests-gpu/hull-vertices.gpu.test.ts` checks exact geometry.
- **Experimental box witness** (`world.solver.params.deepestBoxWitness`, default `false`):
  protects the deepest fresh box-face contact from retained sticking-anchor replacement.
  Built-in contact shaders only; does not add contacts or change the reference solver.
  Takes Params flag bit 7 (`PARAMS_FLAG_BITS_3D`; no descriptor version change, the bit is additive).
  Compiled as a separate contacts module on the first enable (`CollisionStage3D.useBoxWitness`, 2026-12-03);
  the default modules' text is unchanged.
  See [bounded reproduction and limitations](BOX_DEPTH_WITNESS_2026-11-03.md).
- **`maxBodies`**: the body buffer's fixed size (160 bytes a body). Adds past it return `null`;
  disabled bodies still hold slots, and every step traverses up to the highest slot used, so size
  it near the real peak rather than far above it.
  Contact storage starts at four contacts and one manifold a `maxBodies` slot at least, and grows to
  fit the bodies added before each step (see Contact storage above), so a scene that starts in
  dense contact needs no headroom in `maxBodies` (before STE-3695 a field of towers with
  `maxBodies` equal to its body count collapsed;
  [FINDINGS](FINDINGS.md#2026-12-03--showcase-pages-what-held-and-the-maxbodies-gap)).
- **`dt` and `maxSubsteps`**: without the opt-in `ccd` (since 0.4.0-rc.1), a fast body moves `v·dt` a step
  unchecked; turn on `ccd`, or use a smaller `dt` (e.g. 1/240 with `maxSubsteps = 8`), for thin walls and fast shots.
- **Fixed storage** (`storage: { growth: 'fixed', ... }`): every capacity explicit, checked
  against the device before allocation and never grown. Needed for `three-avbd/pool`; no growth
  readbacks; overflow is dropped and counted (`world.contactStorage.overflowSteps`) rather than
  repaired or held, so size for the worst case. The
  default adaptive storage grows contacts, pairs and joints on its own and suits most scenes. See
  [Body pools](BODY_LIFECYCLE.md#body-pools). To use [per-step forces](#contact-forces-and-event-lifecycle)
  reserve `storage.contactForces: true` at creation (STE-3333, 2027-01-01).
- **Starting contact storage** (`storage: { growth: 'adaptive', perBody: { manifolds, contacts, pairs, staged } }`,
  opt-in, STE-3699; `staged` 2026-12-04, STE-3702): adaptive storage sized from the start for a pile, per body slot,
  then grown as usual. For scenes that pour or pile many bodies at once between yields (see Contact storage above);
  `{ manifolds: 4, contacts: 6 }` held no step of the scale showcase's pour. Sized so that no step is held, a run is
  repeatable (the ccd pour and compound pile tests rely on it).

How these compare with Rapier's defaults: [three-avbd vs Rapier](COMPARISON.md).

### Dispatch options (opt-in) — 2026-12-03, STE-3690

```ts
const world = await World.create({ device, maxBodies, dispatch: { directPrimal: true, skipRigidPrimal: true } });
// or on the solver: new GpuSolver3D(device, ref, { directPrimal: true, skipRigidPrimal: true })
```

Both default to `false` on a `GpuSolver3D`; false, a World or solver compiles, writes, reads and encodes
exactly what it did (fake-device logs in `tests/world-particles.test.ts`). **Default change, 2026-12-11 (STE-3690,
owner's approval; source `main` at `e89d1455` plus branch `ste-3690-default-direct-primal`): every World defaults to
`directPrimal: true`**, as a World with `sleep` has since 2026-12-04. The way back: `dispatch: { directPrimal: false }`
keeps the indirect encoding exactly (host-log tests that pin it request it so, `tests/helpers/dispatch.ts`); a
`GpuSolver3D` stays opt-in. Measured only on the M4 Max ([FINDINGS](FINDINGS.md) 2026-12-11). **Since 2026-12-11 every
World also defaults to `skipRigidPrimal: true`** (branch `ste-3690-default-skip-rigid-primal`, stacked on the two
above); the way back is `dispatch: { skipRigidPrimal: false }`. Results with them are
**bit-identical** to results without (`tests-gpu/direct-primal.gpu.test.ts`, and every case of
`scripts/direct-primal-bench.ts`). They save host and Dawn work per step, not GPU work.

- **`directPrimal`** (D1): each colour's primal pass becomes a direct dispatch whose workgroup
  count comes from the last counters readback (`readCounters`, which World runs every 10 steps;
  with the option it also copies the colours' dispatch arguments, 0.8 to 1.6 KB) instead of an
  indirect dispatch, whose argument validation costs Dawn about 8 µs each on the M4 Max
  (design §2.1). The direct kernels never do more than the indirect dispatch would: a workgroup
  past the colour's chunks exits, and a clashing colour (pending bodies, solved serially) runs in
  workgroup 0 only, so a stale count costs time, never correctness. A step uses the indirect
  encoding (the default, exactly) while no valid counts are known: before the first readback;
  after bodies, particles, joints or a body's lifecycle or mass change, contact or joint storage
  growth, or a collision-backend switch; when the colour cap or `primalLanes` changed since the
  readback, or with `fixedColors`; and after a readback that reported pending bodies. The dual,
  the sparse tail and the collision and adjacency dispatches stay indirect. Not with a custom
  solve module (`shaders.solve`: refused).
- **`skipRigidPrimal`** (D2): a particle solver whose rigid bodies all have no mass (any
  lifecycle state counts, so a disabled dynamic body keeps the rigid primal) encodes no rigid
  `primal` per colour and no sparse tail: those dispatches launch nothing. Known on the host
  exactly; no readback. No effect in a rigid-only solver or once any rigid body has mass. On by default in a World
  since 2026-12-11 (`false` turns it off); opt-in on a `GpuSolver3D`.
- **`staticColors`, `greedyColors`, `blockPrimal`** (2026-12-10, STE-3288, source: branch `ste-3288-encode-cost` from
  `main` at `d93848bb`; all default `false`, with `directPrimal` and a particle region, refused with `sleep`): for a
  solver whose constraint graph cannot change from step to step. That holds while no rigid body has mass and there is
  no self-collision range, mesh contact or collision backend: a contact then joins a particle to a body the solve
  never moves. `staticColors` freezes the colouring after a clash-free counters readback, until the host changes a
  body, particle, joint or the colour cap: a frozen step encodes no colouring pass, and from the next readback no
  empty colour (the counts are the frozen colouring's own, read with the counters). Counters read while frozen report
  the frozen colouring's `colors` and no clashes. `greedyColors` has the host colour the particles in slot order
  before the GPU colours again (`GpuSolver3D` keeps each element's third and fourth ends for it), which the GPU's
  colouring then accepts and freezes: fewer colours on a lattice. `blockPrimal` solves the particles one dispatch per
  block colour ([`block-plan.ts`](../src/avbd3d/gpu/block-plan.ts), kernel `primalParticlesBlocks` in a module of its
  own; the block words live in the colour buffer's stateB region, which nothing else reads while frozen), and only
  while every element joins two particles. `staticColors` keeps the frozen colouring, which is the default's once its
  compaction has finished; the other two solve in another valid order, so results differ from the default's. Numbers:
  [FINDINGS](FINDINGS.md) 2026-12-10; tests `tests-gpu/static-colors.gpu.test.ts`, `tests/block-plan.test.ts`.
- **With sleep** (2026-12-04, STE-3332, branch `ste-3332-sleep-direct`; lead decision): a World made
  with `sleep` defaults to `directPrimal: true` (since 2026-12-11 every World does); `dispatch: { directPrimal: false }` keeps the indirect
  encoding (its host trace is the World without sleep plus the sleep stage's lines, as before). A
  solver with both `directPrimal` and `sleep` also encodes directly, once a readback has sized them:
  - the dual (`dualDirect`, workgroups from the last readback's joints and manifolds);
  - the sleep stage's `sleepEdges` (the dual's count) and its gated park and unpark passes (a fixed
    count, at most 64 workgroups; each reads its own woke or fell gate, as `wakeArgs` and `parkArgs` do).

  With sleep, every direct primal colour and the direct dual launch at least 64 workgroups
  (`DIRECT_FLOOR`, 2026-12-04, branch `ste-3332-wake-direct`): their counts come from the last
  readback, and an island waking between readbacks would otherwise run on the few workgroups a
  mostly-asleep step needed. The single-workgroup `primalTail` (#206: the rigid primal's colours above
  those the last readback saw used) is removed on that branch for the same reason: a wake filled its
  one workgroup (at 100,000 with 50,000 woken by the host, the worst step was 243 ms against 35 ms indirect; now 37.5;
  docs/FINDINGS.md 2026-12-04 "A wake between readbacks").

  Each direct kernel loops over its items by the number of threads launched, so a stale count
  costs time, never an item; results stay bit-identical to the indirect encoding
  (`tests-gpu/direct-primal.gpu.test.ts`, `tests-gpu/sleeping.gpu.test.ts`, and the World's wake
  between readbacks in `tests-gpu/world-sleeping.gpu.test.ts`). Their WGSL is appended in modules of
  their own (`DIRECT_DUAL_WGSL` on the solve module, `makeSleepDirectWGSL` on
  the sleep start and end modules), on the same layouts: no module, binding or layout of a solver
  without sleep changes, and the sleep modules' own text is unchanged. Collision and adjacency
  dispatches (`narrowphase`, `hashInsert`, `degreeContacts`, `fillContacts`) stay indirect.
  Measured (M4 Max only): 1 awake of 10,000 goes from 0.623 to 0.354 ms a step (0.43× of the fully
  awake step), 103 dispatches (59 indirect) to 83 (4); nothing asleep is 18% faster at 10,000 and
  level at 100,000. docs/FINDINGS.md 2026-12-04 "Sleep Worlds encode directly". (Those are #206's numbers,
  with the primal tail; with the floors and no tail, 1 awake of 10,000 is 0.389 ms and 103 dispatches, 4 of them
  indirect.)

- **`directDual`** (2026-12-04, STE-3690, branch `ste-3332-wake-direct`; opt-in without sleep): with
  `directPrimal`, the dual is a direct dispatch too (`dualDirect`, DIRECT_DUAL_WGSL in a module of its own,
  workgroups from the last readback's joints and manifolds; its loop covers every constraint whatever it
  launches, so it is bit-identical). Default: on with `sleep`, as before, and **since 2026-12-11 (STE-3690, owner's
  approval; branch `ste-3690-default-direct-dual`, stacked on `ste-3690-default-direct-primal`) on in every World**
  (`WorldOptions.dispatch.directDual`; a `GpuSolver3D` without sleep stays opt-in). The way back: `directDual: false`
  keeps the indirect dual (in a World with sleep also the sleep stage's indirect passes), exactly as the World encoded
  it before. Without directPrimal it is ignored. Without sleep there is no
  floor: a direct pass launches what the last readback sized. Measured through the World on the example scenes
  (3 runs; docs/FINDINGS.md 2026-12-04 "Direct dispatch for Worlds without sleep"): 0.90-0.95× of the indirect
  step up to 34,000 bodies, 1.007× for the 100,000-body showcase pile. (Not the default until 2026-12-11; numbers for
  the flip: [FINDINGS](FINDINGS.md) 2026-12-11.)

Measured only on the M4 Max (Dawn, Node):
[`measurements/direct-primal-2026-12-03.md`](measurements/direct-primal-2026-12-03.md). **Not
measured on the M1, M1 Pro or GTX 1080, or in any browser**, which is why both stay opt-in: the
indirect validation they avoid may cost differently there (design §2.7).

### Joint tuning (opt-in) — 2026-12-03, STE-3697

```ts
const world = await World.create({ device, maxBodies, joints: { alpha: 0.9, loadPenalty: 2 } });
// or on the solver: new GpuSolver3D(device, ref, { joints: { alpha: 0.9 } })
```

Absent, `{}`, `{ loadPenalty: 0 }` or `{ limitFloor: 0 }`, a World or solver compiles exactly the module it did
(byte for byte, `tests/joint-tuning.test.ts`; fake-device logs in `tests/world-hinge.test.ts`).
Given, the solve module (and the hinge variant, and the native-sensor modules) is compiled through
[`wgsl-joint-tuning.ts`](../src/avbd3d/gpu/wgsl-joint-tuning.ts), which rewrites named lines and
refuses a module that no longer holds one. GPU only; the CPU reference is unchanged. Not with a
custom solve module (`shaders.solve`: refused). `World.create` validates it before allocating.

- **`alpha`** in [0, 1]: the stabilization α of hard joint and hinge rows (their warm-start decay
  αγ and their stabilized error C − αC(x⁻)); contacts and distance constraints keep the step's α
  (0.99). The steady error of a loaded joint is about λ(1 − αγ) / (n k (1 − α)), 0.11 λ/k at the
  defaults: 0.9 halves the 10:1 hinge's error after the transient (2.90 to 1.38 mm). A particle
  attached to a target also takes it: a teleport's jump is recovered at (1 − α) a step, faster.
- **`loadPenalty`** s ≥ 0: at the warm start, a hard joint or hinge row's penalty is floored at
  s·|λ|/(|g| dt²), the mass the row carried last step over dt² (nothing with no gravity). Only at
  the warm start: in the dual update the same floor feeds back on itself and breaks chains and
  ragdolls. 2 keeps a 10:1 cantilevered hinge within 0.70 mm and 0.19° at World defaults
  (4.57 mm and 3.59° without), 100:1 within 2.50 mm and 0.28°. It stiffens limits and ball
  joints on impact too: in the 200-ragdoll scene, 1 leaves 300 or more hinges past a limit by 10°.
- **`limitFloor`** s ≥ 0 (2026-12-04, STE-3702; source `main` at `43bcb63` plus the
  `ste-3702-pinched-limb-hinge` branch): a hinge limit row's penalty is floored at s·m/dt², m the
  lighter end's mass (a fixed end does not count), at the warm start, cold and carried (the dual
  update ramps it from there as before), as a contact row is floored at m/dt² (`FLAG_MASS_PENALTY`). The default floor is the lighter end's moment about
  the axis over (dt L)², L the limit's torque arm, which a torso hanging from a forearm on a stair
  pulls through: 66.3° past the elbow's limit in the 200 ragdolls on stairs, run 2. 0.25 holds
  every hinge there within 6.8° over 30 s (runs 0–11); 0.5 and 1 overrun worse than the default
  (FINDINGS 2026-12-04 "A hinge limit gives under its ragdoll's weight";
  `tests-gpu/hinge-limit-floor.gpu.test.ts`). Hinge modules only; it changes no other row.
- **`alignHinges`** boolean (2026-12-04, STE-3745; source `main` at `fcccd86` plus the
  `ste-3745-align-hinges` branch). A hinge's two off-axis rows, L·(nA·u, nA·v), are 0 when its axes
  are opposite as well as aligned, so a hinge bent past 90° at a landing is held flipped. There its
  angle is ill-conditioned and its limit launches it (FINDINGS 2026-12-04 "The elbow that jumps
  past its limit is a flipped hinge").
  - With the option, while the hinge is past 90° (now or at the step start) the rows are
    dir·L·√(1 − nA·nB), with Jacobians along the gradient of 1 − nA·nB, so a flipped hinge is turned
    back, about 1% of its error a step.
  - Within 90° the default lines run unchanged in their own branch, bit for bit.
  - The reference has the same rows: `solver.alignHinges = true` (`src/avbd3d/ref/hinge.ts`).
  - No record field, binding or buffer is added; the option only compiles different code into the
    hinge modules, and a module without hinges is unchanged.
  - Tests: `tests/align-hinges.test.ts` and `tests-gpu/align-hinges.gpu.test.ts`; seeded parity
    3.7e-7.
  - Measured on the stairs (FINDINGS 2026-12-04 "Aligned hinges"):
    - 0 hinges flipped and 0 guard breaks in 48 runs, against 11 and 17 runs breaking a guard without the
      option (default, `exactSpin`).
    - With `exactSpin`, the 200 ragdolls on stairs pass their test.
  - **Settling:** the stairs settle bound (2% of bodies moving) is missed in 12 of 24 runs with `exactSpin`
    and the option, against 8 of 24 without the option, and 14 of 24 in the default mode with or without
    it. The follow-up measurement found no difference between the modes: the mean share moving is
    1.95-2.15% in all four, the bound sits at the median, and 8 against 12 is within the count's spread.
    (Reworded by the lead 2026-12-04; the first wording, "settle less often", was not supported.)
  - The settle bound set for it was missed, and it ships as an opt-in by lead decision.
- **`holdYield`** boolean (2026-12-04, STE-3753; source `main` at `f978350` plus the `ste-3753-hold-yield`
  branch). A plastic fixed joint (`yieldTorque`) whose torque arm is large next to its bodies gains energy under a
  sustained overload: once its angle lock has yielded in a step, the iterates after it sit behind the rest the yield
  moved, the dual unloads λ below the yield, and that weaker λ is the next step's warm start (FINDINGS 2026-12-04
  "Hold yield").
  - With the option, a fixed joint that has yielded in the step does not unload in it: a later dual update that would
    leave |λ_ang| under the yield instead moves the rest to the pose and keeps λ_ang at the yield, in the direction
    it had before that update. The primal is unchanged.
  - A joint that never yields, or yields in every iteration of a step, steps bit for bit as without the option.
  - The reference has the same update: `solver.holdYield = true` (`src/avbd3d/ref/forces.ts`, `Joint.updateDual`).
  - Data flow: the "yielded in this step" flag is `J_YIELDED_THIS_STEP` = `J_C0_LIN + 3` (`c0Lin.w`) of a fixed
    joint's record, which nothing else reads on a fixed joint. `warmStartJoints` already writes `c0Lin.w = 0` every
    step; the variant's dual sets it to 1 when the joint yields. No record field, binding or buffer is added
    (8 storage buffers). A raw reader of the joint buffer (`readJoints`, a buffer descriptor) sees 1 there after a
    step the joint yielded in; the constant is in `src/avbd3d/gpu/layout.ts` and not exported from
    `three-avbd/advanced`.
  - Only the solve modules that hold the fixed joint's yield are rewritten (two named lines); without the option
    every module is compiled byte for byte as before.
  - Tests: `tests/hold-yield.test.ts` (the reference, and `tests/joints.test.ts` run with the option forced on:
    19 of 19) and `tests-gpu/hold-yield.gpu.test.ts`; seeded single steps match the reference to 1.8e-7.
  - Measured (FINDINGS 2026-12-04 "Hold yield"), in tonnes: the sustained overload stops at 1.124-1.135 rad
    (predicted 1.131; 3.09 without the option on the large arm), a hit bends 0.292-0.297 rad (0.300), and E rises
    at most 0.004 kJ. In kilograms the option changes nothing to 3 decimals: the overload bends 1.255 / 1.376 rad
    and a hit 0.250-0.385, a miss that comes from the joint rows' slack start, not from this option.

- **`hardening`** h, a finite number ≥ 0 in 1/rad (2026-12-05, STE-3664; source the `ste-3664-hardening` branch,
  stacked on `ste-3753-portal-frame` and `ste-3753-hold-yield`). A plastic fixed joint (`yieldTorque`) is perfectly
  plastic by default: its yield is the same however far it has bent. With h > 0 the yield grows with the bend:
  - **yield(bend) = yieldTorque · (1 + h · bend)**, with the bend in radians (`Joint.bend`, the turn from the rest the
    joint was made with to the one it holds). h is per radian of bend, so h · bend has no unit and the yield keeps
    the unit of `yieldTorque` (N·m in kilograms, kN·m in tonnes): h means the same in either.
  - **Picking h:** the yield has doubled at a bend of 1/h. To make a weld carry twice its yield once it has bent
    0.5 rad (about 29°), use h = 2. h = 0 (or leaving it out) keeps the perfectly plastic joint.
  - What it changes: a hit of energy E bends to the θ solving yieldTorque · (θ + h·θ²/2) = E instead of
    yieldTorque · θ = E, so a hit bends less and a sustained overload stops sooner; a hit that tore at `breakBend`
    may now hold. It changes nothing before the first yield, so the bend still starts at `yieldTorque`, and a pull
    still breaks at `breakForce` (`breakOnPull`).
  - The dual tests the force against the yield at the bend held before the update. A joint that yields (or, with
    `holdYield`, is held) moves its rest to the pose and then carries the yield at the bend it holds. The bounds were
    stated and met with `holdYield`; use the two together.
  - The reference has the same update: `solver.hardening = h` (`src/avbd3d/ref/forces.ts`, `Joint.updateDual`).
  - Data flow: none added. h is a constant of the solve module (`JOINT_HARDENING`), and the bend is read from the
    record's `restStart` and `rest`, as the `breakBend` test does. The rewrite changes two lines of the fixed joint's dual
    (`src/avbd3d/gpu/wgsl-joint-tuning.ts`). With h = 0 or absent every module is compiled byte for byte as before;
    joints without a yield, hinges and ball joints step bit for bit as without it.
  - Tests: `tests/hardening.test.ts` (the reference and the module text), `tests-gpu/hardening.gpu.test.ts` (seeded
    single steps match the reference to 2.5e-7) and `tests-gpu/portal-frame.gpu.test.ts`.
  - Measured (FINDINGS 2026-12-05 "Hardening"), in tonnes, h = 2 with `holdYield`: the sustained overload stops at
    0.241-0.252 rad (predicted 0.238; 1.13 at h = 0), a hit bends 0.234-0.238 rad (0.242; 0.29-0.30 at h = 0), and a
    portal frame that tore at twice its sway push holds at 0.453 rad. Kilograms keep the slack start's miss (STE-3755).

- **Swing-twist limits** (added after the tuning, same ticket): the swing-twist variant is
  compiled through the same rewrite. `alpha` reaches its warm start, primal and dual alike (both
  limit rows and the ball rows); `loadPenalty` floors its ball rows as a ball joint's, and its limit
  rows keep their own floors, as a hinge's limit does (`tests/world-swing-twist.test.ts`; the cone
  stop under `{ alpha: 0.9, loadPenalty: 0.5 }` in `tests-gpu/world-swing-twist.gpu.test.ts`).

- **`initialPenalty`** (N/m, 0 to 1e10; added 2026-12-04, STE-3664): fixed and ball joints are
  placed with their pull rows at this penalty instead of 0, which the first warm start lifts to the
  demo's 1 N/m. Hinges, springs and swing-twist limits are not touched. A load hanging on a joint made at
  rest is then caught at once instead of falling for a few steps while the β|C| ramp catches up;
  afterwards the rows decay by γ and ramp as before. It is written by the host
  (`JointSpec.initialPenalty` in `GpuSolver3D.appendJoints`), so unlike `alpha` and `loadPenalty` it
  compiles nothing: `{ initialPenalty }` alone leaves every module the default's (`tests/joint-initial-penalty.test.ts`).
  The CPU reference takes it too: `new Joint(solver, a, b, rA, rB, stiffnessLin, stiffnessAng, fracture,
  initialPenalty)`, compared over one seeded step in `tests-gpu/joint-initial-penalty.gpu.test.ts`.
  `Joint.initialPenalty` reads what a joint was placed with, and a joint's fingerprint takes it only
  when set. A body made cold again (`setEnabled`, a reset) restarts its joints at 1 N/m, as before.
  On the three-destruction collapse building, 3e4 holds it at 10 to 20 iterations; at 6 iterations it
  takes 1e5, which breaks more joints after the impulses. Break forces tuned against the default start
  may need re-scaling ([FINDINGS](FINDINGS.md), 2026-12-04, STE-3664 "initial penalty").

- **Units** (2026-12-04, STE-3753): the penalty floor (`PENALTY_MIN` 1, `src/avbd3d/ref/body.ts`) and ramps
  (`betaLin` 1e4, `betaAng` 100) are absolute numbers, so a scene in kilograms and the same scene in tonnes are
  different runs. `initialPenalty` is in the scene's own units too. A beam held by a yield 1.25 times its weight
  torque gives 0.007 rad in tonnes and 0.29 rad in kilograms (`scripts/plastic-yield-energy.ts`'s scene, 1.2 m wall,
  reference, M4 Max; [PLASTIC_SHELL_DESIGN](PLASTIC_SHELL_DESIGN.md)).

Measured only on the M4 Max (Dawn, Node), `tests-gpu/joint-tuning.gpu.test.ts` and
[FINDINGS](FINDINGS.md#2026-12-03--joint-error-the-α-bias-the-carried-load-and-limits-ste-3697).
Both stay opt-in; the findings recommend `alpha: 0.9` as a future default and list what it would
change. Not measured on the M1, M1 Pro or GTX 1080.

### Body-frame inertia (opt-in) — 2026-12-03, STE-3696

```ts
const world = await World.create({ device, maxBodies, bodyFrameInertia: true });
// on the solver: new GpuSolver3D(device, ref, { bodyFrameInertia: true }); in the reference: solver.bodyFrameInertia = true
```

Source: `main` at `9c8c62b` plus the `ste-3696-body-frame-inertia` branch. By default (as upstream
avbd-demo3d, `ref/solver.ts` and `wgsl-solve.ts`) the solver applies a body's principal moments
`diag(I)` about the **world** axes. That is right for bodies with three equal moments (cubes,
spheres, particles) and for a body still in its creation pose, and wrong for any other turned body: a
capsule lying on its side rolls with its transverse moment, a turned plank or limb swings and tumbles
with moments about the wrong axes. With the option the solver uses the principal moments about the
body's own axes. Absent or false, a World or solver compiles, writes and dispatches exactly what it did
(`tests/body-frame-inertia-variant.test.ts`: fake-device fingerprints and every solve module's text
pinned on `9c8c62b`); the reference's default is the demo's code (its fixtures unchanged).

- **Where inertia enters, and what changes.** (1) The primal's inertial block (Eqs. 5, 6): the
  angular part becomes `R diag(I) Rᵀ / h²`, and its right-hand side that matrix times
  `qsub(q, q̃)`. (2) The inertial target `q̃` and the warm start's extrapolation (Eq. 2): both turn by
  a predicted angular velocity with the gyroscopic term (below) instead of `ω`. (3) The velocity
  update (BDF1) holds no inertia and is unchanged. Contacts, joints, hinges and swing-twist rows
  stamp Jacobians and penalties only; their penalty floors already use the moment about the joint
  axis in the body's frame, and stay as they were.
- **At which rotation.** `R` is the step-start rotation `x⁻` (`initialRot`, already stored): the block
  is then constant over the iterations, so the 6x6 system stays the Newton step the solve assumes (at
  the current iterate the block would depend on `q`, and its derivative would belong in the Hessian),
  and it costs one more load per body in each primal pass. The block lags the true orientation by
  one step's turn `ω h`.
- **Gyroscopic term: included.** One Newton step of implicit Euler on the body-frame Euler equations,
  `I ω' + h ω' × I ω' = I ω` (Catto, GDC 2015), at `x⁻`, for dynamic bodies only (a kinematic body
  keeps the spin it is given). A singular Jacobian or a non-finite result keeps `ω`; a result that
  would grow `|I ω|` is scaled back to it, so the term never adds energy. Without it (the reference's
  comparison flag `solver.gyroscopic = false`, CPU only) a torque-free body spins about a fixed
  world axis at constant `ω`: angular momentum is not conserved for a spin off a principal axis and
  the tennis-racket flip never shows. Its cost is implicit Euler's dissipation where the spin leaves
  a principal axis (measured below; opt-in `gyroscopicMidpoint` removes it:
  [Gyroscopic midpoint](#gyroscopic-midpoint-opt-in--2026-12-04-ste-3696-follow-on)).
- **Equal moments are untouched.** A body with `I.x == I.y == I.z` takes the default lines, then
  skips the rewritten ones: cubes and spheres are bit-identical on and off (the reference's demo
  scenes of cubes, 200 steps; a World of cubes, spheres and a ball joint, 300 steps on the GPU).
- **Composition.** The rewrite applies to every built-in solve module: hinge and swing-twist variants,
  joint tuning (applied after it), native-sensor modules, and the direct primal (which calls the
  rewritten `accumulate`; bit-identical to the indirect encoding with the option on). Particles
  (identity rotation, zero moments) are unaffected; capsules and hulls (their principal frame is
  their body frame) are what it is for. No binding, buffer, record or layout changes; the solve and
  topology layouts stay at eight storage buffers. Not with a custom solve module (`shaders.solve`:
  refused).
- **Not changed: the spin decay of the quaternion step.** Independently of this option, a spinning
  body loses angular speed: the step turns by `qaddv` (a first-order quaternion step,
  `normalize(q + ½ [ωh, 0] q)`) and the velocity update reads the turn back with `qsub`
  (`2 vec(Δq) / h`), which returns `ω / √(1 + (ωh)²/4)`. Each step loses `(ωh)²/8` of `|ω|`: 7.4 % of
  `|L|` over 10 s at 2 rad/s, 87 % at 10 rad/s, for a cube as for a plank. Rolling capsules feel it
  as a drag rising with speed. Reading the turn back with the step's exact inverse,
  `2 vec(Δq) / (Δq.w h)`, removes it (the reference test measures this); it changes every spinning
  body, so it is left for a separate opt-in (docs/FINDINGS.md "Body-frame inertia"): since STE-3698,
  [Exact spin](#exact-spin-opt-in--2026-12-04-ste-3698).

Measured on the M4 Max only (Dawn, Node; World defaults: 60 Hz, 10 iterations, g 9.81 unless stated;
`tests-gpu/body-frame-inertia.gpu.test.ts`, `tests-gpu/body-frame-inertia-stability.gpu.test.ts`,
`tests/body-frame-inertia-ref.test.ts`):

| Case | With the option | Without | Analytic |
|---|---|---|---|
| Capsule r 0.2, h 0.4 on its side, 10°: acceleration from 2 s of travel | 1.1444 m/s² (−0.9 %) | 0.4660 | 1.1549 (axial moment) |
| the same, from the speed at 1 s / at 2 s | 1.1484 (−0.6 %) / 1.1071 (−4.1 %, the spin decay above) | 0.4642 | 1.1549 |
| Long box 1 × 0.1 × 0.2 on a hinge, turned, 5°: period | 1.6425 s (+0.11 %) | 1.4330 s (−12.7 %) | 1.6408 s |
| the same box on a ball joint | 1.6485 s (+0.10 %) | 1.4318 s (−13.1 %) | 1.6469 s |
| 16-sided prism hull (r 0.15, 1 m) swinging about its axis on a ball joint | 1.4499 s (−0.002 %) | 1.6548 s (+14.1 %) | 1.4500 s |
| Torque-free 0.2 × 0.5 × 1 box, 2 rad/s about the major / minor axis, 10 s: largest axis-to-L angle | 0.70° / 3.21° | 0.50° / 3.21° | 0.72° / 3.27° (polhode) |
| the same: direction of L after 10 s | turned 0.036° / 0.183° | 0.167° / 0.900° | 0° |
| the same about the intermediate axis: first flip | 4.367 s | never | 4.307 s (RK4) |
| GPU against the reference, seeded single step / 60 free steps (5 scenes) | ≤ 4.9e-7 / ≤ 7.4e-6 | (default module from the same seeds: up to 5.6e-4) | |

Cost (`scripts/body-frame-inertia-bench.ts`, interleaved, the GPU shared with other workers' runs at
times): Wall smash 2k 2.439 → 2.475 ms a step (+1.5 %; GPU solve 1.704 → 1.835 ms), Brick ring 110k
8.475 → 8.595 ms (+1.4 %). Not measured on the M1, M1 Pro or GTX 1080. Stays opt-in. With it, the
existing rare elbow-limit burst in the 200 box ragdolls on stairs (a body at rest reaching 20 to 100
rad/s in one step) occurred in 3 of 11 trajectories, against 1 of 11 without. FINDINGS gives the
recommendation on the World default and the pinned tests a change of default would touch.

### Start at rest (World option) — 2026-12-06, STE-3773

```ts
const world = await World.create({ device, maxBodies, maxParticles, startAtRest: 'rigid' }); // or false; default true
// on the solver: new GpuSolver3D(device, ref, { startAtRestRigidOnly: true }), fixed at construction;
// false is solver.params.startAtRest = false, read each step
```

Source: `main` at `6b2fbc1` plus the `ste-3773-start-at-rest` branch; measured headless on an M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-06 "Start at rest holds a soft body up"). The rest start (Stage 8m) starts a dynamic
body slower than `REST_SPEED` (0.1 m/s) from its step-start pose, which keeps tall rigid stacks from pumping at few
iterations. Particles are bodies to it, and it holds a soft body up: a particle held by stiff elements moves only a
small share of the way to its inertial target in one sweep, so from its step-start position a tet body gains a
fraction of g·dt² a step, stays under 0.1 m/s, and is started at rest again.

| `startAtRest` | Rigid bodies | Particles | What is compiled |
|---|---|---|---|
| `true` (default, or absent) | rule on | rule on | exactly what the World compiled before |
| `'rigid'` | rule on | never started at rest | `warmStartBodies` alone from its own module (one line rewritten, a named line that fails loudly if moved); same layout and group |
| `false` | rule off | rule off | the default's modules; `world.solver.params.startAtRest` is false |

- **Measured** (`tests-gpu/rest-start.gpu.test.ts`, `scripts/rest-start.ts`). The NeDO cantilever at 100:1 hangs
  430.1 mm over 5 to 6 s with `'rigid'` and with `false` (the two agree to the bit; CPU reference 444.4 mm) and 62.1 mm
  with `true`. A 1e5 Pa jelly cube released from rest has dropped 0.993 of ½gt² at 0.5 s with `'rigid'`, 0.887 with
  `true`. A cloth sheet falls the same in every mode (1.016). A stack of six boxes steps identically with `'rigid'`
  and the default (largest difference 0 m).
- **Not fixed by it.** A stiff tet body released from rest falls slowly in every mode: a 1e7 Pa cube has dropped
  0.17 of ½gt² at 0.5 s with `'rigid'` or `false` (0.0003 with `true`). The warm start's share of gravity begins at
  zero and grows only by what each solve achieves (FINDINGS, same entry).
- `'rigid'` composes with `startAtRestMovingSupport` (one `warmStartBodies` module with both rewrites). It is GPU
  only: the CPU reference has no `startAtRest`. `'rigid'` is refused with custom solve shaders at the solver.
- The default is unchanged. FINDINGS lists what a change of default would touch.

### World units (opt-in) — 2026-12-30, STE-4434

```ts
// Blocks of 1 cm in a scene in metres. Without `units` a stack of ten sinks by two blocks
const world = await World.create({ device, maxBodies, dt: 1 / 600, units: { length: 0.01 } });
// 1 m blocks in a scene written in centimetres: gravity: [0, -981, 0], units: { length: 100 }
// 1 m crates of 600 kg/m³: units: { length: 1, mass: 600 }
world.units; // { length, mass, time } completed, or null
```

Source: branch `ste-4434-world-units` from `main` at `dd130922`; measured headless on an M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-30 "The same scene at any size"). The solver has fixed numbers that suit bodies about a
metre across with a mass of about 1: contacts start at 1 N/m and stiffen by 10,000 N/m for each metre of overlap, rest
1 cm deep, and count as resting under 0.1 m/s. `units` tells the World how large your scene is, and those numbers are
scaled to it. A scene and its model at any size then move alike.

| Option | What to give | Default |
|---|---|---|
| `length` | the width of a typical body, in the scene's own units | 1 |
| `mass` | a typical body's mass | `length`³, a body of the default density |
| `time` | how long a motion takes here, over how long the same motion takes a 1 m body on Earth | √(`length` · 9.81 / gravity): √`length` on Earth, 1 without gravity |

- **What is scaled.** The penalty limits and their ramp, the contact margin, the narrowphase's tolerances, the speeds under
  which a body rests, sleeps (with `sleep: true`) or bounces, the speed `ccd: true` starts at, the gusts and the default
  pressure of the wind, and the defaults of `addCloth` (`density`, `stretch`, `weld`) and `addStrands` (`substeps`).
- **What is not.** A value you give is taken as given: a density, a stiffness, a `contactMargin`, `ccd.minSpeed`, your own
  sleep thresholds, a body's default density of 1. A `CharacterController` keeps its defaults and tolerances in metres.
- **The time step is yours.** A scene at 1/100 the size moves ten times as fast for its size, so equal steps need a tenth
  of `dt`. A stack of ten 1 cm blocks stands to 0.03% at 600 Hz, sags 1% at 240 Hz and 13% at 120 Hz, and falls in at 60 Hz.
- **Fixed for the World's life.** Gravity set later does not change `time`. A snapshot restores only into a World of the same
  units.
- **Refused** with SDF collisions and with custom shaders (their numbers are in metres), and when a scaled limit leaves
  what a 32-bit float holds (so `length` is from about 1e-5 to 1e7 at the default density).
- **Absent, nothing changes**: every module is compiled byte for byte as before.
- **A new number with a unit** in a shader needs an entry in `wgsl-units.ts`. `tests-gpu/units.gpu.test.ts` runs seven
  scenes at 1/16, 1 and 16 times the size and compares every position bit for bit, so a missing one shows.

### Rigid contact margins

**2027-01-02, STE-4519.** For a scene with several size scales, set
`rigidMarginFraction` when creating a [World](../src/lib/world.ts) or
[GpuSolver3D](../src/avbd3d/gpu/solver.ts). Omit it to keep the global margin
for rigid pairs.

```ts
const world = await World.create({ device, maxBodies: 128, rigidMarginFraction: 0.005 });
```

The target overlap is the smaller of `contactMargin` and the fraction times the
smallest local bounding box dimension across both bodies. With the 10 mm default
in a metre scene, a 1 m sphere against a 0.5 m wall gets a 2.5 mm target. Two
1 m spheres get 5 mm. An explicit 1 mm margin still gives both pairs 1 mm.
The target allows for settling. Impacts and solver residuals can exceed it.
See the [sphere pile measurements](STABILITY.md#sphere-pile-contact-depth).

- Use a dimensionless value in (0, 1] representable as a normal f32. Body sizes
  and the margin are in the same scene units. `World.load` takes this option.
  Restoring a snapshot requires the same compiled fraction.
- Both shapes must be boxes, spheres, capsules or convex hulls. Hulls use the
  local bounds as a proxy for thickness. A thin feature can be smaller.
  Meshes, heightfields and compounds retain the global margin. Particles keep
  their own options. Requires built-in shaders and collision.
- [The shader helper](../src/avbd3d/gpu/wgsl-rigid-margin.ts) uses the sizes in
  the body buffer for new and reused contacts. Broadphase bounds and CCD searches
  stay the same. Gravity support, restitution, CCD response and
  [contact events](../src/lib/contacts.ts) use the same offset. For a speculative
  contact the event threshold is the pair margin divided by `1 − alpha`, so
  detecting an approaching pair alone cannot begin a touch. There is no extra
  dispatch or storage binding. A capped World's [fixed storage plan](../src/avbd3d/gpu/storage-budget.ts)
  counts 48 bytes for the event uniform instead of 32 to hold both operands.
- With `massPenalty` enabled, a resting body on a fixed support can inherit
  normal stiffness from its last load. This only applies when the cap reduces
  the target, the surfaces still touch, and the previous normal force survives
  warm start. The additional floor is the decayed force magnitude divided by
  the pair margin, limited to 32 times the moving body's mass over dt²,
  or less with `stability.contactPenaltyMass`. It changes neither the force
  nor the friction rows. A new contact starts with the usual penalty.
  When motion at that contact point clears both the margin and the current penetration,
  the contact goes back to the usual mass floor. During lift-off the solver
  ignores stiffness from an unloaded point if both the current iterate and
  the free translation put the body clear of its support. Angular CCD
  impacts use their own contact frame and stay in the solve.
  [The coupled drop test](../tests-gpu/rigid-margin.gpu.test.ts) uses two
  layers of triangle cloth, a rolling sphere and a removable 20 mm plate.

### Weight support for box columns (opt-in) — 2027-01-01, STE-4516 and STE-4518

```ts
const world = await World.create({ device, maxBodies: 32, gravityWarmStart: true });
```

Set `gravityWarmStart` at construction on [World](../src/lib/world.ts) or
[GpuSolver3D](../src/avbd3d/gpu/solver.ts). It defaults to `false`. Leave it off for
scenes that rely on boxes settling into the configured margin. With it on, a balanced
box can rest exactly where it touches, even when placed directly on the floor. A
1 m cube on a floor at zero can therefore have its centre at 500 mm with a 10 mm
margin. The original [G7 step-size test](STABILITY.md#step-size) expects 490 mm.
The contact detection range stays the same. A World snapshot distinguishes the modes.

The [pass](../src/avbd3d/gpu/wgsl-gravity-warm-start.ts) starts at a free top and
checks up to 64 dynamic boxes down to a stationary fixed box. Each interface needs
four touching points, a normal along up and nonnegative pressures that balance
the weight and its moments. Only motion within numerical tolerance is allowed.
A branch, a joint, a sensor, a moving base, a slope or a load outside the supported
pressure distribution disqualifies the path. Near a corner, if the four-point
fit would pull on one contact, the pass tries to balance the load on the
remaining three. Only compressive or zero pressures are allowed. At an edge,
the pass can remove a negative round-off residual if the renormalized forces
still meet the same position tolerance (one millionth of the box radius).
Use the built-in shaders and collision backend. The GPU check covers rigid boxes
at metre scale.
See [stability measurements](STABILITY.md#box-support-follow-up).

With this option, [collision detection](../src/avbd3d/gpu/collision-stage.ts)
refreshes a resting box’s reference pose once its change in position plus
its radius times the small rotation exceeds half a millionth of that radius.
This preserves reuse through round-off and updates the patch when a real
support edge moves less than the usual 2 mm tolerance.
A substep that explicitly reuses a manifold can still retain its points.
The contact anchors must coincide within round-off along the normal and
both tangents (`718d39e0`). The resultant force must also act within each
box’s own face, even if friction has shifted an anchor beyond the edge
([STE-4516 edge tests](STABILITY.md#when-support-moves)).

[Source at `1922d3ba`](../src/avbd3d/gpu/solve-stage.ts). One extra dispatch
before `warmStartBodies` uses the integration group for the current contact parity.
It writes normal multipliers, raises the normal penalty floor when `massPenalty` is
on, and removes the inward margin bias on those points. If a touching column has two
free ends it clears the inherited load and marks the boxes for an inertial prediction.
The marks use the adjacency fill counters after sorting. Topology clears them each step.
No new buffer, CPU transfer or change to the iteration count. With the option off
there is no extra pass or binding.

### Weight support for ball joints (opt-in) — 2027-01-02, STE-4517

The same `gravityWarmStart` option also balances chains of up to 64 resting
rigid bodies. Use hard, unbreakable `ball` joints with coincident anchors.
Each joint must lie on the gravity line through the centre of the load
it carries. The support can be a stationary fixed body or a world anchor
with the default `'legacy'` policy. An `'inertial-hard'` world anchor keeps
its own [preparation pass](WORLD_ANCHOR_POLICY.md) and excludes that path.
The [shader](../src/avbd3d/gpu/wgsl-gravity-warm-start.ts) uses the actual
mass times the body's gravity scale. Negative scales, moving supports,
branches, soft joints, angular locks and joint limits skip this estimate.
So does a load that would apply a torque about its anchor.

[The integration group](../src/avbd3d/gpu/solve-stage.ts) now binds the
existing joint records and endpoint table when the option is enabled.
After `warmStartJoints` computes anchor errors, the existing gravity pass
checks the path, sets each joint's initial force and raises the penalty
floor along gravity using the mass carried divided by the squared step
duration. The ordinary solver can change these forces on every iteration.
The link masses, inertia tensors and material stiffness stay unchanged.

When a resting chain comes free, the initial guess uses the mass-weighted
mean acceleration of each free piece, separately on either side of a
restored contact. The joint carries the difference
between that and the acceleration of the bodies below it. Equal scales
give zero tension. Each body's inertial target still uses its own gravity.
The spent fill counter stores the nonnegative mean scale with its high bit
set for this prediction. Loose box columns keep their separate release
flag. The next topology pass clears both.

A cut can restore contact between two links. A downward contact from the
upper link cannot suspend the lower one. Only one such interface is
allowed, and a fresh static estimate needs an unloaded, coincident patch
normal to gravity. A moving chain can shed a previous load without
receiving a static estimate. The solver scales its cached force to the
remaining weight and caps the inherited penalty when the mass drops. The
normal joint and contact iterations follow in either case.

For readers of the raw [joint record](../src/avbd3d/gpu/layout.ts), a
hard ball joint's `c0Lin.w` stores the negative of the last supported mass
including gravity scales (zero for no history). Fixed joints keep their
zero or one yield flag. The history survives a snapshot and a shader
recompile. No buffer size changes. See the [load and motion checks](STABILITY.md#suspended-loads).

### Rest start only where held up (opt-in) — 2026-12-29, STE-4395

```ts
const world = await World.create({ device, maxBodies, startAtRestHeldUp: true }); // or 'loose'; default false
// on the solver: new GpuSolver3D(device, ref, { startAtRestHeldUp: true }), fixed at construction
```

Source: `main` at `a0b8d587` plus the `ste-4395-rest-rule` branch; measured headless on an M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-29 "Touching boxes hang in the air"). The rest start applies to a slow body only while
the contact forces it carries over from the last step hold at least half its weight (`HELD_UP_SHARE`), measured along
`up` with the body's own gravity scale. Joints, springs and elements do not count, and without gravity nothing is held.

- **Turn it on** for steps shorter than 1/60 s, gravity weaker than Earth's, bodies on joints, or stiff soft bodies. The
  default lets touching boxes that lost their support hang in the air: in a ring of 144 at 240 Hz the slowest falls
  0.005 of g·t²/2 in 2 s, 0.989 with the option.
- **Tall walls still stand:** the 40-course ring keeps all 9,840 bricks for 30 s at 4 iterations.
- **`'loose'`** (2026-12-30, source `main` at `b7366622` plus the `ste-4395-loose-bodies` branch) asks it only of bodies
  held by contacts alone. Particles, bodies with a joint or an element, and every body without gravity keep the default's
  rule. Use it where things hang: with `true` a chain, a rope or a cloth swings on instead of coming to rest
  ([FINDINGS](FINDINGS.md) 2026-12-30 "Held up, for loose bodies only"). It does not free a propped arm or a stiff beam.
- It composes with `startAtRest: 'rigid'` (which it makes unnecessary for a hanging or falling soft body) and
  `startAtRestMovingSupport` in one `warmStartBodies` module. With `startAtRest: false` it does nothing. GPU only; refused
  with custom solve shaders at the solver.

### Particle initial guess (World option) — 2026-12-11, STE-3657

```ts
const world = await World.create({ device, maxBodies, maxParticles, particleGuess: 'inertial' }); // default 'adaptive'
// on the solver: new GpuSolver3D(device, ref, { inertialParticleGuess: true }), fixed at construction
```

Source: branch `ste-3657-strand-viewer` (stacked on `ste-3657-hair-perf` and `ste-3657-strand-solver`); measured
headless on an M4 Max only ([RODS_DESIGN](RODS_DESIGN.md) §8.13). Each step's solve starts a body from x + v·dt + w·g·dt²,
VBD's adaptive guess, with w the last step's acceleration along gravity as a fraction of g, clamped to [0, 1]. A particle
at rest has w = 0 and starts where it was. Held by stiff rows, one sweep moves it a vanishing fraction of the way to
where gravity would carry it, so a resting particle under stiff elements barely sags: arm A's hair (rods on hard
stretch rows) neither sagged (0.00005 mm) nor returned after a shake (RODS_DESIGN §8.12).

| `particleGuess` | Rigid bodies | Particles | What is compiled |
|---|---|---|---|
| `'adaptive'` (default, or absent) | adaptive | adaptive | exactly what the World compiled before |
| `'inertial'` | adaptive | the full prediction, w = 1 | `warmStartBodies` alone from its own module (one line added after a named line that fails loudly if moved); same layout and group |

- **Measured** (`scripts/strand-eval.ts --guess inertial`, arm A on the hair scene; RODS_DESIGN §8.13). At 8 steps of
  1/960 s and 8 iterations a 1/120 s frame, arm A sags 30.4 mm (the per-strand kernel 29.7), its drawn strands drift
  12.2 mm RMS (40.1 adaptive) and it passes M3 over 5 minutes (stretch 0.24%, 0.0016 m/s at the end; adaptive fails at
  0.051 m/s). At the scored dt 1/120 and 10 iterations it sags 27.0 mm and drifts 4.6 mm, but its stretch rows hold
  only 25.7% (8.3% adaptive), and M3 fails (27.2%, 0.25 m/s).
- `tests-gpu/particle-guess.gpu.test.ts`: at 0 iterations a resting particle takes v_y = −k·g·dt after step k with
  `'inertial'` (bound 1e-4, measured within 1e-6), and 0 with `'adaptive'`; a box keeps 0 in both.
- It composes with `startAtRest: 'rigid'` and the moving-support rewrite (one `warmStartBodies` module). It is GPU only:
  the CPU reference keeps the adaptive guess. It is refused with custom solve shaders at the solver.
- The default is unchanged. No scored hair run uses it (§8.6); a default change is not proposed here.

### Moving support (opt-in) — 2026-12-05, STE-3761

**The World default since 2026-12-08 (STE-3773, default change; source `main` at `ed3fa12` plus the
`ste-3773-moving-support-default` branch).** `World.create` turns it on unless `startAtRestMovingSupport: false` is
given, which compiles and binds exactly what the World did before. `GpuSolver3D`'s option stays off by default. Why:
the rider below ends 0.086 m from a Coulomb block instead of 1.56 m behind; the 40-course ring still loses 0 of 9,840
bricks; conveyors, turntables, pushers, carts, glides, slow pushes and a pendulum are within 0.5 mm and 2%
([FINDINGS](FINDINGS.md) 2026-12-08, `startAtRest` on rigid bodies). M4 Max under headless Dawn only. The heading
keeps its old name so links to it hold.

```ts
const world = await World.create({ device, maxBodies }); // on by default since 2026-12-08
const before = await World.create({ device, maxBodies, startAtRestMovingSupport: false }); // the World as before
// on the solver: new GpuSolver3D(device, ref, { startAtRestMovingSupport: true }); fixed at construction
```

Source: `main` at `795bb7b` plus the `ste-3761-moving-support` branch; measured on an M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-05 "`startAtRestMovingSupport`"). `startAtRest` (on by default) starts a dynamic body
slower than `REST_SPEED` (0.1 m/s) from its step-start pose. With the option a dynamic body with a contact pair
against a fixed body whose record holds a nonzero `vel` or `angVel` when `warmStartBodies` runs (a `moveTo` slide, a
conveyor or turntable given a velocity with `set`) is not started at rest that step. The test walks the body's
adjacency (built this step) and reads the manifolds' body pairs; it reads no contact, so a sensor pair counts too.
With `startAtRest` off it does nothing (byte-identical). It is GPU only: the CPU reference has no `startAtRest`.
Refused with custom solve shaders.

- **What changes.** `warmStartBodies` only, compiled from its own module (the rest-test line rewritten, a named line
  that fails loudly if moved, and `onMovingSupport` appended); every other pipeline is made from the module it was.
  Its group gains `adj` and `manifolds`, one group per contact parity.
- **Measured.** A rider on a platform that turns back stays within 0.0856 m of a Coulomb block (0.0990 m with a slide
  per 15 steps), the same records as `startAtRest` off; a box at rest, a resting stack and two brick rings (one the
  40-course Stage 8m wall, 3,600 steps) byte-identical with it on and off; the 110k ring 1.004× a step.

### Exact spin (opt-in) — 2026-12-04, STE-3698

```ts
const world = await World.create({ device, maxBodies, exactSpin: true });
// on the solver: new GpuSolver3D(device, ref, { exactSpin: true }); in the reference: solver.exactSpin = true
```

Source: `main` at `fabd74a` plus the `ste-3698-free-spin` branch. By default (as upstream avbd-demo3d:
`maths.h` `quat + float3` and `quat - quat`, `solver.cpp` lines 171, 186 and 239) a step turns a body by
`qadd(q, ωh) = normalize(q + ½ (ωh, 0) q)` and the velocity update reads its angular velocity back as
`qsub(q, q⁻) / h = 2 vec(q q⁻⁻¹) / h`. The two are not inverses: a free body turned at `ω` reads back
`ω / √(1 + (ωh)²/4)`, so after `n` steps `1/ω² − 1/ω0² = n h²/4`. That is a relative loss of `|ω|` (and `|L|`) of
about `ω² h / 8` a second and of energy `ω² h / 4`, whatever the iteration count (the primal leaves a free
body at its inertial target). With the option the velocity update reads the turn back as the step's exact
inverse, `2 vec(Δq) / (Δq.w h)` with `Δq = q q⁻⁻¹` taken with `Δq.w ≥ 0`, so a free body keeps its rate.

- **What changes.** The angular velocity update in `updateVelocities`, in every built-in solve
  module the solver makes: hinge, swing-twist, native-sensor, tuned and direct variants, after body-frame
  inertia and position precision. The rewrite is
  [`wgsl-exact-spin.ts`](../src/avbd3d/gpu/wgsl-exact-spin.ts), a named line that fails loudly if moved; the
  reference is `exactSpin()` in `ref/solver.ts`. Positions, the primal, the inertial
  target, the warm start, contacts and joints are untouched. No buffer, binding, layout or dispatch changes;
  absent or false, a World or solver logs exactly what it did (`tests/exact-spin.test.ts`; the default modules'
  pinned fingerprints in `tests/body-frame-inertia-variant.test.ts` still hold). Not with a custom solve module
  (`shaders.solve`: refused).
- **Small turns, 2026-12-28.** [STE-4280](https://linear.app/sbobyn/issue/STE-4280) preserves the same
  formula. Choose the sign of the end pose closest to the start. Since `q₀ conj(q₀)` has zero vector part,
  compute the numerator from `(q₁ − q₀) conj(q₀)` and the scalar from `dot(q₁, q₀)`. This avoids cancellation
  of order-one products at small angles. The [960 Hz regression](../tests-gpu/exact-spin.gpu.test.ts) uses
  the actual stored endpoints of 32 tilted boxes. On M4 Max with Dawn/Metal the peak component error against
  the f64 reconstruction fell from 8.45e−5 to 4.26e−9 rad/s. The test isolates readback arithmetic from the
  rounding of the integrated poses.
- **The floor.** `Δq.w` is floored at ½, a turn of 120° in one step (208 rad/s at 60 Hz through `qadd`), so the
  read-back is bounded at `4/h` (the default's at `2/h`) and a half turn never divides by zero; GPU buffers
  stay finite.
- **What it reads.** The step turns a body by `2 atan(ωh/2)` per step, a little less than `ωh`. The exact
  read-back returns the `ω` the step was given, so the body keeps turning at that slightly slower rate: a
  constant phase lag of about `(ωh)²/12` (0.23 % at 10 rad/s and 60 Hz), not a decay. An exponential-map step and
  read-back (exact turn `ωh`) would remove it too, but change the inertial target and the warm start as well.
- **Not touched: body-frame inertia's gyroscopic term.** With `bodyFrameInertia` (STE-3696), a spin off a
  principal axis still loses `|L|` through the implicit gyroscopic step (10 % in 10 s at 3 rad/s, 60 Hz; see
  FINDINGS). The default stays world-axis inertia. Opt-in `gyroscopicMidpoint` removes that loss
  ([Gyroscopic midpoint](#gyroscopic-midpoint-opt-in--2026-12-04-ste-3696-follow-on)).

Measured on the M4 Max only (Dawn, Node; `tests-gpu/exact-spin.gpu.test.ts`, `tests/exact-spin.test.ts`): a free
1 m cube (the reference and the GPU), `|ω|/ω0` after 10 s at 10 iterations (1, 4, 10 and 20 iterations agree to
2e-6 on the GPU and to 1e-9 in the reference):

| Rate, ω0 | Upstream C++ (f32) | Reference (f64), default | GPU, default | Analytic | GPU, `exactSpin` |
|---|---|---|---|---|---|
| 60 Hz, 2 rad/s | 0.92580–0.92584 | 0.925820 | 0.92585 | 0.925820 | 0.99997 |
| 60 Hz, 10 rad/s | 0.43994 | 0.439941 | 0.43995 | 0.439941 | 1.00000 |
| 120 Hz, 2 rad/s | 0.96065–0.96073 | 0.960769 | 0.96076 | 0.960769 | 0.99997 |
| 120 Hz, 10 rad/s | 0.56949 | 0.569495 | 0.56951 | 0.569495 | 1.00000 |

With the option the GPU matches the reference's `exactSpin` in seeded single steps to ≤ 5.8e-6 (a tumbling plank,
turned planks dropped on the ground, a hinge pendulum, a ball-joint pair; the default module from the same seeds:
up to 1.3e-3). In a World (y up, g 9.81, 60 Hz, 10 iterations) a thrown cube spinning at 6 rad/s keeps 6.0001 after
10 s (3.7949 without, analytic 3.7947); a sphere rolls down 10° at 1.2269 m/s² (ω r / v 1.005; without: 1.2064, analytic
5/7 g sin θ 1.2168); a six-box stack after 5 s ends where it does without the option, to the bit. Cost: three
more operations per body per step, not timed. Not measured on the M1, M1 Pro or GTX 1080. Stays opt-in.

### Colour compaction (opt-in) — 2026-12-04, STE-3748

```ts
const world = await World.create({ device, maxBodies, rotatingCompaction: true });
// on the solver: new GpuSolver3D(device, ref, { rotatingCompaction: true }); 3D only
```

Source: `main` at `fcccd86` plus the `ste-3748-rotating-compaction` branch. Each step's colouring starts from the last
step's colours. Compaction (`colorCompact` in [`wgsl-topology.ts`](../src/core/wgsl-topology.ts)) lets a body drop
to its lowest free colour only when it beats every neighbour under a fixed hash priority, so in a resting scene the
same bodies pass every step and the rest keep the colours they had while the scene moved: a 34k jointed drop at rest
keeps 30 colours (21 bodies left at the cap's last colour by the first steps, 16 empty colours below them) where
colouring it afresh finds 10. With the option, compaction's test (only that one) uses `compactionBeats`, the priority
re-hashed with `params.step`, so every body passes now and then and the colouring drops, a few bodies a step, to
about what colouring afresh finds. Jones-Plassmann's order and the pending test keep the fixed priority.

- **What changes.** The topology module: one function added after `beats` and one call in `colorCompact`, two named
  rewrites that `tests/rotating-compaction.test.ts` applies to the default text (each must match once). The host's
  `adaptColors` keeps at least 8 Jones-Plassmann rounds instead of 4: with 4, the tighter caps the option reaches
  left new contacts' clashes unresolved in more steps than the default (ragdolls on cloth 11 against 7). No buffer,
  binding, layout or dispatch changes. Absent or false, every module, write and dispatch is the default's and the
  adaptation gives the same cap and rounds after each readback (pinned in the same test). 2D never asks for it (its
  `Params` has no step). No effect with fixed colours, which skip compaction.
- **Determinism.** The priority depends only on the body index and the step number: two runs with the option are
  bit-identical (`tests-gpu/rotating-compaction.gpu.test.ts`, bodies and colour words).
- **Measured** on the M4 Max only, with other sessions' GPU tests running (2 to 42 processes; colour and pending
  counts are exact, times indicative): settled step time ÷ the default 0.73 on the jointed drop, 0.92 on ragdolls on
  cloth 24k, 0.96 to 1.02 elsewhere; FINDINGS has the table, the bounds and the traces. Not measured on the M1,
  M1 Pro or GTX 1080. Stays opt-in.

### Grid levels (opt-in) — 2026-12-05, STE-3757

```ts
const world = await World.create({ device, maxBodies, gridLevels: 'median' });
// on the solver: new GpuSolver3D(device, ref, { gridLevels: 'median' }); 3D only. Default 'largest'.
```

Source: `main` at `6631fce` plus the `ste-3757-grid-levels` branch. The 3D broadphase sorts bodies by radius when a
radius or a mass changes (`uploadStatics`, [`radii.ts`](../src/avbd3d/gpu/radii.ts)):

- **Large bodies.** Bodies above 2 × the median radius are tested against every body, up to the 64 largest
  (`LARGE_FACTOR`, `MAX_LARGE`). Fixed bodies and particles count in that median and among the 64: a ground counts.
  With more than 64 above it, the largest left is small and sizes the grid's cells (2 × its radius).
- **Two levels.** The grid has a fine level with smaller cells for the bodies up to a radius bound; the rest of the
  small bodies are in the cells above, and each body probes its own level and the coarser one. By default
  (`'largest'`) the bound is 2 × the moving bodies' own largest small radius, so with more than 64 large movers the
  largest left sets it too and there is one level. A building whose 72 slabs are left among 1,836 pieces puts every
  piece in 5.66 m cells (about 30 bodies a cell).
- **`'median'`.** The bound is 2 × the median radius of the bodies with mass (`fineLevel` in `radii.ts`), so the
  pieces get a fine level (1.34 m cells) and only the slabs stay in the coarse one. The large-body list and the coarse
  cells are the default's. Particles count in that median too: many particles with a few rigid bodies put the
  particles alone in the fine level. Fixed bodies do not.
- **When it does nothing.** No useful split means the default's levels exactly: when the largest radius up to the
  bound is not under half the largest small radius (one size; a few small bodies among many large ones).
- **What changes.** Three host-written words of the params (`fineGrid.xyz`: the fine cell, its radius bound, whether
  a moving body is in the coarse level), which the broadphase already reads each step. No module, binding, buffer,
  pass or dispatch changes; absent or `'largest'`, every write is the default's (`tests/grid-levels.test.ts`, on a
  recording device). Re-picked whenever a radius or a mass changes (bodies added, removed, resized, fixed or freed),
  not when a joint breaks or a body sleeps.
- **The same pairs.** Every pair of the default is found, so contacts and bodies are too: equal to the bit at every
  step for 300 steps on the collapse building standing, a 2,000-box pile, a mixed-size pour and the compounds pour,
  though the pair buffers are written in another order (`scripts/grid-levels.ts`; `tests-gpu/grid-levels-median.gpu.test.ts`
  for 120 steps of a smaller pour).
- **Measured** on the M4 Max only, at load 23-34 in two runs (`scripts/step-fixed-cost.ts grid`, interleaved, ratios; the same in both): the
  collapse's collision GPU time 0.50× the default's and its step 0.82×; the three box piles 1.00× (no split). On an
  M1 Pro (three-destruction's run of `scripts/step-fixed-cost.ts` at `43791e3`, their committed collapse, one run, load
  4.1-5.0; [FINDINGS](FINDINGS.md) 2026-12-05): collision 0.55×, the step 0.85× pipelined. Not measured on the M1 or
  GTX 1080. Opt-in.

### Gyroscopic midpoint (opt-in) — 2026-12-04, STE-3696 follow-on

```ts
const world = await World.create({ device, maxBodies, bodyFrameInertia: true, exactSpin: true, gyroscopicMidpoint: true });
// on the solver: new GpuSolver3D(device, ref, { bodyFrameInertia: true, exactSpin: true, gyroscopicMidpoint: true });
// in the reference: solver.bodyFrameInertia = solver.exactSpin = solver.gyroscopicMidpoint = true
```

Source: `main` at `e427901` plus the `ste-3696-gyro-damping` branch. With body-frame inertia the inertial target and
the warm start turn by an angular velocity predicted with the gyroscopic term. By default that is one Newton step of
implicit Euler on the body-frame Euler equations, `I ω' + h ω' × I ω' = I ω`. Implicit Euler loses energy and `|L|`
on every spin off a principal axis, at any Newton count: solved to convergence (8 steps) it loses the same to 4 digits.
With the option the step is the implicit midpoint rule, `I (ω' − ω) + h m × I m = 0` with `m = (ω + ω') / 2`. Three
Newton steps from `ω` keep `|L|` and the energy, which are both quadratic in `ω` and so conserved by the rule.

- **What changes.** The one call in `warmStartBodies` and the predictor it calls
  ([`wgsl-gyroscopic-midpoint.ts`](../src/avbd3d/gpu/wgsl-gyroscopic-midpoint.ts), applied right after the body-frame
  inertia rewrite; reference `gyroscopicMidpoint()` in `ref/solver.ts`, operation for operation). The safeguards are
  those of the implicit step:
  - equal moments, a fixed body, a singular Jacobian or a non-finite result give `ω` back;
  - a result that would grow `|I ω|` is scaled back to it.

  The primal, the velocity update, contacts and joints are untouched. No buffer, binding, layout or dispatch changes.
  Absent or false, a World or solver logs exactly what it did (`tests/gyroscopic-midpoint.test.ts`). Equal moments
  are bit-identical on and off.
- **Refusals.** It needs `bodyFrameInertia`, since the gyroscopic term is part of it; without it, it is refused. It is
  also refused with a custom solve module.
- **Newton steps: three.** Three steps converge to 1e-5 up to 2 rad a step (120 rad/s at 60 Hz). Two are enough up to
  about 1 rad a step but gain energy past it (a plank at 120 rad/s, 60 Hz: ×4.8 in 10 s). One already keeps an
  axisymmetric body exactly.
- **With `exactSpin`.** Needed to keep the invariants. A free body's body-frame `ω` is carried from step to step only
  through the velocity read-back, and the default read-back loses `(ωh)²/8` a step ([Exact
  spin](#exact-spin-opt-in--2026-12-04-ste-3698)). Without `exactSpin` the midpoint rule still damps a free spin, but
  less than implicit Euler: 0.85 of `|L|` after 10 s against 0.78 (1 × 2 × 3 box, 3 rad/s, 60 Hz).
- **Not conserved exactly: the world direction of `L`.** The rotation update is a first-order splitting, so `L`'s
  world direction drifts slowly as before: 0.1° to 4.2° in 10 s (f64, the cases below and a 1 × 1 × 3 and a 1 × 3 × 3 box), against 0.1° to 4.6° for implicit
  Euler.

Measured on the M4 Max only (Dawn, Node; `tests/gyroscopic-midpoint.test.ts`,
`tests-gpu/gyroscopic-midpoint.gpu.test.ts`). Free boxes of density 1 spinning along (1, 2, 3) in the body frame, no
gravity, with `exactSpin`. The table gives `|L|` and energy after 10 s:

| Case | Midpoint, reference (f64) | Midpoint, GPU (f32) | Implicit Euler (default), GPU |
|---|---|---|---|
| 1 × 2 × 3, 3 rad/s, 60 Hz | 1.00000 / 1.00000 | 0.99995 / 0.99992 | 0.89823 / 0.85605 |
| 1 × 2 × 3, 10 rad/s, 60 Hz | 1.00000 / 1.00000 | 0.99998 / 0.99997 | 0.56468 / 0.49717 |
| plank 0.2 × 0.5 × 1, 3 rad/s, 60 Hz | 1.00000 / 1.00000 | 1.00003 / 1.00003 | 0.78249 / 0.71241 |
| plank, 10 rad/s, 60 Hz | 1.00000 / 1.00000 | 0.99999 / 0.99996 | 0.35230 / 0.35147 |
| 1 × 2 × 3, 3 rad/s, 120 Hz | 1.00000 / 1.00000 | 1.00003 / 1.00005 | 0.94623 / 0.92185 |
| plank, 10 rad/s, 120 Hz | 1.00000 / 1.00000 | 1.00001 / 0.99998 | 0.39790 / 0.37772 |

**T-handle.** A 0.1 × 0.6 × 0.1 handle with a 0.6 × 0.1 × 0.1 crossbar at its end, spun at 10 rad/s about its
intermediate axis, with 0.5 rad/s about the next axis, for 20 s. RK4 gives a first flip at 0.650 s and a period of
2.598 s.
- **Midpoint:** first flip 0.650 s, period 2.600 s at 60 Hz and 2.595 s at 120 Hz, the same 15 sign changes. As a
  World compound at 60 Hz: 0.650 s and 2.600 s.
- **Implicit Euler** keeps the period (2.595 s), but its spin decays from 10 to 3.4 rad/s by the last cycle.
- **With 0.05 rad/s about the next axis**, 5.7e-6 from the separatrix: the f64 reference matches RK4 to 0.07 %, but on
  the GPU f32 drift (3e-5) decides the period: −2.3 % at 60 Hz, +11 % at 120 Hz.

Seeded single steps against the reference, with `exactSpin` on and off: ≤ 4.9e-6; the implicit-Euler module from the
same seeds is up to 7.9e-3 away. Cost: two more Newton steps once per body per step, in `warmStartBodies`. Measured
interleaved while another session's process shared the GPU: Brick ring 110k (110,440 boxes with unequal moments)
8.753 → 8.662 ms a step (GPU 8.585 → 8.520), no measurable difference; Jointed drop 6k within run-to-run noise (±4 %).
Not measured on the M1, M1 Pro or GTX 1080. Stays opt-in.

### Position precision — 2026-12-04, STE-3701

```ts
const world = await World.create({ device, maxBodies, positionPrecision: 'compensated' }); // always
World.create({ device, maxBodies, maxParticles });                    // f32 until the first bending element, then compensated
World.create({ device, maxBodies, maxParticles, positionPrecision: 'f32' }); // plain f32, bending or not
// on the solver: new GpuSolver3D(device, ref, { positionPrecision }), the same three choices
```

**Defaults.** Since the `ste-3701-bending-precision` branch (2026-12-04, lead decision), a World or solver that
holds bending or aero elements uses `'compensated'` unless `'f32'` is given. That is a World's first
`addCloth({ bending })`, `addBending` or aero element (aero compiles the bending variant), or a reference with
`QuadraticBending` or `Aero` at construction. Bending at 1 m from the origin otherwise
stops 16% short, and clothes on a character sit at 1 to 2 m. The switch happens in the recompile that
bending already does (`enableBending`), between steps, at no further cost: the fields that hold the low part still
hold the plain solver's inertial target there, which the variant reads as zero. Every other World (rigid bodies,
distance elements, strain limits, self-collision without bending) stays plain f32 and compiles exactly what it did.

**When to turn it on in other Worlds** (M4 Max measurements; FINDINGS "f32 position precision away from the
origin" and its 2026-12-04 follow-up):

- **Soft bodies and cloth without bending** (distance elements, strain limits): beyond about 5 m from the
  origin. A hanging sheet sags 7% wrong at 10 m and 13% at 100 m in plain f32.
- **Rigid bodies resting or moving at walking speed or faster:** not needed within about 1 km. A resting stack's
  jitter in plain f32 grows from 0.02 mm/s at the origin to 0.22 mm/s at 1 km (peak 3.7 mm/s), and its boxes
  wander 0.1 mm. That is invisible, and piles sleep and stay asleep as at the origin.
- **Slow rigid motion far out:** a body whose motion per step is under half an ulp stops dead in plain f32,
  because its velocity is recomputed from a position that did not change. At 60 Hz that is anything slower than
  0.03 mm/s at 10 m, 0.23 mm/s at 100 m and 1.8 mm/s at 1 km: a slow creep, a gently turning platform, a
  settling pile's last motion. Turn it on if such motion matters beyond about 100 m.
- **Jointed chains and long pendulums far out:** beyond about 100 m. In plain f32 a 12-link chain's end ends
  143 mm (100 m) and 1.4 m (1 km) away from its path at the origin after 4 s, and a pendulum loses 4.7%
  more amplitude over 20 s at 1 km.

It costs 7% to 10% of a step on the M4 Max (not measured on the M1 or GTX 1080).

Source: `main` at `e3e305c` plus the `f32-origin-precision` branch. Positions on the GPU are one f32 per
axis, which resolves `ulp(x)`: 1.2e-7 m at 1 m, 7.6e-6 m at 100 m, 6.1e-5 m at 1 km. The primal moves a
body by `pos − dx` each iteration, and a `dx` under half an ulp is rounded away. A system that converges
slowly near rest (a stiff bending strip moves micrometres a step) therefore stops short of equilibrium
away from the origin: the cloth worker's cantilever strip droops 0.657 mm at height 0, 16% less at 1 m,
and not at all at 10 m. Rigid scenes degrade more gently (a resting stack jitters 6× more at 100 m; a slow
pendulum loses 4.7% more amplitude over 20 s at 1 km). Measured cases and the mechanism: docs/FINDINGS.md
"f32 position precision away from the origin".

With `'compensated'` each dynamic body's position is `pos + lo`: `pos` (hi) is what every other stage
reads, as before, and lo is the part below its ulp, so no update is lost and the next step starts where
this one ended. Inside the solve:

- **Updates** go into lo, and whole ulps move to hi (`transferLo`: `q = round(lo / u)·u` with `u` the
  power-of-two ulp of hi read from its exponent bits; exact without relying on cancellation, which Dawn's
  Metal backend reassociates away).
- **Inertia and velocity** are formed from `hi − x⁻` (exact for nearby values) plus the small parts:
  `x − x̃ = (hi − hi⁻) + lo − (x̃ − hi⁻)`, `v = ((hi − hi⁻) + (lo − lo⁻)) / h`.
- **Constraints** are evaluated at hi + lo: a joint's or distance element's separation as
  `(hi_a − hi_b) + lever arms + (lo_a − lo_b)` instead of the difference of two absolute anchors (each
  rounded to ulp(x), 61 µm at 1 km); a contact's displacement since `x⁻` with lo's change; bending's
  edge vectors with lo's differences. With hi alone in the constraints and hi + lo in the inertia, a resting
  stack far out jittered more than by default (measured), so both read the same position.
- **Compiler barrier.** Every hi difference passes through `opaque3` (a `select` on a uniform) before lo
  is added. Without it the compiler regrouped `(hi_a − hi_b) + (lo_a − lo_b)` and lo was rounded away
  again: the cantilever at 1 km settled 4.9% off its droop at the origin, against 0.01% with it.

Storage: no new buffer, binding or record field. The primal entry points stay at eight storage buffers,
and every `.w` of the body record is taken, so the option uses fields the default leaves idle during the
iterations. `inertialPos.xyz` holds lo, at all times (its `.w`, the collision step stamp, is kept);
`vel.xyz` holds `x̃ − x⁻` during the step; `angVel.xyz` holds lo at the step's start. `updateVelocities`
restores `vel` and `angVel` as the default does, so readbacks, sleeping and collision see what they did.
Only dynamic bodies take it; fixed, kinematic and sleeping bodies keep lo = 0. A pose write puts `x` into
`inertialPos` (`body-reset.ts`). A value larger than two ulps of hi is not a lo any transfer could leave, so it is read as 0, and the
write paths need no change.

**What each consumer sees** with compensated positions:

- **`body.position`** (after `world.read()`) is the full position, hi + lo summed in f64, by the shader's rule
  (a dynamic body, each component within two ulps of hi). Body records are read back whole, so this costs
  nothing more. A body drifting at 1 mm/s 1 km out reads 1,000.000 µm of travel after 1 s; in plain f32 it
  reads 0, because it never moved (`tests-gpu/position-precision.gpu.test.ts`).
- **`particleSet.positions`** (and `ClothMesh`'s readback) stays a `Float32Array` of hi: the type cannot hold
  more, so particles read back on the f32 grid, as before (1.2e-7 m at 1 m, 61 µm at 1 km). Carrying the low
  part would need a new f64 accessor; nothing here needs one.
- **Rayleigh damping** (`damping` on distance and bending elements) reads a particle's displacement over the step
  as hi's change plus lo's (since the `ste-3700-resting-gap` branch, 2026-12-04; it read hi's alone before, and a
  damped sheet 4 km out dissipated 40% less than at the origin). A damped sheet 4 km out now loses what it loses at
  the origin to 0.05% (`tests-gpu/position-precision.gpu.test.ts`). Its tests at 1 m are unchanged to 1e-7 J.
- **`querySnapshot()` and ray and shape queries** run on the GPU against hi. Their hits are f32 results, as
  before.
- **Rendering** (`BodyMesh`, `ParticleMesh`, `ClothMesh`, `TetMesh`) reads hi from the GPU buffer in the vertex shader and
  needs nothing. Leaving out lo moves a vertex by at most half an ulp, and the vertex path already works in
  f32 world space at one ulp. A 0.1 mm wrinkle blurs past about 800 m, and a body seen from 2 m (a 2 mm
  pixel at 1080p, 60°) jitters by a pixel past about 17 km. Past those distances the fix is camera-relative
  rendering (positions sent relative to the camera), not this option.

Composition: the rewrite (`src/avbd3d/gpu/wgsl-position-precision.ts`, named lines, failing loudly if one
moved) applies to every built-in solve module the solver compiles (hinge, swing-twist, native-sensor,
tuned, body-frame-inertia, bending and direct variants) and to the particle primal (strain-limit and
bending rows included). Not with a custom solve module (`shaders.solve`: refused). Without bending and
the option, every module, buffer, write and dispatch is the plain one (`tests/position-precision-variant.test.ts`; the
fingerprints stay pinned in `tests/body-frame-inertia-variant.test.ts`).

`'displacement'` keeps lo within a step only and rounds it into hi at the step's end. It is kept for
comparison and settles worse far out (FINDINGS). Cost on the M4 Max: 7% to 10% a step on rigid scenes (Brick
ring 9k 1.49 → 1.64 ms, Box columns 100k 2.96 → 3.17 ms; the solve phase 0.20 to 0.26 ms more), with the same
dispatches. On bending sheets it is more: 20% to 25% of the solve phase, which is +17% to +30% of a step at 40k
particles and lost in dispatch overhead at 2.5k and 10k (FINDINGS "Bending Worlds default to compensated
positions"). Not measured on the M1 or GTX 1080.

### Update guard (on by default) — 2026-12-04, STE-3702

```ts
const world = await World.create({ device, maxBodies }); // the guard is on
// the shader text of before: World.create({ ..., stability: { updateGuard: false } })
// on the solver: new GpuSolver3D(device, ref, { stability: { updateGuard: false } })
```

On by default since 2026-12-04 (lead-authorised, STE-3702; source branch `ste-3702-default-guard-hull-vertices`
from `main` at `98fca7d` plus `ste-3703-guard-warm-start-and-particles`): `layout.ts` `BODY_UPDATE_GUARD` is true,
so `stability` absent or `{}` is `{ updateGuard: true }`. It was opt-in until then; what follows describes the
guard itself.

Source: `main` at `2e6641e` plus the `ste-3702-light-bodies-and-friction-1-nonfinite` branch; measured on an M4 Max (Dawn/Metal) only.
GPU buffers must never hold a non-finite value, but a launched light body could put one there. In a pour of 0.1 m
tetrahedra (1.7e-4 kg) at dt 1/120 a body ran away by kilometres an iteration; once its rotation update passed
about 1e19 rad, `qadd`'s `normalize` overflowed to the quaternion (0, 0, 0, 0), the next iteration's
`normalize(0)` was NaN, and the contacts' dual carried NaN to every body it touched the next step (FINDINGS
2026-12-04 "Non-finite positions").

With `updateGuard`, `finishBody` writes the update as before, reads the stored pose back, and puts the body back to
its previous iterate when the move is not finite, is larger than `MAX_ITERATION_MOVE` (1 km) on an axis, or the
rotation is not unit. The test reads the float bits, because the compiler may assume floats are finite. It follows
the writes, so the update's arithmetic compiles as before: a guarded World whose guard never fires runs the
default's trajectory bit for bit (the scale showcase, hashed every 30 steps). A form that tested before writing did
not: Metal compiled the solve differently, and two chaotic GPU tests changed outcome. With position precision the
update goes partly into `inertialPos`, so there the guard tests before writing.

The step's prediction and the particle primal (2026-12-04, STE-3703; `main` at `425286c` plus
`ste-3703-guard-warm-start-and-particles`). `warmStartBodies` reads its writes back too: when the predicted move or
turn (the inertial target, or the warm-started pose) is not sane by the same test, the body starts the step where
it ended the last, with that pose as its target, so its velocity is then the solve's. A box set moving at 1e30 m/s
stays where it was instead of running to 1e30 m. `finishParticle` puts a particle back as `finishBody` does: a chain
whose heavy end's m/dt² overflows f32 stays finite instead of going NaN in one step. Both take the guard's
position-precision form (tested before writing) in compensated or displacement Worlds. A pinned cloth where the guard
never fires runs the default's trajectory bit for bit; with position precision (aero or bending Worlds) no guard form
is bit-identical (an aero cloth in wind: 3.2e-4 m after 2 s, from `finishBody`'s precision form alone). Nothing is
counted. No counter fits: the solve module binds `counters`
read-only, and a new binding would take the primal past eight storage buffers. Not with a custom solve module
(refused); absent with one, nothing applies. With `updateGuard: false`, every module is the one of before
(`tests/stability-variant.test.ts`); behaviour is in `tests-gpu/update-guard.gpu.test.ts`.

Making it the default changed the text of every default solve and particle module. The CPU tests that pin module
text keep their old values for the opt-out (`{ stability: { updateGuard: false }, hullVertexContacts: false }`,
asserted to reproduce them exactly) and pin the default's beside them, dated; no GPU test's outcome changed
(FINDINGS 2026-12-04 "Update guard and hull vertex contacts on by default").

### Trust region and contact penalty cap (opt-in) — 2026-12-04, STE-3702

```ts
const world = await World.create({ device, maxBodies, stability: { trustRegion: { rotation: 0.25, translation: 0.25 } } });
// with the guard: stability: { updateGuard: true, trustRegion: { rotation: 0.25, translation: 0.25 } }
// in the CPU reference: solver.trustRegion = { rotation: 0.25, translation: 0.25 }; solver.contactPenaltyMass = 10
```

Source: `main` at `2e6641e` plus the `ste-3702-light-bodies-and-friction-1-nonfinite` and `-2-launch` branches;
measured on an M4 Max (Dawn/Metal) only. Light, sharp bodies (a 0.1 m tetrahedron, 1.7e-4 kg) squeezed in a crowd are
launched at up to 1e7 m/s: their contacts' linearisation fails while they turn through radians in one iteration, and
the dual keeps stiffening the rows (FINDINGS 2026-12-04 "Light-body launch").

- `trustRegion: { rotation, translation }` scales each body's update in one solver iteration down so that it turns
  the body at most `rotation` rad and moves it at most `translation` times its bounding radius, the turn and the move
  each by its own factor (`main` at `158607f` plus `ste-3702-light-bodies-and-friction-4-depenetration`, 2026-12-04:
  one shared factor let a friction spin throttle a depenetration, and a sphere went through a mesh wall in
  `static-mesh` case 4; FINDINGS "A ball through a mesh wall"). In the WC-6 pour of 4,096 bodies through World at 0.25 / 0.25 no body exceeded 44 m/s (default: 1e4-1e7), and
  tetrahedra lost fell from 123-177 to 0-1 at dt 1/60. `finishBody` writes the update as before and reads it back, so a
  World it never binds in runs the default's trajectory bit for bit (the scale showcase, hashed); with position
  precision it scales the update before writing. Corrections larger than the bound take more iterations: joints that
  start far apart and hard impacts converge more slowly. Not in the particle primal.
- `contactPenaltyMass: κ` caps every contact row's penalty at κ m / dt², m the lighter dynamic body's mass. Measured
  and not recommended: it does not stop the launches (FINDINGS).
- Both are also opt-in fields of the CPU reference's `Solver` (`trustRegion`, `contactPenaltyMass`; null, the demo's
  code, by default: `tests/launch-ref.test.ts`). The GPU's trust region uses the bounding radius `moment.w`, the
  reference `Rigid.radius`.

Absent, every module is the default's (`tests/stability-variant.test.ts`); behaviour is in
`tests-gpu/launch.gpu.test.ts` (including case 4's mesh-room pour with the guard: none lost). Not with a custom solve
module (refused).

With `positionPrecision: 'compensated'` or `'displacement'` (and in a World whose first bending or aero element turns
compensated on, which recompiles the solve module with both: merged with `main` at `ec132e5`, 2026-12-04) the guard and
the trust region test and scale the update before it is written. That form is not bit-identical to the precision
variant alone even where it never acts: a 256-box pile at 1e4 m differs by at most 4.0e-9 m over 300 steps with a
guard and a trust region of 1e30, where f32 positions are bit-identical. With 0.25 / 0.25 a pour of 1,024 tetrahedra
with compensated positions loses none (fastest 9.0 m/s), and a bending World stays finite
(`tests-gpu/stability-precision.gpu.test.ts`; the modules: `tests/position-precision-variant.test.ts`). As a default, the trust region would
re-record the 28 CPU module-text pins the guard would, and change four GPU tests that compare one seeded step with the
reference or a custom module in scenes it binds in; the showcase's chaotic ball bound passes 5 of 10 perturbed runs
with it against 0 of 10 without (FINDINGS lists both). `scripts/chaotic-bounds.ts` measures such bounds' pass rates.
`tests-gpu/chaotic-counts.gpu.test.ts` bounds counts over ten gravity-perturbed runs of the showcase, in addition to
its single-trajectory test; the ragdoll stairs' counts are in the script only (a gate's budget; both scenes in
`tests-gpu/chaotic-counts.ts`, 2026-12-04).

### Deep contacts (opt-in) — 2026-12-04, STE-3739

```ts
const world = await World.create({ device, maxBodies, deepContacts: { alpha: 0.9, depth: 0.05, speed: 1 } });
// in the CPU reference (box contacts): solver.deepAlpha = 0.9; solver.deepDepth = 0.05; solver.depenetrationSpeed = 1
```

Source: `main` at `619cd06` plus the `ste-3739-deep-pushout` branch:
[`wgsl-deep-contacts.ts`](../src/avbd3d/gpu/wgsl-deep-contacts.ts) (`checkDeepContacts`, `deepContactsWGSL`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts) and [`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts) (where the solve
and particle modules are assembled), [`world.ts`](../src/lib/world.ts) (`WorldOptions.deepContacts`). Measured on an M4
Max only ([FINDINGS](FINDINGS.md) 2026-12-04 "A deep contact recovers 1% a step").

- **Why.** A contact's normal row asks each step for (1 − α) of its step-start depth past the contact margin (Eq. 18,
  the Taylor term C0 (1 − α)). At the default α 0.99 a body found 0.2 m deep comes back out at 1% of what is left a
  step: 1.9 mm at first, two thirds of it in 100 steps (1.7 s at 60 Hz). That holds to the factor (0.9900 a step) on
  a heightfield, a static mesh and a fixed box, for boxes, capsules and compounds, at 10 and 30 iterations, at any
  depth: no penalty ramp, depth clamp or per-body sharing slows it.
- **What it does.** `alpha` in [0, 1]: the depth past `depth` (m past the margin; default 0.01, the reference's) is
  corrected at (1 − alpha) a step; the first `depth` keeps the step's α, so a contact within `depth` is solved as
  without the option. `speed` (m/s): the correction a normal row asks for in a step is at most `speed · dt`. Either or
  both; with neither (or only `depth`) the option changes nothing and is dropped. The formula is the reference's
  `Solver.deepAlpha`, `deepDepth` and `depenetrationSpeed` (STE-3702), which apply there to box contacts only; on the
  GPU every contact solved through `evalContact` takes it: bodies, compound parts, meshes, heightfields, SDF contacts,
  and particles against bodies. A speculative contact (a gap) is never changed.
- **Data flow.** One rewrite of `evalContact` (shared by the primal, the dual and the particle primal), applied to
  every solve module the solver makes (the hinge, swing-twist, native-sensor and direct variants too) and to the
  particle primal; constants in the module text (`DEEP_DEPTH`, `DEEP_ALPHA`, `DEPENETRATION_SPEED`), so changing them
  means a new World. Refused with a custom solve module.
- **Checked.** Absent, every module is the default's (`tests/deep-contacts-variant.test.ts`). One seeded step agrees with
  the reference's opt-in within 5e-8 (`tests-gpu/deep-contacts.gpu.test.ts`); through World a box, a capsule and a
  chair found 0.2 m into a heightfield, a mesh and a box correct 14.5 mm in the first step (the formula; the default
  1.9 mm), a box 0.4 m in leaves at the cap, and one 4 cm in moves as without it.
- **Effect** with `{ alpha: 0.9, depth: 0.05, speed: 1 }`: the compounds page's pour loses 0 of 2,000 and 0 of
  10,000, with or without CCD (default: 0, 2, and 1 with CCD); measured, not a default (see FINDINGS).
- **Where it does not act, bit for bit the default** (2026-12-04, branch `ste-3739-evidence` from `main` at `1300009`;
  [FINDINGS](FINDINGS.md) "`deepContacts` as a default"). The row keeps the default's `c0 * keep + dot(...)`. `c0` is
  `k.c0x` passed through a `min` (the depth past `depth`) and a `max` (the cap), with no branch: `c0 · keep` is
  `−depth·keep + (k.c0x + depth)(1 − alpha)` past `depth` and at least `−speed·dt`. Any branch or select over the
  row's term moved every contact's round-off on Metal, even where nothing was changed: the released chair pile ended
  at 0.0107 J against 2.1e-4 J with `{ speed: 1000 }`. Now that pile and the 4 cm control are bit for bit the
  default's (`tests-gpu/deep-contacts.gpu.test.ts`). The row divides by `1 − α`, so a step with `deepContacts` needs
  α at most 0.999 (a RangeError otherwise, as with `particleCcd`).
- **`depth` below the interlock stores force between opposed manifolds.** Two dynamic bodies interlocked by two
  manifolds of one pair with opposed normals cannot meet either row, so λ grows with the correction asked. In
  `compound-mesh`'s box pour with `{ 0.9, 0.05, 1 }`, chair 53 and dumbbell 253 interlock 65 mm deep: asked 2.0 mm
  a step (the default 0.65), λ reaches 128 kN by step 358 (the default 27 kN by step 360). Then the pair lets go: the
  chair leaves at 114 rad/s and 6.3 m/s. With `depth: 0.1` the interlock is inside `depth` and the pour's fastest
  body is 0.04 m/s. A lower `speed` does not help: `{ 0.9, 0.05, 0.5 }` still launches at 5.4 m/s, because 2 mm a step
  is under its 8.3 mm cap.

### Static friction floor (opt-in) — 2026-12-31, STE-4407

Use this for a resting load that should resist a steady push or ride a moving support.

```ts
const world = await World.create({ device, maxBodies, staticFrictionFloor: true });
```

`WorldOptions` and `GpuSolverOptions` accept the same construction-time boolean, off by default.
The option implies `releaseSlidingAnchors`, even if explicitly set to false. The solver reports both effective flags.
A custom contacts shader is incompatible. The CPU reference, SDF bridge and vertex–triangle solver are unchanged.

- At warm start the previous contact must have stuck, carried compression and used less than 99% of its friction
  limit. The bound on relative speed, `|vA − vB| + |ωA| rA + |ωB| rB`, must be below `REST_SPEED` (0.1 m/s).
  Subtracting the shared translation lets a moving platform grip its load. The angular terms exclude fast turns.
- Each qualifying tangent starts at least a quarter as stiff as the normal mass floor (the lighter dynamic mass
  divided by the squared step duration, clamped to the usual penalty range). Fresh and sliding rows keep their
  usual warm start. Existing penalties can decay as usual. With `massPenalty` off there is no extra stiffness.
- This changes how soon the friction force builds. The material coefficient, its combine rule and the Coulomb
  limit stay the same. At the limit a sliding contact releases its old anchors so the load can stop where it slid.
  The separate `sharedFrictionPenalty` changes how the two rows grow during the solve.
- For articulated loads, `joints: { alignHinges: true }` can be selected independently. See
  [the push and stair measurements](FINDINGS.md#static-friction-floor) before using this across a scene.

Source on 2026-12-31, `051d3fd0` plus STE-4407.
[World](../src/lib/world.ts) passes the option through [GpuSolver3D](../src/avbd3d/gpu/solver.ts)
to [CollisionStage3D](../src/avbd3d/gpu/collision-stage.ts).
[The shader variant](../src/avbd3d/gpu/wgsl-static-friction.ts) uses the existing contact state, with no new
buffers, bindings or dispatch. See the [module tests](../tests/static-friction-variant.test.ts) and
[GPU tests](../tests-gpu/static-friction.gpu.test.ts).

### Shared friction penalty (opt-in) — 2026-12-29, STE-3787

```ts
const world = await World.create({ device, maxBodies, sharedFrictionPenalty: true });
// on the solver: new GpuSolver3D(device, ref, { sharedFrictionPenalty: true }); fixed at construction
```

Source: `main` at `93d81ea6` plus the `ste-3787-shared-friction-stiffness` branch:
[`wgsl-shared-friction.ts`](../src/avbd3d/gpu/wgsl-shared-friction.ts), wired as the friction penalty cap below is;
tests [`shared-friction.gpu.test.ts`](../tests-gpu/shared-friction.gpu.test.ts) and
[`shared-friction-variant.test.ts`](../tests/shared-friction-variant.test.ts). Measured on an M4 Max under headless Dawn
only ([FINDINGS](FINDINGS.md) 2026-12-29 "A fast box curves off its line"); no cost claimed.

- **What.** The contact dual ramps a contact's two tangential penalties together, by β times the length of the slip,
  instead of each by its own part of it. Friction then pulls straight against the motion at every heading.
- **Measured.** A box at 50 m/s, 17° off its contact's axes, ends 0.00° off its line instead of 8.64°, and runs 84.5 m
  (Coulomb 84.9 m, default 86.9 m). At 3 m/s and 22.5° it ends 0.00° off instead of 5.55°.
- **Limits.** It does not shorten a slow slide: at 3 m/s the box still runs 1.35 m at every heading, against Coulomb's
  0.92 m (`massPenalty`, FINDINGS 2026-12-04 "Friction anisotropy"). Vertex-triangle contacts are not covered. GPU only: the reference ramps per
  row. The settling suites were not run with it on, so it is not proposed as a default.
- **Data flow.** `WorldOptions` → `GpuSolverOptions` → the solve module text (all three places a solve module is
  assembled) → `SolveStage3D`. No buffer, binding, pipeline or pass added.

### Friction penalty cap (opt-in) — 2026-12-06, STE-3763

```ts
const world = await World.create({ device, maxBodies, frictionPenaltyCap: true });
// on the solver: new GpuSolver3D(device, ref, { frictionPenaltyCap: true }); fixed at construction
```

Source: `main` at `9272d6b` plus the `ste-3763-reset-throws` branch:
[`wgsl-friction-reset.ts`](../src/avbd3d/gpu/wgsl-friction-reset.ts) (`frictionPenaltyResetWGSL(code, on, cap)`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts), [`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts),
[`world.ts`](../src/lib/world.ts) (`WorldOptions.frictionPenaltyCap`); tests
[`friction-cap.gpu.test.ts`](../tests-gpu/friction-cap.gpu.test.ts) and
[`friction-cap-variant.test.ts`](../tests/friction-cap-variant.test.ts). Measured on an M4 Max under headless Dawn only
([FINDINGS](FINDINGS.md) 2026-12-06 "Why `frictionPenaltyReset` throws"); no cost claimed.

- **What.** In an iteration where the friction cone clamped a contact's force, the contact dual lowers the contact's
  two tangential penalties to μ × its normal penalty (never under `PENALTY_MIN`, never raised). It is the same branch
  of `dualManifold` that `frictionPenaltyReset` writes, with a gentler rule; the two cannot be on together.
- **Why not the reset.** The reset leaves a clamped row a constant force with no stiffness. A brick pinched under a
  ball carries 1,000 N of friction on 0.25 kg; with a few iterations its rows do not balance and it steps by metres.
  The cap keeps a squeezed row's stiffness in proportion to its load.
- **Measured.** A settled 2 m/s slide stops at 0.962× Coulomb's distance (1.254× by default); the rider's gap is
  3.6 mm (86 mm by default); on slopes it gives the default's figures. Brick Walls 27k and Brick Ring 110k lose no
  body in 5 of 5 runs, where `frictionPenaltyReset` loses bodies in 5 of 5.
- **Limits.** GPU only, no reference counterpart. After a push up a 20° slope the box slides back 222 mm (112 mm by
  default, 78 mm with the reset). Default off; off, every shader is the default's byte for byte.
- **Data flow.** `WorldOptions` → `GpuSolverOptions` → the solve module text (all three places a solve module is
  assembled) → `SolveStage3D`. No buffer, binding, pipeline or pass added.

### Friction penalty reset (opt-in) — 2026-12-05, STE-3763

```ts
const world = await World.create({ device, maxBodies, frictionPenaltyReset: true });
// on the solver: new GpuSolver3D(device, ref, { frictionPenaltyReset: true }); fixed at construction
```

Source: `main` at `5bf4740` plus the `ste-3763-friction-reset` branch:
[`wgsl-friction-reset.ts`](../src/avbd3d/gpu/wgsl-friction-reset.ts) (`frictionPenaltyResetWGSL`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts) and [`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts) (where the solve
modules are assembled), [`world.ts`](../src/lib/world.ts) (`WorldOptions.frictionPenaltyReset`). Measured on an M4 Max
only ([FINDINGS](FINDINGS.md) 2026-12-05 "`frictionPenaltyReset`"); no cost claimed.

- **Why.** A friction row's penalty ramps only while its force is inside the cone, and then decays by γ a step. A short
  in-cone spell with a large C (a push from a contact that kept its stick anchors, a platform's first step) leaves it
  far above the body's m/dt². The clamped row then keeps that stiffness for the whole slide. At 10 iterations a
  settled slide runs 1.25× Coulomb's distance and a rider on a moving platform gets μ_eff 0.235 of 0.5.
- **What changes.** In `dualManifold` only: a contact whose tangential force the cone clamps that iteration has both
  tangential penalties set to `PENALTY_MIN`. A row inside the cone keeps its ramp and stick bit. Rigid and particle
  manifold contacts are both covered. No buffer, binding, layout or pass changes. GPU only: the CPU reference has no
  counterpart, and parity with it is not established. Refused with custom solve shaders; `World.create` refuses a
  non-boolean.
- **Measured.** The settled slide is 0.954× Coulomb (1.254× without); the rider μ_eff 0.429 with no slip; fresh slides
  and the 30° incline unchanged; the agreement scenes, the reference cases, a card house and the cloth pile hold their
  bounds. A box slid up a 20° slope slides back about 0.1 m before it sticks, with the option and without it (STE-3764).
  At dt 1/30 a settled push is pulled back to its start at 10 iterations, as the 40-iteration default already does.
  Both are kept stick anchors; `releaseSlidingAnchors` removes them and composes with this option
  ([Release sliding anchors](#release-sliding-anchors-opt-in--2026-12-05-ste-3764)).
- **Limit, with `releaseSlidingAnchors`.** Logged, not bounded: a box at rest on a slope at 99.95% of μ moves more with
  both options than with this one alone, 9.29 against 6.95 mm over 300 steps at dt 1/60 and 10 iterations (5.81
  against 5.22 mm at dt 1/30 and 40). At 99% of μ the two agree (≤ 5.39 mm). Not explained.

### Step-start lever arms (opt-in) — 2026-12-05, STE-3762

```ts
const solver = new Solver();
solver.stepStartArms = true; // the CPU reference (slice 1)

const world = await World.create({ stepStartArms: true }); // the GPU (slice 2); GpuSolverOptions.stepStartArms too
```

Source: `main` at `dd2e68d` plus the `ste-3762-step-start-arms` branch:
[`solver.ts`](../src/avbd3d/ref/solver.ts) (`Solver.stepStartArms`) and
[`manifold.ts`](../src/avbd3d/ref/manifold.ts) (`Manifold.evaluate`). Measured on an M4 Max only.
[FINDINGS](FINDINGS.md) has the evidence: 2026-12-05 "A landing on an edge keeps too much energy" and "Lever arms at
the step start: the safety runs".

- **Why.** A contact row is the Taylor form C = C0 (1 − α) + J·Δx. Δx is measured from the step start, but the
  ported code takes a box contact's lever arms at the current rotation. A body that turns a large angle in one step
  therefore keeps too much energy as spin. A box landing on an edge at 8 m/s and 1/30 keeps 0.715 of its kinetic energy
  against the rigid no-bounce answer's 0.330, and the excess about halves as dt halves.
- **What it does.** `true` takes every manifold contact's lever arms at the step-start rotation (`initialAng`), in the
  row and in its stamped Jacobian. That is the path capsule and sphere contacts (`rolling`) already take. The stick
  anchors are kept as without it. Edge and corner landings then keep the no-bounce answer: within 0.005 at 160
  iterations, except two box corners landing late at 1/30, which are below the answer, unexplained.
  The safety runs:
  - **at rest** (a stack, a pile, the L): no worse than the default;
  - **a cube tipping over:** nearer the rigid pivot time than the default;
  - **sliding, spinning, tumbling:** as the default.
- **What it does not fix.**
  - At 10 iterations the reference still keeps extra energy. That comes from a new contact's penalty starting at
    `PENALTY_MIN`; the GPU's `massPenalty` starts it at m/dt² instead.
  - A corner that reaches the floor with no contact at its step start still goes deep. The L falling over at 30° and
    1/30 goes 0.064 m deep with the option, against 0.021 m without. Over 48 such falls it missed a 0.05 m bound 15
    times, against the default's 26.
- **Default path.** With the option off, `evaluate` takes `this.rolling || false`: the same values and the same code.
  The oracle3d fixtures pass unchanged (`tests/avbd3d-ref.test.ts`).
- **Checked.** `tests/step-start-arms-ref.test.ts` holds the option to answers worked out in the test, not read from a
  run:
  - the sticking or sliding impulse from K = (1/m) 1 − [r]× I_w⁻¹ [r]× for 48 landings;
  - a flat landing at 0;
  - the tipping time against the pivot ODE.

  `scripts/landing-probe.ts` and `scripts/arm-forms-probe.ts` use the option for their step-start runs, and print the
  same figures as their earlier script override.
- **On the GPU (slice 2, 2026-12-05).** Source: `main` at `5bf4740` plus the `ste-3762-gpu-step-start-arms` branch:
  [`wgsl-step-start-arms.ts`](../src/avbd3d/gpu/wgsl-step-start-arms.ts), `GpuSolverOptions.stepStartArms`
  ([`solver.ts`](../src/avbd3d/gpu/solver.ts)), `SolveStage3D` ([`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts))
  and `WorldOptions.stepStartArms` ([`world.ts`](../src/lib/world.ts)). Boolean, default false.
  - A text rewrite of `evalContact`'s lever arms in the solve and particle modules (and their native-sensor and
    direct variants), last in the chain: after `deepContactsWGSL`, and in the solve modules after
    `frictionPenaltyResetWGSL` (merged with `main` at `a6600de`; the two rewrites touch different functions). Every
    contact solved through `evalContact` takes
    the step-start rotation (`initialRot`): bodies, compound parts, meshes, heightfields, SDFs, and particles against
    bodies. Particle contacts have no reference counterpart for this option. Stick anchors are untouched. Rolling
    contacts (sphere, capsule, SDF-rolling) compute what they did. The rewrite throws unless it finds its text once.
  - Off (absent or false), the modules are the default's byte for byte. No storage binding is added (`bodies` is
    already bound). Refused with a custom solve module.
  - Not in the World's snapshot fingerprint: a snapshot restores into a World with either setting and continues with
    that World's setting.
  - Checked in [`step-start-arms.gpu.test.ts`](../tests-gpu/step-start-arms.gpu.test.ts) and
    [`compounds-page.gpu.test.ts`](../tests-gpu/compounds-page.gpu.test.ts); results in FINDINGS 2026-12-05
    "GPU `stepStartArms`".
  - **Limit.** With `stepStartArms`, GPU-against-reference contact force agreement in Static Friction at frame 300
    misses the agreement bound on two symmetric normal rows (1.04e-3 against 1e-3); poses stay within 1e-5 in all ten
    scenes; the default is at 0.57 there. The test logs that frame's λ instead of asserting it.

### Clashing-colour fallback (opt-in) — 2026-12-05, STE-3768

```ts
const world = await World.create({ device, maxBodies, clashFallback: 'serial' }); // default 'parallel' since 2026-12-06
// on the solver: new GpuSolver3D(device, ref, { clashFallback: 'serial' }); fixed at construction
// the playground: index.html?clashFallback=serial
```

**Ordered particle CCD (STE-3752, 2027-01-01, `57c454f9`, `da175518`).** When `particleCcd`
and `clashFallback: 'serial'` are both on, a late counter read cannot change the colour
cap or round count. During static data upload, [`reserveParticleColors`](../src/avbd3d/gpu/solver.ts)
uses the sorted no-collide list to count distinct moving distance neighbours across batches
in the self-collision ranges. Pins, duplicate links and extra exclusions do not add neighbours.
The largest such degree plus one colour and five spares can raise the cap up to `MAX_COLORS`.
The graph is still coloured each step. Any remaining clashes run in ordered chunks.
Parallel solves, serial solves without particle CCD and adaptive contact storage keep their
previous rules. See [the four-sheet measurements](FINDINGS.md#particle-replay).

**Default change, 2026-12-06 (STE-3768; source `main` at `f4fbcd9` plus the `ste-3768-parallel-default-flip` branch):
`'parallel'` is the default** of `GpuSolver3D`, `World.create` and the playground. It was `'serial'` from STE-2858
(2026-10-22) until then. The way back: pass `clashFallback: 'serial'`, or revert the one commit that made the change.
The lead's ruling on the measurement (FINDINGS 2026-12-06): nothing catastrophic in 12 of 13 shipped and reference
scenes over 1,800 steps and body-against-body depth no deeper than serial's; the flag pole page's growing swing is that
scene's own instability, which `'parallel'` lands on more often, so that page stays on `'serial'`.

What stays `'serial'` without being asked, because its contract is a run that repeats:

| Where | How | Test |
|---|---|---|
| The picture scenes (Starry Night, Mona Lisa Tower) | `createGpuSim3D` passes `'serial'` for a scene with its own `capacity`, unless the caller's solver options say otherwise; `tools/painting-preview.ts` states it | [`clash-fallback-default.test.ts`](../tests/clash-fallback-default.test.ts) |
| The harness backends (`avbd-gpu-3d`, `avbd-world-3d`) | [`backend.ts`](../src/harness/backend.ts) passes `'serial'` | the same |
| `tools/determinism.ts`, `tools/world-determinism.ts` | each passes `'serial'` | the same |
| The flag pole page | `PAGE_WORLD` in `examples/flag-pole-scene.ts` keeps `'serial'` at 240 Hz (STE-3771, 2026-12-12). The diagnostic `WORLD` stays at 120 Hz | the same |
| A custom solve module (`shaders.solve`) | the default stays `'serial'`, since `'parallel'` is refused with one | the same |

Not kept on `'serial'`, and why:
- **`World.save` / `restore`.** The setting is fixed at construction, so a restore cannot choose it. A snapshot now
  records the saved World's value (`header.world.clashFallback`; absent in a snapshot saved before 2026-12-06, which
  was `'serial'` unless asked otherwise). It is **not checked**: the rule of the other options fixed at construction
  and outside the fingerprint (`stepStartArms`, `stickByForce`), so a snapshot restores into a World with either
  setting and continues with that World's ([`clash-fallback-snapshot.gpu.test.ts`](../tests-gpu/clash-fallback-snapshot.gpu.test.ts)).
  The "bit-identical on the same device" resume of "Save and restore" now needs `clashFallback: 'serial'` on both
  Worlds for a guarantee across bucket sizes, or a run that leaves no body pending.
- **`rotatingCompaction`.** Its "a run is the same every time" says its priority depends on the step number alone; it
  adds no variation of its own. With `'parallel'` a run with pending bodies can still vary.
- **The scene spec, `describe()` and `World.load`** (lead's ruling, 2026-12-06). A spec records no solver setting (dt,
  iterations, tuning), and `clashFallback` is one, like `stepStartArms` and `stickByForce`: no key, no spec version.
  `World.load` takes the World's default exactly as `World.create` does, now `'parallel'`. For repeatable loading
  across all bucket sizes, use `clashFallback: 'serial'` or ensure that no body is left pending.

Source: `main` at `3ba2acc` plus the `ste-3768-clash-parallel` branch (2026-12-05):
[`wgsl-clash-parallel.ts`](../src/avbd3d/gpu/wgsl-clash-parallel.ts), `GpuSolverOptions.clashFallback`
([`solver.ts`](../src/avbd3d/gpu/solver.ts)), `SolveStage3D` ([`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts)),
`WorldOptions.clashFallback` ([`world.ts`](../src/lib/world.ts)) and the playground's URL parameter
([`main.ts`](../src/app3d/main.ts)). Measured on an M4 Max only (headless Dawn); results in FINDINGS 2026-12-05
"`clashFallback: 'parallel'`".

How a colour holding pending bodies is solved. A pending body is one the Jones-Plassmann colouring left sharing a
colour with a neighbour: its rounds ran out, or no colour was free under the cap.

- **`'serial'` (STE-2858; the default until 2026-12-06).** The colour runs in one workgroup, its chunks one after another in a fixed order.
  Repeatable. Its cost grows with the colour's size, not with the pending bodies: one pending body in a colour of
  40,000 bodies serialises about 1,300 chunks an iteration.
- **`'parallel'` (the default since 2026-12-06).** Updated 2026-12-12 on `ste-3768-wall-smash` from `a6aa7e07`.
  For a clashing rigid bucket of at most 256 bodies, only workgroup zero solves the bucket.
  It uses the same ordered chunks as the serial fallback (at most 32 chunks of eight bodies).
  Indirect dispatch still launches the ordinary bucket size. Direct dispatch already guards
  extra groups, and the sparse tail already uses one group.
- **Mesh contact (STE-4435, 2027-01-02).** Once the [mesh particle module](../src/avbd3d/gpu/solve-stage.ts)
  is compiled, its clashing colours use the same rule for up to 256 particles. The count is
  the whole particle part of that colour, including particles outside the cloth. The indirect
  entry now checks workgroup ownership as the direct entry already did. Removing the last
  self-contact set leaves that shader compiled. Other particle modules keep the parallel path.
  See [the two-sheet replay](SELF_CONTACT_DESIGN.md#small-clashing-mesh-buckets).
- The WGSL variant rewrites the clash predicate and guards the indirect entry points.
  No new dispatch, binding, buffer or readback is required. See the 2026-12-12 Wall Smash
  entry in [FINDINGS](FINDINGS.md) for the bounded hardware check.
- With `'serial'`, the modules are what they were before the option existed, byte for byte
  ([`clash-parallel-variant.test.ts`](../tests/clash-parallel-variant.test.ts) pins them against `main` at `3ba2acc`).
  No buffer, binding or pass is added. Refused with a custom solve module. Other values are refused; `'chunks'` is
  reserved for draft PR #373.
- With `directPrimal`, a readback that reports pending bodies still drops the direct counts, so those steps are
  encoded indirectly, as with `'serial'`.
- Not in the World's snapshot fingerprint (recorded in the snapshot since 2026-12-06, not checked: above).
- Checked in [`clash-parallel.gpu.test.ts`](../tests-gpu/clash-parallel.gpu.test.ts): with forced pending bodies the
  state stays finite (joints, particles, the wall smash, indirect and direct), and it equals the default bit for bit
  where nothing is pending or where clashing neighbours share a workgroup.
- **Limits.**
  - Larger buckets and particle colours without the mesh module can still vary. Clashing neighbours in different workgroups read and write each other's poses unordered within the
    colour's pass, so a run with pending bodies can end differently each time. In the measurement Brick Ring (110k)
    did; Brick Ring (28k) and Ragdolls on Cloth repeated in 3 runs, which is no guarantee.
  - In the original parallel measurements, clashing bodies were updated Jacobi-style. The measurement found no NaN and no
    difference in energy or speed that separates the builds; it has no body-against-body depth measure.
  - Do not use it where a run must replay (determinism tests, picture scenes, snapshots compared bit for bit).
  - M4 Max only; unmeasured on an M1 or a GTX 1080 and in a browser.
  - **Not the default** (2026-12-06, `scripts/clash-parallel-safety.ts`, source `ste-3768-parallel-default` from `main`
    at `8a6fa99`). Over 1,800 steps 12 of 13 shipped and reference scenes stayed within their bounds against serial
    (no NaN, nothing through the ground, body-against-body depth from the solver's contact records no deeper than
    serial's). On the flag pole page parallel's flag ends swinging, and gains energy with no ball thrown, where
    serial's hangs still; a serial run nudged by 1 µm does the same in 2 runs of 12. FINDINGS 2026-12-06 "Is
    `clashFallback: 'parallel'` safe as the default?".

### Walking character — 2026-12-29, STE-3787

`CharacterController` ([source](../src/lib/character.ts)) is a capsule that goes where it is told and is stopped, lifted and
carried by the World, as Rapier's `KinematicCharacterController` and Jolt's `CharacterVirtual`. It is not a solved body.

```ts
const who = new CharacterController(world, { position: [0, 0.02, 0] }); // its feet
// before each world.step():
const scene = await world.querySnapshot();
who.step(scene, world.dt, { walk: [vx, 0, vz], jump: pressed ? 5 : 0 });
world.step();
person.position.set(...who.position);
```

| Option | Default | |
|---|---|---|
| `radius`, `height` | 0.3, 1.8 m | The capsule, feet to crown |
| `maxSlope` | 50° | Steeper ground is a wall to walk into and a slide to land on |
| `stepHeight` | 0.35 m | The highest step it climbs, from the ground it last stood on squarely, with room for its height above |
| `snapDistance` | 0.4 m | How far down it follows stairs and the brows of hills |
| `skin` | 0.02 m | The gap it keeps from every surface |
| `airControl` | 12 m/s² | How fast it can change its speed in the air |
| `mass`, `pushForce` | 75 kg, 500 N | Its weight on what it stands on and the most it pushes with; `mass: 0` acts on nothing |
| `collider` | `true` | Keep a fixed capsule in the World where it is, for bodies, cloth and particles to meet |

Read back `position` (feet), `velocity`, `ground` (`'ground'`, `'steep'` or `'air'`), `groundBody`, `groundNormal`,
`groundVelocity`, `turned` (how far a turning floor turned it) and `touching`. `teleport` puts it elsewhere, `dispose` takes its
capsule out.

```mermaid
flowchart LR
  Snap["World.querySnapshot"] --> Carry["Go where the ground went"]
  Carry --> Out["Out of what moved into it"]
  Out --> Slide["Slide along near surfaces"]
  Slide -->|blocked| Climb["Up, along, down a step"]
  Slide --> Follow["Keep to the ground"]
  Climb --> Follow
  Follow --> Act["Push and weigh: Body.applyImpulse"]
  Follow --> Capsule["Its capsule: Body.moveTo"]
  Act --> Step["World.step"]
  Capsule --> Step
```

Surfaces come from `QuerySnapshot.contacts`: every solid, and every front triangle of a mesh or heightfield, near a sphere or
capsule, with its gap (negative when they overlap), nearest point and direction. The motion it takes is the nearest to the one
wanted that crosses none of their planes; walkable ground corrects it straight up, so slopes do not push it aside.
`QuerySnapshot.poseOf(body)` gives a body's pose at the snapshot's step, which is how a floor carries it. `Body.mass` is new too.

**Limits.** It lives in the snapshot, a step or more behind the GPU, so on a floor moving at 2 m/s it is drawn about 3 cm behind
at 60 Hz. Cloth, particles and ropes meet its capsule but cannot hold it up: a snapshot has only bodies. SDF collisions have no
snapshots. It climbs a step in one go: smooth the height you draw it at. A crate too heavy to push still gives 1 to 5 cm before
its friction holds, as it does under any force (STE-4407). Not yet: crouching, ladders, swimming, conveyor
surfaces, and one character seeing another before its World has read the other's capsule.

### Rigid contact restitution (opt-in) — 2026-12-29, STE-3329

`BodyOptions.restitution` is a finite number from 0 to 1, default 0. Read it on `Body.restitution`.
`WorldOptions.restitutionCombine` accepts `'average'` (default), `'min'`, `'multiply'` or `'max'`.
With the default, set **both** the ball and floor to 0.7 for a 0.7 impact. To let a ball bounce at
its own coefficient on a default floor, set the World's rule to `'max'`. Below or at 1 m/s
normal approach speed the ordinary AVBD response applies. A compound uses one value for the body.

Source map at this change, [World](../src/lib/world.ts), [solve stage](../src/avbd3d/gpu/solve-stage.ts),
[GPU impulses](../src/avbd3d/gpu/restitution.ts) and [reference](../src/avbd3d/ref/restitution.ts).

```mermaid
flowchart LR
  World["Body.restitution + World rule"] --> Slots["Coefficient per rigid slot"]
  Slots --> Select["Choose approaching loaded pair"]
  Solve["AVBD final dual"] --> Save["Save incoming velocities"]
  Save --> BDF["Existing velocity update"]
  BDF --> Select
  Select --> Apply["Matched endpoints update together"]
  CCDGap["Scaled CCD normal, STE-4519, 2027-01-02"] --> FlightGap["Recover physical gap in loadedPatch"]
  FlightGap --> Apply
  FlightGap --> Late["Late head-on hit · check end shape distance"]
  Late --> Select
  Apply -->|up to eight rounds| Select
  Apply --> Flight["Free-flight drift correction"]
  Flight --> Sleep["Optional island sleep"]
```

A hit on a sleeping body waits one step, until it is awake and counts with its mass.

**CCD and restitution, 2027-01-02, STE-4519.** [The GPU impact pass](../src/avbd3d/gpu/restitution.ts)
recovers the physical gap by multiplying a scaled normal offset by `1 − alpha`
before removing the pair margin. Translational CCD scales open rows. Rotational
CCD also scales contacts that start closed. When a sphere spins through the
impact, the normal still passes through its centre. The impact pass uses the
radius to recover separation and leaves the rotating material point to the
friction solve. For a central bounce the remaining flight is relative to the
plane. The solver adds the plane's translation along the normal to get the final
position. For two free spheres in an isolated head-on sweep, each centre
advances at its own incoming velocity. The impulse acts only for the time
remaining after impact. The solver keeps the coupled positions for a joint,
an additional neighbour or an oblique hit.

A late hit can cross the physical surface without reaching the target
overlap. For a head-on sweep of a lone sphere against a non-rotating fixed
or translating box, or between isolated spheres, the impact pass also
checks the solved shape distance on open rows. This allows a rebound with
zero compressive force while rejecting a near miss and ignoring sensors.
The search covers the incoming sweep. There is no second collision search
along the rebound path within the same step.

These corrections apply with or without a size cap. See [the timing
derivation](RESTITUTION_DESIGN.md#swept-sphere-rebounds) and
[the thin-wall checks](STABILITY.md#sphere-pile-contact-depth).

The first positive coefficient adds one shader module with its own layout, eight storage buffers with `sleep` and seven without.
Two buffers hold the coefficients, and the incoming motion with the pair choices (36 bytes per body slot).
Changing occupants rewrites the coefficient. With no positive coefficient left the extra dispatches
stop. Snapshots check the rule and per-slot material. Use adaptive storage and the built-in rigid
collision and solve shaders. Fixed storage and body pools have no budget for these buffers.
Particles and SDF contacts are outside this implementation. See [method and limits](RESTITUTION_DESIGN.md#17-3d-velocity-pass--2026-12-29).

### Friction combine rule (opt-in) — 2026-12-10, STE-3288

`World.create({ frictionCombine })`: how a contact's friction coefficient comes from its two bodies' `friction` (a
compound part's own for a part). The options are:

- `'geometric'` (default): sqrt(μa · μb), as before.
- `'min'`, `'max'`, `'average'` ((μa + μb) / 2) and `'multiply'` (μa · μb): Rapier's combine rules.

The rule is world-wide and fixed at creation; Rapier picks one per collider pair. The reference's counterpart is
`Solver.frictionCombine` (`src/avbd3d/ref/friction-combine.ts`): manifold, self-contact and SDF contacts, with
`'geometric'` running the ported `Math.sqrt(a * b)`. `FrictionCombine` is exported from `three-avbd`.

```mermaid
flowchart LR
  World["WorldOptions.frictionCombine"] --> Solver["GpuSolverOptions.frictionCombine"]
  Solver --> Collision["CollisionStage3D: every module it compiles"]
  Solver --> Mesh["MeshContactStage3D: meshContacts"]
  Solver --> Sdf["SDF bridge: its manifold module"]
  Collision & Mesh & Sdf --> Rewrite["frictionCombineWGSL: sqrt(μa * μb) → the rule's expression; 'geometric' returns the code itself"]
  Rewrite --> Geo["Manifold.geo.w (unchanged layout)"]
```

- **Where (`src/avbd3d/gpu/wgsl-friction-combine.ts`):** a text rewrite of each module that combines friction. Each
  `sqrt(X * Y)` whose operands are a body's friction (`bodies[i].pos.w`) or a part's (`C.friction`) becomes the
  rule's expression. The sites are:
  - the narrowphase (boxes, spheres, hulls, capsules, particles);
  - the geometry path's capsule, sphere, polytope and compound contacts against meshes and heightfields;
  - compound SAT;
  - the mesh contact stage (cloth self-contact, two sites);
  - the SDF bridge;
  - release-sliding-anchors' cone test.
  A CPU test scans every GPU source file and fails if a friction combine is one the rewrite does not find.
- **Default:** a World without the option, or with `'geometric'`, compiles every module byte for byte as before.
  `tests/friction-combine-variant.test.ts` pins two scenes' module text to sha256 hashes taken from `origin/main` at
  `630c33d`, and the snapshot fingerprint changes only for a non-default rule. No storage binding, layout or pipeline
  is added. A custom contacts module (`shaders.contacts`) is refused with a non-default rule.
- **Measured** (2026-12-10, M4 Max, headless Dawn, `tests-gpu/friction-combine.gpu.test.ts`; World defaults, 60 Hz):
  - Setup: a 0.3 m box (μ 0.1) set at rest on a 30° ramp (μ 0.4).
  - Result: for every rule it slides in 1 s within 1.6–1.9 % of ½ g (sin θ − μ cos θ) t², on a box ramp and on a
    static mesh ramp. The bound, stated before the run, was 5 %.
  - The reference (`tests/friction-combine-ref.test.ts`, 20 iterations) is 1.7–2.0 % over the same analytic
    distances. The +1/60 bias is the discrete step's.

### Release sliding anchors (opt-in) — 2026-12-05, STE-3764

```ts
const world = await World.create({ device, maxBodies, releaseSlidingAnchors: true });
// on the solver: new GpuSolver3D(device, ref, { releaseSlidingAnchors: true }); fixed at construction
solver.releaseSlidingAnchors = true; // the CPU reference
```

- **Covers every contact except SDF ones.** The option acts on contacts from the built-in box, sphere, hull,
  capsule and particle collision code and, since 2026-12-05 (STE-3764 slice 2), on mesh, heightfield and compound
  contacts (`emitStaged`). Contacts from an SDF backend keep their anchors as without it, so a box that slides on an
  SDF body is still drawn back after it stops (measured: up to 369 mm). The SDF bridge
  ([`wgsl-sdf-bridge.ts`](../src/avbd3d/gpu/wgsl-sdf-bridge.ts) `exportContacts`) keeps anchors on its own stick
  test. The same rule was tried on SDF contacts (STE-3764 slice 3, 2026-12-05) and failed its bounds, moving a resting
  stack by 3 mm among them, so it was not merged ([FINDINGS](FINDINGS.md) 2026-12-05 "`releaseSlidingAnchors` on SDF
  contacts").

Source: `main` at `a6600de` plus the `ste-3764-release-sliding-anchors` branch, merged with `main` at `2cb5adf`:
[`wgsl-release-sliding-anchors.ts`](../src/avbd3d/gpu/wgsl-release-sliding-anchors.ts) (`releaseSlidingAnchorsWGSL`),
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (where the contacts modules are assembled),
`GpuSolverOptions.releaseSlidingAnchors` ([`solver.ts`](../src/avbd3d/gpu/solver.ts)),
`WorldOptions.releaseSlidingAnchors` ([`world.ts`](../src/lib/world.ts)), the reference's `Solver.releaseSlidingAnchors`
([`solver.ts`](../src/avbd3d/ref/solver.ts), [`manifold.ts`](../src/avbd3d/ref/manifold.ts) `initialize`) and
`SLIDING_CONE_FRACTION` ([`body.ts`](../src/avbd3d/ref/body.ts)). Measured on an M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-05 "`releaseSlidingAnchors`"); no cost claimed. The geometry path (slice 2):
`main` at `c74f42a` plus the `ste-3764-geometry-release` branch, `releaseSlidingAnchorsEmitStagedWGSL` in the same
file, applied in `collision-stage.ts` `emitCode`, bounds in `tests-gpu/release-sliding-anchors-geometry.gpu.test.ts`
([FINDINGS](FINDINGS.md) 2026-12-05 "`releaseSlidingAnchors` on the geometry path").

- **Why.** A contact keeps its anchors while its stick bit is set, and the dual updates that bit only while the row's
  force is inside the cone. A contact that slides clamped at the cone from its first iteration (a light box pushed from
  rest, a box pushed up a slope it rested on) keeps the anchors of where it rested. Once it stops, its rows are inside
  the cone and recover (1 − α) of that stale error each step, so the box moves back at 0.01 × C0 / dt: up to 353 mm on
  the flat at dt 1/30 and 221 mm down a 20° slope at 40 iterations. The CPU reference does the same on the slope.
  The reuse path (`reuseContacts`, `copyContacts`) keeps anchors whatever the stick bit says.
- **What it does.** At the start of a step, a contact whose last tangential force was at the cone,
  |λ_t| ≥ `SLIDING_CONE_FRACTION` μ|λ_n| with λ_t not zero (2D upstream's `|λ_t| < μ|λ_n|` stick rule), is not
  stuck. The narrowphase gives it this step's points as its anchors. `copyContacts` clears its stick bit and moves its
  B anchor under A's along the tangents, so its tangential C0 is zero and its normal row is as it was. A contact inside
  the cone keeps its anchors as before. The reference makes the same test where `Manifold.initialize` carries a
  matched contact's anchors.
- **The threshold.** `SLIDING_CONE_FRACTION` is 0.999. A contact held between 99.9% and 100% of its friction limit
  counts as sliding: it takes fresh anchors each step, so what it slipped that step is not recovered, and it creeps if
  its force falls short of holding it. At 99% of μ a box on a slope moves as without the option (≤ 5.39 mm over 300
  steps); at 99.95% it does too, alone.
- **Default path.** Off (absent or false), the GPU modules are the default's byte for byte and the reference runs the
  ported code: its oracle3d fixtures pass unchanged (`tests/avbd3d-ref.test.ts`). No buffer, binding, layout or pass
  is added. Refused with a custom contacts module; `World.create` refuses a non-boolean. Not in the World's snapshot
  fingerprint.
- **Measured.** After a stop a box moves at most 0.22 mm along the slide (default up to 353 mm), on the flat and on
  20°, with and without `frictionPenaltyReset`. Fresh and settled slides, the rider, the agreement scenes, STE-3763's
  reference cases, a card house and the cloth pile hold their bounds. Sticking contacts are unchanged: still scenes
  within 0.013 mm of the default, stick bits equal on matching contacts. That 0.013 mm is the rewritten module's
  float arithmetic, not a release: the option with its test made inert gives the same poses bit for bit. A seeded
  step agrees with the reference within 3.3e-7.
- **Measured on the geometry path.** On a heightfield (either `solidHeightfields` mode) or a mesh, where the
  default's contacts still hold their rest anchors at the stop, the option moves 0.00 mm after it (the default
  8.7–353 mm); up a 20° mesh 0.02 mm (default 221 mm). The compounds page's pours of 2,000 and 10,000 lose none and
  land as the default (deepest 21.97 against 22.18 mm; 119 deep landings in both).
- **Limits.**
  - Turning the option on can change a resting scene by about 0.01 mm even where no contact is released: the rewritten
    contacts module compiles to slightly different float arithmetic.
  - With `frictionPenaltyReset`, logged not bounded: a box at rest at 99.95% of μ moves more than with
    `frictionPenaltyReset` alone, 9.29 against 6.95 mm over 300 steps at dt 1/60 and 10 iterations (5.81 against
    5.22 mm at dt 1/30 and 40). Not explained.
  - In a 3 × 3 × 3 pile, two side-by-side pairs of boxes carry their contacts on the other box's face for a while
    (a near-tie between parallel faces tipped by that float arithmetic), with poses within 0.003 mm.
  - After a stop the box still settles 3.7–4.6 mm along the normal, as without the option. This is the contact margin
    being approached at 1% a step from the depth at the stop (STE-3765, FINDINGS 2026-12-05; see the Contact margin bullet).
  - On a mesh or heightfield, the measured cells without stale anchors move after their stop as without the option
    (the compounds page's L-block at density 500, dt 1/60 and 10 iterations: 2.70 mm, which is a backward overshoot from the friction force carried past the stop, STE-3765), and a body settles 0.05 mm (dt
    1/30) to 3.1–3.8 mm (1/60) along the normal after a stop, as without it.

### Stick by force and carried round slip (opt-in, CPU reference) — 2026-12-05, STE-3767

```ts
const solver = new Solver();
solver.stickByForce = true;   // A: the stick bit from the force, not the error
solver.carryRoundSlip = true; // D: a round pair carries its slip, not its anchors
```

Source: `main` at `54a0fce` plus the `ste-3767-ref-stick-options` branch:
[`solver.ts`](../src/avbd3d/ref/solver.ts) (`Solver.stickByForce`, `Solver.carryRoundSlip`),
[`manifold.ts`](../src/avbd3d/ref/manifold.ts) (`initialize`, `updateDual`, `Contact.slip`) and
`STICK_FORCE_FRACTION` ([`body.ts`](../src/avbd3d/ref/body.ts)). **CPU reference only: there is no GPU counterpart**, and
neither option is a default. (A GPU `stickByForce` followed on 2026-12-05: the next section.) Measured on an M4 Max only. The evidence is in [FINDINGS](FINDINGS.md), 2026-12-05
"Stick rules against the creep" and "Stick by force and carried round slip in the reference".

- **Why.**
  - The ported code sets a contact's stick bit only while the force is inside the cone and |C_t| < 1e-5 m. A body that
    moves more than 10 µm in a step is therefore never stuck. Its anchors are taken afresh each step, friction resists
    only that step's motion, and the body creeps.
  - A round pair (a capsule on either side, compounds' round children included) never keeps its anchors at all. A
    capsule at rest on 6° (μ 0.6) creeps 0.70–0.75 mm per 600 steps.
  - Keeping a round pair's anchors does not help: kept anchors spin it up into a roll.
- **`stickByForce`.**
  - After each dual, the bit is set when λ_n pushes and |λ_t| < `STICK_FORCE_FRACTION` (0.99) of μ|λ_n|, whatever
    |C_t| is. Otherwise the bit is cleared, at the cone too. A frictionless contact never sticks.
  - Anchors are kept as the bit says, as without the option.
  - With it, `releaseSlidingAnchors` is redundant: the two together equal `stickByForce` alone, bit for bit.
  - On its own it changes nothing for a round pair.
- **`carryRoundSlip`.**
  - Applies to round pairs only; boxes are untouched, bit for bit.
  - While a round pair's contact sticks (by its bit, with or without `stickByForce`), its next step's tangential C0
    is the slip so far, C_t + α·C0_t from its last dual. Its anchors are fresh, and the normal row is unchanged.
  - A pure roll slips about nothing, so rolling is unchanged.
  - The bit gates it after `releaseSlidingAnchors` has released a contact.
- **Composition.**
  - The two options compose with each other, with `stepStartArms` and with `releaseSlidingAnchors`.
  - Neither does anything in vbd mode, which has no dual variable.
- **Measured** (dt 1/60, 10 iterations). The bounds were set after the scratch figures were seen.
  - The capsule holds: −0.014 to −0.001 mm per 600 steps (−0.016 to −0.001 with both options).
  - A sphere and a capsule lying across the slope roll within 0.011% of the default on 6° and on 2°.
  - A box slides down 35° at Coulomb −0.09%.
  - A flat push stops +0.60% from the default.
  - The 20° slide-back after a push up the slope is 0.00 mm, against 221.4 mm by default, without
    `releaseSlidingAnchors`.
  - The stack and the pile end 0.0000 mm from the default.
  - Validated by `tests/stick-by-force-ref.test.ts` and `tests/carry-round-slip-ref.test.ts`. The measurements are in
    `scripts/stick-rules-probe.ts` (the run-time patch these options reproduce) and `scripts/ref-stick-options.ts`.
- **Limits.**
  - With `stickByForce`:
    - Pyramid ends 16–22 mm from the default by steps 300–600, unexplained.
    - A box at rest on 12° settles uphill 0.092 mm against 0.060 mm over steps 900–1,500. Two of its four contacts are
      re-anchored at step 169, when their force passes 0.99 of the cone.
  - A tipped-table slab on 12° comes to rest at step 140–157 after the nudge with the option, against 250–258
    without, nudged or not. That motion is the slab still settling, not the nudge.
  - Not on heightfields or meshes (the reference has neither), and not measured on compounds.

### Stick by force on the GPU (opt-in, bound 6 missed, awaiting a ruling) — 2026-12-05, STE-3767

```ts
const world = await World.create({ device, maxBodies, stickByForce: true });
// on the solver: new GpuSolver3D(device, ref, { stickByForce: true }); fixed at construction
```

Source: `main` at `3807704` plus the `ste-3767-gpu-stick-by-force` branch:
[`wgsl-stick-by-force.ts`](../src/avbd3d/gpu/wgsl-stick-by-force.ts) (`stickByForceSolveWGSL`,
`stickByForceContactsWGSL`, `stickByForceEmitStagedWGSL`), applied last in [`solver.ts`](../src/avbd3d/gpu/solver.ts)
and [`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts) (the solve modules) and in
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (the contacts modules and `emitCode`);
`GpuSolverOptions.stickByForce`, `WorldOptions.stickByForce` ([`world.ts`](../src/lib/world.ts)). Measured on an M4
Max only ([FINDINGS](FINDINGS.md) 2026-12-05 "`stickByForce` on the GPU"). No cost was measured.

- **What it does.** This is the reference's `Solver.stickByForce` rule (previous section).
  - The contact dual sets a contact's stick bit while λ_n pushes and |λ_t| < 0.99 μ|λ_n|, and clears it otherwise,
    at the cone too.
  - The reuse paths now honour the bit: `copyContacts` and the compound child-pair reuse in `emitStaged`. A contact
    whose bit is clear has its tangential C(x-) zeroed there. Without the option they keep anchors whatever the bit.
  - The narrowphase, `emitStaged`'s matched warm start, the CCD variants and the SDF bridge already keep anchors only
    while the bit is set. They are unchanged and follow it.
- **Coverage.** Every contact the dual updates: box, sphere, hull, capsule, particle, mesh, heightfield and compound
  contacts. SDF contacts are covered through the bridge's own stick test, but were not measured.
- **Default path.** Off (absent or false), every solve module, contacts module and `emitStaged` is the default's
  text. No buffer, binding, layout or pass is added. Refused with a custom solve or contacts module; `World.create`
  refuses a non-boolean.
- **Measured.**
  - A seeded step agrees with the reference with the option on in both, stick bits included.
  - 35° slides at Coulomb −0.22%. A flat push stops +0.002% from the default.
  - The 20° slide-back after a push up the slope is 0.03 mm, against 113.7 mm, without `releaseSlidingAnchors`.
  - The stack and the pile end within 0.004 mm of the default. A sphere and a capsule roll within 0.0004%.
  - On a creased heightfield cell (a slab over two triangles meeting at 1.13°), the default's creep, kept above the 10 µm stick threshold so the bit is never set, stops with the option: ridge and valley 0.01–0.05 mm over 1,200–1,800 against 6.6–7.8 mm (`tests-gpu/stick-by-force-creased-cell.gpu.test.ts`; FINDINGS 2026-12-05 "Why a slab slides on a creased cell", #375).
- **Limits.**
  - **Bound 6 missed.** It does not stop every tipped table on the pour's terrain.
    - Of #366's eight, alone: five hold to 0.07–0.39 mm a window once settled (default 5–24 mm), but only from step
      1,800.
    - Three keep moving (1.6–55 mm a window), one more than by default.
  - The 2,000 pour (bodies lost) and the cost are not measured.
  - Not measured with `releaseSlidingAnchors` or on SDF contacts.
  - Added 2026-12-05, after the lead's ruling (FINDINGS):
    - The pour lost 0 bodies, with 27–40% as many compounds moving more than 1 mm as by default.
    - Its KE median is higher in three windows of four.
    - Cost on the M4 Max: 0.986–1.014 of the default in three runs. Each run is outside 1%, in both directions.
    - Traced: 1166 rocks, and its heaviest point's key changes every cycle. 224's tangential load goes to its stiff
      point, which slides at the cone. Neither is on a slope steeper than atan μ.
  - Added 2026-12-05, the pour's energy (FINDINGS):
    - The 976 J sample is one of #360's energy-gaining spin events. With `stepStartArms` as well, none gains energy.
    - Over three seeds the option has fewer compounds gaining over 1 J in a step (16, 3, 8 against 24, 18, 14).
    - Each compound moves slower with the option: median body speed 0.12–0.13 mm/s against 0.69–0.72 mm/s.

### Stick slip limit (opt-in beside `stickByForce`, reference and GPU) — 2026-12-06, STE-3767

```ts
const world = await World.create({ device, maxBodies, stickByForce: true, stickSlipLimit: 0.003 }); // metres
// on the solver: new GpuSolver3D(device, ref, { stickByForce: true, stickSlipLimit: 0.003 }); fixed at construction
// in the reference: solver.stickByForce = true; solver.stickSlipLimit = 0.003; // Infinity (default) is stickByForce as merged
```

Source: `main` at `b63697c` plus the `ste-3767-stick-by-force-default` branch:
[`manifold.ts`](../src/avbd3d/ref/manifold.ts) (`updateDual`), [`solver.ts`](../src/avbd3d/ref/solver.ts)
(`Solver.stickSlipLimit`), [`wgsl-stick-by-force.ts`](../src/avbd3d/gpu/wgsl-stick-by-force.ts)
(`stickSlipLimitWGSL`), applied after `stickByForceSolveWGSL` in [`solver.ts`](../src/avbd3d/gpu/solver.ts) and
[`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts); `GpuSolverOptions.stickSlipLimit`,
`WorldOptions.stickSlipLimit` ([`world.ts`](../src/lib/world.ts)). Not a default, and `stickByForce: true` alone is
unchanged. Measured on an M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-06 "`stickByForce` as a default").

- **Why.** `stickByForce` keeps a contact's anchors while its force is inside the cone, however far apart the anchors
  have come. On landings and in piles that sometimes throws a body: the playground Pyramid's brick thrown 50–230 mm
  on the GPU, and the reference Bridge dropping 3 boxes off the deck in 14 of 20 runs against none by default.
- **What it does.** After the force test, the bit is also cleared when the anchors are at or over the limit apart
  along the contact plane (|C_t + α·C0_t| ≥ limit, the dual's own linearised error). The contact then takes fresh
  anchors the next step, as an unstuck contact does. Nothing else changes.
- **Default path.** Absent (or `Infinity` in the reference), every module is `stickByForce`'s text and the reference
  runs `stickByForce` bit for bit. With a limit, one line of the solve module's dual changes; no buffer, binding,
  layout or pass is added (`tests/stick-slip-limit.test.ts`). Refused without `stickByForce`, and unless a positive
  finite number.
- **Measured** (3 mm unless said; FINDINGS for the tables).
  - A seeded step agrees with the reference with the same limit in both (`tests-gpu/stick-slip-limit.gpu.test.ts`).
  - It keeps `stickByForce`'s creep fixes: slopes, stop distances and the moves after a stop are the option's own;
    the reference's slab on 12° holds (−0.087 mm over 1,200 steps; 1.196 mm by default).
  - The GPU Pyramid's thrown brick is gone at 3 mm (largest 26–28 mm in 5 of 5 runs, as the default's), not at 10 mm.
  - The reference Bridge: late departures in 3 of 20 runs at 10 mm and 3 mm and 1 of 20 at 1 mm, against 14 with
    `stickByForce` alone and 0 by default. It reduces that fault and does not remove it.
- **Limits.** Only 10, 3 and 1 mm were tried, and 1 mm only in the reference. Not measured on SDF contacts. No M1 or
  GTX 1080 figures.

### Island sleeping (opt-in) — 2026-12-03, STE-3332

```ts
import { World } from 'three-avbd';
const world = await World.create({ device, maxBodies, sleep: true }); // or SleepParams: { linear, angular, time, ..., spinners? }
world.capabilities.nativeSleeping;   // true
body.sleeping;                       // as of the World's last sleep read (every 10 steps, or readSleep)
body.wake();                         // its island wakes at the next step
body.allowSleep = false;             // keeps it, and its island, awake
const stats = await world.readSleep(); // counts now; world.sleepStats: the last read's
```

Source: `main` at `4f90688` plus the `ste-3332-s3-world-sleep` branch (S3 part 2,
docs/SLEEPING_AND_DISPATCH_DESIGN.md §5). An island of bodies that all stay under the thresholds for
`time` falls asleep whole: it is not integrated, collided or solved, and its poses stay the same to
the bit, until something wakes it. `sleep: true` is `defaultSleep()` (S2's 0.05 m/s, 0.05 rad/s and
0.5 s on velocities smoothed over 16 steps, at most 1 cm deeper than the margin, a 5% quorum, warm
wake, and since 2026-12-04 spinners up to 0.5 rad/s, below); `SleepParams` of your own are checked as the solver checks them. Absent or false, the World
compiles, writes and dispatches exactly what it did (`tests/sleeping-gpu-host.test.ts`: the World
fingerprint pinned before S3, with `sleep` absent, undefined or false).

**Resting depth (2026-12-05, STE-3759).** A body that lands deep recovers 1% of its depth past the contact margin
a step, and `sleep: true` lets it fall asleep up to 1 cm past the margin, where it then stays: a 0.3 m box dropped
1 m at 30 Hz sleeps 8.5 mm past it, 18.5 mm into the floor ([FINDINGS](FINDINGS.md) 2026-12-05). A smaller `depth`
in your own `SleepParams` lets it sleep only closer to the margin, later. `defaultSleep()` is not exported, so write
the whole rule:

```ts
World.create({ device, maxBodies, sleep: { linear: 0.05, angular: 0.05, time: 0.5, smooth: 16, depth: 0.002, quorum: 0.05, warm: true, spinners: 0.5 } });
// the dropped box sleeps 1.7 mm past the margin (14.5 s after landing, against 9.1 s); a 2,000-box pile is 99% asleep at 23 s (14 s by default)
```

What was measured is a single dropped box and a 2,000-box pile; 2 mm is not free elsewhere. With it, a 20-box tower
tapped after falling asleep toppled further than one that never slept, and a chain lying on a stack of slabs did not
fall asleep in 1,200 steps (`tests/sleeping-warm.test.ts`; [FINDINGS](FINDINGS.md) 2026-12-05, "What a 2 mm default
sleep `depth` would move"). `depth: 0` keeps a pile awake (13 of 1,981 asleep after 120 s). Measured on an M4 Max only
(`scripts/rest-depth.ts`).

- **New:** `WorldOptions.sleep` (`boolean | SleepParams`), `Body.sleeping`, `Body.wake()`,
  `Body.allowSleep`, `World.readSleep()` and `World.sleepStats` (type `SleepStats`: the solver's
  `GpuSleep3D` counts), `capabilities.nativeSleeping` (now `boolean`: true for a World made with
  `sleep`, on the standard backend; a type change from the literal `false`), and the type
  `SleepParams` (`true` is the recommended rule; `defaultSleep()` itself stays in
  `src/avbd3d/ref/sleep.ts`: the entry's pinned list of runtime exports is unchanged). Not added: `world.wakeAll()`, `world.awake` and
  `onSleep`/`onWake` of the design sketch (`readSleep` and `Body.sleeping` answer which bodies are
  awake; the solver keeps `wakeAll`).
- **Body.sleeping is a readback, never a guess.** The World reads every slot's state word with
  its counters every 10 steps (one 4-byte word per body slot: 40 KB at 10k bodies; nothing is
  mapped without `sleep`), or on `readSleep()`. A body woken or written since still reads true until
  the next read; a body added since reads false. Without `sleep`: false.
- **Quiescence.** A read that finds every body asleep, nothing moving and nothing changed lets
  `World.step` encode no solver step until a command changes something (`world.solver.skippedSteps`
  counts them). The World's own readbacks go on.
- **Colour cap through sleep** (2026-12-04, STE-3738; `main` at `a62dd7d` plus the `ste-3738-colour-cap-sleep`
  branch). With `sleep`, the colour cap does not shrink while the last sleep read found any body asleep (the colours
  in use then are only the awake ones'), and a body not yet coloured (just woken, or added) is solved in the cap's
  last colour without keeping it or counting as a colour in use or a clash (`makeTopologyWGSL`'s `uncolouredApart`).
  Before, readbacks landing while a pile slept shrank the cap to its spare (3), so a wake ran about 7 times slower
  until the next readback and its trajectory depended on whether the host had yielded, and every wake grew the cap by
  5. Without `sleep`, the topology module and the cap's adaptation are unchanged (docs/FINDINGS.md 2026-12-04).
  Since the `ste-3738-colour-through-sleep` branch (from `main` at `96e3217`), a sleeping body also keeps its colour
  (`keepColours`): a woken body is checked against its awake neighbours and recoloured only on a clash, and a kept
  colour at or above the cap counts as none. The wake step on 10,000 boxes fell from about 4.3 times a settled step
  to 1.2. The steps after it cost about 9% more: the pile keeps the 7 colours it fell asleep with, where recolouring
  from none found 5.
- **What wakes an island** (each tested in `tests-gpu/world-sleeping.gpu.test.ts`): contact with
  an awake body; `wake`; impulses, forces and torques (a sleeping body's record holds mass 0, so the
  pushes read its kept mass and the push is not lost; a body under a standing force stays awake);
  `set`, `reset`, `setFixed`, `setEnabled`, `remove`; collision groups, gravity scale, damping,
  sensor flag and `reportContacts` of the body or of a fixed body it rests on (`wake()` on a fixed
  body wakes what rests on it); joints and world
  joints made, changed or removed; `allowSleep = false`; the World's gravity, dt or iterations
  (every island); a fixed body moved with `moveTo` (its velocity) or added where they are. A fixed
  body set somewhere else (`set({ position })`) or removed wakes every island: the GPU's probe sees
  only where a record lands, so what rested on it is not otherwise found (moveTo is the way to
  animate a fixed body in a sleeping World).
- **What reads see.** `read()`: a sleeping body's pose is where it fell asleep, its velocities 0.
  `querySnapshot()`: the same poses, so rays, overlaps, sweeps and closest points find sleeping
  bodies where they sleep. Custom readers of the body buffer see mass 0 (`size.w`) on a sleeping
  body, as on a fixed one.
- **Static meshes:** bodies resting on a mesh sleep, stay frozen, warm-wake (their mesh manifolds
  are parked with the rest) and wake on contact. **Particles and cloth** never sleep, and a body a
  particle touches or is attached to stays awake with them; other islands sleep.
- **Contact and sensor events across sleep** (S4, 2026-12-03, `main` at `4726509` plus the
  `ste-3332-s4-sleep-events` branch). A pair touching when its island falls asleep stays touching
  while asleep: `onContact` reports no end, and a warm wake still touching reports no begin; it ends
  when the bodies part (or one is removed or disabled). A sensor overlapping a body asleep in it holds
  the overlap the same way. A body landing on a sleeping one begins and wakes it; a dynamic sensor
  passing through a sleeping body begins and ends and leaves it asleep (sensor contacts wake nothing).
  A moving fixed sensor (`moveTo`) reaching a sleeping body wakes it, then begins: the mover probe
  does not tell sensors apart, and a sleeping body, fixed-like, would make no pair with a fixed one.
  How: with `sleep`, the contact watch's event pass runs two more kernels between `touching` and
  `ended` (`src/lib/contacts.ts` `heldWGSL`): `holdNote` keeps beside each pair of the step's set the
  body slots it came from, and `holdCarry` carries a pair of last step's set into this step's while
  both bodies are the same lifetime IDs, enabled, with mass 0 (sleeping or fixed), at least one
  sleeping and one reporting. Layout `contact events held`: 7 storage buffers and a uniform (bodies,
  manifolds, counters, watch, sets, `contact slots`, sleep state; params); the event module, its
  layout and its 8 bindings are unchanged, and without `sleep` the World's trace is the pinned one.
  Setting `reportContacts` wakes the body. A watch that grows (sets full) starts empty, as before:
  those steps' events are unreliable, held pairs included.
- **Spinners** (2026-12-04, `main` at `d27ddde` plus the `ste-3332-sleep-payoff` branch; in
  `defaultSleep()`, and so `sleep: true`, since `main` at `c766fe8` plus the `ste-3332-default-spinners`
  branch, lead decision): `sleep: { ...rule, spinners: 0.5 }` (with a `quorum`; `{ ...defaultSleep(),
  spinners: undefined }` is the rule without them). A member under
  `linear` but over `angular`, turning at most `spinners` rad/s, counts against the quorum (as a member
  still for less than `time`) instead of keeping its island awake. Why: no rolling or spinning
  resistance takes spin out of a sphere turning about its contact normal or rolling slowly on a level
  floor, so a few such spheres kept whole piles awake for good (the scale showcase's 10,000 bodies:
  under 50 asleep by step 9,000 without spinners; with them, on the page's settings (`storage: STORAGE`),
  99% asleep at step 3,210 in every run, and the 1,000-body pile at step 1,090. With steps held, as in
  World defaults that do not yield often, 10,000 varies by run and 4 runs of 10 stayed awake past
  step 9,000, held by a sphere turning faster than the cap: docs/FINDINGS.md 2026-12-04 "defaultSleep
  adopts spinners"). The
  physical cost, plainly: in islands of 20 or more, up to 5% of members moving under 5 cm/s lose their
  spin when the island sleeps. In general: in an island of at least 1 / quorum members (20 at 5%), up to that quorum of members
  moving under `linear` lose their spin (at most `spinners` rad/s) when it falls asleep, and wake from
  rest. Smaller islands, and every no-false-sleep probe, are unchanged to the bit
  (`tests/sleeping-spinners.test.ts`). One more header word (`H_SPINNERS`, 0 when absent: the rule
  as before); no binding change.
- **Refused (throws):** `sleep` with `storage.growth: 'fixed'` (at `World.create`, before anything
  is allocated), and `enableSdfCollisions` in a World made with `sleep`.
- **Cost and payoff** (`scripts/sleep-world.ts`, M4 Max only, World defaults, the World's own
  readbacks every 10 steps, interleaved, median of 15 batches of 30 steps): 10,000-box pile 1.749 ms
  a step without sleep, 1.857 (1.062×) with sleep and nothing allowed to sleep, 0.006 asleep (no step
  encoded); 1,000 boxes 1.147, 1.206 (1.051×), 0.006. docs/FINDINGS.md 2026-12-03 "GPU sleeping
  through the World".
  With spinners and contact events (2026-12-04, `scripts/sleep-cost.ts`, the showcase pile, nothing
  asleep, one clean run per size): spinners add no dispatch and nothing measurable. With every body
  reporting contacts, S4's held-pairs pass adds 2 dispatches and about 0.06 ms a step at 10,000 bodies,
  nothing measurable at 1,000 (docs/FINDINGS.md 2026-12-04 "defaultSleep adopts spinners").
- **On heightfields** (2026-12-04): spheres and capsules resting on a `World.addHeightfield` floor sleep,
  stay frozen, warm-wake and wake on contact, as on static meshes (`tests-gpu/world-sleeping.gpu.test.ts`).
- **Mostly asleep** (2026-12-04, `main` at `d6a03d8` plus the `ste-3332-s6-compaction` branch; measured,
  no API change). A step with a few awake islands costs what its roughly 100 dispatches cost: 1 awake of
  10,000 is 0.77× of the fully awake step with the default encoding. `World.create({ sleep: true,
  dispatch: { directPrimal: true } })` gives the same results to the bit and takes it to 0.55× (host time
  halves). 1 awake of 100,000 is 0.14× either way. M4 Max only. `scripts/sleep-profile.ts` measures it.
  docs/FINDINGS.md 2026-12-04 "Where a mostly-asleep step's time goes". Data flow is unchanged.

### Experimental SDF mode (new in 0.4.0; API may change)

`await world.enableSdfCollisions([{ body, field, scale?, rotation? }], params?, broadphase?)` installs SDF
collisions for allocated body slots. Unassigned boxes/spheres use
analytic fields. The spatial grid accepts optional `{ cellSize, maxPairs, autoGrow, maxPointsPerPair }`;
`maxPointsPerPair` (default 5, at most 20) bounds `cacheSize ≤ points−1` and `cacheSize + randomSamples ≤ points`;
World grows capacity after overflow unless `autoGrow: false`. Overflowing frames
remain incomplete; `adaptSdfCollisions()` can explicitly check/grow capacity.
GPU bounds, collision masks and joint exclusions select candidates;
contacts retain independent normals and identity-based warm starts.
`world.disableSdfCollisions()` restores normal collisions. Body additions/removals
require `await world.updateSdfCollisions(bindings?, broadphase?)` before the next
step/query. Omitted fields persist; replaced fields/recycled slots lose warm history.
`sdfCollisionsNeedUpdate`, `sdfCollisionCapacity`, and `sdfCollisionError` expose status. Contact events aggregate per pair; raycasts query SDF
surfaces, with at most 256 rays per call. Field rotation maps into the body principal frame. Explicit `massProperties: { mass, moments }` on body creation overrides dynamic proxy inertia; rendered geometry remains caller-owned. See [SDF World API](SDF_WORLD.md).

### Bodies

- `addBox({ size, position, rotation?, velocity?, angularVelocity?, density?, friction?, fixed?, gravityScale? })`
  and `addSphere({ radius, ... })` return a `Body` handle. Inputs are checked before a slot, an
  ID or a hull pin is taken: the initial state as `body.set` checks it (finite as f32, rotation
  nonzero and normalised; `null` is refused, omit the field instead), `size` and `radius`
  positive and finite as f32, `density` and `friction` finite and at least 0, `group` and
  `collidesWith` 32-bit masks. A hull's `position` and `rotation` are checked before they place it.
- `addHull({ points | shape, ... })` (0.2): a convex hull of points (a mesh's vertices), or a
  `shape` from `convexHull(points)` shared by many bodies (one GPU record per shape). `position`
  and `rotation` place the points' own frame; the body sits at the centre of mass on its
  principal axes. Hulls collide as hulls where the device allows a ninth storage buffer per stage
  (`world.hullsEnabled`), else as their bounding box: `recommendedLimits()` gives the renderer the
  limits to ask for. `BodyMesh` draws a shape's bodies with `bodies: shape` (`hullGeometry`).
- `addCapsule({ radius, halfLength, ... })` (2026-12-03, STE-3340): a capsule along its local y,
  `halfLength` (≥ 0, the half segment) plus `radius` at each end; fixed, kinematic or dynamic, with
  analytic mass and inertia. `body.size` is its bounding box `[2r, 2(halfLength + r), 2r]`. See
  [Capsules](#capsules) for what it collides with and what refuses it.
- `addCylinder({ radius, halfHeight, segments?, rolling?, ... })` and `addCone({ radius, halfHeight, segments?, ... })`
  (2026-12-10, STE-3288, source `main` at `630c33d`): **faceted** cylinders and cones, built as hulls and added
  through `addHull`'s path, so they are hull bodies (`body.shape === 'hull'`) in every way. Local y is the axis, as
  three.js `CylinderGeometry` and `ConeGeometry`: a cylinder is a prism on a regular `segments`-gon inscribed in
  `radius`, from `-halfHeight` to `+halfHeight`; a cone is a pyramid with that base at `-halfHeight` and its apex at
  `+halfHeight`. `segments` defaults to 16 and runs from 3 to the 32-vertex hull limit (`MAX_HULL_VERTICES`): 16 for
  a cylinder (two rings), 31 for a cone (a ring and the apex); outside that, or a radius or half height that is not
  positive and finite as f32, throws a `RangeError` naming the call before anything changes. **Mass and inertia are
  the hull's own**, the faceted prism's or pyramid's (exact for that solid, checked against closed forms in
  `tests/round-hulls.test.ts`), not the round solid's: a 16-sided cylinder has 2.6 % less volume, and so mass, than
  the round one. `position` places the middle of the height and `rotation` stays the caller's (the shapes are
  re-expressed in their axis frame: a regular polygon's in-plane moments are equal, so any frame about the axis is
  principal); a cylinder's body sits there, a cone's at its centre of mass, `halfHeight / 2` lower along its axis.
  **They inherit the hull limits**: native hull collision needs the ninth storage buffer (else bounding-box fallback,
  with the same one-time warning, and `requireHulls` refuses it). Only rolling treads support CCD against a fixed hull (STE-4474). Each call
  makes its own shape and GPU record; for many alike, `addHull({ shape: cylinderHull(r, h, n) })` (or `coneHull`,
  both exported from the package) shares one, and either shape can be a compound's hull part or a pool's shape.
  `World.describe` writes them as hulls (the spec has no cylinder or cone), and `BodyMesh` draws them as hulls
  (`bodies: shape` with a shared shape; `hullGeometry(body.hull)` for one). GPU cases in `tests-gpu/round-hulls.gpu.test.ts` (a cylinder rolling down a 20° slope, a cone at
  rest on its base, with the loose bounds stated in the file). No shader, binding or default changed in STE-3288.
- **Rolling cylinders** (2026-12-31, STE-4406, source `dab19765`). Use
  `world.addCylinder({ radius, halfHeight, rolling: true })` for a wheel. To share the geometry, use
  `const shape = cylinderHull(radius, halfHeight, 16, { rolling: true })` and `world.addHull({ shape, ... })`.
  The axle is local y. A cylinder lying across x can use `rotation: [0, 0, -Math.SQRT1_2, Math.SQRT1_2]`.
  The default stays faceted. Use the built-in collision and solve shaders. A standalone wheel requires
  native hulls (`world.hullsEnabled`). The [pickup](../examples/car-scene.ts) keeps its sphere fallback
  on eight-buffer devices. Queries, rendering and mass properties use the polygon. The bounds include
  the full diameter on x and z, even for an odd segment count.
  - **Convex faces, edges and rollers** (2026-12-31, STE-4474, source `f0ab72e9`). On a box or convex
    hull the solver clips the tread's finite line of support to the face. A wheel can overhang the
    face or touch at just one end. If the line misses, the nearest boundary edge between the cap
    planes can carry the tread. The centre must be outside the face and the axle less than 45° from
    its plane. Parallel rolling cylinders contact at the ends of their overlap. Skew rollers contact
    at the common perpendicular when it meets both finite axles. Cap contacts, deep overlaps with
    the centre inside the hull, and sphere or capsule pairs use the polygon.
  - **Compound parts** (STE-4474). Pass the same marked shape to
    `world.addCompound({ parts: [{ shape: 'hull', hull: shape }] })`. The geometry buffer carries
    the marker even without a native hull binding. A part can roll on another part, a standalone
    box or hull, a mesh or a heightfield. Both child indices distinguish the contact keys. The
    friction penalty uses the parent mass and the wheel's lever arm in the parent's inertia frame.
    It travels in the last unused word of the staged manifold. Try the
    [tilt bridge](../examples/car.html?road=bridge) for a hinged compound deck with a convex top.
  - **Static meshes and heightfields** (2026-12-31, STE-4471, source `034c8d57`). The same opt-in
    clips the finite line of support against each triangle. A normal slot keeps the two axial extremes
    and, if distinctly deeper, an interior point. If neither face supports the wheel on a convex ridge,
    the closest edge inside the cap planes can support one or both ends. Holes stay open. A cap-facing
    triangle (axle at 45° or more to its plane) uses the polygon test. CCD includes projected face
    crossings and radial sweeps against edges. It remains a speculative contact test, with the wheel
    orientation taken at the beginning of the step.
    Try [the mesh](../examples/car.html?road=mesh) or [the heightfield](../examples/car.html?road=heightfield)
    in the pickup. Both use the same sampled road profile. The default yard stays flat.
  - The first such body selects the tread variant of the hull narrowphase. The hull header's second
    `vec4u.w` is 1 for a rolling cylinder. No new binding or pass is needed. Tread keys use bit 29.
    Boxes and hulls use the sphere tag with `0x1000` plus `2 * face + end` (signed face on a box),
    `128 + end` on a second roller or `256 + 2 * edge + end` on a boundary. Compound hull pairs
    retain the marker in bit 12 and the endpoint code in the low nine bits of kind 3.
    Terrain keeps the source triangle in `feature >>> 5`, the face or edge in `feature & 7`, and
    the tread point in `feature & 24`
    (0 low, 8 high, 16 interior). On a matching pair and normal the two ends keep their previous
    forces as the triangle changes. The anchors follow the spinning wheel. With mass penalties
    enabled, the tangential rows share the effective mass at the tread. Friction still obeys the
    pair's Coulomb limit. See the [box](FINDINGS.md#rolling-cylinder-grip),
    [terrain](FINDINGS.md#rolling-cylinder-terrain) and [convex](FINDINGS.md#rolling-cylinder-convex) measurements.
  - `World.describe()` records `hulls[].rollingCylinder: true` in a [version 4 scene](SCENE_SPEC.md).
    `World.load`, body pools and snapshot compatibility checks preserve the distinction.
- A handle's `index` is its slot in the GPU buffer, for custom shaders. It's stable for the
  body's life (bodies are added at runtime, into a world that starts empty, so the solver's
  spatial reordering of an initial scene never applies).
- `body.set({ position?, rotation?, velocity?, angularVelocity? })` copies and validates the
  supplied fields (finite vectors; nonzero quaternions are normalized). Empty input is a no-op.
  Only supplied fields change; contacts start afresh. Migration: omitted fields now keep the
  body's current GPU state; pass every field to reset. Getters expose the last observation for
  each field, or its newer explicit assignment; a late read cannot erase a later assignment.
  `body.setFixed(fixed)` preserves the current GPU pose, changes mass/inertia and zeros velocity.
  `body.remove()` removes its joints, parks it far away and releases its slot. Absolute changes
  are batched into the next step or explicit read/raycast flush. A step flushes absolute fields,
  consumes movement targets, then applies impulses and persistent forces before solving.
- Kinematic bodies: `body.moveTo(position, rotation?)` on a fixed body slides from its actual
  GPU pose over the next update's steps (one step for a bare `step`), pushing and carrying what
  it touches. An omitted rotation keeps its GPU orientation. Reads and raycasts never consume a
  pending target. Retargeting starts at the current pose; arrival snaps the pose and zeros
  velocity after the final movement step. Dynamic `moveTo` sets the supplied pose fields instead.
  A fixed body given a velocity with `set` keeps moving (a conveyor). Only active move commands
  use the bounded command compute pass; worlds without commands dispatch no extra pass.
  Known limit (2026-12-05, STE-3761, [FINDINGS](FINDINGS.md) "A rider left behind on a reversing platform"): at the
  default settings a body riding a platform that reverses can be left behind: once it is slower than 0.1 m/s it keeps
  its speed while the platform turns away, and slides off. In the measured scene (`scripts/rider-reversal.ts`) 40
  iterations (`WorldOptions.iterations` or `world.iterations`), or `startAtRest` off, avoids it; what either costs
  elsewhere is not measured. Until 2026-12-06 `startAtRest` was not a World option and was reached only as
  `world.solver.params.startAtRest` (GpuSolver3D's parameter, on by default, read each step); since STE-3773 it is
  `WorldOptions.startAtRest` ([Start at rest](#start-at-rest-world-option--2026-12-06-ste-3773)). Since 2026-12-05
  (STE-3761, branch `ste-3761-moving-support`) `WorldOptions.startAtRestMovingSupport: true` avoids it with
  `startAtRest` kept on: a body touching a fixed body that moves this step is not started at rest, and the same rider
  stays within 0.0856 m of a Coulomb block, as with `startAtRest` off; still scenes are byte-identical and the 110k
  ring costs 1.004× ([Moving support](#moving-support-opt-in--2026-12-05-ste-3761)). Since 2026-12-08 (STE-3773) it is
  on by default in the World; `startAtRestMovingSupport: false` is the way back.
- Collision groups (0.2): `group` and `collidesWith` bitmasks (32 groups) on a body, or
  `body.setCollisionGroups(group, collidesWith)` later; two bodies collide when each is in a group
  the other collides with (default: group 1, colliding with all). The broadphase reads them from a
  buffer of their own (`GpuSolver3D.setFilters`), not the body record, which has no spare word.
  Raycasts take `collidesWith` too.
- Pushing (0.2): `body.applyImpulse(J, point?)` and `applyAngularImpulse(L)` act at the next
  step; `applyForce(F, point?)` and `applyTorque(T)` act every step until `clearForces()`.
  Repeated calls add to the stored force instead of replacing it, and it persists across steps
  (an engine that applies a force for one step needs `clearForces()` each frame here). The
  `point` is a fixed world-space position that does not follow the body as it moves, so a
  thruster attached to the body needs a fresh point from a readback. A
  small compute pass over the body buffer (`src/lib/push.ts`) turns each body's pushes, summed on
  the CPU, into Δv = J/m and Δω = I⁻¹ r × J with the mass, moments and pose the GPU holds, so a
  point is exact even though the CPU's poses are a readback old. (The solver's implicit step
  loses about 0.1% of a spin per step.)
- Reading back: `await world.read()` refreshes a snapshot, after which `body.position`,
  `body.rotation` and `body.velocity` are plain arrays as of that readback. Readback is async
  and costs a buffer copy, so it's explicit. A `world.readbackEvery` option keeps a snapshot
  refreshed automatically for gameplay that needs recent poses.
- Tracked readback (0.2): `world.read(bodies)` copies only those bodies' records (160 bytes
  each; runs of neighbouring slots in one copy) into a small staging buffer, where a full read
  is 16 MB at 100k bodies. The rest keep their last readback: each body remembers when it was
  last read, not the world. One read runs at a time: a `read(bodies)` call while one is in
  flight gets that read when it holds every body asked for as written by then; otherwise it
  waits for it and then reads them itself, so after it resolves those bodies are read. (Before
  the 2026-10-31 fix it returned the read in flight, which might not hold them.)
  Which step a read shows (2026-12-04, STE-3332, `tests-gpu/world-read.gpu.test.ts`): `{ step }` is
  the last step submitted before the call, and the data is the GPU's after that step, never older
  (a read in flight is joined only when no step came between). A step the overflow guard held (see
  contact storage above) is counted in `{ step }` but moved nothing, so in a loop that never yields
  poses can read unchanged across hundreds of steps: `world.contactStorage.heldSteps` counts them
  (a 10,000-body pour stepped 300 at a time without yielding held 254, 300, 266 and 300 of its first
  four batches). Yield (await something) while a scene outgrows its storage, or size it up front.
  `world.track(bodies)` (null: all) points `readbackEvery` at a subset,
  the player and what's near it, say.
- `body.gravityScale` reads its authored multiplier; `body.setGravityScale(s)` queues it for
  the next step. It changes gravity only, not forces/wind, mass or fixed-body motion. Reset and
  disable retain it; each pool lease starts from its template. Removed/reused slots cannot leak
  a prior body's scale. The [per-body gravity contract](#per-body-gravity-scale)
  gives validation, capability and device limits.


`read()` returns `{ step }`, the submitted simulation step at its copy boundary (not a
capture of subsequent commands). In-flight reads coalesce only at the same submitted step
and when their bodies/writes cover the request. Newer per-field assignments survive late reads.
All World methods accepting body handles reject handles from another World.

### Debug render — 2026-12-10, STE-3288

`new DebugColliders(world, options?)` ([`src/lib/debug-colliders.ts`](../src/lib/debug-colliders.ts)) is a
`THREE.LineSegments` of every collider's outline in world coordinates, as Rapier's debug render. Add it to a scene and
call `update()` once a frame (or after each `world.read()`):

```ts
import { DebugColliders } from 'three-avbd';

const debug = new DebugColliders(world, { color: 0x35e0c0, include: ['box', 'hull', 'compound'] });
scene.add(debug);
// in the loop, after world.update(dt):
debug.update();
// when done:
debug.dispose(); // frees its geometry and material and leaves the scene
```

- **What it draws**, per body, in the body's own frame (made once per shape and cached; bodies sharing a hull,
  compound shape, mesh or heightfield share it): a box's 12 edges (24 vertices); a sphere's three great circles
  (6 × `segments`); a capsule's end rings, four sides and two half circles over each end (8 + 8 × `segments`); a
  hull's edges (2 each); a compound's parts placed in the body's frame; a static mesh's cooked triangle edges, each
  once; a heightfield's triangle edges over its solid cells (holes leave their own edges out). A hull is drawn as a
  hull on a device where it collides as its bounding box (`world.hullsEnabled` false).
- **Poses** are `body.position` and `body.rotation`: the last readback, or as set since. `update()` reads no GPU
  buffer and starts no readback, so without `world.read()` or `readbackEvery` the lines stay where the bodies were
  last observed (BodyMesh draws from the GPU buffer and does not lag). Not drawn between steps (`interpolate`).
- **Lifecycle**: each `update()` walks `world.bodies`, so bodies added since appear and removed ones go; disabled
  bodies are left out unless `includeDisabled: true`; a destroyed World draws nothing. The position buffer grows by
  doubling (a new geometry; the old one is disposed). `dispose()` is idempotent and makes `update()` a no-op.
- **Options**: `color` (default `0x35e0c0`; later through `debug.material.color`), `include` (a list of `body.shape`
  values or a test, read at every update; default every body), `includeDisabled` (default false), `segments` (an even
  integer, 4 to 256, per full circle; default 16). `vertexCount` and `bodyCount` report the last update.
- **Cost**: CPU work and an upload proportional to the vertices each update; a heightfield draws about 6 vertices a
  sample (a 1025 × 1025 grid is about 6.3 million). Debug only. It touches nothing in the solver: no shader, buffer
  or default changes (`tests/debug-colliders.test.ts`, CPU, on a fake device).

### Queries (0.2)

- `await world.raycast(origin, direction, { maxDistance?, ignore? })` gives the first body along
  a ray and where: `{ body, distance, point, normal }`, or null. `world.raycasts(rays)` casts many
  at once (up to 65,535). Against boxes, spheres, capsules and hulls (as they collide), where the GPU has
  them after the steps taken so far; the answer comes back a frame or two later, like a readback.
- Ray results retain the queried body handle even if its slot is reused or the world is
  destroyed while the query is pending; they never resolve to its replacement. `ignore`
  accepts only handles from this World; removed handles do not exclude replacement bodies. Reads and rays do not consume pending `moveTo` targets.
- On the GPU (`src/avbd3d/gpu/raycast.ts`): every ray against every body, the nearest hit per ray by an
  atomic minimum on the distance's bits, ties to the lowest body index, then the normal. Brute
  force, so the cost grows with rays × bodies; a pass through the broadphase grid can come later.
  `ignore` (up to 16 bodies) lets a ray start inside its caster.
- Rays pass through particles (`addParticles`): they hit rigid bodies only (2026-12-03, D1-7).

### Query snapshots — 2026-12-03, STE-3344

Source: `src/lib/query-snapshot.ts`, `src/queries/snapshot/`, `World.querySnapshot`
(this branch, 2026-12-03). Resolves roadmap AD-6 option A ([FEATURE_PARITY_ROADMAP](FEATURE_PARITY_ROADMAP.md#ad-6-query-contract-the-requested-decision));
option B (batched GPU queries, Q2) is not built. Gameplay and character-controller code needs
answers now; the GPU cannot give them synchronously, so the contract is a **snapshot**, never
called current:

```ts
const snap = await world.querySnapshot({ maxAge: 4 });   // one read(), then a CPU copy
const hit = snap.raycast({ origin, direction, maxDistance: 20 });          // closest, or null
const all = snap.raycastAll(ray, { maxResults: 16 });                      // { hits, complete }
const near = snap.overlap({ type: 'capsule', radius: 0.4, height: 1 }, { position, rotation });
const toi = snap.sweep({ type: 'sphere', radius: 0.3 }, { position }, direction, 5);
const nearest = snap.closestPoint(point, { maxDistance: 3 });
snap.step; snap.age(world); snap.dispose();
```

```mermaid
flowchart LR
  World -->|read: 160 B a body, stamped step| Poses[Poses and shapes]
  Poses --> Build[Per body: kernel encode, world box]
  Build --> BVH[Body BVH, built once]
  BVH --> Rays[raycast / raycastAll]
  BVH --> GJK[GJK on convex cores]
  GJK --> Others[overlap / sweep / closestPoint]
```

- **What it covers.** Boxes, spheres, capsules (2026-12-03, STE-3344: the capsule kernel; before
  it a World holding a capsule threw) and hulls, fixed (including bodies moved with `moveTo`: the
  read has their pose), kinematic and dynamic, enabled bodies only, with the same collision-group
  filter as `World.raycast` (`collidesWith` against the body's group; `ignore` by handle). Hulls
  are their bounding box when the device collides them that way (`World.hullsEnabled` false), as
  the GPU does. **Particles are excluded** (rays pass through them, as `World.raycast` does).
  Sensors are included, as in `World.raycast`. SDF worlds throw: their collision shapes are not
  these. Compound shapes do not exist yet; `subshape` exists for cooked meshes only ([below](#cooked-meshes-in-queries--2026-12-03-ste-3343-wc-7)).
  (Since 2026-12-04, WC-10 slice 3b: compounds are answered through their parts, with `subshape` the part: see
  [Compounds drawn and queried](#compounds-drawn-and-queried-wc-10-slice-3b-2026-12-04-ste-3343).)
- **Reading.** `querySnapshot` calls `read()` (all bodies, or `{ bodies }`: only those), so
  `snap.step` is that read's `{ step }` stamp, a read in flight with the same coverage is shared,
  and the poses are the GPU's at that step, not CPU assignments made since. A body added or
  written after the read began is not in it. The result is a copy: later steps change nothing in it.
- **Staleness.** `snap.age(world)` is the steps run since `snap.step`. `maxAge` (steps, default
  never) makes every query throw `QuerySnapshotStaleError` once the world is more than that far
  past. Take a new snapshot when it does; there is no automatic refresh (the roadmap's
  `querySnapshotEvery` is not built) and no region read (`{ bodies }` only).
- **Results** are frozen plain values: `body` (the handle as captured, so it resolves after
  removal: check `body.alive`), `bodyId` (never reused), `step`, then per query: `distance`,
  `point`, `normal` (a ray from inside a body: distance 0, normal `-direction`); sweeps add
  `fraction` and `startedOverlapping`; closest points add `inside` (then `point` is the query
  point, `distance` 0, `normal` the nearest surface's outward normal). Lists are
  `{ hits, complete }`.
- **Capacity.** `maxResults` (default 256, at most 65,536) is fixed at creation; a call may ask for
  fewer. A list that would be longer is cut and `complete` is `false`: `raycastAll` keeps the
  nearest, `overlap` keeps an unspecified but deterministic few (it stops early; hits come back
  in slot order).
- **Query shapes.** Overlap takes `sphere`, `box` (full widths, as `addBox`) and `capsule`
  (`radius`, `height` = distance between the cap centres, along local y) at a pose (`position`,
  `rotation` x y z w); sweep takes sphere and capsule, translation only, `direction` of any
  length, `maxDistance` finite. A sweep returns the first body, the touch point on its surface
  and its normal toward the shape; a shape that already touches or overlaps a body hits it at
  distance 0 with `startedOverlapping` (normal `-direction` when the shape's core is inside).
  Touching counts as overlapping.
- **How.** A BVH over the bodies' world boxes (median splits, built once); rays use per-shape
  kernels (slabs, quadratic, face planes: the planes of the GPU raycast, so a hull's result is
  as the GPU's); overlap, sweep and closest point run GJK on the convex cores (a sphere is a point,
  a capsule a segment, grown by their radius), sweeps by conservative advancement along the
  closest-point normal (at most 64 steps; a grazing sweep that has not converged is a hit if the
  gap is under 1e-6, else a miss). Everything is f64 over the f32 read; touch tolerance 1e-9.
  A capsule body ([`capsule.ts`](../src/queries/snapshot/capsule.ts), STE-3344) is its segment
  (`params[0]` the half segment `h`, from `size = [2r, 2(h + r), 2r]`) grown by its radius `r`, so
  it needs nothing of GJK beyond a segment's support point; its ray is the first valid root of the
  cylinder's side (`|y| <= h`) and the two end balls (their outer halves), starting inside when
  within `r` of the segment (distance 0, normal `-direction`); its closest-point normal from
  inside points away from the segment; and its world box is the exact `|R_k,y| h + r` about its
  position (a kernel's optional `worldBounds`: the turned bounding box of the cylinder is looser
  on almost every axis once the capsule leans, measured 1,470 of 1,500 axes by more than 1e-3).
  Capsules and native hulls share a World since 2026-12-30 (STE-4440, see [Capsules](#capsules)), so a snapshot can hold
  both; the query shapes are still sphere, box and capsule (there is no hull query shape).
- **A new world shape needs its snapshot kernel before it counts as supported.** Add one file
  beside [`box.ts`](../src/queries/snapshot/box.ts) implementing `ShapeKernel`
  ([`data.ts`](../src/queries/snapshot/data.ts): `encode`, `localBounds`, `support`, `ray`,
  `exitNormal`, and optionally `worldBounds` for a shape tighter than its turned local box) and one entry in the table in [`kernels.ts`](../src/queries/snapshot/kernels.ts);
  until then `querySnapshot` throws for a world holding that shape rather than leave it out. Add
  the shape to the random worlds in `tests/helpers/query-worlds.ts` so every query kind is checked
  against the brute-force reference.
- **Costs** (2026-12-03, `scripts/bench-query-snapshot.ts`, M4 Max, one thread; tracking numbers,
  no claim for an M1 or a GTX 1080). 10,000 random boxes, spheres and hulls: building the snapshot
  0.88 µs a body (8.8 ms; 1.5 µs a body at 1,000); a query 1.2 to 6.0 µs (closest ray 3.7,
  `raycastAll` 6.0, overlap 1.2 to 2.2, sweep 3.0 to 4.6, closest point 3.5), so 10,000 queries
  take 12 to 60 ms. `World.querySnapshot` of 10,000 boxes and spheres on Dawn: 5.1 ms, of which
  the read was 0.4 ms on an idle device (it also waits for steps still queued). The read is
  160 B a body today (1.6 MB for 10,000); the roadmap's compact pose read (B2) would cut it. A
  query that finds nothing allocates nothing; a hit allocates its frozen result and two vectors
  (about 320 B). Worlds of one shape, 10,000 bodies, the same queries (µs, box / sphere / capsule,
  2026-12-03): build per body 0.45 / 0.46 / 0.52; closest ray 2.89 / 3.02 / 2.94; `raycastAll`
  5.12 / 4.17 / 4.17; overlap sphere 1.55 / 1.30 / 1.20, capsule 1.26 / 0.94 / 0.89; sweep sphere
  2.99 / 1.96 / 2.03, capsule 4.51 / 2.86 / 3.06; closest point 3.11 / 2.06 / 2.24 (other workers
  were using the machine: load average about 6). See [FINDINGS](FINDINGS.md#2026-12-03--query-snapshot-costs-ste-3344).
- **Agreement.** `tests/query-snapshot.test.ts` checks every query kind against independent
  brute-force code (`tests/helpers/query-reference.ts`: triangle meshes, Möller-Trumbore, the
  separating axis theorem, exact point and segment to triangle distances, sampled and bisected
  sweeps) on random worlds, and `tests-gpu/query-snapshot.gpu.test.ts` checks a settled pile
  against the GPU's own `raycasts` at the same step. Counts and tolerances are in the test output.
  Capsule bodies have their own f64 oracles (`tests/helpers/capsule-reference.ts`: point and
  segment-segment distances, segment-box distance by convex search, rays and sweeps as the first
  time a convex distance falls to the radius sum; no GJK) in `tests/query-snapshot-capsule.test.ts`:
  over 700 rays (random, along the axis, from inside, tangent, at the cap junction, across), over
  300 overlaps and 300 sweeps per query shape, 780 closest points, parallel capsules, `h = 0`
  against the sphere kernel, and a 1,500-body world; the GPU test steps dynamic capsules, boxes and
  spheres and checks the snapshot against a body readback and the GPU's rays.

### Cooked meshes in queries — 2026-12-03, STE-3343 (WC-7)

Source: `main` at `9c8c62b` plus this branch. CPU only: no shader, solver, buffer or `ref/` change, and the
existing snapshot and `StaticQueryScene` results are unchanged (their tests pass unedited). The design is
[WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §6 and §10 (WC-7); departures are in its progress notes.

```mermaid
flowchart LR
  Input[positions, indices] -->|cookTriangleMesh, once| Cook[CookedMesh: typed arrays + BVH]
  Cook -.->|WC-4: copy into the geometry buffer| GPU[GPU geometry path, not built yet]
  Cook -->|referenced, never copied| Kernel[snapshot mesh kernel: mesh.ts]
  Cook -->|addCookedMesh: world vertices only| Scene[StaticQueryScene: cooked-geometry.ts]
  Kernel --> Snap[QuerySnapshot: one body BVH entry per mesh]
  Snap --> Q1[raycast / raycastAll / overlap / sweep / closestPoint]
```

- **Snapshot kernel** ([`mesh.ts`](../src/queries/snapshot/mesh.ts)). A body whose handle has `shape: 'mesh'` and
  `mesh: CookedMesh` is a snapshot body like any other; the snapshot's body BVH holds the mesh's world box once and
  the kernel turns each query into the cook's frame and walks the cook's BVH (f32 boxes rounded outward, so nothing
  is culled that touches), in f64 on the f32 vertices as stored. Overlap, sweep and closest point run the
  snapshot's own GJK between the query shape and each candidate triangle (a three-point support set), sweeps by the
  same conservative advancement. A mesh has no convex core: `ShapeKernel` gains the optional `concave` operations
  (`overlap`, `sweep`, `closest`) and `subshapes`, which the snapshot calls instead of `support` and GJK; a mesh's
  `support` throws. Every other kernel is untouched.
- **Registering a mesh body (what `addStaticMesh` must do).** Put the handle in `handles` with `shape: 'mesh'`,
  `mesh: <the CookedMesh>` (one cook may serve many bodies and snapshots), `group`, `id` as for any body; its pose is
  the cook's frame, `cookedMeshPose(cook, position, rotation)` = the geometry origin's `position` and `rotation`
  turned into the body at the box centre (`position + R · cook.center`, then `rotation`): exactly the pose the GPU
  body must have, so `read()`'s pose is already that. `SnapshotShapeSource.mesh` carries the cook; `size` is not read.
  **Done 2026-12-03 (STE-3343, with WC-4's merge):** `World.addStaticMesh` keeps the cook on the body
  (`StaticMeshInfo.cooked`) and `QuerySnapshot` passes it as the source's `mesh`, so `world.querySnapshot()`
  answers rays, overlaps, sweeps and closest points on static mesh bodies, with `subshape`.
  The cook is never modified or copied by a snapshot.
- **Results** gain `subshape` on a mesh body only (absent, not `null`, on every other body, so existing results are
  byte-identical): the **input** triangle index (`CookedMesh.sourceTriangle`, the index into the geometry the cook was
  given). Overlap reports a touched triangle (the first the walk finds, not the lowest); ray, sweep and closest point the
  triangle of the nearest hit, ties (exactly equal distance) to the lower input index.
- **Sides** (a mesh is a surface and has no inside):

  | Query | Back faces | Notes |
  |---|---|---|
  | `raycast`, `raycastAll` | not hit (one-sided), unless the cook was `doubleSided` | normal = the face normal, flipped toward the ray on a double-sided hit; never "from inside" (no `-direction` normal); a ray starting on a front face hits it at distance 0; a ray in a triangle's plane, or within 1e-14 (of the angle) of it, passes it; a hit counts when the point is within 1e-9 (barycentric) of the triangle, so no ray leaks through a seam; `raycastAll` lists a mesh once (its nearest hit), as for every body |
  | `sweep` | a triangle is skipped when `direction · normal > 1e-9` (leaving a face, or crossing it from behind), unless double-sided | every other triangle is hit from whichever side the shape reaches it; a shape already touching or overlapping one hits it at distance 0 with `startedOverlapping`, from either side; normal = from the touched point to the shape (`-direction` only if the shape's core lies on a triangle) |
  | `overlap` | side-independent | touching counts |
  | `closestPoint` | side-independent | `inside` is always `false`; `distance` 0 on the surface (normal: the face normal); otherwise the normal runs from the nearest point to the query point, whichever side |

- **`StaticQueryScene.addCookedMesh(cook, { position?, rotation?, group?, collidesWith? })`** adopts a cooked mesh
  instead of building a `TriangleBvh` of its own ([`cooked-geometry.ts`](../src/queries/cooked-geometry.ts)): the
  cook's arrays and tree are referenced, only the world-space f64 vertices (24 B each, about half a triangle's
  worth) are made. `placement` is the one `addMesh` takes (a point `p` of the cook's input frame lands at
  `position + rotate(rotation, p)`). Surfaces stay double-sided and `triangle` is the input index, as for `addMesh`.
  `cookTriangleMesh`, `CookedMesh` and the cook's option and report types are exported from `three-avbd/queries`
  for it.
  **"Identical" means** (tested, `tests/cooked-scene.test.ts`): for the same triangles, a scene that adopted the
  cook and one that built them itself return `deepStrictEqual` results for `raycast`, `overlapSphere`,
  `overlapCapsule`, `sweepSphere` and `sweepCapsule`, bit for bit, same hit order, same `complete`, and exact ties
  (equal distances, rays through shared vertices and edges, `maxResults` cut-offs) go to the same lower input
  triangle, because every query already orders by (mesh id, triangle id). `stats` (nodes visited, triangles tested)
  differs: the trees differ. Not promised: a capsule sweep that ends `indeterminate` could depend on the tree (none
  occurred). "The same triangles" needs input the cook reproduces exactly (the tests use multiples of 1/64 with
  `weld: 0`): a cook welds, drops degenerates and duplicates, and stores f32 vertices relative to its box centre,
  so for arbitrary input it holds the triangles the GPU will see, to f32 rounding.
- **Costs** (2026-12-03, [`mesh-queries-2026-12-03.json`](measurements/mesh-queries-2026-12-03.json), from
  [`scripts/mesh-queries-measure.ts`](../scripts/mesh-queries-measure.ts); M4 Max, Node 25, one thread; **other
  sessions were using the machine: load average 4.8 over the previous minute at the start (15.6 and 18.4 over 5 and 15
  minutes), so the minimum of the runs is the better figure**; tracking numbers, no claim for an M1 or a GTX 1080).
  Terrain-like grids, builds the best of 3, queries the mean of 3,000 (best of three passes):

  | Triangles | Own `addMesh` | `cookTriangleMesh` + `addCookedMesh` | Heap a triangle, own / cooked |
  |---|---|---|---|
  | 20,000 | 58 ms | 40 + 2 = 42 ms | (noise at this size) |
  | 199,712 | 591 ms | 97 + 11 = 108 ms | 154 B / 56 B |
  | 999,698 | 3,275 ms | 570 + 39 = 609 ms | 150 B / 56 B |

  | Query, µs | 20k own / cooked | 200k own / cooked | 1M own / cooked | snapshot kernel at 1M |
  |---|---|---|---|---|
  | downward ray | 5.5 / 2.9 | 7.7 / 3.6 | 9.4 / 3.8 | 1.2 |
  | 0.5 m sphere overlap | 17 / 10.3 | 20.8 / 11.8 | 23.1 / 11.9 | 0.9 |
  | 0.3 m sphere sweep of 4 m | 26 / 15.8 | 31 / 18.1 | 36 / 18.6 | 3.1 |

  The snapshot's mesh kernel at 1M triangles: box overlap 0.86, capsule overlap 0.82, capsule sweep 5.2, closest
  point 1.7 µs. Not profiled: the scene's queries are slower than the snapshot's probably because each candidate
  allocates its world triangle and runs the scene's own triangle code, and the adopted path is faster than the scene's
  own probably because the cook's leaves hold at most 4 triangles (the scene's own, 8).
- **Agreement** (`tests/mesh-queries.test.ts`, `tests/mesh-queries-mixed.test.ts`; independent f64 brute force over
  every triangle, `tests/helpers/mesh-reference.ts`): a flat grid, bumpy terrain, a closed room, a rough sphere and
  the sphere double-sided (five meshes), each at three rigid poses (none, translated, turned and 480 m away): 300
  rays per pose and mesh (4,500 drawn, 4,297 compared: the 203 near-parallel rays at 480 m are numerically
  undecidable and skipped; degenerate ones through vertices, along edges, in a face plane, from inside, 750 of each
  kind), 4,500 overlaps each of sphere, box and capsule, 1,500 sweeps each of sphere and capsule (100 per pose and
  mesh: the budget of the oracle's convex-function search), and 4,500 closest points; and in a snapshot of boxes,
  spheres, capsules, hulls and a mesh, 420 rays, 1,200 overlaps, 1,200 sweeps and 1,200 closest points against the
  nearest across kinds. Worst measured: ray distance 6.95e-12 (bound 1e-9), sweep time of impact 3.2e-9 (bound
  1e-6), closest distance 4.7e-14 and point 6.3e-13 (bounds 1e-9, 1e-8), overlap sets exact outside a 1e-7 touching
  band. Bounds were stated before the first run; the full list is in the test headers and the design note.

### Contact events (0.2)

- `reportContacts: true` on a body (or `body.reportContacts = true` later) and
  `world.onContact(cb)`: `{ type: 'begin' | 'end', a, b, point, normal, impulse, step }` when it
  starts or stops touching another body. A begin says where (the contact points' average), the
  normal (from b towards a) and how hard (the normal impulse of the step they met in: a landing's
  is about m·v), for sounds, damage and triggers. With CCD on (2026-12-04, WC-13 slice 3) a
  speculative contact is not touching, and (since STE-3732, 2026-12-04) a begin's impulse also holds the pair's
  speculative pushes since its last closed step; see [Continuous collision](#continuous-collision-first-slice-wc-12-2026-12-04-ste-3343).
- On the GPU (`src/lib/contacts.ts`), after each step with touch reporting, the step's pairs
  with a reporting body go into a hash set, and are checked against last step's set; only the
  changes are written out for this stream. The queue keeps changes between reads up to its
  capacity. The events come back with the next readback
  (`read()` or `readbackEvery`), in step order. `maxContactPairs` (default 8192) sizes the sets
  and `maxContactEvents` (4096) the events kept between readbacks; `world.droppedContactEvents`
  counts event-buffer loss and events suppressed because an identity is no longer available.
- `body.id` is a readonly lifetime identity, unique within its World, monotonically allocated
  from 1 through `0x7fffffff`, never reused; exhaustion throws instead of wrapping. Bit 31 of
  the contact watch word is reserved for reporting. `body.index` remains the reusable GPU slot.
  Pair sets and event payloads use lifetime IDs, including non-reporting partners. Replacing
  a body against the same partner produces end then begin in that step. Event ordering is by
  step, with ends before begins and force samples last, and within each kind by the bodies' ids, `a.id` then `b.id`
  (**behaviour change, 2026-12-06, STE-3772**: until then the order within either kind was the
  order the GPU stored them in, which is thread timing's, so two identical runs could deliver one
  step's events differently: 19 of 19 later runs of 64 boxes landing together differed from the
  first. The read sorts them, CPU side only; no shader, buffer or pass changed. Code that relied
  on the stored order within a step sees another order; roll back by reverting that commit.
  Source: `ContactWatch.read` in `src/lib/contacts.ts`, `tests-gpu/contact-event-order.gpu.test.ts`,
  headless Dawn on an M4 Max). Delivery captures
  the event handles and listeners before callbacks run, so listener/body mutations affect
  subsequent batches.
- Removed identities are retained for up to eight generations per slot. A read drains only
  identities removed before its submitted step: the next step must first compare the previous
  active pair table and emit ends. A read without that intervening step cannot drain them.
  When churn exceeds the bound, unverifiable events are suppressed and counted individually
  in `droppedContactEvents`; no event is attached to a replacement. This is bounded reporting,
  not lossless event history. Worlds with no reporting bodies add no contact readback.
- Contact set overflow: more pairs touching reporting bodies at once than a set holds (about
  twice `maxContactPairs`) is counted in `world.contactSetOverflows` (readbacks that found a set
  had overflowed since the one before). Touch events in such a window are unreliable. A pair left out
  of a set reads as beginning again, or as ending. The world then resizes the sets before the
  next step, up to the solver's pair capacity (`solver.manifoldCapacity`, the most pairs a step
  can hold) and the device's storage-binding limit; at that bound the overflow stays counted.
  The resize is not lossless: the new sets start empty, so pairs already touching begin again
  and a pair that stops touching at that step reports no end. Unread events of the replaced
  sets are delivered with the next readback, before the new ones.
- Begin-impulse threshold (opt-in, 2026-12-10, STE-3288): `minContactImpulse` (N·s, default 0) on a
  body's options, a pool template, `addStaticMesh` or `addHeightfield`, or `body.minContactImpulse` later. A begin
  whose impulse is below its pair's threshold is not delivered, and neither is that pair's next end; the threshold is
  the lower one of the pair's reporting bodies (either one's lets it through). It measures the landing.
  For continuous load, see `onContactForce` below. Data flow: GPU event pass → readback → `orderedEvents` →
  `ImpactFilter` (`src/lib/contacts.ts`, host only) → listeners. Nothing on the GPU changes and nothing more is read
  back, so held-back events still take room in `maxContactEvents`. A begin at the threshold exactly is delivered; a
  sensor's begin carries no impulse (0 N·s), so a threshold above 0 holds all of a sensor's back. Limits: the held
  pairs are host state that `World.save` does not hold, so after `World.restore` a pair held back before the snapshot
  reports its end; a watch that grows starts its sets afresh, and a pair held back then re-begins with a resting
  impulse. Tests: `tests/contact-min-impulse.test.ts`, `tests-gpu/contact-min-impulse.gpu.test.ts` (a 2 cm tap
  held back with its end under 2 N·s, a 1.25 m drop at about 5 N·s reported; headless Dawn, M4 Max).
- Particle contacts are never reported (2026-12-03, D1-7): `onContact` events are between bodies
  only, and a reporting body touched by particles reports its contacts with bodies as before. In
  a World with `maxParticles` the watch covers the whole body buffer (`solver.bodyCapacity`, the
  particle region included) and particle slots keep the word 0, so a pair with a particle is never
  watched, and nothing is read past the watch (`tests-gpu/world-particles.gpu.test.ts`).

#### Contact forces and event lifecycle

STE-3333, 2027-01-01 · WebGPU 3D `World` · [Force plate example](../examples/force-plate-scene.ts)

Use `onContact` to hear a landing and `onContactForce` to weigh what stays on the plate.
The two subscriptions are independent. A threshold on either body enables sampling for the pair.

```ts
plate.contactForceThreshold = 0
const stop = world.onContactForce(e => {
  if (e.a !== plate && e.b !== plate) return
  const down = (e.a === plate ? -1 : 1) * e.forceOnA[1] // y up
  console.log(e.step, down, e.point)
})
world.step()
await world.read([]) // drain events without reading poses
stop()
plate.contactForceThreshold = null
```

- Set `contactForceThreshold` at creation (including pool templates, static meshes and
  heightfields) or on a live body. `null` is off and the default. Zero reports any positive
  normal load. Other values must remain positive and finite as f32. The GPU compares the sum
  with the lower enabled threshold, inclusively, **on each solved step**. Changing it affects
  future steps. A sustained load can produce a record every step even with no new begin.
  `reportContacts` and `minContactImpulse` only govern begins and ends.
- A `ContactForceEvent` carries `type: 'force'`, `a`, `b` and `step`. The scalar `force` sums
  compressive normal loads over all points and patches of this rigid pair. `forceOnA` sums
  the corresponding vectors in world axes. The reaction on B is its negative. Opposing
  normals can cancel in the vector. Friction and joint forces are excluded. `point` is the
  load-weighted mean of the world contact points on A. `impulse` is `force * dt` at that
  step. Use scene force and impulse units (N and N·s for metres, kilograms and seconds).
- A speculative CCD push counts once, on the step that applied it. A later begin can
  include that same impulse in the impact total. Use one stream for the total. SDF contacts
  use the original solver rows before touch points are combined. Particles can transmit
  weight through a rigid body but never appear as event endpoints.
- For a mesh, heightfield or compound, several patches can touch at once. The touch
  pass selects a single closed patch for the begin and keeps one entry for the eventual
  end. It compares the point, impulse and normal words in the order used for delivery.
  This adds one dispatch when geometry and touch reporting are both active and reuses
  the touch set. It leaves room in the queue for a separate load summed over all patches.

The table assumes touch reporting enabled, no begin filter and room in the event queue
unless the row says otherwise. All callbacks run on readback in the order given above.

| Change | Begin | End | Force | Sensor overlap |
| --- | --- | --- | --- | --- |
| Disable, then re-enable | New begin if touching after re-enable | On the next detection step while disabled | None while disabled | Same transitions, zero impulse |
| Reset with the same ID | Only on new contact | Only when contact ceases | Fresh solve, threshold retained | Staying inside keeps the same overlap |
| Convert to a sensor | Only on a new overlap | When the overlap ends | None while either endpoint is a sensor | A continuing overlap keeps its IDs |
| Sleep and wake | No repeat on warm wake | Once separated | No replays while held asleep, resumes on solve | Existing overlaps held while asleep |
| Remove and reuse a slot | New ID can begin | Old ID ends first on the next step | Unread records retain the old ID within the retention bound | Old overlap ends separately from any new one |
| Event queue full | Excess lost | Excess lost | Excess lost | Same shared capacity |
| Touch set full | Missing or repeated begins possible | Missing or spurious ends possible | Independent of touch set size | Same risks as touch |
| Touch set grows | Still touching begins again | Old pair leaving at resize can miss its end | Unread records survive, new samples use the same thresholds | Starts from empty sets |
| Save and restore | Saved pairs retained | Saved pairs retained | Matching thresholds required, unread samples restored | Saved flags and overlap sets restored |

`maxContactEvents` covers **all three** event kinds between reads. Force samples from an
earlier step can exhaust space for later touch events. Check `droppedContactEvents`, read
more often or increase the budget. `contactSetOverflows` tracks a separate limit on touch
sets. A fixed world counts overflows and never grows the sets. If the solver itself signals
overflow or holds a step, or iterations are zero, no force is reported for that step.

In [contacts.ts](../src/lib/contacts.ts), two optional compute dispatches group manifolds
by rigid pair and reduce their rows into the existing 48-byte event queue. The pass needs
eight storage bindings and a uniform, with no additional readback. It uses eight bytes per
body slot (including particle capacity, minimum four slots) plus eight per manifold slot.
Adaptive worlds allocate this storage on first use. Enabling it seeds both ID and
threshold tables with two writes for the whole slot range. Subsequent edits upload
only changed runs of slots. No edits means no table uploads that step. In a fixed world set
`storage.contactForces: true` at creation to reserve and prewarm both solver buffers.
Without that reservation a non-null threshold throws before changing a body or reserving slots.
[world.ts](../src/lib/world.ts) snapshots identities for readback and calls both listener
sets in step order. No listener receives a replacement body for an expired ID.

Checks live in [contact-force](../tests-gpu/contact-force.gpu.test.ts),
[body-activation](../tests-gpu/body-activation.gpu.test.ts),
[world-sleeping](../tests-gpu/world-sleeping.gpu.test.ts),
[world-sensors](../tests-gpu/world-sensors.gpu.test.ts),
[world-contracts](../tests-gpu/world-contracts.gpu.test.ts) and
[fixed-storage](../tests-gpu/fixed-storage.gpu.test.ts).

### Joints

#### World-point ball joints (current source, 2026-11-11 UTC)

`world.addWorldJoint(body, { anchorWorld, anchorBody?: [0,0,0], policy?: 'legacy' | 'inertial-hard' })`
returns a separate `WorldJoint`; ordinary `Joint.a/b`, `onBreak` and joint observations keep their types.
This holds a body-local point at an authored world point while allowing rotation; no hidden fixed body
or body slot is allocated. `anchorWorld` and `anchorBody` return copies of authored commands, not GPU
observations. `policy` is read-only. `setWorldAnchor(point)` copies/coalesces a target teleport for the
next flush; it supplies no target velocity and can inject energy. Read/flush does not step physics.
`remove()` cancels pending commands or releases its slot; `holding` includes pending handles,
`suspended` means its body is disabled. Body removal and pool despawn cancel the handle by identity.
Reset, disable/enable and fixed/dynamic transitions retain the target. Fixed bodies remain prescribed.
World destruction owns the constraint; a caller's device remains caller-owned.

The omitted/`'legacy'` policy preserves existing solver stabilization, including startup compliance
and slow retarget error decay. **It failed** the dated 1 mm pendulum and retarget criteria.
Explicit `'inertial-hard'` prepares only that row after ordinary joint warm start: zero retained C0
and a penalty floor `max(PENALTY_MIN, mass / dt²)`, preserving existing multiplier decay. It adds one
lazy pipeline and, while dynamic policy rows exist, one preparation dispatch over joint slots.
This changes error correction and may inject energy; it is not a kinematic attachment or a universal
1 mm guarantee. Zero solver iterations do not promise correction. Ordinary joints/default shaders
and the oracle are unchanged. See [policy rationale](WORLD_ANCHOR_POLICY.md) and
[dated bounded evidence](measurements/world-anchors-2026-11-11.json).

Built-in **standard backend only**; SDF preparing/on, custom backend/shaders and sensor-proof mode
for the opt-in refuse. Public SDF enabling refuses while any world-point handle remains; remove them
first. Direct advanced backend replacement is outside this guarantee. Primitives need eight storage
buffers; the feature adds no binding or shape support. Native hulls retain their nine-buffer requirement.
Opt-in authored position/target/local-lever combined extent must be below 256 m. Dynamic mass/inertia,
reciprocals, inertial floor (at most `PENALTY_MAX`) and required f32 products must be representable;
unsupported admissions, retargets, dt or fixed/dynamic transitions throw before intent changes.
The current policy qualification uses a box; sphere/hull-specific policy workloads remain unqualified.
These guards do not certify arbitrary runtime poses, forces, conflicting constraints or velocities.
No world-point fracture/plasticity, force listener, spring damping or SDF policy is provided.

Advanced metadata: `jointInfo()` remains four i32 words per slot, now
`[type, bodyA, bodyB, policy]`. `WORLD_ANCHOR_METADATA_VERSION = 1`,
`WORLD_ANCHOR_LEGACY = 0`, `WORLD_ANCHOR_INERTIAL_HARD = 1` are exported from `/advanced`.
Only opted-in world ball rows use 1; legacy/ordinary rows use 0. Readers that required word 3 to be
zero must recognize this extension; body/joint record strides remain 40 floats, info stride 16 bytes.
Do not pair a raw-buffer consumer with a different library artifact without compatibility checks.


- `addJoint(a, b, { anchorA?, anchorB?, type?, breakForce?, breakOnPull?, rest?, yieldForce?,
  breakBend? })` returns a `Joint`: `type` 'fixed' (rigid, the default) or 'ball' (held at the
  anchors, free to turn: the joint with no angular stiffness). `breakForce` is the paper's
  torque-based fracture; `breakOnPull` also breaks on linear force (the new negative-threshold
  mode), and then `breakForce` is also the limit on the pull, **in newtons** (a hanging 1 kg box
  pulls 9.81): one number for both, so it is chosen for the pull and the angular force breaks it
  at the same value. A ball joint carries no torque, so it breaks only on pull. Every joint
  carries its own thresholds: the world uploads them all in one `appendJoints` call. A
  `breakForce` that is negative or NaN throws.
- A rest rotation (0.3): a fixed joint's angle lock holds the two bodies' rotations equal, which
  twists two bodies placed turned apart toward each other (30° apart became 27°, 22° and 16° after
  10, 30 and 60 steps). `rest` is the turn to hold instead: b's orientation in a's frame as a
  quaternion `[x, y, z, w]`, so the joint holds `b = a·rest` whatever frames the bodies have, or
  `'current'` for the turn they have when the joint is added. **`'current'` does not look at the
  GPU:** it uses the rotations the world knows, as of the last `await world.read()` or as set
  since, so the bodies must not have moved since that readback (bodies that have been stepped,
  fallen or turned give the turn they had then). Read first, or add the joint before the bodies
  move. The identity is the default, and the old joint, except where the old one
  went wrong: its error took the long way round, pushing the bodies apart, when the two bodies'
  quaternions had opposite signs or were turned apart by more than 180°. It is taken the short way
  round now, for every joint (on the GPU and in the reference), so either sign of either
  quaternion holds.
- Plastic joints (0.3): `yieldForce` makes a fixed joint bend. Past that angular force (the number
  `breakForce` limits, so below it) the joint gives: in the solver's dual update its rest moves to
  where the bodies are and the force it carries is cut back to `yieldForce`, a perfectly plastic
  hinge that carries no more and keeps the bend. It swings a load with a torque of `yieldForce`
  times the joint's torque arm, |size_a + size_b|², and holds wherever the load stops, with nothing
  springing back once the load is gone. All on the GPU, no readback. `joint.bend` says how far it
  has bent (rad): the turn from the rest it started with to the one it holds. Notes: a load put on
  all at once overshoots to about twice its static demand before it settles, so give the yield that
  room; and a hinge that gives is cut back every iteration, so **a torque `breakForce` above the
  yield catches only a sudden jump**, never a load that keeps bending it (a hinge yielding at 60
  under a load asking 350 sees 86 at most: FINDINGS). `addJoint` warns once per world about a
  joint set up so (a finite `breakForce` above `yieldForce`, no `breakOnPull`, no `breakBend`). A
  load that goes on bending a plastic joint tears it with its bend limit, `breakBend` (rad, 0 to
  π, needs a `yieldForce`): the joint breaks as it yields and has then bent that far, a lighter
  load that bends it less leaves it holding (15 kg on a weld yielding at 60 and limited to 0.6 rad
  breaks at 34.5° in 59 steps; 8 kg bends it 8° and it holds). A bend is at most π, so a larger
  limit could never be reached: `addJoint` throws for it (`Infinity`, like no `breakBend`, is
  never). A weight a joint carries can tear it instead with `breakOnPull`, whose threshold is in
  newtons (the Plastic Beam demo: a weld that bends under a weight and tears off its wall under
  more). Fixed joints only (a ball joint has no angle lock to bend, and any of these options
  throws there); there is no linear plasticity.
- What a joint carries (0.3): `await world.readJoints()` (or `world.read()`, which reads the joints
  whenever one can break or yield) refreshes `joint.force`, `{ linear, angular }`: |λ_lin|, the
  force (N) holding its anchors together (a hanging 1 kg box: 9.81), and |λ_ang|, the angular
  force of its angle lock, the number `breakForce` and `yieldForce` limit (its torque is that times
  the torque arm). Both are of the last iteration of the last step. A joint that breaks has its
  stiffness zeroed on the GPU (`J_PEN_LIN + 3` and `J_PEN_ANG + 3`), which is how `read()` sees it
  and what `joint.broken` and `onBreak` report; its forces then read zero. Reading the raw
  records yourself: `decodeJoint(await world.solver.readJoints(), slot)` from `three-avbd/advanced`
  gives `{ linear, angular, broken, rest, bend }` for a slot (`bend`: how far it has bent from the
  rest it started with).
- `addSpring(a, b, { anchorA?, anchorB?, stiffness, rest? })` (0.2): the solver's springs, added
  at runtime (`GpuSolver3D.appendSprings`); `rest` defaults to the anchors' distance when added.
- `joint.remove()` (`releaseJoints`, whose slots are reused). `joint.broken` and
  `world.onBreak(cb)` report breaks seen at a readback (a broken joint's penalties are zeroed on
  the GPU); the world then releases it, so its bodies collide again.
- In the solver (`three-avbd/advanced`, 0.3): `appendJoints(joints, fracture?, linear?)` takes
  joints `{ a, b, rA, rB, angular?, fracture?, linear?, rest?, yield?, breakBend? }`: a joint's own
  `fracture` and `linear` override the call's (which stay, as defaults), `rest` is the turn to
  hold as above (`rotB = rotA·rest`, so `rest = rotA⁻¹·rotB` takes it from two bodies as they
  are, and it is the rest the joint's bend is measured from), `yield` the plastic threshold (a
  rigid angle lock only: left out `angular`) and `breakBend` the bend limit (rad, 0 to π, or
  `Infinity`: never; needs a `yield`). A call it cannot take is refused whole, before any slot is
  taken (a freed slot stays free and `jointCount` stays as it was): a body index `a` or `b` that is
  not an integer naming a body the solver has (below `bodyCount`), a `rest` that is not a rotation
  or is on a ball joint (`angular: 0`, which has no angle lock to hold it), a negative or NaN
  `fracture` (the sign is the solver's flag for `linear`: say that, not a negative force), a bad
  or misplaced `yield`, a `breakBend` that is negative, NaN or above π (a bend is at most π, so
  that limit could never be reached) or has no `yield` to bend. `World.addJoint` checks the same
  at the call (so nothing the solver would refuse is ever queued, and a flush that fails in the
  solver anyway lets go of the joints it did not place rather than leaving them to throw again at
  every later flush) and says once per world, with `console.warn`, when `yieldForce` is not below
  `breakForce`: the joint breaks before it can yield, so it never bends.
- Thresholds as torques (opt-in, STE-3338, 2026-12-04; source `main` at `878ff6b` plus the
  `ste-3338-torque-thresholds` branch): `breakTorque` and `yieldTorque` (N·m, at least 0) on
  `addJoint`. `breakForce` and `yieldForce` are |λ_ang|, the torque over the joint's torque arm
  L = |size_a + size_b|², so one number is a 25 times bigger torque on bodies 5 times bigger;
  these are divided by L as the solver writes it (f32, `J_LAM_ANG + 3`) when the joint is placed, so
  the joint breaks or yields when its angle lock carries that torque, whatever the bodies' size.
  - `breakTorque`: fixed joints, hinges (off-axis and limit rows) and ball joints with `swingTwist`
    (limit rows). Not with `breakForce` (the same word), nor a plain ball joint (no angle lock, no
    torque). With `breakOnPull`: a fixed joint only, `breakForce` then the pull in newtons (next
    bullet); a hinge's or ball joint's record holds one threshold, so they refuse it.
  - `yieldTorque`: fixed joints, not with `yieldForce` nor with a `breakForce` alone (mixed units: give
    `breakTorque`); `breakBend` takes it as it takes `yieldForce`; the yield-above-break warning
    compares like with like.
  - `joint.breakTorque`, `joint.yieldTorque` (Infinity: not set). `joint.force.angular` stays |λ_ang|;
    times the arm it is the torque. In the solver: `JointSpec.breakTorque` / `yieldTorque`,
    `HingeSpec.breakTorque`, `SwingTwistSpec.breakTorque`, checked by `checkTorqueThresholds`.
  - No shader change, no new word: the same threshold words, written differently. A World without
    them writes what it did (the fake-device fingerprints pass unedited).
  - Chosen over a readable `Joint.torqueArm`: the arm is a solver scaling (a squared size sum, m²),
    not a lever arm; a threshold in N·m is what a caller has, and the conversion stays where the
    arm is written.
  - Measured (Dawn, M4 Max; `tests-gpu/break-torque.gpu.test.ts`): 0.2 m and 1 m cubes (arms 25 times
    apart, both 1 kg) with breakTorque 2 N·m break at an applied torque of 2.02 and 2.00 N·m (bound
    3 %); with the same breakForce, at 2.02 and 49.8 N·m (24.6 times); yieldTorque 2 N·m first
    bends them at 2.02 and 2.04 N·m.
- A pull in newtons beside torque thresholds, on fixed joints (opt-in, STE-3338, 2026-12-04; source `main` at
  `28f8fb5` plus the `ste-3338-fixed-joint-pull` branch). A fixed joint can bend at a torque (`yieldTorque`),
  tear after bending (`breakBend`) and tear on a pull (`breakForce` in N with `breakOnPull`), each in its own unit
  and independent of body size; `breakTorque` may stand beside them. `breakForce` with `breakOnPull` beside a
  finite `yieldTorque` or `breakTorque` is the pull alone. The joint record is not grown: the pull goes to
  `J_PULL` (= `J_RA + 3`, `rA.w`), which nothing reads on a fixed joint, and the first joint with one compiles a
  variant of the solve module ([`wgsl-joint-pull.ts`](../src/avbd3d/gpu/wgsl-joint-pull.ts)), a rewrite of the fixed
  joint's fracture test. A World without one compiles the shaders it did, byte for byte. No layout,
  binding (8 storage buffers), snapshot or buffer-descriptor version changes; a raw reader decoding a fixed
  joint's thresholds must know that `rA.w` above 0 is its pull (N): `J_PULL` is exported from `three-avbd/advanced`.

  | On `addJoint` (scene spec version 4) | Fixed | Hinge | Ball, `swingTwist` | Ball |
  |---|---|---|---|---|
  | `breakForce` (`fracture`) | yes | yes | yes | yes |
  | `breakForce` + `breakOnPull` (`fractureLinear`): one threshold for both, N | yes | yes | yes | yes |
  | `breakTorque` (`fractureTorque`) | yes | yes | yes | refused (no angle lock) |
  | `yieldForce` (`yield`), `yieldTorque` (`yieldTorque`), `breakBend` | yes | refused | refused | refused |
  | `yieldTorque` + `breakBend` + `breakForce` + `breakOnPull`: the pull alone, N | **yes (new)** | refused | refused | refused |
  | `breakTorque` + `breakForce` + `breakOnPull`: the pull alone, N | **yes (new)** | refused | refused | refused |
  | `yieldTorque` + `breakTorque` + `breakForce` + `breakOnPull` | **yes (new)** | refused | refused | refused |
  | `breakTorque` + `breakForce` (no `breakOnPull`) | refused (the same limit) | refused | refused | refused |
  | `yieldTorque` + `breakForce` (no `breakOnPull`) | refused (mixed units) | refused | refused | refused |
  | `breakTorque` + `breakOnPull` (no `breakForce`) | refused (no pull to break at) | refused | refused | refused |
  | the pull alone with `breakForce` 0 | refused (a force above 0) | n/a | n/a | n/a |
  | `yieldForce` + `yieldTorque` | refused (the same limit) | refused | refused | refused |

  The solver takes it as `JointSpec.breakPull` (N, above 0; Infinity: none; fixed joints only, not with
  `linear`), `GpuSolver3D.enablePullThreshold()` and `pullThresholdCode`; the CPU reference as
  `Joint.fracturePull` (default Infinity: the demo's joint). The scene spec holds it in the fields it had
  (`fracture` above 0 with `fractureLinear` true beside `fractureTorque` or `yieldTorque`, on a fixed joint;
  [SCENE_SPEC](SCENE_SPEC.md)). Fingerprint: unchanged (the joint line already held `breakForce`,
  `breakOnPull` and the torques).
  - Why not the one fracture word: it holds one threshold on |λ_ang|, and its sign extends it to |λ_lin| at the
    same magnitude. With the pull's newtons in it beside a yield as a force (Y / L), an angular force past
    the pull skips the yield's cut-back and breaks the joint, at a torque of the pull times the arm. Measured
    (`tests-gpu/joint-pull.gpu.test.ts`, Dawn, M4 Max): with a 3 N pull and Y 2 N·m, the 0.2 m joint broke
    unbent at 1.45 N·m (3 N × L = 1.44), the 1 m one bent at 2.04 N·m; and a 1,000 N·m jump after holding
    0.9 Y broke the 1 m joint (50 N pull) and not the 0.2 m one. With the pull apart, the 0.2 m joint bent
    at 2.02 N·m, and neither broke in the jump.
  - Measured (same test; 1 kg cubes of 0.2 m and 1 m, solid moments, joint at the free cube's centre, no
    gravity; Y 2 N·m, B 0.5 rad, P 50 N): first bend at 2.020 and 2.040 N·m (bound 3 %); tear at a bend of
    0.527 and 0.500 rad, 0.499 and 0.476 a step before (bound B to B + 0.04); break at a pull of 50.30 N at
    both sizes, carrying 49.80 N of 49.80 applied a step before (bound 3 %). Seeded single steps against
    the reference (a welded 10 kg arm that bends and tears at 0.3 rad; a 5.5 kg cube whose pull is set to
    50 N once it has settled): poses within 5.4e-7, broken in the same step. A World described and loaded
    from JSON steps bit for bit for 180 steps. Not measured on the M1 or GTX 1080 targets.

#### Hinges, limits and velocity and position motors (STE-3336/3337/3338, current source, 2026-12-03; position motors 2026-12-04)

- `addJoint(a, b, { type: 'hinge', anchorA, anchorB, axisA, axisB?, limits?, motor?, rest?,
  breakForce?, breakOnPull? })`: the bodies hold together at the anchors and turn about `axisA`
  (a's frame, any length but 0) only. `rest` (default `'current'`) is the angle-0 pose, b's
  orientation in a's frame; given `axisB`, that pose is turned the least that takes b's axis onto
  a's. `joint.angle` (rad, from the angle-0 pose, b turning about the axis the right-handed way
  counted up; it counts whole turns) and `joint.angularVelocity` (rad/s, over the last step) come
  with each readback (`world.read()` reads joints while the world holds a hinge). A hinge has no
  `yieldForce` or `breakBend` (throws). `breakForce` limits the angular force of its off-axis and
  limit rows together (`joint.force.angular`, the torque over the torque arm), and with
  `breakOnPull` its pull in newtons, as a fixed joint's.
- Limits (K2): `limits: [lower, upper]`, each inside (-π, π) (or -Infinity / Infinity for none on
  that side), lower ≤ upper (equal: locked); outside that `addJoint` throws. One-sided hard rows,
  stabilized on their violation only; `joint.atLimit` says when one carries force. The angle is
  tracked across steps (wrap-safe), so a rotated angle-0 pose and limits by the ±π seam hold on
  their own side; the row acts on the nearer bound. While a limit row carries force it stays in
  contact: clamped to zero it keeps its stiffness, with no force (2026-12-03, STE-3697; before, a
  body light about the axis crept through at about 0.1 rad/s; FINDINGS "Hinge limit creep").
- Velocity motor (K3, first slice): `motor: { type: 'velocity', speed, maxTorque }` (rad/s, N·m
  above 0) turns b relative to a about the axis at `speed` with at most `maxTorque`;
  `joint.setMotor(motor | null)` changes it from the next step; `joint.motorTorque` reads the
  torque it gives (N·m, + drives the angle up). Position motors: see the next section.
- `world.capabilities.hinges` is true on the built-in standard backend without custom shaders.
  SDF collisions refuse hinges both ways (`enableSdfCollisions` throws while a hinge exists, and
  `addJoint` throws for a hinge while SDF collisions are on or preparing), as do custom shaders.
  Fixed storage takes hinges within its joint capacity.
- With `massPenalty` (the World default) a hinge's linear rows start each step at the heavier
  dynamic end's mass over dt² and its off-axis rows at the heavier end's largest moment over
  (dt L)², not the demo's ramp from 1 (GPU only, as the contacts' `massPenalty`; the reference
  and the parity tests have none). Ball and fixed joints are unchanged.
- Measured (M4 Max, Dawn, 2026-12-03, `tests-gpu/world-hinge.gpu.test.ts`): a 1 m, 2 kg rod
  pendulum at World defaults keeps its anchors within 0.0027 mm, its period within 0.16 %, and
  loses energy every step. **Under a 10:1 cantilevered load the 1 mm/m and 0.5° bounds are not
  met at World defaults** (4.6 mm, 3.6°; 0.58 mm, 0.57° at 120 Hz and 20 iterations): they hold
  at 240 Hz and 20 iterations (0.14 mm, 0.15°). At 100:1 the hinge holds (finite, unbroken) with
  30 mm and 20° at defaults. The error is the start-up transient while penalties ramp (a fixed
  joint on the same rig opens 19.7 mm at 10:1). A limit stops a 4.7 rad/s rod within 0.34°,
  rebounding at 4 % of the impact speed. In the 200-ragdoll scene at defaults a knee or elbow
  folded by a landing goes up to 20° past its limit before the row recovers it. Not measured on
  the M1 or GTX 1080 targets.
- Later (2026-12-03, STE-3697): the start-up transient is the hinge's `massPenalty` floor counting
  the arm, not the leaf it carries, and the error left after it is the α bias (about
  0.11 λ/k at the defaults), not a slow ramp; see [Joint tuning](#joint-tuning-opt-in--2026-12-03-ste-3697)
  and FINDINGS for the measurements and the opt-in remedies.

#### Sliders (STE-3339, 2026-12-29)

Source: `main` at `da786a9f` plus the `ste-3339-slider` branch. Measured on the CPU reference and on Dawn, M4 Max.

```ts
// A lift between two stops, driven to 2 m with at most 5 kN
const lift = world.addJoint(post, platform, { type: 'slider', axisA: [0, 1, 0], limits: [0, 3], motor: { type: 'position', targetPosition: 2, maxForce: 5000 } });
// A suspension strut: a spring and damper along the axis
world.addJoint(chassis, hub, { type: 'slider', axisA: [0, 1, 0], anchorA: [0.8, -0.2, 1.2], limits: [-0.1, 0.1], motor: { type: 'position', targetPosition: 0, stiffness: 35000, damping: 3500, maxForce: 1e5 } });
lift.setMotor({ type: 'velocity', speed: 0.5, maxForce: 5000 });
await world.read(); lift.position; lift.velocity; lift.motorForce; lift.atLimit;
```

- B's anchor stays on the line through A's anchor along `axisA` (A's frame), and B keeps the orientation it was added
  with. `position` is 0 where the anchors meet. `axisB` is refused: the pose the bodies are added in says it.
- `limits` are in metres, hard and one-sided. A hard position motor's target is kept inside them; a spring's is not (a
  preload). A velocity motor pushes against a stop with all of `maxForce`: at 40 times the load's weight it goes 10 mm past.
- `breakForce` breaks it on its angle lock's force, `breakOnPull` on the pull across its axis too; it does not yield or bend.
- Rows and floors: `src/avbd3d/ref/slider.ts`. The lever arm on A runs to B's anchor, so a strut pushes the chassis at the
  wheel. Measurements: [FINDINGS](FINDINGS.md), 2026-12-29.
- Not with SDF collisions, a custom solve module, or (yet) a scene spec: `World.describe` names it as a gap.

#### Position motors (servo) on hinges (STE-3338, current source, 2026-12-04)

Source: `main` at `b6cc865` plus the `ste-3338-position-motor` branch. Measured on Dawn (`apple · metal-3`),
M4 Max; nothing here is for the M1 or the GTX 1080.

```ts
// An elbow held at 0.4 rad against gravity, at most 50 N·m: hard (the target reached every step it can be)
elbow.setMotor({ type: 'position', targetAngle: 0.4, maxTorque: 50 });
// Or a PD servo: -k(θ - target) - d·θ̇, capped
elbow.setMotor({ type: 'position', targetAngle: 0.4, maxTorque: 50, stiffness: 400, damping: 10 });
// A target that moves: set it every step (a hard servo given only a new target or cap keeps its force)
elbow.setMotor({ type: 'position', targetAngle: Math.sin(t), maxTorque: 50 });
await world.read(); elbow.angle; elbow.motorTorque;
```

- `motor: { type: 'position', targetAngle, maxTorque, stiffness?, damping? }` on `addJoint` or
  `setMotor`. `targetAngle` (rad) is in `joint.angle`'s terms: from the angle-0 pose, unwrapped, so
  it counts turns. `maxTorque` (N·m, finite, above 0) caps it. Without `stiffness` it is **hard**: a
  row C = L(θ − target) with a multiplier and a ramped penalty (no α stabilization), its penalty
  floored at the lighter end's moment **about the hinge line** over (dt L)² (the limit's floor with
  the parallel-axis term m·|r⊥|² added; a rod hinged at its end: 4 times). With `stiffness`
  (N·m/rad, above 0) and `damping` (N·m·s/rad, at least 0; needs a stiffness) it is a **PD servo**:
  force (k/L²)·C + (d/(L²·dt))·L·Δθ, stiffness (k + d/dt)/L², no multiplier or ramp. Refused: a
  non-finite target, a cap not above 0, a stiffness not above 0, a negative damping, a damping
  without a stiffness, another `type`.
- `joint.motor` returns it, `joint.motorTorque` reads the torque it gives (a hard one's multiplier;
  a PD one's torque at the read angle and rate, capped). Switching between kinds starts the new one
  afresh; a hard servo given a new target or cap keeps its multiplier and penalty.
- The variant is compiled with the first position motor only; a World without one compiles and
  writes what it did. `World.save`/`restore` carry the motor (its kind, target and gains, in the
  joint's CPU side and its record); snapshot version unchanged (an older snapshot holds no position motor).
  Scene specs have no position motor (a spec hinge motor is a velocity motor): `specFromSolver3D` refuses a reference hinge with one.
- Acceptance (`tests/hinge-servo.test.ts`, `tests-gpu/hinge-servo.gpu.test.ts`, bounds stated
  before measuring; 10 iterations, dt 1/60):
  - reference, a 1 kg 1 m rod from level to ±0.5 rad, cap 1,000 N·m: overshoot 0.37 % of the step
    (bound 2 %), within 9.5e-8 rad from step 10 (bound 1e-3); torque the static m·g·r·cos θ to
    1e-4; a 0.6 rad 0.5 Hz sine set every step tracked within 3.9e-6 rad (bound 1e-3);
  - PD, k 2,000, d 60: sag 2.1913e-3 rad, the analytic m·g·r·cos θ / k to 5 digits; no overshoot
    past it (1.3e-7 rad);
  - capped at 0.95 m·g·r: exactly the cap from the second step (the first: 1.28 N·m, the multiplier
    starting at 0); at 1.05 m·g·r: held level within 2.1e-6 rad, torque 4.99991 N·m of 5;
  - GPU against the reference, single steps from five scenes (hard, PD, saturated, a chain mixing a
    servo, a limited PD servo and a velocity motor, a world hinge): poses within 8.6e-7 (bound 2e-5);
  - World, a 2 kg 1 m arm to 0.4 rad: overshoot 0.59 % (bound 2 %), torque within 0.01 % of static;
    capped at 0.95 m·g·r: the cap within 3.2e-8 relative (f32);
  - scale: 1,000 two-link arms (2,000 servos, 3,000 bodies) tracking sines set every step: within
    1.2e-4 rad (bound 2e-2).
- Limits of the hard servo: it moves to the target in one step if the cap allows, so a jump larger
  than the cap can make in a step accelerates at the cap and overshoots (a 2 kg arm told to jump
  1 rad with 1,000 N·m: 11 %); give a PD servo or move the target smoothly for such jumps.

#### Swing-twist limits on ball joints (STE-3697, current source, 2026-12-03)

```ts
// A shoulder: the arm hangs along the torso's -y; it may swing 1.6 rad forward or back (about x)
// and 1.3 sideways, and twist ±1.2 rad about its own axis
const shoulder = world.addJoint(torso, upperArm, {
  type: 'ball', anchorA: [0.19, 0.14, 0], anchorB: [0, 0.1, 0],
  swingTwist: { axisA: [0, -1, 0], swingAxisA: [1, 0, 0], swing: [1.6, 1.3], twist: [-1.2, 1.2] },
});
await world.read();
shoulder.swing; shoulder.twist; shoulder.atLimit; shoulder.swingTwist; // { axisA, swingAxisA, swing, twist }
```

- `swingTwist: { axisA, swingAxisA?, swing?, twist? }` on a ball joint (`type: 'ball'`; any other
  type throws). `axisA` (a's frame, any length but 0) is the twist axis and the cone's centre;
  `swingAxisA` the joint frame's y (made perpendicular to `axisA`; along it throws; default a
  perpendicular). `swing` limits how far b's axis tips from a's: one half-angle (a circular cone)
  or `[about y, about z]` (elliptical), each in (0, π). `twist: [lower, upper]` limits b's turn about
  the axis, as a hinge's limits (each in (-π, π) or ±Infinity, lower ≤ upper). At least one of
  `swing` and `twist` is required. The decomposition is from `rest` (default `'current'`, b's
  orientation in a's frame): q = frame⁻¹·rotA⁻¹·rotB·rest⁻¹·frame, swing the angle between x̂ and
  q·x̂, twist the turn about x̂ left over (tracked across steps, so limits by the ±π seam hold).
- Read back with each `world.read()` (it reads joints while the world holds one): `joint.swing`,
  `joint.twist` (rad), `joint.atLimit`; `joint.swingTwist` returns the limits (frozen). `breakForce`
  limits the two limit rows' force together (`joint.force.angular`), with `breakOnPull` the pull
  too; `yieldForce` and `breakBend` throw (a ball joint has no angle lock).
- Rows: the ball rows are a ball joint's, so inside its limits a limited ball joint moves as an
  unlimited one; the swing row is C = L(θ − θlim(φ)) with θlim = 1/√(cos²φ/ψy² + sin²φ/ψz²), the
  twist row a hinge limit's. Both are one-sided hard rows stabilized on their violation only, with
  penalty floors (the lighter dynamic end's moment over dt²L², as a hinge limit's). Two departures
  from the hinge's limit row: a row in contact at step start stamps its stiffness even while clamped
  to zero force (else a body light about the axis creeps through, as a hinge's limit does); and an
  elliptical cone stamps its curvature in φ as lumped geometric stiffness (Sec. 3.5), without
  which a hit along the ellipse's long axis kicked the limb about its own axis. Both are in the
  reference too.
- `world.capabilities.swingTwist` is true on the built-in standard backend without custom shaders.
  SDF collisions refuse limited ball joints both ways, as hinges; custom shaders refuse them.
- Measured (M4 Max, Dawn, 2026-12-03, `tests-gpu/world-swing-twist.gpu.test.ts`; docs/FINDINGS.md):
  a 2 kg, 1 m rod swung at 4 rad/s into a circular or elliptical cone stops within 0.53°, losing
  energy at the stop; spun at 6 rad/s into twist limits, it stops on them; corner (both limits held
  by gravity) drift 0.02° over a second. The 200 capsule ragdolls of
  `examples/capsule-ragdolls-scene.ts` stay finite with every joint holding (worst past a limit:
  hinges 16.1°, swing-twist limits 9.6°; 0.59 % of bodies still moving at 30 s). Not measured on the
  M1 or GTX 1080 targets.

### Particles, distance constraints and targets (D1-7, 2026-12-03, STE-3654)

Additive and opt-in: a World made without `maxParticles` and `maxTargets` (both default 0) is
the World it was. Source: [`world.ts`](../src/lib/world.ts) and [`particles.ts`](../src/lib/particles.ts);
design and measurements: [DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md) §§2–5, 9 and 10.

```ts
const world = await World.create({ renderer, maxBodies: 16, maxParticles: 196, maxTargets: 1, dt: 1 / 120 });
const sheet = world.addParticles({ positions, mass: 0.02, radius: 0.03, friction: 0.4 })!; // null when full
sheet.pin(0);                                                           // mass 0 from the next step
world.addDistanceConstraints(sheet, [[0, 1], [1, 2]], { stiffness: 2e4 }); // or 'hard'; rest: as placed
const hand = world.addTarget({ position: [1, 2, 0] })!;                 // null when full
world.attach(sheet, 13, hand);                                          // hard; where it is now
scene.add(new ParticleMesh(world, { set: sheet }));                     // drawn from the GPU
// each frame:
hand.set({ position: handAt(time) });
world.update(frameSeconds);
```

- `World.create({ maxParticles?, maxTargets? })`: nonnegative safe integers. `maxParticles`
  reserves a particle region after the rigid slots (from the first multiple of 256 at or above
  `maxBodies`; `world.solver.particleBase`), `maxTargets` that many target records. Either with
  `storage: { growth: 'fixed' }` throws at `World.create` (fixed storage budgets neither).
- `world.addParticles({ positions, masses? | mass? (default 1 kg), radius, friction? (0.5),
  velocities? }) → ParticleSet | null`: xyz per particle; mass 0 pins. Null when no run of free
  slots holds the set (as `addBox` at `maxBodies`); sets are placed first-fit and their slots
  freed at removal, from the next step. Throws without a particle region. `ParticleSet`: `count`,
  `radius`, `friction`, `alive`, `slot(i)` (its GPU body-buffer slot), `positions` and
  `velocities` (copies), `isPinned(i)`, `pin(i)`, `unpin(i, mass?)`, `remove()` (its constraints
  and attachments go with it). `world.particleSets` lists them. `set.friction = f` (2026-12-06, STE-3658,
  source branch `ste-3658-tet-setters` from `main` at `8a6fa99`) changes every particle's friction while the set
  lives, checked as `addParticles` checks it (finite, at least 0; a throw changes nothing): contacts found from the
  next step use it (one word of each particle's record, `pos.w`, as the solver reads it each step).
  `world.describe()` states the value it has; a snapshot restores into a World whose set has the same value (the
  fingerprint holds it). `tests-gpu/tet-setters.gpu.test.ts` (F), M4 Max only: nine particles on a 30° slope of
  friction 1 move 1.4 mm in 1 s at f = 1 and 2.47 m at f = 0 (free slide 2.45 m); set before or after the set is
  placed, the state after 120 steps is bit for bit that of a set made with the value; set on a held set, the
  particles slide from the next step.
- `world.addParticles({ ..., damping? })` and `set.damping` (2026-12-06, STE-3657, [RODS_DESIGN](RODS_DESIGN.md) §6
  decision 8; source: branch `ste-3657-particle-damping` from `main` at `8cf22af`): an opt-in velocity damping rate
  for the whole set, 1/s, default 0. It is [per-body velocity damping](#per-body-velocity-damping--2026-11-10-ste-3328)'s
  linear rate for particles, matched in semantics, bounds and storage: each particle's incoming velocity decays by
  `exp(-damping × dt)` once a step, in the built-in warm start before the inertial target; the rate is a number
  whose f32 is finite and within [0, 1000], with a finite product with `dt` (`world.dt = ` checks damped sets too);
  it is written to the particle slots' aux record (`A_LINEAR_DAMPING`, gravity scale 1, angular rate 0) with
  `GpuSolver3D.setBodyAux`. No shader, layout, stride or binding is new or changed, so a World without the option
  compiles and writes what it did; rate 0 takes no branch and steps bit for bit as no option. The name is a body's
  (`damping`), a number where a body's is `{ linear, angular }`: a particle has no rotation. It is **not** the
  `damping` of a distance, bending or tet element (β in seconds, on that element's own strain rate, which never
  damps a swing): this one damps every motion, free fall and rigid swings included. A pinned particle (mass 0) is
  not damped. The setter follows `set.friction`: checked as `addParticles` checks it, a throw changes nothing, it
  throws on a removed set, and it applies from the next step. A removed set's slots go back to the default
  record. Throws with a custom solve module (as body damping refuses). The snapshot fingerprint holds a rate above
  0 (an undamped set's line is unchanged, so older snapshots restore as before). Since 2026-12-06 (branch
  `ste-3657-rope-field-damping` from `main` at `fc6daf3`) the scene spec holds it: `World.describe` writes
  `particleSets[i].damping` (version 4) and `World.load` restores it ([SCENE_SPEC](SCENE_SPEC.md), "A particle
  set's damping"); before that describe reported a damped set as a gap. Limits: the CPU reference has no velocity damping for bodies or
  particles, so there is no reference comparison; one rate a set, not per particle.
  `tests-gpu/particle-damping.gpu.test.ts`, M4 Max only: a free particle's speed within 0.004% of `2·exp(-t)` at
  dt 1/60 and 1/240; a 16-segment pendulum rope's swing energy at rate 0.5/s over the same rope undamped is 0.371,
  0.154 and 0.053 at 2, 4 and 6 s against `exp(-0.5 t)` = 0.368, 0.135, 0.050; the rope-field scene's swept and
  ball-struck ropes at rate 1/s are at 0.045 m/s 8 s after the bar stops (undamped 3.07 m/s) once the bar is moved
  out of their reach. Two stated bounds were missed and are recorded in the test's header and
  [FINDINGS](FINDINGS.md) (2026-12-06).
- `world.addDistanceConstraints(set, pairs, { stiffness, rest? })`, pairs `[i, j]` each or
  flat, or `world.addDistanceConstraints([[endA, endB], ...], options)` with ends `{ set, index }`,
  `{ body, anchor? }` (body-local) or `{ point }` (world), at least one end of each a particle.
  `stiffness` is N/m, ramped up to (AVBD Eq. 16), or `'hard'` (held by a multiplier); `rest` one
  length, one per pair, or by default the ends' distance as the World knows them (as added, or the
  last readback). Returns `DistanceConstraints`: `count`, `rest`, `holding`, `enabled`,
  `setEnabled(bool)` (off: stiffness 0, from the next step), `remove()`. A particle tied to a rigid
  body like a rope is a distance constraint (or `attach`), not a ball joint with an offset: a
  particle has no rotation to carry one.
- `world.attach(set, index, target | body | worldPoint, { local?, stiffness? = 'hard' }) →
  Attachment`: a ball joint at the particle to a target's frame, a body's frame or a world point;
  `local` defaults to where the particle is in that frame now (a target's frame as its last step
  left it), so attaching moves nothing. `Attachment.remove()`. Pins and batches since D2-2: see
  "Pins and batch attach" below.
- `world.addTarget({ position, rotation? }) → Target | null` (null when every record is in use;
  a removed target's record is reused, placed by a jump). `target.set(pose, { teleport? })` once
  per frame: the next `update`'s n steps carry what it holds and drives from the last pose to this
  one, step k at `(k + 1)/n` of the way (`World.update` passes the fraction; a bare `step()` takes
  the whole way). `teleport` is for real discontinuities (a respawn): driven bodies are set there at
  rest, and attached particles are pulled across over a few steps (no velocity spike). A target
  not set again holds still from the frame after its last set. `target.drive(body, offset?)`
  drives a fixed body as `moveTo` does (each step's velocity takes it onto the target's pose times
  `offset`), with no host work per frame; a driven body refuses `moveTo`, and a body has one
  target. `target.release(body)`, `target.remove()` (its attachments go; driven bodies stop where
  they are), `target.position`/`rotation` (as last set; never read back), `world.targets`.
- Lifecycle: removing a set removes its attachments and every `DistanceConstraints` handle with an
  end on it (the whole handle, its other pairs too); removing a body does the same for the handles
  and attachments on it and unlinks its drive before its slot can be reused; removing a target
  removes its attachments. Handles report it (`holding`, `alive`). Slot reuse
  never carries a constraint, attachment or link to the next occupant (GPU-tested).
- Readback: `await world.read()` with no list (or `readbackEvery` tracking every body) reads the
  particle region with the bodies, from the same step: `set.positions` and `body.position` then
  agree. A read of a body list does not read particles. Drawing never needs a readback.
- Capabilities: `world.capabilities.particles` / `.targets` are true for a World made with
  `maxParticles` / `maxTargets` on adaptive storage, built-in shaders and the standard backend.
  `enableSdfCollisions` throws in such a World (particles collide through the built-in
  narrowphase only; targets with SDF are untested), and the solver refuses collision backends with
  a particle region and a custom solve module with particles or distance elements.
- Limits (measured on the M4 Max, 2026-12-03, `tests-gpu/world-particles.gpu.test.ts`):
  - Contact is vertex-only: a particle is a sphere of its radius against rigid boxes, spheres and
    hulls (resting at its radius less the 1 cm margin); edges and faces between particles pass
    through shapes.
  - No particle-particle contact, even within a set.
  - No continuous collision detection: a particle moving more than about its radius a step can
    pass through thin shapes (the example's sheet lands within 1.2 cm of resting depth).
  - The raycast ignores particles; contact events never report them.
  - A hard attachment trails a fast target by about a centimetre (1.1 cm at π m/s, 2 steps a
    60 Hz frame; 0.7 cm at 4), because a target's motion is not in `C(x⁻)`
    (DEFORMABLES_DESIGN §4).
  - A ramped (finite) constraint much stiffer than its load needs does not reach its full
    stiffness in steady state (the Eq. 19 decay balances the Eq. 16 ramp; DEFORMABLES_DESIGN §3).
  - Hard constraints build their multipliers over steps: a hard chain sags millimetres in its
    first steps.

#### Strain limits (D3-2, 2026-12-03, STE-3653)

```ts
world.addDistanceConstraints(sheet, warpAndWeft, { stiffness: 2e4, strainLimit: 0.02 }); // ≤ about 2% past rest
```

Opt-in, absent or 0 everywhere, `addCloth` included (it passes `strainLimit` to its stretch edges
since the D3-2 follow-up, 2026-12-03; its proposed 2% default is deferred, see Cloth below). Design and measurements:
[CLOTH_DESIGN](CLOTH_DESIGN.md) "D3-2 progress note"; [FINDINGS](FINDINGS.md).

- `strainLimit` ε ≥ 0, a finite fraction (validated: negative, NaN, ±Infinity or an f32 overflow
  throws a `RangeError`; `null`/`undefined` are absent). With ε > 0 each element gets a second,
  one-sided row in its own record: while |pA − pB| > (1 + ε)·rest it pulls the ends together with
  `k_l·C`, and while slack it adds nothing. Its penalty `k_l` starts at 1, ramps at 100 × β·C each
  dual update only while the row pulls (up to 1e10), and decays by γ at each step's warm start; it
  keeps no multiplier. So it is a stiff finite spring that switches on past the limit, not a hard
  stop: how far past ε a sheet goes depends on iterations and step rate (corner-hung sheets at 20
  iterations and 60 Hz peaked at 3.0–6.6% with ε = 2%, against 6.8–23.7% without; at rest no row
  acts).
- Throws with `stiffness: 'hard'` (a hard element already holds its length; at the solver level a
  hard element ignores its limit) and with a rigid-body end (`{ body }`): the limit is in the
  particle primal only, so its ends are particles or `{ point }`s.
- `DistanceConstraints.strainLimit` reports it; `setEnabled(false)` clears the limit row's penalty
  with the element's (as `main` clears the element's). Removal is as before.
- Cost: the first limited handle in a World recompiles the solve and particle pipelines once
  (as the first hinge does); after that, no extra dispatch, buffer or binding. Step cost
  is in [FINDINGS](FINDINGS.md) (M4 Max only).
- Solver level: `GpuSolver3D.appendDistances` specs take `limit`; the CPU reference
  `DistanceConstraint.limit` (opt-in, the oracle unchanged at 0) and `penaltyLimit` are what the GPU
  is validated against (`tests-gpu/strain-limit.gpu.test.ts`). VBD mode (`solver.vbd`) ignores the
  limit.

#### Bending (D3-3 and D3-4, 2026-12-03, STE-3653)

```ts
const bending = world.addBending(sheet, cloth.topology.hinges, { stiffness: 1e-3 }); // N·m
const cloth2 = world.addCloth(geometry, { stretch: 2e4, bending: 1e-3 });            // on every hinge
```

Opt-in, absent everywhere by default. Design and measurements: [CLOTH_DESIGN](CLOTH_DESIGN.md)
"D3-3/D3-4 progress note"; [FINDINGS](FINDINGS.md).

- `world.addBending(set, quads, { stiffness }) → BendingElements`: one element per hinge of a triangle
  mesh on `set`, four particle indices each (flat, or `[i, j, k, l]` each): the shared edge i–j, then
  the vertices k and l opposite it (`ClothTopology.hinges`' order). Opt-in `weights: { K, c }` (STE-3733,
  2026-12-04): four K and one c per element, finite as f32, taken as given instead of from the particles
  (`World.load` passes a spec's, so a cloth described mid-run bends about the shape it was made in). Energy `½ k c |s|²`,
  `s = Σ K_l x_l` (Bergou et al. 2006's quadratic bending; its constants as published, not checked
  against their code), the cotangent weights `K` and `c` from where the particles are when added (as
  the World knows them), so the **rest shape is flat**: an element added on a folded hinge pulls it
  flat (no curved rest yet). `stiffness` k is finite and above 0 (N·m); its penalty ramps to k with no
  multiplier (Eq. 16), as a finite distance constraint's, so below 1 N·m it is k from the first step.
  Throws on a repeated particle, an index outside the set, or a degenerate triangle (area below 1e-9
  of its longest edge squared, as `addCloth` drops). Placed at the next step.
- The first call compiles the bending variants of the solve, particle and topology pipelines (once);
  a World with no particle region throws. After that no extra dispatch, buffer or binding; the
  adjacency holds four entries a record. Appending elements raises the colour cap to their graph's
  largest degree + 1 + 3 spares (as the solver's constructor sizes it) and the colouring rounds to 32,
  never lowering either; `adapt` lowers both after quiet readbacks (2026-12-04: without this a sheet
  stepped 120 frames between reads clashed from its first step under the starting cap of 8 and went
  non-finite; `tests-gpu/bending.gpu.test.ts`).
- `BendingElements`: `count`, `stiffness`, `holding`, `enabled`, `setEnabled(on)` (off: stiffness 0,
  on: ramping afresh) and `remove()`; removed with its set. Exported as a type only (instances come
  from `addBending`).
- `addCloth({ bending })` (N·m): an element on every hinge, times the mean painted stiffness scale of
  its four particles, grouped by stiffness as the distance groups are (`cloth.bending`: `bending`,
  `scale`, `hinges`); `repaint` and `setEnabled` cover them. `bend` (cross springs, N/m) is unchanged
  and may be combined; 0 or left out makes nothing.
- Solver level: `GpuSolver3D.appendBends([{ x, K, c, stiffness }])`, `setBendStiffness`,
  `enableBending`, `bendingCode`; the CPU reference is `QuadraticBending` in
  [`ref/bending.ts`](../src/avbd3d/ref/bending.ts) (opt-in, not in the oracle's scenes), which the GPU
  is validated against (`tests-gpu/bending.gpu.test.ts`). In VBD mode it is a spring of
  `min(k, vbdStiffness)`.
- Cost and behaviour (M4 Max only, [FINDINGS](FINDINGS.md) 2026-12-04): at 10 iterations a hanging
  sheet with bending takes 1.35×, 1.53× and 2.25× the step time of edges only at 2.5k, 10k and 40k
  particles (10–11 colours, 331–351 dispatches; cross springs 16 and 435). At rest a strip at height 0
  matches the exact discrete droop within 0.09%; **far from the origin f32 positions stall stiff
  bending short of rest** (a strip 1 m up stopped up to 42% short), and stiff sheets converge slowly (a
  21 × 21 sheet at 20 iterations reaches 13% of its droop in 20 s while its kinetic energy reads
  settled; the limiter is the iterations per simulated second, not the ramp or damping: D3-6 below).

#### Aerodynamics (D3-5, 2026-12-04, STE-3653)

```ts
world.wind = { velocity: [9, 0, 1.4], gust: 0.4 };                          // m/s, world axes; gusts ±40%
const cloth = world.addCloth(geometry, { stretch: 2e4, strainLimit: 0.02, aero: true });
const aero = world.addAero(sheet, cloth.topology.triangles, { drag: 1.5 }); // or on any particle triangles
```

Opt-in, absent everywhere by default. Design, departures and acceptance: [CLOTH_DESIGN](CLOTH_DESIGN.md)
"D3-5 progress note"; measurements: [FINDINGS](FINDINGS.md) (M4 Max only); the page: `examples/flag-field`.

- `world.wind` (get/set): `velocity` (three finite numbers, m/s, world axes), `gust` (≥ 0, a fraction of
  the speed; 0 steady) and `pressure` (½ρC_d, kg/m³, ≥ 0; default 0.72, a flat plate in air); a set may
  give any of them and changes the rest not; a refused value changes nothing. Gusts are the sail's few
  travelling sines, along the wind, across it and along up (from `gravity`); their phases follow the
  step count. Only aero elements feel it in a World (the internal sail bodies of the viewer's scenes
  read the same parameters, `windZ` included; no World shape is a sail).
- `world.wind.up` (STE-3736, 2026-12-04; three finite numbers, not all zero, scaled to unit length; default
  `[0, 1, 0]`): the up aero takes **while gravity is zero** (gusts across and along up, height, lift). With
  gravity, up is against gravity, as before, whatever `wind.up` says. So a zero-gravity World's aero depends on
  its state alone: a World set to zero gravity and one made with it step bit for bit alike (before, the first
  kept the up of the gravity it had). Nothing else reads up when gravity is zero (integration, the adaptive
  gravity weight and the CCD sweep all multiply it by the gravity, 0). `save`/`restore` carry it: a World saved
  with zero gravity restores its up, and its `wind.up` reads it back. Worlds with gravity, and every shader,
  are unchanged: no WGSL, buffer or parameter word changed (the CPU World chooses which up it uploads).
  Tests: `tests/aero.test.ts`, `tests-gpu/zero-gravity-up.gpu.test.ts` (the issue's reproduction on Dawn).
- `world.addAero(set, triangles, { drag }) → AeroElements`: one element per triangle of particles on
  `set` (flat, or `[i, j, k]` each). Each feels the wind at its centroid less its own mean velocity over
  the step, `u`: pressure drag `k (n·u)|n·u|` along its normal and skin friction `0.06 k |u_t| u_t`
  along it, `k = pressure × drag × area`, a third on each vertex, with the implicit damping block
  `∂F/∂u / (9 dt)` on each (so strong wind on light cloth stays stable). No lift. `drag` is finite and
  above 0 (default 1). Throws on a repeated particle or an index outside the set; refused where
  bending is (sleep, islands, fixed storage, a custom solve module; the first call compiles both
  variants). Placed at the next step; a degenerate triangle feels nothing.
- `AeroElements`: `count`, `drag`, `holding`, `enabled`, `setEnabled(on)` (off: drag 0 written),
  `remove()`; removed with its set. Exported as a type only.
- `addCloth({ aero })`: `true` or `{ drag }`: elements on every triangle (`cloth.aero`); `lift` other
  than 0 throws (not built); absent or `false` makes nothing and compiles nothing.
- With `selfCollision` (D3-7): supported (2026-12-04). Both variants compile together; at 120 Hz two
  self-colliding flags blown into each other keep every unjoined pair 42.7 mm apart (r 25 mm; bound
  r − margin − 1 mm) and within 2.16% strain, where without `selfCollision` they pass through each
  other (`tests-gpu/aero.gpu.test.ts`). Fast folds need 120 Hz, as for self-collision alone.
- Solver level: `GpuSolver3D.appendAeros([{ x, drag }])`, `setAeroDrag`, `enableAero`, `aeroCode`,
  `params.windZ`; the CPU reference `Aero` and `aeroForce` in [`ref/aero.ts`](../src/avbd3d/ref/aero.ts)
  (opt-in, not in the oracle's scenes), against which the GPU is validated
  (`tests-gpu/aero.gpu.test.ts`, at gust 0: the reference takes the gusts' time from its own clock).
- Cost (M4 Max only, [FINDINGS](FINDINGS.md) 2026-12-04): on the flag field at 10 iterations, aero adds
  1.0×, 1.29× and 1.24× the step time of the same flags without it at 16, 256 and 1,024 flags (3.2,
  7.6 and 32.5 ms a step for 2.8k, 45k and 180k particles); quadratic bending costs more than aero.

#### Tet elements (D5 slice 2, 2026-12-04, STE-3658)

```ts
import { latticeTets } from 'three-avbd';
const { positions, tets } = latticeTets(3, 3, 3, 0.1 / 3);         // a 0.1 m box: 64 particles, 135 tets
const jelly = world.addParticles({ positions, masses, radius: 0.008 })!; // masses: ρV₀/4 from each tet a corner of
const body = world.addTets(jelly, tets, { youngs: 1e5, poisson: 0.3 });
```

Opt-in, absent everywhere by default. Design and plan: [SOFT_BODY_DESIGN](SOFT_BODY_DESIGN.md) §5; measurements:
[FINDINGS](FINDINGS.md) (M4 Max only). No builder (`addSoftBody`), renderer or gallery page yet (slice 3).

- `world.addTets(set, tets, { youngs, poisson, rest?, collide?, damping? }) → TetElements`: one Stable Neo-Hookean tetrahedron per
  four particle indices on `set` (flat, or `[i, j, k, l]` each), positively oriented at rest. `youngs` (Pa, finite,
  above 0) and `poisson` (in [0, 0.5)) give the energy's μ and λ (`snhParameters`: small strains follow Hooke's
  law). The rest shape is where the particles are now, or `rest` (x, y, z for every particle of the set), so a
  body can start deformed. The energy stays finite through inversion: an inverted or flattened tet recovers.
  Throws on a repeated particle, an index outside the set, or a tet inverted or degenerate at rest; refused
  where bending is (sleep, islands, fixed storage, a custom solve module; the first call compiles the variants).
  Placed at the next step. Masses are the set's: give each particle a quarter of the mass of each tet it is a
  corner of.
- **Two materials in one body** (2026-12-06, STE-3658, branch `ste-3658-nedo-beams` from `main` at `7a7c801`; no code
  change, a use of what is there): there is no per-tet material, but `addTets` may be called more than once on one
  set, each call with its own tets and its own `youngs`, `poisson` and `damping`; the handles share the set's
  particles, so the body is one piece. Density is per particle through `masses`. `examples/nedo-beams-scene.ts` builds
  a beam of eight bands that way (`tests-gpu/nedo-beams.gpu.test.ts`; a `TetMesh` over one material's handles draws
  that material's bands).
- `damping` (opt-in, 2026-12-05, STE-3658 roadmap item 2): a strain-rate (Kelvin–Voigt) damping β in seconds, finite
  and at least 0 (a RangeError otherwise, before anything compiles): each tet resists its rate of strain with β times
  its stiffness about rest, so a jiggling body settles; the CPU reference is `TetElement.damping` (stamp D). It never
  damps rigid motion: with damping on, a body keeps whatever rigid drift the solve leaks (STE-3758). The first damped
  call compiles the damping variant; 0 (the default) is exactly as without the option. Validated on Dawn
  (`tests-gpu/tet-damping.gpu.test.ts`): single steps of the deformed parity cube with β 2 and 10 ms agree with the
  reference to 6.4e-8 m (bound 1e-6 m); a one-tet oscillator's added damping ratio is backward Euler's within 0.14%
  (bound 1%); a translating cube moves as the undamped one to 3.3e-7 m.
- `TetElements`: `count`, `youngs`, `poisson`, `mu`, `lambda`, `damping`, `holding`, `enabled`, `setEnabled(on)`,
  `setMaterial(material)`, `remove()`; removed with its set. Exported as a type only. `world.describe()` reports
  tets as a gap (no scene spec element yet).
- `tets.setMaterial({ youngs?, poisson?, damping? })` (2026-12-06, STE-3658; source branch `ste-3658-tet-setters`
  from `main` at `8a6fa99`; `tests-gpu/tet-setters.gpu.test.ts`, `tests/tet-setters.test.ts`; M4 Max only):
  change the material of every tet of the handle while the World runs. Each value is checked as `addTets` checks it
  (the same check, `checkTetMaterial`, and the same messages under `TetElements.setMaterial:`); one left out keeps
  its value; a throw changes nothing. It writes three words of each tet's record (μ, λ, β) and nothing else: a tet
  holds no solver state, so the rest shape, positions and velocities stand and the tets act with the new material
  from the next step. `youngs`, `poisson`, `mu`, `lambda` and `damping` then read the new values. Tets not placed
  yet are placed with them.
  - **Equal to tets made with the material.** Measured: a hanging 3 × 3 × 3 cube made with E 1e5 Pa, ν 0.3 and set
    to E 3e4 Pa, ν 0.4 (and to that with β 2 ms) before it is placed, once placed (`flushCommands`), or after 30
    steps at rest, has after 120 steps the state, bit for bit, of a cube made with that material (hashes `56510424`
    and `6fa32740`; left at the first material, `38d76992`).
  - **Damping from 0 to above 0 on a live World.** The damping rows are compiled only once a damped tet exists
    (`addTets`' rule, unchanged: a World with no damped tet compiles and runs the shaders it did). If they are not
    compiled yet, `setMaterial` with β above 0 compiles them at the call, synchronously, as the first damped
    `addTets` does: one particle-primal compile, once a World, so expect a pause of a shader compile at that call
    (not measured). A World that cannot compile them throws at the call and nothing changes. From the next step
    the tets are damped. The rows stay compiled when β returns to 0 (β 0 in them steps as the undamped rows do).
    Measured: a cube stepped 60 times without the rows, then set to β 5 ms, has after 240 more steps the state,
    bit for bit, of a cube that had the rows from the start with β 0 until step 60 (`4fa97ff8`; never damped:
    `9b981ece`). A bound stated first for this, the damped cube's fastest particle at most half the undamped
    one's after 240 steps, **missed**: 2.2e-7 against 1.7e-7 m/s, both round-off, because the cube has settled by
    then either way; it is recorded in the test's header and no longer asserted.
  - **Save and restore.** The snapshot's joint records hold the changed μ, λ and β and its body records the
    changed friction, and the fingerprint holds the handles' values: it restores into a World whose tets and sets
    were set the same way, and resumes bit for bit (`6fa32740`); a World left at the first material or friction
    refuses it (`World.SnapshotError`).
  - **Cost** (2026-12-06, the same branch; `tests-gpu/tet-setters-writes.gpu.test.ts`, bound stated and committed
    before the batched code): one `setMaterial` call writes its tets' records again whole (the World holds every
    word; a tet record holds nothing the solver writes), one `writeBuffer` call a run of consecutive slots, so one
    call for a body whose tets were placed together. One friction change is one 16-byte `writeBuffer` and one
    submission of a small compute pass that sets the word in every record of the set (the friction shares its vec4
    with the position the solver writes, so those records cannot be written whole from the host); the pass is
    compiled at the first friction change and binds the body buffer and one uniform. In the jelly pour scene at
    512 cubes, one application of both to every cube is 512 + 512 calls, where a write a word was 207,360 +
    32,768. Wall time of that application on the M4 Max, median of 5, other workers on the GPU: 490 ms before
    (load average 14); after, 38 ms (load 13) and 108 ms (load 24) in two runs. The states of (A) to (G) above
    are the same hashes.
  - Not live: a tet's rest shape, a particle's radius and mass (`unpin(i, mass)` aside), and the World's
    `particlePairMarginFraction`.
- `TET_ATTRIBUTES` (2026-12-06, on the main entry): the names of the attributes a `TetMesh`'s geometry carries
  (`slot`, `ring0`, `ring1`: each surface vertex's particle slot and its ring's), for a page that adds attributes
  or materials of its own to one.
- `latticeTets(nx, ny, nz, cell) → { positions, tets }` meshes a box (5 tets a cell, alternating, conforming);
  any other mesh is `{ positions, tets }` of your own (no tetrahedraliser).
- Validated against the CPU reference's `TetElement` on Dawn: single steps of a deformed cube with one tet
  inverted agree to 7.1e-8 m, 1.2 f32 position ulps (bounds 1e-6 m and 2 ulps; 3.6e-8 m under slice 2's form); a stretched or compressed cube returns to rest volume within
  1e-5 %, a cube dropped 5 cm on a fixed box settles losing 0.25 % of its volume (`tests-gpu/tet.gpu.test.ts`).
- Limits (M4 Max, 2026-12-04):
  - A lone or very small body at rest no longer drifts (slice 3, 2026-12-04): a single tet moved 8 µm in 100 steps
    under slice 2's form; the stress is now formed from the displacement gradient, so it is 0 at rest to the bit
    and the tet moves 0 m under every position precision ([FINDINGS](FINDINGS.md)).
  - **Ground contact is the particle path's**: particles rest at their radius less the 1 cm contact margin
    (`particleMarginFraction` changes that), and a body landing faster than about one radius a step sinks in on
    impact (no particle CCD): a 5 cm drop of 8.3 mm particles reaches 9.9 mm into a box before settling.
  - Bodies collide with each other only with `collide` ([Tet contact](#tet-contact-d5-slice-3-2026-12-05-ste-3658)).
  - Damping (`damping`, 2026-12-05) settles deformation, not rigid motion: with it on, a body keeps whatever rigid
    motion the solve leaks, since that damping never damps rigid motion ([FINDINGS](FINDINGS.md) 2026-12-05; the leak
    itself is STE-3758). The leak is mm/s at ordinary strains (at most 1.6 mm/s after a 2% release) and grows about
    quadratically with the strain: 0.35 m/s and 1.19 rad/s after a 30% release at 20 iterations
    ([FINDINGS](FINDINGS.md) 2026-12-05, `scripts/tet-momentum-leak.ts`). In the 64-cube pour at 10 iterations, β 2 ms settled later than none (5.95 s against 5.40 s,
    fastest particle under 1e-2 m/s) and kept more drift and spin; a spinning cube at 20 iterations gained 0.3% of its
    angular momentum damped where it lost 1% undamped, as the reference does.
  - Cost (indicative, not yet measured on a quiet GPU): in a 60 Hz frame of two 120 Hz steps, about 1,000 cubes of
    64 particles at 10 iterations and 128 to 256 at 20 fit in 16 ms on an M4 Max ([FINDINGS](FINDINGS.md); no M1 or
    GTX 1080 figure).
- Solver level: `GpuSolver3D.appendTets([{ x, inverse, edges, volume, mu, lambda, on?, damping? }])` (`edges`: the rest
  edges X_l − X_0, l = 1..3, 9 numbers; required since slice 3; `damping` β in s, since 2026-12-05), `setTetsEnabled`,
  `enableTets(damped?)`, `tetCode`, `enableTetDamping`, `tetDampingCode`; a reference holding `TetElement`s compiles
  them at construction (and the damping rows if any has β above 0).

The gallery integration (STE-3657, 2026-12-11) uses the same kernel directly for isolated timing.
In the strand arm, `hair-volume.ts` adds local repulsion between neighbouring guides, then
`hair-tools.ts → hair-brush.ts` applies optional GPU impulses before the kernel runs.
Grab keeps its initial front-layer selection. Comb follows pointer velocity and Wind applies
a directional force. Fixed neighbours can miss crossing strands. These are demo features.
The CC0 head and bust use `hair-portrait.ts` and `hair-look-strands.ts` for fitting and shading.
`hair-tied.ts` supplies the two tied grooms. Production uses built-in gestures, with no bundled motion clips.

#### Independent strands (2026-12-11, STE-3657)

Source branch `ste-3657-world-strands`, based on the hair gallery. The main package
exports `StrandOptions`, `StrandSet`, `StrandRead`, `StrandPose` and `StrandObstacle` as types.

```ts
// One four-vertex guide on a moving head. World coordinates in metres.
const head = world.addSphere({ radius: .1, fixed: true })!;
const hair = world.addStrands({
  parent: head, verts: 4,
  positions: new Float32Array([0,.103,0, .02,.106,0, .04,.104,0, .06,.099,0]),
  masses: new Float32Array([0, 1e-6, 1e-6, 1e-6]),
  stretchShear: 38, bendTwist: 3.5e-8,
  contactRadius: .003, friction: .06,
  colliders: [{ a: [0,0,0], radius: .1, attached: true }],
});
head.moveTo([.002,0,0]);
world.step();
const frame = await hair.read(); // optional for inspection or baking
hair.remove();                    // also removed with head or World
```

- Use this path for hair or fibres driven by a common frame. The rigid solver still uses AVBD.
  After each submitted rigid step, each set runs one independent Stable Cosserat Rods dispatch
  (VBD position sweeps, orientation updates and projected contacts). There is no reaction on
  bodies. Use `addRods` and particle constraints for coupled ropes. No strand GPU resources or
  dispatches are added to Worlds without sets.
- Supply strand-major xyz positions and one mass in kg per vertex. Each of 2–64 vertices per
  strand belongs to one chain. Its first mass is ignored and all others must be positive.
  Material values are scalar or one float32 per strand (N and N·m²). This API accepts masses
  and material values from 1e-15 to 1e6, segment lengths at least 1e-6 m and absolute
  coordinates up to 1e6 m. These are input checks, not a numerical accuracy envelope.
- Optional `pose` is the rest frame for the supplied positions, with xyzw rotation. It defaults
  to identity or the parent's last host pose. Pass an explicit matching rest pose when the
  parent has moved since its last read. One enabled parent in the same World drives the
  whole set via GPU copies of the start and end pose. Disabling it freezes the set. Removing
  it removes the set before slot reuse. Without a parent, call `hair.moveTo(pose)` before
  step/update. The last command wins and spans the fixed steps run by the next update with work.
- Up to four explicit spheres (`a`, `radius`) or capsules (add endpoint `b`), in world
  coordinates or local to the moving frame with `attached: true`. Replace them with
  `setColliders([...])`. No implicit World colliders, self-contact, events or scene queries.
  With `refineContacts: true` at creation (STE-3657, 2026-12-13, `src/hair/strand-wgsl.ts`),
  two or more obstacles trigger three extra passes over contact normals at the end of each
  substep's last position iteration. These passes apply no extra friction. This costs extra
  contact work and can change speed and stretch. It reduces some overlaps at vertices but
  does not guarantee separation, test segment interiors or sweep between updates.
  The default is false. World-space obstacles supplied by `setColliders` stay fixed within a step.
  Damping (1/s), friction and contact radius default to zero. Each set uses World gravity
  and dt (1e-6 to 1 s), with 8 iterations and ceil(dt × 960) substeps capped at 64 by default.
  Both counts are set at creation (1–64) and stay fixed if dt changes.
- Render directly from `hair.positionBuffer`, a borrowed vec4f (xyz, mass) per vertex.
  Optionally supply exclusive, unmapped, same-device `positionBuffer` storage of exactly
  16 bytes per vertex with STORAGE, COPY_SRC and COPY_DST. That buffer remains caller-owned.
  `read()` copies the set at its submitted World step into independent float arrays. Positions
  and velocities use four floats per vertex (ignore velocity w). Segment orientations are xyzw
  with the last slot per strand unused. Removal invalidates pending reads.
- Adaptive storage only. World save, restore and describe refuse live sets. They have
  no particle slots and are outside World.read, rigid overflow rewinds and rigid step timers.
  Tests cover CPU admission and GPU parity, pose transfer and teardown in
  `tests/world-strands.test.ts` and `tests-gpu/world-strands.gpu.test.ts`.

#### Cosserat rods (2026-12-08, STE-3657)

```ts
const strands = world.addParticles({ positions, masses, radius: 0.003 })!; // the first particle of each chain pinned (mass 0)
world.addDistanceConstraints(strands, segments, { stiffness: 'hard' });   // stretch: a hard row a segment
const rods = world.addRods(strands, chains, { stretchShear: 38, bendTwist: 3.5e-8, parent: head });
```

Opt-in, absent everywhere by default. Design: [RODS_DESIGN](RODS_DESIGN.md) §3 c and §8 (the hair evaluation);
measurements: [FINDINGS](FINDINGS.md) (M4 Max only). No hair builder or renderer in the library. A viewer page,
`examples/hair-eval.html`, draws render-time strands from the particle buffer: v0.6 review work, reached by URL only
(2026-12-10, RODS_DESIGN §8.9–8.10).

- `world.addRods(set, chains, { stretchShear, bendTwist, parent? }) → RodElements`: one Stable Cosserat Rods element
  per segment of each chain (two or more particle indices of `set`, in order, none repeated). `stretchShear` k̃_ss (N)
  and `bendTwist` k̃_bt (N·m²) are finite and at least 0; per segment k_ss = k̃_ss l and per joint k_bt = 4 k̃_bt / l.
  The rest shape (frames transported along each chain without twist, and the rest Darboux quaternions) is where the
  particles are now. With `parent` (a live body of this World) each chain's first frame is joined to the body at a
  bend-twist joint, so a root follows the body's turns; keep the body while the rods hold. Stretch is not held by
  the rods: add a hard distance constraint a segment. The first call compiles the rod variants (one particle-primal
  compile and the orientation module); refused with islands and sleep. Placed at the next step.
- `RodElements`: `count` (segments), `chains`, `stretchShear`, `bendTwist`, `parent`, `holding`, `enabled`;
  `setEnabled(on)` (from the next step; a disabled segment adds no rows and its frame stays where it is), `remove()`.
  Removing the set removes them. `World.describe` reports them as a gap; `save` refuses particles already.
- The orientations run quasi-static (no rotational inertia), updated in closed form after each iteration's dual, even
  segments then odd. At 10 iterations a rod whose k_ss is far above its bending stiffness converges slowly (a
  16-segment cantilever droops 3.56 mm against a converged 4.52 mm, [FINDINGS](FINDINGS.md) 2026-12-08). Hair-like
  strands (`tests-gpu/rod.gpu.test.ts`, the §8.3 groom's segment, stiffness and mass) settle to 2e-5 m/s in 60 s.

#### Tet contact (D5 slice 3, 2026-12-05, STE-3658)

```ts
const world = await World.create({ renderer, maxBodies: 8, maxParticles: 64 * 256, particlePairMarginFraction: 0.1 });
const cube = world.addParticles({ positions, masses, radius: cell / 2 })!;        // particles of half a cell
world.addTets(cube, tets, { youngs: 1e5, poisson: 0.3, collide: true });           // collides with other such bodies
```

Opt-in, absent by default; [FINDINGS](FINDINGS.md) 2026-12-05 (M4 Max only). Page: `examples/jelly-pour.html`.

- `addTets(set, tets, { …, collide: true })`: the body's particles collide with every other colliding tet body's
  and every self-colliding cloth's, as spheres of their radii (all particles collide with rigid bodies either way).
  It makes `set` self-colliding (`world.setSelfCollision`) and keeps every two particles that share a tet apart
  while that tet acts (the solver's no-collide list: 144 entries for a 3 × 3 × 3 lattice cube besides its 135
  records' own, tied to the tet's slot). `tets.collide` reads it. Removing the tets turns the set's self-collision
  off (unless another colliding tet body is on it). Refused where self-collision is (sleep, islands, fixed storage).
  - A disabled body (`setEnabled(false)`) collides with itself: its exclusions hold only while its tets act, as a
    disabled cloth's do. Sleep must never disable tet records: a sleeping body's exclusions would lapse with them.
- `particlePairMarginFraction` (`WorldOptions`, a number in (0, 1]): a pair of two particles rests at most this
  fraction of the smaller radius into each other instead of the World's contact margin (1 cm). It applies to every
  particle–particle pair in the World, self-colliding cloth's too (measured: two crosswise sheets of r 25 mm rest
  7.0 mm farther apart with 0.1). `collide` does not set it, but colliding bodies need it: two bodies' particles rest
  2r − margin apart, and a lattice face's centre is cell/√2 from its corners; with r = cell/2 and the 1 cm margin on
  3.3 cm cells that is 23.3 mm against 23.6 mm, so a particle can be pressed through the other body's face. The tests
  use 0.1 (31.7 mm).
- Measured (`tests-gpu/tet-contact.gpu.test.ts`, 0.1 m cubes of 3³ cells, r 16.7 mm, 20 iterations at 120 Hz): no
  two bodies' particles closer than 30.7 mm at rest in a drop, a stack of 4, a head-on meeting and a pour of 64 into
  an open box (none lost, every cube within 2% of its volume); a stack of 4 rests within 0.2 mm of its predicted
  height; a rigid box rests on a cube and a cube on a rigid box, particle centres 6.8 mm off the box.
- Limits:
  - Contact is particle against particle, found once a step: a pair closing by more than about a particle radius in a
    step can overlap before any contact exists (a 60 Hz cloth landing: 19 mm against 25 mm radii, with or without
    the pair margin). Keep speeds under r / dt.
  - Bodies spawned deep in each other may stay interleaved: two cubes overlapping by half a cube pushed apart
    (centroids 50 to 78 mm) but kept a pair at 29.8 mm, under the resting distance, after 2 s. Nothing knows which
    side of the other body a particle is on.
  - Every colliding set collides with every other self-colliding set (no choosing which meet).
  - `describe()` reports tets as a gap; their set's `selfCollision` alone would not reproduce the exclusions.
  - Cost: the no-collide list is a sorted list searched by halving (`ignored()`): at 1,000 cubes 279,000 entries, 19
    halvings. Step time with `collide` against without: [FINDINGS](FINDINGS.md) (a ratio under load, not a quiet
    figure).

#### TetMesh: drawing tet bodies (2026-12-05, STE-3658)

```ts
const cubes = wave.map((c) => c.tets);                                        // TetElements from addTets
scene.add(new TetMesh(world, cubes, { material, offset: radius }));           // one mesh, drawn from the GPU
```

Source: branch `ste-3658-tet-mesh`: `TetMesh` and `tetGeometry` in [`mesh.ts`](../src/lib/mesh.ts),
[`tet-surface.ts`](../src/lib/tet-surface.ts). Checked on the CPU only (`tests/tet-mesh.test.ts`): the drawing has
not been seen in a browser.

- **`TetMesh(world, tets, { material?, offset? })`:** a `THREE.Mesh` drawing one `TetElements` or a list of them as
  their boundary surfaces: the faces of exactly one tet, each wound so its normal points away from its tet's fourth
  particle (positively oriented tets, as `addTets` checks). Any tet list: a face two tets share is never drawn, and
  separate bodies (in one list or one set) are separate closed surfaces. A 3 × 3 × 3 lattice cube is 108 triangles
  on 56 of its 64 particles. `mesh.triangles` counts what it draws.
- Each vertex is a surface particle placed in the vertex shader at its slot (`tetSlot`), with no readback; its
  normal is the area-weighted normal of its one-ring on the surface, up to 8 neighbours (`tetRing0`, `tetRing1`),
  as `ClothMesh`'s (a longer fan keeps evenly spaced spokes; `mesh.droppedRingTriangles` counts what is left out,
  at each vertex: 24 per lattice cube).
- **Normals are smooth.** At rest a lattice cube's face vertices have the face normal exactly, its corners the
  diagonal and its edge vertices a normal between the two faces (0–10° off the bisector), so edges and corners are
  shaded round while the outline stays sharp. For jelly that suits (a soft cube's edges are round); a hard-edged
  look would need split normals: flat (each triangle its own vertices and the face normal, 3 × the vertices) or
  split at a rest crease angle (a ring per smooth group). Neither is built.
- **`offset`** (m, finite, ≥ 0, default 0): each vertex drawn that far out along its normal. The boundary passes
  through particle centres, so bodies resting on each other (2r − margin apart) are drawn almost two radii apart;
  the particles' radius draws them touching (the page uses it). At a corner the vertex lands on that radius's
  sphere.
- One mesh for many bodies is one draw call; once any of its `TetElements` is removed it draws nothing (their
  slots may be another set's), so make one mesh for each group removed together. Leave it at the identity
  transform; the material is one-sided (`FrontSide`); a material already used by another mesh is copied.
- Needs a renderer and `maxParticles`. Not yet: a visual mesh skinned to the tets (embedded by barycentric
  weights, roadmap item 1 step two), UVs, split normals.

#### Rayleigh damping (D3-6, 2026-12-04, STE-3653)

```ts
world.addDistanceConstraints(sheet, edges, { stiffness: 2e4, damping: 0.002 }); // β = 2 ms
world.addBending(sheet, cloth.topology.hinges, { stiffness: 1e-3, damping: 0.002 });
const cloth2 = world.addCloth(geometry, { stretch: 2e4, bending: 1e-3, damping: 0.002 });
```

Opt-in, absent or 0 everywhere. Design, acceptance and the convergence answer: [CLOTH_DESIGN](CLOTH_DESIGN.md)
"D3-6 progress note"; measurements: [FINDINGS](FINDINGS.md) (M4 Max only).

- `damping` β (seconds, finite, ≥ 0; negative, NaN, ±Infinity or an f32 overflow throws a
  `RangeError`; `null`/`undefined` are absent) on `DistanceOptions` and `BendingOptions`:
  stiffness-proportional (Rayleigh) damping. Each element resists its own rate of stretch (a distance
  pair: the force −β k (n·(v_a − v_b)) along it) or of fold (bending: −β k c K_i Σ K_l v_l), v the
  displacement over the step / dt, solved implicitly in the same Newton step: each row adds (β/dt) k to
  its Hessian; a distance row's damping force also joins its geometric stiffness (without it a stiff
  damped edge diverged). A rigid translation is never damped (nor a rigid turn of a pair). For a mode
  of angular frequency ω it adds about βω/2 to the damping ratio, on top of backward Euler's own
  (measured: a CPU oscillator's added ratio equal to backward Euler's exact prediction to three
  figures, a GPU sheet's first mode 7–9% above it; `tests/rayleigh-damping-ref.test.ts`,
  `tests-gpu/rayleigh-damping.gpu.test.ts`). So β ≈ 2ζ/ω for an added ratio ζ.
- k is the material stiffness, not the ramping penalty: the damping coefficient β k is the same from
  the first step, as a material's would be.
- Throws on a distance with `stiffness: 'hard'` (a hard element already holds its length) and on a
  rigid-body end (`{ body }`; the rows are in the particle primal only: particles and `{ point }`s). A
  world point does not move. `DistanceConstraints.damping` and `BendingElements.damping` report it;
  `setEnabled(false)` (stiffness 0) stops it with the element.
- `addCloth({ damping })`: β on every finite stretch edge, cross spring (`bend`) and bending element
  (`bending`); a hard stretch edge takes none; `repaint` keeps it.
- Cost: the first damped element in a World recompiles the particle pipelines once; then no extra
  dispatch, buffer or binding (each damped row is a few multiply-adds where its element is already
  evaluated).
- Solver level: `GpuSolver3D.appendDistances` and `appendBends` specs take `damping`;
  `enableDamping`, `dampingCode`, `checkRayleighDamping`; the CPU reference's
  `DistanceConstraint.damping` and `QuadraticBending.damping` (opt-in, the oracle unchanged at 0), which
  the GPU is validated against. VBD mode (`solver.vbd`) ignores them.
- What it does not do: it does not speed a creeping sheet to rest (that is the iterations per
  simulated second, and damping slows it), and it does not damp a swing, a fall or a sway, which are
  gravity's and rigid motions; it damps stretch and fold vibrations. It does not improve a
  garment-like drape at 60 Hz (more peak strain, the drape moved by up to 0.06); there, 20 iterations
  without damping settle near a 240 Hz reference and 40 (or 120 Hz × 20) hold the landing's peak strain
  near 3% ([CLOTH_DESIGN](CLOTH_DESIGN.md) "D3-6 progress note").

#### Self-collision (D3-7, 2026-12-04, STE-3653)

```ts
const world = await World.create({ renderer, maxBodies: 16, maxParticles: 8192, iterations: 10 });
const a = world.addCloth(sheet, { matrix: m1, selfCollision: true })!;  // collides with itself
const b = world.addCloth(sheet, { matrix: m2, selfCollision: true })!;  // and with a
const c = world.addCloth(sheet, { matrix: m3 })!;                       // neither: passes through both
```

Opt-in, absent by default (C1 of [CLOTH_DESIGN](CLOTH_DESIGN.md) §4.3; departures and acceptance in its
"D3-7 progress note"; [FINDINGS](FINDINGS.md) 2026-12-04).

- `addCloth({ selfCollision: true })`: the cloth's particles collide with each other and with every
  other self-colliding cloth's, as spheres of `thickness`, vertex against vertex, with the contacts'
  friction. A pair collides only when **both** particles are self-colliding. `cloth.selfCollision`
  reads it; it is fixed at `addCloth`. Not a boolean: throws.
- **Excluded pairs:** two particles joined by an edge or a cross spring (`bend`), while that element
  holds; the two vertices opposite each interior edge (`topology.bendPairs`), while that edge holds. A
  disabled cloth (`setEnabled(false)`) collides with itself. `repaint` keeps the exclusions.
- **Per set, public since STE-3737 (2026-12-04):** `addCloth` makes its cloth with these calls, which any
  particle set can use (`addCloth({ selfCollision })` steps bit for bit as before: the same state hash on
  `main` at `fabd74a` and after, for `bend` 0 and 20).
  - `world.setSelfCollision(set, on)`: the set's particles collide with each other and with every other
    self-colliding set's, from the next step (off again with `false`). The refusals above apply.
  - `world.excludeWhileHeld(set, d, list)`: `list` a `Uint32Array` of `(k, a, b)` triples; particles `a`
    and `b` of `set` (different) do not collide while record `k` of distance constraints `d` holds, from
    the step that places `d`. Gone when `d` (or the set) is removed. The list is copied. Throws for a set
    or constraint that is not live in this World, or a triple outside them.
  - `world.isSelfColliding(set)`.
  - **Limits:** every self-colliding set collides with every other one (no choosing which sets meet
    which), and every pair kept apart is tied to a distance constraint (none held apart on its own).
  - Scene spec version 4 holds both (`particleSets[i].selfCollision`, `excludeWhileHeld`): "Self-collision
    in scene spec version 4" below, and SCENE_SPEC.
- **Limits:** vertex–vertex only (no vertex–triangle or edge–edge, D8): a vertex passes between another
  layer's spheres where they leave a gap (`thickness` ≥ 0.36 × spacing closes it at rest; 'auto' is
  0.5). Detected once a step, so a pair closing by more than about `thickness + 2 × margin` in one step
  can overlap and recovers slowly, and layers passing by more than 2 × `thickness` a step can tunnel:
  pick `dt` for the speeds (a 1 m sheet folding onto itself needed 120 Hz). Refused in a World made with
  `sleep` (throws, before a slot is taken), and by a solver with `islands` or fixed storage (a World
  with particles is adaptive already).
- Composes with `strainLimit` and `bending`. The first self-colliding cloth compiles the self-collision
  broadphase (once; no extra dispatch, buffer or binding).
- Solver level (`three-avbd/advanced`): `GpuSolver3D.setSelfCollisionRanges([{ first, count }])` (particle
  slot runs, replacing the previous ones), `excludeParticlePairs([{ a, b, slot }])`, `selfCollisionCode`.
- Cost and behaviour (M4 Max only, [FINDINGS](FINDINGS.md) 2026-12-04, near the origin): at 10
  iterations a hanging sheet costs 1.00× to 1.03× the wall time of the same sheet without it (2.5k to
  40k particles), a crumpled one 1.44× to 1.95× (its contacts and colours). Two sheets dropped crosswise
  keep every non-excluded pair 21.7 mm apart or more (r 25 mm) at 10, 20 and 40 iterations; piles of
  16 to 64 sheets of 32 × 32 stay finite with no pair under 12 mm (r 16.1 mm).

#### Vertex–triangle self-contact (S1, 2026-12-08, STE-3691)

Edge–edge rows since S2 (2026-12-09); the anchor keeps S1's name.

```ts
const a = world.addCloth(sheet, { matrix: m1, thickness: 0.002, selfContact: 'triangles', selfThickness: 0.004 })!;
const b = world.addCloth(sheet, { matrix: m2, thickness: 0.002, selfContact: 'triangles', selfThickness: 0.004 })!;
world.setSelfContact(b.set, null);                              // off again
world.setSelfContact(ropes, { thickness: 0.004, triangles });  // any set, with its triangles
```

Opt-in, absent by default ([SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md); its S1 progress note and
[FINDINGS](FINDINGS.md) 2026-12-08 hold the measurements, M4 Max under headless Dawn only).

- `addCloth({ selfContact: 'triangles', selfThickness })`: every vertex of the cloth keeps the pair's
  thickness (half of each set's `selfThickness`) from every triangle of this cloth and of every other set in
  self-contact, on the side it came from, except triangles it is a corner of. `selfThickness` defaults to a
  fifth of the particle radius (a tenth of the median edge with `thickness: 'auto'`). Not with
  `selfCollision` (a set uses spheres or triangles). `cloth.selfContact` reads it.
- `world.setSelfContact(set, { thickness, triangles? } | null)`: the same for any particle set, from the
  next step; `triangles` are particle index triples of the set (default: the cloth's, for a set made by
  `addCloth`); `null` turns it off. `world.selfContactOf(set)` reads it. Each particle stays a sphere of its
  radius against rigid bodies, as before; sets in self-contact do not collide as spheres.
- How: each step a vertex within the pair's thickness plus how far the pair can close in the step (at last
  step's velocities) of a triangle gets a contact row like a rigid contact's (normal and friction, ramped
  penalty, warm start), acting on the vertex and the triangle's three corners by their barycentric weights.
  The side is taken when the pair is first found and kept while it stays found.
- With the default `clashFallback`, [small clashing mesh buckets](SELF_CONTACT_DESIGN.md#small-clashing-mesh-buckets)
  use ordered particle updates (STE-4435, 2027-01-02). Use `clashFallback: 'serial'` for replay
  with larger buckets.
- Edge–edge (S2, 2026-12-09): every edge of the triangles also keeps the pair's thickness from every edge it
  shares no particle with, when both closest points are inside the segments (at an endpoint the vertex–triangle
  row holds it), through a row on the four particles at the closest points. A wrung sheet stays uncrossed to 6 s
  at τ 4 mm (`examples/nedo-twist-scene.ts`); a stack folding over a sphere still crosses at the fold, and edge–edge
  detection costs GPU time even on a flat cloth (+4.5 ms a step over vertex–triangle on 10K vertices) ([FINDINGS](FINDINGS.md)
  2026-12-09).
- **Limits:** a pair that is found already crossed is kept crossed. No contact events for particles;
  `readContactList` reports a mesh contact as a pair `(v, t₀)` (vertex–triangle, `rA` the barycentric weights) or
  `(a₀, b₀)` (edge–edge, bit 25 also set, `rA` the parameters `s`, `t`) whose `feature` has bit 30 set.
  `describe()` reports it as a gap (scene spec in S3); `save`/`restore` fingerprint it. Refused in a World made with
  `sleep`, with CCD (`World.ccd`: an impact and a mesh contact share a key bit), and by a solver with islands or fixed
  storage.
- Solver level (`three-avbd/advanced`): `GpuSolver3D.setMeshContact(meshes, { candidatesPerVertex, candidatesPerEdge, marginFraction, edges, pad })`
  (particle-region runs `{ first, count, thickness, triangles }`, replacing the previous ones; one candidate pool of
  8 a vertex and 1 an edge by default; `edges` `'hash'` or `'off'`, default `GpuSolver3D.meshEdgeMode`, `'hash'`;
  `pad` `'relative'` or `'directional'`, default `GpuSolver3D.meshPad`, `'relative'`, opt-in since 2026-12-09, missed its aim),
  `readMeshContactCounters()` (`listed`, `edgeListed`, `dropped`, `slotScans`), `meshContactCode`. The CPU reference has the
  same rows (`Solver.selfContact = new SelfContact(meshes)`, `.edges`, `src/avbd3d/ref/self-contact.ts`), which the GPU
  matches within 2.7e-8 m (vertex–triangle) and 2.6e-7 m (edge–edge) over two steps from seeded states
  (`tests-gpu/mesh-contact.gpu.test.ts`; bound 1e-6 m a step).

#### Particle iterations (2026-12-04, STE-3653)

```ts
const world = await World.create({ renderer, maxBodies: 64, maxParticles: 4096, iterations: 10, particleIterations: 24 });
world.particleIterations = 30;    // between steps; null: as `iterations` again
```

Opt-in, absent by default (absent, null or equal to `iterations`: the same modules and the same dispatches as before).

- `particleIterations` counts the particle (cloth) solve's iterations a step; `iterations` then counts the rigid
  bodies'. One loop runs the larger count. An iteration past the rigid count runs the particle primal passes and
  updates only the rows with a dynamic particle (cloth edges, strain limits, bending, particle contacts with rigid
  bodies and with each other); one past the particle count runs the rigid primal and updates only the rows with a
  dynamic rigid body (joints, rigid contacts, and again particle–rigid contacts). A row with neither keeps what the
  last full iteration left. So the cloth's extra iterations cost the cloth's passes only, and a rigid stack apart
  from any cloth is bit for bit what `iterations` alone gives (and the reverse; `tests-gpu/split-iterations.gpu.test.ts`).
- A nonnegative safe integer; needs `maxParticles` (throws otherwise, at `World.create` and on the setter);
  refused with custom solve shaders. Not carried by snapshots (set it again after `restore`). The first step with
  unequal counts compiles the split duals once (a second solve module).
- Solver level (`three-avbd/advanced`): `GpuSolver3D.particleIterations` (null: as `params.iterations`).
- Measured (M4 Max only, [FINDINGS](FINDINGS.md) 2026-12-04, "Particle iterations apart from rigid ones"):
  - The running garment crowd's capes reach 2.68% with `iterations: 10, particleIterations: 24`, at +77% over
    10 iterations (6.2 against 3.5 ms a step at 64 figures), against +106% for 24 uniform.
  - The ragdolls on cloth keep no body through, up to 200 ragdolls, with `iterations: 10, particleIterations: 30`, at
    63% of the all-30 cost. At 450 that is marginal.
  - The reverse (rigid 30, particles 10) lets bodies through.

### Target groups (D2-1, 2026-12-03, STE-3655)

Additive and opt-in on a World made with `maxTargets`; nothing changes for one made without it
(fake-device fingerprint unchanged, `tests/world-particles.test.ts`). Source:
[`particles.ts`](../src/lib/particles.ts), [`world.ts`](../src/lib/world.ts),
[`target-poses.ts`](../src/lib/target-poses.ts); design: [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md)
§2.2 and §7.1. A skeleton's bones are one range of target records, posed with one call a frame.

```ts
const world = await World.create({ renderer, maxBodies: 64, maxTargets: 32, dt: 1 / 120 });
const bones = world.addTargets(20)!;                  // null when no run of 20 free records is left
bones.target(3).drive(forearmProxy);                  // each member is an ordinary Target
world.attach(cape, 0, bones.target(7));
const matrices = new Float32Array(16 * 20);           // reused: nothing is allocated per frame
// each frame, after the animation and root.updateMatrixWorld(true):
for (let i = 0; i < 20; i++) matrices.set(boneObjects[i].matrixWorld.elements, 16 * i);
bones.setMatrices(matrices);                          // one validation loop; one upload at the next step
world.update(frameSeconds);
```

- `world.addTargets(count, poses?) → TargetGroup | null`: `count` contiguous target records, first
  fit into the free records (freed ones, then the unused tail); `poses` is 7 numbers per target
  (position xyz, rotation xyzw), default every target at the origin with no rotation. A new group
  is placed by a jump at its first step (as `addTarget`); a set before that step moves from there.
  Null when no run fits. Throws without `maxTargets` and for a `count` that is not a positive integer.
- `TargetGroup`: `count`, `first` (the first member's record), `alive`, `target(i)` (the same
  `Target` handle each time), `targets`, `remove()`.
- `group.setPoses(poses, { teleport? })`: 7 numbers per member, `count` members, a `Float32Array`
  or any array. `group.setMatrices(matrices, { teleport? })`: 16 numbers per member, column-major
  4x4 world matrices (`Object3D.matrixWorld.elements`, one after another). Both are all or nothing:
  a call that throws changes nothing and writes nothing. The host path allocates nothing per
  target: validation and packing run over typed arrays into the group's own buffer, and at the
  next step the World writes the whole run with **one** `writeBuffer` (the first step after
  `addTargets` is two: the placement, then the poses). A step with nothing set writes nothing;
  the step after a frame that was set, with no new set, writes the run once more to hold it still
  (as for a single target). Several calls before a step: the last one's poses, and a `teleport` in
  any of them makes the step's write a teleport of every member (a respawn; an ordinary call is
  motion, and driven bodies get a velocity). Interpolation across the steps of an `update` is
  the single target's: step `k` of `n` is `(k + 1)/n` of the way from the last frame's poses.
- **`setMatrices` and scale.** The position is elements 12 to 14. The rotation is that of the
  upper 3x3 with each column divided by its length (a quaternion from the matrix by the usual
  four-branch extraction, normalised). **A uniform scale is dropped**: a target has a position and
  a rotation only, so the offsets of what it drives and holds are in world units, not bone units.
  The bottom row is not read. Refused, with `TypeError` or `RangeError` naming the target: column
  lengths differing by more than 1e-4 relative (non-uniform scale), a zero column, columns not
  orthogonal (|cos| above 1e-3: shear), a mirror (negative determinant), a non-finite element read, a
  translation that is not finite f32.
- A member is a `Target`: `attach` and `drive` work on it (`world.attach(set, i, group.target(k))`,
  `group.target(k).drive(body)`), `target.position`/`rotation` read the group's poses as last set,
  and `world.targets` lists it. Its pose is the group's: **`member.set` and `member.remove` throw**
  (a member written alone would be overwritten by the group's next write, and a freed record inside
  a run would be written over a later owner's). `group.remove()` removes every member as
  `Target.remove` does (attachments go, driven bodies stop where they are) and gives the run back.
- `three-avbd` exports `TargetGroup`; `TargetStage3D.write` (reached by `GpuSolver3D.writeTargets`)
  is allocation-free per pose and unchanged in what it writes and throws.
- Measured (host JavaScript only, stub device, Node 25, M4 Max, 500 frames after 200 warm-up, 2026-12-03,
  other jobs running on the machine; not GPU time, and no claim for the M1 or GTX 1080): the stage
  write at 150 / 1,500 targets 0.011 / 0.091 ms a frame (the design's per-pose-array path: 0.133 /
  1.27); `setPoses` 0.007 / 0.039 ms; `setMatrices` 0.015 / 0.134 ms; `setMatrices` plus a
  `World.step` 0.024 / 0.245 ms against 0.075 / 0.624 ms for one `Target.set` per target and a
  step (150 / 1,500 uploads a frame against one). Heap growth over 3,000 `setPoses` calls at 1,500
  targets was 4.3 MB (about 1.4 kB a call, a few boxed numbers; no object per pose).
- Limits: a group is written whole (every member's record each time any is set; one call poses
  all of them), and a skeleton under a non-uniformly scaled parent has no rigid pose to give.
  Three.js updates `matrixWorld` in `updateMatrixWorld` (which `render` also calls): read the
  matrices after the animation update and `root.updateMatrixWorld(true)`, or they are a frame old.

### Pins and batch attach (D2-2, 2026-12-03, STE-3655)

Additive on a World made with `maxParticles` and `maxTargets`; nothing changes for an attachment made
as before (fake-device log of a World with particles, targets, hard, ramped and world-point
attachments, a drive, pin and unpin equal to `origin/main` at 46a00a8 apart from the targets
module's text, `tests/world-particles.test.ts`). Source: [`world.ts`](../src/lib/world.ts),
[`particles.ts`](../src/lib/particles.ts), [`targets.ts`](../src/avbd3d/gpu/targets.ts),
[`wgsl-targets.ts`](../src/avbd3d/gpu/wgsl-targets.ts); design: [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md)
§5.1 and §7.1 (with its D2-2 progress note in §10).

```ts
const collar = world.attach(cape, [0, 1, 2, 3, 4, 5, 6, 7], bones.target(7), { stiffness: 'pin' }); // one handle
const hem = world.attach(cape, [56, 63], hand, { local: [[0, 0, 0], [0.7, 0, 0]] });           // hard, points given
collar.remove();                                                    // the collar falls (mass back, from rest)
```

- `world.attach(set, indices, to, { local?, stiffness? })`: `indices` a non-empty list (any
  `ArrayLike<number>`, no particle twice) held as **one** `Attachment`, to a target, a body or a world
  point as for one particle; `local` one point per particle, as a list of `[x, y, z]` or flat
  (`3n` numbers), or left out (each particle where it is in that frame now; a world point takes none).
  `Attachment` gains `indices`, `locals` (frozen) and `count`; `index` and `local` are the first
  particle's. One ball joint per particle, as `n` single attachments make; `remove()` lets go of all.
- `stiffness: 'pin'` (a `Target` only, a group member included; a body or world point throws): each
  particle has **mass 0 while pinned** and its target moves it, so it lies exactly on the target's
  pose applied to its `local` at the end of every step, with no lag (a hard attachment trails a fast
  target by about a centimetre). The cloth hangs from it through its constraints. No joint record.
  A teleport puts it on the new pose at rest. Removing the attachment (or its target or set) unlinks
  it and gives it back its mass from the next step, **from rest** (its velocity zeroed). A particle
  has at most one pin (a second throws); a pinned particle may also hold other attachments.
  `set.isPinned(i)`, `pin(i)` and `unpin(i)` keep meaning the set's own pin: a pin attachment holds
  the particle at mass 0 whatever they say, and leaves `isPinned` as it was. A frame in which a
  pinning target moves is not a manifold-reusing step (as for driven bodies).
- Measured (M4 Max, Dawn, 2026-12-03, `tests-gpu/world-pins.gpu.test.ts`; other GPU jobs running;
  no claim for the M1 or GTX 1080): a pinned sheet corner on a target on a 0.5 m circle at π m/s,
  compared with the target's interpolated pose after **every** step: largest distance 6.1e-12 m at
  1 step a frame, 1.5e-8 m at 2 and 2.2e-8 m at 4 (bound 1e-6 m, SKELETON_COUPLING_DESIGN §9.2
  case 7). An 8 × 8 sheet hung from a batch of 8 pins, carried 1 m and turned 45 degrees: pins within
  1.2e-7 m each frame. A 0.5 m teleport: pins on the new pose at 0 m/s; the sheet's peak speed 0.67
  m/s over five steps (an ordinary set of the same move: pins 60 m/s, sheet 38.5 m/s), after which it
  swings as a pendulum let go aside. Unpinned and reused-slot particles fall as free particles
  (within 5.5e-5 m of implicit Euler over 30 steps). Pins on target-group members within 1.0e-7 m.
- Limits: a pin is a point (no rotation; a particle has none). Skinned pins over several bones:
  see "Skinned pins and anchors" below (D2-3). A teleport moves the pins only: the rest of the sheet is pulled across over steps and then
  swings (moving the whole cloth is D2-6's `ParticleSet.transform`). Attaching uses the particle's
  position as the World last knew it (a readback or as added): a pin made far from that jumps there
  at its first step.

### Skinned pins and anchors (D2-3, 2026-12-03, STE-3655)

Additive on a World made with `maxParticles` and `maxTargets`; a World with no skinned attachment
compiles the D2-2 targets module text byte for byte and makes, writes and dispatches what it did
(`tests/world-particles.test.ts`, `tests/gpu-targets.test.ts`). Source: [`world.ts`](../src/lib/world.ts),
[`particles.ts`](../src/lib/particles.ts), [`targets.ts`](../src/avbd3d/gpu/targets.ts),
[`wgsl-targets.ts`](../src/avbd3d/gpu/wgsl-targets.ts); design: [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md)
§5.2, §5.3 and §7.1 (with its D2-3 progress note in §10).

```ts
const bones = world.addTargets(20)!;                              // a skeleton's bound bones
// Collar: pinned on the skin, four bones per particle as a Three.js geometry stores them
world.attach(cape, collar, { targets: bones, bones: skinIndex, weights: skinWeight }, { stiffness: 'pin' });
// Hem: a soft follow (ramped to 2e3 N/m) of a blend of two bones, the same weights for each particle
world.attach(cape, hem, { targets: [bones.target(3), bones.target(4)], weights: [0.3, 0.7] }, { stiffness: 2e3 });
bones.setMatrices(boneMatrices);                                  // each frame, then world.update
```

- `world.attach(set, index | indices, skin, { local?, stiffness? })` with `skin` a `Skin`:
  `{ targets, weights, bones? }`. `targets` is a `TargetGroup` (its members, in order) or a list of
  `Target`s, all live in this World. **With `bones`**: four indices into `targets` per particle and
  `weights` four per particle (Three.js `skinIndex.array` and `skinWeight.array` for the particles,
  in `indices` order). **Without**: `targets` (1 to 4) are every particle's influences and `weights`
  one per target. Weights are finite and at least 0, normalised per particle (a sum of 0 throws
  `RangeError` naming the particle); influences of weight 0 are left out and their bone index is not
  read. Everything is checked before anything is taken.
- Each particle follows **Σ wᵢ Tᵢ(localᵢ)** over its influences, each target interpolated across the
  frame's steps (lerp and slerp, as for one target) before blending. `local` (optional) is each
  particle's point in each influence's frame, flat, x, y, z per influence slot (4 slots with `bones`,
  else one per target); by default it is where the particle is now in each target's frame (as its
  record holds it when the next step starts), so the blend starts on the particle.
- `stiffness: 'pin'`: a skinned pin, mass 0 while pinned, landing exactly on the blend at the end of
  every step; if any of its targets is teleported, it is set on the blend at rest. `'hard'`
  (default) or a stiffness (N/m): a world ball joint whose anchor the blend moves (a skinned anchor,
  after `warmStartJoints` as for a target's attachment, or before it on a teleport); a finite
  stiffness is the soft "follow the skin" of §5.3, ramped as any finite attachment.
- `Attachment.skin` (`AttachmentSkin`): `targets`, and per particle its `influences` (`target`, an
  index into `targets`; `weight`, normalised; `local`), frozen; `to` is null; `local` / `locals` are
  where the blend put each particle when attached (world). Removing the attachment, **any target it
  uses**, its group or its set removes it, frees its records (a head and one per two influences) and
  gives pins their mass back from rest. Types `Skin`, `AttachmentSkin` and `AttachmentInfluence` are
  exported; no class was added.
- Measured (M4 Max, Dawn, 2026-12-03, `tests-gpu/world-skinned-links.gpu.test.ts`; other GPU jobs
  running on the machine; no claim for the M1 or GTX 1080):
  - Pins on two and four influences of a target group posed with Three.js `Matrix4.compose` matrices
    (scale 1.3, dropped), four bones moving and turning differently, weights summing to 4 and 3.5:
    largest distance from the blend computed in the test (f64, from the poses it set) after every
    step, 3.6e-7 / 2.7e-7 m at 1 step a frame, the same at 2, 4.8e-7 / 2.7e-7 m at 4 (bound 1e-6 m).
  - A 9 × 3 strip pinned across an elbow (forearm turning 90° about y over 1 s; forearm weight rising
    linearly from 0 to 1 over 0.2 m): pins within 4.8e-8 m of the blend, the pinned row's turning at
    each pin within 1.9e-6 rad of the blend's (largest turn 0.93 rad), the free rows stretched at most
    0.89%, the bottom row on average 1.1 cm from straight below its pin over 1.25 s (bound 2 cm, set
    after this measurement: the blend lengthens the pinned row to 0.4065 m over the free rows' 0.4 m).
  - A hard skinned anchor (two targets either side of a point on a 0.5 m circle at π m/s) trails
    exactly as a plain hard attachment to a target on the point: 1.148e-2 m at 2 steps a frame, 9.32e-3
    m at 4, both ways; the anchor read back is within 2.2e-8 m of the blend.
  - Soft follow, a 0.1 kg particle at rest: at 1e3 N/m it sags 9.81e-4 m, **an effective stiffness
    of 999.9 N/m**; at 1e5 N/m it sags 1.185e-4 m, **8.28e3 N/m (8.3%)**, the ramp's equilibrium of
    §5.3. A plain ramped attachment of the same stiffness sags the same in both cases.
  - Teleporting one of two influences 0.5 m: pins on the new blend (3.2e-7 m) at exactly 0 m/s, the
    sheet's peak speed 0.76 m/s (an ordinary set: pins 60 m/s, sheet 54 m/s).
  - Removing one influence's target frees its pins, which fall freely (5.5e-5 m from implicit Euler
    over 30 steps) while the others stay put; removing the group frees the rest; a set in the reused
    particle slots falls freely while new targets in the freed records move; a new skinned pin there
    lands on its blend.
- Limits: linear blend skinning only (no dual quaternions), no bone scale (a target has none), and a
  skinned pin is exactly on the blend of the bind data given: whether that matches a rendered skinned
  mesh depends on the same weights and bind points. A soft follow much stiffer than its load needs
  settles below its stiffness (above). No damping relative to the skin (§5.3). `local` takes points in
  each bone's frame in world units, not a bind pose (`bind`, §7.1, was not built).

### Capsules

2026-12-03, STE-3340 ([SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md) §3.3, D2-4); source
`main` at `46a00a8` plus the `ste-3340-capsule` branch, merged with `main` at `8a6532f`. Measured on the M4 Max only.

- **Record.** Shape code `SHAPE_CAPSULE = -2` (`angVel.w`, exported from `avbd3d/gpu/layout.ts`),
  `size = [2r, 2(h + r), 2r]`, axis local y, bounding radius `h + r` in `moment.w`. Mass and principal
  moments are a solid cylinder's plus two half balls' (`capsuleMassProperties`, checked against a
  slice integration). The solver applies principal moments about the world axes (as upstream
  avbd-demo3d does for every body), so a capsule lying on its side rolls with its transverse moment:
  5.6 times its axial one for r = 0.2, h = 0.4 (down 10°, 0.466 m/s² where the axial moment gives 1.155).
  Since STE-3696 (2026-12-03), opt-in `bodyFrameInertia` applies them about the capsule's own axes: it
  then rolls at 1.144 m/s² ([Body-frame inertia](#body-frame-inertia-opt-in--2026-12-03-ste-3696)).
- **Pairs.** Capsule with box (face: two clipped ends; edge parallel within `|cos| > 0.99`: two;
  else one point), convex hull (the same, over the hull's faces and edges:
  [Capsules against hulls](#capsules-against-hulls--2026-12-30-ste-4440)), sphere (one), particle (one), capsule (one, or
  up to three when nearly parallel), static mesh
  (since WC-5, 2026-12-03: up to four manifolds of one or two points;
  [Static meshes](#static-meshes-wc-4-2026-12-03-ste-3343)).
  Checked against the f64 reference and a closest-point oracle on 300 random pairs per kind
  (`tests-gpu/capsules.gpu.test.ts`). Capsule contacts are evaluated at the step-start rotation, like
  sphere contacts, and keep no sticking anchors.
- **Refused, with an error naming the reason:** SDF collisions
  (`enableSdfCollisions` with a live capsule, `addCapsule` under SDF); collision backends; custom
  contact shaders. `capabilities.capsules` and `capabilities.capsuleHullCollisions` report this.
- **Variants.** The first capsule recompiles the contacts modules with the capsule code; no storage
  binding is added (the contacts layout stays at eight, nine with native hulls). Rays use the capsule
  raycast variant from then on. A World without capsules is unchanged.
- **Contact keys.** Capsule–box and capsule–capsule contacts set bit 29 (the descriptor's `sdfRolling`
  field, whose note now says so) with the sphere tag `3 << 24`; capsule–sphere and capsule–particle
  contacts are `SPHERE_FEATURE`. The descriptor's masks, layout and version are unchanged.
- **Not yet:** scene spec capsules (version 2, D2-7), the harness's backends and a capsule SDF body
  binding. (Query snapshots cover capsule bodies since 2026-12-03, STE-3344:
  [Query snapshots](#query-snapshots--2026-12-03-ste-3344); speculative particle contacts, D2-5:
  [Speculative particle contacts](#speculative-particle-contacts-d2-5-2026-12-03-ste-3655).)


### Capsules against hulls — 2026-12-30, STE-4440

Source `main` at `55cb7471` plus the `ste-4440-capsule-hull` branch. Until then a World refused to hold the two together. Now
they collide wherever hulls do, as bodies or as compound parts, in any mix and any order of adding. Nothing to turn on;
`capabilities.capsuleHullCollisions` says whether the World's hulls are native (else the capsule meets the hull's box).

```mermaid
flowchart LR
  C[capsule body] --> P{pair}
  H[native hull body] --> P
  P -- "both bodies" --> N["contacts module: capsulePair → capsuleHull"]
  P -- "either is a compound part" --> G["geometry module: collideHullPieces → capsuleHull, keys repacked for the parts"]
```

- **Contacts.** The normal is the direction between the closest points; with the capsule's axis through the hull, the shortest way out
  (faces, and an edge across the axis when it is over 5 % shorter). A capsule lying on a face gets a contact at each end of the
  part over the face, one along an edge (within 8°) at each end of the shared length and at the closest point, and any other
  the closest point alone. These are the box's rules, so a box made as a hull rests a capsule as the box does, but for one case: past
  a corner, along an edge, a box keeps the corner alone and a hull both ends.
- **Variants.** [`wgsl-capsule-hull.ts`](../src/avbd3d/gpu/wgsl-capsule-hull.ts) is in a contacts module that has both hulls and
  capsules, and in the geometry module once a capsule (body or part) and a hull that goes through it are both there
  (`useCompoundParts`, sticky, compiled before a slot is taken). Every other module is the text it was. No binding, buffer or layout
  changes.
- **Continuous collision** treats the pair as it does a capsule and a box.
- **Checked** (`tests-gpu/capsule-hull.gpu.test.ts`, M4 Max): 2,000 random poses against exact geometry in f64, 1,400 poses against the box,
  rest and rolling, compounds, a heap, and fast bodies with `ccd`; `tests-gpu/units.gpu.test.ts` for scale.
  Numbers and costs: [FINDINGS](FINDINGS.md) 2026-12-30. On screen: [examples/sweets.html](../examples/sweets.html).

### Static meshes (WC-4, 2026-12-03, STE-3343)

Source: branch `ste-3343-mesh-contacts` on `ste-3343-mesh-traversal` (`89535da`). Design:
[WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §1, §4.3, §7.1, with the WC-4 progress note at its end.

```ts
const level = world.addStaticMesh(geometry, {   // a THREE.BufferGeometry (position, index) or { positions, indices? }
  position, rotation,                           // where the geometry's own frame goes
  friction: 0.6, group, collidesWith, reportContacts,
  doubleSided: false,                           // triangles collide from their front only (counter-clockwise)
  edgeAngle: 5,                                 // degrees: sharper convex creases are active edges
  weld: 1e-5,                                   // relative to the bounding box diagonal
});
level.shape;   // 'mesh'; level.fixed is true
level.cook;    // { triangles, welded, degenerate, duplicate, boundaryEdges, activeEdges, depth, ... }
```

- **What collides:** spheres, capsules (since WC-5, 2026-12-03, branch `ste-3343-capsule-mesh` on `main` at
  `4f90688`), boxes and hulls (since WC-6, 2026-12-04, branch `ste-3343-box-hull-mesh` on `main` at `9ec4ee3`)
  and particles, against every triangle (face, edge and vertex regions; seams between flat triangles
  never tilt a contact, so a ball or a capsule rolls and slides over a triangulated floor as over one box). A
  capsule lying on a face has two contacts (the ends of its part over the triangle), along an active edge it is
  parallel to, two; else one; a capsule across many triangles keeps its two extreme points per normal.
  A box or hull keeps up to 4 points per normal (its extremes, and its deepest point when that is 1e-4 m
  deeper than them); on an 8-buffer device a hull collides as its box, as everywhere else. Compounds are refused
  (WC-10).
  Raycasts hit meshes from both sides. Query snapshots refuse a World with a mesh (no query kernel yet).
  A ball can touch a mesh with up to four manifolds (one per normal); contact events still report one `begin`
  per pair and step.
- **One-sided:** a sphere or capsule whose centre is behind a triangle by more than min(radius, 10 cm), or a box
  or hull whose centre is behind it by more than min(smallest half extent, 10 cm), passes through it, and lands on its front if it rises past it; `doubleSided` collides from both sides.
- **The body** is fixed and sits at the centre of the mesh's box (`level.position`), not at the geometry's own
  origin. It moves as any fixed body does (since WC-11, 2026-12-04:
  [Kinematic meshes](#kinematic-meshes-wc-11-2026-12-04-ste-3343)). `setFixed`, `setSensor(true)` and the sensor,
  mass and `velocity` options of `addStaticMesh` throw; `remove()` frees its record.
- **Refused (throws, changing nothing):** fixed storage (`capabilities.staticMeshes` is false there), SDF
  collisions, a collision backend, custom contact shaders, a World with sensors, non-finite positions, no
  triangles left after cleaning, more than 2²¹ triangles.
- **Cost:** the first mesh compiles four small modules and a staging buffer (288 B a geometry manifold, sized
  from the bodies in use before each step and grown like contact storage, STE-3699); a World that never adds one compiles, writes and dispatches exactly what it did. A mesh
  and a dynamic capsule, box or hull together compile one more module (a variant of `geometryContacts`, either
  order, again when another of those kinds arrives); a mesh World without them compiles exactly WC-4's.
  Measured on the M4 Max only: [FINDINGS](FINDINGS.md) "Static meshes".

### Kinematic meshes (WC-11, 2026-12-04, STE-3343)

Source: branch `ste-3343-wc11-kinematic-meshes`, from `main` at `971a0ef`. Design:
[WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) decision 7, with the WC-11 progress note at its end. Tests:
`tests-gpu/kinematic-mesh.gpu.test.ts`.

```ts
const deck = world.addStaticMesh(geometry, { position: [0, 1, 0] });
deck.moveTo([x, 1, 0]);                         // slides there over the next update's steps, carrying what rests on it
target.drive(deck);                             // or follows a kinematic target
deck.set({ angularVelocity: [0, 0.5, 0] });     // or keeps moving: a turntable, a conveyor
```

- **A static mesh moves as any fixed body does.** `moveTo`, `Target.drive` and `set({ position, rotation,
  velocity, angularVelocity })` work on it as on a fixed box. What rests on it is pushed and carried, with the same
  static friction and warm starts as on a box. Its pose is its box centre's (as `position` reads), so a turntable
  spins about that centre.
- **Nothing on the GPU changed.** Triangles stay in the mesh's own frame. The geometry path, the broadphase, rays,
  sleep probes and `querySnapshot` read its pose from its body record every step or read, as for any body. A box
  carried on a moving mesh platform matched one on a box platform to round-off in the tests. The one fix: a
  mesh's record now keeps its linear velocity, which `set({ velocity })` had lost.
- **Heightfields never move.** `moveTo`, `Target.drive`, and `set` or `reset` with a pose or a nonzero velocity
  throw "heightfields are immovable".
- **Continuous collision with a moving mesh** (since STE-3734, 2026-12-04): with `ccd` on, a body's pad against a
  moving mesh, or any moving fixed body, is sized from the sweep relative to that body's surface, so a mesh moving
  faster than `minSpeed` pushes what it meets instead of passing it. See
  [Continuous collision](#continuous-collision-first-slice-wc-12-2026-12-04-ste-3343), "Moving fixed bodies".
  Before STE-3734 CCD treated a moving mesh as still: a mesh wall passed a resting box at 40 m/s.
- **Cost:** none when no mesh moves. Measured with 1,000 and 10,000 boxes on a moving mesh, M4 Max only:
  [FINDINGS](FINDINGS.md) "Kinematic meshes".
- **Gallery page** (2026-12-04, branch `ste-3343-kinematic-mesh-page` from `main` at `14b543d`):
  `examples/kinematic-meshes`. It has a walled tray shuttled by `moveTo` and a rimmed dish spun by
  `set({ angularVelocity })`, carrying 250 to 10,000 boxes. Each pan is drawn by a `BodyMesh` of a one-body list:
  the pan's own triangles at unit size, about its box centre, placed by its record. The scene is in
  `examples/kinematic-meshes-scene.ts`, its test in `tests-gpu/kinematic-meshes-page.gpu.test.ts`. Not yet checked in
  a browser.

### Heightfields (WC-8, 2026-12-03, STE-3343)

Source: branch `ste-3343-heightfield` on `main` at `4726509`; capsules from branch `ste-3343-heightfield-capsules`
(from `main` at `a53f888`, 2026-12-04). Design:
[WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §2, §7.2, with the WC-8 progress note at its end.

```ts
const terrain = world.addHeightfield({
  heights,                    // rows × columns metres, row-major: row i along z, column j along x
  rows: 513, columns: 513,    // 2 to 1025 each
  size: [256, 256],           // [x, z] metres, centred on the heightfield's own origin; local up is +y
  position, rotation,         // where that origin goes
  holes,                      // optional, one per cell ((rows - 1) × (columns - 1)), nonzero = hole
  precision: 'u16',           // or 'f32'; default u16 unless its quantum would exceed 1 mm (then f32, one warning)
  friction: 0.6, group, collidesWith, reportContacts,
});
terrain.shape;         // 'heightfield'; terrain.fixed is true
terrain.heightfield;   // { heightfield (the prepared grid), offset, vec4s, center, queryMesh() }
```

- **What collides:** spheres, capsules, boxes, hulls and particles, against the two triangles of each cell (diagonal from (i, j) to
  (i + 1, j + 1)), with the static mesh's rules: one-sided (up) with thickness min(radius, 10 cm) (for boxes, hulls and
  capsules since 2026-12-04 their extent: [Solid heightfields](#solid-heightfields-2026-12-04-ste-3730)), active edges
  (borders, hole sides and convex creases sharper than 5°) computed from the neighbouring samples, up to four
  manifolds a pair. A ball or a capsule rolls across cell seams as over one box. Capsules use the static mesh's
  capsule-triangle test (WC-5: up to two points a manifold); boxes and hulls the static mesh's box and hull code (WC-6:
  up to five points a manifold; since 2026-12-04). Hole cells have no triangles. A hull on smooth terrain could miss
  its contact where two of its vertices are about as deep under neighbouring triangles, and rest deep where a contact
  key moved to another point (gaps in WC-6's code that static meshes shared, fixed 2026-12-04 on branch
  `ste-3343-poly-vertex-fallback` from `4235833`: [FINDINGS](FINDINGS.md) "Boxes and hulls on smooth terrain").
- **Queries:** raycasts walk the cells and hit both sides. Snapshot queries (rays, overlaps, sweeps, closest
  points) see the triangles one-sided, with `subshape` = 2 × cell (+ 1 for the cell's second triangle), cell =
  i × (columns - 1) + j. The snapshot builds its query mesh on first use (120 B a cell of CPU memory, kept with
  the body).
- **The body** sits at its box centre, `position + rotation · terrain.heightfield.center`. It never moves: `moveTo`,
  `Target.drive`, and `set` or `reset` with a position, a rotation or a nonzero velocity throw ("heightfields are
  immovable", since WC-11, 2026-12-04), as do `setFixed`, `setSensor(true)`, and `density`, `velocity` and similar
  options; `remove()` frees its record.
- **Refused (throws, changing nothing):** as static meshes (fixed storage, SDF collisions, a collision backend,
  custom contact shaders, sensors), and invalid grids: rows or columns outside 2-1025, a `heights` or `holes`
  length that does not match, non-finite heights, a `size` that is not positive, every cell a hole.
- **Cost:** a record of 64 B plus 2 B a sample (u16) or 4 B (f32), plus 1 bit a cell for holes (513²: 0.50 MiB,
  against 20 MiB for the same surface as a static mesh). The first heightfield compiles the heightfield variant of
  the geometry path; nothing else is added; capsules, dynamic boxes or hulls with a heightfield recompile
  `geometryContacts` once more each. Measured on the M4 Max only: [FINDINGS](FINDINGS.md) "Heightfields",
  "Heightfields: capsules" and "Heightfields: boxes and hulls".
- **Example:** [`examples/terrain.ts`](../examples/terrain.ts) (scene in `examples/terrain-scene.ts`): 500 to
  64,000 spheres and capsules poured over a 513² heightfield generated in code, the ground drawn as a three.js mesh
  from the body's own grid. Not yet viewed in a browser.

### Compounds, CPU side (WC-9, 2026-12-03, STE-3341)

Source: `main` at `543b069` (design note merged) plus the `ste-3341-compound-mass` branch. Design:
[WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §3 and §10 (WC-9), with the WC-9 progress note at its
end. (Historical, as of WC-9: since WC-10 slice 2, 2026-12-04, `addCompound` adds box, sphere and capsule compounds;
see [Compounds on the GPU](#compounds-on-the-gpu-wc-10-slice-2-2026-12-04-ste-3343).) **A compound cannot be added yet:** `world.addCompound(options)` validates everything, then throws
`addCompound: compound bodies are not yet supported (… WC-10 …)`; `capabilities.compounds` stays `false`.
Nothing is allocated, queued, compiled or dispatched, no slot or ID is taken, and a World that never
calls it is byte-for-byte what `main` makes.

- **Input.** `CompoundOptions` is `BodyOptions` plus `parts: CompoundPart[]` (1 to 16): `{ shape: 'box', size }`,
  `{ shape: 'sphere', radius }`, `{ shape: 'capsule', radius, halfLength }` (as `addCapsule`) or
  `{ shape: 'hull', points | hull }` (as `addHull`: `position` and `rotation` place the points' frame), each with
  optional `position`, `rotation`, `density` (default the compound's, default 1) and `friction` (default the
  compound's, default 0.5). Nested compounds, a part count outside 1 to 16, non-positive sizes, radii or
  densities (a fixed compound too: its centre of mass needs weights), a hull over the vertex limit and a
  sensor compound are errors that name the part and field (`parts[3].size must be finite and positive`).
- **Composition** (`composeCompound`, `src/lib/compound.ts`): each part's mass and principal moments come from the
  existing per-shape code (box and sphere formulas as the solver's bodies use, `capsuleMassProperties`, the hull's
  own `volume` and `moments`), are moved to the common centre of mass by the parallel-axis theorem and summed in
  f64, then diagonalised (`principalFrame`). **Overlapping parts count twice**: masses and tensors add, the
  compound weighs the sum of its parts, not the union. `massProperties: { mass, moments }` will override mass and
  moments only (validated now); the principal axes stay the composed ones.
- **Principal frame.** Products of inertia below 1e-12 of the largest diagonal entry are zeroed first, so a
  symmetric compound (a table: repeated moments) gets the identity frame instead of a 45° turn from round-off;
  Jacobi rotations (`principalInertia`) follow; each axis is signed so its largest component is positive, the third
  axis is the cross product of the first two (right-handed), and the quaternion has `w ≥ 0`. The same input gives the
  same bits.
- **What the solver needs.** The solver applies principal moments about the world axes (see [Capsules](#capsules)),
  so a compound's **body rotation must be its principal frame**: `placeCompound(composed, position, rotation)` returns
  the body pose (the centre of mass, the placement turned by the principal frame, as `addHull` does for a hull), and
  every child is stored relative to that body frame. Nothing in the solver changes; a body made any other way would
  have its moments about the wrong axes silently. (Since STE-3696, 2026-12-03: by default the solver still applies
  them about the world axes, right only while the body is unturned; with opt-in `bodyFrameInertia` they turn with
  the body frame, which is why that frame must be the principal one. See
  [Body-frame inertia](#body-frame-inertia-opt-in--2026-12-03-ste-3696).)
- **Bounds.** `size` is the smallest box centred on the centre of mass, along the principal axes, holding every
  child (exact: corners, segment ends and hull vertices, inflated by radii); `radius` is the farthest point of any
  child from the centre of mass. Both are at most the design's (child centre distance plus child radius), and still
  conservative for the broadphase.
- **Child records** (`packCompoundRecord`, `unpackCompoundRecord`): one header vec4 (kind `COMPOUND_KIND = 3`, child
  count, flags 0, reserved 0), then 3 vec4 (48 B) a child: position xyz + shape code; rotation xyzw; size xyz + friction. The
  shape code is the body's `angVel.w` code (`SHAPE_BOX`, `SHAPE_SPHERE`, `SHAPE_CAPSULE`, `SHAPE_HULL + offset`). A
  hull child's header offset in the geometry buffer is supplied by the caller (`hullOffset(child)`; must be an
  integer below `COMPOUND_HULL_OFFSET_LIMIT` so the code stays exact in an f32). Floats are stored as f32 bits;
  unpacking validates kind, count, codes, positive sizes and finite values, naming the child and field. The
  function returns a `Uint32Array`; writing it into the geometry buffer is WC-1 and WC-10.
- **Checked** (`tests/compound-mass.test.ts`): against a voxel integration (L, dumbbell, table, hull plus offset
  sphere, a rotated box that must equal the box's own properties, 50 random compounds), by hand where closed forms
  exist, principal frame stability, record round trips, error messages, and `addCompound`'s refusal on a recording
  fake device. Measured bounds are in the WC-9 note of the design document. Not checked: anything on a GPU
  (there is none in this step).

### Compounds: the reference compound and contact keys (WC-10 slice 1, 2026-12-04, STE-3343)

Source: `main` at `540f35a` plus the `ste-wc10-compounds` branch. Design: [WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md)
§3. **No GPU, WGSL-module, World or public-entry change:** `addCompound` still refuses and `capabilities.compounds`
is still `false`; the GPU narrowphase is the next slice. Measured on the M4 Max (Node, CPU only).

- **Reference compound, opt-in** ([`src/avbd3d/ref/compound.ts`](../src/avbd3d/ref/compound.ts)): `compoundShape(children)`
  freezes 1 to 16 children (`box`, `sphere`, `capsule`; position and rotation in the body's principal frame, size as
  a body of that shape records it, friction) with the body record's `size` and `radius` (equal to
  `composeCompound`'s within 1e-9 m over 50 random compounds); `new Compound(solver, shape, mass, moments, friction,
  position, rotation?, velocity?)` is a body whose pose is that principal frame. Hull children are not in the
  reference (it collides hulls as their boxes); they are a later slice on the GPU too. (Since 2026-12-04 the
  reference takes `hull` children, collided as their principal boxes, and the GPU collides them as hulls: see
  [Compound hull parts](#compound-hull-parts-wc-10-2026-12-04-ste-3343).)
- **One manifold a touching child pair.** The reference broadphase calls `compoundManifolds` (`manifold.ts`) for a
  pair with a compound: a `Manifold` for each child pair whose bounding spheres touch (`childA`, `childB`; -1 for a
  body that is not a compound), none when a joint links the bodies. A child pair's manifold has its own basis, warm
  start and friction `√(μ_childA μ_childB)` (the design's per-child friction rule); it rolls (lever arms at the
  step-start rotation, no kept anchors) when either child is a sphere or capsule. A child collides as a body of its
  shape does: boxes by the demo's box narrowphase, capsules by `capsule.ts`, spheres as zero-length capsules.
  Children of one compound never collide with each other.
- **Default untouched.** A scene without a `Compound` takes exactly the ported code: `Manifold`'s new fields default
  to -1 and select the old calls; `tests/fixtures/oracle3d` passes unchanged.
- **Contact keys** ([`src/avbd3d/gpu/compound-keys.ts`](../src/avbd3d/gpu/compound-keys.ts), host and WGSL text, not
  yet in any module): bits 22-25 child of A, 18-21 child of B, 0-17 the feature repacked (`repackFeature`: the box,
  sphere and capsule narrowphases' 176 keys in 9 bits), bit 29 `SDF_ROLLING_BIT` for sphere or capsule children;
  stick and sensor bits clear. One-to-one for every child pair (`tests/compound-keys.test.ts`).
- **Checked** (`tests/compound-ref.test.ts`): one-child compounds equal the box, capsule and sphere bodies bit for
  bit over 150 steps; the per-child-pair manifolds; an L and a dumbbell against their parts welded with fixed joints
  (design case 7) within 0.05-2.8 mm over 2 s at rest and after a flat 3 m/s landing.

### Compounds on the GPU (WC-10 slice 2, 2026-12-04, STE-3343)

Source: `main` at `1053e31` plus the `ste-wc10-gpu-compounds` branch:
[`wgsl-compound.ts`](../src/avbd3d/gpu/wgsl-compound.ts) (new), [`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts)
(`makeGeometryContactsWGSL`'s fifth argument `compounds`, `makeEmitStagedWGSL`), [`wgsl-collision.ts`](../src/avbd3d/gpu/wgsl-collision.ts)
(the OBB SAT and clipping moved, unchanged, into `makeBoxNarrowphaseWGSL` so the compound code can include it),
[`raycast.ts`](../src/avbd3d/gpu/raycast.ts), [`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts)
(`packCompoundShape`), [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`useCompounds`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts), [`world.ts`](../src/lib/world.ts), [`capabilities.ts`](../src/lib/capabilities.ts).
Design: [WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §3. Measured on the M4 Max only ([FINDINGS](FINDINGS.md)
2026-12-04 "Compounds on the GPU").

```ts
const chair = world.addCompound({
  parts: [
    { shape: 'box', size: [0.5, 0.06, 0.5], position: [0, 0.45, 0] },              // seat
    { shape: 'box', size: [0.5, 0.5, 0.06], position: [0, 0.7, -0.22], friction: 0.3 },
    { shape: 'capsule', radius: 0.03, halfLength: 0.2, position: [0.2, 0.22, 0.2] }, // legs …
  ],
  position: [0, 2, 0], density: 600,
});
chair.shape;                  // 'compound'
world.capabilities.compounds; // true: standard backend, built-in shaders, adaptive storage, no particles
```

- **What collides.** A compound's box, sphere and capsule parts against floors and boxes, spheres, capsules (as the
  contacts module collides those bodies) and other compounds' parts, each part with its own friction (√(μ μ) with
  the other side), fixed, kinematic or dynamic. Raycasts hit its parts (the nearest). Children of one compound never
  collide with each other.
- **Data flow.** The body record is a geometry body (`angVel.w = SHAPE_GEOMETRY − offset`) whose record is the WC-9
  child record (one header vec4, 3 vec4 a child) in the geometry buffer, one record a `CompoundShape` (refcounted by
  the solver; every `addCompound` makes its own shape). The routing broadphase sends every pair with one to the
  geometry region, where geometryContacts' compound variant (`compoundContacts`) loops over child pairs whose
  bounding spheres touch, collides each with the contacts module's own box SAT and clipping, sphere and capsule
  code (spheres as zero-length capsules, as in the reference compound), and stages one manifold a touching child
  pair (at most `GEOMETRY_SLOTS` = 4 a body pair, in child order; more is reported as `STAGED_SLOTS`. Since slice 5,
  2026-12-04, `main` at `b6cc865` plus `ste-wc10-compound-deepest`: the 4 deepest, each touching part pair's depth
  its deepest point along the normal, a deeper one past the budget overwriting the shallowest kept slot in place;
  [FINDINGS](FINDINGS.md) "Compounds keep their 4 deepest part pairs"), flagged
  `STAGED_COMPOUND`, keys from `compound-keys.ts`. `emitStaged`'s compound variant finds a staged manifold's
  predecessor by its child pair (the first contact key's child bits) instead of its normal, so the warm start
  carries over per child pair.
- **Bindings.** No layout or binding is added: geometryContacts keeps its 6 (5 storage), emitStaged the contacts
  layout's 8. **Default modules byte-identical:** every geometryContacts, emitStaged and raycast variant without
  compounds is the text it was (`tests/compound-variant.test.ts`; the SHA-256 pins of `tests/mesh-variant.test.ts`
  and `tests/capsule-variant.test.ts`, unchanged, pass). The first compound compiles the geometry path directly as its
  compound variants (or, with the path already compiled, recompiles geometryContacts and emitStaged once); the next
  raycast compiles the compound raycast variant. A World that never adds a compound compiles nothing new.
- **Refused (throwing before anything changes), not yet collided:** hull parts (collided since 2026-12-04: see
  [Compound hull parts](#compound-hull-parts-wc-10-2026-12-04-ste-3343)); compounds with native hulls live or
  reserved (either order; box-fallback hulls collide as boxes; collided since 2026-12-04: see [Native hulls beside
  compounds](#native-hulls-beside-compounds-wc-10-2026-12-04-ste-3343)); compounds with static meshes or heightfields (either
  order; slice 3); compounds in a World made with `maxParticles`. As meshes are: SDF collisions, a collision backend,
  custom shaders, fixed storage and sensors (a compound is never a sensor). `querySnapshot` throws for a World with a
  live compound ("no query kernel for the 'compound' shape"); `BodyMesh` does not draw compounds yet. (As of slice 2.
  Since slice 3, 2026-12-04, meshes, heightfields and particles are collided with compounds: see
  [Compounds on meshes, heightfields and particles](#compounds-on-meshes-heightfields-and-particles-wc-10-slice-3-2026-12-04-ste-3343).)
- **`seedFrom`** translates a reference compound manifold's keys with `compoundKey`, so single-step diffs can seed
  compound contacts.
- **Checked:** `tests/compound-variant.test.ts` (fake device: modules, layouts, placement, records, refusals),
  `tests-gpu/compounds.gpu.test.ts` (seeded single steps against the reference compound, every variant compiling,
  rays, a pile of 1,000).

### Solid heightfields (2026-12-04, STE-3730)

Source: branch `ste-3730-compound-sinking` from `main` at `ea61d28`:
[`wgsl-solid-heightfields.ts`](../src/avbd3d/gpu/wgsl-solid-heightfields.ts) (`solidHeightfieldsWGSL`),
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`geometryCode`), [`layout.ts`](../src/avbd3d/gpu/layout.ts)
(`SOLID_HEIGHTFIELDS`), [`solver.ts`](../src/avbd3d/gpu/solver.ts) and [`world.ts`](../src/lib/world.ts)
(`solidHeightfields`). Measured on the M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-04 "Compounds sink through terrain").

```ts
World.create({ solidHeightfields: false }); // default true since 2026-12-04: the rule of before, byte for byte
```

- **What changed (default behaviour, for bodies on heightfields).** A triangle is one-sided: it lets a body go once
  the body's centre is more than `thickness` behind its plane, so a body that has passed through is not pushed back
  out of the wrong face. `thickness` was the shape's smallest half extent capped at 10 cm (a capsule's radius), and
  meshes keep that. A heightfield has no back to approach (it is the ground), so against heightfield triangles a box
  or hull now keeps its contact until its centre is past its half diagonal (of its box), and a capsule until past its
  half length plus radius: a part still crossing the surface is pushed back up instead of let go. Spheres and
  particles are unchanged (their radius is their extent). A part wholly under the surface meets no triangle (they
  have no thickness) and still falls, as before. Bodies and compound parts alike.
- **Why.** A part landing at 3-7.5 m/s (5-12 cm a step at 1/60) could put its centre past its old 4-5 cm in one
  step; it was let go for good, and its body tipped about its other parts and carried it slowly through the ground.
  That was every loss of the compounds page's pour, with or without CCD (whose threshold is the centre's speed,
  4.8 m/s at 1/60, and which does not see turning). Three runs each of the page test at `ea61d28`: 1 of 2,000 and 5 of
  10,000 lost with `solidHeightfields: false`; 0 and 2 with the default. The 2 are kept but land 0.2 m deep and come
  back slowly (below); the page's bound stays 1 in 1,000.
- **Data flow.** The geometry module's text gains one `select` in each box, hull and capsule routine
  (`polyContacts`, `childPolyContacts`, `capsuleContacts`, `childCapsuleContacts`), choosing the thickness by the
  record's kind: one module serves meshes and heightfields, and mesh records take the old value. It is applied after
  CCD's and hull vertex contacts' rewrites (they commute), only to the modules with heightfields; every other module
  is byte for byte as before, and `solidHeightfields: false` compiles exactly the modules of before
  (`tests/solid-heightfields-variant.test.ts`, the World tests of `tests/heightfield.test.ts`).
- **Checked.** The f64 oracles of the box, hull and capsule heightfield contacts follow the rule (and the old rule
  with the opt-out); bodies by holes, across a hole's rim, at the foot and on the top of 1 m and 0.3 m cliffs, and a
  4 m slab on hills behave bit for bit the same under both rules; tilted thin parts 5 cm under the surface are pushed back up
  with the default and fall through without it (`tests-gpu/solid-heightfields.gpu.test.ts`).
- **Not changed.** Static meshes, spheres, particles; the slow push-out of a deep contact (about 1.5 mm a step; a
  part landing deep stays up to 0.2 m in for a while). Step time: within ±1.3% on the heightfield pours.

### Heightfield columns (opt-in, 2026-12-04, STE-3747)

Source: branch `ste-3747-columns` from `main` at `f6d8fd5`, `main` at `70b4083` and `ca297b3` merged in (#303); the
pairing and the sphere column (PR 2) on branch `ste-3747-pairing` from `main` at `635dd11`:
[`wgsl-heightfield-columns.ts`](../src/avbd3d/gpu/wgsl-heightfield-columns.ts) (`heightfieldColumnsWGSL`),
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`geometryCode`), [`solver.ts`](../src/avbd3d/gpu/solver.ts),
[`world.ts`](../src/lib/world.ts) (`solidHeightfields: 'columns'`, `addHeightfield`) and
[`heightfield.ts`](../src/lib/heightfield.ts) (`heightfieldColumnsDepth`). Measured on the M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-04 "Heightfield columns" and "Heightfield columns, part 2").

```ts
World.create({ solidHeightfields: 'columns' }); // opt-in; true (the default) and false compile what they did
```

- **What it does.** Solid heightfields (above), and: each heightfield triangle owns the column of ground under it
  (its corners' plan along the heightfield's up). A triangle that gave a box, hull or capsule no point, for any reason
  (its box missed the part's, the separating-axis test separated, the part was past its thickness), gives its face's
  contact to the shape's vertices in its column and behind its plane (a capsule's segment ends; a sphere's centre,
  PR 2; until PR 2 a capsule's ends took it within its radius of the plane, which on a steep triangle gave an end in
  the air over it a contact), pushed out along the triangle's normal; and the walk also
  visits the triangles above the part (its box raised to the heightfield's top). Bodies and compound parts alike;
  not particles (which share the sphere body path).
- **Pairing (PR 2).** `addHeightfield` in a `'columns'` World gives the heightfield body a box that reaches
  `heightfieldColumnsDepth` below its lowest sample: `HEIGHTFIELD_COLUMNS_DEPTH_CELLS` (4) times the larger cell
  spacing, at most `HEIGHTFIELD_COLUMNS_DEPTH_CAP` (2 m). A body's box is symmetric about its centre, so it reaches as
  far above the highest sample too: those pairs find nothing (their raised walk meets no triangle). `Body.size` (and
  `describe()`'s `size` and `radius`) of such a heightfield is that box; a load does not read it (it builds the box
  again from the grid, in the loading World's own mode).
- **Why.** Before, a box's contacts came only from triangles its surface crosses: a foot partly buried under
  triangles it does not cross had no point there (59 of 1,862 partly buried legs on the pose grid; capsules 106), and
  a part wholly under the surface had none at all. The compounds page's pour of 10,000 without CCD lost two bodies
  that way with the default (a table's box leg, a chair's capsule leg); none with `'columns'`.
- **Data flow.** A text rewrite of the geometry module, after CCD's, hull vertex contacts' and solid heightfields'
  rewrites, in modules with heightfields only: `PolySlots` counts its points; in `polyContacts` and
  `childPolyContacts` the walk is raised and the loop's `continuing` block calls `polyColumn` when the triangle made
  none; in `capsuleContacts` and `childCapsuleContacts` the walk is raised, the box filter passes a triangle with a
  `capsuleColumn` point and the capsule test falls back to it; in the sphere path of `geometryContacts` (not for
  particles) and `childSphereContacts` the walk is raised and a miss falls back to `sphereColumn`. The column point is
  the one `capsuleTriangle` gives an end over the face (same key, depth `r - s`), `sphereTriangle` a centre over the
  face (`GEOMETRY_FACE`, depth `R - s`), and a triangle gives one or the other, never both. It reads CCD's lines
  whatever their arguments and does not edit [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts). No binding, buffer or
  layout is added. Only the run-time branch on `walk.hf.on` separates heightfield records from mesh records.
- **Not covered.** A body whose top is deeper than `heightfieldColumnsDepth` under the lowest sample: never paired,
  lost as before. (Until PR 2, 2026-12-04: any body wholly under the surface, the heightfield's box being its heights'
  range, and spheres.) Particles and static meshes are unchanged.
- **Checked.** `tests/heightfield-columns-variant.test.ts` (every module variant with and without CCD and hull vertex
  contacts; `true`/`false` unchanged; pins), `tests-gpu/heightfield-columns.gpu.test.ts` (the pose grid: no partly
  buried foot without a point, boxes, capsules, tables and chairs; with PR 2 wholly buried ones and spheres too, each
  grid's contacts logged as a digest), and case 2 of
  `tests-gpu/heightfield-box-hull.gpu.test.ts` and `tests-gpu/heightfield-capsule.gpu.test.ts`, which also run
  `'columns'` against their f64 oracles with the rule (`columnHit` in `tests-gpu/poly-oracle.ts`, `capsuleColumn`).

### Compounds on meshes, heightfields and particles (WC-10 slice 3, 2026-12-04, STE-3343)

Source: `main` at `e173375` plus the `ste-wc10-compound-geometry` branch (`main` at `66b31bb` merged in):
[`wgsl-compound.ts`](../src/avbd3d/gpu/wgsl-compound.ts) (`compoundGeometryContacts`, `childSphereContacts`, the
particle pad in `compoundContacts`), [`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts) (`capsuleContactsText`,
`makeGeometryContactsWGSL`'s sixth argument `compoundMeshes`, emitStaged's `previousChildManifold`),
[`wgsl-geometry-poly.ts`](../src/avbd3d/gpu/wgsl-geometry-poly.ts) (`polyContactsText`),
[`compound-keys.ts`](../src/avbd3d/gpu/compound-keys.ts) (`compoundMeshKey`, `foldTriangle`),
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts), [`world.ts`](../src/lib/world.ts),
[`capabilities.ts`](../src/lib/capabilities.ts). Measured on the M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-04
"Compounds on meshes and heightfields").

```ts
const ground = world.addHeightfield({ heights, rows, columns, size: [40, 40] });
const chair = world.addCompound({ parts: chairParts, position: [0, 3, 0] }); // either order
world.capabilities.compounds; // true: standard backend, built-in shaders, adaptive storage (particles or not)
```

- **What collides.** A compound's box, sphere and capsule parts against static meshes and heightfields, each part as
  the body of its shape collides with them (a box part as a box: the poly–triangle code; a capsule part as a capsule;
  a sphere part as a sphere), with its own friction. Particles collide with compound parts as spheres (slice 2's
  `compoundContacts`); a dynamic particle against a *fixed* compound gets speculative contacts within
  `particleContactDistance`, as against a fixed body or a mesh.
- **Data flow.** A compound–mesh pair reaches `compoundContacts`, which hands it to `compoundGeometryContacts`: each
  part whose bounding sphere reaches the mesh's runs that shape's mesh routine (`childPolyContacts`,
  `childCapsuleContacts`: the body routines' own text, instantiated a second time from the same templates with the
  part's pose, half extents and friction in place of the body's; `childSphereContacts`). Each stages one manifold a
  normal as the body does (at most `GEOMETRY_SLOTS` a part, `COMPOUND_MESH_SLOTS` = 16 a body pair; more is
  `STAGED_SLOTS`), flagged `STAGED_COMPOUND | STAGED_COMPOUND_MESH`, and `STAGED_COMPOUND_A` when the compound is the
  pair's `a` (emitStaged then takes the nearest-anchor distance from the compound, not the mesh). emitStaged's
  `previousChildManifold` finds a predecessor among the same part's manifolds by nearest normal within the merge angle
  (mesh pairs) or by part pair alone (compound pairs). Main's collider fixes apply to parts through the same templates
  (merged at `66b31bb`, 2026-12-04): a capsule part's walk is filtered by the part's own turned box (#201), and a box
  part gets the triangle-face vertex fallback and identity keys (#216).
- **Keys.** `compoundMeshKey(raw, part)`: the part in bits 22-25, the triangle id folded from 21 to 17 bits
  (`(t & 0x1ffff) ^ (t >> 17)`, the identity below 131,072 triangles) in bits 5-21, the body path's feature in bits
  0-4, bit 28 (`COMPOUND_MESH_FOLDED_BIT`) when the id was folded, the rolling bit kept. Below 2^17 triangles a
  part-0 key is the body's own key. Above, two triangles touching one part can share a key (in one step or one after
  the other); emitStaged matches a folded key only as nearest matching would (within `NEAREST_FRACTION` of the
  smallest side, the nearest), so a shared key costs at most that contact's warm start, never a wrong contact.
- **Bindings and defaults.** No layout or binding is added (geometryContacts 6, emitStaged 8). The mesh code is
  compiled only in a World holding both a compound and a mesh or heightfield (`makeGeometryContactsWGSL(…, true,
  true)`; adding the second recompiles geometryContacts once). The templates' default instantiations are the text they
  were: every geometryContacts, emitStaged and raycast module without compounds hashes as on `e173375` (the SHA-256
  pins of `tests/mesh-variant.test.ts` and `tests/capsule-variant.test.ts`, unchanged, pass).
- **No longer refused:** compounds with static meshes or heightfields (either order), and compounds in a World with
  `maxParticles`. Still refused: hull parts (until 2026-12-04, [Compound hull parts](#compound-hull-parts-wc-10-2026-12-04-ste-3343)), native hulls (until 2026-12-04, [Native hulls beside compounds](#native-hulls-beside-compounds-wc-10-2026-12-04-ste-3343)), fixed storage, sensors, SDF collisions, a collision backend
  and custom shaders. `querySnapshot` and `BodyMesh` still do not handle compounds (slice 3b; done since:
  [Compounds drawn and queried](#compounds-drawn-and-queried-wc-10-slice-3b-2026-12-04-ste-3343)).
- **Checked:** `tests-gpu/compound-mesh.gpu.test.ts` (a one-part compound against the body of its shape on a mesh and
  a heightfield: same keys, points and path; a constructed folded key passing between two triangles; pours on a box, mesh and heightfield; particles on a dynamic and a fixed
  L against a box; every compound-mesh variant compiling), `tests/compound-variant.test.ts` (fake device: the variant,
  either order, no wider layout; refusals), `tests/compound-keys.test.ts` (mesh keys).

### Compounds drawn and queried (WC-10 slice 3b, 2026-12-04, STE-3343)

Source: `main` at `ed8b277` plus the `ste-wc10-compound-draw` branch: [`mesh.ts`](../src/lib/mesh.ts) (`BodyMesh`),
[`query-snapshot.ts`](../src/lib/query-snapshot.ts) (`expandCompounds`, the per-entry `partOf`/`owner`). No shader of
the solver, no binding and no default changes; the snapshot kernels are the existing box, sphere and capsule ones.

```ts
const boxes = new BodyMesh(world);                               // boxes, and every compound's box parts
const legs = new BodyMesh(world, { bodies: 'capsule' });         // capsules, and every compound's capsule parts
const seats = new BodyMesh(world, { bodies: [chair], parts: 'box' }); // a list: its compounds' box parts
const hit = (await world.querySnapshot()).raycast(ray);          // hit.body: the compound; hit.subshape: its part
```

```mermaid
flowchart LR
  Body[compound body: pose in the solver buffer] --> Inst[BodyMesh instance per part of the mesh's shape]
  Shape[Body.compound.shape.children: part pose and size in the body frame] --> Inst
  Inst --> VS[vertex shader: body pose ∘ part pose ∘ unit geometry × part size]
  Read[querySnapshot read: body pose] --> Expand[expandCompounds: one entry per part at its world pose]
  Shape --> Expand
  Expand --> Kernels[box / sphere / capsule kernels, BVH over entries]
  Kernels --> Result[results per body: nearest part, listed once, subshape = part]
```

- **Drawing.** A `BodyMesh` of a shape (`'box'`, `'sphere'`, `'capsule'`) draws every body of that shape and every
  compound's parts of that shape, one instance a part; a hull-shape mesh draws no parts (since 2026-12-04, the parts
  made from its hull). A list or test draws the
  compounds in it as their `parts` (`'box'` by default; `'capsule'` also draws its capsule bodies as capsules, as the
  `'capsule'` shape does); naming `parts` with a shape or hull `bodies` throws. Each instance carries the part's
  centre, turn and size in the body's frame (12 floats, `partPoses`, written on `refresh`); a whole body's are the
  identity and its own record's size, so its vertex is placed by the same arithmetic as before (the identity turn
  and zero offset change no bits). A compound's parts share its `setColor`. The instance storage starts at
  `maxBodies` and doubles when the parts need more (new storage and nodes, so Three rebuilds the mesh's pipeline
  once); `geometry.dispose()` releases it as before. **Not render-verified:** the tests mirror the vertex shader's
  placement in f64 on the instance data; nothing was drawn or viewed.
- **Queries.** `QuerySnapshot` expands a compound into one entry per part (its box, sphere or capsule at the part's
  world pose: the read pose composed with `Body.compound`'s part pose), the entries of a body adjacent, and answers
  with the existing kernels: rays, sweeps and closest points take the nearest part; `raycastAll` lists a compound
  once, at its nearest part, and `maxResults`/`complete` count compounds; `overlap` lists it once (a part it touches);
  `ignore` and `collidesWith` apply to every part. Results on a compound carry `subshape`: the part's index in
  `CompoundOptions.parts` (results on other bodies are unchanged). `bodyCount` counts a compound once. Parts may
  overlap: a point inside one part is inside the compound, with that part's exit normal.
- **Checked:** `tests/query-snapshot-compound.test.ts` (every query on random worlds of compounds equals the same
  query on their parts as separate bodies, mapped back, to 1e-12 m; dedup, capacity, ignore), and
  `tests-gpu/compound-draw.gpu.test.ts` (BodyMesh instance data places box corners, sphere centres and capsule ends
  where `addCompound` put the parts, within 1e-5 m; growth past `maxBodies`; lists, tests and `parts`; a snapshot of a
  settled pile of 96 compounds answers 400 rays as `World.raycast` does on the GPU, within 1e-4 m).
- **Example (WC-10 slice 4, 2026-12-04; `main` at `39786f1` plus the `ste-wc10-compound-gallery` branch):**
  [`examples/compounds.ts`](../examples/compounds.ts) (scene in `examples/compounds-scene.ts`): 250 to 10,000 chairs,
  tables, jacks and L-blocks, each one compound, poured onto a 257² heightfield generated in code and drawn by three
  shape `BodyMesh`es. No interface changes: the page reads back only the World's own contact counters (every 10
  steps, `ADAPT_EVERY`), never poses. Not render-verified: nobody has viewed it in a browser. Measurements, the
  4-part-pair truncation and the thin-part tunnelling the furniture is sized around: [FINDINGS](FINDINGS.md)
  "Compounds page".
- **The page's options (STE-3765, 2026-12-06; `main` at `b63697c` plus the `ste-3765-compounds-page-options`
  branch):** the page passes `stepStartArms: true` and `stickByForce: true` to `World.create` (`PAGE_OPTIONS` in
  `examples/compounds-scene.ts`; both stay off by default in the library, and `worldOptions` holds neither).
  `compounds.html?stepStartArms=0` or `?stickByForce=0` turns one off for comparison (`pageOptions`; `1`, `true`
  and `on` are on, any other value off). Checked in
  [`compounds-page-options.gpu.test.ts`](../tests-gpu/compounds-page-options.gpu.test.ts) against the same pour
  without them (M4 Max, headless Dawn): none lost, largest spin 6.7 rad/s against 28.4, 566 compounds moving more
  than 1 mm in the last 10 s of 40 against 1,872. Not at rest, and not seen in a browser.
  [FINDINGS](FINDINGS.md) 2026-12-06 "The compounds page runs `stepStartArms` and `stickByForce`".

### Compound hull parts (WC-10, 2026-12-04, STE-3343)

Source: `main` at `ba29914` plus the `ste-wc10-hull-children` branch (`main` at `578b71c` merged in):
[`wgsl-compound.ts`](../src/avbd3d/gpu/wgsl-compound.ts) (hull pieces, `collideHullPieces`, `pieceKey`, `geoPieceOf`,
`compoundRayHull`), [`compound-keys.ts`](../src/avbd3d/gpu/compound-keys.ts) (`repackHullFeature`, `compoundHullKey`),
[`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts) (`makeGeometryContactsWGSL`'s seventh argument
`compoundHulls`), [`wgsl-geometry-poly.ts`](../src/avbd3d/gpu/wgsl-geometry-poly.ts) (`polyContactsText`'s
`childHulls`), [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`useCompoundParts`),
[`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts) (`packCompoundShape`'s `hullOffset`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts), [`ref/compound.ts`](../src/avbd3d/ref/compound.ts) (`hull` children),
[`world.ts`](../src/lib/world.ts), [`mesh.ts`](../src/lib/mesh.ts), [`query-snapshot.ts`](../src/lib/query-snapshot.ts).
Measured on the M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-04 "Compound hull parts").

```ts
const rock = convexHull(points)!;                 // or { shape: 'hull', points }
const mallet = world.addCompound({
  parts: [{ shape: 'box', size: [0.06, 0.06, 0.5] }, { shape: 'hull', hull: rock, position: [0, 0, 0.3] }],
  position: [0, 2, 0], density: 500,
});
new BodyMesh(world, { bodies: rock });            // hull bodies of `rock` and every part made from it
```

```mermaid
flowchart LR
  Part[hull part: HullShape] --> Rec[hull record in the geometry buffer, one a HullShape, refcounted with hull bodies']
  Rec --> Code[compound record: part code SHAPE_HULL + header offset]
  Code --> CC[geometryContacts, hull part variant: compoundContacts]
  CC -->|many parts against a body| Mask[childMask tests part boxes and preserves capsule hull face tolerance]
  Mask -->|up to four survivors| Lanes[one invocation per surviving part]
  Mask -->|more than four| Serial[one invocation keeps the four deepest hits]
  Lanes --> Poly
  Serial --> Poly
  CC -->|box or hull piece| Poly[collidePoly from wgsl-hull.ts, reading the geometry buffer]
  CC -->|marked hull on a box or hull| Tread["rollingPair in wgsl-tread.ts, STE-4474 (2026-12-31, f0ab72e9)"]
  Tread -->|cap or fallback| Poly
  Tread -->|part ids and endpoint| Key
  CC -->|sphere piece| SH[sphereHull]
  CC -->|mesh or heightfield| CP[childPolyContacts with geoPieceOf: the WC-6 hull code]
  Poly --> Key[compoundHullKey with exact clip group on GPU]
  SH --> Key
  CP --> MK[compoundMeshKey]
  Key -->|exact point first| ES[emitStaged compound variant]
  MK -->|distance check for folded triangles| ES
  ES -->|fresh box or hull on triangles| Fresh[Signed separation from the shape frame, zero tangential gap]
  ES -->|carried triangle anchors| Relative[Translate into the frame centred on the shape]
  Relative --> Gap[contactProjection in the normal and two tangent directions]
  ES -->|other contacts| Gap
  Fresh --> Decision
  Native[narrowphase or copyContacts] --> Gap
  Gap -->|signed gap before margin| Decision[Speculation and CCD impact]
  ES -->|compoundContactFeature| Read[readContactList with original folded keys]
```

- **What collides.** A hull part uses the same tests as a native hull body. Boxes, box parts and
  other hulls use `collidePoly` (SAT and clipping, `wgsl-hull.ts`). Spheres, particles and sphere
  parts use `sphereHull`. Static meshes and heightfields use the WC-6 poly–triangle code with the
  part's hull. A marked tread can replace the polygon test on convex supports and triangles
  (STE-4474, 2026-12-31, `f0ab72e9`). Raycasts, `QuerySnapshot` and `BodyMesh` use the polygon.
- **On every device.** A part's hull record goes into the geometry buffer, which geometryContacts already binds
  (binding 3; 5 storage buffers of its 6), so no ninth storage buffer is needed: hull parts are hulls on 8-buffer
  devices too, where native hulls fall back to boxes. No layout or binding is added.
- **Keys** (`compoundHullKey`): children as `compoundKey`; the feature in 18 bits, kind in 16-17, a face contact's
  reference face (10-15), incident face (4-9) and clipped point (0-3), an edge contact's two edges (7-13, 0-6), a
  sphere's kind 3. Marked treads use kind 3 with bit 12 set (STE-4474). A hull of at most 32 vertices
  has at most 60 faces and 90 edges (now checked by `composeCompound`),
  so those are exact. A clipped point's index of 16 or more (`MAX_CLIP` is 64) is hashed into 4 bits,
  `(p & 15) ^ (p >> 4)`, and sets bit 28 (`COMPOUND_MESH_FOLDED_BIT`) on readback.
- **GPU warm starts** (STE-4444, 2026-12-30, `compound-keys.ts`, `wgsl-geometry.ts`, `solver.ts`). Through
  `7923f257`, folded hull points matched by proximity. The GPU now keeps all 64 clip indices distinct. With
  bit 28 set, bit 27 marks indices 32–63 and bit 17 distinguishes 48–63. Vertex contacts never set bit 28.
  `emitStaged` matches the exact clip first, then applies the configured nearest-point fallback. Folded mesh
  triangles still need a distance check. `readContactList` removes the extra clip bits. Record sizes stay the same.
  Fresh child pairs form the tangent frame from the same normal orientation as the native narrowphase.
  Both [triangle writers](../src/avbd3d/gpu/wgsl-geometry.ts) use `triangleFrame` for mesh and heightfield
  contacts. The second tangent uses an explicitly ordered cross product of the staged normal and first
  tangent (2026-12-31, STE-4444). The body-pair frame is unchanged.
  As of 2026-12-31, `emitStaged` projects the displacement in the branch that selected the anchors,
  except when a triangle already provides the separation.
  The native `narrowphase`, `copyContacts` and `emitStaged` all use the same
  [projection](../src/avbd3d/gpu/layout.ts) in x, y, z order (STE-4444). The normal component before
  adding the margin determines both speculative separation and the [CCD impact bit](../src/avbd3d/gpu/wgsl-ccd.ts).
  The particle margin still has one application site in `emitStaged`.
- **Triangle anchors** (STE-4444, 2026-12-30, `wgsl-geometry-poly.ts`, `wgsl-geometry.ts`). Boxes and hulls
  stage both points directly in their respective body frames. The child variant subtracts the mesh origin
  from the parent position before adding the rotated part offset and returns the part's point in the
  parent's frame. As of 2026-12-31, the triangle point is rotated by the shape's own rotation before the
  offset is added and the mesh rotation inverted. The manifold header marks local points with bit 4
  (`STAGED_LOCAL`). Point B's spare w component stores the signed normal gap in the shape's frame. For
  fresh points `emitStaged` uses this gap and zero tangential error. When it carries sticking anchors
  forward, it first translates both centres into coordinates relative to the shape's centre. This
  lets a large displacement to the mesh origin cancel against the mesh arm before projecting the
  actual difference. Other producers still provide world points.
  [CCD](../src/avbd3d/gpu/wgsl-ccd.ts) keeps the local flag alongside the speculative flag. Record sizes
  and bindings are unchanged.
- **Variants.** `useCompoundParts` records hulls, capsules and the child count together before compiling.
  The compound raycast variant includes the hull branch for every compound World (one comparison a part).
- **Parallel parts** (STE-4441, 2026-12-30, `collision-stage.ts`, `wgsl-geometry.ts`, `wgsl-compound.ts`,
  `wgsl-hull.ts`). After the first compound with more than four children, a workgroup of 256 handles the same
  64 geometry pairs. Up to four surviving parts of a compound against an ordinary body run independently.
  With more candidates, the first invocation keeps the deepest four contacts by child pair and reports any
  truncation as before. Pairs of two geometry bodies and non-compound pairs also use only the first invocation.
  CCD and devices with smaller workgroup limits retain the serial shader. The dispatch counts, storage and
  WebGPU bindings stay the same. A hull support vertex far enough inside the opposite hull can rule out every
  edge axis by its clearance from the faces. Near a tie the shader still tests the edges.
  As of 2026-12-31, `childMask` also checks hull planes before discarding a capsule at a hull child's
  corner. It keeps capsule children against a native hull for the full narrowphase. This preserves the
  side-plane tolerance in [`capsuleHull`](../src/avbd3d/gpu/wgsl-capsule-hull.ts). Both the native and
  compound [edge queries](../src/avbd3d/gpu/wgsl-hull.ts) take vertex differences in each body's frame
  before rotating them. A small slope no longer depends on subtracting translated vertices.
  [Serial and parallel paths](../tests-gpu/compound-wide.gpu.test.ts) are compared on one adapter, including
  a capsule, a particle within the speculative margin, and an ordinary mesh pair in the same dispatch.
  The [triangle anchor test](../tests-gpu/triangle-anchors.gpu.test.ts) translates a heightfield and a mesh
  4,096 m horizontally and vertically. It checks normal and tangential errors at first contact
  and on sticking points under gravity.
- **Refused until 2026-12-30** (STE-4440): capsules, as bodies or parts, meeting hull parts
  ([Capsules against hulls](#capsules-against-hulls--2026-12-30-ste-4440)). Native hull bodies alongside compounds were refused until
  2026-12-04 ([Native hulls beside compounds](#native-hulls-beside-compounds-wc-10-2026-12-04-ste-3343)).
- **Checked:** `tests-gpu/compound-hulls.gpu.test.ts` (a one-hull-part compound against the native hull body on a
  floor, a mesh and a heightfield, under a sphere, a box and a second hull: the same contacts every step and the same
  path, with the contacts module's own warm-start policies off; a constructed hashed-key repeat; rays; every variant
  compiling, with `particleMarginFraction` set too; a pile of 600), `tests/compound-variant.test.ts` (fake device:
  variants, 8 buffers, records), `tests/compound-keys.test.ts`, `tests/compound-mass.test.ts`. Since 2026-12-04 the
  twin and cone tests also run with the defaults ([Compound warm start](#compound-warm-start-wc-10-2026-12-04-ste-3343)).

### Compound warm start (WC-10, 2026-12-04, STE-3343)

Source: `main` at `e377947` plus the `ste-wc10-compound-warmstart` branch (`main` at `43bcb63` merged in):
[`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts) `makeEmitStagedWGSL(true)` only. Measured on the M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-04 "Compound warm start").

A compound's pairs go through the geometry path (geometryContacts stages, emitStaged emits), whose warm start used to
differ from the contacts module's. emitStaged's compound variant now warm-starts a compound child pair against a body
(`STAGED_COMPOUND` without `STAGED_COMPOUND_MESH`) as the contacts module's narrowphase does:

```mermaid
flowchart LR
  Staged[staged child pair a-b, children k] --> Q{FLAG_REUSE_CONTACTS, not speculative, last step's manifold of a-b, k}
  Q -->|generated no earlier than both bodies last moved: refsWGSL, inertialPos.w| Copy[copy it: points, keys, normal, step; C x- now; warm start decayed: as copyContacts]
  Q -->|otherwise| Fresh[the staged points: same key, then nearest within NEAREST_FRACTION x the smaller of both bodies' smallest sides]
```

- **Reuse** (`GpuParams3D.reuseContacts`, default on): as `reuseContacts`/`copyContacts` in the contacts module, per
  child pair: a staged child pair whose last manifold was generated no earlier than both bodies' last move (beyond
  `REUSE_LIN_TOL`/`REUSE_ANG_TOL`) keeps that manifold. The narrowphase still runs (geometryContacts has no
  previous-manifold binding); a child pair it stops staging is dropped, where the native pair would be copied.
- **Nearest matching** (`matchNearest`): scaled by the smaller of both bodies' smallest sides, as the contacts
  module's, not the non-geometry body's alone; and a lone contact no longer follows a lone contact (a rule of the mesh
  path the native narrowphase lacks). A compound against a mesh or heightfield is unchanged: there the native body's
  pair takes the same geometry path.
- **Text.** Only emitStaged's compound variant changed; the non-compound emitStaged and every geometryContacts variant
  are byte-identical, and the particle-margin rewrite still finds its one margin expression.
- **Parity.** On meshes and heightfields a one-part compound's path is its native body's to the bit, with the
  defaults. Against bodies (a floor, a dynamic slab) it is within 1 mm, or within the native body's own spread under a
  1 µm nudge where that is larger. Exact parity there is blocked by f32 round-off: the reused contact's C(x-) is the
  same expression in another shader module, and the reuse tolerance can tip on it.
- **Checked:** `tests-gpu/compound-warm-start.gpu.test.ts` (box, sphere, capsule and hull parts, at rest and landing
  at 3 m/s, on a floor, a slab, a mesh and a heightfield, against the native body and the native body nudged 1 µm),
  `tests-gpu/compound-hulls.gpu.test.ts` with the defaults.

### Native hulls beside compounds (WC-10, 2026-12-04, STE-3343)

Source: the `ste-wc10-native-hulls-compounds` branch (from `main` at `f56a773`, merged with `ea46e4c`):
[`wgsl-compound.ts`](../src/avbd3d/gpu/wgsl-compound.ts) (`bodyPiece`, `compoundContacts`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts) (`writeBodies`), [`world.ts`](../src/lib/world.ts) (`addHull`,
`addCompound`), [`scripts/compound-native-hulls.ts`](../scripts/compound-native-hulls.ts). Measured on the M4 Max only
([FINDINGS](FINDINGS.md) 2026-12-04 "Native hulls beside compounds").

```ts
world.addCompound({ parts: [{ shape: 'hull', hull: rock }, { shape: 'box', size: [0.06, 0.06, 0.5], position: [0, 0, -0.3] }] });
world.addHull({ shape: rock, position: [1, 1, 0] });                       // no longer refused
world.addCompound({ parts: [{ shape: 'hull', hull: rock }], position: [2, 1, 0] }); // the same rock, faster in a big pile
```

```mermaid
flowchart LR
  Pair[pair: native hull body and compound] --> Route[routing broadphase: geometry region, as every compound pair]
  Route --> CC[compoundContacts, hull part variant]
  CC --> BP[bodyPiece: SHAPE_HULL + offset -> a hull piece, child 0]
  BP --> Same[collideHullPieces / collidePoly, keys compoundHullKey, as a one-part compound]
  NN[native hull with native hull, box, sphere] --> CM[contacts module's hull narrowphase, unchanged]
```

- **What collides.** A native hull body against a compound's parts collides as a hull piece of the compound variant,
  exactly as a one-part compound of its hull does (box, hull and sphere parts, and capsule parts
  since STE-4440). Its pairs with non-compound bodies stay on the contacts module.
- **What compiles.** The compound variant with hull parts, once, as soon as a native hull and a compound are both
  present (either order), with hull vertex contacts and CCD as configured. Every other module is byte-identical; in
  the hull part variant, `bodyPiece` gains the native hull branch and `compoundContacts` loses its early return for
  native hulls.
- **No longer refused:** `addHull` with live compounds and `addCompound` with live or reserved native hulls.
  Box-fallback hulls (8-buffer devices) collide as boxes, as before.
- **Cost.** A pile of half native hulls and half compounds steps 6-14% slower than the same pile with each native hull
  a one-part compound of its hull (1,000 and 4,000 bodies). **One-part compounds are the faster way to mix hulls with
  compounds today**; the results are the same (the twin test below is bit-identical).
- **Checked:** `tests-gpu/compound-hulls.gpu.test.ts` (a native hull, or its one-part compound, on a fixed compound
  slab under a compound rock pair and a mallet: the same contacts and path every step, with the policies off and with
  the defaults), `tests/compound-variant.test.ts` (fake device: accepted either order, the variant compiled once,
  capsule parts refused both ways).

### Compound hull vertex contacts (WC-10, 2026-12-04, STE-3343)

Source: the `ste-wc10-hull-part-vertices` branch (from `main` at `bfee84a`, merged with #241 and `main` at
`c207236`): [`wgsl-hull-vertices.ts`](../src/avbd3d/gpu/wgsl-hull-vertices.ts) (`compoundHullVertexContactsWGSL`),
[`compound-keys.ts`](../src/avbd3d/gpu/compound-keys.ts) (`HULL_VERTEX_INDEX`, `COMPOUND_HULL_VERTEX_BIT`,
`compoundHullVertexKeysWGSL`, `hullVertexKeys`), [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts)
(`geometryCode`). Measured on the M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-04 "Compound hull vertex contacts").

`hullVertexContacts` (on by default) now reaches compound hull parts. No new option: the one that rewrites the contacts
modules' hull narrowphase rewrites the geometry module's too.

```mermaid
flowchart LR
  Opt[hullVertexContacts, default on] --> CM[contacts modules: hullVertexContactsWGSL, as before]
  Opt --> GC{geometryContacts with compounds and hull parts?}
  GC -->|yes| R1[hullVertexContactsWGSL on its hullFaceContact: vertex contacts at index 128 + v]
  R1 --> R2[compoundHullVertexKeysWGSL: exact vertex index, bit 27 set and bit 28 clear]
  GC -->|no, or the option false| Same[the module of before, byte for byte]
```

- **What changes.** A hull part's face contact against a box, a box part or another hull part keeps the incident
  shape's vertices behind the reference face, as a native hull's does (Hull vertex contacts above). Spheres, meshes
  and heightfields are unchanged, as for native hulls.
- **Keys.** The narrowphase keys a vertex contact `HULL_VERTEX_INDEX` (128) + the vertex. `repackHullFeature` keeps it
  exactly under `COMPOUND_HULL_VERTEX_BIT` (bit 27), with kind (0 or 1) at bit 17, reference face 11–16,
  incident face 5–10 and vertex 0–4 (a hull has at most 32 vertices). As of 2026-12-31 (STE-4444),
  readers of the raw contact buffer must also check that bit 28 is clear. With both bits set the point is
  a clip in the range 32–63. [The solver](../src/avbd3d/gpu/solver.ts) still returns bit 27 only for
  vertex contacts in `readContactList`.
- **Text.** `CollisionStage3D.geometryCode` applies the rewrite wherever it compiles geometryContacts with compounds
  and hull parts. Every other geometryContacts variant, every emitStaged variant and, with `hullVertexContacts:
  false`, the hull part variant too, are the text they were. Both rewrites throw if their anchor is not found exactly
  once.
- **With CCD** (`ccd`, WC-13 slice 2, #245): `geometryCode` applies CCD's rewrite (`ccdGeometryWGSL`) first, then this
  one, the contacts modules' order (CCD, hull vertex contacts, particle margin). The two commute on all 64 hull part
  variants.
- **Checked:** `tests-gpu/compound-hulls.gpu.test.ts` and `tests-gpu/compound-warm-start.gpu.test.ts` with the default
  `hullVertexContacts` in both twins (until now the hull twins turned it off), every hull part variant compiling with
  the rewrite; `tests/compound-keys.test.ts` (vertex keys one-to-one, never another key), `tests/compound-variant.test.ts`
  (the compiled module, with and without the option).

### Speculative particle contacts (D2-5, 2026-12-03, STE-3655)

Opt-in, default 0 (off). Source: the `ste-3655-speculative-contacts` branch (from `main` at `caf203c`,
`main` at `2027347` merged in):
[`wgsl-collision.ts`](../src/avbd3d/gpu/wgsl-collision.ts) (`speculativePad`, `speculativeParticle`),
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`useSpeculativeParticles`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts) (`GpuParams3D.particleContactDistance`), [`world.ts`](../src/lib/world.ts);
design: [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md) §3.4 (with its D2-5 progress note in §10).
Measured on the M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-03 "Speculative particle contacts").

```ts
// A proxy moving at up to v m/s: s = v·dt keeps particles out of it (3 m/s at 1/60: 0.05)
const world = await World.create({ renderer, maxBodies: 64, maxParticles: 1200, maxTargets: 20, particleContactDistance: 0.05 });
world.particleContactDistance = 0.1;   // or later; 0 turns it off (the variants stay compiled)
```

- **What it does.** Contacts are found where shapes are at the start of a step, before kinematic
  targets and `moveTo` move fixed bodies. Without the option a fixed body moving `v·dt` in a step
  pushes a particle in by about that much (it recovers 1% a step at α 0.99) and passes through it once
  `v·dt` exceeds the two radii (3.5 to 4 m/s for a 4 cm capsule and 1 cm particles at 1/60). With
  `s > 0`, a dynamic particle within `s` of a fixed (or kinematic) body's surface at the start of a step
  gets a contact that stores its gap and pushes only once the step closes it, so it holds for
  `v·dt ≤ s` (no crossing up to `(s + r_c + r_p)/dt`; deeper than the margin above `s/dt`).
- **Which pairs.** A dynamic particle with a fixed rigid body of any shape (box, sphere, capsule, hull,
  a sail as its box), whether still or moved by `moveTo`, `set({ velocity })` or a target's `drive`.
  Not particles against dynamic bodies, not rigid–rigid pairs, not pinned particles (fixed), and not
  particles against each other (they never collide).
- **Values.** `WorldOptions.particleContactDistance` and `world.particleContactDistance` (m): finite as
  f32 and at least 0 (`RangeError` otherwise); above 0 only with `maxParticles` (`Error` otherwise). The
  solver's `params.particleContactDistance` is the same value (ignored by a solver without particles);
  a step with it above 0 throws `RangeError` when `params.alpha > 0.999`, before compiling anything.
  `solver.hasSpeculativeParticles` says whether the variants are compiled.
- **Contacts read back.** An open contact's stored `c0x` is `(gap + margin)/(1 − α)`, so anything
  reading raw contact records sees the scaled value; its `lam` is 0. `readContactList` returns open
  contacts like touching ones (the particle as `a`): a particle within `s` has a contact. Contact events
  never report particles, so no event is raised at a distance.
- **Cost.** More pairs and contacts near moving proxies, and, while any fixed rigid body small enough to
  sit in the grid exists, grid cells `s` wider. With proxies that are large bodies (tested against every
  particle, as a bone's capsule usually is), cells are unchanged: on the M4 Max, 10,000 particles cost
  within ±1% at `s` 0.05 and 0.2; with a 1.5 cm fixed cube in the grid, ±1% at 0.05 but +84% at 0.2
  (FINDINGS). Size `s` to the proxy's speed (`v·dt`), not larger.
- **Not covered:** the normal is fixed at the step's start (rotation and grazing within the step),
  particles against dynamic bodies, rigid bodies against each other (`docs/FEATURE_PARITY_ROADMAP.md`
  G4), and full continuous detection.

### Continuous collision, first slice (WC-12, 2026-12-04, STE-3343)

Opt-in, off by default. Source: branch `ste-3343-wc12-speculative`, from `main` at `66b31bb` and merged with `main`
at `bff294c`:
- [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts): `ccdBroadphaseWGSL`, `ccdContactsWGSL`, `CCD_MAX_REACH`;
- [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts): `useCcd`;
- [`solver.ts`](../src/avbd3d/gpu/solver.ts): `GpuParams3D.ccdMinSpeed`, `hasCcd`, `GpuCounters3D.ccdReachCapped`;
- [`world.ts`](../src/lib/world.ts).

Design: [WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md) §5, with its WC-12 progress note. Measured on the M4 Max
only ([FINDINGS](FINDINGS.md) 2026-12-04 "Continuous collision, first slice").

```ts
const world = await World.create({ renderer, maxBodies: 4096, ccd: { minSpeed: 2 } });
world.ccd = { minSpeed: 5 };   // or later; null (or minSpeed 0) turns it off (the variants stay compiled)
```

<a id="angular-ccd"></a>
**Rotational CCD** (STE-3746, 2027-01-01, source `dc0bf553`). A thin blade can start and
end clear of a block and hit it between those poses. Scrub through the [rotor replay](../examples/rotational-ccd.html)
to see the difference at 60 Hz.

```ts
const world = await World.create({
  renderer, maxBodies: 256,
  ccd: true, ccdRotation: true,
  ccdDynamic: true, // include pairs of dynamic bodies
});
```

- Set `ccdRotation` at construction on `World` or `GpuSolver3D`. It defaults to false and needs
  the built-in contact and solve shaders. The sweep runs with CCD active when the sum of the
  two angular speeds times their respective bounding radii exceeds the CCD speed threshold.
  Without `ccdDynamic`, one participant must be fixed or kinematic. The option covers boxes,
  convex hulls and, since STE-4496 (2027-01-01, `989d0429`), capsules and spheres in any
  combination, including parts that orbit a compound's centre. Analytic treads, terrain,
  triangle meshes and particles keep their existing tests.
- For round shapes the sweep tracks a capsule's two spine endpoints or a sphere's centre.
  Spinning a sphere in place or twisting a capsule about its axis leaves its reach unchanged.
  A capsule side can bear on both edges of a post. A tip or an orbiting sphere transfers
  motion along the incoming tangent, so a grazing pass can separate. Try the
  [round rotor replay](../examples/rotational-ccd.html?round=1) and see the
  [measured cases](FINDINGS.md#round-ccd).
- A trial pose combines relative translation and gravity with the shortest turn from the
  starting orientation to the solver's predicted orientation. The turn about each spin axis
  is `2 atan(|ω| dt / 2)`. A separating plane bounds the next safe advance. A plane that turns
  with either body gives a tighter bound near the hub and when a load moves tangentially
  with the blade. For grazing passes the sweep can use the support of
  the vertices' tangent paths plus a curvature allowance. A certified miss emits no contacts.
  If 40 advances leave the result uncertain, the pair falls back to its existing CCD test.
- The first impact supplies local anchors, including speculative points on a face that can
  take load as it turns. The solver measures their gap in the supporting face's frame.
  A stationary support plane still gets the post-solve corner check. Extending a moving
  blade to an infinite wall would push blocks outside its reach.
- `world.solver.readContactList()` returns `impactFraction` on these rows only, from 0 to 1
  (zero includes contact at the start). It represents the predicted first impact of the
  pair or child pair, rounded to the nearest 1/511 of a step. `normal` is the response
  direction and can differ from the entry normal. `feature` keeps the child indices and the
  point's ordinal within this patch. These contacts start with zero stored impulse.
- For compound part pairs the first three B anchors have spare fourth words. The stage
  uses them for the impact key and both rounding radii. On these transient rows the solver
  reads the radii from `c0y` and `c0z` and computes slip from the material anchors. The
  solver key sets the existing impact and rolling flags (bits 30 and 29), both bits 27
  and 28, and an impossible long-clip reference face (60–63). Bits 16–17 hold the axis
  kind (face A, face B, edge or point), 3–11 the fraction, 0–2 the point and 18–25 the
  children.
- On devices that can run 256 lanes per workgroup, a world with angular CCD and compounds
  uses one extra indirect dispatch (STE-4496, `42b0b8a9`). Each spinning pair gets up to
  16 × 16 simultaneous child sweeps. The group considers the results in child order,
  keeps the four deepest manifolds and shares the penalty over their points. The dispatch
  uses the emit argument slot before `stagedArgs` fills it. No new buffers or bindings
  are required. Smaller workgroups use the serial path. Native pairs need no extra dispatch.
- Budget for extra separating-axis tests on spinning pairs. The engine still solves once per
  step. It cannot reconstruct multiple turns, an arbitrary changing spin, or every successive
  impact within a step. Use shorter steps when those matter. See the [measured cases](FINDINGS.md#angular-ccd).

**Convex hulls and moving compounds** (STE-4492, 2026-12-31, `7f8182b4`).
Use `ccd: true` for a hull hitting a fixed or kinematic collider. For two moving bodies use
`World.create({ renderer, maxBodies: 4096, ccd: true, ccdDynamic: true })`. The [replay](../examples/convex-ccd.html)
compares both settings with discrete collision detection at 60 Hz.

- For hull against hull or box, each face and supporting edge pair clips the interval during which
  the two shapes overlap. The last plane entered gives the first contact. If an edge ties a
  face within clipping precision, the face wins. The solver maps the contact points back to
  each body's starting surface. The open gap allows free travel before contact, including
  along the tangents. Marked treads keep their analytic test first.
- A tilted face can strike a fixed surface one edge at a time. If the entire incident face
  fits and each corner reaches the support during the overlap interval, later corners get
  their own landing points and gaps. A clipped face or a corner that misses the ledge
  leaves only the first contacts.
- The linear sweep holds orientations at the start of the step. It includes the instantaneous velocity
  of an offset child's centre. A finite rotation can still carry a corner across a surface.
  The separate turn check applies only against fixed supports.
- Points kept across children share the normal penalty. The transient compound header uses bits
  8–15 of word 3 for their count. Impact rows use step-start lever arms (`GpuContact.rolling` can
  be true for a hull) and discard the impulse on the next warm start. On settling, the next
  contact search rebuilds the patch even within the usual cache tolerance. The built-in dual
  holds the mass-scaled normal penalty for moving pairs and lets it increase against fixed
  supports. The tangential penalties cannot increase during the open part of the impact.
- [Measured cases and tolerances](FINDINGS.md#convex-ccd) include edge strikes, fast misses,
  thin plates, uneven masses, opposing compounds and a shared particle step.

- **What it does.** Contacts are found where bodies are at the start of a step. Without the option, a body that moves
  further in one step than its own size plus a wall's thickness passes through the wall. At dt 1/60, every 5 cm
  bullet at 50 m/s passes a 2 cm wall, and capsules pass it from 5 m/s.
  - Rule of thumb (2026-12-05, STE-3760; [FINDINGS](FINDINGS.md) "Deep arrivals"): without the option, a body can
    enter a fixed body by about the distance it moves in a step (speed × dt) before any contact exists, and the new
    contact then holds that depth rather than undoing it; once its centre is past the middle of a slab it is pushed
    out of the far side. In a 2,000-box pour at dt 1/30, boxes arriving at about 5 m/s (0.17 m a step) still went up
    to 0.4 m into a 1 m floor, and one at 17 m/s went through it; with `ccd: true` none went past 0.12 m.
  - With the option, a dynamic body faster than `minSpeed` (m/s) gets a contact with each fixed body its sweep
    could reach this step. The sweep is `v·dt` plus gravity's share.
  - The contact stores its true gap and pushes only once the step closes it, as speculative particle contacts do.
  - Bullets at 50-200 m/s stop at the wall's margin. Bodies passing a wall's edge are not deflected.
- **Which pairs.**
  - Movers: a dynamic box, sail, sphere, capsule or hull, and since WC-13 slice 2 a dynamic compound.
  - Against: fixed (or kinematic) boxes, spheres, capsules and hulls, including floors and walls, and since WC-13
    slice 2 static meshes (one-sided, double-sided, closed), heightfields and fixed compounds.
  - **Rolling cylinders** (2026-12-31, STE-4474, source `f0ab72e9`). Against a fixed or kinematic
    hull, a marked tread can sweep a face, a boundary or a second tread, including compound parts.
    The test uses relative translation and the orientation at step start. The turn allowance includes
    tilt and the orbit of an offset wheel, excluding spin about the tread's own axle. These rows
    retain their open gap for the speculative solve. They do not compute an exact time of impact.
  - Not covered:
    - two dynamic bodies, unless `ccdDynamic` is on (opt-in, 2026-12-06, STE-3760: "Two dynamic bodies" below);
    - particles (see [Speculative particle contacts](#speculative-particle-contacts-d2-5-2026-12-03-ste-3655));
    - without [`ccdRotation`](#angular-ccd), rotation within the step beyond a pad of `|ω|·r·dt`, except
      boxes, hulls and (since 2026-12-06; not with `ccdTurnCompounds: false`) compounds against fixed bodies they
      have contacts with, since the turn check (STE-3746, below). Since
      STE-3746 step 1 a body whose turn alone brings it over `minSpeed` gets that pad (turning movers, below).
  - Fast bodies still collide with each other as before, discretely (unless `ccdDynamic`, below).
- **Two dynamic bodies: `ccdDynamic`** (opt-in, default false; STE-3760, 2026-12-06; source `main` at `5160081` plus
  the `ste-3760-ccd-dynamic` branch; [`wgsl-ccd-dynamic.ts`](../src/avbd3d/gpu/wgsl-ccd-dynamic.ts):
  `ccdDynamicBroadphaseWGSL`, `ccdDynamicContactsWGSL`; `GpuSolverOptions` and `WorldOptions` `ccdDynamic`; tests in
  [`tests-gpu/ccd-dynamic.gpu.test.ts`](../tests-gpu/ccd-dynamic.gpu.test.ts) and
  [`tests/ccd-dynamic-variant.test.ts`](../tests/ccd-dynamic-variant.test.ts)). Boolean, fixed at construction; no
  effect while `ccd` is off. Not part of what a snapshot checks (as `ccdTurnCompounds`). Measured on the M4 Max only
  ([FINDINGS](FINDINGS.md) 2026-12-06 "`ccdDynamic`").

  ```ts
  const world = await World.create({ renderer, maxBodies: 4096, ccd: { minSpeed: 1 }, ccdDynamic: true });
  ```

  - **What it does.** Without it two dynamic bodies get a contact only once they overlap, by up to their closing
    speed × dt (a brick landing on a brick at 10 m/s: up to 159 mm at 1/60), and the contact then holds that depth
    for hundreds of steps. With it a pair of dynamic bodies closing faster than the `ccd` speed gets `ccd`'s
    speculative contact, padded by their relative sweep (|Δv|·dt, their turn, and 2·|g|·dt²), and stops at the
    contact margin: 10.0–13.8 mm at 2–30 m/s for bricks of mass ratios 0.1 to 10.
  - **Which pairs.** Two dynamic rigid bodies, including hulls and compounds since STE-4492.
    Meshes are fixed. Particles have their own `particleCcd` setting. A sleeping body reads as fixed.
  - **The speed is `ccd`'s.** `ccd: true` (4.8 m/s at 1/60) leaves a pair closing slower than that at up to 80 mm:
    on the playground's Pyramid, whose first rows land at 2.6–4.5 m/s, 46 landings in 1,000 still end over 50 mm
    past rest at 4.8 m/s and none at 1 m/s.
  - **Incoming motion.** Since STE-4492 each grid level records the partner's possible travel toward
    the probe. This covers coarse movers approaching fine bodies and two movers whose individual
    walks each fall short. The turn check still applies only to fixed supports.
  - **What it changes for a pair it pads.** As for a body sliding on the floor under `ccd`: no stick anchors and no
    warm start carried from an impact step, for as long as the pair's relative speed (or spin at the bounding
    radius) stays over the `ccd` speed.
  - **Original composition (2026-12-06).** A rewrite of the CCD broadphase and contacts variants (applied after `ccdBroadphaseWGSL` and
    `ccdContactsWGSL`, before `particleCcd`'s): `ccdPad`'s test for a fixed partner, the pair's owner in `findPairs`
    (a lower index takes a same-level dynamic pair its swept walk found beyond the higher index's own walk), and
    the gravity slack. No binding, layout, buffer or pass is added. Off or absent, every module is the text it was
    (a World's module log is equal with `ccd` on and with it off); `tests/ccd-variant.test.ts`' pin is unchanged.
- **Moving fixed bodies** (STE-3734, 2026-12-04; branch `ste-3734-ccd-moving-fixed` from `main` at `749b37a`; tests
  in [`tests-gpu/ccd-moving-fixed.gpu.test.ts`](../tests-gpu/ccd-moving-fixed.gpu.test.ts)). A fixed body moved by
  `moveTo`, `Target.drive` or `set({ velocity, angularVelocity })` is not a mover. Instead, every pad against a fixed
  body uses the other body's motion relative to that body's surface.
  - Relative velocity: the body's own velocity less the fixed body's surface velocity at the body's centre,
    `v_j + ω_j × (p_i − p_j)`. The pad is that sweep's length plus both turns (the body's own `|ω_i|·r_i·dt` and
    the fixed body's spin across it, `|ω_j|·r_i·dt`).
  - A body is padded against a fixed body when that relative speed is above `minSpeed`. A resting box gets a pad
    against a fast wall, and a box riding a fast platform at the platform's speed gets none, so it keeps its
    static-friction anchors.
  - Every pair site uses it: the broadphase and contacts pads, the swept-box test, the mesh and heightfield
    triangle pads, and the compound sites (`ccdSweepTo`, `ccdTurnTo`, `ccdMoverTo` in
    [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts)). With the fixed body still, each pad is the same number as before.
  - Heightfields never move, so they are unaffected.
  - Measured on the M4 Max: a mesh, a 2 cm box, a 1 m box and a 2 cm hull wall push a resting 0.5 m box at 40 and
    100 m/s; it never ends more than 10 mm behind the wall's front. Without CCD each passes the box.
  - Limits:
    - A wall whose lower edge is 2 cm or more over the ground trips the box at 60-100 m/s, because the ground's
      friction holds the box's base. At 100 m/s with the edge 10 cm up, the box is pressed into the ground and
      passes under the wall.
    - A spun fixed body pushes deep into what it meets before moving it, with or without CCD.
    - FINDINGS 2026-12-04 "Continuous collision against moving fixed bodies" has the figures.
  - Cost on the M4 Max at `minSpeed` 4.8: nothing measurable on WC-6's mesh pour and on 10,000 boxes on a moving mesh
    platform. The on-to-off ratios moved by under 1% against `main`.
- **No rebound from an impact's warm start** (STE-3732, 2026-12-04; branch `ste-3732-ccd-rebound` from `main` at
  `58b0634`; tests in [`tests-gpu/ccd-rebound.gpu.test.ts`](../tests-gpu/ccd-rebound.gpu.test.ts)). The step that
  stops a fast body ends with a normal force of about m·v/dt. Before this, the next step warm-started it at α·γ =
  0.98, and with nothing left to stop it pushed the body back out.
  - A padded (sweeping) pair's closed contacts are marked in that step: contact key bit 30, `CCD_IMPACT_BIT` in
    [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts). The next step warm-starts a marked contact's λ at 0 (its
    penalty as before) and marks it again only if its pair is still padded and the contact closed.
  - Every warm-start path does this: the narrowphase, contact reuse (`copyContacts`) and `emitStaged` (meshes,
    heightfields, a compound's reused contacts). Key matching ignores the bit. `readContactList` leaves it out of
    `feature`; the raw `contacts` buffer has it.
  - Bit 30 is free under CCD: only SDF point ids use it, and CCD refuses an SDF backend.
  - Updated 2026-12-12 on `ste-3785-rc-stabilization` from `d07aefd0` (STE-3732). For native
    `SPHERE_FEATURE` impacts, the CCD contact writer sets the rolling bit (29) alongside bit 30.
    This keeps the step-start lever arms in the unchanged solve shader. Matching ignores the
    companion bit for this feature and reuse clears it with the marker. Mesh sphere rows
    already carry bit 29, so they only need bit 30. Other rolling mesh rows keep their prior rule.
    Raw buffer consumers should mask both bits when comparing sphere features.
  - Since STE-4492 the same two bits also mark a swept rigid patch, including its first
    open step. Mask both bits when comparing raw feature keys across an impact. The exposed
    `feature` already omits them.
  - Measured on the M4 Max, 10 cm boxes and hull cubes: density 1 at 50-200 m/s and density 1000 at 50 m/s rebound
    0-0.051 m/s (on `main`: 0.053-0.138 at density 1, 1.79-1.82 at density 1000, with gravity). Dense boxes and hulls
    at 100 m/s still leave the wall at 7.6-7.8 m/s; the impact step itself spins them (FINDINGS).
  - Unchanged: no pair sweeps in a resting stack, so nothing is marked; 10 boxes for 2 s are bit for bit the same with
    `ccd` on and off. With `ccd` off no module changes.
- **Turn check** (STE-3746, 2026-12-04; branch `ste-3746-ccd-turn-check` from `main` at `1300009`; `makeCcdTurnWGSL`
  in [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts), `CcdTurnStage3D` in
  [`ccd-turn.ts`](../src/avbd3d/gpu/ccd-turn.ts); tests in [`tests-gpu/ccd.gpu.test.ts`](../tests-gpu/ccd.gpu.test.ts)).
  A pad holds a body's turn at its last angular velocity; a turn the step itself makes (a tilted box's stopping
  step, a box spun up in a pile) can take its corners through a thin wall.
  - One pass after the solve, while CCD is on: a dynamic box or hull whose turn this step moved its farthest point
    more than the CCD speed times dt (the turn times its bounding radius; the centre's move is the sweep's, which the
    pads cover) is checked against each fixed body it has contacts with this step.
  - As of 2027-01-02 (STE-4519) this check uses the pair margin and skips sensor
    contacts. Adding the first native sensor after CCD is active replaces the
    turn shader on the next CCD step. The sensor can still report a touch.
  - The plane is the pair's normal out of the fixed body, through its outermost contact point. Corners (a hull's
    vertices) that started the step no deeper than the contact margin and end it deeper than twice it are pushed
    back out along the normal to the margin, and the body's velocity into the plane is removed.
  - Its spin is not changed and no λ is, so contact events and their impulses are as before.
  - Its own layout and bind groups (six storage buffers); with `ccd` off nothing is made or dispatched.
  - Measured on the M4 Max (FINDINGS 2026-12-04 "CCD turn check"): with `exactSpin`, the 24 tilted bullets no longer
    cross the wall and the pour loses 1 0 0 (20.33 a run on average without the check).
- **CCD: open rows without stiffness: `ccdInertOpenRows`** (STE-3760, 2026-12-08; branch
  `ste-3760-ccd-inert-open-rows` from `main` at `d2aa4a3`; `ccdInertOpenRowsWGSL(code, on)` in
  [`wgsl-ccd-inert.ts`](../src/avbd3d/gpu/wgsl-ccd-inert.ts), `GpuSolverOptions` and `WorldOptions`
  `ccdInertOpenRows`; tests in [`tests-gpu/ccd-inert-open-rows.gpu.test.ts`](../tests-gpu/ccd-inert-open-rows.gpu.test.ts)
  and [`tests/ccd-inert-open-rows-variant.test.ts`](../tests/ccd-inert-open-rows-variant.test.ts)). Boolean, fixed at
  construction, **opt-in, default off**. Not part of what a snapshot checks. Measured on the M4 Max under headless
  Dawn only ([FINDINGS](FINDINGS.md) 2026-12-08 "`ccdInertOpenRows`").

  ```ts
  const world = await World.create({ renderer, maxBodies: 4096, ccd: true, ccdInertOpenRows: true });
  ```

  - **What it fixes.** The primal adds every contact row's penalty to the body's system whatever its force, as the
    reference and upstream do. A row `ccd` padded can stay open for the whole step, and it then stiffens the body
    along its normal with no force. A heavy brick falling fast onto a light one resting on the ground gets such a row
    against the ground (its sweep reaches through the light brick), and both leave bouncing: 5.38 m/s at 30 m/s and a
    density ratio of 10, against 1.70 without `ccd`.
  - **What it changes.** In the rigid primal, a row that `ccd` padded and that was open at the step's start, whose
    normal force is 0 in this iteration, adds none of its three penalties to the body's 6×6 system. Once it closes it
    pushes and stiffens as before. "Padded and open" is C0·(1 − α) over the contact margin: `ccd` stores a padded open
    row's C0 as (gap + margin) / (1 − α); an ordinary row apart at the step's start stores gap + margin and is left
    as it was. Only while `ccd` is on this step (`Params.fineGrid.w` over 0). Particles' primal is untouched.
  - **Data flow.** `WorldOptions` → `GpuSolverOptions` → a text rewrite of the built-in solve module (all three:
    plain, body aux, sensor proof), applied after every other solve variant. No buffer, binding, pipeline or pass is
    added. Off or absent, every module is the text it was. On with `ccd` off, the solve module is the variant's text
    and computes what the plain one does. A caller's own solve module refuses the option.
  - **Composition.** Since STE-4492 the dual for hull sweeps or moving pairs carries both the
    inert-row guard and the shared impact penalty. The capsule preference still applies to
    the geometry module.
  - **Not covered.** The reference (`src/avbd3d/ref/`) is unchanged and has no speculative rows. The light brick's press
    into the floor at 30 m/s (up to 42 mm) is the first contact between two dynamic bodies, which `ccdDynamic` pads.
  - **Measured** (M4 Max, headless Dawn): a density-10 brick dropped on a resting density-1 brick leaves at 0.78 and
    1.55 m/s at 20 and 30 m/s (`ccd` alone 3.56 and 5.38; no `ccd` 0.81 and 1.70); `ccd`'s bullet shots back out at
    most 0.031 m/s. Jointed Drop is the same as with `ccd` alone over 5 runs; on the ragdoll pile the fastest body over
    the last 100 of 600 steps is higher in 4 of 5 runs (not traced). Cost over `ccd` alone: none on the ragdoll pile,
    1–4% on terrain, 4–6% on a 10,000-box pile (trajectories differ; not isolated).
- **CCD capsule slot rule** (STE-3760, 2026-12-06; branch `ste-3760-capsule-touching-first` from `main` at
  `7a7c801`; `ccdCapsuleTouchingFirstWGSL(code, on)` in [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts),
  `GpuSolverOptions` and `WorldOptions` `ccdCapsuleTouchingFirst`; tests in
  [`tests-gpu/ccd-capsule-touching-first.gpu.test.ts`](../tests-gpu/ccd-capsule-touching-first.gpu.test.ts) and
  [`tests/ccd-capsule-touching-first-variant.test.ts`](../tests/ccd-capsule-touching-first-variant.test.ts)).
  Boolean, fixed at construction, **opt-in, default off**. It has no effect while `ccd` is off.
  - What it changes: in the `ccd` mesh and heightfield geometry module, a capsule's manifold slot keeps two points,
    the lowest and the highest triangle. With the option each candidate is ranked first by whether it is open
    (gap over 0 at the capsule's own radius) while the capsule's sweep is no longer than `ccd.minSpeed · dt`, that
    is, while the capsule is padded only by its turn: a touching point takes the place before an open one. A capsule
    that sweeps further than that (one that could tunnel) is ranked as `ccd` alone ranks it.
  - Data flow: `WorldOptions` → `GpuSolverOptions` → `CollisionStage3D` → a text rewrite of the `ccd` geometry
    module (two `var<private>` arrays of 4; no buffer, binding, pipeline or pass added). Off, the module is the
    text `ccd` compiles today, and without `ccd` the default's.
  - Covers a lone capsule and a compound's capsule children (one routine). Not part of what a snapshot checks.
  - Measured on the M4 Max under headless Dawn ([FINDINGS](FINDINGS.md) 2026-12-06 "`ccdCapsuleTouchingFirst`").
    Why the rule works is not isolated.
- **Turn check for compounds** (STE-3746, 2026-12-05; branch `ste-3746-compound-turn` from `main` at `c74f42a`;
  `makeCcdTurnWGSL(hulls, compounds)` in [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts), `GpuSolverOptions` and
  `WorldOptions` `ccdTurnCompounds`; tests in
  [`tests-gpu/ccd-turn-compounds.gpu.test.ts`](../tests-gpu/ccd-turn-compounds.gpu.test.ts),
  [default and disabled compound CCD checks](../tests-gpu/ccd-includes-compounds.gpu.test.ts) and
  [`tests/ccd-turn-compounds-variant.test.ts`](../tests/ccd-turn-compounds-variant.test.ts)). Boolean, fixed at
  construction. It has no effect while `ccd` is off. As for `stepStartArms`, it is not part of what a
  snapshot checks: a snapshot restores into a World with either setting and continues with that World's.
  - **Default: follows `ccd`, since 2026-12-06** (the owner's decision; `main` at `b63697c` plus the
    `ste-3746-ccd-includes-compounds` branch; opt-in and default off from 2026-12-05 until then). Absent, a World
    or `GpuSolver3D` with `ccd` on runs the compound turn check; `ccdTurnCompounds: false` leaves compounds out, which
    is what `ccd` ran before. With `ccd` off (the library default) no turn module is made either way: the same
    shaders byte for byte and the same results bit for bit as before
    ([`ccd-includes-compounds.gpu.test.ts`](../tests-gpu/ccd-includes-compounds.gpu.test.ts),
    [`ccd-includes-compounds.test.ts`](../tests/ccd-includes-compounds.test.ts)). A `ccd` scene without compounds
    compiles the compound text but steps bit for bit as with `false`. An existing `ccd` scene that holds compounds
    changes. [FINDINGS](FINDINGS.md) 2026-12-06 "`ccd` covers compounds".
  - The turn check's gate and plane are as above; a dynamic compound now passes the gate too. Every part's points are
    tested against every fixed-body manifold the compound has: a box part's 8 corners, a hull part's vertices, a
    sphere's centre and a capsule's two end centres less the radius. The push and the velocity change are the turn
    check's.
  - The normal is turned into the body's frame at the step's start and end once per manifold, and into each part's
    once per part, so each point is two dot products.
  - The compound records are read from the hull buffer, bound as for hulls: the pass keeps six storage buffers.
  - Off: the turn module's text is byte-identical to before (pinned hash); on, taking its insertions out gives that
    text back. Boxes and hulls in a scene without compounds step bit for bit as without the option.
  - Cost, the 2,000 compounds pour falling (M4 Max): the check's own work is within the A/A; the World it pushes
    takes a different trajectory and its colouring adapts differently, so a seed can cost more or less (0.963-1.046
    a step over six seeds, median 0.998; one seed 2.6-4.8% in repeated runs).
  - Measured on the M4 Max (FINDINGS 2026-12-05 "CCD turn check for compounds"). Not covered: dynamic neighbours.
    The push ignores them, and 2208's overlap with #5808 after its push is 0.198 m, against 0.081 m without the
    option.
- **Turning movers** (STE-3746 step 1, 2026-12-04; branch `ste-3746-ccd-mover-turn` from `main` at `c6978c8`;
  `ccdMoverTo` in [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts); test in
  [`tests-gpu/ccd-geometry.gpu.test.ts`](../tests-gpu/ccd-geometry.gpu.test.ts)). Against a fixed body, a body is
  padded when its relative speed plus its farthest point's turn, `|v| + (|ω_i| + |ω_j|)·r_i`, is over `minSpeed`.
  Before, only the fixed body's spin was counted, so a thin part turned into a surface at less than `minSpeed` (the
  compounds page's table 5607, STE-3747) got no pad although the pad itself holds the turn.
  - Every pad site uses it (broadphase and contacts pads, triangle pads, compound pairs). The swept cell walk
    (`ccdMover`) still follows the sweep only.
  - With `ccd` off no module changes. With `ccd` on, the CCD variants differ at that line only.
  - Measured on the M4 Max (FINDINGS 2026-12-04 "CCD movers count their own turn"): the table turning a leg into a
    heightfield, a mesh or a box at 2.9 m/s and 5.9 rad/s now stops 12.5-14.0 mm in at the impact step (41.2-75.3
    mm before). Later landings below `minSpeed` are not covered.
  - A settled pile gets no new movers, and its drift is unchanged bit for bit.
- **Meshes, heightfields and compounds** (WC-13 slice 2, 2026-12-04; branch `ste-3343-wc13-ccd-geometry` from `main`
  at `578b71c`, merged with `main` at `e377947`; `ccdGeometryWGSL` and `ccdEmitStagedWGSL` in
  [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts); tests in
  [`tests-gpu/ccd-geometry.gpu.test.ts`](../tests-gpu/ccd-geometry.gpu.test.ts)).
  - `CollisionStage3D.useCcd` also remakes the `geometryContacts` and `emitStaged` modules (when the World has
    meshes, heightfields or compounds) through the two rewrites. Without `ccd` they compile what they did.
  - Each triangle a mover's swept bounding sphere can reach gets a pad: the mover's approach along the triangle's
    normal (on the centre's side of a double-sided triangle) plus its turn. Spheres and capsules grow by it. A box
    or hull keeps the triangle face's points within the pad of its plane, clipped where its sweep meets the plane.
    The triangle walks (BVH and heightfield cells) follow the sweep.
  - A compound's children do the same against meshes and heightfields. Against a fixed body, a sphere or capsule
    part of the mover grows, or else the fixed piece it meets. Since STE-4492 a hull part meeting
    a box or hull uses the linear sweep of the actual pieces. A marked tread tries its own test first.
  - Measured on the M4 Max (FINDINGS 2026-12-04 "Continuous collision, second slice"): bullets of 5-10 cm at
    50-200 m/s stop at one-sided, double-sided and closed mesh walls at the 10 mm margin, and none passes the hilly
    heightfield; thin compounds at 10-100 m/s stop at box and mesh walls.
  - On a slope, the step after a fast impact turns the speed along the surface, and the body can sink up to about
    its radius into a curved surface in that step before the next step's sweep holds it (FINDINGS).
  - Cost on the M4 Max at `minSpeed` 4.8: WC-6's mesh pour within 1%; the compounds page's pour 2-3% at 2,000 and
    3-6% at 10,000. The page leaves `ccd` off: its few lost compounds sink slowly under the pile, below the
    threshold, and CCD does not remove them.
- **With `particleMarginFraction`** (STE-3723): the two compose.
  - `CollisionStage3D.contactsCode` applies the CCD rewrite first, then the hull vertex fallback, then the margin
    rewrite over both. The other order cannot work, because CCD's anchors hold the margin expression the margin
    rewrite replaces.
  - CCD pads no particle pair, so the margin applies to particle pairs as before.
  - `tests/ccd-variant.test.ts` checks the composition; `tests-gpu/ccd.gpu.test.ts` compiles and steps a World with
    both.
- **Values.**
  - `WorldOptions.ccd` and `world.ccd` take `{ minSpeed }` or `null`. `minSpeed` must be finite and at least 0
    (`RangeError`; anything but an object or null is a `TypeError`), and 0 is off.
  - The solver's `params.ccdMinSpeed` is the same value, written to `Params.fineGrid.w` (0 before).
  - A step with it above 0 throws, before compiling anything, when `params.alpha > 0.999`, with a collision backend
    (SDF), or with a caller's contacts module.
  - `solver.hasCcd` says whether the variants are compiled.
  - **Snapshots.** `World.save` carries the setting in the solver's params.
    - Since WC-13 (2026-12-04), `World.restore` refuses a snapshot whose CCD on or off differs from the restoring
      World's, naming both. Before that, the restore switched CCD on silently.
    - With CCD set to match, the restored World continues bit for bit (`tests-gpu/ccd.gpu.test.ts`).
    - See [Save and restore](#save-and-restore-l2-slice-1-2026-12-04-ste-3347).
- **Grid reach.** A small fixed body in the broadphase grid is found by a walk of the mover's 27 cells plus up to
  `CCD_MAX_REACH` (2) more cells along each axis the sweep moves.
  - `readCounters().ccdReachCapped` reports a capped grid walk. Since STE-4492 a small rigid body that
    travels farther than two of its own cells on any axis also checks the rigid slots directly.
    In a two-level grid with `ccdDynamic` off, fast coarse movers use the same path to find fine fixed
    targets. The closest approach of the bounding spheres rejects distant pairs. The grid skips
    those pairs and the higher index owns a pair of two such bodies. The extra work is O(kN) for
    k direct probes and N rigid slots. A capped walk alone does not imply a missed rigid contact.
  - Large fixed bodies (floors, walls, slabs) are tested against every body, so they need no walk.
  - **Fast fixed bodies in the grid** (STE-3734). In `gridCount`, a small fixed body whose farthest point moves
    faster than `minSpeed` marks how many cells it crosses this step: 1 or 2 per grid level, in `C_STAGED` bits
    27-30 (cleared by `beginFrame`).
    - `findPairs` then widens every probe's walk at that level by the mark, still at most `CCD_MAX_REACH` past the
      27 cells. `findFixedLarge` widens a fast fine fixed body's own coarse walk by its travel.
    - A crossing of more than 2 cells is capped and reported in `ccdReachCapped`.
    - In the tests, a 0.2 m fixed cube at 40 m/s passed a resting 0.2 m box from 26 of 40 starting distances with
      the marks taken out, and from none with them.
    - With no fixed body moving fast, these marks stay clear. Dynamic reach uses its own word.
- **Contacts read back and events.**
  - Speculative manifolds from meshes, heightfields and compounds are read back like the others.
  - An open contact stores `c0x = (gap + margin)/(1 − α)` and has `lam` 0. `readContactList` returns it like a
    touching contact.
  - **Contact events** (since WC-13 slice 3, 2026-12-04; branch `ste-3343-wc13-ccd-events` from `main` at
    `aeb2557`). With CCD on, a contact found with its surfaces apart (a speculative one) does not touch: a pair
    begins at the first step that finds one of its contacts closed. `ContactWatch.run` takes `open`, the margin over
    `(1 − α)`, and the World passes it while `ccdMinSpeed > 0`. With [rigid contact margins](#rigid-contact-margins)
    (2027-01-02, STE-4519), the World passes both operands for the shader to apply this threshold per pair.
    - The first such step compiles a second touching pass, `OPEN_WGSL`, a rewrite of the events module.
    - Without `open`, the module, its params and its dispatch are what they were. The fake-device World
      fingerprints are unchanged.
    - A fast body's begin comes at the step after the speculative contact stopped it, the step a World without CCD
      reports it at. In the events test's landing (5 m/s) it is step 31 at 5.069 N·s (4.64 before STE-3732), against
      step 31 at 5.07 without CCD. Before this slice, with CCD it was step 30 at 0.43 N·s.
    - **How hard** (contract change under CCD, STE-3732, 2026-12-04; branch `ste-3732-ccd-impulse` from `main` at
      `96e3217`; tests in [`tests-gpu/ccd-impulse.gpu.test.ts`](../tests-gpu/ccd-impulse.gpu.test.ts)): the begin
      step's final normal force times dt, plus the pair's speculative pushes since its last closed step. Each step a
      pair's all-open manifolds add their push (|Σ λ.x|·dt) to the pair's entry in a pending set; while the pair stays
      all open, the entry is carried to the next step's set (`pendingCarry`); the begin adds last step's entry. A pair
      that misses a step or touches drops its entry. Without CCD a begin is what it was.
      - Measured on the M4 Max (box, sphere and hull cube bullets, box and mesh walls): 1.000 of m·v at 50 and
        100 m/s, and 0.912-0.915 at 200 m/s, where the stopping step's last 17 m/s ends with λ 0 and is in no final
        force. Before, the begin was its own step's push only: 0.84-0.85 at 50 m/s, 0.67-0.68 at 100 and 0 at 200.
      - Dense boxes and hulls at 100-200 m/s either pass the wall or are spun by the impact step and thrown back, so
        their begin is above m·v (1.03-1.10; FINDINGS "CCD bullets", cause 3).
      - The pending sets (`contact pending`, 2 × the pair sets' slots × 16 bytes) are the CCD events pipeline's
        eighth storage binding (with the uniform, nine bindings; no pipeline has more than eight storage buffers).
        They are made with the CCD pass, so a World that never steps with CCD has none, and nothing changes with
        CCD off.
      - Snapshots: `World.save` writes them (section `contactPending`) once made. `World.restore` loads them when
        the snapshot has them (making them if this World had not), and otherwise empties them: a CCD snapshot saved
        before STE-3732, or by a World that never stepped with CCD, loads, and a begin right after it reports its own
        step's push only.
    - A pair whose contacts are all speculative after it began ends, as a separating one does.
- **Cost.** Nothing while off: no module is compiled.
  - Once on, on the M4 Max (FINDINGS): a settled pile of 10,000 boxes is 5-8% slower (1.70 to 1.83 ms a step), and
    WC-6's 4,096-body mesh pour 1-2% slower.
  - More pairs and contacts only near fast bodies. A sweep reaching past the cell walk is capped and reported, not
    walked further.
- **Behaviour changes when on.**
  - Scenes that drop bodies faster than `minSpeed` onto fixed bodies land differently from the start, and chaotic ones
    then diverge (FINDINGS).
  - A box resting in a V groove sits 6 mm higher.
  - A large pile may not sleep at a low `minSpeed`.
- **`ccd: true`** (since WC-13, 2026-12-04) uses the recommended speed: `CCD_SWEEP / dt`, with
  `CCD_SWEEP` = 0.08 m. That is 4.8 m/s at 1/60.
  - It follows `world.dt` until `world.ccd` is set to a `{ minSpeed }` or null.
  - `world.ccd` reads back as `{ minSpeed }`, the speed in force.
- **Recommended `minSpeed`: 5 m/s at dt 1/60.** Scale it with the step: about 0.08 m divided by dt, which is
  10 m/s at 1/120. Measured on the M4 Max (FINDINGS):
  - **Where tunnelling starts.** Without CCD, 10 cm spheres, boxes and capsules start passing a 2 cm wall at 5 m/s at
    dt 1/60 (8.3 cm a step), and at 10 m/s at 1/120. With `minSpeed` 5, none passes at 3-15 m/s at either step.
  - **Below 5, CCD changes scenes that do not need it.**
    - At 2, the capsule ragdolls on stairs end 2.59% still moving (bound 2%), and the 1,000-body pile never sleeps.
    - At 3, a ragdoll part is thrown at 11.0 m/s (bound 10).
    - At 5 and 8, the ragdolls are bit-identical to off, and the pile sleeps at step 1,050 (1,090 off).
  - **Thinner bodies or walls** start tunnelling at lower speeds: about (body + wall thickness)·0.7/dt. Lower
    `minSpeed` for them, and expect the changes above.

### Particle CCD: speculative contacts for moving particle pairs (opt-in) — 2026-12-04, STE-3728

Opt-in, off by default (off: the World compiles and allocates exactly what it did). Source: branch
`ste-3728-particle-ccd` from `main` at `e358da4`:
- [`wgsl-particle-ccd.ts`](../src/avbd3d/gpu/wgsl-particle-ccd.ts): `particleCcdBroadphaseWGSL`,
  `particleCcdContactsWGSL`, `PCCD_TUBE` (4), `PCCD_CAP` (8), `C_PCCD_REACH`, `C_PCCD_CAPPED`;
- [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts): `CollisionStageOptions.particleCcd`, `broadphaseCode`,
  `contactsCode`;
- [`solver.ts`](../src/avbd3d/gpu/solver.ts): `GpuSolverOptions.particleCcd`, `GpuCounters3D.particleCcdReachCapped`
  and `particleCcdCapped`; [`solver-storage.ts`](../src/avbd3d/gpu/solver-storage.ts) and
  [`buffer-descriptor.ts`](../src/avbd3d/gpu/buffer-descriptor.ts) (`counterWords`);
- [`world.ts`](../src/lib/world.ts): `WorldOptions.particleCcd`.

The original [December 4 measurements](FINDINGS.md) used an M4 Max.
See [ordered replay](FINDINGS.md#particle-replay) and [Vulkan verification](FINDINGS.md#geometry-startup)
for the January 1 checks.

```ts
const world = await World.create({ renderer, maxBodies: 64, maxParticles: 65536, dt: 1 / 60, particleCcd: true });
const { particleCcdReachCapped, particleCcdCapped } = await world.solver.readCounters();
```

- **What it does.** Contacts are found once, at the start of a step. A particle pair that closes by more than about
  r in a step meets no contact row during it, and ends inside or past the other ([FINDINGS](FINDINGS.md) "The cloth
  pile at 60 Hz"). With the option, such a pair gets a speculative contact at the step's start, as
  [speculative particle contacts](#speculative-particle-contacts-d2-5-2026-12-03-ste-3655) give a particle near a
  moving fixed body: the contact stores its gap and pushes only if the step would close it.
- **Which pairs.**
  - A pair with a dynamic particle whose relative travel this step, `s = |v_a − v_b (+ g·dt against a fixed
    body)|·dt` at last velocities, plus a rigid partner's turn `|ω|·R·dt`, is more than half the particle's radius
    (of two particles, the smaller). Slower pairs get no pad.
  - The other body: another particle, of the same set (under `selfCollision`) or another self-colliding set, or a
    rigid body (box, sphere, capsule, hull; dynamic or fixed).
  - Exclusions are those of every pair, unchanged: collision groups (`filters`); for two particles, both in a
    self-colliding range (`setSelfCollision` on each set); the no-collide list (element endpoints, cross springs,
    hinge pairs from `excludeWhileHeld` while their edge holds, ignored pairs).
- **Broadphase** (`particleCcdBroadphaseWGSL`, over the speculative particle broadphase, after the self-collision
  and CCD rewrites).
  - `testPair` grows the bounding-sphere, box and face-axis tests by the larger of `s` and the D2-5 pad.
  - **Selection (STE-3752, 2027-01-01, `46101e30`).** After filters and exclusions, a closing pair found
    only through the extra pad enters the probe's private list. `pccdOffer` keeps the first `PCCD_CAP` (8)
    in order of estimated impact time, breaking ties by lower partner slot. It estimates time `t` as the
    bounding-sphere gap divided by closing speed along the line of centres, ranked by `t / (t + dt)`.
    This estimate sets priority only. Every candidate beyond eight increments
    the drop count, including one that displaces an earlier choice. After all walks, `pccdFlush` routes
    winners through the same append as ordinary pairs in both `findPairs` and `findFixedLarge`.
    Touching pairs and those inside the ordinary speculative pad bypass the cap.
  - A probe whose sweep (`v·dt + g·dt²`) ends two or more grid cells away along its largest axis also walks a
    3 × 3 tube of cells along that axis, past the 27 (past the CCD reach when `ccd` is on), up to `PCCD_TUBE` (4)
    layers; a longer sweep is cut short and counted. A dynamic body at the same level in a tube cell is tested by
    the higher index when its own walk (its 27, CCD reach and tube) reaches back, and otherwise by the finder, so
    each pair is tested once.
- **Contacts** (`particleCcdContactsWGSL`, over the speculative particle contacts module, after the CCD rewrite and
  before the hull vertex and particle margin rewrites). The narrowphase grows one particle (D2-5's, else the first
  dynamic particle) by the larger pad and moves its points back to its own surface. A contact whose surfaces are
  apart stores `c0x = (gap + margin)/(1 − α)`; `copyContacts` applies the same rule. A particle collides as a
  sphere, so these contacts keep no static-friction anchors. Touching pairs come out as without the option, so
  `particleMarginFraction` applies as before. Contact events never report particles.
- **Counts (STE-3752, 2027-01-01, `296b47df`, `da175518`).** Particle CCD adds two words after the 16 base counters.
  Dynamic rigid CCD reserves one further word. [`readCounters()`](../src/avbd3d/gpu/solver.ts)
  copies the entire block in one submission, with direct dispatch sizes immediately after it when enabled.
  Both `particleCcdReachCapped` (probes whose sweep was cut short) and `particleCcdCapped` (padded pairs dropped
  past the cap) count through the same submitted step as the contact totals. Both accumulate since creation
  and are omitted from saved snapshots. If the World is destroyed during the read, the optional
  block solver skips the follow-up copy of the released colour buffer.
- **Lists during reset (STE-3752, 2027-01-01, `2a516c99`).** The solver's `readPairs()` and
  `readContactList()` first read the counts so they can copy only the occupied rows.
  If the World is destroyed between these two submissions, the list promise rejects with
  `Solver is destroyed`. An already submitted `solver.readCounters()` can still finish.
- **Repeatability (STE-3752, 2027-01-01, `46101e30`).** Selection is independent of atomic grid fill order.
  For bitwise replay on one device use `clashFallback: 'serial'` and enough storage to prevent overflow.
  Parallel solves can still race on a clashing colour, even when the cap drops nothing.
  [The 60 Hz regression](../tests-gpu/cloth-pile.gpu.test.ts) compares the ordered preset after
  60 steps with and without per-step reads. A second case deliberately limits the graph to eight
  colours after upload so that clashes occur. It compares all particle records at step 21 and
  once a second across two ten-second drops with different readback timing.
  The old first-eight policy and the divergence at step 14 on
  `c6978c8` are recorded in [FINDINGS](FINDINGS.md), 2026-12-04, "The 60 Hz cloth pile does not repeat".
- **Try it** (STE-3752, 2027-01-01, `57c454f9`). [Replay four sheets](https://three-avbd.vercel.app/examples/cloth-pile.html?replay)
  starts the [ordered preset](../examples/cloth-pile-scene.ts) at 60 Hz. It combines `particleCcd: 'particles'`
  for the sheets with `particleContactDistance` for the two fixed props, `particleMarginFraction` for
  the rigid contacts and pre-sized adaptive storage. **Drop again** rebuilds the same initial state.
  Other counts and rates select the original settings.
- **Values.** `WorldOptions.particleCcd` (`GpuSolverOptions.particleCcd`): a boolean or `'particles'` (below;
  `TypeError` otherwise); on only
  with `maxParticles` (`Error` otherwise) and the built-in contacts module. A step with it throws `RangeError` when
  `params.alpha > 0.999`. It compiles the speculative particle modules, rewritten, at creation;
  `particleContactDistance` then only changes Params. Not settable after creation; not carried by snapshots.
- **Measured** (M4 Max; FINDINGS): the 60 Hz × 20 cloth pile meets its bounds at 32 and 64 sheets (closest pair
  17.8 and 17.6 mm against r 16.1; height 1.04 and 0.96), at a lower GPU cost than without (fewer pairs); the 120 Hz
  page's step is 7.7–8.3 ms with it against 8.3–9.2 without. Standing ragdolls at 60 Hz: 3 of 100 through, from 22. The
  tablecloth's fast pull carries more props off (420 of 480, from 372), so that page leaves it off. The cap drops
  pairs often during a pile's landing (counted); no sweep was cut short.
- **Scope `'particles'` (opt-in, 2026-12-04, STE-3728; branch `ste-3728-pccd-particles` from `main` at `fabd74a`).**
  `particleCcd: 'particles'` pads only a pair of two particles (cloth against cloth under `selfCollision`); a
  particle and a rigid body are paired and contacted as with D2-5 alone. It is one line more in `pccdPad`
  (`particleCcdBroadphaseWGSL(code, 'particles')`, `particleCcdContactsWGSL(code, 'particles')`; type
  `ParticleCcdScope`); the tube, cap, counts and counter block are those of `true`, whose modules are byte for byte
  what they were (every variant's text hashes as on `fabd74a`). Compiled only when asked. Measured against off and
  `true` in [FINDINGS](FINDINGS.md) 2026-12-04 "The particle-pair scope".
  M4 Max, against off and `true`:
  - It keeps the 60 Hz pile's and the fold's gains.
  - With the cloth's `selfCollision` off, the tablecloth pull is identical to off (no props lost).
  - Standing ragdolls are as off (22 of 100 through; 3 with `true`).
  - Recorded misses: the tablecloth's strain bound (±2 points of off) is missed with self-collision on, lower than off.
  - Its cost bound was undecided under load.
- **Not covered:** particles against meshes and heightfields (`geometryContacts` keeps its D2-5 pad only), rotation
  within the step beyond the turn pad, and sweeps longer than the tube (counted).
- **Composition.** Broadphase: self-collision, then CCD, then particleCcd. Contacts: CCD, particleCcd, hull vertex
  contacts, particle margin. `tests/particle-ccd-variant.test.ts` checks every combination's anchors;
  `tests-gpu/particle-ccd.gpu.test.ts` the fold at 60 Hz and two sets dropped crosswise.

### Particle contact margin (opt-in) — 2026-12-04, STE-3723

Opt-in, absent by default (the World compiles exactly what it did). Source: the `ste-3723-particle-margin` branch
from `main` at `3bea34a`: [`wgsl-particle-margin.ts`](../src/avbd3d/gpu/wgsl-particle-margin.ts) (the rewrite),
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`contactsCode`, `useGeometry`, `useCompounds`),
[`solver.ts`](../src/avbd3d/gpu/solver.ts) (`GpuSolverOptions.particleMarginFraction`), [`world.ts`](../src/lib/world.ts).
Measured on the M4 Max only ([FINDINGS](FINDINGS.md) 2026-12-04 "A particle contact margin";
`docs/measurements/particle-margin-2026-12-04.json`).

```ts
// A rigid body on cloth sits on the particles, not half a radius into them
const world = await World.create({ renderer, maxBodies: 64, maxParticles: 4096, particleMarginFraction: 0.1 });
```

Since 2026-12-05 (STE-3658) `particlePairMarginFraction` does the same for pairs of two particles, through the same
rewrite ([Tet contact](#tet-contact-d5-slice-3-2026-12-05-ste-3658)); either option alone or both.

- **What it does.** A contact rests `contactMargin` (0.01 m) past touching. With the option, a contact between a
  particle and a body that is not a particle uses `min(contactMargin, fraction × the particle's radius)` instead:
  with 1 cm particles and 0.1, 1 mm. Every other pair (rigid–rigid, particle–particle under `selfCollision`) keeps
  `contactMargin`. This covers both directions: a prop resting on cloth, and the cloth resting on a table, a proxy
  or a mesh (cloth particles then rest 0.5–1.2 mm into a box instead of 4.6–9.7 mm).
- **Values.** `WorldOptions.particleMarginFraction` (and `GpuSolverOptions.particleMarginFraction`): a number in
  (0, 1] (`RangeError` otherwise), with `maxParticles` (`Error` otherwise); not with a custom contacts module. It is
  compiled into the contacts modules and `emitStaged` (`PARTICLE_MARGIN_FRACTION`), so it is fixed for the World.
  `world.solver.particleMarginFraction` reads it.
- **What it changes, measured.** At 0.1: a frictionless plate on a slowly pulled tablecloth is carried at 4% of the
  cloth's speed (60–96% without); heavier props with smaller bases (cup, bowl, box) at 16–21% at dt 1/120 and 6% at
  1/480. The tablecloth scene's median at combined friction 0.15 falls from 50 to 19 cm (60 to 14 cm with tethers).
  Particles at rest on a box or a sphere move no faster, no speculative sweep crosses, and the cape and garment
  crowds keep their bounds. 0.05 and 0.02 carry hardly less, and particles draped on a sphere then move faster than
  without: 0.1 is the measured choice.
- **Not covered:** particle–particle pairs (self-collision), the SDF bridge's contacts, and the stale normal of a
  step: a base's edge meeting cloth particles that travel a large part of their radius in a step still drags it.

### Skeleton binding (D2-6, 2026-12-03, STE-3655)

Additive: a World that never calls `bindSkeleton` is unchanged (the binding is a composition of the
public calls in the three sections above and "Capsules"; no solver call, WGSL, buffer or descriptor
row was added). Source: [`skeleton-binding.ts`](../src/lib/skeleton-binding.ts) (and a one-method
forward in [`world.ts`](../src/lib/world.ts)), `main` at `caf203c` plus the `ste-3655-skeleton-binding`
branch; design: [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md) §7.2 (with its D2-6 progress
note in §10).

```ts
const world = await World.create({ renderer, maxBodies: 64, maxParticles: 1200, maxTargets: 32, dt: 1 / 120 });
root.updateMatrixWorld(true);                            // the bones' matrixWorld, current
const body = world.bindSkeleton({
  skeleton: character.skeleton,                          // a Three.js Skeleton (or a bone count, with pose)
  bones: ['Hips', 'Spine', 'Chest', 'Neck', 'LeftArm', 'LeftForeArm'], // default: every bone
  proxies: [                                             // in each bone's frame, world units
    { bone: 'Chest', capsule: { from: [0, -0.1, 0], to: [0, 0.15, 0], radius: 0.14 } },
    { bone: 'LeftForeArm', capsule: { from: [0, 0, 0], to: [0, 0.25, 0], radius: 0.04 } },
  ],
  group: 2, collidesWith: ~0,                            // the proxies' collision groups
})!;                                                     // null when target records or body slots run out
body.pin(cape, collar, { mesh: capeMesh });              // skinned pins from the mesh's skinIndex/skinWeight
body.attach(cape, hem, { bone: 'Hips' }, { stiffness: 2e3 }); // a soft follow of one bone
// each frame: animate, root.updateMatrixWorld(true), then
body.update();                                           // reads bound bones' matrixWorld; allocates nothing
world.update(frameSeconds);
body.update({ teleport: true });                         // on an animation cut or a respawn
body.remove();                                           // targets, proxies and attachments go
```

- `world.bindSkeleton({ skeleton, bones?, pose?, proxies?, group?, collidesWith?, friction? }) →
  SkeletonBinding | null`. `skeleton` is a Three.js `Skeleton` (poses read from `bone.matrixWorld`) or a
  bone count (then `pose`, 16 numbers per bone, is required). `bones` (indices or names; a name held
  by two bones throws) picks the bones that get a target, in target order; default all. The starting
  pose is the bones' `matrixWorld` (or `pose`) checked as `setMatrices` checks it. Everything is
  checked before anything is made; if a record or body slot runs out, what was made is taken back and
  the result is null; a proxy the World refuses (a bad radius, a capsule under SDF) throws, likewise
  leaving nothing.
- `SkeletonBinding`: `skeleton`, `boneCount`, `bound` (skeleton indices, in target order), `targets`
  (its `TargetGroup`), `proxies` (`Body[]`, in the order given), `attachments` (those made through it
  that still hold), `alive`, `bone(index | name) → Target | null` (null for an unbound bone).
- Per frame: `update({ teleport? })` reads the bound bones' `matrixWorld` into the binding's own
  buffer and calls `TargetGroup.setMatrices`; `setMatrices(m, { teleport? })` (16 numbers per
  **skeleton** bone, only bound bones' read) and `setPoses(p, { teleport? })` (7 per skeleton bone) for
  a skeleton without Three.js; `SkeletonBinding.matricesOf(skeleton, out)` fills `out` with every
  bone's `matrixWorld`. Read the matrices after the animation and `root.updateMatrixWorld(true)`, or
  they are a frame old.
- **Scale.** A target has a position and a rotation only (D2-1): a uniform bone scale, including
  one inherited from a scaled parent, is dropped from the targets, so proxy offsets and radii are in
  world units, not bone units. Non-uniform scale, shear and mirrors throw (as `setMatrices`). Skinned
  points from a mesh carry the bone's scale **as it is when attached**, so pins stay on Three.js's skin
  while each bone keeps that scale; an animated scale is not reproduced.
- **Proxies**: `{ bone, capsule: { from, to, radius } | sphere: { center?, radius } | box: { size,
  position?, rotation? }, friction? }`, each on a bound bone (else it throws), the shape's pose in the
  bone's frame: a capsule is centred on its segment with its axis along it. Each is a fixed body made
  at its bone's pose times the offset and driven by the bone's target (`Target.drive`), so it moves by
  velocity, pushes and carries what it touches, and a teleport sets it there at rest. `group`,
  `collidesWith` and `friction` apply to every proxy (a proxy's own `friction` wins).
- **Particles**: `attach(set, indices, skin, { stiffness?, local?, unbound? })` and `pin(set,
  indices, skin, options)` (`stiffness: 'pin'`), returning the `World.attach` `Attachment`:
  - `{ bone }`: one bone's target, as `World.attach` with a target (`local` as there).
  - `{ bones, weights }`: four **skeleton** bone indices and four weights per particle (a geometry's
    `skinIndex.array` and `skinWeight.array` for those vertices), remapped to the bound targets; `local`
    as `World.attach` takes it with a skin (default where each particle is now in each bone's frame).
  - `{ mesh, vertices? }`: a `SkinnedMesh` on this skeleton; particle `indices[k]` takes vertex
    `vertices[k]` (default the particle's own index: a set made from the geometry's vertices in
    order), its `skinIndex`/`skinWeight`, and its point in each bone's frame from the geometry's bind
    position, so the pin lands where Three.js skins the vertex (`applyBoneTransform`, then
    `matrixWorld`); a particle placed elsewhere jumps there at its first step. Exact in Three.js's
    default attached bind mode; in detached mode, while the mesh's `matrixWorld · bindMatrixInverse`
    stays as it was when attached. Morph targets are not read; weights are normalised (Three.js
    applies them as stored, the same when they sum to 1).
  - `unbound: 'throw'` (default) throws for an influence of weight above 0 on an unbound bone, naming
    the particle and bone; `'drop'` leaves such influences out and renormalises the rest (a particle
    left with none throws).
- `remove()`: its attachments, its proxies (bodies removed, slots freed) and its target group
  (records freed) go; the particle set stays (pins get their mass back from rest). A rebind reuses the
  records and slots. Removing the group or a proxy by hand also works; `remove` skips what is gone.
- Measured (M4 Max; GPU on Dawn with other GPU jobs on the machine; 2026-12-03,
  `tests-gpu/skeleton-binding.gpu.test.ts`, `tests/skeleton-binding.test.ts`; no claim for the M1 or
  GTX 1080):
  - A 24-bone chain with a branch (non-identity bind pose), 30 animated frames at 2 steps a frame, a
    5 mm proxy on every bone read back against Three.js's `matrixWorld.decompose`: within 7.3e-8 m and
    2.9e-7 rad, and 7.9e-8 m and 2.9e-7 rad under a parent scaled 1.3 (bound 1e-5 m, 1e-5 rad). The
    uploaded target records against the same decomposition (fake device): 1.1e-7 m, 7.2e-8 rad.
  - A capsule proxy (offset 0.15 m from its bone, across the push) moved 1.2 m at 0.6 m/s follows its
    bone within 7.2e-8 m and pushes a 0.3 m dynamic box to x 0.92 m, their centres never closer than
    0.2215 m (touching at the margin: 0.22). Particles resting on box, sphere and capsule proxies of
    turned bones for 3 s: 3.9e-6, 6.1e-6 and 3.7e-6 m from surface plus radius less the margin (bound
    2e-5 m, D2-4's case 3).
  - Pins through a `SkinnedMesh` (72 vertices, 2 to 4 influences, 24 bones), 60 animated frames:
    largest distance from Three.js's skinned vertex 2.2e-7 m at 1 and 2 steps a frame, 2.6e-7 m under a
    parent scaled 1.3 (bound 1e-5 m). Soft follows at 2e3 N/m: within 1.1 to 1.4 cm (sag and lag; no
    bound beyond 5 cm).
  - An animation cut of 0.54 m written with `teleport`: proxy and pins at exactly 0 m/s, 1.4e-7 m
    (pins) and 1.7e-7 (proxy, m plus rad) from the new pose; written as motion: proxy 47.9 m/s, pins
    72.5 m/s. After `remove`, a pin falls as a free particle (1.4306e-2 m in 6 steps, implicit Euler's
    value); a rebind takes the same records and its pins land within 1.3e-7 m of the skin.
  - Host JavaScript, `update()` (fake device, Node 25, median of 15 runs of 2,000; three runs, other
    jobs on the machine): 2.6 to 3.5 µs at 60 bones, 9.5 to 12.8 µs at 200. Allocation, by V8's
    `total_allocated_bytes` over 100,000 updates: 3.6 to 9.0 B per update on average, the measurement's
    own noise (an empty call measured the same way: 1.8 to 5.6 B; one object would be 16 B or more). Before this change the matrix packing (`target-poses.ts`, D2-1) allocated about 300 B
    per bone (17.7 kB per update at 60 bones), all from `Math.hypot` boxing its arguments.
- Limits: linear blend skinning only, as D2-3; no bone scale; proxies are fixed (kinematic), never
  dynamic; fast proxies can still push particles through (speculative contacts are D2-5); a hard
  attachment to a moving bone trails it (use `pin` for collars). Not built: `ParticleSet.transform`
  (moving a whole cloth on a respawn, §2.4) and a headless example.

### Scene spec version 3 and the World loader (D2-7, 2026-12-03, STE-3655)

Additive: documents of version 1 and 2 read, write and hash as before (57 version 1 hashes pinned,
unedited); no solver call, WGSL, buffer, descriptor row or `src/avbd*/ref/` file changed. Source:
[`spec.ts`](../src/scene/spec.ts), [`world3d.ts`](../src/scene/world3d.ts) (new),
[`reference3d.ts`](../src/scene/reference3d.ts), [`backend.ts`](../src/harness/backend.ts) (the
`avbd-world-3d` backend), `main` at `1d4ec61` plus the `ste-3655-scene-spec-v2` branch; the format is in
[SCENE_SPEC](SCENE_SPEC.md) "Version 3", the departures from design §8 in
[SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md) §10 (D2-7). A short document (the full one,
with every entity, is [`examples/skeleton-sheet.scene.json`](../examples/skeleton-sheet.scene.json)):

```json
{
  "version": 3, "dimension": "3d", "name": "pinned sheet", "seed": null, "up": "z", "gravity": -9.81,
  "hulls": [],
  "bodies": [
    { "shape": "capsule", "size": [0.25, 1, 0.25], "position": [0, 0, 1], "rotation": [0, 0, 0, 1], "velocity": [0, 0, 0],
      "angularVelocity": [0, 0, 0], "mass": 0, "inertia": [0, 0, 0], "friction": 0.5, "radius": 0.5 }
  ],
  "constraints": [],
  "particles": [
    { "position": [0, 0.3, 1], "velocity": [0, 0, 0], "mass": 0.01, "radius": 0.02, "friction": 0.4 },
    { "position": [0, 0.3, 0.9], "velocity": [0, 0, 0], "mass": 0.01, "radius": 0.02, "friction": 0.4 }
  ],
  "particleSets": [{ "first": 0, "count": 2 }],
  "elements": [
    { "type": "distance", "blocks": [{ "particle": 0 }, { "particle": 1 }], "stiffness": 2000 },
    { "type": "attachment", "blocks": [null, { "particle": 0 }], "target": 0, "anchors": [[0, 0.3, 0], [0, 0, 0]], "stiffness": "pin" }
  ],
  "targets": [
    { "name": "bone", "position": [0, 0, 1], "rotation": [0, 0, 0, 1],
      "track": { "stepsPerFrame": 2, "poses": [0, 0, 1, 0, 0, 0, 1, 0.1, 0, 1, 0, 0, 0, 1] } }
  ],
  "drives": [{ "target": 0, "body": 0 }],
  "particleContactDistance": 0.05
}
```

```ts
import { createSceneWorld } from './src/scene/world3d.ts';
const scene = await createSceneWorld(sceneSpecFromJSON(text), { device, dt: 1 / 120 }); // validated; maxBodies, maxParticles, maxTargets and gravity come from the spec
for (let i = 0; i < 240; i++) scene.step();              // frame f's poses are written before step f·n; step k ends (k + 1)/n of the way
const state = await scene.snapshot();                    // 13 numbers per body, then per particle
scene.world.destroy();
```

- `createSceneWorld(spec, options)` makes the World (`sceneWorldOptions(spec, headroom)` gives its
  capacities) and loads the spec; `loadSceneIntoWorld(world, spec)` loads into one you made (it sets
  `particleContactDistance` and throws, naming `bodies[i]`, `targets[i]`... when the World has no room).
  Both return a `SceneWorld`: `world`, `bodies`, `particleSets`, `particle(i)`, `targets`, `groups`,
  `steps`, `step()`, `snapshot()`. Creation order: bodies, particle sets, targets, drives, constraints,
  elements. `worldUnsupported(spec)` names the first entry the loader cannot build.
- Hull bodies (since 2026-12-04, STE-3664; source `main` at `878ff6b` plus the `ste-3664-loader-hulls`
  branch): `addHull` at the spec's pose, which is the hull's principal frame (the spec's vertices are in
  it, as the reference's), so each spec hull is one shape with no centre or rotation offset, shared by
  its bodies. Native where the device allows, else boxes, as `addHull` everywhere (`requireHulls` refuses
  the fallback). Matches a scene built with `addHull({ points, position, rotation })` bit for bit over 120
  steps on Dawn (`tests-gpu/scene-world-hulls.gpu.test.ts`); `scripts/collapse-bench.ts` loads through it.
- Refused, naming the entry: SDF, materials, spawns, sail bodies, `ignoreCollision`, constraints attached
  to the world, hard springs, soft joints, a distance element on a target, distance elements between
  rigid bodies, attachments between particles.
- **Matches the call-by-call World bit for bit** on Dawn (M4 Max): capsules, hinges, particle sets
  with distance constraints, targets, groups, tracks, teleports, pins, skinned pins, drives,
  `particleContactDistance` and the example document (`tests-gpu/scene-spec-v3.gpu.test.ts`). A
  capsule's `halfLength` comes back as `size[1]/2 − r`, exact for binary-fraction values only.
- The CPU reference (`toReference3D`) and the `avbd-gpu-3d` backend build capsules and hinges and
  refuse tracks, pins, skins, drives and `particleContactDistance`; `rapier-3d` refuses all version 3
  features. `specFromSolver3D` snapshots capsules and hinges (not finite-stiffness hinges).
- Cost: `scripts/bench-skeleton.ts` (1,225 particles, 20 bones, 13 proxies, 20 skinned pins, 2 steps a
  frame): wall time within ±1.5% of the sheet alone, GPU 0.1 to 0.2 ms a step more (M4 Max, other jobs
  running; SKELETON_COUPLING_DESIGN §10 D2-7).

### Loading a scene: `World.load` (L1 slice 1, 2026-12-04, STE-3346)

Additive: nothing existing changed; no solver call, WGSL, buffer or `src/avbd*/ref/` file. Source:
[`world3d.ts`](../src/scene/world3d.ts) (`loadWorld`), `World.load` in [`world.ts`](../src/lib/world.ts),
the root exports in [`index.ts`](../src/lib/index.ts), `main` at `9e7a924` plus the
`ste-3346-world-load` branch. The format is [SCENE_SPEC](SCENE_SPEC.md) (versions 1 to 3).

```ts
import { World } from 'three-avbd';
const scene = await World.load(text, { device, dt: 1 / 120, iterations: 10 }); // a SceneSpec3D or its JSON
for (let i = 0; i < 240; i++) scene.step();  // the spec's track clock, or world.step() without tracks
scene.bodies[3].position;                    // spec.bodies[3]; scene.joints[i] is spec.constraints[i]
scene.world.destroy();
```

- **What it is:** `createSceneWorld` made public. The World's capacities (`maxBodies`, `maxParticles`,
  `maxTargets`), `gravity` and `particleContactDistance` come from the spec; every other World
  option (device or renderer, `dt`, `iterations`, `joints` tuning such as `initialPenalty` and
  `limitFloor`, collision settings) passes through unchanged, with `headroom` for body slots beyond the
  spec's. It returns a `SceneWorld`: `world`, `spec`, `bodies`, `particleSets`, `particle(i)`,
  `targets`, `groups`, `joints`, `distances`, `attachments`, `steps`, `step()`, `snapshot()`.
- **What loads:** box, sphere, capsule and hull bodies; hard ball and fixed joints (with fracture,
  yield and bend); hinges with limits and a velocity motor; springs with a stiffness; particles and
  particle sets; targets, groups, tracks and drives; distance elements with a particle end;
  attachments, pins and skins.
- **Refused before any World is made**, each naming the entry or option: a spec this build does
  not read (version other than 1 to 3, unparseable JSON, a non-finite number, an index out of range:
  `validateSceneSpec`), a 2D spec, a World option the spec sets, a `headroom` that is not a count,
  and the first entry a World cannot hold (`worldUnsupported`: SDF, materials, spawns, sails, hulls
  with capsules, `ignoreCollision`, constraints on the world, hard springs, soft joints, `restStart`,
  other angular stiffnesses, distance elements on a target or between rigid bodies, attachments
  between particles). A load that fails after the World is made destroys it.
- **A spec is not a checkpoint.** It holds authored content and no solver state, so a loaded World
  steps as the same World built by hand. To continue a saved run, `World.load` the spec with the same
  options (they are part of the snapshot's fingerprint), then `restore` the snapshot. The
  call order is fixed, so the fingerprint repeats (tested in slice 2: see "Describing a World").
- **Tests:** `tests/world-load.test.ts` (each refusal, with no World made; a failure part way destroys
  the World; a spec and its JSON load the same handles; the root exports; `joints.initialPenalty`
  passed through places a loaded spec's ball and fixed joints with it).
  `tests-gpu/world-load.gpu.test.ts`: a 10-body, 5-particle scene (contacts, ball, fixed, hinge,
  spring, distance elements, an attachment) loaded from JSON equals the same World written call by
  call, bit for bit, after 240 steps on Dawn (M4 Max).
- **Next (slice 2):** `world.describe()`, the World back to a spec (below).

### Describing a World: `world.describe()` (L1 slice 2, 2026-12-04, STE-3346)

Additive: no solver call, WGSL, buffer or `src/avbd*/ref/` file changed. Joints, distance constraints and
attachments gain an internal creation ordinal (`made`). Source: [`describe.ts`](../src/lib/describe.ts) (new),
`World.describe` / `World.DescribeError` in [`world.ts`](../src/lib/world.ts),
[`examples/world-recovery.ts`](../examples/world-recovery.ts) (new), `main` at `77db769` plus the
`ste-3346-world-describe` branch.

```ts
const spec = world.describe({ name: 'level 3' });     // a SceneSpec3D: World.load's input
const again = await World.load(spec, { device, dt }); // starts afresh where the World last read
```

- **What it writes:** bodies in slot order (box, sphere, capsule, hull: mass and principal moments
  stated, from `massProperties` or density; fixed bodies mass 0), joints, springs and hinges, particle
  sets (by region), distance constraints and attachments (one element per pair or particle: pins,
  skins, targets, bodies and world points), targets (record order; a group as its run; named
  `target i`, since a World has no names) and drives with their offsets, `gravity` and
  `particleContactDistance`. Constraints and elements are in the order they were made. Positions and
  velocities are as of the last readback (or as last set); a body's rotation is scaled to unit length
  as the World stores one. A joint that broke or was removed is left out. The version is the lowest
  that holds it, and `particleSets` is written only when the loader's default grouping would differ.
- **describe → `World.load` → describe gives the same document** (CPU: a World of every describable
  kind made in an interleaved order; GPU: a stepped World read back).
- **What it refuses**, listing every thing found in one `World.DescribeError` (`gaps`: `{ at, why }`
  each; the message groups them by why, five named and the rest counted), never leaving one out:
  gravity not along z (the World's default, −y, is refused: a spec's gravity is along z; since STE-3733 a
  version 4 vector instead), SDF
  collisions, body pools, world joints, bending and aero elements, self-colliding sets (since STE-3733's last slice,
  only self-colliding sets of these; since STE-3737, none of these); empty slots
  before a live body and disabled bodies (a spec numbers bodies from 0 with no gap), static meshes and
  heightfields (since STE-3733's third PR, only those added without an `asset` id), compounds (since its fourth
  PR, none), collision groups, sensors, gravity scales, damping, `allowSleep` false,
  standing forces, impulses not yet applied, `moveTo`; `breakTorque`, `yieldTorque`, swing-twist limits,
  position motors, a fixed joint that has yielded; distance constraints that are disabled, have a strain
  limit or damping, or have no particle end. The ranked list for a spec version 4 is in
  [FINDINGS](FINDINGS.md) (2026-12-04, STE-3346). (Since STE-3733 slice 1, collision groups, gravity
  scales, damping, `allowSleep` false, `breakTorque`, `yieldTorque`, swing-twist limits and position motors
  are written as version 4 instead: see "Scene spec version 4".)
- **Not described, by design:** World options (solver settings, `joints` tuning, `ccd`, sleep, storage)
  and observers (contact reporting, listeners). They are not part of a spec (decision of 2026-12-02); load
  with the same options.
- **Checkpoints:** a spec is authored content, not a checkpoint. To continue a saved run exactly,
  `World.load` the spec the World was loaded from **with the same options**, then `restore` the
  snapshot. `ccd` is one of those options: describe does not refuse a World with it on, and `restore`
  already refuses a CCD mismatch (`saved with ccd on and this World has it off`). Tested on Dawn with
  `joints.initialPenalty` and `ccd: true`: the restored World and the original step bit for bit alike for
  60 steps.
- **Recovery from `world.error`:** `describe` works after a GPU error (it reads the host side; only a
  destroyed World refuses). [`examples/world-recovery.ts`](../examples/world-recovery.ts) `rebuild(lost,
  options, checkpoint?)` loads the checkpoint and restores, or loads `lost.describe()`. After a real
  device loss on Dawn, the World rebuilt from describe holds the last readback (positions and velocities
  exactly, rotations within 1.2e-7) and the one rebuilt from a checkpoint the saved state exactly
  (`tests-gpu/world-describe.gpu.test.ts`).

### Scene spec version 4 (STE-3733 slice 1, 2026-12-04)

Additive: no solver call, WGSL, buffer, default result or `src/avbd*/ref/` file changed, and no 2D spec code.
Source: [`spec.ts`](../src/scene/spec.ts) (`SCENE_SPEC_VERSION_WORLD`, `worldFeatures`, `hasWorldFeatures`,
`SwingTwistSpec`, the version 4 checks), [`world3d.ts`](../src/scene/world3d.ts) (the loader),
[`describe.ts`](../src/lib/describe.ts), `Joint.swingAxisGiven` (internal) in [`world.ts`](../src/lib/world.ts),
`referenceUnsupported` in [`reference3d.ts`](../src/scene/reference3d.ts) and the Rapier backend in
[`backend.ts`](../src/harness/backend.ts); branch `ste-3733-spec-v4` from `main` at `ea46e4c`. The format is
[SCENE_SPEC](SCENE_SPEC.md#version-4-world-body-and-joint-options-2026-12-04-ste-3733-slice-1).

```
World options                      spec version 4 field                World.load / describe
WorldOptions.gravity off z      -> gravity [x, y, z]                 both (the number when [0, 0, g])
BodyOptions.group, collidesWith -> bodies[].group, collidesWith     both (u32 words: describe writes x >>> 0)
BodyOptions.gravityScale        -> bodies[].gravityScale             both
BodyOptions.damping             -> bodies[].damping                  both
Body.allowSleep = false         -> bodies[].allowSleep: false        both (set after the body is added)
JointOptions.breakTorque        -> fractureTorque (joint, hinge)     both
JointOptions.yieldTorque        -> yieldTorque (fixed joint)         both
breakForce + breakOnPull beside
  a torque (fixed joint)         -> fracture + fractureLinear       both (the pull in N; STE-3338, 2026-12-04)
JointOptions.swingTwist         -> swingTwist (ball joint), rest     both (swingAxisA as given)
HingePositionMotor              -> hinge motor { type: 'position' }  both (refused past ±π by describe)
```

- **Load and describe:** `World.load` passes each field to the World option of the same meaning; `describe`
  writes each only when it is not the default, so a World without them describes at the version it did.
  `World.load` refuses a version this build does not read by name (`version 5 (this build reads 1, 2, 3 and
  4)`). The reference, `avbd-gpu-3d` and Rapier backends refuse version 4 features, naming them.
- **Round trips, exactly:** describe writes axes and rests settled under the World's division by their
  length (a value alternating between two bit patterns is written as the lesser), and a swing-twist joint's
  swing axis as it was given (`Joint.swingAxisGiven`, internal; absent when none was), since
  `swingTwist.swingAxisA` is the frame's y read back and moves by a bit on every pass. A hinge with a position
  motor that has turned past ±π is a gap: a loaded hinge starts within a half turn of its angle-0 pose.
- **Tests:** `tests/scene-spec-v4.test.ts` (version rules; every registered scene and the version 3 example
  keep their version, bytes and hash; JSON and hash; validation of each field; the backends' refusals).
  `tests/world-describe-v4.test.ts` (fake device: each field described only off its default; describe →
  load → describe the same document with oblique axes; a loaded version 4 World writes the same device
  records in the same order as the World by hand over 3 steps; the turned hinge refused).
  `tests-gpu/world-load-v4.gpu.test.ts`: an 11-body scene with every field, loaded from JSON in a World with
  `sleep`, equals the same World written call by call bit for bit after 720 steps on Dawn (M4 Max); six
  bodies sleep and the capsule with `allowSleep: false` does not.
- **Gravity (STE-3733, second PR, 2026-12-04):** `gravity` is a number along `up` (`'z'`) or, in version 4,
  a vector in world axes; describe writes the number whenever gravity is `[0, 0, g]`, so z-up documents keep
  their version and hash, and the vector otherwise (the default World's `[0, -9.81, 0]` now describes). The
  reference, `avbd-gpu-3d` and Rapier take a vector along z as its number and refuse one off z with its value.
  Tests: `tests/scene-spec-gravity.test.ts` (spec rules, those loaders, five gravities round-tripped on the fake
  device), `tests-gpu/world-gravity.gpu.test.ts` (a y-up World with the default gravity, written by hand,
  describes, loads from JSON and describes to the same document, and steps bit for bit as by hand for 240
  steps on Dawn, M4 Max). Branch `ste-3733-spec-gravity` from `main` at `c36203d`.
- **Meshes and heightfields by asset (STE-3733, third PR, 2026-12-04):** branch `ste-3733-spec-assets` from
  `main` at `61aac12`. Additive: no solver call, WGSL, buffer or default result changed; a World that never
  passes `asset` does no new work. New: [`asset-hash.ts`](../src/scene/asset-hash.ts) (`sceneAssetHash`, a
  synchronous SHA-256 over the documented layout), `SceneAssets` / `SceneAssetError` / `resolveSceneAssets` /
  `sceneAssetProblems` in [`world3d.ts`](../src/scene/world3d.ts), `mesh` / `heightfield` bodies in
  [`spec.ts`](../src/scene/spec.ts), `geometrySpec` in [`describe.ts`](../src/lib/describe.ts), the `asset`
  option and `Body.asset` in [`world.ts`](../src/lib/world.ts), [`static-mesh.ts`](../src/lib/static-mesh.ts)
  (`StaticMeshInfo.options`, the cook options as given) and [`heightfield.ts`](../src/lib/heightfield.ts).
  Root exports: `sceneAssetHash`, `SceneAssetError`, types `SceneAsset`, `MeshAsset`, `HeightfieldAsset`,
  `SceneAssets`, `SceneAssetProblem`, `MeshSpec`, `HeightfieldSpec`. Format, hash layout and rules:
  [SCENE_SPEC](SCENE_SPEC.md#meshes-and-heightfields-by-asset-2026-12-04-ste-3733-slice-3).

  ```
  World.addStaticMesh(geometry, { asset, doubleSided?, edgeAngle?, weld?, position, rotation, ... })
    <-> bodies[i] { shape: 'mesh', position/rotation (the geometry's own frame), mesh: { asset, hash, cook options } }
  World.addHeightfield({ asset, heights, rows, columns, size, holes?, precision?, position, rotation, ... })
    <-> bodies[i] { shape: 'heightfield', heightfield: { asset, hash, rows, columns, size, precision } }
  World.load(spec, { assets })      assets: Record | Map | (id) => asset | Promise<asset>
    resolve every id -> check type, grid, sceneAssetHash -> one SceneAssetError listing every problem
    (nothing made) -> World.create -> addStaticMesh / addHeightfield with the asset id
  world.describe()                  Body.asset { id, hash } (hashed when added) -> { asset, hash };
                                    no asset id -> a gap
  ```

  - **A kinematic mesh** (moved since WC-11) is written at its pose as of the last readback; its velocity is
    not authored content and is written 0 (the validator refuses a nonzero one).
  - **Frame pose, exactly:** a spec's mesh or heightfield pose is its own frame's (what `addStaticMesh` takes),
    and describe chooses it per axis so the loader's sum gives the body's position to the bit; where none does,
    describe → load → describe still repeats (the body then within an ulp).
  - **Tests:** `tests/scene-spec-assets.test.ts` (SHA-256 vectors and node:crypto to 300 bytes and 1 MB; the
    committed `sceneAssetHash` vectors and the layout built with Buffer; spec validation; the reference,
    `avbd-gpu-3d` and Rapier refusals; describe → load → describe with an offset, turned mesh and heightfield
    through a record, a Map and a resolver; every asset problem in one error with no buffer made; a resolver
    called once per id; the no-asset gap; a kinematic mesh; 200 random poses). `tests-gpu/world-load-assets.gpu.test.ts`:
    a spec written by hand naming a terrain mesh and a heightfield by hash, loaded from JSON, equals the same
    World written call by call bit for bit after 480 steps on Dawn (M4 Max), with spheres and boxes at rest on
    both, and describes after stepping to the spec's assets and frames.
- **Compounds (STE-3733, fourth PR, 2026-12-04):** branch `ste-3733-spec-compounds` from `main` at `749b37a`.
  Additive: no solver call, WGSL, buffer or default result changed. New: `compound` bodies, `CompoundSpec` and
  `CompoundPartSpec` (root type exports) in [`spec.ts`](../src/scene/spec.ts); the loader's compound branch in [`world3d.ts`](../src/scene/world3d.ts); `compoundPose` and `hullOf` in
  [`describe.ts`](../src/lib/describe.ts); `compoundGiven` / `CompoundGiven` and `compoundFrame` in
  [`compound.ts`](../src/lib/compound.ts), recorded by `addCompound` on `Body.compound.given` (internal).
  Format: [SCENE_SPEC](SCENE_SPEC.md#compounds-2026-12-04-ste-3733-slice-4).

  ```
  World.addCompound({ parts, position, rotation, density?, friction?, massProperties?, ... })
    -> Body.compound.given (internal): the parts (density and friction resolved; a hull part's hull, built
       from points if given points), the pose as given, the centre of mass and principal turn, the body as added
  world.describe() -> bodies[i] { shape: 'compound', position/rotation (the parts' frame), mass/inertia,
                                  compound: { parts: [{ shape, position, rotation, density, friction, size | radius |
                                  radius + halfLength | hull (index into hulls, with its centre and rotation) }] } }
  World.load -> addCompound({ parts as written, pose, massProperties: { mass, inertia } or fixed, ... })
  ```

  - **Exactly:** a compound that has not moved since it was added describes by the pose it was given, so the
    loaded one composes and places identically; one that has moved describes by its parts' frame there and loads
    within an ulp. Stated mass properties load the same body as composition from densities (bit for bit on Dawn).
  - **Tests:** `tests/scene-spec-compounds.test.ts` (validation of each part field; the reference, `avbd-gpu-3d`
    and Rapier refusals; capsules meeting hulls as parts refused before any World; primitive compounds with
    per-part density and friction, version 4 options, fixed and stated mass round-tripped to the bit; hull parts
    from points and a shared prebuilt hull beside a native hull body; 50 moved poses).
    `tests-gpu/world-load-compounds.gpu.test.ts`: two Worlds built by hand (hull parts with a native hull body;
    capsule, sphere and box parts with a hinge), described and loaded from JSON, step bit for bit as the
    originals for 480 steps on Dawn (M4 Max). `tests/world-describe.test.ts`: a compound is no longer a gap (9).
- **Sensors, world joints and cloth elements (STE-3733, last slice, 2026-12-04):** branch `ste-3733-spec-v4-cloth`
  from `main` at `ea61d28`. Additive: no solver call, WGSL, buffer or default result changed; no 2D spec code. New:
  `bodies[].sensor`, `worldAnchorPolicy`, a distance element's `strainLimit` and `damping`, `BendingElementSpec`,
  `AeroElementSpec`, `WindSpec` and `TwoEndedElementSpec` / `twoEnded` (the elements with `blocks`; root type exports)
  in [`spec.ts`](../src/scene/spec.ts); world joints, sensors, runs of bending and aero elements and the wind in the
  loader ([`world3d.ts`](../src/scene/world3d.ts); `SceneWorld.joints` holds a `WorldJoint` for a world joint, and
  `SceneWorld.bends` / `aeros` are new); describe writes them ([`describe.ts`](../src/lib/describe.ts), with
  `QuadraticBending.weights` to decide whether bending weights must be written). Public: `BendingOptions.weights`
  (opt-in; absent, `addBending` computes the weights exactly as before) and `BendingElements.K` / `.c` documented
  as readable. Format and the list of what describe still refuses, with why:
  [SCENE_SPEC](SCENE_SPEC.md#sensors-world-joints-and-cloth-elements-2026-12-04-ste-3733s-last-slice).

  ```
  BodyOptions.sensor                -> bodies[].sensor: true                       both
  World.addWorldJoint (legacy)      -> constraints[] { type: 'joint', a: null, ... } both (version 1: every loader reads it)
  WorldJointOptions.policy          -> worldAnchorPolicy: 'inertial-hard'           both
  DistanceOptions.strainLimit, damping -> distance element strainLimit, damping    both (rest as written, never re-measured)
  World.addBending                  -> elements[] { type: 'bending', particles, stiffness, damping?, weights? }
                                       (weights: a handle's, unless the positions give them to the bit)
  World.addAero                     -> elements[] { type: 'aero', particles, drag? }
  World.wind                        -> wind { velocity, gust, pressure, up? }       both (only with aero elements)
  World.load: one addBending / addAero call per run of consecutive elements on one set with equal parameters
  ```

  - **Why runs:** `appendBends` and `appendAeros` raise the colour cap to their own call's largest degree + 1 + 3,
    so elements loaded one per call coloured differently from the cloth's one call and the flag diverged on its
    first step (measured on Dawn before the fix); runs load bit for bit.
  - **Still refused** (`World.DescribeError`): self-colliding sets (no public per-set API; written since STE-3737,
    see below), and the rest listed in SCENE_SPEC. The gust phase (the World's step count) restarts at a load.
  - **Tests:** `tests/scene-spec-world-elements.test.ts`; `tests-gpu/world-load-elements.gpu.test.ts` (a sensor,
    a legacy and an 'inertial-hard' world joint, and a flag with every element kind in gusty wind: 240 steps bit
    for bit against the World built by hand on Dawn, M4 Max; mid-run, the weights are written and describe → load →
    describe repeats). `tests/world-describe.test.ts`: world joints and strain limits are no longer gaps; a
    self-colliding set is (8). `tests/scene-spec-v2.test.ts`: `bending` and `aero` in a version 2 document now
    need version 4 (they were "not supported yet").

#### Self-collision in scene spec version 4 (STE-3737, 2026-12-04)

Source: `ParticleSetSpec`, `worldFeatures` and `checkSelfCollision` in [`spec.ts`](../src/scene/spec.ts), the loader
in [`world3d.ts`](../src/scene/world3d.ts), [`describe.ts`](../src/lib/describe.ts), and `World.setSelfCollision`,
`excludeWhileHeld`, `isSelfColliding` (public now) in [`world.ts`](../src/lib/world.ts); branch
`ste-3737-self-collision` from `main` at `fabd74a`. No solver call, WGSL, buffer or default result changed.

```text
World.setSelfCollision(set, true) -> particleSets[i].selfCollision: true
World.excludeWhileHeld(set, d, list) -> particleSets[i].excludeWhileHeld: [element, a, b][]
  element: the element describe writes for record k of d; a, b: particle indices in set i
World.load: after the elements, setSelfCollision, then one excludeWhileHeld per element (record 0 of it)
```

- **Data flow:** the World keeps each `excludeWhileHeld` list (before, it dropped them once placed), with its set
  and constraint, and drops it with either; `describeParts` hands the self-colliding sets and the lists to describe.
  `particleSets` is written whenever a set carries either field. The describe gap for self-colliding sets is gone.
- **Bit for bit:** each distance element loads as its own one-record constraint, and the no-collide list is sorted
  at upload, so the loaded pairs are the same list: `tests-gpu/world-load-self-collision.gpu.test.ts` steps a
  folding sheet and a crosswise one (`bend` 0 and 20, 3×3 and 20×20) 120 steps at 120 Hz bit for bit on Dawn
  (M4 Max), and without either field the 20×20 `bend` 0 document steps differently.
- **Tests:** also `tests/self-collision-spec.test.ts`; `tests/world-describe.test.ts`: a self-colliding set is no
  longer a gap (7).

### Save and restore (L2 slice 1, 2026-12-04, STE-3347)

Source: [`snapshot.ts`](../src/lib/snapshot.ts) (new), `World.save` / `World.restore` in
[`world.ts`](../src/lib/world.ts), `GpuSolver3D.snapshotBuffers` / `snapshotState` / `readSnapshotBuffers` /
`prepareSave` / `prepareRestore` / `restoreBuffers` in [`solver.ts`](../src/avbd3d/gpu/solver.ts),
`SleepStage3D.restoreTo` in [`sleeping.ts`](../src/avbd3d/gpu/sleeping.ts); branch `ste-3347-world-save`
from `main` at `bff294c`, merged with `6a24c43`. Additive: no WGSL, bind group, buffer usage or default
result changed. Slice 1 covers rigid bodies, joints and sleep; particles and cloth, then static
geometry and compounds, are the next slices.

```ts
const snapshot = await world.save();              // after the steps submitted so far; about a frame
const bytes = World.encodeSnapshot(snapshot);     // one Uint8Array: a file, a Blob, IndexedDB
// later, or elsewhere on the same device and build:
const again = await buildMyWorld(device);         // the same options, bodies, joints and commands, in order
await again.restore(World.decodeSnapshot(bytes)); // continues where `world` was at the save
```

**Read ordering** (STE-3333, 2027-01-01). A save or restore waits for in-flight reads.
A `world.read()` requested during either operation waits for it to finish. The save
captures unread events before that read drains them. After a successful restore the
read observes the restored step, queue and body identities.

**Why restore into a rebuilt World, not `World.load(device, snapshot)`:** what a World is built from is
partly not data (Three.js geometry, skeleton bindings, listeners, handles the app holds), and the
scene description that would make it data is L1 (scene spec, STE-3346). So a snapshot holds the
*state* (every buffer a step carries to the next, and the CPU state that steps and readbacks change),
and the app rebuilds the *structure* with its own build code. A structure fingerprint (the World's
options, every slot's body, every joint's definition and slot, world joints) is compared on the CPU
before anything is written; a World built differently throws `World.SnapshotError`. `World.load` can
come later as L1 build + restore. (Since STE-3346, 2026-12-04: `World.load(spec, options)` builds the
structure from a scene spec, in a fixed call order, so loading the same spec with the same options and
then `restore` continues a saved run, tested in its slice 2; see "Describing a World".)

**CCD must match** (2026-12-04, STE-3343 WC-13). Restore copies the saved solver params, `ccdMinSpeed`
among them. A snapshot saved with `ccd` on is therefore refused by a World that has it off, and the other
way round, with a `World.SnapshotError` naming both states. Set `world.ccd` as the saved World had it,
then restore. The speed itself comes from the snapshot, like every other param.

```mermaid
flowchart LR
  subgraph Save[world.save]
    Drain1[wait: readbacks, adaptation, sleep read] --> Flush1[flush queued commands; statics upload]
    Flush1 --> CPU1[CPU state: World clock, joints, sleep read, params, solver counters]
    Flush1 --> Copy[one copy submission + mapAsync: 19 solver buffers + sleep state + parked store]
  end
  CPU1 --> Snap[WorldSnapshot: format, version, JSON header + named Uint8Array sections]
  Copy --> Snap
  Snap -- structuredClone / postMessage --> Snap2[WorldSnapshot]
  Snap -- encodeSnapshot --> Bytes[AVBDSNAP, version, header JSON, 4-aligned sections] -- decodeSnapshot --> Snap2
  subgraph Restore[rebuilt.restore]
    Check[checkSnapshot: format, version, sizes, before any GPU call] --> Drain2[wait; flush the build]
    Drain2 --> Print[fingerprint and slot checks] --> Breaks[joints the save saw break let go]
    Breaks --> Prep[exact contact capacities, parked store, statics] --> Write[writeBuffer every section; CPU state]
  end
  Snap2 --> Check
```

- **State covered:** every storage buffer a step carries forward (bodies with pose, velocity, inertial
  state and flags; filters; aux; hulls; statics; joints with λ, penalties and plastic rest; joint
  info; colours and their adaptation; contact and manifold records of both parities with their
  warm-start λ and penalties; the manifold hash; pairs; adjacency; grid; counters; sleep state words
  and parked manifolds); the solver's step count, colour cap and votes, demand and storage flags,
  parity, free joint slots, sleep epochs and the exact contact, pair, manifold and parked capacities;
  the World's step count, time owed and dropped, `maxSubsteps`, `readbackEvery`, the last sleep read
  (`Body.sleeping`, `sleepStats`), the counters read (`contactStorage`), cold and frozen bodies,
  `addedAt`, every joint's readings (`force`, `bend`, hinge and swing-twist state) and motor, broken
  joints, world-joint anchors, and the solver parameters (gravity, dt, iterations, wind and the rest:
  restored, not compared). Left out, as each step writes them whole first: uniforms, scan sums, the
  sleep stage's dispatch arguments, the overflow guard's latch, staging and command buffers.
- **Determinism:** on the same device and build, a restored World's steps give what the saved
  World's would have, **bit for bit**, given the same awaits: the World's counters and sleep reads
  land asynchronously, and where one lands changes adaptation and sleep from then on (as between any
  two runs, [WORLD_DETERMINISM](WORLD_DETERMINISM.md)). `save` waits for the ones in flight; the tests
  drain after every step in both runs. The sections atomic appends fill (pairs, grid, adjacency,
  contacts, manifolds, manifold hash, parked store) differ in record order between any two runs, a
  restore or not, and the steps sort what they read (FINDINGS Stage 8o). Another device or build: not
  claimed (no `exact: false` mode yet).
- **Refused, by name** (save and restore throw): particles, cloth and targets (`maxParticles`,
  `maxTargets`), static meshes, heightfields and compounds, SDF collisions, contact reporting, native
  sensors, body pools, forces or impulses set, a `moveTo` in progress, and a save or restore already
  running (`step` throws meanwhile). Commands queued since the last step are flushed by `save`, as that
  step would. A queued wake or `allowSleep` change is saved since 2026-12-05 (STE-3759, below).
- **The sleep stage's queue** (2026-12-05, STE-3759, source `main` at `bfff8df` plus the
  `ste-3759-save-sleep-queue` branch; `tests-gpu/snapshot-sleep-queue.gpu.test.ts`): what the next step would
  apply, [slot, request bits] and a wake of every island, is in the header as `solver.sleep.requests` and
  `solver.sleep.wakeAll`, each left out when empty, so a snapshot with nothing queued is written as before and
  one saved before this change reads as an empty queue (save refused a non-empty one then). `restore` checks it
  (block slots, ascending and distinct, known non-zero bits, `wakeAll` true or absent: `World.SnapshotError`)
  and puts it in place of whatever the restoring World has queued. A `moveTo` arrival, a removal and `wake` in a
  sleeping World resume bit-identically over 100 steps. The format stays version 2, so a build before this change
  reads such a snapshot without complaint and drops the queue silently: its reader ignores header fields it does
  not name. Restored there, a box asleep on a removed shelf stays in the air (the test shows it).
  In a sleeping World the colour cap's adaptation (every 10 steps) waits for the sleep read issued with it
  (2026-12-05, same branch): the two readbacks raced, and the cap a restored World reached could differ from the
  saved World's run by run (docs/FINDINGS.md, same entry).
- **Not done (out of scope):** rollback networking, partial or delta snapshots, migration from another
  version (any other version throws), `World.load` without the build code, other devices.
- **Size and time** (`tools/snapshot-measure.ts`, M4 Max, other agents' jobs on the machine, 60 steps
  of 10-box columns with sleep): 10,000 bodies 28.9 MiB, save 8.5 ms, restore 15.9 ms (into a World
  built and flushed; its structure fingerprint 2.2 ms); 100,000 bodies 287 MiB, save 73 ms, restore
  172 ms (fingerprint 23 ms); `encodeSnapshot` 29 ms and `decodeSnapshot` 8 ms at 100,000. The parked
  store and the two contact buffers are 82% of it: sections are whole buffers at capacity (adaptive
  storage holds headroom), not compacted to what is in use.

#### Slice 2: format 2, particles, cloth and targets (2026-12-04, STE-3347)

Source: branch `ste-3347-snapshot-particles` from `main` at `3b31785`; `readSnapshotBuffers` and
`readRanges` in [`solver.ts`](../src/avbd3d/gpu/solver.ts), `TargetStage3D.restoreRecords` in
[`targets.ts`](../src/avbd3d/gpu/targets.ts), `targetsState` / `restoreTargets` /
`fingerprintParticles` in [`world.ts`](../src/lib/world.ts). Still no WGSL or bind-group change.
The slice 1 refusal list above is superseded by the one here.

- **Format version 2.** A section may hold only parts of its buffer: `ranges`, each a byte offset
  and length, 4-byte aligned, in order. Version 1 (every buffer whole, never shipped) is refused by
  number, like any other.
- **Trimmed sections.** `save` now reads the counters and the sleep state first (one more
  submission and map). It then reads the two contact buffers and the two manifold buffers only up to
  the larger of the current and previous counts, and the parked store's two halves only up to their
  manifold and contact counts. A step never reads past those counts. Restore writes the ranges into
  storage at the saved capacities, exactly as before.

  | bodies | slice 1 (whole buffers) | slice 2 (in-use extent) |
  |---|---|---|
  | 10,000 | 28.9 MiB | 9.7 MiB |
  | 100,000 | 287 MiB | 94.7 MiB (contacts 2 × 24.4, bodies 15.3, sleep state 6.1) |

  Measured with `tools/snapshot-measure.ts`, M4 Max.
- **Particles and cloth.** Particle records are body-buffer slots past the rigid bodies, including
  their compensated positions' low words. Distance (tethers included), bending, aero and attachment
  elements are joint-buffer records. So both were already in the snapshot. Newly kept: the particle
  readback (`ParticleSet.positions` and `velocities` read the restored region), and the wind (in the
  solver parameters).
- **Targets.** The target records and link buffers are saved, and so is the host's copy of the
  records (the next `writeTargets` moves each target on from it). For targets outside groups:
  - the pose set last and the pose last written;
  - which targets hold still at the next step, and which move in the current frame;
  - writes and placements queued since the last step.

  For groups: their poses, written poses, placement and frame flags.
- **Fingerprint.** It adds:
  - particle sets: region, radius, friction, masses, pins, self-collision;
  - every element's slots and settings, and whether it is on;
  - attachments and what they hold to;
  - target records and groups;
  - drives.
- **Resume test:** a 25 × 17 flag in a 8 m/s gusting wind, with aero, bending, damping, a 2% strain
  limit, tethers and compensated positions. It holds three pins: a world pin, a pin to a target
  swayed every step, and a soft hold to a target group member set every step. A sphere drops
  through it onto a box. Saved at 120 and run 600 more steps, it is bit-identical except the grid's
  append order (`tests-gpu/world-snapshot.gpu.test.ts`). With the host copy of the target records
  left unrestored, the same test fails (bodies, joints and refs differ).
- **Refused, by name:**
  - static meshes, heightfields and compounds (slice 3);
  - SDF collisions;
  - contact reporting, native sensors and body pools;
  - forces or impulses set;
  - a `moveTo` in progress;
  - a queued wake or `allowSleep` change.

#### Slice 3: static meshes, heightfields and compounds (2026-12-04, STE-3347)

Source: branch `ste-3347-snapshot-colliders`, stacked on slice 2 (`fa0b174`), merged with `main`
at `39786f1`; `readGeometry` and the `staging` capacity in [`solver.ts`](../src/avbd3d/gpu/solver.ts),
`geometryDigest` in [`world.ts`](../src/lib/world.ts). Still no WGSL or bind-group change, and the
format stays version 2 (a header field and one section fewer; version 2 has not shipped either).

- **Geometry by reference, not embedded.** The geometry buffer holds hull planes and vertices,
  static-mesh triangles and BVH nodes, heightfield samples and compound parts. Only the host writes
  it, when a body is added; no step does. A World rebuilt by the same code uploads the same bytes. So
  the snapshot keeps the geometry region's byte length and a 64-bit FNV-1a hash (`world.geometry`)
  instead of the bytes (the `hulls` section of slices 1 and 2 is gone). `restore` reads the rebuilt
  World's region back, hashes it and throws `World.SnapshotError` ("its hulls, static meshes,
  heightfields or compounds differ") before writing anything. Embedding was the other choice: the
  test terrain's region is 9.5 KB, but a cooked static mesh's triangles and BVH reach megabytes, and
  every copy of the snapshot would carry them. The hash is over what the GPU holds, so a heightfield
  one sample different is caught even where the body records, and so the structure fingerprint,
  are the same.
- **Staging capacity.** Static-mesh, heightfield and compound contacts are staged before they join
  the manifolds, in a buffer adaptive storage grows. Its capacity is now in `capacities.staging` and
  restored exactly, like the contact capacities.
- **Resume test:** a 17 × 17 heightfield, a static 8 × 8 grid mesh beside it, 18 compounds (an L, a
  dumbbell, a chair) dropped onto the heightfield and 6 boxes onto the mesh, with sleep (26 bodies).
  Saved at 90 and run 600 more steps: bit-identical except the append-ordered sections. The
  snapshot is 186,796 bytes of sections; the geometry it refers to is 9,536 bytes. The same terrain
  with one interior height 0.01 m higher (same bounds, so the same body records and fingerprint) is
  refused by the geometry hash. The slice 1 pile now carries four hulls, which slices 1 and 2 saved
  as a section.
- **Refused, by name** (supersedes the slice 2 list):
  - SDF collisions;
  - contact reporting, native sensors and body pools;
  - forces or impulses set;
  - a `moveTo` in progress;
  - a queued wake or `allowSleep` change.

#### Slice 4: forces, `moveTo`, body pools, sensors and contact reporting (2026-12-04, STE-3347)

Source: branch `ste-3347-snapshot-refusals`, stacked on slice 3 (`24a1f39`); `World.save` /
`restore` / `fingerprint` in [`world.ts`](../src/lib/world.ts), `ContactWatch.snapshotBuffers` and
`parity` in [`contacts.ts`](../src/lib/contacts.ts), `RetiredBodies.entries` / `restoreEntries` in
[`identity.ts`](../src/lib/identity.ts). Still no WGSL, bind-group or buffer-usage change (the
contact watch's buffers already had `COPY_SRC`). The format stays version 2 (header fields added).

- **Forces and impulses.** Standing forces (`applyForce`, `applyTorque`) and impulses queued for the
  next step (`applyImpulse`, `applyAngularImpulse`) are host-side sums per body. They are saved by
  slot, in the order first set, and restore replaces the rebuilt World's with them.
- **`moveTo`.** Moves queued since the last step and moves sliding (steps left) are saved by slot,
  with their targets. The mover holds no state between steps.
- **Body pools.** A pool's slots, leases and vacant records are body slots, already in the snapshot.
  The fingerprint now adds each pool's capacity, slots, the order leases take vacant slots, its live
  leases and its template (hull, gravity scale, damping, sensor), and the World's free slots in the
  order adds take them. So a rebuilt World whose pools were leased or given back differently is
  refused, and the next lease after a restore takes the slot the saved World's would have.
- **Native sensors.** The sensor flag is in the body and aux records (already saved). The
  fingerprint adds whether the World has turned native sensors on (and each body's flag, as before).
- **Contact reporting.** Saved as four more sections: the watch (each slot's lifetime ID and
  reporting bit), both touching sets, the events not yet read, and, with sleep, the pairs held across
  sleep. Also saved: which set is the current one, the watch's size (`maxContactPairs` grows as sets
  overflow: restore makes the rebuilt World's watch that size), `contactSetOverflows`,
  `droppedContactEvents`, a planned growth, and whether contacts were live. Removed bodies whose end
  events may still come are kept by lifetime ID. A rebuilt World removed the same bodies, so it holds
  them too. Restore keeps those (refusing if one is missing) with their saved removal steps. Lifetime
  IDs must match their live slots in the saved watch. Since STE-3333 (2027-01-01), the optional
  `retiredSlots` field also checks removed handles against their original slots. Older version 2
  snapshots retain the ID-only check for removed bodies. The fingerprint includes each body's
  `reportContacts` and enabled `contactForceThreshold`, plus the template threshold even for
  vacant pools. Restoring a snapshot made before first use drops an inactive adaptive watch.
  Unread force samples occupy ordinary event records. The force targets are rebuilt from the
  matching bodies and their sensor flags. Per-step lists hold no state across steps.
  - **The events section is written in one form** (2026-12-06, STE-3772; `ContactWatch.canonicalEvents`, source
    `src/lib/contacts.ts`). The steps append events with an atomic counter, so two events of one step are stored in
    either order by thread timing, and records already read stay in the buffer. `World.save` puts the unread
    records in order (step, type, bodies) and zeroes the records past them, which nothing reads. No format or
    version change; older snapshots restore as before. Events of one step are given to listeners in a fixed order
    too since the same day (see [Contact events](#contact-events-02)).
  - **The pair sets are written in one form too** (2026-12-06, STE-3772; `ContactWatch.canonicalSets`): the
    `contactSets` section, and `contactHeld` (a sleeping World's slots beside each pair) and `contactPending`
    (`ccd`'s speculative pushes) with it. They are hash tables filled by compare-and-exchange every step, so two
    pairs with one home slot land in either order by thread timing: in a scene made to collide the three sections
    differed in 9 of 9 runs, with the same events and bodies. `World.save` builds each set again from its entries in
    order, by the passes' own probing, and zeroes the words beside empty slots, which nothing reads. A restored
    World finds every pair as the saver does. No format or version change. Source: `src/lib/contacts.ts`,
    `tests-gpu/contact-set-collisions.gpu.test.ts`, `tests/contact-sets-canonical.test.ts`; headless Dawn on an M4
    Max. Not covered: a pair stored twice in a sleeping World (a mesh pair's second manifold) keeps whatever stale
    slots lay beside its second entry, which can differ by timing (a reading of the source, not seen).
- **Resume test** (`tests-gpu/world-snapshot.gpu.test.ts`, twice: fixed storage with a body pool, and
  adaptive storage with sleep): a ground, a fixed sensor gate reporting contacts, a platform moved by
  `moveTo`, 8 boxes (half reporting) with a standing force on one, and, with the pool, 4 leases with
  one given back. Saved at step 61 (odd, so the watch's current set is the second) with an impulse
  and a `moveTo` queued; with the pool, a reporting box removed since the last readback. Then 300 more
  steps with more leases, a release, impulses, another `moveTo` and `clearForces`.
  - Results: every section bit-identical, append-ordered ones included. The contact events after
    the save are the same in both runs (16 with the pool, 21 with sleep, compared as sorted lists),
    including the sensor's and the removed box's end event.
  - Mutation checks: with the restored forces, the impulses, the queued move or the watch's buffers
    left out, the test fails; with the set parity left out, it fails on the saved parity.
  - Not covered: with a readback every step, the removal step kept with a removed body changes
    nothing observable, since the next read takes it either way.
- **Still refused, by name:**
  - SDF collisions. Saving them needs the SDF bridge's host-side pairs (current and prior), its
    per-pair warm-start buffers and its event buffers, and the fields by reference with a hash (as
    the geometry is). A bridge still preparing would have to be refused.
  - A queued wake or `allowSleep` change, including a removal in a sleeping World: step once first.
    The sleep stage's request list is not saved. (Saved since 2026-12-05, STE-3759: "The sleep stage's queue"
    above; the refusal is gone.)
    (2026-12-05, STE-3757, an existing limit found by `tests-gpu/arrival-blend.gpu.test.ts`: with sleep on, a
    `moveTo` arrival queues one too, since its patch wakes the platform's island. A World whose platform moves with
    `moveTo` every frame cannot save between steps; save after a step in which no slide ends.)
  - A contact watch replaced at the last step whose old events are still unread: step once more.
- **Time on a quiet GPU** (`tools/snapshot-measure.ts`, M4 Max, 2026-12-04, no other node test or
  bench job running; 10-box columns with sleep, after 60 steps):

  | bodies | snapshot | save | restore (fingerprint) | encode / decode |
  |---|---|---|---|---|
  | 10,000 | 9.6 MiB | 4.2 ms | 12.1 ms (1.5) | 0.7 / 0.6 ms |
  | 100,000 | 94.6 MiB | 36.9 ms | 118 ms (21.7) | 5.6 / 7.2 ms |

  Save is two GPU round trips (counters and sleep state, then the trimmed buffers), plus the geometry
  hash's read and, with contact reporting, the watch's. Restore is one round trip (the geometry read for its hash) plus the writes. These are
  medians of 5 saves and 3 restores. Earlier figures in this section were taken with other jobs
  running.

### Cloth: `addCloth` and `ClothMesh` (D3-1, 2026-12-03, STE-3653)

Additive and host-side: built from today's particles and distance constraints through the public
World methods, so no solver call, WGSL, buffer layout, descriptor row or `src/avbd*/ref/` file
changed, and a World that never calls `addCloth` is the World it was (fake-device fingerprints and
pinned hashes unedited). Source: [`cloth.ts`](../src/lib/cloth.ts),
[`cloth-topology.ts`](../src/lib/cloth-topology.ts), `ClothMesh` in [`mesh.ts`](../src/lib/mesh.ts);
design, and what later steps add: [CLOTH_DESIGN](CLOTH_DESIGN.md) §5 and §9 (D3-1 progress note at its end).

```ts
const world = await World.create({ renderer, maxBodies: 16, maxParticles: 4096, iterations: 20 });
const geometry = new THREE.PlaneGeometry(1.5, 1, 30, 20);               // any BufferGeometry, indexed or not
geometry.setAttribute('pin', new THREE.Float32BufferAttribute(pinWeights, 1)); // painted, one float a vertex
const cloth = world.addCloth(geometry, {
  matrix: new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(0, 2, 0),  // geometry to world
  density: 0.3,                       // kg/m²: a particle's mass is density × a third of its triangles' area
  stretch: 2e4, bend: 200,            // N/m per edge (or 'hard'), N/m cross spring over each interior edge (0: none)
  paint: { pin: 'pin' },              // 1 pins in place, 0 < w < 1 follows softly at w × followStiffness
})!;                                   // null when the particle region has no room
scene.add(new ClothMesh(world, cloth, { material }));                   // drawn from the GPU, no readback
cloth.repaint({ stiffness: newScales });                                // later: new stiffnesses, constraints ramp afresh
cloth.remove();                                                         // the set, its constraints and attachments
```

- `world.addCloth(geometry, options) → Cloth | null`. Everything is checked, and the masses and
  topology computed, before a particle slot is taken (null when the region has no run that long,
  with nothing made). Options (a name not in this list throws):
  `matrix` (Matrix4 or 16 numbers; default identity), `weld` (m, default `1e-5`; 0: equal positions
  only), `density` (kg/m², default 1) or `massPerVertex` (kg), `stretch` (N/m, ramped, default
  `2e4`; or `'hard'`), `strainLimit` (D3-2 follow-up, 2026-12-03, STE-3653: ε on every stretch
  edge, as [Strain limits](#strain-limits-d3-2-2026-12-03-ste-3653); default 0: none, the design's 2%
  default deferred, CLOTH_DESIGN "D3-2 follow-up"; validated as `addDistanceConstraints` validates
  it, before a slot is taken; with `stretch: 'hard'` it throws, since a hard edge already holds its
  length; every triangle edge takes it, so a grid's diagonals are limited too, which also bounds
  shear; bend springs never take it; `repaint` keeps it; with it absent or 0 a cloth World makes,
  writes and compiles what it did, `tests/cloth-strain-limit.test.ts`), `bend` (N/m of a cross spring between the two vertices opposite each
  interior edge, default 0: none), `bending` (N·m of quadratic bending on every hinge, default 0:
  none; D3-4, [Bending](#bending-d3-3-and-d3-4-2026-12-03-ste-3653)), `damping` (β in s of Rayleigh
  damping on every finite stretch edge, cross spring and bending element, default 0: none; a hard
  stretch edge takes none; D3-6, [Damping](#rayleigh-damping-d3-6-2026-12-04-ste-3653)), `aero` (`true` or
  `{ drag }`: aerodynamic triangles in the World's wind, default none; D3-5,
  [Aerodynamics](#aerodynamics-d3-5-2026-12-04-ste-3653)), `tethers` (`true` or `{ anchors, limit,
  rest, perParticle }`: one-sided long-range distances from the held particles, default none;
  2026-12-04, [Tethers](#tethers-2026-12-04-ste-3653)), `selfCollision` (true or
  false, default false; D3-7, [Self-collision](#self-collision-d3-7-2026-12-04-ste-3653)), `thickness`
  (particle radius in m, or `'auto'`: half the median edge length), `friction`, `paint`,
  `pins`, `followStiffness`, `skin`, `nonManifold` and `stiffnessLevels`.
- **Extraction** (host, once, f64): positions go through `matrix`; render vertices within `weld` of
  each other become one particle (cells of twice the tolerance, a vertex joining the lowest earlier
  one within it), so a UV seam shares a particle; triangles with a repeated particle or area below
  `1e-9` of their longest edge squared are dropped (`topology.droppedTriangles` lists them; a vertex
  only they use has no particle: `renderToParticle` is -1); unique edges, hinges (interior edges with
  two triangles) and bend pairs (a hinge's two opposite vertices) are numbered by first appearance.
  An edge of three or more triangles throws, naming it, unless `nonManifold: 'allow'` (one structural
  edge, no bend pair). Splitting non-manifold edges into new particles is not built (D9). The
  geometry's index is used whole; groups, draw range and morph targets are ignored.
- **Mass:** a particle's is `density × Σ(area of its triangles)/3` times its painted mass scale (the
  mean over its render vertices), so the total is `density × area`. `cloth.masses` is the f64;
  the set holds the f32 (`cloth.set.masses`), which sums to within rounding (about 6e-8 relative).
- **Painted attributes** (`paint.stiffness | pin | mass`: the name of a one-component geometry
  attribute, or one number per render vertex; checked with the vertex named): a particle takes the
  mean over its render vertices (the pin: the largest). `stiffness` (at least 0) scales stretch and
  bend, an element taking the mean of its two ends' (0 on both ends: no element). A DistanceConstraints
  has one stiffness, so each distinct value is a group (`cloth.groups`: kind, scale, elements);
  more than `stiffnessLevels` (16) distinct values are rounded to that many geometric levels. `pin`
  (0 to 1; `pins: [vertices]` is weight 1): 1 pins (`ParticleSet.pin`, or the skin's pin with
  `skin`); between, a soft follow of `weight × followStiffness` (default `stretch`, else 2e4), one
  `Attachment` per particle to its start position (or, with `skin`, a skinned attachment). `mass`
  (above 0) scales the mass.
- **Skeleton path:** `skin: { binding, mesh }` (a `SkinnedMesh` drawing this geometry) holds the
  pinned particles to the skin through the weld map: each is attached at its first render vertex's
  `skinIndex` and `skinWeight` (`binding.pin` / `binding.attach` with `{ mesh, vertices }`), so a
  garment authored as a skinned mesh needs no index bookkeeping. Pass the mesh's `matrixWorld` as
  `matrix` so the cloth starts on the bind pose.
- `Cloth`: `set` (the `ParticleSet`: a particle per welded group, in order of its first render
  vertex), `topology` (`renderToParticle`, `particleVertex`, `positions`, `triangles`, `edges`,
  `triangleEdges`, `hinges`, `bendPairs`, `triangleAreas`, `vertexArea`, counts), `groups` and
  `constraints`, `attachments`, `masses`, `totalMass`, `radius`, `alive`, `setEnabled`, `remove`
  and `repaint({ stiffness })`, which replaces the stretch and bend constraints (a finite
  constraint's stiffness is fixed once made, and there is no per-element rewrite through the public
  World), so they ramp up afresh; it is checked first, and leaves pins, masses and attachments.
- Rest lengths are the edges' and cross pairs' distances at build, in the set's f32 positions,
  worked out as `addDistanceConstraints` works out its default: the same constraints bit for bit
  as a hand-built sheet, without that default's copy of the set at each end of each pair (which
  made the first version of `addCloth` take 127 ms for 10k triangles instead of 9).
- **`ClothMesh(world, cloth, { material? })`:** a `THREE.Mesh` drawing the source geometry's own
  vertices, UVs, other attributes and triangles (less the dropped ones; UV seams are kept), each
  vertex placed in the vertex shader at its welded particle's slot in the body buffer: no readback,
  and a seam's two vertices follow one particle. The normal is the area-weighted normal of the
  particle's one-ring: up to 8 neighbours in fan order read at their slots (two `vec4` attributes,
  `clothRing0` and `clothRing1`, and `clothSlot`), the sum of `cross(x_i − x_p, x_{i+1} − x_p)`
  over consecutive pairs, normalised and turned to face the viewer (`faceDirection`; `side:
  DoubleSide`). Fans broken by a boundary or non-manifold edge are runs joined by the vertex itself;
  a fan too long for 8 entries keeps evenly spaced spokes (`mesh.droppedRingTriangles` counts the
  triangles beyond; a UV sphere's two 24-triangle poles, 34 in all, give a pole normal on its axis).
  Normals use the welded fan, so they are smooth across a UV seam. Leave the mesh at the identity
  transform (positions are world positions) and the cloth's geometry unchanged while it is drawn;
  a removed cloth draws nothing; a material already used by another mesh is copied.
  `geometry.dispose()` ends it as for `BodyMesh`. Needs a renderer and `maxParticles`.
  **Not viewed:** no browser exists on the development machine, so what is built and checked is the
  geometry, its attributes and the shader nodes (position and normal nodes set, two-sided), and the
  normals are checked on the CPU with the shader's own formula, not rendered.
- Measured on the M4 Max (2026-12-03; other agents' jobs were running, 4 node jobs at the start;
  [`cloth-add-cost-2026-12-03.json`](measurements/cloth-add-cost-2026-12-03.json), `scripts/cloth-add-cost.ts`,
  a plane, host JavaScript with a Dawn device behind the World, nothing stepped), median of 3 to 7
  runs, `addCloth` with stretch only / with cross springs (constraints made):

  | Triangles | Particles | Edges | `addCloth`, ms | V8 heap allocated, MB | Topology alone, ms | One-rings + draw geometry, ms | `repaint`, ms |
  |---|---|---|---|---|---|---|---|
  | 10,082 | 5,184 | 15,265 | 9.0 / 8.5 (15,265 / 30,246) | 15 / 26 | 3.8 / 1.3 | 4.4 / 1.4 | 4.6 / 5.5 |
  | 100,352 | 50,625 | 150,976 | 46 / 59 (150,976 / 301,056) | 111 / 175 | 15 / 16 | 13 / 13 | 23 / 43 |
  | 999,698 | 501,264 | 1,500,961 | 638 / 1,116 (1,500,961 / 2,999,094) | 959 / 1,632 | 344 / 197 | 128 / 134 | 252 / 449 |

  The array buffers and heap left alive by a 1M-triangle cloth were 730 to 780 MB (the World's
  constraint handles dominate); the figures carry the other jobs' load and the first row of each
  size its JIT warm-up. The cost is linear in triangles; nothing is quadratic.
- Limits: contact is per particle (vertex-only, as for any particle set); no strain limit (D3-2),
  quadratic bending (D3-4), damping (D3-6) or self-collision (D3-7) (strain limits, bending,
  aerodynamics, self-collision and damping have since been added: see their sections); a painted
  `pin` or `mass` cannot be repainted; a soft follow is one `Attachment` a particle; a painted
  stiffness over many distinct values is rounded to `stiffnessLevels`; no scene-spec form of a
  cloth (D3-8); `ClothMesh` has no thickness offset or tangents. Cloth wants more iterations than
  the World's default 10 (CLOTH_DESIGN §3.5: 20 for 1 m pieces); `addCloth` does not change them.

#### Tethers (2026-12-04, STE-3653)

```ts
const flag = world.addCloth(plane, { pins: [0, 16 * 25], strainLimit: 0.02, tethers: true })!;   // from the pins
const capes = world.addCloth(garments, { strainLimit: 0.02, tethers: { anchors: collars } })!;   // held by a binding made after it
for (const f of figures) f.binding.pin(capes.set, f.pinned, f.skin);
capes.tethers;   // DistanceConstraints: [anchor, particle] pairs, rest lengths, strainLimit
```

Opt-in, absent by default: a cloth World without it makes, writes, compiles and dispatches what it did
(`tests/cloth-tethers.test.ts`, the fake-device log of `tests/cloth-strain-limit.test.ts`' scenario).
Source: [`cloth-tethers.ts`](../src/lib/cloth-tethers.ts) (the generator, host side, plain arrays) and
`buildCloth` in [`cloth.ts`](../src/lib/cloth.ts); why and what it buys: [FINDINGS](FINDINGS.md)
"Cloth tethers" and "A pulled cloth overshoots its grip".

- `addCloth({ tethers })`: `true` is `{}`. Each particle that is not an anchor is tethered to its
  `perParticle` (default 1) nearest anchors along the mesh's edges (a multi-source shortest path; of
  anchors at equal distance the lower-numbered particle wins; a particle no anchor reaches gets none).
  A tether is one `World.addDistanceConstraints` pair at `TETHER_STIFFNESS` (1e-3 N/m: at most 1 mN
  for a tether a metre short of its rest) with a strain limit `limit`, so it acts only while the
  particle is more than (1 + `limit`) times its rest from the anchor. `cloth.tethers` is that
  `DistanceConstraints` (null without the option).
- `anchors`: render vertices (through the weld map); default the particles pinned with weight 1
  (`pins`, `paint.pin`). List them when the cloth is held by something made after it (`binding.pin`,
  `world.attach` to a target). No anchors throws, before a slot is taken.
- `limit`: ε, default the cloth's `strainLimit` if above 0, else 0.02. `rest`: `'geodesic'` (default:
  the shortest path along the edges at rest: exact along a grid's rows and columns, up to √2 times
  the cloth's own distance across the diagonal its triangles do not cut (the aero flag's: 1.41 at most,
  1.09 on average), and never shorter than the distance of any later shape the unstretched cloth can
  take) or `'straight'` (the distance at rest: exact on a cloth flat at rest, too short once a
  cloth curved at rest flattens, so it would pull an unstretched cape).
- Composes with `strainLimit`, `bending`, `damping`, `aero`, `selfCollision` and skins. `setEnabled`
  switches them with the rest; `repaint` keeps them. The strain-limit shader variant compiles for them
  if the cloth has no `strainLimit` of its own.
- **Limits:** a tether's anchor and particle do not collide with each other under `selfCollision` (every
  distance pair is on the no-collide list), so a self-colliding cloth folding back onto its anchors
  passes through them. Rest lengths and anchors are fixed at `addCloth` (a pin added later is not an
  anchor unless listed). They hold the distance from the anchors only: a limb striking the cloth
  stretches it locally while every tether is slack (FINDINGS: the running garment crowd).
- Cost (M4 Max only, FINDINGS "Cloth tethers"): one `DistanceConstraints` record (160 B) a tether, plus
  the solver's adjacency for it; the garment crowd's step time with one tether a particle is in FINDINGS.
- The generator, `clothTethers(particleCount, edges, positions, anchors, { rest, perParticle })` in
  `src/lib/cloth-tethers.ts`, works on plain arrays and is not in the public entry (only the
  `TetherRest` type is); the measurements use it for the cape crowd's hand-built sheets, passing its pairs
  and rests to `addDistanceConstraints` with `{ stiffness: TETHER_STIFFNESS, rest, strainLimit }` as
  `addCloth` does.

### Colliders from a mesh: `three-avbd/cook` (MI-1, 2026-12-06, STE-3770)

Source: `src/cook/`, `src/lib/cook.ts`, branch `ste-3770-cook-slice-1`, inspected 2026-12-06. The first slice of
[the mesh ingest design](MESH_INGEST_DESIGN.md): one convex collider per mesh. Compounds (`'parts'`),
decomposition, `'auto'`, a worker and reading glTF files are later slices and are not here. The main entry gained
no name; nothing in the solver or a shader changed. Measured errors are in FINDINGS (2026-12-06, STE-3770).

```mermaid
flowchart LR
  Mesh["Triangle mesh<br/>BufferGeometry or { positions, indices }"] --> Cook["cookCollider(mesh, { level })<br/>CPU, deterministic"]
  Cook --> Cooked["CookedCollider<br/>shape, frame, hulls, mass, report"]
  Cooked --> Add["addCollider(world, cooked, options)<br/>world.addBox / addSphere / addCapsule / addHull"]
  Cooked --> Pool["poolTemplate(cooked)<br/>BodyPool (box, sphere, hull)"]
  Cooked --> Preview["colliderPreview / colliderGeometry<br/>bodyMeshGeometry for BodyMesh"]
  Cooked --> Side["colliderSidecar → name.collider.json"]
  Side --> Read["readColliderSidecar(text, { source })"] --> Cooked
```

```ts
import { cookCollider, addCollider, colliderPreview } from 'three-avbd/cook';

const cooked = cookCollider(geometry, { level: 'hull' });   // once per model
console.log(cooked.report.volume.ratio, cooked.report.surface);
for (const p of spots) addCollider(world, cooked, { position: p, density: 500 });   // one GPU hull record for all
scene.add(colliderPreview(cooked, { style: 'wireframe' }));  // in the mesh's frame: parent it to the render mesh
```

- **`cookCollider(source: CookSource, options: CookOptions): CookedCollider`**. `source` is a
  `THREE.BufferGeometry` (anything with a `position` attribute and an optional index) or
  `{ positions, indices? }`. `CookOptions`: `level: 'box' | 'sphere' | 'capsule' | 'hull'` (required);
  `maxVertices` (hull, whole number 4 to 32, default 32); `fit: 'principal' | 'axes' | 'best'` (box and
  capsule: the mesh's principal axes, its own axes, or the smaller of the two; default `'principal'`, which is
  the mesh's own axes when its inertia tensor is already diagonal there); `mass: 'mesh' | 'collider'`
  (default `'mesh'`); `weldTolerance` (default 1e-6 of the bounding diagonal); `samples` (surface samples a
  side for the report, 16 to 65,536, default 1024); `seed` (default 1). The same mesh and options give the same
  collider and the same report, bit for bit, apart from `report.timeMs`.
  - Box: the tightest box along the frame's axes. Sphere: the smallest enclosing sphere (Welzl). Capsule: along
    the frame's axis of greatest extent, the smallest radius that encloses the mesh. Hull: `convexHull` of the
    mesh's vertices; over `maxVertices` it keeps a spread subset, which lies inside the full hull, so a
    simplified hull can leave mesh outside it (`report.simplified` says from how many to how many vertices and
    what share of the full hull's volume is kept; `report.surface.meshBeyondCollider` how far the mesh pokes out).
  - An open, non-manifold or inconsistently wound mesh has no volume: `mass` is null, the report says why
    (`report.mass.reason`, `report.mesh`), and the body takes the collider's mass. An open mesh's box and
    capsule use its hull's principal axes.
- **`CookedCollider`**: `level`; `shape` (`{ shape: 'box', size }`, `{ shape: 'sphere', radius }`,
  `{ shape: 'capsule', radius, halfLength }` or `{ shape: 'hull', hull }`); `frame` (`{ position, rotation }`,
  the body's frame in the mesh's frame; a capsule's axis is its local y); `parts` (the same collider as one
  `CompoundPart` in the mesh's frame); `hulls` (the `HullShape`s it uses: share the cooked object and every body
  shares one GPU record); `mass` (`SolidMass | null`: the mesh's volume, centre of mass and inertia tensor at
  unit density); `massProperties` (`{ volume, moments } | null`: what the body takes, per unit density, moments
  along the body's axes); `report`; `source` (`{ hash, vertices, triangles }`, `hash` is `sceneAssetHash` of the
  arrays); `options` (resolved).
- **`ColliderReport`**: `level`, `fit`, `parts`, `hullVertices`, `simplified`, `vertices` and `triangles`
  (`{ source, welded }`), `volume` (`{ mesh, collider, ratio }`), `surface` (`SurfaceReport`: `diagonal`,
  `samples`, `seed`, `meshToCollider` and `colliderToMesh` as `{ max, mean }` in metres, `meshBeyondCollider`,
  `colliderBeyondMesh`), `mass` (`source: 'mesh' | 'collider'`, `reason`, `centerOfMass: 'collider'`,
  `centerOfMassShift`, `mesh` and `collider` as `{ volume, moments }`, `massRatio`, `momentError`,
  `productsDropped`), `mesh` (topology: `closed`, `openEdges`, `nonManifoldEdges`, `inconsistentEdges`,
  `degenerateTriangles`, `flipped`), `notes` (plain sentences), `timeMs` (`{ cook, report }`).
- **Centre of mass (design decision 7, not solved here).** A body's centre of mass is its collider's centre.
  With `mass: 'mesh'` the body takes the mesh's volume and its moments about the mesh's own centre of mass read
  along the body's axes, but still sits at the collider's centre: `report.mass.centerOfMassShift` is the
  distance between the two and `productsDropped` the share of the tensor off those axes that is lost. Moving the
  body to the mesh's centre of mass needs a collider offset the single-shape bodies do not have (MI-6).
- **`addCollider(world, cooked, options?): Body | null`** calls the World's own `addBox`, `addSphere`,
  `addCapsule` or `addHull` with `massProperties` from the cook; `options` is `BodyOptions` without
  `massProperties`, and `position`/`rotation` are the mesh's pose (the body's pose is `bodyPose(cooked, pose)`).
  `colliderBody(cooked, options)` returns the same `{ shape, options }` without a World. The World's limits are
  its own: a capsule and a hull cannot be live in one World, so a scene cooks either capsules or hulls.
- **`poolTemplate(cooked, options?): BodyTemplate`** for `three-avbd/pool` (box, sphere and hull; a capsule
  throws, pools take none). **`bodySize(shape)`**, **`colliderMass(shape)`**, **`meshMassProperties(source)`**
  (topology and the signed-tetrahedron mass alone), **`COOK_LEVELS`**.
- **Preview and drawing** (import `three`): `colliderGeometry(cooked, { segments? })` and
  `colliderPreview(cooked, { style?: 'wireframe' | 'translucent', color?, opacity?, segments? })` return the
  collider in the mesh's frame (`THREE.LineSegments` or `THREE.Mesh`); `bodyMeshGeometry(cooked, geometry)`
  re-expresses a render geometry in the body's frame and unit size, for a `BodyMesh` over thousands of bodies.
- **Sidecar** (decision 6): `colliderSidecar(cooked, { name, file?, density?, friction? }): ColliderSidecar`,
  `sidecarToJSON(sidecar)`, `readColliderSidecar(textOrObject, { source? }): { sidecar, colliders }`,
  `sidecarName('chair.glb') === 'chair.collider.json'`, `SIDECAR_FORMAT` (`'three-avbd-collider'`),
  `SIDECAR_VERSION` (1), `COOKER_VERSION` (1), `ColliderSidecarError` (`reason`: `'format' | 'version' |
  'stale' | 'invalid'`). The document holds the scene spec's own records (`HullSpec`, `CompoundPartSpec`,
  checked by `validateSceneSpec`), the mesh's hash and counts, the resolved options and the report without its
  times, so the same cook writes the same bytes. With `source`, a sidecar cooked from a different mesh is
  refused as stale. `scripts/cook-collider.ts` writes them for meshes made in code; reading `.glb` files is a
  later slice.
- **Also changed**: `convexHull(points, maxVertices = 32)` takes the vertex budget (4 to 32) as an optional
  second argument; without it the result is what it was, bit for bit (`tests/cook-collider.test.ts`).
- **Limits**: one convex shape, so holes and hollows are filled; self-intersecting meshes are not detected
  (their volume counts overlaps twice); a mesh with equal principal moments has no preferred axes, so its
  principal fit is its own axes. `examples/cooked-props.html` shows all four levels on nine meshes; it has not
  been seen in a browser.

### Drawing: `BodyMesh`

- A `THREE.Mesh` that draws bodies straight from the solver's buffer (the existing
  `app3d/gpu-bodies3d.ts` technique): a storage attribute over the solver's GPUBuffer, and a TSL
  `positionNode` that places and rotates each instance. No copies, no readback.
- Options: `bodies?` (a shape, `'box'` by default, or a list, or a test; the mesh follows
  bodies as they come and go; since 2026-12-04 a compound is drawn as its parts of the mesh's shape, `parts?`
  choosing them for a list or test: [Compounds drawn and queried](#compounds-drawn-and-queried-wc-10-slice-3b-2026-12-04-ste-3343)), `geometry?` (default: a unit box, a sphere for `'sphere'`, or
  `CapsuleGeometry(0.5, 1)` for `'capsule'`, whose straight part `|y| ≤ 0.5` is stretched over the
  segment and whose caps are scaled by the diameter and moved to its ends, not scaled along y;
  2026-12-03, STE-3340, not viewed on the development machine),
  and `material` (any node material; one already drawing another `BodyMesh` is copied, since each
  mesh sets its own nodes on it). A colour per body: `bodyMesh.setColor(body, color)`.
- Several `BodyMesh`es can share one world, for different materials per group of bodies.
- `ParticleMesh(world, { set?, geometry?, material? })` (2026-12-03, D1-7): instanced, reading
  each particle's position and diameter from the body buffer at its slot in the particle region
  (one set's slots, or every slot in use); default geometry a sphere of diameter 1, scaled by the
  particle's. Needs a renderer and `maxParticles`; no readback. A cloth surface is `ClothMesh` (see
  [Cloth](#cloth-addcloth-and-clothmesh-d3-1-2026-12-03-ste-3653)).

### Drawing between steps (opt-in) — 2026-12-05, STE-3757

Source: the `ste-3757-interpolate` branch on `main` at `6631fce`
([`interpolate.ts`](../src/lib/interpolate.ts), [`mesh.ts`](../src/lib/mesh.ts) `BodyMesh`,
[`world.ts`](../src/lib/world.ts) `interpolate`, `alpha`, `update`, `rigid`). Measured on an M4 Max under headless Dawn
only; not viewed in a browser. Slice 2 (`moveTo` arrivals, the per-field teleport wording, the fall-asleep item): the
`ste-3757-arrival-blend` branch on `main` at `dde8f66`, `tests-gpu/arrival-blend.gpu.test.ts`.

For a World stepped below the display rate (a `dt` of 1/30 s drawn at 60 or 120 Hz), `BodyMesh` can draw each body
between where it was at the start of the last step and where it is now:

```ts
const world = await World.create({ renderer, maxBodies: 1000, dt: 1 / 30, interpolate: true });
scene.add(new BodyMesh(world));
// each frame:
world.update(frameSeconds); // runs the steps owed; world.alpha is the share of a step carried over
renderer.render(scene, camera); // BodyMesh draws each body at alpha between its last two poses
```

- **`world.alpha`**, 0 to 1: the time the last `update` carried over, divided by `dt`. It is 1 after `world.step()`,
  and 1 when `update` ran `maxSubsteps` steps and dropped the rest. It is there with or without the option; only
  `BodyMesh` with the option reads it.
- **The blend:** position `prev · (1 − α) + now · α`; rotation the normalized blend of the two quaternions, the far
  one flipped into the near one's hemisphere so it turns the short way. Normals turn with the blended rotation.
  Compound parts are placed from the blended pose, as whole bodies are.
- **Where the poses come from:** nothing new is kept. Every step's warm start writes each enabled body's pose into
  its record's `initialPos` and `initialRot` before it moves it, so between steps the record holds the last step's
  start and end. A teleport (`Body.set`) writes the step-start value of exactly the fields it sets, so those snap: a
  position-only `set` snaps the position and keeps blending the rotation across that step's turn (corrected
  2026-12-05: this said "writes both"; `tests-gpu/arrival-blend.gpu.test.ts`). A fixed body moved with `moveTo` is
  blended as what rides on it is: with the option its arrival keeps the step-start pose the step wrote (2026-12-05,
  slice 2; `tests-gpu/arrival-blend.gpu.test.ts`). A body that falls asleep has
  both the same from that step on (its last step's motion is not drawn). With the option, a body added between steps
  (or a reused slot) gets its own pose as its step-start pose; without it that is the origin, which only drawing
  reads. (All tested; the sleep copy in `tests-gpu/step-start-pose.gpu.test.ts`, 2026-12-05. See "The step-start
  pose" below for the whole contract.)
- **Held still:** a record flagged disabled or cold is drawn at its pose (α = 1). Cold covers a body re-enabled
  since its last step: `setEnabled(true)` does not reset the record, so its step-start pose is from before it was
  disabled (0.064 m from its pose in the test). The step's warm start clears the flags.
- **Cost:** no new buffer and no new binding; `BodyMesh` reads two more vec4s per vertex from the body binding it
  already has, and holds one float uniform. Nothing timed; no frame-rate figure.
- **Defaults:** without the option the solver, every record written and `BodyMesh`'s nodes are as before. With it
  the physics is the same bit for bit (`tests-gpu/interpolate.gpu.test.ts`: a pile stepped 90 times).
- **Saved scenes:** `interpolate` is not written by `describe()` and not held in a scene spec: like `renderer`, it is
  how a World draws, given to `World.create` or `World.load`. A snapshot (`World.save`) is not changed: it holds the
  body records byte for byte, step-start poses included, and the carried time. After `restore`, `alpha` is 1 until the
  next `update` (read, not tested).
- **Exports:** unchanged. `blendPose` and `blendPoseNode` are internal (`src/lib/interpolate.ts`).

**What this does not promise.**
- **No frame-rate or smoothness claim.** No cost figure either, and nothing measured on the M1 or GTX 1080 targets.
- **What is drawn is up to one step behind the physics:** up to 33 ms at 30 Hz (16.7 ms at 60 Hz), on top of the
  display's own frame.
- **Queries, picking, contact events and CPU-read poses are the steps' poses, not the drawn ones.** `body.position`
  and `body.rotation` are the end of the last step read back. A ray cast at what is on screen can miss a fast body by
  up to one step's motion.
- **Objects placed on the CPU from `body.position`** (including `SkeletonBinding`) are not interpolated: a prop
  attached on the CPU to a body drawn by `BodyMesh` trails it.
- **Fast turns:** a body turning more than about π in one step is drawn turning the short way. Between the two ends
  the normalized blend is off the even-rate turn by about the cube of the turn: 5e-4 rad at a quarter of a 0.5 rad
  turn, 4e-3 rad at 1 rad, 0.03 rad at 2 rad (exact at 0, 0.5 and 1).
- **The step a body falls asleep:** it is drawn at its end pose (the sleep pass copies it into the step-start pose),
  up to that step's motion early: 5.55e-5 m in `tests-gpu/arrival-blend.gpu.test.ts`, as bodies are slow by then.
  Stated in the option's doc comment too. (2026-12-05, slice 2: this replaced an item saying a `moveTo` platform is
  not blended, up to 33 mm at 1 m/s and 30 Hz from its riders; its arrival now keeps the step-start pose under the
  option, the lead's ruling of 2026-12-05.)
- **`positionPrecision: 'compensated'`** (which a World picks by default once it has bending or aero): the step-start
  pose holds the f32 part of the position only, and drawing with `interpolate` there is not promised.
- **No extrapolation** past the last step. Teleports, new bodies and re-enabled bodies snap; they are not drawn
  arriving.
- **Not interpolated:** `ParticleMesh`, `ClothMesh` and tets, and any user mesh that reads the body buffer itself.
- **Verification:** the shader is not run in the tests and there is no visual check. The blend's correctness rests
  on `blendPose`, its CPU twin, being the same as the node: the two are written side by side in
  `src/lib/interpolate.ts` with numbered steps (1) to (4), and a reader checks one against the other.
  `tests/interpolate.test.ts` checks `blendPose` (α 0 and 1: the end poses; α 0.5: the midpoint within one ulp and
  half the short turn within 1e-6 rad). `tests-gpu/interpolate.gpu.test.ts` checks the records, `alpha`, that the
  mesh's position and normal nodes reach the blend's nodes, and that the physics is unchanged.

### The step-start pose (record contract) — 2026-12-05, STE-3757

Source: the `ste-3757-interpolate` branch on `main` at `6631fce` ([`layout.ts`](../src/avbd3d/gpu/layout.ts)
`B_INITIAL_POS`, `B_INITIAL_ROT`; [`wgsl-solve.ts`](../src/avbd3d/gpu/wgsl-solve.ts) `warmStartBodies`;
[`sleeping.ts`](../src/avbd3d/gpu/sleeping.ts) `sleepDecide`; [`world.ts`](../src/lib/world.ts) `arrive`,
`removeBody`, `rigid`). Tested in [`tests-gpu/step-start-pose.gpu.test.ts`](../tests-gpu/step-start-pose.gpu.test.ts)
under headless Dawn on an M4 Max.

For hosts that draw from the body buffer in their own shaders (`GpuSolver3D` directly) as well as for `BodyMesh`.
`B_INITIAL_POS` (float offset 8) and `B_INITIAL_ROT` (12) are now exported from `three-avbd/advanced` with `B_POS`
and `B_ROT` (added deliberately; `three-avbd`'s own export list is unchanged). `B_INITIAL_POS` is xyz only: its w is
the lifecycle flags (dirty 1, disabled 2, cold 4).

**What a host gets after `step()` returns.** Each enabled slot holds at `B_INITIAL_POS`/`B_INITIAL_ROT` the pose it
had when that step began (written by the warm start before the step moves it; w set to 0), and at `B_POS`/`B_ROT`
the pose at its end, bit for bit. Tested over 600 steps with contacts, a weld, a sphere, a capsule, a compound and
sleep, apart from the two exceptions below. A fixed body moved by its velocity (`set({ velocity })`, a conveyor)
follows the same rule, with and without `interpolate` (tested in `tests-gpu/arrival-blend.gpu.test.ts`; corrected
2026-12-05: #323 stated this from reading `warmStartBodies` only, as if tested).

**Exceptions: after these the step-start pose equals the end pose for that body until its next step.**
- **A host write after a step.** `addBodies`, `rewriteBodies` and `seedFrom` write the `Rigid`'s `initialLin` and
  `initialAng` there (the origin and identity unless the host sets them); `patchBody` with a position or rotation
  writes each field it is given to pos, step-start and inertial alike (a position-only patch leaves the rotation's
  step start as it was), unless `writeStart` is false (below). Without `interpolate` World does this itself when a
  `moveTo` slide arrives (`World.arrive` patches the arrival pose after that step), so a body moved with `moveTo`
  every frame never has a step-start pose different from its pose; with `interpolate` the arrival passes
  `writeStart: false` (2026-12-05, slice 2). `Body.reset` copies the pose there too. All tested.
- **The step a body falls asleep.** The step's sleep pass (`sleepDecide`) copies the end pose there. Seen up to
  6.4e-5 m from the step's start in the test (logged, not a bound). While asleep the two stay equal (tested).

**Slots that are not stepped or not what they look like.**
- **Disabled (flag 2):** not written while disabled; it keeps what it held when last stepped or written (tested).
- **Re-enabled by World (`setEnabled(true)`, flag 4, cold):** the record is not reset, so until its next step the
  step-start pose is from before it was disabled (0.027 m from its pose in the test); after that step it is the pose
  before that step (tested).
- **A body World removes is not disabled.** Its slot is rewritten as a small fixed body parked at
  (1e5 + 2 · slot, 1e5, 1e5): flags 1 after the flush, 0 after a step; its step-start position is the origin until its
  next step, the park spot with `interpolate`; after a step, the park spot (tested). A pool's vacant records are
  disabled (read, not tested).
- **`positionPrecision: 'compensated'`:** `B_POS` is the f32 part of the position and the part below its ulp is in
  `B_INERTIAL_POS` xyz; the step-start pose holds the f32 part only, which is the previous step's `B_POS` bit for bit
  (tested at x = 10 km, where the missing part was up to 4.8e-4 m). `'displacement'` keeps that part within a step
  only, so between steps `B_POS` is the whole position (read).

**Not covered:** `Target.drive` (a driven body's step-start pose) and pool vacant records (read only). No solver
behaviour was changed for any of this.

**`patchBody(index, fields, body, fixed = false, marker = true, writeStart = true)`** (2026-12-05, STE-3757 slice 2;
[`solver.ts`](../src/avbd3d/gpu/solver.ts), [`world.ts`](../src/lib/world.ts) `arrive`;
[`tests-gpu/arrival-blend.gpu.test.ts`](../tests-gpu/arrival-blend.gpu.test.ts)). The default writes a patched
position or rotation as the step-start value too: a teleport, drawn snapped. Pass `false` for the end of a motion the
solver performed (a kinematic body landing on its target after sliding there): the step-start pose stays the one
the step's warm start wrote, so the body is drawn blended across that step, as World's `moveTo` arrival does under
`interpolate`. Pos and the inertial pose are written either way.
- **Physics unchanged either way.** No solver pass reads the step-start pose before the next step's warm start
  rewrites it: none of the passes before it (`applyTargets`, the joint, hinge and swing-twist warm starts,
  `prepareWorldAnchors`, the targets' motion pass) reads `initialPos` or `initialRot` (the joint warm starts take
  `pos` and `rot`); collision and sensors read only its flags word, which the patch does not touch (read). Tested: every record word but the step-start pose is the same bit for
  bit with and without `interpolate` over 600 steps of `moveTo` arrivals, in a scene with sleep, contacts and a weld
  and in one with `'compensated'` precision (a cloth with bending).
- **Signature:** three positional booleans now follow `body`; an options form is proposed as a follow-up, and the
  existing parameters are unchanged.
- **Options form (2026-12-05, STE-3757; `tests-gpu/patch-options.gpu.test.ts`).** The fourth argument may instead
  be `{ mass, freshContacts, writeStart }` (`PatchBodyOptions`): the positional `fixed`, `marker` and `writeStart`
  by name, with the same defaults (`mass` false, the others true). `mass`: the mass or fixedness changed, so mass and
  moments are written and radii and colour refreshed. `freshContacts`: the dirty lifecycle flag is set, so the next
  collision keeps no contact history for the body. `{}` and an undefined fourth argument are today's defaults; any
  other fourth argument that is neither an object nor a boolean (null, a number) throws a TypeError naming the
  method and writes nothing. The positional form is unchanged. Tested byte for byte against the positional form
  for all 8 flag combinations with the fields {position, rotation}, {velocity} and {}, after the patch and after a
  step. World's `moveTo` arrival uses it; the flush's patch and every other caller stay positional.

## Decisions made (historical)

1. **Up axis: decided, y-up.** The GPU solver now has an `up` parameter, `[0, 1, 0]` by
   default, and gravity pulls against it (it used to act on z only). A solver seeded from the
   reference solver takes z-up (`REF_UP`), because the reference stays a faithful z-up port and
   its scenes, the demos, benchmarks and parity tests are built that way. The library is y-up
   throughout; `World` takes `gravity` as a vector and sets `up` and the scalar from it.
2. **Shapes in v0.1.** Boxes and spheres, which the GPU solver already collides. Capsules and
   convex hulls come later.
3. **Contact events.** Out of v0.1 (joint breaks only); in 0.2, opt-in per body and filtered on
   the GPU (above).
4. **Raycasts and picking.** Out of v0.1; in 0.2, on the GPU (above).

## What moves where

- New `src/lib/`: `world.ts` (World, Body, Joint), `mesh.ts` (BodyMesh), `index.ts` and
  `advanced.ts`. These are facades over `avbd3d/gpu/solver.ts`; the solver itself doesn't move.
- `app3d/gpu-bodies3d.ts` uses the same zero-copy technique as `BodyMesh` (with the demo's own
  looks). Moving it onto `BodyMesh` is for later; for now the placement code is duplicated.
- The voxel city moved to its own repo, `three-voxel-destruction`, and runs on
  `three-avbd/advanced`. As the API's acceptance test it found one gap: the reference `Solver`,
  `Rigid` and `sphere` a `GpuSolver3D` is seeded from, now exported there. It stays below the
  `World` because it runs its own compute pass over the bodies.

## Tests and release

- GPU tests (headless Dawn, `tests-gpu/lib.gpu.test.ts`) that use only the public API: a box
  comes to rest on the ground, a joint that breaks on pull lets go and reports it while an
  unbreakable one holds, and removed bodies' slots are reused. (0.3: a rest holds a turn through
  tumbling, a plastic cantilever bends, stays bent and tears at its bend limit, a joint's forces
  read back, and a joint that takes the slot of one removed while a readback is in flight is not
  judged by the old joint's record.)
- `BodyMesh` needs a renderer, so it's checked in the browser: `examples/basic.html` runs in the
  dev server (pyramid, raining spheres removed as new ones come, a breakable chain).
- Particles, distance constraints and targets through `World` only
  (`tests-gpu/world-particles.gpu.test.ts`, 2026-12-03): a hanging chain's analytic extensions, a
  hard chain's lengths, rest on a box and μg sliding, a sheet on a circling target, `drive` against
  `moveTo`, a teleport, slot reuse, contact events, the raycast, and `examples/particle-sheet.ts`'s
  scene for 600 steps. `ParticleMesh` needs a renderer; the example page was not viewed in a
  browser when it was added (typecheck and build only).
- The flag-pole example's scene through `World` only (`tests-gpu/flag-pole.gpu.test.ts`,
  2026-12-03, D1-8): finite, attachments held, the flag out of the pole and the ground, and a thrown
  ball moving the pole through the flag and the flag through the pole (against a ball thrown wide).
  The paper-cases page runs on the CPU reference, not the library; its numbers are checked by
  `tests/paper-cases.test.ts`. Neither page was viewed in a browser when added.
- The two showcase pages' scenes through `World` only (STE-3691, 2026-12-03;
  `tests-gpu/showcase-scale.gpu.test.ts`, `tests-gpu/showcase-mass-ratio.gpu.test.ts`, with the
  slider and clamp arithmetic in `tests/showcase-scale.test.ts`): 1,000, 100,000 and 500,000
  boxes and spheres poured into an arena stay finite and inside it and a fired ball stirs the pile;
  64 towers of a heavy slab on 16 piers of light blocks hold at 10:1 to 10,000:1 within stated
  drifts and a pulled tower falls without disturbing the rest. `FINDINGS.md` (2026-12-03) has the
  numbers and the `maxBodies` finding. Neither page was viewed in a browser when added.
- Cape fit (STE-3655, 2026-12-12, based on `6704d14f`): `examples/cape-drape.ts` turns the
  mannequin's shoulder pivots (or reference rig dimensions) into a rest pattern before skin binding.
  Both crowds use ten weighted collar pins. The runway uses 21 pins and, on fitted models, five
  softly supported rows before the free drape. The garment crowd now uses a 1.5% strain limit
  for its shared cape and skirt cloth. Earlier measurements below describe the previous patterns.
- The cape crowd's scene through `World` only (STE-3655, D2-8, 2026-12-03;
  `tests-gpu/cape-crowd.gpu.test.ts`, with the layout, slider and pose purity in
  `tests/cape-crowd.test.ts`): 16 walking figures bound with `bindSkeleton` keep their skinned collar
  pins within 1e-5 m of the skin and their capes out of every proxy and in one piece, push the props
  and overflow nothing; a gait sweep with and without `particleContactDistance`; step time and counts
  at 1 to 256 figures (`CAPE_CROWD_SCALE=1` goes further). `FINDINGS.md` (2026-12-03, "Cape crowd")
  has the scale table. The page was not viewed in a browser when added.
- The garment crowd's scene through `World` only (STE-3653, D3-10, 2026-12-04, source: branch
  `ste-3653-garment-crowd` on `main` at `a294125`; `tests-gpu/garment-crowd.gpu.test.ts`, with the slider,
  sizing and skirt placement in `tests/garment-crowd.test.ts`): the cape crowd's figures in capes and skirts
  made with `addCloth` (bending, a 2% strain limit, compensated positions), all garments one cloth drawn by
  one `ClothMesh`; 16 walking figures hold 3% strain, pins within 1e-6 m and particles out of the proxies.
  The running gait and the step time at 256 and 640 figures miss their bounds ([CLOTH_DESIGN](CLOTH_DESIGN.md)
  "D3-10 progress note: garment crowd"). The cape crowd page is unchanged. Not viewed in a browser.
- The ragdoll pile's scene through `World` only (STE-3697, 2026-12-03;
  `tests-gpu/ragdoll-pile.gpu.test.ts`, with the layout, arm clearance and count slider in
  `tests/ragdoll-pile.test.ts`): 200 capsule ragdolls dropped down a staircase, settled for 30 s and
  swept by a kinematic arm stay finite, joined, inside the walls and within 30° of their limits, with
  no contact lost to overflow; "drop again" restacks them; the control's largest count (4,000) runs;
  step time and counts at 1 to 200 ragdolls (`RAGDOLL_PILE_SCALE=1` goes further). `FINDINGS.md`
  (2026-12-03, "Ragdoll pile") has the limit violations and the scale table. The page was not viewed
  in a browser when added.
- The terrain page's scene through `World` only (STE-3343 WC-8, 2026-12-04;
  `tests-gpu/terrain.gpu.test.ts`, with the count slider, lattice and generated ground in
  `tests/terrain.test.ts`): 4,000 spheres and capsules for 10 s and 64,000 for 3 s poured over a 513²
  heightfield, none lost (non-finite, under the ground or off it at any read), every overflowing step held,
  "pour again" restacks them; step time reported. `FINDINGS.md` (2026-12-04, "Heightfields: capsules") has
  the numbers. The page was not viewed in a browser when added.
- The compounds page's scene through `World` only (STE-3343 WC-10 slice 4, 2026-12-04;
  `tests-gpu/compounds-page.gpu.test.ts`, with the slider, lattice, furniture radii and generated ground in
  `tests/compounds-page.test.ts`): 2,000 compounds for 10 s and 10,000 for 3 s on a 257² heightfield, at most 1 in
  1,000 lost (a part's lowest point more than 0.2 m under the ground, non-finite or off it at any read), every
  overflowing step held, "pour again" restacks them; step time reported. `FINDINGS.md` (2026-12-04, "Compounds
  page") has the numbers. The page was not viewed in a browser when added.
- `pnpm build:lib` then `pnpm pack`: installed into a blank Vite project, it typechecks with
  full library checking on TypeScript 5.9 (with `@webgpu/types`) and 7, and builds. The first
  publish is `0.1.0`, with the README's section on using it.

### Collision capability preflight

`deviceCapabilities(device)` is a synchronous, allocation-free, frozen snapshot of
**negotiated GPUDevice limits**. `standardHullCollisions` means the standard
narrowphase can use native convex hull SAT (nine storage buffers per shader stage).
Adapter support alone is insufficient: request the limit when creating the device,
or pass `requiredLimits: await recommendedLimits()` to Three's renderer constructor.
World and its solver use the supplied device; neither requests nor upgrades it.

```ts
const world = await World.create({ device, maxBodies: 256, requireHulls: true });
const capabilities = world.capabilities;
// capabilities.backend === 'standard'; capabilities.hullCollisions === 'native'
```

`requireHulls: true` rejects unsupported standard hull collisions before World
allocates solver buffers or renderer storage attributes. A renderer must first be
initialized to discover its actual device, so renderer initialization may itself
allocate resources. Caller devices and renderer resources remain caller-owned.
Omitting the option (or using false) preserves legacy behavior: hulls collide as
principal-frame bounding boxes on eight-buffer devices. The first successful
`addHull` using that fallback warns once per World. Hull mass and visual geometry
remain hull-derived; the warning concerns collision geometry.

`world.capabilities` returns a new frozen snapshot of the **installed** backend.
Re-read after enabling/disabling SDF; retained snapshots never change. While SDF
setup is pending, it reports the previous installed backend (operations still obey
SDF preparation guards). Failed setup retains the previous backend. The creation
option checks initial standard support, and does not prohibit later backend switches.
`standardHullCollisions` remains a device capability across those switches;
`hullCollisions` describes actual backend semantics:

| backend | hullCollisions | geometry |
|---|---|---|
| standard | native or box-fallback | Boxes, spheres, capsules (2026-12-03) and device-dependent convex hulls |
| sdf | explicit-sdf-field | Analytic boxes/spheres; hull bodies need explicit SDF bindings |
| custom | unknown | Advanced caller backend; shape support is not inferred |

`sdfFields` means the experimental SDF collision backend is installed, not that
native hull SAT is running. SDF fields replace collision geometry only; mass,
inertia and meshes remain caller-owned. `boxes`/`spheres` report built-in support
and are false (unverified) for custom backends. `capsules` (2026-12-03, STE-3340) is true for
the standard backend with built-in shaders; `capsuleHullCollisions` (true since 2026-12-30, STE-4440) also needs native
hulls: where hulls fall back to boxes, a capsule meets the box ([Capsules](#capsules)); `compounds` (since WC-10, 2026-12-04; particles allowed since slice 3) is true on the standard backend with built-in shaders and adaptive storage ([Compounds on the GPU](#compounds-on-the-gpu-wc-10-slice-2-2026-12-04-ste-3343)). `particles` and `targets` (2026-12-03, D1-7) are true only for a World made with
`maxParticles` / `maxTargets` on adaptive storage, built-in shaders and the standard backend.
`staticMeshes` (2026-12-03, STE-3343) is true on the standard backend with built-in shaders and adaptive
storage ([Static meshes](#static-meshes-wc-4-2026-12-03-ste-3343)); `heightfields` (2026-12-03, STE-3343
WC-8) likewise ([Heightfields](#heightfields-wc-8-2026-12-03-ste-3343)).
`hinges` (2026-12-03, STE-3336) is true on the standard backend without custom shaders: SDF
and custom report false, and SDF collisions refuse hinges.
`swingTwist` (2026-12-03, STE-3697) likewise: swing-twist limits on ball joints, refused by SDF
collisions and custom shaders.
`sensors` reports built-in standard native support as described above;
SDF/custom are false and hull sensors require native hull collision. An
analytic capsule SDF field does not provide a native capsule body API.
`hullsEnabled` retains its historical meaning (standard solver hull support), even
while SDF is installed. Direct advanced backend installation is reflected as
`custom`; capabilities do not certify arbitrary shaders or device health.

A separate collider handle/view is deferred: hull poses already use principal
mass frames, and SDF bindings have independent field frames and transactional
refresh ownership. A useful view needs explicit resource/lifetime and geometry
semantics across those paths. C1 leaves existing body layouts and shape codes intact.


### Build/report provenance — 2026-11-09, STE-3003

[`git-provenance.ts`](../scripts/git-provenance.ts) feeds the Vite build constant and diagnostic
CLIs. It checks the physical checkout root, reports the Git head/dirty flag, and adds counts of
tracked/untracked/index/worktree/rename/conflict status entries without file names. The older
comparison CLI forwards these as `gitChanges`; interlocking JSON embeds the object directly.
Unavailable metadata stays unknown/null with a controlled reason. An untracked directory is one
entry, ignored files are not included, and counts do not identify the cause of hosted changes or
certify a pristine artifact. No build/CI settings, source-cleanliness exemptions or ignore rules change.

### Mesh physics authoring (STE-3790, 2026-12-12)

Source on `ste-3790-mesh-physics`, based on `29d814e7`. These additions are for
the next development cycle. The earlier 0.5 RC package record does not cover them.

```mermaid
flowchart LR
  Skin[Three SkinnedMesh] --> Fit[fitBoneProxies]
  Fit --> Binding[World.bindSkeleton]
  Fit --> Recipe[cookRagdoll]
  Recipe --> Review[Review bodies and joints]
  Review --> Rigid[World.addCapsule / addSphere / addJoint]
  Cage[Closed convex geometry] --> Cook[cookConvexVolume]
  Cook --> Tets[World.addParticles and addTets]
  Coarse[Coarse cloth geometry] --> Cloth[World.addCloth]
  Cloth --> Map[bindSurface]
  Detailed[Detailed rest geometry] --> Map
  Map --> Draw[ClothMesh surface attributes]
  Cloth --> GPU[Particle slots on GPU]
  GPU --> Draw
```

The four preparation functions live in [three-avbd/cook](../src/lib/cook.ts). They
run on the CPU during setup. No solver record, dispatch or World default changes.

- [fitBoneProxies and cookRagdoll](../src/cook/bone-proxies.ts) take an attached
  Three.js SkinnedMesh and an optional radius multiplier in (0, 1], default 0.85.
  Update world matrices first. Bind scales must be uniform, positive and stay constant.
  Four normalized influences per vertex are required. The largest weight must be at
  least 0.5 to contribute. A bone with fewer than four selected points or no usable
  thickness is listed in `skipped`. The longest bone-local bounding-box dimension
  sets the capsule axis. Short bones use a sphere. Always inspect the result, since
  a local bounding box cannot ensure containment inside a curved limb.
- The ragdoll recipe places bodies at the current pose and joins each to its closest
  fitted ancestor at the child's origin. Each joint's `a` and `b` index the recipe
  bodies. Ball joints start unrestricted. Replace them with appropriate hinges or
  limits before use. The recipe leaves World creation, pose blending and bone
  writeback to the application. Do not put live animation proxies on top of
  colliding dynamic copies.
- [cookConvexVolume](../src/cook/soft-volume.ts) takes a CookSource and positive
  density in kg/m³. Supply a clean closed convex triangle cage, at most 512 triangles.
  The welded centroid fan has one tet per face and a quarter of each tet's mass at
  each of its vertices. Thin, open and concave inputs can be refused. Self-intersection
  is not checked. Keep cages small because every tet touches the centre particle.
  The lab draws the boundary with TetMesh. Collision samples particle spheres.
- [bindSurface](../src/cook/surface-binding.ts) takes the cloth topology, packed render
  xyz positions and a maximum distance in metres. It builds a triangle BVH, projects
  to the nearest triangle within tolerance and returns `particles`, `weights` (three
  per vertex) and `worstDistance`. Ties use the first triangle. Use the same world
  rest frame for both geometries. Bind separate layers separately. Projection loses
  normal offsets and does not add wrinkles or physical detail.
- [ClothMesh](../src/lib/mesh.ts) accepts `surface: { geometry, maxDistance }`.
  The detailed path clones the geometry, keeps its index and UVs and reads three
  live particle positions per vertex. Normals come from simulation face normals.
  Remove and dispose the draw geometry and material before retiring a World.

```ts
import { ClothMesh } from 'three-avbd'
import { fitBoneProxies, cookConvexVolume } from 'three-avbd/cook'

// For an animated character, allocate maxTargets for the skeleton and
// maxBodies for its proxies. Inspect skipped bones before relying on the fit.
root.updateMatrixWorld(true)
const { proxies, skipped } = fitBoneProxies(character)
const binding = world.bindSkeleton({ skeleton: character.skeleton, proxies })
if (!binding) throw new Error('Increase target or body capacity')
// Each frame after animation and updating world matrices, call binding.update().

// For a separate cloth, give both geometries in the same rest frame.
const cloth = world.addCloth(coarse)
if (!cloth) throw new Error('Increase maxParticles')
scene.add(new ClothMesh(world, cloth, { surface: { geometry: detailed, maxDistance: 0.005 } }))

const cage = cookConvexVolume(convexGeometry, 500)
const set = world.addParticles({ positions: cage.positions, masses: cage.masses, radius: 0.01 })
if (!set) throw new Error('Increase maxParticles')
world.addTets(set, cage.tets, { youngs: 80000, poisson: 0.35 })
```

See the [lab workflow](USER_GUIDE.md#mesh-physics-lab) and
[assisted fold scene](../examples/towel-fold-scene.ts).

**Unpinned grip experiment (2026-12-13, STE-3790, based on 1c23cf61).**
The separate [swatch scene](../examples/cloth-grip-scene.ts) drives two fixed
boxes with `Body.moveTo`. Particle–box contacts carry the cloth. It uses no
attachment targets. Call `advance()` once per 120 Hz step and await `world.read()`
before sampling `height()`. The owner disposes the geometry and destroys the
dedicated World. The [lab](../examples/physics-lab.ts) uses `gripPlayback` to
pause advancement at steps 84, 150 and 240 until the matching read returns.
The pad meshes follow the same prescribed poses as the physics boxes. ClothMesh
draws the particle centres directly from GPU storage. See the [grip controls](../tests-gpu/cloth-grip.gpu.test.ts).

**Physics lab additions (2026-12-13, STE-3790 and STE-3792, based on 79c347aa).**
[Table pickup](../examples/table-grip-scene.ts) supplies its own measurement steps
84, 180 and 300 to the same playback helper. [Servo arm](../examples/reach-scene.ts)
maps an XY goal to two hinge targets, rate limits the commands and steps a dedicated
120 Hz World. BodyMesh reads the solved transforms. The arm and the pad trials are
independent. See the [robotics task inventory](ROBOTICS.md).

### Three.js rigid mesh binding and offline cooking (STE-3790, 2026-12-12, current source)

```mermaid
flowchart LR
  GLB[GLB geometry in metres] --> CLI[three-avbd-cook / cookPhysicsGLB]
  CLI --> File[ColliderSidecar v1]
  File --> Read[readPhysicsMesh]
  Mesh[Three.js Mesh] --> Read
  Mesh --> Fit[preparePhysicsMesh]
  Fit --> Asset[PreparedPhysicsMesh]
  Read --> Asset
  Asset --> Add[add per clone]
  Add --> Body[World body]
  Body -->|World.read then sync| Mesh
```

[three-avbd/cook](../src/lib/cook.ts) exposes [the binding](../src/cook/physics-mesh.ts).
`addPhysicsMesh(world, mesh, options)` combines preparation and one add. A recipe
takes CookOptions plus density and friction. A prepared asset exposes its collider,
`toJSON()` and `add(world, mesh, options?)`. Spawn options are ColliderBodyOptions
except position and rotation, taken from the Mesh. Null means World capacity.
The asset retains geometry by reference. An instance owns a Body and borrows the mesh.
Use one live binding per object. Removal follows Body.remove, including topology
restrictions. Dispose bindings before destroying their World.

Effective scale is rounded to f32 and baked into local positions before hashing and fitting.
The source hash includes index order. A body pose equals the rigid world pose of
the mesh times the fitted collider frame. Sync reads the last published body pose,
undoes the fit and converts through the current parent, retaining local scale.
It updates the local matrix. Render normally or update world matrices before
using them for queries. Reparenting must preserve effective scale. Mesh transforms
must auto-update. Use positive local scales and rigid, uniformly scaled parents.
Do not mutate shared geometry. Attribute replacement and version changes are
checked at add and sync, raw in-place array edits without needsUpdate are invisible.

[CLI](../bin/three-avbd-cook.mjs) and [GLB adapter](../src/cook/glb.ts) read one
plain unskinned triangle primitive by its Three.js mesh name from the default scene.
Limits include 16 MiB, 32 draws, 100k vertices and 100k triangles in the scene.
No morphs, external buffers, sparse data or required extensions. Materials and
textures are discarded before loading. The lab alone normalizes the assembly.
The tool emits the existing one-part sidecar. The hash checks source freshness,
so use trusted build outputs. See the [game loop](USER_GUIDE.md#physics-for-a-loaded-mesh).

### Named character regions (STE-3790, 2026-12-12, current source)

```mermaid
flowchart LR
  GLB[Embedded GLB and recipe] --> CLI[three-avbd-cook --character]
  CLI --> Cook[cookCharacter]
  Root[Three.js rig] --> Cook
  Cook --> Asset[CharacterAsset v1]
  Asset --> Add[addCharacterPhysics]
  Root --> Add
  Add --> Bind[SkeletonBinding]
  Bind --> Targets[Bone targets]
  Targets --> Proxies[Fitted capsules and spheres]
  Targets --> Drive[Driven rigid boxes]
  Targets --> Pins[Particle pins]
  Pins --> Cloth[Cloth]
  Pins --> Soft[TetElements]
  Cloth --> Draw[ClothMesh and TetMesh]
  Soft --> Draw
```

[Character adapter](../src/cook/character.ts) in `three-avbd/cook`.
[Example and ownership](USER_GUIDE.md#character-physics-from-a-recipe).
The recipe selects one attached skin and separately named mesh nodes. Authoring pins
use zero-based position attribute indices. Cooking maps them to welded particle
indices in the output. Within one group duplicate seam vertices collapse. Across
groups a second claim on the same particle is an error. Cloth welds exactly
coincident vertices. The soft cage reuses the volume cook's weld map. Cages must be
clean, closed and convex with at most 512 triangles. The soft particle radius is
0.015 m. Cloth and tet constraints are created in world coordinates at spawn.
Density is kg/m² for fabric and kg/m³ for solids. All presets are illustrative.

The [GLB adapter](../src/cook/glb.ts) accepts an embedded skin in character mode only.
It retains joint indices, weights and inverse binds, with four influences per
vertex and at most 512 joints. Other geometry reader limits still apply.
The file stores fitted primitives, skipped bone indices, resolved materials,
attachment indices, rigid sidecars and tet arrays. Keep the recipe alongside
the asset. Treat generated data as trusted build input. The source checks cover
positions, topology, skin influences, bone order and names, inverse binds and
bind matrix. They do not authenticate the file or lock the spawn pose.
Character addition hashes geometry per instance. It avoids refitting proxies
and rebuilding tet connectivity. Cloth topology is still built at spawn.

The binding owns a target per bone and a body per proxy. Each rigid attachment
adds a driven fixed box. No inertia is fed back into animation. Use the existing
`cookRagdoll` recipe separately for dynamic articulation. This path assumes a
constant unit world scale and a complete rig under one root. It does not split
a single skinned surface, repair intersections, infer pin groups or blend poses.
If region creation fails the adapter releases its own sets, bodies and binding
in reverse order. Existing World capacity and topology restrictions apply.

### Character editor and weighted attachments (STE-3790, 2026-12-12, current source)

```mermaid
flowchart LR
  Rig[Sample or local rig] --> Editor[Character editor]
  Paint[Rest-space brush] --> Editor
  Recipe[CharacterRecipe JSON] <--> Editor
  Editor --> Cook[cookCharacter]
  Cook --> File[CharacterAsset v1 or v2]
  Cook --> Live[Preview World]
  Live --> Draw[ClothMesh and TetMesh]
  File --> Game[addCharacterPhysics]
```

[Editor](../examples/character-editor.ts) and [CLI](../bin/three-avbd-cook.mjs)
use the same [character adapter](../src/cook/character.ts).
`characterMaterial(region)` returns a fresh copy of the preset with optional
`material` overrides applied. Rigid regions accept density and friction,
cloth density, bending and stretch, soft cages density, youngs, poisson
and damping. Rigid accessories are driven fixed bodies, so changing density
does not change their motion. Material values are illustrative.

Each pin group may supply one `weight` in (0, 1]. Omission or 1 pins exactly.
A partial weight makes a SkeletonBinding attachment with stiffness
20,000 × weight N/m. This is a follow spring, independent of fabric stiffness.
Omit a vertex entirely to free it. A vertex follows one bone. This is separate
from visual skin weights. Soft attachments consume solver constraint slots.
Assets with partial weights require version 2 to prevent earlier readers
treating them as hard pins. Version 1 assets remain readable. Keep the
editor, CLI and runtime on the same build when using recipe overrides.

The [brush](../examples/character-paint.ts) tests render vertices against
a local sphere at the hit and replaces previous ownership. It includes
coincident vertices, and nearby layers of the same region may be affected.
The application owns preview resources. Stopping drops the preview World
and restores the original draws. No renderer or editor code enters World.
