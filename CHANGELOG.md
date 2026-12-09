# Changelog

## Unreleased

### Changed defaults

- **Default change:** `startAtRestMovingSupport` is on by default in `World.create` (2026-12-08, STE-3773; it was opt-in from 2026-12-05, STE-3761). A dynamic body touching a fixed body that moves this step (a `moveTo` platform, a conveyor or turntable given a velocity) is no longer started at rest, so a rider is not left behind where its platform turns back. Why: the rider on a reversing platform at 10 iterations ends 0.086 m from a Coulomb block instead of 1.56 m behind; what `startAtRest` was bought for still holds (the 40-course brick ring, 9,840 bricks: 0 down); the other moving-support scenes measured (conveyors, turntables, pushers, carts, glides, slow pushes, a pendulum) are within 0.5 mm and 2% (docs/FINDINGS.md 2026-12-08, `startAtRest` on rigid bodies). Every World now compiles one more module, `warmStartBodies`' own, whose group adds the adjacency and manifolds (four storage buffers); every other module, layout and group is as before. `GpuSolver3D`'s own option stays off by default: only the World default changed. `World.load` takes the new default as `World.create` does. The way back: `startAtRestMovingSupport: false`, which compiles and binds exactly what the World did before, or revert this one commit. The tests' module-text, fingerprint and module-count pins were retaken, each with its previous value beside it; tests of other variants that compare module texts pin `startAtRestMovingSupport: false` or expect the extra module. Measured on an M4 Max under headless Dawn only.
- `ccdTurnCompounds` now follows `ccd` (2026-12-06; it was opt-in, default off): with `ccd` on, the turn check after the solve also takes dynamic compounds, so a `ccd` scene that holds compounds steps differently. `ccd` off, the library default, is unchanged byte for byte and bit for bit. The way back: `ccdTurnCompounds: false` (STE-3746).
- **Default change.** `clashFallback` is `'parallel'` by default in `World.create`, `GpuSolver3D` and the playground (it was `'serial'`). A colour holding bodies the colouring left clashing is now solved like any other colour instead of chunk after chunk in one workgroup, which removes the stalled steps the serial path caused (6-44 times the median step in 11 of 47 shipped scenes on an M4 Max; Brick Ring 110k's worst step 404-408 ms against 38-41 ms). What it gives up: a run with clashing bodies is no longer repeatable bit for bit. Roll back by passing `clashFallback: 'serial'`, or by reverting this one commit. Kept on `'serial'` without being asked: the picture scenes, the harness backends, the determinism tools, the flag-pole page and solvers with a custom solve module. `World.load` takes the new default as `World.create` does (a spec records no solver setting): a loaded scene repeats bit for bit only with `clashFallback: 'serial'` in its options. A `World.save` snapshot now records the value (not checked at restore). Measured on an M4 Max only (STE-3768; docs/FINDINGS.md 2026-12-06).

### Changed behaviour

- **Default shader change (same results, word for word). Roll back by reverting this commit.** A pending body that beat its pending neighbours and found no colour under the cap is not searched for a colour again in the same step (2026-12-08, STE-3768; a SEARCHED bit in the body's colouring state word, beside PENDING, written afresh every step and never stored past the rounds; no buffer, binding or layout changed). Every later search gave the same answer: the neighbours it beats stay pending while it does, and a settled body keeps its colour through the rounds. A GPU test compares the colouring with main's round and a CPU model on built and random graphs, and 600-step runs of five scenes (two with joints) read no word apart. The module text changed, so the tests' module-text pins were retaken, each with its previous value beside it. docs/FINDINGS.md 2026-12-08.
- **Default shader change (same results, word for word). Roll back by reverting this commit.** The topology stage's adjacency sort (`sortAdjacency`, shared by the 2D and 3D GPU solvers; 2026-12-06, STE-3768) no longer costs the square of a body's constraint count: a list of over 32 constraints is merge-sorted, stably, so every list comes out in the order it did and every scene steps to the same bits. Measured on an M4 Max (headless Dawn) only: Brick Ring 110k's adjacency phase with the ball at 387 or more constraints falls from 4.5–15.3 ms to 1.3–2.8 ms and its worst step from 39–42 ms to 27–28 ms; scenes without a long list read the same (0.992–1.004). No buffer, binding or layout changed; the module text did, so the tests' module-text pins were retaken, each with its previous value beside it. docs/FINDINGS.md 2026-12-06.
- **Behaviour change.** The contact events of one step are given to `onContact` listeners in a fixed order (2026-12-06, STE-3772): steps in order, ends before begins as before, and now within either kind by the bodies' ids (`a.id`, then `b.id`). Until now the order within either kind was the order the GPU stored them in, which is thread timing's, so two identical runs could deliver one step's events differently. Which events are delivered, and their contents, are unchanged; the sort is at the read, CPU side only, and no shader changed. Code that relied on the stored order within a step sees another order. Roll back by reverting this commit.

### Fixed

- Self-contact with edge–edge rows (STE-3691, the opt-in `selfContact: 'triangles'`) now repeats bit for bit: two runs of one scene could end centimetres apart, because a particle's edge–edge rows could tie in the order the solve sums them. Vertex–triangle-only and no-self-contact runs are unchanged, bit for bit, and the cost is unchanged (docs/FINDINGS.md 2026-12-09). Measured on an M4 Max under headless Dawn only.
- `World.save` writes the contact pair sets in one form too (2026-12-06, STE-3772): the `contactSets` section and, with it, `contactHeld` (sleep) and `contactPending` (`ccd`). They are hash tables filled by compare-and-exchange, so two pairs that hash to one slot were stored in either order by thread timing, and two runs of one simulation saved sections that differed (9 of 9 runs of a scene made to collide), with the same events and bodies. Each set is saved rebuilt from its entries in order. No snapshot format or version change; a restored World finds every pair as before. The simulation, the events and every shader are unchanged.
- `World.save` writes the contact events section in one form (2026-12-06, STE-3772): two runs of one simulation could save sections that differed, when two contact events fell in one step (their stored order is thread timing's) or by records already read. Seen with `ccd` on and sleep, where a restored World ended 2 bytes from the saved one in about half of runs. The unread events are saved in order (step, type, bodies) and records already read are saved as zeros. No snapshot format or version change; older snapshots restore as before. The simulation, the events given to listeners and every shader are unchanged.

### Added

- `world.setSelfContact(set, { thickness, triangles? })` and `addCloth({ selfContact: 'triangles', selfThickness })` (opt-in, STE-3691 S1): a cloth's vertices keep a thickness from its own triangles and from those of every other set in self-contact, through a contact row like a rigid contact's acting on the vertex and the triangle's three corners. Vertex–triangle rows only: two edges can still pass through each other (edge–edge rows are the next slice), and on a coarse cloth that is most of what still crosses (three 31 × 31 sheets settling on a sphere: 363 edges through triangles at 2 s, against 4,595 without; docs/FINDINGS.md 2026-12-08). Solver level: `GpuSolver3D.setMeshContact`, `readMeshContactCounters`, and the CPU reference's `Solver.selfContact`, which the GPU matches within 2.7e-8 m over two steps from seeded states (the bound is 1e-6 m a step). Not with `sleep`, islands, fixed storage or vertex spheres on the same set. Off, every module, buffer and pinned fingerprint is unchanged byte for byte. Measured on an M4 Max under headless Dawn only.
- Edge–edge self-contact (STE-3691 S2, part of the opt-in above): with `selfContact: 'triangles'` or `setSelfContact`, every edge of the sets' triangles also keeps the thickness from every edge it shares no particle with, through a row acting on its four particles at the two closest points. A wrung sheet (`examples/nedo-twist-scene.ts`, τ 4 mm) has no crossing to 6 s and 48 to 121 at 18 s, against 3,946 with vertex–triangle rows alone; three stacked sheets folding over a sphere still cross at the fold (184 to 214 at 2 s, against 326). It costs GPU time on a flat cloth with nothing to hold: +4.5 ms a step over vertex–triangle on a 10K hanging cloth, +6.0 ms on a 100K one (docs/FINDINGS.md 2026-12-09). Solver level: `setMeshContact({ edges: 'hash' | 'off', candidatesPerEdge })` (default `GpuSolver3D.meshEdgeMode`, `'hash'`), `readMeshContactCounters().edgeListed`; the CPU reference's `SelfContact.edges`, matched within 2.6e-7 m over two steps. Mesh contact is now refused with CCD (`World.ccd`, `ccdMinSpeed`): the two shared a key bit, so a one-point CCD impact contact could have been solved as a mesh row; `readContactList` now shows a mesh contact's bit 30, as documented. Measured on an M4 Max under headless Dawn only.
- `GpuSolver3D.setMeshContact({ pad: 'directional' })` (`three-avbd/advanced`, opt-in, experimental; default `GpuSolver3D.meshPad`, `'relative'`, unchanged): self-contact's candidate tests also pad by each particle's own travel towards the other side (as if that side stopped dead), and keep those rows. Three stacked sheets folding over a sphere cross at 52 points at 2 s instead of 192, short of the aim of 30, every one through a row it held; the 10K hanging cloth costs +1.1 ms a step (docs/FINDINGS.md 2026-12-09). Measured on an M4 Max under headless Dawn only.
- `examples/scene-file.html`: load a scene file (a scene spec as JSON) with `World.load`, edit or paste it, open your own and save the running World with `world.describe()`; two samples in `examples/scenes/`, and a "Make your own scene file" section in docs/USER_GUIDE.md. Not checked in a browser; the samples load and step on headless Dawn (STE-3288).
- Repository only, no package change: the gallery's library examples import `three-avbd` and its subpaths by name, so a copied example runs in a project with the package installed. Here the names resolve to `src/lib` (Vite alias, `tsconfig.json` `paths`, and `--import ./scripts/use-source.ts` for Node, which `pnpm test` and `pnpm test:gpu` now pass). A Node script that imports a library example's scene file needs that flag too; without it, Node resolves the package's own name to `build/lib` (STE-3288).
- Scene spec: `particleSets[i].damping` (version 4, no version bump) holds a particle set's velocity damping rate, so `World.describe` writes a damped set and `World.load` restores it; before, describe refused a damped set as a gap. A set at rate 0 writes nothing, so existing documents are unchanged byte for byte (STE-3657).
- `examples/rope-field.html`: a damping slider (live, starting at 1/s) and a "thick ropes that collide with each other" switch (`World.setSelfCollision` on ropes whose spheres touch). Scene fixes: the bar turns and parks out of the ropes' reach, and thrown balls are removed after 4 s instead of rolling off the ground. Not checked in a browser (STE-3657).
- `World.create({ frictionPenaltyCap: true })` (opt-in; `GpuSolverOptions.frictionPenaltyCap`): a contact whose friction the cone clamps is made no stiffer than μ × its normal stiffness. It keeps what `frictionPenaltyReset` gains (a settled slide stops at 0.962× Coulomb's distance against 1.254×; a rider stays within 3.6 mm of its platform against 86 mm) without the bricks that option throws out of walls and rings hit by a ball (no body lost in 5 of 5 runs of Brick Walls 27k and Brick Ring 110k, against 5 of 5). Not together with `frictionPenaltyReset`. Defaults and every shader are unchanged byte for byte; GPU only; measured on an M4 Max under headless Dawn only (STE-3763).
- `three-avbd/cook` (new entry point, STE-3770, first slice of docs/MESH_INGEST_DESIGN.md): `cookCollider(mesh, { level })` makes a box, sphere, capsule or convex hull collider from a triangle mesh (`THREE.BufferGeometry` or plain arrays), with the mesh's own mass and moments (falling back to the collider's for an open mesh), an error report (volume ratio, sampled two-sided surface distance, moments, cook time), `addCollider`, `poolTemplate`, a preview mesh (`colliderPreview`) and a `name.collider.json` sidecar (`colliderSidecar`, `readColliderSidecar`). One convex shape per mesh; compounds, decomposition and glTF file reading are later slices. The body sits at the collider's centre, not the mesh's centre of mass (the report gives the shift). No new dependency, no solver or shader change, no new name in the main entry.
- `convexHull(points, maxVertices)`: an optional vertex budget, a whole number from 4 to 32 (default 32, unchanged output).
- `examples/cooked-props.html`: 250 to 10,000 props of nine meshes made in code, each cooked to a box, sphere, capsule or hull, with the collider drawn on request and the report beside it. `scripts/cook-collider.ts` cooks the same meshes and writes their sidecars. Not yet checked in a browser (STE-3770).
- `world.addParticles({ damping })` and `set.damping` (opt-in, default 0): a velocity damping rate in 1/s for a particle set, a body's `damping.linear` for particles, so a swinging rope or strand comes to rest. Every step each particle's incoming velocity decays by exp(-damping × dt). Rate 0 is the World as before bit for bit, and no shader is new or changed (the rate goes in the per-slot record rigid bodies already use). Needs the built-in solve shaders. GPU only, as body damping is; measured on an M4 Max only (STE-3657).
- `world.addParticles({ damping })` and `set.damping` (opt-in, default 0): a velocity damping rate in 1/s for a particle set, a body's `damping.linear` for particles, so a swinging rope or strand comes to rest. Every step each particle's incoming velocity decays by exp(-damping × dt). Rate 0 is the World as before bit for bit, and no shader is new or changed (the rate goes in the per-slot record rigid bodies already use). Needs the built-in solve shaders. `World.describe` refuses a damped set (no scene spec field yet). GPU only, as body damping is; measured on an M4 Max only (STE-3657).
- `World.create({ ccd: true, ccdCapsuleTouchingFirst: true })` (opt-in; `GpuSolverOptions.ccdCapsuleTouchingFirst`): with `ccd`, a capsule's contact point that touches a mesh or heightfield triangle is not displaced from its manifold slot by a point that is still open, when the capsule is padded only by its turn. 4,096 capsules poured on terrain rest 1.6–1.8 cm deep at the 99th percentile against 2.0–2.2 cm with `ccd` alone (0.9–1.0 cm without `ccd`), and no more pass through a mesh at 20–80 m/s. It does nothing without `ccd`; off, every shader is unchanged byte for byte. Compounds' capsule children gain nothing (they lose nothing to `ccd` to begin with). Why the rule works is not isolated. Measured on an M4 Max under headless Dawn only (STE-3760).
- `World.create({ releaseSlidingAnchors: true })` (opt-in; `GpuSolverOptions.releaseSlidingAnchors`, and the CPU reference's `Solver.releaseSlidingAnchors`): a contact whose friction was at its limit takes fresh anchors at the start of the next step, so a box pushed from rest, or up a slope, no longer creeps back toward where it rested after it stops (at most 0.22 mm, against up to 353 mm). Sticking contacts are unchanged. Defaults and every shader are unchanged byte for byte, and the reference's oracle fixtures pass as before. Contacts with meshes, heightfields and compounds are covered too (a box or an L-block stopped on them moves 0.00 mm, against up to 353 mm; the compounds page's pours land as without it). Known limits: contacts with SDF bodies are not covered; a contact held within 0.1% of its friction limit counts as sliding (STE-3764).
- `World.create({ frictionPenaltyReset: true })` (opt-in; `GpuSolverOptions.frictionPenaltyReset`): a contact whose friction the cone clamps drops its tangential stiffness back to the floor, so a slide that starts from a resting contact stops at Coulomb's distance at 10 iterations (0.954× against 1.254×) and a rider on a moving platform no longer slips. Defaults and every shader are unchanged byte for byte; GPU only (STE-3763).
- CPU reference `Solver.stepStartArms` (opt-in): every manifold contact's lever arms at the step-start rotation, so a body landing on an edge or a corner keeps the rigid no-bounce answer instead of spinning up with too much energy (a box at 8 m/s and 1/30 kept 0.715 of its energy against 0.330). Off, the reference is unchanged and its oracle fixtures pass as before; the GPU and `World` do not have it yet (STE-3762).
- GPU and `World` `stepStartArms` (opt-in, `WorldOptions.stepStartArms`, `GpuSolverOptions.stepStartArms`): the same step-start lever arms in every contact row, particles against bodies included; a landing step agrees with the reference's to 5e-8. Off, the shaders are unchanged byte for byte; a snapshot restores into a World with either setting. Known limit: one contact pair's force in the Static Friction agreement scene misses the agreement bound slightly (STE-3762).
- `World.save` keeps a wake or `allowSleep` change queued for the next step (a `moveTo` arrival, a removal or `wake` in a sleeping World), which it refused before, and `restore` puts it back; a snapshot with nothing queued is written as before. A build before this one restores such a snapshot without the queue, silently (STE-3759).
- `World.create({ startAtRestMovingSupport: true })` (opt-in; `GpuSolverOptions.startAtRestMovingSupport`): a body touching a fixed body that moves this step (`moveTo`, a conveyor, a turntable) is not started at rest, so a rider is no longer left behind where its platform turns back. It does nothing with `startAtRest` off; defaults and still scenes are unchanged byte for byte (STE-3761).
- `World.create({ interpolate: true })` and `world.alpha` (opt-in): `BodyMesh` draws each body between its pose at the start of the last step and its pose now, at the share of a step `update` carried over, for a World stepped below the display rate. Up to one step of display latency; queries and CPU-read poses stay the steps' poses; rigid bodies only (STE-3757).
- `three-avbd/advanced` exports `B_INITIAL_POS` and `B_INITIAL_ROT`, the record's step-start pose, with its contract stated in `layout.ts` and docs/API.md "The step-start pose" (STE-3757).
- `GpuSolver3D.patchBody(..., writeStart = true)`: pass `false` to patch a pose without writing the step-start pose, for the end of a motion the solver performed. With `interpolate`, a `moveTo` platform's arrival now keeps the step-start pose, so it is drawn blended with what rides on it; physics unchanged bit for bit (STE-3757).
- `GpuSolver3D.patchBody` takes its flags as an options object too: `{ mass, freshContacts, writeStart }`, the positional `fixed`, `marker` and `writeStart` by name, with the same defaults. The positional form is unchanged (STE-3757).
- `three-avbd/advanced` exports `sail(body)` and `SHAPE_SAIL`: mark a reference box as a sail the solver's wind pushes, and read its body-record tag (STE-3750).
- `world.addTets(set, tets, { youngs, poisson, rest? })`: Stable Neo-Hookean tetrahedra on a particle set (volumetric soft bodies), with the `TetElements` handle, and `latticeTets(nx, ny, nz, cell)` and `snhParameters(youngs, poisson)` exported. With `collide: true` a body collides with other colliding bodies and with self-colliding cloth, and the new World option `particlePairMarginFraction` caps how far two particles rest into each other (STE-3658).
- `World.create({ joints: { holdYield: true } })` (opt-in; the reference's `Solver.holdYield`): a plastic fixed joint that has yielded in a step keeps its torque at the yield for the rest of that step, so a joint with a large torque arm no longer gains energy and spins under a sustained overload. Default behaviour and shaders are unchanged (STE-3753).
- `examples/jelly-pour.html`: soft cubes poured in waves into an open box, 64 to 512 of them (STE-3658).
- `examples/jelly-pour.html`: a jelly material (gloss under an environment made in code, a rim of light, alpha, one shadow map), view buttons (jelly, particles, tet edges, volume change; `?debug=`), and sliders for the jelly's parameters, mirrored in the URL; E, ν, damping, friction and solver iterations are live, density, radius and contact margin apply on Pour again. Not checked in a browser (STE-3658).
- `World.create({ joints: { hardening: h } })` (opt-in, h in 1/rad; the reference's `Solver.hardening`): a plastic fixed joint's yield grows with its bend, `yieldTorque · (1 + h · bend)`, so it has doubled at a bend of 1/h; a hit bends less and a hit that tore at `breakBend` may hold (STE-3664).
- `world.addTets(set, tets, { …, damping })` (opt-in, β in seconds; `GpuSolver3D.appendTets`' `damping`): strain-rate damping on tet bodies, so a jiggling body settles; it never damps rigid motion, so a body keeps whatever rigid drift the solve leaks. The first damped body compiles the damping variant; without one every shader is unchanged byte for byte. The jelly pour page takes `?damping=` in ms (STE-3658).
- `tets.setMaterial({ youngs?, poisson?, damping? })` and `set.friction = f`: change a tet body's material and a particle set's friction while the World runs, from the next step; damping set above 0 on a World with no damped tet compiles the damping variant at the call. `TET_ATTRIBUTES` is exported on the main entry (STE-3658).
- `TetMesh`: draws tet bodies (`World.addTets`) as their boundary surfaces straight from the GPU, any tet list, one mesh for many bodies, with an optional `offset` along the normal; the jelly pour page draws its cubes with it (`?debug=particles` for the particles) (STE-3658).

### Shipped in 0.4.0-rc.1 but missing from its notes

- Fixed joints: `breakBend` (radians; a joint that has yielded tears once bent this far) and `breakOnPull` (with it, `breakForce` is the pull in newtons that breaks the joint, beside a torque threshold). Together with `yieldTorque` these are independent of body size (STE-3664).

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
