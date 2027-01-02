# Coverage: three-avbd against Rapier 0.21

Written 2026-12-10 for the v0.5.0 announcement (STE-3288), against `main` at `e8c544a` (0.4.0-rc.1 plus
the Unreleased entries in [CHANGELOG.md](../CHANGELOG.md)). Rapier is `@dimforge/rapier3d-compat` **0.21.0**,
the version the comparison harness pins. The narrative comparison, with the "when to choose which" advice,
is [COMPARISON.md](COMPARISON.md); this page is the checklist behind it.

How it was checked:

- **three-avbd**: every "yes", "partial" and "opt-in" names the source that implements it and a test
  that exercises it, read in the source tree, not taken from other docs. File paths are from the
  repository root; symbols are given in place of line numbers, which drift.
- **Rapier**: from Rapier's public JavaScript user guide, whose pages are headed "User Guide: JavaScript
  (0.21)" (fetched 2026-12-10; links are at the bottom of this page). Where the guide says nothing, the
  row cites the type declarations of the pinned package (`node_modules/@dimforge/rapier3d-compat/dist/…`)
  and says so.
- Statuses: **yes** (does what the Rapier feature does), **partial** (a subset, or with a limit that
  matters; the note says which), **opt-in** (present but off by default at the `World` level), **no**.
- Nothing here was run for this page: no benchmark, no browser check.

## 1. Rapier feature parity

### Shapes

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| Ball ([colliders][r-col-create]) | **yes** | `World.addSphere`, `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` ("raycasts find the nearest body … sphere"), `tests-gpu/static-mesh.gpu.test.ts` | |
| Cuboid ([colliders][r-col-create]) | **yes** | `World.addBox`, `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` ("a box dropped on fixed ground comes to rest") | |
| Capsule ([colliders][r-col-create]) | **yes** | `World.addCapsule`, `src/lib/world.ts`; `tests-gpu/capsules.gpu.test.ts`, `tests-gpu/capsule-hull.gpu.test.ts` | Against every shape; against convex hulls since 2026-12-30 (STE-4440). Not with SDF collisions |
| Cylinder ([colliders][r-col-overview]) | **partial** | `World.addCylinder`, `src/lib/world.ts`; `cylinderHull`, `src/avbd3d/hull.ts`; `tests/round-hulls.test.ts`, `tests-gpu/round-hulls.gpu.test.ts` ("a faceted cylinder across a 20° slope rolls down it") | Added 2026-12-10 (STE-3288). Faceted: a hull of two rings of 3–16 sides (default 16), with the prism's own mass and inertia (2.6 % under the round cylinder's at 16). Inherits the hull limits: device buffer. Rapier's cylinder is round |
| Cone ([colliders][r-col-overview]) | **partial** | `World.addCone`, `src/lib/world.ts`; `coneHull`, `src/avbd3d/hull.ts`; `tests/round-hulls.test.ts`, `tests-gpu/round-hulls.gpu.test.ts` ("a faceted cone stands at rest on its base") | Added 2026-12-10 (STE-3288). Faceted: a hull of a 3–31-sided base (default 16) and an apex, with the pyramid's own mass and inertia; the body sits at the centre of mass. Inherits the hull limits, as cylinders. Rapier's cone is round |
| Convex hull ([colliders][r-col-convex]) | **partial** | `World.addHull`, `src/lib/world.ts`; `MAX_HULL_VERTICES`, `src/avbd3d/hull.ts`; `tests-gpu/hulls.gpu.test.ts` | At most 32 vertices. Native hull collision needs a ninth storage buffer per shader stage; without it a hull collides as its bounding box |
| Triangle mesh ([colliders][r-col-trimesh]) | **partial** | `World.addStaticMesh`, `src/lib/world.ts`, `src/lib/static-mesh.ts`; `tests-gpu/static-mesh.gpu.test.ts`, `tests-gpu/kinematic-mesh.gpu.test.ts` | Fixed only: it can be moved as a fixed body (`moveTo`, a held velocity), never dynamic |
| Heightfield ([colliders][r-col-height]) | **partial** | `World.addHeightfield`, `src/lib/world.ts`, `src/lib/heightfield.ts`; `tests-gpu/heightfield.gpu.test.ts` | Immovable: it refuses `moveTo`, velocities and `Target.drive` (`kinematic-mesh.gpu.test.ts`, "a heightfield refuses Target.drive"). Holes are supported |
| Compound ([colliders][r-col-overview]) | **partial** | `World.addCompound`, `src/lib/world.ts`, `src/lib/compound.ts`; `tests-gpu/compounds.gpu.test.ts` | Up to 16 box, sphere, capsule and hull parts. A compound pair collides its 4 deepest part pairs (1–5 % of touching pairs have more; gallery entry `compounds`). Not a sensor, not with SDF collisions |
| Round shapes ([colliders][r-col-round]) | **no** | — | |
| Segment, triangle, polyline, half-space, voxels | **no** | — | Rapier: `ShapeType` in the package's `dist/geometry/shape.d.ts` (the guide does not list them). Use a box for a half-space |

### Joints

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| Fixed ([joints][r-j-fixed]) | **yes** | `World.addJoint` (`type: 'fixed'`, the default), `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` ("a ball joint lets a box swing down on its pivot; a fixed joint holds it out") | Also breakable and plastic (section 2) |
| Revolute ([joints][r-j-rev]) | **yes** | `addJoint(a, b, { type: 'hinge', axisA })`, `src/lib/world.ts`, `src/avbd3d/ref/hinge.ts`; `tests-gpu/world-hinge.gpu.test.ts` | Standard collision backend and built-in shaders only (SDF collisions refuse it) |
| Prismatic ([joints][r-j-pri]) | **yes** | `addJoint(a, b, { type: 'slider', axisA })`, `src/lib/world.ts`, `src/avbd3d/ref/slider.ts`; `tests-gpu/world-slider.gpu.test.ts` | Since 2026-12-29. Built-in shaders only (SDF collisions refuse it) |
| Spherical ([joints][r-j-sph]) | **yes** | `addJoint` (`type: 'ball'`), `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` (as fixed) | |
| Rope | **no** | — | Rapier: `JointData.rope` in the package's `dist/dynamics/impulse_joint.d.ts`; the guide's joints pages do not describe it. three-avbd's particle ropes are a different thing (section 2) |
| Spring | **partial** | `World.addSpring` (`stiffness`, `rest`), `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` ("a box on a spring oscillates about its equilibrium") | No damping term (`SpringOptions` has none). Rapier: `JointData.spring(rest, stiffness, damping, …)`, shown on the [soft bodies][r-soft-root] page and in `impulse_joint.d.ts` |
| Generic joint (axes mask) | **no** | — | Rapier: `JointData.generic` in `impulse_joint.d.ts` |
| Motors ([joints][r-j-motor]) | **partial** | `HingeMotor` and `SliderMotor` (velocity, and position with optional spring and damper gains), `Joint.setMotor`, `src/lib/world.ts`; `tests-gpu/hinge-servo.gpu.test.ts`, `tests-gpu/world-slider.gpu.test.ts` | Hinges and sliders; none on ball joints. Rapier's guide gives motors to revolute, prismatic and spherical joints |
| Limits ([joints][r-j-pri]) | **partial** | Hinge and slider `limits`, ball `swingTwist` cones, `src/lib/world.ts`, `src/avbd3d/ref/swing-twist.ts`; `tests-gpu/world-hinge.gpu.test.ts`, `tests-gpu/swing-twist.gpu.test.ts` | Known issue STE-3745: a hinge limit can jump far past its angle when a ragdoll presses it (the `ragdoll-pile` page reports up to about 20°). Slider limits since 2026-12-29. Rapier's guide documents limits for prismatic joints; its declarations add them to revolute joints (`UnitImpulseJoint.setLimits`) |
| Multibody (reduced-coordinate) joints ([joint constraints][r-jc]) | **no** | — | |

### Collision detection and events

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| CCD, swept and soft ([rigid bodies][r-rb-ccd], [soft CCD][r-rb-solver]) | **opt-in** | `World.create({ ccd })`, `world.ccd`, `ccdDynamic`, `src/lib/world.ts`; `tests-gpu/ccd.gpu.test.ts`, `tests-gpu/ccd-dynamic.gpu.test.ts` | Speculative contacts for fast dynamic bodies against fixed shapes; `ccdDynamic` adds dynamic pairs. Not covered: hull against a fixed hull, large rotation within a step, a moving fixed mesh (treated as still). Known issue STE-3746: at 60 Hz a fast box can tumble through a wall (120 Hz holds) |
| Sensors ([colliders][r-col-type]) | **yes** | Body option `sensor`, `Body.setSensor`, `src/lib/world.ts`; `tests-gpu/world-sensors.gpu.test.ts`, `tests-gpu/sensors.gpu.test.ts` | Not a compound; not with SDF or a custom collision backend |
| Collision groups ([colliders][r-col-groups]) | **yes** | Body options `group`, `collidesWith`, `Body.setCollisionGroups`, `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` ("collision groups: a body only meets the groups it collides with (and so do rays)") | 32-bit membership and 32-bit mask per body (Rapier packs 16 + 16 into 32 bits). Jointed bodies never collide with each other; Rapier can choose |
| Solver groups ([colliders][r-col-groups]) | **no** | — | A sensor is the nearest thing: detected, no response |
| Contact and intersection filter hooks ([physics hooks][r-hooks]) | **no** | — | |
| Collision (start/stop) events ([events][r-events]) | **partial** | `World.onContact`, body options `reportContacts` and `minContactImpulse`, `src/lib/world.ts`, `ImpactFilter` in `src/lib/contacts.ts`; `tests-gpu/lib.gpu.test.ts` ("contact events: a reporting box landing begins once …"), `tests-gpu/contact-event-order.gpu.test.ts`, `tests-gpu/contact-min-impulse.gpu.test.ts` | Begin/end with point, normal and the begin step's impulse, filtered on the GPU and delivered with the next readback, a frame or two late; bounded, with loss counters (`droppedContactEvents`). Rapier drains them after each step. Opt-in since STE-3288 (2026-12-10): `minContactImpulse` holds back begins below a threshold (N·s), with their ends, on the host |
| Intersection (sensor) events ([colliders][r-col-type]) | **partial** | Same path as contact events; `tests-gpu/world-sensors.gpu.test.ts` | Asynchronous, as above |
| Contact force events ([events][r-events]) | **partial** | `World.onContactForce`, `Body.contactForceThreshold` in `src/lib/world.ts`, `FORCE_WGSL` in `src/lib/contacts.ts`, `tests-gpu/contact-force.gpu.test.ts` (2027-01-01, STE-3333) | One positive normal load per solved rigid pair and step meeting either body's threshold. Bounded, async, per body. Friction, unsolved sleeping pairs, sensors and particle endpoints excluded. [Lifecycle and units](API.md#contact-forces-and-event-lifecycle) |

### Bodies and simulation

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| Sleeping ([rigid bodies][r-rb-sleep]) | **opt-in** | `World.create({ sleep: true })`, `Body.sleeping`, `Body.wake`, `Body.allowSleep`, `src/lib/world.ts`, `src/avbd3d/ref/sleep.ts`; `tests-gpu/world-sleeping.gpu.test.ts` | Whole islands; a World with every island asleep encodes no step. Refused with fixed storage and with SDF collisions |
| Kinematic bodies, position- and velocity-based ([rigid bodies][r-rb-type]) | **partial** | `Body.moveTo` and `Body.set({ velocity, angularVelocity })` on a fixed body, `Target.drive`, `src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts` ("a fixed body moved each step (moveTo) carries what rests on it"), `tests-gpu/kinematic-mesh.gpu.test.ts` | No separate kinematic type: a fixed body you move. Heightfields cannot move; `ccd` treats a moving fixed mesh as still |
| Axis locks ([rigid bodies][r-rb-lock]) | **no** | — | |
| Restitution and combine rules ([colliders][r-col-rest]) | **partial** | `BodyOptions.restitution` and World options `restitutionCombine` and `frictionCombine`, `src/lib/world.ts`, `src/avbd3d/gpu/restitution.ts`, `src/avbd3d/ref/restitution.ts`, `src/avbd3d/gpu/wgsl-friction-combine.ts`, `src/avbd3d/ref/friction-combine.ts`; `tests-gpu/restitution.gpu.test.ts`, `tests/restitution.test.ts`, `tests-gpu/friction-combine.gpu.test.ts`, `tests/friction-combine-variant.test.ts`, `tests/friction-combine-ref.test.ts` | One rule per World for each, not per pair as in Rapier. Restitution since 2026-12-29 (average by default; min, multiply, max), for impacts above 1 m/s between rigid bodies; not against particles or SDF collisions. Friction since STE-3288 (2026-12-10; geometric mean by default). Known issue STE-3744: impacts rebound about 3 % with no restitution |
| Damping ([rigid bodies][r-rb-damp]) | **yes** | Body option `damping`, `Body.setDamping`, `src/lib/world.ts`; `tests-gpu/damping.gpu.test.ts` | Standard and SDF built-in integrators |
| Gravity scale ([rigid bodies][r-rb-grav]) | **yes** | Body option `gravityScale`, `Body.setGravityScale`, `src/lib/world.ts`; `tests-gpu/gravity-scale.gpu.test.ts` | |
| Kinematic character controller ([controllers][r-cc]) | **yes** | `CharacterController`, `src/lib/character.ts`; `tests/walking-character.test.ts`, `tests-gpu/walking-character.gpu.test.ts` | Since 2026-12-29. Slopes, steps, snapping to the ground, sliding, moving and turning floors, pushing and weight on loose bodies. A capsule only; works from a query snapshot, so a step or more behind the GPU |
| Vehicle and PID controllers ([controllers][r-cc]) | **no** | — (a car from sliders and hinges: `examples/car-scene.ts`) | Rapier: `createVehicleController`, `createPidController` in `dist/pipeline/world.d.ts` |
| Debug render ([debug render][r-debug]) | **yes** | `DebugColliders`, `src/lib/debug-colliders.ts`; `tests/debug-colliders.test.ts` (vertices per shape, a body moved, added and removed, dispose) | Since 2026-12-10 (STE-3288). A `THREE.LineSegments` you add to the scene, not vertex and colour arrays: every shape, one colour, posed from the last readback (no readback of its own), so it lags by what the reads lag; Rapier's is the current state. Not checked in a browser |

### Scene queries

Rapier answers synchronously on the current state. three-avbd answers on the GPU asynchronously, or
synchronously on the CPU over a `QuerySnapshot`: a copy of the bodies taken at a readback, a frame or
more old. Every query row is **partial** for that reason.

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| Ray cast ([scene queries][r-q-ray]) | **partial** | `World.raycast`, `World.raycasts` (GPU, nearest hit, up to 65,535 rays a call), `QuerySnapshot.raycast`, `raycastAll`, `src/lib/world.ts`, `src/lib/query-snapshot.ts`; `tests-gpu/lib.gpu.test.ts` ("raycasts find the nearest body …"), `tests-gpu/query-snapshot.gpu.test.ts` ("rays agree with the GPU raycast at the same step …") | Async on the GPU, or on a stale snapshot |
| Shape cast ([scene queries][r-q-shape]) | **partial** | `QuerySnapshot.sweep`, `src/lib/query-snapshot.ts`; `tests/query-snapshot.test.ts`, `tests/query-snapshot-capsule.test.ts` | Spheres and capsules only (`SweepShape`); on the snapshot |
| Point projection ([scene queries][r-q-point]) | **partial** | `QuerySnapshot.closestPoint`, `src/lib/query-snapshot.ts`; `tests/query-snapshot.test.ts`, `tests/query-snapshot-compound.test.ts` | On the snapshot |
| Intersection test ([scene queries][r-q-inter]) | **partial** | `QuerySnapshot.overlap` (sphere, box, capsule), `src/lib/query-snapshot.ts`; `tests/query-snapshot.test.ts` | On the snapshot. `three-avbd/queries` also answers synchronously against static meshes alone (`src/lib/queries.ts`, `tests/static-queries.test.ts`) |

### Snapshots, serialization and determinism

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| Snapshot save/restore ([serialization][r-ser]) | **partial** | `World.save`, `World.restore`, `World.encodeSnapshot`/`decodeSnapshot`, `src/lib/world.ts`, `src/lib/snapshot.ts`; `tests-gpu/world-snapshot.gpu.test.ts` (piles with sleep, ragdolls, broken joints, a flag in wind, compounds on terrain resume bit-identically), `tests/world-snapshot.test.ts` | A snapshot restores only into a World rebuilt with the same options and structure; Rapier's `World.restoreSnapshot` builds the World from the bytes. The structure itself can be written as a JSON scene spec (`World.describe`, `World.load`, `src/lib/describe.ts`; `tests/world-describe.test.ts`), which refuses what it cannot hold: SDF collisions, pools, tets, triangle self-contact, among others |
| Determinism on one machine ([determinism][r-det]) | **partial** | `tests-gpu/world-snapshot.gpu.test.ts`, `tests-gpu/contact-event-order.gpu.test.ts` (20 runs deliver events in one order); [FINDINGS 8o](FINDINGS.md#2026-09-25--stage-8o-deterministic-gpu-steps-same-device) | Bit-identical on one device only with fixed storage that never grows, and, since the Unreleased default `clashFallback: 'parallel'`, only when the colouring leaves no clash: pass `clashFallback: 'serial'` for runs that must repeat ([FINDINGS](FINDINGS.md), 2026-12-09, "Edge–edge self-contact runs that do not repeat"). The `World` probe [WORLD_DETERMINISM.md](WORLD_DETERMINISM.md) records no hardware run |
| Determinism across machines ([determinism][r-det]) | **no** | — | f32 on different GPUs and drivers. Rapier's guide calls its JS build "fully cross-platform deterministic"; the pinned package's README says the default build is deterministic on one machine and the `-deterministic` builds guarantee cross-platform runs |

### Soft bodies (new in Rapier's 0.21 guide)

Rapier 0.21's guide has a [soft bodies][r-soft] page: ropes, cloth, tetrahedral bodies with
volume-preserving, corotational or Neo-Hookean cells, an FEM solver, shape matching, self-contacts,
attachment to rigid bodies, skinning, plasticity and tearing. **Deformables are no longer something
only three-avbd has**; the differences are the GPU, scale and the method (section 2). The guide does
not say whether Rapier's soft bodies run on the CPU or GPU, and no Rapier soft body has been measured
here.

| Rapier 0.21 feature | three-avbd | Evidence (source; test) | Notes |
|---|---|---|---|
| Cloth ([soft bodies][r-soft-create]) | **yes** | `World.addCloth`, `src/lib/cloth.ts`; `tests-gpu/cloth.gpu.test.ts` | Distance or bending elements, painted stiffness, strain limits, aerodynamics |
| Ropes ([soft bodies][r-soft-create]) | **yes** | `World.addParticles` + `World.addDistanceConstraints`, `src/lib/particles.ts`, `src/lib/world.ts`; `tests-gpu/distance.gpu.test.ts`, `tests-gpu/rope-field.gpu.test.ts` | No bending or twist element for a rope; rods are a proposal ([RODS_DESIGN.md](RODS_DESIGN.md)) |
| Volumetric (tetrahedral) bodies, FEM, shape matching ([soft bodies][r-soft-keep]) | **partial** | `World.addTets`, `latticeTets`, `snhParameters`, `src/lib/world.ts`, `src/avbd3d/ref/tet.ts`; `tests-gpu/tet.gpu.test.ts` | One cell model, Stable Neo-Hookean, solved by AVBD (no linear-system FEM, no shape matching). Contact is a sphere at each particle, not the surface. No scene-spec element yet |
| Self-contacts ([soft bodies][r-soft-self]) | **opt-in** | `World.setSelfCollision` (particle spheres), `World.setSelfContact` and `addCloth({ selfContact: 'triangles' })` (vertex–triangle and edge–edge), `src/lib/world.ts`; `tests-gpu/self-collision.gpu.test.ts`, `tests-gpu/mesh-contact.gpu.test.ts` | Folded stacks still end with crossings ([FINDINGS](FINDINGS.md), 2026-12-09 entries, STE-3691). Edge–edge runs repeat only under `clashFallback: 'serial'` |
| Pinning and attaching to rigid bodies ([soft bodies][r-soft-attach]) | **yes** | `World.attach` (to a `Target`, a `Body`, a point or a skin), `World.pinParticle`, `src/lib/world.ts`, `src/lib/particles.ts`; `tests-gpu/world-pins.gpu.test.ts`, `tests-gpu/flag-pole.gpu.test.ts` | Two-way with bodies (the flag moves its pole and the pole the flag) |
| Skinning and deformable colliders ([soft bodies][r-soft-skin]) | **partial** | `ClothMesh`, `TetMesh` draw the solver's own surface (`src/lib/mesh.ts`); `SkeletonBinding` pins particles through a skinned mesh's weights (`src/lib/skeleton-binding.ts`; `tests-gpu/skeleton-binding.gpu.test.ts`) | No embedding of a separate render mesh or cage in a soft body |
| Plasticity and tearing ([soft bodies][r-soft-tear]) | **no** | — | For soft bodies. Rigid joints can yield and tear (section 2) |

### Counts

| Status | Rows |
|---|---|
| yes | 14 |
| partial | 22 |
| opt-in | 3 |
| no | 13 |
| **total** | **52** |

Without the extra rows (round and other shapes, generic and multibody joints, axis locks, restitution,
damping, gravity scale, vehicle and PID controllers, debug render, and the soft-body table), 35 rows:
8 yes, 17 partial, 2 opt-in, 8 no.

## 2. What three-avbd has that Rapier 0.21 does not, or does differently

The gallery is `/examples/` in a dev server (`pnpm dev`) or the hosted showcase, which may lag `main`; the page and the
catalogue id (`src/gallery/catalog.ts`) are given for each. Pages marked "not yet checked in a browser"
in the catalogue say so on the page.

| Feature | three-avbd | Rapier 0.21 | Gallery (catalogue id → page) |
|---|---|---|---|
| Rigid bodies solved on the GPU, tens to hundreds of thousands at once | WebGPU AVBD solver (`src/avbd3d/gpu/`) | CPU (WASM); the compat build is single-threaded | `paper-3d` → `/index.html?scene=Brick%20Ring%20(110k)`; `scale-3d`; `showcase-scale` → `/examples/showcase-scale.html` |
| Drawing straight from the solver's buffers | `BodyMesh`, `ParticleMesh`, `ClothMesh`, `TetMesh` (`src/lib/mesh.ts`) | Copy poses into your meshes each frame | `showcase-scale`, `flag-field`, `rope-field` |
| Breakable joints | `breakForce`, `breakOnPull`, `onBreak` (`src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts`) | None in the 0.21 declarations | `joints-3d` → `/index.html?scene=Breakable`; `basic-world` → `/examples/basic.html` |
| Plastic joints that bend, keep the bend and tear | `yieldForce`, `yieldTorque`, `breakBend`, and `World.create({ joints: { hardening } })` (`src/lib/world.ts`; `tests-gpu/lib.gpu.test.ts`, `tests-gpu/hold-yield.gpu.test.ts`) | Plasticity for soft bodies only | `joints-3d` → `/index.html?scene=Plastic%20Beam` |
| Swing-twist cone limits on ball joints | `swingTwist` (`src/avbd3d/ref/swing-twist.ts`; `tests-gpu/swing-twist.gpu.test.ts`) | The guide documents no spherical limits; `SphericalImpulseJoint` has no `setLimits` in the declarations | `ragdoll-pile` → `/examples/ragdoll-pile.html` |
| Non-convex dynamic bodies through signed distance fields (**experimental**) | `three-avbd/sdf` ([SDF_WORLD.md](SDF_WORLD.md); `tests-gpu/sdf-world.gpu.test.ts`, `tests-gpu/sdf-nonconvex.gpu.test.ts`) | No SDF shape; non-convex through trimeshes or decomposition | `sdf-playground` → `/sdf.html`; `sdf-gear-train` → `/sdf-gears.html`; `sdf-released` → `/sdf-released.html`; `sdf-gear`, `sdf-hollow`, `sdf-from-mesh` → `/examples/sdf-*.html`; `interlocking-pair` (Rapier counterpart on the same page pair) |
| Deformables on the GPU beside rigid bodies: cloth, ropes, particles, tet soft bodies | `addCloth`, `addParticles`, `addDistanceConstraints`, `addBending`, `addTets` | **Has soft bodies** (section 1); not GPU-documented, not measured here | `flag-field`, `garment-crowd`, `cloth-pile`, `ragdoll-cloth`, `rope-field`, `rope`, `particle-sheet`, `flag-pole`, `jelly-pour` → `/examples/<id>.html` |
| Self-contact (opt-in) | Particle-sphere self-collision; vertex–triangle and edge–edge self-contact | Has `setSelfContacts` | `self-contact` → `/examples/self-contact.html` (vertex–triangle and edge–edge, off and with the `'directional'` pad); `cloth-pile` (particle spheres); `nedo-twist` shows where vertex-only self-collision fails |
| Wind on cloth | Aerodynamic triangles pushed by `World.wind` (`addAero`; `tests-gpu/aero.gpu.test.ts`) | Not in the guide | `flag-field` → `/examples/flag-field.html` |
| Three.js skeleton binding | `World.bindSkeleton`: collision proxies on bones and particles pinned through skin weights (`src/lib/skeleton-binding.ts`) | Skins its own soft bodies; no Three.js skeleton input | `cape-crowd`, `garment-crowd` |
| VBD and AVBD paper scenes | The paper's large 3D scenes; the 2D demo ported; Fig. 2 and Fig. 4 with a switch to plain VBD (CPU reference) | — | `paper-3d`, `paintings-3d`, `contacts-2d`, `joints-2d`, `scale-2d`, `paper-cases` → `/examples/paper-cases.html`, `results` → `/results.html` |
| NeDO comparisons | Scenes rebuilt from NeDO's examples and NeDO-Web-Sim's benchmark; a same-device bench (section 3) | — | `nedo-sheets`, `nedo-beams`, `nedo-squishy`, `nedo-twist`, `nedo-web-sim` → `/examples/<id>.html` |
| Fixed-storage body pools | `three-avbd/pool`: acquire and release with no new GPU buffers or pipelines (`tests-gpu/pool.gpu.test.ts`) | Handles; no equivalent | `body-pool` → `/examples/body-pool.html` |
| Human-readable scene files | `World.load`, `World.describe` (JSON scene spec, [SCENE_SPEC.md](SCENE_SPEC.md)) | Binary snapshots only | `scene-file` → `/examples/scene-file.html` |
| Colliders cooked from a mesh | `three-avbd/cook`: a box, sphere, capsule or hull from a triangle mesh, with a report | `convexHull` from points | `cooked-props` → `/examples/cooked-props.html` |
| Pre-cut destruction (example code, no library fracture) | Thousands of hull bodies from a Voronoi cut written in the example, loose or glued by breakable fixed joints (`breakForce`) | Not in the guide | `marble-collapse` → `/examples/marble-collapse.html` (1,000 to 10,000 cells, beside the same number of boxes) |

Where Rapier is ahead within these rows: its soft bodies have more cell models, an FEM solver, shape
matching, tearing and render-mesh embedding; three-avbd's tet bodies collide by particle spheres.

## 3. Performance

Every number is from one machine, an **Apple M4 Max** (the dev machine), headless Node with Dawn. Nothing
is claimed for the M1 or the GTX 1080 targets, for Chrome, or for rendered frame time. No benchmark was
run for this page.

**Against Rapier**: [COMPARISON §3, "Rerun on current main — 2026-12-08"](COMPARISON.md#rerun-on-current-main--2026-12-08),
raw rows in [measurements/rapier-rerun-2026-12-08.json](measurements/rapier-rerun-2026-12-08.json).

- **Where Rapier wins**: small scenes (100–1k bodies) at the same quality (100-body grid 0.17 against
  1.37 ms/step; 100-sphere stack 0.35 against 1.40), and far cheaper at rest with sleeping (0.12 ms at
  1k); jointed chains, the heavy stack and analytic motion are more accurate per iteration; Rapier
  settles the heavy stack and meets the contact target on the impact train, three-avbd does not.
- **Where three-avbd wins**: at 10k resting bodies with sleep on in both (0.57 against 1.05 ms on the
  grid); only three-avbd settles the 1k pile to the contact target (margin 0.001); scale: 9k ring about
  1.8 against 57 ms, 110k ring 9–12 against 1,124 ms, **with both engines missing the contact target, so
  no ratio is quoted**. A 1000:1 chain at low iteration counts; only three-avbd's `ccd` catches the
  rotating blade.
- **Caveats recorded there, all of which apply**:
  - **GPU load the lock cannot see.** The quiet-GPU lock sees only other agents' Node GPU work, not the
    desktop. Chunks B–D (the 110k ring, piles, joints, CCD and events) ran on a busier GPU; a control
    rerun read the 9k ring at 2.35 ms against 1.79, and the GPU was 61–62 % busy with none of this work
    running. Those three-avbd times may read up to about 30 % high.
  - **The 110k ring**: 11.8 ms/step in the 5-run recheck; chunk A, earlier the same day, read 8.6–9.0
    over 4 runs before it was cut off, kept only in its log.
  - Rapier is the non-SIMD compat build on one CPU core.
  - Times are serialized step latency (batches of 10, each waited for), not pipelined throughput or
    rendered frame time.
  - Equal iteration counts are not equal work or accuracy.
  - Not measured: rendered frame time, retained GPU bytes, `World`-level costs (a quiescent sleeping
    World, readback pacing). Capsules, hinges, compounds and meshes are not compared: the Rapier
    backend builds only boxes, spheres and ball joints.
  - The earlier tables below the rerun in COMPARISON §3 are history, superseded by it.

**Against NeDO-Web-Sim** (a GPU deformable solver, not Rapier): [FINDINGS, 2026-12-08, "NeDO-Web-Sim
beside us"](FINDINGS.md), raw rows in
[measurements/nedo-bench-2026-12-08.json](measurements/nedo-bench-2026-12-08.json); their v0.3.0
(`444eb53`) unmodified, our library at `4da2baf`, one library per process on one device, 1/300 s and 5
iterations on both sides.

| Scene, pipelined ms/step (GPU ms p50) | theirs fp32 | theirs f16 | theirs fp32, no self-contact | ours |
|---|---|---|---|---|
| 10K hanging cloth | 5.16 (5.47) | 3.01 (3.32) | 3.75 (3.74) | 1.65 (1.64), self-collision on |
| Squishy ball (6,000 tets) | 1.62 (1.49) | 1.66 (1.56) | 0.96 (0.94) | 1.86 (1.23), no self-contact |

- **Where they win**: the ball is 13 % faster pipelined on their side, and closer to the physics: it
  lands on time and 7 mm into the plane (ours 2 steps late, 11 mm), and is nearly still at 2 s (0.03 J
  against our 0.65 J). Their barrier keeps the cloth within 1 mm of the plane; our particles sink 8–11 mm.
- **Where we win**: the cloth is about 3× faster than their fp32 and 1.8× faster than their f16, with
  self-contact on both sides; their pinned corners' edges stretch to 15 times their length, ours to about 5.
- **Caveats recorded there**: our self-collision is particle spheres, theirs vertex–triangle and
  edge–edge; our ball has no self-contact (their no-self-contact arm, 0.96, is the closer match); an
  iteration is not the same unit in the two solvers; frame-paced and encode times are Node numbers, not
  browser numbers (about 1.7 µs per WebGPU call); our ball's pipelined time above its frame-paced time is
  unexplained; their contact counts disagree with their README. The GPU quiet lock was held throughout,
  but the entry records no desktop-load control rerun of the kind COMPARISON §3 has. No Chrome numbers:
  no approved runner exists (STE-3373).

## 4. Cheap gaps

Rapier features three-avbd lacks that look like a day or less each. Estimates from reading the code,
not commitments; those marked done have since been implemented. Anything that changes a default needs its own
revertable PR, and `src/avbd2d/ref/` and the 3D reference stay faithful (new behaviour opt-in).

1. **Cylinder and cone colliders as hulls**: done 2026-12-10 (STE-3288): `World.addCylinder` and
   `World.addCone`, faceted hulls through `addHull`'s path; the Shapes rows above are now **partial**.
   Approximate (a faceted hull), and they inherit the hull limits (device buffer).
2. **Debug render helper**: done 2026-12-10 (STE-3288), `DebugColliders` (`src/lib/debug-colliders.ts`, docs/API.md
   "Debug render"). The cooked-props page keeps its own preview: it draws the colliders as surfaces from the GPU
   buffer with no readback, which the helper does not replace.
3. **A begin-impulse threshold on contact events**: done (2026-12-10, STE-3288) as the opt-in body option
   `minContactImpulse`, filtered on the host as events are delivered (no GPU change, no new readback). It answers
   "how hard did it land". STE-3333 added a separate per-step normal load report on 2027-01-01.
4. **Friction combine rule**: done (2026-12-10, STE-3288) as the opt-in World option `frictionCombine` ('geometric'
   by default; 'min', 'max', 'average', 'multiply'). The mean turned out to be computed at twelve GPU sites
   (narrowphase, geometry path, compounds, mesh contact, SDF bridge, release-sliding-anchors) and three reference
   ones (manifold, self-contact, SDF), all rewritten by the rule; the default compiles main's modules unchanged.

Not cheap, for the record: rope and generic joints, motors on ball joints, axis locks,
solver groups and filter hooks, synchronous queries on the current state, a
snapshot that rebuilds a World by itself, cross-device determinism, and soft-body tearing.

[r-col-create]: https://rapier.rs/docs/user_guides/javascript/colliders#creation-and-insertion
[r-col-overview]: https://rapier.rs/docs/user_guides/javascript/colliders#overview
[r-col-convex]: https://rapier.rs/docs/user_guides/javascript/colliders#convex-meshes
[r-col-trimesh]: https://rapier.rs/docs/user_guides/javascript/colliders#triangle-mesh
[r-col-height]: https://rapier.rs/docs/user_guides/javascript/colliders#heightfields
[r-col-round]: https://rapier.rs/docs/user_guides/javascript/colliders#round-shapes
[r-col-type]: https://rapier.rs/docs/user_guides/javascript/colliders#collider-type
[r-col-groups]: https://rapier.rs/docs/user_guides/javascript/colliders#collision-groups-and-solver-groups
[r-col-rest]: https://rapier.rs/docs/user_guides/javascript/colliders#restitution
[r-j-fixed]: https://rapier.rs/docs/user_guides/javascript/joints#fixed-joint
[r-j-rev]: https://rapier.rs/docs/user_guides/javascript/joints#revolute-joint
[r-j-pri]: https://rapier.rs/docs/user_guides/javascript/joints#prismatic-joint
[r-j-sph]: https://rapier.rs/docs/user_guides/javascript/joints#spherical-joint
[r-j-motor]: https://rapier.rs/docs/user_guides/javascript/joints#joint-motors
[r-jc]: https://rapier.rs/docs/user_guides/javascript/joint_constraints
[r-rb-ccd]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#continuous-collision-detection
[r-rb-solver]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#solver-settings
[r-rb-sleep]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#sleeping
[r-rb-type]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#rigid-body-type
[r-rb-lock]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#locking-translationsrotations
[r-rb-damp]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#damping
[r-rb-grav]: https://rapier.rs/docs/user_guides/javascript/rigid_bodies#gravity
[r-hooks]: https://rapier.rs/docs/user_guides/javascript/advanced_collision_detection_js#physics-hooks
[r-events]: https://rapier.rs/docs/user_guides/javascript/advanced_collision_detection_js#collision-and-contact-force-events
[r-cc]: https://rapier.rs/docs/user_guides/javascript/character_controller
[r-q-ray]: https://rapier.rs/docs/user_guides/javascript/scene_queries#ray-casting
[r-q-shape]: https://rapier.rs/docs/user_guides/javascript/scene_queries#shape-casting
[r-q-point]: https://rapier.rs/docs/user_guides/javascript/scene_queries#point-projection
[r-q-inter]: https://rapier.rs/docs/user_guides/javascript/scene_queries#intersection-test
[r-ser]: https://rapier.rs/docs/user_guides/javascript/serialization
[r-det]: https://rapier.rs/docs/user_guides/javascript/determinism
[r-debug]: https://rapier.rs/docs/user_guides/javascript/debug_render
[r-soft]: https://rapier.rs/docs/user_guides/javascript/soft_bodies
[r-soft-create]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#creation-and-insertion
[r-soft-keep]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#keeping-the-body-together
[r-soft-self]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#self-contacts
[r-soft-attach]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#attaching-a-rigid-body-to-a-particle
[r-soft-skin]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#deformable-colliders-and-skinning
[r-soft-tear]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#plasticity-and-tearing
[r-soft-root]: https://rapier.rs/docs/user_guides/javascript/soft_bodies#the-root-body
