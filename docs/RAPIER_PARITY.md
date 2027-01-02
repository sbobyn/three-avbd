# Rapier parity: audit and plan (STE-3787)

Written 2026-12-11 for [STE-3787](https://linear.app/sbobyn/issue/STE-3787). Research and planning only: no
library code, test or page changed, nothing was built, installed or run in a browser.

| | |
|---|---|
| Rapier source | `dimforge/rapier` at `475caa3` (2026-10-10, "Release bevy_rapier v0.37.0"), workspace version **0.36.1** (`Cargo.toml`), shallow clone read outside this repository. Since 0.36 the JavaScript bindings live in that repository under `bindings/typescript` (the old `dimforge/rapier.js` README says so); their CHANGELOG's latest entry is **JS 0.21.0** (2026-09-24), which binds Rust 0.36.0. |
| Rapier pinned here | `@dimforge/rapier3d-compat` **0.21.0** (`package.json`), used by the harness and the comparison pages. So the JavaScript API this repository already runs is the same generation as the source read. |
| three-avbd source | `origin/main` at `e89d1455` (2026-12-11, #459). |
| Builds on | [COVERAGE.md](COVERAGE.md) (2026-12-10, checks three-avbd against Rapier's 0.21 JavaScript guide, with tests per row), [COMPARISON.md](COMPARISON.md), [FEATURE_PARITY_ROADMAP.md](FEATURE_PARITY_ROADMAP.md) (2026-11-10 work packages and Linear keys). This page extends COVERAGE.md from the JavaScript guide to the Rust source, the demo list and the controllers; where the two disagree, the newer source read here wins and the row says so. |
| Method | Rapier claims cite a file under the Rapier repository root (`src/…`, `examples3d/…`, `website/…`). three-avbd claims cite `src/lib/…` symbols, `docs/API.md` sections and tests on main. A row is **Have** only where the three-avbd feature does what the Rapier one does, not where a name matches. "Not verified" marks what could not be checked by reading. |

Status words: **Have**, **Partial** (what is missing is stated), **Missing**, **N/A** (why is stated).

## Contents

1. [Rapier feature inventory](#1-rapier-feature-inventory)
2. [Parity table](#2-parity-table)
3. [Rapier's website demos](#3-rapiers-website-demos)
4. [Proposed API for the gaps](#4-proposed-api-for-the-gaps)
5. [Engine speed-ups](#5-engine-speed-ups)
6. [Plan](#6-plan)
7. [Decisions for the owner](#7-decisions-for-the-owner)
8. [Not verified](#8-not-verified)

---

## 1. Rapier feature inventory

Rapier is a CPU rigid-body engine (Rust, with WASM/JS, C, Python and Bevy bindings in `bindings/`), 2D and 3D,
f32 and f64 builds, built on the `parry` geometry crate. Since 0.36.0 (2026-09-24) it also simulates soft bodies.

### 1.1 Rigid bodies

Source: `src/dynamics/rigid_body.rs` (`RigidBodyBuilder`), `src/dynamics/rigid_body_components.rs`.

| Feature | What it does |
|---|---|
| Body types | `Dynamic`, `Fixed`, `KinematicPositionBased` (user sets the next pose; Rapier derives the velocity), `KinematicVelocityBased` (user sets the velocity), and since 0.36 `SoftFrame` (internal proxy of a soft-body cluster) (`RigidBodyType`). |
| Pose and velocity | `translation`, `rotation`, `pose`, `linvel`, `angvel`; teleport setters; `set_next_kinematic_*` for kinematics. |
| Forces | `add_force`, `add_torque`, `add_force_at_point`, impulses; user forces persist until reset (CHANGELOG 0.33). |
| Damping | `linear_damping`, `angular_damping`: `v ← v / (1 + dt·d)` (`RigidBodyVelocity::apply_damping`). |
| Gravity scale | `gravity_scale`. |
| Dominance | `dominance_group` in [-127, 127]: in a contact the higher group acts as infinite mass (`website/docs/user_guides/templates/rigid_body_dominance.mdx`). |
| Locked axes | `lock_translations`, `lock_rotations`, `enabled_translations(x,y,z)`, `enabled_rotations(x,y,z)`, `locked_axes(mask)`. |
| Extra solver work | `additional_solver_iterations` (whole extra substeps for the body's constraint-connected component, CHANGELOG 0.35.0-beta.0) and `additional_pgs_iterations` (0.36). |
| CCD flags | `ccd_enabled` (a "bullet": swept against kinematic and dynamic bodies too); `soft_ccd_prediction` (speculative distance); `allow_fast_rotation` (lifts the ~45°/step angular cap). |
| Sleeping | `can_sleep`, `sleeping`, `wake_up`, `sleep()`; thresholds `normalized_linear_threshold` 0.05 (at the farthest point) and `time_until_sleep` 0.5 s (CHANGELOG 0.35.0-beta.0). |
| Mass | `additional_mass`, `additional_mass_properties` (mass, centre of mass, principal inertia and its frame); colliders add `density`/`mass`/`mass_properties`. |
| Other | `enabled`, `gyroscopic_forces_enabled`, `user_data`; velocities capped each substep at `max_linear_velocity` (default 400 units/s) and ~45° rotation per step (CHANGELOG 0.35.0-beta.0). |

### 1.2 Colliders and shapes

Source: `src/geometry/collider.rs` (`ColliderBuilder`), `src/geometry/collider_components.rs`.

| Feature | What it does |
|---|---|
| Primitive shapes | `ball`, `cuboid`, `capsule_x/y/z`, `capsule_from_endpoints`, `cylinder`, `cone`, `segment`, `triangle`, `halfspace` (infinite plane). |
| Round shapes | `round_cuboid`, `round_cylinder`, `round_cone`, `round_triangle`, `round_convex_hull`, `round_convex_mesh`, `round_convex_polyline`, `round_convex_decomposition`: the shape grown by a border radius. |
| Convex | `convex_hull` (from points), `convex_mesh` (given faces), `convex_polyline` (2D), `convex_decomposition(_with_params)` (VHACD into a compound of hulls). |
| Concave | `trimesh`, `trimesh_with_flags` (e.g. `FIX_INTERNAL_EDGES`, `DEFORMABLE`), `converted_trimesh`, `heightfield`, `heightfield_with_flags`, `polyline`, `polyline_with_flags`, `oriented_polyline` (2D, one-sided). Trimeshes may be on dynamic bodies. |
| Voxels | `voxels`, `voxels_from_points`, `voxelized_mesh` (parry voxel maps, large-map storage since 0.30). |
| Compound | `compound(Vec<(Pose, SharedShape)>)`; also any number of colliders on one body, each with `position_wrt_parent`. |
| Sensor | `sensor(true)`: detects, no response; intersection events. |
| Mass | `density` (default 1), `mass`, `mass_properties`. |
| Material | `friction`, `restitution`, each with a combine rule: `Average`, `Min`, `Multiply`, `Max`, `ClampedSum`, `GeometricMean` (`src/dynamics/coefficient_combine_rule.rs`; the higher-priority rule of the pair wins). |
| Filtering | `collision_groups` and `solver_groups` (`InteractionGroups`: 32-bit memberships and filter, test mode `And` or `Or`, CHANGELOG 0.31); `active_collision_types` (which body-type pairs collide: dynamic–dynamic, dynamic–kinematic, kinematic–fixed, …). The broad phase skips group-filtered pairs and same-body pairs (0.35). |
| Events and hooks flags | `active_events` (`COLLISION_EVENTS`, `CONTACT_FORCE_EVENTS`), `contact_force_event_threshold`, `active_hooks` (`FILTER_CONTACT_PAIRS`, `FILTER_INTERSECTION_PAIR`, `MODIFY_SOLVER_CONTACTS`). |
| Contact skin | `contact_skin`: the collider acts as if grown by this thickness (gap at rest; helps thin trimeshes). |
| Other | `enabled`, `user_data`, shape replacement at runtime (`examples3d/debug_shape_modification3.rs`). |

### 1.3 Joints

Source: `src/dynamics/joint/`.

| Joint | Degrees of freedom and options |
|---|---|
| Fixed | All six locked. |
| Revolute | One rotation; limits (any range on the circle since 0.35, not limited to (-π, π)); motor. |
| Prismatic | One translation; limits; motor. |
| Spherical (3D) | Three rotations; per-axis angular limits and motors (`spherical_joint.rs`: `set_limits`, `motor_position`). |
| Rope | Maximum distance (`max_distance`), with a motor/spring on it (`rope_joint.rs`). |
| Spring | `rest_length`, stiffness, damping, `spring_model` (`spring_joint.rs`). |
| Pin-slot | Translation along one axis plus rotations (Godot's groove joint), 2D and 3D (`pin_slot_joint.rs`). |
| Generic | `GenericJoint`: two local frames, `locked_axes`, `limit_axes`, `motor_axes`, `coupled_axes` over `LinX..AngZ`; per-axis `limits` and `motors` (`generic_joint.rs`). Every typed joint is a preset of it. |
| Motors | Per axis: `motor_velocity(target, factor)`, `motor_position(target, stiffness, damping)`, `motor_max_force`; model `AccelerationBased` (default, gains scale with mass) or `ForceBased` (`motor_model.rs`). |
| Softness and contacts | Per-joint `softness` (`SpringCoefficients`, CHANGELOG 0.31); `contacts_enabled` per joint (default: bodies keep colliding); `set_enabled`; `ImpulseJointSet::set_bodies` rewires a joint (0.33). |
| Multibody joints | Reduced-coordinate articulations (`multibody_joint/`): Featherstone-style links, joint motors and limits, inverse kinematics (`multibody_ik.rs`), per-DoF armature, springs and holonomic DoF coupling (0.34). Loaders: `rapier3d-urdf`, `rapier3d-mjcf` (MuJoCo XML, 0.33). |

### 1.4 Events, hooks and contact access

Source: `src/pipeline/event_handler.rs`, `src/pipeline/physics_hooks.rs`, `src/geometry/mod.rs`.

| Feature | What it does |
|---|---|
| Collision events | `CollisionEvent::Started/Stopped(c1, c2, flags)`, flags `SENSOR`, `REMOVED`; delivered in the step. |
| Contact force events | `ContactForceEvent` when a pair's total force exceeds the collider's threshold; `started` marks the first step above it (0.35). |
| Physics hooks | `filter_contact_pair` (veto or set solver flags per pair), `filter_intersection_pair`, `modify_solver_contacts` (edit points, normal, friction, restitution, tangent velocity per manifold; `ContactModificationContext`). |
| One-way platforms | `ModifiableManifold::update_as_oneway_platform(allowed_normal, allowed_angle)` used from `modify_solver_contacts` (`examples3d/one_way_platforms3.rs`). |
| Contact graph access | `NarrowPhase::contact_pair`, `contact_pairs_with`, `intersection_pair`; manifolds, points, impulses (`ContactPair::manifolds()`); JS `world.contactPairsWith`, `contactPair`, `intersectionPair`. |
| Soft-body tear events | `SoftBodyTearEvent` (0.36). |

### 1.5 Scene queries

Source: `src/pipeline/query_pipeline.rs`; `website/docs/user_guides/templates/scene_queries*.mdx`.

| Feature | What it does |
|---|---|
| Rays | `cast_ray` (first hit), `cast_ray_and_get_normal`, `intersect_ray` (all hits through a callback). |
| Shape casts | `cast_shape` (any shape, linear, with options), `cast_shape_nonlinear` (with rotation). |
| Points | `project_point`, `project_point_and_get_feature` (honours `max_dist` since 0.33), `intersect_point`. |
| Shapes and boxes | `intersect_shape`, `intersect_aabb_conservative`. |
| Filters | `QueryFilter`: flags `EXCLUDE_FIXED/KINEMATIC/DYNAMIC`, `EXCLUDE_SENSORS/SOLIDS`, `ONLY_*`; `groups`; `exclude_collider`, `exclude_rigid_body`; `predicate` closure. |
| Model | Synchronous on the current state. The query pipeline is a view of the broad-phase BVH (`broad_phase.as_query_pipeline()`, 0.27); no separate update. |

### 1.6 Controllers

Source: `src/control/`.

| Controller | What it does |
|---|---|
| Kinematic character controller | `KinematicCharacterController { up, offset, slide, autostep: { max_height, min_width, include_dynamic_bodies }, max_slope_climb_angle, min_slope_slide_angle, snap_to_ground, normal_nudge_factor }`; `move_shape(dt, queries, shape, pose, desired, events)` returns `{ translation, grounded, is_sliding_down_slope }` from iterated shape casts; `solve_character_collision_impulses` pushes dynamic bodies it touched (fixed in 0.36 for compound characters). Not a body type: the user applies the translation to a kinematic body. |
| Ray-cast vehicle | `DynamicRayCastVehicleController`: chassis rigid body plus wheels that are rays (`add_wheel(connection, direction, axle, rest_length, radius, tuning)`); per wheel suspension stiffness, compression and relaxation damping, travel, max force, friction slip, side friction stiffness; inputs `engine_force`, `steering`, `brake`; `update_vehicle(dt, …)` casts the rays and applies impulses; braking friction bounded since 0.35. |
| Jointed vehicle | Not a controller: `examples3d/vehicle_joints3.rs` builds a car from joints (below, §4.6). |
| PID / PD | `PidController`, `PdController`: velocity corrections that drive a body to a target pose, per-axis mask, integral reset (`pid_controller.rs`). |

### 1.7 Simulation core

| Area | Rapier | Source |
|---|---|---|
| Solver | Soft-TGS: each step runs `num_solver_iterations` substeps (default 4), each with `num_internal_pgs_iterations` (1) and `num_internal_stabilization_iterations` (1); soft contact springs (`contact_softness`, stiffer `static_contact_softness` against fixed bodies); warm starting (`warmstart_coefficient` 1; `warmstart_joints` off); friction only in the relax pass by default (`friction_in_bias_pass`); 3D simplified friction model by default (0.29); optional 2×2 `block-solver` for contact pairs (default in 2D). | `src/dynamics/integration_parameters.rs` |
| Contacts | Speculative: `normalized_prediction_distance` 0.02, `normalized_allowed_linear_error` 0.005, `normalized_max_corrective_velocity` 3.0 (0.35 defaults); restitution applied as an end-of-step pass (0.35). | same |
| Broad phase | Incremental BVH (parry), SAH re-insertion of moved leaves, partial refit, periodic optimisation; near-zero per-step cost for large static sets (0.35). | `src/geometry/broad_phase_bvh/mod.rs` |
| Narrow phase | Persistent contact graph; persistent manifolds; `contact_recycling` (reuse resting contacts within `normalized_contact_recycle_distance` 0.05); `contact_clustering` (merge parallel-normal manifolds of composite shapes for the solver); manifold reduction. | `src/geometry/narrow_phase/`, `contact_clustering.rs`, `manifold_reduction.rs` |
| Islands and sleeping | Persistent islands with eager merges and bounded local splits; an island sleeps and wakes as a unit; sleep judged on displacement (0.35). | `src/dynamics/island_manager/` |
| Parallelism | Contacts coloured so same-colour constraints touch disjoint bodies, SIMD-packed per colour (4 lanes, 8 with `simd8`); staged multithreaded solver within one island (`parallel`). | `src/dynamics/solver/staged_island_solver/` |
| CCD | Sweep-based time of impact; every fast dynamic body is swept against fixed colliders automatically; `ccd_enabled` bodies also against kinematic and dynamic; poses clamped to first impact, velocities left to speculative contacts; `max_ccd_substeps` (default 1, 0 disables). | `src/dynamics/ccd/`, `rigid_body_ccd.mdx` |
| Robustness | NaN/∞ quarantine: offending bodies and colliders rolled back, disabled and reported (0.35). | `src/pipeline/physics_pipeline/quarantine.rs` |
| Determinism | Same machine by default; cross-platform with `enhanced-determinism` (also with `parallel`; not with `simd8`). The WASM/JS build is documented as fully cross-platform deterministic. | `determinism.mdx` |
| Serialization | Every structure is serde-serializable; JS `world.takeSnapshot()` / `World.restoreSnapshot`; 0.36 snapshots do not load older ones. | `serialization.mdx`, CHANGELOG 0.36 |
| Debug render | `DebugRenderPipeline` with modes and styles (colliders, joints, contacts, AABBs, sleep-eligible tint since 0.35, pseudo-normals 0.36); JS `world.debugRender()` returns vertex and colour arrays. | `src/pipeline/debug_render_pipeline/` |
| Collision without dynamics | `CollisionPipeline`; `PhysicsWorld::detect_collisions` (0.36). | `src/pipeline/collision_pipeline.rs` |
| Counters | Per-stage timers and counts (`src/counters/`; JS `timingStep`, `timingBroadPhase`, …). | |
| Convenience | `PhysicsWorld` bundles every set and pipeline (0.33). | `src/pipeline/physics_world.rs` |
| 2D and 3D | Same API in `rapier2d` and `rapier3d` (and `-f64`). | `crates/` |

### 1.8 Soft bodies (0.36, new)

`SoftBodySet`, `SoftBodyBuilder`: ropes, cloth, triangle meshes, volumes, simulated with rigid bodies, contacts and
joints; plasticity, tearing and cutting with `SoftBodyTearEvent`; clusters (rigid proxies that joints and colliders
attach to); deformable colliders bound to a soft body; an experimental FEM solver behind the `fem` feature (the npm
builds enable it). CHANGELOG 0.36.0; `website/docs/user_guides/templates/soft_bod*.mdx`. **Deformables are no longer
something only three-avbd has** (COVERAGE.md reached the same conclusion from the JS guide).

### 1.9 Changes in the last year not covered above

From `CHANGELOG.md`, 0.29 (2025-09) to 0.36.1 (2026-10): the velocity solver rework (up to 25 % faster, 0.29); the
BVH broad phase replacing hierarchical SAP and the ephemeral query pipeline (0.27–0.28); glam math types (0.32);
Python and C bindings (0.33, 0.36); `no_std` (0.33); always-on SIMD via `wide` (0.35); `unsync-callbacks` for
thread-affine JS callbacks (0.35); `solver-bounds-checks` (0.35); `GeometricMean` combine rule and
`ContactForceEvent::started` (0.35); the testbed moved from Bevy to kiss3d (0.32) and is compiled to WASM for the
website (§3); a step with `dt == 0` only applies user changes (0.36).

---

## 2. Parity table

Against `origin/main` `e89d1455`. Evidence is the three-avbd API or file; tests are named where COVERAGE.md or the
source gives one.

### 2.1 Bodies

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 1 | Dynamic and fixed bodies | `addBox`, … with `fixed` | Have | `BodyOptions.fixed`, `src/lib/world.ts` |
| 2 | Kinematic, position-based | A fixed body moved with `Body.moveTo` | Partial | No body type of its own; a heightfield cannot move. `tests-gpu/kinematic-mesh.gpu.test.ts` (moveTo, `set({ velocity })`, carrying what rests on it) |
| 3 | Kinematic, velocity-based | A fixed body given `set({ velocity, angularVelocity })` keeps moving | Partial | As row 2. COVERAGE.md "Kinematic bodies" |
| 4 | Enable / disable | `Body.setEnabled`, `reset` | Have | [BODY_LIFECYCLE.md](BODY_LIFECYCLE.md) |
| 5 | Forces, torques, impulses, at a point | `applyForce`, `applyTorque`, `applyImpulse(impulse, point?)`, `applyAngularImpulse`, `clearForces` | Have | `Body`, `src/lib/world.ts` |
| 6 | Linear and angular damping | `damping: { linear, angular }` | Have | `v ← v·exp(−d·dt)` against Rapier's `v/(1+d·dt)`: equal to first order, they differ when `d·dt` is large. `tests-gpu/damping.gpu.test.ts` |
| 7 | Gravity scale | `gravityScale`, `setGravityScale` | Have | `tests-gpu/gravity-scale.gpu.test.ts` |
| 8 | Dominance groups | — | Missing | |
| 9 | Locked translation and rotation axes | — | Missing | No option in `BodyOptions` |
| 10 | Additional solver iterations per body / island | World-level `iterations`, `particleIterations` only | Missing | |
| 11 | Per-body CCD (bullet) | World-level `ccd: true \| { minSpeed }`, `ccdDynamic` | Partial | No per-body flag; not on by default; speculative contacts only, no motion clamping. `tests-gpu/ccd.gpu.test.ts` |
| 12 | Soft-CCD prediction per body | — | Missing | `ccd.minSpeed` is World-wide |
| 13 | Sleeping controls | `WorldOptions.sleep`, `Body.allowSleep`, `Body.wake`, `Body.sleeping` | Partial | Opt-in per World; thresholds per World (`SleepParams`), not per body; no forced `sleep()`; refused with fixed storage and SDF. API.md "Island sleeping" |
| 14 | Mass, centre of mass, inertia frame, additional mass | `density`, `massProperties: { mass, moments }` | Partial | Principal moments only, body frame must be the principal frame; compounds compose a centre of mass; no explicit offset or inertia frame on one shape, no additional mass |
| 15 | Gyroscopic forces | Integrated; `gyroscopicMidpoint`, `exactSpin` opt-ins | Partial | World options, not per body. API.md "Gyroscopic midpoint", "Exact spin" |
| 16 | Velocity caps, `allow_fast_rotation` | `stability.trustRegion` (opt-in), `stability.updateGuard` (on) | Partial | Same purpose, other mechanism: a per-step rotation/translation bound, not a velocity cap. API.md "Trust region" |
| 17 | `user_data` | The `Body` handle is a JS object with a lifetime `id` | N/A | Keep a `Map` keyed by `body.id` or by handle; nothing to port |

### 2.2 Colliders and shapes

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 18 | Ball, cuboid | `addSphere`, `addBox` | Have | |
| 19 | Capsule | `addCapsule({ radius, halfLength })` | Partial | Capsule–hull pairs are never collided (`capabilities.capsuleHullCollisions: false`) |
| 20 | Cylinder, cone | `addCylinder`, `addCone` | Partial | Faceted hulls (≤16 and ≤31 sides), not round; hull limits apply. `tests-gpu/round-hulls.gpu.test.ts` |
| 21 | Convex hull, convex mesh | `addHull({ points \| shape })` | Partial | ≤ 32 vertices (`MAX_HULL_VERTICES`); native hull collision needs a ninth storage buffer per stage, else bounding box |
| 22 | Round shapes (border radius) | — | Missing | |
| 23 | Segment, triangle | — | Missing | |
| 24 | Polyline (3D and 2D), one-sided polyline | — | Missing | |
| 25 | Half-space | — | Missing | A large fixed box does the job |
| 26 | Triangle mesh | `addStaticMesh(geometry)` | Partial | Fixed only (may be moved as a fixed body); no dynamic triangle mesh |
| 27 | Heightfield | `addHeightfield` | Partial | Immovable; holes supported |
| 28 | Voxels | — | Missing | |
| 29 | Compound, several colliders per body | `addCompound({ parts })` | Partial | ≤ 16 box/sphere/capsule/hull parts; a compound pair collides its 4 deepest part pairs; parts fixed at creation (no attach/detach later) |
| 30 | Convex decomposition | `three-avbd/cook` | Partial | `cook` turns a mesh into one box, sphere, capsule or hull, not a decomposition into many hulls |
| 31 | Shape change at runtime | — | Missing | Remove and add again |
| 32 | Sensors | `sensor`, `setSensor` | Have | Not on compounds, meshes, SDF or custom collision. `tests-gpu/world-sensors.gpu.test.ts` |
| 33 | Friction and its combine rule | `friction`; World `frictionCombine` | Partial | One rule per World (`'geometric' \| 'min' \| 'max' \| 'average' \| 'multiply'`), not per collider; no `ClampedSum` |
| 34 | Restitution and its combine rule | — | Missing | Research failed its height gate ([RESTITUTION_DESIGN.md](RESTITUTION_DESIGN.md) §16); G2 [STE-3329](https://linear.app/sbobyn/issue/STE-3329) Backlog |
| 35 | Collision groups | `group`, `collidesWith`, `setCollisionGroups` | Have | 32/32 bits, AND test only (Rapier also has OR) |
| 36 | Solver groups | — | Missing | |
| 37 | Active collision types (kinematic–fixed, …) | — | Missing | Not verified which body-type pairs three-avbd collides besides fixed–fixed (none) |
| 38 | Per-collider event flags | `reportContacts`, `minContactImpulse` per body | Partial | Per body, not per collider part |
| 39 | Contact skin | — | Missing | `contactMargin` is a resting depth, not a skin |
| 40 | Collider enable separate from body | — | Missing | Enable is per body |

### 2.3 Joints

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 41 | Fixed | `addJoint` (`type: 'fixed'`) | Have | Plus breakable and plastic (§2.8) |
| 42 | Spherical | `type: 'ball'`, `swingTwist` limits | Partial | Swing cone and twist limits; no motors on a ball joint |
| 43 | Revolute | `type: 'hinge'`, `axisA`, `limits`, `motor` | Have | Limits must lie in (-π, π) per side (Rapier allows any range since 0.35); known issue STE-3745 (a limit can jump under a ragdoll's load; opt-in `alignHinges` and `limitFloor` address parts of it, API.md). `tests-gpu/world-hinge.gpu.test.ts` |
| 44 | Prismatic | — | Missing | K4 [STE-3339](https://linear.app/sbobyn/issue/STE-3339) Backlog |
| 45 | Rope (maximum distance) | — | Missing | Particle ropes are a different thing |
| 46 | Spring joint | `addSpring({ stiffness, rest })` | Partial | No damping (K0 [STE-3335](https://linear.app/sbobyn/issue/STE-3335)) |
| 47 | Pin-slot | — | Missing | |
| 48 | Generic joint (axis masks, per-axis limits and motors, coupling) | — | Missing | |
| 49 | Motors: velocity, position, PD, max force | `HingeMotor` (velocity; position, hard or PD) | Partial | Hinges only; torque-based only (no acceleration-based model). `tests-gpu/hinge-servo.gpu.test.ts` |
| 50 | Per-joint softness | Joints are hard; World `joints: { alpha, … }` tuning | Partial | No per-joint compliance except a separate spring |
| 51 | Contacts between jointed bodies | Never collide | Partial | No `contacts_enabled` choice (`Joint` "Let go of the two bodies (they collide with each other again)") |
| 52 | Joint enable/disable, rewire | `Joint.remove` | Missing | Remove and add again |
| 53 | Joint force readout | `world.readJoints()`, `joint.force` | Have | Async |
| 54 | Multibody (reduced-coordinate) joints, IK, armature, DoF coupling | — | N/A | A different solver formulation (Featherstone-style) beside the maximal-coordinate one; AVBD is maximal-coordinate. Recommend not planned (§7) |
| 55 | URDF / MJCF loaders | — | N/A | Robotics content; depends on row 54 |

### 2.4 Events, hooks and contact access

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 56 | Collision start/stop events | `onContact` with `reportContacts` | Partial | Begin/end with point, normal and the begin's impulse, delivered at the next readback; bounded with loss counters (`droppedContactEvents`) |
| 57 | Sensor intersection events | Same path | Partial | Async as above |
| 58 | Contact force events | — | Missing | G6 [STE-3333](https://linear.app/sbobyn/issue/STE-3333) Backlog. `minContactImpulse` filters begins only |
| 59 | Pair filter hooks | Groups; jointed bodies excluded | Missing | No per-pair rule or callback |
| 60 | Contact modification hook | — | Missing | Friction, restitution, normal or tangent velocity per pair |
| 61 | One-way platforms | — | Missing | |
| 62 | Contact graph access (pairs, manifolds, impulses) | — | Missing | No World API lists a body's current contacts or their impulses; only `onContact` begin/end events |

### 2.5 Scene queries

three-avbd answers either asynchronously on the GPU or synchronously on the CPU over a `QuerySnapshot` taken at a
readback, a frame or more old. Every row is at best Partial for that reason.

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 63 | Ray cast, first hit with normal | `world.raycast(s)` (GPU, async, ≤ 65,535 rays), `QuerySnapshot.raycast` | Partial | Async or stale; GPU path is brute force rays × bodies |
| 64 | All ray hits | `QuerySnapshot.raycastAll` | Partial | Stale |
| 65 | Shape cast, linear | `QuerySnapshot.sweep` | Partial | Sphere and capsule only; translation only; stale |
| 66 | Shape cast, nonlinear | — | Missing | |
| 67 | Point projection, point intersection | `QuerySnapshot.closestPoint` (`inside`) | Partial | Stale |
| 68 | Shape intersection | `QuerySnapshot.overlap` (sphere, box, capsule) | Partial | Stale; no hull query shape |
| 69 | AABB query | — | Partial | `overlap` with a box approximates it |
| 70 | Query filters | `collidesWith`, `ignore` (≤ 16 bodies on the GPU path) | Partial | No body-type flags, sensor/solid flags or predicate |
| 71 | Static-only synchronous queries | `three-avbd/queries` against static meshes | Have | Independent of the World (`src/lib/queries.ts`) |

### 2.6 Controllers

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 72 | Kinematic character controller | — | Missing | Pieces exist: `QuerySnapshot.sweep` (capsule), `moveTo` |
| 73 | Ray-cast vehicle | — | Missing | |
| 74 | PID / PD controllers | Hinge position motors only | Missing | Nothing drives a free body to a pose |

### 2.7 Simulation, tooling and platform

| # | Rapier feature | three-avbd | Status | Evidence / what is missing |
|---|---|---|---|---|
| 75 | CCD | `ccd`, `ccdDynamic`, turn checks | Partial | Opt-in; speculative contacts, no sweep/clamp; Rapier's fixed-body sweep is always on. `tests-gpu/ccd.gpu.test.ts` |
| 76 | Sleeping and islands | GPU island sleeping | Partial | Opt-in per World (row 13) |
| 77 | Solver settings | `dt`, `iterations`, `params.alpha/betaLin/betaAng/gamma`, `contactMargin` | Have | Different method: AVBD iterations, not TGS substeps; Rapier's softness/warm-start knobs have no direct counterpart |
| 78 | NaN quarantine with a report | `stability.updateGuard` (on) | Partial | Keeps buffers finite; does not disable or report the offending body |
| 79 | Snapshots | `save`, `restore`, `encodeSnapshot`, `decodeSnapshot` | Partial | Restores only into a World built with the same options and structure. `tests-gpu/world-snapshot.gpu.test.ts` |
| 80 | Determinism, same machine | Bit-identical runs | Partial | Runs repeat only with `clashFallback: 'serial'` where colours clash (`CHANGELOG.md`, #387 entry) |
| 81 | Determinism, cross-platform | — | Missing | f32 on different GPUs and drivers; not expected to come |
| 82 | Debug render | `DebugColliders` | Have | A `LineSegments` posed from the last readback; no joints, contacts or AABBs |
| 83 | Collision detection without stepping | — | Missing | |
| 84 | Per-stage counters and timings | `contactStorage`, `sleepStats`, `solver.skippedSteps`; GPU timestamps in scripts | Partial | No public per-stage timing API |
| 85 | `PhysicsWorld` convenience | `World` | Have | |
| 86 | Multiple worlds | Several `World`s | Have | Each owns its buffers; not verified on one shared device at scale |
| 87 | Parallel / SIMD CPU solver | GPU | N/A | Different execution model |
| 88 | 2D | `src/avbd2d` reference and GPU solver, 2D playground | Partial | No public 2D `World` |
| 89 | Soft bodies: cloth, ropes, volumes | `addCloth`, `addParticles` + distances, `addTets` | Partial | One cell model (Stable Neo-Hookean), particle-sphere contact for tets, no FEM/shape matching (COVERAGE.md) |
| 90 | Soft plasticity, tearing, cutting, tear events | — | Missing | Rigid joints yield and tear instead |
| 91 | Soft clusters and deformable colliders | `attach`, `ClothMesh`, `TetMesh`, `SkeletonBinding` | Partial | No render-mesh embedding |

### 2.8 Counts

| Status | Rows |
|---|---|
| Have | 16: 1, 4, 5, 6, 7, 18, 32, 35, 41, 43, 53, 71, 77, 82, 85, 86 |
| Partial | 39: 2, 3, 11, 13, 14, 15, 16, 19, 20, 21, 26, 27, 29, 30, 33, 38, 42, 46, 49, 50, 51, 56, 57, 63, 64, 65, 67, 68, 69, 70, 75, 76, 78, 79, 80, 84, 88, 89, 91 |
| Missing | 32: 8, 9, 10, 12, 22, 23, 24, 25, 28, 31, 34, 36, 37, 39, 40, 44, 45, 47, 48, 52, 58, 59, 60, 61, 62, 66, 72, 73, 74, 81, 83, 90 |
| N/A | 4: 17, 54, 55, 87 |
| **Total** | **91** |

"Have" here is stricter than COVERAGE.md's "yes" (13 of 52 rows against Rapier's JavaScript guide): this table adds
Rust-only features (solver groups, active collision types, contact skin, dominance, extra iterations, pin-slot and
generic joints, hooks, soft-body tearing) that the guide does not list.

### 2.9 What three-avbd has that Rapier does not

Checked against the Rapier source at `475caa3`, not only the JS guide.

- **GPU scale.** Rigid bodies solved on the GPU; the 110k brick ring steps in 9–12 ms against Rapier's 1,124 ms on one
  CPU thread, with both missing the contact target ([COMPARISON.md §3](COMPARISON.md#3-performance)).
  Rapier's own multithreaded build was not measured.
- **Zero-copy drawing.** `BodyMesh`, `ClothMesh`, `TetMesh` draw from the solver's buffers.
- **Breakable joints** (`breakForce`, `breakOnPull`, `breakTorque`, `onBreak`) and **plastic joints** (`yieldForce`,
  `yieldTorque`, `breakBend`, `joints.hardening`). Rapier has no joint break threshold in the source read
  (`src/dynamics/joint/`); it has plasticity and tearing for soft bodies only.
- **Hard constraints at high stiffness ratios** without substep counts: the AVBD method; measured where it helps and
  where it does not in COMPARISON.md (three-avbd better on the 1000:1 chain at 4 iterations, Rapier more accurate at
  matched cost on chains and the heavy stack).
- **Non-convex dynamic bodies through SDFs** (experimental, `three-avbd/sdf`).
- **GPU deformables beside rigid bodies at scale** (cloth, ropes, tets, wind, skeleton binding). Rapier has soft bodies
  since 0.36, on the CPU; they were not measured here.
- **Fixed-storage body pools**, **human-readable scene files** (`World.load`, `describe`).

---

## 3. Rapier's website demos

### 3.1 What the website runs

`website/src/pages/demos.js` at `475caa3` shows two entries, "3D Demos" and "2D Demos", each the whole Rust example
suite (`all_examples3`, `all_examples2`) compiled to WASM by `website/scripts/build-demos.sh`, rendered with wgpu on
WebGPU, with its own example picker. So the website's demo list is the list in `examples3d/all_examples3.rs` and
`examples2d/all_examples2.rs`, minus the entries `#[cfg(not(target_arch = "wasm32"))]` excludes (they load files from
disk). **Not verified:** that the live rapier.rs/demos page was built from this commit; it was not opened.

- **3D:** 114 entries, 107 on the web (excluded: Convex decomposition, Dynamic trimeshes, Soft trimeshes, URDF, MJCF,
  Mujoco Menagerie, Deserialize).
- **2D:** 88 entries, 86 on the web (excluded: Trimesh, Soft letters).
- The older JavaScript testbed (`bindings/typescript/testbed3d/src/index.ts`, 21 demos; `testbed2d`, 12 demos), whose
  build sits in `website/static/demos3d` and `demos2d`, is a subset of the same scenes (§3.4).

### 3.2 How the table was made

The rows come from the two lists above. The parameter column is the first numeric `let` bindings of each example's
source (counts, sizes); body counts follow from them (for example `stress_tests/boxes3.rs`: `num = 10`, three nested
loops, 1,000 boxes). "Rapier features used" was found by scanning each source file for builder calls (shapes, joint
builders, `sensor(true)`, `collision_groups`, `ccd_enabled`, `restitution(`, kinematic types, motors, limits, …);
commented-out lines were skipped and three opt-in toggles (`run_impulse_joints`, the angular-limits demos' multibody
switch, `use_articulations = false`) were honoured. A scan can miss a feature used through a helper, and
`ColliderBuilder::new(SharedShape…)` is reported as a custom shape to check. Several colliders on one body (Compound
and Multi-collider body stress tests) map to `addCompound`.

"What running it on three-avbd needs":

- **Runs on the World API today:** every feature it uses exists. It does not mean the scene has been built.
- **Runs, approximated:** it uses a feature three-avbd has in a different form: faceted cylinders and cones, async
  events, opt-in sleep or CCD, soft bodies of another model, a custom shape to check.
- **Blocked:** a missing feature is named.
- **2D rows:** three-avbd has no public 2D World; see §3.5.

### 3.3 The demos

Summary for 3D (114 entries): **35** run on the World API today, **53** run approximated, **22** are blocked, **4** are
not applicable (URDF, MJCF and Mujoco Menagerie robot loaders; Deserialize). What blocks the 22 (a demo can need
several): multibody joints (6), generic joints (5), prismatic joints (5), restitution (2), character controller and
PID (2), rope joint (2), physics hooks / one-way platforms (1), axis locks (1), voxels (1), contact skin (1), triangle
shape (1), ray-cast vehicle (1), convex decomposition (1).

Corrections to the scan, by reading: **Convex decomposition** (not on web) needs mesh files and a decomposition into
several hulls, which `cook` does not do (Partial). **Deserialize** (not on web) loads a Rapier snapshot file (N/A). **Multi-collider body** is one body with several colliders: `addCompound`.
**Rope Joints** attaches a character to a rope; its blocker is the rope joint, the controller is incidental.

#### 3D (`examples3d/all_examples3.rs`, 114 entries)

| Group | Demo | Source file | Parameters (first constants in the source) | Rapier features used | Existing three-avbd coverage | What running it on three-avbd needs |
|---|---|---|---|---|---|---|
| Collisions | Fountain | `fountain3` | rad=0.5, ground_size=40.0, ground_height=2.1, step_id=0usize | add/remove, box, cone (faceted), round cylinder (faceted) | — | Runs, approximated: cone (faceted), round cylinder (faceted) |
| Collisions | Primitives | `primitives3` | ground_size=100.1, ground_height=2.1, num=8, rad=1.0 | ball, box, capsule, cone (faceted), round cylinder (faceted) | `tests-gpu/round-hulls.gpu.test.ts` (faceted) | Runs, approximated: cone (faceted), round cylinder (faceted) |
| Collisions | Keva tower | `keva3` | ground_size=50.0, ground_height=0.1, block_height=0.0, num_blocks_built=0 | box | none (plank tower proposed in DEMO_REFERENCES) | Runs on the World API today |
| Collisions | Newton cradle | `newton_cradle3` | radius=0.5, n=5 | ball, ball joint, restitution | none | Blocked: restitution |
| Collisions | Domino | `domino3` | ground_size=200.1, ground_height=0.1, num=4000, width=1.0, thickness=0.1, curr_angle=0.0 | box | none | Runs on the World API today |
| Collisions | Platform | `platform3` | ground_size=10.0, ground_height=0.1, num=6, rad=0.2, step_id=0usize | box, kinematic | `moveTo` platform tests (`tests-gpu/lib.gpu.test.ts`) | Runs on the World API today |
| Collisions | Sensor | `sensor3` | ground_size=10.1, ground_height=0.1, num=10, rad=0.2, y=3.0 | ball, box, events (async), sensor | `tests-gpu/world-sensors.gpu.test.ts` | Runs, approximated: events (async) |
| Collisions | Compound | `compound3` | ground_size=50.0, ground_height=0.1, num=8, numy=15, rad=0.2 | box, compound | `examples/compounds.html` | Runs on the World API today |
| Collisions | Convex decomposition (not on web) | `convex_decomposition3` | loads mesh files | convex decomposition (VHACD) into compound hulls | `three-avbd/cook` (one primitive per mesh) | Blocked: convex decomposition (`cook` makes one hull, not several); mesh assets |
| Collisions | Convex polyhedron | `convex_polyhedron3` | ground_size=40.0, ground_height=0.1, num=5, scale=2.0, border_rad=0.1 | box, round hull | `tests-gpu/hulls.gpu.test.ts` | Runs, approximated: round hull |
| Collisions | TriMesh | `trimesh3` | nsubdivs=20, num=8, rad=1.0 | ball, box, capsule, compound, cone (faceted), round cylinder (faceted), static trimesh | `examples/kinematic-meshes.html`, `examples/terrain.html` | Runs, approximated: cone (faceted), round cylinder (faceted) |
| Collisions | Dynamic trimeshes (not on web) | `dynamic_trimesh3` | nsubdivs=100, num_duplications=4, shift_y=8.0f32, shift_xz=9.0f32 | contact skin, custom shape (SharedShape) | — | Blocked: contact skin |
| Collisions | Heightfield | `heightfield3` | nsubdivs=20, num=8, rad=1.0 | ball, box, capsule, compound, cone (faceted), heightfield, round cylinder (faceted) | `examples/terrain.html` | Runs, approximated: cone (faceted), round cylinder (faceted) |
| Collisions | Voxels | `voxels3` | num_duplications=1, shift=7.0f32, n=200, nik=30, ball_radius=0.5 | CCD (opt-in), ball, box, capsule, cone (faceted), custom shape (SharedShape), cylinder (faceted), groups, queries (async/snapshot), voxels | — | Blocked: voxels |
| Collisions | Collision groups | `collision_groups3` | ground_size=5.0, ground_height=0.1, num=8, rad=0.1, centery=2.5 | box, groups | `tests-gpu/lib.gpu.test.ts` (groups) | Runs on the World API today |
| Collisions | One-way platforms | `one_way_platforms3` | step_id=0usize | box, gravity scale, hooks, one-way hook | — | Blocked: hooks, one-way hook |
| Dynamics | Locked rotations | `locked_rotations3` | ground_size=5.0, ground_height=0.1 | axis locks, box, capsule | — | Blocked: axis locks |
| Dynamics | Restitution | `restitution3` | ground_size=20., ground_height=1.0, num=10, rad=0.5 | ball, box, restitution | — | Blocked: restitution |
| Dynamics | Damping | `damping3` | num=10, rad=0.2 | box, damping | `tests-gpu/damping.gpu.test.ts` | Runs on the World API today |
| Dynamics | Gyroscopic | `gyroscopic3` | — | compound, gravity scale, gyroscopic | `tests` gyroscopic midpoint (opt-in) | Runs on the World API today |
| Dynamics | CCD | `ccd3` | k=0, ground_size=50.0, ground_height=0.1, num_z=8, num_x=5 | CCD (opt-in), ball, box, events (async), sensor | comparison `impact-*`, `tests-gpu/ccd.gpu.test.ts` | Runs, approximated: CCD (opt-in), events (async) |
| Joints | Impulse Joints | `joints3` | rad=0.4, shift=2.0, rad=0.4, shift=2.0, rad=0.4, shift=2.0 | ball, ball joint, box, capsule, fixed joint, generic joint, limits, motor, prismatic joint, revolute joint | playground `Rope`, `Bridge`; `examples/ragdoll-pile.html` (hinges) | Blocked: generic joint, prismatic joint |
| Joints | Multibody Joints | `joints3` | rad=0.4, shift=2.0, rad=0.4, shift=2.0, rad=0.4, shift=2.0 | ball, ball joint, box, capsule, fixed joint, generic joint, limits, motor, multibody, prismatic joint, revolute joint | — | Blocked: generic joint, multibody, prismatic joint |
| Joints | Rope Joints | `rope_joints3` | ground_size=0.75, ground_height=0.1, rad=0.04 | PID, ball, box, character controller, kinematic, rope joint | — | Blocked: PID, character controller, rope joint |
| Joints | Spring Joints | `spring_joints3` | num=30, radius=0.5 | ball, box, sleep (opt-in), spring (no damping) joint | playground `Spring`, `Spring Ratio` | Runs, approximated: sleep (opt-in), spring (no damping) joint |
| Joints | Joint Motor Position | `joint_motor_position3` | step_id=0usize | box, limits, motor, revolute joint, sleep (opt-in) | — | Runs, approximated: sleep (opt-in) |
| Joints | Inverse kinematics | `inverse_kinematics3` | ground_size=0.2, ground_height=0.01, num_segments=10 | ball joint, box, multibody, sensor, sleep (opt-in) | — | Blocked: multibody |
| Soft | Soft bodies | `soft_bodies3` | n=24 | ball, box, soft bodies | `examples/nedo-squishy.html`, `jelly-pour.html` | Runs, approximated: soft bodies |
| Soft | Cloth | `soft_cloth3` | n=40 | ball, box, soft bodies | `examples/cloth-pile.html`, `tablecloth.html` | Runs, approximated: soft bodies |
| Soft | Jelly | `soft_jelly3` | t=0.0 | ball, box, gravity scale, sleep (opt-in), soft bodies | `examples/jelly-pour.html` | Runs, approximated: sleep (opt-in), soft bodies |
| Soft | Soft joints | `soft_joints3` | t=0.0 | ball, ball joint, box, capsule, cylinder (faceted), fixed joint, generic joint, groups, kinematic, limits, motor, multibody, prismatic joint, revolute joint, rope joint, soft bodies, spring (no damping) joint | — | Blocked: generic joint, multibody, prismatic joint, rope joint |
| Soft | Cluster meshes | `soft_meshes3` | — | ball, box, sensor, soft bodies, static trimesh | — | Runs, approximated: soft bodies |
| Soft | Deformable trimeshes | `soft_surface3` | n=20, x0=-2.0 | ball, box, capsule, soft bodies | — | Runs, approximated: soft bodies |
| Soft | Soft pile | `soft_pile3` | half=5.0, k=0usize | ball, box, soft bodies | `examples/jelly-pour.html` | Runs, approximated: soft bodies |
| Soft | Thin features | `soft_thin_features3` | n=26 | ball, box, capsule, soft bodies | — | Runs, approximated: soft bodies |
| Soft | Cloth stress | `soft_cloth_stress3` | slope=0.5, t=0.0 | ball, box, soft bodies | — | Runs, approximated: soft bodies |
| Soft | Plasticity | `soft_plasticity3` | t=0.0, period=3.0, depth=1.0 | ball, box, kinematic, soft bodies | — | Runs, approximated: soft bodies |
| Soft | Tearing | `soft_tearing3` | n=40usize, min_piece=6, t=0.0 | ball, box, events (async), soft bodies | — | Runs, approximated: events (async), soft bodies |
| Soft | Dancing dress | `soft_dress3` | t=0.0 | ball, box, capsule, kinematic, soft bodies | — | Runs, approximated: soft bodies |
| Soft | Soft FEM | `soft_fem3` | — | box, soft bodies | — | Runs, approximated: soft bodies |
| Soft | Soft trimeshes (not on web) | `soft_trimesh3` | nsubdivs=100, shift_y=8.0f32, shift_xz=9.0f32, total_cells=0, total_bodies=0, cells=0 | add/remove, ball, box, custom shape (SharedShape), soft bodies | — | Runs, approximated: custom shape (SharedShape), soft bodies |
| Controls | Character controller | `character_controller3` | scale=1.0, ground_size=5.0, ground_height=0.1, num=8, rad=0.1, stair_width=1.0 | CCD (opt-in), PID, box, capsule, character controller, gravity scale, heightfield, kinematic, limits, revolute joint | — | Blocked: PID, character controller |
| Controls | Vehicle controller | `vehicle_controller3` | ground_size=5.0, ground_height=0.1, hw=0.3, hh=0.15, num=8, rad=0.1 | box, heightfield, ray-cast vehicle | — | Blocked: ray-cast vehicle |
| Controls | Vehicle joints | `vehicle_joints3` | nsubdivs=100, suspension_height=0.12, drive_strength=1.0, wheel_radius=0.28, thrust=0.0, steering=0.0 | ball, box, cylinder (faceted), generic joint, groups, heightfield, limits, motor, revolute joint, sensor | — | Blocked: generic joint |
| Robotics | URDF (not on web) | `urdf3` | — | — | — | N/A (robot loaders, multibody) |
| Robotics | MJCF (not on web) | `mjcf3` | — | — | — | N/A (robot loaders, multibody) |
| Robotics | Mujoco Menagerie (not on web) | `mujoco_menagerie3` | — | ball, box, groups, multibody | — | N/A (robot loaders, multibody) |
| Debug | Angular limits | `debug_angular_limits3` | spacing=4.0 | ball, box, damping, limits, motor, revolute joint, sleep (opt-in) | — | Runs, approximated: sleep (opt-in) |
| Debug | Multibody joints | `debug_articulations3` | rad=0.4, shift=1.0 | ball joint, box, capsule, multibody | — | Blocked: multibody |
| Debug | Add/rm collider | `debug_add_remove_collider3` | ground_size=3.0, ground_height=0.1, ball_rad=0.1 | add/remove, ball, box | `examples/body-lifecycle.html` | Runs on the World API today |
| Debug | Multi-collider body | `debug_multi_collider_body3` | — | box | — | Runs on the World API today (several colliders on one body → `addCompound`) |
| Debug | Big colliders | `debug_big_colliders3` | curr_y=0.0, curr_width=10_000.0 | box, custom shape (SharedShape) | — | Runs, approximated: custom shape (SharedShape) |
| Debug | Boxes | `debug_boxes3` | ground_size=100.1, ground_height=0.1 | box, sleep (opt-in) | comparison `rest-grid-*`, `pile-*`; playground `Box Pile` | Runs, approximated: sleep (opt-in) |
| Debug | Balls | `debug_balls3` | num_j=10, num_ik=10, rad=0.5 | ball, sleep (opt-in) | comparison `sphere-pile-*` | Runs, approximated: sleep (opt-in) |
| Debug | Disabled | `debug_disabled3` | rad=0.5, ground_size=10.1, ground_height=2.1, step_id=0usize | box | `tests-gpu` lifecycle (`setEnabled`) | Runs on the World API today |
| Debug | Two cubes | `debug_two_cubes3` | — | box | — | Runs on the World API today |
| Debug | Pop | `debug_pop3` | ground_size=10.0, ground_height=10.0 | box, sleep (opt-in) | — | Runs, approximated: sleep (opt-in) |
| Debug | Dyn. collider add | `debug_dynamic_collider_add3` | ground_size=20.0, ground_height=0.1, ball_rad=0.1, step=0, snapped_frame=51 | add/remove, ball, box | — | Runs on the World API today |
| Debug | Friction | `debug_friction3` | ground_size=100.0, ground_height=0.1 | box | `tests-gpu/friction-combine.gpu.test.ts` | Runs on the World API today |
| Debug | Internal edges | `debug_internal_edges3` | — | ball, box, custom shape (SharedShape), cylinder (faceted), sleep (opt-in) | — | Runs, approximated: custom shape (SharedShape), cylinder (faceted), sleep (opt-in) |
| Debug | Self intersect | `debug_self_intersect3` | n=12, t=0.0 | box, soft bodies | `examples/self-contact.html` | Runs, approximated: soft bodies |
| Debug | Long chain | `debug_long_chain3` | num=85, rad=0.2 | ball, ball joint, multibody | comparison `chain-20` | Blocked: multibody |
| Debug | High mass ratio: chain | `debug_chain_high_mass_ratio3` | num=17, rad=0.2 | ball, ball joint | comparison `chain-heavy`, playground `Heavy Rope` | Runs on the World API today |
| Debug | High mass ratio: cube | `debug_cube_high_mass_ratio3` | num_levels=4, stick_len=2.0, stick_rad=0.2 | box | comparison `stack-heavy`, playground `Stack Ratio` | Runs on the World API today |
| Debug | Triangle | `debug_triangle3` | — | box, sleep (opt-in), triangle | — | Blocked: triangle |
| Debug | Trimesh | `debug_trimesh3` | width=0.5 | box, sleep (opt-in), static trimesh | `tests-gpu/static-mesh.gpu.test.ts` | Runs, approximated: sleep (opt-in) |
| Debug | Thin cube | `debug_thin_cube_on_mesh3` | — | CCD (opt-in), box, heightfield | — | Runs, approximated: CCD (opt-in) |
| Debug | Cylinder | `debug_cylinder3` | ground_size=100.1, ground_height=0.1, num=1, rad=1.0 | box, cylinder (faceted) | — | Runs, approximated: cylinder (faceted) |
| Debug | Infinite fall | `debug_infinite_fall3` | ground_size=100.1, ground_height=2.1, rad=1.0 | ball, box, sleep (opt-in) | — | Runs, approximated: sleep (opt-in) |
| Debug | Prismatic | `debug_prismatic3` | wheel_y=-1.0, ground_size=50.0, ground_height=0.1 | ball, box, motor, prismatic joint | — | Blocked: prismatic joint |
| Debug | Rollback | `debug_rollback3` | ground_size=20.0, ground_height=0.1, ball_rad=0.1, step=0, snapped_frame=51 | ball, box | `tests-gpu/world-snapshot.gpu.test.ts` | Runs on the World API today |
| Debug | Shape modification | `debug_shape_modification3` | ground_size=20.0, ground_height=0.1, ball_rad=0.1, shape_size=3.0, shape_idx=0, step=0 | ball, box, capsule, cone (faceted), custom shape (SharedShape), round cylinder (faceted) | — | Runs, approximated: cone (faceted), custom shape (SharedShape), round cylinder (faceted) |
| Debug | Sleeping kinematics | `debug_sleeping_kinematic3` | start_tick=500, stop_tick=1000, step_id=0usize | box, kinematic, sleep (opt-in) | — | Runs, approximated: sleep (opt-in) |
| Debug | Deserialize (not on web) | `debug_deserialize3` | loads a Rapier snapshot file | serialization | — | N/A: reads Rapier's own snapshot format |
| Debug | Multibody ang. motor pos. | `debug_multibody_ang_motor_pos3` | — | ball joint, box, motor, multibody | — | Blocked: multibody |
| Stress | Balls | `balls3` | num=20, rad=1.0, density=0.477 | ball | comparison `sphere-pile-*` | Runs on the World API today |
| Stress | Boxes | `boxes3` | ground_size=200.1, ground_height=0.1, num=10, rad=1.0 | box | comparison `rest-grid-*`, `pile-*`; playground `Box Pile` | Runs on the World API today |
| Stress | Capsules | `capsules3` | ground_size=200.1, ground_height=0.1, num=8, rad=1.0 | box, capsule | `tests-gpu/capsules.gpu.test.ts` | Runs on the World API today |
| Stress | CCD | `ccd3` | ground_size=100.1, ground_height=0.1, num=4, numj=20, rad=1.0 | CCD (opt-in), ball, box, capsule, cone (faceted), round cylinder (faceted) | comparison `impact-*`, `tests-gpu/ccd.gpu.test.ts` | Runs, approximated: CCD (opt-in), cone (faceted), round cylinder (faceted) |
| Stress | Compound | `compound3` | ground_size=200.1, ground_height=0.1, num=8, rad=0.2 | box | `examples/compounds.html` | Runs on the World API today |
| Stress | Convex polyhedron | `convex_polyhedron3` | ground_size=200.1, ground_height=0.1, num=8, scale=2.0, rad=1.0, border_rad=0.1 | box, custom shape (SharedShape) | `tests-gpu/hulls.gpu.test.ts` | Runs, approximated: custom shape (SharedShape) |
| Stress | Many kinematics | `many_kinematics3` | num=30, rad=1.0 | ball | — | Runs on the World API today |
| Stress | Many static | `many_static3` | num=50, rad=1.0, density=0.477 | ball | — | Runs on the World API today |
| Stress | Many sleep | `many_sleep3` | num=50, rad=1.0, density=0.477 | ball, sleep (opt-in) | comparison `rest-grid-10k` with sleep | Runs, approximated: sleep (opt-in) |
| Stress | Heightfield | `heightfield3` | nsubdivs=20, num=8, rad=1.0 | ball, box, heightfield | `examples/terrain.html` | Runs on the World API today |
| Stress | Stacks | `stacks3` | ground_size=200.0, ground_height=0.1, cube_size=1.0 | box | comparison `stack-50`, playground `Stack` | Runs on the World API today |
| Stress | Pyramid | `pyramid3` | pyramid_height=50i32, box_size=2.0, box_separation=0.5 | box | playground `Pyramid` (paper, smaller); comparison `stack-50` | Runs on the World API today |
| Stress | Trimesh | `trimesh3` | nsubdivs=20, num=8, rad=1.0 | ball, box, static trimesh | `tests-gpu/static-mesh.gpu.test.ts` | Runs on the World API today |
| Stress | ImpulseJoint ball | `joint_ball3` | rad=0.4, num=100, shift=1.0 | ball, ball joint | playground `Chain Mail (1.6k)` | Runs on the World API today |
| Stress | ImpulseJoint fixed | `joint_fixed3` | rad=0.4, num=5, shift=1.0 | ball, fixed joint | — | Runs on the World API today |
| Stress | ImpulseJoint revolute | `joint_revolute3` | rad=0.4, num=10, shift=2.0, density=1.0 | box, revolute joint | — | Runs on the World API today |
| Stress | ImpulseJoint prismatic | `joint_prismatic3` | rad=0.4, num=5, shift=1.0, density=1.0 | box, limits, prismatic joint | — | Blocked: prismatic joint |
| Stress | Ragdoll piles | `ragdolls3` | — | ball, ball joint, box, capsule, limits, revolute joint | `examples/ragdoll-pile.html` | Runs on the World API today |
| Stress | Ropes | `ropes3` | segments=60, seg_len=1.0 | ball joint, capsule | playground `Rope`, `Heavy Rope`; `examples/rope-field.html` (particles) | Runs on the World API today |
| Stress | Many pyramids | `many_pyramids3` | rad=0.5, pyramid_count=40, spacing=4.0, ground_size=50.0, ground_height=0.1 | box | playground `Box Columns`, paintings | Runs on the World API today |
| Stress | Keva tower | `keva3` | ground_size=50.0, ground_height=0.1, block_height=0.0 | box | none (plank tower proposed in DEMO_REFERENCES) | Runs on the World API today |
| Stress | Ray cast | `ray_cast3` | ground_size=200.1, ground_height=0.1, num=10, rad=1.0, ray_ball_radius=100.0, hits=0 | box, queries (async/snapshot) | `tests-gpu/query-snapshot.gpu.test.ts` | Runs, approximated: queries (async/snapshot) |
| Stress | Soft blobs | `soft_blobs3` | half=7.0, wall_height=4.0 | ball, box, soft bodies | — | Runs, approximated: soft bodies |
| Stress | Soft jellies | `soft_jellies3` | half=6.0, wall_height=3.5, k=0usize | ball, box, soft bodies | — | Runs, approximated: soft bodies |
| Stress | Soft ropes | `soft_ropes3` | half=6.0, wall_height=3.0, length=3.5 | ball, box, capsule, soft bodies | `examples/rope-field.html` | Runs, approximated: soft bodies |
| Stress | Soft cloth drape | `soft_cloth_drape3` | n=101 | ball, box, capsule, soft bodies | `examples/tablecloth.html` | Runs, approximated: soft bodies |
| Stress | Soft cloth on Keva tower | `soft_cloth_keva3` | radius=0.15, tower_height=0.0 | ball, box, soft bodies | `examples/ragdoll-cloth.html` (cloth on bodies) | Runs, approximated: soft bodies |
| Stress | Soft slab shower | `soft_slab3` | half=9.0, wall_height=3.5 | ball, box, soft bodies | — | Runs, approximated: soft bodies |
| Stress | Soft FEM beams | `soft_fem_beams3` | — | box, soft bodies | — | Runs, approximated: soft bodies |
| B3D | Large pyramid | `b3d_large_pyramid` | base_count=200i32, h=0.5f32 | box, sleep (opt-in) | playground `Pyramid` (smaller) | Runs, approximated: sleep (opt-in) |
| B3D | Many pyramids | `b3d_many_pyramids` | base_count=10i32, extent=0.5f32, row_count=14i32, column_count=14i32 | box, sleep (opt-in) | playground `Box Columns`, paintings | Runs, approximated: sleep (opt-in) |
| B3D | Joint grid | `b3d_joint_grid` | n=100usize, index=0usize | ball, ball joint, sleep (opt-in) | playground `Chain Mail` | Runs, approximated: sleep (opt-in) |
| B3D | Junkyard | `b3d_junkyard` | count=24i32, height=24.0f32, radius=35.0f32, degrees=0.0f32, omega=-6.0f32, alpha=0.0f32 | box, custom shape (SharedShape), hull, kinematic | — | Runs, approximated: custom shape (SharedShape) |
| B3D | Washer | `b3d_washer` | motor_speed=25.0f32, r0=14.0f32, r1=16.0f32, r2=18.0f32, grid_count=20i32, a=0.2f32 | box, hull, kinematic, motor | — | Runs on the World API today |
| B3D | Trees 100 | `b3d_trees` | amplitude=0.4, row_hz=0.05, column_hz=0.1, hull_count=22usize, y=1.0f32, r=0.75f32 | custom shape (SharedShape), static trimesh | — | Runs, approximated: custom shape (SharedShape) |
| B3D | Trees 50 | `b3d_trees` | amplitude=0.4, row_hz=0.05, column_hz=0.1, hull_count=22usize, y=1.0f32, r=0.75f32 | custom shape (SharedShape), static trimesh | — | Runs, approximated: custom shape (SharedShape) |
| B3D | Trees 25 | `b3d_trees` | amplitude=0.4, row_hz=0.05, column_hz=0.1, hull_count=22usize, y=1.0f32, r=0.75f32 | custom shape (SharedShape), static trimesh | — | Runs, approximated: custom shape (SharedShape) |
| B3D | Rain | `b3d_rain` | y=20.0, half_mesh_grid_rows=4, step_count=0i32 | capsule, generic joint, groups, limits, motor, static trimesh | — | Blocked: generic joint |
| B3D | Large world | `b3d_large_world` | side=1i32, step_count=0i32, dropped=0i32 | ball, box | — | Runs on the World API today |

#### 2D (`examples2d/all_examples2.rs`, 88 entries)

Every 2D row needs a public 2D World or a planar 3D route (§3.5); the feature column still says which features each needs.

| Group | Demo | Source file | Parameters (first constants in the source) | Rapier features used | Existing three-avbd coverage | What running it on three-avbd needs |
|---|---|---|---|---|---|---|
| Collisions | Add remove | `add_remove2` | rad=0.5, step_id=0usize | add/remove, box, kinematic | — | 2D: no public 2D World |
| Collisions | Drum | `drum2` | num=30, rad=0.2 | ball, box, kinematic | — | 2D: no public 2D World |
| Collisions | Inv pyramid | `inv_pyramid2` | ground_size=10.0, ground_thickness=1.0, num=6, rad=0.5 | box | — | 2D: no public 2D World |
| Collisions | Platform | `platform2` | ground_size=10.0, ground_height=0.1, num=6, rad=0.2, step_id=0usize | box, kinematic | — | 2D: no public 2D World |
| Collisions | Pyramid | `pyramid2` | ground_size=10.0, ground_thickness=1.0, num=10, rad=0.5 | box | 2D playground `Pyramid` | 2D: no public 2D World |
| Collisions | Sensor | `sensor2` | ground_size=200.1, ground_height=0.1, num=10, rad=0.2, y=3.0 | ball, box, events (async), sensor | — | 2D: no public 2D World |
| Collisions | Convex polygons | `convex_polygons2` | ground_size=30.0, num=14, scale=4.0, border_rad=0.0 | box, hull | — | 2D: no public 2D World |
| Collisions | Heightfield | `heightfield2` | nsubdivs=2000, num=20, rad=0.5 | ball, box, heightfield | — | 2D: no public 2D World |
| Collisions | Polyline | `polyline2` | ground_size=50.0, nsubdivs=2000, num=20, rad=0.5 | ball, box, polyline | — | 2D: no public 2D World |
| Collisions | Trimesh (not on web) | `trimesh2` | ground_size=25.0 | box, contact skin, static trimesh | — | 2D: no public 2D World |
| Collisions | Voxels | `voxels2` | nx=50, ball_radius=0.5 | CCD (opt-in), ball, box, capsule, custom shape (SharedShape), voxels | — | 2D: no public 2D World |
| Collisions | Collision groups | `collision_groups2` | ground_size=5.0, ground_height=0.1, num=8, rad=0.1, centery=2.5 | box, groups | — | 2D: no public 2D World |
| Collisions | One-way platforms | `one_way_platforms2` | step_id=0usize | box, gravity scale, hooks, one-way hook | — | 2D: no public 2D World |
| Dynamics | Locked rotations | `locked_rotations2` | ground_size=5.0, ground_height=0.1 | axis locks, box, capsule | — | 2D: no public 2D World |
| Dynamics | Restitution | `restitution2` | ground_size=20., ground_height=1.0, num=10, rad=0.5 | ball, box, restitution | — | 2D: no public 2D World |
| Dynamics | Damping | `damping2` | num=10, rad=0.2 | box, damping | — | 2D: no public 2D World |
| Dynamics | CCD | `ccd2` | ground_size=25.0, ground_thickness=0.1, radx=0.4, rady=0.05, num=6 | CCD (opt-in), box, custom shape (SharedShape), events (async), sensor | — | 2D: no public 2D World |
| Joints | Joints | `joints2` | rad=0.4, numi=10, numk=10, shift=1.0 | ball, revolute joint | 2D playground `Joint Grid` | 2D: no public 2D World |
| Joints | Rope Joints | `rope_joints2` | ground_size=0.75, ground_height=0.1, rad=0.04 | PID, ball, box, character controller, kinematic, rope joint | — | 2D: no public 2D World |
| Joints | Pin Slot Joint | `pin_slot_joint2` | ground_size=3.0, ground_height=0.1, rad=0.4 | PID, ball, box, character controller, fixed joint, kinematic, limits, pin-slot joint | — | 2D: no public 2D World |
| Joints | Joint motor position | `joint_motor_position2` | — | box, limits, motor, revolute joint, sleep (opt-in) | — | 2D: no public 2D World |
| Joints | Inverse kinematics | `inverse_kinematics2` | ground_size=1.0, ground_height=0.01, num_segments=10 | box, multibody, revolute joint, sensor, sleep (opt-in) | — | 2D: no public 2D World |
| Joints | Multi Pendulum | `multi_pendulum2` | — | capsule, revolute joint, sleep (opt-in) | — | 2D: no public 2D World |
| Soft | Soft bodies | `soft_bodies2` | — | box, soft bodies | — | 2D: no public 2D World |
| Soft | Blobs | `soft_blobs2` | k=0 | box, soft bodies | — | 2D: no public 2D World |
| Soft | Jelly | `soft_jelly2` | levels=4, t=0.0 | box, gravity scale, sleep (opt-in), soft bodies | — | 2D: no public 2D World |
| Soft | Deformable polylines | `soft_surface2` | x0=-12.0 | ball, box, soft bodies | — | 2D: no public 2D World |
| Soft | Soft pile | `soft_pile2` | k=0usize | ball, box, capsule, soft bodies | — | 2D: no public 2D World |
| Soft | Thin features | `soft_thin_features2` | t=0.0 | ball, box, capsule, soft bodies | — | 2D: no public 2D World |
| Soft | Soft letters (not on web) | `soft_letters2` | ground_size=25.0, cell_size=2.4 | box, soft bodies | — | 2D: no public 2D World |
| Soft | Plasticity | `soft_plasticity2` | n=24, t=0.0, period=3.0, depth=1.0 | ball, box, kinematic, soft bodies | — | 2D: no public 2D World |
| Soft | Tearing | `soft_tearing2` | min_piece=3, t=0.0 | ball, box, events (async), soft bodies | — | 2D: no public 2D World |
| Soft | Force tearing | `soft_force_tearing2` | t=0.0 | ball, box, events (async), soft bodies | — | 2D: no public 2D World |
| Soft | Cutting | `soft_cutting2` | t=0.0 | ball, box, kinematic, sensor, soft bodies | — | 2D: no public 2D World |
| Soft | Stress coloring | `soft_stress2` | — | ball, box, soft bodies | — | 2D: no public 2D World |
| Soft | Soft FEM | `soft_fem2` | — | box, soft bodies | — | 2D: no public 2D World |
| Soft | Soft joints | `soft_joints2` | t=0.0 | ball, box, capsule, fixed joint, groups, limits, motor, multibody, pin-slot joint, prismatic joint, revolute joint, rope joint, soft bodies, spring (no damping) joint | — | 2D: no public 2D World |
| Controls | Character controller | `character_controller2` | ground_size=5.0, ground_height=0.1, num=8, rad=0.1, stair_width=1.0, stair_height=0.1 | CCD (opt-in), PID, box, capsule, character controller, gravity scale, heightfield, kinematic, limits, revolute joint | — | 2D: no public 2D World |
| Debug | Angular limits | `debug_angular_limits2` | spacing=4.0 | ball, box, damping, limits, motor, revolute joint, sleep (opt-in) | — | 2D: no public 2D World |
| Debug | Box ball | `debug_box_ball2` | rad=1.0 | ball, box, sleep (opt-in) | — | 2D: no public 2D World |
| Debug | Compression | `debug_compression2` | width=75.0, thickness=2.0, num=8 | ball, box | — | 2D: no public 2D World |
| Debug | Intersection | `debug_intersection2` | rad=1.0, count=100, step_id=0usize | ball, queries (async/snapshot) | — | 2D: no public 2D World |
| Debug | Many colliders | `debug_many_colliders2` | — | compound, hull, sleep (opt-in) | — | 2D: no public 2D World |
| Debug | Total overlap | `debug_total_overlap2` | rad=0.5 | box | — | 2D: no public 2D World |
| Debug | Vertical column | `debug_vertical_column2` | num=80, rad=0.5, ground_size=1.0, ground_thickness=1.0 | box | — | 2D: no public 2D World |
| Debug | Self intersect | `debug_self_intersect2` | grabbed=11u32, t=0.0 | ball, box, generic joint, kinematic, motor, soft bodies | — | 2D: no public 2D World |
| S2D | High mass ratio 1 | `s2d_high_mass_ratio_1` | extent=1.0, friction=0.5, count=10 | box, segment | 2D playground `Stack Ratio` | 2D: no public 2D World |
| S2D | High mass ratio 2 | `s2d_high_mass_ratio_2` | extent=1.0, friction=0.6 | box, segment | — | 2D: no public 2D World |
| S2D | High mass ratio 3 | `s2d_high_mass_ratio_3` | extent=1.0, friction=0.6 | box | — | 2D: no public 2D World |
| S2D | Confined | `s2d_confined` | radius=0.5, grid_count=25, friction=0.6, count=0, column=0 | ball, capsule, gravity scale | — | 2D: no public 2D World |
| S2D | Pyramid | `s2d_pyramid` | h=0.5 | box | 2D playground `Pyramid` | 2D: no public 2D World |
| S2D | Card house | `s2d_card_house` | friction=0.7, scale=10.0, nb=5, z0=0.0 | box | 2D playground `Cards` | 2D: no public 2D World |
| S2D | Arch | `s2d_arch` | scale=0.25, friction=0.6 | box, hull, segment | — | 2D: no public 2D World |
| S2D | Bridge | `s2d_bridge` | density=20.0, x_base=-80.0, count=160 | box, damping, revolute joint | 2D playground `Bridge` | 2D: no public 2D World |
| S2D | Ball and chain | `s2d_ball_and_chain` | count=40, hx=0.5, density=20.0, friction=0.6, radius=8.0 | ball, capsule, damping, revolute joint | 2D playground `Heavy Rope` | 2D: no public 2D World |
| S2D | Joint grid | `s2d_joint_grid` | rad=0.4, numi=100, numk=100, shift=1.0, index=0 | ball, revolute joint | 2D playground `Joint Grid` | 2D: no public 2D World |
| S2D | Far pyramid | `s2d_far_pyramid` | friction=0.6, base_count=10, h=0.5 | box | — | 2D: no public 2D World |
| B2D | Compounds | `b2d_compounds` | grid=1.0f32, column_count=20i32, row_count=150i32, shift=2.0f32, extray=0.25f32, side=0.25f32 | box, custom shape (SharedShape), segment | — | 2D: no public 2D World |
| B2D | Joint grid | `b2d_joint_grid` | n=100usize, index=0usize | ball, groups, revolute joint, sleep (opt-in) | 2D playground `Joint Grid` | 2D: no public 2D World |
| B2D | Junkyard | `b2d_junkyard` | grid=1.0f32, radius=0.25f32, column_count=200i32, row_count=40i32, side=-0.1f32, y_start=15.0f32 | box, custom shape (SharedShape), kinematic | — | 2D: no public 2D World |
| B2D | Large pyramid | `b2d_large_pyramid` | base_count=200i32, a=0.5f32 | box, sleep (opt-in) | — | 2D: no public 2D World |
| B2D | Many pyramids | `b2d_many_pyramids` | base_count=10i32, extent=0.5f32, row_count=20i32, column_count=20i32, ground_y=0.0f32, base_y=0.0f32 | box, segment, sleep (opt-in) | — | 2D: no public 2D World |
| B2D | Rain | `b2d_rain` | y=0.0f32, step_count=0i32 | box, capsule, generic joint, groups, limits, motor, round hull | — | 2D: no public 2D World |
| B2D | Smash | `b2d_smash` | d=0.4f32, columns=120i32, rows=80i32 | box, sleep (opt-in) | — | 2D: no public 2D World |
| B2D | Spinner | `b2d_spinner` | x=-23.0f32, y=2.0f32 | ball, box, capsule, motor, one-sided polyline, restitution, revolute joint, round box, sleep (opt-in) | — | 2D: no public 2D World |
| B2D | Tumbler | `b2d_tumbler` | grid_count=45i32 | box, motor, revolute joint, sleep (opt-in) | 2D playground `Motor` (motor only) | 2D: no public 2D World |
| B2D | Washer | `b2d_washer` | grid_count=90i32, a=0.1f32 | box, hull, kinematic, motor | — | 2D: no public 2D World |
| Stress | Balls | `balls2` | _ground_size=25.0, num=50, rad=1.0 | ball | — | 2D: no public 2D World |
| Stress | Boxes | `boxes2` | ground_size=25.0, num=26, rad=0.5 | box | — | 2D: no public 2D World |
| Stress | Capsules | `capsules2` | ground_size=25.0, num=26, rad=0.5 | box, capsule | — | 2D: no public 2D World |
| Stress | Convex polygons | `convex_polygons2` | ground_size=30.0, num=26, scale=2.0, border_rad=0.0 | box, custom shape (SharedShape) | — | 2D: no public 2D World |
| Stress | Heightfield | `heightfield2` | nsubdivs=2000, num=26, rad=0.5 | ball, box, heightfield | — | 2D: no public 2D World |
| Stress | Large pyramids | `large_pyramids2` | num_pyramids=8, base_count=55, rad=0.5, gap=10.0 | box, sleep (opt-in) | — | 2D: no public 2D World |
| Stress | Many pyramids | `many_pyramids2` | base_count=10, extent=0.5, row_count=20, column_count=20 | box, segment, sleep (opt-in) | — | 2D: no public 2D World |
| Stress | Pyramid | `pyramid2` | ground_size=100.0, ground_thickness=1.0, num=100, rad=0.5 | box | 2D playground `Pyramid` | 2D: no public 2D World |
| Stress | Ragdoll piles | `ragdolls2` | — | ball, box, capsule, limits, revolute joint | — | 2D: no public 2D World |
| Stress | Ropes | `ropes2` | segments=60, seg_len=1.0 | capsule, revolute joint | 2D playground `Rope`, `Hanging Rope` | 2D: no public 2D World |
| Stress | Verticals stacks | `vertical_stacks2` | num=80, rad=0.5, ground_thickness=1.0 | box | — | 2D: no public 2D World |
| Stress | (Stress test) joint ball | `joint_ball2` | rad=0.4, numi=100, numk=100, shift=1.0 | ball, revolute joint | — | 2D: no public 2D World |
| Stress | (Stress test) joint fixed | `joint_fixed2` | rad=0.4, num=30, shift=1.0 | ball, fixed joint | — | 2D: no public 2D World |
| Stress | (Stress test) joint prismatic | `joint_prismatic2` | rad=0.4, num=10, shift=1.0, density=1.0 | box, limits, prismatic joint | — | 2D: no public 2D World |
| Stress | Soft blobs | `soft_blobs2` | — | box, soft bodies | — | 2D: no public 2D World |
| Stress | Soft jellies | `soft_jellies2` | k=0usize | ball, box, soft bodies | — | 2D: no public 2D World |
| Stress | Soft ropes | `soft_ropes2` | — | ball, box, capsule, soft bodies | — | 2D: no public 2D World |
| Stress | Soft strips | `soft_strips2` | — | ball, box, soft bodies | — | 2D: no public 2D World |
| Stress | Soft cloth on Keva tower | `soft_cloth_keva2` | spans=20usize, y=0.0 | ball, box, soft bodies | — | 2D: no public 2D World |
| Stress | Soft slab shower | `soft_slab2` | — | ball, box, soft bodies | — | 2D: no public 2D World |
| Stress | Soft FEM beams | `soft_fem_beams2` | — | box, soft bodies | — | 2D: no public 2D World |

### 3.4 The JavaScript testbed list

For reference, the JS testbed (`bindings/typescript/testbed3d/src/index.ts`) has: collision groups, character
controller, compound shapes, convex decomposition, convex polyhedron, CCD, damping, fountain, heightfield, joints, keva
tower, locked rotations, pid controller, platform, pyramid, soft bodies, soft tearing, triangle mesh, voxels, GLTF to
convexHull, GLTF to trimesh. 2D (`testbed2d/src/index.ts`): collision groups, character controller, convex polygons,
cubes, heightfield, joints: revolute, keva tower, locked rotations, pid controller, polyline, soft bodies, voxels. Every
one has a Rust counterpart in §3.3 except the two GLTF loaders (mesh assets: `cook` and `addStaticMesh` cover the
trimesh one; the hull one needs a hull per mesh, which `cook` does).

### 3.5 2D demos

The 2D solver (`src/avbd2d/`) runs the AVBD 2D demo's scenes in the 2D playground (`2d.html`): boxes, joints, springs,
a 2D-only motor, ropes, nets, cards. It has no public `World`, no circles beyond the demo's, no capsules, polylines or
heightfields. Two ways to run Rapier's 2D list: a public 2D World (large), or 2D scenes as one-body-thick 3D slabs,
which needs axis locks (row 9) to stay planar. This is an owner decision (§7). Existing 2D coverage is noted per row.

---

## 4. Proposed API for the gaps

### 4.1 Patterns to match

From `src/lib/world.ts` and `docs/API.md`: a body is added with `world.addX(options)` returning a handle or `null`
when full; options are plain objects with SI units in the field comments; joints are one `addJoint(a, b, options)`
with a `type` discriminant and type-specific fields refused on other types; runtime changes are handle setters
(`setMotor`, `setSensor`, `setDamping`) or accessors; everything new is opt-in and leaves default shader text
unchanged; reads are async (`read`, `readJoints`, `readSleep`, `querySnapshot`); capabilities are flags in
`world.capabilities`; validation throws before any GPU write (`world-validation.ts`).

### 4.2 Joints

```ts
type JointType = 'fixed' | 'ball' | 'hinge' | 'slider' | 'rope' | 'generic';

interface JointOptions {
  type?: JointType;
  /** hinge, slider: the axis in a's frame. */
  axisA?: Vec3;
  axisB?: Vec3;
  /** hinge: rad; slider: m, b's anchor along the axis from a's. Each side may be ±Infinity. */
  limits?: [number, number];
  motor?: HingeMotor | SliderMotor | null;
  /** rope: the most the anchors may be apart (m); slack below it. */
  maxDistance?: number;
  /** Let the two bodies collide (default false, as today). */
  collide?: boolean;
  /** generic only (below). */
  generic?: GenericJointOptions;
  // … existing fields (anchorA, anchorB, rest, breakForce, yieldForce, …)
}

type SliderMotor =
  | { type: 'velocity'; speed: number; maxForce: number }                       // m/s, N
  | { type: 'position'; target: number; maxForce: number; stiffness?: number; damping?: number }; // m, N, N/m, N·s/m

type JointAxis = 'x' | 'y' | 'z' | 'rx' | 'ry' | 'rz';
interface GenericJointOptions {
  /** Joint frames in each body (default: identity at the anchors). */
  frameA?: { position?: Vec3; rotation?: Quat };
  frameB?: { position?: Vec3; rotation?: Quat };
  locked: JointAxis[];
  limits?: Partial<Record<JointAxis, [number, number]>>;
  motors?: Partial<Record<JointAxis, SliderMotor>>;   // angular axes in rad and N·m
}

interface SpringOptions { /* existing */ damping?: number }  // N·s/m, default 0

class Joint {
  /** slider: the current offset (m), as `angle` is for a hinge; from the last readJoints. */
  readonly offset: number;
  setLimits(limits: [number, number] | null): void;
  setMotor(motor: HingeMotor | SliderMotor | null): void;  // exists for hinges
}
```

GPU readback: none to drive them (host writes). `offset`, `angle`, `force` come from the existing async `readJoints`.
Recommendation: build `slider` and `rope` as typed joints on the hinge's record pattern first; build `generic` only if a
demo needs what the typed joints cannot express (Rapier's `joints3` coupled axes and `b3d_rain` use it).

### 4.3 Bodies and materials

```ts
interface BodyOptions {
  /** Lock world-axis translations / rotations: true for all three, or per axis. Default none. */
  lockTranslations?: boolean | [boolean, boolean, boolean];
  lockRotations?: boolean | [boolean, boolean, boolean];
  /** -127..127; in a contact the higher group is not pushed. Default 0. */
  dominance?: number;
  /** 0..1, combined by WorldOptions.restitutionCombine. Default 0. */
  restitution?: number;
  /** This body gets speculative contacts against moving bodies too (needs World ccd). */
  ccd?: boolean;
  /** Pairs collide only if each is in a solver group the other solves with (detection still runs). */
  solverGroup?: number;
  solvesWith?: number;
  /** Report contact force events above this total normal force (N). */
  reportForces?: number;
  /** A one-way surface: bodies pass through from the side opposite this local normal. */
  oneWay?: { normal: Vec3; maxAngle?: number };
}
interface WorldOptions { restitutionCombine?: FrictionCombine }
class World {
  onContactForce(listener: (e: { a: Body; b: Body; force: number; direction: Vec3; started: boolean; step: number }) => void): () => void;
}
```

GPU readback: none for locks, dominance, restitution, solver groups and one-way surfaces (all in the solve or the
narrowphase). Contact force events ride the existing event readback (bounded, async, counted when lost). Rapier's JS
callbacks per pair (hooks) cannot be called synchronously from a GPU step; `oneWay`, groups and `solverGroup` are the
declarative replacement for the common cases. Arbitrary contact modification is not proposed.

### 4.4 Scene queries

```ts
interface QuerySnapshotOptions { /* existing */ bodies?: Body[] }
class QuerySnapshot {
  sweep(shape: SweepShape | QueryBox | { type: 'hull'; shape: HullShape }, pose: QueryPose, direction: Vec3, maxDistance: number, filter?: QueryFilter): SnapshotSweepHit | null;
  overlapBox(min: Vec3, max: Vec3, filter?: QueryFilter): SnapshotList<SnapshotOverlapHit>;
}
interface QueryFilter { /* existing collidesWith, ignore */ types?: ('fixed' | 'kinematic' | 'dynamic')[]; sensors?: boolean; predicate?: (body: Body) => boolean }
class World {
  /** GPU batched shape casts and overlaps, answered a frame or two later (Q2, STE-3345). */
  castShapes(casts: ShapeCast[], filter?: QueryFilter): Promise<(SnapshotSweepHit | null)[]>;
}
```

GPU readback: `querySnapshot` already costs one `read` (160 B a body, 1.6 MB at 10k; 0.4 ms on an idle M4 Max, but it
waits for steps still queued and lands only when the application yields) plus a CPU build of 0.5–0.9 µs a body, then
1–6 µs a query (API.md "Query snapshots"). Reading only nearby bodies (`{ bodies }`) bounds the cost for a character.

### 4.5 Character controller

This is where the GPU-first design differs most from Rapier. Rapier's `move_shape` runs synchronous shape casts against
the current state, several per frame. three-avbd cannot read the current state synchronously; a read returns a frame or
two later. The proposal splits the world into what the host already knows exactly and what it does not:

- **Known exactly on the CPU:** fixed bodies, static meshes and heightfields (the host made them), and kinematic
  bodies moved with `moveTo` (the host sets their targets). This is the level geometry a character mostly walks on.
- **Known only from a readback:** dynamic bodies. Use the latest snapshot of the bodies near the character, 1–2 frames
  old.

```ts
import { CharacterController } from 'three-avbd/character';

const cc = new CharacterController(world, {
  shape: { type: 'capsule', radius: 0.3, height: 1.2 },  // QueryCapsule
  position: [0, 1, 0],
  up: [0, 1, 0],
  offset: 0.02,                          // m kept from surfaces
  slide: true,
  maxSlopeClimb: 0.785, minSlopeSlide: 0.785,  // rad
  autostep: { maxHeight: 0.3, minWidth: 0.2, onDynamic: false } | null,
  snapToGround: 0.1 | null,              // m
  push: { strength: 1 } | false,         // impulses into dynamic bodies it touches
  maxSnapshotAge: 2,                     // steps; older dynamic data is refreshed or ignored
});
const r = cc.move(desired: Vec3, dt: number);
// r: { translation: Vec3; grounded: boolean; sliding: boolean; hits: { body: Body; point: Vec3; normal: Vec3 }[]; dynamicAge: number }
cc.body;      // the fixed capsule body it moves with moveTo, so dynamic bodies feel it on the GPU next step
cc.dispose();
```

Cost: one `read({ bodies: nearby })` a frame (160 B a body; 100 nearby bodies is 16 KB), a snapshot build of those
bodies, and a few dozen sweeps (µs each). The character never waits on the GPU: `move` uses the last landed read.
Error case: a dynamic body that moved since the read can overlap the character; the GPU contact then pushes the dynamic
body (the character is kinematic), which is how Rapier treats a kinematic character's effect on dynamics too.

Alternatives: (B) a **dynamic** capsule with `lockRotations` driven by velocity (Rapier's PID character in
`examples3d/utils/character.rs`): fully on the GPU and pushed by everything, but `grounded` comes from async events or
rays, 1–2 frames late; needs axis locks. (C) A GPU character kernel (move-and-slide in a compute pass against the
broadphase), result read back async: right for hundreds of characters, much more work. Recommend (A) first, then (B)
as the "physical character" option once axis locks exist.

### 4.6 Vehicles: ray-cast against jointed

**Rapier's jointed car** (`examples3d/vehicle_joints3.rs`, adapted from cornell-mcray's `car.rs`): a chassis box
(density 100) and per wheel an axle body and a ball wheel (radius 0.28, density 100, friction 1). Chassis–axle is a
generic joint locking x, z translation and x, z rotation (and y rotation at the rear), with a linear limit on y of
[0, 0.12] m and a y position motor of stiffness 1e4, damping 1e3 (the suspension), and at the front a y-rotation limit
of ±35° driven by a position motor (the steering). Axle–wheel is a revolute joint with a velocity motor on the front
wheels. All car bodies are in one collision group that does not collide with itself. 9 bodies, 8 joints.

**Rapier's ray-cast car** (`examples3d/vehicle_controller3.rs`): one chassis body; each wheel is a ray from a
connection point with suspension stiffness, damping, travel and friction slip; `update_vehicle` casts the rays and
applies impulses each step.

| | Jointed | Ray-cast |
|---|---|---|
| What three-avbd needs | Hinges with limits and velocity/position motors (**have**); a suspension: either hinge trailing arms with a PD position motor as spring-damper and limits as travel stops (**have**), or a slider with limits and a spring motor (K4, **missing**); collision groups (**have**); sphere or faceted-cylinder wheels (**have**). | Rays every step from the chassis pose, applied as forces inside the same step. A CPU version would read the chassis back every step and stall the GPU pipeline; it must be a GPU kernel (rays against the broadphase and statics, suspension and tyre impulses in the step). **Missing**, new GPU code. |
| Readback | None to drive (host `setMotor` writes); the camera reads the chassis pose async (1 body a frame). | None if on the GPU. |
| Behaviour | Real wheels collide: they hit debris, climb kerbs, can be blocked and wrecked; mass ratio chassis:wheel is the case AVBD's hard constraints handle well. Tyre feel comes from contact friction on spheres, harder to tune. | Wheels are rays: they never collide side-on and cannot be blocked by debris; tuned tyre model; cheap. |
| Destruction | Contact and breakable joints, both on the GPU. | Only the chassis collides. |

**Recommendation:** jointed. The owner asked for joints good enough for vehicles, it needs no readback, and wheels
that collide are what makes driving through structures look right. Build the first car with hinge trailing-arm
suspension (no library change), then switch to sliders when K4 lands. A GPU ray-cast vehicle is a later option for
many cheap AI cars.

A helper, first in `examples/`, later a `three-avbd/vehicle` entry if it holds up:

```ts
const car = createJointedCar(world, {
  chassis: { size: [1.3, 0.6, 1.8], density: 100, position: [0, 1, 0] },
  wheels: [{ position: [0.69, -0.2, -0.78], radius: 0.28, steer: false, drive: true }, /* … */],
  suspension: { travel: 0.12, stiffness: 1e4, damping: 1e3, kind: 'arm' | 'slider' },
  steering: { maxAngle: 0.61, maxTorque: 500 },
  drive: { maxSpeed: 40, maxTorque: 200 },
  group: 1 << 30,
});
car.setInput({ throttle: 1, steer: -0.3, brake: 0 });   // host writes only
car.bodies; car.joints; car.remove();
```

### 4.7 Summary: which proposals need a readback

| Proposal | GPU readback | Cost |
|---|---|---|
| Slider, rope, generic joints, spring damping | None to drive; async `readJoints` for offsets and forces | Joint buffer read when asked |
| Axis locks, dominance, restitution, solver groups, one-way surfaces | None | In the solve or narrowphase |
| Contact force events | Existing event readback | Bounded buffer; lost events counted |
| Snapshot queries (sweeps, AABB, filters) | One `read` of the chosen bodies | 160 B a body + 0.5–0.9 µs a body to build |
| GPU batched queries (Q2) | Result readback | Async, a frame or two |
| Character controller (A) | `read` of nearby bodies each frame | Tens of KB; never waits |
| Jointed vehicle | None (camera: one body async) | — |
| Ray-cast vehicle on the GPU | None | New kernel each step |
| PID controller | Last read pose of the driven body | Async, 1–2 frames of lag in the loop |

---

## 5. Engine speed-ups

What a current real-time engine does (Rapier at `475caa3` as the reference, with PhysX/Box2D v3/Jolt-style
techniques where Rapier does the same), against three-avbd on main. Measured reasons are from
[FINDINGS.md](FINDINGS.md) and [COMPARISON.md](COMPARISON.md); all on an M4 Max.

| Technique | Rapier | three-avbd today | Gap and recorded reason |
|---|---|---|---|
| Islands and sleeping | Persistent islands, sleep on by default, island sleeps and wakes whole | GPU island sleeping, whole islands, warm wake; a World with everything asleep encodes no step (API.md "Island sleeping") | **Opt-in only.** Resting 10k grid: 0.57 ms with sleep and `directPrimal`, 1.38 ms with defaults, Rapier with sleep 1.05 ms (COMPARISON §3). Not default: changes results; refused with fixed storage and SDF; a body may sleep up to 1 cm past the margin (FINDINGS 2026-12-05 "A box dropped 1 m at 30 Hz sleeps 8.5 mm past the margin, for good"); no recorded decision to flip it. |
| Broadphase | Incremental BVH, SAH re-insertion, near-zero cost for large static sets; group filter in the broad phase | GPU uniform grid rebuilt each step, two levels (`gridLevels`), the 64 largest bodies tested against all (`radii.ts`); static meshes and heightfields through a GPU mesh BVH | **Opt-in `gridLevels: 'median'`** (collision 0.50×, step 0.82× on the collapse building; FINDINGS 2026-12-05). Mixed sizes beyond 64 large bodies degrade cells (S5 [STE-3358](https://linear.app/sbobyn/issue/STE-3358) Backlog). Whether fixed bodies are re-binned every step: not verified; the large-static-world case Rapier optimises was not measured here. |
| Persistent pairs and manifolds, warm starting | Persistent contact graph and manifolds; warm-started impulses | Contacts keyed by feature, warm-started from last step's λ and penalty (`wgsl-collision.ts`), the solver parameter `reuseContacts` keeps a still pair's points (on by default, `src/avbd3d/gpu/solver.ts`) | Have. The collision stage's `reuseManifolds` (skip detection between explicit substeps) is opt-in: new impacts wait a step. |
| Contact recycling and reduction | Recycle resting contacts within a distance; cluster parallel-normal manifolds of composite shapes; manifold reduction | Fixed-size manifolds per pair, with `hullVertexContacts` (on) adding a hull's uncovered vertices; a compound pair keeps its 4 deepest part pairs (API.md "Compounds") | Partial. No skipping of narrowphase tests for resting pairs (`reuseManifolds` aside). |
| Substeps against iterations | Soft-TGS: 4 substeps of 1 PGS + 1 stabilisation | One AVBD step of N iterations (default 10, the paper's 4 for big scenes); `update` runs up to `maxSubsteps` fixed steps | Different method. Rapier is more accurate per unit of work on chains, the heavy stack and analytic motion (COMPARISON §3). |
| Solver batching / colouring | Colour contacts so a colour touches disjoint bodies; SIMD per colour; staged threads | GPU Jones–Plassmann colouring, colour cap 64 (`MAX_COLORS`), `clashFallback: 'parallel'` (default), static/greedy colours and block primal for fixed particle graphs (opt-in, #459) | Have. Dispatch count is the cost of small scenes: a fixed ~0.63 ms a step; `directPrimal` halves the 100-body step (1.37 → 0.65 ms) with identical results. **Default flips open:** #461 (`directPrimal`), #462 (`directDual`). |
| Small-scene fixed cost | Sub-0.2 ms for 100 bodies | 1.37 ms (0.65 with `directPrimal`) for 100 bodies | Rapier 4–8× cheaper at 100 bodies, level at 1k (COMPARISON §3). FINDINGS 2026-12-10 reached "fewer phases, not cheaper dispatches" for the particle step; not measured for the rigid step. |
| Speculative contacts and CCD | Speculative contacts always (prediction 0.02); sweep CCD against fixed bodies always; bullets opt-in | Opt-in `ccd` (speculative contacts for fast bodies against fixed shapes, turn checks), `ccdDynamic`, `ccdInertOpenRows` | **Opt-in.** Cost 21–26 % a step while a pour falls, 5–8 % settled (FINDINGS 2026-12-06 "Quiet-GPU reruns"); a heavy-on-light rebound that `ccdInertOpenRows` addresses (FINDINGS 2026-12-08). Default flip open as #384. |
| Velocity caps, robustness | Max linear velocity, ~45° per step, NaN quarantine | `updateGuard` (on), `trustRegion` (opt-in) | Partial; no per-body quarantine report. |
| Per-island extra iterations | `additional_solver_iterations` per body's component | — | Missing. On the GPU it needs per-island iteration counts in a coloured sweep; design needed. |
| Body and collider activation | Enable/disable, active sets | `setEnabled`, pools, fixed storage; every step traverses up to the highest slot used | Have; size `maxBodies` near the peak (API.md "Choosing settings"). |
| Readback pacing | N/A (CPU) | Counters every 10 steps, bodies on request; held steps when contact storage overflows | three-avbd-specific; `storage.perBody` opt-in sizes storage up front (FINDINGS 2026-12-04 "Held steps in Worlds without geometry", STE-3699). |
| Determinism | Cross-platform possible | Same device, with conditions | Not a speed-up; listed because sleep, CCD and clash defaults trade against it. |

Missing or opt-in only, in one list: sleep default; CCD default; `directPrimal`/`directDual` defaults; `gridLevels:
'median'` default; per-island extra iterations; resting-contact narrowphase recycling; a broadphase that does not pay
for unchanged statics (not verified whether it does today); more than 64 large bodies (S5).

---

## 6. Plan

Sizes: **S** ≈ one PR of a few days, **M** one to two PRs, **L** several PRs or a design first. "Decision" means the
owner must choose before or during the item (§7). Existing Linear keys are reused where the scope matches.

### 6.1 First: the demos the owner named

| # | Item | Size | Depends on | Library change | Decision |
|---|---|---|---|---|---|
| 1 | **Rapier demo page v1.** One page (`examples/rapier-demos.html`) that lists Rapier's 3D web demos (§3.3), builds each from one engine-neutral scene description through two adapters (Rapier JS 0.21.0, already a dependency, and the three-avbd `World`), runs them side by side or one at a time, and has a scale control that multiplies the demo's count constant (rows × columns × layers, pyramid base, rope count). Each demo shows its status from §3.3; blocked demos say what is missing. First batch: the 35 "runs today" and the clear "approximated" ones (faceted cylinders labelled). Scenes are rewritten from the parameters, not copied (Rapier is Apache-2.0; no code is copied). Reuse `src/comparison/view.ts` rendering and the side page's timing. | M (L for all 90) | — | **None** | D1, D2 |
| 2 | **RC car v0 through destructible structures.** Jointed car on existing joints: chassis, hinge trailing arms with a PD position motor as spring-damper and hinge limits as travel stops, steering hinges with position motors, wheel hinges with velocity motors, sphere wheels, its own collision group; keyboard and touch input through `setMotor`; camera follows the chassis from async reads (`interpolate`). Targets: breakable walls and towers (`breakForce` joints, as `Breakable Wall (600)`), loose block stacks, a ramp. Small RC scale (wheels ~3–5 cm) needs `dt` and `ccd` checked. | M | — | **None** | D3, D4 |
| 3 | **Character controller v0** as an example: §4.5 option A built in `examples/` from `querySnapshot` (capsule sweeps), the static-mesh queries and `moveTo`; slopes, autostep, snap to ground, pushing boxes; a level with stairs, slopes, a moving platform and a pile. | M | — | **None** | D5 |
| 4 | Port Rapier's Vehicle-joints and Character-controller scenes into the page from item 1 (they stay "blocked" until items 6 and 9; the page shows our own car and character beside them meanwhile). | S | 1, 2, 3 | None | — |

### 6.2 Joints for vehicles and the joint demos

| # | Item | Size | Depends on | Library change | Decision |
|---|---|---|---|---|---|
| 5 | Spring damping (`SpringOptions.damping`), K0 [STE-3335](https://linear.app/sbobyn/issue/STE-3335). | S | — | Yes | — |
| 6 | Slider (prismatic) with limits and velocity/position/PD motors, K4 [STE-3339](https://linear.app/sbobyn/issue/STE-3339); `collide` option on joints. | M | — | Yes | — |
| 7 | RC car v1: slider suspension (Rapier's layout); port Rapier's Vehicle joints demo; promote the helper to `three-avbd/vehicle` if it holds up. | S | 2, 6 | Optional entry | D3 |
| 8 | Rope joint (`maxDistance`). | S–M | — | Yes | — |
| 9 | Axis locks (`lockTranslations`, `lockRotations`): dynamic characters, Locked rotations demo, planar slabs for 2D scenes. | M | — | Yes | D6 |
| 10 | Generic joint (axis masks, per-axis limits and motors), only if a demo or user needs it beyond 6 and 8. | L | 6, 8 | Yes | D7 |
| 11 | Hinge limit ranges beyond (-π, π) and the STE-3745 limit jump; ball-joint motors. | M | — | Yes | — |

### 6.3 Gameplay

| # | Item | Size | Depends on | Library change | Decision |
|---|---|---|---|---|---|
| 12 | `three-avbd/character`: promote item 3 to the library with the §4.5 API and tests (static exactness, snapshot age bounds, pushes). | M | 3 | Yes (new entry) | D5 |
| 13 | Snapshot query additions: box and hull sweeps, AABB query, type/sensor/predicate filters. | M | — | Yes | — |
| 14 | Contact force events, G6 [STE-3333](https://linear.app/sbobyn/issue/STE-3333). | M | — | Yes | — |
| 15 | One-way surfaces and solver groups (declarative hooks). | M | — | Yes | D8 |
| 16 | Restitution, G2 [STE-3329](https://linear.app/sbobyn/issue/STE-3329): the research failed its height gate; needs a method before code. Unblocks Newton cradle and Restitution. | L, research risk | — | Yes | D9 |
| 17 | Dominance groups. | S–M | — | Yes | — |
| 18 | GPU batched shape queries, Q2 [STE-3345](https://linear.app/sbobyn/issue/STE-3345), and a GPU character kernel for many characters. | L | 13 | Yes | — |
| 19 | GPU ray-cast vehicle kernel (only if wanted after item 7). | M | 18 helps | Yes | D3 |
| 20 | PID/PD controller helper (host, on async poses). | S | — | Optional | — |

### 6.4 Speed-ups

| # | Item | Size | Depends on | Library change | Decision |
|---|---|---|---|---|---|
| 21 | Land the open default flips: #461 `directPrimal`, #462 `directDual` (small-scene cost), #384 `ccd` (with `ccdInertOpenRows` question answered). Each its own revertable PR. | S each | — | Defaults | D10 |
| 22 | Sleep on by default: measure the shipped scenes and the Rapier page's scenes with and without, decide on resting depth. | M | 1 helps | Default | D10 |
| 23 | Broadphase: measure a large static world (Rapier's `Large world`, `Many static`); if statics are re-binned each step, keep them in a separate persistent structure; `gridLevels: 'median'` default; more than 64 large bodies (S5). | M–L | 1 | Yes | — |
| 24 | Resting-contact narrowphase recycling (skip pair tests whose relative pose barely changed). | M | — | Yes | — |
| 25 | Per-island extra iterations. | L, design | — | Yes | — |

### 6.5 Coverage and later

| # | Item | Size | Depends on | Library change | Decision |
|---|---|---|---|---|---|
| 26 | Shapes: half-space, segment/triangle, round shapes (border radius on box/hull), voxels, dynamic triangle meshes, convex decomposition in `cook`. | M each | — | Yes | D11 |
| 27 | Joint enable/disable and rewire; collider-level enable; shape change at runtime. | S–M | — | Yes | — |
| 28 | Rapier page v2: every 3D demo row moves from "blocked" as features land; the 2D list by the route chosen in D6. | M | 1, features | None | D6 |
| 29 | Multibody joints, URDF/MJCF: not planned unless the owner wants robotics. | — | — | — | D12 |

**What ships without library changes:** items 1, 2, 3 and 4 (the comparison page with the 35 runnable and most of the 53 approximated 3D demos, the RC car
through destructible structures on hinges, and a snapshot-based character controller), plus item 28's page work as
features arrive.

---

## 7. Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| D1 | Demo page shape: one page with an engine toggle, or side by side (two canvases, as `compare-side.html`)? Rapier JS runs on the main thread: at scale-up it will slow the page. Run Rapier in a worker? | Side by side at small scale, toggle at large scale; Rapier in a worker if the page should stay responsive. |
| D2 | Scale-up semantics: multiply the count constants (more of the same) or tile the scene (N copies)? | Count constants where the demo has one, tiling otherwise; show body counts. |
| D3 | Vehicle: jointed only, or also a GPU ray-cast vehicle? | Jointed now; ray-cast only for many AI cars later. |
| D4 | Destruction style for the RC car: breakable joints (present), loose blocks, or fracture through three-destruction? | Breakable joints and loose blocks first; fracture is a separate integration. |
| D5 | Character: kinematic (snapshot move-and-slide) or dynamic capsule, and what staleness of dynamic obstacles is acceptable? | Kinematic first (§4.5 A), dynamic after axis locks. |
| D6 | 2D: a public 2D World, 3D slabs with axis locks, or skip Rapier's 2D list? | Slabs with axis locks for the scenes that matter; no public 2D World now. |
| D7 | Generic joint as the joint core, or typed joints only? | Typed joints (slider, rope) first; generic if a real need appears. |
| D8 | Hooks: accept declarative rules only (one-way, solver groups), no JS per-pair callbacks? | Yes: per-pair JS callbacks cannot run synchronously in a GPU step. |
| D9 | Restitution: fund another method attempt, given the failed gate? | Yes, but after the vehicle and character work. |
| D10 | Default flips: `directPrimal`, `directDual`, `ccd`, sleep, `gridLevels: 'median'`. | One revertable PR each with measurements, `directPrimal` first. |
| D11 | Which missing shapes matter for users (round shapes, voxels, dynamic trimeshes, half-space)? | Half-space and round boxes first (cheap, common); voxels only with a voxel game in mind. |
| D12 | Multibody joints and robot loaders: in scope? | Not planned. |
| D13 | Timing against the 0.5.0 release. Items 1–3 need no library change and could start before it. | Owner's call. |

---

## 8. Not verified

- That rapier.rs/demos currently serves the build of `475caa3`; the page was not opened.
- Body counts of demos whose counts are computed in loops not read here (the table gives the source constants).
- Feature detection in §3.3 is a text scan with the corrections listed; a feature used only through a helper module
  (`examples3d/utils/`) can be missed.
- Whether three-avbd collides kinematic (moved fixed) bodies with fixed bodies; whether its broadphase re-bins fixed
  bodies every step.
- Rapier soft-body, multithreaded and SIMD performance; only the single-thread compat build was measured (COMPARISON §3).
- Whether three-avbd's hinge trailing-arm suspension gives a drivable car at RC scale (item 2 is where it is found out).
- Linear states other than STE-3787, STE-3329, STE-3333, STE-3339 and STE-3345 (read 2026-12-11, all Backlog).
