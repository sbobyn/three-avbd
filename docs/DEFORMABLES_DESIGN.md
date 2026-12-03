# Deformables in the AVBD solver: particle block, element table, kinematic targets, scene spec v2 — design proposal, 2026-12-03, STE-3654

Status: **approved 2026-12-03, implementation in progress.** Source inspected: `main` at `11cf7fb`
(every `file:line` below is at that commit). It follows the owner's direction of 2026-12-03:
grow the one AVBD solver loop to cover deformables, with no second solver. It builds on the
approved [solver split](SOLVER_SPLIT.md) (PRs 1 to 4 merged; PR 5 `SolveStage3D`, PR 6
`CollisionStage3D` and PR 7 2D not started), the [scene spec](SCENE_SPEC.md) and the
[buffer descriptor](../src/avbd3d/gpu/buffer-descriptor.ts). Nothing was run except greps and a
text extraction of the AVBD paper (Giles, Diaz, Yuksel, SIGGRAPH 2025) from its public project
page. No benchmark was run and no performance claim is made. A bare `:line` means
`src/avbd3d/gpu/solver.ts`.

## Conclusion first

- **PR 5 (`SolveStage3D`) should go ahead now, with three named changes that are
  behaviour-neutral for rigid-only scenes** (§6): the per-colour primal dispatch is a list of
  `(pipeline, argument slot)` entries, one per block kind present (today one entry); the
  stage's pre-passes (today `warmStartBodies` on its own layout and `prepareWorldAnchors`) are a
  list of passes that each bring their own small layout, so a targets pass can be added later
  without editing the stage; and a test pins every 3D pipeline layout at no more than eight
  storage buffers. PR 6 (`CollisionStage3D`) can go ahead unchanged. PR 7 (2D) is unaffected.
- **Block representation (§2):** a particle is a slot in the existing body buffer with the
  existing 160-byte `Body` record, marked by a new shape code, with identity rotation and zero
  moment. Particles occupy one contiguous index range that starts at a multiple of 256, so every
  colour bucket lists its rigid bodies before its particles and the split point already exists
  in the colouring histogram. A second primal pipeline (`primalParticles`, 3×3 solve) on the same
  bind-group layout solves the particle part of each colour; the rigid `primal` is not touched.
- **Element table (§3):** elements are records in the existing joint buffer (160 bytes, the
  `Joint` stride), told apart by new type codes in `joint info`. Springs and hard attachments
  for D1 need no new record type at all: today's `T_SPRING` and world `T_JOINT` already work on a
  particle. D1 adds one type, a distance element with the paper's stiffness ramp (Eq. 16) or a
  hard multiplier. Elements touching three or four blocks (D3, D5) need the topology kernels
  generalised from two endpoints to four.
- **Why this shape:** the solve layout and the topology layout each bind exactly eight storage
  buffers today, the WebGPU default per shader stage. Any design that gives particles or elements
  a buffer of their own needs a ninth binding in both, which default devices do not have.
  This design adds **no binding** to any existing layout; the only new layout is a four-buffer
  targets pre-pass.

## Terms

- **Block:** the unknowns one primal thread solves for, in one colour pass. Today every block is
  a rigid body with 6 degrees of freedom (DOF): position and orientation.
- **Particle:** a block with 3 DOF (position only), with mass and a radius.
- **Element:** anything that couples blocks and contributes, for each block it touches, a force
  and a 3×3 (particle) or 6×6 (rigid) Hessian block. Joints, springs and contacts are elements in
  this sense; this document adds distance, membrane, bending, tetrahedron and attachment elements.
- **Hard element:** infinite stiffness, held by the augmented Lagrangian: a stored multiplier λ
  and a penalty k that ramps (paper Eq. 12) and is warm-started (Eq. 19).
- **Ramped element:** finite material stiffness k*; the penalty k ramps up to k* and no λ is
  stored (paper Eq. 16: "for forces with finite stiffness, we use a similar formulation as
  Equation 12 that ramps up the stiffness, but up to the actual stiffness of the force").
- **Energy element:** an elastic energy (membrane, Neo-Hookean tetrahedron) evaluated with its
  own material parameters, as in VBD, with no λ.
- **Kinematic target:** a pose (or later a scalar) written from outside the solver each frame,
  for example a bone. Read on the GPU; never read back.
- **Colour, colour bucket:** the Jones-Plassmann graph colouring (`src/core/wgsl-topology.ts`);
  blocks of one colour share no element and are solved in parallel in one dispatch; a colour
  bucket is the list of a colour's blocks.

## 1. What exists today that assumes "block = 6-DOF rigid body"

### 1.1 GPU records and buffers (`src/avbd3d/gpu/layout.ts`, `buffer-descriptor.ts`)

| Item | Where | The rigid assumption |
|---|---|---|
| `Body` record, 40 f32 = 160 B | `layout.ts:15`, struct `layout.ts:219-230` | Rotation, initial/inertial rotation, principal moments and angular velocity are always present. Every lane is used: `pos.w` friction, `initialPos.w` lifecycle flags, `size.w` mass (0 = fixed), `moment.w` bounding radius, `inertialPos.w` last-moved step, `vel.w` previous up velocity, `angVel.w` shape code |
| Shape codes | `layout.ts:147-151`; written `:1106` | 0 box, 1 sphere, 2 sail, ≥ 3 hull plus its hull offset. There is no code below 0; a new kind must be negative |
| `Joint` record, 40 f32 = 160 B | `layout.ts:77`, struct `layout.ts:232-243` | Linear and angular rows of a two-body joint; a spring reuses `penLin.w` (stiffness) and `rA.w` (rest length) |
| `joint info`, `vec4i` per joint | `wgsl-solve.ts:39`; descriptor row `buffer-descriptor.ts:226` | `(type, bodyA (−1 = world), bodyB, metadata)`: exactly two endpoints. Types `T_JOINT = 1`, `T_SPRING = 2` (`layout.ts:153-154`) |
| `Manifold` record | `layout.ts:118-120`, struct `layout.ts:245-248` | `ids.xy` = two bodies; contact anchors are body-local, rotated by the body's quaternion |
| Adjacency size | `buffer-descriptor.ts:249` | `2·bodies + 1 + 2·(joints + manifolds)`: two endpoints per constraint |
| `Params` | `layout.ts:265-305` | `bodyCount`, `jointCount`; two spare words `pad0`, `pad1` (`layout.ts:301-302`) |
| Per-slot buffers | `buffer-descriptor.ts:166-206` | filters (8 B), body aux (16 B), reference poses (32 B), grid (16 B + table), colours (12 B + histogram) are all sized by body capacity and indexed by body slot |
| `BUFFER_DESCRIPTOR_VERSION = 1` | `buffer-descriptor.ts:290` | "bumped when a stable row, record field or bit changes meaning" |

### 1.2 WGSL kernels (`src/avbd3d/gpu/wgsl-solve.ts`)

| Kernel / function | Where | The rigid assumption |
|---|---|---|
| `Acc` | `:60-66` | A 6×6 system (three 3×3 blocks plus two right-hand sides) held in registers |
| `addJoint` | `:115-165` | Joint rows with angular Jacobians; springs at `:123-134` use the full stiffness with no ramp |
| `pairBody`, `evalContact` | `:177-180`, `:196-231` | Lever arms from body rotations; displacement includes `qsub(rot, initialRot)` |
| `warmStartJoints` | `:235-260` | Runs only for `T_JOINT`; springs are never warm-started or ramped |
| `warmStartBodies` | `:293-335` | Integrates rotation (`qadd`) and angular velocity; wind only for `SHAPE_SAIL` |
| `primal` / `primalColor` / `accumulate` | `:351-356`, `:397-430`, `:436-501` | Inertia `m/dt²` and `I/dt²` (`:440-447`); a moment of 0 would make the angular pivots 0 |
| `finishBody` | `:504-558` | 6×6 LDLᵀ with a pivot floor; with zero moments `D4..D6` are 0 and the solve divides by zero |
| `dualJoint`, `dual` | `:562-635`, `:665-670` | Dual update for `T_JOINT` rows; one dispatch over `jointCount + manifolds` |
| `updateVelocities` | `:672-684` | Angular velocity from `qsub` |

The kernels that are already correct for a block with identity rotation and zero moments and
angular velocity are `warmStartBodies` (rotation stays identity), `updateVelocities` (angular
velocity stays 0), `addJoint` for a `T_SPRING` or a ball-only `T_JOINT` whose anchor on the
particle is 0 (the angular Jacobian is 0), and `evalContact` for a sphere-feature contact (it
uses the step-start rotation, `:203-206`). Only `accumulate`/`finishBody` must not see a particle.

### 1.3 Bindings: the budget is already spent

Counted from `createLayouts` (`:832-866`) and `TopologyStage` (`src/core/topology-stage.ts:60`).
"Storage" counts read-only and read-write storage buffers; uniforms do not count against
`maxStorageBuffersPerShaderStage`, whose WebGPU default is 8.

| Layout | Storage buffers | Count |
|---|---|---|
| `solve 3d` (`:845`), also used by `prepareWorldAnchors` (`:597-603`) | bodies, joints, joint info, contacts, adjacency, colours, counters, manifolds | **8** |
| `topology 3d` (`topology-stage.ts:60`, extra `:890`) | bodies, joints, joint info, manifolds, counters, adjacency, colours, contact points | **8** |
| `contacts 3d` (`:844`) | 8, or 9 with hulls (hulls are switched off below a limit of 9, `:718`) | 8 / 9 |
| `broadphase 3d` (`:843`) | 7 | 7 |
| `integrate 3d` (`:847-854`) | bodies, body aux | 2 |
| `args 3d`, `refs 3d` | 3, 2 | — |

So a separate particle buffer, element buffer or targets buffer bound in the solve or topology
layout makes it nine. The downstream consumer three-destruction already runs a fallback when
the ninth binding is missing (hulls collide as boxes), which is the same failure mode.

### 1.4 Topology and colouring (`src/core/wgsl-topology.ts`)

`TopologyStage` is dimension-neutral (it takes the solver's prelude and accessors), but it is
**not arity-neutral**: `endpoints(id)` returns a `vec2i` (`:39`), `fillEndpoints` loops over two
(`:55`), and the colouring's `neighbour(b, e)` returns the single other endpoint (`:143`).
Elements with three or four endpoints need these generalised (D3). Two-endpoint elements,
including every D1 element, need no change. `dynamicBody` is "mass > 0 and enabled"
(`layout.ts:360-362`), so a particle with mass is coloured like any body. Colour buckets keep
index order within a colour (`colorCount` `:253`, `colorScatter` `:297`: a colour-major
histogram over 256-body workgroups, then a stable rank), which §2.3 relies on. There are at
most 64 colours (`MAX_COLORS`, `core/gpu-layout.ts:11`).

### 1.5 Host code (`solver.ts`)

- `GpuSolver3D` is built from a CPU reference `Solver` (constructor `:703`) and packs `Rigid`
  objects (`pack`, `:1079`). Bodies are spatially sorted by Morton order (`:747`, `:464`), which
  would interleave particles with rigid bodies.
- The step dispatches every per-body kernel over `bodyCount` (`groups(N)`, `:2060-2070`,
  `:2104`, `:2122`) and one `primal` pipeline per colour (`:2108`).
- `writeJoint` (`:1112`) and `appendJoints` (`:1516`) accept `Joint | Spring` and two body indices.
- Outside the solver, consumers that read the body buffer would see particles: `BodyMesh`
  (`src/lib/mesh.ts:7`), the GPU raycast (`raycast.ts:84-107`, which treats an unknown shape as a
  box), the SDF bridge, contact events, and three-destruction (pinned to 0.3.0).

### 1.6 CPU reference (`src/avbd3d/ref/`)

- `Rigid` (`body.ts:13-62`) always has orientation and moments; `Force` (`body.ts:76-112`) has
  exactly `bodyA` (nullable for the world) and `bodyB`; `BodySystem` is the 6×6 system
  (`body.ts:65-73`).
- `Solver.step` (`solver.ts:137-223`) walks bodies newest-first, builds the 6×6 system and calls
  `solve6` (`:206`).
- `Spring` (`forces.ts:325-381`) is the demo's: full stiffness, empty `updateDual` (`:380`), no
  Eq. 16 ramp. A finite-stiffness `Joint` does ramp (penalty capped at its stiffness). **This
  matters for the paper cases**: the AVBD paper's spring-ratio results (Figs. 2 and 4) rely on
  Eq. 16, which today's 3D `Spring` does not implement. The 3D reference is a bit-identical port
  of the C++ demo, checked by `tests/avbd3d-ref.test.ts` against `tests/fixtures/oracle3d`, so the
  ramp must be a new, opt-in element (§3, §7), not a change to `Spring`.
- There is no `vbd` comparison mode in 3D. The 2D oracle has one (`src/avbd2d/ref/solver.ts:29-32`,
  `:148-152`: hard rows become springs of `vbdStiffness`, no λ, α = 0).
- The 3D reference has no spheres (PLAN Stage 6), so particle-versus-rigid contact has no CPU
  oracle today.

### 1.7 Scene spec (`src/scene/spec.ts`)

`SceneSpec3D` (`:112-134`) holds rigid `bodies`, two-endpoint `constraints` (joint, spring,
ignore-collision), hulls, SDF fields and spawns. `SCENE_SPEC_VERSION = 1` (`:8`) and the
validator rejects any other version (`:244`). `sceneHash` walks every field, including
`version`, and skips `undefined` keys (`:202-238`); it does not treat typed arrays specially.

## 2. Block representation

### 2.1 Options

| | A. Unified record (recommended) | B. Separate particle buffer |
|---|---|---|
| Storage | A particle is a slot in the body buffer, `Body` record, `angVel.w = SHAPE_PARTICLE` (−1) | Own buffer, 64-byte record (pos+mass, initialPos+flags, inertialPos, vel) |
| New bindings | None | +1 in solve (9), +1 in topology (9), +1 in broadphase and contacts for particle collision |
| Index space for colouring and adjacency | One, as today | Needs one anyway (blocks share colours and adjacency), so particle ids are offset into it, and every per-body kernel learns two record types |
| Collision (D1/D2) | Particles are spheres to the existing broadphase and narrowphase; filters, aux (gravity scale, damping), reference poses work per slot | New narrowphase paths |
| Bytes per particle | 160 record + 16 aux + 8 filters + 32 reference poses + ~16 grid + 12 colours + 8 adjacency header ≈ 252 B | ~64 record + its own per-slot extras |
| Rigid kernels | Unchanged; the rigid primal must skip particles (§2.3) | Unchanged |

Option B fails the binding budget on default devices in the two layouts every step uses. Its
memory saving is real (about 100 B per particle) but buys nothing that cannot be added later as
a compact record behind a descriptor version bump, if a measurement shows the body-record
bandwidth matters. A 100k-particle cloth costs about 25 MB of per-slot state in option A.

### 2.2 The particle record under option A

```wgsl
// A particle in the Body record (no layout change):
// pos        xyz position, w friction
// rot        (0,0,0,1) always: shared joint/contact code rotates anchors by it
// initialPos xyz x-, w lifecycle flags (unchanged)
// initialRot (0,0,0,1)
// size       xyz diameter (as a sphere), w mass (0 = pinned)
// moment     (0,0,0), w radius
// inertialPos xyz y, w last-moved step; inertialRot (0,0,0,1)
// vel        xyz, w previous velocity along up
// angVel     (0,0,0), w SHAPE_PARTICLE = -1
```

`warmStartBodies`, `updateVelocities`, the body aux record (gravity scale, damping), lifecycle
flags and filters apply to particles as they are. The narrowphase tests `angVel.w ==
SHAPE_SPHERE` (`wgsl-collision.ts:161`, `:777-778`); it must also accept `SHAPE_PARTICLE`
(§5). The raycast must skip or sphere-test particles (`raycast.ts:84-107`).

### 2.3 Particle region and the per-colour split

- A solver reserves a **particle region** at construction: `particleCapacity` slots starting at
  `particleBase`, a multiple of 256 (the colouring workgroup, `COLOR_WG`), at the top of the
  body capacity. Rigid bodies keep slots `0 .. bodyCount` as today; World body indices do not
  move. Particles are not Morton-sorted with the rigid bodies (`:747`); they keep their mesh
  order or are sorted among themselves.
- Per-block kernels dispatch over `blockSlots = particleCount > 0 ? particleBase +
  particleCount : bodyCount`. The slots between are empty (mass 0, disabled) and exit at once.
- Within a colour, the bucket lists blocks in index order (§1.4), so it is all rigid bodies,
  then all particles. Because `particleBase` is a multiple of 256, the first particle of colour
  `c` sits at the scanned histogram entry `(c, particleBase / 256)`, which colouring already
  computes. `argsColors` writes two argument triples per colour (rigid part, particle part)
  instead of one; the argument buffer (internal) grows by `3 · MAX_COLORS` words and
  `particleBase` goes in a spare `Params` word (`pad0`).
- The step runs, per colour: `primal` over the rigid part (exactly today's dispatch), then, only
  when the solver has particles, `primalParticles` over the particle part. A rigid-only scene
  encodes exactly what it does today, so the step trace digests hold.

*Correction, 2026-12-03 (D1-3, as built):* the rigid `primal` does not take its count from the
argument triple: it reads `colorStarts[c + 1] − colorStarts[c]`, so with the colour-major
histogram above it would also solve the particles of its colour. A solver with a particle region
therefore lays its histogram out rigid-first: entries for the rigid workgroups
(`g < particleBase / 256`) of every colour, then those of the particle workgroups. The scanned
colour starts then cover the rigid parts only (so `primal` is unchanged and solves rigid bodies
only), and each colour's particle part is read from the second half (`particleBucket`). The
remapped `colorCount`/`colorStarts`/`colorScatter` and the extra argument triples are compiled
only into particle solvers (`makeTopologyWGSL(…, particleHistogram)`), so rigid-only solvers
compile the same modules. `pad0` holds `particleBase` as an f32 value (exact below 2²⁴), and the
struct field keeps its name. The argument buffer grows by `3 · MAX_COLORS` words only with a
region. The region also counts in `bodyCapacity` (default: room for 1024 more rigid bodies, then
`maxParticles`); the gap slots are written as disabled empty records.

### 2.4 The 3×3 local solve

`primalParticles` uses the same gather loop as `accumulate` over the block's adjacency (joints,
elements, contact pairs), keeping only the linear rows:
`H = (m/dt²) I + Σ k JᵀJ (+ lumped geometric stiffness)`, `f = (m/dt²)(x − y) + Σ Jᵀ F`, then
`Δx = −H⁻¹ f` by a 3×3 LDLᵀ with the same relative pivot floor as `finishBody`. Energy elements
add their per-vertex 3×3 Hessian block directly (VBD: each vertex needs only its own diagonal
block). It reuses `primalChunks`/clashing-colour serialisation and the lanes-per-body split, with
its own, smaller `partials` array. It is a separate pipeline (same module or a sibling module,
same layout) so that its code does not raise the register count of the rigid `primal`; the
source notes that live registers already cost the rigid primal 60% on mixed piles
(`wgsl-solve.ts:184-186`).

### 2.5 Rods (D4)

A rod segment with an orientation (hair, rope) is a 6-DOF block: a rigid body with the segment's
mass and capsule-like inertia. It needs no third kind. Its stretch-shear and bend-twist
couplings are two-endpoint elements between segments (§3), which fit the joint table and
today's topology. The open risk is conditioning: a thin segment's inertia is very anisotropic,
which the pivot floor may or may not handle well; unmeasured.

## 3. Element table

### 3.1 Options

| | A. Joint table with new types (recommended) | B. Separate element buffer(s) | C. Packed element arena |
|---|---|---|---|
| Where | Existing joint buffer and joint info; new type codes | Own records and own endpoint table | Joint buffer viewed as `array<vec4f>` by element kernels, records of 2-10 vec4 |
| New bindings | None | +1 or +2 in solve and topology (9-10) | None |
| Record size | 160 B (joint stride) | Per type (tet ~64-80 B, triangle ~48 B) | Per type |
| Topology | Two-endpoint types unchanged; 3-4 endpoints need the generalisation below | Same generalisation plus a new item kind | Endpoint lookup by offset; info no longer one row per record |
| Dual and warm start | Existing dispatch over `jointCount` covers it | New dispatches | Existing dispatch, offset indirection |

Option A is the only one that fits the bindings and keeps one dual dispatch. Its cost is
memory: 160 B per element. Option C is the later optimisation if that is measured to matter;
it needs a descriptor version bump and a redesign of `joint info` indexing, so it should not
be built before a tet benchmark exists.

### 3.2 Dispatch and gathering

- Type codes extend `T_JOINT = 1`, `T_SPRING = 2`: `T_DISTANCE = 3` (D1), then `T_TRIANGLE`,
  `T_BENDING`, `T_TET`, `T_ROD`, `T_MUSCLE` as phases land. One tagged table, a `switch` on the
  type in `addJoint` and `dualJoint` and a type test in `warmStartJoints`, as today.
- **Endpoints.** `info = (type, e0, e1, metadata)` as today. Types with three or four endpoints
  store `e2, e3` as `u32` in the record's last `vec4` (words 36-39, the joint's `restStart`,
  which those types do not use). The topology kernels gain `arity(id)` and `endpoint(id, s)`
  for `s < 4`; `countEndpoints`, `fillEndpoints` and `neighbour` loop over them. For two-endpoint
  records the loops visit the same endpoints in the same order, so rigid adjacency and colours
  stay bit-identical (guarded by `tests-gpu/pending-colors.gpu.test.ts`).
  - *Correction, 2026-12-03 (D1-4, as built):* the type branches are not compiled into every
    solve module. The exported `solveWGSL` is the custom-solve contract, its SHA-256 pinned
    (`tests/damping.test.ts`, `tests/world-anchors.test.ts`), and live registers are what the rigid
    primal is sensitive to. So `T_DISTANCE` code goes only into a solve-module variant chosen at
    construction from the reference (`DistanceCode` in `wgsl-solve.ts`): `none` (every rigid-only
    solver: the modules it compiled before), `particles` (`warmStartJoints` and `dual` handle the
    element; the rigid `primal` text is unchanged) and `rigid` (also a first branch in `addJoint`
    to a separate `addDistance`). The native-sensor primal and dual follow the same variant.
    `primalParticles` always has the particle side. A custom solve module refuses distance
    elements, and `seedFrom` refuses a reference that needs another variant. Element types added
    later at run time (D1-7) would need the variant switched or chosen up front.
- **Adjacency size** becomes `2·blocks + 1 + endpointEntries`, where the host tracks
  `endpointEntries = Σ arity` over records plus `2·manifolds`. That is an internal row.
- A block gathers its incident elements exactly as today: one adjacency list per block,
  constraint ids below `jointCount` read from the joint table, ids above from the manifolds.

### 3.3 Where λ and k live, and materials

- Hard and ramped rows keep the joint's convention: per-row current penalty `k` in a `pen` vec4,
  per-row `λ` in a `lam` vec4, per-row stabilisation reference `C(x⁻)` in a `c0` vec4, and the
  material stiffness `k*` in the `.w` lane (`≥ HARD` means hard, per `core/gpu-layout.ts`).
  Hard rows: λ update and ramp (Eq. 12), warm start `λ ← αγλ`, `k ← clamp(γk)` (Eq. 19).
  Ramped rows: `k ← min(k + β|C|, k*)` and no λ (Eq. 16). A record carries up to four rows.
  - *Correction, 2026-12-03 (D1-4, as built):* the one-row distance element uses lane x of
    `pen`, `lam` and `c0Lin`, with `k*` in `penLin.w` (so `jointActive` and `disableConstraint`
    work on it unchanged) and the rest length in `rA.w`, as a spring's; every other word is 0
    (`DISTANCE_RECORD`, layout.ts `T_DISTANCE`). Cold bodies reset it as a joint's rows
    (λ 0, penalty `min(PENALTY_MIN, k*)`), which the reference, having no cold flag, never does.
  - *Note, 2026-12-03 (found in D1-1):* in steady state the ramp is limited by the per-step
    warm-start decay `k ← γk` of Eq. 19. The two balance near `k = √(nβW / (1 − γ))` for `n`
    iterations and load `W`, so a ramped element much stiffer than its load needs never reaches
    `k*` at rest: in the paper's Fig. 2 case (`tests/avbd3d-particles.test.ts`) the stiff element's
    penalty settles near 2.2e4 against a material stiffness of 1e6 (extension 4.7e-4, analytic
    1e-5). D1-4's GPU distance element inherits this, since it follows the same equations.
- Energy elements carry their material in the record: Lamé parameters or stretch/shear/bend
  stiffness, thickness, damping, rest area or volume, and the inverse rest shape `Dm⁻¹`.
- **Per-vertex and painted material** (D5, D6) is resolved when elements are built: an
  element's parameters come from its vertices' painted values (for example their average), and
  repainting rewrites the affected element records from the host or a GPU pass. There is no
  material table bound in the solve, so no binding is spent on it.

### 3.4 Contribution shapes

For block `i`, each element adds a force `f_i` (gradient of its energy with respect to `x_i`)
and a Hessian block `H_ii` (3×3 for a particle, 6×6 for a rigid body). Off-diagonal blocks are
never needed, which is what makes the per-block gather work.

| Element | Endpoints | Rows / energy | `f_i`, `H_ii` |
|---|---|---|---|
| Distance (D1) | 2 blocks; anchor on a rigid body, 0 on a particle | `C = ‖x_a − x_b‖ − L`, one row; hard (λ) or ramped (Eq. 16) | `F = kC + λ`; `f_i = ±n F`; `H_ii = k n nᵀ` plus the lumped geometric term, as `addJoint` does for ball joints (paper Sec. 3.5); a rigid endpoint adds `r × n` rows |
| Attachment to a target (D1/D2) | 1 block, target pose in `rA` | World ball joint (`a = −1`, today's `T_JOINT`, angle lock off): `C = x_b + R_b r_b − p_target`, 3 rows, hard or ramped | Exactly today's `addJoint` path |
| Particle–rigid attachment (D1) | particle + rigid body | Today's ball `T_JOINT` with the particle anchor 0 | Today's path; the rigid side gets its 6×6 rows |
| Triangle membrane (D3) | 3 particles | `F = Ds Dm⁻¹` (3×2); StVK or stretch/shear energy × rest area | `f_i = −A ∂ψ/∂x_i`; `H_ii` 3×3, projected to positive semi-definite |
| Strain limit (D3) | 3 particles | Hard inequality on the largest singular value, `λ ≥ 0` like a contact normal | Rows as distance, bound clamped |
| Bending (D3) | 4 particles (edge and its two opposite vertices) | Quadratic isometric bending `½ k Σ Q_jl x_j·x_l` (constant `Q`), or dihedral angle when a rest angle must change (D9) | Quadratic: `f_i = k Σ_l Q_il x_l`, `H_ii = k Q_ii I` |
| Tetrahedron (D5) | 4 particles | Stable Neo-Hookean, `F = Ds Dm⁻¹` (3×3), × rest volume | `f_i = −V₀ P(F) Dm⁻ᵀ e_i`; `H_ii` from `∂P/∂F` contracted with column `i` of `Dm⁻ᵀ`, projected |
| Aerodynamic drag/lift (D3) | 3 particles | Per-triangle force from relative wind, linearised implicitly as today's sail (`wgsl-solve.ts:270-291`) | Force in the inertial target or as a damping row |

*Note, 2026-12-03 (found in D1-1):* the particle–rigid attachment row above holds only with the
anchor on the particle at 0. A ball joint with a nonzero anchor on a particle holds a fixed world
offset, because a particle never rotates. A particle hung from a rigid body like a rope is a
distance element, not a ball joint. The scene spec enforces this (§8 note).

**Scaling.** A triangle mesh with V vertices has about 2V triangles and 3V edges, so membrane
plus bending is about 5V elements, and each vertex's adjacency holds about 6 triangle entries
and about 12 bending entries (each bending element touches 4 vertices). A mass-spring cloth
with structural, shear and bend springs has about 4V-6V springs. A tetrahedral mesh has about
5-6 tets per vertex and about 20-24 adjacency entries per vertex. At 160 B per record a
100k-vertex cloth holds about 80 MB of elements and a 100k-vertex tet mesh about 90 MB, plus
the ~25 MB of block state. Each tet is evaluated once per incident vertex per iteration (four
times), as in VBD. None of these sizes or their bandwidth has been measured.

### 3.5 What each later phase adds (fit check, not designed here)

| Phase | Adds | Fits because |
|---|---|---|
| D2 skeleton coupling | Capsule or SDF proxies driven by bones; particle-to-bone hard attachments; particle vs every rigid collider | Proxies are kinematic rigid bodies driven by targets (§4); attachments are world joints fed by targets; collision is §5. A capsule needs a new narrowphase shape |
| D3 cloth | Membrane, bending, strain-limit and aerodynamic elements | Joint-table types; needs the four-endpoint topology |
| D4 rods | Segment blocks and rod elements | Rigid blocks; two-endpoint elements |
| D5 tet soft bodies | Neo-Hookean tets, per-vertex material | Joint-table type with four endpoints; material resolved into records |
| D6 painted flesh | Per-vertex attachments with painted stiffness | Ramped world joints whose `k*` is the painted weight; targets feed the bone poses |
| D7 muscle | Fibre direction per element, activation per muscle | Fibre in the record; activation is a scalar target the targets pre-pass writes into each muscle element (§4), so the solve never binds targets |
| D8 self-collision | Vertex-triangle and edge-edge contacts, continuous detection | Per-step four-endpoint contacts. The manifold record's two-body `ids` (`layout.ts:245-248`) needs a four-body variant (the count word has spare bits), and the topology needs the four-endpoint generalisation D3 already brings. This is the part most likely to need its own design |
| D9 tearing, plasticity | Element removal, vertex splitting, plastic rest change | Removal is today's disable (stiffness 0 makes `jointActive` false, `layout.ts:365-369`); plastic rest change is what `dualJoint` already does for yielding joints (`wgsl-solve.ts:605-634`); splitting needs spare particle slots and endpoint rewrites, which the per-step adjacency rebuild absorbs |
| three-destruction | Plastic metal panels and laminated glass (D9 shells), vehicle suspension and tyres | Shells are D3/D9 elements; suspension is joints and ramped springs (joint limits do not exist today); tyres are a contact/friction model, a collision-side feature outside this table |

*D2 design proposal, 2026-12-03 (awaiting approval): [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md).*

## 4. Kinematic targets

- **Buffer.** `targets`: one record per target, two poses so steps within a frame can
  interpolate (World runs several steps per `update`):

  ```wgsl
  struct Target {
    prevPos: vec4f,  // xyz, w: flags (valid, teleport)
    prevRot: vec4f,
    pos: vec4f,      // xyz, w: scalar value (D7 activation)
    rot: vec4f,
  }  // 64 B
  ```
- **Who writes it.** The host with `queue.writeBuffer` (three.js computes bone matrices on the
  CPU today), or any GPU pass of the application (GPU animation or skinning), through the live
  handle in `solver.buffers().targets`. The solver never reads it back.
- **How a step reads it.** A pre-pass, `applyTargets`, runs first in the solve phase (before
  `warmStartJoints`, which computes `C(x⁻)`), on its own layout: `[params, bodies (rw), joints (rw),
  targets (r), target links (r)]`, four storage buffers. `target links` (internal, host-written)
  says what each driven item is: a body slot (a kinematic collider: the pass sets its velocity so
  that `warmStartBodies` moves it onto the interpolated pose over the step, as `World.moveTo` does
  from the host today), an attachment record (the pass writes `target ⊗ local offset` into `rA`,
  where `setWorldAnchor` writes today, `:1816-1818`), or a muscle element (activation). The
  interpolation factor goes in the second spare `Params` word (`pad1`).
- **Relation to today.** A world anchor is a world joint whose anchor the host rewrites
  (`setWorldAnchor`); a target attachment is the same row with the anchor written on the GPU. A
  kinematic body is a fixed body with a velocity (`wgsl-solve.ts:329-334`); a target-driven body
  is the same with the velocity computed on the GPU. Static bodies are unchanged. The
  inertial-hard world-anchor policy (`wgsl-world-anchor-policy.ts`) applies to target
  attachments unchanged.

*Correction, 2026-12-03 (D1-6, as built):*
- **Records.** The target record is as designed (64 B). `prevPos.w` holds the flags as a float of
  their value (`TARGET_VALID` 1, `TARGET_TELEPORT` 2), as the body record's lifecycle word does.
  `target links` is one 48-byte record per *link*, not per target (one bone drives many
  attachments): `ids` (kind, target, item slot, 0), `local` (the anchor, or the body's position,
  in the target's frame) and `localRot` (the body's rotation in it). Free records have kind 0;
  the pass is dispatched over the highest record in use and bounds-checks with `arrayLength`, so
  no count is needed in `Params`. The link buffer starts at `maxTargets` records and doubles by
  replacement (it is internal; `targets` is never replaced).
- **The pass binds no `joint info`** (it would be a fifth storage buffer). The host checks an
  item when it is linked (a world `T_JOINT` or world-point `T_DISTANCE`, or a fixed rigid body),
  `releaseJoints` drops a released slot's link, and the WGSL skips a body that is dynamic or
  disabled when it runs. A body slot rewritten as another fixed body keeps its link: unlink first.
- **Interpolation.** `pad1` holds how far through the frame the step *ends*
  (`GpuStepOptions.targetFraction`, default 1; step k of n passes (k + 1) / n): positions are
  lerped, rotations slerped (normalised lerp when within 0.9995). An attachment's anchor is the
  pose there applied to `local`; a body gets body-mover.ts's velocities with one step left, from
  where it is to that pose.
- **Teleport rule.** `writeTargets` copies a target's last written pose into `prev`, except on its
  first write or with `{ teleport: true }`: then both poses are the new one and the flag is set
  until the next write. A teleported target is not interpolated, and a driven body is set onto
  the pose with zero velocity (the contacts found at its old pose that step are kept). A
  teleported attachment's anchor jumps before `warmStartJoints` (below), so its particle is
  pulled across the jump gradually.
- **Not driven:** an attachment's angle lock (`rest`; only the anchor point follows the target),
  particles as driven bodies (a particle follows a target through an attachment), muscle
  activation (`pos.w` is unused). Fixed storage refuses `maxTargets` (the budget has no target
  rows). A step that reuses manifolds does not see driven bodies arrive.
- **Attachments lag a moving target as host-written anchors do** (first build, superseded below).
  With the pass before `warmStartJoints`, as designed, it is the host's `setWorldAnchor` on the
  GPU and matches it. The anchor's move over the step then enters `C(x⁻)`, and a hard row's Eq. 18
  stabilization keeps α of it, so a particle trails a target moving at v by up to
  α·v·dt/(1 − α) (α = 0.99). Measured on the M4 Max: a hard ball attachment on a 0.5 m circle at
  1 rev/s (π m/s) trails by 0.758 m at dt = 1/120 and 0.605 m at 1/240, both paths alike.

*Correction, 2026-12-03 (D1-6, owner decision through the STE-3654 lead):* a target's ordinary
motion during a step is a prescribed change, not existing constraint error, so it must not enter
the stabilization reference `C(x⁻)`; a teleport is the opposite, existing error recovered
gradually rather than in one violent step. The pass is two entry points of one module on the same
four-buffer layout and group:
- **`applyTargets`, first among the pre-passes** (before `warmStartJoints`): driven bodies (the
  velocity for ordinary motion, the pose with zero velocity on a teleport), still written before
  `warmStartBodies` reads them, and the anchors of teleported targets, so the jump lands in
  `C(x⁻)`.
- **`moveTargetAnchors`, just after `warmStartJoints`** has taken `C(x⁻)`: the anchors of targets
  moved by an ordinary write, so the step closes the motion.
- **Measured on the M4 Max** (`tests-gpu/targets.gpu.test.ts`), the chain on the 0.5 m circle at
  π m/s:

  | Attachment | dt | Lag | Link stretch | Host-written anchors |
  |---|---|---|---|---|
  | hard | 1/120 | 1.06e-2 m | 7.7e-3 m | 0.758 m |
  | hard | 1/240 | 1.23e-2 m | 8.3e-3 m | 0.605 m |
  | stiffness 1e4 (ramped) | 1/120 | 4.3e-3 m | 8.9e-3 m | 4.3e-3 m |
  | stiffness 1e4 (ramped) | 1/240 | 7.0e-3 m | 8.3e-3 m | 7.0e-3 m |

  A finite-stiffness row has no Eq. 18 term, so when its anchor moves does not matter; the paths
  agree (7.4e-5 and 3.7e-4 m over 240 and 480 steps of the swinging chain, f32 anchors). A 1 kg
  particle hanging on a hard attachment whose target is teleported 0.5 m peaks at 0.72 m/s and
  31.6 N (its weight 10 N) and is within 1.5 mm after 5 s; an ordinary write of the same move is
  closed within the step to 4.5 mm (the iterations' residual) at 59.7 m/s and 7.2 kN.
- **The host path is unchanged.** `setWorldAnchor` writes before the step, so a host-moved hard
  world anchor still lags as above; targets are the supported route for moving attachments, and
  `setWorldAnchor` for placing or occasionally moving one.
- **The inertial-hard policy.** `prepareWorldAnchors` (after `warmStartJoints`, after
  `moveTargetAnchors`) zeroes such a row's `C(x⁻)` and raises its penalty floor; it reads neither
  `rA` nor anything `moveTargetAnchors` writes, so the two commute and no order is needed. Under it
  a target-driven attachment equals host-written anchors (3.9e-5 over 90 steps, pivot error
  8.3e-7 m), and a teleport is closed at once rather than gradually: the policy's current-error
  rule takes precedence over the teleport rule for its rows.

## 5. Collision for particles (D1/D2) and what waits for D8

- **In D1/D2:** a particle collides as a sphere of its radius with boxes, spheres and hulls
  through the existing broadphase and narrowphase (one contact per pair, `SPHERE_FEATURE`). The
  only changes are WGSL: the narrowphase and broadphase treat `SHAPE_PARTICLE` as a sphere, and
  `findPairs` skips particle-particle pairs before emitting them (cheaper than a collision-group
  filter, which would still emit and reject candidates). Pairs between blocks of one element are
  excluded as joint-connected pairs are today. Friction and the stick state work unchanged on the
  linear rows. D2 adds capsule proxies (a new shape in the narrowphase) and, if wanted, particles
  against SDF bodies, which needs a sphere query in the SDF pass (not checked).
- **Limits accepted in D1/D2:** collision is per vertex, so a rigid edge can pass between cloth
  vertices; there is no continuous detection, so fast particles can tunnel thin colliders.
- **Deferred to D8:** particle-particle and self-collision (vertex-triangle, edge-edge),
  rigid-versus-triangle contact, continuous collision detection.

*Correction, 2026-12-03 (D1-5, as built):* the changes are not WGSL only, and the WGSL is not in
the default modules. The broadphase and every contacts module are pinned (hashes and frozen
baselines), so a solver with a particle region compiles particle variants
(`makeBroadphaseWGSL(true)`; `makeParticleContactsWGSL(hulls, sensors, witness)`, composed from the
same options as the box witness) and a rigid-only solver compiles what it did. The host side
also changed: collision is dispatched over the block slots (§6 correction), the particles' radii
take part in the grid cell sizes and the large-body list, the starting pair estimate counts
particle-rigid pairs, and native-sensor activation swaps in a sensor variant of `primalParticles`
(which skips the contacts the sensor preparation marks, as the sensor-proof `primal` does). The
rigid side of a particle contact, its dual and warm start are the rigid code, unchanged:
`evalContact` already handles a particle (§1.2), and `primalParticles` reuses it
(`CONTACT_EVAL_WGSL`, extracted with the rigid module's text unchanged). Friction and the stick
state are as for a rigid sphere: a sphere contact does not keep its anchors when it sticks, so
a particle held on a slope below the friction angle creeps slowly (measured below). A custom
contacts module and collision backends (the SDF bridge) are refused with a particle region, so
particles against SDF bodies remain D2's. The raycast keeps skipping particles (§2.2's choice):
it answers which rigid body a ray hits, and a particle query would be its own call (D1-7).

## 6. What PR 5 and PR 6 must look like so D1 lands without rewriting them

**Answer: PR 5 goes ahead as designed in SOLVER_SPLIT §2/§6, with three named changes. PR 6
goes ahead unchanged. Neither should contain particle code.**

PR 5 (`SolveStage3D`), named changes, all behaviour-neutral (same labels, bindings, encode
order and uploads, so the trace digests and seeded single-step parity hold):

1. **Primal dispatch is a list.** The stage encodes, per colour, a list of
   `{ pipeline, argsSlot }` entries for the block kinds present; today it has one entry
   (`primal`, `IA_COLOR + 3c`), so the encoded commands are identical. D1 appends
   `{ primalParticles, IA_PCOLOR + 3c }` when `particleCount > 0`. The sparse tail
   (`primalSparse`) stays rigid-only until measured.
2. **Pre-passes are a list with their own layouts.** `warmStartBodies` already binds a two-buffer
   layout (`:896-905`) and `prepareWorldAnchors` borrows the solve layout (`:597-603`). The stage
   should own an ordered list of pre-passes, each with its pipeline, layout and group, encoded
   in today's order. D1 adds `applyTargets` to the front of the list without editing the stage.
3. **The binding budget is a tested invariant.** A CPU test with the fake device asserts that the
   solve, integrate and every pre-pass layout use at most eight storage buffers (and records the
   topology layout's eight). This is the guard that stops a later PR from quietly needing a
   ninth binding.

Input record: SOLVER_SPLIT §2's list is right. Two of its scalars get a documented meaning
rather than a new name: `bodyCount` is "block slots dispatched" (`blockSlots` once particles
exist) and `jointCount` is "records in the constraint table" (joints, springs and elements).
`particleBase`/`particleCount` join the record in D1, not in PR 5. Unchanged by D1: the solve
layout and groups, `warmStartJoints`, `warmStartBodies`, `primal`, `primalSparse`, `dual`,
`updateVelocities` (element types extend `addJoint`/`dualJoint` WGSL, not the stage), the pass
constants, the integrate group and the custom-shader check. Custom solve modules
(`shaders.solve`) do not have `primalParticles`; a solver with custom solve shaders refuses
particles, as hulls are refused today below their limit.

PR 6 (`CollisionStage3D`): D1/D2 changes are inside `wgsl-collision.ts` (sphere test, pair skip)
and the dispatch count (`blockSlots` instead of `bodyCount`, `:2060-2070`), which the stage takes
as an input anyway. The collision-backend context needs no kind information. D8 is where the
collision stage may need a new output (four-endpoint contacts); that is out of scope here.

TopologyStage (merged, PR 4) needs nothing for D1: `dynamicBody` covers particles, D1 elements
have two endpoints, and the colour split comes from the existing histogram. D3 brings the
four-endpoint generalisation (§3.2) as its own PR. PR 7 (2D) is unaffected.

*Correction, 2026-12-03 (D1-3, as built):* the topology stage's interface and bindings did not
change, but its WGSL did: the existing histogram does not give a split the rigid `primal` can
use (§2.3 correction), so a particle solver compiles a remapped histogram variant. Collision
is dispatched over the rigid `bodyCount`, not `blockSlots`: particles take no part in
broadphase or narrowphase until D1-5, and the gap below `particleBase` keeps collision threads
off the region. Collision backends, fixed storage and custom solve modules refuse a particle
region. The sparse tail (`primalSparse`) stays rigid-only; the particle parts of tail colours
are dispatched per colour after it. A clashing colour's particle part runs in one workgroup,
chunk by chunk, as `primalChunks` does.

*Correction, 2026-12-03 (D1-5, as built):* collision is dispatched over the block slots now that
particles collide (the gap below `particleBase` exits at once), and `CollisionStage3D` takes a
`particles` option that selects the particle variants of its modules; the collision-backend
context still needs no kind information, since backends are refused with a particle region.

## 7. CPU reference and validation

**Reference first.** Each GPU feature lands after the 3D CPU reference has it, behind opt-in
parameters, with the default reproducing `tests/fixtures/oracle3d` bit for bit
(`tests/avbd3d-ref.test.ts`). `src/avbd2d/ref/` is not changed at all; deformables are 3D only.

- `Particle extends Rigid` with zero moments, identity rotation and a `particle` flag; in
  `Solver.step` (`solver.ts:186-209`) a particle takes a `solve3` path on `lhsLin`/`rhsLin`.
  Forces keep stamping their angular parts, which a particle ignores. Scenes without particles
  run the same code in the same order.
- `DistanceConstraint extends Force`: one row, Eq. 16 ramp for finite stiffness, λ for hard.
  `Spring` stays the demo's.
- `Element extends Force` for three- and four-block elements (D3): registers in every block's
  `forces` list; the `Force` base keeps `bodyA`/`bodyB` for the first two.
- An opt-in `vbd` parameter in the 3D `Solver`, mirroring the 2D one: hard rows become springs of
  `vbdStiffness`, no λ, α = 0, no ramp. It exists so each paper case can show the VBD failure and
  the AVBD fix on one scene.
- `Solver.collisionDetection` (`solver.ts:77`) is where a CPU particle-sphere collision would go;
  the reference has no spheres, so particle contact is validated on the GPU against analytic
  cases (as spheres are today).

**What the GPU is validated against.** Seeded single steps with fixed sequential colours against
the reference (the existing method, `tests-gpu/avbd3d-gpu.gpu.test.ts:38`), extended to scenes
with particles, distance elements and particle-rigid joints; rigid-only digests and parity
unchanged; metric envelopes for long runs.

**Acceptance cases** (parameters from the AVBD paper's captions, extracted 2026-12-03):

1. **Spring chain at a stiffness ratio of 10,000** (paper Fig. 2): 3 rigid blocks and 2 springs,
   top block fixed. Pass: with AVBD at 5 iterations per frame and no substeps, each spring's
   steady extension is within a stated tolerance of the static equilibrium (extension = weight
   below / k); with `vbd` on, the soft spring sags far more (the paper's failure). Fig. 4 is the
   harder variant: 10 blocks, alternating springs, ratio 10,000, between two stationary blocks.
   The existing 3D `Spring Ratio` scene (`ref/scenes.ts:93-104`) uses a ratio of 1,000 and the
   demo's unramped spring, so it is not this case.
2. **Particle chain, mass ratio 1,000, stiff and soft springs** (VBD paper, per the direction;
   parameters not verified): a hanging chain of particles with alternating spring stiffness and
   one particle 1,000 times heavier. Pass: steady extensions match the analytic hanging-chain
   equilibrium within tolerance under AVBD; record the VBD-mode error beside it.
3. **Mass-spring flag hard-attached to a jointed pole** (paper Fig. 5): 1,500 vertices, 6,000
   springs, attached to the pole at two points with hard constraints; the pole is 20 rigid
   segments joined by ball joints with angular springs. Pass: attachment and ball-joint errors
   stay below a stated bound every frame at low iteration counts; no NaN over a long run; pole
   stretch bounded; frame time measured on the M1 and GTX 1080 (not extrapolated).

Analytic particle-collision checks: a particle resting on a box settles within the contact
margin; a particle sliding with friction μ decelerates at μg.

*Correction, 2026-12-03 (D1-8, as built):* case 2 runs with the parameters D1-1 measured (six
unit particles, stiffness alternating 1e3 / 1e4, 10 iterations), not a mass ratio of 1,000, whose
parameters were never verified. With finite elements only and a ratio of 10, plain VBD reaches the
same equilibrium (largest relative error 8.0e-8, AVBD 6.5e-6, means over the last second of 20 s),
so this case shows no VBD failure; Figs. 2 and 4 do. Case 3 is built on the public `World` API, which
has no angular stiffness on a joint: the pole's segments are joined by ball joints with eight
springs across each (four along the pole for bending, four turned 45° about it for twist), and it
is 1,000 particles on 5 segments, not 1,500 on 20 (§10, D1-8). Cases 1 and 2 run on the CPU
reference only (the D1-8 page): the GPU solver has no `vbd` mode.

## 8. Scene spec v2

Additions to `SceneSpec3D`, all optional:

```ts
interface ParticleSpec { position: Vec3; velocity: Vec3; mass: number /* 0: pinned */; radius: number; friction: number }
type BlockRef = { body: number } | { particle: number };
interface ElementSpec {
  type: 'distance' | 'attachment' /* D1 */ | 'triangle' | 'bending' | 'strainLimit' | 'tet' | 'rod' | 'muscle';
  blocks: BlockRef[];            // 1 to 4
  target?: number;               // attachment to a kinematic target
  anchors?: Vec3[];              // body-local anchors for rigid blocks
  stiffness: number | null;      // null: hard; a number: ramped (Eq. 16)
  material?: number;             // index into materials (energy elements)
  rest?: number[];               // rest length, Dm⁻¹, rest angle, ...
  fracture?: number | null;
}
interface MaterialSpec { name: string; params: Record<string, number> }
interface TargetSpec { name: string; position: Vec3; rotation: Quat4 }
// SceneSpec3D gains: particles?, elements?, materials?, targets?
```

- **Explicit, not generated.** The spec stores the particles and elements that are simulated.
  Builders that turn a mesh into a cloth or tet mesh live in `SceneDef` code, so the hash covers
  what runs, not a builder version. Large meshes are held as typed arrays in memory; the hash
  must then walk canonical bytes (SCENE_SPEC already plans this), because `sceneHash` today would
  treat a typed array as an object with string keys (`spec.ts:224-232`), and JSON needs plain
  arrays.
- **Versioning and hash.** `version` is hashed, so raising it for every spec would change the
  `specHash` of every existing scene. Writers emit `version: 1` when a spec has no particles,
  elements, materials or targets, and `version: 2` only when it has some. The validator reads
  both. A v1 spec keeps its bytes and hash; a v2 spec read by an older build fails with the
  existing version message (`spec.ts:244`), which is the wanted behaviour.
- `constraints` keep their rigid-only meaning; anything touching a particle or a target is an
  element. Validation checks block references, arities per type and target indices.
- Loaders: `toReference` builds `Particle`s and elements; `toGpu`/`toWorld` follow the GPU work.
  Spawns stay rigid-only in D1.

*Note, 2026-12-03 (D1-2, as built):* the shape above was adjusted to D1-1. A block reference may
be null in `blocks[0]`: the world (`anchors[0]` a world point), or the target when `target` is set
(`anchors[0]` in its frame). The element type is a union of `distance` and `attachment` only;
later type names are rejected by the validator as not supported yet, and their fields are not
designed. Anchors must be 0 on a particle; `fracture` and `material` are not in the D1 types
(`DistanceConstraint` has no fracture). Particles and elements are plain arrays, not typed arrays.
Details: [SCENE_SPEC](SCENE_SPEC.md#version-2-particles-elements-materials-targets-2026-12-03).

## 9. Public API shape (additive only)

- `World` (D1): `addParticles({ positions, masses | density, radius, friction }) → ParticleSet`;
  `addDistanceConstraints(set, pairs, { stiffness | 'hard' })`; `attach(set, vertex, body | target,
  { local, stiffness })`; `addTarget(pose) → Target` with `target.set(pose)` once per frame and
  `target.drive(body)`. `World.create` gains `maxParticles` (the particle region) and
  `maxTargets`. Nothing existing changes signature; `Body` handles never point at particles.
- Drawing: a `ParticleMesh` (or cloth mesh) reading positions from the body buffer at stride
  `BODY_FLOATS`, as `BodyMesh` does, with no readback.
- D3 onward: `addCloth({ mesh, material, pins })`, `addSoftBody({ tetMesh, material })`, built on
  the same element calls.
- `three-avbd/advanced`: new names beside the old (`SHAPE_PARTICLE`, element type codes, element
  record offsets, `TARGET_RECORD`); `SOLVER_BUFFERS_3D` gains a stable `targets` row and an
  internal `targetLinks` row; `BufferCapacities3D` gains `particles` and `targets`;
  `solver.buffers()` gains `targets` and `particleBase`/`particleCount`.
- **Version bump rule.** `BUFFER_DESCRIPTOR_VERSION` goes to 2 in the PR that first writes a
  particle slot or an element record, because a body slot can then hold a shape code and a joint
  slot a type that version-1 readers do not know. Adding the `targets` row alone is additive and
  does not bump. Generation rules are unchanged; the targets buffer is fixed-size and is never
  replaced.

*Correction, 2026-12-03 (D1-7, as built; [API](API.md#particles-distance-constraints-and-targets-d1-7-2026-12-03-ste-3654)):*
- `addParticles` takes `masses` or a `mass` for each (default 1 kg), not a density: a particle's
  radius is its collision size, not its volume, so a density would not say what it weighs. It
  also takes `velocities`, and returns null (as `addBox` does) when no run of free slots in the
  region holds the set. `ParticleSet` has `pin`/`unpin` (mass 0 and back), `remove`, `slot(i)`
  and `positions`/`velocities` from the last readback.
- `addDistanceConstraints` has a second form for ends that are not all in one set: pairs of
  `{ set, index }`, `{ body, anchor? }` (body-local) or `{ point }` (world), at least one a particle.
  It takes `rest` (default: the ends' distance as the World knows them) and returns a handle with
  `setEnabled` and `remove`. A particle tied to a rigid body is a distance constraint (or an
  attachment at the particle), never a ball joint with an offset on the particle.
- `attach(set, index, target | body | worldPoint, { local?, stiffness? })`: a world point too;
  `local` defaults to where the particle is in that frame now (a target's frame as its last step
  left it, so a pose set this frame then carries it), and `stiffness` to hard.
- `addTarget` returns null when every record is in use; `Target` also has `release(body)`,
  `remove()` and `set(pose, { teleport })`. `drive` needs a fixed body, a body has one target, and
  a driven body refuses `moveTo`.
- `World.create` refuses `maxParticles` or `maxTargets` with fixed storage, and a World with either
  refuses `enableSdfCollisions` (for targets alone this is caution: untested, not known broken).
- The solver gains `GpuSolverOptions.distanceElements` (compile the distance code for elements on
  rigid bodies whatever the reference holds), since a World's solver starts from an empty
  reference; and host methods that write particle slots, distance records and particle ball
  joints at run time. No WGSL or stage contract changed.
- `ParticleMesh` draws instanced spheres (or a given geometry) sized by each particle's diameter;
  no cloth mesh. `three-avbd/advanced` needed no new names: D1-3 to D1-6 exported what the public
  types use.

## 10. Migration as small PRs

Each PR runs `pnpm check`. PRs that change encoding for rigid scenes rerun the solver-split bench
(`pnpm bench3d:gpu small,paper`, interleaved with `main`, SOLVER_SPLIT §6) and must show identical
structural numbers. D1 PRs start after PR 5 and PR 6 merge.

| PR | Change | Guards that exist | Missing, add in the PR |
|---|---|---|---|
| D1-0 (with PR 5) | The three PR 5 changes of §6 | Trace digests (`tests-gpu/step-allocations.gpu.test.ts`), seeded parity, bench | Binding-budget test (§6.3) |
| D1-1 | CPU reference: `Particle`, 3×3 path, `DistanceConstraint` (Eq. 16 / hard), opt-in `vbd` | `tests/avbd3d-ref.test.ts` against `oracle3d` (defaults bit-identical) | Analytic hanging particle chain; paper Figs. 2 and 4 at ratio 10,000, AVBD vs `vbd` |
| D1-2 | Scene spec v2 (particles, distance and attachment elements, targets), hash rule, `toReference` | `tests/scene-spec.test.ts` (every scene bit-identical through JSON); v1 hashes unchanged | v1 hash fixture test; v2 round trip |
| D1-3 | GPU particle block: `SHAPE_PARTICLE`, particle region, `primalParticles`, per-colour split args, descriptor version 2 | Trace digests for rigid scenes; `buffer-descriptor.test.ts`; bench | Seeded single step vs reference for particle scenes; colour-split test (rigid before particles in every bucket) |
| D1-4 | `T_DISTANCE` on the GPU (warm start, ramp, λ, dual); particle-rigid ball joints | Seeded parity | Parity for distance elements; hard-attachment error bound |
| D1-5 | Particle collision: sphere test, particle-pair skip, raycast | Narrowphase, broadphase and sphere checks (`tests-gpu/avbd3d-gpu.gpu.test.ts:104`, `:147`, `:350`) | Particle-on-box rest; friction slide vs μg |
| D1-6 | Targets buffer, `target links`, `applyTargets` pre-pass | World-anchor tests | Attachment tracks a moving target within tolerance; driven collider carries particles; no map/readback on the step path |
| D1-7 | Public API (§9), `ParticleMesh`, an example | `tests/advanced-exports.test.ts`; packed-consumer build | API tests on the GPU through `World` |
| D1-8 | D1 demo: Fig. 5 flag on the jointed pole; a paper-cases page (Figs. 2, 4, particle chain) with an AVBD / VBD switch | — | Acceptance runs of §7; frame times on the M1 and GTX 1080 |

*Correction, 2026-12-03 (D1-4):* particle-rigid ball joints already ran in D1-3 (a `T_JOINT` row
with anchor 0 on the particle, `tests-gpu/particles.gpu.test.ts` 'mixed'), so D1-4 holds the
distance element only. The bench in this row cannot see the distance code's cost to the rigid
primal: rigid-only solvers compile the module they had (§3.2 correction).

**Progress.** D1-1 is implemented (STE-3654): `Particle`, `DistanceConstraint` and `Solver.vbd`
in `src/avbd3d/ref/`, with the acceptance cases measured in `tests/avbd3d-particles.test.ts`;
rigid-only scenes stay bit-identical. Found on the way: a ramped element much stiffer than its
load needs never reaches k* at rest, because the γ decay of Eq. 19 balances the β|C| ramp of
Eq. 16 (Fig. 2 case: stiff extension 4.7e-4, analytic 1e-5).

D1-2 is implemented (STE-3654): scene spec version 2 in `src/scene/spec.ts` with particles,
`distance` and `attachment` elements, materials and static targets; `toReference3D` builds them
and `specFromSolver3D` records them; the GPU and Rapier harness backends refuse them. Every
existing scene keeps version 1 and its hash and bytes (57 pinned in
`tests/scene-spec-v2.test.ts`). No `World` loader exists yet to refuse them.

D1-3 is implemented (STE-3654), 2026-12-03: `GpuSolver3D` packs the reference's `Particle`s
into a particle region (`maxParticles`, `particleBase`, `blockSlots`; rigid bodies keep slots
`0 .. bodyCount`, particles take `particleBase + k` in creation order wherever they were created
among rigid bodies), solves them per colour with `primalParticles` (`wgsl-particles.ts`, 3×3
LDLᵀ with the rigid pivot floor, ball joints and springs), and reports the region in
`buffers()` with `BUFFER_DESCRIPTOR_VERSION` 2. A `DistanceConstraint` in the reference is
refused, not dropped, until D1-4. Rigid-only solvers make, compile and write exactly what they
did (fake-device fingerprint and module hashes against `main`; trace digests unchanged).
Seeded single steps match the reference to 5e-7 for particles and rigid bodies sharing colours
(`tests-gpu/particles.gpu.test.ts`); a hanging 8-particle chain settles within 1.4% of the
static extensions after 600 steps, as the reference does. See the dated corrections in §2.3 and §6.

D1-4 is implemented (STE-3654), 2026-12-03: a reference's `DistanceConstraint`s become
`T_DISTANCE` records in the joint table, in creation order with the joints and springs, and the
D1-3 refusals are gone. Warm start, the particle and rigid primal rows (with the reference's
lumped geometric stiffness) and the dual update follow `DistanceConstraint` (§3.2 and §3.3
corrections). Rigid-only solvers compile and write exactly what they did (the pinned `solveWGSL`
hash; fake-device module checks in `tests/gpu-particles.test.ts`). Measured on the M4 Max
(`tests-gpu/distance.gpu.test.ts`): seeded single steps match the reference to 8.6e-7 (particle
chains on finite and hard elements, world points, a box hung off-centre under a chain, two rigid
bodies); two consecutive steps carry λ within 2.4e-4 (relative) and the penalty within 2.3e-5; the
alternating hanging chain settles within 1.5e-4 (relative) of analytic, where f32 positions near
z = 10 cannot resolve the reference's 6.8e-6; the Fig. 2 ratio-10,000 case settles at soft 0.200042
and stiff 4.711e-4, against the reference's 0.200057 and 4.692e-4. Found on the way: the hard
chain's length error at 5 iterations depends on the Gauss-Seidel order, not only on the solver:
the reference measures 4.48e-3 in its order and 2.53e-2 with its bodies reversed; the GPU
reproduces 4.48e-3 in the reference's order and measures 1.02e-2 in its own colours. The harness
GPU backend runs version 2 specs with particles, distance elements and attachments and still
refuses materials and targets. Not done here: a GPU `vbd` mode (the GPU solver ignores the
reference's `vbd`, for joints as before), and the D1-4 row's hard-attachment error bound beyond
the D1-3 parity scenes.

D1-5 is implemented (STE-3654), 2026-12-03: a particle collides as a sphere of its radius with
rigid boxes, spheres and hulls, never with another particle, through particle variants of the
broadphase and contacts modules and contact rows in `primalParticles` (§5 correction). Rigid-only
solvers make, write, compile and dispatch exactly what they did (fake-device fingerprints of
three scenarios taken on `main` at `1ec39b9`, `tests/particle-collision.test.ts`; the pinned
module hashes unchanged). Measured on the M4 Max (`tests-gpu/particle-collision.gpu.test.ts`):
a particle dropped on a fixed box, sphere or hull rests within 1.9e-6 of its radius less the
contact margin after 15 s, and follows a rigid sphere of the same mass and radius within 5.2e-8
in height; sliding decelerates at μg within 9.3e-4 (relative, μ 0.1, 0.3, 0.6); with μ = 0.5 it
holds at 20° and 25° (it slips 3 mm and 10 mm in the first second while the friction penalties
ramp, then creeps 1.1e-4 m in 1.5 s) and slides at 30° and 35° within 1.7e-4 of g(sin θ − μ cos θ);
a hard 31-particle chain draped over a box goes 3.2e-2 m deep on landing (no continuous
detection: within one step's travel of the margin) and 1.06e-2 m at rest (margin 1e-2); a box
rests on pinned particles and on free ones on the ground within 5.4e-4 m; a particle hitting a
floating box keeps 99.84% of the momentum, exactly what a rigid sphere keeps (block Gauss-Seidel
at 10 iterations). Readers: `readContactList` reports a particle contact with the particle's slot
as `a`; the raycast skips particles; contact events never report them, since particle slots are
never watched (the harness's watch now covers every slot a pair can name; the World's watch is
sized by `maxBodies`, which D1-7 must extend over the particle region). The CPU reference still
has no sphere collision, so the harness's reference and GPU backends disagree on specs where a
particle touches a rigid body.

D1-6 is implemented (STE-3654), 2026-12-03: `GpuSolverOptions.maxTargets` makes a `targets`
buffer (stable descriptor row, `buffers().targets`) and an internal `target links` buffer, and a
`TargetStage3D` (`targets.ts`, `wgsl-targets.ts`) puts `applyTargets` at the front of the solve
stage's pre-passes and `moveTargetAnchors` just after `warmStartJoints`, both on its own layout
(params uniform; bodies, joints, targets, links: four storage buffers). Host API on `GpuSolver3D`: `writeTargets(first, poses, { teleport })`,
`linkTarget(target, { joint } | { body }, offset)`, `unlinkTarget(item)` and
`GpuStepOptions.targetFraction`. Solvers without targets make, compile, write and encode what they
did (`tests/gpu-targets.test.ts`: the fake-device log with `maxTargets` absent and 0; the trace
digests, pinned shader hashes and seeded parity tests unchanged). Measured on the M4 Max
(`tests-gpu/targets.gpu.test.ts`): a seeded step with three anchors on a target (a particle's ball
joint, a world-point distance element, a box corner) matches the reference with its anchors moved
after `initialize()` (as `moveTargetAnchors` does) to 6.0e-7, and with a teleport the host-written
anchors to 1.1e-7 in pose (1.3e-5 m/s in velocity, which is pose over dt); a target-driven fixed
box carrying a resting box matches host-written velocities to 2.5e-7 in pose over two steps;
within a frame of 4 steps the anchor is at the interpolated pose to 1.9e-7; a hard attachment on a
circle at π m/s trails by 1.1 to 1.2 cm (host-written anchors: 0.6 to 0.76 m) and a teleport
neither spikes nor is closed in one step (§4 correction, with the table); a target-driven paddle
pushes a box to x = 0.9879 m as World.moveTo's BodyMover path does (3.0e-7 apart); an
inertial-hard world joint on a target equals host-written anchors; the step path maps, copies,
allocates and binds nothing; the harness GPU backend runs a spec with a static target within
4.2e-7 of the reference backend. Found on the way: with the designed placement attachments lag a
moving target by up to α·v·dt/(1 − α), as host-written anchors still do; the motion is now written
after `warmStartJoints` (§4 corrections). Not done: muscle activation, driving an attachment's
angle lock, driven particles, fixed storage, a `World` API (D1-7).

Deformable bench, 2026-12-03 (STE-3654): `pnpm bench3d:gpu deformable` runs six cloth cases built
from particles and distance elements (`src/avbd3d/bench-deformables.ts`), so later work has a
tracked number. The set is separate: it is not in `small`, `paper` or any default, and not in
`BENCH_CASES` (so the harness scenes and the results page do not see it); `small,paper` prints the
same rows as on `main` (structure identical, same session). Baseline, two runs on the M4 Max with
the GPU otherwise idle, at `dc79f24`:
[`measurements/deformable-baseline-2026-12-03-run1.json`](measurements/deformable-baseline-2026-12-03-run1.json) and
[`-run2.json`](measurements/deformable-baseline-2026-12-03-run2.json). **M4 Max only; there are no M1 or
GTX 1080 numbers, and these are tracking numbers, not performance claims.** Every case is a mass-spring
sheet at 5 cm spacing, 1 kg/m², structural and shear elements of 2e3 N/m (2e4 under load) and bend elements
(two vertices apart) of a quarter of that, 6 elements per particle; 10 iterations, 120 lead-in steps, then
the usual timing window (236 steps in all); each ends with a check that every position and velocity is
finite and within 50 m. Cases: hanging sheets of 2,500, 10,000 and 40,000 particles pinned along the top
edge; a 10,000-particle sheet released 2 m above the floor onto a fixed 1 m box and a fixed sphere of 0.7 m radius; the same sheet pinned all
round with 2,560 boxes (0.2 m) dropped on it inside a static rim; a 1,500-particle flag whose two edge
particles are hard ball-jointed to a 4-segment pole of rigid bodies (finite angular stiffness at the
joints, so it sways). Run-to-run (run 1 / run 2): structure is identical in both runs for all six
(particles, elements, contacts, particle contacts, colours, clashes, overflow, buffer MB); wall ms/step
agrees within 3%; the GPU phase times do not (the timestamp quantum is 0.065 ms and the isolated steps run at
low clocks): GPU total differs by up to 18%.

| Case | Rigid | Particles | Elements | Contacts (particle) | Colours | GPU MB | Wall ms/step | GPU total ms |
|---|---|---|---|---|---|---|---|---|
| Hanging sheet 2.5k | 1 | 2,500 | 14,405 | 0 (0) | 16 | 6 | 3.99 / 3.93 | 2.95 / 3.01 |
| Hanging sheet 10k | 1 | 10,000 | 58,805 | 0 (0) | 16 | 22 | 4.01 / 3.98 | 4.06 / 3.67 |
| Hanging sheet 40k | 1 | 40,000 | 237,605 | 0 (0) | 16 | 86 | 5.13 / 4.99 | 4.78 / 4.72 |
| Draped sheet 10k | 3 | 10,000 | 59,002 | 2,569 (2,569) | 16 | 22 | 4.00 / 3.99 | 2.88 / 2.36 |
| Loaded sheet 10k + 2.6k boxes | 2,565 | 10,000 | 58,210 | 17,776 (3,094) | 16 | 24 | 5.47 / 5.50 | 5.05 / 5.18 |
| Flag 1.5k on a jointed pole | 5 (6 joints) | 1,500 | 8,602 | 9 (5) | 16 | 4 | 4.00 / 3.96 | 3.67 / 3.47 |

Measured, not interpreted: cloth with structural, shear and bend elements uses 16 colours in every
case (the vertex has 12 neighbours; the solver's cap had grown to 19, so 16 is what the colouring
reached; no clashes), which answers §11's open colour count for this stencil only. Wall time is flat
near 4 ms from 2,500 to 10,000 particles and exceeds the GPU total in the small cases, so the step
there is not limited by particle work, and dispatch count (16 colours × 10 iterations) is the
candidate; this was not isolated. Limits met: (1) a 200-row hanging sheet at these stiffnesses and 10
iterations stretches far past its static extension (0.25 m from the structural elements alone; its bottom edge was 3.4 m
below its start after 10 s and still moving at about 2.5 m/s, bounded; the 100-row sheet stretches
0.04 m and is at rest by 4 s), so the timed window is a sheet in motion; Gauss-Seidel iterations
propagate load slowly along 200 particles. It ends inside the bound; a longer run would reach the
floor. (2) First version of the loaded sheet (2,448 boxes of 0.3 m, no rim): 784 boxes ended on the
floor, all but about 25 of them past the pinned edge (spilled over it, not through the cloth), at any
cloth mass, stiffness or box density tried; the rim fixed it (0 below the sheet at 8 s), and nothing
was seen passing through vertex-only contact with a 0.2 m box on a 5 cm lattice. Not in the numbers:
particle-particle contact does not exist, so these are not self-colliding cloth; wind and damping
are absent; no M1 or GTX 1080.

D1-7 is implemented (STE-3654), 2026-12-03: the public `World` API of §9 with the corrections
above (`maxParticles`, `maxTargets`, `addParticles`, `addDistanceConstraints`, `attach`,
`addTarget`, `Target.set`/`drive`; handles in `src/lib/particles.ts`), `ParticleMesh`, and the
`particle-sheet` example (`examples/particle-sheet.ts`, its scene in `particle-sheet-scene.ts`).
Host-side only: no WGSL or stage contract changed. A World made without the two options makes,
writes, compiles and dispatches what `main` did (fake-device fingerprints of an adaptive and a
fixed-storage scenario taken at `b42e0d5`, `tests/world-particles.test.ts`). `World.update` passes
`targetFraction = (k + 1)/n` to each of its n steps; a target placed or reused is written as a
jump before any set of the same step, and an attachment's anchor starts where its target's record
is as the step starts (built first from the pose last set, a hard attachment started 5 cm off at
π m/s and took seconds to recover). Contact events: the World's watch covers the whole body
buffer in a particle World and particle slots stay unwatched, so particle contacts are never
reported (the D1-5 note's extension). Measured on the M4 Max through `World` only
(`tests-gpu/world-particles.gpu.test.ts`): the alternating hanging chain within 7.3e-5
(relative) of analytic; the hard chain's largest length error 2.49e-2, 5.8e-3 in the last 5 s;
a particle on a dynamic box read back with it 4.04e-2 m above its top (radius 0.05 less the
margin), and sliding at μg within 9.2e-4; a 4 × 4 hard sheet hanging from a target on a 0.5 m
circle at π m/s trails by 1.14 cm at 2 steps a frame and 0.66 cm at 4; `drive` and `moveTo` push a
box to the same x = 0.9910 m (2.3e-6 apart); a 0.5 m teleport peaks at 0.72 m/s (an ordinary set:
59.7 m/s) and is within 1.5 mm after 5 s; slots reused after a set with constraints, attachments
and a target link fall freely within 5.5e-5 m; the example's 14 × 14 sheet runs 600 steps finite,
its attached corner within 0.68 cm of the target, structural stretch below 3.9%, at most 1.2 cm
past resting contact on the sphere and the block. The example page was not viewed in a browser
(typecheck, build and the GPU scene test only). Not done: a cloth surface mesh, particle contact
events, raycasts against particles, `world.load(spec)`, fixed-storage particles, and frame times
on the M1 and GTX 1080 (D1-8).

D1-8 is implemented (STE-3654), 2026-12-03, as two example pages registered in the gallery; no
solver, WGSL or library change. **Not viewed in a browser** (typecheck, build and the tests below
only), and **no frame times on the M1 or GTX 1080**: the §7 case 3 and §10 row items for them are
open. Measured on the M4 Max:

- `flag-pole` (`examples/flag-pole.ts`, scene in `flag-pole-scene.ts`, public `World` API only): a
  40 × 25 flag (1,000 particles, 1 kg/m², 5 cm spacing; structural and shear elements 2e4 N/m, bend
  2e3, 5,677 in all) hard-attached by `world.attach` at the top and bottom of its hoist to the top
  segment of a pole: a fixed base driven by a target (`addTarget` + `drive`), three 0.6 m segments
  and a 1.35 m top segment, ball joints with eight 2e5 N/m springs across each; dt 1/120, 10
  iterations. Controls: Space throws a 2.1 kg ball at 9 m/s where the pointer is, a button throws one
  at the flag, S (or a button) sways the base ±0.15 m at 0.5 Hz. With no wind the flag hangs from its
  two points beside the pole. `tests-gpu/flag-pole.gpu.test.ts`, five runs of 600 steps (still, a
  ball at the flag, a ball at the pole, a ball thrown wide, swaying): all finite; attachment error
  at most 1.22e-2 m (bound 2e-2); particles at most 0.56 cm past resting contact on the pole (bound
  2 cm) and 1.37 m clear of the ground; structural stretch at most 15.8% (bound 25%) and 20.5% at the
  top attachment, which carries most of the flag's weight (bound 35%). The runs are bit-identical up
  to the throw, and the wide ball changes nothing (0 m); a ball that hits the flag and comes no closer
  than 2.1 cm to the pole moves the pole's top 0.21 m, and one that hits the pole and comes no closer
  than 0.34 m to the flag moves the flag 0.34 m (rms over particles), so the coupling runs both ways.
  Tried first: seven 0.35 m segments with four straight springs at 2e4 N/m folded over under the
  flag; at 2e5 they leaned 9° and crept back over tens of seconds, and twisted freely; the pole as
  built bends at most 0.35° a joint and 0.1° after 10 s. Headless, the scene steps in about 5.5 ms
  a 60 Hz frame (two steps, with a readback every 10 frames): a tracking number on the M4 Max, not
  a frame time.
- `paper-cases` (`examples/paper-cases.ts`, cases in `paper-cases-scene.ts`): Fig. 2, Fig. 4 and
  the hanging particle chain on the CPU reference with an AVBD / VBD switch, drawn with plain
  Three.js meshes (WebGPU or the WebGL 2 fallback), the measured means over the last second beside
  the view, a skip to 20 s. `tests/paper-cases.test.ts` runs the page's module with the D1-1
  tolerances. At 20 s: Fig. 2 soft extension AVBD 0.20006 (analytic 0.2), VBD 5.735; stiff AVBD
  4.69e-4, VBD 5.54e-4 (analytic 1e-5; the §10 D1-1 finding); Fig. 4 largest height difference from
  AVBD at 100 iterations AVBD 2.06e-2 m, VBD 0.732 m, of a 1.521 m sag; the chain's largest relative
  error AVBD 6.5e-6, VBD 8.0e-8 (§7 correction).

The D3 prerequisite (four-endpoint topology and adjacency sizing, §3.2) is a separate PR before
the first triangle element, guarded by the bit-exact pending-colour tests.

## 11. Risks, open questions, and what I could not determine

- **Binding limit.** The solve and topology layouts are at exactly 8 storage buffers. This design
  adds none, but any future requirement to bind one more buffer in either (for example a
  compact particle record, a material table, or targets read inside the iterations) makes
  deformables unavailable on default-limit devices unless every such feature has a fallback.
- **Register pressure and occupancy** of `primalParticles`, and of `primal` if anyone adds
  element code to it: unmeasured. The design keeps them separate for this reason.
- **Dispatch count.** A mixed scene runs up to two primal dispatches per colour per iteration.
  Colour counts for cloth with bending (two-ring neighbourhoods) are 16 on the M4 Max (§10, deformable
  bench, 2026-12-03); for tet meshes they are unmeasured; dispatch overhead on the M1 is the known budget (PLAN §5).
- **Memory and bandwidth.** About 252 B per particle and 160 B per element (§2.1, §3.4);
  unmeasured whether the bandwidth matters. Empty slots between `bodyCount` and `particleBase`
  cost one early-exit thread each in per-block kernels.
- **Precision.** Light particles (`m/dt²` small) next to penalties up to 1e10 in f32; the pivot
  floor is the existing guard and has not been tested on a 3×3 particle system.
- **Collision quality.** Vertex-only contact lets rigid edges pass between cloth vertices; no
  continuous detection until D8. Dense particles may make `findPairs` slower even with the
  early skip; unmeasured.
- **Consumers of the body buffer** (BodyMesh, raycast, SDF bridge, contact events, readbacks,
  three-destruction) see particle slots once they exist; each needs a check in D1-3 to D1-5.
- **Open question:** whether energy elements (membrane, tet) should also ramp (Eq. 16 is stated
  for forces with a stiffness); proposed: no ramp in D3/D5 until a measurement shows it helps.
- **Could not determine:** the VBD paper's particle-chain parameters (the VBD paper was not read);
  the M1 and GTX 1080 values of `maxStorageBuffersPerShaderStage` as browsers expose them;
  whether WGSL compilers drop unused field loads of a whole-record `let k = joints[j]` (relevant
  to 160-byte elements); whether the SDF pass can answer a sphere query for particles; and any
  timing. No code was run.

## 12. Decisions for the owner (all 12 approved by the owner, 2026-12-03)

| # | Decision | Recommendation |
|---|---|---|
| 1 | PR 5: go ahead, go ahead with changes, or wait? | **Go ahead with the three named changes of §6** (primal dispatch list, pre-pass list, binding-budget test). PR 6 unchanged |
| 2 | Particle storage | **Unified `Body` record with `SHAPE_PARTICLE`**, not a separate buffer: zero new bindings, existing collision and per-slot features apply. Revisit a compact record only after a bandwidth measurement |
| 3 | Particle primal | **A separate `primalParticles` pipeline on the same layout**, dispatched over each colour's particle part, rather than a branch in `primal` |
| 4 | Particle placement | **A reserved, 256-aligned particle region at the top of the block capacity** (`maxParticles`), so the per-colour split comes from the existing histogram |
| 5 | Element storage | **The joint table with new type codes (160-byte records)** for D1 to D5; a packed arena only after a tet benchmark |
| 6 | Springs for the paper cases | **Keep `Spring` as the demo's; add a `distance` element with Eq. 16 / hard rows**, so the 3D oracle stays bit-identical |
| 7 | VBD comparison mode in 3D | **Add an opt-in `vbd` parameter to the 3D reference** (as 2D has), used by the paper-case tests and demo |
| 8 | Kinematic targets | **A targets buffer read only by an `applyTargets` pre-pass** that writes world anchors, kinematic velocities and later muscle activation; never bound in the iterations |
| 9 | Scene spec version | **Write version 2 only for specs with deformable content**; v1 specs keep version 1 and their hash |
| 10 | Descriptor version | **Bump to 2 in the PR that first writes a particle or element record**; additive rows alone do not bump |
| 11 | 2D | **No particles in 2D.** The 2D oracle keeps its `vbd` mode for comparisons; PR 7 is unaffected |
| 12 | Collision scope for D1/D2 | **Particle-as-sphere against rigid colliders only**; particle-particle, self-collision and continuous detection wait for D8 |
