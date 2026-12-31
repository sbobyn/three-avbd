# Skeleton coupling (D2): bone-driven targets, capsule proxies, particle-to-bone attachments — design proposal, 2026-12-03, STE-3655

Status: **proposal, awaiting the owner's approval. No code, test, fixture or config is changed by
it.** Source inspected: `main` at `25373d6` ("STE-3654: Flag demo and paper-cases page (D1-8)");
every `file:line` below is at that commit. It builds on the approved and implemented
[deformables design](DEFORMABLES_DESIGN.md) (D1, "DEFORMABLES" below), whose phase table lists D2
as "capsule or SDF proxies driven by bones; particle-to-bone hard attachments; particle vs every
rigid collider" (DEFORMABLES §3.5). The owner's plan for D2: "Kinematic targets, capsule and SDF
body proxies driven by bones, particle-to-bone attachments, particle against every rigid collider.
Paper case: AVBD flag with hard attachments. Demo: a cape pinned to a walking character."

What was run: greps and reads, and one CPU-only micro-measurement of the host target write
(`TargetStage3D.write` with a stub device, a script outside the repository; §2.2). No GPU test,
bench or browser was run. **No performance claim is made for the M1 or GTX 1080**; the one number
below is from the M4 Max dev machine and covers host JavaScript only.

Tracker note: the key STE-3655 appears nowhere in the repository's docs at `25373d6` (only
STE-3654, D1, does), so I could not confirm from the repository that it is the D2 skeleton-coupling
issue. I had no Linear access and did not look further.

## Conclusion first

- **D1 already carries most of D2.** A bone is a kinematic target; a collision proxy is a fixed
  body that a target drives (`Target.drive`); a particle can be attached to a target or to a driven
  body. Sphere proxies driven by bones work today with no solver change. What D2 must add is
  scale (one bulk pose write per skeleton instead of one call per bone), a capsule shape, a way to
  hold collar particles exactly on the skin (driven particles and multi-bone skinned links), a fix
  for fast proxies, and a public skeleton binding.
- **Recommended proxy: a native capsule shape, fixed or kinematic only in D2** (§3). It costs no
  binding, leaves the broadphase text unchanged (its bounding box goes in the existing `size`
  field) and compiles into a narrowphase variant only when a capsule exists, so default shaders
  stay byte-identical. Particle–capsule contact is a closest point on a segment, and a capsule
  pushes a particle out radially, which never chooses a wrong face. Hulls need a ninth storage
  binding and fall back to boxes on default devices; sphere chains are bumpy and multiply bodies;
  the SDF backend replaces all collision and refuses particles and world joints.
- **Fast proxies are the main correctness risk.** Contacts are found only where shapes overlap at
  the start of a step, before the targets move the proxies, so a proxy moving more than the
  particle's radius plus its own radius in one step can push a particle through. The minimum fix is
  a speculative contact distance for particle–fixed-body pairs, opt-in and compiled only into the
  particle variants (§3.4).
- **Collar particles should be driven, not attached.** A hard attachment trails a moving target by
  about 1 cm (D1-7: 1.14 cm at π m/s on a 0.5 m circle, 2 steps a frame). A pinned particle moved by
  its target (a new link kind) has no lag by construction, and a skinned link (up to four bones,
  linear blend) puts it on the skinned position.
- **Keep both refusals in D2** (particles or targets with SDF, and with fixed storage), with the
  qualifying tests listed (§6) for when a consumer needs them.
- **Eight PRs** (§10), D2-1 first: target groups with one bulk pose write, host-only, useful on its
  own.

## Terms

- **Target:** a kinematic target record (64 B, DEFORMABLES §4), a pose written from outside the
  solver each frame and read by two pre-passes before the iterations.
- **Link:** a 48-byte record saying what a target drives (`layout.ts:202-214`).
- **Proxy:** a collision shape attached to a bone: a fixed rigid body driven by the bone's target.
  It moves by a velocity the target pass computes; it is never moved by forces.
- **Pin (driven particle):** a particle with mass 0 that a target moves each step, as a proxy is
  moved. Proposed here; it does not exist today.
- **Skinned link:** a link whose point is a linear blend of up to four targets' transforms of
  per-bone offsets (linear blend skinning, LBS). Proposed here.
- **Speculative contact:** a contact created while two shapes are still apart (within a distance
  `s`), with no force until the gap closes during the step.
- **Step, frame:** `World.update(seconds)` runs `n` fixed steps of `dt` for one rendered frame; step
  `k` passes `targetFraction = (k + 1)/n` (`world.ts:2249-2264`). The World's default `dt` is 1/60
  (`world.ts:945`).

## 1. What D1 provides that D2 builds on

| Item | Where | What it means for D2 |
|---|---|---|
| Target record, 16 floats (prev pose, flags; pose, scalar) | `layout.ts:181-200` | One per bone that drives something |
| Link record, 12 words (`ids`, `local`, `localRot`), kinds `LINK_ATTACHMENT` 1, `LINK_BODY` 2 | `layout.ts:202-214` | New kinds (pin, skinned) fit the same stride (§5) |
| Host write: `writeTargets(first, poses, { teleport })`, one `writeBuffer` for a contiguous range | `solver.ts:2088-2090`, `targets.ts:95-121` | Already bulk at the solver level; the World writes one target per call (`world.ts:2154-2168`) |
| Links: first free record, doubled by replacement when full | `targets.ts:129-158` | Many links per bone cost no design change |
| Target pass layout: params uniform + bodies, joints, targets, links (four storage buffers) | `targets.ts:59-62`, `wgsl-targets.ts:30-34` | New link kinds add no binding |
| `applyTargets` before `warmStartJoints`, `moveTargetAnchors` after it | `solver.ts:837-846`, `wgsl-targets.ts:93-103` | Ordinary motion is prescribed, not stabilization error (DEFORMABLES §4 corrections) |
| Interpolation: lerp and slerp at `Params.pad1` | `wgsl-targets.ts:57-60`, `solver.ts:2190` | Substeps follow the frame's two poses |
| Driven body: velocity onto the pose over one step; teleport sets the pose with zero velocity | `wgsl-targets.ts:68-90` | A proxy carries what it touches (friction) and is pushed out of nothing |
| Driven body must be fixed and rigid; particles refused as driven items | `solver.ts:2109-2113`, `wgsl-targets.ts:69` | A pin needs its own kind (§5.1) |
| Kinematic motion in the solve: a fixed body with a velocity moves over the step | `wgsl-solve.ts:442-447` | Contact rows see the proxy's motion through `dLin`, `dAng` (`wgsl-solve.ts:176-178`, `:213-219`) |
| Collision runs before the solve's pre-passes | `solver.ts:2334` (collision), `:2354` (solve) | A proxy is collided at the pose the last step left it (§3.4) |
| Particle collision variants (sphere of its radius; no particle–particle) | `wgsl-collision.ts:85-88`, `:163-167`, `:214-217`, `:796-797`, `:928-934` | Capsule and speculative code join these variants |
| Shape codes: box 0, sphere 1, sail 2, hull 3 + offset, particle −1 | `layout.ts:147-159` | Every code ≥ 3 is a hull, so a capsule must take a negative code |
| Refusals: particles or targets with fixed storage, with SDF; backends with a particle region | `solver.ts:794`, `:797`, `:2222`; `world.ts:984-989`, `:1084` | §6 |
| Capabilities: `capsules: false`, `compounds: false` (literal types) | `capabilities.ts:27`, `:51` | D2 makes `capsules` a boolean (§7.4) |

Two D1 limits matter most here. A hard attachment trails a moving target by about a centimetre
(DEFORMABLES §4 and API.md "Particles, distance constraints and targets": 1.14 cm at π m/s on a
0.5 m circle, 2 steps a frame; 0.66 cm at 4). And particle contact is vertex-only with no
continuous detection (DEFORMABLES §5).

## 2. Bone-driven targets at scale

### 2.1 Which bones become targets

A character has 50 to 150 bones, but only the bones that drive a proxy, a pin or an attachment
need a target. A cape needs roughly the pelvis, spine, chest, neck and shoulders for the collar,
plus the bones that carry proxies (spine, upper and lower arms and legs, head): about 15 to 25
bones. **The binding allocates targets only for bound bones** and keeps a map from skeleton bone
index to target record. Writing every bone would also work; it costs more host time (§2.2) and
`maxTargets` records, which are fixed at `World.create` (the targets buffer is never replaced,
`buffer-descriptor.ts:193-194`).

### 2.2 How poses reach the target buffer

**Today.** `Target.set` records the pose; at the next step the World writes each target set since
the last step with its own `writeTargets` call (`world.ts:2154-2168`). `TargetStage3D.write` already
takes a contiguous range and uploads it with one `writeBuffer` (`targets.ts:95-121`), but it
validates and packs each pose through small arrays (`Array.from`, `slice`, `unit`;
`targets.ts:101-104`).

**Measured (host JavaScript only).** A script outside the repository built `TargetStage3D` on a stub
device whose `writeBuffer` does nothing, and timed `write` over 500 frames after 200 warm-up frames
(Node 25.2, M4 Max, two runs):

| Targets | One call for the range, ms/frame | One call per target, ms/frame | `writeBuffer` calls | Bytes uploaded |
|---|---|---|---|---|
| 150 | 0.133 / 0.135 | 0.134 / 0.139 | 1 / 150 | 9,600 |
| 1,500 | 1.27 / 1.29 | 1.32 / 1.35 | 1 / 1,500 | 96,000 |

So about 0.85 µs per pose is spent packing, whether or not the range is one call. Not measured: the
real `writeBuffer` cost per call in a browser or Dawn, the World's `Target.set` validation
(`targetPose`), and decomposing Three.js matrices. None of this is an M1 or GTX 1080 number.

**Proposed (D2-1):**
- `World.addTargets(n, poses?) → TargetGroup | null`: `n` contiguous target records, first-fit as
  particle sets are placed (`world.ts:1832-1844`), so one skeleton is one range.
- `group.setPoses(poses: Float32Array, { teleport? })` (7 floats per target: position, quaternion)
  and `group.setMatrices(matrices: Float32Array, { teleport? })` (16 floats per target, column-major
  world matrices, as `Object3D.matrixWorld.elements`): one validation loop, written into the stage's
  host copy with no per-pose allocation, one `writeBuffer` for the range at the next step.
- `setMatrices` takes rotation from the matrix's columns divided by their lengths and refuses a
  matrix whose three column lengths differ by more than 1e-4 relative (non-uniform scale has no
  rigid pose). Uniform scale (a character imported at 0.01) is dropped from the pose; offsets are
  then given in world units (§7.2).
- The solver keeps `writeTargets(first, poses, { teleport })` and gains an internal typed-array path
  used by the group. The acceptance check is that the buffer bytes equal those of per-target writes
  and that host time per frame at 1,500 targets is recorded beside the table above.

**From a Three.js `Skeleton`.** The adapter reads `bone.matrixWorld.elements` for the bound bones
into a preallocated `Float32Array` and calls `setMatrices`. Three.js updates `matrixWorld` in
`updateMatrixWorld`, which the renderer also calls during `render`; if the application animates,
then steps physics, then renders, the matrices read before the step are a frame old unless the
application calls `root.updateMatrixWorld(true)` after the animation update. The binding documents
this order (animate, update matrices, `binding.update`, `world.update`, render) and asks the
controller library to follow it (§7.5).

**From a GPU-skinned source (later).** An application pass may write `buffers().targets` itself
(stable descriptor row, `TARGET_RECORD`, `buffer-descriptor.ts:105-106`, `:190-195`). It must then
do what the host does: copy the pose into `prev` unless teleporting, and set `prevPos.w` to the
flags as a float (`layout.ts:181-200`, `targets.ts:105-118`). The solver documents that host and
application writes must not mix on one target (`solver.ts:2085-2087`). D2 adds nothing for this
beyond a documented WGSL function that converts a column-major matrix to a target record; no pass
reads an application buffer.

### 2.3 Cost per frame on the GPU

Both target passes dispatch one thread per link record up to the highest in use
(`targets.ts:74`); each thread reads one link and one target and writes one anchor or one body
(`wgsl-targets.ts:47-91`). At ten characters (§2.5) that is about 750 threads per pass. Not measured;
the existing deformable bench rows (DEFORMABLES §10) have no targets, so D2-7 adds rows that do.

### 2.4 Interpolation across substeps and teleports

- Positions are lerped and rotations slerped between the frame's two poses
  (`wgsl-targets.ts:57-60`). A bone swinging about its parent moves on an arc, but its target
  follows the chord; the gap is the sagitta `R(1 − cos(θ/2))` for a point at radius `R` turning `θ`
  in a frame. A 0.3 m forearm at 10 rad/s and 60 frames a second turns 0.167 rad: 1.0 mm. An
  estimate, not a measurement; it needs no change.
- A teleport is per call (`targets.ts:108`): `setPoses(..., { teleport: true })` jumps the whole
  skeleton. Driven proxies are set onto the pose with zero velocity (`wgsl-targets.ts:72-77`);
  attachment anchors jump before `warmStartJoints`, so attached particles are pulled across over a
  few steps (D1-6: a 0.5 m teleport peaks at 0.72 m/s and is within 1.5 mm after 5 s). Pins (§5.1)
  jump with their target.
- **Animation cuts** (switching clips without a crossfade) are bone-level jumps of up to tens of
  centimetres. Treated as ordinary writes, they become one-frame velocities; treated as teleports,
  a proxy can land inside the cloth and push it out over many steps (§3.4). The binding should
  leave cuts to the controller, which should crossfade; `teleport` is for respawns.
- **Respawns** move the character metres. Teleporting the skeleton alone leaves the cape behind
  and drags it across. D2 adds `ParticleSet.transform(pose, { keepVelocity? })`, a rigid move of a
  set's particles written from the host; today `ParticleSet` has no position setter
  (`particles.ts:53-130`).

### 2.5 What ten characters cost in records

Assumptions: 20 bound bones, 13 capsule proxies and 20 collar pins (each skinned to up to 4 bones)
per character; a 1,200-particle cape. Record sizes from `layout.ts`; byte totals are arithmetic,
not measurements.

| Item | Per character | Ten characters | Bytes (ten) |
|---|---|---|---|
| Targets (`maxTargets`) | 20 (150 if every bone) | 200 (1,500) | 12.8 kB (96 kB) |
| Links: proxies | 13 | 130 | 6.2 kB |
| Links: skinned pins (1 head + 2 influence records each, §5.2) | 60 | 600 | 28.8 kB |
| Proxy bodies (body slot and per-slot state, ~252 B, DEFORMABLES §2.1) | 13 | 130 | 33 kB |
| Particles (~252 B each) and elements (6 per particle, 160 B) | 1,200 + 7,200 | 12,000 + 72,000 | 3.0 MB + 11.5 MB |
| Host upload per frame (64 B per target) | 1.3 kB | 12.8 kB | — |

Pins need no joint record; hard attachments would add one 160-byte joint record and a 16-byte info
row each. The cloth, not the coupling, dominates memory.

## 3. Collision proxies on bones

### 3.1 Options

| | A. Native capsule (recommended) | B. Capsule as a hull | C. Sphere chain | D. SDF backend |
|---|---|---|---|---|
| Exists today | No | Yes (hulls, `hull.ts:51`) | Yes (driven fixed spheres) | Analytic capsule field exists (`ref/sdf/shapes.ts:59`, `:131`) |
| Shape code / data | `SHAPE_CAPSULE = −2`; `size = (2r, 2(h + r), 2r)` (its bounding box), axis local y, `moment.w = h + r` | Hull record, ≤ 32 vertices | `SHAPE_SPHERE`, one body per sphere | SDF body record and atlas |
| Broadphase | **No text change**: `shapeOf` treats a non-sphere as a box of `size` (`wgsl-collision.ts:163-173`), so the capsule is tested as its bounding box, conservatively | None | None; n bodies per bone | Replaced by the SDF broadphase |
| Narrowphase | New variant: particle–capsule and sphere–capsule (closest point on the segment, then sphere–sphere), box–capsule (§3.3) | Existing `sphereHull`, faces × vertices per pair (`wgsl-hull.ts:350-405`) | Existing sphere–sphere | Particle–SDF query does not exist |
| Particle contact variant | Gains the capsule branch | None | None | Refused (`solver.ts:2222`) |
| Storage bindings | None added (contacts layout stays 8) | Hulls need 9 in the contacts layout; below 9 a hull collides as its bounding box (`solver.ts:807`) | None | Own layouts; the bridge itself needs 8 (`sdf-bridge.ts:60`) |
| Default shaders byte-identical | Yes: capsule code only in a variant compiled when a capsule exists, as hulls, the box witness and particles do (`wgsl-collision.ts:340-343`) | Yes | Yes | Yes, but particle and SDF integration is a new design |
| Surface error | None (exact) | Faceting: 8 vertices around a ring leave `r(1 − cos(π/8))` = 7.6% of the radius | Dips between spheres: `(r + r_p) − √((r + r_p)² − (s/2)²)` for spacing `s`; 5.5 mm at `r` 5 cm, `r_p` 1 cm, `s` 5 cm | Field resolution (analytic capsule exact) |
| Out-of-shape resolution | Radial from the axis: right side until the centre crosses the axis | Least-deep face (`wgsl-hull.ts:359-366`) | Radial from each centre | Field gradient |
| What else breaks | Raycast treats code −2 as a box of `size` until a raycast variant lands (`raycast.ts:83-115`); `BodyMesh` cannot draw it (§3.3) | Nothing | Bodies per bone: a 0.3 m forearm at `r` 5 cm needs ~7 spheres (5 cm apart) for 5.5 mm dips | SDF replaces all collision (`sdf-bridge.ts:19`), needs a field for every slot (`sdf-bridge.ts:50`), and the World refuses world joints under SDF (`world.ts:1082`, `:1694`), so attachments could not exist |

**Recommendation: A, with C as the interim.** C needs no code and lets the skeleton binding and
the demo start before the capsule lands; A replaces it. B is ruled out on default-limit devices,
where hulls become boxes. D is ruled out for D2 by the three SDF restrictions above; particles
against SDF bodies get their own design (§4, §6).

### 3.2 What must be measured per option

- **A:** narrowphase cost per particle–capsule pair against sphere–box; pairs sent to the
  narrowphase by the bounding-box broadphase against true capsule overlaps (a long thin capsule's
  box over-covers); a random-pair comparison with a CPU closest-point oracle; register count of the
  capsule variant.
- **B:** facet error against vertex budget; per-pair cost; whether target browsers on the M1 and
  GTX 1080 expose `maxStorageBuffersPerShaderStage ≥ 9` (unknown, DEFORMABLES §11).
- **C:** pairs and contacts per proxy (n spheres per bone), snagging of sliding cloth on the dips.
- **All:** the broadphase with mixed sizes. Particles (1 to 2 cm) set the median radius; a proxy of
  0.2 to 0.4 m bounding radius is above `LARGE_FACTOR` (2) times it (`radii.ts:13`, `:48-56`), so up
  to `MAX_LARGE` (64) proxies are tested by every particle, and the rest size the cells. With 130
  proxies at ten characters some proxies stay in the grid. The two-level grid (FINDINGS "Two-level
  broadphase grid") may separate them. Collision time at 12,000 particles and 130 proxies is
  unmeasured (bench case in §9.3).

### 3.3 The capsule shape in detail

- **Record.** `angVel.w = SHAPE_CAPSULE` (−2); radius `r = size.x / 2`; half segment
  `h = size.y / 2 − r`; axis local y, matching the SDF capsule's `halfLength` along y
  (`ref/sdf/shapes.ts:131`); `moment.w = h + r` (bounding radius, read by the broadphase,
  `wgsl-collision.ts:115-117`). `size.z = 2r` so the bounding box is exact across the axis.
- **Pairs in D2:** capsule with particle, sphere and box, as the capsule is fixed or kinematic in
  D2 (decision 2). Two fixed bodies are never paired (`wgsl-collision.ts:218`), so capsule–capsule
  between proxies never arises. Capsule–hull and dynamic capsules wait for D4 (rods), which needs
  them.
- **Contacts.** Particle and sphere: one contact with `SPHERE_FEATURE`, so `evalContact` uses the
  step-start rotation for the lever arms as for spheres (`wgsl-solve.ts:196-207`). Box: up to three
  contacts (each end of the segment as a sphere of radius `r` against the box, and the segment's
  closest point to the box when it lies between the ends), with their own feature keys below the
  SDF bits.
- **Variants.** `makeContactsTemplate` gains a `capsules` flag (alongside `hulls`, `sensorProof`,
  `witness`, `particles`, `wgsl-collision.ts:340`). The solver switches to the capsule variant when
  the first capsule is added, as it switches to the box-witness module (`solver.ts:2268`). The
  raycast gains a capsule variant the same way. The rigid `primal`, the solve module and the
  broadphase are untouched.
- **Drawing.** `BodyMesh` multiplies a unit geometry by `size` (API.md "Drawing: `BodyMesh`"), which
  would squash a capsule's caps. A `'capsule'` selection draws a unit sphere split at the equator,
  each half offset by ±h along y in its TSL position node. Proxies are usually not drawn; this is a
  debug view.
- **World.** `world.addCapsule({ radius, halfLength, position, rotation?, fixed: true, friction?,
  groups? })`; dynamic capsules are refused in D2.

### 3.4 Fast kinematic proxies, vertex-only contact and no CCD

**What happens today.** A step runs collision, then the solve (`solver.ts:2334`, `:2354`); the
target pass that gives a proxy its velocity is a solve pre-pass. Collision tests shapes where the
last step left them and creates a contact only where they overlap: `testPair` compares centre
distance with the sum of radii (`wgsl-collision.ts:224`) and `sphereBox` returns nothing when the
closest point is farther than the radius (`:653`). Within the step, a contact that exists sees the
proxy's motion through `dLin`, `dAng` (`wgsl-solve.ts:213-219`), so a proxy already touching a
particle pushes it correctly. A proxy that is apart at the start of the step and moves into the
particle during it has no contact that step. Consequences:

1. The particle ends the step inside the proxy, by up to the relative motion per step less the gap.
2. The next step detects it at that depth and recovers only `1 − α` of the existing error per step
   (`wgsl-solve.ts:215`, `keep = 1 − alpha`; α = 0.99 by default: `gpuParams3D` spreads the
   reference's defaults, `solver.ts:248-249`, `ref/solver.ts:51`): about 1% a step, an e-folding time of ~100 steps (0.8 s at 1/120,
   1.7 s at 1/60). The proxy's further motion is then followed, so the particle rides inside the
   surface at that depth.
3. Once the particle's centre is past a box's mid-plane or a capsule's axis, it is pushed out the
   far side (`wgsl-collision.ts:656-665` for boxes, `wgsl-hull.ts:359-366` for hulls): the particle
   tunnels.

For a capsule of radius `r_c` and a particle of radius `r_p` that start just apart, crossing the
axis needs a relative motion over `r_c + r_p` in one step:

| Proxy | `r_c` | `r_p` | Crossing per step | Speed at dt 1/60 | Speed at dt 1/120 |
|---|---|---|---|---|---|
| Forearm | 4 cm | 1 cm | 5 cm | 3.0 m/s | 6.0 m/s |
| Upper arm | 6 cm | 1 cm | 7 cm | 4.2 m/s | 8.4 m/s |
| Torso | 12 cm | 1 cm | 13 cm | 7.8 m/s | 15.6 m/s |

These are geometric estimates, not measurements. A running arm swing reaches a few metres a second,
so forearm tunnelling at the World's default dt is plausible, and the depth of item 1 is visible
well below these speeds. Thin rigid parts can also pass between cloth vertices (vertex-only
contact, DEFORMABLES §5): a capsule fits through a lattice hole when `2r_c` is below the hole
(`spacing·√2 − 2r_p` across the diagonal).

**Minimum fix: speculative contacts for particle pairs with fixed bodies.**
- Broadphase and narrowphase in the particle variants test particle–fixed pairs at the sum of radii
  plus a distance `s`, and create a contact with a positive gap.
- The gap must not be scaled by `1 − α`: a 5 cm gap times 0.01 would act like contact at 0.5 mm, and
  the proxy would push particles from 5 cm away. The contact must carry `C = gap + n·(Δx_particle −
  Δx_proxy)`. The narrowphase can store `c0 = gap / (1 − α)` for a positive gap (α is the same for
  every iteration of a step, `solve-stage.ts:279-286`), so the shared `evalContact` text is
  unchanged and the dual and `primalParticles` read the intended value; the speculative variant is
  refused when α > 0.999. The alternative is a speculative `evalContact` in the particle solve
  variants (cleaner, one more variant to keep). Recommended: the `c0` encoding, pinned by a test
  that reads back the contact and checks `C`.
- `s` is a solver parameter (`GpuParams3D.particleContactDistance`, World option of the same name),
  default 0, carried in a spare `Params` lane (`up.w`, written 0 today, `solver.ts:2194`), and the
  host adds it to the particle radius when it sizes grid cells (DEFORMABLES §5 correction: particle
  radii already size the cells). At 0 the variant is not compiled, so D1 behaviour and modules are
  unchanged.
- With friction: a speculative contact's normal force is 0 while the gap is open, so its friction
  bound is 0 (`wgsl-solve.ts:220-229`): no drag at a distance.
- Not covered: pairs of two dynamic bodies, particles hitting dynamic rigid bodies, the normal's
  change during the step (the row is linear in the step-start normal), and swept rotation beyond
  `s`. Substeps (smaller `dt`) remain the other lever; full continuous detection stays in D8.

What must be measured (D2-5): a capsule swept through a hanging sheet at 1 to 8 m/s, at dt 1/60
and 1/120, with `s` 0 and `s ≥ v·dt`: particles that cross the axis, the largest depth, pairs and
contacts per step, and whether particles near a passing proxy are pushed without contact.

Related: particles rest at their radius less the contact margin, 1 cm by default
(`solver.ts:256`), so cloth vertices of radius 1 cm sit with their centres on the proxy's surface.
The demo should either size particles for this or use a smaller `contactMargin` (FINDINGS
2026-11-01 measured 1.87 mm at 0.001 for rigid bodies; not measured for particles).

## 4. Particle against every rigid collider

| Rigid collider | Rigid path | Particle path today | Closing the gap |
|---|---|---|---|
| Box (fixed, kinematic, dynamic) | SAT, ≤ 8 contacts | Yes, `sphereBox` (`wgsl-collision.ts:643-673`) | — |
| Sphere | `sphereSphere` | Yes (`:623-636`) | — |
| Sail (collides as a box) | Box path (`makeBox`, `:428-437`) | Yes, as a box | — |
| Hull, 9 storage bindings | `collidePoly` | Yes, `sphereHull` (`:800-815`) | — |
| Hull, 8 bindings (box fallback) | As its bounding box | As its bounding box | A device limit, not a particle gap |
| Native sensor | Contacts marked and skipped | Contacts skipped by the sensor `primalParticles` variant (DEFORMABLES §5) | Sensor events never report particles (API.md D1-7); a "particle entered sensor" event is its own feature, not D2 |
| Capsule | Does not exist | — | §3.3 (D2-4) |
| SDF fields (box, sphere, capsule, cylinder, cone, torus, warp, spike plate, spiky wheel, baked voxels; `ref/sdf/shapes.ts:57-64`) | SDF backend replaces all collision | Refused (`world.ts:1084`, `solver.ts:2222`) | A particle–SDF query pass (field value and gradient at the particle's centre, one contact per pair), particle slots without fields in the bridge, standard particle–shape contacts beside SDF contacts, and world joints under SDF for attachments. Its own design, after D2 (§6) |
| Another particle | — | Never (`wgsl-collision.ts:216-217`) | D8 |
| Compound | Does not exist (`capabilities.ts:27`) | — | Out of scope |

So after D2 the particle path covers every standard collider; SDF bodies remain the gap.

## 5. Particle-to-bone attachments

### 5.1 Many attachments per bone

`attach` to a target exists: a world ball joint whose anchor a link moves (`world.ts:2018-2047`,
`:2212`). Many attachments may share one target; each costs a joint record and a link
(`targets.ts:129-158`). What is missing:

- **A bulk call.** `attach(set, index, to, options)` takes one particle and builds one handle. D2
  accepts `index` as an array, with `local` one per index or absent, returning one `Attachment`
  handle for the batch.
- **Pins (driven particles), a new link kind `LINK_PARTICLE`.** The pass sets a pinned particle's
  velocity so that `warmStartBodies` moves it onto `target ⊗ local` over the step, as a driven body
  (`wgsl-targets.ts:79-81`), with no rotation (a particle's rotation stays identity, DEFORMABLES
  §2.2). A pinned particle has mass 0, so `warmStartBodies` treats it as kinematic
  (`wgsl-solve.ts:442-447`) and the cloth hangs from it through its distance elements. Teleport sets
  its position with zero velocity. The host check in `linkTarget` (`solver.ts:2109-2113`) gains a
  particle branch; the WGSL branch skips a particle with mass > 0, as the body branch skips a dynamic
  body (`wgsl-targets.ts:69`). API: `attach(..., { stiffness: 'pin' })`; removing the attachment
  restores the particle's mass. The change is in the targets module only, which compiles only with
  targets.

*Correction, 2026-12-03 (D2-2, as built; the source wins where this section and it differ):*
- **The solver item is `{ particle: k }`, a particle region slot**, not a `{ body }` branch:
  `linkTarget(target, { particle: k }, { position })` requires the particle to have mass 0 when linked
  (`setParticleMass(k, 0)` first, as `{ body }` requires a fixed body), and stores its body slot
  (`particleBase + k`) in the record; `{ body }` still refuses a particle's slot. The record is the
  existing 12-word one (`ids` kind 3, target, body slot, 0; `local`; `localRot` identity, unread), so
  §5.2's head and influence records remain open: the fourth `ids` word is still 0 and the pass skips
  kinds it does not know.
- **Writing or releasing a particle slot drops its link** (`writeParticleSlots`,
  `releaseParticleSlots`), as `releaseJoints` drops a joint's: a slot's next particle is never driven.
- **Removing a pin starts the particle from rest.** `unlinkTarget` zeroes a pin's velocity, as it
  does a body's, before the World gives the mass back; this section said only that the mass returns.
- **`ParticleSet.isPinned` keeps meaning the set's own pin** (`pin`/`unpin`, or added with mass 0). A
  pin attachment holds the particle at mass 0 whatever those say; the mass that returns is the set's
  (0 if the set pins it). A particle has at most one pin.
- **A batch `Attachment`** keeps `index` and `local` (the first particle's) and adds `indices`, `locals`
  and `count`; a batch works for every `to` and stiffness, not only pins.
- **Pins count as driven** for manifold reuse: a frame in which a pinning target moves is not a
  reusing step, as for driven bodies (`World.drivenMoving`).

### 5.2 Skin weights across several bones

A collar vertex follows a blend of bones. Linear blend skinning: `p = Σ wᵢ Tᵢ(localᵢ)`, where `Tᵢ`
is bone `i`'s world pose (its target) and `localᵢ` is the vertex's bind position in bone `i`'s frame,
computed once at bind time in world units. Up to four influences, as Three.js skinning uses.

- **Record.** A skinned link is a head record (`kind` = `LINK_SKINNED_PIN` or
  `LINK_SKINNED_ANCHOR`, the item, the number of influences, the index of its first influence
  record) followed by influence records of kind `LINK_INFLUENCE`, two influences each (target,
  weight and `local` xyz, 5 words per influence, 12-word stride kept). The pass skips influence
  records, so dispatch over all records stays correct. No stride change, no binding, no descriptor
  change (the link buffer is internal, `buffer-descriptor.ts:196-199`).
- **Interpolation.** Each influence's target is interpolated before blending, so substeps blend
  interpolated bones.
- **Weights** are normalized on the host; a set summing to 0 is refused.
- **Limits.** Rigid target poses carry no scale, so animated or non-uniform bone scale is not
  reproduced; dual-quaternion skinning is not offered. A skinned pin lies exactly on the LBS
  position of the given bind data; whether that matches the application's rendered skin depends on
  it using the same weights and bind pose.

*Correction, 2026-12-03 (D2-3, as built; the source wins where this section and it differ):*
- **Head record words.** `ids` = (kind, first influence record, item slot, influence count), not
  (kind, item, count, first): the item stays in `ids.z`, where every other kind keeps it. `local` and
  `localRot` are 0. The influence records follow the head in **one run** (head at `l`, influences
  at `l + 1` on), placed first-fit over free records and grown by doubling as single links are; the
  head still names its first influence record. Influence records as designed: `ids` = (kind, target
  a, target b or 0, 0), `local` = a's point and weight, `localRot` = b's.
- **A module variant, not a text change.** The skinned branch is in a variant of the targets module
  (`makeTargetsWGSL(true)`), compiled when the first skinned link is made; a solver with targets but
  no skinned link compiles the D2-2 text byte for byte (`targetsWGSL`, SHA-256 pinned).
- **Weights.** Influences of weight 0 are left out on the host (Three.js `skinWeight` holds zeros), so
  a link has as many influence records as it needs. The pass divides by the sum of the f32 weights it
  reads, so the blend is affine to round-off.
- **The interpolated rotation is normalised** in the skinned branch. Measured on the M4 Max (Dawn):
  without it, `slerp`'s acos branch returned rotations a few parts in 10⁶ from unit length even at
  t = 1, which `qrotate` turns into point errors of about 2.5e-6 m at 0.44 m. The D2-2 branch has the
  same `slerp` and was left unchanged (see the D2-3 progress note).
- **Teleport.** If any influence's target teleports, a skinned pin is set on the blend at rest and a
  skinned anchor is written before `warmStartJoints`; the others' poses are still interpolated.

### 5.3 A soft "follow the skinned position" constraint

D3 (cloth worn on a body) and flesh (D6) need a particle drawn towards its skinned position with a
finite stiffness. This is a skinned anchor (`LINK_SKINNED_ANCHOR`) on an attachment with
`stiffness` a number: today's ramped world joint (Eq. 16) whose anchor the link writes. Three
things are missing or need care:

1. The skinned anchor itself (§5.2).
2. **The ramp's equilibrium.** A ramped row much stiffer than its load needs settles below its
   material stiffness, because the per-step decay of Eq. 19 balances the Eq. 16 ramp (DEFORMABLES
   §3.3 note; API.md D1-7 limits). A painted follow stiffness would therefore not be the stiffness
   the solver applies at rest. D2 records the effective stiffness in an acceptance case (D2-3,
   measured: 999.9 N/m at 1e3 N/m and 8.28e3 N/m at 1e5 N/m for a 0.1 kg particle at rest, equal to a
   plain ramped attachment's; §10); changing it
   (for example, no decay for ramped attachment rows, opt-in) belongs to D6, where painted
   stiffness is the feature.
3. **Damping.** Attachment rows have no damping term; particles have per-slot damping (body aux,
   DEFORMABLES §2.2), which damps all motion, not motion relative to the skin. A relative damping
   term is D6's question.

### 5.4 The residual lag and a cape collar

The ~1 cm lag of a hard attachment was measured on a 0.5 m circle at π m/s, a centripetal
acceleration of about 2 g (API.md D1-7 limits); a walk accelerates the shoulders less, and its lag
is unmeasured. My reading, not isolated by a measurement: with ordinary motion outside `C(x⁻)`
(DEFORMABLES §4 corrections), what remains is the solve's residual after 10 iterations while the
hanging cloth's inertia pulls back, which is why it falls with more steps per frame (1.14 cm at 2,
0.66 cm at 4).

**For the collar row, 1 cm is not acceptable** where the cape is drawn from particle positions next
to a skinned mesh: it shows as a gap or interpenetration at the neck at close range. For the rows
below the collar it is cloth behaviour, not an error. What reduces it, in order of preference:

1. **Pins** (§5.1): zero attachment lag by construction; the cloth's own stretch below the collar
   remains.
2. More steps per frame (measured: 0.66 cm at 4) or more iterations (not measured).
3. The inertial-hard world-anchor policy: D1-6 measured it equal to host-written anchors and it
   closes teleports at once instead of gradually; its effect on this lag was not measured. Not
   recommended for the collar.

## 6. The refusals

| Refusal | Where | Recommendation for D2 | Tests that would qualify lifting it |
|---|---|---|---|
| Particles or targets with SDF collisions | `world.ts:1084`; backends with a particle region, `solver.ts:2222` | **Keep.** The SDF backend replaces all collision and refuses world joints, so particles would lose their standard contacts and attachments would be impossible (§3.1 D, §4). Targets alone (driven SDF bodies, no attachments) could be lifted cheaply, but no D2 case needs it | Particles: rest on analytic SDF box, capsule and torus within the margin; inside a torus cavity; sliding at μg within 1e-3; 10k particles finite with candidate overflow counted; attachments under SDF. Targets only: a driven SDF body pushes a box as `moveTo` does in SDF mode (within 1e-5 m), and a teleport leaves no stale sticking anchors (history invalidated as for a reused slot) |
| Particles or targets with fixed storage | `solver.ts:794`, `:797`; `world.ts:984-989`; budget has no target rows (`storage-budget.ts:163-165`) | **Keep**, unless the character-controller library or three-destruction needs fixed storage (a question, §7.5). Lifting needs budget rows for the particle region, targets and links (links then fixed, refused past capacity instead of doubled), and particle pairs in the pair and contact capacities | CPU budget arithmetic for the new rows; fake-device fingerprint of a fixed World without particles unchanged; a fixed World with a sheet and a target equal to the adaptive World within 1e-6 over 600 steps; link and particle overflow raises `StorageCapacityError` and leaves state unchanged; `BodyPool` reuse never touches the particle region |

## 7. Public API shape (additive only)

### 7.1 Lower level (each usable alone)

- `World.addTargets(n, poses?) → TargetGroup | null` (D2-1): `group.count`, `group.first`,
  `group.target(i) → Target` (the existing handle, so `drive` and `attach` work per bone),
  `group.setPoses(Float32Array, { teleport? })`, `group.setMatrices(Float32Array, { teleport? })`,
  `group.remove()`.
- `world.attach(set, index | indices, to, { local?, stiffness? })` (D2-2, D2-3): `to` is a
  `Target`, a `Body`, a world point, or a skin `{ targets: Target[] | TargetGroup, bones:
  ArrayLike<number>, weights: ArrayLike<number>, bind?: Float32Array }` (up to four bone indices and
  weights per particle, bind positions in world units at the group's current poses by default);
  `stiffness` is a number, `'hard'` (default) or `'pin'` (§5.1, target or skin only).
- `world.addCapsule({ radius, halfLength, position, rotation?, fixed: true, friction?, groups? })`
  (D2-4); `BodyMesh` `bodies: 'capsule'`.
- `World.create({ particleContactDistance? })`, also settable as `world.particleContactDistance`
  (D2-5).
- `ParticleSet.transform(pose, { keepVelocity? })` (D2-6).
- `three-avbd/advanced`: `SHAPE_CAPSULE`, the new link kinds and their record offsets.

### 7.2 The skeleton binding (D2-6)

```ts
const binding = world.bindSkeleton({
  bones: 65,                                   // skeleton size; only bound bones get targets
  pose,                                        // Float32Array, 16 floats per bone (world matrices)
  proxies: [                                   // collision shapes in each bone's frame, world units
    { bone: 1, capsule: { from: [0, 0, 0], to: [0, 0.25, 0], radius: 0.12 } },
    { bone: 7, sphere: { center: [0, 0.1, 0], radius: 0.11 } },
  ],
  groups: { member: 2, collidesWith: ~0 },     // proxies' collision groups
})!;                                           // null when targets or body slots run out
binding.pin(cape, collarIndices, { bones, weights });          // skinned pins (§5.1, §5.2)
binding.attach(cape, hemIndices, { bone: 3, stiffness: 2e3 }); // soft follow (§5.3)
// each frame, after the animation and matrixWorld update:
binding.setMatrices(boneMatrices);             // one validation loop, one upload at the next step
world.update(frameSeconds);
// on a respawn:
binding.setMatrices(boneMatrices, { teleport: true }); cape.transform(delta);
```

- `bindSkeleton` returns a `SkeletonBinding`: `targets` (its `TargetGroup`), `proxies` (`Body[]`),
  `bone(i) → Target | null`, `setPoses`, `setMatrices`, `pin`, `attach`, `remove()` (its proxies,
  pins and attachments go with it).
- `setMatrices` reads all 65 bones' matrices but uploads only the bound ones; the caller never
  learns target indices or link kinds.
- A Three.js adapter: `SkeletonBinding.matricesOf(skeleton, out)` fills `out` from
  `bone.matrixWorld.elements` with no allocation. Three.js is already the peer dependency; the
  binding needs no other.
- Offsets and radii are in world units; a skeleton under a scaled root has its scale dropped from
  poses (§2.2), so the binding takes offsets in world units, not bone units.
- Nothing existing changes signature. `capabilities.capsules` becomes `boolean` (true on the standard
  backend with built-in shaders). Its type is the literal `false` today (`capabilities.ts:27`), so
  code that assigned it to a `false`-typed variable stops compiling: the only source-level
  incompatibility, flagged here so the release notes say it.

*Correction, 2026-12-03 (D2-6, as built; the source wins where this section and it differ; details in
the D2-6 progress note, §10):* the options are `{ skeleton, bones?, pose?, proxies?, group?,
collidesWith?, friction? }`, where `skeleton` is a Three.js `Skeleton` or the bone count (`pose` then
required) and `bones` is the bound subset (indices or names); box proxies exist beside capsules and
spheres; `binding.update({ teleport? })` reads the bound Skeleton itself; `pin` and `attach` take a skin
`{ bone }`, `{ bones, weights }` (skeleton indices, remapped) or `{ mesh, vertices? }` (a SkinnedMesh's
weights and bind positions), with the stiffness in the options. `ParticleSet.transform` was not built.

### 7.3 What the controller library drives

Only `bindSkeleton`, `setMatrices` (or `setPoses`) once per frame, `teleport` on respawn, and
`remove`. It reads nothing from the solver and needs no buffer or link knowledge. It may read
`binding.proxies` to put its own collision groups on them.

### 7.4 Docs that change with it

Each D2 PR that changes a public interface updates `docs/API.md` (AGENTS.md rule), with dates.

### 7.5 Questions for the three-character-controller lead

I did not read that repository. To design the binding for it, I would need to know:

1. Does it expose bone world matrices once per frame in a stable bone order, and at what point in
   its update (before or after `updateMatrixWorld`)?
2. Does it call `world.update` itself, at a fixed or variable frame time, and does it own the
   physics `dt`?
3. How does it move the character: root motion, its own kinematic capsule, or a three-avbd body? If
   it already uses a three-avbd fixed body moved with `moveTo`, should that body become a driven
   target?
4. Does it signal respawns (teleports) and animation cuts distinctly, and does it crossfade clips?
5. What scale and units do its skeletons have (metres, or a 0.01 root), and do any bones carry
   non-uniform or animated scale?
6. Does it carry per-bone collision metadata (for example VRM spring-bone colliders or a glTF
   extension) that the binding could read for proxies?
7. Does it need feedback from the cloth or proxies (contact events, forces on the character), or
   is the coupling one-way?
8. Does it use fixed storage (`storage: { growth: 'fixed' }`) or SDF collisions? Either would need
   §6's refusals lifted.
9. Will it have a GPU animation or skinning path whose output could feed `buffers().targets`?
10. Which rigged character and animation can be used in public demos, under what licence?

## 8. Scene spec additions (version 2)

All optional, under `SCENE_SPEC_VERSION_DEFORMABLES` (2). The D1 rule stays: a spec is written as
version 2 only when it uses a version-2 feature (DEFORMABLES §8), extended to capsules and target
motion, so every existing spec keeps version 1, its bytes and its hash.

```ts
// BodySpec3D.shape gains 'capsule' (version 2 only): size = [2r, 2(h + r), 2r], fixed in D2
interface TargetSpec {               // existing: name, position, rotation (the starting pose)
  track?: {                          // poses per frame; absent: static, as today
    stepsPerFrame: number;           // the frame's steps take fractions (k + 1)/n
    poses: number[];                 // 7 per frame
    teleport?: number[];             // frame indices written with teleport
  };
}
interface DriveSpec { target: number; body: number; offset?: { position: Vec3; rotation: Quat4 } }
// SceneSpec3D gains: drives?: DriveSpec[]
// AttachmentElementSpec gains:
//   stiffness: number | null | 'pin'
//   skin?: { targets: number[]; weights: number[]; anchors: Vec3[] }   // up to 4; replaces `target`
```

- Skeletons are not a spec concept: a spec stores what is simulated (targets, drives, links), as
  DEFORMABLES §8 decided for meshes. A skeleton becomes targets with tracks.
- The validator refuses a capsule that is not fixed, a skin with more than four influences or
  weights summing to 0, a drive of a dynamic body, and a track whose length is not a multiple of 7.
- Loaders: `toReference3D` refuses capsules (the reference has no capsule or sphere collision); the
  harness GPU backend runs them.

## 9. CPU reference and validation

### 9.1 What goes into `src/avbd3d/ref/` (opt-in only)

The reference stays a bit-identical port of the C++ demo for default parameters
(`tests/avbd3d-ref.test.ts` against `tests/fixtures/oracle3d`); no fixture is regenerated.

- **Target anchors (D2-3).** A `TargetAnchor` force: a world ball joint or world-point distance
  element whose anchor moves after `initialize()`, as `moveTargetAnchors` does, and a skinned
  version. Today this is a test-local subclass (`tests-gpu/targets.gpu.test.ts:127-146`); promoting it
  lets the harness run target scenes through the reference. Scenes without it run the same code.
- **No collision code.** The reference has no spheres, so no particle contact (DEFORMABLES §1.6).
  Capsule geometry is validated against a pure TypeScript closest-point oracle in
  `src/avbd3d/capsule.ts` (outside `ref/`), as the Stage 7 narrowphase was checked on 300 random
  pairs (PLAN Stage 7).
- **No kinematic bodies.** The reference does not move fixed bodies by their velocity (only bodies
  with mass, `ref/solver.ts:190-194`); driven proxies are validated GPU against GPU
  (driven against `moveTo`), as D1-6 did.

### 9.2 Acceptance cases (bounds provisional until the first measurement; M4 Max)

| # | Case | Pass |
|---|---|---|
| 1 | Bulk target write | Buffer bytes equal per-target writes; host time per frame at 150 and 1,500 targets recorded |
| 2 | Random particle–capsule pairs (1,000, with caps and sides, inside and outside) | Normal within 1e-5 rad and depth within 1e-6 m of the CPU oracle |
| 3 | Particle resting on a fixed capsule (side, cap) | At `r_c + r_p − margin` within 2e-5 m after 15 s (D1-5 reached 1.9e-6 on a box) |
| 4 | Sliding along a fixed capsule's top line | Deceleration at μg within 1e-3 relative (μ 0.1, 0.3, 0.6) |
| 5 | Dynamic box and sphere against a kinematic capsule | A capsule driven sideways pushes a resting box as an equivalent driven box does, within 1 cm over 2 s; a sphere bounces off it with no NaN |
| 6 | Capsule sweep through a hanging sheet (1 to 8 m/s; dt 1/60, 1/120) | With `s = 0`: tunnelling recorded (expected above §3.4's speeds). With `s ≥ v·dt`: no particle crosses the axis; largest depth ≤ margin + 5 mm; no particle moves while the capsule passes it farther than `s` |
| 7 | Pins | A pinned particle on a moving target is at `target ⊗ local` within 1e-6 m (f32) each step; teleport jumps it with zero velocity; removing the pin restores its mass |
| 8 | Skinned links (4 influences, 100 random poses) | Pin position equal to the CPU LBS within 1e-6 m; soft follow at stiffness 1e3: steady offset and effective stiffness recorded (the §5.3 equilibrium) |
| 9 | Collar on a walking skeleton (procedural walk at 1.4 m/s) | Pinned collar error ≤ 1e-6 m; for comparison, hard-attachment lag recorded at 1, 2 and 4 steps a frame |
| 10 | Respawn | Skeleton teleported 2 m with `cape.transform`: largest change in a distance element's strain < 1%; no particle speed above its speed before |
| 11 | Paper case: flag hard-attached to bone targets (the D1-8 flag with its hoist on targets of a swinging arm) | Attachment error ≤ 2e-2 m each frame (D1-8's bound); no NaN over 600 steps; frame times on the M1 and GTX 1080 (open since D1-8) |
| 12 | Defaults unchanged | Fake-device fingerprints of a World without capsules, targets or particles; pinned module hashes (`tests/damping.test.ts`, `tests/world-anchors.test.ts`, `tests/particle-collision.test.ts`); particle variant text unchanged when `s = 0` and no capsule exists |

### 9.3 Bench cases for the deformable set

`BenchCase` has only `build` (`bench-cases.ts:64-78`); a skeleton case needs a per-step hook that
writes target poses (counted in wall time). Proposed rows in `bench-deformables.ts`, with the
existing columns plus targets, links and proxies:

- **Cape 1.2k on a walking skeleton:** 13 capsules, 20 bound bones, 20 skinned pins, 2 steps a frame.
- **Ten capes on ten skeletons:** 12,000 particles, 130 capsules, 200 targets; the at-scale case for
  target writes and the mixed-size broadphase (§3.2).
- **Sheet swept by a capsule at 6 m/s,** `s` 0 and 0.1 m: pairs, contacts and collision time.

No row is a performance claim; M1 and GTX 1080 numbers need those machines.

## 10. Migration as small PRs

Each PR runs `pnpm check` (AGENTS.md gate) and its own rows of §9.2. PRs touching collision or the
solve compare fake-device fingerprints and module hashes with `main`, as D1-3 to D1-7 did.

| PR | One-sentence scope | Depends on | Gate beyond `pnpm check` |
|---|---|---|---|
| **D2-1** | Target groups: `World.addTargets` with contiguous records, `setPoses`/`setMatrices` and an allocation-free host write, one upload per group per step. | — | Case 1; World without targets fingerprint unchanged |
| D2-2 | Pins: `LINK_PARTICLE` in the targets module and `attach(..., { stiffness: 'pin' })`, with batch `attach`. | — | Case 7; solvers without targets make, compile and encode what they did (fake-device log, as `tests/gpu-targets.test.ts`) |
| D2-3 | Skinned links (pins and anchors, up to four influences) and the reference's opt-in `TargetAnchor`. | D2-2 | Case 8; `oracle3d` bit-identical |
| D2-4 | Fixed and kinematic capsules: shape code, narrowphase and raycast variants, `addCapsule`, `BodyMesh` capsules, `capabilities.capsules`. | — | Cases 2-5, 12; API.md |
| D2-5 | Opt-in speculative particle contacts against fixed bodies (`particleContactDistance`). | D2-4 for the capsule sweep (boxes alone can land first) | Case 6, 12 |
| D2-6 | `bindSkeleton`, the Three.js matrix adapter, `ParticleSet.transform`, and a headless example. | D2-1, D2-3, D2-4 | Cases 9, 10; API.md |
| D2-7 | Scene spec additions (§8), harness support and the three bench rows. | D2-3, D2-4 | v1 hashes unchanged; v2 round trip; two bench runs recorded |
| D2-8 | Demo: a cape pinned to a walking character; the bone-driven flag paper case; gallery entries. | D2-6, D2-7 | Case 11 headless; page not viewed on this machine (remote QA only); target-hardware times owner-run |

**D2-1 progress, 2026-12-03 (STE-3655; branch `ste-3655-d2-1-target-groups`, on `main` at `46a00a8`).**
Implemented as §2.2 and §7.1 describe: `World.addTargets(count, poses?) → TargetGroup | null`,
`group.setPoses` / `setMatrices` (teleport per call), `group.target(i)` members that work with
`attach` and `drive`, `group.remove()`, one upload of the run per step in which the group was set.
Host side only; no WGSL, no solver change beyond `TargetStage3D.write` (below), default shaders and a
World without targets unchanged (the fake-device fingerprints of `tests/world-particles.test.ts` are
untouched). Reference: [API.md](API.md) "Target groups". Corrections and departures, recorded where
the source and the design differ:
- **Correction (§2.2).** "The solver keeps `writeTargets` and gains an internal typed-array path":
  `TargetStage3D.write` already took any `ArrayLike<number>`; its cost was the arrays it built per
  pose. It is now allocation-free per pose and writes and throws what it did (same bytes, same
  messages), so there is one path for single targets and groups and no new solver method.
- **Departure: members take their poses from the group alone.** `member.set` and `member.remove`
  throw. A member written alone would be overwritten by the group's next whole-run write, and
  `Target.remove` would free a record inside a run that the group still writes over a later owner.
  The design left this unsaid. Teleport stays per call, so per-member teleport is not available.
- **Departure: two uploads in a group's first step** when poses were set before it (the placement
  jump, then the poses), as for a single target; one per step after that.
- **Departure: `setMatrices` refuses more than §2.2 listed**: a zero column, a mirror (negative
  determinant) and a skew (columns not orthogonal, |cos| > 1e-3), beside non-uniform scale (1e-4
  relative, as designed). Each has no rigid pose, and a quaternion taken from one would be wrong
  silently. The 1e-3 skew tolerance is mine, not measured against real skeleton matrices.
- **Measured (host JavaScript, stub device, Node 25, M4 Max, other jobs running; supersedes the §2.2
  table's cost of the write, not its comparison):** the stage write over a range, 150 / 1,500 targets,
  0.011 / 0.091 ms a frame (was 0.133 / 1.27 on the same stub, per-pose arrays); `setPoses` 0.007 /
  0.039 ms, `setMatrices` 0.015 / 0.134 ms, `setMatrices` plus a `World.step` 0.024 / 0.245 ms, and
  one `Target.set` per target plus a step 0.075 / 0.624 ms with 150 / 1,500 uploads. No GPU,
  `writeBuffer` or decomposition-in-a-browser cost was measured, and nothing for the M1 or GTX 1080.
- **Case 1** (§9.2): buffer bytes equal per-target writes at 150 and 1,500 targets over three frames
  including a teleport (`tests/world-target-groups.test.ts`); `setMatrices` agrees with the same poses
  through `setPoses` (positions bit-equal, rotations within 1e-6 of unit dot product, four 180-degree
  rotations and four scales included). A GPU case, a group of 100 targets each driving a fixed box
  set with Three.js `Matrix4.compose` matrices (scale 0.5 to 2): within 1.2e-6 m and 2.7e-7 rad of the
  interpolated poses mid-frame and 6.6e-7 m and 2.2e-7 rad at the frame's end at 4 steps a frame
  (D1-6 bound 1e-5), the same at 2 steps a frame over 30 frames, a teleport leaving the boxes at rest
  where an ordinary 3 m write is 181 m/s (`tests-gpu/world-target-groups.gpu.test.ts`).

**D2-2 progress, 2026-12-03 (STE-3655; branch `ste-3655-d2-2-pins`, from `main` at `46a00a8`, with
D2-1 merged in at `b1008c8`).** Implemented as §5.1 and §7.1 describe, with the corrections recorded
at the end of §5.1: `LINK_PARTICLE` (3) in `layout.ts` and `three-avbd/advanced`; a pin branch in
`wgsl-targets.ts` (`applyTargets`: the velocity onto `target ⊗ local` over the step, or the pose at
rest on a teleport, skipped for a particle with mass); `linkTarget`/`unlinkTarget` with `{ particle }`;
`world.attach(set, index | indices, target, { local?, stiffness: 'pin' })`. Reference: [API.md](API.md)
"Pins and batch attach".
- **Defaults unchanged.** No solve, collision or particle module changed; only the targets module's
  WGSL text, which compiles only with targets. The solver-level fake-device test of a solver without
  targets (`tests/gpu-targets.test.ts`) and the World fingerprints without particles or targets
  (`tests/world-particles.test.ts`) pass unedited, and a new fingerprint of a D1-7 World with
  particles, targets and every non-pin attachment kind equals `origin/main` at `46a00a8` apart from the
  targets module's text.
- **Case 7 (§9.2), measured on the M4 Max (Dawn; other GPU jobs running):** a pinned sheet corner on
  a 0.5 m circle at π m/s, read back after every step and compared with the target's interpolated
  pose: largest error 6.1e-12 m at 1 step a frame, 1.5e-8 m at 2, 2.2e-8 m at 4 (bound 1e-6 m;
  D1-7's hard attachment trails by 1.1 cm at 2). A batch of 8 pins carrying an 8 × 8 sheet 1 m and
  45 degrees: 1.2e-7 m. Teleport: pins on the new pose at exactly 0 m/s, the sheet 0.67 m/s at most in
  the five steps after (an ordinary set of the same 0.5 m: 38.5 m/s). Unpinned particles, particles in
  a reused pinned slot, and particles whose pinning target was removed fall as free particles
  (5.5e-5 m from implicit Euler over 30 steps). Pins on D2-1 group members: 1.0e-7 m.
- **Not done here:** skinned pins and anchors (D2-3); moving the whole cloth on a respawn (a teleport
  moves only the pins; D2-6's `ParticleSet.transform`); a pin's lag on a walking skeleton (case 9,
  D2-6). No bench: the solve path is unchanged and the bench cases have no targets.

**D2-3 progress, 2026-12-03 (STE-3655; branch `ste-3655-d2-3-skinned-links`, from `main` at
`bc525ce`).** Implemented as §5.2, §5.3 and §7.1 describe, with the corrections recorded at the end
of §5.2: `LINK_SKINNED_PIN` (4), `LINK_SKINNED_ANCHOR` (5), `LINK_INFLUENCE` (6) and `SKIN_INFLUENCES`
(4) in `layout.ts` and `three-avbd/advanced`; `GpuSolver3D.linkSkin({ joint } | { particle },
influences)`; a skinned variant of the targets module; `world.attach(set, index | indices, skin,
{ local?, stiffness })` with `skin` = `{ targets: TargetGroup | Target[], weights, bones? }` and
`Attachment.skin`. Reference: [API.md](API.md) "Skinned pins and anchors".
- **Defaults unchanged.** No solve, collision, particle or reference module changed, and the
  oracles' fixtures are untouched. A solver without targets is as before (`tests/gpu-targets.test.ts`,
  unedited); a solver or World with targets but no skinned link compiles the D2-2 module text (hash
  pinned) and the D2-2 World fingerprint (`tests/world-particles.test.ts`) passes unedited.
- **Case 8 (§9.2), measured on the M4 Max (Dawn; other GPU jobs running):** pins on two and four
  influences of a group posed by Three.js `Matrix4` matrices, bones moving and turning differently,
  weights summing to 4 and 3.5, compared after every step with the blend computed in the test:
  3.6e-7 / 2.7e-7 m at 1 and 2 steps a frame, 4.8e-7 / 2.7e-7 m at 4 (bound 1e-6 m). A strip pinned
  across an elbow turning 90°: pins within 4.8e-8 m, the pinned row's turning within 1.9e-6 rad of the
  blend's. Hard skinned anchor against a plain hard attachment on the same path (0.5 m circle, π m/s):
  identical lag, 1.148e-2 m at 2 steps a frame and 9.32e-3 m at 4. Soft follow at rest (0.1 kg):
  999.9 N/m effective at 1e3 N/m, 8.28e3 N/m at 1e5 N/m (8.3%), each as a plain ramped attachment of
  that stiffness. One influence teleported 0.5 m: pins at 0 m/s on the new blend, sheet peak 0.76 m/s
  (an ordinary set: 54 m/s). Removal of a target, the group or the set, reused particle and link
  slots: free fall within 5.5e-5 m of implicit Euler.
- **Departures.** `bind` (§7.1) became `local`, the points in each bone's frame (computed from the
  current poses by default), as for single-target attachments; a bind pose with its own bone
  matrices is not taken. A skin without `bones` gives every particle the same 1 to 4 targets and
  weights. `Attachment.to` is null for a skin, which is in `Attachment.skin`. The reference's
  `TargetAnchor` (§9.1) was **not** promoted: the anchors were checked against a plain target
  attachment on the same path and by reading back `rA`, so no reference change was needed. The design
  said "100 random poses" for case 8; the test uses 60 frames of four continuously moving bones at
  1, 2 and 4 steps a frame (60 to 240 compared steps).
- **Found, not fixed:** the D2-2 targets module's `slerp` is not normalised, and on this GPU its acos
  branch (consecutive poses more than about 3.6° apart) returned rotations a few parts in 10⁶ from
  unit length, so plain attachment anchors and pins with an offset are off by about 2ε|local|.
  Measured with a throwaway probe (not committed): a plain pin 0.4 m from a target turning about z
  by 0.8 sin(2πt) rad, 1 step a frame, was 3.5e-6 m from `target ⊗ local` at worst, above D2-2's
  1e-6 m bound for pins, which its tests measured on translating targets only. Normalising it would
  change the D2-2 module text; left for a follow-up.
- **Resolved, 2026-12-03 (STE-3655):** the plain path's interpolated rotation is now normalised
  (`normalize(slerp(...))`, as the skinned path's is), in `drive` in `wgsl-targets.ts`, which serves
  plain pins, plain attachment anchors and driven bodies alike; no other use of `slerp` existed.
  `tests-gpu/world-pins.gpu.test.ts` now holds a pin, a hard anchor and a driven body 0.4 m from a
  target turning 4° to 30° a frame while it moves, at 1, 2 and 4 steps a frame, against the pose
  computed in f64 in the test. On the M4 Max (Dawn), before: up to 7.3e-6 m (pin), 6.4e-6 m
  (anchor), 4.4e-6 m (body), all at 6° a frame (the error is largest for steps of 4° to 6°; at 10°
  and 30° it was at the f32 floor); after: up to 1.6e-7, 2.4e-7 and 4.6e-7 m, inside the 1e-6 m
  bound. The pinned SHA-256 of `targetsWGSL` in `tests/gpu-targets.test.ts` changed, once, for this.
- **Not done here:** `bindSkeleton` (D2-6), scene-spec skins (D2-7), a bench row, and the collar on
  a walking skeleton (case 9).

D2-1, D2-2 and D2-4 can proceed in parallel. Until D2-4 lands, D2-6 and the demo can use sphere
chains, which need nothing new. Not in the sequence: lifting the fixed-storage or SDF refusals (§6)
and particle–SDF contact, each only on the owner's decision.

**D2-4 progress, 2026-12-03 (STE-3340; branch `ste-3340-capsule`, from `main` at `46a00a8`, with
`main` at `8a6532f` merged in).** Delivered: `SHAPE_CAPSULE = -2` with the §3.3 record; fixed,
kinematic and dynamic capsules with analytic mass and inertia; capsule pairs with spheres, particles,
boxes and capsules in a contacts variant ([`wgsl-capsule.ts`](../src/avbd3d/gpu/wgsl-capsule.ts))
compiled only from a solver's first capsule (plain, witness, hull, sensor and particle compositions),
and a raycast variant; `World.addCapsule`, `BodyMesh` `bodies: 'capsule'`, `capabilities.capsules`
and `capabilities.capsuleHullCollisions: false`. No binding, buffer, layout or solve text changes; a
World without capsules makes, compiles, writes and dispatches what `main` did (fake-device
fingerprints taken at `46a00a8`, `tests/capsule-variant.test.ts`). Reference: [API.md](API.md)
"Capsules", [FINDINGS](FINDINGS.md) 2026-12-03 "Capsules". Departures and corrections:
- **Departure: dynamic capsules** (the brief asked for them beyond §3.3's fixed and kinematic), with
  capsule–box and capsule–capsule contacts; capsule–hull pairs are refused both ways where hulls are
  native (no capsule–hull narrowphase; since 2026-12-30, STE-4440, there is one and they collide), and SDF collisions, collision backends and custom contact
  shaders refuse capsules.
- **Departure: the CPU closest-point code is an opt-in part of the reference** (`ref/capsule.ts`, used
  by `collide()` only when a body is a `Capsule`), not a separate `src/avbd3d/capsule.ts` (§9.1). The
  default scenes and `oracle3d` are unchanged. The GPU tests also check against closest-point oracles
  written in the test by dense sampling.
- **Departure: capsule contacts set bit 29** (`SDF_ROLLING_BIT`) with the sphere tag, so the unchanged
  solve evaluates them at the step-start rotation and keeps no sticking anchors; the buffer
  descriptor's `sdfRolling` note says so (masks, layout and version unchanged).
- **Correction (§3.3, inertia):** the solver applies principal moments about the world axes (upstream
  avbd-demo3d's model, `ref/solver.ts`, `wgsl-solve.ts`), so a capsule lying on its side rolls with its
  transverse moment; measured 0.466 m/s² down 10° where the axial moment would give 1.155.
- **Measured (§9.2, M4 Max):** case 2, 815 of 1,000 particle pairs touching, normal 8.8e-7 rad, depth
  1.1e-7 m (bounds 1e-5, 1e-6); case 3, side -3.7e-6 m and cap -5.9e-6 m (bound 2e-5); case 4,
  deceleration within 9.3e-4 (μ 0.1), 2.1e-4 (0.3) and 2.2e-4 (0.6) of μg (bound 1e-3); case 5, the
  box pushed by a kinematic capsule within 1.6e-5 m of one pushed by the equivalent driven box over
  2 s, and a sphere carried off a rising capsule with no NaN; case 12, the fingerprints above.
- **Remaining:** scene spec capsules and harness support (D2-7); speculative contacts and the capsule
  sweep (D2-5, case 6); a query-snapshot kernel (`querySnapshot` refused a World holding a capsule; done 2026-12-03, STE-3344);
  `BodyMesh` capsules were not viewed (no browser on this machine); nothing measured on the M1 or
  GTX 1080.

**D2-5 progress, 2026-12-03 (STE-3655; branch `ste-3655-speculative-contacts`, from `main` at
`caf203c`, with `main` at `2027347` merged in).** Delivered: `GpuParams3D.particleContactDistance` and the World option and setter of
the same name, default 0; the §3.4 `c0` encoding in broadphase and contacts variants (plain, witness,
hull, sensor and capsule compositions) compiled only from a particle solver's first step with `s > 0`;
`s` in `Params.up.w`. No binding, layout, buffer, solve or particle-solve text changes; a World or
solver that never sets it makes, compiles, writes and dispatches what `main` did (fake-device
fingerprints taken at `caf203c`, and the World rows again at `2027347`, whose contact overflow guard
changed a default World; `tests/speculative-variant.test.ts`). Reference: [API.md](API.md)
"Speculative particle contacts", [FINDINGS](FINDINGS.md) 2026-12-03 "Speculative particle contacts".
Departures and corrections:
- **Departure: `c0 = (gap + margin)/(1 − α)` only while the surfaces are apart** (`n·d > 0`); a
  touching or overlapping pair keeps the unscaled value, so resting contact is the same text and
  number as without the option. The margin is included so that `C` reaches 0 where an ordinary
  contact would; the read-back test checks `C` within 4e-8 m of gap + margin.
- **Departure: the pairs are a dynamic particle with any fixed rigid body** (`!dynamic`: still,
  `moveTo`, velocity or target-driven), every shape including hulls and sails; not pinned particles.
  §3.4 said "fixed bodies"; kinematic proxies are fixed bodies here, so this is the same set made
  explicit.
- **Departure: grid cells grow by `s` only while a fixed rigid body small enough to sit in the grid
  exists.** Large fixed bodies (a bone's capsule usually, the floor) are tested against every particle
  and need no wider cells; widening for them would cost every particle–particle cell search.
- **Departure: once compiled, the variants stay** for the solver's life when `s` returns to 0 (as
  capsules and the witness do); with `s = 0` they write `up.w = 0` and behave as the default text.
- **Departure: a solver without particles ignores `s`**, where the World refuses it without a particle
  region (`checkParticleContactDistance`).
- **Departure (case 6 bound): the depth bound applies while the proxy moves.** After it stops, the
  sheet's tension holds particles up to 0.0156 m in (box, 3 m/s); the test states margin + `r_p` =
  0.02 m for that hold. The box at 3 m/s reaches 0.0149 m while moving, 0.1 mm inside the 0.015 bound.
- **Correction (§3.4, "pushed without contact"):** an open contact contributes its penalty to the
  particle's Hessian with zero force, so a near miss within `s` stiffens the particle slightly; measured
  3.3e-6 m against the `s = 0` run at `s = 0.2` (bound 1e-4 m), no speed gained.
- **Correction (§3.4 threshold estimate):** without the option both proxies cross between 3 and 4 m/s
  at 1/60 and between 7 and 8 m/s at 1/120 (estimated 3.0 and 6.0).
- **Measured (§9.2, M4 Max):** case 6, no crossing with `s = v·dt` at 3, 6, 12 m/s (1/60) and 8, 24 m/s
  (1/120), largest moving depth 0.0149 m; case 3 at `s` 0.05 and 0.2, ≤ 4.2e-6 m; case 4 at `s` 0.1,
  ≤ 9.31e-4; case 12, the fingerprints above. The step-time cost is a script
  (`scripts/bench-speculative.ts`), not a `bench-deformables` row: within ±1% without small fixed
  bodies; +84% at `s = 0.2` with a 1.5 cm fixed cube in the grid (FINDINGS).
- **Remaining:** the normal is fixed at the step's start (rotation and grazing within a step beyond
  `s`); particles against dynamic bodies; the demo's choice of `s`; nothing measured on the M1 or
  GTX 1080.

**D2-6 progress, 2026-12-03 (STE-3655; branch `ste-3655-skeleton-binding`, from `main` at `caf203c`).**
Implemented as §7.2 describes, with the departures below: `World.bindSkeleton(options) →
SkeletonBinding | null` in [`skeleton-binding.ts`](../src/lib/skeleton-binding.ts), built on the public
World API only (`addTargets` and `TargetGroup.setMatrices`/`setPoses`, `addCapsule`/`addSphere`/`addBox`
with `Target.drive`, `attach` with a target or a `Skin`); `world.ts` gains only the forwarding method.
No solver call, WGSL, buffer, layout or descriptor changed, and a World that never binds is unchanged.
Reference: [API.md](API.md) "Skeleton binding".
- **Measured (M4 Max, Dawn, other GPU jobs running; no claim for the M1 or GTX 1080):** bound bones'
  targets (read back as 5 mm proxies on all 24 bones of a chain with a branch, 30 animated frames, 2
  steps a frame) within 7.3e-8 m and 2.9e-7 rad of Three.js's `matrixWorld.decompose`, 7.9e-8 m and
  2.9e-7 rad under a parent scaled 1.3 (bound 1e-5); a capsule proxy at an offset follows its bone
  within 7.2e-8 m and pushes a dynamic box 0.92 m, never closer than 0.2215 m (touching at the margin:
  0.22); particles resting on box, sphere and capsule proxies within 6.1e-6 m of surface plus radius
  less the margin after 3 s (bound 2e-5); pins through a SkinnedMesh within 2.2e-7 m of Three.js's
  `applyBoneTransform` vertex at 1 and 2 steps a frame and 2.6e-7 m with a parent scaled 1.3 (bound
  1e-5); a teleported 0.54 m cut leaves proxy and pins at exactly 0 m/s on the new pose (an ordinary
  write: 47.9 and 72.5 m/s); after `remove` pins fall freely and a rebind reuses the records. Host
  `update()`: 2.6 to 3.5 µs at 60 bones, 9.5 to 12.8 µs at 200 (fake device, Node 25, medians of 15
  runs, three runs), 3.6 to 9.0 B per update on average by V8's `total_allocated_bytes` over 100,000
  calls, the measurement's noise (an empty call 1.8 to 5.6 B; one object is 16 B or more).
- **Correction (D2-1, §2.2): the matrix and pose packing allocated.** `packMatrices` and `packPoses`
  (`target-poses.ts`) made no object per pose, but `Math.hypot` boxed its double arguments on V8:
  about 300 B per matrix, 17.7 kB per `update` at 60 bones (D2-1's heap note, 1.4 kB a call at 1,500
  poses, was this). Lengths are now `Math.sqrt` of the sum of squares, with `Math.hypot` only when that
  over- or underflows; the D2-1 tests (bytes equal to per-target writes, `setMatrices` against
  `setPoses`) pass unedited. Host-only; the solver's `TargetStage3D.write` was not touched.
- **Departures from §7.2.** (1) `skeleton: Skeleton | number` instead of `bones: 65`; `bones` names the
  bound subset (indices or names), default every bone; `pose` (16 numbers per skeleton bone) is
  required only with a count, else read from `bone.matrixWorld`. (2) `groups: { member, collidesWith }`
  became `group` and `collidesWith`, the names `BodyOptions` uses, plus `friction`; a proxy may set its
  own friction. (3) Box proxies (`{ size, position?, rotation? }`) beside capsules and spheres; a capsule
  is given by `from`/`to` in the bone's frame. (4) `update({ teleport? })` reads the bound Skeleton's
  `matrixWorld`s without allocation; `setMatrices` and `setPoses` take 16 or 7 numbers per **skeleton**
  bone and read only the bound ones; `matricesOf` as designed. (5) `pin(set, indices, skin)` and
  `attach(set, indices, skin, { stiffness, local, unbound })` with `skin` `{ bone }`, `{ bones, weights }`
  (skeleton indices remapped to the bound targets) or `{ mesh, vertices? }` (the mesh's `skinIndex`,
  `skinWeight` and bind positions: each influence's point is the vertex skinned by that bone alone,
  `matrixWorld · bindMatrixInverse · boneMatrixWorld · boneInverse · bindMatrix · v`, in the bone's
  rigid frame, so the blend is Three.js's skinned vertex while bones keep their scale). (6) Influences
  on unbound bones throw by default, naming particle and bone; `unbound: 'drop'` leaves them out and
  renormalises. (7) Teleport: §2.4 advised leaving animation cuts to crossfades; the brief asked for a
  reset on cuts, which is `{ teleport: true }` on any per-frame call (the existing group teleport).
- **Scale.** Dropped from targets (D2-1), so proxy offsets and radii are world units. Mesh-derived
  skinned points carry each bone's scale as it is when attached: pins stay on the skin under a
  constant uniform scale (measured at 1.3), not an animated one.
- **Not done here:** `ParticleSet.transform` (§2.4, respawn of a whole cloth), the headless example,
  cases 9 (collar on a walking skeleton, with hard-attachment lag at 1, 2 and 4 steps) and 10 (respawn
  strain), and any bench row. Proxies on many characters and the mixed-size broadphase (§3.2) are
  unmeasured.

**D2-7 progress, 2026-12-03 (STE-3655; branch `ste-3655-scene-spec-v2`, from `main` at `1d4ec61`).**
Scene spec **version 3** ([SCENE_SPEC](SCENE_SPEC.md) "Version 3"), a World loader, the harness
backend that runs it and a bench script. No solver, shader, buffer or `src/avbd*/ref/` file changed;
versions 1 and 2 read, write and hash as before (`tests/scene-spec-v2.test.ts` pins 57 version 1 hashes,
unedited). Reference: [API.md](API.md) "Scene spec version 3 and the World loader".
- **What version 3 holds:** capsule bodies; hinges (limits, velocity motor, break force); particle
  sets; targets with tracks; target groups; drives (`Target.drive`); plain (`'pin'`), skinned (`skin`)
  and ordinary attachments; distance elements; `particleContactDistance`. A writer gives a spec version
  3 only when it uses one of these.
- **Departures from §8.** (1) It is a new **version 3**, not more of version 2: §8 put capsules and
  tracks under version 2, but version 2 documents that already exist must stay valid and an older
  reader must refuse a spec it cannot run, so version 2 stays as D1 wrote it. (2) **Dynamic capsules
  are allowed** (§8 refused them); the World and the reference both have them from D2-4, so the spec
  says what is simulated. Drives still need a fixed body. (3) `toReference3D` **does not refuse
  capsules**: the reference has a `Capsule` (`src/avbd3d/ref/capsule.ts`) and builds them and hinges;
  it refuses what it has no code for (tracks, pins, skins, drives, `particleContactDistance`) naming
  the entry, and points to the World loader. (4) Added `particleSets`, `targetGroups` and
  `particleContactDistance`, which §8 omitted: a World's particle sets, its group run of target records
  and the speculative distance cannot be recovered from the flat lists. (5) `skin` is stored on the
  particle's attachment element (§8's shape), with `stiffness: 'pin'` for pins and `null` or a number
  otherwise; `TwoEndpoints` no longer carries `stiffness` (each element type does). (6) A hinge's `rest`
  is always explicit. (7) All tracks share one `stepsPerFrame` (the loader takes one clock); members of
  a group must have equal frame counts and teleports. (8) A capsule's size is `[2r, 2(h + r), 2r]`
  (§8), so `halfLength = size[1]/2 − r` is exact only when the values are binary fractions and is
  otherwise off by an ulp (tested to 1e-9 over 30 steps). (9) The bench is a script
  (`scripts/bench-skeleton.ts`, as D2-5's), not a `bench-deformables` row: the three §9.3 rows are not
  all built (see below).
- **Loaders.** `src/scene/world3d.ts` (`createSceneWorld`, `loadSceneIntoWorld`) builds a World from a
  spec through the public API only, in this order: bodies, particle sets, targets (groups with
  `addTargets`), drives, constraints, elements; `step()` follows the track clock (frame f's poses are
  written before step f·n and step k ends (k+1)/n of the way). The harness backend `avbd-world-3d` runs
  it. It refuses (naming the entry) SDF, materials, spawns, hull and sail bodies, `ignoreCollision`,
  world-attached constraints, hard springs, soft joints, a distance element on a target, rigid–rigid
  distance elements and particle–particle attachments. `avbd-gpu-3d` refuses what the reference cannot
  build (same list as `toReference3D`) and says to use `avbd-world-3d`; `rapier-3d` refuses version 3
  features. The spec's per-body `radius` and the hinge's torque arm are not used by the World.
- **Verified (M4 Max, Dawn):** a World loaded from a spec document holds **bit-identical** body and
  particle data to the same World written call by call, after 150 to 240 steps, for capsules (fixed,
  kinematic, dynamic), hinges (limits, motor, one open side, break force), particle sets with ramped
  and hard distance constraints and world-point, body and attachment ends, targets and groups with
  tracks and a teleport, plain and skinned pins, soft attachments and drives, `particleContactDistance`
  (it also changes the run), and the example document `examples/skeleton-sheet.scene.json` (36 steps;
  `overflow` 0). The hand-written side used one batched `addDistanceConstraints` where the loader makes one call per element, with no difference in the bits.
  `tests-gpu/scene-spec-v3.gpu.test.ts`, `tests/scene-spec-v3.test.ts`.
- **Bench (`scripts/bench-skeleton.ts`, M4 Max, Dawn, other jobs on the machine; no claim for the M1 or
  GTX 1080).** A 35 × 35 sheet (1,225 particles) behind a 20-bone skeleton, 13 capsule proxies, 20 pins
  skinned on two bones, 2 steps a frame at dt 1/120, per-frame pose writes inside the wall time; three
  rows in lockstep: `none` (20 pins on one static target), `bound` (`bindSkeleton`) and `spec` (the same
  scene as a version 3 document through the loader). Wall time per step, medians of 30 batches of 30
  steps, runs 1 and 2: none 2.635 and 3.022 ms, bound 2.659 and 3.053 (+0.9%, +1.0%), spec 2.626 and
  3.009 (-0.3%, -0.4%); GPU (timestamps, median of 10 steps) none 1.376 and 1.245, bound 1.507 and
  1.442, spec 1.507 and 1.442 ms; bound and spec agree in pairs (112 mean, 514 max) and contacts (31
  mean, 105 max) a step, as they should. At 50 × 50 (2,500 particles): wall 2.888, 2.867 and 2.845 ms;
  GPU 1.769, 1.966, 2.097; 397 pairs, 93 contacts mean. Two earlier runs of this script, before the sheet touched the
  proxies and before the `spec` row started its bones where `bound` did (so the rows moved differently),
  are not reported. The wall time is within about ±1.5% across rows and does not follow the GPU time: at this
  size the host's per-step submit and read path dominates, so the coupling's cost (target writes, 13
  proxies, the target passes) is below what wall time resolves here; the GPU phases show it at 0.1 to
  0.2 ms a step. Not built: the second (ten capes, 12,000 particles) and third (swept sheet at 6 m/s)
  §9.3 rows; the third is D2-5's `bench-speculative.ts`.
- **Not described by the spec:** SDF, materials with energy elements (still nothing reads them), skeleton
  or bone structure (a skeleton is targets with tracks, §8), a `ParticleSet.transform`, joints
  between a body and the world in the World loader, per-track clocks, looping tracks (a track that runs
  out holds still), and bodies added at run time.

**D2-8 progress, 2026-12-03 (STE-3655; branch `ste-3655-cape-crowd-demo`, from `main` at `32d0f0f`,
with `main` at `1d4ec61` (D2-5) merged in).** The cape demo, built to show scale: `examples/cape-crowd.*`
(page) and `examples/cape-crowd-scene.ts` (scene, public API only), `tests-gpu/cape-crowd.gpu.test.ts`,
`tests/cape-crowd.test.ts`, a gallery entry. Figures march round concentric rings, each a 14-bone
Three.js `Skeleton` built in code and posed by a walk or run cycle that is a pure function of time
(no character asset); `bindSkeleton` gives each 11 proxies (capsules on hips, torso and limbs, a sphere
head); each wears a 10 × 16 particle cape (832 distance elements) whose collar row is pinned with
`binding.pin(cape, collar, { bones, weights })` across spine, shoulder and neck bones; one crate or ball
per figure stands in the path; one World holds them all. The page draws figures as their proxies
(`BodyMesh`) and the capes as one surface read from the particle records in the vertex shader
(`three-avbd/advanced` `B_POS`, `BODY_FLOATS`, `world.bodyAttribute`, `ParticleSet.slot`); it was **not
viewed** in a browser (no browser on this machine). Measured on the M4 Max (Dawn), no claim for the M1
or GTX 1080; numbers and the scale table in [FINDINGS](FINDINGS.md) 2026-12-03 "Cape crowd".
- **Case 9, in part:** collar pins on a walking skeleton (16 figures, 480 steps) within 6.6e-7 m of
  the linear-blend skin computed in f64 from the bones' `matrixWorld` (the brief's bound 1e-5 m; §9.2's
  1e-6 m). The hard-attachment lag comparison at 1, 2 and 4 steps was not run.
- **The demo's choice of `s` (D2-5 "Remaining"):** `particleContactDistance` = the fastest limb end's
  world travel in one step, rounded up to the millimetre (`contactDistanceFor`): 0.031 m walking,
  0.074 m running at dt 1/120. With it no cape particle centre entered a proxy up to twice the run's
  limb speed (15.1 m/s); without it, from 1.5 times (11.8 m/s). Its cost at 2,048 figures: +4 to +9% a
  step (the proxies sit in the grid as small fixed bodies once there are more than 64 large ones, so
  cells grow by `s`).
- **dt 1/120 for both gaits.** At 1/60 the run stretches its cape by a third to two thirds with or without `s`, and
  without `s` particle centres enter the proxies. The walk alone would hold at 1/60 with `s` 0.062 m
  (depth 0.2 mm, 9.5% stretch), for about 0.6 times the frame cost; not taken, so both gaits share one
  step.
- **Found (library, not changed):** each `SkeletonBinding` is its own target group, and the World
  uploads each group with its own `writeBuffer` every step (`world.ts` target flush,
  `TargetStage3D.write`, which checks every pose with `Math.hypot`): at 2,048 skeletons, 12 ms of
  `binding.update` and 14 ms of `world.update` host time a frame. Coalescing adjacent groups' records
  into one upload is a library change, left for the owner.
- **Not done here:** the bone-driven flag paper case (case 11), `ParticleSet.transform` and respawn
  (case 10), bench rows (§9.3), anything on the M1 or GTX 1080.

## 11. Risks, and what I could not determine

**Risks**
- **Fast proxies** (§3.4): even with speculative contacts, a normal fixed at the start of the step
  and rotation beyond `s` leave cases where cloth enters a proxy; how often in a run cycle is
  unmeasured.
- **Mixed-size broadphase** (§3.2): proxies are 10 to 40 times the particle radius; collision cost
  at ten characters is unknown.
- **Contact margin** (§3.4): particles rest 1 cm into proxies by default, which shows on a cape.
- **The `c0` encoding** divides by `1 − α`; a user setting α near 1 must fall back, and anything
  reading contact `c0` (diagnostics) sees the scaled value.
- **Effective soft-follow stiffness** below the requested one (§5.3) will surprise D6 if not
  recorded now.
- **Three.js update order** (§2.2): reading `matrixWorld` before it is updated adds a frame of lag
  that looks like a physics bug.
- Naming: `docs/DEMO_BRIEF.md` uses D0 to D2 for demo milestones; "D2" there is not this phase.

**Could not determine**
- Whether STE-3655 is the D2 issue (not in the repository's docs; no Linear access).
- What the owner's "AVBD flag with hard attachments" adds to D1-8's `flag-pole`, which already
  hard-attaches the paper's flag to a target-driven pole; §9.2 case 11 is my reading (the hoist on
  bone targets, plus the open target-hardware timings).
- Real `writeBuffer` cost, `Target.set` overhead and matrix decomposition cost; any GPU cost of the
  target passes at scale; anything on the M1 or GTX 1080, including whether their browsers expose
  nine storage buffers.
- The hard-attachment lag on a walk, and whether 10 iterations or 4 steps a frame would be needed
  without pins.
- Everything about the controller library (§7.5), and which character asset a public demo may use.

## 12. Decisions for the owner

| # | Decision | Options | Recommendation | Why |
|---|---|---|---|---|
| 1 | Proxy shape | (a) native capsule; (b) sphere chains only; (c) capsules as hulls | **(a), with (b) as the interim** | Exact, no binding, default shaders unchanged; hulls become boxes on default devices and chains multiply bodies |
| 2 | Capsule scope in D2 | (a) fixed and kinematic only: pairs with particles, spheres, boxes; (b) also dynamic capsules, capsule–capsule and capsule–hull | **(a)** | Proxies are never dynamic, and D4 rods are where dynamic capsules are needed and can be validated |
| 3 | How collars hold | (a) pins (driven particles, skinned); (b) hard attachments as in D1 | **(a)** | Zero attachment lag by construction, and no joint record per collar particle |
| 4 | Fast-proxy fix | (a) opt-in speculative distance, default 0; (b) on by default in particle Worlds; (c) substeps only | **(a)** | Keeps D1 behaviour and modules unchanged until the sweep case (§9.2 case 6) measures its cost and benefit |
| 5 | Refusals in D2 | (a) keep SDF and fixed-storage refusals; (b) lift fixed storage; (c) lift SDF | **(a)** | No D2 case needs either; §6 lists the tests for when a consumer does |
| 6 | Demo character | (a) a procedural skeleton and walk cycle in the repository; (b) a third-party rigged asset; (c) wait for the controller library | **(a)** | No licence question and no dependency on another repository's schedule; the binding is then tested against the controller later |
