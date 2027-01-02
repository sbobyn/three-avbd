# three-avbd vs Rapier

An honest comparison, for choosing between them. Written 2026-11-02 against three-avbd `main`
plus the scene-validity labels of #60, and Rapier `@dimforge/rapier3d-compat` **0.21.0** (the
version the comparison harness pins; Rapier claims below are checked against that package's
type declarations unless marked otherwise). The detailed research log is
[RAPIER_COMPARISON.md](RAPIER_COMPARISON.md); this page is the summary. The feature-by-feature checklist,
with source and test evidence for every row, is [COVERAGE.md](COVERAGE.md) (2026-12-10). Section 2 was re-checked
against the 0.4.0-rc.1 source and section 3 rerun on 2026-12-08 (STE-3288).

Rules this page keeps: every number has a machine, date and source; anything not measured is
marked **(unverified)** or **(pending)**; no speedup ratio is quoted where either engine missed
the quality target.

## 1. What each engine is for

**Rapier** is a mature, general-purpose CPU physics engine (Rust compiled to WASM) with a broad
feature set, synchronous queries, sleeping and character/vehicle controllers: the default choice
for gameplay physics in a browser.

**three-avbd** steps rigid bodies entirely on the GPU (WebGPU) with Augmented Vertex Block
Descent and draws them straight from the solver's buffers: it is for scenes with tens or hundreds
of thousands of interacting bodies, destruction and breakable structures, where a CPU engine runs
out of frame budget.

## 2. Feature parity

[COVERAGE.md](COVERAGE.md) re-checks this table against the source and Rapier's 0.21 guide, and adds
Rapier 0.21's soft bodies, which this table does not list.

`has` / `partial` / `missing`. Plan column: **0.4** ships now, **0.5** planned next, **later**,
**doc** (documented difference, no fix planned). Plans are intentions, not commitments.

### Bodies

| Capability | Rapier 0.21 | three-avbd | Plan |
|---|---|---|---|
| Dynamic / fixed bodies | has | has | 0.4 |
| Kinematic bodies | position- and velocity-based | partial: a fixed body's `moveTo` slides it to a target over the next steps, carrying what it touches; a fixed body given `set({ velocity })` keeps moving (conveyor, turntable; `src/lib/world.ts`, `Body.moveTo`) | 0.4; doc |
| Forces, impulses, torques | has | has (queued for the next step; persistent forces until `clearForces()`) | 0.4 |
| Mass / inertia override | has, incl. centre-of-mass offset | partial: `massProperties: { mass, moments }` (principal moments only; the body frame must be the principal frame) | 0.4 |
| Linear/angular damping | has | current source: per-body exponential velocity decay, standard/SDF built-in integrator; [limits](API.md#per-body-velocity-damping) | STE-3328 |
| Per-body gravity scale | has | current candidate source: option/getter/setter, standard/SDF built-in integrator; bounded M4 Max checks | candidate0.4, STE-3328 partial |
| Axis locks | has | missing | later |
| Restitution | has, with combine rules per pair | has since 2026-12-29: `restitution` per body, one `restitutionCombine` rule per World; impacts above 1 m/s between rigid bodies (STE-3329) | 0.5 |
| Friction | coefficient + combine rules | partial: coefficient, cone friction, combined by geometric mean (not configurable) | doc |
| Sleeping | has | opt-in (2026-12-03, STE-3332): `World.create({ sleep: true })`, `body.sleeping`, `body.wake()`, `body.allowSleep`; whole islands, warm wake, slow spinners excused in islands of 20 or more (since 2026-12-04), a quiescent World encodes no step; contact and sensor events hold across sleep (S4); not with fixed storage or SDF ([API.md](API.md#island-sleeping-opt-in--2026-12-03-ste-3332)) | 0.4 |
| Enable / disable a body | has (`RigidBody.setEnabled`) | has: `body.setEnabled`, `body.reset`, same lifetime ID and slot ([BODY_LIFECYCLE.md](BODY_LIFECYCLE.md)) | 0.4 |
| Fixed-storage pools | no equivalent | has: `three-avbd/pool`, `storage: { growth: 'fixed' }`; acquire/release/step create no GPU buffers or pipelines (asserted in `tests-gpu/pool.gpu.test.ts`). No speedup over add/remove is claimed | 0.4 |
| Lifetime body IDs | handles | has: `body.id`, never reused; events and rays keep the handle they captured | 0.4 |

### Shapes

| Capability | Rapier 0.21 | three-avbd | Plan |
|---|---|---|---|
| Box, sphere | has | has | 0.4 |
| Convex hull | has | has, at most 32 vertices (`MAX_HULL_VERTICES`, `src/avbd3d/hull.ts`; larger point sets are reduced to 32). Native hull collision needs a ninth storage buffer per stage; otherwise hulls collide as their bounding box (warned once; `requireHulls: true` refuses instead) | 0.4 |
| Capsule | has | has: `world.addCapsule({ radius, halfLength })` (0.4.0-rc.1, STE-3340) | 0.4 |
| Cylinder, cone, round shapes | has | missing: approximate with a hull | doc |
| Compound colliders | has | has: `world.addCompound({ parts })` with box, sphere, capsule and hull parts (0.4.0-rc.1, STE-3341, STE-3343) | 0.4 |
| Triangle mesh, heightfield | has | has, static: `world.addStaticMesh(geometry)` (moves as a fixed body with `moveTo`) and `world.addHeightfield({ heights, rows, columns, size })` with holes; boxes, hulls, capsules, spheres, compounds and particles collide with them (0.4.0-rc.1, STE-3343). `three-avbd/queries` still offers CPU queries against static meshes on their own | 0.4 |
| Voxels | has (`ShapeType.Voxels`) | no collider; Voxel City uses one body per voxel | doc |
| Non-convex via SDF | no (trimesh or decomposition) | has, **experimental** (`three-avbd/sdf`, [SDF_WORLD.md](SDF_WORLD.md)) | 0.4 experimental |

### Joints

| Capability | Rapier 0.21 | three-avbd | Plan |
|---|---|---|---|
| Fixed, ball (spherical) | has | has | 0.4 |
| Spring | `JointData.spring(rest, stiffness, damping)` | partial: stiffness and rest length, no damping | 0.5 |
| Breakable joints | none built in (no threshold in the 0.21 declarations) | **has**: `breakForce`, `breakOnPull`, `onBreak`, all on the GPU | 0.4 |
| Plastic joints | none | **has**: `yieldForce` bends and keeps the bend, `breakBend` tears | 0.4 |
| Joint force readout | has | has: `world.readJoints()` → `joint.force` | 0.4 |
| Revolute (hinge) with limits and motors | has | has: `addJoint(a, b, { type: 'hinge', axisA, axisB, limits, motor })`, velocity and position motors; `swingTwist` limits on ball joints (0.4.0-rc.1, STE-3336, STE-3338, STE-3697). Known issue STE-3745: a hinge limit can jump past its angle when a ragdoll presses it | 0.4 |
| Prismatic (slider) with limits and motors | has | has since 2026-12-29: `addJoint(a, b, { type: 'slider', axisA, limits, motor })`, velocity and position motors, spring and damper (STE-3339) | 0.5 |
| Rope, generic | has | missing | later |
| Multibody (reduced coordinates) | has | missing | never |

### Queries, events, integration

| Capability | Rapier 0.21 | three-avbd | Plan |
|---|---|---|---|
| Nearest raycast | has, synchronous | has: GPU, async, batched (`world.raycasts`, up to 65,535 rays a call); brute force rays × bodies; the answer arrives a frame or two later | 0.4 |
| All hits, shape casts, point/AABB queries vs bodies | has, synchronous | partial: `world.querySnapshot()` gives `raycast`, `raycastAll`, `overlap`, `sweep` and `closestPoint` on the CPU over a read snapshot of the bodies, so a frame or more old (0.4.0-rc.1, STE-3344) | 0.4 |
| CCD | has (`enableCcd`, soft CCD) | partial, opt-in: `ccd: true \| { minSpeed }` (and `world.ccd`), speculative contacts for fast dynamic bodies against fixed shapes; `ccdDynamic` opt-in for two dynamic bodies. Not covered: hull against a fixed hull, large rotation within a step. Known issue STE-3746: at 60 Hz a fast box can tumble through a wall (0.4.0-rc.1, STE-3343) | 0.4 experimental |
| Sensors | has | has: body option `sensor` and `body.setSensor`; overlaps reported asynchronously with the other events; not on SDF or custom collision (0.4.0-rc.1, STE-3328) | 0.4 |
| Contact begin/end events | has | partial: begin/end with point, normal and the begin step's impulse, filtered on the GPU and delivered at the next readback; bounded, with loss counters | 0.4 |
| Contact force events | has (threshold per collider) | partial (STE-3333, 2027-01-01) · [per-body threshold](API.md#contact-forces-and-event-lifecycle), summed normal load per rigid pair per solved step, asynchronous and bounded | current source |
| Collision filtering | collision groups, solver groups, hooks | partial: 32-bit group/mask | doc |
| Character, vehicle, PID controllers | has | character: `CharacterController` (2026-12-29); a car can be built from joints ([example](../examples/car-scene.ts)); no PID controller | character shipped; example only (vehicle) |
| Snapshots (save/restore) | has (`takeSnapshot`) | has: `world.save()`, `world.restore(snapshot)`, `World.encodeSnapshot` / `decodeSnapshot`; a snapshot restores only into a World rebuilt with the same options and structure (0.4.0-rc.1, STE-3347) | 0.4 |
| Debug render | has (`world.debugRender()`) | has: `DebugColliders`, a `THREE.LineSegments` of every collider from the last readback (2026-12-10, STE-3288) | 0.5 |
| Rendering | copy poses from CPU into your meshes | **zero-copy**: `BodyMesh` draws from the solver's GPU buffer | 0.4 |
| Headless | WASM anywhere | WebGPU needed: Node with Dawn (`World.create({ device })`), workers | 0.4 |
| Runs without WebGPU | yes | **no**, and no CPU fallback | doc |

## 3. Performance

### Rerun on current main — 2026-12-08

This section supersedes the step times of the earlier tables below; those stay as the history.

- **Machine**: Apple M4 Max (the dev machine), macOS (darwin 25.6.0), on AC power. No claim for the
  M1 or the GTX 1080.
- **three-avbd**: Node v25.2.1 with Dawn (`webgpu` 0.6.1), library source of `main` at `ed3fa12`
  (0.4.0-rc.1 plus later fixes). The runs used branch commits `7c40469` and `1d13788`, which add
  only the harness and docs. Later `main` adds only opt-in solver paths these runs do not use
  (cloth self-contact; `startAtRestMovingSupport`, a `World` default).
- **Rapier**: `@dimforge/rapier3d-compat` **0.21.0**, the pinned version. The compat build is
  non-SIMD WASM and runs **single-threaded** on Node's main thread, so every Rapier number below
  uses one CPU core.
- **Data**: [measurements/rapier-rerun-2026-12-08.json](measurements/rapier-rerun-2026-12-08.json).
  The harness is `scripts/rapier-rerun.ts`.

How it was measured:

- **Processes**: one Node process per engine, variant and run. Each process first runs a 20-step
  warm-up scene.
- **Runs**: 5 per variant. The deterministic outcome cases (analytic, CCD) ran once.
- **Order**: the variant order alternates between runs.
- **Quiet GPU**: a lock shared with the other agents on this machine, plus a check for other Node
  GPU work before and after every run. Four runs were repeated because another agent's GPU tests
  ran beside them.
- **Chunks**: the runs went in chunks (A: grids, sphere stack and 9k ring; B and D: 110k ring;
  C: piles, analytic, joints, CCD and events; E: a control). The JSON keeps the chunk of every row.
- **Step time**: the comparison runner's `runOne`, in batches of 10 steps, each batch waited for
  completion. This is serialized step latency, not pipelined throughput or rendered frame time.
  Median and p95 are over every batch of every run.
- **GPU time**: the sum of the step's compute-pass timestamp queries, from a separate run with the
  same lead-in. three-avbd encodes one compute pass per step.
- **Repeatability**: every run replays to the same final state bit for bit, and every quality
  number was identical across its 5 runs.
- **Rapier settings**: its defaults, with sleeping and CCD off unless a row says otherwise.
- **Same-iteration rows**: both engines run the same iteration count (for Rapier, solver
  iterations, one PGS iteration each).

**Caveat: GPU load the lock cannot see.** The lock and the process check see only other agents'
Node GPU work, not the desktop (window server, app GPU processes) or other work outside the lock.
Chunks B–D ran on a busier GPU than chunk A. A control (chunk E) reran two chunk-A cases at the end:

- The 9k ring took 2.35 ms/step (GPU 2.24) against 1.79 (GPU 1.61) in chunk A.
- The 1k grid with `directPrimal` took 0.92 against 0.78.
- With none of this work running, the GPU reported a median of 61–62 % busy (`ioreg` device
  utilization, sampled every 5 s before and after the control).

So the three-avbd step and GPU times of the 110k ring, the piles, joints, CCD and events
(chunks B–D) may read up to about 30 % high. Quality numbers are unaffected. Rapier does not use
the GPU, though CPU load from other agents could still slow it.

Quality comes first. The contact target is floor and pair depth both ≤ 1 % of the smallest body
dimension. As before, no speedup ratio is quoted where either engine misses it.

**Resting grids** (4 iterations, 120-step lead, 600 measured; quality was the same at every size):

| Variant | 100 bodies, ms/step median (p95) | 1k | 10k | GPU ms (100 / 1k / 10k) | Floor / pair depth | Contact target |
|---|---|---|---|---|---|---|
| Rapier | 0.17 (0.18) | 1.48 (2.61) | 14.6 (16.5) | — | 0.8 / 5.2 mm | met |
| Rapier, sleeping on | **0.018** (0.028) | **0.12** (0.43) | 1.05 (1.18) | — | 0.8 / 5.0 mm | met |
| three-avbd | 1.39 (1.56) | 1.51 (4.09) | 1.42 (1.57) | 0.96 / 0.82 / 0.91 | 11.8 / 11.7 mm | missed |
| three-avbd, margin 0.001 | 1.37 (1.50) | 1.51 (2.14) | 1.38 (1.57) | 0.95 / 0.88 / 0.93 | 3.8–4.4 / 6.9–7.1 mm | met |
| three-avbd, `directPrimal` | 0.65 (0.83) | 0.78 (0.88) | 0.84 (0.88) | 0.57 / 0.69 / 0.75 | as three-avbd | missed |
| three-avbd, sleep (+ `directPrimal`) | 0.58 (0.88) | 0.55 (0.68) | **0.57** (0.69) | 0.47 / 0.46 / 0.48 | 9.1–9.3 / 8.9–9.1 mm | met |

The three-avbd sleep rows are the solver with `sleep: defaultSleep()`. The solver still encodes
every step; a `World` with every island asleep encodes none, and that saving is not measured here.

**Sphere stack** (`sphere-pile-hcp-100`, 100 close-packed spheres; 120-step lead, 600 measured):

| Iterations | Variant | ms/step median (p95) | GPU ms | Floor / pair depth | Contact target |
|---|---|---|---|---|---|
| 4 | Rapier | **0.35** (0.37) | — | 0.28 / 0.58 mm | met |
| 4 | three-avbd | 1.40 (1.48) | 0.94 | 13.1 / 11.2 mm | missed |
| 4 | three-avbd, margin 0.001 | 1.40 (1.53) | 0.95 | 3.4 / 2.6 mm | met |
| 4 | three-avbd, `directPrimal` | 0.74 (0.87) | 0.66 | as three-avbd | missed |
| 10 | Rapier | **0.67** (0.71) | — | 0.27 / 0.72 mm | met |
| 10 | three-avbd | 3.45 (3.63) | 2.26 | 10.9 / 10.3 mm | missed |
| 10 | three-avbd, margin 0.001 | 3.44 (3.59) | 2.22 | 1.5 / 1.8 mm | met |
| 10 | three-avbd, `directPrimal` | 1.55 (1.65) | 1.42 | as three-avbd | missed |

**Settled piles** (boxes dropped with no initial overlap; a 2,400-step (40 s) lead, then 600
measured steps; quality is the final-window metric over the last 60 steps):

| Scene | Iterations | Variant | ms/step median (p95) | GPU ms | Floor / pair depth | Max speed | At rest | Target, settled |
|---|---|---|---|---|---|---|---|---|
| 1k | 4 | Rapier | 2.70 (2.93) | — | 3.0 / 12.2 mm | 0.000 m/s | 100 % | missed |
| 1k | 4 | Rapier, sleeping on | **0.12** (0.15) | — | 3.1 / 11.7 mm | 0 | 100 % | missed |
| 1k | 4 | three-avbd | 1.66 (1.79) | 1.34 | 14.0 / 20.6 mm | 0.007 m/s | 100 % | missed |
| 1k | 4 | three-avbd, margin 0.001 | 1.66 (1.82) | 1.34 | 5.2 / 5.3 mm | 0.003 m/s | 100 % | **met, settled** |
| 1k | 4 | three-avbd, `directPrimal` | 1.44 (1.55) | 1.33 | as three-avbd | | | missed |
| 1k | 4 | three-avbd, sleep (+ `directPrimal`) | 0.70 (0.76) | 0.60 | 17.4 / 17.4 mm | 0 | 100 % | missed |
| 1k | 10 | Rapier | 5.28 (5.59) | — | 2.2 / 12.7 mm | 0.001 m/s | 100 % | missed |
| 1k | 10 | three-avbd, margin 0.001 | **3.88** (4.10) | 2.29 | 2.4 / 2.9 mm | 0.000 m/s | 100 % | **met, settled** |
| 10k | 4 | Rapier | 38.5 (42.8) | — | 8.1 / 39.5 mm | 0.000 m/s | 100 % | missed |
| 10k | 4 | Rapier, sleeping on | 1.22 (1.37) | — | 11.2 / 38.2 mm | 0 | 100 % | missed |
| 10k | 4 | three-avbd | 2.15 (2.40) | 1.94 | 18.0 / 39.3 mm | 1.24 m/s | 99.4 % | missed |
| 10k | 4 | three-avbd, margin 0.001 | 2.12 (2.37) | 1.90 | 8.9 / 94.1 mm | 0.15 m/s | 99.8 % | missed |
| 10k | 4 | three-avbd, `directPrimal` | 2.05 (2.29) | 1.94 | as three-avbd | | | missed |
| 10k | 4 | three-avbd, sleep (+ `directPrimal`) | **0.70** (1.67) | 0.64 | 17.4 / 76.3 mm | 0 | 100 % | missed |
| 10k | 10 | Rapier | 68.5 (69.9) | — | 9.0 / 31.2 mm | 0.003 m/s | 100 % | missed |
| 10k | 10 | three-avbd, margin 0.001 | 4.01 (4.23) | 3.24 | 3.8 / 61.6 mm | 0.17 m/s | 99.99 % | missed |

The worst depth over the whole run (in the JSON) is dominated by the drop: 99–124 mm floor and
263–417 mm pair for Rapier, 167–314 mm and 451–791 mm for three-avbd.

**Scale** (4 iterations; neither engine meets the contact target on these impact scenes, so the
times are not quality-matched and no ratio is quoted):

| Scene | Variant | ms/step median (p95) | GPU ms | Worst floor / pair depth |
|---|---|---|---|---|
| ring-9k (9,132 bodies; 60-step lead, 120 measured) | Rapier | 56.6 (70.4) | — | 429 / 1,283 mm |
| ring-9k | Rapier, sleeping on | 58.1 (70.2) | — | 375 / 1,283 mm |
| ring-9k | three-avbd | 1.79 (2.39) | 1.61 | 509 / 961 mm |
| ring-9k | three-avbd, `directPrimal` | 1.74 (2.41) | 1.64 | 509 / 961 mm |
| ring-110k (110,442 bodies; 30-step lead, 60 measured) | Rapier | 1,124 (1,151) | — | 561 / 1,809 mm |
| ring-110k | three-avbd | 11.8 (12.7); 8.6–9.0 in chunk A | 11.6 | 519 / 1,159 mm |
| ring-110k | three-avbd, `directPrimal` | 11.7 (13.4); 8.7–9.3 in chunk A | 11.4 | 519 / 1,159 mm |

The 110k three-avbd figures are the 5-run recheck. Chunk A, earlier on the same day and library
code, reached 4 runs per variant before it was cut off, with the run medians shown; only its log
kept them. See the caveat on GPU load below.

**Joints, accuracy-matched by an iteration sweep** (600 steps; joint error is the worst
ball-joint anchor separation over the run):

| Scene | Rapier: iterations → joint error, ms/step | three-avbd: iterations → joint error, ms/step (GPU ms) |
|---|---|---|
| chain-20 (20 links) | 4 → 11.0 mm, 0.034 · 16 → 0.64 mm, 0.079 · 64 → 0.034 mm, 0.27 | 4 → 15.4 mm, 1.54 (0.59) · 10 → 5.3 mm, 3.83 (1.23) · 16 → 3.2 mm, 6.03 (1.89) · 32 → 1.4 mm, 12.0 (3.64) |
| chain-heavy (last link 1000× heavier) | 4 → 697 mm, 0.037 · 16 → 43.6 mm, 0.083 · 64 → 2.7 mm, 0.26 | 4 → 120 mm, 1.55 (0.58) · 10 → 46.5 mm, 3.80 (1.22) · 16 → 28.6 mm, 6.01 (1.87) · 32 → 13.8 mm, 12.0 (3.62) |

- **chain-20**: Rapier is more accurate at every matched point. Rapier at 4 iterations
  (11.0 mm) is about as accurate as three-avbd at 4–10, and 45× cheaper per step. No three-avbd
  count up to 32 reaches Rapier's 0.64 mm at 16 iterations.
- **chain-heavy**: three-avbd is more accurate at 4 iterations (120 mm against 697 mm).
  three-avbd at 10 (46.5 mm) matches Rapier at 16 (43.6 mm), and Rapier is 46× cheaper there.
  Rapier at 64 (2.7 mm) beats every three-avbd count.
- **At the end**: three-avbd's heavy chain is at rest; Rapier's still swings (5–25 % of links
  below 0.01 m/s).

The two box stacks have no joints; they ran in the same sweep:

- **stack-heavy** (top box 1000× heavier): Rapier at 16 and 64 iterations settles and meets the
  contact target (0.07 mm floor, 0.06 ms/step). No three-avbd count does. The best, 10, rests
  13 mm deep at the default margin; at 16 and 32 the stack is still moving. **Rapier wins.**
- **stack-50** (50 unit boxes): neither engine meets the target at any count. Rapier rests with
  28 mm of pair overlap at every count; three-avbd at 16–32 rests with 11–12 mm (at the default
  margin, so 11–12 mm floor against Rapier's 3.5 mm). At 4 iterations three-avbd's stack is still
  moving (2 m/s).

**Analytic cases** (one body, 10 iterations, 120 steps): Rapier is closer to the analytic answer
in every case.

| Case | Error | Rapier | three-avbd |
|---|---|---|---|
| Free fall (2 s) | position | 17 mm | 162 mm |
| Slide | position | 4 mm | 40 mm |
| Slide | floor depth | 0.1 mm | 7.0 mm |
| Spin | angle | 0.0002 rad | 0.033 rad |
| Spin | energy | +0.02 % | −3.2 % |

three-avbd's 3.8 ms/step here (GPU 1.0 ms) is its fixed per-step cost at 10 iterations without
`directPrimal`.

**CCD and fast impacts** (4 iterations; outcomes are deterministic, one run each):

- **Mass-ratio impacts** (`impact-1/100/1000`, a sphere into a brick at 30 m/s): no tunnelling in
  either engine, with or without CCD.
  - The worst pair depth is 250 mm for Rapier with and without CCD, and 250–254 mm for three-avbd.
    With three-avbd's `ccd` it falls to 13–17 mm.
  - At mass ratio 1 Rapier ends both bodies at 15.0 m/s, the perfectly inelastic answer. three-avbd
    ends them at 13.9 and 11.9 m/s, 14 % of the momentum gone; with CCD, 14.1 and 13.1 m/s.
- **Rotating blade** (`impact-rotate`): only three-avbd with `ccd` hits the sphere. Rapier misses
  it with or without CCD, and so does three-avbd without CCD.
- **Grazing** (`impact-graze`, 240 m/s with 1 cm of clearance): no false contact in any engine or
  setting.
- **Impact train** (`impact-train`, 5 spheres into 100 boxes): Rapier meets the contact target over
  the last second (1.8 / 2.7 mm). three-avbd does not: 19.5 / 16.9 mm, and 11.6 / 11.4 mm with
  CCD. Rapier's CCD changes nothing in any of these cases.

**Contact events** (frames of one step, each waited for, 4 iterations; every body watched; 300
frames per run, 5 runs):

| Scene | Engine | Frame without events, p50 (p95) | Frame with events | Event cost, p50 | Events per run |
|---|---|---|---|---|---|
| sphere-pile-hcp-100 | Rapier | 0.35 (0.45) ms | 0.34 (0.44) ms | ≈ 0 | 0 |
| sphere-pile-hcp-100 | three-avbd | 2.29 (2.96) ms | 2.74 (3.61) ms | **+0.46 ms** | 282 |
| pile-1k-settled (120-step lead, still falling) | Rapier | 2.87 (3.67) ms | 2.81 (3.42) ms | ≈ 0 | 7,390 |
| pile-1k-settled | three-avbd | 2.69 (3.88) ms | 3.24 (4.46) ms | **+0.55 ms** | 10,419 |

Rapier counts collision start and stop events; three-avbd counts contact begin and end events, so
the counts are not like for like. three-avbd's readback now costs about 0.5 ms a frame, down from
the 3.7–4.1 ms recorded in Chrome in November (a different scene and harness, so not a like-for-like
improvement figure).

**What this supports**

- **Small scenes (100–1k) are Rapier's.** On the 100-body grid and the 100-sphere stack Rapier is
  faster at the same quality: 0.17 against 1.37 ms, and 0.35 against 1.40 ms with three-avbd at
  margin 0.001. At 1k on the grid the two are level without sleeping (1.48 against 1.51 ms); with
  sleeping on, Rapier's resting 1k scenes cost 0.12 ms.
  - `directPrimal` halves three-avbd's small-scene step (1.39 → 0.65 ms on the 100-body grid, 3.45 →
    1.55 ms on the 10-iteration sphere stack). It saves only 0.1–0.2 ms on busy piles and nothing
    measurable on the rings. It leaves results bit-identical and does not close the gap.
- **At 10k resting bodies three-avbd is cheaper**, with sleep on in both engines: 0.57 ms against
  1.05 ms on the grid (both meet the target), and 0.70 ms against 1.22 ms on the pile (both miss
  it). With sleeping off, Rapier takes 14.6 ms on the grid against three-avbd's 0.84 ms with
  `directPrimal`, but three-avbd at the default margin misses the target there.
- **Only three-avbd settles a pile to the contact target**: the 1k pile with margin 0.001, at 4
  and at 10 iterations. Rapier rests about 12 mm deep in pairs on the 1k pile at both counts.
  - On the 10k pile neither engine meets the target, and three-avbd still has a few bodies moving
    (0.15–1.24 m/s) after 50 s, where Rapier's are still.
- **Scale**: at 9k bodies three-avbd's step is about 1.8 ms against Rapier's 57 ms, and at 110k
  9–12 ms against Rapier's 1,124 ms. Both engines miss the target on these impact scenes. Rapier's sleeping does
  not help a scene in motion (58 ms at 9k).
- **Jointed chains, stiff mass ratios and analytic accuracy are Rapier's**: more accurate per
  iteration on light chains and analytic motion, and it settles the heavy stack.
  - three-avbd holds a 1000:1 chain better at low iteration counts, and only its `ccd` catches
    the rotating blade.
- **Not measured here**: rendered frame time, retained GPU bytes, and `World`-level costs (a
  quiescent sleeping World, readback pacing). Capsules, hinges, compounds and meshes are not
  compared either, because the Rapier backend in `src/harness/backend.ts` builds only boxes,
  spheres and ball joints.

### Earlier measurements (before 0.4.0-rc.1)

All on one machine (Apple M4 Max). Rapier 0.21.0. Timings are **serialized**: each step (or batch
of 10) waits for completion, so they measure step latency, not pipelined GPU throughput or
rendered frame time.

**Main-era baseline**, 2026-11-01, Node + Dawn, 1/60 s, 4 iterations each, 60 lead + 120 measured
steps, batch 10, 3 repeats, Rapier sleeping and CCD off.
Source: [data/rapier-baseline-2026-11-01.json](data/rapier-baseline-2026-11-01.json).

| Scene (bodies) | Rapier ms/step, median (range) | three-avbd ms/step, median (range) | Quality target | Valid for quality claims? |
|---|---|---|---|---|
| rest-grid-1k (1,001) | **1.54** (1.49–1.56) | 1.68 (1.67–2.37) | Rapier met, AVBD missed (margin depth) | yes |
| pile-1k (1,001) | 2.95 (2.85–3.00) | **1.50** (1.49–1.67) | both missed | no: mid-collapse window |
| ring-9k (9,132) | 67.32 (61.37–98.77) | **2.12** (2.01–2.64) | both missed | not labelled; standing walls |

**Historical scale check** (three-avbd `b3675de`, 0.2.1, before the audit fixes; same machine,
Node + Dawn, 4 iterations each, 30 lead + 30 measured steps, **one repeat**): 110,442-body ring,
Rapier median 998.10 ms/step, three-avbd 9.41 ms/step. Source:
[RAPIER_COMPARISON.md, "Initial verification"](RAPIER_COMPARISON.md#initial-verification) (no
data file retained). A smoke check, not a protocol result.

**three-avbd alone**, 2026-09-24, M4 Max, Node + Dawn
([data/bench3d/m4-max.json](data/bench3d/m4-max.json)): 110k brick ring 9.27 ms/step (4
iterations), 100k box columns 2.95 ms, 32k settled pile 2.50 ms, 506k brick gables 25.1 ms (3
iterations). In Chrome on the same machine the README reports the ring at 10.4 ms.

**Rendered, with contact events** (2026-11-01, Chrome, `/compare-frame.html`, `sphere-pile-100`,
120 frames): three-avbd's frame work was 4.4–4.9 ms against Rapier's 1.2–1.4 ms, of which 3.7–4.1 ms
was three-avbd's event readback ([RAPIER_COMPARISON.md](RAPIER_COMPARISON.md#main-era-baseline-2026-11-01)).
The scene is now labelled invalid for quality, but the readback cost is a real cost.

**Settling batch on the valid scenes**, 2026-11-02, M4 Max, Node + Dawn, three-avbd at the #60
branch head `57c7c23` (the scene-validity PR, before its squash merge), Rapier 0.21.0. 1/60 s,
600 measured steps after a 120-step lead (hcp) or 600-step lead (piles), batch 10, **3 repeats**,
Rapier sleeping and CCD off, the same iteration count for both engines (Rapier: solver
iterations, 1 PGS iteration each). ms/step is the mean of the three
repeats' step-weighted means; depths are the worst over the measured window and were identical
across repeats. Contact target: floor and pair depth both ≤ 1 % of the smallest body dimension.
Sources: `docs/data/settling-gpu-2026-11-02-{hcp,piles}-{4,10}-{0.01,0.001}.json`, one file per
scene group, iteration count and AVBD margin ([data/](data/); trimmed from the raw harness output:
per-step quality traces and body lists removed, every summary field unchanged).

`sphere-pile-hcp-100` (100 close-packed 1 m spheres, a stable stack):

| Engine | Iterations | Margin | ms/step | Worst floor depth | Worst pair depth | Contact target |
|---|---|---|---|---|---|---|
| Rapier | 4 | — | **0.31** | 0.28 mm | 0.58 mm | met |
| three-avbd | 4 | 0.01 (default) | 1.35 | 13.1 mm | 11.2 mm | missed |
| three-avbd | 4 | 0.001 | 1.33 | 3.4 mm | 2.6 mm | met |
| Rapier | 10 | — | **0.62** | 0.27 mm | 0.72 mm | met |
| three-avbd | 10 | 0.01 (default) | 3.24 | 10.9 mm | 10.3 mm | missed |
| three-avbd | 10 | 0.001 | 3.23 | 1.5 mm | 1.8 mm | met |

Both engines hold this stack. With `contactMargin: 0.001` three-avbd meets the contact target with
no extra step time in these runs; at the 0.01 default it rests about a margin deep. At 100 bodies Rapier is
about 4–5× faster per step, with both meeting the target at margin 0.001.

`pile-1k-settled` and `pile-10k-settled` (boxes dropped from height with no initial overlap):

| Scene | Engine | Iterations | Margin | ms/step | Worst floor depth | Worst pair depth | Contact target |
|---|---|---|---|---|---|---|---|
| 1k | Rapier | 4 | — | 2.48 | 110 mm | 324 mm | missed |
| 1k | three-avbd | 4 | 0.01 | 1.44 | 222 mm | 456 mm | missed |
| 1k | three-avbd | 4 | 0.001 | 1.38 | 234 mm | 425 mm | missed |
| 10k | Rapier | 4 | — | 37.9 | 124 mm | 405 mm | missed |
| 10k | three-avbd | 4 | 0.01 | 1.71 | 354 mm | 732 mm | missed |
| 10k | three-avbd | 4 | 0.001 | 1.64 | 327 mm | 755 mm | missed |
| 1k | Rapier | 10 | — | 4.74 | 99 mm | 263 mm | missed |
| 1k | three-avbd | 10 | 0.01 | 3.19 | 190 mm | 482 mm | missed |
| 1k | three-avbd | 10 | 0.001 | 4.00 | 230 mm | 480 mm | missed |
| 10k | Rapier | 10 | — | 65.9 | 116 mm | 405 mm | missed |
| 10k | three-avbd | 10 | 0.01 | 3.40 | 345 mm | 653 mm | missed |
| 10k | three-avbd | 10 | 0.001 | 3.53 | 289 mm | 762 mm | missed |

**These pile scenes do not yet measure resting quality.** Neither engine meets the contact target
on either pile, at either iteration count: Rapier's worst pair depth is 263–405 mm too. The metric is
the worst depth over the whole window, so it is dominated by the drop's impacts and transient
interpenetration, not by how the pile rests. What the table does show: three-avbd's worst
transient depths are larger than Rapier's (1.3–1.9× in pair depth, 1.9–3.0× in floor depth), and
10 iterations instead of 4 change them by 15 % or less. Because both miss
the target, the step times above are **not** a quality-matched speed comparison, and no speedup
ratio is quoted for the piles. The final-window (resting) metric below separates how each engine
rests from the impacts.

At the end of that 1,200-step run three-avbd's 10k pile was still moving (fastest body 0.50–1.27 m/s at 4
iterations, 0.69–1.45 m/s at 10, depending on the margin), where Rapier's fastest body was below
0.001 m/s at 4 iterations and 0.13 m/s at 10. On the 1k pile both engines ended with every body
below 0.013 m/s ([same data](data/), `finalQuality.maxSpeed`).

**Final-window metric** (added after this batch). Every result now
also has a `finalWindow` record, computed over only the last N measured steps (default 60), next to
the unchanged worst-over-window fields:

- **Window**: the last `--final-window` measured steps (default 60, 1 s at 1/60 s; all measured
  steps if there are fewer). Lead-in steps are never included.
- **Floor / pair depth**: for each window step, the same worst floor penetration and worst
  body–body depth the existing metrics use; the report gives the max and the p95 over the window's
  steps (`maxFloorPenetration`, `p95FloorPenetration`, `maxContactDepth`, `p95ContactDepth`, plus
  the relative maxima). Pair fields are null if any window step was unmeasured.
- **Motion**: `maxSpeed` (fastest body's linear speed on any window step), `maxKineticEnergy`
  (largest total translational KE on any window step), `finalKineticEnergy`, and `restFraction`,
  the fraction of dynamic bodies with linear speed below 0.01 m/s (`REST_SPEED`) on the last step.
- **`contactTargetMet`**: the existing contact target (full floor coverage, floor and pair depth
  ≤ 1 % of the smallest body dimension) holds on **every** window step.
- **`settled`**: `contactTargetMet` and `maxSpeed` ≤ 0.05 m/s (`SETTLED_MAX_SPEED`); null when
  pair depth was unmeasured. Angular velocity is not part of either speed test.

Final-window batch (2026-11-02, M4 Max, Node + Dawn, Rapier 0.21.0, PR #65 at `e7d4ce5`):
2,400-step (40 s) lead, 600 measured steps, metrics over the last 60; one repeat, since quality
was repeat-identical in the earlier batch, so the step times are not headline numbers. Data:
[data/final-window-gpu-2026-11-02-*.json](data/) (per-step traces dropped); commands in
[RAPIER_COMPARISON.md](RAPIER_COMPARISON.md#final-window-resting-metric).

| Scene | Engine | Iterations | Margin | ms/step | Floor max | Pair max | Max speed | At rest (last step) | Contact target | Settled |
|---|---|---|---|---|---|---|---|---|---|---|
| 1k | Rapier | 4 | — | 2.72 | 3.0 mm | 12.2 mm | 0.000 m/s | 100 % | missed | no |
| 1k | three-avbd | 4 | 0.01 | 1.47 | 14.1 mm | 14.5 mm | 0.073 m/s | 99.5 % | missed | no |
| 1k | three-avbd | 4 | 0.001 | 1.45 | 5.4 mm | 5.6 mm | 0.004 m/s | 100 % | missed | no |
| 1k | Rapier | 10 | — | 5.17 | 2.2 mm | 12.7 mm | 0.000 m/s | 100 % | missed | no |
| 1k | three-avbd | 10 | 0.01 | 3.37 | 11.7 mm | 21.5 mm | 0.001 m/s | 100 % | missed | no |
| 1k | three-avbd | 10 | 0.001 | 3.22 | **3.0 mm** | **3.0 mm** | 0.001 m/s | 100 % | **met** | **yes** |
| 10k | Rapier | 4 | — | 36.0 | 8.1 mm | 39.5 mm | 0.000 m/s | 100 % | missed | no |
| 10k | three-avbd | 4 | 0.01 | 1.64 | 17.1 mm | 71.0 mm | 1.11 m/s | 99.4 % | missed | no |
| 10k | three-avbd | 4 | 0.001 | 1.63 | 27.8 mm | 32.7 mm | 2.39 m/s | 99.9 % | missed | no |
| 10k | Rapier | 10 | — | 62.6 | 8.9 mm | 31.2 mm | 0.003 m/s | 100 % | missed | no |
| 10k | three-avbd | 10 | 0.01 | 3.29 | 12.7 mm | 111.3 mm | 0.132 m/s | 100 % | missed | no |
| 10k | three-avbd | 10 | 0.001 | 3.25 | 3.7 mm | 98.3 mm | 1.38 m/s | 100 % | missed | no |

Floor and pair are the max over the 60 window steps; max speed is the fastest body on any window
step; at rest is the share of bodies below 0.01 m/s on the last step. The contact target is 1 % of
the smallest body dimension (5 mm for these 0.5–1.2 m boxes) on every window step, and settled is
that plus max speed ≤ 0.05 m/s.

- **1k: both engines are at rest after 40 s (every body below 0.01 m/s on the last step, but for
  0.5 % at 4 iterations and margin 0.01), and only three-avbd at 10 iterations with margin
  0.001 meets the contact target** (3.0 mm floor and pair), the one configuration of either engine
  that settles by this definition. Rapier rests with about 12 mm of body–body overlap at both
  iteration counts, so it misses the pair target. At 4 iterations and margin 0.001, three-avbd is
  close (5.6 mm, 0.004 m/s). At the 0.01 default it rests about a margin deep (12–22 mm).
- **10k: Rapier is fully at rest; three-avbd is not.** It has 99.4 % or more of its bodies at rest
  at every setting, but a few still move at 1.1–2.4 m/s (0.13 m/s at 10 iterations, margin 0.01),
  and at 10 iterations a few pairs stay 98–111 mm deep. Neither engine meets the contact target
  (Rapier's pairs are 31–40 mm deep). At margin 0.001 three-avbd's floor depth (3.7 mm at 10
  iterations) is under Rapier's (8.1–8.9 mm). Section 4 says what the outliers are.
- No 10k configuration meets the target, so the 10k step times (three-avbd 1.6–3.3 ms, Rapier
  36–63 ms) are still not a quality-matched comparison. At 1k only three-avbd meets it, so no ratio
  is quoted there either.

**Browser side by side** (2026-11-02, Chrome on the M4 Max, `/compare-side.html`,
`pile-1k-settled`, 4 iterations; one observation, not saved as data): at t = 10 s three-avbd's pile
was still moving (fastest body 1.7 m/s) while Rapier's was at rest. That is consistent with slower
settling in three-avbd (by 40 s the same pile is at rest, table above); it is a single visual
check, not a measurement protocol.

What this supports today: on the 1k resting grid Rapier is as fast or faster per step and meets
the contact target. On the 1k pile after 40 s, three-avbd at 10 iterations and margin 0.001 meets
it (3.22 ms/step, one repeat) and Rapier does not, at either iteration count. At ~9k and ~110k bodies three-avbd's step is far cheaper at 4 iterations, with
both engines outside the shared quality target. On a valid 100-sphere stack both meet the target
(three-avbd with margin 0.001) and Rapier is 4–5× faster. Where the crossover lies, and how it moves when
three-avbd runs enough iterations to meet the target, is **not measured yet**.

### Full method: what the 2026-12-08 rerun covered

The plan below (release plan §3.3) ran on 2026-12-08 (above) except for rendered frame time,
retained GPU bytes and `stack-50`/`chain-20` at a shared quality target (they ran as an iteration
sweep instead). The original plan:

- Scenes: `rest-grid-100/1k/10k`, `pile-1k-settled`, `pile-10k-settled`, `stack-50`, `chain-20`,
  `impact-100/1000`, `ring-9k`, `ring-110k`; boxes and spheres only (hulls as a labelled extra).
- Metrics: completed and batched ms/step (mean, median, p95), rendered frame time, readback and
  event cost separately, build time, floor/pair depth, final max speed and kinetic energy,
  retained GPU bytes (`world.storageInfo`).
- Fairness: same dt and seed, alternating order, ≥ 3 repeats, AC power, nothing else on the GPU;
  Rapier at its defaults with sleeping on **and** off; three-avbd both at the iteration count that
  meets the quality target and at 4; no ratio where either misses the target; M4 Max only, said so.

## 4. Quality

### Resting depth is the contact margin

A resting three-avbd contact sits about `contactMargin` deep, plus a solver residual. The GPU
margin became a parameter in #55 (default 0.01 m, the reference demo's `COLLISION_MARGIN`).

| Measurement (M4 Max) | margin 0.01 (default) | margin 0.001 | Rapier 0.21 | Source |
|---|---|---|---|---|
| 1 m box / 0.5 m sphere on a floor, 300 steps | 10.37 mm | 1.87 mm | — | [FINDINGS 2026-11-01](FINDINGS.md#2026-11-01--opt-in-contact-margin) |
| `rest-grid-1k`, floor / pair depth | 11.3 / 11.1 mm, target missed | 4.4 / 7.1 mm, target met | 0.8 / 5.2 mm, met | [baseline JSON](data/rapier-baseline-2026-11-01.json); [settling status](RAPIER_COMPARISON.md#the-earlier-evidence-re-read) |
| `sphere-pile-hcp-100`, 4 iterations, floor / pair depth | 13.1 / 11.2 mm, target missed | 3.4 / 2.6 mm, target met | 0.28 / 0.58 mm, met | [settling batch](data/) (section 3) |
| `pile-1k-settled` after 40 s, 10 iterations, final-window floor / pair depth | 11.7 / 21.5 mm, target missed | 3.0 / 3.0 mm, target met | 2.2 / 12.7 mm, missed | [final-window batch](data/) (section 3) |

The default stays 0.01 in 0.4.0; for scenes where resting depth matters, set
`contactMargin: 0.001` (section 7). A new default waits until tall walls and the small benchmark
tier are re-measured at 0.001 (**pending**). Evidence so far: before `startAtRest`, a 40-course wall fell at 6 s with or without
the margin ([FINDINGS 8m](FINDINGS.md#2026-09-24--stage-8m-tall-brick-walls-at-4-iterations-slow-bodies-start-at-rest)),
so the margin was not holding walls up; the current solver has not been re-measured.

### Settling: what H1 showed

The earlier "AVBD piles don't settle" finding was wrong as a general statement. It rested mostly
on invalid scenes (2026-11-02, CPU only; [settling status](RAPIER_COMPARISON.md#settling-status-2026-11-02),
[data/settling-h1-2026-11-02.json](data/settling-h1-2026-11-02.json)):

- **`sphere-pile-100` is an unstable equilibrium** (25 single-file columns of 4 spheres). Rapier
  only "settles" it because its solve is exactly symmetric: with 1 mm of jitter Rapier topples too
  (75 bodies fallen, peak 6.6–7.4 m/s). The CPU AVBD reference with real sphere contacts topples
  at steps 55–59 like the GPU did, so it is the scene and AVBD's Gauss–Seidel order, not the GPU
  port.
- **`pile-100/1k/10k` start overlapping** (119 pairs, worst 10.3 cm, in `pile-1k`) and the
  window ends mid-collapse: Rapier ended at 10.2 m/s, AVBD at 8.7 m/s. Neither had settled.
- **Valid replacements**: `sphere-pile-hcp-100` (framed close-packed stack; Rapier and the CPU AVBD
  reference both hold it), `pile-1k-settled` and `pile-10k-settled` (no initial overlap). All
  labels live in `SCENE_VALIDITY` in `src/comparison/scenes.ts`.
- **A real gap remains on `pile-1k-settled`** for the CPU reference (demo warm start, not the GPU
  solver's `startAtRest`): at step 1,200 it still has 115 bodies above 1 cm/s at 4 iterations and
  61 at 10, where Rapier has none.
- **GPU runs of the valid scenes** (section 3, 2026-11-02): the GPU solver holds
  `sphere-pile-hcp-100` and meets the contact target with margin 0.001. On the two piles the
  worst-over-window depths are dominated by the drop's impacts for both engines.
- **The GPU solver's piles settle, with exceptions at 10k** (final-window batch, section 3: 40 s
  lead, last 60 of 600 steps). At 1k, both engines are at rest, and at 10 iterations with
  margin 0.001 three-avbd settles with less overlap than Rapier (3.0 mm floor and pair against
  Rapier's 2.2 / 12.7 mm). At 10k, 99.4 % or more of the bodies are at rest, but a few keep moving
  (up to 1.1–2.4 m/s on some window step) and a few pairs stay deeply overlapped (33–71 mm at 4
  iterations, 98–111 mm at 10), where Rapier is fully at rest with 31–40 mm pairs. That 10k tail
  is the real remaining settling gap.
- **What the 10k outliers are** (10 iterations, margin 0.001; `--dump-movers` plus a solver
  contact probe, [details](RAPIER_COMPARISON.md#the-10k-outliers)):
  - The deep pairs are overlaps from the landing that the box-box contact manifold reports as
    resolved (about −1 mm, the margin, at every contact point, with the correct normal). The
    solver therefore never pushes them apart, and rerunning the narrowphase does not help.
  - The fast bodies are short bursts of local slipping inside the pile, one buried body and its
    neighbours, not bodies on edges, the surface or the pile's rim.
  - With `startAtRest` off, max speed fell from 1.38 to 0.075 m/s (one run). Proposed 0.5 fixes
    are in the linked section; neither is implemented.

### Tall stacks at low iteration counts

At 4 iterations, tall brick walls used to creep and buckle (a 40-course ring fell at 6 s; only 7 %
of contacts sticking, against all at 10 iterations). The GPU solver's `startAtRest` (on by default)
fixed the collapse: the 110k ring stands 40 s unhit with 5 cm drift, a 40-course ring 60 s with
3–4 cm. A 4-iteration wall is still weaker under impact: a smash of the 28k ring brings down
12.3–12.7k bricks at 4 iterations and about 5.1k at 10
([FINDINGS 8m](FINDINGS.md#2026-09-24--stage-8m-tall-brick-walls-at-4-iterations-slow-bodies-start-at-rest)).
`World` defaults to **10 iterations**; the benchmarks above use 4.

### Sleeping

Sleeping is opt-in since 0.4 (`World.create({ sleep: true })`, section 2); without it every enabled
body is solved every step, and a near-settled pile keeps producing small motion and contact
begin/end events. The 2026-12-08 rerun (section 3) measured both engines with sleeping on and off:
at 100–1k resting bodies Rapier's sleeping step is far cheaper (0.018–0.12 ms against three-avbd's
0.55–0.70 ms); at 10k three-avbd's is cheaper (0.57–0.70 ms against 1.05–1.22 ms). The three-avbd
figures are the solver, which still encodes every step; a `World` whose islands are all asleep
encodes none, which is not measured there.

## 5. Determinism and latency

| | Rapier 0.21 | three-avbd |
|---|---|---|
| Same machine | deterministic (default packages; per the pinned package's README) | bit-identical on the same device when capacities are fixed up front and never grown: 600-step runs of a 4k box pile, 28k ring and 24k ragdolls compared bit for bit ([FINDINGS 8o](FINDINGS.md#2026-09-25--stage-8o-deterministic-gpu-steps-same-device)). Measured on the solver directly; through `World` this needs `storage: { growth: 'fixed' }`, since adaptive growth follows readback timing **(unverified through World)** |
| Across machines | `@dimforge/rapier3d-deterministic(-compat)`: cross-platform determinism, slower build | **not provided** (f32 on different GPUs and drivers) |
| Save / restore | `takeSnapshot` / `restoreSnapshot` | `world.save()` / `world.restore()` (same options and structure only) |
| When state is visible | synchronously after `world.step()` | on the GPU at once (rendering sees it); on the CPU after `await world.read()`, a frame or two later |
| Raycasts | synchronous | async, batched; a frame or two |
| Contact events | drained after each step | delivered with the next readback, in step order |
| Step submission | blocks the JS thread for the step | `world.update()` / `step()` queue GPU work and return |

In short: Rapier is the engine for gameplay that must decide on this frame's state, for lockstep
networking across machines and for save games. three-avbd's state lives on the GPU; game logic
works on observations one or two frames old.

## 6. When to choose which

**Choose three-avbd when**
- the scene has thousands to hundreds of thousands of interacting bodies: destruction, rubble,
  brick and voxel structures (Voxel City: 94,000 voxel bodies), piles, chain mail;
- you want structures that bend and break (breakable and plastic joints, on the GPU);
- you render with Three.js WebGPU and want instanced bodies drawn with no per-frame copy;
- you need non-convex dynamic bodies and can accept an experimental API (SDF);
- you control the target: WebGPU browsers (Chrome/Edge, Safari 26) or Node with Dawn.

**Choose Rapier when**
- the scene is small (hundreds to ~1k bodies), where it is faster at the same quality and, with
  sleeping, far cheaper at rest (section 3, 2026-12-08);
- you need accurate joint chains at low iteration counts, stiff mass ratios in stacks, or close
  analytic motion (section 3);
- you need a vehicle controller, rope joints, or mature CCD for
  every shape (three-avbd's CCD is opt-in and partial);
- game logic needs synchronous queries and this frame's poses;
- you need cross-machine determinism;
- you must run without WebGPU.

Capsules, compounds, hinges with motors, sensors, static triangle-mesh and heightfield levels,
snapshots and sleeping no longer decide it: three-avbd has them since 0.4.0-rc.1 (section 2).

**Both** (unverified pattern): Rapier for the player, triggers and level queries; three-avbd for
the debris field drawn with `BodyMesh`. The two worlds do not interact unless your code copies
state between them, which costs a readback.

## 7. Shrinking the cons today

Every snippet below uses the current public API (typechecked against `src/lib` on 2026-11-02).

**Resting depth → smaller margin.** Rests about 1.9 mm deep instead of 10.4 mm (measured above);
tall-wall stability at 0.001 is not yet re-measured.

```ts
const world = await World.create({ renderer, maxBodies: 10_000 });
world.solver.params.contactMargin = 0.001; // default 0.01 m; validated at the next step
```

**Tall-stack creep → more iterations where it matters.** `World` already defaults to 10; drop to 4
only for paper-scale scenes that need the throughput.

```ts
const world = await World.create({ renderer, maxBodies: 120_000, iterations: 4 });
world.iterations = 10; // can change between steps
```

**Idle bodies → opt-in sleep, or freeze, disable and pool.** Since 0.4 `World.create({ sleep: true })`
puts settled islands to sleep (section 4 has the cost). Without it, or with fixed storage or SDF where
sleep is unavailable, the manual pattern below still works. Freezing
with `setFixed(true)` keeps a body colliding and supporting what rests on it while it stops
moving; a hit wakes it. This stops settled-pile churn and its events; it is **not** shown to make
the step cheaper (fixed bodies still take part in collision detection), and a frozen body does not
fall if its support is removed until something touches it.

```ts
const still = new Map<Body, number>();
await world.read(debris);                      // poses and velocities of these bodies only
for (const b of debris) {
  if (!b.alive || b.fixed) continue;
  const n = Math.hypot(...b.velocity) < 0.02 ? (still.get(b) ?? 0) + 1 : 0;
  still.set(b, n);
  if (n >= 30) { b.setFixed(true); b.reportContacts = true; }
}
world.onContact(e => {
  if (e.type !== 'begin' || e.impulse < 1) return;
  for (const b of [e.a, e.b]) if (b?.fixed && still.has(b)) { b.setFixed(false); still.set(b, 0); }
});
// Out of play for good (fell off the map, far away): out of the solve, slot and ID kept
for (const b of debris) if (b.alive && b.position[1] < -50) b.setEnabled(false);
```

For bullets, shells and sparks, a pool in a fixed-storage World churns with no GPU allocation:

```ts
import { BodyPool } from 'three-avbd/pool';
const world = await World.create({ renderer, maxBodies: 1_025, storage: {
  growth: 'fixed', pairs: 8192, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
const created = await BodyPool.create(world, { capacity: 1_024,
  template: { kind: 'box', options: { size: [0.2, 0.2, 0.2], density: 500 } } });
if (!created.ok) throw new Error(created.reason);
const shot = created.pool.tryAcquire({ position: [0, 5, 0], rotation: [0, 0, 0, 1] });
if (shot.ok) setTimeout(() => created.pool.release(shot.body), 2000);
```

**No CCD → smaller steps, and sweep fast shots against static geometry on the CPU.** A body moving
`v·dt` per step tunnels through anything thinner; at 1/240 s a 40 m/s ball moves 17 cm a step
instead of 67 cm. Do not use `reuseManifolds` for fast projectiles.

```ts
const world = await World.create({ renderer, maxBodies: 10_000, dt: 1 / 240 });
world.maxSubsteps = 8;                         // 4 steps per 60 Hz frame, room to catch up
let previous = performance.now();
renderer.setAnimationLoop((now) => {
  world.update(Math.min((now - previous) / 1000, 0.1));
  previous = now;
});

import { StaticQueryScene, boxMesh } from 'three-avbd/queries';
const level = new StaticQueryScene();
level.addMesh({ ...boxMesh([0.02, 4, 4]), position: [5, 1, 0] });
const hit = level.sweepSphere({ center: [0, 1, 0], radius: 0.05, translation: [40 / 60, 0, 0] });
```

**Cylinders, cones, capsules → convex hulls.** At most 32 vertices; ask the renderer for the hull
limits, and `requireHulls: true` refuses a device that would fall back to boxes.

```ts
const renderer = new THREE.WebGPURenderer({ requiredLimits: await recommendedLimits() });
await renderer.init();
const world = await World.create({ renderer, maxBodies: 1_000, requireHulls: true });
const points: number[] = [];
for (let i = 0; i < 16; i++) {                 // two rings of 16 = the 32-vertex limit
  const a = (i / 16) * 2 * Math.PI, x = 0.5 * Math.cos(a), z = 0.5 * Math.sin(a);
  points.push(x, -0.5, z, x, 0.5, z);
}
const barrel = convexHull(points)!;            // one shape, shared by every barrel
world.addHull({ shape: barrel, position: [0, 1, 0] });
scene.add(new BodyMesh(world, { bodies: barrel, geometry: hullGeometry(barrel) }));
```

**Compound shapes → bodies welded with fixed joints.** Jointed bodies do not collide with each
other; the weld is unbreakable unless you give it a `breakForce` (which also makes it a
destructible prop).

```ts
const seat = world.addBox({ size: [1, 0.1, 1], position: [0, 1, 0] })!;
const back = world.addBox({ size: [1, 1, 0.1], position: [0, 1.55, -0.45] })!;
world.addJoint(seat, back, { anchorA: [0, 0.05, -0.45], anchorB: [0, -0.5, 0] });
```

**No hinge → two ball joints on the axis** (the gear demo's axles do this,
[SDF_GEARS.md](SDF_GEARS.md)). No limits or motor; drive it with `applyTorque`.

```ts
world.addJoint(frame, door, { type: 'ball', anchorA: [0.5, 1, 0], anchorB: [-0.5, 1, 0] });
world.addJoint(frame, door, { type: 'ball', anchorA: [0.5, -1, 0], anchorB: [-0.5, -1, 0] });
```

**Kinematic bodies → fixed bodies with `moveTo` or a velocity.**

```ts
const lift = world.addBox({ size: [3, 0.2, 3], position: [0, 0, 0], fixed: true })!;
lift.moveTo([0, 4, 0]);                        // slides there over the next update's steps
const belt = world.addBox({ size: [10, 0.2, 2], position: [0, 0, 5], fixed: true })!;
belt.set({ velocity: [1, 0, 0] });             // keeps moving: a conveyor
```

**Latency and event cost → read only what you need, batch rays, report contacts sparingly.**
A tracked read copies 160 bytes per body; every reporting body adds to the event readback.

```ts
world.track([player, ...nearby]);              // readbackEvery reads only these
world.readbackEvery = 1;
const hits = await world.raycasts([{ origin: [0, 1, 0], direction: [1, 0, 0] }, /* ... */]);
crate.reportContacts = true;                   // only the bodies that make sounds or take damage
```

**Sensors** are native since 0.4.0-rc.1 (body option `sensor`, `body.setSensor`); overlaps arrive
with the other events, a frame or two late. For a same-frame answer, test tracked positions on the
CPU or use `three-avbd/queries` overlaps against static meshes.

**Determinism on one machine → fixed storage.** `storage: { growth: 'fixed', ... }` (as in the
pool example) never grows buffers through readbacks, which is what broke repeatability in the
solver measurements; a [bounded public-World probe](WORLD_DETERMINISM.md) matched final body fields for17bodies/60steps in two pacing modes on M4 Max. Broader/hidden-state replay remains unverified.

**No real workaround yet:** rope joints, cross-machine determinism,
running without WebGPU. (Triangle-mesh levels, sensors and snapshots, listed
here before 0.4.0-rc.1, now ship natively: section 2.)

## 8. Roadmap

Current native-support tracking is in [the staged roadmap](FEATURE_PARITY_ROADMAP.md); stage labels are not promised versions. Per-body gravity scale is implemented in current candidate source. Per-body velocity damping is also implemented; spring damping remains distinct. Shipped in 0.4.0-rc.1
from the earlier list: sensors, capsules, a hinge joint with limits and motors, snapshot queries
against bodies, sleeping, compound colliders, static triangle-mesh and heightfield collision,
snapshots, and the quality-matched performance rerun (section 3). Remaining proposals include
spring damping, rope joints, sphere contact anchoring and the settling
fixes the GPU runs point to, and a small debug-lines helper. The
live side-by-side page (`/compare-side.html`) already ships in the repo. The settling
investigation and its hypotheses are tracked in
[RAPIER_COMPARISON.md](RAPIER_COMPARISON.md#settling-status-2026-11-02).


### Small predeclared qualification rows — 2026-11-10

The [bounded protocol](QUALIFICATION_MATRIX.md) and
[source-qualified record](measurements/qualification-small-2026-11-10.json) add three existing
scenes at clean source `80d355c`, 120 steps, ten iterations: rest-grid-100, sphere-pile-hcp-100
and chain-20. Default-margin AVBD failed the sphere pile's declared relative pair-depth target;
the predeclared smaller-margin configuration is a separate pass, not a replacement. Rest-grid
verdicts remain unknown at this short window. Chain passes only a coarse joint guard. No timing
comparison, public-World, large-scene, target-device or physical qualification follows.
