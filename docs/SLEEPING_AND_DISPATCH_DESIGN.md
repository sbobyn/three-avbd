# Sleeping and dispatch reduction — design proposal with measured dispatch counts, 2026-12-03, STE-3332 / STE-3690

Status: **proposal, awaiting the owner's approval. No solver behaviour, shader text, fixture, pinned
hash or test expectation is changed by it.** Source inspected: `main` at `46a00a8` ("STE-3655:
Design proposal for skeleton coupling (D2)"); every `file:line` below is at that commit. The branch
later merged `main` at `8a6532f`, which adds pinned particles driven by targets (§4.8) and changes
nothing measured here. The only
code added is an opt-in diagnostic: a dispatch counter (`src/avbd3d/dispatch-count.ts`), a
`--dispatches` column for `pnpm bench3d:gpu` (§1.3), and an isolation script
(`scripts/dispatch-isolation.ts`, §2). A solver that is not counted builds and encodes exactly
what it did; the counter wraps `device.createCommandEncoder` for the steps it is armed for, the
way `measureCase` already wraps `device.createBuffer` (`src/avbd3d/bench-cases.ts`).

What was run, all on the M4 Max development machine (Apple M4 Max, Metal 3, macOS 26.6.2),
headless through Dawn (the `webgpu` package, Node 25.2.1): the bench's `small`, `paper` and
`deformable` tiers with dispatch counts; the isolation script three times in full and once for its
part 4; five one-off scratch checks outside the repository (§2.1, §2.4, §2.5). Other agents were using the same GPU during part of
the session; §2.6 says which numbers that touched. **No performance claim is made for the M1, the
M1 Pro or the GTX 1080**; §2.7 lists what must be measured there. No browser was run.

Trackers: STE-3332 (G5, native sleeping with island wake), STE-3690 (dispatch reduction),
STE-3670 (performance audit). I had no Linear access; the ticket texts are as quoted in my brief
and in `docs/FEATURE_PARITY_ROADMAP.md:590-597` (G5) and `:308-319` (AD-4, sleeping).

## Conclusion first

- **On this stack an indirect dispatch costs about 8 µs and a direct one about 0.7 µs, and the
  solver's per-colour work is all indirect.** A micro-benchmark (§2.1) measured 7.6–8.2 µs per
  indirect dispatch (whether it launches zero or one workgroup) against 0.70–0.74 µs per direct
  one, in three runs. Dawn validates indirect arguments before each indirect dispatch; with that validation
  switched off in a diagnostic device the cost fell to 2.1 µs (§2.1), so about three quarters of
  it is Dawn's validation, which Chrome also runs. Every primal colour and every dual pass is an
  indirect dispatch (`solve-stage.ts:325-352`).
- **That accounts for the flat deformable bench.** Each cloth case encodes 435 dispatches per step,
  394 of them indirect, and 270–284 launch no workgroup at all (§1.3): a rigid `primal` per colour in
  a scene whose colours hold only particles, and three spare colours. 394 × ~8 µs ≈ 3.1 ms of the
  measured 3.9–4.0 ms step at 2.5k and 10k particles (5.2 ms at 40k). In the rigid bench, indirect overhead is an
  estimated 0.5 ms (110k brick ring, 60 indirect) to 2.9 ms (34k jointed drop, 364 indirect).
- **Isolation (§2.2).** At 1k–10k bodies each extra iteration costs 0.036–0.06 ms, about what its
  5–7 indirect dispatches cost; a step at zero iterations costs 0.2–0.5 ms. At 100k bodies the
  work shows: 0.14–0.16 ms per iteration and 0.73–1.8 ms at zero iterations (the 1.8 ms from a run
  another agent's GPU work overlapped; 0.73–1.17 ms otherwise). Replacing the indirect
  primal dispatches by direct ones over a host upper bound (an outside rewrite of the encoding,
  bit-identical whenever no colour clashes) cut the 2.5k-particle sheet from 4.9–5.1 to 2.4–2.5 ms
  per step in three runs, but over-provisioning made the 40k sheet slower (5.4–5.7 → 8.1–8.8 ms;
  §2.4, where those runs shared the GPU with other work). So the lever is real and needs tight
  bounds, not just "direct".
- **The three-destruction floor is not explained by what I measured.** Its 4.8–6.4 ms at zero
  iterations with about 1,300 bodies (M1 Pro) is ten times this machine's floor at 1k bodies, with
  about 40 dispatches per zero-iteration step. Either a dispatch costs over 100 µs there, or the
  time is outside the solver step (World passes, readbacks, submits per substep, host
  JavaScript, a different collision path). This must be measured there with the counter (§2.7).
- **Sleeping: recommended shape (§4).** Islands by GPU union-find over the constraint list the
  colouring's adjacency is built from, joints and contact manifolds (three dispatches, labels
  independent of thread order; a sleeping island keeps its label); a body sleeps
  when its whole island has been below thresholds for `time`; a sleeping body is fixed to the
  broadphase and colouring, and skips integration, primal, dual and the velocity update; joint warm
  starts stay where they are, and contact warm starts are rebuilt cold on wake in the first version
  and parked and restored later if that jolts (§4.6); a whole island wakes at once. Sleeping is off by
  default, compiled into separate shader variants, so default shaders stay byte-identical.
- **Sleeping only saves time if the dispatches shrink.** With sleeping alone every per-body kernel
  still launches over every slot and exits early: 20 to 45 such passes per step each read the
  lifecycle word of all 200k body records (§4.9). The saving needs an active-body list driving those kernels (§3, option H), and that is
  one more indirect dispatch each, so it pays for big, mostly-resting scenes, not small ones.
- **First three PRs (§7):** S1 island labels as a diagnostic readout (no sleeping, no change to
  the default step); D1 per-colour primal as a direct grid-stride dispatch behind an opt-in flag,
  with the clash guard; D2 no rigid `primal` dispatches in a particle solver that has no dynamic
  rigid body (host only, exact). Each is shippable alone.

## Terms

- **Dispatch:** one `dispatchWorkgroups` (direct: the host gives the workgroup count) or
  `dispatchWorkgroupsIndirect` (indirect: the count is read from a GPU buffer the step wrote) call.
- **Pass:** a compute pass (`beginComputePass` … `end`). The solver encodes one per step (§1.1).
- **Empty dispatch:** an indirect dispatch whose arguments say zero workgroups. It still costs the
  encoding and, on Dawn, the argument validation.
- **Colour, colour cap:** bodies of one colour share no constraint and are solved in parallel in one
  dispatch; colours run one after another. The cap is how many colours the step encodes, the
  colours in use plus spares (`solver.ts:191`, `:2479-2507`).
- **Block:** a rigid body or a particle (DEFORMABLES §2). "Per-body kernel" means one thread per
  block slot.
- **Island:** a connected component of the graph whose nodes are dynamic bodies and whose edges are
  active joints and contacts between two dynamic bodies. Fixed bodies do not join islands.
- **Sleeping:** a body the solver has stopped moving because its island has been at rest; it wakes
  by itself. Distinct from **disabled** (`setEnabled(false)`: out of the world) and from the
  consumer's **settle-to-static** (`setFixed`: never falls again unless the app says so).

## 1. What one step encodes today

### 1.1 The encode path (source)

`GpuSolver3D.step` (`solver.ts:2255-2390`) creates **one command encoder** (`:2301`), clears up to
three buffers (`:2302-2306`), and encodes the whole step into **one compute pass** unless profiling
or `splitPasses` asks for one per phase (`:2311-2320`), then submits once (`:2363`). Inside:

| Stage | Where | Dispatches |
|---|---|---|
| Collision | `collision-stage.ts:285-316` | `beginFrame`, `updateRefs`, `argsPrev`, then either `reuseManifolds` (indirect) or `hashInsert` (indirect), `gridCount`, the grid prefix scan, `gridScatter`, `findPairs`, `findFixedLarge` (when a large dynamic body exists), `argsPairs`, `narrowphase` (indirect); then `argsContacts`, and `prepareSensors` (indirect) with sensors |
| Adjacency | `topology-stage.ts:89-97` | `degreeJoints` (with joints), `degreeContacts` (indirect), adjacency scan, `fillJoints` (with joints), `fillContacts` (indirect), `sortAdjacency` |
| Colouring | `topology-stage.ts:105-118` | `colorCompact`, `colorMark`, R Jones-Plassmann rounds, `colorCount`, histogram scan, `colorStarts`, `colorScatter`, `argsColors` |
| Pre-passes | `solve-stage.ts:192-197`, `:306-322` | `warmStartJoints` (with joints), `prepareWorldAnchors` (with live world anchors), `applyTargets` and `moveTargetAnchors` (with linked targets, `targets.ts:68-77`), `warmStartBodies` |
| Per iteration | `solve-stage.ts:325-353` | one `primal` per colour up to the cap, and with a particle region a `primalParticles` per colour too (all indirect); then one `dual` (indirect) |
| Post | `solve-stage.ts:354-355` | `updateVelocities` |

A prefix scan is `2L − 1` dispatches for `L` levels of 512 elements (`scan.ts:111-123`): 1 up to
512 elements, 3 up to 262,144, 5 beyond.

Counted from that source, a detecting built-in step with `it` iterations encodes

```
dispatches = C + A + K + P + it × (cap × m + 1) + 1
  C = 10 + scan(grid) + [findFixedLarge] + [prepareSensors]     (5 with manifold reuse)
  A = 3 + 2·[joints] + scan(adjacency)
  K = 6 + R + scan(colour histogram)                            (R: 4 to 32 rounds, adaptive)
  P = 1 + [joints] + [live world anchors] + 2·[linked targets]
  m = 1 rigid-only, 2 with a particle region
```

of which `4 + it × (cap × m + 1)` are indirect (`hashInsert`, `narrowphase`, `degreeContacts`,
`fillContacts`, every primal, every dual), plus `prepareSensors` with sensors. The fixed part
(C + A + K + P + 1) is 33–65; everything else scales with `it × cap`.

### 1.2 What the World adds per step

`World.step` (`src/lib/world.ts:2274-2330`) calls `solver.step` once and, when contact events
are watched, runs the contact-event pass in its **own encoder and submit** (two dispatches,
`src/lib/contacts.ts:212-221`; called at `world.ts:2296`). Pushes, moves and lifecycle commands
submit their own small encoders when there is work (`src/lib/push.ts:133-139`,
`src/avbd3d/gpu/body-mover.ts:83-89`, `body-reset.ts:50-54`). Every 10 steps it reads the
counters back (`world.ts:255`, `:2299`), and with `readbackEvery` it reads bodies back. `World.update`
runs up to `maxSubsteps` steps per call, each its own encoder and submit (`world.ts:2248-2271`). So
per step a World submits once (no events) to about four times (events, pushes, moves). I counted
this from source; I did not measure World steps.

### 1.3 Counted (one real step after the bench's timing window)

`pnpm bench3d:gpu small,paper,deformable --dispatches` counts one extra step after each case's
timing window (`bench-cases.ts`, the `dispatches` option of `measureCase`). Counts are structural
(they depend on the colour cap, the rounds R and which passes exist, not on GPU timing); the same
cases counted in two sessions gave the same numbers. "Est. overhead" is indirect × 7.8 µs (§2.1),
an estimate of what the indirect arguments alone cost on this machine. Data:
[`measurements/dispatch-counts-2026-12-03.json`](measurements/dispatch-counts-2026-12-03.json).

| Case | it | Colours (cap) | R | Collision | Adjacency | Colouring | Pre | Primal | Dual | Post | **Total** | Indirect | Empty | Est. overhead | Wall ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Wall smash 2k | 10 | 17 (22) | 16 | 14 | 6 | 25 | 1 | 220 | 10 | 1 | **277** | 234 | 100 | 1.8 ms | 2.43 |
| Chain mail 1.6k | 10 | 5 (8) | 16 | 14 | 8 | 23 | 2 | 80 | 10 | 1 | **138** | 94 | 30 | 0.7 ms | 0.98 |
| Brick ring 9k | 4 | 10 (13) | 32 | 14 | 6 | 41 | 1 | 52 | 4 | 1 | **119** | 60 | 12 | 0.5 ms | 1.46 |
| Brick gables 6.7k | 3 | 7 (13) | 32 | 14 | 6 | 41 | 1 | 39 | 3 | 1 | **105** | 46 | 18 | 0.4 ms | 0.80 |
| Jointed drop 6k | 10 | 19 (24) | 16 | 13 | 8 | 25 | 2 | 240 | 10 | 1 | **299** | 254 | 110 | 2.0 ms | 2.91 |
| Brick ring 110k | 4 | 11 (13) | 32 | 16 | 6 | 41 | 1 | 52 | 4 | 1 | **121** | 60 | 8 | 0.5 ms | 8.69 |
| Jointed drop 34k | 10 | 30 (35) | 16 | 13 | 8 | 25 | 2 | 350 | 10 | 1 | **409** | 364 | 220 | 2.8 ms | 6.14 |
| Hanging sheet 2.5k | 10 | 16 (19) | 12 | 13 | 8 | 21 | 2 | 380 | 10 | 1 | **435** | 394 | 284 | 3.1 ms | 3.86 |
| Hanging sheet 10k | 10 | 16 (19) | 12 | 13 | 8 | 21 | 2 | 380 | 10 | 1 | **435** | 394 | 274 | 3.1 ms | 3.98 |
| Hanging sheet 40k | 10 | 16 (19) | 12 | 13 | 8 | 21 | 2 | 380 | 10 | 1 | **435** | 394 | 274 | 3.1 ms | 5.17 |
| Draped sheet 10k | 10 | 16 (19) | 12 | 13 | 8 | 21 | 2 | 380 | 10 | 1 | **435** | 394 | 270 | 3.1 ms | 3.89 |
| Loaded sheet 10k + 2.6k boxes | 10 | 16 (19) | 12 | 13 | 8 | 21 | 2 | 380 | 10 | 1 | **435** | 394 | 150 | 3.1 ms | 5.40 |
| Flag 1.5k on a jointed pole | 10 | 16 (19) | 12 | 14 | 8 | 21 | 2 | 380 | 10 | 1 | **436** | 394 | 230 | 3.1 ms | 3.97 |

Every step encoded one pass and one command encoder, and three `clearBuffer` commands. Wall time is
the bench's (queue kept busy) from the run in the JSON, with no other GPU work seen during it; an
earlier session gave the same counts and wall times within 4%, except chain mail (1.91 ms then,
0.98 ms now: clock state at 1.6k bodies). The cap is primal dispatches ÷ (iterations × m); R is
the colouring count minus 6 and the histogram scan. A scratch script that prints each pipeline in
order with its workgroup count (not in the repository) confirmed caps and R for four cases and
reproduces the stage totals exactly.

What the listing shows beyond the totals:

- **Empty work is mostly spare colours and the rigid half of particle colours.** In a particle
  solver each colour gets a rigid `primal` and a `primalParticles` dispatch (DEFORMABLES §2.3). A
  cloth case has one fixed rigid body, so all 19 rigid primal dispatches per iteration are empty
  (190 per step), and 3 spare colours make 30 more empty particle dispatches.
- **Colour sizes have a long tail.** Hanging sheet 10k, particle workgroups per colour:
  176, 176, 171, 168, 158, 144, 121, 73, 18, 1, 0, 0, 0, 0, 0, 36, 0, 0, 0. Nine colours carry
  almost everything; colour 15 holding 36 workgroups after five empty colours is what the
  incremental colouring left, and I did not investigate why. Brick ring 110k, rigid workgroups per
  colour: 1193, 1136, 1353, 620, 351, 143, 40, 15, …
- **The colouring runs R full-size rounds every step.** R adapts between 4 and 32
  (`solver.ts:2490-2502`); the brick ring sat at 32 when counted, so its colouring stage is 41
  dispatches of 1,726 workgroups each at 110k.

## 2. Isolating dispatch overhead from work (M4 Max)

Run with `node --experimental-transform-types --no-warnings scripts/dispatch-isolation.ts --json
<file>`. Timing uses the repository's interleaved method (`src/avbd2d/gpu/timing.ts`: warm-up,
batches of steps with the queue drained, median per round, variants interleaved, best round per
variant). Three runs: [`run1`](measurements/dispatch-isolation-2026-12-03-run1.json),
[`run2`](measurements/dispatch-isolation-2026-12-03-run2.json),
[`run3`](measurements/dispatch-isolation-2026-12-03-run3.json), and a fourth with part 4 only,
[`direct`](measurements/dispatch-isolation-2026-12-03-direct.json). Run 1 predates part 4; run 2's
`directPrimal` rows come from the first version of part 4, which checked clashes only at the end
and had no control solver, and are superseded by §2.4.

### 2.1 Micro-benchmark: what one dispatch costs

K dispatches of a trivial kernel (one atomic add) in one submit; the cost of one dispatch is the
slope from K = 1 to K = 1000.

| Kind | Run 1 µs | Run 2 µs | Run 3 µs |
|---|---|---|---|
| Direct, 1 workgroup | 0.73 | 0.70 | 0.74 |
| Indirect, 0 workgroups | 7.55 | 7.81 | 7.84 |
| Indirect, 1 workgroup | 7.57 | 8.17 | 7.93 |
| Direct, its own compute pass each | 3.92 | 2.05 | 2.12 |

Attribution (scratch check, one run, two devices from separate Dawn instances on the same adapter):
default device 0.71 µs direct, 8.07 µs indirect; a device created with Dawn's `skip_validation`
toggle 0.75 µs direct, 2.07 µs indirect. So about 6 µs of each indirect dispatch is Dawn's
validation of the indirect arguments (it checks them against the workgroup limits before the
dispatch). `skip_validation` is a diagnostic only, unavailable to web content and not proposed.
Web browsers built on Dawn (Chrome, Edge) validate the same way; Safari and Firefox implement
WebGPU differently, and I measured neither.

Context from earlier work: the 2D study measured about 12 µs per empty primal pass
(`docs/FINDINGS.md:2560-2565`, Stage 5), which fits this indirect cost; Stage 8d found that putting
all iterations in one workgroup was 2.5–3× slower (`FINDINGS.md:2217-2222`), so dispatches cannot
simply be replaced by in-shader barriers.

### 2.2 Iterations × body count, same work in every variant

Each scene settles for 180 steps at 4 iterations with gravity, then gravity is set to zero, so the
contacts stay put whatever the iteration count, and the four iteration counts are timed
interleaved. "Box columns" are n × n columns of 10 unit boxes (`bench-scenes.ts:30`, the steady
tier's scene); "floating lattice" is the same count of boxes 2 m apart with no floor and no
gravity: no contacts, one colour. Wall ms per step; the fit is least squares over the four points.

| Scene | Bodies | Contacts | Dispatches at 0 / 1 / 5 / 10 it | Run 1: 0 / 1 / 5 / 10 it (fit) | Run 2: 0 / 1 / 5 / 10 it (fit) | Run 3: 0 / 1 / 5 / 10 it (fit) |
|---|---|---|---|---|---|---|
| Box columns 1k | 1,001 | 2,844 | 36 / 43 / 71 / 106 | 0.48 / 0.64 / 1.06 / 1.72 (0.48 + 0.122·it) | 0.29 / 0.35 / 0.55 / 0.80 (0.29 + 0.051·it) | 0.29 / 0.35 / 0.54 / 0.78 (0.30 + 0.048·it) |
| Floating lattice 1k | 1,000 | 0 | 36 / 41 / 61 / 86 | 0.32 / 0.52 / 0.68 / 0.99 (0.39 + 0.060·it) | 0.20 / 0.22 / 0.35 / 0.55 (0.19 + 0.036·it) | 0.20 / 0.22 / 0.35 / 0.56 (0.19 + 0.036·it) |
| Box columns 10k | 10,241 | 29,168 | 38 / 45 / 73 / 108 | 0.38 / 0.46 / 0.68 / 0.96 (0.40 + 0.056·it) | 0.37 / 0.45 / 0.69 / 0.98 (0.38 + 0.060·it) | 0.37 / 0.45 / 0.67 / 0.93 (0.38 + 0.056·it) |
| Floating lattice 10k | 10,240 | 0 | 38 / 43 / 63 / 88 | 0.21 / 0.25 / 0.38 / 0.63 (0.20 + 0.042·it) | 0.21 / 0.25 / 0.36 / 0.58 (0.21 + 0.037·it) | 0.21 / 0.24 / 0.35 / 0.57 (0.20 + 0.035·it) |
| Box columns 100k | 100,001 | 283,756 | 40 / 47 / 75 / 110 | 1.15 / 1.30 / 1.91 / 2.70 (1.14 + 0.155·it) | 1.17 / 1.30 / 1.90 / 2.59 (1.17 + 0.143·it) | 1.10 / 1.23 / 1.83 / 2.48 (1.10 + 0.139·it) |
| Floating lattice 100k | 100,000 | 0 | 40 / 45 / 65 / 90 | 1.78 / 1.41 / 1.58 / 2.17 (1.52 + 0.052·it) | 0.75 / 0.82 / 1.02 / 1.25 (0.76 + 0.049·it) | 0.73 / 0.79 / 0.98 / 1.22 (0.73 + 0.049·it) |

Reading it:

- **Per iteration, at 1k–10k bodies, the cost is the dispatches.** One iteration adds 5 (lattice:
  cap 4 + dual) or 7 (columns: cap 6 + dual) indirect dispatches, 40–55 µs at 7.8 µs each; the
  measured slope is 36–60 µs (run 1's 1k columns, 122 µs, is the outlier; see §2.6). The work of
  solving 10,000 boxes with 29,000 contacts barely registers against it.
- **At 100k bodies work appears:** 139–155 µs per iteration for the columns, of which the
  dispatches are about 55 µs; the contact-free lattice stays near 50 µs per iteration.
- **The zero-iteration floor is small here:** 0.2–0.5 ms at 1k–10k bodies (36–38 dispatches, 5–6
  of them indirect, three clears and one submit), and 0.73–1.8 ms at 100k, where the per-body
  passes (grid, colouring rounds, integration) do real work.
- The run-to-run spread is large at 1k (clock state; the GPU idles between short steps) and in
  run 1's 100k lattice (another agent's GPU tests started near the end of run 1).

### 2.3 Existing flags on the settled columns (4 iterations)

| Bodies | Detect (default) | `reuseManifolds` step option | `splitPasses` (4 passes) | Dispatches with reuse |
|---|---|---|---|---|
| 1k | 0.81 / 0.49 / 0.48 ms | 0.78 / 0.35 / 0.35 ms | 1.14 / 0.49 / 0.48 ms | 56 (64 detecting) |
| 10k | 0.60 / 0.60 / 0.59 | 0.42 / 0.38 / 0.37 | 0.61 / 0.59 / 0.58 | 58 (66) |
| 100k | 2.46 / 1.68 / 1.64 | 1.24 / 0.93 / 0.91 | 2.39 / 1.69 / 1.61 | 58 (68) |

(Runs 1 / 2 / 3.) Skipping the broadphase and narrowphase (manifold reuse, `GpuStepOptions`,
`solver.ts:47-53`) roughly halves a resting 100k step: collision is about half of what a resting
scene costs at 4 iterations, which is the part sleeping must remove for pairs of sleeping bodies.
One pass per phase instead of one per step made no consistent difference (run 1's 1k row aside).

### 2.4 Direct instead of indirect primal dispatches

The `primal` and `primalParticles` kernels read their colour's size from the colour starts and
leave out threads past it (`wgsl-solve.ts:510-543`, the `live` guard at `:517`;
`wgsl-particles.ts:205-219`), so a direct dispatch of at least as many workgroups as the indirect
arguments ask for should do the same work. Part 4 of the script tests that from outside the solver:
two solvers built from the same scene step together, one with each `primal`/`primalParticles`
dispatch rewritten as a direct dispatch over the largest count any colour could need
(`max(min(n, 4095)·8, min(n, 32767)·4, 2n) / 64` workgroups for n blocks, from `lanesFor`,
`layout.ts:455-461`); a third solver, encoded as the first, is the control. Fixed capacities and no
`adapt`, as determinism requires (`FINDINGS.md:1817-1843`, Stage 8o).

First finding: **over-provisioning is wrong while a colour clashes.** A clashing colour (bodies the
colouring left pending) is solved serially by one workgroup that loops over chunks with storage
barriers (`wgsl-solve.ts:464-487`); its arguments say one workgroup (`solver.ts:988`). Extra
workgroups each run the serial loop and race. The first steps of a new scene always clash (wall
smash: 176 pending bodies at step 1, colour 23 flagged), so the rewrite diverged from step 1. A
zero-workgroup indirect dispatch inserted after each primal (timing changes, semantics do not) left
results bit-identical, which is how I separated the two causes. The script therefore runs the
lead-in encoded alike and rewrites only the next 60 steps, checking for clashes every step.

With that, the rewritten solver stayed bit-identical to the control in all six cases (60 steps,
no clashing step). Timing, interleaved (cap fixed at 24 by the capacity option, so more spare
colours than the bench's adaptive cap; only `primal`/`primalParticles` rewritten, not `dual`):

| Case | Blocks | Workgroups per direct dispatch | Scratch run ¹: indirect → direct ms | Run 3 ² | Direct-only run ³ |
|---|---|---|---|---|---|
| Hanging sheet 2.5k | 2,501 | 313 | 4.88 → 2.51 | 4.91 → 2.42 | 5.10 → 2.40 |
| Hanging sheet 10k | 10,001 | 626 | 4.94 → 3.51 | 5.27 → 3.61 | 4.86 → 3.28 |
| Hanging sheet 40k | 40,001 | 2,048 | 5.71 → 8.79 | 5.58 → 8.21 | 5.37 → 8.08 |
| Wall smash 2k | 2,002 | 251 | 2.65 → 2.36 | 2.56 → 2.19 | 2.62 → 2.23 |
| Brick ring 9k | 9,132 | 571 | 1.69 → 1.79 | 1.62 → 1.71 | 1.61 → 1.75 |
| Jointed drop 6k | 6,025 | 512 | 2.83 → 2.93 | 2.87 → 2.76 | (6.05 → 3.09) |

In every run and case the rewritten solver stayed bit-identical to the control. ¹ The first run of
the final script (`--direct-only`, not saved); another agent's GPU experiment ran throughout.
² [`run3`](measurements/dispatch-isolation-2026-12-03-run3.json), part 4; another agent's GPU test
overlapped. ³ [`direct`](measurements/dispatch-isolation-2026-12-03-direct.json); another agent's
GPU test started during the last case, whose indirect time (6.05 ms, twice the other runs) is
contaminated and is shown in brackets only.

Reading it: removing the per-dispatch validation saves about as much as §2.1 predicts when the
direct dispatch is small; when the upper bound is many times the real colour (the 40k sheet's
colours are about 176 workgroups, the bound 2,048, over 48 dispatches per iteration), launching the
empty workgroups costs more than validation saved. A production version therefore needs bounds
close to the real colour sizes (§3, option B).

### 2.5 The colour-size listing and the clash check

Five scratch scripts, not in the repository: the per-pipeline listing of §1.3; the
`skip_validation` attribution of §2.1; the over-provisioning and zero-dispatch padding comparison
of §2.4; a check that every colour's arguments equal `groupsFor(count × lanes)` (wall smash after
step 5); and the step-1 clash diagnosis of §2.4 (counters: clashes 176, clashing-colour mask
`1 << 23`, after step 1 of the wall smash). They only read buffers or rewrite encoding from
outside, as part 4 does.

### 2.6 Machine state and variance

Other agents ran GPU work (scaling scripts and the GPU test suite) during this session. Before runs
1 and 2 I checked by hand that no other GPU process was running; before the later runs a wrapper
waited for 30 s without one and logged any that started during the run. Run 1: quiet at start; another agent's GPU test suite started near its end (the
100k lattice and possibly the 100k columns rows). Run 2: no other GPU process at its start or end (not
logged in between). Run 3: quiet at start; another agent's GPU test ran
from about 30 s into the 65 s run to its end, so the larger scenes, the flags at 100k and part 4
overlapped it; its numbers agree with run 2 within 6% where they overlap. The bench run behind
§1.3's wall column saw no other GPU work. The direct-primal runs are described under §2.4's table.
Dispatch counts are unaffected by load. Short steps on this machine swing with clock state
(`FINDINGS.md:2549-2553`), which is why 1k-body numbers differ by up to 2× between runs while
10k-body numbers agree within 10%.

### 2.7 What must be measured on the target hardware

None of this is a claim for the M1, M1 Pro or GTX 1080. To know what dispatch reduction is worth
there, measure, in the browsers that matter (Chrome on both; Safari on the M1):

1. The micro-benchmark of §2.1 (direct, indirect with 0 and 1 workgroup, pass per dispatch). It is
   self-contained and could become a `bench3d.html` row.
2. The same bench cases with dispatch counts, and per-phase timestamps.
3. In three-destruction on the M1 Pro: the counter around one `World.step` (how many encoders,
   submits and dispatches a step really issues there, with its events, readbacks and substeps), the
   solver's per-phase profile at 0 and at its iteration count, and the host JavaScript time per
   step. That is what decides whether its 4.8–6.4 ms zero-iteration floor is dispatch count, World
   overhead, collision path, or the browser.

## 3. Dispatch reduction options

"Default text" means the default modules' WGSL and the default step's encoding; the rule is that
they stay byte-identical (`AGENTS.md`; SOLVER_SPLIT's step trace digests). Every option below that
changes either is opt-in first.

| # | Option | What changes | Effect on the counts (§1.3) | Convergence risk | Default text | Measure |
|---|---|---|---|---|---|---|
| A | Skip the empty rigid `primal` of particle colours | (1) A particle solver with no enabled dynamic rigid body (known exactly on the host: `bodies[i].dynamic` and the lifecycle, as `solver.ts:2283` already counts) encodes no rigid `primal` at all. (2) Later, in mixed scenes, skip a colour's rigid primal when readbacks say it had none, which needs a guard for a colour that gains a rigid body between readbacks | Cloth: −190 indirect per step (380 → 190 primal), about 1.5 ms here | None for (1): every skipped dispatch is provably empty. (2) can miss a body without its guard | Encoding changes for particle solvers only; rigid-only unchanged | Bench deformable tier; seeded parity of particle scenes |
| B | Direct grid-stride primal | Each colour's primal is a direct dispatch of W workgroups; threads loop over the colour in strides of W×64/lanes; W per colour from the last readback × 1.25, at least 1; a clashing colour runs only in workgroup 0 | Removes ~6 µs validation per primal on Dawn: cloth −380 × 6 µs ≈ 2.3 ms; jointed drop 34k ≈ 2.1 ms | None if the loop covers the colour; the clash guard must be right | New shader variant (`primal` text changes), opt-in | §2.4 with the real kernel; M1 and GTX 1080 in Chrome; the 40k sheet must not regress |
| C | Fewer colours: structured colouring | For a regular lattice (cloth), a host colouring by `(i mod 3, j mod 3)` needs 9 colours for the 12-neighbour stencil (structural, shear, bend at distance 2) where Jones-Plassmann reached 16 | Cloth: 19 cap → 9–12: −140 to −200 indirect | Gauss-Seidel order changes; convergence per iteration may differ (usually fine) | Uses `fixedColors` (`solver.ts:640`, `:2273-2277`); default unchanged. Not checked to work with a particle region | Same cases, iteration-matched quality (sag, stretch) and time |
| D | Fewer colours: smaller spare, faster shrink | `COLOR_SPARE` 3 → 1 (`solver.ts:191`) | −2 dispatches per iteration per primal kind | A colour gained between readbacks lands in the clashing colour (serial, slower), not wrong | Host constant; default changes, so opt-in | Clash frequency in falling piles |
| E | Several small colours per dispatch | The existing serial tail (`fuseSparseColors`, `solver.ts:654`; `primalSparse`, `wgsl-solve.ts:491-509`) solves colours ≥ 16 in one workgroup | Only scenes with > 16 colours and a small tail; today only for ≤ 128–1024 active bodies (`solver.ts:2279-2292`) | Serial within one workgroup: slow for big colours (Stage 8d) | Off by default already | Tail threshold by colour size rather than colour index |
| F | Merge `dual` into the last colour's primal | No: the dual must see every colour's final pose | — | Would break the method | — | Not proposed |
| G | Fuse small fixed passes | `argsPrev` into `beginFrame`; `argsPairs`/`argsContacts` into the last workgroup of the kernel before (atomic "last block"); `colorStarts` into the scan | −3 to −5 direct dispatches (~3 µs here) | None | Text changes | Not worth it on this machine; revisit only if the M1 shows a large direct cost |
| H | Active-set compaction | A per-step list of awake dynamic blocks; per-body kernels dispatched indirectly over it | Shrinks workgroups, not dispatch count (adds 1–2 indirect to build the list, and turns ~10 direct per-body dispatches indirect: about +70 µs on Dawn) | None | New variant, used only with sleeping | 200k resting field: time with 1%, 10%, 100% awake |
| I | Fewer collision passes | Collision is already 13–16 dispatches, 2–3 indirect; manifold reuse (5 dispatches) exists as a step option for substeps | Small | — | — | Not a lever for counts; collision's cost is work (§2.3), which sleeping removes |
| J | One encoder and submit per step | Already true for the solver step (`solver.ts:2301`, `:2363`). The World adds a contact-event submit and command submits per step, and each substep submits separately | −1 to −3 submits per step; batching substeps of one `update` into one encoder needs per-step parameters at dynamic offsets (today `writeParams` rewrites one uniform per step) | None | World encoding changes; opt-in | Submit cost on the M1 in Chrome (here ~20–40 µs per submit, §2.1 K=1 rows) |
| K | Fewer colouring rounds | R adapts 4–32; it doubles on any clash (`solver.ts:2491`) and shrinks by 4 after three quiet reads | Up to −28 direct full-size dispatches (brick ring at 32) | Fewer rounds leave more bodies pending (serial colour) | Host policy; opt-in | Rounds over time in the brick ring; whether it sticks at 32 |

Recommendation: **B and A first** (they attack the measured 6–8 µs per indirect dispatch, and A is
host-only), then C for cloth as an opt-in colouring for structured meshes. H only with sleeping.
None of these can be claimed for the M1 or GTX 1080 until §2.7 is measured: if indirect
validation is cheaper there, B is worth less, and if direct dispatches cost more, G and K matter
more.

## 4. Sleeping

### 4.1 Three contracts that stay distinct

The roadmap's AD-4 (`FEATURE_PARITY_ROADMAP.md:308-319`) already separates them, and this design
keeps that: `setEnabled(false)` takes a body out of the world (no collision, no queries,
`docs/BODY_LIFECYCLE.md:22-30`; resuming clears joint warm starts); the consumer's settle-to-static
(`setFixed`) never wakes by itself; native sleeping keeps the body colliding and wakes it
automatically, and keeps its warm-start state. `capabilities.nativeSleeping` is `false` today
(`src/lib/capabilities.ts:19`, `:48`).

### 4.2 Islands on the GPU

The constraints the colouring's adjacency is built from are the island graph's edges: the joints
(endpoints in the joint info) and this step's contact manifolds (endpoints in `ids`). The adjacency
adds a constraint to an endpoint's list only if that endpoint is dynamic and enabled
(`fillEndpoints`, `wgsl-topology.ts:89-97`; `dynamicBody`, `layout.ts:437-439`), so fixed bodies
(the ground) connect nothing, which is the island rule. The island passes iterate the constraints
directly, not the per-body adjacency, because a sleeping body leaves the adjacency (§4.4) but must
still be reachable through its joints and its contacts with awake bodies.

| Option | Passes per step | Rounds to converge | Deterministic labels | Cost |
|---|---|---|---|---|
| (a) Label propagation (min label over neighbours, repeated) | 1 per round | Island diameter: a 40-course wall ≈ 40, a 1,000-link rope ≈ 1,000 | Yes | Unbounded rounds; a round budget leaves long islands unconverged (awake, safe but costly) |
| (b) Label propagation folded into the colouring rounds | 0 extra | R rounds (4–32) | Yes | Changes the colouring kernels' text; long islands unconverged |
| (c) **Union-find with atomic hooks and path compression (ECL-CC style: init, hook over edges, flatten)** | 3 | Fixed (hooks retry with atomic compare-and-swap) | **Yes, if a root is always hooked under the smaller index**: the final label is then the smallest body index in the island, whatever the thread order | One pass over edges (atomics), two over bodies |
| (d) CPU islands from a readback | 0 GPU | — | Yes | A readback per decision and a frame or more of latency (AD-4 rejects it) |

**Recommend (c).** Its cost is about that of the adjacency's degree and fill passes, which take
under 0.3 ms at 110k bodies here (`adjacency` 0.26 ms in the 110k ring's GPU profile, from the
bench run of §1.3), and it has no diameter limit, so a jointed chain or a tall wall is one island in
one step. It needs a label buffer (one `u32` per block slot) and an island-flag buffer (one `u32`
per slot, indexed by root). Those cannot go into the topology or solve layouts, which are full at 8
storage buffers (DEFORMABLES §1.3); the island passes get their own small layout (bodies, joint
info, manifolds, labels, flags: 5 storage buffers), compiled only when sleeping is on.

Labels of awake bodies are recomputed every step (islands split when a contact ends). **A sleeping
body keeps the label its island had when it fell asleep**: the union-find initialises and hooks
awake bodies only, because the contacts inside a sleeping island are no longer generated (§4.4).
Waking then works through that frozen label (§4.5). An optimisation for later: skip the union-find
on steps where no constraint appeared or disappeared, which the collision stage could flag.

**Corrections from building S1 (2026-12-03, source at the S1 branch, based on `main` `a1a6557`):**

- *Bindings.* The island passes need the joint records as well as the joint info (an active joint
  is told by its stiffness words, `jointActive` in `layout.ts` `TOPOLOGY_ACCESSORS_3D`) and the
  counters (the manifold count), so S1's layout is the uniform plus 6 storage buffers (bodies,
  joints, joint info, manifolds, counters, labels), not 5; S3's island flags make 7, still within 8.
- *Path compression must be monotone.* With plain stores, a thread halving its path can write an
  older ancestor over the root another thread's flatten has just stored: measured, a 1,000-link
  chain left a dozen slots labelled one or two links short of the root in each of three runs
  (every slot had a single root, so the island count was right and the labels were not). Every
  value a non-root slot ever holds is an ancestor, and ancestors' slots decrease towards the root,
  so S1 writes compressions with `atomicMin`; the root is then the minimum and the flatten is exact.
- *The hook pass is indirect over `IA_CONSTRAINTS`* (joints then manifolds, the arguments the dual
  uses, written by `argsContacts`), so "three dispatches" holds: two direct over the block slots,
  one indirect.

### 4.3 Sleep criteria

Per body, a still-time counter: reset to 0 when `|v| > linear` or `|ω| > angular`, else advanced by
`dt` (velocities from `updateVelocities`, `wgsl-solve.ts:786-797`). An island sleeps when every
member's still-time is at least `time`: one pass sets the island flag "keep awake" (an atomic OR at
the root) for any member below `time`, a second sets `sleeping` on members of islands without the
flag. The thresholds are per World (`sleep: { linear, angular, time }`), with a per-body opt-out
(`allowSleep: false` sets the body's still-time to 0 every step, so its island never sleeps).

Velocity, not displacement: the solver already stamps bodies that moved more than 2 mm or 2 mrad
since their reference (`updateRefs`, `wgsl-collision.ts:34-48`; tolerances `layout.ts:242-243`) for
contact reuse, but Stage 8k found 30–70% of bricks in creeping stacks exceed that at any moment
(`FINDINGS.md:1980-2008`), so a sleep test on it would rarely pass. Starting thresholds to try:
`linear` 0.05 m/s, `angular` 0.05 rad/s, `time` 0.5 s; they are placeholders until the 1k and 10k
piles (§6) say how low the creep of AVBD at 4–10 iterations goes. A creeping wall that sleeps also
stops creeping, which helps the "no drift over 60 s" criterion.

### 4.4 What a sleeping body skips and what still runs

A sleeping body is treated as **fixed** by collision and colouring, and is **frozen** (pose and
velocity unchanged) in the solve.

| Pass | Sleeping body | Mechanism |
|---|---|---|
| `findPairs` | Does not search (pairs of two sleeping bodies, and of a sleeping and a fixed body, are not generated); awake bodies still find it | Today only dynamic enabled bodies search (`wgsl-collision.ts:253`) and own pairs with fixed bodies (`:259`); a sleep variant of the predicate makes sleeping bodies look fixed there. **Moving fixed bodies (kinematic, target-driven, just teleported) must search too in that variant, pairing with sleeping bodies only**: otherwise nobody searches between a moving platform and a sleeping body, and the platform passes through it without waking it |
| Grid build (`gridCount`, scan, `gridScatter`) | Still inserted, so awake bodies find it | Unchanged; this is the O(all bodies) part that remains (§4.9) |
| Narrowphase | Only awake–sleeping pairs (the awake body searched) | Follows from `findPairs` |
| Adjacency, colouring | Not in any list or colour (`NO_COLOR`) | Sleep variant of `dynamicBody` |
| `warmStartBodies` | Skipped: no integration, `initialPos` stays equal to `pos` | Sleep variant of the integrate kernel |
| `primal` | Not dispatched for it (no colour) | Follows from colouring |
| `dual` | Rows with both endpoints sleeping or fixed are skipped | **Required**: a frozen pose keeps a constant constraint error, and the dual would grow λ and the penalty every step (`wgsl-solve.ts:760-775`); after minutes asleep the woken contact would start with a huge force |
| `warmStartJoints` | Joints with both endpoints sleeping or fixed are skipped | Same reason; must not clear the warm start (unlike disable, `wgsl-solve.ts:349-360`) |
| `updateVelocities` | Velocity written as zero | Already zero if the pose did not change (`:791-792`); the variant also skips the write |
| Island passes | Still run (it is how a sleeping body joins an awake island) | §4.2 |

The sleeping flag must be readable wherever bodies are bound (dual, warm starts, broadphase,
colouring), which argues for a lifecycle bit in the body record rather than a new buffer: bit 8
(value 8) in `initialPos.w`, next to `BODY_DIRTY`, `BODY_DISABLED`, `BODY_COLD` (`layout.ts:17-19`).
Today `lifecycleBits` accepts values up to 7 only (`layout.ts:22-26`) and the lifecycle ABI is
version 1 (`:20`); the sleep variants accept up to 15. Default modules keep accepting 0–7, so their
text is unchanged. `three-avbd/advanced` users who read `initialPos.w` see a new value only in a
World created with `sleep`; the lifecycle ABI becomes version 2 for those Worlds (a migration line).

### 4.5 Wake rules

| Event | Rule | How |
|---|---|---|
| Mechanism for every rule below | A sleeping island wakes as a whole when any member is woken | One pass over constraints sets `wake[frozenLabel]` for each sleeping endpoint whose other endpoint is awake (or moving fixed); one pass over bodies clears `sleeping` on members whose frozen label is flagged. The woken bodies are solved from the next step; in the step that found the contact they were held as fixed, as in other engines' one-step wake latency |
| Contact with an awake body | Wake the touched body's island | Awake–sleeping pairs are found (§4.4) |
| Contact with a moving fixed body (kinematic, target-driven, moved by `moveTo`) | Wake the touched body's island | Moving fixed bodies search against sleeping ones in the sleep variant (§4.4); a fixed body with non-zero velocity is known on the GPU (`wgsl-solve.ts:442-446`) |
| Joint partner awake | Wake the sleeping partner's island | Joints exist whatever collision found, so a joint with one awake and one sleeping endpoint is seen by the same constraint pass |
| User writes (`set`, `reset`, impulse, force, torque, `moveTo`, `setFixed(false)`, mass or shape change) | Wake the body's island | The host queues a "wake" lifecycle command for the body; the GPU flags its frozen label |
| Removal of support (a body removed or disabled, a joint removed or broken) | Wake the islands it belonged to or touched | A sleeping body removed or disabled: the command flags its frozen label first, so its whole island wakes. An awake support under a sleeping body was in contact with it, which already woke that island (§4.4 keeps awake–sleeping contacts). A removed joint flags both endpoints' labels. "Within 2 steps" (G5) is met: the step after the command |
| Particles attached to a body | Particles are blocks; they sleep and wake with their island (an attachment is a joint) | Automatic; but cloth flutter keeps velocities above thresholds, so cloth rarely sleeps unless `linear` is raised |
| Gravity or World parameters changed | Wake everything | Host flag |

### 4.6 Warm-start state across sleep

λ and penalties of **joints** stay in the joint buffer, untouched while asleep (§4.4). **Contacts**
are the problem: manifolds live in two ping-pong buffers rebuilt every step from the pairs found
this step, and a pair of two sleeping bodies is not found (§4.4), so its manifold, λ and penalties
vanish on the next step.

| Option | What | Cost while asleep | Wake quality |
|---|---|---|---|
| (a) Drop and re-detect cold on wake | Nothing kept | Zero | A woken stack starts its contacts from the cold penalty (`m/dt²`, Stage 8n, `FINDINGS.md:1845`) and λ = 0; a tall stack may sag or pop for a few steps |
| (b) Carry every sleeping pair forward each step | Copy sleeping manifolds from the previous buffer into the current one | O(sleeping manifolds) bandwidth every step: a 200k city ≈ 400k–800k manifolds and their points copied per step, the cost sleeping should remove. Stage 8k tried carrying still pairs and reverted it (`FINDINGS.md:1980-2008`) | Exact |
| (c) **Park on sleep, restore on wake** | When an island falls asleep, append its manifolds (with points, λ, penalties) to a parked store keyed by pair; on wake, `hashInsert` also inserts the parked records of waking islands so the narrowphase finds their warm starts as if from last step | Zero per step; a copy at each sleep and wake | Exact for pairs that still touch; parked records of pairs that no longer touch are dropped at wake |

**Recommend (c), after measuring (a).** (a) is the first PR's behaviour (it costs nothing to build)
and the measurement of its wake jolt (§6 case 2) decides whether (c) is needed before release.

### 4.7 Contact events must not repeat

The contact-event pass compares this step's touching pairs with last step's set
(`src/lib/contacts.ts:3`, `touching` at `:86`; dispatched at `:212-221`). When an island sleeps, its
sleeping–sleeping pairs disappear from the manifold list (§4.4), so without care the pass reports
"ended" for every one, and "began" again at wake. Rule: a pair is still touching while both
endpoints are asleep. The sleep variant of the event pass carries set entries whose two bodies are
sleeping into the new set unchanged (the set is keyed by pair, so this is a copy of the matching
slots), and no begin/end is emitted for them. At wake, a pair that the narrowphase finds again is
already in the set (no "began"); one that no longer touches ends then, once. Sensor events follow
the same rule. A sensor contact is not a constraint, so it is not an island edge: a sleeping body
overlapping a sensor stays reported inside, and a body entering a sensor does not wake anything.

### 4.8 Interactions

| Feature | Interaction | Proposal |
|---|---|---|
| Body pooling and fixed storage (`capabilities.ts:48`; `fixedColors` path `solver.ts:2273-2277`) | Fixed storage uploads colours from the host; sleeping changes which bodies are coloured | Refuse `sleep` with fixed storage in the first release; a pooled body acquired from the pool starts awake |
| SDF backend (`collision-stage.ts:291-297`) | The backend replaces the built-in broadphase and narrowphase, which §4.4 relies on | Refuse `sleep` with the SDF backend in the first release |
| Particles | Blocks like bodies; the particle region's per-colour split is unaffected (sleeping blocks get no colour) | Allowed; flag in docs that cloth rarely sleeps at default thresholds |
| Kinematic targets (`targets.ts:68-77`) | A driven fixed body, or a pinned particle (`LINK_PARTICLE`, added on `main` after `46a00a8`), moves every step | Counts as awake for wake (§4.5) and searches against sleeping bodies (§4.4); targets themselves never sleep |
| World anchors (`solver.ts:2260-2264`) | A world anchor joint's body is in no island with the world | It sleeps like any body; the anchor row is skipped while it sleeps |
| Sensors (native) | Not constraints | A sleeping body overlapping a sensor stays reported inside (§4.7) |
| Contact reuse and `startAtRest` (`layout.ts:237`) | Both assume a step's start pose; a woken body's start pose is its frozen pose | Compatible; nothing to do |
| Breakable joints | A sleeping joint's load does not change while asleep, so it cannot break then | Nothing to do; a joint broken while awake wakes both endpoints' islands (§4.5) |
| `readbackEvery`, raycasts | Read poses from the body buffer | Unchanged: sleeping poses are valid |
| Determinism (`docs/WORLD_DETERMINISM.md`) | Sleep decisions depend only on GPU state; union-find labels are order-independent (§4.2) | Scope kept for fixed-capacity runs; to be tested (§6) |

### 4.9 The saving needs compaction

With §4.4 alone, a resting 200k field skips primal, dual and narrowphase work, but these passes
still launch one thread per block slot every step and exit early for sleeping bodies:
`updateRefs`, `gridCount`, `gridScatter`, `findPairs`, `findFixedLarge`, `sortAdjacency`,
`colorCompact`, `colorMark`, R colouring rounds, `colorCount`, `colorScatter`, `warmStartBodies`,
`updateVelocities` and the island passes: 20–45 passes over all slots, each reading at least the
lifecycle word of every body record (at least a 64-byte line of a 160-byte record). At 200k
bodies that is about 13 MB per pass, 0.25–0.6 GB per step: roughly 0.5–1 ms at this machine's
memory bandwidth, and five times that on a GPU with a fifth of it (arithmetic, not measured).
Option H of §3 is the remedy:

1. After the island passes, compact awake blocks into an active list (a prefix scan over a flag
   per slot, or an atomic append: the scan keeps index order, which the colour buckets and
   determinism rely on, `wgsl-topology.ts:332-339`).
2. Drive `updateRefs`, `findPairs`, the colouring kernels, `warmStartBodies` and `updateVelocities`
   over the list with indirect dispatches. This makes about ten direct dispatches indirect, about
   +70 µs per step on Dawn here, so it is worth it only above some sleeping fraction and size;
   the World switches to it when the last readback says more than half the blocks sleep (a
   measured threshold).
3. Keep the grid build over all slots in the first version (sleeping bodies must be in the grid);
   a later step can keep sleeping bodies in a separate grid rebuilt only when sleep changes.
4. The colour buckets then hold only awake bodies, so the primal and dual shrink automatically.

**No speedup is claimed until (1)–(2) are built and measured**, as AD-4 already says.

**Deferred (2026-12-04, lead decision).** Measured on the M4 Max (S6, `FINDINGS.md` 2026-12-04 "Where a
mostly-asleep step's time goes"), the per-slot passes cost about 0.26 ms of GPU time a step at 100,000
bodies and under 0.03 ms at 10,000, while a mostly-asleep step is bound by its dispatch count. Compaction
is worth building at 100,000 bodies and more; below that, the direct encodings (S6 direct, §7 note
below) are the saving. Revisit with a measured threshold on the target hardware.

## 5. Public API (additive)

```ts
const world = await World.create({ ...options, sleep: { linear: 0.05, angular: 0.05, time: 0.5 } }); // off when absent
world.capabilities.nativeSleeping;   // boolean (today the literal false: a type migration line)
body.sleeping;                       // last read state (from readback), never a guess
body.allowSleep = false;             // per-body opt-out; default true
body.wake();                         // queued like other commands; wakes the body's island next step
world.awake;                         // three-destruction's "which bodies are awake" output (below)
world.onSleep((bodies) => {}); world.onWake((bodies) => {});   // optional, at readback
```

- `sleep` absent: the World compiles and encodes exactly what it does today; every new variant is
  compiled only when present. `nativeSleeping` is `true` only with the standard backend, built-in
  shaders, no fixed storage (§4.8).
- **What three-destruction asked for:** native sleeping, and a cheap "which bodies are awake"
  output. Proposal: the GPU writes the active list of §4.9 (or, before compaction exists, a bitset
  of one bit per slot); `world.awake` returns the last read as a `Uint32Array` of awake body
  indices (or a bitset view), read with the counters every 10 steps (`world.ts:255`) or on
  `readAwake()`. A bitset for 200k bodies is 25 KB per read. Per-body `sleeping` is answered from
  it. The consumer's own settle-to-static pattern (`setFixed`, roadmap row 123) can then use
  native sleeping instead.
- Docs that change with it: `docs/API.md` (World options, Body fields, capabilities table),
  `docs/BODY_LIFECYCLE.md` (the three contracts and the event table), `docs/COMPARISON.md:42`.

## 6. CPU reference and validation

### 6.1 CPU reference (opt-in only)

`src/avbd3d/ref/` stays a faithful port; sleeping goes behind an opt-in parameter like `vbd` and
`stiffnessRescale`: `solver.sleep = { linear, angular, time }` (default `null`). With it, the
reference computes islands on the CPU (union-find over joints and contacts between dynamic bodies,
the same rule as §4.2), applies the same still-time rule and the same skips (§4.4), and keeps
contact warm starts of sleeping pairs by option (a) or (c). Default parameters reproduce the
fixtures unchanged (`tests/fixtures/oracle2d` is 2D; the 3D reference's bit-identity scenes are
unaffected because `sleep` is `null`). The GPU is validated against it with single-step diffs of
the sleep flags and island labels on seeded scenes (labels are deterministic, so they compare
exactly).

### 6.2 Acceptance cases (bounds provisional until first measured; M4 Max)

| # | Case | Pass |
|---|---|---|
| 1 | 1k and 10k random box piles (`boxPile`, `bench-scenes.ts:44`) at 4 iterations, default thresholds | All asleep by a stated time (to be set from the first run, e.g. 6 s and 10 s); no body asleep while its island has a body above thresholds |
| 2 | Removing a support: a 10-box column on a removable box; remove it | Every box above awake within 2 steps; wake jolt (max displacement in 10 steps vs a never-slept control) under a stated bound, separately for warm-start options (a) and (c) |
| 3 | A jointed chain (`hangingRope`, `bench-scenes.ts:230`) and the chain mail | Sleeps as one island (all members' flags change on the same step), wakes as one when its end is pulled |
| 4 | A sleeping pile over 60 s | Every pose bit-identical while asleep (zero drift by construction), and after waking no body moved more than 1 mm in the first step |
| 5 | Contact events | No "ended"/"began" emitted when an island sleeps or wakes without separating; a pair separating at wake ends once |
| 6 | Determinism | Two fixed-capacity runs of case 1 bit-identical, including sleep flags and labels |
| 7 | Defaults | With `sleep` absent: trace digests and fake-device fingerprints unchanged; `pnpm check` totals unchanged |
| 8 | Refusals | `sleep` with fixed storage or the SDF backend throws at `World.create` |

### 6.3 Bench rows

A `sleeping` bench tier (not a default, like `deformable`): (a) a 200k resting field of blocks in
building-sized stacks (the city stand-in), settled then timed with everything asleep; (b) the same
with a sphere rolling through one building (a wake front), timed while awake count rises and falls;
(c) the 1k and 10k piles from settle to all-asleep. Each row reports awake count, dispatches
(§1.3 counter) and wall time, and is reported only after the quality cases above pass (G5:
"Step cost is reported only after quality passes").

## 7. Migration as small PRs

Each runs `pnpm check`. Rows that change any default encoding are not proposed; rows that add a
variant check that a World without the option compiles and encodes exactly what `main` does
(trace digests, `tests-gpu/step-allocations.gpu.test.ts`, and fake-device fingerprints of the
recorded command log as in `tests/particle-collision.test.ts` and `tests/world-particles.test.ts`).

| PR | What | Depends on | Gate |
|---|---|---|---|
| **S1** | Island labels as a diagnostic readout: the union-find passes (§4.2) in their own layout, compiled and encoded only when `islands: true` is passed to the solver; `readIslands()`; no sleeping | — | Labels equal the CPU union-find on seeded scenes; order-independence (two runs, different body orders, same partition); default fingerprints unchanged |
| **D1** | Direct grid-stride primal (§3 B) behind `GpuSolverOptions.directPrimal`, W per colour from the readback, the clash guard | — | Bit-identical to the indirect primal over the bench cases after their lead-in (§2.4 method); clashing-colour tests (`tests-gpu/pending-colors.gpu.test.ts`, `sparse-colors.gpu.test.ts`); bench small/paper/deformable interleaved with and without |
| **D2** | Particle solvers with no enabled dynamic rigid body encode no rigid `primal` (§3 A, part 1; host-known exactly, no readback) | — | Particle tests and seeded parity bit-identical; rigid-only fingerprints unchanged; deformable bench |
| S2 | CPU reference sleeping (opt-in), cases 1–4 on the CPU | S1 (labels' rule) | CPU tests; fixtures unchanged |
| S2b | CPU reference: warm wake (§4.6 c, pulled forward from S5) and a sleep rule that settles large piles, opt-in, `defaultSleep()` | S2 | CPU tests; fixtures unchanged; wake bounds and the 1,000-box pile measured |
| S3 | GPU sleeping, correctness first (§4.4, warm start option (a)), `World.create({ sleep })`, `body.sleeping`, `wake`, `allowSleep`, `capabilities.nativeSleeping`, refusals | S1, S2 | §6.2 cases 1–8 on the GPU; no speedup claimed |
| S4 | Contact and sensor events across sleep (§4.7) | S3 | Case 5 |
| S5 | Parked warm starts (§4.6 c), if case 2 shows a jolt | S3 | Case 2 bound met |
| S6 | Active-list compaction (§4.9) and `world.awake` | S3 | Bench tier `sleeping`; bit-identical poses with and without compaction |
| D3 | Structured colouring for lattices (§3 C), opt-in | — | Cloth quality matched per iteration; bench |
| M1 | Target-hardware measurements (§2.7) in the browser bench page | the micro-benchmark | Numbers from the M1, M1 Pro and GTX 1080; decides D1's default |

**S1 progress (2026-12-03, branch `ste-3332-s1-island-labels` from `main` `a1a6557`; M4 Max,
Dawn in Node 25.2.1, other agents' GPU tests running on the same GPU during the timings):**
built as specified: `GpuSolverOptions.islands`, `GpuSolver3D.readIslands()` (labels, island count,
hook retries), the passes in `src/avbd3d/gpu/islands.ts` encoded after `updateVelocities` in the
step's pass, and the CPU union-find in `src/avbd3d/ref/islands.ts` (not called by the reference
solver, so its default behaviour is unchanged). Measured:

- *Agreement.* GPU partitions equal the CPU union-find over the edges read back from the GPU in
  every case of `tests-gpu/islands.gpu.test.ts`: two piles on a fixed floor, two piles joined by
  one joint, a 19-link and a 1,000-link rope, a kinematic box touching two piles, a chain after a
  body is disabled and after a joint is disabled, particles on distance elements with a pinned
  particle, and the 1k (1,001 bodies) and 10k (10,241) box piles after 1, 60 and 300 steps and a
  manifold-reuse step (the settled 10k pile: 278–291 islands, the largest 9,901 bodies). Labels
  are bit-identical over two runs and the same partition in another slot order (1k pile, one step).
- *Rounds.* None: one hook pass whatever the diameter (the 1,000-link rope is one island after it).
  Contention shows as retried hooks instead: 0 on the rope, 1,642–2,069 on the settled 1k pile and
  20,923–24,171 on the settled 10k pile, about one per manifold, since most hooks land on the same
  big root.
- *Cost.* +3 dispatches per step (1 indirect, none empty), no other dispatch changed, the same
  compute pass (dispatch counter). Wall time, settled piles, 5 × 100-step windows each, with the
  colour cap and rounds made equal between the two solvers (each had adapted its own): 1k
  0.95–0.96 → 0.97 ms per step (+0.008 to +0.019 ms); 10k 1.21–1.27 → 1.27–1.34 ms (+0.055 to
  +0.082 ms). Tracking numbers for this machine only; nothing is claimed for the M1 or GTX 1080.
- *Departures.* `islands: true` with fixed storage is refused (its buffers are budgeted once); the
  SDF backend is not refused and is untested (its one-point manifolds are read like built-in
  ones). Manifolds of a sensor are island edges in S1, as they are adjacency edges; §4.7 says
  they must not be once bodies sleep, so S3 must exclude them (the sensor flag is in the aux
  buffer, not bound by these passes). Under step profiling the passes are timed with `solve`.
- *For S2/S3.* The rule is the adjacency's (dynamic = mass above zero and enabled; a joint counts
  unless released or switched off); a disabled joint whose bodies then touch still joins them
  through their contact. The retry count and the 10k cost make §4.2's later optimisation (skip the
  union-find on steps where no constraint appeared or disappeared) worth measuring with S3, not
  before.

**Progress, 2026-12-03 (STE-3690, branch `ste-3690-direct-dispatch`, draft PR):**

- **D1 built, opt-in** (`GpuSolverOptions.directPrimal`, `World.create({ dispatch: { directPrimal } })`).
  It departs from row B above in one way: the guard is in the kernels, not only on the host.
  `primalDirect` and `primalParticlesDirect` (in modules of their own, so the default modules' text
  is unchanged) take chunks `wid, wid + W, …` of the chunks the indirect arguments would launch, and
  a clashing colour runs in workgroup 0 only. So whatever count the host launches, no workgroup does
  more than the indirect dispatch would, and a stale count costs time, never a bit. W per colour is
  the last `readCounters`' argument word (which also copies the colour arguments with the option),
  at least 1, with no ×1.25 headroom (measured unnecessary). Host fallback to the default indirect
  encoding: before the first readback; after bodies, particles, joints, a lifecycle or mass change,
  storage growth or a backend switch; on a colour-cap or `primalLanes` change; with `fixedColors`;
  and after a readback that reported pending bodies. Bit-identical to the default on all 13 small,
  paper and deformable bench cases (three runs) and in `tests-gpu/direct-primal.gpu.test.ts`,
  including the wall smash's step 1 with every colour forced to 300 and to 1 workgroups (removing
  the workgroup-0 guard makes that test fail). Measured:
  [`measurements/direct-primal-2026-12-03.md`](measurements/direct-primal-2026-12-03.md): cloth
  3.8–4.6 → 1.6–2.2 ms, jointed drop 6k 2.9–3.0 → 2.6 ms, GPU-bound cases neutral, none slower. §2.4's
  40k slowdown was the over-provisioned bound (25× the workgroups: GPU 4.65 → 6.29 ms); with
  readback counts the 40k sheet is 4.9–5.2 → 4.6–4.7 ms.
- **D2 built, opt-in** (`skipRigidPrimal`): exact, host-only; cloth GPU time −0.4 to −0.5 ms, and
  with D1 the 2.5k sheet is 1.13 ms (from 3.8–4.3).
- Both are M4 Max only; M1 (row M1) decides their defaults.

**S2 progress (2026-12-03, branch `ste-3332-s2-reference-sleeping` from `main` `32d0f0f`, `main` `7ef7dfc` merged in; CPU
only, deterministic):** built as specified in §6.1 with warm-start option (a): `Solver.sleep`
(`null` by default; `defaultSleep()` is §4.3's 0.05 m/s, 0.05 rad/s, 0.5 s) in
`src/avbd3d/ref/sleep.ts`, with `Rigid.sleeping`, `allowSleep`, `stillTime`, `Solver.wake`,
`removeBody`, `removeForce`, `sleepState.islandOf` and per-step `sleepCounters`. With `sleep` null
every loop is the port's (fixtures and trajectory tests unchanged); with it on, a scene matches the
port to the bit until the first body sleeps (`tests/sleeping.test.ts`). Measured with
`scripts/sleep-reference.ts` (numbers in `FINDINGS.md`, 2026-12-03 "Reference island sleeping"):

- *Sleep.* Demo Stack asleep at step 263 (bound stated first: within 600), Pyramid 332, seeded
  3×3×3 and 6×6×3 piles 59 and 100 (5 and 20 islands). Asleep, every pose is bit-identical step to
  step and the step does no body or force work: 0 primal solves, 0 dual updates, 0 forces
  initialized, 0 velocity updates (fixed bodies are still visited by the warm-start loop, and
  fixed–fixed manifolds, which the demo also updates, still are: Static Friction's ramp on the
  ground). Rope and Heavy Rope never sleep (their springs keep swinging above 0.3 m/s). **A
  1,000-box pile does not all sleep in 60 s**: about 900 bodies stay one island and 38–46 of them
  are above the thresholds at any sample from 20 s to 30 s, so §8's creep risk is real on the
  reference; S3 must set thresholds from its own piles.
- *Wake latency.* As §4.5: a contact found with an awake body, or with a moving fixed body, holds the
  sleeping island as fixed in that step and wakes it at the next step's start (pile: drop touches at
  step 24, the touched 12-body island is solved from step 25). Writes and commands wake at the
  start of the step that follows them, so the body moves in that step.
- *Wake quality, cold start.* Bound stated before measuring: a woken stack within 1 cm of the
  never-slept control's penetration and 2 cm of its displacement. **Not met.** Woken by `wake()`
  alone (no tap), over 10 s: the 10-box Stack reaches 32.6 mm penetration (control 11.0 mm, the
  margin) and moves up to 65 mm, peak speed 0.81 m/s, top 2.3 mm lower at the end, asleep again
  after 68 steps; the Pyramid 22.7 mm (control 13.4), 43 mm (control 12.5), 0.66 m/s, top 6.8 mm
  lower, asleep again after 59. The first step moves no body more than 3.2 mm (§6.2 case 4 asks
  1 mm: not met either). Cause: a re-detected contact starts at λ = 0 and the reference's penalty
  floor (`PENALTY_MIN` 1), so a loaded stack sags until the penalty ramps, then rebounds. The GPU's
  cold penalty is `m/dt²` (Stage 8n), so S3 must measure its own jolt; on these numbers option (c)
  (S5) is likely needed for tall stacks.
- *False sleep.* Not observed for: a body at the apex of a throw; a ball from rest on a 0.5°–5°
  slope; leaning 10-box towers from the slowest offset that topples (0.07 m per box) up, which topple
  with sleeping exactly as without. Sleeps, as stated: a pendulum (L 1 m) only once AVBD's damping
  has shrunk its swing until it stays under `linear` for `time` at a turning point, which needs a
  peak speed under `linear / sin(ω·time/2)` ≈ 0.07 m/s (a 0.1 rad swing: at step 1152, amplitude
  15 mm); a ball from rest on a slope whose acceleration is under `linear / time` = 0.1 m/s²
  (about 0.8° for a ball; measured: 0.25° asleep at step 32 and stays there), and any stack creeping
  slower than the thresholds (by design, §4.3). Both follow from a velocity criterion; a scene that
  needs them awake raises the thresholds' strictness or sets `allowSleep = false`.
- *Determinism.* Two runs of a seeded pile with a wake at step 400: identical sleep flags and poses
  every step.
- *Departures (smallest consistent choice where the design is silent).*
  1. *Held islands.* An awake island with an island edge to a sleeping body (a wake is pending) or
     to a moving fixed body does not fall asleep that step. Without it an island touching a pending
     wake sleeps and is woken one step later, and an island on a slow kinematic platform alternates.
  2. *A removed fixed support.* §4.5 assumes an awake support's contact woke the island; a *fixed*
     support's contacts with sleeping bodies are dropped at sleep, so nothing would notice its
     removal. `removeBody` wakes the removed body's island, its force partners' islands, and every
     sleeping body whose bounding sphere overlaps the removed body's (the broadphase test). S3 needs
     the same (a removed or disabled fixed body searched once against sleeping bodies).
  3. *Moving fixed body* is one whose pose differs from its pose at the end of the previous step,
     or a new one (the reference moves kinematic bodies by their pose; the GPU knows a velocity).
  4. *User writes* are found by comparing a sleeping body's pose, velocity, mass, `allowSleep` and
     `sensor`, and its count of non-contact forces (joint added or removed, also by a direct
     `destroy()`), with what it had when it fell asleep; the reference has no command queue. Edits
     to a force's parameters (stiffness, fracture) are not found: call `wake`. A change to any
     `SolverParams` field or `vbd`/`vbdStiffness` wakes everything; a change of thresholds does not.
  5. *Velocities* are zeroed when an island falls asleep, and its start pose set to its pose, so a
     sleeping endpoint's displacement is exactly 0 in its awake partners' rows.
  6. *Sensors.* The reference had none; `Rigid.sensor` (opt-in) gives the GPU's sensor contacts:
     found, but no λ, penalty or stick, so no force. Their manifolds are not island edges, so they
     neither join nor wake islands nor hold one awake (unlike S1's GPU labels, which count them).
  7. *Switched-off joints.* A joint is an edge unless broken or both stiffnesses are 0. In the
     reference a jointed pair never collides (`constrainedTo`, the demo's rule), so "still touching"
     is through a third body (one island) or after the joint is removed (then they collide).
  8. `sleep` with a custom collision backend (the SDF adapter) throws; switching `sleep` to null
     wakes everything.
- *What S3 must reproduce, with its oracle.* The still-time rule and the island-edge rule
  (`islandEdge`: sensor contacts excluded); whole islands falling asleep on one step with the held
  rule (1); velocities zeroed; contacts between sleeping and sleeping-or-resting-fixed bodies
  dropped and not searched; skipped warm start, primal, velocity update, and force initialize and
  dual for forces with no awake dynamic endpoint (joint λ and penalty untouched); contact- and
  joint-triggered wakes one step late, commands in the next step; parameter changes wake all;
  removal per (2); moving fixed bodies searched against sleeping ones. Oracle tests, all in
  `tests/sleeping.test.ts`: bit-identity until the first sleep; stack and pile asleep (exact poses,
  zero work, labels = smallest index); each wake trigger (contact, moving fixed body, writes and
  `wake`, joint made, parameter change, fixed support removed, joint removed/destroyed/broken, body
  added in contact); `allowSleep`; the false-sleep probes; the wake-quality envelope; determinism;
  sensor and switched-off-joint islands. S3 compares per-step sleep flags and sleeping islands
  exactly on these scenes, and poses within the existing f32 envelopes.

**S2b progress (2026-12-03, branch `ste-3332-s2b-warm-wake` from `main` `2027347`; CPU only,
deterministic; numbers in `FINDINGS.md`, 2026-12-03 "Warm wake and large piles", from
`scripts/sleep-s2b.ts`):** S2's two misses are settled in the reference, both opt-in in
`SleepParams` (`src/avbd3d/ref/sleep.ts`); `defaultSleep()` is now the recommended rule below and
`s2Sleep()` is S2's, which `tests/sleeping.test.ts` keeps pinning (its import and three call sites
changed from `defaultSleep()` to `s2Sleep()`; no assertion edited). With `sleep` null nothing
changed: fixtures and trajectory tests pass unchanged.

- *Recommended rule* (`defaultSleep()`): S2's limits (0.05 m/s, 0.05 rad/s, 0.5 s) and
  1. `smooth: 16`: the still test reads each body's velocities averaged over 16 steps (exponential,
     weight 1/16 a step, started from the body's first awake step), not the step's own;
  2. `depth: 0.01`: a body is not still while one of its non-sensor contacts is deeper than the
     collision margin by more than 1 cm at the step start (C0 normal below −0.01);
  3. `quorum: 0.05`: an island falls asleep when every member is under the limits (averaged) and
     allows sleep, none is held, and at most floor(0.05 × members) have been still for less than
     0.5 s. Islands under 20 bodies keep the all-members rule, so every S2 probe on small islands is
     unchanged. Whole islands still fall asleep and wake together: the quorum changes the criterion,
     not §9 decision 2's granularity, and the evidence does not call for splitting islands;
  4. `warm: true`: contacts parked, below.
- *Warm wake* (§4.6 c pulled forward from S5). When an island falls asleep its manifolds with
  sleeping or fixed bodies are kept, untouched (no warm-start decay, no dual), instead of dropped;
  joints already were. Woken by `wake()` alone, an island continues **to the bit** as a solver that
  had kept simulating from its frozen state (`tests/sleeping-warm.test.ts`, Stack and a chain on
  slabs; the reference keeps parked manifolds in place in its force lists, so their order, and the
  sums, are unchanged). Invalidation: a sleeping body whose position, rotation or size was written
  loses its parked manifolds when its island wakes (those pairs are found again cold); so do the
  sleeping force partners of a removed body (their load changed). A velocity, mass, `allowSleep` or
  `sensor` write, or `wake()`, keeps them. Measured against the never-slept control, woken by
  `wake()` and by a 0.1 m/s tap: the 10- and 20-box stacks, the Pyramid, a 6×10 wall and a chain on
  slabs all meet the bounds (penetration within 1 cm, displacement within 2 cm, first step under
  1 mm or within 1 mm of the tapped control's, no topple); with `wake()` the first step moves at most
  0.2 mm and the peak speed is 0.015–0.03 m/s (the chain, restless in the control too, 0.42).
- *Why depth.* Warm wake alone left the 10-box stack at 30.6 mm penetration against the control's
  11.0: S2's rule puts it to sleep with 21 mm past the margin still being recovered (α = 0.99
  corrects 1% a step, 13 mm/s, under the limit), frozen, and resumed on wake. With depth 1 cm it
  sleeps at step 369 (from 263) with 7.4 mm. 5 mm and 2 mm were tried: the chain (5 mm) and the
  Pyramid (2 mm) did not sleep within 30 s.
- *Large piles.* The 1,000-box pile did not sleep because of step-to-step solver jitter (about 270
  bodies cross the limits within any 0.5 s, about 10 move 25 mm in it), 3–4 box pairs fused in the
  drop that vibrate forever in place, and late avalanches: not creep. Neither 20 iterations, a
  quorum alone, nor smoothing alone sleeps it in 60 s; smoothing with a quorum does, and the
  recommended rule sleeps it at step 1507 (25 s; 17 s at 20 iterations), putting to sleep 36 members
  that had dipped over the limits in the last 0.5 s (up to 0.15 m/s at that step, averaged under the
  limits). Cost at 1,000 awake bodies: 0.34 against 0.18 ms per step of end-of-step bookkeeping.
- *What the rule gives up.* A slow oscillation sleeps at any phase once its averaged speed stays
  under the limits (a pendulum with a swing under about 2 cm, not only at a turning point), with up
  to about 0.066 m/s zeroed; in an island of 20 or more, up to 5% of members may be frozen while
  they were over the limits within the last 0.5 s; time to sleep rises where penetration recovers
  slowly (small piles 59 → 222 steps, the chain 210 → 978). A ball from rest on 0.5°–5° still never
  sleeps; 0.25° sleeps at step 43.
- *Departures and fixes.* A write to a sleeping body's size now wakes it (S2 compared pose,
  velocity, mass and flags only: a bug); a removed sleeping body is no longer counted in `woke`.
  Switching `warm` off drops the parked manifolds at the next step's end. The reference walks
  parked manifolds in its force list each step (a skip test, no work counted); the GPU's parked
  store must cost nothing per step.
- *What S3 must reproduce and hold.* The rule above with these parameters, as defaults of
  `World.create({ sleep })` once S3 ships warm wake; or, if S3 ships cold first as planned, the
  smoothing, depth and quorum with `warm` off, and S5 then adds the parking. Memory: per body the
  averaged linear and angular velocity (6 × f32, 24 bytes) beside the still time; per island root a
  member count and a restless count (2 × u32) and the keep flag; the depth test reads the contact's
  C0 normal already stored (`K_RB.w`) and sets a not-still bit per body. Parked per contact: feature
  key with the stick bit, anchors rA and rB, λ and penalty (3 × f32 each): 52 bytes of the
  64-byte contact record (the C0 words are recomputed), and per manifold its pair (8 bytes of the
  32-byte record; normal and friction are recomputed); per joint nothing more than S2 (λ and
  penalty stay in the joint record, untouched). On wake the GPU inserts the woken islands' parked
  records so the narrowphase matches features as from last step, and skips the records of bodies
  flagged stale (a pose or size write, a removed partner: the existing `BODY_COLD` bit fits).
  Exactness is not expected on the GPU (f32, colour order); its check is the wake bounds and
  first-step movement against its own never-slept control.
- *Oracle tests* (`tests/sleeping-warm.test.ts`): parked manifolds untouched and no work while
  asleep; bit-exact resume after `wake()`; pose, rotation and size writes invalidate only that
  body's pairs, velocity writes and `wake()` none; a removed body's sleeping partners and a removed
  fixed support invalidate; `warm` switched off drops them; depth holds the Stack until 1 cm;
  smoothing ignores ±0.08 m/s jitter but not steady 0.08 m/s; quorum sleeps with 2 of 40 restless,
  waits with 3, never with one over the limits, keeps the all-members rule at 19; the no-false-sleep
  probes and the wake bounds under `defaultSleep()`. `tests/sleeping.test.ts` stays S2's oracle. The
  1,000-box pile is measured by the script, not the gate (about 90 s).

**S3 progress (2026-12-03, branch `ste-3332-s3-gpu-sleeping` from `main` `6613509`, `main`
`14731d8` merged in; M4 Max only, measured while other sessions' GPU tests ran; numbers in
`FINDINGS.md`, 2026-12-03 "GPU sleeping"):** the first of two PRs: sleeping in `GpuSolver3D`
(`GpuSolverOptions.sleep`, [`src/avbd3d/gpu/sleeping.ts`](../src/avbd3d/gpu/sleeping.ts)). **Remaining
for the second:** the `World` API of §5 (`World.create({ sleep })`, `body.sleeping`, `body.wake()`,
`allowSleep`, `capabilities.nativeSleeping`, a wake on every World command, `readSleep` in the
World's counter cycle so quiescence engages), contact and sensor events across sleep (§4.7, S4) and
the query snapshot's view of sleeping bodies. Compaction (§4.9, S6) is not started.

- *How a body sleeps (a departure from §4.4).* Not a lifecycle bit read by sleep variants of the
  built-in kernels: a sleeping body's record holds **mass 0** (`size.w`), its real mass kept in the
  sleep buffer and put back when it wakes, with zero velocity and `initialPos` equal to its pose.
  Every built-in kernel then treats it as a fixed body, which is exactly §4.4's table (no search,
  no sleeping–sleeping or sleeping–fixed pairs, no adjacency or colour, no integration, frozen
  pose; `warmStartBodies` moves a fixed body only by a nonzero velocity), and no built-in shader
  text changes, so a solver without `sleep` is byte-identical trivially (fingerprints pinned from
  `6613509` in `tests/sleeping-gpu-host.test.ts`). The cost: readers of `buffers().bodies` see a
  sleeping body as fixed. Joints whose endpoints are all sleeping or fixed are parked by OR-ing
  `JOINT_PARKED` (0x100) into their info type word: every joint kernel skips a type it does not
  know, so λ and penalties stay untouched (§4.4's `dual` and `warmStartJoints` rows).
- *Warm wake (§4.6 c, as S2b).* When an island falls asleep its manifolds with only sleeping or
  fixed bodies are copied **whole** (32-byte manifold and 64-byte contacts, not S2b's 52 + 8 bytes:
  the narrowphase's warm-start lookup reads the manifold's normal and the contacts' features as
  stored) into a two-half parked store. On wake they are appended to last step's manifold list
  before collision, so `hashInsert` and the narrowphase warm-start them as if from last step. A
  record whose body was written (pose, rotation, size: `R_COLD`) or disabled is dropped. When the
  island wakes in the very step after it fell asleep its manifolds are still in last step's list,
  so the parked copies are left out (the first draft restored both: a double count, found by the
  bit-exact resume test). Indirect arguments are zero on steps where nothing woke or fell asleep: the
  store costs nothing per step. Its capacity is grown at `readSleep` to hold what is parked plus a
  whole step's manifolds and contacts. Departure: the reference also drops a removed body's
  sleeping partners' other parked manifolds; the GPU drops only the removed body's own.
- *Wakes.* Host requests are per-slot words flushed at the step's start (wake, keep the host's
  mass, cold, probe, allow, forbid, reset); on a step with any, a pass of their own runs before the
  step clears the broadphase grid: requests applied, then bodies the host moved, added or removed
  probe last step's grid (sleeping bodies have not moved since), so what they reach wakes in that
  step. At the step's end the island pass flags sleeping islands touched by an awake body or joint,
  and the probe runs again for GPU-side movers (fixed bodies with a velocity: kinematic or
  target-driven). The probe tests bounding spheres grown by the step's motion and the contact margin:
  conservative, a kinematic pusher wakes a column when the spheres meet (step 63 in the test) rather
  than at face contact (the reference's step 100). A solver parameter change wakes everything.
- *Criterion.* The reference's `defaultSleep()` rule: 16-step averaged velocities, the depth test
  on the contact's stored C0, the 5% quorum, the held rule. A step whose contact storage overflowed
  (held or counted) does not count: its islands are kept awake.
- *Quiescence.* A `readSleep` that finds every block asleep, nothing moving and nothing changed by
  the host since makes `step()` encode nothing until the host changes anything (`skippedSteps`).
- *Decisions where the design was silent.* Particles never sleep, and an island with a particle
  stays awake (cloth rarely sleeps at these limits, §4.8). A body on a target-driven world anchor
  never sleeps while linked; a target-driven fixed body wakes what it reaches through its velocity,
  and a teleported one through a host probe (the step after it lands: a teleport lands after
  collision). `reuseManifolds` is ignored and fixed colours refused with sleep; fixed storage,
  custom shaders, `sensorProof` and a collision backend (SDF) are refused with clear errors.
- *Binding budget* (storage buffers per stage; the solve and topology layouts are unchanged, still
  8): sleep start 7 (bodies, sleep, joint info, last step's manifolds and contacts, counters,
  parked store), sleep end 8 (bodies, sleep, joint info, joints, the step's manifolds and contacts,
  counters, parked store), sleep probe 4 (bodies, sleep, grid, statics), sleep args 3 (sleep,
  counters, sleep arguments). Each also binds the params uniform. Dispatches: 15 per step (5
  indirect), 2 more and one compute pass on a step with host requests.
- *Measured against the bounds stated in the tests* (`tests-gpu/sleeping.gpu.test.ts`):
  agreement with the reference within 25% or 60 steps on the Stack, Pyramid, 3×3×3 pile and 6×10
  wall, each reference island asleep whole; **missed on the chain on slabs** (GPU 62, reference
  978: the reference's slabs sink 5–17 cm into each other and recover slowly, which the depth rule
  holds awake; the GPU's sink under 4 cm, never slept or not, so its rule sleeps them early). Every
  wake trigger of the reference, each in its step (a new fixed body one step earlier than the
  reference, through the host probe). Warm wake within S2b's bounds on all five scenes, woken by
  `wake()` or a tap. Poses bit-identical while asleep; a woken island resumes to the bit the same
  however long it slept, and `wake(one)` equals `wakeAll()`. No false sleep at 1° and 5°, the throw
  apex, the pendulum, and the toppling tower at the GPU's own slowest toppling offset (0.088 m: the
  reference's 0.07 m tower stands on the GPU never slept too). The 0.5° ball sleeps on the GPU at
  step 30 (the reference's does not, only because its first step kicks the ball to 0.09 m/s; the S2
  statement that a ball under about 0.8° can sleep from rest applies). The 1,000- and 10,000-box
  piles sleep (steps 570 and 2,040–3,570 over ten runs, once not by 3,600; the test's bound is
  7,200 steps). Determinism: two runs give the same sleep and wake steps and poses when no step overflows contact storage; steps that overflow before
  `adapt` grows it drop contacts in atomic order, and the 10k pile's runs then differ.
- *Payoff* (10k pile, step time against the same pile without `sleep`): enabled with nothing asleep
  1.03×; one small island awake 0.31×; all asleep and encoded 0.27× (89 dispatches, 49 of them
  empty indirect ones: the fixed per-step cost §4.9's compaction would remove); all asleep and
  quiescent, nothing encoded.
- *Reference bugs found:* none.

**S3 part 2 progress (2026-12-03, branch `ste-3332-s3-world-sleep` from `main` `4f90688`, where part
1 merged as PR #176; M4 Max only; numbers in `FINDINGS.md`, 2026-12-03 "GPU sleeping through the
World"):** the `World` API of §5 on part 1's solver stage. **Remaining** then: contact and sensor events
across sleep (§4.7, S4, since done: see the S4 note below) and compaction (§4.9, S6).

- *API.* `WorldOptions.sleep` (`true`: `defaultSleep()`; or `SleepParams`), `Body.sleeping`,
  `Body.wake()`, `Body.allowSleep`, `World.readSleep()` and `World.sleepStats`,
  `capabilities.nativeSleeping` (`boolean` now). Left out of §5's sketch as not needed:
  `world.awake` (Body.sleeping and the per-slot states the World reads answer it) and
  `onSleep`/`onWake`; `world.wakeAll()` is not in §5 and was not added (the solver keeps it).
  `defaultSleep` is not a runtime export of the entry (its export list is pinned by an existing
  test): `sleep: true` is that rule.
- *Readback.* The World reads the sleep header and one state word per body slot with its counters
  every 10 steps (nothing more without `sleep`). `Body.sleeping` is that read, never a guess: a body
  woken since reads true until the next read, one added since false. The read also makes the solver
  quiescent when it finds nothing awake or changed, so a sleeping World's `step()` encodes nothing.
- *Wakes (decisions where §5 was silent).* World commands reach the solver's part-1 hooks (writes,
  lifecycle, filters, aux, sensor flags, joints, world joints, targets, parameters) except three, now
  covered: (1) impulses and forces run in the World's push pass before the step, which read a
  sleeping record's mass 0 and dropped the push: with `sleep` the push module (a variant, compiled
  only then; the default text is unchanged) binds the sleep state and reads the kept mass, and the
  pushed bodies are woken; a body under a standing force is woken every step, so it stays awake.
  (2) `moveTo` slides a fixed body by its velocity, which the end-of-step probe follows; the World
  marks the step as changing something, so a quiescent World steps. (3) A change to a fixed body that
  sleeping bodies rest on (collision groups, aux, sensor flag, `reportContacts`, `wake`) now probes
  them (`R_PROBE` with the wake); a fixed body set somewhere else or removed wakes every island,
  because the probe sees only where its record lands (an old-pose probe would need the record before
  the host's write: a follow-up if teleported kinematics in sleeping Worlds matter).
  `reportContacts` set on a body wakes it, so its pairs are live the next step.
- *Static meshes* (landed on `main` at `6eafcf6` after part 1 branched). Supported, not refused:
  mesh contacts are emitted into the step's manifold list as the narrowphase's are, so a body resting
  on a mesh is a body resting on a fixed body (its pair with the mesh is not generated while it
  sleeps, its mesh manifolds are parked and put back with the rest), and tests show sleep, frozen
  poses, warm wake and wake on contact on a mesh floor. *Particles and cloth* never sleep and keep
  what they touch or are attached to awake (part 1's rule), now tested through `addParticles` and
  `addCloth`.
- *Reads.* `read()` gives a sleeping body's frozen pose and zero velocities; `querySnapshot()` the
  same poses, so its queries find sleeping bodies where they sleep.
- *Events (S4 left).* A sleeping pair is absent from the step's manifolds, so the contact watch ends
  it when its island falls asleep and begins it again when it wakes still touching. Holding it would
  need the watch to know a pair's slots and sleep state in its `ended` pass (its sets hold lifetime
  IDs) or to insert parked pairs (sensor manifolds are not parked, nor anything without warm wake):
  not clean in this PR. The contract is tested as it stands.
- *Binding budget.* The push variant has 3 storage buffers (bodies, pushes, sleep state) and its
  uniform; part 1's layouts are unchanged.

**S4 progress (2026-12-03, branch `ste-3332-s4-sleep-events` from `main` `4726509`, where S3 part 2
merged as PR #179; numbers in `FINDINGS.md`, 2026-12-03 "Contact and sensor events across sleep"):**
§4.7 done the first way the S3 note named: the watch learns a pair's slots and sleep state. With
`sleep`, two kernels run in the event pass between `touching` and `ended` (`src/lib/contacts.ts`
`heldWGSL`, their own layout and a `contact slots` buffer beside the sets): `holdNote` stores each
pair's body slots beside it, and `holdCarry` carries a pair from last step's set into this step's
while both slots still hold the same lifetime IDs, both are enabled with mass 0 (sleeping or fixed),
at least one is sleeping and one reports. It does not depend on parking, so sensor pairs (never parked) hold
too (tested); a World with `warm: false` should hold alike but is not tested. Contract: no end on falling asleep, no begin on a warm wake still
touching, an end when the pair parts or a body is removed or disabled; a body entering a sleeping
one begins and wakes it; a dynamic sensor entering begins without waking it (sensor manifolds wake
nothing, as in part 1). A moving fixed sensor still wakes a sleeping body through the mover probe:
the sensor flag is not in the probe's bindings, and a fixed sensor and a sleeping (fixed-like) body
make no pair, so a non-waking probe would also lose the begin. **Remaining:** compaction (§4.9, S6).

**Sleep payoff (2026-12-04, branch `ste-3332-sleep-payoff`; `FINDINGS.md` 2026-12-04 "Why piles do not
sleep"):** mixed box and sphere piles never slept: spheres left spinning about their contact normal or
rolling slowly keep their spin (no rolling or spinning resistance), and §4.3's rule needs every member
under both limits. Of rolling resistance, low-speed angular damping and a spinner allowance, measured
in the reference, only the allowance leaves every no-false-sleep probe unchanged: `SleepParams.spinners`
(opt-in, with a quorum) lets up to the quorum of members under `linear` turn at up to the cap. Whether
`defaultSleep()` adopts it is a lead decision (recommended).

**S6 measured first (2026-12-04, branch `ste-3332-s6-compaction`; `FINDINGS.md` 2026-12-04 "Where a
mostly-asleep step's time goes"):** on the M4 Max a mostly-asleep step costs what its roughly 100
dispatches cost, not what its slots cost.
- With 1 awake of 10,000, the default step is 0.77× of the fully awake step, and 0.142× at 100,000.
  The host's encoding is the floor: Dawn's indirect dispatch costs 7.3 µs to encode and 3.3 µs on the
  GPU, against 1.1 and 1.3 for a direct one.
- The cheaper step is the existing, bit-identical `dispatch: { directPrimal: true }`. It takes 1 awake
  of 10,000 to 0.55×, and is now tested through a GPU-side wake between readbacks.
- The remaining floor is the solve's 50 dependent dispatches (iterations × colour cap, plus dual), so
  0.1× at 10,000 is out of reach by sizing.
- §4.9's compaction would remove about 0.26 ms of GPU time at 100,000 (the per-slot passes) and under
  0.03 ms at 10,000. It is not built.
- Open for the lead:
  - `directPrimal` as the default for Worlds made with sleep (its host trace pin would change);
  - direct encodings for the 19 remaining indirect dispatches (dual, the sleep stage's park and unpark);
  - compaction for worlds of 100,000 and more.

**S6 direct encodings (2026-12-04, lead decisions; branch `ste-3332-sleep-direct` from `main` `dfb2214`;
`FINDINGS.md` 2026-12-04 "Sleep Worlds encode directly"):**
- A World made with `sleep` defaults to `dispatch: { directPrimal: true }`; `false` is the opt-out, with
  the old host trace (the authorised re-recorded pin keeps it, with the old value).
- With `directPrimal` and `sleep`, a solver also encodes directly the dual, the sleep stage's
  `sleepEdges`, its park and unpark passes, and the rigid primal's spare colours. 19 indirect dispatches
  of a mostly-asleep step become 4 (collision and adjacency, left indirect), and 103 dispatches become 83.
  Every direct kernel loops over its items by the threads launched (gated passes read their own gate),
  so a stale count costs time, never an item; results are bit-identical, tested through a wake between
  readbacks and with every count forced to one workgroup.
- Spare colours (the lead's item 3): skipping a colour slot below the cap is **not** safe, since the
  colouring may put a body in any colour under the cap and a skipped slot would leave it unsolved that
  step. What is safe, and done: the colours the last readback saw used are dispatched one by one, and
  those above them up to the cap run as one `primalTail` dispatch in a single workgroup (as
  `primalSparse` runs its colours). A body that lands there after a wake is solved exactly as its own
  dispatch would solve it. The cost of a wrong guess is that colour's bodies in one workgroup until the
  next readback; a topology change, a clash or a cap change falls back to the full indirect encoding as
  before.
- §4.9's compaction is deferred (lead decision): worth building at 100,000 bodies and more.

**A wake between readbacks (2026-12-04, branch `ste-3332-wake-direct`; `FINDINGS.md` 2026-12-04 "A wake between
readbacks"):** a large island that wakes between readbacks ran its colours on the few workgroups the last readback sized
for a mostly-asleep World, and the `primalTail` above (S6, item 3) ran every colour above the last-seen count in one
workgroup. At 100,000 bodies with 50,000 woken by the host, the worst step was 243 ms against 35 ms indirect. The
gated cap was not the cause. With sleep, direct primal colours and the direct dual now launch at least 64 workgroups,
and the primal tail is removed (this supersedes the spare-colours answer above). Wake steps are level with indirect;
a mostly-asleep step costs about 0.035 ms more than with the tail.

**`defaultSleep()` adopts spinners (2026-12-04, lead decision; branch `ste-3332-default-spinners`;
`FINDINGS.md` 2026-12-04 "defaultSleep adopts spinners"):** `defaultSleep()`, and so `sleep: true`, is
now the S2b rule with `spinners: 0.5`; `s2Sleep()` is unchanged, and Worlds and solvers without sleep
are unchanged to the bit. The physical risk, plainly: in islands of 20 or more, up to 5% of members
moving under 5 cm/s lose their spin (up to 0.5 rad/s) when the island falls asleep, and wake from rest.
Islands under 20 members, and every no-false-sleep probe, sleep exactly as before.

S1, D1 and D2 are independent and each ships alone. G5's other dependencies (K3 motors, G4 CCD,
`FEATURE_PARITY_ROADMAP.md:597`) matter for S3 onward: a motor drives a body forever (keeps its
island awake), and speculative contacts add pairs before contact, which the island graph should
include; neither blocks S1 or D1–D2.

## 8. Risks, and what I could not determine

- **Target hardware.** Everything in §2 is the M4 Max through Dawn in Node. Indirect validation
  cost, direct dispatch cost and submit cost may differ in Chrome on the M1 and on the GTX 1080
  (D3D12 or Vulkan back ends), and Safari and Firefox do not use Dawn. D1's value is unknown there.
- **The three-destruction floor.** I could not reproduce or explain 4.8–6.4 ms at zero iterations;
  the solver step's dispatch count cannot account for it at this machine's per-dispatch costs. I
  did not read that repository.
- **Why colour 15 of the cloth holds about 290 particles (36 workgroups at 8 lanes) after five empty
  colours** (§1.3): seen, not investigated. It costs one more mostly-idle colour every iteration.
- **Clash-dependent correctness of direct dispatch.** The first version of the experiment diverged
  because of it (§2.4); D1's guard must be tested with forced clashes (the existing pending-colour
  tests do this). (2026-12-03, STE-3690: done, with forced counts on the wall smash's
  step 1 and a 65-body clique that clashes every step; §7 progress.)
- **Island size.** Whole-island wake means a wrecking ball wakes whole buildings, not single
  blocks. If buildings are one island each, the city demo's awake count is buildings touched ×
  blocks per building; a city built as one connected slab would wake entirely.
- **Creep versus thresholds.** If AVBD at 4 iterations creeps above any useful threshold, stacks
  never sleep; the thresholds must come from case 1. (2026-12-03: on the reference the 1,000-box
  pile was held awake by solver jitter and a few fused pairs, not creep; S2b's averaged, quorum rule
  sleeps it in 25 s; §7.)
- **Wake jolt with cold contacts** (§4.6 a): unmeasured. (2026-12-03: measured on the reference in
  S2, a 2–3 cm sag; warm wake removes it, S2b progress in §7.)
- **Union-find on Metal/D3D12 atomics:** compare-and-swap loops are standard, but forward progress
  under contention on old GPUs is unmeasured.
- **Memory:** labels, still-time and flags add 12 bytes per slot (2.4 MB at 200k); parked
  manifolds add up to the manifold storage of the sleeping set.
- I did not measure World-level steps (contact events, substeps, readbacks), only the solver step.

## 9. Decisions for the owner

| # | Decision | Options | Recommendation | Why |
|---|---|---|---|---|
| 1 | Order of work | (a) dispatch reduction (D1, D2) first; (b) sleeping (S1–S3) first; (c) both in parallel | **(c), with D1 and S1 first** | They touch different code (primal encoding vs new island passes); D1 attacks the per-dispatch cost every scene with many colours pays, while sleeping pays only for resting scenes |
| 2 | Island granularity on wake | (a) whole island (standard); (b) bounded wake radius (K contacts from the touch) | **(a)** | (b) leaves sleeping bodies resting on awake ones, the "half a pile sags" failure AD-4 rejects; buildings as separate islands already keep the city's wake local |
| 3 | Contact warm starts across sleep | (a) cold on wake; (b) carry each step; (c) park and restore | **Ship (a) first, decide (c) on the measured jolt** | (b) costs the bandwidth sleeping saves; (c) is more code and may not be needed |
| 4 | Direct primal (D1) as a default | (a) opt-in until the M1 and GTX 1080 are measured; (b) default once bit-identical on the M4 Max | **(a)** | Changing the default primal text breaks the byte-identical rule and its value on the target hardware is unmeasured |
| 5 | Sleeping with fixed storage and the SDF backend | (a) refuse in the first release; (b) support | **(a)** | Both replace parts §4.4 relies on (host colours, the built-in narrowphase); no current consumer needs the combination |
