# WebGPU stability checks (STE-3334, G7)

[Results](#results-on-january-1-2027) · [Open failures](#what-to-fix-first) ·
[Run the suite](#reproduce-the-measurements) · [Box support follow-up](#box-support-follow-up)

## Protocol frozen 2027-01-01 before the first run

These are numerical acceptance tests for the current solver at ten iterations per
step. They deliberately include cases outside its comfortable range. Keep the failed
rows, file a follow-up for each failure mode, and preserve this baseline when testing
a fix. A different margin is a separate row. No timing or other-engine ranking.

All rows use metres, kilograms and seconds. Run serially on an identified hardware
adapter. Record source, runtime, adapter, limits and capacities. Each trial starts
fresh, then runs again from the same inputs to read every step. Compare the final
positions, orientations and linear and angular velocities exactly on the same device.
Require finite states, unit quaternions within 0.0001, no overflows, held steps or
colour clashes, no GPU or teardown errors, and completion within 300 seconds per
trial including replay. The timeout is checked between operations. A missing
observation cannot pass. A run that cannot execute must be distinguished from a
measured miss. The checks make no claim about hidden state or exact cross-device
agreement.

### Protocol clarification before any measurement, 2027-01-01

The original plan (`d9802bbf`) specified fixed storage for every World.
That combination cannot run the bounce test.
[World.addSphere](../src/lib/world.ts) refuses nonzero restitution with fixed
storage, as does [GpuSolver3D](../src/avbd3d/gpu/solver.ts). The fixed-storage
bounce case is unsupported and has no measurements. Use adaptive storage **only
for the three step-size trials**, initially requesting the same pair, point and
manifold counts as the wall trials. Record resolved contact capacities. Any
overflow or held step still invalidates the trial. No thresholds, steps, scene
inputs or solver code change. Both Q2 windows must meet their stated criteria.

### Loads and contact depth

Use the [S1](QUALIFICATION_MATRIX.md) AVBD comparison adapter and its existing
manifests. Use gravity −10 along z, no jitter or lead-in, no sleeping or CCD, no
adaptation, batches of ten and 600 steps at 60 Hz. The adapter requests at least
32 pairs, 32 contact points and eight manifolds per body, and 32 colours.
Record the actual capacities after the solver applies its allocation floors.
A has 10 mm contact margin, B has 1 mm.
Use the same poses in both. These are direct solver trials.

| Scene | Variation | Required throughout the ten seconds unless specified |
| --- | --- | --- |
| `stack-heavy` | A and B at 1, 10, 100, 1,000 times the mass of a lower cube | C1–C3, R1, each centre within 50 mm horizontally and the top within 150 mm vertically of its start |
| `chain-heavy` | A at the same four ratios for the last link | C1, C2, R1, each joint gap ≤10 mm, tip displacement ≤200 mm |
| `rest-grid-100` (Q1) | A and B | C1–C3, R1, R3 |
| `sphere-pile-hcp-100` (Q2) | A and B | C1–C3, R1. Also report the first 120 steps separately to compare with the [old failure](QUALIFICATION_MATRIX.md#9-bounded-observations--2026-11-10) |

Use the original ten 1 m cubes or twenty 1 m links. Change the last mass and **all
three moments** by the same factor. One times is the equal-mass control. The stack
drift allowances correspond to 5% of its width and ten nominal A margins plus
50 mm. The chain limits are 1% of a link length and of total length. Retain S1's
coarser 50 mm joint guard as a diagnostic. Adjacent links have collision disabled,
so their geometric overlap does not count as a contact error. Sample the tip at
the centre of the last link.

Use S1 limits unchanged. C1 requires full floor coverage. C2 (floor) and C3 (pairs
other than the floor) require overlap ≤1% of the smallest dimension of the body
or pair. R1 requires peak speed ≤0.05 m/s over the last 60 steps. R3 requires
displacement from the initial centre ≤1% of each body's minimum dimension throughout.
The absolute and relative worst overlaps can be different pairs. Record the limiting
IDs in manifest order, shape types, step, depth, normalising dimension and nominal
margin. For Q2, also measure B at the exact pair and step picked by A in each window.
This isolates the change of setting, including its effects on the trajectory. Subtracting
the nominal margin alone does not establish causation.

### Public World

Use y up, gravity −9.81, eight body slots, 10 mm margin and sleep off.
The wall uses fixed storage (4,096 pairs, 8,192 points, 4,096 manifolds,
256 joints, 4,096 hull vectors). The rate tests use adaptive storage with
512 pairs, 1,024 contact points and 512 manifolds per slot as minima.

**Thin wall.** Use the head-on shots from [the CCD tests](../tests-gpu/ccd.gpu.test.ts).
Fire a sphere of radius 50 mm, a 100 mm cube and a vertical capsule of radius 50 mm
and half-segment 100 mm at the 20 mm wall. At 60 Hz, cross 50, 100 and 200 m/s with
start x = 2 m + (0.1, 0.5 or 0.9) × speed / 60. Start 2 m above the floor. Observe
the first 12 steps before floor impact. Use both CCD off and CCD at 2 m/s minimum.
All 27 shots with CCD must stop. No centre may cross x = 0, the leading point may
go at most 12 mm through the front face, the first step losing over half the incoming
speed must reach at least 8 mm into it, and outward speed must stay below 0.5 m/s.
CCD off is a negative control. Show its raw failures to stop and require every shot
to cross to establish that the test exercises tunnelling. Never count such a shot
as protected.

**Step size.** Use eight seconds at each of 60, 120 and 240 Hz (one, two and four
fixed steps per 1/60 s, measuring every substep). In one World, put a resting 1 m
cube and a 0.5 m radius sphere dropped 2 m above a flat floor on separate lanes.
Use restitution 0.7 only on the sphere and the maximum combine rule. At x = 0 hang
the [0.2 m cube pendulum](../tests-gpu/position-precision.gpu.test.ts) from 4 m,
with a 2 m arm released at 5°. Disable CCD. The three bodies do not strike each other.

| Measurement | At every rate | Largest minus smallest over the three rates |
| --- | --- | --- |
| Resting centre, last second | Within 2 mm of 0.490 m at every step, peak speed ≤0.05 m/s | Mean heights within 1 mm |
| First rebound apex above contact | Within 5% of 2 × 0.7² = 0.98 m, following a downward to upward reversal and subsequent peak | ≤2% of 0.98 m |
| Pendulum period | Within 1% of the rigid pendulum period, anchor gap ≤10 mm and last 3 s amplitude ≥50% of initial | ≤0.5% of the reference period |

Measure the sphere's lowest point at each step. For the pendulum interpolate the
first three positive-to-nonpositive x crossings and average the two periods. With
arm L, cube side s and release angle a in radians, the reference in seconds is
2π√((L² + s²/6)/(9.81 L)) × (1 + a²/16 + 11a⁴/3072). The inertia term accounts
for the extended bob. The amplitude guard rejects a nearly motionless signal.
The bounce limit follows [restitution drops](../tests-gpu/restitution-drops.gpu.test.ts).
The other bounds are engineering targets for this suite, independent of the observed values.

## Reproduce the measurements

Run from a clean checkout with the lockfile dependencies and Node 25.2.1.
Choose a new path outside the checkout or omit `--json` to write JSON to stdout.

```sh
node --experimental-transform-types --no-warnings tools/stability.ts --json /tmp/avbd-stability.json
```

[The runner](../tools/stability-run.ts) executes the frozen matrix in order. Dawn
uses Metal on macOS and Vulkan on Windows, with the [S1 hardware check](../tools/qualification.ts).
The [observer tests](../tests/stability.test.ts) run with the CPU suite. The full
qualification is a separate command. Exit 0 means every required row passed, including
the negative control's crossing requirement. Exit 4 means completed measurements
outside the criteria. Exit 1 means incomplete execution, 2 rejects invalid arguments
or an existing destination, and 3 refuses an unavailable or unsuitable adapter.

The JSON records the exact thresholds, source and device. `rows[].metrics` uses
metres, seconds and m/s, with errors relative to a reference expressed as fractions.
`depth` in wall shots is excursion beyond the front plane. Once the projectile
passes the wall it is no longer an overlap. `controlCrossed` exists only for CCD
off. The protection verdict stays separate from that control's expected result.
Each load or World trial has an `audit`. It records the number of inspected steps,
resolved capacities and maximum demand. An error row retains the audit up to the
failure. Only a completed trial has a checked replay match. A Q2 row's outer
verdict covers 600 steps and `first120` covers 120 steps. Either can put the row
in `failures`. In B, `matches` lists A's peak pair at 120 then 600 steps. The
same peak can win both windows.

## Results on January 1, 2027

**The 1,000× stack collapsed on both GPUs with the 1 mm margin.** Reducing
the margin helped the light stacks. It did not fix heavy-load support.

| Hardware and raw data | Passed | Failed | Incomplete | CCD-off controls crossed | CLI exit |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M4 Max, Metal 3](measurements/stability-2027-01-01-metal.json) | 36 | 11 | 0 | 27/27 | 4 |
| [RTX 5080 Laptop, Vulkan](measurements/stability-2027-01-01-vulkan.json) | 35 | 9 | 3 | 27/27 | 1 |

There are 47 scored rows, including the comparison across rates, plus 27
negative controls. Both hardware adapters ran clean source
`2a9e08c91b90d744e987742ac9b16a0003a485a2`, Dawn 0.6.1 and Node 25.2.1.
Metal ran on macOS 26.6.2 and Vulkan on Windows 10.0.26300 with NVIDIA
617.42. The reports use UTC. Dates here are Pacific time.

All 73 completed Metal trials and 70 completed Vulkan trials reproduced
their own batched endpoints exactly. Across 13,608 inspected steps on Metal
and 13,307 on Vulkan, including partial trials, no invalid state, overflow,
held step, clash, lost device or cleanup error was reported. Allocations
were 4,096 pairs, 8,192 points and 4,096 manifolds. Load trials started
with 32 colours. The completed loads passed floor coverage.

### Vulkan coverage and differences

All 71 rows with results on both GPUs agree on verdict and failed criteria.
Exact values differ. In the 1,000× stack at B, the top moved 9.141 m
vertically on Vulkan and 9.171 m on Metal. Maximum horizontal displacement
was 21.345 m and 34.867 m, respectively. The peak pair on Vulkan was
8/9 at step 40 (128.249 mm), on Metal 1/10 at step 126 (819.198 mm).
At 1,000× the chain gap was 46.515 mm on Vulkan and 46.509 mm on Metal.
Both passed all protected wall shots, individual rate checks and rate spreads.

| Incomplete Vulkan trial | Replay steps inspected out of 600 | Verdict |
| --- | ---: | --- |
| 1,000× stack, A | 333 | timeout |
| Q2 sphere pile, A | 597 | timeout |
| Q2 sphere pile, B | 569 | timeout |

Each hit the 300 s budget. Neither partial Q2 replay can certify the 120-step
prefix because the full replay match is missing. The timeout does not identify
the cause. [STE-4521](https://linear.app/sbobyn/issue/STE-4521/three-avbd-recover-the-three-incomplete-stability-trials-on-dawn)
tracks the missing evidence. The original results are retained without a retry.

**The detailed tables below are from Metal.** See the linked Vulkan data above
for its individual values. No cross-device identity or performance is implied.

### Ten-cube stack

A uses 10 mm margin, B uses 1 mm. The load multiplies the top cube's mass
and inertia. Floor and pair are maximum overlaps. Shift is the largest
horizontal displacement of any centre. Top is the top centre's largest vertical
excursion. Last speed is the peak over the last second, here and below.

| Load | Margin | Floor (mm) | Pair (mm) | Shift (mm) | Top (mm) | Last speed (mm/s) | Verdict |
|---|---|---|---|---|---|---|---|
| 1× | A | 10.5398 | 10.5254 | 0.001 | 103.544 | 0.114 | **fail** floor, pair |
| 1× | B | 1.5368 | 1.5248 | 0.001 | 13.610 | 0.057 | pass |
| 10× | A | 11.3579 | 11.2427 | 0.002 | 109.845 | 0.172 | **fail** floor, pair |
| 10× | B | 2.2713 | 2.2298 | 0.002 | 19.985 | 0.057 | pass |
| 100× | A | 15.1561 | 15.0734 | 0.213 | 148.345 | 0.630 | **fail** floor, pair |
| 100× | B | 11.0917 | 11.4725 | 0.254 | 111.658 | 0.414 | **fail** floor, pair |
| 1000× | A | 208.7881 | 137.3005 | 28981.081 | 9172.450 | 1.460 | **fail** floor, pair, shift, top |
| 1000× | B | 690.0375 | 819.1976 | 34867.122 | 9171.380 | 1.958 | **fail** floor, pair, shift, top |

### Hanging chain

All four loads use A. Tip is the distance from the last link's initial centre.

| Load | Joint gap (mm) | Tip (mm) | Last speed (mm/s) | 50 mm guard | Verdict |
|---|---|---|---|---|---|
| 1× | 5.306 | 78.785 | 0.687 | pass | pass |
| 10× | 6.680 | 113.487 | 3.662 | pass | pass |
| 100× | 15.347 | 286.213 | 0.916 | pass | **fail** joint, tip |
| 1000× | 46.509 | 883.511 | 2.747 | pass | **fail** joint, tip |

### Columns and sphere pile

Depth percentages use the smallest dimension, including the thinner of
the two bodies in a pair. Q1 drift uses each body's smallest dimension.

| Scene | Steps | Margin | Floor (%) | Pair (%) | Drift (%) | Last speed (mm/s) | Verdict |
|---|---|---|---|---|---|---|---|
| Q1 | 600 | A | 1.05417 | 1.05271 | 10.360 | 0.172 | **fail** floor, pair, drift |
| Q1 | 600 | B | 0.15385 | 0.15258 | 1.366 | 0.114 | **fail** drift |
| Q2 | 120 | A | 0.83707 | 1.48614 | — | 22.419 | **fail** pair |
| Q2 | 600 | A | 1.08557 | 2.00623 | — | 0.779 | **fail** floor, pair |
| Q2 | 120 | B | 0.11882 | 0.26438 | — | 1.607 | pass |
| Q2 | 600 | B | 0.14784 | 0.26438 | — | 0.136 | pass |

On Metal the limiting pair in A is sphere 33 and wall 102. Its 500 mm
normalising dimension is the wall thickness, so C3 permits 5 mm. At step
120 the pair is 7.431 mm deep (1.48614%), close to the old 1.48604% on
another revision. At step 600 it is 10.031 mm deep (2.00623%). The deepest
pairs in metres at those same steps are 36/64 and 13/48. Looking only at
absolute depth would have missed the limiting wall.

At those exact steps and IDs, B gives 0.692 and 0.970 mm. The reductions
are 6.739 and 9.061 mm for a 9 mm change in margin. A's final peak is
0.031 mm beyond its nominal margin. B's own largest fraction occurs at
step 5 on 16/103 (1.322 mm). This comparison includes the whole change in
trajectory. It does not assign the remaining depth to a specific solver term.

### Thin wall

| Shape | CCD off, crossed | CCD on, stopped within all bounds |
| --- | --- | --- |
| Sphere | 9/9 | 9/9 |
| Cube | 9/9 | 9/9 |
| Capsule | 9/9 | 9/9 |

The deepest front-plane excursion with CCD was 10.00031 mm. Maximum outward
speed was 0.01583 m/s. All 27 protected shots set the
[grid reach flag](API.md#continuous-collision-first-slice-wc-12-2026-12-04-ste-3343) at least once. It describes the regular
grid walk. Large fixed walls are also checked directly. The verdict covers
this particular wall, speed range and approach.

### Step size

Rest is the last-second mean centre height and peak error is against 490 mm.
Amplitude kept compares the last three seconds with the release displacement.

| Hz | Rest (mm) | Peak error (mm) | Rebound (mm) | Period (s) | Joint gap (mm) | Amplitude kept | Verdict |
|---|---|---|---|---|---|---|---|
| 60 | 490.1097 | 0.1453 | 979.963 | 2.84172 | 0.00233 | 79.28% | pass |
| 120 | 490.0012 | 0.0021 | 979.948 | 2.84106 | 0.12831 | 89.02% | pass |
| 240 | 490.0000 | <0.0001 | 979.883 | 2.84149 | 0.38373 | 94.32% | pass |

| Spread | Measured | Limit | Verdict |
| --- | --- | --- | --- |
| Mean rest height | 0.10965 mm | 1 mm | pass |
| Rebound gap as a fraction of 980 mm | 0.00825% | 2% | pass |
| Period gap as a fraction of 2.84072 s | 0.02332% | 0.5% | pass |

The period barely changes. Amplitude retention varies by about 15 percentage
points, so similar periods do not imply equal damping at different rates.

### What to fix first

1. [Keep the loaded stack upright (STE-4516)](https://linear.app/sbobyn/issue/STE-4516/three-avbd-keep-a-ten-cube-stack-upright-under-a-100-to-1000-top-load). At 100× the stack
   still stands on Metal, yet both margins exceed the contact limits. At 1,000×
   the top travels over 9 m vertically and at least one centre moves over 28 m
   horizontally. Both arrangements eventually slow down enough to pass the
   final speed check. A speed check alone would miss the collapse. Trace the
   first loss of support under load before changing a solver parameter. The
   [earlier comparison](COMPARISON.md) also found difficulty with this stack.
2. [Reduce chain stretch (STE-4517)](https://linear.app/sbobyn/issue/STE-4517/three-avbd-limit-joint-stretch-and-tip-drift-in-a-heavily-loaded). At 1,000× a 46.5 mm peak
   gap on Metal passes the old 50 mm guard. The tip still moves 884 mm.
   The 10 mm joint and 200 mm tip limits both catch this at 100× and above.
3. [Control column compression (STE-4518)](https://linear.app/sbobyn/issue/STE-4518/three-avbd-limit-compression-and-settling-drift-in-ten-high-columns). The grid has ten
   contacts from the floor to the top of each column. Even 1 mm per contact
   uses up the entire 10 mm drift allowance. On Metal, B cuts the largest
   displacement from 103.60 to 13.66 mm, still over the limit. The same
   contact-depth issue appears in A at 1× and 10× in the single stack.
4. [Check the contact margin against shape size (STE-4519)](https://linear.app/sbobyn/issue/STE-4519/three-avbd-bound-relative-depth-where-a-sphere-pile-meets-a-thinner).
   A 10 mm rest overlap already consumes twice the 5 mm allowance at the
   sphere and wall. B passes the pile. Its much worse peak overlap in the
   1,000× stack rules out treating a smaller global margin as a general fix.

## Box support follow-up

**STE-4516 and STE-4518, 2027-01-01.** With [`gravityWarmStart`](API.md#weight-support-for-box-columns-opt-in--2027-01-01-ste-4516-and-ste-4518)
enabled, the 1,000 kg box stayed on the nine 1 kg boxes for all 600 steps
at both margins on Metal and Vulkan. The default remains off. The original
G7 results above and their JSON files still describe the default.

### Results with gravity warm start

Each device passed the eight stack cases (1×, 10×, 100× and 1,000× at both
margins), both direct controls and both Q1 grids. The values below are the
worst across those 12 cases. All kept full floor coverage. No supporting patch
disappeared or lost its positive reaction. At 1,000× the reaction directly
under the top box measured 10,000 N on the first and last steps.

| Peak over the traces | M4 Max, Metal | RTX 5080 Laptop, Vulkan | Limit |
| --- | ---: | ---: | ---: |
| Horizontal displacement in stacks (mm) | 0.0000701 | 0.0000322 | 50 |
| Vertical excursion of top box (mm) | 0 | 0 | 150 |
| Floor overlap (mm) | 0.0000299 | 0.0000299 | 10 |
| Pair overlap (mm) | 0.0000157 | 0.0000156 | 10 |
| Q1 centre displacement (mm) | 0 | 0 | 10 |
| Final-second speed (m/s) | 1.78 × 10⁻⁸ | 2.83 × 10⁻⁸ | 0.05 |

Zero means no change at the precision of the GPU body records. Both devices
ran the solver code at `1922d3ba`. The Vulkan regressions at `b8d40dfc`
used NVIDIA 617.42 and a hardware adapter. A focused trace completed the
1,000× A case on Vulkan. Its earlier G7 timeout remains in the table above.

### When support failed

The [trace](../tools/stack-load.ts) sums the normal forces projected onto up
at each original interface after each solve. It counts the contact points
separately. On M4 Max Metal, default settings, 1,000×, margin A, the load
needed 10,000 N and the floor needed to carry 10,090 N.

| Step | Points under load | Force under load (N) | Floor reaction (N) | Observation |
| ---: | ---: | ---: | ---: | --- |
| 1 | 4 | 15.2 | 53.0 | All ten four-point patches present |
| 9 | 4 | 1,833 | 1,888 | First overlap above 10 mm, top down 120.11 mm |
| 26 | 4 | 18,059 | 18,193 | First centre beyond 50 mm laterally, all 40 points still present |
| 32 | 4 | 21,909 | 22,072 | Peak force under load |
| 45 | 2 | 0 | 0 | First zero reaction |
| 48 | 0 | 0 | 0 | First missing patch |

The load is already falling before contact points disappear. At 1 mm the
reaction under it starts at 25.3 N. The first zero and missing patch are
again on steps 45 and 48. Set the same 1,000 kg body on the floor alone
and its first reaction is 9,640 N at A and 9,964 N at B. Its maximum drop
is 9.976 and 0.997 mm respectively. Both direct controls pass. With the
predictor both give 10,000 N to the nearest newton and zero measured drop.

### When support moves

A [regression](../tests-gpu/gravity-warm-start.gpu.test.ts) puts a frictionless
cube’s centre over the edge of a fixed box. In zero gravity move the base by
1/512 m in either direction, just under the 2 mm contact reuse tolerance.
Then stop it and apply 8 m/s² of gravity.

* Testing only the normal gap let the old edge hold up a box that overhung
  the base. With the centre 1.953 mm beyond the edge the box stayed at
  500 mm on the first loaded step. The ordinary solver reached 499.899 mm.
* Checking the full separation (`718d39e0`) removed that false support.
  It also left the old geometry in place when the base moved **under** the
  centre. In a longer Metal run that box fell too, at both margins.
* Updating the reference pose when a box stops lets collision detection
  clip the patch at its new edge. At both margins the boxes on the edge
  and 1.953 mm inside stayed at 500 mm. The box 1.953 mm outside tipped
  onto a lower floor. The test checks both horizontal axes in opposite
  allocation orders for 240 steps.

The test also slides the load instead of the base and explicitly reuses the
old patch for a substep. With `stickByForce`, the friction calculation can
align the two anchors by moving one beyond the edge of its box. The predictor
now checks the pressure centre against the extents of both boxes in their
own frames. In both orders, the overhanging load followed the ordinary solve
with either friction setting on that substep.

Checking every corner instead of the resultant (`756eaa18`) rejected the
ordinary stack. When clipping the 200 m floor against a 1 m box on Metal,
one local corner measured 0.50000316 m. The net load was centred. Reversing
the body order gave 0.5 m for every corner. The distinction matters even
on a 24 m floor, where a corner reached 0.50000095 m in a matching probe.

Refreshing contacts on every single-bit change in pose also disturbed the
100× stack. With the pressure centre check alone, the top dropped 99.65 mm
at A. The [reference update](../src/avbd3d/gpu/wgsl-gravity-warm-start.ts)
allows each box half the contact coincidence tolerance before re-clipping.
For a 1 m cube, that is 0.433 µm of translation and rotational travel combined.

### Moving across a corner

Moving both horizontal coordinates by 1/512 m exposes another failure.
With the centre just inside both edges, the unconstrained least-squares
fit asked the far corner to pull. Rejecting the whole patch let the box
fall at A. In six seconds on Metal its height went from 500 to −1,008 mm.
The new pass sets the unloaded point’s pressure to zero and solves for the
other three using triangle areas. It still rejects a centre outside the patch.

At both margins the 1 kg box on the corner and the box 1.953 mm inside
both edges stayed at 500 mm for six seconds. On the first loaded step the
normal forces summed to 8 N within 0.001 N. Neither horizontal moment
exceeded 0.001 N·m. With the centre 1.953 mm beyond both edges the box
tipped onto the lower floor.

A separate Metal sweep places the base at each of 49 offsets in the two
horizontal coordinates, with gravity along +x, −y and −z in turn. Each offset
combines two of 0, ±7/16, ±1/2 and ±9/16 m. At an exact edge a rotation of
order 10⁻¹¹ radians on the first step could give the triangle fit a negative
share on the next step. Rejecting the patch let centres drift up to 1.06 mm
in 12 steps. The pass now tries nonnegative shares normalized to sum to one
and accepts them only if the pressure centre stays within the existing
contact coincidence tolerance. All 75 loads inside or on the boundary stayed
within 0.01 mm for the sampled steps. All 72 outside began falling on step one.

### Column settlement

Q1 has ten columns on one floor. Each column has ten 1 kg boxes. Here are
the original Metal peaks in mm at each layer, over all columns and steps.
Drop measures motion from the authored centre. Closure measures drop minus
the simultaneous drop of the support immediately below it, including the
floor at layer 1. Peaks can occur on different steps. The overlap test still
uses the full oriented geometry.

| Layer | A drop | A closure | B drop | B closure |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.542 | 10.542 | 1.538 | 1.538 |
| 2 | 21.066 | 10.527 | 3.064 | 1.526 |
| 3 | 31.571 | 10.506 | 4.565 | 1.504 |
| 4 | 42.040 | 10.474 | 6.034 | 1.475 |
| 5 | 52.467 | 10.434 | 7.461 | 1.438 |
| 6 | 62.831 | 10.379 | 8.840 | 1.386 |
| 7 | 73.139 | 10.314 | 10.161 | 1.330 |
| 8 | 83.377 | 10.249 | 11.414 | 1.259 |
| 9 | 93.540 | 10.164 | 12.578 | 1.181 |
| 10 | 103.596 | 10.081 | 13.658 | 1.103 |

Lateral motion was zero at every layer. The 10 mm drift bound first failed
on step 8 at A and step 87 at B. The ten nominal overlaps account for
100 and 10 mm. The peak drops exceed those totals by 3.596 and 3.658 mm.
Even at B, where the floor and every pair pass, the bottom layers close
more than the top under their larger loads. With the option on, every
layer had zero measured drop, closure and lateral drift at both margins.
Vulkan gave the same first drift steps. Its original top drops were 103.596
and 13.659 mm. It also recorded zero movement in every layer with support on.

### Scope and reproduction

Use Node 25.2.1, Dawn 0.6.1 and the locked dependencies. The first command
runs the four mass ratios and a directly supported 1,000 kg body with both
margins, first off and then on. The second does the same for Q1. Append a
new JSON path for per-step poses, point counts, normal forces and the sums
of normal penalties.

```sh
node --experimental-transform-types --no-warnings tools/stack-trace.ts --compare
node --experimental-transform-types --no-warnings tools/stack-trace.ts --grid --compare
```

The [stack](../tests-gpu/gravity-warm-start.gpu.test.ts) and
[grid](../tests-gpu/column-settlement.gpu.test.ts) regressions reuse the G7
scenes, physical masses and inertia, ten iterations, 60 Hz, 600 steps and
untouched limits. The observer copies each step into a staging buffer and
maps 30 at a time. It checks the transient, the last 60 speeds, the first
and last support forces, finite states, rotations, overflow and clashes.
These targeted observations use one trajectory per case. The original
qualification includes a separate replay and wall-clock limit.

In a separate y-up World the box on a flat floor settles to 490.080 mm
after eight seconds on Metal with the option off and stays at 500 mm with
it on. The latter is outside the original step-size test's 490 ± 2 mm rest
target. Keep the default for that target. A three-box pile, a box on a
30° incline and a 200 m/s cube hitting a 20 mm wall with CCD followed
the same trajectories within 0.00001 per state component for the first
30 steps. The wall met the original 12-step impact criteria in both modes.

The Metal snapshot test also dropped a 16-particle cloth onto the same
floor as a loaded pair of boxes. Restoring just before the fall and simulating
60 more steps reproduced all recorded rigid poses, rigid velocities, cloth
positions and cloth velocities exactly. A World created with the option off
rejected that snapshot. Joint stretch, the sphere pile at A and support
through arbitrary branching contacts are outside this change.

## Suspended loads

**STE-4517, 2027-01-02.** The original [G7 hanging chain](#hanging-chain)
and its limits are unchanged. The [link trace](../tools/chain-load.ts)
reuses `chain-heavy` configuration A at 60 Hz, ten iterations, 600 steps.
It resolves the joint slots by their endpoints. Row 1 joins the stationary
support to the first link and row 20 carries the payload. Separation is
the distance between the two rotated anchors in world space. Tip travel
is the displacement of the last centre from its authored position.
Times below are one-based. The earliest step wins an exact tie on a link.

### The load arrives late

Metal controls on the M4 Max, in mm. The last column uses the maximum
linear speed over the final 60 steps in mm/s.

| End mass ratio | Peak gap | Link(s) | Step | Peak tip travel | Step | Gap at 600 | Final speed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1× | 5.306 | 3 | 9 | 78.785 | 9 | 0.950 | 0.687 |
| 10× | 6.680 | 3 | 11 | 113.487 | 12 | 0.969 | 3.662 |
| 100× | 15.347 | 16 | 19 | 286.213 | 19 | 1.980 | 0.916 |
| 1,000× | 46.509 | 16 and 20 | 34 | 883.511 | 33 | 4.837 | 2.747 |

At 100× the gap exceeds 10 mm on step 12 and tip travel exceeds 200 mm
on step 13. At 1,000× both cross on step 12. All twenty linear stiffnesses
are hard throughout. There is no prescribed elastic extension. The solver
has to build tension while gravity is already accelerating the payload.

| Step, 1,000× | Upper joint (N) | Last joint (N) | Tip drop (mm) |
|---:|---:|---:|---:|
| 1 | 0.67 | 0 | 2.78 |
| 5 | 7.27 | 0 | 41.66 |
| 12 | 64.49 | 55.17 | 213.8 |
| 20 | 391.13 | 374.62 | 531.6 |
| 34 | 1,169.7 | 1,145.1 | 880.9 |
| 60 | −94.67 | −135.32 | 348.3 |
| 600 | 407.54 | 399.90 | 93.71 |

The last joint needs 400 N from the start. The first needs 407.6 N
including the other nineteen 40 g links. A negative force above indicates
compression on the rebound. Sampling only after settling misses the peak
as well as the sign change.

### Joint reactions with gravity warm start

The M4 Max ran the full suite on Metal at `f0f47090` and the additional
world-anchor test at `cb683201`. The GeForce RTX 5080 Laptop ran the
chain tests at `cb683201` on Vulkan 1.4.351 with driver 617.42. Both
used the same solver code, Dawn `webgpu` 0.6.1 and Node 25.2.1 on
2027-01-02.

With support off, Vulkan reproduced both failures. The peak at 100×
matched Metal. At 1,000×, joint 20 alone reached 46.515 mm on step 34.
Tip travel peaked at 883.511 mm on step 33. Both lighter loads passed.

With support on, all four loads on both devices met the original 10 mm
gap, 200 mm travel and 50 mm/s speed limits. The largest gap was
0.00153 mm at joint 1 from the first step. This matches the rounding
error of the fixed support's 50.1 m centre in f32. Tip travel and
final-window speed were zero at the precision of the GPU records.

| End mass ratio | Upper joint at steps 1 and 600 (N) | Last joint target (N) |
|---:|---:|---:|
| 1× | 8.0000 | 0.4 |
| 10× | 11.6000 | 4.0 |
| 100× | 47.6000 | 40.0 |
| 1,000× | 407.6002 | 400.0 |

The tests check all twenty reactions against the weight below each
joint on both steps, with a 0.1% tolerance, and verify masses and
principal moments on every step.

### Motion and release

The [public World tests](../tests-gpu/chain-load.gpu.test.ts) turn gravity
to −Y, reverse alternate joint endpoints and use a pivot at 10 m. The
weight ratio stays at 1,000× unless stated otherwise. The following observations are from Metal.

* A sideways impulse of 40 N·s gave the 40 kg tip 0.9984 m/s. After 2 s
  it had travelled 1.383 m sideways and risen 40 mm. At 5 s it was 0.491 m
  past the centre on the way back. A six-link chain released at 0.4 radians
  matched the unmodified solver exactly at five samples over two seconds.
  A branch, a fixed joint and a breakable joint also left the first step
  untouched.
* Cutting at the top, middle or payload from rest left a maximum speed
  error below 0.00022 m/s over the first 12 steps, measured against zero
  above the cut and free fall below. When two loose links of 40 g and 120 g
  have gravity scales 0 and 2, the common acceleration is 15 m/s² and the
  internal reaction is 0.6 N. Both held with one iteration.
* Cutting while switching gravity off removed the old tension. Removing
  both the pivot and the payload joint left two weightless links at rest
  while the payload fell at 10 m/s². Leaving the old penalty on a resting
  cut had reduced lateral travel 90 steps after an impulse from
  163.5 mm to 36.6 mm. Capping the inherited penalty restored agreement
  with a fresh ten-link chain within 1 mm.
* A cut can restore collision before the links separate. At step 1 of the
  swing two points touched at an angle. At step 120 the links were clear.
  In both cases, restoring a saved swing and cutting at joint 19 immediately
  reduced the top reaction to the weight of the remaining 18 links within
  the test band of 5 to 10 N. Another Metal trace cut after 642 swing steps.
  The top reaction went from 410.24 to 7.30 N in one step. The fastest
  remaining link reached 0.608 m/s in the next 94 steps. Retaining the
  old tension gave 3.52 m/s in the same interval.
* A world anchor held 64 links with one iteration. At 65 links, and with
  the separate `inertial-hard` policy on a six-link chain, first-step
  speeds and joint force magnitudes matched the default exactly.
* One fixed body carried both a box and the hanging chain. Adding a
  hinge after the first step rebuilt the joint pipeline while a particle
  fell. The box and chain kept their separate 400 N and 407.6 N reactions.

On Vulkan the 40 N·s impulse gave the tip 0.9984 m/s at the first step,
1.383 m of sideways travel at 2 s and a position 0.491 m past centre at
5 s. The largest speed error across all three cuts from rest was
0.000227 m/s at the top cut. All 16 tests in the focused file passed
on Vulkan, including both world-anchor policies and the shared support.

The static balance estimate needs a single path to a stationary support.
Its allowance for a contact at a cut is limited to one interface. Multiple
simultaneous cuts with new contacts, swinging networks, negative gravity
scales and arbitrary off-axis loads have no such guarantee. The option
stays off by default.

### Reproduce the link trace

Run [chain-trace.ts](../tools/chain-trace.ts) with and without the
[gravity option](API.md#weight-support-for-ball-joints-opt-in--2027-01-02-ste-4517).
Append a new JSON path for per-step poses, forces, penalties and anchor
gaps. A trace checks the mass and principal moments of each body against
the f32 values of the original input, validates finite states and
quaternions and rejects colour clashes or overflow. It maps copies every
30 steps without feeding the measurements back into the solve.

```sh
node --experimental-transform-types --no-warnings tools/chain-trace.ts
node --experimental-transform-types --no-warnings tools/chain-trace.ts --support
```

These are targeted trajectories. The separate replay and time budget of
the original G7 qualification remain in the dated results above.
