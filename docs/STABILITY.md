# WebGPU stability checks (STE-3334, G7)

[Results](#results-on-january-1-2027) · [Open failures](#what-to-fix-first) ·
[Run the suite](#reproduce-the-measurements)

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
