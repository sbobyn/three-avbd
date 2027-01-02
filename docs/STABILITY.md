# WebGPU stability checks (STE-3334, G7)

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

The [original plan](https://github.com/sbobyn/three-avbd/blob/d9802bbfd2020bb7d7c7afffddaf3813eed5bd8c/docs/STABILITY.md)
specified fixed storage for every World. That combination cannot run the bounce
test. [World.addSphere](../src/lib/world.ts) refuses nonzero restitution with fixed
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
Every completed trial checked all of its counters and the final replay match.
