# Three-sheet forces from retained gaps · STE-3786

December 13, 2026. Isolated experiment on source e2090fcd. See the
[storage replay](relative-storage.md) for the six source fixtures.

## Protocol

Supply only three initial signed separations, three goal offsets, a fixed-plane
flag and a solve mode per case. The solver begins with zero displacements.
Each of 48 submissions runs one invocation per case. Completed cases stop
writing. Three buffers hold the evolving split state, immutable parameters and
per-update records. No recorded trajectory is supplied to the device.

The kernel evaluates the piecewise barrier, subtracts the initial pressure and
adds the 90 N/m inertial term. The inner pressure difference uses
0.04 (gap − rest) / (gap × rest) to avoid subtracting nearly equal forces.
It solves for a common motion first, then either a coupled Newton correction
or one diagonal correction per free sheet. Summing the free equations removes
the stiff internal contact terms from the common-motion equation. This
substitution also avoids subtracting large diagonal products in the joint
solve. Each step limits closing motion to 90% of the old gap and backtracks
up to 25 times. Within 1% relative motion on the logarithmic branch, the
energy change uses a fourth-order expansion of log(1 + u). The host checks
the full energy independently.

Each of the 192 updates stores the relative and common displacements,
three measured gaps, accepted fraction, three free force components and step
stamp. A fixed plane has a zero observation in the first force component.
The host reconstructs positions and reevaluates the original barrier in
double precision. The input hash, raw GPU words, compilation messages and
per-case results are retained locally, including failed runs.

## Predeclared acceptance

- All stamps present, all records finite, plane fixed and positive clearances.
  Each reconstructed planar gap retains at least 10% of its previous value.
- At most 2 nm gap discrepancy, 0.001 N force discrepancy at any update
  and 1 nJ objective rise per update.
- Twelve sweeps, final position within 1 µm of the double reference.
  Both shader and host final residuals must meet the original 0.001 N screen.
- The prior absolute-f32 solve and rounding the new solution to absolute
  f32 must both fail the residual screen, as discriminating controls.

The host tests use the saved CPU trajectory to exercise the independent
checker. They do not verify the shader. This is one planar contact solve,
with known neighbours and fixed topology. It does not establish general
mesh collision, friction, multi-frame stability or runtime cost. No production
solver settings or data structures changed.

## CPU controls

Fresh solves from the packed starting gaps and target offsets use f32 storage
and observed forces with JS double intermediates. They are independent
diagnostics, not bit-exact WGSL emulation. The checker accepts all six
saved CPU solutions. For new solutions the line search matters.

| Energy difference estimate | Cases passing | Worst final host residual |
| --- | ---: | ---: |
| Subtract energies from rounded gaps and inertial errors | 4/6 | 8.03 mN |
| Use proposed inertial change and rounded gap differences | 5/6 | 4.27 mN |
| Use achieved displacement in both terms | 6/6 | 0.0281 mN |

The last variant subtracts the common and relative displacement records
separately before adding the increments. The gap increment then comes
from the two achieved motions. A correction smaller than one unit of the
rounded gap can still influence descent. The two WGSL variants compare
rounded gap differences against achieved displacement under identical
host acceptance criteria. The ignored local trial directory is
`trials/ste-3786-live`. The original CPU corpus is pinned by SHA-256
`72c2a266c43da02e632aa7d7b8cee8f2617c9ee2601787d3b552c4a92ef5bbfc`.

## Apple Metal results

The lead ran both kernels via Dawn on a nonfallback Apple metal-3 adapter.
CPU rechecking of the saved words reproduced both verdicts. All six host
tests passed. The fresh JS controls above round different intermediates
from WGSL, so their pass counts differ.

- Rounded differences passed five of six cases. Sequential approach failed
  at 1.08614 mN against the 1 mN limit.
- Achieved displacements passed all six cases. The largest final residual
  was 5.951 µN on the host and 3.856 µN on the GPU. Maximum force discrepancy
  across updates was 4.873 µN. Maximum gap discrepancy was 0.252 nm and
  final position error was below 0.181 nm. All six solutions failed after
  rounding the final world positions to absolute f32.

Report SHA-256 values in trial storage:

- `metal-001.json` — `321e94d35c62f23df06ada85e4b8bd77934890372ac2c9cd36b11cfee9a44ab6`
- `metal-002.json` — `158ed1bde399d9f2abad822d2674a00e98b9020016261b478953d84d85d55246`

## Reproduce the achieved-displacement run

From the repository root run `node --test tools/retained-contact/test.mjs`
and `node tools/retained-contact/run.mjs` to verify the CPU records. On the
qualified Apple Metal adapter run
`node tools/retained-contact/run.mjs --gpu new-report.json` with an unused
output path. The [fixture](../../tools/retained-contact/fixtures.json) retains
only the fields the checker needs from the original corpus pinned above.
The recorded path exercises the host checker. Only the initial conditions,
target offsets and mode flags enter the GPU solve.
