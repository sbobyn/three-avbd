# Retaining contact gaps across dispatches · STE-3786

December 13, 2026. Local numerical experiment based on `59739a6a`.
No production solver or default changed.

For three sheets, retain their initial ordinates, one common displacement
and three relative corrections. The GPU writer advances the four f32
displacements and separately exports rounded world positions. A second
dispatch reads the stored values. For two moving sheets it evaluates
`(origin[j] − origin[i]) + (relative[j] − relative[i])`. For a stationary
first plane it adds the common displacement as well. The negative control
subtracts the two exported world positions instead.

The six original failure paths contain 192 stored updates over 12 sweeps
per case, with 24 to 48 updates per case. Each input is the f32 difference
between successive recorded split states. A 64-byte state per case carries
the coordinates, displacements, export and cursors across 48 submissions.
There are three storage bindings. Readback retains all 576 pair intervals.
The host checks every output word against the f32 CPU mirror, retained
positions against the original trajectories within 1 pm, at least 10% of
previous clearance, and the original 0.001 N residual screen. Force and
inertia evaluation use doubles on the host.

All six CPU mirror cases passed with retained storage. The worst residual
was 34.79 µN. All six absolute exports failed, reaching 0.2501 N.
The smallest retained gap was 49.804 µm. Maximum gap error relative to
the earlier double gap evaluation was 0.310 nm. This is a replay of
accepted displacements within one contact solve. It does not run Newton
updates on the GPU, establish multi-frame stability, or handle changing
neighbours, curved geometry or mesh contacts. Hardware acceptance is
separate. A failed word comparison must retain the raw buffer for review.

Local evidence lives in ignored trial storage. The source corpus
`ste-3786-relative/evidence.json` has SHA-256
`72c2a266c43da02e632aa7d7b8cee8f2617c9ee2601787d3b552c4a92ef5bbfc`.
A future engine trial should consume the retained gaps in the force
kernel before testing geometry transitions or exporting to a render buffer.

## Metal readback, December 13

The lead ran both variants on Apple Metal 3, nonfallback. The original
two-dispatch writer failed the exact mirror. Among 3,072 words, 206
differed across 182 records. All four displacement fields agreed at every
update. Errors comprised 15 exported position words, 12 exported-gap
words and 179 retained gaps, all for the closest pair (sheets 1 and 2).
Replaying the captured gaps in the host force evaluation failed all six
cases, peaking at 0.24996 N. Computing the two rounded sums
`origin[i] + relative[i]` before subtracting reproduced 173 of the 179
discrepancies. This is consistent with reassociation. It does not identify
the exact arithmetic selected by the compiler.

The second variant added two dispatches per update. The first stores
the local position sum and both gap differences separately in the
current output slot. The next reads those values, adds the origin to
the local sum and combines the two differences. Observation adds the
fixed-plane shift only after the combined gap has crossed storage.
This version passed the unchanged exact comparison on all 3,072 words,
including all 576 pair intervals. All six retained residuals passed and
all six absolute controls failed. The extra passes are a diagnostic
cost. Their throughput and portability remain untested.

Local report SHA-256 fingerprints:

- `metal-001.json` (failed) — `5d8ee3243cb3df8e119be43848071313fbb652192184369508b0e1d486016560`
- `metal-002.json` (passed) — `e1fccf21b4d9d11ccdbd025558754cbcbd1d5c00feecb7b3e9133e12dcf47ec9`
