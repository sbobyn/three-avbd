# Direct primal (D1) and rigid primal skip (D2): measurements, 2026-12-03, STE-3690

Opt-in options `directPrimal` and `skipRigidPrimal` ([API](../API.md#dispatch-options-opt-in--2026-12-03-ste-3690),
design [§7](../SLEEPING_AND_DISPATCH_DESIGN.md#7-migration-as-small-prs)). **Apple M4 Max only**
(Metal 3, macOS 26.6.2), headless through Dawn (the `webgpu` package, Node 25.2.1); no browser.
**No claim is made for the M1, M1 Pro or GTX 1080**: the options stay opt-in until measured there.

Source measured: branch `ste-3690-direct-dispatch` at `7621da4` (on `main` `a1a6557`) with the
measurement script as committed; runs at 20:18–20:27 local time (2026-12-04 UTC in the JSON).
Command, three times in a row: `node --experimental-transform-types --no-warnings
scripts/direct-primal-bench.ts small,paper,deformable --bound --wait --json <file>`. Data:
[run 1](direct-primal-2026-12-03-run1.json), [run 2](direct-primal-2026-12-03-run2.json),
[run 3](direct-primal-2026-12-03-run3.json).

Method: per case one solver per variant, built from the same scene with the bench's adaptive
storage; the bench's lead-in (`readCounters` and `adapt` every 30 steps); a readback to arm the
direct counts; then 20 warm-up steps each and the repository's interleaved timing
(`src/avbd2d/gpu/timing.ts`: 3 rounds × 5 batches × 10 steps, queue drained per batch, median per
round, best round per variant), every solver firing a counters readback every 10 steps without
waiting for it, as World does. Then 10 isolated profiled steps each (GPU timestamps, one pass per
phase, median), one counted step each (`src/avbd3d/dispatch-count.ts`), and every variant's body,
joint and particle records compared word for word with the default solver's after the same number
of steps (220–310). No run overflowed or had a clashing colour at the end.

Before each case the script waited (up to 10 minutes) until no other GPU process (node: benches,
GPU tests) was running, and looked again after it. A `*` marks a run during which another agent's GPU
process was seen (run 1: Brick ring 9k, Jointed drop 34k, Hanging sheets 2.5k and 10k, seen
afterwards; run 3: Brick ring 110k, seen afterwards). Variants: `default` (neither option),
`direct` (`directPrimal`), `skipRigid` (`skipRigidPrimal`), `direct+skipRigid`, and, for
particle cases only, `direct, experiment bound`: a measurement-only variant that forces the
isolation experiment's over-provisioned count (design §2.4) for every colour, to test the 40k
explanation. Dispatch counts are structural and the same in all three runs (run 1's shown).
"GPU ms" is from the run with least other work (run 2 for every case, quiet throughout).

| Case | Variant | Dispatches (indirect) | Primal dispatches (indirect) | Primal workgroups | Wall ms/step, runs 1 / 2 / 3 | GPU ms (solve), run with least other work | Differing words |
|---|---|---|---|---|---|---|---|
| Wall smash 2k | default | 277 (234) | 220 (220) | 2550 | 2.67 / 2.63 / 2.57 | 2.10 (1.70) | 0 |
|  | direct | 277 (14) | 220 (0) | 2660 | 2.06 / 2.07 / 2.04 | 2.10 (1.70) | 0 |
| Chain mail 1.6k | default | 138 (94) | 80 (80) | 2010 | 1.08 / 1.06 / 1.05 | 0.98 (0.59) | 0 |
|  | direct | 138 (14) | 80 (0) | 2040 | 0.81 / 0.81 / 0.81 | 0.92 (0.52) | 0 |
| Brick ring 9k | default | 119 (60) | 52 (52) | 4584 | 1.48* / 1.49 / 1.50 | 1.44 (0.66) | 0 |
|  | direct | 119 (8) | 52 (0) | 4600 | 1.43* / 1.43 / 1.45 | 1.44 (0.66) | 0 |
| Brick gables 6.7k | default | 105 (46) | 39 (39) | 2526 | 0.81 / 0.80 / 0.80 | 0.72 (0.33) | 0 |
|  | direct | 105 (7) | 39 (0) | 2547 | 0.78 / 0.78 / 0.78 | 0.72 (0.33) | 0 |
| Jointed drop 6k | default | 299 (254) | 240 (240) | 7430 | 2.98 / 2.88 / 2.98 | 2.56 (1.90) | 0 |
|  | direct | 299 (14) | 240 (0) | 7550 | 2.57 / 2.57 / 2.58 | 2.49 (1.84) | 0 |
| Brick ring 110k | default | 121 (60) | 52 (52) | 21012 | 8.84 / 8.51 / 9.36* | 8.59 (4.78) | 0 |
|  | direct | 121 (8) | 52 (0) | 20864 | 8.79 / 8.44 / 9.50* | 8.72 (4.98) | 0 |
| Jointed drop 34k (71k joints) | default | 409 (364) | 350 (350) | 32850 | 5.97* / 5.94 / 5.82 | 5.90 (4.72) | 0 |
|  | direct | 409 (14) | 350 (0) | 30490 | 5.55* / 5.55 / 5.51 | 5.83 (4.52) | 0 |
| Hanging sheet 2.5k | default | 435 (394) | 380 (380) | 3110 | 4.23* / 4.25 / 3.82 | 1.57 (1.38) | 0 |
|  | direct | 435 (14) | 380 (0) | 3390 | 1.61* / 1.61 / 1.62 | 1.51 (1.31) | 0 |
|  | skipRigid | 245 (204) | 190 (190) | 3110 | 2.22* / 2.26 / 2.05 | 1.18 (0.98) | 0 |
|  | direct+skipRigid | 245 (14) | 190 (0) | 3200 | 1.13* / 1.13 / 1.14 | 1.11 (0.92) | 0 |
|  | direct, experiment bound | 435 (14) | 380 (0) | 118940 | 1.79* / 1.79 / 1.82 | 1.70 (1.51) | 0 |
| Hanging sheet 10k | default | 435 (394) | 380 (380) | 12420 | 4.22* / 4.18 / 3.79 | 1.97 (1.70) | 0 |
|  | direct | 435 (14) | 380 (0) | 12690 | 2.01* / 2.01 / 1.95 | 1.90 (1.64) | 0 |
|  | skipRigid | 245 (204) | 190 (190) | 12420 | 2.19* / 2.23 / 2.06 | 1.57 (1.31) | 0 |
|  | direct+skipRigid | 245 (14) | 190 (0) | 12500 | 1.51* / 1.48 / 1.50 | 1.44 (1.18) | 0 |
|  | direct, experiment bound | 435 (14) | 380 (0) | 237880 | 2.46* / 2.40 / 2.37 | 2.29 (2.10) | 0 |
| Hanging sheet 40k | default | 435 (394) | 380 (380) | 30030 | 4.92 / 4.95 / 5.16 | 4.65 (4.00) | 0 |
|  | direct | 435 (14) | 380 (0) | 30300 | 4.58 / 4.56 / 4.69 | 4.65 (4.00) | 0 |
|  | skipRigid | 245 (204) | 190 (190) | 30030 | 4.31 / 4.35 / 4.41 | 4.13 (3.54) | 0 |
|  | direct+skipRigid | 245 (14) | 190 (0) | 30110 | 4.04 / 3.96 / 4.16 | 4.00 (3.47) | 0 |
|  | direct, experiment bound | 435 (14) | 380 (0) | 778240 | 6.22 / 6.15 / 6.25 | 6.29 (5.70) | 0 |
| Draped sheet 10k | default | 435 (394) | 380 (380) | 12560 | 4.26 / 4.04 / 3.95 | 2.16 (1.84) | 0 |
|  | direct | 435 (14) | 380 (0) | 12830 | 2.19 / 2.19 / 2.15 | 2.03 (1.77) | 0 |
|  | skipRigid | 245 (204) | 190 (190) | 12560 | 2.21 / 2.19 / 2.14 | 1.70 (1.38) | 0 |
|  | direct+skipRigid | 245 (14) | 190 (0) | 12640 | 1.67 / 1.68 / 1.64 | 1.57 (1.25) | 0 |
|  | direct, experiment bound | 435 (14) | 380 (0) | 237880 | 2.58 / 2.58 / 2.53 | 2.49 (2.16) | 0 |
| Loaded sheet 10k + 2.6k boxes | default | 435 (394) | 380 (380) | 15310 | 5.48 / 5.46 / 5.47 | 5.24 (3.74) | 0 |
|  | direct | 435 (14) | 380 (0) | 15450 | 5.06 / 5.07 / 5.00 | 5.18 (3.67) | 0 |
|  | skipRigid | 435 (394) | 380 (380) | 15310 | 5.52 / 5.52 / 5.49 | 5.24 (3.74) | 0 |
|  | direct+skipRigid | 435 (14) | 380 (0) | 15450 | 5.04 / 5.01 / 5.03 | 5.18 (3.60) | 0 |
|  | direct, experiment bound | 435 (14) | 380 (0) | 298680 | 5.32 / 5.21 / 5.34 | 5.44 (3.87) | 0 |
| Flag 1.5k on a jointed pole | default | 436 (394) | 380 (380) | 1960 | 4.24 / 4.39 / 4.59 | 2.16 (1.84) | 0 |
|  | direct | 436 (14) | 380 (0) | 2190 | 1.97 / 2.00 / 2.02 | 2.03 (1.70) | 0 |
|  | skipRigid | 436 (394) | 380 (380) | 1960 | 4.29 / 4.27 / 4.22 | 2.16 (1.84) | 0 |
|  | direct+skipRigid | 436 (14) | 380 (0) | 2190 | 1.99 / 2.00 / 2.00 | 2.03 (1.70) | 0 |

## Reading it

- **Bit-identity:** 0 differing words in every case, variant and run, including the
  over-provisioned variant. Default wall times agree with the bench's (design §1.3) within 15%.
- **D1 saves host and Dawn time, not GPU time.** It removes 39–380 indirect dispatches per step
  (all primal ones; the 14 left are collision, adjacency and dual). The GPU time per step is the
  same within 6% with and without it, while wall time falls toward the GPU time: the 2.5k sheet
  from 3.8–4.3 to 1.6 ms, the 10k sheets from 3.8–4.3 to 2.0–2.2 ms, the flag from 4.2–4.6 to
  2.0 ms, jointed drop 6k from 2.9–3.0 to 2.6 ms, wall smash from 2.6 to 2.1 ms, jointed drop 34k
  from 5.8–6.0 to 5.5 ms. Where the step is already GPU-bound it is neutral: brick ring 110k
  (8.5–8.8 vs 8.4–8.8 ms quiet), brick gables, brick ring 9k (within 4%). No case got slower
  beyond the run-to-run spread; the one apparent exception (110k run 3, 9.50 vs 9.36 ms) overlapped
  another agent's work.
- **D2** removes the 190 rigid primal dispatches per step of a cloth scene (no rigid body with
  mass), which also launch nothing on the GPU but cost it time: GPU 1.57 → 1.18 ms (2.5k sheet),
  4.65 → 4.13 ms (40k). With D1 as well: 2.5k sheet 1.13 ms, 10k sheets 1.5–1.7 ms, 40k 4.0 ms. It
  correctly changes nothing in the loaded sheet (boxes with mass) and the flag (jointed pole).
- **The 40k sheet (why the experiment was slower).** Its GPU time rose from 4.65 to 6.29 ms when
  every colour was given the experiment's bound (778,240 workgroups per step instead of 30,300,
  each extra one reading its colour's size and exiting), and its wall time with it (4.9–5.2 →
  6.2 ms), as in design §2.4 (5.4–5.7 → 8.1–8.8 ms there, with other GPU work). At 40k the step is
  GPU-bound (wall ≈ GPU time), so launching 25× the workgroups shows, and the dispatch saving
  cannot. With counts from the readback (30,300 workgroups, the indirect count plus at most one
  idle workgroup per empty colour) D1 is 4.6–4.7 ms against 4.9–5.2. So the cause was
  over-provisioning, and per-colour counts fix it; no size rule is needed. Ruled out: the direct
  kernel itself being slower (GPU solve time 4.00 ms with both), clashes (none), overflow (none).
- **Skipping dispatches known to launch nothing (design §3).** D2 is the exact case. The other
  candidates, colours empty at the last readback (spare colours and the cloth's empty middle
  colours, about 80–95 particle dispatches per step), are not provably empty until the next
  readback (a colour can gain bodies at any step), so they are not skipped: D1 gives each one
  workgroup that exits. What skipping them could still save is bounded by their direct cost,
  about 0.7 µs each (design §2.1) plus one idle workgroup: under 0.1 ms per step. Not built.

## Recommended default, once measured on the target hardware

Turn both on by default only if the M1 and GTX 1080 (in Chrome) show the same pattern: a large
saving where indirect validation dominates and no regression where the GPU does. D2 is exact and
host-only, so it is the safer first candidate; D1 needs the micro-benchmark of design §2.7 there
first, because its value is the indirect validation cost, which those devices may not share.

## After merging `main` (2026-12-03)

The branch then merged `main` at `c99301b` (capsules, island labels, the contact overflow guard,
skinned pins; none touches the solve stage or the primal kernels). One more pass of the same
command (without `--bound`) on the merged source: every variant of all 13 cases again bit-identical
to the default after 220–310 steps, no overflow. Its timings are not used: several default rows
read 1.5–3× the three runs above (wall smash 6.3 ms, brick ring 110k 25 ms), which points to GPU
load that the process check did not see.
