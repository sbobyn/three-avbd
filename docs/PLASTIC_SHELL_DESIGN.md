# Plastic shell design note (D9)

2026-12-04, STE-3664 (with STE-3753 results). A design note, not a change: nothing here is built.

**Sources.** three-avbd at `origin/main` `fc4d40b`; line numbers below are at that commit. three-destruction was
read, not edited, at `origin/main` `aaf77bb`: `packages/destruction/src/avbd/vehicle.ts` (frame-rail thresholds),
`packages/destruction/src/avbd/engine.ts` (step and readback) and `docs/status.md` (the API entry for the torque
thresholds). Earlier for STE-3753: their standalone repro, used as data and not copied (see FINDINGS 2026-12-04, "A
plastic joint gains energy when its torque arm is large"). Measurements are on the M4 Max only, in the CPU reference,
with scratch probes that are not committed. The GPU runs the same dual update (cited below); it was not measured for
this note.

**The question** (three-destruction lead). Their car's frame rails and panel hinges move onto fixed joints with
`yieldTorque`, `breakBend` and a pull `breakForce`. They want a visible bend before a tear. Today a frame goes from
holding to torn within one readback, with 0.13 rad of bend at most.

## What a plastic fixed joint does today

- **Yield.** The joint's angle lock is a hard row with force F = K·C + λ on the error C = L·2vec(Δq), where
  L = |size_a + size_b|² is its torque arm (`src/avbd3d/ref/forces.ts:167`). In the dual update, a joint whose
  |λ_ang| passes `yield` (short of fracture) moves its rest to the bodies' current turn, clears the step's reference
  error and cuts λ back to `yield` (`forces.ts:316-331`). On the GPU the same happens in the joint dual
  (`src/avbd3d/gpu/wgsl-solve.ts:1197-1219`, rest written back at `:1247-1250`; the yield word is
  `J_YIELD`, `src/avbd3d/gpu/layout.ts:104`). The joint is perfectly plastic: it carries no more than the yield while
  it gives, and keeps the bend when unloaded.
- **The primal is not bounded.** The force the body solve sees is K·C + λ with no cap (`forces.ts:284-291`,
  `wgsl-solve.ts:836-842`). Only λ is capped, in the dual. This is the root of STE-3753 (below).
- **breakBend** is tested only in an iteration where the joint yields: the turn from the rest it started with
  past the limit breaks it (`forces.ts:340-352`; GPU `wgsl-solve.ts:1227-1232`, the limit in `J_BREAK_BEND`,
  `layout.ts:110`).
- **Pull.** `fracturePull` breaks on |λ_lin| in newtons (`forces.ts:110`, `:344`); on the GPU an opt-in module
  variant reads `J_PULL` (`layout.ts:118`, `src/avbd3d/gpu/wgsl-joint-pull.ts`).
- **The World options**: `yieldTorque`, `breakBend` and `breakForce` with `breakOnPull`
  (`src/lib/world.ts:508-581`). The solver's `JointSpec`: `yield`, `breakBend`, `yieldTorque`, `breakPull`
  (`src/avbd3d/gpu/solver.ts:220-248`).
- **When the host learns of a break.** The break is decided on the GPU, inside the step, in the dual update of the
  iteration that crosses the threshold. The host only *sees* it at a readback: `World.read` reads the joints when any
  can break or yield (`world.ts:5164-5166`), and `Joint.bend` (`:1380`), `Joint.broken` (`:1473`) and `onBreak`
  (`:3142-3143`) report what that readback held. three-destruction's engine submits a step and a readback when none
  is in flight, so what it draws is a step or two old (`engine.ts:259-260`, `:533`, and `take()`, `:548-571`,
  which returns the joints a snapshot saw break).

So one suggestion in the question, "break decided on the GPU within the step instead of at a readback", is already
how it works. The readback is only when the host finds out.

## What a shell of rigid panels joined by yielding fixed joints can and cannot do

**Can do:**
- Hold rigid up to a torque.
- Bend for good at the seams past it, and keep the bend once unloaded.
- Tear at a bend limit or on a pull, each in its own unit.

**Cannot do:**
- **Bend between seams.** A panel is one rigid body, so all bending is at its joints.
- **Store elastic spring-back.** Below the yield the lock is rigid. The only "give" below it is the slack start
  (below), which is an artifact.
- **Harden.** The yield is a constant: the 10th degree of bend costs what the first did.
- **Depend on rate.** The yield does not change with how fast the joint bends.
- **Hold back energy at a large torque arm.** A sustained overload on a joint whose arm is large next to its bodies
  can gain energy and spin (STE-3753).
- **Run the same in different units.** The penalty floor and ramps are absolute numbers, so a scene in kilograms
  and the same scene in tonnes are different runs (`PENALTY_MIN` 1, `src/avbd3d/ref/body.ts:8`; `betaLin` 1e4 and
  `betaAng` 100, `src/avbd3d/ref/solver.ts:78-79`). In `scripts/plastic-yield-energy.ts`'s beam, held by a yield
  1.25 times its weight torque, the joint still gives 0.007 / 0.022 rad in tonnes and 0.29 / 0.63 rad in kilograms
  (the 1.2 / 0.1 m wall). The sudden overload and the hit happen to agree in both units to 3 decimals.
  - Correction 2026-12-04 (STE-3753): the sentence above is wrong. The script used for it had no units switch, so
    both runs were in tonnes. In kilograms (`UNITS=kg scripts/plastic-yield-energy.ts`) the sudden overload bends
    1.255 / 1.376 rad (tonnes 3.138 / 1.134) and the hits 0.251-0.385 rad (tonnes 0.293-0.464).

## Why the bend before a tear is small

Measured with a scratch probe in the reference: a 0.8 × 1.2 m × 3 cm panel (20.2 kg, I ≈ 9.7 kg·m² about its
hinge line) welded along an edge. Yield 200 N·m, `breakBend` 0.6 rad, pull 5000 N, no gravity, 60 Hz steps,
10 iterations. The panel is hit to spin about the hinge at ω0.

| ω0 (rad/s) | outcome | most bend in one step | ω0·dt |
|---|---|---|---|
| 2 | holds, 0.055 rad | 0.018 | 0.033 |
| 5 | holds, 0.528 rad | 0.066 | 0.083 |
| 10 | torn by the bend at step 5 | 0.148 | 0.167 |
| 20 | torn by the bend at step 3 | 0.311 | 0.333 |
| 40 | torn by the bend at step 1 | 0.612 | 0.667 |

Three things limit the bend before a tear.

1. **Per step, a joint bends about what its body turns in a step: ω·dt.** The bend is the rest following the pose.
   Within a step, the first iteration moves the panel by its inertial prediction while the joint's λ is still the
   warm start. At step 1 of the 20 rad/s hit, iteration 1 turned the panel 0.330 rad against 6 N·m. The dual then
   yields and puts the rest there. Later iterations pull the panel back only a little: the step ended at 0.311 rad.
2. **The energy decides whether it tears.** A perfectly plastic hinge stops at θ = ½Iω²/Y. At 5 rad/s that is
   0.61 rad; the probe stopped at 0.528. If that θ is past `breakBend`, the joint tears, and it does so after about
   breakBend/(ω·dt) steps: 5 steps at 10 rad/s, 1 step at 40 rad/s.
3. **The readback samples it.** With a readback a step or two old, a tear within 1 to 3 steps of the hit shows at
   most one intermediate bend, about one or two steps' worth of ω·dt.

So the visible range is the band of hit energies between "does not yield" and "tears": today that is
½Iω² up to Y·breakBend (here 120 J, ω0 < 5 rad/s). Above it, the time to tear is breakBend/(ω·dt) steps whatever
the yield. Their 0.13 rad at most is consistent with a rail whose hit energy is well above Y·breakBend.

## What would give a controllable plastic range

Two scratch variants of the yield were run in the same probe; neither is built. The yield is read in the dual
update each iteration, so each was a few lines.

**Hardening: yield = Y + H·bend.** This widens the band of hits that bend without tearing, to
½Iω² < Y·θb + H·θb²/2 (θb is the bend limit):

| H (N·m/rad) | 5 rad/s | 10 rad/s | 20 rad/s | 40 rad/s |
|---|---|---|---|---|
| 0 | holds 0.528 | torn, step 5 | torn, step 3 | torn, step 1 |
| 300 | holds 0.379 | torn, step 5 | torn, step 3 | torn, step 2 |
| 1000 | holds 0.266 | torn, step 6 | torn, step 3 | torn, step 2 |
| 3000 | holds 0.172 | holds 0.379 | torn, step 3 | torn, step 2 |

Hardening barely changes the bend per step (0.148 → 0.114 rad at 10 rad/s with H 3000), because that is set by
ω·dt in the first iteration. It decides *which* hits tear, not how fast.

**A rate term: yield = Y + c·(bend rate within the step).** At c = 300 N·m·s/rad a 10 rad/s hit holds at 0.432
and a 20 rad/s hit tears at step 4 instead of 3. But the joint then carries more torque (peak 2441 N·m against
200), and its pull rises toward the 5000 N threshold (4776 N). At c = 1000 the 20 rad/s hit tears by the pull
instead of the bend. A rate term moves load into the pull rows. It is harder to tune than hardening, and it is
not a material law a user can reason about.

**What does not help:**
- Moving the break decision to the GPU: it is already there.
- Capping the bend per step: the turn would go somewhere, into the pull rows or the neighbours.

**What would help the visible part:**
- A larger `breakBend` together with hardening, so a mid-energy hit bends over several readbacks instead of
  one step.
- Reading the joints every frame while a joint is yielding. `Joint.bend` already holds the bend at each readback.

## The smallest opt-in slice

**Hardening as one World-level number, compiled into the solve module as a constant.**
- `joints.hardening = h` (1/rad): a yielding fixed joint's yield is Y·(1 + h·bend). One ratio for every plastic
  joint keeps it out of the joint record. A fixed joint has no free persistent word left: rA.w is now the pull
  threshold `J_PULL`, and c0Lin.w is rewritten every step.
- The GPU dual already computes the bend from `restStart` when `breakBend` is set (`wgsl-solve.ts:1229-1231`). The
  variant computes it whenever the yield is finite, scales the yield word by (1 + h·bend), and changes nothing else.
- It is a rewrite of the joint dual, as `alignHinges` and the pull variant are, so the default modules stay
  byte-identical.
- The reference takes the same as an opt-in field.

It should not ship before STE-3753 is settled (below): hardening raises the torque a yielding joint carries, and
with it the torque arm's energy gain.

**Bounds a test would state** (proposed here; they are not measured against a build):
- **Default unchanged.** Without the option every module's text is unchanged and every existing plastic test
  passes as it is (`tests/joints.test.ts` breakBend, `SimStats3D.maxBend`, Plastic Beam).
- **h = 0 is the default** bit for bit.
- **The work balance.** In `scripts/plastic-yield-energy.ts`'s hit scene (6 substeps, where h = 0 bends within 2%
  of the work balance), a hit of energy E bends to the θ solving Y·θ + Y·h·θ²/2 = E within 5%.
- **Monotonic in h:** the bend at a given hit falls as h rises.
- **The tear threshold** (the smallest hit energy that tears at `breakBend` θb) is within 10% of
  Y·θb·(1 + h·θb/2).
- **GPU and reference agree** within 2e-5 rad over a seeded step, as other joint variants are compared.
- **Measured on the target hardware** before any performance claim.

## STE-3753: where the fix stands

**The report.** A plastic fixed joint with a large torque arm gains energy under a sustained overload. Coarse
substeps over-bend a hit. The cause is in FINDINGS 2026-12-04: the dual caps λ but the primal force K·C + λ is
unbounded, and with K·L² large next to I/dt² the iterate overshoots.

**A finer look, 2026-12-04 (reference):**
- In each substep of the load case, iterations 0 to 4 yield and move the rest forward.
- In iterations 5 to 9 the pose sits about 2e-5 rad behind that rest, so the dual *unloads* λ from the yield
  (0.785 kN·m) to 0.726.
- That weaker λ is the next substep's warm start, so its first iterate turns against too little torque. The
  difference repeats every substep.

**A design round in the reference only** (no GPU code). Option A was the opt-in `boundedYield`, now a WIP hold
branch. The hard bound for every candidate: with it forced on, every plastic and breaking test in
`tests/joints.test.ts` passes unchanged. Each candidate was also held to (a) a sustained overload stops at 1.131 ±
0.02 rad, (b) a hit bends 0.300 ± 0.015 rad at 3 and 6 substeps, (e) no growth over steps 300 to 600 and (f) a
ramped load starts the bend at 0.97 to 1.05 times the yield.

| Candidate | joints.test.ts forced on | (a) | (b) | (e) growth | (f) |
|---|---|---|---|---|---|
| A: clamp F to the yield, drop K | 3 fail: breakBend +0.0137 rad, maxBend 31.6°, Plastic Beam flails and tears | 1.129 / 1.134 | 0.292-0.298 | 0 | 0.9975 Y |
| 1: clamp only when converged at the bound (N = 1, 2, 3, 5, 8) | Plastic Beam medium tears its wall weld (clamp and stiff alternate, step 26) | met | 0.36-2.26 (N ≥ 5 is about off) | 0 | met |
| 2: clamp F, keep the secant K that reproduces the yield | 3 fail: breakBend +0.0122 rad, maxBend 31.3°, Plastic Beam medium tears at 90° | met | met | 0 | met |
| 3: a row that yielded in this step does not unload behind the rest it moved (the rest follows the pose, λ stays at the yield) | **all 19 pass** (maxBend 32.33°, breakBend +0.0028 / +0.0063 rad, Plastic Beam 0.25°, 23.5°, torn at 25 kg) | **1.128 / 1.134**, E rise 0.0022 / 0.0012 kJ | **0.292-0.297**, no rise | 0 | met |

With candidate 3 forced on in the reference, the whole CPU suite passes (1,360 of 1,360, 0 skipped). It changes
nothing for a joint that never yields, or that yields in every iteration of a step.

**What is still open:**
- **(c) Below the yield nothing gives.** Missed by every candidate and by the default alike: 7e-3 and 2e-2 rad at
  a yield of 1.25 times the load.
- **Held just above the load stays under 1e-4 rad.** Missed the same way: 0.077 to 0.18 rad at 1.02 times.
- **(i) The same scene in kilograms.** In kilograms candidate 3 bends the load 1.255 / 1.376 rad and hits
  0.25-0.385.

All three come from the slack start: new joint rows start at `PENALTY_MIN` and ramp, so a load falls for a few steps
first. Starting the pull rows at m/dt² and the angle rows at I/(dt²·L²) gives:
- **Alone, with no clamp:** (c) and held-below are exactly 0 in both units. But the overload runs away (3.10 to
  3.13 rad on both arms, in both units) and hits over-bend (0.46 to 0.75 at 3 substeps, 3.1 at 6). So the slack start
  cannot ship without a fix for the energy gain.
- **Plastic Beam:** passes alone; `maxBend` reads 32.18° (pin 33.2 ± 1).
- **With candidate 3:** (c), held-below, (e) and (f) are met in both units, but (a) is 1.35 / 1.39 rad and (b) 0.32 to
  0.38: a stiff start brings the primal overshoot back.
- **With candidate 3 and the angle start at 0.1·I/(dt²·L²)** (a scale tried after 1 failed, so a tuned number):
  (a) 1.125, (b) 0.293 to 0.297, (c) 0, kilograms and tonnes identical. Held-below is still 4.6e-4 to 4.8e-4 rad
  (bound 1e-4), and `maxBend` reads 31.6°.

`SimStats3D.maxBend`'s 33.2° pin is itself mostly the slack start. Its 10 kg load asks 429 N·m of a 442.8 N·m
yield, so it bends only because the beam falls before the joint catches it. A per-joint start scaled by the
joint's own bodies is also too soft for a chain: the wall weld carries the whole beam.

**For three-destruction until then.** The gain grows with K·L² next to the body's I/dt², that is with large bodies
on small ones. Smaller torque arms (smaller second bodies at the weld) and more substeps reduce it; neither
removes it.

**Not settled:**
- Candidate 3 on the GPU. It needs one per-joint "yielded in this step" bit that survives the iterations and is
  cleared at the step's warm start. Where that bit would live in the record is not checked.
- (g) `breakOnPull` forced on.
- (h) the collapse bench with a current scene: its fixed joints have no yields.
- Update 2026-12-04: candidate 3 is built as the opt-in `joints.holdYield` (GPU) and `Solver.holdYield` (reference);
  the bit is `c0Lin.w` of the fixed joint's record, and (g) passes (FINDINGS 2026-12-04 "Hold yield"). (c),
  held-below, (i) and (h) stay open.
- Update 2026-12-05 (STE-3755): a slack start predicted from statics on the joint graph was tried in the reference in three variants, and none met the bounds; parked (FINDINGS 2026-12-05 "Preloaded joints").
- Update 2026-12-05: (h) is a welded portal frame at World defaults (`tests-gpu/portal-frame.gpu.test.ts`); its sway
  bound is missed (0.181 against 0.200 ± 0.015 rad, the 1/60 s step) and recorded, and its other bounds are met.
  "The smallest opt-in slice" above is built as `joints.hardening` / `Solver.hardening`, used with `holdYield`; its
  bounds are met (FINDINGS 2026-12-05 "Hardening"). (c), held-below and (i) stay open (the slack start, STE-3755).
