# Backend contract and harness — design proposal, 2026-12-02, STE-3648

Status: **direction and the five decisions below approved by Steven on 2026-12-02; not yet
implemented.** Source inspected: `main`
at `144e63d`. It is milestone 4 of the [target architecture](API.md#target-architecture--2026-12-01-ste-3648-plan-not-yet-implemented)
and builds on the [scene spec](SCENE_SPEC.md).

## What exists today

Three interfaces each wrap "something that steps a scene", and none is shared.

| Interface | Used by | Mixes in |
|---|---|---|
| `Sim3D` (`src/avbd3d/sim.ts`) | 3D playground; implemented by the CPU reference and the GPU solver | Stepping, pose reads, visuals, cloth and rope views, picking, dragging, shooting, debug geometry |
| `Sim2D` (`src/avbd2d/sim.ts`) | 2D playground; three CPU backends and the GPU solver | Stepping, pose reads, picking, dragging, debug geometry |
| `Adapter` (`src/comparison/adapters.ts`) | Rapier comparison and qualification; AVBD and Rapier | Stepping, async completion, snapshot, inspection, contact events, raycasts |

The measuring code is likewise spread out: the comparison runner, the bench cases, and the
14 one-off scripts listed in the [inventory](ARCHITECTURE_INVENTORY.md#2-scripts-29) each
time and sample a scene their own way.

## Proposal

**One `Backend` interface, small and data-only.** Everything else becomes an optional
capability the caller asks for.

- `create(spec, settings, host)` builds a backend from a scene spec. `host` supplies the
  `GPUDevice` when one is needed; a backend never creates a device or a renderer.
- `step()` advances one fixed step. `complete()` resolves when submitted GPU work is done
  (a no-op on CPU backends), so timing is honest on both.
- `snapshot()` returns poses and velocities in the spec's body order, whatever order the
  backend stores them in.
- `spawned(step)` is handled by the harness from the spec's spawns, not by each backend.
- `dispose()` releases everything it created.
- Capabilities, each optional and discovered by name: `contacts` (counts and depths),
  `raycast`, `counters` (solver counters), `profile` (per-phase GPU time), `buffers` (the
  GPU buffer descriptor from the contracts work, for zero-copy rendering).

Backends to write first: AVBD GPU, AVBD CPU reference (3D and 2D), Rapier. Each is an adapter
in the harness. None of this is exported from the package.

**Interaction is not part of the backend.** Picking, dragging and shooting move into a
separate playground-side helper that uses `raycast` and the public body commands. This is also
the piece the interaction audit found missing from the public API (no public pick or drag),
so the helper is written once and can later be published.

**One `Trial` record.** A trial is scene spec hash + backend + settings + metric + device
facts + source revision, with its samples. The comparison report, the bench report and each
script's output become trials with different metrics. Existing report schemas keep being
written until their consumers (results page, qualification rows) move over.

## Migration

1. Add the interface and the three AVBD and Rapier adapters beside the existing code, with a
   test that each adapter's snapshot matches the interface it wraps.
2. Move the comparison runner onto it. Reports keep their current schema and both hashes.
3. Move the bench cases onto it.
4. Fold the 14 scripts in as trial definitions, a few per PR, deleting each script as its
   trial reproduces a recorded result.
5. Move the playground onto backend + interaction helper, and remove `Sim3D` and `Sim2D`.

Each step is behaviour-neutral with the full gate. Step 4 deletes files, so each deletion
PR lists what it removes.

## Decisions (approved 2026-12-02)

| Decision | Approved answer |
|---|---|
| Interaction (pick, drag, shoot) inside the backend, or a separate helper | **Separate helper.** It keeps the backend small and produces the public pick/drag helper the audit found missing |
| Keep writing the current comparison and bench report schemas during migration | **Yes.** Dated records and the results page keep working; the trial record is added beside them |
| Delete each one-off script once its trial reproduces a recorded result | **Yes, per PR, listed.** This is the script cleanup; without deletion the scripts just gain a second copy |
| Rapier stays a dev-only dependency used only by a harness adapter | **Yes.** It matches the decision that other engines are not in the library |
| Order: comparison, then bench, then scripts, then playground | **Yes.** The playground is the largest and benefits from the helper being proven first |

## Decisions (approved 2026-12-03)

These revise migration step 5 ("remove `Sim3D` and `Sim2D`") for the 3D playground.

| Decision | Approved answer |
|---|---|
| Should backends gain live settings, growable storage and HUD stats, so the playground can run on them | **No.** Backends stay a fixed, repeatable-run contract. The playground keeps a thin live-view layer of its own (`Sim3D` shrinks rather than disappears), loads its scenes from specs, and uses the interaction helper |
| Cannonballs on the CPU reference path | **Spheres, as on the GPU path** (the CPU reference sim shot a box). An intended behaviour change of the CPU playground path |
| Startup cost of loading through a spec | **Accepted**, with the avoidable part removed: the looks come from the same build as the spec, not a second build |
| The 2D playground's solver menu | **Reference (CPU) and WebGPU only** (owner, 2026-12-03). The SoA CPU solvers (`soa-seq`, `soa-colored`) stay as test-only validation paths |

## Progress

- 2026-12-02: migration step 1. [`src/harness/backend.ts`](../src/harness/backend.ts) defines the
  `Backend` interface and four backends: `avbd-gpu-3d`, `avbd-ref-3d` (with SDF scenes),
  `avbd-ref-2d` and `rapier-3d`. Tests pin them to the code they will replace: the GPU and
  Rapier backends, built from a scene spec, match the comparison adapters bit for bit, and the
  reference backends match the reference solvers. The GPU backend also replays a spec's spawns.
  Capabilities so far: `counters` only. Nothing uses the backends yet; the comparison runner
  moves onto them next. Not covered: SDF scenes on the GPU backend, and a 2D GPU backend.
- 2026-12-02: migration step 2. The comparison's `createAdapter` is now a thin wrapper over the
  `avbd-gpu-3d` and `rapier-3d` backends, so each engine is constructed in one place. Backends
  gained the `contactEvents`, `raycast` and `bodySlots` capabilities and the host's `bodyBuffer`.
  Before the swap, the backends were checked against the old adapters on three cases per engine:
  snapshots, counters, contact-event counts, ray distances, settings and body slots were
  identical. The comparison pages, runner, report schema and tests are unchanged. A case's
  spec is converted once per scene object and reused, so report build times do not include it
  when the runner has already hashed the case.
- 2026-12-02: the trial record. [`src/harness/trial.ts`](../src/harness/trial.ts) defines a trial
  as plain data (scene id and options, backend id and settings, lead-in, steps, metrics) and
  `runTrial` returns a record with the scene's spec hash, the resolved backend settings, the
  host-reported environment and each metric's numbers. Metrics so far: `timing` (wall time per
  completed step), `final-state` (finite, fastest body, exact-repeat hash) and `counters`. One
  definition runs unchanged on the AVBD GPU, AVBD reference and Rapier backends. Nothing writes
  trial records to disk yet, and no script or report has been moved onto it.
- 2026-12-02: trial records on disk. [`src/harness/trial-file.ts`](../src/harness/trial-file.ts)
  gives a record its JSON text, a file name from the record alone (time, trial id, a hash of the
  definition, short revision, `-dirty` when the tree had changes) and a reader that checks every
  field; [`trial-write.ts`](../src/harness/trial-write.ts) writes a list of records and refuses to
  overwrite. `pnpm trials <set>` (or `--defs file.json`) runs definitions from Node:
  [`scripts/run-trials.ts`](../scripts/run-trials.ts) takes git provenance from
  `scripts/git-provenance.ts`, with the comparison reports' `dirty` and `gitProvenance` fields
  (now optional on the record's environment), and for a GPU backend the adapter, refusing
  fallback, software and unidentified adapters as the other diagnostic tools do. Records go to
  `trials/`, which is untracked: like the other reports, one is copied into `docs/data/` by
  hand to keep it. A number a run could not represent (NaN, infinity) is `null` in the file and
  NaN on reading. The comparison and bench report schemas are untouched, and no script has been
  folded or deleted yet.
- 2026-12-02: migration step 5, first part: the interaction helper (3D).
  [`src/harness/interaction.ts`](../src/harness/interaction.ts) picks, drags and shoots in any
  backend with the new `commands` capability (add a body, add/move/release a soft pull), which
  the two AVBD 3D backends now have. The GPU backend takes a `headroom` setting for bodies added
  while running (default 0: its storage and results are unchanged). Picking runs on the CPU over
  the backend's snapshot, dynamic boxes only, with the reference solver's arithmetic: it matches
  the playground's reference sim exactly and its GPU sim to round-off, and dragging and shooting
  through it step bit for bit as the reference sim does. It does not use the `raycast`
  capability, which hits static bodies too and reports distances only. Bodies added through
  `commands` and the spec's spawns are listed in creation order. The playground does not use the
  helper or the backends yet.

  Startup cost of loading through a spec, measured in Node on the dev machine (M4 Max, headless
  Dawn; medians of 4 runs, CPU work only unless stated). Brick Ring (110k): builder 95 ms;
  `spec()` 133 ms (builder plus snapshot), `looks()` 109 ms (a second build), reloading the
  spec into a reference solver 108 ms, so about +255 ms over the builder before the GPU solver
  is set up. For scale, setting up the GPU solver (timed until the queue is idle, no step):
  1.55 s through `createGpuSim3D`, 1.66 s through `avbdGpu3D.create` (which also reloads the
  spec, and sizes storage differently). Box Columns (100k): builder
  77 ms; `spec()` 93 ms, `looks()` 84 ms, reload 80 ms (about +180 ms). Not measured on the M1 or
  GTX 1080 targets.

  Still needed before the playground can run on backends: live solver settings (sliders change
  dt, iterations, gravity, wind and the rest between steps), storage the GPU sim sizes from the
  scene and grows (`capacity`, `adapt`), per-phase GPU timing, HUD stats (joints, contacts,
  kinetic energy, joint error and bend, colours), cutting the scene's cut joints, joint and
  contact debug geometry (CPU reference), drawing facts per body (size, shape, level, looks)
  and body-count changes for the renderer, the off-screen picture run that paints a scene, and
  any 2D equivalent (the 2D playground has three CPU solvers and a GPU solver; only the 2D
  reference has a backend).
- 2026-12-02: migration step 4, first script folded: `scripts/settling-trace.ts` is deleted.
  Checked against the review's list: a per-step series was needed (the `settling` metric, with the
  series kept in a new optional `series` field of the record, so schema 1 is unchanged and old
  records still read); jitter and the analytic-SDF collision were needed as scene options on every
  comparison scene (`jitter`, `jitterSeed`, `sdf`; defaults leave each scene and its hash as built).
  The `avbd-ref-3d` backend already took SDF scenes, so it needed no change. The trial set
  `settling-h1` lists the 20 runs of
  [`docs/data/settling-h1-2026-11-02.json`](data/settling-h1-2026-11-02.json); run on the dev machine
  (M4 Max, Node, CPU only, about 5 minutes) all 20 reproduce it: 24 of 24 numbers per run identical
  to the last bit and all 600 or 1200 per-step speeds equal at the file's 0.1 mm/s rounding. The CPU
  test `tests/harness-settling.test.ts` runs the 100-body reference and Rapier runs in full and the
  first steps of the SDF and hcp runs; the 1k and 10k piles and the full SDF runs were checked by
  hand only. No other script was changed.
- 2026-12-03: migration step 5, second part (3D playground), under the 2026-12-03 decisions.
  The playground loads every 3D scene from its spec and looks, made in one build
  (`sceneData3D` in [`src/avbd3d/sim.ts`](../src/avbd3d/sim.ts); the harness list's
  `withLooks()` uses it, replacing `looks()`, which built the scene a second time). Both live
  sims load from them: the CPU reference sim through `toReference3D` plus `applyLooks`, the GPU
  sim from that reference solver as before, replaying the spec's spawns instead of running the
  scene's emitter. A picture scene's off-screen run and its shown run share one build. Every
  playground scene converts; none keeps the builder path. Picking, dragging and shooting are
  written once in [`src/interaction/`](../src/interaction/interaction3d.ts) (moved from
  `src/harness/interaction.ts`, so the sims in `src/avbd3d/` do not import the harness): the
  sims and the backends each serve it as an `Interactive3D`, and the commands on each solver
  (`commands3d.ts`) are shared by sim and backend. Removed from `Sim3D`: `pick`, `addBox`,
  `addBall`, `startDrag`, `moveDrag`, `endDrag`, `dragBody`; added: `poses`, `poseLayout`,
  `pickables`, `commands` (the helper's view), `setVisual` (to paint a shot ball), and
  `isSphere` is no longer optional. The live settings, adaptive GPU storage, HUD stats, cuts,
  debug geometry and picture painting stay in the sims. The CPU reference sim now shoots a
  sphere (decision 2): a sphere's mass and inertia and drawn as a sphere, but the reference has
  no sphere collider, so it collides as its bounding cube (as any sphere does there).

  Tests: every CPU playground scene (and three at other options) loaded from its spec steps bit
  for bit for 150 steps as the builder's solver did, cuts and stats included, and is drawn the
  same; a spec with spawns replays as the emitter did for 300 steps on the reference. On the
  GPU (Dawn, M4 Max), 16 scenes (spheres, sails, cloth, ropes, labels, cuts, the two
  fixed-storage picture scenes, the painting's emitter to its last body at 1,820 steps) step bit
  for bit as the GPU sim built from the builder did, and are drawn the same. Picking matches
  the reference solver's pick exactly and the GPU sim's former pick to round-off; dragging and
  shooting a box step bit for bit as before on both, and the ball on the GPU.

  Startup, measured in Node on the dev machine (M4 Max; medians of 8 runs after a warm-up, CPU
  work only unless stated). Brick Ring (110k): builder about 100 ms; one build with spec and
  looks (`sceneData3D`) about 150 ms, of which the snapshot is about 25 ms and the looks about
  7 ms; loading it into a reference solver about 100 ms, so about +150 ms over the builder,
  down from +255 ms. Box Columns (100k): builder about 87 ms; `sceneData3D` 111 to 142 ms over
  two sessions; load about 90 ms (about +115 to +145 ms, down from +180 ms). Whole GPU sim set up
  until the queue is idle (Dawn on the M4 Max's Metal adapter, medians of 4): Brick Ring 2.19 s
  through the builder and 2.25 s through the spec; Box Columns 1.21 s and 1.19 s, within the
  run-to-run spread. Not measured on the M1 or GTX 1080 targets, and the playground was not
  opened in a browser for this change.
- 2026-12-03: the 2D playground's solver menu (STE-3648), under the decision above. The menu
  lists the reference and the WebGPU solver (`PLAYGROUND_BACKENDS` in
  [`src/avbd2d/sim.ts`](../src/avbd2d/sim.ts)); `?backend=` is read through `playgroundBackend`,
  so an old link naming `soa-seq` or `soa-colored` (or anything unknown) opens on the reference
  instead of throwing, and the page rewrites the URL as it loads. With no WebGPU device the
  playground now falls back to the reference (it fell back to `soa-colored`), takes the
  reference's demo defaults, and says so in its notice; a GPU-only scene still falls back to
  the default scene. Defaults per backend are as before: the reference gets `defaultParams`,
  the GPU solver `parallelParams`; only the `soa-seq` clause is gone. `src/avbd2d/soa/`,
  `createSim`'s SoA paths, `BACKENDS` and their tests and benchmark script are unchanged
  (test-only validation paths). Test: `playgroundBackend` and the menu list. Not run: the
  playground in a browser (the hands-on check is the owner's).
- 2026-12-03: the GPU backend runs version 2 specs (STE-3654, D1-4 of the
  [deformables design](DEFORMABLES_DESIGN.md#10-migration-as-small-prs)). `avbd-gpu-3d` takes a
  spec's particles (in the solver's particle region; the snapshot reports them after the bodies,
  as the reference backend does, and `bodyCount` counts them) and its `distance` and `attachment`
  elements; it still refuses `materials` and `targets` (moving targets are D1-6). A spec with
  particles has no `commands` (a body added after the particles would come after them in the
  reference's order) and its `bodySlots` are the rigid bodies'. `rapier-3d` refuses version 2 as
  before. Test: `tests-gpu/distance.gpu.test.ts` (one step within 6.2e-7 of the reference backend,
  61 steps within 1.6e-4 m).
- 2026-12-03: `avbd-gpu-3d` collides a spec's particles with its rigid bodies (STE-3654, D1-5):
  a particle is a sphere of its radius against boxes, spheres and hulls, never against another
  particle. The CPU reference has no sphere collision, so `avbd-reference-3d` and `avbd-gpu-3d`
  disagree on any spec where a particle touches a rigid body; specs where none does are
  unaffected. `contactEvents` counts rigid pairs only (the watch now covers every slot a pair
  can name, and particle slots are never watched), and `raycast` never hits a particle. Test:
  `tests-gpu/particle-collision.gpu.test.ts`.
- 2026-12-03: the GPU backend runs a spec's `targets` (STE-3654, D1-6 of the
  [deformables design](DEFORMABLES_DESIGN.md#4-kinematic-targets)): the solver gets one kinematic
  target per spec target (`maxTargets`), written once at the spec's pose, and each element with a
  `target` is linked to it (`linkTarget`), so `applyTargets` writes its world anchor on the GPU.
  Only `materials` are still refused (`avbd-gpu-3d: materials are not supported through the scene
  spec yet`). Test: `tests-gpu/targets.gpu.test.ts` (a turned target holding a particle, a
  world-point distance element and a box corner: one step within 4.2e-7 of the reference backend).
  The `tests/scene-spec-v2.test.ts` and `tests-gpu/distance.gpu.test.ts` assertions that expected
  targets to be refused now expect them to load.
- 2026-12-03 (STE-3655, D2-7): the `avbd-world-3d` backend ([`backend.ts`](../src/harness/backend.ts))
  builds a scene spec into a `World` ([`src/scene/world3d.ts`](../src/scene/world3d.ts)) and steps it
  on the spec's track clock; it runs version 3 features (tracks, groups, pins, skins, drives,
  `particleContactDistance`) that `avbd-gpu-3d` (built from the reference) refuses. Needs a `device`;
  settings `dt` and `iterations` only (anything else is `unknown setting`); a host `bodyBuffer` is
  refused; capability `counters`. State is 13 numbers per body then per particle. `avbd-gpu-3d` and
  `rapier-3d` refuse version 3 features they cannot run, naming the entry.
