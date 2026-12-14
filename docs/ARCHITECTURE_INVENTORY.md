# Architecture inventory

## Package boundaries on December 14, 2026

At `a6170608`, following relative imports and package aliases from all six
entry points reached 196 source modules including type dependencies. The scan
used TypeScript's `preProcessFile` on tracked sources. These counts describe
dependencies, not runtime bundle sizes or tree shaking.

```mermaid
flowchart LR
  Consumer --> World
  Consumer --> Cook[Offline cooking]
  World <--> Scene[Scene description and loading]
  World --> GPU[3D GPU solver]
  World --> CPU[CPU geometry and reference helpers]
  Cook --> CPU
  GPU --> Hull[Three.js convex hull support]
  Examples --> World
  Comparison --> Rapier
```

The package graph excludes examples, comparison adapters, Rapier, 2D reference
code and test harnesses. The GPU directory no longer imports the public library.
Its `sdf-supports.ts` still uses Three.js and the ConvexHull addon.

Priorities for the next structural changes, in order:

1. Keep buffer ownership and failure cleanup explicit as features move out of
   the [World façade](audits/world-boundaries-20261212.md) and GPU solver.
   Both files exceed 6,000 lines. Extract one resource lifetime at a time
   and verify disposal and slot reuse before moving another.
2. Break the runtime cycle between `scene/world3d.ts` and `lib/world.ts`
   by separating the scene description from the factory that constructs a World.
3. Keep the faithful 2D oracle separate from reusable 3D CPU geometry.
   A directory named `ref` alone does not establish reference equivalence.

## Historical inventory — 2026-12-01, STE-3648

Source: `main` at `f3d8c48cc640b8f29899e43c5655a90cebfbb4d8`. Read-only inspection; nothing was
run except an import scan. This supports the [target architecture](API.md#target-architecture--2026-12-01-ste-3648-plan-not-yet-implemented).
**Dispositions below are proposals. Nothing is moved or removed until Steven approves the list.**

## 1. Import graph today

Counts are import statements between directories (relative imports, plus `three` and Rapier).

| From | Imports that break the target layering |
|---|---|
| `src/avbd3d/gpu` | `src/lib` (4): core imports the public layer. `three` (2): `sdf-supports.ts` uses `Vector3` and the `ConvexHull` addon |
| `src/avbd3d/gpu` | `src/avbd2d/gpu` (5): shared GPU helpers live in the 2D directory |
| `src/avbd3d/ref` | `three` (1): type-only `BufferGeometry` in `sdf/bake.ts` |
| `src/avbd3d` (root files) | `avbd3d/gpu` (3) while `avbd3d/gpu` imports them back (5): a cycle through `sim.ts`, scenes and visuals |
| `src/lib` | `avbd3d/ref` (13): the public `World` is built on the CPU reference classes |
| `src/ui` | `avbd2d` (1), `avbd3d` (1): UI imports solver directories |
| `src/comparison` | `app3d` (1) |
| `examples` | `comparison` (7), `scripts` (1) |
| `scripts` | `tests-gpu` (5), `sdf-released` (18) |
| `tests` | `examples` (9), `scripts` (3), `tools` (5) |

Update 2026-12-02 (table above is the 2026-12-01 measurement): the `src/avbd3d/gpu` → `src/lib`
and → `src/avbd2d/gpu` rows and the `src/ui` row are fixed. `raycast.ts`, `storage-budget.ts` and
the `BodyField` type moved into `src/avbd3d/gpu`; the shared layout, prefix scan and topology
kernels moved into `src/core`; the scene menu takes scene names as arguments. The other rows
are unchanged.

Clean today: `src/queries` imports nothing above it, and no solver directory imports an app
directory.

## 2. Scripts (29)

| Proposal | Scripts | Reason |
|---|---|---|
| **Keep** | `fetch-reference.sh`, `git-provenance.ts`, `bench2d.ts`, `bench2d-gpu.ts`, `bench3d-gpu.ts`, `compare-rapier.ts`, `compare-suite.ts`, `interlocking-trial.ts`, `startup-profile.ts`, `sdf-jitter.ts` | Package scripts, imported by tests or other code, or the oracle fetch |
| **Fold into the harness as trial definitions** | `compare3d-gpu.ts`, `sweep2d.ts`, `scaling2d.ts`, `settling-trace.ts` (folded and deleted 2026-12-02, trial set `settling-h1`), `sdf-scale.ts`, `sdf-fig6.ts`, `sdf-fig7.ts`, `sdf-table2.ts`, `sdf-table5.ts`, `sdf-ablations.ts`, `sdf-settling-ensemble.ts`, `sdf-released-compare.ts`, `sdf-bunny-profile.ts`, `sdf-dispatch-profile.ts` | Each is a scene plus settings plus a metric; the same shape as a harness trial |
| **Fold into the harness as diagnostic backends** | `sdf-dense-pile.ts`, `sdf-dense-plane.ts` | Corrected 2026-12-01: these are not one-off scripts. They implement diagnostic collision backends imported by `tests/sdf-dense-plane.test.ts`, `tests-gpu/sdf-dense-plane.gpu.test.ts`, `tests-gpu/sdf-dense-pile.gpu.test.ts`, `sdf-fig6.ts` and `sdf-fig7.ts` |
| **Archive under `research/` when the harness fold happens** | `sdf-contact-audit.ts`, `sdf-impact-trace.ts`, `sdf-pair-trace.ts` | One-off diagnostics whose results are recorded in FINDINGS and `docs/measurements`. They are provenance for dated evidence, so archive rather than delete. Deferred: `scripts/` is typechecked and `research/` is not, and dated records cite the current paths, so moving three files alone is not worth the churn |

Approved by Steven on 2026-12-01 (before the correction above, which reduces the archive set from
five to three and moves nothing yet).

## 3. Pages (22 HTML entries)

| Proposal | Pages | Becomes |
|---|---|---|
| **Keep** | `index.html`, `examples/index.html`, `examples/basic.html`, `examples/pose-playback.html`, `examples/sdf-from-mesh.html` | Playground, gallery, and the copyable library examples |
| **Keep, off the public gallery** | `2d.html` | Developer viewer for the 2D oracle and solvers |
| **Fold into one lab page (harness UI)** | `compare.html`, `compare-side.html`, `compare-frame.html`, `bench.html`, `bench3d.html`, `results.html`, `sdf-released.html`, `examples/interlocking-rapier.html`, `examples/interlocking-avbd.html`, `examples/startup-profile.html` | One page that runs a trial and shows its record |
| **Fold into playground scenes** | `sdf.html`, `sdf-gears.html`, `examples/sdf-gear.html`, `examples/sdf-hollow.html` | Scenes in the scene spec, not separate apps |
| **Fold into docs and tests** | `examples/body-lifecycle.html`, `examples/body-pool.html` | Headless examples with no visual; the code stays as documented snippets with tests |

`tests/gallery.test.ts` checks the catalog against Vite inputs and scene registries, so each
fold changes the catalog in the same PR.

## 4. Audit findings that shape the refactor

Two read-only source audits ran on 2026-12-01 (Sonnet workers, source reading only, spot-checked
by the lead where marked). They are inputs, not qualification.

**SDF backend**

- The switch is a whole-solver field: `step` runs either the collision backend's `encode` or
  the standard broadphase and narrowphase (`src/avbd3d/gpu/solver.ts:2177`, lead-checked).
- SDF contacts are written into the same contact and manifold buffers the solve stage reads.
  Per-pair dispatch therefore looks feasible without touching the solve stage. Reported
  blockers: the single-backend branch, the pair hash assuming one manifold per body pair, the
  shared `C_PAIRS` counter, separate capacity planning, and the bridge requiring a field for
  every body slot.
- Unavailable while SDF is enabled: sensors, body enable/disable and reset, `BodyPool`, fixed
  storage, world joints (`src/lib/capabilities.ts:40`, lead-checked for sensors, activation,
  reset and pooling).
- The baker does not require a watertight mesh; it warns. Resolution 4 to 256, default 32.
- No recorded timing compares SDF and analytic contacts for the same box or sphere pair.

**Interaction API**

- Present: async GPU raycasts on dynamic bodies (nearest hit, batch, group mask), queued
  impulses, forces and torques, kinematic `moveTo` on fixed bodies, contact and break events at
  readback cadence, collision groups, lifetime ids, world-point joints.
- Absent: overlap, shape-cast and closest-point queries on dynamic bodies; a public pick/drag
  helper (it exists only in the playground's `Sim3D`); bulk or GPU-side impulse input; body
  user data; capsules; sleeping; a step stamp or read-only contract on the body buffer.
- The static query scene (`src/queries`) does not see World bodies.

Most absent items are already tracked in [FEATURE_PARITY_ROADMAP](FEATURE_PARITY_ROADMAP.md)
(STE-3326). STE-3648 adds only the buffer descriptor and step stamp, because they are part of
the contracts.

## 5. Sequencing constraints

- Open PRs #36 and #66 to #71 and in-flight feature branches may touch `gpu/solver.ts` and
  `lib/world.ts` (not checked per PR). The solver split moves those files, so each needs a
  merge, close or rebase decision before the split lands.
- The performance audit is not done. It needs a quiet GPU and should run before the split so
  phase timings exist on both sides of it.

## 6. Downstream consumer: three-destruction (reported by its lead, 2026-12-01)

Reported against three-destruction `main` `36151f3`; not verified from this repository.

- **Pin:** exact `0.3.0` from the registry, peer range `>=0.3.0 <0.4.0`. Refactors on this
  `main` do not reach it until it deliberately widens the range.
- **Entry point:** only `three-avbd/advanced`. It builds on `GpuSolver3D`, `Solver`, `Rigid`,
  `hull`, `sphere`, `decodeJoint` and the hull builders, never on `World`.
- **Layout constants used:** body (`BODY_FLOATS`, `B_POS`, `B_ROT`, `B_VEL`, `B_ANGVEL`), joint
  (`JOINT_FLOATS`, `J_PEN_LIN`, `J_PEN_ANG`, `J_REST`, `J_REST_START`), contact
  (`CONTACT_WORDS`, `K_LAM`, `K_RA`, `K_RB`), manifold (`MANIFOLD_WORDS`, `M_IDS`, `M_GEO`) and
  counters (`COUNTER_WORDS`, `C_MANIFOLDS`, `C_CONTACTS`, `C_PAIRS`, `C_CLASHES`,
  `C_NUM_COLORS`, `C_OVERFLOW`, optional `C_TAIL_BODIES`).
- **Private coupling the solver split would break on upgrade:** fields read by cast
  (`counterBuffer`, `manifoldBuffers`, `contactBuffers`, `colorBuffer`, `jointBuffer`,
  `parity`); its own compute shader bound to the body, counter, manifold and contact buffers;
  direct `writeBuffer` into the body buffer; and a test that imports
  `build/avbd3d/gpu/layout.js` and reads `build/avbd3d/gpu/solver.js` as text.
- **What it asks for first:** a supported accessor for the contact, manifold, counter and joint
  buffers. Then bulk body spawning (its open stutter issue STE-3370), GPU-side impulses, and
  static colliders.

Consequences for STE-3648: the buffer descriptor must cover the contact, manifold, counter and
joint buffers and the parity flip, not only bodies, and it should land with or before the solver
split so the upgrade replaces the casts in one step. `advanced` export names stay stable through
the refactor. Build output paths under `build/avbd3d/gpu/` will move; that is a coordinated
break at its upgrade, not a silent one.
