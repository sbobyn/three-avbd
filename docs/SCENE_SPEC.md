# Scene spec — design proposal, 2026-12-02, STE-3648

Status: **direction and the four decisions below approved by Steven on 2026-12-02; not yet
implemented.** Source inspected: `main`
at `8002b4b`. It is milestone 3 of the [target architecture](API.md#target-architecture--2026-12-01-ste-3648-plan-not-yet-implemented).

## What exists today

| Registry | Scene shape | Where |
|---|---|---|
| 2D reference and 2D bench | `{ name, build(solver) }`: code that mutates a CPU reference `Solver` | `src/avbd2d/ref/scenes.ts`, `src/avbd2d/bench-scenes.ts` |
| 3D reference and 3D showcase | `Scene3D`: `build(solver, options)` plus camera, solver settings, emitter, capacity and picture | `src/avbd3d/ref/scenes.ts`, `src/avbd3d/bench-scenes.ts` |
| Comparison cases | `Scene`: plain data, hashed; boxes and spheres only, z up | `src/comparison/scenes.ts` |
| Released SDF scenes | Captures loaded from assets | `src/sdf-released/scenes.ts` |
| SDF examples and library examples | Direct `World` calls | `examples/*.ts`, `sdf.html`, `sdf-gears.html` |

The scene format in practice is **the CPU reference `Solver` object**. `GpuSolver3D` is
constructed from one, the public `World` is built on the reference classes, and every showcase
scene is code that mutates one. Only the comparison cases are data, and they cover two shapes.

## Proposal

Two layers, kept separate.

**`SceneSpec`: what is simulated. Plain data, versioned, hashed.**

- Header: `version`, `dimension` (`'2d'` or `'3d'`), `name`, `seed`, `up`, `gravity`.
- Bodies: shape (box, sphere, hull with its vertices, SDF by asset id and bake settings; 2D
  box), size, pose, velocities, mass and inertia stated explicitly, friction, collision group,
  fixed or dynamic.
- Constraints: joint, spring, motor (2D), ignore-collision, with break and plasticity settings
  and world anchors.
- Spawns: bodies added while running, as a list of `{ step, first, count }` over the body list.
  Today's emitters are already a function of the step number alone, so they expand to this.
- Large scenes hold bodies as typed arrays in memory, and the hash runs over canonical bytes,
  not `JSON.stringify` (the current comparison hash would be slow at 100k bodies).

**`SceneDef`: how a scene is authored and shown. Code, not hashed.**

- `name`, `options` with defaults, and `build(options)` returning a `SceneSpec`.
- Presentation: camera, colours, labels, picture and decor. These never affect the simulation.
- Suggested solver settings and capacity, as defaults a trial may override.

Solver settings are not part of the spec. A harness trial is spec + backend + settings + metric,
so the same spec hash can appear under different settings and engines.

**Loaders, one per consumer:** `toReference(spec)` (CPU oracle), `toGpu(spec)` (core),
`toWorld(spec)` (bindings), and `toRapier(spec)` (harness adapter, dev-only).

## Migration without rewriting scenes

1. Add `specFromSolver(solver)`: snapshot a built reference `Solver` into a `SceneSpec`.
   Every existing builder is wrapped unchanged, and `src/avbd2d/ref/` stays a faithful port.
2. Add `toReference(spec)` and test the round trip: build, snapshot, reload, and require the
   same single-step result as the original to round-off. The 2D oracle fixtures are untouched.
3. Move the comparison cases onto the spec (their type is nearly a subset already).
4. Point the playground, bench and comparison registries at one list of `SceneDef`s.
5. Later, with the solver split: the core accepts a `SceneSpec` directly, so the GPU path no
   longer needs a CPU reference object to start.

Steps 1 to 4 are behaviour-neutral and each is its own PR with the full gate.

### Progress

- 2026-12-02: steps 1 and 2 done for 3D. Types, hash, validation and JSON are in
  [`src/scene/spec.ts`](../src/scene/spec.ts); the snapshot and loader are in
  [`src/scene/reference3d.ts`](../src/scene/reference3d.ts). `tests/scene-spec.test.ts` rebuilds
  every 3D reference scene from its snapshot through JSON and requires bit-identical state after
  20 steps. Not yet covered: spawns, SDF bodies (a solver with a custom collision backend is
  refused), and typed-array storage for very large scenes (bodies are plain objects for now).
- 2026-12-02: steps 1 and 2 done for 2D in [`src/scene/reference2d.ts`](../src/scene/reference2d.ts),
  with the same test over every 2D oracle scene and the two smallest scale tests;
  `src/avbd2d/ref/` is unchanged. Not covered: the two largest 2D scale tests, which build
  straight into the SoA solver and have no reference `Solver` to snapshot.

## Decisions (approved 2026-12-02)

| Decision | Approved answer |
|---|---|
| Wrap existing builders by snapshot, or rewrite them to emit data | **Snapshot first.** Roughly 60 builders keep working; rewrite only the ones a showcase needs |
| Should a spec be saveable and loadable as a JSON file | **Yes, versioned.** It is what lets a result be re-run later and lets a game ship authored scenes |
| Public `world.load(spec)` | **Later.** Prove it in the harness and demos first, then add it as its own entry point |
| SDF scenes in the spec | **Yes, by asset id plus bake settings**, so the hash covers them without embedding grids |

## Not decided here

The exact field names, the 2D and 3D record differences, and how visuals key onto bodies
(by index today). Those are settled in the first implementation PR against real scenes.
- 2026-12-02: step 3, first part. `specFromScene` and `specHash` in
  [`src/comparison/scenes.ts`](../src/comparison/scenes.ts) convert a comparison case to a spec.
  New comparison reports record `specHash` beside `hash` in each scene manifest. The old `hash`
  is unchanged and remains what results, qualification rows and dated records are pinned to
  (Steven, 2026-12-02). The engines still build from the comparison `Scene`; they move to the
  spec with the backend contract.
- 2026-12-02: step 4, first part. [`src/harness/scenes.ts`](../src/harness/scenes.ts) is one list
  of every scene in the playground, bench and comparison registries, each with a stable id and a
  `spec()` that returns its scene spec. It adapts the registries; it does not replace them yet.
  The playground still builds from its own list because its visuals (colours, ropes, cloth,
  labels) are attached to reference objects, not body indices; that has to change before the
  playground can load a spec. Scenes that emit bodies are marked `partial: 'spawns'`.
- 2026-12-02: spawns (3D). A spec's optional `spawns` lists `{ step, first, count }` over the body
  list; `specFromSolver3D` records them from an emitter and `spawnInto3D` replays them. A test
  replays an emitter against the original for 30 steps with bit-identical state. The scene list
  no longer marks emitting scenes as partial. Emitters that add constraints are refused.
- 2026-12-02: SDF scenes (3D CPU reference). A spec's optional `sdf` holds the fields and the
  collision settings that differ from the defaults; a body names its field by index. Analytic
  fields are stored as their parameters. Mesh fields are stored as an asset id plus bake
  settings, never the grid; the caller supplies a loader. `toSdfReference3D` builds the solver
  and its SDF adapter. A test reloads a scene of analytic fields through JSON and requires
  bit-identical state after 40 steps. Not covered: a per-body field scale or rotation (the
  public `World` binding has them; the CPU adapter does not), spawns in an SDF scene, and
  loading a spec into the GPU `World`.
- 2026-12-02: looks keyed by body index. [`src/avbd3d/looks.ts`](../src/avbd3d/looks.ts) snapshots
  a built scene's visuals, cloths, ropes, labels and cuttable joints as plain data
  (`looksFromSolver`) and re-applies them to a solver built from the spec (`applyLooks`). A test
  rebuilds every 3D playground scene up to 2k bodies from spec plus looks and requires identical
  tags. The playground can therefore load a scene from data. It does not yet: its registry still
  runs the builders, because loading through a spec adds a snapshot pass at startup that has not
  been measured on the large scenes.
- 2026-12-03: the 3D playground loads every scene from its spec and looks, made in one build
  (`sceneData3D` in `src/avbd3d/sim.ts`), on both solvers; the GPU sim replays the spec's spawns.
  Startup numbers and tests are in the [backend contract](BACKEND_CONTRACT.md#progress).
