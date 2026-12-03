# Solver split and buffer descriptor — design proposal, 2026-12-02, STE-3648

Status: **approved as recommended by the project owner on 2026-12-03 (all nine decisions below);
PR 1 merged (#118, `d41ea88`), PR 2 merged (#120, `18b3f66`), PR 3 merged (#123, `a13b026`),
PR 4 merged (#124, `11cf7fb`), PR 5 merged (#126, `daf2df2`), PR 6 merged (#127, `dc47123`); PR 7 (2D) in parts: part 1 (descriptor, storage, topology) merged (#129, `ff84c71`), part 2 (`SolveStage2D`, #132) and part 3 (`CollisionStage2D`) in review.** Source inspected: `main` at `c3b13dd`
(every `file:line` below is at that commit). It is the "solve stage as a seam" step of the
[target architecture](API.md#target-architecture--2026-12-01-ste-3648-plan-not-yet-implemented)
and follows the [scene spec](SCENE_SPEC.md) and [backend contract](BACKEND_CONTRACT.md).
Nothing here was run except greps and `git merge-tree`; no benchmark was run and no
performance claim is made. A bare `:line` means `src/avbd3d/gpu/solver.ts`.

## What exists today

`GpuSolver3D` ([solver.ts](../src/avbd3d/gpu/solver.ts), 2460 lines) is one class that owns
every buffer, every bind group, every pipeline, the CPU-side scene copy (bodies, joints, hulls,
no-collide pairs), the step encoding, the readbacks and the capacity policy. Its record layouts
are in [layout.ts](../src/avbd3d/gpu/layout.ts); counters, indirect-argument slots, the prefix
scan and the topology kernels are shared with 2D in [`src/core/`](../src/core/gpu-layout.ts).

- One `rebuildBindings` remakes every bind group of every phase whenever any buffer is
  reallocated (`solver.ts:1044`).
- The only buffer descriptions are scattered: allocation sizes in the constructor and
  `allocate*` (`solver.ts:749-796`, `:983-984`, `:1023-1030`, `:1049`), a second copy of the same
  arithmetic in `storage-budget.ts:144-172`, and WGSL binding declarations per module.
- Four public accessors already hand out live buffers: `contactStorage` (last step's manifolds,
  contacts and counters, resolved through the parity, `solver.ts:638`), `contactStorages()`
  (both parities, `:646`), `hullStorage` (`:532`) and `filterStorage` (`:598`), plus the
  public `bodyBuffer` field (`:585`). `contactStorage` arrived after 0.3.0 (commit `9d2900f`).
- `GpuCollisionBackend3D` (`solver.ts:493-502`) is already a collision-stage seam: the SDF
  bridge writes into the same contact, manifold and counter buffers the solve reads.

## 1. Buffer inventory

Usage `S` is `STORAGE | COPY_SRC | COPY_DST` (`solver.ts:488`); `U` is `UNIFORM | COPY_DST`.
"cap" is `bodyCapacity`. "cur"/"prev" are the two halves of a ping-pong pair: a step writes
`cur = parity` and reads last step's `prev = 1 - parity`, then flips (`solver.ts:2148`, `2271`).

| Buffer (GPU label) | Record, stride | Capacity source | Usage | Lifetime | Written by | Read by | Reached from outside the solver |
|---|---|---|---|---|---|---|---|
| bodies (`bodies 3d`) | `Body`, 40 f32 = 160 B (`layout.ts:15`, struct `layout.ts:219`) | cap: plan, supplied buffer's size, or count + 1024 (`solver.ts:741-749`) | S | Never reallocated; may be the caller's (`:740`, not destroyed `:2444`) | Host: `writeBodies` `:1099`, `patchBody` `:1106`, `rewriteFixed` `:1179`, `setLifecycle` `:2073`, sensor flag `:1893`. GPU: `updateRefs`, solve (warm start, primal, velocities), world-anchor prep | broadphase, narrowphase, topology, sensor prep | World helpers bind it (`world.ts:854-861`, `world.ts:1783`, `world.ts:1883`, `world.ts:1910`, `world.ts:2009`) and copy it (`world.ts:2257`); raycast (`world.ts:2079`, `raycast.ts:187`); BodyMesh reads `B_POS`/`B_ROT`/`B_SIZE` (`mesh.ts:119`); SDF bridge (`sdf-bridge.ts:108`); harness (`backend.ts:197`, `backend.ts:210`); three-destruction (§3) |
| body aux (`body aux`) | vec4 = 16 B (`layout.ts:40`) | cap | S | Never | `setBodyAux` `:1832`, `:1843`; sensor flag `:1892` | `warmStartBodies` via the integrate group (`:953-961`), sensor prep | Tests find it by label (`tests/gravity-scale.test.ts:192`) |
| filters (`collision filters`) | 2 × u32 = 8 B | cap (`:753`) | S | Never | `setFilters` `:1798` | broadphase binding 7 | `filterStorage` → raycast (`world.ts:2081`), SDF raycast (`sdf-bridge.ts:189`), harness (`backend.ts:210`) |
| reference poses (`reference poses`) | 2 vec4 = 32 B | cap (`:770`) | S | Never | `updateRefs` | `updateRefs` | — |
| joints (`joints 3d`) | `Joint`, 40 f32 = 160 B (`layout.ts:77`, struct `layout.ts:232`) | count + 256, `capacity.joints` or plan (`:811`) | S | **Replaced on growth**, contents copied (`:980-1000`) | Host: `writeJoint` `:1250`, append `:1733`, release `:1763`, `disableConstraint` `:1944`, `setWorldAnchor` `:1938`. GPU: `warmStartJoints`, `dual`, world-anchor prep | broadphase (binding 6), topology, solve | `readJoints` `:2301`; tests cast `jointBuffer` (`tests/world-anchors.test.ts:444-452`, `tests-gpu/body-activation.gpu.test.ts:125`); three-destruction (§3) |
| joint info (`joint info`) | vec4i = 16 B | as joints | S | Replaced with joints | Host only (`:1251`, `:1734`, `:1764`); CPU mirror `info` (`:547`) | topology, solve, world-anchor prep | `jointInfo()` returns the CPU mirror (`:2356`) |
| pairs (`pairs`) | vec2u = 8 B | `pairCapacity` (`:837-843`, `:1013`) | S | Replaced on growth, not copied (`:1017`, `:1023`) | `findPairs`, `findFixedLarge` (append via `C_PAIRS`) | `narrowphase` | `readPairs` `:2349` |
| manifold hash (`manifold hash`) | u32 | power of two ≥ 2 × manifolds (`:1022`) | S | Replaced on growth; cleared each detecting step (`:2155`) | `hashInsert`, `narrowphase` | same | — |
| contacts ×2 (`contacts 3d 0/1`) | `Contact`, 16 words = 64 B (`layout.ts:123`, struct `layout.ts:254`) | `contactCapacity` (`:1012`) | S | **Ping-pong**; replaced on growth, both halves copied (`:1025-1039`) | cur: `narrowphase` or `reuseManifolds`, sensor prep, `primal`/`dual` (solve binding 4), SDF backend (`:2181`) | prev: `narrowphase` warm start (binding 4); cur: topology binding 8 (`layout.ts:349`) | `contactStorage(s)` → World ContactWatch (`world.ts:862`, `1737`), harness (`backend.ts:177`), SDF events (`sdf-bridge.ts:170`); `readContactList` `:2311`; `seedFrom` writes prev (`:1353`); test cast (`tests/sensor-preparation.test.ts:233`); three-destruction (§3) |
| manifolds ×2 (`manifolds 3d 0/1`) | `Manifold`, 8 words = 32 B (`layout.ts:118`, struct `layout.ts:245`) | `manifoldCapacity` ≤ pairs (`:1015`) | S | Ping-pong; as contacts | cur: `narrowphase`/`reuseManifolds` (binding 5), SDF backend | prev: `narrowphase`/`hashInsert` (binding 6); cur: topology (binding 4), solve (binding 8), sensor prep | as contacts |
| counters (`counters`) | 16 u32 (`core/gpu-layout.ts:15-21`, `layout.ts:137-141`) | fixed | S | Never; cleared on backend switch (`:2089`); written by `seedFrom` (`:1358`) | `beginFrame` resets (`wgsl-collision.ts:97-107`); broadphase and narrowphase atomics; topology (clashes, colours, `C_TAIL_BODIES`, clashing-colour masks) | args kernels, solve (binding 7: manifold count `wgsl-solve.ts:47`, clashing colours) | `readCounters` `:2305`; in `contactStorage`; test cast (`tests-gpu/pending-colors.gpu.test.ts:71-73`); three-destruction (§3) |
| indirect args (`indirect args`) | `ARGS_WORDS` + 3 u32 (`core/gpu-layout.ts:26-31`) | fixed (64 colours) | S \| INDIRECT | Never | args kernels only (`core/gpu-layout.ts:23-25`) | indirect dispatches in every phase (§2) | test cast (`pending-colors.gpu.test.ts:71-73`) |
| grid (`grid 3d`) | u32: 2·table + 1 + 4·cap | cap (`:764`) | S | Never; head cleared each detecting step (`:2154`) | `gridCount`, grid scan, `gridScatter` | `findPairs` | — (offsets are in Params, `:1982-1984`) |
| statics (`statics`) | u32: large-body list + 3 per no-collide entry | grows in `uploadStatics` (`:1303-1310`); plan `staticWords` (`:790`) | S | Replaced on growth | host (`:1311`) | broadphase binding 5 | SDF collision context (`:2180`) |
| adjacency (`adjacency`) | u32: 2·cap + 1 + 2·(joints + manifolds) | `:1049` | S | **Remade on every `rebuildBindings`**; head cleared each step (`:2157`) | topology degree/fill/sort | solve binding 5 | test cast (`pending-colors.gpu.test.ts:71-73`) |
| colours (`colours`) | u32: 3·cap + 65 + 64·groups + 1 | cap (`:768`) | S | Never; host writes `NO_COLOR` on body changes (`:773`, `:1125`, `:1180`, `:1551`, `:1781`, `:2074`) and fixed colours (`:2126`) | colour kernels | args kernels, solve binding 6 (region offsets via Params, `wgsl-solve.ts:365`) | test cast (`pending-colors.gpu.test.ts:71-73`); three-destruction checks it exists, never reads it (§3) |
| params (`params 3d`) | 48 words, one struct for every module (`layout.ts:180`, `layout.ts:265`) | fixed | U | Never; rewritten every step (`:2008`) | host `writeParams` (`:1956-2009`) | binding 0 of every module | SDF collision context (`:2179`) |
| pass constants (`pass constants`) | 256 B per entry, dynamic offset (`core/gpu-layout.ts:34`) | colour cap + 1, regrown (`:2014-2022`); plan (`:791`) | U | Replaced on growth | host `writePassConstants` | solve group 1 | — |
| hulls (`hulls`) | vec4 (layout in `wgsl-hull.ts`) | 4096 or plan `hullVec4s` (`:771-772`) | S | Replaced on growth, copied (`:1517-1530`) | host `acquireHull` (`:1403`) | narrowphase binding 9 when hulls are on | `hullStorage` → raycast (`world.ts:2080`), harness (`backend.ts:210`); test casts (`tests-gpu/fixed-storage.gpu.test.ts:82`) |
| scan scratch (`scan sums k`, unlabelled 16 B uniform per level) | u32 / uniform | grid, colour histogram, adjacency scans (`:786-787`, `:1055`; `core/scan.ts:90-91`) | STORAGE / UNIFORM | Adjacency scan remade with bindings | scan kernels | scan kernels | — |
| timing (query set, resolve, read) | 2 × 4 timestamps | only with `timestamp-query` (`:776-782`) | QUERY_RESOLVE \| COPY_SRC; MAP_READ \| COPY_DST | Never; released after any in-flight map (`:2433-2455`) | `resolveQuerySet` | `profileNextStep` callback | three-destruction's demo casts `timing` (§3) |
| read staging | as requested | per call (`:2418-2430`) | MAP_READ \| COPY_DST | One per read, destroyed after | copy | CPU | — |

Not in the table: SDF backend buffers (owned by `sdf-pass.ts`, outside the solver) and bind
groups (two per parity-dependent layout, `:1067-1081`, plus sensor groups `:1066`).

## 2. Stage map

Phases are the `PHASES` used for timestamps (`core/gpu-layout.ts:142`); all are one compute
pass unless profiling or `splitPasses` (`solver.ts:2162-2171`).

| Phase | Kernels in order (`solver.ts:2112-2272`) | Bind groups | Dispatch |
|---|---|---|---|
| Host prep | world-anchor floors, `backend.prepare`, `uploadStatics`, fixed colours, sparse-tail choice, `writeParams`, `writePassConstants` (`:2114-2146`); clear grid head, hash, adjacency head (`:2153-2157`) | — | — |
| Collision (`:2174-2201`) | `beginFrame`; then either `backend.encode` (`:2177-2183`) or: `updateRefs`, `argsPrev`, `reuseManifolds` *or* (`hashInsert`, `gridCount`, grid scan, `gridScatter`, `findPairs`, `findFixedLarge`, `argsPairs`, `narrowphase`); then `argsContacts`, `prepareSensors` | broad, refs, args, contacts[cur], sensor[cur] | direct by bodies; indirect `IA_PREV`, `IA_PAIRS`, `IA_CONTACTS` |
| Adjacency (`:2203-2210`) | `degreeJoints`, `degreeContacts`, adjacency scan, `fillJoints`, `fillContacts`, `sortAdjacency` | topo[cur] | direct by joints/bodies; indirect `IA_CONTACTS` |
| Colouring (`:2212-2223`) | `colorCompact`, `colorMark`, rounds A/B, `colorCount`, histogram scan, `colorStarts`, `colorScatter`, `argsColors` | topo[cur], args | direct |
| Solve (`:2225-2261`) | `warmStartJoints`, `prepareWorldAnchors`, `warmStartBodies`; iterations × (`primal` per colour, `primalSparse`, `dual`); `updateVelocities` | solve[cur] + pass; integrate + pass for `warmStartBodies` | direct; indirect `IA_COLOR + 3c`, `ARGS_WORDS`, `IA_CONSTRAINTS` |
| Submit (`:2264-2272`) | timestamp resolve, submit, parity flip, `manifoldsValid = true` | — | — |
| Readback (`:2297-2358`) and policy (`adapt` `:2362-2407`) | on request; `adapt` regrows contacts/pairs/manifolds and tunes colours from a counters read | — | — |

There is no sleeping stage, and the dual update runs inside each iteration, not after.
Manifold reuse is one kernel inside collision, not a stage.

**Natural seams** (the buffers that cross each one):

1. Collision → topology: contacts[cur], manifolds[cur], counters, args `IA_CONTACTS`. The
   SDF backend already plugs in here (`GpuCollisionContext3D`, `solver.ts:498-502`).
2. Topology → solve: adjacency, colours (and the region offsets in Params), counters
   (clashing-colour masks), args (`IA_COLOR…`, sparse slot, `IA_CONSTRAINTS`).
3. Solve → next step: bodies, joints, contacts[cur] (next step's prev, for warm starts), parity.

**The solve-stage seam.** To run without knowing the rest of the solver, a solve stage needs:

- Buffers: params, bodies, body aux, joints, joint info, contacts[cur], manifolds[cur],
  adjacency, colours, counters, args. Not grid, pairs, hash, statics, filters, refs or hulls.
- Host scalars: body count, joint count, iterations, colour cap, whether the sparse tail runs,
  whether live world anchors exist, alpha.
- What it would own: the solve, integrate and pass layouts (`:898-911`); the pipelines
  `warmStartJoints`, `warmStartBodies`, `primal`, `primalSparse`, `dual`, `updateVelocities`
  (`:947-962`), `prepareWorldAnchors` (`:616-622`), their native-sensor and custom-module
  variants (`:1873-1874`, `:726-728`); the pass-constant buffer and group.

Two couplings cross the seam and stay shared contracts: the single Params struct (every module
reads it, including colour-region offsets the solve uses) and the colour buffer's region layout,
which topology writes and the solve reads.

## 3. External dependants that constrain the split

**three-destruction** (sibling repo, read-only, `main` at `5276df8`; the
[inventory](ARCHITECTURE_INVENTORY.md#6-downstream-consumer-three-destruction-reported-by-its-lead-2026-12-01)
recorded `36151f3`). Pins: `packages/destruction/package.json:69` peer `>=0.3.0 <0.4.0`, `package.json:88`
dev `0.3.0`; `apps/demo/package.json:12`, `apps/examples/package.json:13` exact `0.3.0`.

| What it touches | Where (three-destruction) | Through |
|---|---|---|
| `GpuSolver3D`, `Solver`, `Rigid`, `hull`, `sphere`, `decodeJoint`, hull builders, layout and counter constants | `packages/destruction/src/avbd/engine.ts:3-7` | `three-avbd/advanced` (public) |
| `C_TAIL_BODIES`, optional | `engine.ts:10` | `Reflect.get` on the module |
| Private `counterBuffer`, `manifoldBuffers`, `contactBuffers`, `colorBuffer`, `jointBuffer`, `parity` | declared `engine.ts:169-178`, presence-checked `engine.ts:324-329` | cast |
| Its own shader binding bodies, counters, manifolds[1 − parity], contacts[1 − parity]; reads `M_IDS` count in the low 4 bits, `K_RA`, `K_LAM`, `B_POS`, `B_ROT` | `engine.ts:102-130`, bind `engine.ts:579-590` | cast + public `bodyBuffer`, `manifoldCapacity`, `contactCapacity` |
| Direct write of the shape lane (`B_ANGVEL + 3`) for sails | `engine.ts:623` | public `bodyBuffer` |
| One-copy readback of bodies, counters and joints (re-reading `jointBuffer` each time because it is replaced on growth) | `engine.ts:711-721` | cast |
| `build/avbd3d/gpu/layout.js` (`PRELUDE_3D` structs) and the text of `build/avbd3d/gpu/solver.js` (the `readContactList` loop, `solver.ts:2328`, `:2332-2333`) | `avbd-layout-contract.test.ts:14-15`, `avbd-layout-contract.test.ts:61-63` (in `packages/destruction/tests/`) | file paths into the package |
| Private broadphase settings (`cellSize`, `large`, `maxSmallRadius`) and `timing` | `apps/demo/src/urban.ts:2142-2148` | cast (demo diagnostics) |

`colorBuffer` is only presence-checked; nothing reads it. So the descriptor must cover
**bodies, counters, contacts and manifolds by parity, and joints with a replacement signal**,
plus their record layouts as data, so that test can compare data instead of parsing WGSL and
source text. Colours need not be public. Broadphase settings and timing belong to a devtools
"stats" capability, not the descriptor.

**This repository's `advanced` entry** ([advanced.ts](../src/lib/advanced.ts)) exports the
solver class and types (`advanced.ts:5-13`), body and joint offsets (`advanced.ts:17-40`) and
contact, manifold and counter offsets (`advanced.ts:44-45`). These names stay; the descriptor is added beside them. The package
`exports` map lists only `build/lib/*`, so `build/avbd3d/...` paths are not a promised surface.

**Inside this repository**, the split must keep: `bodyBuffer`, `contactStorage`,
`contactStorages()`, `hullStorage`, `filterStorage`, `contactCapacity`, `manifoldCapacity`,
`reserveCollisionCapacity`, `params`, `isDestroyed` (World, harness, SDF bridge, ContactWatch
prewarm `contacts.ts:185`); `storage-budget.ts` sizes; and the buffer labels, which tests use
to find buffers and which the step trace hashes (below). Tests also cast into private fields
(`hullTop`, `hullSlots`, `sensorFlags`, `pipes`, `layouts`, `manifoldsValid`, `worldAnchorRows`,
`fineCellSize`, among others); each extraction PR moves the ones it touches.

## 4. Open draft PR #70 (STE-3649)

PR #70 ("Protect deepest fresh box contact from stale friction anchors", head `8ecacb0`) is
based on `afc1442`, 52 commits behind `main`, and `git merge-tree` already reports a conflict
in `solver.ts`. It touches:

- `layout.ts`: new `FLAG_DEEPEST_BOX_WITNESS = 128` (the next free Params flag bit) and
  `BOX_DEPTH_WITNESS_FEATURE = 128` (a contact feature-key bit), both in `PRELUDE_3D`.
- `solver.ts`: a `deepestBoxWitness` param, a `previousDeepestBoxWitness` field, a refusal in
  `writeParams` when contact shaders are custom, and changes to the `reuseManifolds` choice and
  the post-submit block of `step`.
- `wgsl-collision.ts`: narrowphase changes (`faceManifold`, the sticking-anchor branch).

Against the split: the `step` and `writeParams` edits land in code that moves into the host
orchestration and the collision stage; the custom-shader check moves with the contact pipeline
owner. The layout and WGSL edits do not move. The Params flag word and the feature-key bits are
shared contracts the descriptor should list, so a later flag cannot reuse bit 7 silently.

## 5. Proposed shape

**Descriptor, static part (plain data, no GPU calls).** One table per dimension, generated from
the layout constants, which `storage-budget.ts` and the solver both size from:

```ts
interface BufferSpec {
  name: string;            // stable id: 'bodies', 'contacts', 'manifolds', 'counters', 'joints', ...
  label: string;           // the GPU label, unchanged (tests and the step trace use it)
  record?: { words: number; fields: Record<string, { offset: number; type: 'f32' | 'u32' | 'i32'; lanes: number }> };
  capacity: 'bodies' | 'joints' | 'pairs' | 'manifolds' | 'contacts' | 'hullVec4s' | 'fixed';
  bytes(c: Capacities): number;  // the one size formula
  usage: 'storage' | 'storage+indirect' | 'uniform';
  pingPong: boolean;
  replacedOnGrowth: boolean;
  access: Partial<Record<'host' | 'collision' | 'topology' | 'solve', 'read' | 'write' | 'atomic'>>;
  stability: 'stable' | 'internal';
}
```

**Descriptor, live part.** `solver.buffers()` returns the handles for the last submitted step:
`{ version, step, generation, bodies, joints, jointInfo, counters, contacts: { written, previous },
manifolds: { written, previous }, hulls, filters, capacities }`. `generation` increases whenever
any listed buffer is replaced, so a consumer rebuilds its bind groups only then. The existing
getters become thin wrappers over it.

**Stages.** `GpuSolver3D` stays the public class and keeps its methods. Inside, it composes:
`SolverStorage3D` (allocation, growth, parity, generation, destroy), `CollisionStage3D` (built-in
broadphase/narrowphase/reuse, or the installed backend), `TopologyStage` (adjacency, colouring,
colour args; shared host code in `src/core/`, since its WGSL already is), and `SolveStage3D`
(input as in §2). Each stage builds its own bind groups from the storage when `generation`
changes, instead of one `rebuildBindings` for all. CPU-side scene bookkeeping (hull allocator,
body packing, no-collide table) can follow as plain modules.

**2D.** The 2D GPU solver has the same phases (`avbd2d/gpu/solver.ts:620-695`), the same
ping-pong (`avbd2d/gpu/solver.ts:108`, `avbd2d/gpu/solver.ts:695`) and the shared topology,
scan and args kernels, but no manifolds: its contacts are the topology items. It uses the same `BufferSpec` type and `TopologyStage`
host from `src/core/`, its own table, collision and solve stages. It is not exported from the
package, so it has no outside dependants.

## 6. Migration as small PRs

Before PR 1, take the bench baseline on the same machine and quiet GPU, twice, from `main`:
`pnpm bench3d:gpu small,paper --json <new dated file under docs/data/bench3d/> --machine "<name>"`
(new files; the existing `m4-max.json` and `m1pro-mbp-16c.json` are dated records and stay).
The two runs give the run-to-run spread. Every PR that changes encoding (PRs 3 to 6) reruns it
and compares, per case: wall ms/step and GPU ms for `collision`, `adjacency`, `coloring`,
`solve` and total (timing); and bodies, contacts, colours, clashes, overflow and GPU MB
(structure, expected unchanged; unverified that they repeat exactly run to run, which the two
baseline runs will show). PRs 1 and 2 change no encoding and need only `pnpm check`. PR 7 does the same with
`pnpm bench2d:gpu`, baseline taken from `main` before it. For
target-hardware statements the bench must run on the M1 or GTX 1080, not be extrapolated.

| PR | Change | Guards that exist | Missing, add in the PR |
|---|---|---|---|
| 1 | Static descriptor table for 3D; `storage-budget.ts` and the solver's allocation sizes read it | `tests/*` storage-budget and fake-device tests; `tests-gpu/fixed-storage.gpu.test.ts:86`, `fixed-storage.gpu.test.ts:200` (no allocations, same bits fixed vs adaptive) | A CPU test (fake device) that every `createBuffer` the solver makes matches a table row in label, size and usage, and that no row is unmatched |
| 2 | Live `buffers()` with `generation`; existing getters wrap it; additive export from `advanced` | ContactWatch and contact-event tests; `tests-gpu/manifold-substeps.gpu.test.ts`; SDF bridge tests | GPU test: `written`/`previous` follow parity over steps; `generation` moves on joint, contact and hull growth and only then; a consumer pass reading contacts by the descriptor agrees with `readContactList` (port of three-destruction's peak shader as a fixture) |
| 3 | Extract `SolverStorage3D` (allocation, growth, parity, destroy) | Step trace digests `tests-gpu/step-allocations.gpu.test.ts:25-26` (pipelines, group first-use order, offsets, dispatches, upload bytes, labels); fixed-storage spies; bench | Nothing structural; move private-field test casts onto the storage object |
| 4 | Extract `TopologyStage` into `src/core/` (3D only) | `tests-gpu/pending-colors.gpu.test.ts:165` (bit-exact); sparse-colour tests; trace digests; seeded single step (`tests-gpu/avbd3d-gpu.gpu.test.ts:35`) | — |
| 5 | Extract `SolveStage3D` with the input record of §2 | Seeded single-step parity against the CPU reference (`avbd3d-gpu.gpu.test.ts:35`, `avbd3d-gpu.gpu.test.ts:992`, `avbd3d-gpu.gpu.test.ts:1063`); repeat-twice runs (`avbd3d-gpu.gpu.test.ts:442`, `avbd3d-gpu.gpu.test.ts:466`); custom solve modules (`pending-colors.gpu.test.ts:175`); world anchors, damping, gravity scale; trace digests | A before/after state hash after N steps on the dev device, recorded in PR 1 (the repeat-twice tests only compare a build with itself) |
| 6 | Extract `CollisionStage3D`; the SDF backend path goes through it unchanged. PR #70 rebases after this | Narrowphase and broadphase checks (`avbd3d-gpu.gpu.test.ts:101`, `avbd3d-gpu.gpu.test.ts:144`); manifold reuse; grid levels; hulls; sensors; SDF bridge and SDF suites; trace digests | — |
| 7 | 2D adopts `BufferSpec`, `TopologyStage`, stage shape | `tests-gpu/avbd2d-gpu.gpu.test.ts`; `TRACE_2D` (`step-allocations.gpu.test.ts:27`); 2D oracle fixtures | `pnpm bench2d:gpu` before and after (encoding changes) |

Each PR is behaviour-neutral, keeps buffer and pipeline labels, and keeps the encode order so
the trace digests hold. Every PR's gate is `pnpm check`.

Known gaps in today's guards: the seeded single-step parity covers only scenes with at most 64
dynamic bodies under fixed sequential colours; nothing in this repository tests an outside
compute pass reading the contact buffers by parity (three-destruction's own GPU test does);
and nothing pins the solver's buffers to `storage-budget.ts` except the fixed-storage spies.

## 7. Risks and what I could not determine

- The trace digests are strict by design: a stage that binds groups in a different first-use
  order, renames a pipeline or buffer, or uploads different bytes fails them. That is the
  wanted guard, but a deliberate change has to go through the existing transform pattern
  (`originalOrder3D`, `withoutIntegrate3D`, `step-allocations.gpu.test.ts:112`, `step-allocations.gpu.test.ts:134`).
- Fixed storage forbids allocation after construction (`solver.ts:976-978`); stage objects must
  allocate in the constructor in the same order, or the fixed-storage spies fail.
- Native sensors replace pipelines on live layouts (`ensureNativeSensors`, `solver.ts:1861`);
  pipeline ownership has to move with the stage that dispatches them.
- Unverified: that the split leaves performance unchanged (only the bench will say), that Dawn
  on the dev machine gives bitwise-identical results across a pipeline-creation reorder, and
  that bench structural numbers repeat exactly between runs.
- Unverified: three-destruction beyond `main` at `5276df8` (its other worktrees and branches
  were not read), and whether its demo's casts (`urban.ts:2138-2148`) matter to its owner.
- Not determined: how often `generation` would change in practice for an adaptive World under
  load, and whether consumers rebuilding bind groups on it costs anything measurable.

## Decisions for the owner

Approved 2026-12-03 by the project owner: every decision as recommended.

| # | Decision | Recommendation (approved 2026-12-03 as recommended) |
|---|---|---|
| 1 | Does the descriptor land before the split starts, or with it? | **Before** (PRs 1 and 2). three-destruction can then move off private fields in one upgrade, and the split PRs are checked against a written table |
| 2 | Which buffers does the descriptor promise to keep stable? | **Bodies, joints, joint info, contacts, manifolds, counters, hulls, filters.** List the rest (grid, pairs, hash, adjacency, colours, args, params, pass constants, statics, scratch) as internal: visible for tools and the storage budget, with no stability promise |
| 3 | Where is it exported? | **`three-avbd/advanced`, added beside the existing names**, with a version number. No existing `advanced` name changes |
| 4 | How does a consumer learn that a buffer was replaced? | **A `generation` number** in the live view, rather than events or callbacks. It matches what ContactWatch and three-destruction already do (compare and rebuild) |
| 5 | Split the one Params uniform per stage? | **No, not in this series.** Every shader reads it, and splitting changes WGSL and upload bytes. Revisit once the stages exist |
| 6 | Turn the built-in collision into an implementation of the existing collision-backend interface now? | **Not now.** Give it its own stage class in PR 6; merging the two paths is part of per-pair SDF dispatch, which is outside STE-3648 |
| 7 | Keep `layout.ts` at its path and `readContactList` in `solver.ts` until three-destruction moves to the descriptor? | **Yes.** It costs nothing and keeps its contract test meaningful during its upgrade; the descriptor's record fields then replace the WGSL and source-text parsing |
| 8 | What bench change blocks a split PR? | **Any structural number that differs, or a timing outside the baseline's own run-to-run spread, until explained in the PR.** The owner may set a fixed tolerance instead |
| 9 | 2D: same series or later? | **Same series, last (PR 7).** The topology host is shared from PR 4, so 2D stays consistent; its own move waits until 3D has proved the shape |

## Progress

- 2026-12-02: proposal written from `main` at `c3b13dd`. Nothing implemented; no benchmark run.
- 2026-12-03: the owner approved all nine decisions as recommended. PRs 1 (static descriptor)
  and 2 (live `buffers()`) started from `main` at `e0595cb`; no stage is extracted until the
  owner's go for PR 3.
- 2026-12-03: bench baseline for PRs 3 to 6, taken by the lead (not by the PR 1/2 worker): two
  runs of `pnpm bench3d:gpu small,paper` from `main` at `e0595cb`, M4 Max dev machine, headless
  Dawn. Kept in [`docs/measurements/split-baseline-2026-12-03-run1.json`](measurements/split-baseline-2026-12-03-run1.json)
  and [`-run2.json`](measurements/split-baseline-2026-12-03-run2.json), not in `docs/data/bench3d/`:
  the results page lists every file there as a machine column. Structural numbers (bodies,
  joints, contacts, colours, clashes, overflow, GPU bytes) were identical in both runs for all 7
  cases, so §7's "structural numbers repeat" holds for this pair. Spread, run 1 / run 2:

  | Case | Bodies | Contacts | Colours | Clashes | Overflow | GPU MB | Wall ms/step | GPU total ms |
  |---|---|---|---|---|---|---|---|---|
  | Wall smash 2k | 2002 | 19591 | 17 | 0 | 0 | 15.4 | 2.434 / 2.426 (-0.3%) | 2.032 / 2.032 (0.0%) |
  | Chain mail 1.6k | 1602 | 8 | 5 | 0 | 0 | 2.6 | 0.969 / 0.970 (+0.2%) | 0.852 / 0.852 (0.0%) |
  | Brick ring 9k | 9132 | 44173 | 10 | 0 | 0 | 44.9 | 1.452 / 1.453 (+0.1%) | 1.442 / 1.376 (-4.5%) |
  | Brick gables 6.7k | 6723 | 38115 | 7 | 0 | 0 | 17.0 | 0.817 / 0.812 (-0.6%) | 0.786 / 0.786 (0.0%) |
  | Jointed drop 6k | 6025 | 17658 | 19 | 0 | 0 | 13.6 | 2.907 / 2.909 (+0.1%) | 2.621 / 2.687 (+2.5%) |
  | Brick ring 110k | 110442 | 1167454 | 11 | 0 | 0 | 294.3 | 8.453 / 8.517 (+0.8%) | 8.258 / 8.389 (+1.6%) |
  | Jointed drop 34k (71k joints) | 34097 | 105440 | 30 | 0 | 0 | 104.6 | 5.881 / 6.073 (+3.3%) | 5.439 / 5.439 (0.0%) |

  Wall ms/step moved at most 0.8% except "Jointed drop 34k" (+3.3%). The GPU phase times are
  multiples of 0.065536 ms (the timestamp resolution this device reports), so a one-tick change
  in a small phase is several percent; compare them in ticks, not percent. PRs 1 and 2 change no
  encoding and are gated by `pnpm check` only (§6).
- 2026-12-03, PR 1: the static table is
  [`src/avbd3d/gpu/buffer-descriptor.ts`](../src/avbd3d/gpu/buffer-descriptor.ts)
  (`SOLVER_BUFFERS_3D`, one `BufferSpec` per §1 row, plus scan scratch, timing and read staging
  as their own rows). The solver's `createBuffer` calls and `storage-budget.ts` size from it;
  labels, usages, allocation order and bytes are unchanged. `tests/buffer-descriptor.test.ts`
  checks on a fake device that every buffer made (construction, steps, joint, statics, contact,
  pass-constant, hull and body growth, fixed storage, a pending readback) matches a row at the
  solver's capacities then, that every row is matched, and that the record fields equal the WGSL
  structs (`Body`, `Joint`, `Manifold`, `Contact`, `Params`, `RefPose`). Not exported yet (PR 2).
  Where the §5 sketch changed on contact with the code:
  - `capacity` is a list (`[]` for a fixed size), not one value: adjacency depends on bodies,
    joints and manifolds. The capacities also include `staticWords`, `passEntries` and
    `scannedBodies` (the adjacency scan covers `bodyCount + 1` in an adaptive solver, not the
    capacity), which §5's list lacked.
  - `usage` adds `scan` (a PrefixScan's per-level STORAGE sums and unlabelled 16-byte UNIFORM
    params; `bytes` is their sum), `query-resolve` and `map-read`.
  - `bytes` is `null` for read staging, which is sized per call. A ping-pong row's `bytes` is one
    half; its labels are `<label> 0` and `<label> 1` (`bufferLabels`).
  - The statics row's size comes back from the buffer itself (its capacity is the buffer's
    words), so the CPU test cannot catch a statics size drift; every other row's capacity is
    tracked apart from its buffer.
- 2026-12-03: PR 1 reviewed by the lead and squash-merged as `d41ea88` (#118).
- 2026-12-03, PR 2 (on `main` after PR 1): `GpuSolver3D.buffers()` returns `{ version, step,
  generation, bodies, joints, jointInfo, counters, contacts: { written, previous }, manifolds:
  { written, previous }, hulls, filters, capacities }` for the last submitted step. `generation`
  is incremented where joints (with joint info), both contact and manifold halves, or hulls are
  replaced, and nowhere else; statics, pass-constant and adjacency replacements do not move it.
  The descriptor, records, `SolverBuffers3D` and `BUFFER_DESCRIPTOR_VERSION` = 1 are exported
  from `three-avbd/advanced` beside the existing names. The Params flag bits in use on `main`
  (0-6) and the contact key bits (feature 0-25, standard sensor 26, SDF rolling 29, stick 31;
  SDF ids their own namespace) are data (`PARAMS_FLAG_BITS_3D`, `CONTACT_KEY_BITS_3D`); bit 7
  is not reserved for PR #70, whichever lands second takes the next free bit. Tests:
  `tests-gpu/solver-buffers.gpu.test.ts` (parity over steps; generation on joint, contact and
  hull growth and only then; an outside compute pass reading `written` contacts through the
  record offsets agrees with `readContactList`) and `tests/advanced-exports.test.ts`.
  Differences from §5/§6:
  - The existing getters are not rewritten as wrappers over `buffers()`: that would allocate the
    view and its capacities on every `contactStorage` read (World reads it each step while
    contact events are watched, `world.ts:1737`). They read the same fields, and the GPU test
    asserts they return the same handles.
  - The consumer pass in the GPU test is written here from the descriptor, not ported from
    three-destruction's peak shader (that repository was not read for this PR).
  - A solver whose starting hulls exceed the default hull storage grows it while being built,
    so its `generation` can start above 0.
- 2026-12-03, PR 3 (on `main` at `ec377d1`): `SolverStorage3D`
  ([`solver-storage.ts`](../src/avbd3d/gpu/solver-storage.ts)) owns every buffer `GpuSolver3D`
  makes, through the descriptor's rows (`described` moved with it): the body buffer (or the
  caller's, never destroyed), the fixed-size buffers and their starting uploads, timing, the
  grid, colour and adjacency scans, joint, contact, statics, hull and pass-constant growth and
  replacement, the parity, `bufferGeneration`, the capacities (`bufferCapacities()`), the
  fixed-storage guard (`assertCanAllocate`, `assembled`) and destroy. `GpuSolver3D` holds one
  (`storage`) and keeps the bind groups (`rebuildBindings`), layouts, pipelines, the CPU-side
  scene (joint-info mirror, hull allocator, no-collide table), the step encoding, readbacks and
  the capacity policy (when and how far to grow: `adapt`, `reserveCollisionCapacity`, the hull
  fit, the fixed-plan statics refusal). Labels, sizes, usages, allocation order, pipelines,
  bind groups, encode order and uploads are unchanged: the step trace digests and the
  fixed-storage spies pass with their expected values untouched. Not benchmarked here (the lead
  runs the comparison against the baseline above on an idle GPU). Where the shape met the code:
  - The constructor keeps its order by calling into the storage in three places: the storage's
    constructor makes the body buffer and the buffers that never grow (filters through hulls,
    then timing), the solver then makes its layouts and pipelines, then `makeScans()` and, with
    a plan, `makeFixed(plan)`. A throw inside the storage's constructor releases what it made
    (the solver cannot reach a half-built storage); later throws release it through `destroy`.
  - `rebuildBindings` stays in the solver until the stages own their groups (PRs 4 to 6); the
    allocations it made (adjacency, its scan, the starting statics) are `remakeAdjacency`.
  - `pairCapacity`, `manifoldCapacity` and `contactCapacity` on `GpuSolver3D` are now read-only
    getters over the storage; they were writable public fields that nothing assigns.
  - Contact reallocation clears `manifoldsValid` after the storage has grown rather than just
    before; the same on success, and a refused allocation now leaves it as it was.
  - The storage keeps the solver's old private field names (`jointBuffer`, `contactBuffers`,
    `counterBuffer`, `parity`, ...), so a test's cast moves by one `.storage` hop. The private
    fields three-destruction casts (§3) are now under `storage`; it is pinned to 0.3.0, and
    `buffers()` is the supported way off them.
- 2026-12-03, PR 3 bench, run by the lead on the M4 Max with the GPU otherwise idle: two runs of
  `pnpm bench3d:gpu small,paper` on the PR 3 branch. Structural numbers (bodies, contacts,
  colours, clashes, overflow) match the baseline in all 7 cases. Wall ms/step is within the
  baseline's spread except "Brick ring 110k": 8.88 / 8.88 against the baseline's 8.45 / 8.52
  (+4.6%), with the difference in the solve phase. Control: that case run three times each on
  `main` (`ec377d1`) and on the branch, interleaved, gave 8.95, 8.65, 8.71 on `main` and 8.96,
  8.75, 8.68 on the branch, with identical GPU phase times in two of the three pairs. The shift
  is the machine's since the baseline was taken, not this change. For PRs 4 to 6, compare against
  `main` run in the same session, interleaved, rather than against the dated baseline alone.
- 2026-12-03, PR 4 (on `main` at `a13b026`): `TopologyStage`
  ([`src/core/topology-stage.ts`](../src/core/topology-stage.ts)), used by `GpuSolver3D` only.
  It owns the topology bind-group layout (`topology 3d`, the shared eight bindings plus the
  solver's extra ones), the twelve topology pipelines (one module from the solver's
  `makeTopologyWGSL` text) and the two per-parity bind groups, and encodes the adjacency phase
  (degree, adjacency scan, fill, sort) and the colouring phase (compact, mark, rounds unless the
  colours are fixed, count, histogram scan, starts, scatter, then `argsColors`). Its buffers and
  scans come from the storage through a dimension-neutral `TopologyStorage` interface, which
  `SolverStorage3D` satisfies as it is; `src/core/` imports nothing from `src/avbd3d/`. The
  solver keeps the colouring policy (`colorCap`, `colorRounds`, `fixedColors`, `adaptColors`),
  the phase passes (`beginPhase`) and the adjacency-head clear. Labels, sizes, usages,
  allocation order, shader text, layouts' entries, bind-group creation and first-use order,
  encode order, dispatches and uploads are unchanged: the step trace digests, the bit-exact
  pending-colour tests and every other test pass with no test edited. Where the shape met the code:
  - The args module (`argsPrev`, `argsPairs`, `argsContacts`, `argsColors`) stays the solver's,
    shared with collision; the stage dispatches `argsColors` with the pipeline and group the
    solver passes at encode time (`pipes.argsColors`, read each step, which
    `pending-colors.gpu.test.ts` still replaces for its old-schedule case).
  - The stage is made where the topology pipelines were (between contacts and solve, so pipeline
    creation order holds); its layout is therefore made there too rather than in
    `createLayouts`, which has no observable effect.
  - Its groups are remade from `rebuildBindings` (which also remakes adjacency), not on
    `generation`: adjacency replacement does not move `generation` (PR 2).
  - `encodeColoring` takes positional arguments so a step allocates nothing for it.
  - 2D is unchanged (PR 7); its topology entry list is the same, but it does not dispatch
    `colorScatter` and never skips the colouring, so it will need an option there.
- 2026-12-03, PR 4 bench, M4 Max, headless Dawn, GPU otherwise idle: `pnpm bench3d:gpu
  small,paper` on the branch and on a detached `main` (`a13b026`) checkout in the same session,
  in the order main, branch, main, branch, then branch, main. Structural numbers (bodies,
  joints, contacts, colours, clashes, overflow, GPU bytes) are identical in all 7 cases in all six
  runs, and equal the baseline's. Wall ms/step, main runs 1/2/3 against branch runs 1/2/3:

  | Case | Bodies | Contacts | Colours | Clashes | Overflow | main wall ms/step | branch wall ms/step |
  |---|---|---|---|---|---|---|---|
  | Wall smash 2k | 2002 | 19591 | 17 | 0 | 0 | 2.407 / 2.457 / 2.471 | 2.431 / 2.547 / 2.609 |
  | Chain mail 1.6k | 1602 | 8 | 5 | 0 | 0 | 0.964 / 0.992 / 0.984 | 0.979 / 1.031 / 0.989 |
  | Brick ring 9k | 9132 | 44173 | 10 | 0 | 0 | 1.454 / 1.504 / 1.449 | 1.450 / 1.452 / 1.450 |
  | Brick gables 6.7k | 6723 | 38115 | 7 | 0 | 0 | 0.803 / 0.819 / 0.802 | 0.813 / 0.809 / 0.807 |
  | Jointed drop 6k | 6025 | 17658 | 19 | 0 | 0 | 2.912 / 2.936 / 2.916 | 2.907 / 2.950 / 2.910 |
  | Brick ring 110k | 110442 | 1167454 | 11 | 0 | 0 | 8.655 / 8.768 / 8.849 | 8.698 / 8.849 / 8.915 |
  | Jointed drop 34k (71k joints) | 34097 | 105440 | 30 | 0 | 0 | 6.032 / 6.142 / 6.085 | 6.056 / 6.250 / 5.983 |

  GPU phase times agree to within one 0.065536 ms tick per phase between the two. Wall times
  crept up through the session on both checkouts; the branch is within main's own spread except
  the first two cases (each process's first), which read 1% to 6% higher on the branch in each
  pair. Control: those two cases alone, eight alternating runs (branch, main, main, branch,
  branch, main, main, branch): Wall smash 2k 2.45 / 2.59 / 2.59 / 2.61 on the branch against
  2.67 / 2.52 / 2.61 / 2.69 on `main`, Chain mail 1.6k 1.00 / 1.05 / 1.09 / 1.00 against
  1.09 / 1.03 / 1.11 / 1.05. The branch is not slower; the earlier gap was run-to-run noise.
  Not measured on the M1 or GTX 1080.
- 2026-12-03, PR 5 (on `main` at `349648c`): `SolveStage3D`
  ([`solve-stage.ts`](../src/avbd3d/gpu/solve-stage.ts)), with the three named changes of
  [DEFORMABLES_DESIGN §6](DEFORMABLES_DESIGN.md#6-what-pr-5-and-pr-6-must-look-like-so-d1-lands-without-rewriting-them)
  and no particle, element or targets code. It owns the solve, integrate and pass-constant layouts,
  the pipelines `warmStartJoints`, `warmStartBodies`, `primal`, `primalSparse`, `dual`,
  `updateVelocities` and the lazily made `prepareWorldAnchors`, their native-sensor variants
  (made by the stage, adopted after `ensureNativeSensors` has made everything else), the two
  per-parity solve groups, the integrate group, and the pass-constant group, memory and upload
  (`writePassConstants`, `fixPass`). `encode(pass, input)` writes the whole solve phase from a
  `SolveInput` (parity, body count, joint count, iterations, colour cap, sparse tail, live world
  anchors) that the solver rewrites each step (one record, so a step allocates nothing). The solver
  keeps the sparse-tail choice, the live-anchor scan, `writeParams`, the phase passes and the
  colour policy. Labels, bindings, shader text, creation order of the pipelines, bind-group
  creation order, encode order, dispatches and uploads are unchanged: the step trace digests and
  every other test pass with their expected values untouched. The three changes:
  1. `primalPasses`: a list of `{ pipeline, argsSlot }`, one entry today (`primal`, `IA_COLOR`);
     colour `c` dispatches at `argsSlot + 3c`. The pipeline is set once per iteration, and again
     only when the next entry's differs, so one entry encodes exactly today's commands.
  2. `prePasses`: an ordered list of `{ label, pipeline, layout, group, rebind, workgroups }`:
     `warmStartJoints` (solve layout), `prepareWorldAnchors` (solve layout, pipeline null until the
     first anchor), `warmStartBodies` (integrate layout, own group, `rebind`). A pass with `rebind`
     binds its own group 0 and pass entry 0 and the solve group and entry 0 are bound after it; a
     pass added at the front is encoded first with no change to `encode` (tested).
  3. `tests/solve-stage.test.ts` (fake device, the pattern of `tests/gravity-scale.test.ts`): the
     solve layout binds 8 storage buffers, integrate 2, every pre-pass layout at most 8, and the
     topology layout is recorded at exactly 8, at a device limit of 8 and of 9 and with a custom
     solve module; plus the two list tests above.
  Where the shape met the code:
  - SOLVER_SPLIT §2 lists `warmStartJoints` among the solve pipelines and the design names only the
    body warm start and the anchor preparation as pre-passes; all three are in the list, in
    today's order (joints, anchors, bodies), so a front pass runs before the joint warm start.
  - The first `setBindGroup(0, solve)` and `setPass(0)` are encoded even when no pre-pass
    dispatches (a step with no joints and no anchors), as before; the trace pins this.
  - `warmStartBodies` under a custom solve module has `group: null` and `rebind: true`: it sets pass
    entry 0 and restores the solve group, as before (an extra bind of the same group is not added).
  - The solve layouts are made in the stage's constructor, between the topology and args
    pipelines, not in `createLayouts` (no observable effect, as in PR 4).
  - Test casts moved onto the stage by one hop, none weakened: `tests/world-anchors.test.ts`
    (`solve.worldAnchorPipeline`, `solve.solveLayout`, `solve.passLayout`, `solve.groups`) and
    `tests/sensor-preparation.test.ts` (a `pipesOf` helper merges the stage's primal, dual and sparse
    tail into the solver's `pipes` so the "replaces only affected pipelines" assertions are the same).
  - D1 notes: `bodyCount` stays "block slots dispatched" and `jointCount` "records in the constraint
    table" as in DEFORMABLES_DESIGN §6; a second `primalPasses` entry is dispatched for every dense
    colour but the sparse tail stays rigid-only. `SolveInput` has no particle fields yet.
- 2026-12-03, PR 5 checks and bench: `pnpm check` 747 CPU tests (744 + the 3 new) and 325 GPU tests
  on headless Dawn, 0 failed, 0 skipped (before: 744 and 325). Bench on the M4 Max, GPU
  otherwise idle, `pnpm bench3d:gpu small,paper` on a detached `main` (`349648c`) and on the branch
  in the same session, interleaved main, branch, main, branch. Structural numbers (bodies,
  contacts, colours, clashes, overflow, GPU MB) are identical in all 7 cases in all four runs.
  Wall ms/step, main 1 / main 2 against branch 1 / branch 2:

  | Case | main | branch |
  |---|---|---|
  | Wall smash 2k | 2.63 / 2.52 | 2.62 / 2.50 |
  | Chain mail 1.6k | 1.00 / 1.00 | 0.99 / 1.02 |
  | Brick ring 9k | 1.48 / 1.46 | 1.48 / 1.46 |
  | Brick gables 6.7k | 0.81 / 0.83 | 0.80 / 0.81 |
  | Jointed drop 6k | 2.96 / 2.92 | 2.93 / 2.94 |
  | Brick ring 110k | 8.86 / 8.74 | 8.75 / 8.80 |
  | Jointed drop 34k (71k joints) | 6.14 / 6.22 | 6.24 / 6.18 |

  The branch is within main's own run-to-run spread in every case. GPU totals agree to within one
  0.065536 ms tick per phase (solve ms, main against branch: 4.98 / 5.05 against 4.92 / 4.98 on the 110k ring,
  2.03 / 1.97 against 2.10 / 2.03 on the 6k drop). Not measured on the M1 or GTX 1080.
  For PR 6: `CollisionStage3D` takes `ensureNativeSensors`' `narrowphase` and `prepareSensors`
  pipelines and the sensor groups; the stage's `makeNativeSensorPipelines` /
  `useNativeSensorPipelines` pair shows the split (build everything first, adopt after).
- 2026-12-03, PR 6 (on `main` at `daf2df2`): `CollisionStage3D`
  ([`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts)), no particle, element or targets
  code and no WGSL change. It owns the broadphase, contacts, args, refs and sensor-preparation
  layouts, the pipelines (`beginFrame`, `gridCount`, `gridScatter`, `findPairs`, `findFixedLarge`,
  `updateRefs`, `hashInsert`, `narrowphase`, `reuseManifolds`, the four args kernels, `prepareSensors`),
  the broadphase, contacts (two parities), args and refs groups and the sensor groups, and
  `encode(pass, input)` for the whole collision phase, from a `CollisionInput` the solver rewrites each
  step (parity, `bodyCount` as block slots dispatched, the backend, and four booleans: `updateRefs`,
  `reuseManifolds`, `fixedLarge`, `prepareSensors`; one record, so a step allocates nothing for it). The
  backend's context is built in the stage from the storage, as before; the SDF bridge and its
  context type are untouched. The native sensors' collision side is a build-then-adopt pair like the
  solve stage's: `makeNativeSensorPipelines()` makes the narrowphase (the hull variant once hulls
  compiled), the sensor layout, `prepareSensors` and both groups, and `useNativeSensorPipelines`
  adopts them after the solve stage's have also been made; a throw at any boundary leaves the solver
  as it was (`tests/sensor-preparation.test.ts` passes unedited in its assertions). Labels,
  bindings, shader text, encode order, dispatches and uploads are unchanged: the step trace digests
  and every other test pass with their expected values untouched. Where the shape met the code:
  - The args module (`argsPrev`, `argsPairs`, `argsContacts`, `argsColors`) moved here, as collision
    dispatches three of its four kernels; PR 4's note left it in the solver. The topology stage
    still gets its `argsColors` pipeline and group at encode time, now from `collision.argsColors` and
    `collision.argsGroup` (read each step, so `pending-colors.gpu.test.ts` can still replace it).
  - The installed backend stays owned by `GpuSolver3D` (`setCollisionBackend`, `activeCollisionBackend`,
    `assertBackendSwitchAllowed`, destroy), and the stage encodes whatever `CollisionInput.backend`
    holds: its refusals read the solver's lifecycle and sensor state, and the backend's `prepare`
    takes the solver. decision 6 (merging the two paths) is untouched.
  - The broadphase configuration (`cellSize`, `fineCellSize`, `coarseDynamic`, the large list, the
    no-collide table) and `uploadStatics` stay in the solver with the CPU scene: they are scene
    bookkeeping that `writeParams` reads, not collision encoding. The solver evaluates
    `fixedLarge` only on a detecting built-in step, as the `some` call ran before.
  - The stage's layouts and all its pipelines are made in its constructor, before the topology and
    solve stages: the args pipelines used to be made after the solve stage, so pipeline creation
    order differs (use order does not), and in `rebuildBindings` the collision groups, args and refs
    are created before the topology and solve groups. Native activation now creates the
    narrowphase, sensor layout, `prepareSensors` and sensor groups before the solve stage's primal,
    dual and sparse pipelines (it was narrowphase, solve pipelines, `prepareSensors`, groups).
  - `GpuSolver3D` lost `layouts`, `pipes`, `groups`, `sensorLayout`, `sensorGroups`,
    `contactShaders`, `hullShaders`, `createLayouts` and its `run` helpers. Test casts moved onto the
    stage by one hop, none weakened: `tests/sensor-preparation.test.ts` (`pipesOf`,
    `sensorGroups`, `sensorLayout`, `pipes.narrowphase`), `tests/world-sensors.test.ts`
    (`pipes.prepareSensors`) and `tests-gpu/pending-colors.gpu.test.ts` (`layouts.args`,
    `pipes.argsColors`). `sensorFlags` and `nativeSensors` stay on the solver (scene state).
  - D1/D2 (DEFORMABLES_DESIGN §6): the stage takes the dispatch count as `CollisionInput.bodyCount`.
  - Left in `solver.ts` after PR 6 (2084 lines, from 2193): about 300 lines of types, options and
    CPU helpers, 200 of the hull allocator, pair estimate and Morton order, 180 of state and
    getters, 180 of construction and bindings, 290 of body, joint and statics writes, 145 of hull
    lifecycle, 400 of scene edits and native-sensor flags, 235 of params, backend switching and the
    step, 145 of readbacks, the capacity policy and destroy.
- 2026-12-03, PR 6 checks and bench: `pnpm check` 747 CPU and 325 GPU tests on headless Dawn (M4
  Max), 0 failed, 0 skipped (unchanged: no test added). Bench on the M4 Max, GPU otherwise idle,
  `pnpm bench3d:gpu small,paper` on a detached `main` (`daf2df2`) checkout and on the branch in the
  same session, interleaved main, branch, main, branch. Structural numbers (bodies, contacts,
  colours, clashes, overflow, buffer MB) are identical in all 7 cases in all four runs. Wall
  ms/step, main 1 / main 2 against branch 1 / branch 2:

  | Case | main | branch |
  |---|---|---|
  | Wall smash 2k | 2.53 / 2.52 | 2.47 / 2.52 |
  | Chain mail 1.6k | 1.03 / 1.00 | 0.99 / 1.02 |
  | Brick ring 9k | 1.46 / 1.45 | 1.45 / 1.46 |
  | Brick gables 6.7k | 0.81 / 0.82 | 0.81 / 0.81 |
  | Jointed drop 6k | 2.89 / 2.92 | 2.91 / 2.90 |
  | Brick ring 110k | 8.69 / 8.72 | 8.58 / 8.60 |
  | Jointed drop 34k (71k joints) | 6.12 / 6.04 | 6.08 / 6.00 |

  The branch is within main's own spread in every case (the 110k ring reads 1.2% to 1.4% lower on the
  branch in both pairs, not claimed as a gain). GPU phase times agree to within one 0.065536 ms tick
  per phase (collision on the 110k ring: 2.95 / 2.95 on main, 2.95 / 2.88 on the branch). Not
  measured on the M1 or GTX 1080. Remaining: PR 7 (2D adopts `BufferSpec`, `TopologyStage` and the
  stage shape, with `pnpm bench2d:gpu` before and after); PR #70 (STE-3649) rebases onto this.
- 2026-12-03, PR 7 part 1 (on `main` at `dc47123`, STE-3667): the 2D GPU solver gets the storage and
  topology half of the stage shape. The document's PR 7 line ("2D adopts `BufferSpec`,
  `TopologyStage`, stage shape") and §5 ("its own table, collision and solve stages") leave the 2D
  scope open past those names, and part 1 alone is about 1,100 changed lines (counting the moved
  3D helpers and a new test), so the PR is delivered as: part 1 (this), part 2 `SolveStage2D`, part 3 `CollisionStage2D`. Nothing is
  half-moved: each stage below is fully out of `GpuSolver2D`, and the solve and collision
  encodes, layouts, pipelines and bind groups are still entirely in it.
  - [`core/buffer-spec.ts`](../src/core/buffer-spec.ts) holds what the 3D descriptor already had
    that is not 3D: the row type `BufferSpec<C, N>` (generic in the capacities and their names),
    `RecordField`/`RecordLayout`, the usage and access types, the record helpers, `pow2AtLeast`,
    `scanBytes`, `bufferLabels` and `bufferUsage`. They moved from `avbd3d/gpu/buffer-descriptor.ts`
    with the code unchanged; that file imports them and re-exports the same names, and its
    `BufferSpec` is now an interface extending `BufferSpec<BufferCapacities3D, CapacityName>`, so
    everything `three-avbd/advanced` exports keeps its name and structure (`pnpm build:lib` passes).
  - [`avbd2d/gpu/buffer-descriptor.ts`](../src/avbd2d/gpu/buffer-descriptor.ts) is
    `SOLVER_BUFFERS_2D`: 20 rows (no manifolds, hulls, filters, aux or reference poses; contacts are
    the topology items), labels as `GpuSolver2D` always made them, with records for bodies, joints,
    joint info, contacts, pairs, counters and params and the capacity set `bodies, joints, pairs,
    contacts, staticWords, passEntries, scannedBodies`. All rows are `internal`: 2D has no
    `buffers()` and is not exported, so nothing is promised.
  - [`avbd2d/gpu/solver-storage.ts`](../src/avbd2d/gpu/solver-storage.ts) is `SolverStorage2D`:
    allocation in the old order (body, grid, counters, args, colours, params, timing; then joints;
    then pairs, contact hash, contacts 0 and 1; then adjacency, adjacency scan, statics), joint and
    contact growth with the copy, the adjacency and its scan, statics and pass-constant
    replacement, the contact parity, the capacities and destroy. `GpuSolver2D` keeps `bodyCapacity`,
    `pairCapacity` and `contactCapacity` as read-only getters over it.
  - The topology stage is the shared `TopologyStage`. 2D needed one option the 3D shape did not:
    `argsBeforeScatter`. 2D dispatches `argsColors` between `colorStarts` and `colorScatter` (its
    colour arguments read only the colour starts), where 3D must dispatch it after the scatter (its
    arguments read the clashing-colour mask the scatter writes). The option keeps 2D's order, so
    the trace digest holds; without it the encode order would have changed.
  - Docs against code: PR 4's note above says 2D "does not dispatch `colorScatter` and never skips
    the colouring". The code dispatches `colorScatter` (`avbd2d/gpu/solver.ts` before this PR,
    line 558) and never skips the colouring; the only difference was the args position, which the
    option now carries. `fixedColors` is `false` for 2D.
  - Unchanged: labels, bindings, shader text, dispatch order and counts, uploads, bind-group
    creation order (the topology groups are still made between the contact and solve groups). The
    pipeline creation order differs as in PR 4 (the topology pipelines are made with the stage,
    before the broadphase pipelines); it is not observable in the trace.
  - Tests: [`tests/buffer-descriptor-2d.test.ts`](../tests/buffer-descriptor-2d.test.ts) (new, 4
    tests, fake device: every buffer through construction, steps, joint, contact, pass-constant and
    adjacency-scan growth and a caller's body buffer matches a row and every row is matched; the
    sizes against the old arithmetic written out; unique labels; records against the WGSL structs).
    No existing test was edited, so there are no private-field access-path changes: no test read a
    private field of `GpuSolver2D`.
- 2026-12-03, PR 7 part 1 checks and bench: see the PR description for the numbers; summary here.
  `pnpm check`: 751 CPU tests (747 + 4 new) and 325 GPU tests on headless Dawn (M4 Max), 0 failed, 0
  skipped; `TRACE_2D` and the 2D oracle fixtures untouched and passing. `pnpm bench2d:gpu` (10
  iterations), main (`dc47123`, detached checkout) and the branch interleaved in the same session,
  GPU otherwise idle, four runs each. The bench's structural numbers are not exactly repeatable
  where the scene is chaotic: on `main` alone, `pyramid 200` contacts read 44106, 43136, 44154 and
  43470, and `wrecking ball 400x100` contacts 52245 to 59343 with 10 to 12 colours; the branch's
  ranges (43688 to 44927, 56271 to 58558 with 12 colours) overlap. Bodies, colours, clashes (0)
  and overflow (0) are otherwise equal in all eight runs, and the lattices, `pyramid 100` and
  `box rain 900x100` are identical in all eight. A stronger check than the bench's counts: the
  final GPU bodies, joints, colours and counters of the lattice 128, pyramid 30 and 100 and box
  rain 200x50 scenes after 60 to 120 steps hash identically on `main` and on the branch, twice
  each (the wrecking-ball scene differs between two runs of `main` itself, so it is no check).
  Wall ms/step per run (main / branch, four runs each, a few cases): lattice 512² 17.4, 17.3, 21.4,
  18.6 / 18.1, 17.1, 16.4, 18.2; pyramid 200 2.1, 2.1, 3.3, 2.3 / 2.4, 2.0, 2.7, 2.2; box rain
  900x100 3.3, 2.6, 4.9, 3.9 / 2.7, 2.6, 4.4, 4.0. The branch is inside `main`'s own run-to-run
  spread in every case (that spread is wide: up to about 1.5x on the same build). Not measured on
  the M1 or GTX 1080.
  Remaining: PR 7 part 2 (`SolveStage2D`: the solve and pass-constant layouts, the
  `warmStartJoints`, `warmStartBodies`, `primal`, `primalScan`, `dual`, `refreshStick` and
  `updateVelocities` pipelines, the solve and pass groups, `writePassConstants` and the solve
  encode) and part 3 (`CollisionStage2D`: broadphase, contacts and args layouts, pipelines and
  groups, and the collision encode). Neither needs a new shared abstraction; 2D's solve has no
  pre-pass or primal-pass lists to generalise.
- 2026-12-03, PR 7 part 2 (on `main` at `8d19974`, STE-3667): `SolveStage2D`
  ([`avbd2d/gpu/solve-stage.ts`](../src/avbd2d/gpu/solve-stage.ts), 168 lines) takes the solve phase
  out of `GpuSolver2D`: the solve and pass-constant layouts (labels `solve` and `pass`), the
  `warmStartJoints`, `warmStartBodies`, `primal`, `primalScan`, `dual`, `refreshStick` and
  `updateVelocities` pipelines, the two per-parity solve groups, the pass-constant group, its upload
  memory and dynamic offset, `writePassConstants` and the solve encode. It takes the storage (the
  `SolveStorage2D` fields `SolverStorage2D` already has) and a per-step `SolveInput2D` record built in
  `step()`: parity, body and joint counts, iterations, colour cap, alpha, `postStabilize` and
  `primalScan`. `GpuSolver2D` keeps `primalMode` and `params` and passes their values in. No WGSL, label,
  binding, entry point, dispatch order or upload changed; the solve groups are still made between the
  topology and args groups. Unlike 3D, the stage has no pre-pass or primal-pass lists, no integrate
  layout and no custom module: 2D's solve has one layout, one pass list and one module, so none of
  those were copied and no abstraction is shared with `SolveStage3D`. `solver.ts` lost 93 lines and
  gained 14; the stage is new (the part is about 275 changed lines in code).
  - Tests: no test was added or edited; none read a private field that moved (the one private access,
    `tests/buffer-descriptor-2d.test.ts`, reads `storage`, which did not move). `TRACE_2D`, the 2D
    oracle fixtures and every assertion are untouched.
  - Checks: `pnpm check` on `main` (`8d19974`, run in a temporary worktree) 771 CPU and 332 GPU
    tests on headless Dawn (M4 Max), 0 failed, 0 skipped; on the branch the same 771 and 332, 0
    failed, 0 skipped, typecheck, `vite build` and `build:lib` passing.
  - Bit-for-bit: the final GPU bodies, joints, colours and counters of lattice 128 (60 steps),
    pyramid 30, pyramid 100 and box rain 200x50 (120 steps, `adapt` every 60) hash identically on
    `main` and on the branch, twice each, and again in five variants (`vbd`, `primalMode = 'scan'`,
    `postStabilize` on and off, `splitPasses`; the `vbd` hashes differ from the default ones, so the
    variants do take effect).
  - Bench (`pnpm bench2d:gpu`, 10 iterations, M4 Max, GPU idle, interleaved main, branch, main,
    branch, no waiting for another bench). Wall ms/step, main / branch (two runs each): lattice 128
    1.00, 1.01 / 1.02, 1.01; lattice 320 4.36, 4.42 / 4.37, 4.35; lattice 512 13.75, 13.74 / 13.92,
    13.73; pyramid 100 1.47, 1.48 / 1.48, 1.49; pyramid 200 1.75, 1.76 / 1.73, 1.83; wrecking ball
    2.29, 2.40 / 2.40, 2.31; box rain 900x100 2.54, 2.53 / 2.54, 2.56. Every branch value is inside
    or within 0.2 ms of `main`'s own two runs (lattice 512 is the widest: 13.74 and 13.75 on main,
    13.92 and 13.73 on the branch, so the first branch run is 1.3% above and the second equal). GPU
    `solve` phase, same order: lattice 512 11.86, 11.86 / 12.06, 11.86; pyramid 200 2.10, 2.10 /
    1.70, 2.03 (the first branch run read lower in every phase, 1.97 ms total against 2.49 on
    main's first run; unexplained run-to-run variation, not claimed as a gain); box rain 2.23, 2.16 /
    2.16, 2.16. Contact counts on pyramid 200 and the
    wrecking ball differ between runs of `main` itself (44963 to 45400; 56864 to 59237), as part 1
    found. Not measured on the M1 or GTX 1080.
  Remaining: PR 7 part 3 (`CollisionStage2D`), the next note.
- 2026-12-03, PR 7 part 3 (stacked on part 2, STE-3667): `CollisionStage2D`
  ([`avbd2d/gpu/collision-stage.ts`](../src/avbd2d/gpu/collision-stage.ts), 136 lines) takes the
  collision phase out of `GpuSolver2D`: the broadphase, contacts and args layouts (labels
  `broadphase`, `contacts`, `args`), the `beginFrame`, `gridCount`, `gridScatter`, `findPairs`,
  `hashInsert`, `narrowphase`, `argsPrev`, `argsPairs`, `argsContacts` and `argsColors` pipelines, the
  broad, per-parity contacts and args groups, and the collision encode (the grid scan is the
  storage's and is encoded by the stage). It takes the storage and a per-step `CollisionInput2D`
  (parity, body count); the topology stage's colouring still takes `argsColors` and the args group,
  now from the stage's `argsColors` and `argsGroup` getters, as in 3D. No WGSL, label, binding, entry
  point, dispatch order or upload changed. The bind groups of the three stages are now made stage by
  stage (collision, topology, solve) rather than collision, topology, solve with the args group last;
  the trace identifies groups by first use, not creation, and the group count is unchanged. 2D has no
  manifolds, refs, hulls, filters, sensors, backend or custom contacts module, so none of those 3D
  options exist on the stage. `solver.ts` went from 743 lines on `main` to 590 over the two parts.
  - Tests: none added or edited; no private-field access path changed (no test read a field that
    moved).
  - Checks: `pnpm check` 771 CPU and 332 GPU tests on headless Dawn (M4 Max), 0 failed, 0 skipped
    (the same counts as `main` at `8d19974`); `TRACE_2D`, the 2D fixtures and every assertion
    untouched.
  - Bit-for-bit: the same four scenes after 60 to 120 steps hash identically on `main` and the
    branch (default and four variants: `vbd`, `primalMode = 'scan'`, `postStabilize` off,
    `splitPasses`), and the branch's default hashes equal part 2's.
  - Bench (`pnpm bench2d:gpu`, 10 iterations, M4 Max, GPU idle, no waiting), two interleaved sets of
    main, branch, main, branch. Set 1 wall ms/step, main / branch (two runs each): lattice 128 1.01,
    1.01 / 0.99, 0.98; lattice 320 4.51, 4.30 / 4.52, 4.53; lattice 512 13.79, 13.77 / 13.93, 17.42;
    pyramid 100 1.48, 1.48 / 1.47, 1.53; pyramid 200 1.72, 1.75 / 1.73, 1.73; wrecking ball 2.27, 2.36 /
    2.39, 2.36; box rain 900x100 2.57, 2.65 / 2.54, 2.55. The 17.42 ms lattice 512 run (the GPU
    `solve` phase read 13.04 against 11.9) is an outlier of the kind part 1 saw on `main`
    (up to about 1.5x); set 2 (the same four runs, other cases not recorded here):
    lattice 512 13.98, 13.90 / 13.88, 13.86; lattice 320 4.37, 4.36 / 4.37, 4.30; pyramid 200 1.74, 1.74
    / 1.76, 1.75; box rain 2.55, 2.52 / 2.54, 2.52; lattice 128 1.01, 1.01 / 1.01, 1.01. Apart from
    that one run the branch is inside `main`'s own spread in every case; no gain or loss is claimed.
    Not measured on the M1 or GTX 1080.
  - The 2D split is complete: storage, topology, solve and collision are stages of `GpuSolver2D`
    (PR 7, the last of the series, once parts 2 and 3 merge).
    What `solver.ts` keeps, by responsibility: the CPU mirror and scene edits (`uploadBodies`,
    `uploadJoints`, `uploadStatics`, `addBody`, `appendJoint`, `setWorldAnchor`, `disableConstraint`,
    `seedContactsFrom`), the per-step params record (`writeParams`) and the step encoder and its phase
    and timing passes, the capacity policy (`adapt`, `capacityCanGrow`, the grow-and-rebind calls),
    the readbacks and `readStats`, and destroy. The 2D `src/avbd2d/gpu/` has no second PR queued;
    anything further (for example moving the scene-upload code out) is not part of the document's plan.
- 2026-12-03, D1-3 (STE-3654, [DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md) §2.3 and its dated
  corrections): two stage contracts gained an opt-in variant, unused by rigid-only solvers (their
  modules, layouts, buffers, uploads and dispatches are unchanged, trace digests untouched).
  `SolveStage3D` takes `particles: true` and appends `{ primalParticles, IA_PCOLOR }` to
  `primalPasses` (a sibling module on the same solve and pass layouts; refused with a custom solve
  module); after `primalSparse`, entries past the first are dispatched once per sparse-tail colour,
  so the tail stays rigid-only and no particle of a tail colour is skipped. `TopologyStage` is
  unchanged as host code, but `makeTopologyWGSL(…, particleHistogram)` gives a particle solver a
  rigid-first histogram so the colour starts (what `primal` reads) cover rigid bodies only.
- 2026-12-03, PR #70 (STE-3649) updated onto the stage structure: the witness takes Params flag
  bit 7 (listed in `PARAMS_FLAG_BITS_3D`; the line above saying bit 7 was unreserved is the state
  before this update) and is a separate contacts module made by `CollisionStage3D.useBoxWitness`, so
  the default modules' text and the pinned hashes are unchanged; see
  [BOX_DEPTH_WITNESS_2026-11-03.md](BOX_DEPTH_WITNESS_2026-11-03.md).
