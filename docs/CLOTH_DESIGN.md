# Cloth (D3): edge strain limits, quadratic bending, cloth collision, `addCloth` — design proposal, 2026-12-03, STE-3653

Status: **proposal, awaiting the owner's approval. No library, shader, solver, test or fixture is changed
by it.** Source inspected: `main` at `8e09311` ("STE-3655: Scene spec version 3 … (D2-7)"); every
`file:line` below is at that commit. It builds on the approved and implemented
[deformables design](DEFORMABLES_DESIGN.md) (D1, "DEFORMABLES" below) and
[skeleton coupling design](SKELETON_COUPLING_DESIGN.md) (D2, "SKELETON" below), whose phase table lists
D3 as "membrane, bending, strain-limit and aerodynamic elements; needs the four-endpoint topology"
(DEFORMABLES §3.5). Parent issue STE-3653 (the deformables programme); I had no Linear access and
did not check which child issue D3 will use.

What was run (all on the M4 Max dev machine; **no claim is made for the M1 or GTX 1080**):
- `scripts/cloth-stretch.ts` (new): 240 runs of hanging mass-spring sheets on the GPU through the public
  `World` (headless Dawn), sweeping size, pinning, stiffness, hard elements, iterations and steps per
  frame; structural stretch at its peak and at rest. Data:
  [`measurements/cloth-stretch-2026-12-03.json`](measurements/cloth-stretch-2026-12-03.json).
- `scripts/cloth-ramp-ref.ts` (new): the same sheet on the CPU reference with script-local subclasses
  of `DistanceConstraint` (penalty floors; a one-sided strain-limit row), to test two candidate fixes
  before proposing them. Nothing under `src/` changed. Data:
  [`measurements/cloth-ramp-ref-2026-12-03.json`](measurements/cloth-ramp-ref-2026-12-03.json).
- `scripts/cloth-colours.ts` (new): colour counts of the element graphs D3 would create, built today
  from distance elements standing in for triangle and bending elements. Data:
  [`measurements/cloth-colours-2026-12-03.json`](measurements/cloth-colours-2026-12-03.json).
- Greps and reads of the source, D1/D2 design notes and FINDINGS, and the owner's VBD and AVBD paper
  notes (Obsidian, 2026-12-03). Neither paper's PDF was opened; **anything about the papers beyond those
  notes is from memory and marked "(unverified)"**.

Other agents' GPU benches and GPU tests ran during parts of the GPU runs (each script records what it
saw), so the wall times below carry that load. Strain and colour numbers do not depend on load.

## Conclusion first

- **Today's sheets do not stretch at rest; they stretch while the load changes.** A sheet pinned along
  its top or hung by two corners settles under 1% at 2e4 N/m (worst at rest: 2.7% at 2e3, material
  stretch), but its first swing peaks at 10.6% (21 × 21 at 5 cm) and 41% (41 × 41 at 2.5 cm) with 10
  iterations at 60 Hz, **the same at 2e4 and 2e5 N/m**: the penalty ramp, not the material, sets the
  stiffness while the load arrives (§3). The flag's 15.8%/20.5% and the running capes' 12% (D1-8, D2-8)
  are this transient, not a failure to converge at rest.
- **What reduces it, measured:** hard elements (λ carries the load between steps) and more iterations.
  Corner-hung 21 × 21: hard at 20 iterations peaks at 1.3% for the cost of 20 iterations, where ramped
  elements need 40 iterations (2.6%) or 4 steps of 10 (2.4%). At 2.5 cm only hard at 40 iterations got
  under 2% (1.3%). Sub-stepping at fixed work (5 × 4 against 20 × 1) is worse for hard elements, not
  better. Raising the material stiffness or flooring the penalty does not help (CPU reference: a floor
  at k* is 2 to 10 times worse).
- **Recommended in-plane element: today's edge distance element plus an opt-in one-sided strain limit
  in the same record** (a hard row that only pulls, active beyond `(1 + ε)·rest`). Soft below the limit
  (the material), hard above it (λ), no locking in compression, no new element, no topology change, no
  binding. On the CPU reference it brings a corner-hung sheet's peak from 56.5% to 16.4% (3% limit) at 10 iterations and from 21.5% to 4.0% (1% limit) at 20, but those CPU
  sheets were still moving after 4 s, so its rest behaviour is unproven until the GPU run in D3-2 (§1.2 E, §3.4).
  StVK triangle membranes (used in VBD's tearing-cloth example) are a later opt-in for anisotropic and
  painted materials, not the D3 base.
- **Recommended bending: the quadratic (isometric) bending element on each interior edge** (four
  particles, constant Hessian, about 25 flops per vertex per element), replacing today's cross springs,
  whose stiffness vanishes to first order when the cloth is flat. It needs the four-endpoint topology
  generalisation DEFORMABLES §3.2 already planned (D3-3), compiled only into solvers that have one.
- **No new binding anywhere.** Every cloth element is a record in the joint table (160 B) with its
  third and fourth particles in words 36–39; the solve and topology layouts stay at 8 storage buffers.
  New code compiles only as variants when the first such element exists; rigid, D1 and D2 solvers
  compile what they do today (§2).
- **Collision in three stages:** D3 keeps particle-vs-rigid contact and adds thickness rules and
  opt-in **particle–particle self-collision** (two-endpoint contacts through the existing grid and
  narrowphase, element-connected pairs excluded); vertex–triangle and edge–edge contacts, continuous
  detection and untangling stay in D8 (§4).
- **`world.addCloth(geometry, options)`** builds all of this from a Three.js `BufferGeometry` (weld,
  edges, hinges, area mass, painted attributes), and a `ClothMesh` draws it from the particle records
  with one-ring normals in the vertex shader, no readback (§5).
- **Eleven PRs** (§9), D3-1 first: `addCloth` and `ClothMesh` on today's elements, host-only.

## Terms

- **Edge element:** today's `T_DISTANCE` record on a mesh edge (DEFORMABLES §3.3 correction).
- **Strain limit:** a hard, one-sided row on an edge, `C = |x_a − x_b| − (1 + ε)·rest`, acting only while
  it pulls (λ ≥ 0), like a contact normal turned inside out.
- **Hinge:** an interior mesh edge `(v0, v1)` with the two triangles' opposite vertices `v2, v3`.
- **Quadratic bending:** the energy `½ k Σ_hinges ‖Σ_l K_l x_l‖²·c`, with constant cotangent weights `K`
  per hinge (after Bergou, Wardetzky, Harmon, Zorin and Grinspun, "A quadratic bending model for
  inextensible surfaces", 2006; the formula details below are from memory, unverified).
- **Transient stretch:** the largest structural strain while a load changes (a swing, a start, an
  impact); **rest stretch:** the strain once the sheet is still.
- **Peak / end:** the largest structural strain over a run (sampled every 0.1 s) / at its end.

## 0. What D1 and D2 provide, and what cloth lacks

| Item | Where | For D3 |
|---|---|---|
| Particle block (Body record, `SHAPE_PARTICLE` −1), particle region, `primalParticles` 3×3 solve | `layout.ts:167`; `wgsl-particles.ts:124-158` | Cloth vertices are particles; nothing changes |
| Distance element `T_DISTANCE`: one row in lane x, ramped (Eq. 16) or hard (λ, Eq. 12) | `layout.ts:179-195`; `wgsl-solve.ts:104-130`; `wgsl-particles.ts:57-80` | The base in-plane element; lane y is free for a strain limit |
| Joint info `(type, a, b, metadata)`; topology with two endpoints | `buffer-descriptor.ts:104`; `wgsl-topology.ts:75-96`, `:179-183` | Bending (4) and triangles (3) need `arity` and `endpoint(id, s)` |
| Particle collision: sphere of its radius against box, sphere, hull, sail, capsule; never particle–particle | `wgsl-collision.ts:170`, `:228` | Thickness is the radius; self-collision is the skip removed in a variant |
| Speculative particle contacts (`particleContactDistance`), particle vs fixed bodies only | SKELETON §3.4, D2-5 | Fast proxies; not cloth–cloth |
| Pins, skinned pins and anchors; `bindSkeleton` | SKELETON §5, D2-2/3/6 | Garment collars and painted pin weights |
| Sail wind model: pressure drag `½ρC_d A (n·u)|n·u|` plus 6% skin friction, gusts, for `SHAPE_SAIL` plates | `wgsl-solve.ts:627-656`, `:673`; `Params.wind`, `gust` | The aerodynamic force to reuse per triangle |
| Per-slot damping (body aux), absolute | `wgsl-solve.ts:661-669` | Air-like damping; no internal (relative) damping |
| Cape surface drawn from particle records in the vertex shader, grid normals from four neighbours | `examples/cape-crowd.ts:79-86` | Generalise to one-ring normals for any mesh |
| Deformable bench (six mass-spring cases), dispatch options (`directPrimal`, `skipRigidPrimal`) | `bench-deformables.ts`; [direct-primal measurements](measurements/direct-primal-2026-12-03.md) | Baselines for §6 |

What a cloth lacks today: a triangle or strain element, bending with stiffness at flat, any
inextensibility beyond penalties, cloth–cloth contact, thickness rules, aerodynamics, internal damping,
mesh authoring, and a surface mesh for arbitrary topology. The flag demo has no wind: "D1 has no wind
force" (`examples/flag-pole-scene.ts:4`).

## 1. Elements

### 1.1 What the papers use

| Paper | Cloth model | Source of the statement |
|---|---|---|
| AVBD (Giles, Diaz, Yuksel 2025) | **Mass-spring cloth**: Fig. 5, a flag of 1,500 vertices and 6,000 springs hard-attached to a 20-segment jointed pole; Fig. 14, a 10,000-vertex cloth under 35,000 rigid bodies and 72,000 joints (10 iterations, 16 ms a frame including collision detection; the note names an RTX 4090 for Fig. 1, not for this figure). Springs ramp to their stiffness (Eq. 16); attachments are hard. "Deformables are only lightly shown" | Owner's AVBD note; DEFORMABLES §7 (captions extracted 2026-12-03) |
| VBD (Chen, Liu, Yang, Yuksel 2024) | Vertex blocks with 3×3 Newton steps; collisions as quadratic penalty energies on vertex–triangle and edge–edge pairs, continuous detection every few iterations and discrete in between; smoothed IPC friction; Rayleigh damping in the local system; adaptive initialisation; Chebyshev acceleration | Owner's VBD note |
| VBD, cloth elements | The [VBD results table](https://www.cemyuksel.com/research/papers/vbd-siggraph2024.pdf#page=12) lists StVK for Tearing Cloth (Fig. 10) | Material checked 2026-12-14. Bending energy unverified |

So AVBD's own cloth needs nothing D1 lacks except scale; the VBD paper's cloth demos need triangle and
bending elements and, above all, self-collision. The VBD note records the paper's own weakness, that
stiffness ratios and long chains converge slowly (one colour hop per iteration), which §3 measures
here.

### 1.2 In-plane (membrane) options

Per-entry arithmetic is my count from the formulas (multiply-adds, plus square roots), **not
measured**. "Entry" is one element's contribution to one vertex's gather in `primalParticles`.

| | A. Edge elements (today) | B. StVK triangle (VBD-style energy) | C. Co-rotated triangle | D. Triangle strain as AVBD rows | **E. Edge + one-sided strain limit (recommended)** |
|---|---|---|---|---|---|
| What | `T_DISTANCE` per edge (grid: structural + shear) | `ψ = A(μ‖E‖² + ½λ tr(E)²)`, `E = ½(FᵀF − I)`, `F = D_s D_m⁻¹` (3×2) | `ψ = A μ‖F − R‖²` (+ area term), `R` from the 2×2 polar decomposition | Three rows `(ε_uu, ε_vv, γ_uv)` with λ, hard or ramped | A's record with a second row in lane y: hard, `C = ℓ − (1+ε)·rest`, λ ≥ 0, skipped while slack |
| Endpoints | 2 | 3 | 3 | 3 | 2 |
| Force / 3×3 block per entry | ~60 flops, 4 sqrt (incl. the lumped geometric term, `wgsl-particles.ts:66-78`) | ~150–200; block indefinite in compression, needs the compressive term dropped | ~200 + a 2×2 polar decomposition | ~150 (3 outer products) | A + ~20 when active; ~15 when slack |
| Record words used (of 40) | 10 | ~14 (`D_m⁻¹` 4, area, μ, λ, damping, penalty/ramp 2, `e2`) | ~14 | ~18 (3 × pen, λ, c0, k*; `D_m⁻¹`; area; `e2`) | 14 (A + pen.y, λ.y, c0.y, limit) |
| Where | Joint table | Joint table, `e2` in word 36 | Joint table | Joint table | Joint table, same record |
| Topology | Today's | Arity 3 (D3-3) | Arity 3 | Arity 3 | Today's |
| Colours as | Its edges | Its three edges (a triangle mesh's edge graph) | same | same | Its edges |
| Inextensible? | Only by penalty; transient stretch §3 | No (an energy) | No | Yes if hard, but 3 hard rows per triangle (≈ 6V rows for 3V unknowns) **lock** a triangle mesh | Yes above `ε`, by λ; slack in compression, so no locking |
| Anisotropy, painted | Per edge stiffness (warp, weft, bias) | Per triangle μ, λ; anisotropic variants exist | Per triangle | Per row | Per edge stiffness and limit |
| Measured here | §3 | — | — | — | CPU reference emulation, §3.4 |

Notes:
- **Locking.** A triangle mesh has about `3V` edges for `3V` unknowns, so hard rows on every edge, or
  three hard rows on every triangle, leave almost no free motion; a quad grid with hard shear diagonals
  makes every quad rigid and folds only along grid lines. Hence D is not recommended as hard rows, and
  E's limit is one-sided and on edges only: below the limit nothing is hard.
- **Why E beats raising `k*`.** §3 shows that the transient stretch does not depend on `k*` between
  2e4 and 2e5 (the ramp sets it), and that hard rows cut it by half or more at equal iterations,
  because λ keeps the load between steps (Eq. 19 warm start). A limit row is a hard row that exists only
  where the cloth is over-stretched.
- **Energy elements and the ramp.** DEFORMABLES §11 proposed that energy elements (B, C) do not ramp.
  The CPU reference says otherwise for cloth: a finite element at its full stiffness from the start
  ("material" policy) ends 7 to 90% stretched where the ramped one ends at 0.1 to 17% (§3.4). If B or C is
  built, it should ramp its stiffness scale as Eq. 16 ramps a penalty, and the acceptance case must
  compare both.

### 1.3 Bending options

| | Cross springs (today) | **Quadratic bending (recommended)** | Dihedral angle |
|---|---|---|---|
| What | A distance element between the hinge's opposite vertices (on a grid: two vertices apart) | `E = ½ k c ‖Σ_l K_l x_l‖²` per hinge, `K` cotangent weights, `c = 3/(A₁ + A₂)` (unverified constants) | `E = ½ k (θ − θ̄)² · ‖e‖²/(A₁ + A₂)` (discrete shells; unverified constants) |
| Endpoints | 2 | 4 | 4 |
| Per entry | as A, ~60 flops | ~25: `s = Σ K_l x_l` (12), `f_i = −k c K_i s`, `H_ii = k c K_i² I` | ~150, an `atan2`, two normalisations; Gauss–Newton block `k ∇θ ∇θᵀ` |
| Hessian | PSD with the geometric term | **Constant**, PSD, never needs projection | Gauss–Newton PSD; exact one indefinite |
| Stiffness at flat | **Zero to first order** (the span changes with `1 − cos θ`) | Full | Full |
| Rest shape | Any (rest span) | Flat rest exact; a curved rest by bending toward `b = Σ K_l x̄_l` (my extension, valid for small rest angles, unverified) | Any rest angle; plastic rest change (D9) |
| Record words | 10 | ~12 (`K` 4, `c`, `b` 3, penalty, `k*`, damping, `e2, e3`) | ~12 |
| Colours as | Opposite pair | Hinge edge + opposite pair + the four triangle edges | same |

Recommendation: **quadratic bending** as the D3 element, with dihedral as a variant when a demo needs
large rest angles or plastic folds (D9). Bending is soft: its penalty ramps (Eq. 16) with no λ.

### 1.4 Mass, attachment mass and damping

- **Mass from area:** `m_v = ρ Σ_{t ∋ v} A_t / 3` (lumped), ρ in kg/m², multiplied by a painted mass
  attribute when given (§5). Pinned vertices are pins (mass 0, SKELETON §5.1).
- **Attachment mass:** cloth hard-attached to a rigid body or a target is the D1/D2 path; AVBD handles
  the mass ratio (Fig. 7 note). No change.
- **Damping, two kinds:** (1) air: today's per-slot damping (absolute), plus the aerodynamic element
  (§5.5), which damps motion relative to the wind; (2) internal: per-element Rayleigh damping as the VBD
  note says VBD folds into the local system. For an edge: `H += (k_d/dt) k n nᵀ`,
  `f += (k_d/dt) k (n·(Δx_a − Δx_b)) n`, with `Δx` the displacement over the step (`pos − initialPos`,
  both in the record). One float per element (`k_d`), about 10 flops per entry. Opt-in.

### 1.5 Cost and records, summary

| Element | Endpoints | Records per vertex (triangle mesh) | Adjacency entries per vertex | Per-entry flops (estimate) |
|---|---|---|---|---|
| Edge (+ limit) | 2 | 3 | 6 | ~60 (+20) |
| Quadratic bending | 4 | 3 (interior edges) | ~12 | ~25 |
| StVK triangle (later) | 3 | 2 | 6 | ~150–200 |
| Aerodynamic triangle (§5.5) | 3 | 2 | 6 | ~40 |
| Grid mass-spring stencil today (bench) | 2 | 6 | 12 | ~60 |

So the recommended set (edges with limits, quadratic bending) holds 6 records per vertex, as today's
grid stencil does, with about 18 adjacency entries per vertex against 12, at roughly the same
arithmetic (`6 × 80 + 12 × 25 ≈ 780` flops against `12 × 60 = 720` per vertex per iteration).

### 1.6 Colouring

Colouring sees only which particles an element joins. A triangle colours as its three edges; a
four-particle hinge makes all four mutually adjacent, which adds only the opposite pair to the edge
graph. Measured with `scripts/cloth-colours.ts` (distance elements standing in for the graph; 300 steps
so the World's colour cap has adapted; M4 Max, Dawn):

| Graph | Particles | Stand-in elements | Neighbours per vertex, mean (max) | Colours | Clashes |
|---|---|---|---|---|---|
| Grid mass-spring stencil 100 × 100 (today's bench stencil) | 10,000 | 59,002 | 11.8 (12) | 10 | 0 |
| `PlaneGeometry` 100 × 100 vertices, triangle edges (19,602 triangles) | 10,000 | 29,601 | 5.9 (6) | 7 | 0 |
| the same plus each hinge's opposite pair (29,205 hinges) | 10,000 | 58,806 | 11.8 (12) | 10 | 0 |
| Welded icosphere (valences 5 and 6), triangle edges (19,220 triangles) | 9,612 | 28,830 | 6.0 (6) | 7 | 0 |
| the same plus hinge pairs (28,830 hinges) | 9,612 | 57,660 | 12.0 (12) | 10 | 0 |

So triangles colour in 7 and triangles with four-particle bending in 10, **the same 10 as today's grid
stencil measured the same way**: the recommended set costs no more primal dispatches per iteration than
the cloth the bench already runs. Two cautions: the deformable bench reported 16 colours for the grid
stencil with no clashes and its cap grown to 19 (DEFORMABLES §10), which this script does not reproduce
(it builds through `World` with gravity off and reads after 300 steps); I did not find why, so 10 to 16
is the honest range for this stencil and D3-3 measures the real records. And the wall times this
script records are not used here: another agent's bench ran during it, and two rows took 11 ms where
their neighbours took 1 ms. The counts are the result.

With real four-endpoint records a vertex has more adjacency *entries* than graph neighbours: about 6
edge entries plus about 12 hinge entries (6 hinges where it is on the edge, 6 where it is opposite),
18 in all, against 12 for the grid stencil.

### 1.7 Recommendation

D3 builds **edge elements with an opt-in strain limit, quadratic bending, aerodynamic triangles and
opt-in edge damping**, all records in the joint table, all solved by `primalParticles` and never by the
rigid `primal` (cloth elements refuse rigid endpoints; a rigid attachment stays a D1 distance element or
ball joint). StVK triangles are a later opt-in (D3-9), when painted anisotropy or area preservation is
asked for.

## 2. Storage and binding budget

### 2.1 Layouts today (storage buffers; uniforms do not count; WebGPU default limit 8)

| Layout | Buffers | Count |
|---|---|---|
| `solve 3d` (`solve-stage.ts:176`), used by `primal`, `primalParticles`, `warmStartJoints`, `dual` | bodies, joints, info, contacts, adjacency, colours, counters, manifolds | **8** |
| `topology 3d` (`wgsl-topology.ts:62-71`) | bodies, joints, info, contacts (topology items), counters, adjacency, colours, contact points | **8** |
| `contacts 3d` (`collision-stage.ts:141`) | 8, 9 with hulls (hulls are off below a limit of 9) | 8 / 9 |
| `broadphase 3d` (`collision-stage.ts:140`) | 7 | 7 |
| `integrate 3d` (`warmStartBodies`) | bodies, body aux | 2 |
| targets pre-pass | bodies, joints, targets, links | 4 |

### 2.2 What each option adds

| Option | solve | topology | contacts | broadphase | New layout | Default shaders |
|---|---|---|---|---|---|---|
| E. strain limit in the edge record | 0 | 0 | 0 | 0 | — | Unchanged: limit code in a particle-solve and dual variant |
| Quadratic bending / StVK / aero as joint-table records | 0 | 0 (arity variant) | 0 | 0 | — | Unchanged: element code in variants; topology arity variant only when an arity > 2 record exists |
| The same in their own element buffer(s) | **+1 (9)** | **+1 (9)** | 0 | 0 | — | Refused on default devices: this is DEFORMABLES' option B, rejected for the same reason |
| A material table for painted parameters | **+1 (9)** | 0 | 0 | 0 | — | Rejected: parameters are resolved into records on the host (DEFORMABLES §3.3) |
| Aerodynamics as a gather pre-pass instead of records | 0 | 0 | 0 | 0 | params; bodies, joints, info, adjacency (4) | Unchanged (pass only when wind and cloth exist). Not recommended: records are simpler (§5.5) |
| Particle–particle self-collision | 0 | 0 | 0 | 0 | — | Broadphase and contacts variants (the skip at `wgsl-collision.ts:228` removed only there) |
| Vertex–triangle contacts (D8) | 0 if candidates come from the particle grid and adjacency (§4.3); +1 with a triangle grid | 0 (arity 4 shared) | +1 (adjacency) unless the narrowphase reads the joint table instead | 0 / +1 | — | D8 |
| `ClothMesh` one-ring normals | — | — | — | — | Render pipeline only: the body buffer (as `BodyMesh`), slots as vertex attributes | n/a |

**Records, memory.** 160 B per joint-table record plus a 16 B info row; recommended set: 6 records per
vertex, about 1.06 kB per vertex, plus the particle's ~252 B (DEFORMABLES §2.1) and ~18 adjacency
words: about 1.4 kB per vertex, 140 MB for 100k vertices (arithmetic, not measured). A packed arena
(DEFORMABLES §3.1 C) would cut the 160 B record to 48–64 B; it should wait for a bandwidth measurement
at cloth scale (§6).

**No ±Infinity.** A limit of "none" is the record's 0 (today's two-sided behaviour exactly); hard rows
use `HARD`/`BIG` (`core/gpu-layout.ts:9`, `:67`); a hinge with a degenerate triangle is refused on the
host (cotangent weights would be unbounded), never written as Infinity.

**Byte-identical defaults.** Each element type follows the D1-4 pattern (`DistanceCode`): the solve
module, `primalParticles` and the dual compile a cloth variant only when the solver first gets such a
record (or the World is created with a cloth option), and rigid, D1 and D2 solvers keep their pinned
module hashes (`tests/damping.test.ts`, `tests/world-anchors.test.ts`, `tests/particle-collision.test.ts`)
and fake-device fingerprints.

## 3. Inextensibility and convergence

### 3.1 What was measured

`scripts/cloth-stretch.ts`: a mass-spring sheet with the bench's stencil (structural and shear elements
at stiffness `k`, bend elements two apart at `k/4`, or at 500 N/m when structural elements are hard),
1 kg/m² (the bench's and the flag's density), particle radius half the spacing, in the public `World`,
started flat, vertical and at rest length, run for 6 s. Pinned along the whole top row ("top", a
curtain) or at the two top corners only ("corners", the load gathered into two points as at a flag's
hoist or a cape's shoulders). Strain is the largest structural (warp and weft) stretch over the run
(sampled every 0.1 s: "peak") and at the end ("end"). 4 sizes × 2 pinnings × 5 stiffness settings × 6
schedules = 240 runs, all finite. One run did not settle (‡ below). Schedules are written
`iterations × steps per 60 Hz frame`; `20 × 1`, `10 × 2` and `5 × 4` do the same work per frame.

### 3.2 At rest: small, and explained by the ramp equilibrium

Baseline (World defaults: 10 iterations, one step a 60 Hz frame), peak / end (%):

| Sheet | Pinning | 2e3 N/m | 2e4 | 2e5 | hard | hard structural, shear 2e3 |
|---|---|---|---|---|---|---|
| 1 × 1 m, 5 cm (21 × 21) | top | 2.2 / 0.3 | 2.2 / 0.1 | 2.2 / 0.1 | 1.1 / 0.3 | 1.3 / 0.3 |
| 1 × 1 m, 2.5 cm (41 × 41) | top | 6.0 / 0.4 | 6.1 / 0.1 | 6.1 / 0.1 | 5.5 / 0.4 | 5.6 / 0.4 |
| 1 × 2 m, 5 cm (21 × 41) | top | 3.7 / 0.6 | 3.9 / 0.2 | 3.9 / 0.2 | 3.1 / 0.5 | 3.3 / 0.5 |
| 1 × 4 m, 5 cm (21 × 81) | top | 11.9 / 3.0 | 6.5 / 0.2 | 6.4 / 0.1 | 7.1 / 0.6 | 9.0 / 0.9 |
| 1 × 1 m, 5 cm | corners | 14.0 / 2.7 | 10.6 / 0.4 | 10.6 / 0.3 | 6.9 / 0.8 | 7.8 / 0.8 |
| 1 × 1 m, 2.5 cm | corners | 91.3 / 21.8 | 41.4 / 0.4 | 38.9 / 0.2 | 22.3 / 1.1 | 34.9 / 1.6 |
| 1 × 2 m, 5 cm | corners | 34.9 / 6.7 | 17.6 / 0.5 | 16.3 / 0.4 | 10.7 / 1.1 | 14.4 / 1.1 |
| 1 × 4 m, 5 cm | corners | 90.4 / 36.5 | 45.3 / 3.1 | 26.8 / 0.5 | 19.9 / 1.5 | 23.4 / 2.4 |

- **At rest every sheet at 2e4 N/m or stiffer is under 1%, except the 4 m corner-hung one at 2e4
  (3.1%).** At 2e3 the rest stretch is mostly the material's (the 4 m corner case's 36.5% is a soft
  sheet carrying 4 kg on two particles).
- **The rest stretch follows the ramp equilibrium, not `k*`.** DEFORMABLES §3.3 found that a ramped
  element's penalty settles near `k = √(nβW/(1 − γ))` (n iterations, β = 1e4, γ = 0.999, W its
  load). For the 1 × 1 m top-pinned sheet the top element carries about one column, `W ≈ 20 × 0.0025 kg
  × 9.81 = 0.49 N`, so `k ≈ 7.0e3 N/m` (below 2e4, so 2e4 and 2e5 behave alike) and the stretch is
  `W/(k·s) ≈ 0.14%`; measured 0.12% at both stiffnesses. Arithmetic from the formula, checked against one
  case only.
- **Hard elements rest more stretched than ramped ones** (0.3–1.5% against 0.1–0.5%): a hard row
  corrects only `1 − α` = 1% of its step-start error a step (Eq. 18, α = 0.99), and its λ decays by
  `αγ` a step (Eq. 19), so a small residual stays. This is the price of the GPU's α = 0.99 (the paper
  uses 0.95; FINDINGS Stage 2 chose 0.95 in 2D, `gpuParams3D` takes the reference's 0.99 in 3D).
- **The tall sheet.** At 2e3 N/m and 10 iterations the 4 m top-pinned sheet ends at 3.0% and is still
  creeping (0.008 m/s at 6 s); with 20 or more iterations, or two or more steps, it rests at 1.2–1.4%.
  So 10 iterations leave it at more than twice its converged stretch: the iterations do not propagate
  the column's load far enough each step (one colour hop an iteration, the VBD note's limit 3), and the
  inertial guess (gravity times `dt²` on every particle) re-injects the error every step. The bench's
  200-row hanging sheet (DEFORMABLES §10: still moving, its bottom edge 3.4 m below its start after
  10 s) is probably the same effect at a larger scale (not re-run here).

### 3.3 While the load changes: the real problem

Corner-hung sheets, peak / end (%) by schedule, ramped 2e4 N/m and hard:

| Sheet, elements | 10 × 1 | 20 × 1 | 40 × 1 | 10 × 2 | 5 × 4 | 10 × 4 |
|---|---|---|---|---|---|---|
| 1 × 1 m, 5 cm, 2e4 | 10.6 / 0.4 | 6.2 / 0.3 | 2.6 / 0.3 | 6.2 / 0.4 | 6.3 / 0.4 | 2.4 / 0.3 |
| 1 × 1 m, 5 cm, hard | 6.9 / 0.8 | **1.3** / 0.5 | 0.5 / 0.3 | 5.3 / 1.0 | 10.4 / 1.9 | 4.5 / 1.0 |
| 1 × 1 m, 2.5 cm, 2e4 | 41.4 / 0.4 | 21.1 / 0.5 | 13.1 / 0.5 | 14.9 / 0.6 | 14.5 / 0.8 | 10.1 / 0.6 |
| 1 × 1 m, 2.5 cm, hard | 22.3 / 1.1 | 9.2 / 0.7 | **1.3** / 0.5 | 14.1 / 2.0 | 20.3 / 3.5 | 11.5 / 1.9 |
| 1 × 2 m, 5 cm, 2e4 | 17.6 / 0.5 | 9.3 / 0.5 | 6.9 / 0.5 | 8.8 / 0.5 | 8.6 / 0.6 | 6.2 / 0.5 |
| 1 × 2 m, 5 cm, hard | 10.7 / 1.1 | 4.8 / 0.6 | **1.0** / 0.4 | 8.3 / 1.4 | 12.4 / 2.7 | 8.0 / 1.4 |
| 1 × 4 m, 5 cm, 2e4 | 45.3 / 3.1 | 16.3 / 0.9 | 9.6 / 1.1 | 10.8 / 1.1 | 9.7 / 1.0 | 6.3 / 1.1 |
| 1 × 4 m, 5 cm, hard | 19.9 / 1.5 | 28.6 / 19.4 ‡ | **3.2** / 0.5 | 13.9 / 2.1 | 20.3 / 4.1 | 10.9 / 2.0 |

‡ still moving at 0.92 m/s after 6 s: the only run of 240 that did not settle.

Top-pinned sheets, the same layout:

| Sheet, elements | 10 × 1 | 20 × 1 | 40 × 1 | 10 × 2 | 5 × 4 | 10 × 4 |
|---|---|---|---|---|---|---|
| 1 × 1 m, 5 cm, 2e4 | 2.2 / 0.1 | 0.7 / 0.1 | 0.3 / 0.1 | 0.4 / 0.1 | 0.4 / 0.1 | 0.3 / 0.1 |
| 1 × 1 m, 5 cm, hard | 1.1 / 0.3 | 0.3 / 0.2 | 0.1 / 0.1 | 0.8 / 0.3 | 1.8 / 0.5 | 0.9 / 0.3 |
| 1 × 1 m, 2.5 cm, 2e4 | 6.1 / 0.1 | 4.0 / 0.1 | 1.7 / 0.1 | 3.0 / 0.1 | 2.5 / 0.2 | 0.3 / 0.1 |
| 1 × 1 m, 2.5 cm, hard | 5.5 / 0.4 | 1.8 / 0.3 | 0.4 / 0.2 | 2.6 / 0.4 | 3.7 / 0.6 | 1.2 / 0.4 |
| 1 × 2 m, 5 cm, 2e4 | 3.9 / 0.2 | 2.7 / 0.1 | 1.4 / 0.1 | 2.3 / 0.2 | 2.3 / 0.2 | 1.2 / 0.1 |
| 1 × 2 m, 5 cm, hard | 3.1 / 0.5 | 1.4 / 0.3 | 0.3 / 0.2 | 2.4 / 0.5 | 4.4 / 0.9 | 2.1 / 0.5 |
| 1 × 4 m, 5 cm, 2e4 | 6.5 / 0.2 | 3.9 / 0.2 | 2.3 / 0.2 | 2.9 / 0.2 | 3.6 / 0.3 | 2.7 / 0.2 |
| 1 × 4 m, 5 cm, hard | 7.1 / 0.6 | 3.1 / 0.4 | 1.4 / 0.2 | 4.3 / 0.8 | 6.4 / 1.4 | 2.6 / 0.8 |

Wall time per 60 Hz frame, median over each size's runs (default dispatch, other GPU work during parts
of the run): 2.8–3.1 ms at 10 × 1, 5.5–6.2 at 20 × 1, 11.0–12.3 at 40 × 1, 5.3–6.2 at 10 × 2, 5.1–5.8 at
5 × 4, 10.2–11.5 at 10 × 4. At these sizes (441 to 1,701 particles) the step is dispatch-bound, so
wall time is close to proportional to iterations × steps whatever the size; it is a cost unit here, not
a performance figure.

What the tables say:
1. **The transient is ramp-limited.** At 10 × 1 the corner peaks at 2e4 and 2e5 are equal at 1 × 1 m
   (10.6, 10.6) and close at 2.5 cm and 2 m (41.4/38.9, 17.6/16.3): penalties start each element at
   `PENALTY_MIN` (1 N/m, `layout.ts:336`) and grow by `β|C|` an iteration, so while the load arrives
   the stiffness actually applied is the ramp's, whatever `k*` is. This is the "stiffness ramp limit"
   behind D1-8's flag (15.8% and 20.5% under thrown balls and sway) and D2-8's running capes (12% at
   1/120, 32% at 1/60).
2. **Resolution and height make it worse:** 10.6% at 5 cm against 41% at 2.5 cm for the same square,
   45% at 4 m. More rows means more colour hops for the load to travel.
3. **Hard elements halve it at equal iterations** and, with enough iterations in one step, remove it:
   1.0–1.3% at 40 × 1 in three sizes and 1.3% at 20 × 1 at 1 × 1 m, 5 cm. λ carries the load from step to
   step (Eq. 19 warm start), so the next step does not re-learn it.
4. **Sub-steps help ramped elements and hurt hard ones at equal work.** Ramped 2e4: `10 × 4` is the best
   schedule in every row. Hard: `20 × 1` beats `10 × 2` beats `5 × 4` in every corner row (1 × 1 m:
   1.3, 5.3, 10.4%). Two candidate reasons, neither isolated: λ and the penalty decay by `αγ` and `γ`
   every step, so more steps a frame forget more; and fewer iterations a step leave each step's λ less
   converged. **For hard or limit rows, spend the budget on iterations, not steps.**
5. **Hard structural with soft shear** sits between the two; it is not better than all-hard in any
   corner row here. (It avoids rigid quads, §1.2, which matters for folding, not for these numbers.)
6. **One instability:** the 4 m corner-hung hard sheet at 20 × 1 never settled. Two particles carry 4 kg
   through hard rows; 10 × 1 and 40 × 1 settled. Not investigated; an acceptance case for D3-2.

### 3.4 Two candidate fixes, tested on the CPU reference

`scripts/cloth-ramp-ref.ts` runs the 1 × 1 m, 5 cm sheet (both pinnings, 4 s) on the CPU reference with
script-local subclasses: penalty **floors** (`k ≥ f·k*` at the start and through the decay; `f = 1` is a
VBD spring at `k*` from the first step) and a one-sided **strain limit** row beside each structural
element (§1.2 E). The reference visits bodies sequentially, which converges much worse than the GPU's
colouring on this sheet (corner-hung ramped 2e4 at 10 iterations: 56% peak and 17% at 4 s on the CPU,
10.6% and 0.4% on the GPU), so these compare policies with each other on the CPU only.

| Corner-hung, 2e4 N/m | 10 iterations: peak / end (%), end speed | 20 iterations |
|---|---|---|
| ramp (the reference) | 56.5 / 16.9, 0.93 m/s | 21.5 / 1.3, 0.20 |
| floor 0.01 | 54.2 / 53.7, 0.67 | 24.3 / 3.6, 0.61 |
| floor 0.1 | 62.7 / 6.8, 0.68 | 30.3 / 1.7, 0.50 |
| floor 1 (`k*` from the start) | 107.7 / 90.4, 0.75 | 62.3 / 8.4, 0.23 |
| hard | 38.1 / 31.4, 1.21 | 26.3 / 19.0, 0.44 |
| **ramp + limit 3%** | **16.4** / 14.1, 0.51 | **6.1** / 0.9, 0.25 |
| **ramp + limit 1%** | **15.2** / 1.1, 1.07 | **4.0** / 2.7, 0.67 |

At 2e5 the floors were also worse than the ramp at rest (end 16.1, 4.0 and 28.7% at floors 0.01, 0.1, 1
against 3.0%); on top-pinned sheets floors sometimes helped (2e5, 20 iterations: peak 0.01% at floor 1
against 1.9%). Readings:
- **No floor is better everywhere, and the full floor is the worst for the corner-hung sheet.** A stiff
  spring on light particles is VBD's own weak case (stiffness ratios against inertia); the ramp is
  doing AVBD's job. Floors are not proposed.
- **The limit cuts the peak by 3.4× to 5.4×** against the ramp alone, and beats all-hard elements, in
  the reference's order. But **none of these corner-hung CPU sheets had settled at 4 s** (0.25–1.07 m/s),
  so whether a limit row chatters or rests cleanly is not shown here; on top-pinned sheets it lowers
  the peak a little (1.9 → 1.2% at 1%, 20 iterations) and changes nothing at rest. The GPU confirmation is
  D3-2's first acceptance case.

### 3.5 The target and the cheapest way to it

**Target (proposed):** structural stretch **≤ 3% peak and ≤ 1% at rest** for cloth pieces up to 2 m
(flags, curtains, capes, garments) at 60 Hz, at 5 cm or finer, including the start, swings and impacts.

**What meets it today, measured:** hard elements with 20 iterations meet it for 1 m pieces (corner 1.3%,
top 0.3% peak) but not for 2 m corner-hung ones (4.8%); 40 iterations meet it everywhere at 5 cm and
at 2.5 cm (1.0–1.3% corner peaks), except the 4 m sheet's 3.2%. Ramped elements need 40 iterations and
still miss at 2.5 cm (13.1%) and 2 m (6.9%).

**Cheapest route, proposed in order:**
1. **Strain-limit rows (D3-2)**, ε = 1–3% (default 2%), on structural edges. Expected (CPU, unconfirmed on
   GPU) to give hard-row peaks with ramped-row rest behaviour, with no locking and no element added.
2. **20 iterations for cloth scenes**, one step a frame unless collisions need more (running capes need
   1/120 for their proxies, D2-8): the hard-row data say iterations beat steps. The World default stays
   10 (decision 3); `addCloth` documents the setting and the demos use it.
3. **The opt-in direct primal and rigid-primal skip** (bit-identical, measured on the M4 Max) for cloth
   scenes, so the doubled iterations cost GPU time rather than dispatch overhead: the 10k hanging sheet's
   step went from 4.2 ms wall to 1.5 ms with both (GPU 1.44 ms at 10 iterations;
   [direct-primal measurements](measurements/direct-primal-2026-12-03.md)). 20 iterations would be
   about 2.9 ms of GPU time there (linear estimate, not measured).

Not proposed: raising `k*` (no effect on the transient), penalty floors (§3.4), more steps instead of
iterations for hard or limit rows (§3.3 item 4), and Chebyshev acceleration (VBD's; AVBD dropped it
for warm-started λ and `k`, per the note), which would be a new solver feature with its own risk for
contacts.

## 4. Collision

### 4.1 What exists

A particle collides as a sphere of its radius with boxes, spheres, hulls, sails and capsules, one contact
per pair with a friction cone and AVBD's static/dynamic switch (`wgsl-collision.ts:170`); never with
another particle (`:228`); vertex-only; contacts found once per step at the step's start; opt-in
speculative distance against fixed bodies (D2-5). Particles rest at radius less the contact margin
(1 cm by default, `solver.ts:335`).

### 4.2 Cloth against rigid shapes: thickness and two sides

- **Holes.** Contact is per vertex, so a rigid shape can pass between vertices. For spacing `s` and
  particle radius `r` on a square cell: a sphere of radius `R` passes through the cell's centre when
  `R + r < s/√2`; a thin edge (capsule radius `r_c`) passes between two neighbours when `r_c + r < s/2`.
  At `s` = 5 cm, `r` = 1 cm: spheres under 2.5 cm and edges under 1.5 cm pass. The rule in `addCloth`:
  `thickness` (the radius) defaults to `0.5 s_median`, so neighbouring spheres touch at rest and only
  shapes under about `0.21 s` pass a square cell; a smaller radius is allowed and documented.
- **Two-sidedness.** Vertex-against-shape contact has no side: the shape's normal pushes the vertex
  out. Sides matter only for a rigid corner or edge against a cloth *face* (triangle–shape contact),
  which needs the step-start side of each point to choose the normal. That contact is not in D3 (§4.4);
  the loaded-sheet bench case (2,560 boxes of 0.2 m on a 5 cm lattice) saw nothing pass (DEFORMABLES
  §10), which bounds the need to shapes smaller than the cell.
- **Margin.** With the default margin a cloth vertex sits 1 cm into what it rests on; `addCloth`
  documents `contactMargin` and the cape demo's choice. Unmeasured for particles at small margins.

### 4.3 Cloth against cloth and itself: a staged plan

| Stage | What | Endpoints | Broadphase | Phase |
|---|---|---|---|---|
| C1 | **Particle–particle spheres** (vertex–vertex), opt-in per cloth or World | 2: today's manifold record and topology | Today's grid: particles are already in it (D1-5); the variant drops the skip at `wgsl-collision.ts:228` | **D3** |
| C2 | Vertex–triangle and edge–edge, discrete, with thickness | 4: a four-body manifold variant (the count word has spare bits, DEFORMABLES §3.5) | Candidates from the particle grid: for vertex `v` and each particle `u` within `R` (the largest triangle circumradius plus thickness), test `v` against `u`'s incident triangles read from adjacency; no triangle grid | D8 |
| C3 | Continuous detection, untangling of already-intersecting cloth | — | — | D8 or later |

C1 details:
- **Exclusion.** Pairs joined by an element are skipped through the existing no-collide list
  (`IGNORE_PAIRS_WGSL`, `wgsl-collision.ts:52-77`; 3 words per pair, host-sorted, binary search). A
  cloth's edges and bending pairs go into it when C1 is on for that cloth (about 6 pairs per vertex);
  no other rule is needed because the one-ring is element-connected.
- **Hole size for cloth on cloth.** A vertex passes between four spheres of the other layer at a cell's
  centre when `s/√2 > 2r`, so `r ≥ 0.36 s` blocks it at rest; stretched cloth opens the hole, which
  the strain limit bounds (`s(1 + ε)`).
- **Friction.** Contacts carry the friction cone; a sphere contact keeps no sticking anchors, so cloth
  resting on cloth at a slope creeps slowly (D1-5 measured 1.1e-4 m in 1.5 s for a particle on a box).
  Acceptable for D3; measured in its acceptance case.
- **Cost.** Pairs per particle in folded cloth: unmeasured. Each is a manifold with one contact (about
  128 B of contact storage) and two adjacency entries; contact storage grows by doubling already.
- **Tunnelling.** Two moving layers: no speculative distance covers dynamic–dynamic pairs (D2-5 is
  particle–fixed). Bound: relative travel per step below `2r`; the demos say their `dt`. A
  dynamic–dynamic speculative distance is a D8 item.

What the VBD paper does instead (from the note): vertex–triangle and edge–edge penalties with
continuous detection every few iterations. This pipeline detects once per step before the solve
(collision runs at `solver.ts` step start), so per-iteration detection would mean collision passes
inside the iteration loop: a large dispatch-count cost on the M1 (PLAN §5). Not proposed.

### 4.4 Deferred, explicitly

Vertex–triangle and edge–edge contacts (C2), rigid-corner-against-cloth-face contacts, continuous
detection, untangling, dynamic–dynamic speculative contacts, cloth against SDF bodies (the SDF backend
still refuses particles, SKELETON §6), and contact events for particles.

## 5. Authoring and API

### 5.1 `world.addCloth`

```ts
const cloth = world.addCloth(geometry, {         // THREE.BufferGeometry, indexed or not
  matrix,                                         // optional Matrix4: geometry to world (default identity)
  weld: 1e-5,                                     // m: positions closer than this are one particle
  density: 0.3,                                   // kg/m² (lumped area mass); or massPerVertex
  stretch: 2e4,                                   // N/m per edge (ramped), or 'hard'
  strainLimit: 0.02,                              // opt-in one-sided limit (fraction); 0 or absent: none
  bend: 1e-3,                                     // quadratic bending stiffness (N·m); 0: none
  damping: 0,                                     // internal (Rayleigh) per element, opt-in
  thickness: 'auto',                              // particle radius; 'auto' = 0.5 × median edge
  friction: 0.4,
  selfCollision: false,                           // C1, opt-in
  aero: { drag: 1.0, lift: 0.0 },                 // per-triangle, uses the World's wind
  paint: { stiffness: 'stiff', pin: 'pin', mass: 'mass' },  // names of vertex attributes (0..1 or scale)
  pins: [0, 1, 2],                                // indices (render vertices) pinned in place
})!;                                              // null when particle slots or records run out
```

- **Extraction (host, once, f64):** weld by position (tolerance `weld`), keeping `renderToParticle`
  (render vertex → particle) so seams and UV splits share a particle; drop degenerate triangles (area
  below a tolerance); unique edges with rest lengths; hinges (edges with exactly two triangles) with
  cotangent weights; refuse non-manifold edges (three or more triangles) with the edge named, or split
  them when `nonManifold: 'split'`.
- **Mass** from area density, scaled by the painted `mass` attribute.
- **Painted attributes** (the owner's "painted softness" direction): per-vertex floats in the geometry.
  Element parameters come from their vertices' values (the mean), resolved into records at build time
  (DEFORMABLES §3.3): `stiffness` scales stretch and bend; `pin` in [0, 1]: 1 pins (a pin, or a skinned
  pin when a skin is given), values between become soft follow attachments of `pin × k_follow`
  (SKELETON §5.3, with its effective-stiffness caveat); `mass` scales the lumped mass.
  `cloth.repaint(attributes)` rewrites the affected records with one upload; its host cost at 100k
  elements is a D3-1 measurement.
- **Handles:** `Cloth` holds its `ParticleSet` (`cloth.set`), element handles, `renderToParticle`,
  `remove()`, `setEnabled`, and per-edge strain from the last readback (for debug views and tearing).
- **Scene spec:** a cloth is particles and elements in the spec (DEFORMABLES §8 rule: the spec stores
  what is simulated, not the builder). Version 3 already holds particles and distance elements; the
  new element types (limit lane, bending, aero) need a version 4 with the same "only when used" rule.

### 5.2 Skeletons

`addCloth(geometry, { skin: { binding, mesh } })` uses D2's `binding.pin` / `binding.attach` with
`{ mesh, vertices }` for the vertices whose painted `pin` is above 0, so a garment authored as a
`SkinnedMesh` attaches at its skinned collar with no index bookkeeping. No new solver work.

### 5.3 Rendering: `ClothMesh`

- One draw per cloth (or per many cloths sharing a material), positions read from the body buffer in the
  vertex shader as `BodyMesh` and the cape demo do (`examples/cape-crowd.ts:79-82`); no readback.
- **Normals for any mesh:** each render vertex carries its particle slot and up to 8 one-ring neighbour
  slots in order (two `uvec4` attributes and a count); the shader sums the cross products of consecutive
  neighbours (an area-weighted normal). Valence above 8 uses the first 8 (approximate; counted at build).
  The grid cape's four-neighbour normal is the special case.
- `side: DoubleSide`, normal flipped by `faceDirection` (as the cape); an optional `thicknessOffset`
  pushes the drawn surface along the normal by the particle radius so rigid bodies are not seen through
  it. UV-based tangents for normal maps from the rest frame: later.

### 5.4 Tearing (hook only)

D3 gives: element disable (`jointActive` is false at stiffness 0, DEFORMABLES §3.5), a break threshold
on the strain-limit's λ in the fracture lane as joints have (`lamLin.w`), and `onTear(edges)` from the
readback. Splitting vertices (new particles, rewritten endpoints, a render remap) is D9.

### 5.5 Wind and drag

Reuse the sail's formula (`windAccel`, `wgsl-solve.ts:634-656`: pressure drag along the normal, 6% skin
friction along the surface, gusts from `Params.wind` and `gust`) per **triangle**, as a joint-table
record `T_AERO` with three endpoints: force `F = ½ρC_d A (n·u)|n·u| n + skin friction`, `u` the wind
less the triangle's mean velocity, a third to each vertex, and an implicit damping block
`(c/dt) A |n·u| n nᵀ / 3` on each vertex so strong wind on light cloth stays stable (my derivation,
unverified). Records not a pre-pass: no layout, the gather already visits each vertex's elements, and
with StVK later the aero term can fold into the triangle record. The flag demo gains wind with no other
change. The World's existing `wind` and `gust` settings drive it.

## 6. Scale and performance

### 6.1 Element counts

A closed or open triangle mesh with V vertices has about 2V triangles, 3V edges and 3V interior edges
(hinges); measured on the §1.6 meshes: 10,000 vertices → 19,602 triangles, 29,601 edges, 29,205 hinges;
9,612 → 19,220, 28,830, 28,830. The recommended set is therefore 6 records per vertex (edges with limits,
hinges), plus 2 aero records per vertex where wind is on: the same record count as today's grid
stencil (bench: 5.9 per particle), 10 colours against 10 (§1.6), 18 adjacency entries against 12.

### 6.2 Step cost from existing measurements (M4 Max only)

| Scene | Particles | Elements | Iterations | Wall ms/step | GPU ms/step | Source |
|---|---|---|---|---|---|---|
| Hanging sheet 10k, default dispatch | 10,000 | 58,805 | 10 | 4.2 | 1.97 | direct-primal measurements |
| the same, `directPrimal` + `skipRigidPrimal` | 10,000 | 58,805 | 10 | 1.5 | 1.44 | same |
| Hanging sheet 40k, both options | 40,000 | 237,605 | 10 | 4.0 | 4.00 | same |
| Cape crowd, 320 figures (with 3,845 bodies, collision, targets) | 51,200 | 266,240 | 10, two steps a frame | 7.75 | — | FINDINGS "Cape crowd" |
| Cape crowd, 640 figures | 102,400 | 532,480 | 10, two steps | 15.9 | — | same |

From the 10k and 40k rows, the particle solve's marginal GPU cost is about 0.085 ms per 1,000 particles
at 10 iterations with the stencil's 12 entries per particle (arithmetic on two measured rows). For the
recommended set (18 entries, a hinge entry cheaper than an edge entry, §1.5) at 20 iterations: roughly
0.15–0.2 ms per 1,000 particles, so 10k vertices ≈ 2–3 ms and 40k ≈ 6–8 ms of GPU time a step. These are
estimates for planning; D3-8 measures them.

### 6.3 Dispatch count

Per iteration the solve dispatches one particle primal per colour plus one dual; 10 colours × 20
iterations is 200 particle primal dispatches a step, plus 200 rigid ones unless `skipRigidPrimal` skips
them (none launch work in a cloth-only scene). At default dispatch the small sheets of §3 were
dispatch-bound (wall time proportional to iterations whatever the size); the direct primal removed that
on the M4 Max. On the M1 dispatch overhead is the known budget (PLAN §5), so the iteration count that §3
asks for is the main performance risk there, and the direct primal options are the mitigation to qualify
first.

### 6.4 Host

`addCloth` does welding, edge and hinge extraction and cotangent weights once, O(T log T); its time at
100k triangles is a D3-1 measurement. Per frame a cloth adds no host work (no readback, no per-frame
upload) beyond the wind uniform; painted repaint is an occasional upload. The cape crowd's host costs
(per-group target uploads, FINDINGS "Cape crowd") are D2's and unchanged.

### 6.5 What must be measured on the M1 and the GTX 1080 (not extrapolated)

1. GPU time per step of a 10k and a 40k cloth with the recommended set at 10 and 20 iterations, default
   and direct dispatch.
2. Per-colour dispatch cost (indirect and direct), which decides whether 20 iterations are affordable.
3. `primalParticles` register use and occupancy with the cloth variant compiled.
4. Self-collision (C1) cost on the cloth pile demo.
5. `ClothMesh` vertex cost (9 storage reads per vertex for one-ring normals).
6. That the browsers expose 8 storage buffers per stage (the only binding requirement).
7. Each demo's frame time.

## 7. Demos

Each demo is built on the public API, has a headless acceptance test in `tests-gpu/`, uses scale, and is
not viewed on this machine (remote QA only); frame times on the M1 and GTX 1080 are owner-run.

| # | Demo | Scale | Acceptance (headless) |
|---|---|---|---|
| 1 | **Flag field in gusts** (upgrade of `flag-pole`): flags on poles, wind with gusts | 64 to 256 flags of 32 × 48 (1.5k particles each; 100k to 400k elements) | Every flag: structural peak ≤ 3% with the chosen config; no NaN over 30 s; attachment error ≤ 2e-2 m (D1-8's bound); wind-off run equal to today's flag within 1e-6 m when aero and limits are off |
| 2 | **Tablecloth pull**: a tablecloth with plates and cups (boxes, capsules, hulls) on a table, pulled by a target at 2 to 6 m/s | 64 × 64 cloth, 30 props; a "many tables" variant | Fast pull (6 m/s, 1/120): props move ≤ 5 cm; slow pull (0.5 m/s): props carried off with the cloth; no particle centre below the tabletop by more than margin + 2 mm |
| 3 | **Garment crowd** (upgrade of `cape-crowd`): capes as triangle meshes from a `BufferGeometry` with quadratic bending and a 2% limit, some skirts | As cape-crowd: 16 to 640 figures | Running at 1/120: stretch ≤ 3% (12% measured today, D2-8); collar error ≤ 1e-6 m; depth past proxies as D2-8's bound; step time within 15% of today's capes at the same particle count |
| 4 | **Cloth pile** (self-collision C1): sheets dropped onto a sphere and a box, piling | 16 to 64 sheets of 32 × 32 | No two non-excluded particles closer than `r` after settling; no NaN; pile height within 20% of the stacked thickness bound |
| 5 | **Ragdolls on a cloth** (AVBD Fig. 14 at our scale): jointed bodies on a pinned 100 × 100 cloth | 10k particles, 1k–5k bodies | Bounded like the loaded-sheet bench; no body through the cloth; frame time recorded |

## 8. Validation

### 8.1 CPU reference (opt-in only; `oracle3d` stays bit-identical by default)

- `DistanceConstraint` gains an opt-in `limit` (default 0: none, the current code path exactly):
  the one-sided row of §1.2 E, as emulated in `scripts/cloth-ramp-ref.ts`.
- `QuadraticBending extends Force` with four particles (DEFORMABLES §7's `Element` with three or four
  blocks: registers in each block's `forces`, `bodyA`/`bodyB` are the first two).
- `Aero` (three particles), `damping` on distance and bending (opt-in).
- Later: `StVKTriangle` (three particles).
- No collision code: the reference has no sphere collision; C1 is validated on the GPU against
  analytic cases.

### 8.2 GPU against the reference

Seeded single steps with fixed sequential colours (the existing method), per element type, on a 6 × 6
sheet: positions within 1e-6 m (D1-4 reached 8.6e-7), λ of limit rows within 2.5e-4 relative over two
steps (D1-4's bound for distance λ). Fake-device fingerprints and module hashes for every solver without
cloth elements.

### 8.3 Analytic and property checks

| Check | Pass |
|---|---|
| Rigid-motion invariance: translate and rotate a bent sheet | Bending and aero forces (no wind) zero within 1e-9 (f64) |
| Hessian blocks against finite differences of the force (CPU) | 3×3 blocks within 1e-6 relative; constant for quadratic bending; PSD |
| Hanging strip (one column, ramped edges, top pinned) | Extension profile `ε(y) = ρ s g (L − y)/k` within 1e-3 relative at rest (as D1-1's chain) |
| Strain limit on a heavy hanging strip (material 2e3 N/m, limit 2%) | Largest strain ≤ 2% + 0.2% at rest; never pushes (λ ≥ 0 read back); slack rows have λ = 0 |
| Bending cantilever (a strip clamped flat by two pinned rows) | Tip deflection proportional to `L⁴/k` (ratios within 5% over 3 lengths and 3 stiffnesses at converged iterations); no deflection at `k = ∞` beyond the edge stretch |
| Energy | A swinging sheet with no damping and no wind loses energy every step (backward Euler); never gains more than 1e-6 J per step |
| Aero | A flat triangle in wind normal to it: force `½ρC_d A u²` within 1e-4; parallel wind: skin friction only |

### 8.4 Paper comparisons

AVBD Fig. 5 (the flag; exists, extended with wind) and Fig. 14 (demo 5). VBD's cloth scenes need C2
(D8); D3 compares only qualitatively.

## 9. Steps as small PRs

Each PR runs `pnpm check` and its acceptance cases; PRs touching the solve or topology compare
fake-device fingerprints and module hashes with `main`, as D1 and D2 did. Bounds are provisional until
the first measurement and are recorded with the result.

| PR | One-sentence scope | Depends on | Acceptance beyond `pnpm check` |
|---|---|---|---|
| **D3-1** | `addCloth` on today's elements (edges, cross-spring bending), welding, area mass, painted attributes, `ClothMesh` with one-ring normals; host and render only. | — | Weld/edge/hinge counts on PlaneGeometry, Icosahedron, a seamed mesh (exact); mass sums to `ρ·area` within 1e-9; render-vertex map; a `ClothMesh` grid normal equals the cape's four-neighbour normal within 1e-6 (direction); repaint host time at 100k elements recorded |
| D3-2 | Strain limit in the edge record (lane y), CPU reference `limit`, GPU variant, World `strainLimit`. | — | §8.2 parity; §8.3 heavy strip; corner-hung 21 × 21 and 41 × 41 sheets: peak with the limit against §3's table, bound peak ≤ limit + 1% at 20 iterations; defaults unchanged |
| D3-3 | Topology arity ≤ 4 (`arity`, `endpoint(id, s)`), compiled only with such records; host `endpointEntries`. | — | `tests-gpu/pending-colors.gpu.test.ts` bit-exact; colours of the §1.6 graphs built with real 4-endpoint records equal to the stand-ins' ± 2 |
| D3-4 | Quadratic bending element `T_BEND` (CPU reference and GPU variant), replaces cross springs in `addCloth`. | D3-3 | §8.2 parity; FD Hessian; cantilever ratios; rigid-motion invariance |
| D3-5 | Aerodynamic triangles `T_AERO` from the World's wind; `addCloth({ aero })`; flag demo with wind. | D3-3 | §8.3 aero; flag in wind: no NaN, stretch bound with D3-2 |
| D3-6 | Opt-in Rayleigh damping on edges and bending. | D3-4 | Energy check; damping ratio of a sheet's first mode against the parameter |
| D3-7 | Self-collision C1: particle–particle variants, no-collide exclusion of element pairs, `selfCollision`. | — | Two sheets dropped crosswise: no non-excluded pair closer than `r − margin − 1 mm`; resting friction creep recorded; defaults unchanged |
| D3-8 | Scene spec version 4 (limit lane, bending, aero, cloth meshes as particles and elements), World loader, `bench-deformables` cloth rows. | D3-2, D3-4, D3-5 | v1–v3 hashes unchanged; v4 round trip bit-identical on GPU; two bench runs recorded |
| D3-9 | StVK triangle membrane `T_TRIANGLE` (opt-in, ramped stiffness scale), painted anisotropy. | D3-3 | Parity; patch test (uniform stretch gives the analytic stress within 1e-6); ramped vs unramped comparison recorded |
| D3-10 | Demos 1–3 (flags, tablecloth, garment crowd) and gallery entries. | D3-2, D3-4, D3-5 | §7 rows 1–3 headless; page not viewed here |
| D3-11 | Demos 4–5 (cloth pile, ragdolls on cloth). | D3-7 | §7 rows 4–5 headless |

D3-1, D3-2, D3-3 and D3-7 can proceed in parallel. Each later PR is useful alone: D3-2 already fixes the
transient stretch on today's grids, capes and the flag.

## 10. Risks, and what I could not determine

**Risks**
- **The limit row's cost when many rows are active at once** (a falling sheet): every active edge adds
  a hard row; convergence then looks like the "hard" rows of §3 (better), but the per-step cost of
  rows flipping between slack and active (chattering) is unmeasured on the GPU.
- **α = 0.99 leaves hard rows' rest error** (§3.2: hard sheets rest at 0.3–1.5% where ramped ones rest
  at 0.1–0.5%), because a hard row recovers only 1% of its step-start error a step. A limit row
  inherits this above the limit; it is bounded by the transient and does not grow.
- **Four-endpoint topology** touches the colouring kernels every solver compiles; the variant rule
  keeps default text identical, but a mistake there breaks rigid scenes (guarded by pending-colours
  and fingerprints).
- **Colour count** with hinges (§1.6) raises dispatches per iteration; on the M1 dispatch count is the
  known budget (PLAN §5); the direct primal options (unmeasured there) are the mitigation.
- **Self-collision cost** in folded cloth (pairs per particle) is unknown; contact storage grows by
  doubling, but a crumpled garment could hold several times the particle count in contacts.
- **A hard sheet that did not settle:** the 4 m corner-hung hard sheet at 20 × 1 was still moving at
  0.92 m/s after 6 s (peak 28.6%, end 19.4%), while 10 × 1 and 40 × 1 settled. Not investigated; heavy
  loads on few hard rows can oscillate, and limit rows may inherit it. D3-2 repeats this case with limits.
- **Painted soft attachments** inherit the ramp-equilibrium effective stiffness (SKELETON §5.3), so
  painted values are not the stiffness applied at rest.
- **The CPU reference converges far worse than the GPU on cloth** (corner-hung 21 × 21 at 10
  iterations: 56% peak and 17% at rest on the CPU against 10.6% and 0.4% on the GPU), because its
  sequential order is not the GPU's colouring. CPU numbers compare policies within the CPU only; the
  policy conclusions must be confirmed on the GPU in D3-2.

**Could not determine**
- The VBD paper's exact cloth elements and constants (not read; marked unverified), and the quadratic
  bending model's constants (from memory).
- Anything on the M1 or GTX 1080: per-entry costs, colour-count effects, whether their browsers expose
  the limits this design assumes (8 storage buffers is the only requirement).
- GPU time per element type (the elements do not exist); register pressure of `primalParticles` with
  three more element branches.
- Self-collision pair counts, and the limit row's behaviour under chattering.
- Which Linear child issue D3 uses.

## 11. Decisions for the owner

Each row says what deferring the decision costs. Defaults never change without a row here.

| # | Decision | Options | Recommendation | Why | Cost of deferring |
|---|---|---|---|---|---|
| 1 | In-plane element for D3 | (A) edges only, as today; (B) StVK triangles; (C) co-rotated triangles; (D) hard triangle strain rows; (E) edges plus a one-sided strain limit | **(E)**, with (B) as the later opt-in D3-9 | The transient stretch is the problem (§3), it does not depend on `k*`, and hard rows fix it; E adds hard rows only where the cloth is over-stretched, with no new element, topology or binding; D locks | Blocks D3-2, the PR that fixes the flag's and the capes' stretch; D3-1 can start regardless |
| 2 | Strain-limit default `ε` | 1%, 2%, 3%, or none unless asked | **2% in `addCloth`, off (0) in `addDistanceConstraints`** | Inside the §3.5 target (≤ 3% peak) with margin; 1% kept the CPU peak lowest at 20 iterations but left the sheet less settled (§3.4); off keeps existing scenes unchanged | None until D3-2 measures it; the value is one constant |
| 3 | Iterations for cloth | (a) keep the World default 10, document 20 for cloth; (b) `addCloth` raises the World's iterations; (c) a per-solver cloth iteration count | **(a)** | Hard and limit rows need iterations, not steps (§3.3 item 4), but an API that silently doubles a mixed scene's cost is a surprise; (c) is new solver structure | Demos would choose their own; no blocking cost |
| 4 | Penalty policy for finite elements | (a) ramp from `PENALTY_MIN` (today); (b) a floor at a fraction of `k*`; (c) material stiffness from the start | **(a)**; revisit only if the GPU limit rows do not settle | Floors were worse on the CPU reference for corner-hung sheets (§3.4) | None |
| 5 | Bending element | (a) cross springs (today); (b) quadratic bending; (c) dihedral | **(b)**, (c) later for large rest angles (D9) | Full stiffness at flat, constant PSD Hessian, about 25 flops an entry; needs the four-endpoint topology | D3-4 waits; capes and flags keep grid-only bending, which is zero to first order when flat |
| 6 | Four-endpoint topology | (a) generalise the joint record to arity ≤ 4 as a variant (D3-3); (b) split four-particle elements into pairs | **(a)** | DEFORMABLES §3.2 planned it; (b) loses the hinge's coupling and its constant Hessian | Blocks bending, aero and StVK (D3-4, D3-5, D3-9) |
| 7 | Do energy elements ramp? | (a) ramp the stiffness scale as Eq. 16 ramps a penalty; (b) full stiffness from the start (DEFORMABLES §11) | **(a)**, both compared in D3-9's acceptance case | Full stiffness from the start was the worst case on the CPU reference (§3.4); this reverses a D1 note, so it needs the owner | None until D3-9 |
| 8 | Self-collision in D3 | (a) particle spheres (C1) opt-in; (b) also vertex–triangle (C2) now; (c) none | **(a)**; C2 and continuous detection in D8 | C1 reuses the grid, the manifold record and the no-collide list; C2 needs four-body manifolds and a broadphase design | The cloth pile demo (demo 4, D3-11) waits |
| 9 | Wind | (a) `T_AERO` triangle records reusing the sail formula; (b) keep the per-particle sail model; (c) a pre-pass | **(a)** | Per-triangle normals and areas; no binding; the World's `wind` and `gust` drive it; folds into StVK later | The flag-in-gusts demo waits; no other cost |
| 10 | Scene spec | (a) version 4 with limits, bending, aero and cloth meshes (D3-8); (b) keep cloth out of specs | **(a)** after D3-2, D3-4 and D3-5 | Benches and repro scenes need it; v1–v3 stay hash-identical | Cloth benches are scripts only until then |
| 11 | Demo set | the five demos of §7; or fewer | **Demos 1–3 first** (flags, tablecloth, garment crowd), 4–5 after C1 | 1–3 exercise the limit, bending and aero together and upgrade existing pages | None to the library |
| 12 | Hardware measurement | owner runs §6.5 on the M1 and GTX 1080 after D3-2 and after D3-8 | **after D3-2** (iteration cost) **and after D3-8** (bench rows) | The 20-iteration recommendation is dispatch-bound on the M4 Max today; the M1's dispatch cost decides it | Iteration and dispatch defaults for cloth stay provisional |

## D3-1 progress note (2026-12-03, STE-3653)

D3-1 is built: `world.addCloth(geometry, options)`, the `Cloth` handle and `ClothMesh`, on today's
elements (edges and cross-spring bending), host and render only. Source: `src/lib/cloth.ts`,
`src/lib/cloth-topology.ts`, `ClothMesh` in `src/lib/mesh.ts`; usage and measurements:
[API.md](API.md) "Cloth". No solver, shader, buffer layout or `src/avbd*/ref/` file changed; the
fake-device fingerprints and pinned hashes are unedited, and the one existing assertion edited is the
public export list in `tests/world-particles.test.ts` (it gained `Cloth` and `ClothMesh`). The
decisions in §11 were taken as recommended (the 2% strain limit and cross-spring replacement wait for
D3-2 and D3-4). Where the design was silent or differs from the code on `main` at `ecaa395`:

1. **No `strainLimit` option yet.** The D3-1 row does not list it, so it is omitted rather than
   accepted: naming `strainLimit`, `damping`, `selfCollision` or `aero` throws "not available yet"
   with the step that adds it (and any other unknown name throws). The pass-through point is the
   `makeGroups` call to `addDistanceConstraints` in `cloth.ts` (marked `D3-2`): D3-2 adds the option
   (default 0.02 in `addCloth`, 0 elsewhere, decision 2) and passes it there.
2. **`bend` is today's cross spring, in N/m.** It puts a distance constraint between the two
   vertices opposite each interior edge (what today's sheets' bend springs are on a triangulated
   grid), default 0: none. The design's example `bend: 1e-3` is quadratic bending's N·m; D3-4 changes
   the meaning and unit of this option (a breaking change to note then).
3. **Defaults** where the design's example gives only a value: `stretch` 2e4 N/m (ramped), `density`
   1 kg/m² (the bench's and the stretch study's), `thickness` `'auto'`, `friction` the World's
   particle default, `weld` 1e-5 m.
4. **`nonManifold` is `'error'` (default, the edge named) or `'allow'`; `'split'` is not built.**
   Splitting needs new particles and a render remap, which §5.4 assigns to D9. `'allow'` keeps the
   edge as one structural edge with no bend pair. A doubled triangle (two triangles with the same
   three particles) is a hinge with one opposite vertex on both sides: skipped, counted in
   `topology.coincidentHinges`.
5. **Degenerate triangles:** dropped when two corners weld together or the cross product is below
   `1e-9` of the longest edge squared (internal, scale-free); listed in `topology.droppedTriangles`.
   A render vertex only dropped triangles use has no particle (`renderToParticle` −1), and
   `ClothMesh` leaves the dropped triangles out of its index.
6. **Painted stiffness through today's API.** A `DistanceConstraints` has one stiffness, so a painted
   cloth makes one per distinct edge stiffness, and more than `stiffnessLevels` (16) values are
   rounded to geometric levels (the worst rounding factor is asserted). An element takes the mean of
   its ends' scales; a cross spring the mean of its two ends'. A per-element stiffness would need a
   per-record write the public World does not have.
7. **Pin weights:** 1 pins (`ParticleSet.pin`, or `binding.pin` with a skin); between, a soft follow
   at `weight × followStiffness` as one `Attachment` a particle (each to its own start point, which
   `World.attach` takes one of at a time); a welded particle takes the largest weight of its render
   vertices (the mean for stiffness and mass, as §5.1).
8. **`repaint` is stiffness only, and replaces constraints.** `cloth.repaint({ stiffness })` removes
   the stretch and bend constraints and makes new ones (they ramp afresh from the next step), because
   the public World has no per-constraint stiffness write; §5.1's "rewrites the affected records with
   one upload" is a solver-level operation left for when elements have records of their own (D3-2
   onward). Host cost at 100k elements is recorded below.
9. **`ClothMesh` normals:** from the particle's welded one-ring (so smooth across UV seams, where the
   render topology's own ring would leave a lighting crease), 8 entries per particle padded with the
   particle itself, so no count attribute is needed; a fan too long keeps evenly spaced spokes
   (a closed fan's planar boundary then gives the exact normal at a cone's apex, as a UV sphere's
   poles), counted in `droppedRingTriangles`. The design's optional `thicknessOffset` is not built.
   Slot attributes are f32, exact below 2^24 slots (checked), as the cape demo's.
10. **Rest lengths** are worked out in `addCloth` from the set's f32 positions, with the formula the
    World's default uses (`Math.hypot` of the f32 differences). The default itself copies the whole
    set at each end of each pair (`particleState` slices for a set not yet read back), which made a first
    version take 127 ms at 10k triangles (quadratic in size); with explicit rests it takes 9 ms and
    the constraints are bit for bit those of a hand-built sheet. The default's cost is the World's, not
    changed here (it affects any `addDistanceConstraints` call without `rest`).

**Acceptance** (M4 Max, `pnpm check`; bounds stated before measuring):

| Case | Bound | Measured |
|---|---|---|
| Counts (particles, edges, triangles, boundary, hinges, bend pairs) on a plane (4 sizes), a cylinder with a UV seam (3), a sphere (3), icosahedra (detail 0 to 3, non-indexed), a mesh with duplicates, a collinear and a coincident-vertex triangle | exact against closed forms; Euler V − E + F = 2 (closed), 1 (disc), 0 (annulus) | all exact; every case asserted (`tests/cloth.test.ts`) |
| Welding | below tolerance welds, above does not; 0 welds equal positions only; across cell boundaries | exact at 0.9× and 1.1× the tolerance, 0 and 1e-12 with weld 0, 40 offset pairs welded |
| Non-manifold and degenerate | error names the edge and render vertices; 3 degenerate triangles of 7 dropped and listed | as stated |
| Mass | total = ρ × area within 1e-9 (f64); a vertex's a third of its triangles; painted scale applied | f64 total within 1e-9 of the independently summed area; the f32 set within 1e-6 (rounding); a vertex's mass within 1e-12 relative |
| Equivalence | a 12 × 12 plane, 385 edges and 341 cross springs, 90 steps with a floor, bit for bit against `addParticles` + `addDistanceConstraints` | identical positions and velocities, the library's topology equal to an independent derivation |
| Painted stiffness | the soft half stretches more than 4× the stiff half | 0.0391 m against 0.0028 m (14×); unpainted halves within 0.01 m (0.0024 m both) |
| Pin weights | pins hold within 1e-6 m; a 0.4 weight holds a vertex to less than half a free one's sag | corners 0 m; 0.0012 m against 0.0181 m |
| Skeleton path | pins within 1e-5 m of Three.js's skinned vertex, through the weld map, plane and seamed cylinder, scales 1 and 1.3 | 1.8e-7 to 2.2e-7 m (seam copies included); soft follows within 0.17 m |
| `ClothMesh` | render vertex count = source's; seam vertices share slot and ring; shader-formula normals unit and equal to the CPU's; against the geometries' own normals within 18° | counts and seams exact; unit within 1e-12; 5.7° (a rippled sheet, analytic normal), 3.0° (cylinder), 2.0° (sphere), 1.0° (icosahedron); flat exactly +z; **not rendered** |
| Cape comparison | grid normal equals the cape's four-neighbour normal within 1e-6 (direction) | flat: 1 − cos = 0; a 3 cm ripple on 12.5 cm cells: 4.9e-5 (the two formulas differ off a plane) |
| Cost | linear in triangles | `addCloth`: 9 ms (10k), 46 ms (100k), 638 ms (1M) with edges only; 8.5, 59, 1,116 ms with cross springs; `repaint` 4.6, 23, 252 ms (edges only) |

Unverified: nothing here was drawn (no browser on the development machine), so `ClothMesh`'s vertex
and fragment nodes, attribute binding and lighting are untested beyond construction; Three.js's node
builder has not compiled them here. Nothing is claimed for the M1 or the GTX 1080.

## D3-2 progress note (2026-12-03, STE-3653)

D3-2 is built: an opt-in one-sided strain limit on distance elements, in the element's own record,
off by default everywhere. Source: `DistanceConstraint.limit` in `src/avbd3d/ref/forces.ts` (CPU
reference), `src/avbd3d/gpu/wgsl-strain-limit.ts` (the GPU variant), `strainLimit` on
`world.addDistanceConstraints` (`src/lib/world.ts`, `src/lib/particles.ts`); usage: [API.md](API.md)
"Strain limits"; measurements: [FINDINGS](FINDINGS.md) and
`docs/measurements/cloth-strain-limit-2026-12-03.json` / `cloth-strain-limit-cost-2026-12-03.json`
(`scripts/cloth-strain-limit.ts`). With no limited element a World or solver compiles byte-identical
modules and makes, writes and dispatches what `main` did: the fake-device fingerprints of `main` at
`21b1526` were pinned before the first source change (`tests/strain-limit.test.ts`) and still match
after merging `main` (the hinge World's was retaken on `main` at `4815b92`, whose hinge creep fix
changed that module on `main`; the branch matches it); no existing fingerprint, pinned hash, fixture or assertion was edited, and
`oracle3d` is unchanged (`limit` defaults to 0). Departures and choices, where the design was silent
or turned out wrong:

1. **The limit is a ramped penalty row with no multiplier, not a hard row.** §1.2 E and §3.4 proposed
   a hard row (λ, Eq. 11) that only pulls. Built that way (λ clamped at 0, no stabilization, as
   `scripts/cloth-ramp-ref.ts` emulated it), it went non-finite at 10 iterations and 60 Hz on the
   41 × 41 and 4 m corner-hung sheets and threw the 4 m curtain to a 98% peak (λ near 9e3 N, then
   divergence at about 2.5 s; the CPU reference does the same, so it is the formulation, not the GPU).
   Variants measured at 10 iterations, 60 Hz on those sheets: λ dropped or capped, and a clamped
   step of 1 per iteration, were still unstable; stabilization at α = 0.99 was stable but weak (peaks
   34, 26 and 7%); α 0.8 weaker, α 0.5 unstable; a penalty ramped at 100 × β with no λ was stable and
   the strongest; 1000 × β was worse on the 4 m curtain at 20 iterations. **Built:** force
   `k_l · max(|pA − pB| − (1 + ε)·rest, 0)`; `k_l` from `PENALTY_MIN` when cold, decayed by γ at the
   warm start (Eq. 19), ramped by `LIMIT_RAMP` (100, exported from `ref/forces.ts` and compiled into
   the GPU text) × β × C at each dual update only while C > 0, capped at `PENALTY_MAX`. So the limit
   is a stiff spring that switches on past ε, and the overshoot past ε depends on iterations and step
   rate (below); it is never a hard stop.
2. **Hard elements ignore the limit, and the World refuses the pair.** A hard element already holds
   its length; with the limit's penalty added, the 4 m corner-hung hard sheet at 10 × 1 peaked at
   75% and never settled. The record ignores ε when its stiffness is HARD (CPU and GPU);
   `addDistanceConstraints` throws for `stiffness: 'hard'` with `strainLimit > 0`. (One observation
   for the owner: at 20 × 1 the same hard sheet *with* the limit settled in 3.5 s at a 4.5% peak,
   where without it §3.3's instability recurs, 25.9% peak and never settling. Not pursued.)
3. **Lanes:** ε in `rB.w` (`J_DIST_LIMIT`), the penalty in `penLin.y` (`J_DIST_LIMIT_PENALTY`);
   `lamLin.y` and `c0Lin.y` stay 0. Both were 0 for every element before, so no record changes
   meaning.
4. **Only the particle primal holds the row.** A limited element must have particles or world points
   at its ends; the solver and the World refuse a rigid-body end, so the rigid primal text is
   untouched.
5. **The row can act within a step's iterations** (the dual update runs after each iteration), not
   only between steps. So a 2% limit at 40 iterations on a sheet whose frame-end strain peaks at 0.7%
   still pulls in the first steps (the inertial guess moves free particles 2.7 mm before the
   iterations), and that sheet's positions differ from the unlimited one's by round-off (1.2e-7 m).
   A sheet whose limit never acts (50%) is bit-identical.
6. **The dual update recomputes the length** rather than reusing the element's own: reusing it
   changed the compiled round-off of rows with no limit (caught by the bit-identity test).
7. **VBD mode ignores the limit** (penalty 0), as it has no dual update to ramp one. `null` or
   `undefined` `strainLimit` is absent; negative, NaN, infinite or f32-overflowing values throw.
8. **`addCloth` does not pass the limit yet.** D3-1 made naming `strainLimit` there throw "not
   available yet" and left the pass-through point in `makeGroups`; the brief kept `addCloth` and its
   2% default out of D3-2's scope, so wiring it (and deciding whether the 2% default stands, given
   item 9) is a follow-up.
9. **Target missed for large and fine sheets.** §9's bound, peak ≤ ε + 1% at 20 iterations, holds
   for the 1 m sheet (2.98% at 60 Hz, 2.56% at 120 Hz) and the 4 m curtain (3.93% at 60 Hz misses;
   2.05% at 120 Hz holds), and misses for the 2.5 cm sheet (6.23% at 60 Hz, 3.70% at 120 Hz) and the
   4 m corner-hung sheet (6.61%, 3.05%). The limit cuts every corner-hung peak by 1.8× to 3.8×
   against the same run without it. At 10 iterations and 60 Hz the 4 m curtain is *worse* with the
   limit (11.8% against 6.9%) and still moving at 6 s. Measured below.

**Acceptance** (M4 Max only, Dawn in Node, adapter `apple · metal-3`; bounds stated before measuring;
nothing is claimed for the M1 or the GTX 1080):

| Case | Bound | Measured |
|---|---|---|
| Defaults unchanged | fake-device fingerprints of `main` at `21b1526` (Worlds and solvers with distance elements; `strainLimit: 0` too); existing fingerprint and hash tests unedited | all match before and after merging `main` (`tests/strain-limit.test.ts`); `pnpm check` below |
| Single-step parity, limits active (seeded, sequential colours; a corner-hung 6 × 6 sheet at 2e3 N/m, 40 kg/m², 2%, and a world-point element at 5%) | poses < 1e-5 m one step, < 2e-5 m two; limit penalty within 1e-4 relative | poses ≤ 1.10e-6 m; **penalty missed: 1.25e-3 relative** at frame 3 (C is a difference of nearly equal f32 lengths, so its relative error is C's); asserted at 2e-3; lane-y λ 0 on both |
| Short run (30 steps from one seed, corner-hung 6 × 6, 2e4 N/m, 2%) | every particle within 1e-3 m; largest strain within 0.1% of the reference's each step | 7.54e-8 m; 9.0e-7 (absolute); reference peak 1.74% |
| Inactive rows (21 × 21 top-pinned, 240 steps) | a 50% limit that never acts: bit-identical; a 2% limit at 40 iterations that acts only inside early iterations: within 1e-6 m (bound set after a first measurement of 1.2e-7) | 0 coordinates differ, penalty stays 1; 169 coordinates differ, largest 1.19e-7 m |
| Heavy strip (§8.3: 12 particles of 0.05 kg at 5 cm, 2e3 N/m, 2%, 20 iterations; 27% unlimited) | rest strain ≤ 2.2%; top elements at the limit, the lowest slack; never pushes | CPU 2.035%, 9 of 12 at the limit; GPU 2.033%, 8 of 12 (2.03 … 0.49%); no λ in lane y |
| Stretch at ε = 2% (§3's sheets: 2e4 N/m, bend 5e3, limit on structural edges; per-frame peak) | peak ≤ ε + 1% = 3% at 20 iterations | see the table below: **holds** for the 1 m sheet (2.98%, 2.56%) and the 4 m curtain at 120 Hz (2.05%); **misses** for the 2.5 cm sheet (6.23%, 3.70%), the 4 m corner-hung sheet (6.61%, 3.05%) and the curtain at 60 Hz (3.93%) |
| Settling and chatter, same runs (6 s) | specific KE below 1e-6 J/kg by 6 s and its per-second envelope not rising after the first second; no limit row active and none switching at rest | every limited run settled (0.45–5.30 s) and none rose, **except the 4 m curtain at 10 iterations, 60 Hz** (3e-6 J/kg at 6 s, decaying); no limit row acted in any run's last second and none switched; the hard 4 m 20 × 1 case (no limit; refused with one) never settles, as §3.3 |
| No locking: drape over a sphere (41 × 41 at 2.5 cm, 6 s, 20 iterations; boundary mean height) | \|Δ\| ≤ 1 cm against the unlimited run, read against two controls (the sphere moved ±1 mm) | **missed**: Δ −2.79 cm at 2% (3 rows acting, the unlimited run peaks at 1.99%), −3.91 cm at 0.5% (1,092 rows acting); the controls themselves move it 2.81 cm (the drape's folds are chaotic), so 2% is within the controls' spread and 0.5% is outside it |
| No locking: a fold under gravity (41 × 41 at 2.5 cm, top row pinned at 2 m and bottom row 0.5 m lower and 0.1 m out, starting as an unstretched arc; 24 s, 20 iterations; lowest point) | \|Δ\| ≤ 1 cm against the unlimited run (controls: the bottom row moved ±1 mm) | **holds**: Δ +6.7 mm at 2%, −4.5 mm at 0.5%, both outside the controls' 1.8 mm spread; no row acts at rest in either (the difference comes from the first seconds' path); the limited sheets moved *further* from their start than the unlimited one (RMS 0.423 and 0.425 m against 0.417 m), so they fold rather than lock; the unlimited and 2% runs still creep down about 0.3 mm/s at 24 s, and the 0.5% run's lowest point still wanders (1.468 to 1.474 m over the last 12 s) |
| Pins, skinned pins, attachments, contacts (flag on its pole, ball and sway, 300 frames; cape crowd, 16 walking 240 frames and 4 running 120 frames; a cape on a target group of two targets circling at 2 m/s past a sphere) | finite; no overflow; the scenes' own bounds (attachments within 2 cm, nothing 2 cm into the ground, no particle centre inside a proxy, no held steps); pins within 1e-5 m; stretch with the limit below without | all finite, overflow 0, held steps 0; flag ball: stretch 10.7 → 3.7%, top attachment 24.4 → 3.9%, attachment error 1.19 → 1.78 cm; sway: 12.7 → 3.3%, 18.5 → 3.0%, 1.24 → 1.59 cm; crowd walk 3.3 → 2.4%, run 11.6 → 3.6%, no centre inside a proxy; target cape: stretch 18.9 → 4.3%, pin 1.3e-7 m, hard attachments 4.2 → 6.9 mm, closest to the sphere 2.09 → 0.85 cm (`tests-gpu/strain-limit-scenes.gpu.test.ts`; the pages' defaults unchanged) |
| Cost (the bench's hanging sheets, 10 iterations, limit on the structural elements; interleaved wall time, `compare`, 5 rounds) | state the difference; no added dispatch | wall: 2.5k 3.86 → 3.85 ms, 10k 3.92 → 3.90, 40k 5.13 → 5.13 (equal within 1%; the two smaller ones sit on the 435-dispatch floor); **435 dispatches with and without**; GPU timestamps of isolated steps: 40k 4.72 → 4.78 ms; at 2.5k and 10k the isolated-step GPU times moved between 1.9 and 6.2 ms from run to run (clock state after idle), so no difference is claimed there. A first run shared the GPU with another agent's GPU tests and gave the same wall times (kept out of the record) |

Stretch and settling at ε = 2% (per-frame peak / settled time, KE below 1e-6 J/kg; "none" is the same
run without the limit):

| Sheet | 10 it, 60 Hz | 10 it, 120 Hz | 20 it, 60 Hz | 20 it, 120 Hz |
|---|---|---|---|---|
| 1 m, 5 cm, corners | 3.78% / 0.87 s (none 11.10% / 0.92 s) | 2.97% / 0.45 s (6.70%) | 2.98% / 0.48 s (6.79%) | 2.56% / 0.52 s (4.62%) |
| 1 m, 2.5 cm, corners | 14.89% / 2.73 s (42.25% / 3.90 s) | 4.70% / 1.25 s (17.04%) | 6.23% / 1.57 s (23.73% / 1.88 s) | 3.70% / 0.80 s (10.70%) |
| 1 × 4 m, 5 cm, corners | 20.33% / 5.30 s (47.92% / 4.27 s) | 3.84% / 2.65 s (11.03%) | 6.61% / 2.92 s (17.76% / 3.98 s) | 3.05% / 1.38 s (7.70%) |
| 1 × 4 m, 5 cm, top | **11.81% / not by 6 s** (6.89% / 3.67 s) | 2.92% / 1.68 s (2.87%) | 3.93% / 2.98 s (4.05% / 2.03 s) | 2.05% / 0.87 s (2.05%) |
| 1 × 4 m, corners, hard (no limit) | 19.96% / 5.23 s | — | 25.89% / never | — |

Readings: the limit cuts the transient peak 1.8× to 3.8× on corner-hung sheets and does nothing at
rest (no row acts once settled, because a settled sheet at 2e4 N/m rests below 2%), so it never
chatters there; it does not make 20 iterations at 60 Hz reach §3.5's 3% target on fine or large
corner-hung sheets, and 120 Hz (or more iterations) is still needed for those. The curtain at 10
iterations and 60 Hz is the one case where the limit makes things worse (its KE rises to 3e-1 J/kg
in the second second, against 8e-5 without). Not investigated; its top rows carry the whole 4 m
sheet, and the λ formulation diverged on the same case. **Steady on the GPU: yes** for
every limited case at 20 iterations or 120 Hz, and at 10 iterations, 60 Hz except that curtain.

## D3-2 follow-up: `strainLimit` on `addCloth` (2026-12-03, STE-3653)

`addCloth` takes `strainLimit` and passes it to its stretch edges' `addDistanceConstraints` (the
pass-through D3-1 left in `makeGroups`); the "not available yet" refusal is gone. Usage:
[API.md](API.md) "Cloth".

- **The 2% default (decision 2) is deferred: `strainLimit` is opt-in, default 0.** Lead decision on
  D3-2's measurements: the limit missed ε + 1% at 20 iterations and 60 Hz on the 2.5 cm and 4 m
  corner-hung sheets (6.23%, 6.61%), and made the 4 m curtain worse at 10 iterations and 60 Hz (11.8%
  against 6.9%, not settled at 6 s; D3-2 progress note). A default that can make a common scene worse
  waits until that case is understood.
- **Validation** is `addDistanceConstraints`' (a finite fraction of at least 0; `null` is absent),
  before a particle slot is taken. **With `stretch: 'hard'` it throws**, as the World does: a hard
  edge already holds its length, and the solver ignores a limit on one.
- **Every triangle edge is a stretch edge**, so on a triangulated grid the diagonals take the limit
  too. That also bounds shear (a quad's long diagonal stretches by about half the shear angle, so a 2% limit pulls past about
  0.04 rad, 2.3°, of shear), which D3-2's measurements did not include (they limited warp and weft only). Bend springs
  never take it. `repaint` keeps it.
- **Checks:** with `strainLimit` absent, 0 or `null`, a painted, repainted cloth World's fake-device
  log equals the one taken on `main` at `967ed50` before the change, and no strain-limit code is
  compiled (`tests/cloth-strain-limit.test.ts`). On the GPU, a 12 × 12 plane with `strainLimit: 0.02`
  is bit for bit the hand-built sheet with the limit on its edges after 120 steps, and the limit acts
  (largest edge strain 2.89% against 5.73% without; `tests-gpu/cloth.gpu.test.ts`). One existing
  assertion changed: `tests/cloth.test.ts` expected `strainLimit` to throw "not available yet"; it now
  expects a negative one to be refused.

## D3-3/D3-4 progress note (2026-12-04, STE-3653)

D3-3 and D3-4 are built: four-endpoint records in the 3D topology, and the quadratic bending element
`T_BEND`, opt-in and compiled only into solvers that hold one. Source: `QuadraticBending` in
`src/avbd3d/ref/bending.ts` (CPU reference), `src/avbd3d/gpu/wgsl-bending.ts` (the solve, particle and
topology variants), `T_BEND` and `J_BEND_*` in `src/avbd3d/gpu/layout.ts`, `GpuSolver3D.appendBends`,
`world.addBending` and `addCloth({ bending })`; usage: [API.md](API.md) "Bending"; measurements:
[FINDINGS](FINDINGS.md), `docs/measurements/cloth-bending-2026-12-04.json` and
`cloth-bending-cost-2026-12-04.json` (`scripts/cloth-bending.ts`). With no bending element a World or
solver compiles byte-identical modules and makes, writes and dispatches what `main` did: a cloth World
without `bending` (absent or 0) matches the fake-device log pinned on `967ed50` in
`tests/cloth-strain-limit.test.ts` (`tests/bending.test.ts`), the pinned fingerprints and hashes are
unedited, `oracle3d` is unchanged, and no existing assertion was edited. Departures and choices:

1. **Endpoints 3 and 4 are floats in `restStart.xy`, not u32 words.** A bending record has no rest
   anchor, and particle slots are below 2^24 (checked), so they are exact in f32. No new buffer, binding
   or record size; solve and topology bind groups stay at 8 storage buffers.
2. **Arity is a topology variant, not a generic `arity`/`endpoint(id, s)` with host
   `endpointEntries`.** `endpoints4` reads a `T_BEND` record's four particles (−1 for a two-endpoint
   record's last two); a body's neighbour index `e` covers adjacency entry `e / 3` and the `(e % 3)`-th
   other endpoint, so the neighbour loops run three times as long only in this variant. The adjacency is
   sized for four entries a joint slot (`BufferCapacities3D.jointArity`, absent by default). §1.6's
   colours with real records equal the stand-ins' (10 and 10 on the 100 × 100 plane and the 9.6k
   icosphere, no clashes).
3. **`bend` stays and `bending` is added, not "replaces cross springs".** Replacing would change the
   meaning and unit of an existing option; both may be combined. Decision 5's switch of the default is
   left to the owner.
4. **Flat rest only** (Bergou et al. 2006's constant Hessian `k c K_i² I`); no rest-curvature word and
   no damping word (D3-6). An element added on a folded hinge pulls it flat.
5. **The GPU sums edge vectors, `s = Σ_{l>0} K_l (x_l − x_0)`.** Summing positions cancelled metre-scale
   f32 terms and missed the penalty bound (1.5e-3 relative); edge vectors give 6.5e-4.
6. **Refused with islands, sleep, fixed storage and custom solve shaders** (the variants are not
   composed with them); throws naming the option.
7. **Colour cap and rounds on append.** `appendBends` raises the colour cap to the elements' largest
   degree + 1 + 3 and the colouring rounds to 32 (a solver built from a reference with bending starts at
   32 rounds). Without it a sheet stepped without a readback clashed under the starting cap of 8 and
   went non-finite; with 16 rounds its first colouring left stragglers on the cap's last colour (16 in
   use for 10). `adapt` lowers both after quiet readbacks.
8. **§8.2 at the GPU's own sheet sizes:** an 8 × 8 corner-hung sheet (not 6 × 6), soft (1e-4 N·m) and
   stiff (50 N·m, its penalty ramping), four seeds each: poses ≤ 3.2e-7 m over two steps (bound 1e-6 a
   step); penalties within 6.5e-4 relative (bound 1e-3).
9. **§8.3, CPU:** rigid-motion invariance as energy within 1e-9 relative under translation and
   rotation, and zero energy on flat rest placements tested; the stamped Hessian is exactly `k c K_i² I` (1e-9)
   and the gradient matches finite differences within 1e-6; the finite-difference Hessian within 1e-5
   (the bound 1e-6 is below the differencing noise at a 1e-6 step).
10. **The cantilever bound is restated.** "δ·k/L⁴ within 5% over 3 lengths" cannot hold for the discrete
    strip: the exact solution of the same elements (a dense linear solve) spreads 18.2% over L 0.3–0.5 m,
    because two pinned columns clamp it about 3.4 cm inside (δ ∝ (L + 0.034)⁴). Measured instead, at
    100 iterations, 30 s, GPU defaults: tip droop against the exact discrete droop, all nine cases within
    0.09% (bound 2%), δ·k at one L constant within 0.06%. Two conditions: **the strip at height 0**
    (at 1 m the same strips stopped 2% to 42% short, barely moved by iterations, 400 taking L 0.3,
    k 1 from −14% to −10%; at 100 m it did not move: f32 positions near 1 m resolve 1.2e-7 m, below a stiff strip's per-step progress near rest),
    and **the GPU's `startAtRest`** (the CPU reference's adaptive warm start pumps this light, stiff strip
    into swinging, and the GPU at the reference's parameters does exactly the same). `k = ∞` is not
    offered: the element is soft only.
11. **Sheets under-converge at practical iterations.** The clamped 21 × 21 sheet's droop follows 1/k
    (δ·k within 2.5% at 20 iterations and 0.4% at 80 for k 1–10 N·m), but after 20 s it has reached
    only 13% of the exact droop at 20 iterations and 45% at 80, still creeping, while its kinetic energy
    reads settled (≤ 1e-6 J/kg). On the drape, k ≥ 1e-3 N·m stays near flat at 20 iterations and
    drapes at 80. A KE threshold is not a settling test for stiff bending.

**Acceptance** (M4 Max only; `pnpm check`; bounds in `scripts/cloth-bending.ts`' header, stated before
measuring, with its revisions):

| Case | Bound | Measured |
|---|---|---|
| D3-3 colours (§1.6 graphs, real records against stand-ins) | ±2, no clashes | 10 against 10 on both, no clashes |
| `tests-gpu/pending-colors.gpu.test.ts` | bit-exact | unchanged, passes |
| §8.2 parity | poses 1e-6 m a step; penalties 1e-3 | 3.2e-7 m over two steps; 6.5e-4 |
| FD Hessian, rigid motion | as item 9 | held |
| Cantilever (height 0, against the exact discrete droop) | 2% | worst 0.09%; L⁴ spread 18.3% (exact 18.2%) |
| Sweep trend (clamped sheet) | droop falls with k | at 20 iterations yes; at 80 yes from 1e-2 (1e-4 and 1e-3 still swinging and folding at 20 s) |
| Drape trend (41 × 41 over a sphere) | folds do not increase with k | at 80 iterations 16, 8, 6, 5, 0 folds for k 0–1e-2, drape coefficient 0.115 → 1.016; at 20 iterations not monotone (13 folds at 1e-5 against 9) and k ≥ 1e-3 not yet draped |
| Settling | KE ≤ 1e-6 J/kg | met for k ≥ 1 N·m (but under-converged, item 11); soft sheets 2.6e-6 to 7.1e-5 at 20 s |
| Finite, no overflow | everywhere | every run finite after item 7's fix; no overflow |
| Cost (hanging sheet, 10 iterations) | bending within 1.5× of edges only (not a gate) | wall 1.35×, 1.53×, 2.25× at 2.5k, 10k, 40k; 331–351 dispatches against cross springs' 435 (10–11 colours against 16); GPU time 0.96–1.18× cross springs' |

Not done: rest curvature, damping (D3-6), aero (D3-5), the scene spec (D3-8), and switching
`addCloth`'s default from cross springs to bending.

## D3-5 progress note (2026-12-04, STE-3653)

D3-5 is built: aerodynamic triangles `T_AERO` in the World's wind, opt-in and compiled only into
solvers that hold one. Source: `Aero`, `aeroForce` and `aeroWindAt` in `src/avbd3d/ref/aero.ts` (CPU
reference), `src/avbd3d/gpu/wgsl-aero.ts` (particle and topology variants), `T_AERO` and `J_AERO_*` in
`src/avbd3d/gpu/layout.ts`, `GpuSolver3D.appendAeros`, `world.wind`, `world.addAero` and
`addCloth({ aero })`; the demo `examples/flag-field` (scene in `flag-field-scene.ts`); usage:
[API.md](API.md) "Aerodynamics"; measurements: [FINDINGS](FINDINGS.md) and
`docs/measurements/cloth-aero-2026-12-04.json`. With no aero element a World or solver compiles
byte-identical modules and makes, writes and dispatches what `main` did: a cloth World without `aero`
(absent or `false`) matches the fake-device log pinned on `967ed50` (`tests/aero.test.ts`); the pinned
fingerprints, hashes and fixtures are unedited and `oracle3d` is unchanged. One existing assertion was
edited: `tests/cloth.test.ts`' refusal of `aero` as "not available yet (D3-5)" now checks the option's
validation instead. Departures and choices:

1. **Aero implies the bending variants.** A triangle needs the four-endpoint topology of D3-3, which
   ships inside the bending rewrite; an aero solver compiles it (its bending rows act only on `T_BEND`
   records) and the aero rewrites on top. So aero is refused where bending is (sleep, islands, fixed
   storage, a custom solve module), and `bendingCode` reads true on an aero-only solver.
2. **An external force, not a constraint.** No λ, no penalty, no warm start or dual; the element adds
   `−F/3` to each vertex's gradient and `∂F/∂u / (9 dt)` to its Hessian. §5.5 proposed
   `(c/dt) A |n·u| n nᵀ / 3`; the block used is the exact derivative through the mean velocity, with the
   skin-friction term too: `2k|n·u| n nᵀ + 0.06k (|u_t| P + u_t u_tᵀ/|u_t|)`, positive semidefinite.
   The normal's and the area's dependence on the positions is left out of the Hessian (the force uses
   the current ones).
3. **The wind gains a z component.** The World's wind is three-dimensional; the solver kept only a
   speed and an angle in x–y, so `GpuParams3D.windZ` (default 0) fills the third lane of `params.wind`,
   which was written 0 before. Default params write the same bytes.
4. **Gusts take their frame from `up`,** not z: the sail's `windAccel` assumes z up; the aero variant
   uses `params.up` (y in a World), so gusts lift along up and travel downwind.
5. **No lift.** A flat plate's lift (the `lift` key of §5.1's `aero`) is not built; `lift` other than 0
   throws.
6. **A no-collide entry per element's first edge.** `appendConstraints` records the first two
   particles of every joint as a non-colliding pair; for a triangle that edge is a cloth edge, already
   excluded by its distance element. Harmless, not removed.
7. **Parity at gust 0 only.** The gusts' phases follow the GPU's step count; a seeded solver does not
   share the reference's clock, so §8.2 parity runs in steady wind (two winds, four frames each); gusts
   are checked on the CPU (mean and bound) and in the flag runs.

**Acceptance** (M4 Max only, near the origin; `pnpm check`; bounds in each test's header, stated
before measuring, with their revisions):

| Case | Bound | Measured |
|---|---|---|
| §8.3 aero: flat triangle, normal wind | `½ρC_d A u²` within 1e-4 | held at 0.5, 3, 12 m/s, both sides |
| §8.3 aero: parallel wind | skin friction only | nothing along the normal (1e-12); friction within 1e-4 |
| §8.3 rigid motion, no wind | zero within 1e-9 | held at eight placements; force turns with triangle and wind |
| ∂F/∂u against central differences | 1e-6 relative, PSD | held (plus the difference's own error k·h where n·u = 0, revised after the first run) |
| §8.2 parity (8 × 8 sheet, hard edges, gust 0) | 1e-6 m a step, 2e-6 over two | 6.2e-7 and 5.0e-7 m over two steps |
| Flag in gusty wind (12 m/s, gust 0.4, 120 Hz, 20 iterations, 10 s) | finite; no overflow; strain ≤ 3% with `strainLimit` 0.02; centroid ≥ 0.5 m downwind | finite, no overflow, 2.12% (2.61% without the limit), 0.58 m |
| Still-air control (same flag, tilted 0.05 rad) | centroid under 0.45 m at 10 s | 0.38 m (untilted it stayed in its plane at 0.60 m: nothing folds a sheet in the plane of gravity) |
| Flag field (16 flags, 9 m/s, 10 s; 20 m/s, 5 s; 1,024 flags, 2 s; 120 Hz, 10 iterations) | finite; no overflow; strain ≤ 3% | finite, no overflow; 1.51%, 2.11%, 2.65% |
| Cost on the flag field (not a gate) | — | aero 1.0×, 1.29×, 1.24× the same flags without it at 16, 256, 1,024 flags; 2.9 and 33.6 ms a step at 16 and 1,024 flags |

The flag field's own "blown downwind" bound (mean centroid ≥ 0.36 m along the wind) held at 0.479 m
but is weak: a flag pinned along its whole hoist is stiff in its plane and keeps its centroid with or
without wind unless it folds, so the wind's effect is shown by the still-air control above, not by the
field. The page has not been seen in a browser; its scene runs headless in
`tests-gpu/flag-field.gpu.test.ts`.

**With self-collision (D3-7), merged after this note was first written:** supported. Both variants
compile together (`tests/aero.test.ts`). Two self-colliding flags hoisted 55 mm apart across a
crosswind (10 m/s, 3 m/s across, gusts 40%), the near one at three times the drag, at 120 Hz and 20
iterations for 10 s: finite, no overflow, every pair that neither an edge nor a hinge joins at least
42.7 mm apart (r 25 mm; bound r − margin − 1 mm, 14 mm) and strain 2.16% (bound 3%); without
`selfCollision` the same flags pass through each other (1.1 mm). A single flag in the same wind never
came near itself (79 mm), so it was not used as the case.

Not done: lift, the flag-pole page's wind (it keeps its distance
constraints), the scene spec (D3-8), and measurements on the M1 or the GTX 1080.

## D3-7 progress note (2026-12-04, STE-3653)

D3-7 is built: particle self-collision C1, opt-in per cloth (`addCloth({ selfCollision: true })`),
compiled only into a solver that has a self-colliding range. Source: `wgsl-self-collision.ts` (the
broadphase rewrite), `CollisionStage3D.useSelfCollision`, `GpuSolver3D.setSelfCollisionRanges` and
`excludeParticlePairs`, `World.setSelfCollision` and `excludeWhileHeld` (internal), and `addCloth`;
usage: [API.md](API.md) "Self-collision"; measurements: [FINDINGS](FINDINGS.md),
`docs/measurements/cloth-self-collision-2026-12-04.json` (`scripts/cloth-self-collision.ts`). A cloth
World without `selfCollision` (absent or false) makes, writes, compiles and dispatches what `main` did
(the fake-device log pinned on `967ed50`, `tests/self-collision.test.ts`); the pinned fingerprints,
hashes and `oracle3d` are unedited. One existing assertion changed: `tests/cloth.test.ts`'s refusal of
`selfCollision: true` as "not available yet (D3-7)" became a refusal of `selfCollision: 1` as not a
boolean (as D3-2 did for `strainLimit`). Every scene is near the origin (STE-3701 covers f32 far from
it). Departures and choices:

1. **Which particles collide is a list of ranges, not a flag a body.** The ranges (body-index runs,
   sorted and disjoint) follow the no-collide list in the statics buffer, which the broadphase already
   binds: no new buffer, binding or params word (both params pads are taken). A pair collides only when
   **both** particles are in a range: a cloth without the option neither collides with itself nor with
   a self-colliding cloth (§4.3 left "per cloth or World" open).
2. **The particle broadphase skip is rewritten, not dropped.** The narrowphase already made a sphere of
   a particle, so only the broadphase changes; the solve, colouring and storage take particle–particle
   manifolds as any other (one contact each).
3. **Exclusions.** Edges and cross springs exclude their pairs through the existing list (every record's
   two endpoints) while the element holds; each hinge's two opposite vertices (§4.3's "bending pairs")
   are excluded while the hinge's interior edge holds (`excludeWhileHeld`), unless `bend` springs already
   join them. A disabled cloth (stiffness 0) collides with itself, since the list entries check the
   joint's stiffness. The first version excluded the opposite vertices only with `bending`; the fold
   found it (its closest pairs were exactly those vertices), and it was fixed before any number below.
4. **Refused with sleep and islands** (neither was measured with particle–particle contacts) and with
   fixed storage (its plan budgets no contacts between particles; a World with particles is adaptive);
   the solver throws, and `addCloth` in a World made with `sleep` throws before taking a slot. Islands
   are a solver option only. Bending and the strain limit compose (their variants are in the solve
   module, the self-collision one in the broadphase): a crosswise pair with `strainLimit: 0.05` and
   `bending: 1e-3` holds the same bound (17.1 mm against 14).
5. **The fold needs 120 Hz.** A 1 m sheet dropped edge-on misses the bound at 60 Hz at 10, 20 and 40
   iterations (closest 7.2 to 10.7 mm against 14): a crease closes faster than detection once a step
   catches, the penetrating pairs are two edges apart, and AVBD's stabilisation then removes the
   overlap at about 0.3 mm a step. At 120 Hz it holds at all three (33 to 40 mm). §4.3's tunnelling
   bound (relative travel below 2r a step) is too loose for the acceptance bound: penetration deeper
   than r + margin needs only a closing travel above about r + 2 × margin (46 mm here) in the step before a pair is detected.

**Acceptance** (M4 Max only; `pnpm check`; bounds in `scripts/cloth-self-collision.ts`' header, stated
before measuring, with its revisions; r 25 mm unless said, margin 1 cm):

| Case | Bound | Measured |
|---|---|---|
| Crosswise sheets (D3-7), 10/20/40 iterations | closest non-excluded pair ≥ r − margin − 1 mm (14 mm) | 21.7 mm at all three; 39.3 mm at rest (sphere contact 39 mm); control 0.3 mm |
| Crosswise with `strainLimit` 0.05 and `bending` 1e-3 | same | 17.1 mm |
| Resting creep (20 iterations) | recorded | 1.93 mm in 4 s flat, 1.01 mm on 15° |
| Fold onto itself, 10/20/40 iterations | same | 60 Hz: 10.0, 7.2, 10.7 mm (missed; item 5); 120 Hz: 35.3, 33.1, 40.0 mm |
| Pile (demo 4's case), 16/32/64 sheets of 32 × 32, r 16.1 mm, 20 iterations, 10 s | ≥ 5.1 mm; finite; no overflow | 16.8, 12.1, 12.6 mm; finite; no overflow; not settled at 10 s; demo 4's "≥ r" only at 16 |
| Defaults | the cloth fake-device log pinned on `967ed50` | equal, with `selfCollision` absent or false |
| Cost, 10 iterations, 2.5k/10k/40k | hanging within 10% (expected, not a gate) | hanging 1.00×, 1.01×, 1.03× wall (GPU 1.07×, 1.06×, 1.14×); crumpled 1.44×, 1.77×, 1.95× wall |

Iterations: 10 suffice for every case here; the fold needs the smaller step. Not done:
vertex–triangle and edge–edge contacts (C2, D8), continuous detection (C3), a dynamic–dynamic
speculative distance, self-collision with sleep or islands, and demo 4 as a page and headless test
(D3-11). The pile's ≥ r after settling (demo 4) is not met at 32 and 64 sheets in 10 s.

## D3-6 progress note (2026-12-04, STE-3653)

D3-6 is built: opt-in stiffness-proportional (Rayleigh) damping β on distance elements and bending
elements, compiled only into a solver that holds a damped element. Source: `DistanceConstraint.damping`
(`src/avbd3d/ref/forces.ts`) and `QuadraticBending.damping` (`src/avbd3d/ref/bending.ts`), the CPU
reference; `src/avbd3d/gpu/wgsl-damping.ts` (a particle-primal rewrite after the strain limit's and
bending's); `J_DIST_DAMPING` and `J_BEND_DAMPING` (`restStart.z` of each record) in
`src/avbd3d/gpu/layout.ts`; `GpuSolver3D.enableDamping` and the `damping` of `appendDistances` and
`appendBends` specs; `damping` on `addDistanceConstraints`, `addBending` and `addCloth`. Usage:
[API.md](API.md) "Rayleigh damping"; measurements: [FINDINGS](FINDINGS.md) and
`docs/measurements/cloth-damping-2026-12-04.json` (`scripts/cloth-damping.ts`). A World or solver
without a damped element compiles byte-identical modules and writes what `main` did: `{}` and
`{ damping: 0 }` give the cloth fake-device log pinned on `967ed50` (`tests/rayleigh-damping.test.ts`);
the reference is bit-identical at β 0, on hard rows and in VBD mode; pinned fingerprints, hashes and
fixtures are unedited and `oracle3d` is unchanged. One existing assertion was edited:
`tests/cloth.test.ts`' refusal of `damping: 1` as "not available yet (D3-6)" became a refusal of
`damping: -1` by the option's validation. Every scene is near the origin. Departures and choices:

1. **β in seconds on the material stiffness.** §1.4's `k_d` is β: the row adds `(β/dt) k` to its
   Hessian and `(β/dt) k (∂C·Δx)` to its gradient, `Δx = x − x⁻`. k is the element's stiffness, not
   its ramping penalty, so the damping coefficient is a material's from the first step. A mode of
   angular frequency ω gains about βω/2 in damping ratio (backward Euler's exact value is in
   `tests/rayleigh-damping-ref.test.ts`).
2. **Bending too.** §1.4 gave the edge's rows; a bending element's are `(β/dt) k c K_i² I` and
   `(β/dt) k c K_i Σ K_l Δx_l` (its energy is quadratic, so these are exact).
3. **The damping force joins the distance row's geometric stiffness.** Written first as §1.4 has it,
   a damped stiff edge made the garment drape worse (33% peak strain at 20 iterations with β 1 ms
   against 5.1% undamped) and diverged at 240 Hz with β 10 ms (kinetic energy 53, 200 and 470 J/kg
   at 2, 4 and 6 s). The damping force `(β/dt) k (n·(Δx_a − Δx_b))` is large on a stiff edge and turns
   with n, and the Hessian held nothing of that turn. Its magnitude now adds to the geometric term's
   `|f| + f_limit` (CPU and GPU); after it the same runs read 6.3% and a stable 2.3%. Bending needs
   nothing (constant K).
4. **Refusals.** Not on a hard distance (it already holds its length; `addCloth` gives hard stretch
   edges none); not on a rigid-body end (the rows are in the particle primal only; world points do
   not move); not with a custom solve module. VBD mode ignores it. β must be finite and ≥ 0.
5. **Record word.** `restStart.z` of the distance and bending records (unused by both); written only
   when β > 0, so default records are byte-identical. Under the position-precision variant the
   damping reads the high words of x and x⁻.

**Acceptance** (M4 Max only, near the origin; `pnpm check`; bounds in each test's header, stated
before measuring, with their revisions):

| Case | Bound | Measured |
|---|---|---|
| Edge stamps (CPU), 20 random pairs | formula 1e-12; Hessian 1e-9 (with the geometric term); gradient against central differences of the dissipation 1e-5 | held |
| Bending stamps (CPU) | gradient and Hessian against differences of the dissipation | held |
| Translation over the step | no damping force | held (edges and bending) |
| Defaults | bit-identical reference at β 0, on hard rows and in VBD; the pinned cloth fake-device log | held |
| Spring–mass oscillator (CPU; m 0.1, k 10, 60 Hz): added ζ against backward Euler's prediction | 5% | 0.0098, 0.0246, 0.0491 at β 2, 5, 10 ms: equal to three figures |
| §8.2 parity, damped bending, hard edges | 1e-6 m a step, 2e-6 over two | 3.8e-7 over two steps |
| §8.2 parity, damped soft edges (2e3 N/m) and bending | 1e-5 a step, 2e-5 over two (revised; header) | 3.3e-7 |
| §8.3 energy: a sheet released from two corners, 320 iterations, 60 Hz, 3 s, β 0/2/10 ms | no rise over 1e-6 J a step; lower at 3 s the larger β | never rose (largest change −4.2e-5 J); 0.19094, 0.19085, 0.19056 J |
| First mode of a 6 × 9 sheet (ω 21.3, 240 Hz, 60 iterations): added ζ against backward Euler | 15% each β, increasing | 0.0057, 0.0114, 0.0231 at β 0.5, 1, 2 ms against 0.0053, 0.0106, 0.0212 (7–9% above) |

The energy case was first stated at 20 iterations; it rose 2.1e-2 J there at β 0 (unconverged
Gauss–Seidel, not damping) and was restated at 320 iterations (test header). Its margins are small
because a swing is mostly rigid motion, which this damping leaves alone.

**The slow convergence of D3-4 (item 11), answered.** `scripts/cloth-damping.ts` convergence: the
same 21 × 21 sheet (hard edges, two rows pinned, k 1 and 10 N·m), 20 s, droop against the exact
linear droop:

| Setting | k 1: reached at 20 s | e-folding | k 10 |
|---|---|---|---|
| 20 iterations, 60 Hz | 13.2% | 130 s | 13.5% |
| 80 iterations | 45.3% | 32 s | 45.5% |
| 320 iterations | 91.4% | 8 s | 91.4% |
| 20 iterations, 120 Hz | 25.6% | 65 s | 25.8% |
| 40 iterations, 60 Hz | 25.6% | 65 s | 25.8% |
| Penalty ramp off (`betaLin` 1e30, γ 1) | 2.6% | 966 s | −2.8% to +4.4%, erratic |
| β 10 ms on bending | 8.0% | 212 s | 8.2% |
| β 100 ms on bending | 1.5% | 1,179 s | 1.5% |

**The limiter is the iteration count, in iterations per simulated second.** The e-folding time is
inverse to the iterations a second (130, 32, 8 s at 1,200, 4,800, 19,200), the same for k 1 and 10,
and 120 Hz × 20 equals 60 Hz × 40 to 0.1%: each Gauss–Seidel sweep moves the sheet's long-wavelength
shape by a fixed small fraction of its remaining error, however settled the kinetic energy reads
(≤ 1e-7 J/kg in every row). Damping is not the limiter and makes it slower (it stiffens every row by
β k/dt for the same sweeps). The ramp is not the limiter: switching it off is worse, although that
row also puts the hard edges at the penalty cap from the first iteration, so it does not isolate the
bending ramp.

**A garment-like cloth at 60 Hz.** `scripts/cloth-damping.ts` garment: 1 × 1 m at 2.5 cm (41 × 41),
0.2 kg/m², stretch 2e4 N/m with `strainLimit` 0.02, bending 2e-5 N·m, dropped onto a fixed 0.25 m
sphere, 6 s; reference 160 iterations at 240 Hz (6 folds, drape coefficient 0.195, peak strain 1.02%):

| Setting | Peak strain (end) | Folds | Drape coefficient |
|---|---|---|---|
| 10 iterations, 60 Hz | 29.2% (1.14%) | 16 | 0.239 |
| 20 iterations, 60 Hz | 5.06% (0.32%) | 9 | 0.200 |
| 40 iterations, 60 Hz | 3.29% (0.16%) | 10 | 0.202 |
| 80 iterations, 60 Hz | 2.51% (0.38%) | 11 | 0.175 |
| 10 iterations, 120 Hz | 4.68% (0.44%) | 10 | 0.151 |
| 20 iterations, 120 Hz | 3.10% (0.31%) | 11 | 0.191 |
| 20 iterations, 60 Hz, β 1 ms | 6.32% (0.62%) | 12 | 0.188 |
| 40 iterations, 60 Hz, β 1 ms | 3.94% (0.18%) | 15 | 0.132 |
| 20 iterations, 60 Hz, β 10 ms | 8.84% (0.98%) | 13 | 0.239 |
| 40 iterations, 60 Hz, β 10 ms | 6.29% (0.40%) | 19 | 0.133 |
| Reference, β 1 ms | 2.03% (0.19%) | 6 | 0.247 |
| Reference, β 10 ms | 2.29% (0.12%) | 6 | 0.201 |

The settings it needs: **20 iterations at 60 Hz without damping** for a settled shape near the
reference's (drape coefficient within 0.005, end strain 0.3%), with a peak strain of 5% for a few
frames as it lands; **40 iterations, or two 120 Hz substeps of 20,** to hold the peak near 3%.
10 iterations is not enough at 60 Hz (29% peak). Every practical setting makes finer folds than the
reference (9 to 11 against 6). Damping does not help a garment's look: it adds peak strain and moves
the drape coefficient by up to 0.06 at practical iterations, and lowers the kinetic energy at 4 to 6
s only from about 2e-6 to 8e-7 J/kg, which low-iteration Gauss–Seidel already damps. β is for a
visible stretch or fold vibration (the mode test's sheet), at about β = 2ζ/ω. Wall times (a 60 Hz
frame: 5.9 ms at 20 iterations and 12.2 at 40 in the first run, 19.7 and 35.1 in the rerun beside
another agent's GPU work) are not cost claims; nothing here is for the M1 or the GTX 1080.

Not done: damping on rigid-body ends, on hard rows, on aero or contact rows, and in VBD mode; a
separate β per element group in `addCloth` (one β for stretch, cross springs and bending); the M1 and
GTX 1080.

## D3-10 progress note: garment crowd (2026-12-04, STE-3653)

§7 row 3 is built as a new page beside the cape crowd: `examples/garment-crowd` (scene in
`garment-crowd-scene.ts`), registered in the gallery catalog and the vite inputs; its World setup runs
headless in `tests-gpu/garment-crowd.gpu.test.ts`, with the slider, sizing and skirt placement in
`tests/garment-crowd.test.ts`; measurements: `scripts/garment-crowd.ts`,
`docs/measurements/garment-crowd-2026-12-04.json`. Public API only; no library change. The page has
not been seen in a browser (no browser automation here): it is checked by typecheck, build and the
headless scene test.

1. **Beside, not instead.** The cape crowd stays: at 256 and 640 figures the garments take 1.32× and
   1.20× its capes' step time (below), and it goes to 4,096 figures; the garment crowd shows the cloth path
   (`addCloth`, bending, strain limit) at §7's 16 to 640.
2. **The cape crowd's figures, one cloth.** Skeletons, gaits, proxies, rings, props and the random seed
   are the cape crowd's (imported; its scene is unchanged). Every garment is one `addCloth` on one
   geometry of separate pieces (the flag field's pattern), 160 particles each like a cape: capes of
   10 × 16 at 5.5 cm, and on every fourth figure a skirt of 20 × 8 (an open cone from 0.21 m at the
   waist to 0.33 m at the hem, 0.34 m long). 2 g a particle, radius 2.5 cm, 2e4 N/m, strain limit 2%,
   bending 1e-4 N·m (in place of the capes' bend springs). Collars and waistbands are pinned with
   `SkeletonBinding.pin` on the cloth's set (spine and shoulders; hips).
3. **Compensated positions.** The crowd reaches 22 m from the origin and uses bending, so the World
   is made with `positionPrecision: 'compensated'` (STE-3701 will make that the default for bending
   Worlds). Measured: walking it changes little (skirt strain 2.18% against 2.33% in f32); running it
   holds capes to 4.46% against 7.01%. It costs 2–10% a step.
4. **The skirt sits below the hands.** First placed at the hips (waist 0.24 m), forearms swinging at
   hip height went through its upper rings (4.2 cm deep, strain 8%): the figures' arms hang at the
   hips' width. Lowered below the hips proxy (13 cm under the hips bone) it passes at walking pace.

**Acceptance** (M4 Max; 16 figures, 12 capes and 4 skirts, dt 1/120, 10 iterations; bounds in
`scripts/garment-crowd.ts`' header, stated before measuring):

| Case | Bound | Measured |
|---|---|---|
| Walking, 4 s: largest edge strain (warp, weft, diagonal) | ≤ 3% (D2-8 capes: 12%) | capes 2.42%, skirts 2.18% |
| Collar and waistband pins against the skin (f64) | ≤ 1e-6 m | 6.6e-7 m |
| Depth past proxies (D2-8's walking bound) | no centre inside; ≤ 5 mm past resting contact | none inside; 0.8 mm |
| Finite, contact overflow | none | none |
| Running, 2 s (D2-8's running depth bound 1 cm) | same bounds | **not met:** capes 4.46%, skirts 3.62%; 4.6 cm deep, 7 samples inside (6 skirt: shins and thighs through the hem; 1 cape: a forearm) |
| Step time against the cape crowd at the same particle count | within 15% | 1.04×, 1.09× at 16 and 64 figures; **not met** at 256 and 640: 1.32×, 1.20× (8.18 against 6.21 ms; 25.8 against 21.6 ms) |

Where the cost goes: without bending the garments take 2.13, 2.39, 5.43 and 18.0 ms a step at 16, 64,
256 and 640 figures, less than the capes' 3.11, 3.23, 6.21 and 21.6 (fewer distance elements: three
edges a quad against six springs); quadratic bending adds 1.1 to 7.8 ms; compensated positions 0.1 to
2.3 ms. The bound is recorded as missed rather than moved; the running gait would need more
iterations (15: capes 3.10%, 0.25 cm deep, measured once), which costs more again. The running
numbers are on the page's caption.

Not done: garments other than capes and skirts; skirts that hold at a run; a cheaper bending path.

## D3-10 progress note: tablecloth pull (2026-12-04, STE-3653)

§7 row 2 is built as a new page: `examples/tablecloth` (scene in `tablecloth-scene.ts`), built (vite
inputs) and in the gallery catalog but marked `unlisted` (a catalog flag: the gallery does not show it
while the fast pull misses; reachable by its URL), starting at the slow pull; its World setup runs headless in
`tests-gpu/tablecloth.gpu.test.ts`, with the slider, layout, pull profile, geometry and prop placement
in `tests/tablecloth.test.ts`; measurements: `scripts/tablecloth.ts`,
`docs/measurements/tablecloth-2026-12-04.json`. Public API only; no library change. The page has not
been seen in a browser (no browser automation here): it is checked by typecheck, build and the headless
scene test.

1. **The scene.** A 1.2 m square table (a fixed box, top at 0.75 m; legs drawn only), a 64 × 64 cloth
   1.26 m square (0.2 kg/m², 2e4 N/m, 2% strain limit, bending 1e-4 N·m, friction 0.4, radius 'auto'
   1 cm) and 30 props on a 6 × 5 grid: plates, cups and bowls as `convexHull` prisms, and boxes (§7
   lists capsules too, but capsule–hull pairs are refused where hulls are native, so there are none).
   The cloth's −x column is pinned (`attach`, 'pin') to one member of a target group that ramps to
   the chosen speed over 0.05 s, cruises and stops 2.2 m away. Many tables: one `addCloth` on one
   geometry of separate sheets, one target a table. 1 to 64 tables (4 to start); dt 1/120, 10
   iterations.
2. **Contact storage.** Each cloth particle touches the table and often a prop: 1.12 pairs a slot at
   the most, so `storage: { growth: 'adaptive', perBody: { manifolds: 2 } }` (at the default of one,
   the first steps were held while storage grew).

**Acceptance** (M4 Max; dt 1/120, 10 iterations; bounds in `scripts/tablecloth.ts`' header, stated
before measuring; one table read every step, 16 every second step):

| Case | Bound | Measured |
|---|---|---|
| Fast pull, 6 m/s: every prop's horizontal displacement | ≤ 5 cm | **not met:** median 1.54 m, largest 8.7 m (1 table); 1.51 m, 13.1 m (16) |
| Slow pull, 0.5 m/s: props carried off | ≥ 80% move ≥ 0.5 m along −x | 90% (1 table), 96% (16) |
| Particle centre below a top (§7: margin + 2 mm = 12 mm) | ≤ 12 mm | fast 4.14 mm, 7.80 mm; slow 1.27 mm, 3.24 mm |
| Same, stricter reading (2 mm past resting contact, which is the surface here: radius = margin) | ≤ 2 mm | **not met** except slow at 1 table (1.27 mm) |
| Finite, contact overflow, held steps | none | none |

Why the fast pull misses (FINDINGS "The tablecloth pull"): the cloth's far rows overshoot the grip
(8 m/s against 6) after it stretches, the cloth bunches 2–3 cm high and pushes the props by normal
contact; zero cloth friction still drags them along. More iterations, hard stretch and Rayleigh damping
did not remove it. Even a converged cloth at friction 0.4 would move the props nearest the grip about
17 cm (they ride it for 0.21 s), so §7's 5 cm needs a slippery cloth (a combined coefficient near 0.15)
as well as a solver that holds the cloth inextensible at 6 m/s in 10 iterations. The bound is recorded
as missed, not moved, and the page says so. Rigid friction runs 25–47% weak (STE-3702); nothing was
tuned against that.

Step time at the smallest, starting and largest settings (fast pull, wall clock; **not a quiet GPU**:
another agent's 100,000-body script ran throughout): 3.84 ms at 1 table, 7.58 ms at 4, 19.8 ms at 16
and 82.1 ms at 64 (262,144 particles, 1,985 bodies).

Not done: capsule props; a fast pull that leaves the props standing.

## Tablecloth follow-up: the pull's overshoot (2026-12-04, STE-3653)

Investigated with `scripts/cloth-pull.ts` (FINDINGS "A pulled cloth overshoots its grip"). A strip pulled in free
space overshoots its grip (2.2× its speed at 10 iterations) because Gauss–Seidel leaves a stiff chain far from
converged in a step and BDF1 turns the leftover stretch into speed; it falls to 1.01× at 10,000 iterations. Not a
physical whip, the penalty ramp, a late grip or the multiplier's warm start. Tethers (a 1 N/m element with a 2%
strain limit from the grip to every particle, public API) bring it to 1.06–1.11×. In the tablecloth the props are
carried mostly by the hanging far edge's sweep, with a residual 0.37 m at zero friction still unexplained.
`buildTablecloth` gained opt-in measurement options (`clothFriction`, `tethers`, `shift`); the page uses none.
Proposed for §7 row 2: the fast pull recorded, not bounded, until that residual is understood.

## Tethers: `addCloth({ tethers })` (2026-12-04, STE-3653)

The library form of the tablecloth's hand-made tethers (FINDINGS "Cloth tethers"): opt-in, one strain-limited
`addDistanceConstraints` group at 1e-3 N/m from each particle to its nearest anchor along the edges (the pins, or
listed vertices), generated host-side by `src/lib/cloth-tethers.ts`; no solver change, and a World without it is
byte-identical. Measured: the pulled strip's overshoot 2.07× → 1.03×, the sheet's 2.09× → 1.20×; the aero flag's
release 3.83% → 2.25%; the garment crowd's capes walking 2.62% → 2.12% after the first second, and every
start-up transient lower. The running garment crowd stays at 7.82% (7.02% without): its peak is a forearm
stretching a cape's edge locally, which no distance from the collar holds, and which falls with iterations (3.02%
at 20). So §7 row 3's running 3% is not met by tethers, and they are not proposed as the garment default; the
garment scene takes them only as a measurement option (`buildGarmentCrowd(…, { tethers })`). Geodesic rest is the
default because it never pulls an unstretched cloth; straight (exact for a cloth flat at rest) is an option.

## Tablecloth follow-up: the zero-friction residual (2026-12-04, STE-3653)

One prop on the pulled cloth (`scripts/one-prop.ts`, FINDINGS "The tablecloth's props move at zero friction"): a
prop rests 4.7–4.9 mm into the cloth's 1 cm particles, because the World's contact margin (0.01 m) is the overlap
a resting contact settles to. The particles round its footprint then hold it like a marble bed, so the cloth drags
it through normal forces: at zero friction, slowly, props ride at 60–96% of the cloth's speed. Not friction (it
stays with the friction rows removed), not the far edge's passage, a dimple, per-step travel or iterations. A
margin of 0.002 brings the scene's median from 36.8 to 21.0 cm at zero friction (15.7 cm at 0.15); the rest is
the start-of-pull kick. The fix is a per-pair margin for particle contacts (a collision-shader change, ticketed),
not a cloth option; §7 row 2's fast pull stays recorded, not bounded.


## D3-11 progress note: cloth pile (2026-12-04, STE-3653)

§7 row 4 is built as a new page: `examples/cloth-pile` (scene in `cloth-pile-scene.ts`), built (vite inputs) and
listed in the gallery catalog; its World setup runs headless in `tests-gpu/cloth-pile.gpu.test.ts` (8 sheets, the
page's start), with the counts, room and drop placement in `tests/cloth-pile.test.ts`; measurements:
`scripts/cloth-pile.ts`, `docs/measurements/cloth-pile-2026-12-04.json`. Public API only; no library change. The
page has not been seen in a browser (no browser automation here): it is checked by typecheck, build and the headless
scene test.

The scene is the D3-7 `pile` at demo scale: 1 m sheets of 32 × 32 particles (radius 'auto' 16.1 mm), 0.2 kg/m²,
friction 0.5, `selfCollision`, each turned 0.65 rad from the last and 7 cm above it, dropped on a fixed 0.3 m sphere
and a fixed 0.5 m box on a floor; 4, 8, 16, 32 or 64 sheets (8 to start). §7 asks 16 to 64; the page also offers 4
and 8.

**Acceptance** (M4 Max; bounds in `scripts/cloth-pile.ts`' header, stated before its first run; 10 s, read every
0.5 s). "Pile height within 20% of the stacked thickness" is read over the box's top, column by column: the top
layer's height against (r − margin) + (L − 1)(2r − margin) for the L layers in that column, median column within
0.8–1.2.

| Settings | Sheets | Closest pair 8–10 s (≥ r = 16.1 mm) | Height, median column | Held |
|---|---|---|---|---|
| dt 1/60, 20 iterations (D3-7's) | 4 / 8 / 16 | 19.7 / 19.2 / 16.7 mm | **1.32** / 1.17 / 1.01 | 4 sheets' height missed |
| | 32 / 64 | **13.8 / 14.2 mm** | 0.82 / **0.73** | settled pair missed at both, height at 64 |
| dt 1/120, 10 iterations (the page) | 4 / 8 / 16 | 22.1 / 22.1 / 17.7 mm | 0.98 / 0.93 / 1.09 | all |
| | 32 / 64 | 17.8 / 17.6 mm | 1.03 / 1.04 | all |

Every run finite with no contact overflow. The 60 Hz misses are recorded, not moved; the page runs at 120 Hz and 10
iterations (the same iterations a second), where every count meets every bound. This closes D3-7's open line ("not
met at 32 and 64 sheets in 10 s"). Likely the same cause as D3-7's fold onto itself, which also met its bound at
120 Hz and not at 60 (a fold closing faster in a step than the contacts reach); not measured separately. Mid-fall, pairs pass closer than r − margin − 1 mm at 16 sheets and up
(0.9 mm at 32, 120 Hz): recorded, not bounded, and they part again by 8 s.

Frame time (a 1/60 s frame, with a readback every 0.5 s; not a gate): 5.5, 6.8, 11.1, 31.8 and 61.0 ms at 4 to 64
sheets, 120 Hz. The 60 Hz rows ran beside another agent's GPU test suite and are not comparable. (Later the same
day: those times include the script's CPU closest-pair search; the page's 64 sheets take 8.4–8.6 ms of GPU a step,
76–79% of it the solve, and 15.6–28.3 ms a frame unread: FINDINGS "Ragdolls on a cloth".)

Not done: the M1 / GTX 1080 frame time (§6.5 item 4); vertex–triangle contacts (C2, D8).

## D3-11 progress note: ragdolls on a cloth (2026-12-04, STE-3653)

§7 row 5 is built as a new page: `examples/ragdoll-cloth` (scene in `ragdoll-cloth-scene.ts`), built (vite inputs) and
listed in the gallery catalog; its World setup runs headless in `tests-gpu/ragdoll-cloth.gpu.test.ts` (the page's
100 ragdolls for 3 s), with the counts, room and start placement in `tests/ragdoll-cloth.test.ts`; measurements:
`scripts/ragdoll-cloth.ts`, `docs/measurements/ragdoll-cloth-2026-12-04.json`. Public API only; no library change. The
page has not been seen in a browser (no browser automation here): it is checked by typecheck, build and the headless
scene test.

The scene: the capsule ragdolls (11 bodies, 10 limited joints) dropped in layers onto a 10 m, 100 × 100 cloth pinned
on its four edges (10k particles, radius 5.05 cm, 0.5 kg/m², 3% strain limit), a rim of fixed walls around it as the
loaded-sheet bench's, a floor below; 10, 50, 100, 200 or 450 ragdolls (110 to 4,950 bodies; §7 asks 1k to 5k bodies);
`particleMarginFraction` 0.1. The ragdolls start lying on their backs, and the World runs dt 1/120 with 30 iterations.

**Acceptance** (M4 Max; bounds in `scripts/ragdoll-cloth.ts`' header, stated before its first run; 10 s, read every
0.5 s): every body and particle finite and within 50 m, no contact overflow, no body through the cloth. At the page's
settings all hold at every count. Standing ragdolls (feet first) at dt 1/60 and 10 iterations, the first runs, let
1 to 22 bodies through (10 and 100 ragdolls); every other setting tried missed at 200 or 450 (FINDINGS "Ragdolls on a
cloth"). Recorded, not moved; the page's settings are the ones that hold.

Frame time (a 1/60 s frame with a readback every 0.5 s; not a gate; on `98fca7d`, the GPU otherwise idle): 16.2,
16.2, 15.7, 19.7 and 18.1 ms at 10 to 450 ragdolls. Re-run on `main` at `43bcb63` (#236's defaults): every bound and
reading the same to the last printed digit.

Rigid CCD (`ccd`): no effect here (nothing reaches the floor, and a limb crossing the cloth is a dynamic pair, which
it does not cover). Not done: a speculative contact between a dynamic body and particles (the analogue of
`particleContactDistance`, which covers fixed bodies only; whether it removes the misses above is not measured); the M1 / GTX 1080 frame time (§6.5 item 7).
