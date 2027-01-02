# Cloth self-contact between triangles and edges — design proposal, 2026-12-08, STE-3691

Status: proposal for review; S1 built 2026-12-08 (§10). The owner approved the slice's direction on 2026-12-08: contact
between a cloth's triangles and edges, as the next step after vertex spheres. The first implementation slice waits
for the lead's review of this document.

Sources:
- This repository at `main` `ed3fa12`. Code is cited as `file:line` at that commit.
- [FINDINGS](FINDINGS.md): 2026-12-08 "NeDO-Web-Sim beside us" (STE-3774); 2026-12-06 "NeDO twist" and "NeDO sheets"
  (STE-3691). Also `docs/measurements/nedo-bench-2026-12-08.json`.
- [CLOTH_DESIGN](CLOTH_DESIGN.md) §2 and §4.3; [DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md) §3.5.
- VBD (Chen et al. 2024) and AVBD (Giles et al. 2025), from the owner's paper notes and the papers. OGC (Chen et al.,
  ACM TOG 44(4) 2025) is cited only from its abstract and project page.
- NeDO-Web-Sim v0.3.0 (`444eb53`, Apache-2.0). It was read in a local clone outside this repository and was not run
  for this document. Its paths are relative to that repository. Nothing of theirs is copied here. Their barrier and
  their safety step are a reference, not a template.

No GPU run was made for this document. Every cost below is an estimate or a prediction (§7), not a measurement.

## Conclusion first

- **The rows.** Add vertex–triangle (VT) and edge–edge (EE) contact rows to the AVBD loop as hard contacts. They are
  the same normal row and two friction rows that every contact has today, with λ ≥ 0, the friction cone, the
  penalty ramp and warm start. The only difference is that each row acts on four particles, weighted:
  - VT: `(1, −b₀, −b₁, −b₂)`, where `b` is the barycentric coordinate of the closest point on the triangle.
  - EE: `(1 − s, s, −(1 − t), −t)`, where `s` and `t` place the closest points on the two edges.
- **When rows are made.** As every contact today, they are found once a step at the step's start, from the step's
  start positions. The normal and weights are then fixed for the step. A row holds a separation `τ` (the cloth's
  self-contact thickness).
- **Pairs that are not yet touching.** A pair still apart at the step's start gets a speculative row. It pushes
  only if the step would close the gap, as [particle CCD](API.md) does today for particle pairs.
- **Which side.** Each pair keeps the side it was first found on, from step to step. That side sets the normal's
  sign, so a pair that has slipped never adopts the wrong side.
- **No barrier, no truncation step.** NeDO-Web-Sim needs both because its optimizer has no hard rows. Here the rows
  are hard. A per-vertex displacement bound (OGC, Newton's VBD, NeDO's DAT) stays a later option, used only if the
  acceptance cases miss without it (§6, S4).
- **No new storage buffer in any existing pipeline.**
  - A contact's four particles fit in today's records: the manifold holds two, and the contact holds two more plus
    the weights (§3.4).
  - Topology already binds the contact points (`layout.ts:758`), so it can read all four.
  - The solve reads manifolds and contacts already.
  - The one new pass, which finds the candidates, binds 5 storage buffers.
- **Opt-in, per particle set.** Defaults compile byte for byte what they do today. Today's sphere path is
  unchanged, so `tests-gpu/nedo-twist.gpu.test.ts` bound 5 still holds on it. That bound pins the sphere path's
  defect, and the new mode is tested in its own files.
- **Smallest first slice (S1): VT rows only.**
  - The CPU reference and the GPU, with single-step parity.
  - Candidates come from today's particle grid, queried per triangle. No new grid.
  - Tests: unit cases, plus the 3-layer cloth and the twist, measured against the predictions in §7.
- **Later slices.** EE comes in S2, after a broadphase bake-off. S3 is the World, spec and page.
- **Predictions to check.** VT alone should keep NeDO-Web-Sim's 3-layer cloth crossing-free through the drop and
  settle. It should not keep the wrung twist crossing-free: edges pass through edges there, so the twist needs EE.

## 1. What exists, and why it fails

- **Today's contact is vertex spheres.** `setSelfCollision` pairs two particles when both are in self-colliding
  ranges (`wgsl-self-collision.ts:46-58`). Each particle is a sphere of the cloth's `thickness`. There is no VT or
  EE contact, no untangling, and no side.
- **The spheres must overlap to close the gaps.** To stop a vertex passing between another layer's spheres, the
  radius must be at least 0.36 × the vertex spacing ([CLOTH_DESIGN](CLOTH_DESIGN.md) §4.3). So a stack is at least
  two radii thick.
  - NeDO-Web-Sim's 3-layer cloth has 36.7 mm spacing and 8 mm between layers. Spheres would need 13 mm radii, so
    the layers would start overlapped.
  - The NeDO sheets scene had to start its layers 22 mm apart, against NeDO's 8 mm (FINDINGS 2026-12-06).
- **Stretching opens the gaps.** In the NeDO twist (41 × 41 sheet, 240 Hz × 10, `tests-gpu/nedo-twist.gpu.test.ts`):
  - With spheres, no edge goes through a triangle up to 6 s.
  - Crossings then grow: 43 at 8 s, 100 at 10 s, 375 at 12 s and 4,571 at 20 s.
  - Edges stretch to 316%, and spheres sized for the rest spacing no longer cover the sheet.
  - Bound 5 pins this: at least 100 crossings at 12 s.
- **The sphere path is cheap.** On the 10K hanging cloth it adds 0.07 ms of GPU time a step (GPU p50 1.638 ms on,
  1.573 off), because a flat cloth makes no pairs. Their self-contact costs 1.42 ms a step on the same cloth (5.164
  against 3.745, pipelined, M4 Max; FINDINGS 2026-12-08). That gap is the cost this design must stay near.

## 2. How others handle it

| | VBD (2024) | AVBD (2025) | OGC (2025) | NeDO-Web-Sim v0.3.0 |
|---|---|---|---|---|
| Solver | Vertex block descent; Newton step per vertex, coloured | VBD plus a dual pass (augmented Lagrangian), hard rows | A contact model for VBD-style local solvers | A learned GNN optimizer from per-vertex gradients only; Jacobi-like, no colouring, no Hessian (their `docs/design.md:117-147`) |
| Pairs | VT and EE | Rigid contacts; self-collision from VBD not revisited | VT and EE on offset geometry | VT and EE, unsigned distance with closest points clamped (`energyContactVt.wgsl:49-99`, `energyContactEe.wgsl:49-88`) |
| Energy or row | Quadratic penalty on depth; contact normal held constant for derivatives | Hard rows: `λ ≥ 0`, friction cone, ramped penalty, warm start | Offset surfaces give orthogonal forces and large radii | Cubic penalty `k(r − d)³/(3r)`, r 2 mm, k 1000; finite at d = 0, so it alone cannot stop a crossing (`energyRef.ts:385-395`) |
| Detection | CCD every n_col iterations, DCD between; can miss events, which the next step's DCD is relied on to catch | Linearised once per step; detection "not part of the contribution" and as costly as the solve | Each vertex's own displacement bound, found with detection; no CCD | Spatial hash of triangles and edges by AABB centre; VT one thread a vertex, EE one a sorted edge; 8 B a pair, global lists, capacity 65,536 VT and 131,072 EE that grow (`spatialHashBuild.wgsl:94-112`, `spatialHashQueryVt.wgsl:104-156`) |
| Safety | CCD (Newton's `SolverVBD` exposes a conservative-bound relaxation, default 0.42) | none beyond the rows | Bounds guarantee no penetration | DAT: each proposal is cut to a separating plane per pair (γ 0.85), and each vertex is kept within R = 0.5 γ × queryRadius (4.25 mm by default) of its last hashed position, re-hashing when that binds (`datTruncateVt.wgsl:186-221`, `datCommit.wgsl:33-65`) |
| Friction | Smoothed IPC friction | Coulomb cone, static/dynamic switch | — | Smoothed IPC-style `ρ(2 − ρ)`; normal not lagged; ε = 0.01 m/s × dt (`energyRef.ts:398-435`) |
| Cost seen | Offline scale | 9.8 ms for 110K blocks with detection (RTX 4090) | 6.3 ms a step for a 50-layer drop (RTX 4090) | 1.42 ms a step for self-contact on the 10K cloth (M4 Max, ours measured); about 146 dispatches a substep in `dat-exact`, by our count of their encoder |

What this design takes from them:
- **From VBD:** the VT and EE pairs, the weighted four-vertex block, and a normal held constant within the step.
- **From AVBD:** hard rows and the dual pass, which this solver already has, and linearising once per step.
- **From NeDO:** primitives hashed by their AABB, global pair lists that grow, skipping pairs that share a vertex,
  and the clamped closest-point routines. These ideas are common to the field; no code is taken.

What it leaves out, and why:
- **Their barrier and DAT.** A penalty that is finite at contact needs a truncation step to stop crossings. A hard
  row does not.
- **CCD inside the iterations.** It would put collision passes inside the iteration loop. That costs dispatches,
  which are the M1's limit ([CLOTH_DESIGN](CLOTH_DESIGN.md) §4.3; PLAN §5).

## 3. Design

### 3.1 Scope and switch

- **What collides.** A particle set with triangles: today, cloth made by `addCloth`, whose `topology.triangles` and
  `topology.edges` exist.
  - Every such set in mesh mode collides with itself and with every other set in mesh mode.
  - A pair is skipped when its two primitives share a particle. The skip is topological; there is no list.
- **The switch.** For example `world.setSelfContact(set, { thickness })`, or `addCloth({ selfContact: 'triangles' })`
  (the name is decision D1, §9). It is opt-in, and a set uses either spheres or mesh contact, not both.
- **Vertex spheres in mesh mode.** They are off between mesh-mode sets, so a stack can be thinner than two radii.
  Each particle stays a sphere of `thickness` against rigid bodies, as today.
- **Refusals.** The same as `setSelfCollision`: sleep, islands and fixed storage.
- **Out of scope:** cloth faces against rigid corners, soft-body surfaces (tets), untangling cloth that already
  intersects, and contact events for particles.

### 3.2 Broadphase

Options:

| | A. Today's particle grid, queried per triangle | B. A hash of triangles and edges (as NeDO) | C. BVH over primitives |
|---|---|---|---|
| VT | One thread a triangle. It scans the grid cells under its AABB, grown by `τ` + the speculative pad (below), and tests every particle found. Exact: any vertex near the triangle is in that box. Each (vertex, triangle) pair is tested once. | One thread a vertex. It scans 27 cells of a triangle hash. | Traverse per vertex |
| EE | Per edge, find the particles near it, then those particles' edges. The box must also grow by half the longest edge, and edges stretch 3× in the twist. Needs a list of each vertex's edges. | One thread an edge in a hash of edges | Traverse per edge |
| New buffers | Triangles (VT); for EE also edges and each vertex's edges. All static, only in the new pass. | The same, plus hash keys, order and cell starts, rebuilt each step | Nodes, rebuilt or refit each step |
| New dispatches a step | 2: the largest particle travel, then candidates | About 5 to 8: count, scan, scatter, then VT and EE queries | More (build and refit) |
| Risk | Cell size follows the particle radius, so a big triangle scans many cells. Thin triangles in a plane keep it at about (edge/cell)² × 2. | Cell size from the largest primitive, so one stretched edge makes every cell large. NeDO keeps a bucket for oversized primitives. | Code size; ordering |

**Recommendation.** Use A for VT in S1. It adds no grid and its query is exact. Decide EE (S2) by a bake-off of A
against B on pre-fixed metrics: the twist's crossings and GPU time a step on the 10K cloth and the twist (decision
D2). C is not proposed.

**Speculative pad.** Each primitive's box grows by `τ` plus how far the pair can close in the step. That is the
largest last-step travel of the primitive's particles, `|v|·dt + |g|·dt²`, plus the largest such travel among all
mesh-mode particles. The second term is one reduction a step, into a counters word. Pairs found only through the
pad are kept only if they are closing, as particle CCD does (`API.md`, "Which pairs").

### 3.3 Rows

**VT** (vertex `v`, triangle `(t₀, t₁, t₂)`), at the step's start:
- `p = Σ bᵢ tᵢ` is the closest point on the triangle (clamped to its edges and corners).
- `d = |x_v − p|`.
- The normal is `n = (x_v − p) / d` when `d > ε`, else the pair's side times the triangle normal. If `n` points
  against the stored side (`n · σ n_tri < 0`, with `n_tri` the triangle's normal), the pair has crossed: `n`
  becomes `σ n_tri`.

**EE** (edges `(a₀, a₁)` and `(b₀, b₁)`):
- Closest points `pₐ = a₀ + s(a₁ − a₀)` and `p_b = b₀ + t(b₁ − b₀)`, clamped to the segments.
- `n = (pₐ − p_b)/|pₐ − p_b|`.
- Parallel edges take `s = 0` and clamp, as the usual routine does. That is fine here because `n` comes from the
  closest points, not from `eₐ × e_b`.
- With `|pₐ − p_b| ≤ ε` the stored side gives `n = σ (eₐ × e_b)/|eₐ × e_b|`. If that is degenerate as well, the
  pair is skipped this step.

**The row** has `n` and the weights fixed for the step:
- Normal row: `C(x) = n · Σ wᵢ xᵢ − τ`, with `w` the four weights above (a vertex of a triangle gets `−bᵢ`).
- Friction rows: on `t₁` and `t₂` (the contact basis of `n`), the weighted motion since the step's start,
  `Σ wᵢ (xᵢ − xᵢ⁻)`. That is the slip AVBD's friction uses for a two-body contact, with the cone `|λ_t| ≤ μ λ_n`
  and the static/dynamic switch.
- Particle `i`'s block: `wᵢ (k C + λ) n` in the gradient and `wᵢ² k n nᵀ` in the Hessian, per row.
  - This is rank one and positive semi-definite, as for a particle–rigid contact today (`wgsl-particles.ts:104-122`).
  - With all `w` = ±1 it is that contact exactly.
- The dual pass updates `λ` and the penalty as for any contact. The row is hard (`λ ≥ 0`, penalty ramped, warm
  started). `C⁻` is stored with the margin and the speculative rule: a gap is stored `/(1 − α)`, so the row pushes
  only if the gap would close (`wgsl-collision.ts:804-811`).

**Thickness and margin.**
- `τ` is a per-set separation, in metres. Two sets meet at the mean of their two `τ`.
- Rows rest at `τ` less a margin. The margin is a fraction of `τ`, as `particlePairMarginFraction` is for spheres,
  default 0.1. The solver's 1 cm default contact margin would undo an 8 mm gap.
- NeDO's contact radius (2 mm) is where its penalty starts, not a separation it holds.
- For the 3-layer case, `τ` = 4 mm: half the gap, so the layers start apart and settle about 3.6 mm apart.

**Side.**
- The side `σ` is found once, when a pair first appears: the sign of `(x_v − t₀) · n_tri` for VT, and of
  `(pₐ − p_b) · (eₐ × e_b)` for EE.
- It uses the step's start positions. If those are within `ε` of the plane, it uses `x − v·dt`.
- It is stored in the contact's key and carried while the pair stays in the list, through the warm-start match
  (§3.4).
- A pair that leaves the list and comes back finds its side again. So a crossing that happens unseen within one
  step is taken as the new side. §3.6 says when that can happen.

**Friction.**
- The pair's coefficient is the larger of the two sets' particle friction, as today's pairs choose it. NeDO uses the
  smaller of `v` and `t₀`.
- A VT or EE contact keeps no static-friction anchors beyond the step. This is the same as today's particle
  contacts, whose creep was measured at 1.1e-4 m in 1.5 s ([CLOTH_DESIGN](CLOTH_DESIGN.md) §4.3).

### 3.4 Records: four particles in today's layout

Today a contact is a manifold of 8 words and contact points of 16 words each:
- Manifold: `ids` = (a, b, first contact, count | generation << 4), and `geo` = (normal, friction)
  (`layout.ts:654-657`).
- Contact point: `rA`, `key`, `rB`, `c0x`, `pen`, `c0y`, `lam`, `c0z` (`layout.ts:663-672`).

A VT or EE contact is a manifold with one contact point:

| Word | Today (two bodies) | Mesh contact |
|---|---|---|
| `ids.xy` | bodies a, b | `v` and `t₀` (VT); `a₀` and `b₀` (EE) |
| `geo` | normal, friction | the same |
| `rA.xyz` | body-local anchor on A | weights `(b₀, b₁, b₂)` (VT) or `(s, t, 0)` (EE) |
| `key` | feature, STICK_BIT | `MESH_FEATURE`, VT/EE, side bit, the triangle or edge index (24 bits) |
| `rB.xy` | anchor on B | the other two particles, `t₁` and `t₂` (VT) or `a₁` and `b₁` (EE), as f32 integers. Exact below 2²⁴ bodies; the solver throws above that in mesh mode. Integers are not bit-cast, so no denormal can be flushed. |
| `c0*`, `pen`, `lam` | C⁻, penalty, λ per row | the same meaning |

**Warm start.** Last step's pairs are found through the contacts table by (a, b) (`wgsl-collision.ts:733-745`).
- Two mesh contacts can share (a, b). For example, a vertex near two triangles whose first particle is the same.
- So the mesh lookup walks the same probe chain until the key matches as well.
- No new table, and the table's insert is unchanged.

**Every reader of `rA`/`rB` must know these records.** The list to audit in S1, so that each either skips mesh
contacts or handles them:
- `copyContacts` and `reuseContacts` (`wgsl-collision.ts:768-819`);
- contact events;
- the sensor and SDF passes;
- sleeping's park and unpark (refused anyway);
- the CCD and particle-margin rewrites;
- `readContacts`.

S1 adds a test that lists every module reading the contact struct and checks each one's mesh handling, as
`tests/particle-ccd-variant.test.ts` checks its rewrites' anchors.

### 3.5 Topology and colouring

- **Bending already does this for joint records.** The 3D topology has a four-endpoint variant for bending records
  (`wgsl-bending.ts:8-13`):
  - adjacency gets one entry per endpoint;
  - a body's neighbours are the other three endpoints of each entry;
  - the adjacency is sized for four entries a slot.
- **The mesh variant does the same for contacts.** `endpoints(id)` (`core/wgsl-topology.ts:87-91`) returns four
  for a contact whose first point's key has `MESH_FEATURE`, reading `rB.xy` from `contactPoints`. `contactPoints`
  is already bound (`layout.ts:758`).
- **Colours.**
  - Each mesh contact makes its four particles a clique. For the colouring, two particles in one row must differ.
  - A vertex resting on a triangle joins it to 3 more particles.
  - The cap is 64 colours (`core/gpu-layout.ts:11`). A clash falls back as today.
  - Colour counts are predicted in §7 and measured in S1.
- **Sort key.** The adjacency sort key orders a contact by its "other body" and `topoSecondary`. For a mesh
  contact it uses `ids.y` and the key's index, so the order is the same from run to run.

### 3.6 What can still pass, and the safety option

Rows exist only for pairs found at the step's start. A crossing can still happen in four ways:
1. **A pair outside the pad.** The pad uses last step's velocities. A sudden acceleration (a target jerked, a fast
   collision) can move a pair further than the pad. Particle CCD has the same limit.
2. **Sliding off the triangle.** The row is a plane through the step's start normal. A vertex that slides off the
   triangle's edge within the step is held by that plane, not by the next triangle. The next triangle is usually in
   the list too, because the pad covers the neighbourhood.
3. **Rows not converged.** At low iteration counts a hard row is not met exactly. The penalty ramp and α
   stabilisation correct it over the next steps, but a pair can sit inside `τ` for a while. A crossing needs the
   error to exceed `τ`.
4. **Wrong side on re-entry.** A pair that left the list and returns after an unseen crossing takes the crossed
   side (§3.3).

**The option, if the acceptance cases miss (S4).** A per-vertex displacement bound, the idea OGC, Newton's VBD and
NeDO's DAT share.
- At detection, each particle stores `β_v` = γ × its distance to the nearest non-adjacent primitive within reach,
  in a spare lane of its body record.
- The particle primal clamps `|x − x⁻| ≤ β_v`.
- For the pairs in the list, this forbids a crossing.
- Its cost: it caps how far cloth can move in a step. At 240 Hz with `β` = 4 mm, a particle moves at most about
  1 m/s. OGC and NeDO answer this by re-detecting within the step. Here that would mean collision passes inside the
  iteration loop. So S4 is built only if S1 and S2 miss the acceptance cases, and its effect on falling cloth is
  measured first.

### 3.7 Binding budget (storage buffers; uniforms do not count; limit 8)

| Pipeline | Today | With mesh contact |
|---|---|---|
| Mesh candidates (new) | — | **5**: bodies, triangles (and edges in S2), grid, pairs, counters |
| Broadphase | 7 | 7, unchanged |
| Contacts | 8 (9 with hulls) | 8 (9): a `meshContacts` entry point in a variant of the module. It reads candidates from a region of the existing `pairs` buffer (two `vec2u` a candidate: `(v or a₀, t₀ or b₀)`, `(t₁ or a₁, t₂ or b₁)`) and writes manifolds and contacts. |
| Topology | 8 | 8: reads `contactPoints`, already bound |
| Solve, particle primal, dual | 8 | 8: reads manifolds and contacts, already bound |

Option B (S2, if chosen) adds a hash buffer to the candidate pass only: 6 or 7 storage buffers.

### 3.8 Memory and cost

**Static, mesh-mode sets only.** Triangles take 12 B a triangle. EE adds 8 B an edge, plus each vertex's edges if
option A is chosen.

| | Vertices | Triangles | Edges | Static (VT; with EE) |
|---|---|---|---|---|
| Twist | 1,681 | 3,200 | 4,880 | 38 KB; 77 KB |
| 3-layer (3 × 31 × 31) | 2,883 | 5,400 | 8,280 | 65 KB; 131 KB |
| 10K cloth | 10,201 | 20,000 | 30,200 | 240 KB; 480 KB |
| 100K cloth (316 × 316) | 99,856 | 198,450 | 298,305 | 2.4 MB; 4.8 MB |

**Per contact (arithmetic).**
- Manifold 32 B + contact point 64 B, both double-buffered for warm start: 192 B.
- Candidate 16 B; adjacency 4 entries.
- About 220 B in all.

How many contacts:
- **Flat cloth: almost none.** For a hanging sheet there are none: a non-incident triangle in the same plane is
  more than `τ` + pad away. NeDO finds 140,811 VT and 322,213 EE pairs on the 10K cloth because its query radius
  (15 mm) is larger than the 12 mm spacing.
- **A stack.** Each layer surface gives about 1 VT per vertex per side. EE gives about the number of edges each edge
  crosses in projection, 3 to 4 per edge, so 6 to 10 per vertex.
- Estimated contacts:

| Case | VT | EE | Memory |
|---|---|---|---|
| 3-layer (2,883 vertices) | 3 to 6K | 8 to 25K | 7 MB at most |
| Two 100K layers | about 0.4M | 1 to 2M | 0.3 to 0.5 GB |

The EE estimate for two stacked 100K layers is over budget. It is also over the 128 MiB storage-binding limit that
`contacts` would need. So:
- EE at 100K needs a cap: rows only for pairs already within `τ`, or closing.
- EE rows can be dropped where a VT row on the same particles already holds.
- This is decision D3. S2 measures the counts before choosing.

**Time (M4 Max, predictions).**
- Detection grows with the number of triangles.
- Rows cost what the existing contacts cost per row: one weighted 3 × 3 block for each of the four particles.
- The cost budget proposed for acceptance (§4) is:

| | Detection, flat hanging cloth | Stacked or wound cloth |
|---|---|---|
| 10K | at most 0.3 ms GPU a step | at most 2× the GPU step of the same scene on the sphere path |
| 100K | at most 3 ms GPU a step | measured, not bounded, until D3 |

## 4. Acceptance (measurable)

All checks are headless on Dawn on the M4 Max. M1 and GTX 1080 figures are not claimed until measured there.
Existing tests, bounds and fixtures are unchanged. The sphere path's pinned defect (twist bound 5) keeps holding,
because that path is not touched.

1. **3-layer cloth at their 8 mm gap.** NeDO-Web-Sim's benchmark scene (their `tests/browser/benchmark.spec.ts`
   :133-149):
   - three 1.1 m sheets of 30 × 30 segments, 8 mm apart, on a sphere of r 0.2 m, 300 Hz;
   - our iterations and material as the NeDO sheets scene chose them;
   - mesh mode with `τ` 4 mm.

   Read every 5 steps for 4 s. Bounds:
   - **no edge through a triangle**, counting each sheet against itself and the others;
   - the layer order held for at least 95% of the vertices measured;
   - nothing non-finite;
   - no contact overflow.
2. **The twisting cloth through all six turns.** `examples/nedo-twist-scene.ts` (41 × 41, 240 Hz × 10, the turns
   take 18 s) in mesh mode. Read every 0.5 s to 18 s. Bounds:
   - **0 crossings at every read**;
   - waist under 0.12 m at 6 s and 12 s, as bound 4 today;
   - finite;
   - no overflow.

   It goes in a new test file. `nedo-twist.gpu.test.ts` stays as it is.
3. **Cost against today's sphere path.**
   - `scripts/nedo-bench.ts`'s 10K hanging cloth, our side, with a mesh-mode arm. Compare its GPU p50 with the
     sphere 'on' arm's (1.638 ms on 2026-12-08), quiet lock held.
   - Bound: within the §3.8 budget.
   - The twist and the 3-layer ms a step are recorded beside the sphere path's. A 100K flat cloth is recorded.
4. **Parity.** A single step of the CPU reference's VT (and later EE) rows against the GPU's, within the f32
   envelope used for particles today. It uses a vertex onto a triangle at rest, at speed, and at an edge and a
   corner.
5. **Defaults.** No pinned module hash, fingerprint or fixture changes (`tests/self-collision.test.ts`,
   `tests/damping.test.ts`, `tests/particle-collision.test.ts`), and the oracle fixtures reproduce as before.

## 5. The cases that show the gap today

These are first runs, recorded in S1 and S2 against the predictions in §7:
- **A vertex dropped onto the centre of one large triangle,** larger than twice the sphere radius. Today it passes
  through.
- **Two sheets dropped crosswise** with `τ` = 2 mm at 36 mm spacing. Today they pass through at that radius.
- **The 3-layer and twist cases above.**

## 6. Slices

| Slice | What | Evidence |
|---|---|---|
| **S1 (first; held for review)** | VT rows on the CPU reference (an opt-in constraint, so `oracle3d` stays bit-identical) and the GPU: the candidate pass (option A), the `meshContacts` contacts variant, topology for four endpoints on contacts, the particle-primal and dual variants, side and warm start through the keyed lookup; a solver-level switch plus the World switch (D1) | Parity (§4.4), the §5 unit cases, the reader audit (§3.4), defaults byte for byte (§4.5); 3-layer and twist measured, bounded only where §7 predicts a pass |
| S2 | EE rows; the bake-off of A and B for EE; the EE count policy (D3) | §4.1 and §4.2 asserted; §4.3 measured |
| S3 | `addCloth({ selfContact })`, scene spec, the 3-layer page beside the NeDO sheets, API and CLOTH_DESIGN updates | The page's scene module through the World, headless |
| S4 (only if S2 misses §4.1 or §4.2) | The per-vertex displacement bound (§3.6) | The miss it fixes, and falling cloth not slowed beyond a stated bound |

Each slice is a draft PR that says "Part of STE-3691".

## 7. Predictions (committed before any code)

| # | Prediction | If wrong |
|---|---|---|
| P1 | S1 (VT only), 3-layer at 8 mm: **0 crossings through the drop and settle (to 2 s)**; crossings start once the sheets wind on the sphere, 1 to 50 by 4 s | Even the flat stack crosses: the side or the pad is wrong, fix before S2 |
| P2 | S1, twist: 0 crossings to 6 s (as spheres); at 12 s between 10 and 150 (spheres: 375). Not 0, because a wrung rope crosses edge through edge | 0 at 12 s means EE matters less than thought: S2 shrinks |
| P3 | S2 (VT + EE), 3-layer: 0 crossings through 4 s | — |
| P4 | S2, twist: 0 crossings to 12 s; to 18 s, 0 with a confidence of 60%, the risk being 300% edge strain and degenerate triangles | A miss at 18 s with no slip outside the pad points to S4 |
| P5 | 10K flat hanging cloth, mesh mode, GPU per step: +0.10 to +0.25 ms over the sphere arm with VT; +0.2 to +0.5 ms with EE | Over 0.3 ms with VT: option A's cell scan is the cost, try B |
| P6 | 3-layer contact counts at rest on the sphere: VT 3K to 6K, EE 8K to 25K | — |
| P7 | Colours: the twist and the 3-layer stay at or under 16, never near the cap of 64 | More: the cliques need a cheaper colouring rule |
| P8 | 100K flat hanging cloth, VT detection: +1 to +3 ms GPU a step | — |
| P9 | Every existing pinned hash, fingerprint and fixture unchanged by S1 | Any change is a bug in the opt-in gating |

## 8. Risks, and what I could not determine

- **EE count at scale** (§3.8) is the largest unknown. It can exceed the 128 MiB binding limit for two stacked
  100K layers.
- **Readers of contact anchors** (§3.4). A missed reader would read weights as anchors. The S1 audit test is the
  guard.
- **Already intersecting cloth** (for example, after a miss) is not untangled. The side keeps a crossed pair
  crossed only if it was found crossed. No untangling (intersection-contour) method is proposed.
- **f32 near contact.** `n · Σ wᵢ xᵢ` subtracts metre-scale positions to millimetre gaps. It should be formed from
  differences (`x_v − t₀` etc.), as the bending and tet rows are (`wgsl-bending.ts:36-39`).
- **M1 and GTX 1080.** The candidate pass adds 2 dispatches a step (S1). Their cost there is unmeasured, and PLAN §5
  names dispatch count as the M1's limit.
- **NeDO's DAT** was read, not run. Its guarantee as described in its code (a separating plane per pair, plus the
  motion budget) was not checked here.

## 9. Decisions for the lead

- **D1 — The switch's name and level.** Recommended: `world.setSelfContact(set, { thickness })` beside
  `setSelfCollision`, and `addCloth({ selfContact: 'triangles', selfThickness })`. Refused together with spheres on
  the same set.
- **D2 — EE broadphase.** Recommended: decide by an S2 bake-off of A (today's grid) against B (a primitive hash),
  on the twist's crossings and the 10K cloth's GPU time.
- **D3 — EE count policy at scale.** Recommended: rows only for pairs within `τ`, or closing; and drop an EE pair
  whose closest points sit at an endpoint (VT holds it). Measure in S2 before capping further.
- **D4 — S1's acceptance.** Recommended:
  - assert P1's settle phase, parity and defaults;
  - record P2 and the costs, without asserting them;
  - assert the twist through six turns only in S2.

## 10. Progress: S1 built (2026-12-08)

Source: branch `ste-3691-vt-contact` from `main` at `ab63c49`. Measured on the M4 Max under headless Dawn only;
[FINDINGS](FINDINGS.md) 2026-12-08 "Vertex–triangle self-contact" holds the runs, and `scripts/self-contact-measure.ts`
makes them. The lead's decisions D1, D3 and D4 were approved as recommended; D2 waits for S2's bake-off.

What S1 holds: VT rows on the CPU reference (`src/avbd3d/ref/self-contact.ts`, `Solver.selfContact`, opt-in) and the
GPU (`GpuSolver3D.setMeshContact`, `wgsl-mesh-contact.ts`, `mesh-contact-stage.ts`), the World switch
`world.setSelfContact(set, { thickness, triangles? })` and `addCloth({ selfContact: 'triangles', selfThickness })`.
The §3 design held, with these departures:

- **Friction is `sqrt(μ_v · μ_t₀)`, not "the larger".** §3.3 said today's pairs take the larger of the two; they take
  the geometric mean (`wgsl-collision.ts`, `wgsl-geometry.ts`), and the VT row does as they do.
- **A triangle whose search box covers more grid cells than the mesh has particles scans the mesh's particles
  instead** (and always past 4,096 cells). Option A as written skipped such a triangle, so a large triangle under a
  small vertex was never seen (§5's "vertex dropped onto one large triangle" is the case). The scan is counted in the
  mesh buffer's header (`readMeshContactCounters().slotScans`).
- **`meshContacts` has its own layout:** the contacts layout less the hull buffer, 8 storage buffers. On the contacts
  layout itself it would have bound 9.
- **`selfThickness` defaults to a fifth of the particle radius**, so the rows' pad sits inside the spheres a cloth
  collides with rigid bodies by, and the default cloth's spacing (12 mm at 'auto') is not filled by the pad.
- `setMeshContact` turns on the bending variants first (`enableBending`): the mesh branch rewrites their
  four-endpoint topology kernels. A set in self-contact therefore steps with the compensated positions a cloth with
  bending rows already has.
- Manifold reuse (`reuseManifolds`) is off while mesh contact is on: a reused step skips the narrowphase, and the
  mesh passes run after it.

The predictions of §7, each held or missed, are in the table below (2026-12-08).

| # | Prediction (§7) | 2026-12-08 | Measured |
|---|---|---|---|
| P1 | 3-layer, VT only: 0 crossings to 2 s; 1 to 50 by 4 s | **Missed** | First at 0.30 s, 365 at most to 2 s, 366 at 4 s. 329 of the 363 at 2 s are two edges through each other; every crossing's endpoints are 3 mm or more from its triangle. Not the side or the pad (the miss clause), as far as found: EE, which S1 does not hold |
| P2 | Twist: 0 to 6 s; 10 to 150 at 12 s | **Missed** | 4 at 1.5 s, 523 at 6 s, 1,817 at 12 s (τ 4 mm; the 12.5 mm spheres: 0, then 375) |
| P3 | S2, 3-layer: 0 through 4 s | — | S2 |
| P4 | S2, twist: 0 to 12 s | — | S2 |
| P5 | 10K cloth, VT: +0.10 to +0.25 ms over spheres | **Not measured** | No quiet GPU window in 2 hours of waiting |
| P6 | 3-layer at rest: VT 3K to 6K rows | **Missed** (fewer) | 1,407 candidates a step at 2 s (rows are a subset); 1,909 manifolds in all, rigid contacts included |
| P7 | Colours at or under 16, never near 64 | **Missed** for the twist (24); held for the 3-layer (15) and for "never near 64" | |
| P8 | 100K cloth, VT detection: +1 to +3 ms | **Not measured** | As P5 |
| P9 | Every pinned hash, fingerprint and fixture unchanged | **Held** on the CPU tests (1,555 pass; `tests/mesh-contact.test.ts` reproduces main's cloth pins with the code present); the GPU gate is pending | |

D4 asked for P1's settle phase to be asserted. It missed, so it is recorded here and not asserted. With edges nine
times τ, edge–edge rows are the main part of a stack's acceptance, not an addition for wrung cloth; this goes to the
lead before S2.

## 11. S2 predictions and bake-off metrics (committed 2026-12-08, before any S2 code)

The lead's decision on S1's P1 miss (2026-12-08): proceed to S2, stacked on S1, with P1 kept as missed for S1.
Everything below is written before any edge–edge code exists. The scenes and reads are S1's
(`scripts/self-contact-measure.ts`: `layers`, `classify`, `twist`, `cost`, `big`), with edge–edge rows on.

**EE rows as built in S2** (§3.3 with D3): a pair of edges of mesh-mode sets that share no particle, with both
closest points inside their segments (a pair whose closest point is an endpoint is a vertex against an edge, which a
VT row of that edge's triangle holds), within the pair's `τ` or closing in the step. Normal `σ (eₐ × e_b)/|eₐ × e_b|`,
`σ` the side taken when the pair is first found; the row holds `n · (pₐ − p_b) ≥ τ` less the margin.

| # | Prediction | If it misses |
|---|---|---|
| Q1 | 3-layer (VT + EE), still sphere, read at 2 s: **τ 4 mm: at most 10 crossings; τ 8 mm and 12 mm: 0** | Mostly mutual pairs: the EE rows or their detection are wrong. Mostly fans: VT, which S1 held |
| Q2 | 3-layer, the sphere turning, by 4 s: τ 4 mm at most 30; τ 8 and 12 mm at most 10 | A count that grows through the turn points to S4 (the displacement bound) |
| Q3 | Twist at τ 4 mm: **0 crossings to 6 s**; at most 20 at 12 s; at most 200 at 18 s (edges past 2× their length by then) | Crossings before 6 s: rows not holding at low strain, a defect, not S4 |
| Q4 | EE rows at rest, 3-layer at τ 4 mm, 2 s: 3,000 to 12,000; none dropped at the default capacity | — |
| Q5 | Colours: 3-layer at most 24, twist at most 32, never at the cap of 64 | More: the EE cliques need a cheaper colouring rule |
| Q6 | 10K flat hanging cloth (`cost`), VT + EE with the chosen broadphase: +0.2 to +0.5 ms GPU a step over the sphere arm (§7 P5's second half) | Over 1 ms: detection on a flat cloth is the cost, before any row |
| Q7 | 100K flat cloth (`big`), VT + EE detection: +2 to +6 ms GPU a step | — |
| Q8 | Every pinned hash, fingerprint and fixture unchanged by S2 | A bug in the opt-in gating |

**D2 bake-off: A against B for EE.** Both are built behind one switch and run on one head, under the GPU quiet lock.
- **A (grid):** one thread an edge. Each edge is listed under its first particle. The edge's box grows by the pair's
  thickness, the travel pad and the longest edge (a reduction each step), and the grid's particles in it give their
  listed edges. Past the cell cap, it scans every edge.
- **B (hash):** one thread an edge. Edges are hashed by their midpoint into cells as large as the longest edge plus
  the thickness and pad; count, scan, scatter, then 27 cells a query. Its buffers are regions of the mesh buffer, so
  no pipeline gains a binding.

Metrics, fixed now:
1. **Correctness, a gate:** Q1 and Q3's crossings at 2 s (3-layer, τ 4 mm) and at 12 s (twist). Both options make the
   same pair list by construction; if one's crossings exceed the other's by more than 10% plus 5, it has a defect and
   loses until fixed.
2. **Cost, the decision:** GPU p50 a step, `--runs 3`, on the 10K flat hanging cloth (VT + EE). B is chosen if its
   p50 is at least 5% lower and its 3-layer and twist GPU ms a step are not more than 10% higher than A's; otherwise
   A, which adds less code.
3. Recorded, not decisive: the 100K flat cloth, the 3-layer and twist ms a step, the candidates a step.

Predicted: B wins. A's box grows by the longest edge on every side, so on the 10K cloth each edge scans hundreds of
cells: +1 to +4 ms for A, +0.2 to +0.6 ms for B.

The loser is committed once, so the bake-off can be rerun, and then removed. FINDINGS records the commit.

## 12. Progress: S2 built (2026-12-09)

Source: branch `ste-3691-ee-contact` from `main` at `62623ae` (S1 merged). Measured on the M4 Max under headless Dawn
only; [FINDINGS](FINDINGS.md) 2026-12-09 "Edge–edge self-contact (S2)" holds the runs. The bake-off build, both
options, is `835dd79`; D2's choice, the edge hash (B), is `e7443d0`.

What S2 holds: EE rows on the CPU reference (`SelfContact.edges`, brute force) and the GPU (the edge hash's passes,
`meshEdgeContact`), on by default wherever VT rows are (`setMeshContact({ edges: 'hash' | 'off' })`,
`GpuSolver3D.meshEdgeMode`). The §11 design held, with these departures:

- **Candidates: 8 a vertex plus 1 an edge, one pool.** 4 an edge put the 100K cloth at 230 MB of contacts, over the
  128 MiB binding (D3's assert caught it).
- **CCD is refused with mesh contact.** `CCD_IMPACT_BIT` is `MESH_BIT` (bit 30) and bits 25 to 31 are all taken; with
  both on, a one-point impact contact would have been solved as a mesh row. An S1 defect, found while counting rows.
- **The key's index has 25 bits** (bit 25 is the EE bit): 2²⁵ triangles or edges at most.
- The blade test's lower bound (0.8 τ) missed on its first run, at 3.18 mm against 3.2 mm: recorded, not asserted.

| # | Prediction (§11) | 2026-12-09 | Measured |
|---|---|---|---|
| Q1 | 3-layer, still: τ 4 mm ≤ 10; 8 and 12 mm 0 | **Missed** | τ 4 mm 184 to 214; 8 mm 148; 12 mm 6. 169 to 183 of them two edges through each other: by its clause the EE rows or their detection are wrong; which is not found |
| Q2 | 3-layer turning, by 4 s: τ 4 mm ≤ 30; 8 and 12 mm ≤ 10 | **Missed** for 4 mm; 8 and 12 mm not run | 184 to 214, the 2 s count: the turn adds none (not S4) |
| Q3 | Twist: 0 to 6 s; ≤ 20 at 12 s; ≤ 200 at 18 s | **Held** to 6 s and at 18 s; **missed** at 12 s | 0 to 6 s in six runs; 23 to 34 at 12 s; 48 to 121 at 18 s (3,946 without edges) |
| Q4 | EE rows, 3-layer at 2 s: 3,000 to 12,000; none dropped | **Missed** (fewer); none dropped held | 1,248 to 1,276 |
| Q5 | Colours: 3-layer ≤ 24, twist ≤ 32, never 64 | **Held** | 16 to 17; 21 to 26 |
| Q6 | 10K cloth, VT + EE: +0.2 to +0.5 ms over spheres | **Missed** | +6.24 ms (8.39 against 2.15); VT alone +1.77. By its clause, detection on a flat cloth is the cost |
| Q7 | 100K cloth, VT + EE detection: +2 to +6 ms | **Missed** | +8.14 ms (23.15 against 15.01); VT alone +2.19 (S1's P8 held) |
| Q8 | Every pinned hash, fingerprint and fixture unchanged | **Held** | `env -u COLLAPSE_BUILDING pnpm check` on `e7443d0`: CPU 1,558 pass, GPU 1,021 pass, build |

S1's P5 and P8, unmeasured in S1, now are: P5 (VT +0.10 to +0.25 ms on the 10K cloth) **missed** at +1.77 ms; P8
(+1 to +3 ms on the 100K) **held** at +2.19 ms.

**Bake-off.** The gate's first reading failed at 12 s of the twist (B 34, A 23; 30.3 allowed); three runs each give
A 23 to 26, B 28 to 34, medians within. The 3-layer is within on the first reading and the medians, over by 2 in one
of three pairs. Both list the same pairs from the same state. B is chosen on cost (79% lower on the 10K cloth, as
predicted: A's box passes the cell cap on a 2 mm grid and scans every later edge); the lead confirms the gate reading.

Open: the 3-layer's fold crossings (Q1), and which of the hash's six passes costs Q6's 4.5 ms.

## 13. S2 follow-up: the fold crossings and edge–edge cost (hypotheses committed 2026-12-09, before measuring)

The lead's direction after #434 (merged as `ae329b4`, B chosen): find why edge–edge rows still let the 3-layer stack
cross at its first fold, and which of the six edge–edge passes costs §12's +4.5 ms on the 10K flat cloth. Measure
each hypothesis before changing anything; defaults stay byte-identical; a default or pin change goes to the lead
first. Written before any of the measurements below exist.

**Method, fold.** The 3-layer scene of §11 (τ 4 mm, `hash`), stepped one step at a time to 0.5 s, reading after each
step every position and every edge–edge row (its two edges, `s`, `t`, normal, side bit, λ). For each crossing new at
step k (an edge through a triangle at the end of k, not at the end of k − 1), each pair of the edge with an edge of
that triangle (sharing no particle) is taken at the end of k − 1 and k − 2: closest points `s`, `t` (inside or not),
`|d|`, `cn = eₐ × e_b / |eₐ × e_b|`, `dot(cn, d)`, the angle between the edges, the pad the candidate test used (last
step's relative endpoint speed × dt) against the approach in step k, and the row the GPU held in step k, if any.

| # | Hypothesis | Signature (in the crossing step k, for the crossing pair) |
|---|---|---|
| F1 | **Detection miss: the pad.** The candidate test pads by last step's relative speed; at the fold the closing speed jumps within one step | No EE row in step k; `s`, `t` inside at k − 1; `|d|` − τ at k − 1 above the pad used, and below the approach in step k |
| F2 | **Detection miss: an endpoint.** The pair is skipped while a closest point is at an endpoint (D3: a VT row holds that), and no VT row holds it either (the vertex is outside the triangles' prisms, at a crease) | No EE row in step k; `s` or `t` at 0 or 1 at k − 1; no VT row of those endpoints against the other edge's triangles |
| F3 | **The side flips with the cross product.** σ is kept from the step a pair was found, but `eₐ × e_b` reverses when the edges turn past parallel; the kept σ then points the row the wrong way and it pushes the edges through | A row in step k whose normal `n` gives `n · d` < 0 at k − 1 while `|d|` > τ (the row's gap about −(`|d|` + τ)); the edges' angle passing through 0 or 180° between the step found and k |
| F4 | **Found already crossed.** The pair is first listed after it has crossed, and its side is taken from the crossed state | No row in step k; the first row for it at k + 1 or later, with `n · d` > 0 in the crossed state |
| F5 | **Rows present, too weak.** The row is right but its penalty does not stop the closing within the step's iterations | A row in step k with `n · d` ≈ `|d|` > 0 at k − 1, and `n · d` < 0 at the end of k; λ at or near its ramp's cap |

Prior, before measuring: F3 and F1 the likeliest (the fold turns edges fast; the sheets fall together, then one
stops on the sphere), F5 the least (S1 found no vertex within 3 mm of a triangle it crosses: deep, not shallow,
crossings). The count at 12 mm (6) fits F1 and F4 (a larger τ lists pairs earlier) and does not tell F3 apart.

**Twist, B above A at 12 s.** If it shares a cause, the twist's crossings to 12 s show the same signatures as the
fold's. Otherwise: two runs of B alone differ (run-to-run divergence; the GPU's atomics order its candidates), which
is measured first as whether two runs of one mode give bitwise equal positions after 0.5 s.

**Method, cost.** The 10K hanging cloth of §11 (`mesh-hash`, τ 4 mm), stepped to 1 s; then each mesh pass replayed in
its own compute pass with timestamps (meshTravel, meshCandidates, then the six: meshEdgeLength, meshHashClear,
meshHashCount, meshHashScan, meshHashScatter, meshEdgeHash), 200 times, p50 each, under the GPU quiet lock. The
replay's six summed is checked against the in-step difference (§12: 8.39 − 3.92 = 4.47 ms).

| # | Prediction | If it misses |
|---|---|---|
| C1 | meshEdgeHash is 70% or more of the six | Another pass dominates: the next row |
| C2 | The hash cell is set by a few stretched edges: the longest edge at 1 s is 40 mm or more (the edges are 12 mm at rest; the pinned corners stretch about 5×), so each edge tests hundreds of others | Under 20 mm: the cost is not the cell size |
| C3 | meshHashScan (one workgroup over 32,768 cells: 30,200 edges) is under 0.3 ms | Over: the scan is the cost |
| C4 | The six in the replay sum to 3.5 to 5 ms | Outside: the replay does not stand for the step |

A fix is proposed only once one pass dominates, with its own prediction, and built only after the lead agrees.

### 13.1 Measured (2026-12-09)

`scripts/self-contact-diagnose.ts` on `ae329b4`'s library (no library change), headless Dawn on the M4 Max only:
`--parts passes,repeat,fold,twist` at 08:30 UTC, then `--parts repeat,fold,twist` at 08:34 with the heights,
speed pads and the repeat's three arms added. [FINDINGS](FINDINGS.md) 2026-12-09 "Why edge–edge rows let the fold
cross" holds the numbers.

| # | 2026-12-09 | Measured |
|---|---|---|
| F1 | **Held: the main cause, with F2.** | 64 and 65 of the fold's 117 and 115 crossing edge pairs (runs 1 and 2). Every fold crossing is in steps 95 to 99 (0.317 to 0.33 s), with an endpoint at the ground (median 0.4 mm above it): the lower sheet's hem lands and stops in the step, the sheets above close 8.5 mm (p50; 10.8 at most) in it, against a pad of 1.4 mm (p50) from last step's relative speed, which was near 0 (the sheets fell together) |
| F2 | **Held.** | 49 of each run's pairs: a closest point at an endpoint at k − 1, so not listed (D3), and no VT row of the endpoint either in 45 to 46 |
| F3 | **Refuted.** | No pair's cross normal changed sign between k − 2 and k − 1; no row pointed through |
| F4 | **Held, as a consequence.** | 78 of the pairs missed, in each run, are listed a step or two later already crossed, and kept crossed |
| F5 | **Rare.** | 3 and 1 pairs |
| C1 | **Held.** | meshEdgeHash 3.87 ms of the six's 4.00 (97%) |
| C2 | **Missed by 0.4 mm; its point held.** | The longest edge 39.6 mm (16 edges over 24 mm; p50 12.3, p99 18.3): a 55.6 mm cell (with τ 4 and twice the 6.0 mm travel), and 318 edges tested per edge |
| C3 | **Held.** | meshHashScan 0.13 ms |
| C4 | **Held.** | The six sum to 4.00 ms (the in-step difference: 4.47) |

The other four edge–edge passes read 0 at p50: under the timestamps' 65.5 µs step here. meshCandidates (S1's
vertex–triangle pass) takes 1.84 ms in the same replay.

**The twist.** The same signatures, in bursts (steps 1554, 1782, 2942): F1 6 and 9, F2 4 to 6, vertex through face
12 to 20, F3 none. But its pairs close 8.5 mm (p50) in a step whose speeds give a pad of 0.15 to 0.3 mm and whose
speed changed 0.008 m/s (p50) over the step before: no pad from velocities lists them. What moves them is not
found. Two runs of B alone are not bitwise equal (below), so the 12 s gap between B and A is within B's own
run-to-run spread and is not attributed to B.

**Not deterministic with edge–edge rows.** Two runs of the 3-layer scene to 0.5 s: bitwise equal with no
self-contact and with vertex–triangle rows only; 5.5 and 6.5 cm apart with edge–edge rows. The cause is not found
(a guess, not measured: edge–edge manifolds share their `(a₀, b₀)` ids far more often than vertex–triangle ones,
so an order fixed by ids may tie).

### 13.2 Proposals (for the lead; nothing built)

**Fold: list by speed, and list vertex–edge pairs.** Both parts are needed: F1 is a pad that assumes the pair keeps
its relative velocity, F2 a pair skipped at an endpoint. As an opt-in first (`setMeshContact({ pad: 'speed' })`, the
default byte-identical):
1. Pad the candidate tests (VT and EE) by the larger of the relative pad and the fastest endpoint's own travel,
   `max |v| · dt`: the closing if one side stops dead in the step. Rows stay as now (made when within τ or closing).
2. List EE pairs whose closest point is at an endpoint too, as vertex–edge rows (normal `d / |d|`, kept side as now).
Predicted, from the measured events (each pair's gap at k − 1 against the pad it would have had): the speed pad lists
107 of the 114 pairs missed at the fold (twice it, 113). So: **3-layer at τ 4 mm, 2 s: 30 crossings or fewer** (from
184 to 214); the twist unchanged within its spread (its misses are not in any velocity); candidates a step in the
3-layer at 2 s 2× to 4× (the layers within τ + 10 mm of each other while falling); the 10K flat cloth +0.2 to +0.6 ms.
If the 3-layer misses: the remaining crossings' signature says which part.

**Cost: cap the hash cell, list the few long edges.** The cell is the longest edge plus the reach, so 16 stretched
edges set it for all 30,200. Cap the edge term at twice the mean edge (an atomic sum beside meshEdgeLength's max) and
put edges over the cap on a short list that one pass tests against every edge; fall back to today's cell if the
list passes 1% of the edges. Every pair is still found by one path or the other. Predicted on the 10K cloth: the cell
55.6 → about 41 mm, tests per edge 318 → 160 to 190, **meshEdgeHash 3.87 → 1.8 to 2.4 ms**, the long pass under
0.1 ms. The travel term (12 of the 55.6 mm) and S1's 1.84 ms vertex–triangle pass are the next costs, not in this.

## 14. The capped edge hash cell (predictions committed 2026-12-09, before any code)

The lead approved §13.2's cost fix as an opt-in, first and on its own (the fold fix follows separately). As built:
`setMeshContact({ edgeCell: 'capped' })` (and `GpuSolver3D.meshEdgeCell`), default `'longest'`, which compiles,
binds and dispatches exactly what it does now. With `'capped'`:
- meshEdgeLength also sums the edges' lengths (µm, with a carry word) and counts them; meshEdgeLong lists each edge
  longer than twice the mean (`L`) in a region of the mesh buffer, room for `ceil(edges / 100)`.
- The hash cell is `min(longest edge, L)` plus the reach (as now: the most thickness and twice the travel), or the
  longest edge as now when more edges are long than the room.
- meshEdgeHash skips a long edge and a long partner; meshEdgeLongPairs (one workgroup a listed long edge) tests it
  against every edge, each pair once, the lower edge index first, through the same test. Every pair within reach is
  found by one path or the other: two short edges' midpoints are within `L` plus the reach of each other.

| # | Prediction | If it misses |
|---|---|---|
| E1 | From the same state, `'capped'` lists exactly the edge–edge and vertex–triangle candidates `'longest'` does: with no long edge, with a few, and with more than the room (the fallback). Asserted (`tests-gpu/mesh-contact.gpu.test.ts`) | A pair lost or doubled: a defect, not shipped |
| E2 | The default compiles the text it does now (`meshCandidatesWGSL(false)` is `MESH_CANDIDATES_WGSL`), with the same pipelines, buffer and dispatches; every pin unchanged (the gate) | A bug in the opt-in gating |
| E3 | 10K hanging cloth at 1 s (§13's replay): the cell 55.6 → 38 to 44 mm; edges tested per edge 318 → 150 to 200; meshEdgeHash 3.87 → **1.8 to 2.4 ms**; meshEdgeLong and meshEdgeLongPairs together under 0.15 ms; 5 to 60 long edges, no fallback | Under 1.8: better than the cell's square; over 2.4: the travel term or the long pass is the cost |
| E4 | 10K hanging cloth, GPU p50 a step (`cost`, 3 runs): 8.39 → **6.3 to 7.0 ms** | — |
| E5 | 100K flat cloth, GPU p50 a step: 23.15 → 19 to 22 ms (recorded, not decisive) | — |
| E6 | 3-layer and twist: crossings within B's run-to-run spread (§12: 184 to 214 at 2 s; 28 to 34 at 12 s), their GPU ms a step no more than 5% higher | More crossings: E1 missed a case |

### 14.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-edge-cell` at `39e3255`, the commit that holds the opt-in, its tests and the scripts' arm
(removed after; recover them from it). Every arm ran in one session under the GPU quiet lock, the default
(`'hash'`, the longest edge's cell) beside `'capped'`, with `scripts/self-contact-diagnose.ts --parts passes
--edge-cell longest|capped` and `scripts/self-contact-measure.ts --parts cost,big,layers,twist --edges hash,capped`.

| # | Measured | |
|---|---|---|
| E1 | Same edge–edge and vertex–triangle counts at every seed, with 0, 3 (tested apart) and 6 long edges (over the room of 3: the fallback), first run | held |
| E2 | `meshCandidatesWGSL(false)` is `MESH_CANDIDATES_WGSL`; the default World's pins and the gate unchanged | held |
| E3 | Cell 55.64 → 43.71 mm (held); edges tested per edge 318.5 → 203.2 (missed, just over 200); meshEdgeHash 3.74 → **3.67 ms** (missed: −2%, not −40 to −50%); meshEdgeLong under the timestamps' 65.5 µs, meshEdgeLongPairs **1.05 ms** (missed); 4 long edges, no fallback (the count missed, below 5) | missed |
| E4 | 10K step 8.43 → **8.55 ms** (missed: slower; the runs 8.01 to 8.57 and 8.15 to 8.72) | missed |
| E5 | 100K step 23.06 → **24.92 ms** (missed: +1.86 ms, with no long edge and nothing listed) | missed |
| E6 | Crossings: 3-layer 192 and 196 at 2 s (within 184 to 214), twist 25 and 33 at 12 s (capped within 28 to 34; the default's own run below it), 116 and 61 at 18 s. GPU ms a step: 3-layer 13.88 → 15.66 (+12.8%), twist 14.44 → 15.45 (+7.0%) | crossings held, ms missed |

What it means:
- **The pass's time does not follow its tests.** 36% fewer edges tested per edge took 2% off meshEdgeHash. §13.2
  read the cost as the cell's tests (C2/C3: the cell set by the longest edges); the cell did shrink as predicted,
  and the time did not. What sets meshEdgeHash's 3.7 ms is not found. Not measured: the slowest lane of each
  wave (the dense fold's edges), the 27 bucket probes an edge makes whatever the cell, and the long flag read
  `'capped'` adds to each test.
- **The long pass is latency-bound.** A workgroup a long edge, each sweeping 30,200 edges 64 at a time: 4 workgroups
  on the whole GPU for 1 ms. Under 0.15 ms assumed the GPU's throughput, which 4 workgroups cannot use.
- **On a flat cloth it only costs.** At 100K, no edge is long and nothing is listed, yet a step takes 1.86 ms more:
  meshEdgeLength's three more atomics on single words over 300,000 edges, meshEdgeLong over every edge, the long
  pass's 3,000 empty workgroups, the flag reads. Not separated.
- **The opt-in is not kept.** It changes nothing listed and nothing crossed (E1, E6), and every step measured is
  slower. The lead merged this record and dropped the code (2026-12-09). Making it pay would need the hash pass's
  cost found first, then the long pass split across workgroups.

**Open question (not investigated):** a third fewer tests took 2% off meshEdgeHash, so its cost is probably
occupancy, memory traffic or divergence rather than the number of tests.

## 15. The fold fix: a speed pad (predictions committed 2026-12-09, before any code)

The lead approved §13.2's fold fix as an opt-in in its own change: a speed-based pad, and vertex–edge rows for the
pairs whose closest point is at an endpoint (F2). Reading the rows again before building changed the second part.
**A vertex–triangle row is already a vertex–edge row** when the vertex's closest point on the triangle is on its
boundary: meshContact then takes `n = d / |d|` (§3), and every edge is a triangle's. F2's misses (46 of 49 without
a vertex–triangle row either) were not listed, a pad miss like F1's, not a missing kind of row. What such a row
lacks is a kept side: `d / |d|` turns over with `d` when the vertex passes the edge. So, as built:

`setMeshContact({ pad })`, default `'relative'` (compiles, binds and dispatches exactly what it does now). The two
others are this change's bake-off:
- `'speed'` (§13.2 as written): each vertex–triangle and edge–edge candidate test pads by the larger of the relative
  pad and the fastest of the pair's particles' own travel, `max |vᵢ| · dt`.
- `'directional'`: the same, but each particle's travel only along the separation `d̂` (A's side − B's), towards the
  other side: `max(0, −vₐ · d̂, v_b · d̂) · dt` over A's and B's particles. That is the closing if one side stops
  dead; it leaves out a fast sheet's own neighbours across its plane, which `'speed'` lists at every step it moves
  (a 300 Hz cloth at 3 m/s has a 10 mm pad against 12 mm edges).
- Both: a pair found only through that pad keeps its row (open, c₀ = (gap + margin) / (1 − α)) whether closing or
  not: F1's pairs had a relative speed of about 0. And a boundary vertex–triangle row keeps its side: `d / |d|`
  turned towards last step's normal for the same pair when there was one.
- EE-derived vertex–edge rows are **not** built. If crossings with F2's signature remain, they are next.

| # | Prediction (3-layer at τ 4 mm unless said; baselines from FINDINGS 2026-12-09's runs) | If it misses |
|---|---|---|
| G1 | `'relative'` compiles the text it does now (asserted), every pin unchanged (the gate) | A bug in the gating |
| G2 | Two free blades falling together at 3 m/s, 10 mm apart (over τ, relative speed 0): one step lists the edge–edge pair with `'speed'` and `'directional'`, not with `'relative'` (asserted) | The pad or its reach is wrong |
| G3 | **Crossings at 2 s: 30 or fewer** with `'speed'` and with `'directional'` (from 184 to 214) | Over 30: the remaining crossings' signature (the diagnose script's fold part on the arm) says which part |
| G4 | Candidates a step at 2 s, VT and EE: `'speed'` 2× to 4× (from 774 and 1,287), `'directional'` 1.5× to 3×; none dropped | More: the pad lists the sheets' own neighbours |
| G5 | GPU ms a step: 3-layer 13.9 → 15 to 19 (`'speed'`), 15 to 18 (`'directional'`); 10K hanging cloth 8.43 → +0.2 to +0.6 ms (`'directional'`), +0.5 to +2 ms (`'speed'`); 100K flat cloth within 5% (`'directional'`), none dropped with either | — |
| G6 | Twist: within the default's spread (23 to 34 at 12 s, 48 to 121 at 18 s): its misses are not in any velocity (§13.1) | Fewer: some were |
| G7 | Choice: `'directional'` if both hold G3; then the cheaper on G5 | — |
| G8 | Added by the lead before any run: of the crossings that remain, the share that **no row held** at the step they crossed (no edge–edge row of the pair and no vertex–triangle row of an endpoint against the partner's triangles; for a vertex through a face, no vertex–triangle row), against the share **found and crossed anyway** (a row held). The diagnose script's fold part with the arm, each event once, to 0.5 s. Predicted: with either new pad, found-and-crossed is the larger share (the pad lists what §13.1 missed) | Mostly not held: detection is still the next step; mostly held: row strength is |

If neither form holds G3, the miss is recorded and the change stops at a draft PR: nothing is tuned past these
metrics (the lead, 2026-12-09).

### 15.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-fold-fix` at `f52e8cb`. One session under the GPU quiet lock, the three pads one after
another: `scripts/self-contact-measure.ts --parts cost,big,layers,twist --edges hash --pad <pad>` and
`scripts/self-contact-diagnose.ts --parts fold --pad <pad>`, to 0.5 s as G8 says and then to 2 s (below).

| # | Measured (`'relative'` → `'speed'`, `'directional'`) | |
|---|---|---|
| G1 | `'relative'` compiles the default's text (asserted); the pins and the gate unchanged | held |
| G2 | The blades falling together: 1 edge–edge candidate with `'speed'` and `'directional'`, 0 with `'relative'` (first run) | held |
| G3 | **Crossings at 2 s: 192 → 57, 52** (≤ 30 predicted). Both then grow while the sphere turns: 131 and 84 at 4 s (`'relative'` stays at 192). First crossing 0.317 → 0.333, 0.533 s | **missed** by both |
| G4 | Candidates a step at 2 s: VT 776 → 929, 895; EE 1,212 → 1,504, 1,473 (1.15× to 1.24×: fewer than predicted); none dropped | missed (fewer), none dropped held |
| G5 | 3-layer 14.62 → 17.42, 16.19 ms (held). **10K hanging cloth 8.44 → 14.13, 9.57 ms** (+5.7 and +1.1 ms; missed): `'speed'` lists 5.35 M vertex–triangle candidates over the run against 21 K, `'directional'` 70 K. 100K flat cloth 22.98 → 22.89, 22.99 (held; nothing listed) | 3-layer held, 10K missed |
| G6 | Twist at 12 s 29 → 5, 8 (below the 23 to 34 spread: fewer); at 18 s 82 → 99, 60 (within 48 to 121) | missed (fewer at 12 s) |
| G7 | No choice: neither holds G3 | — |
| G8 | To 0.5 s (as stated): `'relative'` 135 events no row held, 7 held; `'speed'` 0 and 8; `'directional'` no event before 0.5 s. **To 2 s** (the window G3 counts; run after, the same classification): `'relative'` 126 and 15; **`'speed'` 0 and 56, `'directional'` 0 and 51**. Of the held: 50 and 49 a vertex through a face its vertex–triangle row held, 5 and 2 an endpoint a vertex–triangle row held, 1 and 0 an edge–edge row | found and crossed: the larger share, all of it |

What it means:
- **Detection is no longer the fold's problem.** With either own-travel pad, every crossing to 2 s had a row at the
  step it crossed; without, 126 of 141 had none. The next step is the rows themselves: almost all are a vertex going
  through a face whose vertex–triangle row it held. Why that row does not hold is not measured here.
- **Neither form reaches G3**, so per the lead nothing is tuned and the change stops here, as a draft. `'directional'`
  has the fewer crossings (52 against 57 at 2 s, 84 against 131 at 4 s) and the smaller cost; `'speed'` is ruled out
  by its 10K cost (a fast sheet lists its own neighbours: 5.35 M candidates).
- The twist's 12 s count fell below its spread with both pads, against G6: some of its misses were in the velocities
  after all.

**Decision (the lead, 2026-12-09):** ship `'directional'` as an opt-in, with G3 recorded as missed: it cuts the
crossings by 73% and closes detection for +1.1 ms on the 10K cloth. `'speed'` is not offered (worse on every
count); its code, measured above, is removed and recoverable from `f3d398f`. `'relative'` stays the default.

## 16. Why edge–edge rows make runs differ, and the fix (predictions committed 2026-12-09, before any code)

(§15, the fold fix's pad, is on its own branch; this section is numbered past it.) §13.1 found that two runs of the
3-layer scene with edge–edge rows differ (5.5 and 6.5 cm at 0.5 s), while no self-contact and vertex–triangle rows
alone repeat bit for bit. **The cause, by reading** (not yet by experiment): the topology sorts each particle's
constraint list into a fixed order (`adjKey` in [`wgsl-topology.ts`](../src/core/wgsl-topology.ts): the other body,
then `topoSecondary`, the contact key), so the primal sums a particle's rows the same way every run; equal keys keep
the order the atomic fill left. A mesh contact has four particles but its key names two: for any particle not `a₀`,
`other` is `a₀`, and the key holds only the first edge `e` of an edge–edge pair. So the rows `(e, f)` and `(e, f′)`
on one particle tie whenever both are present, which a fold makes common. A vertex–triangle key holds the triangle,
which with the vertex names the row, so those never tie.

**The fix (mesh contact only):** [`meshTopologyWGSL`](../src/avbd3d/gpu/wgsl-mesh-contact.ts) also rewrites
`adjKey` and `keyLess` to a four-word key: for a mesh contact, `b₀` and `b₁` (the second edge, or `t₀` and `t₂`) after
the two words as now; `0, 0` for every other constraint. Only ties are reordered, and vertex–triangle rows had none.
Without mesh contact the module is untouched.

| # | Prediction | If it misses |
|---|---|---|
| H1 | Two runs of the 3-layer scene to 0.5 s with edge–edge rows (`scripts/self-contact-diagnose.ts --parts repeat`) are bitwise equal | Another order-dependent sum or emission: the cause is not (only) the sort |
| H2 | No self-contact and vertex–triangle only: the same positions, bit for bit, as before the change (a hash of the positions from each build) | A vertex–triangle tie existed after all |
| H3 | Without mesh contact, every module, buffer and dispatch unchanged (the pins, the gate) | A bug in the gating |
| H4 | 3-layer GPU ms a step within 5% (the sort's key is two words longer only in the mesh module) | — |

### 16.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-adj-key` at `7247e0d`; the "before" build is `eb48324` (the same tree less the fix). One
session under the GPU quiet lock: `scripts/self-contact-diagnose.ts --parts repeat` on each build (each config run
twice, a hash of each run's positions) and `scripts/self-contact-measure.ts --parts layers --edges hash` on each.

| # | Measured | |
|---|---|---|
| H1 | Edge–edge (`'hash'`) runs: before 7.0 cm apart at 0.5 s (8,647 of 8,649 coordinates differ); after, **bitwise equal** (both `1285c236…`), first run | held |
| H2 | No self-contact `e2acef32…` and vertex–triangle only `f136a44d…`, the same hashes before and after, each run twice | held |
| H3 | The pins and the gate unchanged | held |
| H4 | 3-layer GPU p50 14.641 → 14.641 ms a step (p95 19.05 → 18.74); crossings 195 and 194 at 2 s, within 184 to 214 | held |

What it means: the cause was the sort key, as read. In this scene to 0.5 s nothing else in the mesh contact path
showed a dependence on the order the atomics leave; other scenes and longer runs are not checked. Earlier measurements of edge–edge runs (§12 to §15) each came from one run of a scene that did not
repeat; their run-to-run spreads stand as measured.

## 17. Why a vertex goes through a face whose row it held (hypotheses committed 2026-12-09, before measuring)

With `pad: 'directional'` (§15) every crossing of the 3-layer scene to 2 s happened through a row held at the step
it crossed (51: 49 an edge through a face, its vertex–triangle row held; 2 an endpoint pair). The lead asked why:
strength, side or normal. Diagnosis only: no default, pin or library change.

**What "held" counted.** §13's classifier calls an edge-through-face event held when *either* endpoint of the edge
had a vertex–triangle row against that face at the crossing step k. So the first question is which endpoint went
through. Signatures, each event once, read in order (the first that matches):

| # | Hypothesis | Signature (positions at the end of k − 1 and k; the rows step k used) |
|---|---|---|
| V4 | **The other endpoint.** The endpoint with the row stayed on its side; the edge's other endpoint, with no row against the face, went through | The endpoint whose side of the face's plane changed in step k (by the unoriented face normal; inside the face's extent) has no row against the face at k |
| V2 | **Side.** The row of the endpoint that went through pointed through already | That endpoint's row at k has `n · (p − q) < 0` at the end of k − 1 (q its closest point on the face), with \|p − q\| over τ / 2 |
| V3 | **Normal.** The row is a boundary row: its normal `d / |d|` lies off the face normal, so it holds the vertex off the edge while the vertex passes the face's plane | That endpoint's row at k has a barycentric weight ≤ 1e-6 (its closest point on the face's boundary) |
| V1 | **Strength.** A right-side face row held, and the vertex went through it anyway | Otherwise: the row interior and pointing right. Recorded: its λ and penalty at k, the depth at k (`n · (p − q) − τ`), the vertex's approach in step k |

Also recorded for each: the face's mesh against the vertex's (the same sheet or another), the step, the row's
side bit. If V1 dominates, the next question is the penalty ramp against the approach speed (`pen` against `PENALTY_MAX`,
the iterations); if V4, the edge's other endpoint is a detection miss the "held" count hid; if V2 or V3, the row's
geometry.

Predicted (stated before measuring, from the fold's shape — sheets piled at a hem, vertices near faces' edges):
V4 and V3 together are most of the 49; V2 a few; V1 the rest. Measured: `scripts/self-contact-diagnose.ts --parts
fold --fold-to 2 --pad directional`, its new vertex–face breakdown; and the same with `'relative'` for its 12.

### 17.1 Measured (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-vt-row-diagnosis` from `main` at `6bb5be6` (with `pad: 'directional'` and §16's sort key).
`scripts/self-contact-diagnose.ts --parts fold --fold-to 2 --pad directional` twice (10:38 and 10:41 UTC, the second
also recording each row a step before), and once with `'relative'`. The two `'directional'` runs gave the same tally,
event for event (§16 at work).

**The run itself.** 46 crossing events to 2 s: 43 through a row held, 3 with none (2 an edge pair the pad missed and
found crossed, 1 a vertex through a face with no row). §15.1's run at `f3d398f`, before §16's sort key changed the
trajectory, had 51 and 0: detection is closed in that run, nearly in this one.

**The 42 vertex-through-face events with a row held** (each an edge of a fan through one face; distinct pairs in
brackets):

| # | Events | |
|---|---|---|
| V4 the other endpoint | 0 | refuted |
| V2 side | 0 | refuted |
| V3 normal (a boundary row) | 0 | refuted |
| V1 strength | **30 (6 vertex–face pairs, 6 vertices)** | the case |
| — none of the four: no endpoint changed side | 12 (2 vertices, 6 fan edges each) | not predicted, below |

Predicted "V4 and V3 most, V2 a few, V1 the rest": **missed**; V1 is all of the four.

**What V1 looks like** (the 6 pairs): the vertex is **in the face's plane**, 0.0006 to 0.048 mm on the far side of
its row's normal at the end of k − 1 (under τ / 2, so not V2), and the same at k: depth `n · (p − q) − τ` = −3.985 to
−3.999 mm, about −τ. Each row is interior (smallest weight 0.012 to 0.16), on its kept side, and **was there a step
before** on the same side. Its penalty is 241 to 552 (PENALTY_MAX 1e10) and grew 0.1 to 4 over the step; λ −0.76
to −9.9. 3 of the 6 are a sheet against itself.

**Not measured, the reading:** a penalty that hardly ramps while the vertex sits τ deep says the dual sees an error of
0.003 to 0.04 mm, not 4: 12 iterations of β·|C| (β 10⁴) make up the 0.1 to 4 it grew plus the 0.24 to 0.55 that
γ 0.999 takes off a step.
That is AVBD's stabilization: a row aims to remove (1 − α) = 1% of a standing depth a step (α 0.99), 0.04 mm here. A
vertex pressed into a face (the fold's layers under the stack) is then held in the plane, not pushed out to τ:
strength, by α, not by the penalty's cap. The test: the same trace with a lower α for mesh rows (a measurement
variant, no default change).

**The 12 not predicted:** two vertices (1079 and 1803, each against another sheet's face) whose fan edges came to pass
through a face without either end changing side: the vertex was already past the face's plane but beside the face,
and the face moved over it. A vertex the face's boundary passes over: an edge of the face and an edge of the fan
cross; the edge–edge rows did not hold that pair. Not classified further here.

**With `'relative'`** (to 2 s): 8 such events, V1 1, the not-predicted kind 7; its 123 crossings with no row held are
§13.1's detection misses.

## 18. Mesh rows at a lower α, the slide-over pairs, and the no-row crossings (predictions committed 2026-12-09, before any code)

The lead approved three measurements after §17 (2026-12-09), no default changed:

**A. A lower α for mesh rows only.** A measurement-only opt-in, `GpuSolver3D.meshAlpha` (`@internal`, `null` the
default, set before the first `setMeshContact`, compiled in): a mesh row's normal row asks for (1 − meshAlpha) of its
step-start depth instead of (1 − α), and a speculative row stores its gap over (1 − meshAlpha), so its gap means the
same. The warm start keeps the step's α (λ·α·γ), so only the stabilization moves. `null` compiles the modules it does
now, byte for byte (asserted). Arms: 0.99 (the step's α, the baseline), 0.9, 0.5, 0. The 3-layer scene, τ 4 mm,
`pad: 'directional'`: `scripts/self-contact-measure.ts --parts layers` to 4 s and `scripts/self-contact-diagnose.ts
--parts fold --fold-to 2`.

Jitter and energy are new metrics of the layers part, from the reads every 5 steps: the cloth's kinetic energy
Σ ½ m v² averaged over 1.5 to 2 s (draped, the sphere still) and over 2 to 4 s (the sphere turning), and the fastest
particle over 1 to 2 s.

| # | Prediction (baseline 0.99 measured in the same session) | If it misses |
|---|---|---|
| A1 | Crossings at 2 s: 0.9 from 10 to 30; 0.5 and 0 at 10 or fewer | More: holding a vertex in the plane is not what lets it through |
| A2 | V1 events to 2 s (30 at 0.99, §17.1, repeated exactly): 0.9 at 10 or fewer; 0.5 and 0 at 3 or fewer | — |
| A3 | Energy and jitter: 0.9 within 1.5× of 0.99 on all three; 0.5 1.5× to 4×; 0 over 4×, its fastest particle over 0.5 m/s (a 3.6 mm depth taken out in one 1/300 s step is about 1 m/s) | Lower: the penalty, not α, limits the push |
| A4 | Crossings at 4 s fall with α as at 2 s, except 0, whose energy adds crossings: more than 0.5's | — |
| A5 | GPU ms a step within 5% of 0.99 for every arm; every arm finite, no overflow | — |

Fixed now, before any run: a value **clearly wins** if its crossings at 2 s are 30 or fewer (§15's G3) and at most
half of 0.99's, its energy over both windows and its fastest particle at most 2× of 0.99's, it is finite with no
overflow, and its GPU ms within 5%. Of those, the highest α (the least change) is proposed as an opt-in; nothing is
built until the lead replies. None: the miss is recorded.

**B. The two slide-over vertices** (§17.1: 1079 and 1803, 12 events). For each pair of a fan edge and an edge of the
face that passed each other in the step (the signed volume of their four points changed sign, both closest points
inside), at k − 1:
- **E1** an edge–edge row held the pair (found and crossed);
- **E2** no row, and the pair's closest points at k − 1 were at an end (s or t not in (0, 1)): meshEdgeContact's
  interior test rejects it;
- **E3** no row, interior, within τ plus the pad (not closing, or the edges near parallel);
- **E4** no row, interior, past τ plus the pad (a pad miss).
Predicted: **E2** for both: the face's edge passes over the vertex near the fan edge's end, where the closest point
is the vertex itself.

**C. The 3 crossings with no row** (§17.1) are one place in one step: step 479 (1.597 s), one sheet's particles
979 to 1044 near its boundary, two edge pairs and a vertex through a face. Each pair was 5.9 to 6.5 mm apart at
k − 1 with a pad of 0.01 mm, and 0.6 to 0.7 mm past at k: 6 mm closed in one step, from a pair at rest. Either:
- **C1 noise**: run to run, such a snap happens or not; before §16's sort key, runs differed, and §15.1's one run did
  not have one. Signature: the same trace with §16's sort key reverted (a scratch worktree, `2991708` reverted, not
  committed), five runs: one or more no-row events in at least one;
- **C2 the order**: §16's order exposes it. Signature: 0 no-row events in all five.
Predicted: **C1**. Also recorded, whichever holds: the in-step displacement of the six particles at step 479 against
the scene's largest that step.

### 18.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-alpha-mesh` from `main` at `57a52ad`, the hook and records at `c973b59`. All runs were under
the GPU quiet lock, but the machine had other load: ioreg showed 54 to 90% GPU utilization through the runs. GPU ms
are therefore compared only within one job. Before moving on, a correction to §17.1's classifier, found while
recording B.

**The "slide-over" kind is V1.** The vertex is within 0.03 mm of the face's plane at both ends of the step: 1079 went
−0.028 → +0.019 mm and 1803 went +0.025 → −0.001 mm. Measured against each step's own plane, it crossed. §17's side
test tested step k against k − 1's normal, and that missed the crossing because the face turned 0.56° and 0.24°.
In none of these events did a fan edge and a face edge pass each other. So §17.1's 42 events are **all V1: 8
vertices, each held in the plane by a right-sided row.** B's signatures E1 to E4 do not apply. Its prediction (E2)
**missed**, along with the classification it was meant to refine.

**A. Mesh rows at a lower α.** The diagnose trace, `'directional'`, to 2 s:

| α | Events | No row held | V1 (fan edges; vertices) | Other |
|---|---|---|---|---|
| none (the step's 0.99) | 46 | 3 | 30 + 12 in-plane; 8 | — |
| 0.99, compiled in | 54 | 0 | 42 + 10; 8 | — |
| 0.9 | 170 | 53 | 53 + 37; 11 | V3 5 |
| 0.5 | 145 | 22 | 76 + 22; 16 | V3 6, V4 1, both ends 3 |
| 0 | 128 | 21 | 35 + 20; 8 | **V2 18**, both ends 3 |

The layers measurement (`--parts layers --edges hash --pad directional`) ran to 4 s for none, 0.99 and 0.9. For 0.5
and 0 it ran to 2 s only: their 4 s runs did not finish in 15 minutes each.

| α | Crossings at 1 s, 2 s (4 s) | First | Energy 1.5 to 2 s, J (2 to 4 s) | Fastest 1 to 2 s, m/s | GPU ms p50 (same job) |
|---|---|---|---|---|---|
| none | 38, **49** (64) | 0.533 s | 1.80e-4 (0.511) | 1.42 | 16.38; 12.99 in the 2 s job |
| 0.99, compiled in | 48, 52 (58) | 0.533 s | 1.64e-4 (0.469) | 0.80 | 16.33 |
| 0.9 | 61, **441** (1,012) | 0.350 s | 5.57e-2 (0.092) | 18.4 | 33.29 |
| 0.5 | 1,388, **1.5 M** | 0.317 s | **906** | **979** | 115.1 (2 s job) |
| 0 | 124, **124** | 0.317 s | 5.59e-5 | 0.57 | 14.10 (2 s job) |

Against the predictions:
- **A1 missed.** Every lower α has more crossings at 2 s: 441, 1.5 M and 124, against 49.
- **A2 missed.** V1 is not removed: 11, 16 and 8 vertices, against 8.
- **A3 missed every way.**
  - 0.9 is 300× the energy, not within 1.5×.
  - 0.5 blows up: it stays finite, but at 979 m/s.
  - 0 is the calmest arm, at 0.31× the energy. That is "lower: the penalty, not α, limits the push".
- **A4.** 0.9's count at 4 s grows to 1,012. 0.5 and 0 were not measured to 4 s.
- **A5 missed** for 0.9 (2×) and 0.5 (9×). 0 was +9% within its job.
- **No value wins under the fixed rule**, so nothing is proposed.

What it means:
- **§17.1's reading is refuted: α is not what holds the vertex in the plane.** At α 0, a mesh row asks for its whole
  depth every step. Even so, V1's vertices still end the step at −3.95 to −3.99 mm (about −τ), with penalties of 307
  to 2,869. So something holds them there against a row that asks for the full depth.
- **The next candidate (not measured): conflicting rows.** A vertex between two faces of a stack, pushed by each
  face's row towards the other, would sit where those pushes balance: in a plane, not out at τ. The sheets are 8 mm
  apart with τ at 4 mm on each side.
- **A lower α also adds energy at 0.9 and 0.5, and adds side flips (V2) at 0.** Nothing here supports shipping a
  mesh α.
- **Round-off alone moves the count.** The same α compiled as a constant instead of read from the uniform gives 54
  events instead of 46, and 52 crossings at 2 s instead of 49.
- **One 0.5 diagnose run did not finish.** The first one ran 2 hours, until the background limit stopped it. A rerun
  finished in 70 s with 145 events. That repeat is not established under 0.5, whose layers run blew up.

**C. The 3 crossings with no row held.** The trace was rerun with §16's sort key left out, in a scratch worktree with
the rewrite skipped (not committed). Five runs gave 0 such events each, with 56, 48, 38, 44 and 52 events held.

**By the committed signature that is C2, so C1 missed.** But the 0.99-compiled arm, which keeps §16's key and
changes only round-off, also has 0. Seven trajectories of the same scene have now been traced: none, 0.99 compiled,
and the five without §16's key. Only one shows the snap: the one `main` happens to run.

So the order exposes nothing systematic. The snap is a rare event, and a deterministic run shows it every time or
never. The event-count spread over those seven trajectories is 38 to 56.

What the snap is, measured (the rerun with rows recorded):
- **Particle 1013's travel.** 0.004 mm in step k − 1, then **9.03 mm in step k**, the scene's largest that step
  (p99 0.30 mm, median 0.01 mm).
- **Its rows at k − 1.** A vertex–triangle row against (979, 980, 1010) with λ −26.7 and penalty 1,005, and an
  edge–edge row (1013–1043 against 979–980) with λ −26.6.
- **Its rows at k.** The edge–edge row is gone, and the vertex–triangle row has λ 0 (penalty 1,264).
- **Not measured: why the edge–edge row was not re-made in step k.** The particle was held between two loaded rows,
  lost one, and moved 9 mm in a step. Its neighbours' edges then crossed the faces beside it, as two edge pairs and a
  vertex through a face. A step-start pad can't list that.

**Decision (the lead, 2026-12-09):** the record is kept and the hook is not. `GpuSolver3D.meshAlpha`, its test and
the scripts' `--mesh-alpha` are removed; the code is recoverable from `251ea9b`. The scripts' energy, fastest-particle,
`--layers-to`, plane and jump records stay (they need no library option).

## 19. The fold's last round: conflicting rows, and the edge–edge row 1013 lost (predictions committed 2026-12-09, before any code)

This round was approved by the lead on 2026-12-09 as measurement only, and as the fold's last diagnosis before the
report. Both parts use the same trace as §17 and §18: the 3-layer scene, τ 4 mm, `pad: 'directional'`, to 2 s, on
`main` at `d725593` (deterministic, §16).

The first change fixes §18.1's correction in the classifier. The side test now reads each endpoint at k against k's
own plane, oriented to agree with k − 1's. With that fix, §17.1's 42 events should all be V1, from 8 vertices
(checked first).

**1. Conflicting rows.** For each V1 vertex v at its step k, take its row R: normal n, λ_R ≤ 0, and its push on v,
−λ_R. From every other row read after step k (mesh rows and the particle's rows against the sphere and the ground),
take each row's push on v and on R's corners along n:
- A row pushes its side A along +n by −λ and its side B by +λ.
- The weights are as in the primal: 1 on the vertex and b_i on corner i; 1 − s, s, 1 − t, t on an edge pair.

Two sums:
- `others on v`: the other rows' push on v along n. Negative means v is pushed into the face.
- `others on the face`: Σ b_i times the other rows' push on corner i along n. Positive means the face is pushed
  into v.

**Squeeze** = others on the face − others on v. Each row is recorded with its kind, n · n_R, λ and penalty.

- **P1 conflicting rows:** a squeeze of at least half of R's push (−λ_R) for **6 or more of the 8 vertices**.
- **P2 no conflict:** a squeeze under a tenth of R's push for 6 or more. Then what holds the vertex in the plane is
  not a contact row (stretch, bending, the step's inertia), which these rows cannot show.
- **Otherwise mixed:** recorded per vertex.

Predicted: **P1**. The fold presses three sheets on a sphere, so a vertex in the middle sheet has a face above and a
face below.

**2. The edge–edge row 1013 lost** (step 479: the row 1013–1043 against 979–980, λ −26.6 at k − 1, absent at k).
The candidate test and meshEdgeContact are replayed on the CPU from the positions and velocities at the end of
k − 1 (what step k's detection read), with the pool's dropped count over step k. The first signature that matches:
- **D1 detection, an end closest:** s or t not in (0, 1). considerEdges skips the pair; a vertex–triangle row is
  meant to hold it.
- **D2 detection, the pad:** interior, but the distance minus the pair's thickness is past the pad (the larger of
  the relative and the own-travel pad).
- **D3 the row filter:** listed, but gap > 0, not closing, and past the own-travel pad.
- **D4 the cap:** listed and kept by the filter, but the pool dropped candidates in step k.
- **Key:** if none of D1 to D4 match, any row at k over the same four particles under another key. (The contact list
  at k has none with those four, §18.1, so this is a check, not an expected cause.)

Predicted: **D1**. 1013 slid along 979–980 until the closest point reached an end, and the vertex–triangle row
against (979, 980, 1010) that was meant to take over held λ 0 instead.

A fix is proposed only if one cause clearly explains most events (the lead), and nothing is built before the lead
replies.

### 19.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-fold-last` from `main` at `d725593`; the trace at this branch's records commit. Runs were
under the GPU quiet lock. The run repeats §17.1's tally event for event: 46 events, 3 with no row held. With the side
test against each step's own plane, the vertex-through-face events are **all V1: 42 events, 8 vertices**, as §18.1
said.

**1. Conflicting rows: P1 holds, but not by the mechanism I predicted.** Squeeze is against R's push, which is
−λ_R in N:

| Vertex (step) | Events | Squeeze / R's push | Of it, the vertex's own edge–edge rows against R's face's edges | The rest |
|---|---|---|---|---|
| 2449 (158) | 4 | 0.98 | 0.98 | 0.00 |
| 1079 (185) | 6 | 0.95 | 1.01 | −0.06 |
| 1803 (196) | 6 | 0.96 | 1.01 | −0.05 |
| 590 (204) | 6 | 0.91 | 0.89 | 0.02 |
| 18 (215) | 4 | 0.43 | 0.38 | 0.05 |
| 370 (248) | 6 | 0.28 | 2.19 | −1.90 (another vertex–triangle row, against the squeeze) |
| 911 (273) | 6 | 0.86 | 0.87 | −0.01 |
| 1301 (333) | 4 | 1.58 | 1.53 | 0.05 |

Six of eight vertices are at a squeeze of 0.5 or more, so P1 holds as written. P2 (under 0.1 for six or more) does
not.

But the prediction's mechanism, a face above and a face below in the stack, **missed**. In every vertex, the rows
that press it into the face are **the edge–edge rows between its own fan edges and the edges of the face R holds**:
- Measured against R's push, they press with 0.38 to 2.19 times it; at seven of the eight, 0.87 to 2.19.
- Rows of other faces, the sphere and the ground add almost nothing. The one exception, at 370, is another
  vertex–triangle row, which works against the squeeze.

The two kinds of row disagree about which side the vertex is on:
- **R keeps its side** (§15). The vertex came from that side.
- **The edge–edge rows take the side the geometry gives them.** At k − 1 the vertex is already 0.0006 to 0.048 mm
  past the face (§17.1), so its fan edges pass under the face's edges, and the rows push them further under.

With R pushing out and the edge–edge rows pushing in at about the same force, the vertex stays in the plane, and the
next small move takes it through. That is §17.1's "penalty that hardly ramps" too: the net row error is small
because the rows cancel, not because the vertex is where R wants it.

**2. The edge–edge row 1013 lost: D1, as predicted.**
- At k − 2 the pair 1013–1043 against 979–980 had t = 2e-8, inside (0, 1), so its row was made at k − 1.
- At k − 1, t = 0: the closest point is 979, an end. considerEdges skips the pair, and no row is made at k.
- The pad was not the reason: the pair was 0.30 mm apart, 3.7 mm inside τ. The filter did not act, the pool
  dropped nothing in step k, and no row over those four particles exists under another key.
- The vertex–triangle row meant to take over, 1013 against (979, 980, 1010), was there at k, but with λ 0. The load
  the edge–edge row carried (λ −26.6) was let go in one step, and 1013 moved 9.03 mm.
- Why that row held nothing is not measured; this was the last round. This is 3 of the 46 events.

**Proposal (for the lead; nothing built):** one cause explains most events, 38 of the 42 V1 events (the 7 vertices
at 0.85 or more). The proposal is an opt-in that makes an edge–edge row **defer to a vertex–triangle row**: no
edge–edge row between an edge of vertex v and an edge of triangle T while v holds an interior vertex–triangle row
against T. The vertex–triangle row already holds that contact.

Measured against the same fixed metrics as §15: crossings at 2 s (G3, 30 or fewer), the 10K cloth's cost, the twist,
and determinism. The alternative is to turn such an edge–edge row's side to R's, which keeps the row but needs the
same lookup. Neither addresses the D1 handoff in part 2.

## 20. Edge–edge rows that defer to, or align with, a vertex–triangle row (design and predictions committed 2026-12-09, before any code)

The lead approved §19.1's proposal (2026-12-09) as an opt-in with byte-identical defaults, run as a bake-off of two
forms:
- **`'defer'`**: no edge–edge row between an edge of v and an edge of T while v holds an interior vertex–triangle row
  against T.
- **`'align'`**: keep that row, but turn its side to the vertex–triangle row's: the side that pushes v along that
  row's normal.

The 1013 handoff (§19.1 part 2) is out of scope. **Open question:** why the vertex–triangle row that should take over
an edge–edge row at an end holds λ 0.

**The lookup.** "v holds an interior vertex–triangle row against T" is read from last step's rows, the ones a step
starts from: `findMesh(v, t₀, MESH_BIT | T, t₂)` in the warm-start hash table, with the row's weights all above 0.
The table is filled (`hashInsert`) before the mesh passes run. The triangles T are the (up to two) beside the other
edge.

Three places were considered for the lookup:
- **L1 (chosen): in the candidate test, considerEdges.** That pass binds the mesh buffer and four storage buffers.
  The opt-in adds last step's contacts, last step's manifolds and the hash table: **7 storage buffers**, within 8.
  - The bind groups follow the contact parity, as meshContacts' do.
  - The edge→triangles adjacency is a static region of the mesh buffer, two triangle indices an edge (`0xffffffff`
    for none), appended after the hash region and named by a header word. The triangle records already in the buffer
    give t₀ and t₂.
  - considerEdges knows both edges' indices. For each pair past the pad test, it probes up to 8 times: two vertices
    against two triangles, on each side.
  - `'defer'`: the pair is not listed.
  - `'align'`: the pair is listed with a forced side in two spare bits of its candidate word (bit 27 the side, bit
    28 "forced"), which meshEdgeContact takes over its kept or geometric side.
  - The side: `sign(cn · n_vt)` when v is on the first edge, its negation when on the second, where cn is the pair's
    cross normal and n_vt the vertex–triangle row's normal (last step's manifold normal).
  - A header counter counts the pairs it changed.
- **L2: in meshContacts**, where findMesh already is. It binds 8 storage buffers and not the mesh buffer, so the
  adjacency would make 9. Refused.
- **L3: geometry only** (v's closest point on T interior and within τ, no rows). It needs no new binding, but it
  cannot give `'align'` the vertex–triangle row's *kept* side; it would give the geometry's, the one that is wrong in
  §19.1. Refused, so both forms share one lookup.

Defaults: `setMeshContact({ edgeRows })` and `GpuSolver3D.meshEdgeRows`, `'independent'` by default. That compiles,
binds, writes and dispatches exactly what `main` does (asserted: module text, layout and the mesh buffer's words).

**The bake-off:** `pad: 'directional'` (the opt-in under which §17 to §19 measured), edges `'hash'`. Baselines are the
same session's `'independent'`.

| # | Prediction | If it misses |
|---|---|---|
| H1 | `'independent'` is the default's text, layout and buffer (asserted); the gate unchanged | A bug in the gating |
| H2 | **Crossings at 2 s on the 3-layer scene: 30 or fewer** (§15's G3; from 49). `'defer'` 5 to 25, `'align'` 10 to 30 | Over 30: recorded, no tuning |
| H3 | V1 events to 2 s (the diagnose trace; 42 events, 8 vertices): `'defer'` 2 vertices or fewer, `'align'` 4 or fewer | The edge–edge rows were not what held the vertex |
| H4 | GPU ms a step: 10K hanging cloth within +0.5 ms of `'independent'` (`'directional'`) for both; 3-layer within +10%; none dropped | — |
| H5 | Twist (`examples/nedo-twist-scene.ts`, τ 4 mm): crossings at 12 s and 18 s within or below the default's spread (34 or fewer at 12 s, 121 or fewer at 18 s, §15 G6); finite | Over: the rows were holding the twist |
| H6 | Determinism: the 3-layer scene twice to 0.5 s bitwise equal (the diagnose repeat part), and the fold trace twice to 2 s event for event, for both forms | The lookup reads something order-dependent |

**Fixed before any run:**
- Of the forms that hold H2, H5 and H6, the one with fewer crossings at 2 s is chosen.
- Within 10% of each other, the cheaper on H4 is chosen.
- If neither form holds H2, the miss is recorded and the change stops at a draft PR, untuned.

### 20.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-ee-defer`, the opt-in at `ea0a3fb` (predictions `3ef2f0d`). Headless Dawn on the M4 Max only
(Apple · metal-3); nothing here is a claim for the M1 or the GTX 1080. All runs under the GPU quiet lock, but ioreg
showed the GPU 58 to 96% busy from other work throughout, so times carry that load. `pad: 'directional'`, edges
`'hash'`; each form's arm ran in one session after an `'independent'` arm.
- `scripts/self-contact-measure.ts --parts cost` (10K hanging cloth),
- `--parts layers,twist --layers-to 4` (3-layer scene, twist scene),
- `scripts/self-contact-diagnose.ts --parts repeat` (three times a form) and `--parts fold --fold-to 2` (twice a form).

| # | `'independent'` | `'defer'` | `'align'` | Verdict |
|---|---|---|---|---|
| H1 | text, layout and buffer asserted equal to `main`'s (CPU test); gate | — | — | held |
| H2 | crossings 1 s 38, **2 s 49**, 4 s 64 | 63, **65**, 167 | 77, **83**, 106 | **missed by both**: both worse than 49 |
| H3 | V1: 42 events, 9 held vertices (this count) | 19 events, 5 vertices | 38 and 48 events, 8 and 12 vertices | missed: `'defer'` ≤ 2, `'align'` ≤ 4 |
| H4 | 10K 9.542 ms (control 9.568); 3-layer 16.33 ms | 9.267; 14.37 (−12%) | 9.817 (+0.28); 17.11 (+4.7%) | held for both; none dropped |
| H5 | twist 36 at 12 s, 78 at 18 s | 453, 856 | 24, 174 | missed by both (`'align'` at 18 s); the default itself was 36 > 34 at 12 s here |
| H6 | repeat: 0 of 3 equal; fold ×2 identical (46 events) | repeat 3 of 3 equal (`22e3e09a…`); fold ×2 identical (107 events) | repeat 0 of 3; fold ×2 **differ** (103, 140 events) | `'defer'` held; `'align'` missed |

Other layers numbers, `'independent'` / `'defer'` / `'align'`:
- first crossing 0.533 / 0.283 / 0.35 s;
- rows at 2 s, vertex–triangle and edge–edge: 884 and 1,469 / 1,238 and 364 / 861 and 1,550;
- mean kinetic energy 1.5 to 2 s: 1.80e-4 / 1.96e-4 / 1.26e-3;
- fastest particle 1 to 2 s: 1.42 / 1.21 / 2.87 m/s;
- none dropped;
- pairs changed (`edgeHeld`, summed to 4 s): `'defer'` 2.68 M, `'align'` 2.22 M.

**Choice rule:** no form holds H2, so none is chosen. Per §20's rule the miss is recorded and nothing was tuned.

What it means:
- **`'defer'` drops real edge–edge contacts.** The lookup's "v holds an interior row against T" is true far more
  often than in the V1 events: 2.68 M pairs deferred, and the edge–edge rows at 2 s fall from 1,469 to 364. Its fold
  trace has 74 events "no row, within pad (not closing at detection)": edges crossing where the deferred row would
  have been. The vertex–triangle row on the edge's endpoint does not hold the edge's interior. The twist, which an
  edge–edge sliding motion drives, explodes (453 at 12 s). V1 events fall (42 to 19), as the squeeze reading said,
  but the losses elsewhere are larger.
- **`'align'` keeps the rows but adds crossings.** The fold trace's "F5 row right, crossed anyway" (34 and 47
  events) is new: the forced side is the vertex–triangle row's, and the edge pair crosses on the other. Energy is
  7× higher, and runs differ even with reads every step: the forced side depends on which of last step's rows the
  table holds, and that depends on order.
- **The squeeze is real but not separable this way.** Both forms change V1 (19 and 38 to 48 events), so the rows are
  coupled as §19.1 read. Removing or turning the edge–edge rows per pair costs more than it saves. A form that only
  touches the rows that squeeze (the vertex's own fan edges against the same face's edges) was not built: that would
  be tuning past the miss.

**Not caused by this change: `'directional'` repeats are not bitwise on `main` either.** The 150-step no-read
repeat (`--parts repeat`) differed every time under `'directional'`:
- `'independent'` here 3 of 3, by 0.98 to 3.83 mm;
- `main` at `6c185cc` 2 of 2, by 1.74 and 12.9 mm.

Under `'relative'` (the default, which §16.1 measured), 4 of 5 runs gave §16.1's `1285c236…` on both halves:
- this branch: 2 of 2 equal in one session; 1 of 1 differing earlier (0.44 mm, `f038a7a3…` against `1285c236…`);
- `main`: 2 of 2 equal.

The fold trace, which reads back every step, repeated event for event for `'independent'`. §16.1's "bitwise" is
therefore a 'relative' result that holds most but not all of the time. **Open question**, not measured: what
order dependence `'directional'` adds, and why reads every step hide it (adaptive storage growing at a different step
is one reading). `'defer'`'s 3 of 3 suggests it lives in edge–edge rows that coexist with a vertex–triangle row.

**Open question (unchanged, out of scope):** the 1013 handoff, why the vertex–triangle row that should take over an
edge–edge row at an end holds λ 0.
## 21. Why runs with no reads mid-run do not repeat (hypotheses committed 2026-12-09, before measuring)

(§20, the edge-row bake-off, is on #444's branch; this section is numbered past it.) §20.1 found that
`scripts/self-contact-diagnose.ts --parts repeat` (the 3-layer scene, 150 steps with no read until the end, twice)
does not repeat:
- with `pad: 'directional'`, it differed in 5 of 5 runs (0.98 to 12.9 mm), on `main` at `6c185cc` and on that branch;
- with `'relative'` (the default, which §16.1 found bitwise), it differed in 1 of 5.

The fold trace, which reads back every step, gave the same events twice. That compares events, not positions bit for
bit, so it is weaker evidence than it looked.

**What the loop rules out, by reading:**
- The repeat steps 150 times synchronously. World.step issues a counters readback every 10 steps (`ADAPT_EVERY`),
  and `adapt` runs when it resolves, but a synchronous loop never yields, so none resolves before the final `await`.
  Both runs therefore issue the same commands: no growth, colour-cap or guard decision depends on timing.
- WebGPU orders a queue's writes, copies and dispatches, and zero-initialises buffers. A buffer read before it is
  written in a step reads last step's (or zero) data the same way every run.

So the cause has to be on the GPU, inside a dispatch. The candidates (the lead's three, restated for this
constraint), each with the signature that would identify it:

| # | Hypothesis | Signature |
|---|---|---|
| R1 | **A race inside a dispatch**: an invocation reads a word that another invocation of the same dispatch writes, or several invocations write one word without an atomic | At the first step the runs differ, one buffer differs whose writing pass had equal inputs in both runs. Its values are not a reordering of the other run's. A sync after every step does not remove it, though load may change how often |
| R2 | **Atomic slot order reaching a result**: a slot an atomic hands out (the candidate pool, manifolds, contacts, the warm-start table) decides a result. Examples: ties in a sort, a capped pool that drops by order, two rows with one key where the table finds whichever went in first | At the first differing step, a buffer holds the same records in another order (the same multiset). The first *value* that differs is downstream: a λ or penalty warm-started from a different row, or a different row set |
| R3 | **A counter or pool not reset each step** (the lead's): it carries over, and with R2 decides which records fit | A header counter or pool cursor grows across steps in both runs. It differs only through R2's order |
| R4 | **The pad's velocity source races** (the lead's): `bodies[].vel` read by a mesh pass while another pass writes it | Differences start in the mesh candidates or rows, not in bodies, and need `'directional'` (which reads velocities in more places). By reading, the mesh passes only read `vel`, in dispatches after the solve that writes it. Unlikely |
| R5 | **A read before a write across steps** (the lead's): stale or uninitialised data | Ruled out by reading as a cause of difference (see above), unless the loop is not what both runs submit: then a per-step sync removes it, and the command streams differ |

**The measurements (short runs, under the lock; Steven is using the GPU for demos today):**
- E1 (which rows): the repeat on `'none'`, `'off'` (vertex–triangle only) and `'hash'`, each pad, twice. If `'none'`
  and `'off'` repeat and `'hash'` does not, edge–edge rows are in the path.
- E2 (does sync matter): the repeat with `await device.queue.onSubmittedWorkDone()` after every step, comparing
  positions bit for bit; the same for the fold trace's run. R5 predicts this repeats; R1 and R2 do not.
- E3 (where it starts): run k steps with no reads, twice, for k doubling then bisected, to the first step whose
  positions differ. At that k and k − 1, read every buffer a step writes (bodies, pairs, manifolds, contacts, both
  parities, the warm-start table, the mesh buffer, the adjacency) and diff:
  - the first that differs, and
  - whether it is a reordering (R2/R3) or new values (R1).

**Fixed before measuring:** a fix ships only if it is small, keeps the defaults' text byte-identical where the cause
is not in them (or, where it is, changes only the order-dependent choice, with the pins unchanged), and the repeat
then gives equal hashes in 5 of 5 runs on each pad. Otherwise the record stops at a draft PR with a proposal.

### 21.1 Results (2026-12-09, headless Dawn on the M4 Max only)

Source: branch `ste-3691-repeat` from `main` at `4a31d5a`, the hypotheses committed first (`758a669`). Headless Dawn
on the M4 Max only (Apple · metal-3, macOS 26.6.2); nothing here is a claim for the M1 or the GTX 1080.

How it was measured. `scripts/self-contact-repeat.ts` (new, measurement only) runs the 3-layer scene, as the
diagnose repeat does, 2 to 5 times for each setting and compares the positions bit for bit. After every step it copies
the step's clash count and colours in use into a buffer; these are queue-ordered copies, so the loop still never
yields. It can also read every GPU buffer the solver holds and diff them, and set the World's `clashFallback`, the
solver's colour cap and its rounds. Each run took about 5 s, all under the lock.

**The cause: colour clashes, solved by the default `clashFallback: 'parallel'`.** That fallback is documented as not
repeatable (STE-3768, docs/API.md "Clashing-colour fallback"). With edge–edge rows, this scene's colouring needs
more colours than the cap. The leftover pending body is then solved in the same pass as a neighbour, and the result
depends on which workgroup wins.

| | Measured | Reading |
|---|---|---|
| E1 | `'none'` and `'off'` (vertex–triangle only) equal 3 of 3 on both pads; `'hash'` differs: `'directional'` 3 of 3 (to 14 mm), `'relative'` 1 of 3 | edge–edge rows are in the path |
| E2 | A sync after every step (`onSubmittedWorkDone`, or `world.read()`) still differs, 1 of 3 each | R5 refuted; the fold trace (reads every step) repeated its events but not its positions |
| E3 | Positions equal through step 64 and differing by 6 µm at step 100. No overflow, no held step, nothing dropped, the same counts in every run. Pairs, manifolds, contacts and the adjacency hold different words from step 64. Those buffers hold slot indices, so word-level diffs cannot separate a reordering from new values | R3 refuted (no counter or pool runs out); R2 alone does not explain a difference that starts at round-off |
| E4 | `clashFallback: 'serial'`: equal 5 of 5 on both pads | the difference is in a clashing colour |
| E5 | The per-step trace, no reads: the cap is 16 (the cloth's bending raised it from 8) and the rounds 32. From step 38, **88 of 150 steps leave one pending body**, with 16 colours in use. Vertex–triangle only: the same 16 colours, 0 clashes | edge–edge rows (four particles a row) need more colours than the cap; a loop that never yields never lets `adapt` grow it |
| E6 | Cap 24: 0 clash steps, equal 5 of 5 on both pads (19 colours used with `'directional'`, 17 with `'relative'`) | R1 confirmed, in this form |
| E6′ | Reads every step (`adapt` runs): after quiet readbacks `adapt` had shrunk the cap to 13 by step 38. The contact then left 84 to 97 pending bodies on steps 38 to 40, until the next readback grew it. Runs differ 1 of 3 | an app that yields every frame also clashes, at every contact onset after a quiet spell |

Verdicts:
- **R1 confirmed:** a race inside a dispatch. It is the clashing colour's documented one, not a bug in the mesh
  passes.
- **R2 not the cause:** with no clash, the slot order the atomics give reaches no result (E4, E6).
- **R3 refuted:** nothing ran out (E3).
- **R4 refuted:** with no clash, `'directional'` repeats (E6).
- **R5 refuted:** a sync does not help (E2).

What it means:
- **§16.1's "bitwise" was a 'parallel' race that usually resolves the same way.** One pending body a step often
  wins the same way: `'relative'` gave `1285c236…` in 4 of 5 runs. `'serial'` and cap 24 each give a different
  hash, every time.
- Whether §16's four-word sort key was also needed is not measured here: the build before it was not rerun with
  `'serial'`.
- **What #438 claimed for the shipped opt-in ("edge–edge runs repeat bit for bit") holds only when the colouring
  leaves no clash.** Repeatable runs need `clashFallback: 'serial'`, or a colour cap that the rows never fill.
- The default library is as documented. `'parallel'` was chosen knowing clashing colours do not repeat; this
  scene is one where they occur.

**No library fix is in this change.** Both fixes found change which colours the default compiles or dispatches, so
neither keeps the defaults byte-identical:
- raising the colour floor when mesh contact is on;
- making adapt's shrink keep room for contact onsets.

Proposals (none built):
- **P1 (docs only, in this change):** qualify the claim in docs/API.md's mesh contact entry and in FINDINGS. Tests
  and scripts that need repeatable mesh-contact runs pass `clashFallback: 'serial'`.
- **P2 (opt-in, then a default flip):** `setMeshContact` raises the colour cap and its floor (as `appendBends` raises
  the cap for its elements' degree). The value would come from the rows' four particles: here, 24 left 5 spare.
  To measure: cost (each colour under the cap is a dispatch an iteration) and clash steps on the 3-layer scene, the
  10K cloth and the twist, with adapt running.
- **P3 (library-wide, larger):** adapt keeps a floor of the colours used at the last clash for longer, or reads back
  sooner after one (FINDINGS 2026-12-06 noted the 10-step cadence).

## Small clashing mesh buckets

**2027-01-02 · STE-4435.** Follow-up to §21.1. Two slightly wrinkled 7 × 7 sheets fall onto
a fixed sphere at 60 Hz. A triangle contact links four particles. When the colouring runs out
of colours, two neighbours can land in the same colour in different workgroups. Previously
the default parallel particle solve let those groups read and update each other's positions
in either order. Sorting the contact rows does not order those writes.

The [shader variant](../src/avbd3d/gpu/wgsl-clash-parallel.ts) now checks the clash bit and
the particle count of that colour when [the mesh-contact module](../src/avbd3d/gpu/solve-stage.ts)
is active. For at most 256 particles, only workgroup zero processes the clashing bucket.
It reuses the serial fallback's storage barriers within and between chunks (at most 32).
Both direct and indirect launches keep their dispatch sizes. This leaves the colour cap,
adaptation schedule and non-clashing path alone. The count includes any non-cloth particles
in the same particle bucket. Larger buckets and particle shaders without mesh contact keep
the parallel fallback. Use `clashFallback: 'serial'` when those colours must be ordered.

### Reproduce the two-sheet run

```sh
node --experimental-transform-types --no-warnings scripts/self-contact-repeat.ts \
  --units --configs hash --sync frames --steps 120 --runs 100
```

The diagnostic shares [the units fixture](../scripts/units-sheet.ts). It copies the poses
in GPU queue order and maps the trace after the run. The normal reads at steps 10 and 60
and every 16 steps still drive adaptation. Each run compares all 35,280 position components
(98 particles × 3 × 120 steps) against the first run, with a check that the last pose agrees
with the public particle arrays. The first difference is counted from step 1.

Apple M4 Max, macOS 26.6.2, Dawn (webgpu 0.6.1) Metal, Node 25.2.1. Same diagnostic on
the solver at `42a36bcf` and with the ordering change at `17451997`.

| Solver | Runs | Distinct trajectories | First difference | Largest coordinate difference from run 1 |
| --- | ---: | ---: | ---: | ---: |
| Previous default | 24 | 8 | step 27 | 6.352156 mm |
| Bounded ordering | 100 | 1 | none | 0 |

The lower sheet's first corner ended 8.535 mm apart in runs 1 and 3 of the old solver
(Euclidean distance across all three axes). The new batch had identical counters as well.
There were clashes on steps 25–48, including nine on step 26 with eight colours in use.
There were no held steps, overflows, dropped mesh rows or device errors. The fix orders
the work even when the colouring still clashes. In an independent final-pose comparison,
12 runs with the new default matched eight runs with the serial fallback.

[The GPU test](../tests-gpu/units.gpu.test.ts) now requires the same result at all three
checkpoints (10, 60, 120) in all three unit systems (1/16, 1, 16) on the first attempt.
A second test holds the colour cap at eight through step 26, checks that clashes actually
occur and compares both launch paths to the serial solve, including extra direct workgroups.
These measurements cover replay on one adapter in this scene. They do not establish bitwise
agreement across devices or for the larger three-layer scene of §21.
