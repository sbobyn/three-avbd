# Volumetric soft bodies (D5) on the particle path: tetrahedra, contact, a scale demo, a first slice — design note, 2026-12-04

**Status: draft for the lead's review.** No library, shader, solver, test or fixture is changed by this note.

**Corrected 2026-12-04 (STE-3658, slice 1)** against both papers, read in full: the energy's form and equation numbers, the Lamé reparameterisation, `g_i`, and the degenerate states (§1.2, §1.3, §5, §6). Sources: Smith, de Goes and Kim 2018, through the Wayback Machine's copy of Pixar's PDF (`web.archive.org/web/2023id_/https://graphics.pixar.com/library/StableElasticity/paper.pdf`); Chen et al., "Vertex Block Descent", arXiv 2403.06321. Neither paper is in the repository.

**Sources**
- Code inspected at `main` `70b4083`; every `file:line` below is at that commit.
- Designs it builds on:
  - [DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md) ("DEFORMABLES"), approved 2026-12-03. Its phase table lists D5 as "Neo-Hookean tets, per-vertex material; joint-table type with four endpoints" (§3.5).
  - [CLOTH_DESIGN](CLOTH_DESIGN.md) ("CLOTH").
- The owner's paper notes:
  - "VBD - Vertex Block Descent (2024)";
  - "AVBD - Augmented Vertex Block Descent (2025)".

**Not checked**
- Neither paper was reread for this note. (2026-12-04: both now are; see the correction above.)
- Where a statement comes from memory rather than from the notes or the code, it says so.
- Nothing was run and no timing is claimed.

**Naming.** The gallery's existing "Soft Body" pages (`joints-3d`, `joints-2d`) are grids of rigid boxes and joints, not continua (their catalog limits say so). This note means tetrahedral soft bodies on particles.

## Conclusion first

- **Element: the linear tetrahedron with a Stable Neo-Hookean energy**, as an energy element in the joint table. The type would be `T_TET = 8`: one 160-byte record a tet, four particle endpoints, no λ and no ramp (§1).
  - Its per-vertex 3×3 Hessian is positive semi-definite by construction, with no eigen-projection (§1.3). This is the main reason to pick it over the alternatives.
- **Storage, colouring and topology are the ones cloth already uses.**
  - Particles: one particle set per soft body, in the reserved particle region (`solver.ts:1561`).
  - Four endpoints a record: the bending variant's four-endpoint topology (`wgsl-bending.ts:8-13`, `solver.ts:1573`).
  - Vertex colouring: the existing Jones-Plassmann colouring, up to `MAX_COLORS` 64 (`core/gpu-layout.ts:11`).
  - The particle primal gathers tets as it gathers bending elements (`wgsl-particles.ts:124-135`).
  - No binding, no record stride and no dispatch is added. Defaults stay byte-identical: the tet code is a variant compiled only when a tet exists.
- **Contact.**
  - *Against rigid bodies:* the surface particles collide as spheres (today's D1-5 path). Interior particles are filtered out of the broadphase with the existing per-slot filters (`solver.ts:3509`, `wgsl-collision.ts:254-256`).
  - *Between soft bodies:* a new opt-in per-set mode where a set's particles meet other sets' particles but not its own. This needs no exclusion list.
  - *Within one body (self-contact):* the existing `selfCollision` would need every rest-adjacent surface pair excluded, so it waits for a measured need (§3).
- **First scale demo:** about 1,000 jelly cubes, each a 4 × 4 × 4 lattice (64 particles, 135 tets), poured into a bowl of rigid shapes. That is about 64,000 particles and 135,000 tets, the cloth pile's particle count at 64 sheets (§4). It goes to 2,000+ once measured.
- **Smallest first slice:** the tet element in the 3D CPU reference, with derivative and patch tests and a single-cube scene. Nothing on the GPU (§5).

## 0. What exists that a soft body can use

| Need | What is on main | Where |
|---|---|---|
| 3-DOF blocks | Particles: `Body` records with `SHAPE_PARTICLE`, in a 256-aligned region at the top of the body capacity | `solver.ts:1561`; DEFORMABLES §2 |
| A body's particles as one run | `World.addParticles` → `ParticleSet` (one contiguous run, one radius a set) | `world.ts:3246-3273`; `particles.ts:18` |
| Elements on four particles | `T_BEND` (four endpoints: `info` y, z plus `J_BEND_ENDS` in `restStart`); topology variant counting, filling and colouring every endpoint; adjacency sized for four entries a joint slot | `layout.ts:300-323`; `wgsl-bending.ts:8-13`; `solver.ts:1573`; `buffer-descriptor.ts:267` |
| A 3×3 local solve | `primalParticles` per colour, after the rigid primal: inertia, then every adjacency entry, then the 3×3 solve with the relative pivot floor | `wgsl-particles.ts:124-160` |
| Energy elements with no λ | `T_AERO` (an external force with no λ and no penalty); `T_BEND`'s ramp to its stiffness (Eq. 16) | `layout.ts:325-340` |
| Damping | Stiffness-proportional Rayleigh damping as a particle-primal variant, stateless | `wgsl-damping.ts:1-16` |
| Iterations for particles alone | `particleIterations` | `world.ts:262-270` |
| Particle against rigid contact | A particle is a sphere in the narrowphase; contacts are two-way | `wgsl-particles.ts:104`; DEFORMABLES §5 |
| Particle against particle contact | Only between self-colliding ranges (STE-3737's public `setSelfCollision`); pairs kept apart by the no-collide list | `wgsl-collision.ts:250-251`; `wgsl-self-collision.ts:9-13`; `no-collide.ts` |
| Fast particle pairs | `particleCcd: 'particles'` (pads for particle pairs only) | `wgsl-particle-ccd.ts` |
| Per-slot collision filters | `(groups, collidesWith)` per body slot, tested in the broadphase. The World already writes `(0, 0)` for dead slots | `solver.ts:3509`; `wgsl-collision.ts:254-256`; `world.ts:2167` |

What does not exist:
- a tetrahedral element;
- a way to build particles and tets from a volume mesh;
- a set-to-set collision mode that skips a set's own pairs;
- any tet mesh asset or tetrahedraliser.

## 1. Element

### 1.1 Options

Flop counts are my estimates from the formulas, per tet entry (one tet's contribution to one vertex), **not measured**.

| | A. Mass-spring tet mesh | **B. Stable Neo-Hookean tet (recommended)** | C. Co-rotated linear (ARAP + volume) | D. Neo-Hookean deviatoric + hard volume row |
|---|---|---|---|---|
| What | `T_DISTANCE` on every tet edge, plus an optional volume row | `ψ = V₀[μ/2 (I_C − 3) + λ/2 (J − α)²]`, `α = 1 + μ/λ`, `F = D_s D_m⁻¹` | `ψ = V₀[μ‖F − R‖² + λ/2 (J − 1)²]`, `R` from a 3×3 polar decomposition | B's `μ` term as energy, plus a hard AVBD row `C = J − 1` with λ |
| Code | None new (edges); volume row new | One element type, one helper | One element type plus an iterative polar decomposition | B plus a dual update and warm start for the row |
| Material | Not controllable: anisotropic with the mesh, no Poisson ratio | Young's modulus and Poisson ratio map to μ, λ; stable under inversion | Good for small strain, softens in large rotation | Exact incompressibility (flesh, muscle) |
| Per-vertex Hessian | Distance rows (PSD with the lumped geometric term) | PSD by construction (§1.3) | Needs care (the rotation derivative is usually dropped) | B's plus `k ∇J ∇Jᵀ` (PSD) |
| Entry cost (est.) | About 6–7 edges a vertex × ~60 flops (CLOTH §1.2) | ~150 flops | ~300+ with the polar decomposition | ~170 |
| Records | ~6 distance records a vertex (160 B each) | 1 a tet (~5–6 a vertex), 16 of 40 words used | 1 a tet | 1 a tet, more words (pen, λ, c0, k*) |

**Recommendation.** Use B for D5. Keep D as the opt-in for near-incompressible material (D6 painted flesh, D7 muscle), where a large `λ` in B is exactly the stiffness ratio VBD converges slowly on (owner's VBD note, "high stiffness ratios"). This is AVBD's case for hard rows (owner's AVBD note, limit 2).

A stays possible today with no new code (a mass-spring jelly through `addDistanceConstraints`). That makes it a useful **baseline** for the demo's cost and look, not the product.

### 1.2 The energy

- **Choice.** The simplified Stable Neo-Hookean form, without the log term, with `α = 1 + μ/λ` so the rest state has no stress.
  - Source: Smith, de Goes and Kim, "Stable Neo-Hookean Flesh Simulation", ACM TOG 2018. **From memory, unverified:** the equation numbers and whether the paper's preferred form keeps the `log(I_C + 1)` term.
  - **Checked 2026-12-04.** This form is the paper's Eqn. 11, which Eqn. 13 restates as `μ/2 (I_C − 3) − μ(J − 1) + λ/2 (J − 1)²` (the same up to a constant). The paper's *final* energy, Eqn. 14, does keep a term, `−μ/2 log(I_C + 1)`, as an origin barrier, and with it `α = 1 + μ/λ − μ/(4λ)`. We use Eqn. 11, as VBD does: its §5 uses "Neo-Hookean [Smith et al. 2018] materials (without the logarithmic term)".
  - DEFORMABLES §3.4 names Stable Neo-Hookean for the tet row. The owner's VBD note does not name the paper's tet energy.
- **Lamé parameters** from Young's modulus `E` and Poisson ratio `ν`: `μ = E / (2(1 + ν))`, `λ = Eν / ((1 + ν)(1 − 2ν))`. Clamp `ν` below 0.49 in option B (§1.1, D for more).
  - **Corrected 2026-12-04.** The energy's `μ, λ` are not the Lamé values. For Eqn. 11/13 to linearise to Hooke's law, the paper's §3.4 sets `μ = μ_Lamé` and `λ = λ_Lamé + μ_Lamé`. For Eqn. 14 it sets `μ = 4/3 μ_Lamé` and `λ = λ_Lamé + 5/6 μ_Lamé`. Slice 1's `snhParameters(E, ν)` applies the first, and a test checks that the stress near rest is Hooke's.
- **Per vertex `i` of a tet**, with `g_i` the `i`-th row of `D_m⁻ᵀ` (and `g_0 = −g_1 − g_2 − g_3`). **Corrected 2026-12-04:** `g_i` is row `i` of `D_m⁻¹` (column `i` of `D_m⁻ᵀ`, for `i` = 1..3), since `F = Σ_l (x_l − x_0) g_lᵀ`:
  - `P(F) = μF + λ(J − α) cof(F)`, with `cof(F) = ∂J/∂F` (the cofactor matrix);
  - force `f_i = −V₀ P(F) g_i`;
  - Hessian `H_ii = V₀ (μ |g_i|² I + λ d_i d_iᵀ)`, with `d_i = cof(F) g_i = ∂J/∂x_i`.

### 1.3 Why that Hessian is enough and is PSD

- **The term that drops out.** Moving one vertex `x_i` changes `F` by a rank-one term `δx g_iᵀ`. `det(F + u vᵀ) = det F + vᵀ adj(F) u` is affine in `u`, so `J` is **affine in `x_i`**. Its second derivative with respect to `x_i` is zero.
  - So the indefinite term of the full 9 × 9 Neo-Hookean Hessian, `λ(J − α) ∂²J/∂F²`, contributes nothing to a vertex's own 3 × 3 block.
  - `I_C = |F|²` is quadratic in `x_i`, with Hessian `2|g_i|² I`.
- **Result.** `H_ii` is exactly `V₀(μ|g_i|² I + λ d_i d_iᵀ)`. This is positive semi-definite for `μ, λ ≥ 0`, inverted or not, so it needs no eigen-projection and no skip of near-singular vertices.
  - This is my derivation, to be checked by the slice 1 finite-difference test (§5). **Checked 2026-12-04** (`tests/tet-reference.test.ts`): over 400 random tets, with 80 each random, inverted, flat, crushed to a line and crushed to a point, the gradient and `H_ii` match central differences to 1.2e-11 and 4.5e-12 (relative). Every block's smallest eigenvalue is above 0: its `μ|g_i|² I` part is strictly positive. No clamp or projection was applied.
  - With the log term kept, `H_ii` gains `−μ/(I_C + 1) |g_i|² I` plus a rank-one term, and loses this property. Another reason to drop it.
- **Degenerate states (added 2026-12-04, Smith et al. §3.3).** Eqn. 11 is stable when crushed to a plane and meta-stable when crushed to a line (the full Hessian is negative definite there; each vertex's own block is still positive definite). Crushed to a point (`F = 0`) it has zero force and a stable basin. The paper calls that basin "vanishingly small" for `ν ≥ 0.45`; it is why Eqn. 14 adds the log term. With `ν` below 0.45 (the first demo's 0.3, say), a tet crushed to a point stays crushed. In slice 1, inverted and flattened tets recover, but that case is not tested.
- **What VBD does** (owner's VBD note): it skips a vertex when `H` is nearly singular. The existing particle primal's relative pivot floor (`wgsl-particles.ts:141`) covers a vertex whose inertia and tets are all tiny.

### 1.4 The record

One `T_TET` record a tet in the joint table, following `T_BEND`'s layout (`layout.ts:300-323`):

| Word(s) | Field |
|---|---|
| `info` (T_TET, x0, x1, 0) | First two endpoints as any element's |
| `restStart.x, .y` | x2, x3 as floats of their slots, exact below 2²⁴ (as `J_BEND_ENDS`) |
| `restStart.z` | Rayleigh β (seconds; 0: none), as `J_BEND_DAMPING` |
| `rA.xyz`, `rB.xyz`, `qA.xyz` | `D_m⁻¹` (3 × 3, columns) |
| `rA.w` | `V₀` (rest volume) |
| `rB.w`, `qA.w` | μ, λ (already scaled by any painted value) |
| `penLin.w` | 1 when on (0: off, so `jointActive` and disable work as for other elements) |
| everything else | 0 |

That is 16 of 40 words.

**Painted softness** (DEFORMABLES §3.3, D6): a tet takes its vertices' painted values, for example their mean, when built. A repaint rewrites μ and λ in place, as `Cloth.repaint` rewrites stiffness.

### 1.5 Solve modules (byte-identical defaults)

The pattern is the bending variant's: named rewrites, each failing loudly if its anchor moved.
- **Particle primal.** Gains a `T_TET` branch in the gather (`wgsl-particles.ts:124-135`) that evaluates `F` once and stamps `f_i` and `H_ii` for the particle's own corner.
  - The corner is found by comparing `i` with the four ends.
  - Each tet is evaluated four times an iteration, once per corner, as in VBD (DEFORMABLES §3.4 "Scaling").
- **Solve module.** No warm start and no dual: the element has no penalty or λ. Warm start and dual skip it, as they skip `T_AERO`.
- **Topology.** The four-endpoint variant (`wgsl-bending.ts:8-13`) today keys on `T_BEND` (and `T_AERO`'s third end).
  - It would take `T_TET`'s ends through the same `restStart.x, .y` lanes.
  - The variant is chosen when the first tet is added, as bending's is (`solver.ts:1573`).
  - A World without tets compiles what it did.
- **Damping.** `wgsl-damping.ts` gains the tet's term: `(β/dt) · H_ii` on the Hessian and `(β/dt) · H_ii Δx_i` on the gradient. That is stiffness-proportional damping on the vertex's own block, the same lumping the variant uses for distance and bending.
  - **Correction (2026-12-05, STE-3658, the soft-body roadmap; lead accepted).** The own-block force above is wrong: `(β/dt) · H_ii Δx_i` resists each corner's own motion, so it damps a rigid translation, which Rayleigh damping must never do (the cloth API promises it). Nor is it what distance and bending do: a distance row's force is −β k (n·(v_a − v_b)) and bending's −β k c K_i Σ K_l v_l, both over all the element's ends.
  - The tet's force on corner `i` must be `−β Σ_l H_il v_l` (v_l = Δx_l / dt), zero for a translation because Σ_l H_il = 0. The Hessian still gains `(β/dt) · H_ii`.
  - The off-diagonal blocks `H_il` are not computed today. Proposed: the Gauss–Newton blocks `V₀(μ (g_i·g_l) I + λ d_i d_lᵀ)`, without the `(J − α)` curvature term: symmetric, and translation-invariant exactly.
  - **Withdrawn (2026-12-05, STE-3658; lead approved).** The Gauss–Newton blocks damp a rigidly spinning, unstretched cube: the dropped term is what cancels the μ term's response to rotation (at rest λ(J − α) = −μ), and the torque per tet is −2βμV₀ω. Built instead: strain-rate damping (§8, item 2), in the reference `TetElement` (`damping`).
  - The CPU reference (`TetElement`, "No damping yet") comes first: opt-in `damping` β with the oracle unchanged at 0, a finite-difference test of the force, and a one-tet oscillator whose added damping ratio matches backward Euler's prediction. Bounds are in the roadmap note (lead thread, 2026-12-05).
- **Precision.** Particles far from the origin already use the position-precision variant (the default with bending, `wgsl-damping.ts:13-16`). `F` built from edge vectors `x_l − x_0`, as `bendS` does (`wgsl-bending.ts:31-39`), keeps f32 from cancelling metre-scale positions.

## 2. Sharing buffers and colouring with cloth

- **Particles.** A soft body is one `ParticleSet`, a contiguous run in the same region as cloth. Cloth and soft bodies mix in one World with no separation.
- **Elements.** Tets are joint-table records beside cloth's distance, bending and aero records. `jointArity` is 4 once either bending or tets exist (`solver.ts:1573`).
- **Adjacency.** Each tet adds four adjacency entries. A tet mesh has about 5–6 times as many tets as vertices (DEFORMABLES §3.4), so an interior vertex is in about 20–24 tets. A cloth vertex with bending has about 18 entries (6 edges, about 12 hinges). `adjacency` is sized `2·bodies + 1 + 4·joints + 2·manifolds` (`buffer-descriptor.ts:267`).
- **Colouring.**
  - *What is known:* the existing Jones-Plassmann colouring colours a tet mesh's vertex graph with up to 64 colours (`MAX_COLORS`). VBD reports 8 vertex colours on a tetrahedral octopus, against 76 element colours (owner's VBD note, Fig. 8). JP on a GPU typically needs more colours than the greedy colouring VBD's figure implies; the number here is unmeasured.
  - *How colour count shows in cost:* cloth scenes have reached 12 colours (FINDINGS, "Cape crowd host cost") and 18 (FINDINGS, "Ragdolls on a cloth"). Each colour is a dispatch an iteration (rigid plus particle), so colour count is the first number slice 2 must report.
- **Iterations.** `particleIterations` lets soft bodies take more iterations than the rigid bodies beside them, or fewer.
- **Scene spec.**
  - A `tet` element type, with four particles, μ, λ, β and the rest shape, would be a new element in a later scene spec version, as `bending` was.
  - `describe` would write it once the GPU slices land.
  - Not in the first slices.

## 3. Contact

### 3.1 Against rigid bodies

- **Mechanism.** Surface particles collide as spheres of the set's radius (today's path; two-way, so a soft body pushes a rigid body back).
- **Interior particles.** Filter them out with `(groups, collidesWith) = (0, 0)` on their slots, which the broadphase tests (`wgsl-collision.ts:254-256`). The World already writes it for dead slots (`world.ts:2167`). This costs nothing in the narrowphase and removes interior pairs entirely.
  - Needs: the soft-body builder marks interior vertices (from the mesh: a vertex on no boundary face).
  - The filter is internal (`GpuSolver3D.setFilters`), so it needs no public API.
- **Radius.**
  - *The choice:* one radius a set (`particles.ts:18`). About half the mean surface edge, as cloth's `'auto'`.
  - *Its limit:* the gaps between surface spheres let thin rigid edges press into the body, exactly cloth's limit (CLOTH §4.2). Vertex–triangle contact is D8.
- **Fast impacts.** `particleCcd: true` pads particle–rigid pairs too. That is the scope that helped standing ragdolls but cost the tablecloth's props (FINDINGS, "The particle-pair scope"). Whether soft bodies want it is a measurement for slice 4.

### 3.2 Between soft bodies, and self-contact

**Today.** Particle–particle pairs exist only between self-colliding ranges (`wgsl-self-collision.ts`). Within one set, pairs closer than `2r` at rest must be on the no-collide list (`no-collide.ts`), today written from distance and bending records' two `info` ends, plus `excludeWhileHeld` (tied to a distance constraint, STE-3737's limit).

**The problem with self-collision on soft bodies.** Every surface edge's two particles are about `2r` apart at rest. So turning `selfCollision` on would need about 3 exclusions a surface vertex, tied to the tet records (a generalisation of `excludeWhileHeld`). At the demo's scale:
- about 1,000 bodies × 56 surface vertices × 3 = 170,000 entries, 2 MB of statics;
- each candidate pair then does a binary search of the list.

That is workable but not free, and it buys self-contact, which a jelly cube rarely needs.

**Options**

| | What | Exclusions | Cost |
|---|---|---|---|
| a. `selfCollision` as it is | Within and between sets | Every rest-adjacent surface pair (above) | List upload and search |
| **b. Between sets only (recommended first)** | A set's particles meet other such sets' particles, never their own | None | One range lookup a pair, which the self-collision variant already does (`selfColliding(i)`); a second compares the two ranges |
| c. Surface-triangle contact (D8) | Vertex–triangle and edge–edge contact | None | Four-endpoint manifolds (DEFORMABLES §3.5 D8); its own design |

**Recommendation.**
- Build b for the demo: an opt-in per-set value, for example `collision: 'others'`, beside today's `selfCollision`.
  - Its broadphase variant is the self-collision variant with one more comparison: whether the two particles are in different ranges.
  - Exact naming and the spec field go in slice 4's design.
- a stays available for bodies that fold onto themselves (long soft limbs), with exclusions from the tet records.
- c is D8.

## 4. The first scale demo

**"Jelly pour":** about 1,000 soft cubes (4 × 4 × 4 lattice, 10 cm, 64 particles and 135 tets each, `E` about 10⁴–10⁵ Pa, `ν` 0.3–0.45, painted per cube for variety) poured into a bowl of rigid boxes and a sphere.

| Item | Count / size |
|---|---|
| Particles | 64,000 (56,000 on surfaces collide; 8,000 interior filtered) |
| Tets | 135,000 (27 cells × 5 tets a cube) |
| Joint records | 135,000 × 160 B = 21.6 MB |
| Adjacency entries for tets | 540,000 |
| Particle–particle pairs at rest (between cubes) | Unmeasured. The 64-sheet cloth pile's 70,000 particles made about 111,000 pairs at 120 Hz (`scripts/cloth-pile.ts`, STE-3728's cost runs) |

**Reference point.** The 64-sheet cloth pile (69,696 particles, edge and cross-spring elements) takes about 8.5 ms a step on the M4 Max at 120 Hz and 10 iterations (`examples/cloth-pile.html` caption; FINDINGS "The cloth pile"). Tets cost more per entry (§1.1: ~150 against ~60 flops) and there are more entries a vertex, so the soft pour will cost more. **How much is unmeasured**, and nothing here is claimed for the M1 or GTX 1080.

**Scale.** 2,000 cubes (128,000 particles) after slice 4's measurement.

**Lattice mesher.** It needs no tetrahedraliser: a box of `n³` cells, 5 tets a cell in alternating orientation, gives conforming faces. A sphere-ish "squishy ball" can be a lattice clipped by a sphere (cells inside), with the surface vertices moved onto the sphere.
- Arbitrary meshes need a tet mesh as input (TetGen-style, made offline). The library would take `{ positions, tets }` and never tetrahedralise. A new dependency would need its own decision.

**Following the demo pattern.**
- A catalog entry, a scene module with a CPU test, a page test on headless Dawn, and a thumbnail.
- Bounds stated before the first run:
  - closest pair between cubes ≥ r;
  - no tet inverted at rest (`J > 0`);
  - pile height within a band;
  - finite;
  - overflow 0.

## 5. Slices

Smallest first; each is its own PR; defaults byte-identical throughout.

1. **CPU reference element (no GPU).** `src/avbd3d/ref/tet.ts`: `TetElement` with the §1.2 energy, force and `H_ii`, solved by the 3D reference's particle path.
   - Tests (`tests/tet-reference.test.ts`):
     - force and Hessian against central finite differences of ψ (including inverted tets, `J < 0`);
     - `H_ii` PSD on random `F`;
     - zero force at rest;
     - patch test: a uniformly stretched block has uniform stress;
     - a 4 × 4 × 4 cube settles on a ground plane, with its sag within a stated band of the small-strain estimate `ρgh²/(2E)`;
     - a crushed cube recovers (no inverted tet after 2 s).
   - No public API.
   - **As built (2026-12-04, STE-3658).** The tests are the lead's bounds (a)–(f), stated before the first run: finite differences and PSD; rest; return to rest volume after stretch and compression; inverted and flattened tets recovering; a 3 × 3 × 3-cell cube dropped on a frictionless plane (`ParticlePlane`, test-only) settling with bounded volume loss; momentum in free flight.
     - The patch test became a check that the stress near rest is Hooke's law. The drop logs its sag against `ρgh²/(2E)` but does not bound it.
     - The free-flight linear-momentum bound was missed: Gauss–Seidel not converging at 20 iterations. Recorded in docs/FINDINGS.md.
2. **GPU element.**
   - `T_TET`'s record, and the particle-primal, topology and damping variants (§1.5). A low-level `World.addTets(set, tets, { youngs, poisson, damping })`.
   - Single-step diffs against slice 1's reference on Dawn, and a metric envelope over 2 s.
   - Every default module byte-identical (fingerprint pins unchanged).
   - Colour count and step cost of one cube and of 1,000 cubes recorded (M4 Max only).
   - **As built (2026-12-04, STE-3658).** `T_TET` holds D_m⁻¹'s rows, V₀, μ, λ and an on flag; `World.addTets(set, tets, { youngs, poisson, rest? })` (a `rest` shape so a body can start deformed), `TetElements`, and `latticeTets`/`snhParameters` exported (decision 5).
     - No damping yet: the reference has none to validate against, so `damping` moves to a later slice.
     - Single steps match the reference to 3.6e-8 m; the World envelopes pass; every test repeats bit for bit.
     - Two bounds missed and recorded (docs/FINDINGS.md): a lone tet at rest drifts (each corner's force rounded on its own; forming P first would fix it, not done), and the drop's depth over all steps, which the real contact path's margin and the landing speed decide, not the element.
     - Colours 7–10 on lattice cubes (CPU greedy 5); the step cost of many cubes is in docs/FINDINGS.md.
3. **Builder.** `World.addSoftBody({ positions, tets } | lattice options)`: particles (masses from rest volume × density, a quarter per tet corner), tets, interior filter (§3.1), surface map for rendering, painted μ/λ.
   - A `SoftBodyMesh` renderer, or reuse `ClothMesh`'s surface path.
4. **Between-sets collision and the demo.** §3.2 b, then the jelly pour page with its stated bounds. Measure:
   - `particleCcd` off / `'particles'` / `true`;
   - iterations and `particleIterations`;
   - colour count.
5. **Later** (D6, D7): the hard-volume variant D; painted flesh on skeleton targets; muscle fibres.

## 6. Risks and what I could not determine

- **Convergence.** Large `λ` (ν near 0.5) is VBD's stiffness-ratio weakness. The first demo keeps ν ≤ 0.45; D is the planned answer, not yet designed in detail.
- **Colour count** of JP on tet meshes, and therefore dispatch count: unmeasured.
- **Record size.** 160 B a tet uses 16 of 40 words. DEFORMABLES Decision 5 defers a packed arena until a tet benchmark exists; slice 4 is that benchmark.
- **Particle–particle pair counts** between many small bodies, and the broadphase cost of the between-sets mode: unmeasured.
- **Not checked:**
  - the VBD paper's own tet energy and its Hessian handling (checked 2026-12-04: Eqn. 11 without the log term; no PSD projection, a vertex skipped when `|det H_i| ≤ ε`, §1.2–§1.3);
  - the Stable Neo-Hookean paper's exact form (§1.2) (checked 2026-12-04, §1.2);
  - whether the AVBD paper shows tet soft bodies (the owner's note says deformables are "only lightly shown", with mass-spring cloth).

## 7. Decisions for the lead

| # | Decision | Recommendation |
|---|---|---|
| 1 | Element | **Stable Neo-Hookean linear tet (B)**, no log term; the hard-volume variant (D) later for flesh |
| 2 | Storage | **Joint-table `T_TET` record** (16 of 40 words), four-endpoint topology as bending's |
| 3 | Between-body contact | **Between-sets-only mode first** (§3.2 b); self-contact (a) when a demo needs it |
| 4 | Interior particles | **Filtered out of the broadphase** with the existing per-slot filters |
| 5 | Mesh input | **Lattice mesher in the library; `{ positions, tets }` for anything else**; no tetrahedraliser dependency |
| 6 | First slice | **CPU reference element and its tests only** (§5.1) |
| 7 | Demo | **Jelly pour, about 1,000 cubes**, 2,000+ after measurement |

## 8. Roadmap after slice 3 (2026-12-05, STE-3658; order and bounds lead-accepted)

Slice 3 shipped tet contact (#319) and the jelly pour page; `TetMesh` (#322) is item 1's first step. The order:

1. **Rendering.** Step one, `TetMesh` (the tets' boundary faces drawn from the particles), is built; not yet seen in a
   browser. Step two: a visual mesh embedded in the tets by barycentric weights. Split normals wait until someone
   has seen the page.
2. **Damping** (corrected 2026-12-05). Not Rayleigh on the Hessian: the Gauss–Newton blocks damp rigid spin (a 0.1 m,
   1 kg cube's at 46,154·β per second: an 11 ms e-folding at β = 2 ms), and the full Hessian damps a stressed body's
   spin and is indefinite under compression. Built in the CPU reference: strain-rate (Kelvin–Voigt) damping, the
   gradient of Φ = (βV₀/dt)[μ|ΔE|² + λ_L/2 (tr ΔE)²], ΔE = ½(FᵀF − F⁻ᵀF⁻): zero for any rigid motion of a step,
   Rayleigh (β times the stiffness) about rest, no net force or torque. Its block's geometric term wγ (w = βV₀/dt,
   γ = g_iᵀS′g_i) is stamped clamped, max(wγ, −λ_min(P)) with P the rest of the damping block (decided 2026-12-05
   by a rule stated before a fresh comparison, FINDINGS 2026-12-05; until then by magnitude, |γ|, which slows the
   solve after a stretch release). For the GPU slice: β in `restStart.z` (`J_TET_DAMPING`, as distance and bending
   damping), x⁻ from `initialPos`, **ΔC formed from the displacement gradients H and H⁻, not from FᵀF − F⁻ᵀF⁻**, so
   f32 does not cancel it near identity, and the clamp as **a principal-minor test first**: wγ ≥ 0 stamps wγ; else
   P + wγI's three leading principal minors, all above 0, stamp wγ; only where that fails is λ_min(P) found (the
   clamp engaged at 0.45–0.82% of stamps on the 25% stretch releases and 0 elsewhere). Off in the VBD comparison
   mode, as distance and bending. **Built on the GPU (2026-12-05, branch `ste-3658-tet-damping-gpu`)** as planned:
   `TetOptions.damping` and `appendTets`' `damping`, the rows compiled only with a damped tet (λ_min by five Jacobi
   sweeps where the minors fail); parity with the reference within 6.4e-8 m a step, the oscillator's added ratio
   within 0.14% of backward Euler's (FINDINGS 2026-12-05). The jelly pour's `?damping=` (ms) is not yet seen in a
   browser.
3. **Attachments.** `attach` already takes any particle; to prove with bounds (a cube hung by its top layer, a cube
   ball-jointed to a dynamic box, a skinned layer on a bending two-bone group). Known gap: a particle attached to a
   `Body` by a ball joint does not collide with that body (its joint's no-collide entry), but a `'pin'` to a bone's
   `Target`, a world point and a `Skin` attachment make no entry, so a particle pinned to a bone's target still
   collides with that bone's proxy body (`world.ts` attachment flush; `solver.ts` `noCollide` returns for a < 0).
4. **Painted softness per tet** (Steven, 2026-12-03): each record already holds its own μ and λ; a per-particle paint,
   each tet the mean of its corners, and `repaint` rewriting μ and λ in place.
5. **Arbitrary tet meshes.** `addTets` takes any positively oriented list; missing are quality reporting, an
   optional orientation repair, a measured colour count on irregular meshes, a mass helper and a scene-spec
   element. No tetrahedraliser (TetGen, fTetWild) in this repo: a `.node`/`.ele` reader and a voxel path at most.
