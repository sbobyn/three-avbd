# Deformables: the literature behind the code — reference, 2026-12-14 (STE-3003)

Which published work the particle, cloth, soft-body, rod, strand, hair-rendering, character and mesh-authoring
code draws on, where each piece lives, how the code departs from its source, and what is shipped, experimental
or rejected. Rigid bodies and SDF collision are covered elsewhere and appear here only where deformables depend
on them.

**Source inspected:** `ste-3003-public-cleanup` at `a6170608`. **Method:** code and design notes read; each
citation's title, authors, venue and year checked against Crossref, DataCite or arXiv; every link below fetched;
licences read from Crossref, the GitHub API and the public PDFs' embedded licence badges (all on 2026-12-14).
**Historical evidence:** apart from the bending calculation below, every measurement is quoted from [FINDINGS](FINDINGS.md) or a design note, measured on an
M4 Max through headless Dawn. None is a claim for the M1, the GTX 1080 or a browser. Limits of this review are
in the [last section](#search-coverage-and-limits).

## Summary

- **One solver family, three sources.** Every deformable element is a record solved by AVBD's loop [AVBD] with
  VBD's per-vertex 3 × 3 block [VBD]. The exception is `World.addStrands`, a separate per-strand kernel after
  Stable Cosserat Rods [SCR].
- **Each element follows one paper, with stated departures:** quadratic bending [QB], Stable Neo-Hookean
  tetrahedra without the log term [SNH], Cosserat rods with a closed-form orientation update [SCR].
- **Several parts cite no paper** because they are this project's own or common practice: the one-sided strain
  limit, aerodynamic triangles, strain-rate tet damping, particle self-collision, speculative particle contacts
  and skeleton coupling. Cloth tethers are named "long-range attachments" in the code but do not cite [LRA].
- **The hair mesh model stays research-only.** Its authors state it is patented, and the 2026 paper is
  CC BY-NC-ND. Its code is in example and script files, outside the package, the gallery and the site build.
- **No third-party simulation code is used for deformables.** The papers were read from public PDFs. The GPL-3.0
  code of [SCR] was not read. Three mesh generators are ported from an Apache-2.0 project for benchmark scenes.
- **The main quality limit is convergence, not the models:** at 10 iterations a step, load travels a few elements
  an iteration, so stiff sheets, long chains and stiff rods are under-converged. FINDINGS records each case.

## Status words

| Word | Meaning |
|---|---|
| Shipped | In the library source at 0.5.0-rc.1 and documented in [API](API.md). Every deformable element is opt-in: a World without one compiles the same shader modules as before |
| Experimental | In the library or gallery, labelled experimental; the interface may change |
| Example only | In `examples/`, not in the npm package |
| Research only | A measurement script or viewer reached by URL; not in the gallery or the site build |
| Not built | Considered in a design note and left out |

## Solver foundation

| Source | Used for | Where | Departures and assumptions | Status |
|---|---|---|---|---|
| [AVBD] | Hard rows with a multiplier, the penalty ramp (Eq. 12), ramping a finite stiffness (Eq. 16), warm start (Eq. 19). Its cloth is mass-spring with hard attachments (Figs. 5, 14) | `src/avbd3d/ref/solver.ts`, `forces.ts` (`DistanceConstraint`); `src/avbd3d/gpu/wgsl-solve.ts` | Deformable blocks are 3-DOF particles stored in the rigid body record, so no new buffer binding is needed ([DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md) §2). The playground's "Flag in the Wind" and "Ragdolls on Cloth" scenes are rigid plates on ball joints, not cloth; the catalog says so. Particle versions are `examples/flag-pole` and `examples/ragdoll-cloth` | Shipped |
| [VBD] | The per-vertex Newton step (`primalParticles`), the adaptive initial guess, vertex–triangle and edge–edge pair types, the tet energy choice, and a plain-VBD comparison mode | `src/avbd3d/gpu/wgsl-particles.ts`, `wgsl-particle-guess.ts`; `Solver.vbd` in the CPU reference; `examples/paper-cases` | A relative pivot floor replaces VBD's skip of near-singular vertices. Not taken: Chebyshev acceleration, collision detection inside the iterations, smoothed friction. Opt-in `particleGuess: 'inertial'` replaces the adaptive guess for particles | Shipped |
| [JP93] | Graph colouring, so blocks of one colour solve in parallel | `src/core/wgsl-topology.ts` | Elements of three or four particles colour as a clique. Remaining clashes are solved by a fallback, which can make runs differ (FINDINGS 2026-12-09) | Shipped |

## Particles and cloth

| Part | Source | Where | Departures and assumptions | Status and evidence |
|---|---|---|---|---|
| Stretch: edge distance elements | [AVBD] Eq. 16, or a hard row | `forces.ts` `DistanceConstraint`; `World.addDistanceConstraints`, `addCloth` | Edges only: no triangle membrane, so no area or shear law beyond the edge set | Shipped. Sheets settle under 1% stretch at 2e4 N/m; transients reach 10 to 41% at 10 iterations ([CLOTH_DESIGN](CLOTH_DESIGN.md) §3) |
| Strain limit | None cited (this project's) | `src/avbd3d/gpu/wgsl-strain-limit.ts`; `strainLimit` | A one-sided penalty row with a fast ramp. The designed hard row diverged at 10 iterations (FINDINGS 2026-12-03) | Shipped, opt-in |
| Bending | [QB]: `E = ½ k c ‖Σ K_l x_l‖²`, cotangent weights K, `c = 3/(A₀ + A₁)` | `src/avbd3d/ref/bending.ts`, `gpu/wgsl-bending.ts`; `World.addBending` | Flat rest shape only. Solved as a ramped three-row soft constraint. The GPU sums edge vectors, not positions, to keep f32 precision | Shipped, opt-in. Exact at rest at height 0, while f32 stalls it at 1 m; stiff sheets under-converge; Worlds with bending default to compensated positions (FINDINGS 2026-12-04) |
| Aerodynamics | None cited: flat-plate pressure drag plus a skin-friction share | `ref/aero.ts`, `gpu/wgsl-aero.ts`; `World.addAero` | No lift. Gusts are a sum of sines | Shipped, opt-in. Parity with the reference in steady wind |
| Damping | Rayleigh damping per element, as [VBD] folds it into the local system | `damping` on distance and bending options | Damps an element's own strain rate only. Particle velocity damping is a separate option | Shipped, opt-in. Matches backward Euler's ratio (FINDINGS 2026-12-04) |
| Tethers | Named "long-range attachments"; the technique is [LRA], which the code does not cite | `src/lib/cloth-tethers.ts`; `addCloth({ tethers })` | One-sided strain-limited distance elements to the nearest anchors, geodesic or straight rest length, solved in the AVBD loop; [LRA] is a position-based projection | Shipped, opt-in. Removes a pulled sheet's overshoot; does not fix local stretch from a limb |
| Self-collision, spheres | None cited | `gpu/wgsl-self-collision.ts`; `selfCollision` | Vertex against vertex only; element-connected pairs excluded | Shipped, opt-in. Fast folds need a smaller step |
| Self-contact, triangles and edges | Pair types and step-constant normal from [VBD]; hard rows from [AVBD]; closest points after [RTCD] §5.1.5. [OGC] was read from its abstract and project page only. NeDO-Web-Sim's code was read as a reference; none is copied | `ref/self-contact.ts`, `gpu/wgsl-mesh-contact.ts`; `selfContact: 'triangles'` | No barrier, no truncation step, no detection inside the iterations ([SELF_CONTACT_DESIGN](SELF_CONTACT_DESIGN.md) §2) | Shipped, opt-in, incomplete: three stacked sheets still cross at 184 to 214 points at 2 s. Refused with CCD, sleeping, islands and fixed storage |
| Fast particles | None cited (speculative contacts) | `gpu/wgsl-particle-ccd.ts`; `particleCcd` | Pads pairs by the step's relative travel; capped per probe | Shipped, opt-in |

Fabric and material presets in [MATERIALS_DESIGN](MATERIALS_DESIGN.md) are a proposal, not code. Its cloth
numbers rest on [Alben] (triangular spring lattice: stretching rigidity 2k/√3, Poisson ratio 1/3) and on patents
that describe the Peirce cantilever test; that note lists what it did not verify.

## Soft bodies

| Part | Source | Where | Departures and assumptions | Status and evidence |
|---|---|---|---|---|
| Tetrahedron energy | [SNH] Eqn. 11: `ψ = μ/2 (I_C − 3) + λ/2 (J − α)²`, `α = 1 + μ/λ`; parameters remapped as its §3.4 (`μ = μ_Lamé`, `λ = λ_Lamé + μ_Lamé`) | `src/avbd3d/ref/tet.ts`, `gpu/wgsl-tet.ts`; `World.addTets`, `TetMesh` | The log barrier of the paper's final energy (Eqn. 14) is dropped, as [VBD] does. A tet crushed to a point may stay crushed at low Poisson ratio. Linear tets, one material a tet | Shipped, opt-in. Gradient and block match finite differences to about 1e-11; GPU single steps match the reference to 3.6e-8 m |
| Per-vertex Hessian | This project's derivation: `J` is affine in one vertex, so the block `V₀(μ‖g‖² I + λ d dᵀ)` is exact and positive definite | `TetElement.block` | No eigenvalue projection | Checked over 400 random, inverted and flattened tets ([SOFT_BODY_DESIGN](SOFT_BODY_DESIGN.md) §1.3) |
| f32 stress | This project's | `gpu/wgsl-tet.ts` | Stress formed from the displacement gradient `F − I`, so a tet at rest has exactly zero force | FINDINGS 2026-12-04 |
| Damping | None cited: strain-rate (Kelvin–Voigt) damping | `TetElement.dampingBlock`; `TetOptions.damping` | Rayleigh damping on the per-vertex blocks was built and withdrawn: it damps rigid spin | Shipped, opt-in. Parity within 6.4e-8 m (FINDINGS 2026-12-05) |
| Meshes | None | `latticeTets`; `cookConvexVolume` in `src/cook/soft-volume.ts` | A box lattice, or a fan of tets from a convex cage's centroid. No tetrahedraliser dependency | Lattice shipped; cage cook experimental |
| Contact | None cited: particles collide as spheres | `TetOptions.collide`; [API](API.md) "Tet contact" | Every particle meets rigid bodies. `collide: true` adds particle–particle contact between tet bodies and excludes pairs that share a tet. Thin edges can press between the spheres | Shipped, opt-in. Refused with sleeping, islands and fixed storage |

Known limits, all from convergence at fixed iterations: a dropped ball rebounds 7 cm from 0.5 m; a released
stretch leaks momentum about quadratically in the strain; near-incompressible material (Poisson ratio near 0.5)
converges slowly. A hard volume row for that case is planned and not built.

## Rods and strands

Both follow [SCR]: positions on vertices, a unit quaternion on each segment, rotational inertia dropped, and each
orientation updated in closed form between position passes (its Eqs. 1–5, 15–18, 22, 28, 29 and Algorithm 2,
with the approximate multiplier `λ = |v| + |b|`).

| Part | Where | Departures from [SCR] | Status and evidence |
|---|---|---|---|
| Rod element in the AVBD loop | `src/avbd3d/ref/rod.ts`, `gpu/wgsl-rod.ts`; `World.addRods` | Stretch is held by a hard AVBD distance row beside each rod element, so the rod stiffness acts as shear. Orientations update after each dual pass, even then odd segments. A chain's root may join a rigid body's rotation. Coupled two-way to the World | Shipped, opt-in. GPU matches the reference to 3.7e-7 m a step; \|q\| held to 1e-7 over 60 s. At 10 iterations a stiff-shear cantilever is 21% short of converged, and with the adaptive guess resting hair neither sags nor returns ([RODS_DESIGN](RODS_DESIGN.md) §8.8, §8.13) |
| Per-strand kernel | `src/hair/strand-wgsl.ts`, `strand-solver.ts`, `strand-ref.ts`; `World.addStrands` | One workgroup a strand, K substeps × N iterations in one dispatch. Gauss–Seidel over two colours inside a strand (the paper describes Jacobi on the GPU). Kinematic root on a head pose. Collisions are this project's: up to four analytic spheres or capsules, one-way, with position-based Coulomb friction (the paper's hair example uses a grid and excludes collision from its timing). Velocity damping added. Starts from the full inertial prediction by default. No hard stretch row | Experimental. Matches an f64 mirror within 7.2e-7 m. At the paper's setting (8 substeps × 8 iterations a 1/120 s step) stretch is 0.31% over 5 minutes; 2,000 guides cost about 0.7 ms of GPU time a 1/120 s step. Strands do not push bodies back and are not saved in scene files |
| Ropes | `World.addParticles` with distance rows | Not rods: no bending or twist | Shipped. 131,072 segments hold their length (FINDINGS 2026-12-06) |

Assumptions that do not transfer from the paper: its hair runs 34 steps of 1 ms a frame, and its Table 1 gives
material values without units, so its material could not be matched. Its sag-free initialisation [SF22] is not
built: hair sags from its groomed shape. Hair-against-hair contact is not built.

## Hair mesh model (research only)

| Source | What was taken | Where | Departures |
|---|---|---|---|
| [HM26] | The idea of simulating a hair mesh's extruded columns as rods with lateral and volume coupling, and generating strands inside the bundles at render time | `examples/hair-eval-scene.ts` (arm B), `examples/hair-look-mesh.ts`, `scripts/hair-eval.ts` | No modelling tool; the mesh is a procedural scalp patch. The paper gives no equations, stiffness values or timings, so this is a reading, not a reproduction |
| [HMS16] | Eight overlapping corner tets a prism for volume | same | Stable Neo-Hookean tets stand in for its volume force. Soft distance rows stand in for its cloth forces on the mesh's edges ([BW98], cited through it). Its collision deformation step is not built |
| [HM09] | Bilinear blend of a face's four columns to place a strand | `examples/hair-look-mesh.ts` | Viewer only |
| [CJY02] | Named as prior work for a connected-guides hybrid | [RODS_DESIGN](RODS_DESIGN.md) §8.2 | Not measured |
| [B24] | Cited through [HM26] for render-time strand generation | — | Not read |

Outcome: in the bake-off of guide strands against the hair mesh, neither passed the stretch and settling gates at
the scored setting, so nothing was recommended ([RODS_DESIGN](RODS_DESIGN.md) §8.8). The gallery's Hair page
does not include the hair mesh; a test walks its imports to keep it so.

## Hair rendering (example only)

Written from the papers for `examples/hair-look-shading.ts` and `examples/hair-look-strands.ts`; none of it is in
the library.

| Source | What was taken | Simplifications |
|---|---|---|
| [M03] | The R, TT and TRT lobes: a longitudinal Gaussian each, shifted and widened by its Table 1 ranges | Azimuthal terms are this page's analytic lobes, not the paper's N_p |
| [Z08] | Dual scattering: forward and backward multiple scattering, after its Figure 6 and Eqs. 11–17, 25 | Each attenuation is one number a colour channel, averaged over inclination, not a table |
| [DOM] | The count of hairs between a point and the light, from a light-space depth map | One layer, not the paper's layered maps |
| [HM09] | Strands placed inside a bundle by blending a face's four columns | Used by the research viewer's hair-mesh arm only. The gallery page blends triangles of neighbouring guides instead (this project's), along a Catmull–Rom curve |

Drawn hairs are not simulated. They are pushed out of the head and bust when drawn, which can kink them.

## Characters, skinning and mesh authoring

| Part | Source | Where | Notes |
|---|---|---|---|
| Bone-driven targets, capsule proxies, pins | None cited. Linear blend skinning only | `src/lib/skeleton-binding.ts`, `src/avbd3d/gpu/wgsl-targets.ts`; [SKELETON_COUPLING_DESIGN](SKELETON_COUPLING_DESIGN.md) | No dual-quaternion skinning and no bone scale. Shipped |
| Cloth from a mesh | None | `src/lib/cloth-topology.ts`; `World.addCloth`, `ClothMesh` | Weld, edges, hinges, area-lumped mass. A coarse simulation can drive a detailed surface (`src/cook/surface-binding.ts`). Shipped |
| Character recipes, bone proxy fitting, editor | None | `src/cook/character.ts`, `bone-proxies.ts`; `examples/character-editor` | Experimental. Fits must be inspected through the whole animation |
| Hair guides, cards and followers | None | `src/cook/hair*.ts`, `src/lib/hair-mesh.ts`, `hair-deformation.ts`; [HAIR_AUTHORING](HAIR_AUTHORING.md), [BLENDER_GROOM](BLENDER_GROOM.md) | Each render vertex follows two adjacent guide particles. Experimental |
| Colliders from a mesh | [CoACD] and V-HACD compared in [MESH_INGEST_DESIGN](MESH_INGEST_DESIGN.md) §5 | `src/cook/collider.ts` | Rigid topic, owned elsewhere. The library ships no decomposer |
| Body meshes | Blender Studio Human Base Meshes, CC0 | `public/mannequins/` | Credited in [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md) |
| "Plastic shell" | None | [PLASTIC_SHELL_DESIGN](PLASTIC_SHELL_DESIGN.md) | Rigid panels on yielding fixed joints, not a thin-shell model. A design note; nothing built from it. A dihedral-angle bending element [DS03] is the route named for curved rest shapes and plastic folds, and is not built |

## Comparison scenes

| Source | Use | Where | Limits |
|---|---|---|---|
| [NeDO] | Four scenes rebuilt from its published parameters | `examples/nedo-*.ts` | They use this project's elements and contact, not NeDO's learned solver or cloth model |
| NeDO-Web-Sim v0.3.0 | Run unmodified beside this library on two scenes. Three mesh generators ported | `examples/nedo-web-sim-meshes.ts`; FINDINGS 2026-12-08 | Node numbers, not browser numbers; an iteration is not the same unit in the two |
| [CIPC], [OGC] | Named on the Fashion runway page as garment-on-body reference scenes | `examples/fashion-runway.html` | Scene inspiration only. Neither contact model is implemented |

## Rejected or not built

| Method | Decision | Reason |
|---|---|---|
| Separate particle buffer | Rejected | Would need a ninth storage binding; default WebGPU devices allow eight |
| StVK or co-rotated triangle membranes | Not built | Edge elements with a strain limit cost less and need no new topology. The [VBD results table](https://www.cemyuksel.com/research/papers/vbd-siggraph2024.pdf#page=12) lists StVK for Tearing Cloth (Fig. 10). It does not establish this library's material response. |
| Hard rows on every edge or triangle strain | Rejected | Locks a triangle mesh |
| Hard strain-limit row; penalty floor at the material stiffness | Rejected after measurement | Diverged at 10 iterations; the floor was 2 to 10 times worse |
| Cross springs for bending | Replaced by [QB] | No stiffness to first order when flat |
| Dihedral-angle bending [DS03] | Not built | Costlier; needed only for large rest angles |
| Mass-spring or co-rotated tets | Rejected | No controllable Poisson ratio; polar decomposition cost |
| [SNH] log term | Dropped | Loses the positive-definite block |
| Rayleigh damping on tets | Withdrawn | Damps rigid spin |
| Rods as 6-DOF rigid segments; block descent on orientations | Rejected | [SCR] reports the orientation solve unstable in single precision; segment capsules multiply contacts |
| Hair mesh as the shipped hair model | Held | Patent notice and bake-off result |
| Hair–hair contact, density grid, sag-free start [SF22] | Not built | Out of scope so far |
| Barrier contact with truncation, or CCD inside iterations | Rejected | A hard row needs no truncation; extra passes cost dispatches |
| Tetrahedraliser, convex decomposer in the library | Not built | No such dependency in the package |

## Licensing and attribution

| Item | Licence or notice | How it is used | Notice in repository |
|---|---|---|---|
| [AVBD] paper | CC BY 4.0 (badge in the public PDF) | Method implemented; no text or figures | Yes |
| avbd-demo2d, avbd-demo3d | MIT | Ported as the CPU reference | Yes |
| [VBD] paper | CC BY 4.0 (Crossref) | Method | Cited in source comments |
| [SNH], [QB], [M03], [Z08], [DOM], [HM09], [HMS16] | Publisher copyright | Methods and equations, re-derived; no text, figures or code | Cited in source comments |
| [SCR] paper | CC BY badge in the public PDF; Crossref lists the ACM policy | Method | Cited in source comments |
| YarnBall, the [SCR] authors' code | GPL-3.0 | **Not read, not used** | — |
| [HM26] paper | CC BY-NC-ND 4.0 (Crossref and PDF badge) | Cited; nothing adapted | Cited in example comments |
| Hair meshes | The authors' pages state the method is "protected with US and Internal patents" and ask users to make contact | Research-only example code | Recorded in [RODS_DESIGN](RODS_DESIGN.md) §8.1 |
| NeDO, NeDO-Web-Sim | Apache-2.0 | Three ported mesh generators, with their NOTICE | Yes |
| Blender Studio Human Base Meshes | CC0 1.0 | Adapted body and head meshes | Yes |

## Risks and open items

1. **Hair-mesh patent notice.** The research code for arm B is in this repository's `examples/` and `scripts/`.
   It is outside the package, the gallery and the site build, but it is public source. Whether that is
   acceptable is the owner's decision; no author has been contacted.
2. **Clean-room status of the rod code** depends on YarnBall staying unread. Contributors should not port from it.
3. **Convergence at fixed iterations** is the common cause behind transient cloth stretch, the flag's energy gain
   at 120 Hz, rod locking and soft-body momentum leak. Users must choose step rate and iterations per scene.
4. **Self-contact is incomplete** and excludes CCD, sleeping, islands and fixed storage.
5. **Strands are one-way** and limited to four analytic obstacles.
6. **Hardware coverage.** No deformable result here was measured on the M1, the GTX 1080 or in a browser.
7. **Bending under stretch.** Page 2 of the [bending paper](https://www.cs.columbia.edu/cg/pdfs/9-QuadBend.pdf)
   gives the same cotangent order, opposite-vertex signs and area factor as
   `QuadraticBending.weights`. The flat-rest cancellation assumes the hinge preserves its intrinsic
   geometry. Moving only the opposite vertex within the plane changes the weighted sum by its
   coefficient times the displacement. Coplanarity alone is insufficient. With unit stiffness, rest vertices
   `(0,0), (1,0), (0,1), (0,-1)` and the first two as the shared edge, the CPU helper returned
   `K = [2,0,-1,-1]` and `c = 3`. Moving the last y to −0.9 with those fixed weights raised
   the energy from zero to 0.015.
8. **Strand approximation.** [Stable Cosserat Rods](https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/Stable_Cosserat_Rods-SIGGRAPH25.pdf)
   gives the sum of the two norms in Eq. 22 as an approximation. The shader uses this expression
   in the orientation pass following the position pass (Algorithm 2). This does not validate the
   gallery's contact model or transfer the paper's timings.
9. **Attribution corrections.** The release review added [LRA], [SCR] and [VBD] to the
   [package notices](../THIRD_PARTY_NOTICES.md), corrected the legacy mannequin comment and
   paraphrased the authors' hair mesh warning in [RODS_DESIGN](RODS_DESIGN.md).
10. **Local-only motion clip.** The runway's optional dance motion comes from a clip that is not in the
    repository; a source comment says its rig is Mixamo's. No such clip should be committed unless its licence
    allows redistribution.
11. **Dead link.** Pixar's direct PDF link for [SNH] no longer serves a PDF; the design note read an archived copy.

## Search coverage and limits

- **Searched:** `src/`, `examples/`, `scripts/`, `tests/`, `tests-gpu/`, `tools/`, `docs/` and the root pages for
  DOIs, arXiv links, author–year patterns, venue names and about fifty method and author names; the header
  comments of every deformable source file; the cloth, soft-body, rod, self-contact, skeleton, materials, mesh
  ingest and plastic-shell design notes; FINDINGS headlines from 2026-12-03 on; the 0.5.0 release note.
- **Verified online:** 22 DOIs (Crossref, three through DataCite), four arXiv records, six repositories'
  licences, the two hair-mesh pages' patent statements, and the HTTP status of every link in the reference list.
- **Not done:**
  - The initial inventory used metadata and design notes. The integration review checked the bending and rod passages above and the VBD tearing-cloth material entry. Other equation numbers and
    paper claims are carried from the design notes, which record what their authors read.
  - Publisher pages were not opened; only their DOI redirects were checked.
  - Two derivations were re-done by hand: the closed-form rod orientation update and the Neo-Hookean parameter
    remap. Both agree with the code's comments. No other equation was independently checked.
  - No test, build, GPU step, page or browser was run. No figure or video was viewed.
  - Rigid-body, fracture and SDF literature was left to its own reviews.
  - Patent status was not searched beyond the authors' own statements. This is not legal advice.

## References

- **[AVBD]** Chris Giles, Elie Diaz, Cem Yuksel. *Augmented Vertex Block Descent.* ACM Transactions on Graphics
  44(4), 2025. <https://doi.org/10.1145/3731195> · [project](https://graphics.cs.utah.edu/research/projects/avbd/)
- **[VBD]** Anka He Chen, Ziheng Liu, Yin Yang, Cem Yuksel. *Vertex Block Descent.* ACM Transactions on Graphics
  43(4), 2024. <https://doi.org/10.1145/3658179> · <https://arxiv.org/abs/2403.06321> ·
  [project](https://graphics.cs.utah.edu/research/projects/vbd/)
- **[SNH]** Breannan Smith, Fernando de Goes, Theodore Kim. *Stable Neo-Hookean Flesh Simulation.* ACM
  Transactions on Graphics 37(2), 2018. <https://doi.org/10.1145/3180491>
- **[QB]** Miklós Bergou, Max Wardetzky, David Harmon, Denis Zorin, Eitan Grinspun. *A Quadratic Bending Model for
  Inextensible Surfaces.* Symposium on Geometry Processing, 2006. <https://doi.org/10.2312/SGP/SGP06/227-230>
- **[DS03]** Eitan Grinspun, Anil N. Hirani, Mathieu Desbrun, Peter Schröder. *Discrete Shells.* Symposium on
  Computer Animation, 2003. <https://doi.org/10.2312/SCA03/062-067>
- **[LRA]** Tae-Yong Kim, Nuttapong Chentanez, Matthias Müller-Fischer. *Long Range Attachments: A Method to
  Simulate Inextensible Clothing in Computer Games.* Symposium on Computer Animation, 2012.
  <https://doi.org/10.2312/SCA/SCA12/305-310>
- **[SCR]** Jerry Hsu, Tongtong Wang, Kui Wu, Cem Yuksel. *Stable Cosserat Rods.* SIGGRAPH 2025 Conference
  Papers. <https://doi.org/10.1145/3721238.3730618> ·
  [project](https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/) ·
  [code, GPL-3.0](https://github.com/jerry060599/YarnBall)
- **[SF22]** Jerry Hsu, Nghia Truong, Cem Yuksel, Kui Wu. *A General Two-Stage Initialization for Sag-Free
  Deformable Simulations.* ACM Transactions on Graphics 41(4), 2022. <https://doi.org/10.1145/3528223.3530165>
- **[HM26]** Cem Yuksel, Mayar Youksell. *Game-Ready Hair in Minutes! Hair Mesh Modeling with Physics.* SIGGRAPH
  2026 Real-Time Live!. <https://doi.org/10.1145/3799821.3820913> ·
  [PDF](https://www.cemyuksel.com/research/papers/Game_Ready_Hair_in_Minutes-Hair_Mesh_Modeling_with_Physics-SIGGRAPH_2026_RTL.pdf)
- **[HMS16]** Kui Wu, Cem Yuksel. *Real-Time Hair Mesh Simulation.* Symposium on Interactive 3D Graphics and
  Games, 2016. <https://doi.org/10.1145/2856400.2856412> · [project](https://www.cemyuksel.com/research/hairmeshsim/)
- **[HM09]** Cem Yuksel, Scott Schaefer, John Keyser. *Hair Meshes.* ACM Transactions on Graphics 28(5), 2009.
  <https://doi.org/10.1145/1618452.1618512> · [project](https://www.cemyuksel.com/research/hairmeshes/)
- **[B24]** Gaurav Bhokare, Eisen Montalvo, Elie Diaz, Cem Yuksel. *Real-Time Hair Rendering with Hair Meshes.*
  SIGGRAPH 2024 Conference Papers. <https://doi.org/10.1145/3641519.3657521>
- **[CJY02]** Johnny T. Chang, Jingyi Jin, Yizhou Yu. *A Practical Model for Hair Mutual Interactions.* Symposium
  on Computer Animation, 2002. <https://doi.org/10.1145/545261.545273>
- **[BW98]** David Baraff, Andrew Witkin. *Large Steps in Cloth Simulation.* SIGGRAPH 1998.
  <https://doi.org/10.1145/280814.280821>
- **[M03]** Stephen R. Marschner, Henrik Wann Jensen, Mike Cammarano, Steve Worley, Pat Hanrahan. *Light
  Scattering from Human Hair Fibers.* ACM Transactions on Graphics 22(3), 2003.
  <https://doi.org/10.1145/882262.882345>
- **[Z08]** Arno Zinke, Cem Yuksel, Andreas Weber, John Keyser. *Dual Scattering Approximation for Fast Multiple
  Scattering in Hair.* ACM Transactions on Graphics 27(3), 2008. <https://doi.org/10.1145/1360612.1360631> ·
  [project](https://www.cemyuksel.com/research/dualscattering/)
- **[DOM]** Cem Yuksel, John Keyser. *Deep Opacity Maps.* Computer Graphics Forum 27(2), 2008.
  <https://doi.org/10.1111/j.1467-8659.2008.01165.x> · [project](https://www.cemyuksel.com/research/deepopacity/)
- **[OGC]** Anka He Chen, Jerry Hsu, Ziheng Liu, Miles Macklin, Yin Yang, Cem Yuksel. *Offset Geometric Contact.*
  ACM Transactions on Graphics 44(4), 2025. <https://doi.org/10.1145/3731205> ·
  [project](https://graphics.cs.utah.edu/research/projects/ogc/)
- **[CIPC]** Minchen Li, Danny M. Kaufman, Chenfanfu Jiang. *Codimensional Incremental Potential Contact.* ACM
  Transactions on Graphics 40(4), 2021. <https://doi.org/10.1145/3450626.3459767>
- **[NeDO]** Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen. *Neural Deformable Optimizer.*
  2026; the authors' page names no venue. <https://zhoujingyu.com/nedo/> · [code](https://github.com/zhojyu/nedo) ·
  [NeDO-Web-Sim](https://github.com/scottstts/NeDO-Web-Sim)
- **[JP93]** Mark T. Jones, Paul E. Plassmann. *A Parallel Graph Coloring Heuristic.* SIAM Journal on Scientific
  Computing 14(3), 1993. <https://doi.org/10.1137/0914041>
- **[RTCD]** Christer Ericson. *Real-Time Collision Detection.* Morgan Kaufmann, 2004.
  <https://realtimecollisiondetection.net/>
- **[Alben]** Silas Alben, Alex A. Gorodetsky, Donghak Kim, Robert D. Deegan. *Semi-implicit methods for the
  dynamics of elastic sheets.* 2019. <https://arxiv.org/abs/1904.09198>
- **[CoACD]** Xinyue Wei, Minghua Liu, Zhan Ling, Hao Su. *Approximate Convex Decomposition for 3D Meshes with
  Collision-Aware Concavity and Tree Search.* 2022. <https://arxiv.org/abs/2205.02961>
- **[SMPL]** Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, Michael J. Black. *SMPL: A Skinned
  Multi-Person Linear Model.* ACM Transactions on Graphics 34(6), 2015. <https://doi.org/10.1145/2816795.2818013>
