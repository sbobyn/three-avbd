# Rods and hair: design check and slice plan — 2026-12-06, STE-3657

Status: **proposal, awaiting the owner's decisions (§6).** Source inspected and measured: `main` at
`5160081`. This is a check of [DEFORMABLES_DESIGN](DEFORMABLES_DESIGN.md) §2.5 ("Rods (D4)") against
measurements and the hair paper's method, turned into slices; it is not a new design. Everything
measured here ran through headless Dawn on the M4 Max, with other agents on the machine (load average 6
to 58 during the timed runs): stretch, colour and contact counts are sound, wall times are indicative
only, and nothing is a claim for the M1 or the GTX 1080. No page was opened in a browser.

## Conclusion first

- **Ropes at scale work today on particles and distance constraints**, with no solver change: 204,800
  segments stepped in about 10 ms at best (10 iterations, 3 colours). Jointed capsules stretch the same
  and, while nothing touches, cost the same within this machine's noise. They part in contact: capsule
  ropes collide with each other, so a bar pushed through 400 of them made 3,070 contact pairs and 8
  colours where particle ropes made 634 and 3. The rope field (PR B of this issue) is built on particles.
- **Every representation shares one limit: load travels a few segments an iteration.** A 256-segment
  rope at 10 iterations peaks 7 to 16% long whatever it is made of; 40 iterations hold 1.7 to 3.5%.
  Hair strands of 16 to 32 segments are well inside it.
- **§2.5 should be amended for hair.** It makes a rod segment a 6-DOF rigid block. The hair paper's
  solver (Stable Cosserat Rods) keeps positions as the only dynamic unknowns and updates each segment's
  orientation in closed form between position passes, and it reports that block descent on the
  orientations themselves needs double precision and still fails. Our particle solve is that position
  pass already. Recommended: particles plus a rod element that carries the orientation (§3 c, decision 2).
- **The thin-segment risk §2.5 left open did not show**: capsule segments 0.2 mm thick and 5 cm long
  (aspect 250) swing as 2 cm ones do, in a chain without contact or angular stiffness. That does not
  make rigid segments the choice for hair: the paper's method and their contact load do the deciding.

## 0. Sources, and what was and was not read

- **Stable Cosserat Rods** (Hsu, Wang, Wu, Yuksel; SIGGRAPH Conference Papers 2025;
  [doi:10.1145/3721238.3730618](https://doi.org/10.1145/3721238.3730618);
  [project page and PDF](https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/), CC BY 4.0).
  Read in full as text extracted from the public PDF. Figures were not seen, and equations came through
  the extraction with their layout lost; where §3 quotes one, it is as reconstructed from that text.
  The authors' code (linked from the project page) was not read.
- **Game-Ready Hair in Minutes! Hair Mesh Modeling with Physics** (Yuksel and Youksell; SIGGRAPH
  Real-Time Live! 2026, 3 pages; [doi:10.1145/3799821.3820913](https://doi.org/10.1145/3799821.3820913)).
  **Not read.** The publisher's page refused the fetch (HTTP 403) and no other public copy was found.
  Known only from Crossref's record (title, authors, venue, a reference list that includes the AVBD
  paper) and a search engine's summary of the abstract (a physics-guided modelling interface for hair
  meshes, simulated on Stable Cosserat Rods with added lateral connections and volumetric forces),
  which is unverified. That it uses AVBD for hard constraints is the owner's description; nothing here
  confirms or contradicts it. Decisions 2 and 4 should be rechecked against the paper's text when the
  owner can supply it. No author was contacted.
- No `.hair` model was fetched.

## 1. What makes a rope today, measured

`scripts/rope-options.ts` (public `World` API only), results in
[`measurements/rope-options-2026-12-06.json`](measurements/rope-options-2026-12-06.json) (cost runs 2 and 3 beside it). A rope is
segments of 5 cm at 0.05 kg/m (2.5 g a segment), dt 1/120, 10 iterations unless said. Four builds:

- **soft**: particles, `addDistanceConstraints` at 2e4 N/m (ramped, Eq. 16);
- **limit**: the same with `strainLimit: 0.02`;
- **hard**: particles, `stiffness: 'hard'`;
- **capsules**: `addCapsule` segments (radius 1 cm) joined by `addJoint({ type: 'ball' })`, the first to a fixed body.

Stretch is path length over rest length less 1 (for capsules, the joints' gaps over the rest length).
"Peak" is the largest over 5 s read every 0.1 s, "end" the value at 5 s.

| Case | soft peak / end | limit | hard | capsules |
|---|---|---|---|---|
| Hung at rest, 16 segments | 1.15% / 0.10% | 1.39% / 0.10% | 1.08% / 0.26% | 1.08% / 0.26% |
| 64 segments | 3.76% / 0.22% | 2.58% / 0.22% | 3.58% / 0.36% | 3.58% / 0.35% |
| 256 segments | 16.2% / 14.1% (moving) | 6.90% / 1.04% | 7.79% / 0.91% | 7.80% / 0.87% |
| 256 segments, 20 iterations | 6.19% / 1.88% | 4.39% / 0.23% | 3.54% / 0.24% | 3.54% / 0.47% |
| 256 segments, 40 iterations | 3.54% / 0.45% | 3.44% / 0.09% | 1.65% / 0.17% | 1.65% / 0.19% |
| 256 segments, dt 1/240 | 27.3% / 7.31% (moving) | 3.50% / 0.13% | 6.85% / 0.37% | 6.86% / 0.39% |
| 32 segments, end weight 10 segment masses | 3.31% / 0.19% | 2.91% / 0.18% | 2.89% / 0.43% | 2.96% / 0.44% |
| end weight 100 | 6.13% / 0.35% | 3.10% / 0.39% | 7.34% / 0.85% | 7.58% / 0.86% |
| end weight 1,000 | 17.0% / 2.49% | 5.33% / 2.02% | 20.6% / 2.10% | 21.3% / 2.14% |
| Released level, 32 segments | 4.26% | 2.39% | 1.64% | 2.04% |
| Released level, 128 segments | 15.6% | 12.3% | 4.58% | 7.03% |

Every run stayed finite, with 3 colours and no clash. Read from it:

- **A hard particle chain and a jointed capsule chain are the same rope** hung at rest (equal to three
  figures): the ball joint's row along the rope is the distance row. They part only once the rope bends.
- **Stretch grows with length at fixed iterations**, for all four. Iterations fix it; halving the step
  alone does not (the hard rope's peak stays 6.9%).
- **The strain limit is the best under a sudden heavy load** (end weight 1,000: 5.3% peak against 17 to
  21%), **hard rows the best in a long swing** (128 segments: 4.6% against 12.3%). The hard chain's
  peak comes while its multipliers build in the first steps.
- **Thin and long segments** (32 capsules released level, 5 s): radius 20, 5, 1 and 0.2 mm all peak at
  2.04% and end alike; 20 cm segments of 1 mm radius 0.92%; 1 cm segments 5.14% (particles with the
  limit: 9.30%; shorter segments are more segments a metre and lighter ones). Nothing failed. Not
  tested: thin capsules in contact, under twist, or with angular stiffness.
- **Rest.** A rope released level still moves at 1.5 to 4.9 m/s after 5 s: nothing damps a swing.
  `addParticles` has no damping option (rigid bodies have `damping`), and Rayleigh `damping` on a
  distance constraint damps stretch only. This is a gap for ropes and hair (decision 8).

**Step cost** (ropes of 32 segments 15 cm apart, released 30° off, so nothing touches; 2 s, then 120
steps timed with a wait every 10). Wall ms a step in each run, in the order run 1 (load average 24 to
33), run 2 (6 to 27), and for the two largest run 3 (58):

| Segments | limit | hard | limit + a 50 N/m row two apart | capsules |
|---|---|---|---|---|
| 12,800 | 4.38 / 2.76 | 4.21 / 2.59 | 5.91 / 2.32 | 4.85 / 2.48 |
| 51,200 | 7.25 / 2.94 | 9.80 / 2.98 | 10.17 / 3.07 | 9.96 / 2.95 |
| 102,400 | 11.93 / 4.77 / 3.74 | 8.39 / 4.64 / 14.36 | 8.08 / 6.04 / 25.47 | 5.23 / 3.94 / 10.81 |
| 204,800 | 10.09 / 10.76 / 32.73 | 10.93 / 11.16 / 57.43 | 25.47 / 13.96 / 33.92 | 35.03 / 9.44 / 37.69 |

**These times do not separate the builds.** The same case varies by up to 5 times between runs, more
than any build differs from another, and the capsules' 35 ms in run 1 was 9.4 ms in run 2. What the
lowest sample of each says: about 2.5 to 3 ms up to 51,200 segments (the step's fixed cost), 4 to 6 ms
at 102,400, and about 10 ms at 204,800 for particles and for capsules alike (about 50 ns a segment); the
row two apart, the only bending a particle chain can have, takes the chain from 3 colours to 5 and about
14 ms. A quiet-GPU run is owed before any of this is quoted.

**In contact** (`--only bar`: 400 ropes of 32, 10 cm apart as in the rope field, a fixed capsule of 8 cm
radius moved through them by `moveTo` at 1.5 m/s; counts, which do not depend on load;
[`measurements/rope-options-bar-2026-12-06.json`](measurements/rope-options-bar-2026-12-06.json)):

| | limit | hard | capsules |
|---|---|---|---|
| Most contact pairs in a step | 634 | 562 | 3,070 |
| Colours | 3 | 3 | 8 |
| Peak stretch | 2.89% | 2.49% | 3.37% |
| Nearest the bar's surface a centre came | 3.1 mm outside | 5.4 mm outside | 4.4 mm outside |

Capsule ropes collide with each other as well as with the bar, which is most of their pairs and all of
their extra colours: more dispatches every iteration, and the load grows as ropes are pushed together.
Particle ropes pass through each other (contact between particles is opt-in and was not on).

## 2. What a chain's colouring means at 100,000 segments

A chain is a path: two colours would do, and the solver's colouring finds 3 (5 with rows two apart).
Ropes that do not touch share colours, so the count does not grow with the number of ropes: 10 iterations
are about 30 primal dispatches, each over a third of the blocks, against 160 for cloth with its 16
colours. That is why ropes are cheap a segment and why the fixed cost shows below 50,000. Contacts add
colours only where ropes meet bodies (a ball adds one dense neighbourhood: its own colour); rope against
rope would add them everywhere, which is the cost of strand contact (§4).

## 3. The three representations

| | (a) Particles, distance rows | (b) Rigid segments, joints (§2.5 as approved) | (c) Cosserat rod elements (the hair paper's solver) |
|---|---|---|---|
| Unknowns a segment | 3 (position) | 6 (position, rotation) | 3 solved (position) + a unit quaternion a segment that is updated, not solved: no angular inertia or velocity |
| Storage a segment today | particle slot (about 252 B of per-slot state) + one 160 B element | body slot (about 252 B) + one 160 B joint | particle slot + one 160 B rod element holding the quaternion, the rest turn and two stiffnesses |
| Rows a segment | 1 (+1 strain limit lane; +1 for a row two apart) | 3 (ball), + swing and twist limit rows | stretch-shear: 3 quadratic rows with a constant diagonal Hessian (k/l² I); bend-twist: none in the position solve, it acts in the orientation update |
| Colours (chain) | 3 measured (5 with rows two apart) | 3 measured | 3 for positions (as a); orientations in a pass of their own |
| Passes an iteration | particle primal per colour, dual | rigid primal per colour, dual | particle primal per colour, dual, + one orientation pass (two if split by parity) |
| Collision shape | a sphere a particle: gaps where spacing exceeds 2r | a capsule a segment, capsule against capsule too | as (a), unless a segment contact is added (D8) |
| Twist | no | yes (limits only on the public API) | yes |
| Bending stiffness | only a spring two apart (no direction) | the solver's joints take a finite angular stiffness and a rest turn; `World.addJoint` does not expose the stiffness | yes, one stiffness for bend and twist |
| Rest curl | no (rest lengths cannot encode a helix's handedness) | with a rest turn a joint, once exposed | yes: a rest quaternion a joint |
| Anisotropic bending | no | no (one angular stiffness) | no in the paper (scalar stiffness; left as future work) |
| Cost at 204,800, nothing touching (§1, lowest sample) | about 10 ms | about 10 ms | not built; expected near (a) plus one cheap pass |
| Pushed by a bar, 400 ropes (§1) | 634 pairs, 3 colours | 3,070 pairs, 8 colours (ropes collide with ropes) | as (a) |
| Effort | none: PR B | small for ropes (expose angular stiffness); poor fit for hair | a CPU reference, one element type, one pass, a builder and a mesh: 5 to 6 PRs (§5) |

What Stable Cosserat Rods does, as read (§0):

- Positions on vertices, a unit quaternion on each segment. Stretch-shear energy
  `½ k_ss |(x₊ − x)/l − d₃(q)|²` (the segment should point along its frame's third axis and have its rest
  length); bend-twist energy `½ k_bt |q̄ᵢ qᵢ₊₁ − φ q⁰|²` against a rest quaternion `q⁰` per joint (the
  rest curl), φ = ±1 choosing the nearer pole.
- **The key step:** rotational inertia is dropped (thin rods), so orientations are quasi-static. Each
  segment's quaternion then has a closed form given its two vertices and its neighbours' quaternions
  (their Eq. 18 with λ ≈ |v| + |b|, then a normalisation), which cannot fail the way a Newton step on a
  quaternion can. One time step is N rounds of: every vertex (VBD, orientations fixed), then every
  segment (closed form, positions fixed).
- With orientations fixed the stretch-shear energy is quadratic in positions, so a vertex's Hessian is
  `k_ss/l²` times the identity for each segment it ends (their Eq. 29): the position pass is as cheap as
  a spring chain's.
- **Why not solve orientations as block unknowns** (which is what a 6-DOF rod block with rod elements
  would do): the paper measures VBD on the full Cosserat energy failing to hold the unit-quaternion
  constraint, needing a linearised constraint, double precision and a positive-definite projection to
  stay stable, and costing 2 to 18 times more an iteration; its local Hessian is indefinite once a
  segment's stretch passes `2N k̃_bt / (k̃_ss l₀)`. Our GPU is f32.
- Reported: 4 iterations a step for most scenes, 8 for hair; **steps of 1 ms, 34 a 30 Hz frame**; hair of
  1,464,704 vertices (32 a strand) in 7.0 ms a frame on an RTX 3090 **excluding collisions**, which hair
  handles apart through a background Eulerian grid; on the GPU, Jacobi updates with positions and
  orientations in separate passes, a strand's 32 vertices in shared memory. Contacts elsewhere are a
  barrier energy between segments. Stated limits: scalar stiffness only; motors unclear under the
  quasi-static assumption; sag-free initialisation may not carry over to the approximate λ.

Two things in that list do not carry over as they stand. **Step rate:** the paper takes 34 steps of 4 to
8 iterations a frame; our pages take 2 steps of 10. Whether the closed-form update holds stiff hair at
1/120 is unmeasured and is the first thing the CPU reference must answer (slice R3). **Storage:** at
about 412 B a segment in today's records, the paper's 1.4 million vertices would be about 600 MB;
100,000 segments are 41 MB. Simulating every strand at that scale needs the compact record
DEFORMABLES_DESIGN §2.1 and §3.1 deferred; guide strands (§4) do not.

## 4. Hair specifics to plan for (nothing here is built)

- **Rest curl.** One rest quaternion a joint, computed when strands are added from the groom's polyline
  (a frame carried along it without twist). Hair then sags under its own weight from the groomed shape;
  the paper names sag-free initialisation as open for its approximate update. First demo: accept the
  sag and report it.
- **Roots on a skinned scalp.** Position exists: skinned pins (`world.attach` with a `Skin`,
  `SkeletonBinding.pin`) hold a particle at a blend of bones with no readback. Missing: the root
  segment's *frame* must follow the scalp too, or a curl spins freely about its root. That is the
  blended bone rotation written into the root's rod element by the targets pre-pass, which already
  writes joint records (slice R5).
- **Strand against strand.** Vertex-against-vertex particle contact exists (`setSelfCollision`) and is
  priced for cloth: 1.44 to 1.95 times the step on a crumpled sheet, with more colours. Dense hair is
  worse than a crumpled sheet, and the paper itself keeps hair contact out of its solver. Planned
  instead: (1) guide strands with interpolated children give volume for free; (2) later, a density grid
  that pushes particles down its gradient as an external acceleration, in a pass and layout of its own
  like the targets pass (so no binding in the solve).
- **Hair against the body.** Capsule proxies from `bindSkeleton` and speculative particle contacts
  exist; particles collide as spheres, so a strand's segments can straddle a thin proxy (fingers, ears).
- **Guide strands and interpolation.** Simulate a few thousand guides; draw 10 to 50 children each,
  placed in the vertex shader from two or three guides' particle slots with fixed weights, as
  `ClothMesh` reads a vertex's ring from slots.
- **Rendering without readback.** PR B's page draws every rope as a camera-facing ribbon whose vertices
  read their particle's slot and its two neighbours' from the body buffer. Hair adds a spline through
  four slots, the children above, and a hair shading model (not planned here).

## 5. Slice plan

Each slice is one PR with `pnpm check`, a page or a script at scale, and bounds stated before the first run.

| Slice | Scope | Acceptance beyond the gate |
|---|---|---|
| **R1** (PR B, in review) | `examples/rope-field`: thousands of particle ropes, thrown balls and a sweeping bar, ribbons from the body buffer; public API only | Stretch under own weight within a stated fraction; none lost; comes to rest; finite; step cost against segment count recorded |
| R2 | `world.addStrands` (polylines to particles, distance rows, optional row two apart, pins) and `StrandMesh` (R1's ribbon as a library mesh); particle damping if decision 8 is yes. Host and drawing only | A World without it compiles and writes what it did; the rope field rebuilt on it steps bit for bit as R1 |
| R3 | CPU reference rod element in `src/avbd3d/ref/` (opt-in; oracle unchanged): the closed-form orientation update and the stretch-shear rows | A cantilever's tip deflection against beam theory; a twisted root turns the tip; a helix at rest stays at rest; unit-quaternion error; **the same at dt 1/120 with 10 iterations as at the paper's 1 ms**, or the gap reported |
| R4 | `T_ROD` on the GPU and the orientation pass (decision 3), validated against R3 by single steps | Parity within f32; no layout over 8 storage buffers; rope field with a stiffness control at 100,000 segments, step cost at most 1.5 times R1's |
| R5 | Root frames from targets and skins; rest curl from polylines; a procedural groom (straight, wavy, curly) on a moving head | Roots within 1 mm of the scalp; rest shape error and sag reported; finite through a head shake at a stated speed; 5,000 guides of 24 segments |
| R6 | Interpolated children and splines in `StrandMesh` | Weights and slots checked on the CPU; 100,000 drawn strands; not viewed here |
| R7 | Hair on a skeleton: `bindSkeleton` proxies, speculative contacts; a crowd of heads or one character | No particle deeper than the margin in a proxy; cost against head count |
| R8 (decision 6) | Volume: a density grid's repulsion | Hair volume against no repulsion; cost |

R2 and R3 can run in parallel. Validation against Cem Yuksel's `.hair` models (fetched by a local script,
never committed or hosted) belongs to R5 and R6.

## 6. Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| 1 | Representation for ropes | **Particles with distance rows** (a), strain-limited at 2e4 N/m by default and hard as an option: equal to jointed capsules in a hanging chain in stretch and (within noise) in cost, a fifth of their contact pairs and 3 colours against 8 when pushed, one `addParticles` and one `addDistanceConstraints` call for a whole field, and what cloth already uses. Jointed capsules (b) stay what they are today, for a few thick ropes and chains that need segment collision, rope against rope, or twist limits |
| 2 | Representation for hair | **(c): particles plus a rod element holding the segment's orientation, updated in closed form** as in Stable Cosserat Rods. **This amends DEFORMABLES_DESIGN §2.5 and the D4 row of its §3.5**, which make the segment a rigid block. Reasons: the paper reports solving orientations as block unknowns unstable in single precision; (b) puts every segment in the broadphase against every other, which is the strand contact decision 6 keeps out; (c)'s position pass is the particle solve we have. Recheck against the hair paper once it can be read |
| 3 | Where a segment's orientation lives | **In the rod element's record in the joint table** (it has room: quaternion, rest turn, two stiffnesses), updated by one pass an iteration beside the dual update, even and odd segments in turn so no thread reads a quaternion another is writing. No new buffer and no binding in the solve or topology layouts |
| 4 | Stretch in a rod | **Keep today's distance row for stretch (hard, or strain-limited), and give the rod element shear and bend-twist only**, so inextensibility is AVBD's hard row and not a large finite stiffness. This is my reading of "AVBD for hard constraints"; unverified against the hair paper |
| 5 | Guide strands or every strand | **Guides: 2,000 to 10,000 of 16 to 32 segments (at most about 150,000 particles, inside §1's measured range), 10 to 50 drawn children each.** Every strand at the paper's scale waits for a compact record (about 600 MB in today's) and is not proposed |
| 6 | Strand against strand in the first hair demo | **No.** Hair against body proxies only. Volume comes from the interpolated children; a density grid is slice R8, decided after the first demo is seen |
| 7 | Roots | **A skinned pin for the root particle and the blended bone rotation for the root segment's frame**, written by the targets pre-pass |
| 8 | Damping for particles | **Add a `damping` option to `addParticles`** (velocity damping, as rigid bodies have) in R2. Without it nothing brings a swinging rope or strand to rest. Whether the per-slot record the solver already has applies to particles as DEFORMABLES_DESIGN §2.2 says must be checked first |
| 9 | Long ropes | **Document the limit, do not chase it:** at 10 iterations hold ropes to about 64 segments, or raise `particleIterations` (40 held a 256-segment rope to 1.7 to 3.5%). A faster way to carry load along a chain (a strand-ordered sweep, or tethers to the pin as cloth has) is a later measurement, not a slice here |
| 10 | Step rate for hair | **Decide after R3 measures it.** The paper runs 34 steps of 1 ms a frame; whether 2 steps of 10 iterations hold stiff curls is unknown |

## 7. What I could not determine

- Anything in the hair paper beyond its title, authors, venue and reference list (§0).
- Whether the closed-form orientation update is stable at 1/120 s, and how stiff a curl it holds at 10
  iterations (R3).
- Thin capsules in contact, under twist or with angular stiffness; any rope against rope.
- A step cost: every time here is under load heavy enough to hide the differences (§1), and only on the
  M4 Max. Particles against capsules without contact is undecided by time.
- The paper's figures, and its equations beyond what the text extraction preserved.

## 8. Hair: guide strands against a hair mesh, evaluation plan (2026-12-08, STE-3657)

Status: **plan, fixed before any measurement.** Owner's direction, 2026-12-08: for the hair decisions, try
several approaches and pick the one the evidence favours. This section defines the two arms, one shared scene,
the metrics and the decision rule. It does not change §6. Decisions 2, 5 and 6 stand as written until the owner
rules on the results. The open question this section adds to them:

> **Open question (2026-12-08).** Should hair be simulated as guide strands with interpolated children (§6
> decisions 2, 5 and 6), or as a hair mesh: Stable Cosserat Rods along the mesh's extruded bundles, with
> lateral connections and volume forces between them and strands generated inside the bundles? Or a hybrid of
> the two?

### 8.1 Sources read for this section

§0 said the hair paper had not been read. It has been read now, and §0 is left as it was.

- **Game-Ready Hair in Minutes! Hair Mesh Modeling with Physics** (Yuksel and Youksell, SIGGRAPH 2026
  Real-Time Live!; [public PDF](https://www.cemyuksel.com/research/papers/Game_Ready_Hair_in_Minutes-Hair_Mesh_Modeling_with_Physics-SIGGRAPH_2026_RTL.pdf)).
  Read in full as text extracted from the public PDF. Licence: CC BY-NC-ND 4.0. It is cited here, not adapted.
  What it says about simulation (its §4, §5):
  - A hair mesh is a volume made by extruding a scalp mesh's polygons in layers. Each extruded polygon is a
    *bundle*, and strands are generated inside the bundles. With hair meshes, strands are generated at render
    time and never stored (citing Bhokare et al. 2024).
  - "Instead of guide hairs, the Hair Mesh extrusions are simulated with hair dynamics." The simulation is
    "based on Stable Cosserat Rods [Hsu et al. 2025] with additional lateral connections and volumetric forces
    [Wu and Yuksel 2016]. Hard constraints (such as collisions) are handled with Augmented Vertex Block
    Descent."
  - Four claims against guides: no per-strand storage (guides store weights and indices for every strand
    vertex); styling details survive large deformation because they are defined inside the volume; hair-hair
    interaction comes from the mesh's connections, not strand collisions; and the original style is recovered
    after extreme deformation, where guides "quickly deviate from the initial shape … never to return".
  - **No sag:** the mesh is modelled while the simulation runs under gravity, so "the modeled state of the Hair
    Mesh already contains the internal forces that preserve the modeled shape". This comes from the modelling
    workflow: the starting state is an equilibrium. It does not come from the solver. Otherwise the paper
    points to sag-free initialisation (Hsu et al. 2022).
  - Curly hair is made bouncier by lowering the longitudinal stretch stiffness. So in that system stretch along a
    bundle is a finite stiffness, not a hard row. (Compare §6 decision 4.)
  - No equations, stiffness values, counts or timings are given.
- **Real-Time Hair Mesh Simulation** (Wu and Yuksel, I3D 2016; [public PDF](https://www.cemyuksel.com/research/hairmeshsim/HairMeshSim.pdf)).
  Read in full as extracted text. It is the source of the lateral and volume forces:
  - Baraff and Witkin cloth forces on the hair mesh's edges ("forces along the horizontal edges"), implicit
    Euler, modified conjugate gradients.
  - A volume force on tetrahedra, `C = ⅙ e₁·(e₂ × e₃) − V₀` with `fᵢ = −k ∂C/∂xᵢ C`. It recovers from flattened
    and inverted tets. Each prism gets *partially overlapping* tets at all of its corners (eight for a
    rectangular prism), so the force is symmetric.
  - Collisions are tested on the mesh's outer vertices. A position correction is followed by a deformation
    minimisation over the mesh's edges.
  - 215 to 2,305 hair-mesh vertices at 4.8 to 36 ms a frame on one CPU thread (2016). Stated limit: the mesh
    topology is fixed, so bundles cannot split.
- **Stable Cosserat Rods** (§0): now read in full from the public PDF's text, equations included. The rod
  element below follows its Eqs. 1–5, 15–18, 22, 28, 29 and Algorithm 2, with the approximate λ.
- **Licences and patents:**
  - The YarnBall repository (the paper's GPU code) is **GPL-3.0**. It was not read, and nothing from it is used.
  - The hair-mesh simulation project page
    ([cemyuksel.com/research/hairmeshsim](https://www.cemyuksel.com/research/hairmeshsim/)) states that "the
    hair meshes method has been protected with US and International patents". It asks research users to
    contact the author. No author was contacted.
  - **This is a gate on arm (B) for the owner (§8.7):** nothing from arm (B) goes into `src/lib` or a release
    before the owner decides.

### 8.2 The two arms

Both arms use the same rod element: particles plus a Cosserat rod element that holds each segment's orientation,
updated in closed form between position iterations (the shared foundation, R3 and R4 of §5 merged into one opt-in
element). Both use AVBD's hard rows for stretch and for contacts with the body. Both use the same particles,
contact radius, time step and iterations. They differ in three things: what the simulated curves are, what
connects them, and how drawn strands are made from them.

| | (A) Guide strands (§6 decisions 2, 5, 6) | (B) Hair mesh (the 2026 paper's system, as read) |
|---|---|---|
| Simulated curves | G guides, each a strand from a scalp root | The hair mesh's vertex columns: one rod per scalp-mesh vertex, along its extrusion |
| Along a curve | Hard distance rows (stretch), rod elements (shear, bend, twist) | The same |
| Between curves | Nothing (§6 decision 6) | Lateral connections: soft distance rows on every edge and both diagonals of each layer's quads. Volume: eight overlapping corner tets a prism (Wu and Yuksel 2016), as `addTets` elements with a small μ so they resist volume change mostly |
| Roots | Root particle attached to the head; root segment's frame parented to the head | The same for every root-layer vertex |
| Drawn strands | V children: each root sampled on the scalp, positions blended from its three nearest guides with fixed weights, plus its root offset turned with the head | V strands, each at fixed (u, v) in a scalp face, interpolated bilinearly over the face's four columns at each layer. Nothing stored per strand |
| Per-strand data | 3 indices + 3 weights + 1 offset a child (36 B) | None (a count a face) |

The **hybrid (H)** is measured only if the decision rule (§8.6) calls for it. H is arm A's guides plus arm B's
lateral connections: soft distance rows at every layer between each guide and its three nearest guides by root,
with no tets. It is a connected-guides model (Chang, Jin and Yu 2002 linked neighbouring guides). It is not a
hair mesh.

Arm B builds only what the two papers describe and what this repository already has. Rods are the new element;
lateral rows are `addDistanceConstraints`; volume elements are `addTets`. Two things it does not reproduce: Wu
and Yuksel's collision deformation minimisation, and the modelling tool. Where arm B uses `addTets` (Stable
Neo-Hookean) in place of their volume force, that is a substitution, and the report says so.

### 8.3 The shared scene: a head shake

Fixed 2026-12-08. SI units, y up, gravity 9.81 m/s², dt 1/120 s, 10 iterations (rigid and particle). Run on the
public `World` API, headless Dawn, M4 Max.

**Body proxies.** Kinematic bodies moved by `moveTo` every step:
- a head sphere, radius 0.10 m, centre (0, 1.60, 0);
- a neck capsule, radius 0.05 m, from (0, 1.30, 0) to (0, 1.52, 0);
- a shoulder capsule, radius 0.07 m, from (−0.18, 1.25, 0) to (0.18, 1.25, 0), which stays still.

Head and neck turn together about the pivot (0, 1.45, 0).

**The groom.** It is the same in both arms; only its sampling differs.
- Hair length L = 0.30 m, 24 segments of 1.25 cm.
- Scalp patch: polar angle θ from +y in [0.20, 1.25] rad, azimuth ψ from −z (the back) in [−150°, 150°]. The
  face, towards +z, is bare.
- A strand from root (θ₀, ψ₀) does three things:
  1. It leaves along the normal, out to radius R + h(θ₀), with R = 0.10 m and
     h = 4 mm + 36 mm·(1.25 − θ₀)/1.05. So hair from higher roots lies further out, which gives the hair
     mesh's layers their thickness.
  2. It follows the meridian on that sphere down to the equator.
  3. It hangs straight down for the rest of L.
- Vertices are spaced 1.25 cm along this path.
- Every strand starts outside every proxy: a vertex at least 4 mm outside the head sphere, and at least 1 cm
  above the shoulders.

**Amount of hair.** V = 20,000 drawn strands. Total hair mass 0.030 kg in both arms: arm A splits it equally
among guides; arm B splits it among columns by scalp area.

**Starting material.**
- Bending: k̃_bt = n·EI, with EI = 3.5e-9 N·m² for one hair (E 3 GPa, radius 35 µm) and n the number of drawn
  strands a curve stands for.
- Shear: k̃_ss = n·GA, with GA = 3.8 N.
- Particle contact radius: 3 mm.
- B's lateral stiffness and tet λ have no physical source. They start at values chosen so their per-vertex
  Hessian equals the bending element's, and are then tuned (§8.5).

**Timeline (10 s).**
- 0–3 s: the head is still. This is the settling the sag metric reads.
- 3–5 s: yaw ±45° about the vertical at 1.5 Hz.
- 5–6 s: pitch ±20° about the pivot's x axis at 1 Hz.
- 6–10 s: still again.

Each motion has a sin² envelope of 0.25 s at each end, so the pose returns to the identity exactly at 5 s and at
6 s.

**Sizes run.**
- A at G = 2,000 guides (10 children each) and G = 5,000 (4 each).
- B at 8 × 24 = 192 columns and at 16 × 48 = 768 columns. Columns are spaced evenly in θ₀ and ψ₀. Strands go to
  faces by area.
- The smaller of each pair is the size that answers the metrics. The larger is for cost against size.

### 8.4 Metrics

The metrics are fixed here, before any run. Each is computed by the arm's script from readbacks, never from a page.

**M1. ms a step**
- Wall clock during the shake (steps 360–719), with `onSubmittedWorkDone` after every 10 steps. One sample is
  the time of 10 steps over 10.
- At least 5 runs, each from a new World. Samples from all runs are pooled: median and p95, plus each run's
  median.
- Timing only while holding the GPU quiet lock (wait while the lock file exists, create it, remove it after the
  run), and only with no other `node` process using the GPU.
- Load average is recorded before and after.
- Reported at V = 20,000 for both arms, at both sizes. The child or strand generation for drawing is not timed
  here (it is a vertex shader's work, and no page is opened).

**M2. GPU memory.** Bytes of every GPU buffer the World holds after the first step, counted by wrapping the
device's `createBuffer` and `destroy` in the script. Plus the per-strand drawing data the arm needs: A 36 B a
child, B 4 B a face. Both are reported.

**M3. f32 stability over a long run.** 5 minutes simulated (36,000 steps): the 10 s timeline 30 times over. Read
every 1 s. It passes if all of these hold:
- every position is finite, and no vertex is ever more than 1 m from the head's centre;
- no segment is ever more than 2% longer than its rest length;
- every rod quaternion's |q| − 1 stays within 1e-4;
- after the last 4 s hold, the fastest vertex is below 0.05 m/s.

**M4. Sag at start.**
- From the authored groom as rest (naive start), at 3 s: the mean and largest vertex displacement, and the tips'
  mean drop in y.
- Also the "settled start" that arm B's paper describes: settle 3 s, take that state as the start, and measure
  the creep over the next 3 s. This is reported for both arms, because it is a workflow both can use.

**M5. Style preservation.** Displacement at 10 s from the shape at 3 s (the settled shape just before the shake),
as RMS and largest, in mm and in % of L. Two sets of points:
- the simulated vertices;
- drawn-strand sample points: 1,000 drawn strands chosen evenly, every 4th vertex of each.

**M6. Penetration into body proxies.** Over the 10 s run, read every 5 steps, the largest and 99th percentile
depth:
- of simulated vertices: centre inside proxy radius + 3 mm;
- of drawn-strand sample points (as M5): inside the proxy radius.

**M7. Strand or bundle interpenetration.**
- Layer-order inversions: for every pair of neighbouring curves, and at each vertex k of the pair, the
  separation's dot product with its value at 3 s is below 0. The pair has crossed.
  - Neighbouring in A: each guide's 6 nearest guides by root.
  - Neighbouring in B: columns that share a mesh edge.
- Reported as the fraction of (pair, k) inverted at 5 s (peak motion) and at 10 s.
- For B also: tets whose signed volume is below 0, at 5 s and 10 s.

**M8. Parameter-tuning effort.** For each arm:
- the number of parameters it needs that §8.3 does not fix;
- the number of tries until it passes the gates of §8.6, with each try logged (what changed, and why);
- a cap of 10 tries an arm. An arm that does not pass in 10 is reported as not passing.

### 8.5 What is held equal, and the tuning rule

- Held equal between arms: the time step, iterations, gravity, proxies, timeline, groom path, hair length,
  segment length, total mass, contact radius, and the per-hair material that k̃_bt and k̃_ss scale from.
- Tuning may change only an arm's own parameters:
  - A: the bending and shear scale;
  - B: the same, plus the lateral stiffness and the tet λ and μ;
  - H: the lateral stiffness.
- All tuning is done on the small size and is frozen before M1 to M7 are taken. Every metric for an arm is read
  from one frozen parameter set. Timing runs happen after tuning.

### 8.6 Gates and the decision rule

**Gates.** All three must hold for an arm to be recommended for the first hair demo:
- G1: M3 passes.
- G2: at V = 20,000 on the small size, the M1 median is at most 4.0 ms and the p95 at most 8.3 ms, on the M4
  Max. This is half and all of a 120 Hz step, leaving the M1 and GTX 1080 their margin. Those runs are still
  owed.
- G3: the M6 99th percentile for simulated vertices is at most 3 mm (one contact radius).

**Rule.** Applied when both arms pass:
1. Four quality metrics are compared: M4 (naive mean sag), M5 (drawn-strand RMS drift), M6 (drawn-strand 99th
   percentile depth) and M7 (inversions at 5 s).
   - An arm *wins* a metric when it is better by at least 25% relative and at least 1 mm. For M7 the absolute
     margin is 1 percentage point.
   - Cost (M1 median) and memory (M2 total) are won at 20%.
2. If one arm wins more of the four quality metrics than the other, it is recommended. The exception is if it
   loses cost or memory by more than 2×. Then the hybrid H is measured and recommended if it wins at least 3 of
   the 4 quality metrics against the loser and costs no more than 1.5× the cheaper arm. Otherwise the trade is
   reported with no recommendation.
3. If the quality metrics split evenly, H is measured. It is recommended if it wins at least 3 of 4 against both
   arms. Otherwise the cheaper arm (M1) is recommended.
4. If only one arm passes the gates, it is recommended. If neither passes, nothing is recommended, and what
   failed is reported.
5. M8 does not score. It breaks a tie that rules 1 to 3 leave: fewer tries wins.
6. A recommendation that includes arm B, or anything taken from it beyond the shared rod element, is conditional
   on the owner's decision on the patent notice in §8.1. H is a connected-guides model and is described as such;
   whether that notice reaches it is not assessed here.

### 8.7 What this section does not decide

- §6 is unchanged. The lead and the owner decide what changes after the report.
- The results go in §8.8, added by the PR that measures them.
- The patent notice (§8.1) is for the owner. Until then arm B is a measurement script only.
- Drawing (children or bundle strands in a vertex shader) is not built or timed. Only the data each needs is
  counted.

### 8.8 Results (2026-12-08)

Source: branch `ste-3657-hair-eval`, stacked on the rod element (`ste-3657-rod-element`, PR #417) with this plan
(PR #412) merged in. Script `scripts/hair-eval.ts`; every run's JSON in `docs/measurements/hair-eval-2026-12-08/`.
Headless Dawn on the **M4 Max only**. Nothing here is a claim for the M1 or the GTX 1080. Arm B is a measurement
script only (§8.7). H was not measured: the rule did not reach it (below).

**Outcome under §8.6: neither arm passes the gates, so nothing is recommended (rule 4).** Both fail G1 (M3) on
every try. They stay finite with unit quaternions, but no try keeps stretch within 2% or settles below 0.05 m/s
after the final hold. What failed, and why, is below; so are the quality numbers, which do not score here.

#### Deviations from §8.3, held equal between the arms

Two World settings that §8.3 left unset turned out to decide metrics, whatever the arm. Both were found on the
first tries and then held fixed for both arms. Of the runs that show them, A at shear ×1e-5 is kept as JSON
(`…-default-margin.json`); the others are quoted from the script's printed output.
- **Rest start: `startAtRest: 'rigid'`.** The World default starts any particle slower than 0.1 m/s from where it
  was. That holds released hair up: arm B's first try sagged 0.006 mm in 3 s; with `'rigid'`, 0.23 mm.
- **Particle contact margin: `particleMarginFraction: 0.25`.** At the default, a particle–body contact rests the
  method's 1 cm `COLLISION_MARGIN` deep. Every resting vertex then reads about 10 mm against G3's 3 mm in both arms.
  This was confirmed with plain strands, no rods, at 100 and 2,000 guides: 9.9 mm in each. With 0.25 a contact rests
  at most 0.75 mm deep.

#### Results at the frozen parameters (every scale 1: the §8.3 starting material; JSON dates are UTC)

| Metric | A, 2,000 guides | B, 8 × 24 columns | Better by the rule |
|---|---|---|---|
| G1 / M3 (36,000 steps): finite, ‖q‖ error | yes, 1.5e-7 | yes, 1.5e-7 | |
| M3 largest stretch (≤ 2%) | 6.2% **fail** | 9.9% **fail** | |
| M3 fastest after the last 4 s hold (< 0.05 m/s) | 0.44 m/s **fail** | 0.39 m/s **fail** | |
| G2 / M1 ms a step, V = 20,000 (≤ 4.0 median, ≤ 8.3 p95) | 2.97 median, 3.30 p95: pass | not measured (below) | |
| G3 / M6 sim-vertex p99 depth (≤ 3 mm) | 0.72 mm: pass | 2.82 mm: pass | |
| M2 GPU bytes + drawing data | 207.7 MB + 0.72 MB = 208.4 MB | 40.2 MB + 644 B = 40.2 MB | **B** (5.2× less) |
| M4 naive sag at 3 s: mean (max), tip drop | 0.00005 mm (0.006), 0 | 0.23 mm (0.40), 0.16 mm | tie (< 1 mm apart) |
| M4 settled start: creep in 3 s, mean (max) | 0.00004 mm (0.006) | 0.23 mm (0.40) | |
| M5 drift at 10 s against 3 s, drawn RMS (max) | 98.7 mm (296), 32.9% of L | 35.0 mm (79), 11.7% of L | **B** |
| M5 sim-vertex RMS (max) | 97.0 mm (306) | 39.8 mm (85) | |
| M6 drawn p99 (max) | 0 (23.1 mm) | 0 (3.6 mm) | tie |
| M7 layer inversions at 5 s, at 10 s | 19.3%, 26.8% | 0.15%, 0.01% | **B** |
| M7 inverted tets at 5 s, at 10 s (of 30,912) | – | 3,130, 3,195 | |
| M8 tries (cap 10) | 3, none passing | 3, none passing | |

Large sizes, M2 only:
- A at 5,000 guides (125,000 particles): 493.7 MB.
- B at 16 × 48 columns (19,200 particles, 69,168 lateral rows, 135,360 tets): 158.3 MB.

A's one M1 run at 5,000 guides was disturbed by another worker's bench. Its run medians spread from 11 to 66 ms, so it
is set aside. M1 at the large sizes was not measured.

#### Why the gates failed

- **At the physical shear stiffness the frames lock the positions.** k̃_ss = n·3.8 N gives each particle a
  stretch-shear stiffness k_ss/l² of about 3,000 N/m. Its inertia m/h² is about 0.09 N/m. Each iteration therefore
  moves a particle only a tiny fraction of the way gravity asks. The hair neither sags (M4 ≈ 0 in A) nor returns
  after the shake: A's style drift is 99 mm RMS, and it is not the hair recovering slowly. This is §FINDINGS'
  10-iteration convergence finding at its extreme. With shear ×1e-3 the hair moves (A sags 29 mm, B 10 mm), but
  M3's stretch gets worse (A 19%, B 9.3%).
- **Stretch runs along the whole strand, not only at the pinned root.** B's largest stretch is at segments 4 to 9
  (9.6 to 9.9%) and falls to 1.2% at the tip. The hard distance rows are not converged at 10 iterations under the
  shake's loads, in either arm.
- **Nothing in the scene dissipates.** §8.3 has no damping. Neither arm's tunable parameters (§8.5) can add any.
  So the tips are still swinging at about 0.4 m/s 4 s after the head stops, on every try. A damping sensitivity
  (2 /s on the particles, held equal; it changes §8.3, so it does not score) is below.

#### Tuning log (M8, §8.5; on the small size)

Each try is a full gate check (quality run for G3, M3 for G1). Tries made before the two World settings were fixed
are listed but not counted.
- **Not counted** (default margin and rest start):
  - A: scales 1, shear ×1e-3 and shear ×1e-5 all read about 9 mm at G3. The diagnosis then found the margin.
  - B: scales 1 read 3.05 mm at G3 at the default rest start, 3.48 mm at `'rigid'`.
- **A** (bend, shear):
  1. ×1, ×1: G3 pass (0.72 mm); G1 fail (6.2%, 0.44 m/s).
  2. ×1, ×1e-3: G1 fail (19%, 0.35 m/s). Its quality run: G3 1.08 mm.
  3. ×10, ×1: G1 fail (6.1%, 0.43 m/s).
- **B** (bend, shear, lateral, volume):
  1. all ×1: G3 pass (2.82 mm); G1 fail (9.9%, 0.39 m/s).
  2. shear ×1e-3: G1 fail (9.3%, 1.09 m/s). Its quality run: G3 0.54 mm.
  3. lateral ×10, volume ×10: G1 fail (11.3%, 0.44 m/s).

Tuning stopped at 3 tries an arm, short of the cap. The failure is shared and comes from outside the tunable
parameters (no dissipation; stretch rows not converged at 10 iterations), so more tries of the same parameters
would not test anything new. The parameters were frozen at scale 1 for the table.

#### Non-scoring: what the quality metrics say

The rule does not score these, because no arm passed. They are reported because they point the same way under
both shear settings:
- **At scale 1:** B is better on M5 (35 against 99 mm drawn RMS) and M7 (0.15% against 19.3% inversions). M4 and
  M6 tie.
- **At shear ×1e-3**, where the hair moves:

  | Metric | A | B | Better |
  |---|---|---|---|
  | M4 sag (mean) | 28.6 mm | 10.3 mm | B |
  | M5 drawn RMS | 13.6 mm | 25.5 mm | A |
  | M6 drawn p99 | 3.7 mm | 0 | B |
  | M7 inversions at 5 s | 39.6% | 0.73% | B |

  B also keeps 636 of its 30,912 tets inverted at 5 s and 192 at 10 s.
- **Cost:** A at 2,000 guides (50,000 particles) takes 2.97 ms a step (median). B at 8 × 24 has 4,800 particles but
  16,176 lateral rows and 30,912 four-particle tets; its time was not measured. Memory is measured: B holds 5.2×
  less GPU memory than A at the small sizes and 3.1× less at the large ones.
- **Damping sensitivity** (2 /s on every particle, both arms, scale 1; this changes §8.3, so it does not score):
  - A: M3 nearly passes, with stretch 2.20% (limit 2%) and 0.009 m/s at the end.
  - B: still fails M3, with stretch 4.55% and 0.24 m/s.
  - Quality with damping:

    | Metric | A | B |
    |---|---|---|
    | M5 drawn RMS | 39.1 mm | 11.5 mm |
    | M7 inversions at 5 s | 5.2% | 0 |
    | M6 sim p99 | 0.62 mm | 1.76 mm |
    | M4 naive sag | 0 | 0.14 mm |

    B's inverted tets: 1,684 at 5 s, 157 at 10 s.

  With damping, then, A is closer to G1 and B keeps the better style and layer order.

#### What could not be determined

- Whether either arm passes G1 with the scene's damping and iteration count changed. Both are §8.3 settings, so a
  change belongs to the owner and lead, not to arm tuning. The damping sensitivity above is a first look only.
- M1 for arm B at both sizes, and for A at 5,000 guides. The timing runs waited about 6 hours (19:40 to 01:40 UTC)
  for the quiet lock and a GPU with no other node process. Other workers' runs held one or the other almost
  throughout. G2 for B is therefore undetermined. It cannot change the outcome above, which G1 decides.
- H, the M1 and GTX 1080 numbers, and anything about drawing cost.
- How far arm B departs from the paper's system. These are substitutions, as §8.2 said:
  - Stable Neo-Hookean tets in place of Wu and Yuksel's volume force;
  - no deformation minimisation after collisions;
  - a hair mesh made from this scene's groom, not from their modelling tool.

  Its tet inversions may come from the first of these.

### 8.9 Scene damping approved; viewer page (2026-12-10)

**Damping is approved for the scene.** The owner approved it on 2026-12-10: 2 /s of particle damping
(`ParticleOptions.damping`) on every particle, in both arms. This is the value of §8.8's unscored sensitivity.

**The rerun is pending.** No metric has been rerun with damping. The owner first reviews the hair as it is, on the
viewer page below. Until a rerun is made and reported:
- §8.8's results stand as measured, with no damping;
- the outcome under §8.6 is unchanged.

**The defaults still reproduce §8.8.** The scene is now `examples/hair-eval-scene.ts`, moved unchanged out of
`scripts/hair-eval.ts`. It holds the proxies, the groom, the timeline and the arms' builders. Its damping setting:
- `HairEvalSpec.damping`, default 0, so the committed JSON reproduces;
- the approved value is `APPROVED_DAMPING` (2 /s);
- the script takes `--damped` for the approved value, or `--damping <rate>` for any other.

The library is not changed. The rod element stays opt-in.

**Viewer page.** `examples/hair-eval.html` shows this scene live through the same builder, under `pnpm dev`. It is
reached by URL only (`/examples/hair-eval.html`): it is not in the gallery or the Vite build, because hair is v0.6
work and arm B is for the owner's review (§8.7). Its controls:
- arm A, arm B, or both side by side;
- small or large size;
- damping off (the scored scene) or on;
- pause and restart.

It shows M3's stretch and settle speed live, and a step time taken by M1's method. These are browser readings, not
measurements. The lead checked the page in a browser on 2026-12-10 (Apple metal-3, 120 Hz): it renders correctly.

### 8.10 The viewer's hair look: render-time strands, shading, cage, head (2026-12-10)

Viewer-only work on branch `ste-3657-hair-look`, stacked on the viewer (§8.9). Nothing here changes the library,
the scored builder or a default. `scripts/hair-eval.ts` measures exactly what §8.8 measured. The owner's bar is the
look of Cem Yuksel's public hair-mesh rendering demo. That demo was described to us, not copied. Everything below is
written from the published papers:
- Yuksel et al. 2009 (Hair Meshes), Yuksel and Youksell 2026, Wu and Yuksel 2016;
- Marschner et al. 2003, Zinke et al. 2008 (dual scattering), Yuksel and Keyser 2008 (deep opacity maps).

**Not checked in a browser by this section's author** (the lead looked at the page on 2026-12-10; §8.11). No screenshot was taken on the dev machine. The shaders compile and run with
no GPU error on headless Dawn (M4 Max, Metal), through three's WebGPURenderer drawing to offscreen targets.

**What was added** (`examples/hair-look-*.ts`, wired into `examples/hair-eval.ts`):
- **Render-time strands, both arms.** 1,000–50,000 strands an arm (default 20,000), 32 points each, drawn as 1-px lines
  (default) or camera-facing ribbons. Each is made in the vertex shader from the particle buffer, with no readback and
  no CPU work per strand. Its instance number is hashed:
  - **B:** a root even by area on the scalp patch. That picks a face of the column grid and (u, v) in it; the points
    blend the face's four columns bilinearly (Yuksel et al. 2009). Nothing is stored per strand.
  - **A:** a triangle of neighbouring guides (built once from the scene's neighbour pairs) with random barycentric
    weights. The root's offset onto the scalp turns with the head, as the scored `draw()` turns it. That is one list of
    triangles, not weights per strand.
  - Along a strand, the blend is a Catmull–Rom curve through the 25 layers: 16 particle reads a point.
- **Styling,** each with a root→tip profile (amount · t^exponent):
  - clumping: towards a cell centre in the face (B), or towards the strongest guide (A);
  - curl: a helix about the strand;
  - frizz: a 32³ value-noise texture made at startup;
  - length variation.
- **Shading:** Marschner R, TT and TRT longitudinal Gaussians with this page's own analytic azimuthal terms. Multiple
  scattering follows Zinke 2008's Figure 6: F_direct plus F_scatter, with f_back built from A_b, Δ_b and σ_b (their
  Eqs. 11–17). It uses ā_f and ā_b integrated numerically at startup from the same azimuthal terms, and N^G (Eq. 25).
  - Simplification: each of these is one number per channel, averaged over θ, not Zinke's tables.
  - Four colour presets: black, brown, auburn, blonde. Each is a fibre's transmittance per channel.
  - A root-to-tip pigment gradient, and ACES tone mapping in the material.
- **Shadows:** two 1024² maps drawn from the light each frame.
  - The first hair the light meets: 6,000 strands as 2.4 mm ribbons, so a 1 mm texel sees few gaps.
  - The head.
  - A fragment's n (the hairs between it and the light) is its depth behind the first hair × density. The direct
    fraction is (1 − coverage)^n. T_f = d_f ā_f^n. All are filtered over 4 texels.
  - The head is lit through the hair the same way, and self-shadowed by its own map.
- **Cage:** the simulated hair mesh's edges as a cyan wireframe, read from the particle buffer: every column, and each
  layer's edges between neighbouring columns. For arm A, the guide curves.
- **Head:** a procedural, sculpted head (a displaced sphere: brow, closed eyes, nose, lips, chin and jaw) on the head
  body's pose. The collision shapes are unchanged: the sphere and the capsules. Where the scored groom has roots, the
  drawn scalp stays within 0.0984 m, and where hair falls, within 0.099 m horizontally, so hair never passes into it.
- **Controls:**
  - hair: lines, ribbons, or the old line meshes;
  - strand count; shading on/off (flat colour, to compare); cage; head mesh;
  - colour preset; light azimuth;
  - the coarse hair mesh (B);
  - a folded panel of styling and shadow sliders: ribbon width, clump, clump exponent, clumps across a bundle, strands
    in clumps, curl radius, curl exponent, curl frequency, frizz, frizz exponent, length variation, shadow density.

**Is scored arm B a hair mesh?** Topologically, yes. Its root layer is the scalp patch's θ × ψ quads, extruded in 24
layers along the normal and then down. But every column is sampled at equal arc length. So layer k of a crown column is
still over the head while layer k of a nape column hangs below the ear. The layer quads shear along the hair, and each
"bundle" is a sliver whose layers run along the hair, not across it as in Yuksel and Youksell 2026 Figure 2a.

**The coarse hair mesh** (`examples/hair-look-mesh.ts`, the "Coarse hair mesh" control; URL `mesh=coarse`; unscored)
lays the columns out with aligned layers:
- layers 0–2: out along the normal, 38 mm at the crown to 8 mm at the nape (the outer bundles are the crown's);
- layers 2–8: over the head, every column reaching the equator at layer 8;
- layers 8–24: down 0.21 m, the same drop a layer for every column, flaring by 25 mm, so the falling layers are level
  cross-sections.

It goes through the scene's own builder: one optional field, `HairEvalSpec.grid` (default `GRIDS[size]`), plus its
groom passed as `start`. So rods, lateral rows and tets are made exactly as for arm B. Sizes:
- small: 5 × 12 columns, 1,500 particles, 8,448 tets;
- large: 6 × 16 columns, 2,400 particles.

**Measured** on headless Dawn, M4 Max, with an uncommitted harness (not in the repository). 1920 × 1080, 4× MSAA,
three r187. The step is M1's method, 10 steps with the queue drained.

| | A small | B scored small | B coarse small |
|---|---|---|---|
| Particles, tets | 50,000, 0 | 4,800, 30,912 | 1,500, 8,448 |
| Step, median | 3.20 ms | 6.82 ms | 5.03 ms |
| 10,000 strands, lines: GPU render passes | 1.19 ms | 1.00 ms | 1.04 ms |
| 30,000 strands, lines | 1.73 ms | 1.66 ms | 1.66 ms |
| 50,000 strands, lines | 2.31 ms | 2.20 ms | 2.36 ms |
| 30,000 strands, ribbons | 3.19 ms | 3.44 ms | 3.57 ms |

Notes on the table:
- **Render times** are three's render timestamp queries, summed over the frame's three passes: the light's two maps
  plus the view.
- **Vertices a frame:** 30,000 strands as lines are 960,000 drawn vertices plus 384,000 in the light pass. As ribbons
  they are 1,920,000 plus 384,000. With no strands, the passes cost 0.1 ms.
- **Against the browser's step times** (3.11 ms for A small, 6.31 ms for B small; §8.9's page): the default (20,000
  strands as lines: about 1.4 ms, between the measured 10,000 and 30,000) costs less than half of one A step and about a fifth of one B step. A 60 Hz frame
  runs two steps.
- **Display size:** fragment cost grows with the display. Ribbons on a 2× display cost more than this table shows.
- **Stability:** the coarse mesh ran two full 10 s timelines with no non-finite value. Its peak stretch was 10.3% at
  10 s and 12.9% at 20 s, against 9.85% for the scored small mesh. Both are over M3's 2%, as §8.8 found.

**What the coarse cage means for simulation cost.** The demo's cage has about 190 vertices. The coarse mesh has 1,500,
and scored B small has 4,800. The coarse mesh has 3.2× fewer particles and 3.7× fewer tets than scored B small, but
its step is only 26% shorter (5.03 against 6.82 ms). At these sizes, fixed per-step work dominates: ten iterations of
dispatches, the rods, and contacts. Two things keep it far above 190 vertices:
- every column has 25 vertices, because the scene's rods and metrics assume 1.25 cm segments;
- the scalp patch is a full θ × ψ grid.

A cage nearer 200 vertices needs fewer layers a column. That would change the rod material and the metrics' segment
count: a scene change for the owner, not made here.

**Still unlike the papers and the demo:**
- an authored, styled hair mesh (theirs is modelled under physics); ours is the scored scalp patch with a bald wedge
  at the front;
- the cage is resampled only by the strand's Catmull–Rom curve, with no smoothed cage texture;
- Marschner's tabulated azimuthal terms (ours are analytic), and Zinke's per-θ tables (ours are θ-averaged
  constants);
- one-layer opacity shadows, not four-layer deep opacity maps;
- no kink or fuzz, and the clump pattern is a regular grid in each face;
- a sculpted head, not a scan;
- no ambient occlusion from the head, no environment lighting, and no hair on the face's side of the patch.

**CC0 heads the owner could choose** (none downloaded or committed):
- Blender Studio's **Human Base Meshes** bundle: stylized and planar head base meshes, CC0
  (<https://www.blender.org/download/demo-files/>; bundle notes at
  <https://wiki.blender.org/features/asset_system/asset_bundles/human_base_meshes/>). Clean topology, not a scan.
- Smithsonian 3D Open Access **life masks**: Lincoln's (Volk 1860, Mills 1865), Helen Keller's. They are real casts
  scanned, CC0 per each record's rights field, e.g. <https://3d.si.edu/object/3d/helen-adams-keller:d8c64ccc-4ebc-11ea-b77f-2e728ce88125>.
  Faces only, not full heads.
- A **MakeHuman** export: a full head, CC0 for exports from official, unmodified builds (MakeHuman's licence FAQ,
  <https://static.makehumancommunity.org/about/license.html>). Parametric, not a scan.

Cem Yuksel's `.hair` models were not fetched. If wanted, they would come by a script into a git-ignored folder, for
local viewing only and with credit.

### 8.11 The viewer's speed: pacing, what a step encodes, build time (2026-12-10)

Viewer-only work on branch `ste-3657-hair-perf`, stacked on the look (§8.10). No library file, default, scored builder
or fixture changes. Headless Dawn on the **M4 Max only**, under the GPU quiet lock, with control reruns (within 2%).
Nothing here is a claim for the M1 or the GTX 1080. The browser numbers are the lead's, taken on the same machine.

**Why B small ran at ×0.5 in the browser.** The page stepped only once the GPU had finished the last frame's steps,
and it counted a frame's time only on a frame that stepped. At 120 Hz, a 6.31 ms step plus the callback's way back
misses the next frame. So every other frame waited, its 8.3 ms were dropped, and the page ran one step every two
frames: ×0.5, whatever the step cost (the browser showed ×0.51 for B small and ×0.48 side by side).
- **Fix:** `examples/hair-eval-pacing.ts`. Time owed accrues on every frame, and up to two frames of steps may be on
  the GPU. Still at most two steps a frame, and a GPU slower than real time still gives slow motion, not a queue.
- **Proof:** `tests/hair-eval-pacing.test.ts` runs the old loop and the new one against a modelled display and GPU.
  The old loop gives ×0.50 for both browser cases. The new one gives ×1.00 for B small alone and ×0.86 side by side,
  against the ×0.88 that a 9.42 ms step pair allows in 8.33 ms frames. The page itself was not run in a browser by
  this work.

**What a step encodes** (`scripts/hair-viewer-probe.ts cost`; frames of two steps, queue drained after each frame):
- In Dawn, an indirect dispatch costs 8.05 µs of host time; a direct one costs 0.41 µs.
- A default B small step encodes 575 dispatches. 515 are indirect and 371 launch nothing: all 250 rigid primal
  dispatches (the scene has no rigid body with mass) and 120 particle ones.
- The page's Worlds now pass four library opt-ins: `dispatch: { skipRigidPrimal, directPrimal, directDual }` and
  `rotatingCompaction`. `?encode=default` builds them as before. The scored script is unchanged.

| Case | Encoding | Dispatches (indirect) | Host, ms a step | GPU, ms a step | 2-step frame, ms |
|---|---|---|---|---|---|
| A small | default | 195 (135) | 1.26 | 2.31 | 5.91 |
| A small | viewer | 139 (5) | 0.39 | 2.10 | 4.74 |
| B small | default | 575 (515) | 4.80 | 4.39 | 14.10 |
| B small | viewer | 229 (5) | 0.47 | 3.17 | 6.81 |
| Side by side, small | default | 770 (650) | 6.41 | 2.29 + 4.33 | 17.85 |
| Side by side, small | viewer | 368 (10) | 0.79 | 2.11 + 3.18 | 10.92 |
| A large | default | 197 (135) | 1.33 | 7.51 | 16.41 |
| A large | viewer | 141 (5) | 0.33 | 7.33 | 14.89 |
| B large | default | 575 (515) | 4.69 | 6.92 | 19.01 |
| B large | viewer | 229 (5) | 0.49 | 5.58 | 11.59 |

- The three dispatch options leave every particle's position the same to the bit at step 1,200, for both arms and
  both sizes.
- Colour compaction lowers arm B's colour cap from 25 to 15: one stray massless root sat at colour 21. It is another
  valid colouring, not the same one. A small, A large and B small still match to the bit at step 1,200; B large does
  not. Without it, B small is 325 dispatches, 0.63 ms host and 7.77 ms a frame.
- Arm A's large size is bound by the GPU's work, not by dispatches: 125,000 particles in 3 colours.

**The page's own encoding, 'fast' (2026-12-10, branch `ste-3657-hair-encode`: this branch plus the library's
`ste-3288-encode-cost`).** Three more library opt-ins, for a scene whose particles touch only bodies without mass:
`staticColors` freezes the colouring (no colouring pass, no empty colour), `greedyColors` has the host colour the
particles in slot order first, and `blockPrimal` solves the guides one dispatch an iteration (the library keeps a tet
mesh on the default primal: blocks were 12 times slower on the GPU there). `?encode=viewer` gives the table above;
`?encode=default` the scored Worlds. Same measurement, a new session (GPU utilization 8% at the start, controls
within 3%):

| Case | Encoding | Dispatches (indirect) | Colours | Host, ms a step | GPU, ms a step | 2-step frame, ms |
|---|---|---|---|---|---|---|
| A small | viewer | 139 (5) | 3 | 0.29 | 2.14 | 4.63 |
| A small | fast | 72 (5) | 2 | 0.20 | 1.79 | 3.85 |
| B small | viewer | 229 (5) | 12 | 0.44 | 3.18 | 6.81 |
| B small | fast | 102 (5) | 4 | 0.24 | 1.39 | 3.06 |
| A large | viewer | 141 (5) | 3 | 0.34 | 7.47 | 15.42 |
| A large | fast | 74 (5) | 2 | 0.22 | 6.70 | 13.70 |
| B large | viewer | 229 (5) | 12 | 0.47 | 5.58 | 11.64 |
| B large | fast | 102 (5) | 4 | 0.26 | 4.02 | 8.39 |

- The hair mesh takes 4 colours in slot order where the GPU's colouring gives it 12. That is most of B's gain.
- 'fast' solves the particles in another order, so its hair is not the scored run's hair to the bit. B small stays
  within 0.03% of the hair length of the viewer encoding for the 3 s at rest. Once the head shakes the runs part, as
  any two orders do: 1 to 2% of the length (rms), with the same stretch (at step 1,200: maximum 8.4% against 8.9%,
  mean 1.17% against 1.23%). The scored metrics were not rerun with it.
- What is left, and why under 0.1 ms of host time a step is not on this path: [FINDINGS](FINDINGS.md) 2026-12-10.

**Build time.** Every build also made the old line meshes, which are off by default: 0.41 s (A small) to 0.98 s
(A large) of weighting, and 32 MB of vertex attributes an arm. Each is now made the first time it is shown.
`World.attach` is 0.1–2.3 ms a build since `main`'s d93848bb (it was 0.17–1.1 s).

**Rendering** (three r187 on Dawn, 1920 × 1080, 4× MSAA, uncommitted harness as in §8.10): the frame's three renders
cost 0.2–0.4 ms of host time, 0.13–0.24 ms of it the two light maps. Their GPU passes cost 1.6–2.4 ms for 30,000 strands
as lines and 2.9–4.3 ms as ribbons. Nothing was changed here.

**Not done here** (the library, and larger changes): fewer colours for the hair mesh (8 would do for a regular grid,
against 12 in use plus 3 spare), and fewer dispatches an iteration. The GPU now spends about 17 µs on each of arm B's
150 primal dispatches a step, whatever its size.

### 8.12 A per-strand solver, as Stable Cosserat Rods runs hair: bake-off against arm A (2026-12-11)

Status: **prototype and measurement only.** Nothing in `World`, the AVBD solver, a default, a pin or a fixture changes,
and the oracles are untouched. Hair is v0.6 work: no gallery page, nothing in a release.

**Why.** Arm A's guide strands are built from the library's generic rows and rod elements, and solved by colour-ordered
Gauss–Seidel over the whole world. By vertex-steps a second, that is about 400× below the throughput Hsu et al. 2025
report for their GPU hair. They solve each strand inside one workgroup in shared memory, with many substeps a dispatch
and no global synchronisation between constraint colours. We pay a dispatch for every colour and kind instead. The owner
asked why we do not do what they do. This section measures it.

**Source.** Branch `ste-3657-strand-solver`. It is stacked on `ste-3657-hair-viewer` (PR #452), because the scene
(`examples/hair-eval-scene.ts`), arm A and §8 exist only in that stack, not on `main`. §8.10 is on `ste-3657-hair-look`
(PR #455), not on this branch; this section is numbered after it. Code:
- `src/hair/strand-wgsl.ts`: the kernel;
- `src/hair/strand-solver.ts`: its host;
- `src/hair/strand-ref.ts`: an f64 CPU mirror for the test;
- `scripts/strand-eval.ts`: the probe;
- `tests-gpu/strand-solver.gpu.test.ts`: the test.

Each run's JSON is in `docs/measurements/strand-eval-2026-12-11/`. All runs were on headless Dawn on the **M4 Max
only**, each under the GPU quiet lock. Nothing here is a claim for the M1 or the GTX 1080.

**Conclusion first.**
- **Cost.** A per-strand kernel (one workgroup a strand, K substeps × N iterations in one dispatch) runs this scene 23×
  faster than arm A at the scored setting, and 33× faster at the paper's setting (1/960 s, 8 iterations). It spends 70
  to 440× less CPU encoding a frame and holds 51× less GPU memory.
- **Quality.** At the paper setting the kernel passes M3 (5 minutes, undamped: stretch 0.31%, settle 0.001 m/s). It
  costs 0.72 ms a frame, a quarter of arm A's scored step, which fails M3. No configuration in §8.8 passed M3.
- **Throughput.** It reaches 8e8 vertex-substeps a second at 32 vertices, about 9× below SCR's published RTX 3090
  figure. Arm A is about 455× below it.
- **Arm A's lock** (no sag, no return; §8.8) is explained by the initial guess. AVBD's adaptive warm start (the ã that the
  paper's Algorithm 2 writes, citing VBD) starts resting hair from x_t, and the stiff stretch-shear element then holds every
  vertex in place. The kernel with that guess reproduces arm A; from the full inertial prediction it sags to its
  converged shape and comes back.
- **Substeps.** The kernel needs them: at one 1/120 s substep of 10 iterations it stretches 28%. Arm A's warm-started
  λ is what holds stretch there.
- **Integration** as an opt-in strand mode is designed below, not built.

#### The paper's per-strand algorithm, as written

**Source.** Hsu, Wang, Wu and Yuksel, *Stable Cosserat Rods*, SIGGRAPH 2025 Conference Papers,
[doi:10.1145/3721238.3730618](https://doi.org/10.1145/3721238.3730618). Licence: CC BY 4.0, as the paper itself states.
It was read in full again on 2026-12-11, from the text of the public PDF on the
[project page](https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/). Figures were not seen.

**Code.** The paper says its source is available; the project page links YarnBall
([github.com/jerry060599/YarnBall](https://github.com/jerry060599/YarnBall)). Its licence is **GPL-3.0** (the GitHub
API's licence field, 2026-12-11), which is not permissive. It was not read, and nothing here comes from it. No author was
contacted.

**Discretisation (§2.2).** Positions x_i sit on vertices and a unit quaternion q_i on each segment, d₃ = q e₃ q̄.
- Stretch-shear (Eq. 1): C_ss = (x_{i+1} − x_i)/l_i − d_{i,3}.
- Bend-twist (Eqs. 3, 4): C_bt = q̄_i q_{i+1} − φ q⁰_i, where φ = ±1 picks the nearer pole.
- Energies (Eq. 5): ½ k_ss |C_ss|² and ½ k_bt |C_bt|², with k_ss = k̃_ss l and k_bt = 4 k̃_bt / l.

**The step (Algorithm 2, §4).**
1. x ← x_t + h v_t + h² ã.
2. Repeat N times:
   - **Position pass, by vertex block descent (VBD):** minimise ½h⁻²‖x − y‖²_M + E with the orientations fixed (Eq. 6).
     The stretch-shear force on a vertex is Eq. 28 and its Hessian is (k_ss/l²) I (Eq. 29), so each vertex's block is
     a multiple of I.
   - **Orientation pass, for each segment:**
     - v = −2 k_ss l⁻¹ (x_{i+1} − x_i) (Eq. 15);
     - b = k_{i−1} φ q_{i−1} q⁰_{i−1} + k_i φ q_{i+1} q̄⁰_i, summed over every joint the segment has (Eqs. 16, 17);
     - λ = |v| + |b| (Eq. 22), or the exact fixed point (Algorithm 1);
     - q ← normalize(v b e₃ + λ b) (Eq. 18).
3. v ← (x − x_t)/h.

**Orientations.** Rotational inertia is dropped (J = 0, §3), so each orientation is quasi-static: a closed-form
Gauss–Seidel relaxation, given its two vertices and its neighbours. The authors found the approximate λ enough for
every test case; the exact variant differs by MSE 5e-12 against 8e-14 on |q| = 1.

**Substeps and iterations (Table 1, §5.4).**
- Most examples use 4 iterations a step.
- **Hair ("Afro", Fig. 13):** 1,464,704 vertices and 1,418,932 segments, so 45,772 strands of 32 vertices. 8 iterations,
  h = 1.0 ms, 34 steps a 30 fps frame. **7.0 ms a frame on an RTX 3090, excluding collisions.** Table 1 gives
  k_ss 9.7 / 0.31, k_bt 1.5e3 / 62 and vertex mass 1.0 / 1.0 (max / min), with no units, so the material cannot be
  set against §8.3's.

**On the GPU (§5.6, §5.7).** "each strand consists of just 32 vertices, which fits efficiently into shared memory,
enabling efficient inter-thread communication in Jacobi style solves". The method "work[s] well on the GPU with simple
Jacobi updates provided that position and orientation updates are handled in separate passes".

**Collisions.**
- For hair: "a background Eulerian grid", excluded from the 7.0 ms.
- Elsewhere: an IPC-style barrier (Eq. 30), a conservative vertex bound, and spring friction (Eqs. 31–33).

**Roots and damping.** The paper does not say how hair roots follow a head, and it does not mention damping.

#### The kernel built here, and how it departs from the paper

`StrandSolver` (`src/hair/`). Each strand's frames and rest quaternions are made by the library rod element's own
`chainRest`, so a strand starts exactly as `World.addRods` builds arm A's.

**Layout.**
- One workgroup a strand. Workgroups are 32 threads for strands of up to 32 vertices and 64 for up to 64; 25-vertex
  strands use 32.
- Thread t owns vertex t and segment t. The strand's positions and orientations stay in workgroup memory (2 KB at 64)
  through **K substeps × N iterations in one dispatch a frame**.
- Each iteration is four half-passes separated by `workgroupBarrier`: even vertices, odd vertices, even segments, odd
  segments. Nothing synchronises across workgroups.

**Buffers.** 6 storage and 1 uniform, all finite: positions with mass, velocities, orientations, rest quaternions,
segment records and roots.

**Optional features.** No subgroups. Timestamp queries time the pass when the device has them; otherwise only the
wall-clock fallback below is reported.

**Departures from the paper:**
- **Gauss–Seidel by two colours inside the strand,** not Jacobi. It is free within a workgroup, and it is the order the
  library rod element uses.
- **Root.** The root vertex is kinematic, placed by the head pose. The pose is interpolated across the frame's substeps:
  position linearly, rotation by nlerp. Segment 0 has a bend-twist joint to the head's rotation, as `World.addRods` with
  a `parent`. This is arm A's root, applied per substep.
- **Collisions, one-way.** The head sphere, neck capsule and shoulder capsule are analytic SDFs, plus the 3 mm contact
  radius. Each vertex's local VBD problem has a Hessian that is a multiple of I, so its exact solution under one
  linearised contact is the projection out of the collider. That projection is applied after each vertex update.
- **Friction.** Position-based Coulomb against the collider surface's motion over the substep, with μ = 0.5 (the World
  default arm A uses).
- **Damping.** As `ParticleOptions.damping`: v ← v·exp(−c h), applied each substep.
- **No hard stretch row.** Stretch is held by k_ss alone, as in the paper. Arm A has a hard AVBD distance row beside each
  rod element (§6 decision 4).
- **Initial guess, the one departure that matters (below).** Algorithm 2 starts the iterations from
  x_t + h v_t + h² ã, citing VBD (Chen et al. 2024) for ã, the adaptive guess that AVBD's `warmStartBodies` also uses.
  The kernel has both:
  - `initialGuess: 'inertial'` (the default): ã = g;
  - `'adaptive'`: g times last substep's acceleration along g over |g|, clamped to [0, 1]. A vertex at rest then starts
    from x_t + h v.
  The inertia term always uses the full prediction y = x_t + h v + h² g. Runs whose JSON has no `initialGuess` field
  used `'inertial'`.

**Verified.**
- One frame (4 × 4, collisions and friction active) matches the f64 mirror within 7.2e-7 m and 2.5e-5 on the
  quaternions with the inertial guess, and within 1.3e-6 m and 1.3e-5 with the adaptive one.
- Two runs of 4 s of head shake on 256 strands are bit-identical. | |q| − 1 | is 1.1e-7 and roots stay on the head
  (3e-9 m).
- 32- and 64-vertex strands run finite with their roots attached.
- A 2% stretch bound for the 32- and 64-vertex strands was written before measuring, and it failed at 64 vertices:
  9.1% at 4 × 8, 2.4% at 8 × 8. Gauss–Seidel along a chain carries load a few vertices an iteration, so the test now
  prints that stretch and does not bound it.

#### Results: the kernel against arm A on §8.3's scene

**Settings.**
- Both use 2,000 guides of 25 vertices (V = 20,000 drawn strands) with §8.3's groom, roots, timeline, proxies and
  material at scale 1, and §8.8's World settings for arm A (rigid rest start, margin 0.25).
- **Scored setting:** dt 1/120 and 10 iterations. The kernel runs 1 substep of 10 iterations a frame.
- **Paper setting:** h = 1/960 s (≈ the paper's 1.0 ms) and 8 iterations. The kernel runs 8 substeps a 1/120 s frame
  in one dispatch; arm A steps its World 8 times a frame at dt 1/960.

**How each run reads.**
- One 10 s run, read every 1/24 s.
- *Peak stretch* is the largest over the run; *hold stretch* is the largest over 7–10 s.
- *Settle* is the fastest vertex at 10 s.
- M4, M5, M6 and M7 are as §8.4, through the same `draw()` weights.
- M3 is §8.4's 5-minute run.

**No damping (§8.3 as scored):**

| | A, scored | Kernel, scored | A, paper | Kernel, paper |
|---|---|---|---|---|
| Peak stretch (hold) | 8.31% (2.98%) | 28.1% (13.5%) | 0.28% (0.13%) | 0.85% (0.27%) |
| Settle at 10 s (< 0.05 m/s) | 0.40 m/s | 0.084 m/s | 0.050 m/s | **0.0011 m/s** |
| M3, 5 min: stretch, settle, \| \|q\| − 1 \| | fail: 6.2%, 0.44 m/s (§8.8) | fail: 19.7%, 0.084 m/s | fail: 0.19%, **0.051 m/s** | **pass: 0.31%, 0.0010 m/s, 1.4e-7** |
| M4 naive sag at 3 s, mean (tip drop) | 0.00005 mm (0) | 40.7 mm (46.6) | 0.00004 mm (0) | 29.7 mm (28.7) |
| M5 drawn drift at 10 s, RMS (max) | 98.7 mm (296) | 7.9 mm (38) | 40.1 mm (95) | 10.2 mm (38) |
| M6 sim-vertex p99 depth | 0.72 mm | 0.00001 mm | 0.75 mm | 0.00002 mm |
| M7 inversions at 5 s, at 10 s | 19.3%, 26.8% | 0.04%, 0.11% | 0, 0.15% | 0, 0 |

Arm A at the scored setting reproduces §8.8 to the digit: M5 98.7 (295.5) mm, M6 0.7152 mm, M7 19.26%. So the probe
reads arm A as `scripts/hair-eval.ts` does.

**Other runs** (JSON beside the rest):
- **Damped,** with the approved 2 /s on every vertex in both (§8.9):
  - kernel, paper: M3 passes (0.30%, 0.0013 m/s); drift 8.6 mm; sag 29.6 mm;
  - A, paper: peak 0.35%, settle 0.049 m/s, drift 37.8 mm, sag 0;
  - A, scored: peak 6.8%, settle 0.027 m/s, drift 39.1 mm;
  - kernel, scored: M3 fails (17.9%).
- **Convergence reference:** the kernel at 32 substeps × 8 iterations gives sag 29.5 mm, drift 8.2 mm and peak stretch
  0.04%. The paper setting's sag is therefore converged; the scored setting's is not.
- **The kernel with AVBD's adaptive guess:**
  - paper: sag 0.0013 mm, drift 39.4 mm, settle 0.056 m/s; M3 fails at 0.055 m/s, with stretch 0.17%;
  - scored: sag 0.0003 mm, drift 63.6 mm, stretch 12.7%, inversions 10.1%.

**What the rows say:**
1. **The kernel at the paper setting is the first configuration of this scene to pass M3,** and it passes undamped. It
   would also clear G2 (below) and G3. It still does not score under §8.6: the paper setting changes §8.3's dt and
   iterations, which is a decision for the owner and lead.
   - Arm A at the same setting fails M3 only narrowly: stretch 0.19% is within the limit, but it still moves at
     0.051 m/s against 0.05 m/s after the last hold. It also costs 33× more a frame (below).
2. **Arm A's "no sag, no return" (§8.8) comes from the initial guess, not from the strands' structure.**
   - Hair hanging at rest has no acceleration, so the adaptive guess starts every iteration from x_t.
   - With k̃_ss = n·GA, a vertex's stretch-shear Hessian (≈ 3,000 N/m) is about 3 × 10⁵ times its inertia (≈ 0.009 N/m,
     at 1/120 s). Each iteration then moves the vertex that fraction of the way gravity asks, and the strand locks.
   - The kernel with the same adaptive guess reproduces arm A: sag 0, drift 39 against A's 40 mm, settle 0.056 against
     0.050 m/s.
   - From the full inertial prediction, interior vertices start consistent with their neighbours. Only the root's
     constraint has to travel, so the hair sags to its converged 29.5 mm and comes back after the shake.
   - Whether arm A unlocks if rod particles start from the inertial prediction is **not tested here**: it is a library
     change. It is a follow-up for the lead.
3. **Without substeps, the kernel cannot hold stretch.** At 1 × 10 the stretch reaches 28%. Primal-only Gauss–Seidel
   carries load a few vertices an iteration, and nothing remembers the tension between steps. Arm A's hard rows do
   remember it, through AVBD's warm-started λ, so A holds 8% there. With 8 substeps the kernel holds 0.85%, and at
   32 substeps 0.04%.
4. **The residual 0.001 m/s is chatter, not swing.** At the end of the kernel's hold, one vertex resting on a proxy moves
   ±1.1 µm a substep, vertically. Damping does not change it (0.001145 m/s with and without), and the RMS speed is
   0.0002 m/s.

#### Cost

**Method.** Frames 361–720 of the timeline (3–6 s, the shake), in batches of 10 with `onSubmittedWorkDone` (M1's
method). There were 5 runs for each of the 2,000-guide rows and 3 for each scaling row, each from a new solver or World.
- **Kernel GPU time:** the compute pass's own timestamps (`timestamp-query`). The wall-clock figure, the fallback, is
  given beside it and agrees within 6%.
- **Arm A:** wall clock only. The probe takes no per-pass timestamps inside `World`.
- **CPU encode:** the time of each frame's `step` calls (encoding and submitting).

**Conditions.** Every run was under the GPU quiet lock, with no other node GPU process running. Load averages were 4
to 13; each JSON records its own.

A first timing batch was discarded. Its query set asked for 8,192 queries against WebGPU's 4,096, so every timestamped
pass failed validation and the kernel never ran, and the probe did not then check for validation errors. It does now.

**2,000 guides (V = 20,000), 25 vertices:**

| | ms a frame (1/120 s), median (p95) | ms per simulated second | CPU encode, ms a frame | Vertex-substeps/s | GPU memory |
|---|---|---|---|---|---|
| A, scored | 3.20 (5.73) wall | 384 | 1.52 (5.51) | 1.56e7 | 207.7 MB (§8.8) |
| A, paper (8 steps a frame) | 24.7 (50.2) wall; run medians 19.7–37.2 | 2,967 | 9.99 (11.4) | 1.62e7 | 207.7 MB |
| Kernel, scored (1 × 10) | 0.131 (0.197) GPU; 0.140 wall | 15.7 | 0.022 (0.034) | 3.82e8 | 4.1 MB |
| Kernel, paper (8 × 8) | 0.721 (0.852) GPU; 0.758 wall | 86.5 | 0.023 (0.046) | 5.55e8 | 4.1 MB |

What the table gives, frame for frame on wall clock:
- **The kernel is 23× faster than arm A at the scored setting, and 33× at the paper setting.**
- **The kernel at the paper setting,** which passes M3, costs **4.2× less than arm A at the scored setting**, which
  fails it.
- **CPU encode is 70× and 440× less.** The kernel is one dispatch and one 256-byte uniform write a frame. Arm A at the
  paper setting spends 10 ms of CPU a frame.
- **G2** asks for at most 4.0 ms median and 8.3 ms p95 for a 1/120 s step. The kernel at the paper setting takes
  0.76 ms (p95 0.81).
- With the adaptive guess the kernel costs 9% less (0.655 ms at the paper setting).

**Scaling, kernel only** (GPU timestamps, 25 vertices; above 2,000 strands the 2,000-strand groom is repeated, so the
work is identical):

| Strands | Scored: ms a frame | Scored: vertex-substeps/s | Paper: ms a frame | Paper: vertex-substeps/s | Memory |
|---|---|---|---|---|---|
| 2,000 | 0.131 | 3.8e8 | 0.721 | 5.5e8 | 4.1 MB |
| 5,000 | 0.262 | 4.8e8 | 1.64 | 6.1e8 | 10.1 MB |
| 20,000 | 0.983 | 5.1e8 | 6.82 | 5.9e8 | 40.4 MB |
| 100,000 | 5.31 | 4.7e8 | 32.5 | 6.2e8 | 202 MB |
| 500,000 | 27.9 | 4.5e8 | 158 | 6.3e8 | 1,008 MB |

- **Cost is linear in strands from 5,000 up.** The GPU is full at about 5e9 vertex-iterations a second whatever the
  substeps; 2,000 strands do not quite fill it.
- **At 120 Hz on this machine:** about 20,000 strands fit a frame at the paper setting (6.8 ms), and 100,000 at the
  scored setting (5.3 ms).
- **Arm A** was measured only at 2,000 guides: 50,000 particles, 207.7 MB. §8.8 gives its memory at 5,000 guides
  (493.7 MB); at 20,000 guides it would hold about 2 GB.
- **CPU encode stays at 0.020–0.025 ms a frame at every size.**
- **32 and 64 vertices** (20,000 strands, paper setting): 6.29 and 12.6 ms a frame, both 8.1e8 vertex-substeps/s.
  Full 32-wide workgroups reach the rate that 25 of 32 threads cannot.

#### Throughput against Stable Cosserat Rods

| | Vertex-substeps/s | Iterations a substep | GPU |
|---|---|---|---|
| SCR, Afro (Table 1: 1,464,704 vertices × 34 steps / 7.0 ms) | 7.1e9 | 8 | RTX 3090, excluding collisions |
| Kernel, 45,772 strands × 32 vertices (the Afro's count and strand length), paper setting | 8.0e8 (14.6 ms a 1/120 s frame) | 8 | M4 Max, with 3 analytic colliders |
| Arm A, scored | 1.56e7 | 10 | M4 Max |

**Different GPUs.** This is an M4 Max, not an RTX 3090. Nothing above is extrapolated to the M1 or the GTX 1080; those
measurements are still owed.

**On this machine:**
- The kernel closes arm A's gap to SCR from about 455× to about 9× in raw vertex-substeps a second.
- Part of what is left is the hardware. Part is the kernel's two-colour Gauss–Seidel: each half-pass leaves half the
  threads idle, which is four barriers an iteration where a Jacobi pass, as the paper uses, needs two. The Jacobi variant
  was not built or measured.

#### Integration design: a per-strand rod mode in the library (not built)

This is how the kernel would become an opt-in library mode coupled to the AVBD world. It is a design for the owner and
lead to rule on. Nothing in it is built.

**Shape.**
- A `World.addStrands(...)` beside `addRods`, returning a `StrandSet`. Inputs: polylines, material, mass, a root
  binding, and substeps and iterations a step.
- Strands are not World particles. They never enter the adjacency, colouring, contact broadphase or AVBD rows, and they
  have their own buffers, as the prototype's.
- A `StrandStage` encodes **one dispatch a World step**, after the solve stage, so it reads the bodies' end-of-step
  poses.
- It is compiled only when a set exists (as rods are), so without strands every module, buffer and encoding stays
  byte-identical.
- At dt 1/120 the stage runs K substeps a step inside the dispatch. The library's own iteration count does not apply
  to it.

**Roots on bodies.**
- Each strand gets a root record: a body slot, the root's position and rest frame in that body's frame, or a skinned
  target slot.
- The kernel binds the World's body buffer read-only. It interpolates each root body between its step-start pose
  (`initialPos`, `initialRot`, which `warmStartBodies` already stores) and its end pose across the substeps. That is
  what the prototype's uniform head pose does, but per strand and with no CPU upload.
- On a skinned scalp, the targets pre-pass that blends bones for skinned pins would also write the blended rotation
  for each strand root. This is the gap §4 already names: the root frame must follow the scalp, or a curl spins.

**Two-way coupling.**
- Default one-way: the hair moves with the head, and the head does not feel the hair. Here the hair is 0.03 kg against
  a kinematic head.
- Optional, lagged: the kernel adds each root's reaction into a per-body accumulator in fixed point (atomics), then
  applies it to the body as an external force and torque at the next step's warm start. The reaction is the force
  segment 0 puts on the root and the root joint's bend-twist torque.
  - That coupling is explicit, one step late. It needs the strands' mass to be small against the body's, and the
    stability bound would need measuring.
- Implicit two-way coupling means putting the strands in the AVBD solve, which is arm A. This bake-off prices arm A at
  more than 100× the kernel.

**Collisions against world colliders.**
- A broadphase pass over strand groups: each group's bounding sphere, from last step's positions, against the World's
  body bounds. It writes a short collider list per group, up to 8 bodies.
- The kernel evaluates spheres, capsules and boxes analytically. SDF bodies would use the SDF bridge's grid sampling;
  mesh and hull bodies would go through their SDFs, or through the capsule proxies `bindSkeleton` makes.
- Contact stays the exact projection used here (each vertex's Hessian is a multiple of I), with position-based
  friction, against each body's pose interpolated across the substeps. One-way: bodies do not feel the hair.
- **Binding budget.** Positions, velocities, orientations, one merged rest record (rest quaternion plus segment, two
  vec4 a segment), roots, the World's bodies, collider lists, and an SDF grid if used: 8 at most, inside the cap.
- **Strand against strand.** None, as in arm A (§6 decision 6). The density grid of §4 would be one more read: an
  acceleration added at the prediction, refreshed each step, not each substep.

**Stretch at a 1/120 s step.** The kernel holds stretch only with substeps: it reached 28% at 1 × 10 and stayed under
1% at 8 × 8. Two ways to keep a one-substep option, neither measured:
- an in-kernel hard distance row per segment, with a warm-started λ per segment in a buffer (AVBD's dual, which is why
  arm A holds stretch at 1 × 10);
- or simply keep substeps, which still costs about 100× less than arm A (below).

**Arm B and a hybrid.**
- B's columns are strands, and the kernel can run their rod part as it is. B's lateral rows and tets couple columns,
  though, which ends per-strand independence.
- Three ways to keep most of the speed:
  1. **Lagged lateral coupling:** one dispatch a substep (K a frame, not K × colours × kinds). Lateral and volume forces
     are read from neighbours' positions as they stood at the substep's start, in global memory.
  2. **A patch per workgroup:** for example 4 × 4 columns × 25 layers = 400 vertices in one workgroup. Inside the
     patch, laterals and tets are coloured Gauss–Seidel in workgroup memory; patches couple to each other as in (1).
  3. **H on the kernel:** guides in the per-strand kernel, plus lagged soft rows to each guide's three nearest guides,
     as in (1).
- Each needs its own measurement of the convergence the lag costs.
- The patent notice on arm B (§8.1, §8.7) still gates anything taken from B into `src/lib`. H is a connected-guides
  model.

**Rendering.** The §8.10 strand shaders read particle slots. A strand mode would bind its own position buffer instead:
a small adapter, with no readback.

#### What this section does not decide, and what could not be determined

**Not decided here.**
- §6 and §8.6 are unchanged. The paper setting departs from §8.3, so the kernel's M3 pass does not score; whether a
  per-strand mode is built is for the owner and lead.
- The patent notice on arm B still stands (§8.1).

**Not determined.**
- **The M1 and GTX 1080 numbers.** Nothing here comes from or is projected to either.
- **Arm A with an inertial start for rod particles.** This is the likely cure for its lock (row 2 above). It is a
  library change, and not tested. (2026-12-11: since built as an opt-in and measured, §8.13. It is the cure at the paper
  setting.)
- **The Jacobi variant's speed and convergence.** Also unmeasured: an in-kernel hard stretch row with a warm-started λ.
- **Collisions at SCR's scale.** Their 7.0 ms excludes collisions; ours includes three analytic colliders and no
  hair-against-hair contact.
- **SCR's hair material.** Table 1 gives no units, so their k_ss, k_bt and mass cannot be set against §8.3's.
- **Drawing cost, a page, or a browser check.** None was made. Hair is v0.6, and this is a script and a test only.

### 8.13 Arm S in the viewer, and arm A with the inertial guess (2026-12-11)

Branch `ste-3657-strand-viewer`: a merge of `ste-3657-hair-perf` (§8.11) and `ste-3657-strand-solver` (§8.12). Hair is
v0.6 work: no gallery page, nothing in a release. Headless Dawn on the **M4 Max only**, under the GPU quiet lock; nothing
here is a claim for the M1 or the GTX 1080. The page has not been checked in a browser by this work (the lead checks it).

**What was built.**
- **Arm S in the viewer** (`examples/hair-eval.html`). It is the per-strand kernel of §8.12 on arm A's guides: the same
  roots, groom, material, head timeline and proxies (`examples/hair-strand-arm.ts`).
  - The views are A, B, S, A | B, A | S and B | S.
  - It has no World. The kernel writes a three.js storage attribute's buffer (`StrandSolverOptions.positions`). The
    render-time hair (§8.10) reads that buffer directly through a `HairInput`, with no copy or readback, and the head's
    pose reaches it as two uniforms. The head and proxies are plain meshes posed from the same timeline.
  - The default is the paper's setting, 8 substeps × 8 iterations a 1/120 s step. A selector offers 1 × 10 (scored),
    2 × 8, 4 × 8, 16 × 8 and 32 × 8.
  - Settings that change the running kernel without a rebuild (`StrandSolver.configure`): steps and the initial guess
    (inertial or adaptive).
  - Settings that rebuild it: damping (the page's toggle) and the guide count. A slider sets 2,000 to 100,000 guides on
    the same scalp, each standing for V / n hairs, so the total mass and stiffness stay the same.
  - Its guides' 6 nearest neighbours are found through a grid. They equal the scene's brute-force list at 2,000 and 300
    guides (`tests/hair-strand-arm.test.ts`), so S's guide triangles are A's.
- **Each arm's cost line.** It shows the arm's GPU time a step and the host time of its encode and submit, averaged over
  0.5 s.
  - GPU time comes from timestamps: the kernel's pass, or the World's step by phase (`profileNextStep`).
  - Without `timestamp-query` it says so.
- **Arm A with the inertial guess.** This is the library's new opt-in World `particleGuess: 'inertial'`, its own commit
  (docs/API.md "Particle initial guess"). The page offers it as a checkbox, unscored.

**A frame of the page, each arm** (`scripts/hair-viewer-frame.ts`).
- Setup: three's WebGPURenderer on headless Dawn, the page's light maps and view drawn offscreen at 1920 × 1080 with 4×
  MSAA, and 20,000 render-time strands as lines (the page's default).
- A frame is one 1/120 s step and the draw. Values are medians of frames 361–480, with the queue drained after each
  frame. Draw GPU covers the three render passes.
- A and B use the page's World opt-ins at the scored dt 1/120 and 10 iterations. GPU errors: 0. Measurements are in
  `docs/measurements/strand-viewer-2026-12-11/frame.json`.

| Arm | Step GPU (ms) | Step encode, host (ms) | Draw GPU, lines / ribbons (ms) | Frame wall, lines (ms) | Build (s) |
|---|---|---|---|---|---|
| A small, 2,000 guides, 1 × 10 | 2.79 | 0.297 | 1.18 / 2.49 | 4.01 | 0.37 |
| B small, 8 × 24 columns, 1 × 10 | 3.41 | 0.416 | 1.12 / 2.46 | 4.67 | 0.19 |
| **S, 2,000 guides, 8 × 8 (paper; the page's default)** | **0.705** | **0.027** | 1.12 / 2.24 | **1.69** | 0.16 |
| S, 2,000 guides, 1 × 10 | 0.117 | 0.021 | 1.08 / 2.17 | 1.13 | 0.17 |
| S, 20,000 guides, 8 × 8 | 6.50 | 0.023 | 4.40 / 5.98 | 8.01 | 1.6 |
| S, 100,000 guides, 8 × 8 | 32.0 | 0.035 | 7.28 / 11.26 | 36.6 | 7.6 |

- **What the table says.**
  - At its paper setting, S's step costs a quarter of A's scored step on the GPU and an eleventh of its host encode, so
    a frame of S is 2.4× cheaper than a frame of A.
  - The draw is the same for every arm at 2,000 guides.
  - With more guides the draw grows (4.4 ms at 20,000, 7.3 at 100,000), though it draws the same 20,000 strands.
    - Likely cause: the guide triangles spread each strand's 12 reads over a larger buffer. This is not measured
      further.
  - At 100,000 guides the page runs at about ×0.23 real time. Its build takes 7.6 s, about 6.6 s of it the groom's path walk
    (66 µs a guide, timed in Node); the status line names each stage.
- **Not measured:** the page in a browser, and the cost of the old line meshes for S.

**Arm A with the inertial guess** (`scripts/strand-eval.ts --guess inertial`).
- Same scene, metrics and settings as §8.12. The adaptive columns and the kernel are §8.12's.
- Measurements are in `docs/measurements/strand-viewer-2026-12-11/`.

| | A adaptive, scored | A inertial, scored | A adaptive, paper | **A inertial, paper** | Kernel, paper |
|---|---|---|---|---|---|
| Peak stretch (hold) | 8.31% (2.98%) | 25.7% (25.7%) | 0.28% (0.13%) | 0.84% (0.21%) | 0.85% (0.27%) |
| Settle at 10 s | 0.40 m/s | 0.24 m/s | 0.050 m/s | 0.0042 m/s | 0.0011 m/s |
| M3, 5 min | fail: 6.2%, 0.44 m/s | fail: 27.2%, 0.25 m/s | fail: 0.19%, 0.051 m/s | **pass: 0.24%, 0.0016 m/s** | pass: 0.31%, 0.0010 m/s |
| Sag | 0.00005 mm | 27.0 mm | 0.00004 mm | 30.4 mm | 29.7 mm |
| Drawn drift at 10 s, RMS (max) | 98.7 (296) mm | 4.6 (22) mm | 40.1 (95) mm | 12.2 (40) mm | 10.2 (38) mm |
| M6 simulated p99 | 0.72 mm | 1.89 mm | 0.75 mm | 0.78 mm | about 0 |
| M7 inversions, 5 s / 10 s | 19.3% / 26.8% | 1.0% / 0.28% | 0 / 0.15% | 0 / 0 | 0 / 0 |

**What the rows say.**
1. **The adaptive guess is what locks arm A, as §8.12 predicted.** With the full prediction, A sags and returns:
   - at the paper setting, its sag, drift and settle are the kernel's, within a few millimetres;
   - it passes M3;
   - |q| − 1 stays at 1.3e-7.
2. **The inertial guess does not rescue the scored setting.** At dt 1/120 and 10 iterations, the hard stretch rows hold
   only 25.7%, even at rest: every step starts each vertex g·dt² (0.68 mm) low, and 10 iterations do not pull the
   chain back. Why it settles there is not investigated. A scored run would need the paper's substeps, or a step between
   the two settings, which are not measured.
3. **Cost.** The option changes one line of the warm start, so A at the paper setting still costs what §8.12 measured:
   24.7 ms of wall time a frame, against the kernel's 0.72 ms of GPU time.
   - That means A can match the kernel's quality, but not its cost.
   - A with the inertial guess was not timed separately.

**Not decided here.** Whether the inertial guess should become arm A's setting for any scored run (§8.6). It changes
§8.3's held-equal settings and is for the owner and lead. The library default stays adaptive, with no default-change
proposal.

### 8.14 The Hair gallery page (2026-12-11)

Branch `ste-3657-hair-gallery`, stacked on `ste-3657-strand-viewer` (§8.13). A single-purpose gallery page,
`examples/hair.html`, separate from the research viewer, which stays out of the gallery. It is listed under Large GPU
scenes as experimental. Hair stays v0.6 work. Headless Dawn on the **M4 Max only**; nothing here is a claim for the M1 or
the GTX 1080, and the page has **not been checked in a browser** by this work.

**What it is.**
- A head with a full head of hair: the sculpted head of §8.10 on a capsule bust (neck, shoulders, torso), the
  render-time strands and shading of §8.10, and 20,000 hairs drawn between the guides.
- Dragging the head moves the bust (a critically damped spring toward the pointer with a lean, capped at 1.6 m/s within
  a reach box); Shake (40° yaw at 1.5 Hz for 2 s) and Nod (20° pitch at 1 Hz for 1.5 s) play scripted gestures. The scene
  is `examples/hair-scene.ts` (no GPU) and `tests/hair-scene.test.ts`.
- Controls: style (short 0.12 m, shoulder 0.30 m, long 0.50 m), guide count (500 to 20,000; arm A up to 2,000), wind
  (an acceleration of up to 9 m/s² with gusts, added to gravity), Method (S or A), reset and pause.
- **Method S** is the per-strand kernel (§8.12) at the paper's 8 substeps × 8 iterations a 1/120 s step, built through
  `buildStrandKernel`, which the viewer's arm S now calls too. **Method A** is the library's World with rods on hard
  distance rows, at the scored dt 1/120 and 10 iterations with the adaptive guess and the viewer's opt-ins
  (`examples/hair-arms.ts`). Both read the same groom and neighbours. Arm B (the hair mesh) is not on the page and is not
  in its bundle: `tests/hair-scene.test.ts` walks the page's imports, and a production build's chunks for `hair.html`
  contain none of arm B's code (only `World.addTets`, the library's method, in the shared World chunk).
- The groom drapes each strand down the side of the shoulder ridge it falls on, so long hair does not start balanced on
  the ridge.
- **Render-time push-out.** Drawn hairs are interpolated between guides, so they can cut through the head where guides
  do not. Each drawn point is pushed out of the head sphere and the bust capsules (1.5 mm margin) in the vertex shader,
  through `HairInput.collide`. It moves points, not strands, so a pushed hair can kink at the surface.
- Library and shared code: `StrandSolver.configure()` also takes gravity and colliders (host side, checked; no WGSL
  change). The viewer's WGSL for arms A, B and S dumps byte-identical before and after the refactor (docs/API.md).

**A frame of the page** (`scripts/hair-gallery-probe.ts`, `docs/measurements/hair-gallery-2026-12-11/`).
- Setup as §8.13: three's WebGPURenderer on headless Dawn, light maps and view offscreen at 1920 × 1080 with 4× MSAA,
  20,000 hairs as lines, with the page's push-out. Each case runs the 10 s scripted motion (rest, a shake, release and a
  nod). The frame values are medians of frames 481–600 (the shake), each one 1/120 s step and the draw, with the queue
  drained after each. Step GPU is S's pass mean over steps 482–601, or A's profiled step every 6th frame.
- Under the GPU quiet lock, but other work outside the lock kept the GPU at 95–99% device utilization throughout (load
  average 11–30). A control rerun follows each value in brackets; where they differ by more than a few percent, read the
  lower one as nearer the device's cost. GPU errors 0 in both runs.

| Method, style | Guides | Step GPU (ms) | Draw GPU (ms) | Frame wall (ms) | Tips' return, RMS (max) |
|---|---|---|---|---|---|
| S short | 500 | 0.26 (0.28) | 0.79 (0.92) | 1.08 (1.13) | 9.5 (42) mm |
| S short | 2,000 | 0.82 (0.84) | 0.85 (0.98) | 1.65 (1.73) | 9.5 (43) mm |
| S short | 20,000 | 7.48 (7.74) | 1.25 (1.38) | 8.64 (9.11) | 9.5 (44) mm |
| S shoulder | 500 | 0.26 (0.28) | 0.98 (1.18) | 1.27 (1.40) | 9.9 (38) mm |
| **S shoulder (the default)** | **2,000** | **0.85 (0.86)** | **1.11 (1.31)** | **1.91 (2.05)** | **9.9 (38) mm** |
| S shoulder | 5,000 | 2.12 (2.01) | 1.31 (1.25) | 3.32 (3.12) | 9.9 (39) mm |
| S shoulder | 10,000 | 3.83 (4.22) | 1.44 (1.97) | 5.24 (5.98) | 9.9 (39) mm |
| S shoulder | 20,000 | 7.77 (11.5) | 2.23 (4.72) | 9.77 (15.1) | 9.9 (39) mm |
| S long | 500 | 0.26 (0.34) | 1.38 (2.82) | 1.69 (3.24) | 20.3 (129) mm |
| S long | 2,000 | 0.84 (0.94) | 1.51 (1.84) | 2.27 (2.76) | 20.3 (126) mm |
| S long | 20,000 | 7.55 (9.46) | 2.75 (3.60) | 10.2 (13.1) | 20.4 (131) mm |
| A short | 500 | 0.77 (1.63) | 1.05 (1.05) | 1.87 (2.49) | 47.5 (151) mm |
| A short | 2,000 | 1.70 (1.98) | 1.11 (1.11) | 2.92 (3.19) | 47.5 (123) mm |
| A shoulder | 500 | 0.82 (0.95) | 1.18 (1.18) | 2.10 (2.39) | 39.9 (106) mm |
| A shoulder | 2,000 | 2.86 (3.52) | 1.18 (1.25) | 4.29 (4.87) | 39.5 (103) mm |
| A long | 500 | 1.27 (1.29) | 1.77 (1.64) | 3.29 (3.22) | 62.4 (170) mm |
| A long | 2,000 | 4.24 (4.52) | 1.84 (1.97) | 6.50 (6.11) | 61.4 (160) mm |

The full matrix (every style at 500, 1,000, 2,000, 5,000, 10,000 and 20,000 guides for S, and up to 2,000 for A) is in
`probe.json` and `probe-control.json`. Host encode a step: S 0.03–0.06 ms, A 0.33–0.42 ms. Build: S 0.02–1.5 s (the
long groom at 20,000 guides is most of it), A under 0.2 s after the first. The first frame, which compiles the render
path and the solver, takes 0.3–0.8 s. Every case stays finite through the 10 s, and the tips' return is the same in both
runs to the micrometre.

**What the table says.**
- S's step grows linearly with guides (about 0.38 ms a 1,000 guides) and barely changes with the style's length
  (13 vertices short, 32 long); why is not investigated. At the default a frame costs about 2 ms of wall time headless.
- A costs 2–5× S's step at the same guide count on this setting, and its hair returns 3–5× further from rest
  (§8.12, §8.13: the adaptive guess at the scored setting locks the sag).
- The draw grows with length (likely because more of the screen is hair; not measured further) and with guides (the
  §8.13 effect).
- **Tips' return** is the RMS (largest) distance between the tips at 10 s and at 2 s (the rest before the shake). Short
  and shoulder hair settle back within 10 mm RMS. Long hair returns to 20 mm RMS, but a few strands that hang over the
  shoulder ridge keep creeping by about 1–2 mm/s at 20 s; they are what the largest value measures. Hair-to-hair contact
  would hold them; it is not in scope.

**Not measured or not checked.**
- The page in a browser: dragging against orbiting, the look, the push-out's kinks, the thumbnail and the real frame
  rate.
- Frame timings on an idle GPU; the values above are under other agents' load.
