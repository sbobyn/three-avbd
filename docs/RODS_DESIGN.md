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
