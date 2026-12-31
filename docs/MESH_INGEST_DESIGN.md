# Ingesting authored meshes into colliders — design proposal, 2026-12-06

Status: **proposal, awaiting the owner's approval, decision by decision (§9). No library, shader, solver, test or
fixture is changed by it.** No tracked issue yet (the lead will file one). Source inspected: `main` at `b63697c`
("STE-3767: Add stickByForce on the GPU (opt-in)"); every file named below is at that commit.

The owner's direction (Steven, 2026-12-06): "It will be important that we start supporting arbitrary / authored
meshes. We will need a way to ingest them / come up with configurable simplified mesh representations to make physics
cheaper."

What was run: reads and greps of the code and docs, one new CPU-only measurement script,
[`scripts/mesh-ingest-measure.ts`](../scripts/mesh-ingest-measure.ts), whose output is
[`docs/measurements/mesh-ingest-2026-12-06.json`](measurements/mesh-ingest-2026-12-06.json) (§2.3), and lookups of the
candidate libraries' own repositories and npm records on 2026-12-06 (§5, §7). **The script ran once on the M4 Max dev
machine; nothing here is a claim for the M1 or the GTX 1080.** No GPU step, browser or page was run. What I did not
verify is in §10.

## Conclusion first

- **Most of the ladder already exists; what is missing is the way onto it.** Boxes, spheres, capsules, 32-vertex
  hulls, 16-part compounds, static and kinematic triangle meshes, heightfields and an SDF mode are in the library.
  Nothing takes a render mesh and gives back one of them with a stated error. That function, its error report, a
  preview mesh and a file format for its result are the proposal.
- **One function, `cookCollider(mesh, { level })`, from cheapest to closest:** `'box'`, `'sphere'`, `'capsule'`,
  `'hull'`, `'parts'` (one shape per authored part) and `'decompose'` (automatic convex pieces). It returns plain
  data (the parts the library already accepts), the mesh's own mass properties, and a report of what it lost.
- **The first four levels need no dependency and little code.** The hull builder, its 32-vertex simplifier, the
  mass-property integrals, compound composition and a debug geometry for hulls are in the library today (§6).
- **Automatic decomposition does not need a new dependency to start.** The Rapier version this repository already
  uses for comparison runs (dev-only) ships a maintained Rust port of V-HACD with a JavaScript call. I measured it
  on four meshes (§2.3): it fits a bracket and a ring well inside the 16-part limit, and fails a thin-walled cup
  (22 parts asked for 16). It belongs in a build-time cook tool, never in the library core (§5, decisions 1 and 2).
- **Cook at build time into a sidecar file; allow the cheap levels at load time.** A sidecar next to the glTF
  leaves the artist's file untouched, reuses the scene spec's hull and compound-part records and its asset hash,
  and makes loading a parse (§4, decisions 3 and 6).
- **Do not raise the 32-vertex or 16-part limits now.** Both are set by contact-key bits that are full, and the
  quality of a many-part body is bounded first by another limit: only the 4 deepest touching part pairs of two
  bodies are kept (§2.4, decision 5).
- **Three gaps in the library block "thousands of instances of a cooked model"** and are small slices of their
  own: a compound cannot share one cooked shape between bodies, body pools take no compounds, and a body's centre
  of mass always comes from its collider, not its mesh (§4.4, §6, §8).
- **Ten small PRs** (§8), the first five needing no dependency and no authored asset.

## Terms

- **Render mesh:** the triangles drawn. **Collider:** what the solver collides. **Cook:** to compute a collider (or
  a static mesh's BVH) from a mesh once, ahead of stepping.
- **Hull:** a convex polyhedron (`convexHull`, at most 32 vertices). **Compound:** one rigid body of up to 16 box,
  sphere, capsule and hull parts (`World.addCompound`).
- **Convex decomposition:** cutting a concave mesh into a few convex pieces, each a hull part of a compound.
- **Sidecar:** a small file next to a model (`chair.glb` → `chair.collider.json`) holding its cooked collider.
- **Volume ratio:** the collider's volume over the mesh's. **Mesh beyond collider / collider beyond mesh:** the two
  one-sided distances between their surfaces, as a fraction of the mesh's bounding-box diagonal (§2.3 says how
  they are sampled).

## 0. What exists today, checked against the code

The lead's summary was: dynamic box, sphere, capsule, hull (at most 32 vertices), compound of up to 16 parts;
static triangle mesh and heightfield; an SDF path for concave shapes; no automatic way from a glTF model to any of
these. That is right. These qualifications matter for this design:

| # | Fact | Where |
|---|---|---|
| 1 | *(No longer so since 2026-12-30, STE-4440: they collide, as bodies and as parts.)* **Capsules and hulls cannot meet.** Capsule against hull is not collided. A World with a live native hull refuses capsules and the reverse; a compound cannot mix capsule and hull parts, nor join a World holding the other kind. So capsule ragdolls and hull props cannot share a World on a device where hulls are native, and a chair of capsule legs with a hull seat is refused everywhere. | `World.addCapsule`, `addHull`, `addCompound` (`src/lib/world.ts`); `capsuleHullCollisions: false` (`src/lib/capabilities.ts`) |
| 2 | **A native hull body needs nine storage buffers per stage;** WebGPU's default is eight. On an eight-buffer device it collides as its bounding box, with a warning. Hull *parts of a compound* collide as hulls on every device, and a one-part compound of a hull was 6-14% faster in a mixed pile than the native hull. | `addHull`; FINDINGS 2026-12-04 "Native hulls beside compounds" |
| 3 | **The SDF path is a mode of the whole World, not a shape.** With it on, the World refuses compounds, static meshes, heightfields, capsules, particles, targets and hinges. It cannot serve one concave prop among other content. | `World.enableSdfCollisions` |
| 4 | **Two bodies keep at most 4 touching part pairs** (the 4 deepest), each one manifold. | `GEOMETRY_SLOTS` (`src/avbd3d/gpu/wgsl-geometry.ts`); FINDINGS 2026-12-04 "Compounds keep their 4 deepest part pairs" |
| 5 | **Compounds are refused** as sensors, in a World with sensors, with fixed storage, with custom shaders and with a collision backend. | `addCompound` |
| 6 | **Body pools take boxes, spheres and hulls only,** and need fixed storage, which compounds refuse. There is no pooled compound or capsule. | `BodyTemplate` (`src/lib/pool.ts`) |
| 7 | **Hull records are shared between bodies given the same `HullShape` object. Compound records are not:** every `addCompound` composes its mass properties again and uploads its own child table (up to 784 bytes). | `acquireHull`, `acquireCompound` (`src/avbd3d/gpu/solver.ts`); `addCompound` |
| 8 | **`massProperties` overrides mass and principal moments only.** A body's centre of mass and principal axes are always its collider's. | `BodyOptions.massProperties` |
| 9 | Static meshes also move kinematically (`moveTo`), hold at most 2²¹ triangles, and a body tests at most 64 triangles of one mesh a step. | `addStaticMesh`; WORLD_COLLIDERS_DESIGN progress notes WC-6, WC-11 |
| 10 | `convexHull` is on the main entry; `hullFromTriangles` only on `three-avbd/advanced`; `cookTriangleMesh` on `three-avbd/queries`. | `src/lib/index.ts`, `advanced.ts`, `queries.ts` |
| 11 | Tet soft bodies exist (`World.addTets`, `latticeTets`: a box lattice of tets). No tetrahedraliser. | `src/lib/world.ts`, `src/avbd3d/ref/tet.ts` |

## 1. Use cases and what each needs

| Use case | What it needs | Fits today | Missing |
|---|---|---|---|
| **Props poured at scale** (thousands of instances of a few models: rocks, crates, bottles, debris) | The cheapest shape that looks right, cooked once per model, shared by every instance; a pool for churn | Box, sphere, hull (shared record, poolable) | The cook and its error report; shared and pooled compounds for concave props (§4.4) |
| **Furniture and vehicles** | A few parts that follow the model's own structure (seat, back, legs; chassis, cab); wheels stay separate bodies on hinges | Compounds; the compounds page runs 10,000 | Parts from glTF nodes; an authored-collider naming convention; the capsule-hull rule limits the mix (§0 fact 1) |
| **Characters** | Per-bone proxies, driven by animation or as a ragdoll | `World.bindSkeleton` takes capsule, sphere and box proxies per bone, written by hand | Fitting those proxies from the skin weights (§8 MI-10); needs an authored character |
| **Static level geometry** | The triangles themselves, cooked; fewer of them where the render mesh is denser than collision needs | `addStaticMesh` (cook, BVH), heightfields, cooked-mesh queries | Simplification before the cook (§7); a cooked cache on disk (the cook is 2.9 s at 1M triangles: WORLD_COLLIDERS_DESIGN §8.1) |
| **Destruction pieces** (three-destruction, a sibling project, read only here) | A hull per fracture piece, hundreds born at once, chunks as compounds | Hulls were built for this (FINDINGS 2026-09-25: pieces have 10-30 vertices); pools | Nothing in this proposal is required; shared compound shapes (§4.4) help chunks. That project's lead decides its use. |
| **Soft bodies and flesh** | A tet mesh inside the surface, and the surface bound to it | `addTets` on tets the caller supplies; `latticeTets`; `TetMesh` draws the tets' own surface | A tet mesh for an authored shape. TetGen and fTetWild may not be added to this repository. That leaves three routes: (a) **a lattice clipped to the mesh** (voxelise, keep cells inside, 5 tets a cell: code we can write, blocky surface, the render mesh embedded in it by barycentric weights); (b) **tets made outside this repository** by the asset pipeline with any tool, read here as `{ positions, tets }` from a sidecar or `.node`/`.ele` text (SOFT_BODY_DESIGN already scopes that reader); (c) nothing automatic. This proposal covers rigid colliders; (a) and (b) are named so the sidecar format leaves room for a `tets` block (§4.2), and are otherwise SOFT_BODY_DESIGN's to plan. |

## 2. The ladder of representations, cheapest first

### 2.1 What each rung is and costs

Costs are this repository's own measurements on the M4 Max (Dawn, Metal), cited by FINDINGS entry. They are not
comparable across rows as a benchmark (different scenes, dates and builds); they show the order of magnitude.

| Rung | What the solver holds per body | Cost per contact pair, measured | What it loses |
|---|---|---|---|
| **1. Fitted primitive** (box, sphere, capsule) | The body record only; no geometry buffer | The baseline. Box against slab: about 3-6 ns a pair of narrowphase, amortised over a parallel dispatch; 64,000 boxes resting at 1.1-1.5 ms a step (WORLD_COLLIDERS_DESIGN §8.2) | Everything but extent. A box is 2.1-5.3× the mesh's volume on the four test meshes (§2.3) |
| **2. One convex hull, ≤ 32 vertices** | A hull record, shared by all instances of the model: at most 289 vec4 (4.6 KB) at 32 vertices | 80 hulls in a heap: collision phase about 0.9 ms a step at 14 vertices each, 2.2 ms at 25, against 0.07 ms for 40 boxes (FINDINGS 2026-09-25 "Convex hull shapes"). On a static mesh, a pour of 4,096 boxes and hulls costs 2× the same pour on box walls (5.12 against 2.55 ms a step), all of it hull narrowphase (WORLD_COLLIDERS_DESIGN, 2026-12-04 "where WC-6's pour time goes") | Every concavity: holes, hollows, inside corners are filled. Curved surfaces beyond 32 vertices: the bumpy rock's full hull has 416 vertices; the 32 kept give 96.8% of the mesh's volume and leave the mesh up to 3.2% of its diagonal outside the hull |
| **3. A shape per authored part** (hull or fitted primitive per glTF node, ≤ 16) | One compound record (≤ 784 B, per body today: §0 fact 7) plus each hull part's shared record | Primitive parts: 2,000 compounds (about 10,000 parts) at 4.1 ms a step, 10,000 (about 50,000 parts) at 6.0-6.3 ms on a heightfield (FINDINGS 2026-12-04 "Compounds page"). Hull parts cost as rung 2 per touching part pair | Concavity inside a part. Anything past 16 parts, and past 4 touching part pairs between two bodies (§2.4). Needs a model whose parts are meaningful |
| **4. Primitive fitting per part** | As 3, with no hull records | As 3's primitive figures: the cheapest way to hold a concave shape | Each part's shape, by rung 1's margins; good for boxy furniture, poor for round or tapered parts |
| **5. Automatic convex decomposition, ≤ 16 hulls** | As 3, hull parts | As 3 with hull parts. Not measured in a pour: no decomposed model has been stepped (§10) | A cook that takes seconds and a tool that must be chosen (§5). Thin shells need more than 16 pieces (§2.3, the cup) |
| **6. SDF** | A voxel field per model: 16 B a grid node, up to about 0.9 MB at the default resolution 32 and 5.5 MB at 64 (a cube; less for a flat shape) (SDF_BAKING: three padding cells a side) | 27 mesh-quality bunnies at 3.5-3.8 ms of physics a frame (SDF_BUNNY_PERFORMANCE; a browser run on the M4 Max): roughly a hundred times fewer bodies than the rows above for the same time, in a different scene | The rest of the library (§0 fact 3). Features smaller than a cell. Needs a closed, consistently wound mesh |
| **7. Static triangle mesh, simplified** | About 40 B a triangle in the geometry buffer (WORLD_COLLIDERS_DESIGN §1.1), plus its BVH; a heightfield is a 40th of that for terrain | The 2× of rung 2's mesh pour for hulls; with boxes only 2.42 against 1.95 ms. 10,000 boxes on a moving mesh at 1.3 ms a step (FINDINGS 2026-12-04 "Kinematic meshes") | It cannot be dynamic. One-sided by default. Simplification moves the surface by its error bound (§7) |

Reading the ladder: **rungs 1-4 are composition of things the library has; rung 5 is the only one that needs an
algorithm we do not have; rung 6 is a different World.** A dynamic triangle mesh is not on the ladder and is not
proposed: triangle-against-triangle contact between moving bodies is what the SDF mode exists to avoid.

### 2.2 Which rung for which asset (the default the cook would suggest)

| The mesh | Suggested level |
|---|---|
| Convex or nearly so (rock, crate, barrel, fracture piece) | `'hull'`; `'box'`, `'sphere'` or `'capsule'` when its error is within tolerance |
| Built of distinct parts (chair, table, cart, anything an artist modelled as pieces) | `'parts'` |
| One concave piece with thick features (bracket, ring, arch, hook) | `'decompose'` |
| Thin-walled and hollow, where things must go inside (cup, bucket, pipe) | `'decompose'` with a hand check, or authored collider parts; SDF only if the World can be an SDF World |
| Never moves | static mesh, simplified |

### 2.3 Measured: what each rung loses on four meshes

[`scripts/mesh-ingest-measure.ts`](../scripts/mesh-ingest-measure.ts), one run, M4 Max, Node 25, CPU only. **The
machine was busy with other sessions' jobs (load average 29-36), so the cook times are upper figures; the error
columns do not depend on load.** Meshes are made in the script with three.js generators, welded, closed (0 open edges). `'box'` is the
box of the vertices along the mesh's principal axes; `'hull'` is `convexHull`; decomposition is V-HACD as the
dev-only Rapier 0.21.0 ships it (`ColliderDesc.convexDecomposition`, default parameters but part count and voxel
resolution), each piece then passed through `convexHull` (so capped at 32 vertices). Mass properties are the
library's `composeCompound`, compared with the mesh's own at equal mass.

*Mesh beyond collider:* the farthest mesh vertex outside every hull (a lower bound past edges). *Collider beyond
mesh:* the farthest sample of the hulls' surfaces (vertices, edge midpoints, face centroids) that lies outside the
mesh, from the mesh's surface. Both sampled, as a share of the bounding-box diagonal.

| Mesh | Level | Parts | Volume ratio | Moment error | Centre of mass shift | Mesh beyond collider | Collider beyond mesh | Cook |
|---|---|---|---|---|---|---|---|---|
| **Rock** (bumpy ellipsoid, 3,380 triangles, full hull 416 vertices) | box | 1 | 2.31 | 93% | 1.6% | | | |
| | hull | 1 | 0.968 | 4.8% | 0.2% | 3.2% | 4.3% | 0.18 s |
| | decompose, asked 16 | 11 | 0.999 | 1.3% | 0.03% | 1.3% | 1.7% | 0.46 s |
| **Bracket** (an L, 20 triangles) | box | 1 | 2.86 | 52% | 2.6% | | | |
| | hull | 1 | 1.64 | 23% | 6.1% | 0 | 25.5% | < 1 ms |
| | decompose, asked 16 | 3 | 1.024 | 1.5% | 0.3% | 0 | 0.95% | 0.03 s |
| | the same, 128 voxels | 3 | 1.001 | 0.1% | 0.01% | 0 | 0.47% | 0.31 s |
| **Ring** (torus, 1,536 triangles) | box | 1 | 2.14 | 14% | 0 | | | |
| | hull | 1 | 1.22 | 36% | 0 | 3.3% | 17.9% (the hole) | 0.13 s |
| | decompose, asked 16 | 11 | 0.986 | 3.0% | 0.05% | 1.4% | 2.3% | 0.45 s |
| **Cup** (lathed, 4-5 cm wall on 0.9 m, 384 triangles) | box | 1 | 5.26 | 12% | 5.2% | | | |
| | hull | 1 | 3.60 | 37% | 6.3% | 0.5% | 25.6% (the cavity) | 6 ms |
| | decompose, asked 8 | **16** | 1.54 | 9.5% | 0.4% | 0 | 7.3% | 0.39 s |
| | decompose, asked 16 | **22** | 1.29 | (does not fit) | | 0 | 2.3% | 0.44 s |

Readings:
- **A hull is right for the rock and wrong for the other three**, by 17-26% of the diagonal and 22-260% of the
  volume. A box is never within 2× the volume.
- **Decomposition into the 16-part budget works for the bracket and the ring** (volume within 2.4%, moments within
  3%, surfaces within 2.3%) **and not for the cup**: at 16 parts its walls are 54% too voluminous and 7% of the
  diagonal out; the fit that tracks the cavity took 22 parts, which one compound cannot hold.
- **The part-count option is not a hard limit in this port:** asked for 8 it returned 10, 3, 11 and 16 parts (rock, bracket, ring, cup); asked
  for 16 it returned 11, 3, 11 and 22. A cook must enforce the limit itself (merge the smallest neighbours and
  re-hull, or fail with a clear message). Why the count is exceeded was not investigated.
- **Every curved piece hits the 32-vertex cap:** pieces came back with up to 203 vertices before `convexHull`
  reduced them. The figures above are after the cap, so they include its loss.
- **More voxels did not help the round shapes** (rock and ring unchanged at 128, 3-4× slower) and did help the
  bracket's flat faces. Cook times are 0.03-0.6 s at 64 voxels and 0.3-2.1 s at 128, one thread, WebAssembly.
- `convexHull` took 0.18 s on the rock's 1,692 points (first call, cold); the same call on 194 points took 6 ms.

### 2.4 How the two limits bound quality, and what raising them would cost

**32 vertices per hull** (`MAX_HULL_VERTICES`, `src/avbd3d/hull.ts`). A hull with more is replaced by the hull of 32
of its vertices, chosen by farthest-point sampling, so the simplified hull is always inside the full one. For a
1 m rock that is the 3.2% above: a few centimetres. It is set by two things:

- *Cost.* The narrowphase is one GPU thread a pair and costs faces × vertices plus edges × edges; at 32 vertices a
  hull has at most 60 faces and 90 edges. At 64 it would be 124 and 186: about 4.2× the worst-case work of a hull
  pair (60·32 + 90² ≈ 10,000 tests against 124·64 + 186² ≈ 42,500), and a dispatch waits for its slowest thread. The
  measured step from 14 to 25 vertices was 2.4× the collision time (§2.1).
- *Contact keys.* A compound hull part's contact key holds the feature in 18 bits: two 6-bit face indices or two
  7-bit edge indices (`src/avbd3d/gpu/compound-keys.ts`). 124 faces need 7 bits each, 2 more than there are. The
  bits above are taken (child indices at 18-25, flags at 26-29 and 31). So 64 vertices means hashing face indices
  (losing warm starts on collisions, as clipped-point indices above 15 already do) or a wider key, which changes
  the contact record. Native hull keys have 8-bit fields and would hold 64. Pools, compounds and the scene spec
  each check the 32 as well.

**16 parts per compound** (`MAX_COMPOUND_CHILDREN`, `src/lib/compound.ts`). A part index is 4 bits of the key, for
each body (bits 18-25). 32 parts need 2 more bits; the bits above are flags (26-29 and 31), and I found no use of
bit 30 but did not establish that it is free. Two compounds also
test every part pair's bounding spheres in one thread: 256 tests at 16 parts, 1,024 at 32.

**The limit that bites first is neither: two bodies keep 4 touching part pairs.** On the compounds page 1-4% of
touching compound pairs had more than 4 (interlocked jacks up to 21), and the dropped pairs rested centimetres
inside each other until the 4 deepest were kept (FINDINGS 2026-12-04). A 16-hull decomposition resting in another
one's hollow is exactly that case. Raising the 4 to 8 adds up to 4 more manifolds a pair to staging (288 B each)
and to the solve.

**Recommendation (decision 5): raise nothing now.** Where 16 hulls are not enough: prefer primitive parts (cheaper
per part), split the model into two compounds joined by a fixed joint (more bodies and a joint, and they collide
with others as two bodies), or accept a coarser fit. Measure a pour of decomposed models (MI-8) before reopening
either limit; if one is reopened, the 4 touching part pairs come first.

## 3. One configurable entry: `cookCollider`

A pure CPU function over plain arrays: no World, no GPU, no three.js types required (a `BufferGeometry` or an
`Object3D` is accepted for convenience, as `addStaticMesh` and `bindSkeleton` accept three.js objects).

```ts
import { cookCollider, colliderGeometry } from 'three-avbd/cook';   // a new entry, see decision 2

const cooked = cookCollider(source, {
  level: 'hull',                 // 'box' | 'sphere' | 'capsule' | 'hull' | 'parts' | 'decompose' | 'auto'
  maxParts: 16,                  // 'parts' and 'decompose': at most 16, the compound limit
  maxVertices: 32,               // per hull: 4 to 32
  tolerance: 0.02,               // 'auto' only: accept the cheapest level whose surface error is within this
                                 // share of the bounding-box diagonal (or { metres: 0.01 })
  partShape: 'hull',             // 'parts': 'hull' | 'box' | 'fit' (cheapest primitive within tolerance, else hull)
  mass: 'mesh',                  // 'mesh': the mesh's own mass properties when it is closed; 'collider': the parts'
  density: 500,
  decomposer,                    // 'decompose' only: the function that cuts (decision 1); absent, it throws
});

cooked.parts;        // CompoundPart[]: exactly what World.addCompound takes; one part for the first four levels
cooked.hulls;        // the HullShape objects the hull parts share
cooked.mass;         // { mass, centerOfMass, inertia } of the mesh, or null when the mesh is open (§6)
cooked.report;       // below
cooked.source;       // { hash, triangles, vertices }: the mesh it was cooked from (sceneAssetHash's layout)

const body = world.addCollider(cooked, { position, rotation });      // one body; a hull or compound as fits
scene.add(new THREE.LineSegments(colliderGeometry(cooked)));         // the preview, over the render mesh
```

**Source.** `{ positions, indices? }`, a `BufferGeometry`, or for `'parts'` a list of `{ name, positions, indices?,
matrix }` (what a glTF scene's meshes flatten to; a helper walks an `Object3D`). Transforms are applied; scale is
baked into the points, since the solver has no scaled shapes.

**Levels.**

| Level | What it does | Code that exists |
|---|---|---|
| `'box'` | The box of the vertices along the principal axes of the mesh (or of its hull when open) | `principalInertia` |
| `'sphere'`, `'capsule'` | The smallest enclosing sphere; a capsule along the longest principal axis, radius from the farthest vertex off it | new, small |
| `'hull'` | `convexHull` with the vertex budget | `convexHull` (the budget is fixed at 32 today: a parameter is new) |
| `'parts'` | One shape per source part, placed by its matrix; more than `maxParts` merges the smallest neighbours into one hull and says so in the report | `composeCompound` |
| `'decompose'` | Calls `decomposer(mesh, { maxParts })`, then enforces `maxParts` and `maxVertices` itself (§2.3) | none in the library, by design (§5) |
| `'auto'` | Tries box, sphere, capsule, hull in that order and stops at the first within `tolerance`; never decomposes unless a `decomposer` is given | the report |

**Authored colliders win.** When a source part's name marks it as a collider, only those parts are cooked and they
are not drawn: the convention proposed is a `collider` flag in the node's glTF `extras` or a `UCX_` name prefix
(Unreal's FBX convention, from memory: §10). An artist's five boxes beat any automatic result.

**The report** (always present, every figure in the mesh's units unless a ratio):

```ts
cooked.report = {
  level: 'hull', parts: 1, hullVertices: [32],
  volume: { mesh: 0.338, collider: 0.327, ratio: 0.968 },       // mesh: null when the mesh is open
  surface: { meshBeyondCollider: 0.042, colliderBeyondMesh: 0.055, diagonal: 1.3, samples: 4096 },
  mass: { centerOfMassShift: 0.003, momentError: 0.048 },        // collider against mesh, at equal mass
  mesh: { closed: true, openEdges: 0, nonManifoldEdges: 0, degenerate: 0 },
  notes: ['hull simplified from 416 to 32 vertices'],
};
```

The two surface distances are the measurement script's, with the exact point-to-hull distance in place of its
lower bound and area-weighted samples. They are one-sided on purpose: "the mesh pokes out" (things sink in
visibly) and "the collider pokes out" (things float or cannot enter a hollow) are different defects.

**Preview.** `colliderGeometry(cooked)` returns one `BufferGeometry` of line segments (or triangles) for all parts,
in the source's frame, so it sits on the render mesh with no transform. `hullGeometry` exists for hulls; boxes,
spheres and capsules use three.js's own geometries. `BodyMesh` already draws compounds' parts where they were given
(FINDINGS 2026-12-04 "Compounds drawn and queried"), so a running World can show colliders over render meshes too.

**`World.addCollider(cooked, options)`** is sugar: `addBox`, `addSphere`, `addCapsule` or `addHull` for a one-part
result where that is cheapest, else `addCompound`, with the pose placing the source mesh's frame as `addHull` and
`addCompound` already do, and `massProperties` from `cooked.mass` (within §6's limit).

## 4. Where cooking runs

### 4.1 Build time, load time, or both

| | Build time (Node script → sidecar) | Load time (in the page, in a worker) |
|---|---|---|
| Cost to the player | A JSON parse; hulls arrive built | The cook itself: milliseconds for a box, up to 0.2 s for a hull of a dense mesh, seconds for a decomposition (§2.3) |
| Cost to the author | A command in the asset build; the sidecar is reviewed and committed like any asset | None |
| What it suits | Decomposition, static-mesh simplification and BVH cooks, anything checked by eye, anything shipped | Box, sphere, capsule, hull and `'parts'` of models that arrive at run time (user uploads, generated content) |
| Dependencies | May use heavy tools; they never reach the page | Only what the library carries |

**Recommendation (decision 3): both, with one function.** `cookCollider` is the same code in Node and in a worker.
A script, `scripts/cook-collider.ts` at first, runs it over glTF files and writes sidecars. In the page,
`cookColliderInWorker` mirrors the SDF path's `bakeVoxelSdfInWorker` (`src/avbd3d/ref/sdf/worker.ts`) for the cheap
levels. Decomposition is offered at build time only until someone needs it in a page.

Reading a glTF in Node needs a parser. three.js's `GLTFLoader` expects browser globals for textures; the script can
read positions and node transforms from the JSON chunk and buffers directly (meshes only, no Draco or meshopt
compression at first), which is a few dozen lines and no dependency. That limit goes in the script's usage text.

### 4.2 The sidecar (decision 6)

`chair.glb` → `chair.collider.json`, one per model file:

```jsonc
{
  "format": "three-avbd-collider", "version": 1,
  "cooker": { "name": "three-avbd/cook", "version": "…", "decomposer": null },
  "source": { "file": "chair.glb", "hash": "sha256:…", "triangles": 1840 },      // sceneAssetHash of the mesh arrays
  "options": { "level": "parts", "maxParts": 16, "maxVertices": 32, "mass": "mesh" },
  "hulls": [ /* HullSpec, exactly the scene spec's */ ],
  "colliders": {
    "Chair": {                                    // by glTF node name: one dynamic body each
      "parts": [ /* CompoundPartSpec, exactly the scene spec's; "hull" indexes "hulls" */ ],
      "mass": { "volume": 0.012, "centerOfMass": [0, 0.41, 0.02], "inertia": [/* 9, unit density */] },
      "report": { /* §3 */ }
    }
  }
  // room for later blocks, each optional: "static" (a simplified triangle list by hash), "tets", "bones"
}
```

Why this shape:
- **It reuses records that exist.** `HullSpec` and `CompoundPartSpec` are the scene spec's
  (`src/scene/spec.ts`); the validator, JSON rules and hash are written. A sidecar's collider drops into a scene
  spec's `hulls` and `bodies[].compound.parts` unchanged.
- **The artist's file is not rewritten.** Writing into glTF `extras` means re-exporting the `.glb` with a writer
  (a dependency), and a re-export from the modelling tool silently drops the cook. A sidecar goes stale visibly:
  the `source.hash` no longer matches, and the loader says so (as `SceneAssetError` does for meshes).
- **It is not the Khronos physics extension.** `KHR_physics_rigid_bodies` and its shapes extension were listed as
  drafts where I could find them, with shapes reported to be moving into glTF 2.1 (§10: not checked against the
  Khronos registry itself). Reading that extension into the same `cooked` object can be added when it settles; it
  has no place for hull face and edge tables or an error report, so it would not replace the sidecar.
- **Size.** A 32-vertex hull is about 5 KB of JSON; a 16-hull collider about 80 KB. Acceptable for tens of models;
  a binary block is a later option if a game ships thousands of distinct colliders.

### 4.3 Caching

- **Build time:** the sidecar is the cache. The cook script skips a model whose sidecar has the same source hash,
  options and cooker version.
- **Load time:** the library holds no persistent storage (API.md "Entries, persistence and assets") and should not
  start. `cookCollider` returns JSON-able data; a page that wants to keep it stores it itself (Cache API or
  IndexedDB) under `source.hash` + options. A `Map` from that key to the cooked object within one page load is
  enough inside the library, so two loads of one model cook once.
- **Determinism:** the cook must give the same bytes for the same input on the same build (acceptance, MI-5), or
  hashes and review diffs mean nothing. `convexHull` is deterministic already; a decomposer with random sampling
  (CoACD) needs its seed fixed.

### 4.4 The scene spec and instancing

- **Scene spec.** A dynamic body cooked from a mesh is, in the spec, the hull or compound it became: no new body
  shape. One optional addition: `bodies[].collider: { asset, hash, node }`, naming the sidecar it came from, so
  `describe` can write a reference in place of repeating 16 hulls for each of 10,000 bodies, resolved through
  `World.load`'s `assets` as meshes and heightfields are. That is a spec version bump under the existing rule (only
  specs that use it get the new version).
- **One cooked shape, thousands of bodies.** Hulls already work: every body given the same `HullShape` shares one
  record, and `BodyPool` takes a hull template. Compounds do not (§0 facts 6 and 7). Three slices close it:
  1. *Shared compound shapes* (MI-3): `addCompound({ shape })` taking a composed compound, so the parts are
     validated and composed once and every instance points at one child table.
  2. *Pooled compounds*: needs compounds on fixed storage first (refused today because fixed storage does not plan
     their contacts). Named here, not planned: it is a storage-planning change, not an ingest one.
  3. *One-part compounds for single hulls* where the device has eight buffers: `addCollider` can choose that form
     itself (§0 fact 2).
- **Drawing.** Instances draw their render mesh; `BodyMesh` draws colliders. Matching a render instance to its
  body's pose needs the offset between the mesh's frame and the body's (the centre of mass, turned to the principal
  axes); `cooked` carries it, as `HullShape.center` and `rotation` do for hulls today.

## 5. Convex decomposition, the options compared

Facts below were read on 2026-12-06 from each project's own repository or npm record unless marked. "Quality" is
the authors' or my small measurement, as marked; I ran only the Rapier port.

| | V-HACD (original C++) | V-HACD as Rapier ships it | CoACD | Our own |
|---|---|---|---|---|
| **Algorithm** | Voxelise the mesh, split recursively on axis-aligned planes that most reduce concavity, hull each piece | The same, ported to Rust in `parry` | Cut the mesh itself with planes chosen by a tree search (MCTS) against a concavity measure built to keep collision behaviour; merge afterwards | (a) recursive plane splits scored by hull volume minus piece volume, on voxels; or (b) voxels merged greedily into boxes |
| **Licence** | BSD-3-Clause | Apache-2.0 (parry, Rapier) | MIT; bundles CDT (MPL-2.0); its mesh-repair step pulls OpenVDB, Boost, zlib and spdlog, behind a build switch | ours |
| **Maintenance** | **Deprecated by its authors:** the README says end-of-life, development moved to CoACD (README change July 2025; last push 2025-09-18) | parry last pushed 2026-10-06; Rapier's npm 0.21.0 published 2026-09-25 | Active: last push 2026-12-03; real-metric mode added 2026-04 | ours |
| **Size** | Version 4 is one header, `VHACD.h`, 260 KB of source | Inside Rapier's WebAssembly: 3.1 MB for the whole engine (`@dimforge/rapier3d` 0.21.0), not separable through npm | A C++ project of several libraries; no size as WebAssembly is known (nobody publishes one) | a few hundred to a thousand lines |
| **JavaScript / WASM package** | `vhacd-js` 0.0.1 (2022-12, BSD-3, repository last pushed 2024-02): one release, tarball 42 MB unpacked with a Windows executable inside. Not usable as a dependency | **Yes, and already installed here** as the dev-only comparison dependency: `ColliderDesc.convexDecomposition(vertices, indices, params)` | **None found.** Distributed as a Python package (`pip install coacd`), C++ and a Unity package | n/a |
| **Where it would live** | nowhere | the cook script, dev-only; or an optional `three-avbd-cook` package that depends on Rapier | outside this repository: the asset pipeline runs the Python package and writes our sidecar; or a WebAssembly build we would own | the library's `cook` entry |
| **Quality on game assets** | Known for many pieces and over-full hulls on thin parts (general reputation, not measured here) | Measured (§2.3): bracket and ring good at 3 and 11 parts; cup needs 22; the part limit is not honoured | The authors report fewer parts at equal error than V-HACD and better preservation of holes and gaps (their paper and README; **not measured here**) | (a) fine for brackets, arches, furniture cut on axis planes; poor on rings, organic shapes and thin shells. (b) boxes only: right for blocky architecture, wrong for anything round |
| **Guarantees we need** | | Must add: part limit, 32-vertex cap, determinism check | Has a part limit (with merging) and a per-hull vertex limit option; random by default, seed option | By construction |
| **Effort** | | **Small:** the measuring script already calls it; add the limit enforcement and the sidecar writer | Python route: small here (a converter from its output to the sidecar), plus Python in the asset pipeline. WASM route: an Emscripten toolchain and a build we maintain, medium to large, and it could not be tried on this machine (no software installs) | (a) about a week of worker time with tests, then tuning with no end date; (b) a few days |

Other things looked at: `manifold-3d` (Apache-2.0, maintained, a WebAssembly solid-geometry kernel) could do the
plane cuts for an in-house splitter but is a 2.8 MB dependency with its own dependencies; not proposed.
`convexed` on npm describes itself as work in progress (search result only, not opened). CoACD's README also
announces a GPU successor (CuACD, 2026-09); it targets desktop GPUs through other toolchains and is out of scope.

**On the owner's question** (why would decomposition need a large dependency or build): it does not have to. The
accurate version of the lead's answer is: V-HACD itself is one 260 KB header but is now abandoned upstream; a
maintained port of it is already inside a package this repository installs for comparison runs; the heavy one is
CoACD, which has no browser build at all. And because cooking is a build step, none of it reaches the library or
the page either way.

**Recommendation (decision 1).** Three steps, each stopping if the one before is enough:
1. **Ship `'decompose'` as a hook** (`decomposer` option): the library has no decomposer and no dependency.
2. **In the cook script, pass Rapier's V-HACD as the decomposer** (dev-only, already installed, Apache-2.0),
   with our own enforcement of 16 parts and 32 vertices. This covers thick concave props today.
3. **When real authored assets exist, run CoACD's Python package over the same assets in the asset pipeline** and
   compare reports side by side (the report makes that a table, not an opinion). Adopt it there if it wins. Write
   our own splitter only if both fail on assets we care about, or if decomposition must run in the page.

## 6. Mass properties from a mesh

**Closed mesh.** Volume, centre of mass and the full inertia tensor are exact sums over the triangles (a signed
tetrahedron from the origin to each: the divergence theorem). The library has this code, private, inside the hull
builder (`mergeTriangles` in `src/avbd3d/hull.ts`, over a hull's own faces) and nothing exported for a general
mesh; the measurement script carries a 20-line copy for arbitrary triangles. `principalInertia` (`src/lib/inertia.ts`) turns the tensor
into principal moments and a frame; `composeCompound` sums parts by the parallel-axis rule. So the pieces exist;
what is missing is one exported `meshMassProperties(positions, indices)` (MI-1).

**What "closed" must mean.** Every edge shared by exactly two triangles, wound oppositely, after welding. The
static-mesh cook already counts boundary and non-manifold edges (`cookTriangleMesh`'s report); the same pass
serves. A mesh that is closed but inward-wound has negative volume: flip it and say so.

**Open, non-manifold or self-intersecting meshes** (most game art: separate shells, interpenetrating parts, single
-sided cloth and leaves). The integral is then wrong, sometimes subtly (overlapping shells count twice). In order:

1. **Use the collider's mass properties** (what the library does today for every shape), scaled to a mass the
   author gives. This is the default whenever the mesh is not closed, with a note in the report.
2. **Voxelise and count** (the SDF path's `finalizeSdf` does exactly this over a baked field: volume, centre of
   mass and tensor by sampling cells, resolution 4-128). Robust to overlapping closed shells; still needs an
   inside-outside test, which the baker's winding votes give for near-closed meshes.
3. **Let the author state mass and, optionally, centre of mass.** Always allowed; most games set mass by hand.

**The gap (§0 fact 8).** Even with the mesh's exact properties in hand, a body can only take its mass and
principal moments from them. Its centre of mass and principal axes are the collider's. For the cup under a hull
that is a 6% shift of the centre of mass and a 37% moment error; the override fixes the second and not the first.
Closing it means a compound whose parts are placed about a *given* centre of mass and frame, not the composed
one: `composeCompound` already re-expresses parts in a frame it computes, so the change is to accept that frame
from outside (MI-6, opt-in, defaults untouched). Decision 7 asks whether mesh mass or collider mass is the default.

**Overlaps.** `composeCompound` counts overlapping parts twice, by documented rule. Decomposition pieces overlap a
little (the cup's ratio above 1 is partly that). With `mass: 'mesh'` this does not matter; with `'collider'` the
report's volume ratio shows it.

## 7. Mesh simplification

**For hulls.** Already in the library: `convexHull` keeps the 32 vertices that are farthest apart. It always
shrinks the hull (3% of volume on the rock). Two cheap improvements, both optional and neither proposed for the
first slices: push the kept faces out so the simplified hull contains the full one (conservative: nothing visible
pokes out, at the cost of floating slightly), or choose vertices by volume lost in place of distance. The report
makes the need measurable first.

**For static geometry.** Render meshes are often 10× denser than collision needs, and static-mesh cost is per
triangle: memory (40 B each), cook time (2.9 s of BVH build at 1M) and the 64-triangle cap a large body hits on
fine triangles (WORLD_COLLIDERS_DESIGN WC-6).

| | What it is | Licence | Fitness |
|---|---|---|---|
| **meshoptimizer** `simplify` | Edge-collapse with a quadric error, a target count *and* an error bound, and it reports the error reached; options to lock borders and to prune small floating pieces; `simplifySloppy` for a fast vertex-clustering pass that ignores topology | MIT. Upstream active (last push 2026-12-04; npm `meshoptimizer` 1.3.0, 2026-09-25, 313 KB unpacked, no dependencies) | **The right tool.** It is already on disk: three.js 0.187 (our pinned dev version) ships it as `three/addons/libs/meshopt_simplifier.module.js`, a 55 KB module with the WebAssembly embedded, labelled "built from meshoptimizer 1.1". The reported error is the bound our report needs |
| three.js `SimplifyModifier` | In 0.187 a thin wrapper over the same meshoptimizer module (it was a slower pure-JS collapse in older releases, from memory). Takes "vertices to remove", weights normals and UVs into the error, and does not return the error | MIT | Use the module underneath directly: collision wants positions only and the error back |
| Our own | Vertex clustering on a grid | ours | Only as a fallback where WebAssembly is unwanted; no error bound worth reporting |

**Proposed use** (MI-7): the cook script simplifies static meshes with meshoptimizer, borders locked, to an error
bound given in metres (default about 1 cm), then runs the existing `cookTriangleMesh`. The peer dependency on
three.js is `>= 0.186`; whether 0.186 carries the same module was not checked, so the script imports it from the
installed three.js and says which version it found. At build time this adds no dependency. Load-time use would
make the library import a three.js addon; not proposed.

Simplification must not open holes a body can fall through: locked borders, the reported error, and a fall-through
count in the acceptance pour (the unsimplified mesh as the control) cover that.

## 8. Phased plan

Owner's rule: one demo per feature, each at scale. Every asset below is made in code or fetched by a script with
its licence recorded; nothing is committed without one. The asset library is a separate private repository, not
yet specified, and no slice before MI-10 waits for it. Bounds are provisional until each slice's first run, as in
WORLD_COLLIDERS_DESIGN §9.2; all on the M4 Max unless the owner runs them elsewhere. Pages are not viewed on this
machine (remote QA only).

| Slice | What | Demo, at scale | Acceptance (measurable) | Needs |
|---|---|---|---|---|
| **MI-1** | `meshMassProperties` and the closed-mesh check, exported; `convexHull` takes a vertex budget (4-32, default 32) | none of its own (shown by MI-2) | Box, tetrahedron: volume, centre and tensor to 1e-12 relative (f64). Tessellated sphere and torus: within the tessellation's own error of the analytic values. Open mesh: reported, null mass. Default `convexHull` output byte-identical to today's on the existing hull tests | nothing |
| **MI-2** | `cookCollider` for `'box'`, `'sphere'`, `'capsule'`, `'hull'`, `'auto'`; the report; `colliderGeometry`; `World.addCollider` | **Prop pour:** 10,000 instances of 5 code-made models (rock, crate, barrel, bottle, wedge), level switchable per model, collider overlay toggle, the report in a panel | Report figures equal the measurement script's on its four meshes within 1e-3. 10,000 hull props: geometry buffer use equal to 5 hull records, independent of count. Step time within 5% of the same World built by hand with `addHull`. `'auto'` at 2% picks hull for the rock and reports no level within tolerance for the cup | MI-1 |
| **MI-3** | Shared compound shapes: `addCompound({ shape })` | **Furniture pour:** the compounds page at 10,000 with one shape per model | Geometry buffer use independent of instance count. Poses bit-identical to today's per-body records over 600 steps. Time to add 10,000 compounds reduced (measure before; bound set from it) | nothing |
| **MI-4** | `'parts'`: a shape per source part from an `Object3D` or part list, `partShape`, authored-collider names, merge past 16 | **Yard:** 2,000 bodies of 6 multi-part models built in code as three.js groups (chair, table, shelf, cart, crate stack, ladder), on a heightfield, overlay toggle | Each part's report within MI-2's bounds. Mass equals the sum of parts to 1e-9. A 20-part model merges to 16 and the report names the merged parts. Losses through the ground no worse than the compounds page's bound (1 in 1,000) | MI-2, MI-3 |
| **MI-5** | Sidecar: writer, reader, validator; `scripts/cook-collider.ts` over `.gltf`/`.glb` (uncompressed); `bodies[].collider` in the scene spec | The yard, loaded from sidecars written by the script from glTF files the script itself exports from the code-made models | Cooking twice gives identical bytes. A World from sidecars equals the World cooked in page, bit for bit, over 600 steps. A changed mesh is refused by hash, naming the file. Parse of 100 sidecars under 50 ms (provisional) | MI-4 |
| **MI-6** | The mesh's own centre of mass and tensor on a collider (`mass: 'mesh'` complete) | **Tipping test:** 1,000 off-balance props (hammer, bottle with a heavy base) dropped upright, mesh mass against collider mass side by side | Body's centre of mass within 1e-6 m of the mesh's. Single steps match the CPU reference compound placed about the same frame to 1e-7 (the existing compound bound). Defaults byte-identical with the option off | MI-2; the lead's ruling on decision 7 |
| **MI-7** | Static-mesh simplification in the cook script, with the error in the report | **Dense level:** a 1M-triangle code-made level simplified to about 100k, 16,000 mixed bodies poured on both | Reported error ≤ the bound asked. Triangles and cook time reduced as reported. Bodies lost through the simplified mesh ≤ those lost through the original. Step time not worse | nothing |
| **MI-8** | `'decompose'` hook, limit enforcement, Rapier's V-HACD in the cook script | **Hooks and rings:** 2,000 decomposed concave props (rings on pegs, brackets hooked on rails, cups catching marbles) | Never more than 16 parts or 32 vertices out, whatever the decomposer returns. Bracket and ring: volume within 5%, surfaces within 3% of the diagonal (§2.3's figures with margin). A ring dropped on a peg stays on it for 10 s in 99 of 100. The cup's failure is reported, not hidden. Step time and dropped part pairs (the 4-pair limit) recorded: this is the measurement decision 5 waits for | MI-5; decision 1 |
| **MI-9** | `cookColliderInWorker` for the cheap levels | **Drop zone:** models chosen at run time (the code-made set, picked at random) cooked in a worker while 10,000 bodies keep stepping | No main-thread task over 4 ms from the cook (measured in the page by the owner or remote QA). Result identical to the same cook on the main thread | MI-2 |
| **MI-10** | Per-bone proxies fitted from skin weights (a capsule per bone, into `bindSkeleton`'s `proxies`); a `tets` block in the sidecar | A crowd of one rigged character | Set when an asset exists | **An authored, rigged character with a recorded licence**; the asset repository |

MI-1, MI-3 and MI-7 are independent and worker-sized; they can start together. MI-2 → MI-4 → MI-5 is the main
line. MI-8 is the first slice that needs a decision beyond "go" (decision 1).

## 9. Decisions for the owner

1. **Which decomposer, and does anything become a dependency?**
   *Recommendation:* the library gets only a hook and stays dependency-free. The build-time cook script uses the
   V-HACD port inside Rapier, which this repository already installs for comparison runs and nothing ships.
   CoACD is tried later, outside this repository, in the asset pipeline through its Python package, on real assets.
   *Alternative:* write our own plane-splitting decomposer inside the library now (no outside code at all, usable
   in the page, about a week plus open-ended tuning, weaker on rings and thin shells), or commit to building CoACD
   as WebAssembly ourselves (best published quality, a toolchain and build to maintain, untried).

2. **Where the cook code lives.**
   *Recommendation:* a new entry of this package, `three-avbd/cook`, with no dependencies, beside `sdf`, `queries`,
   `advanced` and `pool`. The script that uses Rapier stays in `scripts/` (dev-only). Split a separate
   `three-avbd-cook` package only when a tool with a real dependency must be published for others.
   *Alternative:* a separate package from day one. Cleaner boundary, but a second package to version and release
   before anything exists to put in it.

3. **Build time or load time.**
   *Recommendation:* both from one function. Build time is the normal path and the only one for decomposition and
   static-mesh simplification; load time (in a worker) is offered for box, sphere, capsule, hull and parts.
   *Alternative:* build time only. Simpler, and enough if every model is known ahead; it rules out models that
   arrive while the page runs.

4. **What ships first.**
   *Recommendation:* MI-1 and MI-2: the four cheap levels with the error report and the preview, shown by 10,000
   poured props. It is useful alone, needs nothing new, and every later level reuses its report. Then shared
   compound shapes (MI-3) and parts (MI-4).
   *Alternative:* decomposition first, since it is the visibly missing feature. It would land without the report
   that tells whether its output is any good, and without shared compound shapes it instances poorly.

5. **Raise the 32-vertex or 16-part limits?**
   *Recommendation:* no. Both are set by contact-key bits that are full; 64 vertices costs about 4× per hull pair
   in the worst case; and two bodies keep only 4 touching part pairs whatever the part count. Revisit after MI-8
   measures a pour of decomposed models, and look at the 4 before the 16.
   *Alternative:* widen the contact key now (a contact-record change across the collision and solve stages) so
   that 32 parts or 64 vertices fit. Weeks of work for a need not yet measured.

6. **The file format for cooked colliders.**
   *Recommendation:* a JSON sidecar next to the model (`name.collider.json`), holding the scene spec's own hull and
   part records, the mesh's hash, the options and the error report. The artist's file is never rewritten.
   *Alternative:* store the collider inside the glTF (`extras`, or the Khronos physics extension once it is
   final). One file to ship, but it needs a glTF writer, is lost on re-export, and the extension has no place for
   our hull tables or report.

7. **Whose mass properties a body gets.**
   *Recommendation:* the mesh's own when it is closed (mass from density × its true volume, its centre of mass and
   tensor), the collider's otherwise, with the report saying which. That needs MI-6; until it lands, mass and
   moments come from the mesh and the centre of mass from the collider, stated in the report.
   *Alternative:* always the collider's, as today. No library change, and a hull-wrapped cup then weighs 3.6× too
   much unless the author sets its mass by hand.

8. **Authored collider parts.**
   *Recommendation:* support them from MI-4 and let them override automatic cooking: nodes flagged `collider` in
   glTF `extras`, or named with a `UCX_` prefix, become the parts and are not drawn.
   *Alternative:* automatic only. Less to document; artists lose the one tool that fixes any bad result.

9. **Soft-body tet meshes.**
   *Recommendation:* out of this proposal's slices, with room left in the sidecar. Tets for authored shapes come
   from outside this repository (the asset pipeline, any tool) or from a lattice clipped to the mesh, and
   SOFT_BODY_DESIGN plans which.
   *Alternative:* add the clipped-lattice cook here as an eleventh slice. It is self-contained, but it is a soft
   body feature with its own acceptance (stability, embedding), not a collider.

## 10. What I did not verify

- **No GPU step was run.** No decomposed or cooked collider has been stepped in a World. The costs in §2.1 are
  earlier measurements of other scenes; the cost of a 16-hull compound in a pour is unmeasured (MI-8).
- **Nothing on the M1 or the GTX 1080,** and no page in a browser. Worker cook times in a browser are unknown.
- **The measurement is small:** four meshes made in code, one run on a loaded machine (times are upper figures), sampled distances (one of them a lower bound),
  default V-HACD parameters apart from part count and voxels. Real game assets (open shells, interpenetrating
  parts, thin features) will behave worse. Why the Rapier port exceeds the part count asked was not investigated,
  nor whether other parameters fix the cup.
- **CoACD was not run.** Its quality claims are the authors'. Whether it builds to WebAssembly, and whether it
  works without OpenVDB on non-manifold input, is untested. Its Python package's behaviour on macOS was not tried
  (no software was installed).
- **The original V-HACD was not run,** and its reputation on thin parts is general knowledge, not a measurement.
- **Licences** are as GitHub's and npm's metadata report them (SPDX fields), not read file by file. CDT's MPL-2.0
  inside CoACD would need a proper look before any redistribution.
- **`vhacd-js`** was judged from its npm record and tarball listing, not installed. `convexed` and CuACD were seen
  in search results only.
- **The Khronos physics extension's status** comes from a web search that found mirrors and Khronos blog posts,
  not from the Khronos registry.
- **`UCX_` as Unreal's collider prefix and the older pure-JS `SimplifyModifier`** are from memory.
- **Whether three.js 0.186** (the peer range's floor) ships the meshoptimizer simplifier module was not checked;
  0.187 does.
- **three-destruction** was not opened; what it needs is taken from this repository's FINDINGS and API.md.
- **The hull record size** (289 vec4 at 32 vertices) is arithmetic from the layout comment in
  `src/avbd3d/gpu/wgsl-hull.ts`, for a triangulated hull, not a measured upload.
- **The 4× cost of 64-vertex hulls** is a count of worst-case tests, not a timing.

## Sources

- V-HACD: <https://github.com/kmammou/v-hacd> (README, BSD-3-Clause)
- CoACD: <https://github.com/SarahWeiii/CoACD> (README, `CMakeLists.txt`, MIT); paper <https://arxiv.org/abs/2205.02961>
- CDT: <https://github.com/artem-ogre/CDT> (MPL-2.0)
- parry: <https://github.com/dimforge/parry> (Apache-2.0); Rapier's JavaScript bindings:
  <https://github.com/dimforge/rapier.js> (`src.ts/geometry/collider.ts`); npm
  <https://www.npmjs.com/package/@dimforge/rapier3d>
- vhacd-js: <https://www.npmjs.com/package/vhacd-js>, <https://github.com/pmconne/v-hacd-js>
- meshoptimizer: <https://github.com/zeux/meshoptimizer> (MIT), <https://www.npmjs.com/package/meshoptimizer>
- three.js (MIT): `examples/jsm/modifiers/SimplifyModifier.js`, `examples/jsm/libs/meshopt_simplifier.module.js`,
  `examples/jsm/math/ConvexHull.js` in the installed 0.187.0; <https://github.com/mrdoob/three.js>
- manifold: <https://github.com/elalish/manifold> (Apache-2.0), <https://www.npmjs.com/package/manifold-3d>
- Khronos glTF physics drafts: <https://github.com/eoineoineoin/glTF_Physics>,
  <https://www.khronos.org/blog/introducing-gltf-2.1-with-complex-scenes>
- In this repository: [WORLD_COLLIDERS_DESIGN](WORLD_COLLIDERS_DESIGN.md), [FINDINGS](FINDINGS.md),
  [SDF_BAKING](SDF_BAKING.md), [SDF_BUNNY_PERFORMANCE](SDF_BUNNY_PERFORMANCE.md),
  [SOFT_BODY_DESIGN](SOFT_BODY_DESIGN.md), [SCENE_SPEC](SCENE_SPEC.md), [API](API.md)
