# World colliders: static triangle meshes, heightfields, compounds and continuous collision — design proposal, 2026-12-03, STE-3343

Status: **proposal, awaiting the owner's approval. No library, shader, solver, test or fixture is
changed by it.** Source inspected: `main` at `8e09311` ("STE-3655: Scene spec version 3 for skeleton
coupling, World loader and bench (D2-7)"); every `file:line` below is at that commit. It covers the
"game-ready rigid core" milestone packages C4 static triangle mesh (STE-3343), C3 heightfield
(STE-3342), C2 compounds (STE-3341) and G4 continuous collision (STE-3331), whose earlier scopes are in
[FEATURE_PARITY_ROADMAP](FEATURE_PARITY_ROADMAP.md) §5 (AD-1, AD-2, AD-5) and §8 (C2, C3, C4, G4).
Where this note departs from those scopes it says so.

What was run: reads and greps, and one new measurement script,
[`scripts/world-colliders-measure.ts`](../scripts/world-colliders-measure.ts), whose output is
[`docs/measurements/world-colliders-2026-12-03.json`](measurements/world-colliders-2026-12-03.json):
the CPU triangle BVH and query scene that exist today on terrain-like meshes of 2k to 1M triangles, a
throwaway prototype of the edge-adjacency cook proposed in §1.4, the Dawn adapter's limits, and the
collision phase of the current GPU solver with N bodies on one large fixed slab and on 64 large fixed
tiles (§8). **Everything measured is on the M4 Max dev machine (Dawn, Metal); nothing here is a claim
for the M1 or the GTX 1080.** Recollections of other engines are marked *(unverified)*: I did not open
their sources for this note.

## Conclusion first

- **One shared geometry buffer, no new binding anywhere.** The hull buffer (`array<vec4u>`, offsets in
  vec4s, already allocated, grown, freed and budgeted, `solver.ts:1719-1798`) becomes the *geometry
  buffer*: hulls as today, plus mesh BVHs and triangles, heightfield samples and compound child tables,
  each behind a header with a kind word. A new shape family `angVel.w = SHAPE_GEOMETRY − offset`
  (`SHAPE_GEOMETRY = −16`) points a body at its header, as `SHAPE_HULL + offset` does (§4.2).
- **A separate, two-kernel geometry path keeps every existing module and layout as it is, and works on
  eight-buffer devices.** Pairs with a mesh, heightfield or compound are routed by a broadphase variant
  to their own list. `geometryContacts` (6 storage buffers: bodies, geometry pairs, geometry, staging,
  counters, filters) computes contact points and a normal per manifold and writes them to a staging
  buffer; `emitStaged` runs on the **existing contacts layout** (8 storage buffers) with the staging
  buffer bound where the pairs are, and does the reservation and warm start that the narrowphase does
  today. Default shaders stay byte-identical; the variants compile on the first geometry body (§4).
- **Static meshes: a CPU-built BVH in mesh-local space, one-sided triangles, active-edge flags for
  internal edges, up to four manifolds per body–mesh pair.** The mesh is one fixed (later kinematic)
  body in the large-body list; the BVH does its spatial work. Ghost collisions on flat floors are
  avoided by per-triangle "active edge" bits computed once from adjacency at load: a contact on an
  inactive edge or vertex takes the face normal, and SAT skips inactive edges. The prototype cook
  marked only boundary edges active on a 1M-triangle terrain (0.09%) and ran in 0.37 s (§1.4, §8).
- **Heightfields: the same triangle kernels, candidates by direct cell lookup, 16-bit heights, a hole
  bitset.** About 2.1 bytes per sample against about 40 bytes per triangle for the same surface as a
  mesh, and no cook (§2).
- **Compounds: children in a child table in the geometry buffer, not in the body table.** Mass,
  centre of mass and principal frame composed on the CPU; the broadphase sees a conservative box about
  the centre of mass; up to 16 children; one manifold per touching child pair, up to four per body
  pair (§3).
- **Continuous collision: speculative contacts for fast rigid bodies against fixed geometry,** the
  mechanism D2-5 already ships for particles (stored gap, `c0x/(1 − α)`). The broadphase variant
  sweeps a fast body's cells and the geometry path queries the BVH with the swept box. No time of
  impact, no substeps. Zero cost when unused: variants compile on first use (§5).
- **Static level geometry belongs on meshes, not the SDF backend.** A 100 × 100 × 20 m level at the
  SDF baker's maximum resolution (256 cells on the longest axis) has 39 cm cells, loses walls thinner
  than a cell and rounds edges at that scale, needs a closed mesh, and the backend refuses particles,
  targets, capsules, hinges, world joints and fixed storage. SDF stays the answer for dynamic concave
  bodies (§1.8).
- **Fourteen small PRs** (§10). Four are worker-sized and can start at once: the CPU cook (WC-2), the
  GPU BVH traversal test (WC-3), the CPU compound mass composition (WC-9) and CCD for fast bodies
  against fixed boxes (WC-12).

## Terms

- **Geometry body:** a body whose shape code is `SHAPE_GEOMETRY − offset` (§4.2): a static mesh, a
  heightfield or a compound. Proposed; none exists today.
- **Geometry buffer:** today's hull buffer, holding hull records (unchanged) and the new records.
- **Geometry pair:** a broadphase pair with a geometry body on either side.
- **Staged manifold:** one manifold's points, normal and identity written by `geometryContacts` and
  turned into contacts by `emitStaged`.
- **Active edge, active vertex:** a mesh edge whose two faces meet at a convex angle above a
  threshold, or a boundary or non-manifold edge; a vertex with an active edge. Contacts may take their
  own normal only on active features.
- **Speculative contact:** a contact made while two shapes are still apart, storing the gap, with no
  force until the step closes it (D2-5).

## 1. Static triangle meshes

What exists that this note builds on (for every section, not only meshes):

| Item | Where | What it means here |
|---|---|---|
| Broadphase: uniform grid (two levels), large-body list tested brute force by every dynamic body, `MAX_LARGE = 64` of the largest | `wgsl-collision.ts:79-345`, `radii.ts:12-13`, `solver.ts:1554-1610` | A level mesh is one large fixed body; every dynamic body inside its box pairs with it (§1.2) |
| Pair test: bounding spheres, world AABBs, face axes of the body boxes (`size` as an OBB about `pos`) | `wgsl-collision.ts:225-252` | A geometry body's `size` must be a box centred on its `pos` that contains it |
| Broadphase layout: 7 storage buffers | `collision-stage.ts:140` | Room for one more; the routing variant needs none |
| Contacts layout: 8 storage buffers, 9 with native hulls | `collision-stage.ts:141` | Full on default devices: the geometry data cannot be bound here there (§4) |
| Solve layout: 8 storage buffers | `solve-stage.ts:177` | Full; the solve never needs geometry (anchors are body-local) |
| Topology layout: 7 + the contact points | `topology-stage.ts:64`, `layout.ts` `TOPOLOGY_ACCESSORS_3D` | Unchanged; sorts each body's list by the first contact's key (`topoSecondary`) |
| Manifold: `ids` (a, b, first contact, count \| step ≪ 4), `geo` (one normal B→A, friction) | `layout.ts:392-399` | One normal per manifold: contacts on differently facing triangles need separate manifolds |
| `MAX_CONTACTS = 8` per manifold; `pairCount` 4 bits | `wgsl-collision.ts:410`, `layout.ts:397` | The per-manifold budget stays 8 |
| Warm start: last step's manifolds in a hash table keyed by (a, b), linear probing; contacts matched by feature key, then nearest anchor (`matchNearest`) | `wgsl-collision.ts:380-407`, `:899-956` | Several manifolds per pair are all inserted on one probe chain; a keyed find can walk it (§1.6) |
| SDF already makes several one-point manifolds per body pair | `layout.ts` `TOPOLOGY_ACCESSORS_3D` comment | The solve, colouring and adjacency already accept several manifolds per pair |
| Contact keys: built-in features bits 0-25, sensors bit 26, rolling bit 29 (step-start lever arms; capsules set it), stick bit 31; `SPHERE_FEATURE = 3 ≪ 24` | `layout.ts:124-134`, `buffer-descriptor.ts:352-371`, `wgsl-solve.ts:202` | Geometry keys must stay in bits 0-25 and never equal `SPHERE_FEATURE` unless rolling (§1.6) |
| Hull narrowphase: Gregorius SAT, face clipping (≤ 64 clip vertices, ≤ 8 kept: deepest, then spread), edge contacts, sphere–hull | `wgsl-hull.ts:111-406` | Box and hull against a triangle reuse its clipping and reduction (§1.3) |
| Capsule narrowphase, segment closest points | `wgsl-capsule.ts:225-337` | Capsule against a triangle reuses `closestSegmentParams` |
| Hull buffer: `array<vec4u>`, free-list allocator, grows (adaptive) or `hullVec4s` (fixed), offsets exact below 2²⁴ | `solver.ts:1719-1798`, `storage-budget.ts:28-63`, `buffer-descriptor.ts:191` | Becomes the geometry buffer (§4.2) |
| Raycast layout: bodies, hulls, filters, two outputs, uniform, ignore (6 storage) | `raycast.ts:218-222` | A raycast variant reads meshes, heightfields and compounds from the same buffer |
| Speculative particle contacts: pad in broadphase and narrowphase, `c0x = (gap + margin)/(1 − α)` | `wgsl-collision.ts:79-90`, `:217-224`, `:791-800`, `:812-880` | The CCD mechanism (§5) |
| Body aux record (gravity scale, damping), `w` reserved; restitution's candidate lane | `layout.ts:33-46`, BODY_AUX_DESIGN §7, RESTITUTION_DESIGN | Not free for a CCD flag (§5.3) |
| CPU triangle BVH and `StaticQueryScene` (rays, sphere and capsule overlap and sweep against meshes), independent of the World | `src/queries/bvh.ts`, `src/queries/scene.ts` | The cook's BVH builder and the query side of meshes (§6) |
| Query snapshot: per-shape kernels over flat arrays, body BVH, GJK | `src/queries/snapshot/`, API.md "Query snapshots" | A shape is supported only with its snapshot kernel (API.md rule) |
| Capabilities: `compounds: false` (literal) | `capabilities.ts:39`, `:64` | Becomes a boolean with the compound step |

### 1.1 Representation on the GPU

A static mesh is stored once, in **mesh-local space** (its own frame, origin at the centre of its
bounding box), and is placed by an ordinary fixed body: `pos` the box centre in the world, `rot` the
mesh's rotation, `size` the local bounding box (full widths), `moment.w` its half diagonal, mass 0.
Because everything is local, the BVH never needs a refit, and moving the body (`moveTo`, a target's
`drive`) moves the mesh: kinematic platforms come for free once the narrowphase reads the body's
velocity like any other fixed body's (§7.1, decision 7).

Records in the geometry buffer (u32 words; floats bitcast, as hulls are, `wgsl-hull.ts:14-20`):

| Record | Layout | Bytes |
|---|---|---|
| Header (4 vec4) | kind = MESH, triangle count, node count, vertex count; node offset, triangle offset, vertex offset, flags (double-sided); local box min (f32 xyz), max (f32 xyz) | 64 per mesh |
| BVH node (2 vec4) | min xyz + (left child or first triangle), max xyz + (triangle count, 0 for an inner node) | 32 |
| Triangle (1 vec4) | vertex indices i0, i1, i2; flags: bits 0-2 active edges (01, 12, 20), 3-5 active vertices, 6 double-sided, 8-15 material id (§7.1) | 16 |
| Vertex (1 vec4) | xyz f32, w unused | 16 |

Triangles are stored in BVH leaf order, so a leaf is a contiguous run (first, count). With leaves of
at most 4 triangles the node count is about T/2 (a median split gives 2⌈T/4⌉ − 1), so the cost per
triangle is **16 (nodes) + 16 (triangle) + 8 (vertices: a welded surface has about T/2 vertices)
≈ 40 bytes**, arithmetic, not measured on the GPU:

| Triangles | f32 nodes, leaves ≤ 4 | 16-bit quantised nodes |
|---|---|---|
| 20,000 | 0.8 MB | 0.64 MB |
| 200,000 | 8 MB | 6.4 MB |
| 1,000,000 | 40 MB | 32 MB |

**Quantisation.** A node can be 16 bytes: six u16 bounds relative to the mesh box, rounded outward
(min down, max up) so the box stays conservative, and one word for child or leaf. A 1 km mesh then
has 1.5 cm quanta, harmless for culling. It saves 8 of 40 bytes a triangle and adds unpacking to
every node visit. **Recommendation: f32 nodes first, quantised only if a measured level needs the
memory** (decision 3). The f32 bounds must also be rounded outward from the f64 build
(`Math.fround` then one ulp out), or a triangle on a node face can be culled.

**Precision.** Vertices are f32 in mesh-local space. Near 500 m from the mesh centre an f32 step is
about 6e-5 m; the solver already shows f32 position error of 4e-5 m at 380 m from the origin
(FINDINGS 2026-12-03 "Capsules"). Very large levels should be split into meshes a few hundred metres
across, which also keeps the contact keys within their bits (§1.6).

**Build.** On the CPU at load, never on the GPU, never refit. `src/queries/bvh.ts` builds a median
split, leaves ≤ 8, sorting each node's range; measured on this machine (one thread, Node 25): 8 ms at
2k triangles, 53 ms at 20k, 0.51 s at 200k, **2.9 s at 1M** (depth 18, §8). Shared by the GPU upload
and the CPU queries (§6), with a leaf-size parameter (4 for the GPU). The build must run off the main
thread in a browser for large meshes, or come from a cooked cache (§7.4); a faster builder (binned
SAH or Morton order) is an optimisation, not needed to start.

**Traversal on the GPU.** One thread per geometry pair, a fixed stack of 32 node indices in private
memory (a median split of 2²¹ triangles at leaf size 4 is about 20 levels deep; the cook refuses a
deeper tree), the query box being the dynamic body's world box turned into mesh-local axes (plus the
speculative pad, §5), the triangles of every overlapped leaf tested. A per-pair cap on triangles
tested (default 64) bounds the work of a big body on a fine mesh; past it the pair's remaining
triangles are dropped and overflow bit 3 is set (§1.5).

### 1.2 How mesh pairs enter the pair list

A level mesh's radius is far above the median, so `uploadStatics` puts it in the large-body list
(`radii.ts`, threshold `LARGE_FACTOR × median`, at most 64). Every dynamic body then tests it in
`findPairs` (`wgsl-collision.ts:298-302`): bounding spheres, AABBs, face axes. Inside a level's box
every dynamic body passes, so **there is one (body, mesh) pair per dynamic body per mesh**, and the
BVH does the rest. That is the intended shape: the grid is not asked to hold a 200 m body, the
narrowphase asks the BVH.

Three consequences:
- **Keep geometry bodies few.** Each large body costs every dynamic body a test per step. A level cut
  into hundreds of mesh pieces would push all but 64 of them into the grid, where they would size the
  cells; the classification forces geometry bodies into the large list regardless of radius, and the
  World refuses more than 64 geometry bodies that are large (decision 6). Small meshes (a 1 m ramp)
  can stay in the grid like any small fixed body.
- **Routing.** A broadphase variant (compiled with the first geometry body) appends a geometry pair to
  a separate region of the pair buffer, counted in counter word 14, instead of the ordinary list
  (§4.3). The ordinary narrowphase never sees it, so its text is unchanged.
- **The measured cost of the large-list scan** for 1 and 64 large fixed bodies is in §8.

### 1.3 Narrowphase of each dynamic shape against a triangle

All in mesh-local space (the dynamic shape is turned into the mesh frame once per pair), f32, with
f64 oracles on the CPU for the tests, as capsules were checked (FINDINGS 2026-12-03 "Capsules").

| Dynamic shape | Method | Contacts per triangle | Reuse |
|---|---|---|---|
| Sphere, particle | Closest point on the triangle (region test: face, edge k, vertex k); normal from the closest point, or the face normal on the face region | 1 | `src/queries/geometry.ts` `closest` as the oracle |
| Capsule | Segment against triangle: both end points against the face (two contacts, clipped to the triangle, when the segment lies nearly in the face's plane, as capsule–box face contacts give two clipped ends; the parallel threshold reuses capsule–box's `CAPSULE_PARALLEL` test, to be confirmed by case 2), segment against each edge (`closestSegmentParams`); the deepest feature wins | 1 or 2 | `wgsl-capsule.ts:225-249` |
| Box | SAT over the triangle normal, the box's three face normals and the cross products of the box's three edge directions with the triangle's **active** edges (at most 9 axes); face contact by clipping (the box's incident face against the triangle's side planes, or the triangle against the box's reference face), edge contact by closest points | ≤ 8 before reduction | `clipHull`, `hullFaceContact`'s keep rule (`wgsl-hull.ts:190-290`) |
| Hull (native devices) | The same SAT with the hull's faces and its edges against the triangle's active edges (≤ 90 hull edges × 3); same clipping | ≤ 8 | `polyOf`, `clipHull`; the Gauss-map edge pruning (`queryEdges`) is not used: a flat triangle's two faces are antipodal and its arcs are degenerate *(my reading of Gregorius, unverified in this repository)* |
| Hull (eight-buffer devices) | Collides as its box, as it does against everything there | as box | — |

Triangles are **one-sided** by default (§1.5). The particle, sphere and capsule contacts are
evaluated at the step-start rotation (bit 29, as capsules already do) so a rolling sphere does not
pin its anchors (`wgsl-solve.ts:202`).

The edge-axis count is the cost to watch: on hulls the edge query was 70-75% of hull collision
(FINDINGS 2026-09-25 "Convex hull shapes": 80 hulls of 14 vertices, about 0.9 ms of collision per
step, M4 Max). A hull against a triangle tests at most 3 × (hull edges) edge axes, fewer with
inactive edges; caching each manifold's last separating axis is the known next step there too.

### 1.4 Internal edges (ghost collisions)

The classic failure: a box or sphere sliding across a flat floor made of many triangles catches on the
edges between them, because a contact against one triangle's edge has a normal tilted towards the
neighbouring face, which pushes the body up or back ("ghost" or "internal edge" collisions).

**Chosen: active-edge flags at cook time, applied at contact time.** For each edge, from the welded
adjacency: active if it is a boundary edge (one triangle), if it is non-manifold, or if its two faces
meet at a **convex** angle above a threshold (default 5°, `edgeAngle` option); inactive if the faces
are nearly coplanar or meet at a concave angle. A vertex is active if any of its edges is. At contact
time:
- a contact whose closest feature is an inactive edge or vertex takes the triangle's face normal, and
  its depth is measured along that normal (a body cannot be pushed sideways off a flat seam);
- SAT tests only active edges' cross products (an inactive edge never separates anything a face
  normal would not);
- contacts that land on the same point from two triangles (shared edges and vertices) merge within
  1 mm, as `addFound` merges today (`wgsl-collision.ts:473-485`).

This is, as I recall, what Jolt calls active edges and what Bullet's internal-edge utility adjusts
after the fact *(both unverified)*; the measurement is what counts: §9.2 cases 3 and 4.

**Prototype measured (§8, CPU, the cook only):** on terrain-like grid meshes with gentle relief
(height ±0.5 m over 1 m cells), only boundary edges came out active, 2.1% of edges at 2k triangles
and 0.09% at 1M; the adjacency and flags took 1.4 ms at 2k, 3.7 ms at 20k, 46 ms at 200k and 0.37 s
at 1M (a `Map` keyed by vertex pair). A rougher or architectural mesh has more active edges, every
one of which a body can legitimately hit.

**Rejected as the only fix:** runtime "welded" reduction alone (merging every manifold whose normals
agree): it does not stop the first tilted contact at a seam, which is what makes the bump. It is kept
as the manifold reduction of §1.5. **Not needed:** a "thickness" shell for ghost avoidance; thickness
is for tunnelling (§1.5, §5).

Requirements on the input: a welded mesh (shared vertices) for adjacency. `addStaticMesh` welds
(§7.1); a mesh with T-junctions (an edge of one triangle along part of another's) has no adjacency
there and keeps those edges active, so such seams can still catch: the acceptance case builds one on
purpose (§9.2 case 4).

### 1.5 One-sidedness, thickness, manifold reduction and the contact budget

**One-sided.** A triangle collides only with a body whose reference point (sphere and capsule
centres, a box's or hull's centre) is on its front side, or behind it by at most `thickness`
(default: the body's own smallest half extent, capped at 10 cm). A body that has passed further
through is let go rather than pushed back through the wrong face. Closed level geometry (floors,
walls with backs) is the target. `doubleSided: true` makes every triangle collide from the side the
reference point is on, for open geometry (single-quad walls, foliage cards, ramps without undersides).

*Heightfields, since 2026-12-04 (STE-3730, lead-authorised default; `solidHeightfields: false` restores
the rule above):* a heightfield has no back to approach, so against its triangles a box or hull keeps
colliding until its centre is past its half diagonal and a capsule until past its half length plus
radius (spheres and particles keep their radius). A thin part that a landing put past its smallest half
extent in one step was let go for good and carried through the ground by its tipping body (the compounds
page's losses: docs/FINDINGS.md 2026-12-04 "Compounds sink through terrain"). A part wholly under the
surface meets no triangle and still falls. Meshes are unchanged (`wgsl-solid-heightfields.ts`).

**Manifold reduction** (inside `geometryContacts`, per geometry pair):
1. Each tested triangle gives up to 8 points and one normal (the face normal, or a feature normal on
   an active feature).
2. Points join a **slot** whose normal is within the merge angle (cos ≥ cos 5°, the same threshold as
   the edges) of theirs; otherwise they open a new slot. At most **K = 4 slots** per pair (decision
   11); a fifth normal merges into the nearest slot.
3. Each slot keeps at most 8 points: duplicates within 1 mm merged, then the deepest, then the
   farthest from those kept (the hull rule, `wgsl-hull.ts:211-290`). The slot's normal is that of
   its deepest point; the other points' depths are re-measured along it.
4. Each slot becomes one staged manifold: friction `sqrt(μ_body · μ_material)` per slot, so a
   material per triangle (§7.1) can change friction per manifold.

So **a geometry pair can carry up to 4 manifolds and 32 contacts**; the common cases (a box on a
floor: one slot of 4; a sphere in a corner: two of 1) are far below that. Overflow (slots, triangles
tested, staging) sets bit 3 of `C_OVERFLOW`, which the overflow guard already treats as an incomplete
step.

**Storage.** Fixed plans budget at least 4 contacts and 1 manifold a body (`storage-budget.ts:59`); a
World with geometry needs about 8 contacts and 2 manifolds a body near walls and corners. The fixed
plan gains a `geometryStaging` capacity (staged manifolds per step, 288 B each, §4.3) and the floors
rise only for Worlds with geometry.

### 1.6 Contact keys and warm starting

A contact's key must stay in bits 0-25 (bit 26 is the sensor bit, 29 rolling, 31 stick;
`buffer-descriptor.ts:352-371`). Proposed **geometry key**: bits 5-25 the triangle id (21 bits:
2,097,152 triangles per mesh, decision 6), bits 0-4 the local feature (face, edge k, vertex k, and
the clip point index for box and hull face contacts). Non-rolling geometry contacts never use local
feature 0, so no key equals `SPHERE_FEATURE` (`3 ≪ 24`) by accident; sphere, particle and capsule
contacts set bit 29 and are rolling anyway. Contact events expose the key as `feature`
(`solver.ts:2872`), so readers decode the triangle as `feature >>> 5`; API.md documents it.

**Manifold identity.** Several manifolds share (a, b), and `hashFind` returns the first on the probe
chain. `emitStaged` uses a keyed find that walks the chain (all of a pair's manifolds were inserted on
it by the unchanged `hashInsert`) and takes the previous manifold of the same pair **whose normal is
within the merge angle** of the new one. Keying by triangle would lose the warm start every time a
sliding body's deepest point moved to the next triangle, which on a fine mesh is every few steps;
keying by normal keeps it across a flat floor. Within the matched manifold, contacts match by key,
then by nearest anchor (`matchNearest`), as today.

**Reuse of still pairs.** `FLAG_REUSE_CONTACTS` skips the narrowphase for a pair whose bodies have not
moved since its contacts were made (`wgsl-collision.ts:738-750`). `geometryContacts` does the same
test first and stages a "copy" record; `emitStaged` then copies every previous manifold of the pair
with `copyContacts`. A body resting on a mesh costs no BVH traversal while it rests.

**Ordering and determinism.** `topoSecondary` orders a body's constraint list by its manifolds' first
contact keys; the manifolds of one pair start on different triangles, so their keys differ.
Same-device determinism (FINDINGS 2026-09-25 "Stage 8o") must be retested with geometry, since staged
records arrive in atomic order.

### 1.7 Contact events, sensors, rays, drawing

- **Events** aggregate per body pair in the existing watch pass (`src/lib/contacts.ts`, a hash set of
  pairs): a body touching a mesh with two manifolds is one begin. Which manifold supplies the begin's
  point and normal is the first to claim the set slot, not deterministic; the SDF path's force-weighted
  aggregation (SDF_WORLD "Current boundaries") is the model if that matters. Per-triangle events are
  not proposed.
- **Sensors:** a geometry body cannot be a sensor in the first slices (refused). A sensor box touching
  a mesh is an ordinary sensor pair.
- **GPU rays** (`World.raycast`): a raycast variant with BVH traversal for meshes, cell walking for
  heightfields and a child loop for compounds, compiled with the first geometry body, as the capsule
  raycast variant is. The raycast layout already binds the hull (geometry) buffer (`raycast.ts:218-222`).
- **Drawing:** `BodyMesh` does not draw geometry bodies; the application draws its own level, terrain
  and compound meshes (the body's pose is in the body buffer like any other).

### 1.8 Against the alternative: the existing SDF backend for static level geometry

| | Static triangle mesh (this note) | SDF backend with a baked level field |
|---|---|---|
| Memory | ≈ 40 B a triangle (§1.1): 8 MB for 200k | 16 B a grid node (distance + gradient, SDF_BAKING); a 100 × 100 × 20 m level at the maximum 256 cells on the longest axis: about 262 × 262 × 57 nodes with the 3-cell padding, ≈ 63 MB, against the baker's 64 MiB default ceiling (arithmetic) |
| Accuracy, thin walls | Exact: a 2 cm wall is a 2 cm wall | Cell 39 cm in that level: a wall thinner than about a cell can vanish ("thin features may disappear at coarse resolution", SDF_BAKING) |
| Sharp edges | Exact, with active-edge filtering | Rounded at about the cell size |
| Input | Any triangle soup (welded; open meshes allowed, one- or two-sided) | Closed, consistently oriented, self-intersection-free (SDF_BAKING) |
| Cost per pair | BVH traversal plus a few triangle tests (§8 for today's per-pair cost) | Optimiser per pair over sample points (`maxPointsPerPair`, SDF_WORLD) |
| Feature refusals | Proposed: none beyond dynamic meshes (§4.4) | Whole World switches backend: refuses particles, targets, capsules, hinges, world joints, fixed storage (`world.ts:1346-1351`) |
| Dynamic concave bodies | Not supported (compounds of convex parts instead, §3) | **Supported** — its purpose |

**When each is right:** static and kinematic level geometry, terrain and anything thin or sharp →
mesh or heightfield. A few dynamic concave bodies (gears, a torus, a mug) where convex decomposition
is unwanted and the World needs none of the refused features → SDF. A small fixed concave prop inside
an SDF World stays SDF. The two do not mix in one World in this design: the SDF backend refuses
geometry bodies, as it refuses capsules (§4.4).

## 2. Heightfields

**A special case of the mesh path with no BVH.** Same triangle kernels, same reduction, keys and
manifold identity; candidates come from a direct cell lookup.

**Record** (geometry buffer): header (kind = HEIGHTFIELD; rows, columns; cell size x, z; height
offset and scale; heights offset; holes offset; flags: diagonal direction), then heights as **u16
pairs packed in u32** (height = offset + scale · q, so the vertical quantum is (max − min)/65535: 1.5
mm over a 100 m range), then a **hole bitset**, 1 bit a cell. An f32 option (4 B a sample) for
authors who need exact heights is decision 12.

**Lookup.** The dynamic body's box in heightfield-local axes gives a cell range; each cell is two
triangles on a fixed diagonal, built from four samples in registers. The range is capped (default 256
cells, 512 triangles); past it the rest is dropped and bit 3 set. Adjacency is implicit, so active
edges are computed on the fly from the neighbouring samples (two extra samples per edge), with the
same threshold. Hole cells give no triangles, and their edges become boundary (active) edges of the
neighbours.

**Scale and cost** (arithmetic; keys allow 2²⁰ cells, two triangles each, per heightfield):

| Samples | u16 heights + holes | f32 heights | Same surface as a mesh (≈ 40 B a triangle) |
|---|---|---|---|
| 257² | 0.14 MB | 0.26 MB | 5.2 MB |
| 1025² (the per-heightfield maximum) | 2.2 MB | 4.2 MB | 84 MB |
| 4097² (16 tiles of 1025²) | 35 MB | 67 MB | 1.3 GB |

The 1M-triangle grid mesh measured in §8 is a 707² heightfield: as a mesh it needs about 40 MB on the
GPU and 3.3 s of BVH and cook on the CPU; as a heightfield about 1 MB and no cook. Larger terrains are
tiles, each its own large body; with 64 large bodies at most (§1.2) a 4097² terrain is 16 of them.

**Scale and placement.** `size: [x, z]` in metres and a vertical scale; placed by a fixed body like a
mesh (its `pos` the box centre). Heightfields are one-sided (up) and fixed; a kinematic heightfield
is allowed by the same argument as meshes, but not proposed.

## 3. Compound shapes

**Children live in a child table in the geometry buffer, not in the body table.** Children as bodies
would need welding joints (roadmap C2's comparison case) and would be solved, coloured and stored as
separate blocks; a child table keeps one block per compound. Roadmap AD-1 recommended this (option b);
the difference here is that the table shares the geometry buffer rather than a binding of its own.

**Record.** Header (kind = COMPOUND, child count, flags), then per child 3 vec4 (48 B): local
position xyz + child shape code; local rotation quaternion; child size xyz (full widths, as the body
record's `size`, so a child box, sphere or capsule is described exactly as a body of that shape is) +
child friction. A hull child's shape code is `SHAPE_HULL + offset`, pointing at an ordinary hull
record in the same buffer. Per-child collision group and mask (roadmap C2) are a fourth vec4 when
asked for (decision 8); with it, 64 B a child.

**Mass properties.** Composed on the CPU at creation: each child's mass and inertia tensor from the
existing per-shape code (box, sphere, `capsuleMassProperties`, hull mass properties in `hull.ts`),
moved to the common centre of mass (parallel axis), summed, then diagonalised with
`principalInertia` (`src/lib/inertia.ts:6`). The body's pose is the principal frame at the centre of
mass, and the children's local poses are re-expressed in it, as hulls already sit in their principal
frame. `massProperties: { mass, moments }` overrides the composed values, as for other bodies. The
solver applies principal moments about the world axes (FINDINGS 2026-12-03 "Capsules", a property of
the solver and the upstream demo), and a compound inherits that.

**Broadphase bounds.** The body record's `size` is the smallest box **centred on the centre of mass**
in the principal frame that holds every child (per axis, twice the largest |extent|), and `moment.w`
the largest child distance plus child radius. The broadphase's face-axis test (`faceSeparated`) then
stays conservative with no change to its text. A compound with its mass far off its geometric centre
(a hammer) gets a loose box; its pairs cost more, nothing is missed.

**Narrowphase.** In `geometryContacts`: for a compound against a primitive, each child whose
bounding sphere touches the other body is collided with the existing per-shape functions; for a
compound against a mesh or heightfield, each child's box queries the BVH or the cell range; for two
compounds, child pairs culled by bounding spheres (at most 16 × 16 = 256 tests, decision 8). Each
touching child pair is one manifold (one normal), at most 4 manifolds a body pair (as §1.5), up to 8
contacts each.

**Contact keys per child.** Bits 22-25 child of A, 18-21 child of B (a primitive is child 0), bits
0-17 the child pair's own feature repacked from the box, hull, capsule and sphere keys (box keys use
2 + 2 + 2 + 3 bits, hull keys up to 2 + 6 + 6 + 3 bits with ≤ 60 faces for 32 vertices). The repacking
is a table with a CPU test that keys stay unique per child pair (WC-10). Manifold identity is (a, b,
child of A, child of B) read from the first contact's key, found by walking the probe chain as in
§1.6. A compound against a mesh uses the mesh key with the child index in bits 22-25 and the triangle
id in 21 bits — which do not both fit: **compounds against meshes use a 17-bit triangle id hashed
from the 21-bit one** and rely on nearest-anchor matching where two triangles collide in that hash
(decision 8 records the alternative: limit compound children against meshes to 1 bit of child id).

**Limits and errors.** Up to 16 children (box, sphere, capsule, hull); nested compounds refused;
capsule children follow the capsule–hull rule (refused alongside native hulls, §4.4); hull children
on eight-buffer devices collide as their boxes with the existing one-time warning. A compound is
dynamic, kinematic or fixed. Children never collide with each other.

**What it serves.** Vehicles (a chassis of a few boxes and hulls; wheels stay separate bodies on
hinges, STE-3336), furniture (a table of five boxes), concave dynamic props, and three-destruction
fragments welded into chunks (today welded with joints; a compound is one block instead of N plus
joints).

## 4. Binding budget

### 4.1 Today (storage buffers per compute stage; uniforms do not count)

| Layout | Storage buffers | Source |
|---|---|---|
| broadphase | 7 | `collision-stage.ts:140` |
| contacts | 8, 9 with native hulls | `collision-stage.ts:141` |
| args / refs | 3 / 2 | `collision-stage.ts:142-143` |
| solve | 8 | `solve-stage.ts:177` |
| integrate | 2 | `solve-stage.ts:178-185` |
| topology | 7 + contact points = 8 | `topology-stage.ts:64` |
| raycast | 6 | `raycast.ts:218-222` |
| sensor preparation | 5 | `collision-stage.ts:409-412` |

The device default and the M4 Max adapter's figures are in §8. `maxStorageBuffersPerShaderStage`
counts across every bind group of a pipeline, so a second bind group does not create room.

### 4.2 One shared geometry buffer

Hull records stay byte-for-byte as they are (`wgsl-hull.ts:14-20`) and keep `SHAPE_HULL + offset`.
New records start with a header whose first word is a kind (MESH 1, HEIGHTFIELD 2, COMPOUND 3) and are
addressed by `angVel.w = SHAPE_GEOMETRY − offset`, `SHAPE_GEOMETRY = −16` (so −1 particle and −2
capsule keep their codes and −3 to −15 stay free). The offset is exact in f32 below 2²⁴ − 16 vec4s
(256 MiB of buffer), the same bound hulls have (`storage-budget.ts:63`). The allocator, growth,
pinning and fixed-plan accounting are the hull buffer's (`solver.ts:1719-1798`); the fixed-plan field
`hullVec4s` gets an alias `geometryVec4s` (decision 2). The buffer's size is bounded by
`maxStorageBufferBindingSize` (§8), which bounds the triangles a World can hold: about 3.3M
triangles in 128 MiB at 40 B each, more with quantised nodes or heightfields.

Packing everything into one buffer costs no binding in any layout. The alternative, one buffer per
dataset, needs a binding per dataset in every kernel that reads them, which no layout has.

### 4.3 Where each piece goes

| Kernel (new unless noted) | Layout | Storage buffers | Device |
|---|---|---|---|
| `findPairs` routing variant (geometry pairs to the pair buffer's geometry region, counter word 14) | broadphase, unchanged | 7 | all |
| `argsGeometry` (1 thread: indirect arguments for the geometry pairs, a slot after the existing ones, as particle solvers lengthen the args buffer, `layout.ts` `IA_PCOLOR`) | args, unchanged | 3 | all |
| `geometryContacts`: per geometry pair, BVH or cells or children, triangle tests, reduction, staged manifolds | new: params (uniform), bodies R, pairs R, geometry R, staging W, counters W, filters R | 6 (7 with the CCD variant's aux, §5) | all |
| `emitStaged`: per staged manifold, reserve the manifold and contacts, keyed warm start, write | **contacts layout**, with the staging buffer bound at binding 2 (the pairs slot) in its own bind group | 8 | all |
| `hashInsert`, `narrowphase`, `reuseManifolds` | contacts, unchanged text | 8 / 9 | all |
| solve, topology, integrate | unchanged | 8 / 8 / 2 | all |
| raycast variant | raycast, unchanged | 6 | all |

**Staging record:** ids (a, b, count, flags), normal and friction, then up to 8 × (point on A xyz +
key, point on B xyz + pad) = 18 vec4 = 288 B a manifold. For 10,000 bodies each with one manifold on
a mesh that is 2.9 MB written and read per step: the cost of the split, to be measured against the
fused alternative.

**Larger devices.** With nine or more storage buffers the geometry buffer is already bound at binding
9 of the contacts layout (as the hull buffer). A fused `geometryNarrowphase` on that layout would skip
the staging round trip. **Recommendation: one path, the split, on every device first; fuse on 9+
devices only if the staging traffic measures as significant** (decision 1). The split also shows that
native hulls could work on eight-buffer devices by the same route; that is not proposed here.

### 4.4 What is refused where

| Pair or feature | 8-buffer device | 9+ device |
|---|---|---|
| sphere, particle, capsule, box against mesh or heightfield | native | native |
| hull against mesh or heightfield | hull as its box (as against everything there) | native |
| compound children: box, sphere, capsule | native | native |
| compound hull children | as boxes, with the existing one-time warning | native |
| capsule against hull (body or child, either way) | allowed (hulls are boxes) | **refused, unchanged** (`capsuleHullCollisions: false`) |
| mesh, heightfield against mesh, heightfield | never: both fixed, no pair is emitted | same |
| dynamic mesh or heightfield | refused (use a compound or SDF) | refused |
| geometry body as a sensor | refused in these slices | refused |
| geometry bodies under the SDF backend, collision backends, custom contact shaders | refused, as capsules are | refused |
| geometry bodies with fixed storage | allowed, within `geometryVec4s` and `geometryStaging` | allowed |
| more than 64 large geometry bodies | refused at `add…` (§1.2) | refused |

## 5. Continuous collision

### 5.1 What exists

Discrete detection at the start of each step: a body moving more than its size plus the other's in
one step can pass through (G4: "Absent: discrete only. Remedy today is a smaller `dt`").
**Speculative particle contacts** (D2-5, opt-in): a dynamic particle within `s` of a fixed body is
paired and gets a contact storing its gap, `c0x = (gap + margin)/(1 − α)`, so `evalContact`'s
`c0x·(1 − α)` is the whole gap and the row only pushes once the step closes it
(`wgsl-collision.ts:791-800`). Measured on the M4 Max: holds for `v·dt ≤ s`; grid cells widen by `s` only while a small
fixed rigid body sits in the grid (+84% at `s` = 0.2 with one, ±1% without; API.md "Speculative
particle contacts").

### 5.2 What fast rigid bodies need, and why speculative contacts

| | Speculative contacts (chosen) | Time-of-impact sweeps | Substeps |
|---|---|---|---|
| Fits the GPU step | Yes: contacts are made before the iterations as now | No: per-body sequential advancement to the first impact, then re-solving the rest of the step | Yes |
| Cost | Pairs and contacts near fast bodies only; zero when unused | Serial work per impact | Whole step × substeps |
| What AVBD gives | A contact row is an inequality evaluated at the iterate (`C ≈ C0 + J·Δx`), so a separated contact exerts nothing until the iterate closes it; the `c0/(1 − α)` encoding removes the stabilisation scaling; already working for particles | — | — |
| Known weaknesses | Rotation not swept; normal fixed at the step's start; a fast body grazing past an edge can be stopped by the contact plane beyond the edge ("ghost" speculative contacts, [Catto, Continuous Collision, GDC 2013](https://box2d.org/files/ErinCatto_ContinuousCollision_GDC2013.pdf)) | Missed rotational impacts; complexity | Cost |

**Mechanism for rigid bodies.** For a dynamic body flagged for CCD (§5.3) with speed `v`, the pad is
`s = |v|·dt` (last step's velocity, in the body record), padded by the margin. The broadphase variant
pairs it within `s` of fixed bodies; the narrowphase grows its shape by `s` for the test, then moves
the points back to its surface, exactly as `speculativeParticle` does; `geometryContacts` queries the
BVH or cells with the box swept by `v·dt`. Stored gaps use the same `c0x` encoding (α < 1 required,
as D2-5 checks).

**The grid.** The 27-cell probe covers a body only up to half a cell, so a fast body's swept box can
leave it. In the CCD variant of `findPairs`, a CCD body probes the cells its swept box covers, up to
5 × 5 × 5 cells; past that its reach is capped and counted (bit 3), and the documented maximum speed is
`2·cellSize/dt`. Large fixed bodies (meshes, heightfields, slabs) need no cell walk: they are in the
large list and every dynamic body tests them (§1.2).

**Scope of the first slices:** fast bodies against **fixed and kinematic** bodies, including meshes
and heightfields. Fast against dynamic bodies (two bullets, a bullet into a thin dynamic plate) is a
later slice: both pads add, and the pair is emitted once.

**Bullets through thin triangle walls** (acceptance, §9.2 case 9): a 5 cm sphere at 40, 100 and 200 m/s
at `dt` 1/60 (0.67, 1.67, 3.33 m a step) against a 2 cm wall as a closed box mesh (one-sided) and as a
single double-sided quad: no crossing with CCD; crossing recorded without. One-sided triangles stop
nothing coming from behind by design; a wall that must stop bullets from both sides is closed or
double-sided.

### 5.3 The per-body flag, and zero cost when unused

The body record has no spare word (BODY_AUX_DESIGN §2.3); `aux.w` is the restitution candidate
(RESTITUTION_DESIGN) and is bound only by `warmStartBodies`; BODY_AUX_DESIGN §7 routes CCD flag bits
to a widened filter record, a reviewed migration not yet approved. So:
- **First slice: a World-level threshold, no per-body storage.** `ccd: { minSpeed }` (m/s, default
  off): any dynamic body faster than it gets the speculative pad. All that is read is `vel`, already in
  the body record. Cheap to reason about, and enough for "bullets and fast debris".
- **Later: per-body `ccd: true`** in the widened filter record when G3 decides it (decision 9).

**Zero cost when unused:** with the option off, no CCD variant is compiled and every module is the
text it is today (the D2-5 pattern: fake-device fingerprints and pinned module hashes). Turning it on
compiles the broadphase and geometry variants once; setting the threshold back to off leaves them
compiled (as `particleContactDistance` does), costing only the per-body speed test.

## 6. Queries

The CPU query snapshot (`World.querySnapshot`) must answer for meshes, heightfields and compounds, and
API.md's rule holds: a shape without its snapshot kernel makes `querySnapshot` throw.

- **Meshes and heightfields are static, so their CPU data is built once and shared by every snapshot**:
  the cooked arrays from §1.1 (vertices, triangles, flags, the BVH with f64 bounds), kept by the World
  for the mesh's life, referenced (not copied) by each snapshot. The snapshot's body BVH holds the
  mesh's world box as one entry; the kernel transforms the query into mesh-local space and walks the
  mesh BVH. A kinematic mesh uses the read pose like any body.
- **Kernels.** Rays: the BVH walk and Möller–Trumbore of `StaticQueryScene` (`scene.ts`), or the
  heightfield's cell walk. Overlap, sweep and closest point: GJK (`snapshot/gjk.ts`) between the query
  shape's core and each candidate triangle (a triangle is a three-point support set), sweeps by the
  same conservative advancement. Results gain `subshape` (the triangle id, or the child index for a
  compound; `null` for single-shape bodies), as roadmap C2 asks.
- **Compounds:** the kernel loops the children, each with the existing kernel of its shape, and
  reports the child as `subshape`.
- **One cook, two users.** `StaticQueryScene` today builds its own `TriangleBvh` from arrays of
  arrays: measured 129 bytes of JS heap a triangle (129 MB for 1M triangles) and 3.3 s to add a 1M
  triangle mesh (§8). The World's mesh should hold the cooked typed arrays once (about 40 B a triangle
  in f32, or 2× that with f64 bounds) and give both the GPU upload and the queries their views;
  `StaticQueryScene` can adopt a cooked mesh too (roadmap C4: "shares cooking with
  `StaticQueryScene`").
- **Costs measured today** for the existing CPU scene (§8, M4 Max, one thread): a downward ray 7 to
  10 µs, a 0.5 m sphere overlap 13 to 22 µs, a sphere sweep 32 to 47 µs, from 2k to 1M triangles,
  growing slowly with size. Snapshot kernels should be at least this fast; these are the baseline.

## 7. Authoring and API

### 7.1 Static meshes

```ts
const level = world.addStaticMesh(geometry, {          // THREE.BufferGeometry, or { positions, indices? }
  position, rotation,                                  // placement (the geometry's own frame is kept)
  friction: 0.6, group, collidesWith,                  // as other bodies
  doubleSided: false,                                  // §1.5
  edgeAngle: 5,                                        // degrees, active-edge threshold (§1.4)
  weld: 1e-5,                                          // weld tolerance, relative to the bounding box diagonal
  materials?: Uint8Array,                              // per-triangle material id → friction table (decision 10)
});
level.cook;      // { triangles, welded, degenerate, duplicate, boundaryEdges, nonManifoldEdges, activeEdges }
level.moveTo(pose);   // kinematic platforms: after WC-6 (decision 7)
```

- **Input.** Indexed or non-indexed `position` attribute (any `BufferAttribute`, interleaved
  included); groups and other attributes ignored. The geometry's local frame is kept: the World places
  the body at the box centre and stores vertices relative to it; `level.position` reports the
  geometry's origin as given, not the box centre.
- **Cook** (CPU, at `addStaticMesh`, or `await World.cookMesh(geometry)` in a worker with the result
  passed to `addStaticMesh`, §7.4): weld positions within the tolerance (hash grid), drop zero-area
  and index-degenerate triangles and exact duplicates, build adjacency, flag active edges and
  vertices, build the BVH, flatten. The report counts what was removed.
- **Errors (thrown, nothing allocated):** non-finite positions; no triangles left after cleaning; more
  than 2²¹ triangles (split the mesh); geometry buffer full (`StorageCapacityError('geometryVec4s')` on
  fixed storage); SDF backend, collision backend or custom contact shaders; more than 64 large
  geometry bodies. `level.setMass`, `addJoint` with a mesh as a dynamic end, and sensor options
  throw with the reason.

### 7.2 Heightfields

```ts
const terrain = world.addHeightfield({
  heights: Float32Array,  rows: 513, columns: 513,      // row-major samples
  size: [512, 512], position, rotation?,                // metres; local up is +y
  holes?: Uint8Array,                                   // 1 per cell, nonzero = hole
  precision: 'u16',                                     // or 'f32' (decision 12)
  friction, group, collidesWith,
});
```

Errors: rows or columns below 2 or above 1025; `heights.length !== rows × columns`; non-finite
heights; a height range that quantises worse than 1 mm in u16 when `precision` is not given (then it
switches to f32 and says so in a warning).

### 7.3 Compounds

```ts
const cart = world.addCompound({
  parts: [
    { shape: 'box', size: [2, 0.4, 1], position: [0, 0.5, 0] },
    { shape: 'hull', vertices, position: [0.8, 1, 0], rotation },
    { shape: 'capsule', radius: 0.1, halfHeight: 0.5, position: [-0.8, 1, 0] },
  ],
  density: 400, position, rotation, fixed?: false,
  massProperties?: { mass, moments },
});
cart.parts.length;   // children, in the order given; `subshape` in events and queries is this index
```

Errors: no parts or more than 16; a nested compound; a non-positive size; a capsule part with native
hulls live (and the reverse); hull parts beyond the 32-vertex limit (as `addHull`).

### 7.4 Capabilities, scene spec and caching

- `world.capabilities`: `staticMeshes`, `heightfields`, `compounds` (now `boolean`), `ccd` — true on the
  standard backend with built-in shaders; `geometryHullCollisions: 'native' | 'box-fallback'`, which
  says how hulls meet meshes and how hull children collide. A migration line for `compounds`
  (literal `false` → `boolean`), as D1-7 did for `particles`.
- **Scene spec version 4:** `bodies[].shape: 'mesh'` with `meshAsset` (an asset id with a content hash,
  as SDF bodies reference assets) and the §7.1 options; `'heightfield'` with inline or asset heights;
  `'compound'` with `parts`; a World-level `ccd`. The version and hash rule of versions 2 and 3
  (SCENE_SPEC) applies: a spec gets version 4 only when it uses one of these.
- **Cooked cache.** The cook is deterministic, so its typed arrays (plus a version and the source hash)
  can be stored and loaded instead of recomputed: the answer to a 3 s cook at 1M triangles. The cache
  format belongs to roadmap B-series (AD-8) and is not designed here.

## 8. Scale and cost: what was measured

Script: [`scripts/world-colliders-measure.ts`](../scripts/world-colliders-measure.ts); output:
[`docs/measurements/world-colliders-2026-12-03.json`](measurements/world-colliders-2026-12-03.json).
M4 Max, Node 25, headless Dawn (Metal). Other sessions were using the machine (see each table).

### 8.1 CPU: the existing BVH and query scene, and the cook prototype

Terrain-like grid meshes (1 m cells, heights ±0.5 m, smooth), one thread, `--expose-gc` for the heap
figure. Load average about 3 to 16 while running (other sessions' jobs).

| Triangles | Vertices | BVH build | Nodes (leaves ≤ 8) | Depth | Cook prototype (adjacency + flags) | Active edges | `StaticQueryScene.addMesh` | JS heap a triangle | Ray | Sphere overlap (r 0.5) | Sphere sweep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2,048 | 1,089 | 7.9 ms | 511 | 9 | 1.4 ms | 2.08% (boundary) | 9.9 ms | 218 B | 7.1 µs | 13.5 µs | 31.6 µs |
| 20,000 | 10,201 | 52.8 ms | 8,191 | 13 | 3.7 ms | 0.67% (boundary) | 55.2 ms | 125 B | 6.4 µs | 15.3 µs | 34.9 µs |
| 199,712 | 100,489 | 509 ms | 65,535 | 16 | 45.9 ms | 0.21% (boundary) | 593 ms | 129 B | 8.6 µs | 20.2 µs | 42.5 µs |
| 999,698 | 501,264 | 2,938 ms | 262,143 | 18 | 369 ms | 0.09% (boundary) | 3,285 ms | 129 B | 9.9 µs | 22.4 µs | 47.3 µs |

Queries: 2,000 each, random positions over the mesh; the ray points down, the sweep moves 3.2 m.
No non-manifold edges. Three runs were made; the JSON holds the last, and the two before it were within
about 15% on build and cook times (8.7 / 49 / 490 / 2,852 ms and 9.1 / 41 / 533 / 3,203 ms for the
BVH).

Readings: BVH build grows a little faster than linearly (it sorts each node's range), **2.9 s at 1M
triangles**; the prototype cook (adjacency and flags) is about a tenth of that; queries grow slowly
(about 1.4× from 2k to 1M triangles); the query scene holds about **129 bytes of JS heap per
triangle**, three times the proposed GPU layout.

### 8.2 GPU: device limits and today's collision phase

**Limits** (Dawn on the M4 Max's Metal adapter): the adapter offers 10 storage buffers per stage,
4 GiB per storage binding and per buffer; a device made without asking gets the WebGPU defaults: **8
storage buffers per stage, 128 MiB per storage binding, 256 MiB per buffer, 4 bind groups**. The GPU
tests and app request the adapter's limits (`tests-gpu/device.ts`); a page that does not gets the
defaults, which is why §4 designs for eight.

**Today's collision cost with large fixed bodies.** N spheres (r 0.25) or boxes (0.5 m) resting on a
1 m grid on one 200 m slab, or on the same floor as 8 × 8 tiles (64 large fixed bodies, the most the
large list holds); 4 iterations, default parameters; contact reuse on (the default: still pairs skip
the narrowphase) or off (every pair runs the narrowphase every step). Wall time per step with the
queue kept busy, median of 7 batches of 20 steps (run 2 of the JSON; other sessions' GPU tests and
measurement scripts were running during it, listed per row in the JSON; the 64k-sphere, 64-tile,
reuse-off row overlapped another job's start and is not used below):

| Shape | Bodies | Pairs (1 slab / 64 tiles) | 1 slab, reuse on | 1 slab, reuse off | 64 tiles, reuse on | 64 tiles, reuse off |
|---|---|---|---|---|---|---|
| sphere | 4,000 | 4,000 / 4,388 | 0.344 ms | 0.344 ms | 0.377 ms | 0.378 ms |
| sphere | 16,000 | 16,000 / 16,764 | 0.419 ms | 0.422 ms | 0.446 ms | 0.448 ms |
| sphere | 64,000 | 64,000 / 65,523 | 0.820 ms | 0.881 ms | 0.882 ms | (1.775 ms, contended) |
| box | 4,000 | 4,000 / 4,388 | 0.428 ms | 0.453 ms | 0.421 ms | 0.451 ms |
| box | 16,000 | 16,000 / 16,768 | 0.525 ms | 0.576 ms | 0.580 ms | 0.732 ms |
| box | 64,000 | 64,000 / 65,527 | 1.141 ms | 1.458 ms | 1.329 ms | 1.367 ms |

Readings (M4 Max, shared GPU; differences of a few hundredths of a millisecond are within the noise):
- **Narrowphase per pair is cheap today.** Turning reuse off adds 0.025, 0.051 and 0.317 ms for 4k,
  16k and 64k box–slab pairs (4 contacts each): about **3 to 6 ns a box pair**, amortised over a
  parallel dispatch; spheres add at most 0.06 ms at 64k (under 1 ns a pair). A mesh pair (BVH walk
  plus several triangle tests, then staging) will cost a multiple of a box pair; how large a multiple
  is the first thing WC-4 and WC-6 must measure, at these body counts.
- **The large-body list is cheap at 64 entries.** 63 more large fixed bodies cost 0.03 ms (spheres,
  4k and 16k), 0.06 ms (spheres, 64k) and up to 0.19 ms (boxes, 64k) a step, with reuse on. So a few
  large geometry bodies per World cost little in the broadphase; the cost is in what each pair does.
- **Timestamps are coarse here.** Isolated-step collision phases read 0.13 to 0.59 ms in steps of
  about 65.5 µs on this adapter (the JSON's `timestampCollisionMs`); wall time differences were used
  instead. A third run (in the JSON as `gpu_run3_contended`) overlapped heavy GPU jobs and varied by
  up to 10×; it is kept only to show the spread.

### 8.3 What must be measured on the M1 and the GTX 1080

None of the following can be inferred from the M4 Max:
- `maxStorageBuffersPerShaderStage` and `maxStorageBufferBindingSize` as Chrome and Safari expose them
  there (whether hulls, and so hull–mesh contacts, are native; how many triangles fit one binding).
- `geometryContacts` time per geometry pair on a 200k-triangle level with 4k and 16k dynamic bodies,
  and the staging round trip (§4.3), against the same bodies on a flat box floor.
- Divergence: one thread per geometry pair with variable triangle counts; the GTX 1080's warp of 32
  versus Apple's SIMD groups.
- The BVH build and cook time in a browser worker on the M1 (the main-thread freeze budget).
- The CCD broadphase variant's cell walk with many fast bodies.
- §9 demo frame times at the stated scales.

## 9. Demos and acceptance scenes

### 9.1 Demos (original geometry generated in code; no third-party assets)

1. **Pour into a level:** 4,000 then 16,000 mixed boxes, spheres, capsules and hulls poured into a
   procedurally built level (rooms, stairs, ramps, pillars, about 50k triangles) as one static mesh.
2. **Marble run:** a swept-tube track (about 100k triangles, curved, banked, with jumps) and 500
   marbles; the internal-edge showcase (no hops on the seams).
3. **Vehicles on terrain:** compound chassis (box and hull parts) with four sphere wheels on hinge
   motors (STE-3336/3338), 20 vehicles on a 513² heightfield with holes and a rockslide of 2,000 hulls.
4. **Shooting gallery:** spheres fired at 100 and 200 m/s through rows of thin mesh walls and
   double-sided quads, with CCD on and off side by side.
5. **Destruction chunks:** three-destruction fragments grouped into compounds tumbling down terrain.

Pages are not viewed on this machine (remote QA only); frame times on target hardware are owner-run.

### 9.2 Acceptance cases (bounds provisional until each step's first measurement; M4 Max)

| # | Case | Pass |
|---|---|---|
| 1 | GPU BVH traversal against brute force: 10,000 random boxes against meshes of 2k, 200k triangles | Candidate triangle sets equal (every overlapping triangle found; none missing after f32 rounding) |
| 2 | Random pairs, 300 per kind: sphere, particle, capsule, box, hull against a triangle (face, edge, vertex regions; front, back, double-sided) | Depth within 1e-5 m and normal within 1e-4 rad of an f64 oracle; contact counts equal |
| 3 | Sphere and box sliding across a flat floor of 2 × 32 × 32 triangles at 1, 5, 10 m/s, edges inactive | Largest vertical speed below 1e-3 m/s and no change of direction above 1e-3 rad; same as a box floor within 1% in speed after 2 s |
| 4 | The same over a floor with a T-junction seam and over a 10° convex crease | T-junction: bump recorded (expected); crease: contact on the crease (active) |
| 5 | Resting: box, sphere, capsule, hull on a mesh floor and on a heightfield, 10 s | Height within 2e-5 m of the margin rest; no drift above 1e-4 m |
| 6 | Closed room (one mesh) holding 1,000 then 10,000 mixed bodies for 60 s | None escapes; no NaN; overflow 0 or counted and the step marked |
| 7 | Compound against the same parts welded with fixed joints, rest pose and an impact | Poses within 1 cm after 2 s; fewer constraints; subshape ids stable |
| 8 | Heightfield: sphere rolling across cell edges and holes | Bump below the bound of case 3; falls through holes; rays hit as the CPU oracle |
| 9 | Bullets: 5 cm sphere at 40, 100, 200 m/s, `dt` 1/60, into a 2 cm wall (closed mesh; double-sided quad; box) | With CCD: no crossing, no energy gain; without: crossing recorded; grazing deflection below a stated angle |
| 10 | Queries: snapshot rays, overlaps, sweeps, closest points against meshes, heightfields, compounds | Equal to the brute-force reference (`tests/helpers/query-reference.ts` extended) |
| 11 | Defaults unchanged | Fake-device fingerprints of a World without geometry or CCD; pinned module hashes; contacts module text identical when geometry exists (the geometry path adds modules, it does not change the contacts module) |
| 12 | Fixed storage | A fixed plan with geometry steps with no allocation; `StorageCapacityError` names `geometryVec4s` and `geometryStaging` |

## 10. Order of work

Each PR runs `pnpm check`; PRs touching collision compare fake-device fingerprints and module hashes
with `main`, as D1-3 to D2-5 did.

| PR | One-sentence scope | Depends on | Gate beyond `pnpm check` |
|---|---|---|---|
| **WC-1** | Geometry buffer: header kinds, `SHAPE_GEOMETRY` codes, `geometryVec4s` alias, allocator tests; host only, no WGSL | — | Case 11 |
| **WC-2** | `cookTriangleMesh` (CPU): weld, clean, adjacency, active edges and vertices, BVH with a leaf-size option and outward f32 rounding, flat typed arrays | — | Unit tests (cube: all edges active; flat grid: boundary only; concave L: crease inactive); cook times at 20k, 200k, 1M recorded |
| **WC-3** | GPU BVH traversal kernel and a test-only candidate dump (roadmap C4's first slice) | WC-2 | Case 1 |
| WC-4 | Routing variant, `geometryContacts`/`emitStaged` with sphere and particle against triangles, `addStaticMesh` (fixed), raycast variant, `capabilities.staticMeshes` | WC-1, WC-3 | Cases 2 (sphere), 3 (sphere), 5 (sphere), 11 |
| WC-5 | Capsule against triangles | WC-4 | Cases 2, 3, 5 (capsule) |
| WC-6 | Box and hull against triangles: SAT with active edges, clipping, slots and reduction, keyed warm start, still-pair reuse | WC-4 | Cases 2-6 |
| WC-7 | Query snapshot kernels for meshes (shared cook) and `StaticQueryScene` adopting cooked meshes | WC-2 | Case 10 (meshes) |
| WC-8 | Heightfields: record, cell lookup, holes, on-the-fly edges, `addHeightfield`, ray and snapshot kernels | WC-4 (sphere first), WC-6 for boxes | Cases 5, 8, 10 |
| **WC-9** | Compound mass composition and child records (CPU), `addCompound` refusing until WC-10 | — | Mass and inertia against a voxel integration; principal frames |
| WC-10 | Compound narrowphase on the geometry path (primitives, then meshes and heightfields), key repacking, snapshot kernel, `capabilities.compounds` | WC-6, WC-9 | Cases 7, 10 |
| WC-11 | Kinematic meshes (`moveTo`, `drive` on a mesh body) | WC-6 | A box carried by a moving mesh platform as by a moving box, within 1 cm over 2 s |
| **WC-12** | CCD first slice: World `ccd: { minSpeed }`, broadphase cell-walk variant, speculative rigid contacts against fixed boxes and spheres | — | Case 9 (box wall); case 11 with CCD off |
| WC-13 | CCD against meshes and heightfields (swept BVH and cell queries) | WC-6, WC-8, WC-12 | Case 9 (mesh, quad) |
| WC-14 | Scene spec version 4, loader, bench rows (pour into a level, vehicles on terrain), demos of §9.1 | WC-6, WC-8, WC-10, WC-13 | Version 1-3 hashes unchanged; two bench runs recorded; target-hardware times owner-run |

**Parallel from the start:** WC-1, WC-2, WC-9 and WC-12 touch different code (host allocator, a CPU
module, CPU mass code, the broadphase's CCD variant) and are each worker-sized. WC-3 and WC-7 follow
WC-2 and run beside each other. WC-5, WC-6 and WC-8's sphere slice can run in parallel once WC-4 lands;
WC-6 is the hardest and should go to the most careful worker.

## 11. Risks, and what I could not determine

**Risks**
- **Box and hull against triangles (WC-6)** is the largest piece and where ghost contacts survive if
  anywhere: SAT on a flat polygon, edge axes against inactive edges, clipping against a triangle's
  side planes. Its acceptance (cases 3, 4) may need more than one round.
- **Divergence in `geometryContacts`:** one thread per pair with 1 to 64 triangles. If it measures
  badly, a two-stage midphase (pairs → (body, leaf) candidates → one thread per candidate) is the
  fallback; it costs a candidate buffer and a dispatch.
- **Staging traffic** (288 B a manifold each way) on the GTX 1080; the fused 9+ path is the fallback.
- **Warm-start churn across triangles:** matching manifolds by normal (§1.6) should hold a sliding box;
  a rolling sphere on a curved mesh changes normal continuously, so its manifold may rematch every step.
- **Many manifolds per pair** stress `topoSecondary` ordering and determinism; untested with geometry.
- **Cook time** on the main thread: 3.3 s at 1M triangles here, more on an M1 (unmeasured).
- **f32 far from the mesh centre:** levels larger than a few hundred metres must be split.
- **Key bits:** 21-bit triangle ids per mesh, and the compound–mesh hash (§3).
- **Contact event aggregation** for multi-manifold pairs is not deterministic in which point it reports.

**Could not determine**
- Any number on the M1 or the GTX 1080 (§8.3).
- How Jolt, Bullet or PhysX actually implement internal-edge handling and speculative contacts: from
  memory only, marked unverified.
- Whether the Gauss-map edge pruning of `wgsl-hull.ts` can handle a triangle as a flat polytope (I
  read it as degenerate and proposed brute-force edge axes instead).
- The real cost of `geometryContacts`: no mesh narrowphase exists to time; §8.2 gives today's
  per-pair collision cost as the reference it will be compared against.
- Linear state of STE-3341/3342/3331 beyond the roadmap's 2026-11-10 table (no Linear access used).

## 12. Decisions for the owner

| # | Decision | Options | Recommendation | Why |
|---|---|---|---|---|
| 1 | Geometry contact path | (a) split stage/emit on every device; (b) fused on 9+ devices, meshes refused on 8; (c) both | **(a), fuse later on 9+ only if measured** | One code path, works on default devices, no layout change |
| 2 | Where the data lives | (a) one shared geometry buffer (today's hull buffer); (b) a buffer per dataset | **(a)** | No layout has a free binding for (b) |
| 3 | BVH node format | (a) f32, 32 B; (b) quantised, 16 B | **(a) first** | Simpler and exact; (b) saves 20% of a mesh's bytes once a level needs it |
| 4 | Internal edges | (a) active-edge flags + normal-merged manifolds; (b) merging only; (c) nothing, document bumps | **(a)** | (b) does not stop the first tilted contact |
| 5 | Sidedness | (a) one-sided default, `doubleSided` option; (b) double-sided default | **(a)** | Closed level geometry is the main case; one-sided stops push-through to the wrong side |
| 6 | Limits | 2²¹ triangles per mesh, 1025² samples per heightfield, ≤ 64 large geometry bodies | **As listed** | Key bits and the large-body list; split larger inputs |
| 7 | Kinematic meshes | (a) after WC-6; (b) never | **(a)** | Mesh-local storage makes it nearly free; moving platforms are a common game need |
| 8 | Compounds | Children in the geometry buffer, ≤ 16, per-child friction; per-child groups now or later; compound–mesh keys hashed to 17 bits or children against meshes limited | **Geometry buffer, ≤ 16, per-child friction now, groups later; hash the triangle id** | Keeps one block per compound; groups add 16 B a child and filter work |
| 9 | CCD flag | (a) World `minSpeed` first, per-body later in a widened filter record; (b) per-body now in `aux.w`; (c) per-body now by widening filters | **(a)** | No ABI or lane conflict with restitution; per-body waits for G3's filter decision |
| 10 | Per-triangle materials | (a) a material id per triangle (8 bits) with a friction table; (b) one friction per mesh | **(b) first, (a) with WC-14** | Most levels need one or two materials; the bits are reserved |
| 11 | Manifolds per geometry pair | K = 2, 4 or 8 | **4** | A body in a corner touches three faces; more costs storage for rare cases |
| 12 | Heightfield precision | (a) u16 default with f32 option; (b) f32 only | **(a)** | Half the memory; 1.5 mm quanta over 100 m |
| 13 | SDF for static levels | (a) meshes for static levels, SDF for dynamic concave; (b) bake levels to SDF | **(a)** | §1.8: thin walls, edges, memory and refusals |

## Progress notes

Where the design was silent or wrong against the code on `main`, the smallest consistent choice was made and
is recorded here, dated, per step. The proposal text above is left as it was written.

### 2026-12-03, STE-3343: WC-1 (geometry buffer, host only)

Source: `main` at `543b069`. Code: [`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts), the hull
allocator section of `solver.ts`, `geometryVec4s` in `storage-budget.ts`, tests in
[`tests/geometry-buffer.test.ts`](../tests/geometry-buffer.test.ts). No WGSL, layout, buffer, descriptor row or
pinned hash changed (case 11).

- **The kind word applies to new records only.** A hull record's word 0 is its absolute vertex start
  (`at + 2`, `wgsl-hull.ts`), not a kind, and hull records stay byte-for-byte. So a record is found by the
  body's shape code (`SHAPE_HULL + offset` or `SHAPE_GEOMETRY − offset`), never by reading word 0 of an
  arbitrary offset; `geometryKindAt` is for records known to be geometry.
- **`SHAPE_GEOMETRY` is in `layout.ts` but not in `PRELUDE_3D`**, like `SHAPE_CAPSULE`, and is not exported
  from `advanced` yet (no consumer). `geometryShapeCode(offset)` refuses offsets from 2²⁴ − 16 up.
- **One allocator.** The solver's `hullTop` and `hullFree` became one `GeometryAllocator`, used by hulls and by
  the new `@internal` `allocateGeometry` / `writeGeometry` / `freeGeometry`. Behaviour for hulls is unchanged
  (first fit, split from the front, neighbours merged, `top` never falls back); a 400-step hull pin/unpin
  churn, adaptive and fixed, writes a log with the same SHA-256 on `main` and here. The one addition is that
  `release` refuses a double free or a block outside what was handed out, which hulls never hit.
- **`hullTop` and `hullFree` stay readable** on the solver as `@internal` getters over the allocator: unedited
  tests (`tests-gpu/fixed-storage`, `tests-gpu/hulls`, `tests/sensor-preparation`) read those names, and the first
  GPU gate run caught the two that needed them.
- **Names.** The descriptor row and its buffer stay `hulls` and `BufferCapacities3D.hullVec4s` (a rename would
  change pinned labels). `geometryVec4s` is an alias in the *fixed storage option* and a second field of the
  resolved plan (equal to `hullVec4s`; `buffers` and `totalBytes` unchanged). Passing both is refused, even
  when they agree. Errors name the field the caller used: floor and f32-limit failures are
  `StorageLimitError('geometryVec4s' | 'geometryOffset')` for the new name and the existing
  `'hullVec4s' | 'hullOffset'` for the old; `allocateGeometry` throws `StorageCapacityError('geometryVec4s' |
  'geometryOffset')`, hull pins keep `'hullVec4s'`. `StorageResource` gains the two new names.
- **The geometry buffer exists on every device**, 8 or 9+ storage buffers: it is made with the solver, only
  *bound* in the contacts layout when native hulls are on. Geometry allocation therefore does not require
  `hulls`.

### 2026-12-03, STE-3343: WC-2 (`cookTriangleMesh`)

Source: `main` at `543b069` plus WC-1. Code: [`src/queries/mesh-cook.ts`](../src/queries/mesh-cook.ts), tests in
[`tests/mesh-cook.test.ts`](../tests/mesh-cook.test.ts), times in
[`mesh-cook-2026-12-03.json`](measurements/mesh-cook-2026-12-03.json) from
[`scripts/mesh-cook-measure.ts`](../scripts/mesh-cook-measure.ts). The existing `TriangleBvh` and
`StaticQueryScene` are untouched; the cook is a new, separate builder (typed arrays, no per-triangle objects).

- **"Cube: all edges active" means the twelve geometric edges.** A cube of 12 triangles has 18 edges; the six
  diagonals lie inside a face, are coplanar, and are inactive by §1.4's own rule. The test asserts 12 of 18 and
  that every one of the twelve is active; a tetrahedron and an octahedron (no coplanar faces) have *every* edge
  active, also tested. The room corner of §1.4's concave case is tested both ways (from inside: inactive; from
  outside: active), and a solid L-prism: 17 of 30 edges active (the re-entrant crease, 6 side diagonals and 6 cap
  diagonals inactive).
- **Vertices are stored relative to the box centre and the cook reports `center`.** §1.1 puts this in the body's
  placement, but rounding to f32 is the one lossy step, so the subtraction is done once in f64 before it; the
  body (WC-4) is placed at `center`. Tested: translating the input only moves `center`; a mesh at 1e6 keeps a
  0.001 feature (f32 steps are 0.0625 there).
- **The BVH is built over f32 vertices as stored, in f64, then widened.** Bounds are exact in f32 already; the
  design's "one ulp out" is applied anyway to every node (never denormal, never past ±f32 max, so no
  Infinity). A child is inside its parent, and every leaf's bounds are strictly outside every triangle in it
  (tested). Siblings are adjacent (`right = left + 1`), which the one-child-word node needs.
- **Leaf size and node count are exact.** The median split is made at a multiple of `leafSize` (`leafSize` 1 to
  64, default 4), so there are exactly ⌈T / leafSize⌉ leaves and 2⌈T / leafSize⌉ − 1 nodes, as §1.1's estimate
  says (a plain half split gives up to twice as many), and depth ⌈log₂ leaves⌉ (18 at 1M triangles, leaf 4).
  Measured GPU records: **40.0 to 40.2 bytes a triangle** (vertices 8 + triangles 16 + nodes 16), plus 4
  host-only (`sourceTriangle`, the cooked triangle's input index).
- **Vertices are numbered by first use in leaf order** (locality), triangles are in leaf order, flags in the
  triangle's fourth word: bits 0-2 active edges, 3-5 active vertices, 6 double-sided (the `doubleSided`
  option), 8-15 material id **reserved, zero** (decision 10 chose one friction per mesh first).
- **Edge verdicts.** Boundary (1 triangle), non-manifold (3 or more) and *inconsistent* (two triangles
  running the same way along the edge, i.e. flipped winding: the design is silent) edges are active. A manifold edge is judged once, at its lower half-edge, from the
  signed angle between the face normals about the edge (positive: convex) and applied to both sides, so the two
  triangles never disagree at a threshold. A fold within 0.06° of 180° (two coincident opposite triangles, a
  thin plate) is active from either side; a triangle too thin for an f32 normal keeps its edges active.
  Convexity is checked against an independent opposite-vertex plane test on a rough sphere (about 600
  edges, creases of both signs, none within 0.01° of the threshold).
- **Cleaning order and tolerances.** Weld (hash grid, cell = 2 × tolerance, the lowest-numbered vertex within
  tolerance wins, deterministic), then index-degenerate, then area ≤ 1e-12 × diagonal², then exact duplicates
  (same corners in the same cyclic order; a reversed twin is kept, it is a different face and makes the shared
  edges non-manifold). The report also counts `inconsistentEdges`, `edges` and `activeVertices` beyond §7.1's
  list. The 2²¹-triangle limit is checked on the cleaned count; positions spanning 1e30 or more are refused
  (the area test would overflow).
- **Reference traversals** `meshBoxCandidates`, `meshRayCandidates`, `meshRayClosest` (CPU, in the same file)
  are what WC-3's GPU kernel is compared with. The brute-force test checks them against a linear scan over
  1,500 random boxes and 1,500 random rays for leaf sizes 1, 4 and 16, on a terrain plus a cloud of random
  triangles at several scales: candidate sets equal, nearest ray hit equal.
- **Cook times** ([`scripts/mesh-cook-measure.ts`](../scripts/mesh-cook-measure.ts); M4 Max, Node 25, one
  thread, 7 runs each, terrain-like grids as in §8.1, **other sessions' jobs were running: load average 12 at
  the start, 25 over the previous 5 minutes, so the minimum is the better figure**). Indexed is a typical
  `BufferGeometry`; soup writes out three positions a triangle, so the weld does all the sharing:

  | Triangles | Vertices | Nodes | Depth | Indexed min / median | Soup min / median | Retained a triangle | GPU records a triangle |
  |---|---|---|---|---|---|---|---|
  | 20,000 | 10,201 | 9,999 | 13 | 13.9 / 22.4 ms | 9.3 / 18.3 ms | 44.2 B | 40.2 B |
  | 199,712 | 100,489 | 99,855 | 16 | 92.4 / 93.9 ms | 105.7 / 182.3 ms | 44.1 B | 40.1 B |
  | 999,698 | 501,264 | 499,849 | 18 | 441 / 480 ms | 536 / 540 ms | 44.0 B | 40.0 B |

  The §8.1 prototype took 53 ms / 0.51 s / 2.9 s for the old BVH alone at these sizes, and 3.7 ms / 46 ms / 0.37 s
  for adjacency; the whole cook is about a sixth of that BVH time at 1M. Retained = vertices (16 B ×
  ½ a triangle) + triangles 16 + nodes 32 × ½ + `sourceTriangle` 4; the GPU records are the first three. Peak
  process RSS while cooking 1M triangles was 340 MB indexed and 518 MB as a soup (input arrays included; the
  cook's own transients are the half-edge and centroid arrays, about 150 B a triangle, an estimate from the array list, not measured). The 2²¹-triangle
  boundary is tested and takes about 2 s under load. Not measured: a browser worker, an M1, or the f64-bounds
  variant for §6's CPU queries.

### WC-9, compound mass composition and child records — 2026-12-03, STE-3341

Source: `main` at `543b069` plus branch `ste-3341-compound-mass`. CPU only, no GPU, WGSL, solver or
`ref/` change; M4 Max, Node 25. API summary: [API.md "Compounds, CPU side"](API.md#compounds-cpu-side-wc-9-2026-12-03-ste-3341).

**Landed.** [`src/lib/compound.ts`](../src/lib/compound.ts): `composeCompound` (validation, mass, centre of
mass, inertia tensor, principal frame, children re-expressed in it, bounds), `principalFrame`, `placeCompound`,
`packCompoundRecord` / `unpackCompoundRecord` (the §3 child records as a `Uint32Array`, no geometry-buffer host
code touched); `World.addCompound` and the types `CompoundOptions`, `CompoundPart` (and `BoxPart`, `SpherePart`,
`CapsulePart`, `HullPart`) on the main entry; [`tests/compound-mass.test.ts`](../tests/compound-mass.test.ts).
`addCompound` validates everything, runs the World's refusals, composes the mass properties, then throws
`addCompound: compound bodies are not yet supported (… WC-10 …)`. `capabilities.compounds` stays the literal `false`.

**What a compound needs from the solver (nothing changes there).** The solver applies principal moments about the
**world** axes (Linear STE-3696; API.md "Capsules"). A compound's principal frame is generally rotated against the
frame its parts were authored in, so the body's rotation **must be the principal frame** (`placeCompound`: the
centre of mass, the placement turned by `ComposedCompound.rotation`), `moments[k]` is the moment about principal
axis k, and every child is stored relative to that body frame (`ComposedChild.position/rotation`; what
`packCompoundRecord` writes). A body made at the authored frame with the composed moments would silently get the
wrong inertia. This is exactly how `addHull` already works; WC-10 must do the same and must not skip `placeCompound`.

**Decisions where the design was silent or differed from the code on main** (smallest consistent choice):

1. **Overlaps count twice.** Masses and tensors add; the compound weighs the sum of its parts, not the union.
   Tested (two identical boxes weigh twice one; partly overlapping unit boxes weigh 2).
2. **Field names follow the existing API, not §7.3's sketch:** capsule `halfLength` (as `addCapsule`; the sketch
   said `halfHeight`), hull `points` or a prebuilt `hull` (as `addHull`; the sketch said `vertices`), with
   `position`/`rotation` placing the points' frame as `addHull` does.
3. **Per-part `density` and `friction`** (default: the compound's; density default 1, friction 0.5 as `DEFAULTS`).
   Densities must be positive, a fixed compound's too (the sketch had `fixed?`; a centre of mass needs weights);
   this is stricter than `addBox`, which allows density 0.
4. **Tighter bounds than §3.** `size` is exact (support points of each child, inflated by radii), not the
   per-axis twice-largest-|extent| of child boxes; `radius` is the farthest point of any child, not child distance
   plus child radius. Both are still conservative for the broadphase's box test.
5. **Header layout** (§3 left it open): word 0 kind (`COMPOUND_KIND = 3`), 1 child count, 2 flags (0), 3 reserved.
   Child: vec4 position + shape code (an f32, as `angVel.w`: `SHAPE_BOX`, `SHAPE_SPHERE`, `SHAPE_CAPSULE`,
   `SHAPE_HULL + offset`); vec4 rotation; vec4 size + friction. A sphere child's size is its diameter on each
   axis and a capsule's its box `[2r, 2(h + r), 2r]`, as the body record. Hull offsets must be integers below
   `2^24 − 16 − SHAPE_HULL` (`COMPOUND_HULL_OFFSET_LIMIT`). Per-child group and mask are not packed (decision 8:
   later; 48 B a child).
6. **`massProperties` override** replaces mass and moments only and is validated like `addBox`'s; the principal
   axes remain the composed ones (the override is "about the composed principal axes").
7. **Principal frame canonicalisation** (not in the design): products of inertia under 1e-12 of the largest
   diagonal are zeroed before diagonalising, so round-off in a symmetric compound does not turn a repeated moment
   into a 45° frame; each axis is signed to a positive dominant component, the third axis is the cross product,
   `w ≥ 0`. The existing `eigenSymmetric` and `principalInertia` are reused unchanged.
8. **Refusals in `addCompound`** (checked before the not-yet error, so they remain true after WC-10): sensor
   compounds (§4.4), SDF collisions, collision backends and custom shaders (as `addCapsule`), and capsule parts with
   hull parts where hulls are native. I read the last as: a compound with both a capsule and a hull part, a capsule
   part while a hull body is live or reserved, a hull part while a capsule body is live; on an eight-buffer device
   hulls are boxes and all are allowed. The not-yet check does **not** consult the World's capacity (`maxBodies`).
9. **Not done here:** nested compounds are refused (as designed); the hull parts' records are not allocated (the
   geometry buffer is WC-1): `packCompoundRecord` takes the hull header offsets from the caller.

**Measured** (bounds were stated in the test file's header before the first run; all within):

| Check | Bound | Measured |
|---|---|---|
| Single rotated box = the box's own mass, centre, tensor | 1e-12 relative | tensor 0 (same arithmetic path), principal moments 4.2e-16 |
| L (two boxes) mass, centre, Izz, Ixy by hand | 1e-12 | within 1e-12 (Izz 0 relative) |
| Dumbbell (two spheres, a capsule) Ixx, Iyy by hand | 1e-12 | within 1e-12 |
| Voxel integration (midpoint, 100 cells per axis over each part's box), named cases and 50 random compounds together: mass | 1% | worst 8.7e-4 |
| … centre of mass, as a share of the bounding diagonal | 1% | worst 9.4e-5 |
| … tensor entries, as a share of the largest diagonal | 2% | worst 1.7e-3 |
| Principal frame: recomposed `R diag(m) Rᵀ` against the tensor, 50 compounds and 300 random tensors with repeated moments and 4e-16 noise | 1e-12 | 1.5e-15 |
| `|det R − 1|`, `|q| − 1` | 1e-12 | 8.9e-16 |
| Same input, two runs | identical bits | identical (JSON of the whole result) |
| Parts in reverse order | frame and moments within 1e-12 | within 1e-12 |
| Symmetric table, cube: frame | identity exactly | `[0, 0, 0, 1]` |

Disclosure: the first version of the voxel integrator used one shared cell (diagonal / 80) and failed on a thin
capsule (mass 1.6% off) and a sliver hull (tensor 9% off): the integrator, not the composition, was under-resolved
(each part's own box at 100 cells per axis gives the figures above). The bounds were not changed. The "exact"
rows compare the formulas with themselves in part (same parallel-axis arithmetic written twice); the voxel rows
are the independent check. Compose time: about 7 µs for a two-part compound (1,000 in 7 ms, M4 Max, one run).

**Existing assertions edited:** none. `capabilities.compounds` is still `false`, so `tests/capabilities.test.ts` is
unchanged; the main entry gained type exports only.

**What WC-10 needs from this.** (a) Pin each hull part's `HullShape` in the geometry buffer first (WC-1's allocator),
then `packCompoundRecord(composed, (child) => offsetOf(child.hull))`, and write the record at the compound's own
header offset. (b) Create the body at `placeCompound(composed, position, rotation)` with `size = composed.size`,
`moment.w = composed.radius`, mass and moments from `composed` (or `massProperties`), shape code
`SHAPE_GEOMETRY − offset`. (c) `subshape` in events and queries is `ComposedChild.index`, the order the parts were
given. (d) Per-child friction is in the record (`friction_pair = sqrt(μ_a μ_b)` per child pair is WC-10's rule to
state). (e) Remove the not-yet throw and turn `capabilities.compounds` into a `boolean`, with the migration line the
design calls for; `tests/capabilities.test.ts`'s `compounds === false` assertions then change on purpose.
(f) Key repacking and the narrowphase are untouched by this step.

**Unverified.** Nothing here runs on a GPU or on the M1 or GTX 1080. The fake-device test shows the refusal changes
no recorded buffer, write, module or dispatch; it does not show the pinned fingerprints of other tests (those are
the unedited existing tests in `pnpm check`).

### 2026-12-03, STE-3343: WC-3 (GPU BVH traversal)

Source: `main` at `9c8c62b` (WC-1, WC-2, WC-9), branch `ste-3343-mesh-traversal`. Code:
[`wgsl-mesh.ts`](../src/avbd3d/gpu/wgsl-mesh.ts) (the walk and the test-only dump module), `packMeshRecord` in
[`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts); tests in
[`tests-gpu/mesh-traversal.gpu.test.ts`](../tests-gpu/mesh-traversal.gpu.test.ts),
[`tests/mesh-record.test.ts`](../tests/mesh-record.test.ts) and the fingerprint pin
[`tests/mesh-variant.test.ts`](../tests/mesh-variant.test.ts); generated meshes in
[`tests/helpers/meshes.ts`](../tests/helpers/meshes.ts). No module, layout, buffer, dispatch or pinned hash of the
library changed: the walk is included in no default shader, and five fake-device fingerprints taken on `9c8c62b`
before the first source change (rigid 8 and 9 storage buffers, fixed storage, particles, capsules with particles)
are asserted unchanged.

- **The record is packed by `packMeshRecord`** (§1.1 named the parts, not the order): header, nodes, triangles,
  vertices, each offset relative to the header, the cook's arrays copied byte for byte. WC-4 writes it with
  `writeGeometry`.
- **The walk is an iterator, not a callback** (WGSL has no function pointers): `meshBoxWalk(header, lo, hi)` then
  `meshNextInBox(&walk)` until `MESH_DONE`, so the geometry contacts kernel (WC-4) tests each candidate with its
  own narrowphase and can stop at its per-pair cap. The buffer's WGSL name is a parameter (`geometry` in new
  modules, `hulls` where an existing layout already binds the buffer, e.g. raycast).
- **Candidates are triangles whose own box touches the query box** (closed boxes), the same criterion as WC-2's
  `meshBoxCandidates`, so the GPU set equals a brute-force scan exactly: node bounds are outward-rounded f32 that
  contain their triangles, and every comparison is between f32 values on both sides.
- **Stack: right children only.** The left child is visited at once, so a tree of depth d holds at most d entries;
  32 entries cover the cook's 32-level limit exactly (the design's "push both children" would need 33). A deeper
  (hand-made) tree loses the subtrees whose push did not fit and sets `MESH_WALK_STACK`; a node index past the
  record, a leaf past the triangles, a vertex index past the vertices, or more visits than nodes (a cycle) set
  `MESH_WALK_BAD` and stop. The walk also counts nodes visited and its deepest stack, for the tests.
- **Subnormal coordinates.** WGSL may flush f32 subnormals to zero; a query box coordinate below 2⁻¹²⁶ in magnitude
  can therefore differ from the CPU by touching a face at 0. The test makes such coordinates zero (as the GPU reads
  them); real queries are padded by the contact margin and never sit there.

**Measured** (bounds stated in the test's header before the first run; M4 Max, Dawn/Metal, other sessions' GPU jobs
running, load average 4 to 16):

| Case 1 mesh | Triangles | Depth | Queries | Equal to brute force | Deepest stack | Walk flags |
|---|---|---|---|---|---|---|
| flat grid 2 × 32 × 32 | 2,048 | 9 | 4,000 | all | 9 | none |
| flat grid, alternating diagonals, 2 × 100 × 100 | 20,000 | 13 | 4,000 | all | 13 | none |
| closed room (12 × 24² inward quads) | 6,912 | 11 | 4,000 | all | 11 | none |
| rough sphere 40 × 64 | 4,992 | 11 | 4,000 | all | 11 | none |
| bumpy terrain | 2,048 | 9 | 10,000 | all | 9 | none |
| bumpy terrain | 199,712 | 16 | 10,000 | all | 15 | none |

Queries mix boxes from 1e-4 to 2-30% of the diagonal, points, flat boxes, boxes whose faces are vertex coordinates
(exact touching) and boxes outside; 7.8M candidates on the 200k terrain alone. Overflow: a 40-level chain sets
`MESH_WALK_STACK` and loses exactly the 8 leaves whose push was refused; a 32-level chain loses none. **Cost per
query**, `meshCount` over body-sized boxes (0.5 to 1 m on the 400 m, 200k-triangle terrain, 1.3 candidates and 39
nodes visited a query), median of 7 batches of 10 dispatches, empty dispatch subtracted, three runs: 10,000
queries 0.115 to 0.169 ms a dispatch (10 to 15 ns a query, dominated by the dispatch floor), 100,000 queries 0.416
to 0.437 ms (3.7 to 4.2 ns a query). Nothing here is measured on the M1 or the GTX 1080.

### 2026-12-03, STE-3343: WC-4 (geometry contacts, `addStaticMesh`, raycast variant)

Source: branch `ste-3343-mesh-contacts`, stacked on `ste-3343-mesh-traversal` at `89535da` (WC-3). Code:
[`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts) (`geometryPairArgs`, `stagedArgs`, `geometryContacts`,
`emitStaged`), the routing variant of [`makeBroadphaseWGSL`](../src/avbd3d/gpu/wgsl-collision.ts) (`geometry`),
`useGeometry` and the encode in [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts), the staging and args
buffers in [`solver-storage.ts`](../src/avbd3d/gpu/solver-storage.ts), the geometry body mark in
[`shapes.ts`](../src/avbd3d/shapes.ts) (`geometryBody`, `geometryOf`) and its upload, `hasGeometry`,
`prepareGeometry`, the counters and `adapt` in [`solver.ts`](../src/avbd3d/gpu/solver.ts),
`makeMeshRayWGSL` in [`wgsl-mesh.ts`](../src/avbd3d/gpu/wgsl-mesh.ts) and the `geometry` raycast variant in
[`raycast.ts`](../src/avbd3d/gpu/raycast.ts), `World.addStaticMesh` in [`world.ts`](../src/lib/world.ts) with
[`static-mesh.ts`](../src/lib/static-mesh.ts), `capabilities.staticMeshes`. Tests:
[`tests/mesh-variant.test.ts`](../tests/mesh-variant.test.ts) (case 11 and the refusals, fake device) and
[`tests-gpu/static-mesh.gpu.test.ts`](../tests-gpu/static-mesh.gpu.test.ts) (cases 2-6). Measured values:
FINDINGS "Static meshes".

**Unchanged without a mesh.** The five fake-device fingerprints pinned from `9c8c62b` before WC-3's first source
change still hold, and every existing fingerprint and pinned-hash test passes unedited. The variants are compiled
by the first geometry body (sticky, as capsules'); the contacts module is never recompiled for them.

**Binding budgets (storage buffers; uniforms not counted):**

| Layout | Bindings | Storage | Limit |
|---|---|---|---|
| broadphase (routing variant: same layout) | params, bodies, grid, pairs, counters, statics, joints, filters | 7 | 8 |
| contacts (unchanged; `emitStaged` binds staging at 2, where the pairs are) | params, bodies, pairs/staging, contacts ×2, manifolds ×2, table, counters (+ hulls) | 8 (9) | 8 (9) |
| geometry contacts (new) | params, bodies, pairs, geometry, staging, counters | 5 | 8 |
| geometry args (new) | params, counters, geometry args | 2 | 8 |
| raycast (geometry variant: same layout) | as before | 6 | 8 |

Solve and topology layouts are untouched (8).

**Where this departs from §4.3 or the plan, and why:**

- **Pair routing.** Geometry pairs are written from the top of the existing pair buffer down
  (`pairCapacity - 1 - k`, counted in `C_GEOMETRY_PAIRS = 14`) instead of a second pair list, and a one-thread
  `geometryPairArgs` (its own small module) clamps `C_PAIRS` below them, setting the pairs overflow bit where the
  regions met. The args module and its layout are untouched (no `argsGeometry` entry in it). Where the regions meet,
  `C_PAIRS` is clamped and so under-reports demand; `adapt` still grows the pair buffer by at least 1.25× per
  readback (the overflow bit), and adds the geometry pairs to the pair demand.
- **Buffers outside the descriptor.** The staging buffer (`STAGED_VEC4S` = 18 vec4, 288 B a manifold; 1,024 at
  first, grown by `adapt` at 80% or on `OVERFLOW_GEOMETRY`, as contact storage) and a 32 B indirect-args buffer are
  made by `allocateStaging` on the first mesh, not descriptor rows: `buffers()`, `BUFFER_DESCRIPTOR_VERSION` and
  the descriptor tests are unchanged. A row can be added when fixed storage plans them.
- **Truncation is reported, not an overflow.** A pair that meets more than `GEOMETRY_TRIANGLE_CAP` (64) triangles,
  a fifth normal merged into its nearest slot, or a walk flag sets bits 24-26 of `C_STAGED`
  (`GpuCounters3D.geometryTruncated`), not `C_OVERFLOW`: the default holding guard would freeze a World with one
  busy pair for good. A full staging buffer is an overflow (`OVERFLOW_GEOMETRY = 8`), held and grown like full
  contact storage.
- **One point a slot for spheres and particles.** Up to `GEOMETRY_SLOTS` (4) manifolds a pair, a new one per
  normal more than 5° from every slot's; within a slot the deepest contact stands for it (a sphere touches a plane
  once). Keys: `(triangle << 5) | feature | SDF_ROLLING_BIT` (feature 1 face, 2-4 edges, 5-7 vertices), so the
  anchors are never pinned (the sphere rolls) and the warm start follows the key, then a lone contact to a lone
  contact (a ball rolling onto the next triangle), then the nearest anchor with `matchNearest`. `emitStaged` finds
  last step's manifold of the pair whose normal is nearest (within 5°) by walking the pair's probe chain.
- **No filters binding** in `geometryContacts` (5 storage, not 6): the broadphase filtered the pair already. No
  still-pair reuse (WC-6).
- **Thickness** is min(r, 10 cm) for spheres and particles (their smallest half extent is r). A speculative
  particle (`particleContactDistance`) is detected with its radius grown by the distance, staged with the
  speculative flag, and its gap stored over 1 - α as the narrowphase does.
- **Refusals added beyond §7.1:** fixed storage (the staging buffer is not in the fixed plan;
  `capabilities.staticMeshes` is false there) and sensors (a World with sensors refuses meshes and a mesh refuses
  `setSensor`; native sensor activation already refuses a geometry body as an unsupported shape). Kinematic
  meshes: `moveTo` and `setFixed` throw (decision 7). Not done: the `materials` option, the 64-large-geometry-body
  limit, `World.cookMesh`.
- **Body pose.** A mesh body sits at its box centre, with its cook's `center` kept on `body.mesh`; `body.position`
  reports that centre, not the geometry's own origin (§7.1 asked for the origin): a Body has one pose today.
  `addStaticMesh` returns that `Body` (`shape: 'mesh'`, `body.cook` the report).
- **Other shapes:** boxes, hulls and capsules do not collide with meshes yet (WC-5, WC-6); `geometryContacts`
  returns for them, and the World warns once when both are present. Raycasts hit both sides of a triangle.
- **WGSL:** `active` is a reserved word in WGSL (a first draft used it as a variable name; Dawn rejects it).

**Bugs and surprises found.** A mesh pair with two manifolds (a ball in a V groove) reported two `begin`
contact events in one step (the contact-event kernel inserts per manifold); the World now drops a repeated begin
of the same pair and step on the CPU, only once it has had a mesh (the event kernel is unchanged; checked by
disabling the filter: two begins). In the 4,096-sphere pour (box walls as well as the mesh room), bottom-layer spheres
are pressed up to 5-7 cm past the floor's plane while the overflow guard holds steps for storage to grow, and
recover once it has (pre-existing, not mesh code; FINDINGS case 4). Two test expectations of mine were wrong
(the sheet's lowest point; a ball thrown through a one-sided floor's back lands on its front) and were corrected
with the reason in the test.

**Unverified.** The M1 and GTX 1080. Meshes with heightfields or compounds (WC-8, WC-10). Raycasts or contacts on a
mesh whose record was freed and reused in the same flush (the World frees the block on `remove` and the parking
write lands before the next step; not tested on a GPU).

### 2026-12-03, STE-3343: WC-5 (capsules against triangles) — done

Source: branch `ste-3343-capsule-mesh` on `main` at `4f90688`. Code: `CAPSULE_TRIANGLE_WGSL` (`capsuleTriangle`,
`prismClip`, `capsuleContacts`) and `makeGeometryContactsWGSL` in [`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts),
the variant's compilation in [`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) (`useGeometry`,
`useCapsuleNarrowphase`), `CLOSEST_SEGMENT_PARAMS_WGSL` split out of [`wgsl-capsule.ts`](../src/avbd3d/gpu/wgsl-capsule.ts)
(the capsule module's text unchanged), the World's pass-through warning (boxes and hulls only). Tests:
[`tests-gpu/capsule-mesh.gpu.test.ts`](../tests-gpu/capsule-mesh.gpu.test.ts) (cases 2, 3, 5 for capsules and a
4,096-capsule pour) and [`tests/mesh-variant.test.ts`](../tests/mesh-variant.test.ts) (case 11). Measured values:
FINDINGS "Capsules against static meshes".

**Unchanged without capsules.** A mesh World without capsules compiles WC-4's four geometry modules byte for byte
(SHA-256 of `geometryContacts`, `emitStaged`, the args kernels and both routing broadphases pinned from `6eafcf6`);
the five no-mesh fingerprints and every pinned hash pass unedited. A mesh and a capsule, in either order, add only
the capsule variant of `geometryContacts` (with a capsule already present, it takes the plain one's place in the
first mesh's four modules); no layout or binding is added (geometry contacts stays at 5 storage buffers).

**The rule as built** (§1.3's capsule row, made precise):

- **One-sided by the centre**, thickness min(r, 10 cm), as spheres; `doubleSided` flips by the centre's side.
- **The point of least distance** of the segment to the triangle (where the segment crosses the face, an end, or
  the closest points to an edge, `closestSegmentParams`) and its region from `closestOnTriangle`.
- **Face** (the region is the face, an inactive edge or vertex, or an active one that the part of the segment over
  the triangle ties with: `GEOMETRY_FACE_TIE`, 1e-3 r, the role of capsule-box's `CAPSULE_FACE_TIE`): the face
  normal; the segment clipped to the triangle's three side planes and each clipped end within reach (depth along
  the normal) a contact; past an inactive edge or vertex the point of least distance too (its depth along the face
  normal); of three, the two farthest apart along the segment. There is no parallel threshold for the face: the
  clipped ends bound a linear separation, as capsule-box's face clip.
- **Active edge:** the normal from the edge's closest point; two points (each end of their common extent) when the
  segment is parallel to the edge (`CAPSULE_PARALLEL`, `|cos| > 0.99`), else one. **Active vertex:** one point.
- **Slots:** as spheres (4 a pair, a new one past 5°), each keeping the normal of its deepest point and two points,
  those with the least and greatest segment parameter; the two points are staged differing along the slot normal
  only. One or two points a manifold, so `STAGED_POINTS` (8) is far from used.
- **Keys:** `(triangle << 5) | feature | SDF_ROLLING_BIT`, the second end of a two-point contact adding
  `GEOMETRY_SECOND_END` (8); features stay in bits 0-4.

**Where this departs from §1.3-§1.5, and why:**

- **The parallel test is for edges only.** §1.3 asked for two face contacts "when the segment lies nearly in the
  face's plane" with capsule-box's threshold. Clipping to the triangle's prism always and keeping the clipped ends
  within reach gives that, and one contact when the segment is steep (the far end is out of reach), with no
  threshold to flip; capsule-box's face path does the same.
- **The deepest feature is the nearest, not the deepest of several.** The region comes from the point of least
  distance (as capsule-box); "the deepest feature wins" is the slot's normal rule.
- **Past an inactive edge the nearest point stands with the clipped ends.** A first version used it only when no
  part of the segment was over the triangle: an f32 clip that found a sliver the f64 oracle did not moved that
  triangle's contact by 0.2 m. Keeping it (with the face normal, as a sphere's inactive-edge contact) makes the
  depth continuous where the part over the triangle appears or vanishes.
- **Two points a slot, not "the deepest, then the farthest".** A capsule's contacts with one normal lie along its
  segment, and separation along a flat face is linear there, so the extremes include the deepest; with depth
  ties, "deepest first" could pick a seam point in the middle and drop an end.
- **Warm start unchanged.** `emitStaged` is WC-4's: key, then lone to lone, then nearest anchor (`matchNearest`, on
  by default). A capsule sliding or rolling across seams changes keys; measured, it keeps the box floor's
  height and speed (FINDINGS), so no capsule variant of `emitStaged` was made.

**Bugs and surprises found.** (1) The first oracle comparison failed on buried capsules in creases: a slot whose
deepest points tie within 1e-4 m takes either normal in f32, and a slot that merged a fifth normal holds whatever
the order gave it (the GPU walk's order is the triangle order, checked); the comparison now counts these and
compares the rest (FINDINGS). (2) A capsule rolls down a 10° box ramp a third as far as the closed form with the
default inertia (0.738 m against 2.30 in 2 s; the transverse moment, as API.md "Capsules" says) and within 1% with
`bodyFrameInertia`; the mesh ramp test uses the option, and mesh and box ramps agree either way. (3) One of my test
poses (a rotation about y) left a "lying" capsule standing; corrected.

**Unverified.** The M1 and GTX 1080. Capsules under `bodyFrameInertia` on a mesh beyond the ramp case. A
capsule whose box meets more than 64 triangles (long capsules on fine meshes) is truncated and reported, not
measured for its effect; the walk queries the segment's axis-aligned box, which for a diagonal capsule covers
far more triangles than it can touch.

### 2026-12-03, STE-3343: WC-7 (mesh query kernels, `StaticQueryScene` adopting a cook)

Source: `main` at `9c8c62b` (WC-1, WC-2). Code: [`src/queries/snapshot/mesh.ts`](../src/queries/snapshot/mesh.ts) (the
kernel), [`src/queries/cooked-geometry.ts`](../src/queries/cooked-geometry.ts) and `addCookedMesh` in
[`src/queries/scene.ts`](../src/queries/scene.ts); tests `tests/mesh-queries.test.ts`,
`tests/mesh-queries-mixed.test.ts`, `tests/cooked-scene.test.ts`; times in
[`mesh-queries-2026-12-03.json`](measurements/mesh-queries-2026-12-03.json) from
[`scripts/mesh-queries-measure.ts`](../scripts/mesh-queries-measure.ts). CPU only: no shader, solver or buffer
change, the cook's output layout is as WC-2 left it, and `world.addStaticMesh` does not exist yet (the other
worker's step). Docs/API.md has the dated map and the contract.

- **How a mesh sits in a snapshot.** A body of `shape: 'mesh'` with `mesh: CookedMesh` on its handle is one body
  (one box in the body BVH, one `ShapeKernel`) whose kernel is *concave*: it has no support function, it walks
  the cook's BVH itself and runs GJK per candidate triangle (a three-point support set) in the mesh's frame,
  with the query shape turned into it. The snapshot calls the kernel's `concave.overlap / sweep / closest`
  instead of its convex GJK path, and rays go to `rayMesh`. The module split `query-shape.ts` out of `support.ts`
  (same exports, `support.ts` re-exports them) only to break an import cycle (kernels → mesh → query shape →
  kernels).
- **The pose is the cook's centre.** The cook stores vertices relative to the box centre, so the body's pose is
  `cookedMeshPose(mesh, position, rotation)` = `[position + R·center, rotation]` (rotation normalised). A caller
  that passes the *input-frame* pose places the geometry where the input says; the body's own origin is the centre.
- **One-sided (design §1.3) and how each query treats a back face.** Triangles are one-sided unless the cook
  marked them `TRI_DOUBLE_SIDED` (the cook's `doubleSided` option). *Ray:* a hit needs `dir·n < 0` (parallel
  threshold `1e-14·|n|`, barycentric slack `1e-9`); a back face is passed through, and a ray that starts behind a
  face and runs away from it does not hit it. There is no "inside" hit for a mesh (the ray reports the next front
  face, or nothing). *Sweep:* a triangle with `dir·n̂ > 1e-9` (the shape moving along its normal, i.e. leaving or
  crossing it from behind) is culled; reaching a front face, or sliding along one, hits; a swept shape that starts
  touching a front face reports `started`. A double-sided triangle is never culled. *Overlap* and *closest point*
  are side-independent (a body sitting in the back of a face overlaps it; the closest point is the nearest on any
  triangle). *Normals:* the face normal (flipped toward the ray or the query for a double-sided triangle), except a
  sweep whose swept core crosses the triangle plane, which reports `-direction` exactly.
- **Results.** `subshape` is the **input triangle index** (`sourceTriangle[slot]`), set on a hit, an overlap, a
  sweep and a closest point; it is *absent* (not `null`) for the other shapes, as `SnapshotBodyRef.subshape?` is
  optional. Overlap's `subshape` is the first touching triangle the walk found, not the lowest or nearest. A
  mesh is listed once in `raycastAll` / overlaps however many triangles it touches (nearest hit of that mesh).
  `closestPoint` of a mesh has no `inside` (it is `false`).
- **Cook bounds, not f64 bounds.** The design's "triangle bounds f64" was not built: the walk uses the cook's f32
  node boxes (rounded outward, WC-2), which are conservative, and the per-triangle tests run in f64 on the f32
  vertices as stored. Only conservative bounds matter to correctness; nothing was measured that this costs.
- **`StaticQueryScene` adoption.** `scene.addCookedMesh(cook, { position, rotation, group, collidesWith })`
  places the cook's vertices with the same f64 operations as `addMesh` (`p = local + center`, rotate, translate)
  and answers through a `Geometry` that walks the cook's tree in the cook's frame with the same slab test and
  inflation as `TriangleBvh.visit`; the exact triangle tests are the scene's own. It rejects a `side` option
  (the scene's surfaces stay double-sided, as for `addMesh`: a cook's one-sided flags govern the snapshot, not the
  scene) and reports `discardedTriangles = inputTriangles − triangles` (the cook drops
  degenerate and duplicate triangles; `addMesh` keeps degenerates and tolerates them). `addMesh` is unchanged
  (`OwnedGeometry` wraps the same `TriangleBvh` and arrays).
- **What "identical" means** (`tests/cooked-scene.test.ts`): for the same input triangles, with coordinates that are
  multiples of 1/64 and `weld: 0`, so the cook's f32 relative vertices are exact and the world vertices equal the
  own build's bit for bit, `deepStrictEqual` of every result field of `raycast`, `overlapSphere`, `overlapCapsule`,
  `sweepSphere`, `sweepCapsule` between a scene that built the triangles and one that adopted the cook, including
  `triangle` (the input index) and the order of overlap hits. **Ties** (a ray through a shared vertex or edge, a
  coplanar grid, `maxResults` cut-offs) go to the lower input triangle in both, because the scene already orders
  by `(mesh, triangle)`. For general input (not dyadic) the vertices differ by the f32 rounding of the cook (about
  6e-8 relative to the box), so results agree to that, not bit for bit.
- **Bounds** (stated in the test headers before the first run, in line with the box, sphere and capsule kernels)
  **and measured** (M4 Max; five meshes: flat grid, bumpy terrain, closed room, rough sphere, rough sphere
  double-sided; three poses: none, translated, turned and 480 m away):

| Check | Bound | Measured |
|---|---|---|
| Ray distance, where the reference window is a point | 1e-9 | worst 6.9e-12 (4,297 rays compared, 203 near-parallel at 480 m skipped as undecidable; 750 each through vertices, along edges, in a face plane, from inside) |
| Ray: no miss outside the strict window, no hit outside the loose one, normal and point | exact / 1e-8 on the triangle | none violated; 6,912 rays through every vertex and edge midpoint: no seam leak |
| Overlap sets, sphere / box / capsule (4,500 each), from either side | exact outside a 1e-7 touching band | exact; 0 unsure |
| Sweep time of impact, sphere and capsule (1,500 each; 1,248 started in contact) | 1e-6 | worst 3.2e-9; excess over the reference window 0 |
| Closest point: distance, point | 1e-9, 1e-8 | worst 4.7e-14, 6.3e-13 (4,500 queries) |
| Mixed snapshot (box, sphere, capsule, hull, mesh): nearest ray, overlap sets, first sweep, closest | 1e-8 (hulls 5e-7), exact, 1e-6, 1e-8 | all within; 0 ambiguous rays, 0 unsure overlaps |
| Scene adopting a cook against its own build | identical, bit for bit | identical (1,800 queries of each kind, 17,169 hits) |

- **Cost** (single thread, mean µs over 3,000 seeded queries, best of three passes; terrain grid, M4 Max, **the
  machine was busy** — load average 4.8 / 15.6 / 18.4 before and 5.3 / 15.2 / 18.2 after, other jobs including
  a `pnpm check`; read them as upper bounds, ratios more than absolutes):

| Triangles | Own build (`addMesh`) | Cook + adopt (`cookTriangleMesh` + `addCookedMesh`) | Heap per triangle, own / cooked |
|---|---|---|---|
| 20,000 | 58 ms | 40 + 2 = 42 ms | 159 B / not measurable (GC noise) |
| 199,712 | 591 ms | 97 + 11 = 108 ms | 154 B / 56 B |
| 999,698 | 3,275 ms | 570 + 39 = 609 ms | 150 B / 56 B |

| Query, µs (own / cooked scene; snapshot kernel) | 20k | 200k | 1M |
|---|---|---|---|
| downward ray | 5.5 / 2.9; 1.0 | 7.7 / 3.6; 1.7 | 9.4 / 3.8; 1.2 |
| 0.5 m sphere overlap | 17 / 10.3; 0.8 | 20.8 / 11.8; 1.1 | 23.1 / 11.9; 0.9 |
| 0.3 m sphere sweep of 4 m | 26 / 15.8; 2.3 | 31 / 18.1; 2.8 | 36 / 18.6; 3.1 |

  The snapshot kernel also: box overlap 0.9, capsule overlap 0.8, capsule sweep 5.2, closest point 1.7 µs at 1M.
  Not profiled: why the scene's own path is slower than the cooked one (guess: leaves of 8 against the cook's 4,
  and a triangle allocated per candidate) or the snapshot's lead over the scene (the scene computes more per hit).
- **Departures from the design.** (1) `subshape` is absent, not `null`, and is the input triangle index, not the cook's slot.
  (2) Cook bounds (f32, outward) rather than f64 bounds. (3) Overlap's `subshape` is the first touching
  triangle. (4) `closestPoint` has no `inside` for a mesh. (5) The scene takes `addCookedMesh` (a new method),
  not an option on `addMesh`, because the cook is a different input type. (6) `cookTriangleMesh` and the cook
  types are now exported from `three-avbd/queries` (they were internal after WC-2). (7) `query-shape.ts` split out.
- **What `addStaticMesh` must call.** Cook once (`cookTriangleMesh`), keep the `CookedMesh` on the body handle
  (`shape: 'mesh'`, `mesh: cook`, `size` = the cook's box size for the body BVH, `group`/`collidesWith` as
  other bodies) and give the snapshot the body's pose as `cookedMeshPose(cook, position, rotation)`. The
  kernel needs nothing else. It must not pass a mesh to `QuerySnapshot` through any convex path (the mesh kernel's
  `support` throws on purpose). A body mesh handle registered with the scene instead calls `addCookedMesh`.
- **Existing assertions edited:** none. `TriangleBvh`, `StaticQueryScene` and snapshot tests pass unedited.
- **Unverified.** Nothing runs on a GPU, the M1 or the GTX 1080 here; the sweep oracle skips triangles whose
  distance to the swept core exceeds 1e-6 of the travel at the start, which assumes the convex-in-time search
  finds the first touch of each triangle (checked by a mutation of the kernel, not by a second oracle); the 20k
  heap row is noise; timings are from a loaded machine.

### 2026-12-03, STE-3343: WC-8 (heightfields: spheres and particles)

Source: branch `ste-3343-heightfield` from `main` at `6eafcf6` (WC-4), merged with `main` at `4726509` (WC-5 and
sleeping). Code: the grid, quantisation, on-the-fly
active edges and the snapshot's mesh in [`src/queries/heightfield.ts`](../src/queries/heightfield.ts); the record in
[`geometry-buffer.ts`](../src/avbd3d/gpu/geometry-buffer.ts) (`packHeightfieldRecord`, `HEIGHTFIELD_HEADER`); the
cell walk and the cell DDA ray in [`wgsl-heightfield.ts`](../src/avbd3d/gpu/wgsl-heightfield.ts); the
`heightfields` variants of `makeMeshWalkWGSL` ([`wgsl-mesh.ts`](../src/avbd3d/gpu/wgsl-mesh.ts)),
`makeGeometryContactsWGSL` ([`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts)) and `makeRaycastWGSL`
([`raycast.ts`](../src/avbd3d/gpu/raycast.ts)); `useGeometry(heightfields)` in
[`collision-stage.ts`](../src/avbd3d/gpu/collision-stage.ts) and `prepareHeightfields` in
[`solver.ts`](../src/avbd3d/gpu/solver.ts); `World.addHeightfield` in [`world.ts`](../src/lib/world.ts) with
[`heightfield.ts`](../src/lib/heightfield.ts); `capabilities.heightfields`; the snapshot's `heightfield` kernel in
[`kernels.ts`](../src/queries/snapshot/kernels.ts). Tests: [`tests/heightfield.test.ts`](../tests/heightfield.test.ts)
(the record, edges against `cookTriangleMesh`, case 11 and the compile order, refusals, warnings; fake device) and
[`tests-gpu/heightfield.gpu.test.ts`](../tests-gpu/heightfield.gpu.test.ts) (cases 2 for spheres, 5, 8, 10, scale,
a sheet, rays). Measured values: FINDINGS "Heightfields".

**Unchanged without a heightfield.** The heightfield code is a variant of three modules (the mesh walk inside
`geometryContacts`, `geometryContacts` and the geometry raycast), compiled only when a World adds a heightfield;
the defaults' text (the mesh walk, both `geometryContacts` of WC-5, the four geometry raycasts) is byte-identical
to `main` at `4726509`. A World with a static mesh and no heightfield logs the same fake-device fingerprint (two
configurations, pinned from a checkout of `4726509` in `tests/heightfield.test.ts`). With capsules,
`geometryContacts` is `makeGeometryContactsWGSL(true, true)`, in either order; capsules still return for a
heightfield record. The first
heightfield in a World that already has a mesh recompiles `geometryContacts` alone, on its existing layout; as the
first geometry it compiles the same four modules a mesh does, with the variant in place of `geometryContacts`.
No layout, binding, buffer or descriptor row is added: `geometryContacts` keeps 5 storage buffers and the raycast 6;
solve and topology stay at 8.

**Where this departs from §2 and §7.2, or settles what they left open, and why:**

- **Grid.** Row i runs along z, column j along x, centred on the heightfield's own origin; local up is +y. Fixed
  diagonal from (i, j) to (i + 1, j + 1): triangle 2c is (v00, v11, v01), 2c + 1 is (v00, v10, v11), c = i(columns
  - 1) + j. There is no diagonal flag (§2 proposed one; nothing needs the other diagonal yet). Triangle ids are the
  contact keys' triangle and the snapshot's `subshape`.
- **Record.** A 4-vec4 header (kind 2, rows, columns, heights and holes offsets, height offset and scale as f32,
  flags, box min and max, cell size), then u16 heights two to a word (the even sample in the low half) or f32
  heights, then the hole bitset if any hole. Flag bit 1 is f32; bit 0 (double-sided) is never set.
- **Heights.** u16 by default: the quantum is the range over 65,535 (a flat field has every sample at 0). Without `precision`, a range above 65.535 m (a quantum coarser than 1 mm) is stored as f32 with one
  warning; `precision: 'u16'` keeps u16 anyway. Every CPU path (the edges, the snapshot's mesh, the tests'
  oracles) uses the f32 heights the GPU decodes, so they agree to round-off.
- **Placement.** `position` is where the heightfield's own origin goes (its grid centre at height 0); the body
  sits at its box centre, as a mesh body does, with the offset kept as `body.heightfield.center`.
- **Active edges** on the fly, with the cook's rule and its fixed 5° (no option): a boundary or hole-side edge is
  active, an interior edge active when its convex crease is sharper than 5°; a vertex is active when one of its
  six edges is. Checked equal to `cookTriangleMesh` (weld 0) of the same triangles, edge by edge.
- **Cell cap.** At most 256 cells a pair (`HEIGHTFIELD_CELL_CAP`); a larger box reports the walk flag
  (`geometryTruncated` bit 2, `STAGED_WALK`), as a mesh walk does, not the "bit 3" §2 named. The cell range is
  widened by 1 mm (`HEIGHTFIELD_CELL_SLACK`) so a sphere on a seam tests both cells.
- **Rays.** GPU rays walk the cells under the ray (a 2D DDA inside the box slab) and hit both sides, as GPU mesh
  rays do. Snapshot queries (rays, overlaps, sweeps, closest points) use the mesh kernel over a query mesh built
  from the grid on the first snapshot that has the body (an unsorted BVH, leaves of 4, by halving the cell
  rectangle) instead of a cell walk of their own: one kernel to keep exact, at 120 B a cell of CPU heap (30 MiB
  for 513², built in 0.2 s; 1025²: 120 MiB, 0.76 s). They are one-sided, as the mesh kernel is.
- **Refusals** are the mesh's: fixed storage, sensors, SDF collisions, a collision backend, custom contact
  shaders; `moveTo`, `setFixed`, `setSensor(true)` and the dynamic options throw. Other dynamic shapes warn once
  (their own warning, `heightfield-shapes`) that they pass through.
- **Not done:** capsules, boxes and hulls against heightfields (WC-5 and WC-6 first, then their cell walk),
  heightfields in compounds (WC-10), CCD against heightfields (WC-13), the scene spec (WC-14), still-pair reuse,
  editing heights in place, tiling helpers.

**Bug found and fixed (pre-existing, WC-4).** `adapt` grew the staging buffer on a staging-only overflow
(`OVERFLOW_GEOMETRY`), then, finding no contact capacity to grow, marked storage as at the device's limit, which
switches the holding guard off: later steps that overflowed staging were solved with manifolds dropped. With 4,096
spheres landing on a 513² heightfield at once, 16 of 19 overflowing steps went unheld and about 1,400 spheres fell
through; the same surface as a static mesh lost as many. `adapt` now marks the limit only for an overflow it could
not grow for (a few lines in [`solver.ts`](../src/avbd3d/gpu/solver.ts)); now all 369 overflowing steps are held
and none is lost. No shader changed. A World without geometry never sets that bit.

**Surprises.** A contact at a shared edge or vertex is named by whichever triangle the walk met first (cell order
here, BVH order on a mesh), and a sphere touching more than four normals keeps a different four; both surfaces'
contacts are subsets of the oracle's. Particles of 3 cm draped from 0.3 m pass 5-8 cm into a steep hill's flanks on
the heightfield and on the same surface as a mesh alike (no CCD for particles); the test uses 5 cm particles.

**Unverified.** The M1 and GTX 1080. A heightfield's record freed and reused in one flush. Heightfields together
with capsule, box or hull contacts on meshes (other branches). Heights near the 1025 limit on the GPU (513² measured).

### 2026-12-04, STE-3343: WC-8 (heightfields: capsules) and a terrain page

Source: branch `ste-3343-heightfield-capsules` from `main` at `a53f888` (the first WC-8 slice, PR #180). Measured on
the M4 Max only: [FINDINGS](FINDINGS.md) "Heightfields: capsules".

- **Capsules collide with heightfields** through WC-5's capsule-triangle test unchanged: `capsuleContacts` accepts a
  heightfield record as well as a mesh record, and the walk API it already calls (`meshBoxWalk`, `meshNextInBox`,
  `meshTriangle`, `meshVertex`) dispatches to the cell walk in the heightfields variant. The cell walk's triangle
  flags use the cook's bits and a heightfield's flags word never has the double-sided bit, so nothing else was
  needed. Only the capsule and heightfield variant of `geometryContacts` changes
  (`makeGeometryContactsWGSL(true, true)`); the other three variants are byte-identical to `a53f888`'s (SHA-256
  pinned in `tests/heightfield.test.ts`). The "passes through" warning now names boxes and hulls only.
- **Acceptance**, mirroring WC-5 (`tests-gpu/heightfield-capsule.gpu.test.ts`): an f64 oracle of the WC-5 rules over
  the heightfield's triangles in the walk's order; agreement with the same triangles as a static mesh; five seam
  runs against a box floor; resting lying across seams, along a seam and standing, and rolling down a quantised 10°
  slope against a box ramp (`bodyFrameInertia`); 4,096 capsules on a 513² terrain against the same surface as a
  mesh. Two first-run bounds were restated with reasons recorded in the test and FINDINGS: a few edge- and
  corner-placed buried capsules in the oracle case (f32 ties, as in WC-5's first run), and the scale case's
  single deepest capsule (run-to-run variation) and slot-merge "truncation" (bit 1, by design).
- **Walk order matters only where WC-5 said it would.** Against the mesh the deepest contact differs on 5.1% of
  touching capsules in the oracle case: slots that merged a fifth normal keep different points in id order and BVH
  order, and f32 breaks face-or-edge ties differently with the mesh's corner order. In each of those the
  heightfield's deepest contact is the oracle's.
- **Terrain page** (`examples/terrain.ts`, scene `examples/terrain-scene.ts`, gallery entry): 500 to 64,000 spheres
  and capsules over a 513² heightfield generated in code, the ground drawn from the body's own grid. Checked
  headless (`tests-gpu/terrain.gpu.test.ts`, `tests/terrain.test.ts`); **not yet viewed in a browser**.
- **Not done:** boxes and hulls against heightfields (after WC-6), heightfields in compounds (WC-10), CCD against
  heightfields (WC-13), the scene spec and its bench rows (WC-14).

**Unverified.** The M1 and GTX 1080. The terrain page in a browser (drawing, frame time, controls). Capsules on
heightfields together with WC-6's box and hull contacts on meshes (another branch).

### 2026-12-04, STE-3343: boxes and hulls on smooth terrain (the WC-6 gap's fix)

Source: branch `ste-3343-poly-vertex-fallback` from `main` at `4235833`. Measured on the M4 Max only:
[FINDINGS](FINDINGS.md) "Boxes and hulls on smooth terrain".

- **A triangle's face with no point takes the shape's vertices** behind its plane and inside its side planes
  (`polyTriVertices`), after the edge-pair fallback and only when the triangle's face is the reference: the gap
  below, where two vertices as deep each lay under the other's triangle and the hull fell through.
- **Triangle-face points are keyed by identity** (`polyTriKey`): a shape vertex by its index (mod 15, features 1-15),
  a clipped point by (incident face, clip index) in the shape-face range (16-29, unused in this branch), unique per
  triangle by taking the next free value. §1.6's keys are not rolling, so `emitStaged` keeps a stuck contact's
  anchors by key; keyed by clip index, a key moved to another point when the incident face changed and kept the
  first point's anchors, so the new point, however deep, had no contact. That, not the missing point, left hulls
  resting 5-20 cm deep. The shape's-face branch keeps clip-index keys (not seen to matter in these cases).
- **Acceptance** (bounds stated before the test's seed ran): the scale case's lost hull alone rests on both surfaces;
  2,304 irregular hulls and octahedra on smooth terrain, as a heightfield and as a mesh: none lost, 99th percentile
  within 0.5 cm and deepest within 2 cm past the margin; WC-6's and WC-8's oracle, seam, resting, stacking and pour
  cases pass with unchanged bounds. No pin changed: none covers the box and hull variants' text.
- **Cost:** WC-6's room pour about 6% slower on a quiet GPU (5.08-5.17 → 5.43-5.51 ms GPU a step, collision 3.53-3.60
  → 4.04-4.08 ms); the pile also settles differently, so part of it may be the scene.
- **Not done:** identity keys for the shape's-face branch; a key wider than 5 bits (bits 26-28 are the sensor bit
  and SDF ids).

### 2026-12-04, STE-3343: the capsule walk's own box; where WC-6's pour time goes

Source: branch `ste-3343-capsule-query-volume` from `main` at `4235833`. Measured on the M4 Max only:
[FINDINGS](FINDINGS.md) "Heightfields: boxes and hulls" (its "Capsule query volume" and "WC-6's pour step time"
bullets).

- **The capsule walk filters by the capsule's own box** (lead-authorised): as WC-6's boxes and hulls do, a candidate
  of the walk's axis-aligned box that misses the capsule's box turned into the mesh's frame (`obbTouches`, padded by
  `obbPad`) is neither tested nor counted toward the 64-triangle cap, on meshes and heightfields alike. The capsule
  variant's pin and the static-mesh World log fingerprints in `tests/heightfield.test.ts` are re-recorded with dated
  comments keeping the old values (which the old capsule text reproduces), and WC-6's query-volume case now asserts
  the capsules' cap bit clear on 0.2 m cells (it asserted it set, pinning the defect). No other pin changed. Effect on
  8 diagonal 2 m capsules: no cap hit on 0.2 m cells (every step before); on 0.1 m cells the cap still trips (92
  touching triangles) but every capsule rests at its margin height, where before every one fell through.
- **Where WC-6's pour time goes (for a later performance pass).** The 4,096-body pour into the 10,800-triangle room
  costs about 2× the same pour against six box walls on a quiet GPU (5.12 against 2.55 ms a step), all of it in the
  collision phase (3.54 against 1.08 ms; solve 1.43 against 1.29). It is the hull narrowphase in `geometryContacts`:
  one thread per (body, mesh) pair walks up to 64 triangles, running the hull's SAT (its faces, then its edges
  against each triangle's edges) and clipping for each, and the kernel waits on its slowest threads. Splitting the
  room into six meshes cut the geometry pairs from 4,096 to 937 without reducing collision time, and with boxes only
  the gap is 2.42 against 1.95 ms. Candidates for that pass: a thread per (pair, triangle) or per triangle batch,
  a cheaper early-out before the edge axes, and per-kernel timestamps inside the collision phase (the profile splits
  by phase only) to confirm.

### 2026-12-04, STE-3343: WC-8 (heightfields: boxes and hulls)

Source: branch `ste-3343-heightfield-poly` from `main` at `2e6641e`. Measured on the M4 Max only:
[FINDINGS](FINDINGS.md) "Heightfields: boxes and hulls".

- **Boxes and hulls collide with heightfields** through WC-6's code unchanged, as capsules did through WC-5's:
  `polyContacts` accepts a heightfield record as well as a mesh record in the box and hull variants with
  heightfields (`makePolyTriangleWGSL(hulls, slots, heightfields)`), and its walk calls already dispatch to the cell
  walk there. `CollisionStage.polyShapes` now compiles those variants once the solver has a mesh **or** a heightfield,
  in either order. Every variant without heightfields, and every one without boxes or hulls, is byte-identical to
  `2e6641e`'s; the pins in `tests/heightfield.test.ts` and `tests/mesh-variant.test.ts` pass unedited. The World's
  `heightfield-shapes` warning is removed (no dynamic shape passes through a heightfield now).
- **Acceptance**, mirroring WC-6 (`tests-gpu/heightfield-box-hull.gpu.test.ts`; WC-6's f64 oracle moved unchanged to
  `tests-gpu/poly-oracle.ts`, with a filter for hole cells): the oracle over the heightfield's triangles in id order
  (3,000 boxes and hulls, two placements, 5% holes); seams (four sliding runs against one box; two tumbling runs
  against the same triangles as a static mesh); resting (a box and four hulls against a box floor, 10 s); a 10-box
  stack and a pyramid; 4,096 boxes and hulls dropped on a 513² terrain against the same surface as a mesh. Three
  first-run bounds were restated with reasons in the test and FINDINGS: the diagonal tumble (the heightfield's cells
  all split one way, so its triangulation differs from WC-6's floor; it matches its own triangles as a mesh exactly),
  and the scale case's hull set, loss criterion and tail depth (below).
- **A gap in WC-6's box and hull code, found here, not fixed.** On smooth terrain (every edge inactive) a hull
  can land with no contact at all: two of its vertices lie about equally deep (within 0.1 mm) under two neighbouring
  triangles, each triangle's deepest vertex along its normal is the one under the *other* triangle, so each clips
  the incident face of a vertex outside it, finds no point, and has no active edge to fall back on. The f64 oracle
  agrees (it is the rule, not f32), and a static mesh of the same triangles does the same: the same irregular hull
  falls through both surfaces in the scale case, and on both a few hulls (and the odd box) rest 5-20 cm deep. A
  room's flat walls never showed it (WC-6's pour). Candidate fix (a shader change to WC-6's variants, so a decision
  for the lead): when the triangle's face clip finds no point, take the shape's vertices behind the triangle's plane
  and inside its side planes as points (or choose the incident face among faces with a vertex in the prism).
- **Not done:** the capsule walk's own-box filter (held: it changes a second pinned fingerprint, see FINDINGS),
  heightfields in compounds (WC-10), CCD against heightfields (WC-13), the scene spec (WC-14).

**Unverified.** The M1 and GTX 1080. Boxes and hulls on the terrain page.
### 2026-12-04, STE-3343: WC-6 (boxes and hulls against triangles)

Source: branch `ste-3343-box-hull-mesh` from `main` at `9ec4ee3`, merged with `main` at `df95f4f`. Code: [`wgsl-geometry-poly.ts`](../src/avbd3d/gpu/wgsl-geometry-poly.ts)
(`GEOMETRY_OBB_WGSL`, `makePolyTriangleWGSL`: `polyTriangle`, the clips, slots and `polyContacts`;
`makePolyBranchWGSL`), its inclusion in [`wgsl-geometry.ts`](../src/avbd3d/gpu/wgsl-geometry.ts)
(`makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls)`), `CollisionStage.useGeometryShapes` and
`useGeometryMeshes`, the solver's `noteMeshShape` (from `pack`) and `prepareGeometry`, and the World's mesh
pass-through warning removed. Tests:
[`tests-gpu/box-hull-mesh.gpu.test.ts`](../tests-gpu/box-hull-mesh.gpu.test.ts) (cases 2, 3, 5, stacking, ramp,
the query volume, a heightfield World, a 4,096-body pour), [`tests/mesh-variant.test.ts`](../tests/mesh-variant.test.ts)
and one case in [`tests/heightfield.test.ts`](../tests/heightfield.test.ts). Measured
values: FINDINGS "Boxes and hulls against static meshes".

**Variants.** A dynamic box (or sail) and a native hull each add their part to `geometryContacts` once a static mesh
exists (a heightfield is not one: `prepareGeometry` marks it), in either order; boxes only, hulls only or both, with or without capsules (six variants, all compiled on Dawn/Metal) and heightfields
(boxes and hulls with the heightfield variant compiled and stepped in the heightfield World case).
Only that pipeline is rebuilt, on the same 5-buffer layout; `emitStaged`, the args kernels and the routing broadphases
are unchanged, and every variant without boxes or hulls is `main`'s text byte for byte (WC-4's and WC-8's pins pass
unedited). Boxes and hulls do not collide with heightfields yet (their walk is mesh-only; the heightfield warning
stands). On an 8-buffer device a hull collides as its box. Compounds are still refused (WC-10).

**The rule as built** (§1.3's box and hull rows, made precise), in the shape's own frame:

- **One-sided by the centre**, thickness min(smallest half extent, 10 cm); `doubleSided` flips by the centre's side.
- **SAT:** the triangle's normal (the shape's lowest vertex), the shape's face normals (the triangle's lowest corner),
  and shape edges × triangle edges where the Gauss-map arcs cross (the flat triangle's edge arc is the half circle
  through its outward edge normal). Every axis separates; only active triangle edges are contact features, and a
  shape face or edge axis is a contact normal only when it pushes the shape towards the triangle's front
  (`POLY_FRONT`, cosine with the triangle's normal below 0.01).
- **Choice:** the triangle's face unless the shape's face separates clearly more (`faceBias`, collide's rule) and
  the part of the triangle it supports is an active edge or vertex or the whole face; an edge pair only when clearly
  better than the chosen face; a face with no clipped point falls back to the edge pair only when that axis separates
  at least as much as the face.
- **Contacts:** triangle face: the shape's incident face clipped by the triangle's side planes; shape face: the
  triangle clipped by the face's side planes; points at or below the reference plane kept; edge pair: closest points.
- **Slots:** 4 a pair by normal (5°, as spheres and capsules); each keeps its deepest point's normal and its extreme
  points along four tangent directions; at staging points within 1 mm of one kept are dropped, and the deepest only
  staged when 1e-4 m deeper than those extremes. A triangle face's staged normal is computed from the mesh-local
  corners and the mesh's rotation (the same every step).
- **Keys:** `(triangle << 5) | feature`, features 1-15 (triangle face, clip index), 16-29 (shape face), 30 (edge
  pair); not rolling, so static friction pins anchors as box contacts do. Warm start: WC-4's `emitStaged` unchanged.
- **Query volume (WC-5 finding 1, boxes and hulls):** the walk's box is the shape's own box turned into the mesh's
  frame, and a candidate that misses the shape's box (`obbTouches`: its three axes and the triangle's normal) is
  neither tested nor counted toward the 64-triangle cap. The same filter on the capsule walk was built and measured
  (8 of 8 diagonal 2 m capsules on 0.2 m cells over the cap before, 0 after) but is not in this change: merging
  `main` brought WC-8's SHA-256 pin of the WC-5 capsule module (`tests/heightfield.test.ts`), which it changes, and
  pins are not edited without the owner; it waits on that decision.

**Where this departs from §1.3-§1.6, and why:**

- **Every edge separates.** §1.3 tests the shape's edges against active triangle edges; separation must use all of
  them, or a shape clear of a triangle across an inactive edge gets a ghost contact (found by case 2).
- **Front-pushing normals only.** Not in §1.3: a box with its centre a little behind a one-sided floor was pushed out
  through its back by its own top face (found by case 5's thrown box).
- **Mesh-frame face normals.** `emitStaged`'s tangent basis flips by the sign of f32 noise on an axis-aligned normal,
  which turned warm-started friction 90° (a sliding box yawed, case 3). Computing the face normal where it is exact
  fixes it for this path without touching `emitStaged`; the basis flip itself remains (below).
- **The deepest point is conditional.** "Deepest plus four extremes" made the count and position of the fifth
  point f32-dependent on a face lying flat.
- **Not built:** still-pair reuse (§1.6's "keyed warm start, still-pair reuse" row in §10): every pair runs the walk
  and SAT every step. Kinematic meshes stay WC-11 (`moveTo` on a mesh still throws, now naming WC-11).

**Bugs and surprises found.** (1)-(5) above and in FINDINGS. (6) The pour's first scenario blew up against box walls
as much as against the mesh: a pile of 0.1 m native hulls is unstable with no mesh involved, and the corner
tetrahedron was launched at 31 m/s by a body it met in mid-air. (7) A cube tumbling onto one box floor lands a face
with two contacts and stays 2.3 cm deep for seconds. (8) `orthonormal`'s branch on `|n.x| > |n.z|` makes any keyed
warm start rotate its friction by 90° when a contact normal's noise crosses that line (rotated meshes, other paths).

**Unverified.** The M1 and GTX 1080; step times on an idle GPU (the pour's were taken with two other `pnpm check`
runs on the machine); shapes longer than the cap allows on 0.1 m cells (4 of 8 still truncated); tunnelling of thin
shapes (WC-13); boxes and hulls on heightfields.

### 2026-12-04, STE-3343: WC-10, the compound part-pair budget and its planned fix

A compound pair stages at most `GEOMETRY_SLOTS` = 4 manifolds, one a touching part pair, the 4 deepest since slice 5
(#229). Up to 2,000 compounds on the page scene the part pairs left over sit within 15 mm; at 10,000, jacks
interlocked with each other touch through up to 27 part pairs and the leftovers sit up to 43 mm deep (FINDINGS
"Compounds keep their 4 deepest part pairs"). **Planned fix (owner's choice, 2026-12-04; not built):** pack part
pairs into shared manifolds. A manifold holds 8 points and a sphere or capsule part pair gives 1-2, so part pairs
whose normals agree within the merge angle share a manifold (as the mesh path merges triangles): up to 32 points in
the same 4 manifolds, no more storage. Each point's key already carries its child pair; emitStaged's compound variant
finds a manifold's predecessor by its first key's child pair, so it would have to match per point. Rejected for now:
8 slots for compound pairs (on the 10,000 poses it still leaves 42 mm and 129 part pairs over 2 cm) and a per-pair
budget by depth (a second narrowphase pass for pairs over budget, or about 10 % more manifolds).

### 2026-12-04, STE-3343: WC-10, hull parts

Source: branch `ste-wc10-hull-children` from `main` at `ba29914`, merged with `main` at `578b71c`. Usage and data flow:
API.md "Compound hull parts"; measured values: FINDINGS "Compound hull parts".

**As built, against §3.**
- **No ninth storage buffer.** A hull part's record goes into the geometry buffer, which geometryContacts already
  binds, so hull parts collide as hulls on 8-buffer devices too. The box fallback planned for those devices is not
  needed and is not built.
- **Keys as decided:** 4 + 4 child bits and the hull feature in 18 bits. Clipped points from 16 on are hashed and
  flagged with bit 28, which emitStaged's compound variant matches only as nearest. A repeated key costs a warm start
  only, as the constructed test (two 31-sided cones) shows.
- **Refused:** capsules and hull parts never meet, as for native hulls. Native hull bodies alongside compounds come
  next, with step time on a mixed pile measured before the refusal is lifted.
- **Found, not fixed (holds for every part shape since slice 2):** the compound path's warm start differs from the
  contacts module's. It never reuses a resting pair's last contacts, and it scales nearest matching by the
  non-geometry body's smallest side, not the smaller of both. A one-part compound therefore leaves its native twin's
  path after about 50 resting steps, by 1-4.4 cm. With both policies off in both worlds, the paths match. A possible
  fix is to take the smaller of both bodies' sides; it is not built. *(Fixed 2026-12-04 by the next note.)*

### 2026-12-04, STE-3343: WC-10, compound warm start

Source: branch `ste-wc10-compound-warmstart` (`main` at `e377947`, merged with `43bcb63`). Measured values: FINDINGS
"Compound warm start"; usage: API.md "Compound warm start".

- **Built.** emitStaged's compound variant warm-starts a compound child pair against a body as the contacts module's
  pairs do: it reuses a resting manifold, scales nearest matching by both bodies, and has no lone-contact rule. On by
  default, as for native bodies.
- **Parity.** A one-part compound follows its native body:
  - bit for bit on meshes and heightfields;
  - within 1 mm or the native body's own 1 µm spread against bodies.
- **Blocked:** exact parity against bodies. The reused contact's C(x-) rounds differently in emitStaged than in the
  contacts module's copy, and the reuse tolerance can tip on it.
- **Next in WC-10:**
  - hull vertex contacts for compound hull parts (STE-3702 made them the default for native hulls; the twin tests
    turn them off);
  - native hull bodies alongside compounds.

### 2026-12-04, STE-3343: WC-10, hull vertex contacts for hull parts

Source: branch `ste-wc10-hull-part-vertices` (`main` at `bfee84a`, merged with #241 and `c207236`). Measured values:
FINDINGS "Compound hull vertex contacts"; usage: API.md "Compound hull vertex contacts".

- **Built.** `hullVertexContacts` rewrites the hull part narrowphase too, keying vertex contacts exactly (bit 27). On
  with the option's default; `false` gives the geometry modules of before.
- **Twins back to defaults.** The compound-hulls and compound-warm-start hull twins no longer turn the option off.
  With the policies off they match the native hulls to the bit, vertex contacts included.
- **Next in WC-10:** native hull bodies alongside compounds, with the mixed pile's step time measured before the
  refusal is lifted.

### 2026-12-04, STE-3343: WC-10, native hulls beside compounds

Source: branch `ste-wc10-native-hulls-compounds` (`main` at `f56a773`, merged with `ea46e4c`). Measured values:
FINDINGS "Native hulls beside compounds"; usage: API.md "Native hulls beside compounds".

- **Built.** A native hull body meeting a compound collides as a hull piece of the hull part variant (§3's "the other
  body whole", now as its hull); World no longer refuses them together. Capsule parts still never meet hulls.
- **Parity.** Bit-identical to the one-part compound of the same hull, with the policies off and with the defaults.
- **Cost, accepted (lead, 2026-12-04).** A half-native pile steps 6-14% slower than the all-compound form; one-part
  compounds are the faster way to mix hulls with compounds today. Not built: routing native hulls through the compound
  path whenever compounds are present (see the PR's follow-ups).

### 2026-12-04, STE-3343: WC-12 (CCD first slice: speculative rigid contacts against fixed shapes)

Source: branch `ste-3343-wc12-speculative`, from `main` at `66b31bb` and merged with `main` at `bff294c`.
- Code: [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts); `CollisionStage.useCcd`; `GpuParams3D.ccdMinSpeed`;
  `WorldOptions.ccd`.
- Tests: [`tests-gpu/ccd.gpu.test.ts`](../tests-gpu/ccd.gpu.test.ts) (case 9 against a box wall, edge misses, plates
  in the grid, the 4,096-box pour) and [`tests/ccd-variant.test.ts`](../tests/ccd-variant.test.ts).
- Measured values: FINDINGS "Continuous collision, first slice"; usage: API.md "Continuous collision, first slice".

**As built, against §5.**
- **§5.3's World-level threshold:** `ccd: { minSpeed }`, carried in `Params.fineGrid.w`. No per-body storage.
- **Text rewrites, not new modules.** The CCD variant is a rewrite of whichever broadphase and contacts modules the
  solver already uses: particles, speculative particles, geometry routing, self-collision, hulls, sensors, witness,
  capsules and hull vertices, 59 combinations, all compiled on Dawn/Metal.
  - Every anchor must match exactly once, or the rewrite throws (checked over all combinations in
    `tests/ccd-variant.test.ts`).
  - The default text is unchanged, and the module pins pass unedited.
- **The cell walk:** the 27 cells plus up to 2 more along each axis the sweep moves (5 cells per axis at most, not
  §5.2's 5 × 5 × 5 around the body).
  - The cap is reported in C_STAGED bit 31 (`ccdReachCapped`), not bit 3: bits 24-26 already hold the truncated
    geometry count.
- **Which pairs get a pad.** Beyond §5.2: only when the mover's own box, swept along `v·dt`, overlaps the fixed
  body's box. Without this test, a bounding-sphere pad deflected bodies passing a wall's edge (the ghost case §5.2
  foresaw).
- **Which shape is grown.** A box or hull mover grows the fixed shape, not itself. A box grown about its centre loses
  the corners that close first, and a tilted box crossed at 30°. Spheres and capsules grow themselves, as
  `speculativeParticle` does.
- **Hull against hull is not padded.** A hull can only grow through `ccdPoly`, and growing both is not built.

**Acceptance as asked, and what is not met.**

| Acceptance | Result |
|---|---|
| Bullets (sphere, box, capsule at 50, 100, 200 m/s) against a thin fixed box | Met |
| Bullets against a mesh wall and a heightfield | Not in this slice (WC-13) |
| The 4,096-box pour at dt 1/60 | 0-2 lost against 100-109 without CCD; not none |
| The tablecloth's flung props | 1 still through the floor against 4: a spinning hull sinking with its contacts found, a stability case |
| Resting stacks, the pyramid and the ragdoll pile | Held: stacks bit-identical, the pyramid inside its bounds, the ragdoll pile's test passing with CCD forced on |

Forced on across every World GPU test, other results changed (FINDINGS):
- contact events begin a step early;
- a box in a V groove rests 6 mm higher;
- capsule ragdolls on stairs: 2.59% still moving, against a 2% bound;
- a 1,000-body pile does not sleep at `minSpeed` 2.

**Proposed WC-13**, in order:
1. **Meshes and heightfields.** A pad in `geometryContacts`' sphere, capsule and polygon paths, the BVH and cell query
   with the swept box, and bullet tests against a mesh wall (closed and one-sided) and a heightfield (§9.2 case 9).
2. **Hull against fixed hull.**
3. **Rotation.** Sweep the turn properly: a flat or long body turning through a surface within a step (hull plates
   dropped on a floor still lose 6 of 17).
4. **Contact events for speculative manifolds.** Report a begin only when a contact's force is nonzero, or when its
   gap closes.
5. **Two dynamic bodies.** Both pads add, and the pair is emitted once.
6. **A follow-up outside CCD: boxes creeping down a wall** after a firm impact. This is existing friction behaviour,
   seen without CCD at 3 m/s.

### 2026-12-04, STE-3343: WC-13 slice 2 (CCD against meshes and heightfields; compounds as movers)

Source: branch `ste-3343-wc13-ccd-geometry`, from `main` at `578b71c` and merged with `main` at `e377947`.
- Code: `ccdGeometryWGSL` and `ccdEmitStagedWGSL` in [`wgsl-ccd.ts`](../src/avbd3d/gpu/wgsl-ccd.ts);
  `CollisionStage3D.useCcd` also remakes `geometryContacts` and `emitStaged`.
- Tests: [`tests-gpu/ccd-geometry.gpu.test.ts`](../tests-gpu/ccd-geometry.gpu.test.ts) (case 9 against mesh walls and
  a heightfield, edge misses, compounds against box and mesh walls, the compounds page's chairs and tables) and
  [`tests/ccd-variant.test.ts`](../tests/ccd-variant.test.ts).
- Measured values: FINDINGS "Continuous collision, second slice"; usage: API.md "Continuous collision, first slice"
  (its "Meshes, heightfields and compounds" item).

**As built, against §5 and WC-13 item 1.**
- **No swept BVH or cell query of its own.** The existing triangle walks take a box from the start to the end of the
  sweep; growing them in every direction reached the 64-triangle cap at 50 m/s.
- **The pad is per triangle,** the approach along its normal plus the turn, and only where the swept bounding sphere
  reaches the triangle. This keeps bodies passing an edge undeflected, as the swept-box test did in WC-12.
- **Boxes and hulls** clip the triangle face where the sweep meets its plane, with no SAT while clear of the plane.
- **Compounds sweep** (they were never movers in WC-12). A hull part (#233) against a fixed hull part gets no pad,
  as hull against hull.

**Acceptance as asked.**

| Acceptance | Result |
|---|---|
| Bullets against a mesh wall (one-sided, double-sided, closed) | Met: none passes, all at the 10 mm margin |
| Bullets against a heightfield | None passes; spheres at 200 m/s sink up to 38 mm on a slope in the step after impact, then recover |
| Edge misses | Met: 0.000°, 100.00% of the speed |
| The compounds page's thin legs through terrain | Met for fast drops (19 and 25 of 32 lost at 20 and 40 m/s without CCD, none with it) |
| `ccd` on in the compounds page if it removes the lost bodies | Not done: its losses are slow sinkers (under 4.2 m/s) that CCD does not reach; 2,000: 1 lost off, 0 on; 10,000: 2-3 off, 2-4 on |
| The tablecloth's flung props re-measured | 8 through the floor off, 7 with `ccd: true`, 3 with `minSpeed` 2; slice 2 does not touch its fixed boxes |

**Next (WC-13, in order):** contact events ignore speculative manifolds until they push (slice 3); hull against
fixed hull; rotation; two dynamic bodies.

### 2026-12-04, STE-3343: WC-13 slice 3 (contact events and speculative contacts)

Source: branch `ste-3343-wc13-ccd-events`, from `main` at `aeb2557`. Code: `src/lib/contacts.ts` (the `touching`
pass and `ContactWatch.run`'s `open`) and `World`'s step. Tests:
[`tests-gpu/ccd-events.gpu.test.ts`](../tests-gpu/ccd-events.gpu.test.ts). Values: FINDINGS "Contact events with
continuous collision".

**As built, against item 4 of the WC-12 proposal** ("a begin only when a contact's force is nonzero, or when its gap
closes"):
- **Gap closed, not force nonzero.** A pair touches at the first step that finds one of its contacts closed.
  - Counting a pushing speculative contact gave the same early begin as before: in the step that closes the gap, it
    pushes only the overshoot. The 5 m/s landing began at step 30 with 0.43 N·s.
  - With the gap rule it begins at step 31 with 4.64 N·s. Without CCD it is step 31 at 5.07.
- **The test** is that the contact's `c0x` is at most margin/(1 − α). An open contact stores (gap + margin)/(1 − α),
  so it is above that for any gap > 0, and a closed one is at most the margin. No new buffer or binding: the value
  rides in the events' uniform, in its unused last word.
- **A separate pass.** It runs in its own touching pass (`OPEN_WGSL`), compiled at the first step with CCD on.
  Without CCD, every module, write and event is as before, and the fake-device fingerprints are unchanged. A first
  version that changed the default module's text failed six of them.

**Acceptance.**

| Acceptance | Result |
|---|---|
| The events test's landing with CCD on | Met: step 31, 4.64 N·s (bound 4-6.5) |
| Slow landings with CCD on | Met: identical to a World without CCD |
| Bullets at 50-200 m/s, box and mesh walls | One begin at the step after the stop; an end only after leaving the wall |
| How hard, for bullets | Not met: 0.84 of m·v at 50 m/s, 0.67 at 100, 0 at 200 (the stopping step's share is lost) |

### 2026-12-04, STE-3343: WC-11 (kinematic meshes)

Source: branch `ste-3343-wc11-kinematic-meshes`, from `main` at `971a0ef`. Code: `src/lib/world.ts` (the refusals,
and a mesh record's linear velocity). Tests:
[`tests-gpu/kinematic-mesh.gpu.test.ts`](../tests-gpu/kinematic-mesh.gpu.test.ts), with the refusals in
`tests/mesh-variant.test.ts` and `tests/heightfield.test.ts`. Values: FINDINGS "Kinematic meshes". Decision 7 (a),
as the owner's lead approved it:
- **A mesh moves as any fixed body.** `moveTo`, `Target.drive` and `set({ velocity, angularVelocity })` all work on
  it.
- **A heightfield never moves.** `moveTo`, `Target.drive`, and `set` or `reset` with a pose or a nonzero velocity
  throw "heightfields are immovable".
- **No relative CCD pad** (follow-up).
- **One PR.**

**What moves and how its velocity reaches contacts.**
- `moveTo` and `Target.drive` give the fixed body a velocity each step, and `warmStartBodies` moves it by that
  velocity, as for a box.
- Its triangles stay in its own frame, so nothing is re-uploaded.
- `geometryContacts` reads the mesh's pose (`qm`, `cm`) from its body record per pair per step. `emitStaged` stores
  the anchor on the mesh (rB) in that frame and keeps it for a sticking contact. A carried body therefore follows
  the mesh's motion through static friction.
- No WGSL, layout or write changed. The one fix was host-side: `World.rigid()` built a mesh's (and a heightfield's)
  record without its linear velocity, so `set({ velocity })` was lost, while the angular velocity, set afterwards,
  survived. With no mesh moving, the record is as before (velocity 0), and every pin and fingerprint passes
  unchanged.

**The design note's checks, and how each was confirmed.**
- **Pose read every step, nothing cached:** source (`wgsl-geometry.ts`'s `qm`, `cm`, and the broadphase's
  `shapeOf`/`probeOf`, from `bodies[]`). A mesh set 20 m away catches a dropped box exactly as a mesh added there
  does, and drops the box it carried.
- **The broadphase box follows the record:** the same test, for a 1 m mesh (the grid) and an 8 m mesh (the large-body
  list). `updateRefs` covers fixed bodies too, so contact reuse sees a moved mesh as moved.
- **Static-friction anchors hold:** through a 2 s `moveTo` carry, the box's 4 contacts all stuck and kept their
  anchors on the mesh to 0.0000 mm.
- **Warm starts survive:** the same contacts kept their keys (triangle ids are mesh-local), and their normal force
  stayed within 0.5% of m(g + ÿ).
- **Sleep:** a moving fixed body (nonzero velocity) probes sleeping islands. Boxes asleep on a mesh woke within 12
  steps under each driver.
- **querySnapshot:** reads the pose back, and hits the moved mesh, as do GPU rays.

**Continuous collision with a moving mesh.** CCD treats a moving mesh as still, as it treats every moving fixed body
(only dynamic bodies are movers):
- a mesh moving faster than `minSpeed` meets bodies discretely;
- a fast mover's pad against it is sized from the mover's own sweep, as if the mesh were still.

A wall moving into a resting 0.5 m box pushes it up to 20 m/s and passes over it at 40 m/s (0.67 m a step). Mesh,
thin box and thick box walls behave the same, with CCD or without it.

Since STE-3734 (2026-12-04, branch `ste-3734-ccd-moving-fixed`), pads against a fixed body use the sweep relative to
that body's surface, and a fast fixed body in the grid widens findPairs' walk. With `ccd: true`, mesh, box and hull
walls push the box at 40 and 100 m/s. API.md, "Moving fixed bodies", has the details, and FINDINGS 2026-12-04
"Continuous collision against moving fixed bodies" the figures.

**Acceptance.**

| Acceptance | Result |
|---|---|
| A box carried by a translating mesh platform as by a box platform, within 1 cm over 2 s | Met: 0.00 mm under `moveTo`, `set({ velocity })` and `Target.drive`; slip under 1 cm (3.6-5.4 mm) |
| A turntable carries a box (slip under 2 cm, within 1 cm of a box turntable) | Met: 6.99 mm slip, the same as the box turntable's |
| `moveTo`, then stop: the carried body settles | Met: 0.93 mm/s a second later (bound 1), 1.28 mm from where it stopped |
| Sleeping bodies on a mesh that starts moving wake | Met: awake within 12 steps under each driver, carried 0.5 m |
| `querySnapshot` hits the moved mesh | Met, and GPU rays, at its new top to 1e-5 m |
| No mesh moved: modules byte-identical, pins unchanged | Met: no module or write changed; the full gate passes |
| 1,000 and 10,000 boxes on a moving mesh (measured) | None lost through it; 1.09 and 1.32 ms a step (M4 Max), 11-15% over still, as for a box platform |
