// Boxes and hulls against static triangle meshes (STE-3343 WC-6, docs/WORLD_COLLIDERS_DESIGN.md §1.3-§1.6), and
// the shape-box filter of their walk. Text for wgsl-geometry.ts's geometryContacts module,
// included only in the variants of a solver that has a static mesh and such a shape (makeGeometryContactsWGSL);
// kept in its own file so the other geometry kinds' code (heightfields, WC-8) can grow beside it.
//
// Per pair, in the shape's own frame (its vertices and face planes read as stored, so a box's points are exact
// and its contacts' keys and anchors stay with it): the mesh walk over the shape's box turned into the mesh's
// frame, each candidate triangle that touches the shape's own box (GEOMETRY_OBB_WGSL; the rest are neither tested
// nor counted toward GEOMETRY_TRIANGLE_CAP), then per triangle:
//
// - one-sided by the shape's centre (its origin), a centre at most `thickness` behind still collides
//   (min(smallest half extent, GEOMETRY_THICKNESS)); `doubleSided` triangles flip to the centre's side;
// - SAT over the triangle's normal (the shape's lowest vertex), the shape's face normals (the triangle's lowest
//   corner) and the cross products of the shape's edges with the triangle's edges, an edge pair tested only when
//   its Gauss-map arcs cross (the triangle's edge arc is the half circle through its outward edge normal, which
//   settles the flat triangle's antipodal faces); every edge can separate, only ACTIVE edges are contact features
//   (testing active edges only made ghost contacts with triangles a shape was clear of across an inactive edge),
//   and a shape face or edge axis is a contact normal only when it pushes the shape towards the triangle's front
//   (POLY_FRONT: else a centre a little behind a one-sided triangle was pushed out through its back);
// - the triangle's face is preferred, the shape's face only when it separates clearly more (the face bias rule
//   of collide/collidePoly) and the part of the triangle it supports is an active edge or vertex (or the whole
//   face); an edge pair only when clearly better than the chosen face, as collidePoly;
// - contacts: the triangle's face clips the shape's incident face (the most anti-parallel among those with the
//   shape's lowest vertex) by the triangle's side planes; the shape's face clips the triangle by its side planes;
//   points on or below the reference plane kept (PLANE_EPSILON, as clipHull); an edge pair gives the closest
//   points of its two edges; a face with no point falls back to the edge pair when its axis separates at least as
//   much as the face's (a deeper edge axis is not this triangle's overlap: its neighbours hold the contact), and
//   otherwise, for the triangle's face, to the shape's vertices behind the triangle and inside its side planes
//   (smooth terrain: two vertices as deep, each under the other's triangle, left both triangles without a point).
// - a mesh face the shape's centre is behind but not under, past an outer edge of it, does not push along its own normal
//   (polyBeside, STE-4416): the shape is beside the solid, as a box that touches a wall is beside the wall's underside,
//   and the next face holds it. Found over the whole pair, so such a pair, and only such a pair, walks twice. Heightfields
//   keep their own rule (solid below).
//
// Reduction (per pair, GEOMETRY_SLOTS manifolds by normal as spheres' and capsules'): a slot keeps the normal of
// its deepest point, that point, and its extreme points along four tangent directions of its first normal (ties
// along one go to the next direction, so an aligned box keeps its four corners); at staging, points within
// POLY_SAME_POINT of one kept before are dropped, and the deepest unless POLY_DEEPEST_MARGIN deeper than every
// extreme kept (on a face lying flat f32 picks any point as deepest), so a slot stages at most 5 points. Keys: (triangle << 5) |
// feature. A native rolling cylinder's tread (STE-4471) keeps the axial extremes and sets bit 29 so anchors
// follow the wheel. Otherwise static friction can pin the anchors as box contacts do, so a key must stay with its
// point: the triangle's face keys a shape vertex POLY_TRI_FACE + its index mod 15 and a clipped point one of
// POLY_SHAPE_FACE's 14 by (incident face, clip index) (polyTriKey); the shape's face POLY_SHAPE_FACE + clip index
// (16-29); an edge pair POLY_EDGE (30).

/** Staged manifold bit 4. Both anchors are body-local and B.w carries the signed separation. */
export const STAGED_LOCAL = 1 << 4;

/** Feature codes of a box or hull contact's key (bits 0-4): the triangle's face, the shape's face, an edge pair. */
export const POLY_TRI_FACE = 1;
export const POLY_SHAPE_FACE = 16;
export const POLY_EDGE = 30;
/** The triangle's corners within this of its least along a shape face's normal are its support (m). */
export const POLY_SUPPORT_TIE = 1e-4;
/** A shape face or edge axis is a contact normal only when its cosine with the triangle's normal is below this
 * (the contact then pushes the shape towards the triangle's front, or along it). */
export const POLY_FRONT = 0.01;
/** A slot's deepest point is staged only when this much deeper than every extreme staged (m). */
export const POLY_DEEPEST_MARGIN = 1e-4;
/** Points a slot keeps: four extremes, then the deepest. */
export const POLY_POINTS = 5;
/** Faces of each kind polyBeside notes (a box corner's three); past this many under the centre nothing is left out. */
export const POLY_FACES = 3;
/** The shape's box is grown by this fraction of its largest half extent (plus as much in metres) before filtering. */
export const GEOMETRY_OBB_PAD = 1e-4;

/** Whether a triangle (in a box's frame) can touch the box of half extents h: the box's axes and the triangle's normal. */
export const GEOMETRY_OBB_WGSL = /* wgsl */ `
// --- The shape's own box (WC-6): candidates that miss it are neither tested nor counted --------------------
fn obbPad(h: vec3f) -> vec3f {
  return h + vec3f(${GEOMETRY_OBB_PAD} * (1.0 + max(max(h.x, h.y), h.z)));
}

fn obbTouches(a: vec3f, b: vec3f, c: vec3f, h: vec3f) -> bool {
  if (any(min(min(a, b), c) > h) || any(max(max(a, b), c) < -h)) { return false; }
  let n = cross(b - a, c - a);
  return abs(dot(n, a)) <= dot(abs(n), h);
}
`;

/** The geometryContacts branch for boxes (and sails) and native hulls. */
export const makePolyBranchWGSL = (boxes: boolean, hulls: boolean): string => {
  const test = boxes && hulls ? 'shape >= 0.0 && shape != SHAPE_SPHERE' : boxes ? 'shape == 0.0 || shape == SHAPE_SAIL' : 'shape >= SHAPE_HULL';
  return `  // Boxes and hulls (WC-6): their own walk, SAT and slots
  if (${test}) {
    polyContacts(pr, m, o);
    return;
  }
`;
};

/**
 * polyContacts (a box or hull body against a mesh or heightfield), or with `child` (STE-3343 WC-10) childPolyContacts: the
 * same for a compound's box child C (a Piece, ./wgsl-compound.ts) of body o, through geoBoxOf (with `childHulls`,
 * 2026-12-04: a box or hull child, through geoPieceOf). Without `child` the text is WC-6's (and WC-8's), byte for byte.
 */
export const polyContactsText = (heightfields: boolean, child: boolean, childHulls = false, rolling = false): string => /* wgsl */ `${child ? `/** Box${childHulls ? ' or hull' : ''} child C of compound o against mesh body m (WC-10): as polyContacts, staged as the child's (compound-keys.ts compoundMeshKey), at most COMPOUND_MESH_SLOTS a body pair (*made). */
fn childPolyContacts(pr: vec2u, m: u32, o: u32, C: Piece, made: ptr<function, u32>) {` : `/** A box's or hull's geometry pair (body o against mesh body m): the walk, polyTriangle per candidate, slots, staging. */
fn polyContacts(pr: vec2u, m: u32, o: u32) {`}
  let h = u32(SHAPE_GEOMETRY - bodies[m].angVel.w + 0.5);
  let h1 = geometry[h + 1u];
  if (geometry[h].x != MESH_KIND${heightfields ? ' && geometry[h].x != HEIGHTFIELD_KIND' : ''}) { return; }
  let P = ${child ? (childHulls ? 'geoPieceOf(C)' : 'geoBoxOf(C.b.h)') : 'geoPolyOf(o)'};
  let qm = bodies[m].rot;
  let cm = bodies[m].pos.xyz;
  let qo = ${child ? 'C.q' : 'bodies[o].rot'};
${child ? `  // A part's point in its parent frame, without adding and subtracting the world's translation.
  let part = u32(SHAPE_GEOMETRY - bodies[o].angVel.w + 0.5) + 1u + 3u * C.child;
  let partPosition = bitcast<vec3f>(geometry[part].xyz);
  let partRotation = bitcast<vec4f>(geometry[part + 1u]);
  let offset = bodies[o].pos.xyz - cm + qrotate(bodies[o].rot, partPosition);
` : '  let offset = bodies[o].pos.xyz - cm;\n'}  // Mesh-local to the shape's frame: x = qrotate(qs, x_mesh) + ts
  let qs = qmul(qconj(qo), qm);
  let ts = qrotate(qconj(qo), -offset);
  // The walk's box: the shape's own box turned into the mesh's frame
  let he = obbPad(P.h);
  let toMesh = qconj(qs);
  let ext = abs(qrotate(toMesh, vec3f(he.x, 0.0, 0.0))) + abs(qrotate(toMesh, vec3f(0.0, he.y, 0.0))) + abs(qrotate(toMesh, vec3f(0.0, 0.0, he.z)));
  let centre = qrotate(qconj(qm), offset);
  let thickness = min(min(min(P.h.x, P.h.y), P.h.z), GEOMETRY_THICKNESS);
  let meshDouble = (h1.w & MESH_FLAG_DOUBLE_SIDED) != 0u;

  var S: PolySlots;${rolling ? `
  let tread = P.hull != POLY_BOX && geometry[P.hull + 1u].w != 0u;
  var ridge: TreadEdge;` : ''}
  var tested = 0u;
  var walk = meshBoxWalk(h, centre - ext, centre + ext);
  // Twice only when the first walk finds the centre beside a face it is behind (polyBeside)
  for (var turn = 0u; turn < 2u; turn++) {
  loop {
    let t = meshNextInBox(&walk);
    if (t == MESH_DONE) { break; }
    let tv = meshTriangle(&walk, t);
    let va = meshVertex(&walk, tv.x);
    let vb = meshVertex(&walk, tv.y);
    let vc = meshVertex(&walk, tv.z);
    let a = qrotate(qs, va) + ts;
    let b = qrotate(qs, vb) + ts;
    let c = qrotate(qs, vc) + ts;
    if (!obbTouches(a, b, c, he)) { continue; }
    if (tested >= GEOMETRY_TRIANGLE_CAP) {
      S.report |= STAGED_TRIANGLE_CAP;
      break;
    }
    tested += 1u;
    // The staged normal of a triangle's face: from its mesh-local corners, the same every step (the shape-frame
    // one carries the shape's turn in f32, and emitStaged's tangent basis flips by the sign of that noise on an
    // axis-aligned face, turning the warm-started friction by 90 degrees)
    S.triWorld = qrotate(qm, normalize(cross(vb - va, vc - va)));${rolling ? `
    if (tread && treadTriangle(P.h, a, b, c, qrotate(qconj(qo), S.triWorld),
        meshDouble || (tv.w & TRI_DOUBLE_SIDED) != 0u, t, &ridge, &S)) { continue; }` : ''}
    polyTriangle(P, a, b, c, tv.w, meshDouble, thickness, t, &S);
  }
  if (turn == 1u || ${heightfields ? 'geometry[h].x != MESH_KIND || ' : ''}!polyBesideAny(&S)) { break; }
  S.count = 0u;
  S.again = true;${rolling ? ' ridge = TreadEdge();' : ''}
  tested = 0u;
  walk = meshBoxWalk(h, centre - ext, centre + ext);
  }
  ${rolling ? `if (ridge.hit && !ridge.covered) { treadEdgePoints(P.h.x, ridge, &S); }
  ` : ''}if (walk.flags != 0u) { S.report |= STAGED_WALK; }
  if (S.report != 0u) { atomicOr(&counters[C_STAGED], S.report); }
  if (S.count == 0u) { return; }

  let capacity = arrayLength(&staging) / STAGED_VEC4S;
  let ia = max(pr.x, pr.y);
  let ib = min(pr.x, pr.y);
  let shapeIsA = o == ia;
  let friction = ${child ? 'sqrt(C.friction * bodies[m].pos.w)' : 'sqrt(bodies[ia].pos.w * bodies[ib].pos.w)'};
  for (var i = 0u; i < S.count; i++) {${child ? `
    if (*made >= COMPOUND_MESH_SLOTS) {
      atomicOr(&counters[C_STAGED], STAGED_SLOTS);
      return;
    }
    *made += 1u;` : ''}
    let s = atomicAdd(&counters[C_STAGED], 1u) & STAGED_MASK;
    if (s >= capacity) {
      atomicOr(&counters[C_OVERFLOW], OVERFLOW_GEOMETRY);
      return;
    }
    // The extremes, then the deepest, each unless within POLY_SAME_POINT of one kept; the deepest only when
    // POLY_DEEPEST_MARGIN deeper than every extreme kept (a face lying flat has all as deep: f32 would pick any)
    let nl = S.n[i];
    let nw = S.nw[i];
    var pick: array<u32, POLY_POINTS>;
    var count = 0u;
    var deepestKept = -3.0e38;
    for (var k = 0u; k < POLY_POINTS; k++) {
      let j = i * POLY_POINTS + k;${rolling ? `
      if (k >= 2u && k < 4u && (S.key[i * POLY_POINTS] & SDF_ROLLING_BIT) != 0u) { continue; }` : ''}
      var same = k == 4u && dot(S.w[j] - S.q[j], nl) <= deepestKept + POLY_DEEPEST_MARGIN;
      for (var c = 0u; c < count; c++) { if (length(S.q[j] - S.q[pick[c]]) <= POLY_SAME_POINT) { same = true; } }
      if (!same) {
        pick[count] = j;
        count++;
        deepestKept = max(deepestKept, dot(S.w[j] - S.q[j], nl));
      }
    }
    let n = select(qrotate(qo, nl), nw, dot(nw, nw) > 0.5);
    let at = s * STAGED_VEC4S;
    staging[at] = vec4u(ia, ib, count, STAGED_LOCAL${child ? ' | STAGED_COMPOUND | STAGED_COMPOUND_MESH | select(0u, STAGED_COMPOUND_A, shapeIsA)' : ''});
    staging[at + 1u] = bitcast<vec4u>(vec4f(select(-n, n, shapeIsA), friction));
    for (var c = 0u; c < count; c++) {
      let j = pick[c];
      let q = S.q[j];
      // Both points are known in local coordinates. A round trip via world space would lose the
      // low bits of the lever arm, especially on a small, tumbling body far from the origin.
      let onShape = ${child ? 'partPosition + qrotate(partRotation, q)' : 'q'};
      // Use the shape rotation used by the solver, then change frames at the mesh origin.
      // Composing the rotations first rounds the lever arm differently on a tumbling body.
      let separation = dot(q - S.w[j], nl);
      let onMesh = qrotate(qconj(qm), offset + qrotate(qo, q - nl * separation));${rolling ? `
      var feature = S.key[j];
      if ((feature & SDF_ROLLING_BIT) != 0u) {
        // The two axial extremes have distinct identities even when both are on one half of the
        // tire. Keep the source triangle in the key for diagnostics. A crest can add a middle point.
        let high = select(j % POLY_POINTS == 0u, q.y >= 0.0, count == 1u);
        feature |= select(select(0u, 8u, high), 16u, count > 1u && j % POLY_POINTS == 4u);
      }` : ''}
      staging[at + 2u + 2u * c] = vec4u(bitcast<vec3u>(select(onMesh, onShape, shapeIsA)), ${child ? 'compoundMeshKey(S.key[j], C.child)' : rolling ? 'feature' : 'S.key[j]'});
      staging[at + 3u + 2u * c] = vec4u(bitcast<vec3u>(select(onShape, onMesh, shapeIsA)), bitcast<u32>(separation));
    }
  }
}
`;

/**
 * The box and hull code (see the file's comment). `hulls`: native hulls read from the geometry (hull) buffer as
 * well as boxes; without, the accessors know boxes only and the clip arrays hold a box face's 8 points.
 * `heightfields`: polyContacts admits heightfield records too (STE-3343 WC-8), whose cells the walk turns into
 * triangles as a mesh's (as capsuleContacts does); without, the text is WC-6's.
 */
export const makePolyTriangleWGSL = (hulls: boolean, slots: number, heightfields = false, rolling = false): string => /* wgsl */ `
// --- Boxes and hulls against triangles (WC-6) --------------------------------------------------------------
const POLY_BOX = 0xffffffffu;
const STAGED_LOCAL = ${STAGED_LOCAL}u;
const POLY_CLIP = ${hulls ? 40 : 8}u;
const POLY_POINTS = ${POLY_POINTS}u;
const POLY_FACES = ${POLY_FACES}u;
const POLY_TRI_FACE = ${POLY_TRI_FACE}u;
const POLY_SHAPE_FACE = ${POLY_SHAPE_FACE}u;
const POLY_EDGE = ${POLY_EDGE}u;
const POLY_SUPPORT_TIE = ${POLY_SUPPORT_TIE};
const POLY_PLANE_EPSILON = 1.0e-5;
const POLY_AXIS_EPSILON = 1.0e-6;
const POLY_SAME_POINT = 1.0e-3;
const POLY_DEEPEST_MARGIN = ${POLY_DEEPEST_MARGIN};
const POLY_FRONT = ${POLY_FRONT};

// Box topology as wgsl-hull.ts's: vertex v has signs (bit 0: x, 1: y, 2: z); faces +x -x +y -y +z -z as vertex
// loops; edges as vertex a, vertex b, the two faces they separate.
var<private> POLY_BOX_FACE_VERTS: array<u32, 24> = array<u32, 24>(1u, 3u, 7u, 5u, 0u, 2u, 6u, 4u, 2u, 3u, 7u, 6u, 0u, 1u, 5u, 4u, 4u, 5u, 7u, 6u, 0u, 1u, 3u, 2u);
var<private> POLY_BOX_EDGES: array<vec4u, 12> = array<vec4u, 12>(
  vec4u(0u, 1u, 3u, 5u), vec4u(2u, 3u, 2u, 5u), vec4u(4u, 5u, 3u, 4u), vec4u(6u, 7u, 2u, 4u),
  vec4u(0u, 2u, 1u, 5u), vec4u(1u, 3u, 0u, 5u), vec4u(4u, 6u, 1u, 4u), vec4u(5u, 7u, 0u, 4u),
  vec4u(0u, 4u, 1u, 3u), vec4u(1u, 5u, 0u, 3u), vec4u(2u, 6u, 1u, 2u), vec4u(3u, 7u, 0u, 2u));

/** A box (hull = POLY_BOX, half extents h) or a hull record's offsets, in the shape's own frame. */
struct GeoPoly {
  h: vec3f,
  hull: u32,
  vs: u32, nv: u32, fs: u32, nf: u32, es: u32, ne: u32, is: u32,
}

fn geoPolyOf(i: u32) -> GeoPoly {
  var P: GeoPoly;
  P.h = bodies[i].size.xyz * 0.5;
  P.hull = POLY_BOX;
  P.nv = 8u; P.nf = 6u; P.ne = 12u;${hulls ? `
  if (bodies[i].angVel.w >= SHAPE_HULL) {
    let h = u32(bodies[i].angVel.w - SHAPE_HULL + 0.5);
    let h0 = geometry[h];
    let h1 = geometry[h + 1u];
    P.hull = h;
    P.vs = h0.x; P.nv = h0.y; P.fs = h0.z; P.nf = h0.w;
    P.es = h1.x; P.ne = h1.y; P.is = h1.z;
  }` : ''}
  return P;
}

fn polyVertex(P: GeoPoly, v: u32) -> vec3f {${hulls ? `
  if (P.hull != POLY_BOX) { return bitcast<vec4f>(geometry[P.vs + v]).xyz; }` : ''}
  return vec3f(select(-P.h.x, P.h.x, (v & 1u) != 0u), select(-P.h.y, P.h.y, (v & 2u) != 0u), select(-P.h.z, P.h.z, (v & 4u) != 0u));
}

/** Face f's outward normal (xyz) and offset (w). */
fn polyPlane(P: GeoPoly, f: u32) -> vec4f {${hulls ? `
  if (P.hull != POLY_BOX) { return bitcast<vec4f>(geometry[P.fs + 2u * f]); }` : ''}
  let k = f / 2u;
  var n = vec3f(0.0);
  n[k] = select(1.0, -1.0, (f & 1u) != 0u);
  return vec4f(n, P.h[k]);
}

fn polyFaceCount(P: GeoPoly, f: u32) -> u32 {${hulls ? `
  if (P.hull != POLY_BOX) { return geometry[P.fs + 2u * f + 1u].y; }` : ''}
  return 4u;
}

fn polyFaceVert(P: GeoPoly, f: u32, j: u32) -> u32 {${hulls ? `
  if (P.hull != POLY_BOX) {
    let k = geometry[P.fs + 2u * f + 1u].x + j;
    return geometry[P.is + k / 4u][k % 4u];
  }` : ''}
  return POLY_BOX_FACE_VERTS[f * 4u + j];
}

fn polyEdge(P: GeoPoly, e: u32) -> vec4u {${hulls ? `
  if (P.hull != POLY_BOX) { return geometry[P.es + e]; }` : ''}
  return POLY_BOX_EDGES[e];
}

/** Clip poly (n points) to dot(pn, x) <= offset, in place (as clipHull). */
fn polyClip(poly: ptr<function, array<vec3f, POLY_CLIP>>, n: u32, pn: vec3f, offset: f32) -> u32 {
  if (n == 0u) { return 0u; }
  var out: array<vec3f, POLY_CLIP>;
  var count = 0u;
  var a = (*poly)[n - 1u];
  var da = dot(pn, a) - offset;
  for (var i = 0u; i < n; i++) {
    let b = (*poly)[i];
    let db = dot(pn, b) - offset;
    if ((da <= POLY_PLANE_EPSILON) != (db <= POLY_PLANE_EPSILON)) {
      var t = 0.0;
      if (abs(da - db) > POLY_AXIS_EPSILON) { t = clamp(da / (da - db), 0.0, 1.0); }
      if (count < POLY_CLIP) { out[count] = a + (b - a) * t; count++; }
    }
    if (db <= POLY_PLANE_EPSILON && count < POLY_CLIP) { out[count] = b; count++; }
    a = b;
    da = db;
  }
  *poly = out;
  return count;
}

/** Per pair: up to GEOMETRY_SLOTS slots; per slot its deepest normal and depth, its first normal's tangents, and POLY_POINTS points (4 extremes, then the deepest). */
struct PolySlots {
  count: u32,
  report: u32,
  // The current triangle's normal in the world, from its mesh-local corners (polyContacts; polyTriangle flips it
  // with the triangle), and per slot the world normal of its deepest point when that is a triangle's face (zero
  // for the shape's faces and edges, which turn with the shape)
  triWorld: vec3f,
  nw: array<vec3f, ${slots}>,
  n: array<vec3f, ${slots}>,
  depth: array<f32, ${slots}>,
  t1: array<vec3f, ${slots}>,
  t2: array<vec3f, ${slots}>,
  q: array<vec3f, ${slots * POLY_POINTS}>,
  w: array<vec3f, ${slots * POLY_POINTS}>,
  key: array<u32, ${slots * POLY_POINTS}>,
  score: array<f32, ${slots * POLY_POINTS}>,
  // The faces the centre is behind (polyBeside), in the shape's frame: past an outer edge of, and under. again: the
  // second walk, which leaves the first kind's own normal out
  again: bool,
  besides: u32,
  unders: u32,
  beside: array<vec3f, POLY_FACES>,
  under: array<vec3f, POLY_FACES>,
}

/**
 * A triangle the centre is a little behind (normal nf, STE-4416). Either the shape came through its front, and the centre
 * is under the face it belongs to, or the shape is beside the solid: a wall's underside at floor level is behind the
 * centre of a box that touches the wall's side. A triangle cannot tell by itself (the edge between it and the centre may
 * be inside the face), so both kinds are noted by normal.
 */
fn polyBeside(S: ptr<function, PolySlots>, tv: array<vec3f, 3>, nf: vec3f, flags: u32) {
  let feature = u32(closestOnTriangle(vec3f(0.0), tv[0], tv[1], tv[2]).w + 0.5);
  if (feature < GEOMETRY_EDGE_0) {
    for (var k = 0u; k < min((*S).unders, POLY_FACES); k++) { if (dot((*S).under[k], nf) >= GEOMETRY_MERGE_COS) { return; } }
    if ((*S).unders < POLY_FACES) { (*S).under[(*S).unders] = nf; }
    (*S).unders += 1u;
    return;
  }
  let outer = select(TRI_ACTIVE_EDGE_0 << (feature - GEOMETRY_EDGE_0), TRI_ACTIVE_VERTEX_0 << (feature - GEOMETRY_VERTEX_0), feature >= GEOMETRY_VERTEX_0);
  if ((flags & outer) == 0u) { return; }
  for (var k = 0u; k < (*S).besides; k++) { if (dot((*S).beside[k], nf) >= GEOMETRY_MERGE_COS) { return; } }
  if ((*S).besides < POLY_FACES) { (*S).beside[(*S).besides] = nf; (*S).besides += 1u; }
}

/** Whether nf is a face the centre is beside and not under. */
fn polyIsBeside(S: ptr<function, PolySlots>, nf: vec3f) -> bool {
  if ((*S).unders > POLY_FACES) { return false; }
  for (var k = 0u; k < (*S).unders; k++) { if (dot((*S).under[k], nf) >= GEOMETRY_MERGE_COS) { return false; } }
  for (var k = 0u; k < (*S).besides; k++) { if (dot((*S).beside[k], nf) >= GEOMETRY_MERGE_COS) { return true; } }
  return false;
}

fn polyBesideAny(S: ptr<function, PolySlots>) -> bool {
  for (var k = 0u; k < (*S).besides; k++) { if (polyIsBeside(S, (*S).beside[k])) { return true; } }
  return false;
}

/** The slot of the nearest normal; a new one past the merge angle while there is room. */
fn polySlotOf(S: ptr<function, PolySlots>, n: vec3f) -> u32 {
  var best = 0u;
  var bestDot = -2.0;
  for (var i = 0u; i < (*S).count; i++) {
    let d = dot((*S).n[i], n);
    if (d > bestDot) { bestDot = d; best = i; }
  }
  if ((*S).count == 0u || (bestDot < GEOMETRY_MERGE_COS && (*S).count < GEOMETRY_SLOTS)) {
    best = (*S).count;
    (*S).count += 1u;
    (*S).n[best] = n;
    (*S).depth[best] = -3.0e38;
    let basis = orthonormal(n);
    (*S).t1[best] = basis[1];
    (*S).t2[best] = basis[2];
    for (var k = 0u; k < POLY_POINTS; k++) {
      (*S).score[best * POLY_POINTS + k] = -3.0e38;
      (*S).key[best * POLY_POINTS + k] = 0xffffffffu;
    }
  } else if (bestDot < GEOMETRY_MERGE_COS) {
    (*S).report |= STAGED_SLOTS;
  }
  return best;
}

/** A contact (q on the shape, w on the triangle's side, n from the triangle towards the shape) into slot i. */
fn polyPoint(S: ptr<function, PolySlots>, i: u32, n: vec3f, nw: vec3f, q: vec3f, w: vec3f, key: u32) {
  let at = i * POLY_POINTS;
  let depth = dot(w - q, n);${rolling ? `
  // A clipped tread takes precedence over prism points from adjacent triangles in this
  // normal slot. Fold coplanar pieces into the two axial extremes, independent of spin.
  let tread = (key & SDF_ROLLING_BIT) != 0u;
  let prev = (*S).key[at + 4u];
  if (prev != 0xffffffffu && ((prev & SDF_ROLLING_BIT) != 0u) != tread) {
    if (!tread) { return; }
    (*S).depth[i] = -3.0e38;
    for (var k = 0u; k < 4u; k++) { (*S).score[at + k] = -3.0e38; }
  }` : ''}
  // The deepest point's normal speaks for the slot (ties: the lower key)
  if (depth > (*S).depth[i] || (depth == (*S).depth[i] && key < (*S).key[at + 4u])) {
    (*S).depth[i] = depth;
    (*S).n[i] = n;
    (*S).nw[i] = nw;
    (*S).q[at + 4u] = q;
    (*S).w[at + 4u] = w;
    (*S).key[at + 4u] = key;
  }
  // The extremes along t1, t2, -t1, -t2; ties along one go to the next direction
  var dirs = array<vec3f, 4>((*S).t1[i], (*S).t2[i], -(*S).t1[i], -(*S).t2[i]);
  for (var k = 0u; k < ${rolling ? 'select(4u, 2u, tread)' : '4u'}; k++) {
    let score = ${rolling ? 'select(' : ''}dot(q, dirs[k]) + 1.0e-3 * dot(q, dirs[(k + 1u) % 4u])${rolling ? ', select(-q.y, q.y, k == 0u), tread)' : ''};
    let j = at + k;
    if (score > (*S).score[j] || (score == (*S).score[j] && key < (*S).key[j])) {
      (*S).score[j] = score;
      (*S).q[j] = q;
      (*S).w[j] = w;
      (*S).key[j] = key;
    }
  }
}

/**
 * A triangle-face point's feature from its identity, the same from step to step: a shape vertex v POLY_TRI_FACE +
 * v mod 15, a clipped point (incident face, clip index) one of POLY_SHAPE_FACE's 14 (free in this branch); the next
 * free one in its range when taken (used: the triangle's values so far, by feature bit). Static friction pins a stuck
 * contact's anchors to its key, so a key that moved to another point kept the first point's anchors and left the
 * new one, however deep, without a contact (STE-3343, 2026-12-04: keyed by clip index, they moved whenever the
 * incident face changed).
 */
fn polyTriKey(vertex: bool, id: u32, used: ptr<function, u32>) -> u32 {
  let lo = select(POLY_SHAPE_FACE, POLY_TRI_FACE, vertex);
  let span = select(14u, 15u, vertex);
  var h = id % span;
  for (var k = 0u; k < span; k++) {
    if (((*used >> (lo + h)) & 1u) == 0u) { break; }
    h = (h + 1u) % span;
  }
  *used |= 1u << (lo + h);
  return lo + h;
}

/** The triangle's face as reference (normal nf): the shape's incident face clipped by the triangle's side planes. */
fn polyTriFace(P: GeoPoly, tv: array<vec3f, 3>, nf: vec3f, deepest: u32, tri: u32, S: ptr<function, PolySlots>) -> bool {
  var cs = tv;
  var inc = 0u;
  var least = 3.4e38;
  for (var f = 0u; f < P.nf; f++) {
    var touches = false;
    for (var j = 0u; j < polyFaceCount(P, f); j++) { if (polyFaceVert(P, f, j) == deepest) { touches = true; break; } }
    if (!touches) { continue; }
    let d = dot(polyPlane(P, f).xyz, nf);
    if (d < least) { least = d; inc = f; }
  }
  var poly: array<vec3f, POLY_CLIP>;
  var n = min(polyFaceCount(P, inc), POLY_CLIP);
  for (var j = 0u; j < n; j++) { poly[j] = polyVertex(P, polyFaceVert(P, inc, j)); }
  for (var k = 0u; k < 3u && n > 0u; k++) {
    let o = cs[k];
    var m = normalize(cross(cs[(k + 1u) % 3u] - o, nf));
    if (dot(m, cs[(k + 2u) % 3u] - o) > 0.0) { m = -m; }
    n = polyClip(&poly, n, m, dot(m, o));
  }
  let off = dot(cs[0], nf);
  var slot = 0xffffffffu;
  var used = 0u;
  // Keyed by identity (polyTriKey): the shape's vertices first, then the clipped points
  for (var round = 0u; round < 2u; round++) {
    for (var i = 0u; i < n; i++) {
      let dist = dot(poly[i], nf) - off;
      if (dist > POLY_PLANE_EPSILON) { continue; }
      var id = 0xffffffffu;
      for (var j = 0u; j < polyFaceCount(P, inc); j++) {
        let v = polyFaceVert(P, inc, j);
        if (all(polyVertex(P, v) == poly[i])) { id = v; break; }
      }
      let vertex = id != 0xffffffffu;
      if (vertex != (round == 0u)) { continue; }
      if (!vertex) { id = inc * POLY_CLIP + i; }
      if (slot == 0xffffffffu) { slot = polySlotOf(S, nf); }
      polyPoint(S, slot, nf, (*S).triWorld, poly[i], poly[i] - nf * dist, (tri << GEOMETRY_KEY_SHIFT) | polyTriKey(vertex, id, &used));
    }
  }
  return slot != 0xffffffffu;
}

/**
 * The triangle's face found no point (the incident face clipped away): the shape's vertices behind its plane and
 * inside its side planes. On smooth terrain two vertices can be as deep, each under the other's triangle, so each
 * triangle's incident face is the other vertex's and neither finds a point (STE-3343, 2026-12-04).
 */
fn polyTriVertices(P: GeoPoly, tv: array<vec3f, 3>, nf: vec3f, tri: u32, S: ptr<function, PolySlots>) {
  var cs = tv;
  var side: array<vec4f, 3>;
  for (var k = 0u; k < 3u; k++) {
    let o = cs[k];
    var m = normalize(cross(cs[(k + 1u) % 3u] - o, nf));
    if (dot(m, cs[(k + 2u) % 3u] - o) > 0.0) { m = -m; }
    side[k] = vec4f(m, dot(m, o));
  }
  let off = dot(cs[0], nf);
  var slot = 0xffffffffu;
  var used = 0u;
  for (var v = 0u; v < P.nv; v++) {
    let p = polyVertex(P, v);
    let dist = dot(p, nf) - off;
    if (dist > POLY_PLANE_EPSILON) { continue; }
    var inside = true;
    for (var k = 0u; k < 3u; k++) { if (dot(side[k].xyz, p) - side[k].w > POLY_PLANE_EPSILON) { inside = false; } }
    if (!inside) { continue; }
    if (slot == 0xffffffffu) { slot = polySlotOf(S, nf); }
    polyPoint(S, slot, nf, (*S).triWorld, p, p - nf * dist, (tri << GEOMETRY_KEY_SHIFT) | polyTriKey(true, v, &used));
  }
}

/** The shape's face as reference: the triangle clipped by the face's side planes. */
fn polyShapeFace(P: GeoPoly, tv: array<vec3f, 3>, face: u32, tri: u32, S: ptr<function, PolySlots>) -> bool {
  let plane = polyPlane(P, face);
  let nl = plane.xyz;
  var poly: array<vec3f, POLY_CLIP>;
  poly[0] = tv[0];
  poly[1] = tv[1];
  poly[2] = tv[2];
  var n = 3u;
  let k = polyFaceCount(P, face);
  var centre = vec3f(0.0);
  for (var j = 0u; j < k; j++) { centre += polyVertex(P, polyFaceVert(P, face, j)); }
  centre /= f32(k);
  for (var j = 0u; j < k && n > 0u; j++) {
    let v0 = polyVertex(P, polyFaceVert(P, face, j));
    let v1 = polyVertex(P, polyFaceVert(P, face, (j + 1u) % k));
    var s = cross(v1 - v0, nl);
    let l = length(s);
    if (l < POLY_AXIS_EPSILON) { continue; }
    s /= l;
    if (dot(s, centre - v0) > 0.0) { s = -s; }
    n = polyClip(&poly, n, s, dot(s, v0));
  }
  var slot = 0xffffffffu;
  for (var i = 0u; i < n; i++) {
    let dist = dot(nl, poly[i]) - plane.w;
    if (dist > POLY_PLANE_EPSILON) { continue; }
    if (slot == 0xffffffffu) { slot = polySlotOf(S, -nl); }
    polyPoint(S, slot, -nl, vec3f(0.0), poly[i] - nl * dist, poly[i], (tri << GEOMETRY_KEY_SHIFT) | (POLY_SHAPE_FACE + min(i, 13u)));
  }
  return slot != 0xffffffffu;
}

/** An edge pair: the closest points of the shape's edge e and the triangle's edge j; nE from the shape outwards. */
fn polyEdgeContact(P: GeoPoly, tv: array<vec3f, 3>, e: u32, j: u32, nE: vec3f, tri: u32, S: ptr<function, PolySlots>) {
  var cs = tv;
  let E = polyEdge(P, e);
  let p0 = polyVertex(P, E.x);
  let d1 = polyVertex(P, E.y) - p0;
  let q0 = cs[j];
  let d2 = cs[(j + 1u) % 3u] - q0;
  let r = p0 - q0;
  let a = dot(d1, d1);
  let ee = dot(d2, d2);
  let f = dot(d2, r);
  let c = dot(d1, r);
  let b = dot(d1, d2);
  let denom = a * ee - b * b;
  var s = 0.0;
  if (abs(denom) > POLY_AXIS_EPSILON * a * ee) { s = clamp((b * f - c * ee) / denom, 0.0, 1.0); }
  var t = (b * s + f) / max(ee, POLY_AXIS_EPSILON);
  if (t < 0.0) { t = 0.0; s = clamp(-c / max(a, POLY_AXIS_EPSILON), 0.0, 1.0); }
  else if (t > 1.0) { t = 1.0; s = clamp((b - c) / max(a, POLY_AXIS_EPSILON), 0.0, 1.0); }
  let slot = polySlotOf(S, -nE);
  polyPoint(S, slot, -nE, vec3f(0.0), p0 + d1 * s, q0 + d2 * t, (tri << GEOMETRY_KEY_SHIFT) | POLY_EDGE);
}

/** A box or hull (P, shape frame, centre at the origin) against triangle (a, b, c) in its frame (see the file's comment). */
fn polyTriangle(P: GeoPoly, a: vec3f, b: vec3f, c: vec3f, flags: u32, meshDouble: bool, thickness: f32, tri: u32, S: ptr<function, PolySlots>) {
  let cr = cross(b - a, c - a);
  let len = length(cr);
  if (!(len > 0.0)) { return; }
  var nf = cr / len;
  // The centre's height over the plane
  var s = -dot(a, nf);
  if ((meshDouble || (flags & TRI_DOUBLE_SIDED) != 0u) && s < 0.0) {
    nf = -nf;
    s = -s;
    (*S).triWorld = -(*S).triWorld;
  }
  if (s < -thickness) { return; }
  var tv = array<vec3f, 3>(a, b, c);
  if (s < 0.0 && !(*S).again) { polyBeside(S, tv, nf, flags); }
  let beside = s < 0.0 && (*S).again && polyIsBeside(S, nf);
  // The triangle's normal: the shape's lowest vertex
  var low = 3.4e38;
  var deepest = 0u;
  for (var v = 0u; v < P.nv; v++) {
    let d = dot(polyVertex(P, v), nf);
    if (d < low) { low = d; deepest = v; }
  }
  let triSep = low - dot(a, nf);
  if (triSep > 0.0) { return; }
  // The shape's faces: the triangle's lowest corner. Every face separates; the contact's normal only from those
  // that push the shape towards the triangle's front (one-sided: a shape whose centre is a little behind it is
  // pushed out through the front, never deeper)
  var faceSep = -3.4e38;
  var face = 0u;
  var leastSep = -3.4e38;
  for (var f = 0u; f < P.nf; f++) {
    let pl = polyPlane(P, f);
    let sep = min(min(dot(a, pl.xyz), dot(b, pl.xyz)), dot(c, pl.xyz)) - pl.w;
    if (sep > 0.0) { return; }
    leastSep = max(leastSep, sep);
    if (sep > faceSep && dot(pl.xyz, nf) < POLY_FRONT) { faceSep = sep; face = f; }
  }
  // Edge pairs: the shape's edges against the triangle's edges, where the Gauss-map arcs cross. Every edge can
  // separate (else a shape clear of the triangle across an inactive edge makes a ghost contact); only the active
  // ones are contact features
  var edgeSep = -3.4e38;
  var edgeValid = false;
  var edgeShape = 0u;
  var edgeTri = 0u;
  var edgeN = vec3f(0.0);
  for (var j = 0u; j < 3u; j++) {
    let activeEdge = (flags & (TRI_ACTIVE_EDGE_0 << j)) != 0u;
    let o = tv[j];
    let e = tv[(j + 1u) % 3u] - o;
    var out = cross(e, nf);
    if (dot(out, tv[(j + 2u) % 3u] - o) > 0.0) { out = -out; }
    for (var i = 0u; i < P.ne; i++) {
      let E = polyEdge(P, i);
      let na = polyPlane(P, E.z).xyz;
      let nb = polyPlane(P, E.w).xyz;
      let da = dot(na, e);
      let db = dot(nb, e);
      if (!(da * db < 0.0)) { continue; }
      // Where the shape's arc crosses the plane normal to the edge; it must be on the negated triangle arc
      let x = na * abs(db) + nb * abs(da);
      if (!(dot(x, out) < 0.0)) { continue; }
      let pa = polyVertex(P, E.x);
      let de = polyVertex(P, E.y) - pa;
      var n = cross(de, e);
      let l = length(n);
      // Parallel edges: the faces' normals cover the axis
      if (l < 1.0e-5 * length(de) * length(e)) { continue; }
      n /= l;
      if (dot(n, x) < 0.0) { n = -n; }
      let sep = dot(n, o - pa);
      if (sep > 0.0) { return; }
      if (activeEdge && dot(n, nf) < POLY_FRONT && sep > edgeSep) { edgeSep = sep; edgeValid = true; edgeShape = i; edgeTri = j; edgeN = n; }
    }
  }
  // The triangle's face unless the shape's separates clearly more and rests on an active edge or vertex
  let bias = (params.flags & FLAG_FACE_BIAS) != 0u;
  var shapeFace = select(0.95 * faceSep > triSep + 0.01, faceSep > 0.95 * triSep + 0.01, bias);
  if (shapeFace) {
    let nl = polyPlane(P, face).xyz;
    let ds = vec3f(dot(a, nl), dot(b, nl), dot(c, nl));
    let lo = min(min(ds.x, ds.y), ds.z);
    let at = ds <= vec3f(lo + POLY_SUPPORT_TIE);
    let count = u32(at.x) + u32(at.y) + u32(at.z);
    if (count == 1u) {
      let k = select(select(2u, 1u, at.y), 0u, at.x);
      shapeFace = (flags & (TRI_ACTIVE_VERTEX_0 << k)) != 0u;
    } else if (count == 2u) {
      // The edge between the two: the one after the corner left out
      let missing = select(select(2u, 1u, !at.y), 0u, !at.x);
      shapeFace = (flags & (TRI_ACTIVE_EDGE_0 << ((missing + 1u) % 3u))) != 0u;
    }
  }
  if (beside) {
    // The next face holds it. This one's edge still may (a sheet's lip has no next face), when about the least overlap
    let edgeRef = select(-3.4e38, edgeSep, edgeValid);
    let shapeRef = select(-3.4e38, faceSep, shapeFace);
    if (max(edgeRef, shapeRef) < leastSep - 0.01) { return; }
    if (edgeRef > shapeRef) { polyEdgeContact(P, tv, edgeShape, edgeTri, edgeN, tri, S); } else { _ = polyShapeFace(P, tv, face, tri, S); }
    return;
  }
  let faceRef = select(triSep, faceSep, shapeFace);
  var edgeWins = edgeValid && 0.95 * edgeSep > faceRef + 0.01;
  if (bias) { edgeWins = edgeValid && edgeSep > 0.95 * faceRef + 0.01; }
  if (edgeWins) {
    polyEdgeContact(P, tv, edgeShape, edgeTri, edgeN, tri, S);
    return;
  }
  var made = false;
  if (shapeFace) { made = polyShapeFace(P, tv, face, tri, S); } else { made = polyTriFace(P, tv, nf, deepest, tri, S); }
  // A face with no point: the edge pair, only when its axis separates at least as much (else the shape's part over
  // the triangle is clear of it, and its neighbours hold the contact); else the triangle's face takes the shape's
  // vertices behind it and over it
  if (!made && edgeValid && edgeSep >= faceRef) { polyEdgeContact(P, tv, edgeShape, edgeTri, edgeN, tri, S); }
  else if (!made && !shapeFace) { polyTriVertices(P, tv, nf, tri, S); }
}

${rolling ? TREAD_TRIANGLE_WGSL : ''}${polyContactsText(heightfields, false, false, rolling)}`;

// STE-4471. Work in the wheel's principal frame. The circular support line runs along y.
// Clip by all three sides in projection, including shared edges. A cell diagonal must
// partition the line, never give a second pair of friction rows.
const TREAD_TRIANGLE_WGSL = /* wgsl */ `
// At a convex crest, the support line can miss both faces. Keep the closest
// radial point on the edges inside the two cap planes. Only use it if no face
// supports the tire, so an interior diagonal can never act as a speed bump.
struct TreadEdge {
  hit: bool, covered: bool,
  radial: vec2f, lo: vec3f, hi: vec3f, keys: vec2u,
}

fn treadReaches(p: vec2f, r2: f32, sweep: vec2f) -> bool {
  if (dot(p, p) <= r2) { return true; }
  // A speculative edge must actually enter the swept circle.
  let along = dot(p, sweep);
  if (along <= 0.0) { return false; }
  let closest = p - sweep * min(along / dot(sweep, sweep), 1.0);
  return dot(closest, closest) <= r2;
}

fn treadEdges(h: vec3f, tv: array<vec3f, 3>, n: vec3f, tri: u32, sweep: vec2f, ridge: ptr<function, TreadEdge>) {
  if ((*ridge).covered) { return; }
  let r2 = h.x * h.x;
  for (var i = 0u; i < 3u; i++) {
    let a = tv[i];
    let b = tv[(i + 1u) % 3u];
    if (min(a.y, b.y) > h.y || max(a.y, b.y) < -h.y) { continue; }
    let e = b - a;
    var interval = vec2f(0.0, 1.0);
    if (e.y != 0.0) {
      let t = (vec2f(-h.y, h.y) - a.y) / e.y;
      interval = clamp(vec2f(min(t.x, t.y), max(t.x, t.y)), vec2f(0.0), vec2f(1.0));
    }
    let l2 = dot(e.xz, e.xz);
    var t = interval.x;
    if (l2 > 0.0) { t = clamp(-dot(a.xz, e.xz) / l2, interval.x, interval.y); }
    var lo = a + e * t;
    var hi = lo;
    let p = lo.xz;
    let d2 = dot(p, p);
    if (d2 <= 1e-12 * r2 || dot(p, n.xz) >= 0.0 || !treadReaches(p, r2, sweep)) { continue; }
    // A nearly parallel crest can carry both ends. A tiny steering angle must
    // not move the whole load to one side. Test each end at its actual height.
    if (e.y * e.y >= GEOMETRY_MERGE_COS * GEOMETRY_MERGE_COS * dot(e, e)) {
      let ends = select(interval.yx, interval, e.y >= 0.0);
      let l = a + e * ends.x;
      let u = a + e * ends.y;
      if (treadReaches(l.xz, r2, sweep)) { lo = l; }
      if (treadReaches(u.xz, r2, sweep)) { hi = u; }
    }
    let key = SDF_ROLLING_BIT | (tri << GEOMETRY_KEY_SHIFT) | (GEOMETRY_EDGE_0 + i);
    let old = (*ridge).radial;
    let eps = 1e-5 * h.x;
    if ((*ridge).hit && (length(p - old) <= eps || length(lo - (*ridge).hi) <= eps || length(hi - (*ridge).lo) <= eps)) {
      if (lo.y < (*ridge).lo.y) { (*ridge).lo = lo; (*ridge).keys.x = key; }
      if (hi.y > (*ridge).hi.y) { (*ridge).hi = hi; (*ridge).keys.y = key; }
      if (d2 < dot(old, old)) { (*ridge).radial = p; }
    } else if (!(*ridge).hit || d2 < dot(old, old)) {
      (*ridge).hit = true;
      (*ridge).radial = p;
      (*ridge).lo = lo;
      (*ridge).hi = hi;
      (*ridge).keys = vec2u(key);
    }
  }
}

fn treadEdgePoints(radius: f32, ridge: TreadEdge, S: ptr<function, PolySlots>) {
  for (var end = 0u; end < 2u; end++) {
    let w = select(ridge.lo, ridge.hi, end != 0u);
    let n = -normalize(vec3f(w.x, 0.0, w.z));
    let q = vec3f(0.0, w.y, 0.0) - radius * n;
    polyPoint(S, polySlotOf(S, n), n, vec3f(0.0), q, w, ridge.keys[end]);
  }
}

fn treadTriangle(h: vec3f, a: vec3f, b: vec3f, c: vec3f, winding: vec3f, twoSided: bool,
                 tri: u32, ridge: ptr<function, TreadEdge>, S: ptr<function, PolySlots>) -> bool {
  let back = dot(a, winding) > 0.0;
  // Caps and deep overlaps behind one-sided faces keep the polygon test.
  if (winding.y * winding.y >= 0.5 || (back && !twoSided)) { return false; }
  let n = select(winding, -winding, back);
  let radial = -h.x * normalize(vec3f(n.x, 0.0, n.z));
  let gap = dot(radial - a, n);
  let sep = gap - h.y * abs(n.y);
  let pad = 0.0;
  let shift = vec3f(0.0);
  let sweep = vec2f(0.0);
  if (sep > pad) { return true; }
  var lo = -h.y;
  var hi = h.y;
  let tv = array<vec3f, 3>(a, b, c);
  for (var i = 0u; i < 3u; i++) {
    let side = cross(winding, tv[(i + 1u) % 3u] - tv[i]);
    let f = dot(side, radial - tv[i] - shift);
    if (side.y > 0.0) { lo = max(lo, -f / side.y); }
    else if (side.y < 0.0) { hi = min(hi, -f / side.y); }
    else if (f < 0.0) { lo = h.y; hi = -h.y; break; }
  }
  if (lo > hi || gap + min(n.y * lo, n.y * hi) > pad) {
    treadEdges(h, tv, n, tri, sweep, ridge);
    return true;
  }
  let nw = select((*S).triWorld, -(*S).triWorld, back);
  for (var end = 0u; end < 2u; end++) {
    let y = select(lo, hi, end != 0u);
    let d = gap + n.y * y;
    if (d > pad) { continue; }
    let q = radial + vec3f(0.0, y, 0.0);
    let slot = polySlotOf(S, n);
    polyPoint(S, slot, n, nw, q, q - d * n, (tri << GEOMETRY_KEY_SHIFT) | GEOMETRY_FACE | SDF_ROLLING_BIT);
    (*ridge).covered = true;
  }
  return true;
}
`;
