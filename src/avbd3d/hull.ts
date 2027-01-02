// Convex hulls for the GPU solver's hull shape (GPU-only, like spheres: ../shapes.ts). A hull is
// built once on the CPU from a point set: the convex hull (incremental, triangles merged into
// planar polygon faces), its edges with the two faces each separates (the narrowphase's Gauss-map
// test), and its mass properties. Vertices are stored in the hull's principal frame, centred on
// its centre of mass, since the solver keeps a body's inertia as three principal moments.

export interface HullFace {
  /** Outward unit normal and plane offset (n·x = d), principal frame. */
  normal: [number, number, number];
  d: number;
  /** Vertex indices, counter-clockwise seen from outside. */
  verts: number[];
}

export interface HullShape {
  /** Vertices, principal frame (x, y, z per vertex). */
  vertices: Float32Array;
  faces: HullFace[];
  /** Edges: vertex a, vertex b, the face on each side (face with a→b, face with b→a). */
  edges: Array<[number, number, number, number]>;
  /** Volume, and principal moments of inertia per unit density. */
  volume: number;
  moments: [number, number, number];
  /** Full widths in the principal frame, including the circular tread of a rolling cylinder. */
  size: [number, number, number];
  /** Smooth tread on convex supports, meshes and heightfields, local y axle and radius size[0] / 2. Set by cylinderHull. */
  readonly rollingCylinder?: true;
  /** Distance of the farthest vertex from the centre of mass. */
  radius: number;
  /** Where the principal frame sits in the input points' frame: centre of mass and rotation (x, y, z, w). */
  center: [number, number, number];
  rotation: [number, number, number, number];
}

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.sqrt(dot(a, a));

interface Tri {
  v: V3;
  n: V3;
  d: number;
}

/**
 * Most vertices a hull keeps (bigger ones are simplified: see `convexHull`). The GPU narrowphase
 * costs faces × vertices and edges × edges per touching pair, in one thread, and its contact feature
 * keys hold face and point indices in 8 bits; 32 vertices means at most 60 faces and 90 edges (a
 * fracture piece has 10-30 vertices).
 */
export const MAX_HULL_VERTICES = 32;

/**
 * The convex hull of xyz points and its mass properties, or null when the points span no volume
 * (fewer than four, or all on a plane or line). Points closer together than 1e-5 of the extent
 * or 1e-7 of the largest absolute coordinate count as one. A hull of more than `maxVertices`
 * vertices (4 to MAX_HULL_VERTICES, the default) is replaced by the hull of that many of them,
 * spread out (farthest-point sampling): slightly smaller, much cheaper to collide.
 */
export function convexHull(points: ArrayLike<number>, maxVertices = MAX_HULL_VERTICES): HullShape | null {
  return simplifiedHull(points, maxVertices)?.hull ?? null;
}

/**
 * `convexHull` with what its simplification started from: the full hull's vertex count and volume
 * (the hull returned is inside the full one, since it is the hull of some of its vertices).
 */
export function simplifiedHull(points: ArrayLike<number>, maxVertices = MAX_HULL_VERTICES): { hull: HullShape; full: { vertices: number; volume: number } } | null {
  if (!Number.isInteger(maxVertices) || maxVertices < 4 || maxVertices > MAX_HULL_VERTICES) throw new RangeError(`convexHull: maxVertices must be a whole number from 4 to ${MAX_HULL_VERTICES}`);
  const full = buildHull(points);
  if (!full) return null;
  const info = { vertices: full.vertices.length / 3, volume: full.volume };
  if (info.vertices <= maxVertices) return { hull: full, full: info };
  let hull = buildHull(spreadVertices(full, maxVertices));
  // A small budget's spread vertices can lie on one plane (4 corners of a box): swap the last for the
  // full hull's vertex farthest off the plane of the first three. Never at the default budget.
  if (!hull && maxVertices < MAX_HULL_VERTICES) {
    const kept = spreadVertices(full, maxVertices - 1);
    const a: V3 = [kept[0], kept[1], kept[2]];
    const n = cross(sub([kept[3], kept[4], kept[5]], a), sub([kept[6], kept[7], kept[8]], a));
    const all = spreadVertices(full, 1, true);
    let far = 0;
    let best = -1;
    for (let i = 0; i < all.length; i += 3) {
      const d = Math.abs(dot(n, sub([all[i], all[i + 1], all[i + 2]], a)));
      if (d > best) { best = d; far = i; }
    }
    hull = buildHull([...kept, all[far], all[far + 1], all[far + 2]]);
  }
  return hull ? { hull, full: info } : null;
}

/** `count` of a hull's vertices, spread out, in the input points' frame (`every`: all of them, in their own order). */
function spreadVertices(h: HullShape, count: number, every = false): number[] {
  const [x, y, z, w] = h.rotation;
  const back = (v: V3): V3 => {
    const t: V3 = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]) + h.center[0], v[1] + w * t[1] + (z * t[0] - x * t[2]) + h.center[1], v[2] + w * t[2] + (x * t[1] - y * t[0]) + h.center[2]];
  };
  const verts: V3[] = [];
  for (let i = 0; i < h.vertices.length; i += 3) verts.push(back([h.vertices[i], h.vertices[i + 1], h.vertices[i + 2]]));
  if (every) return verts.flat();
  // Farthest-point sampling from the vertex farthest from the centre of mass
  let first = 0;
  verts.forEach((v, i) => { if (len(sub(v, h.center)) > len(sub(verts[first], h.center))) first = i; });
  const chosen = [first];
  const dist = verts.map((v) => len(sub(v, verts[first])));
  while (chosen.length < count) {
    let far = 0;
    dist.forEach((d, i) => { if (d > dist[far]) far = i; });
    chosen.push(far);
    verts.forEach((v, i) => { dist[i] = Math.min(dist[i], len(sub(v, verts[far]))); });
  }
  return chosen.flatMap((i) => verts[i]);
}

function buildHull(points: ArrayLike<number>): HullShape | null {
  // Tolerances relative to the points' extent and their distance from the origin (rounding)
  const lo: V3 = [Infinity, Infinity, Infinity];
  const hi: V3 = [-Infinity, -Infinity, -Infinity];
  let magnitude = 0;
  for (let i = 0; i + 2 < points.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], points[i + k]);
      hi[k] = Math.max(hi[k], points[i + k]);
      magnitude = Math.max(magnitude, Math.abs(points[i + k]));
    }
  }
  const extent = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(extent > 0 && extent < Infinity)) return null;
  // Plane tolerance: above the rounding of f32 coordinates (points on one flat face of a mesh are
  // off its plane by that much), far below any feature
  const tol = Math.max(extent, magnitude) * 1e-7;
  // Weld nearly coincident fracture corners relative to the extent. Multiplying the
  // f32 rounding allowance by 100 too can weld opposite faces of a distant thin plate.
  const weld = Math.max(extent * 1e-5, tol);
  const cells = new Map<string, V3[]>();
  const cellKey = (x: number, y: number, z: number) => `${x},${y},${z}`;
  const p: V3[] = [];
  for (let i = 0; i + 2 < points.length; i += 3) {
    const v: V3 = [points[i], points[i + 1], points[i + 2]];
    const c = v.map((x) => Math.floor(x / weld));
    let near = false;
    for (let dx = -1; dx <= 1 && !near; dx++) {
      for (let dy = -1; dy <= 1 && !near; dy++) {
        for (let dz = -1; dz <= 1 && !near; dz++) near = !!cells.get(cellKey(c[0] + dx, c[1] + dy, c[2] + dz))?.some((u) => len(sub(u, v)) <= weld);
      }
    }
    if (near) continue;
    const key = cellKey(c[0], c[1], c[2]);
    cells.set(key, [...(cells.get(key) ?? []), v]);
    p.push(v);
  }
  if (p.length < 4) return null;

  // Initial tetrahedron from extreme points
  let i0 = 0;
  for (let i = 1; i < p.length; i++) if (p[i][0] < p[i0][0]) i0 = i;
  let i1 = -1;
  let best = 0;
  for (let i = 0; i < p.length; i++) {
    const d = len(sub(p[i], p[i0]));
    if (d > best) { best = d; i1 = i; }
  }
  if (i1 < 0 || best < tol) return null;
  let i2 = -1;
  best = 0;
  const e01 = sub(p[i1], p[i0]);
  for (let i = 0; i < p.length; i++) {
    const d = len(cross(e01, sub(p[i], p[i0])));
    if (d > best) { best = d; i2 = i; }
  }
  if (i2 < 0 || best < tol * len(e01)) return null;
  const n012 = cross(e01, sub(p[i2], p[i0]));
  let i3 = -1;
  best = 0;
  for (let i = 0; i < p.length; i++) {
    const d = Math.abs(dot(n012, sub(p[i], p[i0])));
    if (d > best) { best = d; i3 = i; }
  }
  if (i3 < 0 || best < tol * len(n012)) return null;

  let tris: Tri[] = [];
  const make = (a: number, b: number, c: number): Tri => {
    const n = cross(sub(p[b], p[a]), sub(p[c], p[a]));
    const l = len(n) || 1;
    const u: V3 = [n[0] / l, n[1] / l, n[2] / l];
    return { v: [a, b, c], n: u, d: dot(u, p[a]) };
  };
  // Orient the tetrahedron's faces outward
  const flip = dot(n012, sub(p[i3], p[i0])) > 0;
  const base = flip ? [i0, i2, i1] : [i0, i1, i2];
  tris.push(make(base[0], base[1], base[2]));
  tris.push(make(base[0], i3, base[1]));
  tris.push(make(base[1], i3, base[2]));
  tris.push(make(base[2], i3, base[0]));

  // Quickhull order: next the point farthest in front of a face, always a corner of the final hull,
  // so points on its edges and faces (most of a fracture piece's) end up inside instead of making
  // needle triangles (below). Each point keeps the face it is farthest in front of, and is tested
  // again when that face goes. A point leaves the set when visited, so each is visited once.
  const outside = new Map<number, { face: Tri; d: number }>();
  const assign = (j: number, faces: Tri[]) => {
    let face: Tri | null = null;
    let d = tol;
    for (const t of faces) {
      const e = dot(t.n, p[j]) - t.d;
      if (e > d) { face = t; d = e; }
    }
    if (face) outside.set(j, { face, d });
    else outside.delete(j);
  };
  for (let j = 0; j < p.length; j++) if (![i0, i1, i2, i3].includes(j)) assign(j, tris);
  while (outside.size) {
    let i = -1;
    let farthest = -Infinity;
    for (const [j, o] of outside) if (o.d > farthest) { farthest = o.d; i = j; }
    outside.delete(i);
    // Faces the point is clearly in front of (its own among them)
    const seeds = tris.filter((t) => dot(t.n, p[i]) - t.d > tol);
    // The visible region grows from those across neighbours the point is level with or in front
    // of: coplanar triangles of one face are then removed together (with a strict test alone, one
    // of two coplanar triangles could stay and the new fan would overlap it)
    const byEdge = new Map<string, Tri>();
    for (const t of tris) for (let k = 0; k < 3; k++) byEdge.set(`${t.v[k]},${t.v[(k + 1) % 3]}`, t);
    const region = new Set<Tri>(seeds);
    const queue = [...seeds];
    while (queue.length) {
      const t = queue.pop()!;
      for (let k = 0; k < 3; k++) {
        const u = byEdge.get(`${t.v[(k + 1) % 3]},${t.v[k]}`);
        if (u && !region.has(u) && dot(u.n, p[i]) - u.d > -tol) { region.add(u); queue.push(u); }
      }
    }
    // Horizon: directed edges of visible faces whose reverse is on a face that stays
    const horizonOf = () => {
      const onVisible = new Set<string>();
      for (const t of region) for (let k = 0; k < 3; k++) onVisible.add(`${t.v[k]},${t.v[(k + 1) % 3]}`);
      const horizon: Array<[number, number]> = [];
      for (const t of region) {
        for (let k = 0; k < 3; k++) {
          const a = t.v[k];
          const b = t.v[(k + 1) % 3];
          if (!onVisible.has(`${b},${a}`)) horizon.push([a, b]);
        }
      }
      return horizon;
    };
    // The new fan must leave a closed convex surface. A point nearly in line with a horizon edge, or
    // nearly on a horizon vertex, makes a needle triangle there, whose normal magnifies the plane
    // tolerance into a fold (vertices well in front of it); left in, later points see split visible
    // regions, their fans pinch and repeat edges, and the triangle list grows without bound. The
    // needle's neighbour across the horizon is then nearly level with the point: take it into the
    // region and try again. Each try adds a face, so this ends; if no fan closes convexly, the point
    // is skipped (it is then just outside the hull).
    let fan: Tri[] = [];
    let ok = false;
    for (let tries = 0; tries <= tris.length && !ok; tries++) {
      const horizon = horizonOf();
      fan = horizon.map(([a, b]) => make(a, b, i));
      const bad = foldOf(horizon, fan, tris.filter((t) => !region.has(t)), p, 10 * tol);
      ok = bad < 0;
      if (!ok) {
        const u = bad < horizon.length ? byEdge.get(`${horizon[bad][1]},${horizon[bad][0]}`) : undefined;
        if (!u || region.has(u) || dot(u.n, p[i]) - u.d < -10 * tol) break;
        region.add(u);
      }
    }
    if (!ok) continue;
    tris = [...tris.filter((t) => !region.has(t)), ...fan];
    if (tris.length > 2 * p.length) return null; // unreachable: a closed convex triangulation
    for (const [j, o] of outside) if (region.has(o.face)) assign(j, tris);
  }

  return mergeTriangles(p.flat(), tris.flatMap((t) => t.v));
}

/**
 * Where the fan of triangles `fan` over the horizon `horizon` (one per directed edge), with the
 * triangles `kept`, fails to be a closed convex surface: -1 if it is one, else the first fan triangle
 * that is degenerate or has a vertex in front of it, or horizon.length if the horizon isn't one
 * simple loop.
 */
function foldOf(horizon: Array<[number, number]>, fan: Tri[], kept: Tri[], p: V3[], tol: number): number {
  const next = new Map<number, number>();
  for (const [a, b] of horizon) {
    if (next.has(a)) return horizon.length;
    next.set(a, b);
  }
  if (!horizon.length) return horizon.length;
  const start = horizon[0][0];
  let steps = 0;
  for (let v: number | undefined = start; steps === 0 || v !== start; steps++) {
    v = next.get(v!);
    if (v === undefined || steps >= horizon.length) return horizon.length;
  }
  if (steps !== horizon.length) return horizon.length;
  const verts = new Set<number>();
  for (const t of kept) for (const v of t.v) verts.add(v);
  return fan.findIndex((t) => {
    if (!(len(cross(sub(p[t.v[1]], p[t.v[0]]), sub(p[t.v[2]], p[t.v[0]]))) > 0)) return true;
    for (const v of verts) if (dot(t.n, p[v]) - t.d > tol) return true;
    return false;
  });
}

/**
 * A hull from a closed, outward-wound triangulation of a convex point set (e.g. three.js's
 * ConvexHull, or `convexHull` above): coplanar neighbouring triangles merged into polygon faces,
 * the edges with their two faces, and the mass properties. Null when the triangles don't close up
 * (every edge on exactly two faces) or enclose no volume.
 */
export function hullFromTriangles(positions: ArrayLike<number>, indices: ArrayLike<number>): HullShape | null {
  const h = mergeTriangles(positions, indices);
  // Too many vertices for the GPU: simplify as convexHull does
  return h && h.vertices.length / 3 > MAX_HULL_VERTICES ? buildHull(spreadVertices(h, MAX_HULL_VERTICES)) : h;
}

function mergeTriangles(positions: ArrayLike<number>, indices: ArrayLike<number>): HullShape | null {
  const p: V3[] = [];
  for (let i = 0; i + 2 < positions.length; i += 3) p.push([positions[i], positions[i + 1], positions[i + 2]]);
  let scale = 0;
  for (const v of p) scale = Math.max(scale, Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]));
  const planeTol = Math.max(scale, 1e-9) * 1e-5;
  const tris: Array<{ v: V3; n: V3; d: number }> = [];
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const v: V3 = [indices[i], indices[i + 1], indices[i + 2]];
    const c = cross(sub(p[v[1]], p[v[0]]), sub(p[v[2]], p[v[0]]));
    const l = len(c);
    if (!(l > 0)) continue;
    const n: V3 = [c[0] / l, c[1] / l, c[2] / l];
    tris.push({ v, n, d: dot(n, p[v[0]]) });
  }

  // Faces: regions grown from a seed triangle over neighbours on the seed's plane (a region grown
  // pair by pair could bend along a curved surface into a face that isn't flat)
  const edgeTri = new Map<string, number>();
  tris.forEach((t, k) => {
    for (let j = 0; j < 3; j++) edgeTri.set(`${t.v[j]},${t.v[(j + 1) % 3]}`, k);
  });
  const groupOf = new Array<number>(tris.length).fill(-1);
  const groups: number[][] = [];
  tris.forEach((seed, k) => {
    if (groupOf[k] >= 0) return;
    const members = [k];
    groupOf[k] = groups.length;
    for (let m = 0; m < members.length; m++) {
      const t = tris[members[m]];
      for (let j = 0; j < 3; j++) {
        const other = edgeTri.get(`${t.v[(j + 1) % 3]},${t.v[j]}`);
        if (other === undefined || groupOf[other] >= 0) continue;
        const u = tris[other];
        if (dot(seed.n, u.n) > 1 - 1e-5 && u.v.every((v) => Math.abs(dot(seed.n, p[v]) - seed.d) <= planeTol)) {
          groupOf[other] = groups.length;
          members.push(other);
        }
      }
    }
    groups.push(members);
  });

  const polys: Array<{ n: V3; verts: number[] }> = [];
  for (const members of groups) {
    const inGroup = new Set<string>();
    for (const k of members) for (let j = 0; j < 3; j++) inGroup.add(`${tris[k].v[j]},${tris[k].v[(j + 1) % 3]}`);
    const next = new Map<number, number>();
    for (const k of members) {
      for (let j = 0; j < 3; j++) {
        const a = tris[k].v[j];
        const b = tris[k].v[(j + 1) % 3];
        if (!inGroup.has(`${b},${a}`)) {
          if (next.has(a)) return null; // the region's boundary isn't one loop
          next.set(a, b);
        }
      }
    }
    // Area-weighted normal of the group
    const n: V3 = [0, 0, 0];
    for (const k of members) {
      const t = tris[k];
      const c = cross(sub(p[t.v[1]], p[t.v[0]]), sub(p[t.v[2]], p[t.v[0]]));
      n[0] += c[0]; n[1] += c[1]; n[2] += c[2];
    }
    const l = len(n) || 1;
    const start = next.keys().next().value!;
    const loop = [start];
    for (let v = next.get(start)!; v !== start && loop.length <= next.size; v = next.get(v)!) loop.push(v);
    if (loop.length !== next.size) return null;
    // Vertices where the boundary runs straight on stay: a neighbouring face may have a corner
    // there, and the two faces' edges must match (the edge list pairs them)
    polys.push({ n: [n[0] / l, n[1] / l, n[2] / l], verts: loop });
  }

  // Keep the vertices the faces use
  const index = new Map<number, number>();
  const verts: V3[] = [];
  for (const poly of polys) for (const v of poly.verts) if (!index.has(v)) { index.set(v, verts.length); verts.push(p[v]); }
  for (const poly of polys) poly.verts = poly.verts.map((v) => index.get(v)!);

  // A closed surface: every edge on exactly two faces, in opposite directions (V - E + F = 2)
  const directed = new Set<string>();
  let sides = 0;
  for (const poly of polys) poly.verts.forEach((v, k) => { directed.add(`${v},${poly.verts[(k + 1) % poly.verts.length]}`); sides++; });
  if (directed.size !== sides || ![...directed].every((e) => { const [a, b] = e.split(','); return directed.has(`${b},${a}`); })) return null;
  if (verts.length - directed.size / 2 + polys.length !== 2) return null;

  // Clamp the origin to the hull's bounds. This keeps the mass sums on the scale of
  // the hull without changing the principal frame of shapes already around zero.
  const origin: V3 = [0, 0, 0];
  for (let j = 0; j < 3; j++) {
    let lo = Infinity, hi = -Infinity;
    for (const v of verts) { lo = Math.min(lo, v[j]); hi = Math.max(hi, v[j]); }
    origin[j] = Math.max(lo, Math.min(0, hi));
    for (const v of verts) v[j] -= origin[j];
  }

  // Mass properties: signed tetrahedra from the origin over fan-triangulated faces (Blow & Binstock)
  let volume = 0;
  const com: V3 = [0, 0, 0];
  const C = [0, 0, 0, 0, 0, 0]; // covariance xx yy zz xy xz yz
  for (const poly of polys) {
    const a = verts[poly.verts[0]];
    for (let k = 1; k + 1 < poly.verts.length; k++) {
      const b = verts[poly.verts[k]];
      const c = verts[poly.verts[k + 1]];
      const det = dot(a, cross(b, c));
      volume += det / 6;
      for (let j = 0; j < 3; j++) com[j] += (det / 24) * (a[j] + b[j] + c[j]);
      const s = (i: number, j: number) => (det / 120) * (a[i] * a[j] + b[i] * b[j] + c[i] * c[j] + (a[i] + b[i] + c[i]) * (a[j] + b[j] + c[j]));
      C[0] += s(0, 0); C[1] += s(1, 1); C[2] += s(2, 2); C[3] += s(0, 1); C[4] += s(0, 2); C[5] += s(1, 2);
    }
  }
  if (!(volume > 0)) return null;
  for (let j = 0; j < 3; j++) com[j] /= volume;
  // Covariance about the centre of mass, then the inertia tensor (per unit density)
  C[0] -= volume * com[0] * com[0]; C[1] -= volume * com[1] * com[1]; C[2] -= volume * com[2] * com[2];
  C[3] -= volume * com[0] * com[1]; C[4] -= volume * com[0] * com[2]; C[5] -= volume * com[1] * com[2];
  const tr = C[0] + C[1] + C[2];
  const I = [[tr - C[0], -C[3], -C[4]], [-C[3], tr - C[1], -C[5]], [-C[4], -C[5], tr - C[2]]];
  const { values, vectors } = eigenSymmetric(I);

  // Principal frame: columns of `vectors` (right-handed); local = Rᵀ(x - com)
  const R = vectors;
  const toLocal = (v: V3): V3 => {
    const d = sub(v, com);
    return [R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2], R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2], R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2]];
  };
  const local = verts.map(toLocal);
  const vertices = new Float32Array(local.flat());
  const faces: HullFace[] = polys.map((poly) => {
    const n = poly.n;
    const nl: V3 = [R[0][0] * n[0] + R[1][0] * n[1] + R[2][0] * n[2], R[0][1] * n[0] + R[1][1] * n[1] + R[2][1] * n[2], R[0][2] * n[0] + R[1][2] * n[1] + R[2][2] * n[2]];
    let d = -Infinity;
    for (const v of poly.verts) d = Math.max(d, dot(nl, local[v]));
    return { normal: nl, d, verts: poly.verts };
  });
  const faceOf = new Map<string, number>();
  faces.forEach((f, k) => f.verts.forEach((v, j) => faceOf.set(`${v},${f.verts[(j + 1) % f.verts.length]}`, k)));
  const edges: Array<[number, number, number, number]> = [];
  faces.forEach((f, k) =>
    f.verts.forEach((a, j) => {
      const b = f.verts[(j + 1) % f.verts.length];
      const other = faceOf.get(`${b},${a}`);
      if (a < b && other !== undefined) edges.push([a, b, k, other]);
    }),
  );
  const size: V3 = [0, 0, 0];
  let radius = 0;
  for (const v of local) {
    for (let j = 0; j < 3; j++) size[j] = Math.max(size[j], 2 * Math.abs(v[j]));
    radius = Math.max(radius, len(v));
  }
  for (let j = 0; j < 3; j++) com[j] += origin[j];
  return { vertices, faces, edges, volume, moments: [values[0], values[1], values[2]], size, radius, center: com, rotation: quatFromBasis(R) };
}

/** Eigenvalues and eigenvectors (columns, right-handed) of a symmetric 3×3 matrix, by Jacobi rotations. */
export function eigenSymmetric(m: number[][]): { values: V3; vectors: number[][] } {
  const a = m.map((r) => [...r]);
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    const off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2;
    if (off < 1e-30 * (a[0][0] ** 2 + a[1][1] ** 2 + a[2][2] ** 2 + 1e-300)) break;
    for (let p = 0; p < 3; p++) {
      for (let q = p + 1; q < 3; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 3; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < 3; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < 3; k++) {
          const vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  // Right-handed: third column = first × second
  const x: V3 = [v[0][0], v[1][0], v[2][0]];
  const y: V3 = [v[0][1], v[1][1], v[2][1]];
  const z = cross(x, y);
  const vectors = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
  return { values: [a[0][0], a[1][1], a[2][2]], vectors };
}

/** Quaternion (x, y, z, w) of a rotation matrix given as rows. */
export function quatFromBasis(m: number[][]): [number, number, number, number] {
  const tr = m[0][0] + m[1][1] + m[2][2];
  let x: number, y: number, z: number, w: number;
  if (tr > 0) {
    const s = 0.5 / Math.sqrt(tr + 1);
    w = 0.25 / s; x = (m[2][1] - m[1][2]) * s; y = (m[0][2] - m[2][0]) * s; z = (m[1][0] - m[0][1]) * s;
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const s = 2 * Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]);
    w = (m[2][1] - m[1][2]) / s; x = 0.25 * s; y = (m[0][1] + m[1][0]) / s; z = (m[0][2] + m[2][0]) / s;
  } else if (m[1][1] > m[2][2]) {
    const s = 2 * Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]);
    w = (m[0][2] - m[2][0]) / s; x = (m[0][1] + m[1][0]) / s; y = 0.25 * s; z = (m[1][2] + m[2][1]) / s;
  } else {
    const s = 2 * Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]);
    w = (m[1][0] - m[0][1]) / s; x = (m[0][2] + m[2][0]) / s; y = (m[1][2] + m[2][1]) / s; z = 0.25 * s;
  }
  const l = Math.hypot(x, y, z, w);
  return [x / l, y / l, z / l, w / l];
}

/** Most sides a cylinder hull's ring can have: two rings of 16 are MAX_HULL_VERTICES. */
export const MAX_CYLINDER_SEGMENTS = MAX_HULL_VERTICES / 2;
/** Most sides a cone hull's base can have: the base ring and the apex are MAX_HULL_VERTICES. */
export const MAX_CONE_SEGMENTS = MAX_HULL_VERTICES - 1;
/** Sides of a cylinder's or cone's ring when none are given. */
export const DEFAULT_ROUND_SEGMENTS = 16;

/**
 * @internal Exact bounds in a compound's principal frame. An inscribed prism
 * misses the tread between vertices, particularly on an off-centre wheel.
 * A disk projects by r sin(angle to its axle). Its farthest point is on the
 * more distant cap, one radius beyond the radial offset of its centre.
 */
export function cylinderBounds(size: ArrayLike<number>, axis: ArrayLike<number>, p: ArrayLike<number>) {
  const r = size[0] / 2, h = size[1] / 2;
  const half = [0, 1, 2].map(i => h * Math.abs(axis[i]) + r * Math.hypot(axis[(i + 1) % 3], axis[(i + 2) % 3]));
  const axial = Math.abs(p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2]);
  const radial = Math.hypot(p[1] * axis[2] - p[2] * axis[1], p[2] * axis[0] - p[0] * axis[2], p[0] * axis[1] - p[1] * axis[0]);
  return { half, radius: Math.hypot(axial + h, radial + r) };
}

/**
 * A faceted cylinder (STE-3288): a prism on a regular `segments`-gon (3 to MAX_CYLINDER_SEGMENTS, default 16)
 * inscribed in a circle of `radius`, along its local y from -halfHeight to +halfHeight. The ring's vertices are at
 * (radius sin θ, y, radius cos θ), θ = 2πk/segments, as three.js CylinderGeometry places them. Mass properties are
 * the prism's own (its volume is (segments/2π) sin(2π/segments) of the round cylinder's: 2.6 % less at 16). Its frame
 * is the axis frame (`rotation` identity, `center` the origin up to round-off), so a body made from it keeps the
 * rotation it was given. With `{ rolling: true }`, use the shape as a native body or a compound hull part.
 * It rolls on boxes, convex hulls, other treads, meshes and heightfields. Flat caps and queries stay faceted.
 */
export function cylinderHull(radius: number, halfHeight: number, segments = DEFAULT_ROUND_SEGMENTS, options: { rolling?: boolean } = {}): HullShape {
  return roundShape('cylinder', radius, halfHeight, segments, 'cylinderHull', options.rolling);
}

/**
 * A faceted cone (STE-3288): a pyramid on a regular `segments`-gon (3 to MAX_CONE_SEGMENTS, default 16) inscribed
 * in a circle of `radius` at y = -halfHeight, its apex at y = +halfHeight, as three.js ConeGeometry. The ring is
 * placed as `cylinderHull`'s. Mass properties are the pyramid's own; its centre of mass is a quarter of the height
 * above the base (`center` = [0, -halfHeight / 2, 0]), where a body made from it sits, with the rotation it was given.
 */
export function coneHull(radius: number, halfHeight: number, segments = DEFAULT_ROUND_SEGMENTS): HullShape {
  return roundShape('cone', radius, halfHeight, segments, 'coneHull');
}

/** @internal cylinderHull or coneHull, its errors naming `what` (World.addCylinder, say). Inputs checked first. */
export function roundShape(kind: 'cylinder' | 'cone', radius: number, halfHeight: number, segments: number, what: string, rolling = false): HullShape {
  if (typeof rolling !== 'boolean') throw new TypeError(`${what}: rolling must be a boolean`);
  const max = kind === 'cylinder' ? MAX_CYLINDER_SEGMENTS : MAX_CONE_SEGMENTS;
  for (const [name, v] of [['radius', radius], ['halfHeight', halfHeight]] as const) {
    if (typeof v !== 'number' || !(Math.fround(v) > 0) || !Number.isFinite(Math.fround(2 * v))) throw new RangeError(`${what}: ${name} must be finite and positive (as f32), not ${String(v)}`);
  }
  if (!Number.isInteger(segments) || segments < 3 || segments > max) throw new RangeError(`${what}: segments must be a whole number from 3 to ${max} (hulls keep at most ${MAX_HULL_VERTICES} vertices), not ${String(segments)}`);
  const points = kind === 'cylinder' ? [...ring(radius, -halfHeight, segments), ...ring(radius, halfHeight, segments)] : [...ring(radius, -halfHeight, segments), 0, halfHeight, 0];
  const shape = roundHull(points, what);
  if (kind === 'cylinder' && rolling) {
    // Non-quarter rings can be narrower than the circle. Bound the entire swept tread.
    return { ...shape, size: [2 * radius, 2 * halfHeight, 2 * radius], rollingCylinder: true };
  }
  return shape;
}

function ring(radius: number, y: number, segments: number): number[] {
  const out: number[] = [];
  for (let k = 0; k < segments; k++) {
    const t = (2 * Math.PI * k) / segments;
    out.push(radius * Math.sin(t), y, radius * Math.cos(t));
  }
  return out;
}

/**
 * The hull of a round shape's points, re-expressed in their own axes. A regular polygon's in-plane moments are equal,
 * so the principal frame `buildHull` finds is turned about the axis by round-off (or anywhere, when all three moments
 * are equal); the axis frame is principal too, and keeps a body's rotation the caller's.
 */
function roundHull(points: number[], what: string): HullShape {
  const h = buildHull(points);
  if (!h) throw new RangeError(`${what}: the points span no volume (radius and halfHeight too small to resolve)`);
  const [x, y, z, w] = h.rotation;
  const turn = (v: V3): V3 => {
    const t: V3 = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
  };
  const local: V3[] = [];
  for (let i = 0; i < h.vertices.length; i += 3) local.push(turn([h.vertices[i], h.vertices[i + 1], h.vertices[i + 2]]));
  const faces: HullFace[] = h.faces.map((f) => {
    const normal = turn(f.normal);
    let d = -Infinity;
    for (const v of f.verts) d = Math.max(d, dot(normal, local[v]));
    return { normal, d, verts: f.verts };
  });
  // Moments about the axis frame's axes: column k of the turn is the principal axis k
  const axes = [turn([1, 0, 0]), turn([0, 1, 0]), turn([0, 0, 1])];
  const about = (j: number) => axes.reduce((s, a, k) => s + a[j] * a[j] * h.moments[k], 0);
  const across = (about(0) + about(2)) / 2;
  const size: V3 = [0, 0, 0];
  let radius = 0;
  for (const v of local) {
    for (let j = 0; j < 3; j++) size[j] = Math.max(size[j], 2 * Math.abs(v[j]));
    radius = Math.max(radius, len(v));
  }
  return { vertices: new Float32Array(local.flat()), faces, edges: h.edges, volume: h.volume, moments: [across, about(1), across], size, radius, center: h.center, rotation: [0, 0, 0, 1] };
}
