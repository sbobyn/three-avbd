// Mesh preparation for the collider cook (docs/MESH_INGEST_DESIGN.md §6, STE-3770): a triangle mesh as plain
// arrays, welded, with its edges counted (is it closed and consistently wound?) and, when it is, its volume, centre
// of mass and inertia tensor by signed tetrahedra (the divergence theorem). Pure functions over plain data: no World,
// no GPU, no three.js import (a BufferGeometry is read by its shape, not its class).
//
// What "closed" means here: after welding, every edge is shared by exactly two triangles that run along it in
// opposite directions. Self-intersecting or overlapping closed shells pass this test and their integrals are then
// wrong (overlaps count twice); nothing here detects them.

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];

/** A triangle mesh as plain arrays: x, y, z per vertex; three indices per triangle (omitted: every three vertices). */
export interface MeshArrays {
  positions: ArrayLike<number>;
  indices?: ArrayLike<number> | null;
}

/** What is read of a three.js BufferGeometry: its position attribute and its index. */
export interface GeometryLike {
  getAttribute(name: 'position'): { count: number; getX(i: number): number; getY(i: number): number; getZ(i: number): number } | undefined;
  getIndex(): { count: number; getX(i: number): number } | null;
}

export type CookSource = MeshArrays | GeometryLike;

const isGeometry = (s: CookSource): s is GeometryLike => typeof (s as GeometryLike).getAttribute === 'function';

/** The source's own arrays, copied (positions as f64, indices as u32 or null), checked: these are what the hash covers. */
export function sourceArrays(source: CookSource, what = 'cookCollider'): { positions: Float64Array; indices: Uint32Array | null } {
  if (!source || typeof source !== 'object') throw new TypeError(`${what}: pass { positions, indices? } or a BufferGeometry`);
  let positions: Float64Array;
  let indices: Uint32Array | null = null;
  if (isGeometry(source)) {
    const p = source.getAttribute('position');
    if (!p) throw new TypeError(`${what}: the geometry has no position attribute`);
    positions = new Float64Array(3 * p.count);
    for (let i = 0; i < p.count; i++) { positions[3 * i] = p.getX(i); positions[3 * i + 1] = p.getY(i); positions[3 * i + 2] = p.getZ(i); }
    const index = source.getIndex();
    if (index) {
      indices = new Uint32Array(index.count);
      for (let i = 0; i < index.count; i++) indices[i] = index.getX(i);
    }
  } else {
    const p = source.positions;
    if (!p || typeof p.length !== 'number') throw new TypeError(`${what}: positions must be an array of numbers`);
    positions = Float64Array.from(p as ArrayLike<number>);
    if (source.indices != null) {
      if (typeof source.indices.length !== 'number') throw new TypeError(`${what}: indices must be an array of numbers`);
      for (let i = 0; i < source.indices.length; i++) {
        const k = source.indices[i];
        if (!Number.isInteger(k) || k < 0) throw new RangeError(`${what}: indices[${i}] is not a vertex index`);
      }
      indices = Uint32Array.from(source.indices as ArrayLike<number>);
    }
  }
  if (positions.length % 3) throw new TypeError(`${what}: positions must be x, y, z per vertex (${positions.length} numbers)`);
  for (let i = 0; i < positions.length; i++) if (!Number.isFinite(positions[i])) throw new RangeError(`${what}: positions[${i}] is not a finite number`);
  const count = positions.length / 3;
  const corners = indices ? indices.length : count;
  if (corners % 3) throw new TypeError(`${what}: ${indices ? 'indices' : 'vertices'} must come three to a triangle (${corners})`);
  if (indices) for (let i = 0; i < indices.length; i++) if (indices[i] >= count) throw new RangeError(`${what}: indices[${i}] (${indices[i]}) is past the last vertex (${count - 1})`);
  if (corners < 3) throw new RangeError(`${what}: the mesh has no triangles`);
  return { positions, indices };
}

/** A welded mesh: one vertex a position, its triangles (none degenerate), and what the weld found. */
export interface WeldedMesh {
  remap: Uint32Array;
  positions: Float64Array;
  indices: Uint32Array;
  /** Vertices and triangles given. */
  sourceVertices: number;
  sourceTriangles: number;
  /** Triangles dropped: two corners welded to one, or no area. */
  degenerateTriangles: number;
  /** The corners of the vertices' bounding box, and its diagonal. */
  min: Vec3;
  max: Vec3;
  diagonal: number;
  /** The distance within which two vertices became one. */
  tolerance: number;
}

/**
 * Weld vertices closer than `tolerance` (default 1e-6 of the bounding-box diagonal: a generator's duplicated seam
 * and corner vertices, not nearby features) and drop triangles with no area. The first vertex of each cluster, in
 * the order given, is kept, so the result depends only on the input.
 */
export function weldMesh(positions: Float64Array, indices: Uint32Array | null, tolerance?: number): WeldedMesh {
  const count = positions.length / 3;
  const min: Vec3 = [Infinity, Infinity, Infinity], max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i++) {
    if (positions[i] < min[i % 3]) min[i % 3] = positions[i];
    if (positions[i] > max[i % 3]) max[i % 3] = positions[i];
  }
  const diagonal = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
  const tol = tolerance ?? 1e-6 * diagonal;
  if (!(tol >= 0 && Number.isFinite(tol))) throw new RangeError('weldMesh: tolerance must be finite and at least 0');
  const remap = new Uint32Array(count);
  const kept: number[] = [];
  if (tol > 0) {
    // A grid of cells one tolerance wide: a vertex's match is in its own cell or one of the 26 around it
    const cells = new Map<string, number[]>();
    for (let i = 0; i < count; i++) {
      const x = positions[3 * i], y = positions[3 * i + 1], z = positions[3 * i + 2];
      const cx = Math.floor((x - min[0]) / tol), cy = Math.floor((y - min[1]) / tol), cz = Math.floor((z - min[2]) / tol);
      let found = -1;
      for (let dx = -1; dx <= 1 && found < 0; dx++) for (let dy = -1; dy <= 1 && found < 0; dy++) for (let dz = -1; dz <= 1 && found < 0; dz++) {
        const cell = cells.get(`${cx + dx},${cy + dy},${cz + dz}`);
        if (!cell) continue;
        for (const k of cell) {
          if (Math.hypot(kept[3 * k] - x, kept[3 * k + 1] - y, kept[3 * k + 2] - z) <= tol) { found = k; break; }
        }
      }
      if (found < 0) {
        found = kept.length / 3;
        kept.push(x, y, z);
        const key = `${cx},${cy},${cz}`;
        const cell = cells.get(key);
        if (cell) cell.push(found); else cells.set(key, [found]);
      }
      remap[i] = found;
    }
  } else {
    const seen = new Map<string, number>();
    for (let i = 0; i < count; i++) {
      const key = `${positions[3 * i]},${positions[3 * i + 1]},${positions[3 * i + 2]}`;
      let k = seen.get(key);
      if (k === undefined) { k = kept.length / 3; kept.push(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]); seen.set(key, k); }
      remap[i] = k;
    }
  }
  const corners = indices ? indices.length : count;
  const tris: number[] = [];
  let degenerate = 0;
  for (let t = 0; t < corners; t += 3) {
    const a = remap[indices ? indices[t] : t], b = remap[indices ? indices[t + 1] : t + 1], c = remap[indices ? indices[t + 2] : t + 2];
    if (a === b || b === c || a === c) { degenerate++; continue; }
    const ux = kept[3 * b] - kept[3 * a], uy = kept[3 * b + 1] - kept[3 * a + 1], uz = kept[3 * b + 2] - kept[3 * a + 2];
    const vx = kept[3 * c] - kept[3 * a], vy = kept[3 * c + 1] - kept[3 * a + 1], vz = kept[3 * c + 2] - kept[3 * a + 2];
    if (!(Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) > 0)) { degenerate++; continue; }
    tris.push(a, b, c);
  }
  return { remap, positions: Float64Array.from(kept), indices: Uint32Array.from(tris), sourceVertices: count, sourceTriangles: corners / 3, degenerateTriangles: degenerate, min, max, diagonal, tolerance: tol };
}

export interface MeshTopology {
  /** Every edge on exactly two triangles, in opposite directions. */
  closed: boolean;
  /** Edges on one triangle only (a boundary). */
  openEdges: number;
  /** Edges on three or more triangles. */
  nonManifoldEdges: number;
  /** Edges on two triangles that run along them the same way (one of the two is wound backwards). */
  inconsistentEdges: number;
}

/** Count a welded mesh's edges by how its triangles share them. */
export function meshTopology(indices: ArrayLike<number>, vertices: number): MeshTopology {
  // Directed edge a→b under the key a·V + b (exact: V² is far below 2⁵³ for any mesh that fits in memory)
  const directed = new Map<number, number>();
  for (let t = 0; t < indices.length; t += 3) for (let j = 0; j < 3; j++) {
    const key = indices[t + j] * vertices + indices[t + (j + 1) % 3];
    directed.set(key, (directed.get(key) ?? 0) + 1);
  }
  let openEdges = 0, nonManifoldEdges = 0, inconsistentEdges = 0;
  for (const [key, forward] of directed) {
    const a = Math.floor(key / vertices), b = key % vertices;
    const backward = directed.get(b * vertices + a) ?? 0;
    // Each undirected edge once: from its lower vertex, or from either when only one direction exists
    if (backward > 0 && a > b) continue;
    const uses = forward + backward;
    if (uses === 1) openEdges++;
    else if (uses > 2) nonManifoldEdges++;
    else if (forward !== 1) inconsistentEdges++;
  }
  return { closed: indices.length > 0 && openEdges === 0 && nonManifoldEdges === 0 && inconsistentEdges === 0, openEdges, nonManifoldEdges, inconsistentEdges };
}

/** A closed mesh's volume, centre of mass and inertia tensor about it (row-major, 9 numbers), all at unit density. */
export interface SolidMass {
  volume: number;
  centerOfMass: Vec3;
  inertia: number[];
}

/**
 * Signed-tetrahedron integrals of a triangle list: the volume (negative when the triangles are wound inward), the
 * centre of mass and the inertia tensor about it, per unit density. Exact for a closed, consistently wound surface;
 * meaningless for anything else. Integrated about `about` (default the origin) to keep rounding small for a mesh far
 * from the origin.
 */
export function signedMass(positions: ArrayLike<number>, indices: ArrayLike<number>, about: Vec3 = [0, 0, 0]): SolidMass {
  let volume = 0;
  const m: Vec3 = [0, 0, 0];
  const C = [0, 0, 0, 0, 0, 0]; // second moments xx yy zz xy xz yz about `about`
  const a = [0, 0, 0], b = [0, 0, 0], c = [0, 0, 0];
  for (let t = 0; t < indices.length; t += 3) {
    for (let j = 0; j < 3; j++) {
      a[j] = positions[3 * indices[t] + j] - about[j];
      b[j] = positions[3 * indices[t + 1] + j] - about[j];
      c[j] = positions[3 * indices[t + 2] + j] - about[j];
    }
    const det = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
    volume += det / 6;
    for (let j = 0; j < 3; j++) m[j] += (det / 24) * (a[j] + b[j] + c[j]);
    const s = (i: number, j: number) => (det / 120) * (a[i] * a[j] + b[i] * b[j] + c[i] * c[j] + (a[i] + b[i] + c[i]) * (a[j] + b[j] + c[j]));
    C[0] += s(0, 0); C[1] += s(1, 1); C[2] += s(2, 2); C[3] += s(0, 1); C[4] += s(0, 2); C[5] += s(1, 2);
  }
  const com: Vec3 = [m[0] / volume, m[1] / volume, m[2] / volume];
  const xx = C[0] - volume * com[0] * com[0], yy = C[1] - volume * com[1] * com[1], zz = C[2] - volume * com[2] * com[2];
  const xy = C[3] - volume * com[0] * com[1], xz = C[4] - volume * com[0] * com[2], yz = C[5] - volume * com[1] * com[2];
  return {
    volume,
    centerOfMass: [com[0] + about[0], com[1] + about[1], com[2] + about[2]],
    inertia: [yy + zz, -xy, -xz, -xy, xx + zz, -yz, -xz, -yz, xx + yy],
  };
}

/** What `meshMassProperties` reports: how the mesh closes, and its mass properties when it does. */
export interface MeshMassReport extends MeshTopology {
  /** Vertices and triangles after welding (degenerate triangles dropped). */
  vertices: number;
  triangles: number;
  degenerateTriangles: number;
  /** The triangles were wound inward (negative volume) and are counted flipped. */
  flipped: boolean;
  /** Volume, centre of mass and inertia tensor at unit density; null unless the mesh is closed (then the integrals mean nothing). */
  mass: SolidMass | null;
}

/** The report and mass of an already welded mesh (the cook's own path); `indices` is flipped in place when wound inward. */
export function weldedMassProperties(mesh: WeldedMesh): MeshMassReport {
  const topology = meshTopology(mesh.indices, mesh.positions.length / 3);
  const base = { ...topology, vertices: mesh.positions.length / 3, triangles: mesh.indices.length / 3, degenerateTriangles: mesh.degenerateTriangles };
  if (!topology.closed) return { ...base, flipped: false, mass: null };
  const about: Vec3 = [(mesh.min[0] + mesh.max[0]) / 2, (mesh.min[1] + mesh.max[1]) / 2, (mesh.min[2] + mesh.max[2]) / 2];
  let mass = signedMass(mesh.positions, mesh.indices, about);
  const flipped = mass.volume < 0;
  if (flipped) {
    const i = mesh.indices;
    for (let t = 0; t < i.length; t += 3) { const k = i[t + 1]; i[t + 1] = i[t + 2]; i[t + 2] = k; }
    mass = signedMass(mesh.positions, mesh.indices, about);
  }
  // A closed surface of no volume (a doubled sheet): no mass to speak of
  if (!(mass.volume > 0) || !mass.inertia.every(Number.isFinite)) return { ...base, closed: false, flipped: false, mass: null };
  return { ...base, flipped, mass };
}

/**
 * A mesh's volume, centre of mass and inertia tensor (signed tetrahedra, unit density) when it is closed, and how
 * it fails to close when it is not (`mass` is then null: use the collider's mass properties, or state a mass).
 * Vertices within `weldTolerance` (default 1e-6 of the bounding-box diagonal) are one. Overlapping or
 * self-intersecting closed shells are not detected and count twice where they overlap.
 */
export function meshMassProperties(source: CookSource, options: { weldTolerance?: number } = {}): MeshMassReport {
  const { positions, indices } = sourceArrays(source, 'meshMassProperties');
  return weldedMassProperties(weldMesh(positions, indices, options.weldTolerance));
}
