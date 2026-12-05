// Cloth topology (D3-1, 2026-12-03, STE-3653, docs/CLOTH_DESIGN.md §5.1): the host-side extraction
// `World.addCloth` runs once, on plain arrays so it has no Three.js or GPU dependency. From the
// triangles' vertex positions (f64, already in world space) it welds coincident vertices into
// particles (keeping the map back to render vertices), drops degenerate triangles, and extracts the
// unique edges, each interior edge's hinge (the two triangles' opposite vertices, whose pair is the
// bend pair), per-triangle areas and the area lumped on each particle; and, for drawing, each
// particle's one-ring of neighbours in fan order. Everything is O(T) (hash tables on typed arrays,
// no per-element objects) and deterministic: particles, edges and hinges are numbered by first
// appearance.

/** What `buildClothTopology` takes. */
export interface ClothTopologyOptions {
  /** m: render vertices closer than this are one particle (default 1e-5; 0: exactly equal positions only). */
  weld?: number;
  /**
   * An edge shared by three or more triangles: 'error' (default; the edge is named) or 'allow'
   * (kept as one structural edge, and left out of the hinges: it has no bend pair).
   */
  nonManifold?: 'error' | 'allow';
}

/** A cloth mesh after welding. Particle indices are 0..particleCount-1; render vertices are the source geometry's. */
export interface ClothTopology {
  /** The source geometry's vertex count (the render vertices). */
  readonly vertexCount: number;
  /** The source geometry's triangle count (indexed or not). */
  readonly renderTriangleCount: number;
  readonly particleCount: number;
  /** Render vertex → particle (-1: in no kept triangle: nothing is simulated or drawn for it). */
  readonly renderToParticle: Int32Array;
  /** Particle → its first render vertex (what a skin or attribute of the geometry is read at). */
  readonly particleVertex: Uint32Array;
  /** Particle positions, x, y, z each (the welded cluster's first vertex's, as given: f64). */
  readonly positions: Float64Array;
  /** The kept triangles' particles, three each, in the source's order and winding. */
  readonly triangles: Uint32Array;
  /** Each kept triangle's index in the source geometry's triangle list. */
  readonly triangleSource: Uint32Array;
  /** Each kept triangle's area (m²). */
  readonly triangleAreas: Float64Array;
  /** The source triangles dropped as degenerate (a repeated particle after welding, or zero area), in order. */
  readonly droppedTriangles: Uint32Array;
  /** Unique edges, two particles each (smaller index first), in order of first appearance among the triangles. */
  readonly edges: Uint32Array;
  /** Per edge, the number of kept triangles sharing it (1: boundary, 2: interior, more: non-manifold). */
  readonly edgeTriangleCount: Uint32Array;
  /** Per kept triangle, the edge index of each of its sides (side k runs from corner k to corner k + 1). */
  readonly triangleEdges: Uint32Array;
  /**
   * Interior edges (exactly two triangles, with different opposite vertices), four particles each:
   * the edge's two, then the two triangles' opposite vertices (first triangle's first).
   */
  readonly hinges: Uint32Array;
  /** Each hinge's edge index. */
  readonly hingeEdges: Uint32Array;
  /** Each hinge's opposite vertices as a pair (smaller index first): the cross spring's ends. Two per hinge. */
  readonly bendPairs: Uint32Array;
  /** Interior edges left out of the hinges because both triangles have the same opposite vertex (a doubled triangle). */
  readonly coincidentHinges: number;
  /** Edges with one triangle. */
  readonly boundaryEdges: number;
  /** Edges with three or more triangles (an error unless nonManifold is 'allow'). */
  readonly nonManifoldEdges: number;
  /** Per particle, a third of the area of its kept triangles (m²): mass is density times this. */
  readonly vertexArea: Float64Array;
  /** The kept triangles' total area (m²). */
  readonly totalArea: number;
  /** The weld tolerance used (m). */
  readonly weld: number;
}

/** The longest an edge fan runs in a one-ring (render vertices read this many neighbours). */
export const RING = 8;

/** A triangle's cross product is degenerate below this fraction of its longest edge squared. */
const SLIVER = 1e-9;

const mix = (h: number): number => {
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return h ^ (h >>> 16);
};
const pow2 = (n: number): number => {
  let size = 16;
  while (size < n) size *= 2;
  return size;
};

/**
 * Weld, extract and measure a triangle mesh. `positions` is x, y, z per render vertex (f64, world
 * space), `index` three vertices per triangle (null: the vertices in order, three a triangle).
 * Throws (naming the render vertex, triangle or edge) on malformed input and, by default, on an
 * edge of three or more triangles.
 */
export function buildClothTopology(positions: ArrayLike<number>, index: ArrayLike<number> | null, options: ClothTopologyOptions = {}): ClothTopology {
  const what = 'addCloth';
  const weld = options.weld ?? 1e-5;
  if (!(typeof weld === 'number' && weld >= 0 && Number.isFinite(weld))) throw new RangeError(`${what}: weld is a finite tolerance of at least 0 (m)`);
  const nonManifold = options.nonManifold ?? 'error';
  if (nonManifold !== 'error' && nonManifold !== 'allow') throw new TypeError(`${what}: nonManifold is 'error' or 'allow'`);
  if (positions == null || typeof positions.length !== 'number' || positions.length % 3) throw new TypeError(`${what}: positions are x, y, z per vertex`);
  const V = positions.length / 3;
  const corners = index ? index.length : V;
  if (corners % 3 || corners === 0) throw new TypeError(`${what}: the geometry has no triangles (${corners} indices; three per triangle)`);
  const T = corners / 3;
  for (let k = 0; k < positions.length; k++) if (!Number.isFinite(positions[k])) throw new RangeError(`${what}: vertex ${Math.floor(k / 3)} has a non-finite position`);
  const corner = (t: number, s: number): number => (index ? index[3 * t + s] : 3 * t + s);
  const referenced = new Uint8Array(V);
  for (let k = 0; k < corners; k++) {
    const v = index ? index[k] : k;
    if (!(Number.isInteger(v) && v >= 0 && v < V)) throw new RangeError(`${what}: index ${k} is ${v}, not one of the ${V} vertices`);
    referenced[v] = 1;
  }

  // Weld: each referenced vertex joins the lowest-numbered earlier representative within `weld`
  // (cells of 2·weld, so a neighbour within weld is in the own cell or the next one along each axis)
  const rep = new Int32Array(V).fill(-1);
  {
    const size = pow2(2 * V);
    const mask = size - 1;
    const head = new Int32Array(size).fill(-1);
    const next = new Int32Array(V);
    const cell = 2 * weld;
    const tol2 = weld * weld;
    const hashCell = (x: number, y: number, z: number): number => mix(Math.imul(x | 0, 73856093) ^ Math.imul(y | 0, 19349663) ^ Math.imul(z | 0, 83492791)) & mask;
    for (let v = 0; v < V; v++) {
      if (!referenced[v]) continue;
      const x = positions[3 * v];
      const y = positions[3 * v + 1];
      const z = positions[3 * v + 2];
      let found = -1;
      if (weld === 0) {
        // Exactly equal positions share a bucket by their quantised value
        for (let r = head[hashCell(x * 4096, y * 4096, z * 4096)]; r >= 0; r = next[r]) {
          if (positions[3 * r] === x && positions[3 * r + 1] === y && positions[3 * r + 2] === z && (found < 0 || r < found)) found = r;
        }
        if (found < 0) {
          const h = hashCell(x * 4096, y * 4096, z * 4096);
          next[v] = head[h];
          head[h] = v;
        }
      } else {
        const fx = x / cell;
        const fy = y / cell;
        const fz = z / cell;
        const cx = Math.floor(fx);
        const cy = Math.floor(fy);
        const cz = Math.floor(fz);
        const ox = fx - cx < 0.5 ? -1 : 1;
        const oy = fy - cy < 0.5 ? -1 : 1;
        const oz = fz - cz < 0.5 ? -1 : 1;
        for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < 2; c++) {
          for (let r = head[hashCell(cx + a * ox, cy + b * oy, cz + c * oz)]; r >= 0; r = next[r]) {
            const dx = positions[3 * r] - x;
            const dy = positions[3 * r + 1] - y;
            const dz = positions[3 * r + 2] - z;
            if (dx * dx + dy * dy + dz * dz <= tol2 && (found < 0 || r < found)) found = r;
          }
        }
        if (found < 0) {
          const h = hashCell(cx, cy, cz);
          next[v] = head[h];
          head[h] = v;
        }
      }
      rep[v] = found < 0 ? v : found;
    }
  }

  // Triangles on representatives; degenerate ones dropped (a repeated particle, or a sliver)
  const keptRep = new Int32Array(3 * T);
  const keptSource = new Uint32Array(T);
  const keptArea = new Float64Array(T);
  const dropped: number[] = [];
  let K = 0;
  const used = new Uint8Array(V);
  for (let t = 0; t < T; t++) {
    const a = rep[corner(t, 0)];
    const b = rep[corner(t, 1)];
    const c = rep[corner(t, 2)];
    let area = 0;
    if (a !== b && b !== c && a !== c) {
      const abx = positions[3 * b] - positions[3 * a];
      const aby = positions[3 * b + 1] - positions[3 * a + 1];
      const abz = positions[3 * b + 2] - positions[3 * a + 2];
      const acx = positions[3 * c] - positions[3 * a];
      const acy = positions[3 * c + 1] - positions[3 * a + 1];
      const acz = positions[3 * c + 2] - positions[3 * a + 2];
      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;
      const cross = Math.hypot(nx, ny, nz);
      const longest = Math.max(abx * abx + aby * aby + abz * abz, acx * acx + acy * acy + acz * acz, (acx - abx) ** 2 + (acy - aby) ** 2 + (acz - abz) ** 2);
      if (cross > SLIVER * longest) area = cross / 2;
    }
    if (!(area > 0)) {
      dropped.push(t);
      continue;
    }
    keptRep[3 * K] = a;
    keptRep[3 * K + 1] = b;
    keptRep[3 * K + 2] = c;
    keptSource[K] = t;
    keptArea[K] = area;
    used[a] = used[b] = used[c] = 1;
    K++;
  }
  if (K === 0) throw new RangeError(`${what}: every triangle is degenerate (${T} dropped)`);

  // Particles in order of their first vertex
  const particleOfRep = new Int32Array(V).fill(-1);
  let P = 0;
  for (let v = 0; v < V; v++) if (used[v] && rep[v] === v) particleOfRep[v] = P++;
  const renderToParticle = new Int32Array(V).fill(-1);
  const particleVertex = new Uint32Array(P);
  const particlePositions = new Float64Array(3 * P);
  for (let v = V - 1; v >= 0; v--) {
    if (!referenced[v] || !used[rep[v]]) continue;
    const p = particleOfRep[rep[v]];
    renderToParticle[v] = p;
    particleVertex[p] = v;
  }
  for (let p = 0; p < P; p++) {
    const v = particleVertex[p];
    particlePositions[3 * p] = positions[3 * v];
    particlePositions[3 * p + 1] = positions[3 * v + 1];
    particlePositions[3 * p + 2] = positions[3 * v + 2];
  }
  const triangles = new Uint32Array(3 * K);
  const vertexArea = new Float64Array(P);
  let totalArea = 0;
  for (let k = 0; k < K; k++) {
    for (let s = 0; s < 3; s++) triangles[3 * k + s] = particleOfRep[keptRep[3 * k + s]];
    const third = keptArea[k] / 3;
    for (let s = 0; s < 3; s++) vertexArea[triangles[3 * k + s]] += third;
    totalArea += keptArea[k];
  }

  // Edges by first appearance, with up to two triangles (and their opposite vertices) each
  const capacity = 3 * K;
  const edgeA = new Uint32Array(capacity);
  const edgeB = new Uint32Array(capacity);
  const edgeCount = new Uint32Array(capacity);
  const opposite0 = new Uint32Array(capacity);
  const opposite1 = new Uint32Array(capacity);
  const triangleEdges = new Uint32Array(3 * K);
  let E = 0;
  {
    const size = pow2(2 * capacity);
    const mask = size - 1;
    const table = new Int32Array(size).fill(-1);
    for (let k = 0; k < K; k++) {
      for (let s = 0; s < 3; s++) {
        const u = triangles[3 * k + s];
        const w = triangles[3 * k + ((s + 1) % 3)];
        const o = triangles[3 * k + ((s + 2) % 3)];
        const a = u < w ? u : w;
        const b = u < w ? w : u;
        let slot = mix(Math.imul(a, 0x9e3779b1) ^ Math.imul(b, 0x85ebca6b)) & mask;
        let e = table[slot];
        while (e >= 0 && !(edgeA[e] === a && edgeB[e] === b)) {
          slot = (slot + 1) & mask;
          e = table[slot];
        }
        if (e < 0) {
          e = E++;
          table[slot] = e;
          edgeA[e] = a;
          edgeB[e] = b;
        }
        const n = edgeCount[e]++;
        if (n === 0) opposite0[e] = o;
        else if (n === 1) opposite1[e] = o;
        triangleEdges[3 * k + s] = e;
      }
    }
  }
  let boundary = 0;
  let manifoldBreaks = 0;
  let firstBad = -1;
  let hingeCount = 0;
  let coincident = 0;
  for (let e = 0; e < E; e++) {
    const n = edgeCount[e];
    if (n === 1) boundary++;
    else if (n > 2) {
      manifoldBreaks++;
      if (firstBad < 0) firstBad = e;
    } else if (n === 2) {
      if (opposite0[e] === opposite1[e]) coincident++;
      else hingeCount++;
    }
  }
  if (manifoldBreaks && nonManifold === 'error') {
    const [a, b] = [edgeA[firstBad], edgeB[firstBad]];
    throw new RangeError(`${what}: edge between particles ${a} and ${b} (render vertices ${particleVertex[a]} and ${particleVertex[b]}) is shared by ${edgeCount[firstBad]} triangles${manifoldBreaks > 1 ? ` (${manifoldBreaks} such edges)` : ''}: weld or split the mesh, or pass nonManifold: 'allow'`);
  }
  const edges = new Uint32Array(2 * E);
  const edgeTriangleCount = edgeCount.slice(0, E);
  const hinges = new Uint32Array(4 * hingeCount);
  const hingeEdges = new Uint32Array(hingeCount);
  const bendPairs = new Uint32Array(2 * hingeCount);
  let h = 0;
  for (let e = 0; e < E; e++) {
    edges[2 * e] = edgeA[e];
    edges[2 * e + 1] = edgeB[e];
    if (edgeCount[e] !== 2 || opposite0[e] === opposite1[e]) continue;
    hinges.set([edgeA[e], edgeB[e], opposite0[e], opposite1[e]], 4 * h);
    hingeEdges[h] = e;
    bendPairs[2 * h] = Math.min(opposite0[e], opposite1[e]);
    bendPairs[2 * h + 1] = Math.max(opposite0[e], opposite1[e]);
    h++;
  }
  return {
    vertexCount: V,
    renderTriangleCount: T,
    particleCount: P,
    renderToParticle,
    particleVertex,
    positions: particlePositions,
    triangles,
    triangleSource: keptSource.slice(0, K),
    triangleAreas: keptArea.slice(0, K),
    droppedTriangles: Uint32Array.from(dropped),
    edges,
    edgeTriangleCount,
    triangleEdges,
    hinges,
    hingeEdges,
    bendPairs,
    coincidentHinges: coincident,
    boundaryEdges: boundary,
    nonManifoldEdges: manifoldBreaks,
    vertexArea,
    totalArea,
    weld,
  };
}

/** What `oneRings` returns. */
export interface ClothRings {
  /**
   * RING particles per particle: its neighbours in fan order, each fan a run whose consecutive pairs
   * are one triangle's other two corners (a closed fan ends on the neighbour it began with), runs
   * and the unused tail filled with the particle itself (a pair with itself adds nothing to the sum).
   */
  readonly ring: Uint32Array;
  /** Triangles that did not fit in RING entries, summed over particles: a longer fan keeps evenly spaced spokes (its normal is then approximate). */
  readonly droppedTriangles: number;
}

/**
 * Each particle's one-ring in fan order, for drawing normals (docs/CLOTH_DESIGN.md §5.3): the normal
 * at particle p is the sum over consecutive ring pairs of cross(x_i − x_p, x_{i+1} − x_p), the
 * triangles' area-weighted normals, with the triangles' winding. Fans broken by a boundary or a
 * non-manifold edge become separate runs, joined by the particle itself. A run longer than the
 * RING entries left keeps evenly spaced neighbours (a coarser polygon of the same fan).
 */
export function oneRings(topology: Pick<ClothTopology, 'particleCount' | 'triangles'>): ClothRings {
  const { particleCount: P, triangles } = topology;
  const K = triangles.length / 3;
  // Triangles per particle (CSR), each as the two corners after it in the triangle's winding
  const start = new Uint32Array(P + 1);
  for (let c = 0; c < 3 * K; c++) start[triangles[c] + 1]++;
  for (let p = 0; p < P; p++) start[p + 1] += start[p];
  const fill = start.slice(0, P);
  const nextOf = new Uint32Array(3 * K); // the corner after, per CSR entry
  const afterOf = new Uint32Array(3 * K); // and the corner after that
  for (let k = 0; k < K; k++) {
    for (let s = 0; s < 3; s++) {
      const slot = fill[triangles[3 * k + s]]++;
      nextOf[slot] = triangles[3 * k + ((s + 1) % 3)];
      afterOf[slot] = triangles[3 * k + ((s + 2) % 3)];
    }
  }
  const ring = new Uint32Array(RING * P);
  let droppedTriangles = 0;
  let maxDegree = 0;
  for (let p = 0; p < P; p++) maxDegree = Math.max(maxDegree, start[p + 1] - start[p]);
  const done = new Uint8Array(maxDegree);
  const run = new Uint32Array(maxDegree + 1);
  for (let p = 0; p < P; p++) {
    const first = start[p];
    const d = start[p + 1] - first;
    const out = ring.subarray(RING * p, RING * p + RING).fill(p);
    // The triangle whose first (or last) other corner is n: found by a scan, or a map for a large fan
    const byFirst = d > 32 ? new Map<number, number>() : null;
    const byLast = d > 32 ? new Map<number, number>() : null;
    if (byFirst && byLast) for (let i = 0; i < d; i++) {
      byFirst.set(nextOf[first + i], i);
      byLast.set(afterOf[first + i], i);
    }
    const find = (map: Map<number, number> | null, list: Uint32Array, n: number): number => {
      if (map) return map.get(n) ?? -1;
      for (let i = 0; i < d; i++) if (list[first + i] === n) return i;
      return -1;
    };
    done.fill(0, 0, d);
    let used = 0; // entries written
    let covered = 0; // triangles in the ring
    for (let seed = 0; seed < d; seed++) {
      if (done[seed]) continue;
      // Back to the fan's first triangle (round to where it began, if the fan closes)
      let begin = seed;
      for (let steps = 0; steps < d; steps++) {
        const before = find(byLast, afterOf, nextOf[first + begin]);
        if (before < 0) break;
        if (before === seed) {
          begin = seed;
          break;
        }
        begin = before;
      }
      // Forward along it: a run of c triangles is c + 1 neighbours
      let length = 1;
      run[0] = nextOf[first + begin];
      let t = begin;
      for (let steps = 0; steps < d && !done[t]; steps++) {
        done[t] = 1;
        run[length++] = afterOf[first + t];
        const following = find(byFirst, nextOf, afterOf[first + t]);
        if (following < 0) break;
        t = following;
      }
      if (length < 2) continue;
      // A separator (the particle itself) before every run after the first
      let at = used;
      if (used > 0 && at < RING) out[at++] = p;
      const take = Math.min(length, Math.max(0, RING - at));
      // A fan too long for its room keeps evenly spaced spokes (first and last included, so a closed fan stays closed): a coarser polygon of the same fan
      for (let i = 0; i < take; i++) out[at + i] = run[take === length || take < 2 ? i : Math.round((i * (length - 1)) / (take - 1))];
      used = at + take;
      covered += Math.max(0, take - 1);
    }
    droppedTriangles += d - covered;
  }
  return { ring, droppedTriangles };
}

/**
 * The unit normals the ring gives (the CPU twin of ClothMesh's vertex shader): for each particle,
 * the sum of cross(x_i − x_p, x_{i+1} − x_p) over its ring, normalised (zero where it sums to zero).
 * `positions` is x, y, z per particle.
 */
export function ringNormals(topology: Pick<ClothTopology, 'particleCount' | 'positions'>, rings: ClothRings, positions: ArrayLike<number> = topology.positions): Float64Array {
  const P = topology.particleCount;
  const out = new Float64Array(3 * P);
  const ring = rings.ring;
  for (let p = 0; p < P; p++) {
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (let k = 0; k + 1 < RING; k++) {
      const a = ring[RING * p + k];
      const b = ring[RING * p + k + 1];
      const ax = positions[3 * a] - positions[3 * p];
      const ay = positions[3 * a + 1] - positions[3 * p + 1];
      const az = positions[3 * a + 2] - positions[3 * p + 2];
      const bx = positions[3 * b] - positions[3 * p];
      const by = positions[3 * b + 1] - positions[3 * p + 1];
      const bz = positions[3 * b + 2] - positions[3 * p + 2];
      nx += ay * bz - az * by;
      ny += az * bx - ax * bz;
      nz += ax * by - ay * bx;
    }
    const l = Math.hypot(nx, ny, nz);
    if (l > 0) out.set([nx / l, ny / l, nz / l], 3 * p);
  }
  return out;
}
