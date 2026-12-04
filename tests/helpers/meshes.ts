// Test meshes generated in code (no downloaded assets) for the static-mesh tests (STE-3343 WC-3, WC-4):
// a flat grid, bumpy terrain, a closed room (inward-facing, subdivided walls), a rough sphere. All y-up
// (the World's frame), indexed, counter-clockwise seen from the side the normal points to.

export interface GeneratedMesh {
  positions: Float64Array;
  indices: Uint32Array;
}

/** Deterministic pseudo-random numbers in [0, 1). */
export function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32);
}

/**
 * A grid of nx × nz cells of `cell` metres in the xz plane, centred on the origin, y = height(x, z), facing +y.
 * `alternate` flips every other cell's split, so seams run both ways.
 */
export function gridMesh(nx: number, nz: number, cell = 1, height: (x: number, z: number) => number = () => 0, alternate = false): GeneratedMesh {
  const positions = new Float64Array(3 * (nx + 1) * (nz + 1));
  let p = 0;
  for (let j = 0; j <= nz; j++) {
    for (let i = 0; i <= nx; i++) {
      const x = (i - nx / 2) * cell, z = (j - nz / 2) * cell;
      positions[p++] = x; positions[p++] = height(x, z); positions[p++] = z;
    }
  }
  const indices = new Uint32Array(6 * nx * nz);
  const v = nx + 1;
  let k = 0;
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const a = j * v + i, b = a + 1, c = a + v, d = c + 1;
      // (a, c, b) faces +y: (c - a) × (b - a) = +z × +x = +y
      if (alternate && (i + j) % 2 === 1) indices.set([a, c, d, a, d, b], k);
      else indices.set([a, c, b, b, c, d], k);
      k += 6;
    }
  }
  return { positions, indices };
}

/** Bumpy terrain: about `triangles` triangles over a square of `size` metres, smooth hills plus seeded noise. */
export function terrainMesh(triangles: number, size: number, amplitude: number, seed = 1): GeneratedMesh {
  const n = Math.max(1, Math.round(Math.sqrt(triangles / 2)));
  const rnd = random(seed);
  const noise = new Float64Array((n + 1) * (n + 1)).map(() => rnd() - 0.5);
  const cell = size / n;
  let at = 0;
  // Hills about 20 and 25 cells across, plus noise of 0.3 amplitude per vertex (in grid order)
  return gridMesh(n, n, cell, (x, z) => amplitude * (Math.sin(x / (3 * cell)) * Math.cos(z / (4 * cell)) + 0.3 * noise[at++]));
}

/**
 * A closed room: the inside of a box of `size` (full widths) centred on the origin, every face split into
 * `cells` × `cells` quads (two triangles each), facing inwards. 12 · cells² triangles, welded corners.
 */
export function roomMesh(size: readonly [number, number, number], cells: number): GeneratedMesh {
  const positions: number[] = [];
  const indices: number[] = [];
  const h = size.map((s) => s / 2);
  // Each face: an origin corner and two edge vectors whose cross product points inwards
  const faces: [number[], number[], number[]][] = [];
  const axes = [0, 1, 2];
  for (const a of axes) {
    const [u, w] = axes.filter((k) => k !== a);
    for (const sign of [-1, 1]) {
      const origin = [0, 0, 0];
      origin[a] = sign * h[a]; origin[u] = -h[u]; origin[w] = -h[w];
      const eu = [0, 0, 0], ew = [0, 0, 0];
      eu[u] = 2 * h[u]; ew[w] = 2 * h[w];
      // eu × ew points along +a for (u, w) in cyclic order after a; inwards is -sign along a
      const cyclic = (u - a + 3) % 3 === 1;
      const outward = cyclic ? 1 : -1; // sign of (eu × ew) along a
      faces.push(outward === -sign ? [origin, eu, ew] : [origin, ew, eu]);
    }
  }
  for (const [o, e1, e2] of faces) {
    const base = positions.length / 3;
    for (let j = 0; j <= cells; j++) {
      for (let i = 0; i <= cells; i++) {
        positions.push(o[0] + (e1[0] * i + e2[0] * j) / cells, o[1] + (e1[1] * i + e2[1] * j) / cells, o[2] + (e1[2] * i + e2[2] * j) / cells);
      }
    }
    const v = cells + 1;
    for (let j = 0; j < cells; j++) {
      for (let i = 0; i < cells; i++) {
        const a = base + j * v + i, b = a + 1, c = a + v, d = c + 1;
        // (a, b, c) has normal e1 × e2
        indices.push(a, b, d, a, d, c);
      }
    }
  }
  return { positions: Float64Array.from(positions), indices: Uint32Array.from(indices) };
}

/** A UV sphere of radius about `radius` with seeded radial noise (relative), facing outwards. */
export function roughSphereMesh(rings: number, segments: number, radius: number, noise: number, seed = 5): GeneratedMesh {
  const rnd = random(seed);
  const positions: number[] = [0, radius * (1 + noise * (rnd() - 0.5)), 0];
  for (let i = 1; i < rings; i++) {
    for (let j = 0; j < segments; j++) {
      const phi = (Math.PI * i) / rings, theta = (2 * Math.PI * j) / segments;
      const r = radius * (1 + noise * (rnd() - 0.5));
      positions.push(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
    }
  }
  positions.push(0, -radius * (1 + noise * (rnd() - 0.5)), 0);
  const south = 1 + (rings - 1) * segments;
  const ring = (i: number, j: number) => 1 + (i - 1) * segments + (j % segments);
  const indices: number[] = [];
  for (let j = 0; j < segments; j++) indices.push(0, ring(1, j + 1), ring(1, j));
  for (let i = 1; i < rings - 1; i++) {
    for (let j = 0; j < segments; j++) indices.push(ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j));
  }
  for (let j = 0; j < segments; j++) indices.push(south, ring(rings - 1, j), ring(rings - 1, j + 1));
  return { positions: Float64Array.from(positions), indices: Uint32Array.from(indices) };
}
