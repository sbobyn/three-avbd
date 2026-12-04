// Cloth tethers (2026-12-04, STE-3653; docs/FINDINGS.md "A pulled cloth overshoots its grip" and
// "Cloth tethers"): long-range attachments from a cloth's held particles (its anchors: pinned, or held
// by a skin or a target) to the particles they hold. A cloth pulled or swung from its anchors stretches
// and then overshoots at 10 iterations because Gauss-Seidel leaves a stiff chain far from converged
// in a step; a one-sided distance from each particle to its nearest anchors, at most (1 + ε) times their
// rest distance, carries the anchors' motion to every particle in one iteration. This module is the host
// side, on plain arrays: which anchors tether which particles and at what rest length. World.addCloth
// (`tethers`) makes them as distance constraints with a strain limit and a negligible stiffness.

/** How a tether's rest length is measured: along the mesh's edges (shortest path) or straight. */
export type TetherRest = 'geodesic' | 'straight';

export interface TetherOptions {
  /** Rest length: 'geodesic' (the shortest path along the cloth's edges at rest) or 'straight' (the distance at rest). */
  rest: TetherRest;
  /** Most anchors each particle is tethered to: its nearest along the edges, at least 1. */
  perParticle: number;
}

/** Tether pairs (anchor, particle) and their rest lengths, in particle order then by distance. */
export interface Tethers {
  readonly pairs: Uint32Array;
  readonly rest: Float64Array;
}

/** A binary min-heap of (distance, node, source) on parallel arrays, ordered by distance then source. */
class Heap {
  private d: number[] = [];
  private n: number[] = [];
  private s: number[] = [];
  get size(): number {
    return this.d.length;
  }
  push(d: number, n: number, s: number): void {
    const { d: D, n: N, s: S } = this;
    let i = D.length;
    D.push(d);
    N.push(n);
    S.push(s);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (D[p] < D[i] || (D[p] === D[i] && S[p] <= S[i])) break;
      [D[p], D[i]] = [D[i], D[p]];
      [N[p], N[i]] = [N[i], N[p]];
      [S[p], S[i]] = [S[i], S[p]];
      i = p;
    }
  }
  pop(): [number, number, number] {
    const { d: D, n: N, s: S } = this;
    const top: [number, number, number] = [D[0], N[0], S[0]];
    const ld = D.pop()!;
    const ln = N.pop()!;
    const ls = S.pop()!;
    if (D.length) {
      D[0] = ld;
      N[0] = ln;
      S[0] = ls;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < D.length && (D[l] < D[m] || (D[l] === D[m] && S[l] < S[m]))) m = l;
        if (r < D.length && (D[r] < D[m] || (D[r] === D[m] && S[r] < S[m]))) m = r;
        if (m === i) break;
        [D[m], D[i]] = [D[i], D[m]];
        [N[m], N[i]] = [N[i], N[m]];
        [S[m], S[i]] = [S[i], S[m]];
        i = m;
      }
    }
    return top;
  }
}

/**
 * Each non-anchor particle's `perParticle` nearest anchors along the edges (a multi-source shortest path
 * that keeps up to that many distinct anchors a particle), as tether pairs [anchor, particle] with their
 * rest lengths. Particles no anchor reaches get none; anchors get none. Deterministic: of anchors at
 * equal distance, the lower-numbered particle wins. `positions` are the particles' (x, y, z each); `edges` two particle indices each.
 */
export function clothTethers(particleCount: number, edges: ArrayLike<number>, positions: ArrayLike<number>, anchors: ArrayLike<number>, options: TetherOptions): Tethers {
  const { rest: mode, perParticle: K } = options;
  if (!(Number.isInteger(K) && K >= 1)) throw new RangeError('clothTethers: perParticle is a whole number of at least 1');
  if (mode !== 'geodesic' && mode !== 'straight') throw new TypeError("clothTethers: rest is 'geodesic' or 'straight'");
  const P = particleCount;
  // Adjacency (CSR) with edge lengths
  const degree = new Uint32Array(P + 1);
  const E = edges.length / 2;
  for (let e = 0; e < E; e++) {
    degree[edges[2 * e]]++;
    degree[edges[2 * e + 1]]++;
  }
  const start = new Uint32Array(P + 1);
  for (let p = 0; p < P; p++) start[p + 1] = start[p] + degree[p];
  const fill = start.slice(0, P);
  const nb = new Uint32Array(2 * E);
  const len = new Float64Array(2 * E);
  const dist = (a: number, b: number) => Math.hypot(positions[3 * a] - positions[3 * b], positions[3 * a + 1] - positions[3 * b + 1], positions[3 * a + 2] - positions[3 * b + 2]);
  for (let e = 0; e < E; e++) {
    const a = edges[2 * e];
    const b = edges[2 * e + 1];
    const l = dist(a, b);
    nb[fill[a]] = b;
    len[fill[a]++] = l;
    nb[fill[b]] = a;
    len[fill[b]++] = l;
  }
  const isAnchor = new Uint8Array(P);
  for (let k = 0; k < anchors.length; k++) {
    const a = anchors[k];
    if (!(Number.isInteger(a) && a >= 0 && a < P)) throw new RangeError(`clothTethers: anchors[${k}] is ${String(a)}, not one of the ${P} particles`);
    isAnchor[a] = 1;
  }
  // Labels: up to K (anchor, distance) a particle, settled in order of distance
  const labels: { s: number; d: number }[][] = Array.from({ length: P }, () => []);
  const heap = new Heap();
  for (let a = 0; a < P; a++) if (isAnchor[a]) heap.push(0, a, a);
  while (heap.size) {
    const [d, n, s] = heap.pop();
    const own = labels[n];
    if (own.length >= K || own.some((l) => l.s === s)) continue;
    own.push({ s, d });
    for (let q = start[n]; q < start[n + 1]; q++) {
      const m = nb[q];
      if (isAnchor[m]) continue;
      const other = labels[m];
      if (other.length >= K || other.some((l) => l.s === s)) continue;
      heap.push(d + len[q], m, s);
    }
  }
  const pairs: number[] = [];
  const rest: number[] = [];
  for (let p = 0; p < P; p++) {
    if (isAnchor[p]) continue;
    for (const { s, d } of labels[p]) {
      pairs.push(s, p);
      rest.push(mode === 'geodesic' ? d : dist(s, p));
    }
  }
  return { pairs: Uint32Array.from(pairs), rest: Float64Array.from(rest) };
}
