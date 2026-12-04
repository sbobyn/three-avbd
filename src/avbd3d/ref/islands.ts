// CPU island labels (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.2 and §6.1, STE-3332): sequential
// union-find over a constraint graph, the reference the GPU island passes (../gpu/islands.ts) are
// validated against, and the island rule S2's opt-in reference sleeping is to use. Not part of the
// demo port: nothing in ./solver.ts calls it, so the reference's default behaviour is unchanged.
//
// Rule: nodes are the dynamic slots; an edge joins two dynamic slots; a fixed, kinematic or
// disabled slot joins nothing. Each dynamic slot's label is the smallest slot of its island, so
// labels are a canonical form of the partition and compare exactly.

/** The label of a slot in no island (the GPU's ISLAND_NONE). */
export const NO_ISLAND = 0xffffffff;

/**
 * Island labels of `slots` nodes: `dynamic(i)` says whether slot i takes part, `edges` lists
 * constraint endpoints (an endpoint below 0, the world, or not dynamic joins nothing).
 */
export function islandLabels(slots: number, dynamic: (i: number) => boolean, edges: Iterable<readonly [number, number]>): Uint32Array {
  const parent = new Int32Array(slots);
  for (let i = 0; i < slots; i++) parent[i] = dynamic(i) ? i : -1;
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (const [a, b] of edges) {
    if (a < 0 || b < 0 || a >= slots || b >= slots || parent[a] < 0 || parent[b] < 0) continue;
    const x = find(a);
    const y = find(b);
    // The smaller root stays the root, so every root is its island's smallest slot
    if (x < y) parent[y] = x;
    else if (y < x) parent[x] = y;
  }
  const labels = new Uint32Array(slots);
  for (let i = 0; i < slots; i++) labels[i] = parent[i] < 0 ? NO_ISLAND : find(i);
  return labels;
}
