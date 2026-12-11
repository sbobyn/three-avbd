// Block primal (GpuSolverOptions.blockPrimal, STE-3288): the host's plan for a particle region whose constraint graph
// does not change from step to step.
//
// The default primal launches one dispatch per colour and iteration: every particle of a colour at once, then the
// next colour. Each dispatch costs the host and the GPU about the same whatever it launches, so a small scene with
// many colours pays mostly for dispatches. A block is a run of at most BLOCK_SIZE consecutive particle slots, solved
// by one workgroup: it sweeps its own particles colour by colour, behind a barrier per colour, so one dispatch covers
// every colour. Two blocks that share a constraint must not run in the same dispatch (each would read positions the
// other is writing), so the blocks are coloured too, and an iteration is one dispatch per block colour. Strands that
// share nothing give one block colour: one dispatch an iteration.
//
// Pure and deterministic: the same slots and constraints give the same plan.

/** Particles a block holds at most: the workgroup size of the block kernel (./wgsl-particles.ts). */
export const BLOCK_SIZE = 64;
/** A block is cut after more than this many particles, wherever the fewest constraints cross. */
const BLOCK_LEAST = 32;

export interface BlockPlan {
  /**
   * One word a block, the blocks of block colour 0 first, then colour 1's, ...: the block's first slot (an absolute
   * body slot, below 2^24) in the low 24 bits and its particle count less one above them.
   */
  words: Uint32Array<ArrayBuffer>;
  /** Per block colour: where its blocks start in `words`. */
  starts: number[];
  /** Per block colour: how many blocks it has (the workgroups its dispatch launches). */
  counts: number[];
}

/**
 * The plan for the particle slots [first, first + count). `ends` holds four slots a constraint (−1: none); a slot
 * outside the region, or one `moves` says no for (a particle without mass, or disabled: the primal never writes it),
 * joins nothing.
 */
export function planBlocks(first: number, count: number, ends: Int32Array, moves: (slot: number) => boolean): BlockPlan {
  if (first + count > 2 ** 24) throw new RangeError(`planBlocks: slots go to ${first + count}, past 2^24`);
  const inside = (slot: number) => slot >= first && slot < first + count && moves(slot);
  // crossing[p]: constraints with a moving particle on each side of the cut before particle p
  const crossing = new Int32Array(count + 1);
  const local = [0, 0, 0, 0];
  const each = (visit: (n: number) => void) => {
    for (let c = 0; c < ends.length; c += 4) {
      let n = 0;
      for (let e = 0; e < 4; e++) if (inside(ends[c + e])) local[n++] = ends[c + e] - first;
      if (n > 1) visit(n);
    }
  };
  each((n) => {
    let lo = local[0];
    let hi = local[0];
    for (let e = 1; e < n; e++) {
      lo = Math.min(lo, local[e]);
      hi = Math.max(hi, local[e]);
    }
    crossing[lo + 1]++;
    crossing[hi + 1]--;
  });
  for (let p = 1; p <= count; p++) crossing[p] += crossing[p - 1];
  crossing[count] = 0;

  const blockStart: number[] = [];
  const blockOf = new Int32Array(count);
  for (let s = 0; s < count; ) {
    let cut = Math.min(count, s + BLOCK_SIZE);
    for (let e = cut - 1; e > s + BLOCK_LEAST; e--) if (crossing[e] < crossing[cut]) cut = e;
    blockOf.fill(blockStart.length, s, cut);
    blockStart.push(s);
    s = cut;
  }
  const blocks = blockStart.length;

  // Blocks that share a constraint, then the smallest colour no such block took, in block order
  const neighbours: Set<number>[] = Array.from({ length: blocks }, () => new Set<number>());
  each((n) => {
    for (let a = 0; a < n; a++) {
      for (let b = a + 1; b < n; b++) {
        const x = blockOf[local[a]];
        const y = blockOf[local[b]];
        if (x !== y) {
          neighbours[x].add(y);
          neighbours[y].add(x);
        }
      }
    }
  });
  const colour = new Int32Array(blocks).fill(-1);
  let colours = 0;
  const taken: boolean[] = [];
  for (let b = 0; b < blocks; b++) {
    taken.length = 0;
    for (const other of neighbours[b]) if (colour[other] >= 0) taken[colour[other]] = true;
    let c = 0;
    while (taken[c]) c++;
    colour[b] = c;
    colours = Math.max(colours, c + 1);
  }

  const counts = new Array<number>(colours).fill(0);
  for (let b = 0; b < blocks; b++) counts[colour[b]]++;
  const starts: number[] = [];
  for (let c = 0, at = 0; c < colours; at += counts[c++]) starts.push(at);
  const next = starts.slice();
  const words = new Uint32Array(blocks);
  for (let b = 0; b < blocks; b++) {
    const size = (b + 1 < blocks ? blockStart[b + 1] : count) - blockStart[b];
    words[next[colour[b]]++] = ((first + blockStart[b]) | ((size - 1) << 24)) >>> 0;
  }
  return { words, starts, counts };
}
