// Block primal (GpuSolverOptions.blockPrimal, STE-3288): the host's plan for a particle region whose constraint graph
// and colouring do not change from step to step.
//
// The default primal launches one dispatch per colour and iteration: every particle of a colour at once, then the
// next colour. Each dispatch costs the host and the GPU about the same whatever it launches, so a small scene with
// many colours pays mostly for dispatches. A block is a run of consecutive particle slots solved by one workgroup: it
// sweeps its own particles colour by colour, behind a barrier per colour, so one dispatch covers every colour. Two
// blocks that share a constraint must not run in the same dispatch (each would read positions the other is writing),
// so the blocks are coloured too, and an iteration is one dispatch per block colour. Strands that share nothing give
// one block colour: one dispatch an iteration.
//
// A block is sized so a sweep fills its workgroup: about BLOCK_THREADS particles a colour. (Blocks of one workgroup's
// particles left most threads idle in every sweep while their lanes still ran it: 8 times the default's GPU time on a
// 12-colour tet mesh, 2026-12-10.)
//
// The colour buckets keep slot order within a colour (core/wgsl-topology.ts), so a block's particles of one colour
// are one run of that colour's bucket: the plan is two words a block and colour, and no list of its own.
//
// Pure and deterministic: the same slots, constraints and colours give the same plan.

/** Threads of the block kernel's workgroup (./wgsl-particles.ts). */
export const BLOCK_THREADS = 64;
/** A colour's particles a block holds at most, whatever the colours (a sweep takes them BLOCK_THREADS at a time). */
const BLOCK_MOST = 4096;

export interface BlockPlan {
  /**
   * Two words a block and colour, the blocks of block colour 0 first, then colour 1's, ...; within a block, colour
   * 0's pair, then colour 1's, ...: where the block's particles of that colour start in the colour's particle
   * bucket, and how many they are.
   */
  words: Uint32Array<ArrayBuffer>;
  /** Colours a block sweeps (pairs a block in `words`). */
  colors: number;
  /** Per block colour: its first block's pair in `words`, as a word index. */
  starts: number[];
  /** Per block colour: how many blocks it has (the workgroups its dispatch launches). */
  counts: number[];
}

/**
 * The plan for the particle slots [first, first + count). `colorOf[k]` is slot first + k's colour, or `colors` and
 * above for a particle the primal never writes (no colour: without mass). `ends` holds four slots a constraint (−1:
 * none); a slot outside the region or without a colour joins nothing.
 */
export function planBlocks(first: number, count: number, ends: Int32Array, colorOf: ArrayLike<number>, colors: number): BlockPlan {
  const inside = (slot: number) => slot >= first && slot < first + count && colorOf[slot - first] < colors;
  // crossing[p]: constraints with a coloured particle on each side of the cut before particle p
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

  // Cut after at most `most` particles, wherever in the block's second half the fewest constraints cross
  const most = Math.min(BLOCK_MOST, BLOCK_THREADS * Math.max(1, colors));
  const blockStart: number[] = [];
  const blockOf = new Int32Array(count);
  for (let s = 0; s < count; ) {
    let cut = Math.min(count, s + most);
    for (let e = cut - 1; e > s + (most >> 1); e--) if (crossing[e] < crossing[cut]) cut = e;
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
  let blockColours = 0;
  const taken: boolean[] = [];
  for (let b = 0; b < blocks; b++) {
    taken.length = 0;
    for (const other of neighbours[b]) if (colour[other] >= 0) taken[colour[other]] = true;
    let c = 0;
    while (taken[c]) c++;
    colour[b] = c;
    blockColours = Math.max(blockColours, c + 1);
  }

  const counts = new Array<number>(blockColours).fill(0);
  for (let b = 0; b < blocks; b++) counts[colour[b]]++;
  const starts: number[] = [];
  for (let c = 0, at = 0; c < blockColours; at += counts[c++]) starts.push(2 * colors * at);
  const next = starts.slice();
  const words = new Uint32Array(2 * colors * blocks);
  // before[c]: particles of colour c in the slots below the block (their run's start in the bucket)
  const before = new Uint32Array(colors);
  for (let b = 0; b < blocks; b++) {
    const end = b + 1 < blocks ? blockStart[b + 1] : count;
    const at = next[colour[b]];
    next[colour[b]] += 2 * colors;
    for (let c = 0; c < colors; c++) words[at + 2 * c] = before[c];
    for (let k = blockStart[b]; k < end; k++) {
      const c = colorOf[k];
      if (c < colors) {
        words[at + 2 * c + 1]++;
        before[c]++;
      }
    }
  }
  return { words, colors, starts, counts };
}
