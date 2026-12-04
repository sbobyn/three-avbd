// A bounding-volume hierarchy over the bodies' world boxes, built once per snapshot: median splits
// on the longest axis of the centres (quickselect), leaves of a few bodies. Flat typed arrays, so
// a traversal allocates nothing; the stack is the caller's.

const LEAF = 4;

export class BodyBvh {
  readonly nodes: number;
  /** min xyz, max xyz per node. */
  readonly bounds: Float64Array;
  /** Children of an inner node, -1 in a leaf. */
  readonly left: Int32Array;
  readonly right: Int32Array;
  /** A leaf's bodies: order[first .. first + count). */
  readonly first: Int32Array;
  readonly count: Int32Array;
  /** Body indices, grouped by leaf. */
  readonly order: Int32Array;
  /** Most levels: size traversal stacks by it. */
  readonly depth: number;

  /** `boxes`: min xyz, max xyz of each of `n` bodies. */
  constructor(boxes: Float64Array, n: number) {
    const capacity = Math.max(1, 2 * n);
    this.bounds = new Float64Array(6 * capacity);
    this.left = new Int32Array(capacity).fill(-1);
    this.right = new Int32Array(capacity).fill(-1);
    this.first = new Int32Array(capacity);
    this.count = new Int32Array(capacity);
    const order = (this.order = new Int32Array(n));
    for (let i = 0; i < n; i++) order[i] = i;
    const keys = new Float64Array(n);
    const stackNode: number[] = [];
    const stackLo: number[] = [];
    const stackHi: number[] = [];
    const stackDepth: number[] = [];
    let nodes = 0;
    let depth = 0;
    const { bounds } = this;
    const make = (lo: number, hi: number): number => {
      const id = nodes++;
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      for (let k = lo; k < hi; k++) {
        const o = 6 * order[k];
        if (boxes[o] < x0) x0 = boxes[o];
        if (boxes[o + 1] < y0) y0 = boxes[o + 1];
        if (boxes[o + 2] < z0) z0 = boxes[o + 2];
        if (boxes[o + 3] > x1) x1 = boxes[o + 3];
        if (boxes[o + 4] > y1) y1 = boxes[o + 4];
        if (boxes[o + 5] > z1) z1 = boxes[o + 5];
      }
      bounds.set([x0, y0, z0, x1, y1, z1], 6 * id);
      this.first[id] = lo;
      this.count[id] = hi - lo;
      return id;
    };
    if (n > 0) {
      stackNode.push(make(0, n));
      stackLo.push(0);
      stackHi.push(n);
      stackDepth.push(1);
    }
    while (stackNode.length) {
      const id = stackNode.pop()!;
      const lo = stackLo.pop()!;
      const hi = stackHi.pop()!;
      const level = stackDepth.pop()!;
      if (level > depth) depth = level;
      if (hi - lo <= LEAF) continue;
      // Split the bodies' centres on the axis they spread most along
      let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity;
      for (let k = lo; k < hi; k++) {
        const o = 6 * order[k];
        const cx = boxes[o] + boxes[o + 3];
        const cy = boxes[o + 1] + boxes[o + 4];
        const cz = boxes[o + 2] + boxes[o + 5];
        if (cx < lx) lx = cx;
        if (cy < ly) ly = cy;
        if (cz < lz) lz = cz;
        if (cx > hx) hx = cx;
        if (cy > hy) hy = cy;
        if (cz > hz) hz = cz;
      }
      const ex = hx - lx, ey = hy - ly, ez = hz - lz;
      const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
      for (let k = lo; k < hi; k++) keys[order[k]] = boxes[6 * order[k] + axis] + boxes[6 * order[k] + 3 + axis];
      const mid = (lo + hi) >>> 1;
      select(order, keys, lo, hi - 1, mid);
      const a = make(lo, mid);
      const b = make(mid, hi);
      this.left[id] = a;
      this.right[id] = b;
      this.count[id] = 0;
      stackNode.push(a, b);
      stackLo.push(lo, mid);
      stackHi.push(mid, hi);
      stackDepth.push(level + 1, level + 1);
    }
    this.nodes = nodes;
    this.depth = depth;
  }
}

/** Reorder order[lo..hi] (inclusive) so order[k] holds the element of that rank by key. */
function select(order: Int32Array, keys: Float64Array, lo: number, hi: number, k: number): void {
  while (hi > lo) {
    const pivot = keys[order[(lo + hi) >>> 1]];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (keys[order[i]] < pivot) i++;
      while (keys[order[j]] > pivot) j--;
      if (i <= j) {
        const t = order[i];
        order[i] = order[j];
        order[j] = t;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return;
  }
}
