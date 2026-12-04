// GJK distance between two convex cores (points, segments and polytopes: every shape the snapshot
// handles is one of these, grown by a radius where it has one), allocation-free. The closest
// point of the simplex to the origin comes from the Voronoi regions of the vertex, edge, triangle
// and tetrahedron (Ericson, Real-Time Collision Detection, 5.1).

export interface Support {
  /** The core's point farthest along dir[0..3], written to out[o..o+3] in world space. */
  support(dir: Float64Array, out: Float64Array, o: number): void;
}

const ITERATIONS = 64;
/** The cores touch or overlap below this distance squared. */
const TOUCH2 = 1e-20;
/** Converged when the gap between the closest point's distance and the support bound is this fraction of it. */
const CONVERGED = 1e-12;
/** A tetrahedron's faces as vertex triples, each followed by the vertex opposite. */
const FACES = [0, 1, 2, 3, 0, 1, 3, 2, 0, 2, 3, 1, 1, 2, 3, 0];

export class Gjk {
  /** Distance between the cores (0 when they touch or overlap). */
  distance = 0;
  /** The cores overlap or touch. */
  intersect = false;
  /** With `within`: the cores are no farther apart than the limit. */
  inRange = false;
  /** The closest points of the cores (valid when the cores are apart): A's, B's. */
  readonly pointA = new Float64Array(3);
  readonly pointB = new Float64Array(3);
  /** Unit direction from B's closest point to A's (valid when the cores are apart). */
  readonly normal = new Float64Array(3);

  private n = 0;
  private readonly w = new Float64Array(12);
  private readonly a = new Float64Array(12);
  private readonly b = new Float64Array(12);
  private readonly lam = new Float64Array(4);
  private readonly v = new Float64Array(3);
  private readonly sa = new Float64Array(3);
  private readonly sb = new Float64Array(3);
  private readonly dir = new Float64Array(3);
  // Scratch of the closest-point routines
  private readonly tl = new Float64Array(3);
  private readonly bl = new Float64Array(3);
  private readonly pw = new Float64Array(9);
  private readonly pa = new Float64Array(9);
  private readonly pb = new Float64Array(9);

  /** The exact distance between the cores. */
  between(A: Support, B: Support): void {
    this.run(A, B, -1);
  }

  /** Whether the cores are within `limit` of each other (stops as soon as that is known). */
  within(A: Support, B: Support, limit: number): boolean {
    this.run(A, B, limit);
    return this.inRange;
  }

  private run(A: Support, B: Support, limit: number): void {
    const { w, a, b, v, sa, sb, dir } = this;
    this.intersect = false;
    this.inRange = false;
    this.distance = 0;
    const limit2 = limit * limit;
    dir[0] = 1;
    dir[1] = dir[2] = 0;
    A.support(dir, a, 0);
    dir[0] = -1;
    B.support(dir, b, 0);
    for (let k = 0; k < 3; k++) w[k] = a[k] - b[k];
    this.n = 1;
    this.lam[0] = 1;
    v[0] = w[0];
    v[1] = w[1];
    v[2] = w[2];
    for (let iteration = 0; iteration < ITERATIONS; iteration++) {
      const vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (vv < TOUCH2) {
        this.intersect = true;
        this.inRange = limit >= 0;
        this.distance = 0;
        return;
      }
      // The simplex lies in A - B, so its closest point bounds the distance from above
      if (limit >= 0 && vv <= limit2) {
        this.inRange = true;
        this.measure(vv);
        return;
      }
      dir[0] = -v[0];
      dir[1] = -v[1];
      dir[2] = -v[2];
      A.support(dir, sa, 0);
      B.support(v, sb, 0);
      const wx = sa[0] - sb[0];
      const wy = sa[1] - sb[1];
      const wz = sa[2] - sb[2];
      const vw = v[0] * wx + v[1] * wy + v[2] * wz;
      // A plane through the support point separates A - B from the origin: |v| and vw/|v| bound the distance
      if (limit >= 0 && vw > 0 && vw * vw > limit2 * vv) {
        this.distance = vw / Math.sqrt(vv);
        return;
      }
      if (vv - vw <= CONVERGED * vv) {
        this.measure(vv);
        return;
      }
      let seen = false;
      for (let k = 0; k < this.n && !seen; k++) seen = w[3 * k] === wx && w[3 * k + 1] === wy && w[3 * k + 2] === wz;
      if (seen) {
        this.measure(vv);
        return;
      }
      const m = 3 * this.n;
      w[m] = wx;
      w[m + 1] = wy;
      w[m + 2] = wz;
      for (let k = 0; k < 3; k++) {
        a[m + k] = sa[k];
        b[m + k] = sb[k];
      }
      this.n++;
      if (!this.reduce()) {
        this.intersect = true;
        this.inRange = limit >= 0;
        this.distance = 0;
        return;
      }
    }
    this.measure(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  }

  /** Closest points, distance and normal from the simplex's weights. */
  private measure(vv: number): void {
    this.distance = Math.sqrt(vv);
    for (let k = 0; k < 3; k++) {
      let pa = 0;
      let pb = 0;
      for (let j = 0; j < this.n; j++) {
        pa += this.lam[j] * this.a[3 * j + k];
        pb += this.lam[j] * this.b[3 * j + k];
      }
      this.pointA[k] = pa;
      this.pointB[k] = pb;
    }
    const dx = this.pointA[0] - this.pointB[0];
    const dy = this.pointA[1] - this.pointB[1];
    const dz = this.pointA[2] - this.pointB[2];
    const l = Math.hypot(dx, dy, dz);
    if (l > 0) {
      this.normal[0] = dx / l;
      this.normal[1] = dy / l;
      this.normal[2] = dz / l;
    } else {
      this.normal[0] = 0;
      this.normal[1] = 1;
      this.normal[2] = 0;
    }
  }

  /** Keep only the simplex features the closest point to the origin lies on, set v; false when the origin is inside. */
  private reduce(): boolean {
    const { w, v, lam } = this;
    if (this.n === 2) {
      const abx = w[3] - w[0];
      const aby = w[4] - w[1];
      const abz = w[5] - w[2];
      const t = -(w[0] * abx + w[1] * aby + w[2] * abz) / (abx * abx + aby * aby + abz * abz);
      if (t <= 0) this.keep(0);
      else if (t >= 1) this.keep(1);
      else {
        lam[0] = 1 - t;
        lam[1] = t;
      }
    } else if (this.n === 3) {
      const mask = this.triangle(0, 1, 2);
      this.compact(mask, this.tl);
    } else {
      // Tetrahedron: the origin is inside unless a face sees it from outside; then the nearest face's feature
      let best = Infinity;
      let bestMask = 0;
      let bi = 0;
      let bj = 0;
      let bk = 0;
      const lamBest = this.bl;
      for (let f = 0; f < 16; f += 4) {
        const i = FACES[f];
        const j = FACES[f + 1];
        const k = FACES[f + 2];
        const o = FACES[f + 3];
        const ax = w[3 * i];
        const ay = w[3 * i + 1];
        const az = w[3 * i + 2];
        const e1x = w[3 * j] - ax;
        const e1y = w[3 * j + 1] - ay;
        const e1z = w[3 * j + 2] - az;
        const e2x = w[3 * k] - ax;
        const e2y = w[3 * k + 1] - ay;
        const e2z = w[3 * k + 2] - az;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const sp = -(ax * nx + ay * ny + az * nz);
        const sd = (w[3 * o] - ax) * nx + (w[3 * o + 1] - ay) * ny + (w[3 * o + 2] - az) * nz;
        if (sp * sd > 0) continue;
        const mask = this.triangle(i, j, k);
        const qx = this.tl[0] * w[3 * i] + this.tl[1] * w[3 * j] + this.tl[2] * w[3 * k];
        const qy = this.tl[0] * w[3 * i + 1] + this.tl[1] * w[3 * j + 1] + this.tl[2] * w[3 * k + 1];
        const qz = this.tl[0] * w[3 * i + 2] + this.tl[1] * w[3 * j + 2] + this.tl[2] * w[3 * k + 2];
        const d2 = qx * qx + qy * qy + qz * qz;
        if (d2 < best) {
          best = d2;
          bestMask = mask;
          bi = i;
          bj = j;
          bk = k;
          lamBest[0] = this.tl[0];
          lamBest[1] = this.tl[1];
          lamBest[2] = this.tl[2];
        }
      }
      if (bestMask === 0) return false;
      // The three vertices of the face, weights in lamBest: lay them out as a triangle simplex
      this.pick(bi, bj, bk);
      this.n = 3;
      this.compact(bestMask, lamBest);
    }
    for (let k = 0; k < 3; k++) {
      let s = 0;
      for (let j = 0; j < this.n; j++) s += lam[j] * w[3 * j + k];
      v[k] = s;
    }
    return true;
  }

  /** Make vertices i, j, k the simplex's first three. */
  private pick(i: number, j: number, k: number): void {
    const { w, a, b, pw, pa, pb } = this;
    for (let c = 0; c < 3; c++) {
      pw[c] = w[3 * i + c];
      pw[3 + c] = w[3 * j + c];
      pw[6 + c] = w[3 * k + c];
      pa[c] = a[3 * i + c];
      pa[3 + c] = a[3 * j + c];
      pa[6 + c] = a[3 * k + c];
      pb[c] = b[3 * i + c];
      pb[3 + c] = b[3 * j + c];
      pb[6 + c] = b[3 * k + c];
    }
    for (let m = 0; m < 9; m++) {
      w[m] = pw[m];
      a[m] = pa[m];
      b[m] = pb[m];
    }
  }

  /** Keep vertex `from` as the simplex's only one. */
  private keep(from: number): void {
    const { w, a, b } = this;
    for (let c = 0; c < 3; c++) {
      w[c] = w[3 * from + c];
      a[c] = a[3 * from + c];
      b[c] = b[3 * from + c];
    }
    this.n = 1;
    this.lam[0] = 1;
  }

  /** The simplex's first three vertices reduced to those in `mask` (bit k: vertex k), with their weights `l`. */
  private compact(mask: number, l: Float64Array): void {
    const { w, a, b, lam } = this;
    let m = 0;
    for (let k = 0; k < 3; k++) {
      if (!(mask & (1 << k))) continue;
      for (let c = 0; c < 3; c++) {
        w[3 * m + c] = w[3 * k + c];
        a[3 * m + c] = a[3 * k + c];
        b[3 * m + c] = b[3 * k + c];
      }
      lam[m] = l[k];
      m++;
    }
    this.n = m;
  }

  /**
   * The closest point to the origin of triangle (i, j, k) of the simplex: its weights go to `tl`,
   * the mask returned names the vertices it depends on (bit 0: i, bit 1: j, bit 2: k).
   */
  private triangle(i: number, j: number, k: number): number {
    const { w, tl } = this;
    const ax = w[3 * i];
    const ay = w[3 * i + 1];
    const az = w[3 * i + 2];
    const bx = w[3 * j];
    const by = w[3 * j + 1];
    const bz = w[3 * j + 2];
    const cx = w[3 * k];
    const cy = w[3 * k + 1];
    const cz = w[3 * k + 2];
    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;
    const d1 = -(abx * ax + aby * ay + abz * az);
    const d2 = -(acx * ax + acy * ay + acz * az);
    if (d1 <= 0 && d2 <= 0) return this.weights(1, 0, 0, 1);
    const d3 = -(abx * bx + aby * by + abz * bz);
    const d4 = -(acx * bx + acy * by + acz * bz);
    if (d3 >= 0 && d4 <= d3) return this.weights(0, 1, 0, 2);
    const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
      const t = d1 / (d1 - d3);
      return this.weights(1 - t, t, 0, 3);
    }
    const d5 = -(abx * cx + aby * cy + abz * cz);
    const d6 = -(acx * cx + acy * cy + acz * cz);
    if (d6 >= 0 && d5 <= d6) return this.weights(0, 0, 1, 4);
    const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
      const t = d2 / (d2 - d6);
      return this.weights(1 - t, 0, t, 5);
    }
    const va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
      const t = (d4 - d3) / (d4 - d3 + (d5 - d6));
      return this.weights(0, 1 - t, t, 6);
    }
    const denom = 1 / (va + vb + vc);
    tl[1] = vb * denom;
    tl[2] = vc * denom;
    tl[0] = 1 - tl[1] - tl[2];
    return 7;
  }

  /** Store weights; the region code (1 a, 2 b, 3 ab, 4 c, 5 ac, 6 bc, 7 all) is the vertex mask. */
  private weights(l0: number, l1: number, l2: number, region: number): number {
    this.tl[0] = l0;
    this.tl[1] = l1;
    this.tl[2] = l2;
    return region;
  }
}
