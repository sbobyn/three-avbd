// Support functions for GJK in world space: a world body (through its kernel) and a query shape.

import type { SnapshotData } from './data.ts';
import { KERNELS } from './kernels.ts';
import type { Support } from './gjk.ts';

/** The 3x3 rotation of unit quaternion (x, y, z, w) into m (row-major). */
export function rotationMatrix(x: number, y: number, z: number, w: number, m: Float64Array): void {
  m[0] = 1 - 2 * (y * y + z * z);
  m[1] = 2 * (x * y - z * w);
  m[2] = 2 * (x * z + y * w);
  m[3] = 2 * (x * y + z * w);
  m[4] = 1 - 2 * (x * x + z * z);
  m[5] = 2 * (y * z - x * w);
  m[6] = 2 * (x * z - y * w);
  m[7] = 2 * (y * z + x * w);
  m[8] = 1 - 2 * (x * x + y * y);
}

/** One body of a snapshot: set(i) then use it as a Support (or read its pose). */
export class BodySupport implements Support {
  index = 0;
  /** Row-major rotation to world, and the position. */
  readonly r = new Float64Array(9);
  readonly p = new Float64Array(3);
  private readonly data: SnapshotData;
  private readonly local = new Float64Array(3);
  private readonly direction = new Float64Array(3);

  constructor(data: SnapshotData) {
    this.data = data;
  }

  set(i: number): this {
    const { pose } = this.data;
    this.index = i;
    this.p[0] = pose[7 * i];
    this.p[1] = pose[7 * i + 1];
    this.p[2] = pose[7 * i + 2];
    rotationMatrix(pose[7 * i + 3], pose[7 * i + 4], pose[7 * i + 5], pose[7 * i + 6], this.r);
    return this;
  }

  support(dir: Float64Array, out: Float64Array, o: number): void {
    const { r, p, local, direction } = this;
    const x = dir[0];
    const y = dir[1];
    const z = dir[2];
    // The direction in the body's frame (R^T), the core's support there, back to world
    direction[0] = r[0] * x + r[3] * y + r[6] * z;
    direction[1] = r[1] * x + r[4] * y + r[7] * z;
    direction[2] = r[2] * x + r[5] * y + r[8] * z;
    KERNELS[this.data.kinds[this.index]].support(this.data, this.index, direction, local);
    out[o] = r[0] * local[0] + r[1] * local[1] + r[2] * local[2] + p[0];
    out[o + 1] = r[3] * local[0] + r[4] * local[1] + r[5] * local[2] + p[1];
    out[o + 2] = r[6] * local[0] + r[7] * local[1] + r[8] * local[2] + p[2];
  }
}

export const SPHERE = 0;
export const CAPSULE = 1;
export const BOX = 2;

/** A query shape at a pose, moved by an offset (a sweep's travel). */
export class QuerySupport implements Support {
  type = SPHERE;
  /** Sphere and capsule radius; 0 for a box. */
  radius = 0;
  /** Capsule: half the distance between its cap centres. Box: half extents in hx, hy, hz. */
  hx = 0;
  hy = 0;
  hz = 0;
  readonly r = new Float64Array(9);
  readonly c = new Float64Array(3);
  /** Added to the centre. */
  readonly offset = new Float64Array(3);

  support(dir: Float64Array, out: Float64Array, o: number): void {
    const { r, c, offset } = this;
    const x = dir[0];
    const y = dir[1];
    const z = dir[2];
    const cx = c[0] + offset[0];
    const cy = c[1] + offset[1];
    const cz = c[2] + offset[2];
    if (this.type === SPHERE) {
      out[o] = cx;
      out[o + 1] = cy;
      out[o + 2] = cz;
    } else if (this.type === CAPSULE) {
      // The cap centre on the side of the direction, along the local y axis
      const s = (r[1] * x + r[4] * y + r[7] * z >= 0 ? this.hy : -this.hy);
      out[o] = cx + r[1] * s;
      out[o + 1] = cy + r[4] * s;
      out[o + 2] = cz + r[7] * s;
    } else {
      const lx = r[0] * x + r[3] * y + r[6] * z >= 0 ? this.hx : -this.hx;
      const ly = r[1] * x + r[4] * y + r[7] * z >= 0 ? this.hy : -this.hy;
      const lz = r[2] * x + r[5] * y + r[8] * z >= 0 ? this.hz : -this.hz;
      out[o] = cx + r[0] * lx + r[1] * ly + r[2] * lz;
      out[o + 1] = cy + r[3] * lx + r[4] * ly + r[5] * lz;
      out[o + 2] = cz + r[6] * lx + r[7] * ly + r[8] * lz;
    }
  }

  /** World bounds of the shape at its pose (and, swept, at pose + travel) into out[0..6]. */
  bounds(out: Float64Array, tx = 0, ty = 0, tz = 0): void {
    const { r, c } = this;
    for (let k = 0; k < 3; k++) {
      let e = this.radius;
      if (this.type === CAPSULE) e += Math.abs(r[3 * k + 1]) * this.hy;
      else if (this.type === BOX) e += Math.abs(r[3 * k]) * this.hx + Math.abs(r[3 * k + 1]) * this.hy + Math.abs(r[3 * k + 2]) * this.hz;
      const t = k === 0 ? tx : k === 1 ? ty : tz;
      out[k] = c[k] - e + Math.min(0, t);
      out[3 + k] = c[k] + e + Math.max(0, t);
    }
  }
}
