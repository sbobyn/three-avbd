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

// The query shape's support lives in query-shape.ts (the mesh kernel needs it and support.ts needs the kernels)
export { SPHERE, CAPSULE, BOX, QuerySupport } from './query-shape.ts';
