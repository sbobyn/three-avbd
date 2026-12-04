// Bulk target poses (D2-1, docs/SKELETON_COUPLING_DESIGN.md §2.2): validation and packing of a
// target group's poses, from 7 numbers per target (position xyz, rotation xyzw) or 16 per target
// (a column-major 4x4 world matrix, as Three.js's Object3D.matrixWorld.elements), into the group's
// preallocated 7-per-target Float64Array. No allocation per target. Nothing is written to `out`
// unless every target passes (the caller packs into a scratch array and copies on success).

const finiteF32 = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(Math.fround(v));

/**
 * The length of (a, b, c, d): sqrt of the sum of squares, with Math.hypot only when that over- or
 * underflows. Math.hypot boxes each argument (V8 allocates a heap number per double passed to it,
 * about 300 bytes a matrix), and a frame's poses are packed with no allocation (D2-6).
 */
const length4 = (a: number, b: number, c: number, d: number): number => {
  const s = a * a + b * b + c * c + d * d;
  return s < Infinity && s > 1e-280 ? Math.sqrt(s) : Math.hypot(a, b, c, d);
};

/** Poses as 7 numbers per target: position finite f32, rotation finite f32 and normalised (the packing World.addTarget and Target.set do per target). */
export function packPoses(poses: ArrayLike<number>, count: number, out: Float64Array, what: string): void {
  if (poses === null || typeof poses !== 'object' || poses.length !== 7 * count) throw new TypeError(`${what}: poses hold 7 numbers per target (position xyz, rotation xyzw): ${count} targets take ${7 * count} numbers`);
  for (let k = 0; k < count; k++) {
    const o = 7 * k;
    for (let i = 0; i < 7; i++) if (!finiteF32(poses[o + i])) throw new TypeError(`${what}: target ${k}: 7 finite f32 numbers (position xyz, rotation xyzw)`);
    const norm = length4(poses[o + 3], poses[o + 4], poses[o + 5], poses[o + 6]);
    if (!(norm > 0)) throw new RangeError(`${what}: target ${k}: a rotation quaternion is not zero`);
    out[o] = poses[o];
    out[o + 1] = poses[o + 1];
    out[o + 2] = poses[o + 2];
    out[o + 3] = poses[o + 3] / norm;
    out[o + 4] = poses[o + 4] / norm;
    out[o + 5] = poses[o + 5] / norm;
    out[o + 6] = poses[o + 6] / norm;
  }
}

/** The elements of a column-major 4x4 that a pose reads. */
const READ = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];

/** Longest column of a matrix may exceed the shortest by this fraction (a uniform scale only). */
export const MATRIX_SCALE_TOLERANCE = 1e-4;
/** The columns' directions may deviate from orthogonal by this much (|cos of the angle|). */
export const MATRIX_SKEW_TOLERANCE = 1e-3;

/**
 * World matrices (16 numbers per target, column-major): the pose is the translation (elements 12
 * to 14) and the rotation of the upper 3x3 after dividing each column by its length. Refused: a
 * matrix whose three column lengths differ by more than MATRIX_SCALE_TOLERANCE relative (a
 * non-uniform scale has no rigid pose), columns that are not orthogonal within MATRIX_SKEW_TOLERANCE,
 * a zero column, a mirror (negative determinant), and a translation or a column that is not finite
 * (the translation also f32). The last row (elements 3, 7, 11, 15) is not read.
 */
export function packMatrices(matrices: ArrayLike<number>, count: number, out: Float64Array, what: string): void {
  if (matrices === null || typeof matrices !== 'object' || matrices.length !== 16 * count) throw new TypeError(`${what}: matrices hold 16 numbers per target (column-major 4x4): ${count} targets take ${16 * count} numbers`);
  for (let k = 0; k < count; k++) {
    const m = 16 * k;
    for (let j = 0; j < READ.length; j++) if (typeof matrices[m + READ[j]] !== 'number' || !Number.isFinite(matrices[m + READ[j]])) throw new TypeError(`${what}: target ${k}: matrix element ${READ[j]} is not finite`);
    for (let i = 12; i < 15; i++) if (!finiteF32(matrices[m + i])) throw new TypeError(`${what}: target ${k}: the translation is finite f32`);
    const sx = length4(matrices[m], matrices[m + 1], matrices[m + 2], 0);
    const sy = length4(matrices[m + 4], matrices[m + 5], matrices[m + 6], 0);
    const sz = length4(matrices[m + 8], matrices[m + 9], matrices[m + 10], 0);
    const longest = Math.max(sx, sy, sz);
    const shortest = Math.min(sx, sy, sz);
    if (!(shortest > 0) || !Number.isFinite(longest)) throw new RangeError(`${what}: target ${k}: a matrix column has no length (scale 0 or not finite)`);
    if (longest - shortest > MATRIX_SCALE_TOLERANCE * longest) throw new RangeError(`${what}: target ${k}: non-uniform scale (column lengths ${sx}, ${sy}, ${sz}) has no rigid pose; a target takes a rotation and a position (a uniform scale is dropped)`);
    // Rotation matrix R[row][column] from the unit columns
    const r00 = matrices[m] / sx;
    const r10 = matrices[m + 1] / sx;
    const r20 = matrices[m + 2] / sx;
    const r01 = matrices[m + 4] / sy;
    const r11 = matrices[m + 5] / sy;
    const r21 = matrices[m + 6] / sy;
    const r02 = matrices[m + 8] / sz;
    const r12 = matrices[m + 9] / sz;
    const r22 = matrices[m + 10] / sz;
    const skew = Math.max(Math.abs(r00 * r01 + r10 * r11 + r20 * r21), Math.abs(r00 * r02 + r10 * r12 + r20 * r22), Math.abs(r01 * r02 + r11 * r12 + r21 * r22));
    if (skew > MATRIX_SKEW_TOLERANCE) throw new RangeError(`${what}: target ${k}: the matrix's columns are not orthogonal (cos ${skew}): a skewed matrix has no rigid pose`);
    const det = r00 * (r11 * r22 - r21 * r12) - r01 * (r10 * r22 - r20 * r12) + r02 * (r10 * r21 - r20 * r11);
    if (!(det > 0)) throw new RangeError(`${what}: target ${k}: the matrix is a mirror (determinant ${det}): a rotation has none`);
    let w: number;
    let x: number;
    let y: number;
    let z: number;
    const trace = r00 + r11 + r22;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1);
      w = 0.25 / s;
      x = (r21 - r12) * s;
      y = (r02 - r20) * s;
      z = (r10 - r01) * s;
    } else if (r00 > r11 && r00 > r22) {
      const s = 2 * Math.sqrt(1 + r00 - r11 - r22);
      w = (r21 - r12) / s;
      x = 0.25 * s;
      y = (r01 + r10) / s;
      z = (r02 + r20) / s;
    } else if (r11 > r22) {
      const s = 2 * Math.sqrt(1 + r11 - r00 - r22);
      w = (r02 - r20) / s;
      x = (r01 + r10) / s;
      y = 0.25 * s;
      z = (r12 + r21) / s;
    } else {
      const s = 2 * Math.sqrt(1 + r22 - r00 - r11);
      w = (r10 - r01) / s;
      x = (r02 + r20) / s;
      y = (r12 + r21) / s;
      z = 0.25 * s;
    }
    const norm = length4(x, y, z, w);
    const o = 7 * k;
    out[o] = matrices[m + 12];
    out[o + 1] = matrices[m + 13];
    out[o + 2] = matrices[m + 14];
    out[o + 3] = x / norm;
    out[o + 4] = y / norm;
    out[o + 5] = z / norm;
    out[o + 6] = w / norm;
  }
}
