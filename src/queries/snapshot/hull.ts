import type { HullData, HullSource, ShapeKernel } from './data.ts';

/** Copy a hull's vertices and face planes to f64. */
export function copyHull(source: HullSource): HullData {
  const count = source.vertices.length / 3;
  const vertices = Float64Array.from(source.vertices);
  const faces = source.faces.length;
  const normals = new Float64Array(3 * faces);
  const offsets = new Float64Array(faces);
  source.faces.forEach((f, k) => {
    normals.set([f.normal[0], f.normal[1], f.normal[2]], 3 * k);
    offsets[k] = f.d;
  });
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < count; v++) {
    for (let k = 0; k < 3; k++) {
      min[k] = Math.min(min[k], vertices[3 * v + k]);
      max[k] = Math.max(max[k], vertices[3 * v + k]);
    }
  }
  return { vertices, count, normals, offsets, faces, min, max };
}

/** A convex hull: params[0] is the index of its data; its core is itself. */
export const hullKernel: ShapeKernel = {
  shape: 'hull',
  encode(source, d, i, ctx) {
    if (!source.hull) throw new Error('querySnapshot: a hull body without its hull');
    d.params[3 * i] = ctx.hull(source.hull);
    d.params[3 * i + 1] = d.params[3 * i + 2] = 0;
    d.radius[i] = 0;
  },
  localBounds(d, i, out) {
    const h = d.hulls[d.params[3 * i]];
    out[0] = h.min[0];
    out[1] = h.min[1];
    out[2] = h.min[2];
    out[3] = h.max[0];
    out[4] = h.max[1];
    out[5] = h.max[2];
  },
  support(d, i, dir, out) {
    const { vertices, count } = d.hulls[d.params[3 * i]];
    const x = dir[0];
    const y = dir[1];
    const z = dir[2];
    let best = -Infinity;
    let at = 0;
    for (let v = 0; v < count; v++) {
      const s = vertices[3 * v] * x + vertices[3 * v + 1] * y + vertices[3 * v + 2] * z;
      if (s > best) {
        best = s;
        at = v;
      }
    }
    out[0] = vertices[3 * at];
    out[1] = vertices[3 * at + 1];
    out[2] = vertices[3 * at + 2];
  },
  ray(d, i, ray, out) {
    // The solid as the planes of its faces: entered through the last plane crossed inwards, left
    // through the first crossed outwards
    const { normals, offsets, faces } = d.hulls[d.params[3 * i]];
    let tin = -Infinity;
    let tout = Infinity;
    let face = -1;
    for (let k = 0; k < faces; k++) {
      const nx = normals[3 * k];
      const ny = normals[3 * k + 1];
      const nz = normals[3 * k + 2];
      const denom = nx * ray[3] + ny * ray[4] + nz * ray[5];
      const dist = offsets[k] - (nx * ray[0] + ny * ray[1] + nz * ray[2]);
      if (Math.abs(denom) < 1e-12) {
        if (dist < 0) return false;
        continue;
      }
      const s = dist / denom;
      if (denom < 0) {
        if (s > tin) {
          tin = s;
          face = k;
        }
      } else if (s < tout) tout = s;
      if (tin > tout) return false;
    }
    if (tout < 0) return false;
    if (tin <= 0 || face < 0) {
      out[0] = -ray[3];
      out[1] = -ray[4];
      out[2] = -ray[5];
      out[3] = 0;
      return true;
    }
    if (tin > ray[6]) return false;
    out[0] = normals[3 * face];
    out[1] = normals[3 * face + 1];
    out[2] = normals[3 * face + 2];
    out[3] = tin;
    return true;
  },
  exitNormal(d, i, p, out) {
    const { normals, offsets, faces } = d.hulls[d.params[3 * i]];
    let best = -Infinity;
    let at = 0;
    for (let k = 0; k < faces; k++) {
      const s = normals[3 * k] * p[0] + normals[3 * k + 1] * p[1] + normals[3 * k + 2] * p[2] - offsets[k];
      if (s > best) {
        best = s;
        at = k;
      }
    }
    out[0] = normals[3 * at];
    out[1] = normals[3 * at + 1];
    out[2] = normals[3 * at + 2];
  },
};
