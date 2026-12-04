import type { ShapeKernel } from './data.ts';

/** A box: params are its half extents, its core is itself. */
export const boxKernel: ShapeKernel = {
  shape: 'box',
  encode(source, d, i) {
    for (let k = 0; k < 3; k++) d.params[3 * i + k] = 0.5 * source.size[k];
    d.radius[i] = 0;
  },
  localBounds(d, i, out) {
    for (let k = 0; k < 3; k++) {
      out[k] = -d.params[3 * i + k];
      out[3 + k] = d.params[3 * i + k];
    }
  },
  support(d, i, dir, out) {
    for (let k = 0; k < 3; k++) out[k] = dir[k] >= 0 ? d.params[3 * i + k] : -d.params[3 * i + k];
  },
  ray(d, i, ray, out) {
    // Slabs: the last one entered, the first one left
    let tin = -Infinity;
    let tout = Infinity;
    let axis = -1;
    let sign = 0;
    for (let k = 0; k < 3; k++) {
      const h = d.params[3 * i + k];
      const o = ray[k];
      const v = ray[3 + k];
      if (Math.abs(v) < 1e-12) {
        if (o < -h || o > h) return false;
        continue;
      }
      let a = (-h - o) / v;
      let b = (h - o) / v;
      let s = -1;
      if (a > b) {
        const t = a;
        a = b;
        b = t;
        s = 1;
      }
      // Entering through the face on the side the ray comes from: its outward normal is s on that axis
      if (a > tin) {
        tin = a;
        axis = k;
        sign = s;
      }
      if (b < tout) tout = b;
      if (tin > tout) return false;
    }
    if (tout < 0) return false;
    if (tin <= 0 || axis < 0) {
      out[0] = -ray[3];
      out[1] = -ray[4];
      out[2] = -ray[5];
      out[3] = 0;
      return true;
    }
    if (tin > ray[6]) return false;
    out[0] = out[1] = out[2] = 0;
    out[axis] = sign;
    out[3] = tin;
    return true;
  },
  exitNormal(d, i, p, out) {
    // The face the point is nearest (least inside)
    let axis = 0;
    let best = -Infinity;
    for (let k = 0; k < 3; k++) {
      const depth = Math.abs(p[k]) - d.params[3 * i + k];
      if (depth > best) {
        best = depth;
        axis = k;
      }
    }
    out[0] = out[1] = out[2] = 0;
    out[axis] = p[axis] >= 0 ? 1 : -1;
  },
};
