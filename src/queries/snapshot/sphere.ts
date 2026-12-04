import type { ShapeKernel } from './data.ts';

/** A sphere: its core is its centre, `radius` is its radius. */
export const sphereKernel: ShapeKernel = {
  shape: 'sphere',
  encode(source, d, i) {
    d.radius[i] = 0.5 * source.size[0];
    d.params[3 * i] = d.params[3 * i + 1] = d.params[3 * i + 2] = 0;
  },
  localBounds(d, i, out) {
    const r = d.radius[i];
    out[0] = out[1] = out[2] = -r;
    out[3] = out[4] = out[5] = r;
  },
  support(_d, _i, _dir, out) {
    out[0] = out[1] = out[2] = 0;
  },
  ray(d, i, ray, out) {
    const r = d.radius[i];
    const b = ray[0] * ray[3] + ray[1] * ray[4] + ray[2] * ray[5];
    const c = ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2] - r * r;
    const disc = b * b - c;
    if (disc < 0) return false;
    if (c <= 0) {
      out[0] = -ray[3];
      out[1] = -ray[4];
      out[2] = -ray[5];
      out[3] = 0;
      return true;
    }
    const t = -b - Math.sqrt(disc);
    if (t < 0 || t > ray[6]) return false;
    out[0] = (ray[0] + ray[3] * t) / r;
    out[1] = (ray[1] + ray[4] * t) / r;
    out[2] = (ray[2] + ray[5] * t) / r;
    out[3] = t;
    return true;
  },
  exitNormal(_d, _i, p, out) {
    const l = Math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    if (l > 0) {
      out[0] = p[0] / l;
      out[1] = p[1] / l;
      out[2] = p[2] / l;
    } else {
      out[0] = 0;
      out[1] = 1;
      out[2] = 0;
    }
  },
};
