import type { ShapeKernel } from './data.ts';

/**
 * A capsule (STE-3340): the points within `radius` of the segment from (0, -h, 0) to (0, h, 0) in the
 * body's frame. Its core is that segment (`params[0]` is `h`, 0 for a sphere's shape), `radius` its
 * radius, so overlaps, sweeps and closest points are GJK on a segment grown by a radius, like the
 * capsule query shape. The record is `size = [2r, 2(h + r), 2r]`.
 */
export const capsuleKernel: ShapeKernel = {
  shape: 'capsule',
  encode(source, d, i) {
    const r = 0.5 * source.size[0];
    d.radius[i] = r;
    d.params[3 * i] = Math.max(0.5 * source.size[1] - r, 0);
    d.params[3 * i + 1] = d.params[3 * i + 2] = 0;
  },
  localBounds(d, i, out) {
    const r = d.radius[i];
    const e = d.params[3 * i] + r;
    out[0] = out[2] = -r;
    out[1] = -e;
    out[3] = out[5] = r;
    out[4] = e;
  },
  worldBounds(d, i, m, out) {
    // The segment's end farthest along each world axis, grown by the radius: |R_k,y| h + r (not
    // the turned bounding box of the cylinder, which is looser as soon as the capsule leans)
    const h = d.params[3 * i];
    const r = d.radius[i];
    for (let k = 0; k < 3; k++) {
      const e = Math.abs(m[3 * k + 1]) * h + r;
      out[k] = -e;
      out[3 + k] = e;
    }
  },
  support(d, i, dir, out) {
    out[0] = out[2] = 0;
    out[1] = dir[1] >= 0 ? d.params[3 * i] : -d.params[3 * i];
  },
  ray(d, i, ray, out) {
    const h = d.params[3 * i];
    const r = d.radius[i];
    const ox = ray[0];
    const oy = ray[1];
    const oz = ray[2];
    const dx = ray[3];
    const dy = ray[4];
    const dz = ray[5];
    const r2 = r * r;
    // Starting within the radius of the segment: inside
    const cy = oy > h ? oy - h : oy < -h ? oy + h : 0;
    if (ox * ox + cy * cy + oz * oz <= r2) {
      out[0] = -dx;
      out[1] = -dy;
      out[2] = -dz;
      out[3] = 0;
      return true;
    }
    // The first of the surface parts the ray crosses: the cylinder's side (|y| <= h) and the two
    // end balls (their outer halves). Both roots of each, so a ray that leaves the infinite
    // cylinder inside the straight part, having entered through a cap, is not missed or misplaced.
    let best = Infinity;
    const a = dx * dx + dz * dz;
    if (a > 0) {
      const b = ox * dx + oz * dz;
      const c = ox * ox + oz * oz - r2;
      const disc = b * b - a * c;
      if (disc >= 0) {
        // The stable pair of roots (no cancellation when the ray runs nearly along the axis)
        const q = -(b + (b >= 0 ? Math.sqrt(disc) : -Math.sqrt(disc)));
        const t0 = q / a;
        const t1 = q !== 0 ? c / q : t0;
        for (let k = 0; k < 2; k++) {
          const t = k === 0 ? t0 : t1;
          if (t >= 0 && t < best) {
            const y = oy + dy * t;
            if (y >= -h && y <= h) best = t;
          }
        }
      }
    }
    const bo = ox * dx + oz * dz;
    for (let end = -1; end <= 1; end += 2) {
      // The ball about (0, end h, 0): its roots, kept where the point is on the outer half
      const py = oy - end * h;
      const b = bo + py * dy;
      const c = ox * ox + py * py + oz * oz - r2;
      const disc = b * b - c;
      if (disc < 0) continue;
      const s = Math.sqrt(disc);
      const q = -(b + (b >= 0 ? s : -s));
      for (let k = 0; k < 2; k++) {
        const t = k === 0 ? q : q !== 0 ? c / q : q;
        if (t >= 0 && t < best && (oy + dy * t) * end >= h) best = t;
      }
    }
    // Nothing crossed (best is still Infinity: with an unbounded reach that is not a hit) or beyond the reach
    if (best === Infinity || best > ray[6]) return false;
    const y = oy + dy * best;
    const ny = y - (y > h ? h : y < -h ? -h : y);
    out[0] = (ox + dx * best) / r;
    out[1] = ny / r;
    out[2] = (oz + dz * best) / r;
    out[3] = best;
    return true;
  },
  exitNormal(d, i, p, out) {
    // Away from the nearest point of the segment: the surface is that far along it, the nearest of all
    const h = d.params[3 * i];
    const qy = p[1] > h ? h : p[1] < -h ? -h : p[1];
    const nx = p[0];
    const ny = p[1] - qy;
    const nz = p[2];
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 0) {
      out[0] = nx / l;
      out[1] = ny / l;
      out[2] = nz / l;
    } else {
      // On the segment itself: any way round is as near (a sphere's shape keeps its own up)
      out[0] = h > 0 ? 1 : 0;
      out[1] = h > 0 ? 0 : 1;
      out[2] = 0;
    }
  },
};
