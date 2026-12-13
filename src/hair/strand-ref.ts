// A CPU mirror of the per-strand kernel (./strand-wgsl.ts), in f64, for the GPU test's diff of single frames: the same
// substeps, iterations, colour order, contact projection and friction, written plainly. Not a solver anyone steps.

import type { StrandBuffers, StrandFrameParams } from './strand-solver.ts';

type V3 = [number, number, number];
type Q = [number, number, number, number];

const qmul = (a: ArrayLike<number>, b: ArrayLike<number>): Q => [
  a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]),
  a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]),
  a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]),
  a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
];
const qconj = (q: ArrayLike<number>): Q => [-q[0], -q[1], -q[2], q[3]];
const dot4 = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: ArrayLike<number>, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const len = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
function qrotate(q: ArrayLike<number>, v: ArrayLike<number>): V3 {
  const t: V3 = [2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])];
  return [v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]), v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]), v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0])];
}

/** One frame of the kernel on every strand of `b` (changed in place), as the GPU runs it, in f64. */
export function strandFrameRef(b: StrandBuffers, p: StrandFrameParams): void {
  const { strands, verts: n, substeps: K, iterations: N, h, damp, contact, friction, gravity, adaptive } = p;
  const gl = Math.hypot(...gravity);
  const headPos = (u: number): V3 => add(p.headPos0, scale(sub(p.headPos1, p.headPos0), u));
  const headRot = (u: number): Q => {
    const a = p.headRot0;
    const s = dot4(a, p.headRot1) >= 0 ? 1 : -1;
    const m: Q = [0, 1, 2, 3].map((k) => a[k] + (s * p.headRot1[k] - a[k]) * u) as Q;
    const l = Math.hypot(...m);
    return m.map((c) => c / l) as Q;
  };
  const collide = (xIn: V3, xStart: V3, p0: V3, r0: Q, p1: V3, r1: Q, normalOnly = false): V3 => {
    let x = xIn;
    for (const c of p.colliders) {
      const a = c.attached ? add(p1, qrotate(r1, c.a)) : c.a;
      const bb = c.attached ? add(p1, qrotate(r1, c.b)) : c.b;
      const ab = sub(bb, a);
      const l2 = dot(ab, ab);
      const s = l2 > 0 ? Math.min(1, Math.max(0, dot(sub(x, a), ab) / l2)) : 0;
      const pt = add(a, scale(ab, s));
      const r = c.radius + contact;
      const d = sub(x, pt);
      const dist = len(d);
      if (dist >= r) continue;
      const nrm: V3 = dist > 1e-12 ? scale(d, 1 / dist) : [0, 1, 0];
      const depth = r - dist;
      x = add(x, scale(nrm, depth));
      if (normalOnly) continue;
      const was = c.attached ? add(p0, qrotate(r0, qrotate(qconj(r1), sub(x, p1)))) : x;
      const rel = sub(sub(x, xStart), sub(x, was));
      const tang = sub(rel, scale(nrm, dot(rel, nrm)));
      const tl = len(tang);
      const cone = friction * depth;
      x = tl <= cone ? sub(x, tang) : sub(x, scale(tang, cone / tl));
    }
    return x;
  };
  for (let strand = 0; strand < strands; strand++) {
    const base = strand * n;
    const at = (arr: Float32Array | Float64Array, i: number) => Array.from(arr.subarray(4 * i, 4 * i + 4));
    const x: V3[] = [], v: V3[] = [], m: number[] = [], q: Q[] = [], vPrev: number[] = [];
    for (let t = 0; t < n; t++) {
      const pp = at(b.pos, base + t);
      x.push([pp[0], pp[1], pp[2]]);
      m.push(pp[3]);
      const vv = at(b.vel, base + t);
      v.push([vv[0], vv[1], vv[2]]);
      vPrev.push(vv[3]);
      q.push(at(b.quat, base + t) as Q);
    }
    const seg = (i: number) => at(b.seg, base + i);
    const restQ = (i: number) => at(b.restQ, base + i);
    const root = at(b.roots, strand);
    for (let k = 0; k < K; k++) {
      const p0 = headPos(k / K), r0 = headRot(k / K), p1 = headPos((k + 1) / K), r1 = headRot((k + 1) / K);
      const xStart = x.map((xx) => [...xx] as V3);
      const y: V3[] = [];
      for (let t = 0; t < n; t++) {
        if (m[t] > 0) {
          v[t] = scale(v[t], damp);
          y.push(add(add(x[t], scale(v[t], h)), scale(gravity, h * h)));
          let w = 1;
          if (adaptive && gl > 0) {
            const vd = dot(v[t], gravity) / gl;
            w = Math.min(1, Math.max(0, (vd - vPrev[t]) / (h * gl)));
            vPrev[t] = vd;
          }
          x[t] = add(add(x[t], scale(v[t], h)), scale(gravity, h * h * w));
        } else {
          if (t === 0) x[t] = add(p1, qrotate(r1, root));
          y.push([...x[t]] as V3);
        }
      }
      for (let it = 0; it < N; it++) {
        for (let colour = 0; colour < 2; colour++) {
          for (let t = colour; t < n; t += 2) {
            if (!(m[t] > 0)) continue;
            const a = m[t] / (h * h);
            let f = scale(sub(x[t], y[t]), -a);
            let H = a;
            const [lB, kB] = seg(t - 1);
            const c0 = sub(scale(sub(x[t], x[t - 1]), 1 / lB), qrotate(q[t - 1], [0, 0, 1]));
            f = sub(f, scale(c0, kB / lB));
            H += kB / (lB * lB);
            if (t + 1 < n) {
              const [l, kss] = seg(t);
              const c1 = sub(scale(sub(x[t + 1], x[t]), 1 / l), qrotate(q[t], [0, 0, 1]));
              f = add(f, scale(c1, kss / l));
              H += kss / (l * l);
            }
            x[t] = collide(add(x[t], scale(f, 1 / H)), xStart[t], p0, r0, p1, r1);
            if (p.refineContacts && it + 1 === N && p.colliders.length > 1) {
              for (let pass = 0; pass < 3; pass++) x[t] = collide(x[t], xStart[t], p0, r0, p1, r1, true);
            }
          }
        }
        for (let parity = 0; parity < 2; parity++) {
          for (let t = parity; t + 1 < n; t += 2) {
            const [l, kss, kPrev] = seg(t);
            const before = t > 0 ? q[t - 1] : r1;
            const bq: Q = [0, 0, 0, 0];
            if (kPrev > 0) {
              const rp = restQ(t);
              const s = dot4(qmul(qconj(before), q[t]), rp) >= 0 ? 1 : -1;
              qmul(before, rp).forEach((c, i) => (bq[i] += kPrev * s * c));
            }
            if (t + 2 < n && seg(t + 1)[2] > 0) {
              const kNext = seg(t + 1)[2], rn = restQ(t + 1);
              const s = dot4(qmul(qconj(q[t]), q[t + 1]), rn) >= 0 ? 1 : -1;
              qmul(q[t + 1], qconj(rn)).forEach((c, i) => (bq[i] += kNext * s * c));
            }
            const nb = Math.hypot(...bq);
            if (!(nb > 0)) continue;
            const e = sub(x[t + 1], x[t]);
            const vq: Q = [(-2 * kss * e[0]) / l, (-2 * kss * e[1]) / l, (-2 * kss * e[2]) / l, 0];
            const lambda = len(vq) + nb;
            const r = qmul(qmul(vq, bq), [0, 0, 1, 0]).map((c, i) => c + lambda * bq[i]) as Q;
            const nr = Math.hypot(...r);
            if (nr > 1e-30 * lambda) q[t] = r.map((c) => c / nr) as Q;
          }
        }
      }
      for (let t = 0; t < n; t++) if (m[t] > 0) v[t] = scale(sub(x[t], xStart[t]), 1 / h);
    }
    for (let t = 0; t < n; t++) {
      b.pos.set([...x[t], m[t]], 4 * (base + t));
      b.vel.set([...v[t], vPrev[t]], 4 * (base + t));
      if (t + 1 < n) b.quat.set(q[t], 4 * (base + t));
    }
  }
}
