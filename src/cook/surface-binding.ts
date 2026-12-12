// Bind in a common rest frame. Project onto the nearest simulation triangle inside a
// caller-selected tolerance. Use separate bindings for overlapping garment layers.
import { TriangleBvh } from '../queries/bvh.ts';
import { closest, cross, dot, length, sub, type Triangle, type Vec3 } from '../queries/geometry.ts';
import type { ClothTopology } from '../lib/cloth-topology.ts';

/** Three particle indices and three weights per render vertex, in render order. */
export function bindSurface(surface: Pick<ClothTopology, 'positions' | 'triangles'>, render: ArrayLike<number>, maxDistance: number) {
  const { positions, triangles } = surface;
  if (!Number.isFinite(maxDistance) || maxDistance < 0) throw new RangeError('Invalid surface distance');
  for (const a of [positions, render]) {
    if (!a.length || a.length % 3) throw new RangeError('Expected xyz positions');
    for (let k = 0; k < a.length; k++) if (!Number.isFinite(Math.fround(a[k]))) throw new RangeError('Invalid surface position');
  }
  if (!triangles.length || triangles.length % 3) throw new RangeError('Expected triangles');
  const point = (a: ArrayLike<number>, i: number): Vec3 => [a[i], a[i + 1], a[i + 2]];
  const faces: Triangle[] = [];
  for (let i = 0; i < triangles.length; i += 3) {
    const face = [0, 1, 2].map(k => {
      const id = triangles[i + k];
      if (!Number.isInteger(id) || id < 0 || id >= positions.length / 3) throw new RangeError('Invalid particle index');
      return point(positions, 3 * id);
    }) as Triangle;
    const u = sub(face[1], face[0]), v = sub(face[2], face[0]);
    if (length(cross(u, v)) <= 1e-10 * Math.max(dot(u, u), dot(v, v))) throw new RangeError('Degenerate simulation triangle');
    faces.push(face);
  }
  const tree = new TriangleBvh(faces);
  const particles = new Uint32Array(render.length), weights = new Float32Array(render.length);
  let worstDistance = 0;
  for (let i = 0; i < render.length; i += 3) {
    const p = point(render, i);
    let best = Infinity, chosen = Infinity;
    tree.visit(p, [0, 0, 0], maxDistance, () => 0, id => {
      const face = faces[id], q = closest(p, face), distance = length(sub(p, q));
      if (distance > maxDistance || distance > best || (distance === best && id >= chosen)) return;
      const a = sub(face[1], face[0]), b = sub(face[2], face[0]), c = sub(q, face[0]);
      const n = cross(a, b), area2 = dot(n, n);
      const s = dot(cross(c, b), n) / area2, t = dot(cross(a, c), n) / area2;
      if (![s, t, distance].every(Number.isFinite)) throw new RangeError('Surface arithmetic failed');
      best = distance;
      chosen = id;
      particles.set(triangles.subarray(3 * id, 3 * id + 3), i);
      weights.set([1 - s - t, s, t], i);
    });
    if (!Number.isFinite(best)) throw new RangeError(`Render vertex ${i / 3} outside binding distance`);
    worstDistance = Math.max(worstDistance, best);
  }
  return { particles, weights, worstDistance };
}
