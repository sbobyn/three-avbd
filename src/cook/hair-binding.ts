// Bind once in world space. Each render vertex follows two adjacent guide particles
// with weights (1 - t, t), plus a rotated offset that preserves card width.
import { Quaternion, Vector3 } from 'three';
import { TriangleBvh } from '../queries/bvh.ts';
import { add, dot, length, mul, sub, type Triangle, type Vec3 } from '../queries/geometry.ts';

export interface HairBinding {
  readonly verts: number;
  readonly guideVertices: number;
  /** Index of the first particle, never the tip of a guide. */
  readonly starts: Uint32Array;
  readonly t: Float32Array;
  readonly offsets: Float32Array;
  /** Packed rest tangent xyz, or rest frame xyzw when twist is enabled. */
  readonly frames: Float32Array;
  readonly twist: boolean;
  readonly worstDistance: number;
}

function check(ok: boolean, what: string): asserts ok {
  if (!ok) throw new RangeError('Invalid hair ' + what);
}
function frame(q: Quaternion, data: Float32Array, index: number) {
  q.fromArray(data, index);
  check(Math.abs(q.lengthSq() - 1) < 1e-3, 'orientation');
  return q.normalize();
}

/**
 * Bind packed render xyz to the nearest rest segment within maxDistance (metres).
 * Supply a zero-based guide per render vertex to keep overlapping cards distinct.
 * For twist, pass orientations from the matching initial StrandRead (xyzw per
 * guide particle, including unused tip slots). Otherwise use shortest-arc bending.
 */
export function bindHairMesh(
  guides: { verts: number; positions: Float32Array; orientations?: Float32Array },
  render: ArrayLike<number>, maxDistance: number, guideIndices?: ArrayLike<number>,
): HairBinding {
  const { verts, positions, orientations } = guides;
  check(Number.isInteger(verts) && verts >= 2 && verts <= 64, 'guide size');
  check(positions instanceof Float32Array && positions.length > 0 && positions.length % (3 * verts) === 0, 'guide topology');
  const guideVertices = positions.length / 3, twist = orientations !== undefined;
  if (twist) check(orientations instanceof Float32Array && orientations.length === 4 * guideVertices, 'rest orientations');
  check(Number.isFinite(maxDistance) && maxDistance >= 0, 'distance');
  check(Number.isSafeInteger(render.length) && render.length > 0 && render.length % 3 === 0, 'render xyz');
  const count = render.length / 3;
  if (guideIndices !== undefined) check(guideIndices.length === count, 'guide assignments');
  const point = (a: ArrayLike<number>, i: number): Vec3 => [a[i], a[i + 1], a[i + 2]];
  // Only the BVH bounding boxes are used. Duplicate the end to bound a segment.
  const segments: Triangle[] = [];
  const q = new Quaternion();
  for (let i = 0; i < guideVertices; i++) {
    const a = point(positions, i * 3);
    check(a.every(x => Math.abs(x) <= 1e6), 'guide position');
    if (i % verts === verts - 1) continue;
    const b = point(positions, (i + 1) * 3);
    check(length(sub(b, a)) >= 1e-6, 'segment length');
    if (twist) frame(q, orientations, i * 4);
    segments.push([a, b, b]);
  }
  const tree = guideIndices === undefined ? new TriangleBvh(segments) : undefined;
  const starts = new Uint32Array(count), t = new Float32Array(count);
  const offsets = new Float32Array(3 * count), frames = new Float32Array((twist ? 4 : 3) * count);
  let worstDistance = 0;
  for (let i = 0; i < count; i++) {
    const p = point(render, i * 3);
    check(p.every(x => Number.isFinite(x) && Number.isFinite(Math.fround(x))), 'render position');
    let chosen = Infinity, best = Infinity;
    const test = (id: number) => {
      const [a, b] = segments[id], d = sub(b, a);
      const u = Math.min(1, Math.max(0, dot(sub(p, a), d) / dot(d, d)));
      const distance = length(sub(p, add(a, mul(d, u))));
      if (distance > maxDistance || distance > best || (distance === best && id >= chosen)) return;
      best = distance;
      chosen = id;
      t[i] = u;
    };
    if (guideIndices !== undefined) {
      const g = guideIndices[i];
      check(Number.isInteger(g) && g >= 0 && g < guideVertices / verts, 'guide index');
      for (let j = 0; j < verts - 1; j++) test(g * (verts - 1) + j);
    } else {
      // Most fitted hair vertices sit close to a segment, even when the
      // permitted offset is large. A hit only certifies the nearest segment
      // once the search radius contains its full Euclidean distance.
      let radius = Math.min(.004,maxDistance);
      for (;;) {
        tree!.visit(p, [0, 0, 0], radius, () => 0, test);
        if (best <= radius || radius === maxDistance) break;
        radius = Math.min(radius*3,maxDistance);
      }
    }
    if (!Number.isFinite(best)) throw new RangeError(`Hair vertex ${i} outside binding distance`);
    worstDistance = Math.max(worstDistance, best);
    starts[i] = chosen + Math.floor(chosen / (verts - 1));
    const [a, b] = segments[chosen], d = sub(b, a);
    // Reconstruct with the stored f32 weight to avoid drift on long segments.
    offsets.set(sub(p, add(a, mul(d, t[i]))), i * 3);
    if (twist) frames.set(orientations.subarray(starts[i] * 4, starts[i] * 4 + 4), i * 4);
    else frames.set(mul(d, 1 / length(d)), i * 3);
  }
  return { verts, guideVertices, starts, t, offsets, frames, twist, worstDistance };
}

/**
 * CPU deformation from a StrandRead in the same guide order. Returns packed world
 * xyz. Use an independent Three position array as out and mark it dirty on success.
 * Only particle count can be checked at runtime. Rebind after changing the groom.
 */
export function deformHairMesh(
  binding: HairBinding, read: { positions: Float32Array; orientations?: Float32Array },
  out?: Float32Array,
): Float32Array {
  const { verts, guideVertices, starts, t, offsets, frames, twist } = binding;
  const { positions, orientations } = read;
  check(Number.isInteger(verts) && verts >= 2 && verts <= 64 && guideVertices > 0 && guideVertices % verts === 0, 'guide topology');
  check(positions instanceof Float32Array && positions.length === 4 * guideVertices, 'read positions');
  if (twist) check(orientations instanceof Float32Array && orientations.length === positions.length, 'read orientations');
  check(starts instanceof Uint32Array && starts.length > 0 && typeof twist === 'boolean', 'binding');
  const n = starts.length;
  check(t instanceof Float32Array && t.length === n && offsets instanceof Float32Array && offsets.length === n * 3
    && frames instanceof Float32Array && frames.length === n * (twist ? 4 : 3), 'binding shape');
  const result = out ?? new Float32Array(n * 3);
  check(result instanceof Float32Array && result.length === n * 3, 'output shape');
  for (const a of [positions, orientations, starts, t, offsets, frames]) check(a?.buffer !== result.buffer, 'output alias');
  const a = new Vector3(), d = new Vector3(), v = new Vector3(), q = new Quaternion(), rest = new Quaternion();
  for (let i = 0; i < n; i++) {
    const start = starts[i], k = start * 4;
    check(start < guideVertices && start % verts !== verts - 1 && t[i] >= 0 && t[i] <= 1, 'segment binding');
    a.fromArray(positions, k);
    d.fromArray(positions, k + 4).sub(a);
    check(d.lengthSq() > 0, 'deformed segment length');
    a.addScaledVector(d, t[i]);
    if (twist) frame(q, orientations!, k).multiply(frame(rest, frames, i * 4).invert());
    else {
      v.fromArray(frames, i * 3);
      check(Math.abs(v.lengthSq() - 1) < 1e-5, 'rest tangent');
      q.setFromUnitVectors(v.normalize(), d.normalize());
    }
    v.fromArray(offsets, i * 3).applyQuaternion(q).add(a);
    check(Number.isFinite(Math.fround(v.x)) && Number.isFinite(Math.fround(v.y)) && Number.isFinite(Math.fround(v.z)), 'deformed vertex');
    v.toArray(result, i * 3);
  }
  return result;
}
