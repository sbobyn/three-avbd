import { BufferAttribute, BufferGeometry, Vector3 } from 'three';
import { random } from './fit.ts';
import type { HairBinding } from './hair-binding.ts';

export interface HairFollowerOptions {
  /** Base number of ribbons per adjacent guide pair. Default 6. */
  followersPerPair?: number;
  /** Unsigned 32-bit seed. Default 1. */
  seed?: number;
  /** Fractional variation in follower count per pair, 0–1. Default 0.25. Each pair keeps at least one. */
  densityVariation?: number;
  /** Strength of the pull toward the closer guide along the follower, 0–1. Default 0.5. */
  clumping?: number;
  /** Ribbon width at the root in metres. Default 0.001. */
  width?: number;
  /** Maximum fraction of width removed at the tip, 0–1. Default 0.95. */
  taper?: number;
  /** Fractional variation of taper strength between followers, 0–1. Default 0.15. */
  taperVariation?: number;
  /** Preferred root width direction in world space. Default [1, 0, 0]. */
  axis?: readonly [number, number, number];
}

const MAX_VERTICES = 1 << 20;

function check(ok: boolean, what: string): asserts ok {
  if (!ok) throw new RangeError('Invalid hair follower ' + what);
}

/**
 * Cook indexed ribbons from consecutive guide pairs in each ordered group.
 * Groups use zero-based indices into the packed world-space groom. Each guide
 * must have the same number of root-to-tip samples. Both bindings reconstruct
 * the same rest geometry. Mix their deformed positions using blend per vertex.
 */
export function createHairFollowers(
  groom: { positions: Float32Array; verts: number; orientations?: Float32Array },
  groups: readonly (readonly number[])[],
  {
    followersPerPair = 6, seed = 1, densityVariation = 0.25, clumping = 0.5,
    width = 0.001, taper = 0.95, taperVariation = 0.15, axis = [1, 0, 0],
  }: HairFollowerOptions = {},
): { geometry: BufferGeometry; bindingA: HairBinding; bindingB: HairBinding; blend: Float32Array } {
  const { positions, verts, orientations } = groom;
  check(Number.isInteger(verts) && verts >= 2 && verts <= 64, 'guide size');
  check(positions instanceof Float32Array, 'guide topology');
  const guideVertices = positions.length / 3, twist = orientations !== undefined;
  check(guideVertices > 0 && guideVertices <= MAX_VERTICES && guideVertices % verts === 0, 'guide topology');
  check(!twist || (orientations instanceof Float32Array && orientations.length === guideVertices * 4), 'rest orientations');
  check(Number.isSafeInteger(followersPerPair) && followersPerPair > 0 && followersPerPair * verts * 2 <= MAX_VERTICES,
    'count per pair');
  check(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, 'seed');
  check([densityVariation, clumping, taper, taperVariation].every(x => Number.isFinite(x) && x >= 0 && x <= 1), 'variation');
  check(Number.isFinite(width) && width > 0 && width <= 1, 'width');
  check(axis.length === 3, 'axis');
  const axisLength = Math.hypot(axis[0], axis[1], axis[2]);
  check(Number.isFinite(axisLength) && axisLength >= 1e-6, 'axis');
  check(Array.isArray(groups) && groups.length > 0, 'groups');

  const rand = random(seed);
  const pairs: { a: number; b: number; count: number }[] = [];
  let ribbons = 0;
  for (const group of groups) {
    check(Array.isArray(group) && group.length >= 2, 'group');
    for (let i = 0; i < group.length; i++) {
      const guide = group[i];
      check(Number.isInteger(guide) && guide >= 0 && guide < guideVertices / verts, 'guide index');
      if (!i) continue;
      check(guide !== group[i - 1], 'guide pair');
      const count = Math.max(1, Math.round(followersPerPair * (1 + densityVariation * (2 * rand() - 1))));
      ribbons += count;
      check(ribbons * verts * 2 <= MAX_VERTICES, 'vertex count');
      pairs.push({ a: group[i - 1] * verts, b: guide * verts, count });
    }
  }

  const tangent = new Vector3(), origin = new Vector3();
  const frames = orientations ?? new Float32Array(guideVertices * 3);
  const frameSize = twist ? 4 : 3;
  for (let i = 0; i < guideVertices; i++) {
    origin.fromArray(positions, i * 3);
    check(Math.abs(origin.x) <= 1e6 && Math.abs(origin.y) <= 1e6 && Math.abs(origin.z) <= 1e6, 'guide position');
    if (i % verts === verts - 1) continue;
    tangent.fromArray(positions, (i + 1) * 3).sub(origin);
    check(tangent.lengthSq() >= 1e-12, 'segment length');
    if (twist) {
      const k = i * 4;
      const norm = frames[k] ** 2 + frames[k+1] ** 2 + frames[k+2] ** 2 + frames[k+3] ** 2;
      check(Math.abs(norm - 1) < 1e-3, 'orientation');
    } else tangent.normalize().toArray(frames, i * 3);
  }

  const vertexCount = ribbons * verts * 2;
  const xyz = new Float32Array(vertexCount * 3), uv = new Float32Array(vertexCount * 2);
  const indices = new Uint32Array(ribbons * (verts - 1) * 6), blend = new Float32Array(vertexCount);
  const makeBinding = () => ({
    verts, guideVertices, starts: new Uint32Array(vertexCount), t: new Float32Array(vertexCount),
    offsets: new Float32Array(vertexCount * 3), frames: new Float32Array(vertexCount * frameSize), twist, worstDistance: 0,
  });
  const bindingA = makeBinding(), bindingB = makeBinding();
  const bindings = [bindingA, bindingB];
  const center = new Vector3(), other = new Vector3(), side = new Vector3(), edge = new Vector3();
  const centers = new Float64Array(verts * 3), weights = new Float32Array(verts);
  let vertex = 0, index = 0;
  for (const { a, b, count } of pairs) {
    for (let follower = 0; follower < count; follower++) {
      const root = (follower + 0.2 + 0.6 * rand()) / count;
      const target = root < 0.5 ? 0 : 1;
      const pull = clumping * (0.65 + 0.35 * rand());
      const narrowing = taper * (1 - taperVariation * rand());
      side.set(axis[0] / axisLength, axis[1] / axisLength, axis[2] / axisLength);
      for (let j = 0; j < verts; j++) {
        const v = j / (verts - 1);
        weights[j] = root + (target - root) * pull * v * v;
        center.fromArray(positions, (a + j) * 3);
        other.fromArray(positions, (b + j) * 3);
        center.lerp(other, weights[j]).toArray(centers, j * 3);
      }

      for (let j = 0; j < verts; j++) {
        const v = j / (verts - 1), segment = Math.min(j, verts - 2), tip = j === verts - 1;
        center.fromArray(centers, j * 3);
        tangent.fromArray(centers, (segment + 1) * 3).sub(other.fromArray(centers, segment * 3));
        if (tangent.lengthSq() < 1e-12) {
          const guide = (weights[j] < 0.5 ? a : b) + segment;
          tangent.fromArray(positions, (guide + 1) * 3).sub(other.fromArray(positions, guide * 3));
        }
        tangent.normalize();
        side.addScaledVector(tangent, -tangent.dot(side));
        if (side.lengthSq() < 1e-8) {
          if (Math.abs(tangent.y) < 0.9) side.set(0, 1, 0);
          else side.set(0, 0, 1);
          side.cross(tangent);
        }
        side.normalize();
        const halfWidth = 0.5 * width * (1 - narrowing * v * v);
        for (let u = 0; u < 2; u++) {
          edge.copy(center).addScaledVector(side, u ? halfWidth : -halfWidth).toArray(xyz, (vertex + u) * 3);
          uv[(vertex + u) * 2] = u;
          uv[(vertex + u) * 2 + 1] = 1 - v;
          blend[vertex + u] = weights[j];
        }
        for (const binding of bindings) {
          const guide = binding === bindingA ? a : b;
          const start = guide + segment, rest = start * frameSize;
          origin.fromArray(positions, (guide + j) * 3);
          for (let u = 0; u < 2; u++) {
            const k = vertex + u;
            binding.starts[k] = start;
            binding.t[k] = tip ? 1 : 0;
            edge.fromArray(xyz, k * 3).sub(origin).toArray(binding.offsets, k * 3);
            binding.worstDistance = Math.max(binding.worstDistance, edge.length());
            for (let f = 0; f < frameSize; f++) binding.frames[k * frameSize + f] = frames[rest + f];
          }
        }
        if (j) {
          indices.set([vertex-2, vertex-1, vertex, vertex, vertex-1, vertex+1], index);
          index += 6;
        }
        vertex += 2;
      }
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(xyz, 3));
  geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  geometry.setIndex(new BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  return { geometry, bindingA, bindingB, blend };
}
