import { BufferAttribute, BufferGeometry, Vector3 } from 'three';
import type { HairBinding } from './hair-binding.ts';

/** Starter ribbons for an authored groom. Supply the preferred width axis in
 * world space. Assign explicitly, so adjacent locks never exchange vertices. */
export function createHairCards(groom: { positions: Float32Array; verts: number; orientations?: Float32Array },
  width = .01, axis: [number, number, number] = [1,0,0]) {
  const { positions, verts } = groom;
  const n = positions.length / 3;
  if (!(positions instanceof Float32Array) || n > 1 << 20 || !Number.isInteger(verts) || verts < 2 || verts > 64 || !n || n % verts ||
      !Number.isFinite(width) || width <= 0 || width > 1 ||
      axis.length !== 3 || !axis.every(Number.isFinite) || !Number.isFinite(Math.hypot(...axis)) || Math.hypot(...axis) < 1e-6)
    throw new RangeError('Invalid hair card parameters');
  const xyz = new Float32Array(n*6), uv = new Float32Array(n*4);
  // Topology is known here. Avoid a proximity search (and accidental jumps across curls).
  const twist = groom.orientations !== undefined;
  if (twist && groom.orientations?.length !== n*4) throw new RangeError('Invalid card orientations');
  const binding: HairBinding = {
    verts, guideVertices: n, starts: new Uint32Array(n*2), t: new Float32Array(n*2),
    offsets: new Float32Array(n*6), frames: new Float32Array(n*(twist ? 8 : 6)), twist, worstDistance: width/2,
  };
  const indices = new Uint32Array((n - n/verts)*6);
  const center = new Vector3(), dir = new Vector3(), side = new Vector3(), edge = new Vector3();
  let cursor = 0;
  for (let i = 0; i < n; i++) {
    const j = i % verts, v = j / (verts-1);
    center.fromArray(positions, i*3);
    if (!j) side.fromArray(axis).normalize();
    if (j < verts-1) {
      dir.fromArray(positions, (i+1)*3).sub(center);
      if (!(dir.length() >= 1e-6) || !Number.isFinite(dir.length())) throw new RangeError('Invalid guide segment');
      dir.normalize();
      side.addScaledVector(dir, -dir.dot(side));
      if (side.lengthSq() < 1e-8) {
        side.set(0,1,0);
        if (Math.abs(dir.y) > .9) side.set(0,0,1);
        side.cross(dir);
      }
      side.normalize();
    }
    for (let u = 0; u < 2; u++) {
      const k = 2*i+u;
      edge.copy(center).addScaledVector(side, (u-.5)*width*(1-.95*v*v)).toArray(xyz, k*3);
      uv[k*2] = u;
      uv[k*2+1] = 1-v;
      const tip = j === verts-1;
      const start = tip ? i-1 : i;
      binding.starts[k] = start;
      binding.t[k] = tip ? 1 : 0;
      edge.sub(center).toArray(binding.offsets, k*3);
      if (groom.orientations) {
        const f = groom.orientations.subarray(start*4,start*4+4);
        if (!(Math.abs(Math.hypot(...f)-1) < 4e-4)) throw new RangeError('Invalid card frame');
        binding.frames.set(f,k*4);
      } else dir.toArray(binding.frames,k*3);
    }
    if (j) {
      const k = 2*i;
      indices.set([k-2,k-1,k, k,k-1,k+1], cursor);
      cursor += 6;
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(xyz, 3));
  geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  geometry.setIndex(new BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  return { geometry, binding };
}
