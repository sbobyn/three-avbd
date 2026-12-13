import { sourceArrays, weldMesh, weldedMassProperties, type CookSource } from './mesh.ts';
import { cross, dot, length, sub, type Vec3 } from '../queries/geometry.ts';

/**
 * A small convex cage only. Each surface triangle makes one tet with the volume
 * centroid. This preserves the welded boundary but gives the centre high valence.
 * Use clean triangulated input without self-intersections. No remeshing or repair.
 */
export function cookConvexVolume(source: CookSource, density: number) {
  return cookCage(source, density).volumeData;
}

/** @internal Keep the weld map for attachments without welding the cage a second time. */
export function cookCage(source: CookSource, density: number) {
  if (!(density > 0 && Number.isFinite(density))) throw new RangeError('Expected positive density');
  const { positions: xyz, indices } = sourceArrays(source);
  if ((indices?.length ?? xyz.length / 3) > 3 * 512) throw new RangeError('Use a coarse soft cage with at most 512 triangles');
  const mesh = weldMesh(xyz, indices);
  const report = weldedMassProperties(mesh);
  const center = mesh.positions.length / 3;
  if (!report.mass || mesh.degenerateTriangles || new Set(mesh.indices).size !== center ||
      center - report.triangles / 2 !== 2) throw new RangeError('Expected one closed, consistently wound convex cage without unused vertices');
  const positions = new Float32Array(mesh.positions.length + 3);
  positions.set(mesh.positions);
  positions.set(report.mass.centerOfMass, center * 3);
  if (!positions.every(Number.isFinite)) throw new RangeError('Cage exceeds float32 precision');
  const point = (i: number): Vec3 => [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]];
  const origin = point(center);
  const masses = new Float64Array(center + 1), tets = new Uint32Array(4 * report.triangles);
  let volume = 0;
  for (let i = 0; i < report.triangles; i++) {
    const [a, b, c] = mesh.indices.subarray(3 * i, 3 * i + 3);
    const p = point(a);
    const normal = cross(sub(point(b), p), sub(point(c), p));
    const area = length(normal);
    const det = dot(normal, sub(p, origin));
    if (!(det > mesh.diagonal ** 3 * 1e-9)) throw new RangeError('Cage has a thin or inverted tetrahedron');
    for (let k = 0; k < center; k++) {
      if (dot(normal, sub(point(k), p)) > area * mesh.diagonal * 1e-6) throw new RangeError('Concave surface: supply a convex simulation cage');
    }
    tets.set([center, a, b, c], 4 * i);
    volume += det / 6;
    for (const k of [center, a, b, c]) masses[k] += density * det / 24;
  }
  if (Math.abs(volume - report.mass.volume) > report.mass.volume * 1e-4 ||
      !masses.every(m => Math.fround(m) > 0 && Number.isFinite(Math.fround(m)))) throw new RangeError('Volume or mass lost at float32 precision');
  return { volumeData: { positions, tets, masses, volume }, remap: mesh.remap };
}
