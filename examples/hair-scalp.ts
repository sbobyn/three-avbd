// The simulation uses a sphere. Project visible roots onto the actual portrait
// once per groom and carry the anchors with its rigid head transform.
import type { BufferGeometry } from 'three';
import { TriangleBvh } from '../src/queries/bvh.ts';
import { rayTriangle, unit, type Triangle, type Vec3 } from '../src/queries/geometry.ts';
import { HEAD, R } from './hair-scene.ts';

export function portraitScalp(head: BufferGeometry) {
  const p = head.attributes.position, indices = head.index!;
  const vertices = Array.from({length:p.count}, (_,i): Vec3 => [p.getX(i),p.getY(i),p.getZ(i)]);
  const triangles: Triangle[] = [];
  for (let i=0; i<indices.count; i+=3) {
    const a = vertices[indices.getX(i)], b = vertices[indices.getX(i+1)], c = vertices[indices.getX(i+2)];
    if (Math.max(a[1],b[1],c[1]) > -.07) triangles.push([a,b,c]);
  }
  const tree = new TriangleBvh(triangles);
  return (positions: Float32Array, verts: number) => {
    const radii = new Float32Array(positions.length/(3*verts));
    for (let i=0; i<radii.length; i++) {
      const k = i*verts*3;
      const dir = unit([positions[k]-HEAD[0],positions[k+1]-HEAD[1],positions[k+2]-HEAD[2]]);
      const origin: Vec3 = [0,0,0];
      let radius = R+.005;
      tree.visit(origin,dir,0,()=>radius, id => {
        const hit = rayTriangle(origin,dir,triangles[id],radius);
        if (hit !== null && hit > .055) radius = hit;
      });
      // Bury the end by a millimetre to cover interpolation across triangles.
      radii[i] = Math.min(R,radius)-.001;
    }
    return radii;
  };
}
export type PortraitScalp = ReturnType<typeof portraitScalp>;
