// Fit an unskinned, Y-up, hair-only GLB to the chosen guide envelope.
// Source topology is retained. Geometry is independent of imported resources.
import { Box3, BufferAttribute, BufferGeometry, Vector3 } from 'three';
import { bindHairMesh } from 'three-avbd/cook';
import { readGeometryGLB } from '../src/cook/glb.ts';
import { HEAD, R } from './hair-scene.ts';

export async function readHairShape(bytes: ArrayBuffer) {
  const asset = await readGeometryGLB(bytes);
  const xyz: number[] = [], indices: number[] = [];
  try {
    const point = new Vector3();
    for (const mesh of asset.meshes) {
      const p = mesh.geometry.attributes.position;
      const index = mesh.geometry.index, start = xyz.length/3;
      for (let i = 0; i < p.count; i++) {
        point.fromBufferAttribute(p,i).applyMatrix4(mesh.matrixWorld);
        xyz.push(point.x,point.y,point.z);
      }
      for (let i = 0; i < (index?.count ?? p.count); i++) indices.push(start+(index ? index.getX(i) : i));
    }
    if (!xyz.length || !indices.length || !xyz.every(x => Number.isFinite(Math.fround(x)))) throw new Error('Invalid hair geometry');
    return { xyz: new Float32Array(xyz), indices: new Uint32Array(indices) };
  } finally { asset.dispose(); }
}

export type HairShape = Awaited<ReturnType<typeof readHairShape>>;

// The nape usually extends below the fringe. Orient its centroid towards
// -Z, with a manual quarter-turn override for symmetric or unusual cuts.
export function hairTurn(shape: HairShape) {
  const box = new Box3().setFromArray(shape.xyz), c = box.getCenter(new Vector3());
  const size = box.getSize(new Vector3());
  let x = 0, z = 0, count = 0;
  for (let i=0; i<shape.xyz.length; i+=3) {
    if (shape.xyz[i+1] > box.min.y + .25*size.y) continue;
    x += (shape.xyz[i]-c.x)/size.x;
    z += (shape.xyz[i+2]-c.z)/size.z;
    count++;
  }
  if (!count || !(Math.hypot(x,z) > .09*count)) return 0;
  return Math.abs(x)>Math.abs(z) ? Math.sign(x)*Math.PI/2 : z>0 ? Math.PI : 0;
}

export function fitHairShape(shape: HairShape, guides: { positions: Float32Array; verts: number; orientations?: Float32Array }, turn = 0) {
  const source = new Box3().setFromArray(shape.xyz);
  const target = new Box3().setFromArray(guides.positions);
  const scale = target.getSize(new Vector3()), extent = source.getSize(new Vector3());
  if (Math.min(...extent.toArray()) < 1e-6) throw new Error('Expected a three-dimensional hair shell');
  const from = source.getCenter(new Vector3()), to = target.getCenter(new Vector3());
  const xyz = new Float32Array(shape.xyz.length), p = new Vector3(), up = new Vector3(0,1,0);
  const head = new Vector3(...HEAD);
  let inside = 0;
  for (let i = 0; i < xyz.length; i += 3) {
    p.fromArray(shape.xyz,i).sub(from).divide(extent).applyAxisAngle(up,turn).multiply(scale).add(to);
    const d = p.distanceTo(head);
    if (d < 1e-6) throw new Error('Hair vertex at skull centre');
    if (d < R*.75) inside++;
    if (d < R+.001) p.sub(head).setLength(R+.001).add(head);
    p.toArray(xyz,i);
  }
  if (inside > xyz.length/30) throw new Error('Too much geometry inside the skull. Use a hollow hair-only mesh.');
  const binding = bindHairMesh(guides,xyz,.055);
  const geometry = new BufferGeometry();
  geometry.setAttribute('position',new BufferAttribute(xyz,3));
  geometry.setIndex(new BufferAttribute(shape.indices.slice(),1));
  geometry.computeVertexNormals();
  return { geometry, binding };
}
