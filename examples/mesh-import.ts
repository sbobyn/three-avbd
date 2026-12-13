import { BufferGeometry, BufferAttribute, Box3, Vector3 } from 'three';
import { readGeometryGLB, type Mode } from '../src/cook/glb.ts';
export { modes, maxBytes, type Mode } from '../src/cook/glb.ts';

export async function readProps(bytes: ArrayBuffer) {
  const asset = await readGeometryGLB(bytes);
  const props: { name: string; geometry: BufferGeometry; mode: Mode }[] = [];
  const bounds = new Box3();
  try {
    for (const node of asset.meshes) {
      const src = node.geometry, p = src.getAttribute('position');
      const xyz = new Float32Array(p.count * 3);
      const v = new Vector3();
      for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i).applyMatrix4(node.matrixWorld);
        if (![v.x, v.y, v.z].every(x => Number.isFinite(Math.fround(x)))) throw new Error('Invalid geometry');
        bounds.expandByPoint(v);
        v.toArray(xyz, i * 3);
      }
      const geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(xyz, 3));
      if (src.index) geometry.setIndex(src.index.clone());
      // GLTFLoader uses a group for a node with several material primitives.
      const owner = asset.parser.associations.get(node)?.nodes !== undefined ? node : node.parent;
      props.push({ name: node.name || 'Part ' + (props.length + 1), geometry, mode: owner?.userData.avbdMode ?? 'box' });
    }
    const center = bounds.getCenter(new Vector3()), size = bounds.getSize(new Vector3()).length();
    if (!(size > 1e-8)) throw new Error('Empty asset');
    for (const { geometry } of props) {
      const s = 1.5 / size;
      geometry.translate(-center.x, -bounds.min.y, -center.z).scale(s, s, s).translate(0, .5, 0);
      geometry.computeVertexNormals();
    }
    return props;
  } finally {
    asset.dispose();
  }
}
