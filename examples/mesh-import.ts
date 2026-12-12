// Read only embedded geometry. Discard materials, images, animations and cameras before
// parsing, even for assets that reference remote textures. Never resolve an external URI.
import { LoadingManager, BufferGeometry, BufferAttribute, Box3, Vector3, Mesh } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export const modes = ['box', 'sphere', 'capsule', 'hull', 'static', 'cloth', 'soft', 'skip'] as const;
export type Mode = typeof modes[number];
export const maxBytes = 16 * 1024 * 1024;

export async function readProps(bytes: ArrayBuffer) {
  const data = new DataView(bytes);
  const word = (i: number) => data.getUint32(i, true);
  if (bytes.byteLength > maxBytes || bytes.byteLength < 28 || word(0) !== 0x46546c67 || word(4) !== 2 ||
      word(8) !== bytes.byteLength || word(16) !== 0x4e4f534a) throw new Error('Choose a GLB 2.0 file up to 16 MiB');
  const end = 20 + word(12);
  if (end + 8 > bytes.byteLength || word(end + 4) !== 0x004e4942 || end + 8 + word(end) !== bytes.byteLength) throw new Error('Expected one embedded binary buffer');
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, word(12))));
  if (doc.buffers?.length !== 1 || doc.buffers[0].uri !== undefined || doc.extensionsRequired?.length || doc.skins?.length ||
      doc.nodes.length > 512 || doc.meshes.length > 64) throw new Error('Use an uncompressed, unskinned GLB with at most 64 meshes');
  // Refuse sparse and compressed resources before a loader can allocate expanded data.
  let count = 0;
  for (const a of doc.accessors) {
    if (a.sparse || !Number.isSafeInteger(a.count) || a.count <= 0 || (count += a.count) > 1000000 || a.bufferView == null) throw new Error('Unsupported accessor or too many vertices');
  }
  for (const view of doc.bufferViews) if (view.extensions || view.buffer !== 0) throw new Error('Expected plain buffer views');
  for (const mesh of doc.meshes) for (const part of mesh.primitives) {
    if ((part.mode ?? 4) !== 4 || part.targets || part.extensions || doc.accessors[part.attributes.POSITION]?.type !== 'VEC3') throw new Error('Only plain triangle meshes are supported');
    part.attributes = { POSITION: part.attributes.POSITION };
    delete part.material;
    delete part.extras;
  }
  for (const mesh of doc.meshes) delete mesh.extras;
  const seen = new Set<number>();
  let draws = 0;
  function visit(index: number, depth: number) {
    const node = doc.nodes[index];
    if (!Number.isInteger(index) || !node || seen.has(index) || depth > 64 || node.extensions || node.skin != null) throw new Error('Invalid or unsupported scene tree');
    seen.add(index);
    delete node.camera;
    // Blender custom properties on the mesh object. Keep only the supported enum.
    const mode = node.extras?.avbdMode;
    if (mode !== undefined && !modes.includes(mode)) throw new Error('Unknown avbdMode on ' + (node.name ?? index));
    node.extras = mode === undefined ? {} : { avbdMode: mode };
    if (node.mesh != null && !Number.isInteger(node.mesh)) throw new Error('Invalid mesh index');
    if (node.mesh != null) draws += doc.meshes[node.mesh].primitives.length;
    for (const child of node.children ?? []) visit(child, depth + 1);
  }
  const scene = doc.scenes[doc.scene ?? 0];
  for (const id of scene.nodes) visit(id, 0);
  if (!draws || draws > 32) throw new Error('Choose a scene with 1–32 triangle parts');
  const json = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: scene.nodes }], nodes: doc.nodes, meshes: doc.meshes,
    buffers: doc.buffers, bufferViews: doc.bufferViews, accessors: doc.accessors,
  }));
  const padded = Math.ceil(json.length / 4) * 4;
  const clean = new Uint8Array(20 + padded + bytes.byteLength - end);
  clean.fill(32);
  const header = new DataView(clean.buffer);
  [word(0), 2, clean.length, padded, word(16)].forEach((v, i) => header.setUint32(i * 4, v, true));
  clean.set(json, 20);
  clean.set(new Uint8Array(bytes, end), 20 + padded);
  const loader = new GLTFLoader(new LoadingManager().setURLModifier(() => { throw new Error('External resource refused'); }));
  const asset = await loader.parseAsync(clean.buffer, '');
  const props: { name: string; geometry: BufferGeometry; mode: Mode }[] = [];
  const bounds = new Box3();
  let vertices = 0, indices = 0;
  asset.scene.updateMatrixWorld();
  try {
    asset.scene.traverse(node => {
      if (!(node instanceof Mesh)) return;
      const src = node.geometry, p = src.getAttribute('position');
      if ((vertices += p.count) > 100000 || (indices += src.index?.count ?? p.count) > 300000 ||
          (src.index?.count ?? p.count) % 3 || node.matrixWorld.determinant() <= 0) throw new Error('Limit 100k vertices and triangles, positive scale');
      const xyz = new Float32Array(p.count * 3);
      const v = new Vector3();
      for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i).applyMatrix4(node.matrixWorld);
        if (![v.x, v.y, v.z].every(x => Number.isFinite(Math.fround(x)))) throw new Error('Invalid geometry');
        bounds.expandByPoint(v);
        v.toArray(xyz, i * 3);
      }
      const geometry = new BufferGeometry().setAttribute('position', new BufferAttribute(xyz, 3));
      if (src.index) {
        const index = src.index;
        if ('isInterleavedBufferAttribute' in index || index.itemSize !== 1 || index.normalized || index.array.some((i: number) => !Number.isSafeInteger(i) || i < 0 || i >= p.count)) throw new Error('Invalid triangle index');
        geometry.setIndex(index.clone());
      }
      // GLTFLoader uses a group for a node with several material primitives.
      const owner = asset.parser.associations.get(node)?.nodes !== undefined ? node : node.parent;
      props.push({ name: node.name || 'Part ' + (props.length + 1), geometry, mode: owner?.userData.avbdMode ?? 'box' });
    });
    const center = bounds.getCenter(new Vector3()), size = bounds.getSize(new Vector3()).length();
    if (!(size > 1e-8)) throw new Error('Empty asset');
    for (const { geometry } of props) {
      const s = 1.5 / size;
      geometry.translate(-center.x, -bounds.min.y, -center.z).scale(s, s, s).translate(0, .5, 0);
      geometry.computeVertexNormals();
    }
    return props;
  } finally {
    asset.scene.traverse(m => {
      if (m instanceof Mesh) { m.geometry.dispose(); m.material.dispose(); }
    });
  }
}
