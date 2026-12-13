// Read only embedded geometry. Discard materials, images, animations and cameras before
// parsing, even for assets that reference remote textures. Never resolve an external URI.
import { LoadingManager, Mesh } from 'three';
import { preparePhysicsMesh, type PhysicsMeshRecipe } from './physics-mesh.ts';

export const modes = ['box', 'sphere', 'capsule', 'hull', 'static', 'cloth', 'soft', 'skip'] as const;
export type Mode = typeof modes[number];
export const maxBytes = 16 * 1024 * 1024;

export async function readGeometryGLB(bytes: ArrayBuffer, character = false) {
  const data = new DataView(bytes);
  const word = (i: number) => data.getUint32(i, true);
  if (bytes.byteLength > maxBytes || bytes.byteLength < 28 || word(0) !== 0x46546c67 || word(4) !== 2 ||
      word(8) !== bytes.byteLength || word(16) !== 0x4e4f534a) throw new Error('Choose a GLB 2.0 file up to 16 MiB');
  const end = 20 + word(12);
  if (end + 8 > bytes.byteLength || word(end + 4) !== 0x004e4942 || end + 8 + word(end) !== bytes.byteLength) throw new Error('Expected one embedded binary buffer');
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, word(12))));
  if (doc.buffers?.length !== 1 || doc.buffers[0].uri !== undefined || doc.extensionsRequired?.length || (!character && doc.skins?.length) ||
      doc.nodes.length > 512 || doc.meshes.length > 64) throw new Error(character ? 'Use an uncompressed GLB with at most 64 meshes' : 'Use an uncompressed, unskinned GLB with at most 64 meshes');
  // Refuse sparse and compressed resources before a loader can allocate expanded data.
  let count = 0;
  for (const a of doc.accessors) {
    if (a.sparse || !Number.isSafeInteger(a.count) || a.count <= 0 || (count += a.count) > 1000000 || a.bufferView == null) throw new Error('Unsupported accessor or too many vertices');
  }
  for (const view of doc.bufferViews) if (view.extensions || view.buffer !== 0) throw new Error('Expected plain buffer views');
  for (const mesh of doc.meshes) for (const part of mesh.primitives) {
    if ((part.mode ?? 4) !== 4 || part.targets || part.extensions || doc.accessors[part.attributes.POSITION]?.type !== 'VEC3') throw new Error('Only plain triangle meshes are supported');
    const { POSITION, JOINTS_0, WEIGHTS_0 } = part.attributes;
    if (character && (part.attributes.JOINTS_1 !== undefined || part.attributes.WEIGHTS_1 !== undefined))
      throw new Error('At most four skin influences per vertex');
    part.attributes = character ? { POSITION, JOINTS_0, WEIGHTS_0 } : { POSITION };
    delete part.material;
    delete part.extras;
  }
  for (const mesh of doc.meshes) delete mesh.extras;
  const seen = new Set<number>();
  let draws = 0;
  function visit(index: number, depth: number) {
    const node = doc.nodes[index];
    if (!Number.isInteger(index) || !node || seen.has(index) || depth > 64 || node.extensions || (!character && node.skin != null)) throw new Error('Invalid or unsupported scene tree');
    if (character && node.skin != null && (!Number.isInteger(node.skin) || !doc.skins?.[node.skin] || node.mesh == null))
      throw new Error('Invalid skin reference');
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
  if (character) for (const skin of doc.skins ?? []) {
    if (!Array.isArray(skin.joints) || !skin.joints.length || skin.joints.length > 512 ||
        new Set(skin.joints).size !== skin.joints.length || skin.joints.some((id: number) => !seen.has(id)) ||
        (skin.inverseBindMatrices !== undefined && (doc.accessors[skin.inverseBindMatrices]?.type !== 'MAT4' ||
          doc.accessors[skin.inverseBindMatrices].count !== skin.joints.length))) throw new Error('Invalid skin');
  }
  const json = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: scene.nodes }], nodes: doc.nodes, meshes: doc.meshes,
    skins: character ? doc.skins : undefined, buffers: doc.buffers, bufferViews: doc.bufferViews, accessors: doc.accessors,
  }));
  const padded = Math.ceil(json.length / 4) * 4;
  const clean = new Uint8Array(20 + padded + bytes.byteLength - end);
  clean.fill(32);
  const header = new DataView(clean.buffer);
  [word(0), 2, clean.length, padded, word(16)].forEach((v, i) => header.setUint32(i * 4, v, true));
  clean.set(json, 20);
  clean.set(new Uint8Array(bytes, end), 20 + padded);
  const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
  const loader = new GLTFLoader(new LoadingManager().setURLModifier(() => { throw new Error('External resource refused'); }));
  const asset = await loader.parseAsync(clean.buffer, '');
  asset.scene.updateMatrixWorld();
  const meshes: Mesh[] = [];
  function dispose() {
    asset.scene.traverse(m => {
      if (m instanceof Mesh) { m.geometry.dispose(); m.material.dispose(); }
    });
  }
  let vertices = 0, indices = 0;
  try {
    asset.scene.traverse(node => {
      if (!(node instanceof Mesh)) return;
      const src = node.geometry, p = src.getAttribute('position');
      if ((vertices += p.count) > 100000 || (indices += src.index?.count ?? p.count) > 300000 ||
          (src.index?.count ?? p.count) % 3 || node.matrixWorld.determinant() <= 0) throw new Error('Limit 100k vertices and triangles, positive scale');
      const index = src.index;
      if (index && ('isInterleavedBufferAttribute' in index || index.itemSize !== 1 || index.normalized ||
          index.array.some((i: number) => !Number.isSafeInteger(i) || i < 0 || i >= p.count))) throw new Error('Invalid triangle index');
      meshes.push(node);
    });
    return { root: asset.scene, meshes, dispose, parser: asset.parser };
  } catch (e) {
    dispose();
    throw e;
  }
}

/** Offline, geometry only. Keep the node's local pivot and effective scale, without lab normalization. */
export async function cookPhysicsGLB(bytes: ArrayBuffer, options: PhysicsMeshRecipe & { mesh?: string }) {
  const asset = await readGeometryGLB(bytes);
  try {
    const { mesh, ...recipe } = options;
    const matches = asset.meshes.filter(m => mesh === undefined || m.name === mesh);
    if (matches.length !== 1) throw new Error('Select one mesh by name. Available meshes: ' + asset.meshes.map(m => m.name).join(', '));
    return preparePhysicsMesh(matches[0], recipe).toJSON();
  } finally {
    asset.dispose();
  }
}
