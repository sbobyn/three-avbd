import test from 'node:test';
import assert from 'node:assert/strict';
import { readProps } from '../examples/mesh-import.ts';
import { armPose, finishStep } from '../examples/towel-fold-scene.ts';

function glb(change?: (document: Record<string, unknown>) => void) {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const doc = {
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, extras: { avbdMode: 'cloth' }, children: [1], scale: [2, 2, 2] }, { mesh: 0, translation: [0, 2, 0] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ source: 0 }], images: [{ uri: 'https://example.invalid/test.png' }],
    buffers: [{ byteLength: 36 }], bufferViews: [{ buffer: 0, byteLength: 36 }],
    accessors: [{ type: 'VEC3', componentType: 5126, count: 3, bufferView: 0, min: [0, 0, 0], max: [1, 1, 0] }],
  };
  change?.(doc);
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const n = 4 * Math.ceil(json.length / 4);
  const bytes = new Uint8Array(28 + n + positions.byteLength).fill(32);
  new Uint32Array(bytes.buffer, 0, 5).set([0x46546c67, 2, bytes.length, n, 0x4e4f534a]);
  bytes.set(json, 20);
  new Uint32Array(bytes.buffer, 20 + n, 2).set([36, 0x004e4942]);
  bytes.set(new Uint8Array(positions.buffer), 28 + n);
  return bytes.buffer;
}

test('GLB instances retain their relative transforms, ignore external materials and get separate geometry', async () => {
  const parts = await readProps(glb());
  assert.equal(parts.length, 2);
  assert.deepEqual(parts.map(p => p.mode), ['cloth', 'box']);
  const [a, b] = parts.map(p => p.geometry.attributes.position);
  assert.notEqual(a.array, b.array);
  assert.equal(a.getY(0), .5);
  assert.ok(Math.abs(b.getY(0) - .5 - 3 / Math.sqrt(10)) < 1e-6);
});
test('refuse external geometry, recursive trees, compressed and truncated files', async () => {
  await assert.rejects(readProps(glb(d => d.buffers = [{ uri: 'outside.bin' }])), /uncompressed/);
  await assert.rejects(readProps(glb(d => d.nodes = [{ children: [0] }])), /tree/);
  await assert.rejects(readProps(glb(d => d.extensionsRequired = ['KHR_draco_mesh_compression'])), /uncompressed/);
  await assert.rejects(readProps(glb(d => d.nodes = [{ mesh: 0, extras: { avbdMode: 'typo' } }])), /avbdMode/);
  await assert.rejects(readProps(glb().slice(0, -2)), /GLB/);
});
test('both arms can reach the full path at constant link length', () => {
  for (let step = 0; step <= finishStep; step++) for (const side of [-1, 1] as const) {
    const { base, elbow, hand } = armPose(side, step);
    for (const p of [base, hand]) assert.ok(Math.abs(Math.hypot(...p.map((x, i) => x - elbow[i])) - .51) < 1e-10);
  }
});
