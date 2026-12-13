import assert from 'node:assert/strict';
import { Box3 } from 'three';
import test from 'node:test';
import { deformHairMesh } from 'three-avbd/cook';
import { fitHairShape, hairTurn, readHairShape } from '../examples/hair-glb.ts';
import { layeredGroom } from '../examples/hair-quiff.ts';
import { salonCuts } from '../examples/hair-collection.ts';

// Embedded triangle strips sampled from a groom. Keep an external texture
// reference so this also exercises the geometry-only loading path.
function glb(p: Float32Array) {
  const bounds = new Box3().setFromArray(p);
  const doc = {
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, scale: [2,2,2], translation: [1,0,0] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
    textures: [{ source: 0 }], images: [{ uri: 'https://example.invalid/hair.png' }],
    buffers: [{ byteLength: p.byteLength }], bufferViews: [{ buffer: 0, byteLength: p.byteLength }],
    accessors: [{ type: 'VEC3', componentType: 5126, count: p.length/3, bufferView: 0, min: bounds.min.toArray(), max: bounds.max.toArray() }],
  };
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const n = 4 * Math.ceil(json.length / 4);
  const bytes = new Uint8Array(28 + n + p.byteLength).fill(32);
  new Uint32Array(bytes.buffer, 0, 5).set([0x46546c67, 2, bytes.length, n, 0x4e4f534a]);
  bytes.set(json, 20);
  new Uint32Array(bytes.buffer, 20+n, 2).set([p.byteLength, 0x004e4942]);
  bytes.set(new Uint8Array(p.buffer,p.byteOffset,p.byteLength),28+n);
  return bytes.buffer;
}

test('hair-only GLB keeps triangle order and follows a guide translation', async () => {
  const { rest } = layeredGroom(salonCuts[1]);
  const p = rest.positions;
  const shape = await readHairShape(glb(p));
  assert.equal(shape.xyz[0], Math.fround(1+2*p[0]));
  const { geometry, binding } = fitHairShape(shape,rest);
  try {
    assert.equal(geometry.index!.count,p.length/3);
    assert.ok(binding.worstDistance < .002);
    const moved = new Float32Array(4*p.length/3);
    for (let i=0;i<p.length;i+=3) moved.set([p[i]+.01,p[i+1],p[i+2]],i/3*4);
    const result = deformHairMesh(binding,{ positions: moved });
    const xyz = geometry.attributes.position.array;
    assert.ok(result.every((x,i)=>Math.abs(x-xyz[i]-(i%3 === 0 ? .01 : 0))<1e-6));
  } finally { geometry.dispose(); }
});

test('bad files and flat silhouettes are refused before binding', async () => {
  await assert.rejects(readHairShape(new ArrayBuffer(0)), /GLB/);
  const shape = await readHairShape(glb(new Float32Array([0,0,0,1,0,0,0,1,0])));
  assert.throws(()=>fitHairShape(shape,layeredGroom().rest),/three-dimensional/);
});

test('a low nape pointing right is turned to the back', () => {
  const xyz = new Float32Array([1,0,0, -1,2,1, 1,2,-1]);
  assert.equal(hairTurn({ xyz, indices: new Uint32Array([0,1,2]) }), Math.PI/2);
});
