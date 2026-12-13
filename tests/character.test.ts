import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { addCharacterPhysics, cookCharacter, cookCharacterGLB, cookPhysicsGLB } from 'three-avbd/cook';
import type { World } from 'three-avbd';
import { character } from './character-fixture.ts';

test('character recipe bakes proxies, seam-aware pins and separate physical materials', () => {
  const { root, recipe } = character();
  const asset = cookCharacter(root, recipe);
  assert.equal(asset.proxies.length, 1);
  const [badge, cape, pad] = asset.regions;
  assert.ok(badge.kind === 'rigid' && cape.kind === 'cloth' && pad.kind === 'soft');
  assert.equal(badge.sidecar.colliders.Badge.parts[0].density, 7800);
  assert.equal(cape.material.density, .09);
  assert.deepEqual(cape.pins[0].vertices, [0, 1, 2, 3]);
  assert.equal(pad.tets.length, 48);
  assert.ok(Math.abs(pad.masses.reduce((a, b) => a + b) - .15 ** 3 * 120) < 1e-6);
  assert.deepEqual(JSON.parse(JSON.stringify(asset)), JSON.parse(JSON.stringify(cookCharacter(root, recipe))));
});

test('ambiguous regions, wrong presets and conflicting pins fail offline', () => {
  const { root, recipe, cape } = character();
  const cloth = recipe.regions[1];
  assert.ok(cloth.kind === 'cloth');
  const cook = () => cookCharacter(root, recipe);
  cloth.pins.push({ bone: 'Chest', vertices: [1] });
  assert.throws(cook, /Conflicting/);
  cloth.pins.pop();
  cloth.pins[0].bone = 'Spine';
  assert.throws(cook, /Unknown bone/);
  cloth.pins[0].bone = 'Chest';
  assert.throws(() => cookCharacter(root, { ...recipe, regions: [{ ...cloth, preset: 'metal' as never }] }), /preset/);
  root.add(cape.clone());
  assert.throws(cook, /unique mesh/);
});

test('stale skin and region data refused before binding or world mutation', () => {
  const { root, recipe, cape, skin } = character();
  const asset = cookCharacter(root, recipe);
  const add = () => addCharacterPhysics({} as World, root, asset);
  cape.geometry.translate(.01, 0, 0);
  assert.throws(add, /geometry changed/);
  skin.geometry.attributes.skinWeight.setX(0, .5);
  assert.throws(add, /bind data changed/);
});

// Embedded, one-bone skin and separate garment. Texture fetch would fail in Node.
function glb() {
  const xyz = new Float32Array([0,0,0, 1,0,0, 0,1,0, 0,0,1]);
  const joints = new Uint8Array(16);
  const weights = new Float32Array(16);
  for (let i = 0; i < 4; i++) weights[i * 4] = 1;
  const indices = new Uint16Array([0,1,2, 0,2,3]);
  const bin = Buffer.concat([xyz, joints, weights, indices].map(a => Buffer.from(a.buffer)));
  const doc = {
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0, 1, 2] }],
    nodes: [{ name: 'Body', mesh: 0, skin: 0 }, { name: 'Chest' }, { name: 'Cape', mesh: 1 }],
    skins: [{ joints: [1] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, JOINTS_0: 1, WEIGHTS_0: 2 }, indices: 3 }] },
      { primitives: [{ attributes: { POSITION: 0 }, indices: 3 }] }],
    buffers: [{ byteLength: bin.length }],
    bufferViews: [[0,48], [48,16], [64,64], [128,12]].map(([byteOffset, byteLength]) => ({ buffer: 0, byteOffset, byteLength })),
    accessors: [
      { type: 'VEC3', componentType: 5126, count: 4, bufferView: 0, min: [0,0,0], max: [1,1,1] },
      { type: 'VEC4', componentType: 5121, count: 4, bufferView: 1 },
      { type: 'VEC4', componentType: 5126, count: 4, bufferView: 2 },
      { type: 'SCALAR', componentType: 5123, count: 6, bufferView: 3 },
    ],
  };
  const text = JSON.stringify(doc);
  const n = Math.ceil(text.length / 4) * 4;
  const bytes = new Uint8Array(28 + n + bin.length).fill(32);
  new Uint32Array(bytes.buffer, 0, 5).set([0x46546c67, 2, bytes.length, n, 0x4e4f534a]);
  bytes.set(new TextEncoder().encode(text), 20);
  new Uint32Array(bytes.buffer, 20 + n, 2).set([bin.length, 0x004e4942]);
  bytes.set(bin, 28 + n);
  return bytes;
}

test('character command input matches the ordinary Three loader and keeps the prop reader strict', async () => {
  const { recipe } = character();
  recipe.regions = [recipe.regions[1]];
  const bytes = glb();
  const { scene } = await new GLTFLoader().parseAsync(bytes.buffer, '');
  const expected = JSON.parse(JSON.stringify(cookCharacter(scene, recipe)));
  assert.deepEqual(JSON.parse(JSON.stringify(await cookCharacterGLB(bytes.buffer, recipe))), expected);
  await assert.rejects(cookPhysicsGLB(bytes.buffer, { level: 'box' }), /unskinned/);
  const dir = mkdtempSync(join(tmpdir(), 'avbd-character-'));
  const input = join(dir, 'rig.glb'), config = join(dir, 'recipe.json'), output = join(dir, 'out.json');
  writeFileSync(input, bytes);
  writeFileSync(config, JSON.stringify(recipe));
  const run = spawnSync(process.execPath, ['--experimental-transform-types', '--import', './scripts/use-source.ts',
    'bin/three-avbd-cook.mjs', input, '--character', config, '--out', output], { encoding: 'utf8' });
  assert.equal(run.status, 0, run.stderr);
  assert.deepEqual(JSON.parse(readFileSync(output, 'utf8')), expected);
});

test('editor strokes reassign seams, erase and preserve prior state for undo', async () => {
  const { paint } = await import('../examples/character-paint.ts');
  const { Vector3 } = await import('three');
  const { pad } = character();
  const p = new Vector3().fromBufferAttribute(pad.geometry.attributes.position, 0);
  const before = paint(pad, [], p, .001, 'A', 1);
  assert.equal(before[0].vertices.length, 3);
  const after = paint(pad, before, p, .001, 'B', .5);
  assert.deepEqual(after, [{ ...before[0], bone: 'B', weight: .5 }]);
  assert.equal(before[0].bone, 'A');
  assert.deepEqual(paint(pad, after, p, .001, 'B', 0), []);
});

test('partial weights require v2 and material overrides survive recipe export', () => {
  const { root, recipe } = character();
  const [badge, cape, pad] = recipe.regions;
  assert.ok(badge.kind === 'rigid' && cape.kind === 'cloth' && pad.kind === 'soft');
  assert.equal(cookCharacter(root, recipe).version, 1);
  badge.material = { friction: 0 };
  cape.material = { density: .7, bending: 0 };
  pad.material = { youngs: 48000, density: 300 };
  cape.pins[0].weight = .5;
  const asset = cookCharacter(root, JSON.parse(JSON.stringify(recipe)));
  assert.equal(asset.version, 2);
  const [a, b, c] = asset.regions;
  assert.ok(a.kind === 'rigid' && b.kind === 'cloth' && c.kind === 'soft');
  assert.equal(a.sidecar.colliders.Badge.parts[0].friction, 0);
  assert.equal(b.pins[0].weight, .5);
  assert.equal(b.material.bending, 0);
  assert.equal(c.material.youngs, 48000);
  assert.ok(Math.abs(c.masses.reduce((x, y) => x + y) - .15 ** 3 * 300) < 1e-6);
  assert.throws(() => addCharacterPhysics({} as World, root, { ...asset, version: 1 }), /weight/);
  for (const w of [0, NaN, 2, -1]) {
    cape.pins[0].weight = w;
    assert.throws(() => cookCharacter(root, recipe), /weight/);
  }
  cape.pins[0].weight = 1;
  pad.material = { poisson: .5 };
  assert.throws(() => cookCharacter(root, recipe), /poisson/);
});
