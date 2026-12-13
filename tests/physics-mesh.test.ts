import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { addPhysicsMesh, cookPhysicsGLB, preparePhysicsMesh, readPhysicsMesh, type ColliderWorld } from 'three-avbd/cook';
import type { Body, BoxOptions } from 'three-avbd';

function prop() {
  const mesh = new T.Mesh(new T.BoxGeometry(1, 2, 3).translate(.4, .1, -.2));
  mesh.scale.set(2, 1, .5);
  mesh.rotation.set(.1, .3, .7);
  mesh.position.set(2, -1, 5);
  mesh.name = 'Crate';
  return mesh;
}

function record() {
  const calls: BoxOptions[] = [];
  const world = {
    addBox(o: BoxOptions) {
      calls.push(o);
      return { ...o, alive: true, remove(this: { alive: boolean }) { this.alive = false; } } as unknown as Body;
    },
  } as ColliderWorld;
  return { calls, world };
}

test('shared shape, independent props and material overrides, no refit per clone', () => {
  const mesh = prop(), clone = mesh.clone(), { world, calls } = record();
  const prepared = preparePhysicsMesh(mesh, { level: 'box', density: 700, friction: .2 });
  mesh.geometry.attributes.position.getX = () => { throw Error('unexpected vertex read'); };
  const a = prepared.add(world, mesh)!;
  const b = prepared.add(world, clone, { density: 200, friction: 0, damping: { linear: 2 } })!;
  assert.notEqual(a.body, b.body);
  assert.ok(Math.abs(calls[0].massProperties!.mass - 4200) < .001);
  assert.ok(Math.abs(calls[1].massProperties!.mass - 1200) < .001);
  assert.deepEqual(calls.map(c => c.friction), [.2, 0]);
  assert.equal(calls[1].damping!.linear, 2);
  a.remove();
  assert.throws(() => a.sync(), /removed/);
  b.sync();
  assert.equal(prepared.add({ ...world, addBox: () => null }, clone), null);
});

test('sync reverses collider frame under moving parent and preserves local scale', () => {
  const mesh = prop(), parent = new T.Group(), { world } = record();
  parent.add(mesh);
  parent.rotation.set(.4, .5, -.2);
  parent.scale.setScalar(2);
  parent.position.set(-1, 2, 4);
  parent.updateMatrixWorld();
  const before = mesh.matrixWorld.clone();
  const binding = addPhysicsMesh(world, mesh, { level: 'box', fixed: true })!;
  parent.position.x += 1;
  parent.rotation.y -= .6;
  binding.sync();
  parent.updateMatrixWorld();
  assert.ok(before.elements.every((x, i) => Math.abs(mesh.matrixWorld.elements[i] - x) < 1e-6));
  assert.deepEqual(mesh.scale.toArray(), [2, 1, .5]);
  parent.scale.x = 3;
  assert.throws(() => binding.sync(), /non-uniform/);
});

test('stale sidecars, mutated geometry, changed scale and deforming meshes fail before World admission', () => {
  const mesh = prop(), { world, calls } = record();
  const prepared = preparePhysicsMesh(mesh, { level: 'box' });
  const sidecar = JSON.stringify(prepared);
  mesh.scale.x++;
  assert.throws(() => readPhysicsMesh(mesh, sidecar), /different mesh/);
  assert.throws(() => prepared.add(world, mesh), /scale/);
  mesh.scale.x--;
  mesh.geometry.attributes.position.needsUpdate = true;
  assert.throws(() => prepared.add(world, mesh), /geometry/);
  assert.throws(() => prepared.add(world, new T.SkinnedMesh(mesh.geometry)), /rigid/);
  mesh.scale.z = -1;
  assert.throws(() => prepared.add(world, mesh), /positive/);
  assert.equal(calls.length, 0);
});

// Unindexed, embedded box with a nontrivial pivot. No texture access or scene normalization.
function glb(two = false) {
  const p = prop().geometry.toNonIndexed().attributes.position.array;
  const nodes = [{ name: 'Crate', mesh: 0, scale: [2, 1, .5] }];
  if (two) nodes.push({ ...nodes[0], name: 'Other' });
  const json = JSON.stringify({
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: nodes.map((_, i) => i) }], nodes,
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
    buffers: [{ byteLength: p.byteLength }], bufferViews: [{ buffer: 0, byteLength: p.byteLength }],
    accessors: [{ type: 'VEC3', componentType: 5126, count: p.length / 3, bufferView: 0, min: [-1,-1,-2], max: [1,2,2] }],
  });
  const n = 4 * Math.ceil(json.length / 4);
  const b = new Uint8Array(28 + n + p.byteLength).fill(32);
  new Uint32Array(b.buffer, 0, 5).set([0x46546c67, 2, b.length, n, 0x4e4f534a]);
  b.set(new TextEncoder().encode(json), 20);
  new Uint32Array(b.buffer, 20 + n, 2).set([p.byteLength, 0x004e4942]);
  b.set(new Uint8Array(p.buffer), 28 + n);
  return b.buffer;
}

test('offline CLI equals runtime cook, reuses defaults and refuses overwrite', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'avbd-physics-mesh-'));
  const input = join(dir, 'asset.glb'), out = join(dir, 'crate.json');
  writeFileSync(input, new Uint8Array(glb(true)));
  await assert.rejects(cookPhysicsGLB(glb(true), { level: 'box' }), /Select one/);
  const run = () => spawnSync(process.execPath, ['--experimental-transform-types', '--import', './scripts/use-source.ts',
    'bin/three-avbd-cook.mjs', input, '--mesh', 'Crate', '--out', out, '--density', '660', '--friction', '.3'], { encoding: 'utf8' });
  const r = run();
  assert.equal(r.status, 0, r.stderr);
  const json = readFileSync(out, 'utf8');
  const mesh = prop();
  mesh.geometry = mesh.geometry.toNonIndexed() as T.BoxGeometry;
  const expected = preparePhysicsMesh(mesh, { level: 'box', density: 660, friction: .3 });
  assert.deepEqual(JSON.parse(json), JSON.parse(JSON.stringify(expected)));
  const { calls, world } = record();
  readPhysicsMesh(mesh, json).add(world, mesh);
  assert.equal(calls[0].density, 660);
  assert.equal(calls[0].friction, .3);
  assert.match(run().stderr, /EEXIST/);
  assert.equal(readFileSync(out, 'utf8'), json);
});

test('node names are data even when they match an inherited property', () => {
  const mesh = prop();
  mesh.name = '__proto__';
  const original = preparePhysicsMesh(mesh, { level: 'hull' });
  const asset = readPhysicsMesh(mesh, JSON.stringify(original));
  assert.deepEqual(asset.collider.frame, original.collider.frame);
});
