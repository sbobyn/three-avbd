// Meshes and heightfields in scene spec version 4 (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): a body
// names its geometry by asset id and content hash (`sceneAssetHash`, SHA-256 over a fixed little-endian layout,
// checked here against node:crypto over bytes built from the documented layout and against committed vectors);
// World.load resolves every asset through its `assets` option and checks it before any World exists, listing
// every problem in one SceneAssetError; describe writes a mesh or heightfield added with an `asset` id (a
// kinematic mesh at its pose, its velocity 0) and lists one added without as a gap. On the fake device; stepped
// on Dawn: tests-gpu/world-load-assets.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { SceneAssetError, World, sceneAssetHash, type SceneAsset, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { sha256 } from '../src/scene/asset-hash.ts';
import { avbdGpu3D, avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { referenceUnsupported } from '../src/scene/reference3d.ts';
import { loadSceneIntoWorld } from '../src/scene/world3d.ts';
import { sceneHash, sceneSpecFromJSON, sceneSpecToJSON, sceneSpecVersion, validateSceneSpec, worldFeatures, type BodySpec3D } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { gridMesh } from './helpers/mesh-worlds.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const nodeSha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const u32 = (n: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
const f64 = (x: number) => { const b = Buffer.alloc(8); b.writeDoubleLE(x); return b; };

test('sha256 is SHA-256: the FIPS 180-4 vectors, and node:crypto for every length to 300 bytes and for 1 MB', () => {
  const text = (s: string) => new TextEncoder().encode(s);
  assert.equal(sha256(text('')), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  assert.equal(sha256(text('abc')), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.equal(sha256(text('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq')), '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');
  assert.equal(sha256(new Uint8Array(1_000_000).fill(0x61)), 'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0');
  for (let n = 0; n < 300; n++) {
    const bytes = Uint8Array.from({ length: n }, (_, i) => (i * 131 + n * 7) & 255);
    assert.equal(sha256(bytes), nodeSha(bytes), `${n} bytes`);
  }
});

test('sceneAssetHash: the documented layout, the committed vectors, and what changes the hash and what does not', () => {
  // The vectors, committed: a caller computing a hash for a spec written by hand gets these
  const triangle: SceneAsset = { type: 'mesh', positions: [0, 0, 0, 1, 0, 0, 0, 0, 1], indices: [0, 2, 1] };
  const grid: SceneAsset = { type: 'heightfield', rows: 2, columns: 3, heights: [0, 0.5, -0.25, 1, 2, 0.125], holes: [0, 1] };
  assert.equal(sceneAssetHash(triangle), 'sha256:9e307021f33a660896cef66c884cd3701fb3ee9e13df1855bce34b23d4b9921c');
  assert.equal(sceneAssetHash(grid), 'sha256:9dbce968b25e3eec41d887fd3062c4400ee9b5b977e7eefe00fba680ec14f724');
  // ... and the layout they come from, built here with Buffer and hashed by node:crypto
  const meshBytes = Buffer.concat([Buffer.from('three-avbd mesh 1\0'), u32(3), u32(3), ...[0, 0, 0, 1, 0, 0, 0, 0, 1].map(f64), ...[0, 2, 1].map(u32)]);
  const gridBytes = Buffer.concat([Buffer.from('three-avbd heightfield 1\0'), u32(2), u32(3), u32(2), ...[0, 0.5, -0.25, 1, 2, 0.125].map(f64), Buffer.from([0, 1])]);
  assert.equal(sceneAssetHash(triangle), `sha256:${nodeSha(meshBytes)}`);
  assert.equal(sceneAssetHash(grid), `sha256:${nodeSha(gridBytes)}`);
  // Typed arrays hash as the numbers they hold; a nonzero hole is a hole
  assert.equal(sceneAssetHash({ type: 'mesh', positions: Float32Array.from([0, 0, 0, 1, 0, 0, 0, 0, 1]), indices: Uint16Array.from([0, 2, 1]) }), sceneAssetHash(triangle));
  assert.equal(sceneAssetHash({ ...grid, holes: Uint8Array.from([0, 9]) }), sceneAssetHash(grid));
  // Changed: no indices (not the same as listing 0, 1, 2), winding, one bit of one number, no holes, the grid's shape
  const differ = [
    sceneAssetHash({ type: 'mesh', positions: [0, 0, 0, 1, 0, 0, 0, 0, 1] }), sceneAssetHash({ ...triangle, indices: [0, 1, 2] }),
    sceneAssetHash({ type: 'mesh', positions: [0, 0, 0, 1, 0, 0, 0, 0, 1 + 2 ** -52], indices: [0, 2, 1] }),
    sceneAssetHash({ ...grid, holes: undefined }), sceneAssetHash({ type: 'heightfield', rows: 3, columns: 2, heights: [0, 0.5, -0.25, 1, 2, 0.125], holes: [0, 1] }),
  ];
  assert.equal(new Set([sceneAssetHash(triangle), sceneAssetHash(grid), ...differ]).size, 7);
  // Refused with a TypeError naming what is wrong
  for (const [bad, pattern] of [
    [{ type: 'cube' }, /type is 'mesh' or 'heightfield'/],
    [{ type: 'mesh', positions: [0, 0] }, /x, y, z per vertex/],
    [{ type: 'mesh', positions: [0, 0, NaN] }, /positions\[2\] is not a finite number/],
    [{ ...triangle, indices: [0, -1, 2] }, /indices\[1\] must be a whole number/],
    [{ ...grid, heights: [0, 1] }, /heights must be rows × columns \(6\)/],
    [{ ...grid, holes: [0] }, /holes must be one per cell/],
  ] as [Any, RegExp][]) assert.throws(() => sceneAssetHash(bad), (e: Error) => e instanceof TypeError && pattern.test(e.message), JSON.stringify(bad));
});

const IDENTITY: [number, number, number, number] = [0, 0, 0, 1];
const TRIANGLE_HASH = 'sha256:9e307021f33a660896cef66c884cd3701fb3ee9e13df1855bce34b23d4b9921c';
const meshBody = (extra: Partial<BodySpec3D> = {}): BodySpec3D => ({
  shape: 'mesh', size: [2, 1e-6, 2], position: [0, 0, 0], rotation: IDENTITY, velocity: [0, 0, 0], angularVelocity: [0, 0, 0],
  mass: 0, inertia: [0, 0, 0], friction: 0.5, radius: Math.SQRT2, mesh: { asset: 'triangle', hash: TRIANGLE_HASH }, ...extra,
});
const withBodies = (bodies: BodySpec3D[]): SceneSpec3D => ({ version: 4, dimension: '3d', name: 'assets', seed: null, up: 'z', gravity: -9.81, hulls: [], bodies, constraints: [] });

test('the spec: a mesh or heightfield body is version 4, named by asset and hash, fixed and still; each refusal names the field', () => {
  const s = withBodies([meshBody(), { ...meshBody(), shape: 'heightfield', mesh: undefined, heightfield: { asset: 'grid', hash: TRIANGLE_HASH, rows: 2, columns: 3, size: [4, 2], precision: 'f32' } }]);
  delete (s.bodies[1] as Any).mesh;
  assert.equal(validateSceneSpec(s), s);
  assert.equal(sceneSpecVersion(s), 4);
  assert.deepEqual(worldFeatures(s), ['bodies[0].shape (mesh)', 'bodies[1].shape (heightfield)']);
  const back = sceneSpecFromJSON(sceneSpecToJSON(s));
  assert.deepEqual(back, s);
  assert.equal(sceneHash(back), sceneHash(s));
  assert.throws(() => validateSceneSpec({ ...s, version: 3 }), /bodies\[0\]\.shape \(mesh\), bodies\[1\]\.shape \(heightfield\) need version 4/);
  const one = (b: Partial<BodySpec3D> & Record<string, unknown>) => () => validateSceneSpec(withBodies([{ ...meshBody(), ...b } as BodySpec3D]));
  for (const [bad, pattern] of [
    [{ mass: 1, inertia: [1, 1, 1] }, /bodies\[0\]: a mesh is fixed: mass 0, velocity and angularVelocity 0 \(a kinematic mesh's velocity is not authored content\)/],
    [{ velocity: [1, 0, 0] }, /a mesh is fixed/],
    [{ gravityScale: 0.5 }, /bodies\[0\]\.gravityScale does not apply to a mesh/],
    [{ heightfield: { asset: 'g' } }, /bodies\[0\]\.heightfield does not apply to a mesh/],
    [{ mesh: undefined }, /bodies\[0\]\.mesh must be \{ asset, hash, \.\.\. \}/],
    [{ mesh: { asset: '', hash: TRIANGLE_HASH } }, /bodies\[0\]\.mesh\.asset must be a non-empty string/],
    [{ mesh: { asset: 'a', hash: TRIANGLE_HASH.toUpperCase() } }, /bodies\[0\]\.mesh\.hash must be 'sha256:' and 64 lowercase hex digits/],
    [{ mesh: { asset: 'a', hash: TRIANGLE_HASH, doubleSided: false } }, /mesh\.doubleSided is true or absent/],
    [{ mesh: { asset: 'a', hash: TRIANGLE_HASH, edgeAngle: 200 } }, /mesh\.edgeAngle must be degrees from 0 to 180/],
    // (with a group, so the spec is version 4 for another reason)
    [{ shape: 'box', size: [1, 1, 1], group: 2 }, /bodies\[0\]\.mesh is for a body of shape 'mesh'/],
    [{ shape: 'heightfield', mesh: undefined, heightfield: { asset: 'g', hash: TRIANGLE_HASH, rows: 1, columns: 3, size: [1, 1] } }, /heightfield\.rows and columns must be whole numbers from 2 to 1025/],
    [{ shape: 'heightfield', mesh: undefined, heightfield: { asset: 'g', hash: TRIANGLE_HASH, rows: 2, columns: 3, size: [1, 0] } }, /heightfield\.size must be \[x, z\], each above 0/],
    [{ shape: 'heightfield', mesh: undefined, heightfield: { asset: 'g', hash: TRIANGLE_HASH, rows: 2, columns: 3, size: [1, 1], precision: 'f16' } }, /heightfield\.precision is 'u16', 'f32' or absent/],
  ] as [Any, RegExp][]) assert.throws(one(bad), pattern, JSON.stringify(bad));
});

test('loaders without meshes refuse them by name: the CPU reference, avbd-gpu-3d and Rapier', async () => {
  const s = withBodies([meshBody()]);
  const settings = { dt: 1 / 60, iterations: 10 };
  assert.deepEqual(referenceUnsupported(s), ['bodies[0].shape (mesh)']);
  await assert.rejects(avbdReference3D.create(s, settings), /no code for bodies\[0\]\.shape \(mesh\)/);
  await assert.rejects(avbdGpu3D.create(s, settings), /avbd-gpu-3d: bodies\[0\]\.shape \(mesh\) (is|are) not supported/);
  await assert.rejects(rapier3D.create(s, settings), /rapier-3d: cannot represent version 4 features \(bodies\[0\]\.shape \(mesh\)\)/);
});

/** The fake device, counting the buffers made on it (a World makes some the moment it is created). */
function countingDevice() {
  const device = fakeDevice(9) as Any;
  const made = { buffers: 0 };
  const create = device.createBuffer;
  device.createBuffer = (d: GPUBufferDescriptor) => (made.buffers++, create(d));
  return { device: device as GPUDevice, made };
}

/** A World with a mesh and a heightfield added with asset ids (offset and turned), a box, and the assets. */
async function geometryWorld() {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 8 });
  const ground = gridMesh(4, 2, (x, z) => 0.1 * x * z + 0.05 * x);
  const heights = Array.from({ length: 5 * 7 }, (_, i) => 0.3 * Math.sin(i));
  const holes = Uint8Array.from({ length: 4 * 6 }, (_, i) => (i === 2 ? 1 : 0));
  const mesh = world.addStaticMesh(ground, { asset: 'ground', position: [0.3, -1, 0.7], rotation: [0.1, 0.2, 0.05, 0.97], edgeAngle: 12, doubleSided: true, friction: 0.8, group: 4 })!;
  const field = world.addHeightfield({ asset: 'hill', heights, rows: 5, columns: 7, size: [6, 4], holes, position: [3, -2, 1], rotation: [0, 0.3, 0, 0.95], collidesWith: 0xfffffffd })!;
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1, 0], density: 300 });
  const assets = new Map<string, SceneAsset>([['ground', { type: 'mesh', ...ground }], ['hill', { type: 'heightfield', rows: 5, columns: 7, heights, holes }]]);
  return { world, mesh, field, assets };
}

test('describe → World.load → describe: a mesh and a heightfield added with asset ids, offset and turned, give the same document', async () => {
  const { world, mesh, field, assets } = await geometryWorld();
  try {
    assert.deepEqual(mesh.asset, { id: 'ground', hash: sceneAssetHash(assets.get('ground')!) });
    assert.deepEqual(field.asset, { id: 'hill', hash: sceneAssetHash(assets.get('hill')!) });
    const d = world.describe();
    assert.equal(d.version, 4);
    const [m, h] = d.bodies;
    // The mesh: its frame's pose as given (the grid's centre is its origin here), its options; mass and velocity 0
    assert.deepEqual([m.shape, m.mesh, m.mass, m.velocity, m.friction, m.group], ['mesh', { asset: 'ground', hash: mesh.asset!.hash, doubleSided: true, edgeAngle: 12 }, 0, [0, 0, 0], 0.8, 4]);
    // The heightfield: its frame's pose (the body sits at its box centre, off the frame by its centre turned), its grid and precision
    assert.deepEqual([h.shape, h.heightfield, h.collidesWith], ['heightfield', { asset: 'hill', hash: field.asset!.hash, rows: 5, columns: 7, size: [6, 4], precision: 'u16' }, 0xfffffffd]);
    h.position.forEach((v, k) => assert.ok(Math.abs(v - [3, -2, 1][k]) < 1e-12, `heightfield frame position[${k}] ${v}`));
    assert.notDeepEqual(field.position, h.position);
    // Loaded: the same bodies at the same poses, with the same asset ids; described again, the same document
    for (const assetsAs of [assets, Object.fromEntries(assets), (id: string) => Promise.resolve(assets.get(id))]) {
      const scene = await World.load(sceneSpecToJSON(d), { device: fakeDevice(9), assets: assetsAs });
      try {
        assert.deepEqual(scene.bodies.map((b) => [b.shape, b.position, b.rotation, b.size, b.asset]), world.bodies.map((b) => [b.shape, b.position, b.rotation, b.size, b.asset]));
        assert.deepEqual(scene.bodies[0].mesh!.cook, mesh.mesh!.cook);
        assert.deepEqual(scene.world.describe(), d);
      } finally {
        scene.world.destroy();
      }
    }
  } finally {
    world.destroy();
  }
});

test('World.load checks every asset before any World exists: one SceneAssetError lists every missing, mismatched or malformed one', async () => {
  const { world, assets } = await geometryWorld();
  const d = world.describe();
  world.destroy();
  const hill = assets.get('hill') as Extract<SceneAsset, { type: 'heightfield' }>;
  const cases: [string, Any, RegExp[]][] = [
    ['no assets', undefined, [/bodies\[0\] 'ground': is not in the assets/, /bodies\[1\] 'hill': is not in the assets/]],
    ['the other type, a changed height', { ground: hill, hill: { ...hill, heights: Array.from(hill.heights, (x) => x + 1e-9) } }, [/bodies\[0\] 'ground': is a heightfield asset; the body is a mesh/, /bodies\[1\] 'hill': hashes to sha256:[0-9a-f]{64}; the spec names sha256:/]],
    ['another grid, a bad mesh', { ground: { type: 'mesh', positions: [0, 0, NaN] }, hill: { ...hill, rows: 7, columns: 5 } }, [/bodies\[0\] 'ground': is not a valid asset \(positions\[2\] is not a finite number\)/, /bodies\[1\] 'hill': has 7 rows and 5 columns; the spec's heightfield has 5 and 7/]],
    ['a resolver that gives nothing and one that rejects', (id: string) => (id === 'ground' ? undefined : Promise.reject(new Error('offline'))), [/bodies\[0\] 'ground': the assets resolver gave nothing for it/, /bodies\[1\] 'hill': could not be resolved \(offline\)/]],
    // An id the record holds only through its prototype is not in it
    ['a prototype key', Object.create({ ground: assets.get('ground'), hill }), [/'ground': is not in the assets/, /'hill': is not in the assets/]],
  ];
  for (const [what, given, patterns] of cases) {
    const { device, made } = countingDevice();
    await assert.rejects(World.load(d, { device, assets: given }), (e: Error) => {
      assert.ok(e instanceof SceneAssetError, `${what}: ${e}`);
      assert.equal(e.problems.length, 2, `${what}: ${e.message}`);
      assert.match(e.message, /^scene spec assets: 2 assets cannot be used \(nothing was made\):/);
      for (const p of patterns) assert.match(e.message, p, what);
      return true;
    });
    assert.equal(made.buffers, 0, `${what}: no World was made`);
  }
  // A resolver is called once per id, however many bodies name it
  const twice = { ...d, bodies: [d.bodies[0], { ...d.bodies[0], position: [5, 0, 0] as Vec3 }, d.bodies[1]] };
  const calls: string[] = [];
  const scene = await World.load(twice, { device: fakeDevice(9), assets: (id) => (calls.push(id), assets.get(id)) });
  scene.world.destroy();
  assert.deepEqual(calls.sort(), ['ground', 'hill']);
  // loadSceneIntoWorld checks before it touches the World it is given
  const empty = await World.create({ device: fakeDevice(9), maxBodies: 4 });
  try {
    assert.throws(() => loadSceneIntoWorld(empty, d, { ground: assets.get('ground')! }), (e: Error) => e instanceof SceneAssetError && e.problems.length === 1 && /bodies\[1\] 'hill'/.test(e.message));
    assert.equal(empty.bodies.length, 0);
  } finally {
    empty.destroy();
  }
});

test('describe: a mesh or heightfield added without an asset id is a gap; an asset id is a non-empty string', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 8 });
  try {
    const ground = gridMesh(2, 1);
    assert.throws(() => world.addStaticMesh(ground, { asset: '' }), /addStaticMesh: asset must be a non-empty string/);
    assert.throws(() => world.addHeightfield({ heights: [0, 0, 0, 0], rows: 2, columns: 2, size: [1, 1], asset: 7 as Any }), /addHeightfield: asset must be a non-empty string/);
    assert.equal(world.bodies.length, 0);
    world.addStaticMesh(ground);
    world.addHeightfield({ heights: [0, 0, 0, 0], rows: 2, columns: 2, size: [1, 1] });
    assert.equal(world.bodies[0].asset, null);
    assert.throws(() => world.describe(), (e: Any) => e instanceof World.DescribeError && e.gaps.length === 2
      && /bodies\[0\]: is a static mesh added without an asset id/.test(e.message) && /bodies\[1\]: is a heightfield added without an asset id/.test(e.message));
  } finally {
    world.destroy();
  }
});

test('describe: a kinematic mesh is written at its pose (its velocity is not authored: written 0), and loads there', async () => {
  const { world, mesh, assets } = await geometryWorld();
  try {
    const turned: [number, number, number, number] = [0, Math.sin(0.4), 0, Math.cos(0.4)];
    mesh.set({ position: [1, 0.5, -2], rotation: turned, velocity: [0.5, 0, 0], angularVelocity: [0, 0.2, 0] });
    const d = world.describe();
    const m = d.bodies[0];
    assert.deepEqual([m.velocity, m.angularVelocity], [[0, 0, 0], [0, 0, 0]]);
    const scene = await World.load(d, { device: fakeDevice(9), assets });
    try {
      const b = scene.bodies[0];
      b.position.forEach((v, k) => assert.ok(Math.abs(v - [1, 0.5, -2][k]) < 1e-12, `position[${k}] ${v}`));
      b.rotation.forEach((v, k) => assert.ok(Math.abs(v - turned[k]) < 1e-15, `rotation[${k}] ${v}`));
      assert.deepEqual([b.velocity, b.angularVelocity], [[0, 0, 0], [0, 0, 0]]);
      assert.deepEqual(scene.world.describe(), d);
    } finally {
      scene.world.destroy();
    }
  } finally {
    world.destroy();
  }
});

test('describe → load → describe repeats for 200 random poses of a mesh and a heightfield; the loaded bodies are within an ulp', async () => {
  let seed = 7;
  const r = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 2 - 1;
  const ground = gridMesh(3, 1.5, (x, z) => 0.4 + 0.1 * x + 0.2 * z);
  const heights = Array.from({ length: 12 }, (_, i) => 3 + 0.3 * Math.sin(i));
  const assets: Record<string, SceneAsset> = { g: { type: 'mesh', ...ground }, h: { type: 'heightfield', rows: 3, columns: 4, heights } };
  const ulp = (x: number) => 2 ** (Math.floor(Math.log2(Math.abs(x))) - 52);
  let exact = 0;
  for (let n = 0; n < 200; n++) {
    const world = await World.create({ device: fakeDevice(9), maxBodies: 2 });
    const pose = () => ({ position: [100 * r(), 100 * r(), 100 * r()] as Vec3, rotation: [r(), r(), r(), r()] as [number, number, number, number] });
    world.addStaticMesh(ground, { asset: 'g', ...pose() });
    world.addHeightfield({ asset: 'h', heights, rows: 3, columns: 4, size: [2, 3], ...pose() });
    const d = world.describe();
    const scene = await World.load(d, { device: fakeDevice(9), assets });
    try {
      assert.deepEqual(scene.world.describe(), d, `pose ${n}`);
      scene.bodies.forEach((b, i) => b.position.forEach((x, k) => {
        const was = world.bodies[i].position[k];
        assert.ok(Math.abs(x - was) <= ulp(was), `pose ${n}: bodies[${i}].position[${k}] ${x} against ${was}`);
      }));
      if (scene.bodies.every((b, i) => b.position.every((x, k) => Object.is(x, world.bodies[i].position[k])))) exact++;
    } finally {
      world.destroy();
      scene.world.destroy();
    }
  }
  // Bit for bit unless the load's rotation differs from the one the body was placed with (the World normalizes a
  // given rotation twice, addStaticMesh then add: an offset no frame pose reproduces exactly)
  console.log(`random mesh and heightfield poses: ${exact} of 200 load bit for bit`);
  assert.ok(exact >= 150, `${exact} of 200`);
});
