// Meshes and heightfields through World.load on Dawn (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): a
// spec written by hand, naming a terrain mesh and a heightfield by asset id and the hash `sceneAssetHash` gives,
// loaded from its JSON with the assets, steps bit for bit as the same World written call by call (the same device,
// options and calls in the loader's order) for 480 steps, with spheres and boxes landing on both. The hashes, the
// asset checks and the describe round trips are tests/scene-spec-assets.test.ts.

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { World, sceneAssetHash, sceneSpecToJSON, type Body, type BodySpec3D, type SceneAsset, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/mesh-worlds.ts';

const DT = 1 / 120;
const IDENTITY: [number, number, number, number] = [0, 0, 0, 1];
const turn: [number, number, number, number] = [0, Math.sin(0.2), 0, Math.cos(0.2)];

// The assets: a bumpy bowl of a terrain mesh, and a heightfield bowl of 9 × 9 samples with one hole cell in a corner
const terrain = gridMesh(8, 3, (x, z) => 0.08 * (x * x + z * z) + 0.05 * Math.sin(2 * x) * Math.cos(1.7 * z));
const heights = Array.from({ length: 81 }, (_, k) => { const x = (k % 9) - 4, z = Math.floor(k / 9) - 4; return 0.05 * (x * x + z * z) + 0.03 * Math.sin(x + 2 * z); });
const holes = Array.from({ length: 64 }, (_, k) => (k === 0 ? 1 : 0));
const assets: Record<string, SceneAsset> = { terrain: { type: 'mesh', ...terrain }, field: { type: 'heightfield', rows: 9, columns: 9, heights, holes } };

const still = { velocity: [0, 0, 0] as Vec3, angularVelocity: [0, 0, 0] as Vec3, mass: 0, inertia: [0, 0, 0] as Vec3 };
const dynamic = (shape: 'box' | 'sphere', size: number, position: Vec3, mass: number): BodySpec3D => ({
  shape, size: [size, size, size], position, rotation: IDENTITY, velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass,
  inertia: Array(3).fill(shape === 'box' ? mass * size * size / 6 : 0.1 * mass * size * size) as Vec3, friction: 0.6, radius: shape === 'sphere' ? size / 2 : Math.sqrt(3) * size / 2,
});

function spec(): SceneSpec3D {
  return {
    version: 4, dimension: '3d', name: 'world-load assets', seed: null, up: 'z', gravity: [0, -9.81, 0], hulls: [],
    bodies: [
      // 0: the terrain's own frame at (−4, 0, 0), turned 0.4 rad about y; size and radius are for reading only
      { shape: 'mesh', size: [8, 1, 8], position: [-4, 0, 0], rotation: turn, ...still, friction: 0.7, radius: 6, mesh: { asset: 'terrain', hash: sceneAssetHash(assets.terrain), edgeAngle: 10 } },
      // 1: the heightfield's frame at (5, −0.2, 0), u16
      { shape: 'heightfield', size: [8, 1, 8], position: [5, -0.2, 0], rotation: IDENTITY, ...still, friction: 0.5, radius: 6, group: 2, heightfield: { asset: 'field', hash: sceneAssetHash(assets.field), rows: 9, columns: 9, size: [8, 8], precision: 'u16' } },
      // 2–5: a sphere and a box dropped on each
      dynamic('sphere', 0.5, [-4, 1.5, 0.3], 1), dynamic('box', 0.5, [-3, 2, -0.5], 2),
      dynamic('sphere', 0.5, [5, 1.5, 0.5], 1), dynamic('box', 0.5, [4, 2, -1], 2),
    ],
    constraints: [],
  };
}

/** Every body: position, rotation, velocity, angular velocity (13 numbers each). */
async function state(world: World, bodies: readonly Body[]): Promise<Float64Array> {
  await world.read();
  const out = new Float64Array(bodies.length * 13);
  bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
  return out;
}

gpuTest('World.load: a spec naming a mesh and a heightfield by asset steps bit for bit as the same World written call by call', async (device) => {
  const s = spec();
  const options = { device, dt: DT, iterations: 10 } as const;
  const scene = await World.load(sceneSpecToJSON(s), { ...options, assets });
  const world = await World.create({ ...options, maxBodies: s.bodies.length, gravity: [0, -9.81, 0] });
  try {
    // By hand, in the loader's order, with the asset ids (so this World describes too)
    const b: Body[] = [
      world.addStaticMesh({ positions: terrain.positions, indices: terrain.indices }, { position: [-4, 0, 0], rotation: turn, friction: 0.7, asset: 'terrain', edgeAngle: 10 })!,
      world.addHeightfield({ position: [5, -0.2, 0], rotation: IDENTITY, friction: 0.5, group: 2, asset: 'field', heights, rows: 9, columns: 9, size: [8, 8], holes, precision: 'u16' })!,
      ...s.bodies.slice(2).map((x) => {
        const common = { position: x.position, rotation: x.rotation, velocity: x.velocity, angularVelocity: x.angularVelocity, friction: x.friction, massProperties: { mass: x.mass, moments: x.inertia } };
        return (x.shape === 'sphere' ? world.addSphere({ ...common, radius: x.size[0] / 2 }) : world.addBox({ ...common, size: x.size }))!;
      }),
    ];
    assert.deepEqual(scene.bodies.map((x) => [x.shape, x.position, x.rotation, x.asset]), b.map((x) => [x.shape, x.position, x.rotation, x.asset]));
    for (let i = 0; i < 480; i++) {
      scene.step();
      world.step();
    }
    const [a, h] = [await scene.snapshot(), await state(world, b)];
    assert.equal(a.length, h.length);
    const names = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
    for (let i = 0; i < a.length; i++) if (!Object.is(a[i], h[i])) assert.fail(`bodies[${Math.floor(i / 13)}] ${names[i % 13]}: loaded ${a[i]}, by hand ${h[i]}`);
    // The dropped bodies landed on the terrain and the heightfield (not through them) and came to rest
    assert.ok(a.every(Number.isFinite));
    const at = (i: number, k: number) => a[13 * i + k];
    for (const i of [2, 3, 4, 5]) {
      assert.ok(at(i, 1) > -0.8 && at(i, 1) < 1, `bodies[${i}] rests at y ${at(i, 1)}`);
      assert.ok(Math.hypot(at(i, 7), at(i, 8), at(i, 9)) < 0.5, `bodies[${i}] speed ${Math.hypot(at(i, 7), at(i, 8), at(i, 9))}`);
    }
    // Described after stepping: the mesh and heightfield as the spec named them, their frames where it put them
    const d = scene.world.describe();
    assert.deepEqual([d.bodies[0].mesh, d.bodies[1].heightfield], [s.bodies[0].mesh, s.bodies[1].heightfield]);
    for (const i of [0, 1]) d.bodies[i].position.forEach((v, k) => assert.ok(Math.abs(v - s.bodies[i].position[k]) < 1e-6, `bodies[${i}] frame position[${k}] ${v}`));
    console.log(`World.load assets: a mesh, a heightfield and 4 bodies, 480 steps, bit-identical; rest heights ${[2, 3, 4, 5].map((i) => at(i, 1).toFixed(3)).join(', ')}`);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});
