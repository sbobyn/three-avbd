import assert from 'node:assert/strict';
import * as T from 'three';
import { World } from '../src/lib/index.ts';
import { cookConvexVolume, addCollider, cookCollider, fitBoneProxies } from '../src/lib/cook.ts';
import { gpuTest } from './device.ts';

gpuTest('mesh lab: one World steps cooked rigid, soft cage and cloth together', async device => {
  const world = await World.create({ device, maxBodies: 40, maxParticles: 512, dt: 1 / 120, particlePairMarginFraction: .1 });
  try {
    world.addBox({ fixed: true, position: [0, -.05, 0], size: [4, .1, 4] });
    const g = new T.BoxGeometry(.55, .35, .45).translate(0, .5, 0);
    const cage = cookConvexVolume(g, 500);
    const set = world.addParticles({ positions: cage.positions, masses: cage.masses, radius: .015 })!;
    world.addTets(set, cage.tets, { youngs: 80000, poisson: .35, damping: .003, collide: true });
    const block = addCollider(world, cookCollider(g, { level: 'box' }), { position: [.9, .2, 0] })!;
    const plane = new T.PlaneGeometry(1.2, 1.2, 20, 20).rotateX(-Math.PI / 2).translate(0, 1.15, 0);
    const cloth = world.addCloth(plane, { density: .3, bending: .0001, selfCollision: true })!;
    for (let i = 0; i < 180; i++) world.step();
    await world.read();
    assert.ok(block.position[1] > 0 && block.position[1] < .5);
    assert.ok(set.positions.every(Number.isFinite) && cloth.set.positions.every(Number.isFinite));
    assert.ok(set.positions[25] > 0 && set.positions[25] < .5);
    const counts = await world.readContactStorage();
    assert.equal(counts.overflowSteps, 0);
    assert.equal(counts.heldSteps, 0);
  } finally { world.destroy(); }
});

gpuTest('bone fit drives a live capsule through a skeleton binding', async device => {
  const world = await World.create({ device, maxBodies: 8, maxTargets: 1 });
  try {
    const g = new T.BoxGeometry(.2, .8, .2).translate(0, .4, 0);
    const n = g.attributes.position.count;
    g.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
    const weights = new T.Float32BufferAttribute(new Float32Array(n * 4), 4);
    for (let i = 0; i < n; i++) weights.setX(i, 1);
    g.setAttribute('skinWeight', weights);
    const mesh = new T.SkinnedMesh(g);
    const bone = new T.Bone();
    mesh.add(bone);
    mesh.bind(new T.Skeleton([bone]));
    const { proxies } = fitBoneProxies(mesh);
    const binding = world.bindSkeleton({ skeleton: mesh.skeleton, proxies })!;
    world.step();
    bone.position.x = .3;
    mesh.updateMatrixWorld();
    binding.update();
    world.step();
    await world.read();
    assert.equal(world.bodies.length, 1);
    assert.ok(Math.abs(world.bodies[0].position[0] - .3) < 1e-5);
  } finally { world.destroy(); }
});

gpuTest('physics mesh sidecar: one read drives original pivot and a moving clone', async device => {
  const { preparePhysicsMesh, readPhysicsMesh } = await import('../src/lib/cook.ts');
  const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0] });
  try {
    const mesh = new T.Mesh(new T.BoxGeometry(.5, 1, .25).translate(1, 0, 0));
    const clone = mesh.clone();
    clone.position.z = 4;
    const asset = readPhysicsMesh(mesh, JSON.stringify(preparePhysicsMesh(mesh, { level: 'box', density: 50 })));
    const a = asset.add(world, mesh, { fixed: true })!;
    const b = asset.add(world, clone, { velocity: [2, 0, 0] })!;
    for (let i = 0; i < 10; i++) world.step();
    await world.read();
    a.sync();
    b.sync();
    assert.ok(mesh.position.length() < 1e-5);
    assert.ok(Math.abs(clone.position.x - 20 * world.dt) < 1e-4);
    assert.ok(Math.abs(clone.position.z - 4) < 1e-5);
    b.remove();
    assert.equal(b.body.alive, false);
    assert.equal(a.body.alive, true);
  } finally { world.destroy(); }
});
