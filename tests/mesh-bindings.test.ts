import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three';
import { bindSurface, fitBoneProxies } from '../src/lib/cook.ts';
import { buildClothTopology } from '../src/lib/cloth-topology.ts';

test('detailed cloth follows a coarse surface under affine deformation, including UV seams', () => {
  const grid = new T.PlaneGeometry(2, 2, 8, 8);
  const top = buildClothTopology(grid.attributes.position.array, grid.index!.array);
  const points = [.43, -.51, .02, .43, -.51, .02, 1, 1, 0];
  const { particles, weights, worstDistance } = bindSurface(top, points, .03);
  assert.ok(Math.abs(worstDistance - .02) < 1e-8);
  const height = (x: number, y: number) => 2 * x + 4 * y + .4;
  for (let i = 0; i < points.length; i += 3) {
    let y = 0;
    for (let k = i; k < i + 3; k++) {
      const j = particles[k] * 3;
      y += weights[k] * height(top.positions[j], top.positions[j + 1]);
    }
    assert.ok(Math.abs(y - height(points[i], points[i + 1])) < 1e-6);
  }
  assert.throws(() => bindSurface(top, points, .01), /outside/);
  assert.throws(() => bindSurface(top, [NaN, 0, 0], .01), /position/);
  assert.throws(() => bindSurface({ ...top, triangles: new Uint32Array(3) }, points, .01), /Degenerate/);
});

test('capsule fit stays in the bind frame, drops weak bones and respects scale', () => {
  const g = new T.BoxGeometry(.2, .8, .2).translate(0, .4, 0);
  const n = g.attributes.position.count;
  g.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
  const w = new T.Float32BufferAttribute(new Float32Array(n * 4), 4);
  for (let i = 0; i < n; i++) w.setX(i, 1);
  g.setAttribute('skinWeight', w);
  const mesh = new T.SkinnedMesh(g);
  mesh.scale.setScalar(2);
  mesh.position.set(3, 2, 1);
  const bone = new T.Bone(), tip = new T.Bone();
  mesh.add(bone);
  bone.add(tip);
  mesh.updateMatrixWorld();
  mesh.bind(new T.Skeleton([bone, tip]));
  bone.rotation.z = .7;
  mesh.updateMatrixWorld();
  const { proxies, skipped } = fitBoneProxies(mesh, .8);
  assert.deepEqual(skipped, [1]);
  const p = proxies[0];
  assert.ok('capsule' in p);
  assert.ok(Math.abs(p.capsule.radius - .16) < 1e-6);
  assert.ok(Math.abs(p.capsule.to[1] - 1.44) < 1e-6);
  w.setX(0, .1);
  assert.throws(() => fitBoneProxies(mesh), /sum/);
});

test('closed convex cage conserves volume and mass and rejects unsuitable surfaces', async () => {
  const { cookConvexVolume } = await import('../src/lib/cook.ts');
  const g = new T.BoxGeometry(2, 3, 4).translate(12, 7, -10);
  const r = cookConvexVolume(g, 3);
  assert.equal(r.volume, 24);
  assert.equal(r.masses.reduce((a, b) => a + b), 72);
  assert.equal(r.tets.length, 48);
  assert.equal(r.positions.length, 27);
  assert.throws(() => cookConvexVolume(new T.PlaneGeometry(), 1), /closed/);
  const dent = new T.BoxGeometry(1, 1, 1, 2, 2, 2);
  dent.attributes.position.setX(4, .3);
  assert.throws(() => cookConvexVolume(dent, 1), /Concave/);
  assert.throws(() => cookConvexVolume(new T.SphereGeometry(1, 64, 32), 1), /512/);
});

test('ragdoll skips helper bones and joins both local anchors at the posed pivot', async () => {
  const { cookRagdoll } = await import('../src/lib/cook.ts');
  const g = new T.BufferGeometry();
  const points: number[] = [], ids: number[] = [], weights: number[] = [];
  for (const bone of [0, 2]) for (const x of [-.1, .1]) for (const y of [0, 1]) for (const z of [-.1, .1]) {
    points.push(x, y + bone / 2, z);
    ids.push(bone, 0, 0, 0);
    weights.push(1, 0, 0, 0);
  }
  g.setAttribute('position', new T.Float32BufferAttribute(points, 3));
  g.setAttribute('skinIndex', new T.Uint16BufferAttribute(ids, 4));
  g.setAttribute('skinWeight', new T.Float32BufferAttribute(weights, 4));
  const mesh = new T.SkinnedMesh(g);
  const bones = [new T.Bone(), new T.Bone(), new T.Bone()];
  mesh.add(bones[0]);
  bones[0].add(bones[1]);
  bones[1].add(bones[2]);
  bones[2].position.y = 1;
  mesh.updateMatrixWorld();
  mesh.bind(new T.Skeleton(bones));
  bones[0].rotation.z = .4;
  bones[2].rotation.x = -.6;
  mesh.updateMatrixWorld();
  const { bodies, joints, skipped } = cookRagdoll(mesh);
  assert.deepEqual(skipped, [1]);
  assert.equal(joints.length, 1);
  assert.equal(bodies.length, 2);
  const j = joints[0];
  const pivot = new T.Vector3().setFromMatrixPosition(bones[2].matrixWorld);
  for (const [i, local] of [[j.a, j.options.anchorA], [j.b, j.options.anchorB]] as const) {
    const o = bodies[i].options;
    const actual = new T.Vector3().fromArray(local!).applyQuaternion(new T.Quaternion().fromArray(o.rotation!))
      .add(new T.Vector3().fromArray(o.position!));
    assert.ok(actual.distanceTo(pivot) < 1e-7);
  }
});
