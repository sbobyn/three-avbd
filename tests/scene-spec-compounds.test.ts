// Compounds in scene spec version 4 (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): a compound body holds
// its parts inline (box, sphere, capsule: a few numbers each; a hull part names an entry of `hulls`, which keeps the
// hull's centre and rotation in its points' frame), its parts' frame pose, and its stated mass and inertia. On the
// fake device: describe → World.load → describe gives the same document, and a compound that has not moved since
// it was added loads to the bit (pose, composition, mass); one that has moved loads at its position and within an
// ulp of its turn. Stepped on Dawn: tests-gpu/world-load-compounds.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, convexHull, cylinderHull, sceneSpecToJSON, type Body, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { avbdGpu3D, avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { referenceUnsupported } from '../src/scene/reference3d.ts';
import { worldUnsupported } from '../src/scene/world3d.ts';
import { sceneHash, sceneSpecFromJSON, sceneSpecVersion, validateSceneSpec, worldFeatures, type BodySpec3D, type CompoundPartSpec } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const IDENTITY: [number, number, number, number] = [0, 0, 0, 1];
/** A part (box by default); a field given as undefined is left out. */
const part = (p: Partial<CompoundPartSpec>): CompoundPartSpec =>
  Object.fromEntries(Object.entries({ shape: 'box', position: [0, 0, 0], rotation: IDENTITY, size: [1, 1, 1], density: 1, friction: 0.5, ...p }).filter(([, v]) => v !== undefined)) as unknown as CompoundPartSpec;
const compound = (parts: CompoundPartSpec[], extra: Partial<BodySpec3D> = {}): BodySpec3D => ({
  shape: 'compound', size: [2, 2, 2], position: [0, 0, 1], rotation: IDENTITY, velocity: [0, 0, 0], angularVelocity: [0, 0, 0],
  mass: 2, inertia: [0.4, 0.5, 0.6], friction: 0.5, radius: Math.sqrt(3), compound: { parts }, ...extra,
});
const HULL = (() => {
  const h = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1])!;
  return { vertices: Array.from(h.vertices), faces: h.faces.map((f) => ({ normal: [...f.normal] as Vec3, d: f.d, verts: [...f.verts] })), edges: h.edges.map((e) => [...e] as [number, number, number, number]), volume: h.volume, moments: [...h.moments] as Vec3, size: [...h.size] as Vec3, radius: h.radius, center: [...h.center] as Vec3, rotation: [...h.rotation] as [number, number, number, number] };
})();
const withBodies = (bodies: BodySpec3D[], hulls = [HULL]): SceneSpec3D => ({ version: 4, dimension: '3d', name: 'compounds', seed: null, up: 'z', gravity: -9.81, hulls, bodies, constraints: [] });

test('the spec: a compound is version 4, its parts inline; each refusal names the part and field', () => {
  const s = withBodies([compound([part({}), part({ shape: 'sphere', size: undefined, radius: 0.3, position: [1, 0, 0] }), part({ shape: 'hull', size: undefined, hull: 0, density: 2 })])]);
  assert.equal(validateSceneSpec(s), s);
  assert.equal(sceneSpecVersion(s), 4);
  assert.deepEqual(worldFeatures(s), ['bodies[0].shape (compound)']);
  const back = sceneSpecFromJSON(sceneSpecToJSON(s));
  assert.deepEqual(back, s);
  assert.equal(sceneHash(back), sceneHash(s));
  assert.throws(() => validateSceneSpec({ ...s, version: 3 }), /bodies\[0\]\.shape \(compound\) need version 4/);
  const one = (b: Partial<BodySpec3D> & Record<string, unknown>) => () => validateSceneSpec(withBodies([{ ...compound([part({})]), ...b } as BodySpec3D]));
  const parts = (...p: Partial<CompoundPartSpec>[]) => ({ compound: { parts: p.map(part) } });
  for (const [bad, pattern] of [
    [{ compound: undefined }, /bodies\[0\]\.compound must be \{ parts: \[\.\.\.\] \} with 1 to 16 parts/],
    [{ compound: { parts: Array(17).fill(part({})) } }, /with 1 to 16 parts/],
    [{ hull: 0 }, /bodies\[0\]\.hull does not apply to a compound/],
    [parts({ shape: 'cone' as Any }), /compound\.parts\[0\]\.shape must be 'box', 'sphere', 'capsule' or 'hull'/],
    [parts({}, { rotation: [0, 0, 0, 0] }), /compound\.parts\[1\]\.rotation must be a nonzero quaternion/],
    [parts({ density: 0 }), /parts\[0\]\.density must be above 0/],
    [parts({ friction: -1 }), /parts\[0\]\.friction must be at least 0/],
    [parts({ size: [1, 0, 1] }), /parts\[0\]\.size must be \[x, y, z\], each above 0/],
    [parts({ radius: 1 }), /parts\[0\]\.radius does not apply to a box part/],
    [parts({ shape: 'capsule', size: undefined, radius: 0.2 }), /parts\[0\]\.halfLength must be at least 0/],
    [parts({ shape: 'hull', size: undefined, hull: 1 }), /parts\[0\]\.hull is not a hull index/],
    [{ shape: 'box', size: [1, 1, 1], group: 2 }, /bodies\[0\]\.compound is for a body of shape 'compound'/],
  ] as [Any, RegExp][]) assert.throws(one(bad), pattern, JSON.stringify(bad));
});

test('loaders: the CPU reference, avbd-gpu-3d and Rapier refuse compounds by name; the World loads capsules and hulls together, as bodies and as parts (STE-4440)', async () => {
  const s = withBodies([compound([part({})])]);
  const settings = { dt: 1 / 60, iterations: 10 };
  assert.deepEqual(referenceUnsupported(s), ['bodies[0].shape (compound)']);
  await assert.rejects(avbdReference3D.create(s, settings), /no code for bodies\[0\]\.shape \(compound\)/);
  await assert.rejects(avbdGpu3D.create(s, settings), /avbd-gpu-3d: bodies\[0\]\.shape \(compound\) (is|are) not supported/);
  await assert.rejects(rapier3D.create(s, settings), /rapier-3d: cannot represent version 4 features \(bodies\[0\]\.shape \(compound\)\)/);
  const capsulePart = part({ shape: 'capsule', size: undefined, radius: 0.2, halfLength: 0.3 }), hullPart = part({ shape: 'hull', size: undefined, hull: 0 });
  const hullBody: BodySpec3D = { ...compound([]), shape: 'hull', hull: 0, compound: undefined };
  delete hullBody.compound;
  const capsuleBody: BodySpec3D = { ...hullBody, shape: 'capsule', hull: undefined, size: [0.4, 1, 0.4] };
  delete capsuleBody.hull;
  for (const bodies of [
    [hullBody, compound([capsulePart])],
    [compound([hullPart]), capsuleBody],
    [compound([capsulePart]), compound([hullPart])],
    [compound([capsulePart, hullPart])],
  ]) {
    assert.equal(worldUnsupported(withBodies(bodies)), null);
    const loaded = await World.load(withBodies(bodies), { device: fakeDevice(9) });
    assert.deepEqual(loaded.bodies.map((b) => b.shape), bodies.map((b) => b.shape));
    loaded.world.destroy();
  }
});

/** What a loaded body must equal of the original, to the bit: pose, velocity, the composed shape and mass. */
function sameBody(loaded: Body, original: Body, what: string): void {
  const bits = (x: readonly number[], y: readonly number[], field: string) => x.forEach((v, k) => assert.ok(Object.is(v, y[k]), `${what} ${field}[${k}]: ${v} against ${y[k]}`));
  bits(loaded.position, original.position, 'position');
  bits(loaded.rotation, original.rotation, 'rotation');
  bits(loaded.velocity, original.velocity, 'velocity');
  bits(loaded.angularVelocity, original.angularVelocity, 'angularVelocity');
  bits(loaded.size, original.size, 'size');
  assert.deepEqual(loaded.compound?.shape, original.compound?.shape, `${what}: the composed parts`);
  assert.deepEqual([loaded.compound?.mass, loaded.compound?.moments], [original.compound?.mass, original.compound?.moments], `${what}: the composed mass`);
  assert.deepEqual([loaded.group, loaded.collidesWith, loaded.gravityScale, loaded.damping, loaded.allowSleep, loaded.friction], [original.group, original.collidesWith, original.gravityScale, original.damping, original.allowSleep, original.friction], what);
}

test('describe → World.load → describe: compounds of primitive parts, written inline, load to the bit', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 8 });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    // A dumbbell: parts turned and offset, per-part density and friction, the compound turned, thrown, with version 4 options
    const dumbbell = world.addCompound({
      parts: [
        { shape: 'capsule', radius: 0.05, halfLength: 0.4, rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] },
        { shape: 'sphere', radius: 0.15, position: [0.45, 0, 0], density: 800, friction: 0.9 },
        { shape: 'box', size: [0.3, 0.3, 0.2], position: [-0.45, 0.02, 0], rotation: [0.1, 0.2, 0, 1] },
      ],
      position: [0.3, 1.2, -0.4], rotation: [0.2, -0.1, 0.4, 0.9], density: 400, friction: 0.3,
      velocity: [1, 0.5, 0], angularVelocity: [0, 2, 0.5], group: 4, gravityScale: 0.5, damping: { linear: 0.2 },
    })!;
    dumbbell.allowSleep = false;
    // Fixed, and one with its mass properties stated
    world.addCompound({ parts: [{ shape: 'box', size: [2, 0.2, 2] }, { shape: 'box', size: [0.2, 1, 2], position: [1, 0.5, 0] }], position: [3, 0.1, 0], fixed: true });
    world.addCompound({ parts: [{ shape: 'sphere', radius: 0.2 }, { shape: 'sphere', radius: 0.2, position: [0, 0.5, 0] }], position: [-2, 1, 0], massProperties: { mass: 3, moments: [0.2, 0.1, 0.2] } });
    const d = world.describe();
    assert.equal(d.version, 4);
    const c = d.bodies[1];
    assert.deepEqual([c.shape, c.position, c.rotation, c.velocity, c.friction, c.group, c.gravityScale], ['compound', [0.3, 1.2, -0.4], [0.2, -0.1, 0.4, 0.9], [1, 0.5, 0], 0.3, 4, 0.5]);
    assert.deepEqual(c.compound!.parts, [
      { shape: 'capsule', position: [0, 0, 0], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2], radius: 0.05, halfLength: 0.4, density: 400, friction: 0.3 },
      { shape: 'sphere', position: [0.45, 0, 0], rotation: IDENTITY, radius: 0.15, density: 800, friction: 0.9 },
      { shape: 'box', position: [-0.45, 0.02, 0], rotation: [0.1, 0.2, 0, 1], size: [0.3, 0.3, 0.2], density: 400, friction: 0.3 },
    ]);
    assert.deepEqual([c.mass, c.inertia], [dumbbell.compound!.mass, dumbbell.compound!.moments]);
    assert.deepEqual([d.bodies[2].mass, d.bodies[3].mass, d.bodies[3].inertia], [0, 3, [0.2, 0.1, 0.2]]);
    assert.deepEqual(d.hulls, []);
    const scene = await World.load(sceneSpecToJSON(d), { device: fakeDevice(9) });
    try {
      scene.bodies.slice(1).forEach((b, i) => sameBody(b, world.bodies[i + 1], `bodies[${i + 1}]`));
      assert.deepEqual(scene.world.describe(), d);
    } finally {
      scene.world.destroy();
    }
  } finally {
    world.destroy();
  }
});

test('a rolling hull child survives scene v4 roundtrip on an eight-buffer device without a native hull binding', async () => {
  const world = await World.create({ device: fakeDevice(8), maxBodies: 4 });
  try {
    assert.equal(world.hullsEnabled, false);
    const hull = cylinderHull(0.5, 0.2, 7, { rolling: true });
    world.addCompound({ parts: [
      { shape: 'hull', hull, position: [1, 0, 0], rotation: [0.5, 0, 0, 1] },
      { shape: 'hull', hull, position: [-1, 0, 0], rotation: [0.5, 0, 0, 1] },
    ] });
    const spec = world.describe();
    assert.equal(spec.version, 4);
    assert.deepEqual(spec.hulls.map(h => h.rollingCylinder), [true]);
    const loaded = await World.load(sceneSpecToJSON(spec), { device: fakeDevice(8) });
    try { assert.deepEqual(loaded.world.describe(), spec); } finally { loaded.world.destroy(); }
  } finally { world.destroy(); }
});

test('describe → World.load → describe: hull parts go through hulls with their centre and rotation, beside native hull bodies sharing a hull', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 8 });
  try {
    const points = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0.8, 0.7, 0.3];
    const shared = convexHull(points)!;
    assert.notDeepEqual(shared.center, [0, 0, 0]);
    // Hull parts from points and from a prebuilt hull (shared by two compounds and a native hull body), with a box part
    const a = world.addCompound({ parts: [{ shape: 'hull', points, position: [0.2, 0, 0], rotation: [0, 0.3, 0, 1] }, { shape: 'hull', hull: shared, position: [-1, 0, 0] }, { shape: 'box', size: [0.2, 0.2, 0.2], friction: 0.9 }], position: [0, 3, 0], density: 300 })!;
    world.addCompound({ parts: [{ shape: 'hull', hull: shared, rotation: [0.5, 0, 0, 1] }], position: [2, 3, 0], fixed: true });
    world.addHull({ shape: shared, position: [4, 1, 0], density: 2 });
    const d = world.describe();
    // One entry per hull for parts (their centre and rotation kept), one for the native body (its principal frame: none)
    assert.equal(d.hulls.length, 3);
    const [fromPoints, sharedPart, sharedBody] = d.hulls;
    assert.deepEqual([fromPoints.center, sharedPart.center, sharedPart.rotation], [[...a.compound!.given!.parts[0].hull!.center], [...shared.center], [...shared.rotation]]);
    assert.deepEqual([sharedBody.center, sharedBody.rotation], [[0, 0, 0], IDENTITY]);
    assert.deepEqual([d.bodies[0].compound!.parts.map((p) => p.hull), d.bodies[1].compound!.parts.map((p) => p.hull), d.bodies[2].hull], [[0, 1, undefined], [1], 2]);
    const scene = await World.load(sceneSpecToJSON(d), { device: fakeDevice(9) });
    try {
      scene.bodies.slice(0, 2).forEach((b, i) => sameBody(b, world.bodies[i], `bodies[${i}]`));
      assert.deepEqual([scene.bodies[2].position, scene.bodies[2].rotation], [world.bodies[2].position, world.bodies[2].rotation]);
      // The loaded parts share the hull as the original's did
      const hullOf = (b: Body, k: number) => b.compound!.shape.children[k].hull;
      assert.equal(hullOf(scene.bodies[0], 1), hullOf(scene.bodies[1], 0));
      assert.deepEqual(scene.world.describe(), d);
    } finally {
      scene.world.destroy();
    }
  } finally {
    world.destroy();
  }
});

test('describe: a compound that has moved is written by the pose of its parts frame there; it loads within an ulp of its pose', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4 });
  try {
    const c = world.addCompound({ parts: [{ shape: 'box', size: [1, 0.2, 0.3], position: [0.3, 0, 0] }, { shape: 'sphere', radius: 0.25, position: [-0.4, 0.1, 0], density: 3 }], position: [1, 2, 3], rotation: [0.1, 0.2, 0.3, 0.9] })!;
    const ulp = (x: number) => 2 ** (Math.floor(Math.log2(Math.abs(x))) - 52);
    let exact = 0;
    let seed = 3;
    const r = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 2 - 1;
    for (let n = 0; n < 50; n++) {
      c.set({ position: [10 * r(), 10 * r(), 10 * r()], rotation: [r(), r(), r(), r()], velocity: [r(), r(), r()] });
      const d = world.describe();
      const scene = await World.load(d, { device: fakeDevice(9) });
      try {
        const b = scene.bodies[0];
        b.position.forEach((x, k) => assert.ok(Math.abs(x - c.position[k]) <= ulp(Math.max(Math.abs(c.position[k]), 1)), `move ${n}: position[${k}] ${x} against ${c.position[k]}`));
        if (b.position.every((x, k) => Object.is(x, c.position[k]))) exact++;
        b.rotation.forEach((x, k) => assert.ok(Math.abs(x - c.rotation[k]) <= 2.3e-16, `move ${n}: rotation[${k}] ${x} against ${c.rotation[k]}`));
        assert.deepEqual(b.velocity, c.velocity);
        assert.deepEqual(scene.world.describe(), d, `move ${n}`);
      } finally {
        scene.world.destroy();
      }
    }
    // As a mesh's frame: exact unless the load turns the centre-of-mass offset (under 1 m here) by a rotation an ulp
    // off the body's, which moves the sum by up to an ulp of the offset
    console.log(`moved compounds: ${exact} of 50 load at their position to the bit`);
    assert.ok(exact >= 40, `${exact} of 50`);
  } finally {
    world.destroy();
  }
});
