// Scene spec version 4, last slice (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"), on the shared fake device
// (no GPU): sensors, world joints (the version 1 world joint, and 'inertial-hard' as version 4), a distance element's
// strain limit and damping, bending elements with their weights, aero elements and the wind.
// - A World with each of them describes at version 4, naming each first use, and describe → load → describe gives
//   the same document. A cloth (addCloth: stretch with a strain limit and damping, cross springs, bending, aero,
//   tethers, pins) is elements throughout: its painted and built values are resolved into them.
// - Bending weights are written only when the described positions do not give them to the bit; given weights
//   (BendingOptions.weights) are carried, and the default addBending computes what it did.
// - A World with only a (legacy) world joint describes at version 1, and the CPU reference loads it.
// - What the validator, the World loader and the other loaders refuse, by name.
// Stepping bit for bit against the hand-built World is tests-gpu/world-load-elements.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { World, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { avbdGpu3D, avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { referenceUnsupported, toReference3D } from '../src/scene/reference3d.ts';
import { sceneSpecVersion, validateSceneSpec, worldFeatures, type BendingElementSpec, type DistanceElementSpec } from '../src/scene/spec.ts';
import { loadSceneIntoWorld, sceneWorldOptions } from '../src/scene/world3d.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

async function roundTrip(spec: SceneSpec3D): Promise<SceneSpec3D> {
  const scene = await World.load(spec, { device: fakeDevice(9) });
  try {
    return scene.world.describe();
  } finally {
    scene.world.destroy();
  }
}

/** A World with a sensor, two world joints, a cloth with every element kind, and gusty wind (gravity zero, wind up +z when `up`). */
async function elementsWorld(gravity: Vec3 = [0, -9.81, 0], up?: Vec3) {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 8, maxParticles: 256, gravity });
  world.addBox({ size: [1, 0.2, 1], position: [0, 0.5, 0], fixed: true, sensor: true });
  const bob = world.addBox({ size: [0.2, 0.2, 0.2], position: [2, 1, 0] })!;
  world.addWorldJoint(bob, { anchorWorld: [2, 2, 0], anchorBody: [0, 0.1, 0] });
  const ball = world.addSphere({ radius: 0.1, position: [3, 1, 0] })!;
  world.addWorldJoint(ball, { anchorWorld: [3, 1.5, 0], policy: 'inertial-hard' });
  world.wind = { velocity: [4, 0, 1.5], gust: 0.3, pressure: 0.6, ...(up ? { up } : {}) };
  const cloth = world.addCloth(new THREE.PlaneGeometry(0.6, 0.4, 6, 4), {
    matrix: new THREE.Matrix4().makeTranslation(0.3, 1.6, 0), density: 0.15, stretch: 2e4, strainLimit: 0.03, damping: 0.002,
    bend: 50, bending: 1e-4, aero: { drag: 1.2 }, tethers: true, pins: [0, 4 * 7],
  })!;
  return { world, cloth };
}

test('describe: sensors, world joints, strain limits, damping, bending, aero and wind are version 4 content, and describe → load → describe is the same document', async () => {
  const { world, cloth } = await elementsWorld();
  try {
    const d = world.describe();
    assert.equal(d.version, 4);
    const features = worldFeatures(d);
    for (const f of ['bodies[0].sensor', 'constraints[1].worldAnchorPolicy', 'elements[0].strainLimit', 'elements[0].damping', 'wind']) assert.ok(features.includes(f), `${f} in ${features.join(', ')}`);
    assert.ok(features.some((f) => /^elements\[\d+\]\.type \(bending\)$/.test(f)) && features.some((f) => /^elements\[\d+\]\.type \(aero\)$/.test(f)), features.join(', '));
    assert.equal(d.bodies[0].sensor, true);
    assert.equal(d.bodies[1].sensor, undefined);
    // World joints: the version 1 world joint, after the other constraints, 'inertial-hard' named
    assert.deepEqual(d.constraints.map((c: Any) => [c.type, c.a, c.b, c.stiffnessAng, c.fracture, c.worldAnchorPolicy]), [['joint', null, 1, 0, null, undefined], ['joint', null, 2, 0, null, 'inertial-hard']]);
    assert.deepEqual([(d.constraints[0] as Any).anchorA, (d.constraints[0] as Any).anchorB], [[2, 2, 0], [0, 0.1, 0]]);
    // Elements: each kind as many as the cloth made, in the order distance and attachment, bending, aero
    const kinds = d.elements!.map((e) => e.type);
    const count = (k: string) => kinds.filter((t) => t === k).length;
    assert.equal(count('bending'), cloth.bending.reduce((n, b) => n + b.bending.count, 0));
    assert.equal(count('aero'), cloth.aero!.count);
    assert.equal(kinds.lastIndexOf('distance') < kinds.indexOf('bending') && kinds.lastIndexOf('bending') < kinds.indexOf('aero'), true);
    const distances = d.elements!.filter((e): e is DistanceElementSpec => e.type === 'distance');
    // Stretch edges: the strain limit and damping; cross springs: damping only; tethers: a strain limit, no damping
    assert.ok(distances.some((e) => e.strainLimit === 0.03 && e.damping === 0.002), 'stretch');
    assert.ok(distances.some((e) => e.strainLimit === undefined && e.damping === 0.002), 'cross springs');
    assert.ok(distances.some((e) => e.strainLimit === 0.03 && e.damping === undefined), 'tethers');
    // Every rest length is the element's own (the cloth's rest, never re-measured at load)
    assert.ok(distances.every((e) => typeof e.rest === 'number'));
    // A cloth that was never stepped bends about where its particles are: no weights written
    const bends = d.elements!.filter((e): e is BendingElementSpec => e.type === 'bending');
    assert.ok(bends.every((e) => e.weights === undefined && e.stiffness === 1e-4 && e.damping === 0.002));
    assert.ok(d.elements!.every((e) => e.type !== 'aero' || e.drag === 1.2));
    assert.deepEqual(d.wind, { velocity: [4, 0, 1.5], gust: 0.3, pressure: 0.6 });
    validateSceneSpec(d);
    assert.deepEqual(await roundTrip(d), d);
    // The other loaders refuse it by name
    assert.throws(() => toReference3D(d), /bodies\[0\]\.sensor.*constraints\[1\]\.worldAnchorPolicy/);
    for (const name of ['bodies[0].sensor', 'wind']) assert.ok(referenceUnsupported(d).includes(name), name);
    await assert.rejects(avbdReference3D.create(d, { dt: 1 / 60, iterations: 10 }), /bodies\[0\]\.sensor/);
    await assert.rejects(avbdGpu3D.create(d, { dt: 1 / 60, iterations: 10 }), /bodies\[0\]\.sensor/);
    await assert.rejects(rapier3D.create(d, { dt: 1 / 60, iterations: 10 }), /cannot represent particles, elements/);
    // Without the cloth, Rapier names the sensor and the policy
    const { particles: _p, elements: _e, wind: _w, ...rigid } = d;
    await assert.rejects(rapier3D.create({ ...rigid, version: 4 }, { dt: 1 / 60, iterations: 10 }), /version 4 features \(.*bodies\[0\]\.sensor, constraints\[1\]\.worldAnchorPolicy/);
  } finally {
    world.destroy();
  }
});

test('describe: with zero gravity the wind\'s up is written when it is not +y, and loads back', async () => {
  for (const [up, written] of [[[0, 0, 2], [0, 0, 1]], [[0, 5, 0], undefined]] as [Vec3, Vec3 | undefined][]) {
    const { world } = await elementsWorld([0, 0, 0], up);
    try {
      const d = world.describe();
      assert.deepEqual(d.wind!.up, written);
      const scene = await World.load(d, { device: fakeDevice(9) });
      try {
        assert.deepEqual(scene.world.wind.up, written ?? [0, 1, 0]);
        assert.deepEqual(scene.world.solver.params.up, written ?? [0, 1, 0]);
        assert.deepEqual(scene.world.describe(), d);
      } finally {
        scene.world.destroy();
      }
    } finally {
      world.destroy();
    }
  }
  // With gravity, up is against it whatever wind.up says: not written
  const { world } = await elementsWorld([0, -9.81, 0], [1, 0, 0]);
  try {
    assert.equal(world.describe().wind!.up, undefined);
  } finally {
    world.destroy();
  }
});

test('describe: bending weights are written when the particles no longer give them, and BendingOptions.weights carries them', async () => {
  const quad = (fold: number) => [0, 0, 0, 1, 0, 0, 0.5, 0.8, 0, 0.5, -0.8, fold];
  const flat = await World.create({ device: fakeDevice(9), maxBodies: 1, maxParticles: 4, gravity: [0, 0, 0] });
  const folded = await World.create({ device: fakeDevice(9), maxBodies: 1, maxParticles: 4, gravity: [0, 0, 0] });
  try {
    const a = flat.addBending(flat.addParticles({ positions: quad(0), radius: 0.01 })!, [0, 1, 2, 3], { stiffness: 0.01 });
    // Default: the weights from where the particles are, as always
    const set = folded.addParticles({ positions: quad(0.4), radius: 0.01 })!;
    const computed = folded.addBending(set, [0, 1, 2, 3], { stiffness: 0.01 });
    assert.ok(!Array.from(computed.K).every((k, i) => k === a.K[i]), 'a fold gives other weights');
    // Given: exactly those
    const given = folded.addBending(set, [[0, 1, 2, 3]], { stiffness: 0.02, damping: 0.001, weights: { K: a.K, c: a.c } });
    assert.deepEqual([Array.from(given.K), Array.from(given.c)], [Array.from(a.K), Array.from(a.c)]);
    const d = folded.describe();
    const [e0, e1] = d.elements as BendingElementSpec[];
    assert.equal(e0.weights, undefined, 'computed from these positions: left out');
    assert.deepEqual(e1.weights, { K: Array.from(a.K), c: a.c[0] });
    assert.deepEqual(await roundTrip(d), d);
    // And the load holds them
    const scene = await World.load(d, { device: fakeDevice(9) });
    try {
      assert.deepEqual(Array.from(scene.bends[1]!.K), Array.from(a.K));
      assert.equal(scene.bends[1]!.damping, 0.001);
    } finally {
      scene.world.destroy();
    }
    // Refusals of the option
    for (const weights of [{ K: [1, 2, 3], c: [1] }, { K: [1, 2, 3, 4], c: [] }, { K: [1, 2, 3, Infinity], c: [1] }, { K: [1, 2, 3, 1e39], c: [1] }, { K: [1, 2, 3, 4], c: [0] }, null]) {
      assert.throws(() => folded.addBending(set, [0, 1, 2, 3], { stiffness: 1, weights: weights as Any }), /weights are \{ K: four numbers per element, c: one per element \}/);
    }
    assert.throws(() => folded.addBending(set, [0, 1, 2, 2], { stiffness: 1, weights: { K: [1, 2, 3, 4], c: [1] } }), /four different particles/);
  } finally {
    flat.destroy();
    folded.destroy();
  }
});

test('describe: a World with only a legacy world joint is version 1, and the CPU reference loads it', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 2, gravity: [0, 0, -9.81] });
  try {
    const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 0, 1] })!;
    world.addWorldJoint(box, { anchorWorld: [0, 0, 2], anchorBody: [0, 0, 0.1] });
    const d = world.describe();
    assert.equal(d.version, 1);
    assert.deepEqual(worldFeatures(d), []);
    assert.equal((d.constraints[0] as Any).torqueArm, 3 * 0.2 ** 2);
    assert.deepEqual(await roundTrip(d), d);
    const solver = toReference3D(d);
    assert.equal(solver.bodies.length, 1);
  } finally {
    world.destroy();
  }
});

test('validation and the World loader refuse what version 4 elements, sensors and world joints cannot be', async () => {
  const { world } = await elementsWorld();
  const base = world.describe();
  world.destroy();
  const bad = (edit: (s: Any) => void) => () => {
    const s = structuredClone(base) as Any;
    edit(s);
    validateSceneSpec(s);
  };
  const first = (type: string) => base.elements!.findIndex((e) => e.type === type);
  const [b, a, dist] = [first('bending'), first('aero'), first('distance')];
  assert.throws(bad((s) => { s.version = 3; }), /bodies\[0\]\.sensor, .* need version 4/);
  assert.throws(bad((s) => { s.bodies[0].sensor = false; }), /bodies\[0\]\.sensor is true or absent/);
  assert.throws(bad((s) => { s.bodies[0].shape = 'capsule'; s.bodies[0].size = [0.2, 0.6, 0.2]; }), /bodies\[0\]\.sensor: a sensor is a box, sphere or hull/);
  assert.throws(bad((s) => { s.constraints[0].worldAnchorPolicy = 'legacy'; }), /worldAnchorPolicy is 'inertial-hard' or absent/);
  assert.throws(bad((s) => { s.constraints[1].fracture = 5; }), /constraints\[1\]\.worldAnchorPolicy is for a world joint/);
  assert.throws(bad((s) => { s.elements[dist].strainLimit = 0; }), new RegExp(`elements\\[${dist}\\]\\.strainLimit must be above 0`));
  assert.throws(bad((s) => { s.elements[dist].stiffness = null; }), /needs a finite stiffness/);
  assert.throws(bad((s) => { s.elements[dist].damping = -1; }), /damping must be above 0/);
  assert.throws(bad((s) => { s.elements[b].particles = [0, 1, 2, 2]; }), new RegExp(`elements\\[${b}\\]\\.particles must be 4 different particle indices`));
  assert.throws(bad((s) => { s.elements[b].particles = [0, 1, 2]; }), /must be 4 different/);
  assert.throws(bad((s) => { s.elements[b].stiffness = 0; }), /stiffness must be above 0 \(N·m\)/);
  assert.throws(bad((s) => { s.elements[b].weights = { K: [1, 2, 3], c: 1 }; }), /weights must be \{ K: \[four numbers\], c \} with c above 0/);
  assert.throws(bad((s) => { s.elements[b].weights = { K: [1, 2, 3, 4], c: 0 }; }), /with c above 0/);
  assert.throws(bad((s) => { s.elements[a].particles = [0, 1, 999]; }), /particles must be 3 different particle indices/);
  assert.throws(bad((s) => { s.elements[a].drag = 0; }), /drag must be above 0/);
  assert.throws(bad((s) => { s.wind.gust = -1; }), /wind must be \{ velocity/);
  assert.throws(bad((s) => { s.wind.up = [0, 0, 0]; }), /wind\.up must be \[x, y, z\], not zero/);
  assert.throws(bad((s) => { s.elements = s.elements.filter((e: Any) => e.type !== 'aero'); }), /wind needs aero elements/);
  // A sensor with a mesh: refused before the World is touched
  assert.throws(bad((s) => {
    s.bodies.push({ shape: 'mesh', size: [1, 1, 1], position: [0, 0, 0], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass: 0, inertia: [0, 0, 0], friction: 0.5, radius: 1, mesh: { asset: 'm', hash: `sha256:${'0'.repeat(64)}` } });
  }), /bodies\[3\] is a mesh in a spec with sensors \(bodies\[0\]\)/);
  // The World loader: a world constraint other than a world joint, and a bending element across two sets
  const loadInto = async (s: SceneSpec3D) => {
    const w = await World.create({ device: fakeDevice(9), ...sceneWorldOptions(s) });
    try {
      loadSceneIntoWorld(w, s);
    } finally {
      w.destroy();
    }
  };
  const hinge = structuredClone(base) as Any;
  hinge.constraints[0] = { type: 'hinge', a: null, b: 1, anchorA: [0, 0, 0], anchorB: [0, 0, 0], axisA: [0, 0, 1], rest: [0, 0, 0, 1], fracture: null, fractureLinear: false };
  await assert.rejects(loadInto(hinge), /constraints\[0\] is attached to the world \(a: null\) and is not a hard ball joint that never breaks/);
  const split = structuredClone(base) as Any;
  const n = split.particles.length;
  split.particleSets = [{ first: 0, count: 2 }, { first: 2, count: n - 2 }];
  split.elements = split.elements.filter((e: Any) => e.type === 'bending' && e.particles.some((p: number) => p < 2) && e.particles.some((p: number) => p >= 2)).slice(0, 1);
  split.elements.push(...base.elements!.filter((e) => e.type === 'aero').slice(0, 1).map((e) => ({ ...e, particles: [2, 3, 4] })));
  assert.equal(split.elements[0].type, 'bending');
  split.version = sceneSpecVersion(split);
  await assert.rejects(loadInto(split), /elements\[0\] has particles in more than one particle set; the World's bending elements are on one set/);
});
