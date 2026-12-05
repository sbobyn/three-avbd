import assert from 'node:assert/strict';
import { test } from 'node:test';
import { gpuScenes3D } from '../src/avbd3d/bench-scenes.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { sceneByName, scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { hull, hullOf, isSail, isSphere, sail, sphere } from '../src/avbd3d/shapes.ts';
import { benchScenes } from '../src/avbd2d/bench-scenes.ts';
import { scenes as scenes2D } from '../src/avbd2d/ref/scenes.ts';
import { Solver as Solver2D } from '../src/avbd2d/ref/solver.ts';
import { CASES, jitterScene, makeScene, referenceFromScene, sceneHash as legacyHash, specFromScene, specHash } from '../src/comparison/scenes.ts';
import { specFromSolver2D, toReference2D } from '../src/scene/reference2d.ts';
import { SdfCollisionAdapter } from '../src/avbd3d/ref/sdf/adapter.ts';
import { AnalyticField, type Field } from '../src/avbd3d/ref/sdf/shapes.ts';
import { spawnInto3D, specFromSolver3D, toReference3D, toSdfReference3D } from '../src/scene/reference3d.ts';
import { initialBodyCount, sceneHash, sceneSpecFromJSON, sceneSpecToJSON, validateSceneSpec } from '../src/scene/spec.ts';

const SETTINGS = ['dt', 'iterations', 'alpha', 'betaLin', 'betaAng', 'gamma'] as const;
const state = (s: Solver) => s.bodies.map((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);

// The migration's premise (docs/SCENE_SPEC.md): a scene rebuilt from its snapshot is the same
// scene to the reference solver, bit for bit, including through JSON.
test('every 3D reference scene steps identically after a snapshot, JSON and reload', () => {
  for (const scene of scenes) {
    const original = new Solver();
    scene.build(original);
    const spec = specFromSolver3D(original, scene.name);
    const reloaded = toReference3D(sceneSpecFromJSON(sceneSpecToJSON(spec)) as typeof spec);
    for (const k of SETTINGS) reloaded[k] = original[k];
    assert.equal(reloaded.bodies.length, original.bodies.length, scene.name);
    for (let i = 0; i < 20; i++) {
      original.step();
      reloaded.step();
    }
    assert.deepEqual(state(reloaded), state(original), scene.name);
  }
});

test('every 2D reference scene steps identically after a snapshot, JSON and reload', () => {
  const SETTINGS_2D = ['dt', 'iterations', 'alpha', 'beta', 'gamma', 'postStabilize', 'stiffnessRescale', 'vbd', 'vbdStiffness', 'matchNearest'] as const;
  // The oracle scenes, and the smallest scale tests (the rest only differ in size)
  const all = [...scenes2D, ...benchScenes.filter((s) => /\((1k|1\.3k)\)$/.test(s.name))];
  assert.equal(all.length, scenes2D.length + 2);
  const kinds = new Set<string>();
  for (const scene of all) {
    const original = new Solver2D();
    scene.build!(original);
    const spec = specFromSolver2D(original, scene.name);
    assert.equal(spec.dimension, '2d');
    for (const c of spec.constraints) kinds.add(c.type);
    const reloaded = toReference2D(sceneSpecFromJSON(sceneSpecToJSON(spec)) as typeof spec);
    for (const k of SETTINGS_2D) (reloaded[k] as number | boolean) = original[k];
    assert.deepEqual(specFromSolver2D(reloaded, scene.name), spec, scene.name);
    for (let i = 0; i < 20; i++) {
      original.step();
      reloaded.step();
    }
    assert.equal(reloaded.forces.length, original.forces.length, scene.name);
    assert.deepEqual(reloaded.bodies.map((b) => [...b.position, ...b.velocity]), original.bodies.map((b) => [...b.position, ...b.velocity]), scene.name);
  }
  assert.deepEqual([...kinds].sort(), ['ignoreCollision', 'joint', 'motor', 'spring']);
});

test('the showcase scenes snapshot and reload to the same spec', () => {
  // The smaller showcase scenes: joints, springs, plastic and breakable joints, spheres, sails
  const small = gpuScenes3D.filter((s) => / \((600|1\.5k|1\.6k|2k)\)$|Heavy Pendulum|Plastic Beam/.test(s.name));
  assert.ok(small.length >= 4, `only ${small.length} showcase scenes selected`);
  for (const scene of small) {
    const solver = new Solver();
    scene.build(solver, scene.options);
    const spec = specFromSolver3D(solver, scene.name);
    const again = specFromSolver3D(toReference3D(sceneSpecFromJSON(sceneSpecToJSON(spec)) as typeof spec), scene.name);
    assert.deepEqual(again, spec, scene.name);
    assert.equal(sceneHash(again), sceneHash(spec), scene.name);
  }
});

test('shapes, marks and shared hulls survive the round trip', () => {
  const solver = new Solver();
  new Rigid(solver, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  sphere(solver, 0.5, 2, 0.4, [0, 0, 2], [1, 0, 0]);
  const shape = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1])!;
  assert.ok(shape);
  hull(solver, shape, 3, 0.6, [2, 0, 2], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  hull(solver, shape, 1, 0.6, [4, 0, 2]);
  sail(new Rigid(solver, [1, 1, 0.05], 1, 0.5, [0, 3, 2]));
  const spec = specFromSolver3D(solver, 'shapes', 7);
  assert.equal(spec.hulls.length, 1, 'a hull shared by two bodies is stored once');
  assert.deepEqual(spec.bodies.map((b) => b.shape), ['box', 'sphere', 'hull', 'hull', 'box']);
  const back = toReference3D(spec);
  assert.ok(isSphere(back.bodies[1]) && isSail(back.bodies[4]) && !isSail(back.bodies[0]));
  assert.equal(hullOf(back.bodies[2]), hullOf(back.bodies[3]));
  assert.deepEqual(hullOf(back.bodies[2]), shape);
  solver.bodies.forEach((b, i) => {
    assert.equal(back.bodies[i].mass, b.mass);
    assert.deepEqual(back.bodies[i].moment, b.moment);
    assert.equal(back.bodies[i].radius, b.radius);
  });
  assert.deepEqual(specFromSolver3D(back, 'shapes', 7), spec);
});

test('the hash follows the content, not the key order', () => {
  const solver = new Solver();
  sceneByName('Pyramid').build(solver);
  const spec = specFromSolver3D(solver, 'Pyramid');
  const hash = sceneHash(spec);
  assert.match(hash, /^[0-9a-f]{16}$/);
  assert.equal(sceneHash(Object.fromEntries(Object.entries(spec).reverse()) as typeof spec), hash);
  const moved = structuredClone(spec);
  moved.bodies[moved.bodies.length - 1].position[2] += 1e-9;
  assert.notEqual(sceneHash(moved), hash);
  assert.notEqual(sceneHash({ ...spec, gravity: (spec.gravity as number) + 1 }), hash);
});

test('validation rejects what this version cannot read', () => {
  const solver = new Solver();
  sceneByName('Pyramid').build(solver);
  const spec = specFromSolver3D(solver, 'Pyramid');
  assert.throws(() => validateSceneSpec({ ...spec, version: 2 }), /version/);
  assert.throws(() => validateSceneSpec({ ...spec, dimension: '4d' }), /dimension/);
  assert.throws(() => validateSceneSpec({ ...spec, gravity: Infinity }), /not finite/);
  assert.throws(() => validateSceneSpec({ ...spec, constraints: [{ type: 'ignoreCollision', a: 0, b: spec.bodies.length }] }), /body index/);
  assert.throws(() => validateSceneSpec({ ...spec, bodies: [{ ...spec.bodies[0], shape: 'hull', hull: 0 }] }), /hull index/);
});

test('comparison cases convert to specs that step as the cases do, with both hashes', () => {
  const hashes = new Set<string>();
  for (const name of CASES) {
    const scene = makeScene(name);
    if (scene.bodies.length > 1200) continue;
    const spec = validateSceneSpec(specFromScene(scene)) as ReturnType<typeof specFromScene>;
    assert.equal(spec.bodies.length, scene.bodies.length, name);
    assert.equal(spec.constraints.filter((c) => c.type === 'joint').length, scene.joints?.length ?? 0, name);
    hashes.add(specHash(scene));
    const a = referenceFromScene(scene, 1 / 60, 4), b = toReference3D(spec);
    b.dt = 1 / 60;
    b.iterations = 4;
    for (let i = 0; i < 5; i++) { a.step(); b.step(); }
    assert.deepEqual(state(b), state(a), name);
  }
  assert.ok(hashes.size >= 15, `only ${hashes.size} distinct spec hashes`);
  const scene = makeScene('rest-grid-100'), jittered = jitterScene(scene, 0.01, 3);
  assert.equal(specHash(scene), specHash(makeScene('rest-grid-100')));
  assert.notEqual(specHash(jittered), specHash(scene));
  assert.equal(legacyHash(scene), 'a978ed4e', 'the pinned qualification hash is unchanged');
});

test('spawns replay an emitter step for step', () => {
  // Two spheres every third step, eight in all, onto a ground with a box on it
  const emitter = {
    bodies: 8,
    spawn(step: number, solver: Solver) {
      if (step % 3 || step / 3 >= 4) return;
      for (let k = 0; k < 2; k++) sphere(solver, 0.3, 1, 0.4, [k - 0.5 + 0.01 * step, 0, 6], [0, 0, -2]);
    },
  };
  const build = () => {
    const s = new Solver();
    new Rigid(s, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
    new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 0.5]);
    return s;
  };
  const spec = sceneSpecFromJSON(sceneSpecToJSON(specFromSolver3D(build(), 'pour', null, emitter)));
  assert.ok(spec.dimension === '3d');
  assert.deepEqual(spec.spawns, [0, 3, 6, 9].map((step, i) => ({ step, first: 2 + 2 * i, count: 2 })));
  assert.equal(initialBodyCount(spec), 2);
  assert.notEqual(sceneHash(spec), sceneHash(specFromSolver3D(build(), 'pour')));
  const original = build(), replay = toReference3D(spec);
  for (const k of SETTINGS) replay[k] = original[k];
  assert.equal(replay.bodies.length, 2);
  for (let step = 0; step < 30; step++) {
    emitter.spawn(step, original);
    spawnInto3D(spec, step, replay);
    original.step();
    replay.step();
  }
  assert.equal(replay.bodies.length, 10);
  assert.ok(isSphere(replay.bodies[9]));
  assert.deepEqual(state(replay), state(original));
  const bad = (spawns: unknown) => () => validateSceneSpec({ ...spec, spawns });
  assert.throws(bad([{ step: 0, first: 2, count: 4 }, { step: 1, first: 7, count: 3 }]), /not contiguous/);
  assert.throws(bad([{ step: 4, first: 2, count: 4 }, { step: 1, first: 6, count: 4 }]), /spawns/);
  assert.throws(bad([{ step: 0, first: 2, count: 4 }]), /do not end/);
  assert.throws(() => validateSceneSpec({ ...spec, constraints: [{ type: 'ignoreCollision', a: 0, b: 5 }] }), /body index/);
});

test('an SDF scene round-trips with its fields and collision settings', () => {
  const torus = () => new AnalyticField({ kind: 'torus', majorRadius: 0.6, minorRadius: 0.2 });
  const build = (shared: Field = torus()) => {
    const solver = new Solver();
    solver.iterations = 15;
    solver.alpha = 0.95;
    const floor = new Rigid(solver, [12, 12, 1], 0, 0.5, [0, 0, -0.5]);
    const adapter = new SdfCollisionAdapter(solver, { cacheSize: 6 });
    adapter.attach(floor, new AnalyticField({ kind: 'box', halfExtents: [6, 6, 0.5] }));
    shared.seeds = [[0.6, 0, 0], [-0.6, 0, 0]];
    for (let i = 0; i < 2; i++) {
      const ring = new Rigid(solver, [1.6, 0.4, 1.6], 1, 0.5, [0.3 * i, 0, 1 + 1.2 * i]);
      ring.positionAng.set([Math.SQRT1_2, 0, 0, Math.SQRT1_2]);
      adapter.attach(ring, shared);
    }
    new Rigid(solver, [0.5, 0.5, 0.5], 1, 0.5, [2, 0, 1]);
    return { solver, adapter };
  };
  const original = build();
  assert.throws(() => specFromSolver3D(original.solver, 'rings'), /SDF adapter/);
  const spec = sceneSpecFromJSON(sceneSpecToJSON(specFromSolver3D(original.solver, 'rings', null, undefined, { adapter: original.adapter })));
  assert.ok(spec.dimension === '3d' && spec.sdf);
  assert.equal(spec.sdf.fields.length, 2, 'the torus shared by two bodies is stored once');
  assert.deepEqual(spec.sdf.params, { cacheSize: 6 });
  assert.deepEqual(spec.bodies.map((b) => b.field), [0, 1, 1, undefined]);
  assert.deepEqual(spec.sdf.fields[1].seeds?.length, 2);
  assert.throws(() => toReference3D(spec), /toSdfReference3D/);
  const reloaded = toSdfReference3D(spec);
  for (const k of SETTINGS) reloaded.solver[k] = original.solver[k];
  assert.deepEqual(specFromSolver3D(reloaded.solver, 'rings', null, undefined, { adapter: reloaded.adapter }), spec);
  let contacts = 0;
  for (let i = 0; i < 40; i++) {
    original.solver.step();
    reloaded.solver.step();
    contacts = Math.max(contacts, reloaded.adapter.stats.contacts);
  }
  assert.ok(contacts > 0, 'the scene made SDF contacts');
  assert.deepEqual(state(reloaded.solver), state(original.solver));
  assert.throws(() => validateSceneSpec({ ...spec, bodies: [{ ...spec.bodies[0], field: 2 }] }), /field index/);
  // A mesh field is named, never embedded
  const mesh = { bounds: { min: [-1, -1, -1], max: [1, 1, 1] }, convex: false, centerOfMass: [0, 0, 0], seeds: [], sample: () => ({ phi: 1, gradient: [0, 1, 0] }) } as unknown as Field;
  const m = build();
  m.adapter.attach(m.solver.bodies[3], mesh);
  assert.throws(() => specFromSolver3D(m.solver, 'm', null, undefined, { adapter: m.adapter }), /asset id/);
  const named = specFromSolver3D(m.solver, 'm', null, undefined, { adapter: m.adapter, meshes: new Map([[mesh, { asset: 'bunny', bake: { resolution: 32, normalize: false } }]]) });
  assert.deepEqual(named.sdf!.fields[2], { type: 'mesh', asset: 'bunny', bake: { resolution: 32, normalize: false } });
  assert.throws(() => toSdfReference3D(named), /no loader for mesh field bunny/);
  const loaded = toSdfReference3D(named, () => mesh);
  assert.ok(loaded.adapter.fieldOf(loaded.solver.bodies[0]) instanceof AnalyticField);
  assert.equal(loaded.adapter.fieldOf(loaded.solver.bodies[3]), mesh);
});
