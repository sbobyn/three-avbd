// Scene spec version 2 (docs/SCENE_SPEC.md; D1-2 of docs/DEFORMABLES_DESIGN.md): particles,
// distance and attachment elements, materials and targets. Specs without them stay version 1
// with the bytes and hash they had before version 2 existed.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { avbdGpu3D, avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { specFromSolver3D, toReference3D } from '../src/scene/reference3d.ts';
import { sceneHash, sceneSpecFromJSON, sceneSpecToJSON, validateSceneSpec, type ElementSpec, type SceneSpec3D, type TwoEndedElementSpec } from '../src/scene/spec.ts';

const state = (s: Solver) => s.bodies.map((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);
/** FNV-1a over the JSON text, to pin its bytes (key order included), which sceneHash does not. */
const textHash = (s: string): string => {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0).toString(16).padStart(8, '0');
};

// Scene id, sceneHash, textHash of sceneSpecToJSON, at default options. Produced on `main` at
// f029fc3 (before version 2) from every scene tests/harness-scenes.test.ts builds (its `light`
// filter over src/harness/scenes.ts), with this file's textHash. Never regenerate these.
const V1_HASHES: [string, string, string][] = [
  ['playground/3d/empty', '4e9bf93d1332f4da', '58eca8b2'],
  ['playground/3d/ground', '7dd476cbe7798ad6', '03974a27'],
  ['playground/3d/dynamic-friction', '6ddc31a33e34b722', '25568fb4'],
  ['playground/3d/static-friction', 'a847f8159af862f2', '4da3a0e3'],
  ['playground/3d/pyramid', '46f4eecffb2dbe2c', '106c7dc8'],
  ['playground/3d/rope', '112e0c03164d18cc', '90c0a024'],
  ['playground/3d/heavy-rope', '8ad0b74831ea77b6', 'd9f6facf'],
  ['playground/3d/spring', '75c19b3dd49bb66d', '6cd2c630'],
  ['playground/3d/spring-ratio', '720e38a3a3eba9ec', '22fae7a1'],
  ['playground/3d/stack', '668dab6b84b4a68d', '84bcb085'],
  ['playground/3d/stack-ratio', '9e1b1db7862c911d', '4920eab5'],
  ['playground/3d/soft-body', '388e8d572e8dac16', '66aa9160'],
  ['playground/3d/bridge', 'e511bd1cd74aee19', '9a8f269a'],
  ['playground/3d/breakable', '848cb58ed23917f9', '955aec99'],
  ['playground/3d/plastic-beam', 'c0adac5e7a3995a1', 'da24ea52'],
  ['playground/2d/empty', '76fd82ac26da5660', '2095a452'],
  ['playground/2d/ground', 'e85ebe5eb71baf8d', 'fac62eb1'],
  ['playground/2d/dynamic-friction', 'c65c7b8220ca1479', '377a8673'],
  ['playground/2d/static-friction', '165f81758e9a95eb', '63db6d2b'],
  ['playground/2d/pyramid', 'a38a389b2e495562', 'd486c1f2'],
  ['playground/2d/cards', 'e8cd95df33c54093', '42d014cc'],
  ['playground/2d/rope', '209f922267bcccb4', '031b2944'],
  ['playground/2d/heavy-rope', '1b6763586a74e1f2', '669459d4'],
  ['playground/2d/hanging-rope', '904dbe10bf00c574', 'a85e306e'],
  ['playground/2d/spring', '63110093b8206bb8', '711357e7'],
  ['playground/2d/spring-ratio', '558c3afe8f5113bc', 'db5c8596'],
  ['playground/2d/stack', '5a5508061b5b5052', '3dd4fa8c'],
  ['playground/2d/stack-ratio', 'f8456cf0df0ea42a', '12d79008'],
  ['playground/2d/rod', 'a64f5b22b9a612b6', 'd9790ffa'],
  ['playground/2d/soft-body', '41a4b6c56f471f8d', '646fec9a'],
  ['playground/2d/joint-grid', '81b8f8c7d43fa9f6', '9721a3ad'],
  ['playground/2d/net', 'c80a4901d270d677', '42ea59ff'],
  ['playground/2d/motor', '04a902f8b00d70e1', '6106dd56'],
  ['playground/2d/fracture', '106c9c11f13863b0', '1698a18a'],
  ['bench/wall-smash-2k', '821d2ff1c6ae7b87', 'be71c4f1'],
  ['bench/chain-mail-1.6k', '6f91916b1f2eaa79', 'd07a54fd'],
  ['comparison/impact-train', '8f78dbabb16a9fa2', 'adbc266f'],
  ['comparison/free-fall', 'bfac0da574d26fa2', '86291037'],
  ['comparison/slide', '79ef02143fcfea75', 'd58de54b'],
  ['comparison/spin', 'ff5ecdf3966af7e3', '141e4e69'],
  ['comparison/rest-grid-100', 'cdf3ae424994dfdb', '0e291ec4'],
  ['comparison/stack-50', 'bd5eaeb7dac774a1', '99806417'],
  ['comparison/stack-heavy', '755bb8ba5acc88f5', '4e9a4a27'],
  ['comparison/chain-20', 'a74bfca25b5ee6c1', '0314e654'],
  ['comparison/chain-heavy', 'dc2ab07ffa3bc86e', 'f4c72b5b'],
  ['comparison/sphere-pile-100', '8884cfc2a9a19000', 'abd0a7cb'],
  ['comparison/sphere-pile-hcp-100', 'e019808d1d1eed70', 'a46e4d34'],
  ['comparison/impact-graze', 'bdec4e5603d6e5fe', 'b251413e'],
  ['comparison/impact-rotate', 'bcdb96e015ac3a14', 'fc1790bc'],
  ['comparison/impact-1', '1e0f5948642af62b', 'c2aee04e'],
  ['comparison/impact-100', '9ea8cd01e67b43bb', '21d31d5a'],
  ['comparison/impact-1000', 'dea05152075257f0', 'c2f34d42'],
  ['comparison/drop-box', 'dda6aba9c556449d', '1d55cf92'],
  ['comparison/rest-stack', '73b64ba388a28076', 'f5d9916c'],
  ['comparison/pile-100', '2185d091dcd21c24', 'c77212c0'],
  ['comparison/pile-1k-settled', '08b5961d74686ba1', 'd65253d7'],
  ['comparison/pile-10k-settled', '28aa3a6f2c7fb569', 'dc6ef0af'],
];

test('every registered scene still writes version 1 with the bytes and hash it had before version 2', () => {
  assert.equal(V1_HASHES.length, 57);
  for (const [id, hash, text] of V1_HASHES) {
    const spec = sceneDef(id).spec();
    const json = sceneSpecToJSON(spec);
    assert.equal(spec.version, 1, id);
    assert.equal(sceneHash(spec), hash, id);
    assert.equal(textHash(json), text, id);
  }
});

const Q_Z90: [number, number, number, number] = [0, 0, Math.SQRT1_2, Math.SQRT1_2];

/**
 * Written as data: a pinned particle with a chain of six below (unit rest lengths, alternately
 * ramped to 1e3 and hard), a particle pinned to a turned target by a hard attachment, and a
 * particle on a ramped distance element from a world point with the rest length left to the start.
 */
const chainSpec = (): SceneSpec3D => ({
  version: 2, dimension: '3d', name: 'particle chain', seed: null, up: 'z', gravity: -10, hulls: [], bodies: [], constraints: [],
  particles: [
    { position: [0, 0, 10], velocity: [0, 0, 0], mass: 0, radius: 0.1, friction: 0.5 },
    ...[1, 2, 3, 4, 5, 6].map((i) => ({ position: [0, 0, 10 - i] as [number, number, number], velocity: [0.1 * i, 0, 0] as [number, number, number], mass: 1, radius: 0.1, friction: 0.5 })),
    { position: [3, 1, 9], velocity: [0, 0, 0], mass: 1, radius: 0.2, friction: 0.4 },
    { position: [5, 0, 8], velocity: [0, 1, 0], mass: 0.5, radius: 0.1, friction: 0.5 },
  ],
  elements: [
    ...[0, 1, 2, 3, 4, 5].map((i): ElementSpec => ({ type: 'distance', blocks: [{ particle: i }, { particle: i + 1 }], stiffness: i % 2 ? null : 1e3, rest: 1 })),
    { type: 'attachment', blocks: [null, { particle: 7 }], target: 0, anchors: [[1, 0, 0], [0, 0, 0]], stiffness: null },
    { type: 'distance', blocks: [null, { particle: 8 }], anchors: [[5, 0, 10], [0, 0, 0]], stiffness: 500 },
  ],
  materials: [{ name: 'cloth', params: { stretch: 1e4, bend: 0.5 } }],
  targets: [{ name: 'hand', position: [3, 0, 10], rotation: Q_Z90 }],
});

/** chainSpec built with the reference classes directly. */
function chainDirect(): Solver {
  const s = new Solver();
  s.gravity = -10;
  const p = [new Particle(s, 0, 0.1, [0, 0, 10])];
  for (let i = 1; i <= 6; i++) p.push(new Particle(s, 1, 0.1, [0, 0, 10 - i], [0.1 * i, 0, 0]));
  const held = new Particle(s, 1, 0.2, [3, 1, 9], [0, 0, 0], 0.4);
  const swing = new Particle(s, 0.5, 0.1, [5, 0, 8], [0, 1, 0]);
  for (let i = 0; i < 6; i++) new DistanceConstraint(s, p[i], p[i + 1], [0, 0, 0], [0, 0, 0], i % 2 ? Infinity : 1e3, 1);
  new Joint(s, null, held, transform(vec3(), [3, 0, 10], Q_Z90, [1, 0, 0]), [0, 0, 0], Infinity, 0);
  new DistanceConstraint(s, null, swing, [5, 0, 10], [0, 0, 0], 500);
  return s;
}

test('a version 2 spec survives JSON: equal, valid and with the same hash', () => {
  const spec = chainSpec();
  validateSceneSpec(spec);
  const json = sceneSpecToJSON(spec);
  const back = sceneSpecFromJSON(json);
  assert.deepEqual(back, spec);
  assert.equal(back.version, 2);
  assert.equal(sceneHash(back), sceneHash(spec));
  assert.equal(sceneSpecToJSON(back), json);
  const moved = structuredClone(spec);
  moved.particles![3].position[0] += 1e-9;
  assert.notEqual(sceneHash(moved), sceneHash(spec));
});

test('toReference3D builds a version 2 spec as the reference classes do, step for step', () => {
  const direct = chainDirect();
  const loaded = toReference3D(sceneSpecFromJSON(sceneSpecToJSON(chainSpec())) as SceneSpec3D);
  assert.equal(loaded.bodies.length, 9);
  assert.ok(loaded.bodies.every((b) => b.particle));
  const target = (loaded.forces[6] as Joint).rA;
  assert.ok(Math.hypot(target[0] - 3, target[1] - 1, target[2] - 10) < 1e-12, 'the attachment point is the target pose applied to its anchor');
  assert.equal((loaded.forces[7] as DistanceConstraint).rest, 2, 'an omitted rest length is the distance at the start');
  for (let i = 0; i < 120; i++) {
    direct.step();
    loaded.step();
  }
  assert.deepEqual(state(loaded), state(direct));
});

/**
 * Rigid and particle together, built in the loader's order: a static beam and a box joined by a
 * rigid joint, then particles; the box hangs off-centre from a particle chain (a rope: distance
 * elements), and a particle is pinned under the beam by an attachment (a joint, anchor 0 on the particle).
 */
function mixedDirect(): Solver {
  const s = new Solver();
  const beam = new Rigid(s, [4, 1, 0.2], 0, 0.5, [2, 0, 10]);
  const box = new Rigid(s, [1, 1, 1], 2, 0.5, [-0.5, 0, 6.5]);
  const lid = new Rigid(s, [1, 1, 0.2], 1, 0.5, [-0.5, 0, 5.9]);
  new Joint(s, box, lid, [0, 0, -0.5], [0, 0, 0.1]);
  const top = new Particle(s, 0, 0.1, [0, 0, 10]);
  const p1 = new Particle(s, 0.5, 0.1, [0, 0, 9]);
  const p2 = new Particle(s, 0.5, 0.1, [0, 0, 8]);
  const pinned = new Particle(s, 0.3, 0.1, [3, 0.2, 9.9]);
  new DistanceConstraint(s, top, p1, [0, 0, 0], [0, 0, 0], 1000, 1);
  new DistanceConstraint(s, p1, p2, [0, 0, 0], [0, 0, 0], null, 1);
  new DistanceConstraint(s, p2, box, [0, 0, 0], [0.5, 0, 0.5], 1000, 1);
  new Joint(s, beam, pinned, [1, 0, -0.1], [0, 0, 0], 1e5, 0);
  return s;
}

test('a solver with particles snapshots to a version 2 spec that reloads and steps identically', () => {
  const direct = mixedDirect();
  const spec = specFromSolver3D(direct, 'mixed');
  assert.equal(spec.version, 2);
  assert.equal(spec.bodies.length, 3);
  assert.equal(spec.particles?.length, 4);
  assert.deepEqual(spec.constraints.map((c) => c.type), ['joint']);
  assert.deepEqual(spec.elements?.map((e) => e.type), ['distance', 'distance', 'distance', 'attachment']);
  assert.deepEqual(spec.elements?.[2], { type: 'distance', blocks: [{ particle: 2 }, { body: 1 }], anchors: [[0, 0, 0], [0.5, 0, 0.5]], stiffness: 1000, rest: 1 });
  assert.deepEqual(spec.elements?.[3], { type: 'attachment', blocks: [{ body: 0 }, { particle: 3 }], anchors: [[1, 0, -0.1], [0, 0, 0]], stiffness: 1e5 });
  const loaded = toReference3D(sceneSpecFromJSON(sceneSpecToJSON(spec)) as SceneSpec3D);
  assert.deepEqual(specFromSolver3D(loaded, 'mixed'), spec);
  for (let i = 0; i < 120; i++) {
    direct.step();
    loaded.step();
  }
  assert.deepEqual(state(loaded), state(direct));
});

test('a snapshot refuses what the spec would load differently', () => {
  const particleFirst = new Solver();
  new Particle(particleFirst, 1, 0.1, [0, 0, 1]);
  new Rigid(particleFirst, [1, 1, 1], 1, 0.5, [0, 0, 3]);
  assert.throws(() => specFromSolver3D(particleFirst, 'x'), /body created after a particle/);
  const elementFirst = new Solver();
  const [a, b] = [new Rigid(elementFirst, [1, 1, 1], 1, 0.5, [0, 0, 3]), new Rigid(elementFirst, [1, 1, 1], 1, 0.5, [0, 0, 5])];
  new DistanceConstraint(elementFirst, a, b, [0, 0, 0], [0, 0, 0], null);
  new Joint(elementFirst, a, b, [0, 0, 1], [0, 0, -1]);
  assert.throws(() => specFromSolver3D(elementFirst, 'x'), /constraint created after an element/);
  const offset = new Solver();
  const box = new Rigid(offset, [1, 1, 1], 1, 0.5, [0, 0, 3]);
  const p = new Particle(offset, 1, 0.1, [0, 0, 1]);
  new Joint(offset, box, p, [0, 0, -0.5], [0, 0, 1.5]);
  assert.throws(() => specFromSolver3D(offset, 'x'), /fixed world offset.*distance element/);
  const distanceOffset = new Solver();
  new DistanceConstraint(distanceOffset, null, new Particle(distanceOffset, 1, 0.1, [0, 0, 1]), [0, 0, 3], [0, 0, 0.5]);
  assert.throws(() => specFromSolver3D(distanceOffset, 'x'), /distance anchor off a particle/);
  const spring = new Solver();
  new Spring(spring, new Rigid(spring, [1, 1, 1], 1, 0.5, [0, 0, 3]), new Particle(spring, 1, 0.1, [0, 0, 1]), [0, 0, 0], [0, 0, 0], 100);
  assert.throws(() => specFromSolver3D(spring, 'x'), /Spring on a particle/);
});

test('validation rejects what version 2 cannot read', () => {
  const spec = chainSpec();
  const bad = (change: (s: SceneSpec3D) => void): (() => void) => () => {
    const s = structuredClone(spec);
    change(s);
    validateSceneSpec(s);
  };
  const element = (s: SceneSpec3D, i = 0) => s.elements![i] as unknown as Record<string, unknown>;
  assert.throws(bad((s) => { (s.elements as TwoEndedElementSpec[])[0].blocks[1] = { particle: 9 }; }), /elements\[0\]\.blocks\[1\] is not a body or particle index/);
  assert.throws(bad((s) => { (s.elements as TwoEndedElementSpec[])[0].blocks[0] = { body: 0 }; }), /blocks\[0\] is not a body or particle index/);
  assert.throws(bad((s) => { element(s).blocks = [{ particle: 0 }]; }), /needs 2 blocks/);
  assert.throws(bad((s) => { element(s).blocks = [{ particle: 0 }, { particle: 1 }, { particle: 2 }]; }), /needs 2 blocks/);
  assert.throws(bad((s) => { element(s).type = 'spring'; }), /elements\[0\]\.type spring is not an element type/);
  for (const later of ['triangle', 'strainLimit', 'tet', 'rod', 'muscle']) {
    assert.throws(bad((s) => { element(s).type = later; }), new RegExp(`type ${later} is not supported yet`));
  }
  // (Bending and aero elements are version 4's since STE-3733's last slice: a version 2 spec cannot hold one)
  for (const v4 of ['bending', 'aero']) assert.throws(bad((s) => { element(s).type = v4; }), new RegExp(`elements\\[0\\]\\.type \\(${v4}\\) need version 4`));
  assert.throws(bad((s) => { s.particles![2].mass = -1; }), /particles\[2\]\.mass must be at least 0/);
  assert.throws(bad((s) => { s.particles![2].radius = -0.1; }), /radius must be at least 0/);
  assert.throws(bad((s) => { s.version = 1 as 2; }), /particles, elements, materials, targets need version 2/);
  assert.throws(bad((s) => { s.version = 1 as 2; delete s.elements; delete s.materials; delete s.targets; }), /particles need version 2/);
  assert.throws(bad((s) => { delete s.particles; delete s.elements; delete s.materials; delete s.targets; }), /version 2 is for a 3D spec with particles/);
  assert.throws(bad((s) => { s.version = 3 as 2; }), /version 3/);
  assert.throws(bad((s) => { s.materials = []; }), /materials must be a non-empty array/);
  assert.throws(bad((s) => { element(s, 6).target = 1; }), /elements\[6\]\.target is not a target index/);
  assert.throws(bad((s) => { (s.elements as TwoEndedElementSpec[])[6].blocks[0] = { particle: 0 }; }), /has a target, so blocks\[0\] must be null/);
  assert.throws(bad((s) => { (s.elements as TwoEndedElementSpec[])[0].anchors = [[0, 0, 0.5], [0, 0, 0]]; }), /anchors\[0\] must be 0 on a particle/);
  assert.throws(bad((s) => { (s.elements as TwoEndedElementSpec[])[0].blocks = [{ particle: 1 }, { particle: 1 }]; }), /joins a block to itself/);
  assert.throws(bad((s) => { (s.elements as TwoEndedElementSpec[])[0].stiffness = -5; }), /stiffness must be null \(hard\) or at least 0/);
  assert.throws(bad((s) => { element(s).rest = Infinity; }), /not finite/);
  assert.throws(bad((s) => { s.bodies = [mixedSpec().bodies[1]]; s.spawns = [{ step: 3, first: 0, count: 1 }]; }), /spawns in a scene with particles/);
  assert.throws(bad((s) => { s.sdf = { fields: [], params: {} }; }), /particles in an SDF scene/);
  const mixed = mixedSpec();
  validateSceneSpec(mixed);
  assert.throws(() => validateSceneSpec({ ...mixed, elements: [{ type: 'attachment', blocks: [{ body: 0 }, { body: 1 }], stiffness: null }] }), /attachment between rigid bodies or to the world; that is a joint constraint/);
  assert.throws(() => validateSceneSpec({ ...mixed, elements: [{ type: 'attachment', blocks: [null, { body: 1 }], stiffness: null }] }), /joint constraint/);
  validateSceneSpec({ ...mixed, elements: [{ type: 'distance', blocks: [{ body: 0 }, { body: 1 }], stiffness: null }] });
  const flat = specFromSolver3D(new Solver(), 'empty');
  assert.throws(() => validateSceneSpec({ ...flat, version: 2 }), /version 2 is for a 3D spec/);
});

function mixedSpec(): SceneSpec3D {
  return specFromSolver3D(mixedDirect(), 'mixed');
}

test('the GPU backend refuses a version 2 spec\'s materials, Rapier all of it; the CPU reference runs it', async () => {
  const settings = { dt: 1 / 60, iterations: 10 };
  // Particles and distance and attachment elements run on the GPU since D1-4 (tests-gpu/distance.gpu.test.ts):
  // and targets since D1-6 (tests-gpu/targets.gpu.test.ts): without materials the spec gets as far as asking for a device
  await assert.rejects(avbdGpu3D.create(chainSpec(), settings), /avbd-gpu-3d: materials are not supported through the scene spec yet/);
  await assert.rejects(avbdGpu3D.create({ ...chainSpec(), materials: undefined }, settings), /avbd-gpu-3d: needs a GPU device from the host/);
  const { materials: _m, targets: _t, ...noTargets } = chainSpec();
  noTargets.elements = (noTargets.elements as TwoEndedElementSpec[]).filter((e) => e.target === undefined);
  await assert.rejects(avbdGpu3D.create(noTargets, settings), /avbd-gpu-3d: needs a GPU device from the host/);
  await assert.rejects(avbdGpu3D.create(mixedSpec(), settings), /avbd-gpu-3d: needs a GPU device from the host/);
  await assert.rejects(rapier3D.create(chainSpec(), settings), /rapier-3d: cannot represent particles, elements, materials or targets/);
  const ref = await avbdReference3D.create(mixedSpec(), settings);
  ref.step();
  assert.equal(ref.bodyCount, 7);
  assert.equal((await ref.snapshot()).length, 7 * 13);
  ref.dispose();
});
