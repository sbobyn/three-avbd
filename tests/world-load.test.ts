// World.load (STE-3346, 2026-12-04; src/scene/world3d.ts `loadWorld`), on the shared fake device (no GPU, no
// shader compilation): what it refuses, before any World is made; that a load failing part way destroys the
// World it made; that a spec and its JSON load the same handles; that the spec API is exported from the
// package root; and that World options the spec does not set (here `joints.initialPenalty`) pass through
// unchanged. A loaded World stepped against the same World written by hand is in
// tests-gpu/world-load.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { J_PEN_LIN, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import * as root from '../src/lib/index.ts';
import { World, type Joint } from '../src/lib/index.ts';
import type { BodySpec3D, ConstraintSpec3D, SceneSpec3D } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const box = (x: number, mass: number): BodySpec3D => ({
  shape: 'box', size: [1, 1, 1], position: [x, 0, 0.5], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0],
  mass, inertia: mass ? [mass / 6, mass / 6, mass / 6] : [0, 0, 0], friction: 0.5, radius: Math.sqrt(3) / 2,
});
const joint = (a: number, b: number, stiffnessAng: 0 | null): ConstraintSpec3D => ({
  type: 'joint', a, b, anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0], stiffnessLin: null, stiffnessAng, fracture: null, fractureLinear: false,
  torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null,
});
/** A fixed box, two boxes hanging off it, a ball joint and a fixed joint, and a spring. */
const chain = (): SceneSpec3D => ({
  version: 1, dimension: '3d', name: 'chain', seed: null, up: 'z', gravity: -9.81, hulls: [],
  bodies: [box(0, 0), box(1, 2), box(2, 2)],
  constraints: [joint(0, 1, 0), joint(1, 2, null), { type: 'spring', a: 0, b: 2, anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffness: 50, rest: 2 }],
});

/** Runs `body` with World.create and World.prototype.destroy counted. */
async function counting<T>(body: () => Promise<T>): Promise<{ result: T | Error; created: number; destroyed: number }> {
  const create = World.create, destroy = World.prototype.destroy;
  let created = 0, destroyed = 0;
  (World as Any).create = async (options: Any) => { created++; return create.call(World, options); };
  World.prototype.destroy = function (this: World) { destroyed++; return destroy.call(this); };
  try {
    return { result: await body().catch((e: Error) => e), created, destroyed };
  } finally {
    (World as Any).create = create;
    World.prototype.destroy = destroy;
  }
}

test('World.load refuses, before any World is made, a spec it cannot read or hold and an option the spec sets', async () => {
  const device = fakeDevice();
  const ignore = chain();
  ignore.constraints.push({ type: 'ignoreCollision', a: 1, b: 2 });
  const twoD = { version: 1, dimension: '2d', name: 'flat', seed: null, up: 'y', gravity: -9.81, bodies: [], constraints: [] };
  const cases: [string, () => Promise<unknown>, RegExp][] = [
    ['a later version', () => World.load({ ...chain(), version: 5 as 1 }, { device }), /^World\.load: scene spec: version 5 \(this build reads 1, 2, 3 and 4\)/],
    ['JSON that does not parse', () => World.load('{ "version": 1,', { device }), /^World\.load: /],
    ['a non-finite number', () => World.load({ ...chain(), gravity: NaN }, { device }), /^World\.load: scene spec: spec\.gravity is not finite/],
    ['a 2D spec', () => World.load(twoD as unknown as SceneSpec3D, { device }), /^World\.load: a 2D spec/],
    ['an entry the World cannot hold', () => World.load(ignore, { device }), /^World\.load: constraints\[3\] is ignoreCollision; the World uses collision groups/],
    ['maxBodies in the options', () => World.load(chain(), { device, maxBodies: 10 } as Any), /^World\.load: maxBodies comes from the spec, not the options/],
    ['gravity and maxParticles in the options', () => World.load(chain(), { device, gravity: [0, 0, -1], maxParticles: 4 } as Any), /^World\.load: maxParticles, gravity come from the spec/],
    ['a headroom that is not a count', () => World.load(chain(), { device, headroom: -1 }), /^World\.load: headroom is a count of body slots/],
  ];
  for (const [what, load, message] of cases) {
    const { result, created } = await counting(load);
    assert.ok(result instanceof Error, `${what}: refused`);
    assert.match(result.message, message, what);
    assert.equal(created, 0, `${what}: no World made`);
  }
});

test('World.load destroys the World it made when a load fails part way', async () => {
  const addJoint = World.prototype.addJoint;
  World.prototype.addJoint = function () { throw new Error('addJoint: refused for this test'); };
  try {
    const { result, created, destroyed } = await counting(() => World.load(chain(), { device: fakeDevice() }));
    assert.ok(result instanceof Error && /refused for this test/.test(result.message), String(result));
    assert.equal(created, 1);
    assert.equal(destroyed, 1);
  } finally {
    World.prototype.addJoint = addJoint;
  }
});

test('World.load takes a spec or its JSON and returns its handles in spec order; the spec API is exported from the root', async () => {
  const spec = chain();
  const a = await World.load(spec, { device: fakeDevice(), headroom: 2 });
  const b = await World.load(root.sceneSpecToJSON(spec), { device: fakeDevice() });
  try {
    for (const scene of [a, b]) {
      assert.equal(scene.bodies.length, 3);
      assert.equal(scene.joints.length, 3);
      assert.deepEqual(scene.bodies.map((body) => [...body.position]), spec.bodies.map((body) => body.position));
      assert.deepEqual(scene.world.gravity, [0, 0, -9.81]);
    }
    assert.equal(a.world.maxBodies, 5);
    assert.equal(b.world.maxBodies, 3);
    assert.equal(root.sceneHash(b.spec), root.sceneHash(spec));
  } finally {
    a.world.destroy();
    b.world.destroy();
  }
  for (const name of ['validateSceneSpec', 'sceneSpecToJSON', 'sceneSpecFromJSON', 'sceneHash', 'sceneSpecVersion']) assert.equal(typeof (root as Any)[name], 'function', name);
  assert.deepEqual([root.SCENE_SPEC_VERSION, root.SCENE_SPEC_VERSION_DEFORMABLES, root.SCENE_SPEC_VERSION_SKELETON, root.SCENE_SPEC_VERSION_WORLD], [1, 2, 3, 4]);
});

test('World.load passes World options through: a spec loaded with joints.initialPenalty places its ball and fixed joints with it', async () => {
  for (const initialPenalty of [undefined, 3e4]) {
    const device = fakeDevice() as Any;
    const words = new Map<number, number>();
    device.queue.writeBuffer = (buffer: Any, offset: number, data: Any, dataOffset = 0, size?: number) => {
      if (buffer.label !== 'joints 3d') return;
      const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
      const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
      const slice = bytes.slice(dataOffset * unit, size === undefined ? undefined : (dataOffset + size) * unit);
      new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength >> 2).forEach((v, i) => words.set(offset + 4 * i, v));
    };
    const scene = await World.load(chain(), { device, ...(initialPenalty ? { joints: { initialPenalty } } : {}) });
    try {
      scene.world.step();
      const placed = (slot: number) => [0, 1, 2].map((k) => words.get((slot * JOINT_FLOATS + J_PEN_LIN + k) * 4));
      const [ball, fixed, spring] = scene.joints as Joint[];
      for (const [what, j] of [['ball', ball], ['fixed', fixed]] as const) {
        assert.equal(j.initialPenalty, initialPenalty ?? 0, what);
        assert.deepEqual(placed(j.slot), Array(3).fill(initialPenalty ?? 0), `${what}: pull rows as placed`);
      }
      assert.equal(spring.initialPenalty, 0, 'a spring does not take it');
    } finally {
      scene.world.destroy();
    }
  }
});
