// Hull bodies through the World scene loader (STE-3664, 2026-12-04; src/scene/world3d.ts), on the
// recording fake device of tests/world-hinge.test.ts (no GPU, no shader compilation): a reference scene
// with hulls written out as a spec (through JSON) and loaded into a World holds each body where the
// reference does, as the hull a World makes from the same points placed by hand (`addHull({ points,
// position, rotation })`). A loaded hull scene against a hand-built one for a step is in
// tests-gpu/scene-world-hulls.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/world.ts';
import { validateSceneSpec, type SceneSpec3D } from '../src/scene/spec.ts';
import { loadSceneIntoWorld, worldUnsupported } from '../src/scene/world3d.ts';
import { HULL_BODIES, HULL_POINTS, hullSceneSpec } from './hull-scene.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** A device that records nothing and does nothing, with `storage` storage buffers per stage (9: native hulls). */
function fakeDevice(storage = 9): GPUDevice {
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) }),
    createBindGroupLayout: (d: Any) => ({ label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => ({ code: d.code }),
    createComputePipeline: (d: Any) => ({ label: d.label, entryPoint: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return device as GPUDevice;
}

test('the World loader takes hulls: a spec with hulls (through JSON) loads each body where the reference has it, as addHull from the points', async () => {
  const { spec, shapes } = hullSceneSpec();
  assert.deepEqual(spec.bodies.map((b) => b.shape), ['box', 'hull', 'hull', 'hull', 'box']);
  assert.equal(spec.hulls.length, 2, 'each shape stored once');
  const doc = validateSceneSpec(JSON.parse(JSON.stringify(spec))) as SceneSpec3D;
  assert.equal(worldUnsupported(doc), null);

  const loaded = await World.create({ device: fakeDevice(), maxBodies: 8, requireHulls: true });
  const scene = loadSceneIntoWorld(loaded, doc);
  const byHand = await World.create({ device: fakeDevice(), maxBodies: 8, requireHulls: true });
  const handBodies = HULL_BODIES.map((b, i) => {
    const s = doc.bodies[i];
    const options = { position: b.position, rotation: b.rotation, friction: 0.5, ...(b.mass ? { massProperties: { mass: s.mass, moments: s.inertia } } : { fixed: true }) };
    return b.shape < 0 ? byHand.addBox({ ...options, position: s.position, rotation: s.rotation, size: s.size })! : byHand.addHull({ ...options, points: HULL_POINTS[b.shape] })!;
  });
  assert.equal(loaded.capabilities.hullCollisions, 'native');
  let pose = 0;
  scene.bodies.forEach((body, i) => {
    const s = doc.bodies[i];
    const hand = handBodies[i];
    // Where the spec (the reference) says, and where addHull puts the same points placed by hand
    for (let k = 0; k < 3; k++) pose = Math.max(pose, Math.abs(body.position[k] - s.position[k]), Math.abs(body.position[k] - hand.position[k]));
    for (let k = 0; k < 4; k++) pose = Math.max(pose, Math.abs(body.rotation[k] - s.rotation[k]), Math.abs(Math.abs(body.rotation[k]) - Math.abs(hand.rotation[k])));
    assert.equal(body.shape, hand.shape, `bodies[${i}] shape`);
    assert.equal(body.massProperties?.mass ?? 0, s.mass, `bodies[${i}] mass`);
  });
  console.log(`hull scene: loaded poses within ${pose.toExponential(2)} of the spec's and of addHull's from the points`);
  assert.ok(pose < 1e-6, `pose ${pose}`);
  // The shapes the World holds are the spec's, in their principal frames
  for (const [i, b] of doc.bodies.entries()) {
    if (b.shape !== 'hull') continue;
    const held = scene.bodies[i].hull!;
    const want = shapes[b.hull!];
    assert.deepEqual(Array.from(held.vertices), Array.from(Float32Array.from(want.vertices)), `bodies[${i}] vertices`);
    assert.deepEqual([...held.center, ...held.rotation], [0, 0, 0, 0, 0, 0, 1]);
  }
  assert.equal(scene.joints.length, 1);
  loaded.destroy();
  byHand.destroy();
});
