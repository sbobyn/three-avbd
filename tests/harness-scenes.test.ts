import assert from 'node:assert/strict';
import { test } from 'node:test';
import { allScenes2D } from '../src/avbd2d/sim.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { CASES } from '../src/comparison/scenes.ts';
import { sceneDef, sceneDefs, unsupportedScenes } from '../src/harness/scenes.ts';
import { initialBodyCount, sceneHash, validateSceneSpec } from '../src/scene/spec.ts';

test('the scene list covers every registry once, with unique stable ids', () => {
  assert.equal(new Set(sceneDefs.map((d) => d.id)).size, sceneDefs.length);
  for (const d of sceneDefs) assert.match(d.id, /^(playground\/[23]d|bench|comparison)\/[a-z0-9.-]+$/, d.id);
  assert.equal(sceneDefs.length + unsupportedScenes.length, allScenes3D.length + allScenes2D.length + BENCH_CASES.length + CASES.length);
  assert.deepEqual(unsupportedScenes.map((s) => s.name), allScenes2D.filter((s) => !s.build).map((s) => s.name));
  assert.equal(sceneDef('comparison/pile-100').name, 'pile-100');
  assert.equal(sceneDef('playground/3d/pyramid').dimension, '3d');
  assert.throws(() => sceneDef('comparison/typo'), /unknown scene/);
});

test('scenes build valid specs with the declared dimension, the same every time', () => {
  // Every scene the CPU solvers run, and the small bench and comparison cases; the largest
  // scenes (up to 506k bodies) are left to the harness.
  const light = sceneDefs.filter((d) => !d.gpuOnly && !/\d+k$/.test(d.id) || /^bench\/(wall-smash|chain-mail)/.test(d.id));
  assert.ok(light.length >= 50, `only ${light.length} scenes selected`);
  assert.ok(light.some((d) => d.source === 'bench') && light.some((d) => d.source === 'comparison') && light.some((d) => d.dimension === '2d'));
  for (const d of light) {
    const spec = validateSceneSpec(d.spec());
    assert.equal(spec.dimension, d.dimension, d.id);
    assert.equal(spec.name, d.name, d.id);
    assert.equal(sceneHash(d.spec()), sceneHash(spec), d.id);
  }
});

test('options change a scene and its hash', () => {
  const rope = sceneDef('playground/3d/rope');
  assert.ok(rope.options);
  assert.notEqual(sceneHash(rope.spec({ links: 5 })), sceneHash(rope.spec()));
  assert.equal(sceneHash(rope.spec(rope.options)), sceneHash(rope.spec()));
});

test('a scene that emits bodies records them as spawns', () => {
  const emitting = allScenes3D.filter((s) => s.emitter);
  assert.ok(emitting.length >= 1);
  for (const s of emitting) {
    const bodies = 600, def = sceneDef(`playground/3d/${s.name.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-|-$/g, '')}`);
    const spec = validateSceneSpec(def.spec({ bodies }));
    assert.ok(spec.dimension === '3d' && spec.spawns?.length, s.name);
    assert.equal(spec.bodies.length - initialBodyCount(spec), s.emitter!({ ...s.options, bodies }).bodies, s.name);
  }
});
