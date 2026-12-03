import assert from 'node:assert/strict';
import { test } from 'node:test';
import { allScenes2D } from '../src/avbd2d/sim.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { applyLooks, looksFromSolver } from '../src/avbd3d/looks.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { specFromSolver3D, toReference3D } from '../src/scene/reference3d.ts';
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

// What lets the playground load a scene from data instead of running its builder: a solver
// rebuilt from the spec and given the saved looks is tagged exactly as the builder tagged it.
test('playground scenes rebuilt from spec and looks are drawn the same', () => {
  // Up to 2k bodies (the name says how many thousand, when it is that many)
  const thousands = (name: string) => Number(/\(([\d.]+)k\)$/.exec(name)?.[1] ?? 0);
  const light = sceneDefs.filter((d) => d.source === 'playground' && d.dimension === '3d' && thousands(d.name) <= 2 && d.name !== 'Custom');
  assert.ok(light.length >= 20, `only ${light.length} scenes selected`);
  const seen = { visuals: 0, cloths: 0, ropes: 0, labels: 0, cuts: 0 };
  for (const d of light) {
    const data = d.withLooks!(), spec = data.spec, looks = JSON.parse(JSON.stringify(data.looks));
    if (spec.dimension !== '3d') throw new Error(d.id);
    assert.equal(looks.visuals.length, initialBodyCount(spec), d.id);
    const solver = toReference3D(spec);
    applyLooks(looks, solver);
    assert.deepEqual(JSON.parse(JSON.stringify(looksFromSolver(solver))), looks, d.id);
    assert.deepEqual(specFromSolver3D(solver, d.name).bodies, spec.bodies.slice(0, initialBodyCount(spec)), d.id);
    seen.visuals += looks.visuals.filter(Boolean).length;
    for (const k of ['cloths', 'ropes', 'labels', 'cuts'] as const) seen[k] += looks[k].length;
  }
  for (const [k, n] of Object.entries(seen)) assert.ok(n > 0, `no scene exercised ${k}`);
});
