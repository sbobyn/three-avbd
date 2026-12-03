// The 3D playground loads its scenes from scene specs (src/avbd3d/sim.ts sceneData3D): a scene
// loaded so steps and is drawn exactly as the scene its builder made, which is how the
// playground built it before (docs/BACKEND_CONTRACT.md, 2026-12-03).
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { looksFromSolver } from '../src/avbd3d/looks.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D, createSim3D, loadReference3D, RefSim3D, sceneByName3D, sceneData3D, type Sim3D } from '../src/avbd3d/sim.ts';
import { gpuParams3D } from '../src/avbd3d/gpu/solver.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import { sceneHash } from '../src/scene/spec.ts';

const state = (solver: Solver) => solver.bodies.flatMap((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);

/** What the playground draws of a sim, besides poses. */
function drawn(sim: Sim3D) {
  const bodies = Array.from({ length: sim.bodyCount }, (_, i) => [sim.visual(i) ?? null, sim.isDynamic(i), sim.isLevel(i), sim.isSphere(i), Array.from(sim.size(i))]);
  const springs = sim.springs().map((s) => ({ ...s, rA: Array.from(s.rA), rB: Array.from(s.rB) }));
  return { bodies, springs, cloths: sim.cloths(), ropes: sim.ropes(), labels: sim.labels() };
}

/** The CPU scenes, and some at other options (as their panels set them). */
const CASES: [string, Record<string, number>?][] = [
  ...allScenes3D.filter((s) => !s.gpuOnly).map((s): [string] => [s.name]),
  ['Rope', { links: 5, length: 8, weight: 30 }],
  ['Plastic Beam', { weight: 8 }],
  ['Plastic Beam', { weight: 0, bend: 21 }],
];

test('every CPU playground scene loaded from its spec steps bit for bit as its builder\'s, and is drawn the same', () => {
  // The app's solver settings, as it copies them into the solver before every step
  const params = { ...gpuParams3D(), iterations: 10 };
  let compared = 0;
  for (const [name, options] of CASES) {
    const all = { ...sceneByName3D(name).options, ...options };
    const sim = createSim3D(name, params, all);
    const old = new Solver();
    sceneByName3D(name).build(old, all);
    Object.assign(old, params);
    const before = new RefSim3D(old);
    assert.deepEqual(drawn(sim), drawn(before), name);
    for (let step = 0; step < 150; step++) {
      sim.step();
      old.step();
      if (step === 75) {
        // Cutting what the scene offers cuts the same joints
        sim.cut();
        before.cut();
      }
    }
    assert.deepEqual(state(sim.solver), state(old), `${name} ${JSON.stringify(options ?? {})}`);
    assert.deepEqual(sim.stats(), before.stats(), name);
    compared++;
  }
  assert.ok(compared >= 17, `${compared} scenes`);
});

test('a reference sim loaded from a spec with spawns adds them as the scene\'s emitter did', () => {
  const scene = sceneByName3D('Starry Night (20k)'), options = { ...scene.options, bodies: 300 };
  const data = sceneData3D(scene.name, options);
  assert.ok(data.spec.spawns && data.spec.spawns.length > 40);
  const sim = new RefSim3D(loadReference3D(data), data.spec);
  const old = new Solver(), emitter = scene.emitter!(options);
  scene.build(old, options);
  for (let step = 0; step < 300; step++) {
    emitter.spawn(step, old);
    sim.step();
    old.step();
  }
  assert.ok(old.bodies.length > 50, `${old.bodies.length} bodies`);
  assert.deepEqual(state(sim.solver), state(old));
});

// Approved 2026-12-03: the looks are taken from the same build as the spec, not a second one
test('a scene\'s spec and looks come from one build and match what separate builds give', () => {
  for (const [name, options] of [['Rope', { links: 7 }], ['Flag in the Wind (1.5k)', undefined], ['Plastic Beam', undefined], ['Starry Night (20k)', { bodies: 300 }]] as const) {
    const scene = sceneByName3D(name), all = { ...scene.options, ...options };
    let builds = 0;
    const counted = { ...scene, build: (s: Solver, o?: Record<string, number>) => (builds++, scene.build(s, o)) };
    const index = allScenes3D.indexOf(scene);
    allScenes3D[index] = counted;
    try {
      const data = sceneData3D(name, options);
      assert.equal(builds, 1, name);
      const solver = new Solver();
      scene.build(solver, all);
      assert.equal(sceneHash(data.spec), sceneHash(specFromSolver3D(solver, name, null, scene.emitter?.(all))), name);
      assert.deepEqual(data.looks, looksFromSolver(solver), name);
      const def = sceneDef(`playground/3d/${name.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-|-$/g, '')}`);
      builds = 0;
      const harness = def.withLooks!(options);
      assert.equal(builds, 1, `${name}: the harness list builds once too`);
      assert.equal(sceneHash(harness.spec), sceneHash(data.spec), name);
    } finally {
      allScenes3D[index] = scene;
    }
  }
});
