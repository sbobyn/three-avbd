import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { isSphere, sphere } from '../src/avbd3d/shapes.ts';
import { createSim3D, RefSim3D, sceneByName3D } from '../src/avbd3d/sim.ts';
import { avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { BackendInteraction3D } from '../src/harness/interaction.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { ball, box, DRAG_STIFFNESS, Interaction3D } from '../src/interaction/interaction3d.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const solverState = (solver: Solver) => solver.bodies.flatMap((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);
const state = (sim: RefSim3D) => solverState(sim.solver);
/** Scene `name` as the playground built it before it loaded specs: the builder, then the settings. */
const built = (name: string, options?: Record<string, number>): Solver => {
  const solver = new Solver();
  sceneByName3D(name).build(solver, options);
  Object.assign(solver, SETTINGS);
  return solver;
};
const spec3D = (id: string, options?: Record<string, number>): SceneSpec3D => {
  const spec = sceneDef(id).spec(options);
  if (spec.dimension !== '3d') throw new Error('expected a 3D scene');
  return spec;
};

/** A fan of rays from a camera-like point toward the scene. */
function rays(): { origin: number[]; dir: number[] }[] {
  const out = [];
  for (let a = -6; a <= 6; a++) {
    for (let e = -4; e <= 4; e++) {
      const d = [-1, a * 0.04, e * 0.04 - 0.1], l = Math.hypot(...d);
      out.push({ origin: [30, 0, 8], dir: d.map((x) => x / l) });
    }
  }
  return out;
}

test('the playground\'s drag spring is the upstream demo\'s', () => {
  assert.equal(DRAG_STIFFNESS, 5000);
});

// The playground's reference sim picked with the reference solver's own pick before it moved
// onto the helper: the solver's pick is the oracle
test('the playground\'s reference sim picks through the helper exactly as the reference solver picks, and as the helper over a backend', async () => {
  for (const [name, id] of [['Pyramid', 'playground/3d/pyramid'], ['Soft Body', 'playground/3d/soft-body'], ['Bridge', 'playground/3d/bridge']]) {
    const sim = createSim3D(name, SETTINGS);
    const live = new Interaction3D(sim);
    const b = await avbdReference3D.create(spec3D(id), SETTINGS);
    const hand = new BackendInteraction3D(b, spec3D(id));
    let hits = 0;
    for (let step = 0; step < 40; step++) {
      sim.step();
      b.step();
      if (step % 13 !== 0) continue;
      await hand.refresh();
      for (const r of rays()) {
        const own = sim.solver.pick(r.origin, r.dir);
        const expected = own ? { body: sim.solver.bodies.indexOf(own.body), local: [own.local[0], own.local[1], own.local[2]], t: own.t } : null;
        const got = live.pick(r.origin, r.dir);
        assert.deepEqual(got, expected, `${name} step ${step}`);
        assert.deepEqual(hand.pick(r.origin, r.dir), got, `${name} step ${step}: backend`);
        if (got) hits++;
      }
    }
    assert.ok(hits > 20, `${name}: only ${hits} hits`);
    b.dispose();
  }
});

// The oracle is what the playground's reference sim did itself before: a soft world joint it
// moved and destroyed, and a box added with the reference's mass properties
test('dragging and shooting a box through the helper step exactly as the playground\'s reference sim did, and as the backend', async () => {
  const sim = createSim3D('Pyramid', SETTINGS);
  const live = new Interaction3D(sim);
  const old = built('Pyramid');
  const b = await avbdReference3D.create(spec3D('playground/3d/pyramid'), SETTINGS);
  const hand = new BackendInteraction3D(b, spec3D('playground/3d/pyramid'));
  await hand.refresh();
  const r = rays()[60];
  const hit = live.pick(r.origin, r.dir);
  assert.ok(hit);
  assert.deepEqual(hand.pick(r.origin, r.dir), hit);
  const target = [r.origin[0] + r.dir[0] * hit.t, r.origin[1] + r.dir[1] * hit.t, r.origin[2] + r.dir[2] * hit.t + 1];
  const z0 = hand.state[hit.body * 13 + 2];
  const drag = new Joint(old, null, old.bodies[hit.body], target, hit.local, 5000, 0);
  live.grab(hit.body, hit.local, target);
  hand.grab(hit.body, hit.local, target);
  assert.equal(live.grabbed, hit.body);
  assert.equal(hand.grabbed, hit.body);
  for (let step = 0; step < 30; step++) {
    target[2] += 0.05;
    drag.rA.set(target);
    live.move(target);
    hand.move(target);
    old.step();
    sim.step();
    b.step();
  }
  // The grabbed brick was lifted toward the target
  assert.ok((await b.snapshot())[hit.body * 13 + 2] > z0 + 1, 'lifted');
  assert.deepEqual(state(sim), solverState(old));
  drag.destroy();
  live.release();
  hand.release();
  assert.equal(live.grabbed, -1);
  assert.equal(hand.grabbed, -1);
  new Rigid(old, [1, 1, 1], 1, 0.5, [20, 0, 3], [-20, 0, 0]);
  assert.equal(live.add(box([1, 1, 1], 1, 0.5, [20, 0, 3], [-20, 0, 0])), old.bodies.length - 1);
  assert.equal(hand.add(box([1, 1, 1], 1, 0.5, [20, 0, 3], [-20, 0, 0])), old.bodies.length - 1);
  for (let step = 0; step < 30; step++) {
    old.step();
    sim.step();
    b.step();
  }
  assert.deepEqual(state(sim), solverState(old));
  assert.deepEqual([...await b.snapshot()], state(sim));
  b.dispose();
});

// Approved 2026-12-03: the CPU playground's cannonball is a sphere, as the GPU playground's is
// (it was a box as wide). The reference has no sphere collider, so it collides as its bounding cube.
test('the playground\'s reference sim shoots a sphere of the given mass, not a box', async () => {
  const sim = createSim3D('Pyramid', SETTINGS);
  const live = new Interaction3D(sim);
  const [radius, mass] = [0.7, 43];
  const i = live.add(ball(radius, mass, 0.5, [20, 0, 3], [-45, 0, 0]));
  assert.equal(i, sim.bodyCount - 1);
  const body = sim.solver.bodies[i!];
  assert.ok(isSphere(body) && sim.isSphere(i!), 'marked and drawn as a sphere');
  assert.ok(Math.abs(body.mass - mass) < 1e-12, `mass ${body.mass}`);
  assert.deepEqual(Array.from(body.size), [2 * radius, 2 * radius, 2 * radius]);
  const sphereMoment = 0.4 * body.mass * radius * radius, boxMoment = (((2 * radius) ** 2 * 2) / 12) * mass;
  for (const m of body.moment) assert.ok(Math.abs(m - sphereMoment) < 1e-12 && Math.abs(m - boxMoment) > 1, `moment ${m}`);
  // The same ball through the backend steps the same
  const b = await avbdReference3D.create(spec3D('playground/3d/pyramid'), SETTINGS);
  assert.equal(new BackendInteraction3D(b, spec3D('playground/3d/pyramid')).add(ball(radius, mass, 0.5, [20, 0, 3], [-45, 0, 0])), i);
  for (let step = 0; step < 40; step++) {
    sim.step();
    b.step();
  }
  assert.deepEqual([...await b.snapshot()], state(sim));
  b.dispose();
});

test('the helper keeps track of bodies the spec spawns between those it adds', async () => {
  const emitter = { bodies: 4, spawn(step: number, s: Solver) { if (step === 2 || step === 5) for (let k = 0; k < 2; k++) sphere(s, 0.3, 1, 0.4, [k + step, 0, 5], [0, 0, -1]); } };
  const build = () => {
    const s = new Solver();
    new Rigid(s, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
    new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 0.5]);
    return s;
  };
  const spec = specFromSolver3D(build(), 'drop', null, emitter);
  const b = await avbdReference3D.create(spec, SETTINGS);
  const hand = new BackendInteraction3D(b, spec);
  for (let step = 0; step < 4; step++) b.step();
  // Added after the first spawn: it sits after those bodies, and the second spawn after it
  assert.equal(hand.add(box([2, 2, 2], 1, 0.5, [8, 8, 1], [0, 0, 0])), 4);
  for (let step = 0; step < 4; step++) b.step();
  assert.equal(b.bodyCount, 7);
  await hand.refresh();
  // Straight down onto the added box and onto the second spawn's first ball
  assert.equal(hand.pick([8, 8, 10], [0, 0, -1])?.body, 4);
  const s = hand.state;
  assert.equal(hand.pick([s[5 * 13], s[5 * 13 + 1], 10], [0, 0, -1])?.body, 5);
  // The static floor is passed through
  assert.equal(hand.pick([-8, -8, 10], [0, 0, -1]), null);
  b.dispose();
});

test('the helper needs a backend that takes commands', async () => {
  const b = await rapier3D.create(spec3D('playground/3d/pyramid'), SETTINGS);
  assert.throws(() => new BackendInteraction3D(b, spec3D('playground/3d/pyramid')), /cannot add bodies or pulls/);
  b.dispose();
});
