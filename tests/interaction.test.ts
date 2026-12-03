import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { createSim3D, DRAG_STIFFNESS as PLAYGROUND_DRAG, RefSim3D } from '../src/avbd3d/sim.ts';
import { avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { box, DRAG_STIFFNESS, Interaction3D } from '../src/harness/interaction.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const state = (sim: RefSim3D) => sim.solver.bodies.flatMap((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);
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

test('the playground and the helper drag with the same spring', () => {
  assert.equal(DRAG_STIFFNESS, PLAYGROUND_DRAG);
});

test('the helper picks exactly as the playground\'s reference sim, on a moving scene', async () => {
  for (const [name, id] of [['Pyramid', 'playground/3d/pyramid'], ['Soft Body', 'playground/3d/soft-body'], ['Bridge', 'playground/3d/bridge']]) {
    const sim = createSim3D(name, SETTINGS) as RefSim3D;
    const b = await avbdReference3D.create(spec3D(id), SETTINGS);
    const hand = new Interaction3D(b, spec3D(id));
    let hits = 0;
    for (let step = 0; step < 40; step++) {
      sim.step();
      b.step();
      if (step % 13 !== 0) continue;
      await hand.refresh();
      for (const r of rays()) {
        const expected = sim.pick(r.origin, r.dir), got = hand.pick(r.origin, r.dir);
        assert.deepEqual(got, expected, `${name} step ${step}`);
        if (got) hits++;
      }
    }
    assert.ok(hits > 20, `${name}: only ${hits} hits`);
    b.dispose();
  }
});

test('dragging and shooting through the helper step exactly as the playground\'s reference sim', async () => {
  const sim = createSim3D('Pyramid', SETTINGS) as RefSim3D;
  const b = await avbdReference3D.create(spec3D('playground/3d/pyramid'), SETTINGS);
  const hand = new Interaction3D(b, spec3D('playground/3d/pyramid'));
  await hand.refresh();
  const r = rays()[60];
  const hit = hand.pick(r.origin, r.dir);
  assert.ok(hit);
  assert.deepEqual(hit, sim.pick(r.origin, r.dir));
  const target = [r.origin[0] + r.dir[0] * hit.t, r.origin[1] + r.dir[1] * hit.t, r.origin[2] + r.dir[2] * hit.t + 1];
  const z0 = hand.state[hit.body * 13 + 2];
  sim.startDrag(hit.body, hit.local, target);
  hand.grab(hit.body, hit.local, target);
  assert.equal(hand.grabbed, sim.dragBody);
  for (let step = 0; step < 30; step++) {
    target[2] += 0.05;
    sim.moveDrag(target);
    hand.move(target);
    sim.step();
    b.step();
  }
  // The grabbed brick was lifted toward the target
  assert.ok((await b.snapshot())[hit.body * 13 + 2] > z0 + 1, 'lifted');
  sim.endDrag();
  hand.release();
  assert.equal(hand.grabbed, -1);
  // A box shot into the pile: the playground's reference sim shoots boxes of density 1
  sim.addBox([1, 1, 1], 1, 0.5, [20, 0, 3], [-20, 0, 0]);
  assert.equal(hand.add(box([1, 1, 1], 1, 0.5, [20, 0, 3], [-20, 0, 0])), sim.bodyCount - 1);
  for (let step = 0; step < 30; step++) {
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
  const hand = new Interaction3D(b, spec);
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
  assert.throws(() => new Interaction3D(b, spec3D('playground/3d/pyramid')), /cannot add bodies or pulls/);
  b.dispose();
});
