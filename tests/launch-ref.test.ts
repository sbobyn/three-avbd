// Light-body launch options in the 3D CPU reference (STE-3702, Solver.trustRegion and contactPenaltyMass,
// src/avbd3d/ref/solver.ts; docs/FINDINGS.md 2026-12-04 "Light-body launch"):
//   - off (the defaults) is the demo's code: tests/avbd3d-ref.test.ts holds it to the upstream fixtures; here, a trust
//     region too wide to bind and a penalty cap too high to bind are bit-identical to off on every demo scene;
//   - the trust region bounds what one step can do to a body: a box found deep in the floor ends each step at most
//     iterations × translation × its radius (plus gravity's dt²) from where it was heading;
//   - contactPenaltyMass keeps every row of a light box's contacts at most κ m / dt².
// GPU behaviour is in tests-gpu/launch.gpu.test.ts; the measurements are in scripts/contact-stability.ts and FINDINGS.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

test('the defaults are off, and a trust region or penalty cap too wide to bind is bit-identical to off on every demo scene', () => {
  const s = new Solver();
  assert.equal(s.trustRegion, null);
  assert.equal(s.contactPenaltyMass, null);
  for (const scene of scenes) {
    const off = new Solver();
    const on = new Solver();
    on.trustRegion = { rotation: 1e30, translation: 1e30 };
    on.contactPenaltyMass = 1e30;
    scene.build(off);
    scene.build(on);
    for (let f = 0; f < 100; f++) {
      off.step();
      on.step();
    }
    off.bodies.forEach((b, i) => {
      assert.deepEqual([...on.bodies[i].positionLin, ...on.bodies[i].positionAng], [...b.positionLin, ...b.positionAng], `${scene.name}: body ${i}`);
    });
  }
});

test('the trust region bounds how far a step moves a box found deep in the floor from where it was heading', () => {
  // At alpha 0.5 the box found 15 cm deep is pushed out at about 4.5 m/s (tests/contact-recovery-ref.test.ts)
  const run = (trustRegion: Solver['trustRegion']) => {
    const s = new Solver();
    s.alpha = 0.5;
    s.trustRegion = trustRegion;
    new Rigid(s, [4, 4, 1], 0, 0.5, [0, 0, -0.5]);
    const b = new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [0, 0, 0.19 - 0.15]);
    let moved = 0;
    for (let f = 0; f < 120; f++) {
      s.step();
      // From the step's inertial position x⁻ + v dt + g dt², which the warm start begins within g dt² of
      moved = Math.max(moved, Math.hypot(...[0, 1, 2].map((k) => b.positionLin[k] - b.inertialLin[k])));
    }
    return { moved, bound: s.iterations * (trustRegion?.translation ?? 0) * b.radius + Math.abs(s.gravity) * s.dt * s.dt };
  };
  const free = run(null);
  const held = run({ rotation: 0.25, translation: 0.01 });
  assert.ok(free.moved > held.bound, `without it a step moves the box ${free.moved} m`);
  assert.ok(held.moved > 0 && held.moved <= held.bound * (1 + 1e-9), `with it ${held.moved} m, at most ${held.bound}`);
});

test('contactPenaltyMass keeps every row of a light box\'s contacts at most κ m / dt²', () => {
  const s = new Solver();
  s.contactPenaltyMass = 10;
  new Rigid(s, [4, 4, 1], 0, 0.5, [0, 0, -0.5]);
  const b = new Rigid(s, [0.1, 0.1, 0.1], 1, 0.5, [0, 0, 0.2], [0.5, 0, -2]);
  const cap = (10 * b.mass) / (s.dt * s.dt);
  let rows = 0;
  for (let f = 0; f < 60; f++) {
    s.step();
    for (const force of s.forces) {
      if (!(force instanceof Manifold)) continue;
      for (const c of force.contacts) {
        for (const p of c.penalty) assert.ok(p <= cap, `penalty ${p} over ${cap}`);
        rows++;
      }
    }
  }
  assert.ok(rows > 0, 'the box touched the floor');
});
