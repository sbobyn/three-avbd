// Deep-contact recovery options in the 3D CPU reference (STE-3702, Solver.depenetrationSpeed, deepAlpha and
// deepDepth, src/avbd3d/ref/solver.ts; docs/FINDINGS.md 2026-12-04 "Friction anisotropy and deep-contact recovery"):
//   - off (the defaults) is the demo's code: tests/avbd3d-ref.test.ts holds it to the upstream fixtures; here, a cap
//     too high to bind is bit-identical to off on every demo scene;
//   - the cap: a box found 15 cm deep, corrected at alpha 0.5, leaves at the cap instead of 4.5 m/s;
//   - deepAlpha with the cap: a box found 0.3 m into the floor recovers within 2 s (alpha 0.99 alone leaves it
//     centimetres deep) without leaving faster than the cap, and a cube slapped onto its face recovers faster.
// Not on the GPU: the measurements are in scripts/contact-stability.ts and the FINDINGS entry.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

test('the defaults are off, and a cap too high to bind is bit-identical to off on every demo scene', () => {
  const s = new Solver();
  assert.equal(s.depenetrationSpeed, 0);
  assert.equal(s.deepAlpha, null);
  for (const scene of scenes) {
    const off = new Solver();
    const on = new Solver();
    on.depenetrationSpeed = 1e9;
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

/** A 0.4 m cube on a fixed floor, its centre `depth` below where it rests (the collision margin's 1 cm in). */
function sunk(depth: number, options: Partial<Pick<Solver, 'alpha' | 'depenetrationSpeed' | 'deepAlpha' | 'deepDepth'>>) {
  const s = new Solver();
  Object.assign(s, options);
  new Rigid(s, [4, 4, 1], 0, 0.5, [0, 0, -0.5]);
  const b = new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [0, 0, 0.19 - depth]);
  let fastest = 0;
  for (let i = 0; i < 120; i++) {
    s.step();
    fastest = Math.max(fastest, b.velocityLin[2]);
  }
  return { fastest, depth: 0.19 - b.positionLin[2] };
}

test('the cap limits the speed a deep box leaves at', () => {
  const free = sunk(0.15, { alpha: 0.5 });
  const capped = sunk(0.15, { alpha: 0.5, depenetrationSpeed: 1 });
  assert.ok(free.fastest > 4, `uncapped ${free.fastest} m/s`);
  assert.ok(capped.fastest < 1.001, `capped ${capped.fastest} m/s`);
  assert.ok(Math.abs(capped.depth) < 0.01, `capped, left ${capped.depth} m deep`);
});

test('deepAlpha with the cap recovers a box 0.3 m into the floor within 2 s, no faster than the cap', () => {
  const base = sunk(0.3, {});
  const deep = sunk(0.3, { deepAlpha: 0.9, deepDepth: 0.005, depenetrationSpeed: 1 });
  assert.ok(base.depth > 0.05, `alpha 0.99 alone: ${base.depth} m deep after 2 s`);
  assert.ok(Math.abs(deep.depth) < 0.01, `deepAlpha: ${deep.depth} m deep after 2 s`);
  assert.ok(deep.fastest < 1.001, `deepAlpha: left at ${deep.fastest} m/s`);
});

test('deepAlpha with the cap recovers a cube slapped onto its face faster', () => {
  // A 0.4 m cube pivoting on one bottom edge, 30° up, turning down at 8 rad/s (scripts/contact-stability.ts slap)
  const slap = (options: Partial<Pick<Solver, 'depenetrationSpeed' | 'deepAlpha' | 'deepDepth'>>) => {
    const s = new Solver();
    Object.assign(s, options);
    s.gravity = -9.81;
    new Rigid(s, [10, 10, 1], 0, 0.6, [0, 0, -0.5]);
    const w = 8, tilt = Math.PI / 6, h = 0.2, c = Math.cos(tilt), sn = Math.sin(tilt);
    const edge = [h * c - h * sn, 0, -h * sn - h * c];
    const b = new Rigid(s, [0.4, 0.4, 0.4], 1, 0.6, [-edge[0], 0, -edge[2]]);
    b.positionAng.set([0, Math.sin(tilt / 2), 0, Math.cos(tilt / 2)]);
    b.velocityAng.set([0, -w, 0]);
    b.velocityLin.set([w * edge[2], 0, -w * edge[0]]);
    for (let i = 0; i < 120; i++) s.step();
    return b.positionLin[2];
  };
  // Its rest: 0.1930 m with alpha 0.99 (FINDINGS); after 2 s the default is still 1.12 cm below it
  const base = slap({});
  const deep = slap({ deepAlpha: 0.9, deepDepth: 0.005, depenetrationSpeed: 1 });
  assert.ok(0.193 - base > 0.01, `default: ${0.193 - base} m below rest after 2 s`);
  assert.ok(0.193 - deep < 0.006, `deepAlpha: ${0.193 - deep} m below rest after 2 s`);
});
