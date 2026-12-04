// The 3D CPU reference's Hinge (src/avbd3d/ref/hinge.ts, STE-3336/3337/3338): opt-in, so the
// oracle fixtures are untouched (tests/oracle3d*.test.ts). Its rows on their own: the tracked
// angle, a limit, a motor, the ±π seam. The GPU is checked against it in tests-gpu/hinge.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Hinge, hingeTwist, wrapAngle } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const yTurn = (angle: number): number[] => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];

/** A 1 m rod hinged at one end to a static block about y (gravity -z), released level. */
function rod(gravity = true, topTurn = 0) {
  const solver = new Solver();
  if (!gravity) solver.gravity = 0;
  const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  top.positionAng.set(yTurn(topTurn));
  const body = new Rigid(solver, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
  const hinge = new Hinge(solver, top, body, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
  return { solver, top, body, hinge };
}

test('wrapAngle and hingeTwist', () => {
  assert.equal(wrapAngle(0), 0);
  assert.ok(Math.abs(wrapAngle(3 * Math.PI / 2) + Math.PI / 2) < 1e-12);
  assert.ok(Math.abs(wrapAngle(-3 * Math.PI / 2) - Math.PI / 2) < 1e-12);
  const twist = hingeTwist([0, 0, 0, 1], yTurn(0.7), [0, 0, 0, 1], [0, 1, 0]);
  assert.ok(Math.abs(twist - 0.7) < 1e-12, `${twist}`);
});

test('a free hinge swings about its axis only, its angle tracking the pose', () => {
  const { solver, body, hinge } = rod();
  let offAxis = 0;
  for (let s = 0; s < 60; s++) {
    solver.step();
    // The rod turns about y only: its x and z quaternion parts stay 0
    offAxis = Math.max(offAxis, Math.abs(body.positionAng[0]), Math.abs(body.positionAng[2]));
    assert.ok(Math.abs(hinge.angle - 2 * Math.atan2(body.positionAng[1], body.positionAng[3])) < 1e-9);
  }
  assert.ok(offAxis < 1e-6, `off-axis ${offAxis}`);
  // Swung down past level (gravity -z turns the rod about +y)
  assert.ok(hinge.angle > 1, `angle ${hinge.angle}`);
});

test('a limit stops the rod within 1°, and atLimit says so', () => {
  const { solver, hinge } = rod();
  hinge.lower = -0.4;
  hinge.upper = 0.6;
  let worst = 0;
  for (let s = 0; s < 120; s++) {
    solver.step();
    worst = Math.max(worst, hinge.angle - 0.6);
  }
  assert.ok(worst < Math.PI / 180, `${worst} rad past`);
  assert.ok(hinge.atLimit && Math.abs(hinge.angle - 0.6) < Math.PI / 180);
});

test('a velocity motor reaches its speed below its cap, and gives its cap when stalled by a limit', () => {
  const free = rod(false);
  free.hinge.motorSpeed = 2;
  free.hinge.motorMaxTorque = 100;
  for (let s = 0; s < 30; s++) free.solver.step();
  assert.ok(Math.abs(free.hinge.angularVelocity - 2) < 0.02 * 2, `${free.hinge.angularVelocity}`);
  assert.ok(Math.abs(free.hinge.motorTorque) < 100);
  const stalled = rod(false);
  stalled.hinge.motorSpeed = 2;
  stalled.hinge.motorMaxTorque = 5;
  stalled.hinge.upper = 1;
  for (let s = 0; s < 120; s++) stalled.solver.step();
  assert.ok(stalled.hinge.atLimit && Math.abs(stalled.hinge.angle - 1) < Math.PI / 180, `${stalled.hinge.angle}`);
  assert.ok(Math.abs(stalled.hinge.motorTorque - 5) < 0.05 * 5, `${stalled.hinge.motorTorque}`);
});

test('limits by the ±π seam hold on their own side', () => {
  // The angle-0 pose turned 3 rad from the block's, limits ±3.0, driven into the lower one
  const { solver, hinge } = rod(false, -3);
  hinge.lower = -3;
  hinge.upper = 3;
  hinge.motorSpeed = -6;
  hinge.motorMaxTorque = 50;
  let last = 0;
  for (let s = 0; s < 120; s++) {
    solver.step();
    assert.ok(Math.abs(hinge.angle - last) < 0.2, `jump ${last} -> ${hinge.angle}`);
    last = hinge.angle;
  }
  assert.ok(Math.abs(hinge.angle + 3) < Math.PI / 180, `${hinge.angle}`);
});

test('a limit holds a body light about the axis: a rod spun about its own long axis does not creep through (STE-3697)', () => {
  // A 1 kg 0.1 x 0.1 x 1 rod hanging along -z from a static block, hinged about its own long axis
  // (its moment there is 1/50 of the others), spun into ±0.5 rad, no gravity. Before the fix the
  // limit row flipped between acting and not from one iteration to the next and the rod crept
  // through at about 0.1 rad/s (22° past after 4 s at 6 rad/s).
  for (const w of [2, 6, -6, 20]) {
    const solver = new Solver();
    solver.gravity = 0;
    const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    const body = new Rigid(solver, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
    body.velocityAng.set([0, 0, w]);
    const hinge = new Hinge(solver, top, body, [0, 0, 0], [0, 0, 0.5], [0, 0, -1]);
    hinge.lower = -0.5;
    hinge.upper = 0.5;
    let past = 0;
    for (let s = 0; s < 240; s++) {
      solver.step();
      past = Math.max(past, hinge.angle - 0.5, -0.5 - hinge.angle);
    }
    assert.ok(past < Math.PI / 180, `spun at ${w} rad/s: ${(past * 180) / Math.PI}° past the limit`);
  }
});
