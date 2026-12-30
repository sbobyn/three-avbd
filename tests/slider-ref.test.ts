// The 3D CPU reference's Slider (src/avbd3d/ref/slider.ts, STE-3339): opt-in, so the oracle fixtures are untouched.
// Known answers for its rows on their own. The GPU is checked against it in tests-gpu/slider.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Slider } from '../src/avbd3d/ref/slider.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

/** A 64 kg box on a world slider through its centre. */
function boxOn(axis: number[], gravity = true) {
  const solver = new Solver();
  if (!gravity) solver.gravity = 0;
  const body = new Rigid(solver, [0.4, 0.4, 0.4], 1000, 0.5, [0, 0, 4]);
  return { solver, body, slider: new Slider(solver, null, body, [0, 0, 4], [0, 0, 0], axis) };
}

test('slider: free along its axis (g sin θ down a slope), and refuses an axis of no length', () => {
  const { solver, slider } = boxOn([Math.cos(Math.PI / 6), 0, -0.5]);
  for (let s = 0; s < 60; s++) solver.step();
  // The step's own integration: ½ g sin θ · dt² · n(n+1)
  const expected = 0.5 * Math.abs(solver.gravity) * 0.5 * (60 * 61) / 3600;
  assert.ok(Math.abs(slider.position - expected) < 1e-4, `${slider.position} for ${expected}`);
  assert.throws(() => new Slider(solver, null, solver.bodies[0], [0, 0, 0], [0, 0, 0], [0, 0, 0]), /axisA/);
});

test('slider: a load hung 1 m under its rail neither leaves the line nor turns', () => {
  const solver = new Solver();
  const body = new Rigid(solver, [0.4, 0.4, 0.4], 1000, 0.5, [0, 0, 4]);
  const slider = new Slider(solver, null, body, [0, 0, 5], [0, 0, 1], [1, 0, 0]);
  body.velocityLin[0] = 1;
  let off = 0;
  for (let s = 0; s < 180; s++) {
    solver.step();
    off = Math.max(off, Math.hypot(body.positionLin[1], body.positionLin[2] - 4));
  }
  assert.ok(Math.abs(slider.position - 3) < 1e-3, `${slider.position}`);
  assert.ok(off < 1e-4, `${off} m off the line`);
  assert.ok(2 * Math.acos(Math.min(1, Math.abs(body.positionAng[3]))) < 1e-3);
});

test('slider: ten times its weight sideways, half a metre off its rail, moves it under 1 mm per metre and turns it under 0.5°', () => {
  const solver = new Solver();
  const body = new Rigid(solver, [0.4, 0.4, 0.4], 1000, 0.5, [0.5, 0, 4]);
  solver.gravity = 0;
  new Slider(solver, null, body, [0, 0, 4], [-0.5, 0, 0], [0, 0, 1]);
  for (let s = 0; s < 240; s++) {
    body.velocityLin[1] += 98.1 * solver.dt;
    solver.step();
    // 0.47 mm and 0.03° at the default 10 iterations. With the angle lock floored at the moment about the box's centre: 23 mm and 2.4°
    assert.ok(Math.hypot(body.positionLin[0] - 0.5, body.positionLin[1]) < 1e-3, `step ${s}: ${body.positionLin}`);
    assert.ok(2 * Math.acos(Math.min(1, Math.abs(body.positionAng[3]))) < (0.5 * Math.PI) / 180);
  }
});

test('slider: a lift sent past its stop by a strong motor stops there', () => {
  const solver = new Solver();
  const lift = new Rigid(solver, [1, 1, 0.1], 500, 0.5, [0, 0, 1]);
  const slider = new Slider(solver, null, lift, [0, 0, 1], [0, 0, 0], [0, 0, 1]);
  Object.assign(slider, { motorPosition: true, motorMaxForce: 2e4, upper: 0.8 });
  for (let s = 1; s <= 120; s++) {
    slider.motorTarget = s * 0.01;
    solver.step();
    // With the motor's row pulling on to its target against the stop's: 6.5 mm past it
    assert.ok(slider.position < 0.8 + 1e-4, `step ${s}: ${slider.position}`);
  }
  assert.ok(slider.atLimit && Math.abs(slider.position - 0.8) < 1e-4);
});

test('slider: a strut settles at m g / k, and its force carries the load', () => {
  const { solver, body, slider } = boxOn([0, 0, 1]);
  Object.assign(slider, { motorPosition: true, motorStiffness: 6400, motorDamping: 640, motorMaxForce: 1e5 });
  for (let s = 0; s < 600; s++) solver.step();
  const load = body.mass * Math.abs(solver.gravity);
  assert.ok(Math.abs(slider.position + load / 6400) < 1e-4, `${slider.position}`);
  assert.ok(Math.abs(slider.motorForce - load) < 1e-3 * load, `${slider.motorForce} for ${load}`);
});

test('slider: a velocity motor holds its speed under its cap, and gives its cap when stalled by a limit', () => {
  const { solver, slider } = boxOn([1, 0, 0], false);
  Object.assign(slider, { motorSpeed: 1, motorMaxForce: 500, lower: -0.2, upper: 0.5 });
  let past = 0;
  for (let s = 0; s < 120; s++) {
    solver.step();
    if (s === 20) assert.ok(Math.abs(slider.velocity - 1) < 1e-3, `${slider.velocity}`);
    past = Math.max(past, slider.position - 0.5);
  }
  assert.ok(past < 1e-3, `${past} m past its limit`);
  assert.ok(slider.atLimit && Math.abs(slider.motorForce - 500) < 1e-6, `${slider.motorForce}`);
});

test('slider: two free bodies turning together as one slides out keep their momentum', () => {
  const solver = new Solver();
  solver.gravity = 0;
  const a = new Rigid(solver, [1, 1, 1], 100, 0.5, [0, 0, 4]);
  const b = new Rigid(solver, [0.5, 0.5, 0.5], 100, 0.5, [1, 0, 4]);
  new Slider(solver, a, b, [0, 0, 0], [0, 0, 0], [1, 0, 0]);
  a.velocityAng[2] = b.velocityAng[2] = 2;
  b.velocityLin[1] = 2;
  const energy = () => [a, b].reduce((e, x) => e + 0.5 * x.mass * (x.velocityLin[0] ** 2 + x.velocityLin[1] ** 2) + 0.5 * x.moment[2] * x.velocityAng[2] ** 2, 0);
  const start = energy();
  for (let s = 0; s < 180; s++) solver.step();
  const p = [0, 1].map((k) => a.mass * a.velocityLin[k] + b.mass * b.velocityLin[k]);
  // 2 × 12.5 kg m/s at the start. With rows floored at the heavier body's mass: (-23, 26) and 1.73 times the energy
  assert.ok(Math.hypot(p[0], p[1] - 25) < 0.1, `momentum ${p}`);
  assert.ok(energy() < start && energy() > 0.95 * start, `energy ${energy() / start}`);
});

test('slider: breaks on its angle lock\'s force, or on its pull with fractureLinear', () => {
  for (const pull of [false, true]) {
    const { solver, body, slider } = boxOn([1, 0, 0]);
    slider.fracture = 100;
    slider.fractureLinear = pull;
    for (let s = 0; s < 30; s++) solver.step();
    assert.equal(slider.broken, pull);
    assert.equal(body.positionLin[2] < 3.9, pull);
  }
});
