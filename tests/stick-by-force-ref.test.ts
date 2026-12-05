// Stick by force in the 3D CPU reference (STE-3767, Solver.stickByForce, src/avbd3d/ref/solver.ts and manifold.ts;
// docs/FINDINGS.md 2026-12-05 "Stick rules against the creep" (candidate A, measured by a run-time patch,
// scripts/stick-rules-probe.ts) and "Stick by force and carried round slip in the reference"):
//   - off (the default) is the demo's code: tests/avbd3d-ref.test.ts holds it to the upstream fixtures, and here every
//     reference scene with both new options set false explicitly equals a default solver bit for bit;
//   - on, Coulomb sliding is unchanged where a box should slide, a push stops where the default's does, the 20° slide-back
//     after a push up the slope is gone without releaseSlidingAnchors, and resting scenes end where the default's do.
// The bounds of the first four on-cases (35° within 0.5% of Coulomb, flat stop within 2% of the default, 20° slide-back
// ≤ 1 mm, stack and pile within 0.05 mm) were set by the lead on 2026-12-05 after the scratch figures had been seen
// (−0.09%, +0.60%, 0.00 mm against 221.4, 0.0000 mm), and are labelled so.
// Interactions (expectations written 2026-12-05 before this file first ran):
//   - with releaseSlidingAnchors on: redundant, bit for bit equal to stickByForce alone (a contact it leaves stuck is
//     under 0.99 of the cone, below the release's 0.999, and its bit is cleared at the cone already);
//   - on a round pair alone (a capsule at rest on 6°): bit for bit equal to the default (the bit is set, but a round
//     pair's anchors are never kept, and nothing else reads it);
//   - with stepStartArms on: the 35° and 20° bounds hold as without it.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

type V = number[];
const G = 9.81, MU = 0.5, SIDE = 0.3;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const qmul = (a: V, b: V) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const state = (s: Solver) => s.bodies.map((b) => [...b.positionLin, ...b.positionAng]);
type Opts = { stickByForce?: boolean; carryRoundSlip?: boolean; releaseSlidingAnchors?: boolean; stepStartArms?: boolean };

function solver(o: Opts, g = G): Solver {
  const s = new Solver();
  s.dt = 1 / 60;
  s.iterations = 10;
  s.gravity = -g;
  Object.assign(s, o);
  return s;
}
/** A 0.3 m box (density 1) on a fixed 30 × 4 × 1 box turned `deg` about y (#351): up-slope dir and normal. */
function ramp(s: Solver, deg: number, along: number) {
  const th = (deg * Math.PI) / 180, q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]).positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => along * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  return { box, dir };
}
/** Down 35° from rest: the acceleration from the velocity at steps 60 and 120. */
function incline(o: Opts): number {
  const s = solver(o);
  const { box, dir } = ramp(s, 35, 10);
  let v60 = 0;
  for (let k = 1; k <= 120; k++) {
    s.step();
    if (k === 60) v60 = -dot(box.velocityLin, dir);
  }
  return (-dot(box.velocityLin, dir) - v60) / (60 * s.dt);
}
/** Rested 60 steps, pushed 2 m/s up the slope with its contacts kept: the stop (speed below `stopBelow`, or ≤ 0) and the largest move along the slope over the next 300 steps (m). */
function push(o: Opts, deg: number, stopBelow = 0) {
  const s = solver(o);
  const { box, dir } = ramp(s, deg, -5);
  for (let k = 0; k < 60; k++) s.step();
  const p0 = dot(box.positionLin, dir);
  box.velocityLin.set(dir.map((x) => 2 * x));
  let stop = 0;
  for (let k = 1; k <= 200 && !stop; k++) {
    s.step();
    const v = dot(box.velocityLin, dir);
    if (stopBelow > 0 ? v < stopBelow : v <= 0) stop = k;
  }
  const p = dot(box.positionLin, dir);
  let after = 0;
  for (let k = 0; k < 300; k++) {
    s.step();
    after = Math.max(after, Math.abs(dot(box.positionLin, dir) - p));
  }
  return { stop, dist: p - p0, after, state: state(s) };
}
const floor = (s: Solver) => new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
const STILL: [string, (s: Solver) => void][] = [
  ['stack of 10', (s) => { floor(s); for (let i = 0; i < 10; i++) new Rigid(s, [1, 1, 1], 1, MU, [0, 0, 1 + i]); }],
  ['pile 3 × 3 × 3', (s) => { floor(s); for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) new Rigid(s, [1, 1, 1], 1, MU, [x * 1.02, y * 1.02, 1 + z]); }],
];
function still(o: Opts, build: (s: Solver) => void): V[] {
  const s = solver(o);
  build(s);
  for (let k = 0; k < 300; k++) s.step();
  return state(s);
}
const apart = (a: V[], b: V[]) => Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1], p[2] - b[i][2])));

test('with stickByForce and carryRoundSlip off, every reference scene is the default bit for bit', () => {
  for (const scene of scenes) {
    const a = new Solver(), b = new Solver();
    b.stickByForce = false;
    b.carryRoundSlip = false;
    scene.build(a);
    scene.build(b);
    for (let k = 0; k < 120; k++) { a.step(); b.step(); }
    assert.deepEqual(state(b), state(a), scene.name);
  }
});

test('stickByForce: a box slides down 35° at Coulomb within 0.5% (bound set after the scratch figures)', () => {
  const coulomb = G * (Math.sin((35 * Math.PI) / 180) - MU * Math.cos((35 * Math.PI) / 180));
  for (const stepStartArms of [false, true]) {
    const a = incline({ stickByForce: true, stepStartArms });
    console.log(`35°, stickByForce${stepStartArms ? ' + stepStartArms' : ''}: ${a.toFixed(4)} m/s² against Coulomb ${coulomb.toFixed(4)} (${((a / coulomb - 1) * 100).toFixed(2)}%)`);
    assert.ok(Math.abs(a / coulomb - 1) <= 0.005, `${a} against ${coulomb}`);
  }
});

test('stickByForce: a push on the flat stops within 2% of the default distance (bound set after the scratch figures)', () => {
  const on = push({ stickByForce: true }, 0), off = push({}, 0);
  console.log(`flat push: stickByForce ${(on.dist * 1000).toFixed(1)} mm at step ${on.stop}, default ${(off.dist * 1000).toFixed(1)} at step ${off.stop}`);
  assert.ok(on.stop > 0 && off.stop > 0);
  assert.ok(Math.abs(on.dist / off.dist - 1) <= 0.02, `${on.dist} against ${off.dist}`);
});

test('stickByForce: no slide-back after a push up 20°, releaseSlidingAnchors off (bound set after the scratch figures)', () => {
  for (const stepStartArms of [false, true]) {
    const on = push({ stickByForce: true, stepStartArms }, 20, 1e-3), off = push({ stepStartArms }, 20, 1e-3);
    console.log(`20° slide-back${stepStartArms ? ', stepStartArms' : ''}: stickByForce stop ${on.stop}, then ${(on.after * 1000).toFixed(2)} mm; default stop ${off.stop}, then ${(off.after * 1000).toFixed(2)} mm`);
    assert.ok(on.stop > 0, 'stopped');
    assert.ok(on.after <= 0.001, `moved ${on.after} m after the stop`);
  }
});

test('stickByForce, alone and with carryRoundSlip: the stack and the pile end within 0.05 mm of the default (bound set after the scratch figures)', () => {
  for (const [name, build] of STILL) {
    const base = still({}, build);
    for (const o of [{ stickByForce: true }, { stickByForce: true, carryRoundSlip: true }]) {
      const d = apart(still(o, build), base);
      console.log(`${name}, ${Object.keys(o).join(' + ')}: ${(d * 1000).toFixed(4)} mm from the default at step 300`);
      assert.ok(d <= 5e-5, `${name}: ${d} m`);
    }
  }
});

test('stickByForce with releaseSlidingAnchors equals stickByForce alone (redundant)', () => {
  assert.deepEqual(push({ stickByForce: true, releaseSlidingAnchors: true }, 0).state, push({ stickByForce: true }, 0).state, 'flat push');
  assert.deepEqual(push({ stickByForce: true, releaseSlidingAnchors: true }, 20, 1e-3).state, push({ stickByForce: true }, 20, 1e-3).state, '20° push');
  for (const [name, build] of STILL) assert.deepEqual(still({ stickByForce: true, releaseSlidingAnchors: true }, build), still({ stickByForce: true }, build), name);
});

test('stickByForce alone leaves a round pair as the default (its anchors are never kept)', () => {
  const run = (o: Opts) => {
    const s = solver(o, 10);
    const th = (6 * Math.PI) / 180, tilt = [0, Math.sin(th / 2), 0, Math.cos(th / 2)];
    const up = [Math.sin(th), 0, Math.cos(th)];
    new Rigid(s, [40, 40, 1], 0, 0.6, up.map((u) => -0.5 * u)).positionAng.set(tilt);
    // A capsule lying along the fall line (its y turned onto x, then tilted), and a sphere (half length 0)
    new Capsule(s, 0.04, 0.15, 500, 0.6, up.map((u, i) => u * 0.041 - (i === 1 ? 2 : 0)), qmul(tilt, [0, 0, Math.sin(-Math.PI / 4), Math.cos(-Math.PI / 4)]));
    new Capsule(s, 0.04, 0, 500, 0.6, up.map((u, i) => u * 0.04 + (i === 1 ? 2 : 0)), tilt);
    for (let k = 0; k < 600; k++) s.step();
    return state(s);
  };
  assert.deepEqual(run({ stickByForce: true }), run({}));
});
