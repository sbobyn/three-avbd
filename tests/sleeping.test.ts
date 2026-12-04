// Island sleeping in the 3D CPU reference (src/avbd3d/ref/sleep.ts; docs/SLEEPING_AND_DISPATCH_DESIGN.md
// §4.3-§4.5, §6.1 and the S2 progress note in §7, STE-3332). These are the oracle S3 (GPU sleeping) is
// validated against: which step each body falls asleep and wakes on, and what a sleeping body skips.
// Measurements behind the bounds: scripts/sleep-reference.ts and docs/FINDINGS.md.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const sleepy = (): Solver => {
  const s = new Solver();
  s.sleep = defaultSleep();
  return s;
};
const ground = (s: Solver): Rigid => new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
/** n unit boxes stacked from z0 (centres 1 apart), at (x, y). */
const column = (s: Solver, n: number, x = 0, y = 0, z0 = 1): Rigid[] => Array.from({ length: n }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [x, y, z0 + i]));
/** A seeded 3x3x3 pile of jittered boxes dropped on the ground. */
function pile(s: Solver, seed = 1): Rigid[] {
  let state = seed;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  const out: Rigid[] = [];
  for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
    const b = new Rigid(s, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i * 1.2 + 0.2 * rnd(), j * 1.2 + 0.2 * rnd(), 1 + k * 0.9]);
    const a = 0.3 * rnd();
    b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
    out.push(b);
  }
  return out;
}
const dynamics = (s: Solver): Rigid[] => s.bodies.filter((b) => b.mass > 0);
/** Step until every dynamic body sleeps; the step count, or -1 after `max`. */
function settle(s: Solver, max = 1200): number {
  for (let i = 1; i <= max; i++) {
    s.step();
    if (dynamics(s).every((b) => b.sleeping)) return i;
  }
  return -1;
}
const poses = (s: Solver): number[] => s.bodies.flatMap((b) => [...b.positionLin, ...b.positionAng]);
const sameBits = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
const islandOf = (s: Solver, b: Rigid) => s.sleepState!.islandOf(b);

test('with sleep on, the reference matches the ported solver to the bit until the first body sleeps', () => {
  const plain = new Solver();
  sceneByName('Pyramid').build(plain);
  const s = sleepy();
  sceneByName('Pyramid').build(s);
  let steps = 0;
  for (;;) {
    plain.step();
    s.step();
    steps++;
    if (dynamics(s).some((b) => b.sleeping)) break;
    assert.ok(sameBits(poses(plain), poses(s)), `step ${steps}: poses differ before anything slept`);
  }
  assert.ok(steps > 60, `the pyramid slept after ${steps} steps`);
});

test('a settled stack and a settled pile fall asleep as one island, frozen exactly, with no solver work', () => {
  for (const [name, build] of [
    ['stack', (s: Solver) => sceneByName('Stack').build(s)],
    ['pile', (s: Solver) => (ground(s), pile(s))],
  ] as const) {
    const s = sleepy();
    build(s);
    const bodies = dynamics(s);
    const fell = new Map<Rigid, number>();
    let at = -1;
    for (let i = 1; i <= 1200 && at < 0; i++) {
      s.step();
      for (const b of bodies) if (b.sleeping && !fell.has(b)) fell.set(b, i);
      if (bodies.every((b) => b.sleeping)) at = i;
    }
    // Bound stated before measuring: asleep within 10 s (600 steps)
    assert.ok(at > 0 && at <= 600, `${name}: all asleep after ${at} steps`);
    // Every member of an island fell asleep on the same step; its label is its smallest index
    for (const b of bodies) {
      const isl = islandOf(s, b)!;
      assert.ok(isl.members.every((m) => fell.get(m) === fell.get(b)), `${name}: an island fell asleep at once`);
      assert.equal(isl.label, Math.min(...isl.members.map((m) => s.bodies.indexOf(m))), `${name}: label`);
    }
    if (name === 'stack') assert.ok(bodies.every((b) => islandOf(s, b) === islandOf(s, bodies[0])), 'the stack is one island');

    const fixed = s.bodies.length - bodies.length;
    let before = poses(s);
    for (let i = 0; i < 300; i++) {
      s.step();
      const after = poses(s);
      assert.ok(sameBits(before, after), `${name}: a sleeping pose changed at step ${i}`);
      before = after;
      const c = s.sleepCounters!;
      assert.deepEqual(
        [c.primalSolves, c.dualUpdates, c.forcesInitialized, c.velocityUpdates, c.integrated, c.awake, c.woke],
        [0, 0, 0, 0, fixed, 0, 0],
        `${name}: work while asleep`,
      );
    }
    for (const b of bodies) assert.deepEqual([...b.velocityLin, ...b.velocityAng], [0, 0, 0, 0, 0, 0]);
    assert.equal(s.forces.filter((f) => f instanceof Manifold).length, 0, `${name}: resting contacts were dropped`);
  }
});

test('wake: contact from an awake body wakes the whole island the step after it is found', () => {
  const s = sleepy();
  ground(s);
  const stack = column(s, 5);
  assert.ok(settle(s) > 0);
  const frozen = poses(s);
  const ball = new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [0, 0, 7], [0, 0, -3]);
  let found = -1;
  for (let i = 1; i <= 120 && found < 0; i++) {
    s.step();
    if (ball.forces.some((f) => f instanceof Manifold && f.contacts.length > 0)) found = i;
    else assert.ok(stack.every((b) => b.sleeping));
  }
  assert.ok(found > 0, 'the ball reached the stack');
  // In the step that found the contact the stack is held as fixed: asleep and unmoved
  assert.ok(stack.every((b) => b.sleeping));
  assert.ok(sameBits(frozen.slice(0, 7 * 6), poses(s).slice(0, 7 * 6)));
  s.step();
  assert.equal(s.sleepCounters!.woke, 5);
  assert.ok(stack.every((b) => !b.sleeping));
});

test('wake: a moving fixed body touching the island wakes it; a resting one does not', () => {
  const s = sleepy();
  ground(s);
  const stack = column(s, 3);
  const pusher = new Rigid(s, [1, 1, 1], 0, 0.5, [-3, 0, 2]); // fixed, beside the stack
  assert.ok(settle(s) > 0);
  for (let i = 0; i < 60; i++) s.step();
  assert.ok(stack.every((b) => b.sleeping), 'a resting fixed body near the island leaves it asleep');
  let woke = -1;
  for (let i = 1; i <= 200 && woke < 0; i++) {
    pusher.positionLin[0] += 0.02; // kinematic: moved by its pose
    s.step();
    if (s.sleepCounters!.woke > 0) woke = i;
  }
  // First touch at x = -1.0 + 0.01 margin: about 100 steps
  assert.ok(woke > 90 && woke < 110, `woke at ${woke}`);
  assert.ok(stack.every((b) => !b.sleeping));
});

test('wake: writes to a sleeping body (velocity, pose, mass) and wake() wake its island in that step', () => {
  const writes: [string, (b: Rigid, s: Solver) => void][] = [
    ['velocity', (b) => (b.velocityLin[0] = 0.2)],
    ['angular velocity', (b) => (b.velocityAng[2] = 0.2)],
    ['pose', (b) => (b.positionLin[0] += 0.001)],
    ['rotation', (b) => b.positionAng.set([0, 0, Math.sin(0.01), Math.cos(0.01)])],
    ['mass', (b) => (b.mass *= 2)],
    ['allowSleep', (b) => (b.allowSleep = false)],
    ['wake()', (b, s) => s.wake(b)],
  ];
  for (const [what, write] of writes) {
    const s = sleepy();
    ground(s);
    const stack = column(s, 3);
    assert.ok(settle(s) > 0);
    write(stack[2], s);
    s.step();
    assert.equal(s.sleepCounters!.woke, 3, `${what}: the whole island woke`);
    assert.ok(stack.every((b) => !b.sleeping), what);
    assert.ok(s.sleepCounters!.primalSolves > 0, `${what}: solved in the same step`);
  }
});

test('allowSleep false on one body keeps its whole island awake', () => {
  const s = sleepy();
  ground(s);
  const stack = column(s, 3);
  const alone = column(s, 1, 3);
  stack[1].allowSleep = false;
  for (let i = 0; i < 600; i++) s.step();
  assert.ok(alone[0].sleeping, 'a separate island sleeps');
  assert.ok(stack.every((b) => !b.sleeping), 'the opted-out island stays awake');
});

test('wake: a joint made to an awake body wakes the island in that step', () => {
  const s = sleepy();
  ground(s);
  const stack = column(s, 3);
  assert.ok(settle(s) > 0);
  const swing = new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [2, 0, 3.5]);
  new Joint(s, stack[2], swing, [1, 0, 0], [-1, 0, 0]);
  s.step();
  assert.equal(s.sleepCounters!.woke, 3);
});

test('wake: a gravity or solver parameter change wakes every island', () => {
  for (const change of [(s: Solver) => (s.gravity = -9), (s: Solver) => (s.iterations = 9), (s: Solver) => (s.dt = 1 / 120)]) {
    const s = sleepy();
    ground(s);
    column(s, 2, -3);
    column(s, 2, 3);
    assert.ok(settle(s) > 0);
    const [a, , b] = dynamics(s);
    assert.notEqual(islandOf(s, a), islandOf(s, b), 'two islands');
    change(s);
    s.step();
    assert.equal(s.sleepCounters!.woke, 4);
  }
  // A threshold change is not a parameter of the physics: nothing wakes
  const s = sleepy();
  ground(s);
  column(s, 2);
  assert.ok(settle(s) > 0);
  s.sleep = { ...defaultSleep(), linear: 0.01 };
  s.step();
  assert.equal(s.sleepCounters!.woke, 0);
});

test('wake: removing a sleeping column\'s fixed support wakes it and it falls', () => {
  const s = sleepy();
  ground(s);
  const pedestal = new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 4]); // fixed, in mid-air
  const stack = column(s, 4, 0, 0, 5);
  assert.ok(settle(s) > 0);
  const z0 = stack[0].positionLin[2];
  for (let i = 0; i < 30; i++) s.step();
  s.removeBody(pedestal);
  s.step();
  assert.equal(s.sleepCounters!.woke, 4, 'woke in the step after the removal');
  for (let i = 0; i < 60; i++) s.step();
  assert.ok(stack[0].positionLin[2] < z0 - 2, `fell: z ${stack[0].positionLin[2]}`);
});

test('wake: removing or breaking a joint under a sleeping island wakes it and it falls', () => {
  const cases: [string, (s: Solver, j: Joint, b: Rigid) => void][] = [
    ['removeForce', (s, j) => s.removeForce(j)],
    ['destroy', (_s, j) => j.destroy()],
    ['fracture lowered, then wake()', (s, j, b) => ((j.fracture = 1), (j.fractureLinear = true), s.wake(b))],
  ];
  for (const [what, cut] of cases) {
    const s = sleepy();
    ground(s);
    // A plank hung from the world by a hard joint at its centre, two boxes resting on it
    const plank = new Rigid(s, [3, 1, 0.5], 1, 0.5, [0, 0, 6]);
    const joint = new Joint(s, null, plank, [0, 0, 6], [0, 0, 0], Infinity, Infinity, 1e6);
    const load = [new Rigid(s, [1, 1, 1], 1, 0.5, [-1, 0, 6.75]), new Rigid(s, [1, 1, 1], 1, 0.5, [1, 0, 6.75])];
    assert.ok(settle(s) > 0, what);
    const lambda = [...joint.lambdaLin, ...joint.lambdaAng, ...joint.penaltyLin, ...joint.penaltyAng];
    for (let i = 0; i < 30; i++) s.step();
    assert.deepEqual([...joint.lambdaLin, ...joint.lambdaAng, ...joint.penaltyLin, ...joint.penaltyAng], lambda, `${what}: the sleeping joint kept its warm start untouched`);
    cut(s, joint, plank);
    s.step();
    assert.equal(s.sleepCounters!.woke, 3, `${what}: woke`);
    for (let i = 0; i < 60; i++) s.step();
    assert.ok(!s.forces.includes(joint), `${what}: the joint is gone`);
    assert.ok(plank.positionLin[2] < 3 && load.every((b) => b.positionLin[2] < 4), `${what}: fell`);
  }
});

test('wake: a body added in contact wakes the island the step after; a new fixed body too', () => {
  for (const mass of [1, 0]) {
    const s = sleepy();
    ground(s);
    const stack = column(s, 3);
    assert.ok(settle(s) > 0);
    // Resting on the top box (its centre one unit above it), not overlapping
    new Rigid(s, [1, 1, 1], mass, 0.5, [stack[2].positionLin[0] + 0.5, stack[2].positionLin[1], stack[2].positionLin[2] + 1]);
    s.step();
    assert.ok(stack.every((b) => b.sleeping), `mass ${mass}: held as fixed in the step that found it`);
    s.step();
    assert.equal(s.sleepCounters!.woke, 3, `mass ${mass}: woke`);
  }
});

test('no false sleep: a swinging pendulum sleeps only once its whole swing is under the thresholds', () => {
  const s = sleepy();
  const th = 0.1;
  const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
  new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
  let at = -1;
  for (let i = 1; i <= 3600 && at < 0; i++) {
    s.step();
    if (b.sleeping) at = i;
  }
  // AVBD's implicit damping shrinks the swing; it can sleep at a turning point only once its peak
  // speed is under linear / sin(ω·time/2) ≈ 0.0705 m/s, an amplitude of 0.0223 m at L = 1 (measured: 1152)
  assert.ok(at > 600, `slept at ${at}`);
  assert.ok(Math.abs(b.positionLin[0]) < 0.0223, `amplitude when asleep ${b.positionLin[0]}`);
});

test('no false sleep: a thrown body at its apex, a rolling ball on a 1° slope, a leaning stack that topples', () => {
  {
    const s = sleepy();
    ground(s);
    const b = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1.01], [0, 0, 5]);
    for (let i = 0; i < 200; i++) {
      s.step();
      if (b.positionLin[2] > 1.05) assert.ok(!b.sleeping, `asleep in the air at step ${i}`);
    }
  }
  for (const [deg, sleeps] of [[1, false], [0.25, true]] as const) {
    const s = sleepy();
    const a = (deg * Math.PI) / 180;
    const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]);
    ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
    const ball = new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
    let at = -1;
    for (let i = 1; i <= 600 && at < 0; i++) {
      s.step();
      if (ball.sleeping) at = i;
    }
    // From rest, a ball accelerating at under linear / time (0.1 m/s², a slope under about 0.8°) can
    // fall asleep before it reaches the linear threshold: stated, and measured (0.25°: step 32)
    assert.equal(at > 0, sleeps, `${deg}°: slept at ${at}`);
  }
  // Ten boxes each 0.07 m past the one below: the slowest offset that topples (0.0675 stands)
  const s = sleepy();
  ground(s);
  const tower = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [i * 0.07, 0, 1 + i]));
  for (let i = 0; i < 1200; i++) s.step();
  assert.ok(tower[9].positionLin[2] < 2, `the top box is on the floor: z ${tower[9].positionLin[2]}`);
});

test('wake quality with cold contacts: a woken stack and pyramid stay up and sleep again (envelope, see FINDINGS)', () => {
  for (const [name, maxPen, maxDisp] of [['Stack', 0.05, 0.1], ['Pyramid', 0.035, 0.07]] as const) {
    const s = sleepy();
    sceneByName(name).build(s);
    assert.ok(settle(s) > 0);
    const bodies = dynamics(s);
    const top = bodies.reduce((a, b) => (b.positionLin[2] > a.positionLin[2] ? b : a));
    const start = bodies.map((b) => [...b.positionLin]);
    s.wake(top);
    let pen = 0;
    let disp = 0;
    let again = -1;
    for (let i = 1; i <= 600; i++) {
      s.step();
      for (const f of s.forces) if (f instanceof Manifold) for (const c of f.contacts) pen = Math.max(pen, -(c.C0[0] - 0.01));
      bodies.forEach((b, k) => (disp = Math.max(disp, Math.hypot(b.positionLin[0] - start[k][0], b.positionLin[1] - start[k][1], b.positionLin[2] - start[k][2]))));
      if (again < 0 && i > 1 && s.sleepCounters!.awake === 0) again = i;
    }
    // Measured (scripts/sleep-reference.ts): stack 32.6 mm / 65 mm, pyramid 22.7 mm / 43 mm; control 11 / 1.3 and 13 / 12.5
    assert.ok(pen < maxPen, `${name}: max penetration ${pen}`);
    assert.ok(disp < maxDisp, `${name}: max displacement ${disp}`);
    assert.ok(again > 0 && again < 240, `${name}: asleep again after ${again}`);
  }
});

test('determinism: the same scene sleeps and wakes on the same steps with the same poses', () => {
  const trace = (): string[] => {
    const s = sleepy();
    ground(s);
    const bodies = pile(s, 7);
    const out: string[] = [];
    for (let i = 0; i < 600; i++) {
      if (i === 400) bodies[13].velocityLin[2] = 1;
      s.step();
      out.push(bodies.map((b) => (b.sleeping ? 1 : 0)).join('') + poses(s).join(','));
    }
    return out;
  };
  const a = trace();
  const b = trace();
  assert.deepEqual(a, b);
  assert.ok(a.some((l) => l.startsWith('1'.repeat(27))), 'the pile slept');
});

test('islands: sensor contacts join nothing, wake nothing and push nothing', () => {
  const s = sleepy();
  ground(s);
  const left = column(s, 2, -1.5);
  const right = column(s, 2, 1.5);
  // A sensor plank held in place by the world, overlapping both columns' top boxes
  const plank = new Rigid(s, [5, 1, 0.5], 1, 0.5, [0, 0, 2]);
  plank.sensor = true;
  new Joint(s, null, plank, [0, 0, 2], [0, 0, 0], Infinity, Infinity);
  assert.ok(settle(s) > 0);
  assert.ok(plank.sleeping);
  assert.notEqual(islandOf(s, left[0]), islandOf(s, right[0]), 'the sensor does not join the columns');
  assert.notEqual(islandOf(s, left[0]), islandOf(s, plank));
  // An awake sensor falling through the left column wakes nothing and is not stopped by it or the ground
  const probe = new Rigid(s, [0.3, 0.3, 0.3], 1, 0.5, [-1.5, 0, 4]);
  probe.sensor = true;
  let touched = false;
  for (let i = 0; i < 90; i++) {
    s.step();
    touched ||= probe.forces.some((f) => f instanceof Manifold && f.contacts.length > 0 && f.bodyA !== s.bodies[0] && f.bodyB !== s.bodies[0]);
    assert.equal(s.sleepCounters!.woke, 0, `step ${i}`);
  }
  assert.ok(touched, 'the probe overlapped the column');
  assert.ok(probe.positionLin[2] < -5, `the probe fell through: z ${probe.positionLin[2]}`);
  assert.ok(left.every((b) => b.sleeping));
});

test('islands: a switched-off joint splits bodies apart, not bodies that still touch', () => {
  // Hanging apart from the world, joined by a switched-off joint: two islands
  {
    const s = sleepy();
    const a = new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [-1, 0, 4]);
    const b = new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [1, 0, 4]);
    new Joint(s, null, a, [-1, 0, 5], [0, 0, 1]);
    new Joint(s, null, b, [1, 0, 5], [0, 0, 1]);
    const link = new Joint(s, a, b, [1, 0, 0], [-1, 0, 0]);
    assert.ok(settle(s) > 0);
    assert.equal(islandOf(s, a), islandOf(s, b), 'joined while the joint is on');
    link.stiffnessLin = 0;
    s.wake(a);
    assert.ok(settle(s) > 0);
    assert.notEqual(islandOf(s, a), islandOf(s, b), 'split once it is off');
  }
  // Side by side on a shared dynamic plank, joined by a switched-off joint: still one island
  {
    const s = sleepy();
    ground(s);
    const plank = new Rigid(s, [4, 1, 0.5], 1, 0.5, [0, 0, 0.75]);
    const a = new Rigid(s, [1, 1, 1], 1, 0.5, [-1, 0, 1.5]);
    const b = new Rigid(s, [1, 1, 1], 1, 0.5, [1, 0, 1.5]);
    new Joint(s, a, b, [1, 0, 0], [-1, 0, 0], 0, 0);
    assert.ok(settle(s) > 0);
    assert.ok(islandOf(s, a) === islandOf(s, b) && islandOf(s, a) === islandOf(s, plank));
  }
  // Stacked and joined; the joint removed: the boxes now collide and stay one island
  {
    const s = sleepy();
    ground(s);
    const [a, b] = column(s, 2);
    const link = new Joint(s, a, b, [0, 0, 0.5], [0, 0, -0.5]);
    assert.ok(settle(s) > 0);
    s.removeForce(link);
    s.step();
    assert.ok(a.forces.some((f) => f instanceof Manifold && f.contacts.length > 0 && (f.bodyA === b || f.bodyB === b)), 'they touch');
    assert.ok(settle(s) > 0);
    assert.equal(islandOf(s, a), islandOf(s, b));
  }
});

test('switching sleep off wakes everything; a custom collision backend is refused', () => {
  const s = sleepy();
  ground(s);
  const stack = column(s, 2);
  assert.ok(settle(s) > 0);
  s.sleep = null;
  s.step();
  assert.ok(stack.every((b) => !b.sleeping && b.stillTime === 0));
  assert.equal(s.sleepCounters, null);
  s.sleep = defaultSleep();
  s.collisionDetection = () => {};
  assert.throws(() => s.step(), /custom collision backend/);
});
