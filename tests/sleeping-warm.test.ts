// Warm wake and the recommended sleep rule of S2b in the 3D CPU reference (src/avbd3d/ref/sleep.ts:
// `warm`, `depth`, `smooth`, `quorum`, defaultSleep(); docs/SLEEPING_AND_DISPATCH_DESIGN.md §7, S2b
// progress, STE-3332). The oracle for the GPU's parked warm starts and sleep rule: a woken island
// resumes from exactly its frozen state, parked contacts that a write or a removal made stale are
// not reused, and each part of the rule does what it says. Measurements: scripts/sleep-s2b.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { type Force, Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { defaultSleep, s2Sleep, type SleepParams } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

/** S2's rule with warm wake only, so these tests isolate the parking from the rest of the rule. */
const warm = (): SleepParams => ({ ...s2Sleep(), warm: true });
const solver = (sleep: SleepParams | null = warm()): Solver => {
  const s = new Solver();
  s.sleep = sleep;
  return s;
};
const ground = (s: Solver): Rigid => new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
const column = (s: Solver, n: number, x = 0, z0 = 1): Rigid[] => Array.from({ length: n }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [x, 0, z0 + i]));
/** Four slabs and a five-link ball-jointed chain lying on the top one. */
function chainOnStack(s: Solver): void {
  ground(s);
  for (let i = 0; i < 4; i++) new Rigid(s, [3, 2, 1], 1, 0.5, [0, 0, 1 + i]);
  let prev: Rigid | null = null;
  for (let i = 0; i < 5; i++) {
    const link = new Rigid(s, [0.5, 0.3, 0.3], 1, 0.5, [-1.1 + i * 0.55, 0, 4.66]);
    if (prev) new Joint(s, prev, link, [0.275, 0, 0], [-0.275, 0, 0]);
    prev = link;
  }
}
const dynamics = (s: Solver): Rigid[] => s.bodies.filter((b) => b.mass > 0);
function settle(s: Solver, max = 1800): number {
  for (let i = 1; i <= max; i++) {
    s.step();
    if (dynamics(s).every((b) => b.sleeping)) return i;
  }
  return -1;
}
const poses = (s: Solver): number[] => s.bodies.flatMap((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);
const sameBits = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
const manifolds = (s: Solver): Manifold[] => s.forces.filter((f): f is Manifold => f instanceof Manifold);
const warmStart = (s: Solver): number[] =>
  s.forces.flatMap((f) => (f instanceof Manifold ? f.contacts.flatMap((c) => [c.feature, ...c.rA, ...c.rB, ...c.lambda, ...c.penalty, c.stick ? 1 : 0]) : f instanceof Joint ? [...f.lambdaLin, ...f.lambdaAng, ...f.penaltyLin, ...f.penaltyAng] : []));
const between = (f: Force, a: Rigid, b: Rigid | null): boolean => (f.bodyA === a && f.bodyB === b) || (f.bodyA === b && f.bodyB === a);

test('warm wake: asleep, the parked manifolds stay in place, untouched, and the step does no work', () => {
  const s = solver();
  sceneByName('Stack').build(s);
  assert.ok(settle(s) > 0);
  const parked = manifolds(s);
  assert.equal(parked.length, 10, 'ground and nine box-box manifolds kept');
  const before = warmStart(s);
  for (let i = 0; i < 300; i++) {
    s.step();
    const c = s.sleepCounters!;
    assert.deepEqual([c.primalSolves, c.dualUpdates, c.forcesInitialized, c.velocityUpdates, c.manifoldsDropped], [0, 0, 0, 0, 0]);
  }
  assert.deepEqual(manifolds(s), parked);
  assert.ok(sameBits(warmStart(s), before), 'λ, penalties, anchors and stick flags untouched');
});

test('warm wake: woken by wake() alone, an island continues to the bit as if it had kept simulating from its frozen state', () => {
  for (const [name, build] of [
    ['Stack', (s: Solver) => sceneByName('Stack').build(s)],
    ['chain on a stack', chainOnStack],
  ] as const) {
    // A: asleep for 200 steps, then woken. B: the same run with sleeping switched off as it fell asleep.
    const a = solver();
    build(a);
    const at = settle(a);
    assert.ok(at > 0, `${name}: asleep`);
    for (let i = 0; i < 200; i++) a.step();
    const b = solver();
    build(b);
    for (let i = 0; i < at; i++) b.step();
    assert.ok(sameBits(poses(a), poses(b)) && sameBits(warmStart(a), warmStart(b)), `${name}: the frozen state is the state it fell asleep with`);
    b.sleep = null;
    const dyn = dynamics(a);
    a.wake(dyn[dyn.length - 1]);
    let compared = 0;
    for (let i = 1; i <= 300; i++) {
      a.step();
      b.step();
      if (i > 1 && a.sleepCounters!.fellAsleep > 0) break; // asleep again: frozen from here, as it should be
      assert.ok(sameBits(poses(a), poses(b)), `${name}: step ${i} after the wake differs`);
      compared++;
    }
    assert.ok(compared >= 30, `${name}: compared ${compared} steps`);
  }
});

test('warm wake: a pose or size write drops the written body\'s parked contacts, not its island\'s others', () => {
  const writes: [string, (b: Rigid) => void, boolean][] = [
    ['position', (b) => (b.positionLin[0] += 0.001), true],
    ['rotation', (b) => b.positionAng.set([0, 0, Math.sin(0.005), Math.cos(0.005)]), true],
    ['size', (b) => (b.size[0] = 1.01), true],
    ['velocity (contacts still valid)', (b) => (b.velocityLin[0] = 0.05), false],
    ['wake() (contacts still valid)', () => {}, false],
  ];
  for (const [what, write, stale] of writes) {
    const s = solver();
    const floor = ground(s);
    const [b0, b1, b2] = column(s, 3);
    assert.ok(settle(s) > 0, what);
    const parked = manifolds(s);
    const top = parked.find((f) => between(f, b1, b2))!;
    const kept = parked.filter((f) => f !== top);
    assert.ok(top && kept.some((f) => between(f, b0, floor)) && kept.some((f) => between(f, b0, b1)), what);
    write(b2);
    s.wake(b2);
    s.step();
    const c = s.sleepCounters!;
    assert.equal(c.woke, 3, `${what}: woke`);
    assert.equal(c.manifoldsInvalidated, stale ? 1 : 0, `${what}: invalidated`);
    assert.equal(c.manifoldsRestored, stale ? 2 : 3, `${what}: restored`);
    for (const f of kept) assert.ok(s.forces.includes(f), `${what}: the others' parked manifolds are reused`);
    const now = manifolds(s).find((f) => between(f, b1, b2));
    assert.ok(now, `${what}: the pair touches`);
    assert.equal(now === top, !stale, `${what}: the written body's pair is ${stale ? 'found again cold' : 'reused'}`);
  }
});

test('warm wake: removing a body drops its sleeping partners\' parked contacts; a removed fixed support too', () => {
  {
    const s = solver();
    ground(s);
    const [b0, b1, b2, b3] = column(s, 4);
    assert.ok(settle(s) > 0);
    const parked = manifolds(s);
    s.removeBody(b3);
    s.step();
    const c = s.sleepCounters!;
    assert.equal(c.woke, 3);
    // b2 lost its load: its pair with b1 is found again cold; b1–b0 and b0–ground are reused
    assert.equal(c.manifoldsInvalidated, 1);
    assert.ok(!s.forces.includes(parked.find((f) => between(f, b1, b2))!));
    assert.ok(s.forces.includes(parked.find((f) => between(f, b0, b1))!));
  }
  {
    const s = solver();
    ground(s);
    const pedestal = new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 4]);
    const stack = column(s, 3, 0, 5);
    assert.ok(settle(s) > 0);
    s.removeBody(pedestal);
    s.step();
    assert.equal(s.sleepCounters!.woke, 3);
    assert.equal(s.sleepCounters!.manifoldsInvalidated, 1, 'the bottom box\'s other pair');
    for (let i = 0; i < 60; i++) s.step();
    assert.ok(stack[0].positionLin[2] < 3, 'it falls');
  }
});

test('warm wake: switched off while asleep, the parked manifolds are dropped at the next step', () => {
  const s = solver();
  ground(s);
  column(s, 3);
  assert.ok(settle(s) > 0);
  assert.equal(manifolds(s).length, 3);
  s.sleep = s2Sleep();
  s.step();
  assert.equal(s.sleepCounters!.manifoldsDropped, 3);
  assert.equal(manifolds(s).length, 0);
});

/** Deepest contact past the margin among the manifolds of sleeping bodies (C0 normal, m). */
const parkedDepth = (s: Solver): number => Math.max(0, ...manifolds(s).filter((f) => f.bodyA!.sleeping || f.bodyB.sleeping).flatMap((f) => f.contacts.map((c) => -c.C0[0])));

test('depth: an island does not fall asleep with a contact deeper than the margin by more than depth', () => {
  // Measured (scripts/sleep-s2b.ts settle): S2's rule puts the demo Stack to sleep at step 263 with
  // 21 mm past the margin, still being recovered at 1% a step; with depth 1 cm at step 369 with 7.4 mm
  const without = solver(warm());
  sceneByName('Stack').build(without);
  assert.ok(settle(without) > 0);
  assert.ok(parkedDepth(without) > 0.015, `without: ${parkedDepth(without)}`);
  const s = solver({ ...warm(), depth: 0.01 });
  sceneByName('Stack').build(s);
  assert.ok(settle(s) > 0);
  assert.ok(parkedDepth(s) <= 0.01, `with: ${parkedDepth(s)}`);
});

/** Bodies in zero gravity joined by a chain of springs too weak to matter (one island), at rest. */
function floating(sleep: SleepParams, n: number): [Solver, Rigid[]] {
  const s = solver(sleep);
  s.gravity = 0;
  const bodies = Array.from({ length: n }, (_, i) => new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [i, 0, 5]));
  for (let i = 1; i < n; i++) new Spring(s, bodies[i - 1], bodies[i], [0, 0, 0], [0, 0, 0], 1e-9);
  return [s, bodies];
}

test('smooth: step-to-step jitter does not hold a body awake; steady motion over the limit does', () => {
  for (const [what, sleep, jitter, sleeps] of [
    ['S2, jitter', s2Sleep(), true, false],
    ['smooth 16, jitter', { ...s2Sleep(), smooth: 16 }, true, true],
    ['smooth 16, steady', { ...s2Sleep(), smooth: 16 }, false, false],
  ] as const) {
    const [s, [b]] = floating(sleep, 1);
    let at = -1;
    for (let i = 1; i <= 300 && at < 0; i++) {
      b.velocityLin[0] = jitter && i % 2 ? -0.08 : 0.08; // written each step: its velocity is this, nothing acts on it
      s.step();
      if (b.sleeping) at = i;
    }
    // ±0.08 m/s averages to under 0.003 m/s over 16 steps; the average starts at the first step's
    // velocity, under the limit after 8 steps, then 0.5 s still (measured: step 38)
    assert.equal(at > 0, sleeps, `${what}: asleep at ${at}`);
    if (sleeps) assert.ok(at <= 40, `${what}: asleep at ${at}`);
  }
});

test('quorum: an island sleeps with at most floor(quorum × members) members still for less than time, all under the limits', () => {
  // 40 members: floor(0.05 × 40) = 2 may have been still for less than 0.5 s
  for (const [what, nudged, moving, sleepsAt] of [
    ['two nudged', 2, false, 31],
    ['three nudged', 3, false, 61],
    ['one still moving', 1, true, -1],
  ] as const) {
    const [s, bodies] = floating({ ...s2Sleep(), quorum: 0.05 }, 40);
    let at = -1;
    for (let i = 1; i <= 120 && at < 0; i++) {
      // At step 30 (still time 0.5 s for all), some members are nudged for one step, or one keeps moving
      for (let k = 0; k < nudged; k++) {
        const b = bodies[k * 13];
        if (i === 30 || (moving && i > 30)) b.velocityLin[0] = 0.08;
        else if (i === 31) b.velocityLin[0] = 0;
      }
      s.step();
      if (bodies.every((b) => b.sleeping)) at = i;
    }
    // Two nudged: the rest have been still long enough, so the island sleeps the step they are back
    // under the limits; three: once they have been still for 0.5 s too; one moving: never
    assert.equal(at, sleepsAt, `${what}: asleep at ${at}`);
  }
  // Islands of fewer than 1 / quorum members keep the all-members rule
  const [s, bodies] = floating({ ...s2Sleep(), quorum: 0.05 }, 19);
  let at = -1;
  for (let i = 1; i <= 120 && at < 0; i++) {
    if (i === 30) bodies[0].velocityLin[0] = 0.08;
    else if (i === 31) bodies[0].velocityLin[0] = 0;
    s.step();
    if (bodies.every((b) => b.sleeping)) at = i;
  }
  assert.equal(at, 61, `19 members: asleep at ${at}`);
});

test('recommended rule (defaultSleep): the no-false-sleep probes hold', () => {
  {
    const s = solver(defaultSleep());
    ground(s);
    const b = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1.01], [0, 0, 5]);
    for (let i = 0; i < 200; i++) {
      s.step();
      if (b.positionLin[2] > 1.05) assert.ok(!b.sleeping, `asleep in the air at step ${i}`);
    }
  }
  for (const deg of [5, 1, 0.5]) {
    const s = solver(defaultSleep());
    const a = (deg * Math.PI) / 180;
    const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]);
    ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
    const ball = new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
    for (let i = 1; i <= 600; i++) {
      s.step();
      assert.ok(!ball.sleeping, `${deg}°: asleep at step ${i}`);
    }
  }
  {
    // Smoothing lets a slow swing sleep at any phase, not only at a turning point: still only once
    // its peak speed is under about 0.066 m/s (16-step average of a 0.5 Hz swing), a 2 cm amplitude
    const s = solver(defaultSleep());
    const th = 0.1;
    const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
    new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
    let at = -1;
    for (let i = 1; i <= 3600 && at < 0; i++) {
      s.step();
      if (b.sleeping) at = i;
    }
    assert.ok(at > 600 && Math.abs(b.positionLin[0]) < 0.0223, `pendulum asleep at ${at}, x ${b.positionLin[0]}`);
  }
  {
    const s = solver(defaultSleep());
    ground(s);
    const tower = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [i * 0.07, 0, 1 + i]));
    for (let i = 0; i < 1200; i++) s.step();
    assert.ok(tower[9].positionLin[2] < 2, `the top box is on the floor: z ${tower[9].positionLin[2]}`);
  }
});

test('recommended rule (defaultSleep): woken by wake() or a tap, within 1 cm penetration and 2 cm displacement of the never-slept control', () => {
  const scenes: [string, (s: Solver) => void][] = [
    ['Stack (10)', (s) => sceneByName('Stack').build(s)],
    ['Stack (20)', (s) => (ground(s), column(s, 20))],
    ['chain on a stack', chainOnStack],
  ];
  const run = (build: (s: Solver) => void, sleep: SleepParams | null, tap: number) => {
    const s = solver(sleep);
    build(s);
    for (let i = 0; i < 1200; i++) s.step();
    const dyn = dynamics(s);
    const asleep = dyn.every((b) => b.sleeping);
    const top = dyn.reduce((a, b) => (b.positionLin[2] > a.positionLin[2] ? b : a));
    const p0 = dyn.map((b) => [...b.positionLin]);
    top.velocityLin[0] += tap;
    s.wake(top);
    let pen = 0;
    let disp = 0;
    let first = 0;
    for (let k = 1; k <= 600; k++) {
      s.step();
      for (const f of manifolds(s)) for (const c of f.contacts) pen = Math.max(pen, -(c.C0[0] - 0.01));
      const d = Math.max(...dyn.map((b, i) => Math.hypot(b.positionLin[0] - p0[i][0], b.positionLin[1] - p0[i][1], b.positionLin[2] - p0[i][2])));
      if (k === 1) first = d;
      disp = Math.max(disp, d);
    }
    const drop = Math.max(...dyn.map((b, i) => p0[i][2] - b.positionLin[2]));
    return { asleep, pen, disp, first, drop };
  };
  for (const [name, build] of scenes) {
    for (const tap of [0, 0.1]) {
      const c = run(build, null, tap);
      const w = run(build, defaultSleep(), tap);
      const at = `${name}, tap ${tap}`;
      assert.ok(w.asleep, `${at}: asleep when woken`);
      // Bounds stated before measuring (one-sided: no worse than the control by more than these)
      assert.ok(w.pen <= c.pen + 0.01, `${at}: penetration ${w.pen} vs ${c.pen}`);
      assert.ok(w.disp <= c.disp + 0.02, `${at}: displacement ${w.disp} vs ${c.disp}`);
      assert.ok(w.first <= c.first + 0.001 && (tap > 0 || w.first < 0.001), `${at}: first step ${w.first} vs ${c.first}`);
      assert.ok(w.drop < 0.25, `${at}: no topple (largest drop ${w.drop})`);
    }
  }
});
