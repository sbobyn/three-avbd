// Spinners in the 3D CPU reference (src/avbd3d/ref/sleep.ts `spinners`, STE-3332 sleep payoff): with a
// quorum, a member under the linear limit but over the angular one, by at most the cap, counts against
// the quorum instead of keeping its island awake. Why: nothing in the model takes spin out of a sphere
// spinning about its contact normal, or rolling slowly on a level floor (no rolling or spinning
// resistance), so a few such spheres kept whole piles awake for good (docs/FINDINGS.md 2026-12-04
// "Why piles do not sleep"). The oracle for the GPU's rule (tests-gpu/world-sleeping.gpu.test.ts).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { defaultSleep, type SleepParams } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const solver = (sleep: SleepParams): Solver => {
  const s = new Solver();
  s.sleep = sleep;
  return s;
};
const withSpinners = (cap = 0.5): SleepParams => ({ ...defaultSleep(), spinners: cap });
// 2026-12-04, "defaultSleep adopts spinners: 0.5, lead decision": the no-spinners baseline here was
// defaultSleep(); it is now defaultSleep() without them (the same rule as before, the same values).
const noSpinners = (): SleepParams => ({ ...defaultSleep(), spinners: undefined });

/**
 * An n × n slab of unit boxes on the ground, side by side with 1 mm of overlap (one island), and a
 * sphere on the middle box spun about the vertical (its contact normal: no friction slows it). Not spun,
 * the island sleeps at step 37 with defaultSleep(); `limit` steps at most.
 */
function slab(sleep: SleepParams, n: number, spin: number, limit = 300): { at: number; ball: Capsule; boxes: Rigid[] } {
  const s = solver(sleep);
  new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
  const boxes: Rigid[] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) boxes.push(new Rigid(s, [1, 1, 1], 1, 0.5, [(i - (n - 1) / 2) * 0.999, (j - (n - 1) / 2) * 0.999, 1]));
  const ball = new Capsule(s, 0.3, 0, 1, 0.5, [0, 0, 1.79], [Math.SQRT1_2, 0, 0, Math.SQRT1_2]);
  ball.velocityAng.set([0, 0, spin]);
  let at = -1;
  for (let i = 1; i <= limit && at < 0; i++) {
    s.step();
    if (ball.sleeping && boxes.every((b) => b.sleeping)) at = i;
  }
  return { at, ball, boxes };
}

test('spinners: a sphere spinning about its contact normal keeps a 26-body island awake without them, and sleeps with it under the cap', () => {
  const without = slab(noSpinners(), 5, 0.3);
  assert.equal(without.at, -1, 'without spinners: awake after 300 steps (not spun, the island sleeps at step 37)');
  assert.ok(Math.abs(Math.hypot(...without.ball.velocityAng) - 0.3) < 0.002, `still spinning: ${Math.hypot(...without.ball.velocityAng)}`);
  const still = slab(noSpinners(), 5, 0);
  const spun = slab(withSpinners(), 5, 0.3);
  assert.ok(spun.at > 0 && spun.at === still.at, `with spinners asleep at ${spun.at}, as the same island not spun (${still.at})`);
  assert.deepEqual([...spun.ball.velocityAng], [0, 0, 0], 'the spin is frozen out');
});

test('spinners: over the cap, or in an island under 1 / quorum members, the spinner keeps its island awake', () => {
  assert.equal(slab(withSpinners(), 5, 0.8).at, -1, '0.8 rad/s over a 0.5 cap');
  assert.equal(slab(withSpinners(), 3, 0.3).at, -1, '10 members: floor(0.05 × 10) = 0 excused');
  // Without a quorum the option does nothing (the all-members rule)
  const { quorum: _, ...noQuorum } = withSpinners();
  assert.equal(slab(noQuorum, 5, 0.3).at, -1);
});

test('spinners: the no-false-sleep probes run the same to the bit with and without them', () => {
  const run = (sleep: SleepParams): number[] => {
    const out: number[] = [];
    const record = (s: Solver, steps: number) => {
      for (let i = 0; i < steps; i++) {
        s.step();
        for (const b of s.bodies) out.push(b.sleeping ? 1 : 0, ...b.positionLin, ...b.positionAng);
      }
    };
    {
      const s = solver(sleep);
      new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
      new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1.01], [0, 0, 5]);
      record(s, 200);
    }
    for (const deg of [5, 1, 0.5]) {
      const s = solver(sleep);
      const a = (deg * Math.PI) / 180;
      const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]);
      ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
      new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
      record(s, 600);
    }
    {
      const s = solver(sleep);
      const th = 0.1;
      const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
      new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
      record(s, 1200);
    }
    {
      const s = solver(sleep);
      new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
      for (let i = 0; i < 10; i++) new Rigid(s, [1, 1, 1], 1, 0.5, [i * 0.07, 0, 1 + i]);
      record(s, 1200);
    }
    return out;
  };
  const a = run(noSpinners());
  const b = run(withSpinners());
  assert.equal(a.length, b.length);
  assert.ok(a.every((v, i) => Object.is(v, b[i])), 'thrown body, 5°, 1° and 0.5° slopes, slow pendulum, leaning tower: identical');
});
