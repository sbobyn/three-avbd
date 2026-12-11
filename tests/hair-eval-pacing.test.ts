import assert from 'node:assert/strict';
import { test } from 'node:test';
import { StepPacer } from '../examples/hair-eval-pacing.ts';

// The hair viewer's step pacing (examples/hair-eval-pacing.ts) against a modelled display and GPU. No graphics context.
//
// The model: frames every 1000 / hz ms. The GPU runs submitted steps in order, `stepMs` each, and the page learns that
// a frame's steps finished on the first frame at least `latencyMs` after they did (the callback's way back). Speed is
// simulated time over wall time for 20 s.
//
// Bounds, written before the first run (2026-12-10):
// - the loop as it was (`before`, copied from examples/hair-eval.ts at 7da34989) at 120 Hz with the browser's B small
//   step, 6.31 ms: ×0.50 ± 0.03 (the browser showed ×0.51), and side by side (3.11 + 6.31 ms): ×0.50 ± 0.03 (×0.48);
// - the pacer on the same two: at least ×0.97, and at least ×0.85 side by side (9.42 ms a step is over one 8.33 ms
//   frame, so ×0.88 is all that GPU can give);
// - the pacer never has more than maxInFlight frames of steps unfinished, and with a GPU slower than real time the
//   speed is the GPU's, within 5%.
//
// One bound missed on the first run and was restated. With the model's first latency, 1 ms, the loop as it was ran B
// small alone at ×1.000: 6.31 + 1 ms lands before the next 8.33 ms frame. The browser's ×0.51 says the callback came
// after the next frame there, so more than 2.02 ms after the steps finished; the model now uses 3 ms. Nothing else
// changed, and the pacer's bounds were met at both latencies.

const DT = 1 / 120;

interface Policy { frame(seconds: number): number; submitted(): void; landed(): void; readonly inFlight: number }

/** The page's loop before the pacer: steps only when nothing is in flight, and time counted only on those frames. */
function before(): Policy {
  let owed = 0, flights = 0;
  return {
    frame(seconds) {
      if (flights > 0) return 0;
      owed = Math.min(owed + seconds, 2 * DT);
      const steps = Math.min(2, Math.floor(owed / DT + 1e-9));
      owed -= steps * DT;
      return steps;
    },
    submitted() { flights++; },
    landed() { flights--; },
    get inFlight() { return flights; },
  };
}

function simulate(policy: Policy, hz: number, stepMs: number, latencyMs = 3, seconds = 20) {
  const frameMs = 1000 / hz;
  const landing: number[] = [];
  let gpuFree = 0, steps = 0, deepest = 0;
  const frames = Math.round(seconds * hz);
  for (let f = 0; f < frames; f++) {
    const now = f * frameMs;
    while (landing.length && landing[0] <= now) { landing.shift(); policy.landed(); }
    const n = policy.frame(f === 0 ? 0 : frameMs / 1000);
    if (n > 0) {
      gpuFree = Math.max(gpuFree, now) + n * stepMs;
      landing.push(gpuFree + latencyMs);
      policy.submitted();
      steps += n;
    }
    deepest = Math.max(deepest, policy.inFlight);
  }
  return { speed: (steps * DT) / seconds, deepest };
}

const pacer = () => new StepPacer({ dt: DT, maxSteps: 2, maxInFlight: 2 });

test('the loop as it was runs B small at half speed on a 120 Hz display', () => {
  const alone = simulate(before(), 120, 6.31).speed, both = simulate(before(), 120, 3.11 + 6.31).speed;
  assert.ok(Math.abs(alone - 0.5) <= 0.03, `B small alone ×${alone.toFixed(3)}`);
  assert.ok(Math.abs(both - 0.5) <= 0.03, `side by side ×${both.toFixed(3)}`);
});

test('the pacer runs the same steps in real time, or as fast as the GPU allows', () => {
  const alone = simulate(pacer(), 120, 6.31), both = simulate(pacer(), 120, 3.11 + 6.31);
  assert.ok(alone.speed >= 0.97, `B small alone ×${alone.speed.toFixed(3)}`);
  assert.ok(both.speed >= 0.85, `side by side ×${both.speed.toFixed(3)}`);
  assert.ok(alone.deepest <= 2 && both.deepest <= 2);
});

test('the pacer holds real time at 60 Hz and 120 Hz for steps that fit, and never runs ahead', () => {
  for (const hz of [60, 120]) for (const stepMs of [0.5, 2.3, 4.3, 6.31, 7.9]) for (const latencyMs of [0.2, 1, 4]) {
    const { speed, deepest } = simulate(pacer(), hz, stepMs, latencyMs);
    assert.ok(speed <= 1 + 1e-9, `${hz} Hz, ${stepMs} ms: ×${speed.toFixed(3)} is ahead of real time`);
    assert.ok(speed >= 0.97, `${hz} Hz, ${stepMs} ms step, ${latencyMs} ms latency: ×${speed.toFixed(3)}`);
    assert.ok(deepest <= 2);
  }
});

test('a GPU slower than real time gives slow motion at its own rate, with a bounded queue', () => {
  for (const hz of [60, 120]) for (const stepMs of [10, 14, 25, 60]) {
    const { speed, deepest } = simulate(pacer(), hz, stepMs);
    const gpu = 1000 * DT / stepMs;
    assert.ok(Math.abs(speed / gpu - 1) <= 0.05, `${hz} Hz, ${stepMs} ms: ×${speed.toFixed(3)} against the GPU's ×${gpu.toFixed(3)}`);
    assert.ok(deepest <= 2, `${deepest} frames of steps in flight`);
  }
});

test('held frames still count their time; reset and refund', () => {
  const p = pacer();
  assert.equal(p.frame(DT, true), 0);
  assert.equal(p.frame(DT), 2, 'the held frame is made up');
  p.refund(1);
  assert.equal(p.frame(0), 1);
  p.submitted(); p.submitted();
  assert.equal(p.frame(1), 0, 'two frames of steps in flight');
  p.landed();
  assert.equal(p.frame(0), 2, 'time owed is capped at maxSteps');
  p.reset();
  assert.equal(p.inFlight, 0);
  assert.equal(p.frame(0), 0);
});
