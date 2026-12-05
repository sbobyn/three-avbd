// Stepping helpers for scripts that step a World and measure or time it (STE-3746, docs/FINDINGS.md 2026-12-04 "Step
// loops that never let a readback land"). World.step starts a counters readback every 10 steps; it resolves only when
// the event loop turns, and only a landed readback grows adaptive contact storage. A loop that never awaits holds every
// step that overflows (contactOverflowGuard 'rewind'): the bodies stay as they were, but the step is counted and timed.
//
//   advance(worlds, n)            step in lockstep, waiting for the GPU every 10 steps
//   assertFewHeld(world, opts)    the World's held steps; throws when more than a stated share of its steps were held
//   atRest(worlds, opts)          step on until at rest (every dynamic body, or all but a stated share, under a speed)
import { B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { World } from '../src/lib/index.ts';

/**
 * Step the Worlds in lockstep `n` times, waiting for the GPU every `every` steps (and after the last): the World's
 * counters readback (every 10 steps) then lands, so contact storage grows and no step stays held waiting for it.
 */
export async function advance(worlds: World | readonly World[], n: number, every = 10): Promise<void> {
  const list = Array.isArray(worlds) ? worlds : [worlds as World];
  if (list.length === 0) return;
  const queue = list[0].device.queue;
  for (let i = 1; i <= n; i++) {
    for (const w of list) w.step();
    if (i % every === 0) await queue.onSubmittedWorkDone();
  }
  await queue.onSubmittedWorkDone();
}

export interface Held {
  /** Steps held since the World was created (0 on storage that never holds: fixed storage counts, null there). */
  held: number;
  /** The step the counters were read at. */
  step: number;
}

/**
 * Read the World's counters now and return its held steps; throw when more than `share` of its steps were held (the
 * error names `label`, the count and the step). `share` is stated by the caller before its run.
 */
export async function assertFewHeld(world: World, { share = 0.01, label = 'World' }: { share?: number; label?: string } = {}): Promise<Held> {
  const s = await world.readContactStorage();
  const held = s.heldSteps ?? 0;
  if (held > share * s.step) throw new Error(`${label}: ${held} of ${s.step} steps held, more than ${100 * share}% (its measurements include held steps)`);
  return { held, step: s.step };
}

export interface Moving {
  /** Dynamic bodies at or over the speed. */
  count: number;
  /** Dynamic bodies. */
  bodies: number;
  /** The fastest dynamic body's speed (m/s). */
  fastest: number;
}

/** Dynamic bodies (mass above 0) at or over `speed` (m/s), from the World's body records. */
export async function moving(world: World, speed: number): Promise<Moving> {
  const b = await world.solver.readBodies();
  let count = 0, bodies = 0, fastest = 0;
  for (let i = 0; i < b.length / BODY_FLOATS; i++) {
    const o = i * BODY_FLOATS;
    if (!(b[o + B_SIZE + 3] > 0)) continue;
    const v = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]);
    bodies++;
    if (v >= speed) count++;
    fastest = Math.max(fastest, v);
  }
  return { count, bodies, fastest };
}

export interface AtRestOptions {
  /** At rest: under this speed (m/s; default 5 cm/s). */
  speed?: number;
  /** The share of dynamic bodies allowed at or over `speed` (default 0: every body under it). */
  share?: number;
  /** Step to at least this step first (default 0). */
  least?: number;
  /** Fail when not at rest by this step (default 6,000). */
  most?: number;
  /** Steps between checks (default 300). */
  check?: number;
  /** Named in the error when not at rest. */
  label?: string;
  /** Called at every check with the step and each World's moving bodies (for a verbose log). */
  onCheck?: (step: number, moving: Moving[]) => void;
}

/**
 * Step the Worlds in lockstep (advance) to at least `least`, then on in `check`-step blocks until every World is at
 * rest; returns the step reached and each World's moving bodies then. Throws when not at rest by `most`. The step
 * count is the first World's.
 */
export async function atRest(worlds: readonly World[], { speed = 0.05, share = 0, least = 0, most = 6000, check = 300, label = 'World', onCheck }: AtRestOptions = {}): Promise<{ step: number; moving: Moving[] }> {
  let at = worlds[0].stepCount;
  if (at < least) {
    await advance(worlds, least - at);
    at = least;
  }
  for (;;) {
    const m = await Promise.all(worlds.map((w) => moving(w, speed)));
    onCheck?.(at, m);
    if (m.every((x) => x.count <= share * x.bodies)) return { step: at, moving: m };
    if (at >= most) throw new Error(`${label}: not at rest by step ${at} (${m.map((x) => `${x.count} of ${x.bodies} at or over ${speed} m/s, fastest ${x.fastest.toFixed(3)}`).join('; ')})`);
    await advance(worlds, check);
    at += check;
  }
}
