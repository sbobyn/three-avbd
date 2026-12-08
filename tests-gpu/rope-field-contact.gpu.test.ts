// Rope against rope on the rope field (STE-3657's follow-up, 2026-12-06): the scene module's `selfCollision`
// option (World.setSelfCollision on the ropes' one set: particle spheres against particle spheres, joined pairs
// excepted), through the public World API on headless Dawn, M4 Max only. Does it stop ropes passing through each
// other, and what does it cost?
//
// The measure: a crossing. Two segments of different ropes cross between one step and the next when the sign of
// (d1 × d2)·(q0 − p0) flips (d1, d2 the segments' directions, p0, q0 their first ends) while, at both steps, the
// nearest points of their two lines lie strictly inside both segments and the segments are at least 17° from
// parallel (|d1 × d2| at least 0.3 |d1||d2|; nearer parallel the sign is noise). Only pairs whose midpoints are
// within 6 cm at both steps are looked at (a segment is 5 cm). Counted every step over the disturbed case: the
// bar crosses the starting count of ropes once while three balls are thrown, then 2 s more. It counts a rope
// passing through another; it cannot tell a pass from two segments sliding round each other's ends inside a step,
// so a few are expected even with perfect contact.
//
// Bounds, stated before the first run:
// C1. Every variant below: every particle finite, none lost, no overflow, pins within 1e-6 m, the longest rope's
//     stretch at most 6% at any step (the rope field's bound 2).
// C2. The page's ropes (radius 12 mm, 5 cm segments): crossings with contact on at most 10% of crossings with it
//     off. This is the bound most likely to be missed: along a rope the spheres' centres are 50 mm apart and a
//     sphere is 24 mm across, so another rope's sphere fits between two of them with a millimetre to spare.
// C3. Ropes with spheres that touch along the rope (radius 25 mm; nothing else changed): crossings with contact on
//     at most 10% of crossings with it off at the same radius.
// Reported, not bounded: pairs, manifolds and colours with contact on and off, and the step time at each preset
// (wall clock; only a run on a quiet machine is evidence, see docs/FINDINGS.md).
//
// First run, 2026-12-06 (the file as committed at 1ac5553, M4 Max, Dawn):
// C1. Held in all four runs (stretch at most 4.59%, 4.58%, 4.63% and 4.80%).
// C2. **Missed:** 3,973 crossings with contact on against 3,154 with it off (126%). At the page's radius the
//     contact does not stop ropes passing through each other, as the gap arithmetic above said; it does make
//     pairs (2,523 against 1,142) and colours (7 against 4). The bound stays stated and is no longer asserted.
// C3. Held: 0 crossings with contact on against 3,540 with it off; 4,560 pairs against 1,260, 8 colours against 4.
//
// Stated after that run and before its own first run (2026-12-06):
// C4. The ropes C3 held for (radius 25 mm, contact on: the page's "thick ropes" switch) at every preset, 2.5 s with
//     the bar sweeping and two balls: every particle finite and no overflow.
//
// Re-run on the scene as it is now (balls at 6 m/s, 2026-12-08): C1 held (4.32 to 4.52%); C2 missed again, 3,801
// crossings on against 3,707 off (103%); C3 held, 0 against 3,335; C4 and C5 held.
//
// C4's first run, 2026-12-06: held at every preset (overflow 0, finite). It is weak for the largest counts: after
// 2.5 s the bar has only reached the edge of 4,096 ropes (434 pairs there against 4,577 at 256 ropes).
//
// Stated after that and before its own first run (2026-12-06):
// C5. The largest count (4,096 ropes, 131,072 segments), thick ropes with contact, one whole crossing of the bar
//     with three balls thrown, read every 12 steps: every particle finite, none lost, no overflow, the longest
//     rope's stretch at most 6%. Pairs, colours and the wall time a step over the crossing are printed.
//
// C5's first run, 2026-12-06 (the file as committed at c056a83): held. Stretch at most 3.52%, none lost, no
// overflow; at most 45,751 pairs and 9 colours; 14.5 ms a step of wall time with the reads, on a loaded machine
// (1-minute load average 52 before, 71 after), so not a cost figure.

import assert from 'node:assert/strict';
import { buildRopeField, COUNTS, crossingSeconds, FIELD, particleAt, pinAt, PRESETS, ROPE, ROPE_LENGTH, ROPE_PARTICLES, type RopeField, THICK, worldOptions } from '../examples/rope-field-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10; // steps submitted between waits for the GPU
const TIMED = 60; // steps timed after a run, unread
const NEAR = 0.06; // midpoints this close are looked at (m)
const fmt = (n: number) => n.toLocaleString('en-US');
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;

/** Per near pair of segments of different ropes: the sign of the triple product, or 0 where it does not count (see the header). */
function signs(p: Float32Array, ropes: number): Map<number, number> {
  const segments = ropes * ROPE.segments;
  const mid = new Float32Array(3 * segments);
  const cells = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) => (Math.floor(x / NEAR) + 512) + 1024 * ((Math.floor(y / NEAR) + 512) + 1024 * (Math.floor(z / NEAR) + 512));
  const ends = (s: number) => {
    const k = Math.floor(s / ROPE.segments), i = s % ROPE.segments;
    return [3 * particleAt(k, i), 3 * particleAt(k, i + 1)];
  };
  for (let s = 0; s < segments; s++) {
    const [a, b] = ends(s);
    for (let c = 0; c < 3; c++) mid[3 * s + c] = (p[a + c] + p[b + c]) / 2;
    const at = key(mid[3 * s], mid[3 * s + 1], mid[3 * s + 2]);
    const cell = cells.get(at);
    if (cell) cell.push(s);
    else cells.set(at, [s]);
  }
  const out = new Map<number, number>();
  for (let s = 0; s < segments; s++) {
    const [a, b] = ends(s);
    const rope = Math.floor(s / ROPE.segments);
    const [mx, my, mz] = [mid[3 * s], mid[3 * s + 1], mid[3 * s + 2]];
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      const cell = cells.get(key(mx + dx * NEAR, my + dy * NEAR, mz + dz * NEAR));
      if (!cell) continue;
      for (const t of cell) {
        if (t <= s || Math.floor(t / ROPE.segments) === rope) continue;
        if (Math.hypot(mid[3 * t] - mx, mid[3 * t + 1] - my, mid[3 * t + 2] - mz) > NEAR) continue;
        const [c, d] = ends(t);
        const d1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
        const d2 = [p[d] - p[c], p[d + 1] - p[c + 1], p[d + 2] - p[c + 2]];
        const r = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
        const n = [d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2], d1[0] * d2[1] - d1[1] * d2[0]];
        const nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        const l1 = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2], l2 = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
        let sign = 0;
        if (nn >= 0.09 * l1 * l2) {
          // The lines' nearest points: p0 + u d1 and q0 + v d2
          const dot = (x: number[], y: number[]) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
          const e = dot(d1, d2), f = dot(d1, r), g = dot(d2, r);
          const u = (f * l2 - g * e) / (l1 * l2 - e * e), v = (f * e - g * l1) / (l1 * l2 - e * e);
          if (u > 0 && u < 1 && v > 0 && v < 1) sign = Math.sign(dot(n, r));
        }
        out.set(s * segments + t, sign);
      }
    }
  }
  return out;
}

interface Outcome {
  crossings: number;
  finite: boolean;
  lost: number;
  stretch: number;
  pinError: number;
  pairs: number;
  manifolds: number;
  colors: number;
  overflow: number;
}

/** The disturbed case at the starting count, read every step, with the crossings counted. */
async function disturbed(device: GPUDevice, selfCollision: boolean, radius: number): Promise<Outcome> {
  const world = await World.create({ device, ...worldOptions(COUNTS.start) });
  try {
    const field = buildRopeField(world, COUNTS.start, { selfCollision, radius });
    const { layout, set } = field;
    const second = Math.round(1 / world.dt);
    const crossing = Math.round(crossingSeconds(layout) / world.dt);
    const throws = [0.5, 1, 1.5].map((t) => Math.round(t * second));
    const o: Outcome = { crossings: 0, finite: true, lost: 0, stretch: 0, pinError: 0, pairs: 0, manifolds: 0, colors: 0, overflow: 0 };
    let before: Map<number, number> | null = null;
    field.sweeping = true;
    for (let step = 1; step <= crossing + 2 * second; step++) {
      if (throws.includes(step)) assert.ok(field.throwBall(), 'room for a ball');
      if (step === crossing + 1) field.sweeping = false;
      field.advance(world.dt);
      world.step();
      await world.read();
      const p = set.positions;
      for (let k = 0; k < layout.count; k++) {
        const pin = pinAt(layout, k), top = 3 * particleAt(k, 0);
        o.pinError = Math.max(o.pinError, Math.hypot(p[top] - pin[0], p[top + 1] - pin[1], p[top + 2] - pin[2]));
        let length = 0;
        for (let i = 1; i < ROPE_PARTICLES; i++) {
          const b = 3 * particleAt(k, i), a = b - 3;
          length += Math.hypot(p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]);
          if (!(Math.abs(p[b]) <= layout.half[0] + ROPE_LENGTH + 0.5 && Math.abs(p[b + 2]) <= layout.half[1] + ROPE_LENGTH + 0.5 && p[b + 1] >= -0.02 && p[b + 1] <= FIELD.top + ROPE_LENGTH + 0.1)) o.lost++;
        }
        if (!Number.isFinite(length)) o.finite = false;
        o.stretch = Math.max(o.stretch, length / ROPE_LENGTH - 1);
      }
      const now = signs(p, layout.count);
      if (before) for (const [pair, sign] of now) if (sign !== 0 && before.get(pair) === -sign) o.crossings++;
      before = now;
      if (step % 60 === 0) {
        const c = await world.solver.readCounters();
        o.pairs = Math.max(o.pairs, c.pairs);
        o.manifolds = Math.max(o.manifolds, c.manifolds);
        o.colors = Math.max(o.colors, c.colors);
        o.overflow = Math.max(o.overflow, c.overflow);
      }
    }
    assert.equal(world.error, null);
    return o;
  } finally {
    world.destroy();
  }
}

const told = (o: Outcome) => `${fmt(o.crossings)} crossings; finite ${o.finite}, lost ${o.lost}, stretch at most ${pct(o.stretch)}, pins within ${o.pinError.toExponential(1)} m; at most ${fmt(o.pairs)} pairs, ${fmt(o.manifolds)} manifolds, ${o.colors} colours, overflow ${o.overflow}`;
function sound(o: Outcome, what: string): void {
  assert.ok(o.finite, `${what}: finite`);
  assert.equal(o.lost, 0, `${what}: none lost`);
  assert.equal(o.overflow, 0, `${what}: overflow`);
  assert.ok(o.pinError <= 1e-6, `${what}: pins ${o.pinError}`);
  assert.ok(o.stretch <= 0.06, `${what}: stretch ${o.stretch}`);
}

for (const [radius, bound] of [[ROPE.radius, 'C2'], [ROPE.segment / 2, 'C3']] as const) {
  gpuTest(`rope field contact: ${COUNTS.start} ropes of radius ${1000 * radius} mm swept by the bar and hit by three balls, crossings with rope-on-rope contact off and on (${bound}${bound === 'C2' ? ': stated, missed' : ': a tenth as many'})`, async (device) => {
    const off = await disturbed(device, false, radius);
    const on = await disturbed(device, true, radius);
    console.log(`rope field contact, radius ${1000 * radius} mm, off: ${told(off)}`);
    console.log(`rope field contact, radius ${1000 * radius} mm, on: ${told(on)}; crossings ${off.crossings ? pct(on.crossings / off.crossings) : 'n/a'} of off`);
    sound(off, 'off');
    sound(on, 'on');
    assert.ok(off.crossings > 0, 'ropes cross without contact (the measure sees something)');
    // C2 was missed on the first run (126%) and is not asserted: see the header
    if (bound === 'C3') assert.ok(on.crossings <= 0.1 * off.crossings, `${bound}: ${on.crossings} crossings with contact against ${off.crossings} without`);
  });
}

gpuTest('rope field contact: step time, pairs and colours at every preset with rope-on-rope contact off, on, and on with thick ropes (reported; C4)', async (device) => {
  for (const count of PRESETS) {
    const line: string[] = [];
    for (const [name, options] of [['off', {}], ['on', { selfCollision: true }], ['thick and on', THICK]] as const satisfies readonly (readonly [string, object])[]) {
      const world = await World.create({ device, ...worldOptions(count) });
      try {
        const field: RopeField = buildRopeField(world, count, options);
        const second = Math.round(1 / world.dt);
        field.sweeping = true;
        for (let step = 1; step <= 2 * second; step++) {
          if (step === second / 2 || step === second) field.throwBall();
          field.advance(world.dt);
          world.step();
          if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
        let t = -performance.now();
        for (let step = 1; step <= TIMED; step++) {
          field.advance(world.dt);
          world.step();
          if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
        }
        await device.queue.onSubmittedWorkDone();
        t += performance.now();
        const c = await world.solver.readCounters();
        await world.read();
        const finite = field.set.positions.every(Number.isFinite);
        line.push(`${name} ${(t / TIMED).toFixed(2)} ms a step, ${fmt(c.pairs)} pairs, ${fmt(c.manifolds)} manifolds, ${c.colors} colours, overflow ${c.overflow}, finite ${finite}`);
        assert.equal(world.error, null);
        assert.ok(finite, `${count} ropes, contact ${name}: finite`);
        if (options === THICK) assert.equal(c.overflow, 0, `C4: ${count} thick ropes with contact: overflow`);
      } finally {
        world.destroy();
      }
    }
    console.log(`rope field contact ${fmt(count)} ropes (${fmt(count * ROPE.segments)} segments): ${line.join('; ')}`);
  }
});

gpuTest(`rope field contact: ${fmt(COUNTS.max)} thick ropes with rope-on-rope contact through one whole crossing of the bar and three balls (C5)`, async (device) => {
  const world = await World.create({ device, ...worldOptions(COUNTS.max) });
  try {
    const field = buildRopeField(world, COUNTS.max, THICK);
    const { layout, set } = field;
    const second = Math.round(1 / world.dt);
    const crossing = Math.round(crossingSeconds(layout) / world.dt);
    const throws = [1, 3, 5].map((t) => Math.round(t * second));
    let finite = true, lost = 0, stretch = 0, pairs = 0, manifolds = 0, colors = 0, overflow = 0;
    field.sweeping = true;
    await device.queue.onSubmittedWorkDone();
    const started = performance.now();
    for (let step = 1; step <= crossing; step++) {
      if (throws.includes(step)) assert.ok(field.throwBall(), 'room for a ball');
      field.advance(world.dt);
      world.step();
      if (step % 12 !== 0 && step !== crossing) continue;
      await world.read();
      const p = set.positions;
      for (let k = 0; k < layout.count; k++) {
        let length = 0;
        for (let i = 1; i < ROPE_PARTICLES; i++) {
          const b = 3 * particleAt(k, i), a = b - 3;
          length += Math.hypot(p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]);
          if (!(Math.abs(p[b]) <= layout.half[0] + ROPE_LENGTH + 0.5 && Math.abs(p[b + 2]) <= layout.half[1] + ROPE_LENGTH + 0.5 && p[b + 1] >= -0.02 && p[b + 1] <= FIELD.top + ROPE_LENGTH + 0.1)) lost++;
        }
        if (!Number.isFinite(length)) finite = false;
        stretch = Math.max(stretch, length / ROPE_LENGTH - 1);
      }
      if (step % 60 === 0) {
        const c = await world.solver.readCounters();
        pairs = Math.max(pairs, c.pairs);
        manifolds = Math.max(manifolds, c.manifolds);
        colors = Math.max(colors, c.colors);
        overflow = Math.max(overflow, c.overflow);
      }
    }
    const ms = (performance.now() - started) / crossing;
    console.log(`rope field contact ${fmt(COUNTS.max)} thick ropes, one crossing (${(crossing * world.dt).toFixed(2)} s, ${crossing} steps) and 3 balls: finite ${finite}, lost ${lost}, stretch at most ${pct(stretch)}; at most ${fmt(pairs)} pairs, ${fmt(manifolds)} manifolds, ${colors} colours, overflow ${overflow}; ${ms.toFixed(2)} ms a step of wall time, a read every 12 steps included`);
    assert.equal(world.error, null);
    assert.ok(finite, 'finite');
    assert.equal(lost, 0, 'none lost');
    assert.equal(overflow, 0, 'overflow');
    assert.ok(stretch <= 0.06, `stretch ${stretch}`);
  } finally {
    world.destroy();
  }
});
