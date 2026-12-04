// The flag field's scene (examples/flag-field-scene.ts) through the public World API, headless on Dawn:
// flags with aerodynamic triangles on poles in gusty wind (STE-3653 D3-5). The page itself has not been
// seen in a browser; this runs the same World setup (worldOptions, buildFlagField) and nothing it draws.
// Near the origin (the largest field is 64 m across; STE-3701 covers f32 far from it).
//
// Bounds stated before measuring:
// - At the page's starting count and wind, 10 s: every particle finite at every read (every 0.5 s), no
//   overflow, the largest stretch-edge strain at most 3% (the 2% limit plus tests-gpu/aero.gpu.test.ts's
//   1% allowance), and the flags blown downwind: from 2 s, the mean over flags of each flag's centroid
//   from its pole along the wind's heading at least 0.36 m (0.8 of the 0.48 m it starts at). Read after
//   the first run: this bound is weak. A flag pinned along its whole hoist is stiff in its own plane and
//   droops only by folding out of it, so the flags held 0.479 m at every wind and count; the wind's
//   effect is shown against a still-air control in tests-gpu/aero.gpu.test.ts, not here.
// - The same count at the wind slider's largest (20 m/s), 5 s: finite, no overflow, strain at most 3%.
// - At the count slider's largest, 2 s: finite, no overflow, strain at most 3%.
// Step time is reported (M4 Max, wall clock, shared GPU), not bounded.

import assert from 'node:assert/strict';
import { buildFlagField, COUNTS, FLAG, type FlagField, WIND, windVelocity, worldOptions } from '../examples/flag-field-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10; // steps submitted between waits for the GPU
const TIMED = 120; // the last steps, timed

function worstStrain(field: FlagField): number {
  const { cloth } = field;
  const p = cloth.set.positions;
  const e = cloth.topology.edges;
  const r = cloth.topology.positions;
  let worst = 0;
  for (let k = 0; k < e.length; k += 2) {
    const [a, b] = [e[k], e[k + 1]];
    const now = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
    const rest = Math.hypot(r[3 * a] - r[3 * b], r[3 * a + 1] - r[3 * b + 1], r[3 * a + 2] - r[3 * b + 2]);
    worst = Math.max(worst, now / rest - 1);
  }
  return worst;
}

/** The mean over flags of each flag's centroid from its pole, along the wind's heading (m). */
function downwind(field: FlagField): number {
  const p = field.cloth.set.positions;
  const map = field.cloth.topology.renderToParticle;
  const w = windVelocity(1);
  const per = FLAG.nx * FLAG.ny;
  let sum = 0;
  field.poles.forEach((pole, f) => {
    let along = 0;
    for (let v = f * per; v < (f + 1) * per; v++) {
      const q = map[v];
      along += (p[3 * q] - pole[0]) * w[0] + (p[3 * q + 2] - pole[2]) * w[2];
    }
    sum += along / per;
  });
  return sum / field.poles.length;
}

async function run(device: GPUDevice, count: number, seconds: number, speed: number) {
  const world = await World.create({ device, ...worldOptions(count) });
  try {
    const field = buildFlagField(world, count, speed);
    const steps = Math.round(seconds / world.dt);
    const read = Math.round(0.5 / world.dt);
    let worst = 0;
    let blown = Infinity;
    let finite = true;
    let timed = 0;
    for (let step = 1; step <= steps; step++) {
      if (step === steps - TIMED + 1) {
        await device.queue.onSubmittedWorkDone();
        timed = -performance.now();
      }
      world.step();
      if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      if (step === steps) timed += performance.now();
      if (step % read === 0) {
        await world.read();
        finite &&= field.cloth.set.positions.every(Number.isFinite);
        worst = Math.max(worst, worstStrain(field));
        if (step * world.dt >= 2) blown = Math.min(blown, downwind(field));
      }
    }
    const counters = await world.solver.readCounters();
    assert.equal(world.error, null);
    return { field, finite, worst, blown, ms: timed / TIMED, overflow: counters.overflow };
  } finally {
    world.destroy();
  }
}

gpuTest(`flag field: ${COUNTS.start} flags (the page's start) and ${COUNTS.max.toLocaleString('en-US')} (its largest) in gusty wind stay finite, blow downwind, and hold their strain limit`, async (device) => {
  for (const [count, seconds, speed] of [[COUNTS.start, 10, WIND.speed], [COUNTS.start, 5, WIND.max], [COUNTS.max, 2, WIND.speed]] as const) {
    const s = await run(device, count, seconds, speed);
    const { particles, triangles } = s.field.counts;
    console.log(`flag field ${count} flags (${particles.toLocaleString('en-US')} particles, ${triangles.toLocaleString('en-US')} aero triangles), wind ${speed} m/s, ${seconds} s: finite ${s.finite}, overflow ${s.overflow}, largest edge strain ${(100 * s.worst).toFixed(2)}%, mean centroid ${s.blown.toFixed(3)} m downwind from 2 s, ${s.ms.toFixed(2)} ms a step over the last ${TIMED} (with a wait for the GPU every ${AWAIT})`);
    assert.ok(s.finite, `${count} at ${speed} m/s: finite`);
    assert.equal(s.overflow, 0, `${count} at ${speed} m/s: overflow`);
    assert.ok(s.worst <= 0.03, `${count} at ${speed} m/s: strain ${s.worst}`);
    if (count === COUNTS.start && speed === WIND.speed) assert.ok(s.blown >= 0.36, `blown downwind: ${s.blown}`);
  }
});
