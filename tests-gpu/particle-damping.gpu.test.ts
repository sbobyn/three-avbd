// Particle velocity damping (STE-3657, docs/RODS_DESIGN.md §6 decision 8; `addParticles({ damping })`,
// `ParticleSet.damping`) on a real device, through World. The rate is a body's linear damping rate
// (BodyOptions.damping.linear) written for the set's slots: the same aux record and shader lines, so no shader is
// new or changed. Behaviour only, headless Dawn on the M4 Max; no timing claim.
//
// Bounds, written before the first run:
// 1. Free particles (gravity 0, nothing to touch), 2 m/s, rate 1/s, 2 s at dt 1/60 and 1/240: each speed within 1%
//    of 2·exp(−t) at every 0.5 s, and the final speeds at the two step sizes within 2% of each other (the body
//    test's tolerances, tests-gpu/damping.gpu.test.ts). An undamped set in the same World keeps 2 m/s within 1e-4.
// 2. A pendulum rope (16 segments of 5 cm, 0.05 kg/m, hard links, pinned at the top, let go straight at 30° from
//    hanging, dt 1/120, 10 iterations) at rate 0.5/s, beside the same rope undamped in the same World. The swing
//    energy is kinetic plus height above hanging straight. Linear mass-proportional damping takes each mode's
//    energy down as exp(−rate·t) over whole swings, so the damped rope's energy over the undamped rope's (which
//    carries the step's own losses) is exp(−0.5 t): within 20% of it at 2, 4 and 6 s (the ripple inside a swing
//    is about rate/2ω, 6%, and the two ropes drift out of phase).
// 3. Rate 0 is the World without the option, bit for bit: a rope added with `damping: 0`, one added without the
//    option, and one whose rate was set to 0.5 and back to 0 before the first step, each in its own World
//    (clashFallback 'serial', as the repeatable-run paths), hold identical particle records after 240 steps. A
//    pinned particle of a damped set does not move.
// 4. Setter and slot reuse: a free set at 2 m/s, undamped for 0.5 s (speed within 1e-4), then rate 1 for 1 s
//    (within 1% of 2·exp(−1)); removed, and a set added in its slots without the option keeps 2 m/s within 1e-4
//    over 1 s.
// 5. The rope-field case that missed its rest bound without damping (PR #398, tests-gpu/rope-field.gpu.test.ts
//    bound 2: fastest particle 3.07 m/s 8 s after the bar parks, against 0.5): the same scene (256 ropes of 32
//    segments, the bar swept across once, three balls thrown) with `damping: 1` on the ropes. Fastest particle at
//    most 0.5 m/s 8 s after the bar parks; nothing non-finite; none lost. The scene's numbers are copied from
//    examples/rope-field-scene.ts on that branch, which is not on main yet; when both are, this case should
//    build the scene module instead.
//
// First run, 2026-12-06 (the file as committed at df98d2b, M4 Max, Dawn):
// 1. Held: within 0.004% of 2·exp(−t) at every sample at both step sizes; undamped 1.999998 and 1.999969 m/s.
// 2. Held at 2 s (0.348 against 0.368) and 4 s (0.117 against 0.135). **Missed at 6 s:** the damped rope's energy
//    read −0.038 mJ, a ratio of −0.005 against 0.050. The measure's zero is wrong, not the decay: the hard links
//    sag a little under the rope's weight, so a rope at rest reads below "hanging straight at rest length", by
//    about the 0.4 mJ the damped rope has left at 6 s. (The undamped rope lost energy too, 22.2 to 8.4 mJ in 6 s:
//    the step's own damping.) The 6 s bound stays stated and is no longer asserted; 2b replaces the zero.
// 3. Held. 4. Held.
// 5. **Missed:** 1.252, 0.419 and 1.985 m/s at 2, 4 and 8 s (undamped: 3.373, 3.471, 3.067). A second by second
//    look (not kept as a test) shows why it rises again. The swing is gone: no particle over 0.5 m/s from 4 to
//    6 s, fastest 0.13 m/s at 6 s, root mean square 0.03 m/s. Then ropes of the last two columns, which the bar
//    carried off and parked with (it parks 0.68 m from the last column, inside a rope's reach), slide off it one
//    after another between 7 and 9 s and fall at about 2 m/s. Undamped they are lost in the swinging. At 3/s the
//    same happens (1.42 m/s at 8 s). So the bound as stated cannot be met by damping in this scene: the bar's
//    parking place is the scene's fault, reported to PR #398. The bound stays stated and is no longer asserted;
//    5b moves the bar out of reach.
//
// Stated after that run and before their own first run (2026-12-06):
// 2b. As 2, with the energy's zero taken from a third rope of the same build hung straight down in the same World
//     and never disturbed (its heights at each sample): the ratio within 20% of exp(−0.5 t) at 2, 4 and 6 s.
// 5b. As 5, but after its crossing the bar moves on 1.2 m in 1 s (to 1.88 m from the last column, 2.2 m from its
//     pins: past a rope's reach) so no rope can stay on it. Fastest particle at most 0.5 m/s 8 s after the bar
//     stops, with damping 1/s. The same run undamped is printed beside it, not bounded.
//
// Their first run, 2026-12-06 (the file as committed at 829ac2e):
// 2b. Held: 0.371, 0.154 and 0.053 against 0.368, 0.135 and 0.050 (1%, 14% and 6% off).
// 5b. Held: 0.770, 0.254 and 0.045 m/s at 2, 4 and 8 s. Undamped, the same run: 3.371, 3.494, 3.074 m/s.

import assert from 'node:assert/strict';
import { World, type Body, type ParticleSet, type Quat, type Vec3 } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const speed = (v: ArrayLike<number>, i = 0) => Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
function within(actual: number, expected: number, relative: number, what: string): void {
  assert.ok(Math.abs(actual - expected) <= Math.abs(expected) * relative, `${what}: ${actual} vs ${expected} (relative tolerance ${relative})`);
}
async function run(world: World, seconds: number): Promise<void> {
  const steps = Math.round(seconds / world.dt);
  for (let k = 0; k < steps; k++) world.step();
  await world.read();
}

gpuTest('particle damping: a free particle\'s speed decays as exp(-rate t) at two step sizes; an undamped set beside it keeps its speed', async (device) => {
  const final: number[] = [];
  for (const dt of [1 / 60, 1 / 240]) {
    const world = await World.create({ device, maxBodies: 4, maxParticles: 64, gravity: [0, 0, 0], dt });
    try {
      const damped = world.addParticles({ positions: [0, 0, 0, 0, 5, 0], velocities: [2, 0, 0, 0, 0, 2], radius: 0.05, damping: 1 })!;
      const free = world.addParticles({ positions: [0, 10, 0], velocities: [2, 0, 0], radius: 0.05 })!;
      assert.equal(damped.damping, 1);
      assert.equal(free.damping, 0);
      const seen: string[] = [];
      for (let t = 0.5; t <= 2; t += 0.5) {
        await run(world, 0.5);
        const v = damped.velocities;
        for (const i of [0, 1]) within(speed(v, i), 2 * Math.exp(-t), 0.01, `dt 1/${Math.round(1 / dt)}, particle ${i}, t ${t}`);
        within(speed(free.velocities), 2, 1e-4, `dt 1/${Math.round(1 / dt)}, undamped, t ${t}`);
        seen.push(`${t} s ${speed(v).toFixed(5)} (${(2 * Math.exp(-t)).toFixed(5)})`);
      }
      final.push(speed(damped.velocities));
      console.log(`particle damping free decay, dt 1/${Math.round(1 / dt)}, rate 1/s: ${seen.join(', ')}; undamped ${speed(free.velocities).toFixed(6)} m/s`);
      assert.equal(world.error, null);
    } finally {
      world.destroy();
    }
  }
  within(final[0], final[1], 0.02, 'final speeds at dt 1/60 and 1/240');
});

const SEGMENTS = 16, SEGMENT = 0.05, MASS = 0.05 * SEGMENT, G = 9.81;

/** A rope pinned at (x, 2, 0), straight at `angle` from hanging (in the xy plane). Its particles 0..SEGMENTS, 0 the pin. */
function pendulum(world: World, x: number, angle: number, options: { damping?: number } = {}): ParticleSet {
  const positions: number[] = [], masses: number[] = [], pairs: number[] = [];
  for (let i = 0; i <= SEGMENTS; i++) {
    positions.push(x + Math.sin(angle) * i * SEGMENT, 2 - Math.cos(angle) * i * SEGMENT, 0);
    masses.push(i === 0 ? 0 : MASS);
    if (i > 0) pairs.push(i - 1, i);
  }
  const set = world.addParticles({ positions, masses, radius: 0.01, ...options })!;
  world.addDistanceConstraints(set, pairs, { stiffness: 'hard', rest: SEGMENT });
  return set;
}

/** Kinetic energy plus height above hanging (J): above straight at rest length, or above `hung`, a rope at rest. */
function swingEnergy(set: ParticleSet, hung?: ParticleSet): number {
  const p = set.positions, v = set.velocities, zero = hung?.positions;
  let e = 0;
  for (let i = 1; i <= SEGMENTS; i++) e += 0.5 * MASS * speed(v, i) ** 2 + MASS * G * (p[3 * i + 1] - (zero ? zero[3 * i + 1] : 2 - i * SEGMENT));
  return e;
}

gpuTest('particle damping: a pendulum rope\'s swing energy falls as exp(-rate t) against the same rope undamped', async (device) => {
  const RATE = 0.5;
  const world = await World.create({ device, maxBodies: 4, maxParticles: 64, gravity: [0, -G, 0], dt: 1 / 120, iterations: 10 });
  try {
    const damped = pendulum(world, 0, Math.PI / 6, { damping: RATE });
    const control = pendulum(world, 5, Math.PI / 6);
    const hung = pendulum(world, 10, 0);
    world.step();
    await world.read();
    const start = [swingEnergy(damped), swingEnergy(control)];
    const seen: string[] = [];
    const ratios: { t: number; straight: number; hung: number }[] = [];
    let at = 0;
    for (const t of [2, 4, 6]) {
      await run(world, t - at);
      at = t;
      const e = [swingEnergy(damped), swingEnergy(control)], h = [swingEnergy(damped, hung), swingEnergy(control, hung)];
      ratios.push({ t, straight: e[0] / e[1], hung: h[0] / h[1] });
      seen.push(`${t} s damped ${(h[0] * 1000).toFixed(3)} mJ, undamped ${(h[1] * 1000).toFixed(3)} mJ, ratio ${(h[0] / h[1]).toFixed(4)} (from straight at rest length: ${(e[0] * 1000).toFixed(3)}, ${(e[1] * 1000).toFixed(3)}, ${(e[0] / e[1]).toFixed(4)}; exp(-rate t) ${Math.exp(-RATE * t).toFixed(4)})`);
    }
    console.log(`particle damping pendulum rope, ${SEGMENTS} segments, rate ${RATE}/s, start ${(start[0] * 1000).toFixed(3)} and ${(start[1] * 1000).toFixed(3)} mJ, energy above a rope at rest: ${seen.join('; ')}`);
    assert.equal(world.error, null);
    // Bound 2 (zero at straight rest length): 2 and 4 s; its 6 s was missed on the first run and is not asserted (see the header)
    for (const { t, straight } of ratios.slice(0, 2)) within(straight, Math.exp(-RATE * t), 0.2, `energy ratio at ${t} s`);
    // Bound 2b (zero at a rope at rest)
    for (const { t, hung: ratio } of ratios) within(ratio, Math.exp(-RATE * t), 0.2, `energy ratio above a rope at rest at ${t} s`);
  } finally {
    world.destroy();
  }
});

gpuTest('particle damping: rate 0 is the World without the option bit for bit, and a pinned particle of a damped set stays put', async (device) => {
  const records: Float32Array[] = [];
  for (const how of ['absent', 'zero', 'set and unset'] as const) {
    const world = await World.create({ device, maxBodies: 4, maxParticles: 64, gravity: [0, -G, 0], dt: 1 / 120, iterations: 10, clashFallback: 'serial' });
    try {
      const set = pendulum(world, 0, Math.PI / 6, how === 'zero' ? { damping: 0 } : {});
      world.addBox({ position: [0, 0.9, 0], size: [0.3, 0.1, 0.3], fixed: true });
      if (how === 'set and unset') {
        set.damping = 0.5;
        set.damping = 0;
      }
      assert.equal(set.damping, 0);
      await run(world, 2);
      records.push(Float32Array.from([...set.positions, ...set.velocities]));
      assert.equal(world.error, null);
    } finally {
      world.destroy();
    }
  }
  const bits = (f: Float32Array) => Buffer.from(f.buffer).toString('hex');
  assert.ok(records[0].every(Number.isFinite), 'finite');
  assert.equal(bits(records[1]), bits(records[0]), 'damping: 0 against no option');
  assert.equal(bits(records[2]), bits(records[0]), 'set to 0.5 and back to 0 before the first step, against no option');

  const world = await World.create({ device, maxBodies: 4, maxParticles: 64, gravity: [0, -G, 0], dt: 1 / 120, iterations: 10 });
  try {
    const set = pendulum(world, 0, Math.PI / 6, { damping: 2 });
    await run(world, 1);
    const p = set.positions;
    assert.deepEqual([p[0], p[1], p[2]], [0, 2, 0], 'the pin');
  } finally {
    world.destroy();
  }
});

gpuTest('particle damping: the setter takes effect from the next step, and a removed set\'s slots start undamped', async (device) => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 64, gravity: [0, 0, 0], dt: 1 / 120 });
  try {
    const set = world.addParticles({ positions: [0, 0, 0], velocities: [2, 0, 0], radius: 0.05 })!;
    await run(world, 0.5);
    within(speed(set.velocities), 2, 1e-4, 'before the setter');
    set.damping = 1;
    assert.equal(set.damping, 1);
    await run(world, 1);
    within(speed(set.velocities), 2 * Math.exp(-1), 0.01, 'a second at rate 1');
    const slot = set.slot(0);
    set.remove();
    world.step();
    const next = world.addParticles({ positions: [0, 3, 0], velocities: [0, 0, 2], radius: 0.05 })!;
    assert.equal(next.slot(0), slot, 'the same slot');
    assert.equal(next.damping, 0);
    await run(world, 1);
    within(speed(next.velocities), 2, 1e-4, 'a set in a damped set\'s old slot');
    assert.equal(world.error, null);
  } finally {
    world.destroy();
  }
});

// The rope field (examples/rope-field-scene.ts on PR #398's branch), its numbers as they are there
const ROPE = { segments: 32, segment: 0.05, radius: 0.012, density: 0.05 } as const;
const ROPE_PARTICLES = ROPE.segments + 1;
const ROPE_LENGTH = ROPE.segments * ROPE.segment;
const LINK = { stiffness: 2e4, strainLimit: 0.02 } as const;
const FIELD = { spacing: 0.1, top: 2.4 } as const;
const BAR = { radius: 0.08, height: 1.3, margin: 0.3, speed: 1.5, clear: 0.6 } as const;
const BALL = { radius: 0.15, mass: 2, speed: 7 } as const;
const ROPES = 256;
const BAR_ROTATION: Quat = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];

/**
 * The rope field's disturbed case with `damping` on the ropes: the fastest particle 2, 4 and 8 s after the bar stops.
 * `moveOn`: after its crossing the bar goes on this many metres in a second before it stops (bound 5b).
 */
async function ropeField(device: GPUDevice, damping: number, moveOn: number): Promise<{ finite: boolean; lost: number; swept: number; after: { at: number; fastest: number }[]; colors: number; overflow: number; crossing: number }> {
  const columns = Math.ceil(Math.sqrt(ROPES)), rows = Math.ceil(ROPES / columns);
  const half = [((columns - 1) * FIELD.spacing) / 2, ((rows - 1) * FIELD.spacing) / 2];
  const reach = half[0] + BAR.clear + BAR.radius;
  const crossingSeconds = (Math.PI * reach) / BAR.speed;
  const barX = (t: number) => -reach * Math.cos((Math.PI * t) / crossingSeconds);
  const world = await World.create({ device, maxBodies: 16, maxParticles: ROPES * ROPE_PARTICLES, dt: 1 / 120, iterations: 10, particleMarginFraction: 0.1, particleContactDistance: 0.06 });
  try {
    const n = ROPES * ROPE_PARTICLES;
    const positions = new Float32Array(3 * n), masses = new Float32Array(n), pairs = new Uint32Array(2 * ROPES * ROPE.segments);
    for (let k = 0; k < ROPES; k++) {
      const pin: Vec3 = [(k % columns) * FIELD.spacing - half[0], FIELD.top, Math.floor(k / columns) * FIELD.spacing - half[1]];
      for (let i = 0; i < ROPE_PARTICLES; i++) {
        const p = k * ROPE_PARTICLES + i;
        positions.set([pin[0], pin[1] - i * ROPE.segment, pin[2]], 3 * p);
        masses[p] = i === 0 ? 0 : ROPE.density * ROPE.segment;
        if (i > 0) pairs.set([p - 1, p], 2 * (k * ROPE.segments + i - 1));
      }
    }
    const set = world.addParticles({ positions, masses, radius: ROPE.radius, friction: 0.3, ...(damping > 0 ? { damping } : {}) })!;
    world.addDistanceConstraints(set, pairs, { ...LINK, rest: ROPE.segment });
    world.addBox({ position: [0, -0.5, 0], size: [2 * reach + 20, 1, 2 * half[1] + 20], fixed: true });
    const bar = world.addCapsule({ position: [barX(0), BAR.height, 0], rotation: BAR_ROTATION, radius: BAR.radius, halfLength: half[1] + BAR.margin, fixed: true, friction: 0.3 })!;
    const density = BALL.mass / ((4 / 3) * Math.PI * BALL.radius ** 3);
    const balls: Body[] = [];
    const second = Math.round(1 / world.dt);
    const crossing = Math.round(crossingSeconds / world.dt);
    const throws = [0.5, 1, 1.5].map((t) => Math.round(t * second));
    /** The fastest particle, how many are outside the box the ropes can reach or under the ground, and whether all are finite. */
    const sample = () => {
      const p = set.positions, v = set.velocities;
      let fastest = 0, lost = 0, finite = true;
      for (let i = 0; i < n; i++) {
        const [x, y, z] = [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
        if (!(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && Number.isFinite(speed(v, i)))) finite = false;
        fastest = Math.max(fastest, speed(v, i));
        if (!(Math.abs(x) <= half[0] + ROPE_LENGTH + 0.5 && Math.abs(z) <= half[1] + ROPE_LENGTH + 0.5 && y >= -0.02 && y <= FIELD.top + ROPE_LENGTH + 0.1)) lost++;
      }
      return { fastest, lost, finite };
    };
    let lost = 0, finite = true, swept = 0;
    for (let step = 1; step <= crossing; step++) {
      if (throws.includes(step)) {
        // throwAt(layout, k) of the scene module
        const k = balls.length, side = k % 2 === 0 ? -1 : 1;
        const z = (2 * ((k * 0.618034) % 1) - 1) * half[1] * 0.8;
        balls.push(world.addSphere({ radius: BALL.radius, density, position: [side * (half[0] + 1.2), 1.1 + 0.6 * ((k * 0.381966) % 1), z], velocity: [-side * BALL.speed, 1.5, 0], friction: 0.3 })!);
      }
      bar.moveTo([barX(step * world.dt), BAR.height, 0], BAR_ROTATION);
      world.step();
      if (step % 12 === 0 || step === crossing) {
        await world.read();
        const s = sample();
        lost = Math.max(lost, s.lost);
        finite &&= s.finite;
        swept = Math.max(swept, s.fastest);
      }
    }
    for (let step = 1; moveOn > 0 && step <= second; step++) {
      bar.moveTo([reach + (moveOn * step) / second, BAR.height, 0], BAR_ROTATION);
      world.step();
    }
    const after: { at: number; fastest: number }[] = [];
    let at = 0;
    for (const t of [2, 4, 8]) {
      for (let step = 0; step < (t - at) * second; step++) {
        world.step();
        if (step % 12 === 11) {
          await world.read();
          const s = sample();
          lost = Math.max(lost, s.lost);
          finite &&= s.finite;
        }
      }
      at = t;
      await world.read();
      after.push({ at: t, fastest: sample().fastest });
    }
    const counters = await world.solver.readCounters();
    assert.equal(world.error, null);
    return { finite, lost, swept, after, colors: counters.colors, overflow: counters.overflow, crossing: crossing * world.dt };
  } finally {
    world.destroy();
  }
}

const told = (r: Awaited<ReturnType<typeof ropeField>>) => `finite ${r.finite}, lost ${r.lost}, fastest particle while swept ${r.swept.toFixed(2)} m/s; after the bar stops: ${r.after.map((a) => `${a.at} s fastest ${a.fastest.toFixed(3)} m/s`).join('; ')}; colours ${r.colors}, overflow ${r.overflow}`;

gpuTest(`particle damping: the rope field's bar and balls through ${ROPES} ropes with damping 1/s lose none (not at rest 8 s after the bar parks: stated, missed)`, async (device) => {
  const r = await ropeField(device, 1, 0);
  console.log(`particle damping rope field, ${ROPES} ropes, damping 1/s, one crossing of the bar (${r.crossing.toFixed(2)} s) and 3 balls: ${told(r)} (undamped, PR #398: 3.373, 3.471, 3.067)`);
  assert.ok(r.finite, 'finite');
  assert.equal(r.lost, 0, 'none lost');
  // Bound 5's rest (at most 0.5 m/s at 8 s) was missed on the first run and is not asserted: see the header
});

gpuTest(`particle damping: the same with the bar moved out of the ropes' reach: at rest 8 s after it stops with damping 1/s`, async (device) => {
  const damped = await ropeField(device, 1, 1.2);
  const undamped = await ropeField(device, 0, 1.2);
  console.log(`particle damping rope field, bar moved on 1.2 m, damping 1/s: ${told(damped)}`);
  console.log(`particle damping rope field, bar moved on 1.2 m, undamped: ${told(undamped)}`);
  assert.ok(damped.finite && undamped.finite, 'finite');
  assert.equal(Math.max(damped.lost, undamped.lost), 0, 'none lost');
  assert.ok(damped.after[2].fastest <= 0.5, `fastest particle 8 s after the bar stops: ${damped.after[2].fastest}`);
});
