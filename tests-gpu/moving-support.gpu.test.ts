// startAtRestMovingSupport (2026-12-05, STE-3761; src/avbd3d/gpu/wgsl-moving-support.ts; docs/FINDINGS.md 2026-12-05
// "startAtRestMovingSupport", docs/API.md under `moveTo`): a dynamic body touching a fixed body that moves by its
// velocity this step is not started at rest. Headless Dawn, M4 Max only. The full 40-course ring (bound 2) and the
// cost (bound 6) are scripts/moving-support.ts; this file holds a small ring for bound 2.
// 2026-12-08 (STE-3773, moving support default): the World turns the option on by default, so every World arm
// "off" below passes `startAtRestMovingSupport: false` (it was the option's absence); GpuSolver3D's default is still off.
//
// Bounds, stated before the first run (the design note the lead approved 2026-12-05, with the lead's added rows):
//   1. The rider of scripts/rider-reversal.ts (World, dt 1/30, 10 iterations, sleep off, the 0.3 m box on the 2 m
//      platform following x(k) = −4 + sin(k/30)), option on, drives (c) (moveTo every step) and (b) (a slide every 15
//      steps), unsettled: the rider stays within 0.12 m of the Coulomb block at every step 1-300 and never loses contact.
//      Prediction, logged, not a bound: the same records as startAtRest off, bit for bit (largest gaps 0.0856 and 0.0990).
//   2. (Here, a small ring; the 40-course radius-40 ring in the script.) No kinematic body: a brick ring at 4 iterations,
//      its ball stopped, 600 steps, option on and off: every body record byte-identical at every 100th step and at the end.
//   3. A box at rest on a still floor, and a resting 3 × 3 × 3 box stack, 300 steps (World defaults): byte-identical
//      with the option on and off, at every 50th step and at the end.
//   4. Defaults untouched: the gate, with every existing module pin and fingerprint unchanged (no positional or
//      default path is changed); tests/moving-support-variant.test.ts holds the module text and what a World compiles.
//   5. The residual at the third turning point (slip beyond the block over steps 200-300 on drive (c)): measured and
//      logged, not bounded.
//   6. (The script.)
//   Ruling, "moving": a fixed partner moves if its record's vel or angVel is nonzero when warmStartBodies runs. Probe:
//      0 iterations and no gravity, so a dynamic body's step is its first guess and its velocity after the step tells
//      which guess it took (x− + v·dt keeps v; x− gives 0, and stays 0). The rider is given 0.05 m/s along x on the
//      platform. Bound: with the option on, its velocity is 0.05 m/s (within 1e-6; missed, see below) after every step of 60 while the
//      platform is moved by: moveTo every step; back-to-back multi-step slides by update() (5, 3, 1, 4 and 2 steps,
//      each retargeted before the next update, so the step after a slide ends is a new slide's first step); set({
//      velocity }) (a conveyor); set({ angularVelocity }) (a turntable). With the option off (moveTo every step) it is 0
//      after step 1; with the option on and the platform still, 0 after step 1. Any step where the platform moves but
//      the probe reads a rest start is reported.
//      Missed on the first run (2026-12-05), an error in the stated measure: the every mode read 0.05 within 3.52e-6,
//      not 1e-6, on all 60 steps (no read near 0). Replacement, added 2026-12-05 after the first run, derived from
//      arithmetic, not from that run: a rest start reads exactly 0; f32 near x = −4 has an ulp of 4.8e-7 m, which over
//      dt 1/30 is 1.4e-5 m/s, so with the option on every read is within 1e-4 of 0.05; separately, the option off and
//      the still platform read exactly 0 at every step.
//   Ruling, does nothing with startAtRest off: drive (c), startAtRest off, option on and off: byte-identical for 300
//      steps.
//   Row, a platform that stops (bounds stated now): the gentle drive x(k) = −3 − cos(k/30) (from rest, acceleration at
//      most 1 m/s²), the platform's last moveTo before step 94 (its speed there 0.008 m/s), then still. Option on: the
//      rider − platform changes by at most 2 mm over steps 1-200, and the rider is slower than 1e-3 m/s from step 100 on
//      (no jolt where the exemption switches off). Option off: logged.
//      Missed on the first run (2026-12-05), an error in the stated measure: the speed was the rider's whole velocity,
//      1.11e-3 m/s at step 100 against 1e-3, all of it vertical (the settling sink of docs/FINDINGS.md 2026-12-05 "A
//      rider left behind", which the option-off run shows the same). Replacement, added 2026-12-05 after the first run:
//      the number stays 1e-3 m/s and the measure becomes the rider's horizontal speed relative to the platform; and the
//      rider's vertical velocity with the option on equals the option-off run's at every step from 94 (to the three
//      figures the first run printed: within 1e-5 m/s; exact equality is logged, not claimed).
//   Row, a rider that sleeps on a platform: World with sleep, the platform still until the rider is asleep (at most 300
//      steps), then the gentle drive for 200 steps. Option on: the rider − platform changes by at most 2 cm over the
//      200 steps and the rider keeps contact. Option off: logged. (The lead's expectation: it stays put relative to the
//      platform.) Logged with it, added 2026-12-05 after the first run: the drive steps on which the rider reads asleep,
//      and the first drive step at which rider − platform has changed by more than 2 cm (the gentle drive turns at 94).

import assert from 'node:assert/strict';
import { World, type Body, type WorldOptions } from '../src/lib/index.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { brickRing } from '../src/avbd3d/bench-scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const dt = 1 / 30;
const SINE = (k: number) => -4 + Math.sin(k / 30);
const GENTLE = (k: number) => -3 - Math.cos(k / 30);
const MUG = 0.5 * 9.81;
const index = (b: Body) => (b as unknown as { index: number }).index;
const words = (r: Float32Array) => new Uint32Array(r.buffer, r.byteOffset, r.length);

async function platformWorld(device: GPUDevice, options: Partial<WorldOptions>, x0: number) {
  const world = await World.create({ device, maxBodies: 8, sleep: false, dt, ...options });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const platform = world.addBox({ size: [2, 0.2, 2], position: [x0, 1, -4], fixed: true })!;
  const rider = world.addBox({ size: [0.3, 0.3, 0.3], position: [x0, 1.25, -4] })!;
  return { world, platform, rider };
}

/** The rider's contacts with the platform after the last step. */
async function touching(world: World, rider: Body, platform: Body): Promise<number> {
  return (await world.solver.readContactList()).filter((c) => c.a === index(rider) && c.b === index(platform)).length;
}

function coulomb(ps: number[]): number[] {
  let u = 0, x = ps[0];
  const rel = [0];
  for (let k = 1; k < ps.length; k++) {
    const v = (ps[k] - ps[k - 1]) / dt;
    const d = v - u;
    u = Math.abs(d) <= MUG * dt ? v : u + Math.sign(d) * MUG * dt;
    x += u * dt;
    rel.push(x - ps[k]);
  }
  return rel;
}

/** Drive (c) or (b) for 300 steps: the rider's gap to the block, contact, and every step's records. */
async function rideSine(device: GPUDevice, drive: 'c' | 'b', options: Partial<WorldOptions>, startAtRest = true) {
  const { world, platform, rider } = await platformWorld(device, options, SINE(0));
  try {
    if (!startAtRest) world.solver.params.startAtRest = false;
    const P = index(platform), R = index(rider);
    const ps = [SINE(0)], rel = [0];
    const records: Uint32Array[] = [];
    let lost = 0;
    for (let k = 1; k <= 300; k++) {
      if (drive === 'c') platform.moveTo([SINE(k), 1, -4]);
      else if ((k - 1) % 15 === 0) {
        // What update(15·dt) sets, one step() at a time so every step is read
        (world as unknown as { stepsThisUpdate: number }).stepsThisUpdate = 15;
        platform.moveTo([SINE(k + 14), 1, -4]);
      }
      world.step();
      (world as unknown as { stepsThisUpdate: number }).stepsThisUpdate = 1;
      const b = await world.solver.readBodies();
      records.push(words(b).slice());
      ps.push(b[P * 40]);
      rel.push(b[R * 40] - b[P * 40]);
      if (!lost && (await touching(world, rider, platform)) === 0) lost = k;
    }
    const block = coulomb(ps);
    let worst = 0, at = 0;
    for (let k = 1; k <= 300; k++) if (Math.abs(rel[k] - block[k]) > worst) { worst = Math.abs(rel[k] - block[k]); at = k; }
    const beyond = (a: number, b: number) => rel[b] - rel[a] - (block[b] - block[a]);
    return { worst, at, lost, records, beyond };
  } finally {
    world.destroy();
  }
}

/** Step numbers as runs: 1-3, 7. */
const runs = (ks: number[]) => ks.length ? ks.reduce<[number, number][]>((o, k) => (o.length && o[o.length - 1][1] === k - 1 ? (o[o.length - 1][1] = k) : o.push([k, k]), o), []).map(([a, b]) => (a === b ? `${a}` : `${a}-${b}`)).join(', ') : 'none';

const same = (a: Uint32Array[], b: Uint32Array[]) => a.length === b.length && a.every((r, i) => r.length === b[i].length && r.every((w, j) => w === b[i][j]));

gpuTest('moving support: the probe sees a moving fixed partner on every step it moves (0 iterations, no gravity)', async (device) => {
  type Mode = 'every' | 'slides' | 'conveyor' | 'turntable' | 'still';
  const probe = async (mode: Mode, option: boolean) => {
    const { world, platform, rider } = await platformWorld(device, { gravity: [0, 0, 0], startAtRestMovingSupport: option }, -4); // until 2026-12-08 (STE-3773, moving support default): ...(option ? { startAtRestMovingSupport: true } : {})
    try {
      world.solver.params.iterations = 0;
      world.maxSubsteps = 8;
      rider.set({ velocity: [0.05, 0, 0] });
      const vs: number[] = [];
      const read = async () => { await world.read(); vs.push(rider.velocity[0]); };
      if (mode === 'every') for (let k = 1; k <= 60; k++) { platform.moveTo([-4 + 0.01 * k, 1, -4]); world.step(); await read(); }
      else if (mode === 'conveyor' || mode === 'turntable') {
        platform.set(mode === 'conveyor' ? { velocity: [0.2, 0, 0] } : { angularVelocity: [0, 0.5, 0] });
        for (let k = 1; k <= 60; k++) { world.step(); await read(); }
      } else if (mode === 'still') for (let k = 1; k <= 60; k++) { world.step(); await read(); }
      else {
        // Back-to-back slides: each update runs `n` steps, the next moveTo comes before the next update
        let x = -4;
        for (let round = 0; round < 4; round++) {
          for (const n of [5, 3, 1, 4, 2]) {
            x += 0.01 * n;
            platform.moveTo([x, 1, -4]);
            assert.equal(world.update(n * dt + 1e-9), n);
            await read();
          }
        }
      }
      return vs;
    } finally {
      world.destroy();
    }
  };
  for (const mode of ['every', 'slides', 'conveyor', 'turntable'] as const) {
    const vs = await probe(mode, true);
    const off = vs.map((v, i) => [i + 1, v] as const).filter(([, v]) => Math.abs(v - 0.05) > 1e-4);
    const gap = Math.max(...vs.map((v) => Math.abs(v - 0.05)));
    console.log(`  probe ${mode}, option on: ${vs.length} reads, largest |v − 0.05| ${gap.toExponential(2)}, reads beyond 1e-4 ${off.length ? off.map(([k, v]) => `${k} (${v.toExponential(2)})`).join(', ') : 'none'}`);
    assert.equal(off.length, 0, `${mode}: a rest start while the platform moved`);
  }
  const offEvery = await probe('every', false);
  const still = await probe('still', true);
  console.log(`  probe every, option off: ${offEvery.filter((v) => v !== 0).length} of 60 reads not exactly 0; still platform, option on: ${still.filter((v) => v !== 0).length} of 60`);
  assert.ok(offEvery.every((v) => v === 0), 'option off: started at rest');
  assert.ok(still.every((v) => v === 0), 'a still platform: started at rest');
});

gpuTest('moving support: bound 1, the rider on drives (c) and (b); bound 5 logged', async (device) => {
  for (const drive of ['c', 'b'] as const) {
    const on = await rideSine(device, drive, { startAtRestMovingSupport: true });
    const noRest = await rideSine(device, drive, { startAtRestMovingSupport: false }, false); // until 2026-12-08 (STE-3773, moving support default): {}
    console.log(`  drive ${drive}, option on: largest gap ${on.worst.toFixed(4)} m at step ${on.at}, contact lost ${on.lost || 'never'}; slip beyond the block 45→105 ${on.beyond(45, 105).toFixed(4)}, 200→300 ${on.beyond(200, 300).toFixed(4)} m; the same records as startAtRest off: ${same(on.records, noRest.records)} (its gap ${noRest.worst.toFixed(4)})`);
    assert.ok(on.worst <= 0.12, `drive ${drive}: ${on.worst} m from the block`);
    assert.equal(on.lost, 0, `drive ${drive}: contact lost`);
  }
});

gpuTest('moving support: with startAtRest off it does nothing (drive (c), 300 steps, byte for byte)', async (device) => {
  const on = await rideSine(device, 'c', { startAtRestMovingSupport: true }, false);
  const off = await rideSine(device, 'c', { startAtRestMovingSupport: false }, false); // until 2026-12-08 (STE-3773, moving support default): {}
  assert.ok(same(on.records, off.records));
});

gpuTest('moving support: bound 3, a box at rest and a resting stack on a still floor, byte for byte', async (device) => {
  const run = async (option: boolean) => {
    const world = await World.create({ device, maxBodies: 40, startAtRestMovingSupport: option }); // until 2026-12-08 (STE-3773, moving support default): ...(option ? { startAtRestMovingSupport: true } : {})
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      world.addBox({ size: [0.5, 0.5, 0.5], position: [5, 0.25, 5] });
      for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) for (let z = 0; z < 3; z++) world.addBox({ size: [0.5, 0.5, 0.5], position: [x * 0.52 - 0.52, 0.25 + y * 0.5, z * 0.52 - 0.52] });
      const out: Uint32Array[] = [];
      for (let k = 1; k <= 300; k++) {
        world.step();
        if (k % 50 === 0) out.push(words(await world.solver.readBodies()).slice());
      }
      return out;
    } finally {
      world.destroy();
    }
  };
  assert.ok(same(await run(true), await run(false)));
});

gpuTest('moving support: bound 2 (small), a brick ring at 4 iterations with its ball stopped, byte for byte', async (device) => {
  const run = async (option: boolean) => {
    const ref = new Solver();
    brickRing(ref, 5, 10, 4, 1);
    const ball = ref.bodies[ref.bodies.length - 1];
    ball.velocityLin.fill(0);
    ball.velocityAng.fill(0);
    const solver = new GpuSolver3D(device, ref, option ? { startAtRestMovingSupport: true } : {});
    solver.params.iterations = 4;
    try {
      const out: Uint32Array[] = [];
      for (let k = 1; k <= 600; k++) {
        solver.step();
        if (k % 10 === 0) solver.adapt(await solver.readCounters());
        if (k % 100 === 0) out.push(words(await solver.readBodies()).slice());
      }
      return out;
    } finally {
      solver.destroy();
    }
  };
  assert.ok(same(await run(true), await run(false)));
});

gpuTest('moving support: a platform that stops, and a rider that sleeps on a platform (rows)', async (device) => {
  // A platform that stops: the gentle drive's last moveTo before step 94, then still
  const stop = async (option: boolean) => {
    const { world, platform, rider } = await platformWorld(device, { startAtRestMovingSupport: option }, GENTLE(0)); // until 2026-12-08 (STE-3773, moving support default): option ? { startAtRestMovingSupport: true } : {}
    try {
      let worst = 0, fast = 0;
      const vy: number[] = [];
      for (let k = 1; k <= 200; k++) {
        if (k < 94) platform.moveTo([GENTLE(k), 1, -4]);
        world.step();
        await world.read();
        worst = Math.max(worst, Math.abs(rider.position[0] - platform.position[0]));
        const v = rider.velocity, p = platform.velocity;
        if (k >= 100) fast = Math.max(fast, Math.hypot(v[0] - p[0], v[2] - p[2]));
        vy.push(v[1]);
      }
      return { worst, fast, vy };
    } finally {
      world.destroy();
    }
  };
  const stops = [await stop(true), await stop(false)];
  for (const [n, r] of stops.entries()) {
    console.log(`  platform that stops, option ${n ? 'off' : 'on'}: rider − platform moved at most ${(r.worst * 1000).toFixed(3)} mm over steps 1-200; horizontal speed relative to the platform from step 100 at most ${r.fast.toExponential(2)} m/s`);
  }
  let dvy = 0, exact = true;
  for (let k = 94; k <= 200; k++) {
    dvy = Math.max(dvy, Math.abs(stops[0].vy[k - 1] - stops[1].vy[k - 1]));
    exact &&= stops[0].vy[k - 1] === stops[1].vy[k - 1];
  }
  console.log(`  platform that stops: vertical velocity, option on against off, steps 94-200: largest difference ${dvy.toExponential(2)} m/s, exactly equal ${exact}`);
  assert.ok(stops[0].worst <= 0.002, `${stops[0].worst} m`);
  assert.ok(stops[0].fast < 1e-3, `${stops[0].fast} m/s`);
  assert.ok(dvy <= 1e-5, `vertical velocity differs from the option-off run by ${dvy} m/s`);

  // A rider that sleeps on a platform, then the gentle drive
  const sleeps = async (option: boolean) => {
    const { world, platform, rider } = await platformWorld(device, { sleep: true, startAtRestMovingSupport: option }, GENTLE(0)); // until 2026-12-08 (STE-3773, moving support default): ...(option ? { startAtRestMovingSupport: true } : {})
    try {
      let asleepAt = 0;
      for (let k = 1; k <= 300 && !asleepAt; k++) {
        world.step();
        await world.read();
        await world.readSleep();
        if (rider.sleeping) asleepAt = k;
      }
      const rel0 = rider.position[0] - platform.position[0];
      let worst = 0, lost = 0, beyond = 0;
      const asleep: number[] = [];
      for (let k = 1; k <= 200; k++) {
        platform.moveTo([GENTLE(k), 1, -4]);
        world.step();
        await world.read();
        await world.readSleep();
        if (rider.sleeping) asleep.push(k);
        worst = Math.max(worst, Math.abs(rider.position[0] - platform.position[0] - rel0));
        if (!beyond && worst > 0.02) beyond = k;
        if (!lost && (await touching(world, rider, platform)) === 0) lost = k;
      }
      return { asleepAt, worst, lost, asleep, beyond };
    } finally {
      world.destroy();
    }
  };
  for (const option of [true, false]) {
    const r = await sleeps(option);
    console.log(`  rider asleep on a platform, option ${option ? 'on' : 'off'}: asleep at step ${r.asleepAt || 'never (300)'}; over the drive rider − platform moved at most ${(r.worst * 1000).toFixed(3)} mm, beyond 2 cm from step ${r.beyond || 'never'}, contact lost ${r.lost || 'never'}; drive steps read asleep: ${runs(r.asleep)}`);
    if (option) {
      assert.ok(r.asleepAt > 0, 'asleep before the drive');
      assert.ok(r.worst <= 0.02, `${r.worst} m`);
      assert.equal(r.lost, 0);
    }
  }
});
