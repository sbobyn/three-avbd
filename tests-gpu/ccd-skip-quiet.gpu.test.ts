// `ccdSkipQuiet` (STE-3760, 2026-12-11, opt-in; src/avbd3d/gpu/wgsl-ccd-gate.ts): with `ccd` on, a step where no
// dynamic body is over the `ccd` speed and no fixed body moves runs the plain collision kernels (findPairs,
// findFixedLarge, the narrowphase, geometryContacts); the GPU decides each step in gridCount, before findPairs reads
// it, and the step after a fast one runs `ccd`'s still. Headless Dawn on an M4 Max only; states and depths, no timings.
//
// Bounds, stated before this file's first run (2026-12-11):
//   Q1 nothing fast, no bit changes against a World without `ccd` (`clashFallback: 'serial'`, sleep off, so that a
//      run repeats): a resting stack of 10 boxes for 2 s; spheres, capsules and boxes resting on a heightfield for 2 s
//      (the geometry path). `ccd` alone is logged against the same, not bounded.
//   Q2 the GPU's own decision, no host input: after 60 quiet steps a sphere and a box are set moving at 50 m/s at a
//      2 cm fixed wall 1 m away; with the option neither passes it (centre never beyond the wall's far face) and each
//      ends within 0.1 m/s of rest against it; without `ccd` the sphere passes (the control).
//   Q3 `ccd`'s floor landing kept: a box at 30 m/s onto the fixed floor, 8 phases of the step, at most 5 mm past rest
//      (tests-gpu/ccd-inert-open-rows.gpu.test.ts U2's bound for `ccd`).
//   Q5 (added before its first run, 2026-12-11) where `ccd` acts, nothing else changes: a pour of 96 boxes, spheres
//      and capsules at 6 m/s into a walled heightfield, 240 steps, `ccd` alone against the option, bit for bit (and
//      `ccd` alone run twice, the control). Holds if CCD's kernels with every pad 0 compute what the plain ones do.
//   Q6 (added before its first run, 2026-12-11) a snapshot carries the gate: the pour saved at step 20 (the gate's word
//      over 0) and continued 100 steps, against a second World restored from the save, bit for bit.
//   Q4 a fixed body that moves marks the step: a slow box (1 m/s) carried into by a fixed plate moved at 40 m/s
//      (Body.moveTo) is pushed, not passed through, as with `ccd` alone.

import assert from 'node:assert/strict';
import { type Body, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const DT = 1 / 60;
const QUIET = { ccd: true, ccdSkipQuiet: true } as const;

async function make(device: GPUDevice, options: Partial<WorldOptions>, maxBodies = 64): Promise<World> {
  return World.create({ device, maxBodies, sleep: false, dt: DT, iterations: 10, clashFallback: 'serial', ...options } as WorldOptions);
}
async function clean(world: World, what: string): Promise<void> {
  const c = await world.solver.readCounters();
  assert.equal(c.overflow, 0, `${what}: overflow`);
  assert.equal(world.solver.skippedSteps, 0, `${what}: held steps`);
}
const same = (a: Uint8Array, b: Uint8Array) => a.length === b.length && a.every((v, i) => v === b[i]);

async function stack(device: GPUDevice, options: Partial<WorldOptions>): Promise<Uint8Array> {
  const world = await make(device, options);
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    for (let k = 0; k < 10; k++) world.addBox({ size: [1, 0.5, 1], position: [0.01 * k, 0.25 + 0.5 * k, 0] });
    for (let k = 0; k < 120; k++) world.step();
    await clean(world, 'stack');
    return new Uint8Array(await world.solver.readBodies());
  } finally {
    world.destroy();
  }
}

async function terrain(device: GPUDevice, options: Partial<WorldOptions>): Promise<Uint8Array> {
  const world = await make(device, options);
  try {
    const n = 17;
    const heights = new Float32Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = 0.3 * Math.sin(i * 0.4) * Math.cos(j * 0.3);
    world.addHeightfield({ heights, rows: n, columns: n, size: [16, 16] });
    for (let k = 0; k < 4; k++) {
      const x = -4 + 2.5 * k;
      world.addSphere({ radius: 0.3, position: [x, 1, -3] });
      world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [x, 1.2, 0] });
      world.addBox({ size: [0.6, 0.4, 0.6], position: [x, 1, 3] });
    }
    for (let k = 0; k < 120; k++) world.step();
    await clean(world, 'terrain');
    return new Uint8Array(await world.solver.readBodies());
  } finally {
    world.destroy();
  }
}

gpuTest('ccdSkipQuiet, Q1: with nothing fast a World computes what it does without ccd, bit for bit', async (device) => {
  for (const [name, run] of [['stack', stack], ['terrain', terrain]] as const) {
    const off = await run(device, {});
    const gated = await run(device, QUIET);
    const ccd = await run(device, { ccd: true });
    console.log(`ccdSkipQuiet Q1 ${name}: option ${same(off, gated) ? 'same' : 'DIFFERENT'} bits as no ccd; ccd alone ${same(off, ccd) ? 'same' : 'different'}`);
    assert.ok(same(off, gated), `${name}: the option changes bits where nothing is fast`);
  }
});

/** A shape at 50 m/s at a 2 cm wall 1 m away, after 60 quiet steps: its farthest x and its last speed. */
async function shot(device: GPUDevice, options: Partial<WorldOptions>, kind: 'sphere' | 'box') {
  const world = await make(device, { ...options, gravity: [0, 0, 0] });
  try {
    world.addBox({ size: [0.02, 4, 4], position: [1, 0, 0], fixed: true });
    const body: Body = kind === 'sphere' ? world.addSphere({ radius: 0.1, position: [0, 0, 0] })! : world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 0, 0] })!;
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    body.set({ velocity: [50, 0, 0] });
    let far = -Infinity;
    for (let k = 0; k < 60; k++) {
      world.step();
      await world.read();
      far = Math.max(far, body.position[0]);
    }
    await clean(world, `${kind} shot`);
    return { far, speed: Math.hypot(...(body.velocity as Vec3)) };
  } finally {
    world.destroy();
  }
}

gpuTest('ccdSkipQuiet, Q2: a body set moving fast after quiet steps is stopped at a thin wall in its first fast step (the GPU decides)', async (device) => {
  const rows: string[] = [];
  for (const kind of ['sphere', 'box'] as const) {
    const r = await shot(device, QUIET, kind);
    rows.push(`${kind}: farthest x ${r.far.toFixed(4)} m, end speed ${r.speed.toFixed(3)} m/s`);
    assert.ok(r.far < 1.01, `${kind} passed the wall (x ${r.far})`);
    assert.ok(r.speed < 0.1, `${kind} left the wall at ${r.speed} m/s`);
  }
  const control = await shot(device, {}, 'sphere');
  rows.push(`control without ccd: sphere farthest x ${control.far.toFixed(3)} m`);
  console.log(`ccdSkipQuiet Q2: ${rows.join('; ')}`);
  assert.ok(control.far > 1.01, 'control: the sphere did not pass without ccd');
});

gpuTest('ccdSkipQuiet, Q3: a box at 30 m/s lands on the floor at most 5 mm past rest', async (device) => {
  let worst = 0;
  for (let phase = 0; phase < 8; phase++) {
    const world = await make(device, QUIET, 8);
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      const T = 0.5;
      const box = world.addBox({ size: [1, T, 1], position: [0, T / 2 + 1 + ((phase + 0.5) / 8) * 30 * DT, 0], velocity: [0, -30, 0] })!;
      let low = Infinity;
      for (let k = 0; k < 60; k++) {
        world.step();
        await world.read();
        low = Math.min(low, box.position[1]);
      }
      world.step();
      await world.read();
      await clean(world, `landing phase ${phase}`);
      worst = Math.max(worst, box.position[1] - low);
    } finally {
      world.destroy();
    }
  }
  console.log(`ccdSkipQuiet Q3: deepest past rest ${(1000 * worst).toFixed(2)} mm`);
  assert.ok(worst <= 0.005, `landing ${worst} m past rest`);
});

gpuTest('ccdSkipQuiet, Q4: a fixed plate moved fast into a slow box pushes it, as with ccd alone', async (device) => {
  const ends: number[] = [];
  for (const options of [QUIET, { ccd: true }] as Partial<WorldOptions>[]) {
    const world = await make(device, { ...options, gravity: [0, 0, 0] }, 8);
    try {
      const plate = world.addBox({ size: [0.02, 2, 2], position: [0, 0, 0], fixed: true })!;
      const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [1.5, 0, 0], velocity: [-1, 0, 0] })!;
      for (let k = 1; k <= 60; k++) {
        plate.moveTo([Math.min(k * 40 * DT, 6), 0, 0]);
        world.step();
      }
      await world.read();
      await clean(world, 'plate');
      ends.push(box.position[0]);
    } finally {
      world.destroy();
    }
  }
  console.log(`ccdSkipQuiet Q4: the box ends at x ${ends[0].toFixed(3)} (ccd alone ${ends[1].toFixed(3)}); the plate at 6`);
  assert.ok(ends[0] > 6, `the plate passed through the box (box at x ${ends[0]})`);
});

/** A pour of 96 boxes, spheres and capsules from 6 m into a room of fixed boxes over a heightfield floor, 240 steps. */
async function pour(device: GPUDevice, options: Partial<WorldOptions>): Promise<Uint8Array> {
  const world = await make(device, options, 128);
  try {
    fillPour(world);
    for (let k = 0; k < 240; k++) world.step();
    await clean(world, 'pour');
    return new Uint8Array(await world.solver.readBodies());
  } finally {
    world.destroy();
  }
}
function fillPour(world: World): void {
  {
    const n = 9;
    world.addHeightfield({ heights: new Float32Array(n * n).map((_, k) => 0.2 * Math.sin(k)), rows: n, columns: n, size: [8, 8] });
    for (const [x, z, w, d] of [[-4, 0, 0.2, 8], [4, 0, 0.2, 8], [0, -4, 8, 0.2], [0, 4, 8, 0.2]]) world.addBox({ size: [w, 3, d], position: [x, 1.5, z], fixed: true });
    for (let k = 0; k < 96; k++) {
      const position: Vec3 = [-2.5 + (k % 6), 4 + 0.7 * Math.floor(k / 36), -2.5 + (Math.floor(k / 6) % 6)];
      if (k % 3 === 0) world.addBox({ size: [0.5, 0.4, 0.5], position, velocity: [0, -6, 0] });
      else if (k % 3 === 1) world.addSphere({ radius: 0.25, position, velocity: [0, -6, 0] });
      else world.addCapsule({ radius: 0.15, halfLength: 0.2, position, velocity: [0, -6, 0] });
    }
  }
}

gpuTest('ccdSkipQuiet, Q5: in a pour (fast steps, then quiet ones) a World computes what ccd alone computes, bit for bit', async (device) => {
  const ccd = await pour(device, { ccd: true });
  const gated = await pour(device, QUIET);
  const again = await pour(device, { ccd: true });
  console.log(`ccdSkipQuiet Q5: ccd alone repeats ${same(ccd, again) ? 'bit for bit' : 'NOT bit for bit'}; the option ${same(ccd, gated) ? 'same' : 'DIFFERENT'} bits`);
  assert.ok(same(ccd, again), 'the control: ccd alone does not repeat');
  assert.ok(same(ccd, gated), 'the option changes what ccd computes');
});

gpuTest('ccdSkipQuiet, Q6: a World saved mid-pour (the gate marked) and restored continues bit for bit', async (device) => {
  const a = await make(device, QUIET, 128);
  fillPour(a);
  for (let k = 0; k < 20; k++) a.step();
  const gate = (await a.solver.readCounters()).ccdGate ?? 0;
  const saved = await a.save();
  for (let k = 0; k < 100; k++) a.step();
  await clean(a, 'saved');
  const end = new Uint8Array(await a.solver.readBodies());
  a.destroy();
  const b = await make(device, QUIET, 128);
  fillPour(b);
  await b.restore(structuredClone(saved));
  for (let k = 0; k < 100; k++) b.step();
  await clean(b, 'restored');
  const resumed = new Uint8Array(await b.solver.readBodies());
  b.destroy();
  console.log(`ccdSkipQuiet Q6: gate word ${gate} at the save; restored run ${same(end, resumed) ? 'same' : 'DIFFERENT'} bits`);
  assert.ok(gate > 0, 'the save was not on a marked step');
  assert.ok(same(end, resumed), 'the restored World does not continue bit for bit');
});
