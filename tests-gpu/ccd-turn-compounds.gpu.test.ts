// The CCD turn check for compounds (STE-3746; src/avbd3d/gpu/wgsl-ccd.ts makeCcdTurnWGSL `compounds`, WorldOptions
// and GpuSolverOptions `ccdTurnCompounds`, default off). Bounds fixed with the lead before the first run (2026-12-05),
// the GPU ones here (the text, bound 4, is tests/ccd-turn-compounds-variant.test.ts; 2208's twin, the 10,000 counts,
// the pours and (f2) are scripts/spin-probe.ts; the L landings scripts/landing-probe.ts; the 2,000 page pour with no
// body lost tests-gpu/compounds-page.gpu.test.ts):
//   5. a World with ccd, the option and a compound with box, sphere and hull parts steps on a device limited to 8
//      storage buffers a stage with no validation error (the compound records are in the hull buffer, bound as for
//      hulls: six storage buffers). Capsule parts cannot share a World with hull parts; the page's pour (12b) has them;
//   6. with the option on, boxes and hulls in a scene without compounds step bit for bit as without it (ccd on);
//   12. the check does not fire on resting bodies. "Fires" is counted by its gate, recomputed from the bodies read after
//      each step (a dynamic compound, box or hull whose turn over the step, 2·acos|w| of rot·initialRot⁻¹, times its
//      bounding radius is above minSpeed·dt): a push needs the gate, so pushes ≤ the count. Resting: |v| < 0.05 m/s
//      and |ω| < 0.5 rad/s at the read before the step and after it. (a) an L resting on an edge on a fixed floor;
//      (b) the compounds page's 2,000 pour settling. Counts per step logged; bound: none resting passes the gate.
// Expectations, stated before the first run: 5 and 6 hold; (a) the L passes the gate on no step after it lands; (b)
// hundreds pass while the pour falls, none in its last 60 steps (of 600).

import assert from 'node:assert/strict';
import { create } from 'webgpu';
import { buildCompounds, COUNTS, groundHeights, KINDS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_INITIAL_ROT, B_MOMENT, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const TETRA = [0, 0, 0, 0.3, 0, 0, 0, 0.3, 0, 0, 0, 0.3];
const PARTS = [
  { shape: 'box' as const, size: [0.6, 0.2, 0.2] as [number, number, number] },
  { shape: 'sphere' as const, radius: 0.12, position: [0.4, 0, 0] as [number, number, number] },
  { shape: 'hull' as const, points: TETRA, position: [0, 0.15, 0] as [number, number, number] },
];

gpuTest('ccdTurnCompounds: a World with ccd, the option and a box, sphere and hull compound steps on an 8-storage-buffer device with no validation error', async () => {
  // The instance is kept referenced until the end: collected while its device works, Dawn crashes (exit 139)
  const instance = create([]);
  const adapter = await instance.requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  assert.equal(device.limits.maxStorageBuffersPerShaderStage, 8);
  const world = await World.create({ device, maxBodies: 8, ccd: true, ccdTurnCompounds: true });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addCompound({ parts: PARTS, position: [0, 0.6, 0], rotation: axisAngle([0, 0, 1], 0.4) as Quat, velocity: [0, -6, 0], angularVelocity: [0, 0, 30] });
    for (let s = 1; s <= 60; s++) {
      world.step();
      if (s % 10 === 0) await device.queue.onSubmittedWorkDone();
    }
    await world.read();
    await device.queue.onSubmittedWorkDone();
    assert.equal(world.error, null);
    assert.deepEqual(errors, []);
  } finally {
    world.destroy();
    device.destroy();
    assert.ok(instance);
  }
});

gpuTest('ccdTurnCompounds: boxes and hulls without compounds step bit for bit as without the option (ccd on)', async (device) => {
  const runs: Float32Array[][] = [];
  for (const on of [false, true]) {
    const world = await World.create({ device, maxBodies: 16, ccd: true, ...(on ? { ccdTurnCompounds: true } : {}) });
    try {
      world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
      world.addBox({ size: [0.2, 3, 3], position: [3, 1.5, 0], fixed: true });
      world.addBox({ size: [0.6, 0.2, 0.2], position: [0, 1, 0], rotation: axisAngle([0, 0, 1], 0.7) as Quat, velocity: [30, -2, 0] });
      world.addHull({ points: TETRA, position: [-1, 2, 0], velocity: [0, -12, 0], angularVelocity: [20, 0, 10] });
      world.addBox({ size: [0.3, 0.3, 0.3], position: [-2, 0.5, 1], velocity: [0, -8, 0], angularVelocity: [0, 25, 15] });
      const frames: Float32Array[] = [];
      for (let s = 1; s <= 120; s++) {
        world.step();
        if (s % 10 === 0) frames.push(await world.solver.readBodies());
      }
      assert.equal(world.error, null);
      runs.push(frames);
    } finally {
      world.destroy();
    }
  }
  runs[0].forEach((frame, k) => assert.deepEqual(runs[1][k], frame, `frame ${k}`));
});

/** Per body slot after a step: whether the turn check's gate passes, and whether it is at rest. */
function gates(b: Float32Array, bodies: readonly Body[], minSpeed: number, dt: number) {
  return bodies.map((body) => {
    const o = body.index * BODY_FLOATS;
    const q = b.subarray(o + B_ROT, o + B_ROT + 4), p = b.subarray(o + B_INITIAL_ROT, o + B_INITIAL_ROT + 4);
    // w of rot · conj(initialRot)
    const w = q[3] * p[3] + q[0] * p[0] + q[1] * p[1] + q[2] * p[2];
    const turn = 2 * Math.acos(Math.min(Math.abs(w), 1));
    const dynamic = b[o + B_SIZE + 3] > 0;
    const rest = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]) < 0.05 && Math.hypot(b[o + B_ANGVEL], b[o + B_ANGVEL + 1], b[o + B_ANGVEL + 2]) < 0.5;
    return { gate: dynamic && turn * b[o + B_MOMENT + 3] > minSpeed * dt, rest };
  });
}

gpuTest('ccdTurnCompounds: an L resting on an edge does not pass the turn check\'s gate', async (device) => {
  const world = await World.create({ device, maxBodies: 8, ccd: true, ccdTurnCompounds: true });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    const L = world.addCompound({ parts: KINDS.lBlock.map((p) => ({ ...p })), position: [0, 0.6, 0], rotation: axisAngle([1, 0, 0], 0.5) as Quat, friction: 0.6 })!;
    const { ccdMinSpeed, dt } = world.solver.params;
    let wasRest = false, restingGated = 0, gated = 0, lastGate = 0, restSteps = 0;
    for (let s = 1; s <= 300; s++) {
      world.step();
      const g = gates(await world.solver.readBodies(), [L], ccdMinSpeed, dt)[0];
      if (g.gate) { gated++; lastGate = s; }
      if (g.rest && wasRest) { restSteps++; if (g.gate) restingGated++; }
      wasRest = g.rest;
    }
    assert.equal(world.error, null);
    console.log(`ccdTurnCompounds, an L dropped onto an edge: the gate passed on ${gated} of 300 steps (the last at step ${lastGate}); resting ${restSteps} steps, of them gated ${restingGated}`);
    assert.ok(restSteps > 100, `the L comes to rest (${restSteps} resting steps)`);
    assert.equal(restingGated, 0);
  } finally {
    world.destroy();
  }
});

gpuTest(`ccdTurnCompounds: the compounds page's ${COUNTS.start.toLocaleString('en-US')} pour settling, no resting body passes the turn check's gate`, async (device) => {
  const world = await World.create({ device, ...worldOptions(pileLayout(COUNTS.start)), ccd: true, ccdTurnCompounds: true });
  try {
    const scene = buildCompounds(world, COUNTS.start, groundHeights());
    scene.fill();
    const { ccdMinSpeed, dt } = world.solver.params;
    let prevRest: boolean[] = scene.pile.map(() => false);
    let peak = 0, peakStep = 0, last = 0, lastSteps = 0, restingGated = 0;
    for (let s = 1; s <= 600; s++) {
      world.step();
      const g = gates(await world.solver.readBodies(), scene.pile, ccdMinSpeed, dt);
      const n = g.filter((x) => x.gate).length;
      if (n > peak) { peak = n; peakStep = s; }
      if (n > 0) last = s;
      if (s > 540) lastSteps += n;
      restingGated += g.filter((x, k) => x.gate && x.rest && prevRest[k]).length;
      prevRest = g.map((x) => x.rest);
    }
    assert.equal(world.error, null);
    console.log(`ccdTurnCompounds, the page's ${COUNTS.start} pour, 600 steps: the gate passed for at most ${peak} bodies (step ${peakStep}), the last at step ${last}, ${lastSteps} in the last 60 steps; resting bodies gated ${restingGated}`);
    assert.equal(restingGated, 0);
  } finally {
    world.destroy();
  }
});
