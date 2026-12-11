// frictionPenaltyCap (STE-3763, src/avbd3d/gpu/wgsl-friction-reset.ts): headless Dawn, M4 Max only. Module text and
// what the option refuses: tests/friction-cap-variant.test.ts. Where it comes from: scripts/friction-reset-throws.ts
// (its variant `normal`) and docs/FINDINGS.md 2026-12-06 "Why `frictionPenaltyReset` throws".
//
// Bounds, stated 2026-12-06 before this file first ran. They are not blind: the script's override of the same rule had
// shown −3.6% on the settled slide, 0 of 5 runs with a body lost on Brick Walls 27k, and rider gaps of 3.6-3.7 mm.
//   1. The lead's bar: a 0.3 m box of density 1, μ 0.5, rested 60 steps on a flat floor and given 2 m/s with its
//      contact history kept (dt 1/60, 10 iterations) stops within 10% of Coulomb's 0.4077 m with the option. Logged:
//      without it (known 1.25×).
//   2. Brick Walls 27k (brickGables(s, 8, 16, 20, [2, 5]), 3 iterations, `clashFallback: 'serial'` so that the run
//      repeats), 300 steps, bodies read every 10: with the option no dynamic body is ever not finite, over 1 km from
//      the origin, or faster than 100 m/s with over 60 m/s of it not downward (which a fall cannot give). The same
//      run with frictionPenaltyReset in its place has at least one (known: from read 50, 325.8 m/s), so the measure
//      can fail.
//   3. The rider (scripts/rider-reversal.ts drive (c): a 0.3 m box on a 2 × 0.2 × 2 m platform moved by moveTo to
//      x(k) = −4 + sin(k/30) before each step, dt 1/30, 10 iterations, startAtRest off), 300 steps: its largest gap
//      from the Coulomb block (sticks while |Δv| ≤ μg·dt, else gains μg·dt towards the platform's velocity) is under
//      0.03 m. Logged: without the option (known 0.086 m).

import assert from 'node:assert/strict';
import { brickGables } from '../src/avbd3d/bench-scenes.ts';
import { B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { gpuParams3D, GpuSolver3D, type GpuSolverOptions, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/index.ts';
import type { Body } from '../src/lib/index.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { gpuTest } from './device.ts';

const G = 9.81, MU = 0.5, SIDE = 0.3;
const COULOMB_D = 4 / (2 * MU * G);

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
/** A velocity with the contact history kept (tests-gpu/friction-reset.gpu.test.ts pushKeep). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

async function slide(device: GPUDevice, extra: Partial<WorldOptions>): Promise<number> {
  const world = await World.create({ device, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0], ...extra });
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU })!;
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    pushKeep(world, box, [2, 0, 0]);
    const x0 = box.position[0];
    for (let k = 1; k <= 600; k++) {
      world.step();
      await world.read();
      if (Math.abs(box.velocity[0]) < 1e-3) break;
    }
    return (box.position[0] - x0) / COULOMB_D;
  } finally {
    world.destroy();
  }
}

gpuTest('frictionPenaltyCap, bound 1: a settled slide stops within 10% of Coulomb', async (device) => {
  const on = await slide(device, { frictionPenaltyCap: true }), off = await slide(device, {});
  console.log(`settled slide, dt 1/60, 10 it: ${on.toFixed(3)}× Coulomb with frictionPenaltyCap, ${off.toFixed(3)}× without`);
  assert.ok(Math.abs(on - 1) <= 0.10, `${on}× Coulomb`);
});

/** Brick Walls 27k for 300 steps: bodies thrown (the header's measure) at any read, and the fastest. */
async function walls(device: GPUDevice, options: GpuSolverOptions): Promise<{ thrown: number; fastest: number; first: number }> {
  const ref = new Solver();
  brickGables(ref, 8, 16, 20, [2, 5]);
  const solver = new GpuSolver3D(device, ref, { bodyCapacity: ref.bodies.length + 16, clashFallback: 'serial', ...options });
  const params = { ...gpuParams3D(), ...backendParams3D('gpu'), iterations: 3, up: REF_UP };
  try {
    const thrown = new Set<number>();
    let fastest = 0, first = -1;
    for (let s = 1; s <= 300; s++) {
      Object.assign(solver.params, params);
      solver.step();
      if (s % 10) continue;
      solver.adapt(await solver.readCounters());
      const b = await solver.readBodies();
      for (let i = 0; i < Math.floor(b.length / BODY_FLOATS); i++) {
        const o = i * BODY_FLOATS;
        if (!(b[o + B_SIZE + 3] > 0)) continue;
        const v = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]), notDown = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], Math.max(0, b[o + B_VEL + 2]));
        if (Number.isFinite(v)) fastest = Math.max(fastest, v);
        const gone = ![b[o], b[o + 1], b[o + 2]].every(Number.isFinite) || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000;
        if (gone || !Number.isFinite(v) || (v > 100 && notDown > 60)) { thrown.add(i); if (first < 0) first = s; }
      }
    }
    return { thrown: thrown.size, fastest, first };
  } finally {
    solver.destroy();
  }
}

gpuTest('frictionPenaltyCap, bound 2: Brick Walls 27k throws no brick in 300 steps; frictionPenaltyReset does', async (device) => {
  const cap = await walls(device, { frictionPenaltyCap: true }), reset = await walls(device, { frictionPenaltyReset: true });
  console.log(`Brick Walls 27k, 300 steps: frictionPenaltyCap thrown ${cap.thrown}, fastest ${cap.fastest.toFixed(1)} m/s; frictionPenaltyReset thrown ${reset.thrown} (first at read ${reset.first}), fastest ${reset.fastest.toFixed(1)} m/s`);
  assert.equal(cap.thrown, 0);
  assert.ok(reset.thrown >= 1, 'the reset throws here, so the measure can fail');
});

async function rider(device: GPUDevice, extra: Partial<WorldOptions>): Promise<number> {
  const dt = 1 / 30;
  const world = await World.create({ device, maxBodies: 8, sleep: false, dt, iterations: 10, gravity: [0, -G, 0], ...extra });
  world.solver.params.startAtRest = false;
  try {
    const x = (k: number) => -4 + Math.sin(k / 30);
    const platform = world.addBox({ size: [2, 0.2, 2], position: [x(0), -0.1, 0], fixed: true, friction: MU })!;
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [x(0), SIDE / 2, 0], friction: MU })!;
    let block = x(0), blockV = 0, last = x(0), gap = 0;
    for (let k = 1; k <= 300; k++) {
      platform.moveTo([x(k), -0.1, 0]);
      world.step();
      await world.read();
      const px = platform.position[0], pv = (px - last) / dt;
      last = px;
      const dv = pv - blockV, lim = MU * G * dt;
      blockV += Math.abs(dv) <= lim ? dv : Math.sign(dv) * lim;
      block += blockV * dt;
      gap = Math.max(gap, Math.abs(box.position[0] - block));
    }
    return gap;
  } finally {
    world.destroy();
  }
}

gpuTest('frictionPenaltyCap, bound 3: the rider stays within 0.03 m of the Coulomb block at 10 iterations', async (device) => {
  const on = await rider(device, { frictionPenaltyCap: true }), off = await rider(device, {});
  console.log(`rider, sine drive, dt 1/30, 10 it, startAtRest off: largest gap ${on.toFixed(4)} m with frictionPenaltyCap, ${off.toFixed(4)} m without`);
  assert.ok(on < 0.03, `${on} m`);
});
