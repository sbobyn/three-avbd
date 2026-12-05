// frictionPenaltyReset (STE-3763, src/avbd3d/gpu/wgsl-friction-reset.ts): headless Dawn, M4 Max only. Module text and
// what the option refuses: tests/friction-reset-variant.test.ts. Logged cells (STE-3764's, the sticking rider, the full
// table): scripts/friction-reset.ts.
//
// Bounds, fixed by the lead on 2026-12-05 and stated before this file first ran. They were proposed AFTER a scratch run
// of the candidate variants (a script-level rewrite of solveWGSL, not committed; docs/FINDINGS.md "frictionPenaltyReset")
// had shown this variant's figures (settled 0.961×, rider 0.429 and 0.0000 m), so they are not blind.
// Box: a 0.3 m cube of density 1 (0.027 kg), contact μ 0.5, g 9.81, World level (Y up), as scripts/gpu-sliding-friction.ts.
//   1. A box rested 60 steps on a flat fixed floor, then given 2 m/s with its contact history kept (dt 1/60, 10
//      iterations): it stops (|v_x| < 1e-3 m/s) within 15% of Coulomb's v²/(2μg) = 0.4077 m (today 1.25×).
//   2. The rider (drive (c), x(k) = −4 + sin(k/30), dt 1/30, 10 iterations, startAtRest off): μ_eff over steps 1-20
//      (mean |Δv| over the steps still slipping at their end, over g·dt) in [0.40, 0.52] (the 40-iteration default's 0.443
//      less 10%, one-sided; 0.52 Coulomb's 0.5 plus the measure's step noise), and the slip beyond the Coulomb block over
//      steps 200→300 at most 0.01 m (STE-3761's 40-iteration match bound 0.0087, rounded up; today 0.0842).
//   3. Unchanged cells (#344's): the box given 2 m/s on a fresh contact stops within 15% of Coulomb at dt 1/60 and
//      1/30, 10 and 40 iterations, massPenalty on and off (8 cells); released on a fixed 30° incline its mean
//      acceleration over steps 30-150 is within 10% of g(sin 30° − 0.5 cos 30°) = 0.657 m/s² (10 and 40 iterations,
//      massPenalty on and off).
//   4. Must not get worse, with the option on:
//      - tests-gpu/avbd3d-gpu.gpu.test.ts's own bounds for its Stack and Pyramid ('GPU: stack and pyramid stand') and
//        its Dynamic and Static Friction ('GPU: dynamic friction follows Coulomb; static friction holds above tan
//        30°'), the same scenes through createGpuSim3D with the option;
//      - STE-3763's four reference cases on the GPU (z up, GpuSolver3D from the reference, dt 1/60, 10 iterations,
//        g 9.81, 600 steps, read every 10th step): stack of 10 (the top box's drift and drop from step 60), pile
//        3 × 3 × 3 (largest move from step 60), a 1 m box on a 20° incline (slid along the slope over steps 30-330),
//        pyramid of base 5 (largest move from step 60): each with the option at most the larger of 1.1× and +1 mm of
//        the same figure without it, and no more boxes out of column or fallen than without;
//      - the cloth pile test's four bounds (tests-gpu/cloth-pile.gpu.test.ts, the page's 8 sheets at 120 Hz) with the
//        World option;
//      - a card house (z up, GpuSolver3D from the reference, dt 1/60, 10 iterations): two A-frames of 0.05 × 1 × 1.2 m
//        cards leaning 20°, a lid, and a third A-frame on the lid (7 cards): with the option, every card within 2 cm
//        of its step-60 pose over steps 60-600 (read every 10th step), none falls (0.3 m lower). The scene was checked
//        to stand under the default before this was written (13.07 mm, none fell, read every 60th step; scratch).
// Added by the lead with the bounds, stated before the first run:
//   5. Slide then hold: a box rested 60 steps on a fixed 20° incline (μ 0.5) given 2 m/s up the slope with its contact
//      history kept (dt 1/60, 10 iterations): with the option it stops (its velocity up the slope ≤ 0) and then moves
//      at most 1 cm from that pose over the next 300 steps. Without the option: reported. Expected: both hold (the
//      reset makes a re-stuck contact re-ramp from PENALTY_MIN, but λ carries the static load).
//      MISSED with the option (99.8 mm) and without it (111.3 mm); see the second run below. Not asserted.
//   5'. Added after the first run by the lead's ruling (2026-12-05), replacing bound 5's assertion: after the stop, the
//      box with the option moves no farther than without it (no margin), and both come to rest (speed under 1e-3 m/s
//      in each of the last 60 of the 300 steps).
// Logged, not bounded: each bound's figure without the option.
//
// First run (2026-12-05): bounds 2, 3 (incline), 4 and 5 ran; bound 1 failed at 0× Coulomb with the option AND without
// it (#344 measured 1.25× without), and bound 5's stops came at steps 6 and 2. The harness's pushKeep built the
// reference body before setting its velocity, so the patch wrote the old velocity (0): no push happened in bounds 1 and
// 5. Fixed (the velocity is set first, as scripts/gpu-sliding-friction.ts does); the bounds are unchanged.
// Second run (2026-12-05, after the fix): bound 1 held (0.954× with the option, 1.254× without), the eight fresh cells
// held (0.921-0.962×), the incline held (0.656-0.657). Bound 5 MISSED: with the option the box stopped at step 16 and
// then moved 99.8 mm (without: step 16, 111.3 mm); expected both to hold, missed for both. A scratch trace (not part of
// this file) shows a slide back down the slope at 140 mm/s from the stop step, stuck after about 60 steps with the
// option (about 120 without), then still; rested without the push, both move 0.01 mm. Stopped for the lead's ruling:
// the miss is the default's, recorded and not fixed here (STE-3764); bound 5' asserts instead. Bounds 2 and 4 never
// used the push helper (only bounds 1, 3's fresh cells and 5 do), so their first-run figures stand.

import assert from 'node:assert/strict';
import { createGpuSim3D, GpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { addScaled3, normalize3, rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenePyramid } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import type { Body, Quat } from '../src/lib/index.ts';
import { buildClothPile, closestPair, pileOverBox, START, worldOptions } from '../examples/cloth-pile-scene.ts';
import { gpuTest } from './device.ts';

const G = 9.81, MU = 0.5, SIDE = 0.3;
const COULOMB_D = 4 / (2 * MU * G);
const COULOMB_A = G * (Math.sin(Math.PI / 6) - MU * Math.cos(Math.PI / 6));
const f = (x: number, d = 4) => x.toFixed(d);

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;

/** A velocity with the contact history kept: patchBody, freshContacts false (scripts/rider-reversal.ts `slide` h). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  // The reference body is built from the state, so after it is set (a first version built it before: it patched 0)
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

async function make(device: GPUDevice, dt: number, iterations: number, reset: boolean, massPenalty = true, startAtRest = true) {
  const world = await World.create({ device, maxBodies: 8, sleep: false, dt, iterations, gravity: [0, -G, 0], frictionPenaltyReset: reset });
  world.solver.params.massPenalty = massPenalty;
  world.solver.params.startAtRest = startAtRest;
  return world;
}

/** Bound 1 and 3: the flat slide's distance to stopping, as a share of Coulomb's. */
async function flat(device: GPUDevice, dt: number, iterations: number, reset: boolean, settled: boolean, massPenalty = true) {
  const world = await make(device, dt, iterations, reset, massPenalty);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU, ...(settled ? {} : { velocity: [2, 0, 0] as [number, number, number] }) })!;
    if (settled) {
      for (let s = 0; s < 60; s++) world.step();
      await world.read();
      pushKeep(world, box, [2, 0, 0]);
    } else await world.read();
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

gpuTest('frictionPenaltyReset: a settled slide stops within 15% of Coulomb; the eight fresh cells still do (bounds 1 and 3)', async (device) => {
  const on = await flat(device, 1 / 60, 10, true, true);
  const off = await flat(device, 1 / 60, 10, false, true);
  console.log(`settled slide, dt 1/60, 10 it: ${f(on, 3)}× Coulomb with the option, ${f(off, 3)}× without`);
  assert.ok(Math.abs(on - 1) <= 0.15, `settled ${on}× Coulomb`);
  const lines: string[] = [];
  for (const dt of [1 / 60, 1 / 30]) for (const iterations of [10, 40]) for (const massPenalty of [true, false]) {
    const r = await flat(device, dt, iterations, true, false, massPenalty);
    lines.push(`dt 1/${Math.round(1 / dt)} ${iterations} it massPenalty ${massPenalty ? 'on' : 'off'} ${f(r, 3)}×`);
    assert.ok(Math.abs(r - 1) <= 0.15, `fresh, ${lines[lines.length - 1]}`);
  }
  console.log(`fresh, with the option: ${lines.join('; ')}`);
});

/** A fixed ramp turned about z by `deg` (up the slope is +x along (cos, sin, 0)) and a box on it, 13 m up from its centre. */
function onRamp(world: World, deg: number) {
  const th = (deg * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const along: [number, number, number] = [Math.cos(th), Math.sin(th), 0];
  const normal: [number, number, number] = [-Math.sin(th), Math.cos(th), 0];
  const centre: [number, number, number] = [0, 10, 0];
  world.addBox({ size: [30, 1, 4], position: centre, rotation: q, fixed: true, friction: MU });
  const p0 = centre.map((c, i) => c + (deg === 30 ? 13 : 0) * along[i] + (0.5 + SIDE / 2) * normal[i]) as [number, number, number];
  const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU })!;
  const dot = (v: ArrayLike<number>) => v[0] * along[0] + v[1] * along[1] + v[2] * along[2];
  return { box, along, dot };
}

async function holdAfterSlide(device: GPUDevice, reset: boolean) {
  const world = await make(device, 1 / 60, 10, reset);
  try {
    const { box, along, dot } = onRamp(world, 20);
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    pushKeep(world, box, along.map((x) => 2 * x) as [number, number, number]);
    let stop = 0;
    for (let k = 1; k <= 120 && !stop; k++) {
      world.step();
      await world.read();
      if (dot(box.velocity) <= 0) stop = k;
    }
    const p = [...box.position];
    let worst = 0, restSpeed = 0;
    for (let k = 1; k <= 300; k++) {
      world.step();
      await world.read();
      worst = Math.max(worst, Math.hypot(box.position[0] - p[0], box.position[1] - p[1], box.position[2] - p[2]));
      if (k > 240) restSpeed = Math.max(restSpeed, Math.hypot(box.velocity[0], box.velocity[1], box.velocity[2]));
    }
    return { stop, worst, restSpeed };
  } finally {
    world.destroy();
  }
}

gpuTest('frictionPenaltyReset: the 30° incline within 10% of Coulomb in four cells; slide up a 20° incline, stop, come to rest no farther than without it (bounds 3 and 5\')', async (device) => {
  const lines: string[] = [];
  for (const iterations of [10, 40]) for (const massPenalty of [true, false]) {
    const world = await make(device, 1 / 60, iterations, true, massPenalty);
    try {
      const { box, dot } = onRamp(world, 30);
      const vs = [0];
      for (let k = 1; k <= 150; k++) {
        world.step();
        await world.read();
        vs.push(-dot(box.velocity));
      }
      const a = (vs[150] - vs[30]) / (120 / 60);
      lines.push(`${iterations} it massPenalty ${massPenalty ? 'on' : 'off'} ${f(a, 3)}`);
      assert.ok(Math.abs(a - COULOMB_A) <= 0.1 * COULOMB_A, `incline 30°, ${lines[lines.length - 1]} m/s²`);
    } finally {
      world.destroy();
    }
  }
  console.log(`incline 30° with the option (Coulomb ${f(COULOMB_A, 3)} m/s²): ${lines.join('; ')}`);
  const on = await holdAfterSlide(device, true);
  const off = await holdAfterSlide(device, false);
  console.log(`slide then hold, 20°: with the option stopped at step ${on.stop}, then moved ${f(on.worst * 1000, 3)} mm, last-60-step speed ${f(on.restSpeed * 1000, 3)} mm/s; without, step ${off.stop}, ${f(off.worst * 1000, 3)} mm, ${f(off.restSpeed * 1000, 3)} mm/s (bound 5, 10 mm: missed by both, not asserted)`);
  assert.ok(on.stop > 0 && off.stop > 0, 'stopped');
  assert.ok(on.worst <= off.worst, `bound 5': moved ${on.worst} m after stopping with the option, ${off.worst} m without`);
  assert.ok(on.restSpeed < 1e-3 && off.restSpeed < 1e-3, `bound 5': at rest, ${on.restSpeed} and ${off.restSpeed} m/s`);
});

const RDT = 1 / 30;
const SINE = (k: number) => -4 + Math.sin(k / 30);

/** Bound 2: rider-reversal's drive (c), startAtRest off. */
async function rider(device: GPUDevice, reset: boolean) {
  const world = await make(device, RDT, 10, reset, true, false);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const platform = world.addBox({ size: [2, 0.2, 2], position: [SINE(0), 1, -4], fixed: true, friction: MU })!;
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [SINE(0), 1.25, -4], friction: MU })!;
    const ps = [SINE(0)], rs = [SINE(0)], vr = [0];
    for (let k = 1; k <= 300; k++) {
      platform.moveTo([SINE(k), 1, -4]);
      world.step();
      await world.read();
      ps.push(platform.position[0]);
      rs.push(box.position[0]);
      vr.push(box.velocity[0]);
    }
    const dv: number[] = [];
    for (let k = 1; k <= 20; k++) if (Math.abs(vr[k] - (ps[k] - ps[k - 1]) / RDT) >= 1e-3) dv.push(Math.abs(vr[k] - vr[k - 1]));
    let u = 0, xb = ps[0];
    const block = [0];
    for (let k = 1; k <= 300; k++) {
      const v = (ps[k] - ps[k - 1]) / RDT, d = v - u;
      u = Math.abs(d) <= MU * G * RDT ? v : u + Math.sign(d) * MU * G * RDT;
      xb += u * RDT;
      block.push(xb - ps[k]);
    }
    const rel = (k: number) => rs[k] - ps[k];
    return { mu: dv.reduce((s, x) => s + x, 0) / Math.max(1, dv.length) / (G * RDT), slipping: dv.length, slip: Math.abs(rel(300) - rel(200) - (block[300] - block[200])) };
  } finally {
    world.destroy();
  }
}

gpuTest('frictionPenaltyReset: the rider at 10 iterations slides like the 40-iteration default (bound 2)', async (device) => {
  const on = await rider(device, true);
  const off = await rider(device, false);
  console.log(`rider, 10 it: with the option μ_eff ${f(on.mu, 3)} (${on.slipping} slipping), slip 200→300 ${f(on.slip)} m; without ${f(off.mu, 3)} (${off.slipping}), ${f(off.slip)} m`);
  assert.ok(on.mu >= 0.4 && on.mu <= 0.52, `μ_eff ${on.mu}`);
  assert.ok(on.slip <= 0.01, `slip ${on.slip} m`);
});

// ---- Bound 4: must not get worse ------------------------------------------------------------------------------------

async function runSim(device: GPUDevice, scene: string, frames: number): Promise<GpuSim3D> {
  const sim = createGpuSim3D(device, scene, {}, undefined, undefined, undefined, { frictionPenaltyReset: true });
  for (let i = 0; i < frames; i++) sim.step();
  await sim.sync();
  return sim;
}
const at = (sim: GpuSim3D, i: number) => sim.position(sim.solver.gpuIndex(i));
const speed = (b: Float32Array, i: number) => Math.hypot(b[i * BODY_FLOATS + 32], b[i * BODY_FLOATS + 33], b[i * BODY_FLOATS + 34]);

gpuTest('frictionPenaltyReset: the agreement tests\' stack, pyramid and friction scenes hold their own bounds with it (bound 4)', async (device) => {
  // 'GPU: stack and pyramid stand'
  const stack = await runSim(device, 'Stack', 300);
  const b = await stack.solver.readBodies();
  for (let i = 1; i < stack.bodyCount; i++) {
    const p = at(stack, i);
    assert.ok(Math.abs(p[2] - i) < 0.02 * i, `box ${i} z ${p[2]}`);
    assert.ok(Math.hypot(p[0], p[1]) < 1e-3, `box ${i} drifted`);
    const v = speed(b, stack.solver.gpuIndex(i));
    assert.ok(v < 0.1, `box ${i} speed ${v}`);
  }
  stack.destroy();
  const pyr = await runSim(device, 'Pyramid', 300);
  const top = at(pyr, pyr.bodyCount - 1);
  assert.ok(Math.abs(top[2] - 7.523) < 0.05, `top z ${top[2]} (reference 7.523)`);
  const pb = await pyr.solver.readBodies();
  for (let i = 0; i < pyr.bodyCount; i++) assert.ok(speed(pb, i) < 0.1, `brick ${i} speed ${speed(pb, i)}`);
  assert.equal(pyr.stats().clashes, 0);
  pyr.destroy();
  // 'GPU: dynamic friction follows Coulomb; static friction holds above tan 30°'
  const df = await runSim(device, 'Dynamic Friction', 300);
  for (let i = 0; i < 11; i++) {
    const slid = at(df, i + 1)[0];
    if (i === 10) {
      assert.ok(Math.abs(slid - 50) < 1e-3, `frictionless box slid ${slid}`);
      continue;
    }
    const mu = Math.sqrt((5 - i * 0.5) * 0.5);
    const expected = 100 / (2 * mu * 10);
    assert.ok(Math.abs(slid - expected) / expected < 0.15, `box ${i}: slid ${slid}, Coulomb ${expected}`);
  }
  df.destroy();
  const sf = await runSim(device, 'Static Friction', 600);
  const xs = Array.from({ length: 11 }, (_, i) => at(sf, i + 2)[0]);
  for (let k = 0; k < 120; k++) sf.step();
  await sf.sync();
  for (let i = 0; i < 11; i++) {
    const mu = Math.sqrt((i / 10) * 0.25 + 0.25);
    const p = at(sf, i + 2);
    if (mu > Math.tan(Math.PI / 6) + 0.01) {
      assert.ok(p[2] > 7, `box ${i} (mu ${mu.toFixed(3)}) left the ramp`);
      assert.ok(Math.abs(p[0] - xs[i]) < 0.005, `box ${i} creeps ${p[0] - xs[i]}`);
    } else if (mu < Math.tan(Math.PI / 6) - 0.01) {
      assert.ok(p[2] < 1.5, `box ${i} (mu ${mu.toFixed(3)}) is still on the ramp`);
    }
  }
  sf.destroy();
});

/** A reference scene stepped on the GPU 600 steps, read every 10th: each listed body's poses (z up). */
async function poses(device: GPUDevice, build: (s: Solver) => Rigid[], reset: boolean) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  const bodies = build(s);
  const g = new GpuSolver3D(device, s, { frictionPenaltyReset: reset });
  try {
    const slots = bodies.map((b) => g.gpuIndex(s.bodies.indexOf(b)));
    const out = new Map<number, number[][]>();
    for (let k = 1; k <= 600; k++) {
      g.step();
      if (k % 10 === 0) {
        const r = await g.readBodies();
        out.set(k, slots.map((j) => [r[j * BODY_FLOATS], r[j * BODY_FLOATS + 1], r[j * BODY_FLOATS + 2]]));
      }
    }
    return out;
  } finally {
    g.destroy();
  }
}
const ground = (s: Solver) => new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
const moved = (p: number[], q: number[]) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

/** STE-3763's four reference cases (scripts/friction-rescale.ts `cases`), their figures from the GPU's poses. */
async function cases(device: GPUDevice, reset: boolean) {
  const out: Record<string, { figure: number; lost: number }> = {};
  {
    const ps = await poses(device, (s) => { ground(s); return Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, MU, [0, 0, 1 + i])); }, reset);
    const top60 = ps.get(60)![9];
    let drift = 0, drop = 0, left = 0;
    for (const [k, p] of ps) if (k >= 60) {
      drift = Math.max(drift, Math.hypot(p[9][0] - top60[0], p[9][1] - top60[1]));
      drop = Math.max(drop, top60[2] - p[9][2]);
      left += p.filter((q) => Math.hypot(q[0], q[1]) > 0.5).length;
    }
    out['stack drift'] = { figure: drift, lost: left };
    out['stack drop'] = { figure: drop, lost: left };
  }
  const settle = (ps: Map<number, number[][]>) => {
    const p60 = ps.get(60)!;
    let worst = 0, fell = 0;
    for (const [k, p] of ps) if (k >= 60) p.forEach((q, i) => { worst = Math.max(worst, moved(q, p60[i])); if (p60[i][2] - q[2] > 0.5) fell++; });
    return { figure: worst, lost: fell };
  };
  out['pile'] = settle(await poses(device, (s) => {
    ground(s);
    const boxes: Rigid[] = [];
    for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) boxes.push(new Rigid(s, [1, 1, 1], 1, MU, [x * 1.02, y * 1.02, 1 + z]));
    return boxes;
  }, reset));
  {
    let down = vec3();
    const ps = await poses(device, (s) => {
      ground(s);
      const angle = (20 * Math.PI) / 180;
      const ramp = new Rigid(s, [40, 24, 1], 0, MU, [0, 0, 3]);
      ramp.positionAng.set([0, Math.sin(angle * 0.5), 0, Math.cos(angle * 0.5)]);
      down = normalize3(vec3(), rotate(vec3(), ramp.positionAng, [1, 0, 0]));
      const normal = normalize3(vec3(), rotate(vec3(), ramp.positionAng, [0, 0, 1]));
      if (down[2] > 0) down.forEach((v, i) => { down[i] = -v; });
      const p = addScaled3(vec3(), ramp.positionLin, down, -12);
      addScaled3(p, p, normal, 1.0);
      const box = new Rigid(s, [1, 1, 1], 1, MU, p);
      box.positionAng.set(ramp.positionAng);
      return [box];
    }, reset);
    const along = (q: number[]) => q[0] * down[0] + q[1] * down[1] + q[2] * down[2];
    const s30 = along(ps.get(30)![0]);
    let worst = 0;
    for (const [k, p] of ps) if (k >= 30 && k <= 330) worst = Math.max(worst, Math.abs(along(p[0]) - s30));
    out['incline 20°'] = { figure: worst, lost: 0 };
  }
  out['pyramid'] = settle(await poses(device, (s) => { scenePyramid(s, 5); s.dt = 1 / 60; s.gravity = -G; s.iterations = 10; return s.bodies.filter((b) => b.mass > 0); }, reset));
  return out;
}

gpuTest('frictionPenaltyReset: STE-3763\'s four reference cases are no worse on the GPU with it (bound 4)', async (device) => {
  const on = await cases(device, true);
  const off = await cases(device, false);
  for (const name of Object.keys(off)) {
    const a = on[name], b = off[name];
    console.log(`${name}: with the option ${f(a.figure * 1000, 3)} mm (lost ${a.lost}), without ${f(b.figure * 1000, 3)} mm (lost ${b.lost})`);
    assert.ok(a.figure <= Math.max(1.1 * b.figure, b.figure + 0.001), `${name}: ${a.figure} m against ${b.figure} m`);
    assert.ok(a.lost <= b.lost, `${name}: ${a.lost} out or fallen against ${b.lost}`);
  }
});

const T = 0.05, H = 1.2, LEAN = (20 * Math.PI) / 180;
function aframe(s: Solver, cx: number, z0: number): Rigid[] {
  return [1, -1].map((sg) => {
    const c = new Rigid(s, [T, 1, H], 1, MU, [cx + sg * ((H / 2) * Math.sin(LEAN) + T / (2 * Math.cos(LEAN))), 0, z0 + (H / 2) * Math.cos(LEAN) + (T / 2) * Math.sin(LEAN) + 0.002]);
    const a = -sg * LEAN;
    c.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
    return c;
  });
}
function cardHouse(s: Solver): Rigid[] {
  ground(s);
  const top = 0.5 + H * Math.cos(LEAN) + T * Math.sin(LEAN);
  const cards = [...aframe(s, -0.5, 0.5), ...aframe(s, 0.5, 0.5)];
  cards.push(new Rigid(s, [1.9, 1, T], 1, MU, [0, 0, top + T / 2 + 0.005]));
  cards.push(...aframe(s, 0, top + T + 0.005));
  return cards;
}

gpuTest('frictionPenaltyReset: a two-storey card house stands with it (bound 4)', async (device) => {
  const figures: string[] = [];
  for (const reset of [true, false]) {
    const ps = await poses(device, cardHouse, reset);
    const p60 = ps.get(60)!;
    let worst = 0, fell = 0;
    for (const [k, p] of ps) if (k >= 60) p.forEach((q, i) => { worst = Math.max(worst, moved(q, p60[i])); if (p60[i][2] - q[2] > 0.3) fell++; });
    figures.push(`${reset ? 'with' : 'without'} the option ${f(worst * 1000, 2)} mm, fell ${fell}`);
    if (reset) {
      assert.ok(worst <= 0.02, `a card moved ${worst} m`);
      assert.equal(fell, 0, 'none falls');
    }
  }
  console.log(`card house, largest move 60→600: ${figures.join('; ')}`);
});

gpuTest('frictionPenaltyReset: the cloth pile\'s 8 sheets hold their four bounds with it (bound 4)', async (device) => {
  const world = await World.create({ device, ...worldOptions(START), frictionPenaltyReset: true });
  try {
    const pile = buildClothPile(world, START);
    const r = pile.radius;
    let settled = Infinity;
    let finite = true;
    for (let s = 1; s <= 10; s++) {
      for (let k = Math.round(1 / world.dt); k > 0; k--) world.step();
      await world.read();
      const c = closestPair(pile.sheets, 2 * r, r);
      finite &&= c.finite;
      if (s >= 8) settled = Math.min(settled, c.min);
    }
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    const ratios = pileOverBox(pile).ratios.sort((a, b) => a - b);
    const median = ratios[ratios.length >> 1];
    console.log(`cloth pile ${START} sheets with the option: closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}), height median ${median.toFixed(2)}, ${counters.contacts} contacts`);
    assert.ok(finite, 'every particle finite');
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.ok(settled >= r, `closest pair ${settled} ≥ r ${r}`);
    assert.ok(ratios.length > 0 && median >= 0.8 && median <= 1.2, `height median ${median}`);
  } finally {
    world.destroy();
  }
});
