// frictionPenaltyReset (STE-3763, src/avbd3d/gpu/wgsl-friction-reset.ts): the cells the lead asked to be logged, not
// bounded (the bounds are tests-gpu/friction-reset.gpu.test.ts). Headless Dawn, World level (Y up), M4 Max only; poses,
// no timings. Box: a 0.3 m cube of density 1 (0.027 kg), contact μ 0.5, g 9.81, as scripts/gpu-sliding-friction.ts.
//
//   node --experimental-transform-types --no-warnings scripts/friction-reset.ts [table] [pullback] [sticky]
//
// Stated before the first run (2026-12-05):
//
// table     #344's table with the option on and off: the flat slide from 2 m/s (fresh, settled with history kept,
//           dropped through Body.set; dt 1/60 and 1/30; 10 and 40 iterations; massPenalty on), the distance to
//           stopping as a share of Coulomb's 0.4077 m and μ_eff over the slide's first 5 steps; the 30° incline's
//           acceleration (10 and 40 iterations); the rider (drive (c), startAtRest off, 10 and 40 iterations): μ_eff
//           over steps 1-20 and the slip beyond the block over 200→300. Expected with the option: every flat cell at
//           dt 1/60 within 15% of Coulomb; the dt 1/30 settled cells still short (STE-3764's pull-back is not this
//           option's); the incline unchanged; the rider at 40 iterations within the bounds the test holds at 10.
// pullback  STE-3764's cells (rested 60 steps on the flat floor, then 2 m/s with history kept, dt 1/30, 10 and 40
//           iterations), option on and off: slide steps 1-20 and every 50th step to 600, the distance from the push
//           and v_x, and the pull-back speed (the mean v_x over slide steps 13-16). Expected: the pull-back remains
//           with the option (it leaves the stick bits and so the anchors; the rows pulling back are clamped at their
//           bound), and is faster (its rows then carry PENALTY_MIN, not the 43 that converged it to about −0.11 m/s).
// sticky    A rider that should stick: rider-reversal's `gentle` drive, x(k) = −3 − cos(k/30) (from rest, platform
//           acceleration at most 1 m/s², under μg = 4.9), dt 1/30, 10 iterations, startAtRest on (the default), steps
//           1-90 (before its turning point at step 94), option on and off: the rider's slip relative to the platform
//           (largest |Δ(rider − platform)| from step 0) and the largest difference between the two runs' rider x.
//           Expected: no slip beyond 1 mm in either, and the two runs the same to 1e-6 m (no row reaches the cone,
//           so the reset never acts).

import { World } from '../src/lib/index.ts';
import type { Body } from '../src/lib/index.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import type { Quat } from '../src/lib/index.ts';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
  console.log('STOP: a software adapter');
  process.exit(1);
}
const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

const G = 9.81, MU = 0.5, SIDE = 0.3;
const COULOMB_D = 4 / (2 * MU * G);
const COULOMB_A = G * (Math.sin(Math.PI / 6) - MU * Math.cos(Math.PI / 6));
const f = (x: number, d = 4) => x.toFixed(d);
const opt = (on: boolean) => (on ? 'on ' : 'off');

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  // The reference body is built from the state, so after it is set (a first version built it before: it patched 0)
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

async function make(dt: number, iterations: number, reset: boolean, startAtRest = true) {
  const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt, iterations, gravity: [0, -G, 0], frictionPenaltyReset: reset });
  world.solver.params.startAtRest = startAtRest;
  return world;
}

type Start = 'fresh' | 'settled' | 'dropped';

/** The flat slide from 2 m/s; with `trace`, the distance and v_x at the listed slide steps. */
async function flat(dt: number, iterations: number, reset: boolean, start: Start, trace: number[] = []) {
  const world = await make(dt, iterations, reset);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU, ...(start === 'fresh' ? { velocity: [2, 0, 0] as [number, number, number] } : {}) })!;
    if (start !== 'fresh') {
      for (let s = 0; s < 60; s++) world.step();
      await world.read();
      if (start === 'settled') pushKeep(world, box, [2, 0, 0]);
      else box.set({ velocity: [2, 0, 0] });
    } else await world.read();
    const x0 = box.position[0];
    let v = 2, stop = 0;
    const dvs: number[] = [], rows: string[] = [], vx: number[] = [];
    const last = trace.length ? Math.max(...trace) : 600;
    for (let k = 1; k <= last; k++) {
      world.step();
      await world.read();
      const vk = box.velocity[0];
      vx[k] = vk;
      if (k <= 5 && Math.abs(vk) >= 1e-3) dvs.push(Math.abs(vk - v));
      if (trace.includes(k)) rows.push(`${k}: ${f(box.position[0] - x0)} m, v ${f(vk, 3)}`);
      v = vk;
      if (!stop && Math.abs(vk) < 1e-3) {
        stop = k;
        if (!trace.length) break;
      }
    }
    const mu = dvs.length ? dvs.reduce((s, x) => s + x, 0) / dvs.length / (G * dt) : NaN;
    return { d: box.position[0] - x0, stop, mu, rows, back: trace.length ? (vx[13] + vx[14] + vx[15] + vx[16]) / 4 : NaN };
  } finally {
    world.destroy();
  }
}

async function incline(iterations: number, reset: boolean) {
  const world = await make(1 / 60, iterations, reset);
  try {
    const th = Math.PI / 6;
    const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
    const along = [Math.cos(th), Math.sin(th), 0], normal = [-Math.sin(th), Math.cos(th), 0], centre = [0, 10, 0];
    world.addBox({ size: [30, 1, 4], position: centre as [number, number, number], rotation: q, fixed: true, friction: MU });
    const p0 = centre.map((c, i) => c + 13 * along[i] + (0.5 + SIDE / 2) * normal[i]) as [number, number, number];
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU })!;
    const vs = [0];
    for (let k = 1; k <= 150; k++) {
      world.step();
      await world.read();
      vs.push(-(box.velocity[0] * along[0] + box.velocity[1] * along[1]));
    }
    return (vs[150] - vs[30]) / 2;
  } finally {
    world.destroy();
  }
}

const RDT = 1 / 30;
async function rider(iterations: number, reset: boolean, traj: (k: number) => number, steps: number, startAtRest: boolean) {
  const world = await make(RDT, iterations, reset, startAtRest);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const platform = world.addBox({ size: [2, 0.2, 2], position: [traj(0), 1, -4], fixed: true, friction: MU })!;
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [traj(0), 1.25, -4], friction: MU })!;
    const ps = [traj(0)], rs = [traj(0)], vr = [0];
    for (let k = 1; k <= steps; k++) {
      platform.moveTo([traj(k), 1, -4]);
      world.step();
      await world.read();
      ps.push(platform.position[0]);
      rs.push(box.position[0]);
      vr.push(box.velocity[0]);
    }
    return { ps, rs, vr };
  } finally {
    world.destroy();
  }
}

if (want('table')) {
  console.log(`table: flat (Coulomb ${f(COULOMB_D)} m), distance to stopping and μ_eff over slide steps 1-5`);
  for (const dt of [1 / 60, 1 / 30]) for (const iterations of [10, 40]) for (const start of ['fresh', 'settled', 'dropped'] as const) {
    const cells: string[] = [];
    for (const reset of [true, false]) {
      const r = await flat(dt, iterations, reset, start);
      cells.push(`${opt(reset)} ${f(r.d / COULOMB_D, 3)}× (μ_eff ${f(r.mu, 3)}${r.stop ? '' : ', not stopped'})`);
    }
    console.log(`  dt 1/${Math.round(1 / dt)}, ${iterations} it, ${start.padEnd(7)}: ${cells.join(' | ')}`);
  }
  for (const iterations of [10, 40]) {
    const on = await incline(iterations, true), off = await incline(iterations, false);
    console.log(`  incline 30°, ${iterations} it: on ${f(on, 3)} | off ${f(off, 3)} m/s² (Coulomb ${f(COULOMB_A, 3)})`);
  }
  const SINE = (k: number) => -4 + Math.sin(k / 30);
  for (const iterations of [10, 40]) {
    const cells: string[] = [];
    for (const reset of [true, false]) {
      const { ps, rs, vr } = await rider(iterations, reset, SINE, 300, false);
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
      cells.push(`${opt(reset)} μ_eff ${f(dv.reduce((s, x) => s + x, 0) / Math.max(1, dv.length) / (G * RDT), 3)}, slip ${f(Math.abs(rel(300) - rel(200) - (block[300] - block[200])))} m`);
    }
    console.log(`  rider (c), startAtRest off, ${iterations} it: ${cells.join(' | ')}`);
  }
}

if (want('pullback')) {
  const steps = [...Array.from({ length: 20 }, (_, i) => i + 1), ...Array.from({ length: 12 }, (_, i) => 50 * (i + 1))];
  for (const iterations of [10, 40]) for (const reset of [true, false]) {
    const r = await flat(1 / 30, iterations, reset, 'settled', steps);
    console.log(`pullback dt 1/30, ${iterations} it, option ${opt(reset)}: first stop at step ${r.stop || 'never'}; pull-back speed (mean v_x, steps 13-16) ${f(r.back, 3)} m/s; at 600 ${f(r.d)} m from the push`);
    console.log(`  ${r.rows.join(' | ')}`);
  }
}

if (want('sticky')) {
  const GENTLE = (k: number) => -3 - Math.cos(k / 30);
  const runs = [];
  for (const reset of [true, false]) runs.push(await rider(10, reset, GENTLE, 90, true));
  for (const [i, reset] of [true, false].entries()) {
    const { ps, rs } = runs[i];
    let slip = 0;
    for (let k = 1; k <= 90; k++) slip = Math.max(slip, Math.abs(rs[k] - ps[k] - (rs[0] - ps[0])));
    console.log(`sticky (gentle drive, startAtRest on, 10 it, steps 1-90), option ${opt(reset)}: largest slip relative to the platform ${f(slip * 1000, 3)} mm`);
  }
  let diff = 0;
  for (let k = 0; k <= 90; k++) diff = Math.max(diff, Math.abs(runs[0].rs[k] - runs[1].rs[k]));
  console.log(`sticky: largest difference in the rider's x between the two runs ${diff.toExponential(2)} m`);
}
