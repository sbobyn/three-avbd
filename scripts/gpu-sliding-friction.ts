// STE-3763, GPU measurement only: where does the GPU's slow sliding friction live? Headless Dawn, World level (Y up),
// GPU defaults otherwise, M4 Max only. No shader or src/ change. Poses and contact records, no timings. The reference
// side is docs/FINDINGS.md 2026-12-05 "frictionRescale" (scripts/friction-rescale.ts); the GPU's rider figures are
// "A rider left behind on a reversing platform" (scripts/rider-reversal.ts).
//
//   node --experimental-transform-types --no-warnings scripts/gpu-sliding-friction.ts [flat] [incline] [rider] [trace]
//   (`trace`, added after the first run, runs only when named.)
//
// Box: a 0.3 m cube of density 1 (0.027 kg, the rider's), friction 0.5 on it and on its support (contact μ 0.5),
// gravity 9.81. Every run prints the adapter first and stops if it is a software one. A cell is a run; `massPenalty`
// is world.solver.params.massPenalty (on by default; on the GPU it floors only the normal row at m/dt²: friction rows
// start at PENALTY_MIN either way, FRICTION_MASS_PENALTY being off), kept as a control in every part.
// Penalty readout (world.solver.readContactList(), the box's pair): the largest tangential penalty over its contacts,
// the largest normal penalty, and Σ|λ_t| / (μ Σ|λ_n|) (1: at the cone).
//
// Stated before the first run (2026-12-05, plan approved by the lead with its additions):
//
// flat   (i) A box on a fixed floor given 2 m/s along x. Coulomb: it stops in v²/(2μg) = 0.4077 m. Cells: dt 1/60 and
//        1/30 × 10 and 40 iterations × massPenalty on and off × three starts:
//          fresh    the box made at rest on the floor with 2 m/s: its contact is new at step 1.
//          settled  at rest 60 steps, then 2 m/s with its contact history kept (patchBody, freshContacts false, as
//                   rider-reversal's `slide` h).
//          dropped  at rest 60 steps, then 2 m/s through Body.set, whose patch drops the contact history (as `slide`
//                   f): the lead's cell separating "carried penalty" from "carried anchors/λ".
//        Reported: the distance to stopping (|v_x| < 1e-3 m/s, at most 600 steps) against Coulomb, μ_eff over the
//        slide's first 5 steps (mean |Δv_x| a step over g·dt; steps that end stopped are left out), and the penalty
//        readout just before the push (settled, dropped) and at slide steps 1, 2, 3, 5, 10 and 20.
//        Expected:
//          - fresh: within 15% of 0.4077 m in every cell (the GPU's Dynamic Friction test holds 15%; a fresh contact's
//            friction rows start at PENALTY_MIN). A fresh cell outside 15% stops the script (the lead rules).
//          - settled: weak; at dt 1/30, 10 iterations at least 2× Coulomb (STE-3761's still floor lost 0.056 m/s a
//            step against 0.1635 with history kept), at 40 iterations about 1.2×; at dt 1/60 nearer Coulomb than at
//            1/30. The tangential penalty before the push well above PENALTY_MIN (the ramp while sticking; the rider
//            carried 120-386), then not ramping while clamped (it can only decay, by γ a step).
//          - dropped: as fresh (within 15% of Coulomb, tangential penalty near PENALTY_MIN at slide step 1). Written
//            as the lead asked; one figure from before bears on it: `slide` f at 0.5 m/s (dt 1/30, 10 iterations)
//            stopped in 10 steps against Coulomb's 3-4, no faster than h's 8.
//          - massPenalty off: within 10% of on in every cell (the control).
//        Stop: the box loses its floor contact before it stops: the script stops there and reports.
//
// incline (ii) A box released at rest on a fixed 30° ramp (30 × 1 × 4 m, turned about z; the box turned with it, 13 m
//        up the slope from the ramp's centre). Coulomb: a = g(sin 30° − 0.5 cos 30°) = 0.657 m/s². Cells: dt 1/60 ×
//        10 and 40 iterations × massPenalty on and off. Reported: the mean acceleration along the slope over steps
//        30-150 and its μ_eff (g sin 30° − a)/(g cos 30°), and the penalty readout at steps 1, 30, 90 and 150.
//        Expected: within 10% of 0.657 in every cell (the rows clamp from the first step, so the tangential penalty
//        never ramps); massPenalty off within 10% of on. (STE-3763's "about 2.6 m/s²" was my extrapolation from
//        Stage 1's 2D figures, not a GPU measurement; this replaces it.) A miss here is reported, not a stop.
//        Stop: the box loses the ramp contact or leaves the ramp before step 150.
//
// rider  (iii) STE-3761's rider on drive (c) (moveTo(x(k)) before each step, x(k) = −4 + sin(k/30), dt 1/30;
//        rider-reversal's scene), startAtRest off. Cells: 10 and 40 iterations × massPenalty on and off. Reported:
//        μ_eff over steps 1-20 (the reference script's definition: mean |Δv| over the steps still slipping at their
//        end, |v_rider − v_platform| ≥ 1e-3 m/s, over g·dt), the slip beyond the Coulomb block over steps 200→300
//        (rider-reversal's), and the penalty readout at steps 1, 3, 10, 20, 100, 200 and 300.
//        Expected: 10 iterations, massPenalty on: μ_eff 0.19 ± 0.02 and slip 0.0842 ± 0.005 m (the recorded figures);
//        40 iterations: μ_eff about 0.4 and slip under 0.01 m; massPenalty off within 10% of on.
//        Stop: the rider loses the platform contact.
//
// What it would mean (the lead's rule): fresh at Coulomb and settled weak, with the penalty readout showing a ramped
// tangential penalty carried into the slide, puts the clamped row's stiffness back in play on the GPU, on still
// supports too; if (i) and (ii) match Coulomb and only (iii) is weak, the defect needs a moving support. A GPU variant
// is the lead's decision after the table.

import { World } from '../src/lib/index.ts';
import type { Body, Quat } from '../src/lib/index.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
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

/** What this script reaches past the public API for: the body slot, and patchBody with the history kept. */
type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
const rigid = (w: World, b: Body) => (w as unknown as { rigid(b: Body): Rigid }).rigid(b);

function stop(why: string): never {
  console.log(`STOP: ${why}`);
  process.exit(1);
}

interface Readout { n: number; penT: number; penN: number; cone: number }

/** The box's pair (slots a > b) in the last step's contacts. */
async function readout(world: World, x: Body, y: Body): Promise<Readout> {
  const [a, b] = [raw(x).index, raw(y).index].sort((p, q) => q - p);
  const cs = (await world.solver.readContactList()).filter((c) => c.a === a && c.b === b);
  const lamN = cs.reduce((s, c) => s + Math.abs(c.lam[0]), 0);
  const lamT = cs.reduce((s, c) => s + Math.hypot(c.lam[1], c.lam[2]), 0);
  return {
    n: cs.length,
    penT: cs.reduce((m, c) => Math.max(m, c.pen[1], c.pen[2]), 0),
    penN: cs.reduce((m, c) => Math.max(m, c.pen[0]), 0),
    cone: lamN > 0 ? lamT / (MU * lamN) : NaN,
  };
}
const fr = (r: Readout) => `${r.n} pts, pen_t ${r.penT.toPrecision(3)}, pen_n ${r.penN.toPrecision(3)}, cone ${r.cone.toFixed(2)}`;
const f = (x: number, d = 4) => x.toFixed(d);

/** Sets a velocity keeping the contact history: patchBody with freshContacts false (rider-reversal's `slide` h). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid(world, b), { freshContacts: false });
}

async function make(dt: number, iterations: number, massPenalty: boolean, startAtRest = true) {
  const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt, iterations, gravity: [0, -G, 0] });
  world.solver.params.massPenalty = massPenalty;
  world.solver.params.startAtRest = startAtRest;
  return world;
}

// ---- (i) Flat floor ------------------------------------------------------------------------------------------------

type Start = 'fresh' | 'settled' | 'dropped';
const SLIDE_READ = [1, 2, 3, 5, 10, 20];

async function flat(dt: number, iterations: number, massPenalty: boolean, start: Start) {
  const world = await make(dt, iterations, massPenalty);
  try {
    const floor = world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU })!;
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU, ...(start === 'fresh' ? { velocity: [2, 0, 0] as [number, number, number] } : {}) })!;
    let before: Readout | null = null;
    if (start !== 'fresh') {
      for (let s = 0; s < 60; s++) world.step();
      await world.read();
      before = await readout(world, box, floor);
      if (start === 'settled') pushKeep(world, box, [2, 0, 0]);
      else box.set({ velocity: [2, 0, 0] });
    } else await world.read();
    const x0 = box.position[0];
    const reads: string[] = [];
    let v = 2, steps = 0;
    const dvs: number[] = [];
    for (let k = 1; k <= 600; k++) {
      world.step();
      await world.read();
      const r = await readout(world, box, floor);
      const vk = box.velocity[0];
      if (r.n === 0) stop(`flat dt 1/${Math.round(1 / dt)}, ${iterations} it, massPenalty ${massPenalty}, ${start}: the box lost its floor contact at slide step ${k} (v ${f(vk)})`);
      if (k <= 5 && Math.abs(vk) >= 1e-3) dvs.push(Math.abs(vk - v));
      if (SLIDE_READ.includes(k)) reads.push(`${k}: ${fr(r)}`);
      v = vk;
      steps = k;
      if (Math.abs(vk) < 1e-3) break;
    }
    const d = box.position[0] - x0;
    const mu = dvs.length ? dvs.reduce((s, x) => s + x, 0) / dvs.length / (G * dt) : NaN;
    return { d, ratio: d / COULOMB_D, steps, stopped: Math.abs(v) < 1e-3, mu, before, reads };
  } finally {
    world.destroy();
  }
}

if (want('flat')) {
  console.log(`flat (i): 2 m/s, Coulomb ${f(COULOMB_D)} m`);
  for (const dt of [1 / 60, 1 / 30]) {
    for (const iterations of [10, 40]) {
      for (const massPenalty of [true, false]) {
        for (const start of ['fresh', 'settled', 'dropped'] as const) {
          const r = await flat(dt, iterations, massPenalty, start);
          const tag = `dt 1/${Math.round(1 / dt)}, ${iterations} it, massPenalty ${massPenalty ? 'on' : 'off'}, ${start}`;
          console.log(`  ${tag}: slid ${f(r.d)} m (${f(r.ratio, 2)}× Coulomb) in ${r.steps} steps${r.stopped ? '' : ', NOT stopped'}; μ_eff slide steps 1-5 ${f(r.mu, 3)}`);
          if (r.before) console.log(`    before the push: ${fr(r.before)}`);
          console.log(`    slide ${r.reads.join(' | ')}`);
          if (start === 'fresh' && Math.abs(r.ratio - 1) > 0.15) stop(`a fresh cell outside 15% of Coulomb (${tag})`);
        }
      }
    }
  }
}

// ---- (ii) Incline --------------------------------------------------------------------------------------------------

async function incline(iterations: number, massPenalty: boolean) {
  const dt = 1 / 60;
  const world = await make(dt, iterations, massPenalty);
  try {
    const th = Math.PI / 6;
    const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
    // Turned about z by +30°: the ramp's x axis is (cos, sin, 0), so up the slope is +x; its top normal (−sin, cos, 0)
    const along: [number, number, number] = [Math.cos(th), Math.sin(th), 0];
    const normal: [number, number, number] = [-Math.sin(th), Math.cos(th), 0];
    const centre: [number, number, number] = [0, 10, 0];
    const ramp = world.addBox({ size: [30, 1, 4], position: centre, rotation: q, fixed: true, friction: MU })!;
    const lift = 0.5 + SIDE / 2;
    const p0 = centre.map((c, i) => c + 13 * along[i] + lift * normal[i]) as [number, number, number];
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU })!;
    const down = along.map((x) => -x);
    const vs: number[] = [0];
    const reads: string[] = [];
    for (let k = 1; k <= 150; k++) {
      world.step();
      await world.read();
      const r = await readout(world, box, ramp);
      const tag = `incline ${iterations} it, massPenalty ${massPenalty}`;
      if (r.n === 0) stop(`${tag}: the box lost the ramp contact at step ${k}`);
      const s = box.position.reduce((t, x, i) => t + (x - centre[i]) * along[i], 0);
      if (s < -15) stop(`${tag}: the box left the ramp at step ${k}`);
      vs.push(box.velocity.reduce((t, x, i) => t + x * down[i], 0));
      if ([1, 30, 90, 150].includes(k)) reads.push(`${k}: ${fr(r)}`);
    }
    const a = (vs[150] - vs[30]) / (120 * dt);
    return { a, mu: (G * Math.sin(th) - a) / (G * Math.cos(th)), reads };
  } finally {
    world.destroy();
  }
}

if (want('incline')) {
  console.log(`incline (ii): 30°, Coulomb ${f(COULOMB_A, 3)} m/s²`);
  for (const iterations of [10, 40]) {
    for (const massPenalty of [true, false]) {
      const r = await incline(iterations, massPenalty);
      const within = Math.abs(r.a - COULOMB_A) <= 0.1 * COULOMB_A;
      console.log(`  ${iterations} it, massPenalty ${massPenalty ? 'on' : 'off'}: a ${f(r.a, 3)} m/s² (${within ? 'within' : 'OUTSIDE'} 10%), μ_eff ${f(r.mu, 3)}`);
      console.log(`    ${r.reads.join(' | ')}`);
    }
  }
}

// ---- (iii) The rider -----------------------------------------------------------------------------------------------

const RDT = 1 / 30;
const SINE = (k: number) => -4 + Math.sin(k / 30);
const RIDER_READ = [1, 3, 10, 20, 100, 200, 300];

/** rider-reversal's block: on the platform's x as read after each step. */
function coulomb(ps: number[]): number[] {
  let u = 0, x = ps[0];
  const rel = [0];
  for (let k = 1; k < ps.length; k++) {
    const v = (ps[k] - ps[k - 1]) / RDT;
    const d = v - u;
    u = Math.abs(d) <= MU * G * RDT ? v : u + Math.sign(d) * MU * G * RDT;
    x += u * RDT;
    rel.push(x - ps[k]);
  }
  return rel;
}

async function rider(iterations: number, massPenalty: boolean) {
  const world = await make(RDT, iterations, massPenalty, false);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const platform = world.addBox({ size: [2, 0.2, 2], position: [SINE(0), 1, -4], fixed: true, friction: MU })!;
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [SINE(0), 1.25, -4], friction: MU })!;
    const ps = [SINE(0)], rs = [SINE(0)], vr = [0];
    const reads: string[] = [];
    for (let k = 1; k <= 300; k++) {
      platform.moveTo([SINE(k), 1, -4]);
      world.step();
      await world.read();
      const r = await readout(world, box, platform);
      if (r.n === 0) stop(`rider ${iterations} it, massPenalty ${massPenalty}: lost the platform contact at step ${k}`);
      ps.push(platform.position[0]);
      rs.push(box.position[0]);
      vr.push(box.velocity[0]);
      if (RIDER_READ.includes(k)) reads.push(`${k}: ${fr(r)}`);
    }
    const dv: number[] = [];
    for (let k = 1; k <= 20; k++) {
      const vp = (ps[k] - ps[k - 1]) / RDT;
      if (Math.abs(vr[k] - vp) >= 1e-3) dv.push(Math.abs(vr[k] - vr[k - 1]));
    }
    const mu = dv.length ? dv.reduce((s, x) => s + x, 0) / dv.length / (G * RDT) : NaN;
    const block = coulomb(ps);
    const rel = (k: number) => rs[k] - ps[k];
    const slip = Math.abs(rel(300) - rel(200) - (block[300] - block[200]));
    return { mu, slipping: dv.length, slip, reads };
  } finally {
    world.destroy();
  }
}

if (want('rider')) {
  console.log('rider (iii): drive (c), startAtRest off');
  for (const iterations of [10, 40]) {
    for (const massPenalty of [true, false]) {
      const r = await rider(iterations, massPenalty);
      console.log(`  ${iterations} it, massPenalty ${massPenalty ? 'on' : 'off'}: μ_eff 1-20 ${f(r.mu, 3)} (${r.slipping} slipping steps); slip beyond the block 200→300 ${f(r.slip)} m`);
      console.log(`    ${r.reads.join(' | ')}`);
    }
  }
}

// ---- trace: added 2026-12-05 after the first run (not one of the stated measures) -----------------------------------
// The settled cells at dt 1/30 stopped short of Coulomb (0.68×, and 0.01× at 40 iterations). This prints, for the
// settled start at both dt and both iteration counts (massPenalty on), slide steps 1-16: the distance from the push,
// v_x, how many of the pair's contacts carry the stick bit, and the largest tangential penalty.

if (parts.includes('trace')) {
  for (const dt of [1 / 30, 1 / 60]) {
    for (const iterations of [10, 40]) {
      const world = await make(dt, iterations, true);
      try {
        const floor = world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU })!;
        const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU })!;
        for (let s = 0; s < 60; s++) world.step();
        await world.read();
        const x0 = box.position[0];
        const [a, b] = [raw(box).index, raw(floor).index];
        const sticks = async () => (await world.solver.readContactList()).filter((c) => c.a === a && c.b === b);
        const pre = await sticks();
        pushKeep(world, box, [2, 0, 0]);
        const out: string[] = [];
        for (let k = 1; k <= 16; k++) {
          world.step();
          await world.read();
          const cs = await sticks();
          out.push(`${k}: ${f(box.position[0] - x0)} m, v ${f(box.velocity[0], 3)}, stick ${cs.filter((c) => c.stick).length}/${cs.length}, pen_t ${Math.max(...cs.map((c) => Math.max(c.pen[1], c.pen[2]))).toPrecision(3)}`);
        }
        console.log(`trace dt 1/${Math.round(1 / dt)}, ${iterations} it, settled (before the push: stick ${pre.filter((c) => c.stick).length}/${pre.length})\n  ${out.join('\n  ')}`);
      } finally {
        world.destroy();
      }
    }
  }
}
