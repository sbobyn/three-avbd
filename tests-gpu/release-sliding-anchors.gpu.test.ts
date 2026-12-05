// releaseSlidingAnchors (STE-3764, src/avbd3d/gpu/wgsl-release-sliding-anchors.ts; the reference's
// Solver.releaseSlidingAnchors): headless Dawn, M4 Max only. Module text and refusals:
// tests/release-sliding-anchors-variant.test.ts; the reference's bound 7: tests/release-sliding-anchors-ref.test.ts.
// Mechanism evidence (the readout, the reference, the variants): scripts/release-sliding-anchors.ts.
//
// Bounds 1-8, fixed by the lead on 2026-12-05 and stated before this file first ran. They were proposed AFTER a scratch
// run of the variant (a rewrite of the contacts module through shaders.contacts; docs/FINDINGS.md
// "releaseSlidingAnchors") had shown its figures (≤ 0.21 mm along the slide after a stop; the stack, pile and a box
// at rest within 0.01 mm of the default). Margins 3 (+0.02) and 4 (−0.02, +1 mm) were set after those figures were seen.
// Every bound runs in two arms: the option alone against the default, and the option with frictionPenaltyReset
// against frictionPenaltyReset alone ("the default" below is that arm's comparator).
// Box: a 0.3 m cube of density 1 (0.027 kg), contact μ 0.5, g 9.81; World level (Y up) unless stated.
//   1. Pull-back: a box rested 60 steps on a flat fixed floor, given 2 m/s with its contact history kept, dt 1/30 and
//      1/60, 10 and 40 iterations: from the stop (the first step with v_x ≤ 0) its move along the slide over the next
//      300 steps is under 1 mm. Its move along the normal is logged, not bounded.
//   2. Incline slide-back: a box rested 60 steps on a fixed 20° incline (μ 0.5), given 2 m/s up the slope with its
//      history kept, dt 1/60, 10 and 40 iterations: from the stop its move along the slope over the next 300 steps is
//      at most 10 mm: the discrete Coulomb worst case (kinetic friction for the whole stop step, v = −g(sin 20° +
//      μ cos 20°) dt = −0.133 m/s, braked at g(μ cos 20° − sin 20°) = 1.25 m/s²: about 7 mm, and about 1 mm in that
//      step), 8 mm, plus REUSE_LIN_TOL (2 mm), the oldest anchor the reuse path can carry.
//   3. Fresh and settled slides no worse: 2 m/s on a fresh contact (dt 1/60 and 1/30, 10 and 40 iterations,
//      massPenalty on and off: 8 cells) and from a rested contact with history kept (the same dt and iterations,
//      massPenalty on: 4 cells): |distance to the first step with v_x < 1e-3 m/s over Coulomb's 0.4077 m − 1| at most
//      the default's + 0.02.
//   4. Rider no worse: drive (c), x(k) = −4 + sin(k/30), dt 1/30, startAtRest off, 10 and 40 iterations: μ_eff over
//      steps 1-20 at least the default's − 0.02, and the slip beyond the Coulomb block over steps 200→300 at most the
//      default's + 1 mm.
//   5. Within their existing bounds with the option: tests-gpu/avbd3d-gpu.gpu.test.ts's Stack, Pyramid, Dynamic
//      Friction and Static Friction bounds (createGpuSim3D); STE-3763's four reference cases on the GPU (z up, dt 1/60,
//      10 iterations, 600 steps, read every 10th: each figure at most max(1.1×, +1 mm) of the default's, no more
//      lost); the card house (every card within 2 cm of its step-60 pose over 60-600, none falls); the cloth pile's
//      four bounds (World option).
//   6. Sticking unchanged: a box rested on a 20° incline (World, 360 steps), and in the reference-built GPU path (z
//      up, dt 1/60, 10 iterations, 600 steps) a box rested on 20°, a stack of 10 and a 3 × 3 × 3 pile, and the sticking
//      rider (rider-reversal's gentle drive x(k) = −3 − cos(k/30), dt 1/30, 10 iterations, startAtRest on, steps 1-90):
//      every body within 0.1 mm of the default's pose at every 10th step, and every contact's stick bit equal to the
//      default's at every 10th step.
//   8. Near the limit: a box rested on a slope at 99% of μ (tan θ = 0.495, θ 26.3°), dt 1/60 and 1/30, 10 and 40
//      iterations: over the 300 steps after 60 at rest it moves at most 1 cm wherever the default does.
// Added by the lead (2026-12-05), stated before the first run:
//   9. Parity: seeded single steps (tests-gpu/avbd3d-gpu.gpu.test.ts's rules: one colour a body in the reference's
//      order, matchNearest, faceBias, reuseContacts, startAtRest and massPenalty off; contacts within 1e-4 m, λ within
//      1e-3 of max(1, |λ_n|), poses within 1e-5) with releaseSlidingAnchors on in both: the 20° incline case in the
//      reference (dt 1/60, 10 iterations, 2 m/s up the slope at step 50: step 60 sliding, 120 and 200 stopped), seeded
//      at steps 60, 120 and 200. Expected: all three agree. The flat case (2 m/s at step 50, dt 1/30) seeded the same
//      way is reported, not asserted: the reference's reference face flips while the box slides (its keys change at
//      the second step), so a feature tie (contacts at the same points under other keys) skips its pose comparison as
//      the parity test does; that is said, not forced.
//  10. Logged, not bounded: bound 8 at 99.95% of μ (tan θ = 0.49975).
// Expected from the scratch run: 1 ≤ 0.21 mm (default 94 and 353 mm at 1/30); 2 ≤ 0.21 mm (default 111-221 mm);
// 3 the settled 1/30 cells 0.92× (default 0.91×), the 1/60 10-iteration cell +0.007; 4-6 as the default; 8 holds.
//
// First run (2026-12-05): every bound held except 6, MISSED as written in both arms: on the 3 × 3 × 3 pile two box
// pairs (slots 7-5 and 6-5) carry their four contacts on the other box's face (feature keys 0x1020200-3 against
// 0x20200-3) at the reads of steps 60-160, so "every contact's stick bit equal" fails; on every contact whose pair and
// key match the stick bit is equal, and poses are within 0.0029 mm. A scratch check found no contact of the settling
// pile at the cone in steps 1-200, and the option with its test made never true gives the same poses and keys
// bit for bit: the difference is the rewritten module compiling to other float arithmetic, not a release
// (docs/FINDINGS.md). Item 9's expectation for the flat case was WRONG: seeded, it agreed (keys match, poses within
// 1.8e-7).
// Added after the first run by the lead's ruling (2026-12-05), replacing bound 6's stick-bit comparison (how it is
// taken, not a threshold; this is not a pass of the original): stick bits equal on every contact whose body pair and
// feature key match the default's; contacts whose key differs are counted and logged per step (body pair, both
// keys); the pose bound (0.1 mm) is unchanged and asserted for every scene.

import assert from 'node:assert/strict';
import { createGpuSim3D, GpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuContact, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { addScaled3, normalize3, rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenePyramid } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import type { Body, Quat } from '../src/lib/index.ts';
import { buildClothPile, closestPair, pileOverBox, START, worldOptions } from '../examples/cloth-pile-scene.ts';
import { gpuTest } from './device.ts';

const G = 9.81, MU = 0.5, SIDE = 0.3;
const COULOMB_D = 4 / (2 * MU * G);
const f = (x: number, d = 4) => x.toFixed(d);
const mm = (x: number) => f(x * 1000, 2);

type Arm = { release: boolean; reset: boolean };
/** The two arms: [the option, its comparator]. */
const ARMS: [Arm, Arm][] = [
  [{ release: true, reset: false }, { release: false, reset: false }],
  [{ release: true, reset: true }, { release: false, reset: true }],
];
const label = (a: Arm) => `${a.reset ? 'frictionPenaltyReset, ' : ''}${a.release ? 'release' : 'default'}`;
const solverOptions = (a: Arm): GpuSolverOptions => ({ ...(a.release ? { releaseSlidingAnchors: true } : {}), ...(a.reset ? { frictionPenaltyReset: true } : {}) });

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;

/** A velocity with the contact history kept: patchBody, freshContacts false (the reference body is built after the velocity is set). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

async function make(device: GPUDevice, dt: number, iterations: number, arm: Arm, massPenalty = true, startAtRest = true) {
  const world = await World.create({ device, maxBodies: 8, sleep: false, dt, iterations, gravity: [0, -G, 0], releaseSlidingAnchors: arm.release, frictionPenaltyReset: arm.reset });
  world.solver.params.massPenalty = massPenalty;
  world.solver.params.startAtRest = startAtRest;
  return world;
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A fixed plane turned about z by `deg` (up the slope is (cos, sin, 0); 0: a flat floor) and a box on it. */
function onPlane(world: World, deg: number) {
  const th = (deg * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const along: [number, number, number] = [Math.cos(th), Math.sin(th), 0];
  const normal: [number, number, number] = [-Math.sin(th), Math.cos(th), 0];
  const centre: [number, number, number] = [0, 10, 0];
  world.addBox({ size: [30, 1, 4], position: centre, rotation: q, fixed: true, friction: MU });
  const p0 = centre.map((c, i) => c - 5 * along[i] + (0.5 + SIDE / 2) * normal[i]) as [number, number, number];
  const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU })!;
  return { box, along, normal };
}

/** Bounds 1 and 2: rested 60 steps, 2 m/s along the plane with history kept; the stop, and the moves after it. */
async function pushStop(device: GPUDevice, dt: number, iterations: number, deg: number, arm: Arm) {
  const world = await make(device, dt, iterations, arm);
  try {
    const { box, along, normal } = onPlane(world, deg);
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    pushKeep(world, box, along.map((x) => 2 * x) as [number, number, number]);
    let stop = 0;
    for (let k = 1; k <= 200 && !stop; k++) {
      world.step();
      await world.read();
      if (dot(box.velocity, along) <= 0) stop = k;
    }
    const p = [...box.position];
    let slide = 0, off = 0;
    for (let k = 1; k <= 300; k++) {
      world.step();
      await world.read();
      const d = [0, 1, 2].map((i) => box.position[i] - p[i]);
      slide = Math.max(slide, Math.abs(dot(d, along)));
      off = Math.max(off, Math.abs(dot(d, normal)));
    }
    return { stop, slide, off };
  } finally {
    world.destroy();
  }
}

gpuTest('releaseSlidingAnchors: no pull-back after a stop on the flat (bound 1) or down a 20° slope (bound 2)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  for (const [arm, base] of ARMS) {
    for (const [deg, dts] of [[0, [1 / 30, 1 / 60]], [20, [1 / 60]]] as [number, number[]][]) for (const dt of dts) for (const iterations of [10, 40]) {
      const on = await pushStop(device, dt, iterations, deg, arm);
      const off = await pushStop(device, dt, iterations, deg, base);
      const cell = `${deg ? 'incline 20°' : 'flat'} dt 1/${Math.round(1 / dt)} ${iterations} it`;
      lines.push(`${label(arm)} ${cell}: stop ${on.stop}, then ${mm(on.slide)} mm along (normal ${mm(on.off)}); ${label(base)}: stop ${off.stop}, ${mm(off.slide)} mm (normal ${mm(off.off)})`);
      if (!(on.stop > 0)) misses.push(`${label(arm)} ${cell}: no stop`);
      if (deg === 0 && !(on.slide < 0.001)) misses.push(`bound 1, ${label(arm)} ${cell}: ${on.slide} m`);
      if (deg === 20 && !(on.slide <= 0.01)) misses.push(`bound 2, ${label(arm)} ${cell}: ${on.slide} m`);
    }
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

/** Bound 3: distance to the first step with v_x < 1e-3 m/s, over Coulomb's. */
async function flat(device: GPUDevice, dt: number, iterations: number, arm: Arm, settled: boolean, massPenalty: boolean) {
  const world = await make(device, dt, iterations, arm, massPenalty);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU, ...(settled ? {} : { velocity: [2, 0, 0] as [number, number, number] }) })!;
    if (settled) {
      for (let s = 0; s < 60; s++) world.step();
      await world.read();
      pushKeep(world, box, [2, 0, 0]);
    } else {
      await world.read();
    }
    const x0 = settled ? box.position[0] : -10;
    for (let k = 1; k <= 400; k++) {
      world.step();
      await world.read();
      if (box.velocity[0] < 1e-3) return (box.position[0] - x0) / COULOMB_D;
    }
    return NaN;
  } finally {
    world.destroy();
  }
}

gpuTest('releaseSlidingAnchors: fresh and settled slides stop no farther from Coulomb than the default (bound 3)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  for (const [arm, base] of ARMS) {
    for (const settled of [false, true]) for (const dt of [1 / 60, 1 / 30]) for (const iterations of [10, 40]) for (const massPenalty of settled ? [true] : [true, false]) {
      const on = await flat(device, dt, iterations, arm, settled, massPenalty);
      const off = await flat(device, dt, iterations, base, settled, massPenalty);
      const cell = `${settled ? 'settled' : 'fresh'} dt 1/${Math.round(1 / dt)} ${iterations} it massPenalty ${massPenalty ? 'on' : 'off'}`;
      lines.push(`${label(arm)} ${cell}: ${f(on, 3)}× (${label(base)} ${f(off, 3)}×)`);
      if (!(Math.abs(on - 1) <= Math.abs(off - 1) + 0.02)) misses.push(`${label(arm)} ${cell}: ${on} against ${off}`);
    }
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

const RDT = 1 / 30;
const SINE = (k: number) => -4 + Math.sin(k / 30);
const GENTLE = (k: number) => -3 - Math.cos(k / 30);

/** A rider on a platform moved by `traj` (rider-reversal's scene); its poses, the platform's, and its velocities. */
async function ride(device: GPUDevice, iterations: number, arm: Arm, traj: (k: number) => number, steps: number, startAtRest: boolean, sticks?: string[][]) {
  const world = await make(device, RDT, iterations, arm, true, startAtRest);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const platform = world.addBox({ size: [2, 0.2, 2], position: [traj(0), 1, -4], fixed: true, friction: MU })!;
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [traj(0), 1.25, -4], friction: MU })!;
    const ps = [traj(0)], rs = [traj(0)], vr = [0], poses: number[][] = [[...box.position]];
    for (let k = 1; k <= steps; k++) {
      platform.moveTo([traj(k), 1, -4]);
      world.step();
      await world.read();
      ps.push(platform.position[0]);
      rs.push(box.position[0]);
      vr.push(box.velocity[0]);
      poses.push([...box.position]);
      if (sticks && k % 10 === 0) sticks.push(stickBits(await world.solver.readContactList()));
    }
    return { ps, rs, vr, poses };
  } finally {
    world.destroy();
  }
}

/** Bound 4's figures: μ_eff over steps 1-20 and the slip beyond the Coulomb block over 200→300. */
function riderFigures(r: { ps: number[]; rs: number[]; vr: number[] }) {
  const { ps, rs, vr } = r;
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
  return { mu: dv.reduce((s, x) => s + x, 0) / Math.max(1, dv.length) / (G * RDT), slip: Math.abs(rel(300) - rel(200) - (block[300] - block[200])) };
}

gpuTest('releaseSlidingAnchors: the rider slips no more than the default (bound 4)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  for (const [arm, base] of ARMS) for (const iterations of [10, 40]) {
    const on = riderFigures(await ride(device, iterations, arm, SINE, 300, false));
    const off = riderFigures(await ride(device, iterations, base, SINE, 300, false));
    lines.push(`rider ${iterations} it, ${label(arm)}: μ_eff ${f(on.mu, 3)}, slip ${f(on.slip)} m; ${label(base)}: ${f(off.mu, 3)}, ${f(off.slip)} m`);
    if (!(on.mu >= off.mu - 0.02)) misses.push(`${label(arm)} ${iterations} it: μ_eff ${on.mu} against ${off.mu}`);
    if (!(on.slip <= off.slip + 0.001)) misses.push(`${label(arm)} ${iterations} it: slip ${on.slip} against ${off.slip}`);
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

// ---- Bound 5: within the existing bounds -----------------------------------------------------------------------------

async function runSim(device: GPUDevice, scene: string, frames: number, arm: Arm): Promise<GpuSim3D> {
  const sim = createGpuSim3D(device, scene, {}, undefined, undefined, undefined, solverOptions(arm));
  for (let i = 0; i < frames; i++) sim.step();
  await sim.sync();
  return sim;
}
const at = (sim: GpuSim3D, i: number) => sim.position(sim.solver.gpuIndex(i));
const speed = (b: Float32Array, i: number) => Math.hypot(b[i * BODY_FLOATS + 32], b[i * BODY_FLOATS + 33], b[i * BODY_FLOATS + 34]);

gpuTest('releaseSlidingAnchors: the agreement tests\' stack, pyramid and friction scenes hold their own bounds with it (bound 5)', async (device) => {
  for (const [arm] of ARMS) {
    const stack = await runSim(device, 'Stack', 300, arm);
    const b = await stack.solver.readBodies();
    for (let i = 1; i < stack.bodyCount; i++) {
      const p = at(stack, i);
      assert.ok(Math.abs(p[2] - i) < 0.02 * i, `${label(arm)}: box ${i} z ${p[2]}`);
      assert.ok(Math.hypot(p[0], p[1]) < 1e-3, `${label(arm)}: box ${i} drifted`);
      const v = speed(b, stack.solver.gpuIndex(i));
      assert.ok(v < 0.1, `${label(arm)}: box ${i} speed ${v}`);
    }
    stack.destroy();
    const pyr = await runSim(device, 'Pyramid', 300, arm);
    const top = at(pyr, pyr.bodyCount - 1);
    assert.ok(Math.abs(top[2] - 7.523) < 0.05, `${label(arm)}: top z ${top[2]} (reference 7.523)`);
    const pb = await pyr.solver.readBodies();
    for (let i = 0; i < pyr.bodyCount; i++) assert.ok(speed(pb, i) < 0.1, `${label(arm)}: brick ${i} speed ${speed(pb, i)}`);
    assert.equal(pyr.stats().clashes, 0);
    pyr.destroy();
    const df = await runSim(device, 'Dynamic Friction', 300, arm);
    for (let i = 0; i < 11; i++) {
      const slid = at(df, i + 1)[0];
      if (i === 10) {
        assert.ok(Math.abs(slid - 50) < 1e-3, `${label(arm)}: frictionless box slid ${slid}`);
        continue;
      }
      const mu = Math.sqrt((5 - i * 0.5) * 0.5);
      const expected = 100 / (2 * mu * 10);
      assert.ok(Math.abs(slid - expected) / expected < 0.15, `${label(arm)}: box ${i}: slid ${slid}, Coulomb ${expected}`);
    }
    df.destroy();
    const sf = await runSim(device, 'Static Friction', 600, arm);
    const xs = Array.from({ length: 11 }, (_, i) => at(sf, i + 2)[0]);
    for (let k = 0; k < 120; k++) sf.step();
    await sf.sync();
    for (let i = 0; i < 11; i++) {
      const mu = Math.sqrt((i / 10) * 0.25 + 0.25);
      const p = at(sf, i + 2);
      if (mu > Math.tan(Math.PI / 6) + 0.01) {
        assert.ok(p[2] > 7, `${label(arm)}: box ${i} (mu ${mu.toFixed(3)}) left the ramp`);
        assert.ok(Math.abs(p[0] - xs[i]) < 0.005, `${label(arm)}: box ${i} creeps ${p[0] - xs[i]}`);
      } else if (mu < Math.tan(Math.PI / 6) - 0.01) {
        assert.ok(p[2] < 1.5, `${label(arm)}: box ${i} (mu ${mu.toFixed(3)}) is still on the ramp`);
      }
    }
    sf.destroy();
  }
});

/** A reference scene stepped on the GPU (z up, dt 1/60, 10 iterations) 600 steps, read every 10th: poses, and the stick bits with `sticks`. */
async function poses(device: GPUDevice, build: (s: Solver) => Rigid[], arm: Arm, sticks?: string[][]) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  const bodies = build(s);
  const g = new GpuSolver3D(device, s, solverOptions(arm));
  try {
    const slots = bodies.map((b) => g.gpuIndex(s.bodies.indexOf(b)));
    const out = new Map<number, number[][]>();
    for (let k = 1; k <= 600; k++) {
      g.step();
      if (k % 10 === 0) {
        const r = await g.readBodies();
        out.set(k, slots.map((j) => [r[j * BODY_FLOATS], r[j * BODY_FLOATS + 1], r[j * BODY_FLOATS + 2]]));
        if (sticks) sticks.push(stickBits(await g.readContactList()));
      }
    }
    return out;
  } finally {
    g.destroy();
  }
}
/** Each contact's pair, feature and stick bit, sorted: equal lists are equal stick states. */
const stickBits = (cs: GpuContact[]) => cs.map((c) => `${c.a}-${c.b}:${c.feature.toString(16)}:${c.stick ? 'S' : '.'}`).sort();
const ground = (s: Solver) => new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
const moved = (p: number[], q: number[]) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

/** STE-3763's four reference cases (scripts/friction-rescale.ts `cases`), their figures from the GPU's poses. */
async function cases(device: GPUDevice, arm: Arm) {
  const out: Record<string, { figure: number; lost: number }> = {};
  {
    const ps = await poses(device, (s) => { ground(s); return Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, MU, [0, 0, 1 + i])); }, arm);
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
  out['pile'] = settle(await poses(device, pile, arm));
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
    }, arm);
    const along = (q: number[]) => q[0] * down[0] + q[1] * down[1] + q[2] * down[2];
    const s30 = along(ps.get(30)![0]);
    let worst = 0;
    for (const [k, p] of ps) if (k >= 30 && k <= 330) worst = Math.max(worst, Math.abs(along(p[0]) - s30));
    out['incline 20°'] = { figure: worst, lost: 0 };
  }
  out['pyramid'] = settle(await poses(device, (s) => { scenePyramid(s, 5); s.dt = 1 / 60; s.gravity = -G; s.iterations = 10; return s.bodies.filter((b) => b.mass > 0); }, arm));
  return out;
}
function pile(s: Solver): Rigid[] {
  ground(s);
  const boxes: Rigid[] = [];
  for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) boxes.push(new Rigid(s, [1, 1, 1], 1, MU, [x * 1.02, y * 1.02, 1 + z]));
  return boxes;
}

gpuTest('releaseSlidingAnchors: STE-3763\'s four reference cases are no worse on the GPU with it (bound 5)', async (device) => {
  for (const [arm, base] of ARMS) {
    const on = await cases(device, arm);
    const off = await cases(device, base);
    for (const name of Object.keys(off)) {
      const a = on[name], b = off[name];
      console.log(`${name}: ${label(arm)} ${f(a.figure * 1000, 3)} mm (lost ${a.lost}), ${label(base)} ${f(b.figure * 1000, 3)} mm (lost ${b.lost})`);
      assert.ok(a.figure <= Math.max(1.1 * b.figure, b.figure + 0.001), `${label(arm)} ${name}: ${a.figure} m against ${b.figure} m`);
      assert.ok(a.lost <= b.lost, `${label(arm)} ${name}: ${a.lost} out or fallen against ${b.lost}`);
    }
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

gpuTest('releaseSlidingAnchors: a two-storey card house stands with it (bound 5)', async (device) => {
  const figures: string[] = [];
  for (const [arm, base] of ARMS) for (const a of [arm, base]) {
    const ps = await poses(device, cardHouse, a);
    const p60 = ps.get(60)!;
    let worst = 0, fell = 0;
    for (const [k, p] of ps) if (k >= 60) p.forEach((q, i) => { worst = Math.max(worst, moved(q, p60[i])); if (p60[i][2] - q[2] > 0.3) fell++; });
    figures.push(`${label(a)} ${f(worst * 1000, 2)} mm, fell ${fell}`);
    if (a.release) {
      assert.ok(worst <= 0.02, `${label(a)}: a card moved ${worst} m`);
      assert.equal(fell, 0, `${label(a)}: none falls`);
    }
  }
  console.log(`card house, largest move 60→600: ${figures.join('; ')}`);
});

gpuTest('releaseSlidingAnchors: the cloth pile\'s 8 sheets hold their four bounds with it (bound 5)', async (device) => {
  for (const [arm] of ARMS) {
    const world = await World.create({ device, ...worldOptions(START), releaseSlidingAnchors: true, frictionPenaltyReset: arm.reset });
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
      console.log(`cloth pile ${START} sheets, ${label(arm)}: closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}), height median ${median.toFixed(2)}, ${counters.contacts} contacts`);
      assert.ok(finite, 'every particle finite');
      assert.equal(counters.overflow, 0, 'no contact overflow');
      assert.ok(settled >= r, `closest pair ${settled} ≥ r ${r}`);
      assert.ok(ratios.length > 0 && median >= 0.8 && median <= 1.2, `height median ${median}`);
    } finally {
      world.destroy();
    }
  }
});

// ---- Bound 6: sticking unchanged ---------------------------------------------------------------------------------------

/** A box rested on the World's 20° incline 360 steps: its pose and the stick bits every 10th step. */
async function restWorld(device: GPUDevice, arm: Arm) {
  const world = await make(device, 1 / 60, 10, arm);
  try {
    const { box } = onPlane(world, 20);
    const ps: number[][] = [], sticks: string[][] = [];
    for (let k = 1; k <= 360; k++) {
      world.step();
      if (k % 10 === 0) {
        await world.read();
        ps.push([...box.position]);
        sticks.push(stickBits(await world.solver.readContactList()));
      }
    }
    return { ps, sticks };
  } finally {
    world.destroy();
  }
}
const REST_20 = (s: Solver) => {
  const th = (20 * Math.PI) / 180, q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const ramp = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  ramp.positionAng.set(q);
  const b = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [-Math.sin(th) * (0.5 + SIDE / 2), 0, Math.cos(th) * (0.5 + SIDE / 2)]);
  b.positionAng.set(q);
  return [b];
};

gpuTest('releaseSlidingAnchors: sticking contacts are untouched: poses within 0.1 mm and stick bits equal on matching contacts (bound 6 as ruled after the first run)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  const compare = (name: string, arm: Arm, a: { ps: number[][]; sticks: string[][] }, b: { ps: number[][]; sticks: string[][] }) => {
    let d = 0;
    a.ps.forEach((p, i) => { d = Math.max(d, moved(p, b.ps[i])); });
    // Bound 6 as ruled after the first run: stick bits on the contacts whose pair and key match; other keys logged
    let matched = 0, differ = 0, unmatched = 0;
    const keyLog: string[] = [];
    a.sticks.forEach((list, i) => {
      const split = (l: string[]) => new Map(l.map((c) => [c.slice(0, c.lastIndexOf(':')), c.endsWith('S')]));
      const sa = split(list), sb = split(b.sticks[i]);
      const only = new Map<string, [string[], string[]]>();
      const note = (key: string, side: 0 | 1) => {
        const pair = key.slice(0, key.indexOf(':'));
        if (!only.has(pair)) only.set(pair, [[], []]);
        only.get(pair)![side].push(key.slice(key.indexOf(':') + 1));
      };
      for (const [key, stick] of sa) {
        if (!sb.has(key)) { unmatched++; note(key, 0); continue; }
        matched++;
        if (sb.get(key) !== stick) differ++;
      }
      for (const key of sb.keys()) if (!sa.has(key)) { unmatched++; note(key, 1); }
      for (const [pair, [ka, kb]] of only) keyLog.push(`step ${(i + 1) * 10} pair ${pair}: ${ka.join(',') || '-'} against ${kb.join(',') || '-'}`);
    });
    lines.push(`${name}, ${label(arm)}: largest pose difference ${f(d * 1000, 4)} mm, stick bits ${differ ? `DIFFER on ${differ}` : 'equal'} of ${matched} matched contact-reads, ${unmatched} contact-reads under another key${keyLog.length ? `\n    ${keyLog.join('\n    ')}` : ''}`);
    if (!(d <= 1e-4)) misses.push(`${name} ${label(arm)}: ${d} m`);
    if (differ) misses.push(`${name} ${label(arm)}: stick bits differ on ${differ} matched contact-reads`);
  };
  for (const [arm, base] of ARMS) {
    compare('World box at rest on 20°', arm, await restWorld(device, arm), await restWorld(device, base));
    for (const [name, build] of [['reference-path box at rest on 20°', REST_20], ['stack of 10', (s: Solver) => { ground(s); return Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, MU, [0, 0, 1 + i])); }], ['pile 3 × 3 × 3', pile]] as [string, (s: Solver) => Rigid[]][]) {
      const runs = [];
      for (const a of [arm, base]) {
        const sticks: string[][] = [];
        const ps = await poses(device, build, a, sticks);
        runs.push({ ps: [...ps.values()].flat(), sticks });
      }
      compare(name, arm, runs[0], runs[1]);
    }
    const runs = [];
    for (const a of [arm, base]) {
      const sticks: string[][] = [];
      const r = await ride(device, 10, a, GENTLE, 90, true, sticks);
      runs.push({ ps: r.poses.filter((_, k) => k % 10 === 0), sticks });
    }
    compare('sticking rider', arm, runs[0], runs[1]);
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

// ---- Bound 8 and item 10: near the friction limit ---------------------------------------------------------------------

/** A box rested 60 steps on a slope with tan θ = `tan`, then 300 more: its largest move over those 300. */
async function nearLimit(device: GPUDevice, dt: number, iterations: number, tan: number, arm: Arm) {
  const world = await make(device, dt, iterations, arm);
  try {
    const { box } = onPlane(world, (Math.atan(tan) * 180) / Math.PI);
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    const p = [...box.position];
    let worst = 0;
    for (let k = 1; k <= 300; k++) {
      world.step();
      if (k % 10 === 0) {
        await world.read();
        worst = Math.max(worst, moved([...box.position], p));
      }
    }
    return worst;
  } finally {
    world.destroy();
  }
}

gpuTest('releaseSlidingAnchors: a box at 99% of its friction limit holds wherever the default holds (bound 8; 99.95% logged)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  for (const [arm, base] of ARMS) for (const tan of [0.495, 0.49975]) for (const dt of [1 / 60, 1 / 30]) for (const iterations of [10, 40]) {
    const on = await nearLimit(device, dt, iterations, tan, arm);
    const off = await nearLimit(device, dt, iterations, tan, base);
    const cell = `tan θ ${tan} dt 1/${Math.round(1 / dt)} ${iterations} it`;
    lines.push(`${cell}, ${label(arm)}: ${mm(on)} mm; ${label(base)}: ${mm(off)} mm${tan === 0.495 ? '' : ' (logged)'}`);
    if (tan === 0.495 && off <= 0.01 && !(on <= 0.01)) misses.push(`${label(arm)} ${cell}: ${on} m where the default moved ${off} m`);
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

// ---- Item 9: parity with the reference -----------------------------------------------------------------------------------

/** The reference's 20° incline (or flat floor) case, the box pushed 2 m/s up the slope at step 50, releaseSlidingAnchors on. */
function parityScene(deg: number, dt: number): Solver {
  const s = new Solver();
  s.dt = dt;
  s.gravity = -G;
  s.iterations = 10;
  s.releaseSlidingAnchors = true;
  const th = (deg * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  (s as Solver & { pushDir?: number[] }).pushDir = dir;
  return s;
}
const dist = (x: ArrayLike<number>, y: ArrayLike<number>) => Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);

gpuTest('releaseSlidingAnchors: seeded single steps of the incline case agree with the reference (item 9; the flat case reported)', async (device) => {
  const lines: string[] = [];
  for (const [deg, dt, asserted] of [[20, 1 / 60, true], [0, 1 / 30, false]] as [number, number, boolean][]) {
    const ref = parityScene(deg, dt);
    const box = ref.bodies[1];
    const dir = (ref as Solver & { pushDir?: number[] }).pushDir!;
    let frame = 0;
    for (const at of [60, 120, 200]) {
      while (frame < at) {
        if (frame === 50) box.velocityLin.set(dir.map((x) => 2 * x));
        ref.step();
        frame++;
      }
      const gpu = new GpuSolver3D(device, ref, { spatialSort: false, releaseSlidingAnchors: true });
      gpu.params.matchNearest = false;
      gpu.params.faceBias = false;
      gpu.params.reuseContacts = false;
      gpu.params.startAtRest = false;
      gpu.params.massPenalty = false;
      gpu.seedFrom(ref);
      gpu.fixedColors = gpu.sequentialColors();
      gpu.step();
      ref.step();
      frame++;
      const where = `${deg ? 'incline 20°' : 'flat'} step ${at}`;
      const [bodies, contacts] = await Promise.all([gpu.readBodies(), gpu.readContactList()]);
      let keysMatch = true, found = 0, expected = 0, lamWorst = 0, sticks = 0;
      for (const m of ref.forces) {
        if (!(m instanceof Manifold) || (m.bodyA!.mass <= 0 && m.bodyB.mass <= 0)) continue;
        const a = ref.bodies.indexOf(m.bodyA!), b = ref.bodies.indexOf(m.bodyB);
        for (const c of m.contacts) {
          expected++;
          if (c.stick) sticks++;
          const g = contacts.find((k) => k.a === a && k.b === b && dist(k.rA, c.rA) < 1e-4 && dist(k.rB, c.rB) < 1e-4);
          if (!g) continue;
          found++;
          if (g.feature !== c.feature >>> 0) keysMatch = false;
          else for (let r = 0; r < 3; r++) lamWorst = Math.max(lamWorst, Math.abs(g.lam[r] - c.lambda[r]) / Math.max(1, Math.abs(c.lambda[0])));
        }
      }
      let pose = 0;
      ref.bodies.forEach((body, i) => {
        for (let k = 0; k < 3; k++) pose = Math.max(pose, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
        for (let k = 0; k < 4; k++) pose = Math.max(pose, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
      });
      lines.push(`${where}: contacts ${found}/${expected} (GPU ${contacts.length}, reference sticking ${sticks}), keys ${keysMatch ? 'match' : 'TIE'}, λ ${lamWorst.toExponential(2)}, pose ${pose.toExponential(2)}`);
      if (asserted) {
        assert.equal(found, expected, `${where}: contacts found`);
        assert.equal(contacts.length, expected, `${where}: contact count`);
        assert.ok(keysMatch, `${where}: feature keys`);
        assert.ok(lamWorst < 1e-3, `${where}: λ ${lamWorst}`);
        assert.ok(pose < 1e-5, `${where}: pose diff ${pose}`);
      }
      gpu.destroy();
    }
  }
  console.log(lines.join('\n'));
});
