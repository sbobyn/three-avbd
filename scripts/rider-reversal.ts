// A box riding a fixed platform that reverses is left behind at the default settings (STE-3761; docs/FINDINGS.md
// 2026-12-05 "A rider left behind on a reversing platform"). Headless Dawn, World level (Y up), M4 Max only. No solver
// change: every setting here exists today (startAtRest is GpuSolver3D's parameter, reached as world.solver.params).
//
// Scene: World { maxBodies 8, sleep false, dt 1/30 }, defaults otherwise (10 iterations, friction 0.5, density 1).
// Ground 40 x 1 x 40 fixed at y −0.5; platform 2 x 0.2 x 2 fixed at (x(0), 1, −4); rider 0.3 cube on it at
// (x(0), 1.25, −4): 0.027 kg, m·g 0.265 N, μ 0.5, so its friction bound is 0.132 N in all and μg·dt 0.1635 m/s.
// Slots: ground 0, platform 1, rider 2 (the contact's A is the rider, B the platform, normal +y); the contact basis is
// orthonormal(n), so for n = +y λ.z is the friction along x. x(k) = −4 + sin(k/30) (velocity cos, at most 1 m/s;
// acceleration at most 1 m/s² after step 1, 30 m/s² at step 1); `gentle`: x(k) = −3 − cos(k/30), from rest.
// The Coulomb block: a block on the platform's x as read after each step, |Δv| ≤ μg·dt sticks, else it moves μg·dt
// towards the platform's velocity; "gap" is |(rider − platform) − (block − platform)|.
// Drives, all following the same x(k):
//   c    today's: moveTo(x(k)) before each step (a one-step slide, then the arrival patch, freshContacts false).
//   a    set({ velocity: [v_k, 0, 0] }) before step k: the flush's patchBody, so the platform is DIRTY every step and
//        its pairs keep no contact history.
//   a'   the same velocity through solver.patchBody(…, { freshContacts: false }): no DIRTY, no arrival.
//   b    moveTo(x(k + 15)) every 15 steps with stepsThisUpdate = 15 (what update(15·dt) sets), one step() at a time
//        so each step is read: one slide and one arrival per 15 steps; its x(k) is the chord.
// Variants: `it40` (40 iterations), `settled` (60 steps at rest before the platform starts), `interpolate` (bit-identical
// physics, #326; keeps the platform's step start), `clearStick` (STICK_BIT cleared in every contact after each step, a
// write into the buffer the next narrowphase reads as its previous contacts), `noRest` (startAtRest false).
//
//   drives    every drive and variant, 300 steps: the largest gap and where, the first step past 0.02 m, the first step
//             without a rider–platform contact, how far the rider went against the platform over steps 1–45 and 45–105,
//             the slip beyond the block's over 45–105 and 200–300, and the rider's height range above the platform.
//   reversal  drive c with interpolate, steps 44–100: contacts, sticks, Σλ_n, Σλ along x, the bound μ·Σ|λ_n|, the
//             stuck anchors' tangential c0 (contact 0), the in-step relative displacement dA − dB, velocities.
//   probe     drive c, World.save after steps 3 and 60; from each, restore, N iterations, one step: the rider's Δv.
//             Self-check: N 10 gives the uninterrupted run's rider record bit for bit.
//   slide     a 0.3 cube resting 60 steps on the ground, then given 0.5 m/s with its contact history kept (h,
//             patchBody freshContacts false) or dropped (f, Body.set), at 10 and 40 iterations: its velocity a step.
//
//   node --experimental-transform-types --no-warnings scripts/rider-reversal.ts [drives|reversal|probe|slide ...]
//
// Expectations, stated before each first run (scratch, 2026-12-05, at f145de0), with what came of them. Run 1 (drives
// a, a', b, c and the variants it40, settled, gentle):
//   - Match bound, carried from STE-3759: rider − platform within 0.02 m of the block at every step. MISSED by c, a', b,
//     settled and gentle (first past at steps 5, 5, 5, 5 and 102); met by it40 (0.0087 m).
//   - "All four drives miss like c, with a' and b within 0.02 m of c at every step." a' held (worst gap 1.5616 m
//     against c's 1.5618); b MISSED (it slips the same way, 1.53 m, but is not that close); a MISSED (it carries,
//     0.104 m worst, all at the start).
//   - "If a is worse than a', losing contact history hurts." MISSED, the other way round: a is the one that carries.
//   - At the reversal: "Σ|λ_n| near m·g" held (0.265 N); "height 0.25 m within 1 mm" MISSED (it sinks about 6 mm
//     over 100 steps, in every drive, a and it40 too; not investigated); "friction λ far below its bound" MISSED (at
//     its bound, 0.132 N, every step 50–98).
//   - Steps 1–20, "if it is the penalty ramp, Σ|λ_n| is below m·g": MISSED (0.262 N at step 1, m·g from step 2);
//     "a settled rider matches the block over steps 1–20": MISSED (it slips more, 0.178 m behind at step 20 against
//     0.155); "40 iterations come closer": held; the gentle start "should not slip": held to step 101.
// slide (before its run): "h keeps most of its 0.5 m/s, f stops within 6 steps." MISSED: h stops in 8 steps
//   (0.056 m/s a step at 10 iterations), f in 10.
// clearStick (before its run): "if the kept anchors are the cause, c and a' carry with it; if not, they slip as
//   before." They slipped as before (1.5727 m): not the anchors.
// probe (before its run): "a slowly converging row: |Δv| grows with N towards 0.1635 at both snapshots; a wrong fixed
//   point: under 0.01 at step 61 for every N." Neither: step 61 starts the wrong way (+0.046 m/s at N 1), crosses zero
//   at N 10 and reaches −0.161 at N 160; step 4 grows 0.012 → 0.163.
// noRest (before its run): "c, a' and b with startAtRest false carry the rider: within 0.1 m of the block at every step
//   45–105, no loss of contact before step 300; the gentle start likewise past step 102." Held (largest gaps over 45–105:
//   0.071, 0.071 and 0.060 m; gentle 0.000 m; no loss of contact).

import { World } from '../src/lib/index.ts';
import type { Body } from '../src/lib/index.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

const dt = 1 / 30, mu = 0.5, mug = mu * 9.81;
const SINE = (k: number) => -4 + Math.sin(k / 30);
const GENTLE = (k: number) => -3 - Math.cos(k / 30);
const STEPS = 300, SEG = 15;

/** What this script reaches past the public API for: the body slot and the solver's raw buffers. */
type Raw = { index: number; state: { velocity: number[] } };
type Storage = { storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; read(b: GPUBuffer, bytes: number): Promise<ArrayBuffer> };
const raw = (b: Body) => b as unknown as Raw;
const store = (w: World) => w.solver as unknown as Storage;
const rigid = (w: World, b: Body) => (w as unknown as { rigid(b: Body): Rigid }).rigid(b);

interface Contact { stick: boolean; c0: number[]; pen: number[]; lam: number[] }

/** The last step's contacts of the pair (a, b), straight from its buffers. */
async function pairContacts(world: World, a: number, b: number): Promise<Contact[]> {
  const s = store(world);
  const counters = await world.solver.readCounters();
  if (!counters.manifolds || !counters.contacts) return [];
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], counters.manifolds * 32), s.read(s.storage.contactBuffers[last], counters.contacts * 64)]);
  const m = new Uint32Array(mw), cu = new Uint32Array(cw), cf = new Float32Array(cw);
  const out: Contact[] = [];
  for (let i = 0; i < counters.manifolds; i++) {
    if (m[i * 8] !== a || m[i * 8 + 1] !== b) continue;
    for (let c = m[i * 8 + 2]; c < m[i * 8 + 2] + (m[i * 8 + 3] & 15); c++) {
      const k = c * 16;
      out.push({ stick: (cu[k + 3] & 0x80000000) !== 0, c0: [cf[k + 7], cf[k + 11], cf[k + 15]], pen: [cf[k + 8], cf[k + 9], cf[k + 10]], lam: [cf[k + 12], cf[k + 13], cf[k + 14]] });
    }
  }
  return out;
}

async function clearStick(world: World): Promise<void> {
  const s = store(world);
  const n = (await world.solver.readCounters()).contacts;
  if (!n) return;
  const buf = s.storage.contactBuffers[1 - s.storage.parity];
  const words = new Uint32Array(await s.read(buf, n * 64));
  for (let c = 0; c < n; c++) words[c * 16 + 3] &= 0x7fffffff;
  gpu.queue.writeBuffer(buf, 0, words);
}

function coulomb(ps: number[]): number[] {
  let u = 0, x = ps[0];
  const rel = [0];
  for (let k = 1; k < ps.length; k++) {
    const v = (ps[k] - ps[k - 1]) / dt;
    const d = v - u;
    u = Math.abs(d) <= mug * dt ? v : u + Math.sign(d) * mug * dt;
    x += u * dt;
    rel.push(x - ps[k]);
  }
  return rel;
}

type Drive = 'c' | 'a' | "a'" | 'b';
interface Run { name: string; drive: Drive; interpolate?: boolean; iterations?: number; settle?: number; gentle?: boolean; clearStick?: boolean; noRest?: boolean }
interface Row { k: number; rx: number; px: number; rx0: number; px0: number; rel: number; block: number; gap: number; height: number; contacts: number; sticks: number; lamN: number; lamX: number; c0x: number; dAB: number; vR: number; vP: number }

async function scene(r: Run) {
  const traj = r.gentle ? GENTLE : SINE;
  const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt, interpolate: r.interpolate ?? false, ...(r.iterations ? { iterations: r.iterations } : {}) });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const platform = world.addBox({ size: [2, 0.2, 2], position: [traj(0), 1, -4], fixed: true })!;
  const rider = world.addBox({ size: [0.3, 0.3, 0.3], position: [traj(0), 1.25, -4] })!;
  if (r.noRest) world.solver.params.startAtRest = false;
  return { world, platform, rider, traj };
}

/** Moves the platform for step k as the drive does. */
function drive(r: Run, world: World, platform: Body, traj: (k: number) => number, k: number): void {
  const v = (traj(k) - traj(k - 1)) / dt;
  if (r.drive === 'c') platform.moveTo([traj(k), 1, -4]);
  else if (r.drive === 'a') platform.set({ velocity: [v, 0, 0] });
  else if (r.drive === "a'") {
    raw(platform).state = { ...raw(platform).state, velocity: [v, 0, 0] };
    world.solver.patchBody(raw(platform).index, new Set<BodyField>(['velocity']), rigid(world, platform), { freshContacts: false });
  } else if ((k - 1) % SEG === 0) {
    (world as unknown as { stepsThisUpdate: number }).stepsThisUpdate = SEG;
    platform.moveTo([traj(k - 1 + SEG), 1, -4]);
  }
}

async function run(r: Run): Promise<Row[]> {
  const { world, platform, rider, traj } = await scene(r);
  try {
    const P = raw(platform).index, R = raw(rider).index;
    for (let s = 0; s < (r.settle ?? 0); s++) world.step();
    // Nothing reaches the GPU before the first step: without a settle the start is x(0) for both
    const first = r.settle ? await world.solver.readBodies() : null;
    const ps = [first ? first[P * 40] : traj(0)], rs = [first ? first[R * 40] : traj(0)];
    const rows: Row[] = [];
    for (let k = 1; k <= STEPS; k++) {
      drive(r, world, platform, traj, k);
      world.step();
      (world as unknown as { stepsThisUpdate: number }).stepsThisUpdate = 1;
      const rec = await world.solver.readBodies();
      const contacts = await pairContacts(world, R, P);
      if (r.clearStick) await clearStick(world);
      const rp = rec.subarray(R * 40, R * 40 + 40), pp = rec.subarray(P * 40, P * 40 + 40);
      ps.push(pp[0]); rs.push(rp[0]);
      const lamN = contacts.reduce((s, c) => s + c.lam[0], 0);
      rows.push({
        k, rx: rp[0], px: pp[0], rx0: rs[0], px0: ps[0], rel: rp[0] - pp[0], block: 0, gap: 0, height: rp[1] - pp[1], contacts: contacts.length, sticks: contacts.filter((c) => c.stick).length,
        lamN, lamX: contacts.reduce((s, c) => s + c.lam[2], 0), c0x: contacts[0]?.c0[2] ?? NaN,
        dAB: (rp[0] - rp[8]) - (pp[0] - pp[8]), vR: rp[32], vP: (ps[k] - ps[k - 1]) / dt,
      });
    }
    const block = coulomb(ps);
    for (const row of rows) { row.block = block[row.k]; row.gap = Math.abs(row.rel - row.block); }
    return rows;
  } finally {
    world.destroy();
  }
}

const f = (x: number, d = 4) => x.toFixed(d);

if (want('drives')) {
  const runs: Run[] = [
    { name: 'c', drive: 'c' }, { name: 'a', drive: 'a' }, { name: "a'", drive: "a'" }, { name: 'b', drive: 'b' },
    { name: 'c interpolate', drive: 'c', interpolate: true }, { name: 'c it40', drive: 'c', iterations: 40 },
    { name: 'c settled', drive: 'c', settle: 60 }, { name: 'c gentle', drive: 'c', gentle: true },
    { name: 'c clearStick', drive: 'c', clearStick: true }, { name: "a' clearStick", drive: "a'", clearStick: true },
    { name: 'c noRest', drive: 'c', noRest: true }, { name: "a' noRest", drive: "a'", noRest: true }, { name: 'b noRest', drive: 'b', noRest: true },
    { name: 'c gentle noRest', drive: 'c', gentle: true, noRest: true }, { name: 'c settled noRest', drive: 'c', settle: 60, noRest: true },
  ];
  console.log('drives: largest gap (step) | first past 0.02 m | first without contact | carried 1–45, 45–105 (rider/platform) | gap 45–105 | slip beyond the block 45→105, 200→300 | height');
  for (const r of runs) {
    const rows = await run(r);
    const at = (k: number) => rows[k - 1];
    const worst = rows.reduce((a, b) => (b.gap > a.gap ? b : a));
    const past = rows.find((x) => x.gap > 0.02)?.k ?? 'never';
    const lost = rows.find((x) => x.contacts === 0)?.k;
    const on = lost ? rows.slice(0, lost - 1) : rows;
    const window = rows.slice(44, 105).reduce((a, b) => Math.max(a, b.gap), 0);
    const x = (k: number) => (k ? at(k) : { rx: rows[0].rx0, px: rows[0].px0 });
    const carried = (a: number, b: number) => `${f(x(b).rx - x(a).rx, 3)}/${f(x(b).px - x(a).px, 3)}`;
    const slip = (a: number, b: number) => f((at(b).rel - at(a).rel) - (at(b).block - at(a).block));
    console.log(`  ${r.name.padEnd(16)} ${f(worst.gap)} (${worst.k}) | ${past} | ${lost ?? 'never'} | ${carried(0, 45)}, ${carried(45, 105)} | ${f(window)} | ${slip(45, 105)}, ${slip(200, 300)} | ${f(Math.min(...on.map((x) => x.height)))}–${f(Math.max(...on.map((x) => x.height)))}`);
  }
}

if (want('reversal')) {
  const rows = await run({ name: 'c interpolate', drive: 'c', interpolate: true });
  console.log('reversal (c, interpolate): k | contacts, sticks | Σλ_n | Σλ along x | bound | c0 along x (contact 0) | dA − dB | rider v | platform v');
  for (const r of rows) if (r.k >= 44 && r.k <= 100 && (r.k <= 52 || r.k % 5 === 0 || r.k >= 97)) {
    console.log(`  ${r.k} | ${r.contacts}, ${r.sticks} | ${f(r.lamN)} | ${f(r.lamX)} | ${f(mu * Math.abs(r.lamN))} | ${r.c0x.toExponential(2)} | ${r.dAB.toExponential(2)} | ${f(r.vR, 3)} | ${f(r.vP, 3)}`);
  }
}

if (want('probe')) {
  const { world, platform, rider } = await scene({ name: 'probe', drive: 'c' });
  try {
    const R = raw(rider).index;
    const rec = async () => (await world.solver.readBodies()).slice(R * 40, R * 40 + 40);
    let k = 0;
    for (const at of [3, 60]) {
      while (k < at) { k++; platform.moveTo([SINE(k), 1, -4]); world.step(); }
      const snap = await world.save();
      const before = await rec();
      platform.moveTo([SINE(k + 1), 1, -4]); world.step();
      const straight = new Uint32Array((await rec()).buffer);
      const out: string[] = [];
      for (const n of [10, 1, 2, 3, 5, 10, 20, 40, 80, 160]) {
        await world.restore(snap);
        world.iterations = n;
        platform.moveTo([SINE(k + 1), 1, -4]); world.step();
        const after = await rec();
        if (!out.length) out.push(`self-check ${new Uint32Array(after.buffer).every((w, i) => w === straight[i]) ? 'bit-identical' : 'DIFFERS'}`);
        else out.push(`N ${n} ${f(after[32] - before[32])} (moved ${(after[0] - after[8]).toExponential(2)} m)`);
      }
      world.iterations = 10;
      await world.restore(snap);
      console.log(`probe after step ${at}: rider v ${f(before[32])}, platform v over the next step ${f((SINE(k + 1) - SINE(k)) / dt)}, v·dt ${(before[32] * dt).toExponential(2)} m; Δv: ${out.join('; ')}`);
    }
  } finally {
    world.destroy();
  }
}

if (want('slide')) {
  for (const mode of ['h', 'f'] as const) {
    for (const iterations of [10, 40]) {
      const world = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt, iterations });
      try {
        world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
        const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0] })!;
        for (let s = 0; s < 60; s++) world.step();
        if (mode === 'f') box.set({ velocity: [0.5, 0, 0] });
        else {
          raw(box).state = { ...raw(box).state, velocity: [0.5, 0, 0] };
          world.solver.patchBody(raw(box).index, new Set<BodyField>(['velocity']), rigid(world, box), { freshContacts: false });
        }
        const vs: string[] = [];
        for (let k = 1; k <= 12; k++) {
          world.step();
          await world.read();
          vs.push(f(box.velocity[0], 3));
        }
        console.log(`slide ${mode} at ${iterations} iterations: vx ${vs.join(' ')} (the block: 0.336 0.173 0.010 0)`);
      } finally {
        world.destroy();
      }
    }
  }
}
