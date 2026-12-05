// Exact spin in contact scenes (STE-3698; FINDINGS 2026-12-04 "Exact spin in contact scenes"). The five GPU tests that
// broke their bounds when `exactSpin` was tried as the World's default (#276) are rebuilt here as their tests build
// them, with `exactSpin` per World (the default is never flipped), and run three ways: default, exactSpin, and
// exactSpin with every dynamic body's angular damping raised to a rate c (1/s; Body.setDamping, the existing option).
//
//   bullet    ccd.gpu.test.ts "tilted bullets": a 10 cm box, 5 cm sphere and capsule at 50 and 200 m/s, 30° and 60°,
//             tilts 0.7 and 1.3, into a 2 cm wall with `ccd`: shots that cross (bound: none)
//   pour      ccd.gpu.test.ts: 4,096 boxes thrown into a closed room with `ccd`, runs k = 0-2: lost (bound: mean <= 5)
//   terrain   heightfield-box-hull.gpu.test.ts "smooth terrain": 2,304 hulls on a heightfield, 10 s: deepest past the
//             margin (bound 2 cm), 99th percentile (0.5 cm), lost (none)
//   compound  compound-warm-start.gpu.test.ts: a 0.2 m sphere and its one-part compound landing at 3 m/s on a dynamic
//             slab: their largest distance over 5 s (bound max(1 mm, twice the sphere's own spread set down 1 µm aside))
//   ragdolls  hinges-scene.gpu.test.ts: 200 ragdolls on stairs, 30 s: worst anchor separation (guard 0.1 m) and worst
//             hinge past a limit (guard 30°)
//
// Attribution (one run per scene with exactSpin, and the same with the default, read every step): per body, its
// largest |ω| and the step where |ω| rose most; at that step the body's contacts (readContactList) split into the
// angular impulse of their normal rows, Σ (R rA) × λn n dt, and of their friction rows, and whether it is the body's
// stopping step (its speed fell by more than half), the step after it, or a step in ongoing contact; joints for the
// ragdolls. The read-back's equivalent damping at spin ω is ω² h / 8 (1/s): the default's loss rate there.
//
//   node --experimental-transform-types --no-warnings scripts/exact-spin-contacts.ts [scenes] [rates]
//     scenes: bullet,pour,terrain,compound,ragdolls (default all), and compound-spread, ragdolls-spread, terrain-spread
//     (gravity perturbed as tests-gpu/chaotic-counts.ts), pour-trace (the pour's attribution alone), pour-energy, pour-120, bullet-120, ragdoll-swap [from step] and ragdoll-trace
//     [ragdoll,part,step];
//     rates: c values for the sweep (default 1,2,4,8)
//
// M4 Max only; exact on the GPU given a device (run alone for repeatable timings; results do not depend on them).

import { B_ANGVEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { GpuContact } from '../src/avbd3d/gpu/solver.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { heightfieldCorners, heightfieldSolid, prepareHeightfield, type Heightfield } from '../src/queries/heightfield.ts';
import { buildRagdollStairs, WORLD } from '../examples/hinges-scene.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { perturbedGravity } from '../tests-gpu/chaotic-counts.ts';
import { addHullAt, hullOf, hullPoints, hullPoly } from '../tests-gpu/poly-oracle.ts';
import { random } from '../tests/helpers/meshes.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const scenes = (process.argv[2] ?? 'bullet,pour,terrain,compound,ragdolls').split(',');
const rates = (process.argv[3] ?? '1,2,4,8').split(',').map(Number);
const DT = 1 / 60;

type V = ArrayLike<number>;
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V, b: V): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: V, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const cross = (a: V, b: V): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V): Vec3 => scale(a, 1 / norm(a));
const dist = (a: V, b: V) => norm(sub(a, b));
const turn = (q: V, v: V): Vec3 => {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q[3])), cross(q, t));
};
const axisAngle = (axis: V, a: number): Quat => {
  const u = unit(axis);
  return [u[0] * Math.sin(a / 2), u[1] * Math.sin(a / 2), u[2] * Math.sin(a / 2), Math.cos(a / 2)];
};
/** The contact basis rows (n, t1, t2) of layout.ts orthonormal() (UP_AWARE_CONTACT_BASIS is false). */
function basis(n: V): [Vec3, Vec3, Vec3] {
  const t = Math.abs(n[0]) > Math.abs(n[2]) ? [-n[1], n[0], 0] : [0, -n[2], n[1]];
  const t1 = unit(t);
  return [[n[0], n[1], n[2]], t1, cross(n, t1)];
}

interface Mode { name: string; exactSpin: boolean; c: number }
const MODES: Mode[] = [{ name: 'default', exactSpin: false, c: 0 }, { name: 'exactSpin', exactSpin: true, c: 0 }, ...rates.map((c) => ({ name: `exactSpin, c ${c}`, exactSpin: true, c }))];
const opts = (m: Mode, extra: Omit<WorldOptions, "device">): WorldOptions => ({ device: gpu, ...extra, ...(m.exactSpin ? { exactSpin: true } : {}) });
/** Raise every dynamic body's angular damping to c (a body's own larger rate is kept). */
function damp(bodies: Body[], c: number): void {
  if (c > 0) for (const b of bodies) b.setDamping({ linear: b.damping.linear, angular: Math.max(b.damping.angular, c) });
}

// --- Attribution --------------------------------------------------------------------------------------------------

interface Spin { body: number; index: number; peak: number; at: number; rise: number; kind: string; normal: number; friction: number; contacts: number; gone: number }

/** The angular impulse (N·m·s) of body b's contacts in `cs` over one step, normal rows and friction rows, at rotation q. */
function contactImpulse(cs: GpuContact[], index: number, q: Quat): { normal: number; friction: number } {
  const tn: Vec3 = [0, 0, 0];
  const tf: Vec3 = [0, 0, 0];
  for (const c of cs) {
    const isA = c.a === index;
    // Lever arms at the step's end rotation (rA, rB are body-local)
    const r = turn(q, isA ? c.rA : c.rB);
    const [n, t1, t2] = basis(c.normal);
    const sg = isA ? 1 : -1;
    const fn = cross(r, scale(n, sg * c.lam[0]));
    const ff = cross(r, add(scale(t1, sg * c.lam[1]), scale(t2, sg * c.lam[2])));
    for (let k = 0; k < 3; k++) {
      tn[k] += fn[k] * DT;
      tf[k] += ff[k] * DT;
    }
  }
  return { normal: norm(tn), friction: norm(tf) };
}

/**
 * Step `steps` times through `step`, reading every body after each. Per body: its largest |ω|, the step where |ω| rose
 * most, and that step's contacts' angular impulse (normal rows and friction rows; a stopping step's final λ can be 0,
 * STE-3732); kind: 'stopping' (its speed fell by more than half there, from above 1 m/s), 'after stopping' (the step
 * after one), 'in contact' or 'free'; and the first step `gone` holds for it (-1: never).
 */
async function track(world: World, bodies: Body[], steps: number, step: () => void, gone: (b: Body) => boolean = () => false): Promise<Spin[]> {
  const out: Spin[] = bodies.map((b, i) => ({ body: i, index: b.index, peak: 0, at: -1, rise: -Infinity, kind: 'free', normal: 0, friction: 0, contacts: 0, gone: -1 }));
  const w0 = new Float64Array(bodies.length);
  const v0 = new Float64Array(bodies.length);
  const stopped = new Int32Array(bodies.length).fill(-9);
  for (let s = 0; s < steps; s++) {
    step();
    await world.read();
    const rising: number[] = [];
    bodies.forEach((b, i) => {
      const w = norm(b.angularVelocity), v = norm(b.velocity), o = out[i];
      if (v0[i] > 1 && v < 0.5 * v0[i]) stopped[i] = s;
      if (w > o.peak) o.peak = w;
      if (w - w0[i] > o.rise) {
        o.rise = w - w0[i];
        o.at = s;
        o.kind = stopped[i] === s ? 'stopping' : stopped[i] === s - 1 ? 'after stopping' : 'free';
        rising.push(i);
      }
      if (o.gone < 0 && gone(b)) o.gone = s;
      w0[i] = w;
      v0[i] = v;
    });
    if (!rising.length) continue;
    const byBody = new Map<number, GpuContact[]>();
    for (const c of await world.solver.readContactList()) for (const k of [c.a, c.b]) byBody.set(k, [...(byBody.get(k) ?? []), c]);
    for (const i of rising) {
      const o = out[i];
      const cs = byBody.get(o.index) ?? [];
      Object.assign(o, contactImpulse(cs, o.index, bodies[i].rotation), { contacts: cs.length });
      if (o.kind === 'free' && cs.length) o.kind = 'in contact';
    }
  }
  return out;
}

/** One line on the spinning bodies: |ω| percentiles, counts past 20/50/100 rad/s, and the kinds of their largest rises. */
function spinSummary(list: Spin[], threshold = 20): string {
  const peaks = list.map((s) => s.peak).sort((a, b) => a - b);
  const p = (f: number) => peaks[Math.min(peaks.length - 1, Math.floor(f * peaks.length))];
  const fast = list.filter((s) => s.peak > threshold);
  const kinds = new Map<string, number>();
  for (const s of fast) kinds.set(s.kind, (kinds.get(s.kind) ?? 0) + 1);
  const nf = fast.reduce((a, s) => a + s.normal, 0), ff = fast.reduce((a, s) => a + s.friction, 0);
  return `peak |ω| median ${p(0.5).toFixed(2)}, 99th ${p(0.99).toFixed(2)}, max ${p(1).toFixed(2)} rad/s; past 20/50/100 rad/s: ${[20, 50, 100].map((x) => peaks.filter((v) => v > x).length).join('/')}; ` +
    `those past ${threshold}: largest rise ${[...kinds].map(([k, n]) => `${n} ${k}`).join(', ') || 'none'}; their contact angular impulse in that step: normal rows ${nf.toExponential(2)}, friction rows ${ff.toExponential(2)} N·m·s`;
}

const equivalent = (w: number) => (w * w * DT) / 8;

// --- Scenes -------------------------------------------------------------------------------------------------------

type Kind = 'sphere' | 'box' | 'capsule';
const R = 0.05, HALF_SEGMENT = 0.1, TH = 0.01;

async function wallWorld(m: Mode, dt = 1 / 60): Promise<World> {
  const world = await World.create(opts(m, { maxBodies: 8, ccd: { minSpeed: 2 }, ...(dt !== 1 / 60 ? { dt } : {}) }));
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [2 * TH, 4, 4], position: [0, 2, 0], fixed: true });
  return world;
}
function addShot(world: World, kind: Kind, position: Vec3, velocity: Vec3, rotation: Quat, report = false): Body {
  const o = { position, velocity, ...(report ? { reportContacts: true } : {}) };
  if (kind === 'sphere') return world.addSphere({ radius: R, ...o })!;
  if (kind === 'box') return world.addBox({ size: [2 * R, 2 * R, 2 * R], rotation, ...o })!;
  return world.addCapsule({ radius: R, halfLength: HALF_SEGMENT, rotation, ...o })!;
}
const shotStart = (speed: number, angle: number): [Vec3, Vec3] => {
  const a = (angle * Math.PI) / 180;
  return [[1 + (0.37 * speed) / 60 * Math.cos(a), 2, -0.9], [-speed * Math.cos(a), 0, speed * Math.sin(a)]];
};

/** The 24 tilted shots at 120 Hz (120 steps), default and exactSpin. */
async function bullet120(): Promise<void> {
  console.log('\n== bullet-120: the tilted shots at dt 1/120 (bound: none crosses)');
  for (const m of MODES.slice(0, 2)) {
    const crossed: string[] = [];
    for (const kind of ['sphere', 'box', 'capsule'] as Kind[]) for (const speed of [50, 200]) for (const angle of [30, 60]) for (const tilt of [0.7, 1.3]) {
      const world = await wallWorld(m, 1 / 120);
      const [p, v] = shotStart(speed, angle);
      const b = addShot(world, kind, p, v, axisAngle([0.6, 0.48, 0.64], tilt));
      let x = false, peak = 0;
      for (let s = 0; s < 120; s++) {
        world.step();
        await world.read();
        peak = Math.max(peak, norm(b.angularVelocity));
        if (b.position[0] < 0 && Math.abs(b.position[2]) < 2) x = true;
      }
      if (x || (kind === 'box' && speed === 50 && angle === 30 && tilt === 0.7)) crossed.push(`${kind} ${speed} m/s ${angle}° tilt ${tilt}${x ? ' crosses' : ' holds'} (peak |ω| ${peak.toFixed(0)} rad/s)`);
      world.destroy();
    }
    console.log(`${m.name}: ${crossed.filter((c) => c.includes('crosses')).length} of 24 cross; ${crossed.join('; ')}`);
  }
}

async function bullet(): Promise<void> {
  console.log('\n== bullet: tilted shots into a 2 cm wall with ccd (bound: none crosses)');
  for (const m of MODES) {
    const crossed: string[] = [];
    for (const kind of ['sphere', 'box', 'capsule'] as Kind[]) for (const speed of [50, 200]) for (const angle of [30, 60]) for (const tilt of [0.7, 1.3]) {
      const world = await wallWorld(m);
      const [p, v] = shotStart(speed, angle);
      const b = addShot(world, kind, p, v, axisAngle([0.6, 0.48, 0.64], tilt));
      damp([b], m.c);
      let x = false;
      for (let s = 0; s < 60; s++) {
        world.step();
        await world.read();
        if (b.position[0] < 0 && Math.abs(b.position[2]) < 2) x = true;
      }
      if (x) crossed.push(`${kind} ${speed} m/s ${angle}° tilt ${tilt}`);
      world.destroy();
    }
    console.log(`${m.name}: ${crossed.length} of 24 cross${crossed.length ? ` (${crossed.join('; ')})` : ''}`);
  }
  // The crossing shot, step by step, with the default and with exactSpin
  for (const m of MODES.slice(0, 2)) {
    const world = await wallWorld(m);
    const [p, v] = shotStart(50, 30);
    const b = addShot(world, 'box', p, v, axisAngle([0.6, 0.48, 0.64], 0.7), true);
    const lines: string[] = [];
    for (let s = 1; s <= 40; s++) {
      world.step();
      await world.read();
      const cs = (await world.solver.readContactList()).filter((c) => c.a === b.index || c.b === b.index);
      const tn: Vec3 = [0, 0, 0], tf: Vec3 = [0, 0, 0];
      for (const c of cs) {
        const isA = c.a === b.index;
        const r = turn(b.rotation, isA ? c.rA : c.rB);
        const [n, t1, t2] = basis(c.normal);
        const sg = isA ? 1 : -1;
        const fn = cross(r, scale(n, sg * c.lam[0]));
        const ff = cross(r, add(scale(t1, sg * c.lam[1]), scale(t2, sg * c.lam[2])));
        for (let k = 0; k < 3; k++) { tn[k] += fn[k] * DT; tf[k] += ff[k] * DT; }
      }
      const w = norm(b.angularVelocity);
      if (s <= 12 || w > 5 || b.position[0] < 0.2) lines.push(`  step ${s}: x ${b.position[0].toFixed(3)} y ${b.position[1].toFixed(3)}, speed ${norm(b.velocity).toFixed(2)} m/s, |ω| ${w.toFixed(2)} rad/s, ${cs.length} contacts (λn ${cs.map((c) => c.lam[0].toFixed(3)).join(' ')}), angular impulse normal ${norm(tn).toExponential(2)} friction ${norm(tf).toExponential(2)} N·m·s`);
    }
    console.log(`box 50 m/s 30° tilt 0.7, ${m.name}:\n${lines.join('\n')}`);
    world.destroy();
  }
}

async function pourWorld(m: Mode, k: number, dt = 1 / 60) {
  const N = 4096, half = 4;
  const storage = { growth: 'adaptive' as const, perBody: { pairs: 6, manifolds: 4, contacts: 12 } };
  const world = await World.create(opts(m, { maxBodies: N + 8, ccd: { minSpeed: 2 }, storage, ...(k ? { gravity: perturbedGravity(k) } : {}), ...(dt !== 1 / 60 ? { dt } : {}) }));
  for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
    const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
    size[a] = 1;
    const position: Vec3 = [0, 0, 0];
    position[a] = s * (half + 0.5);
    world.addBox({ size, position, fixed: true, friction: 0.4 });
  }
  const bodies: Body[] = [];
  const rand = random(37);
  for (let i = 0; i < N; i++) {
    const a = i % 16, j = Math.floor(i / 16) % 16, l = Math.floor(i / 256);
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const position: Vec3 = [-1.9 + 0.25 * a + 0.02 * rand(), -1.9 + 0.36 * l, -1.9 + 0.25 * j + 0.02 * rand()];
    const velocity: Vec3 = [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)];
    bodies.push(world.addBox({ size: [0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()], position, rotation, velocity, friction: 0.4 })!);
  }
  damp(bodies, m.c);
  return { world, bodies, half };
}

/** The pour at 120 Hz (5 s, read every 20 steps), default and exactSpin, k 0-2. */
async function pour120(): Promise<void> {
  console.log('\n== pour-120: the pour at dt 1/120 (bound as at 60 Hz)');
  for (const m of MODES.slice(0, 2)) {
    const lost: number[] = [];
    for (const k of [0, 1, 2]) {
      const { world, bodies, half } = await pourWorld(m, k, 1 / 120);
      const gone = new Set<Body>();
      for (let r = 1; r <= 30; r++) {
        for (let s = 0; s < 20; s++) world.step();
        await world.read();
        for (const b of bodies) if (!(Math.max(...b.position.map(Math.abs)) < half)) gone.add(b);
      }
      lost.push(gone.size);
      world.destroy();
    }
    console.log(`${m.name}: lost ${lost.join(' ')} (mean ${(lost.reduce((a, b) => a + b, 0) / 3).toFixed(2)})`);
  }
}

async function pour(sweep = true): Promise<void> {
  console.log('\n== pour: 4,096 boxes into a closed room with ccd, k = 0-2 (bound: mean lost <= 5, any run <= 10)');
  if (sweep) for (const m of MODES) {
    const lost: number[] = [];
    for (const k of [0, 1, 2]) {
      const { world, bodies, half } = await pourWorld(m, k);
      const gone = new Set<Body>();
      for (let r = 1; r <= 30; r++) {
        for (let s = 0; s < 10; s++) world.step();
        await world.read();
        for (const b of bodies) if (!(Math.max(...b.position.map(Math.abs)) < half)) gone.add(b);
      }
      lost.push(gone.size);
      world.destroy();
    }
    console.log(`${m.name}: lost ${lost.join(' ')} (mean ${(lost.reduce((a, b) => a + b, 0) / 3).toFixed(2)})`);
  }
  for (const m of MODES.slice(0, 2)) {
    const { world, bodies, half } = await pourWorld(m, 0);
    const list = await track(world, bodies, 300, () => world.step(), (b) => !(Math.max(...b.position.map(Math.abs)) < half));
    const lostSpins = list.filter((s) => s.gone >= 0);
    console.log(`pour k 0, ${m.name}: ${lostSpins.length} lost; all: ${spinSummary(list)}`);
    if (lostSpins.length) console.log(`  the lost: ${spinSummary(lostSpins, 0)}; each: ${lostSpins.map((s) => `peak ${s.peak.toFixed(0)} rad/s, largest rise ${s.rise.toFixed(0)} at step ${s.at + 1} (${s.kind}), gone at step ${s.gone + 1}`).join('; ')}`);
    world.destroy();
  }
}

/**
 * The pour's energy (k 0, read every step), with the default and with exactSpin: the sum over the boxes of ½ m v²,
 * ½ ω·Iω (the moments about the body's own axes, and as the solver without bodyFrameInertia takes them, on the world
 * axes) and m g (y + 4) (above the floor's face); its largest rise in one step, and the boxes whose own energy rose
 * past what they had at the start (a box can only gain energy by being struck).
 */
async function pourEnergy(): Promise<void> {
  console.log('\n== pour-energy: the pour\'s energy over 5 s (J), default and exactSpin');
  for (const m of MODES.slice(0, 2)) {
    const { world, bodies } = await pourWorld(m, 0);
    const mass = bodies.map((b) => b.density * b.size[0] * b.size[1] * b.size[2]);
    const moments = bodies.map((b, i) => [0, 1, 2].map((k) => (mass[i] * (b.size[(k + 1) % 3] ** 2 + b.size[(k + 2) % 3] ** 2)) / 12) as Vec3);
    const energy = (i: number, own: boolean) => {
      const b = bodies[i];
      const w = own ? turn([-b.rotation[0], -b.rotation[1], -b.rotation[2], b.rotation[3]], b.angularVelocity) : b.angularVelocity;
      const I = moments[i];
      const spin = 0.5 * (I[0] * w[0] ** 2 + I[1] * w[1] ** 2 + I[2] * w[2] ** 2);
      return { move: 0.5 * mass[i] * norm(b.velocity) ** 2 + mass[i] * 9.81 * (b.position[1] + 4), spin };
    };
    const start = bodies.map((_, i) => energy(i, true));
    const total0 = start.reduce((a, e) => a + e.move + e.spin, 0);
    let prev = total0, rise = 0, riseAt = 0, peakSpin = 0, peakSpinWorld = 0;
    const gained = new Set<number>();
    const line: string[] = [];
    for (let s = 1; s <= 300; s++) {
      world.step();
      await world.read();
      let total = 0, spin = 0, spinWorld = 0;
      bodies.forEach((_, i) => {
        const e = energy(i, true);
        const ew = energy(i, false);
        total += e.move + e.spin;
        spin += e.spin;
        spinWorld += ew.spin;
        if (e.move + e.spin > 1.05 * (start[i].move + start[i].spin) + 1e-6) gained.add(i);
      });
      if (total - prev > rise) { rise = total - prev; riseAt = s; }
      peakSpin = Math.max(peakSpin, spin);
      peakSpinWorld = Math.max(peakSpinWorld, spinWorld);
      prev = total;
      if (s % 30 === 0) line.push(`${s}: ${total.toFixed(2)} (spin ${spin.toFixed(2)})`);
    }
    console.log(`${m.name}: at the start ${total0.toFixed(2)} J; largest one-step rise ${rise.toFixed(3)} J at step ${riseAt}; spin energy at most ${peakSpin.toFixed(2)} J (${peakSpinWorld.toFixed(2)} on the world axes); ${gained.size} boxes ended a step with more than 1.05 times their own start energy; total every 30 steps ${line.join(', ')}`);
    world.destroy();
  }
}

const cornerOf = (hf: Heightfield, [i, j]: [number, number]): Vec3 => [hf.xs[j], hf.local[i * hf.columns + j], hf.zs[i]];
function surfaceY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  const j = Math.min(Math.max(Math.floor(u), 0), hf.columns - 2), i = Math.min(Math.max(Math.floor(v), 0), hf.rows - 2);
  if (u < 0 || v < 0 || u > hf.columns - 1 || v > hf.rows - 1 || !heightfieldSolid(hf, i, j)) return null;
  const fu = u - j, fv = v - i;
  const t = 2 * (i * (hf.columns - 1) + j) + (fu >= fv ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map((k) => cornerOf(hf, k));
  const n = cross(sub(b, a), sub(c, a));
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1];
}

async function terrainWorld(m: Mode, k = 0) {
  const pts = hullPoints();
  const kinds = ['irregular', 'octahedron'].flatMap((name) => [0.2, 0.25].map((s) => hullOf(pts[name], s)));
  const rand = random(11);
  const side = 48, span = 120, rows = 257, size = 128;
  const specs = Array.from({ length: side * side }, (_, k) => {
    const x = -span / 2 + (span * ((k % side) + 0.2 + 0.6 * rand())) / side, z = -span / 2 + (span * (Math.floor(k / side) + 0.2 + 0.6 * rand())) / side;
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const at: Vec3 = [x, 0.6 + rand(), z];
    const velocity: Vec3 = [rand() - 0.5, 0, rand() - 0.5];
    return { shape: kinds[Math.floor(rand() * kinds.length)], at, rotation, velocity };
  });
  const heights = Array.from({ length: rows * rows }, (_, s) => {
    const i = Math.floor(s / rows), j = s % rows;
    const x = (j / (rows - 1) - 0.5) * size, z = (i / (rows - 1) - 0.5) * size;
    return 2 * Math.sin(x / 9) * Math.cos(z / 13) + 0.3 * Math.sin(x / 1.7 + z / 2.3);
  });
  const hf = prepareHeightfield({ heights, rows, columns: rows, size: [size, size] });
  const world = await World.create(opts(m, { maxBodies: specs.length + 4, ...(k ? { gravity: perturbedGravity(k) } : {}) }));
  world.addHeightfield({ heights, rows, columns: rows, size: [size, size], friction: 0.5 });
  const placed = specs.map(({ shape, at, rotation, velocity }) => ({
    body: addHullAt(world, shape, [at[0], surfaceY(hf, at[0], at[2])! + hf.center[1] + at[1], at[2]], rotation, { velocity, friction: 0.5 }),
    verts: hullPoly(shape).verts,
    inner: Math.min(...shape.faces.map((f) => f.d)),
  }));
  damp(placed.map((p) => p.body), m.c);
  const depthOf = (p: (typeof placed)[number]) => {
    let mine = -Infinity;
    for (const v of p.verts) {
      const q = sub(add(p.body.position, turn(p.body.rotation, v)), [0, hf.center[1], 0]);
      const under = surfaceY(hf, q[0], q[2]);
      if (under !== null) mine = Math.max(mine, under - q[1] - 0.01);
    }
    return mine;
  };
  return { world, placed, hf, depthOf };
}

async function terrain(modes = MODES, ks = [0], trace = true): Promise<void> {
  console.log(`\n== terrain: 2,304 hulls on a heightfield, 10 s (bounds: none lost, 99th percentile < 0.5 cm, deepest < 2 cm past the margin)${ks[0] ? `, gravity perturbed (k ${ks.join(', ')})` : ''}`);
  for (const m of modes) for (const k of ks) {
    const { world, placed, hf, depthOf } = await terrainWorld(m, k);
    const lost = new Set<number>();
    for (let k = 0; k < 6; k++) {
      for (let s = 0; s < 100; s++) world.step();
      await world.read();
      placed.forEach(({ body: b, inner }, i) => {
        const [x, y, z] = b.position;
        const s = surfaceY(hf, x, z);
        if (![x, y, z].every(Number.isFinite) || (s !== null && y - hf.center[1] < s - Math.min(inner, 0.1))) lost.add(i);
      });
    }
    const depths = placed.map((p, i) => (lost.has(i) ? -Infinity : depthOf(p))).map((d, i) => [d, i] as const).filter(([d]) => d > -Infinity).sort((a, b) => a[0] - b[0]);
    const at = (f: number) => depths[Math.min(depths.length - 1, Math.floor(f * depths.length))][0];
    const deepest = depths.slice(-3).map(([d, i]) => `body ${i} ${(100 * d).toFixed(2)} cm, |ω| ${norm(placed[i].body.angularVelocity).toFixed(2)}`);
    console.log(`${m.name}${k ? `, k ${k}` : ''}: lost ${lost.size}; past the margin: 99th ${(100 * at(0.99)).toFixed(3)} cm, deepest ${(100 * at(1)).toFixed(3)} cm, ${depths.filter(([d]) => d > 0.01).length} past 1 cm (deepest three: ${deepest.join('; ')})`);
    world.destroy();
  }
  // Per-step spins (600 steps, every body), with the default and exactSpin
  if (trace) for (const m of MODES.slice(0, 2)) {
    const { world, placed, depthOf } = await terrainWorld(m);
    const bodies = placed.map((p) => p.body);
    const list = await track(world, bodies, 600, () => world.step());
    const deep = placed.map((p, i) => [depthOf(p), i] as const).filter(([d]) => d > 0.01).map(([, i]) => list[i]);
    console.log(`terrain, ${m.name}: all: ${spinSummary(list)}`);
    if (deep.length) console.log(`  the ${deep.length} past 1 cm: ${deep.map((s) => `body ${s.body}: peak ${s.peak.toFixed(1)} rad/s at step ${s.at + 1} (${s.kind}; normal ${s.normal.toExponential(1)}, friction ${s.friction.toExponential(1)}), |ω| at 10 s ${norm(bodies[s.body].angularVelocity).toFixed(2)}`).join('; ')}`);
    world.destroy();
  }
}

async function compound(): Promise<void> {
  console.log('\n== compound: a 0.2 m sphere (density 300) and its one-part compound landing at 3 m/s on a dynamic slab, 5 s (bound: within max(1 mm, twice the sphere\'s own spread))');
  for (const m of MODES) {
    const worlds = await Promise.all([0, 1, 2].map(() => World.create(opts(m, { maxBodies: 4 }))));
    const slabs = worlds.map((w) => {
      w.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
      return w.addBox({ size: [1.2, 0.1, 1.2], density: 300, friction: 0.5, position: [1.3, 0.05, -0.7], velocity: [0, 0, 0] })!;
    });
    const pose = { position: [1.3, 0.7, -0.7] as Vec3, rotation: [0, 0, 0, 1] as Quat, velocity: [0.5, -3, 0.3] as Vec3 };
    const bodies = [
      worlds[0].addSphere({ radius: 0.2, density: 300, friction: 0.5, ...pose })!,
      worlds[1].addSphere({ radius: 0.2, density: 300, friction: 0.5, ...pose, position: [pose.position[0] + 1e-6, pose.position[1], pose.position[2]] })!,
      worlds[2].addCompound({ parts: [{ shape: 'sphere', radius: 0.2 }], density: 300, friction: 0.5, ...pose })!,
    ];
    worlds.forEach((_, k) => damp([bodies[k], slabs[k]], m.c));
    let twin = 0, twin10 = 0, self = 0, firstApart = -1, peak = 0;
    const lines: string[] = [];
    for (let step = 1; step <= 300; step++) {
      worlds.forEach((w) => w.step());
      await Promise.all(worlds.map((w) => w.read()));
      const d = Math.max(dist(bodies[0].position, bodies[2].position), dist(slabs[0].position, slabs[2].position));
      twin = Math.max(twin, d);
      if (step % 10 === 0) twin10 = Math.max(twin10, d);
      self = Math.max(self, dist(bodies[0].position, bodies[1].position), dist(slabs[0].position, slabs[1].position));
      peak = Math.max(peak, norm(bodies[0].angularVelocity));
      if (firstApart < 0 && d > 1e-4) firstApart = step;
      if (m.c === 0 && (step <= 3 || step % 30 === 0 || step === firstApart || (step >= 95 && step <= 125 && step % 5 === 0))) lines.push(`  step ${step}: sphere at x ${bodies[0].position[0].toFixed(3)} y ${bodies[0].position[1].toFixed(3)}, slab at x ${slabs[0].position[0].toFixed(3)}, sphere |ω| ${norm(bodies[0].angularVelocity).toFixed(3)} (compound ${norm(bodies[2].angularVelocity).toFixed(3)}) rad/s, ω difference ${dist(bodies[0].angularVelocity, bodies[2].angularVelocity).toExponential(2)}, apart ${d.toExponential(2)} m`);
    }
    console.log(`${m.name}: twin ${twin10.toExponential(2)} m at the test's reads (every 10th step; ${twin.toExponential(2)} at every step) (bound ${Math.max(1e-3, 2 * self).toExponential(1)}; own spread ${self.toExponential(2)}), first 0.1 mm apart at step ${firstApart}, peak |ω| ${peak.toFixed(2)} rad/s`);
    if (lines.length) console.log(lines.join('\n'));
    worlds.forEach((w) => w.destroy());
  }
}

/** The compound scene's bound metric for one mode with the landing velocity's x moved by dv (m/s). */
async function compoundTwin(m: Mode, dv: number): Promise<{ twin: number; self: number }> {
  const worlds = await Promise.all([0, 1, 2].map(() => World.create(opts(m, { maxBodies: 4 }))));
  const slabs = worlds.map((w) => {
    w.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
    return w.addBox({ size: [1.2, 0.1, 1.2], density: 300, friction: 0.5, position: [1.3, 0.05, -0.7], velocity: [0, 0, 0] })!;
  });
  const pose = { position: [1.3, 0.7, -0.7] as Vec3, rotation: [0, 0, 0, 1] as Quat, velocity: [0.5 + dv, -3, 0.3] as Vec3 };
  const bodies = [
    worlds[0].addSphere({ radius: 0.2, density: 300, friction: 0.5, ...pose })!,
    worlds[1].addSphere({ radius: 0.2, density: 300, friction: 0.5, ...pose, position: [pose.position[0] + 1e-6, pose.position[1], pose.position[2]] })!,
    worlds[2].addCompound({ parts: [{ shape: 'sphere', radius: 0.2 }], density: 300, friction: 0.5, ...pose })!,
  ];
  worlds.forEach((_, k) => damp([bodies[k], slabs[k]], m.c));
  let twin = 0, self = 0;
  for (let step = 1; step <= 300; step++) {
    worlds.forEach((w) => w.step());
    if (step % 10) continue;
    await Promise.all(worlds.map((w) => w.read()));
    twin = Math.max(twin, dist(bodies[0].position, bodies[2].position), dist(slabs[0].position, slabs[2].position));
    self = Math.max(self, dist(bodies[0].position, bodies[1].position), dist(slabs[0].position, slabs[1].position));
  }
  worlds.forEach((w) => w.destroy());
  return { twin, self };
}

/** The compound scene's bound over 16 landing velocities (vx + k mm/s), with the default and with exactSpin. */
async function compoundSpread(): Promise<void> {
  console.log('\n== compound-spread: the compound scene with the landing vx moved by 1-16 mm/s: how often each mode breaks the bound');
  for (const m of MODES.slice(0, 2)) {
    const out: string[] = [];
    let broke = 0;
    for (let k = 1; k <= 16; k++) {
      const { twin, self } = await compoundTwin(m, k * 1e-3);
      const bound = Math.max(1e-3, 2 * self);
      if (twin >= bound) broke++;
      out.push(`${(1000 * twin).toFixed(2)}${twin >= bound ? '!' : ''}`);
    }
    console.log(`${m.name}: ${broke} of 16 past the bound; twin (mm, ! past) ${out.join(' ')}`);
  }
}

/**
 * One ragdoll's runaway with exactSpin (argument: ragdoll,part,step; found by `ragdolls`): its part's |ω| every 10
 * steps from the start, then every step over the 60 before `step`, with its joints' angles, the part's contacts and
 * their normal and friction angular impulse, and whether its hinge is at a limit.
 */
async function ragdollTrace(): Promise<void> {
  const [doll, part, until] = (process.argv[4] ?? '124,3,1510').split(',').map(Number);
  for (const m of MODES.slice(0, 2)) {
    const world = await World.create(opts(m, { maxBodies: WORLD.maxBodies }));
    const scene = buildRagdollStairs(world);
    const d = scene.ragdolls[doll];
    const b = d.bodies[part];
    const mine = d.joints.filter((j) => j.a === b || j.b === b);
    const coarse: string[] = [];
    const fine: string[] = [];
    for (let s = 1; s <= until + 20; s++) {
      world.step();
      if (s % 10 && s < until - 60) continue;
      await world.read();
      const w = norm(b.angularVelocity);
      if (s < until - 60) { coarse.push(w.toFixed(1)); continue; }
      const cs = (await world.solver.readContactList()).filter((c) => c.a === b.index || c.b === b.index);
      const tn: Vec3 = [0, 0, 0], tf: Vec3 = [0, 0, 0];
      for (const c of cs) {
        const isA = c.a === b.index;
        const r = turn(b.rotation, isA ? c.rA : c.rB);
        const [n, t1, t2] = basis(c.normal);
        const sg = isA ? 1 : -1;
        const fn = cross(r, scale(n, sg * c.lam[0]));
        const ff = cross(r, add(scale(t1, sg * c.lam[1]), scale(t2, sg * c.lam[2])));
        for (let k = 0; k < 3; k++) { tn[k] += fn[k] * DT; tf[k] += ff[k] * DT; }
      }
      const others = d.bodies.map((o, k) => `${k}:${norm(o.angularVelocity).toFixed(0)}`).join(' ');
      fine.push(`  step ${s}: |ω| ${w.toFixed(2)}, speed ${norm(b.velocity).toFixed(2)}; joints ${mine.map((j) => `${j.type}${j.type === 'hinge' ? ` ${((j.angle * 180) / Math.PI).toFixed(1)}°${j.limits ? ` [${j.limits.map((x) => ((x * 180) / Math.PI).toFixed(0)).join(',')}]` : ''}` : ''}`).join(', ')}; ${cs.length} contacts, angular impulse normal ${norm(tn).toExponential(1)} friction ${norm(tf).toExponential(1)}; parts' |ω| ${others}`);
    }
    console.log(`ragdoll ${doll} part ${part}, ${m.name}: |ω| every 10 steps to ${until - 60}: ${coarse.join(' ')}`);
    console.log(fine.join('\n'));
    world.destroy();
  }
}

/**
 * Ragdoll 124's elbow, continued from exactSpin's own state (World.save at `from`, restored into a World built the
 * same way) under the default and exactSpin for 120 steps: does the default's read-back contain the blow-up? (argument:
 * from step, default 1495). Damping cannot be swapped in this way: a body's damping is part of the structure restore checks.
 */
async function ragdollSwap(): Promise<void> {
  const from = Number(process.argv[4] ?? 1495);
  console.log(`\n== ragdoll-swap: exactSpin's ragdolls saved at step ${from}, continued 120 steps in each mode`);
  const build = async (m: Mode) => {
    const world = await World.create(opts(m, { maxBodies: WORLD.maxBodies }));
    const scene = buildRagdollStairs(world);
    const bodies = scene.ragdolls.flatMap((d) => d.bodies);
    damp(bodies, m.c);
    return { world, scene, bodies, joints: scene.ragdolls.flatMap((d) => d.joints) };
  };
  const source = await build(MODES[1]);
  for (let s = 1; s <= from; s++) {
    source.world.step();
    if (s % 10 === 0) await source.world.read();
  }
  await source.world.read();
  const snapshot = await source.world.save();
  source.world.destroy();
  for (const m of MODES.slice(0, 2)) {
    const run = await build(m);
    try {
      await run.world.restore(snapshot);
    } catch (e) {
      console.log(`${m.name}: restore refused (${(e as Error).message.slice(0, 160)})`);
      run.world.destroy();
      continue;
    }
    const elbow = run.scene.ragdolls[124].joints[3];
    const fore = run.scene.ragdolls[124].bodies[5];
    let past = 0, peak = 0, worstPast = 0, worstJoint = -1;
    for (let s = 1; s <= 120; s++) {
      run.world.step();
      await run.world.read();
      past = Math.max(past, elbow.limits ? Math.max(elbow.limits[0] - elbow.angle, elbow.angle - elbow.limits[1]) : 0);
      peak = Math.max(peak, norm(fore.angularVelocity));
      run.joints.forEach((j, k) => {
        const p = j.type === 'hinge' && j.limits ? Math.max(j.limits[0] - j.angle, j.angle - j.limits[1]) : 0;
        if (p > worstPast) { worstPast = p; worstJoint = k; }
      });
    }
    console.log(`${m.name}: ragdoll 124's elbow at most ${((past * 180) / Math.PI).toFixed(2)}° past its limit, its forearm at most ${peak.toFixed(1)} rad/s; worst hinge anywhere ${((worstPast * 180) / Math.PI).toFixed(2)}° past (joint ${worstJoint})`);
    run.world.destroy();
  }
}

async function ragdolls(modes = MODES, ks = [0]): Promise<void> {
  console.log(`\n== ragdolls: 200 on stairs, 30 s (guards: anchor separation < 0.1 m, hinge past a limit < 30°; their own angular damping is 1/s)${ks[0] ? `, gravity perturbed (k ${ks.join(', ')})` : ''}`);
  for (const m of modes) for (const k of ks) {
    const world = await World.create(opts(m, { maxBodies: WORLD.maxBodies, ...(k ? { gravity: perturbedGravity(k) } : {}) }));
    const scene = buildRagdollStairs(world);
    const bodies = scene.ragdolls.flatMap((d) => d.bodies);
    const joints = scene.ragdolls.flatMap((d) => d.joints);
    damp(bodies, m.c);
    let separation = 0, past = 0, worstAt = -1, worstJoint = -1, peak = 0, peakBody = -1, peakAt = -1;
    const at = (b: Body, local: Vec3) => add(turn(b.rotation, local), b.position);
    for (let s = 1; s <= 1800; s++) {
      world.step();
      if (s % 10 === 0 || (s > 1740 && s % 6 === 0)) {
        await world.read();
        joints.forEach((j, k) => {
          const d = dist(at(j.a, j.anchorA), at(j.b, j.anchorB));
          const p = j.type === 'hinge' && j.limits ? Math.max(j.limits[0] - j.angle, j.angle - j.limits[1]) : 0;
          if (d > separation) separation = d;
          if (p > past) { past = p; worstAt = s; worstJoint = k; }
        });
        bodies.forEach((b, i) => {
          const w = norm(b.angularVelocity);
          if (w > peak) { peak = w; peakBody = i; peakAt = s; }
        });
      }
    }
    const j = joints[worstJoint];
    const part = (b: Body) => bodies.indexOf(b) % 11;
    console.log(`${m.name}${k ? `, k ${k}` : ''}: separation ${(1000 * separation).toFixed(1)} mm, past a limit ${((past * 180) / Math.PI).toFixed(2)}° (step ${worstAt}, joint ${worstJoint}: ${j ? `${j.type} between parts ${part(j.a)} and ${part(j.b)} of ragdoll ${Math.floor(bodies.indexOf(j.a) / 11)}` : '—'}); fastest |ω| seen ${peak.toFixed(1)} rad/s (part ${peakBody % 11} of ragdoll ${Math.floor(peakBody / 11)}, step ${peakAt})`);
    world.destroy();
  }
}

console.log(`adapter: ${[gpu.adapterInfo?.vendor, gpu.adapterInfo?.architecture, gpu.adapterInfo?.device].filter(Boolean).join(' · ')}`);
console.log(`the read-back's equivalent damping ω² h / 8 at 60 Hz: ${[5, 10, 20, 30, 50, 100].map((w) => `${w} rad/s ${equivalent(w).toFixed(2)}/s`).join(', ')}`);
for (const s of scenes) {
  const started = performance.now();
  if (s === 'bullet') await bullet();
  else if (s === 'bullet-120') await bullet120();
  else if (s === 'pour') await pour();
  else if (s === 'pour-trace') await pour(false);
  else if (s === 'pour-energy') await pourEnergy();
  else if (s === 'pour-120') await pour120();
  else if (s === 'terrain') await terrain();
  else if (s === 'compound') await compound();
  else if (s === 'compound-spread') await compoundSpread();
  else if (s === 'ragdolls') await ragdolls();
  else if (s === 'ragdoll-trace') await ragdollTrace();
  else if (s === 'ragdoll-swap') await ragdollSwap();
  else if (s === 'ragdolls-spread') await ragdolls(MODES.slice(0, 2), [1, 2, 3, 4, 5, 6, 7, 8]);
  else if (s === 'terrain-spread') await terrain(MODES.slice(0, 2), [1, 2, 3, 4], false);
  console.log(`(${s}: ${((performance.now() - started) / 1000).toFixed(0)} s)`);
}
void B_ANGVEL;
void BODY_FLOATS;
process.exit(0);
