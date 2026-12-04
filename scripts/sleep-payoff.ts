// Why piles do not sleep, and the candidate remedies (STE-3332 sleep payoff; docs/FINDINGS.md 2026-12-04
// "Why piles do not sleep"). In the 3D CPU reference, z up, 4 iterations as the scale showcase:
//
//   node --experimental-transform-types scripts/sleep-payoff.ts pile <count> <variant> [steps]
//       a copy of examples/showcase-scale-scene.ts's pile: steps until half and all of it sleep
//   node --experimental-transform-types scripts/sleep-payoff.ts probes <variant>...
//       the no-false-sleep probes of tests/sleeping-warm.test.ts, and the stack and pile scenes' sleep steps
//
// Variants: base (defaultSleep without spinners, the rule before 2026-12-04), roll and roll5 (rolling and spinning resistance, coefficient 0.02 and
// 0.005), damp (angular damping at 2/s below 0.25 rad/s, bodies in contact), spin (SleepParams.spinners
// 0.5, the remedy adopted: defaultSleep() since 2026-12-04). roll, roll5 and damp are measurement prototypes applied after each step,
// not solver features: they were measured and not adopted.

import { Solver } from '../src/avbd3d/ref/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { defaultSleep, type SleepParams } from '../src/avbd3d/ref/sleep.ts';

const PITCH = 0.8, SLAB = 2;
function random(seed: number) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function showcasePile(s: Solver, count: number): Rigid[] {
  const columns = Math.max(2, Math.ceil(Math.cbrt(3 * count)));
  const layers = Math.ceil(count / (columns * columns));
  const half = (columns * PITCH) / 2 + 0.5, wallHeight = Math.max(4, 0.6 * layers * PITCH);
  new Rigid(s, [2 * half + 2 * SLAB, 2 * half + 2 * SLAB, SLAB], 0, 0.5, [0, 0, -SLAB / 2]);
  for (const [sx, sy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const along = sx !== 0;
    new Rigid(s, [along ? SLAB : 2 * half + 2 * SLAB, along ? 2 * half + 2 * SLAB : SLAB, wallHeight], 0, 0.5, [sx * (half + SLAB / 2), sy * (half + SLAB / 2), wallHeight / 2]);
  }
  const rand = random(count);
  const pile: Rigid[] = [];
  for (let k = 0; k < count; k++) {
    const per = columns * columns, layer = Math.floor(k / per), i = k % columns, j = Math.floor((k % per) / columns);
    const p = [(i - (columns - 1) / 2) * PITCH + (rand() - 0.5) * 0.1, 0.6 + layer * PITCH + rand() * 0.1, (j - (columns - 1) / 2) * PITCH + (rand() - 0.5) * 0.1];
    const pos = [p[0], p[2], p[1]];
    if (rand() < 0.5) {
      const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5]; const l = Math.hypot(...q) || 1;
      const edge = () => 0.4 + rand() * 0.2;
      const b = new Rigid(s, [edge(), edge(), edge()], 1, 0.5, pos);
      b.positionAng.set(q.map((c) => c / l));
      pile.push(b);
    } else pile.push(new Capsule(s, 0.275, 0, 1, 0.5, pos));
  }
  return pile;
}

/** Candidate 1 (prototype): rolling and spinning resistance, torque bound coef × r × N per manifold, on relative ω. */
function rollingResistance(s: Solver, coef: number) {
  const dw = [0, 0, 0];
  for (const f of s.forces) {
    if (!(f instanceof Manifold) || !f.contacts.length) continue;
    const a = f.bodyA!, b = f.bodyB;
    let N = 0;
    for (const c of f.contacts) N += Math.abs(Math.min(c.lambda[0], 0));
    if (N === 0) continue;
    const dyn = (x: Rigid | null) => !!x && x.mass > 0 && !x.sleeping;
    for (let k = 0; k < 3; k++) dw[k] = a.velocityAng[k] - (b ? b.velocityAng[k] : 0);
    const w = Math.hypot(dw[0], dw[1], dw[2]);
    if (w === 0) continue;
    const r = Math.min(a.radius, b ? b.radius : Infinity);
    const tau = coef * r * N;
    for (const [x, sign] of [[a, 1], [b, -1]] as [Rigid | null, number][]) {
      if (!dyn(x)) continue;
      const I = Math.max(x!.moment[0], x!.moment[1], x!.moment[2]);
      const cut = Math.min(w, (tau * s.dt) / I) / w;
      for (let k = 0; k < 3; k++) x!.velocityAng[k] -= sign * dw[k] * cut * (dyn(a) && dyn(b) ? 0.5 : 1);
    }
  }
}
/** Candidate 3 (prototype): angular damping (rate c, 1/s) only below |ω| < below, bodies in contact only. */
function lowSpeedDamping(s: Solver, below: number, rate: number) {
  const touching = new Set<Rigid>();
  for (const f of s.forces) if (f instanceof Manifold && f.contacts.length) { touching.add(f.bodyA!); if (f.bodyB) touching.add(f.bodyB); }
  const k = Math.exp(-rate * s.dt);
  for (const b of touching) if (b.mass > 0 && !b.sleeping && Math.hypot(...b.velocityAng) < below) for (let i = 0; i < 3; i++) b.velocityAng[i] *= k;
}

type Variant = { name: string; sleep: SleepParams; hook?: (s: Solver) => void };
const noSpinners: SleepParams = { ...defaultSleep(), spinners: undefined };
const VARIANTS: Record<string, Variant> = {
  base: { name: 'defaultSleep without spinners', sleep: noSpinners },
  roll: { name: 'rolling resistance 0.02', sleep: noSpinners, hook: (s) => rollingResistance(s, 0.02) },
  roll5: { name: 'rolling resistance 0.005', sleep: noSpinners, hook: (s) => rollingResistance(s, 0.005) },
  damp: { name: 'damping < 0.25 rad/s at 2/s', sleep: noSpinners, hook: (s) => lowSpeedDamping(s, 0.25, 2) },
  spin: { name: 'defaultSleep (spinner quorum, cap 0.5 rad/s)', sleep: defaultSleep() },
};

function pileRun(count: number, variant: string, steps: number) {
  const v = VARIANTS[variant];
  const s = new Solver();
  s.iterations = 4;
  const pile = showcasePile(s, count);
  s.sleep = v.sleep;
  const t0 = performance.now();
  let first = -1, all = -1;
  const out: string[] = [];
  for (let i = 1; i <= steps; i++) {
    s.step();
    v.hook?.(s);
    const asleep = pile.filter((b) => b.sleeping).length;
    if (first < 0 && asleep > count / 2) first = i;
    if (all < 0 && asleep === count) { all = i; }
    if (i % 600 === 0) {
      const spin = pile.filter((b) => !b.sleeping && Math.hypot(...b.velocityAng) > 0.05).length;
      out.push(`${i}:${asleep}(${spin}sp)`);
    }
    if (all > 0 && i >= all + 60) break;
  }
  console.log(`${v.name} n=${count}: half asleep at ${first}, all at ${all}; ${out.join(' ')}; ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}


const make = (v: Variant) => { const s = new Solver(); s.sleep = v.sleep; return s; };
const step = (s: Solver, v: Variant) => { s.step(); v.hook?.(s); };
const ground = (s: Solver) => new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
const dyn = (s: Solver) => s.bodies.filter((b) => b.mass > 0 || b.sleeping);
function settle(s: Solver, v: Variant, max = 1800) { for (let i = 1; i <= max; i++) { step(s, v); if (dyn(s).every((b) => b.sleeping)) return i; } return -1; }
function pile3(s: Solver, seed = 1) {
  let state = seed; const rnd = () => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
    const b = new Rigid(s, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i * 1.2 + 0.2 * rnd(), j * 1.2 + 0.2 * rnd(), 1 + k * 0.9]);
    const a = 0.3 * rnd(); b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
  }
}
function probes(keys: string[]) {
for (const key of keys) {
  const v = VARIANTS[key];
  const r: string[] = [];
  { // thrown
    const s = make(v); ground(s); const b = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1.01], [0, 0, 5]);
    let bad = -1; for (let i = 0; i < 200; i++) { step(s, v); if (b.positionLin[2] > 1.05 && b.sleeping && bad < 0) bad = i; }
    r.push(`thrown ${bad < 0 ? 'ok' : 'ASLEEP IN AIR @' + bad}`);
  }
  for (const deg of [5, 1, 0.5]) {
    const s = make(v); const a = (deg * Math.PI) / 180;
    const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]); ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
    const ball = new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
    let bad = -1; for (let i = 1; i <= 600; i++) { step(s, v); if (ball.sleeping && bad < 0) bad = i; }
    r.push(`${deg}° ${bad < 0 ? 'ok' : 'ASLEEP @' + bad} v ${Math.hypot(...ball.velocityLin).toFixed(3)}`);
  }
  { // pendulum
    const s = make(v); const th = 0.1;
    const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
    new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
    let at = -1; for (let i = 1; i <= 3600 && at < 0; i++) { step(s, v); if (b.sleeping) at = i; }
    r.push(`pendulum asleep @${at} x ${b.positionLin[0].toFixed(4)} ${at > 600 && Math.abs(b.positionLin[0]) < 0.0223 ? 'ok' : 'BAD'}`);
  }
  { // leaning tower
    const s = make(v); ground(s);
    const tower = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [i * 0.07, 0, 1 + i]));
    for (let i = 0; i < 1200; i++) step(s, v);
    r.push(`tower top z ${tower[9].positionLin[2].toFixed(2)} ${tower[9].positionLin[2] < 2 ? 'ok' : 'BAD'}`);
  }
  { const s = make(v); ground(s); for (let i = 0; i < 5; i++) new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1 + i]); r.push(`5-stack asleep @${settle(s, v)}`); }
  { const s = make(v); ground(s); for (let i = 0; i < 10; i++) new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1 + i]); r.push(`10-stack @${settle(s, v)}`); }
  { const s = make(v); ground(s); pile3(s); r.push(`3x3x3 pile @${settle(s, v)}`); }
  console.log(`${v.name}: ${r.join('; ')}`);
}
}

const [mode, ...rest] = process.argv.slice(2);
if (mode === 'pile') pileRun(Number(rest[0] ?? 1000), rest[1] ?? 'base', Number(rest[2] ?? 9000));
else if (mode === 'probes') probes(rest.length ? rest : Object.keys(VARIANTS));
else console.log('usage: sleep-payoff.ts pile <count> <variant> [steps] | probes [variant...]');
