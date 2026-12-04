// Measurements for S2b (STE-3332): warm wake and large piles in the 3D CPU reference
// (src/avbd3d/ref/sleep.ts; docs/SLEEPING_AND_DISPATCH_DESIGN.md §7, S2b progress). CPU only,
// deterministic except the ms columns.
//   wake    wake quality, cold (S2) against warm (parked manifolds) and the recommended rule, against
//           the same scene never slept
//   settle  time to sleep and the penetration left when asleep, S2's rule against the recommended one
//   probes  the no-false-sleep probes under both rules
//   pile    the 1,000-box pile under each sleep rule evaluated (pile [label ...] runs only those;
//           3,600 steps at 60-130 ms each on the M4 Max)
// Usage: node --experimental-transform-types --no-warnings scripts/sleep-s2b.ts wake|settle|probes|pile
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { defaultSleep, s2Sleep, type SleepParams } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const mm = (m: number): string => (m * 1000).toFixed(1);
const xA = vec3();
const xB = vec3();
/** Deepest penetration over the current manifolds' contacts at the bodies' current poses. */
function penetration(s: Solver): number {
  let p = 0;
  for (const f of s.forces) {
    if (!(f instanceof Manifold)) continue;
    for (const c of f.contacts) {
      transform(xA, f.bodyA!.positionLin, f.bodyA!.positionAng, c.rA);
      transform(xB, f.bodyB.positionLin, f.bodyB.positionAng, c.rB);
      p = Math.max(p, -(f.basis[0] * (xA[0] - xB[0]) + f.basis[1] * (xA[1] - xB[1]) + f.basis[2] * (xA[2] - xB[2])));
    }
  }
  return p;
}

const ground = (s: Solver): Rigid => new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
export const wakeScenes: [string, (s: Solver) => void][] = [
  ['Stack (10)', (s) => sceneByName('Stack').build(s)],
  ['Pyramid', (s) => sceneByName('Pyramid').build(s)],
  ['Stack (20)', (s) => {
    ground(s);
    for (let i = 0; i < 20; i++) new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1 + i]);
  }],
  ['Wall (6×10)', (s) => {
    ground(s);
    // Running bond: bricks 1 × 0.5 × 0.5, every other course offset by half a brick
    for (let k = 0; k < 10; k++) for (let i = 0; i < 6; i++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [i * 1.01 + (k % 2) * 0.5, 0, 0.75 + k * 0.5]);
  }],
  ['Chain on stack', (s) => {
    ground(s);
    for (let i = 0; i < 4; i++) new Rigid(s, [3, 2, 1], 1, 0.5, [0, 0, 1 + i]);
    // Five links joined end to end by ball joints, lying along the top slab
    let prev: Rigid | null = null;
    for (let i = 0; i < 5; i++) {
      const link = new Rigid(s, [0.5, 0.3, 0.3], 1, 0.5, [-1.1 + i * 0.55, 0, 4.66]);
      if (prev) new Joint(s, prev, link, [0.275, 0, 0], [-0.275, 0, 0]);
      prev = link;
    }
  }],
];

export interface WakeRun {
  asleepAtWake: number;
  bodies: number;
  pen: number;
  disp: number;
  first: number;
  speed: number;
  topDz: number;
  dropMax: number;
  again: number;
}

/** Settle `settle` steps, tap the top body (or not), wake it, run `after` steps and measure. */
export function wakeRun(build: (s: Solver) => void, sleep: SleepParams | null, tap: number, settle = 1200, after = 600): WakeRun {
  const s = new Solver();
  s.sleep = sleep;
  build(s);
  for (let i = 0; i < settle; i++) s.step();
  const dyn = s.bodies.filter((b) => b.mass > 0);
  const asleepAtWake = dyn.filter((b) => b.sleeping).length;
  const top = dyn.reduce((a, b) => (b.positionLin[2] > a.positionLin[2] ? b : a));
  const p0 = dyn.map((b) => [...b.positionLin]);
  top.velocityLin[0] += tap;
  if (sleep) s.wake(top);
  let pen = 0;
  let disp = 0;
  let first = 0;
  let speed = 0;
  let again = -1;
  for (let k = 1; k <= after; k++) {
    s.step();
    pen = Math.max(pen, penetration(s));
    let d = 0;
    dyn.forEach((b, i) => {
      d = Math.max(d, Math.hypot(b.positionLin[0] - p0[i][0], b.positionLin[1] - p0[i][1], b.positionLin[2] - p0[i][2]));
      if (!b.sleeping) speed = Math.max(speed, Math.hypot(...b.velocityLin));
    });
    if (k === 1) first = d;
    disp = Math.max(disp, d);
    if (sleep && again < 0 && k > 1 && s.sleepCounters!.awake === 0) again = k;
  }
  const dropMax = Math.max(...dyn.map((b, i) => p0[i][2] - b.positionLin[2]));
  return { asleepAtWake, bodies: dyn.length, pen, disp, first, speed, topDz: top.positionLin[2] - p0[dyn.indexOf(top)][2], dropMax, again };
}

function wakeTable(): void {
  console.log('# Wake quality: 1,200 steps settled, then woken (wake() on the top body, with or without a 0.1 m/s tap along x), 600 steps measured');
  console.log('| Scene | Tap | Run | Asleep at wake | Max pen mm | Max disp mm | First step mm | Peak m/s | Top dz mm | Max drop mm | Asleep again |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|');
  for (const [name, build] of wakeScenes) {
    for (const tap of [0, 0.1]) {
      for (const [run, sleep] of [['control', null], ['S2 (cold)', s2Sleep()], ['S2 + warm', { ...s2Sleep(), warm: true }], ['S2 + warm + depth 1 cm', { ...s2Sleep(), warm: true, depth: 0.01 }], ['recommended', defaultSleep()]] as const) {
        const r = wakeRun(build, sleep, tap);
        console.log(`| ${name} | ${tap} | ${run} | ${sleep ? `${r.asleepAtWake}/${r.bodies}` : '—'} | ${mm(r.pen)} | ${mm(r.disp)} | ${mm(r.first)} | ${r.speed.toFixed(3)} | ${mm(r.topDz)} | ${mm(r.dropMax)} | ${sleep ? r.again : '—'} |`);
      }
    }
  }
}

const part = process.argv[2];
if (part === 'wake') wakeTable();

/** The S2 seeded n×n×layers pile of thin jittered boxes on a ground (sleep-reference.ts's). */
export function pile(s: Solver, n: number, layers: number, seed = 1): void {
  new Rigid(s, [200, 200, 1], 0, 0.5, [0, 0, 0]);
  let state = seed;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const b = new Rigid(s, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i * 1.2 + 0.2 * rnd(), j * 1.2 + 0.2 * rnd(), 1 + k * 0.9]);
    const a = 0.3 * rnd();
    b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
  }
}

/** One sleep rule on the 1,000-box pile: awake counts over time, when it all sleeps, and the end-of-step cost. */
export function pileRun(label: string, sleep: SleepParams, iterations = 10, steps = 3600, n = 10, layers = 10): void {
  const s = new Solver();
  s.iterations = iterations;
  s.sleep = sleep;
  pile(s, n, layers);
  const dyn = s.bodies.filter((b) => b.mass > 0);
  // Time the sleep bookkeeping at the step's end (the criterion's cost) apart from the step
  let endMs = 0;
  let frozen = 0;
  let frozenV = 0;
  let frozenSmooth = 0;
  let endCalls = 0;
  let first = -1;
  let all = -1;
  const samples: string[] = [];
  const t0 = performance.now();
  for (let i = 1; i <= steps && all < 0; i++) {
    const book = s.sleepState;
    if (book && !Object.hasOwn(book, 'end')) {
      const end = book.end.bind(book);
      book.end = (sv, p) => {
        // Members about to fall asleep while not still for `time` (frozen by a quorum): their speeds
        const ema = (book as unknown as { ema: WeakMap<object, Float64Array> }).ema;
        const before = dyn.filter((b) => !b.sleeping).map((b) => {
          const e = ema.get(b);
          return { b, v: Math.hypot(...b.velocityLin), e: e ? Math.hypot(e[0], e[1], e[2]) : 0 };
        });
        const t = performance.now();
        end(sv, p);
        for (const { b, v, e } of before) {
          if (!b.sleeping || b.stillTime >= p.time) continue;
          frozen++;
          frozenV = Math.max(frozenV, v);
          frozenSmooth = Math.max(frozenSmooth, e);
        }
        endMs += performance.now() - t;
        endCalls++;
      };
    }
    s.step();
    const asleep = dyn.filter((b) => b.sleeping).length;
    if (first < 0 && asleep > 0) first = i;
    if (asleep === dyn.length) all = i;
    if (i % 600 === 0) samples.push(`${i / 60}s ${dyn.length - asleep}`);
  }
  const ms = (performance.now() - t0) / (all > 0 ? all : steps);
  const islands = new Set(dyn.map((b) => s.sleepState!.islandOf(b)).filter((x) => x));
  const biggest = Math.max(0, ...[...islands].map((x) => x!.members.length));
  console.log(`| ${label} | ${iterations} | ${first} | ${all < 0 ? `no (by ${steps})` : all} | ${samples.join(', ')} | ${islands.size} (largest ${biggest}) | ${ms.toFixed(1)} | ${(endMs / Math.max(1, endCalls)).toFixed(2)} | ${frozen} (${frozenV.toFixed(3)} / ${frozenSmooth.toFixed(3)} m/s) |`);
}

if (part === 'pile') {
  const which = process.argv.slice(3);
  const d = s2Sleep();
  const rules: [string, SleepParams, number][] = [
    ['S2', d, 10],
    ['S2, 20 iterations', d, 20],
    ['quorum 0.05', { ...d, quorum: 0.05 }, 10],
    ['smooth 8', { ...d, smooth: 8 }, 10],
    ['smooth 16', { ...d, smooth: 16 }, 10],
    ['smooth 16, quorum 0.02', { ...d, smooth: 16, quorum: 0.02 }, 10],
    ['smooth 16, quorum 0.05', { ...d, smooth: 16, quorum: 0.05 }, 10],
    ['recommended', defaultSleep(), 10],
    ['recommended, 20 iterations', defaultSleep(), 20],
  ];
  console.log('| Rule | Iterations | First asleep | All asleep at step | Awake bodies by time | Sleeping islands | ms/step | Sleep end ms/step | Put to sleep not still (max speed / smoothed) |');
  console.log('|---|---|---|---|---|---|---|---|---|');
  for (const [label, sleep, it] of rules) if (which.length === 0 || which.includes(label)) pileRun(label, sleep, it);
}

if (part === 'settle') {
  console.log('| Scene | Bodies | Rule | First asleep | All asleep at step | Islands | Deepest contact past the margin when asleep, mm |');
  console.log('|---|---|---|---|---|---|---|');
  const cases: [string, (s: Solver) => void][] = [
    ...wakeScenes,
    ...['Soft Body', 'Bridge', 'Rope'].map((n) => [n, (s: Solver) => sceneByName(n).build(s)] as [string, (s: Solver) => void]),
    ['pile 3×3×3', (s) => pile(s, 3, 3)],
    ['pile 6×6×3', (s) => pile(s, 6, 3)],
  ];
  for (const [name, build] of cases) {
    for (const [rule, sleep] of [['S2', s2Sleep()], ['recommended', defaultSleep()]] as const) {
      const s = new Solver();
      s.sleep = sleep;
      build(s);
      const dyn = s.bodies.filter((b) => b.mass > 0);
      let first = -1;
      let all = -1;
      for (let i = 1; i <= 3600 && all < 0; i++) {
        s.step();
        if (first < 0 && dyn.some((b) => b.sleeping)) first = i;
        if (dyn.every((b) => b.sleeping)) all = i;
      }
      let deep = 0;
      for (const f of s.forces) if (f instanceof Manifold && (f.bodyA!.sleeping || f.bodyB.sleeping)) for (const c of f.contacts) deep = Math.max(deep, -c.C0[0]);
      const islands = new Set(dyn.map((b) => s.sleepState!.islandOf(b)).filter((x) => x)).size;
      console.log(`| ${name} | ${dyn.length} | ${rule} | ${first} | ${all < 0 ? 'no (by 3600)' : all} | ${islands} | ${rule === 'S2' ? '— (dropped)' : mm(deep)} |`);
    }
  }
}

if (part === 'probes') {
  for (const [rule, p] of [['S2', s2Sleep()], ['recommended', defaultSleep()]] as const) {
    const out: string[] = [];
    {
      const s = new Solver();
      s.sleep = p;
      ground(s);
      const b = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1.01], [0, 0, 5]);
      let bad = false;
      for (let i = 0; i < 200; i++) {
        s.step();
        if (b.positionLin[2] > 1.05 && b.sleeping) bad = true;
      }
      out.push(`throw: ${bad ? 'ASLEEP IN THE AIR' : 'never asleep in the air'}`);
    }
    for (const deg of [5, 1, 0.5, 0.25]) {
      const s = new Solver();
      s.sleep = p;
      const a = (deg * Math.PI) / 180;
      const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]);
      ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
      const ball = new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
      let at = -1;
      for (let i = 1; i <= 1200 && at < 0; i++) {
        s.step();
        if (ball.sleeping) at = i;
      }
      out.push(`ball on ${deg}°: ${at < 0 ? 'never' : `step ${at}`}`);
    }
    for (const th of [0.3, 0.1, 0.05, 0.02]) {
      const s = new Solver();
      s.sleep = p;
      const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
      new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
      let at = -1;
      for (let i = 1; i <= 3600 && at < 0; i++) {
        s.step();
        if (b.sleeping) at = i;
      }
      out.push(`pendulum ${th} rad: step ${at}, x ${mm(b.positionLin[0])} mm`);
    }
    for (const dx of [0.0675, 0.07, 0.1]) {
      const s = new Solver();
      s.sleep = p;
      ground(s);
      const tower = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [i * dx, 0, 1 + i]));
      for (let i = 0; i < 1800; i++) s.step();
      out.push(`tower ${dx} m/box: top z ${tower[9].positionLin[2].toFixed(2)}`);
    }
    console.log(`${rule}:\n  ${out.join('\n  ')}`);
  }
}
