// Measurements for S2, island sleeping in the 3D CPU reference (src/avbd3d/ref/sleep.ts;
// docs/SLEEPING_AND_DISPATCH_DESIGN.md §7, STE-3332). CPU only, deterministic: every number is the
// same on any machine except the ms columns. Four parts:
//   1. time to sleep and the work left once asleep, for the demo scenes and seeded box piles;
//   2. wake quality with cold contacts (warm-start option (a), §4.6): the settled Stack (10 boxes)
//      and Pyramid woken by wake() alone and by a 0.1 m/s tap on the top body, against the same
//      scene never slept and given the same tap at the same step;
//   3. false-sleep probes: a pendulum by amplitude, a ball from rest on slopes, leaning towers;
//   4. the same pile woken by a falling box: the one-step wake latency, step by step.
// Usage: node --experimental-transform-types --no-warnings scripts/sleep-reference.ts [--large]
//   (--large adds a 1,000-box pile: 3,600 steps at about 75 ms each on the M4 Max)
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { s2Sleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const large = process.argv.includes('--large');
const mm = (m: number): string => (m * 1000).toFixed(1);

function solver(sleep: boolean): Solver {
  const s = new Solver();
  if (sleep) s.sleep = s2Sleep(); // S2's rule: these are S2's measurements (scripts/sleep-s2b.ts measures S2b's)
  return s;
}

/** A seeded n×n×layers pile of jittered boxes on a ground (the test's 3×3×3 pile, larger). */
function pile(s: Solver, n: number, layers: number, seed = 1): void {
  new Rigid(s, [200, 200, 1], 0, 0.5, [0, 0, 0]);
  let state = seed;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const b = new Rigid(s, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i * 1.2 + 0.2 * rnd(), j * 1.2 + 0.2 * rnd(), 1 + k * 0.9]);
    const a = 0.3 * rnd();
    b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
  }
}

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

console.log('# 1. Time to sleep (default thresholds 0.05 m/s, 0.05 rad/s, 0.5 s; 10 iterations, dt 1/60)');
const settleCases: [string, (s: Solver) => void][] = [
  ...['Stack', 'Stack Ratio', 'Pyramid', 'Soft Body', 'Bridge', 'Breakable', 'Static Friction', 'Rope', 'Heavy Rope'].map((n) => [n, (s: Solver) => sceneByName(n).build(s)] as [string, (s: Solver) => void]),
  ['pile 3x3x3', (s) => pile(s, 3, 3)],
  ['pile 6x6x3', (s) => pile(s, 6, 3)],
  ...(large ? [['pile 10x10x10', (s: Solver) => pile(s, 10, 10)] as [string, (s: Solver) => void]] : []),
];
for (const [name, build] of settleCases) {
  const s = solver(true);
  build(s);
  const dyn = s.bodies.filter((b) => b.mass > 0);
  let first = -1;
  let all = -1;
  const t0 = performance.now();
  let steps = 0;
  const max = 3600;
  while (steps < max && all < 0) {
    s.step();
    steps++;
    if (first < 0 && dyn.some((b) => b.sleeping)) first = steps;
    if (dyn.every((b) => b.sleeping)) all = steps;
  }
  const ms = (performance.now() - t0) / steps;
  const islands = new Set(dyn.map((b) => s.sleepState!.islandOf(b)).filter((i) => i));
  let after = '';
  if (all > 0) {
    const t1 = performance.now();
    for (let i = 0; i < 60; i++) s.step();
    const c = s.sleepCounters!;
    after = ` | asleep: ${((performance.now() - t1) / 60).toFixed(2)} ms/step, primal ${c.primalSolves}, dual ${c.dualUpdates}, init ${c.forcesInitialized}, pairs skipped ${c.pairsSkipped}`;
  }
  console.log(`${name.padEnd(16)} bodies ${String(dyn.length).padStart(4)}  first asleep ${first}  all asleep ${all < 0 ? `no (by ${max})` : all}  islands ${islands.size}  awake ${ms.toFixed(2)} ms/step${after}`);
}

console.log('\n# 2. Wake quality with cold contacts (600 steps after the wake; control: never slept, same tap at the same step)');
for (const name of ['Stack', 'Pyramid']) {
  for (const tap of [0, 0.1]) {
    const row: string[] = [];
    for (const sleep of [false, true]) {
      const s = solver(sleep);
      sceneByName(name).build(s);
      const T = 600;
      for (let i = 0; i < T; i++) s.step();
      const dyn = s.bodies.filter((b) => b.mass > 0);
      const asleep = dyn.filter((b) => b.sleeping).length;
      const top = dyn.reduce((a, b) => (b.positionLin[2] > a.positionLin[2] ? b : a));
      const p0 = dyn.map((b) => [...b.positionLin]);
      top.velocityLin[0] += tap;
      if (sleep) s.wake(top);
      let pen = 0;
      let disp = 0;
      let first = 0;
      let v = 0;
      let again = -1;
      for (let k = 1; k <= 600; k++) {
        s.step();
        pen = Math.max(pen, penetration(s));
        let d = 0;
        dyn.forEach((b, i) => {
          d = Math.max(d, Math.hypot(b.positionLin[0] - p0[i][0], b.positionLin[1] - p0[i][1], b.positionLin[2] - p0[i][2]));
          if (!b.sleeping) v = Math.max(v, Math.hypot(...b.velocityLin));
        });
        if (k === 1) first = d;
        disp = Math.max(disp, d);
        if (sleep && again < 0 && k > 1 && s.sleepCounters!.awake === 0) again = k;
      }
      const sag = top.positionLin[2] - p0[dyn.indexOf(top)][2];
      row.push(`${sleep ? `woken (asleep at wake ${asleep}/${dyn.length}, asleep again after ${again})` : 'control'}: max pen ${mm(pen)} mm, max disp ${mm(disp)} mm, first-step disp ${mm(first)} mm, top dz ${mm(sag)} mm, max |v| ${v.toFixed(3)} m/s`);
    }
    console.log(`${name} tap ${tap} m/s\n  ${row.join('\n  ')}`);
  }
}

console.log('\n# 3. False-sleep probes');
for (const th of [0.3, 0.1, 0.05, 0.02]) {
  const s = solver(true);
  const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
  new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
  let at = -1;
  for (let i = 1; i <= 3600 && at < 0; i++) {
    s.step();
    if (b.sleeping) at = i;
  }
  console.log(`pendulum L 1 m, amplitude ${th} rad (peak ${(th * Math.sqrt(10)).toFixed(3)} m/s): asleep at step ${at}, x ${mm(b.positionLin[0])} mm`);
}
for (const deg of [5, 1, 0.5, 0.25]) {
  const s = solver(true);
  const a = (deg * Math.PI) / 180;
  const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]);
  ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
  const ball = new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
  let at = -1;
  for (let i = 1; i <= 1200 && at < 0; i++) {
    s.step();
    if (ball.sleeping) at = i;
  }
  console.log(`ball r 0.5 from rest on a ${deg}° slope: asleep at step ${at}, |v| ${Math.hypot(...ball.velocityLin).toFixed(3)} m/s, x ${ball.positionLin[0].toFixed(3)} m`);
}
for (const dx of [0.0675, 0.07, 0.1]) {
  const out: string[] = [];
  for (const sleep of [false, true]) {
    const s = solver(sleep);
    new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
    const tower = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [i * dx, 0, 1 + i]));
    let at = -1;
    for (let i = 1; i <= 1800; i++) {
      s.step();
      if (at < 0 && tower[9].sleeping) at = i;
    }
    out.push(`${sleep ? `sleep (top asleep at ${at})` : 'plain'}: top z ${tower[9].positionLin[2].toFixed(2)}`);
  }
  console.log(`leaning tower of 10, ${dx} m per box: ${out.join(', ')}`);
}

console.log('\n# 4. One-step wake latency: a box dropped on the sleeping 3x3x3 pile');
{
  const s = solver(true);
  pile(s, 3, 3);
  for (let i = 0; i < 600; i++) s.step();
  const dyn = s.bodies.filter((b) => b.mass > 0);
  const drop = new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [1.2, 1.2, 4], [0, 0, -2]);
  for (let i = 1; i <= 60; i++) {
    s.step();
    const c = s.sleepCounters!;
    const touching = drop.forces.some((f) => f instanceof Manifold && f.contacts.length > 0);
    if (touching || c.woke > 0) console.log(`step ${i}: drop touching ${touching}, woke ${c.woke}, asleep ${dyn.filter((b) => b.sleeping).length}/${dyn.length}, primal solves ${c.primalSolves}`);
    if (c.woke > 0) break;
  }
}
