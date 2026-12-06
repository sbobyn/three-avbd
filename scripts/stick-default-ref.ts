// STE-3767, stickByForce as a default candidate: what else changes, in the CPU reference. Default against
// Solver.stickByForce on sliding that should happen, sliding that should not, and things at rest. Measurement only;
// CPU reference on the M4 Max: poses, no timings. The GPU's side: scripts/stick-default-gpu.ts. The Pyramid:
// scripts/stick-default-pyramid.ts.
//
//   node --experimental-transform-types --no-warnings scripts/stick-default-ref.ts [slopes] [push] [friction] [rest] [scenes]
//
// dt 1/60, 10 iterations throughout. slopes and push: a 0.3 m box of density 1, μ 0.5 (friction angle 26.565°; 0.99
// of the cone is 26.336°), g 9.81, on a fixed plane (tests-gpu/stick-by-force.gpu.test.ts's). "Worse" below means
// further from the stated answer than the default by more than the stated tolerance.
//
// Parts, the answer each is judged against, and predictions, written 2026-12-06 before the first run (the commit
// that adds this file precedes it):
//   slopes   the box placed at rest on 10, 20, 25, 26, 26.45, 27, 28, 30, 35 and 45°, 600 steps. The answer: below
//            26.565° it does not move; above, it accelerates at g (sin θ − μ cos θ). Readouts: the move along the
//            slope over steps 1-600 and over 300-600 (mm); above the friction angle the acceleration over steps
//            60-120 against Coulomb's.
//            Predicted: 10-26°: both hold; the option's 300-600 move within 0.05 mm of the default's. 26.45° (inside
//            the option's 0.99-1 band, where it clears the bit and takes fresh anchors each step while the default,
//            at rest under 10 µm a step, keeps them): the default holds (under 0.05 mm over 300-600) and the option
//            creeps, 0.05-5 mm over 300-600: WORSE there, a band 0.23° wide. 27°: both slide; Coulomb's 0.083 m/s²
//            is small, so either may be 10% off it; within 2% of each other. 28-45°: both within 2% of Coulomb and
//            within 0.5% of each other.
//   push     the box rested 60 steps, then given a velocity along the slope (its contact history kept), until it
//            stops (speed along the slope ≤ 0, or 600 steps), then 300 more steps. The answer: it stops after
//            v² / (2 g (μ cos θ ± sin θ)) and then stays (every slope here is under the friction angle). Cases: flat
//            at 0.05, 0.2, 1 and 2 m/s; up 20° at 2 m/s; down 20° at 2 m/s; up 26° at 2 m/s. Readouts: the stop
//            distance against Coulomb's and against the default's; the largest move from the stop over the 300 steps
//            after it.
//            Predicted: the default overshoots Coulomb on a rested push (#368: +24.5% flat at 2 m/s; STE-3763); the
//            option is within 2% of the default's distance at 1 and 2 m/s in every case, and within 10% at 0.05 and
//            0.2 m/s (distances of 0.25 and 4 mm, a few steps long). After the stop: flat, both under 0.05 mm; up 20°
//            and up 26°, the default slides back over 50 mm and the option under 1 mm (BETTER); down 20°, both under
//            1 mm.
//   friction the reference's Dynamic Friction scene (11 boxes at 10 m/s, μ 5 → 0, g 10) and Static Friction scene (11
//            boxes on a 30° ramp, μ √0.25 → √0.5 against the ramp's 1, so tan 30° = 0.577 is passed between boxes 3
//            and 4). The answers: Dynamic, the stop distance v² / (2 μ g) (no stop for μ 0); Static, a box with μ
//            under 0.577 accelerates at g (sin 30° − μ cos 30°), one with μ over it stays where it landed. Readouts
//            per box, both rules.
//            Predicted: Dynamic: stop distances within 0.5% of each other (#370: within 0.004%); both within 5% of
//            Coulomb for μ ≤ 2. Static: #370 read "every box slides by step 600 in both"; so the boxes over 0.577
//            slide in both rules, and the option does not hold more of them than the default (it sets the bit only
//            when the force is inside the cone, and these are at it): the same boxes move over 10 mm in both; sliding
//            boxes' accelerations within 1% of each other.
//   rest     things built at rest, touching, 1,200 steps: the reference's Stack (10) and Stack Ratio as the scenes
//            build them (dropped 0.5 m apart, as shipped); a 3 × 3 × 3 pile of 1 m boxes at pitch 1.02; a running-
//            bond wall 12 bricks long and 10 high (1 × 0.5 × 0.5, μ 0.5, no gaps); a pyramid of 16 rows built
//            touching (the Pyramid without its fall: the rest pose of an ideal rigid pyramid). The answer: no
//            horizontal move at all (the vertical sink to the solver's 10 mm margin is common to both rules and not
//            judged). Readouts: largest and RMS horizontal move from built at 300, 600 and 1,200; bricks moving over
//            10 µm in the last step; the kinetic energy at 1,200; the largest difference between the rules.
//            Predicted: stack, stack ratio and pile: the rules within 0.01 mm of each other (#370: 0.0000 mm). Wall
//            and rest pyramid: both rules under 0.5 mm horizontal at 1,200 and within 0.1 mm of each other; the
//            option's RMS horizontal move not over the default's by more than 0.05 mm in any of the five.
//   scenes   every scene of the reference (src/avbd3d/ref/scenes.ts) to step 600, both rules: the largest pose
//            difference between them at 300 and 600, and per rule the kinetic energy at 600, the bodies moving over
//            10 µm in the last step and the largest move over 300-600.
//            Predicted: the scenes without box contacts in play (Empty, Rope, Heavy Rope, Spring, Spring Ratio) equal
//            bit for bit; Ground, Stack, Stack Ratio within 0.01 mm; Dynamic and Static Friction within 1 mm;
//            Pyramid 16 / 22 mm (#370); Soft Body, Bridge and Breakable differ by millimetres or more (piles of
//            jointed boxes landing: a guess, no earlier figure), with no rule ending with more than twice the
//            other's movers.
//
// First run (2026-12-06, slopes, push, friction): outcomes in docs/FINDINGS.md 2026-12-06. A READOUT ERROR in
// `friction`'s Static part: its "down the ramp" vector was (−cos 30°, 0, −sin 30°), not the scene's downhill
// (cos 30°, 0, −sin 30°), so its Static accelerations and moves were a mix of −½ the downhill move and the normal's.
// Corrected below before the one rerun of `friction`; the prediction stands as written. The Dynamic part was right.

import { Rigid } from '../src/avbd3d/ref/body.ts';
import { rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

type V = number[];
const G = 9.81, MU = 0.5, SIDE = 0.3;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const mm = (x: number, d = 3) => f(x * 1000, d);
const pct = (x: number, d = 2) => `${x >= 0 ? '+' : ''}${f(100 * x, d)}%`;
const rms = (xs: number[]) => Math.sqrt(xs.reduce((t, x) => t + x * x, 0) / Math.max(1, xs.length));
const label = (on: boolean) => (on ? 'stickByForce' : 'default');
const rad = (deg: number) => (deg * Math.PI) / 180;
const poses = (s: Solver) => s.bodies.map((b) => [...b.positionLin]);
function kinetic(s: Solver): number {
  let e = 0;
  for (const b of s.bodies) {
    if (!(b.mass > 0)) continue;
    const q = b.positionAng, w = rotate(vec3(), [-q[0], -q[1], -q[2], q[3]], b.velocityAng);
    e += 0.5 * b.mass * dot(b.velocityLin, b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]);
  }
  return e;
}

/** A fixed plane turned by `deg` about y (up the slope is (cos, 0, sin)) and the box on it (tests-gpu/stick-by-force.gpu.test.ts pushScene). */
function slope(deg: number, on: boolean) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  s.stickByForce = on;
  const th = rad(deg), q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const up = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [60, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  return { s, box, up };
}

if (want('slopes')) {
  for (const deg of [10, 20, 25, 26, 26.45, 27, 28, 30, 35, 45]) {
    const th = rad(deg), coulomb = G * (Math.sin(th) - MU * Math.cos(th));
    const out = [false, true].map((on) => {
      const { s, box, up } = slope(deg, on);
      const p0 = [...box.positionLin];
      let p300: V = [], v60 = 0, v120 = 0;
      for (let k = 1; k <= 600; k++) {
        s.step();
        if (k === 60) v60 = -dot(box.velocityLin, up);
        if (k === 120) v120 = -dot(box.velocityLin, up);
        if (k === 300) p300 = [...box.positionLin];
      }
      return { all: -dot(sub(box.positionLin, p0), up), late: -dot(sub(box.positionLin, p300), up), a: v120 - v60 };
    });
    const slides = coulomb > 0;
    console.log(`slopes ${deg}°: down the slope over 1-600 / 300-600 mm: default ${mm(out[0].all)} / ${mm(out[0].late)}, stickByForce ${mm(out[1].all)} / ${mm(out[1].late)}` + (slides ? `; acceleration 60-120: default ${f(out[0].a, 4)} m/s² (Coulomb ${f(coulomb, 4)}, ${pct(out[0].a / coulomb - 1)}), stickByForce ${f(out[1].a, 4)} (${pct(out[1].a / coulomb - 1)}; from the default ${pct(out[1].a / out[0].a - 1, 3)})` : ' (the answer: 0)'));
  }
}

if (want('push')) {
  const cases: [string, number, number][] = [['flat', 0, 0.05], ['flat', 0, 0.2], ['flat', 0, 1], ['flat', 0, 2], ['up 20°', 20, 2], ['down 20°', 20, -2], ['up 26°', 26, 2]];
  for (const [name, deg, v] of cases) {
    const th = rad(deg), coulomb = (v * v) / (2 * G * (MU * Math.cos(th) + Math.sign(v) * Math.sin(th)));
    const out = [false, true].map((on) => {
      const { s, box, up } = slope(deg, on);
      for (let k = 0; k < 60; k++) s.step();
      const p0 = [...box.positionLin], sign = Math.sign(v);
      box.velocityLin.set(up.map((x) => v * x));
      let stop = 0;
      for (let k = 1; k <= 600 && !stop; k++) {
        s.step();
        if (sign * dot(box.velocityLin, up) <= 0) stop = k;
      }
      const d = sign * dot(sub(box.positionLin, p0), up), ps = [...box.positionLin];
      let after = 0, signed = 0;
      for (let k = 1; k <= 300; k++) {
        s.step();
        const m = sign * dot(sub(box.positionLin, ps), up);
        if (Math.abs(m) > Math.abs(after)) after = m;
        signed = m;
      }
      return { stop, d, after, signed };
    });
    console.log(`push ${name} at ${Math.abs(v)} m/s (rested 60 steps): Coulomb ${mm(coulomb)} mm; default stops at step ${out[0].stop || 'never'}, ${mm(out[0].d)} mm (${pct(out[0].d / coulomb - 1)}), then largest move ${mm(out[0].after)} mm (at +300 ${mm(out[0].signed)}; + is onward); stickByForce step ${out[1].stop || 'never'}, ${mm(out[1].d)} mm (${pct(out[1].d / coulomb - 1)}; from the default ${pct(out[1].d / out[0].d - 1)}), then ${mm(out[1].after)} mm (at +300 ${mm(out[1].signed)})`);
  }
}

if (want('friction')) {
  const build = (name: string, on: boolean) => { const s = new Solver(); scenes.find((x) => x.name === name)!.build(s); s.stickByForce = on; return s; };
  {
    const runs = [false, true].map((on) => {
      const s = build('Dynamic Friction', on), p0 = poses(s);
      for (let k = 0; k < 900; k++) s.step();
      return s.bodies.map((b, i) => ({ d: b.positionLin[0] - p0[i][0], v: b.velocityLin[0], mu: Math.sqrt(b.friction * 0.5) }));
    });
    for (let i = 1; i < runs[0].length; i++) {
      const mu = runs[0][i].mu, coulomb = mu > 0 ? 100 / (2 * mu * 10) : Infinity;
      console.log(`friction, Dynamic box ${i} (μ ${f(mu, 3)}), 900 steps: Coulomb ${Number.isFinite(coulomb) ? mm(coulomb, 1) : 'no stop'} mm; default ${mm(runs[0][i].d, 1)} mm (${Number.isFinite(coulomb) ? pct(runs[0][i].d / coulomb - 1) : '-'}, v ${f(runs[0][i].v, 4)}), stickByForce ${mm(runs[1][i].d, 1)} mm (from the default ${pct(runs[1][i].d / runs[0][i].d - 1, 4)}, v ${f(runs[1][i].v, 4)})`);
    }
  }
  {
    // Down the ramp: the scene turns the ramp +30° about y, so its downhill tangent is (cos 30°, 0, −sin 30°)
    const th = rad(30), down = [Math.cos(th), 0, -Math.sin(th)];
    const runs = [false, true].map((on) => {
      const s = build('Static Friction', on);
      const at: V[][] = [];
      const vel: number[][] = [];
      for (let k = 1; k <= 600; k++) {
        s.step();
        if (k === 60 || k === 120 || k === 600) { at.push(poses(s)); vel.push(s.bodies.map((b) => dot(b.velocityLin, down))); }
      }
      return { s, at, vel };
    });
    for (let i = 2; i < runs[0].s.bodies.length; i++) {
      const mu = Math.sqrt(runs[0].s.bodies[i].friction * runs[0].s.bodies[1].friction), coulomb = 10 * (Math.sin(th) - mu * Math.cos(th));
      const r = runs.map((x) => ({ a: x.vel[1][i] - x.vel[0][i], d: dot(sub(x.at[2][i], x.at[0][i]), down) }));
      console.log(`friction, Static box ${i - 1} (μ ${f(mu, 3)}; ${coulomb > 0 ? `Coulomb ${f(coulomb, 4)} m/s²` : 'the answer: stays'}): acceleration 60-120 default ${f(r[0].a, 4)}${coulomb > 0 ? ` (${pct(r[0].a / coulomb - 1)})` : ''}, stickByForce ${f(r[1].a, 4)}${coulomb > 0 ? ` (${pct(r[1].a / coulomb - 1)})` : ''}; down the ramp over 60-600: default ${mm(r[0].d, 2)} mm, stickByForce ${mm(r[1].d, 2)} mm`);
    }
  }
}

// ---- things at rest -----------------------------------------------------------------------------------------------------

function ground(s: Solver): void {
  new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, -0.5]);
}
const restScenes: [string, (s: Solver) => void][] = [
  ['Stack (the scene, dropped)', (s) => scenes.find((x) => x.name === 'Stack')!.build(s)],
  ['Stack Ratio (the scene)', (s) => scenes.find((x) => x.name === 'Stack Ratio')!.build(s)],
  ['pile 3 × 3 × 3', (s) => { ground(s); for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) new Rigid(s, [1, 1, 1], 1, 0.5, [x * 1.02, y * 1.02, 0.5 + z]); }],
  ['wall 12 × 10, running bond', (s) => { ground(s); for (let r = 0; r < 10; r++) for (let x = 0; x < 12; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x + (r % 2) * 0.5 - 6, 0, 0.25 + r * 0.5]); }],
  ['pyramid built at rest, 16 rows', (s) => { ground(s); for (let y = 0; y < 16; y++) for (let x = 0; x < 16 - y; x++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [x * 1.01 + y * 0.5 - 8, 0, y * 0.5 + 0.25]); }],
];

if (want('rest')) {
  for (const [name, build] of restScenes) {
    const runs = [false, true].map((on) => {
      const s = new Solver();
      s.clear();
      build(s);
      s.stickByForce = on;
      const built = poses(s);
      const lines: string[] = [], at: V[][] = [];
      let prev: V[] = built;
      for (let k = 1; k <= 1200; k++) {
        if (k === 1200) prev = poses(s);
        s.step();
        if (k === 300 || k === 600 || k === 1200) {
          const p = poses(s), h = p.map((x, i) => Math.hypot(x[0] - built[i][0], x[1] - built[i][1])).filter((_, i) => s.bodies[i].mass > 0);
          at.push(p);
          lines.push(`${k}: ${mm(Math.max(...h))} / ${mm(rms(h))}`);
        }
      }
      const last = poses(s).map((x, i) => len3(sub(x, prev[i])));
      return { at, text: `horizontal from built, largest / RMS mm at ${lines.join('; ')}; over 10 µm in the last step ${last.filter((x) => x > 1e-5).length}; KE ${kinetic(s).toExponential(2)} J`, rmsEnd: 0 };
    });
    const apart = runs[0].at.map((p, k) => Math.max(...p.map((x, i) => len3(sub(x, runs[1].at[k][i])))));
    console.log(`rest, ${name}:\n  default: ${runs[0].text}\n  stickByForce: ${runs[1].text}\n  the rules apart at 300 / 600 / 1,200: ${apart.map((x) => mm(x, 4)).join(' / ')} mm`);
  }
}

if (want('scenes')) {
  for (const scene of scenes) {
    const runs = [false, true].map((on) => {
      const s = new Solver();
      scene.build(s);
      s.stickByForce = on;
      let p300: V[] = [], prev: V[] = [];
      for (let k = 1; k <= 600; k++) {
        if (k === 600) prev = poses(s);
        s.step();
        if (k === 300) p300 = poses(s);
      }
      const p600 = poses(s);
      return { p300, p600, ke: kinetic(s), movers: p600.filter((x, i) => len3(sub(x, prev[i])) > 1e-5).length, drift: Math.max(0, ...p600.map((x, i) => len3(sub(x, p300[i])))), bodies: s.bodies.length };
    });
    const apart = (a: V[], b: V[]) => (a.length === b.length ? Math.max(0, ...a.map((x, i) => len3(sub(x, b[i])))) : NaN);
    const bit = JSON.stringify(runs[0].p600) === JSON.stringify(runs[1].p600);
    console.log(`scenes, ${scene.name} (${runs[0].bodies} bodies): the rules apart at 300 / 600: ${bit ? 'equal bit for bit' : `${mm(apart(runs[0].p300, runs[1].p300), 4)} / ${mm(apart(runs[0].p600, runs[1].p600), 4)} mm`}; ` + runs.map((r, k) => `${label(k === 1)}: KE ${r.ke.toExponential(2)} J, over 10 µm in the last step ${r.movers}, largest move 300-600 ${mm(r.drift, 2)} mm`).join('; '));
  }
}

process.exit(0);
