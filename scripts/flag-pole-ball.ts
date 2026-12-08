// STE-3771 follow-up: why the ball thrown at the flag reaches the pole at dt 1/240 (docs/FINDINGS.md 2026-12-08 "The
// flag pole's growing swing", "No page change"). In a scratch copy of tests-gpu/flag-pole.gpu.test.ts with only its step
// count changed, the ball aimed at the flag ended 0.0187 m inside a pole segment's reach (box gap at its centre less its
// radius), where the test needs it over 0.01 m clear. At dt 1/120 it stays clear. Measurement only: the page, its test
// and every bound stay as they are. Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX
// 1080. No timings. Nothing is rendered.
//
//   node --experimental-transform-types --no-warnings scripts/flag-pole-ball.ts [trace | swap]
//
// Every arm runs the test's `run(device, 'flag')` loop: the scene's World (WORLD, 'serial', 10 iterations) at the arm's
// dt, 120 frames of world.update(1/60) to settle, then a ball thrown from 3 m in front (+z) of its aim point, which by
// default is the flag's centroid read just before (as the test does), then 180 frames more, reading back every frame
// after the throw. The scene is the scene module's buildFlagPole unless an arm needs a change; then this file's copy,
// line for line with that change.
// Measures:
//   centroid    the flag's centroid at the throw (x out from the pole's axis, y up, z out of the flag's plane)
//   path        the ball's free flight to its aim point (throwBall's ballistic arc, sampled at 1 mm) against the pole
//               segments where they are at the throw: the least box gap less the ball's radius. Under 0: the arc
//               itself passes within reach of the pole, with nothing moved.
//   flag        the first frame the ball is within reach of a particle (centre distance less both radii under 0)
//   pole        the least box gap less the ball's radius after the throw (the test's nearPole), its frame and segment
//               (0 the base), the ball's speed then, and how far that segment had moved since the throw.
//   verdict     the test's bound: pole over 0.01 m clear.
// Arms:
//   a120          dt 1/120 (the page)
//   a240          dt 1/240
//   a240-aim120   dt 1/240, aimed at a120's centroid
//   a120-aim240   dt 1/120, aimed at a240's centroid
//   noflag240     dt 1/240 and no flag, aimed at a240's centroid
//   noflag120     dt 1/120 and no flag, aimed at a240's centroid
//   polefixed240  dt 1/240, every pole segment fixed (no joints or springs), aimed at a240's centroid
//   ccd240        dt 1/240 with ccd: true (CCD covers a dynamic body against fixed ones; the pole's segments above the
//                 base are dynamic, and WORLD has no ccd), aimed at the centroid as a240
//
// Known before: CCD is off in WORLD. The ball (0.15 m, 9 m/s) moves 7.5 cm a step at 1/120 and 3.75 cm at 1/240. A ball
// resting on a segment sits about the 1 cm contact margin inside, so "touches the pole" is any reading under 0.
//
// Predictions (2026-12-08, before the first run):
//   B1 a240's centroid is nearer the pole's axis than a120's, by over 5 cm in x: the flag hangs differently at 2 s.
//   B2 It is the aim: a240-aim120 stays over 0.01 m clear of the pole, and a120-aim240 touches it.
//   B3 noflag240 and noflag120 touch the pole: aimed at a240's centroid, the arc alone passes within reach (path under
//      0 in a240, noflag240 and noflag120).
//   B4 Not the pole moving: polefixed240 touches the pole too.
//   B5 Not CCD: ccd240 reads as a240 within 1 mm.
//   So: the test aims at wherever the flag hangs, and at dt 1/240 it hangs close enough to the pole that a ball aimed at
//   its centroid passes within reach of the pole; not a contact or step-size defect.
//
// Outcomes (2026-12-08, first run; each arm once: 'serial' repeats):
//   arm           centroid (x, y, z)        path      flag   pole (frame, segment, ball speed, segment moved)
//   a120          (-0.010, 2.515, -0.001)   -0.184    137     0.0214 (141, 3, 1.56 m/s, 0.012 m)   clear
//   a240          (-0.147, 2.574,  0.092)   -0.068    138    -0.0254 (141, 4, 1.76 m/s, 0.015 m)   touches
//   a240-aim120                             -0.178    138     0.0061 (139, 3, 4.91 m/s, 0.002 m)   within 1 cm
//   a120-aim240                             -0.064    138     0.0141 (144, 3, 1.12 m/s, 0.008 m)   clear
//   noflag240                               -0.044    -      -0.0283 (140, 4, 7.02 m/s, 0.006 m)   touches
//   noflag120                               -0.044    -      -0.0437 (140, 4, 9.15 m/s, 0.000 m)   touches
//   polefixed240  (1.065, 3.082, 0.000)     -0.043    never  -0.0265 (140, 4, 6.51 m/s, 0)         touches
//   ccd240        as a240, every figure
//   B1 MISSED: a120's centroid is the nearer, on the pole's axis (x -0.010); a240's is 0.137 m further, on the same
//      side, and 0.092 m nearer the thrower. Both aim points are inside the pole's reach (|x| under 0.04 + 0.15 m).
//   B2 MISSED: the aim is not all of it. a240-aim120 ends 6.1 mm from the pole (misses the bound, does not touch);
//      a120-aim240 stays 14.1 mm clear. For either aim point the 1/240 run ends nearer the pole.
//   B3 held: with no flag the ball touches the pole at both dts; the free arc to either aim point passes 4-18 cm into
//      the pole's reach. The test's aim point is behind the flag, on the pole, at both dts: the flag is what keeps
//      the ball off at 1/120.
//   B4 held, but says less than meant: with the pole fixed the flag stands out stiffly (centroid x 1.065) and the ball
//      never meets it, so it is noflag240 again.
//   B5 held: ccd240 is a240 in every printed figure.
//
// Part `trace` (added 2026-12-08 after the first run, before its own): a120 and a240 as above, every frame from the
// throw to 30 frames after it: the ball's speed, its least gap to a pole segment, how many particles are within reach
// of it (centre distance less both radii under 0), and how far along the throw (−z) it has gone past the pole's front
// face (z = 0.04).
// Predictions (2026-12-08, before its first run):
//   T1 a240's ball keeps more speed through the flag: at the frame each first comes within 5 cm of the pole, a240's is
//      faster than a120's by over 0.5 m/s.
//   T2 a240's ball has fewer particles within reach in the frame before its least gap than a120's (less cloth
//      between it and the pole).
// Outcomes of `trace` (2026-12-08, first run):
//   T1 held: within 5 cm of the pole first at frame 140 in both; a240's ball at 4.50 m/s, a120's at 2.48. In its first
//      frame in the cloth a120's ball goes from 9.07 to 6.61 m/s (6 then 39 particles in reach), a240's from 9.07 to
//      8.93 (18 in reach), then 7.02, 4.50, 1.76.
//   T2 MISSED: a240 has more in reach in the frame before its least gap (34 against 28).
//   Also read: a240's ball passes beside the pole, not in front of it (its centre at x -0.147, z down to 0.056 by frame
//   151): it grazes the top segment's side, deepest -0.0254 m at frame 141, clear again by frame 145.
//
// Part `swap` (added 2026-12-08 after `trace`, before its own run): which of the flag's settled shape and the step
// size during the catch decides it. World.dt is changed just before the throw (the solver's state carries over).
//   s120to240   settle at dt 1/120, throw and catch at 1/240, aimed at its own centroid (a120's)
//   s240to120   settle at dt 1/240, throw and catch at 1/120, aimed at its own centroid (a240's)
// Predictions (2026-12-08, before its first run):
//   S1 The shape decides: s120to240 stays over 0.01 m clear of the pole; s240to120 touches it.
// Outcome of `swap` (2026-12-08, first run): S1 held. s120to240 stays 0.0178 m clear (frame 140, 1.90 m/s); s240to120
//   touches, -0.0008 m (frame 142, segment 4, 1.07 m/s). The catch's step size moves the closest point by 3.6 mm on the
//   1/120 shape (0.0214 at 1/120, 0.0178 at 1/240) and by 24.6 mm on the 1/240 shape (-0.0254 at 1/240, -0.0008 at
//   1/120), but does not decide whether the ball touches.
// Outcomes: docs/FINDINGS.md 2026-12-08 "Why the ball thrown at the flag reaches the pole at dt 1/240". Predictions stay
// as written.

import { at, BALL, buildFlagPole, CLOTH, FLAG, POLE, SEGMENTS, TOP_SEGMENT, WORLD } from '../examples/flag-pole-scene.ts';
import { type Body, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const SETTLE = 120, AFTER = 180;

/** tests-gpu/flag-pole.gpu.test.ts' rotate and boxGap. */
function rotate(q: readonly number[], v: readonly number[]): Vec3 {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const conj = (q: readonly number[]) => [-q[0], -q[1], -q[2], q[3]];
function boxGapAt(position: readonly number[], rotation: readonly number[], size: readonly number[], q: readonly number[]): number {
  const local = rotate(conj(rotation), [q[0] - position[0], q[1] - position[1], q[2] - position[2]]);
  return Math.max(...[0, 1, 2].map((a) => Math.abs(local[a]) - size[a] / 2));
}
function centroid(p: ArrayLike<number>): Vec3 {
  const c: Vec3 = [0, 0, 0];
  for (let k = 0; k < p.length; k++) c[k % 3] += p[k] / (p.length / 3);
  return c;
}

interface Scene { pole: Body[]; flag: { positions: Float32Array } | null; frame(time: number): void; throwBall(from: Vec3, to: Vec3): Body | null }

/** examples/flag-pole-scene.ts buildFlagPole, line for line, with the arm's change (no flag, or a fixed pole); no sway. */
function buildChanged(world: World, change: { noFlag?: boolean; poleFixed?: boolean }): Scene {
  const { nx, ny, spacing, mass, radius } = FLAG;
  const { width, length, density, lever, reach, stiffness } = POLE;
  world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  const pole: Body[] = [];
  let y = 0;
  for (const [s, h] of SEGMENTS.entries()) {
    const segment = world.addBox({ size: [width, h, width], position: [0, y + h / 2, 0], density, fixed: s === 0 || !!change.poleFixed })!;
    const below = pole[pole.length - 1];
    if (below && !change.poleFixed) {
      const hb = SEGMENTS[s - 1];
      world.addJoint(below, segment, { type: 'ball', anchorA: [0, hb / 2, 0], anchorB: [0, -h / 2, 0] });
      for (let q = 0; q < 4; q++) {
        const a = (q * Math.PI) / 2;
        for (const turn of [0, Math.PI / 4]) {
          const anchorA: Vec3 = [lever * Math.cos(a), hb / 2 - reach, lever * Math.sin(a)];
          const anchorB: Vec3 = [lever * Math.cos(a + turn), -h / 2 + reach, lever * Math.sin(a + turn)];
          world.addSpring(below, segment, { anchorA, anchorB, stiffness });
        }
      }
    }
    pole.push(segment);
    y += h;
  }
  const top = pole[pole.length - 1];
  let flag: Scene['flag'] = null;
  if (!change.noFlag) {
    const x0 = width / 2 + spacing;
    const y0 = y - 0.05;
    const positions: number[] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) positions.push(x0 + i * spacing, y0 - j * spacing, 0);
    const set = world.addParticles({ positions, mass, radius, friction: 0.4 })!;
    const pairs = (di: number, dj: number) => {
      const out: [number, number][] = [];
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const [k, l] = [i + di, j + dj];
        if (k >= 0 && k < nx && l < ny) out.push([at(i, j), at(k, l)]);
      }
      return out;
    };
    world.addDistanceConstraints(set, [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], { stiffness: CLOTH.stiffness });
    world.addDistanceConstraints(set, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: CLOTH.bend });
    for (const index of [at(0, 0), at(0, ny - 1)]) {
      const local: Vec3 = [x0, y0 - (index / nx) * spacing - (y - TOP_SEGMENT / 2), 0];
      world.attach(set, index, top, { local });
    }
    flag = set;
  }
  const target = world.addTarget({ position: [0, length / 2, 0] })!;
  target.drive(pole[0]);
  const g = world.gravity;
  return {
    pole, flag,
    frame: () => target.set({ position: [0, length / 2, 0] }),
    throwBall(from, to) {
      const d: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
      const t = Math.max(Math.hypot(...d) / BALL.speed, 1e-3);
      const velocity: Vec3 = [0, 1, 2].map((a) => d[a] / t - (g[a] * t) / 2) as Vec3;
      return world.addSphere({ radius: BALL.radius, density: BALL.density, position: from, velocity, friction: 0.4 });
    },
  };
}

interface Arm { dt: number; throwDt?: number; aim?: 'a120' | 'a240'; change?: { noFlag?: boolean; poleFixed?: boolean }; world?: Partial<WorldOptions> }
const TRACE = process.argv[2] === 'trace', SWAP = process.argv[2] === 'swap';
const ALL_ARMS: [string, Arm][] = [
  ['a120', { dt: 1 / 120 }],
  ['a240', { dt: 1 / 240 }],
  ['a240-aim120', { dt: 1 / 240, aim: 'a120' }],
  ['a120-aim240', { dt: 1 / 120, aim: 'a240' }],
  ['noflag240', { dt: 1 / 240, aim: 'a240', change: { noFlag: true } }],
  ['noflag120', { dt: 1 / 120, aim: 'a240', change: { noFlag: true } }],
  ['polefixed240', { dt: 1 / 240, aim: 'a240', change: { poleFixed: true } }],
  ['ccd240', { dt: 1 / 240, world: { ccd: true } }],
];
const SWAP_ARMS: [string, Arm][] = [['s120to240', { dt: 1 / 120, throwDt: 1 / 240 }], ['s240to120', { dt: 1 / 240, throwDt: 1 / 120 }]];
const ARMS = TRACE ? ALL_ARMS.slice(0, 2) : SWAP ? SWAP_ARMS : ALL_ARMS;
const centroids: Record<string, Vec3> = {};
const f = (v: number, d = 4) => v.toFixed(d);

for (const [name, arm] of ARMS) {
  const world = await World.create({ device: gpu, ...WORLD, dt: arm.dt, ...arm.world } as WorldOptions);
  const scene: Scene = arm.change ? buildChanged(world, arm.change) : buildFlagPole(world);
  let ball: Body | null = null, from: Vec3 = [0, 0, 0], to: Vec3 = [0, 0, 0];
  let path = Infinity, flagFrame = -1, near = Infinity, nearFrame = -1, nearSeg = -1, nearSpeed = 0, nearMoved = 0;
  let thrownAt: Vec3[] = [];
  for (let frame = 1; frame <= SETTLE + AFTER; frame++) {
    if (frame === SETTLE + 1) {
      await world.read();
      const c = scene.flag ? centroid(scene.flag.positions) : null;
      if (c) centroids[name] = c;
      to = arm.aim ? centroids[arm.aim] : c!;
      if (arm.throwDt) world.dt = arm.throwDt;
      from = [to[0], to[1], to[2] + 3];
      ball = scene.throwBall(from, to);
      if (!ball) throw new Error('no ball');
      thrownAt = scene.pole.map((s) => [...s.position] as Vec3);
      // The free arc to the aim point against the segments where they are now
      const g = world.gravity, d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
      const t = Math.max(Math.hypot(...d) / BALL.speed, 1e-3);
      const v0 = [0, 1, 2].map((a) => d[a] / t - (g[a] * t) / 2);
      const n = Math.ceil(Math.hypot(...d) / 0.001);
      for (let k = 0; k <= n; k++) {
        const s = (t * k) / n;
        const q = [0, 1, 2].map((a) => from[a] + v0[a] * s + 0.5 * g[a] * s * s);
        scene.pole.forEach((seg, i) => (path = Math.min(path, boxGapAt(seg.position, seg.rotation, [POLE.width, SEGMENTS[i], POLE.width], q) - BALL.radius)));
      }
    }
    scene.frame(frame / 60);
    world.update(1 / 60);
    if (!ball) continue;
    await world.read();
    if (scene.flag && flagFrame < 0) {
      const p = scene.flag.positions;
      for (let i = 0; i < FLAG.nx * FLAG.ny; i++) {
        if (Math.hypot(p[3 * i] - ball.position[0], p[3 * i + 1] - ball.position[1], p[3 * i + 2] - ball.position[2]) - BALL.radius - FLAG.radius < 0) { flagFrame = frame; break; }
      }
    }
    if (TRACE && frame <= SETTLE + 31) {
      let inReach = 0, least = Infinity;
      if (scene.flag) {
        const p = scene.flag.positions;
        for (let i = 0; i < FLAG.nx * FLAG.ny; i++) if (Math.hypot(p[3 * i] - ball.position[0], p[3 * i + 1] - ball.position[1], p[3 * i + 2] - ball.position[2]) - BALL.radius - FLAG.radius < 0) inReach++;
      }
      scene.pole.forEach((seg, i) => (least = Math.min(least, boxGapAt(seg.position, seg.rotation, [POLE.width, SEGMENTS[i], POLE.width], ball!.position) - BALL.radius)));
      console.log(`  ${name} frame ${frame}: speed ${f(Math.hypot(...ball.velocity), 2)} m/s, gap to the pole ${f(least)} m, particles in reach ${inReach}, ball centre z ${f(ball.position[2])} m (front face 0.04 + radius 0.15 = 0.19)`);
    }
    scene.pole.forEach((seg, i) => {
      const gap = boxGapAt(seg.position, seg.rotation, [POLE.width, SEGMENTS[i], POLE.width], ball!.position) - BALL.radius;
      if (gap < near) {
        near = gap; nearFrame = frame; nearSeg = i; nearSpeed = Math.hypot(...ball!.velocity);
        nearMoved = Math.hypot(...[0, 1, 2].map((a) => seg.position[a] - thrownAt[i][a]));
      }
    });
  }
  const c = centroids[name];
  console.log(`${name}: ${c ? `centroid (${c.map((v) => f(v)).join(', ')}); ` : ''}aim (${to.map((v) => f(v)).join(', ')}); path ${f(path)} m; flag at frame ${flagFrame < 0 ? 'never' : flagFrame}; pole ${f(near)} m at frame ${nearFrame}, segment ${nearSeg}, ball ${f(nearSpeed, 2)} m/s, segment moved ${f(nearMoved)} m since the throw: ${near > 0.01 ? 'clear (bound holds)' : near < 0 ? 'TOUCHES' : 'within 1 cm (bound misses)'}`);
  world.destroy();
}
process.exit(0);
