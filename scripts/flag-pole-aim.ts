// STE-3771, the flag-pole scene test's ball at the flag (Steven's approval, 2026-12-08, of changing the test): aim the
// ball at the flag's free half instead of its centroid, so that "the flag moves the pole" is tested without the flag
// having to stop the ball first (docs/FINDINGS.md 2026-12-08 "Why the ball thrown at the flag reaches the pole at dt
// 1/240": the centroid lies on the pole at both step sizes). Headless Dawn on the M4 Max only; nothing here says
// anything about an M1 or a GTX 1080. No timings. Nothing is rendered.
//
//   node --experimental-transform-types --no-warnings scripts/flag-pole-aim.ts [where] [test]
//
// Parts, each with its predictions committed before its first run:
//   where  the scene's World (WORLD, 'serial') at dt 1/120 and 1/240, 120 frames of world.update(1/60), then the flag
//          read as the test reads it before the throw: the whole flag's centroid; the free half's (columns 20-39 of
//          40, the half away from the hoist) centroid and its x range; and for each as an aim point the ball's free
//          arc (throwBall's, from 3 m in front) against the pole segments where they are: the least box gap less the
//          ball's radius (under 0: the arc itself passes within the pole's reach).
//          Predicted (2026-12-08, before its run): W1 (60%) at both step sizes the free half's centroid is more than
//          0.19 m (the pole's half width plus the ball's radius) from the pole's axis in x, and the arc to it clears
//          the pole by over 0.05 m. W2 (55%) the free half's centroid is lower than the whole flag's by over 0.2 m.
//          Ran before these predictions were committed (2026-12-08): the commit was chained behind a typecheck that
//          failed, and the run in the same command went ahead. The predictions above are as written before the run.
//          Outcome (2026-12-08, one run each; 'serial' repeats). Whole flag: 1/120 (-0.0104, 2.5154, -0.0007), arc
//          -0.1842 m; 1/240 (-0.1466, 2.5740, 0.0923), arc -0.0682 (as scripts/flag-pole-ball.ts). Free half: 1/120
//          (-0.0108, 2.1335, -0.0871), x -0.3853 to 0.2267, arc -0.1889 m; 1/240 (-0.1919, 2.2176, 0.1025), x
//          -0.6665 to 0.1397, arc -0.0169 m. W1 MISSED (2026-12-08): at 1/120 the free half hangs round the pole,
//          its centroid on the axis (x -0.011), and the arc to it passes 0.19 m into the pole's reach; at 1/240 it is
//          0.19 m out and the arc still 17 mm in. W2 held: 0.38 m and 0.36 m lower. The free half's centroid is no
//          better an aim than the whole flag's; its particles reach 0.39 m (1/120) and 0.67 m (1/240) from the axis.
//   test   a copy of tests-gpu/flag-pole.gpu.test.ts' first test (the runs still, ball at the flag, at the pole, wide,
//          and every bound in it, line for line) at dt 1/120 and 1/240, with the step count bound at (1/60)/dt steps a
//          frame, and two aims for the ball at the flag: `old` (the whole flag's centroid, the test today) and `free`
//          (the free half's particle farthest from the pole's axis across the throw: the largest |x| among columns
//          20-39, read just before the throw). Each bound printed held or MISSED; nothing asserted.
//          Predicted (2026-12-08, before its run): A1 (60%) with `free` every bound holds at both step sizes; the ball
//          at the flag reaches it, ends over 0.05 m clear of the pole, and moves the pole's top over 1e-2 m. A2 (90%)
//          `old` repeats scripts/flag-pole-ball.ts: the least pole gap 0.0214 m at 1/120 (holds) and -0.0254 m at
//          1/240 (misses), every other bound holding at both.
//          Outcome (2026-12-08, load 12-18, one run each).
//            dt 1/120: still, the ball at the pole and the wide ball hold every bound (600 steps); `old` aimed at
//            (-0.014, 2.515, 0.005): reaches the flag, pole 0.0206 m clear, pole top moved 0.214 m, held; `free`
//            aimed at (-0.403, 2.207, 0.135): reaches the flag (-0.0292), pole 0.1898 m clear, top moved 0.153 m,
//            held; the ball goes on past the flag (9.12 m/s at the throw, 10.20 m/s at the end, off the ground).
//            dt 1/240 (1,200 steps = 4 × 300): still, the ball at the pole and the wide ball hold every bound; `old`
//            aimed at (-0.156, 2.574, 0.109): pole -0.0187 m, MISSES "never touches the pole" (every other bound
//            held); `free` aimed at (-0.675, 2.070, 0.215): reaches the flag (-0.0198), pole 0.4637 m clear, top
//            moved 0.159 m, held.
//          A1 held. A2 MISSED (2026-12-08) in its figures: `old` reads 0.0206 and -0.0187 m, not
//          scripts/flag-pole-ball.ts' 0.0214 and -0.0254 (its outcome, holds at 1/120 and misses at 1/240, held;
//          -0.0187 is the figure of the scratch copy in FINDINGS' "growing swing" entry). The two loops differ: the
//          test's reads back every 10th frame while settling and the ball script's does not, and the aims read
//          differ by up to 17 mm (z at 1/240). Why a readback changes the run is not looked into.

import { at, BALL, buildFlagPole, FLAG, POLE, SEGMENTS, WORLD } from '../examples/flag-pole-scene.ts';
import { type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const parts = process.argv.slice(2);
const SETTLE = 120, AFTER = 180, FRAMES = SETTLE + AFTER;
const f = (v: number, d = 4) => v.toFixed(d);

/** tests-gpu/flag-pole.gpu.test.ts' rotate and boxGap (here on a pose). */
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
/** Mean of the flag's particles in columns [from, to). */
function columnsCentroid(p: ArrayLike<number>, from: number, to: number): Vec3 {
  const c: Vec3 = [0, 0, 0];
  let n = 0;
  for (let j = 0; j < FLAG.ny; j++) for (let i = from; i < to; i++) {
    const k = at(i, j);
    for (let a = 0; a < 3; a++) c[a] += p[3 * k + a];
    n++;
  }
  return c.map((v) => v / n) as Vec3;
}
/** The least gap (box gap less the ball's radius) of throwBall's free arc from 3 m in front of `to`, against the segments as they are. */
function arcGap(world: World, pole: { position: readonly number[]; rotation: readonly number[] }[], to: Vec3): number {
  const from: Vec3 = [to[0], to[1], to[2] + 3];
  const g = world.gravity, d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
  const t = Math.max(Math.hypot(...d) / BALL.speed, 1e-3);
  const v0 = [0, 1, 2].map((a) => d[a] / t - (g[a] * t) / 2);
  const n = Math.ceil(Math.hypot(...d) / 0.001);
  let least = Infinity;
  for (let k = 0; k <= n; k++) {
    const s = (t * k) / n;
    const q = [0, 1, 2].map((a) => from[a] + v0[a] * s + 0.5 * g[a] * s * s);
    pole.forEach((seg, i) => (least = Math.min(least, boxGapAt(seg.position, seg.rotation, [POLE.width, SEGMENTS[i], POLE.width], q) - BALL.radius)));
  }
  return least;
}

if (parts.includes('where')) {
  console.log('\n### where: the flag at the throw');
  for (const dt of [1 / 120, 1 / 240]) {
    const world = await World.create({ device: gpu, ...WORLD, dt } as WorldOptions);
    const scene = buildFlagPole(world);
    for (let frame = 1; frame <= SETTLE; frame++) {
      scene.frame(frame / 60);
      world.update(1 / 60);
    }
    await world.read();
    const p = scene.flag.positions;
    const whole = columnsCentroid(p, 0, FLAG.nx), free = columnsCentroid(p, FLAG.nx / 2, FLAG.nx);
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < FLAG.ny; j++) for (let i = FLAG.nx / 2; i < FLAG.nx; i++) { const x = p[3 * at(i, j)]; lo = Math.min(lo, x); hi = Math.max(hi, x); }
    const quarters = [0, 1, 2, 3].map((q) => columnsCentroid(p, (q * FLAG.nx) / 4, ((q + 1) * FLAG.nx) / 4));
    console.log(`  dt 1/${Math.round(1 / dt)}: whole flag (${whole.map((v) => f(v)).join(', ')}), arc to it ${f(arcGap(world, scene.pole, whole))} m; free half (${free.map((v) => f(v)).join(', ')}), x ${f(lo)} to ${f(hi)}, arc to it ${f(arcGap(world, scene.pole, free))} m`);
    console.log(`    quarters of the columns, hoist first: ${quarters.map((c) => `(${c.map((v) => f(v, 3)).join(', ')})`).join(' ')}`);
    world.destroy();
  }
}

// ---- test: tests-gpu/flag-pole.gpu.test.ts' first test, copied, at a given dt and aim ---------------------------------
/** The test's boxGap on a body. */
const boxGap = (body: { position: readonly number[]; rotation: readonly number[] }, size: readonly number[], q: Vec3) => boxGapAt(body.position, body.rotation, size, q);
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const point = (p: ArrayLike<number>, i: number): Vec3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
const REST = FLAG.radius - 0.01;
interface Worst { attach: number; pole: number; ground: number; stretch: number; corner: number }
type FlagPole = ReturnType<typeof buildFlagPole>;
function check(scene: FlagPole, frame: number, worst: Worst, bad: string[]): void {
  const p = scene.flag.positions;
  if (!(p.every(Number.isFinite) && scene.flag.velocities.every(Number.isFinite))) bad.push(`flag finite at frame ${frame}`);
  for (const b of [...scene.pole, ...scene.balls]) if (![...b.position, ...b.rotation].every(Number.isFinite)) bad.push(`bodies finite at frame ${frame}`);
  const top = scene.pole[scene.pole.length - 1];
  for (const { index, local } of scene.attachments) {
    const anchor = rotate(top.rotation, local).map((v, a) => v + top.position[a]);
    worst.attach = Math.max(worst.attach, dist(point(p, index), anchor));
  }
  const { nx, ny, spacing } = FLAG;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const q = point(p, at(i, j));
      worst.ground = Math.min(worst.ground, q[1] - REST);
      for (let s = 0; s < scene.pole.length - 1; s++) worst.pole = Math.min(worst.pole, boxGap(scene.pole[s], [POLE.width, SEGMENTS[s], POLE.width], q) - REST);
      for (const [k, l] of [[i + 1, j], [i, j + 1]]) {
        if (k >= nx || l >= ny) continue;
        const e = dist(q, point(p, at(k, l))) / spacing - 1;
        if (i === 0 && j === 0) worst.corner = Math.max(worst.corner, e);
        else worst.stretch = Math.max(worst.stretch, e);
      }
    }
  }
}
function centroid(p: ArrayLike<number>): Vec3 {
  const c: Vec3 = [0, 0, 0];
  for (let k = 0; k < p.length; k++) c[k % 3] += p[k] / (p.length / 3);
  return c;
}
/** The new aim: of the free half (columns nx/2 to nx - 1), the particle farthest from the pole's axis across the throw (|x|). */
function freeHalf(p: ArrayLike<number>): Vec3 {
  let best = at(FLAG.nx / 2, 0);
  for (let j = 0; j < FLAG.ny; j++) for (let i = FLAG.nx / 2; i < FLAG.nx; i++) if (Math.abs(p[3 * at(i, j)]) > Math.abs(p[3 * best])) best = at(i, j);
  return point(p, best);
}
type Aim = 'none' | 'flag' | 'pole' | 'miss';
interface Run { worst: Worst; tops: Vec3[]; flags: Float32Array[]; nearFlag: number; nearPole: number; ballSpeed: [number, number]; aimed: Vec3 | null; steps: number }
async function run(dt: number, aim: Aim, flagAim: 'old' | 'free', bad: string[]): Promise<Run> {
  const world = await World.create({ device: gpu, ...WORLD, dt } as WorldOptions);
  const scene = buildFlagPole(world);
  const worst: Worst = { attach: 0, pole: Infinity, ground: Infinity, stretch: 0, corner: 0 };
  const tops: Vec3[] = [], flags: Float32Array[] = [];
  let ball: ReturnType<FlagPole['throwBall']> = null, aimed: Vec3 | null = null;
  let nearFlag = Infinity, nearPole = Infinity, speedBefore = 0;
  for (let frame = 1; frame <= FRAMES; frame++) {
    if (frame === SETTLE + 1 && aim !== 'none') {
      await world.read();
      const to = aim === 'flag' ? (flagAim === 'old' ? centroid(scene.flag.positions) : freeHalf(scene.flag.positions)) : aim === 'pole' ? [...scene.pole[1].position] as Vec3 : [-4, 0.5, 0] as Vec3;
      aimed = to;
      ball = scene.throwBall([to[0], to[1], to[2] + 3], to);
      if (!ball) bad.push('a ball is thrown');
    }
    scene.frame(frame / 60);
    world.update(1 / 60);
    if (frame <= SETTLE && frame % 10) continue;
    await world.read();
    check(scene, frame, worst, bad);
    if (frame >= SETTLE) {
      tops.push([...scene.pole[scene.pole.length - 1].position]);
      flags.push(new Float32Array(scene.flag.positions));
    }
    if (ball) {
      const p = scene.flag.positions;
      if (frame === SETTLE + 1) speedBefore = Math.hypot(...ball.velocity);
      for (let i = 0; i < FLAG.nx * FLAG.ny; i++) nearFlag = Math.min(nearFlag, dist(point(p, i), ball.position) - BALL.radius - FLAG.radius);
      scene.pole.forEach((s, k) => (nearPole = Math.min(nearPole, boxGap(s, [POLE.width, SEGMENTS[k], POLE.width], ball!.position) - BALL.radius)));
    }
  }
  const result: Run = { worst, tops, flags, nearFlag, nearPole, ballSpeed: [speedBefore, ball ? Math.hypot(...ball.velocity) : 0], aimed, steps: world.stepCount };
  world.destroy();
  return result;
}

if (parts.includes('test')) {
  console.log('\n### test: the scene test\'s first test, copied, at each dt and aim');
  for (const dt of [1 / 120, 1 / 240]) {
    const per = Math.round(1 / 60 / dt);
    const bad: string[] = [];
    const still = await run(dt, 'none', 'old', bad), poleHit = await run(dt, 'pole', 'old', bad), miss = await run(dt, 'miss', 'old', bad);
    const topMove = (r: Run, from = 1) => Math.max(...r.tops.slice(from).map((t, k) => dist(t, still.tops[k + from])));
    const flagMove = (r: Run, from = 1) => Math.max(...r.flags.slice(from).map((fl, k) => {
      let sum = 0;
      for (let i = 0; i < fl.length; i += 3) sum += dist(fl.subarray(i), still.flags[k + from].subarray(i)) ** 2;
      return Math.sqrt(sum / (fl.length / 3));
    }));
    const bound = (ok: boolean, what: string) => `${what}: ${ok ? 'held' : 'MISSED'}`;
    const common: string[] = [];
    for (const [name, r] of [['still', still], ['ball at the pole', poleHit], ['ball thrown wide', miss]] as const) {
      const w = r.worst;
      common.push(bound(w.attach < 2e-2 && w.pole > -2e-2 && w.ground > -2e-2 && w.stretch < 0.25 && w.corner < 0.35, `${name} invariants (attach ${w.attach.toExponential(2)}, pole ${f(w.pole)}, stretch ${f(w.stretch, 3)}, corner ${f(w.corner, 3)})`));
      common.push(bound(r.steps === per * FRAMES, `${name} steps ${r.steps} = ${per} × ${FRAMES}`));
    }
    for (const r of [poleHit, miss]) common.push(bound(JSON.stringify(r.tops[0]) === JSON.stringify(still.tops[0]) && JSON.stringify([...r.flags[0]]) === JSON.stringify([...still.flags[0]]), 'same before the throw'));
    common.push(bound(miss.nearFlag > 1 && miss.nearPole > 1 && topMove(miss) < 1e-4 && flagMove(miss) < 1e-4, 'the wide ball touches nothing and changes nothing'));
    common.push(bound(poleHit.nearPole < 0 && poleHit.nearFlag > 0.01 && flagMove(poleHit) > 1e-2, `the ball at the pole (pole ${f(poleHit.nearPole)}, flag ${f(poleHit.nearFlag)}, flag moved ${flagMove(poleHit).toExponential(2)})`));
    console.log(`  dt 1/${Math.round(1 / dt)}: ${common.join('; ')}${bad.length ? `; problems: ${bad.join(', ')}` : ''}`);
    for (const flagAim of ['old', 'free'] as const) {
      const fbad: string[] = [];
      const r = await run(dt, 'flag', flagAim, fbad);
      const w = r.worst;
      const out = [
        bound(w.attach < 2e-2 && w.pole > -2e-2 && w.ground > -2e-2 && w.stretch < 0.25 && w.corner < 0.35, `invariants (attach ${w.attach.toExponential(2)}, pole ${f(w.pole)}, stretch ${f(w.stretch, 3)}, corner ${f(w.corner, 3)})`),
        bound(r.steps === per * FRAMES, `steps ${r.steps}`),
        bound(JSON.stringify(r.tops[0]) === JSON.stringify(still.tops[0]) && JSON.stringify([...r.flags[0]]) === JSON.stringify([...still.flags[0]]), 'same before the throw'),
        bound(r.nearFlag < 0, `reaches the flag (${f(r.nearFlag)})`),
        bound(r.nearPole > 0.01, `never touches the pole (${f(r.nearPole)})`),
        bound(topMove(r) > 1e-2, `moves the pole (top ${topMove(r).toExponential(2)} m)`),
      ];
      console.log(`    ball at the flag, aim ${flagAim} (${r.aimed!.map((v) => f(v, 3)).join(', ')}), speed ${r.ballSpeed.map((v) => f(v, 2)).join(' -> ')} m/s: ${out.join('; ')}${fbad.length ? `; problems: ${fbad.join(', ')}` : ''}`);
    }
  }
}

process.exit(0);
