// STE-3771, the flag-pole page at dt 1/240 (the step that settled the flag in all 8 runs of scripts/flag-pole-energy.ts
// `fix`; docs/FINDINGS.md 2026-12-08 "The flag pole's growing swing"). Whether `'parallel'` is now stable on the page,
// and what the page costs at the new step. Headless Dawn on the M4 Max only; nothing here says anything about an M1 or
// a GTX 1080. Nothing is rendered: "the page" is its scene module's World (examples/flag-pole-scene.ts WORLD, which
// examples/flag-pole.ts spreads), stepped as the page steps it (world.update(1/60) a frame).
//
//   node --experimental-transform-types --no-warnings scripts/flag-pole-dt.ts [parallel] [cost]
//
// Parts, each with its predictions committed before its first run:
//   parallel  tests-gpu/flag-pole.gpu.test.ts' scenes (copied: still, the ball at the flag, at the pole, wide, and the
//             swaying base; 300 frames each) at dt 1/240 under `clashFallback: 'parallel'`, 3 runs each with gravity ×
//             (1 + k·1e-6), k = 0..2 (parallel runs may differ anyway), every bound of that test evaluated (the step
//             count at 4 a frame); plus, per run, the flag's state at the last frame of the still scene: kinetic energy
//             (½mv² over its particles) and how many move faster than 0.05 m/s (scripts/flag-pole-energy.ts'
//             "moving"), and the same for `'serial'` (one run: it repeats).
//             Predicted (2026-12-08, before its run): Q1 (60%) every bound holds in all 3 parallel runs. Q2 (55%) the
//             still scene's flag ends with under 1e-3 J and at most 6 moving in all 3 parallel runs (flag-pole-energy's
//             "settled"), as serial's does.
//             Outcome (2026-12-08, load 37-65). Parallel, 3 runs: every invariant held (attachment 8.3e-3 m, pole
//             -0.0040 m at worst, stretch 0.086-0.104), 4 steps a frame, the ball at the flag (0.44 m clear of the pole,
//             top moved 0.11-0.12 m), the ball at the pole and the sway (0.35-0.36 m) held; "the same before the throw"
//             MISSED in all 3, and with it "the wide ball changes nothing": two 'parallel' Worlds built alike are not
//             in the same state at frame 120, which the test needs. Serial (one run): every bound held. Q1 MISSED
//             (2026-12-08). The still flag at the end (frame 300, 5 s): parallel 7.4e-3, 9.2e-3, 1.3e-3 J with 165,
//             116, 64 moving; serial 0.31 J with 466 moving. Q2 MISSED (2026-12-08) for both: at 5 s neither has
//             settled (flag-pole-energy's 1/240 runs settle by 15 s; some rise tenfold first).
//   cost      ms a frame (world.update(1/60), the queue drained, median of 5 rounds × 3 batches of 30 frames, each World
//             in turn), after 120 frames to settle and again after a ball is thrown at the flag's free half (the scene
//             test's aim) and 30 frames more; Worlds A dt 1/120 'serial' (the page before), B dt 1/240 'serial' (the
//             page after), C dt 1/240 'parallel', A' as A. 3 runs. A row counts only where A'/A is within 1% and the
//             1-minute load is at most 10 before and after it (the lead's rule).
//             Predicted (2026-12-08, before its run): C1 (60%) B/A within 1.7-2.1 (twice the steps, the frame's fixed
//             work shared) in every counted row; C2 (55%) C/B within 0.9-1.0.
//             First run (2026-12-08): load 34-274 throughout (other workers' jobs), so no row counts; NOT MEASURED.
//             Indicative only: B/A 1.93-2.24, C/B 0.90-1.07, A'/A 0.93-1.12.

import os from 'node:os';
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
const load = () => os.loadavg().map((v) => v.toFixed(1)).join(' ');
console.log(`M4 Max, headless Dawn; load ${load()}`);

// ---- tests-gpu/flag-pole.gpu.test.ts, copied (rotate, boxGap, check, freeHalf, run), with the World's options passed in
function rotate(q: readonly number[], v: readonly number[]): Vec3 {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const conj = (q: readonly number[]) => [-q[0], -q[1], -q[2], q[3]];
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const point = (p: ArrayLike<number>, i: number): Vec3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
function boxGap(body: { position: readonly number[]; rotation: readonly number[] }, size: readonly number[], q: Vec3): number {
  const local = rotate(conj(body.rotation), [q[0] - body.position[0], q[1] - body.position[1], q[2] - body.position[2]]);
  return Math.max(...[0, 1, 2].map((a) => Math.abs(local[a]) - size[a] / 2));
}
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
function freeHalf(p: ArrayLike<number>): Vec3 {
  let best = at(FLAG.nx / 2, 0);
  for (let j = 0; j < FLAG.ny; j++) for (let i = FLAG.nx / 2; i < FLAG.nx; i++) if (Math.abs(p[3 * at(i, j)]) > Math.abs(p[3 * best])) best = at(i, j);
  return point(p, best);
}
type Aim = 'none' | 'flag' | 'pole' | 'miss';
interface Run { worst: Worst; tops: Vec3[]; flags: Float32Array[]; nearFlag: number; nearPole: number; steps: number; ke: number; moving: number }
async function run(options: Partial<WorldOptions>, aim: Aim, sway: boolean, bad: string[]): Promise<Run> {
  const world = await World.create({ device: gpu, ...WORLD, ...options } as WorldOptions);
  const scene = buildFlagPole(world);
  if (sway) scene.setSway(true, 0);
  const worst: Worst = { attach: 0, pole: Infinity, ground: Infinity, stretch: 0, corner: 0 };
  const tops: Vec3[] = [], flags: Float32Array[] = [];
  let ball: ReturnType<FlagPole['throwBall']> = null;
  let nearFlag = Infinity, nearPole = Infinity;
  for (let frame = 1; frame <= FRAMES; frame++) {
    if (frame === SETTLE + 1 && aim !== 'none') {
      await world.read();
      const to = aim === 'flag' ? freeHalf(scene.flag.positions) : aim === 'pole' ? [...scene.pole[1].position] as Vec3 : [-4, 0.5, 0] as Vec3;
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
      for (let i = 0; i < FLAG.nx * FLAG.ny; i++) nearFlag = Math.min(nearFlag, dist(point(p, i), ball.position) - BALL.radius - FLAG.radius);
      scene.pole.forEach((s, k) => (nearPole = Math.min(nearPole, boxGap(s, [POLE.width, SEGMENTS[k], POLE.width], ball!.position) - BALL.radius)));
    }
  }
  const v = scene.flag.velocities;
  let ke = 0, moving = 0;
  for (let i = 0; i < v.length; i += 3) {
    const s2 = v[i] ** 2 + v[i + 1] ** 2 + v[i + 2] ** 2;
    ke += 0.5 * FLAG.mass * s2;
    if (s2 > 0.05 ** 2) moving++;
  }
  const result: Run = { worst, tops, flags, nearFlag, nearPole, steps: world.stepCount, ke, moving };
  world.destroy();
  return result;
}
const invariantsHold = (w: Worst) => w.attach < 2e-2 && w.pole > -2e-2 && w.ground > -2e-2 && w.stretch < 0.25 && w.corner < 0.35;

if (parts.includes('parallel')) {
  console.log(`\n### parallel: the scene test's scenes at dt 1/240 (load ${load()})`);
  for (const [clash, runs] of [['parallel', 3], ['serial', 1]] as const) {
    for (let k = 0; k < runs; k++) {
      const bad: string[] = [];
      const options: Partial<WorldOptions> = { dt: 1 / 240, clashFallback: clash, gravity: [0, -9.81 * (1 + k * 1e-6), 0] };
      const still = await run(options, 'none', false, bad), flagHit = await run(options, 'flag', false, bad), poleHit = await run(options, 'pole', false, bad), miss = await run(options, 'miss', false, bad), sway = await run(options, 'none', true, bad);
      const topMove = (r: Run) => Math.max(...r.tops.slice(1).map((t, i) => dist(t, still.tops[i + 1])));
      const flagMove = (r: Run) => Math.max(...r.flags.slice(1).map((fl, i) => {
        let sum = 0;
        for (let q = 0; q < fl.length; q += 3) sum += dist(fl.subarray(q), still.flags[i + 1].subarray(q)) ** 2;
        return Math.sqrt(sum / (fl.length / 3));
      }));
      const same = (r: Run) => JSON.stringify(r.tops[0]) === JSON.stringify(still.tops[0]) && JSON.stringify([...r.flags[0]]) === JSON.stringify([...still.flags[0]]);
      const z = sway.tops.map((t) => t[2]);
      const bounds: [string, boolean][] = [
        ['invariants in all five', [still, flagHit, poleHit, miss, sway].every((r) => invariantsHold(r.worst))],
        ['steps 4 a frame', [still, flagHit, poleHit, miss, sway].every((r) => r.steps === 4 * FRAMES)],
        ['same before the throw', [flagHit, poleHit, miss].every(same)],
        ['wide ball changes nothing', miss.nearFlag > 1 && miss.nearPole > 1 && topMove(miss) < 1e-4 && flagMove(miss) < 1e-4],
        [`ball at the flag (flag ${f(flagHit.nearFlag)}, pole ${f(flagHit.nearPole)}, top moved ${f(topMove(flagHit), 3)})`, flagHit.nearFlag < 0 && flagHit.nearPole > 0.01 && topMove(flagHit) > 1e-2],
        [`ball at the pole (pole ${f(poleHit.nearPole)}, flag ${f(poleHit.nearFlag)}, flag moved ${f(flagMove(poleHit), 3)})`, poleHit.nearPole < 0 && poleHit.nearFlag > 0.01 && flagMove(poleHit) > 1e-2],
        [`sway (top swings ${f(Math.max(...z) - Math.min(...z), 3)} m)`, Math.max(...z) - Math.min(...z) > 0.1],
      ];
      const w = [still, flagHit, poleHit, miss, sway].map((r) => r.worst);
      console.log(`  ${clash} run ${k}: ${bounds.map(([n, ok]) => `${n}: ${ok ? 'held' : 'MISSED'}`).join('; ')}; worst attach ${Math.max(...w.map((x) => x.attach)).toExponential(2)} m, pole ${f(Math.min(...w.map((x) => x.pole)))} m, stretch ${f(Math.max(...w.map((x) => x.stretch)), 3)}; still at the end: flag KE ${still.ke.toExponential(2)} J, ${still.moving} moving${bad.length ? `; problems: ${[...new Set(bad)].join(', ')}` : ''}`);
    }
  }
}

if (parts.includes('cost')) {
  console.log(`\n### cost: ms a frame (load ${load()})`);
  console.log('| run | window | A 1/120 serial | B 1/240 serial | C 1/240 parallel | B/A | C/B | A\'/A | counts | load before → after |');
  console.log('|---|---|---|---|---|---|---|---|---|---|');
  const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
  for (let r = 1; r <= 3; r++) {
    const arms: Partial<WorldOptions>[] = [{ dt: 1 / 120, clashFallback: 'serial' }, { dt: 1 / 240, clashFallback: 'serial' }, { dt: 1 / 240, clashFallback: 'parallel' }, { dt: 1 / 120, clashFallback: 'serial' }];
    const worlds = await Promise.all(arms.map((o) => World.create({ device: gpu, ...WORLD, ...o } as WorldOptions)));
    const scenes = worlds.map((w) => buildFlagPole(w));
    let frame = 0;
    const advance = async (to: number) => {
      while (frame < to) {
        frame++;
        for (const [i, w] of worlds.entries()) { scenes[i].frame(frame / 60); w.update(1 / 60); }
        if (frame % 10 === 0) await gpu.queue.onSubmittedWorkDone();
      }
      await gpu.queue.onSubmittedWorkDone();
    };
    const timed = async (): Promise<number[]> => {
      const samples: number[][] = worlds.map(() => []);
      const base = frame;
      for (let round = 0; round < 5; round++) for (const [i, w] of worlds.entries()) for (let b = 0; b < 3; b++) {
        await gpu.queue.onSubmittedWorkDone();
        const t = performance.now();
        for (let k = 0; k < 30; k++) { scenes[i].frame((base + k + 1) / 60); w.update(1 / 60); }
        await gpu.queue.onSubmittedWorkDone();
        samples[i].push((performance.now() - t) / 30);
      }
      return samples.map(median);
    };
    for (const window of ['settled', 'after a ball'] as const) {
      if (window === 'settled') await advance(SETTLE);
      else {
        for (const w of worlds) await w.read();
        for (const s of scenes) { const to = freeHalf(s.flag.positions); s.throwBall([to[0], to[1], to[2] + 3], to); }
        await advance(frame + 30);
      }
      const before = os.loadavg()[0];
      const [a, b, c, a2] = await timed();
      const after = os.loadavg()[0];
      const quiet = before <= 10 && after <= 10, aa = a2 / a;
      console.log(`| ${r} | ${window} | ${f(a, 3)} | ${f(b, 3)} | ${f(c, 3)} | ${f(b / a, 3)} | ${f(c / b, 3)} | ${f(aa, 3)} | ${!quiet ? 'no (load)' : Math.abs(aa - 1) <= 0.01 ? 'yes' : 'no'} | ${before.toFixed(1)} → ${after.toFixed(1)} |`);
    }
    for (const w of worlds) w.destroy();
  }
}

process.exit(0);
