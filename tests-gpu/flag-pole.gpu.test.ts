// The flag-pole example's scene (examples/flag-pole-scene.ts, D1-8 of docs/DEFORMABLES_DESIGN.md)
// through the public World API, headless on Dawn: a particle flag hard-attached to the top of a
// sprung pole of rigid segments. Every run checks that everything stays finite, the attachments
// hold, and the flag stays out of the pole and the ground; a ball thrown at the flag must move the
// pole without touching it, and one thrown at the pole must move the flag without touching it.

import assert from 'node:assert/strict';
import { at, BALL, buildFlagPole, FLAG, type FlagPole, POLE, SEGMENTS, WORLD } from '../examples/flag-pole-scene.ts';
import { type Body, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** v turned by the unit quaternion q (x, y, z, w). */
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
/** How far q is outside a box body (negative: inside), by the largest axis distance in its frame (exact on faces). */
function boxGap(body: Body, size: readonly number[], q: Vec3): number {
  const local = rotate(conj(body.rotation), [q[0] - body.position[0], q[1] - body.position[1], q[2] - body.position[2]]);
  return Math.max(...[0, 1, 2].map((a) => Math.abs(local[a]) - size[a] / 2));
}
/** Where a particle centre rests against a shape: its radius less the 1 cm contact margin. */
const REST = FLAG.radius - 0.01;

interface Worst { attach: number; pole: number; ground: number; stretch: number; corner: number }

/** The scene's invariants at one readback, folded into `worst`. */
function check(scene: FlagPole, frame: number, worst: Worst): void {
  const p = scene.flag.positions;
  assert.ok(p.every(Number.isFinite) && scene.flag.velocities.every(Number.isFinite), `flag finite at frame ${frame}`);
  for (const b of [...scene.pole, ...scene.balls]) assert.ok([...b.position, ...b.rotation].every(Number.isFinite), `bodies finite at frame ${frame}`);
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
      // The top segment does not collide with the flag (it is jointed to two of its particles); the others do
      for (let s = 0; s < scene.pole.length - 1; s++) worst.pole = Math.min(worst.pole, boxGap(scene.pole[s], [POLE.width, SEGMENTS[s], POLE.width], q) - REST);
      for (const [k, l] of [[i + 1, j], [i, j + 1]]) {
        if (k >= nx || l >= ny) continue;
        const e = dist(q, point(p, at(k, l))) / spacing - 1;
        // The elements at the top attachment carry most of the flag's weight; kept apart
        if (i === 0 && j === 0) worst.corner = Math.max(worst.corner, e);
        else worst.stretch = Math.max(worst.stretch, e);
      }
    }
  }
}

/**
 * Where the ball thrown at the flag is aimed: of the flag's free half (columns nx/2 to nx − 1, away from the hoist),
 * the particle farthest from the pole's axis across the throw (largest |x|), read just before the throw. Off the pole,
 * so the ball meets the flag and the flag moves the pole without the flag having to stop the ball first.
 * Until 2026-12-08 (STE-3771) the ball was aimed at the whole flag's centroid (the mean of its particles), which lies on
 * the pole at both dt 1/120 and 1/240, so only the flag kept the ball off the pole: at 1/240 it reached it
 * (docs/FINDINGS.md 2026-12-08 "Why the ball thrown at the flag reaches the pole at dt 1/240"; scripts/flag-pole-aim.ts).
 */
function freeHalf(p: ArrayLike<number>): Vec3 {
  let best = at(FLAG.nx / 2, 0);
  for (let j = 0; j < FLAG.ny; j++) for (let i = FLAG.nx / 2; i < FLAG.nx; i++) if (Math.abs(p[3 * at(i, j)]) > Math.abs(p[3 * best])) best = at(i, j);
  return point(p, best);
}

const SETTLE = 120; // frames (2 s) before the throw
const AFTER = 180; // frames (3 s) after it: 1,200 steps in all (600 at dt 1/120, until 2026-12-09)

type Aim = 'none' | 'flag' | 'pole' | 'miss';
interface Run { worst: Worst; tops: Vec3[]; flags: Float32Array[]; nearFlag: number; nearPole: number; ballSpeed: [number, number] }

/** Build the scene, settle, throw (or not) from 3 m in front, and run on, reading back every frame. */
async function run(device: GPUDevice, aim: Aim, sway = false): Promise<Run> {
  const world = await World.create({ device, ...WORLD });
  const scene = buildFlagPole(world);
  if (sway) scene.setSway(true, 0);
  const worst: Worst = { attach: 0, pole: Infinity, ground: Infinity, stretch: 0, corner: 0 };
  const tops: Vec3[] = [];
  const flags: Float32Array[] = [];
  let ball: Body | null = null;
  let nearFlag = Infinity; // closest the ball came to a particle, centre to centre less both radii
  let nearPole = Infinity; // closest the ball's surface came to a pole segment (box gap at its centre less its radius)
  let speedBefore = 0;
  for (let frame = 1; frame <= SETTLE + AFTER; frame++) {
    if (frame === SETTLE + 1 && aim !== 'none') {
      await world.read();
      // At the flag's free half, off the pole (freeHalf). At the pole below the flag: with no wind
      // the flag hangs from its two points beside the pole, its free corner down by the second
      // segment, so the ball is aimed at the first. A miss lands 4 m off to the side: the control
      // for adding a body at all
      const to = aim === 'flag' ? freeHalf(scene.flag.positions) : aim === 'pole' ? scene.pole[1].position : [-4, 0.5, 0] as Vec3;
      ball = scene.throwBall([to[0], to[1], to[2] + 3], to);
      assert.ok(ball, 'a ball is thrown');
    }
    scene.frame(frame / 60);
    world.update(1 / 60);
    if (frame <= SETTLE && frame % 10) continue;
    await world.read();
    check(scene, frame, worst);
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
  // Four steps a frame: the scene's dt 1/240. Retaken 2026-12-09 (STE-3771, approved by Steven): the pin was
  // `world.stepCount === 2 * (SETTLE + AFTER)` (two steps a frame, dt 1/120, 600 steps). At dt 1/120 the flag's solve is
  // short of convergence and its swing can grow with no ball thrown; dt 1/240 settled it in 8 of 8 runs (docs/FINDINGS.md
  // 2026-12-08 "The flag pole's growing swing"). Every other bound is unchanged
  assert.equal(world.stepCount, 4 * (SETTLE + AFTER));
  const result: Run = { worst, tops, flags, nearFlag, nearPole, ballSpeed: [speedBefore, ball ? Math.hypot(...ball.velocity) : 0] };
  world.destroy();
  return result;
}

const report = (name: string, w: Worst) =>
  `${name}: attachment error ${w.attach.toExponential(2)} m, deepest past resting contact on the pole ${(-100 * w.pole).toFixed(2)} cm, lowest particle ${w.ground.toFixed(3)} m above resting on the ground; ` +
  `largest structural stretch ${(100 * w.stretch).toFixed(1)}% (at the top attachment ${(100 * w.corner).toFixed(1)}%)`;

// Measured on the M4 Max (2026-12-03), worst of the five runs: attachment error 1.22e-2 m; 0.56 cm
// past resting contact on the pole; lowest particle 1.37 m above the ground (with no wind the flag
// hangs clear of it); structural stretch 15.8% (swaying), 20.5% at the top attachment (ball at the flag)
function invariants(w: Worst): void {
  // Hard attachments carrying the flag's weight (25 N on two particles of 2.5 g): within 2 cm
  assert.ok(w.attach < 2e-2, `attachment error ${w.attach}`);
  // Vertex-only contact and no continuous collision: within 2 cm of resting depth, never through
  assert.ok(w.pole > -2e-2, `into the pole ${w.pole}`);
  assert.ok(w.ground > -2e-2, `into the ground ${w.ground}`);
  assert.ok(w.stretch < 0.25, `structural stretch ${w.stretch}`);
  assert.ok(w.corner < 0.35, `stretch at the top attachment ${w.corner}`);
}

gpuTest('flag-pole example: its scene runs through World, finite, attached, out of the pole and the ground; a ball moves the pole through the flag and the flag through the pole', async (device) => {
  const still = await run(device, 'none');
  const flagHit = await run(device, 'flag');
  const poleHit = await run(device, 'pole');
  const miss = await run(device, 'miss');
  for (const [name, r] of [['still', still], ['ball at the flag', flagHit], ['ball at the pole', poleHit], ['ball thrown wide', miss]] as const) {
    console.log(report(`flag-pole, ${name}`, r.worst));
    invariants(r.worst);
  }
  // How far a run's pole top and flag (rms over particles) got from the run without a ball, at
  // most, from the frame before the throw (index 0) or from `from` on
  const topMove = (r: Run, from = 1) => Math.max(...r.tops.slice(from).map((t, k) => dist(t, still.tops[k + from])));
  const flagMove = (r: Run, from = 1) => Math.max(...r.flags.slice(from).map((f, k) => {
    let sum = 0;
    for (let i = 0; i < f.length; i += 3) sum += dist(f.subarray(i), still.flags[k + from].subarray(i)) ** 2;
    return Math.sqrt(sum / (f.length / 3));
  }));
  // The runs are the same up to the throw (one device, the same steps), and a ball thrown wide of
  // everything leaves the pole and flag where the run without one has them: what differs after a
  // hit is the ball's doing, not a new body's effect on the solve or divergence of a hanging cloth
  for (const r of [flagHit, poleHit, miss]) {
    assert.deepEqual(r.tops[0], still.tops[0], 'pole top before the throw');
    assert.deepEqual(r.flags[0], still.flags[0], 'flag before the throw');
  }
  console.log(`ball thrown wide: pole top moved ${topMove(miss).toExponential(2)} m, flag ${flagMove(miss).toExponential(2)} m (rms)`);
  assert.ok(miss.nearFlag > 1 && miss.nearPole > 1, 'the wide ball touches neither');
  assert.ok(topMove(miss) < 1e-4 && flagMove(miss) < 1e-4, 'a ball that touches nothing changes nothing');
  console.log(`ball at the flag: closest to the flag ${flagHit.nearFlag.toFixed(4)} m, to the pole ${flagHit.nearPole.toFixed(4)} m; speed ${flagHit.ballSpeed.map((v) => v.toFixed(2)).join(' -> ')} m/s; pole top moved ${topMove(flagHit).toExponential(2)} m, flag ${flagMove(flagHit).toExponential(2)} m (rms)`);
  console.log(`ball at the pole: closest to the flag ${poleHit.nearFlag.toFixed(4)} m, to the pole ${poleHit.nearPole.toFixed(4)} m; speed ${poleHit.ballSpeed.map((v) => v.toFixed(2)).join(' -> ')} m/s; pole top moved ${topMove(poleHit).toExponential(2)} m, flag ${flagMove(poleHit).toExponential(2)} m (rms)`);
  // Flag to pole: the ball touches the flag and never the pole, and the pole's top moves
  assert.ok(flagHit.nearFlag < 0, 'the ball reaches the flag');
  assert.ok(flagHit.nearPole > 0.01, 'the ball thrown at the flag never touches the pole');
  assert.ok(topMove(flagHit) > 1e-2, `the flag moves the pole: ${topMove(flagHit)}`);
  // Pole to flag: the ball touches the pole and never the flag, and the flag moves
  assert.ok(poleHit.nearPole < 0, 'the ball reaches the pole');
  assert.ok(poleHit.nearFlag > 0.01, 'the ball thrown at the pole never touches the flag');
  assert.ok(flagMove(poleHit) > 1e-2, `the pole moves the flag: ${flagMove(poleHit)}`);
});

gpuTest('flag-pole example: with the base swaying on its target, 1,200 steps stay finite, attached and out of the pole and the ground', async (device) => {
  const sway = await run(device, 'none', true);
  console.log(report('flag-pole, swaying', sway.worst));
  invariants(sway.worst);
  // The base follows its target: the pole's top swings along z
  const z = sway.tops.map((t) => t[2]);
  assert.ok(Math.max(...z) - Math.min(...z) > 0.1, `the top swings ${Math.max(...z) - Math.min(...z)} m`);
});
