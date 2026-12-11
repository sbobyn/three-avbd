// STE-3773, the rigid half: `startAtRest` (GPU, on by default: a dynamic body whose fastest point is slower than
// REST_SPEED, 0.1 m/s, starts its iterations from its step-start pose; docs/FINDINGS.md 2026-09-24 "Stage 8m") on rigid
// bodies. Which cases it gets wrong and by how much, and what it was bought for. Measurement only: nothing in `src`
// changes and no default is flipped. Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a
// GTX 1080. No timings.
//
//   node --experimental-transform-types --no-warnings scripts/start-at-rest-rigid.ts wrong
//   node --experimental-transform-types --no-warnings scripts/start-at-rest-rigid.ts bought
//
// Three arms throughout: `on` (as shipped), `support` (`startAtRestMovingSupport: true`, the opt-in of 2026-12-05: a
// body touching a fixed body that moves this step is not started at rest), `off` (`solver.params.startAtRest = false`).
// Known before (docs/FINDINGS.md 2026-12-05 "A rider left behind", "startAtRestMovingSupport"; 2026-12-06
// "`frictionPenaltyReset` against the default"): a rider on a platform moved by moveTo, 10 iterations, dt 1/30, is
// left behind by 1.56 m (sine drive) and 1.65 m (gentle drive, never over μg) with `on`; 0.086 m and 0.0003 m with
// `support` and with `off`. Those are not rerun here.
//
// Part `wrong`: World, dt 1/60, 10 iterations, g 9.81, a 0.3 m box of density 1 and μ 0.5 unless said, 600 steps.
//   conveyor    a fixed 8 × 0.2 × 2 m slab given a velocity along x (0.05 and 0.5 m/s; it does not move, what touches
//               it is carried), the box on it from rest: the box's speed at 600 over the belt's, and how far it is
//               behind belt × t.
//   turntable   a fixed 4 × 0.2 × 4 m slab given an angular velocity about y (0.05 and 0.5 rad/s), the box at 1 m
//               from the axis: the angle it has gone round at 600 over ω t.
//   pusher      a fixed 0.3 m block moved by moveTo at 0.05 and 0.5 m/s pushes the box across a still floor: the
//               box's travel over the pusher's, and the deepest the pusher is inside the box.
//   cart        a dynamic 2 × 0.2 × 2 m slab (density 10) on a frictionless floor, given 0.05 and 0.5 m/s, the box on
//               it (μ 0.5), both given that velocity: the box's slip on the slab at 600, and the slab's speed kept.
//   glide       the box on a frictionless floor at 0.02, 0.05, 0.09 and 0.2 m/s: its speed at 600 over its speed at 0.
//   slow push   the box on a floor of μ 0.5 given 0.02, 0.05, 0.09, 0.11 and 0.2 m/s on a fresh contact: its stop
//               distance against v²/(2μg), in mm (a step is 16.7 ms and μg·dt is 0.082 m/s, so under 0.082 m/s a
//               block stops inside its first step, anywhere from 0 to v·dt).
//   pendulum    a 0.2 m sphere of density 1 on a 1 m ball joint, let go 0.02 rad from hanging (fastest 0.063 m/s)
//               and 0.3 rad (0.93 m/s): its swing's amplitude over steps 540-600 against the first 60.
// Predictions (2026-12-06, before the first run):
//   W1 conveyor at 0.05 m/s: `on` leaves the box nearly still (under 20% of the belt's speed); `support` and `off`
//      carry it (over 90%). At 0.5 m/s all three carry it (over 90%).
//   W2 turntable at 0.05 rad/s: `on` under 20% of the angle; `support` and `off` over 90%. At 0.5 rad/s all over 90%.
//   W3 pusher: all three move the box with the pusher (travel within 5%); `on` at 0.05 m/s lets the pusher deeper in
//      than `off` does, by under 5 mm.
//   W4 cart at 0.05 m/s: the three arms within 1 mm of each other in slip (both bodies are dynamic: `support` is
//      `on` here), and under 1 mm. The slab keeps over 99% of its speed in all.
//   W5 glide: over 99% of the speed kept at every speed, in all three arms (a free direction converges in one
//      iteration from either start).
//   W6 slow push: the three arms within 0.1 mm of each other at 0.02-0.09 m/s, and all under v·dt.
//   W7 pendulum at 0.02 rad: `on` keeps under 90% of the amplitude `off` keeps (the rule damps a slow swing); at
//      0.3 rad the two are within 2%.
//
// Part `bought`: what gets worse with it off.
//   ring        the Stage 8m wall: one 40-course ring at radius 40, one brick deep (brickRing(s, 40, 40, 4, 1), 9,840
//               bricks), its ball stopped, 4 iterations, GpuSolver3D, 1,800 steps (30 s): bricks moved over 0.5 m
//               sideways at 600, 1,200 and 1,800. Arms `on` and `off` (no fixed body moves, so `support` is `on`
//               byte for byte there: FINDINGS 2026-12-05).
//   stacks      the playground's Stack, Stack Ratio and Pyramid at their parameters, 900 steps: the largest move
//               over 300-900 and bodies moving over 10 µm in the last step.
//   pile sleep  World with `sleep: true`, a 4 × 4 × 4 pile of 0.5 m boxes dropped from 5 cm apart, 1,200 steps: the
//               step by which every box reads asleep (read every 10), and the largest move over 600-1,200.
// Predictions (2026-12-06, before the first run):
//   Y1 ring: `off` has over 100 bricks down by 1,200 (known: falls at 6 s); `on` under 10 at 1,800.
//   Y2 stacks: `off` moves more than `on` over 300-900 in at least two of the three, none falls under either.
//   Y3 pile sleep: `on` is all asleep by 1,200; `off` is later or never.
//
// Outcomes of `wrong` and `bought` (first run, 2026-12-06):
//   W1 MISSED: the conveyor carries the box under `on` too (100.0% of the belt's speed at 0.05 m/s; 24.3 mm behind
//      against 23.8 mm at 0.5 m/s). A belt given a velocity once is not the moveTo rider's case.
//   W2 MISSED: the turntable at 0.05 rad/s carries the box under `on` (101.9% of ω t, the box 5 mm further out;
//      `support` and `off` 100.0%, radius 1.000 m). At 0.5 rad/s all three 99.5-99.6%.
//   W3 held: travel 98.0% and 99.8% in every arm; the pusher at most 9.98-9.99 mm inside in every arm (the margin).
//   W4 held: slip 0.000 mm, the cart keeps 100.0%. W5 held: 100.0% kept at every speed in every arm.
//   W6 held: the three arms within 0.001 mm at every speed (0.004-0.157 mm under 0.11 m/s).
//   W7 MISSED: the pendulum's amplitude falls to 48.2% (0.02 rad) and 47.1% (0.3 rad) over 10 s under both `on` and
//      `off`, the same figures: the rule does nothing to it; the damping is the joint's, not the rule's.
//   Y1 held: the ring, `off`: 6,142 / 8,711 / 8,711 of 9,840 bricks down at 600 / 1,200 / 1,800; `on`: 0 / 0 / 0.
//   Y2 held: `off` moves more in all three (Stack 28.1 against 21.5 mm, Stack Ratio 0.73 against 0.68, Pyramid 61.0
//      against 37.7 mm); nothing moving in the last step under either.
//   Y3 MISSED: the pile sleeps by step 90 under both, every box, with no move over 600-1,200.
//
// Part `riders` (added 2026-12-08, after #404 put `startAtRest: 'rigid'` on main): the rider of scripts/
// friction-reset-default.ts `riders` (a 0.3 m box on a 2 × 0.2 × 2 m platform moved by moveTo before each step, dt
// 1/30, μ 0.5, 300 steps), the sine drive x(k) = -4 + sin(k/30) (it reverses) and the gentle one x(k) = -3 - cos(k/30)
// (from rest, never over μg), 10 and 40 iterations. Arms: `on`; `rigid` (World startAtRest: 'rigid'); `support`;
// `rigid` with `support`; `off` (World startAtRest: false). The largest gap from the Coulomb block, and whether the
// body records at 300 equal `on`'s bit for bit.
// Predictions (2026-12-08, before its first run):
//   R1 `rigid` is `on` bit for bit in every cell: the variant changes the slow test for particles only, and there are
//      none (known at 10 iterations: sine 1.5618 m, gentle 1.6464 m).
//   R2 `rigid` with `support` is `support` bit for bit, and `support` is `off` bit for bit at 10 iterations (known:
//      0.0856 m and 0.0003 m).
//   So `startAtRest: 'rigid'` does not fix the rider; `startAtRestMovingSupport` and `startAtRest: false` do.
// Outcomes of `riders` (first run, 2026-12-08):
//   R1 held: `rigid` equals `on` bit for bit in all four cells. Sine, 10 iterations: 1.5618 m (worst at step 141);
//      gentle, 10: 1.6464 m (step 188). At 40 iterations every arm is 0.0087 m (sine) and 0.0000 m (gentle).
//   R2 held: `rigid` with `support` equals `support`, and `support` equals `off`, bit for bit in all four cells. Sine,
//      10: 0.0856 m (step 222); gentle, 10: 0.0003 m.
//
// Outcomes: docs/FINDINGS.md 2026-12-08 "`startAtRest` on rigid bodies". Predictions stay as written.

import { brickRing } from '../src/avbd3d/bench-scenes.ts';
import { B_SIZE, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { gpuParams3D, GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { type Body, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const part = process.argv[2];
const G = 9.81, MU = 0.5, SIDE = 0.3, DT = 1 / 60, STEPS = 600;
type ArmName = 'on' | 'support' | 'off';
const ARMS: ArmName[] = ['on', 'support', 'off'];

async function world(arm: ArmName, extra: Partial<WorldOptions> = {}): Promise<World> {
  // 2026-12-08 (STE-3773, moving support default): the arms without the option pass false, as their recorded figures had it
  const w = await World.create({ device: gpu, maxBodies: 128, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], clashFallback: 'serial', startAtRestMovingSupport: arm === 'support', ...extra });
  if (arm === 'off') w.solver.params.startAtRest = false;
  return w;
}
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
const mm = (x: number) => `${(1000 * x).toFixed(3)} mm`;
/** `f` for each arm, printed on one line. */
async function row(name: string, f: (arm: ArmName) => Promise<string>, arms: ArmName[] = ARMS): Promise<void> {
  const cells: string[] = [];
  for (const arm of arms) cells.push(`${arm}: ${await f(arm)}`);
  console.log(`${name}: ${cells.join(' | ')}`);
}
const box = (w: World, position: Vec3, o: Partial<Parameters<World['addBox']>[0]> = {}): Body => w.addBox({ size: [SIDE, SIDE, SIDE], position, friction: MU, ...o })!;

if (part === 'wrong') {
  for (const v of [0.05, 0.5]) {
    await row(`conveyor at ${v} m/s`, async (arm) => {
      const w = await world(arm);
      try {
        const belt = w.addBox({ size: [200, 0.2, 2], position: [0, -0.1, 0], fixed: true, friction: MU })!;
        const b = box(w, [0, SIDE / 2, 0]);
        belt.set({ velocity: [v, 0, 0] });
        for (let s = 0; s < STEPS; s++) w.step();
        await w.read();
        return `speed ${pct(b.velocity[0] / v)} of the belt's, ${mm(v * STEPS * DT - b.position[0])} behind`;
      } finally { w.destroy(); }
    });
  }
  for (const om of [0.05, 0.5]) {
    await row(`turntable at ${om} rad/s`, async (arm) => {
      const w = await world(arm);
      try {
        const table = w.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true, friction: MU })!;
        const b = box(w, [1, SIDE / 2, 0]);
        table.set({ angularVelocity: [0, om, 0] });
        let angle = 0, last = 0;
        for (let s = 0; s < STEPS; s++) {
          w.step();
          if (s % 10 === 9) { await w.read(); const a = Math.atan2(-b.position[2], b.position[0]); let d = a - last; if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; angle += d; last = a; }
        }
        return `angle ${pct(angle / (om * STEPS * DT))} of ω t, radius ${Math.hypot(b.position[0], b.position[2]).toFixed(3)} m`;
      } finally { w.destroy(); }
    });
  }
  for (const v of [0.05, 0.5]) {
    await row(`pusher at ${v} m/s`, async (arm) => {
      const w = await world(arm);
      try {
        w.addBox({ size: [200, 1, 4], position: [0, -0.5, 0], fixed: true, friction: MU });
        const pusher = w.addBox({ size: [SIDE, SIDE, SIDE], position: [-SIDE - 0.001, SIDE / 2, 0], fixed: true, friction: 0 })!;
        const b = box(w, [0, SIDE / 2, 0]);
        let deepest = 0;
        for (let s = 1; s <= STEPS; s++) {
          pusher.moveTo([-SIDE - 0.001 + v * s * DT, SIDE / 2, 0]);
          w.step();
          if (s % 10 === 0) { await w.read(); deepest = Math.max(deepest, SIDE - (b.position[0] - pusher.position[0])); }
        }
        await w.read();
        return `travel ${pct(b.position[0] / (v * STEPS * DT - 0.001))} of the pusher's, pusher at most ${mm(deepest)} inside`;
      } finally { w.destroy(); }
    });
  }
  for (const v of [0.05, 0.5]) {
    await row(`cart at ${v} m/s`, async (arm) => {
      const w = await world(arm);
      try {
        w.addBox({ size: [400, 1, 4], position: [0, -0.5, 0], fixed: true, friction: 0 });
        const cart = w.addBox({ size: [2, 0.2, 2], position: [0, 0.1, 0], friction: 0, density: 10, velocity: [v, 0, 0] })!;
        const rider = w.addBox({ size: [SIDE, SIDE, SIDE], position: [0, 0.2 + SIDE / 2, 0], friction: MU, velocity: [v, 0, 0] })!;
        for (let s = 0; s < STEPS; s++) w.step();
        await w.read();
        return `slip ${mm(rider.position[0] - cart.position[0])}, the cart keeps ${pct(cart.velocity[0] / v)} of its speed`;
      } finally { w.destroy(); }
    });
  }
  for (const v of [0.02, 0.05, 0.09, 0.2]) {
    await row(`glide at ${v} m/s (no friction)`, async (arm) => {
      const w = await world(arm);
      try {
        w.addBox({ size: [400, 1, 4], position: [0, -0.5, 0], fixed: true, friction: 0 });
        const b = box(w, [0, SIDE / 2, 0], { friction: 0, velocity: [v, 0, 0] });
        for (let s = 0; s < STEPS; s++) w.step();
        await w.read();
        return `keeps ${pct(b.velocity[0] / v)} of its speed, went ${pct(b.position[0] / (v * STEPS * DT))} of v t`;
      } finally { w.destroy(); }
    });
  }
  for (const v of [0.02, 0.05, 0.09, 0.11, 0.2]) {
    await row(`slow push at ${v} m/s (Coulomb ${mm(v * v / (2 * MU * G))}, v·dt ${mm(v * DT)})`, async (arm) => {
      const w = await world(arm);
      try {
        w.addBox({ size: [40, 1, 4], position: [0, -0.5, 0], fixed: true, friction: MU });
        const b = box(w, [0, SIDE / 2, 0], { velocity: [v, 0, 0] });
        for (let s = 0; s < 120; s++) w.step();
        await w.read();
        return `stops after ${mm(b.position[0])}`;
      } finally { w.destroy(); }
    });
  }
  for (const a0 of [0.02, 0.3]) {
    await row(`pendulum let go at ${a0} rad`, async (arm) => {
      const w = await world(arm);
      try {
        const pivot = w.addBox({ size: [0.1, 0.1, 0.1], position: [0, 3, 0], fixed: true })!;
        const bob = w.addSphere({ radius: 0.2, position: [Math.sin(a0), 3 - Math.cos(a0), 0] })!;
        w.addJoint(pivot, bob, { type: 'ball', anchorA: [0, 0, 0], anchorB: [-Math.sin(a0), Math.cos(a0), 0] });
        let first = 0, last = 0;
        for (let s = 1; s <= STEPS; s++) {
          w.step();
          await w.read();
          const a = Math.abs(Math.atan2(bob.position[0], 3 - bob.position[1]));
          if (s <= 60) first = Math.max(first, a);
          if (s > STEPS - 60) last = Math.max(last, a);
        }
        return `amplitude over 540-600 ${pct(last / first)} of the first 60 steps' (${first.toFixed(4)} rad)`;
      } finally { w.destroy(); }
    }, ['on', 'off']);
  }
}

if (part === 'riders') {
  const RDT = 1 / 30;
  const drives: [string, (k: number) => number][] = [['sine (reverses at step 47)', (k) => -4 + Math.sin(k / 30)], ['gentle (from rest)', (k) => -3 - Math.cos(k / 30)]];
  // 2026-12-08 (STE-3773, moving support default): the arms without the option pass false, as their recorded figures had it
  const RARMS: [string, Partial<WorldOptions>][] = [['on', { startAtRestMovingSupport: false }], ['rigid', { startAtRest: 'rigid', startAtRestMovingSupport: false }], ['support', { startAtRestMovingSupport: true }], ['rigid + support', { startAtRest: 'rigid', startAtRestMovingSupport: true }], ['off', { startAtRest: false }]];
  for (const [dname, traj] of drives) for (const iterations of [10, 40]) {
    const cells: string[] = [];
    let first: Uint8Array | null = null;
    const records: Record<string, Uint8Array> = {};
    for (const [name, extra] of RARMS) {
      const w = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: RDT, iterations, gravity: [0, -G, 0], ...extra });
      w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
      const platform = w.addBox({ size: [2, 0.2, 2], position: [traj(0), 1, -4], fixed: true, friction: MU })!;
      const b = w.addBox({ size: [SIDE, SIDE, SIDE], position: [traj(0), 1.25, -4], friction: MU })!;
      const ps = [traj(0)], rs = [traj(0)];
      for (let k = 1; k <= 300; k++) {
        platform.moveTo([traj(k), 1, -4]);
        w.step();
        await w.read();
        ps.push(platform.position[0]);
        rs.push(b.position[0]);
      }
      records[name] = new Uint8Array(await w.solver.readBodies());
      w.destroy();
      if (!first) first = records[name];
      let u = 0, xb = ps[0], gap = 0, at = 0;
      for (let k = 1; k <= 300; k++) {
        const v = (ps[k] - ps[k - 1]) / RDT, d = v - u;
        u = Math.abs(d) <= MU * G * RDT ? v : u + Math.sign(d) * MU * G * RDT;
        xb += u * RDT;
        const g = Math.abs(rs[k] - xb);
        if (g > gap) { gap = g; at = k; }
      }
      cells.push(`${name}: gap ${gap.toFixed(4)} m (step ${at})`);
    }
    const same = (a: string, b: string) => records[a].length === records[b].length && records[a].every((x, i) => x === records[b][i]);
    console.log(`riders, ${dname}, ${iterations} it: ${cells.join(' | ')}; records equal: rigid = on ${same('rigid', 'on')}, rigid + support = support ${same('rigid + support', 'support')}, support = off ${same('support', 'off')}`);
  }
}

if (part === 'bought') {
  const count = (b: Float32Array) => Math.floor(b.length / BODY_FLOATS);
  await row('ring (40 courses, radius 40, 4 iterations, ball stopped): bricks moved over 0.5 m sideways at 600 / 1,200 / 1,800', async (arm) => {
    const ref = new Solver();
    brickRing(ref, 40, 40, 4, 1);
    for (const b of ref.bodies) if (b.mass > 0 && Math.hypot(b.velocityLin[0], b.velocityLin[1], b.velocityLin[2]) > 1) { b.velocityLin.fill(0); b.velocityAng.fill(0); b.positionLin[0] += 1000; b.initialLin[0] += 1000; }
    const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, clashFallback: 'serial' });
    const params = { ...gpuParams3D(), ...backendParams3D('gpu'), iterations: 4, up: REF_UP, startAtRest: arm !== 'off' };
    try {
      const start = await solver.readBodies();
      const out: number[] = [];
      for (let s = 1; s <= 1800; s++) {
        Object.assign(solver.params, params);
        solver.step();
        if (s % 10 === 0) solver.adapt(await solver.readCounters());
        if (s % 600) continue;
        const b = await solver.readBodies();
        let down = 0;
        for (let i = 0; i < count(b); i++) if (b[i * BODY_FLOATS + B_SIZE + 3] > 0 && Math.abs(start[i * BODY_FLOATS]) < 500 && Math.hypot(b[i * BODY_FLOATS] - start[i * BODY_FLOATS], b[i * BODY_FLOATS + 1] - start[i * BODY_FLOATS + 1]) > 0.5) down++;
        out.push(down);
      }
      return `${out.join(' / ')} of ${ref.bodies.filter((b) => b.mass > 0).length - 1}`;
    } finally { solver.destroy(); }
  }, ['on', 'off']);
  for (const name of ['Stack', 'Stack Ratio', 'Pyramid']) {
    await row(`playground ${name}, 900 steps`, async (arm) => {
      const scene = allScenes3D.find((x) => x.name === name)!;
      const opts = scene.options ?? {};
      const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
      const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}), startAtRest: arm !== 'off' };
      const ref = new Solver();
      scene.build(ref, opts);
      const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 16, clashFallback: 'serial' });
      try {
        let at300: Float32Array | null = null, prev: Float32Array | null = null, largest = 0, moving = 0;
        for (let s = 1; s <= 900; s++) {
          Object.assign(solver.params, params, { up: REF_UP });
          solver.step();
          if (s % 10 === 0) solver.adapt(await solver.readCounters());
          if (s === 300) at300 = await solver.readBodies();
          if (s === 899) prev = await solver.readBodies();
          if (s > 300 && (s % 60 === 0 || s === 900)) {
            const b = await solver.readBodies();
            for (let i = 0; i < count(b); i++) {
              const o = i * BODY_FLOATS;
              if (!(b[o + B_SIZE + 3] > 0)) continue;
              largest = Math.max(largest, Math.hypot(b[o] - at300![o], b[o + 1] - at300![o + 1], b[o + 2] - at300![o + 2]));
              if (s === 900 && Math.hypot(b[o] - prev![o], b[o + 1] - prev![o + 1], b[o + 2] - prev![o + 2]) > 1e-5) moving++;
            }
          }
        }
        return `largest move over 300-900 ${mm(largest)}, moving in the last step ${moving}`;
      } finally { solver.destroy(); }
    }, ['on', 'off']);
  }
  await row('pile sleep (4 × 4 × 4 boxes of 0.5 m, World sleep: true), 1,200 steps', async (arm) => {
    const w = await world(arm, { sleep: true, maxBodies: 128 });
    try {
      w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
      const boxes: Body[] = [];
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) boxes.push(w.addBox({ size: [0.5, 0.5, 0.5], position: [(i - 1.5) * 0.55, 0.25 + 0.05 + j * 0.55, (k - 1.5) * 0.55], friction: MU })!);
      let all = -1, largest = 0;
      let at600: Vec3[] = [];
      for (let s = 1; s <= 1200; s++) {
        w.step();
        if (s % 10) continue;
        await w.read();
        await w.readSleep();
        if (all < 0 && boxes.every((b) => b.sleeping)) all = s;
        if (s === 600) at600 = boxes.map((b) => [...b.position] as Vec3);
        if (s > 600) boxes.forEach((b, i) => { largest = Math.max(largest, Math.hypot(b.position[0] - at600[i][0], b.position[1] - at600[i][1], b.position[2] - at600[i][2])); });
      }
      return `all asleep by ${all < 0 ? 'never' : `step ${all}`}, asleep at 1,200: ${boxes.filter((b) => b.sleeping).length} of 64, largest move over 600-1,200 ${mm(largest)}`;
    } finally { w.destroy(); }
  }, ['on', 'off']);
}
process.exit(0);
