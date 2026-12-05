// A welded portal frame with plastic welds (2026-12-05, STE-3753 (h); docs/FINDINGS.md "Hold yield"): the smallest
// scene that exercises joints.holdYield the way a collapse does, at World defaults (1/60 s steps, 10 iterations) with
// plastic welds, a closed loop and a landing. The collapse bench (scripts/collapse-bench.ts) cannot: its joints are
// ball joints, which have no angle lock to yield.
//
// The frame, y up: two columns 0.2 × 2 × 0.2 m welded at their feet to static footings (0.4 m cubes whose top faces
// are at y = 0, at x = ±1.4) and at their tops to a slab 3 × 0.2 × 1.2 m. A ground box lies 1 m below the feet, so
// nothing touches it until the frame tears. All four welds are fixed joints with the same yieldTorque Y, breakBend 0.6
// rad and a pull breakForce (breakOnPull) of 10 times the frame's weight. A slab weld's torque arm (17.0 m²) is
// large next to a column, the ratio that made a plastic joint gain energy (STE-3753). Masses: columns 0.04 t, slab
// 0.2 t; tonnes, kN, kN·m, kJ (the kilogram run, ×1000, is recorded beside, not asserted beyond its settling).
//
// The prediction: a sideways push J on the slab, after the frame has settled for 1 s, sets off the sway mechanism.
// The slab translates level and both columns turn θ about their feet, so all four welds bend θ. Rigid-plastic, it
// stops where the push's energy, plus gravity's work as the slab drops h(1 − cos θ), equals the plastic work 4 Y θ:
//   ½ M θ̇0² + G (1 − cos θ*) = 4 Y θ*, with θ̇0 = J h / M,
// where M = m_slab h² + 2 I_column about its foot and G = (m_slab + m_column) g h, h = 2 m. Y is set by 4 Y = 1.5 G,
// so the swayed frame stands (G sin θ < 4 Y), and J so that θ* = 0.2 rad.
//
// Bounds, stated before the first run (the STE-3755 design reply, accepted by the lead 2026-12-05), in tonnes, with
// joints.holdYield:
//   Settling (the first 60 steps): no weld yields (every bend under 1e-4 rad, the (c) tolerance used throughout STE-3753)
//   or tears.
//   Sway: each of the four welds bends θ* ± 0.015 rad more than it had settled to (every weld of the loop yields), and
//   none tears.
//   Energy: E = kinetic + potential + Y × Σ bend never exceeds E just before the push + the push's energy ½ M θ̇0² + 1%
//   of the plastic work 4 Y θ*.
//   Held steps 0 and overflow steps 0; five runs of the sway are bit for bit the same.
//   Twice the push: the welds tear past breakBend and the frame falls to the ground. The energy bound (with that
//   push's energy, and 1% of 4 Y × 0.6) holds until the first tear; at least one weld tears; held steps 0; 5 s after
//   the push every body is at rest (speed under 0.05 m/s, spin under 0.1 rad/s).
//   Kilograms: recorded beside, asserted only to settle with every bend under 0.05 rad (the slack start's sag; STE-3755).
// Measured 2026-12-05 (M4 Max; the sway bound missed, recorded and not asserted, lead ruling 2026-12-05; no bound moved):
//   Sway at World defaults: 0.1813, 0.1808, 0.1813, 0.1809 rad, against θ* 0.200 ± 0.015. It is the 1/60 s step:
//     a scratch probe of the same scene gave, with holdYield, 0.186 at 30 iterations, 0.203 at dt 1/180 and 0.198 at
//     dt 1/360. Those finer steps go a little over the energy margin, though (rises 1.356 and 1.339 kJ against 1.3329),
//     so no finer-dt case is asserted. Without the option, at dt 1/60: 0.172 rad, and a rise of 1.398 kJ, over the
//     margin. That run is logged below, not asserted (it was seen before any bound on it was stated).
//   Met: settled 0, 0, 0, 0 rad; every weld yields (the sway's own "every weld of the loop yields", asserted as a
//     bend over the 1e-4 tolerance); rise 1.3063 kJ; held 0, overflow 0; five runs bit for bit the same. Twice the push: all four welds tear at 0.600 to
//     0.604 rad from step 18, rise 5.135 kJ against 5.275 + 0.042 before it, 0.0036 m/s and 0.0029 rad/s at 5 s.
//   Kilograms: settled 0, sway 0.178, 0.165, 0.180, 0.166 rad (uneven), rise 1356 J against the push's 1319 J: the
//     slack start's (STE-3755), recorded.

import assert from 'node:assert/strict';
import { type Body, type Joint, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81;
const H = 2; // m, foot weld to top weld
const X = 1.4; // m, the columns' x

interface Frame { world: World; slab: Body; columns: Body[]; bodies: Body[]; welds: Joint[]; Y: number; M: number; Gh: number; k: number }

/** The frame in a World (with holdYield unless `hold` is false); k scales every mass (1: tonnes, 1000: kilograms). */
async function frame(device: GPUDevice, k: number, hold = true): Promise<Frame> {
  const world = await World.create({ device, maxBodies: 16, ...(hold ? { joints: { holdYield: true } } : {}) });
  const mc = 0.04 * k, ms = 0.2 * k;
  world.addBox({ size: [20, 1, 20], position: [0, -1.5, 0], fixed: true });
  const Gh = (ms + mc) * G * H;
  const Y = (1.5 * Gh) / 4;
  const options = { type: 'fixed' as const, yieldTorque: Y, breakBend: 0.6, breakForce: 10 * (ms + 2 * mc) * G, breakOnPull: true };
  const slab = world.addBox({ size: [3, 0.2, 1.2], position: [0, H + 0.1, 0], massProperties: { mass: ms, moments: [(ms * 1.48) / 12, (ms * 10.44) / 12, (ms * 9.04) / 12] } })!;
  const columns: Body[] = [];
  const welds: Joint[] = [];
  for (const x of [-X, X]) {
    const footing = world.addBox({ size: [0.4, 0.4, 0.4], position: [x, -0.2, 0], fixed: true })!;
    const column = world.addBox({ size: [0.2, 2, 0.2], position: [x, 1, 0], massProperties: { mass: mc, moments: [(mc * 4.04) / 12, (mc * 0.08) / 12, (mc * 4.04) / 12] } })!;
    welds.push(world.addJoint(footing, column, { ...options, anchorA: [0, 0.2, 0], anchorB: [0, -1, 0] }));
    welds.push(world.addJoint(column, slab, { ...options, anchorA: [0, 1, 0], anchorB: [x, -0.1, 0] }));
    columns.push(column);
  }
  const M = ms * H * H + 2 * ((mc * 4.04) / 12 + mc * 1);
  return { world, slab, columns, bodies: [slab, ...columns], welds, Y, M, Gh, k };
}

/** The push J (kN·s, or N·s) that sways the frame θ* = 0.2 rad, and its energy. */
function push(f: Frame): { J: number; energy: number } {
  const theta = 0.2;
  const energy = 4 * f.Y * theta - f.Gh * (1 - Math.cos(theta));
  return { J: (f.M * Math.sqrt((2 * energy) / f.M)) / H, energy };
}

/** Kinetic + potential + the welds' plastic work (kJ or J), from the last readback. */
function energy(f: Frame): number {
  let e = 0;
  for (const b of f.bodies) {
    const m = b === f.slab ? 0.2 * f.k : 0.04 * f.k;
    const I = b === f.slab ? [(m * 1.48) / 12, (m * 10.44) / 12, (m * 9.04) / 12] : [(m * 4.04) / 12, (m * 0.08) / 12, (m * 4.04) / 12];
    const v = b.velocity, w = b.angularVelocity, [x, y, z, s] = b.rotation;
    // ω in the body's frame: R(q)ᵀ ω
    const r = [
      (1 - 2 * (y * y + z * z)) * w[0] + 2 * (x * y + s * z) * w[1] + 2 * (x * z - s * y) * w[2],
      2 * (x * y - s * z) * w[0] + (1 - 2 * (x * x + z * z)) * w[1] + 2 * (y * z + s * x) * w[2],
      2 * (x * z + s * y) * w[0] + 2 * (y * z - s * x) * w[1] + (1 - 2 * (x * x + y * y)) * w[2],
    ];
    e += 0.5 * m * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (I[0] * r[0] ** 2 + I[1] * r[1] ** 2 + I[2] * r[2] ** 2) + m * G * b.position[1];
  }
  return e + f.Y * f.welds.reduce((sum, j) => sum + j.bend, 0);
}

interface Run { settled: number[]; bends: number[]; broken: boolean[]; e0: number; rise: number; firstTear: number; held: number; overflow: number; rest: { speed: number; spin: number }; state: number[] }

/** Settle 60 steps, push the slab along +x with `scale` × J, step `after` more, reading back every step. */
async function sway(device: GPUDevice, k: number, scale: number, after: number, hold = true): Promise<Run> {
  const f = await frame(device, k, hold);
  try {
    const { world, slab, welds } = f;
    for (let s = 0; s < 60; s++) {
      world.step();
      await world.read();
    }
    const settled = welds.map((j) => j.bend);
    const e0 = energy(f);
    const { J } = push(f);
    slab.applyImpulse([scale * J, 0, 0]);
    let rise = -Infinity, firstTear = -1;
    for (let s = 1; s <= after; s++) {
      world.step();
      await world.read();
      if (firstTear < 0 && welds.some((j) => j.broken)) firstTear = s;
      if (firstTear < 0) rise = Math.max(rise, energy(f) - e0);
    }
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    const speed = Math.max(...f.bodies.map((b) => Math.hypot(...b.velocity)));
    const spin = Math.max(...f.bodies.map((b) => Math.hypot(...b.angularVelocity)));
    return {
      settled, bends: welds.map((j) => j.bend), broken: welds.map((j) => j.broken), e0, rise, firstTear, held: heldSteps ?? 0, overflow: overflowSteps ?? 0,
      rest: { speed, spin }, state: [...f.bodies.flatMap((b) => [...b.position, ...b.rotation]), ...welds.map((j) => j.bend)],
    };
  } finally {
    f.world.destroy();
  }
}

const fmt = (xs: number[]) => xs.map((x) => x.toFixed(4)).join(', ');

gpuTest('portal frame: plastic welds sway it (every weld of the loop yields), energy does not rise, and it repeats bit for bit (holdYield, World defaults; the sway is logged)', async (device) => {
  const probe = await frame(device, 1);
  const { J, energy: pushEnergy } = push(probe);
  const plastic = 4 * probe.Y * 0.2;
  probe.world.destroy();
  const r = await sway(device, 1, 1, 240);
  console.log(`portal frame, tonnes: J ${J.toFixed(4)} kN·s (push energy ${pushEnergy.toFixed(4)} kJ); settled ${fmt(r.settled)} rad; sway ${fmt(r.bends.map((b, i) => b - r.settled[i]))} rad (θ* 0.2); E rise ${r.rise.toFixed(5)} kJ; held ${r.held}, overflow ${r.overflow}`);
  assert.ok(r.settled.every((b) => b < 1e-4), `settling: no weld yields: ${fmt(r.settled)}`);
  assert.ok(r.broken.every((b) => !b), 'no weld tears');
  // The sway bound (θ* ± 0.015 rad) is missed at World defaults and recorded, not asserted (see the header). Every weld
  // of the loop does yield
  const swayed = r.bends.map((b, i) => b - r.settled[i]);
  if (swayed.some((b) => Math.abs(b - 0.2) > 0.015)) console.log(`portal frame: sway bound 0.200 ± 0.015 rad missed (recorded): ${fmt(swayed)}`);
  assert.ok(swayed.every((b) => b > 1e-4), `every weld of the loop yields: ${fmt(swayed)}`);
  assert.ok(r.rise <= pushEnergy + 0.01 * plastic, `E − E(before the push) ${r.rise} kJ, the push's ${pushEnergy}`);
  assert.equal(r.held, 0, 'held steps');
  assert.equal(r.overflow, 0, 'overflow steps');
  // Five runs, bit for bit
  for (let n = 1; n < 5; n++) assert.deepEqual((await sway(device, 1, 1, 240)).state, r.state, `run ${n + 1}`);
  // Without the option (logged, not asserted)
  const off = await sway(device, 1, 1, 240, false);
  console.log(`portal frame, tonnes, without holdYield: sway ${fmt(off.bends.map((b, i) => b - off.settled[i]))} rad; E rise ${off.rise.toFixed(5)} kJ (margin ${(pushEnergy + 0.01 * plastic).toFixed(4)}); held ${off.held}`);
});

gpuTest('portal frame: twice the push tears the welds at their bend limit and the frame falls to rest, without gaining energy before the tear', async (device) => {
  const probe = await frame(device, 1);
  const { energy: pushEnergy } = push(probe);
  const plastic = 4 * probe.Y * 0.6;
  probe.world.destroy();
  const r = await sway(device, 1, 2, 300);
  console.log(`portal frame, twice the push: first tear at step ${r.firstTear}; bends ${fmt(r.bends)}; torn ${r.broken.map((b) => +b).join('')}; E rise before it ${r.rise.toFixed(5)} kJ (push ${(4 * pushEnergy).toFixed(4)}); at 5 s speed ${r.rest.speed.toFixed(4)} m/s, spin ${r.rest.spin.toFixed(4)} rad/s; held ${r.held}, overflow ${r.overflow}`);
  assert.ok(r.broken.some((b) => b) && r.firstTear > 0, 'a weld tears');
  assert.ok(r.rise <= 4 * pushEnergy + 0.01 * plastic, `E − E(before the push) ${r.rise} kJ before the first tear, the push's ${4 * pushEnergy}`);
  assert.equal(r.held, 0, 'held steps');
  assert.ok(r.rest.speed < 0.05 && r.rest.spin < 0.1, `at rest 5 s after the push: ${r.rest.speed} m/s, ${r.rest.spin} rad/s`);
});

gpuTest('portal frame in kilograms: recorded beside tonnes; it settles with every weld under 0.05 rad (the slack start\'s sag)', async (device) => {
  const r = await sway(device, 1000, 1, 240);
  console.log(`portal frame, kilograms: settled ${fmt(r.settled)} rad; sway ${fmt(r.bends.map((b, i) => b - r.settled[i]))} rad (θ* 0.2); torn ${r.broken.map((b) => +b).join('')}; E rise ${r.rise.toFixed(2)} J; held ${r.held}, overflow ${r.overflow}`);
  assert.ok(r.settled.every((b) => b < 0.05), `settled ${fmt(r.settled)}`);
});
