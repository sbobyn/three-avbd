// Opt-in joint tuning (STE-3697, WorldOptions.joints) through the public World API, headless on
// Dawn at World defaults (60 Hz, 10 iterations). Bounds stated before measuring
// (docs/FINDINGS.md, 2026-12-03, STE-3697): the 10:1 cantilevered hinge within 1 mm/m and 0.5°
// with loadPenalty 2; 100:1 within 5 mm and 1°; alpha 0.9 leaving the 10:1 hinge less open after
// the transient than the default; neither gaining energy on a pendulum; the 20-link chain still
// settling; and contacts untouched (a joint-free stack and pyramid bit-identical).

import assert from 'node:assert/strict';
import { buildHingeChain, CHAIN } from '../examples/hinges-scene.ts';
import { type Body, type Joint, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type Tuning = { alpha?: number; loadPenalty?: number };
const G = 9.81;

function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const dist = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const at = (body: Body, local: Vec3): Vec3 => add(body.position, rotate(body.rotation, local));
const deg = (rad: number): number => (rad * 180) / Math.PI;
const boxMoments = (m: number, s: Vec3): Vec3 => [(m * (s[1] ** 2 + s[2] ** 2)) / 12, (m * (s[0] ** 2 + s[2] ** 2)) / 12, (m * (s[0] ** 2 + s[1] ** 2)) / 12];

function hingeError(j: Joint): { separation: number; offAxis: number } {
  const na = rotate(j.a.rotation, j.axisA!);
  const nb = rotate(j.b.rotation, j.axisB!);
  return { separation: dist(at(j.a, j.anchorA), at(j.b, j.anchorB)), offAxis: Math.acos(Math.min(1, Math.abs(na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]))) };
}

/** tests-gpu/world-hinge.gpu.test.ts's cantilevered door pair (a 1 kg arm on a post, a `ratio` × heavier leaf on the arm), 5 s. */
async function doors(device: GPUDevice, ratio: number, joints?: Tuning) {
  const world = await World.create({ device, maxBodies: 4, ...(joints ? { joints } : {}) });
  const post = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 2, 0], fixed: true })!;
  const size: Vec3 = [1, 0.1, 0.1];
  const arm = world.addBox({ size, position: [0.5, 2, 0], massProperties: { mass: 1, moments: boxMoments(1, size) } })!;
  const leaf = world.addBox({ size, position: [1.5, 2, 0], angularVelocity: [0, 2, 0], velocity: [0, 0, -1], massProperties: { mass: ratio, moments: boxMoments(ratio, size) } })!;
  const hinges = [
    world.addJoint(post, arm, { type: 'hinge', anchorA: [0, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 1, 0], rest: [0, 0, 0, 1] }),
    world.addJoint(arm, leaf, { type: 'hinge', anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 1, 0], rest: [0, 0, 0, 1] }),
  ];
  let separation = 0;
  let offAxis = 0;
  let lastSecond = 0;
  for (let s = 1; s <= 300; s++) {
    world.step();
    await world.read();
    for (const j of hinges) {
      const e = hingeError(j);
      separation = Math.max(separation, e.separation);
      offAxis = Math.max(offAxis, e.offAxis);
      if (s > 240) lastSecond = Math.max(lastSecond, e.separation);
    }
  }
  const finite = [arm, leaf].every((b) => [...b.position, ...b.rotation].every(Number.isFinite));
  const held = hinges.every((j) => j.holding);
  world.destroy();
  const line = `${ratio}:1 doors, joints ${JSON.stringify(joints ?? null)}: anchor separation ${(separation * 1000).toFixed(3)} mm, off-axis ${deg(offAxis).toFixed(3)}°, over the last second ${(lastSecond * 1000).toFixed(3)} mm`;
  console.log(line);
  return { separation, offAxis, lastSecond, finite, held };
}

gpuTest('joint tuning: loadPenalty 2 keeps a 10:1 cantilevered hinge within 1 mm/m and 0.5° at World defaults, 100:1 within 5 mm and 1°', async (device) => {
  const plain = await doors(device, 10);
  const r = await doors(device, 10, { loadPenalty: 2 });
  assert.ok(r.finite && r.held);
  assert.ok(r.separation <= 1e-3, `anchor separation ${r.separation}`);
  assert.ok(r.offAxis <= (0.5 * Math.PI) / 180, `off-axis ${deg(r.offAxis)}°`);
  assert.ok(r.separation < plain.separation && r.offAxis < plain.offAxis);
  const heavy = await doors(device, 100, { loadPenalty: 2 });
  assert.ok(heavy.finite && heavy.held);
  assert.ok(heavy.separation <= 5e-3, `100:1 anchor separation ${heavy.separation}`);
  assert.ok(heavy.offAxis <= Math.PI / 180, `100:1 off-axis ${deg(heavy.offAxis)}°`);
});

gpuTest('joint tuning: alpha 0.9 leaves a loaded hinge less open after the transient than the default', async (device) => {
  const plain = await doors(device, 10);
  const r = await doors(device, 10, { alpha: 0.9 });
  assert.ok(r.finite && r.held);
  assert.ok(r.lastSecond < 0.75 * plain.lastSecond, `last second ${r.lastSecond} against ${plain.lastSecond}`);
});

gpuTest('joint tuning: a hinged pendulum gains no energy with either option', async (device) => {
  for (const joints of [{ alpha: 0.9 }, { loadPenalty: 2 }, { alpha: 0.9, loadPenalty: 2 }]) {
    // tests-gpu/world-hinge.gpu.test.ts's pendulum: a 1 m, 2 kg rod hung by its top end, 0.1 rad out
    const world = await World.create({ device, maxBodies: 4, joints });
    const top = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 3, 0], fixed: true })!;
    const size: Vec3 = [0.1, 1, 0.1];
    const q: Quat = [0, 0, Math.sin(0.05), Math.cos(0.05)];
    const rod = world.addBox({ size, position: add([0, 3, 0], rotate(q, [0, -0.5, 0])), rotation: q, massProperties: { mass: 2, moments: boxMoments(2, size) } })!;
    const hinge = world.addJoint(top, rod, { type: 'hinge', anchorA: [0, 0, 0], anchorB: [0, 0.5, 0], axisA: [0, 0, 1], rest: [0, 0, 0, 1] });
    const I = boxMoments(2, size);
    let last = NaN;
    let first = NaN;
    let rise = 0;
    let separation = 0;
    for (let s = 1; s <= 600; s++) {
      world.step();
      await world.read();
      const v = rod.velocity;
      const qc = rod.rotation;
      const wl = rotate([-qc[0], -qc[1], -qc[2], qc[3]], rod.angularVelocity);
      const e = 0.5 * 2 * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (I[0] * wl[0] ** 2 + I[1] * wl[1] ** 2 + I[2] * wl[2] ** 2) + 2 * G * rod.position[1];
      if (s === 1) first = e;
      if (s > 1) rise = Math.max(rise, e - last);
      last = e;
      separation = Math.max(separation, hingeError(hinge).separation);
    }
    console.log(`pendulum, joints ${JSON.stringify(joints)}: energy ${first.toFixed(5)} -> ${last.toFixed(5)} J, largest step-to-step rise ${rise.toExponential(2)} J, anchor separation ${(separation * 1000).toFixed(4)} mm`);
    assert.ok(rise <= 1e-5, `energy rose by ${rise} J in one step`);
    assert.ok(last < first, 'energy decays');
    assert.ok(separation <= 1e-3);
    world.destroy();
  }
});

/** The 20-link hinged chain of examples/hinges-scene.ts for 30 s: worst anchor separation and the fastest link over the last second. */
async function chain(device: GPUDevice, joints?: Tuning) {
  const world = await World.create({ device, maxBodies: CHAIN.links + 1, ...(joints ? { joints } : {}) });
  const c = buildHingeChain(world, [0, 8, 0]);
  const links = c.bodies.slice(1);
  let separation = 0;
  let fastest = 0;
  for (let s = 1; s <= 1800; s++) {
    world.step();
    if (s % 10 === 0 || (s > 1740 && s % 6 === 0)) {
      await world.read();
      for (const j of c.joints) separation = Math.max(separation, dist(at(j.a, j.anchorA), at(j.b, j.anchorB)));
      if (s > 1740) for (const b of links) fastest = Math.max(fastest, Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity));
    }
  }
  world.destroy();
  console.log(`chain, joints ${JSON.stringify(joints ?? null)}: worst anchor separation ${(separation * 1000).toFixed(2)} mm, fastest over the last second ${fastest.toExponential(2)}`);
  return { separation, fastest, held: c.joints.every((j) => j.holding) };
}

gpuTest('joint tuning: the 20-link hinged chain still settles, alpha 0.9 holding it closer', async (device) => {
  const plain = await chain(device);
  const r = await chain(device, { alpha: 0.9 });
  assert.ok(r.held && r.fastest < 0.05, `fastest ${r.fastest}`);
  assert.ok(r.separation <= plain.separation, `separation ${r.separation} against ${plain.separation}`);
  const load = await chain(device, { loadPenalty: 2 });
  assert.ok(load.held && load.fastest < 0.05, `loadPenalty 2: fastest ${load.fastest}`);
});

gpuTest('joint tuning: contacts are untouched: a joint-free stack and pyramid step bit for bit as without it', async (device) => {
  const run = async (joints?: Tuning) => {
    const world = await World.create({ device, maxBodies: 64, ...(joints ? { joints } : {}) });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    for (let i = 0; i < 10; i++) world.addBox({ size: [0.5, 0.5, 0.5], position: [-3, 0.25 + i * 0.5, 0] });
    for (let row = 0; row < 6; row++) for (let k = 0; k < 6 - row; k++) world.addBox({ size: [0.5, 0.5, 0.5], position: [1 + (k + row / 2) * 0.52, 0.25 + row * 0.5, 0] });
    world.addSphere({ radius: 0.3, position: [0, 3, 0.1] });
    for (let s = 0; s < 240; s++) world.step();
    const bits = new Uint32Array((await world.solver.readBodies()).slice().buffer);
    world.destroy();
    return bits;
  };
  const plain = await run();
  const tuned = await run({ alpha: 0.5, loadPenalty: 2 });
  assert.deepEqual(tuned, plain);
});
