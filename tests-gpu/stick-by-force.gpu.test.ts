// stickByForce on the GPU (STE-3767, src/avbd3d/gpu/wgsl-stick-by-force.ts; the reference's Solver.stickByForce, the
// merged rule of #370: no ruling on a change had been made when this was built): headless Dawn, M4 Max only. Module
// text and refusals: tests/stick-by-force-variant.test.ts. The tipped tables, the pour and the cost:
// scripts/gpu-stick-by-force.ts.
//
// Bounds, fixed by the lead on 2026-12-05 before this file first ran: on the GPU through World at dt 1/60 and 10
// iterations unless stated; a 0.3 m box of density 1, μ 0.5, g 9.81, Y up.
//   1. Off, every module's text is byte-identical (tests/stick-by-force-variant.test.ts, string equality). On, a World
//      steps on an 8-storage-buffer device with no validation error.
//   2. Single-step agreement with the reference with stickByForce on in both, within the envelope the existing
//      reference-against-GPU test for releaseSlidingAnchors uses (tests-gpu/release-sliding-anchors.gpu.test.ts item 9,
//      itself tests-gpu/avbd3d-gpu.gpu.test.ts's "seeded single step matches the CPU reference": one colour a body in
//      the reference's order; matchNearest, faceBias, reuseContacts, startAtRest and massPenalty off; every reference
//      contact found on the GPU within 1e-4 m and no other; λ within 1e-3 of max(1, |λ_n|) where the keys match;
//      poses within 1e-5 unless a feature tie).
//   3. A 35° box slides within 1% of Coulomb (acceleration over steps 60-120 from rest). A flat push (2 m/s on a
//      fresh contact) stops within 2% of the GPU default's distance. The 20° slide-back (rested 60 steps, 2 m/s up the
//      slope with the contact history kept) with releaseSlidingAnchors off is ≤ 1 mm over the 300 steps after the stop.
//   4. The stack of 10 and the 3 × 3 × 3 pile (#351's: 1 m boxes, density 1, μ 0.5) end within 0.05 mm of the GPU
//      default at step 300.
//   5. A sphere and a cross-slope capsule (r 0.04, half length 0.15, density 500, μ 0.6, a 6° plane, g 10; #364's
//      scene) roll within 0.1% of the default's distance after 300 steps.
//
// Expectations, per cell, written 2026-12-05 before the first run:
//   1. The 8-buffer World steps with no error.
//   2. Every cell agrees: the 20° incline pushed up the slope at step 50 (seeded at 60 sliding, 120 and 200 stopped),
//      the flat floor pushed at 50 (55 sliding, 120 and 200 stopped), and the reference's Stack and Static Friction
//      scenes (60, 120, 300); no feature tie. Logged, not asserted (not in the copied envelope): stick bits equal on
//      every matched contact.
//   3. 35°: within 0.2% of Coulomb, and within 0.01% of the GPU default (the slide is at the cone, where both clear
//      the bit). Flat stop: within 1% of the default (the reference's A: +0.60%). 20° slide-back: ≤ 0.25 mm (the
//      reference's A 0.00 mm; the GPU's releaseSlidingAnchors ≤ 0.21 mm; the default 111-221 mm).
//   4. Both within 0.01 mm of the default (the reference's A: 0.0000 mm).
//   5. Both within 0.01% of the default (a sphere's anchors are never kept; the capsule's round pair neither).
// First run (2026-12-05, M4 Max): bounds 1-5 held. Bound 2: every cell agrees (keys match, λ ≤ 6.9e-4 of max(1, |λ_n|),
// poses ≤ 1.2e-6) and the stick bits are equal on every matched contact. Bound 3: 35° Coulomb −0.22% (default −0.24%),
// the flat stop +0.0017% from the default, the 20° slide-back 0.03 mm (default 113.7 mm). Bound 4: stack 0.0039 mm,
// pile 0.0017 mm. Bound 5: sphere +0.0000%, capsule +0.0004%. Two expectations MISSED, both on 35°: within 0.2% of
// Coulomb (−0.2155%; the default is −0.2393%) and within 0.01% of the default (+0.0238%).

import assert from 'node:assert/strict';
import { BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import type { Body, Quat } from '../src/lib/index.ts';
import { createGpu, gpuTest } from './device.ts';

const G = 9.81, MU = 0.5, SIDE = 0.3;
const COULOMB_D = 4 / (2 * MU * G);
const f = (x: number, d = 4) => x.toFixed(d);
const mm = (x: number) => f(x * 1000, 4);
const pct = (x: number) => `${x >= 0 ? '+' : ''}${f(100 * x, 4)}%`;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const moved = (p: ArrayLike<number>, q: ArrayLike<number>) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;

/** A velocity with the contact history kept: patchBody, freshContacts false (tests-gpu/release-sliding-anchors.gpu.test.ts). */
function pushKeep(world: World, b: Body, v: [number, number, number]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

async function make(device: GPUDevice, on: boolean, g = G, maxBodies = 8) {
  return World.create({ device, maxBodies, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -g, 0], ...(on ? { stickByForce: true } : {}) });
}

/** A fixed plane turned about z by `deg` (up the slope is (cos, sin, 0)) and a box on it, 5 m down from its centre. */
function onPlane(world: World, deg: number) {
  const th = (deg * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const along: [number, number, number] = [Math.cos(th), Math.sin(th), 0];
  const normal: [number, number, number] = [-Math.sin(th), Math.cos(th), 0];
  const centre: [number, number, number] = [0, 10, 0];
  world.addBox({ size: [30, 1, 4], position: centre, rotation: q, fixed: true, friction: MU });
  const p0 = centre.map((c, i) => c - 5 * along[i] + (0.5 + SIDE / 2) * normal[i]) as [number, number, number];
  const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: p0, rotation: q, friction: MU })!;
  return { box, along, normal };
}

// ---- Bound 1 ---------------------------------------------------------------------------------------------------------

gpuTest('stickByForce: a World with the option steps on an 8-storage-buffer device with no validation error (bound 1)', async () => {
  const adapter = await createGpu().requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  assert.equal(device.limits.maxStorageBuffersPerShaderStage, 8);
  const world = await World.create({ device, maxBodies: 16, maxParticles: 16, stickByForce: true });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addHeightfield({ heights: new Float32Array(9 * 9), rows: 9, columns: 9, size: [8, 8], position: [-12, 0, 0] });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 0] });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [-12, 0.15, 0], velocity: [2, 0, 0] });
    world.addCapsule({ radius: 0.1, halfLength: 0.15, position: [1, 0.3, 0] });
    world.addSphere({ radius: 0.1, position: [2, 0.3, 0] });
    const parts = [{ shape: 'box' as const, size: [0.6, 0.2, 0.2] as [number, number, number], position: [0, 0, 0] as [number, number, number] }, { shape: 'box' as const, size: [0.2, 0.4, 0.2] as [number, number, number], position: [-0.2, 0.3, 0] as [number, number, number] }];
    world.addCompound({ parts, position: [-11, 0.11, 2] });
    world.addCompound({ parts, position: [-11, 0.11, 2.8] });
    world.addParticles({ positions: [3, 0.3, 0, 3.1, 0.3, 0, 3.2, 0.3, 0], radius: 0.05 });
    for (let s = 1; s <= 60; s++) {
      world.step();
      if (s % 10 === 0) await world.read();
    }
    await device.queue.onSubmittedWorkDone();
    assert.equal(world.error, null);
    assert.deepEqual(errors, []);
  } finally {
    world.destroy();
    device.destroy();
  }
});

// ---- Bound 2: parity with the reference --------------------------------------------------------------------------------

/** The reference's 20° incline (or flat floor) case, the box pushed 2 m/s up the slope at step 50, stickByForce on. */
function pushScene(deg: number): { ref: Solver; push: (frame: number) => void } {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  s.stickByForce = true;
  const th = (deg * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  return { ref: s, push: (frame) => { if (frame === 50) box.velocityLin.set(dir.map((x) => 2 * x)); } };
}
function namedScene(name: string): { ref: Solver; push: (frame: number) => void } {
  const s = new Solver();
  sceneByName(name).build(s);
  s.stickByForce = true;
  return { ref: s, push: () => {} };
}

gpuTest('stickByForce: seeded single steps agree with the reference with the option on in both (bound 2)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  const cells: [string, () => { ref: Solver; push: (frame: number) => void }, number[]][] = [
    ['incline 20°', () => pushScene(20), [60, 120, 200]],
    ['flat', () => pushScene(0), [55, 120, 200]],
    ['Stack', () => namedScene('Stack'), [60, 120, 300]],
    ['Static Friction', () => namedScene('Static Friction'), [60, 120, 300]],
  ];
  for (const [name, build, ats] of cells) {
    const { ref, push } = build();
    let frame = 0;
    for (const at of ats) {
      while (frame < at) {
        push(frame);
        ref.step();
        frame++;
      }
      const gpu = new GpuSolver3D(device, ref, { spatialSort: false, stickByForce: true });
      gpu.params.matchNearest = false;
      gpu.params.faceBias = false;
      gpu.params.reuseContacts = false;
      gpu.params.startAtRest = false;
      gpu.params.massPenalty = false;
      gpu.seedFrom(ref);
      gpu.fixedColors = gpu.sequentialColors();
      gpu.step();
      ref.step();
      frame++;
      const where = `${name} step ${at}`;
      const [bodies, counters, contacts] = await Promise.all([gpu.readBodies(), gpu.readCounters(), gpu.readContactList()]);
      let keysMatch = true, found = 0, expected = 0, lamWorst = 0, sticks = 0, stickDiffer = 0;
      for (const m of ref.forces) {
        if (!(m instanceof Manifold) || (m.bodyA!.mass <= 0 && m.bodyB.mass <= 0)) continue;
        const a = ref.bodies.indexOf(m.bodyA!), b = ref.bodies.indexOf(m.bodyB);
        for (const c of m.contacts) {
          expected++;
          if (c.stick) sticks++;
          const g = contacts.find((k) => k.a === a && k.b === b && moved(k.rA, c.rA) < 1e-4 && moved(k.rB, c.rB) < 1e-4);
          if (!g) continue;
          found++;
          if (g.feature !== c.feature >>> 0) keysMatch = false;
          else {
            for (let r = 0; r < 3; r++) lamWorst = Math.max(lamWorst, Math.abs(g.lam[r] - c.lambda[r]) / Math.max(1, Math.abs(c.lambda[0])));
            if (g.stick !== c.stick) stickDiffer++;
          }
        }
      }
      let pose = 0;
      ref.bodies.forEach((body, i) => {
        for (let k = 0; k < 3; k++) pose = Math.max(pose, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
        for (let k = 0; k < 4; k++) pose = Math.max(pose, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
      });
      lines.push(`${where}: contacts ${found}/${expected} (GPU ${contacts.length}), reference sticking ${sticks}, stick bits ${stickDiffer ? `DIFFER on ${stickDiffer}` : 'equal'} (logged), keys ${keysMatch ? 'match' : 'TIE'}, λ ${lamWorst.toExponential(2)}, pose ${keysMatch ? pose.toExponential(2) : 'not compared (tie)'}`);
      if (counters.overflow !== 0) misses.push(`${where}: overflow`);
      if (found !== expected) misses.push(`${where}: ${found} of ${expected} contacts found`);
      if (contacts.length !== expected) misses.push(`${where}: ${contacts.length} GPU contacts against ${expected}`);
      if (!(lamWorst < 1e-3)) misses.push(`${where}: λ ${lamWorst}`);
      if (keysMatch && !(pose < 1e-5)) misses.push(`${where}: pose ${pose}`);
      gpu.destroy();
    }
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

// ---- Bound 3 ---------------------------------------------------------------------------------------------------------

/** Down 35° from rest: the acceleration along the slope from the velocities at steps 60 and 120. */
async function incline(device: GPUDevice, on: boolean) {
  const world = await make(device, on);
  try {
    const { box, along } = onPlane(world, 35);
    let v60 = 0;
    for (let k = 1; k <= 120; k++) {
      world.step();
      if (k % 10 === 0) await world.read();
      if (k === 60) v60 = -dot(box.velocity, along);
    }
    return (-dot(box.velocity, along) - v60) / (60 / 60);
  } finally {
    world.destroy();
  }
}

/** A fresh 2 m/s push on a flat floor: the distance to the first step with v_x < 1e-3 m/s. */
async function flatStop(device: GPUDevice, on: boolean) {
  const world = await make(device, on);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [-10, SIDE / 2, 0], friction: MU, velocity: [2, 0, 0] })!;
    await world.read();
    for (let k = 1; k <= 400; k++) {
      world.step();
      await world.read();
      if (box.velocity[0] < 1e-3) return box.position[0] + 10;
    }
    return NaN;
  } finally {
    world.destroy();
  }
}

/** Rested 60 steps on 20°, 2 m/s up the slope with history kept: the stop, and the largest move along the slope over the next 300 steps. */
async function slideBack(device: GPUDevice, on: boolean) {
  const world = await make(device, on);
  try {
    const { box, along } = onPlane(world, 20);
    for (let s = 1; s <= 60; s++) {
      world.step();
      if (s % 10 === 0) await world.read();
    }
    await world.read();
    pushKeep(world, box, along.map((x) => 2 * x) as [number, number, number]);
    let stop = 0;
    for (let k = 1; k <= 200 && !stop; k++) {
      world.step();
      await world.read();
      if (dot(box.velocity, along) <= 0) stop = k;
    }
    const p = [...box.position];
    let slide = 0;
    for (let k = 1; k <= 300; k++) {
      world.step();
      await world.read();
      slide = Math.max(slide, Math.abs(dot([0, 1, 2].map((i) => box.position[i] - p[i]), along)));
    }
    return { stop, slide };
  } finally {
    world.destroy();
  }
}

gpuTest('stickByForce: 35° within 1% of Coulomb, the flat stop within 2% of the default, the 20° slide-back ≤ 1 mm (bound 3)', async (device) => {
  const misses: string[] = [];
  const coulomb = G * (Math.sin((35 * Math.PI) / 180) - MU * Math.cos((35 * Math.PI) / 180));
  const a = { on: await incline(device, true), off: await incline(device, false) };
  console.log(`35°: stickByForce ${f(a.on)} m/s² (Coulomb ${pct(a.on / coulomb - 1)}, default ${pct(a.on / a.off - 1)}); default ${f(a.off)} (Coulomb ${pct(a.off / coulomb - 1)})`);
  if (!(Math.abs(a.on / coulomb - 1) <= 0.01)) misses.push(`35°: ${a.on} against Coulomb ${coulomb}`);
  const d = { on: await flatStop(device, true), off: await flatStop(device, false) };
  console.log(`flat stop: stickByForce ${mm(d.on)} mm (default ${pct(d.on / d.off - 1)}, Coulomb ${pct(d.on / COULOMB_D - 1)}); default ${mm(d.off)} mm (Coulomb ${pct(d.off / COULOMB_D - 1)})`);
  if (!(Math.abs(d.on / d.off - 1) <= 0.02)) misses.push(`flat stop: ${d.on} m against the default's ${d.off}`);
  const b = { on: await slideBack(device, true), off: await slideBack(device, false) };
  console.log(`20° slide-back, releaseSlidingAnchors off: stickByForce stop ${b.on.stop}, then ${mm(b.on.slide)} mm; default stop ${b.off.stop}, ${mm(b.off.slide)} mm`);
  if (!(b.on.stop > 0)) misses.push('20°: no stop');
  if (!(b.on.slide <= 0.001)) misses.push(`20° slide-back: ${b.on.slide} m`);
  assert.deepEqual(misses, []);
});

// ---- Bound 4 ---------------------------------------------------------------------------------------------------------

/** #351's stack of 10 or 3 × 3 × 3 pile on a fixed floor (Y up): every box's position at step 300. */
async function resting(device: GPUDevice, on: boolean, pile: boolean) {
  const world = await make(device, on, G, 32);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: MU });
    const boxes: Body[] = [];
    if (pile) for (let y = 0; y < 3; y++) for (let z = -1; z <= 1; z++) for (let x = -1; x <= 1; x++) boxes.push(world.addBox({ size: [1, 1, 1], position: [x * 1.02, 0.5 + y, z * 1.02], friction: MU })!);
    else for (let i = 0; i < 10; i++) boxes.push(world.addBox({ size: [1, 1, 1], position: [0, 0.5 + i, 0], friction: MU })!);
    for (let s = 1; s <= 300; s++) {
      world.step();
      if (s % 10 === 0) await world.read();
    }
    return boxes.map((b) => [...b.position]);
  } finally {
    world.destroy();
  }
}

gpuTest('stickByForce: the stack and the 3 × 3 × 3 pile end within 0.05 mm of the default at step 300 (bound 4)', async (device) => {
  const misses: string[] = [];
  for (const pile of [false, true]) {
    const on = await resting(device, true, pile), off = await resting(device, false, pile);
    const worst = Math.max(...on.map((p, i) => moved(p, off[i])));
    const name = pile ? 'pile 3 × 3 × 3' : 'stack of 10';
    console.log(`${name}: largest difference from the default at step 300 ${mm(worst)} mm`);
    if (!(worst <= 5e-5)) misses.push(`${name}: ${worst} m`);
  }
  assert.deepEqual(misses, []);
});

// ---- Bound 5 ---------------------------------------------------------------------------------------------------------

/** #364's 6° plane (μ 0.6, g 10) turned about z: a sphere and a capsule lying across the slope from rest, downhill after 300 steps. */
async function roll(device: GPUDevice, on: boolean) {
  const world = await make(device, on, 10);
  try {
    const th = (6 * Math.PI) / 180;
    const tilt: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
    const up = [-Math.sin(th), Math.cos(th), 0], down = [-Math.cos(th), -Math.sin(th), 0];
    world.addBox({ size: [40, 1, 40], position: up.map((u) => -0.5 * u) as [number, number, number], rotation: tilt, fixed: true, friction: 0.6 });
    const at = (h: number, z: number) => up.map((u, i) => u * h + (i === 2 ? z : 0)) as [number, number, number];
    const sphere = world.addSphere({ radius: 0.04, position: at(0.04, -2), density: 500, friction: 0.6 })!;
    // The capsule's axis (local y) across the slope (world z): a quarter turn about x, then the tilt
    const across: Quat = [Math.sin(Math.PI / 4), 0, 0, Math.cos(Math.PI / 4)];
    const q: Quat = [
      tilt[3] * across[0] + tilt[0] * across[3] + tilt[1] * across[2] - tilt[2] * across[1],
      tilt[3] * across[1] - tilt[0] * across[2] + tilt[1] * across[3] + tilt[2] * across[0],
      tilt[3] * across[2] + tilt[0] * across[1] - tilt[1] * across[0] + tilt[2] * across[3],
      tilt[3] * across[3] - tilt[0] * across[0] - tilt[1] * across[1] - tilt[2] * across[2],
    ];
    const capsule = world.addCapsule({ radius: 0.04, halfLength: 0.15, position: at(0.04, 2), rotation: q, density: 500, friction: 0.6 })!;
    await world.read();
    const s0 = [...sphere.position], c0 = [...capsule.position];
    for (let s = 1; s <= 300; s++) {
      world.step();
      if (s % 10 === 0) await world.read();
    }
    return { sphere: dot([0, 1, 2].map((i) => sphere.position[i] - s0[i]), down), capsule: dot([0, 1, 2].map((i) => capsule.position[i] - c0[i]), down) };
  } finally {
    world.destroy();
  }
}

gpuTest('stickByForce: a sphere and a cross-slope capsule roll within 0.1% of the default (bound 5)', async (device) => {
  const on = await roll(device, true), off = await roll(device, false);
  console.log(`6° roll, 300 steps: sphere ${mm(on.sphere)} mm (default ${mm(off.sphere)}, ${pct(on.sphere / off.sphere - 1)}), capsule ${mm(on.capsule)} mm (default ${mm(off.capsule)}, ${pct(on.capsule / off.capsule - 1)})`);
  const misses: string[] = [];
  if (!(off.sphere > 0.1 && off.capsule > 0.1)) misses.push(`the default does not roll: ${off.sphere}, ${off.capsule}`);
  if (!(Math.abs(on.sphere / off.sphere - 1) <= 0.001)) misses.push(`sphere ${on.sphere} against ${off.sphere}`);
  if (!(Math.abs(on.capsule / off.capsule - 1) <= 0.001)) misses.push(`capsule ${on.capsule} against ${off.capsule}`);
  assert.deepEqual(misses, []);
});
