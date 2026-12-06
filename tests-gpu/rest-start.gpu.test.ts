// World `startAtRest` (2026-12-06, STE-3773; src/avbd3d/gpu/wgsl-rest-start.ts; docs/FINDINGS.md 2026-12-06 "Start at
// rest holds a soft body up", docs/API.md "Start at rest"): true (the default) starts every slow dynamic body and
// particle from its step-start position, 'rigid' rigid bodies only, false nothing. Headless on Dawn, M4 Max only;
// the World API alone (no `world.solver`).
//
// Bounds, stated and committed 2026-12-06 before this test first ran, after scripts/rest-start.ts' `fall` and `beam`
// parts had been read (so these were known: the cantilever's tip over 5 to 6 s 430.1 mm with 'rigid' and with false,
// 62.1 mm with true, deepest 785.1 mm; the 1e5 Pa cube's drop at 0.5 s 0.9926 of ½gt² with 'rigid', 0.8867 with true;
// the cloth sheet's 1.0162 in every mode). A missed bound is recorded here with its date, never moved.
//   1. The NeDO cantilever at 100:1 (examples/nedo-beams-scene.ts, its settings, 6 s, read every 0.25 s) with
//      'rigid' and with false: tip deflection averaged over the reads from 5 to 6 s within 15% of the CPU
//      reference's rest (REFERENCE.stiffness[100], 444.36 mm), at no read more than twice it, and the two modes'
//      averages within 1% of each other (there is no rigid body in the scene).
//   2. The same with true (the default): under 25% of the reference. This is the defect, pinned so that a change of
//      the default shows here.
//   3. A jelly-pour cube (E 1e5 Pa, 64 particles, dt 1/120, 10 iterations) released from rest with nothing near: its
//      centre's drop at 0.5 s within 3% of ½gt² with 'rigid'; under 95% of it with true (the defect again).
//   4. A cloth sheet (32 × 32, addCloth's defaults) released the same way: its drop at 0.5 s with 'rigid' within
//      0.5% of its drop with true (cloth's rows ramp from soft, so the rule does not hold it).
//   5. Rigid bodies keep the rule: a stack of six boxes on a floor, 240 steps, every box's position with 'rigid'
//      within 1e-6 m of the default World's.
// Recorded, not bounded: whether 1's two modes and 5's two Worlds agree to the bit.
//
// First run (2026-12-06): all held. Cantilever 430.12 mm with 'rigid' and with false (to the bit; deepest 785.1),
// 62.10 mm with true. Cube 0.9926 with 'rigid', 0.8867 with true; sheet 1.0162 with both. Stack: difference 0 m.

import assert from 'node:assert/strict';
import * as THREE from 'three';
import { JELLY, LATTICE, RADIUS } from '../examples/jelly-pour-scene.ts';
import { buildNedoBeams, deflectionOf, REFERENCE, worldOptions } from '../examples/nedo-beams-scene.ts';
import { type ParticleSet, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type Mode = true | 'rigid' | false;

async function cantilever(device: GPUDevice, mode: Mode) {
  const world = await World.create({ device, ...worldOptions(1, { startAtRest: mode }) });
  try {
    const { stiffness } = buildNedoBeams(world, 1, 100).pairs[0];
    const perRead = Math.round(0.25 / world.dt);
    let late = 0, deepest = -Infinity;
    for (let read = 1; read <= 24; read++) {
      for (let k = 0; k < perRead; k++) world.step();
      await world.read();
      const deflection = deflectionOf(stiffness);
      deepest = Math.max(deepest, deflection);
      if (read > 20) late += deflection / 4;
    }
    if (world.error) throw world.error;
    console.log(`startAtRest ${mode}: cantilever tip ${(1e3 * late).toFixed(2)} mm over 5–6 s (reference ${(1e3 * REFERENCE.stiffness[100]).toFixed(2)}), deepest ${(1e3 * deepest).toFixed(1)} mm`);
    return { late, deepest };
  } finally {
    world.destroy();
  }
}

/** The mean height of `set`'s particles as last read. */
function height(set: ParticleSet): number {
  const p = set.positions;
  let y = 0;
  for (let i = 1; i < p.length; i += 3) y += p[i];
  return y / set.count;
}

/** A body released from rest 20 m up: its centre's drop after 0.5 s over ½gt². */
async function drop(device: GPUDevice, mode: Mode, make: (world: World) => ParticleSet) {
  const world = await World.create({ device, maxBodies: 2, maxParticles: 1024, dt: 1 / 120, iterations: 10, startAtRest: mode });
  try {
    const set = make(world);
    await world.read();
    const start = height(set);
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    if (world.error) throw world.error;
    return (start - height(set)) / (0.5 * 9.81 * 0.25);
  } finally {
    world.destroy();
  }
}
function cube(world: World): ParticleSet {
  const positions = Float64Array.from(LATTICE.positions, (v, q) => v + (q % 3 === 1 ? 20 : 0));
  const masses = new Float64Array(positions.length / 3).fill((JELLY.density * JELLY.side ** 3) / (positions.length / 3));
  const set = world.addParticles({ positions, masses, radius: RADIUS })!;
  world.addTets(set, LATTICE.tets, { youngs: JELLY.youngs, poisson: JELLY.poisson });
  return set;
}
const sheet = (world: World): ParticleSet =>
  world.addCloth(new THREE.PlaneGeometry(1, 1, 31, 31), { matrix: new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(0, 20, 0), density: 0.2 })!.set;

gpuTest("startAtRest 'rigid' and false: the NeDO cantilever hangs where the reference rests; true holds it up", async (device) => {
  const reference = REFERENCE.stiffness[100];
  const rigid = await cantilever(device, 'rigid');
  const off = await cantilever(device, false);
  const on = await cantilever(device, true);
  for (const [name, r] of [['rigid', rigid], ['false', off]] as const) {
    assert.ok(Math.abs(r.late - reference) <= 0.15 * reference, `1: ${name}: tip ${r.late} m against the reference's ${reference}`);
    assert.ok(r.deepest <= 2 * reference, `1: ${name}: deepest ${r.deepest} m, over twice the reference's ${reference}`);
  }
  assert.ok(Math.abs(rigid.late - off.late) <= 0.01 * off.late, `1: 'rigid' ${rigid.late} m against false ${off.late}`);
  console.log(`'rigid' and false ${rigid.late === off.late && rigid.deepest === off.deepest ? 'agree to the bit' : 'differ in the last bits'}`);
  assert.ok(on.late < 0.25 * reference, `2: true: tip ${on.late} m, not under a quarter of the reference's ${reference}`);
});

gpuTest("startAtRest 'rigid': a soft cube released from rest falls as gravity says; cloth falls the same either way", async (device) => {
  const cubeRigid = await drop(device, 'rigid', cube);
  const cubeOn = await drop(device, true, cube);
  const sheetRigid = await drop(device, 'rigid', sheet);
  const sheetOn = await drop(device, true, sheet);
  console.log(`drop at 0.5 s over ½gt²: cube 'rigid' ${cubeRigid.toFixed(4)}, true ${cubeOn.toFixed(4)}; cloth sheet 'rigid' ${sheetRigid.toFixed(4)}, true ${sheetOn.toFixed(4)}`);
  assert.ok(Math.abs(cubeRigid - 1) <= 0.03, `3: cube with 'rigid': ${cubeRigid}`);
  assert.ok(cubeOn < 0.95, `3: cube with true: ${cubeOn}`);
  assert.ok(Math.abs(sheetRigid - sheetOn) <= 0.005 * sheetOn, `4: sheet 'rigid' ${sheetRigid} against true ${sheetOn}`);
});

gpuTest("startAtRest 'rigid': a rigid stack steps as the default World's", async (device) => {
  const stack = async (mode: Mode) => {
    const world = await World.create({ device, maxBodies: 8, ...(mode === true ? {} : { startAtRest: mode }) });
    try {
      world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
      const boxes = Array.from({ length: 6 }, (_, k) => world.addBox({ size: [0.5, 0.5, 0.5], position: [0.01 * k, 0.25 + 0.5 * k, 0] })!);
      for (let k = 0; k < 240; k++) world.step();
      await world.read();
      if (world.error) throw world.error;
      return boxes.map((b) => [...b.position]);
    } finally {
      world.destroy();
    }
  };
  const base = await stack(true);
  const rigid = await stack('rigid');
  let worst = 0;
  base.forEach((p, i) => { worst = Math.max(worst, Math.hypot(p[0] - rigid[i][0], p[1] - rigid[i][1], p[2] - rigid[i][2])); });
  console.log(`rigid stack: 'rigid' against the default, largest difference ${worst.toExponential(2)} m`);
  assert.ok(Number.isFinite(worst) && worst <= 1e-6, `5: ${worst} m`);
});
