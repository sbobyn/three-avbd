// World `frictionCombine` (STE-3288, src/avbd3d/gpu/wgsl-friction-combine.ts) on the GPU. Text checks:
// tests/friction-combine-variant.test.ts; the reference: tests/friction-combine-ref.test.ts.
//
// Bounds, stated before this file first ran (2026-12-10), World defaults (y up, g 9.81, 60 Hz):
//   - a 0.3 m box (μ 0.1) set at rest on a fixed 30° ramp (μ 0.4) slides in 1 s (60 steps) within 5 % of the
//     analytic ½ g (sin θ − μ cos θ) t², μ the rule's combine of 0.1 and 0.4 (multiply 0.04: 2.283 m, min 0.1:
//     2.028 m, geometric 0.2: 1.603 m, average 0.25: 1.390 m, max 0.4: 0.753 m; neighbours differ by 12 % or more);
//     on a box ramp (the narrowphase) and on a static mesh ramp (the geometry path);
//   - a World without the option and one with 'geometric' end bit for bit the same.
// Measured on an M4 Max (headless Dawn) only.

import assert from 'node:assert/strict';
import { combineFriction, FRICTION_COMBINE_RULES, type FrictionCombine } from '../src/avbd3d/ref/friction-combine.ts';
import { type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81, SIDE = 0.3, MU_BOX = 0.1, MU_RAMP = 0.4, THETA = (30 * Math.PI) / 180, T = 1;
const analyticSlide = (mu: number) => 0.5 * G * (Math.sin(THETA) - mu * Math.cos(THETA)) * T * T;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

async function slide(device: GPUDevice, rule: FrictionCombine | undefined) {
  const world = await World.create({ device, maxBodies: 8, ...(rule !== undefined ? { frictionCombine: rule } : {}) });
  // Turned -θ about z: the ramps fall along +x; n is their surface normal
  const q: Quat = [0, 0, Math.sin(-THETA / 2), Math.cos(-THETA / 2)];
  const down: Vec3 = [Math.cos(THETA), -Math.sin(THETA), 0], n: Vec3 = [Math.sin(THETA), Math.cos(THETA), 0];
  const at = (surface: Vec3, lift: number): Vec3 => [0, 1, 2].map((i) => surface[i] + n[i] * lift - down[i] * 5) as Vec3;
  // A box ramp at z = 0 (its top face through the origin) and a static mesh ramp at z = 6
  world.addBox({ size: [30, 1, 4], position: [-n[0] * 0.5, -n[1] * 0.5, 0], rotation: q, fixed: true, friction: MU_RAMP });
  world.addStaticMesh({ positions: [-15, 0, -2, -15, 0, 2, 15, 0, -2, 15, 0, 2], indices: [0, 1, 2, 2, 1, 3] }, { position: [0, 0, 6], rotation: q, friction: MU_RAMP });
  const onBox = world.addBox({ size: [SIDE, SIDE, SIDE], position: at([0, 0, 0], SIDE / 2), rotation: q, friction: MU_BOX })!;
  const onMesh = world.addBox({ size: [SIDE, SIDE, SIDE], position: at([0, 0, 6], SIDE / 2), rotation: q, friction: MU_BOX })!;
  const start = [dot(onBox.position, down), dot(onMesh.position, down)];
  for (let k = 0; k < 60 * T; k++) world.step();
  await world.read();
  const out = { box: dot(onBox.position, down) - start[0], mesh: dot(onMesh.position, down) - start[1], pose: [...onBox.position, ...onBox.rotation, ...onMesh.position, ...onMesh.rotation] };
  world.destroy();
  return out;
}

gpuTest('frictionCombine: a box slides down a 30° ramp with mismatched μ the analytic distance for each rule (within 5 %), on a box and on a mesh', async (device) => {
  const base = await slide(device, undefined);
  const geometric = await slide(device, 'geometric');
  assert.ok(base.pose.every((v, i) => Object.is(v, geometric.pose[i])), "no option and 'geometric' end bit for bit the same");
  const lines: string[] = [];
  const failures: string[] = [];
  for (const rule of FRICTION_COMBINE_RULES) {
    const mu = combineFriction(rule, MU_BOX, MU_RAMP), want = analyticSlide(mu);
    const got = rule === 'geometric' ? geometric : await slide(device, rule);
    const err = (d: number) => d / want - 1;
    lines.push(`${rule} μ ${mu.toFixed(3)}: box ramp ${got.box.toFixed(4)} m (${(err(got.box) * 100).toFixed(2)} %), mesh ramp ${got.mesh.toFixed(4)} m (${(err(got.mesh) * 100).toFixed(2)} %), analytic ${want.toFixed(4)}`);
    if (!(Math.abs(err(got.box)) <= 0.05)) failures.push(`${rule} on the box ramp: ${got.box} m`);
    if (!(Math.abs(err(got.mesh)) <= 0.05)) failures.push(`${rule} on the mesh ramp: ${got.mesh} m`);
  }
  console.log(`GPU, 30° slide in 1 s: ${lines.join('; ')}`);
  assert.deepEqual(failures, [], `analytic within 5 %, μ ${MU_BOX} on ${MU_RAMP}`);
});
