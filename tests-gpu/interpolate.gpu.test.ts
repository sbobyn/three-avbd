// Drawing between steps on a real World (STE-3757, 2026-12-05; src/lib/interpolate.ts, docs/API.md "Drawing between
// steps"): World.create({ interpolate: true }), world.alpha, the step-start pose of a record written between steps,
// the record flags BodyMesh holds a body still on, and BodyMesh's nodes. Headless Dawn; BodyMesh is built on a stub
// renderer (as tests-gpu/compound-draw.gpu.test.ts) and its shader is not run: nothing here is a render check.
//
// Bounds, stated before the first run (the STE-3757 design reply and the lead's additions, 2026-12-05):
//   Accumulator, dt 1/30: alpha is 1 before any update; update(1/60) runs 0 steps and leaves alpha 0.5 (within 1e-12);
//     a second update(1/60) runs 1 step and leaves 0; with maxSubsteps 4, update(1) runs 4 and leaves 1; step() leaves 1.
//   Added between steps, with the option: a box's, a sphere's, a capsule's and a compound's records hold their pose as
//     their step-start pose (initialPos.xyz, initialRot) bit for bit before any step; without it the origin and the
//     identity, as before.
//   The physics is the option's own only in drawing: a pile (boxes, a sphere, a capsule, a compound, a welded pair, a
//     box added half way) stepped 90 times with and without it has every body's pose, velocities and step-start pose
//     the same bit for bit.
//   Re-enabled (read first: World.setEnabled marks the body cold and lifecycle-dirty, world.ts setEnabled, and never
//     runs BodyReset, which only Body.reset requests): before its next step its record holds the cold flag (4), not
//     the disabled one, and a step-start pose from before it was disabled that differs from its pose; blendPose on the
//     record gives its pose now at alpha 0.5. After one step the flags are 0 and the blend at 0.5 is not its pose now.
//   Disabled: its record holds the disabled flag (2) after the flush and after steps while disabled; blendPose gives
//     its pose now at alpha 0 and 0.5.
//   Teleported (Body.set position and rotation): after the flush, the step-start pose is the new pose bit for bit.
//   Compound parts follow the blended pose (read first: BodyMesh places whole bodies and compound parts with one
//     `place` from one pose): with the option, a box mesh's and a capsule mesh's position and normal nodes reach the
//     nodes blendPoseNode made (pose and turn); without it they reach none. The mesh copies world.alpha before a draw.
//   describe() of the same World with and without the option is the same document (the option is not in a scene).

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { B_ANGVEL, B_INITIAL_POS, B_INITIAL_ROT, B_POS, B_ROT, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { blendPose, BLENDED } from '../src/lib/interpolate.ts';
import { BodyMesh, type Body, World } from '../src/lib/index.ts';
import { axisAngle, L_PARTS } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const load = (path: string) => import(`three/src/renderers/${path}.js`);

async function stubRenderer(device: GPUDevice): Promise<THREE.WebGPURenderer> {
  const [{ default: Backend }, { default: Attributes }, { default: Info }] = await Promise.all([load('webgpu/WebGPUBackend'), load('common/Attributes'), load('common/Info')]);
  const backend = new Backend();
  backend.device = device;
  const info = new Info();
  return { init: async () => {}, backend, _attributes: new Attributes(backend, info), info } as unknown as THREE.WebGPURenderer;
}

/** A body's record as the GPU holds it now. */
async function record(world: World, body: Body): Promise<Float32Array> {
  const all = await world.solver.readBodies();
  return all.slice(body.index * BODY_FLOATS, (body.index + 1) * BODY_FLOATS);
}

const sub = (r: Float32Array, at: number, n: number) => [...r.subarray(at, at + n)];
/** blendPose on a record at alpha. */
const blendRecord = (r: Float32Array, alpha: number) =>
  blendPose(r.subarray(B_INITIAL_POS, B_INITIAL_POS + 3), r.subarray(B_INITIAL_ROT, B_INITIAL_ROT + 4), r[B_INITIAL_POS + 3], r.subarray(B_POS, B_POS + 3), r.subarray(B_ROT, B_ROT + 4), alpha);

gpuTest('interpolate: world.alpha is the share of a step update carried over, and 1 after step', async (device) => {
  const world = await World.create({ device, maxBodies: 4, dt: 1 / 30, interpolate: true });
  try {
    world.addBox({ size: [1, 1, 1], position: [0, 2, 0] });
    assert.equal(world.alpha, 1, 'before any update');
    assert.equal(world.update(1 / 60), 0, 'half a step: no step');
    assert.ok(Math.abs(world.alpha - 0.5) <= 1e-12, `half a step: alpha ${world.alpha}`);
    assert.equal(world.update(1 / 60), 1, 'the other half: one step');
    assert.ok(Math.abs(world.alpha) <= 1e-12, `alpha ${world.alpha}`);
    world.maxSubsteps = 4;
    assert.equal(world.update(1), 4, 'capped at maxSubsteps');
    assert.equal(world.alpha, 1, 'capped: the rest dropped, alpha 1');
    world.update(1 / 60);
    world.step();
    assert.equal(world.alpha, 1, 'after step');
  } finally {
    world.destroy();
  }
});

gpuTest('interpolate: a record written between steps starts at its own pose (box, sphere, capsule, compound); without the option at the origin', async (device) => {
  for (const interpolate of [true, false]) {
    const world = await World.create({ device, maxBodies: 8, interpolate });
    try {
      const rotation = axisAngle([1, 2, 3], 0.7);
      const bodies = [
        world.addBox({ size: [1, 0.5, 2], position: [1, 2, 3], rotation })!,
        world.addSphere({ radius: 0.4, position: [-2, 1, 0.5] })!,
        world.addCapsule({ radius: 0.2, halfLength: 0.5, position: [0, 4, -1], rotation })!,
        world.addCompound({ parts: L_PARTS, position: [3, 2, -2], rotation, density: 400 })!,
      ];
      world.flushCommands();
      for (const b of bodies) {
        const r = await record(world, b);
        if (interpolate) {
          assert.deepEqual(sub(r, B_INITIAL_POS, 3), sub(r, B_POS, 3), `${b.shape}: step-start position`);
          assert.deepEqual(sub(r, B_INITIAL_ROT, 4), sub(r, B_ROT, 4), `${b.shape}: step-start rotation`);
        } else {
          assert.deepEqual(sub(r, B_INITIAL_POS, 3), [0, 0, 0], `${b.shape}: the origin, as before`);
          assert.deepEqual(sub(r, B_INITIAL_ROT, 4), [0, 0, 0, 1], `${b.shape}: the identity, as before`);
        }
      }
    } finally {
      world.destroy();
    }
  }
});

gpuTest('interpolate: the physics is the same bit for bit with and without the option', async (device) => {
  const run = async (interpolate: boolean): Promise<number[][]> => {
    const world = await World.create({ device, maxBodies: 32, interpolate });
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      const bodies: Body[] = [];
      for (let k = 0; k < 5; k++) bodies.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [k * 0.3 - 0.6, 1 + k * 0.6, 0], rotation: axisAngle([1, k, 2], 0.3 * k), angularVelocity: [k, 1, 0] })!);
      bodies.push(world.addSphere({ radius: 0.3, position: [1.5, 2, 0.4], velocity: [-1, 0, 0] })!);
      bodies.push(world.addCapsule({ radius: 0.15, halfLength: 0.4, position: [-1.5, 2.5, 0], rotation: axisAngle([0, 0, 1], 1) })!);
      bodies.push(world.addCompound({ parts: L_PARTS, position: [0, 4, 1.5], rotation: axisAngle([1, 1, 0], 0.5), density: 400 })!);
      const a = world.addBox({ size: [0.4, 0.4, 0.4], position: [3, 1, 0], fixed: true })!;
      const b = world.addBox({ size: [1, 0.2, 0.2], position: [3.7, 1, 0] })!;
      world.addJoint(a, b, { type: 'fixed', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0] });
      bodies.push(b);
      for (let s = 0; s < 90; s++) {
        if (s === 45) bodies.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 5, -1], rotation: axisAngle([0, 1, 0], 0.4) })!);
        world.step();
      }
      const all = await world.solver.readBodies();
      return bodies.map((body) => {
        const o = body.index * BODY_FLOATS;
        return [B_POS, B_ROT, B_VEL, B_ANGVEL, B_INITIAL_POS, B_INITIAL_ROT].flatMap((at) => [...all.subarray(o + at, o + at + 4)]);
      });
    } finally {
      world.destroy();
    }
  };
  assert.deepEqual(await run(true), await run(false));
});

gpuTest('interpolate: a re-enabled body is held at its pose until its next step; a disabled one always; a teleported one starts there', async (device) => {
  const world = await World.create({ device, maxBodies: 8, interpolate: true });
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const body = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 3, 0], velocity: [2, 0, 0], angularVelocity: [0, 3, 0] })!;
    for (let s = 0; s < 20; s++) world.step();
    // Disabled
    body.setEnabled(false);
    world.flushCommands();
    let r = await record(world, body);
    const disabled = [r[B_INITIAL_POS + 3]];
    assert.ok((r[B_INITIAL_POS + 3] & 2) !== 0, `disabled: flags ${r[B_INITIAL_POS + 3]}`);
    for (const alpha of [0, 0.5]) assert.deepEqual(blendRecord(r, alpha).position, sub(r, B_POS, 3), `disabled, α ${alpha}`);
    for (let s = 0; s < 5; s++) world.step();
    r = await record(world, body);
    disabled.push(r[B_INITIAL_POS + 3]);
    assert.ok((r[B_INITIAL_POS + 3] & 2) !== 0, `disabled, after steps: flags ${r[B_INITIAL_POS + 3]}`);
    for (const alpha of [0, 0.5]) assert.deepEqual(blendRecord(r, alpha).position, sub(r, B_POS, 3), `disabled after steps, α ${alpha}`);
    // Re-enabled, before its next step
    body.setEnabled(true);
    world.flushCommands();
    r = await record(world, body);
    const flags = r[B_INITIAL_POS + 3];
    assert.ok((flags & 4) !== 0 && (flags & 2) === 0, `re-enabled: flags ${flags}`);
    const stale = Math.hypot(...[0, 1, 2].map((k) => r[B_INITIAL_POS + k] - r[B_POS + k]));
    assert.ok(stale > 0, 're-enabled: the step-start pose is from before it was disabled');
    assert.deepEqual(blendRecord(r, 0.5).position, sub(r, B_POS, 3), 're-enabled: drawn at its pose');
    world.step();
    r = await record(world, body);
    assert.equal(r[B_INITIAL_POS + 3], 0, 'after a step: no flags');
    const moved = Math.hypot(...[0, 1, 2].map((k) => blendRecord(r, 0.5).position[k] - r[B_POS + k]));
    assert.ok(moved > 0, 'after a step: blended again');
    // Teleported
    body.set({ position: [5, 2, 1], rotation: axisAngle([0, 0, 1], 0.9) });
    world.flushCommands();
    r = await record(world, body);
    assert.deepEqual(sub(r, B_INITIAL_POS, 3), sub(r, B_POS, 3), 'teleported: position');
    assert.deepEqual(sub(r, B_INITIAL_ROT, 4), sub(r, B_ROT, 4), 'teleported: rotation');
    console.log(`interpolate: disabled flags ${disabled.join(', ')}; re-enabled flags ${flags}, its stale step-start ${stale.toFixed(4)} m from its pose; after a step the blend at 0.5 is ${moved.toFixed(4)} m from it`);
  } finally {
    world.destroy();
  }
});

gpuTest('interpolate: BodyMesh places whole bodies and compound parts from the blended pose, and copies world.alpha before a draw', async (device) => {
  const reaches = (root: THREE.Node | null | undefined): number => {
    let found = 0;
    root?.traverse((node: THREE.Node) => {
      if (BLENDED.has(node)) found++;
    });
    return found;
  };
  const counts: string[] = [];
  for (const interpolate of [true, false]) {
    const world = await World.create({ renderer: await stubRenderer(device), maxBodies: 8, dt: 1 / 30, interpolate });
    try {
      world.addBox({ size: [1, 1, 1], position: [0, 2, 0] });
      world.addCapsule({ radius: 0.2, halfLength: 0.5, position: [2, 2, 0] });
      world.addCompound({ parts: L_PARTS, position: [-2, 2, 0], density: 400 });
      for (const bodies of ['box', 'capsule'] as const) {
        const mesh = new BodyMesh(world, { bodies });
        const pos = reaches(mesh.material.positionNode), normal = reaches(mesh.material.normalNode);
        counts.push(`${interpolate ? 'with' : 'without'}, ${bodies}: position ${pos}, normal ${normal}`);
        if (interpolate) {
          assert.ok(pos >= 2, `${bodies}: the position node reaches the blended pose and turn (${pos})`);
          assert.ok(normal >= 1, `${bodies}: the normal node reaches the blended turn (${normal})`);
        } else {
          assert.equal(pos + normal, 0, `${bodies}: without the option, no blend`);
        }
        world.update(1 / 60);
        mesh.onBeforeRender();
        const alpha = (mesh as unknown as { alpha: { value: number } }).alpha.value;
        assert.equal(alpha, interpolate ? world.alpha : 1, `${bodies}: the mesh's alpha`);
        mesh.geometry.dispose();
      }
    } finally {
      world.destroy();
    }
  }
  console.log(`interpolate, BodyMesh nodes reaching the blend: ${counts.join('; ')}`);
});

gpuTest('interpolate: describe() is the same document with and without the option', async (device) => {
  const spec = async (interpolate: boolean) => {
    const world = await World.create({ device, maxBodies: 8, interpolate });
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      world.addBox({ size: [1, 1, 1], position: [0, 2, 0], rotation: axisAngle([1, 0, 0], 0.3) });
      world.addSphere({ radius: 0.5, position: [2, 2, 0] });
      return world.describe();
    } finally {
      world.destroy();
    }
  };
  assert.deepEqual(await spec(true), await spec(false));
});
