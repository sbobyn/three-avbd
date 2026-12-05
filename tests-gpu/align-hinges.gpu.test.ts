// Aligned hinges on the GPU (2026-12-04, STE-3745; docs/FINDINGS.md "Aligned hinges"): joints.alignHinges against the
// reference's Solver.alignHinges (tests/align-hinges.test.ts) on a rod hinged to a static block and started flipped,
// its hinge axis turned 175-178° off the block's. By default the off-axis rows hold it flipped; with the option they
// bring it back to aligned.

import assert from 'node:assert/strict';
import { B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const xTurn = (a: number): number[] => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];
const deg = (r: number): number => (r * 180) / Math.PI;

/** The reference's 1 m rod hinged about y to a static block (gravity -z), released level, turned `start` rad about its length. */
function flippedRod(start: number, align: boolean): Solver {
  const ref = new Solver();
  ref.alignHinges = align;
  const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const rod = new Rigid(ref, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
  new Hinge(ref, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
  rod.positionAng.set(xTurn(start));
  return ref;
}

/** A solver seeded from `ref` with the reference's exact rules and order (as tests-gpu/hinge.gpu.test.ts). */
function seeded(device: GPUDevice, ref: Solver, align: boolean): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(align ? { joints: { alignHinges: true } } : {}) });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** The rod's (body 1's) pose on the GPU: position and rotation. */
async function rodPose(gpu: GpuSolver3D): Promise<number[]> {
  const bodies = await gpu.readBodies();
  const o = gpu.gpuIndex(1) * BODY_FLOATS;
  return [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
}

/** Its swing (rad): the angle between its hinge axis (its y) and the block's (y). */
function swing(q: ArrayLike<number>): number {
  const [x, z] = [q[0], q[2]];
  return Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (x * x + z * z))));
}

gpuTest('aligned hinges: a seeded step of a flipped rod matches the reference with the option on', async (device) => {
  // Bound: as tests-gpu/hinge.gpu.test.ts, under 2e-5 in position and quaternion, at frames 0, 20 and 60
  for (const start of [175, 178]) {
    const ref = flippedRod((start * Math.PI) / 180, true);
    let frame = 0;
    let worst = 0;
    for (const at of [0, 20, 60]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref, true);
      gpu.step();
      ref.step();
      frame++;
      const got = await rodPose(gpu);
      const want = [...ref.bodies[1].positionLin, ...ref.bodies[1].positionAng];
      const d = Math.max(...want.map((v, k) => Math.abs(got[k] - v)));
      worst = Math.max(worst, d);
      assert.ok(d < 2e-5, `from ${start}° frame ${at}: pose diff ${d}`);
      gpu.destroy();
    }
    console.log(`flipped ${start}°: pose ${worst.toExponential(2)}; swing at frame 61 ${deg(swing(ref.bodies[1].positionAng)).toFixed(2)}°`);
  }
});

gpuTest('aligned hinges: a rod started flipped stays flipped by default and comes back to aligned with the option (GPU)', async (device) => {
  // Bound (stated before measuring): from 175° and 178°, within 5° of aligned by step 300; the default stays past 170°
  for (const start of [175, 178]) {
    const out: string[] = [];
    for (const align of [false, true]) {
      const gpu = seeded(device, flippedRod((start * Math.PI) / 180, align), align);
      for (let s = 0; s < 300; s++) gpu.step();
      const s = swing((await rodPose(gpu)).slice(3));
      gpu.destroy();
      out.push(`${align ? 'alignHinges' : 'default'} ${deg(s).toFixed(2)}°`);
      if (align) assert.ok(s < (5 * Math.PI) / 180, `alignHinges from ${start}°: ${deg(s)}°`);
      else assert.ok(s > (170 * Math.PI) / 180, `default from ${start}°: ${deg(s)}°`);
    }
    console.log(`flipped ${start}°, step 300: ${out.join(', ')}`);
  }
});
