// STE-3700: a body that starts with a gap above a surface sinks to rest at millimetres a second. At the origin, default
// parameters, one box, one sphere and one lying capsule on a box floor, a static mesh and a heightfield, against the
// CPU reference (../src/avbd3d/ref) and the GPU seeded from the same reference scene (docs/FINDINGS.md "A body resting
// with a gap", 2026-12-04).
//
// What it is: the method's contact margin, in the reference too. A contact row is C = (1 − α) C0 + J Δx (Eq. 18),
// with C0 the step-start separation plus COLLISION_MARGIN (0.01 m, the demo's and GpuParams3D.contactMargin's
// default). A body at rest needs C = 0, so it rests a margin deep; and C0 enters at (1 − α), so a step closes (1 − α)
// of what is left of the margin. A body that arrives touching sinks (1 − α) margin / dt = 6 mm/s at α 0.99 and 60 Hz,
// and its depth after n steps in contact is margin (1 − αⁿ): 2.6 mm at 0.5 s, 6.3 mm at 1.67 s, 9.5 mm at 5 s.
// Bounds were stated from that model after a first scratch measurement (the reference and the GPU from it agreed to
// 1 µm; the issue's 3 mm/s is this sink about a second after touching):
// - The reference and the GPU seeded from it, a 5 cm drop: every step within 0.05 mm of each other; at 5 s within
//   0.6 mm of a margin deep, never deeper, and still sinking.
// - World (y up, public defaults), placed 0.1 mm deep, every shape on each floor: every step within 0.05 mm of
//   −margin + (margin − 0.1 mm) αⁿ. First stated placed exactly touching (box and sphere): a sphere on the static mesh
//   found no contact at a zero gap and fell one step first (2.7 mm, g dt²), as a lying capsule does on every floor;
//   a zero gap is a tie in the detection, not the behaviour here, so they start 0.1 mm into the margin.
// - Placed a margin deep, every shape on every floor stays within 0.01 mm of it for 5 s: that is the rest.
// - The issue's scene (a sphere 5 cm above a heightfield): at every step within 0.01 mm of the same drop on a box floor.

import assert from 'node:assert/strict';
import { B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, World } from '../src/lib/index.ts';
import { heightfieldTriangles, prepareHeightfield } from '../src/queries/heightfield.ts';
import { gpuTest } from './device.ts';

const STEPS = 300;
const MARGIN = 0.01;
type Shape = 'box' | 'sphere' | 'capsule';
type Floor = 'box' | 'mesh' | 'heightfield';
const SHAPES: Shape[] = ['box', 'sphere', 'capsule'];
const FLOORS: Floor[] = ['box', 'mesh', 'heightfield'];
/** Each shape's lowest point under its centre (m). */
const HALF: Record<Shape, number> = { box: 0.2, sphere: 0.2, capsule: 0.1 };

/** The reference scene (z up): a fixed floor with its top at 0, and the shape with its lowest point `gap` above it. */
function refScene(shape: Shape, gap: number) {
  const solver = new Solver();
  new Rigid(solver, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const z = HALF[shape] + gap;
  const body = shape === 'box' ? new Rigid(solver, [0.4, 0.4, 0.4], 1, 0.5, [0, 0, z]) : shape === 'sphere' ? new Capsule(solver, 0.2, 0, 1, 0.5, [0, 0, z]) : new Capsule(solver, 0.1, 0.2, 1, 0.5, [0, 0, z]);
  return { solver, body };
}

/** The lowest point's height every step, `STEPS` steps: the reference, and the GPU seeded from it. */
async function refAndGpu(device: GPUDevice, shape: Shape, gap: number) {
  const ref = refScene(shape, gap);
  const cpu: number[] = [];
  for (let k = 0; k < STEPS; k++) {
    ref.solver.step();
    cpu.push(ref.body.positionLin[2] - HALF[shape]);
  }
  const seeded = refScene(shape, gap);
  const gpu = new GpuSolver3D(device, seeded.solver, {});
  const gpuGaps: number[] = [];
  try {
    for (let k = 0; k < STEPS; k++) {
      gpu.step();
      const bodies = await gpu.readBodies();
      gpuGaps.push(bodies[gpu.gpuIndex(1) * BODY_FLOATS + B_POS + 2] - HALF[shape]);
    }
  } finally {
    gpu.destroy();
  }
  return { cpu, gpu: gpuGaps };
}

/** A World (y up, defaults) with `floor` (top at 0) and the shape `gap` above it; its lowest point every step. */
async function world(device: GPUDevice, floor: Floor, shape: Shape, gap: number) {
  const w = await World.create({ device, maxBodies: 8 });
  try {
    const flat = { heights: new Array(17 * 17).fill(0), rows: 17, columns: 17, size: [8, 8] as [number, number] };
    if (floor === 'box') w.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    else if (floor === 'mesh') w.addStaticMesh(heightfieldTriangles(prepareHeightfield(flat)));
    else w.addHeightfield(flat);
    // Off the heightfield's vertices and the mesh's edges
    const position: [number, number, number] = [0.1, HALF[shape] + gap, 0.1];
    let body: Body;
    if (shape === 'box') body = w.addBox({ size: [0.4, 0.4, 0.4], position })!;
    else if (shape === 'sphere') body = w.addSphere({ radius: 0.2, position })!;
    else body = w.addCapsule({ radius: 0.1, halfLength: 0.2, position, rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] })!;
    const gaps: number[] = [];
    for (let k = 0; k < STEPS; k++) {
      w.step();
      await w.read();
      gaps.push(body.position[1] - HALF[shape]);
    }
    return { gaps, alpha: w.solver.params.alpha, margin: w.solver.params.contactMargin };
  } finally {
    w.destroy();
  }
}

const mm = (x: number) => (1e3 * x).toFixed(3);

gpuTest('resting gap: the reference and the GPU from it sink through the contact margin alike, to a margin deep', async (device) => {
  for (const shape of SHAPES) {
    const { cpu, gpu } = await refAndGpu(device, shape, 0.05);
    const diff = Math.max(...cpu.map((g, k) => Math.abs(g - gpu[k])));
    const at = (s: number, a: number[]) => a[Math.round(s * 60) - 1];
    console.log(`resting gap, ${shape} dropped 5 cm: reference ${[0.5, 1, 2, 5].map((s) => mm(at(s, cpu))).join(' / ')} mm at 0.5 / 1 / 2 / 5 s, GPU ${[0.5, 1, 2, 5].map((s) => mm(at(s, gpu))).join(' / ')}; largest difference ${(1e6 * diff).toFixed(1)} µm`);
    assert.ok(diff <= 5e-5, `${shape}: GPU against the reference ${diff}`);
    for (const g of [cpu, gpu]) {
      const end = g[STEPS - 1];
      assert.ok(end > -MARGIN && end < -MARGIN + 6e-4, `${shape}: at 5 s ${end}`);
      assert.ok(g[STEPS - 1] < g[STEPS - 31], `${shape}: still sinking at 5 s`);
      assert.ok(Math.min(...g) >= -MARGIN - 1e-5, `${shape}: never deeper than the margin`);
    }
  }
});

gpuTest('resting gap: a body placed in contact sinks (1 − α) of the rest of the margin a step, on a box floor, a static mesh and a heightfield', async (device) => {
  const start = -1e-4;
  for (const floor of FLOORS) {
    for (const shape of SHAPES) {
      const { gaps, alpha, margin } = await world(device, floor, shape, start);
      assert.equal(margin, MARGIN);
      let worst = 0;
      gaps.forEach((g, k) => (worst = Math.max(worst, Math.abs(g - (-margin + (margin + start) * alpha ** (k + 1))))));
      console.log(`resting gap, ${shape} placed 0.1 mm deep on ${floor}: ${mm(gaps[0])} mm after a step (sinking ${(1e3 * (start - gaps[0]) * 60).toFixed(2)} mm/s), ${mm(gaps[29])} at 0.5 s, ${mm(gaps[59])} at 1 s, ${mm(gaps[STEPS - 1])} at 5 s; largest difference from the model ${(1e6 * worst).toFixed(1)} µm`);
      assert.ok(worst <= 5e-5, `${shape} on ${floor}: ${worst} from the model`);
    }
  }
});

gpuTest('resting gap: placed a margin deep, every shape rests there on every floor; the issue\'s sphere drops onto a heightfield as onto a box', async (device) => {
  for (const floor of FLOORS) {
    for (const shape of SHAPES) {
      const { gaps } = await world(device, floor, shape, -MARGIN);
      const off = Math.max(...gaps.map((g) => Math.abs(g + MARGIN)));
      assert.ok(off <= 1e-5, `${shape} on ${floor}, placed a margin deep: ${off} from it`);
    }
  }
  const box = await world(device, 'box', 'sphere', 0.05);
  const field = await world(device, 'heightfield', 'sphere', 0.05);
  const diff = Math.max(...box.gaps.map((g, k) => Math.abs(g - field.gaps[k])));
  console.log(`resting gap, sphere dropped 5 cm: on a heightfield ${mm(field.gaps[59])} / ${mm(field.gaps[STEPS - 1])} mm at 1 / 5 s, on a box ${mm(box.gaps[59])} / ${mm(box.gaps[STEPS - 1])}; largest difference ${(1e6 * diff).toFixed(1)} µm`);
  assert.ok(diff <= 1e-5, `heightfield against box ${diff}`);
});
