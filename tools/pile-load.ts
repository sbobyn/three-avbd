// STE-4519. Independent geometric measurements on every step of G7 Q2.
// Read the original body slots in batches. No result goes back into the solve.
import { C_CLASHES, C_OVERFLOW } from '../src/core/gpu-layout.ts';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { contactQuality } from '../src/comparison/contact-quality.ts';
import { quality, STATE_SIZE } from '../src/comparison/quality.ts';
import { specFromScene } from '../src/comparison/scenes.ts';
import { toReference3D } from '../src/scene/reference3d.ts';
import { declaredOptions } from './qualification-core.ts';
import { loadScene, loadWindow, matchedDepth, STEPS, type Witness } from './stability-core.ts';
import { validateState } from './stability-run.ts';

const BATCH = 30, COUNTERS = 8;
export const PILE_FRACTION = 0.005;

export async function tracePile(device: GPUDevice, margin: number, options: GpuSolverOptions = {},
  fromA: Witness[] = [], sample?: (step: number, state: Float64Array) => void) {
  const scene = loadScene('sphere-pile-hcp-100', 1);
  const budget = declaredOptions('avbd', 'A');
  const ref = toReference3D(specFromScene(scene));
  ref.dt = budget.dt;
  ref.iterations = budget.avbdIterations;
  const n = scene.bodies.length, stride = COUNTERS + n * BODY_FLOATS;
  const solver = new GpuSolver3D(device, ref, { clashFallback: 'serial', bodyCapacity: n,
    capacity: { contacts: n * 32, manifolds: n * 8, pairs: n * 32, colors: 32 }, ...options });
  let staging: GPUBuffer | undefined;
  try {
    solver.params.startAtRest = budget.avbdStartAtRest;
    solver.params.contactMargin = margin;
    const slots = scene.bodies.map((_, i) => solver.gpuIndex(i));
    const samples: Parameters<typeof loadWindow>[1] = [];
    const matches = [];
    staging = device.createBuffer({ size: BATCH * stride * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    for (let start = 0; start < STEPS; start += BATCH) {
      const count = Math.min(BATCH, STEPS - start);
      for (let i = 0; i < count; i++) {
        solver.step();
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(solver.contactStorage.counters, 0, staging, i * stride * 4, COUNTERS * 4);
        e.copyBufferToBuffer(solver.bodyBuffer, 0, staging, (i * stride + COUNTERS) * 4, n * BODY_FLOATS * 4);
        device.queue.submit([e.finish()]);
      }
      await staging.mapAsync(GPUMapMode.READ);
      const data = staging.getMappedRange();
      for (let i = 0; i < count; i++) {
        const step = start + i + 1;
        const c = new Uint32Array(data, i * stride * 4, COUNTERS);
        if (c[C_CLASHES] || c[C_OVERFLOW]) throw new Error(`Step ${step}: clashes ${c[C_CLASHES]}, overflow ${c[C_OVERFLOW]}`);
        const f = new Float32Array(data, (i * stride + COUNTERS) * 4, n * BODY_FLOATS);
        const state = new Float64Array(n * STATE_SIZE);
        slots.forEach((slot, j) => {
          const at = slot * BODY_FLOATS, o = j * STATE_SIZE;
          state.set(f.subarray(at + B_POS, at + B_POS + 3), o);
          state.set(f.subarray(at + B_ROT, at + B_ROT + 4), o + 3);
          state.set(f.subarray(at + B_VEL, at + B_VEL + 3), o + 7);
          state.set(f.subarray(at + B_ANGVEL, at + B_ANGVEL + 3), o + 10);
        });
        validateState(state, n);
        samples.push({ step, quality: quality(scene, state), contacts: contactQuality(scene, state) });
        for (const a of fromA) if (step === a.step) matches.push(matchedDepth(scene, state, a));
        sample?.(step, state);
      }
      staging.unmap();
    }
    if (matches.length !== fromA.length) throw new Error('Missing matched pile observations');
    const window = (rows: typeof samples) => {
      const result = loadWindow(scene, rows, margin);
      const witness = result.witness;
      if (!witness) throw new Error('The pile had no load-bearing pair');
      // All dynamic bodies here are equal spheres, so the deepest floor
      // contact is also the deepest relative to diameter.
      const peak = rows.reduce((a, b) => b.quality.maxFloorPenetration > a.quality.maxFloorPenetration ? b : a);
      const floor = { step: peak.step, body: peak.quality.worstBody, depth: peak.quality.maxFloorPenetration };
      const cap = solver.rigidMarginFraction;
      const effective = cap === undefined ? margin : Math.min(margin, cap * witness.scale);
      return { ...result, floor, witness: { ...witness, margin: effective, excess: witness.depth - effective } };
    };
    return { first120: window(samples.slice(0, 120)), full: window(samples), matches };
  } finally { staging?.destroy(); solver.destroy(); }
}
