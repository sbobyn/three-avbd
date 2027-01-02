// STE-4517. The same G7 link poses, mass ratios, step budget and scoring window.
// Sample every anchor separately from the forces. No readback goes into the solve.
import { BIG, C_CLASHES, C_OVERFLOW } from '../src/core/gpu-layout.ts';
import { BODY_FLOATS, B_POS, B_ROT, B_VEL, B_ANGVEL, B_SIZE, B_MOMENT,
  JOINT_FLOATS, J_LAM_LIN, J_PEN_LIN, T_JOINT } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { quality, STATE_SIZE } from '../src/comparison/quality.ts';
import { specFromScene } from '../src/comparison/scenes.ts';
import { toReference3D } from '../src/scene/reference3d.ts';
import { declaredOptions } from './qualification-core.ts';
import { judge, LIMITS, loadScene, LoadTrace, loadWindow, STEPS } from './stability-core.ts';
import { validateState } from './stability-run.ts';

const BATCH = 30, COUNTERS = 8;

export interface ChainFrame {
  step: number;
  state: Float64Array;
  gap: number[];
  force: number[];
  penalty: number[];
}

function separation(state: Float64Array, a: number, b: number, rA: number[], rB: number[]) {
  const ra = rotate(vec3(), state.subarray(a + 3, a + 7), rA);
  const rb = rotate(vec3(), state.subarray(b + 3, b + 7), rB);
  return Math.hypot(...ra.map((v, k) => (state[a + k] + v) - (state[b + k] + rb[k])));
}

export async function traceChain(device: GPUDevice, ratio: number, options: GpuSolverOptions = {},
  sample?: (frame: ChainFrame) => void) {
  const scene = loadScene('chain-heavy', ratio);
  const n = scene.bodies.length, links = scene.joints!;
  const budget = declaredOptions('avbd', 'A');
  const ref = toReference3D(specFromScene(scene));
  ref.dt = budget.dt;
  ref.iterations = budget.avbdIterations;
  const solver = new GpuSolver3D(device, ref, { clashFallback: 'serial', bodyCapacity: n,
    capacity: { contacts: n * 32, manifolds: n * 8, pairs: n * 32, colors: 32 }, ...options });
  let staging: GPUBuffer | undefined;
  try {
    solver.params.startAtRest = budget.avbdStartAtRest;
    solver.params.contactMargin = budget.avbdMargin;
    const bodies = scene.bodies.map((_, i) => solver.gpuIndex(i));
    const info = solver.jointInfo();
    const slots = links.map(({ a, b }) => {
      for (let j = 0; j < info.length; j += 4) {
        if (info[j] === T_JOINT && info[j + 1] === bodies[a] && info[j + 2] === bodies[b]) return j / 4;
      }
      throw new Error(`Missing chain joint ${a} → ${b}`);
    });
    const startJ = COUNTERS + n * BODY_FLOATS;
    const stride = startJ + solver.jointCount * JOINT_FLOATS;
    staging = device.createBuffer({ size: BATCH * stride * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const trace = new LoadTrace(), samples = [];
    const peaks = links.map(() => ({ gap: 0, step: 1 }));
    let initial: number[] = [], final: number[] = [], tipStep = 1, lastGap = 0;
    let firstGap: number | null = null, firstTip: number | null = null;
    for (let start = 0; start < STEPS; start += BATCH) {
      const count = Math.min(BATCH, STEPS - start);
      for (let i = 0; i < count; i++) {
        solver.step();
        const enc = device.createCommandEncoder(), source = solver.buffers();
        enc.copyBufferToBuffer(source.counters, 0, staging, i * stride * 4, COUNTERS * 4);
        enc.copyBufferToBuffer(source.bodies, 0, staging, (i * stride + COUNTERS) * 4, n * BODY_FLOATS * 4);
        enc.copyBufferToBuffer(source.joints, 0, staging, (i * stride + startJ) * 4, solver.jointCount * JOINT_FLOATS * 4);
        device.queue.submit([enc.finish()]);
      }
      await staging.mapAsync(GPUMapMode.READ);
      const data = staging.getMappedRange();
      for (let i = 0; i < count; i++) {
        const step = start + i + 1;
        const c = new Uint32Array(data, i * stride * 4, COUNTERS);
        if (c[C_CLASHES] || c[C_OVERFLOW]) throw new Error(`Step ${step}: clashes ${c[C_CLASHES]}, overflow ${c[C_OVERFLOW]}`);
        const f = new Float32Array(data, i * stride * 4, stride);
        const state = new Float64Array(n * STATE_SIZE);
        bodies.forEach((slot, j) => {
          const at = COUNTERS + slot * BODY_FLOATS, o = j * STATE_SIZE;
          state.set(f.subarray(at + B_POS, at + B_POS + 3), o);
          state.set(f.subarray(at + B_ROT, at + B_ROT + 4), o + 3);
          state.set(f.subarray(at + B_VEL, at + B_VEL + 3), o + 7);
          state.set(f.subarray(at + B_ANGVEL, at + B_ANGVEL + 3), o + 10);
          const body = scene.bodies[j];
          if (f[at + B_SIZE + 3] !== Math.fround(body.mass) ||
            body.inertia.some((v, k) => f[at + B_MOMENT + k] !== Math.fround(v))) {
            throw new Error(`Step ${step}: changed mass or moment on body ${j}`);
          }
        });
        validateState(state, n);
        const force: number[] = [], penalty: number[] = [];
        const gap = links.map(({ a, b, anchorA, anchorB }, j) => {
          const at = startJ + slots[j] * JOINT_FLOATS;
          if (f[at + J_PEN_LIN + 3] !== Math.fround(BIG)) throw new Error(`Joint ${j + 1} is no longer hard`);
          force.push(f[at + J_LAM_LIN + 2]);
          penalty.push(f[at + J_PEN_LIN + 2]);
          const d = separation(state, a * STATE_SIZE, b * STATE_SIZE, anchorA, anchorB);
          if (d > peaks[j].gap) peaks[j] = { gap: d, step };
          return d;
        });
        if (![...gap, ...force, ...penalty].every(Number.isFinite)) throw new Error('Non-finite chain record');
        if (step === 1) initial = force;
        final = force;
        lastGap = Math.max(...gap);
        if (lastGap > LIMITS.jointGap) firstGap ??= step;
        const before = trace.tip;
        trace.add(scene, state);
        if (trace.tip > before) tipStep = step;
        if (trace.tip > LIMITS.tip) firstTip ??= step;
        samples.push({ step, quality: quality(scene, state), contacts: null });
        sample?.({ step, state, force, penalty, gap });
      }
      staging.unmap();
    }
    const full = loadWindow(scene, samples, budget.avbdMargin);
    const jointGap = Math.max(...peaks.map(p => p.gap));
    const worst = peaks.flatMap(({ gap, step }, j) => gap === jointGap ? [{ link: j + 1, step }] : []);
    return { ...judge({ ...full.metrics, jointGap, tip: trace.tip }), worst,
      tipStep, firstGap, firstTip, lastGap, initial, final, peaks };
  } finally { staging?.destroy(); solver.destroy(); }
}
