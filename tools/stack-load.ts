// STE-4516 and STE-4518. Inspect the G7 columns' body and contact records, including the
// transient before a stack can fall and come to rest. Nothing is fed back into the solve.
import { C_CLASHES, C_CONTACTS, C_OVERFLOW } from '../src/core/gpu-layout.ts';
import { BODY_FLOATS, B_POS, B_ROT, B_VEL, B_ANGVEL, CONTACT_WORDS, C_MANIFOLDS,
  K_LAM, K_PEN, MANIFOLD_WORDS, M_GEO } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { contactQuality } from '../src/comparison/contact-quality.ts';
import { quality, STATE_SIZE } from '../src/comparison/quality.ts';
import { specFromScene, type Scene } from '../src/comparison/scenes.ts';
import { toReference3D } from '../src/scene/reference3d.ts';
import { declaredOptions } from './qualification-core.ts';
import { judge, LIMITS, loadScene, LoadTrace, loadWindow, STEPS } from './stability-core.ts';
import { validateState } from './stability-run.ts';

export function stackScene(ratio: number, direct = false): Scene {
  const stack = loadScene('stack-heavy', ratio);
  if (!direct) return stack;
  return { ...stack, bodies: [stack.bodies[0], { ...stack.bodies.at(-1)!, position: [0, 0, 1] }] };
}

// Bounds for readback only. Abort rather than truncate a step outside them.
const BATCH = 30, PAIRS = 128, POINTS = 8 * PAIRS;
const MANIFOLDS = 8, CONTACTS = MANIFOLDS + PAIRS * MANIFOLD_WORDS;
const BODIES = CONTACTS + CONTACT_WORDS * POINTS;
export interface StackFrame {
  step: number;
  state: Float64Array;
  // Each entry is the support under body i+1, in authored column order.
  points: number[];
  force: number[];
  stiffness: number[];
}

/** Capture adjacent normal reactions in newtons, projected onto up. Manifold normals
 * point from B to A. The force of the lower body on the upper body is positive. */
function frame(step: number, f: Float32Array, slots: number[], below: number[]): StackFrame {
  const u = new Uint32Array(f.buffer, f.byteOffset, f.length);
  if (u[C_OVERFLOW] || u[C_CLASHES] || u[C_MANIFOLDS] > PAIRS || u[C_CONTACTS] > POINTS) {
    throw new Error(`Invalid step ${step}: overflow ${u[C_OVERFLOW]}, clashes ${u[C_CLASHES]}, manifolds ${u[C_MANIFOLDS]}, points ${u[C_CONTACTS]}`);
  }
  const n = slots.length, state = new Float64Array(n * STATE_SIZE);
  const points = Array<number>(n - 1).fill(0), force = points.slice(), stiffness = points.slice();
  slots.forEach((slot, i) => {
    const start = BODIES + slot * BODY_FLOATS;
    const o = i * STATE_SIZE;
    state.set(f.subarray(start + B_POS, start + B_POS + 3), o);
    state.set(f.subarray(start + B_ROT, start + B_ROT + 4), o + 3);
    state.set(f.subarray(start + B_VEL, start + B_VEL + 3), o + 7);
    state.set(f.subarray(start + B_ANGVEL, start + B_ANGVEL + 3), o + 10);
  });
  validateState(state, n);
  for (let i = 0; i < u[C_MANIFOLDS]; i++) {
    const m = MANIFOLDS + i * MANIFOLD_WORDS;
    const a = slots.indexOf(u[m]), b = slots.indexOf(u[m + 1]);
    const first = u[m + 2], count = u[m + 3] & 15;
    if (a < 0 || b < 0 || first + count > u[C_CONTACTS]) throw new Error('Invalid manifold');
    const upper = Math.max(a, b);
    if (Math.min(a, b) !== below[upper]) continue;
    const j = upper - 1;
    points[j] += count;
    const z = Math.sign(a - b) * f[m + M_GEO + 2];
    for (let k = first; k < first + count; k++) {
      const c = CONTACTS + k * CONTACT_WORDS;
      force[j] -= z * f[c + K_LAM];
      stiffness[j] += f[c + K_PEN];
    }
  }
  if (![...force, ...stiffness].every(Number.isFinite)) throw new Error('Non-finite contact');
  return { step, state, points, force, stiffness };
}

export async function traceStack(device: GPUDevice, scene: Scene, margin: number,
  options: GpuSolverOptions = {}, sample?: (frame: StackFrame) => void) {
  const n = scene.bodies.length;
  const grid = scene.name === 'rest-grid-100';
  if (!(grid ? n === 101 : scene.name === 'stack-heavy' && n >= 2 && n <= 11) || scene.up !== 'z') {
    throw new Error('Expected G7 box columns or the direct control');
  }
  // Each G7 column starts with the body at z=1. Only that body bears on the floor.
  const below = scene.bodies.map((b, i) => b.position[2] === 1 ? 0 : i - 1);
  const layers = Array.from({ length: grid ? 10 : n - 1 }, () => ({ drop: 0, closure: 0, lateral: 0 }));
  let driftFraction = 0;
  const ref = toReference3D(specFromScene(scene));
  const budget = declaredOptions('avbd', 'A');
  ref.dt = budget.dt;
  ref.iterations = budget.avbdIterations;
  const solver = new GpuSolver3D(device, ref, { clashFallback: 'serial', bodyCapacity: n,
    capacity: { contacts: n * 32, manifolds: n * 8, pairs: n * 32, colors: 32 }, ...options });
  const stride = BODIES + n * BODY_FLOATS;
  const slots = scene.bodies.map((_, i) => solver.gpuIndex(i));
  const samples = [], trace = new LoadTrace();
  const peak = Array<number>(n - 1).fill(0);
  let initial: number[] = [], final: number[] = [];
  let firstMissing: number | null = null, firstUnloaded: number | null = null;
  let firstDepth: number | null = null, firstSlip: number | null = null, firstDrift: number | null = null;
  let staging: GPUBuffer | undefined;
  try {
    solver.params.startAtRest = budget.avbdStartAtRest;
    solver.params.contactMargin = margin;
    staging = device.createBuffer({ size: BATCH * stride * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    for (let start = 0; start < STEPS; start += BATCH) {
      const count = Math.min(BATCH, STEPS - start);
      for (let i = 0; i < count; i++) {
        solver.step();
        const e = device.createCommandEncoder();
        const copy = (src: GPUBuffer, at: number, words: number) => e.copyBufferToBuffer(src, 0, staging!, (i * stride + at) * 4, words * 4);
        const storage = solver.contactStorage;
        copy(storage.counters, 0, MANIFOLDS);
        copy(storage.manifolds, MANIFOLDS, Math.min(storage.manifolds.size / 4, CONTACTS - MANIFOLDS));
        copy(storage.contacts, CONTACTS, Math.min(storage.contacts.size / 4, BODIES - CONTACTS));
        copy(solver.bodyBuffer, BODIES, n * BODY_FLOATS);
        device.queue.submit([e.finish()]);
      }
      await staging.mapAsync(GPUMapMode.READ);
      const batch = new Float32Array(staging.getMappedRange());
      for (let i = 0; i < count; i++) {
        const step = start + i + 1;
        const row = frame(step, batch.subarray(i * stride, (i + 1) * stride), slots, below);
        const { state, points, force } = row;
        if (step === 1) initial = force;
        final = force;
        trace.add(scene, state);
        for (let j = 1; j < n; j++) {
          const { position, size } = scene.bodies[j];
          const o = j * STATE_SIZE, support = below[j];
          const lateral = Math.hypot(state[o] - position[0], state[o + 1] - position[1]);
          const drop = position[2] - state[o + 2];
          const lowerDrop = scene.bodies[support].position[2] - state[support * STATE_SIZE + 2];
          const layer = layers[position[2] - 1];
          layer.drop = Math.max(layer.drop, drop);
          layer.closure = Math.max(layer.closure, drop - lowerDrop);
          layer.lateral = Math.max(layer.lateral, lateral);
          driftFraction = Math.max(driftFraction, Math.hypot(drop, lateral) / Math.min(...size));
        }
        const q = quality(scene, state), contacts = contactQuality(scene, state);
        samples.push({ step, quality: q, contacts });
        if (points.includes(0)) firstMissing ??= step;
        if (force.some(f => f <= 0)) firstUnloaded ??= step;
        if (q.maxRelativeFloorPenetration > LIMITS.floorFraction ||
          (contacts?.maxRelativeDepth ?? 0) > LIMITS.pairFraction) firstDepth ??= step;
        if (trace.sideways > LIMITS.sideways) firstSlip ??= step;
        if (grid && driftFraction > LIMITS.driftFraction) firstDrift ??= step;
        for (let j = 0; j < peak.length; j++) peak[j] = Math.max(peak[j], force[j]);
        sample?.(row);
      }
      staging.unmap();
    }
    const full = loadWindow(scene, samples, margin);
    const motion = grid ? { driftFraction } : { sideways: trace.sideways, top: trace.top };
    return { ...judge({ ...full.metrics, ...motion }), layers,
      firstDepth, firstUnloaded, firstMissing, ...(grid ? { firstDrift } : { firstSlip }), initial, final, peak, witness: full.witness };
  } finally { staging?.destroy(); solver.destroy(); }
}
