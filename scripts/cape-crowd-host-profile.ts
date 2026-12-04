// Diagnostic for STE-3690 (docs/FINDINGS.md, "Cape crowd host cost"): where the host (JavaScript)
// time of a cape crowd frame goes, headless through Dawn in Node. The scene is
// examples/cape-crowd-scene.ts at the page's settings (walk, dt 1/120: two steps a 60 Hz frame).
// Per count: 60 frames to settle and compile, then `frames` timed frames, the GPU waited for every
// 10 steps as tests-gpu/cape-crowd.gpu.test.ts does. Two modes per count, made in separate Worlds:
//   bare:   three timers a frame (pose skeletons, binding.update, world.update), nothing wrapped;
//   detail: a stack profiler over the World's and solver's own methods and the device's queue and
//           pass-encoder calls, each microsecond charged to the innermost section running (the
//           wrappers' own cost lands in their section, so detail totals run above bare ones).
// Also one step counted (src/avbd3d/dispatch-count.ts). Nothing here changes the World or solver:
// it replaces methods on its own instances and on the device it owns.
// Usage: node --experimental-transform-types --no-warnings scripts/cape-crowd-host-profile.ts
//   [--counts 1,16,256,2048] [--frames 60] [--modes bare,detail,bare] [--dispatch direct,skip] [--rigid] [--json file]
//   --dispatch: World.create({ dispatch }) options (directPrimal, skipRigidPrimal) for every World;
//   --rigid: a rigid-only World of about the same body count instead (boxes on a floor, no targets
//   or particles), for the floor's comparison.
import { writeFileSync } from 'node:fs';
import { buildCrowd, worldOptions } from '../examples/cape-crowd-scene.ts';
import { dispatchCounter, dispatchSummary } from '../src/avbd3d/dispatch-count.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const opt = (name: string) => {
  const at = args.indexOf(name);
  return at >= 0 ? args[at + 1] : undefined;
};
const counts = (opt('--counts') ?? '1,16,256,2048').split(',').map(Number);
const frames = Number(opt('--frames') ?? 60);
const dispatchArg = opt('--dispatch');
const dispatch = dispatchArg ? { directPrimal: dispatchArg.includes('direct'), skipRigidPrimal: dispatchArg.includes('skip') } : undefined;
const rigid = args.includes('--rigid');
const jsonPath = opt('--json');
const modes = (opt('--modes') ?? 'bare,detail,bare').split(',') as ('bare' | 'detail')[];
const AWAIT = 10;

// --- The stack profiler ------------------------------------------------------------------------

const now = () => performance.now();
const self = new Map<string, number>();
const calls = new Map<string, number>();
const stack: string[] = [];
let mark = 0;
let on = false;
function enter(label: string): void {
  if (!on) return;
  const t = now();
  if (stack.length) self.set(stack[stack.length - 1], (self.get(stack[stack.length - 1]) ?? 0) + t - mark);
  stack.push(label);
  calls.set(label, (calls.get(label) ?? 0) + 1);
  mark = t;
}
function leave(): void {
  if (!on) return;
  const t = now();
  const label = stack.pop()!;
  self.set(label, (self.get(label) ?? 0) + t - mark);
  mark = t;
}
/** Replace obj[key] (own or inherited) with a version charged to `label`. Returns the undo. */
function wrap(obj: object, key: string, label: string): () => void {
  const o = obj as Record<string, unknown>;
  const original = o[key] as (...a: unknown[]) => unknown;
  if (typeof original !== 'function') throw new Error(`no method ${key} for ${label}`);
  const had = Object.prototype.hasOwnProperty.call(o, key);
  o[key] = function (this: unknown, ...a: unknown[]) {
    enter(label);
    try {
      return original.apply(this, a);
    } finally {
      leave();
    }
  };
  return () => {
    if (had) o[key] = original;
    else delete o[key];
  };
}

/** Wrap the device's queue and the pass encoders' prototype (every encoder of this process). */
function wrapDevice(): () => void {
  const undo: (() => void)[] = [];
  undo.push(wrap(gpu.queue, 'writeBuffer', 'queue.writeBuffer'));
  undo.push(wrap(gpu.queue, 'submit', 'queue.submit'));
  undo.push(wrap(gpu, 'createCommandEncoder', 'createCommandEncoder'));
  const pass = (globalThis as unknown as { GPUComputePassEncoder: { prototype: object } }).GPUComputePassEncoder.prototype;
  for (const k of ['setPipeline', 'setBindGroup', 'dispatchWorkgroups', 'dispatchWorkgroupsIndirect', 'end']) undo.push(wrap(pass, k, `pass.${k}`));
  const enc = (globalThis as unknown as { GPUCommandEncoder: { prototype: object } }).GPUCommandEncoder.prototype;
  for (const k of ['beginComputePass', 'clearBuffer', 'copyBufferToBuffer', 'finish']) undo.push(wrap(enc, k, `encoder.${k}`));
  undo.push(wrap((globalThis as unknown as { GPUDevice: { prototype: object } }).GPUDevice.prototype, 'createBindGroup', 'createBindGroup'));
  return () => undo.reverse().forEach((u) => u());
}

/** Wrap the World's and its solver's step-path methods (private ones by name: a diagnostic). */
function wrapWorld(world: World): void {
  const w = world as unknown as Record<string, unknown> & { solver: Record<string, unknown>; contactWatch?: object | null };
  for (const k of ['flush', 'writeTargetPoses', 'drivenMoving', 'slide', 'push', 'arrive', 'setTargetGroup']) wrap(w, k, `world.${k}`);
  for (const k of ['step', 'writeTargets', 'readCounters', 'writeParams', 'uploadStatics']) wrap(w.solver, k, `solver.${k}`);
  const solve = w.solver.solve as Record<string, unknown>;
  wrap(solve, 'encode', 'solve.encode');
  wrap(solve, 'writePassConstants', 'solve.writePassConstants');
  wrap(w.solver.collision as object, 'encode', 'collision.encode');
  wrap(w.solver.topology as object, 'encodeAdjacency', 'topology.encodeAdjacency');
  wrap(w.solver.topology as object, 'encodeColoring', 'topology.encodeColoring');
}

// --- Scenes --------------------------------------------------------------------------------------

interface Scene {
  world: World;
  pose(time: number): void;
  bind(): void;
  bodies: number;
}

async function make(count: number): Promise<Scene> {
  if (!rigid) {
    const world = await World.create({ device: gpu, ...worldOptions(count), ...(dispatch ? { dispatch } : {}) });
    const crowd = buildCrowd(world, count);
    return { world, pose: (t) => crowd.pose(t), bind: () => { for (const f of crowd.figures) f.binding.update(); }, bodies: crowd.counts.bodies };
  }
  // Rigid only: as many bodies as the crowd (11 fixed proxies + 1 prop a figure, ground and walls),
  // here a floor and dynamic boxes in loose columns, the same dt and iterations
  const n = Math.max(1, count * 12 + 4);
  const world = await World.create({ device: gpu, maxBodies: n + 1, dt: 1 / 120, iterations: 10, ...(dispatch ? { dispatch } : {}) });
  const side = Math.ceil(Math.sqrt(n / 4));
  world.addBox({ size: [4 * side + 10, 1, 4 * side + 10], position: [0, -0.5, 0], fixed: true });
  for (let k = 0; k < n; k++) {
    const x = k % side;
    const z = Math.floor(k / side) % side;
    const y = Math.floor(k / (side * side));
    world.addBox({ size: [0.5, 0.5, 0.5], position: [2 * x - side, 0.25 + 0.55 * y, 2 * z - side] });
  }
  return { world, pose: () => {}, bind: () => {}, bodies: n + 1 };
}

interface Row {
  count: number;
  bodies: number;
  mode: 'bare' | 'detail';
  pose: number;
  bind: number;
  update: number;
  /** world.update's target uploads (writeTargetPoses, inclusive: checks, records, writeBuffer), a frame; bare mode only. */
  targets: number;
  stepMs: number;
  sections?: Record<string, { ms: number; calls: number }>;
}

async function run(count: number, mode: 'bare' | 'detail'): Promise<Row> {
  const scene = await make(count);
  const { world } = scene;
  if (mode === 'detail') wrapWorld(world);
  // Bare: one inclusive timer on the target uploads (two calls a frame)
  let targets = 0;
  let measuring = false;
  if (mode === 'bare') {
    const w = world as unknown as { writeTargetPoses(): void };
    const original = w.writeTargetPoses;
    w.writeTargetPoses = function (this: unknown) {
      const t = now();
      original.call(this);
      if (on || measuring) targets += now() - t;
    };
  }
  const undoDevice = mode === 'detail' ? wrapDevice() : () => {};
  self.clear();
  calls.clear();
  let pose = 0;
  let bind = 0;
  let update = 0;
  let timed = 0;
  let steps = 0;
  const total = 60 + frames;
  try {
    for (let frame = 0; frame < total; frame++) {
      if (frame === 60) {
        await gpu.queue.onSubmittedWorkDone();
        timed = now();
        steps = world.stepCount;
        on = mode === 'detail';
        measuring = true;
      }
      const t0 = now();
      enter('pose');
      scene.pose((frame + 1) / 60);
      leave();
      const t1 = now();
      enter('bind');
      scene.bind();
      leave();
      const t2 = now();
      enter('world.update');
      world.update(1 / 60);
      leave();
      const t3 = now();
      if (frame >= 60) {
        pose += t1 - t0;
        bind += t2 - t1;
        update += t3 - t2;
      }
      if (world.stepCount % AWAIT === 0) {
        on = false;
        await gpu.queue.onSubmittedWorkDone();
        on = mode === 'detail' && frame >= 60;
      }
    }
    on = false;
    measuring = false;
    await gpu.queue.onSubmittedWorkDone();
  } finally {
    on = false;
    undoDevice();
  }
  const elapsed = now() - timed;
  steps = world.stepCount - steps;
  if (world.error) throw world.error;
  const row: Row = { count, bodies: scene.bodies, mode, pose: pose / frames, bind: bind / frames, update: update / frames, targets: targets / frames, stepMs: elapsed / steps };
  if (mode === 'detail') row.sections = Object.fromEntries([...self].sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, { ms: v / frames, calls: (calls.get(k) ?? 0) / frames }]));
  if (mode === 'bare') {
    // One more step counted
    const counter = dispatchCounter(gpu);
    counter.arm();
    world.step({ targetFraction: 1 } as never);
    const c = await counter.collect();
    counter.restore();
    console.log(`  ${count}: one step: ${dispatchSummary(c)}`);
  }
  world.destroy();
  return row;
}

const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ')}; Node ${process.version}; ${rigid ? 'rigid-only comparison' : 'cape crowd'}${dispatch ? `; dispatch ${JSON.stringify(dispatch)}` : ''}; ${frames} timed frames`);
const rows: Row[] = [];
for (const count of counts) {
  // Interleaved (default bare, detail, bare)
  for (const mode of modes) {
    const r = await run(count, mode);
    rows.push(r);
    console.log(`${count} figures (${r.bodies} bodies) ${mode}: pose ${r.pose.toFixed(2)} ms, binding.update ${r.bind.toFixed(2)} ms, world.update ${r.update.toFixed(2)} ms a frame${mode === 'bare' ? ` (target uploads ${r.targets.toFixed(2)})` : ''}; ${r.stepMs.toFixed(2)} ms a step (wall)`);
    if (r.sections) {
      for (const [k, v] of Object.entries(r.sections)) if (v.ms >= 0.005) console.log(`    ${k.padEnd(32)} ${v.ms.toFixed(3).padStart(8)} ms  ${v.calls.toFixed(1).padStart(8)} calls a frame`);
    }
  }
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString(), node: process.version, rigid, dispatch, frames, rows }, null, 1));
