// The hair gallery page's two methods (STE-3657; examples/hair.html), for the page, its GPU test and its probe:
// - S: the per-strand Stable Cosserat Rods kernel (src/hair/, docs/RODS_DESIGN.md §8.12), local guide repulsion and optional brushing before each 1/120 s step,
//   8 substeps × 8 iterations, built by the hair viewer's own kernel builder (hair-strand-arm.ts buildStrandKernel);
// - A: the library's particle rods in a World (World.addRods with hard distance rows, roots pinned to the head's
//   target), as the hair evaluation's arm A builds them, one 1/120 s step of 10 iterations, with the hair viewer's
//   encoding opt-ins.
// Both run the page's groom (hair-scene.ts) with the same guides, neighbours, material, damping and colliders, and both
// are drawn by the same render-time hair (hair-look-strands.ts). Given a renderer, each also gives the HairInput it is
// drawn from; given a bare device (the GPU test), it runs headless.

import { buildHairVolume } from './hair-volume.ts';
import { buildHairBrush, type HairBrush } from './hair-brush.ts';
import { tied, tailGroom } from './hair-tied.ts';
import * as THREE from 'three/webgpu';
import { type Body, type ParticleSet, type Target, World, type WorldOptions } from '../src/lib/index.ts';
import { CONTACT, qaxis } from './hair-eval-scene.ts';
import { buildStrandKernel, nearestNeighbours, type StrandKernel, type StrandStage } from './hair-strand-arm.ts';
import { type HairInput, worldHairInput } from './hair-look-strands.ts';
import { DAMPING, DT, groom, gravityWith, headCentreAt, material, type Method, NECK_CAPSULE, PIVOT, pivotAt, type Pose, R, REST_POSE, SHOULDERS, STRAND_STEPS, strandColliders, type Style, STYLES, TORSO, type V3, WORLD_ITERATIONS } from './hair-scene.ts';

/** Build stages a page can report (the groom is laid out in chunks). */
export type HairStage = StrandStage | 'world' | 'particles' | 'rods';
/** Guides laid out between yields. */
const CHUNK = 2000;
/**
 * Arm A's World opt-ins, the hair viewer's (examples/hair-eval.ts VIEWER_WORLD, §8.11): they change what a step encodes,
 * not what it computes. The scene has no rigid body with mass, so the rigid primal is skipped.
 */
const VIEWER_WORLD: Pick<WorldOptions, 'dispatch' | 'rotatingCompaction'> = { dispatch: { directPrimal: true, directDual: true, skipRigidPrimal: true }, rotatingCompaction: true };

export interface HairRun {
  readonly method: Method;
  readonly style: Style;
  readonly guides: number;
  readonly verts: number;
  /** What the render-time hair reads (null when built on a bare device). */
  readonly input: HairInput | null;
  /** The groom (every vertex at rest, curve by curve, 3 a vertex). */
  readonly rest: Float32Array;
  /** Whether stepGpuMs can time steps (the device has 'timestamp-query'). */
  readonly timestamped: boolean;
  readonly queue: GPUQueue;
  readonly error: Error | null;
  /** Host time of the last step's encode and submit (ms). */
  readonly encodeMs: number;
  /** One 1/120 s step: the bust moves from its last pose to `pose`, every vertex accelerated by `gravity` (wind included). */
  step(pose: Pose, gravity: V3, brush?: HairBrush): void;
  /** GPU time of a step (ms, timestamps) to `done`, some time later; never called back without timestamps. */
  timeSteps(done: (ms: number) => void): void;
  /** Every vertex's position and velocity, 3 a vertex. */
  read(): Promise<{ x: Float32Array; v: Float32Array }>;
  destroy(): void;
}

export interface HairRunOptions { method: Method; style: Style; guides: number }

/** Build `options` on `target` (a renderer: drawn; a device: headless). `stage` is awaited before each stage and between groom chunks. */
export async function buildHairRun(target: THREE.WebGPURenderer | GPUDevice, options: HairRunOptions, stage?: (name: HairStage, detail?: string) => Promise<unknown> | unknown): Promise<HairRun> {
  const { method, style, guides } = options;
  if (!(Number.isInteger(guides) && guides >= 3)) throw new RangeError(`hair-arms: at least 3 guides, not ${guides}`);
  const verts = STYLES[style].verts;
  await stage?.('groom');
  const laid = { positions: new Float32Array(3 * guides * verts), dirs: new Float64Array(3 * guides) };
  for (let c = 0; c < guides; c += CHUNK) {
    if (c) await stage?.('groom', ` ${c.toLocaleString('en-US')} of ${guides.toLocaleString('en-US')}`);
    if (tied(style)) tailGroom(style,guides,verts,STYLES[style].length,c,Math.min(guides,c+CHUNK),laid);
    else groom(style, guides, c, Math.min(guides, c + CHUNK), laid);
  }
  return method === 'S' ? strandRun(target, options, laid, stage) : worldRun(target, options, laid, stage);
}

async function strandRun(target: THREE.WebGPURenderer | GPUDevice, options: HairRunOptions, laid: { positions: Float32Array; dirs: Float64Array }, stage?: (name: HairStage, detail?: string) => Promise<unknown> | unknown): Promise<HairRun> {
  const { style, guides } = options;
  const verts = STYLES[style].verts;
  const kernel: StrandKernel = await buildStrandKernel(target, { verts, positions: laid.positions, dirs: laid.dirs, ...material(style, guides), head: { position: PIVOT, rotation: [0, 0, 0, 1] } },
    // Smooth gallery scalp: avoid locking swept locks to the sphere after a turn.
    { ...STRAND_STEPS, friction: style === 'swept' || style === 'short' || style === 'shoulder' ? .06 : .16, damping: DAMPING, initialGuess: 'inertial', colliders: strandColliders(REST_POSE) }, stage);
  kernel.setHead(headCentreAt(REST_POSE), REST_POSE.rotation);
  const solver = kernel.solver;
  let volume: ReturnType<typeof buildHairVolume> | undefined;
  let brush: ReturnType<typeof buildHairBrush> | undefined;
  solver.device.pushErrorScope('validation');
  try {
    volume = buildHairVolume(solver.device, solver.particles, laid.positions, verts, kernel.pairs);
    brush = buildHairBrush(solver.device, solver.particles, guides, verts);
  } catch (error) {
    await solver.device.popErrorScope();
    volume?.destroy();
    kernel.destroy();
    throw error;
  }
  const invalid = await solver.device.popErrorScope();
  if (invalid) {
    brush.destroy();
    volume.destroy();
    kernel.destroy();
    throw new Error(`hair-arms: guide forces failed validation: ${invalid.message}`);
  }
  let encodeMs = 0;
  let waiting: ((ms: number) => void) | null = null;
  let reading = false;
  const count = guides * verts;
  return {
    method: 'S', style, guides, verts, input: kernel.input, rest: laid.positions, timestamped: solver.timestamped, queue: solver.device.queue, error: null,
    get encodeMs() { return encodeMs; },
    step(pose, gravity, stroke) {
      const t0 = performance.now();
      solver.configure({ gravity, colliders: strandColliders(pose) });
      solver.step({ position: pivotAt(pose), rotation: pose.rotation }, (pass) => {
        volume.encode(pass);
        if (stroke) brush.encode(pass, stroke);
      });
      encodeMs = performance.now() - t0;
      kernel.setHead(headCentreAt(pose), pose.rotation);
      if (!waiting || reading || !solver.timestamped) return;
      // Every step since the last reading is timed; their mean is what is reported
      const done = waiting;
      waiting = null;
      reading = true;
      solver.gpuTimes().then((ms) => { reading = false; if (ms.length) done(ms.reduce((a, b) => a + b, 0) / ms.length); }, () => { reading = false; });
    },
    timeSteps(done) { waiting = done; },
    async read() {
      const { pos, vel } = await solver.read();
      const x = new Float32Array(3 * count), v = new Float32Array(3 * count);
      for (let i = 0; i < count; i++) { x.set(pos.subarray(4 * i, 4 * i + 3), 3 * i); v.set(vel.subarray(4 * i, 4 * i + 3), 3 * i); }
      return { x, v };
    },
    destroy() { brush.destroy(); volume.destroy(); kernel.destroy(); },
  };
}

async function worldRun(target: THREE.WebGPURenderer | GPUDevice, options: HairRunOptions, laid: { positions: Float32Array; dirs: Float64Array }, stage?: (name: HairStage, detail?: string) => Promise<unknown> | unknown): Promise<HairRun> {
  const { style, guides } = options;
  const verts = STYLES[style].verts, segments = verts - 1;
  const { positions } = laid;
  const m = material(style, guides);
  await stage?.('world');
  // The hair evaluation's World settings for arm A (hairWorldOptions, §8.8): a rigid rest start, margin 0.25, adaptive
  // storage; five bodies and two targets for this page's bust
  const renderer = target instanceof THREE.WebGPURenderer ? target : null;
  const world = await World.create({
    ...(renderer ? { renderer } : { device: target as GPUDevice }),
    maxBodies: 5, maxParticles: guides * verts, maxTargets: 2, dt: DT, iterations: WORLD_ITERATIONS, startAtRest: 'rigid', particleMarginFraction: 0.25,
    storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } }, ...VIEWER_WORLD,
  });
  try {
    const along = qaxis([0, 0, 1], Math.PI / 2);
    const capsule = (c: { a: V3; b: V3; r: number }) => world.addCapsule({ radius: c.r, halfLength: (Math.abs(c.b[0] - c.a[0]) + Math.abs(c.b[1] - c.a[1])) / 2, position: [(c.a[0] + c.b[0]) / 2, (c.a[1] + c.b[1]) / 2, (c.a[2] + c.b[2]) / 2], ...(c.a[0] !== c.b[0] ? { rotation: along } : {}), fixed: true })!;
    const head: Body = world.addSphere({ radius: R, position: headCentreAt(REST_POSE), fixed: true })!;
    const neck = capsule(NECK_CAPSULE);
    const shoulders = capsule(SHOULDERS);
    const torso = capsule(TORSO);
    // Only the skull and roots take the full rotation. Keep the neck capsule registered to the shoulders.
    const headTarget: Target = world.addTarget({ position: PIVOT })!;
    headTarget.drive(head, { position: [0, headCentreAt(REST_POSE)[1] - PIVOT[1], 0] });
    const bodyTarget: Target = world.addTarget({ position: [0, 0, 0] })!;
    bodyTarget.drive(neck, { position: [0, (NECK_CAPSULE.a[1] + NECK_CAPSULE.b[1]) / 2, 0] });
    bodyTarget.drive(shoulders, { position: [0, SHOULDERS.a[1], 0], rotation: along });
    bodyTarget.drive(torso, { position: [0, TORSO.a[1], 0], rotation: along });
    await stage?.('particles');
    const masses = new Float32Array(guides * verts);
    for (let c = 0; c < guides; c++) for (let k = 1; k < verts; k++) masses[c * verts + k] = m.mass;
    const set: ParticleSet = world.addParticles({ positions, masses, radius: CONTACT, damping: DAMPING })!;
    const chains = Array.from({ length: guides }, (_, c) => Array.from({ length: verts }, (_, k) => c * verts + k));
    world.attach(set, chains.map((ch) => ch[0]), headTarget, { stiffness: 'pin' });
    const pairs: [number, number][] = [];
    const rows: [number, number][] = [];
    for (const ch of chains) for (let k = 0; k < segments; k++) rows.push([ch[k], ch[k + 1]]);
    // Rest lengths passed, as the evaluation does (the World measuring each end itself copies the whole set per end)
    const rest = new Float32Array(rows.length);
    rows.forEach(([a, b], i) => { rest[i] = Math.hypot(positions[3 * a] - positions[3 * b], positions[3 * a + 1] - positions[3 * b + 1], positions[3 * a + 2] - positions[3 * b + 2]); });
    world.addDistanceConstraints(set, rows, { stiffness: 'hard', rest });
    await stage?.('rods');
    world.addRods(set, chains, { stretchShear: m.stretchShear, bendTwist: m.bendTwist, parent: head });
    await stage?.('neighbours');
    // The same neighbours as S (6 nearest roots), so the drawn hair blends the same guide triangles
    const seen = new Set<string>();
    nearestNeighbours(laid.dirs, 6).forEach((list, c) => list.forEach((o) => { const key = c < o ? `${c},${o}` : `${o},${c}`; if (!seen.has(key)) { seen.add(key); pairs.push([Math.min(c, o), Math.max(c, o)]); } }));
    const input = renderer ? worldHairInput({ world, set, head, curves: guides, pairs }, verts) : null;
    let encodeMs = 0;
    return {
      method: 'A', style, guides, verts, input, rest: positions, timestamped: world.device.features.has('timestamp-query'), queue: world.device.queue,
      get error() { return world.error; },
      get encodeMs() { return encodeMs; },
      step(pose, gravity) {
        const t0 = performance.now();
        headTarget.set({ position: pivotAt(pose), rotation: pose.rotation });
        bodyTarget.set({ position: pose.offset });
        world.gravity = gravity;
        world.step();
        encodeMs = performance.now() - t0;
      },
      timeSteps(done) { world.solver.profileNextStep((p) => done(p.total)); },
      async read() {
        await world.read();
        if (world.error) throw world.error;
        return { x: set.positions, v: set.velocities };
      },
      destroy() { world.destroy(); },
    };
  } catch (error) {
    world.destroy();
    throw error;
  }
}

/** Gravity with no wind, for callers that have none. */
export const STILL_AIR: V3 = gravityWith([0, 0, 0]);
