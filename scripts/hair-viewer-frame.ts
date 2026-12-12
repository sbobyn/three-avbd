// Hair viewer frame probe (STE-3657, examples/hair-eval.html, docs/RODS_DESIGN.md §8.13): what one frame of the page
// costs for each arm, simulation and drawing, with the render-time hair at 20,000 strands. Three's WebGPURenderer on
// headless Dawn (no canvas: the page's light maps and its view drawn into offscreen targets, 1920 × 1080 with 4× MSAA),
// so the TSL of every arm is compiled and run as the page runs it; no image is read back or written. Headless Dawn on
// the M4 Max only: not a browser reading, and nothing here is a claim for the M1 or the GTX 1080. Run it under the GPU
// quiet lock.
//
// A frame is one 1/120 s step of the arm (the page at 120 Hz) and the page's draw: the light's hair and head maps, then
// the view. Steps 1–360 settle and compile; frames 361–480 (the start of the yaw) are measured, the queue drained after
// each: the host time of the step's encode and submit, of the draw's, the frame's wall time, and the draw's GPU time
// (render timestamps). The step's GPU time is the kernel's pass timestamps (arm S) or the World's step by phase (A, B,
// 20 profiled steps after). Then 60 frames of ribbons.
//
// Run: node --experimental-transform-types --no-warnings scripts/hair-viewer-frame.ts [--json <file>] [--strands n] [--only <case>]
import { writeFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import * as THREE from 'three/webgpu';
import { BodyMesh, World, type WorldOptions } from '../src/lib/index.ts';
import { buildHairEval, DT, GRIDS, HEAD, scoredSpec, stepTo, VERTS } from '../examples/hair-eval-scene.ts';
import { createHairLook, createLookShared, type HairInput, worldHairInput } from '../examples/hair-look-strands.ts';
import { meshSource } from '../examples/hair-look-mesh.ts';
import { buildStrandArm, proxyMeshes, STRAND_SETTINGS } from '../examples/hair-strand-arm.ts';
import { createGpu, device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const errors: string[] = [];
gpu.onuncapturederror = (e) => { errors.push(e.error.message); console.error('GPU error:', e.error.message.slice(0, 1000)); };
const arg = (name: string) => { const i = process.argv.indexOf(name); return i < 0 ? null : process.argv[i + 1]; };
const jsonPath = arg('--json');
const STRANDS = Number(arg('--strands') ?? 20000);
const only = arg('--only');
const timestamps = gpu.features.has('timestamp-query');

// Three on Dawn without a page: a navigator with a GPU, a frame scheduler (only idles), a canvas it never draws to
Object.defineProperty(globalThis, 'navigator', { value: { gpu: createGpu(), userAgent: 'node' }, configurable: true });
Object.assign(globalThis, { self: globalThis, requestAnimationFrame: (cb: (t: number) => void) => setTimeout(() => cb(performance.now()), 16), cancelAnimationFrame: (id: number) => clearTimeout(id) });
const canvas = { width: 1, height: 1, style: {}, addEventListener() {}, removeEventListener() {}, getContext() { throw new Error('no canvas in this probe'); } };
const renderer = new THREE.WebGPURenderer({ device: gpu, canvas: canvas as unknown as HTMLCanvasElement, antialias: true, trackTimestamp: timestamps });
await renderer.init();
const W = 1920, H = 1080;
const view = new THREE.RenderTarget(W, H, { samples: 4, depthBuffer: true });
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15181d);
scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.6));
const camera = new THREE.PerspectiveCamera(40, W / H, 0.02, 50);
camera.position.set(0.3, 1.6, 1.1);
camera.lookAt(0, 1.48, 0);
const shared = createLookShared();
/** The page's World opt-ins (examples/hair-eval.ts VIEWER_WORLD). */
const VIEWER_WORLD: Pick<WorldOptions, 'dispatch' | 'rotatingCompaction'> = { dispatch: { directPrimal: true, directDual: true, skipRigidPrimal: true }, rotatingCompaction: true };

/** One arm as the page holds it: a step, its GPU time, what it draws. */
interface Arm { step(n: number): void; stepGpuMs(): Promise<number | null>; input: HairInput; objects: THREE.Object3D[]; kind: 'mesh' | 'guides'; particles: number; destroy(): void }

async function worldArm(which: 'A' | 'B'): Promise<Arm> {
  const built = await buildHairEval((o) => World.create({ renderer, ...o, ...VIEWER_WORLD }), scoredSpec(which, 'small'));
  const skin = new THREE.MeshStandardNodeMaterial({ color: 0xc9a58c });
  const head = new BodyMesh(built.world, { bodies: 'sphere', material: skin });
  const capsules = new BodyMesh(built.world, { bodies: 'capsule', material: skin });
  return {
    step: (n) => stepTo(built, n),
    async stepGpuMs() {
      if (!timestamps) return null;
      let sum = 0;
      for (let k = 0; k < 20; k++) {
        const got = new Promise<number>((resolve) => built.world.solver.profileNextStep((p) => resolve(p.total)));
        stepTo(built, 10000 + k);
        sum += await got;
      }
      return sum / 20;
    },
    input: worldHairInput(built), objects: [head, capsules], kind: which === 'B' ? 'mesh' : 'guides', particles: built.curves * VERTS,
    destroy() { head.geometry.dispose(); capsules.geometry.dispose(); skin.dispose(); built.world.destroy(); },
  };
}

async function strandArm(setting: keyof typeof STRAND_SETTINGS, guides: number): Promise<Arm> {
  const s = await buildStrandArm(renderer, { guides, ...STRAND_SETTINGS[setting], damping: 0, initialGuess: 'inertial' });
  const skin = new THREE.MeshStandardNodeMaterial({ color: 0xc9a58c });
  const proxies = proxyMeshes(skin, skin);
  s.solver.gpuTimes().catch(() => undefined);
  return {
    step: (n) => { s.step(n); proxies.update(s.rotation); },
    async stepGpuMs() { const ms = await s.solver.gpuTimes(); return ms.length ? ms.reduce((a, b) => a + b, 0) / ms.length : null; },
    input: s.input, objects: proxies.objects, kind: 'guides', particles: guides * VERTS,
    destroy() { for (const d of proxies.disposables) d.dispose(); skin.dispose(); s.destroy(); },
  };
}

const cases: [string, () => Promise<Arm>][] = [
  ['A small (2,000 guides, scored 1 × 10)', () => worldArm('A')],
  ['B small (8 × 24 columns, scored 1 × 10)', () => worldArm('B')],
  ['S paper (2,000 guides, 8 × 8)', () => strandArm('paper', 2000)],
  ['S scored (2,000 guides, 1 × 10)', () => strandArm('scored', 2000)],
  ['S paper (20,000 guides, 8 × 8)', () => strandArm('paper', 20000)],
  ['S paper (100,000 guides, 8 × 8)', () => strandArm('paper', 100000)],
];
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const r3 = (v: number | null) => (v === null ? null : Math.round(v * 1000) / 1000);
const drained = () => gpu.queue.onSubmittedWorkDone();
const results: unknown[] = [];
console.log(`adapter ${gpu.adapterInfo?.description ?? 'unknown'}; timestamps ${timestamps}; ${STRANDS} render-time strands; load ${loadavg().map((l) => l.toFixed(2)).join(' ')}`);

for (const [label, make] of cases) {
  if (only && !label.startsWith(only)) continue;
  const built0 = performance.now();
  const arm = await make();
  const buildS = (performance.now() - built0) / 1000;
  const look = createHairLook(arm.input, arm.kind === 'mesh' ? meshSource(GRIDS.small) : { kind: 'guides' }, shared.look, shared.rig, shared.noise);
  const group = new THREE.Group();
  group.add(...arm.objects, ...look.objects);
  scene.add(group);
  look.setStrands(STRANDS, false);
  const draw = () => {
    shared.rig.render(renderer, scene, new THREE.Vector3(HEAD[0], 1.45, 0), 0.5);
    renderer.setRenderTarget(view);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
  };
  let n = 0;
  while (n < 360) { arm.step(++n); draw(); if (n % 2 === 0) await drained(); }
  await drained();
  if (timestamps) await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER);
  await arm.stepGpuMs(); // forget the settling frames' timestamps (arm S)
  const frame = async (rows: { step: number; draw: number; wall: number; drawGpu: number | null }[]) => {
    const t0 = performance.now();
    arm.step(++n);
    const t1 = performance.now();
    draw();
    const t2 = performance.now();
    await drained();
    const wall = performance.now() - t0;
    const drawGpu = timestamps ? (await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER)) ?? null : null;
    rows.push({ step: t1 - t0, draw: t2 - t1, wall, drawGpu });
  };
  const lines: { step: number; draw: number; wall: number; drawGpu: number | null }[] = [];
  for (let f = 0; f < 120; f++) await frame(lines);
  const stepGpu = await arm.stepGpuMs();
  look.setStrands(STRANDS, true);
  const ribbons: typeof lines = [];
  for (let f = 0; f < 60; f++) await frame(ribbons);
  const summary = (rows: typeof lines) => ({
    stepEncodeMs: r3(median(rows.map((r) => r.step))), drawHostMs: r3(median(rows.map((r) => r.draw))),
    frameWallMs: r3(median(rows.map((r) => r.wall))), frameWallP95: r3([...rows.map((r) => r.wall)].sort((a, b) => a - b)[Math.floor(rows.length * 0.95)]),
    drawGpuMs: timestamps ? r3(mean(rows.map((r) => r.drawGpu ?? 0))) : null,
  });
  const row = { case: label, particles: arm.particles, buildS: r3(buildS), stepGpuMs: r3(stepGpu), lines: summary(lines), ribbons: summary(ribbons) };
  results.push(row);
  console.log(JSON.stringify(row));
  scene.remove(group);
  look.dispose();
  arm.destroy();
  await drained();
}
console.log(`GPU errors: ${errors.length}`);
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown', strands: STRANDS, width: W, height: H, msaa: 4, dt: DT, timestamps, results, errors: errors.length }, null, 2));
shared.dispose();
renderer.dispose();
process.exit(errors.length ? 1 : 0);
