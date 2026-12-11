// Hair gallery page probe (STE-3657, examples/hair.html): for each method, style and guide count, what one frame of the
// page costs and whether its scene comes through the scripted motion. Three's WebGPURenderer on headless Dawn (no
// canvas: the page's light maps and its view drawn into offscreen targets, 1920 × 1080 with 4× MSAA, 20,000 hairs as
// lines with the page's push-out), as scripts/hair-viewer-frame.ts does for the research viewer, so the page's render
// path is compiled and run; no image is read back or written. Headless Dawn on the machine it runs on (the M4 Max for
// the committed numbers): not a browser reading, and nothing here is a claim for the M1 or the GTX 1080. Run it under the
// GPU quiet lock.
//
// Each case runs hair-scene.ts's 10 s SCRIPT, one 1/120 s step a frame:
// - frames 481–600 (the shake) are drawn and measured, the queue drained after each: the step's GPU time (the kernel's
//   pass timestamps, the mean of steps 482–601; the World's profiled step, every 6th step of the window), the draw's GPU time (render timestamps), the
//   step's host encode and the frame's wall time;
// - the rest is stepped only (drawn every 30th frame), and the tips' return at 10 s against 2 s is read with a check
//   that every vertex is finite.
//
// Run: node --experimental-transform-types --no-warnings scripts/hair-gallery-probe.ts [--json <file>] [--only S|A] [--style s] [--guides n]
import { writeFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { clamp, dot, float, length, max, select, uniform } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { buildHairRun } from '../examples/hair-arms.ts';
import { createHairLook, createLookShared } from '../examples/hair-look-strands.ts';
import { A_MAX_GUIDES, BustMotion, DRAWN_STRANDS, gravityWith, GUIDE_CHOICES, type Method, NECK_CAPSULE, type Pose, R, REST_POSE, SCRIPT, scriptedPose, SHOULDERS, type Style, STYLE_ORDER, tipDrift, TORSO, windAt, worldShapes } from '../examples/hair-scene.ts';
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
const onlyMethod = arg('--only') as Method | null;
const onlyStyle = arg('--style') as Style | null;
const onlyGuides = arg('--guides') ? Number(arg('--guides')) : null;
const timestamps = gpu.features.has('timestamp-query');

// Three on Dawn without a page (as scripts/hair-viewer-frame.ts)
Object.defineProperty(globalThis, 'navigator', { value: { gpu: createGpu(), userAgent: 'node' }, configurable: true });
Object.assign(globalThis, { self: globalThis, requestAnimationFrame: (cb: (t: number) => void) => setTimeout(() => cb(performance.now()), 16), cancelAnimationFrame: (id: number) => clearTimeout(id) });
const canvas = { width: 1, height: 1, style: {}, addEventListener() {}, removeEventListener() {}, getContext() { throw new Error('no canvas in this probe'); } };
const renderer = new THREE.WebGPURenderer({ device: gpu, canvas: canvas as unknown as HTMLCanvasElement, antialias: true, trackTimestamp: timestamps });
await renderer.init();
const W = 1920, H = 1080;
const view = new THREE.RenderTarget(W, H, { samples: 4, depthBuffer: true });
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15181d);
scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.4));
const camera = new THREE.PerspectiveCamera(35, W / H, 0.02, 50);
camera.position.set(0.42, 1.55, 1.25);
camera.lookAt(0, 1.4, 0);
const shared = createLookShared();

/** The page's push-out (examples/hair.ts pushOut), the same nodes. */
function pushOut() {
  const v = () => uniform(new THREE.Vector3());
  const head = v(), neck = [v(), v()], shoulders = [v(), v()], torso = [v(), v()];
  type V = THREE.Node<'vec3'>;
  const outOfSphere = (p: V, c: V, r: number): V => { const d = p.sub(c), len = length(d); return select(len.lessThan(r), c.add(d.mul(float(r).div(max(len, 1e-6)))), p); };
  const outOfCapsule = (p: V, a: V, b: V, r: number): V => { const ab = b.sub(a); return outOfSphere(p, a.add(ab.mul(clamp(dot(p.sub(a), ab).div(max(dot(ab, ab), 1e-12)), 0, 1) as THREE.Node<'float'>)), r); };
  const M = 0.0015;
  const collide = (p: V): V => outOfCapsule(outOfCapsule(outOfCapsule(outOfSphere(p, head, R + M), neck[0], neck[1], NECK_CAPSULE.r + M), shoulders[0], shoulders[1], SHOULDERS.r + M), torso[0], torso[1], TORSO.r + M);
  const set = (pose: Pose) => { const s = worldShapes(pose); head.value.set(...s.head); for (const [pair, c] of [[neck, s.neck], [shoulders, s.shoulders], [torso, s.torso]] as const) { pair[0].value.set(...c.a); pair[1].value.set(...c.b); } };
  set(REST_POSE);
  return { collide, set };
}
const push = pushOut();

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const p95 = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length * 0.95)];
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const r3 = (v: number | null) => (v === null ? null : Math.round(v * 1000) / 1000);
const drained = () => gpu.queue.onSubmittedWorkDone();
const results: unknown[] = [];
console.log(`adapter ${gpu.adapterInfo?.description ?? 'unknown'}; timestamps ${timestamps}; ${DRAWN_STRANDS} hairs as lines; load ${loadavg().map((l) => l.toFixed(2)).join(' ')}`);

const cases: [Method, Style, number][] = [];
for (const method of ['S', 'A'] as Method[]) for (const style of STYLE_ORDER) for (const guides of GUIDE_CHOICES) {
  if (method === 'A' && guides > A_MAX_GUIDES) continue;
  if ((onlyMethod && method !== onlyMethod) || (onlyStyle && style !== onlyStyle) || (onlyGuides && guides !== onlyGuides)) continue;
  cases.push([method, style, guides]);
}

for (const [method, style, guides] of cases) {
  const errorsBefore = errors.length;
  const t0 = performance.now();
  const run = await buildHairRun(renderer, { method, style, guides });
  const buildS = (performance.now() - t0) / 1000;
  const look = createHairLook({ ...run.input!, collide: push.collide }, { kind: 'guides' }, shared.look, shared.rig, shared.noise);
  look.setStrands(DRAWN_STRANDS, false);
  scene.add(...look.objects);
  const draw = (pose: Pose) => {
    push.set(pose);
    shared.rig.render(renderer, scene, new THREE.Vector3(pose.offset[0], 1.38 + pose.offset[1], pose.offset[2]), 0.5);
    renderer.setRenderTarget(view);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
  };
  const motion = new BustMotion();
  let rest: Float32Array | null = null;
  const rows: { encode: number; wall: number; drawGpu: number | null }[] = [];
  const stepGpu: number[] = [];
  const window = [481, 600] as const;
  let compileMs = 0;
  for (let n = 1; n <= SCRIPT.steps; n++) {
    const pose = scriptedPose(motion, n);
    if (n === 1) {
      // The first frame compiles the render path: timed on its own, the queue drained
      const c0 = performance.now();
      run.step(pose, gravityWith(windAt(n / 120, 0)));
      draw(pose);
      await drained();
      compileMs = performance.now() - c0;
      if (timestamps) await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER);
      continue;
    }
    if (n === window[0]) {
      await drained();
      if (timestamps) await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER);
      // Arm S's record restarts with this step's reading (steps 1–481, dropped); A is read every 6th step of the window
      if (run.method === 'S') run.timeSteps(() => undefined);
    }
    if (run.method === 'S' && n === window[1] + 1) run.timeSteps((ms) => stepGpu.push(ms));
    if (n >= window[0] && n <= window[1]) {
      if (run.method === 'A' && run.timestamped && n % 6 === 0) run.timeSteps((ms) => stepGpu.push(ms));
      const f0 = performance.now();
      run.step(pose, gravityWith(windAt(n / 120, 0)));
      const encode = performance.now() - f0;
      draw(pose);
      await drained();
      const wall = performance.now() - f0;
      const drawGpu = timestamps ? (await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER)) ?? null : null;
      rows.push({ encode, wall, drawGpu });
      continue;
    }
    run.step(pose, gravityWith(windAt(n / 120, 0)));
    if (n % 30 === 0) { draw(pose); await drained(); if (timestamps) await renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER); }
    if (n === SCRIPT.rest) rest = (await run.read()).x.slice();
  }
  const end = (await run.read()).x;
  await drained();
  const finite = end.every(Number.isFinite);
  const drift = tipDrift(rest!, end, run.verts);
  const row = {
    method, style, guides, verts: run.verts, buildS: r3(buildS), firstFrameMs: r3(compileMs),
    stepGpuMs: stepGpu.length ? r3(mean(stepGpu)) : null,
    drawGpuMs: timestamps ? r3(median(rows.map((r) => r.drawGpu ?? 0))) : null,
    stepEncodeMs: r3(median(rows.map((r) => r.encode))),
    frameWallMs: r3(median(rows.map((r) => r.wall))), frameWallP95: r3(p95(rows.map((r) => r.wall))),
    finite, worldError: run.error?.message ?? null, gpuErrors: errors.length - errorsBefore,
    tipReturnRmsMm: r3(drift.rms * 1000), tipReturnMaxMm: r3(drift.max * 1000),
  };
  results.push(row);
  console.log(JSON.stringify(row));
  scene.remove(...look.objects);
  look.dispose();
  run.destroy();
  await drained();
}
console.log(`GPU errors: ${errors.length}; load ${loadavg().map((l) => l.toFixed(2)).join(' ')}`);
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown', drawn: DRAWN_STRANDS, width: W, height: H, msaa: 4, timestamps, results, errors: errors.length }, null, 2));
shared.dispose();
renderer.dispose();
process.exit(errors.length ? 1 : 0);
