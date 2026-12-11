// Hair viewer rebuild probe (STE-3657, examples/hair-eval.html): what the page's rebuild costs, stage by stage, on the
// renderer path the page uses (Three's real WebGPU backend and attribute cache on Dawn, as tests-gpu/lib-lifecycle does,
// without a canvas), and whether create → destroy returns the GPU memory. Headless Dawn, M4 Max only. A diagnostic, not
// a metric: run it under the GPU quiet lock.
//
// Run: node --experimental-transform-types --no-warnings scripts/hair-viewer-probe.ts [rebuild|cycles|physics]
import * as THREE from 'three/webgpu';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { type Arm, type BuildStage, type Built, buildHairEval, DT, headRotation, PIVOT, scoredSpec, SEGMENTS, segmentLengths, type Size, VERTS } from '../examples/hair-eval-scene.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const mode = process.argv[2] ?? 'rebuild';
let lost = '';
void gpu.lost.then((info) => { lost = `${info.reason}: ${info.message}`; console.log('DEVICE LOST', lost); });

// Live GPU buffer bytes: createBuffer minus destroy
let live = 0;
const sizes = new WeakMap<GPUBuffer, number>();
const createBuffer = gpu.createBuffer.bind(gpu);
gpu.createBuffer = (descriptor: GPUBufferDescriptor) => {
  const buffer = createBuffer(descriptor);
  sizes.set(buffer, descriptor.size);
  live += descriptor.size;
  const destroy = buffer.destroy.bind(buffer);
  buffer.destroy = () => { if (sizes.has(buffer)) { live -= sizes.get(buffer)!; sizes.delete(buffer); } destroy(); };
  return buffer;
};
const MB = (b: number) => Math.round(b / 1e5) / 10;

const load = (path: string) => import(`three/src/renderers/${path}.js`);
const [{ default: Backend }, { default: Attributes }, { default: Info }] = await Promise.all([
  load('webgpu/WebGPUBackend'), load('common/Attributes'), load('common/Info'),
]);
const backend = new Backend();
backend.device = gpu;
const attributes = new Attributes(backend, new Info());
const renderer = { init: async () => {}, backend, _attributes: attributes, info: new Info() } as unknown as THREE.WebGPURenderer;

const ms = (t: number) => Math.round((performance.now() - t) * 10) / 10;

/** One build as the page makes it, timed by stage, then its first step. */
async function buildTimed(arm: Arm, size: Size) {
  const times: Record<string, number> = {};
  let at = performance.now(), current = 'start';
  const stage = (name: BuildStage | 'done') => { times[current] = ms(at); current = name; at = performance.now(); };
  const before = live;
  const built = await buildHairEval((options) => World.create({ renderer, ...options }), { ...scoredSpec(arm, size) }, null, stage);
  stage('done');
  delete times.start;
  // The page's own CPU work after the build: rest lengths (and the line attributes, about the same size)
  let t = performance.now();
  segmentLengths(built, built.set.positions.slice());
  times.pageRest = ms(t);
  t = performance.now();
  built.target.set({ position: PIVOT, rotation: headRotation(DT) });
  built.world.step();
  attributes.update(built.world.bodyAttribute, 3); // the render binding's allocation (as a draw would make it)
  await gpu.queue.onSubmittedWorkDone();
  times.firstStep = ms(t);
  t = performance.now();
  for (let n = 2; n <= 11; n++) { built.target.set({ position: PIVOT, rotation: headRotation(n * DT) }); built.world.step(); }
  await gpu.queue.onSubmittedWorkDone();
  times.next10StepsEach = Math.round(((performance.now() - t) / 10) * 100) / 100;
  if (built.world.error) throw built.world.error;
  return { built, times, bytes: live - before };
}

if (mode === 'rebuild') {
  const cases: [string, [Arm, Size][]][] = [['A small', [['A', 'small']]], ['A large', [['A', 'large']]], ['B small', [['B', 'small']]], ['B large', [['B', 'large']]], ['AB small', [['A', 'small'], ['B', 'small']]], ['AB large', [['A', 'large'], ['B', 'large']]]];
  for (const [name, arms] of cases) {
    const base = live;
    const runs = [];
    for (const [arm, size] of arms) {
      const r = await buildTimed(arm, size);
      runs.push(r);
      console.log(JSON.stringify({ case: name, arm, size, curves: r.built.curves, particles: r.built.curves * VERTS, ms: r.times, gpuMB: MB(r.bytes) }));
    }
    const peak = live - base;
    for (const r of runs) r.built.world.destroy();
    await gpu.queue.onSubmittedWorkDone();
    console.log(JSON.stringify({ case: name, peakMB: MB(peak), leftAfterDestroyMB: MB(live - base), lost }));
  }
}

if (mode === 'cycles') {
  for (const [arm, size] of [['A', 'large'], ['B', 'large'], ['A', 'small']] as [Arm, Size][]) {
    const base = live;
    for (let k = 0; k < 5; k++) {
      const t = performance.now();
      const r = await buildTimed(arm, size);
      r.built.world.destroy();
      await gpu.queue.onSubmittedWorkDone();
      console.log(JSON.stringify({ arm, size, cycle: k + 1, totalMs: ms(t), createMs: r.times.world, gpuMB: MB(r.bytes), leftAfterDestroyMB: MB(live - base), lost }));
    }
  }
}

if (mode === 'physics') {
  // Quick sensitivity, one 10 s timeline a run (not the scored suite), small sizes at scale 1: what damping, iterations and a
  // smaller step do to stretch, sag, settling and the return to the starting pose. Read every 0.25 s.
  const variants: { name: string; damping: number; iterations: number; hz: number }[] = [
    { name: 'scored (0 /s, 10 it, 120 Hz)', damping: 0, iterations: 10, hz: 120 },
    { name: 'damping 2 /s', damping: 2, iterations: 10, hz: 120 },
    { name: '20 iterations', damping: 0, iterations: 20, hz: 120 },
    { name: '40 iterations', damping: 0, iterations: 40, hz: 120 },
    { name: '240 Hz', damping: 0, iterations: 10, hz: 240 },
    { name: 'damping 2 /s + 40 it', damping: 2, iterations: 40, hz: 120 },
    // The Stable Cosserat Rods paper's regime (RODS_DESIGN §0, §3): 4–8 iterations at 1 ms steps
    { name: 'paper 1 kHz, 8 it', damping: 0, iterations: 8, hz: 1000 },
    { name: 'paper 480 Hz, 8 it', damping: 0, iterations: 8, hz: 480 },
  ];
  // A comma-separated list of variant name prefixes, or every variant
  const only = process.argv[3]?.split(',');
  const rms = (a: Float32Array, b: Float32Array, skipRoots: boolean) => {
    let sum = 0, n = 0;
    for (let i = 0; i < a.length / 3; i++) { if (skipRoots && i % VERTS === 0) continue; sum += (a[3 * i] - b[3 * i]) ** 2 + (a[3 * i + 1] - b[3 * i + 1]) ** 2 + (a[3 * i + 2] - b[3 * i + 2]) ** 2; n++; }
    return Math.sqrt(sum / n);
  };
  /** Per segment index k (0 at the root): mean and max |length / rest − 1| over every curve, in %. */
  const profile = (b: Built, x: Float32Array, rest: number[]) => {
    const mean = new Array<number>(SEGMENTS).fill(0), max = new Array<number>(SEGMENTS).fill(0);
    segmentLengths(b, x).forEach((l, m) => { const k = m % SEGMENTS, e = Math.abs(l / rest[m] - 1); mean[k] += e / b.curves; max[k] = Math.max(max[k], e); });
    const band = (xs: number[], k0: number, k1: number) => +((100 * xs.slice(k0, k1).reduce((s, v) => s + v, 0)) / (k1 - k0)).toFixed(3);
    return { rootMeanPct: band(mean, 0, 4), midMeanPct: band(mean, 10, 14), tipMeanPct: band(mean, 20, 24), rootMaxPct: band(max, 0, 4), tipMaxPct: band(max, 20, 24), byK: mean.map((v) => +(100 * v).toFixed(3)) };
  };
  for (const arm of ['A', 'B'] as Arm[]) for (const v of variants) {
    if (only && !only.some((prefix) => v.name.startsWith(prefix))) continue;
    const dt = 1 / v.hz;
    const b: Built = await buildHairEval((options) => World.create({ device: gpu, ...options, iterations: v.iterations, dt }), { ...scoredSpec(arm, 'small'), damping: v.damping });
    const authored = b.set.positions.slice();
    const rest = segmentLengths(b, authored);
    const drawn0 = b.draw(authored, [0, 0, 0, 1]).slice();
    let peak = 0, peakHold = 0, sag3 = 0, tipDrop3 = 0, speed10 = 0;
    let drawn3: Float32Array | null = null, x3: Float32Array | null = null;
    const out: Record<string, unknown> = { arm, variant: v.name };
    for (let n = 1; n <= 10 * v.hz; n++) {
      b.target.set({ position: PIVOT, rotation: headRotation(n * dt) });
      b.world.step();
      if (n % (v.hz / 4) !== 0) continue;
      await b.world.read();
      if (b.world.error) throw b.world.error;
      const x = b.set.positions, vel = b.set.velocities, q = b.head.rotation;
      let stretch = 0;
      segmentLengths(b, x).forEach((l, m) => { stretch = Math.max(stretch, l / rest[m] - 1); });
      peak = Math.max(peak, stretch);
      if (n > 6 * v.hz) peakHold = Math.max(peakHold, stretch);
      if (n === 3 * v.hz) {
        let sum = 0, cnt = 0, drop = 0;
        for (let i = 0; i < x.length / 3; i++) { if (i % VERTS === 0) continue; sum += Math.hypot(x[3 * i] - authored[3 * i], x[3 * i + 1] - authored[3 * i + 1], x[3 * i + 2] - authored[3 * i + 2]); cnt++; }
        for (let c = 0; c < b.curves; c++) drop += authored[3 * (c * VERTS + SEGMENTS) + 1] - x[3 * (c * VERTS + SEGMENTS) + 1];
        sag3 = sum / cnt; tipDrop3 = drop / b.curves;
        drawn3 = b.draw(x, q).slice(); x3 = x;
        out.residualAt3s = profile(b, x, rest);
      }
      if (n === 4 * v.hz) out.residualAt4sYaw = profile(b, x, rest);
      if (n === 10 * v.hz) {
        let f = 0; for (let i = 0; i < vel.length; i += 3) f = Math.max(f, Math.hypot(vel[i], vel[i + 1], vel[i + 2])); speed10 = f;
        const d10 = b.draw(x, q);
        // Return to rest, 4 s after the head stops (6 s → 10 s): drawn strands against their authored pose, and against 3 s (M5)
        out.drawnRmsVsStartMm = +(1000 * rms(d10, drawn0, false)).toFixed(2);
        out.drawnRmsVs3sMm = +(1000 * rms(d10, drawn3!, false)).toFixed(2);
        out.simRmsVsStartMm = +(1000 * rms(x, authored, true)).toFixed(2);
        out.simRmsVs3sMm = +(1000 * rms(x, x3!, true)).toFixed(2);
        out.residualAt10s = profile(b, x, rest);
      }
    }
    // Cost: 30 steps from the 10 s state, the queue drained around them
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    for (let n = 1; n <= 30; n++) { b.target.set({ position: PIVOT, rotation: [0, 0, 0, 1] }); b.world.step(); }
    await gpu.queue.onSubmittedWorkDone();
    const stepMs = (performance.now() - t) / 30;
    Object.assign(out, { peakStretchPct: +(100 * peak).toFixed(2), holdStretchPct: +(100 * peakHold).toFixed(2), sag3sMeanMm: +(1000 * sag3).toFixed(3), tipDrop3sMm: +(1000 * tipDrop3).toFixed(3), fastestAt10s: +speed10.toFixed(3), msPerStep: +stepMs.toFixed(2), msPerSimSecond: +(stepMs * v.hz).toFixed(0) });
    console.log(JSON.stringify(out));
    b.world.destroy();
  }
}

if (mode === 'profile') {
  // Steady state as the page runs it: frames of two steps of every run (60 a second), the queue drained after each frame
  // (the GPU's time for a frame's steps), for one 10 s timeline. At 2 s and 7 s: a readback of every run as the 1 s live
  // metrics make it (stepping on while it lands), and the 3 s step timer's stall (drain, 10 steps, drain).
  const cases: [string, [Arm, Size][]][] = [['A small', [['A', 'small']]], ['A large', [['A', 'large']]], ['B small', [['B', 'small']]], ['B large', [['B', 'large']]], ['AB small', [['A', 'small'], ['B', 'small']]], ['AB large', [['A', 'large'], ['B', 'large']]]];
  const only = process.argv[3];
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const r2 = (v: number) => Math.round(v * 100) / 100;
  for (const [name, arms] of cases) {
    if (only && name !== only) continue;
    const runs: Built[] = [];
    for (const [arm, size] of arms) runs.push(await buildHairEval((options) => World.create({ device: gpu, ...options }), scoredSpec(arm, size)));
    const rests = runs.map((b) => segmentLengths(b, b.set.positions.slice()));
    let n = 0;
    const perSecond: { t: number; frameGpuMs: number; stepCpuMs: number }[] = [];
    const reads: Record<string, number>[] = [];
    const timers: number[] = [];
    for (let sec = 1; sec <= 10; sec++) {
      const frames: number[] = [];
      let cpu = 0;
      for (let f = 0; f < 60; f++) {
        if ((sec === 2 || sec === 7) && f === 0) {
          // The live metrics' readback, stepping on while it lands: how long it takes, and its CPU once landed
          await gpu.queue.onSubmittedWorkDone();
          const t0 = performance.now();
          let landed = 0, framesMeanwhile = 0;
          const pending = Promise.all(runs.map((b) => b.world.read())).then(() => { landed = performance.now(); });
          while (!landed) {
            for (let s = 0; s < 2; s++) { n++; for (const b of runs) { b.target.set({ position: PIVOT, rotation: headRotation(n * DT) }); b.world.step(); } }
            await gpu.queue.onSubmittedWorkDone();
            framesMeanwhile++;
            await Promise.race([pending, Promise.resolve()]);
          }
          const tc = performance.now();
          runs.forEach((b, i) => {
            const x = b.set.positions, v = b.set.velocities;
            let stretch = 0, speed = 0;
            segmentLengths(b, x).forEach((l, m) => { stretch = Math.max(stretch, l / rests[i][m] - 1); });
            for (let k = 0; k < v.length; k += 3) speed = Math.max(speed, Math.hypot(v[k], v[k + 1], v[k + 2]));
          });
          reads.push({ t: sec - 1, readMs: r2(landed - t0), framesSteppedMeanwhile: framesMeanwhile, metricCpuMs: r2(performance.now() - tc) });
          // The step timer's stall: drain, 10 steps of every run, drain
          const tt = performance.now();
          await gpu.queue.onSubmittedWorkDone();
          for (let s = 0; s < 10; s++) { n++; for (const b of runs) { b.target.set({ position: PIVOT, rotation: headRotation(n * DT) }); b.world.step(); } }
          await gpu.queue.onSubmittedWorkDone();
          timers.push(r2(performance.now() - tt));
        }
        const t0 = performance.now();
        for (let s = 0; s < 2; s++) { n++; for (const b of runs) { b.target.set({ position: PIVOT, rotation: headRotation(n * DT) }); b.world.step(); } }
        cpu += performance.now() - t0;
        await gpu.queue.onSubmittedWorkDone();
        frames.push(performance.now() - t0);
      }
      perSecond.push({ t: sec, frameGpuMs: r2(median(frames)), stepCpuMs: r2(cpu / (120 * runs.length)) });
      for (const b of runs) if (b.world.error) throw b.world.error;
    }
    const worst = Math.max(...perSecond.map((p) => p.frameGpuMs));
    console.log(JSON.stringify({ case: name, particles: runs.reduce((a, b) => a + b.curves * VERTS, 0), framePhysicsMsBySecond: perSecond.map((p) => p.frameGpuMs), stepCpuMsBySecond: perSecond.map((p) => p.stepCpuMs), worstFrameMs: worst, realTimeAtWorst: r2(Math.min(1, (1000 / 60) / worst)), reads, timerStallMs: timers }));
    for (const b of runs) b.world.destroy();
  }
}

process.exit(0);
