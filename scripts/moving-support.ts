// startAtRestMovingSupport on brick rings (STE-3761, 2026-12-05; src/avbd3d/gpu/wgsl-moving-support.ts;
// docs/FINDINGS.md 2026-12-05 "startAtRestMovingSupport"): bounds 2 and 6 of tests-gpu/moving-support.gpu.test.ts,
// whose header states them all. Headless Dawn, GpuSolver3D from the reference's brickRing, M4 Max only.
//
// Bounds, stated before the first run:
//   2. The Stage 8m wall (docs/FINDINGS.md 2026-09-24): one 40-course ring at radius 40, one brick deep (9,840
//      bricks; brickRing(s, 40, 40, 4, 1)), 4 iterations, its ball stopped (unhit), no kinematic body. Option on and
//      off, 3,600 steps (60 s at 60 Hz, the stand Stage 8m measured), counters read and adapt() every 10 steps in both:
//      every body record byte-identical at every 100th step and at the end. If a step differs, the run stops there and
//      reports it (the lead rules on any fallback).
//   6. Cost: the 110k ring (brickRing defaults), 4 iterations, ball stopped (standing, so every brick is slow and walks
//      its adjacency), option on and off as two solvers built alike, 60 steps of lead-in each (adapt every 10), then
//      `rounds` rounds of 10 steps of each, the order swapped every round, the queue drained after each 10. Reported:
//      ms per step (median of the rounds) for each, the ratio of the medians and the median of the paired ratios, and
//      the load (1-minute load average, other node GPU jobs) at the start and end. Ratios only; no threshold, no quiet
//      slot arranged.
//
//   node --experimental-transform-types --no-warnings scripts/moving-support.ts [ring] [cost] [--rounds 30]
import { execSync } from 'node:child_process';
import { loadavg } from 'node:os';
import { brickRing } from '../src/avbd3d/bench-scenes.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const at = args.indexOf('--rounds');
const ROUNDS = at >= 0 ? Number(args.splice(at, 2)[1]) : 30;
const want = (p: string) => args.length === 0 || args.includes(p);
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

/** Other node GPU work on the machine (tests, benches, scripts other than this one) and the load. */
function load(): string {
  const lines = execSync('ps -axo pid=,args=', { encoding: 'utf8' }).split('\n');
  const jobs = lines.filter((l) => {
    const [pid, ...rest] = l.trim().split(/\s+/);
    return Number(pid) !== process.pid && /node/.test(rest[0] ?? '') && /tests-gpu\/|bench3d|bench2d|scripts\/[a-z0-9_-]+\.ts/.test(l);
  }).length;
  return `load average ${loadavg()[0].toFixed(2)}, other node GPU jobs ${jobs}`;
}

function ring(option: boolean, build: (s: Solver) => void): GpuSolver3D {
  const ref = new Solver();
  build(ref);
  const ball = ref.bodies[ref.bodies.length - 1];
  ball.velocityLin.fill(0);
  ball.velocityAng.fill(0);
  const solver = new GpuSolver3D(gpu, ref, option ? { startAtRestMovingSupport: true } : {});
  solver.params.iterations = 4;
  return solver;
}

const words = (r: Float32Array) => new Uint32Array(r.buffer, r.byteOffset, r.length);

if (want('ring')) {
  const on = ring(true, (s) => brickRing(s, 40, 40, 4, 1));
  const off = ring(false, (s) => brickRing(s, 40, 40, 4, 1));
  try {
    console.log(`ring (bound 2): ${on.bodyCount} bodies, 4 iterations, 3,600 steps; ${load()}`);
    let differs = 0;
    for (let k = 1; k <= 3600 && !differs; k++) {
      on.step();
      off.step();
      if (k % 10 === 0) {
        on.adapt(await on.readCounters());
        off.adapt(await off.readCounters());
      }
      if (k % 100 === 0 || k === 3600) {
        const a = words(await on.readBodies()), b = words(await off.readBodies());
        let n = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
        if (n) {
          differs = k;
          console.log(`  step ${k}: ${n} words differ: STOP (bound 2 missed)`);
        }
      }
    }
    if (!differs) {
      const b = await off.readBodies();
      let top = 0;
      for (let i = 1; i < off.bodyCount - 1; i++) top = Math.max(top, b[i * 40 + 2]);
      console.log(`  byte-identical at every 100th step and at step 3,600 (highest brick centre ${top.toFixed(3)} m, built at ${(0.75 + 0.5 * 39).toFixed(3)})`);
    }
  } finally {
    on.destroy();
    off.destroy();
  }
}

if (want('cost')) {
  const solvers = [ring(true, (s) => brickRing(s)), ring(false, (s) => brickRing(s))];
  try {
    console.log(`cost (bound 6): the 110k ring (${solvers[0].bodyCount} bodies), 4 iterations, ${ROUNDS} rounds of 10 steps; start: ${load()}`);
    for (let k = 1; k <= 60; k++) {
      for (const s of solvers) s.step();
      if (k % 10 === 0) for (const s of solvers) s.adapt(await s.readCounters());
    }
    await gpu.queue.onSubmittedWorkDone();
    const ms: number[][] = [[], []];
    for (let r = 0; r < ROUNDS; r++) {
      for (const i of r % 2 ? [1, 0] : [0, 1]) {
        const t0 = performance.now();
        for (let k = 0; k < 10; k++) solvers[i].step();
        await gpu.queue.onSubmittedWorkDone();
        ms[i].push((performance.now() - t0) / 10);
      }
      for (const s of solvers) s.adapt(await s.readCounters());
    }
    const median = (x: number[]) => [...x].sort((a, b) => a - b)[Math.floor(x.length / 2)];
    const paired = ms[0].map((t, i) => t / ms[1][i]);
    console.log(`  ms a step (median): on ${median(ms[0]).toFixed(3)}, off ${median(ms[1]).toFixed(3)}; on/off ${(median(ms[0]) / median(ms[1])).toFixed(3)} (medians), ${median(paired).toFixed(3)} (paired, range ${Math.min(...paired).toFixed(3)}-${Math.max(...paired).toFixed(3)}); end: ${load()}`);
  } finally {
    for (const s of solvers) s.destroy();
  }
}
