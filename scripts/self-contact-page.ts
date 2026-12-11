// The triangle self-contact page's scene (STE-3288; examples/self-contact-scene.ts), stepped as the page steps it: one
// turnSpheres and one world.update(1/60) a frame, then a wait for the GPU, as an animation frame is paced. For each
// stack count and mode: the wall time a frame, the edges through triangles every second (summed over the stacks, and
// the most in one stack), and what the counting itself costs on the CPU (the page counts every second).
//
// Wall times are tracking numbers on the machine it runs on (headless Dawn), taken with whatever else used the GPU:
// the GPU's utilisation before each row is recorded (ioreg, macOS). Nothing here is a claim for the M1 or GTX 1080.
//
// Run: node --experimental-transform-types --import ./scripts/use-source.ts --no-warnings scripts/self-contact-page.ts
//      [1,4,9,16] [--modes off,triangles,directional] [--seconds 6] [--rate hz300|hz120] [--serial] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { World } from 'three-avbd';
import { buildSelfContact, crossings, DURATION, type Mode, MODES, type Rate, RATES, turnSpheres, worldOptions } from '../examples/self-contact-scene.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (name: string): string | null => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const flag = (name: string): boolean => {
  const at = args.indexOf(name);
  return at >= 0 && args.splice(at, 1).length > 0;
};
const jsonPath = take('--json');
const SECONDS = Number(take('--seconds') ?? DURATION);
const modes = (take('--modes') ?? MODES.join(',')).split(',') as Mode[];
for (const m of modes) if (!MODES.includes(m)) throw new Error(`--modes: ${MODES.join(', ')}, not ${m}`);
const SERIAL = flag('--serial');
const rate = (take('--rate') ?? 'hz300') as Rate;
if (!(rate in RATES)) throw new Error(`--rate: ${Object.keys(RATES).join(', ')}, not ${rate}`);
const vary = SERIAL ? { clashFallback: 'serial' as const } : {};
const counts = (args[0] ?? '1,4').split(',').map(Number);
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

/** The GPU's "Device Utilization %" now (macOS ioreg), or null. */
function gpuBusy(): number | null {
  try {
    const m = /"Device Utilization %"=(\d+)/.exec(execSync('ioreg -r -d 1 -c IOAccelerator', { encoding: 'utf8' }));
    return m ? Number(m[1]) : null;
  } catch {
    return null;
  }
}
const sorted = (xs: number[]) => xs.slice().sort((a, b) => a - b);
const median = (xs: number[]) => sorted(xs)[xs.length >> 1] ?? Number.NaN;
const p95 = (xs: number[]) => sorted(xs)[Math.floor(0.95 * xs.length)] ?? Number.NaN;
const rows = [];
for (const N of counts) {
  for (const mode of modes) {
    const busyBefore = gpuBusy();
    const world = await World.create({ device: gpu, ...worldOptions(N, rate, vary) });
    const scene = buildSelfContact(world, N, mode);
    world.maxSubsteps = Math.round(1 / 60 / world.dt);
    const frameMs: number[] = [], countMs: number[] = [];
    const perSecond: { t: number; total: number; most: number }[] = [];
    let finite = true;
    const frames = Math.round(SECONDS * 60);
    for (let frame = 1; frame <= frames; frame++) {
      const t0 = performance.now();
      turnSpheres(scene, frame / 60);
      world.update(1 / 60);
      await gpu.queue.onSubmittedWorkDone();
      frameMs.push(performance.now() - t0);
      if (frame % 60 !== 0) continue;
      await world.read();
      const c0 = performance.now();
      const each = scene.stacks.map((_, k) => crossings(scene, k));
      countMs.push(performance.now() - c0);
      if (each.some((c) => c < 0)) finite = false;
      perSecond.push({ t: frame / 60, total: each.reduce((a, b) => a + Math.max(b, 0), 0), most: Math.max(...each) });
    }
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    if (world.error) throw world.error;
    const row = {
      stacks: N, mode, particles: scene.counts.particles, triangles: scene.counts.triangles, hz: Math.round(1 / world.dt), iterations: world.iterations,
      clashFallback: world.solver.clashFallback, steps: world.stepCount, finite, crossings: perSecond,
      heldSteps: storage.heldSteps, overflowBits: counters.overflow, colours: counters.colors ?? null,
      frameMs: { median: Number(median(frameMs).toFixed(2)), p95: Number(p95(frameMs).toFixed(2)), stepsPerFrame: world.maxSubsteps },
      countMs: { median: Number(median(countMs).toFixed(2)), max: Number(Math.max(...countMs).toFixed(2)) },
      gpuBusyBefore: busyBefore,
    };
    rows.push(row);
    console.log(JSON.stringify(row));
    world.destroy();
  }
}
if (jsonPath) writeFileSync(jsonPath, `${JSON.stringify({ date: new Date().toISOString(), adapter, rows }, null, 2)}\n`);
process.exit(0);
