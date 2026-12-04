// The cost of separate particle and rigid iteration counts (STE-3653, World `particleIterations`), A/B on one World:
// after a warm-up (and one unrecorded round of every setting), the settings take turns in windows of 20 steps (the queue drained before and after each window),
// for a number of rounds, so a GPU shared with other work slows every setting alike; reported per setting, the
// fastest window and the median, ms a step. What each setting does to the scene (strain, bodies through) is measured
// apart, by scripts/running-capes.ts and scripts/ragdoll-cloth.ts on their own Worlds.
//
//   capes     the running garment crowd, 64 figures (examples/garment-crowd-scene.ts, the page's settings at dt
//             1/120), warmed for 60 frames of 1/60, then posed and stepped through the windows;
//   ragdolls  N ragdolls lying on the pinned cloth (examples/ragdoll-cloth-scene.ts, the page's settings: dt 1/120,
//             30 iterations), settled for 5 s at the page's settings, then the windows.
//
// Settings are rigid/particle iterations: 10/10, 24/24, 30/30, 10/24, 10/30, 20/30, 24/10, 30/10.
// Wall times on the M4 Max only (Dawn), with whatever else used the GPU (recorded).
//
// Run: node --experimental-transform-types --no-warnings scripts/split-iterations.ts [capes|ragdolls] [--ragdolls 100,450] [--rounds n] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const option = (name: string): string | null => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const jsonPath = option('--json');
const ROUNDS = Number(option('--rounds') ?? 8);
const ragdollCounts = (option('--ragdolls') ?? '100,450').split(',').map(Number);
const parts = (args[0] ?? 'capes,ragdolls').split(',');
const SETTINGS: Array<[number, number]> = [[10, 10], [24, 24], [30, 30], [10, 24], [10, 30], [20, 30], [24, 10], [30, 10]];
const WINDOW = 20;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

function otherGpuWork(): string[] {
  try {
    return execSync('ps -axo pid=,command=', { encoding: 'utf8' }).split('\n')
      .filter((l) => /node( |$)/.test(l) && /gpu\.test|bench[23]d|scripts\/|trial|\.ts( |$)/.test(l) && !l.includes('split-iterations.ts') && !l.includes('--test-concurrency=0') && !l.includes('tsserver'))
      .map((l) => l.trim().replace(/\S*\/(\S+)/g, '$1').slice(0, 140));
  } catch {
    return [];
  }
}

/** Alternates the settings on `world`, `before` run ahead of each step; ms a step per setting. */
async function alternate(world: World, before: (step: number) => void) {
  const samples = new Map<string, number[]>(SETTINGS.map(([r, p]) => [`${r}/${p}`, []]));
  let step = 0;
  // Round -1 warms up (the split module compiles at the first unequal step) and is not recorded
  for (let round = -1; round < ROUNDS; round++) {
    // A different order each round, so no setting always follows the same one
    const order = SETTINGS.map((_, k) => SETTINGS[(k + Math.max(round, 0)) % SETTINGS.length]);
    for (const [r, p] of order) {
      world.iterations = r;
      world.particleIterations = p;
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      for (let s = 0; s < WINDOW; s++) {
        before(step++);
        world.step();
        if (s % 10 === 9) await gpu.queue.onSubmittedWorkDone();
      }
      await gpu.queue.onSubmittedWorkDone();
      if (round >= 0) samples.get(`${r}/${p}`)!.push((performance.now() - t) / WINDOW);
    }
  }
  if (world.error) throw world.error;
  return SETTINGS.map(([r, p]) => {
    const xs = samples.get(`${r}/${p}`)!.slice().sort((a, b) => a - b);
    return { rigid: r, particle: p, minMs: xs[0], medianMs: xs[xs.length >> 1], samples: xs };
  });
}

const show = (label: string, rows: Awaited<ReturnType<typeof alternate>>, beside: string[]) => {
  const base = rows.find((x) => x.rigid === 30 && x.particle === 30)!;
  console.log(`${label}${beside.length ? ` (beside: ${beside.join(' | ')})` : ''}`);
  for (const x of rows) console.log(`  ${String(x.rigid).padStart(2)}/${String(x.particle).padEnd(2)}  min ${x.minMs.toFixed(2)} ms, median ${x.medianMs.toFixed(2)} ms a step (${(100 * x.medianMs / base.medianMs).toFixed(0)}% of 30/30)`);
};

const out: Record<string, unknown>[] = [];
if (parts.includes('capes')) {
  const { buildGarmentCrowd, worldOptions } = await import('../examples/garment-crowd-scene.ts');
  const beside = otherGpuWork();
  const world = await World.create({ device: gpu, ...worldOptions(64, 'run') });
  const crowd = buildGarmentCrowd(world, 64, 'run');
  for (let f = 1; f <= 60; f++) {
    crowd.frame(f / 60);
    world.update(1 / 60);
  }
  const t0 = world.stepCount * world.dt;
  const rows = await alternate(world, (s) => crowd.frame(t0 + (s + 1) * world.dt));
  world.destroy();
  const all = [...new Set([...beside, ...otherGpuWork()])];
  show('capes, 64 running', rows, all);
  out.push({ scene: 'capes', figures: 64, rows, beside: all });
}
if (parts.includes('ragdolls')) {
  const { buildRagdollCloth, worldOptions } = await import('../examples/ragdoll-cloth-scene.ts');
  for (const N of ragdollCounts) {
    const beside = otherGpuWork();
    const world = await World.create({ device: gpu, ...worldOptions(N) });
    buildRagdollCloth(world, N);
    for (let f = 0; f < 300; f++) world.update(1 / 60);
    await world.read();
    const rows = await alternate(world, () => {});
    const counters = await world.solver.readCounters();
    world.destroy();
    const all = [...new Set([...beside, ...otherGpuWork()])];
    show(`ragdolls ${N}, settled 5 s (${counters.contacts} contacts)`, rows, all);
    out.push({ scene: 'ragdolls', ragdolls: N, contacts: counters.contacts, rows, beside: all });
  }
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/split-iterations.ts', started: new Date().toISOString(), adapter, rounds: ROUNDS, window: WINDOW, results: out }, null, 1));
