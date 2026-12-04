// The running garment crowd's capes inside 3% (STE-3653, §7 row 3; docs/FINDINGS.md "Cloth tethers": 7.02% at 10
// iterations, 3.02% at 20, 2.34% at 40, a forearm stretching a cape's edge locally). The cheapest way there, numbers
// and cost only, nothing built:
//
//   iterations   every body's iterations raised (the World option `iterations`; on main);
//   particle     the particle primal run for P iterations, the rigid primal for 10: the World option
//                `particleIterations` (on main since STE-3653's split; the iterations past 10 run the particle passes
//                and the dual of the rows with a dynamic particle only. The experiment patch below ran the full
//                dual every iteration instead);
//   rigid        the reverse (`iterations` R, `particleIterations` 10): rigid iterations raised, particles at 10;
//   projection   K passes, after the last dual, moving each over-limit edge's particles back to (1 + ε)·rest
//                (by inverse mass, colour by colour, averaged over a particle's over-limit edges), before the
//                velocities are taken: a final strain-limit projection;
//   ramp         the strain-limit row's penalty ramp (LIMIT_RAMP, 100·β) raised, on every limited edge (the
//                upper bound of a ramp raised only on edges touching a proxy).
//
// `projection` and `ramp` need the local experiment patch in docs/measurements/running-capes-2026-12-04.patch (on
// main they are ignored); `iterations`, `particle` and `rigid` run on main.
//
// Measures (the crowd: 16 figures running, dt 1/120, page settings, posed and read every step for 2 s): the largest
// cape and skirt edge strain after the first second, steps over 3% after it, the median; pins, depth past resting
// contact and particle centres inside a proxy (tests-gpu/garment-crowd-check.ts); step time at 64 figures running
// (60 frames after 60, unread; reported with what else ran on the GPU).
//
// Bound stated before running: the cape and skirt peaks after the first second ≤ 3%, with the walking bounds' other
// measures (pins 1e-6 m, none inside, deepest within 1 cm of resting contact running).
//
// Run: node --experimental-transform-types --no-warnings scripts/running-capes.ts [--part strain|time|both] [--only <label,...>] [--json <file>]   (every configuration, each in its own process)
//      node --experimental-transform-types --no-warnings scripts/running-capes.ts --one '{"iterations":10,...}'
import { execFileSync, execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';

interface Config { label: string; iterations: number; particleIterations?: number; projection?: number; limitRamp?: number; part?: 'strain' | 'time' | 'both' }

const args = process.argv.slice(2);
const oneAt = args.indexOf('--one');
if (oneAt >= 0) {
  const c = JSON.parse(args[oneAt + 1]) as Config;
  (globalThis as { __avbdExperiment?: unknown }).__avbdExperiment = { projection: c.projection, limitRamp: c.limitRamp };
  const result = await measure(c);
  console.log(`RESULT ${JSON.stringify(result)}`);
  process.exit(0);
}

/** Other GPU work on the machine, as pgrep sees it (a test runner's workers are its own). */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|scripts/"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && /^\d+ \S*node /.test(l) && !l.includes('running-capes') && !l.includes('--test-concurrency=0'))
      .map((l) => l.replace(/\S*\/(\S+)/g, '$1').slice(0, 160));
  } catch {
    return [];
  }
}

async function measure(c: Config) {
  const { buildGarmentCrowd, GARMENT_PARTICLES, worldOptions } = await import('../examples/garment-crowd-scene.ts');
  const { World } = await import('../src/lib/index.ts');
  const { device, skip } = await import('../tests-gpu/device.ts');
  const { check, pinLocals, worstStart } = await import('../tests-gpu/garment-crowd-check.ts');
  if (!device) throw new Error(`no GPU: ${skip}`);
  const gpu: GPUDevice = device;
  const part = c.part ?? 'both';
  const split = c.particleIterations !== undefined ? { particleIterations: c.particleIterations } : {};
  const strain = part === 'time' ? null : await strainOf();
  const time = part === 'strain' ? null : await timeOf();
  return { ...c, ...strain, ...time };

  async function strainOf() {
  // Strain and the other bounds: 16 running, 2 s, every step
  const world = await World.create({ device: gpu, ...worldOptions(16, 'run'), iterations: c.iterations, ...split });
  const crowd = buildGarmentCrowd(world, 16, 'run');
  const e = crowd.cloth.topology.edges;
  const r = crowd.cloth.topology.positions;
  const rest = Array.from({ length: e.length / 2 }, (_, k) => Math.hypot(r[3 * e[2 * k]] - r[3 * e[2 * k + 1]], r[3 * e[2 * k] + 1] - r[3 * e[2 * k + 1] + 1], r[3 * e[2 * k] + 2] - r[3 * e[2 * k + 1] + 2]));
  const pins = pinLocals(crowd);
  const worst = { first: worstStart(), after: worstStart() };
  const capes: number[] = [];
  for (let s = 1; s <= 240; s++) {
    crowd.frame(s / 120);
    world.update(1 / 120);
    await world.read();
    check(crowd, pins, s <= 120 ? worst.first : worst.after);
    if (s <= 120) continue;
    const p = crowd.cloth.set.positions;
    let cape = 0;
    for (let k = 0; k < e.length; k += 2) {
      if (crowd.figures[Math.floor(e[k] / GARMENT_PARTICLES)].skirt) continue;
      cape = Math.max(cape, Math.hypot(p[3 * e[k]] - p[3 * e[k + 1]], p[3 * e[k] + 1] - p[3 * e[k + 1] + 1], p[3 * e[k] + 2] - p[3 * e[k + 1] + 2]) / rest[k / 2] - 1);
    }
    capes.push(cape);
  }
  if (world.error) throw world.error;
  const { overflowSteps } = await world.readContactStorage();
  world.destroy();
  const sorted = capes.slice().sort((x, y) => x - y);
  const strip = (w: ReturnType<typeof worstStart>) => ({ capeStrain: w.capeStrain, skirtStrain: w.skirtStrain, pin: w.pin, depth: w.depth, inside: w.inside, bad: w.bad });
  return { first: strip(worst.first), after: strip(worst.after), stepsOver3: capes.filter((x) => x > 0.03).length, of: capes.length, median: sorted[sorted.length >> 1], overflowSteps };
  }

  async function timeOf() {
  // Step time: 64 running, 60 frames timed after 60
  const before = otherGpuWork();
  const times: number[] = [];
  for (let rep = 0; rep < 2; rep++) {
    const w = await World.create({ device: gpu, ...worldOptions(64, 'run'), iterations: c.iterations, ...split });
    const g = buildGarmentCrowd(w, 64, 'run');
    let start = 0;
    let steps = 0;
    for (let frame = 0; frame < 120; frame++) {
      if (frame === 60) {
        await gpu.queue.onSubmittedWorkDone();
        start = performance.now();
        steps = w.stepCount;
      }
      g.frame((frame + 1) / 60);
      w.update(1 / 60);
      if (w.stepCount % 10 === 0) await gpu.queue.onSubmittedWorkDone();
    }
    await gpu.queue.onSubmittedWorkDone();
    times.push((performance.now() - start) / (w.stepCount - steps));
    if (w.error) throw w.error;
    w.destroy();
  }
  const during = otherGpuWork();
  return { ms64: Math.min(...times), runs: times, otherGpuWork: [...new Set([...before, ...during])] };
  }
}

// --- driver ---
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args[jsonAt + 1] : null;
const partAt = args.indexOf('--part');
const PART = (partAt >= 0 ? args[partAt + 1] : 'both') as Config['part'];
const onlyAt = args.indexOf('--only');
const ONLY = onlyAt >= 0 ? args[onlyAt + 1].split(',') : null;
const configs: Config[] = [
  { label: 'base', iterations: 10 },
  ...[12, 14, 16, 20, 22, 24, 30].map((n) => ({ label: `iterations ${n}`, iterations: n })),
  ...[14, 16, 20, 22, 24, 30].map((n) => ({ label: `particle ${n}`, iterations: 10, particleIterations: n })),
  ...[24, 30].map((n) => ({ label: `rigid ${n}`, iterations: n, particleIterations: 10 })),
  ...[2, 4, 8, 16].map((k) => ({ label: `projection ${k}`, iterations: 10, projection: k })),
  { label: 'particle 14, projection 4', iterations: 10, particleIterations: 14, projection: 4 },
  ...[300, 1000, 10000].map((ramp) => ({ label: `ramp ${ramp}`, iterations: 10, limitRamp: ramp })),
];
const rows = [];
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
for (const c of configs) {
  if (ONLY && !ONLY.includes(c.label)) continue;
  const out = execFileSync(process.execPath, ['--experimental-transform-types', '--no-warnings', new URL(import.meta.url).pathname, '--one', JSON.stringify({ ...c, part: PART })], { encoding: 'utf8', maxBuffer: 1 << 26 });
  const line = out.split('\n').find((l) => l.startsWith('RESULT '));
  if (!line) throw new Error(`${c.label}: no result\n${out}`);
  const row = JSON.parse(line.slice(7));
  rows.push(row);
  if (PART === 'time') {
    console.log(`${c.label}: 64 running ${row.ms64.toFixed(2)} ms/step (${row.runs.map((x: number) => x.toFixed(2)).join(', ')})${row.otherGpuWork.length ? `; beside: ${row.otherGpuWork.join(' | ')}` : ''}`);
    continue;
  }
  if (PART === 'strain') row.ms64 = Number.NaN;
  console.log(`${c.label}: capes ${pct(row.first.capeStrain)} / ${pct(row.after.capeStrain)} (first second / after), skirts ${pct(row.first.skirtStrain)} / ${pct(row.after.skirtStrain)}; after: ${row.stepsOver3}/${row.of} steps over 3%, median ${pct(row.median)}; pins ${row.after.pin.toExponential(1)} m, deepest ${(100 * Math.max(row.first.depth, row.after.depth)).toFixed(2)} cm, inside ${row.first.inside + row.after.inside}, non-finite ${row.first.bad + row.after.bad}, overflow ${row.overflowSteps}${PART === 'both' ? `; 64 running ${row.ms64.toFixed(2)} ms/step (${row.runs.map((x: number) => x.toFixed(2)).join(', ')})${row.otherGpuWork.length ? `; beside: ${row.otherGpuWork.join(' | ')}` : ''}` : ''}`);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/running-capes.ts', part: PART, started: new Date().toISOString(), rows }, null, 1));
