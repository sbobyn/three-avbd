// Cloth stretch and convergence on this machine (STE-3653, docs/CLOTH_DESIGN.md §3): a mass-spring sheet
// (the deformable bench's stencil: structural and shear elements, bend elements two vertices apart) hangs
// in the public World, pinned along its top row or at its two top corners only, and we read back how far
// its structural (warp and weft) elements stretch: the largest over the run (sampled every 6 frames,
// so the swing of a corner-hung sheet is seen) and at the end. The sweep varies the sheet's size, the
// element stiffness (ramped, AVBD Eq. 16, or hard, Eq. 12), iterations and steps per 60 Hz frame, so the
// design can say what holds a sheet under a few per cent and at what cost.
//
// Strain numbers are deterministic up to the GPU's colouring order. Wall times are tracking numbers,
// taken while other agents may be using the GPU (the script records any bench or GPU-test process it
// sees), on the M4 Max only: nothing here is a claim for an M1 or a GTX 1080.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-stretch.ts [--quick] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const quick = process.argv.includes('--quick');
const jsonAt = process.argv.indexOf('--json');
const jsonPath = jsonAt > 0 ? process.argv[jsonAt + 1] : null;
const info = device.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

/** Other GPU work on the machine (benches, GPU tests), as pgrep sees it. */
function otherGpuWork(): string[] {
  try {
    const out = execSync(`pgrep -fl "^node .*(scripts/bench|tests-gpu/|direct-primal|dispatch-isolation)"`, { encoding: 'utf8' });
    return out.split('\n').filter((l) => l && !l.includes('cloth-stretch')).map((l) => l.slice(0, 120));
  } catch {
    return [];
  }
}

type Stiffness = number | 'hard' | 'hard-structural';

interface Config {
  /** Particles across and down. */
  nx: number;
  ny: number;
  /** Vertex spacing (m). */
  spacing: number;
  /** Held particles: the whole top row, or its two end particles. */
  pin: 'top' | 'corners';
  /**
   * Structural and shear elements: N/m (ramped), hard, or 'hard-structural': structural elements
   * hard and shear elements ramped at `shear` (hard shear diagonals make every quad rigid).
   */
  stiffness: Stiffness;
  /** Shear elements' ramped stiffness with 'hard-structural' (N/m). */
  shear: number;
  /** Bend elements (two vertices apart), ramped N/m. */
  bend: number;
  iterations: number;
  /** Steps per 60 Hz frame (dt = 1/(60 n)). */
  steps: number;
  /** Simulated seconds. */
  seconds: number;
}

/** 1 kg/m² of fabric, as the deformable bench and the flag-pole demo use (a heavy canvas or denim is 0.3 to 0.6). */
const DENSITY = 1;
const G = 9.81;

interface Result extends Config {
  label: string;
  particles: number;
  elements: number;
  /** Largest structural stretch (fraction of rest length) over the run, and at the end. */
  peakStrain: number;
  endStrain: number;
  /** Mean structural stretch at the end. */
  endMeanStrain: number;
  /** Mean over the run's last second of the largest structural stretch (a still-moving sheet varies). */
  lastSecondStrain: number;
  /** Fastest particle at the end (m/s): near 0 is at rest. */
  endSpeed: number;
  /**
   * For a top-pinned sheet, what the material alone would stretch the top vertical element if vertical
   * elements carried each column's whole weight (an upper bound on the converged answer; 0 for hard).
   */
  staticBound: number | null;
  /** Wall time per step (ms), median of 10-step batches after the first quarter, and per 60 Hz frame. */
  msPerStep: number;
  msPerFrame: number;
  finite: boolean;
}

async function run(c: Config): Promise<Result> {
  const { nx, ny, spacing, pin, stiffness, shear, bend, iterations, steps, seconds } = c;
  const dt = 1 / (60 * steps);
  const n = nx * ny;
  const world = await World.create({ device: device!, maxBodies: 4, maxParticles: n, dt, iterations });
  const positions: number[] = [];
  const masses: number[] = [];
  const width = (nx - 1) * spacing;
  const top = 1 + (ny - 1) * spacing;
  const m = DENSITY * spacing * spacing;
  const pinned = (i: number, j: number) => j === 0 && (pin === 'top' || i === 0 || i === nx - 1);
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      positions.push(-width / 2 + i * spacing, top - j * spacing, 0);
      masses.push(pinned(i, j) ? 0 : m);
    }
  }
  const set = world.addParticles({ positions, masses, radius: spacing / 2, friction: 0.3 })!;
  const id = (i: number, j: number) => j * nx + i;
  const main: [number, number][] = [];
  const shears: [number, number][] = [];
  const bends: [number, number][] = [];
  const structural: [number, number][] = [];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const add = (di: number, dj: number, list: [number, number][]) => {
        const k = i + di;
        const l = j + dj;
        if (k < 0 || k >= nx || l >= ny) return false;
        if (pinned(i, j) && pinned(k, l)) return false;
        list.push([id(i, j), id(k, l)]);
        return true;
      };
      if (add(1, 0, main)) structural.push([id(i, j), id(i + 1, j)]);
      if (add(0, 1, main)) structural.push([id(i, j), id(i, j + 1)]);
      add(1, 1, stiffness === 'hard-structural' ? shears : main);
      add(-1, 1, stiffness === 'hard-structural' ? shears : main);
      add(2, 0, bends);
      add(0, 2, bends);
    }
  }
  world.addDistanceConstraints(set, main, { stiffness: stiffness === 'hard-structural' ? 'hard' : stiffness });
  if (shears.length) world.addDistanceConstraints(set, shears, { stiffness: shear });
  if (bends.length) world.addDistanceConstraints(set, bends, { stiffness: bend });
  const total = Math.round(seconds * 60 * steps);
  const sample = async () => {
    await world.read();
    const p = set.positions;
    let max = 0;
    let sum = 0;
    for (const [a, b] of structural) {
      const d = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]) / spacing - 1;
      max = Math.max(max, d);
      sum += d;
    }
    return { max, mean: sum / structural.length, p };
  };
  const times: number[] = [];
  const every = 6 * steps; // sample every 6 frames (0.1 s)
  let peak = 0;
  const last: number[] = [];
  let latest = { max: 0, mean: 0, p: new Float32Array(0) as Float32Array };
  for (let s = 0; s < total; s += every) {
    const t = performance.now();
    for (let k = 0; k < every && s + k < total; k++) world.update(dt);
    await device!.queue.onSubmittedWorkDone();
    times.push((performance.now() - t) / every);
    latest = await sample();
    peak = Math.max(peak, latest.max);
    if (s + every >= total - 60 * steps) last.push(latest.max);
  }
  const p = latest.p;
  const v = set.velocities;
  let endSpeed = 0;
  let finite = true;
  for (let k = 0; k < n; k++) {
    endSpeed = Math.max(endSpeed, Math.hypot(v[3 * k], v[3 * k + 1], v[3 * k + 2]));
    if (!Number.isFinite(p[3 * k] + p[3 * k + 1] + p[3 * k + 2])) finite = false;
  }
  world.destroy();
  const sorted = times.slice(Math.floor(times.length / 4)).sort((a, b) => a - b);
  const msPerStep = sorted[sorted.length >> 1];
  const label = `${nx}x${ny}@${spacing * 100}cm ${pin} k=${stiffness} it=${iterations} x${steps}`;
  return {
    ...c,
    label,
    particles: n,
    elements: main.length + shears.length + bends.length,
    peakStrain: peak,
    endStrain: latest.max,
    endMeanStrain: latest.mean,
    lastSecondStrain: last.reduce((a, b) => a + b, 0) / Math.max(1, last.length),
    endSpeed,
    staticBound: pin === 'top' ? (typeof stiffness === 'number' ? (m * G * (ny - 1)) / (stiffness * spacing) : 0) : null,
    msPerStep,
    msPerFrame: msPerStep * steps,
    finite,
  };
}

// The sweep: a 1 m square at 5 cm and at 2.5 cm (four times the particles, twice the rows) and 1 m wide
// sheets 2 m and 4 m tall at 5 cm; pinned along the top or at two corners; stiffness from ramped 2e3 N/m
// to hard; per 60 Hz frame 10 iterations × 1 step (the baseline), more iterations, or more steps.
const sizes = quick
  ? [{ nx: 21, ny: 21, spacing: 0.05 }]
  : [
      { nx: 21, ny: 21, spacing: 0.05 },
      { nx: 41, ny: 41, spacing: 0.025 },
      { nx: 21, ny: 41, spacing: 0.05 },
      { nx: 21, ny: 81, spacing: 0.05 },
    ];
const pins: Config['pin'][] = ['top', 'corners'];
const stiffnesses: Stiffness[] = quick ? [2e4, 'hard'] : [2e3, 2e4, 2e5, 'hard', 'hard-structural'];
const schedules = quick
  ? [{ iterations: 10, steps: 1 }]
  : [
      { iterations: 10, steps: 1 },
      { iterations: 20, steps: 1 },
      { iterations: 40, steps: 1 },
      { iterations: 10, steps: 2 },
      { iterations: 5, steps: 4 },
      { iterations: 10, steps: 4 },
    ];
const results: Result[] = [];
const seen = new Set<string>();
const started = new Date().toISOString();
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
for (const size of sizes) {
  for (const pin of pins) {
    for (const stiffness of stiffnesses) {
      for (const sch of schedules) {
        const c: Config = { ...size, pin, stiffness, shear: 2e3, bend: typeof stiffness === 'number' ? stiffness / 4 : 500, ...sch, seconds: quick ? 3 : 6 };
        for (const l of otherGpuWork()) seen.add(l);
        const r = await run(c);
        results.push(r);
        console.log(
          `${r.label.padEnd(46)} peak ${pct(r.peakStrain).padStart(8)} end ${pct(r.endStrain).padStart(8)} last-s ${pct(r.lastSecondStrain).padStart(8)} mean ${pct(r.endMeanStrain).padStart(7)} static≤${r.staticBound === null ? '   -   ' : pct(r.staticBound).padStart(7)} v ${r.endSpeed.toFixed(3)} ${r.msPerStep.toFixed(2)} ms/step ${r.msPerFrame.toFixed(2)} ms/frame${r.finite ? '' : ' NON-FINITE'}`,
        );
      }
    }
  }
}
for (const l of otherGpuWork()) seen.add(l);
const otherWork = [...seen];
console.log(otherWork.length ? `other GPU work seen during the run (${otherWork.length} processes): wall times carry that load` : 'no other GPU work seen');
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({ script: 'scripts/cloth-stretch.ts', started, adapter, density: DENSITY, quick, otherWork, results }, null, 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
