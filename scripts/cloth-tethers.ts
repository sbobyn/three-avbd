// Cloth tethers (World.addCloth `tethers`, src/lib/cloth-tethers.ts; STE-3653) measured where the cloth
// misses today, all read after every step, M4 Max only:
//
//   pull     The pulled strip and sheet of scripts/cloth-pull.ts (6 m/s grip, 0.5 s, 10 iterations,
//            2e4 N/m, limit 2%): no tethers, that script's hand-made tethers, and the library's
//            (geodesic and straight rest, one anchor a particle). Far end's peak speed over the grip's
//            and the largest edge strain.
//   flag     The aero flag (tests-gpu/aero.gpu.test.ts; scripts/flag-strain.ts: 20 iterations, limit
//            2%, hoist corners pinned, 12 m/s): release peak (first 1 s) and gusts (1 to 4 s).
//   garment  The garment crowd (16 figures, dt 1/120, posed every step, 10 iterations) walking 4 s and
//            running 2 s: capes' and skirts' strain in the first second and after, deepest past
//            resting contact, centres inside a proxy, pins off the skin.
//   cape     The cape crowd (no strain limit, bend springs) walking and running, tethers made with
//            clothTethers and addDistanceConstraints as addCloth makes them (the crowd has no addCloth):
//            structural stretch in the first second and after, deepest, inside.
//   peak     The running garment crowd's cape peak after the first second, located (figure, edge's columns
//            and rows, its particles' gap to the nearest proxy's resting contact), with and without
//            tethers at 10, 20 and 40 iterations, and the steps after the first second over 3%.
//   cost     Step time of the garment crowd at 64, 256 and 640 figures walking, with and without
//            tethers (alternated, the faster of two runs each), and the tethers' count and bytes.
//
// Bounds stated before running (the lead's task): if the running garment crowd's capes come inside
// 3% (7.02% without), say so and propose it as the garment default; nothing else is bounded here.
// Expected: geodesic and straight read the same on flat cloth (the pulled sheet, the flag), straight
// tighter than geodesic only where the rest shape is curved (the skirt's cone is straight along its
// generators, so both read alike); one anchor a particle is enough when the anchors are a row.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-tethers.ts [pull,flag,garment,cape,peak,cost] [--json <file>]
import { execSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import { buildCrowd, CAPE, CAPE_PARTICLES, capeAt, capePairs, type GaitName, PROXIES, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildGarmentCrowd, GARMENT_PARTICLES, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { REST } from '../tests-gpu/garment-crowd-check.ts';
import { CLOTH, clothGeometry, tableLayout } from '../examples/tablecloth-scene.ts';
import { type Body, type Cloth, type ParticleSet, World } from '../src/lib/index.ts';
import { TETHER_STIFFNESS } from '../src/lib/cloth.ts';
import { clothTethers } from '../src/lib/cloth-tethers.ts';
import { JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { check, pinLocals, worstStart } from '../tests-gpu/garment-crowd-check.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'pull,flag,garment,cape,peak,cost').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
const cm = (m: number) => `${(100 * m).toFixed(2)} cm`;

/** Other GPU work on the machine (benches, GPU tests, other agents' scripts), as pgrep sees it. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|cloth-|crowd|scaling|spike"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l) && !l.includes('--test-concurrency=0'))
      .map((l) => l.replace(/\S*\/(\S+)/g, '$1').slice(0, 160));
  } catch {
    return [];
  }
}
const seen = new Set<string>();
const note = () => otherGpuWork().forEach((l) => seen.add(l));
const record: Record<string, unknown> = { script: 'scripts/cloth-tethers.ts', started: new Date().toISOString(), adapter, tetherStiffness: TETHER_STIFFNESS, jointBytes: 4 * JOINT_FLOATS };

type Tether = { rest: 'geodesic' | 'straight'; perParticle: number } | null;
const TETHERS: { name: string; t: Tether }[] = [
  { name: 'none', t: null },
  { name: 'geodesic 1', t: { rest: 'geodesic', perParticle: 1 } },
  { name: 'straight 1', t: { rest: 'straight', perParticle: 1 } },
  { name: 'geodesic 2', t: { rest: 'geodesic', perParticle: 2 } },
];

function edgeStrain(p: ArrayLike<number>, edges: ArrayLike<number>, rest: ArrayLike<number>): number {
  let worst = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const [a, b] = [3 * edges[e], 3 * edges[e + 1]];
    worst = Math.max(worst, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / rest[e / 2] - 1);
  }
  return worst;
}
function restOf(p: ArrayLike<number>, edges: ArrayLike<number>): Float64Array {
  return Float64Array.from({ length: edges.length / 2 }, (_, e) => {
    const [a, b] = [3 * edges[2 * e], 3 * edges[2 * e + 1]];
    return Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
  });
}

// --- pull (scripts/cloth-pull.ts' GPU case) ---
const STRIP = { n: 64, spacing: 0.02, mass: 7.75e-5, stiffness: 2e4 } as const;
const PULL = { speed: 6, ramp: 0.05, seconds: 0.5 } as const;
const DT = 1 / 120;
const gripX = (t: number) => (t <= 0 ? 0 : t < PULL.ramp ? -(0.5 * PULL.speed * t * t) / PULL.ramp : -(0.5 * PULL.speed * PULL.ramp + PULL.speed * (t - PULL.ramp)));

async function pull(shape: 'strip' | 'sheet', tethers: Tether | 'manual') {
  note();
  const count = shape === 'strip' ? STRIP.n : CLOTH.n * CLOTH.n;
  const world = await World.create({ device: gpu, maxBodies: 1, maxParticles: count, maxTargets: 1, dt: DT, iterations: 10, gravity: [0, 0, 0] });
  try {
    let set: ParticleSet;
    let at: (i: number, j: number) => number;
    let rows: number;
    let edges: ArrayLike<number>;
    if (shape === 'strip') {
      const positions = new Float32Array(3 * STRIP.n);
      for (let i = 0; i < STRIP.n; i++) positions[3 * i] = i * STRIP.spacing;
      set = world.addParticles({ positions, mass: STRIP.mass, radius: STRIP.spacing / 2 })!;
      const pairs: number[] = [];
      for (let i = 0; i + 1 < STRIP.n; i++) pairs.push(i, i + 1);
      world.addDistanceConstraints(set, pairs, { stiffness: STRIP.stiffness, strainLimit: 0.02 });
      at = (i) => i;
      rows = 1;
      edges = pairs;
      // A strip has no triangles for addCloth: the library's generator, made as addCloth makes them
      if (tethers && tethers !== 'manual') {
        const t = clothTethers(STRIP.n, pairs, set.initial.positions, [0], tethers);
        world.addDistanceConstraints(set, t.pairs, { stiffness: TETHER_STIFFNESS, rest: t.rest, strainLimit: 0.02 });
      }
    } else {
      const { geometry } = clothGeometry(tableLayout(1));
      const grip = Array.from({ length: CLOTH.n }, (_, j) => j * CLOTH.n);
      const cloth = world.addCloth(geometry, {
        density: CLOTH.density, stretch: STRIP.stiffness, bending: CLOTH.bending, strainLimit: 0.02,
        ...(tethers && tethers !== 'manual' ? { tethers: { ...tethers, anchors: grip } } : {}),
      })!;
      set = cloth.set;
      const map = cloth.topology.renderToParticle;
      at = (i, j) => map[j * CLOTH.n + i];
      rows = CLOTH.n;
      edges = cloth.topology.edges;
    }
    const cols = shape === 'strip' ? STRIP.n : CLOTH.n;
    if (tethers === 'manual') {
      // scripts/cloth-pull.ts' hand-made tethers: the grip particle of each row to the rest of its row, 1 N/m
      const pairs: number[] = [];
      const rest: number[] = [];
      const p0 = set.positions;
      for (let j = 0; j < rows; j++) for (let i = 2; i < cols; i++) {
        pairs.push(at(0, j), at(i, j));
        rest.push(Math.abs(p0[3 * at(i, j)] - p0[3 * at(0, j)]));
      }
      world.addDistanceConstraints(set, pairs, { stiffness: 1, rest, strainLimit: 0.02 });
    }
    const target = world.addTargets(1, new Float32Array([0, 0, 0, 0, 0, 0, 1]))!;
    world.attach(set, Array.from({ length: rows }, (_, j) => at(0, j)), target.target(0), { stiffness: 'pin' });
    const rest = restOf(set.positions, edges);
    let overshoot = 0;
    let strain = 0;
    for (let k = 1; k <= Math.round(PULL.seconds / DT); k++) {
      target.setPoses(new Float32Array([gripX(k * DT), 0, 0, 0, 0, 0, 1]));
      world.step();
      await world.read();
      const v = set.velocities;
      let mean = 0;
      for (let j = 0; j < rows; j++) mean += v[3 * at(cols - 1, j)];
      overshoot = Math.max(overshoot, -mean / rows / PULL.speed);
      strain = Math.max(strain, edgeStrain(set.positions, edges, rest));
    }
    if (world.error) throw world.error;
    return { overshoot, strain };
  } finally {
    world.destroy();
  }
}

if (parts.includes('pull')) {
  const rows = [];
  for (const shape of ['strip', 'sheet'] as const) {
    for (const { name, t } of [...TETHERS, { name: 'manual (cloth-pull.ts)', t: 'manual' as const }]) {
      const r = await pull(shape, t);
      rows.push({ shape, tethers: name, ...r });
      console.log(`pull ${shape} tethers ${name}: far end peak ${r.overshoot.toFixed(3)}× grip, strain peak ${pct(r.strain)}`);
    }
  }
  record.pull = rows;
}

// --- flag ---
if (parts.includes('flag')) {
  const rows = [];
  for (const { name, t } of TETHERS) {
    note();
    const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: 1024, dt: 1 / 120, iterations: 20 });
    world.wind = { velocity: [12, 0, 1.5], gust: 0.4 };
    const cloth: Cloth = world.addCloth(new THREE.PlaneGeometry(1.2, 0.8, 24, 16), {
      matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6, 0), density: 0.15, stretch: 2e4, bending: 1e-4, pins: [0, 16 * 25], aero: true, strainLimit: 0.02,
      ...(t ? { tethers: t } : {}),
    })!;
    const rest = restOf(cloth.topology.positions, cloth.topology.edges);
    let release = 0;
    let gusts = 0;
    for (let s = 1; s <= 480; s++) {
      world.step();
      await world.read();
      const w = edgeStrain(cloth.set.positions, cloth.topology.edges, rest);
      if (s <= 120) release = Math.max(release, w);
      else gusts = Math.max(gusts, w);
    }
    const finite = cloth.set.positions.every(Number.isFinite);
    const tetherCount = cloth.tethers ? cloth.tethers.count : 0;
    world.destroy();
    rows.push({ tethers: name, release, gusts, finite, tetherCount });
    console.log(`flag tethers ${name} (${tetherCount}): release ${pct(release)}, gusts ${pct(gusts)}${finite ? '' : ' NON-FINITE'}`);
  }
  record.flag = rows;
}

// --- garment crowd ---
if (parts.includes('garment')) {
  const rows = [];
  for (const [gait, seconds] of [['run', 2], ['walk', 4]] as const) {
    for (const { name, t } of TETHERS) {
      note();
      const world = await World.create({ device: gpu, ...garmentOptions(16, gait) });
      const c = buildGarmentCrowd(world, 16, gait, t ? { tethers: t } : {});
      const pins = pinLocals(c);
      const first = worstStart();
      const after = worstStart();
      for (let s = 1; s <= seconds * 120; s++) {
        c.frame(s / 120);
        world.update(1 / 120);
        await world.read();
        check(c, pins, s <= 120 ? first : after);
      }
      const { overflowSteps } = await world.readContactStorage();
      const error = world.error;
      const tetherCount = c.cloth.tethers ? c.cloth.tethers.count : 0;
      world.destroy();
      const part = (w: typeof first) => ({ capes: w.capeStrain, skirts: w.skirtStrain, depth: w.depth, inside: w.inside, pin: w.pin, bad: w.bad });
      rows.push({ gait, seconds, tethers: name, tetherCount, first: part(first), after: part(after), overflowSteps, error: error ? String(error) : null });
      const line = (w: typeof first) => `capes ${pct(w.capeStrain)}, skirts ${pct(w.skirtStrain)}, deepest ${cm(w.depth)}, inside ${w.inside}, pins ${w.pin.toExponential(1)} m${w.bad ? `, NON-FINITE ${w.bad}` : ''}`;
      console.log(`garment ${gait} ${seconds} s tethers ${name} (${tetherCount}): first second ${line(first)}; after ${line(after)}; overflow ${overflowSteps}${error ? ` error ${error}` : ''}`);
    }
  }
  record.garment = rows;
}

// --- cape crowd ---
if (parts.includes('cape')) {
  const rows = [];
  const { cloth: capeEdges } = capePairs();
  const structural: [number, number][] = [];
  for (let j = 0; j < CAPE.ny; j++) for (let i = 0; i < CAPE.nx; i++) {
    if (i + 1 < CAPE.nx) structural.push([capeAt(i, j), capeAt(i + 1, j)]);
    if (j + 1 < CAPE.ny) structural.push([capeAt(i, j), capeAt(i, j + 1)]);
  }
  for (const [gait, seconds] of [['run', 2], ['walk', 4]] as [GaitName, number][]) {
    for (const { name, t } of TETHERS) {
      note();
      const world = await World.create({ device: gpu, ...capeOptions(16, gait) });
      const c = buildCrowd(world, 16, gait);
      let tetherCount = 0;
      if (t) for (const f of c.figures) {
        const made = clothTethers(CAPE_PARTICLES, capeEdges.flat(), f.cape.initial.positions, f.collar, t);
        world.addDistanceConstraints(f.cape, made.pairs, { stiffness: TETHER_STIFFNESS, rest: made.rest, strainLimit: 0.02 });
        tetherCount += made.rest.length;
      }
      const sample = { first: 0, after: 0 };
      let bad = 0;
      for (let s = 1; s <= seconds * 120; s++) {
        c.frame(s / 120);
        world.update(1 / 120);
        await world.read();
        let stretch = 0;
        for (const f of c.figures) {
          const p = f.cape.positions;
          for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i])) bad++;
          for (const [a, b] of structural) stretch = Math.max(stretch, Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]) / CAPE.spacing - 1);
        }
        if (s <= 120) sample.first = Math.max(sample.first, stretch);
        else sample.after = Math.max(sample.after, stretch);
      }
      world.destroy();
      rows.push({ gait, seconds, tethers: name, tetherCount, ...sample, bad });
      console.log(`cape crowd ${gait} ${seconds} s tethers ${name} (${tetherCount}): structural stretch first second ${pct(sample.first)}, after ${pct(sample.after)}${bad ? ` NON-FINITE ${bad}` : ''}`);
    }
  }
  record.cape = rows;
}

// --- the running garment crowd's cape peak, located ---
function proxySegment(body: Body) {
  const p = body.position;
  const r = body.size[0] / 2;
  if (body.shape === 'sphere') return { a: [...p], b: [...p], r };
  const h = body.size[1] / 2 - r;
  const axis = new THREE.Vector3(0, h, 0).applyQuaternion(new THREE.Quaternion(...body.rotation));
  return { a: [p[0] - axis.x, p[1] - axis.y, p[2] - axis.z], b: [p[0] + axis.x, p[1] + axis.y, p[2] + axis.z], r };
}
function gapTo(q: number[], s: { a: number[]; b: number[]; r: number }): number {
  const d = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
  const l2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((q[0] - s.a[0]) * d[0] + (q[1] - s.a[1]) * d[1] + (q[2] - s.a[2]) * d[2]) / l2)) : 0;
  return Math.hypot(q[0] - s.a[0] - t * d[0], q[1] - s.a[1] - t * d[1], q[2] - s.a[2] - t * d[2]) - s.r - REST;
}
if (parts.includes('peak')) {
  const rows = [];
  for (const iterations of [10, 20, 40]) {
    for (const tethers of [false, true]) {
      note();
      const world = await World.create({ device: gpu, ...garmentOptions(16, 'run'), iterations });
      const c = buildGarmentCrowd(world, 16, 'run', tethers ? { tethers: {} } : {});
      const e = c.cloth.topology.edges;
      const rest = restOf(c.cloth.topology.positions, e);
      const after: number[] = [];
      let peak = { strain: 0, step: 0, figure: -1, edge: [] as number[][], nearest: [] as { proxy: string; gap: number }[] };
      for (let s = 1; s <= 240; s++) {
        c.frame(s / 120);
        world.update(1 / 120);
        await world.read();
        if (s <= 120) continue;
        const p = c.cloth.set.positions;
        let worst = 0;
        let at = 0;
        for (let k = 0; k < e.length; k += 2) {
          if (c.figures[Math.floor(e[k] / GARMENT_PARTICLES)].skirt) continue;
          const strain = Math.hypot(p[3 * e[k]] - p[3 * e[k + 1]], p[3 * e[k] + 1] - p[3 * e[k + 1] + 1], p[3 * e[k] + 2] - p[3 * e[k + 1] + 2]) / rest[k / 2] - 1;
          if (strain > worst) [worst, at] = [strain, k];
        }
        after.push(worst);
        if (worst <= peak.strain) continue;
        const figure = Math.floor(e[at] / GARMENT_PARTICLES);
        const f = c.figures[figure];
        const shapes = f.binding.proxies.map(proxySegment);
        const ends = [e[at], e[at + 1]];
        peak = {
          strain: worst, step: s, figure,
          edge: ends.map((q) => [(q - f.first) % CAPE.nx, Math.floor((q - f.first) / CAPE.nx)]),
          nearest: ends.map((q) => {
            const gaps = shapes.map((sh) => gapTo([p[3 * q], p[3 * q + 1], p[3 * q + 2]], sh));
            const i = gaps.indexOf(Math.min(...gaps));
            return { proxy: String(PROXIES[i].bone), gap: gaps[i] };
          }),
        };
      }
      world.destroy();
      const sorted = after.slice().sort((x, y) => x - y);
      const row = { iterations, tethers, ...peak, stepsOver3: after.filter((x) => x > 0.03).length, of: after.length, median: sorted[Math.floor(sorted.length / 2)] };
      rows.push(row);
      console.log(`peak running ${iterations} it${tethers ? ' tethers' : ''}: capes ${pct(row.strain)} at step ${row.step}, figure ${row.figure} edge (${row.edge.map((x) => x.join(',')).join(')-(')}), ${row.nearest.map((x) => `${x.proxy} ${cm(x.gap)}`).join(' and ')} from resting contact; ${row.stepsOver3}/${row.of} steps over 3%, median ${pct(row.median)}`);
    }
  }
  record.peak = rows;
}

// --- cost ---
async function stepTime(count: number, t: Tether) {
  note();
  const world = await World.create({ device: gpu, ...garmentOptions(count) });
  const crowd = buildGarmentCrowd(world, count, 'walk', t ? { tethers: t } : {});
  const tetherCount = crowd.cloth.tethers ? crowd.cloth.tethers.count : 0;
  let timed = 0;
  let steps = 0;
  for (let frame = 0; frame < 120; frame++) {
    if (frame === 60) {
      await gpu.queue.onSubmittedWorkDone();
      timed = performance.now();
      steps = world.stepCount;
    }
    crowd.frame((frame + 1) / 60);
    world.update(1 / 60);
    if (world.stepCount % 10 === 0) await gpu.queue.onSubmittedWorkDone();
  }
  await gpu.queue.onSubmittedWorkDone();
  const ms = (performance.now() - timed) / (world.stepCount - steps);
  world.destroy();
  return { ms, tetherCount };
}
if (parts.includes('cost')) {
  const rows = [];
  for (const count of [64, 256, 640]) {
    const runs: Record<string, number[]> = { none: [], 'geodesic 1': [], 'geodesic 2': [] };
    const counts: Record<string, number> = {};
    for (let rep = 0; rep < 2; rep++) {
      for (const { name, t } of TETHERS.filter((x) => x.name in runs)) {
        const r = await stepTime(count, t);
        runs[name].push(r.ms);
        counts[name] = r.tetherCount;
      }
    }
    const best = Object.fromEntries(Object.entries(runs).map(([k, v]) => [k, Math.min(...v)]));
    rows.push({ count, particles: count * CAPE_PARTICLES, best, runs, tethers: counts, bytes: Object.fromEntries(Object.entries(counts).map(([k, n]) => [k, n * 4 * JOINT_FLOATS])) });
    console.log(`cost ${count} figures: ${Object.entries(best).map(([k, ms]) => `${k} ${ms.toFixed(2)} ms (${counts[k]} tethers, ${((counts[k] * 4 * JOINT_FLOATS) / 1024).toFixed(0)} KiB of joints)`).join('; ')}; runs ${JSON.stringify(runs)}`);
  }
  record.cost = rows;
}

record.otherGpuWork = [...seen];
if (seen.size) console.log(`other GPU work seen: ${[...seen].join(' | ')}`);
if (jsonPath) {
  // A run of some parts updates those parts of an existing record (each part keeps its own otherGpuWork)
  let previous: Record<string, unknown> = {};
  try {
    previous = JSON.parse(readFileSync(jsonPath, 'utf8'));
  } catch {
    previous = {};
  }
  const runs = (previous.runs as unknown[] | undefined) ?? [];
  runs.push({ parts, started: record.started, otherGpuWork: record.otherGpuWork });
  writeFileSync(jsonPath, JSON.stringify({ ...previous, ...record, runs }, null, 1));
}
