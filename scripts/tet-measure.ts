// Tet elements on the GPU (STE-3658, D5 slice 2, docs/SOFT_BODY_DESIGN.md §5.2): what slice 2 owes the
// design note before the builder and the jelly pour. Measurements, not bounds (none is asserted).
//   colours    the GPU colouring's count on lattice cubes (3 × 3 × 3 cells: 64 particles, 135 tets each),
//              one cube and many, against the CPU greedy colouring of one cube's graph;
//   adjacency  entries a particle's solve walks: tets per particle (32 or 8 inside a lattice), and bytes;
//   precision  1, 10 and 100 m from the origin (x and z), with positionPrecision 'compensated' (the default once a
//              World holds tets) and 'f32': a cube at rest; one released stretched 1.3 along x (its volume at 2 s,
//              and its fastest particle over the last 0.5 s: f32's jitter once it should be still); and one dropped
//              5 cm on a fixed box (gravity −10, 3 s: sag, smallest J, fastest particle over the last 0.5 s).
//              Read-back positions are the f32 part only, so volumes there carry read quantization (an ulp
//              over a 3.3 cm cell: 2.3e-4 at 100 m); speeds and sag show the solve.
//   scale      ms a frame (two steps at 120 Hz, the 60 Hz frame FINDINGS uses) of N cubes resting on a fixed
//              box, at 10 and 20 iterations. Cubes sit in a grid, 5 cm apart: they do not overlap, and would
//              not collide if they did (contact between particle sets is slice 3).
//   exclusions the cost of `addTets({ collide })`'s exclusions (slice 3, 2026-12-05): N cubes (default 1,000) of
//              particles half a cell in radius, floating at rest in zero gravity in a grid 5 cm apart (no two
//              bodies touch), 10 iterations, particlePairMarginFraction 0.1 in both, without and with collide, run
//              back to back twice (off, on, off, on): ms a 60 Hz frame of two steps, and the no-collide list's size.
//              Expected, stated before its first run: the list holds 135 N entries (each tet record's info pair)
//              + 144 N (the exclusions) = 279,000 at N = 1,000, and ignored() is a binary search over it,
//              ⌈log2(279,001)⌉ = 19 halvings deep, then a scan of the matching run. With collide the self-collision
//              broadphase pairs particles of the colliding sets (the default skips particle pairs before any
//              search), and every particle's lattice neighbours one cell away (2r = one cell, inside the reach)
//              pay that search: about 4.5 a particle (a cube's 144 lattice edges, 2 × 144 / 64; its 108 face
//              diagonals, √2 cells, are beyond reach). Expected step time with collide at most 1.3× without; the GPU
//              must be quiet for the figure to stand (others are recorded).
// Every step loop lets readbacks land (the World's counters readback every 10 steps adapts storage; an
// awaited read every 10 steps here) and prints the steps adaptive storage held. M4 Max only, with whatever
// else is on the GPU (recorded); nothing here is a claim for an M1 or a GTX 1080.
//
// Run: node --experimental-transform-types --no-warnings scripts/tet-measure.ts [colours|adjacency|precision|scale|exclusions]...
//        [--cubes 64,256,...] [--iterations 10,20] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { TetElement } from '../src/avbd3d/ref/tet.ts';
import { latticeTets, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args[jsonAt + 1] : null;
const option = (name: string) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const values = new Set(['--json', '--cubes', '--iterations'].map((o) => args.indexOf(o) + 1).filter((i) => i > 0));
const modes = args.filter((a, i) => !a.startsWith('--') && !values.has(i));
const list = (name: string, fallback: number[]) => option(name)?.split(',').map(Number) ?? fallback;
const run = (m: string) => (modes.length === 0 && m !== 'exclusions') || modes.includes(m);
const info = device.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

/** Other node processes that may use the GPU: GPU tests, benches and scripts (not this one). */
function otherGpuWork(): number {
  const ps = execSync('ps -axo pid=,command=', { encoding: 'utf8' }).split('\n');
  return ps.filter((l) => /node( |$)/.test(l) && /gpu[.]test|bench[23]d|scripts\//.test(l) && !l.includes('tet-measure') && !l.startsWith(` ${process.pid} `) && !l.trim().startsWith(`${process.pid} `)).length;
}

const E = 1e5, NU = 0.3, RHO = 1000, SIDE = 0.1, CELLS = 3, R = 0.25 * (SIDE / CELLS);
const lattice = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
const masses = (() => {
  const m = new Float64Array(lattice.positions.length / 3);
  const p = lattice.positions;
  const at = (i: number) => p.subarray(3 * i, 3 * i + 3);
  for (let t = 0; t < lattice.tets.length; t += 4) {
    const v = TetElement.rest(at(lattice.tets[t]), at(lattice.tets[t + 1]), at(lattice.tets[t + 2]), at(lattice.tets[t + 3])).volume;
    for (let k = 0; k < 4; k++) m[lattice.tets[t + k]] += (RHO * v) / 4;
  }
  return m;
})();

function volume(p: ArrayLike<number>, tets: ArrayLike<number>): number {
  let sum = 0;
  for (let t = 0; t < tets.length; t += 4) {
    const [i0, i1, i2, i3] = [0, 1, 2, 3].map((k) => 3 * tets[t + k]);
    const a = [p[i1] - p[i0], p[i1 + 1] - p[i0 + 1], p[i1 + 2] - p[i0 + 2]];
    const b = [p[i2] - p[i0], p[i2 + 1] - p[i0 + 1], p[i2 + 2] - p[i0 + 2]];
    const c = [p[i3] - p[i0], p[i3 + 1] - p[i0 + 1], p[i3 + 2] - p[i0 + 2]];
    sum += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
  }
  return sum;
}

/** A cube at `offset` (its minimum corner), placed by `place` from its rest shape. */
function addCube(world: World, offset: number[], place = (p: number[]) => p) {
  const rest = Float64Array.from(lattice.positions, (v, i) => v + offset[i % 3]);
  const positions = new Float64Array(rest.length);
  for (let i = 0; i < rest.length; i += 3) positions.set(place([rest[i], rest[i + 1], rest[i + 2]]), i);
  const set = world.addParticles({ positions, masses, radius: R })!;
  world.addTets(set, lattice.tets, { youngs: E, poisson: NU, rest });
  return { set, restVolume: volume(Float32Array.from(rest), lattice.tets) };
}

const fastest = (v: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < v.length; i += 3) m = Math.max(m, Math.hypot(v[i], v[i + 1], v[i + 2]));
  return m;
};
/** Mean height of lattice layer j (particles x fastest, then y, then z). */
const layerY = (p: ArrayLike<number>, j: number) => {
  let s = 0;
  for (let k = 0; k <= CELLS; k++) for (let i = 0; i <= CELLS; i++) s += p[3 * (i + (CELLS + 1) * (j + (CELLS + 1) * k)) + 1];
  return s / (CELLS + 1) ** 2;
};
const smallestJ = (p: ArrayLike<number>) => {
  let m = Infinity;
  for (let t = 0; t < lattice.tets.length; t += 4) {
    const one = lattice.tets.subarray(t, t + 4);
    m = Math.min(m, volume(p, one) / volume(lattice.positions, one));
  }
  return m;
};

/** `n` steps, an awaited read every 10 (and at the end). */
async function steps(world: World, n: number): Promise<void> {
  for (let k = 1; k <= n; k++) {
    world.step();
    if (k % 10 === 0 || k === n) await world.read();
  }
}

const report: Record<string, unknown> = { script: 'scripts/tet-measure.ts', started: new Date().toISOString() };

if (run('adjacency') || run('colours')) {
  // Tets per particle, and the CPU greedy colouring of the particle graph (natural order)
  const n = lattice.positions.length / 3;
  const tetsAt = new Uint32Array(n);
  const neighbours = Array.from({ length: n }, () => new Set<number>());
  for (let t = 0; t < lattice.tets.length; t += 4) {
    for (let a = 0; a < 4; a++) {
      tetsAt[lattice.tets[t + a]]++;
      for (let b = 0; b < 4; b++) if (a !== b) neighbours[lattice.tets[t + a]].add(lattice.tets[t + b]);
    }
  }
  const histogram: Record<number, number> = {};
  for (const c of tetsAt) histogram[c] = (histogram[c] ?? 0) + 1;
  const colour = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    const used = new Set([...neighbours[i]].map((j) => colour[j]));
    let c = 0;
    while (used.has(c)) c++;
    colour[i] = c;
  }
  const greedy = Math.max(...colour) + 1;
  const degree = Math.max(...neighbours.map((s) => s.size));
  const entries = lattice.tets.length; // 4 a tet: one per corner
  console.log(`adjacency (one cube): tets per particle ${JSON.stringify(histogram)} (count: particles), mean ${(entries / n).toFixed(2)}, max ${Math.max(...tetsAt)}; ${entries} tet entries, ${4 * entries} B of adjacency a cube (4 B an entry) beside ${(lattice.tets.length / 4) * 160} B of tet records (160 B each); graph degree max ${degree}; CPU greedy colours ${greedy}`);
  report.adjacency = { histogram, mean: entries / n, max: Math.max(...tetsAt), entries, adjacencyBytes: 4 * entries, recordBytes: (lattice.tets.length / 4) * 160, degree, greedy };
}

if (run('colours')) {
  const rows = [];
  for (const cubes of [1, 8, 64, 512]) {
    const others = otherGpuWork();
    const world = await World.create({ device, maxBodies: 4, maxParticles: 64 * cubes, dt: 1 / 120, iterations: 10, gravity: [0, 0, 0] });
    const side = Math.ceil(Math.cbrt(cubes));
    for (let c = 0; c < cubes; c++) addCube(world, [(c % side) * 0.15, Math.floor(c / side / side) * 0.15, (Math.floor(c / side) % side) * 0.15]);
    // Long enough for the counters readback to grow the colour cap (it starts small and adapts)
    await steps(world, 300);
    const counters = await world.solver.readCounters();
    const held = world.contactStorage.heldSteps ?? 0;
    world.destroy();
    rows.push({ cubes, colors: counters.colors, clashes: counters.clashes, held, others });
    console.log(`colours: ${cubes} cube(s), GPU colouring ${counters.colors} colours, ${counters.clashes} clashes; ${held} steps held; ${others} other GPU processes`);
  }
  report.colours = rows;
}

if (run('precision')) {
  const rows = [];
  for (const precision of ['compensated', 'f32'] as const) {
    for (const far of [0, 1, 10, 100]) {
      const others = otherGpuWork();
      const world = await World.create({ device, maxBodies: 4, maxParticles: 128, dt: 1 / 120, iterations: 20, gravity: [0, 0, 0], positionPrecision: precision });
      const still = addCube(world, [far, 0.5, far]);
      const stretched = addCube(world, [far + 0.5, 0.5, far], ([x, y, z]) => [far + 0.5 + 1.3 * (x - far - 0.5), y, z]);
      await world.read();
      const start = still.set.positions;
      await steps(world, 100);
      let moved = 0;
      const now = still.set.positions;
      for (let i = 0; i < now.length; i++) moved = Math.max(moved, Math.abs(now[i] - start[i]));
      let jitter = 0;
      for (let k = 101; k <= 240; k++) {
        world.step();
        await world.read();
        if (k > 180) jitter = Math.max(jitter, fastest(stretched.set.velocities));
      }
      const error = Math.abs(volume(stretched.set.positions, lattice.tets) / stretched.restVolume - 1);
      const finite = stretched.set.positions.every(Number.isFinite) && still.set.positions.every(Number.isFinite);
      const held = world.contactStorage.heldSteps ?? 0;
      world.destroy();
      // The drop, in its own World
      const drop = await World.create({ device, maxBodies: 4, maxParticles: 64, dt: 1 / 120, iterations: 20, gravity: [0, -10, 0], positionPrecision: precision });
      drop.addBox({ size: [1, 0.2, 1], position: [far, -0.1, far], fixed: true });
      const cube = addCube(drop, [far - SIDE / 2, 0.05 + R, far - SIDE / 2]);
      let tail = 0;
      for (let k = 1; k <= 360; k++) {
        drop.step();
        await drop.read();
        if (k > 300) tail = Math.max(tail, fastest(cube.set.velocities));
      }
      const p = cube.set.positions;
      const sag = SIDE - (layerY(p, CELLS) - layerY(p, 0));
      const minJ = smallestJ(p);
      const dropHeld = drop.contactStorage.heldSteps ?? 0;
      const dropFinite = p.every(Number.isFinite);
      drop.destroy();
      rows.push({ precision, far, moved, error, jitter, finite, sag, minJ, tail, dropFinite, held: held + dropHeld, others });
      console.log(`precision ${precision.padEnd(11)} ${String(far).padStart(3)} m: at rest, largest move over 100 steps ${moved.toExponential(2)} m; stretched 1.3, volume off rest by ${(100 * error).toExponential(2)}% at 2 s, fastest over the last 0.5 s ${jitter.toExponential(2)} m/s${finite ? '' : ' (NOT FINITE)'}; dropped, sag ${(1e3 * sag).toFixed(3)} mm, smallest J ${minJ.toFixed(4)}, fastest over the last 0.5 s ${tail.toExponential(2)} m/s${dropFinite ? '' : ' (NOT FINITE)'}; ${held + dropHeld} steps held; ${others} other GPU processes`);
    }
  }
  report.precision = rows;
}

if (run('scale')) {
  const rows = [];
  for (const iterations of list('--iterations', [10, 20])) {
    for (const cubes of list('--cubes', [64, 256, 512, 1024, 1536, 2048])) {
      const others = otherGpuWork();
      const side = Math.ceil(Math.sqrt(cubes));
      const world = await World.create({ device, maxBodies: 4, maxParticles: 64 * cubes, dt: 1 / 120, iterations });
      world.addBox({ size: [side * 0.15 + 1, 0.2, side * 0.15 + 1], position: [(side * 0.15) / 2, -0.1, (side * 0.15) / 2], fixed: true });
      for (let c = 0; c < cubes; c++) addCube(world, [(c % side) * 0.15, R + 0.01, Math.floor(c / side) * 0.15]);
      await steps(world, 240); // landed and settled; storage adapted
      const samples: number[] = [];
      for (let b = 0; b < 12; b++) {
        const t = performance.now();
        for (let k = 0; k < 5; k++) {
          world.step();
          world.step();
        }
        await device.queue.onSubmittedWorkDone();
        samples.push((performance.now() - t) / 5);
        await world.read();
      }
      const counters = await world.solver.readCounters();
      const held = world.contactStorage.heldSteps ?? 0;
      world.destroy();
      samples.sort((a, b) => a - b);
      const ms = samples[samples.length >> 1];
      rows.push({ iterations, cubes, particles: 64 * cubes, tets: 135 * cubes, msFrame: ms, min: samples[0], max: samples[samples.length - 1], colors: counters.colors, overflow: counters.overflow, held, others });
      console.log(`scale ${iterations} iterations: ${String(cubes).padStart(5)} cubes (${64 * cubes} particles, ${135 * cubes} tets): ${ms.toFixed(2)} ms a frame of two steps (min ${samples[0].toFixed(2)}, max ${samples[samples.length - 1].toFixed(2)}), ${counters.colors} colours, overflow ${counters.overflow}, ${held} steps held; ${others} other GPU processes`);
    }
  }
  report.scale = rows;
}

if (run('exclusions')) {
  const rows = [];
  const r = SIDE / CELLS / 2;
  for (const cubes of list('--cubes', [1000])) {
    for (const collide of [false, true, false, true]) {
      const others = otherGpuWork();
      const side = Math.ceil(Math.sqrt(cubes));
      const world = await World.create({ device, maxBodies: 4, maxParticles: 64 * cubes, dt: 1 / 120, iterations: 10, gravity: [0, 0, 0], particlePairMarginFraction: 0.1 });
      for (let c = 0; c < cubes; c++) {
        const offset = [(c % side) * (SIDE + 2 * r + 0.05), 0.5, Math.floor(c / side) * (SIDE + 2 * r + 0.05)];
        const rest = Float64Array.from(lattice.positions, (v, i) => v + offset[i % 3]);
        const set = world.addParticles({ positions: rest, masses, radius: r })!;
        world.addTets(set, lattice.tets, { youngs: E, poisson: NU, collide });
      }
      await steps(world, 120);
      const samples: number[] = [];
      for (let b = 0; b < 12; b++) {
        const t = performance.now();
        for (let k = 0; k < 5; k++) {
          world.step();
          world.step();
        }
        await device.queue.onSubmittedWorkDone();
        samples.push((performance.now() - t) / 5);
        await world.read();
      }
      const counters = await world.solver.readCounters();
      const held = world.contactStorage.heldSteps ?? 0;
      // The solver's no-collide list (private; read for this measurement only)
      const entries = (world.solver as unknown as { noCollideCount: number }).noCollideCount;
      world.destroy();
      samples.sort((a, b) => a - b);
      const ms = samples[samples.length >> 1];
      rows.push({ cubes, collide, msFrame: ms, min: samples[0], max: samples[samples.length - 1], entries, depth: Math.ceil(Math.log2(entries + 1)), colors: counters.colors, overflow: counters.overflow, held, others });
      console.log(`exclusions ${String(cubes).padStart(5)} cubes, collide ${collide ? 'on ' : 'off'}: ${ms.toFixed(2)} ms a frame of two steps (min ${samples[0].toFixed(2)}, max ${samples[samples.length - 1].toFixed(2)}); no-collide list ${entries} entries (a search ${Math.ceil(Math.log2(entries + 1))} halvings deep); ${counters.colors} colours, overflow ${counters.overflow}, ${held} steps held; ${others} other GPU processes`);
    }
  }
  report.exclusions = rows;
}

if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify(report, null, 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
