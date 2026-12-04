// Cost of a query snapshot on this machine (STE-3344): building it per body, and each query kind
// against a world of random boxes, spheres and hulls, then the same queries against a world of one
// shape only (boxes, spheres, capsules: the cost of a shape's kernel). CPU only. Tracking numbers, not a gate; the
// development machine is an M4 Max, so say nothing of an M1 or a GTX 1080 from these.
//
// Run: node --experimental-transform-types --no-warnings --expose-gc scripts/bench-query-snapshot.ts [bodies] [queries] [--gpu]
// (--gpu also times World.querySnapshot on Dawn: the read of that many bodies and the copy; --expose-gc: the heap rows)
import { randomUnit, randomWorld, rng, randomRotation } from '../tests/helpers/query-worlds.ts';
import type { QuerySnapshot } from '../src/lib/query-snapshot.ts';
import { capsuleWorld } from '../tests/helpers/capsule-worlds.ts';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const bodies = Number(args[0] ?? 10000);
const queries = Number(args[1] ?? 10000);
const spread = 7 * Math.cbrt(bodies / 64);
const world = randomWorld(1, { bodies, spread });

const median = (xs: number[]) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const builds: number[] = [];
let snap!: QuerySnapshot;
for (let k = 0; k < 7; k++) {
  const t = performance.now();
  snap = world.snapshot();
  builds.push(performance.now() - t);
}
const build = median(builds);
console.log(`world: ${bodies} bodies (boxes, spheres, hulls), centres within ±${spread.toFixed(1)}`);
console.log(`build: ${build.toFixed(2)} ms median of 7 (${((build * 1000) / bodies).toFixed(3)} µs per body)`);

const r = rng(7);
const point = () => [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread] as [number, number, number];
const cases: Record<string, () => unknown> = {};
const prepared = Array.from({ length: queries }, () => ({ o: point(), d: randomUnit(r), q: randomRotation(r) }));
let k = 0;
const next = () => prepared[k++ % queries];
cases['raycast (closest)'] = () => { const p = next(); return snap.raycast({ origin: p.o, direction: p.d, maxDistance: 30 }); };
cases['raycastAll'] = () => { const p = next(); return snap.raycastAll({ origin: p.o, direction: p.d, maxDistance: 30 }).hits.length; };
cases['overlap sphere r=1.5'] = () => snap.overlap({ type: 'sphere', radius: 1.5 }, { position: next().o }).hits.length;
cases['overlap box 2x1x3'] = () => { const p = next(); return snap.overlap({ type: 'box', size: [2, 1, 3] }, { position: p.o, rotation: p.q }).hits.length; };
cases['overlap capsule r=.5 h=2'] = () => { const p = next(); return snap.overlap({ type: 'capsule', radius: 0.5, height: 2 }, { position: p.o, rotation: p.q }).hits.length; };
cases['sweep sphere r=.5, 5 m'] = () => { const p = next(); return snap.sweep({ type: 'sphere', radius: 0.5 }, { position: p.o }, p.d, 5); };
cases['sweep capsule r=.5 h=1.5, 5 m'] = () => { const p = next(); return snap.sweep({ type: 'capsule', radius: 0.5, height: 1.5 }, { position: p.o, rotation: p.q }, p.d, 5); };
cases['closestPoint'] = () => snap.closestPoint(next().o);

for (const [name, run] of Object.entries(cases)) {
  for (let i = 0; i < 200; i++) run();
  const times: number[] = [];
  let found = 0;
  for (let rep = 0; rep < 5; rep++) {
    k = 0;
    const t = performance.now();
    for (let i = 0; i < queries; i++) {
      const v = run();
      if (v) found += typeof v === 'number' ? v : 1;
    }
    times.push(performance.now() - t);
  }
  console.log(`${name.padEnd(32)} ${((median(times) * 1000) / queries).toFixed(2).padStart(8)} µs per query (median of 5 runs of ${queries}; ${(found / 5 / queries).toFixed(2)} results per query)`);
}

// The same queries against a world of one shape: what each kernel costs in the hierarchy and in GJK
console.log(`\nper shape: ${bodies} bodies of one shape, the same ${queries} queries each (µs per query, median of 5 runs)`);
const shapeNames = ['box', 'sphere', 'capsule'] as const;
const perShape: Record<string, Record<string, number>> = {};
for (const shape of shapeNames) {
  const w = shape === 'capsule' ? capsuleWorld(1, { capsules: bodies, others: 0, spread, sphereShare: 0 }) : randomWorld(1, { bodies, spread, kinds: [shape] });
  const builtAt: number[] = [];
  let one!: QuerySnapshot;
  for (let rep = 0; rep < 7; rep++) {
    const t = performance.now();
    one = w.snapshot();
    builtAt.push(performance.now() - t);
  }
  const rows: Record<string, () => unknown> = {
    'raycast (closest)': () => { const p = next(); return one.raycast({ origin: p.o, direction: p.d, maxDistance: 30 }); },
    'raycastAll': () => { const p = next(); return one.raycastAll({ origin: p.o, direction: p.d, maxDistance: 30 }).hits.length; },
    'overlap sphere r=1.5': () => one.overlap({ type: 'sphere', radius: 1.5 }, { position: next().o }).hits.length,
    'overlap box 2x1x3': () => { const p = next(); return one.overlap({ type: 'box', size: [2, 1, 3] }, { position: p.o, rotation: p.q }).hits.length; },
    'overlap capsule r=.5 h=2': () => { const p = next(); return one.overlap({ type: 'capsule', radius: 0.5, height: 2 }, { position: p.o, rotation: p.q }).hits.length; },
    'sweep sphere r=.5, 5 m': () => { const p = next(); return one.sweep({ type: 'sphere', radius: 0.5 }, { position: p.o }, p.d, 5); },
    'sweep capsule r=.5 h=1.5, 5 m': () => { const p = next(); return one.sweep({ type: 'capsule', radius: 0.5, height: 1.5 }, { position: p.o, rotation: p.q }, p.d, 5); },
    'closestPoint': () => one.closestPoint(next().o),
  };
  perShape[shape] = { build: (median(builtAt) * 1000) / bodies };
  for (const [name, run] of Object.entries(rows)) {
    for (let i = 0; i < 200; i++) run();
    const times: number[] = [];
    for (let rep = 0; rep < 5; rep++) {
      k = 0;
      const t = performance.now();
      for (let i = 0; i < queries; i++) run();
      times.push(performance.now() - t);
    }
    perShape[shape][name] = (median(times) * 1000) / queries;
  }
}
console.log(`${''.padEnd(32)} ${shapeNames.map((n) => n.padStart(9)).join(' ')}`);
for (const name of Object.keys(perShape.box)) console.log(`${(name === 'build' ? 'build (µs per body)' : name).padEnd(32)} ${shapeNames.map((n) => perShape[n][name].toFixed(2).padStart(9)).join(' ')}`);
console.log('');

// Heap use per query (few enough runs to fit the young generation, so no collection is counted): a miss with a reused ray, a hit (one frozen result and its two vectors)
const gc = (globalThis as { gc?: () => void }).gc;
if (gc) {
  const heap = (run: () => unknown, runs = 20000) => {
    for (let i = 0; i < 100000; i++) run();
    gc();
    const before = process.memoryUsage().heapUsed;
    for (let i = 0; i < runs; i++) run();
    return (process.memoryUsage().heapUsed - before) / runs;
  };
  const far = { origin: [spread * 5, spread * 5, spread * 5] as [number, number, number], direction: [0, 1, 0] as [number, number, number] };
  const into = { origin: [0, 0, 0] as [number, number, number], direction: [0, 1, 0] as [number, number, number] };
  const shape = { type: 'sphere' as const, radius: 1 };
  const pose = { position: [spread * 5, 0, 0] as [number, number, number] };
  console.log(`heap per query, ray that misses: ${heap(() => snap.raycast(far)).toFixed(1)} B; overlap that finds nothing: ${heap(() => snap.overlap(shape, pose)).toFixed(1)} B (its empty result)`);
  console.log(`heap per query, closest ray hit: ${heap(() => snap.raycast(into)).toFixed(1)} B (the result and its vectors)`);
}

if (process.argv.includes('--gpu')) {
  const { device, skip } = await import('../tests-gpu/device.ts');
  if (!device) console.log(`gpu read skipped: ${skip}`);
  else {
    const { World } = await import('../src/lib/world.ts');
    const gpuWorld = await World.create({ device, maxBodies: bodies });
    const g = rng(3);
    for (let i = 0; i < bodies; i++) {
      const position: [number, number, number] = [(g() * 2 - 1) * spread, (g() * 2 - 1) * spread, (g() * 2 - 1) * spread];
      if (i % 2) gpuWorld.addBox({ size: [1, 1, 1], position, fixed: true });
      else gpuWorld.addSphere({ radius: 0.5, position, fixed: true });
    }
    gpuWorld.step();
    await gpuWorld.read();
    const times: number[] = [];
    for (let k = 0; k < 7; k++) {
      const t = performance.now();
      const live = await gpuWorld.querySnapshot();
      times.push(performance.now() - t);
      live.dispose();
    }
    const reads: number[] = [];
    for (let k = 0; k < 7; k++) {
      const t = performance.now();
      await gpuWorld.read();
      reads.push(performance.now() - t);
    }
    console.log(`World.querySnapshot of ${bodies} bodies on Dawn: ${median(times).toFixed(2)} ms median of 7 (read alone: ${median(reads).toFixed(2)} ms)`);
    gpuWorld.destroy();
  }
}
