// Host cost of `World.addCloth` (D3-1, STE-3653, docs/CLOTH_DESIGN.md §6.4 and §9): wall time and
// allocation of building a cloth from a triangulated plane of about 10k, 100k and 1M triangles, with
// and without cross springs for bending, split into the topology extraction (weld, edges, hinges,
// areas), the whole `addCloth` (adding the particles and the distance constraints through the public
// World), the one-rings and draw geometry `ClothMesh` builds, and `Cloth.repaint` of the stiffness.
// Nothing is stepped or drawn: this is host JavaScript, with a real Dawn device behind the World.
// M4 Max only; nothing here is a claim for an M1 or a GTX 1080.
//
// Run: node --expose-gc --experimental-transform-types --no-warnings scripts/cloth-add-cost.ts [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { getHeapStatistics } from 'node:v8';
import * as THREE from 'three';
import { buildClothTopology, oneRings } from '../src/lib/cloth-topology.ts';
import { clothGeometry } from '../src/lib/mesh.ts';
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gc = (globalThis as { gc?: () => void }).gc;
if (!gc) console.log('(run with --expose-gc for retained-memory figures)');
const jsonAt = process.argv.indexOf('--json');
const jsonPath = jsonAt > 0 ? process.argv[jsonAt + 1] : null;
const info = device.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
const busy = (() => {
  try {
    return execSync('pgrep -fl "^node .*(scripts/|tests-gpu/|tests/)"', { encoding: 'utf8' }).split('\n').filter((l) => l && !l.includes('cloth-add-cost')).map((l) => l.slice(0, 100));
  } catch {
    return [];
  }
})();
if (busy.length) console.log(`other node jobs running: ${busy.length}`);

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const mb = (n: number) => +(n / 2 ** 20).toFixed(1);
const ms = (n: number) => +n.toFixed(2);

/** Run `fn` `runs` times: median wall time (ms), the bytes V8 allocated on its heap in a run, and the array buffer bytes it left alive. */
function measure<T>(runs: number, fn: () => T, release: (value: T) => void = () => {}) {
  const times: number[] = [];
  let allocated = 0;
  let retained = 0;
  for (let r = 0; r < runs; r++) {
    gc?.();
    const before = getHeapStatistics().total_allocated_bytes;
    const buffers = process.memoryUsage().arrayBuffers;
    const heap = process.memoryUsage().heapUsed;
    const t0 = performance.now();
    const value = fn();
    times.push(performance.now() - t0);
    allocated = getHeapStatistics().total_allocated_bytes - before;
    retained = process.memoryUsage().arrayBuffers - buffers + (process.memoryUsage().heapUsed - heap);
    release(value);
  }
  return { ms: ms(median(times)), runsMs: times.map(ms), heapAllocatedMB: mb(allocated), retainedMB: mb(retained) };
}

const rows: Record<string, unknown>[] = [];
for (const [triangles, runs] of [[10_000, 7], [100_000, 5], [1_000_000, 3]] as const) {
  // A square plane of 2 n² triangles
  const n = Math.round(Math.sqrt(triangles / 2));
  const geometry = new THREE.PlaneGeometry(n * 0.01, n * 0.01, n, n);
  const positions = Float64Array.from(geometry.getAttribute('position').array);
  const index = geometry.index!.array;
  const V = (n + 1) ** 2;
  for (const bend of [0, 400]) {
    const world = await World.create({ device, maxBodies: 4, maxParticles: V });
    const topology = measure(runs, () => buildClothTopology(positions, index));
    const whole = measure(runs, () => world.addCloth(geometry, { bend, thickness: 0.003 })!, (c) => c.remove());
    // One kept for the draw geometry and repaint
    const cloth = world.addCloth(geometry, { bend, thickness: 0.003 })!;
    const t = cloth.topology;
    const rings = measure(Math.min(runs, 3), () => oneRings(t));
    const draw = measure(Math.min(runs, 3), () => clothGeometry(cloth).geometry, (g) => g.dispose());
    const values = Float32Array.from({ length: (n + 1) ** 2 }, (_, v) => 0.5 + ((v * 2654435761) % 1000) / 1000);
    const repaint = measure(Math.min(runs, 3), () => cloth.repaint({ stiffness: values }));
    const flat = measure(Math.min(runs, 3), () => cloth.repaint({ stiffness: new Float32Array(V).fill(1) }));
    const row = {
      triangles: index.length / 3,
      vertices: V,
      bend,
      particles: t.particleCount,
      edges: t.edges.length / 2,
      bendPairs: t.bendPairs.length / 2,
      constraintsMade: cloth.groups.reduce((s, g) => s + g.constraints.count, 0),
      topology,
      addCloth: whole,
      oneRings: rings,
      clothMeshGeometry: draw,
      repaintPainted: repaint,
      repaintUniform: flat,
    };
    rows.push(row);
    console.log(`${row.triangles} triangles, ${V} vertices, bend ${bend}: topology ${topology.ms} ms (${topology.heapAllocatedMB} MB heap, ${topology.retainedMB} MB kept); addCloth ${whole.ms} ms (${whole.heapAllocatedMB} MB heap allocated, ${whole.retainedMB} MB kept, ${row.constraintsMade} constraints); one-rings ${rings.ms} ms; draw geometry ${draw.ms} ms; repaint ${repaint.ms} ms (painted), ${flat.ms} ms (uniform)`);
    cloth.remove();
    world.destroy();
    geometry.dispose();
  }
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: '2026-12-03', adapter, node: process.version, otherJobs: busy.length, rows }, null, 2));
