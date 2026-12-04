// Build and per-query cost of the mesh query paths (STE-3343 WC-7), terrain-like grid meshes of about 20k, 200k
// and 1M triangles, one thread, CPU only; the numbers are for the machine they were run on (the file says
// which) and say nothing about an M1 or a GTX 1080:
//   old     StaticQueryScene.addMesh: the scene's own TriangleBvh built from arrays of arrays
//   cooked  cookTriangleMesh, then StaticQueryScene.addCookedMesh (adopting the cook's arrays and tree)
//   snap    the query snapshot's mesh kernels (ray, overlap, sweep, closest point) on the same cook
// The queries are the same on every path (seeded, in the world over the terrain: downward rays, 0.5 m sphere
// overlaps, 0.3 m sphere sweeps of 4 m), the mean over `--queries` of them after a warm-up.
//
// Usage: node --expose-gc --experimental-transform-types --no-warnings scripts/mesh-queries-measure.ts
//          [--runs 3] [--queries 3000] [--json docs/measurements/<file>.json]
// Other jobs on the machine inflate every time: the load average at the start and end is recorded.

import { writeFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';
import { StaticQueryScene } from '../src/queries/scene.ts';
import { cookTriangleMesh, type CookedMesh } from '../src/queries/mesh-cook.ts';
import { QuerySnapshot } from '../src/lib/query-snapshot.ts';
import { cookedMeshPose } from '../src/queries/snapshot/mesh.ts';
import type { Body } from '../src/lib/world.ts';

const args = process.argv.slice(2);
const option = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const runs = Number(option('--runs') ?? 3);
const queries = Number(option('--queries') ?? 3000);

/** The cook measurement's grid: n x n quads of 1 m, heights a smooth bump field. */
function gridMesh(n: number): { positions: Float64Array; indices: Uint32Array } {
  const v = n + 1;
  const positions = new Float64Array(v * v * 3);
  for (let j = 0; j < v; j++) {
    for (let i = 0; i < v; i++) {
      const k = 3 * (j * v + i);
      positions[k] = i - n / 2;
      positions[k + 1] = 0.5 * Math.sin(i * 0.21) * Math.cos(j * 0.17);
      positions[k + 2] = j - n / 2;
    }
  }
  const indices = new Uint32Array(n * n * 6);
  let o = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a = j * v + i, b = a + 1, c = a + v, d = c + 1;
      indices.set([a, c, b, b, c, d], o);
      o += 6;
    }
  }
  return { positions, indices };
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const gc = (globalThis as { gc?: () => void }).gc;
const heap = () => {
  gc?.();
  const m = process.memoryUsage();
  return m.heapUsed + m.arrayBuffers;
};
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];
const timeIt = (fn: () => void): number => {
  const t0 = performance.now();
  fn();
  return performance.now() - t0;
};
/** Mean microseconds of fn(i) over n calls after n / 10 warm-up calls; the best of three passes (a pass is the whole set). */
function perQuery(n: number, fn: (i: number) => void): number {
  for (let i = 0; i < Math.max(50, n / 10); i++) fn(i % n);
  let best = Infinity;
  for (let pass = 0; pass < 3; pass++) best = Math.min(best, timeIt(() => { for (let i = 0; i < n; i++) fn(i); }));
  return (best * 1000) / n;
}

const report: Record<string, unknown> = {
  date: new Date().toISOString().slice(0, 10),
  node: process.version,
  cpu: cpus()[0]?.model,
  loadAverageAtStart: loadavg().map((x) => +x.toFixed(2)),
  runs,
  queries,
  gc: Boolean(gc),
  rows: [] as unknown[],
};
console.log(`mesh query paths, ${runs} builds each, ${queries} queries, load average ${loadavg().map((x) => x.toFixed(1)).join(' ')}${gc ? '' : ' (no --expose-gc: heap not measured)'}`);

for (const n of [100, 316, 707]) {
  const raw = gridMesh(n);
  const triangles = raw.indices.length / 3;
  const half = n / 2 - 2;
  const r = rng(n);
  const xs = Array.from({ length: queries }, () => (r() * 2 - 1) * half);
  const zs = Array.from({ length: queries }, () => (r() * 2 - 1) * half);
  const surface = (x: number, z: number) => 0.5 * Math.sin((x + n / 2) * 0.21) * Math.cos((z + n / 2) * 0.17);
  const tilt = Array.from({ length: queries }, () => [(r() - 0.5) * 0.3, -1, (r() - 0.5) * 0.3] as [number, number, number]);

  // Old: the scene's own build
  const oldTimes: number[] = [];
  let own: StaticQueryScene | null = null;
  let oldHeap = 0;
  for (let run = 0; run < runs; run++) {
    own?.destroy();
    own = null;
    const before = heap();
    own = new StaticQueryScene();
    oldTimes.push(timeIt(() => own!.addMesh({ positions: raw.positions, indices: raw.indices })));
    if (run === runs - 1) oldHeap = heap() - before;
  }
  // Cooked: the cook, then the scene adopting it
  const cookTimes: number[] = [];
  const adoptTimes: number[] = [];
  let cook: CookedMesh | null = null;
  let cooked: StaticQueryScene | null = null;
  let cookedHeap = 0;
  for (let run = 0; run < runs; run++) {
    cooked?.destroy();
    cooked = null;
    cook = null;
    const before = heap();
    cookTimes.push(timeIt(() => { cook = cookTriangleMesh(raw); }));
    cooked = new StaticQueryScene();
    adoptTimes.push(timeIt(() => cooked!.addCookedMesh(cook!)));
    if (run === runs - 1) cookedHeap = heap() - before;
  }
  const c = cook as unknown as CookedMesh;
  const pose = cookedMeshPose(c);
  const source = { stepCount: 0 };
  const handle = { id: 1, shape: 'mesh', size: [n, 2, n], hull: null, mesh: c, group: 1, alive: true, world: source } as unknown as Body;
  const snap = QuerySnapshot.create({ source, step: 0, handles: [handle], pose, hullsCollide: true });

  const sphere = { type: 'sphere', radius: 0.5 } as const;
  const box = { type: 'box', size: [1, 0.6, 0.8] } as const;
  const capsule = { type: 'capsule', radius: 0.3, height: 0.8 } as const;
  const sweepSphere = { type: 'sphere', radius: 0.3 } as const;
  const sweepCapsule = { type: 'capsule', radius: 0.3, height: 0.8 } as const;
  let sink = 0;
  const q = (scene: StaticQueryScene) => ({
    raycast: perQuery(queries, (i) => { sink += scene.raycast([xs[i], 6, zs[i]], tilt[i])?.distance ?? 0; }),
    overlapSphere: perQuery(queries, (i) => { sink += scene.overlapSphere([xs[i], surface(xs[i], zs[i]) + 0.2, zs[i]], 0.5).hits.length; }),
    sweepSphere: perQuery(queries, (i) => { const s = scene.sweepSphere({ center: [xs[i], 4, zs[i]], radius: 0.3, translation: [0.4, -4, 0.3] }); sink += s.status === 'hit' ? s.hit.fraction : 0; }),
  });
  const oldQ = q(own!);
  const cookedQ = q(cooked!);
  const snapQ = {
    raycast: perQuery(queries, (i) => { sink += snap.raycast({ origin: [xs[i], 6, zs[i]], direction: tilt[i] })?.distance ?? 0; }),
    overlapSphere: perQuery(queries, (i) => { sink += snap.overlap(sphere, { position: [xs[i], surface(xs[i], zs[i]) + 0.2, zs[i]] }).hits.length; }),
    overlapBox: perQuery(queries, (i) => { sink += snap.overlap(box, { position: [xs[i], surface(xs[i], zs[i]) + 0.2, zs[i]] }).hits.length; }),
    overlapCapsule: perQuery(queries, (i) => { sink += snap.overlap(capsule, { position: [xs[i], surface(xs[i], zs[i]) + 0.4, zs[i]] }).hits.length; }),
    sweepSphere: perQuery(queries, (i) => { sink += snap.sweep(sweepSphere, { position: [xs[i], 4, zs[i]] }, [0.4, -4, 0.3], 4)?.distance ?? 0; }),
    sweepCapsule: perQuery(queries, (i) => { sink += snap.sweep(sweepCapsule, { position: [xs[i], 4, zs[i]] }, [0.4, -4, 0.3], 4)?.distance ?? 0; }),
    closestPoint: perQuery(queries, (i) => { sink += snap.closestPoint([xs[i], surface(xs[i], zs[i]) + 0.8, zs[i]])?.distance ?? 0; }),
  };
  const row = {
    triangles,
    oldBuildMs: { min: +Math.min(...oldTimes).toFixed(0), median: +median(oldTimes).toFixed(0) },
    cookMs: { min: +Math.min(...cookTimes).toFixed(0), median: +median(cookTimes).toFixed(0) },
    adoptMs: { min: +Math.min(...adoptTimes).toFixed(0), median: +median(adoptTimes).toFixed(0) },
    cookedTotalMs: +(Math.min(...cookTimes) + Math.min(...adoptTimes)).toFixed(0),
    heapBytesPerTriangle: gc ? { old: +(oldHeap / triangles).toFixed(1), cooked: +(cookedHeap / triangles).toFixed(1) } : null,
    queryMicroseconds: {
      old: Object.fromEntries(Object.entries(oldQ).map(([k, v]) => [k, +v.toFixed(2)])),
      cooked: Object.fromEntries(Object.entries(cookedQ).map(([k, v]) => [k, +v.toFixed(2)])),
      snapshot: Object.fromEntries(Object.entries(snapQ).map(([k, v]) => [k, +v.toFixed(2)])),
    },
    sink: sink > 0,
  };
  (report.rows as unknown[]).push(row);
  console.log(JSON.stringify(row));
}
report.loadAverageAtEnd = loadavg().map((x) => +x.toFixed(2));
const json = option('--json');
if (json) writeFileSync(json, JSON.stringify(report, null, 2) + '\n');
