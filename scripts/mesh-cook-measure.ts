// Cook times and memory for cookTriangleMesh (src/queries/mesh-cook.ts, STE-3343 WC-2): terrain-like grid
// meshes of about 20k, 200k and 1M triangles, indexed (a typical BufferGeometry) and as a triangle soup (three
// vertices a triangle, so the weld does the sharing), one thread. CPU only; the figures are for the machine
// they were run on (the file says which) and say nothing about an M1 or a GTX 1080.
//
// Usage: node --expose-gc --experimental-transform-types --no-warnings scripts/mesh-cook-measure.ts
//          [--runs 5] [--json docs/measurements/<file>.json]
// Other jobs on the machine inflate every time: the load average at the start is recorded, and the
// minimum of the runs is reported beside the median.

import { writeFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';
import { cookTriangleMesh, type CookedMesh } from '../src/queries/mesh-cook.ts';

const args = process.argv.slice(2);
const option = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const runs = Number(option('--runs') ?? 5);

/** An n × n grid of 1 m quads (2n² triangles), heights a smooth bump field (terrain-like), as the design's §8.1 used. */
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

/** The same mesh with every triangle's three positions written out (no shared vertices). */
function soup(m: { positions: Float64Array; indices: Uint32Array }): { positions: Float64Array } {
  const positions = new Float64Array(m.indices.length * 3);
  for (let i = 0; i < m.indices.length; i++) positions.set(m.positions.subarray(3 * m.indices[i], 3 * m.indices[i] + 3), 3 * i);
  return { positions };
}

const bytesOf = (c: CookedMesh) => c.vertices.byteLength + c.triangles.byteLength + c.nodes.byteLength + c.sourceTriangle.byteLength;
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];
const gc = (globalThis as { gc?: () => void }).gc;

const report: Record<string, unknown> = {
  date: new Date().toISOString().slice(0, 10),
  node: process.version,
  cpu: cpus()[0]?.model,
  loadAverageAtStart: loadavg().map((x) => +x.toFixed(2)),
  runs,
  rows: [] as unknown[],
};

console.log(`cookTriangleMesh, ${runs} runs each, load average ${loadavg().map((x) => x.toFixed(1)).join(' ')}`);
console.log('input     triangles  vertices  nodes   depth  min ms  median ms   retained B/tri  (vertices+triangles+nodes+source)  peak RSS MB');
for (const n of [100, 316, 707]) {
  const grid = gridMesh(n);
  for (const kind of ['indexed', 'soup'] as const) {
    const input = kind === 'indexed' ? grid : soup(grid);
    const times: number[] = [];
    let cooked: CookedMesh | null = null;
    for (let r = 0; r < runs; r++) {
      cooked = null;
      gc?.();
      const t0 = performance.now();
      cooked = cookTriangleMesh(input);
      times.push(performance.now() - t0);
    }
    const c = cooked!;
    const row = {
      input: kind,
      triangles: c.triangleCount,
      vertices: c.vertexCount,
      nodes: c.nodeCount,
      depth: c.report.depth,
      minMs: +Math.min(...times).toFixed(1),
      medianMs: +median(times).toFixed(1),
      timesMs: times.map((t) => +t.toFixed(1)),
      retainedBytes: bytesOf(c),
      retainedBytesPerTriangle: +(bytesOf(c) / c.triangleCount).toFixed(1),
      gpuRecordBytesPerTriangle: +((c.vertices.byteLength + c.triangles.byteLength + c.nodes.byteLength) / c.triangleCount).toFixed(1),
      peakRssMbSoFar: +(process.resourceUsage().maxRSS / 1024).toFixed(0),
      report: c.report,
    };
    (report.rows as unknown[]).push(row);
    console.log(
      `${kind.padEnd(8)} ${String(row.triangles).padStart(9)} ${String(row.vertices).padStart(9)} ${String(row.nodes).padStart(7)} ${String(row.depth).padStart(5)} ${String(row.minMs).padStart(7)} ${String(row.medianMs).padStart(9)}   ${String(row.retainedBytesPerTriangle).padStart(6)}  (gpu records ${row.gpuRecordBytesPerTriangle})  ${row.peakRssMbSoFar}`,
    );
  }
}
report.loadAverageAtEnd = loadavg().map((x) => +x.toFixed(2));
const json = option('--json');
if (json) writeFileSync(json, JSON.stringify(report, null, 2) + '\n');
