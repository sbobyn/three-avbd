// Colour counts and adjacency of cloth element graphs (STE-3653, docs/CLOTH_DESIGN.md §1.6 and §6),
// measured today with distance elements standing in for the elements D3 would add. Colouring only sees
// which blocks an element joins, so a triangle element colours as its three edges, and a four-vertex
// bending element (an interior edge and its two opposite vertices) as those edges plus the pair of
// opposite vertices. Each graph is built as distance elements on welded particles in the public World,
// stepped, and the GPU colouring's count read back. Graphs: the deformable bench's mass-spring grid
// stencil; a triangulated plane (Three.js PlaneGeometry) with triangle edges, and with hinge pairs;
// a welded icosphere (valences 5 and 6) the same two ways. Each near 10,000 particles.
//
// Wall time per step is also recorded (10 iterations, default dispatch and the opt-in direct primal with
// the rigid primal skipped), but every graph's elements are distance elements, so the time differences
// come from the colour count and adjacency size, not from element cost. M4 Max only, with whatever else
// is on the GPU (recorded); nothing here is a claim for an M1 or a GTX 1080.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-colours.ts [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const jsonAt = process.argv.indexOf('--json');
const jsonPath = jsonAt > 0 ? process.argv[jsonAt + 1] : null;
const info = device.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

function otherGpuWork(): string[] {
  try {
    const out = execSync(`pgrep -fl "^node .*(scripts/bench|tests-gpu/|direct-primal|dispatch-isolation|cloth-stretch)"`, { encoding: 'utf8' });
    return out.split('\n').filter((l) => l && !l.includes('cloth-colours')).map((l) => l.slice(0, 120));
  } catch {
    return [];
  }
}

interface Graph {
  name: string;
  positions: Float32Array;
  pairs: [number, number][];
}

/** The bench's stencil on an n × n grid: structural, shear, and bend two apart (DEFORMABLE_CASES). */
function gridStencil(n: number, spacing: number): Graph {
  const positions = new Float32Array(n * n * 3);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) positions.set([i * spacing, 2, j * spacing], 3 * (j * n + i));
  const pairs: [number, number][] = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1], [2, 0], [0, 2]]) {
        const k = i + di;
        const l = j + dj;
        if (k >= 0 && k < n && l < n) pairs.push([j * n + i, l * n + k]);
      }
    }
  }
  return { name: `grid stencil ${n}x${n}`, positions, pairs };
}

/** Welded triangles of a geometry: positions and index triples. */
function welded(geometry: THREE.BufferGeometry): { positions: Float32Array; triangles: Uint32Array } {
  const g = geometry.clone();
  g.deleteAttribute('normal');
  g.deleteAttribute('uv');
  const m = mergeVertices(g, 1e-6);
  const positions = new Float32Array(m.getAttribute('position').array);
  const index = m.getIndex();
  const triangles = index ? new Uint32Array(index.array) : Uint32Array.from({ length: positions.length / 3 }, (_, k) => k);
  return { positions, triangles };
}

/** Triangle edges, and with `hinges` also each interior edge's two opposite vertices. */
function meshGraph(name: string, geometry: THREE.BufferGeometry, hinges: boolean): Graph {
  const { positions, triangles } = welded(geometry);
  const key = (a: number, b: number) => (a < b ? a * 0x100000 + b : b * 0x100000 + a);
  const edges = new Map<number, number[]>(); // edge -> opposite vertices
  for (let t = 0; t < triangles.length; t += 3) {
    const v = [triangles[t], triangles[t + 1], triangles[t + 2]];
    for (let e = 0; e < 3; e++) {
      const a = v[e];
      const b = v[(e + 1) % 3];
      const k = key(a, b);
      const list = edges.get(k) ?? [];
      list.push(v[(e + 2) % 3]);
      edges.set(k, list);
    }
  }
  const pairs: [number, number][] = [];
  const seen = new Set<number>();
  for (const k of edges.keys()) {
    pairs.push([Math.floor(k / 0x100000), k % 0x100000]);
    seen.add(k);
  }
  let hingeCount = 0;
  if (hinges) {
    for (const opposite of edges.values()) {
      if (opposite.length !== 2) continue;
      hingeCount++;
      const k = key(opposite[0], opposite[1]);
      if (seen.has(k)) continue; // a degenerate fan: already an edge
      seen.add(k);
      pairs.push([opposite[0], opposite[1]]);
    }
  }
  return { name: `${name}${hinges ? ` + ${hingeCount} hinge pairs` : ''} (${triangles.length / 3} triangles, ${edges.size} edges)`, positions, pairs };
}

interface Row {
  graph: string;
  particles: number;
  elements: number;
  adjacencyMean: number;
  adjacencyMax: number;
  colors: number;
  clashes: number;
  msPerStep: number;
  msPerStepDirect: number;
}

async function measure(graph: Graph): Promise<Row> {
  const n = graph.positions.length / 3;
  const degree = new Uint32Array(n);
  for (const [a, b] of graph.pairs) {
    degree[a]++;
    degree[b]++;
  }
  const time = async (direct: boolean) => {
    const world = await World.create({ device: device!, maxBodies: 4, maxParticles: n, dt: 1 / 60, iterations: 10, ...(direct ? { dispatch: { directPrimal: true, skipRigidPrimal: true } } : {}) });
    world.gravity = [0, 0, 0];
    const set = world.addParticles({ positions: graph.positions, mass: 1e-3, radius: 0.004, friction: 0.3 })!;
    world.addDistanceConstraints(set, graph.pairs, { stiffness: 2e4 });
    // Long enough for the World's periodic counters readback to grow the colour cap (it starts small
    // and adapts; read too early, a graph shows the starting cap with clashes)
    for (let k = 0; k < 300; k++) {
      world.update(1 / 60);
      if (k % 10 === 9) await device!.queue.onSubmittedWorkDone();
    }
    await world.read();
    const counters = await world.solver.readCounters();
    const samples: number[] = [];
    for (let b = 0; b < 12; b++) {
      const t = performance.now();
      for (let k = 0; k < 10; k++) world.update(1 / 60);
      await device!.queue.onSubmittedWorkDone();
      samples.push((performance.now() - t) / 10);
    }
    world.destroy();
    samples.sort((a, b) => a - b);
    return { colors: counters.colors, clashes: counters.clashes, ms: samples[samples.length >> 1] };
  };
  const base = await time(false);
  const direct = await time(true);
  return {
    graph: graph.name,
    particles: n,
    elements: graph.pairs.length,
    adjacencyMean: (2 * graph.pairs.length) / n,
    adjacencyMax: Math.max(...degree),
    colors: base.colors,
    clashes: base.clashes,
    msPerStep: base.ms,
    msPerStepDirect: direct.ms,
  };
}

const plane = new THREE.PlaneGeometry(1, 1, 99, 99); // 100 × 100 vertices
const sphere = new THREE.IcosahedronGeometry(1, 30); // 10·31² + 2 = 9,612 vertices welded
const graphs: Graph[] = [
  gridStencil(100, 0.01),
  meshGraph('plane 100x100', plane, false),
  meshGraph('plane 100x100', plane, true),
  meshGraph('icosphere 9.6k', sphere, false),
  meshGraph('icosphere 9.6k', sphere, true),
];
const seen = new Set<string>();
const rows: Row[] = [];
const started = new Date().toISOString();
for (const g of graphs) {
  for (const l of otherGpuWork()) seen.add(l);
  const r = await measure(g);
  rows.push(r);
  console.log(
    `${r.graph.padEnd(78)} V ${String(r.particles).padStart(6)} elements ${String(r.elements).padStart(6)} adj ${r.adjacencyMean.toFixed(1)} (max ${r.adjacencyMax}) colours ${r.colors} clashes ${r.clashes} | ${r.msPerStep.toFixed(2)} ms/step, direct+skip ${r.msPerStepDirect.toFixed(2)}`,
  );
}
for (const l of otherGpuWork()) seen.add(l);
const otherWork = [...seen];
console.log(otherWork.length ? `other GPU work seen during the run (${otherWork.length}): wall times carry that load` : 'no other GPU work seen');
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({ script: 'scripts/cloth-colours.ts', started, adapter, otherWork, rows }, null, 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
