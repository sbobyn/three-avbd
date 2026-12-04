// Measurements for docs/WORLD_COLLIDERS_DESIGN.md (STE-3343): what the existing code costs today, to
// ground the design's estimates for static triangle meshes, heightfields and compounds. Nothing here
// is a mesh collider (none exists); it times the pieces the design reuses or replaces.
//
// CPU part (no GPU): the CPU triangle BVH of src/queries/bvh.ts (build time, nodes, depth) and the
// StaticQueryScene queries over terrain-like grid meshes, plus a throwaway edge-adjacency cook (the
// design's §1.4 "active edge" flags), which lives only in this script.
// GPU part (headless Dawn): the device's limits, and the 3D solver's collision phase (median of
// timestamp-queried steps, coarse) and wall time per step with the queue kept busy, for N spheres or
// boxes resting on one large fixed slab and on the same floor split into 64 large fixed tiles, with
// contact reuse on (default) and off. Other GPU jobs seen at the start of each row are recorded.
//
// Usage: node --expose-gc --experimental-transform-types --no-warnings scripts/world-colliders-measure.ts
//          [--cpu-only] [--gpu-only] [--big] [--sizes 4000,16000,64000] [--json docs/measurements/<file>.json]
//   --big adds a 1M-triangle mesh to the CPU part (slow: the BVH sorts per node).
// Check `pgrep -fl "bench3d|bench2d"` first: other GPU work on the machine inflates the GPU numbers.

import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';
import { TriangleBvh } from '../src/queries/bvh.ts';
import type { Triangle } from '../src/queries/geometry.ts';
import { StaticQueryScene } from '../src/queries/scene.ts';

const args = process.argv.slice(2);
const flag = (name: string) => args.includes(name);
const option = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : undefined;
};
const report: Record<string, unknown> = {
  date: new Date().toISOString().slice(0, 10),
  node: process.version,
  cpu: cpus()[0]?.model,
  loadAverageAtStart: loadavg().map((x) => +x.toFixed(2)),
};

/** Deterministic pseudo-random numbers in [0, 1). */
function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32);
}

/** An n × n grid of 1 m quads (2n² triangles), heights a smooth bump field (terrain-like). */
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

function triangles(m: { positions: Float64Array; indices: Uint32Array }): Triangle[] {
  const p = m.positions;
  const out: Triangle[] = [];
  for (let t = 0; t < m.indices.length; t += 3) {
    const at = (k: number): [number, number, number] => [p[3 * m.indices[t + k]], p[3 * m.indices[t + k] + 1], p[3 * m.indices[t + k] + 2]];
    out.push([at(0), at(1), at(2)]);
  }
  return out;
}

function depth(bvh: TriangleBvh): number {
  let max = 0;
  const stack: [number, number][] = bvh.nodes.length ? [[0, 1]] : [];
  while (stack.length) {
    const [id, d] = stack.pop()!;
    max = Math.max(max, d);
    if (bvh.nodes[id * 4 + 3] === 0) stack.push([bvh.nodes[id * 4], d + 1], [bvh.nodes[id * 4 + 1], d + 1]);
  }
  return max;
}

/**
 * The design's cook step (§1.4), prototyped: edge adjacency from an indexed mesh (shared vertex
 * indices, so welded input), and per triangle three "active edge" bits: an edge is active unless a
 * neighbour shares it and the two faces are within `cosFlat` of coplanar or form a concave crease.
 */
function cookActiveEdges(m: { positions: Float64Array; indices: Uint32Array }, cosFlat = Math.cos((5 * Math.PI) / 180)): { flags: Uint8Array; boundary: number; nonManifold: number } {
  const p = m.positions, idx = m.indices, T = idx.length / 3;
  const normals = new Float64Array(3 * T);
  for (let t = 0; t < T; t++) {
    const a = 3 * idx[3 * t], b = 3 * idx[3 * t + 1], c = 3 * idx[3 * t + 2];
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    normals[3 * t] = nx / l; normals[3 * t + 1] = ny / l; normals[3 * t + 2] = nz / l;
  }
  const edges = new Map<number, number>();
  const neighbour = new Int32Array(3 * T).fill(-1);
  let nonManifold = 0;
  const V = p.length / 3;
  for (let t = 0; t < T; t++) {
    for (let e = 0; e < 3; e++) {
      const i0 = idx[3 * t + e], i1 = idx[3 * t + ((e + 1) % 3)];
      const key = Math.min(i0, i1) * V + Math.max(i0, i1);
      const other = edges.get(key);
      if (other === undefined) edges.set(key, 3 * t + e);
      else if (other < 0) nonManifold++;
      else {
        neighbour[3 * t + e] = other;
        neighbour[other] = 3 * t + e;
        edges.set(key, -1);
      }
    }
  }
  const flags = new Uint8Array(T);
  let boundary = 0;
  for (let t = 0; t < T; t++) {
    for (let e = 0; e < 3; e++) {
      const other = neighbour[3 * t + e];
      if (other < 0) { flags[t] |= 1 << e; boundary++; continue; }
      const u = Math.floor(other / 3);
      const cos = normals[3 * t] * normals[3 * u] + normals[3 * t + 1] * normals[3 * u + 1] + normals[3 * t + 2] * normals[3 * u + 2];
      if (cos >= cosFlat) continue;
      // Convex if the neighbour's far vertex lies below this triangle's plane
      const far = 3 * idx[3 * u + ((other % 3) + 2) % 3], a = 3 * idx[3 * t];
      const s = (p[far] - p[a]) * normals[3 * t] + (p[far + 1] - p[a + 1]) * normals[3 * t + 1] + (p[far + 2] - p[a + 2]) * normals[3 * t + 2];
      if (s < 0) flags[t] |= 1 << e;
    }
  }
  return { flags, boundary, nonManifold };
}

/** Other node processes that use the GPU on this machine (benches, GPU tests, measurement scripts), by script name. */
function otherGpuJobs(): string[] {
  const lines = execSync('ps -eo command', { encoding: 'utf8' }).split('\n');
  return lines.filter((l) => /^node .*(scripts\/\S+\.ts|--test)/.test(l) && !l.includes('world-colliders-measure')).map((l) => (l.match(/scripts\/\S+\.ts|tests-gpu\S*|--test/) ?? [''])[0]);
}

function time<T>(fn: () => T): [T, number] {
  const t0 = performance.now();
  const r = fn();
  return [r, performance.now() - t0];
}

if (!flag('--gpu-only')) {
  const sizes = [32, 100, 316, ...(flag('--big') ? [707] : [])];
  const rows: Record<string, unknown>[] = [];
  for (const n of sizes) {
    const mesh = gridMesh(n);
    const tris = triangles(mesh);
    const [bvh, buildMs] = time(() => new TriangleBvh(tris));
    const [cook, cookMs] = time(() => cookActiveEdges(mesh));
    let active = 0;
    for (const f of cook.flags) active += (f & 1) + ((f >> 1) & 1) + ((f >> 2) & 1);
    const gc = (globalThis as { gc?: () => void }).gc;
    gc?.();
    const heap0 = process.memoryUsage().heapUsed;
    const scene = new StaticQueryScene();
    const [, addMs] = time(() => scene.addMesh({ positions: mesh.positions, indices: mesh.indices }));
    gc?.();
    const heapBytes = gc ? process.memoryUsage().heapUsed - heap0 : NaN;
    const rand = random(7);
    const Q = 2000;
    const origins = Array.from({ length: Q }, () => [(rand() - 0.5) * n, 5, (rand() - 0.5) * n]);
    const [, rayMs] = time(() => { for (const o of origins) scene.raycast(o, [0, -1, 0], { maxDistance: 20 }); });
    const [, overlapMs] = time(() => { for (const o of origins) scene.overlapSphere([o[0], 0.2, o[2]], 0.5, { maxResults: 16 }); });
    const [, sweepMs] = time(() => { for (const o of origins) scene.sweepSphere({ center: [o[0], 2, o[2]], radius: 0.3, translation: [1, -3, 0] }); });
    const row = {
      triangles: tris.length,
      vertices: mesh.positions.length / 3,
      bvhBuildMs: +buildMs.toFixed(1),
      bvhNodes: bvh.nodes.length / 4,
      bvhDepth: depth(bvh),
      cookAdjacencyMs: +cookMs.toFixed(1),
      activeEdgeFraction: +(active / (3 * tris.length)).toFixed(4),
      boundaryEdges: cook.boundary,
      nonManifoldEdges: cook.nonManifold,
      staticQuerySceneAddMs: +addMs.toFixed(1),
      // JS heap the scene's mesh holds (with --expose-gc; NaN without), bytes per triangle
      staticQuerySceneHeapBytesPerTriangle: +(heapBytes / tris.length).toFixed(1),
      raycastUs: +((rayMs * 1000) / Q).toFixed(2),
      overlapSphereUs: +((overlapMs * 1000) / Q).toFixed(2),
      sweepSphereUs: +((sweepMs * 1000) / Q).toFixed(2),
    };
    rows.push(row);
    console.log(JSON.stringify(row));
  }
  report.cpu_meshes = rows;
}

if (!flag('--cpu-only')) {
  const { create, globals } = await import('webgpu');
  Object.assign(globalThis, globals);
  const gpu = create([]);
  const adapter = await gpu.requestAdapter();
  if (!adapter) {
    console.log('no adapter: GPU part skipped');
    report.gpu = 'skipped: no adapter';
  } else {
    const L = adapter.limits;
    const info = adapter.info;
    report.adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ');
    report.adapterLimits = {
      maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxBindGroups: L.maxBindGroups,
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    };
    const plain = await adapter.requestDevice();
    report.defaultDeviceLimits = {
      maxStorageBuffersPerShaderStage: plain.limits.maxStorageBuffersPerShaderStage,
      maxStorageBufferBindingSize: plain.limits.maxStorageBufferBindingSize,
      maxBufferSize: plain.limits.maxBufferSize,
      maxBindGroups: plain.limits.maxBindGroups,
    };
    plain.destroy();
    console.log('adapter', report.adapter, JSON.stringify(report.adapterLimits), 'default device', JSON.stringify(report.defaultDeviceLimits));

    const { device } = await import('../tests-gpu/device.ts');
    if (!device) throw new Error('tests-gpu/device.ts gave no device');
    const { Solver } = await import('../src/avbd3d/ref/solver.ts');
    const { Rigid } = await import('../src/avbd3d/ref/body.ts');
    const { sphere } = await import('../src/avbd3d/shapes.ts');
    const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');

    /** N bodies on a 1 m pitch square grid resting on the floor (top face z = 0.5); the floor one slab or 8 × 8 tiles. */
    const build = (n: number, shape: 'sphere' | 'box', tiles: 1 | 64) => {
      const ref = new Solver();
      ref.iterations = 4;
      const side = Math.ceil(Math.sqrt(n));
      const extent = Math.max(200, 2 * side);
      if (tiles === 1) new Rigid(ref, [extent, extent, 1], 0, 0.5, [0, 0, 0]);
      else {
        const t = extent / 8;
        for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) new Rigid(ref, [t, t, 1], 0, 0.5, [(x - 3.5) * t, (y - 3.5) * t, 0]);
      }
      for (let k = 0; k < n; k++) {
        const x = (k % side) - side / 2, y = Math.floor(k / side) - side / 2;
        if (shape === 'sphere') sphere(ref, 0.25, 1, 0.5, [x, y, 0.75]);
        else new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [x, y, 0.75]);
      }
      return ref;
    };
    const median = (a: number[]) => a.slice().sort((x, y) => x - y)[a.length >> 1];
    const rows: Record<string, unknown>[] = [];
    const sizes = (option('--sizes') ?? '4000,16000,64000').split(',').map(Number);
    for (const shape of ['sphere', 'box'] as const) {
      for (const n of sizes) {
        for (const tiles of [1, 64] as const) {
          for (const reuse of [true, false]) {
            const others = otherGpuJobs();
            const ref = build(n, shape, tiles);
            const solver = new GpuSolver3D(device, ref, { bodyCapacity: ref.bodies.length + 16 });
            solver.params.reuseContacts = reuse;
            for (let i = 0; i < 120; i++) {
              solver.step();
              if (i % 30 === 29) solver.adapt(await solver.readCounters());
            }
            await device.queue.onSubmittedWorkDone();
            // Wall time per step with the queue kept busy (batches of 20 steps), median of 7 batches
            const batches: number[] = [];
            for (let b = 0; b < 7; b++) {
              const t0 = performance.now();
              for (let i = 0; i < 20; i++) solver.step();
              await device.queue.onSubmittedWorkDone();
              batches.push((performance.now() - t0) / 20);
            }
            // Timestamp-queried isolated steps: coarse here (see the note in the report)
            const profiles: { total: number; collision: number }[] = [];
            for (let i = 0; i < 21; i++) {
              solver.profileNextStep((p) => profiles.push(p));
              solver.step();
              await device.queue.onSubmittedWorkDone();
              await new Promise((r) => setTimeout(r, 2));
            }
            const c = await solver.readCounters();
            const collision = profiles.length ? median(profiles.map((p) => p.collision)) : NaN;
            const row = {
              shape, bodies: n, floorTiles: tiles, reuseContacts: reuse,
              pairs: c.pairs, manifolds: c.manifolds, contacts: c.contacts, overflow: c.overflow,
              wallMsPerStep: +median(batches).toFixed(3),
              wallMsSpread: [+Math.min(...batches).toFixed(3), +Math.max(...batches).toFixed(3)],
              timestampCollisionMs: +collision.toFixed(4),
              timestampStepMs: profiles.length ? +median(profiles.map((p) => p.total)).toFixed(4) : NaN,
              otherGpuJobsAtStart: others,
            };
            rows.push(row);
            console.log(JSON.stringify(row));
            solver.destroy();
          }
        }
      }
    }
    report.gpu_collision = rows;
    report.loadAverageAtEnd = loadavg().map((x) => +x.toFixed(2));
  }
}

const json = option('--json');
if (json) {
  writeFileSync(json, `${JSON.stringify(report, null, 1)}\n`);
  console.log(`wrote ${json}`);
}
process.exit(0);
