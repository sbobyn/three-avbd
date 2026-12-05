// Shared by the clashFallback 'chunks' GPU tests (STE-3768, src/avbd3d/gpu/wgsl-clash-chunks.ts): read a solver's
// colouring back after a step and check, on the CPU, the invariant the chunk fallback rests on, and the bitmap it
// marks. Not a test file itself.
//
// (a) every edge between two bodies of one bucket colour has a pending end (the colouring's own property: a failure
//     is a finding about the present fallback too);
// (b) both ends of every such edge lie in chunks the bitmap marks dirty.
// Edges are the topology's own: each body's adjacency list (constraint ids, from the adjacency buffer), resolved to
// the other end through the joint info (joints) or the manifolds the step wrote (contacts), as wgsl-topology.ts
// `neighbour` does; only bodies in a colour bucket (the dynamic ones) count. Two-endpoint constraints only (no
// bending, aero or tet elements).
import assert from 'node:assert/strict';
import { COLOR_WG, MAX_COLORS, NO_COLOR } from '../src/core/gpu-layout.ts';
import { MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import type { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';

interface Inner {
  bodyCapacity: number;
  particleBase: number;
  particleCapacity: number;
  primalLanes: [number, number, number];
  jointCount: number;
  bendingCode: boolean;
  storage: { colorBuffer: GPUBuffer; adjBuffer: GPUBuffer; infoBuffer: GPUBuffer; counterBuffer: GPUBuffer };
}

const PENDING = 256; // src/core/gpu-layout.ts

export async function words(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new Uint32Array(staging.getMappedRange().slice(0));
  } finally {
    staging.destroy();
  }
}

export interface ClashCheck {
  /** Bodies pending after the step's colouring, and those among them with no colour (solved in the cap's last). */
  pending: number;
  uncoloured: number;
  /** Edges within one bucket colour (each counted from both ends), and those with one pending end whose ends lie in two chunks. */
  sameColourEdges: number;
  splitEdges: number;
  /** Chunks marked dirty, and chunks in all. */
  dirtyChunks: number;
  chunks: number;
}

/**
 * Check (a) and (b) on `gpu` after its last step (`bitmap`: the solver has clashFallback 'chunks'; without it only
 * (a) is checked). Throws with the first failing edge.
 */
export async function checkClashInvariant(device: GPUDevice, gpu: GpuSolver3D, bitmap = true): Promise<ClashCheck> {
  const s = gpu as unknown as Inner;
  assert.equal(s.bendingCode, false, 'two-endpoint constraints only');
  const cap = s.bodyCapacity;
  const color = await words(device, s.storage.colorBuffer);
  const adj = await words(device, s.storage.adjBuffer);
  const info = new Int32Array((await words(device, s.storage.infoBuffer)).buffer);
  const manifolds = await words(device, gpu.buffers().manifolds.written);
  const groups = Math.ceil(cap / COLOR_WG);
  const starts = 2 * cap, list = 2 * cap + 65, hist = 3 * cap + 65, bits = hist + MAX_COLORS * groups + 1;
  if (bitmap) assert.equal(color.length, bits + (groups * COLOR_WG) / 32, 'the colour buffer ends in the bitmap');
  const lanes = (n: number) => (n >= s.primalLanes[0] ? 1 : n >= s.primalLanes[1] ? 2 : n >= s.primalLanes[2] ? 4 : 8);
  // Every bucket part: rigid parts from the colour starts, particle parts from the particle histogram rows
  const parts: { c: number; start: number; end: number }[] = [];
  for (let c = 0; c < MAX_COLORS; c++) parts.push({ c, start: color[starts + c], end: color[starts + c + 1] });
  if (s.particleCapacity > 0) {
    const p = s.particleBase / COLOR_WG, h = hist + MAX_COLORS * p;
    for (let c = 0; c < MAX_COLORS; c++) parts.push({ c, start: color[h + c * (groups - p)], end: color[h + (c + 1) * (groups - p)] });
  }
  const chunkOf = new Map<number, number>(), colourOf = new Map<number, number>();
  let chunks = 0, dirtyChunks = 0;
  for (const { c, start, end } of parts) {
    const per = 64 / lanes(end - start);
    for (let k = start; k < end; k++) {
      const b = color[list + k];
      assert.ok(!chunkOf.has(b), `body ${b} in one bucket`);
      const first = start + Math.floor((k - start) / per) * per;
      chunkOf.set(b, first);
      colourOf.set(b, c);
      if (k === first) {
        chunks++;
        if (bitmap && (color[bits + (first >>> 5)] >>> (first & 31)) & 1) dirtyChunks++;
      }
    }
  }
  // An uncoloured body (sleep's uncolouredApart) is solved in the cap's last colour: one bucket for all of them, at or
  // above every coloured body's (the cap the step ran with; a readback since may have adapted the solver's)
  let uncolouredBucket = -1, topColour = -1;
  const dirty = (b: number) => ((color[bits + (chunkOf.get(b)! >>> 5)] >>> (chunkOf.get(b)! & 31)) & 1) === 1;
  const pendingOf = (b: number) => (color[b] & PENDING) !== 0;
  let pending = 0, uncoloured = 0, sameColourEdges = 0, splitEdges = 0;
  const adjList = 2 * cap + 1;
  for (const [b, c] of colourOf) {
    if ((color[b] & 0xff) === NO_COLOR) {
      assert.ok(uncolouredBucket < 0 || uncolouredBucket === c, `body ${b}: every uncoloured body in one bucket`);
      uncolouredBucket = c;
    } else {
      assert.equal(color[b] & 0xff, c, `body ${b}: its colour word is the bucket it is in`);
      topColour = Math.max(topColour, c);
    }
    if (pendingOf(b)) pending++;
    if ((color[b] & 0xff) === NO_COLOR) uncoloured++;
    for (let e = adj[b]; e < adj[b + 1]; e++) {
      const id = adj[adjList + e];
      let x: number, y: number;
      if (id < s.jointCount) [x, y] = [info[4 * id + 1], info[4 * id + 2]];
      else [x, y] = [manifolds[(id - s.jointCount) * MANIFOLD_WORDS], manifolds[(id - s.jointCount) * MANIFOLD_WORDS + 1]];
      const j = x === b ? y : x;
      if (j < 0 || !colourOf.has(j) || colourOf.get(j) !== c) continue;
      sameColourEdges++;
      if (pendingOf(b) !== pendingOf(j) && chunkOf.get(b) !== chunkOf.get(j)) splitEdges++;
      assert.ok(pendingOf(b) || pendingOf(j), `(a) edge ${b}-${j} in colour ${c} has no pending end`);
      if (bitmap) assert.ok(dirty(b) && dirty(j), `(b) edge ${b}-${j} in colour ${c}: chunks ${chunkOf.get(b)} ${dirty(b) ? 'dirty' : 'clean'}, ${chunkOf.get(j)} ${dirty(j) ? 'dirty' : 'clean'}`);
    }
  }
  assert.ok(uncolouredBucket < 0 || uncolouredBucket >= topColour, 'the uncoloured bodies\' bucket is the last');
  return { pending, uncoloured, sameColourEdges, splitEdges, dirtyChunks, chunks };
}
