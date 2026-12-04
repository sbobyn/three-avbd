// GPU BVH traversal of static meshes (STE-3343 WC-3, docs/WORLD_COLLIDERS_DESIGN.md §1.1 and §9.2 case 1):
// cooked meshes (src/queries/mesh-cook.ts) packed into the solver's geometry buffer (packMeshRecord, WC-1's
// allocator, behind an unrelated block so offsets are not zero), walked by the test-only candidate dump
// (src/avbd3d/gpu/wgsl-mesh.ts meshCandidatesWGSL) for thousands of random query boxes, and compared with a
// CPU brute-force scan over every triangle's box. Bounds, stated before the first run:
//   - candidate sets equal exactly (f32 boxes on both sides; the node bounds are outward-rounded), for a flat
//     grid, a bumpy terrain of 200k triangles, a closed room and a rough sphere, 10,000 boxes on the large mesh;
//   - no walk sets a flag on a cooked mesh, and the most stack entries any walk holds is at most the tree depth;
//   - a hand-made tree deeper than the 32-entry stack sets MESH_WALK_STACK and loses exactly the subtrees that
//     did not fit; a tree of depth 32 does not; a malformed record sets MESH_WALK_BAD and stops;
//   - cost per query is reported (console), not bounded: other sessions share this GPU.
import assert from 'node:assert/strict';
import { GEOMETRY_KIND, meshRecordVec4s, packMeshRecord } from '../src/avbd3d/gpu/geometry-buffer.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { MESH_STACK, MESH_WALK_BAD, MESH_WALK_STACK, meshCandidatesWGSL } from '../src/avbd3d/gpu/wgsl-mesh.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { cookTriangleMesh, meshBoxCandidates, type CookedMesh } from '../src/queries/mesh-cook.ts';
import { gridMesh, random, roomMesh, roughSphereMesh, terrainMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

/** One query: a mesh-local box and the mesh's header offset. 8 words: lo xyz, header, hi xyz, 0. */
interface Query { header: number; lo: number[]; hi: number[] }

class MeshDump {
  private readonly device: GPUDevice;
  private readonly layout: GPUBindGroupLayout;
  readonly count: GPUComputePipeline;
  readonly dump: GPUComputePipeline;

  constructor(device: GPUDevice) {
    this.device = device;
    const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'read-only-storage', 'storage', 'read-only-storage', 'storage'];
    this.layout = device.createBindGroupLayout({ label: 'mesh dump', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    const module = device.createShaderModule({ label: 'mesh dump', code: meshCandidatesWGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.count = device.createComputePipeline({ label: 'meshCount', layout, compute: { module, entryPoint: 'meshCount' } });
    this.dump = device.createComputePipeline({ label: 'meshDump', layout, compute: { module, entryPoint: 'meshDump' } });
  }

  private buffer(data: ArrayBufferView<ArrayBuffer>, usage: number): GPUBuffer {
    const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  private async read(src: GPUBuffer, bytes: number): Promise<Uint32Array> {
    const d = this.device;
    const read = d.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = d.createCommandEncoder();
    e.copyBufferToBuffer(src, 0, read, 0, Math.max(16, bytes));
    d.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(read.getMappedRange().slice(0, bytes));
    read.unmap();
    read.destroy();
    return out;
  }

  static pack(queries: Query[]): Uint32Array<ArrayBuffer> {
    const words = new Uint32Array(8 * queries.length);
    const f = new Float32Array(words.buffer);
    queries.forEach((q, i) => {
      f.set(q.lo, 8 * i); words[8 * i + 3] = q.header;
      f.set(q.hi, 8 * i + 4);
    });
    return words;
  }

  private group(geometry: GPUBuffer, params: GPUBuffer, queries: GPUBuffer, results: GPUBuffer, starts: GPUBuffer, out: GPUBuffer): GPUBindGroup {
    return this.device.createBindGroup({ layout: this.layout, entries: [params, geometry, queries, results, starts, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  /** Per query: [count, flags, deepest stack, nodes visited], and its candidates (ascending). */
  async run(geometry: GPUBuffer, queries: Query[]): Promise<{ results: Uint32Array; candidates: Uint32Array[] }> {
    const d = this.device;
    const n = queries.length;
    const S = GPUBufferUsage.STORAGE;
    const params = this.buffer(new Uint32Array([n, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const q = this.buffer(MeshDump.pack(queries), S);
    const results = this.buffer(new Uint32Array(4 * n), S);
    const empty = this.buffer(new Uint32Array(4), S);
    const pass = (pipeline: GPUComputePipeline, group: GPUBindGroup) => {
      const e = d.createCommandEncoder();
      const p = e.beginComputePass();
      p.setPipeline(pipeline);
      p.setBindGroup(0, group);
      p.dispatchWorkgroups(Math.ceil(n / 64));
      p.end();
      d.queue.submit([e.finish()]);
    };
    pass(this.count, this.group(geometry, params, q, results, empty, this.buffer(new Uint32Array(4), S)));
    const res = await this.read(results, 16 * n);
    const starts = new Uint32Array(n);
    let total = 0;
    for (let i = 0; i < n; i++) { starts[i] = total; total += res[4 * i]; }
    const out = this.buffer(new Uint32Array(Math.max(4, total)), S);
    const startBuffer = this.buffer(starts, S);
    pass(this.dump, this.group(geometry, params, q, results, startBuffer, out));
    const all = await this.read(out, 4 * total);
    for (const b of [params, q, results, empty, out, startBuffer]) b.destroy();
    const candidates = Array.from({ length: n }, (_, i) => all.slice(starts[i], starts[i] + res[4 * i]).sort());
    return { results: res, candidates };
  }

  /** Median wall time (ms) of one meshCount dispatch over `queries`, from `batches` submits of `repeat` dispatches each. */
  async time(geometry: GPUBuffer, queries: Query[], repeat = 10, batches = 7): Promise<number> {
    const d = this.device;
    const n = queries.length;
    const S = GPUBufferUsage.STORAGE;
    const params = this.buffer(new Uint32Array([n, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const q = this.buffer(MeshDump.pack(queries), S);
    const results = this.buffer(new Uint32Array(4 * Math.max(1, n)), S);
    const empty = this.buffer(new Uint32Array(4), S);
    const unused = this.buffer(new Uint32Array(4), S);
    const group = this.group(geometry, params, q, results, empty, unused);
    const times: number[] = [];
    for (let b = 0; b < batches + 1; b++) {
      const e = d.createCommandEncoder();
      for (let r = 0; r < repeat; r++) {
        const p = e.beginComputePass();
        p.setPipeline(this.count);
        p.setBindGroup(0, group);
        p.dispatchWorkgroups(Math.max(1, Math.ceil(n / 64)));
        p.end();
      }
      const t0 = performance.now();
      d.queue.submit([e.finish()]);
      await d.queue.onSubmittedWorkDone();
      if (b > 0) times.push((performance.now() - t0) / repeat); // the first batch warms up
    }
    for (const b of [params, q, results, empty, unused]) b.destroy();
    times.sort((a, b) => a - b);
    return times[times.length >> 1];
  }
}

/** Triangle boxes as six f32 arrays (min x y z, max x y z), for the brute-force scan. */
function triangleBoxes(mesh: CookedMesh): Float32Array[] {
  const T = mesh.triangleCount;
  const out = Array.from({ length: 6 }, () => new Float32Array(T));
  const v = mesh.vertices, t = mesh.triangles;
  for (let i = 0; i < T; i++) {
    for (let k = 0; k < 3; k++) {
      const a = v[4 * t[4 * i] + k], b = v[4 * t[4 * i + 1] + k], c = v[4 * t[4 * i + 2] + k];
      out[k][i] = Math.min(a, b, c);
      out[3 + k][i] = Math.max(a, b, c);
    }
  }
  return out;
}

/** Every triangle whose box touches [lo, hi] (closed), ascending: a linear scan, no BVH. */
function bruteForce(boxes: Float32Array[], lo: number[], hi: number[]): number[] {
  const [x0, y0, z0, x1, y1, z1] = boxes;
  const [ax, ay, az] = lo, [bx, by, bz] = hi;
  const hits: number[] = [];
  for (let i = 0, T = x0.length; i < T; i++) {
    if (x0[i] <= bx && x1[i] >= ax && y0[i] <= by && y1[i] >= ay && z0[i] <= bz && z1[i] >= az) hits.push(i);
  }
  return hits;
}

/**
 * Random mesh-local query boxes, every coordinate an f32: mostly boxes about a random centre in the mesh's box
 * (10% margin), sizes log-uniform from 1e-4 to `maxSize` of the diagonal per axis; plus points, flat boxes, boxes
 * whose faces are vertex coordinates (touching exactly) and boxes outside the mesh.
 */
function queries(mesh: CookedMesh, header: number, count: number, seed: number, maxSize: number): Query[] {
  const rnd = random(seed);
  const lo0 = mesh.boxMin, hi0 = mesh.boxMax;
  const ext = [0, 1, 2].map((k) => hi0[k] - lo0[k]);
  const diag = Math.hypot(...ext);
  const vertex = (k: number) => mesh.vertices[4 * Math.floor(rnd() * mesh.vertexCount) + k];
  const out: Query[] = [];
  for (let i = 0; i < count; i++) {
    const kind = rnd();
    const lo: number[] = [], hi: number[] = [];
    for (let k = 0; k < 3; k++) {
      const c = lo0[k] - 0.1 * ext[k] + 1.2 * ext[k] * rnd();
      let h = diag * 1e-4 * Math.pow(maxSize / 1e-4, rnd()) / 2;
      if (kind < 0.04) h = 0; // a point
      else if (kind < 0.08 && k === 1) h = 0; // flat
      if (kind >= 0.08 && kind < 0.16) {
        // Faces on vertex coordinates: touching a triangle's box exactly
        const a = vertex(k), b = vertex(k);
        lo.push(Math.min(a, b)); hi.push(Math.max(a, b));
        continue;
      }
      let a = c - h, b = c + h;
      if (kind >= 0.16 && kind < 0.18 && k === 0) { a = hi0[0] + 0.01 * ext[0] + h; b = a + h; } // outside
      lo.push(Math.fround(a)); hi.push(Math.fround(b));
    }
    // fround can only move a and b together; keep lo <= hi. A subnormal f32 may be flushed to zero by the GPU
    // (WGSL allows it): such coordinates are made zero here, as the GPU would read them.
    for (let k = 0; k < 3; k++) {
      if (Math.abs(lo[k]) < 2 ** -126) lo[k] = 0;
      if (Math.abs(hi[k]) < 2 ** -126) hi[k] = 0;
      if (lo[k] > hi[k]) [lo[k], hi[k]] = [hi[k], lo[k]];
    }
    out.push({ header, lo, hi });
  }
  return out;
}

/** A small solver whose geometry buffer holds an unrelated block first, then the meshes; returns their header offsets. */
function geometrySolver(device: GPUDevice, meshes: CookedMesh[]): { solver: GpuSolver3D; headers: number[] } {
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  const solver = new GpuSolver3D(device, ref, { spatialSort: false, bodyCapacity: 8 });
  const junk = solver.allocateGeometry(37);
  solver.writeGeometry(junk, new Uint32Array(4 * 37).fill(0xdeadbeef));
  const headers = meshes.map((mesh) => {
    const record = packMeshRecord(mesh);
    assert.equal(record.length, 4 * meshRecordVec4s(mesh.triangleCount, mesh.nodeCount, mesh.vertexCount));
    const at = solver.allocateGeometry(record.length / 4);
    solver.writeGeometry(at, record);
    return at;
  });
  return { solver, headers };
}

const CASES: { name: string; mesh: () => CookedMesh; count: number; maxSize: number }[] = [
  { name: 'flat grid, 2 × 32 × 32', mesh: () => cookTriangleMesh(gridMesh(32, 32, 1)), count: 4000, maxSize: 0.3 },
  { name: 'flat grid, alternating diagonals, 2 × 100 × 100', mesh: () => cookTriangleMesh(gridMesh(100, 100, 0.5, () => 0, true)), count: 4000, maxSize: 0.1 },
  { name: 'closed room, 12 × 24²', mesh: () => cookTriangleMesh(roomMesh([20, 6, 14], 24)), count: 4000, maxSize: 0.2 },
  { name: 'rough sphere, 40 × 64', mesh: () => cookTriangleMesh(roughSphereMesh(40, 64, 3, 0.3)), count: 4000, maxSize: 0.3 },
  { name: 'bumpy terrain, about 2k', mesh: () => cookTriangleMesh(terrainMesh(2000, 64, 3)), count: 10000, maxSize: 0.15 },
  { name: 'bumpy terrain, about 200k', mesh: () => cookTriangleMesh(terrainMesh(200000, 400, 8)), count: 10000, maxSize: 0.02 },
];

gpuTest('GPU BVH traversal: candidate sets equal a brute-force scan exactly (case 1)', async (device) => {
  const meshes = CASES.map((c) => c.mesh());
  const { solver, headers } = geometrySolver(device, meshes);
  const dump = new MeshDump(device);
  try {
    for (let m = 0; m < CASES.length; m++) {
      const c = CASES[m], mesh = meshes[m];
      const qs = queries(mesh, headers[m], c.count, 100 + m, c.maxSize);
      const { results, candidates } = await dump.run(solver.hullStorage, qs);
      const boxes = triangleBoxes(mesh);
      let total = 0, empty = 0, deepest = 0, maxVisits = 0;
      for (let i = 0; i < qs.length; i++) {
        const expected = bruteForce(boxes, qs[i].lo, qs[i].hi);
        const got = Array.from(candidates[i]);
        if (got.length !== expected.length || got.some((t, k) => t !== expected[k])) {
          assert.fail(`${c.name}: query ${i} [${qs[i].lo}]-[${qs[i].hi}]: GPU ${got.length} candidates, brute force ${expected.length}`);
        }
        assert.equal(results[4 * i + 1], 0, `${c.name}: query ${i} set walk flags ${results[4 * i + 1]}`);
        total += got.length;
        if (!got.length) empty++;
        deepest = Math.max(deepest, results[4 * i + 2]);
        maxVisits = Math.max(maxVisits, results[4 * i + 3]);
      }
      // The CPU twin (meshBoxCandidates) agrees too, on a sample
      for (let i = 0; i < qs.length; i += 97) assert.deepEqual(meshBoxCandidates(mesh, qs[i].lo, qs[i].hi), Array.from(candidates[i]));
      assert.ok(deepest <= mesh.report.depth, `${c.name}: deepest stack ${deepest} within the tree depth ${mesh.report.depth}`);
      assert.ok(total > qs.length && empty > 0 && empty < 0.9 * qs.length, `${c.name}: a real mix of hits (at least 10% of queries hit something): ${total} candidates, ${empty} empty queries`);
      console.log(`# ${c.name}: ${mesh.triangleCount} triangles, depth ${mesh.report.depth}, ${qs.length} queries equal brute force; ${total} candidates, ${empty} empty, deepest stack ${deepest}, most nodes visited ${maxVisits}`);
    }
  } finally {
    solver.destroy();
  }
});

gpuTest('GPU BVH traversal: cost per query on the 200k-triangle terrain (reported, not bounded)', async (device) => {
  const mesh = cookTriangleMesh(terrainMesh(200000, 400, 8));
  const { solver, headers } = geometrySolver(device, [mesh]);
  const dump = new MeshDump(device);
  try {
    const empty = await dump.time(solver.hullStorage, []);
    // Body-sized boxes (about 0.5 to 1 m on a 400 m terrain, so a few cells), as a body-mesh pair would ask
    const rnd = random(9);
    for (const n of [10000, 100000]) {
      const qs: Query[] = Array.from({ length: n }, () => {
        const c = [mesh.boxMin[0] + rnd() * (mesh.boxMax[0] - mesh.boxMin[0]), (mesh.boxMin[1] + mesh.boxMax[1]) / 2 + (rnd() - 0.5) * 4, mesh.boxMin[2] + rnd() * (mesh.boxMax[2] - mesh.boxMin[2])];
        const h = 0.25 + 0.25 * rnd();
        return { header: headers[0], lo: c.map((x) => Math.fround(x - h)), hi: c.map((x) => Math.fround(x + h)) };
      });
      const ms = await dump.time(solver.hullStorage, qs);
      const { results } = await dump.run(solver.hullStorage, qs);
      let found = 0, visits = 0;
      for (let i = 0; i < n; i++) { found += results[4 * i]; visits += results[4 * i + 3]; }
      console.log(`# 200k terrain, ${n} body-sized queries: ${ms.toFixed(3)} ms a dispatch (empty dispatch ${empty.toFixed(3)} ms), ${(((ms - empty) * 1e6) / n).toFixed(1)} ns a query; ${(found / n).toFixed(2)} candidates and ${(visits / n).toFixed(1)} nodes visited a query (M4 Max, shared GPU)`);
      assert.ok(Number.isFinite(ms) && ms > 0);
    }
  } finally {
    solver.destroy();
  }
});

/**
 * A hand-made mesh record whose tree is a left chain `depth` deep: inner node k has an inner left child and a
 * one-triangle leaf as its right child, so every level pushes one entry. depth + 1 triangles, all in one place.
 */
function chainRecord(depth: number): Uint32Array<ArrayBuffer> {
  const T = depth + 1, N = 2 * depth + 1, V = 3;
  const words = new Uint32Array(4 * meshRecordVec4s(T, N, V));
  const f = new Float32Array(words.buffer);
  const nodeOffset = 4, triOffset = nodeOffset + 2 * N, vertOffset = triOffset + T;
  words.set([GEOMETRY_KIND.MESH, T, N, V, nodeOffset, triOffset, vertOffset, 0]);
  // Node indices: inner k at 2k - 1 (k >= 1; the root is 0), its children at 2k + 1 (left) and 2k + 2 (right)
  let leaf = 0;
  const node = (i: number, child: number, count: number) => {
    const o = 4 * (nodeOffset + 2 * i);
    f.set([-1, -1, -1], o); words[o + 3] = child;
    f.set([2, 2, 2], o + 4); words[o + 7] = count;
  };
  const inner = (k: number) => (k === 0 ? 0 : 2 * k - 1);
  for (let k = 0; k < depth; k++) {
    node(inner(k), 2 * k + 1, 0);
    node(2 * k + 2, leaf++, 1); // the right leaf
  }
  node(2 * depth - 1 + (depth === 0 ? 1 : 0), leaf++, 1); // the bottom-left leaf is inner(depth)
  for (let t = 0; t < T; t++) words.set([0, 1, 2, 0], 4 * (triOffset + t));
  f.set([0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 4 * vertOffset);
  return words;
}

gpuTest('GPU BVH traversal: a tree deeper than the stack is reported, never silent; a malformed record stops the walk', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  const solver = new GpuSolver3D(device, ref, { spatialSort: false, bodyCapacity: 8 });
  const dump = new MeshDump(device);
  try {
    const put = (words: Uint32Array<ArrayBuffer>) => {
      const at = solver.allocateGeometry(words.length / 4);
      solver.writeGeometry(at, words);
      return at;
    };
    const box = { lo: [-0.5, -0.5, -0.5], hi: [0.5, 0.5, 0.5] };
    for (const depth of [MESH_STACK, MESH_STACK + 8]) {
      const header = put(chainRecord(depth));
      const { results, candidates } = await dump.run(solver.hullStorage, [{ header, ...box }]);
      const lost = Math.max(0, depth - MESH_STACK);
      // The right leaves of the levels whose push was refused are lost: the deepest `lost` levels' leaves
      assert.equal(results[0], depth + 1 - lost, `depth ${depth}: candidates`);
      assert.equal(results[1], lost ? MESH_WALK_STACK : 0, `depth ${depth}: flags`);
      assert.equal(results[2], Math.min(depth, MESH_STACK), `depth ${depth}: deepest stack`);
      const expected = Array.from({ length: depth + 1 }, (_, t) => t).filter((t) => t < MESH_STACK || t === depth);
      assert.deepEqual(Array.from(candidates[0]), expected, `depth ${depth}: which triangles`);
    }
    // A child index past the node count, then a cycle (a child pointing back at the root)
    const bad = chainRecord(3);
    bad[4 * (4 + 2 * 3) + 3] = 1000; // inner node 2 (index 3)'s left child
    const cyc = chainRecord(3);
    cyc[4 * (4 + 2 * 1) + 3] = 0; // inner node 1 (index 1)'s children become 0 and 1: a cycle
    for (const words of [bad, cyc]) {
      const header = put(words);
      const { results } = await dump.run(solver.hullStorage, [{ header, ...box }]);
      assert.equal(results[1] & MESH_WALK_BAD, MESH_WALK_BAD, 'malformed: MESH_WALK_BAD');
      assert.ok(results[3] <= 2 * 3 + 2, 'the walk stopped');
    }
  } finally {
    solver.destroy();
  }
});
