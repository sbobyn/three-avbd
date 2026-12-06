// The adjacency sort (src/core/wgsl-topology.ts sortAdjacency, STE-3768) gives every list the order the insertion sort
// gave it until 2026-12-06: the stable order by adjKey, equal keys keeping the order the fill left them in. Adversarial
// lists are written straight into an adjacency buffer (start | fill | list, the fill counters as the fill pass leaves
// them: each body's degree) and sorted three ways: by the shipped kernel, by the kernel as origin/main had it at
// 4c51811 (kept below, word for word but for its name), and on the CPU. All three must agree word for word.
// The 2D topology module carries the kernels; the 3D module's differ only in the record accessors.
import assert from 'node:assert/strict';
import { topologyWGSL } from '../src/avbd2d/gpu/wgsl-topology.ts';
import { gpuTest } from './device.ts';

/** sortAdjacency as origin/main had it at 4c51811 (2026-12-06), renamed. */
const BEFORE_WGSL = /* wgsl */ `
@compute @workgroup_size(64)
fn sortAdjacencyBefore(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= params.bodyCount) { return; }
  let lo = atomicLoad(&adj[b]);
  let hi = atomicLoad(&adj[b + 1u]);
  let list = params.adjListOffset;
  for (var i = lo + 1u; i < hi; i++) {
    let id = atomicLoad(&adj[list + i]);
    let key = adjKey(b, id);
    var j = i;
    loop {
      if (j <= lo) { break; }
      let prev = atomicLoad(&adj[list + j - 1u]);
      if (!keyLess(key, adjKey(b, prev))) { break; }
      atomicStore(&adj[list + j], prev);
      j--;
    }
    atomicStore(&adj[list + j], id);
  }
}
`;

/** The kernel's own constants (src/core/wgsl-topology.ts). */
const SORT_SHORT = 32, SORT_RUN = 16;
// Params words (src/avbd2d/gpu/layout.ts Params; every field is 4 bytes)
const P_BODY_COUNT = 7, P_JOINT_COUNT = 8, P_ADJ_FILL = 18, P_ADJ_LIST = 19, PARAM_WORDS = 33;
/** Contact: ids vec4u (bodyA, bodyB, feature key, stick), then four vec4f. */
const CONTACT_WORDS = 20;

/** One constraint in a body's list: a joint id, or a contact against `other` with feature key `secondary`. */
type Entry = { joint: number } | { other: number; secondary: number };
interface Case { name: string; capacity: number; jointCount: number; lists: Map<number, Entry[]> }

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

/** A list of `n` contacts in the named pattern (the order the fill is taken to have left). */
function pattern(kind: string, n: number, rnd: () => number): Entry[] {
  const at = (k: number): Entry => {
    switch (kind) {
      // Few distinct keys: long runs of ties
      case 'ties': return { other: Math.floor(rnd() * Math.max(1, n >> 3)), secondary: Math.floor(rnd() * 3) };
      case 'unique': return { other: Math.floor(rnd() * 2 ** 20), secondary: k };
      case 'ascending': return { other: k >> 1, secondary: k & 1 };
      case 'descending': return { other: (n - k) >> 1, secondary: (n - k) & 1 };
      case 'equal': return { other: 7, secondary: 3 };
      // Two interleaved ascending runs, and a sawtooth of the run length: what the merge's two sides meet
      case 'interleaved': return { other: k % 2 === 0 ? k : n + k, secondary: 0 };
      case 'sawtooth': return { other: (SORT_RUN - 1) - (k % SORT_RUN), secondary: Math.floor(k / SORT_RUN) % 2 };
      // Keys differing only in the secondary word, and only in its top bit
      case 'secondary': return { other: 5, secondary: (rnd() < 0.5 ? 0x80000000 : 0) + Math.floor(rnd() * 4) };
      default: throw new Error(kind);
    }
  };
  return Array.from({ length: n }, (_, k) => at(k));
}

const key = (jointCount: number, ids: Uint32Array, body: number, id: number): [number, number] => {
  if (id < jointCount) return [0, id];
  const o = (id - jointCount) * CONTACT_WORDS;
  // adjKey: the other body + 2, then topoSecondary (2D: the feature key)
  return [((ids[o] === body ? ids[o + 1] : ids[o]) + 2) >>> 0, ids[o + 2]];
};

async function read(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}

/** Sort the case's lists with each kernel and on the CPU; every list must come out the same three times. */
async function check(device: GPUDevice, pipelines: Record<'sortAdjacency' | 'sortAdjacencyBefore', GPUComputePipeline>, c: Case): Promise<void> {
  const cap = c.capacity, fill = cap + 1, list = 2 * cap + 1;
  const bodies = [...c.lists.keys()];
  assert.ok(bodies.every((b) => b < cap));
  const contactCount = Math.max(1, [...c.lists.values()].reduce((n, l) => n + l.filter((e) => !('joint' in e)).length, 0));
  const total = [...c.lists.values()].reduce((n, l) => n + l.length, 0);
  const ids = new Uint32Array(contactCount * CONTACT_WORDS);
  const adj = new Uint32Array(list + Math.max(1, total));
  let next = 0, slot = 0;
  for (let b = 0; b < cap; b++) {
    adj[b] = slot;
    const entries = c.lists.get(b) ?? [];
    // What the fill pass leaves in a body's fill counter: its degree
    adj[fill + b] = entries.length;
    for (const e of entries) {
      if ('joint' in e) adj[list + slot++] = e.joint;
      else {
        // The body is the record's first or second endpoint, turn about
        const o = next * CONTACT_WORDS;
        ids[o + (next & 1)] = b;
        // The other endpoint is numbered past the bodies, so it is never the body itself
        ids[o + 1 - (next & 1)] = cap + e.other;
        ids[o + 2] = e.secondary;
        adj[list + slot++] = c.jointCount + next++;
      }
    }
  }
  adj[cap] = slot;

  const params = new Uint32Array(PARAM_WORDS + 3);
  params[P_BODY_COUNT] = cap;
  params[P_JOINT_COUNT] = c.jointCount;
  params[P_ADJ_FILL] = fill;
  params[P_ADJ_LIST] = list;
  const make = (data: Uint32Array<ArrayBuffer>, usage: number): GPUBuffer => {
    const buffer = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const paramsBuffer = make(params, GPUBufferUsage.UNIFORM);
  const infoBuffer = make(new Uint32Array(4 * Math.max(1, c.jointCount)), GPUBufferUsage.STORAGE);
  const contactBuffer = make(ids, GPUBufferUsage.STORAGE);
  const sorted: Record<string, Uint32Array> = {};
  for (const name of ['sortAdjacency', 'sortAdjacencyBefore'] as const) {
    const adjBuffer = make(adj, GPUBufferUsage.STORAGE);
    // The sort reads the params, the joints' info, the records and the adjacency (bindings 0, 3, 4, 6)
    const group = device.createBindGroup({
      layout: pipelines[name].getBindGroupLayout(0),
      entries: [[0, paramsBuffer], [3, infoBuffer], [4, contactBuffer], [6, adjBuffer]].map(([binding, buffer]) => ({ binding: binding as number, resource: { buffer: buffer as GPUBuffer } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipelines[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(cap / 64));
    pass.end();
    device.queue.submit([encoder.finish()]);
    sorted[name] = await read(device, adjBuffer);
    adjBuffer.destroy();
  }
  for (const buffer of [paramsBuffer, infoBuffer, contactBuffer]) buffer.destroy();

  const after = sorted.sortAdjacency, before = sorted.sortAdjacencyBefore;
  assert.deepEqual(after.subarray(0, cap + 1), adj.subarray(0, cap + 1), `${c.name}: the list starts are untouched`);
  for (const b of bodies) {
    const lo = adj[b], hi = adj[b + 1];
    // Array.prototype.sort is stable: equal keys keep the order they came in
    const want = Array.from(adj.subarray(list + lo, list + hi)).sort((x, y) => {
      const p = key(c.jointCount, ids, b, x), q = key(c.jointCount, ids, b, y);
      return p[0] - q[0] || p[1] - q[1];
    });
    const got = Array.from(after.subarray(list + lo, list + hi));
    assert.deepEqual(got, want, `${c.name}: body ${b}, ${hi - lo} constraints: the shipped kernel against the CPU's stable order`);
    assert.deepEqual(Array.from(before.subarray(list + lo, list + hi)), want, `${c.name}: body ${b}, ${hi - lo} constraints: the kernel as it was against the CPU's stable order`);
  }
  assert.deepEqual(after.subarray(list), before.subarray(list), `${c.name}: every list word for word as the kernel before left it`);
  // The room is given back: which list got which room differs from run to run, and the buffer must not
  assert.deepEqual(after.subarray(fill + 1, list), adj.subarray(fill + 1, list), `${c.name}: the fill counters after the first as the fill left them`);
  const asked = bodies.reduce((n, b) => n + (adj[b + 1] - adj[b] > SORT_SHORT ? (adj[b + 1] - adj[b]) >>> 1 : 0), 0);
  assert.equal(after[fill], adj[fill] + asked, `${c.name}: the cursor holds body 0's degree and what the long lists asked for`);
}

function pipelinesOf(device: GPUDevice): Record<'sortAdjacency' | 'sortAdjacencyBefore', GPUComputePipeline> {
  const module = device.createShaderModule({ code: topologyWGSL + BEFORE_WGSL });
  const make = (entryPoint: string) => device.createComputePipeline({ label: entryPoint, layout: 'auto', compute: { module, entryPoint } });
  return { sortAdjacency: make('sortAdjacency'), sortAdjacencyBefore: make('sortAdjacencyBefore') };
}

gpuTest('adjacency sort: the kernel holds the constants this test is built round', async () => {
  assert.ok(topologyWGSL.includes(`const SORT_SHORT = ${SORT_SHORT}u;`) && topologyWGSL.includes(`const SORT_RUN = ${SORT_RUN}u;`));
});

gpuTest('adjacency sort: every length from 0 to 1,100, keys with many ties, in the order the insertion sort gave', async (device) => {
  const pipelines = pipelinesOf(device);
  const rnd = rng(1);
  // One body a length, with room for every long list's merge (half its length each): 400,000 body slots
  const lists = new Map<number, Entry[]>();
  for (let n = 0; n <= 1100; n++) lists.set(3 * n + 1, pattern('ties', n, rnd));
  await check(device, pipelines, { name: 'lengths 0-1,100', capacity: 400_000, jointCount: 0, lists });
});

gpuTest('adjacency sort: adversarial orders at the lengths round the threshold, the run length and the merge widths', async (device) => {
  const pipelines = pipelinesOf(device);
  const lengths = new Set<number>([0, 1, 2, 3, 5000]);
  for (const n of [SORT_RUN, SORT_SHORT, 3 * SORT_RUN, 64, 128, 256, 512, 1024, 2048]) for (const d of [-2, -1, 0, 1, 2]) lengths.add(n + d);
  for (const kind of ['ties', 'unique', 'ascending', 'descending', 'equal', 'interleaved', 'sawtooth', 'secondary']) {
    const rnd = rng(kind.length * 7919);
    const lists = new Map<number, Entry[]>();
    let b = 0;
    for (const n of lengths) lists.set((b += 5), pattern(kind, n, rnd));
    await check(device, pipelines, { name: kind, capacity: 60_000, jointCount: 0, lists });
  }
});

gpuTest('adjacency sort: joints sort first by id among contacts, a joint listed twice included', async (device) => {
  const pipelines = pipelinesOf(device);
  const rnd = rng(3);
  const jointCount = 300;
  const lists = new Map<number, Entry[]>();
  for (const [b, n] of [[2, 20], [9, 33], [40, 100], [41, 700], [99, 1500]]) {
    const entries: Entry[] = pattern('ties', n, rnd);
    for (let k = 0; k < n; k += 3) entries[k] = { joint: Math.floor(rnd() * jointCount) };
    // A bending element can list one particle twice: equal keys, the same id
    entries[n - 1] = entries[0] = { joint: 17 };
    lists.set(b, entries);
  }
  await check(device, pipelines, { name: 'joints', capacity: 4096, jointCount, lists });
});

gpuTest('adjacency sort: long lists that find no room, or only some of them room, come out the same', async (device) => {
  const pipelines = pipelinesOf(device);
  const rnd = rng(4);
  // The room is the fill counters after the first: capacity - 1 words; a list of n asks for n / 2
  for (const [capacity, n, count] of [[8, 300, 6], [40, 300, 6], [400, 300, 6], [1024, 2046, 1], [1024, 2048, 1], [64, 33, 40]]) {
    const lists = new Map<number, Entry[]>();
    for (let k = 0; k < count; k++) lists.set(k, pattern(k % 2 ? 'ties' : 'descending', n, rnd));
    await check(device, pipelines, { name: `capacity ${capacity}, ${count} lists of ${n}`, capacity, jointCount: 0, lists });
  }
  // Body 0's fill counter is the cursor: body 0 itself long, short and without constraints
  for (const n of [0, 5, 33, 900]) {
    const lists = new Map<number, Entry[]>([[0, pattern('ties', n, rnd)], [1, pattern('unique', 700, rnd)], [5, pattern('descending', 64, rnd)]]);
    await check(device, pipelines, { name: `body 0 with ${n}`, capacity: 2000, jointCount: 0, lists });
  }
});
