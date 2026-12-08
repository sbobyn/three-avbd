// A pending body that beat its pending neighbours and found no colour under the cap is not searched for again in the
// same step (src/core/wgsl-topology.ts round, the SEARCHED bit, STE-3768). The colouring must come out word for word as
// it did. Graphs are written straight into the buffers (bodies, joints' endpoints, adjacency, starting colours) and
// coloured three ways: by the shipped kernels, by the same kernels with the round as origin/main had it at 615bfc6
// (kept below, word for word but for its names), and on the CPU. After the rounds the three must agree on every
// body's colour and pending bit; after colorCount the two buffers must agree word for word and hold no SEARCHED bit.
// The 2D topology module carries the kernels; the 3D module's round is the same text.
import assert from 'node:assert/strict';
import { topologyWGSL } from '../src/avbd2d/gpu/wgsl-topology.ts';
import { gpuTest } from './device.ts';

/** The round as origin/main had it at 615bfc6 (2026-12-06), renamed. */
const BEFORE_WGSL = /* wgsl */ `
fn roundBefore(b: u32, src: u32, dst: u32) {
  let s = state(src, b);
  if ((s & PENDING) == 0u) { atomicStore(&color[dst + b], s); return; }
  var isMax = true;
  for (var e = atomicLoad(&adj[b]); e < atomicLoad(&adj[b + 1u]) && isMax; e++) {
    let j = neighbour(b, e);
    if (j >= 0 && (state(src, u32(j)) & PENDING) != 0u && !beats(b, u32(j))) { isMax = false; }
  }
  if (isMax) {
    // No colour left below the cap: take the last one but stay pending, so the clash is
    // counted and the host grows the cap (committing it hid clashes between neighbours)
    let free = smallestFree(b, src, true);
    atomicStore(&color[dst + b], select(free, (params.colorCap - 1u) | PENDING, free >= params.colorCap));
  } else { atomicStore(&color[dst + b], s); }
}

@compute @workgroup_size(64)
fn colorRoundABBefore(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.bodyCount) { return; }
  roundBefore(gid.x, 0u, params.stateBOffset);
}

@compute @workgroup_size(64)
fn colorRoundBABefore(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.bodyCount) { return; }
  roundBefore(gid.x, params.stateBOffset, 0u);
}
`;

const NO_COLOR = 255, PENDING = 256, SEARCHED = 512, MAX_COLORS = 64, COLOR_WG = 256;
// Params words (src/avbd2d/gpu/layout.ts Params; every field is 4 bytes)
const P_BODY_COUNT = 7, P_JOINT_COUNT = 8, P_COLOR_CAP = 9, P_ADJ_FILL = 18, P_ADJ_LIST = 19, P_STATE_B = 23, P_COLOR_HIST = 24, P_COLOR_START = 25, P_COLOR_GROUPS = 26, P_COLOR_BODIES = 27, PARAM_WORDS = 36;
/** Body: six vec4f; shape.z (the mass: over 0 is dynamic) is float 22. */
const BODY_FLOATS = 24, B_MASS = 22;
const CONTACT_WORDS = 20, COUNTER_WORDS = 64;

interface Graph { name: string; n: number; dynamic: boolean[]; edges: [number, number][]; start: number[]; cap: number; rounds: number }

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}
/** lowbias32, as the kernels' hash32. */
function hash32(v: number): number {
  let x = v >>> 0;
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d) >>> 0;
  x ^= x >>> 15; x = Math.imul(x, 0x846ca68b) >>> 0;
  x ^= x >>> 16;
  return x >>> 0;
}
const priority = (i: number) => hash32((i + 0x9e3779b9) >>> 0);
function beats(i: number, j: number): boolean {
  const p = priority(i), q = priority(j);
  return p > q || (p === q && i > j);
}

/** The colouring on the CPU: compaction, marking and the rounds as origin/main's kernels did them. State words after the rounds. */
function colourOnCpu(g: Graph): Uint32Array {
  const lists: number[][] = Array.from({ length: g.n }, () => []);
  // A body's neighbours in list order (the order of the edges), the dynamic ones
  for (const [a, b] of g.edges) { lists[a].push(b); lists[b].push(a); }
  const nb = (b: number) => lists[b].filter((j) => g.dynamic[j]);
  const smallestFree = (b: number, src: Uint32Array, skipPending: boolean): number => {
    const used = new Set<number>();
    for (const j of nb(b)) {
      const s = src[j];
      if (skipPending && (s & PENDING) !== 0) continue;
      if ((s & 255) !== NO_COLOR) used.add(s & 255);
    }
    // The 2D module has no clashing-colour mask: with all 64 taken it answers the last colour
    for (let c = 0; c < MAX_COLORS; c++) if (!used.has(c)) return c;
    return MAX_COLORS - 1;
  };
  let a = Uint32Array.from(g.start), b = new Uint32Array(g.n);
  for (let i = 0; i < g.n; i++) {
    if (!g.dynamic[i]) { b[i] = NO_COLOR; continue; }
    let col = a[i] & 255;
    if (col !== NO_COLOR && nb(i).every((j) => beats(i, j))) col = Math.min(col, smallestFree(i, a, false));
    b[i] = col;
  }
  for (let i = 0; i < g.n; i++) {
    if (!g.dynamic[i]) { a[i] = NO_COLOR; continue; }
    const col = b[i] & 255;
    const pending = col === NO_COLOR || nb(i).some((j) => (b[j] & 255) === col && beats(j, i));
    a[i] = col | (pending ? PENDING : 0);
  }
  for (let r = 0; r < g.rounds; r++) {
    for (let i = 0; i < g.n; i++) {
      const s = a[i];
      if ((s & PENDING) === 0) { b[i] = s; continue; }
      if (nb(i).every((j) => (a[j] & PENDING) === 0 || beats(i, j))) {
        const free = smallestFree(i, a, true);
        b[i] = free >= g.cap ? (g.cap - 1) | PENDING : free;
      } else b[i] = s;
    }
    [a, b] = [b, a];
  }
  return a;
}

async function read(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const copy = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, copy, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await copy.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(copy.getMappedRange().slice(0));
  copy.unmap();
  copy.destroy();
  return out;
}

const ENTRIES = ['colorCompact', 'colorMark', 'colorRoundAB', 'colorRoundBA', 'colorRoundABBefore', 'colorRoundBABefore', 'colorCount'] as const;
type Entry = (typeof ENTRIES)[number];
type Pipelines = Record<Entry, GPUComputePipeline>;
function pipelinesOf(device: GPUDevice): Pipelines {
  const module = device.createShaderModule({ code: topologyWGSL + BEFORE_WGSL });
  return Object.fromEntries(ENTRIES.map((entryPoint) => [entryPoint, device.createComputePipeline({ label: entryPoint, layout: 'auto', compute: { module, entryPoint } })])) as Pipelines;
}

interface Result { searched: number; pendingAfter: number; exhausted: number }
/** Colour `g` with both rounds and on the CPU; assert they agree. Returns how often the case under test came up. */
async function check(device: GPUDevice, pipelines: Pipelines, g: Graph): Promise<Result> {
  const n = g.n, fill = n + 1, list = 2 * n + 1;
  assert.equal(g.rounds % 2, 0, 'the last round must leave the states in A');
  const adj = new Uint32Array(list + Math.max(1, 2 * g.edges.length));
  const lists: number[][] = Array.from({ length: n }, () => []);
  g.edges.forEach(([a, b], id) => { assert.ok(a !== b && a < n && b < n); lists[a].push(id); lists[b].push(id); });
  let slot = 0;
  for (let b = 0; b < n; b++) { adj[b] = slot; for (const id of lists[b]) adj[list + slot++] = id; }
  adj[n] = slot;
  const info = new Int32Array(4 * Math.max(1, g.edges.length));
  g.edges.forEach(([a, b], id) => { info[4 * id] = 1; info[4 * id + 1] = a; info[4 * id + 2] = b; });
  const bodies = new Float32Array(BODY_FLOATS * n);
  for (let b = 0; b < n; b++) bodies[BODY_FLOATS * b + B_MASS] = g.dynamic[b] ? 1 : 0;
  const groups = Math.ceil(n / COLOR_WG);
  const stateB = n, colorStart = 2 * n, colorBodies = 2 * n + MAX_COLORS + 1, colorHist = 3 * n + MAX_COLORS + 1;
  const color = new Uint32Array(colorHist + MAX_COLORS * groups + 1);
  color.set(g.start);
  const params = new Uint32Array(PARAM_WORDS);
  params[P_BODY_COUNT] = n; params[P_JOINT_COUNT] = g.edges.length; params[P_COLOR_CAP] = g.cap;
  params[P_ADJ_FILL] = fill; params[P_ADJ_LIST] = list; params[P_STATE_B] = stateB;
  params[P_COLOR_HIST] = colorHist; params[P_COLOR_START] = colorStart; params[P_COLOR_GROUPS] = groups; params[P_COLOR_BODIES] = colorBodies;

  const made: GPUBuffer[] = [];
  const make = (data: ArrayBufferView<ArrayBuffer>, usage: number): GPUBuffer => {
    const buffer = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(buffer, 0, data);
    made.push(buffer);
    return buffer;
  };
  const fixed: Record<number, GPUBuffer> = {
    0: make(params, GPUBufferUsage.UNIFORM), 1: make(bodies, GPUBufferUsage.STORAGE), 3: make(info, GPUBufferUsage.STORAGE),
    4: make(new Uint32Array(CONTACT_WORDS), GPUBufferUsage.STORAGE), 6: make(adj, GPUBufferUsage.STORAGE),
  };
  const out: Record<string, { rounds: Uint32Array; counted: Uint32Array }> = {};
  for (const kernel of ['shipped', 'before'] as const) {
    const colorBuffer = make(color, GPUBufferUsage.STORAGE), counters = make(new Uint32Array(COUNTER_WORDS), GPUBufferUsage.STORAGE);
    const buffers: Record<number, GPUBuffer> = { ...fixed, 5: counters, 7: colorBuffer };
    // The colouring kernels read the params, the bodies, the joints' info, the records, the adjacency and the colours
    // (bindings 0, 1, 3, 4, 6, 7); colorCount the params, the bodies, the counters and the colours (0, 1, 5, 7)
    const run = (entries: Entry[]) => {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const entry of entries) {
        const bindings = entry === 'colorCount' ? [0, 1, 5, 7] : [0, 1, 3, 4, 6, 7];
        pass.setPipeline(pipelines[entry]);
        pass.setBindGroup(0, device.createBindGroup({ layout: pipelines[entry].getBindGroupLayout(0), entries: bindings.map((binding) => ({ binding, resource: { buffer: buffers[binding] } })) }));
        pass.dispatchWorkgroups(entry === 'colorCount' ? groups : Math.ceil(n / 64));
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
    };
    const [ab, ba]: Entry[] = kernel === 'shipped' ? ['colorRoundAB', 'colorRoundBA'] : ['colorRoundABBefore', 'colorRoundBABefore'];
    run(['colorCompact', 'colorMark', ...Array.from({ length: g.rounds }, (_, r) => (r % 2 === 0 ? ab : ba))]);
    const rounds = await read(device, colorBuffer);
    run(['colorCount']);
    out[kernel] = { rounds, counted: await read(device, colorBuffer) };
  }
  for (const buffer of made) buffer.destroy();

  const cpu = colourOnCpu(g), shipped = out.shipped, before = out.before;
  const result = { searched: 0, pendingAfter: 0, exhausted: 0 };
  for (let b = 0; b < n; b++) {
    const s = shipped.rounds[b], o = before.rounds[b];
    assert.equal(o, cpu[b], `${g.name}: body ${b}: the round as it was against the CPU's colouring`);
    assert.equal(s & ~SEARCHED, o, `${g.name}: body ${b}: the shipped round's colour and pending bit against the round as it was`);
    if ((s & SEARCHED) !== 0) {
      result.searched++;
      assert.equal(s, (g.cap - 1) | PENDING | SEARCHED, `${g.name}: body ${b}: only a pending body on the last colour is marked searched`);
    }
    if ((o & PENDING) !== 0) result.pendingAfter++;
    if (o === ((g.cap - 1) | PENDING)) result.exhausted++;
  }
  assert.deepEqual(shipped.counted, before.counted, `${g.name}: the colour buffer after colorCount, word for word`);
  // (State B holds ranks within a workgroup of 256 by then, or NO_COLOR)
  for (let b = 0; b < 2 * n; b++) assert.equal(shipped.counted[b] & SEARCHED, 0, `${g.name}: state word ${b}: no searched bit leaves the rounds`);
  return result;
}

/** Bodies sorted so that `order[0]` beats `order[1]` beats ... : indices handed to roles by priority. */
function byPriority(ids: number[]): number[] {
  return [...ids].sort((a, b) => (beats(a, b) ? -1 : 1));
}

gpuTest('pending colour search: the kernel still holds the round this test compares against, but for the searched bit', async () => {
  assert.ok(topologyWGSL.includes('const SEARCHED = 512u;'));
  assert.ok(topologyWGSL.includes('if ((s & (PENDING | SEARCHED)) != PENDING) { atomicStore(&color[dst + b], s); return; }'));
  assert.ok(topologyWGSL.includes('select(free, (params.colorCap - 1u) | PENDING | SEARCHED, free >= params.colorCap)'));
});

gpuTest('pending colour search: a body whose neighbours hold every colour under the cap, alone and several adjacent', async (device) => {
  const pipelines = pipelinesOf(device);
  for (const cap of [2, 3, 8, 13, 32, 64]) {
    for (const hubs of [1, 2, 3, 5]) {
      for (const rounds of [2, 4, 16, 32]) {
        // Hubs adjacent to each other, all uncoloured; each leaf touches every hub and holds one of the cap's colours.
        // The hubs are the bodies of highest priority, so no leaf beats its neighbours and compaction leaves it alone
        const n = hubs + cap, edges: [number, number][] = [];
        const role = byPriority(Array.from({ length: n }, (_, i) => i));
        const start = Array<number>(n).fill(NO_COLOR);
        for (let l = 0; l < cap; l++) start[role[hubs + l]] = l;
        for (let h = 0; h < hubs; h++) {
          for (let k = h + 1; k < hubs; k++) edges.push([role[h], role[k]]);
          for (let l = 0; l < cap; l++) edges.push([role[h], role[hubs + l]]);
        }
        const r = await check(device, pipelines, { name: `cap ${cap}, ${hubs} hubs, ${rounds} rounds`, n, dynamic: Array(n).fill(true), edges, start, cap, rounds });
        // The 2D module answers colour 63 when all 64 are taken, so a cap of 64 leaves nobody on the search
        if (cap < MAX_COLORS) {
          assert.equal(r.pendingAfter, hubs, 'every hub stays pending');
          assert.equal(r.searched, 1, 'the hub that beats the others searched; the others wait on it');
        }
      }
    }
  }
});

gpuTest('pending colour search: a pending neighbour that settles in a later round, on either side of the body in priority', async (device) => {
  const pipelines = pipelinesOf(device);
  let searched = 0, settledLate = 0;
  for (const cap of [3, 4, 6]) {
    for (let trial = 0; trial < 24; trial++) {
      // Roles: a hub H; `cap - 1` settled leaves of H holding colours 1 .. cap - 1; a neighbour L of H that starts on
      // colour 0 and clashes with its own other neighbour M (also colour 0), so one of L and M is pending; a tail T on
      // M. Colour 0 is the one colour H could take: it is free for H only while L is pending or once L has left it.
      // The six orders of H, L and M in priority decide who waits for whom over the rounds; a second ring of the same
      // shape hangs off L, so L's own settling waits a round or two more in some orders.
      // The graph sits after `off` static bodies, so its bodies' indices (and with them the priorities) change with
      // the trial; H, L and M take the first three indices in the order the trial asks for
      const off = 7 * trial + cap;
      const [p0, p1, p2] = byPriority([off, off + 1, off + 2]);
      const orders = [[p0, p1, p2], [p0, p2, p1], [p1, p0, p2], [p1, p2, p0], [p2, p0, p1], [p2, p1, p0]];
      const [H, L, M] = orders[trial % 6];
      const ids = new Map<number, number>([[off, off], [off + 1, off + 1], [off + 2, off + 2]]);
      const id = (x: number) => { if (!ids.has(x)) ids.set(x, off + ids.size); return ids.get(x)!; };
      const edges: [number, number][] = [], colours = new Map<number, number>();
      const edge = (a: number, b: number) => edges.push([id(a), id(b)]);
      colours.set(id(H), trial % 2 === 0 ? NO_COLOR : 0);
      colours.set(id(L), 0); colours.set(id(M), 0);
      edge(H, L); edge(L, M);
      for (let c = 1; c < cap; c++) { const leaf = 1000 + c; colours.set(id(leaf), c); edge(H, leaf); }
      // M's and L's other neighbours hold some of the colours, so where they resettle varies with the trial
      for (let c = 0; c < cap; c++) {
        if ((trial >> (c % 3)) & 1) { const x = 2000 + c; colours.set(id(x), c); edge(M, x); }
        if ((trial >> ((c + 1) % 3)) & 1) { const x = 3000 + c; colours.set(id(x), c); edge(L, x); }
      }
      const T = 4000; colours.set(id(T), NO_COLOR); edge(M, T);
      const n = off + ids.size, start = Array.from({ length: n }, (_, i) => colours.get(i) ?? NO_COLOR);
      const dynamic = Array.from({ length: n }, (_, i) => i >= off);
      for (const rounds of [2, 8]) {
        const g: Graph = { name: `cap ${cap}, trial ${trial}, ${rounds} rounds`, n, dynamic, edges, start, cap, rounds };
        const r = await check(device, pipelines, g);
        searched += r.searched;
        // A neighbour of H that was pending after the first round and settled by the last
        const one = colourOnCpu({ ...g, rounds: 1 }), all = colourOnCpu(g);
        for (const x of [L, M]) if ((one[id(x)] & PENDING) !== 0 && (all[id(x)] & PENDING) === 0) settledLate++;
      }
    }
  }
  assert.ok(searched >= 10, `the search came up empty in only ${searched} cases`);
  assert.ok(settledLate >= 10, `a neighbour settled after the first round in only ${settledLate} cases`);
});

gpuTest('pending colour search: random graphs under small caps, static bodies among them, every round count', async (device) => {
  const pipelines = pipelinesOf(device);
  const rnd = rng(7);
  let searched = 0, pending = 0;
  for (const [n, degree, cap] of [[3000, 3, 2], [3000, 4, 3], [3000, 6, 3], [4000, 6, 4], [4000, 10, 5], [4000, 12, 8], [2000, 40, 12], [1500, 80, 24]] as const) {
    for (const rounds of [2, 4, 8, 16, 32]) {
      const edges: [number, number][] = [];
      for (let e = 0; e < (n * degree) / 2; e++) {
        // Half the edges join near indices (neighbours in one workgroup), half any two bodies
        const a = Math.floor(rnd() * n), b = rnd() < 0.5 ? Math.min(n - 1, a + 1 + Math.floor(rnd() * 8)) : Math.floor(rnd() * n);
        if (a !== b) edges.push([a, b]);
      }
      const dynamic = Array.from({ length: n }, () => rnd() > 0.05);
      // A third uncoloured, the rest on any colour under the cap (so clashes too), a few past the cap
      const start = Array.from({ length: n }, () => { const x = rnd(); return x < 0.33 ? NO_COLOR : x < 0.97 ? Math.floor(rnd() * cap) : cap + Math.floor(rnd() * 3); });
      const r = await check(device, pipelines, { name: `${n} bodies, degree ${degree}, cap ${cap}, ${rounds} rounds`, n, dynamic, edges, start, cap, rounds });
      searched += r.searched; pending += r.pendingAfter;
    }
  }
  assert.ok(searched > 1000, `the search came up empty for only ${searched} bodies`);
  assert.ok(pending > searched, 'bodies waiting on a searched one are among the cases');
});
