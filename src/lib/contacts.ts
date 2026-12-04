// Contact events: after each step, a compute pass over the pairs the step touched, for the pairs
// with a body that reports contacts. Each such pair goes into this step's hash set; one missing
// from last step's set began touching (with where, the normal and how hard), and one in last
// step's set missing from this one's stopped. So only the changes come back, a few bytes each,
// with the next readback; pair keys are lifetime IDs, independent of reusable solver slots.
//
// With CCD on (STE-3343 WC-13 slice 3) a speculative contact, found with its surfaces apart, is not touching: the
// `touching` pass of OPEN_WGSL (a rewrite of WGSL, compiled the first time a step passes `open`) counts a contact
// when its c0x is at most `open`, the margin over (1 − α). An open contact stores (gap + margin)/(1 − α), above it
// for any gap > 0; a closed one at most the margin. A fast body's begin then comes at the step after the speculative
// contact stopped it, as without CCD, with that step's impulse, the impact's: in the step that closes the gap the
// speculative contact pushes only the overshoot (0.43 of a 5 N·s landing). Without CCD nothing of it is compiled or
// written: the module and its params are what they were.

import { BindGroupCache } from '../avbd3d/gpu/bind-group-cache.ts';
import { B_INITIAL_POS, B_POS, B_ROT, B_SIZE, BODY_FLOATS, C_MANIFOLDS, LIFECYCLE_FLAGS_WGSL } from '../avbd3d/gpu/layout.ts';
import { S_SLEEPING } from '../avbd3d/gpu/sleeping.ts';

/** Words at the start of the table buffer: events written (may pass the capacity), set full. */
const HEAD_WORDS = 4;
/** vec4s per event: type, bodies and step; point and impulse; normal. */
const EVENT_VEC4S = 3;
export const BEGIN = 1;
export const END = 2;

/** The sets' hashing, shared by the event module and the held-pairs module (one probe sequence). */
const HASH_WGSL = /* wgsl */ `fn hash32(x0: u32) -> u32 {
  var x = x0;
  x = (x ^ (x >> 16u)) * 0x7feb352du;
  x = (x ^ (x >> 15u)) * 0x846ca68bu;
  return x ^ (x >> 16u);
}
`;

const SET_WGSL = /* wgsl */ `fn slotOf(base: u32, h: u32) -> u32 {
  return ${HEAD_WORDS}u + 2u * (base + h);
}

fn insert(base: u32, a: u32, b: u32) {
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.mask;
  for (var probe = 0u; probe <= 2u * params.mask + 1u; probe++) {
    let s = slotOf(base, h);
    let r = atomicCompareExchangeWeak(&table[s], 0u, a + 1u);
    if (r.exchanged) {
      atomicStore(&table[s + 1u], b);
      return;
    }
    // (A weak exchange can fail with the slot still empty: try it again)
    if (r.old_value != 0u) { h = (h + 1u) & params.mask; }
  }
  atomicOr(&table[1], 1u);
}

fn has(base: u32, a: u32, b: u32) -> bool {
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.mask;
  for (var probe = 0u; probe <= params.mask; probe++) {
    let s = slotOf(base, h);
    let k = atomicLoad(&table[s]);
    if (k == 0u) { return false; }
    if (k == a + 1u && atomicLoad(&table[s + 1u]) == b) { return true; }
    h = (h + 1u) & params.mask;
  }
  return false;
}
`;

const WGSL = /* wgsl */ `
struct Manifold { ids: vec4u, geo: vec4f }   // a, b (a > b), first contact, count (low 4 bits); normal (b to a)
struct Contact { rA: vec3f, key: u32, rB: vec3f, c0x: f32, pen: vec3f, c0y: f32, lam: vec3f, c0z: f32 }
struct Params { prev: u32, now: u32, mask: u32, capacity: u32, pairs: u32, step: u32, dt: f32, pad: u32 }

@group(0) @binding(0) var<storage, read> bodies: array<vec4f>;
@group(0) @binding(1) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(2) var<storage, read> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read> watch: array<u32>;
@group(0) @binding(5) var<storage, read_write> table: array<atomic<u32>>;   // head, then two sets: per slot a + 1, b
@group(0) @binding(6) var<storage, read_write> events: array<vec4f>;
@group(0) @binding(7) var<uniform> params: Params;

const STRIDE = ${BODY_FLOATS / 4}u;

${HASH_WGSL}
fn turn(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

${SET_WGSL}
fn emit(kind: u32, a: u32, b: u32, point: vec3f, impulse: f32, normal: vec3f) {
  let e = atomicAdd(&table[0], 1u);
  if (e >= params.capacity) { return; }
  events[${EVENT_VEC4S}u * e] = bitcast<vec4f>(vec4u(kind, a, b, params.step));
  events[${EVENT_VEC4S}u * e + 1u] = vec4f(point, impulse);
  events[${EVENT_VEC4S}u * e + 2u] = vec4f(normal, 0.0);
}

/** Per pair this step: into this step's set, and a begin if it wasn't in last step's. */
@compute @workgroup_size(64)
fn touching(@builtin(global_invocation_id) id: vec3u) {
  let m = id.x;
  if (m >= min(counters[${C_MANIFOLDS}u], params.pairs)) { return; }
  let mf = manifolds[m];
  let count = mf.ids.w & 15u;
  let a = mf.ids.x;
  let b = mf.ids.y;
  let idA = watch[a] & 0x7fffffffu;
  let idB = watch[b] & 0x7fffffffu;
  if (count == 0u || ((watch[a] | watch[b]) & 0x80000000u) == 0u || idA == 0u || idB == 0u) { return; }
  insert(params.now, idA, idB);
  if (has(params.prev, idA, idB)) { return; }
  // Where (the points' average, on a) and how hard (the normal force over the step)
  let pA = bodies[a * STRIDE + ${B_POS / 4}u].xyz;
  let qA = bodies[a * STRIDE + ${B_ROT / 4}u];
  var point = vec3f(0.0);
  var force = 0.0;
  for (var i = 0u; i < count; i++) {
    let k = contacts[mf.ids.z + i];
    point += turn(qA, k.rA) + pA;
    force += k.lam.x;
  }
  emit(${BEGIN}u, idA, idB, point / f32(count), abs(force) * params.dt, mf.geo.xyz);
}

/** Per slot of last step's set: an end if the pair isn't in this step's. */
@compute @workgroup_size(64)
fn ended(@builtin(global_invocation_id) id: vec3u) {
  if (id.x > params.mask) { return; }
  let s = slotOf(params.prev, id.x);
  let k = atomicLoad(&table[s]);
  if (k == 0u) { return; }
  let b = atomicLoad(&table[s + 1u]);
  if (!has(params.now, k - 1u, b)) { emit(${END}u, k - 1u, b, vec3f(0.0), 0.0, vec3f(0.0)); }
}
`;

/** WGSL with CCD's rule (WC-13 slice 3): params' last word is `open`, and a pair touches once a contact is closed. */
function openWGSL(code: string): string {
  const rewrite = (from: string, to: string) => {
    if (code.split(from).length !== 2) throw new Error('contact events: the touching pass changed; update openWGSL in ./contacts.ts');
    code = code.replace(from, to);
  };
  rewrite('struct Params { prev: u32, now: u32, mask: u32, capacity: u32, pairs: u32, step: u32, dt: f32, pad: u32 }',
    '// open: a contact with c0x above it is a speculative one, found with its surfaces apart (CCD, WC-13 slice 3)\n' +
    'struct Params { prev: u32, now: u32, mask: u32, capacity: u32, pairs: u32, step: u32, dt: f32, open: f32 }');
  rewrite('  insert(params.now, idA, idB);\n  if (has(params.prev, idA, idB)) { return; }',
    '  // Speculative contacts touch once a step finds their gap closed\n' +
    '  var closed = false;\n' +
    '  for (var i = 0u; i < count; i++) {\n' +
    '    if (contacts[mf.ids.z + i].c0x <= params.open) { closed = true; }\n' +
    '  }\n' +
    '  if (!closed) { return; }\n' +
    '  insert(params.now, idA, idB);\n  if (has(params.prev, idA, idB)) { return; }');
  return code;
}
export const OPEN_WGSL = openWGSL(WGSL);

/** Where a sleeping World keeps its sleep states (GpuSolver3D.sleepStateBinding): the buffer and the state words' offset. */
export interface ContactSleep { buffer: GPUBuffer; state: number }

/**
 * A sleeping World only (S4, STE-3332): pairs held across sleep. A sleeping body's record holds
 * mass 0, so it and what it rests on (sleeping or fixed) make no pair: without this a touching pair
 * would end when its island fell asleep and begin again when it woke still touching. Between
 * `touching` and `ended`, in the same pass: `holdNote` keeps, beside each pair of this step's set, the
 * slots it was made from (the sets hold lifetime IDs only); `holdCarry` carries a pair of last step's
 * set that this step's lacks into this step's, with its slots, while both bodies are still the same
 * ones, enabled, with mass 0 (sleeping or fixed), at least one sleeping, and one of them reporting.
 * So `ended` finds it, and on a wake still touching `touching` finds it in last step's set.
 */
const heldWGSL = (sleep: ContactSleep): string => /* wgsl */ `
struct Manifold { ids: vec4u, geo: vec4f }
struct Params { prev: u32, now: u32, mask: u32, capacity: u32, pairs: u32, step: u32, dt: f32, pad: u32 }

@group(0) @binding(0) var<storage, read> bodies: array<vec4f>;
@group(0) @binding(1) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read> watch: array<u32>;
@group(0) @binding(4) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> slots: array<u32>;   // beside each set slot: the pair's slots a, b
@group(0) @binding(6) var<storage, read> sleep: array<u32>;
@group(0) @binding(7) var<uniform> params: Params;

const STRIDE = ${BODY_FLOATS / 4}u;
${LIFECYCLE_FLAGS_WGSL}
${HASH_WGSL}
${SET_WGSL}
/** Where (a, b) is in the set at base (its slot index), or none. */
fn find(base: u32, a: u32, b: u32) -> u32 {
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.mask;
  for (var probe = 0u; probe <= params.mask; probe++) {
    let k = atomicLoad(&table[slotOf(base, h)]);
    if (k == 0u) { return 0xffffffffu; }
    if (k == a + 1u && atomicLoad(&table[slotOf(base, h) + 1u]) == b) { return h; }
    h = (h + 1u) & params.mask;
  }
  return 0xffffffffu;
}

fn keep(base: u32, h: u32, a: u32, b: u32) {
  slots[2u * (base + h)] = a;
  slots[2u * (base + h) + 1u] = b;
}

/** Per pair this step (as touching): its slots beside it. */
@compute @workgroup_size(64)
fn holdNote(@builtin(global_invocation_id) id: vec3u) {
  let m = id.x;
  if (m >= min(counters[${C_MANIFOLDS}u], params.pairs)) { return; }
  let mf = manifolds[m];
  let a = mf.ids.x;
  let b = mf.ids.y;
  let idA = watch[a] & 0x7fffffffu;
  let idB = watch[b] & 0x7fffffffu;
  if ((mf.ids.w & 15u) == 0u || ((watch[a] | watch[b]) & 0x80000000u) == 0u || idA == 0u || idB == 0u) { return; }
  let h = find(params.now, idA, idB);
  if (h != 0xffffffffu) { keep(params.now, h, a, b); }
}

fn inert(i: u32) -> bool {
  return bodies[i * STRIDE + ${B_SIZE / 4}u].w <= 0.0 && (lifecycleBits(bodies[i * STRIDE + ${B_INITIAL_POS / 4}u].w) & 2u) == 0u;
}
fn asleep(i: u32) -> bool { return (sleep[${sleep.state}u + i] & ${S_SLEEPING}u) != 0u; }

/** Per slot of last step's set: a pair this step's lacks is carried into it while held asleep. */
@compute @workgroup_size(64)
fn holdCarry(@builtin(global_invocation_id) id: vec3u) {
  if (id.x > params.mask) { return; }
  let k = atomicLoad(&table[slotOf(params.prev, id.x)]);
  if (k == 0u) { return; }
  let idA = k - 1u;
  let idB = atomicLoad(&table[slotOf(params.prev, id.x) + 1u]);
  if (has(params.now, idA, idB)) { return; }
  let a = slots[2u * (params.prev + id.x)];
  let b = slots[2u * (params.prev + id.x) + 1u];
  let n = arrayLength(&watch);
  if (a >= n || b >= n) { return; }
  if ((watch[a] & 0x7fffffffu) != idA || (watch[b] & 0x7fffffffu) != idB || ((watch[a] | watch[b]) & 0x80000000u) == 0u) { return; }
  if (!inert(a) || !inert(b) || !(asleep(a) || asleep(b))) { return; }
  insert(params.now, idA, idB);
  let h = find(params.now, idA, idB);
  if (h != 0xffffffffu) { keep(params.now, h, a, b); }
}
`;

/** One event as read back: begin or end, the bodies' lifetime IDs, and for a begin where and how hard. */
export interface RawContactEvent {
  kind: typeof BEGIN | typeof END;
  a: number;
  b: number;
  step: number;
  point: [number, number, number];
  normal: [number, number, number];
  impulse: number;
}

export class ContactWatch {
  private readonly device: GPUDevice;
  private readonly pipelines: Record<'touching' | 'ended', GPUComputePipeline>;
  /** CCD's touching pass (OPEN_WGSL), made the first time a step passes `open`. */
  private touchingOpen: GPUComputePipeline | null = null;
  private readonly layout: GPUBindGroupLayout;
  /** Per slot: lifetime ID in bits 0..30, reporting in bit 31. */
  private readonly watch: GPUBuffer;
  private readonly table: GPUBuffer;
  private readonly events: GPUBuffer;
  private readonly params: GPUBuffer;
  /** Slots per set (a power of two). */
  private readonly setSlots: number;
  /** The pairs it was sized for (each set holds at least twice as many). */
  readonly pairs: number;
  readonly capacity: number;
  /**
   * Its bind groups by the step storage they read: two, for the solver's two ping-pong contact
   * storages (one group made each step, as the parity swapped, before).
   */
  private readonly groups: BindGroupCache;
  /** Which set is this step's. */
  private flip = 0;
  private readonly bodies: GPUBuffer;
  /** A sleeping World's: pairs held across sleep (heldWGSL), their pipelines, layout and slots beside the sets. */
  private readonly held: { sleep: ContactSleep; pipelines: Record<'holdNote' | 'holdCarry', GPUComputePipeline>; layout: GPUBindGroupLayout; slots: GPUBuffer } | null = null;

  /** `sleep`: a sleeping World's sleep states, for pairs held across sleep (none: exactly as before). */
  constructor(device: GPUDevice, bodies: GPUBuffer, maxBodies: number, pairs: number, capacity: number, sleep: ContactSleep | null = null) {
    this.device = device;
    this.bodies = bodies;
    this.capacity = capacity;
    this.pairs = pairs;
    this.setSlots = 2 ** Math.ceil(Math.log2(Math.max(64, 2 * pairs)));
    const module = device.createShaderModule({ label: 'contact events', code: WGSL });
    const types: GPUBufferBindingType[] = ['read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'uniform'];
    this.layout = device.createBindGroupLayout({ label: 'contact events', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const make = (entryPoint: string) => device.createComputePipeline({ label: `contact events ${entryPoint}`, layout, compute: { module, entryPoint } });
    this.pipelines = { touching: make('touching'), ended: make('ended') };
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.watch = device.createBuffer({ label: 'contact watch', size: Math.max(16, maxBodies * 4), usage: storage });
    this.table = device.createBuffer({ label: 'contact sets', size: (HEAD_WORDS + 4 * this.setSlots) * 4, usage: storage });
    this.events = device.createBuffer({ label: 'contact events', size: capacity * EVENT_VEC4S * 16, usage: storage });
    this.params = device.createBuffer({ label: 'contact params', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.groups = new BindGroupCache(device, sleep ? 4 : 2);
    if (sleep) {
      const module = device.createShaderModule({ label: 'contact events held', code: heldWGSL(sleep) });
      const types: GPUBufferBindingType[] = ['read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'read-only-storage', 'uniform'];
      const layout = device.createBindGroupLayout({ label: 'contact events held', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      const make = (entryPoint: string) => device.createComputePipeline({ label: entryPoint, layout: pipelineLayout, compute: { module, entryPoint } });
      const slots = device.createBuffer({ label: 'contact slots', size: 4 * this.setSlots * 4, usage: storage });
      this.held = { sleep, pipelines: { holdNote: make('holdNote'), holdCarry: make('holdCarry') }, layout, slots };
    }
  }

  /** The bind group for a step that left `storage`, made only the first time. */
  private group(storage: { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }): GPUBindGroup {
    const buffers = [this.bodies, storage.manifolds, storage.contacts, storage.counters, this.watch, this.table, this.events, this.params];
    return this.groups.get(this.layout, () => this.layout, buffers);
  }

  /** The held-pairs group for a step that left `storage` (a sleeping World's). */
  private heldGroup(storage: { manifolds: GPUBuffer; counters: GPUBuffer }): GPUBindGroup {
    const held = this.held!;
    const buffers = [this.bodies, storage.manifolds, storage.counters, this.watch, this.table, held.slots, held.sleep.buffer, this.params];
    return this.groups.get(held.layout, () => held.layout, buffers);
  }

  /**
   * Make the bind groups for these step storages now (at most two: the solver's
   * `contactStorages()`), so `run` over either makes none. Runs no pass.
   */
  prewarm(storages: readonly { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }[]): void {
    if (storages.length > 2) throw new Error('ContactWatch.prewarm: at most two storages (the solver ping-pongs two)');
    for (const storage of storages) {
      this.group(storage);
      if (this.held) this.heldGroup(storage);
    }
  }

  /** The most pairs a watch can be sized for whose sets fit in `bytes` (one binding). */
  static maxPairs(bytes: number): number {
    const slots = Math.floor((bytes / 4 - HEAD_WORDS) / 4);
    return slots >= 64 ? 2 ** Math.floor(Math.log2(slots)) / 2 : 0;
  }

  /** Which bodies report their contacts. */
  setWatched(indices: number[], ids: number[], on: boolean[]): void {
    indices.forEach((index, k) => this.device.queue.writeBuffer(this.watch, index * 4, new Uint32Array([ids[k] | (on[k] ? 0x80000000 : 0)])));
  }

  /**
   * After a step: its pairs against the last step's. `open` (CCD on, WC-13 slice 3): the contact margin over
   * (1 − α); a contact whose c0x is above it is speculative (found with its surfaces apart) and does not touch.
   * Without it every contact touches, as before.
   */
  run(storage: { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }, pairs: number, step: number, dt: number, open?: number): void {
    const d = this.device;
    const group = this.group(storage);
    const held = this.held ? this.heldGroup(storage) : null;
    this.flip = 1 - this.flip;
    const [old, now] = this.flip ? [0, this.setSlots] : [this.setSlots, 0];
    const params = new Uint32Array([old, now, this.setSlots - 1, this.capacity, pairs, step, 0, 0]);
    new Float32Array(params.buffer)[6] = dt;
    if (open !== undefined) {
      new Float32Array(params.buffer)[7] = open;
      if (!this.touchingOpen) {
        const module = d.createShaderModule({ label: 'contact events (ccd)', code: OPEN_WGSL });
        this.touchingOpen = d.createComputePipeline({ label: 'contact events touching (ccd)', layout: d.createPipelineLayout({ bindGroupLayouts: [this.layout] }), compute: { module, entryPoint: 'touching' } });
      }
    }
    d.queue.writeBuffer(this.params, 0, params);
    const encoder = d.createCommandEncoder({ label: 'contact events' });
    encoder.clearBuffer(this.table, (HEAD_WORDS + 2 * now) * 4, 2 * this.setSlots * 4);
    const pass = encoder.beginComputePass({ label: 'contact events' });
    pass.setBindGroup(0, group);
    pass.setPipeline(open !== undefined ? this.touchingOpen! : this.pipelines.touching);
    pass.dispatchWorkgroups(Math.max(1, Math.ceil(pairs / 64)));
    if (held) {
      pass.setPipeline(this.held!.pipelines.holdNote);
      pass.setBindGroup(0, held);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(pairs / 64)));
      pass.setPipeline(this.held!.pipelines.holdCarry);
      pass.dispatchWorkgroups(Math.ceil(this.setSlots / 64));
      pass.setBindGroup(0, group);
    }
    pass.setPipeline(this.pipelines.ended);
    pass.dispatchWorkgroups(Math.ceil(this.setSlots / 64));
    pass.end();
    d.queue.submit([encoder.finish()]);
  }

  /**
   * The events since the last read (and how many didn't fit), clearing them. `full`: a step since
   * the last read had more touching pairs than a set holds; those steps' events are unreliable
   * (a pair left out of a set reads as beginning again, or as ending, at the next step).
   */
  async read(): Promise<{ events: RawContactEvent[]; dropped: number; full: boolean }> {
    const d = this.device;
    const size = 16 + this.capacity * EVENT_VEC4S * 16;
    const staging = d.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = d.createCommandEncoder({ label: 'read contact events' });
    encoder.copyBufferToBuffer(this.table, 0, staging, 0, 16);
    encoder.copyBufferToBuffer(this.events, 0, staging, 16, size - 16);
    encoder.clearBuffer(this.table, 0, 16);
    d.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    const u = new Uint32Array(bytes);
    const f = new Float32Array(bytes);
    const n = Math.min(u[0], this.capacity);
    const events: RawContactEvent[] = [];
    for (let e = 0; e < n; e++) {
      const o = 4 + e * EVENT_VEC4S * 4;
      events.push({
        kind: u[o] as typeof BEGIN | typeof END,
        a: u[o + 1],
        b: u[o + 2],
        step: u[o + 3],
        point: [f[o + 4], f[o + 5], f[o + 6]],
        impulse: f[o + 7],
        normal: [f[o + 8], f[o + 9], f[o + 10]],
      });
    }
    // In step order (within a step, as the GPU wrote them)
    events.sort((x, y) => x.step - y.step);
    return { events, dropped: u[0] - n, full: u[1] !== 0 };
  }

  /** @internal World.save and World.restore: the buffers a step carries forward (the watch, both sets, unread events, held slots). */
  snapshotBuffers(): { name: string; buffer: GPUBuffer }[] {
    const list = [{ name: 'contactWatch', buffer: this.watch }, { name: 'contactSets', buffer: this.table }, { name: 'contactEvents', buffer: this.events }];
    if (this.held) list.push({ name: 'contactHeld', buffer: this.held.slots });
    return list;
  }

  /** @internal Which set is this step's (World.save, World.restore). */
  get parity(): number { return this.flip; }
  set parity(flip: number) { this.flip = flip; }

  destroy(): void {
    this.groups.clear();
    for (const b of [this.watch, this.table, this.events, this.params]) b.destroy();
    this.held?.slots.destroy();
  }
}
