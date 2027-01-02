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
//
// Since STE-3732 (2026-12-04) the begin also carries the pair's speculative pushes since its last closed step: each step
// a pair's all-open manifolds add their push (|Σ λ.x|·dt) to the pair's entry in this step's pending set (a third table,
// `contact pending`, the CCD module's eighth storage binding, double-buffered as the pair sets are), `pendingCarry` adds
// last step's entry to it while the pair is still all open, and a begin adds last step's entry to its own impulse. A
// pair that misses a step, or touches, drops its entry. The buffer is made with the CCD pass, so a World that never
// steps with CCD has none.

import { BindGroupCache } from '../avbd3d/gpu/bind-group-cache.ts';
import {
  B_INITIAL_POS, B_INITIAL_ROT, B_POS, B_ROT, B_SIZE, BODY_FLOATS, C_MANIFOLDS, C_STEP_HELD,
  LIFECYCLE_FLAGS_WGSL, MANIFOLD_WORDS, SDF_ROLLING_BIT, SPHERE_FEATURE, STICK_BIT,
} from '../avbd3d/gpu/layout.ts';
import { rigidMarginHelper } from '../avbd3d/gpu/wgsl-rigid-margin.ts';
import { S_SLEEPING } from '../avbd3d/gpu/sleeping.ts';
import { C_OVERFLOW } from '../core/gpu-layout.ts';

/** Words at the start of the table buffer: events written (may pass the capacity), set full. */
const HEAD_WORDS = 4;
/** vec4s per event: type, bodies and step; point and impulse; normal or (forceOnA, load). */
const EVENT_VEC4S = 3;
export const FORCE = 0;
export const BEGIN = 1;
export const END = 2;
type ContactStorage = { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer };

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

const HEADER_WGSL = /* wgsl */ `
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
`;

const WGSL = HEADER_WGSL + /* wgsl */ `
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

// Force samples use the raw solved rows, including speculative pushes, exactly once at their own dt.
// Every manifold has its own link, so even a full set of begin/end pairs cannot truncate a load.
// A separate dispatch owns each bucket. It orders its list by pair and feature before summing,
// keeping hash collisions separate and avoiding float atomics and cross-workgroup waits.
const FORCE_WGSL = HEADER_WGSL + /* wgsl */ `
@group(0) @binding(8) var<storage, read_write> links: array<atomic<u32>>;

// Here binding 4 holds [rigid lifetime ID (0 for sensors/particles), threshold (-1 for off)].
fn threshold(i: u32) -> f32 { return bitcast<f32>(watch[2u * i + 1u]); }

@compute @workgroup_size(64)
fn bin(@builtin(global_invocation_id) id: vec3u) {
  let m = id.x;
  if (m >= min(counters[${C_MANIFOLDS}u], params.pairs) ||
      counters[${C_OVERFLOW}u] != 0u || counters[${C_STEP_HELD}u] != 0u) { return; }
  let ids = manifolds[m].ids;
  let a = ids.x;
  let b = ids.y;
  if ((ids.w & 15u) == 0u || watch[2u * a] == 0u || watch[2u * b] == 0u ||
      (threshold(a) < 0.0 && threshold(b) < 0.0)) { return; }
  let h = hash32((a * 0x9e3779b1u) ^ hash32(b)) % params.pairs;
  let prev = atomicExchange(&links[h], m + 1u);
  atomicStore(&links[params.pairs + m], prev);
}

fn before(i: u32, j: u32) -> bool {
  let a = manifolds[i - 1u].ids;
  let b = manifolds[j - 1u].ids;
  if (a.x != b.x) { return a.x < b.x; }
  if (a.y != b.y) { return a.y < b.y; }
  let ka = contacts[a.z].key;
  let kb = contacts[b.z].key;
  return select(ka < kb, i < j, ka == kb);
}

fn next(i: u32) -> u32 { return atomicLoad(&links[params.pairs + i - 1u]); }

@compute @workgroup_size(64)
fn loads(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.pairs) { return; }
  var head = atomicLoad(&links[id.x]);
  if (head == 0u) { return; }
  var rest = next(head);
  if (rest != 0u) {
    atomicStore(&links[params.pairs + head - 1u], 0u);
    while (rest != 0u) {
      let item = rest;
      rest = next(rest);
      var prev = 0u;
      var cur = head;
      while (cur != 0u && before(cur, item)) { prev = cur; cur = next(cur); }
      atomicStore(&links[params.pairs + item - 1u], cur);
      if (prev == 0u) { head = item; }
      else { atomicStore(&links[params.pairs + prev - 1u], item); }
    }
  }
  while (head != 0u) {
    let pair = manifolds[head - 1u].ids.xy;
    let a = pair.x;
    let b = pair.y;
    let pA = bodies[a * STRIDE + ${B_POS / 4}u].xyz;
    let qA = bodies[a * STRIDE + ${B_ROT / 4}u];
    let initialA = bodies[a * STRIDE + ${B_INITIAL_ROT / 4}u];
    var load = 0.0;
    var onA = vec3f(0.0);
    var arm = vec3f(0.0);
    while (head != 0u) {
      let mf = manifolds[head - 1u];
      if (any(mf.ids.xy != pair)) { break; }
      for (var i = 0u; i < (mf.ids.w & 15u); i++) {
        let k = contacts[mf.ids.z + i];
        let f = max(0.0, -k.lam.x);
        load += f;
        onA += mf.geo.xyz * f;
        // Same arm as evalContact in wgsl-solve.ts, including rolling and impact rows.
        let start = (k.key & ~${STICK_BIT}u) == ${SPHERE_FEATURE}u || (k.key & ${SDF_ROLLING_BIT}u) != 0u;
        arm += turn(select(qA, initialA, start), k.rA) * f;
      }
      head = next(head);
    }
    let ta = threshold(a);
    let tb = threshold(b);
    if (load > 0.0 && ((ta >= 0.0 && load >= ta) || (tb >= 0.0 && load >= tb))) {
      let e = atomicAdd(&table[0], 1u);
      if (e >= params.capacity) { continue; }
      events[${EVENT_VEC4S}u * e] = bitcast<vec4f>(vec4u(${FORCE}u, watch[2u * a], watch[2u * b], params.step));
      events[${EVENT_VEC4S}u * e + 1u] = vec4f(pA + arm / load, load * params.dt);
      events[${EVENT_VEC4S}u * e + 2u] = vec4f(onA, load);
    }
  }
}
`;

/** Per slot of a pending set (CCD, STE-3732): a + 1, b, the pair's speculative push so far (f32 bits), unused. */
const PENDING_WORDS = 4;

const PENDING_WGSL = /* wgsl */ `
// The pair's speculative pushes since its last closed step (STE-3732): two sets, as the table's
@group(0) @binding(8) var<storage, read_write> pending: array<atomic<u32>>;

const PENDING_NONE = 0xffffffffu;

/** The pair's slot (its first word) in the pending set at \`base\`, made when \`make\`; PENDING_NONE when none (or full). */
fn pendingSlot(base: u32, a: u32, b: u32, make: bool) -> u32 {
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.mask;
  for (var probe = 0u; probe <= 2u * params.mask + 1u; probe++) {
    let s = ${PENDING_WORDS}u * (base + h);
    var k = atomicLoad(&pending[s]);
    if (k == 0u) {
      if (!make) { return PENDING_NONE; }
      let r = atomicCompareExchangeWeak(&pending[s], 0u, a + 1u);
      if (r.exchanged) {
        atomicStore(&pending[s + 1u], b);
        return s;
      }
      // (A weak exchange can fail with the slot still empty: try it again)
      if (r.old_value == 0u) { continue; }
      k = r.old_value;
    }
    // (A pair's second manifold can find its slot before its b is written and make another: the sum below takes both)
    if (k == a + 1u && atomicLoad(&pending[s + 1u]) == b) { return s; }
    h = (h + 1u) & params.mask;
  }
  return PENDING_NONE;
}

fn pendingAdd(s: u32, push: f32) {
  var old = atomicLoad(&pending[s + 2u]);
  loop {
    let r = atomicCompareExchangeWeak(&pending[s + 2u], old, bitcast<u32>(bitcast<f32>(old) + push));
    if (r.exchanged) { break; }
    old = r.old_value;
  }
}

/** The pair's push in the pending set at \`base\`, every slot of it. */
fn pendingSum(base: u32, a: u32, b: u32) -> f32 {
  var total = 0.0;
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.mask;
  for (var probe = 0u; probe <= params.mask; probe++) {
    let s = ${PENDING_WORDS}u * (base + h);
    let k = atomicLoad(&pending[s]);
    if (k == 0u) { break; }
    if (k == a + 1u && atomicLoad(&pending[s + 1u]) == b) { total += bitcast<f32>(atomicLoad(&pending[s + 2u])); }
    h = (h + 1u) & params.mask;
  }
  return total;
}

/** Per slot of last step's pending set: carried into this step's while its pair is still all open (there, not touching). */
@compute @workgroup_size(64)
fn pendingCarry(@builtin(global_invocation_id) id: vec3u) {
  if (id.x > params.mask) { return; }
  let s = ${PENDING_WORDS}u * (params.prev + id.x);
  let k = atomicLoad(&pending[s]);
  if (k == 0u) { return; }
  let b = atomicLoad(&pending[s + 1u]);
  if (has(params.now, k - 1u, b)) { return; }
  let t = pendingSlot(params.now, k - 1u, b, false);
  if (t != PENDING_NONE) { pendingAdd(t, bitcast<f32>(atomicLoad(&pending[s + 2u]))); }
}
`;

/**
 * WGSL with CCD's rule (WC-13 slice 3): params' last word is `open`, and a pair touches once a contact is closed. Since
 * STE-3732 its speculative pushes go to the pending set, and its begin takes them (PENDING_WGSL).
 */
function openWGSL(code: string, fraction?: number): string {
  // A capped world uploads the two operands. Dividing the global margin
  // before taking the pair minimum would include still-open contacts.
  const extra = fraction === undefined ? '' : ', alpha: f32';
  const limit = fraction === undefined ? 'params.open' : 'rigidMargin(a, b, params.open) / (1.0 - params.alpha)';
  const rewrite = (from: string, to: string) => {
    if (code.split(from).length !== 2) throw new Error('contact events: the touching pass changed; update openWGSL in ./contacts.ts');
    code = code.replace(from, to);
  };
  rewrite('struct Params { prev: u32, now: u32, mask: u32, capacity: u32, pairs: u32, step: u32, dt: f32, pad: u32 }',
    '// open: a contact with c0x above it is a speculative one, found with its surfaces apart (CCD, WC-13 slice 3)\n' +
    `struct Params { prev: u32, now: u32, mask: u32, capacity: u32, pairs: u32, step: u32, dt: f32, open: f32${extra} }`);
  rewrite('  insert(params.now, idA, idB);\n  if (has(params.prev, idA, idB)) { return; }',
    '  // Speculative contacts touch once a step finds their gap closed\n' +
    '  var closed = false;\n' +
    '  for (var i = 0u; i < count; i++) {\n' +
    `    if (contacts[mf.ids.z + i].c0x <= ${limit}) { closed = true; }\n` +
    '  }\n' +
    '  if (!closed) {\n' +
    '    // Its push toward the pair\'s begin (STE-3732)\n' +
    '    var push = 0.0;\n' +
    '    for (var i = 0u; i < count; i++) { push += contacts[mf.ids.z + i].lam.x; }\n' +
    '    let s = pendingSlot(params.now, idA, idB, true);\n' +
    '    if (s != PENDING_NONE) { pendingAdd(s, abs(push) * params.dt); }\n' +
    '    return;\n' +
    '  }\n' +
    '  insert(params.now, idA, idB);\n  if (has(params.prev, idA, idB)) { return; }');
  rewrite(`  emit(${BEGIN}u, idA, idB, point / f32(count), abs(force) * params.dt, mf.geo.xyz);`,
    '  // With the pair\'s speculative pushes since its last closed step (STE-3732)\n' +
    `  emit(${BEGIN}u, idA, idB, point / f32(count), abs(force) * params.dt + pendingSum(params.prev, idA, idB), mf.geo.xyz);`);
  rewrite('@group(0) @binding(7) var<uniform> params: Params;\n', '@group(0) @binding(7) var<uniform> params: Params;\n' + PENDING_WGSL);
  return fraction === undefined ? code : code + rigidMarginHelper(fraction, true);
}
export const OPEN_WGSL = openWGSL(WGSL);

// Meshes, heightfields and compounds can have several closed patches for one pair.
// Publish a manifold index atomically, so a competing writer can read both endpoints
// immediately. A second dispatch replaces the winners with the usual pair set before
// CCD carry, sleep and end detection. No extra buffer or binding, even with CCD.
function patchWGSL(code: string): string {
  const insert = '  insert(params.now, idA, idB);';
  if (code.split(insert).length !== 2) throw new Error('contact events: expected one patch insertion');
  return code.replace(insert, /* wgsl */ `
  var h = hash32((idA * 0x9e3779b1u) ^ hash32(idB)) & params.mask;
  for (var probe = 0u; probe <= 2u * params.mask + 1u; probe++) {
    let s = slotOf(params.now, h);
    let old = atomicLoad(&table[s]);
    if (old != 0u) {
      let other = manifolds[old - 1u];
      if (any(other.ids.xy != mf.ids.xy)) {
        h = (h + 1u) & params.mask;
        continue;
      }
      if (!earlierPatch(mf, other)) { return; }
    }
    if (atomicCompareExchangeWeak(&table[s], old, m + 1u).exchanged) { return; }
  }
  atomicOr(&table[1], 1u);
}

// Match the host's previous choice among duplicate begins (recordOrder's unsigned
// point, impulse and normal words). Only competing patches need the comparison.
fn patchWords(mf: Manifold) -> vec4u {
  let a = mf.ids.x;
  let pA = bodies[a * STRIDE + ${B_POS / 4}u].xyz;
  let qA = bodies[a * STRIDE + ${B_ROT / 4}u];
  let count = mf.ids.w & 15u;
  var point = vec3f(0.0);
  var force = 0.0;
  for (var i = 0u; i < count; i++) {
    let k = contacts[mf.ids.z + i];
    point += turn(qA, k.rA) + pA;
    force += k.lam.x;
  }
  return bitcast<vec4u>(vec4f(point / f32(count), abs(force) * params.dt));
}

fn earlierPatch(a: Manifold, b: Manifold) -> bool {
  let x = patchWords(a);
  let y = patchWords(b);
  for (var i = 0u; i < 4u; i++) {
    if (x[i] != y[i]) { return x[i] < y[i]; }
  }
  let na = bitcast<vec3u>(a.geo.xyz);
  let nb = bitcast<vec3u>(b.geo.xyz);
  for (var i = 0u; i < 3u; i++) {
    if (na[i] != nb[i]) { return na[i] < nb[i]; }
  }
  return false;
}

@compute @workgroup_size(64)
fn publishPatches(@builtin(global_invocation_id) id: vec3u) {
  if (id.x > params.mask) { return; }
  let s = slotOf(params.now, id.x);
  let winner = atomicLoad(&table[s]);
  if (winner == 0u) { return; }
  let mf = manifolds[winner - 1u];
  let count = mf.ids.w & 15u;
  let a = mf.ids.x;
  let idA = watch[a] & 0x7fffffffu;
  let idB = watch[mf.ids.y] & 0x7fffffffu;
  atomicStore(&table[s], idA + 1u);
  atomicStore(&table[s + 1u], idB);`);
}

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
@group(0) @binding(5) var<storage, read_write> slots: array<atomic<u32>>;   // beside each set slot: the pair's slots a, b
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
  // Several patches can note the same pair. All publish identical slot indices.
  atomicStore(&slots[2u * (base + h)], a);
  atomicStore(&slots[2u * (base + h) + 1u], b);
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
  let a = atomicLoad(&slots[2u * (params.prev + id.x)]);
  let b = atomicLoad(&slots[2u * (params.prev + id.x) + 1u]);
  let n = arrayLength(&watch);
  if (a >= n || b >= n) { return; }
  if ((watch[a] & 0x7fffffffu) != idA || (watch[b] & 0x7fffffffu) != idB || ((watch[a] | watch[b]) & 0x80000000u) == 0u) { return; }
  if (!inert(a) || !inert(b) || !(asleep(a) || asleep(b))) { return; }
  insert(params.now, idA, idB);
  let h = find(params.now, idA, idB);
  if (h != 0xffffffffu) { keep(params.now, h, a, b); }
}
`;

/** One event as read back. On a force record the normal words carry the resultant on A. */
export interface RawContactEvent {
  kind: typeof BEGIN | typeof END | typeof FORCE;
  force?: number;
  a: number;
  b: number;
  step: number;
  point: [number, number, number];
  normal: [number, number, number];
  impulse: number;
}

/** What a begin's threshold needs of a body (Body.reportContacts, Body.minContactImpulse). */
export interface ImpactReporter { readonly reportContacts: boolean; readonly minContactImpulse: number }

/**
 * BodyOptions.minContactImpulse, applied by the host as events are delivered (no GPU work, no
 * readback): a begin below its pair's threshold is held back, and so is that pair's next end. The
 * threshold is the lower one of the bodies that report (either one's lets it through), 0 if
 * neither reports any more. Pairs are keyed by the events' lifetime IDs, in their order.
 */
export class ImpactFilter {
  private readonly quiet = new Set<string>();

  static threshold(a: ImpactReporter, b: ImpactReporter): number {
    if (a.reportContacts && b.reportContacts) return Math.min(a.minContactImpulse, b.minContactImpulse);
    return a.reportContacts ? a.minContactImpulse : b.reportContacts ? b.minContactImpulse : 0;
  }

  /** An end whose begin was held back: held back too (and the pair forgotten). */
  holdsEnd(a: number, b: number): boolean {
    return this.quiet.delete(`${a} ${b}`);
  }

  /** A begin below the threshold: held back, and its pair remembered for its end. */
  holdsBegin(a: number, b: number, impulse: number, threshold: number): boolean {
    if (!(impulse < threshold)) return false;
    this.quiet.add(`${a} ${b}`);
    return true;
  }

  /** Pairs held back, awaiting their end. */
  get held(): number {
    return this.quiet.size;
  }

  clear(): void {
    this.quiet.clear();
  }
}

export class ContactWatch {
  private readonly device: GPUDevice;
  private readonly pipelines: Record<'touching' | 'ended', GPUComputePipeline>;
  private readonly patches = new Map<GPUBindGroupLayout, { touching: GPUComputePipeline; publish: GPUComputePipeline }>();
  /**
   * CCD's passes (OPEN_WGSL: touching, and pendingCarry since STE-3732), their layout (the eighth storage binding, the
   * pending sets), the pending sets and their bind groups, made the first time a step passes `open` (or a restore
   * brings pending sets).
   */
  private ccd: { touching: GPUComputePipeline; carry: GPUComputePipeline; layout: GPUBindGroupLayout; pending: GPUBuffer; groups: BindGroupCache } | null = null;
  private forces: { bin: GPUComputePipeline; loads: GPUComputePipeline; layout: GPUBindGroupLayout; targets: GPUBuffer; links: GPUBuffer; groups: BindGroupCache } | null = null;
  private readonly layout: GPUBindGroupLayout;
  /** Per slot: lifetime ID in bits 0..30, reporting in bit 31. */
  private readonly watch: GPUBuffer;
  private readonly table: GPUBuffer;
  private readonly events: GPUBuffer;
  private readonly params: GPUBuffer;
  private readonly openCode: string;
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
  constructor(device: GPUDevice, bodies: GPUBuffer, maxBodies: number, pairs: number, capacity: number, sleep: ContactSleep | null = null, fraction?: number) {
    this.openCode = fraction === undefined ? OPEN_WGSL : openWGSL(WGSL, fraction);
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
    this.params = device.createBuffer({ label: 'contact params', size: fraction === undefined ? 32 : 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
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

  get hasForceTargets(): boolean { return !!this.forces; }

  /** The only persistent inputs are body options. The links are scratch, sized to the solver, not the touch sets. */
  prepareForces(pairs: number): void {
    const d = this.device;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const links = () => d.createBuffer({ label: 'contact force links', size: 8 * pairs, usage });
    if (this.forces) {
      if (this.forces.links.size < 8 * pairs) {
        this.forces.groups.clear();
        this.forces.links.destroy();
        this.forces.links = links();
      }
      return;
    }
    const module = d.createShaderModule({ label: 'contact force', code: FORCE_WGSL });
    const types: GPUBufferBindingType[] = ['read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'uniform', 'storage'];
    const layout = d.createBindGroupLayout({ label: 'contact force', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    const make = (entryPoint: string) => d.createComputePipeline({ label: `contact force ${entryPoint}`, layout: pipelineLayout, compute: { module, entryPoint } });
    const targets = d.createBuffer({ label: 'contact force targets', size: 2 * this.watch.size, usage });
    this.forces = { bin: make('bin'), loads: make('loads'), layout, targets, links: links(), groups: new BindGroupCache(d, 2) };
  }

  /** Keep both watches in sync. Upload all slots on first use, then only the runs that changed.
   * Sensors still report touches but a zero force ID excludes them even opposite a reporting body. */
  setTargets(slots: readonly ({ id: number; reportContacts?: boolean; sensor?: boolean; contactForceThreshold?: number | null } | null)[],
    changed?: readonly number[]): void {
    const count = changed?.length ?? slots.length;
    const ids = new Uint32Array(count);
    const targets = new Uint32Array(count * 2);
    const values = new Float32Array(targets.buffer);
    for (let i = 0, start = 0; i < count; i++) {
      const index = changed ? changed[i] : i;
      const body = slots[index];
      ids[i] = (body?.id ?? 0) | (body?.reportContacts ? 0x80000000 : 0);
      targets[2 * i] = body && !body.sensor ? body.id : 0;
      values[2 * i + 1] = body?.contactForceThreshold ?? -1;
      if (i + 1 < count && (!changed || changed[i + 1] === index + 1)) continue;
      const first = changed ? changed[start] : start;
      const n = i - start + 1;
      this.device.queue.writeBuffer(this.watch, first * 4, ids, start, n);
      this.device.queue.writeBuffer(this.forces!.targets, first * 8, targets, start * 2, n * 2);
      start = i + 1;
    }
  }

  private forceGroup(storage: ContactStorage): GPUBindGroup {
    const f = this.forces!;
    const buffers = [this.bodies, storage.manifolds, storage.contacts, storage.counters, f.targets, this.table, this.events, this.params, f.links];
    return f.groups.get(f.layout, () => f.layout, buffers);
  }

  /** Only the geometry narrowphase needs a winner per pair. Reuse the matching touch layout. */
  private patchPasses(bindings: GPUBindGroupLayout) {
    let passes = this.patches.get(bindings);
    if (!passes) {
      const d = this.device;
      const module = d.createShaderModule({ label: 'contact event patches', code: patchWGSL(bindings === this.layout ? WGSL : this.openCode) });
      const layout = d.createPipelineLayout({ bindGroupLayouts: [bindings] });
      const make = (entryPoint: string) => d.createComputePipeline({ label: `contact patches ${entryPoint}`, layout, compute: { module, entryPoint } });
      passes = { touching: make('touching'), publish: make('publishPatches') };
      this.patches.set(bindings, passes);
    }
    return passes;
  }

  /** CCD's passes and pending sets (see `ccd`), made now if they were not. */
  private ccdPasses(): NonNullable<ContactWatch['ccd']> {
    if (this.ccd) return this.ccd;
    const d = this.device;
    const module = d.createShaderModule({ label: 'contact events (ccd)', code: this.openCode });
    const types: GPUBufferBindingType[] = ['read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'uniform', 'storage'];
    const layout = d.createBindGroupLayout({ label: 'contact events (ccd)', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    const make = (entryPoint: string) => d.createComputePipeline({ label: `contact events ${entryPoint} (ccd)`, layout: pipelineLayout, compute: { module, entryPoint } });
    const pending = d.createBuffer({ label: 'contact pending', size: this.pendingBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.ccd = { touching: make('touching'), carry: make('pendingCarry'), layout, pending, groups: new BindGroupCache(d, 2) };
    return this.ccd;
  }

  /** @internal The pending sets' size (bytes): two sets of PENDING_WORDS words a slot. */
  get pendingBytes(): number { return 2 * this.setSlots * PENDING_WORDS * 4; }

  /** CCD's bind group for a step that left `storage`. */
  private ccdGroup(storage: { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }): GPUBindGroup {
    const ccd = this.ccdPasses();
    const buffers = [this.bodies, storage.manifolds, storage.contacts, storage.counters, this.watch, this.table, this.events, this.params, ccd.pending];
    return ccd.groups.get(ccd.layout, () => ccd.layout, buffers);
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
  prewarm(storages: readonly ContactStorage[], contactForces = false): void {
    if (storages.length > 2) throw new Error('ContactWatch.prewarm: at most two storages (the solver ping-pongs two)');
    for (const storage of storages) {
      this.group(storage);
      if (this.held) this.heldGroup(storage);
      if (contactForces) {
        this.prepareForces(storage.manifolds.size / (4 * MANIFOLD_WORDS));
        this.forceGroup(storage);
      }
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
   * When capped, supply the live margin and alpha so the shader can apply this test per pair.
   * Without it every contact touches, as before.
   */
  run(storage: ContactStorage | null, pairs: number, step: number, dt: number, open?: number | { contactMargin: number; alpha: number }, forceStorage?: ContactStorage, multiPatch = false): void {
    const d = this.device;
    const group = storage && this.group(storage);
    const held = storage && this.held ? this.heldGroup(storage) : null;
    const ccd = storage && open !== undefined ? { group: this.ccdGroup(storage), ...this.ccdPasses() } : null;
    if (storage) this.flip = 1 - this.flip;
    const [old, now] = this.flip ? [0, this.setSlots] : [this.setSlots, 0];
    const params = new Uint32Array(typeof open === 'object' ? 9 : 8);
    params.set([old, now, this.setSlots - 1, this.capacity, pairs, step]);
    const values = new Float32Array(params.buffer);
    values[6] = dt;
    if (typeof open === 'object') {
      values[7] = open.contactMargin;
      values[8] = open.alpha;
    } else if (open !== undefined) values[7] = open;
    d.queue.writeBuffer(this.params, 0, params);
    const encoder = d.createCommandEncoder({ label: 'contact events' });
    if (group) this.encodeTouches(encoder, group, held, ccd, pairs, now, multiPatch);
    if (forceStorage) {
      this.prepareForces(pairs);
      const f = this.forces!;
      encoder.clearBuffer(f.links, 0, 4 * pairs);
      const pass = encoder.beginComputePass({ label: 'contact force' });
      pass.setBindGroup(0, this.forceGroup(forceStorage));
      pass.setPipeline(f.bin);
      pass.dispatchWorkgroups(Math.ceil(pairs / 64));
      pass.setPipeline(f.loads);
      pass.dispatchWorkgroups(Math.ceil(pairs / 64));
      pass.end();
    }
    d.queue.submit([encoder.finish()]);
  }

  private encodeTouches(encoder: GPUCommandEncoder, group: GPUBindGroup, held: GPUBindGroup | null,
    ccd: (NonNullable<ContactWatch['ccd']> & { group: GPUBindGroup }) | null, pairs: number, now: number, multiPatch: boolean): void {
    const patches = multiPatch ? this.patchPasses(ccd?.layout ?? this.layout) : null;
    encoder.clearBuffer(this.table, (HEAD_WORDS + 2 * now) * 4, 2 * this.setSlots * 4);
    if (ccd) encoder.clearBuffer(ccd.pending, now * PENDING_WORDS * 4, this.setSlots * PENDING_WORDS * 4);
    const pass = encoder.beginComputePass({ label: 'contact events' });
    pass.setBindGroup(0, ccd?.group ?? group);
    pass.setPipeline(patches?.touching ?? ccd?.touching ?? this.pipelines.touching);
    pass.dispatchWorkgroups(Math.max(1, Math.ceil(pairs / 64)));
    if (patches) {
      pass.setPipeline(patches.publish);
      pass.dispatchWorkgroups(Math.ceil(this.setSlots / 64));
    }
    if (ccd) {
      pass.setPipeline(ccd.carry);
      pass.dispatchWorkgroups(Math.ceil(this.setSlots / 64));
    }
    if (held) {
      pass.setPipeline(this.held!.pipelines.holdNote);
      pass.setBindGroup(0, held);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(pairs / 64)));
      pass.setPipeline(this.held!.pipelines.holdCarry);
      pass.dispatchWorkgroups(Math.ceil(this.setSlots / 64));
      pass.setBindGroup(0, group);
    }
    if (ccd && !held) pass.setBindGroup(0, group);
    pass.setPipeline(this.pipelines.ended);
    pass.dispatchWorkgroups(Math.ceil(this.setSlots / 64));
    pass.end();
  }

  /**
   * The events since the last read (and how many didn't fit), clearing them, in one order whatever order the steps
   * stored them in (since STE-3772, 2026-12-06): step, raw kind, bodies, then the rest. World applies delivery order. `full`: a step since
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
    // In one order (STE-3772, 2026-12-06): step, type, bodies, then the rest of the record, as World.save's section.
    // The steps append with an atomic counter, so the buffer's order within a step is thread timing's.
    for (const e of ContactWatch.recordOrder(u.subarray(4), n)) {
      const o = 4 + e * EVENT_VEC4S * 4;
      events.push({
        kind: u[o] as RawContactEvent['kind'],
        ...(u[o] === FORCE ? { force: f[o + 11] } : {}),
        a: u[o + 1],
        b: u[o + 2],
        step: u[o + 3],
        point: [f[o + 4], f[o + 5], f[o + 6]],
        impulse: f[o + 7],
        normal: [f[o + 8], f[o + 9], f[o + 10]],
      });
    }
    return { events, dropped: u[0] - n, full: u[1] !== 0 };
  }

  /**
   * @internal World.save and World.restore: the buffers a step carries forward (the watch, both sets, unread events,
   * held slots). CCD's pending sets are saved when made (World.save), and restored apart (restorePending).
   */
  snapshotBuffers(pending = true): { name: string; buffer: GPUBuffer }[] {
    const list = [{ name: 'contactWatch', buffer: this.watch }, { name: 'contactSets', buffer: this.table }, { name: 'contactEvents', buffer: this.events }];
    if (this.held) list.push({ name: 'contactHeld', buffer: this.held.slots });
    if (pending && this.ccd) list.push({ name: 'contactPending', buffer: this.ccd.pending });
    return list;
  }

  /**
   * @internal World.restore: CCD's pending sets as saved (`bytes`, pendingBytes long; made here if they were not), or,
   * from a snapshot without them (one saved by a World that never stepped with CCD, or before STE-3732), empty.
   */
  restorePending(bytes: Uint8Array | null): void {
    if (bytes) this.device.queue.writeBuffer(this.ccdPasses().pending, 0, bytes.slice());
    else if (this.ccd) {
      const encoder = this.device.createCommandEncoder({ label: 'contact pending cleared' });
      encoder.clearBuffer(this.ccd.pending);
      this.device.queue.submit([encoder.finish()]);
    }
  }

  /**
   * The first `n` event records of `u` (EVENT_VEC4S vec4s each, as words) in one order: step, raw kind
   * (force, begin, end), bodies (a, then b), then the rest of the record's words. `read` and `canonicalEvents` (STE-3772).
   */
  private static recordOrder(u: Uint32Array, n: number): number[] {
    const words = EVENT_VEC4S * 4;
    return Array.from({ length: n }, (_, e) => e).sort((x, y) => {
      for (const w of [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]) {
        const d = u[x * words + w] - u[y * words + w];
        if (d) return d;
      }
      return 0;
    });
  }

  /**
   * @internal World.save (STE-3772, 2026-12-06): the events section in one form. The steps append events with an
   * atomic counter, so two events of one step land in either order by thread timing, and records already read stay
   * in the buffer until overwritten: two runs of one simulation held the same events in sections that differed. The
   * unread records (the count is the sets section's first word) are put in order (step, type, bodies, then the rest
   * of the record) and the records past them, which nothing reads, are zeroed. `sets`, `events`: the contactSets and
   * contactEvents sections as read. Returns a copy.
   */
  static canonicalEvents(sets: Uint8Array, events: Uint8Array): Uint8Array {
    const words = EVENT_VEC4S * 4;
    const capacity = Math.floor(events.byteLength / (4 * words));
    const n = Math.min(new Uint32Array(sets.slice(0, 4).buffer)[0], capacity);
    const u = new Uint32Array(events.slice(0, n * words * 4).buffer);
    const order = ContactWatch.recordOrder(u, n);
    const out = new Uint32Array(capacity * words);
    order.forEach((e, k) => out.set(u.subarray(e * words, (e + 1) * words), k * words));
    const bytes = new Uint8Array(events.byteLength);
    bytes.set(new Uint8Array(out.buffer));
    return bytes;
  }

  /**
   * @internal World.save (STE-3772, 2026-12-06): the pair sets, and the held slots and CCD's pending sets beside them,
   * in one form. The sets are hash tables filled by compare-and-exchange (`insert`, `pendingSlot`), every step anew:
   * two pairs with one home slot land in either order by thread timing, so two runs of one simulation saved sections
   * that differed (9 of 9 runs of a scene made to collide, tests-gpu/contact-set-collisions.gpu.test.ts), though they
   * held the same pairs and gave the same events. Each set is built again from its entries in order (the pair's key,
   * then the words kept beside it), by the passes' own probing, so every pair is found as before; words beside an
   * empty slot, which nothing reads, are zeroed. `sets`, `held`, `pending`: the contactSets, contactHeld and
   * contactPending sections as read (null: none). Returns copies.
   */
  static canonicalSets(sets: Uint8Array, held: Uint8Array | null, pending: Uint8Array | null): { sets: Uint8Array; held: Uint8Array | null; pending: Uint8Array | null } {
    const hash32 = (x0: number): number => {
      let x = x0 >>> 0;
      x = Math.imul(x ^ (x >>> 16), 0x7feb352d) >>> 0;
      x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
      return (x ^ (x >>> 16)) >>> 0;
    };
    const table = new Uint32Array(sets.slice().buffer);
    const setSlots = (table.length - HEAD_WORDS) / 4;
    const mask = setSlots - 1;
    // One set of `words` words a slot (the first two the key: a + 1, b) at `at`, with `extra` words a slot beside it
    const rebuild = (u: Uint32Array, at: number, words: number, beside: Uint32Array | null, besideAt: number, extra: number) => {
      const entries: number[][] = [];
      for (let h = 0; h < setSlots; h++) {
        if (u[at + h * words] === 0) continue;
        entries.push([...u.subarray(at + h * words, at + (h + 1) * words), ...(beside ? beside.subarray(besideAt + h * extra, besideAt + (h + 1) * extra) : [])]);
      }
      entries.sort((x, y) => {
        for (let w = 0; w < x.length; w++) if (x[w] !== y[w]) return x[w] - y[w];
        return 0;
      });
      u.fill(0, at, at + setSlots * words);
      beside?.fill(0, besideAt, besideAt + setSlots * extra);
      for (const e of entries) {
        let h = hash32((Math.imul(e[0] - 1, 0x9e3779b1) ^ hash32(e[1])) >>> 0) & mask;
        while (u[at + h * words] !== 0) h = (h + 1) & mask;
        u.set(e.slice(0, words), at + h * words);
        beside?.set(e.slice(words), besideAt + h * extra);
      }
    };
    const slots = held ? new Uint32Array(held.slice().buffer) : null;
    const pend = pending ? new Uint32Array(pending.slice().buffer) : null;
    for (const base of [0, setSlots]) {
      rebuild(table, HEAD_WORDS + 2 * base, 2, slots, 2 * base, 2);
      if (pend) rebuild(pend, PENDING_WORDS * base, PENDING_WORDS, null, 0, 0);
    }
    return { sets: new Uint8Array(table.buffer), held: slots && new Uint8Array(slots.buffer), pending: pend && new Uint8Array(pend.buffer) };
  }

  /** @internal Which set is this step's (World.save, World.restore). */
  get parity(): number { return this.flip; }
  set parity(flip: number) { this.flip = flip; }

  destroy(): void {
    this.groups.clear();
    for (const b of [this.watch, this.table, this.events, this.params]) b.destroy();
    this.held?.slots.destroy();
    this.ccd?.groups.clear();
    this.ccd?.pending.destroy();
    this.patches.clear();
    this.forces?.groups.clear();
    this.forces?.targets.destroy();
    this.forces?.links.destroy();
  }
}
