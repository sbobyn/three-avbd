// Island sleeping on the 3D GPU solver (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4 and §7 S3,
// STE-3332), opt-in (GpuSolverOptions.sleep). The CPU reference (../ref/sleep.ts, defaultSleep())
// is the behavioural oracle; this file is the GPU's own passes, modules, layouts and buffers, so a
// solver made without `sleep` makes, compiles, binds and encodes exactly what it did before.
//
// How a body sleeps without any built-in module knowing (S3 progress note in the design, §7):
// a sleeping body's record holds mass 0, so every built-in kernel treats it as a fixed body. Its
// mass is kept here and put back when it wakes. With velocities zeroed when it falls asleep, the
// built-in passes then do exactly what §4.4 asks: it does not search for pairs (fixed bodies do
// not), pairs of two sleeping bodies or of a sleeping and a fixed body are never generated, it is
// in no adjacency list and no colour, it is not integrated or solved, and its pose does not move
// (warmStartBodies moves a fixed body only by a nonzero velocity). Its awake neighbours still find
// it and push against it as against a fixed body, which is the design's one-step wake latency.
// Joints whose endpoints are all sleeping or fixed are parked by flagging their type (PARKED), so
// warmStartJoints and the dual skip them and their λ and penalties stay untouched. Contact
// manifolds between sleeping (or sleeping and fixed) bodies are parked with their contacts in a
// store of their own when their island falls asleep (warm wake, S2b) and put back into the
// previous step's manifold list when it wakes, before collision, so the narrowphase warm-starts
// them as if from last step; the store costs nothing per step while nothing wakes.
//
// Passes, all in the step's compute pass:
//   own pass, first    sleepBegin (1 thread), wakeRequests, probeMovers: only on a step with host
//                      requests, before the step clears the broadphase grid, so what a body the
//                      host moved, added or removed reaches in last step's grid wakes this step
//   before collision   sleepBegin (1 thread; when there was no request pass), wakeApply (sleeping bodies of flagged islands wake), wakeArgs
//                      (1 thread), unparkContacts and unparkJoints (indirect: zero workgroups
//                      on a step where nothing woke), sleepFlip (1 thread)
//   after the solve    sleepInit, sleepEdges (indirect over the step's constraints: union-find
//                      hooks between awake bodies, held, deep and wake flags), probeMovers (moving
//                      fixed bodies against sleeping ones through the broadphase grid),
//                      sleepFlatten, sleepTally (smoothed velocities, still time, island counts),
//                      sleepDecide (islands fall asleep), parkArgs (1 thread), parkContacts and
//                      parkJoints (indirect: zero workgroups on a step where nothing fell asleep)
//
// Layouts (storage buffers per stage; the solve and topology layouts are not touched):
//   sleep start  params | bodies, sleep, joint info, previous manifolds, previous contacts,
//                counters, parked store                                         (7 storage)
//   sleep end    params | bodies, sleep, joint info, joints, manifolds, contacts, counters,
//                parked store                                                   (8 storage)
//   sleep probe  params | bodies, sleep, grid, statics                          (4 storage)
//   sleep args   params | sleep, counters, sleep args                           (3 storage)
// The sleep-args buffer (indirect arguments) is bound only by the args module, never by a kernel
// dispatched from it.

import { IA_CONSTRAINTS, WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { BODY_LIFECYCLE_WGSL, C_STEP_HELD, CONTACT_WORDS, MANIFOLD_WORDS, PRELUDE_3D, SHAPE_PARTICLE } from './layout.ts';
import { STANDARD_SENSOR_BIT } from './sensor-preparation.ts';
import type { SolverStorage3D } from './solver-storage.ts';

/** Joint info type flag of a parked joint (all endpoints sleeping or fixed): its type | PARKED. */
export const JOINT_PARKED = 0x100;

// Body state bits (per slot, GPU-owned)
export const S_SLEEPING = 1;
export const S_EMA = 2;
export const S_WOKE = 4;
export const S_FELL = 8;
export const S_HELD = 16;
export const S_DEEP = 32;
export const S_NOSLEEP = 64;
export const S_COLD = 128;

// Request bits (per slot, host-written, consumed by the next step)
export const R_WAKE = 1;
/** The host rewrote the body's mass word: a waking body keeps it instead of the mass it slept with. */
export const R_KEEP_MASS = 2;
/** Its parked contacts are stale (a pose or size write): dropped when its island wakes. */
export const R_COLD = 4;
/** Test it against sleeping bodies this step as a moving fixed body (moved, new or removed). */
export const R_PROBE = 8;
export const R_ALLOW = 16;
export const R_FORBID = 32;
/** A new record in the slot: forget the sleep state (waking the island it slept in). */
export const R_RESET = 64;

// Header words of the sleep buffer
export const H_AWAKE = 0;
export const H_SLEEPING = 1;
export const H_WOKE = 2;
export const H_FELL = 3;
export const H_PARK_M = 4; // two words, one per store half
export const H_PARK_C = 6; // two words
export const H_STORE = 8;
export const H_PARK_OVERFLOW = 9;
export const H_RESTORED = 10;
export const H_DROPPED = 11;
export const H_MOVERS = 12;
export const H_WAKE_ALL = 13;
export const H_RETRIES = 14;
export const H_RESTORE_OVERFLOW = 15;
export const H_SKIPPED = 16;
/** With `watch` (STE-3332): bodies a watch step's criterion would have put to sleep (sleepDecide with H_DECIDE 0). */
export const H_NOMINEES = 17;
// Host-written parameters (f32 unless noted)
export const H_LINEAR = 32;
export const H_ANGULAR = 33;
export const H_TIME = 34;
export const H_SMOOTH = 35; // weight 1/smooth; 0: the step's own velocities
export const H_DEPTH = 36; // BIG: no depth test
export const H_QUORUM = 37; // < 0: the all-members rule
export const H_WARM = 38; // u32 0/1
export const H_PM_CAP = 39; // u32: parked manifolds per store half
export const H_PC_CAP = 40; // u32: parked contacts per store half
export const H_SPINNERS = 41; // f32: SleepParams.spinners; 0: none (no member is excused)
// With `watch` (STE-3332), written by the host for each step whose end passes run
export const H_TALLY_DT = 42; // f32: the time the still timers add (the steps since the last end passes, times dt)
export const H_TALLY_W = 43; // f32: the smoothing weight for that many steps, 1 - (1 - 1/smooth)^steps; 0: none
export const H_DECIDE = 44; // u32: 1 islands fall asleep; 0 they are only counted (H_NOMINEES)
export const HEADER_WORDS = 64;

/** Offsets (words) of the per-slot arrays for a body capacity n. */
export const sleepArrays = (n: number) => ({
  state: HEADER_WORDS,
  mass: HEADER_WORDS + n,
  still: HEADER_WORDS + 2 * n,
  frozen: HEADER_WORDS + 3 * n,
  req: HEADER_WORDS + 4 * n,
  parent: HEADER_WORDS + 5 * n,
  members: HEADER_WORDS + 6 * n,
  restless: HEADER_WORDS + 7 * n,
  keep: HEADER_WORDS + 8 * n,
  wake: HEADER_WORDS + 9 * n,
  ema: HEADER_WORDS + 10 * n, // 6 words per slot
  words: HEADER_WORDS + 16 * n,
});

// Indirect argument triples in the sleep-args buffer
export const A_RESTORE_M = 0;
export const A_RESTORE_J = 3;
export const A_PARK_M = 6;
export const A_PARK_J = 9;
const ARG_WORDS = 12;

const BIG = 3.0e38;

const common = (n: number, bodies = true): string => {
  const o = sleepArrays(n);
  return /* wgsl */ `
${PRELUDE_3D}
${bodies ? BODY_LIFECYCLE_WGSL : ''}
const NONE = 0xffffffffu;
const PARKED = ${JOINT_PARKED};
const S_SLEEPING = ${S_SLEEPING}u;
const S_EMA = ${S_EMA}u;
const S_WOKE = ${S_WOKE}u;
const S_FELL = ${S_FELL}u;
const S_HELD = ${S_HELD}u;
const S_DEEP = ${S_DEEP}u;
const S_NOSLEEP = ${S_NOSLEEP}u;
const S_COLD = ${S_COLD}u;
const R_WAKE = ${R_WAKE}u;
const R_KEEP_MASS = ${R_KEEP_MASS}u;
const R_COLD = ${R_COLD}u;
const R_PROBE = ${R_PROBE}u;
const R_ALLOW = ${R_ALLOW}u;
const R_FORBID = ${R_FORBID}u;
const R_RESET = ${R_RESET}u;
const H_AWAKE = ${H_AWAKE}u;
const H_SLEEPING = ${H_SLEEPING}u;
const H_WOKE = ${H_WOKE}u;
const H_FELL = ${H_FELL}u;
const H_PARK_M = ${H_PARK_M}u;
const H_PARK_C = ${H_PARK_C}u;
const H_STORE = ${H_STORE}u;
const H_PARK_OVERFLOW = ${H_PARK_OVERFLOW}u;
const H_RESTORED = ${H_RESTORED}u;
const H_DROPPED = ${H_DROPPED}u;
const H_MOVERS = ${H_MOVERS}u;
const H_WAKE_ALL = ${H_WAKE_ALL}u;
const H_RETRIES = ${H_RETRIES}u;
const H_RESTORE_OVERFLOW = ${H_RESTORE_OVERFLOW}u;
const H_SKIPPED = ${H_SKIPPED}u;
const H_LINEAR = ${H_LINEAR}u;
const H_ANGULAR = ${H_ANGULAR}u;
const H_TIME = ${H_TIME}u;
const H_SMOOTH = ${H_SMOOTH}u;
const H_DEPTH = ${H_DEPTH}u;
const H_QUORUM = ${H_QUORUM}u;
const H_SPINNERS = ${H_SPINNERS}u;
const H_WARM = ${H_WARM}u;
const H_PM_CAP = ${H_PM_CAP}u;
const H_PC_CAP = ${H_PC_CAP}u;
const O_STATE = ${o.state}u;
const O_MASS = ${o.mass}u;
const O_STILL = ${o.still}u;
const O_FROZEN = ${o.frozen}u;
const O_REQ = ${o.req}u;
const O_PARENT = ${o.parent}u;
const O_MEMBERS = ${o.members}u;
const O_RESTLESS = ${o.restless}u;
const O_KEEP = ${o.keep}u;
const O_WAKE = ${o.wake}u;
const O_EMA = ${o.ema}u;
const MANIFOLD_VEC4S = ${MANIFOLD_WORDS / 4}u;
const CONTACT_VEC4S = ${CONTACT_WORDS / 4}u;
const SENSOR_BIT = ${STANDARD_SENSOR_BIT}u;
const SHAPE_PARTICLE = ${SHAPE_PARTICLE}.0;
const C_STEP_HELD = ${C_STEP_HELD}u;
`;
};

/** Accessors of the sleep buffer (bound as `sleep`, every word atomic). */
const SLEEP_ACCESS = /* wgsl */ `
fn ld(w: u32) -> u32 { return atomicLoad(&sleep[w]); }
fn st(w: u32, v: u32) { atomicStore(&sleep[w], v); }
fn ldf(w: u32) -> f32 { return bitcast<f32>(atomicLoad(&sleep[w])); }
fn stf(w: u32, v: f32) { atomicStore(&sleep[w], bitcast<u32>(v)); }
fn stateOf(i: u32) -> u32 { return ld(O_STATE + i); }
fn sleeping(i: u32) -> bool { return (ld(O_STATE + i) & S_SLEEPING) != 0u; }
/** Wake the island frozen under label l at the next wakeApply. */
fn flagWake(l: u32) { if (l != NONE) { st(O_WAKE + l, 1u); } }
/** A dynamic body that is awake (a sleeping body's record holds mass 0). */
fn awakeDynamic(i: u32) -> bool {
  return i < params.bodyCount && bodyEnabled(i) && bodies[i].size.w > 0.0 && !sleeping(i);
}
/** A fixed body that moves (kinematic, target-driven, or asked to probe by the host). */
fn mover(i: u32) -> bool {
  if (i >= params.bodyCount || bodies[i].size.w > 0.0 || sleeping(i)) { return false; }
  if ((ld(O_REQ + i) & R_PROBE) != 0u) { return true; }
  return bodyEnabled(i) && (any(bodies[i].vel.xyz != vec3f(0.0)) || any(bodies[i].angVel.xyz != vec3f(0.0)));
}
`;

/** Before collision: requests, wakes, and parked contacts and joints of woken islands put back. */
// Kernel bodies shared by the entry points below and, with directPrimal and sleep (STE-3332), by the
// direct variants' loops (makeSleepDirectWGSL): each handles one item and returns early to skip it.

/** One parked manifold `m` of store half `cur` (unparkContacts). */
const UNPARK_CONTACT = /* wgsl */ `  let at = half(cur) + MANIFOLD_VEC4S * m;
  let ids = parked[at];
  let geo = parked[at + 1u];
  let a = ids.x;
  let b = ids.y;
  let count = ids.w & 15u;
  let first = contactsOf(cur) + CONTACT_VEC4S * ids.z;
  let sa = stateOf(a);
  let sb = stateOf(b);
  if (((sa | sb) & S_WOKE) == 0u) {
    // Still asleep: compact into the other half
    let other = 1u - cur;
    let pm = atomicAdd(&sleep[H_PARK_M + other], 1u);
    let pc = atomicAdd(&sleep[H_PARK_C + other], count);
    let to = half(other) + MANIFOLD_VEC4S * pm;
    parked[to] = vec4u(a, b, pc, ids.w);
    parked[to + 1u] = geo;
    let cto = contactsOf(other) + CONTACT_VEC4S * pc;
    for (var k = 0u; k < CONTACT_VEC4S * count; k++) { parked[cto + k] = parked[first + k]; }
    return;
  }
  // Parked at the end of the last step: the manifold is still in that step's list, as it was
  if (((sa | sb) & S_FELL) != 0u) {
    atomicAdd(&sleep[H_RESTORED], 1u);
    return;
  }
  if (!bodyEnabled(a) || !bodyEnabled(b) || ((sa | sb) & S_COLD) != 0u) {
    atomicAdd(&sleep[H_DROPPED], 1u);
    return;
  }
  let mi = atomicAdd(&counters[C_MANIFOLDS], 1u);
  if (mi >= params.manifoldCapacity) {
    atomicAdd(&sleep[H_RESTORE_OVERFLOW], 1u);
    return;
  }
  let base = atomicAdd(&counters[C_CONTACTS], count);
  if (base + count > params.contactCapacity) {
    atomicAdd(&sleep[H_RESTORE_OVERFLOW], 1u);
    prevManifolds[MANIFOLD_VEC4S * mi] = vec4u(a, b, base, ids.w & ~15u);
    prevManifolds[MANIFOLD_VEC4S * mi + 1u] = geo;
    return;
  }
  prevManifolds[MANIFOLD_VEC4S * mi] = vec4u(a, b, base, ids.w);
  prevManifolds[MANIFOLD_VEC4S * mi + 1u] = geo;
  for (var k = 0u; k < CONTACT_VEC4S * count; k++) { prevContacts[CONTACT_VEC4S * base + k] = parked[first + k]; }
  atomicAdd(&sleep[H_RESTORED], 1u);
`;

/** One joint `j` (unparkJoints). */
const UNPARK_JOINT = /* wgsl */ `  let row = info[j];
  if ((row.x & PARKED) == 0) { return; }
  let sa = row.y >= 0 && sleeping(u32(row.y));
  let sb = row.z >= 0 && sleeping(u32(row.z));
  if (!sa && !sb) { info[j].x = row.x & ~PARKED; }
`;

/** One constraint `id`, joints then manifolds (sleepEdges). */
const SLEEP_EDGE = /* wgsl */ `  var e: vec2i;
  var deep = false;
  if (id < params.jointCount) {
    let row = info[id];
    if (row.x == T_NONE) { return; }
    if ((row.x & PARKED) != 0) {
      // Parked (every endpoint sleeping or fixed): a fixed endpoint that starts moving wakes it
      let ka = kind(row.y);
      let kb = kind(row.z);
      if (ka == 2u && kb == 3u) { flagWake(ld(O_FROZEN + u32(row.y))); }
      if (kb == 2u && ka == 3u) { flagWake(ld(O_FROZEN + u32(row.z))); }
      return;
    }
    let k = joints[id];
    if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
    if ((row.y >= 0 && !bodyEnabled(u32(row.y))) || !bodyEnabled(u32(row.z))) { return; }
    e = row.yz;
  } else {
    let m = id - params.jointCount;
    if (m >= manifoldCount()) { return; }
    let ids = manifolds[MANIFOLD_VEC4S * m];
    let count = ids.w & 15u;
    if (count == 0u || ids.z >= params.contactCapacity || count > params.contactCapacity - ids.z) { return; }
    if ((contacts[CONTACT_VEC4S * ids.z].w & SENSOR_BIT) != 0u) { return; }
    e = vec2i(ids.xy);
    let depth = ldf(H_DEPTH);
    for (var c = ids.z; c < ids.z + count; c++) {
      if (bitcast<f32>(contacts[CONTACT_VEC4S * c + 1u].w) < -depth) { deep = true; }
    }
  }
  let ka = kind(e.x);
  let kb = kind(e.y);
  if (deep) {
    if (ka == 1u) { atomicOr(&sleep[O_STATE + u32(e.x)], S_DEEP); }
    if (kb == 1u) { atomicOr(&sleep[O_STATE + u32(e.y)], S_DEEP); }
  }
  if (ka == 1u && kb == 1u) {
    unite(u32(e.x), u32(e.y));
  } else if (ka == 1u && kb >= 2u) {
    atomicOr(&sleep[O_STATE + u32(e.x)], S_HELD);
    if (kb == 2u) { flagWake(ld(O_FROZEN + u32(e.y))); }
  } else if (kb == 1u && ka >= 2u) {
    atomicOr(&sleep[O_STATE + u32(e.y)], S_HELD);
    if (ka == 2u) { flagWake(ld(O_FROZEN + u32(e.x))); }
  } else if (ka == 2u && kb == 3u) {
    flagWake(ld(O_FROZEN + u32(e.x)));
  } else if (kb == 2u && ka == 3u) {
    flagWake(ld(O_FROZEN + u32(e.y)));
  }
`;

/** One manifold `m` of this step (parkContacts). */
const PARK_CONTACT = /* wgsl */ `  let ids = manifolds[MANIFOLD_VEC4S * m];
  let count = ids.w & 15u;
  if (count == 0u || ids.z >= params.contactCapacity || count > params.contactCapacity - ids.z) { return; }
  if ((contacts[CONTACT_VEC4S * ids.z].w & SENSOR_BIT) != 0u) { return; }
  let a = ids.x;
  let b = ids.y;
  if (!inert(a) || !inert(b) || !(fell(a) || fell(b))) { return; }
  let cur = ld(H_STORE);
  let pm = atomicAdd(&sleep[H_PARK_M + cur], 1u);
  if (pm >= ld(H_PM_CAP)) {
    atomicSub(&sleep[H_PARK_M + cur], 1u);
    atomicAdd(&sleep[H_PARK_OVERFLOW], 1u);
    return;
  }
  let pc = atomicAdd(&sleep[H_PARK_C + cur], count);
  let to = half(cur) + MANIFOLD_VEC4S * pm;
  if (pc + count > ld(H_PC_CAP)) {
    atomicAdd(&sleep[H_PARK_OVERFLOW], 1u);
    // The pair stays (cold): no contacts to warm-start from
    parked[to] = vec4u(a, b, 0u, ids.w & ~15u);
    parked[to + 1u] = manifolds[MANIFOLD_VEC4S * m + 1u];
    return;
  }
  parked[to] = vec4u(a, b, pc, ids.w);
  parked[to + 1u] = manifolds[MANIFOLD_VEC4S * m + 1u];
  let cto = contactsOf(cur) + CONTACT_VEC4S * pc;
  for (var k = 0u; k < CONTACT_VEC4S * count; k++) { parked[cto + k] = contacts[CONTACT_VEC4S * ids.z + k]; }
`;

/** One joint `j` (parkJoints). */
const PARK_JOINT = /* wgsl */ `  let row = info[j];
  if (row.x == T_NONE || (row.x & PARKED) != 0) { return; }
  let sa = row.y >= 0 && sleeping(u32(row.y));
  let sb = sleeping(u32(row.z));
  if (!sa && !sb) { return; }
  if ((row.y < 0 || inert(u32(row.y))) && inert(u32(row.z))) { info[j].x = row.x | PARKED; }
`;

export const makeSleepStartWGSL = (n: number): string => /* wgsl */ `
${common(n)}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> sleep: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> info: array<vec4i>;
// Last step's manifolds and contacts (this step's "previous"): woken islands' parked records go after them
@group(0) @binding(4) var<storage, read_write> prevManifolds: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> prevContacts: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> parked: array<vec4u>;
${SLEEP_ACCESS}

/** Host requests: wake (an awake body's still time restarts), allow or forbid sleep, cold, reset. */
@compute @workgroup_size(64)
fn wakeRequests(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  let r = ld(O_REQ + i);
  if (r == 0u) { return; }
  var s = stateOf(i);
  if ((r & R_RESET) != 0u) {
    // A rewritten sleeping body wakes cold: its island wakes and its parked contacts are dropped
    if ((s & S_SLEEPING) != 0u) {
      flagWake(ld(O_FROZEN + i));
      s = S_WOKE | S_COLD | (s & S_FELL);
      atomicAdd(&sleep[H_WOKE], 1u);
    } else {
      s = s & S_FELL;
    }
    stf(O_STILL + i, 0.0);
  } else if ((r & (R_WAKE | R_COLD | R_KEEP_MASS)) != 0u) {
    if ((s & S_SLEEPING) != 0u) { flagWake(ld(O_FROZEN + i)); } else { stf(O_STILL + i, 0.0); }
  }
  if ((r & R_COLD) != 0u && (s & S_SLEEPING) != 0u) { s |= S_COLD; }
  if ((r & R_FORBID) != 0u) { s |= S_NOSLEEP; }
  if ((r & R_ALLOW) != 0u) { s &= ~S_NOSLEEP; }
  st(O_STATE + i, s);
}

/** Sleeping members of a flagged island (or of every island) wake: their mass goes back. */
@compute @workgroup_size(64)
fn wakeApply(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  var s = stateOf(i);
  if ((s & S_SLEEPING) != 0u && (ld(O_WAKE + ld(O_FROZEN + i)) != 0u || ld(H_WAKE_ALL) != 0u)) {
    if ((ld(O_REQ + i) & R_KEEP_MASS) == 0u) { bodies[i].size.w = ldf(O_MASS + i); }
    s = (s & ~(S_SLEEPING | S_EMA)) | S_WOKE;
    stf(O_STILL + i, 0.0);
    atomicAdd(&sleep[H_WOKE], 1u);
  }
  st(O_STATE + i, s);
}

fn half(h: u32) -> u32 { return h * (MANIFOLD_VEC4S * ld(H_PM_CAP) + CONTACT_VEC4S * ld(H_PC_CAP)); }
fn contactsOf(h: u32) -> u32 { return half(h) + MANIFOLD_VEC4S * ld(H_PM_CAP); }

/**
 * One parked manifold of the current store half: a woken island's goes back after last step's
 * manifolds (dropped when a body is gone or cold, or storage is full); a sleeping one's moves to
 * the other half, which becomes current (sleepFlip).
 */
@compute @workgroup_size(64)
fn unparkContacts(@builtin(global_invocation_id) gid: vec3u) {
  let cur = ld(H_STORE);
  let m = gid.x;
  if (m >= ld(H_PARK_M + cur)) { return; }
${UNPARK_CONTACT}}

/** A parked joint with no sleeping endpoint left acts again. */
@compute @workgroup_size(64)
fn unparkJoints(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  if (j >= params.jointCount) { return; }
${UNPARK_JOINT}}
`;

/**
 * With overflowGuard 'rewind' (STE-3729), a held step's end passes see last step's records again (the guard copied them
 * back) and the step will be taken again: they take no island edge or wake from it (sleepEdges returns), and a body
 * that fell asleep at the end of last step keeps S_FELL (its manifolds are still in the list the next step reads as
 * last step's, so a wake does not put its parked records back beside them). Empty without 'rewind'.
 */
const REWIND_HELD_EDGES = /* wgsl */ `  if (counters[C_STEP_HELD] != 0u) { return; }
`;

/** The header words a `watch` end module reads (GpuSleepParams.watch), in its text only. */
const WATCH_CONSTANTS = /* wgsl */ `const H_NOMINEES = ${H_NOMINEES}u;
const H_TALLY_DT = ${H_TALLY_DT}u;
const H_TALLY_W = ${H_TALLY_W}u;
const H_DECIDE = ${H_DECIDE}u;
`;

/**
 * After the solve: islands of awake bodies, the sleep criterion, and what falls asleep parks. `strictDepth`
 * (GpuSleepParams.strictDepth, STE-3332): a member deeper than `depth` keeps its island awake under the quorum rule
 * too, instead of counting against the quorum; absent, the text is what it was. `watch` (GpuSleepParams.watch,
 * STE-3332): the still timers add H_TALLY_DT and smooth with H_TALLY_W (the host's, for the steps since the end passes
 * last ran) in place of the step's dt and 1/smooth, and with H_DECIDE 0 an island that meets the criterion is counted in
 * H_NOMINEES instead of falling asleep; absent, the text is what it was.
 */
export const makeSleepEndWGSL = (n: number, rewind = false, strictDepth = false, watch = false): string => /* wgsl */ `
${common(n)}
${watch ? WATCH_CONSTANTS : ''}@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> sleep: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> info: array<vec4i>;
@group(0) @binding(4) var<storage, read> joints: array<Joint>;
@group(0) @binding(5) var<storage, read> manifolds: array<vec4u>;
@group(0) @binding(6) var<storage, read> contacts: array<vec4u>;
@group(0) @binding(7) var<storage, read> counters: array<u32>;
@group(0) @binding(8) var<storage, read_write> parked: array<vec4u>;
${SLEEP_ACCESS}

fn half(h: u32) -> u32 { return h * (MANIFOLD_VEC4S * ld(H_PM_CAP) + CONTACT_VEC4S * ld(H_PC_CAP)); }
fn contactsOf(h: u32) -> u32 { return half(h) + MANIFOLD_VEC4S * ld(H_PM_CAP); }
fn manifoldCount() -> u32 { return min(counters[C_MANIFOLDS], params.manifoldCapacity); }

// Union-find over awake bodies (as ./islands.ts: hooks under the smaller root, monotone compression)
fn findRoot(x: u32) -> u32 {
  var c = x;
  loop {
    let p = ld(O_PARENT + c);
    if (p == c) { return c; }
    let gp = ld(O_PARENT + p);
    if (gp == p) { return p; }
    atomicMin(&sleep[O_PARENT + c], gp);
    c = gp;
  }
}

fn unite(a: u32, b: u32) {
  var x = findRoot(a);
  var y = findRoot(b);
  loop {
    if (x == y) { return; }
    let hi = max(x, y);
    let lo = min(x, y);
    if (atomicCompareExchangeWeak(&sleep[O_PARENT + hi], hi, lo).exchanged) { return; }
    atomicAdd(&sleep[H_RETRIES], 1u);
    x = findRoot(hi);
    y = findRoot(lo);
  }
}

/** Per slot: its own parent if awake and dynamic; island counts, flags and per-step bits cleared. */
@compute @workgroup_size(64)
fn sleepInit(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) {
    st(H_AWAKE, 0u);
    st(H_SLEEPING, 0u);
    st(H_FELL, 0u);
    st(H_MOVERS, 0u);
    st(H_RETRIES, 0u);
    st(H_WAKE_ALL, 0u);
${watch ? '    st(H_NOMINEES, 0u);\n' : ''}  }
  if (i >= params.bodyCount) { return; }
  st(O_PARENT + i, select(NONE, i, awakeDynamic(i)));
  st(O_MEMBERS + i, 0u);
  st(O_RESTLESS + i, 0u);
  st(O_KEEP + i, 0u);
  st(O_WAKE + i, 0u);
  st(O_STATE + i, stateOf(i) & ~(S_HELD | S_DEEP | S_WOKE | S_COLD | ${rewind ? 'select(S_FELL, 0u, counters[C_STEP_HELD] != 0u)' : 'S_FELL'}));
}

/** 0: inert (fixed and resting, disabled, the world), 1: awake dynamic, 2: sleeping, 3: a moving fixed body. */
fn kind(x: i32) -> u32 {
  if (x < 0) { return 0u; }
  let i = u32(x);
  if (i >= params.bodyCount) { return 0u; }
  if (sleeping(i)) { return 2u; }
  if (awakeDynamic(i)) { return 1u; }
  if (mover(i)) { return 3u; }
  return 0u;
}

/**
 * One constraint of the step (joints, then manifolds; the dual's arguments): an island edge
 * between two awake bodies hooks them; one between an awake body and a sleeping or moving one
 * holds the awake body's island this step and wakes the sleeping one's at the next step's start;
 * a moving fixed body wakes a sleeping one it is jointed to. A contact deeper than the margin by
 * more than depth marks its awake bodies not still. Sensor manifolds join nothing.
 */
@compute @workgroup_size(64)
fn sleepEdges(@builtin(global_invocation_id) gid: vec3u) {
${rewind ? REWIND_HELD_EDGES : ''}  let id = gid.x;
${SLEEP_EDGE}}

@compute @workgroup_size(64)
fn sleepFlatten(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || ld(O_PARENT + i) == NONE) { return; }
  atomicMin(&sleep[O_PARENT + i], findRoot(i));
}

/**
 * Per awake dynamic body: its smoothed velocities and still time (no change in a step whose
 * collision overflowed: its contacts are incomplete), and its island's member, restless and keep
 * counts. Requests are consumed here.
 */
@compute @workgroup_size(64)
fn sleepTally(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  st(O_REQ + i, 0u);
  if (sleeping(i)) {
    atomicAdd(&sleep[H_SLEEPING], 1u);
    return;
  }
  if (!awakeDynamic(i)) { return; }
  atomicAdd(&sleep[H_AWAKE], 1u);
  let root = ld(O_PARENT + i);
  atomicAdd(&sleep[O_MEMBERS + root], 1u);
  if (counters[C_OVERFLOW] != 0u || counters[C_STEP_HELD] != 0u) {
    st(O_KEEP + root, 1u);
    if (i == root) { atomicAdd(&sleep[H_SKIPPED], 1u); }
    return;
  }
  var s = stateOf(i);
  let v = bodies[i].vel.xyz;
  let w = bodies[i].angVel.xyz;
  let lin = ldf(H_LINEAR);
  let ang = ldf(H_ANGULAR);
  let weight = ldf(${watch ? 'H_TALLY_W' : 'H_SMOOTH'});
  var ev = v;
  var ew = w;
  if (weight > 0.0) {
    let e = O_EMA + 6u * i;
    if ((s & S_EMA) != 0u) {
      ev = vec3f(ldf(e), ldf(e + 1u), ldf(e + 2u));
      ew = vec3f(ldf(e + 3u), ldf(e + 4u), ldf(e + 5u));
      ev += (v - ev) * weight;
      ew += (w - ew) * weight;
    }
    stf(e, ev.x); stf(e + 1u, ev.y); stf(e + 2u, ev.z);
    stf(e + 3u, ew.x); stf(e + 4u, ew.y); stf(e + 5u, ew.z);
    s |= S_EMA;
    st(O_STATE + i, s);
  }
  let slow = dot(ev, ev) <= lin * lin && dot(ew, ew) <= ang * ang;
  // Spinners (opt-in, with a quorum): under the linear limit, over the angular one by at most the cap
  let spin = ldf(H_SPINNERS);
  let spinning = !slow && dot(ev, ev) <= lin * lin && dot(ew, ew) <= spin * spin;
  let allow = (s & S_NOSLEEP) == 0u && bodies[i].angVel.w != SHAPE_PARTICLE;
  let still = allow && slow && (s & S_DEEP) == 0u;
  var t = 0.0;
  if (still) { t = ldf(O_STILL + i) + ${watch ? 'ldf(H_TALLY_DT)' : 'params.dt'}; }
  stf(O_STILL + i, t);
  let time = ldf(H_TIME);
  if (ldf(H_QUORUM) < 0.0) {
    if ((s & S_HELD) != 0u || t < time) { st(O_KEEP + root, 1u); }
  } else if ((s & S_HELD) != 0u || !allow || (!slow && !spinning)${strictDepth ? ' || (s & S_DEEP) != 0u' : ''}) {
    st(O_KEEP + root, 1u);
  } else if (t < time) {
    atomicAdd(&sleep[O_RESTLESS + root], 1u);
  }
}

/** Islands with no keep and few enough restless members fall asleep, whole. */
@compute @workgroup_size(64)
fn sleepDecide(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (!awakeDynamic(i)) { return; }
  let root = ld(O_PARENT + i);
  if (ld(O_KEEP + root) != 0u) { return; }
  let quorum = ldf(H_QUORUM);
  if (quorum >= 0.0 && f32(ld(O_RESTLESS + root)) > floor(quorum * f32(ld(O_MEMBERS + root)))) { return; }
${watch ? '  if (ld(H_DECIDE) == 0u) {\n    atomicAdd(&sleep[H_NOMINEES], 1u);\n    return;\n  }\n' : ''}  stf(O_MASS + i, bodies[i].size.w);
  bodies[i].size.w = 0.0;
  bodies[i].vel = vec4f(0.0);
  bodies[i].angVel = vec4f(0.0, 0.0, 0.0, bodies[i].angVel.w);
  bodies[i].initialPos = vec4f(bodies[i].pos.xyz, bodies[i].initialPos.w);
  bodies[i].initialRot = bodies[i].rot;
  st(O_FROZEN + i, root);
  st(O_STATE + i, (stateOf(i) & ~S_EMA) | S_SLEEPING | S_FELL);
  atomicAdd(&sleep[H_FELL], 1u);
  atomicAdd(&sleep[H_SLEEPING], 1u);
}

fn inert(i: u32) -> bool { return bodies[i].size.w <= 0.0 || !bodyEnabled(i); }
fn fell(i: u32) -> bool { return (stateOf(i) & S_FELL) != 0u; }

/** Warm wake: a manifold whose bodies are now all sleeping or fixed, one just asleep, is parked whole. */
@compute @workgroup_size(64)
fn parkContacts(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.x;
  if (m >= manifoldCount()) { return; }
${PARK_CONTACT}}

/** A joint whose endpoints are all sleeping or fixed (one sleeping) is parked: its rows stop. */
@compute @workgroup_size(64)
fn parkJoints(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  if (j >= params.jointCount) { return; }
${PARK_JOINT}}
`;

/**
 * @internal Direct variants of the sleep stage's indirect passes (STE-3332, docs/SLEEPING_AND_DISPATCH_DESIGN.md
 * §7: solvers with directPrimal and sleep), appended to the start (`start`) or end module text in a module of
 * its own, so no other module's text changes. Each covers every item its indirect pass would, whatever
 * number of workgroups the host launches: thread t takes items t, t + T, ... (T the threads launched),
 * and the passes gated by their arguments (wakeArgs, parkArgs) read the same gate themselves. A count
 * from a stale readback costs time, never an item. Which thread takes an item changes only the order
 * of the passes' atomic appends, as the indirect passes' own scheduling does.
 */
export const makeSleepDirectWGSL = (start: boolean, rewind = false): string => start ? /* wgsl */ `
fn unparkContact(cur: u32, m: u32) {
${UNPARK_CONTACT}}

fn unparkJoint(j: u32) {
${UNPARK_JOINT}}

@compute @workgroup_size(64)
fn unparkContactsDirect(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  if (ld(H_WOKE) == 0u) { return; }
  let cur = ld(H_STORE);
  let total = ld(H_PARK_M + cur);
  for (var m = gid.x; m < total; m += launched.x * 64u) { unparkContact(cur, m); }
}

@compute @workgroup_size(64)
fn unparkJointsDirect(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  if (ld(H_WOKE) == 0u) { return; }
  for (var j = gid.x; j < params.jointCount; j += launched.x * 64u) { unparkJoint(j); }
}
` : /* wgsl */ `
fn sleepEdge(id: u32) {
${SLEEP_EDGE}}

fn parkContact(m: u32) {
${PARK_CONTACT}}

fn parkJoint(j: u32) {
${PARK_JOINT}}

@compute @workgroup_size(64)
fn sleepEdgesDirect(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
${rewind ? REWIND_HELD_EDGES : ''}  let total = params.jointCount + manifoldCount();
  for (var id = gid.x; id < total; id += launched.x * 64u) { sleepEdge(id); }
}

@compute @workgroup_size(64)
fn parkContactsDirect(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  if (ld(H_FELL) == 0u || ld(H_WARM) == 0u) { return; }
  let total = manifoldCount();
  for (var m = gid.x; m < total; m += launched.x * 64u) { parkContact(m); }
}

@compute @workgroup_size(64)
fn parkJointsDirect(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  if (ld(H_FELL) == 0u) { return; }
  for (var j = gid.x; j < params.jointCount; j += launched.x * 64u) { parkJoint(j); }
}
`;

/** After the island init: moving fixed bodies against sleeping ones, through the broadphase grid. */
export const makeSleepProbeWGSL = (n: number): string => /* wgsl */ `
${common(n)}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> sleep: array<atomic<u32>>;
// The broadphase grid of this step (wgsl-collision.ts): bucketStart | cursor | sorted | cell
@group(0) @binding(3) var<storage, read> grid: array<u32>;
@group(0) @binding(4) var<storage, read> statics: array<u32>;
${SLEEP_ACCESS}

fn radius(i: u32) -> f32 { return bodies[i].moment.w; }
fn isLarge(i: u32) -> bool { return radius(i) > params.maxSmallRadius; }
fn levelOf(i: u32) -> u32 { return select(0u, 1u, radius(i) > params.fineGrid.y); }
fn cellHash(c: vec3i, level: u32) -> u32 {
  return ((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u) ^ (level * 2654435769u)) & params.tableMask;
}
fn reach(i: u32) -> f32 {
  return radius(i) + length(bodies[i].vel.xyz) * params.dt + length(bodies[i].angVel.xyz) * radius(i) * params.dt + params.contactMargin;
}
fn touches(i: u32, j: u32, r: f32) -> bool {
  let d = bodies[i].pos.xyz - bodies[j].pos.xyz;
  let s = r + radius(j);
  return dot(d, d) <= s * s;
}

/**
 * A moving fixed body (or one the host asked to probe) flags the islands of the sleeping bodies
 * its bounding sphere, grown by this step's motion, overlaps: the grid's cells over that sphere at
 * each level, and the large bodies. A small sleeping body checks the large movers itself.
 */
@compute @workgroup_size(64)
fn probeMovers(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  if (mover(i)) {
    atomicAdd(&sleep[H_MOVERS], 1u);
    let r = reach(i);
    if (isLarge(i)) { return; }
    let lastLevel = select(0u, 1u, params.fineGrid.x < params.cellSize);
    for (var level = 0u; level <= lastLevel; level++) {
      let size = select(params.fineGrid.x, params.cellSize, level == 1u);
      let R = r + 0.5 * size;
      let lo = vec3i(floor((bodies[i].pos.xyz - vec3f(R)) / size));
      let hi = vec3i(floor((bodies[i].pos.xyz + vec3f(R)) / size));
      // Bounded: a mover far bigger than its cells (it is then large, above) would scan too many
      if (any(hi - lo > vec3i(8))) { st(H_WAKE_ALL, 1u); return; }
      for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
          for (var x = lo.x; x <= hi.x; x++) {
            let cell = vec3i(x, y, z);
            let h = cellHash(cell, level);
            let end = grid[h + 1u];
            for (var k = grid[h]; k < end; k++) {
              let j = grid[params.gridSortedOffset + k];
              if (j == i || levelOf(j) != level || !sleeping(j)) { continue; }
              let o = params.gridCellOffset + 3u * j;
              if (any(vec3i(bitcast<i32>(grid[o]), bitcast<i32>(grid[o + 1u]), bitcast<i32>(grid[o + 2u])) != cell)) { continue; }
              if (touches(i, j, r)) { flagWake(ld(O_FROZEN + j)); }
            }
          }
        }
      }
    }
    for (var k = 0u; k < params.largeCount; k++) {
      let l = statics[k];
      if (l != i && sleeping(l) && touches(i, l, r)) { flagWake(ld(O_FROZEN + l)); }
    }
    return;
  }
  if (sleeping(i) && !isLarge(i)) {
    for (var k = 0u; k < params.largeCount; k++) {
      let l = statics[k];
      if (l != i && mover(l) && touches(l, i, reach(l))) { flagWake(ld(O_FROZEN + i)); return; }
    }
  }
}
`;

/** Single-thread passes: counters, the gated passes' arguments and the store's half. */
export const makeSleepArgsWGSL = (n: number): string => /* wgsl */ `
${common(n, false)}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> sleep: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: array<u32>;
fn ld(w: u32) -> u32 { return atomicLoad(&sleep[w]); }
fn st(w: u32, v: u32) { atomicStore(&sleep[w], v); }
fn setArgs(at: u32, items: u32) {
  args[at] = groupsFor(items);
  args[at + 1u] = 1u;
  args[at + 2u] = 1u;
}

@compute @workgroup_size(1)
fn sleepBegin() {
  st(H_WOKE, 0u);
  st(H_RESTORED, 0u);
  st(H_DROPPED, 0u);
}

/** Restore passes run only when something woke; the other store half is emptied for the compaction. */
@compute @workgroup_size(1)
fn wakeArgs() {
  let woke = ld(H_WOKE) > 0u;
  let cur = ld(H_STORE);
  setArgs(${A_RESTORE_M}u, select(0u, ld(H_PARK_M + cur), woke));
  setArgs(${A_RESTORE_J}u, select(0u, params.jointCount, woke));
  if (woke) {
    st(H_PARK_M + 1u - cur, 0u);
    st(H_PARK_C + 1u - cur, 0u);
  }
}

@compute @workgroup_size(1)
fn sleepFlip() {
  if (ld(H_WOKE) > 0u) { st(H_STORE, 1u - ld(H_STORE)); }
}

/** Park passes run only when something fell asleep (contacts only with warm wake). */
@compute @workgroup_size(1)
fn parkArgs() {
  let fell = ld(H_FELL) > 0u;
  setArgs(${A_PARK_M}u, select(0u, min(counters[C_MANIFOLDS], params.manifoldCapacity), fell && ld(H_WARM) != 0u));
  setArgs(${A_PARK_J}u, select(0u, params.jointCount, fell));
}
`;

/** Sleep parameters the GPU takes (SleepParams with defaults filled; see ../ref/sleep.ts). */
export interface GpuSleepParams {
  linear: number;
  angular: number;
  time: number;
  smooth?: number;
  depth?: number;
  quorum?: number;
  /** With `quorum`: the angular speed (rad/s) up to which a member under `linear` counts against the quorum. */
  spinners?: number;
  warm?: boolean;
  /**
   * With `depth` and `quorum` (STE-3332, the World's `sleep: 'auto'`; absent: false): a member with a contact deeper
   * than `depth` past the margin keeps its island awake, as one over the speed limits does, instead of counting
   * against the quorum. So no body falls asleep deeper than `depth`. Compiles a variant of the end module.
   */
  strictDepth?: boolean;
  /**
   * Every how many steps the criterion runs while nothing is asleep (STE-3332, the World's `sleep: 'auto'`; absent:
   * every step, as before). While the host knows no body is asleep, a step runs none of the stage's passes but the
   * criterion's, and those every `watch` steps (and on a step with requests), its timers adding the steps between;
   * what meets it is counted (GpuSleep3D.nominees) and not put to sleep. A readback (GpuSolver3D.readSleep) that
   * counts any switches to every pass every step, which puts it to sleep; one that finds nothing asleep stops
   * anything falling asleep, and one after that which still finds nothing asleep or meeting it switches back. So an
   * island falls asleep up to a readback later than with every step, and a World where nothing sleeps runs the
   * stage's criterion alone, once every `watch` steps. Compiles a variant of the end module.
   */
  watch?: number;
}

/** What the last step's sleep passes counted (GpuSolver3D.readSleep). */
export interface GpuSleep3D {
  /** The solver step these describe (0: none yet). */
  step: number;
  /** Dynamic blocks awake and asleep at the end of the step. */
  awake: number;
  sleeping: number;
  /** Woken at the step's start; fallen asleep at its end. */
  woke: number;
  fellAsleep: number;
  /** Parked manifolds and contacts held (warm wake). */
  parkedManifolds: number;
  parkedContacts: number;
  /** Parked manifolds put back at the step's start, and dropped (a body gone or written). */
  restored: number;
  dropped: number;
  /** Manifolds not parked (store full) or not put back (contact storage full), since the solver was made. */
  parkOverflow: number;
  restoreOverflow: number;
  /** Moving fixed bodies seen. */
  movers: number;
  /** Union-find hooks retried after a lost race. */
  retries: number;
  /** Steps since made whose criterion was skipped (collision overflowed or the step was held), counted per island. */
  skipped: number;
  /** With `watch`: bodies that met the criterion and were not put to sleep (watching, or stopping), at that step. */
  nominees?: number;
  /** Per block slot (with `states`): bit 1 sleeping. */
  states?: Uint32Array;
}

export function checkSleepParams(p: unknown, what: string): GpuSleepParams {
  if (typeof p !== 'object' || p === null) throw new TypeError(`${what}: sleep is an object { linear, angular, time, smooth?, depth?, quorum?, spinners?, warm? }`);
  const s = p as Record<string, unknown>;
  const positive = (k: string, optional: boolean, min = 0, strict = false): void => {
    const v = s[k];
    if (v === undefined && optional) return;
    if (typeof v !== 'number' || !Number.isFinite(v) || (strict ? v <= min : v < min)) throw new RangeError(`${what}: sleep.${k} is a finite number ${strict ? 'above' : 'at least'} ${min}, not ${String(v)}`);
  };
  positive('linear', false);
  positive('angular', false);
  positive('time', false);
  positive('smooth', true, 1);
  positive('depth', true);
  positive('quorum', true);
  positive('spinners', true);
  if (s.quorum !== undefined && (s.quorum as number) > 1) throw new RangeError(`${what}: sleep.quorum is at most 1, not ${String(s.quorum)}`);
  if (s.warm !== undefined && typeof s.warm !== 'boolean') throw new TypeError(`${what}: sleep.warm is true or false`);
  if (s.strictDepth !== undefined && typeof s.strictDepth !== 'boolean') throw new TypeError(`${what}: sleep.strictDepth is true or false`);
  if (s.watch !== undefined && !(Number.isInteger(s.watch) && (s.watch as number) >= 1 && (s.watch as number) <= 1024)) throw new RangeError(`${what}: sleep.watch is a whole number of steps from 1 to 1024, not ${String(s.watch)}`);
  for (const k of Object.keys(s)) if (!['linear', 'angular', 'time', 'smooth', 'depth', 'quorum', 'spinners', 'warm', 'strictDepth', 'watch'].includes(k)) throw new TypeError(`${what}: sleep has no option ${k}`);
  return { linear: s.linear as number, angular: s.angular as number, time: s.time as number, smooth: s.smooth as number | undefined, depth: s.depth as number | undefined, quorum: s.quorum as number | undefined, ...(s.spinners !== undefined ? { spinners: s.spinners as number } : {}), warm: s.warm as boolean | undefined, ...(s.strictDepth ? { strictDepth: true } : {}), ...(s.watch !== undefined ? { watch: s.watch as number } : {}) };
}

/** The most workgroups a direct gated sleep pass launches (SleepStage3D.gatedWorkgroups). */
export const SLEEP_GATED_WORKGROUPS = 64;

/** Workgroups for a direct sleep stage's variants (SleepStage3D.encodeStart, encodeEnd). */
export interface SleepDirect {
  /** sleepEdgesDirect: the direct dual's count (the same constraints). */
  edges: number;
  /** The gated passes (unpark and park): a fixed count; their loops cover the rest on a wake or fall step. */
  gated: number;
}

/** GpuSleepParams.watch's modes (SleepStage3D.mode). */
export type SleepWatchMode = 'watch' | 'full' | 'drain';
/** What World.save keeps of a `watch` stage's host state (SleepStage3D.watchState). */
export interface SleepWatchState { mode: SleepWatchMode; from: number; since: number; begin?: true; next?: { mode: SleepWatchMode; from: number } }

/**
 * With `watch`: steps after a sleep readback is issued that its mode switch waits (the World reads sleep every 10
 * steps). The switch takes effect at a step fixed by the readback's, not at the step it happens to land, so two runs
 * of the same frame loop switch at the same step (STE-3332: switching on landing, the same World stepped twice
 * differed by a step's switch, 200 against 201). Later only if the readback lands later.
 */
export const SLEEP_SWITCH_DELAY = 10;

/** The GPU sleep stage: its buffers, modules, layouts, pipelines and groups, and the host's request queue. */
export class SleepStage3D {
  readonly sleepBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  parkedBuffer: GPUBuffer;
  /** Parked manifolds and contacts per store half. */
  parkedManifolds: number;
  parkedContacts: number;
  readonly params: GpuSleepParams;
  private readonly device: GPUDevice;
  private readonly storage: SolverStorage3D;
  private readonly capacity: number;
  private readonly layouts: Record<'start' | 'end' | 'probe' | 'args', GPUBindGroupLayout>;
  private readonly pipes: Record<string, GPUComputePipeline> = {};
  /** Whether the direct variants are compiled (directPrimal with sleep, STE-3332; makeSleepDirectWGSL). */
  readonly direct: boolean;
  /** @internal The most workgroups a direct gated pass launches (SLEEP_GATED_WORKGROUPS; measurement scripts vary it). */
  gatedCap = SLEEP_GATED_WORKGROUPS;
  private groups: { start: GPUBindGroup[]; end: GPUBindGroup[]; probe: GPUBindGroup; args: GPUBindGroup } | null = null;
  /** Requests not yet written (slot → bits), applied by the next step. */
  readonly requests = new Map<number, number>();
  private wakeAllPending = false;

  /** Whether the end passes are the 'rewind' guard's variants (REWIND_HELD_EDGES; STE-3729). */
  readonly rewind: boolean;

  /** GpuSleepParams.watch (0: absent, every pass every step). */
  readonly watch: number;
  /**
   * With `watch`: 'watch' (nothing asleep, as a readback showed: the criterion alone, every `watch` steps, and nothing
   * falls asleep), 'full' (every pass every step, as without `watch`), or 'drain' (every pass every step, and nothing
   * falls asleep, until a readback of a step since shows whether anything still sleeps).
   */
  mode: SleepWatchMode = 'full';
  /** With `watch`: the first step of the mode (a readback of an earlier step moves nothing). */
  modeFrom = 0;
  /** With `watch`: steps since the end passes last ran. */
  since = 0;
  /** Whether this step's requests were written (encodeRequests), for a watch step's end passes. */
  private requestedNow = false;
  /** A watch step's end passes begin with sleepBegin (the counters a wake left, cleared once on entering it). */
  private begin = false;
  /** The H_TALLY_DT, H_TALLY_W, H_DECIDE words last written ('': none). */
  private tallyKey = '';
  /** With `watch`: a switch a readback decided, taking effect from step `from` (advance). */
  private next: { mode: SleepWatchMode; from: number } | null = null;
  /**
   * Whether the last step that ran end passes ran every pass, probeMovers among them (with `watch`, a watch step runs
   * the criterion alone: its H_MOVERS counts nothing, so a readback of it cannot show the World quiescent).
   */
  probed = true;

  constructor(device: GPUDevice, storage: SolverStorage3D, bodyCapacity: number, params: GpuSleepParams, manifolds: number, contacts: number, direct = false, rewind = false) {
    this.rewind = rewind;
    this.watch = params.watch ?? 0;
    if (this.watch) this.mode = 'watch';
    this.device = device;
    this.direct = direct;
    this.storage = storage;
    this.capacity = bodyCapacity;
    this.params = params;
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const layout = (label: string, types: GPUBufferBindingType[]) =>
      device.createBindGroupLayout({ label, entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    this.layouts = {
      start: layout('sleep start 3d', ['uniform', W, W, W, W, W, W, W]),
      end: layout('sleep end 3d', ['uniform', W, W, W, R, R, R, R, W]),
      probe: layout('sleep probe 3d', ['uniform', R, W, R, R]),
      args: layout('sleep args 3d', ['uniform', W, R, W]),
    };
    const n = bodyCapacity;
    const make = (label: string, code: string, l: GPUBindGroupLayout, entries: string[]) => {
      const module = device.createShaderModule({ label, code });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [l] });
      for (const entryPoint of entries) this.pipes[entryPoint] = device.createComputePipeline({ label: entryPoint, layout: pipelineLayout, compute: { module, entryPoint } });
    };
    make('sleep start 3d', makeSleepStartWGSL(n), this.layouts.start, ['wakeRequests', 'wakeApply', 'unparkContacts', 'unparkJoints']);
    const strict = params.strictDepth === true;
    const watch = this.watch > 0;
    make('sleep end 3d', makeSleepEndWGSL(n, rewind, strict, watch), this.layouts.end, ['sleepInit', 'sleepEdges', 'sleepFlatten', 'sleepTally', 'sleepDecide', 'parkContacts', 'parkJoints']);
    make('sleep probe 3d', makeSleepProbeWGSL(n), this.layouts.probe, ['probeMovers']);
    make('sleep args 3d', makeSleepArgsWGSL(n), this.layouts.args, ['sleepBegin', 'wakeArgs', 'sleepFlip', 'parkArgs']);
    if (direct) {
      make('sleep start direct 3d', makeSleepStartWGSL(n) + makeSleepDirectWGSL(true), this.layouts.start, ['unparkContactsDirect', 'unparkJointsDirect']);
      make('sleep end direct 3d', makeSleepEndWGSL(n, rewind, strict, watch) + makeSleepDirectWGSL(false, rewind), this.layouts.end, ['sleepEdgesDirect', 'parkContactsDirect', 'parkJointsDirect']);
    }
    this.sleepBuffer = device.createBuffer({ label: 'sleep state', size: sleepArrays(n).words * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.argsBuffer = device.createBuffer({ label: 'sleep args', size: ARG_WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC });
    this.parkedManifolds = Math.max(256, manifolds);
    this.parkedContacts = Math.max(1024, contacts);
    this.parkedBuffer = this.makeParked(this.parkedManifolds, this.parkedContacts);
    this.writeParams();
  }

  private makeParked(manifolds: number, contacts: number): GPUBuffer {
    return this.device.createBuffer({ label: 'parked contacts', size: 2 * (manifolds * MANIFOLD_WORDS + contacts * CONTACT_WORDS) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  }

  /** Host-written header words: thresholds and the store's capacities. */
  writeParams(): void {
    // (The words written include H_TALLY_DT, H_TALLY_W and H_DECIDE: the next end passes write them again)
    this.tallyKey = '';
    const p = this.params;
    const words = new Uint32Array(HEADER_WORDS - H_LINEAR);
    const f = new Float32Array(words.buffer);
    f[H_LINEAR - H_LINEAR] = p.linear;
    f[H_ANGULAR - H_LINEAR] = p.angular;
    f[H_TIME - H_LINEAR] = p.time;
    f[H_SMOOTH - H_LINEAR] = p.smooth === undefined ? 0 : 1 / Math.max(1, p.smooth);
    f[H_DEPTH - H_LINEAR] = p.depth === undefined ? BIG : p.depth;
    f[H_QUORUM - H_LINEAR] = p.quorum === undefined ? -1 : p.quorum;
    f[H_SPINNERS - H_LINEAR] = p.spinners ?? 0;
    words[H_WARM - H_LINEAR] = p.warm ? 1 : 0;
    words[H_PM_CAP - H_LINEAR] = this.parkedManifolds;
    words[H_PC_CAP - H_LINEAR] = this.parkedContacts;
    this.device.queue.writeBuffer(this.sleepBuffer, H_LINEAR * 4, words);
  }

  /**
   * Workgroups for the direct gated passes (unpark and park), for `joints` joints and `manifolds`
   * manifolds of capacity: one thread per item up to SLEEP_GATED_WORKGROUPS workgroups. Fixed between
   * steps (no readback), and the passes' loops cover the rest on the rare wake or fall step of a large World.
   */
  gatedWorkgroups(joints: number, manifolds: number): number {
    return Math.max(1, Math.min(this.gatedCap, Math.ceil(Math.max(this.parkedManifolds, manifolds, joints) / WORKGROUP_SIZE)));
  }

  /** Grow the parked store (each half's records keep their place in it). */
  growParked(manifolds: number, contacts: number): void {
    const old = this.parkedBuffer;
    const [om, oc] = [this.parkedManifolds, this.parkedContacts];
    const buffer = this.makeParked(manifolds, contacts);
    const encoder = this.device.createCommandEncoder({ label: 'grow parked contacts' });
    const halfOld = (om * MANIFOLD_WORDS + oc * CONTACT_WORDS) * 4;
    const halfNew = (manifolds * MANIFOLD_WORDS + contacts * CONTACT_WORDS) * 4;
    for (const h of [0, 1]) {
      encoder.copyBufferToBuffer(old, h * halfOld, buffer, h * halfNew, om * MANIFOLD_WORDS * 4);
      encoder.copyBufferToBuffer(old, h * halfOld + om * MANIFOLD_WORDS * 4, buffer, h * halfNew + manifolds * MANIFOLD_WORDS * 4, oc * CONTACT_WORDS * 4);
    }
    this.device.queue.submit([encoder.finish()]);
    old.destroy();
    this.parkedBuffer = buffer;
    this.parkedManifolds = manifolds;
    this.parkedContacts = contacts;
    this.writeParams();
    this.bind();
  }

  /**
   * @internal World.restore (STE-3347): the parked store at exactly `manifolds` and `contacts` records,
   * its contents left to the caller (a snapshot overwrites them), and no queued request: the snapshot's
   * state words already hold what the saved World's applied requests did, and its queue, if any, is put
   * back by restoreQueue (STE-3759).
   */
  restoreTo(manifolds: number, contacts: number): void {
    if (manifolds !== this.parkedManifolds || contacts !== this.parkedContacts) {
      const buffer = this.makeParked(manifolds, contacts);
      this.parkedBuffer.destroy();
      this.parkedBuffer = buffer;
      this.parkedManifolds = manifolds;
      this.parkedContacts = contacts;
      this.bind();
    }
    this.requests.clear();
    this.wakeAllPending = false;
  }

  /** The bind groups over the storage's current buffers (made again whenever any is replaced). */
  bind(): void {
    const s = this.storage;
    const d = this.device;
    const group = (layout: GPUBindGroupLayout, buffers: GPUBuffer[]) => d.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.groups = {
      // Parity p's step reads last step's records from the other half (1 - p) and writes its own to p
      start: [0, 1].map((p) => group(this.layouts.start, [s.paramsBuffer, s.bodyBuffer, this.sleepBuffer, s.infoBuffer, s.manifoldBuffers[1 - p], s.contactBuffers[1 - p], s.counterBuffer, this.parkedBuffer])),
      end: [0, 1].map((p) => group(this.layouts.end, [s.paramsBuffer, s.bodyBuffer, this.sleepBuffer, s.infoBuffer, s.jointBuffer, s.manifoldBuffers[p], s.contactBuffers[p], s.counterBuffer, this.parkedBuffer])),
      probe: group(this.layouts.probe, [s.paramsBuffer, s.bodyBuffer, this.sleepBuffer, s.gridBuffer, s.staticBuffer!]),
      args: group(this.layouts.args, [s.paramsBuffer, this.sleepBuffer, s.counterBuffer, this.argsBuffer]),
    };
  }

  /** Queue request bits for a slot (ORed with any pending). */
  request(slot: number, bits: number): void {
    this.requests.set(slot, (this.requests.get(slot) ?? 0) | bits);
  }

  wakeAll(): void {
    this.wakeAllPending = true;
  }

  private requested = false;

  get pending(): boolean {
    return this.requests.size > 0 || this.wakeAllPending;
  }

  /** @internal World.save (STE-3759): the queue as it stands, by slot ascending, and whether every island's wake is queued. */
  get queue(): { requests: [number, number][]; wakeAll: boolean } {
    return { requests: [...this.requests].sort((a, b) => a[0] - b[0]), wakeAll: this.wakeAllPending };
  }

  /** @internal World.restore (STE-3759): the saved queue in place of whatever is queued (the caller checked it). */
  restoreQueue(requests: readonly (readonly [number, number])[], wakeAll: boolean): void {
    this.requests.clear();
    for (const [slot, bits] of requests) this.requests.set(slot, bits);
    this.wakeAllPending = wakeAll;
  }

  /** Write the pending requests (runs of consecutive slots in one write each); whether any. */
  private flush(): boolean {
    const any = this.requests.size > 0;
    if (any) {
      const o = sleepArrays(this.capacity);
      const slots = [...this.requests.keys()].sort((a, b) => a - b);
      for (let k = 0; k < slots.length; ) {
        let e = k + 1;
        while (e < slots.length && slots[e] === slots[e - 1] + 1) e++;
        const words = new Uint32Array(e - k);
        for (let i = k; i < e; i++) words[i - k] = this.requests.get(slots[i])!;
        this.device.queue.writeBuffer(this.sleepBuffer, (o.req + slots[k]) * 4, words);
        k = e;
      }
      this.requests.clear();
    }
    if (this.wakeAllPending) {
      this.device.queue.writeBuffer(this.sleepBuffer, H_WAKE_ALL * 4, new Uint32Array([1]));
      this.wakeAllPending = false;
    }
    return any;
  }

  /**
   * Host requests, in a pass of their own before the step clears the broadphase grid (only on a
   * step with any): they are applied, and what a body the host moved, added or removed reaches in
   * last step's grid (sleeping bodies have not moved since) is flagged to wake in this step. The
   * end-of-step probe stays the guarantee. Whether there were any.
   */
  encodeRequests(encoder: GPUCommandEncoder, parity: number, blockSlots: number): boolean {
    this.requested = this.flush();
    if (!this.requested) return false;
    const g = this.groups!;
    const slots = Math.max(1, Math.ceil(blockSlots / WORKGROUP_SIZE));
    const pass = encoder.beginComputePass({ label: 'sleep requests 3d' });
    for (const [entry, group, x] of [['sleepBegin', g.args, 1], ['wakeRequests', g.start[parity], slots], ['probeMovers', g.probe, slots]] as const) {
      pass.setPipeline(this.pipes[entry]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x);
    }
    pass.end();
    return true;
  }

  /**
   * Before collision, in the step's pass (`parity` the step's), after encodeRequests. With `counts`
   * (a direct stage only), the gated passes are their direct variants with that many workgroups.
   */
  encodeStart(pass: GPUComputePassEncoder, parity: number, blockSlots: number, counts: SleepDirect | null = null): void {
    const g = this.groups!;
    const slots = Math.max(1, Math.ceil(blockSlots / WORKGROUP_SIZE));
    const direct = (entry: string, group: GPUBindGroup, x: number) => {
      pass.setPipeline(this.pipes[entry]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x);
    };
    const indirect = (entry: string, group: GPUBindGroup, at: number) => {
      pass.setPipeline(this.pipes[entry]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroupsIndirect(this.argsBuffer, at * 4);
    };
    if (this.watch && this.mode === 'watch') {
      // Nothing is asleep: nothing to wake or put back
      this.requestedNow = this.requested;
      this.requested = false;
      return;
    }
    if (!this.requested) direct('sleepBegin', g.args, 1);
    this.requested = false;
    direct('wakeApply', g.start[parity], slots);
    direct('wakeArgs', g.args, 1);
    if (counts && this.direct) {
      direct('unparkContactsDirect', g.start[parity], counts.gated);
      direct('unparkJointsDirect', g.start[parity], counts.gated);
    } else {
      indirect('unparkContacts', g.start[parity], A_RESTORE_M);
      indirect('unparkJoints', g.start[parity], A_RESTORE_J);
    }
    direct('sleepFlip', g.args, 1);
  }

  /**
   * After the solve (and a held step's restore), in the step's pass; `counts` as for encodeStart, `dt` the step's (for
   * `watch`). Whether the end passes ran (with `watch`, not on a watch step between criteria).
   */
  encodeEnd(pass: GPUComputePassEncoder, parity: number, blockSlots: number, counts: SleepDirect | null = null, dt = 0): boolean {
    const g = this.groups!;
    const slots = Math.max(1, Math.ceil(blockSlots / WORKGROUP_SIZE));
    const direct = (entry: string, group: GPUBindGroup, x: number) => {
      pass.setPipeline(this.pipes[entry]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x);
    };
    const indirect = (entry: string, group: GPUBindGroup, buffer: GPUBuffer, at: number) => {
      pass.setPipeline(this.pipes[entry]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroupsIndirect(buffer, at * 4);
    };
    if (this.watch && this.mode === 'watch') {
      this.since++;
      const requested = this.requestedNow;
      this.requestedNow = false;
      if (this.since < this.watch && !requested) return false;
      this.writeTally(this.since, dt, false);
      this.since = 0;
      if (this.begin) direct('sleepBegin', g.args, 1);
      this.begin = false;
      // The criterion alone: no sleeping body to wake or test movers against, and nothing falls asleep to park
      direct('sleepInit', g.end[parity], slots);
      if (counts && this.direct) direct('sleepEdgesDirect', g.end[parity], counts.edges);
      else indirect('sleepEdges', g.end[parity], this.storage.argsBuffer, IA_CONSTRAINTS);
      direct('sleepFlatten', g.end[parity], slots);
      direct('sleepTally', g.end[parity], slots);
      direct('sleepDecide', g.end[parity], slots);
      this.probed = false;
      return true;
    }
    this.probed = true;
    if (this.watch) this.writeTally(1, dt, this.mode === 'full');
    direct('sleepInit', g.end[parity], slots);
    if (counts && this.direct) direct('sleepEdgesDirect', g.end[parity], counts.edges);
    else indirect('sleepEdges', g.end[parity], this.storage.argsBuffer, IA_CONSTRAINTS);
    direct('probeMovers', g.probe, slots);
    direct('sleepFlatten', g.end[parity], slots);
    direct('sleepTally', g.end[parity], slots);
    direct('sleepDecide', g.end[parity], slots);
    direct('parkArgs', g.args, 1);
    if (counts && this.direct) {
      direct('parkContactsDirect', g.end[parity], counts.gated);
      direct('parkJointsDirect', g.end[parity], counts.gated);
    } else {
      indirect('parkContacts', g.end[parity], this.argsBuffer, A_PARK_M);
      indirect('parkJoints', g.end[parity], this.argsBuffer, A_PARK_J);
    }
    return true;
  }

  /** With `watch`: the timers' time and smoothing for `steps` steps of `dt`, and whether islands fall asleep. */
  private writeTally(steps: number, dt: number, decide: boolean): void {
    const smooth = this.params.smooth;
    const weight = smooth === undefined ? 0 : 1 - (1 - 1 / Math.max(1, smooth)) ** steps;
    const key = `${steps * dt},${weight},${decide}`;
    if (key === this.tallyKey) return;
    this.tallyKey = key;
    const words = new Uint32Array(3);
    const f = new Float32Array(words.buffer);
    f[0] = steps * dt;
    f[1] = weight;
    words[2] = decide ? 1 : 0;
    this.device.queue.writeBuffer(this.sleepBuffer, H_TALLY_DT * 4, words);
  }

  /**
   * @internal GpuSolver3D.readSleep, with `watch`: a readback of the header words as of step `step` (the last whose end
   * passes ran), `next` the step the solver encodes next. Watching, anything that met the criterion switches to every
   * pass every step (from `next`); every pass, nothing asleep stops anything falling asleep (drain); draining, a
   * readback of a step since that finds nothing asleep or meeting it switches back to watching, and anything else to
   * every pass. A readback of a step before the mode's first moves nothing, nor one landing while a switch waits. The
   * switch takes effect at the step `advance` is given `next` (SLEEP_SWITCH_DELAY).
   */
  observe(words: Uint32Array, step: number, next: number): void {
    if (!this.watch || this.next || step < this.modeFrom) return;
    const sleeping = words[H_SLEEPING], nominees = words[H_NOMINEES];
    const to = (mode: SleepWatchMode) => {
      this.next = { mode, from: next };
    };
    if (this.mode === 'watch') {
      if (nominees > 0) to('full');
    } else if (this.mode === 'full') {
      if (sleeping === 0) to('drain');
    } else if (sleeping > 0 || nominees > 0) to('full');
    else to('watch');
  }

  /** @internal GpuSolver3D.step, with `watch`: the switch waiting, if `step` (the step about to be encoded) is its first. */
  advance(step: number): void {
    const next = this.next;
    if (!next || step < next.from) return;
    this.next = null;
    this.mode = next.mode;
    this.modeFrom = next.from;
    if (next.mode === 'watch') {
      this.since = 0;
      this.begin = true;
    }
  }

  /** @internal World.save and restore (with `watch`): the mode, its first step, the steps since the end passes ran, and a switch waiting. */
  get watchState(): SleepWatchState {
    return { mode: this.mode, from: this.modeFrom, since: this.since, ...(this.begin ? { begin: true as const } : {}), ...(this.next ? { next: { ...this.next } } : {}) };
  }

  set watchState(state: SleepWatchState) {
    this.mode = state.mode;
    this.modeFrom = state.from;
    this.since = state.since;
    this.begin = state.begin === true;
    this.tallyKey = '';
    this.probed = state.mode !== 'watch';
    this.next = state.next ? { ...state.next } : null;
  }

  /**
   * GpuSolver3D.dropSleep (STE-3332, sleepYields): in a pass of its own between steps, the queued requests and a
   * wake of every island: every sleeping body's mass goes back and every parked joint of `joints` acts again. Parked
   * contacts are left in the store (dropped: the stage is not encoded again).
   */
  encodeDrop(encoder: GPUCommandEncoder, parity: number, blockSlots: number, joints: number): void {
    this.wakeAllPending = true;
    this.flush();
    this.requested = false;
    const g = this.groups!;
    const slots = Math.max(1, Math.ceil(blockSlots / WORKGROUP_SIZE));
    const pass = encoder.beginComputePass({ label: 'drop sleep 3d' });
    for (const [entry, group, x] of [['sleepBegin', g.args, 1], ['wakeRequests', g.start[parity], slots], ['wakeApply', g.start[parity], slots], ['unparkJoints', g.start[parity], Math.max(1, Math.ceil(joints / WORKGROUP_SIZE))]] as const) {
      pass.setPipeline(this.pipes[entry]);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x);
    }
    pass.end();
  }

  destroy(): void {
    this.sleepBuffer.destroy();
    this.argsBuffer.destroy();
    this.parkedBuffer.destroy();
  }
}
