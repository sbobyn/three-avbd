// The 2D solver's buffers as data (docs/SOLVER_SPLIT.md §5, PR 7): one row per buffer GpuSolver2D
// makes, in the shape of the 3D table (../../avbd3d/gpu/buffer-descriptor.ts, whose row type,
// record helpers and label, usage and scan-size functions are core/buffer-spec.ts). Contacts are
// the topology items, so there are no manifolds, hulls, filters, aux or reference poses. Pure: no
// GPU calls. The solver's storage sizes every buffer from these rows;
// tests/buffer-descriptor-2d.test.ts holds every allocation the solver makes to a row.

import { bufferLabels, bufferUsage, f32, i32, pow2AtLeast, record, scanBytes, u32, type BufferSpec as CoreBufferSpec } from '../../core/buffer-spec.ts';
import { ARGS_WORDS, COLOR_WG, COUNTER_WORDS, C_CLASHES, C_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PAIRS, C_PREV_CONTACTS, MAX_COLORS, PASS_STRIDE, PHASES } from '../../core/gpu-layout.ts';
import {
  BODY_FLOATS, CONTACT_WORDS, JOINT_FLOATS, J_ANCHORS, J_C0, J_FMAX, J_FMIN, J_FRAC, J_LAM, J_PARAM, J_PEN, J_STIFF, K_ANCHORS, K_GEO, K_IDS, K_MISC, K_PL, PARAM_WORDS,
} from './layout.ts';

/** What a buffer's size is computed from. `scannedBodies` is the body range the adjacency scan covers (the body count when the bindings were last made). */
export interface BufferCapacities2D {
  readonly bodies: number;
  readonly joints: number;
  readonly pairs: number;
  readonly contacts: number;
  readonly staticWords: number;
  readonly passEntries: number;
  readonly scannedBodies: number;
}
export type CapacityName2D = keyof BufferCapacities2D;
export type BufferSpec2D = CoreBufferSpec<BufferCapacities2D, CapacityName2D>;

/** Spatial-hash cells: a power of two at least twice the bodies. */
export const gridTableSize = (bodies: number): number => pow2AtLeast(2 * bodies);
/** Contact-hash slots: up to one entry per contact plus one per manifold, a power of two at least four times the contacts (load factor below 1/2). */
export const contactHashSize = (contacts: number): number => pow2AtLeast(4 * contacts);
/** Bytes of a body buffer for `bodies` slots (a caller's own must be at least this). */
export const bodyBytes = (bodies: number): number => Math.max(bodies, 1) * BODY_FLOATS * 4;
/** Workgroups of the colour bucketing kernels. */
export const colorGroups = (bodies: number): number => Math.ceil(bodies / COLOR_WG);
/** Timestamps a profiled step writes: a begin and end per phase. */
export const TIMESTAMPS = 2 * PHASES.length;

/** Elements of each of the solver's prefix scans. */
export const scanElements = {
  gridScan: (c: BufferCapacities2D) => gridTableSize(c.bodies) + 1,
  adjacencyScan: (c: BufferCapacities2D) => c.scannedBodies + 1,
  colorScan: (c: BufferCapacities2D) => MAX_COLORS * colorGroups(c.bodies) + 1,
} as const;

/** Body records (struct Body in PRELUDE). */
export const BODY_RECORD = record(BODY_FLOATS, { pose: f32(0), initial: f32(4), inertial: f32(8), vel: f32(12), prevVel: f32(16), shape: f32(20) });
/** Joint, spring and motor records (struct Joint). */
export const JOINT_RECORD = record(JOINT_FLOATS, {
  pen: f32(J_PEN), lam: f32(J_LAM), stiff: f32(J_STIFF), fmin: f32(J_FMIN), fmax: f32(J_FMAX), frac: f32(J_FRAC), c0: f32(J_C0), anchors: f32(J_ANCHORS), param: f32(J_PARAM),
});
/** Per joint slot: type (T_NONE, T_JOINT, T_SPRING, T_MOTOR), bodyA (-1: the world), bodyB, spare. */
export const JOINT_INFO_RECORD = record(4, { type: i32(0), bodyA: i32(1), bodyB: i32(2), spare: i32(3) });
/** Contact points (struct Contact): ids = bodyA, bodyB (A > B), feature key, stick flag. */
export const CONTACT_RECORD = record(CONTACT_WORDS, { ids: u32(K_IDS, 4), pl: f32(K_PL), anchors: f32(K_ANCHORS), geo: f32(K_GEO), misc: f32(K_MISC) });
/** The counter block (atomic u32). */
export const COUNTER_RECORD = record(COUNTER_WORDS, {
  pairs: u32(C_PAIRS), contacts: u32(C_CONTACTS), prevContacts: u32(C_PREV_CONTACTS), overflow: u32(C_OVERFLOW), clashes: u32(C_CLASHES), numColors: u32(C_NUM_COLORS),
});
/** Broadphase pairs (bodyA > bodyB). */
export const PAIR_RECORD = record(2, { a: u32(0), b: u32(1) });
/** The Params uniform (struct Params), one for every module. */
export const PARAMS_RECORD = record(PARAM_WORDS, {
  dt: f32(0, 1), gravity: f32(1, 1), beta: f32(2, 1), gamma: f32(3, 1), alpha: f32(4, 1), vbdStiffness: f32(5, 1),
  flags: u32(6), bodyCount: u32(7), jointCount: u32(8), colorCap: u32(9), cellSize: f32(10, 1), tableMask: u32(11),
  maxSmallRadius: f32(12, 1), largeCount: u32(13), noCollideCount: u32(14), pairCapacity: u32(15), contactCapacity: u32(16),
  hashMask: u32(17), adjFillOffset: u32(18), adjListOffset: u32(19), gridCursorOffset: u32(20), gridSortedOffset: u32(21),
  gridCellOffset: u32(22), stateBOffset: u32(23), colorHistOffset: u32(24), colorStartOffset: u32(25), colorGroups: u32(26),
  colorBodiesOffset: u32(27), rounds: u32(28), pad0: u32(29), pad1: u32(30), pad2: u32(31),
});

const spec = (s: BufferSpec2D): BufferSpec2D => Object.freeze({ ...s, capacity: Object.freeze([...s.capacity]), access: Object.freeze({ ...s.access }) });
const scan = (name: keyof typeof scanElements, capacity: CapacityName2D[], stage: 'collision' | 'topology', replacedOnGrowth: boolean, note: string): BufferSpec2D =>
  spec({ name, label: 'scan sums', capacity, bytes: (c) => scanBytes(scanElements[name](c)), usage: 'scan', pingPong: false, replacedOnGrowth, access: { [stage]: 'write' }, stability: 'internal', note });

/** Every buffer GpuSolver2D makes, keyed by name, in the order it first makes them. */
export const SOLVER_BUFFERS_2D = Object.freeze({
  bodies: spec({
    name: 'bodies', label: 'bodies', record: BODY_RECORD, capacity: ['bodies'], bytes: (c) => bodyBytes(c.bodies),
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'write', topology: 'read', solve: 'write' }, stability: 'internal',
    note: 'May be the caller\'s (GpuSolverOptions.bodyBuffer): then not made, and not destroyed, by the solver.',
  }),
  grid: spec({
    name: 'grid', label: 'grid', capacity: ['bodies'], bytes: (c) => (2 * gridTableSize(c.bodies) + 1 + 3 * c.bodies) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { collision: 'write' }, stability: 'internal',
    note: 'u32: cell heads and cursors (2 × table + 1), then sorted bodies and their cells (3 per body); offsets in Params.',
  }),
  counters: spec({
    name: 'counters', label: 'counters', record: COUNTER_RECORD, capacity: [], bytes: () => COUNTER_WORDS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'atomic', topology: 'atomic', solve: 'read' }, stability: 'internal',
  }),
  args: spec({
    name: 'args', label: 'indirect args', capacity: [], bytes: () => ARGS_WORDS * 4,
    usage: 'storage+indirect', pingPong: false, replacedOnGrowth: false, access: { collision: 'write', topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'Indirect dispatch triples (core/gpu-layout.ts IA_*), written only by the args kernels.',
  }),
  colors: spec({
    name: 'colors', label: 'colours', capacity: ['bodies'], bytes: (c) => (3 * c.bodies + 65 + MAX_COLORS * colorGroups(c.bodies) + 1) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'u32 regions (offsets in Params): colours and state per body, colour starts, histogram, sorted bodies.',
  }),
  params: spec({
    name: 'params', label: 'params', record: PARAMS_RECORD, capacity: [], bytes: () => PARAM_WORDS * 4,
    usage: 'uniform', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read', topology: 'read', solve: 'read' }, stability: 'internal',
  }),
  timingResolve: spec({
    name: 'timingResolve', label: '', capacity: [], bytes: () => TIMESTAMPS * 8,
    usage: 'query-resolve', pingPong: false, replacedOnGrowth: false, access: {}, stability: 'internal', note: 'Only with the timestamp-query feature.',
  }),
  timingRead: spec({
    name: 'timingRead', label: '', capacity: [], bytes: () => TIMESTAMPS * 8,
    usage: 'map-read', pingPong: false, replacedOnGrowth: false, access: { host: 'read' }, stability: 'internal', note: 'Only with the timestamp-query feature.',
  }),
  gridScan: scan('gridScan', ['bodies'], 'collision', false, 'Over the grid\'s cell counts.'),
  colorScan: scan('colorScan', ['bodies'], 'topology', false, 'Over the colour histogram.'),
  joints: spec({
    name: 'joints', label: 'joints', record: JOINT_RECORD, capacity: ['joints'], bytes: (c) => Math.max(c.joints, 1) * JOINT_FLOATS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read', topology: 'read', solve: 'write' }, stability: 'internal',
    note: 'Contents copied on growth.',
  }),
  jointInfo: spec({
    name: 'jointInfo', label: 'joint info', record: JOINT_INFO_RECORD, capacity: ['joints'], bytes: (c) => Math.max(c.joints, 1) * 16,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', topology: 'read', solve: 'read' }, stability: 'internal',
    note: 'Written by the host only; replaced with joints.',
  }),
  pairs: spec({
    name: 'pairs', label: 'pairs', record: PAIR_RECORD, capacity: ['pairs'], bytes: (c) => c.pairs * 8,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { collision: 'write' }, stability: 'internal', note: 'Not copied on growth.',
  }),
  contactHash: spec({
    name: 'contactHash', label: 'contact hash', capacity: ['contacts'], bytes: (c) => contactHashSize(c.contacts) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { collision: 'atomic' }, stability: 'internal',
  }),
  contacts: spec({
    name: 'contacts', label: 'contacts', record: CONTACT_RECORD, capacity: ['contacts'], bytes: (c) => c.contacts * CONTACT_WORDS * 4,
    usage: 'storage', pingPong: true, replacedOnGrowth: true, access: { host: 'write', collision: 'write', topology: 'read', solve: 'write' }, stability: 'internal',
    note: 'A step writes half `parity` and reads last step\'s from the other; both halves copied on growth.',
  }),
  adjacency: spec({
    name: 'adjacency', label: 'adjacency', capacity: ['bodies', 'joints', 'contacts'], bytes: (c) => (2 * c.bodies + 1 + 2 * (c.joints + c.contacts)) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'Made again whenever any bind group is (joint, contact or statics growth).',
  }),
  adjacencyScan: scan('adjacencyScan', ['scannedBodies'], 'topology', true, 'Over the adjacency counts; made again with the adjacency.'),
  statics: spec({
    name: 'statics', label: 'statics', capacity: ['staticWords'], bytes: (c) => c.staticWords * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read' }, stability: 'internal',
    note: 'u32: large bodies, then (hi, lo, joint slot) per no-collide entry.',
  }),
  pass: spec({
    name: 'pass', label: 'pass constants', capacity: ['passEntries'], bytes: (c) => c.passEntries * PASS_STRIDE,
    usage: 'uniform', pingPong: false, replacedOnGrowth: true, access: { host: 'write', solve: 'read' }, stability: 'internal',
    note: 'One PASS_STRIDE entry per colour plus one per iteration, bound with a dynamic offset.',
  }),
  readStaging: spec({
    name: 'readStaging', label: '', capacity: [], bytes: null,
    usage: 'map-read', pingPong: false, replacedOnGrowth: false, access: { host: 'read' }, stability: 'internal', note: 'One per readback, sized to it, destroyed after.',
  }),
} satisfies Record<string, BufferSpec2D>);
export type SolverBufferName2D = keyof typeof SOLVER_BUFFERS_2D;

export { bufferLabels, bufferUsage };
