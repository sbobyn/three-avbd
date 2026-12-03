// The 3D solver's buffers as data (docs/SOLVER_SPLIT.md §1, §5): one row per buffer GpuSolver3D
// makes, with its GPU label, record layout, the capacities it is sized from, its one size
// formula, usage, ping-pong and growth behaviour, which stages touch it and whether it is a
// stable surface. Pure: no GPU calls (GpuSolver3D.buffers() hands out the live handles). The
// solver and storage-budget.ts both size from these rows, so the byte arithmetic exists once;
// tests/buffer-descriptor.test.ts holds every allocation the solver makes to a row.

import { ARGS_WORDS, COLOR_WG, COUNTER_WORDS, C_CLASHES, C_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PAIRS, C_PREV_CONTACTS, MAX_COLORS, PASS_STRIDE, PHASES } from '../../core/gpu-layout.ts';
import { STANDARD_CONTACT_FEATURE_MASK, STANDARD_SENSOR_BIT } from './sensor-preparation.ts';
import {
  FLAG_FACE_BIAS, FLAG_MASS_PENALTY, FLAG_MATCH_NEAREST, FLAG_REUSE_CONTACTS, FLAG_REUSE_MANIFOLDS, FLAG_SPARSE_COLORS, FLAG_START_AT_REST,
  SDF_ROLLING_BIT, STICK_BIT,
  A_ANGULAR_DAMPING, A_GRAVITY_SCALE, A_LINEAR_DAMPING, BODY_AUX_FLOATS, BODY_FLOATS,
  B_ANGVEL, B_INERTIAL_POS, B_INERTIAL_ROT, B_INITIAL_POS, B_INITIAL_ROT, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL,
  CONTACT_WORDS, C_CLASHING_COLORS, C_MANIFOLDS, C_PREV_MANIFOLDS, C_TAIL_BODIES,
  JOINT_FLOATS, J_C0_ANG, J_C0_LIN, J_LAM_ANG, J_LAM_LIN, J_PEN_ANG, J_PEN_LIN, J_RA, J_RB, J_REST, J_REST_START,
  K_LAM, K_PEN, K_RA, K_RB, MANIFOLD_WORDS, M_GEO, M_IDS, PARAM_WORDS,
} from './layout.ts';

/**
 * What a buffer's size is computed from. `scannedBodies` is the body range the adjacency scan
 * covers: every slot with fixed storage, else the body count when the bindings were last made.
 */
export interface BufferCapacities3D {
  readonly bodies: number;
  readonly joints: number;
  readonly pairs: number;
  readonly contacts: number;
  readonly manifolds: number;
  readonly hullVec4s: number;
  readonly staticWords: number;
  readonly passEntries: number;
  readonly scannedBodies: number;
}
export type CapacityName = keyof BufferCapacities3D;

export interface RecordField {
  /** In 32-bit words from the start of the record. */
  readonly offset: number;
  readonly type: 'f32' | 'u32' | 'i32';
  readonly lanes: number;
}
/** A buffer's repeating record: its stride in 32-bit words and its fields (the WGSL struct's, where there is one). */
export interface RecordLayout {
  readonly words: number;
  readonly fields: Readonly<Record<string, RecordField>>;
}

/**
 * `storage`: STORAGE | COPY_SRC | COPY_DST; `uniform`: UNIFORM | COPY_DST. A `scan` row is a
 * PrefixScan's scratch (core/scan.ts): per level a STORAGE buffer labelled `scan sums <level>`
 * and an unlabelled 16-byte UNIFORM; `bytes` is their sum.
 */
export type BufferUsageKind = 'storage' | 'storage+indirect' | 'uniform' | 'scan' | 'query-resolve' | 'map-read';
export type SolverStage = 'host' | 'collision' | 'topology' | 'solve';
/** `write` may also read; `atomic` is read-modify-write through atomics. */
export type BufferAccess = 'read' | 'write' | 'atomic';

export interface BufferSpec {
  /** Stable id. */
  readonly name: string;
  /** The GPU label, unchanged (tests and the step trace find buffers by it). A ping-pong pair is `<label> 0` and `<label> 1` (bufferLabels). */
  readonly label: string;
  readonly record?: RecordLayout;
  /** The capacities its size depends on; empty for a fixed size. */
  readonly capacity: readonly CapacityName[];
  /** Bytes of one buffer (one half of a ping-pong pair); null when sized per call (read staging). */
  readonly bytes: ((c: BufferCapacities3D) => number) | null;
  readonly usage: BufferUsageKind;
  readonly pingPong: boolean;
  /** Made again (a new GPUBuffer) when a capacity it depends on grows. */
  readonly replacedOnGrowth: boolean;
  readonly access: Readonly<Partial<Record<SolverStage, BufferAccess>>>;
  /** `stable`: kept across releases for passes of your own; `internal`: visible, no promise. */
  readonly stability: 'stable' | 'internal';
  readonly note?: string;
}

const SCAN_BLOCK = 512;
/** Bytes of a PrefixScan's sums and params over n elements (core/scan.ts). */
export function scanBytes(n: number): number {
  let bytes = 0;
  for (let len = n; ; ) {
    const blocks = Math.max(1, Math.ceil(len / SCAN_BLOCK));
    bytes += Math.max(blocks, 4) * 4 + 16;
    if (blocks === 1) return bytes;
    len = blocks;
  }
}

const pow2AtLeast = (n: number): number => 2 ** Math.ceil(Math.log2(Math.max(n, 2)));
/** Spatial-hash cells: a power of two at least twice the bodies. */
export const gridTableSize = (bodies: number): number => pow2AtLeast(2 * bodies);
/** Manifold-hash slots: a power of two at least twice the manifolds (load factor at most 1/2). */
export const manifoldHashSize = (manifolds: number): number => pow2AtLeast(2 * manifolds);
/** Bytes of a body buffer for `bodies` slots (a caller's own must be at least this). */
export const bodyBytes = (bodies: number): number => Math.max(bodies, 1) * BODY_FLOATS * 4;
/** Workgroups of the colour bucketing kernels. */
export const colorGroups = (bodies: number): number => Math.ceil(bodies / COLOR_WG);
/** Timestamps a profiled step writes: a begin and end per phase. */
export const TIMESTAMPS = 2 * PHASES.length;

/** Elements of each of the solver's prefix scans. */
export const scanElements = {
  gridScan: (c: BufferCapacities3D) => gridTableSize(c.bodies) + 1,
  adjacencyScan: (c: BufferCapacities3D) => c.scannedBodies + 1,
  colorScan: (c: BufferCapacities3D) => MAX_COLORS * colorGroups(c.bodies) + 1,
} as const;

const f32 = (offset: number, lanes = 4): RecordField => ({ offset, type: 'f32', lanes });
const u32 = (offset: number, lanes = 1): RecordField => ({ offset, type: 'u32', lanes });
const i32 = (offset: number): RecordField => ({ offset, type: 'i32', lanes: 1 });
const record = (words: number, fields: Record<string, RecordField>): RecordLayout => Object.freeze({ words, fields: Object.freeze(Object.fromEntries(Object.entries(fields).map(([k, v]) => [k, Object.freeze(v)]))) });

/** Body records (struct Body in PRELUDE_3D). */
export const BODY_RECORD = record(BODY_FLOATS, {
  pos: f32(B_POS), rot: f32(B_ROT), initialPos: f32(B_INITIAL_POS), initialRot: f32(B_INITIAL_ROT), size: f32(B_SIZE),
  moment: f32(B_MOMENT), inertialPos: f32(B_INERTIAL_POS), inertialRot: f32(B_INERTIAL_ROT), vel: f32(B_VEL), angVel: f32(B_ANGVEL),
});
/** Joint and spring records (struct Joint). */
export const JOINT_RECORD = record(JOINT_FLOATS, {
  penLin: f32(J_PEN_LIN), penAng: f32(J_PEN_ANG), lamLin: f32(J_LAM_LIN), lamAng: f32(J_LAM_ANG), c0Lin: f32(J_C0_LIN),
  c0Ang: f32(J_C0_ANG), rA: f32(J_RA), rB: f32(J_RB), rest: f32(J_REST), restStart: f32(J_REST_START),
});
/** Per joint slot: type (T_NONE, T_JOINT, T_SPRING), bodyA (-1: the world), bodyB, world-anchor metadata. */
export const JOINT_INFO_RECORD = record(4, { type: i32(0), bodyA: i32(1), bodyB: i32(2), metadata: i32(3) });
/** Contact pairs (struct Manifold): ids = bodyA, bodyB (A > B), first contact, count (low 4 bits) | step << 4; geo = normal B to A, friction. */
export const MANIFOLD_RECORD = record(MANIFOLD_WORDS, { ids: u32(M_IDS, 4), geo: f32(M_GEO) });
/** Contact points (struct Contact), stored consecutively per manifold. */
export const CONTACT_RECORD = record(CONTACT_WORDS, {
  rA: f32(K_RA, 3), key: u32(K_RA + 3), rB: f32(K_RB, 3), c0x: f32(K_RB + 3, 1),
  pen: f32(K_PEN, 3), c0y: f32(K_PEN + 3, 1), lam: f32(K_LAM, 3), c0z: f32(K_LAM + 3, 1),
});
/** The counter block (atomic u32). */
export const COUNTER_RECORD = record(COUNTER_WORDS, {
  pairs: u32(C_PAIRS), contacts: u32(C_CONTACTS), prevContacts: u32(C_PREV_CONTACTS), overflow: u32(C_OVERFLOW),
  clashes: u32(C_CLASHES), numColors: u32(C_NUM_COLORS), manifolds: u32(C_MANIFOLDS), prevManifolds: u32(C_PREV_MANIFOLDS),
  tailBodies: u32(C_TAIL_BODIES), clashingColors: u32(C_CLASHING_COLORS, 2),
});
/** Per body: the collision groups it is in and the groups it collides with. */
export const FILTER_RECORD = record(2, { groups: u32(0), collidesWith: u32(1) });
/** Per body: the private aux record (docs/BODY_AUX_DESIGN.md). */
export const BODY_AUX_RECORD = record(BODY_AUX_FLOATS, { gravityScale: f32(A_GRAVITY_SCALE, 1), linearDamping: f32(A_LINEAR_DAMPING, 1), angularDamping: f32(A_ANGULAR_DAMPING, 1), reserved: f32(3, 1) });
/** Per body: the pose contact reuse compares against (struct RefPose in wgsl-collision.ts). */
export const REF_POSE_RECORD = record(8, { pos: f32(0), rot: f32(4) });
/** Broadphase pairs (bodyA > bodyB). */
export const PAIR_RECORD = record(2, { a: u32(0), b: u32(1) });
/** The Params uniform (struct Params), one for every module. */
export const PARAMS_RECORD = record(PARAM_WORDS, {
  dt: f32(0, 1), gravity: f32(1, 1), betaLin: f32(2, 1), betaAng: f32(3, 1), gamma: f32(4, 1), alpha: f32(5, 1),
  flags: u32(6), bodyCount: u32(7), jointCount: u32(8), colorCap: u32(9), cellSize: f32(10, 1), tableMask: u32(11),
  maxSmallRadius: f32(12, 1), largeCount: u32(13), noCollideCount: u32(14), pairCapacity: u32(15), contactCapacity: u32(16),
  hashMask: u32(17), adjFillOffset: u32(18), adjListOffset: u32(19), gridCursorOffset: u32(20), gridSortedOffset: u32(21),
  gridCellOffset: u32(22), stateBOffset: u32(23), colorHistOffset: u32(24), colorStartOffset: u32(25), colorGroups: u32(26),
  colorBodiesOffset: u32(27), rounds: u32(28), manifoldCapacity: u32(29), step: u32(30), primalLanes: u32(31),
  wind: f32(32), gust: f32(36, 1), contactMargin: f32(37, 1), pad0: f32(38, 1), pad1: f32(39, 1), up: f32(40), fineGrid: f32(44),
});

const spec = (s: BufferSpec): BufferSpec => Object.freeze({ ...s, capacity: Object.freeze([...s.capacity]), access: Object.freeze({ ...s.access }) });
const scan = (name: keyof typeof scanElements, capacity: CapacityName[], stage: SolverStage, replacedOnGrowth: boolean, note: string): BufferSpec =>
  spec({ name, label: 'scan sums', capacity, bytes: (c) => scanBytes(scanElements[name](c)), usage: 'scan', pingPong: false, replacedOnGrowth, access: { [stage]: 'write' }, stability: 'internal', note });

/** Every buffer GpuSolver3D makes, keyed by name, in the order an adaptive solver first makes them (docs/SOLVER_SPLIT.md §1). */
export const SOLVER_BUFFERS_3D = Object.freeze({
  bodies: spec({
    name: 'bodies', label: 'bodies 3d', record: BODY_RECORD, capacity: ['bodies'], bytes: (c) => bodyBytes(c.bodies),
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'write', topology: 'read', solve: 'write' }, stability: 'stable',
    note: 'May be the caller\'s (GpuSolverOptions.bodyBuffer): then not made, and not destroyed, by the solver.',
  }),
  filters: spec({
    name: 'filters', label: 'collision filters', record: FILTER_RECORD, capacity: ['bodies'], bytes: (c) => Math.max(c.bodies, 1) * 8,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read' }, stability: 'stable',
  }),
  bodyAux: spec({
    name: 'bodyAux', label: 'body aux', record: BODY_AUX_RECORD, capacity: ['bodies'], bytes: (c) => Math.max(c.bodies, 1) * BODY_AUX_FLOATS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read', solve: 'read' }, stability: 'internal',
  }),
  grid: spec({
    name: 'grid', label: 'grid 3d', capacity: ['bodies'], bytes: (c) => (2 * gridTableSize(c.bodies) + 1 + 4 * c.bodies) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { collision: 'write' }, stability: 'internal',
    note: 'u32: cell heads and cursors (2 × table + 1), then sorted bodies and their cells (4 per body); offsets in Params.',
  }),
  counters: spec({
    name: 'counters', label: 'counters', record: COUNTER_RECORD, capacity: [], bytes: () => COUNTER_WORDS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'atomic', topology: 'atomic', solve: 'read' }, stability: 'stable',
  }),
  args: spec({
    name: 'args', label: 'indirect args', capacity: [], bytes: () => (ARGS_WORDS + 3) * 4,
    usage: 'storage+indirect', pingPong: false, replacedOnGrowth: false, access: { collision: 'write', topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'Indirect dispatch triples (core/gpu-layout.ts IA_*), written only by the args kernels.',
  }),
  colors: spec({
    name: 'colors', label: 'colours', capacity: ['bodies'], bytes: (c) => (3 * c.bodies + 65 + MAX_COLORS * colorGroups(c.bodies) + 1) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'u32 regions (offsets in Params): colours and state per body, colour starts, histogram, sorted bodies.',
  }),
  params: spec({
    name: 'params', label: 'params 3d', record: PARAMS_RECORD, capacity: [], bytes: () => PARAM_WORDS * 4,
    usage: 'uniform', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read', topology: 'read', solve: 'read' }, stability: 'internal',
  }),
  refs: spec({
    name: 'refs', label: 'reference poses', record: REF_POSE_RECORD, capacity: ['bodies'], bytes: (c) => c.bodies * 32,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { collision: 'write' }, stability: 'internal',
  }),
  hulls: spec({
    name: 'hulls', label: 'hulls', capacity: ['hullVec4s'], bytes: (c) => c.hullVec4s * 16,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read' }, stability: 'stable',
    note: 'vec4 records of variable size, laid out in wgsl-hull.ts; contents copied on growth.',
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
    name: 'joints', label: 'joints 3d', record: JOINT_RECORD, capacity: ['joints'], bytes: (c) => Math.max(c.joints, 1) * JOINT_FLOATS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read', topology: 'read', solve: 'write' }, stability: 'stable',
    note: 'Contents copied on growth.',
  }),
  jointInfo: spec({
    name: 'jointInfo', label: 'joint info', record: JOINT_INFO_RECORD, capacity: ['joints'], bytes: (c) => Math.max(c.joints, 1) * 16,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', topology: 'read', solve: 'read' }, stability: 'stable',
    note: 'Written by the host only; replaced with joints.',
  }),
  pairs: spec({
    name: 'pairs', label: 'pairs', record: PAIR_RECORD, capacity: ['pairs'], bytes: (c) => c.pairs * 8,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { collision: 'write' }, stability: 'internal', note: 'Not copied on growth.',
  }),
  manifoldHash: spec({
    name: 'manifoldHash', label: 'manifold hash', capacity: ['manifolds'], bytes: (c) => manifoldHashSize(c.manifolds) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { collision: 'atomic' }, stability: 'internal',
  }),
  contacts: spec({
    name: 'contacts', label: 'contacts 3d', record: CONTACT_RECORD, capacity: ['contacts'], bytes: (c) => c.contacts * CONTACT_WORDS * 4,
    usage: 'storage', pingPong: true, replacedOnGrowth: true, access: { host: 'write', collision: 'write', topology: 'read', solve: 'write' }, stability: 'stable',
    note: 'A step writes half `parity` and reads last step\'s from the other; both halves copied on growth.',
  }),
  manifolds: spec({
    name: 'manifolds', label: 'manifolds 3d', record: MANIFOLD_RECORD, capacity: ['manifolds'], bytes: (c) => c.manifolds * MANIFOLD_WORDS * 4,
    usage: 'storage', pingPong: true, replacedOnGrowth: true, access: { host: 'write', collision: 'write', topology: 'read', solve: 'read' }, stability: 'stable',
    note: 'Ping-pong with contacts; both halves copied on growth.',
  }),
  adjacency: spec({
    name: 'adjacency', label: 'adjacency', capacity: ['bodies', 'joints', 'manifolds'], bytes: (c) => (2 * c.bodies + 1 + 2 * (c.joints + c.manifolds)) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'Made again whenever any bind group is (joint, contact, hull or statics growth).',
  }),
  adjacencyScan: scan('adjacencyScan', ['scannedBodies'], 'topology', true, 'Over the adjacency counts; made again with the adjacency.'),
  statics: spec({
    name: 'statics', label: 'statics', capacity: ['staticWords'], bytes: (c) => c.staticWords * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read' }, stability: 'internal',
    note: 'u32: large bodies, then (hi, lo, joint slot) per no-collide entry. Fixed storage makes it once at its most.',
  }),
  pass: spec({
    name: 'pass', label: 'pass constants', capacity: ['passEntries'], bytes: (c) => c.passEntries * PASS_STRIDE,
    usage: 'uniform', pingPong: false, replacedOnGrowth: true, access: { host: 'write', solve: 'read' }, stability: 'internal',
    note: 'One PASS_STRIDE entry per colour plus one, bound with a dynamic offset.',
  }),
  readStaging: spec({
    name: 'readStaging', label: '', capacity: [], bytes: null,
    usage: 'map-read', pingPong: false, replacedOnGrowth: false, access: { host: 'read' }, stability: 'internal', note: 'One per readback, sized to it, destroyed after.',
  }),
} satisfies Record<string, BufferSpec>);
export type SolverBufferName3D = keyof typeof SOLVER_BUFFERS_3D;

/** The GPU labels a row's buffers carry: a ping-pong pair's halves are `<label> 0` and `<label> 1`. */
export function bufferLabels(s: BufferSpec): string[] {
  return s.pingPong ? [`${s.label} 0`, `${s.label} 1`] : [s.label];
}

/** GPUBufferUsage flags of a row (null for scan scratch, whose levels differ). Evaluated lazily: under Node the WebGPU globals appear only once a device module loads. */
export function bufferUsage(usage: BufferUsageKind): number | null {
  const U = GPUBufferUsage;
  switch (usage) {
    case 'storage': return U.STORAGE | U.COPY_SRC | U.COPY_DST;
    case 'storage+indirect': return U.STORAGE | U.COPY_SRC | U.COPY_DST | U.INDIRECT;
    case 'uniform': return U.UNIFORM | U.COPY_DST;
    case 'query-resolve': return U.QUERY_RESOLVE | U.COPY_SRC;
    case 'map-read': return U.MAP_READ | U.COPY_DST;
    case 'scan': return null;
  }
}

/** Version of the descriptor's shape and of GpuSolver3D.buffers(): bumped when a stable row, record field or bit changes meaning. */
export const BUFFER_DESCRIPTOR_VERSION = 1;

/** The two halves of a ping-pong pair as the last submitted step left them. */
export interface PingPong {
  /** What the step wrote: the next step's warm-start source. */
  readonly written: GPUBuffer;
  /** What the step read (the step before's contacts); the next step overwrites it. */
  readonly previous: GPUBuffer;
}

/**
 * GpuSolver3D.buffers(): the stable buffers the last submitted step used, for passes of your own
 * between steps. Records are SOLVER_BUFFERS_3D's. Rebuild bind groups over them when `generation`
 * changes (a listed buffer was replaced as it grew), and pick the contact half each step.
 */
export interface SolverBuffers3D {
  readonly version: number;
  /** Steps submitted (0 before the first). */
  readonly step: number;
  /** Increases by one each time any buffer below is replaced, and only then. */
  readonly generation: number;
  readonly bodies: GPUBuffer;
  readonly joints: GPUBuffer;
  readonly jointInfo: GPUBuffer;
  readonly counters: GPUBuffer;
  readonly contacts: PingPong;
  readonly manifolds: PingPong;
  readonly hulls: GPUBuffer;
  readonly filters: GPUBuffer;
  readonly capacities: BufferCapacities3D;
}

/** Bits of one u32 word that callers and later changes must not reuse silently. */
export interface BitField {
  readonly name: string;
  readonly mask: number;
  readonly note: string;
}
const bits = (list: BitField[]): readonly BitField[] => Object.freeze(list.map((b) => Object.freeze(b)));

/**
 * The Params flag word (PARAMS_RECORD.fields.flags) as used on main, 2026-12-03 (layout.ts FLAG_*):
 * bits 0-6. A new flag takes the lowest free bit and is listed here. Nothing is reserved for
 * unmerged work: draft PR #70 (STE-3649) proposes bit 7 (FLAG_DEEPEST_BOX_WITNESS = 128), and
 * whichever change lands second must move to the next free bit.
 */
export const PARAMS_FLAG_BITS_3D = Object.freeze({
  word: PARAMS_RECORD.fields.flags.offset,
  bits: bits([
    { name: 'matchNearest', mask: FLAG_MATCH_NEAREST, note: 'Match contacts to last step\'s by nearest point.' },
    { name: 'faceBias', mask: FLAG_FACE_BIAS, note: 'Prefer face axes over edge axes.' },
    { name: 'reuseContacts', mask: FLAG_REUSE_CONTACTS, note: 'Keep a still pair\'s contact points.' },
    { name: 'startAtRest', mask: FLAG_START_AT_REST, note: 'Slow bodies start iterating from the step-start pose.' },
    { name: 'massPenalty', mask: FLAG_MASS_PENALTY, note: 'Normal penalty starts at the lighter body\'s m/dt².' },
    { name: 'sparseColors', mask: FLAG_SPARSE_COLORS, note: 'Colours from SPARSE_COLOR_START run as one sparse tail.' },
    { name: 'reuseManifolds', mask: FLAG_REUSE_MANIFOLDS, note: 'This step reuses last step\'s manifolds instead of detecting.' },
  ]),
});

/**
 * The contact key word (CONTACT_RECORD.fields.key) as used on main, 2026-12-03. Built-in
 * narrowphase features use bits 0-25: the axis kind in bits 24-25 (face of A, face of B, edge;
 * 3 << 24 is every sphere contact), the reference face or axis in 16-23, and incident face, axis
 * or edge indices in 0-15. SDF point ids are another namespace: bits 0-28, vertex and support
 * contacts also 27 and 30 (layout.ts). Draft PR #70 (STE-3649) proposes a feature-key bit at
 * 128 (bit 7, inside the built-in incident-index byte); nothing is reserved for it here.
 */
export const CONTACT_KEY_BITS_3D = bits([
  { name: 'feature', mask: STANDARD_CONTACT_FEATURE_MASK, note: 'Built-in feature id (bits 0-25).' },
  { name: 'standardSensor', mask: STANDARD_SENSOR_BIT, note: 'Built-in contacts only, with native sensors or sensorProof on; an SDF id bit otherwise.' },
  { name: 'sdfRolling', mask: SDF_ROLLING_BIT, note: 'SDF contact on a rolling analytic body; built-in features never set it.' },
  { name: 'stick', mask: STICK_BIT, note: 'Static friction held last step.' },
]);
