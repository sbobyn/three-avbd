// Buffer layout and WGSL shared by the 2D and 3D GPU pipelines: counters, indirect-argument
// slots, colouring constants and the step phases. Each dimension's layout.ts adds its own
// records and prelude. Infinity is never stored on the GPU: unbounded values are ±BIG and a
// row is hard when its stiffness is >= HARD.

export const WORKGROUP_SIZE = 64;
/** Bodies per workgroup in the colour bucketing kernels (one histogram per workgroup). */
export const COLOR_WG = 256;
export const BIG = 3.0e38;

export const MAX_COLORS = 64;
export const NO_COLOR = 255;

// Counter words (atomic u32)
export const C_PAIRS = 0;
export const C_CONTACTS = 1;
export const C_PREV_CONTACTS = 2;
export const C_OVERFLOW = 3; // bit 0: pairs dropped, bit 1: contacts dropped
export const C_CLASHES = 4;
export const C_NUM_COLORS = 5;
export const COUNTER_WORDS = 16;

// Indirect dispatch argument triples (u32 x, y, z) in the args buffer. That buffer is written
// only by the args module, never bound by a kernel dispatched from it: WebGPU forbids a
// buffer being both the indirect source and a writable binding of the same dispatch.
export const IA_PAIRS = 0;
export const IA_CONTACTS = 3;
export const IA_PREV = 6;
export const IA_CONSTRAINTS = 9; // joints + contacts (the dual pass)
export const IA_COLOR = 12; // + 3 * colour
export const ARGS_WORDS = IA_COLOR + 3 * MAX_COLORS;

/** Bytes per per-dispatch uniform entry (dynamic offset alignment). */
export const PASS_STRIDE = 256;

/**
 * WGSL shared by the 2D and 3D pipelines: counters, indirect-argument slots, colouring and
 * hashing constants. Each dimension's prelude starts with it and adds its own structs.
 */
/** Constraint slot types (the joint info's first word): none (released or unused), a joint, a spring. */
export const T_NONE = 0;

export const CORE_WGSL = /* wgsl */ `
const T_NONE = ${T_NONE};

const MAX_COLORS = ${MAX_COLORS}u;
const NO_COLOR = ${NO_COLOR}u;
const PENDING = 256u;

const C_PAIRS = ${C_PAIRS}u;
const C_CONTACTS = ${C_CONTACTS}u;
const C_PREV_CONTACTS = ${C_PREV_CONTACTS}u;
const C_OVERFLOW = ${C_OVERFLOW}u;
const C_CLASHES = ${C_CLASHES}u;
const C_NUM_COLORS = ${C_NUM_COLORS}u;

const IA_PAIRS = ${IA_PAIRS}u;
const IA_CONTACTS = ${IA_CONTACTS}u;
const IA_PREV = ${IA_PREV}u;
const IA_CONSTRAINTS = ${IA_CONSTRAINTS}u;
const IA_COLOR = ${IA_COLOR}u;

const WG = ${WORKGROUP_SIZE}u;
const COLOR_WG = ${COLOR_WG}u;

const BIG = 3e38;
const HARD = 1e30;

fn groupsFor(n: u32) -> u32 {
  return (n + WG - 1u) / WG;
}

/** lowbias32 integer hash (same as the CPU colouring priorities). */
fn hash32(v: u32) -> u32 {
  var x = v;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
`;

/**
 * Writes the indirect dispatch arguments from the counters and colour counts. Works with
 * either dimension's prelude (it only reads the shared Params fields). The per-step
 * constraint records after the joints (IA_CONTACTS, and with the joints IA_CONSTRAINTS) and
 * last step's records (IA_PREV) are contacts by default; 3D passes its contact pairs.
 */
export const makeArgsWGSL = (
  prelude: string,
  items: {
    counter: string;
    prevCounter: string;
    capacity: string;
    /** WGSL defining fn colorThreads(bodies: u32) -> u32, when a colour's primal runs several threads per body. */
    colorThreads?: string;
    /** Optional dimension-specific colour argument writer. */
    colors?: string;
  } = { counter: 'C_CONTACTS', prevCounter: 'C_PREV_CONTACTS', capacity: 'params.contactCapacity' },
): string => /* wgsl */ `
${prelude}
${items.colorThreads ?? 'fn colorThreads(bodies: u32) -> u32 { return bodies; }'}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> counters: array<u32>;
@group(0) @binding(2) var<storage, read> color: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: array<u32>;

fn setArgs(at: u32, count: u32) {
  args[at] = groupsFor(count);
  args[at + 1u] = 1u;
  args[at + 2u] = 1u;
}

@compute @workgroup_size(1)
fn argsPrev() {
  setArgs(IA_PREV, counters[${items.prevCounter}]);
}

@compute @workgroup_size(1)
fn argsPairs() {
  setArgs(IA_PAIRS, min(counters[C_PAIRS], params.pairCapacity));
}

@compute @workgroup_size(1)
fn argsContacts() {
  let items = min(counters[${items.counter}], ${items.capacity});
  setArgs(IA_CONTACTS, items);
  setArgs(IA_CONSTRAINTS, params.jointCount + items);
}

@compute @workgroup_size(64)
fn argsColors(@builtin(local_invocation_id) lid: vec3u) {
  let c = lid.x;
  ${items.colors ?? 'setArgs(IA_COLOR + 3u * c, colorThreads(color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c]));'}
}
`;

/** The step's phases, each encoded as its own compute pass (so each can be timestamped). */
export const PHASES = ['collision', 'adjacency', 'coloring', 'solve'] as const;
export type Phase = (typeof PHASES)[number];

/** GPU milliseconds per phase, and from the first phase's start to the last one's end. */
export type StepProfile = Record<Phase, number> & { total: number };

export interface GpuCounters {
  pairs: number;
  contacts: number;
  overflow: number;
  clashes: number;
  colors: number;
}
