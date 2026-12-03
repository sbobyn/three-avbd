// The dimension-neutral part of the solvers' buffer descriptors (docs/SOLVER_SPLIT.md §1, §5): the
// row type, record helpers and label, usage and scan-size functions that the 2D and 3D descriptor
// tables (avbd2d/gpu and avbd3d/gpu buffer-descriptor.ts) share. Each dimension's table, its
// capacities and its size formulas stay in its own file. Pure: no GPU calls.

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

/** One buffer a solver makes; `C` are the capacities its size is computed from, `N` their names. */
export interface BufferSpec<C, N extends string = string> {
  /** Stable id. */
  readonly name: string;
  /** The GPU label, unchanged (tests and the step trace find buffers by it). A ping-pong pair is `<label> 0` and `<label> 1` (bufferLabels). */
  readonly label: string;
  readonly record?: RecordLayout;
  /** The capacities its size depends on; empty for a fixed size. */
  readonly capacity: readonly N[];
  /** Bytes of one buffer (one half of a ping-pong pair); null when sized per call (read staging). */
  readonly bytes: ((c: C) => number) | null;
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

export const pow2AtLeast = (n: number): number => 2 ** Math.ceil(Math.log2(Math.max(n, 2)));

export const f32 = (offset: number, lanes = 4): RecordField => ({ offset, type: 'f32', lanes });
export const u32 = (offset: number, lanes = 1): RecordField => ({ offset, type: 'u32', lanes });
export const i32 = (offset: number): RecordField => ({ offset, type: 'i32', lanes: 1 });
export const record = (words: number, fields: Record<string, RecordField>): RecordLayout => Object.freeze({ words, fields: Object.freeze(Object.fromEntries(Object.entries(fields).map(([k, v]) => [k, Object.freeze(v)]))) });

/** The GPU labels a row's buffers carry: a ping-pong pair's halves are `<label> 0` and `<label> 1`. */
export function bufferLabels(s: { label: string; pingPong: boolean }): string[] {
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
