// World snapshots (STE-3347, docs/API.md "Save and restore"): the format World.save returns and
// World.restore takes, its checks, and a binary encoding for files and Blobs. Pure: no GPU, no
// Three.js. A snapshot is plain data that structuredClone copies: a JSON-safe header and named
// byte sections (Uint8Array).

import type { SolverSnapshotState } from '../avbd3d/gpu/solver.ts';

/** The snapshot format's name, in every snapshot and at the start of its binary encoding. */
export const SNAPSHOT_FORMAT = 'three-avbd/world-snapshot';
/**
 * The one version this build reads and writes. Any other is refused (no migration). 2 (2026-12-04): a
 * section may hold only parts of its buffer (`ranges`); 1 held every buffer whole (never shipped).
 */
export const SNAPSHOT_VERSION = 2;

/** A snapshot this build cannot use: unknown format or version, truncated, malformed, or saved from a different World. */
export class WorldSnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WorldSnapshotError';
  }
}

/** @internal A joint's CPU side as of the save: held or broken, its last readback, its motor. */
export interface JointSnapshot {
  state: 'held' | 'broken';
  pull: number;
  torque: number;
  bent: number;
  hinge: { angle: number; angularVelocity: number; atLimit: boolean; motorTorque: number };
  swingTwist: { swing: number; twist: number; atLimit: boolean };
  /** A slider's (STE-3339, 2026-12-29; new in version 2's header, no bump: older snapshots hold no slider). */
  slider?: { position: number; velocity: number; atLimit: boolean; motorForce: number };
  /** Its motor; a position motor (STE-3338, 2026-12-04) is new in version 2's header, no bump: older snapshots hold none. */
  motor: { type: 'velocity'; speed: number; maxTorque: number } | { type: 'position'; targetAngle: number; maxTorque: number; stiffness?: number; damping?: number } | { type: 'velocity'; speed: number; maxForce: number } | { type: 'position'; targetPosition: number; maxForce: number; stiffness?: number; damping?: number } | null;
}

/** @internal The World's part: what steps, commands since the build, and readbacks change on the host. */
export interface WorldSnapshotState {
  steps: number;
  owed: number;
  dropped: number;
  maxSubsteps: number;
  readbackEvery: number;
  adaptSoon: boolean;
  /**
   * The saved World's `clashFallback` (recorded since 2026-12-06, STE-3768; absent: saved before that, when the default
   * was 'serial'). Not checked at restore, as the other options fixed at construction that are outside the
   * fingerprint (`stepStartArms`, `stickByForce`): the restored World continues with its own setting.
   */
  clashFallback?: 'serial' | 'parallel';
  storageStats: unknown;
  /** The solver's parameters (gravity, dt, iterations, wind and the rest): restored, not compared. */
  params: Record<string, unknown>;
  sleepStep: number;
  sleepCounts: unknown;
  /** Placement ordinals (Joint.placed) of the joints a readback saw break. */
  broken: number[];
  /** Held joints: placement ordinal, solver slot, CPU side. */
  joints: { placed: number; slot: number; observed: JointSnapshot }[];
  /** World joints: solver slot and the anchor they hold now. */
  worldJoints: { slot: number; anchorWorld: [number, number, number] }[];
  /** Slots of bodies not yet stepped since enabled or reset (their contacts start afresh). */
  cold: number[];
  /** Disabled bodies' last observed state, by slot. */
  frozen: { slot: number; state: unknown }[];
  /**
   * The geometry buffer's records in use (hulls, static meshes, heightfields, compounds), by
   * reference: their byte length and hash. A World built the same way uploads the same bytes; restore
   * reads its own back and compares.
   */
  geometry: { bytes: number; hash: string };
  /** Kinematic targets' host side (null: maxTargets 0): poses, what the next step writes, which hold still. */
  targets: TargetsSnapshot | null;
  /** Standing forces and queued impulses, by slot, in the order they were first set (Body.applyForce, applyImpulse). */
  pushes: { forces: PushSnapshot[]; impulses: PushSnapshot[] };
  /** Body.moveTo: queued since the last step, and sliding (steps left), by slot. */
  moves: { slot: number; position: number[]; rotation: number[] | null }[];
  sliding: { slot: number; left: number; position: number[]; rotation: number[] | null }[];
  /** Contact reporting's host side (null: no contact watch); its buffers are the contactWatch* sections. */
  contacts: ContactsSnapshot | null;
}

/** @internal One body's pushes (push.ts Pushes). */
export interface PushSnapshot { slot: number; lin: number[]; offLin: number[]; moment: number[] }

/** @internal The contact watch's size and parity, the World's event counters and the removed bodies events may still name. */
export interface ContactsSnapshot {
  pairs: number;
  capacity: number;
  flip: number;
  live: boolean;
  overflows: number;
  dropped: number;
  growTo: number;
  /** Removed bodies kept for events: lifetime ID and the step each was removed at. */
  retired: [number, number][];
  /** Slot of each retained identity in the same order. Absent in older version 2 snapshots. */
  retiredSlots?: number[];
}

/** @internal Targets as the next step's writeTargetPoses finds them (World.addTarget, addTargets). */
export interface TargetsSnapshot {
  /** Targets outside groups, by record index: the pose set last, the pose last written, and what is queued. */
  singles: { index: number; pose: number[]; stepped: number[]; framed: boolean; settle: boolean; write: boolean | null; placement: number[] | null }[];
  /** Groups, by first record. */
  groups: { first: number; poses: number[]; written: number[]; placement: number[] | null; dirty: boolean; teleport: boolean; framed: boolean; settle: boolean }[];
}

export interface SnapshotSection {
  name: string;
  bytes: number;
  ranges?: [number, number][];
}

export interface WorldSnapshotHeader {
  /** A hash of the World's structure: options, every slot's body and every joint (see World.restore). */
  fingerprint: string;
  /** Counts, for the error a mismatched World gets. */
  structure: { slots: number; bodies: number; joints: number; maxBodies: number };
  /** @internal */
  world: WorldSnapshotState;
  /** @internal */
  solver: SolverSnapshotState;
  /**
   * Every section's name and byte length, in order. `ranges`: the section holds only these parts of
   * its buffer (byte offset, byte length), one after another; the rest is never read (absent: all of it).
   */
  sections: SnapshotSection[];
}

/**
 * A saved World (World.save): restore it into a World built the same way (World.restore). Plain
 * data: structuredClone and postMessage copy it; encodeSnapshot / decodeSnapshot turn it into one
 * byte array (a file, a Blob) and back.
 */
export interface WorldSnapshot {
  format: typeof SNAPSHOT_FORMAT;
  version: number;
  header: WorldSnapshotHeader;
  sections: Record<string, Uint8Array>;
}

const MAGIC = 'AVBDSNAP';

/**
 * JSON keeps no ±Infinity or NaN (a joint's breakForce, a hinge's limits), and reads -0 (an up
 * axis's) as 0: those are written as {"$number": "Infinity"}, "-0" and so on.
 */
const replacer = (_key: string, v: unknown) => (typeof v === 'number' && (!Number.isFinite(v) || Object.is(v, -0)) ? { $number: Object.is(v, -0) ? '-0' : String(v) } : v);
const reviver = (_key: string, v: unknown) => {
  if (v && typeof v === 'object' && !Array.isArray(v)) {
    const keys = Object.keys(v);
    const n = (v as { $number?: unknown }).$number;
    if (keys.length === 1 && (n === 'Infinity' || n === '-Infinity' || n === 'NaN' || n === '-0')) return Number(n);
  }
  return v;
};

/** Check a snapshot's format, version, header and sections (their names and sizes), before anything else. */
export function checkSnapshot(value: unknown): WorldSnapshot {
  const fail = (why: string): never => {
    throw new WorldSnapshotError(`World snapshot: ${why}`);
  };
  if (value === null || typeof value !== 'object') fail('not an object');
  const s = value as Partial<WorldSnapshot>;
  if (s.format !== SNAPSHOT_FORMAT) fail(`format is ${JSON.stringify(s.format)}, not ${SNAPSHOT_FORMAT}`);
  if (s.version !== SNAPSHOT_VERSION) fail(`version ${String(s.version)} is not supported (this build reads version ${SNAPSHOT_VERSION} only; there is no migration)`);
  const h = s.header;
  if (!h || typeof h !== 'object' || typeof h.fingerprint !== 'string' || !h.world || !h.solver || !Array.isArray(h.sections) || !h.structure) fail('header missing or malformed');
  if (!s.sections || typeof s.sections !== 'object') fail('sections missing');
  const names = new Set<string>();
  for (const entry of h!.sections) {
    if (!entry || typeof entry.name !== 'string' || !Number.isSafeInteger(entry.bytes) || entry.bytes < 0) fail('a section entry is malformed');
    if (names.has(entry.name)) fail(`section ${entry.name} is listed twice`);
    names.add(entry.name);
    if (entry.ranges !== undefined) {
      if (!Array.isArray(entry.ranges)) fail(`section ${entry.name}'s ranges are malformed`);
      let end = 0, total = 0;
      for (const r of entry.ranges) {
        if (!Array.isArray(r) || r.length !== 2 || !r.every((v) => Number.isSafeInteger(v) && v >= 0 && v % 4 === 0) || r[0] < end) fail(`section ${entry.name}'s ranges are malformed (4-byte aligned, in order, not overlapping)`);
        end = r[0] + r[1];
        total += r[1];
      }
      if (total !== entry.bytes) fail(`section ${entry.name}'s ranges hold ${total} bytes, not ${entry.bytes}`);
    }
    const bytes = s.sections![entry.name];
    if (!(bytes instanceof Uint8Array)) fail(`section ${entry.name} is missing or not a Uint8Array`);
    if (bytes!.byteLength !== entry.bytes) fail(`section ${entry.name} holds ${bytes!.byteLength} bytes, not the ${entry.bytes} its header lists (truncated or altered)`);
  }
  for (const name of Object.keys(s.sections!)) if (!names.has(name)) fail(`section ${name} is not in the header`);
  return s as WorldSnapshot;
}

/**
 * One byte array: "AVBDSNAP", the version (u32), the header's length (u32), the header (format,
 * version and header, as UTF-8 JSON, padded to 4 bytes), then each section in header order, each
 * padded to 4 bytes. Little-endian.
 */
export function encodeSnapshot(snapshot: WorldSnapshot): Uint8Array<ArrayBuffer> {
  const s = checkSnapshot(snapshot);
  const json = new TextEncoder().encode(JSON.stringify({ format: s.format, version: s.version, header: s.header }, replacer));
  const pad = (n: number) => (n + 3) & ~3;
  let total = 16 + pad(json.byteLength);
  for (const { bytes } of s.header.sections) total += pad(bytes);
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set(new TextEncoder().encode(MAGIC), 0);
  view.setUint32(8, s.version, true);
  view.setUint32(12, json.byteLength, true);
  out.set(json, 16);
  let at = 16 + pad(json.byteLength);
  for (const { name, bytes } of s.header.sections) {
    out.set(s.sections[name], at);
    at += pad(bytes);
  }
  return out;
}

/** encodeSnapshot's bytes back into a snapshot (checked as checkSnapshot checks it). The sections are copies. */
export function decodeSnapshot(data: ArrayBuffer | ArrayBufferView): WorldSnapshot {
  const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const fail = (why: string): never => {
    throw new WorldSnapshotError(`World snapshot bytes: ${why}`);
  };
  if (bytes.byteLength < 16 || new TextDecoder().decode(bytes.subarray(0, 8)) !== MAGIC) fail('not a three-avbd World snapshot (no AVBDSNAP header)');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(8, true);
  if (version !== SNAPSHOT_VERSION) fail(`version ${version} is not supported (this build reads version ${SNAPSHOT_VERSION} only; there is no migration)`);
  const length = view.getUint32(12, true);
  if (16 + length > bytes.byteLength) fail(`truncated: the header needs ${length} bytes, ${bytes.byteLength - 16} follow`);
  let parsed: Partial<WorldSnapshot>;
  try {
    parsed = JSON.parse(new TextDecoder().decode(bytes.subarray(16, 16 + length)), reviver) as Partial<WorldSnapshot>;
  } catch {
    return fail('the header is not valid JSON');
  }
  const pad = (n: number) => (n + 3) & ~3;
  const list = parsed.header?.sections;
  if (!Array.isArray(list)) fail('the header lists no sections');
  let at = 16 + pad(length);
  const sections: Record<string, Uint8Array> = {};
  for (const entry of list!) {
    const n = entry?.bytes;
    if (typeof entry?.name !== 'string' || !Number.isSafeInteger(n) || n < 0) fail('a section entry is malformed');
    if (at + n > bytes.byteLength) fail(`truncated: section ${entry.name} needs ${n} bytes at ${at}, the data ends at ${bytes.byteLength}`);
    sections[entry.name] = bytes.slice(at, at + n);
    at += pad(n);
  }
  if (at !== bytes.byteLength) fail(`${bytes.byteLength - at} bytes past the last section`);
  return checkSnapshot({ ...parsed, sections });
}

/**
 * @internal A 64-bit FNV-1a hash (two 32-bit lanes) over strings fed in turn: the structure
 * fingerprint. Not cryptographic; it tells a World built differently from the saved one.
 */
export class Fingerprint {
  private a = 0x811c9dc5;
  private b = 0xcbf29ce4;
  add(text: string): this {
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      this.a = Math.imul(this.a ^ c, 0x01000193) >>> 0;
      this.b = Math.imul(this.b ^ c ^ (i & 0xff), 0x01000193) >>> 0;
    }
    this.a = Math.imul(this.a ^ 0x1f, 0x01000193) >>> 0;
    return this;
  }
  /** Raw words (numbers' bits: a Float64Array's buffer), cheaper than their text for many bodies. */
  addWords(words: Uint32Array): this {
    let a = this.a, b = this.b;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      a = Math.imul(a ^ w, 0x01000193) >>> 0;
      b = Math.imul(b ^ (w >>> 16) ^ (w << 16), 0x01000193) >>> 0;
    }
    this.a = Math.imul(a ^ 0x1e, 0x01000193) >>> 0;
    this.b = b;
    return this;
  }
  digest(): string {
    return this.a.toString(16).padStart(8, '0') + this.b.toString(16).padStart(8, '0');
  }
}
