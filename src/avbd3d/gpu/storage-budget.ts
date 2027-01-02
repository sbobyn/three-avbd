// Fixed retained-storage plans: exact capacities for every buffer the standard solver and the
// World's helpers keep, worked out (and checked against the device's negotiated limits) before
// anything is allocated. A fixed World never grows them; work past a capacity is refused with a
// StorageCapacityError (topology) or dropped and counted (contacts, pairs, events) instead.
// Pure: no GPU calls, so the arithmetic is tested on the CPU. Fixed means bounded retained
// physics storage, not zero allocation: reads, rays, JS handles and renderer resources still
// allocate per call, and driver overhead is not included.

import { MAX_COLORS, PASS_STRIDE, WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { PARAM_WORDS } from './layout.ts';
import { colorGroups, gridTableSize, manifoldHashSize, SOLVER_BUFFERS_3D, type BufferCapacities3D, type SolverBufferName3D } from './buffer-descriptor.ts';
// (Defined with the descriptor's size formulas; exported here as before)
export { scanBytes } from './buffer-descriptor.ts';

/** How a World's solver storage behaves: grows on demand (the default), or fixed at creation. */
export type WorldStorageOptions =
  | { growth: 'adaptive'; perBody?: AdaptiveStoragePerBody }
  | (FixedStorageCounts & GeometryStorageSize);

/**
 * Adaptive storage's starting pair, manifold and contact capacities per body slot (maxBodies, plus
 * maxParticles), used where they exceed the defaults (STORAGE_FLOORS.perBody, and the 4096/8192
 * minimums); manifolds are capped at the pairs. Opt-in (STE-3699): storage still grows from readbacks
 * past it, but a pour that would outgrow the defaults between readbacks is not held while they grow.
 * `staged` (2026-12-04, STE-3702): geometry manifolds staged a step (static meshes, heightfields, compounds), from the
 * first step that stages any; the default is 1.5 a body in use. Absent, the World allocates as before.
 */
export type AdaptiveStoragePerBody = { pairs?: number; manifolds?: number; contacts?: number; staged?: number };

/** The geometry buffer's size in vec4s (the hull buffer, docs/WORLD_COLLIDERS_DESIGN.md §4.2) under either of its names; one of the two, not both. */
export type GeometryStorageSize =
  | { /** Hull geometry storage in vec4s (at least 4096). */ hullVec4s: number; geometryVec4s?: undefined }
  | { /** The same, under its new name (at least 4096): one buffer holds hulls and, later, meshes, heightfields and compounds. */ geometryVec4s: number; hullVec4s?: undefined };

type FixedStorageCounts = {
      growth: 'fixed';
      /** Broadphase pairs per step (at least max(4096, 4 × maxBodies)). */
      pairs: number;
      /** Contact points per step (at least max(8192, 4 × maxBodies)). */
      contacts: number;
      /** Touching pairs per step (at least max(4096, maxBodies), at most `pairs`). */
      manifolds: number;
      /** Joint and spring slots, placed and pending together (at least 256). */
      joints: number;
      /** Reserve and prewarm per-pair normal force reporting. Off by default. */
      contactForces?: boolean;
    };

export type StorageResource = 'bodies' | 'pairs' | 'contacts' | 'manifolds' | 'joints' | 'hullVec4s' | 'geometryVec4s' | 'statics' | 'watchPairs' | 'watchEvents' | 'buffer' | 'binding' | 'dispatch' | 'alignment' | 'hullOffset' | 'geometryOffset';

/** A fixed World was asked to hold more than its plan (it is left as it was). */
export class StorageCapacityError extends Error {
  readonly resource: StorageResource;
  readonly requested: number;
  readonly capacity: number;
  constructor(resource: StorageResource, requested: number, capacity: number) {
    super(`Fixed storage: ${resource} needs ${requested}, capacity is ${capacity}`);
    this.name = 'StorageCapacityError';
    this.resource = resource; this.requested = requested; this.capacity = capacity;
  }
}

/** A fixed plan is invalid, below a policy floor, or past what the device's limits allow. */
export class StorageLimitError extends Error {
  readonly resource: StorageResource;
  readonly requested: number;
  readonly limit: number;
  constructor(resource: StorageResource, requested: number, limit: number, detail = '') {
    super(`Fixed storage plan: ${resource} ${requested} exceeds limit ${limit}${detail ? ` (${detail})` : ''}`);
    this.name = 'StorageLimitError';
    this.resource = resource; this.requested = requested; this.limit = limit;
  }
}

/** P1 policy floors: the adaptive solver's own startup minimums, not numerical necessities. */
export const STORAGE_FLOORS = Object.freeze({ pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096, perBody: { pairs: 4, contacts: 4, manifolds: 1 } });
/** Retired identities kept per body slot for late contact events (identity.ts RetiredBodies). */
export const RETIRED_PER_SLOT = 8;
const SCAN_BLOCK = 512;
/** Hull header offsets travel in an f32 (SHAPE_HULL + offset), exact below 2^24. */
const HULL_OFFSET_LIMIT = 2 ** 24 - 8;

/** The limits a plan is checked against: the device's negotiated ones (never the adapter's). */
export type StorageLimits = Pick<GPUSupportedLimits, 'maxBufferSize' | 'maxStorageBufferBindingSize' | 'maxComputeWorkgroupsPerDimension' | 'minUniformBufferOffsetAlignment' | 'maxUniformBufferBindingSize'>;

/** A resolved fixed plan: exactly what was asked, plus every derived capacity and byte size. */
export interface FixedStoragePlan {
  readonly growth: 'fixed';
  readonly bodies: number;
  readonly pairs: number;
  readonly contacts: number;
  readonly manifolds: number;
  readonly joints: number;
  readonly hullVec4s: number;
  /** The same count, under the geometry buffer's name (an alias of hullVec4s). */
  readonly geometryVec4s: number;
  /** Contact-event pair sets (maxContactPairs) and events between reads (maxContactEvents). */
  readonly watchPairs: number;
  readonly watchEvents: number;
  /** The watch has storage for per-pair contact force samples. */
  readonly contactForces: boolean;
  /** Derived: hash slots per contact set, pow2ceil(max(64, 2 × watchPairs)). */
  readonly watchSlots: number;
  readonly retiredPerSlot: number;
  /** Colours allocated (the scheduling cap adapts within these). */
  readonly colors: number;
  /** Pass-constant entries (one per colour, plus one). */
  readonly passEntries: number;
  /** Statics/no-collide words: up to every body as a large body, plus one triple per joint. */
  readonly staticWords: number;
  /** Derived spatial-hash and manifold-hash sizes. */
  readonly gridTable: number;
  readonly manifoldHash: number;
  /** Bytes per retained buffer (scan buffers summed per scan). */
  readonly buffers: Readonly<Record<string, number>>;
  /** Their sum: retained GPU buffer bytes, excluding driver overhead, renderer meshes and staging. */
  readonly totalBytes: number;
}

/** Contact-watch hash slots for `pairs` (contacts.ts). */
export const watchSlots = (pairs: number) => 2 ** Math.ceil(Math.log2(Math.max(64, 2 * pairs)));

/** The capped contact event shader needs a third 16-byte uniform block for alpha. */
export const contactParamBytes = (rigidMarginFraction?: number) => rigidMarginFraction === undefined ? 32 : 48;

function count(name: StorageResource, value: unknown, floor: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) throw new StorageLimitError(name, Number(value), Number.MAX_SAFE_INTEGER, 'must be a positive safe integer');
  if (value < floor) throw new StorageLimitError(name, value, floor, 'below the fixed-storage policy floor');
  return value;
}

/**
 * Resolve and check a fixed plan, before any attribute or buffer is made. Requested counts are
 * kept exactly (never rounded up); derived sizes are reported. Throws StorageLimitError.
 */
export function resolveFixedStorage(
  world: { maxBodies: number; maxContactPairs?: number; maxContactEvents?: number; rigidMarginFraction?: number },
  storage: Extract<WorldStorageOptions, { growth: 'fixed' }>,
  limits: StorageLimits,
): FixedStoragePlan {
  const N = count('bodies', world.maxBodies, 1);
  const F = STORAGE_FLOORS;
  const P = count('pairs', storage.pairs, Math.max(F.pairs, F.perBody.pairs * N));
  const K = count('contacts', storage.contacts, Math.max(F.contacts, F.perBody.contacts * N));
  const M = count('manifolds', storage.manifolds, Math.max(F.manifolds, F.perBody.manifolds * N));
  if (M > P) throw new StorageLimitError('manifolds', M, P, 'every manifold comes from a broadphase pair');
  const J = count('joints', storage.joints, F.joints);
  const named: { hullVec4s?: number; geometryVec4s?: number } = storage;
  if (named.hullVec4s !== undefined && named.geometryVec4s !== undefined) throw new StorageLimitError('geometryVec4s', Number(named.geometryVec4s), Number(named.hullVec4s), 'hullVec4s and geometryVec4s are one setting: pass one of them');
  // (The name the caller used is the one an error reports)
  const heldAs = storage.geometryVec4s !== undefined ? 'geometryVec4s' : 'hullVec4s';
  const H = count(heldAs, storage.geometryVec4s ?? storage.hullVec4s, F.hullVec4s);
  if (H > HULL_OFFSET_LIMIT) throw new StorageLimitError(heldAs === 'hullVec4s' ? 'hullOffset' : 'geometryOffset', H, HULL_OFFSET_LIMIT, 'hull and geometry offsets are stored in f32');
  const W = count('watchPairs', world.maxContactPairs ?? 8192, 1);
  const E = count('watchEvents', world.maxContactEvents ?? 4096, 1);
  if (storage.contactForces !== undefined && typeof storage.contactForces !== 'boolean') throw new TypeError('storage.contactForces must be a boolean');
  const contactForces = storage.contactForces ?? false;
  const watchBytes = Math.max(16, 4 * N);
  const S = watchSlots(W);
  const T = gridTableSize(N);
  const hash = manifoldHashSize(M);
  const G = colorGroups(N);
  const staticWords = Math.max(4, N + 3 * J);
  // The solver's buffers, sized by the descriptor's formulas (both ping-pong halves counted)
  const capacities: BufferCapacities3D = { bodies: N, joints: J, pairs: P, contacts: K, manifolds: M, hullVec4s: H, staticWords, passEntries: MAX_COLORS + 1, scannedBodies: N };
  const solver = (name: SolverBufferName3D) => {
    const row = SOLVER_BUFFERS_3D[name];
    return row.bytes!(capacities) * (row.pingPong ? 2 : 1);
  };
  const buffers: Record<string, number> = {
    bodies: solver('bodies'),
    filters: solver('filters'),
    bodyAux: solver('bodyAux'),
    refs: solver('refs'),
    lifecycle: 0,
    joints: solver('joints'),
    jointInfo: solver('jointInfo'),
    pairs: solver('pairs'),
    contacts: solver('contacts'),
    manifolds: solver('manifolds'),
    manifoldHash: solver('manifoldHash'),
    grid: solver('grid'),
    gridScan: solver('gridScan'),
    adjacency: solver('adjacency'),
    adjacencyScan: solver('adjacencyScan'),
    statics: solver('statics'),
    colors: solver('colors'),
    colorScan: solver('colorScan'),
    pass: solver('pass'),
    hulls: solver('hulls'),
    params: solver('params'),
    counters: solver('counters'),
    args: solver('args'),
    // Fixed storage budgets no kinematic targets (GpuSolver3D refuses maxTargets with it): 0 bytes
    targets: solver('targets'),
    targetLinks: solver('targetLinks'),
    pusher: N * 48 + 16,
    mover: N * 48 + 16,
    reset: N * 4 + 16,
    // Optional targets (ID and threshold) and force lists (head and link) fit within the body and manifold binding limits.
    watch: watchBytes + (contactForces ? 2 * watchBytes + 8 * M : 0) + (4 + 4 * S) * 4 + 48 * E + contactParamBytes(world.rigidMarginFraction),
  };
  delete buffers.lifecycle;
  const totalBytes = Object.values(buffers).reduce((a, b) => a + b, 0);
  if (!Number.isSafeInteger(totalBytes)) throw new StorageLimitError('buffer', totalBytes, Number.MAX_SAFE_INTEGER, 'byte total is not a safe integer');
  // Each storage binding (the watch's are separate buffers: check its largest, the sets)
  const bound: Record<string, number> = { ...buffers, contacts: SOLVER_BUFFERS_3D.contacts.bytes!(capacities), manifolds: SOLVER_BUFFERS_3D.manifolds.bytes!(capacities), watch: (4 + 4 * S) * 4, watchEvents: 48 * E };
  delete bound.gridScan; delete bound.adjacencyScan; delete bound.colorScan; delete bound.pass;
  const binding = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  for (const [name, bytes] of Object.entries(bound)) {
    if (bytes > binding) throw new StorageLimitError('binding', bytes, binding, `${name} buffer`);
  }
  if (buffers.pass > limits.maxBufferSize) throw new StorageLimitError('buffer', buffers.pass, limits.maxBufferSize, 'pass constants');
  if (PASS_STRIDE % limits.minUniformBufferOffsetAlignment !== 0) throw new StorageLimitError('alignment', PASS_STRIDE, limits.minUniformBufferOffsetAlignment, 'pass-constant stride');
  if (PARAM_WORDS * 4 > limits.maxUniformBufferBindingSize) throw new StorageLimitError('binding', PARAM_WORDS * 4, limits.maxUniformBufferBindingSize, 'params');
  // Direct and indirect dispatch widths in their worst case
  const maxGroups = limits.maxComputeWorkgroupsPerDimension;
  const widths: Record<string, number> = {
    bodies: Math.ceil(N / WORKGROUP_SIZE), grid: Math.ceil((T + 1) / WORKGROUP_SIZE), pairs: Math.ceil(P / WORKGROUP_SIZE),
    contacts: Math.ceil(K / WORKGROUP_SIZE), manifolds: Math.ceil(hash / WORKGROUP_SIZE), joints: Math.ceil(J / WORKGROUP_SIZE),
    watch: Math.ceil(S / 64), colors: G, gridScan: Math.ceil((T + 1) / SCAN_BLOCK), adjacencyScan: Math.ceil((N + 1) / SCAN_BLOCK),
    colorScan: Math.ceil((MAX_COLORS * G + 1) / SCAN_BLOCK),
  };
  for (const [name, groups] of Object.entries(widths)) {
    if (groups > maxGroups) throw new StorageLimitError('dispatch', groups, maxGroups, `${name} workgroups`);
  }
  return Object.freeze({
    growth: 'fixed', bodies: N, pairs: P, contacts: K, manifolds: M, joints: J, hullVec4s: H, geometryVec4s: H,
    watchPairs: W, watchEvents: E, watchSlots: S, contactForces, retiredPerSlot: RETIRED_PER_SLOT,
    colors: MAX_COLORS, passEntries: MAX_COLORS + 1, staticWords, gridTable: T, manifoldHash: hash,
    buffers: Object.freeze(buffers), totalBytes,
  });
}

/** Hull storage (vec4s) a cooked shape takes in the hull buffer (solver.ts packHull). */
export function hullVec4s(shape: { vertices: ArrayLike<number>; faces: readonly { verts: ArrayLike<number> }[]; edges: ArrayLike<unknown> }): number {
  let refs = 0;
  for (const face of shape.faces) refs += face.verts.length;
  return 2 + shape.vertices.length / 3 + 2 * shape.faces.length + Math.ceil(refs / 4) + shape.edges.length;
}
