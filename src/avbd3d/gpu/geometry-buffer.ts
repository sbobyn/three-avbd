// The geometry buffer (docs/WORLD_COLLIDERS_DESIGN.md §4.2, WC-1): the hull buffer, renamed for what
// it is about to hold. Hull records stay byte-for-byte as wgsl-hull.ts has them and keep
// SHAPE_HULL + offset; later records (static meshes, heightfields, compounds) start with a header
// whose first word is a kind, and are addressed by SHAPE_GEOMETRY - offset (./layout.ts).
//
// Host only. No shader reads a geometry record yet, so nothing here changes a module, a buffer or a
// binding: this file holds the codes, the header layout and the allocator the solver's hull buffer
// uses (first-fit free list, then the top), so a hull and a geometry record share one address space.

import { SHAPE_GEOMETRY } from './layout.ts';

/** Offsets travel in an f32 (angVel.w = SHAPE_GEOMETRY - offset), exact up to 2^24: offset + 16 < 2^24. */
export const GEOMETRY_OFFSET_LIMIT = 2 ** 24 - 16;

/** The kind word (word 0) of a geometry record's header. 0 is not a kind: an empty word is never a record. */
export const GEOMETRY_KIND = Object.freeze({ MESH: 1, HEIGHTFIELD: 2, COMPOUND: 3 } as const);
export type GeometryKind = (typeof GEOMETRY_KIND)[keyof typeof GEOMETRY_KIND];

/**
 * The body code of a geometry record whose header is at `offset` (vec4s from the buffer's start).
 * Throws on a negative, fractional or past-the-limit offset (the f32 would round it).
 */
export function geometryShapeCode(offset: number): number {
  if (!Number.isInteger(offset) || offset < 0) throw new RangeError(`geometryShapeCode: offset ${offset} is not a non-negative integer`);
  if (offset >= GEOMETRY_OFFSET_LIMIT) throw new RangeError(`geometryShapeCode: offset ${offset} is past ${GEOMETRY_OFFSET_LIMIT - 1}, the last an f32 holds exactly`);
  return SHAPE_GEOMETRY - offset;
}

/** Whether `code` (a body's angVel.w) addresses a geometry record. Particles (-1), capsules (-2) and hulls (>= 3) do not. */
export function isGeometryShapeCode(code: number): boolean {
  return Number.isInteger(code) && code <= SHAPE_GEOMETRY;
}

/** The header offset a geometry body code addresses. Throws if `code` is not one. */
export function geometryOffset(code: number): number {
  if (!isGeometryShapeCode(code)) throw new RangeError(`geometryOffset: shape code ${code} is not a geometry code (<= ${SHAPE_GEOMETRY})`);
  return SHAPE_GEOMETRY - code;
}

/**
 * The header of a mesh record (§1.1), 4 vec4s = 16 words, floats bitcast to u32 as hulls are:
 *   vec4 0: kind, triangle count, node count, vertex count
 *   vec4 1: node offset, triangle offset, vertex offset (each in vec4s from the record's header), flags
 *   vec4 2: local box min xyz, 0
 *   vec4 3: local box max xyz, 0
 * then nodes (2 vec4 each), triangles (1 vec4) and vertices (1 vec4).
 */
export const MESH_HEADER_VEC4S = 4;
export const MESH_HEADER = Object.freeze({
  kind: 0, triangleCount: 1, nodeCount: 2, vertexCount: 3,
  nodeOffset: 4, triangleOffset: 5, vertexOffset: 6, flags: 7,
  boxMin: 8, boxMax: 12,
} as const);
/** Mesh header flag bit 0: every triangle collides from both sides (§1.5). */
export const MESH_FLAG_DOUBLE_SIDED = 1;

/** The vec4s a mesh record of these counts takes: header, 2 per node, 1 per triangle, 1 per vertex. */
export function meshRecordVec4s(triangles: number, nodes: number, vertices: number): number {
  return MESH_HEADER_VEC4S + 2 * nodes + triangles + vertices;
}

/** The kind of the record whose header is at `offset` in `words` (the buffer's contents, as u32), or 0 if it holds none. */
export function geometryKindAt(words: ArrayLike<number>, offset: number): number {
  return words[offset * 4] ?? 0;
}

/** A run of free vec4s in the geometry buffer. */
export interface GeometryBlock { offset: number; size: number }

/** `free` with `block` returned and neighbouring blocks merged, sorted by offset (new objects). */
export function mergeFreeBlocks(free: readonly GeometryBlock[], block: GeometryBlock): GeometryBlock[] {
  const sorted = [...free, block].sort((a, b) => a.offset - b.offset);
  const merged: GeometryBlock[] = [];
  for (const b of sorted) {
    const last = merged[merged.length - 1];
    if (last && last.offset + last.size === b.offset) last.size += b.size;
    else merged.push({ ...b });
  }
  return merged;
}

/**
 * The geometry buffer's block allocator: a free list reused first-fit, then the top. It knows no
 * capacity (the buffer's owner grows or refuses when `top` passes it) and never moves a block, so
 * an offset stays valid for the record's life. Freed neighbours merge; `top` never falls back.
 */
export class GeometryAllocator {
  /** One past the last vec4 ever handed out. */
  top = 0;
  /** Freed blocks, sorted by offset, neighbours merged. */
  free: GeometryBlock[] = [];

  /** The first free block (index into `free`) that holds `size` vec4s, else -1: the top. */
  block(size: number): number {
    return this.free.findIndex((b) => b.size >= size);
  }

  /** Where a block of `size` would go, changing nothing. */
  placement(size: number): number {
    const block = this.block(size);
    return block >= 0 ? this.free[block].offset : this.top;
  }

  /** The largest run of vec4s a block could take: a free block, or `capacity - top` above the top. */
  largest(capacity: number): number {
    return Math.max(capacity - this.top, ...this.free.map((b) => b.size));
  }

  /** Take `size` vec4s: the first free block that fits (split if larger), else the top (which grows). Returns the offset. */
  allocate(size: number): number {
    if (!Number.isInteger(size) || size < 1) throw new RangeError(`GeometryAllocator.allocate: size ${size} is not a positive integer`);
    const block = this.block(size);
    if (block < 0) {
      const offset = this.top;
      this.top += size;
      return offset;
    }
    const taken = this.free[block];
    const offset = taken.offset;
    if (taken.size === size) this.free.splice(block, 1);
    else Object.assign(taken, { offset: taken.offset + size, size: taken.size - size });
    return offset;
  }

  /** Return a block (merging neighbours). It must have come from `allocate` and not been returned. */
  release(offset: number, size: number): void {
    if (offset < 0 || size < 1 || offset + size > this.top) throw new RangeError(`GeometryAllocator.release: [${offset}, ${offset + size}) is outside what was handed out (top ${this.top})`);
    for (const b of this.free) {
      if (offset < b.offset + b.size && b.offset < offset + size) throw new RangeError(`GeometryAllocator.release: [${offset}, ${offset + size}) overlaps a free block (double free)`);
    }
    this.free = mergeFreeBlocks(this.free, { offset, size });
  }

  /** A copy to simulate against (the fixed-storage preflight). */
  clone(): GeometryAllocator {
    const copy = new GeometryAllocator();
    copy.top = this.top;
    copy.free = this.free.map((b) => ({ ...b }));
    return copy;
  }

  /** Vec4s handed out and not returned. */
  get used(): number {
    return this.top - this.free.reduce((n, b) => n + b.size, 0);
  }
}

/** The cooked arrays a mesh record is packed from (src/queries/mesh-cook.ts CookedMesh has every field). */
export interface MeshRecordSource {
  readonly triangleCount: number;
  readonly vertexCount: number;
  readonly nodeCount: number;
  readonly boxMin: readonly [number, number, number];
  readonly boxMax: readonly [number, number, number];
  readonly doubleSided: boolean;
  /** 4 f32 per vertex. */
  readonly vertices: Float32Array;
  /** 4 u32 per triangle. */
  readonly triangles: Uint32Array;
  /** 8 words per node, as u32 (floats bitcast). */
  readonly nodeWords: Uint32Array;
}

/**
 * A cooked mesh as one geometry record (WC-3): the header above, then its nodes, triangles and vertices
 * in that order, so node k is at header + 4 + 2k, triangle t at header + 4 + 2·nodes + t and vertex v
 * after the triangles. A copy of the cook's arrays, `meshRecordVec4s` vec4s long, ready for
 * writeGeometry at the header offset (every offset in it is relative to the header).
 */
export function packMeshRecord(mesh: MeshRecordSource): Uint32Array<ArrayBuffer> {
  const { triangleCount: T, nodeCount: N, vertexCount: V } = mesh;
  if (mesh.nodeWords.length !== 8 * N || mesh.triangles.length !== 4 * T || mesh.vertices.length !== 4 * V) {
    throw new RangeError(`packMeshRecord: arrays do not match the counts (${N} nodes, ${T} triangles, ${V} vertices)`);
  }
  const words = new Uint32Array(4 * meshRecordVec4s(T, N, V));
  const floats = new Float32Array(words.buffer);
  const nodeOffset = MESH_HEADER_VEC4S, triangleOffset = nodeOffset + 2 * N, vertexOffset = triangleOffset + T;
  words.set([GEOMETRY_KIND.MESH, T, N, V, nodeOffset, triangleOffset, vertexOffset, mesh.doubleSided ? MESH_FLAG_DOUBLE_SIDED : 0]);
  floats.set(mesh.boxMin, MESH_HEADER.boxMin);
  floats.set(mesh.boxMax, MESH_HEADER.boxMax);
  words.set(mesh.nodeWords, 4 * nodeOffset);
  words.set(mesh.triangles, 4 * triangleOffset);
  words.set(new Uint32Array(mesh.vertices.buffer, mesh.vertices.byteOffset, mesh.vertices.length), 4 * vertexOffset);
  return words;
}
