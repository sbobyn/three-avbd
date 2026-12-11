// DebugColliders (STE-3288, 2026-12-10): every collider's outline as line segments, as Rapier's debug render draws
// them. Each body's outline is made once in its own frame (boxes' edges, three circles a sphere, a capsule's rings,
// sides and end arcs, a hull's edges, a compound's parts, a static mesh's or heightfield's triangle edges) and placed
// on the CPU at `update()` from the body's last observation (`body.position` and `body.rotation`: the last
// `world.read()`, or as set since). It reads no GPU buffer and starts no readback, so it lags BodyMesh, which draws
// straight from the solver's buffer, by whatever the caller's reads lag. Debug only: it is not drawn between steps
// (`interpolate`) and rewrites every vertex each update.

import * as THREE from 'three/webgpu';
import type { CompoundChild } from '../avbd3d/ref/compound.ts';
import type { HullShape } from '../avbd3d/shapes.ts';
import { heightfieldSolid } from '../queries/heightfield.ts';
import type { HeightfieldInfo } from './heightfield.ts';
import type { StaticMeshInfo } from './static-mesh.ts';
import type { Body, World } from './world.ts';

/** A body's collider shape, as `body.shape` names it. */
export type ColliderShape = Body['shape'];

export interface DebugCollidersOptions {
  /** The lines' colour (default 0x35e0c0). It is the material's: `debug.material.color` changes it later. */
  color?: THREE.ColorRepresentation;
  /** Which bodies to outline: these shapes, or a test (default every body). Read at every update. */
  include?: readonly ColliderShape[] | ((body: Body) => boolean);
  /** Outline disabled bodies too (default false). */
  includeDisabled?: boolean;
  /** Line segments per full circle of a sphere or capsule, an even integer from 4 to 256 (default 16). */
  segments?: number;
}

/** Each outline's segments as pairs of points in the body's frame (x, y, z each). */
type Outline = Float32Array;

const DEFAULT_COLOR = 0x35e0c0;

/** A circle of radius r about `center`, in the plane of axes a and b (0 x, 1 y, 2 z), from angle `from` over `sweep` radians. */
function arc(out: number[], center: readonly number[], r: number, a: number, b: number, segments: number, from = 0, sweep = 2 * Math.PI): void {
  const point = (k: number) => {
    const t = from + (sweep * k) / segments;
    const p = [center[0], center[1], center[2]];
    p[a] += r * Math.cos(t);
    p[b] += r * Math.sin(t);
    return p;
  };
  let prev = point(0);
  for (let k = 1; k <= segments; k++) {
    const next = point(k);
    out.push(...prev, ...next);
    prev = next;
  }
}

/** A box's twelve edges, half-widths h. */
function boxOutline(out: number[], h: readonly number[]): void {
  for (let axis = 0; axis < 3; axis++) {
    const [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    for (const su of [-1, 1]) for (const sv of [-1, 1]) {
      const p = [0, 0, 0], q = [0, 0, 0];
      p[u] = q[u] = su * h[u];
      p[v] = q[v] = sv * h[v];
      p[axis] = -h[axis];
      q[axis] = h[axis];
      out.push(...p, ...q);
    }
  }
}

/** A sphere's three great circles. */
function sphereOutline(out: number[], r: number, segments: number): void {
  arc(out, [0, 0, 0], r, 0, 1, segments);
  arc(out, [0, 0, 0], r, 1, 2, segments);
  arc(out, [0, 0, 0], r, 2, 0, segments);
}

/** A capsule along y: a ring at each end of its segment, four sides, and two half circles over each end. */
function capsuleOutline(out: number[], r: number, h: number, segments: number): void {
  for (const y of [-h, h]) arc(out, [0, y, 0], r, 2, 0, segments);
  for (const [x, z] of [[r, 0], [-r, 0], [0, r], [0, -r]]) out.push(x, -h, z, x, h, z);
  const half = segments / 2;
  for (const [y, from] of [[h, 0], [-h, Math.PI]]) {
    arc(out, [0, y, 0], r, 0, 1, half, from, Math.PI);
    arc(out, [0, y, 0], r, 2, 1, half, from, Math.PI);
  }
}

/** A hull's edges. */
function hullOutline(out: number[], hull: HullShape): void {
  const v = hull.vertices;
  for (const [a, b] of hull.edges) out.push(v[3 * a], v[3 * a + 1], v[3 * a + 2], v[3 * b], v[3 * b + 1], v[3 * b + 2]);
}

/** One of a body's (or a compound part's) own shapes, in its own frame. */
function primitiveOutline(out: number[], shape: 'box' | 'sphere' | 'capsule' | 'hull', size: readonly number[], hull: HullShape | null | undefined, segments: number): void {
  if (shape === 'box') boxOutline(out, [size[0] / 2, size[1] / 2, size[2] / 2]);
  else if (shape === 'sphere') sphereOutline(out, size[0] / 2, segments);
  else if (shape === 'capsule') capsuleOutline(out, size[0] / 2, size[1] / 2 - size[0] / 2, segments);
  else hullOutline(out, hull!);
}

/** A compound's parts, each placed by its pose in the body's frame. */
function compoundOutline(out: number[], children: readonly CompoundChild[], segments: number): void {
  const part: number[] = [];
  for (const child of children) {
    part.length = 0;
    primitiveOutline(part, child.shape, child.size, child.hull, segments);
    for (let k = 0; k < part.length; k += 3) {
      const [x, y, z] = rotate(child.rotation, part[k], part[k + 1], part[k + 2]);
      out.push(x + child.position[0], y + child.position[1], z + child.position[2]);
    }
  }
}

/** A static mesh's triangle edges, each once (its cooked vertices are in the body's frame). */
function meshOutline(out: number[], info: StaticMeshInfo): void {
  const { vertices, triangles, vertexCount, triangleCount } = info.cooked;
  const seen = new Set<number>();
  const point = (i: number) => out.push(vertices[4 * i], vertices[4 * i + 1], vertices[4 * i + 2]);
  for (let t = 0; t < triangleCount; t++) {
    for (let k = 0; k < 3; k++) {
      const a = triangles[4 * t + k], b = triangles[4 * t + ((k + 1) % 3)];
      const key = Math.min(a, b) * vertexCount + Math.max(a, b);
      if (seen.has(key)) continue;
      seen.add(key);
      point(a);
      point(b);
    }
  }
}

/** A heightfield's triangle edges over its solid cells, each once (its samples, as the GPU has them, are in the body's frame). */
function heightfieldOutline(out: number[], info: HeightfieldInfo): void {
  const hf = info.heightfield;
  const point = (i: number, j: number) => out.push(hf.xs[j], hf.local[i * hf.columns + j], hf.zs[i]);
  const edge = (i0: number, j0: number, i1: number, j1: number) => { point(i0, j0); point(i1, j1); };
  for (let i = 0; i < hf.rows - 1; i++) for (let j = 0; j < hf.columns - 1; j++) {
    if (!heightfieldSolid(hf, i, j)) continue;
    // Its first row and column edges and its diagonal; its last row (column) edge only when the cell past it does not draw it
    edge(i, j, i, j + 1);
    edge(i, j, i + 1, j);
    edge(i, j, i + 1, j + 1);
    if (!heightfieldSolid(hf, i + 1, j)) edge(i + 1, j, i + 1, j + 1);
    if (!heightfieldSolid(hf, i, j + 1)) edge(i, j + 1, i + 1, j + 1);
  }
}

/** (x, y, z) turned by the unit quaternion q (x, y, z, w). */
function rotate(q: readonly number[], x: number, y: number, z: number): [number, number, number] {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
  return [x + qw * tx + (qy * tz - qz * ty), y + qw * ty + (qz * tx - qx * tz), z + qw * tz + (qx * ty - qy * tx)];
}

/** The object a body's outline depends on, so bodies sharing one share the outline (a hull shape, a compound's, a mesh's). */
function outlineKey(body: Body): object {
  return body.hull ?? body.compound?.shape ?? body.mesh ?? body.heightfield ?? body;
}

/**
 * The outlines of a world's colliders as one THREE.LineSegments, in world coordinates. Add it to a scene and call
 * `update()` after each `world.read()` (or each frame: it rewrites the vertices from the last observation, without
 * reading). Bodies added since appear and removed ones go at the next update. `dispose()` frees its geometry and
 * material and takes it out of its parent.
 */
export class DebugColliders extends THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicNodeMaterial> {
  readonly world: World;
  private readonly include: DebugCollidersOptions['include'];
  private readonly includeDisabled: boolean;
  private readonly segments: number;
  /** Outlines in the body's frame, by the object they depend on. */
  private readonly outlines = new WeakMap<object, Outline>();
  /** Vertices the position attribute holds. */
  private capacity = 0;
  private drawn = 0;
  private bodiesDrawn = 0;
  private disposed = false;

  constructor(world: World, options: DebugCollidersOptions = {}) {
    const segments = options.segments ?? 16;
    if (!Number.isInteger(segments) || segments < 4 || segments > 256 || segments % 2 !== 0) throw new RangeError('DebugColliders: segments must be an even integer from 4 to 256');
    const include = options.include;
    if (include !== undefined && typeof include !== 'function' && !Array.isArray(include)) throw new TypeError('DebugColliders: include must be a list of shapes or a function');
    super(new THREE.BufferGeometry(), new THREE.LineBasicNodeMaterial({ color: options.color ?? DEFAULT_COLOR }));
    this.world = world;
    this.include = include;
    this.includeDisabled = options.includeDisabled ?? false;
    this.segments = segments;
    // Its bounds change every update and are never computed
    this.frustumCulled = false;
  }

  /** Vertices drawn at the last update (two a segment). */
  get vertexCount(): number {
    return this.drawn;
  }

  /** Bodies outlined at the last update. */
  get bodyCount(): number {
    return this.bodiesDrawn;
  }

  /** A body's outline in its own frame, made on first use and shared by bodies of the same shape. */
  outlineOf(body: Body): Float32Array {
    const key = outlineKey(body);
    let outline = this.outlines.get(key);
    if (!outline) {
      const out: number[] = [];
      if (body.shape === 'compound') compoundOutline(out, body.compound!.shape.children, this.segments);
      else if (body.shape === 'mesh') meshOutline(out, body.mesh!);
      else if (body.shape === 'heightfield') heightfieldOutline(out, body.heightfield!);
      else primitiveOutline(out, body.shape, body.size, body.hull, this.segments);
      outline = new Float32Array(out);
      this.outlines.set(key, outline);
    }
    return outline;
  }

  /** Place every outlined body's lines at its last observed pose. Draws nothing once the world is destroyed; does nothing once disposed. */
  update(): void {
    if (this.disposed) return;
    const world = this.world;
    const include = this.include;
    const bodies: Body[] = [];
    let total = 0;
    if (!world.isDestroyed) {
      for (const body of world.bodies) {
        if (!body.alive || (!this.includeDisabled && !body.enabled)) continue;
        if (include && (typeof include === 'function' ? !include(body) : !include.includes(body.shape))) continue;
        bodies.push(body);
        total += this.outlineOf(body).length / 3;
      }
    }
    if (total > this.capacity) this.grow(total);
    const attribute = this.geometry.getAttribute('position') as THREE.BufferAttribute;
    const out = attribute.array as Float32Array;
    let o = 0;
    for (const body of bodies) {
      const local = this.outlineOf(body);
      const p = body.position;
      const q = body.rotation;
      for (let k = 0; k < local.length; k += 3) {
        const [x, y, z] = rotate(q, local[k], local[k + 1], local[k + 2]);
        out[o++] = x + p[0];
        out[o++] = y + p[1];
        out[o++] = z + p[2];
      }
    }
    this.drawn = total;
    this.bodiesDrawn = bodies.length;
    this.geometry.setDrawRange(0, total);
    if (total > 0) attribute.needsUpdate = true;
  }

  /** A new geometry for at least `vertices` (doubling); the old one is disposed, freeing its GPU buffer. */
  private grow(vertices: number): void {
    this.capacity = Math.max(vertices, 2 * this.capacity, 256);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * this.capacity), 3).setUsage(THREE.DynamicDrawUsage));
    this.geometry.dispose();
    this.geometry = geometry;
  }

  /** Free the geometry and material and leave the parent. Calling it again does nothing. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.removeFromParent();
    this.geometry.dispose();
    this.material.dispose();
    this.drawn = this.bodiesDrawn = 0;
  }
}
