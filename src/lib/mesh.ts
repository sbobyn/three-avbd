// BodyMesh: a Three.js mesh drawing a world's bodies straight from the solver's body buffer
// (as the demo's ../app3d/gpu-bodies3d.ts): one instance per body, placed, turned and sized in
// the vertex shader from the buffer the solver writes. No copies, no readback. A compound's parts
// of the mesh's shape are an instance each (STE-3343 WC-10), placed by the part's fixed pose in the
// body's frame. ParticleMesh does the same for the particle region (D1-7): one small sphere per
// particle slot. ClothMesh draws a cloth's triangles and TetMesh tet bodies' boundary surfaces
// (STE-3658, 2026-12-05) from their particles' slots.

import { abs, attribute, cross, faceDirection, instanceIndex, length, materialColor, max, min, normalGeometry, normalize, positionGeometry, select, sign, storage, transformNormalToView, uint, uniform, varying, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { B_INITIAL_POS, B_INITIAL_ROT, B_POS, B_ROT, B_SIZE, BODY_FLOATS } from '../avbd3d/gpu/layout.ts';
import type { HullShape } from '../avbd3d/shapes.ts';
import type { Cloth } from './cloth.ts';
import { bindSurface } from '../cook/surface-binding.ts';
import { oneRings, RING } from './cloth-topology.ts';
import { blendPoseNode } from './interpolate.ts';
import { assertOwner } from './identity.ts';
import { BodyLifecycleError } from './lifecycle.ts';
import type { ParticleSet, TetElements } from './particles.ts';
import { tetSurface } from './tet-surface.ts';
import type { Body, World } from './world.ts';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;

const VEC4_PER_BODY = BODY_FLOATS / 4;
/** Per instance: a compound part's centre in the body's frame and 1 (0 for a whole body); its turn; its size. */
const PART_FLOATS = 12;
type PartShape = 'box' | 'sphere' | 'capsule';
const PART_SHAPES: readonly string[] = ['box', 'sphere', 'capsule'];

/** v turned by the unit quaternion q = (u, w): v + 2w(u × v) + 2u × (u × v). */
function rotate(q: Vec4, v: Vec3): Vec3 {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
}

/** Materials a BodyMesh has set its nodes on. */
const claimed = new WeakSet<THREE.Material>();

const isHull = (w: unknown): w is HullShape => typeof w === 'object' && w !== null && !Array.isArray(w) && 'faces' in w;

/**
 * A hull's faces as triangles, at unit size (divided by the hull's size, as BodyMesh scales it
 * back up), each face flat-shaded.
 */
export function hullGeometry(shape: HullShape): THREE.BufferGeometry {
  const v = shape.vertices;
  const unit = (i: number) => [v[3 * i] / shape.size[0], v[3 * i + 1] / shape.size[1], v[3 * i + 2] / shape.size[2]];
  const positions: number[] = [];
  const normals: number[] = [];
  for (const face of shape.faces) {
    // A fan from the first vertex (the face is convex, counter-clockwise from outside)
    const p = face.verts.map(unit);
    const e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    const e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    for (let k = 1; k + 1 < p.length; k++) {
      for (const q of [p[0], p[k], p[k + 1]]) {
        positions.push(q[0], q[1], q[2]);
        normals.push(n[0] / l, n[1] / l, n[2] / l);
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  return g;
}

export interface BodyMeshOptions {
  /** Draw retained disabled bodies for debugging (default false). */
  includeDisabled?: boolean;
  /**
   * Which bodies to draw: a shape (every body of it, as they come and go, and every compound's
   * parts of it), a hull shape (every body made from it, and every compound's parts made from it),
   * a list, or a test. Default: every box.
   */
  bodies?: 'box' | 'sphere' | 'capsule' | HullShape | Body[] | ((body: Body) => boolean);
  /**
   * For a list or test: which parts of the compounds in it to draw (one instance each), and the
   * default geometry; a 'capsule' list draws as the 'capsule' shape does. Default 'box'. A shape
   * `bodies` draws its own shape's parts (a different `parts` is an error); a hull shape its own.
   */
  parts?: PartShape;
  /**
   * The shape drawn for each body, at unit size: scaled by the body's size (a unit box, or a
   * sphere of diameter 1, fits the body exactly). Default: a box, a sphere for 'sphere', the
   * hull itself (hullGeometry) for a hull shape, a unit capsule for 'capsule'.
   *
   * 'capsule' draws differently: a size would squash the caps, so the geometry is a unit capsule
   * along y (radius 0.5, straight part y from -0.5 to 0.5, as THREE.CapsuleGeometry(0.5, 1)) whose
   * straight part is stretched to the body's segment and whose caps are moved to its ends and
   * scaled by its diameter only. A compound's part is drawn the same way, at the part's size.
   */
  geometry?: THREE.BufferGeometry;
  /**
   * A node material: its position, normal and colour nodes are set here, so a material already
   * drawing another BodyMesh is copied. Default: MeshStandardNodeMaterial.
   */
  material?: THREE.NodeMaterial;
}

export class BodyMesh extends THREE.Mesh<THREE.InstancedBufferGeometry, THREE.NodeMaterial> {
  readonly world: World;
  /** Each instance's body slot. */
  private ids!: THREE.StorageInstancedBufferAttribute;
  /** Each instance's part (PART_FLOATS): identity for a whole body. */
  private partPoses!: THREE.StorageInstancedBufferAttribute;
  private readonly colors: THREE.StorageInstancedBufferAttribute;
  private readonly which: BodyMeshOptions['bodies'];
  /** The compound parts drawn (null: a hull mesh's, those made from its hull). */
  private readonly kind: PartShape | null;
  /** Instances the storage holds: the world's body count, grown (doubling) for compound parts. */
  private capacity = 0;
  private releaseInstances: (() => void) | null = null;
  private drawnVersion = -1;
  private readonly colorIds: Uint32Array;
  private readonly includeDisabled: boolean;
  private disposed = false;
  /** world.alpha, written before each draw (STE-3757, 2026-12-05): read only when the World was made with `interpolate`. */
  private readonly alpha = uniform(1);

  constructor(world: World, options: BodyMeshOptions = {}) {
    world.assertLive('BodyMesh');
    if (!world.bodyAttribute) throw new Error('BodyMesh: the world has no body attribute (create it with a renderer)');
    const n = world.maxBodies;
    const which = options.bodies ?? 'box';
    if (options.parts !== undefined && !PART_SHAPES.includes(options.parts)) throw new Error("BodyMesh: parts is 'box', 'sphere' or 'capsule'");
    if (options.parts !== undefined && (isHull(which) || (typeof which === 'string' && which !== options.parts))) throw new Error('BodyMesh: parts is for a list or test of bodies (a shape draws its own parts, a hull shape none)');
    const kind: PartShape | null = isHull(which) ? null : typeof which === 'string' ? which : options.parts ?? 'box';
    const source =
      options.geometry ??
      (kind === 'sphere' ? new THREE.IcosahedronGeometry(0.5, 3)
        : kind === 'capsule' ? new THREE.CapsuleGeometry(0.5, 1, 8, 16)
        : isHull(which) ? hullGeometry(which) : new THREE.BoxGeometry(1, 1, 1));
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = source.index;
    geometry.setAttribute('position', source.getAttribute('position'));
    geometry.setAttribute('normal', source.getAttribute('normal'));
    if (source.getAttribute('uv')) geometry.setAttribute('uv', source.getAttribute('uv'));
    geometry.instanceCount = 0;
    // Each mesh sets its own nodes on its material: one already in use is copied
    let material = options.material ?? new THREE.MeshStandardNodeMaterial();
    if (claimed.has(material)) material = material.clone();
    claimed.add(material);
    super(geometry, material);
    this.world = world;
    this.which = which;
    this.kind = kind;
    this.includeDisabled = options.includeDisabled ?? false;
    this.colorIds = new Uint32Array(n);
    this.colors = new THREE.StorageInstancedBufferAttribute(new Float32Array(n * 4), 4);
    this.bindInstances(n);
    this.frustumCulled = false;
    const releaseColors = world.ownStorageAttribute(this.colors);
    geometry.addEventListener('dispose', () => {
      this.disposed = true;
      this.releaseInstances?.();
      this.releaseInstances = null;
      releaseColors();
    });
  }

  /** (Re)make the per-instance storage for `capacity` instances and the nodes reading it. */
  private bindInstances(capacity: number): void {
    const world = this.world;
    const material = this.material;
    const n = world.maxBodies;
    this.releaseInstances?.();
    this.capacity = capacity;
    this.ids = new THREE.StorageInstancedBufferAttribute(new Uint32Array(capacity), 1);
    this.partPoses = new THREE.StorageInstancedBufferAttribute(new Float32Array(capacity * PART_FLOATS), 4);
    const releaseIds = world.ownStorageAttribute(this.ids);
    const releaseParts = world.ownStorageAttribute(this.partPoses);
    this.releaseInstances = () => {
      releaseIds();
      releaseParts();
    };
    // Each instance's body, then the body's record in the solver's buffer
    const bodies = storage(world.bodyAttribute!, 'vec4', n * VEC4_PER_BODY).toReadOnly();
    const body = storage(this.ids, 'uint', capacity).toReadOnly().element(instanceIndex);
    const base = body.mul(VEC4_PER_BODY);
    const pos = bodies.element(base.add(B_POS / 4));
    const rot = bodies.element(base.add(B_ROT / 4)) as unknown as Vec4;
    // Drawing between steps (STE-3757, 2026-12-05; ./interpolate.ts): with the World's `interpolate`, the pose blended
    // at world.alpha from the record's step-start pose (initialPos, initialRot) to its pose now. Whole bodies and
    // compound parts are placed from `pose` alike (place, below)
    const pose = world.interpolate
      ? blendPoseNode(bodies.element(base.add(B_INITIAL_POS / 4)) as unknown as Vec4, bodies.element(base.add(B_INITIAL_ROT / 4)) as unknown as Vec4, pos as unknown as Vec4, rot, this.alpha)
      : { pos: pos.xyz as unknown as Vec3, rot };
    // The instance's part: its centre and turn in the body's frame, and its size (a whole body: none, and the body's size)
    const parts = storage(this.partPoses, 'vec4', capacity * (PART_FLOATS / 4)).toReadOnly();
    const at = parts.element(instanceIndex.mul(PART_FLOATS / 4));
    const turn = parts.element(instanceIndex.mul(PART_FLOATS / 4).add(1)) as unknown as Vec4;
    const partSize = parts.element(instanceIndex.mul(PART_FLOATS / 4).add(2)).xyz as unknown as Vec3;
    const size = select(at.w.greaterThan(0.5), partSize, bodies.element(base.add(B_SIZE / 4)).xyz) as unknown as Vec3;
    // A vertex in the part's frame to the world: turned by the part, moved to it, then the body's pose (a
    // whole body's turn is the identity and its centre 0, which change nothing)
    const place = (v: Vec3) => rotate(pose.rot, rotate(turn, v).add(at.xyz)).add(pose.pos);
    if (this.kind === 'capsule') {
      // A capsule's record (layout.ts SHAPE_CAPSULE): radius size.x / 2, half segment size.y / 2 - radius.
      // The unit capsule's straight part (|y| <= 0.5) spans the segment; each cap keeps its shape,
      // scaled by the diameter and moved to its end. Normals are the geometry's, turned.
      const diameter = size.x;
      const segment = max(size.y.sub(diameter), 0);
      const y = positionGeometry.y;
      const along = min(abs(y), 0.5).mul(segment).add(max(abs(y).sub(0.5), 0).mul(diameter)).mul(sign(y));
      material.positionNode = place(vec3(positionGeometry.x.mul(diameter), along, positionGeometry.z.mul(diameter)));
      material.normalNode = transformNormalToView(normalize(varying(rotate(pose.rot, rotate(turn, normalGeometry)))));
    } else {
      material.positionNode = place(positionGeometry.mul(size));
      // The normal turned with the body (worked out in the vertex stage, where the body's record
      // is at hand, and interpolated); divided by the size first, so a stretched shape's normals
      // stay square to its faces
      material.normalNode = transformNormalToView(normalize(varying(rotate(pose.rot, rotate(turn, normalGeometry.div(size))))));
    }
    // Colour per body (setColor; a compound's parts share it), else the material's own
    const paint = storage(this.colors, 'vec4', n).toReadOnly().element(body);
    material.colorNode = select(paint.w.greaterThan(0.5), paint.rgb, materialColor.rgb) as unknown as THREE.Node<'color'>;
    material.needsUpdate = true;
  }

  /** Paint one body (null: back to the material's colour). */
  setColor(body: Body, color: THREE.ColorRepresentation | null): void {
    this.world.assertLive('BodyMesh.setColor');
    assertOwner(this.world, body);
    if (!body.alive) throw new BodyLifecycleError('Cannot color a removed body');
    this.colorIds[body.index] = body.id;
    const a = this.colors.array as Float32Array;
    if (color === null) a.fill(0, body.index * 4, body.index * 4 + 4);
    else {
      const c = new THREE.Color(color);
      a.set([c.r, c.g, c.b, 1], body.index * 4);
    }
    this.colors.needsUpdate = true;
  }

  /** Redraw the list of bodies (automatic as they come and go; call after changing a list). */
  refresh(): void {
    const w = this.which;
    const kind = this.kind;
    const all = this.world.bodies;
    const selected =
      Array.isArray(w) ? w.filter((b) => b.world === this.world && b.alive)
      : typeof w === 'function' ? all.filter(w)
      : isHull(w) ? all.filter((b) => b.hull === w || b.shape === 'compound')
      : all.filter((b) => b.shape === w || b.shape === 'compound');
    const list = selected.filter(body => body.alive && (this.includeDisabled || body.enabled));
    const paint = this.colors.array as Float32Array;
    for (const body of all) if (this.colorIds[body.index] !== body.id) {
      paint.fill(0, body.index * 4, body.index * 4 + 4);
      this.colorIds[body.index] = body.id;
      this.colors.needsUpdate = true;
    }
    // A compound is its parts of the mesh's shape (a hull mesh's: made from its hull), one instance each; every other body one instance
    const drawn = (child: { shape: string; hull?: HullShape }) => (kind ? child.shape === kind : child.hull === w);
    let count = 0;
    for (const body of list) {
      if (body.shape !== 'compound') count++;
      else if (body.compound) for (const child of body.compound.shape.children) if (drawn(child)) count++;
    }
    if (count > this.capacity) this.bindInstances(Math.max(count, 2 * this.capacity));
    const ids = this.ids.array as Uint32Array;
    const poses = this.partPoses.array as Float32Array;
    let k = 0;
    for (const body of list) {
      if (body.shape !== 'compound') {
        ids[k] = body.index;
        poses.fill(0, k * PART_FLOATS, (k + 1) * PART_FLOATS);
        poses[k * PART_FLOATS + 7] = 1;
        k++;
        continue;
      }
      if (!body.compound) continue;
      for (const child of body.compound.shape.children) {
        if (!drawn(child)) continue;
        ids[k] = body.index;
        poses.set(child.position, k * PART_FLOATS);
        poses[k * PART_FLOATS + 3] = 1;
        poses.set(child.rotation, k * PART_FLOATS + 4);
        poses.set(child.size, k * PART_FLOATS + 8);
        poses[k * PART_FLOATS + 11] = 0;
        k++;
      }
    }
    this.ids.needsUpdate = true;
    this.partPoses.needsUpdate = true;
    this.geometry.instanceCount = count;
    this.drawnVersion = this.world.version;
  }

  onBeforeRender = (): void => {
    this.world.assertLive('BodyMesh render');
    if (this.disposed) throw new Error('BodyMesh: geometry was disposed; remove the mesh from the scene');
    this.world.flushCommands();
    if (this.drawnVersion !== this.world.version) this.refresh();
    if (this.world.interpolate) this.alpha.value = this.world.alpha;
  };
}

export interface ParticleMeshOptions {
  /** Which particles: one set (drawn while it lives), or by default every particle slot in use (an emptied slot draws nothing). */
  set?: ParticleSet;
  /** The shape drawn for each particle, at unit size, scaled by its diameter. Default: a sphere of diameter 1. */
  geometry?: THREE.BufferGeometry;
  /** A node material: its position node is set here, so a material already drawing another mesh is copied. Default: MeshStandardNodeMaterial. */
  material?: THREE.NodeMaterial;
}

/**
 * Draws particles straight from the solver's body buffer, at their slots in the particle region
 * (world.solver.particleBase on): each instance placed and sized (by the particle's diameter) in
 * the vertex shader. No copies, no readback.
 */
export class ParticleMesh extends THREE.Mesh<THREE.InstancedBufferGeometry, THREE.NodeMaterial> {
  readonly world: World;
  readonly set: ParticleSet | null;
  private drawnVersion = -1;
  private disposed = false;

  constructor(world: World, options: ParticleMeshOptions = {}) {
    world.assertLive('ParticleMesh');
    if (!world.bodyAttribute) throw new Error('ParticleMesh: the world has no body attribute (create it with a renderer)');
    if (!world.maxParticles) throw new Error('ParticleMesh: the world has no particle region (create it with maxParticles)');
    const set = options.set ?? null;
    if (set && (set.world !== world || !set.alive)) throw new Error('ParticleMesh: the set must be a live set of this world');
    const source = options.geometry ?? new THREE.IcosahedronGeometry(0.5, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = source.index;
    geometry.setAttribute('position', source.getAttribute('position'));
    geometry.setAttribute('normal', source.getAttribute('normal'));
    if (source.getAttribute('uv')) geometry.setAttribute('uv', source.getAttribute('uv'));
    geometry.instanceCount = 0;
    let material = options.material ?? new THREE.MeshStandardNodeMaterial();
    if (claimed.has(material)) material = material.clone();
    claimed.add(material);
    super(geometry, material);
    this.world = world;
    this.set = set;
    // Instance k is the slot first + k: a set's slots, or the region's
    const first = world.solver.particleBase + (set ? set.offset : 0);
    const slots = world.solver.bodyCapacity;
    const bodies = storage(world.bodyAttribute, 'vec4', slots * VEC4_PER_BODY).toReadOnly();
    const base = instanceIndex.add(uint(first)).mul(VEC4_PER_BODY);
    const pos = bodies.element(base.add(B_POS / 4));
    const size = bodies.element(base.add(B_SIZE / 4)).xyz as unknown as Vec3;
    // A particle never turns: the geometry's own normals hold
    material.positionNode = positionGeometry.mul(size).add(pos.xyz);
    this.frustumCulled = false;
    geometry.addEventListener('dispose', () => {
      this.disposed = true;
    });
  }

  /** Redraw the count of particles (automatic as sets come and go). */
  refresh(): void {
    const set = this.set;
    this.geometry.instanceCount = set ? (set.alive ? set.count : 0) : this.world.solver.particleCount;
    this.drawnVersion = this.world.version;
  }

  onBeforeRender = (): void => {
    this.world.assertLive('ParticleMesh render');
    if (this.disposed) throw new Error('ParticleMesh: geometry was disposed; remove the mesh from the scene');
    this.world.flushCommands();
    if (this.drawnVersion !== this.world.version) this.refresh();
  };
}

export interface ClothMeshOptions {
  /** Optional detailed render surface in simulation rest-world coordinates. Its vertices
   * project onto nearby simulation triangles once. Supply each layer separately. */
  surface?: { geometry: THREE.BufferGeometry; maxDistance: number };
  /** A node material: its position, normal and two-sidedness are set here, so a material already drawing another mesh is copied. Default: MeshStandardNodeMaterial. */
  material?: THREE.NodeMaterial;
}

/** Slots are exact in the f32 vertex attributes below this (the cape demo's rule). */
const EXACT_SLOT = 2 ** 24;

/** The attribute names a ClothMesh adds to the source geometry's. */
export const CLOTH_ATTRIBUTES = Object.freeze({ slot: 'clothSlot', ring0: 'clothRing0', ring1: 'clothRing1' });

/** @internal Detailed vertices read three simulation particles each, without a CPU readback. */
export function clothSurfaceGeometry(cloth: Cloth, surface: NonNullable<ClothMeshOptions['surface']>) {
  const source = surface.geometry;
  const position = source.getAttribute('position');
  if (!position || position.itemSize !== 3 || source.morphAttributes.position || source.getAttribute('skinIndex')) {
    throw new TypeError('ClothMesh: expected an unskinned xyz surface');
  }
  if (cloth.set.slot(cloth.set.count - 1) >= EXACT_SLOT) throw new RangeError('ClothMesh: particle slot exceeds f32 precision');
  const xyz = new Float64Array(position.count * 3);
  for (let i = 0; i < position.count; i++) {
    xyz[3 * i] = position.getX(i);
    xyz[3 * i + 1] = position.getY(i);
    xyz[3 * i + 2] = position.getZ(i);
  }
  const { particles, weights } = bindSurface(cloth.topology, xyz, surface.maxDistance);
  const geometry = source.clone();
  geometry.deleteAttribute('tangent');
  geometry.setAttribute('surfaceSlots', new THREE.Float32BufferAttribute(Float32Array.from(particles, p => cloth.set.slot(p)), 3));
  geometry.setAttribute('surfaceWeights', new THREE.BufferAttribute(weights, 3));
  return { geometry, droppedRingTriangles: 0 };
}

/** The geometry a ClothMesh draws: the source's attributes and render triangles (less the dropped), and each render vertex's particle slot and one-ring slots. */
export function clothGeometry(cloth: Cloth): { geometry: THREE.BufferGeometry; droppedRingTriangles: number } {
  const { topology, set, geometry: source } = cloth;
  const V = topology.vertexCount;
  const geometry = new THREE.BufferGeometry();
  for (const [name, attribute] of Object.entries(source.attributes)) {
    // The normal is computed from the particles' positions; tangents would be stale
    if (name !== 'normal' && name !== 'tangent') geometry.setAttribute(name, attribute);
  }
  // Render triangles but the dropped ones (a degenerate triangle draws nothing, and may name a vertex with no particle)
  const dropped = topology.droppedTriangles;
  if (dropped.length) {
    const keep = topology.renderTriangleCount - dropped.length;
    const index = new Uint32Array(3 * keep);
    const from = source.index ? (source.index.array as ArrayLike<number>) : null;
    let k = 0;
    let d = 0;
    for (let t = 0; t < topology.renderTriangleCount; t++) {
      if (d < dropped.length && dropped[d] === t) {
        d++;
        continue;
      }
      for (let s = 0; s < 3; s++) index[3 * k + s] = from ? from[3 * t + s] : 3 * t + s;
      k++;
    }
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
  } else if (source.index) geometry.setIndex(source.index);
  const { ring, droppedTriangles } = oneRings(topology);
  const slots = new Float32Array(V);
  const ring0 = new Float32Array(4 * V);
  const ring1 = new Float32Array(4 * V);
  const top = set.slot(set.count - 1);
  if (!(top < EXACT_SLOT)) throw new RangeError(`ClothMesh: slot ${top} does not fit a vertex attribute exactly (below ${EXACT_SLOT})`);
  for (let v = 0; v < V; v++) {
    // A vertex in no kept triangle is never drawn: any slot will do
    const p = Math.max(topology.renderToParticle[v], 0);
    slots[v] = set.slot(p);
    for (let k = 0; k < RING; k++) (k < 4 ? ring0 : ring1)[4 * v + (k & 3)] = set.slot(ring[RING * p + k]);
  }
  geometry.setAttribute(CLOTH_ATTRIBUTES.slot, new THREE.Float32BufferAttribute(slots, 1));
  geometry.setAttribute(CLOTH_ATTRIBUTES.ring0, new THREE.Float32BufferAttribute(ring0, 4));
  geometry.setAttribute(CLOTH_ATTRIBUTES.ring1, new THREE.Float32BufferAttribute(ring1, 4));
  return { geometry, droppedRingTriangles: droppedTriangles };
}

/**
 * Draws a cloth (World.addCloth) straight from the solver's body buffer (D3-1, 2026-12-03,
 * STE-3653, docs/CLOTH_DESIGN.md §5.3): the source geometry's own vertices, UVs and triangles
 * (UV seams are kept), each vertex placed in the vertex shader at its welded particle's slot, with
 * no readback. A vertex's normal is the area-weighted normal of its particle's one-ring (up to
 * 8 neighbours in fan order, read at their slots; more are left out, `droppedRingTriangles`
 * counts them), so seams share a normal; the material is two-sided and the normal is turned
 * to face the viewer. Leave the mesh at the identity transform: positions are world positions.
 * The cloth's geometry must not change while it is drawn.
 */
export class ClothMesh extends THREE.Mesh<THREE.BufferGeometry, THREE.NodeMaterial> {
  readonly world: World;
  readonly cloth: Cloth;
  /** Triangles that did not fit the 8-neighbour ring (their normals are approximate). */
  readonly droppedRingTriangles: number;
  private disposed = false;

  constructor(world: World, cloth: Cloth, options: ClothMeshOptions = {}) {
    world.assertLive('ClothMesh');
    if (!world.bodyAttribute) throw new Error('ClothMesh: the world has no body attribute (create it with a renderer)');
    if (!world.maxParticles) throw new Error('ClothMesh: the world has no particle region (create it with maxParticles)');
    if (cloth === null || typeof cloth !== 'object' || cloth.world !== world || !cloth.alive) throw new Error('ClothMesh: the cloth must be a live cloth of this world');
    const { geometry, droppedRingTriangles } = options.surface ? clothSurfaceGeometry(cloth, options.surface) : clothGeometry(cloth);
    let material = options.material ?? new THREE.MeshStandardNodeMaterial();
    if (claimed.has(material)) material = material.clone();
    claimed.add(material);
    super(geometry, material);
    this.world = world;
    this.cloth = cloth;
    this.droppedRingTriangles = droppedRingTriangles;
    const bodies = storage(world.bodyAttribute, 'vec4', world.solver.bodyCapacity * VEC4_PER_BODY).toReadOnly();
    const at = (slot: THREE.Node<'float'>) => bodies.element(uint(slot).mul(VEC4_PER_BODY).add(B_POS / 4)).xyz as unknown as Vec3;
    if (options.surface) {
      const slots = attribute('surfaceSlots', 'vec3'), w = attribute('surfaceWeights', 'vec3');
      const a = at(slots.x), b = at(slots.y), c = at(slots.z);
      material.positionNode = a.mul(w.x).add(b.mul(w.y)).add(c.mul(w.z));
      material.normalNode = transformNormalToView(normalize(varying(cross(b.sub(a), c.sub(a))))).mul(faceDirection);
    } else {
      const ring0 = attribute(CLOTH_ATTRIBUTES.ring0, 'vec4');
      const ring1 = attribute(CLOTH_ATTRIBUTES.ring1, 'vec4');
      const own = at(attribute(CLOTH_ATTRIBUTES.slot, 'float'));
      const around = [ring0.x, ring0.y, ring0.z, ring0.w, ring1.x, ring1.y, ring1.z, ring1.w].map((slot) => at(slot).sub(own));
      let normal: Vec3 = cross(around[0], around[1]);
      for (let k = 1; k + 1 < RING; k++) normal = normal.add(cross(around[k], around[k + 1]));
      material.positionNode = own;
      material.normalNode = transformNormalToView(normalize(varying(normal))).mul(faceDirection);
    }
    material.side = THREE.DoubleSide;
    this.frustumCulled = false;
    geometry.addEventListener('dispose', () => {
      this.disposed = true;
    });
  }

  onBeforeRender = (): void => {
    this.world.assertLive('ClothMesh render');
    if (this.disposed) throw new Error('ClothMesh: geometry was disposed; remove the mesh from the scene');
    this.world.flushCommands();
    // A removed cloth's slots may be another set's: draw nothing
    if (!this.cloth.alive) this.geometry.setDrawRange(0, 0);
  };
}

export interface TetMeshOptions {
  /** A node material: its position and normal are set here, so a material already drawing another mesh is copied. Default: MeshStandardNodeMaterial. */
  material?: THREE.NodeMaterial;
  /**
   * m (finite, ≥ 0, default 0): each vertex drawn this far out along its normal. The boundary passes through the
   * particles' centres, so two bodies resting on each other are drawn about two radii apart; the particles' radius
   * here draws the surface where the bodies touch (at a corner, where that radius's sphere is).
   */
  offset?: number;
}

/** The attribute names a TetMesh's geometry carries (each a particle slot, as ClothMesh's). */
export const TET_ATTRIBUTES = Object.freeze({ slot: 'tetSlot', ring0: 'tetRing0', ring1: 'tetRing1' });

/** The geometry a TetMesh draws: each body's boundary triangles (tetSurface), each surface particle's slot and one-ring slots. */
export function tetGeometry(elements: readonly TetElements[]): { geometry: THREE.BufferGeometry; triangles: number; droppedRingTriangles: number } {
  const parts = elements.map((e) => ({ e, surface: tetSurface(e.tets) }));
  const V = parts.reduce((n, p) => n + p.surface.particles.length, 0);
  const T = parts.reduce((n, p) => n + p.surface.local.length / 3, 0);
  const slots = new Float32Array(V);
  const ring0 = new Float32Array(4 * V);
  const ring1 = new Float32Array(4 * V);
  const index = new Uint32Array(3 * T);
  let v0 = 0;
  let t0 = 0;
  let droppedRingTriangles = 0;
  for (const { e, surface } of parts) {
    const { particles, local } = surface;
    const top = e.set.slot(e.set.count - 1);
    if (!(top < EXACT_SLOT)) throw new RangeError(`TetMesh: slot ${top} does not fit a vertex attribute exactly (below ${EXACT_SLOT})`);
    const { ring, droppedTriangles } = oneRings({ particleCount: particles.length, triangles: local });
    droppedRingTriangles += droppedTriangles;
    for (let p = 0; p < particles.length; p++) {
      slots[v0 + p] = e.set.slot(particles[p]);
      for (let k = 0; k < RING; k++) (k < 4 ? ring0 : ring1)[4 * (v0 + p) + (k & 3)] = e.set.slot(particles[ring[RING * p + k]]);
    }
    for (let k = 0; k < local.length; k++) index[t0 + k] = v0 + local[k];
    v0 += particles.length;
    t0 += local.length;
  }
  const geometry = new THREE.BufferGeometry();
  // Placed in the vertex shader; the attribute only gives the vertex count
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * V), 3));
  geometry.setAttribute(TET_ATTRIBUTES.slot, new THREE.Float32BufferAttribute(slots, 1));
  geometry.setAttribute(TET_ATTRIBUTES.ring0, new THREE.Float32BufferAttribute(ring0, 4));
  geometry.setAttribute(TET_ATTRIBUTES.ring1, new THREE.Float32BufferAttribute(ring1, 4));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return { geometry, triangles: T, droppedRingTriangles };
}

/**
 * Draws tet bodies (World.addTets) as their boundary surfaces straight from the solver's body buffer (STE-3658
 * D5, 2026-12-05), on ClothMesh's pattern: one mesh for any number of bodies, each vertex a surface particle
 * placed in the vertex shader at its slot, with no readback. Any tet list: the faces of exactly one tet
 * (tetSurface), so faces two tets share are never drawn and separate bodies are separate closed surfaces. A
 * vertex's normal is the area-weighted normal of its particle's one-ring on the surface (up to 8 neighbours, as
 * ClothMesh's; `droppedRingTriangles` counts what did not fit), so the normals are smooth everywhere: a lattice
 * cube's edges and corners are shaded round while its outline stays sharp. The material is one-sided (the
 * surfaces are closed and wound outward). Leave the mesh at the identity transform: positions are world
 * positions. Once any of its bodies is removed it draws nothing (their slots may be another set's): make one
 * mesh for each group removed together.
 */
export class TetMesh extends THREE.Mesh<THREE.BufferGeometry, THREE.NodeMaterial> {
  readonly world: World;
  readonly elements: readonly TetElements[];
  readonly offset: number;
  /** Boundary triangles drawn. */
  readonly triangles: number;
  /** Triangles left out of the surface vertices' 8-neighbour rings, counted at each vertex (those normals are a coarser fan's). */
  readonly droppedRingTriangles: number;
  private disposed = false;

  constructor(world: World, tets: TetElements | readonly TetElements[], options: TetMeshOptions = {}) {
    world.assertLive('TetMesh');
    if (!world.bodyAttribute) throw new Error('TetMesh: the world has no body attribute (create it with a renderer)');
    if (!world.maxParticles) throw new Error('TetMesh: the world has no particle region (create it with maxParticles)');
    const elements = Array.isArray(tets) ? [...(tets as readonly TetElements[])] : [tets as TetElements];
    if (!elements.length) throw new Error('TetMesh: at least one TetElements');
    for (const e of elements) {
      if (e === null || typeof e !== 'object' || e.world !== world || !e.holding) throw new Error('TetMesh: every TetElements must be live tets of this world');
    }
    const offset = options.offset ?? 0;
    if (typeof offset !== 'number' || !(offset >= 0) || !Number.isFinite(offset)) throw new RangeError(`TetMesh: offset is finite and at least 0 (m), not ${String(offset)}`);
    const { geometry, triangles, droppedRingTriangles } = tetGeometry(elements);
    let material = options.material ?? new THREE.MeshStandardNodeMaterial();
    if (claimed.has(material)) material = material.clone();
    claimed.add(material);
    super(geometry, material);
    this.world = world;
    this.elements = elements;
    this.offset = offset;
    this.triangles = triangles;
    this.droppedRingTriangles = droppedRingTriangles;
    const bodies = storage(world.bodyAttribute, 'vec4', world.solver.bodyCapacity * VEC4_PER_BODY).toReadOnly();
    const at = (slot: THREE.Node<'float'>) => bodies.element(uint(slot).mul(VEC4_PER_BODY).add(B_POS / 4)).xyz as unknown as Vec3;
    const ring0 = attribute(TET_ATTRIBUTES.ring0, 'vec4');
    const ring1 = attribute(TET_ATTRIBUTES.ring1, 'vec4');
    const own = at(attribute(TET_ATTRIBUTES.slot, 'float'));
    const around = [ring0.x, ring0.y, ring0.z, ring0.w, ring1.x, ring1.y, ring1.z, ring1.w].map((slot) => at(slot).sub(own));
    let normal: Vec3 = cross(around[0], around[1]);
    for (let k = 1; k + 1 < RING; k++) normal = normal.add(cross(around[k], around[k + 1]));
    // A zero sum (no ring) moves nothing rather than dividing by 0
    const unit = normal.div(max(length(normal), 1e-30)) as Vec3;
    material.positionNode = offset > 0 ? own.add(unit.mul(offset)) : own;
    material.normalNode = transformNormalToView(normalize(varying(normal)));
    material.side = THREE.FrontSide;
    this.frustumCulled = false;
    geometry.addEventListener('dispose', () => {
      this.disposed = true;
    });
  }

  onBeforeRender = (): void => {
    this.world.assertLive('TetMesh render');
    if (this.disposed) throw new Error('TetMesh: geometry was disposed; remove the mesh from the scene');
    this.world.flushCommands();
    if (!this.elements.every((e) => e.holding)) this.geometry.setDrawRange(0, 0);
  };
}
