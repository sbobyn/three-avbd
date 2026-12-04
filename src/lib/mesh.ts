// BodyMesh: a Three.js mesh drawing a world's bodies straight from the solver's body buffer
// (as the demo's ../app3d/gpu-bodies3d.ts): one instance per body, placed, turned and sized in
// the vertex shader from the buffer the solver writes. No copies, no readback. ParticleMesh does
// the same for the particle region (D1-7): one small sphere per particle slot.

import { abs, cross, instanceIndex, materialColor, max, min, normalGeometry, normalize, positionGeometry, select, sign, storage, transformNormalToView, uint, varying, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { B_POS, B_ROT, B_SIZE, BODY_FLOATS } from '../avbd3d/gpu/layout.ts';
import type { HullShape } from '../avbd3d/shapes.ts';
import { assertOwner } from './identity.ts';
import { BodyLifecycleError } from './lifecycle.ts';
import type { ParticleSet } from './particles.ts';
import type { Body, World } from './world.ts';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;

const VEC4_PER_BODY = BODY_FLOATS / 4;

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
   * Which bodies to draw: a shape (every body of it, as they come and go), a hull shape (every
   * body made from it), a list, or a test. Default: every box.
   */
  bodies?: 'box' | 'sphere' | 'capsule' | HullShape | Body[] | ((body: Body) => boolean);
  /**
   * The shape drawn for each body, at unit size: scaled by the body's size (a unit box, or a
   * sphere of diameter 1, fits the body exactly). Default: a box, a sphere for 'sphere', the
   * hull itself (hullGeometry) for a hull shape, a unit capsule for 'capsule'.
   *
   * 'capsule' draws differently: a size would squash the caps, so the geometry is a unit capsule
   * along y (radius 0.5, straight part y from -0.5 to 0.5, as THREE.CapsuleGeometry(0.5, 1)) whose
   * straight part is stretched to the body's segment and whose caps are moved to its ends and
   * scaled by its diameter only.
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
  private readonly ids: THREE.StorageInstancedBufferAttribute;
  private readonly colors: THREE.StorageInstancedBufferAttribute;
  private readonly which: BodyMeshOptions['bodies'];
  private drawnVersion = -1;
  private readonly colorIds: Uint32Array;
  private readonly includeDisabled: boolean;
  private disposed = false;

  constructor(world: World, options: BodyMeshOptions = {}) {
    world.assertLive('BodyMesh');
    if (!world.bodyAttribute) throw new Error('BodyMesh: the world has no body attribute (create it with a renderer)');
    const n = world.maxBodies;
    const which = options.bodies ?? 'box';
    const source =
      options.geometry ??
      (which === 'sphere' ? new THREE.IcosahedronGeometry(0.5, 3)
        : which === 'capsule' ? new THREE.CapsuleGeometry(0.5, 1, 8, 16)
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
    this.includeDisabled = options.includeDisabled ?? false;
    this.colorIds = new Uint32Array(n);

    // Each instance's body, then the body's record in the solver's buffer
    this.ids = new THREE.StorageInstancedBufferAttribute(new Uint32Array(n), 1);
    this.colors = new THREE.StorageInstancedBufferAttribute(new Float32Array(n * 4), 4);
    const bodies = storage(world.bodyAttribute, 'vec4', n * VEC4_PER_BODY).toReadOnly();
    const body = storage(this.ids, 'uint', n).toReadOnly().element(instanceIndex);
    const base = body.mul(VEC4_PER_BODY);
    const pos = bodies.element(base.add(B_POS / 4));
    const rot = bodies.element(base.add(B_ROT / 4)) as unknown as Vec4;
    const size = bodies.element(base.add(B_SIZE / 4)).xyz as unknown as Vec3;
    if (which === 'capsule') {
      // A capsule's record (layout.ts SHAPE_CAPSULE): radius size.x / 2, half segment size.y / 2 - radius.
      // The unit capsule's straight part (|y| <= 0.5) spans the segment; each cap keeps its shape,
      // scaled by the diameter and moved to its end. Normals are the geometry's, turned.
      const diameter = size.x;
      const segment = max(size.y.sub(diameter), 0);
      const y = positionGeometry.y;
      const along = min(abs(y), 0.5).mul(segment).add(max(abs(y).sub(0.5), 0).mul(diameter)).mul(sign(y));
      material.positionNode = rotate(rot, vec3(positionGeometry.x.mul(diameter), along, positionGeometry.z.mul(diameter))).add(pos.xyz);
      material.normalNode = transformNormalToView(normalize(varying(rotate(rot, normalGeometry))));
    } else {
      material.positionNode = rotate(rot, positionGeometry.mul(size)).add(pos.xyz);
      // The normal turned with the body (worked out in the vertex stage, where the body's record
      // is at hand, and interpolated); divided by the size first, so a stretched shape's normals
      // stay square to its faces
      material.normalNode = transformNormalToView(normalize(varying(rotate(rot, normalGeometry.div(size)))));
    }
    // Colour per body (setColor), else the material's own
    const paint = storage(this.colors, 'vec4', n).toReadOnly().element(body);
    material.colorNode = select(paint.w.greaterThan(0.5), paint.rgb, materialColor.rgb) as unknown as THREE.Node<'color'>;
    this.frustumCulled = false;
    const releaseIds = world.ownStorageAttribute(this.ids);
    const releaseColors = world.ownStorageAttribute(this.colors);
    geometry.addEventListener('dispose', () => {
      this.disposed = true;
      releaseIds();
      releaseColors();
    });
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
    const all = this.world.bodies;
    const selected =
      Array.isArray(w) ? w.filter((b) => b.world === this.world && b.alive)
      : typeof w === 'function' ? all.filter(w)
      : isHull(w) ? all.filter((b) => b.hull === w)
      : all.filter((b) => b.shape === w);
    const list = selected.filter(body => body.alive && (this.includeDisabled || body.enabled));
    const paint = this.colors.array as Float32Array;
    for (const body of all) if (this.colorIds[body.index] !== body.id) {
      paint.fill(0, body.index * 4, body.index * 4 + 4);
      this.colorIds[body.index] = body.id;
      this.colors.needsUpdate = true;
    }
    (this.ids.array as Uint32Array).set(list.map((b) => b.index));
    this.ids.needsUpdate = true;
    this.geometry.instanceCount = list.length;
    this.drawnVersion = this.world.version;
  }

  onBeforeRender = (): void => {
    this.world.assertLive('BodyMesh render');
    if (this.disposed) throw new Error('BodyMesh: geometry was disposed; remove the mesh from the scene');
    this.world.flushCommands();
    if (this.drawnVersion !== this.world.version) this.refresh();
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
