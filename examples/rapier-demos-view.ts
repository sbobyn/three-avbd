// Draws a Stage (rapier-demos-scenes.ts) the same way for both engines: instanced shapes placed in the vertex shader
// from a buffer of body poses. three-avbd's side reads the solver's own buffer; Rapier's is filled from its worker.
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js';
import { abs, cross, float, fwidth, instanceIndex, length, max, min, mix, normalGeometry, normalize, positionGeometry, positionWorld, saturate, sign, smoothstep, step, storage, transformNormalToView, uniform, varying, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { type BodySpec, compose, type Q4, type Stage, turnBy, type V3 } from './rapier-demos-scenes.ts';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;
type Kind = 'box' | 'ball' | 'capsule' | 'hull';

/** Where the poses are: `stride` vec4s a body, its position in the first and its rotation in vec4 `turn`. */
export interface Poses { attribute: THREE.StorageInstancedBufferAttribute; stride: number; turn: number }
/** A drawn piece: the body's slot in the poses, and that slot's frame in the scene body's frame. */
export interface Placed { slot: number; at: V3; turn: Q4; parts: BodySpec['parts'] }

const PAPER = 0xdedcd6;
const PALETTE = [0xd97b5f, 0xe5b85f, 0x7199c4, 0x86b48b, 0xe3dccd, 0x5d7690, 0xcb98a8, 0x9cbcb8].map(c => new THREE.Color(c));
const FLOATS = 16;

const rotate = (q: Vec4, v: Vec3): Vec3 => { const t = cross(q.xyz, v).mul(2); return v.add(t.mul(q.w)).add(cross(q.xyz, t)); };

/** The big fixed box a scene stands on, drawn as a floor. */
const isFloor = (b: BodySpec): boolean => {
  const [p] = b.parts;
  return b.type === 'fixed' && b.parts.length === 1 && p.shape.kind === 'box' && p.shape.half[0] >= 5 && p.shape.half[1] <= 1;
};

class Instances {
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.MeshStandardNodeMaterial>;
  private readonly data: THREE.StorageInstancedBufferAttribute;
  count = 0;
  readonly capacity: number;

  constructor(kind: Kind, source: THREE.BufferGeometry, capacity: number, poses: Poses) {
    this.capacity = capacity;
    this.data = new THREE.StorageInstancedBufferAttribute(new Float32Array(capacity * FLOATS), 4);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = source.index;
    geometry.setAttribute('position', source.getAttribute('position'));
    geometry.setAttribute('normal', source.getAttribute('normal'));
    geometry.instanceCount = 0;
    const all = storage(this.data, 'vec4', capacity * 4).toReadOnly(), mine = instanceIndex.mul(4);
    const place = all.element(mine), turn = all.element(mine.add(1)) as unknown as Vec4, size = all.element(mine.add(2)).xyz as unknown as Vec3;
    const paint = varying(all.element(mine.add(3)).xyz) as unknown as Vec3;
    const bodies = storage(poses.attribute, 'vec4', poses.attribute.count).toReadOnly(), base = place.w.toUint().mul(poses.stride);
    const at = bodies.element(base).xyz as unknown as Vec3, spin = bodies.element(base.add(poses.turn)) as unknown as Vec4;
    const world = (v: Vec3) => rotate(spin, rotate(turn, v).add(place.xyz as unknown as Vec3)).add(at);
    const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.62, metalness: 0 });
    let colour: Vec3 = paint;
    if (kind === 'capsule') {
      // As BodyMesh: the straight part stretches, the caps keep their shape. size: diameter, half length
      const y = positionGeometry.y, along = min(abs(y), 0.5).mul(size.y.mul(2)).add(max(abs(y).sub(0.5), 0).mul(size.x)).mul(sign(y));
      material.positionNode = world(vec3(positionGeometry.x.mul(size.x), along, positionGeometry.z.mul(size.x)));
      material.normalNode = transformNormalToView(normalize(varying(rotate(spin, rotate(turn, normalGeometry)))));
    } else {
      material.positionNode = world(positionGeometry.mul(size));
      material.normalNode = transformNormalToView(normalize(varying(rotate(spin, rotate(turn, normalGeometry.div(size))))));
      if (kind === 'box') {
        // A fine darker rim, so boxes of one colour read apart; it fades out before it would shimmer
        const p = varying(positionGeometry.mul(size)) as unknown as Vec3, half = varying(size.mul(0.5)) as unknown as Vec3;
        const gap = half.sub(abs(p)).add(step(0.5, abs(varying(normalGeometry) as unknown as Vec3)).mul(1e6));
        const edge = min(gap.x, min(gap.y, gap.z)), width = min(half.x, min(half.y, half.z)).mul(0.1), pixel = max(fwidth(edge), 1e-5);
        const rim = float(1).sub(smoothstep(width.sub(pixel), width.add(pixel), edge)).mul(saturate(width.div(pixel).mul(0.8)));
        colour = mix(paint, paint.mul(0.6), rim) as unknown as Vec3;
      } else if (kind === 'ball') {
        // A pale band shows how it turns
        const y = varying(positionGeometry.y) as unknown as THREE.Node<'float'>, pixel = max(fwidth(y), 1e-4);
        const band = float(1).sub(smoothstep(float(0.09).sub(pixel), float(0.09).add(pixel), abs(y))).mul(saturate(float(0.09).div(pixel)));
        colour = mix(paint, mix(paint, vec3(1, 0.98, 0.94), 0.6), band) as unknown as Vec3;
      }
    }
    material.colorNode = colour as unknown as THREE.Node<'color'>;
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = this.mesh.receiveShadow = true;
  }

  add(slot: number, at: V3, turn: Q4, size: V3, colour: THREE.Color): void {
    if (this.count >= this.capacity) return;
    (this.data.array as Float32Array).set([...at, slot, ...turn, ...size, 0, colour.r, colour.g, colour.b, 1], this.count++ * FLOATS);
    this.data.needsUpdate = true;
    this.mesh.geometry.instanceCount = this.count;
  }
  dispose(): void { this.mesh.geometry.dispose(); this.mesh.material.dispose(); }
}

export class StageView {
  readonly scene = new THREE.Scene();
  private readonly shapes = new Map<unknown, Instances>();
  private readonly poses: Poses;
  private readonly spare: number;
  private readonly total: Map<unknown, number>;
  private readonly floors: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardNodeMaterial>[] = [];
  private readonly sun = new THREE.DirectionalLight(0xfff6ea, 2.5);
  private readonly target = new THREE.Vector3();

  constructor(stage: Stage, placed: Placed[][], poses: Poses, spare: number) {
    this.poses = poses;
    this.spare = spare;
    this.scene.background = new THREE.Color(PAPER);
    this.scene.add(new THREE.HemisphereLight(0xf4f7ff, 0xa39c90, 1.35), this.sun, this.sun.target);
    const [eye, look] = stage.view, reach = Math.hypot(eye[0] - look[0], eye[1] - look[1], eye[2] - look[2]);
    this.target.set(...look);
    this.light(stage, reach);
    this.total = new Map();
    stage.bodies.forEach(b => { if (!isFloor(b)) for (const p of [...b.parts, ...b.drawn ?? []]) { const key = p.shape.kind === 'hull' ? p.shape.points : p.shape.kind; this.total.set(key, (this.total.get(key) ?? 0) + 1); } });
    stage.bodies.forEach((b, i) => { if (isFloor(b)) this.floor(b, reach); else this.add(b, placed[i], i); });
  }

  /** One shadowed sun, its shadow map fitted to what moves. */
  private light(stage: Stage, reach: number): void {
    const box = new THREE.Box3();
    for (const b of stage.bodies) if (!isFloor(b)) box.expandByPoint(new THREE.Vector3(...b.at));
    const middle = box.getCenter(new THREE.Vector3()), radius = Math.min(box.getSize(new THREE.Vector3()).length() / 2 + reach * 0.12, reach * 1.2);
    this.sun.position.copy(middle).add(new THREE.Vector3(-0.55, 1.15, 0.45).normalize().multiplyScalar(radius * 2));
    this.sun.target.position.copy(middle);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const c = this.sun.shadow.camera;
    c.left = c.bottom = -radius; c.right = c.top = radius; c.near = radius * 0.2; c.far = radius * 4.5;
    this.sun.shadow.normalBias = radius / 1024 * 1.5;
    this.sun.shadow.bias = -0.0004;
    c.updateProjectionMatrix();
  }

  private floor(b: BodySpec, reach: number): void {
    const [{ shape }] = b.parts;
    if (shape.kind !== 'box') return;
    const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.95, transparent: true });
    // Squares that keep to a readable size, thinned to nothing far off
    const cell = 10 ** Math.round(Math.log10(reach / 14)), p = positionWorld.xz.div(cell), pixel = max(fwidth(p), 1e-4);
    const near = min(abs(p.fract().sub(0.5)).sub(0.5).negate().div(pixel).x, abs(p.fract().sub(0.5)).sub(0.5).negate().div(pixel).y);
    const line = float(1).sub(saturate(near)).mul(saturate(float(0.12).div(max(pixel.x, pixel.y)).sub(0.4)));
    material.colorNode = mix(vec3(0.66, 0.655, 0.64), vec3(0.47, 0.465, 0.455), line.mul(0.6)) as unknown as THREE.Node<'color'>;
    const away = length(positionWorld.xz.sub(uniform(new THREE.Vector2(this.target.x, this.target.z))));
    material.opacityNode = float(1).sub(smoothstep(reach * 1.1, reach * 2.6, away));
    const mesh = new THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardNodeMaterial>(new THREE.BoxGeometry(shape.half[0] * 2, shape.half[1] * 2, shape.half[2] * 2), material);
    mesh.position.set(...b.at);
    mesh.receiveShadow = true;
    this.floors.push(mesh);
    this.scene.add(mesh);
  }

  add(b: BodySpec, placed: Placed[], index: number): void {
    const colour = b.color !== undefined ? new THREE.Color(b.color) : b.type === 'fixed' ? new THREE.Color(0xaaa59b) : PALETTE[(Math.imul(index, 2654435761) >>> 16) % PALETTE.length];
    for (const [k, piece] of placed.entries()) {
      const undo: Q4 = [-piece.turn[0], -piece.turn[1], -piece.turn[2], piece.turn[3]];
      for (const { shape, at = [0, 0, 0], turn = [0, 0, 0, 1] as Q4 } of k ? piece.parts : [...piece.parts, ...b.drawn ?? []]) {
        const size: V3 = shape.kind === 'box' ? [shape.half[0] * 2, shape.half[1] * 2, shape.half[2] * 2] : shape.kind === 'ball' ? [shape.radius * 2, shape.radius * 2, shape.radius * 2]
          : shape.kind === 'capsule' ? [shape.radius * 2, shape.half, 1] : [1, 1, 1];
        this.of(shape).add(piece.slot, turnBy(undo, [at[0] - piece.at[0], at[1] - piece.at[1], at[2] - piece.at[2]]), compose(undo, turn), size, colour);
      }
    }
  }

  private of(shape: BodySpec['parts'][number]['shape']): Instances {
    const key = shape.kind === 'hull' ? shape.points : shape.kind;
    let made = this.shapes.get(key);
    if (!made) {
      const few = (this.total.get(key) ?? 0) < 4000;
      let source: THREE.BufferGeometry;
      if (shape.kind === 'box') source = new THREE.BoxGeometry(1, 1, 1);
      else if (shape.kind === 'ball') source = new THREE.IcosahedronGeometry(0.5, few ? 5 : 3);
      else if (shape.kind === 'capsule') source = new THREE.CapsuleGeometry(0.5, 1, few ? 8 : 5, few ? 20 : 12);
      else { const points: THREE.Vector3[] = []; for (let i = 0; i < shape.points.length; i += 3) points.push(new THREE.Vector3(...shape.points.slice(i, i + 3) as V3)); source = new ConvexGeometry(points); }
      made = new Instances(shape.kind, source, (this.total.get(key) ?? 0) + (shape.kind === 'ball' ? this.spare : 0), this.poses);
      this.shapes.set(key, made);
      this.scene.add(made.mesh);
    }
    return made;
  }

  dispose(): void {
    for (const s of this.shapes.values()) s.dispose();
    for (const f of this.floors) { f.geometry.dispose(); f.material.dispose(); }
    this.sun.shadow.dispose();
  }
}
