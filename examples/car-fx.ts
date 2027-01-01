// What flies off in examples/car.html: dust where mortar gives and blocks land, crumbs of the block itself, tyre smoke.
// Reads the last poses the World read back, and says what should be heard (car-sound.ts).
import * as THREE from 'three/webgpu';
import type { Body, Joint } from 'three-avbd';
import { Smoke } from './car/smoke.ts';
import { CAR, turnBy, type BlockSet, type Car, type RoadProfile, type V3 } from './car-scene.ts';
import type { Cue } from './car-sound.ts';

type Kind = BlockSet['kind'];
const DUST: Record<Kind, THREE.Color> = { concrete: new THREE.Color(0.5, 0.48, 0.45), brick: new THREE.Color(0.46, 0.31, 0.24), crate: new THREE.Color(0.42, 0.35, 0.26) };
const CRUMB: Record<Kind, THREE.Color> = { concrete: new THREE.Color(0.46, 0.45, 0.43), brick: new THREE.Color(0.42, 0.15, 0.09), crate: new THREE.Color(0.52, 0.36, 0.2) };

let seed = 77;
const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
const either = () => random() * 2 - 1;

interface Crumb { at: THREE.Vector3; velocity: THREE.Vector3; turn: THREE.Quaternion; spin: THREE.Vector3; size: THREE.Vector3 }

/** Lumps of broken block: thrown, bounced and left where they stop. No bodies: nothing pushes back on them. */
class Crumbs {
  readonly mesh: THREE.InstancedMesh;
  private readonly live = new Map<number, Crumb>();
  private next = 0;
  private readonly matrix = new THREE.Matrix4();
  private readonly step = new THREE.Quaternion();

  private readonly capacity: number;

  constructor(capacity: number) {
    this.capacity = capacity;
    const g = new THREE.IcosahedronGeometry(0.5, 1), p = g.getAttribute('position'), moved = new Map<string, number>();
    for (let i = 0; i < p.count; i++) {
      const key = [p.getX(i), p.getY(i), p.getZ(i)].map((v) => v.toFixed(3)).join();
      const s = moved.get(key) ?? 0.62 + random() * 0.6;
      moved.set(key, s);
      p.setXYZ(i, p.getX(i) * s, p.getY(i) * s, p.getZ(i) * s);
    }
    g.computeVertexNormals();
    this.mesh = new THREE.InstancedMesh(g, new THREE.MeshStandardNodeMaterial({ roughness: 0.95 }), capacity);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = this.mesh.receiveShadow = true;
    const away = new THREE.Matrix4().makeScale(0, 0, 0).setPosition(0, -9, 0), white = new THREE.Color(1, 1, 1);
    for (let i = 0; i < capacity; i++) { this.mesh.setMatrixAt(i, away); this.mesh.setColorAt(i, white); }
  }

  add(at: readonly number[], velocity: readonly number[], count: number, colour: THREE.Color, shade: THREE.Color): void {
    for (let n = 0; n < count; n++) {
      const i = this.next, s = 0.014 + random() ** 4 * 0.07, share = 0.4 + random() * 0.8;
      this.next = (i + 1) % this.capacity;
      this.live.set(i, {
        at: new THREE.Vector3(at[0] + either() * 0.16, Math.max(0.05, at[1] + either() * 0.12), at[2] + either() * 0.12),
        velocity: new THREE.Vector3(velocity[0] * share + either() * 1.5, velocity[1] * share + random() * 2.2, velocity[2] * share + either() * 1.5),
        turn: new THREE.Quaternion(either(), either(), either(), either()).normalize(), spin: new THREE.Vector3(either(), either(), either()).multiplyScalar(14),
        size: new THREE.Vector3(s * (1 + random() * 0.7), s * (0.7 + random() * 0.5), s),
      });
      this.mesh.setColorAt(i, shade.copy(colour).multiplyScalar(0.75 + random() * 0.5));
    }
    if (count) this.mesh.instanceColor!.needsUpdate = true;
  }

  update(dt: number): void {
    if (!this.live.size) return;
    for (const [i, c] of this.live) {
      c.velocity.y -= 9.81 * dt;
      c.at.addScaledVector(c.velocity, dt);
      const speed = c.spin.length(), low = c.size.y * 0.32;
      if (speed > 1e-3) c.turn.premultiply(this.step.setFromAxisAngle(c.spin.clone().divideScalar(speed), speed * dt)).normalize();
      if (c.at.y < low) {
        c.at.y = low;
        if (c.velocity.y < 0) c.velocity.y *= -0.3;
        const drag = Math.exp(-6 * dt);
        c.velocity.x *= drag; c.velocity.z *= drag;
        // It rolls as it slides
        c.spin.set(c.velocity.z, 0, -c.velocity.x).multiplyScalar(1 / Math.max(low * 2, 0.02));
        if (c.velocity.lengthSq() < 0.02) this.live.delete(i);
      }
      this.mesh.setMatrixAt(i, this.matrix.compose(c.at, c.turn, c.size));
    }
    this.mesh.instanceMatrix.needsUpdate = true;
  }
}

export class CarFx {
  readonly group = new THREE.Group();
  /** What struck since `update` was last called, hardest first. */
  readonly cues: Cue[] = [];
  private readonly smoke = new Smoke({ capacity: 900, ground: 0, thinning: 0.8 });
  private readonly crumbs = new Crumbs(1400);
  private readonly shade = new THREE.Color();
  private readonly blocks: { body: Body; kind: Kind; mass: number; last: V3 }[];
  private readonly kinds = new Map<Body, Kind>();
  private broken: { at: V3; kind: Kind }[] = [];
  private quiet = { slam: 1, collapse: 1, hit: 1 };
  private carLast: V3 = [0, 0, 0];
  /** How fast each tyre slides over the ground (m/s), as last read. */
  slide = 0;

  private readonly renderer: THREE.WebGPURenderer;
  private readonly car: Car;
  private readonly track: RoadProfile;

  constructor(renderer: THREE.WebGPURenderer, car: Car, sets: readonly BlockSet[], sun: { x: number; y: number; z: number }, track?: RoadProfile) {
    this.renderer = renderer;
    this.car = car;
    this.track = track;
    const density: Record<Kind, number> = { concrete: 1300, brick: 1700, crate: 110 };
    this.blocks = sets.flatMap((s) => s.bodies.map((body) => ({ body, kind: s.kind, mass: density[s.kind] * s.size[0] * s.size[1] * s.size[2], last: [0, 0, 0] as V3 })));
    for (const b of this.blocks) this.kinds.set(b.body, b.kind);
    this.smoke.setLight(sun, new THREE.Color(1.5, 1.36, 1.16), new THREE.Color(0.42, 0.48, 0.56));
    this.smoke.userData.overlay = true;
    this.group.add(this.smoke, this.crumbs.mesh);
  }

  /** A joint of mortar gave way (World.onBreak). */
  gave(joint: Joint): void {
    const { a, b } = joint;
    this.broken.push({ at: [0, 1, 2].map((i) => (a.position[i] + b.position[i]) / 2) as V3, kind: this.kinds.get(b) ?? 'concrete' });
  }

  private puff(at: readonly number[], kind: Kind, amount: number, velocity: readonly number[] = [0, 0, 0]): void {
    this.smoke.puff({
      point: { x: at[0], y: Math.max(0.15, at[1]), z: at[2] }, direction: { x: velocity[0], y: Math.abs(velocity[1]) + 1.2, z: velocity[2] },
      count: Math.max(1, Math.round(amount * 7)), speed: 1 + Math.hypot(...velocity) * 0.4, spread: 0.6, size: 0.2 + amount * 0.2, grow: 6,
      lifetime: 2 + amount * 2, drag: 2, rise: -0.05, opacity: 0.42 + amount * 0.2, color: DUST[kind],
    });
  }

  /** What a whole wall lets go of at once: a cloud thrown the way the car goes, and a skirt that rolls out along the ground. */
  private cloud(at: V3, kind: Kind, velocity: readonly number[]): void {
    const p = this.car.chassis.position, middle = { x: (at[0] + p[0]) / 2, y: 1.1, z: at[2] };
    this.smoke.puff({ point: middle, direction: { x: velocity[0], y: 3, z: velocity[2] }, count: 26, speed: 5, spread: 0.7, size: 0.6, grow: 4.5, lifetime: 4.2, drag: 1.7, rise: -0.04, opacity: 0.5, color: DUST[kind] });
    this.smoke.puff({ point: { ...middle, y: 0.25 }, count: 26, speed: 4.6, ring: 0.16, size: 0.45, grow: 5, lifetime: 3.6, drag: 2.1, rise: 0, opacity: 0.4, color: DUST[kind] });
  }

  /** After each read, `dt` seconds of the scene after the last. */
  update(dt: number): void {
    this.cues.length = 0;
    if (dt <= 0) return;
    for (const k of ['slam', 'collapse', 'hit'] as const) this.quiet[k] += dt;
    // The car: how much speed the blow took off it
    const v = this.car.chassis.velocity, lost = Math.hypot(v[0] - this.carLast[0], v[1] - this.carLast[1], v[2] - this.carLast[2]), nose = turnBy(this.car.chassis.rotation, turnBy(this.car.shellTurn, [0, 0, 2.9]));
    this.carLast = [v[0], v[1], v[2]];
    if (lost > 0.55 && this.quiet.slam > 0.09) { this.cues.push({ kind: 'slam', at: [0, 1, 2].map((i) => this.car.chassis.position[i] + nose[i]), power: Math.min(1, 0.25 + lost / 3.2) }); this.quiet.slam = 0; }
    // Mortar: dust from the joints that gave, thinned out when hundreds go at once
    if (this.broken.length) {
      const every = Math.max(1, Math.ceil(this.broken.length / 14));
      for (let i = 0; i < this.broken.length; i += every) { const b = this.broken[i]; this.puff(b.at, b.kind, 0.4); this.crumbs.add(b.at, [v[0] * 0.3, 0.6, v[2] * 0.3], 5, CRUMB[b.kind], this.shade); }
      if (this.broken.length > 9 && this.quiet.collapse > 0.35) { this.cues.push({ kind: 'collapse', at: this.broken[0].at, power: Math.min(1, 0.35 + this.broken.length / 70) }); this.quiet.collapse = 0; this.cloud(this.broken[0].at, this.broken[0].kind, v); }
      this.broken = [];
    }
    // Blocks: a sudden change of speed is a blow
    const blows: { at: readonly number[]; velocity: readonly number[]; kind: Kind; energy: number }[] = [];
    for (const b of this.blocks) {
      const w = b.body.velocity, d = Math.hypot(w[0] - b.last[0], w[1] - b.last[1] + 9.81 * dt, w[2] - b.last[2]);
      if (d > 1.1) blows.push({ at: b.body.position, velocity: w, kind: b.kind, energy: 0.5 * b.mass * d * d });
      b.last = [w[0], w[1], w[2]];
    }
    blows.sort((a, b) => b.energy - a.energy);
    for (const b of blows.slice(0, 7)) {
      const power = Math.min(1, (b.energy / 700) ** 0.5);
      this.puff(b.at, b.kind, 0.15 + power * 0.7, b.velocity);
      this.crumbs.add(b.at, b.velocity, Math.round(1 + power * 7), CRUMB[b.kind], this.shade);
    }
    if (this.quiet.hit > 0.03) for (const b of blows.slice(0, 2)) { this.cues.push({ kind: b.kind, at: b.at, power: Math.min(1, (b.energy / 900) ** 0.5) }); this.quiet.hit = 0; }
    // Tyres: what the tread does against the ground
    this.slide = 0;
    for (const c of this.car.corners) {
      const p = c.wheel.position, ground = this.track?.height(p[2], p[0]) ?? 0;
      if (p[1] >= ground + CAR.radius + 0.06) continue;
      const across = turnBy(c.hub.rotation, [1, 0, 0]), u = c.wheel.velocity, along = [across[2] * -1, 0, across[0]], spin = c.wheel.angularVelocity;
      const turning = (spin[0] * across[0] + spin[1] * across[1] + spin[2] * across[2]) * CAR.radius;
      const slip = Math.hypot(u[0] * along[0] + u[2] * along[2] - turning, u[0] * across[0] + u[2] * across[2]);
      this.slide = Math.max(this.slide, slip);
      if (slip > 3.2 && random() < 0.55) {
        this.smoke.puff({ point: { x: p[0], y: ground + 0.12, z: p[2] }, direction: { x: -u[0] * 0.2, y: 1, z: -u[2] * 0.2 }, count: 1, speed: 0.9, spread: 0.6, size: 0.2, grow: 6, lifetime: 1.5, drag: 1.6, rise: 0.25, opacity: Math.min(0.24, slip * 0.022), color: 0xb9b5ae });
      }
    }
    this.crumbs.update(dt);
    this.smoke.update(this.renderer, dt);
  }

  dispose(): void { this.smoke.dispose(); this.crumbs.mesh.geometry.dispose(); (this.crumbs.mesh.material as THREE.Material).dispose(); }
}
