// On foot in examples/car.html: the walking character seen through its own eyes. Input: car.ts. Physics: src/lib/character.ts.
import * as THREE from 'three/webgpu';
import { CharacterController, type Body, type QuerySnapshot, type World } from 'three-avbd';
import type { Cue, CueKind } from './car-sound.ts';
import { type BlockSet, type Car, GROUP, turnBy, type V3 } from './car-scene.ts';
import { RUNWAY } from './car-view.ts';

const EYE = 1.66, WALK = 2.3, RUN = 5, JUMP = 4.4, REACH = 2.4;
/** Beside the doors, then the bed, behind and in front: from the truck's ground centre, +x its left, +z forward. */
const DOORS: readonly V3[] = [[1.5, 0, 0.3], [-1.5, 0, 0.3], [1.5, 0, -1.8], [-1.5, 0, -1.8], [0, 0, -3.6], [0, 0, 3.6]];

export interface Stride { forward: number; right: number; run: boolean; jump: boolean }

export class OnFoot {
  out = false;
  /** Which way it looks: `yaw` about +y from +z, `pitch` up from level (rad). */
  yaw = 0;
  pitch = 0;
  /** Footfalls since they were last taken. */
  readonly cues: Cue[] = [];
  readonly who: CharacterController;
  private readonly car: Car;
  private readonly surfaces = new Map<Body, CueKind>();
  private pace: V3 = [0, 0, 0];
  private strides = 0;
  private bob = 0;
  private eyeAt = 0;
  private dropped = 0;

  constructor(world: World, car: Car, sets: readonly BlockSet[]) {
    this.car = car;
    // Its capsule waits under the ground: a body added later would build its shaders in the middle of the drive.
    // It climbs what the truck leaves in the hole: blocks on end and on edge. The tyres collide as balls, wider than they are drawn, and the body covers them
    this.who = new CharacterController(world, { position: [0, -40, 0], collidesWith: GROUP.world | GROUP.body, stepHeight: 0.5 });
    for (const s of sets) for (const b of s.bodies) this.surfaces.set(b, s.kind === 'crate' ? 'step-wood' : 'step-stone');
    for (const b of car.bodies) this.surfaces.set(b, 'step-metal');
  }

  private beside(local: V3): V3 {
    const { chassis, shellAt, shellTurn } = this.car, p = turnBy(shellTurn, local), d = turnBy(chassis.rotation, [p[0] + shellAt[0], p[1] + shellAt[1], p[2] + shellAt[2]]);
    return [0, 1, 2].map((i) => chassis.position[i] + d[i]) as V3;
  }

  /** Out of the truck, where there is room to stand. False when it is hemmed in. */
  leave(scene: QuerySnapshot): boolean {
    const { who } = this;
    for (const door of DOORS) {
      const at = this.beside(door), high = 1.5;
      const hit = scene.sweep({ type: 'capsule', radius: who.radius + 0.05, height: who.height - 2 * who.radius }, { position: [at[0], high + who.height / 2 + 0.05, at[2]], rotation: [0, 0, 0, 1] }, [0, -1, 0], high + 0.5, { ignore: [who.body!], collidesWith: who.collidesWith });
      if (!hit || hit.startedOverlapping || hit.normal[1] < 0.8) continue;
      who.teleport([at[0], high - hit.distance + 0.05, at[2]]);
      const f = this.car.forward;
      this.yaw = Math.atan2(f[0], f[2]);
      this.pitch = -0.04;
      this.pace = [0, 0, 0];
      this.eyeAt = who.position[1];
      this.out = true;
      return true;
    }
    return false;
  }

  /** Whether the truck is close enough to get back into. */
  get near(): boolean {
    const p = this.who.position;
    return this.out && [0.3, -1.8].some((z) => { const c = this.beside([0, 0, z]); return Math.hypot(p[0] - c[0], p[2] - c[2]) < REACH; });
  }

  enter(): void {
    this.out = false;
    this.who.teleport([0, -40, 0]);
  }

  /** Before each World step. */
  step(scene: QuerySnapshot, dt: number, { forward, right, run, jump }: Stride): void {
    const { who } = this, size = Math.hypot(forward, right), speed = (run ? RUN : WALK) / Math.max(1, size);
    const sin = Math.sin(this.yaw), cos = Math.cos(this.yaw), ease = 1 - Math.exp(-dt * 11);
    // +z is ahead at yaw 0, and its right is -x
    const want: V3 = [(forward * sin - right * cos) * speed, 0, (forward * cos + right * sin) * speed];
    this.pace = this.pace.map((v, i) => v + (want[i] - v) * ease) as V3;
    const stood = who.ground === 'ground', falling = -who.velocity[1], before = who.position;
    who.step(scene, dt, { walk: this.pace, ...(jump ? { jump: JUMP } : {}) });
    this.yaw += who.turned;
    const after = who.position, on = who.ground === 'ground';
    if (on && !stood && falling > 1.5) { this.fall(Math.min(1, falling / 6)); this.dropped = Math.min(0.16, falling * 0.025); this.strides = 0; }
    if (!on) return;
    // A footfall every stride, longer at a run
    const gone = Math.hypot(after[0] - before[0], after[2] - before[2]), pace = gone / dt;
    this.strides += gone / (0.62 + 0.085 * pace);
    this.bob += (Math.min(1, pace / WALK) - this.bob) * (1 - Math.exp(-dt * 8));
    if (this.strides >= 1) { this.strides -= 1; this.fall(Math.min(1, 0.35 + pace * 0.09)); }
  }

  private fall(power: number): void {
    const { groundBody, position } = this.who;
    const ground = Math.abs(position[0]) < RUNWAY ? 'step-stone' : 'step-dirt';
    this.cues.push({ kind: (groundBody && this.surfaces.get(groundBody)) ?? ground, at: [...position], power });
  }

  /** The camera at its eyes. Steps are climbed at once, so the height it is drawn at follows. */
  view(camera: THREE.PerspectiveCamera, dt: number): void {
    const p = this.who.position, sin = Math.sin(this.yaw), cos = Math.cos(this.yaw), level = Math.cos(this.pitch);
    this.eyeAt = this.who.ground === 'air' ? p[1] : this.eyeAt + (p[1] - this.eyeAt) * (1 - Math.exp(-dt * 13));
    this.dropped *= Math.exp(-dt * 7);
    const up = this.bob * 0.024 * Math.cos(this.strides * 2 * Math.PI + Math.PI);
    camera.position.set(p[0], this.eyeAt + EYE + up - this.dropped, p[2]);
    camera.lookAt(camera.position.x + sin * level, camera.position.y + Math.sin(this.pitch), camera.position.z + cos * level);
    const pace = Math.hypot(this.pace[0], this.pace[2]);
    camera.fov += (62 + Math.max(0, pace - WALK) * 2.2 - camera.fov) * (1 - Math.exp(-dt * 6));
    camera.updateProjectionMatrix();
  }
}
