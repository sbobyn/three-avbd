// A walking character (STE-3787): a capsule that goes where it is told and is stopped, lifted and carried
// by the world, as Rapier's KinematicCharacterController and Jolt's CharacterVirtual. It is not a solved
// body: it moves on the CPU against a QuerySnapshot, and acts on the simulation through ordinary impulses
// (it pushes what it walks into and weighs on what it stands on) and a fixed capsule that follows it.
//
// One step: carry it by the ground it stood on, push it out of anything that moved into it, slide its
// motion along the surfaces near it, climb a step if one stopped it, then keep it on the ground.
// Surfaces come from QuerySnapshot.contacts as planes; the motion is the nearest to the wanted one that
// crosses none of them. docs/API.md "Walking character".

import type { QuerySnapshot, SnapshotContact } from './query-snapshot.ts';
import type { Body, Vec3, World } from './world.ts';

export interface CharacterOptions {
  /** Where its feet are: the lowest point of the capsule. */
  position: Vec3;
  /** Capsule radius (default 0.3 m). */
  radius?: number;
  /** Full height, feet to crown (default 1.8 m; at least twice the radius). */
  height?: number;
  /** Which way is up: a unit vector (default against the world's gravity, or +y without any). */
  up?: Vec3;
  /** Downward acceleration in the air, m/s² (default the world's). */
  gravity?: number;
  /** The steepest ground it stands and walks on, radians from level (default 50°). Steeper ground is a wall to walk into and a slide to land on. */
  maxSlope?: number;
  /** The highest step it climbs without jumping (default 0.35 m). */
  stepHeight?: number;
  /** How far down it follows the ground (stairs, the brow of a hill) before it is falling (default 0.4 m). */
  snapDistance?: number;
  /** The gap it keeps from every surface (default 0.02 m). */
  skin?: number;
  /** How fast it can change its speed in the air, m/s² (default 12). */
  airControl?: number;
  /** Its weight on what it stands on and its push are of a body of this mass, kg (default 75). 0: it acts on nothing. */
  mass?: number;
  /** The most force it pushes a moving body with, N (default 500). */
  pushForce?: number;
  /** Bodies it meets: only those whose collision group is in this mask (default all). */
  collidesWith?: number;
  /** Bodies it passes through. */
  ignore?: readonly Body[];
  /**
   * Keep a fixed capsule in the World where it stands, so that bodies, cloth and particles meet it (default true).
   * `false` in a World with hull bodies, which refuses capsules.
   */
  collider?: boolean;
}

export interface CharacterInput {
  /** The velocity to walk at, m/s; its part along `up` is ignored. */
  walk?: Vec3;
  /** Leave the ground at this speed, m/s (only while it stands on something). */
  jump?: number;
}

export type CharacterGround = 'ground' | 'steep' | 'air';

/** At most this many slides, each on surfaces found afresh. */
const SLIDES = 5;
const SWEEPS = 48;
/** Surfaces are gathered this far past the motion. */
const REACH = 0.06;
/** It stands on ground this much farther than the skin. */
const FOOTING = 0.015;
/** It is pushed out of what it overlaps at no more than this speed, m/s. */
const PUSH_OUT = 6;
/** It weighs on a body with no more than this many times the body's own weight, so a stone does not go through its shelf. */
const LOAD = 10;

const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a: ArrayLike<number>, b: ArrayLike<number>, s = 1): Vec3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const scale = (a: ArrayLike<number>, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const length = (a: ArrayLike<number>): number => Math.sqrt(dot(a, a));
/** q v q⁻¹, or its inverse with `back`. */
function turn(q: ArrayLike<number>, v: ArrayLike<number>, back = false): Vec3 {
  const s = back ? -1 : 1, x = q[0] * s, y = q[1] * s, z = q[2] * s, w = q[3];
  const a = 2 * (y * v[2] - z * v[1]), b = 2 * (z * v[0] - x * v[2]), c = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * a + y * c - z * b, v[1] + w * b + z * a - x * c, v[2] + w * c + x * b - y * a];
}
function number(v: number | undefined, or: number, what: string, min = 0): number {
  const n = v ?? or;
  if (typeof n !== 'number' || !Number.isFinite(n) || n < min) throw new RangeError(`CharacterController: ${what} is a finite number, ${min} or more`);
  return n;
}

/** A half-space the motion must stay in: motion · n ≥ least, corrected along `by`. */
interface Plane { n: Vec3; least: number; by: Vec3; contact: SnapshotContact }

export class CharacterController {
  readonly world: World;
  readonly radius: number;
  readonly height: number;
  readonly up: Vec3;
  maxSlope: number;
  stepHeight: number;
  snapDistance: number;
  airControl: number;
  gravity: number;
  mass: number;
  pushForce: number;
  collidesWith: number;
  ignore: Body[];
  readonly skin: number;
  /** The fixed capsule that follows it in the World, or null (`collider: false`). */
  readonly body: Body | null;

  /** Its velocity in the world, m/s: what it did over the last step. */
  velocity: Vec3 = [0, 0, 0];
  /** What it stands on: ground it can walk, ground too steep to, or nothing. */
  ground: CharacterGround = 'air';
  /** The body it stands on, the surface's normal there and its velocity; null in the air. */
  groundBody: Body | null = null;
  groundNormal: Vec3;
  groundVelocity: Vec3 = [0, 0, 0];
  /** How far the ground turned it about `up` over the last step, radians (add it to its heading). */
  turned = 0;
  /** What it touched over the last step, nearest first. */
  touching: readonly SnapshotContact[] = [];

  /** The capsule's centre. */
  private centre: Vec3;
  private readonly half: number;
  /** How high the ground it last stood on squarely is, along `up`. */
  private floor: number;
  private anchor: { body: Body; step: number; local: Vec3; rotation: readonly number[] } | null = null;

  constructor(world: World, options: CharacterOptions) {
    this.world = world;
    this.radius = number(options.radius, 0.3, 'radius', 1e-3);
    this.height = number(options.height, 1.8, 'height', 2 * this.radius);
    this.half = this.height / 2 - this.radius;
    const pull = world.gravity;
    const g = length(pull);
    const up = options.up ?? (g > 0 ? scale(pull, -1 / g) : [0, 1, 0]);
    const l = length(up);
    if (!(l > 0) || !Number.isFinite(l)) throw new RangeError('CharacterController: up is a finite nonzero vector');
    this.up = scale(up, 1 / l);
    this.gravity = number(options.gravity, g, 'gravity');
    this.maxSlope = number(options.maxSlope, (50 * Math.PI) / 180, 'maxSlope');
    this.stepHeight = number(options.stepHeight, 0.35, 'stepHeight');
    this.snapDistance = number(options.snapDistance, 0.4, 'snapDistance');
    this.skin = number(options.skin, 0.02, 'skin', 1e-4);
    this.airControl = number(options.airControl, 12, 'airControl');
    this.mass = number(options.mass, 75, 'mass');
    this.pushForce = number(options.pushForce, 500, 'pushForce');
    this.collidesWith = options.collidesWith ?? 0xffffffff;
    this.ignore = [...(options.ignore ?? [])];
    this.groundNormal = [...this.up];
    if (options.position?.length !== 3 || !options.position.every(Number.isFinite)) throw new RangeError('CharacterController: position is three finite numbers');
    this.centre = add(options.position, this.up, this.height / 2);
    this.floor = dot(options.position, this.up);
    this.body = options.collider === false ? null : world.addCapsule({ radius: this.radius, halfLength: this.half, position: this.centre, rotation: this.tilt(), fixed: true });
    if (options.collider !== false && !this.body) throw new Error('CharacterController: the World is full (maxBodies)');
  }

  /** Where its feet are. */
  get position(): Vec3 {
    return add(this.centre, this.up, -this.height / 2);
  }

  /** Put it somewhere else, standing still. */
  teleport(position: Vec3): void {
    this.centre = add(position, this.up, this.height / 2);
    this.floor = dot(position, this.up);
    this.velocity = [0, 0, 0];
    this.ground = 'air';
    this.groundBody = null;
    this.anchor = null;
    this.body?.set({ position: this.centre, velocity: [0, 0, 0] });
  }

  /** Take its capsule out of the World. */
  dispose(): void {
    this.body?.remove();
  }

  /**
   * Move it over `dt` seconds against `snapshot` (World.querySnapshot: the newest you have; several characters can
   * share one). Call it once for each World step, before World.step: its pushes and its capsule act in that step.
   */
  step(snapshot: QuerySnapshot, dt: number, input: CharacterInput = {}): void {
    if (!(dt > 0) || !Number.isFinite(dt)) throw new RangeError('CharacterController.step: dt is positive');
    const { up } = this;
    const wish = input.walk ? add(input.walk, up, -dot(input.walk, up)) : ([0, 0, 0] as Vec3);
    if (!wish.every(Number.isFinite)) throw new RangeError('CharacterController.step: walk is three finite numbers');
    const stood = this.ground === 'ground';
    this.carry(snapshot, dt);
    this.pushOut(snapshot, dt);

    const from = this.centre;
    const jump = stood && input.jump !== undefined && input.jump > 0;
    const walking = stood && !jump;
    let motion: Vec3;
    if (walking) {
      // Along the ground at the speed asked for: a slope takes from the level part
      const n = this.groundNormal;
      const speed = length(wish);
      const grade = speed > 0 ? dot(n, wish) / (speed * dot(n, up)) : 0;
      motion = scale(wish, dt / Math.sqrt(1 + grade * grade));
    } else {
      let v = this.velocity;
      if (jump) {
        // It keeps the speed of what it leaves
        v = add(add(wish, this.groundVelocity), up, input.jump);
      } else {
        const level = add(v, up, -dot(v, up));
        const change = add(wish, level, -1);
        const most = this.airControl * dt;
        const size = length(change);
        // Letting go of the stick does not stop it in the air
        if (size > 0 && length(wish) > 0) v = add(v, change, Math.min(1, most / size));
      }
      v = add(v, up, -this.gravity * dt);
      motion = scale(v, dt);
    }
    const fell = -dot(this.velocity, up);
    const blocked = this.slide(snapshot, motion, walking);
    if (walking && blocked) this.climb(snapshot, from, motion);
    if (walking) this.follow(snapshot);
    this.stand(snapshot, jump, stood);

    this.velocity = add(scale(add(this.centre, from, -1), 1 / dt), stood && !jump ? this.groundVelocity : [0, 0, 0]);
    if (this.ground === 'ground') this.velocity = add(this.velocity, up, -dot(this.velocity, up) + dot(this.groundVelocity, up));
    if (this.mass > 0) this.act(wish, dt, stood ? 0 : Math.max(0, fell));
    this.body?.moveTo(this.centre, this.tilt());
  }

  // --- Moving ------------------------------------------------------------------------------------

  /** Go where the ground it stood on has gone since the last snapshot. */
  private carry(snapshot: QuerySnapshot, dt: number): void {
    this.turned = 0;
    const { anchor } = this;
    if (!anchor || this.ground === 'air') return;
    const steps = snapshot.step - anchor.step;
    if (steps <= 0) return;
    const pose = snapshot.poseOf(anchor.body);
    if (!pose) return;
    const to = add(turn(pose.rotation, anchor.local), pose.position);
    const by = add(to, this.centre, -1);
    const [x, y, z, w] = anchor.rotation, [X, Y, Z, W] = pose.rotation;
    // The part about `up` of the turn from the old pose to the new
    const dx = -W * x + X * w - Y * z + Z * y, dy = -W * y + X * z + Y * w - Z * x, dz = -W * z - X * y + Y * x + Z * w, dw = W * w + X * x + Y * y + Z * z;
    this.turned = 2 * Math.atan2(dot([dx, dy, dz], this.up), dw);
    if (this.turned > Math.PI) this.turned -= 2 * Math.PI;
    if (this.turned < -Math.PI) this.turned += 2 * Math.PI;
    this.groundVelocity = scale(by, 1 / (steps * dt));
    if (length(by) > 1e-9) this.slide(snapshot, by, false, anchor.body);
  }

  /** Out of what has moved into it. */
  private pushOut(snapshot: QuerySnapshot, dt: number): void {
    for (let k = 0; k < 3; k++) {
      const planes = this.planes(this.near(snapshot, 0), false);
      if (!planes.some((p) => p.least > 1e-4)) return;
      const out = this.solve([0, 0, 0], planes);
      const l = length(out);
      if (l < 1e-6) return;
      this.centre = add(this.centre, out, Math.min(1, (PUSH_OUT * dt) / l));
    }
  }

  /** Move by `motion`, along whatever is in the way. Whether a wall took some of the level motion. */
  private slide(snapshot: QuerySnapshot, motion: Vec3, walking: boolean, without: Body | null = null): boolean {
    const { up } = this;
    let left = motion;
    let blocked = false;
    for (let k = 0; k < SLIDES; k++) {
      const l = length(left);
      if (l < 1e-7) break;
      const contacts = this.near(snapshot, Math.min(l, this.radius) + REACH, without);
      const planes = this.planes(contacts, walking);
      const go = this.solve(left, planes);
      if (walking) {
        const lost = add(add(left, go, -1), up, -dot(add(left, go, -1), up));
        if (length(lost) > 0.02 * l) blocked = true;
      }
      const far = length(go);
      if (far < 1e-7) break;
      // The planes hold for what is within reach; past it, look ahead
      let share = 1;
      if (far > Math.min(l, this.radius) + REACH - this.skin) {
        const deepest = contacts.length ? Math.min(0, contacts[0].distance) : 0;
        const radius = Math.max(0.1 * this.radius, this.radius + deepest - 1e-3);
        const hit = snapshot.sweep({ type: 'capsule', radius, height: 2 * this.half }, { position: this.centre, rotation: this.tilt() }, go, far, this.filter(without));
        if (hit) share = Math.max(0, hit.distance - (this.skin + this.radius - radius) / Math.max(0.1, -dot(hit.normal, go) / far)) / far;
      }
      this.centre = add(this.centre, go, share);
      if (share === 1) break;
      left = scale(go, 1 - share);
      if (share < 1e-4) {
        // Against something the planes missed: only what lies along it is left
        blocked = true;
        break;
      }
    }
    return blocked;
  }

  /** Up, along and down again, when that gets it farther than sliding did. */
  private climb(snapshot: QuerySnapshot, from: Vec3, motion: Vec3): void {
    const { up } = this;
    const l = length(motion);
    if (l < 1e-6 || !(this.stepHeight > 0)) return;
    const d = scale(motion, 1 / l);
    const slid = this.centre;
    const gained = dot(add(slid, from, -1), d);
    if (gained > 0.9 * l) return;
    const shape = { type: 'capsule' as const, radius: this.radius, height: 2 * this.half };
    const rotation = this.tilt();
    const above = snapshot.sweep(shape, { position: slid, rotation }, up, this.stepHeight + this.skin, this.filter());
    const lift = above ? above.distance - this.skin : this.stepHeight;
    if (lift < 0.01) return;
    this.centre = add(slid, up, lift);
    this.slide(snapshot, scale(d, l - gained), false);
    const raised = this.centre;
    const down = snapshot.sweep(shape, { position: raised, rotation }, scale(up, -1), lift + this.skin, this.filter());
    const height = down ? lift - Math.max(0, down.distance - this.skin / Math.max(0.2, dot(down.normal, up))) : 0;
    const farther = dot(add(raised, from, -1), d) > gained + 0.05 * (l - gained);
    // The whole step counts, from the ground it last stood on and with its own height clear above: the rounded foot
    // gets onto a lip a little at a time, and would creep up any height
    const step = down ? dot(down.point, up) : 0;
    const fits = down !== null && step - this.floor <= this.stepHeight + 1e-3 && this.room(snapshot, slid, down.point, down.normal, step + this.skin - dot(slid, up) + this.height / 2, lift);
    if (!down || !farther || !fits || height < 1e-4 || !(this.walkable(down.normal) || this.isTread(snapshot, down.point, down.normal))) {
      this.centre = slid;
      return;
    }
    this.centre = add(raised, up, height - lift);
  }

  /** Whether it has room to stand on a lip: raised to the step's height, and over it by half its radius. */
  private room(snapshot: QuerySnapshot, from: Vec3, point: Vec3, normal: Vec3, rise: number, lift: number): boolean {
    const { up } = this;
    if (rise > lift + 1e-3) return false;
    const level = add(normal, up, -dot(normal, up));
    const l = length(level);
    if (l < 1e-3) return true;
    const on = scale(level, -1 / l);
    const far = dot(add(point, from, -1), on) - 0.5 * this.radius;
    if (!(far > 0)) return true;
    return snapshot.sweep({ type: 'capsule', radius: this.radius, height: 2 * this.half }, { position: add(from, up, rise), rotation: this.tilt() }, on, far, this.filter()) === null;
  }

  /** Down to the ground it was walking on, when that has dropped away by less than a step. */
  private follow(snapshot: QuerySnapshot): void {
    const { up } = this;
    const under = this.near(snapshot, this.skin + FOOTING).filter((c) => dot(c.normal, up) > 0.02);
    if (under.some((c) => this.walkable(c.normal))) {
      this.centre = add(this.centre, up, -Math.max(0, Math.min(...under.map((c) => (c.distance - this.skin) / dot(c.normal, up)))));
      return;
    }
    const shape = { type: 'capsule' as const, radius: this.radius, height: 2 * this.half };
    const hit = snapshot.sweep(shape, { position: this.centre, rotation: this.tilt() }, scale(up, -1), this.snapDistance + this.skin, this.filter());
    if (!hit || hit.startedOverlapping || !(this.walkable(hit.normal) || this.isTread(snapshot, hit.point, hit.normal))) return;
    this.centre = add(this.centre, up, -Math.max(0, hit.distance - this.skin / Math.max(0.2, dot(hit.normal, up))));
  }

  /** What it now stands on. */
  private stand(snapshot: QuerySnapshot, jumped: boolean, stood: boolean): void {
    const { up } = this;
    const contacts = this.near(snapshot, this.skin + FOOTING);
    this.touching = contacts;
    let best: SnapshotContact | null = null;
    let kind: CharacterGround = 'air';
    if (!jumped) {
      for (const c of contacts) {
        const rise = dot(c.normal, up);
        if (rise < 0.02) continue;
        const good = this.walkable(c.normal) || (stood && this.isTread(snapshot, c.point, c.normal));
        if (good ? kind !== 'ground' || rise > dot(best!.normal, up) : kind === 'air' || (kind === 'steep' && rise > dot(best!.normal, up))) {
          best = c;
          kind = good ? 'ground' : 'steep';
        }
      }
      // Still going up (a jump just begun): it stands on nothing
      if (kind === 'ground' && !stood && dot(this.velocity, up) > dot(this.groundVelocity, up) + 0.5) kind = 'steep';
    }
    const changed = best?.body !== this.groundBody;
    this.ground = kind;
    this.groundBody = best?.body ?? null;
    if (best && this.walkable(best.normal)) this.floor = dot(best.point, up);
    this.groundNormal = best && kind === 'ground' ? (this.walkable(best.normal) ? [...best.normal] : [...up]) : [...up];
    if (changed) this.groundVelocity = [0, 0, 0];
    const pose = best && kind === 'ground' ? snapshot.poseOf(best.body) : null;
    this.anchor = pose ? { body: best!.body, step: snapshot.step, local: turn(pose.rotation, add(this.centre, pose.position, -1), true), rotation: [...pose.rotation] } : null;
  }

  // --- Surfaces ----------------------------------------------------------------------------------

  private filter(without: Body | null = null): { collidesWith: number; ignore: Body[] } {
    const ignore = this.ignore.filter((b) => b.alive);
    if (this.body) ignore.push(this.body);
    if (without) ignore.push(without);
    return { collidesWith: this.collidesWith, ignore };
  }

  private near(snapshot: QuerySnapshot, margin: number, without: Body | null = null): readonly SnapshotContact[] {
    const { hits } = snapshot.contacts({ type: 'capsule', radius: this.radius, height: 2 * this.half }, { position: this.centre, rotation: this.tilt() }, Math.max(margin, this.skin), this.filter(without));
    // A point on or under a nearer surface's plane cannot be reached without crossing that surface: the seams between
    // the triangles of a level floor, or between boxes laid side by side, are not bumps
    const kept: SnapshotContact[] = [];
    for (const c of hits) if (!kept.some((k) => dot(add(c.point, k.point, -1), k.normal) < 1e-4 && dot(c.normal, k.normal) > 0)) kept.push(c);
    return kept;
  }

  private planes(contacts: readonly SnapshotContact[], walking: boolean): Plane[] {
    const { up } = this;
    const planes: Plane[] = [];
    for (const contact of contacts) {
      const n = contact.normal as Vec3;
      const least = this.skin - contact.distance;
      const rise = dot(n, up);
      if (this.walkable(n)) {
        // Ground lifts it straight up, so a slope does not push it aside
        planes.push({ n, least, by: scale(up, 1 / rise), contact });
        continue;
      }
      const level = add(n, up, -rise);
      const l = length(level);
      // Too steep to walk up: a wall, whichever way it leans; and in the air the slope itself too
      if (l > 0.05 && (rise > 0 || walking)) {
        const wall = scale(level, 1 / l);
        planes.push({ n: wall, least: least / l, by: wall, contact });
      }
      if (!walking || l <= 0.05) planes.push({ n, least, by: n, contact });
    }
    return planes;
  }

  /** The motion nearest `wanted` that crosses no plane (each correction kept and taken back when it is no longer needed). */
  private solve(wanted: Vec3, planes: readonly Plane[]): Vec3 {
    let m = wanted;
    const used = new Float64Array(planes.length);
    for (let k = 0; k < SWEEPS; k++) {
      let change = 0;
      for (let i = 0; i < planes.length; i++) {
        const { n, least, by } = planes[i];
        const next = Math.max(0, used[i] + least - dot(m, n));
        const d = next - used[i];
        if (d === 0) continue;
        used[i] = next;
        m = add(m, by, d);
        change = Math.max(change, Math.abs(d));
      }
      if (change < 1e-9) break;
    }
    return m;
  }

  private walkable(normal: ArrayLike<number>): boolean {
    return dot(normal, this.up) >= Math.cos(this.maxSlope) - 1e-6;
  }

  /** Whether a point it touches is the edge of level ground above: the rounded foot of the capsule on the lip of a step. */
  private isTread(snapshot: QuerySnapshot, point: Vec3, normal: Vec3): boolean {
    const { up } = this;
    const rise = dot(normal, up);
    if (rise < 0.02) return false;
    const level = add(normal, up, -rise);
    const l = length(level);
    if (l < 1e-3) return true;
    const above = add(add(point, level, -0.02 / l), up, 0.05);
    const hit = snapshot.raycast({ origin: above, direction: scale(up, -1), maxDistance: 0.1 }, this.filter());
    return hit !== null && hit.distance > 0 && this.walkable(hit.normal);
  }

  /** The capsule's turn from standing along y to standing along `up`. */
  private tilt(): [number, number, number, number] {
    const [x, y, z] = this.up;
    if (y < -0.999999) return [1, 0, 0, 0];
    const l = Math.sqrt(2 * (1 + y));
    return [z / l, 0, -x / l, l / 2];
  }

  // --- Acting on the world -----------------------------------------------------------------------

  /** Push what it walks into and weigh on what it stands on, in the World's next step. */
  private act(wish: Vec3, dt: number, landing: number): void {
    const { up } = this;
    const speed = length(wish);
    const done = new Set<Body>();
    for (const c of this.touching) {
      const { body } = c;
      if (body.fixed || !body.alive || done.has(body)) continue;
      const m = body.mass;
      if (dot(c.normal, up) > 0.5) {
        if (body !== this.groundBody) continue;
        done.add(body);
        const weight = Math.min(this.mass * this.gravity * dt, LOAD * m * this.gravity * dt);
        const blow = Math.min(this.mass, m) * landing;
        body.applyImpulse(scale(up, -(weight + blow)), c.point as Vec3);
        continue;
      }
      if (!(speed > 0)) continue;
      const level = add(c.normal, up, -dot(c.normal, up));
      const l = length(level);
      if (l < 1e-3) continue;
      const into = scale(level, -1 / l);
      const share = dot(into, wish) / speed;
      if (share <= 0.05) continue;
      done.add(body);
      // No faster than it walks
      const gap = share * speed - dot(body.velocity, into);
      if (gap > 0) body.applyImpulse(scale(into, Math.min(this.pushForce * share * dt, m * gap)), c.point as Vec3);
    }
  }
}
