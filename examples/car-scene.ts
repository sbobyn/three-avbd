// A four-wheel-drive pickup built from joints, for examples/car.html and tests-gpu/car.gpu.test.ts. No DOM, no Three.js.
//
// Each corner has a carrier that rides a slider on the chassis (the strut: a spring and damper between two stops) and a
// wheel on an axle (the drive and the brakes, a velocity motor). In front a hub between the two turns on the carrier about
// the upright (the steering, a position motor). +z is forward, +y up, +x the car's left.
import { convexHull, type Body, type Joint, type World } from 'three-avbd';

export type V3 = [number, number, number];
type Q4 = readonly number[];

export const CAR = {
  /** Boxes of the body: [bottom, top, back, front, width] (m, from the ground under a standing car) and their mass (kg). */
  shell: [[0.33, 0.85, -2.965, 2.965, 2.0, 1700], [0.85, 1.38, -2.93, 2.87, 2.0, 600], [1.38, 1.97, -1.02, 1.1, 1.7, 150]],
  axles: [1.98, -1.72], track: 1.745, radius: 0.415, wheelWidth: 0.285, wheelMass: 42, linkMass: 24,
  /** Front and rear: how fast it bounces on its springs (Hz) and the damping as a share of critical. */
  ride: [1.7, 1.8], damping: 0.42, travel: 0.13,
  /** Drive and brake torque per wheel (N·m), the top wheel speed (rad/s), the steering lock (rad) and its motor (N·m). */
  drive: 1900, brake: 3600, topSpin: 80, lock: 0.6, steerTorque: 6000,
} as const;

/** Collision groups: a car's wheels and links never touch its body. */
export const GROUP = { world: 1, body: 2, wheel: 4 } as const;

/** A balanced tilting bridge. The pickup's weight tips it between two stops.
 * The two approach wedges are separate hulls. Only the deck and its two
 * longitudinal beams move together. Dimensions here also drive the drawing. */
export const BRIDGE = {
  z: 12, halfLength: 5.9, halfWidth: 2.65, depth: 0.18, bevel: 0.12,
  ramp: 3.5, rise: 0.34, gap: 0.05, tilt: 0.092, beamX: 2, beamDepth: 0.16, beamWidth: 0.24, inset: 0.4,
} as const;

function buildBridge(world: World) {
  const b = BRIDGE, { halfWidth: w, halfLength: l } = b;
  for (const sign of [-1, 1]) {
    const points: number[] = [];
    const edge = sign * b.ramp / 2;
    for (const x of [-w, w]) points.push(x, -0.15, -edge, x, -0.15, edge, x, 0, edge, x, b.rise, -edge);
    const floor = { position: [0, 0, b.z + sign * (l + b.gap + b.ramp / 2)] as V3, fixed: true, friction: 1 };
    // A one-part compound also has real hull faces on eight-buffer devices.
    if (world.hullsEnabled) world.addHull({ ...floor, shape: convexHull(points)! });
    else world.addCompound({ ...floor, parts: [{ shape: 'hull', points }] });
  }
  const deckPoints: number[] = [];
  for (const x of [-1, 1]) for (const z of [-l, l]) deckPoints.push(x * w, 0, z, x * (w - b.bevel), -b.depth, z);
  const top = b.rise + Math.sin(b.tilt) * l;
  const deck = world.addCompound({
    position: [0, top, b.z], rotation: [-Math.sin(b.tilt / 2), 0, 0, Math.cos(b.tilt / 2)], density: 105, friction: 1,
    parts: [
      { shape: 'hull', points: deckPoints },
      ...[-1, 1].map(side => ({ shape: 'box' as const, position: [side * b.beamX, -b.depth - b.beamDepth / 2, 0] as V3,
        size: [b.beamWidth, b.beamDepth, 2 * (l - b.inset)] as V3 })),
    ],
  })!;
  // The beams are symmetric. The centre of mass is directly below the deck surface.
  const offset = (top - deck.position[1]) / Math.cos(b.tilt);
  const pivot = world.addBox({ size: [0.1, 0.1, 0.1], position: [...deck.position], fixed: true, collidesWith: 0 })!;
  world.addJoint(pivot, deck, { type: 'hinge', axisA: [1, 0, 0], limits: [0, 2 * b.tilt],
    motor: { type: 'velocity', speed: 0, maxTorque: 900 } }); // bearing friction
  return { kind: 'bridge' as const, deck, pivot, offset, height(z: number, x = 0) {
    if (Math.abs(x) > w) return 0;
    const d = Math.abs(z - b.z) - l;
    if (d > 0) return Math.max(0, b.rise * (1 - Math.max(0, d - b.gap) / b.ramp));
    const n = turnBy(deck.rotation, [0, 1, 0]), p = deck.position;
    return p[1] + (offset - n[0] * (x - p[0]) - n[2] * (z - p[2])) / n[1];
  } };
}

export type Road = 'flat' | 'mesh' | 'heightfield' | 'bridge';

/** Two speed humps before the wall. All the way across the runway, so the road, paint
 * and tyre effects can share this one profile. There is no box under the test strip. */
export function buildRoad(world: World, kind: Road) {
  const slab = (a: number, b: number) => world.addBox({ size: [400, 1, b - a], position: [0, -0.5, (a + b) / 2], fixed: true, friction: 1 });
  if (kind === 'flat' || kind === 'bridge') {
    slab(-200, 200);
    return kind === 'bridge' ? buildBridge(world) : undefined;
  }
  const first = -6, last = 22, step = 0.5, rows = (last - first) / step + 1, columns = 101;
  const hump = (z: number, centre: number, width: number) =>
    Math.abs(z - centre) < width / 2 ? Math.cos((z - centre) * Math.PI / width) ** 2 : 0;
  const profile = Float32Array.from({ length: rows }, (_, i) => {
    const z = first + step * i;
    return 0.24 * hump(z, 8, 8) + 0.16 * hump(z, 16, 6);
  });
  slab(-200, first);
  slab(last, 200);
  if (kind === 'heightfield') {
    const heights = Float32Array.from({ length: rows * columns }, (_, i) => profile[Math.floor(i / columns)]);
    world.addHeightfield({ rows, columns, heights, size: [400, last - first], position: [0, 0, (first + last) / 2], friction: 1 });
  } else {
    const positions = new Float32Array(rows * columns * 3), indices = new Uint32Array((rows - 1) * (columns - 1) * 6);
    for (let i = 0, k = 0; i < rows; i++) for (let j = 0; j < columns; j++) {
      const a = i * columns + j, b = a + columns;
      positions.set([400 * j / (columns - 1) - 200, profile[i], first + i * step], 3 * a);
      if (j + 1 < columns && i + 1 < rows) {
        indices.set([a, b + 1, a + 1, a, b, b + 1], k); // Same split as the heightfield.
        k += 6;
      }
    }
    world.addStaticMesh({ positions, indices }, { friction: 1 });
  }
  return { kind, first, step, profile, height(z: number) {
    const t = (z - first) / step, i = Math.floor(t);
    return i < 0 || i >= rows - 1 ? 0 : profile[i] + (t - i) * (profile[i + 1] - profile[i]);
  } };
}
export type RoadProfile = ReturnType<typeof buildRoad>;

export interface Corner { carrier: Body; hub: Body; wheel: Body; strut: Joint; steer: Joint | null; axle: Joint; front: boolean; side: 1 | -1 }

export interface Controls {
  /** -1 (full reverse) to 1 (full throttle). */
  throttle: number;
  /** 0 to 1. */
  brake: number;
  /** -1 (left) to 1 (right). */
  steer: number;
}

const boxMoments = (m: number, [x, y, z]: V3): V3 => [(m * (y * y + z * z)) / 12, (m * (x * x + z * z)) / 12, (m * (x * x + y * y)) / 12];
/** v turned by q (x, y, z, w). */
export const turnBy = (q: Q4, [a, b, c]: readonly number[]): V3 => {
  const [x, y, z, w] = q, i = 2 * (y * c - z * b), j = 2 * (z * a - x * c), k = 2 * (x * b - y * a);
  return [a + w * i + y * k - z * j, b + w * j + z * i - x * k, c + w * k + x * j - y * i];
};
const back = (q: Q4): Q4 => [-q[0], -q[1], -q[2], q[3]];

export class Car {
  readonly chassis: Body;
  /** The shell's own frame (its ground centre, +z forward) in the chassis body's, which sits at the centre of mass. */
  readonly shellAt: V3;
  readonly shellTurn: Q4;
  readonly corners: Corner[] = [];
  readonly bodies: Body[] = [];
  readonly mass: number;
  private steered = 0;

  /** At `at` on the ground, facing +z, as it stands on its springs. */
  constructor(world: World, at: V3, wheelShape: 'sphere' | 'cylinder' = world.hullsEnabled ? 'cylinder' : 'sphere') {
    const c = CAR, r = c.radius;
    this.chassis = world.addCompound({
      position: at, friction: 0.35, group: GROUP.body, collidesWith: GROUP.world,
      parts: c.shell.map(([bottom, top, rear, front, width, mass]) => ({
        shape: 'box' as const, size: [width, top - bottom, front - rear] as V3, position: [0, (bottom + top) / 2, (rear + front) / 2] as V3,
        density: mass / (width * (top - bottom) * (front - rear)),
      })),
    })!;
    const centre = [...this.chassis.position], turn = [...this.chassis.rotation];
    this.shellTurn = back(turn);
    const inBody = (p: readonly number[]): V3 => turnBy(this.shellTurn, [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]]);
    this.shellAt = inBody(at);
    this.bodies.push(this.chassis);
    const sprung = c.shell.reduce((m, box) => m + box[5], 0), [zf, zr] = c.axles, z0 = centre[2] - at[2];
    this.mass = sprung + 4 * c.wheelMass + 6 * c.linkMass;
    for (const front of [true, false]) for (const side of [1, -1] as const) {
      const position: V3 = [at[0] + side * 0.5 * c.track, at[1] + r, at[2] + (front ? zf : zr)];
      const small = { size: [0.14, 0.24, 0.16] as V3, position, group: GROUP.wheel, collidesWith: 0, massProperties: { mass: c.linkMass, moments: boxMoments(c.linkMass, [0.3, 0.3, 0.3]) } };
      const carrier = world.addBox(small)!, hub = front ? world.addBox(small)! : carrier;
      const m = c.wheelMass, across = (m * (3 * r * r + c.wheelWidth ** 2)) / 12, along = 0.7 * m * r * r;
      const round = { position, friction: 1.05, group: GROUP.wheel, collidesWith: GROUP.world };
      // A cylinder stands on its own y: laid on its side, its y along the car's x
      const wheel = wheelShape === 'sphere' ? world.addSphere({ radius: r, ...round, massProperties: { mass: m, moments: [along, across, across] } })!
        : world.addCylinder({ rolling: true, radius: r, halfHeight: c.wheelWidth / 2, ...round, rotation: [0, 0, -Math.SQRT1_2, Math.SQRT1_2], massProperties: { mass: m, moments: [across, along, across] } })!;
      // What stands on this corner, and the spring that gives it the ride asked for
      const load = (sprung / 2) * ((front ? z0 - zr : zf - z0) / (zf - zr)), k = load * (2 * Math.PI * c.ride[front ? 0 : 1]) ** 2;
      const strut = world.addJoint(this.chassis, carrier, {
        type: 'slider', axisA: turnBy(this.shellTurn, [0, 1, 0]), anchorA: inBody(position), limits: [-c.travel, c.travel],
        // Set so that the car's weight leaves it in the middle of its travel
        motor: { type: 'position', targetPosition: -(load * 9.81) / k, stiffness: k, damping: 2 * c.damping * Math.sqrt(k * load), maxForce: 3e5 },
      });
      const steer = front ? world.addJoint(carrier, hub, { type: 'hinge', axisA: [0, 1, 0], limits: [-0.8, 0.8], motor: { type: 'position', targetAngle: 0, maxTorque: c.steerTorque } }) : null;
      const axle = world.addJoint(hub, wheel, { type: 'hinge', axisA: [1, 0, 0], motor: { type: 'velocity', speed: 0, maxTorque: 60 } });
      this.corners.push({ carrier, hub, wheel, strut, steer, axle, front, side });
      this.bodies.push(...new Set([carrier, hub, wheel]));
    }
  }

  /** Forward in the world, and the speed that way, as last read. */
  get forward(): V3 { return turnBy(this.chassis.rotation, turnBy(this.shellTurn, [0, 0, 1])); }
  get speed(): number { const f = this.forward, v = this.chassis.velocity; return f[0] * v[0] + f[1] * v[1] + f[2] * v[2]; }

  /** Before each step. */
  drive(input: Controls, dt: number): void {
    const c = CAR, speed = Math.abs(this.speed);
    // Less lock at speed, and hands take a moment to turn the wheel. A turn to the right is about -y
    const lock = c.lock / (1 + (Math.max(0, speed - 4) / 11) ** 1.4), most = 2.4 * dt;
    this.steered += Math.max(-most, Math.min(most, -input.steer * lock - this.steered));
    const spin = input.throttle === 0 ? 0 : Math.sign(input.throttle) * c.topSpin * (input.throttle < 0 ? 0.25 : 1);
    for (const k of this.corners) {
      k.steer?.setMotor({ type: 'position', targetAngle: this.ackermann(this.steered, k.side), maxTorque: c.steerTorque });
      const braking = input.brake > 0, torque = braking ? c.brake * input.brake * (k.front ? 1.25 : 0.75) : Math.abs(input.throttle) * c.drive;
      // Coasting: rolling resistance and engine braking
      k.axle.setMotor({ type: 'velocity', speed: braking ? 0 : spin, maxTorque: Math.max(torque, 45) });
    }
  }

  /** The inner wheel turns more, so both roll around one point on the rear axle's line. */
  private ackermann(angle: number, side: number): number {
    if (Math.abs(angle) < 1e-4) return angle;
    const base = CAR.axles[0] - CAR.axles[1];
    return Math.atan(base / (base / Math.tan(angle) - side * 0.5 * CAR.track));
  }
}

/** One kind of block in the yard: its size, how it is drawn, and its bodies. */
export interface BlockSet { kind: 'concrete' | 'brick' | 'crate'; size: V3; bodies: Body[] }

/** Resting contacts overlap by the World's contact margin (1 cm): blocks collide this much bigger than they are drawn, so they look to touch. */
const SKIN = 0.01;
const skinned = (size: V3): V3 => size.map((x) => x + SKIN) as V3;

/** What holds a wall together: how hard a pull (N) and how hard a bend (N·m) one joint of mortar takes. */
export interface Mortar { pull: number; bend: number }

/**
 * A wall in running bond along x: whole blocks, with a half at each end of every other course. Each block rests on the course
 * below, and mortar joins it to the next in its own. Joined bodies do not collide, so with the beds joined too the whole weight
 * would hang on the joints and the wall would sag and break under itself.
 */
export function addWall(world: World, set: BlockSet, halves: BlockSet, at: V3, long: number, courses: number, density: number, mortar: Mortar): void {
  const [l, h] = set.size, rows: { x: number; half: number; body: Body }[][] = [];
  for (let row = 0; row < courses; row++) {
    const cells: { x: number; half: number }[] = [];
    if (row % 2) {
      cells.push({ x: -long * l / 2 + l / 4, half: l / 4 });
      for (let i = 0; i < long - 1; i++) cells.push({ x: (i + 1 - long / 2) * l, half: l / 2 });
      cells.push({ x: long * l / 2 - l / 4, half: l / 4 });
    } else for (let i = 0; i < long; i++) cells.push({ x: (i + 0.5 - long / 2) * l, half: l / 2 });
    rows.push(cells.map((c) => {
      const into = c.half < l / 2 ? halves : set;
      const body = world.addBox({ size: skinned(into.size), position: [at[0] + c.x, at[1] + (row + 0.5) * h - SKIN / 2, at[2]], density, friction: 0.7, group: GROUP.world })!;
      into.bodies.push(body);
      return { ...c, body };
    }));
  }
  const join = (a: Body, b: Body) => world.addJoint(a, b, { type: 'fixed', rest: 'current', breakForce: mortar.pull, breakOnPull: true, breakTorque: mortar.bend,
    anchorA: [0, 1, 2].map((i) => (b.position[i] - a.position[i]) / 2) as V3, anchorB: [0, 1, 2].map((i) => (a.position[i] - b.position[i]) / 2) as V3 });
  for (const cells of rows) for (let i = 1; i < cells.length; i++) join(cells[i - 1].body, cells[i].body);
}

export interface Yard { sets: BlockSet[]; blocks: number }

/** The course: a block wall, a brick wall behind it, a stack of crates, and a taller block wall at the end. */
export function buildYard(world: World, block: Mortar = { pull: 6000, bend: 260 }, brick: Mortar = { pull: 2000, bend: 40 }): Yard {
  const sets: BlockSet[] = [
    { kind: 'concrete', size: [0.6, 0.3, 0.3], bodies: [] }, { kind: 'concrete', size: [0.3, 0.3, 0.3], bodies: [] },
    { kind: 'brick', size: [0.44, 0.15, 0.22], bodies: [] }, { kind: 'brick', size: [0.22, 0.15, 0.22], bodies: [] },
    { kind: 'crate', size: [0.8, 0.8, 0.8], bodies: [] },
  ];
  addWall(world, sets[0], sets[1], [0, 0, 26], 14, 8, 1300, block);
  addWall(world, sets[2], sets[3], [0, 0, 44], 20, 15, 1700, brick);
  for (let row = 0; row < 5; row++) for (let i = 0; i < 7 - row; i++) for (let k = 0; k < 2; k++) {
    sets[4].bodies.push(world.addBox({ size: skinned(sets[4].size), position: [(i - (6 - row) / 2) * 0.83, 0.4 - SKIN / 2 + row * 0.8, 60 + k * 0.83], density: 110, friction: 0.5, group: GROUP.world })!);
  }
  addWall(world, sets[0], sets[1], [0, 0, 78], 16, 12, 1300, block);
  return { sets, blocks: sets.reduce((n, s) => n + s.bodies.length, 0) };
}
