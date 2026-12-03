// Picking, dragging and shooting in a running 3D scene, written once (docs/BACKEND_CONTRACT.md:
// interaction is a helper beside the backend, not part of it). It picks from the scene's own
// poses, the dynamic bodies' boxes, static ones passed through, and changes the scene only
// through its `commands`. The playground's sims (src/avbd3d/sim.ts, gpu/sim.ts) and the harness's
// backends (src/harness/interaction.ts) are both driven through it. Dev-only: not part of the
// package. No solver imports: the commands for each solver are in ./commands3d.ts.

import { addScaled3, rotateInv, sub3, vec3 } from '../avbd3d/ref/math.ts';
import type { BodySpec3D, Vec3 } from '../scene/spec.ts';

/**
 * Changes to a running 3D scene. Bodies added here and the spec's spawned bodies are listed in
 * the order they came to exist, so once a body is added, later spawns no longer sit at their
 * spec index.
 */
export interface Commands3D {
  /** Add `body` now (a hull's `hull` indexes the spec's hulls). Its index, or null if it did not fit. */
  addBody(body: BodySpec3D): number | null;
  /** A soft pull on body `body` from world point `target` to its local point `local`: linear stiffness, free rotation. Returns a handle. */
  pull(body: number, local: Vec3, target: Vec3, stiffness: number): number;
  movePull(handle: number, target: Vec3): void;
  release(handle: number): void;
}

/** The mouse spring: stiff linear rows, free rotation (the upstream demo's). */
export const DRAG_STIFFNESS = 5000;

export interface PickHit3D {
  /** Index of the body. */
  body: number;
  /** Hit point in the body's local frame. */
  local: Vec3;
  /** Distance along the (unit) ray. */
  t: number;
}

/** What picking needs to know of a body (a BodySpec3D, a reference Rigid or a GPU body record will do). */
export interface Pickable3D {
  size: ArrayLike<number>;
  mass: number;
}

/** Where a body's position and rotation (x, y, z, w) sit in a flat array of poses, `stride` numbers per body. */
export interface PoseLayout3D {
  stride: number;
  position: number;
  rotation: number;
}

/** A backend's snapshot: position, rotation, velocity, angular velocity (13 numbers per body). */
export const SNAPSHOT_LAYOUT: PoseLayout3D = { stride: 13, position: 0, rotation: 3 };

/** Bounding spheres are widened by this much (relative, then absolute) so culling never drops a hit round-off would keep. */
const CULL_SLACK = 1 + 1e-6;
const CULL_MARGIN = 1e-6;

/**
 * The nearest dynamic body along a ray (`dir` unit length), each tested as its box. The same
 * arithmetic as the reference solver's pick, so on the CPU reference the two agree exactly; ties
 * go to the later body, as there. Bodies whose bounding sphere the ray misses, or that cannot be
 * nearer than a hit already found, are skipped first (most are nowhere near the ray).
 */
export function pickBodies(poses: ArrayLike<number>, bodies: readonly Pickable3D[], origin: ArrayLike<number>, dir: ArrayLike<number>, layout: PoseLayout3D = SNAPSHOT_LAYOUT): PickHit3D | null {
  const epsilon = 1.0e-6;
  const { stride, position, rotation } = layout;
  let best: { body: number; local: Float64Array; t: number } | null = null;
  const o = vec3();
  const d = vec3();
  const p = vec3();
  const q = new Float64Array(4);
  for (let b = Math.min(bodies.length, Math.floor(poses.length / stride)) - 1; b >= 0; b--) {
    const body = bodies[b];
    if (body.mass <= 0) continue;
    for (let k = 0; k < 3; k++) p[k] = poses[b * stride + position + k];
    const s = body.size;
    const r = 0.5 * Math.sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) * CULL_SLACK + CULL_MARGIN;
    const cx = p[0] - origin[0], cy = p[1] - origin[1], cz = p[2] - origin[2];
    const along = cx * dir[0] + cy * dir[1] + cz * dir[2];
    if (cx * cx + cy * cy + cz * cz - along * along > r * r || along < -r || (best && along - r > best.t)) continue;
    for (let k = 0; k < 4; k++) q[k] = poses[b * stride + rotation + k];
    rotateInv(o, q, sub3(o, origin, p));
    rotateInv(d, q, dir);
    let tEnter = 0;
    let tExit = Infinity;
    let hit = true;
    for (let i = 0; i < 3 && hit; i++) {
      const half = s[i] * 0.5;
      if (Math.abs(d[i]) < epsilon) {
        if (o[i] < -half || o[i] > half) hit = false;
        continue;
      }
      const invD = 1 / d[i];
      let t0 = (-half - o[i]) * invD;
      let t1 = (half - o[i]) * invD;
      if (t0 > t1) [t0, t1] = [t1, t0];
      tEnter = Math.max(tEnter, t0);
      tExit = Math.min(tExit, t1);
      if (tEnter > tExit) hit = false;
    }
    if (!hit) continue;
    const tHit = tEnter >= 0 ? tEnter : tExit;
    if (tHit < 0) continue;
    if (!best || tHit < best.t) best = { body: b, local: addScaled3(vec3(), o, d, tHit), t: tHit };
  }
  return best ? { body: best.body, local: [best.local[0], best.local[1], best.local[2]], t: best.t } : null;
}

const still = { rotation: [0, 0, 0, 1], angularVelocity: [0, 0, 0] } as const;

/** A cannonball of `mass` kg: a solid sphere (on the CPU reference it collides as its bounding cube, ../avbd3d/shapes.ts). */
export function ball(radius: number, mass: number, friction: number, position: ArrayLike<number>, velocity: ArrayLike<number>): BodySpec3D {
  const density = mass / ((4 / 3) * Math.PI * radius ** 3);
  const m = (4 / 3) * Math.PI * radius * radius * radius * density;
  const inertia = 0.4 * m * radius * radius;
  return {
    shape: 'sphere', size: [2 * radius, 2 * radius, 2 * radius], position: [position[0], position[1], position[2]],
    rotation: [...still.rotation], velocity: [velocity[0], velocity[1], velocity[2]], angularVelocity: [...still.angularVelocity],
    mass: m, inertia: [inertia, inertia, inertia], friction, radius,
  };
}

/** A box of the given density, with the reference's mass properties (src/avbd3d/ref/body.ts). */
export function box(size: ArrayLike<number>, density: number, friction: number, position: ArrayLike<number>, velocity: ArrayLike<number>): BodySpec3D {
  const [sx, sy, sz] = [size[0], size[1], size[2]];
  const mass = sx * sy * sz * density;
  return {
    shape: 'box', size: [sx, sy, sz], position: [position[0], position[1], position[2]],
    rotation: [...still.rotation], velocity: [velocity[0], velocity[1], velocity[2]], angularVelocity: [...still.angularVelocity],
    mass, inertia: [((sy * sy + sz * sz) / 12) * mass, ((sx * sx + sz * sz) / 12) * mass, ((sx * sx + sy * sy) / 12) * mass],
    friction, radius: Math.sqrt(sx * 0.5 * (sx * 0.5) + sy * 0.5 * (sy * 0.5) + sz * 0.5 * (sz * 0.5)),
  };
}

/** What the helper needs of a running 3D scene. */
export interface Interactive3D {
  /** Poses to pick from, laid out as `poseLayout`: the latest the scene has at hand (a GPU scene's last readback). */
  poses(): ArrayLike<number>;
  readonly poseLayout: PoseLayout3D;
  /** Size and mass of each body that exists, in index order. */
  pickables(): readonly Pickable3D[];
  readonly commands: Commands3D;
}

/**
 * Pick, drag and shoot in a running 3D scene. Picking reads the poses the scene has at hand;
 * dragging and shooting take effect at its next step. One body is dragged at a time.
 */
export class Interaction3D {
  readonly scene: Interactive3D;
  private handle = -1;
  private dragged = -1;

  constructor(scene: Interactive3D) {
    this.scene = scene;
  }

  /** The nearest dynamic body along a ray (`dir` unit length). */
  pick(origin: ArrayLike<number>, dir: ArrayLike<number>): PickHit3D | null {
    return pickBodies(this.scene.poses(), this.scene.pickables(), origin, dir, this.scene.poseLayout);
  }

  /** Start dragging body `body` by its local point `local` toward world point `target` (ends any drag). */
  grab(body: number, local: ArrayLike<number>, target: ArrayLike<number>): void {
    this.release();
    this.handle = this.scene.commands.pull(body, [local[0], local[1], local[2]], [target[0], target[1], target[2]], DRAG_STIFFNESS);
    this.dragged = body;
  }

  move(target: ArrayLike<number>): void {
    if (this.handle >= 0) this.scene.commands.movePull(this.handle, [target[0], target[1], target[2]]);
  }

  release(): void {
    if (this.handle >= 0) this.scene.commands.release(this.handle);
    this.handle = -1;
    this.dragged = -1;
  }

  /** The body being dragged, -1 for none. */
  get grabbed(): number {
    return this.dragged;
  }

  /** Add `body` (ball() or box(), say) now. Its index, or null if the scene had no room. */
  add(body: BodySpec3D): number | null {
    return this.scene.commands.addBody(body);
  }
}
