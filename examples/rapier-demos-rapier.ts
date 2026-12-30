// Rapier's side of the demo page: builds a Stage (rapier-demos-scenes.ts) with Rapier's SIMD WebAssembly build and
// steps it. No DOM: the page runs it in a worker (rapier-demos-worker.ts), the tests in Node.
import RAPIER from '@dimforge/rapier3d-simd-compat';
import type { Actions, BodySpec, Q4, Stage, V3 } from './rapier-demos-scenes.ts';

let ready: Promise<void> | undefined;
const v = (a: V3) => ({ x: a[0], y: a[1], z: a[2] });
const q = (a: Q4) => ({ x: a[0], y: a[1], z: a[2], w: a[3] });
const NONE = { x: 0, y: 0, z: 0, w: 1 };

/** Numbers per body in `poses`: position and 1, then rotation. */
export const POSE_FLOATS = 8;

export class RapierSide {
  static async create(stage: Stage, options: { dt: number; sleep: boolean }): Promise<RapierSide> {
    await (ready ??= RAPIER.init());
    return new RapierSide(stage, options);
  }

  readonly world: RAPIER.World;
  readonly bodies: RAPIER.RigidBody[] = [];
  steps = 0;
  private readonly stage: Stage;
  private readonly dt: number;
  private readonly sleep: boolean;
  private readonly actions: Actions;

  private constructor(stage: Stage, { dt, sleep }: { dt: number; sleep: boolean }) {
    this.stage = stage;
    this.dt = dt;
    this.sleep = sleep;
    this.world = new RAPIER.World(v(stage.gravity));
    this.world.timestep = dt; // everything else stays at Rapier's defaults, as in its demos
    for (const body of stage.bodies) this.add(body);
    for (const j of stage.joints) {
      const a = v(j.anchorA), b = v(j.anchorB);
      const data = j.type === 'ball' ? RAPIER.JointData.spherical(a, b) : j.type === 'fixed' ? RAPIER.JointData.fixed(a, NONE, b, NONE)
        : j.type === 'slider' ? RAPIER.JointData.prismatic(a, b, v(j.axis!)) : RAPIER.JointData.revolute(a, b, v(j.axis!));
      const joint = this.world.createImpulseJoint(data, this.bodies[j.a], this.bodies[j.b], true);
      // three-avbd's joints never collide the two bodies they hold; the same here, so both sides run one scene
      joint.setContactsEnabled(false);
      if (j.limits) (joint as RAPIER.RevoluteImpulseJoint | RAPIER.PrismaticImpulseJoint).setLimits(...j.limits);
    }
    this.actions = { move: (i, at, turn) => { this.bodies[i].setNextKinematicTranslation(v(at)); this.bodies[i].setNextKinematicRotation(q(turn)); } };
  }

  add(s: BodySpec): void {
    const type = s.type ?? 'dynamic';
    const desc = (type === 'dynamic' ? RAPIER.RigidBodyDesc.dynamic() : type === 'fixed' ? RAPIER.RigidBodyDesc.fixed() : RAPIER.RigidBodyDesc.kinematicPositionBased())
      .setTranslation(...s.at).setCanSleep(this.sleep);
    if (s.turn) desc.setRotation(q(s.turn));
    if (s.velocity) desc.setLinvel(...s.velocity);
    if (s.spin) desc.setAngvel(v(s.spin));
    if (s.linearDamping) desc.setLinearDamping(s.linearDamping);
    if (s.angularDamping) desc.setAngularDamping(s.angularDamping);
    if (s.gravityScale !== undefined) desc.setGravityScale(s.gravityScale);
    if (s.extraIterations) desc.setAdditionalSolverIterations(s.extraIterations);
    const body = this.world.createRigidBody(desc);
    for (const { shape, at, turn } of s.parts) {
      const c = shape.kind === 'box' ? RAPIER.ColliderDesc.cuboid(...shape.half) : shape.kind === 'ball' ? RAPIER.ColliderDesc.ball(shape.radius)
        : shape.kind === 'capsule' ? RAPIER.ColliderDesc.capsule(shape.half, shape.radius) : RAPIER.ColliderDesc.convexHull(new Float32Array(shape.points))!;
      if (at) c.setTranslation(...at);
      if (turn) c.setRotation(q(turn));
      c.setDensity(s.density ?? 1);
      if (s.friction !== undefined) c.setFriction(s.friction);
      if (s.restitution) c.setRestitution(s.restitution);
      if (s.group !== undefined) c.setCollisionGroups(((s.group & 0xffff) << 16 | ((s.touches ?? 0xffff) & 0xffff)) >>> 0);
      this.world.createCollider(c, body);
    }
    this.bodies.push(body);
  }

  /** One step. Returns the milliseconds `world.step()` took. */
  step(): number {
    this.stage.tick?.(this.steps, this.dt, this.actions);
    this.steps++;
    const start = performance.now();
    this.world.step();
    return performance.now() - start;
  }

  poses(out: Float32Array): void {
    for (let i = 0; i < this.bodies.length; i++) {
      const p = this.bodies[i].translation(), r = this.bodies[i].rotation(), o = i * POSE_FLOATS;
      out[o] = p.x; out[o + 1] = p.y; out[o + 2] = p.z; out[o + 3] = 1;
      out[o + 4] = r.x; out[o + 5] = r.y; out[o + 6] = r.z; out[o + 7] = r.w;
    }
  }

  destroy(): void { this.world.free(); }
}
