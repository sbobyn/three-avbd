// three-avbd's side of the demo page: builds a Stage (rapier-demos-scenes.ts) in a World on the GPU. No DOM.
import { type Body, convexHull, type CompoundPart, type HullShape, World, type WorldOptions } from 'three-avbd';
import { type Actions, type BodySpec, compose, type Q4, type Stage, turnBy, type V3 } from './rapier-demos-scenes.ts';

const MOST_PARTS = 16;
const back = (q: Q4): Q4 => [-q[0], -q[1], -q[2], q[3]];
const plus = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const minus = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const STILL: Q4 = [0, 0, 0, 1];

/**
 * One World body and where it sits in the scene body's frame. A World body's frame is its centre of mass and
 * principal axes (hulls, compounds) or its capsule's own axis, which need not be the scene's frame. A kinematic body
 * of more than 16 parts is several World bodies that move together.
 */
export interface Piece { body: Body; at: V3; turn: Q4; parts: BodySpec['parts'] }

export class AvbdSide {
  static async create(stage: Stage, options: { dt: number; sleep: boolean; spare: number } & Pick<WorldOptions, 'renderer' | 'device'>): Promise<AvbdSide> {
    const { spare, sleep, ...world } = options;
    const pieces = stage.bodies.reduce((n, b) => n + Math.ceil(b.parts.length / MOST_PARTS), 0);
    // Without bodyFrameInertia a capsule on its side rolls at about a third of the right speed; without
    // sharedFrictionPenalty a box sliding at an angle curves off its line. Everything else is at its default.
    return new AvbdSide(stage, options.dt, await World.create({ ...world, maxBodies: pieces + spare, gravity: stage.gravity, frictionCombine: 'average', bodyFrameInertia: true, sharedFrictionPenalty: true, ...(sleep ? { sleep: true } : {}) }));
  }

  readonly world: World;
  readonly bodies: Piece[][] = [];
  steps = 0;
  private readonly stage: Stage;
  private readonly hulls = new Map<number[], HullShape>();
  private readonly dt: number;
  private readonly actions: Actions;

  private constructor(stage: Stage, dt: number, world: World) {
    this.stage = stage;
    this.world = world;
    this.dt = dt;
    for (const body of stage.bodies) this.add(body);
    for (const j of stage.joints) {
      const [a] = this.bodies[j.a], [b] = this.bodies[j.b];
      if (a.body.fixed && b.body.fixed) continue; // nothing to hold
      const local = (p: Piece, at: V3) => turnBy(back(p.turn), minus(at, p.at));
      const axis = j.axis && turnBy(back(a.turn), j.axis);
      world.addJoint(a.body, b.body, { type: j.type, anchorA: local(a, j.anchorA), anchorB: local(b, j.anchorB),
        ...(j.type === 'ball' ? {} : { rest: 'current' as const }), ...(axis ? { axisA: axis } : {}), ...(j.limits ? { limits: j.limits } : {}) });
    }
    this.actions = { move: (i, at, turn) => { for (const p of this.bodies[i]) p.body.moveTo(plus(at, turnBy(turn, p.at)), compose(turn, p.turn)); } };
  }

  add(s: BodySpec): Piece[] {
    const { world } = this, turn = s.turn ?? STILL, pieces: Piece[] = [];
    const common = { velocity: s.velocity, angularVelocity: s.spin, density: s.density ?? 1, friction: s.friction ?? 0.5, restitution: s.restitution, fixed: (s.type ?? 'dynamic') !== 'dynamic',
      group: s.group ?? 0xffffffff, collidesWith: s.touches ?? 0xffffffff, gravityScale: s.gravityScale,
      ...(s.linearDamping || s.angularDamping ? { damping: { linear: s.linearDamping ?? 0, angular: s.angularDamping ?? 0 } } : {}) };
    const options = Object.fromEntries(Object.entries(common).filter(([, value]) => value !== undefined)) as typeof common;
    const place = (body: Body | null, parts: BodySpec['parts']) => {
      if (!body) throw new Error('The world is full');
      const inverse = back(turn);
      pieces.push({ body, at: turnBy(inverse, minus(body.position, s.at)), turn: compose(inverse, body.rotation), parts });
    };
    const [first] = s.parts, { shape } = first;
    if (s.parts.length === 1 && shape.kind !== 'hull') {
      const position = first.at ? plus(s.at, turnBy(turn, first.at)) : s.at, rotation = first.turn ? compose(turn, first.turn) : turn;
      const pose = { ...options, position, rotation };
      place(shape.kind === 'box' ? world.addBox({ ...pose, size: [shape.half[0] * 2, shape.half[1] * 2, shape.half[2] * 2] })
        : shape.kind === 'ball' ? world.addSphere({ ...pose, radius: shape.radius }) : world.addCapsule({ ...pose, radius: shape.radius, halfLength: shape.half }), s.parts);
    } else {
      for (let k = 0; k < s.parts.length; k += MOST_PARTS) {
        const some = s.parts.slice(k, k + MOST_PARTS);
        place(world.addCompound({ ...options, position: s.at, rotation: turn, parts: some.map(p => this.part(p)) }), some);
      }
    }
    this.bodies.push(pieces);
    return pieces;
  }

  private part({ shape, at, turn }: BodySpec['parts'][number]): CompoundPart {
    const pose = { ...(at ? { position: at } : {}), ...(turn ? { rotation: turn } : {}) };
    if (shape.kind === 'box') return { shape: 'box', size: [shape.half[0] * 2, shape.half[1] * 2, shape.half[2] * 2], ...pose };
    if (shape.kind === 'ball') return { shape: 'sphere', radius: shape.radius, ...pose };
    if (shape.kind === 'capsule') return { shape: 'capsule', radius: shape.radius, halfLength: shape.half, ...pose };
    let hull = this.hulls.get(shape.points);
    if (!hull) { hull = convexHull(shape.points)!; this.hulls.set(shape.points, hull); }
    return { shape: 'hull', hull, ...pose };
  }

  step(): void {
    this.stage.tick?.(this.steps, this.dt, this.actions);
    this.steps++;
    this.world.step();
  }

  destroy(): void { this.world.destroy(); }
}
