// Compound scenes for the reference and the GPU (STE-3343 WC-10): a compound composed from parts as World.addCompound
// composes it (src/lib/compound.ts), made as a reference Compound (src/avbd3d/ref/compound.ts), and the same parts as
// separate bodies welded with fixed joints (design §9.2 case 7). z up.

import { Rigid } from '../../src/avbd3d/ref/body.ts';
import { Capsule } from '../../src/avbd3d/ref/capsule.ts';
import { Compound, compoundShape, type CompoundShape } from '../../src/avbd3d/ref/compound.ts';
import { IgnoreCollision, Joint } from '../../src/avbd3d/ref/forces.ts';
import { quat } from '../../src/avbd3d/ref/math.ts';
import type { Solver } from '../../src/avbd3d/ref/solver.ts';
import { composeCompound, placeCompound, type ComposedCompound, type CompoundPart } from '../../src/lib/compound.ts';

export type Q = [number, number, number, number];
export type V = [number, number, number];

export const qmul = (a: number[], b: number[]): Q => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
export const turn = (q: number[], v: number[]): V => {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
export const axisAngle = (axis: number[], a: number): Q => {
  const l = Math.hypot(axis[0], axis[1], axis[2]);
  const s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};

/** An L of two boxes (a 0.6 × 0.2 × 0.2 bar and a 0.2 × 0.2 × 0.4 post standing on its end). */
export const L_PARTS: CompoundPart[] = [
  { shape: 'box', size: [0.6, 0.2, 0.2], position: [0, 0, 0] },
  { shape: 'box', size: [0.2, 0.2, 0.4], position: [-0.2, 0, 0.3] },
];
/** A dumbbell: two spheres of radius 0.15 on a capsule bar (radius 0.05, half length 0.25) along x. */
export const DUMBBELL_PARTS: CompoundPart[] = [
  { shape: 'sphere', radius: 0.15, position: [-0.35, 0, 0] },
  { shape: 'sphere', radius: 0.15, position: [0.35, 0, 0] },
  { shape: 'capsule', radius: 0.05, halfLength: 0.25, rotation: axisAngle([0, 0, 1], Math.PI / 2) },
];

/** The reference shape of a composed compound (its children in the principal frame). */
export function shapeOf(composed: ComposedCompound): CompoundShape {
  return compoundShape(composed.children.map((c) => {
    if (c.shape === 'hull') throw new Error('shapeOf: hull children are not in the reference compound');
    return { shape: c.shape, position: c.position, rotation: c.rotation, size: c.size, friction: c.friction };
  }));
}

export interface CompoundOptions {
  density?: number;
  friction?: number;
  /** The parts' frame placed here (as World.addCompound's position), turned by `rotation`. */
  position?: number[];
  rotation?: number[];
  velocity?: number[];
  /** Share one shape between bodies (the GPU keeps one record a shape). */
  shape?: CompoundShape;
}

/** A reference Compound of `parts` placed as World.addCompound places it (at the centre of mass, on the principal axes). */
export function refCompound(solver: Solver, parts: CompoundPart[], o: CompoundOptions = {}): Compound {
  const composed = composeCompound(parts, { density: o.density ?? 1, friction: o.friction ?? 0.5 });
  const place = placeCompound(composed, o.position ?? [0, 0, 0], o.rotation ?? [0, 0, 0, 1]);
  return new Compound(solver, o.shape ?? shapeOf(composed), composed.mass, composed.moments, o.friction ?? 0.5, place.position, place.rotation, o.velocity ?? [0, 0, 0]);
}

/**
 * The same parts as separate bodies of the same densities, welded with fixed joints (infinite linear and angular
 * stiffness) from the first to each other, placed as refCompound places the compound. Returns the bodies, first first.
 */
export function weldedParts(solver: Solver, parts: CompoundPart[], o: CompoundOptions = {}): Rigid[] {
  const density = o.density ?? 1;
  const friction = o.friction ?? 0.5;
  const q = o.rotation ?? [0, 0, 0, 1];
  const p = o.position ?? [0, 0, 0];
  const v = o.velocity ?? [0, 0, 0];
  const bodies = parts.map((part) => {
    const at = turn(q, part.position ?? [0, 0, 0]);
    const position = [p[0] + at[0], p[1] + at[1], p[2] + at[2]];
    const rotation = qmul(q, part.rotation ?? [0, 0, 0, 1]);
    const d = part.density ?? density;
    const f = part.friction ?? friction;
    if (part.shape === 'box') {
      const b = new Rigid(solver, part.size, d, f, position, v);
      b.positionAng.set(rotation);
      return b;
    }
    if (part.shape === 'sphere') return new Capsule(solver, part.radius, 0, d, f, position, rotation, v);
    if (part.shape === 'capsule') return new Capsule(solver, part.radius, part.halfLength, d, f, position, rotation, v);
    throw new Error('weldedParts: no hulls');
  });
  // Joint anchors: the first body's centre, in each body's frame; the angle lock holds the parts' relative turns
  const first = bodies[0];
  const conj = (r: ArrayLike<number>) => [-r[0], -r[1], -r[2], r[3]];
  for (const b of bodies.slice(1)) {
    const d = [first.positionLin[0] - b.positionLin[0], first.positionLin[1] - b.positionLin[1], first.positionLin[2] - b.positionLin[2]];
    const joint = new Joint(solver, first, b, [0, 0, 0], turn(conj(b.positionAng), d), Infinity, Infinity);
    joint.rest = quat(...qmul(conj(first.positionAng), Array.from(b.positionAng)));
  }
  // The other parts never collide with each other either (a compound's children do not)
  for (let i = 1; i < bodies.length; i++) for (let j = i + 1; j < bodies.length; j++) new IgnoreCollision(solver, bodies[j], bodies[i]);
  return bodies;
}

/** A fixed floor box with its top at z = 0. */
export const floor = (solver: Solver, friction = 0.5, half = 5): Rigid => new Rigid(solver, [2 * half, 2 * half, 1], 0, friction, [0, 0, -0.5]);
