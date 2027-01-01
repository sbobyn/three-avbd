// Compound bodies (STE-3343 WC-10, docs/WORLD_COLLIDERS_DESIGN.md §3): not in avbd-demo3d. Opt-in only: a scene
// that never constructs a Compound runs exactly the ported code (tests/fixtures/oracle3d unchanged).
//
// A compound is one body made of children (boxes, spheres and capsules) fixed in its frame. Its record keeps the
// GPU's convention: the body's frame is the principal frame at the centre of mass (the caller composes the mass
// properties: src/lib/compound.ts composeCompound), `size` the smallest box centred on the body's origin, along its
// axes, that holds every child, and `radius` (the broadphase's bounding sphere) the farthest point of any child.
//
// Collision is per child pair, as the GPU's geometry path stages it (one manifold per touching child pair): each child
// of a compound against each child of the other body (a body that is not a compound is one child) is its own Manifold
// (manifold.ts childA, childB) with its own normal, warm start and friction √(μa μb) of the two children. A child
// collides exactly as a body of its shape does here: boxes by the demo's box narrowphase, capsules by ./capsule.ts,
// and spheres as capsules of zero length (the reference has no sphere: capsuleBox and capsuleCapsule with h = 0 are
// sphere-box, sphere-capsule and sphere-sphere). Children of one compound never collide with each other. Pairs with a
// sphere or capsule child roll (lever arms at the step-start rotation, no kept anchors), as capsule pairs do.
//
// Hull children (2026-12-04) are collided as hulls on the GPU only (../hull.ts is a GPU shape); here a hull child is its
// principal box, as this solver collides any body.

import { Rigid } from './body.ts';
import { Capsule, isCapsule } from './capsule.ts';
import { cylinderBounds, type HullShape } from '../hull.ts';
import { collide, type RawContact } from './collide.ts';
import { qmul, rotate, transform, vec3, type M3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

/** Most children a compound holds (a child index is 4 bits of a GPU contact key). */
export const MAX_COMPOUND_CHILDREN = 16;

export type CompoundChildShape = 'box' | 'sphere' | 'capsule' | 'hull';

/** A child in its compound's (principal) frame. */
export interface CompoundChild {
  readonly shape: CompoundChildShape;
  /** Centre of the child in the compound's frame. */
  readonly position: readonly [number, number, number];
  /** The child's turn in the compound's frame (x, y, z, w). */
  readonly rotation: readonly [number, number, number, number];
  /**
   * Full widths as a body of its shape records them: a box's sides; a sphere's diameter on each axis; a capsule's
   * box (2r, 2(h + r), 2r), its axis the child's y; a hull's principal box (HullShape.size).
   */
  readonly size: readonly [number, number, number];
  readonly friction: number;
  /** A hull child's hull, its vertices in the child's frame (the hull's principal frame); absent for other shapes. */
  readonly hull?: HullShape;
}

/** A compound's children, frozen: bodies may share one (the GPU keeps one geometry record a shape). */
export interface CompoundShape {
  readonly children: readonly CompoundChild[];
  /** The body record's size: the smallest box centred on the origin, along the compound's axes, holding every child. */
  readonly size: readonly [number, number, number];
  /** The farthest point of any child from the origin. */
  readonly radius: number;
}

/** A hull child's vertices turned into the compound's frame (not yet moved to its position). */
function hullVertices(child: CompoundChild): V3[] {
  const v = child.hull!.vertices;
  const out: V3[] = [];
  for (let k = 0; k < v.length; k += 3) out.push(rotate(vec3(), child.rotation, [v[k], v[k + 1], v[k + 2]]));
  return out;
}

/** The farthest point of a child from the compound's origin (a box's corners; a sphere's or a capsule's end spheres; a hull's vertices). */
function childReach(child: CompoundChild): number {
  const [x, y, z] = child.size;
  const p = child.position;
  if (child.shape === 'hull') return Math.max(...hullVertices(child).map((v) => Math.hypot(p[0] + v[0], p[1] + v[1], p[2] + v[2])));
  if (child.shape === 'box') {
    let most = 0;
    for (let k = 0; k < 8; k++) {
      const corner = rotate(vec3(), child.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]);
      most = Math.max(most, Math.hypot(child.position[0] + corner[0], child.position[1] + corner[1], child.position[2] + corner[2]));
    }
    return most;
  }
  const r = x / 2;
  const end = rotate(vec3(), child.rotation, [0, Math.max(y / 2 - r, 0), 0]);
  return r + Math.max(Math.hypot(p[0] + end[0], p[1] + end[1], p[2] + end[2]), Math.hypot(p[0] - end[0], p[1] - end[1], p[2] - end[2]));
}

/** A child's own bounding radius about its centre. */
export function childRadius(child: CompoundChild): number {
  const [x, y, z] = child.size;
  if (child.shape === 'hull') return child.hull!.radius;
  if (child.shape === 'box') return Math.hypot(x, y, z) / 2;
  return Math.max(x, y) / 2; // a sphere's radius, a capsule's h + r
}

/** Half extents along the compound's axes of one child (exact: a box's corners, a capsule's end spheres, a hull's vertices). */
function childExtent(child: CompoundChild): V3 {
  const [x, y, z] = child.size;
  const out = vec3();
  if (child.shape === 'hull') {
    for (const v of hullVertices(child)) for (let k = 0; k < 3; k++) out[k] = Math.max(out[k], Math.abs(v[k]));
    return out;
  }
  for (let k = 0; k < 3; k++) {
    // The child's axes in the compound's frame, as columns: |R| h for a box; r + |R e_y| h for a capsule
    const cx = rotate(vec3(), child.rotation, [1, 0, 0])[k];
    const cy = rotate(vec3(), child.rotation, [0, 1, 0])[k];
    const cz = rotate(vec3(), child.rotation, [0, 0, 1])[k];
    if (child.shape === 'box') out[k] = (Math.abs(cx) * x + Math.abs(cy) * y + Math.abs(cz) * z) / 2;
    else out[k] = x / 2 + (Math.abs(cy) * (y - x)) / 2;
  }
  return out;
}

/** Checked and frozen children with the record's size and radius. Throws naming the child and field. */
export function compoundShape(children: readonly CompoundChild[]): CompoundShape {
  // (Array.isArray on a readonly array would narrow it to any[])
  const count = Array.isArray(children) ? children.length : -1;
  if (count < 1 || count > MAX_COMPOUND_CHILDREN) throw new RangeError(`compoundShape: ${count < 0 ? 'no' : count} children; 1 to ${MAX_COMPOUND_CHILDREN} fit`);
  const size = vec3();
  let radius = 0;
  const frozen = children.map((c, i) => {
    const at = `compoundShape: children[${i}]`;
    if (!['box', 'sphere', 'capsule', 'hull'].includes(c.shape) || (c.shape === 'hull') !== (c.hull !== undefined)) throw new Error(`${at}.shape must be 'box', 'sphere' or 'capsule', or 'hull' with its \`hull\` (and only a hull child has one)`);
    const numbers = [...c.position, ...c.rotation, ...c.size, c.friction];
    if (numbers.length !== 11 || !numbers.every(Number.isFinite)) throw new RangeError(`${at}: position (3), rotation (4), size (3) and friction must be finite`);
    if (!c.size.every((v) => v > 0)) throw new RangeError(`${at}.size must be positive`);
    if (c.shape === 'sphere' && !(c.size[0] === c.size[1] && c.size[1] === c.size[2])) throw new RangeError(`${at}.size: a sphere's three widths are its diameter`);
    if (c.shape === 'capsule' && !(c.size[0] === c.size[2] && c.size[1] >= c.size[0])) throw new RangeError(`${at}.size: a capsule's is (2r, 2(h + r), 2r)`);
    if (!(c.friction >= 0)) throw new RangeError(`${at}.friction must be at least 0`);
    const l = Math.hypot(c.rotation[0], c.rotation[1], c.rotation[2], c.rotation[3]);
    if (Math.abs(l - 1) > 1e-6) throw new RangeError(`${at}.rotation must be a unit quaternion`);
    const child: CompoundChild = Object.freeze({
      shape: c.shape,
      position: Object.freeze([c.position[0], c.position[1], c.position[2]] as const),
      rotation: Object.freeze([c.rotation[0], c.rotation[1], c.rotation[2], c.rotation[3]] as const),
      size: Object.freeze([c.size[0], c.size[1], c.size[2]] as const),
      friction: c.friction,
      ...(c.hull ? { hull: c.hull } : {}),
    });
    const tread = c.hull?.rollingCylinder ? cylinderBounds(c.size, rotate(vec3(), c.rotation, [0, 1, 0]), c.position) : null;
    const e = tread?.half ?? childExtent(child);
    for (let k = 0; k < 3; k++) size[k] = Math.max(size[k], 2 * (Math.abs(child.position[k]) + e[k]));
    radius = Math.max(radius, tread?.radius ?? childReach(child));
    return child;
  });
  return Object.freeze({ children: Object.freeze(frozen), size: Object.freeze([size[0], size[1], size[2]] as const), radius });
}

/** A compound body: opt-in, never made by the demo's scenes. */
export class Compound extends Rigid {
  readonly shape: CompoundShape;
  /** One proxy body a child, posed at the child's world pose before each use (never in the solver's list). */
  private readonly proxies: Rigid[];

  /**
   * A compound of `shape` with the given mass and principal moments (the caller's composition; mass 0 is fixed), its
   * principal frame at `position` turned by `rotation`. `friction` is the body's; each child collides with its own.
   */
  constructor(
    solver: Solver,
    shape: CompoundShape,
    mass: number,
    moments: ArrayLike<number>,
    friction: number,
    position: ArrayLike<number>,
    rotation: ArrayLike<number> = [0, 0, 0, 1],
    velocity: ArrayLike<number> = [0, 0, 0],
  ) {
    if (!(mass >= 0) || !Number.isFinite(mass) || moments.length !== 3 || !Array.from(moments).every((m) => m >= 0 && Number.isFinite(m))) {
      throw new RangeError('Compound: mass and moments must be finite and non-negative');
    }
    super(solver, shape.size, 0, friction, position, velocity);
    this.shape = shape;
    this.mass = mass;
    this.moment.set(mass > 0 ? [moments[0], moments[1], moments[2]] : [0, 0, 0]);
    this.radius = shape.radius;
    this.positionAng.set([rotation[0], rotation[1], rotation[2], rotation[3]]);
    // Proxies are made in a list of their own, so the solver never steps them
    const scratch = { bodies: [] as Rigid[] } as unknown as Solver;
    this.proxies = shape.children.map((c) => {
      if (c.shape === 'box' || c.shape === 'hull') return new Rigid(scratch, c.size, 0, c.friction, [0, 0, 0]);
      const r = c.size[0] / 2;
      return new Capsule(scratch, r, c.shape === 'sphere' ? 0 : Math.max(c.size[1] / 2 - r, 0), 0, c.friction, [0, 0, 0]);
    });
  }

  /** Child `i` as a body at its world pose now (the compound's pose times the child's). */
  proxy(i: number): Rigid {
    const p = this.proxies[i];
    const c = this.shape.children[i];
    transform(p.positionLin, this.positionLin, this.positionAng, c.position);
    qmul(p.positionAng, this.positionAng, c.rotation);
    return p;
  }

  /** Child `i`'s bounding sphere now: world centre and radius. */
  childSphere(i: number): { centre: V3; radius: number } {
    return { centre: transform(vec3(), this.positionLin, this.positionAng, this.shape.children[i].position), radius: childRadius(this.shape.children[i]) };
  }
}

export const isCompound = (body: Rigid | null): body is Compound => body instanceof Compound;

/** Children a body collides as: its compound's, or 1 (the body itself). */
export const childCount = (body: Rigid): number => (isCompound(body) ? body.shape.children.length : 1);

/** Child `i`'s friction (a whole body's own when `i` is -1). */
export const childFriction = (body: Rigid, i: number): number => (i >= 0 && isCompound(body) ? body.shape.children[i].friction : body.friction);

/** Whether child `i` (a whole body when -1) rolls: a sphere or capsule child, or a capsule body. */
export const childRolls = (body: Rigid, i: number): boolean => {
  if (i < 0 || !isCompound(body)) return isCapsule(body);
  const shape = body.shape.children[i].shape;
  return shape === 'sphere' || shape === 'capsule';
};

/** Child `i`'s bounding sphere (a whole body's when -1). */
export function childSphere(body: Rigid, i: number): { centre: ArrayLike<number>; radius: number } {
  return i >= 0 && isCompound(body) ? body.childSphere(i) : { centre: body.positionLin, radius: body.radius };
}

const proxyOf = (body: Rigid, i: number): Rigid => (i >= 0 && isCompound(body) ? body.proxy(i) : body);

/** A proxy-local point in its body's frame: the child's pose applied (a whole body's point as is). */
function toBody(body: Rigid, i: number, r: V3): V3 {
  if (i < 0 || !isCompound(body)) return r;
  const c = body.shape.children[i];
  return transform(vec3(), c.position, c.rotation, r);
}

/**
 * The contacts of child `childA` of `bodyA` with child `childB` of `bodyB` (-1: the whole body), as `collide` returns
 * them: the basis (normal from B to A) into `basisOut`, contact points in each body's own frame.
 */
export function collideChildren(bodyA: Rigid, childA: number, bodyB: Rigid, childB: number, basisOut: M3): RawContact[] {
  const raw = collide(proxyOf(bodyA, childA), proxyOf(bodyB, childB), basisOut);
  return raw.map((c) => ({ feature: c.feature, rA: toBody(bodyA, childA, c.rA), rB: toBody(bodyB, childB, c.rB) }));
}
