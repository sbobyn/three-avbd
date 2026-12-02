// The scene spec and the 3D CPU reference: snapshot a built reference Solver into a spec, and
// build a reference Solver from a spec. The snapshot is what lets every existing scene builder
// (code that fills a Solver) produce a spec unchanged.

import { Rigid } from '../avbd3d/ref/body.ts';
import { IgnoreCollision, Joint, Spring } from '../avbd3d/ref/forces.ts';
import { Manifold } from '../avbd3d/ref/manifold.ts';
import { Solver } from '../avbd3d/ref/solver.ts';
import { hull, hullOf, isSail, isSphere, sail, sphere, type HullShape } from '../avbd3d/shapes.ts';
import { SCENE_SPEC_VERSION, type BodySpec3D, type ConstraintSpec3D, type HullSpec, type Quat4, type SceneSpec3D, type Vec3 } from './spec.ts';

const v3 = (a: ArrayLike<number>): Vec3 => [a[0], a[1], a[2]];
const q4 = (a: ArrayLike<number>): Quat4 => [a[0], a[1], a[2], a[3]];
/** Unbounded values are null in a spec. */
const bounded = (x: number): number | null => (Number.isFinite(x) ? x : null);
const unbounded = (x: number | null): number => x ?? Infinity;

/**
 * The scene a reference Solver holds, as built and before any step: bodies and constraints in
 * creation order. Solver settings other than gravity are not part of a scene. Contacts are
 * skipped (the solver rebuilds them every step), and warm-start state is not captured, so
 * snapshot a scene before stepping it.
 */
export function specFromSolver3D(solver: Solver, name: string, seed: number | null = null): SceneSpec3D {
  if (solver.collisionDetection) throw new Error('specFromSolver3D: a solver with a custom collision backend (SDF) is not supported yet');
  const index = new Map<Rigid, number>(solver.bodies.map((b, i) => [b, i]));
  const hullIndex = new Map<HullShape, number>();
  const hulls: HullSpec[] = [];
  const bodies = solver.bodies.map((b): BodySpec3D => {
    const shape = hullOf(b);
    const spec: BodySpec3D = {
      shape: shape ? 'hull' : isSphere(b) ? 'sphere' : 'box',
      size: v3(b.size), position: v3(b.positionLin), rotation: q4(b.positionAng),
      velocity: v3(b.velocityLin), angularVelocity: v3(b.velocityAng),
      mass: b.mass, inertia: v3(b.moment), friction: b.friction, radius: b.radius,
    };
    if (shape) {
      if (!hullIndex.has(shape)) {
        hullIndex.set(shape, hulls.length);
        hulls.push({
          vertices: Array.from(shape.vertices),
          faces: shape.faces.map((f) => ({ normal: v3(f.normal), d: f.d, verts: [...f.verts] })),
          edges: shape.edges.map((e) => [e[0], e[1], e[2], e[3]]),
          volume: shape.volume, moments: v3(shape.moments), size: v3(shape.size), radius: shape.radius,
          center: v3(shape.center), rotation: q4(shape.rotation),
        });
      }
      spec.hull = hullIndex.get(shape)!;
    }
    if (isSail(b)) spec.sail = true;
    return spec;
  });
  const at = (b: Rigid | null): number | null => (b ? index.get(b)! : null);
  const constraints: ConstraintSpec3D[] = [];
  for (const f of solver.forces) {
    if (f instanceof Manifold) continue;
    if (f instanceof Joint) {
      constraints.push({
        type: 'joint', a: at(f.bodyA), b: at(f.bodyB)!, anchorA: v3(f.rA), anchorB: v3(f.rB),
        stiffnessLin: bounded(f.stiffnessLin), stiffnessAng: bounded(f.stiffnessAng),
        fracture: bounded(f.fracture), fractureLinear: f.fractureLinear, torqueArm: f.torqueArm,
        rest: f.rest ? q4(f.rest) : null, restStart: f.restStart ? q4(f.restStart) : null,
        yield: bounded(f.yield), breakBend: bounded(f.breakBend),
      });
    } else if (f instanceof Spring) {
      constraints.push({ type: 'spring', a: at(f.bodyA)!, b: at(f.bodyB)!, anchorA: v3(f.rA), anchorB: v3(f.rB), stiffness: bounded(f.stiffness), rest: f.rest });
    } else if (f instanceof IgnoreCollision) {
      constraints.push({ type: 'ignoreCollision', a: at(f.bodyA), b: at(f.bodyB)! });
    } else {
      throw new Error(`specFromSolver3D: unsupported force ${f.constructor.name}`);
    }
  }
  return { version: SCENE_SPEC_VERSION, dimension: '3d', name, seed, up: 'z', gravity: solver.gravity, hulls, bodies, constraints };
}

/**
 * Build `spec` into a reference Solver (a new one, or `solver`, which keeps its settings other
 * than gravity). Bodies and constraints are created in the spec's order with its stated mass
 * properties, so the result steps exactly as the solver the spec was taken from.
 */
export function toReference3D(spec: SceneSpec3D, solver = new Solver()): Solver {
  solver.gravity = spec.gravity;
  const hulls = spec.hulls.map((h): HullShape => ({
    vertices: Float32Array.from(h.vertices),
    faces: h.faces.map((f) => ({ normal: [...f.normal], d: f.d, verts: [...f.verts] })),
    edges: h.edges.map((e) => [...e]),
    volume: h.volume, moments: [...h.moments], size: [...h.size], radius: h.radius, center: [...h.center], rotation: [...h.rotation],
  }));
  for (const b of spec.bodies) {
    const body = b.shape === 'hull' ? hull(solver, hulls[b.hull!], 1, b.friction, b.position, b.rotation, b.velocity)
      : b.shape === 'sphere' ? sphere(solver, b.size[0] / 2, 1, b.friction, b.position, b.velocity)
        : new Rigid(solver, b.size, 1, b.friction, b.position, b.velocity);
    body.size.set(b.size);
    body.positionAng.set(b.rotation);
    body.velocityAng.set(b.angularVelocity);
    body.mass = b.mass;
    body.moment.set(b.inertia);
    body.radius = b.radius;
    if (b.sail) sail(body);
  }
  const at = (i: number | null): Rigid | null => (i === null ? null : solver.bodies[i]);
  for (const c of spec.constraints) {
    if (c.type === 'joint') {
      const j = new Joint(solver, at(c.a), at(c.b)!, c.anchorA, c.anchorB, unbounded(c.stiffnessLin), unbounded(c.stiffnessAng), unbounded(c.fracture));
      j.fractureLinear = c.fractureLinear;
      j.torqueArm = c.torqueArm;
      j.rest = c.rest ? Float64Array.from(c.rest) : null;
      j.restStart = c.restStart ? Float64Array.from(c.restStart) : null;
      j.yield = unbounded(c.yield);
      j.breakBend = unbounded(c.breakBend);
    } else if (c.type === 'spring') {
      new Spring(solver, at(c.a)!, at(c.b)!, c.anchorA, c.anchorB, unbounded(c.stiffness), c.rest);
    } else {
      new IgnoreCollision(solver, at(c.a), at(c.b)!);
    }
  }
  return solver;
}
