// The scene spec and the 2D CPU reference (the oracle port): snapshot a built reference Solver
// into a spec, and build a reference Solver from a spec. Nothing in src/avbd2d/ref changes.

import { Force, Rigid } from '../avbd2d/ref/body.ts';
import { IgnoreCollision, Joint, Motor, Spring } from '../avbd2d/ref/forces.ts';
import { Manifold } from '../avbd2d/ref/manifold.ts';
import { Solver } from '../avbd2d/ref/solver.ts';
import { SCENE_SPEC_VERSION, type BodySpec2D, type ConstraintSpec2D, type Rows, type RowSpec2D, type SceneSpec2D } from './spec.ts';

/** Rows whose unbounded value is `inf` (+∞ or −∞) become null; the opposite infinity has no encoding. */
function rowsOf(values: Float64Array, inf: number, what: string): Rows {
  return Array.from(values, (x) => {
    if (x === inf) return null;
    if (!Number.isFinite(x)) throw new Error(`specFromSolver2D: ${what} of ${x} cannot be stored`);
    return x;
  }) as Rows;
}
const setRows = (out: Float64Array, rows: Rows, inf: number): void => rows.forEach((x, i) => { out[i] = x ?? inf; });

/**
 * The scene a 2D reference Solver holds, as built and before any step. Solver settings other
 * than gravity are not part of a scene; contacts and warm-start state are not captured.
 */
export function specFromSolver2D(solver: Solver, name: string, seed: number | null = null): SceneSpec2D {
  const index = new Map<Rigid, number>(solver.bodies.map((b, i) => [b, i]));
  const bodies = solver.bodies.map((b): BodySpec2D => ({
    shape: 'box', size: [b.size[0], b.size[1]], position: [b.position[0], b.position[1], b.position[2]],
    velocity: [b.velocity[0], b.velocity[1], b.velocity[2]], mass: b.mass, inertia: b.moment, friction: b.friction, radius: b.radius,
  }));
  const at = (b: Rigid | null): number | null => (b ? index.get(b)! : null);
  const constraints: ConstraintSpec2D[] = [];
  for (const f of solver.forces) {
    if (f instanceof Manifold) continue;
    const base: RowSpec2D & { a: number | null; b: number } = {
      a: at(f.bodyA), b: at(f.bodyB)!,
      stiffness: rowsOf(f.stiffness, Infinity, 'stiffness'), fmin: rowsOf(f.fmin, -Infinity, 'fmin'),
      fmax: rowsOf(f.fmax, Infinity, 'fmax'), fracture: rowsOf(f.fracture, Infinity, 'fracture'),
    };
    if (f instanceof Joint) constraints.push({ ...base, type: 'joint', anchorA: [f.rA[0], f.rA[1]], anchorB: [f.rB[0], f.rB[1]], torqueArm: f.torqueArm, restAngle: f.restAngle });
    else if (f instanceof Spring) constraints.push({ ...base, type: 'spring', anchorA: [f.rA[0], f.rA[1]], anchorB: [f.rB[0], f.rB[1]], rest: f.rest });
    else if (f instanceof Motor) constraints.push({ ...base, type: 'motor', speed: f.speed });
    else if (f instanceof IgnoreCollision) constraints.push({ ...base, type: 'ignoreCollision' });
    else throw new Error(`specFromSolver2D: unsupported force ${f.constructor.name}`);
  }
  return { version: SCENE_SPEC_VERSION, dimension: '2d', name, seed, up: 'y', gravity: solver.gravity, bodies, constraints };
}

/**
 * Build `spec` into a 2D reference Solver (a new one, or `solver`, which keeps its settings
 * other than gravity), in the spec's order and with its stated mass properties, so the result
 * steps exactly as the solver the spec was taken from.
 */
export function toReference2D(spec: SceneSpec2D, solver = new Solver()): Solver {
  solver.gravity = spec.gravity;
  for (const b of spec.bodies) {
    const body = new Rigid(solver, b.size, 1, b.friction, b.position, b.velocity);
    body.mass = b.mass;
    body.moment = b.inertia;
    body.radius = b.radius;
  }
  const at = (i: number | null): Rigid | null => (i === null ? null : solver.bodies[i]);
  for (const c of spec.constraints) {
    let f: Force;
    if (c.type === 'joint') {
      const j = new Joint(solver, at(c.a), at(c.b)!, c.anchorA, c.anchorB);
      j.torqueArm = c.torqueArm;
      j.restAngle = c.restAngle;
      f = j;
    } else if (c.type === 'spring') f = new Spring(solver, at(c.a)!, at(c.b)!, c.anchorA, c.anchorB, 0, c.rest);
    else if (c.type === 'motor') f = new Motor(solver, at(c.a), at(c.b)!, c.speed, 0);
    else f = new IgnoreCollision(solver, at(c.a), at(c.b)!);
    setRows(f.stiffness, c.stiffness, Infinity);
    setRows(f.fmin, c.fmin, -Infinity);
    setRows(f.fmax, c.fmax, Infinity);
    setRows(f.fracture, c.fracture, Infinity);
  }
  return solver;
}
