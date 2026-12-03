// A scene's looks as plain data keyed by body index: what ./visuals.ts keeps in weak maps
// beside the reference objects, in a form that can sit next to a scene spec
// (docs/SCENE_SPEC.md) and be saved with it. Looks never affect the simulation.

import { Manifold } from './ref/manifold.ts';
import type { Joint } from './ref/forces.ts';
import type { Solver } from './ref/solver.ts';
import { addCloth, addCut, addLabel, addRope, clothsOf, cutsOf, labelsOf, type RopeStyle, ropesOf, setVisual, type Visual, visualOf } from './visuals.ts';

export interface SceneLooks3D {
  /** Per body, in the scene's body order; null: drawn the default way. */
  visuals: (Visual | null)[];
  /** Cloth sheets: grids of body indices. */
  cloths: number[][][];
  ropes: (RopeStyle & { links: number[]; color: number })[];
  labels: { bodies: number[]; text: string }[];
  /** Constraints the viewer can cut loose, as indices into the scene spec's constraints. */
  cuts: number[];
}

/** The looks a scene builder gave `solver`'s bodies, by index. Take it before stepping. */
export function looksFromSolver(solver: Solver): SceneLooks3D {
  const index = new Map(solver.bodies.map((b, i) => [b, i]));
  const constraints = solver.forces.filter((f) => !(f instanceof Manifold));
  return {
    visuals: solver.bodies.map((b) => {
      const v = visualOf(b);
      return v ? { ...v } : null;
    }),
    cloths: clothsOf(solver).map((grid) => grid.map((row) => row.map((b) => index.get(b)!))),
    ropes: ropesOf(solver).map(({ links, ...rest }) => ({ ...rest, links: links.map((b) => index.get(b)!) })),
    labels: labelsOf(solver).map((l) => ({ bodies: l.bodies.map((b) => index.get(b)!), text: l.text })),
    cuts: cutsOf(solver).map((j) => constraints.indexOf(j)),
  };
}

/**
 * Give `solver` (built from the scene's spec, so its bodies and constraints are in the spec's
 * order) the looks, as the scene's own builder would have: the viewers then draw it the same.
 */
export function applyLooks(looks: SceneLooks3D, solver: Solver): void {
  const body = (i: number) => {
    const b = solver.bodies[i];
    if (!b) throw new Error(`applyLooks: no body ${i}`);
    return b;
  };
  for (const grid of looks.cloths) addCloth(solver, grid.map((row) => row.map(body)));
  for (const { links, color, ...style } of looks.ropes) addRope(solver, links.map(body), color, style);
  for (const l of looks.labels) addLabel(solver, l.bodies.map(body), l.text);
  looks.visuals.forEach((v, i) => { if (v) setVisual(body(i), v); });
  const constraints = solver.forces.filter((f) => !(f instanceof Manifold));
  if (looks.cuts.length) addCut(solver, looks.cuts.map((i) => constraints[i] as Joint));
}
