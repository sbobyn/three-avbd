// One list of every scene the repository defines, each able to produce a scene spec
// (docs/SCENE_SPEC.md). The harness runs trials from this list; it adapts the existing
// registries (playground, bench, comparison) without changing them, so each still carries its
// own settings (camera, tier, validity) where it always did. Dev-only: not part of the package.

import { allScenes2D } from '../avbd2d/sim.ts';
import { Solver as Solver2D } from '../avbd2d/ref/solver.ts';
import { BENCH_CASES } from '../avbd3d/bench-cases.ts';
import { Solver as Solver3D } from '../avbd3d/ref/solver.ts';
import { looksFromSolver, type SceneLooks3D } from '../avbd3d/looks.ts';
import { allScenes3D } from '../avbd3d/sim.ts';
import { SdfCollisionAdapter } from '../avbd3d/ref/sdf/adapter.ts';
import { AnalyticField, type AnalyticSpec } from '../avbd3d/ref/sdf/shapes.ts';
import { CASES, jitterScene, makeScene, referenceFromScene, specFromScene } from '../comparison/scenes.ts';
import { specFromSolver2D } from '../scene/reference2d.ts';
import { specFromSolver3D } from '../scene/reference3d.ts';
import type { SceneSpec } from '../scene/spec.ts';

export type SceneSource = 'playground' | 'bench' | 'comparison';

export interface SceneDef {
  /** Stable and unique: source, dimension where a source has both, and the name as a slug. */
  id: string;
  /** The name the source registry uses. */
  name: string;
  dimension: '2d' | '3d';
  source: SceneSource;
  /** Adjustable settings and their defaults, for scenes that have them. */
  options?: Record<string, number>;
  /** Too large for the CPU solvers to run interactively (building the spec still works). */
  gpuOnly?: boolean;
  /** How the playground draws it, keyed by body index (3D playground scenes). */
  looks?(options?: Record<string, number>): SceneLooks3D;
  /** The scene as data, at `options` over its defaults. Builds the whole scene: can be slow for the largest. */
  spec(options?: Record<string, number>): SceneSpec;
}

/** A scene a registry lists that cannot produce a spec yet, and why. */
export interface UnsupportedScene {
  name: string;
  dimension: '2d' | '3d';
  source: SceneSource;
  reason: string;
}

const slug = (name: string): string => name.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-|-$/g, '');

export const unsupportedScenes: UnsupportedScene[] = [];

const playground3D = allScenes3D.map((s): SceneDef => ({
  id: `playground/3d/${slug(s.name)}`, name: s.name, dimension: '3d', source: 'playground',
  ...(s.options ? { options: s.options } : {}), ...(s.gpuOnly ? { gpuOnly: true } : {}),
  spec(options) {
    const solver = new Solver3D(), all = { ...s.options, ...options };
    s.build(solver, all);
    return specFromSolver3D(solver, s.name, null, s.emitter?.(all));
  },
  looks(options) {
    const solver = new Solver3D();
    s.build(solver, { ...s.options, ...options });
    return looksFromSolver(solver);
  },
}));

const playground2D = allScenes2D.flatMap((s): SceneDef[] => {
  const build = s.build;
  if (!build) {
    unsupportedScenes.push({ name: s.name, dimension: '2d', source: 'playground', reason: 'builds straight into the SoA solver; no reference solver to snapshot' });
    return [];
  }
  return [{
    id: `playground/2d/${slug(s.name)}`, name: s.name, dimension: '2d', source: 'playground', ...(s.gpuOnly ? { gpuOnly: true } : {}),
    spec() {
      const solver = new Solver2D();
      build(solver);
      return specFromSolver2D(solver, s.name);
    },
  }];
});

const bench = BENCH_CASES.map((c): SceneDef => ({
  id: `bench/${slug(c.name)}`, name: c.name, dimension: '3d', source: 'bench', gpuOnly: true,
  spec() {
    const solver = new Solver3D();
    c.build(solver);
    return specFromSolver3D(solver, c.name);
  },
}));

/**
 * Every comparison case takes: `jitter` (m; each dynamic body moved up to that far horizontally,
 * seeded by `jitterSeed`, to break a symmetric equilibrium) and `sdf` (1: bodies collide through
 * analytic sphere and box fields on the CPU reference, not as boxes). The defaults are the case as built.
 */
const comparisonOptions = { jitter: 0, jitterSeed: 1, sdf: 0 };

const comparison = CASES.map((name): SceneDef => ({
  id: `comparison/${slug(name)}`, name, dimension: '3d', source: 'comparison', options: comparisonOptions,
  spec(options) {
    const unknown = Object.keys(options ?? {}).filter((k) => !Object.hasOwn(comparisonOptions, k));
    if (unknown.length) throw new Error(`comparison/${slug(name)}: unknown option ${unknown.join(', ')}`);
    const { jitter, jitterSeed, sdf } = { ...comparisonOptions, ...options };
    if (!(jitter >= 0) || !Number.isInteger(jitterSeed) || (sdf !== 0 && sdf !== 1)) throw new Error(`comparison/${slug(name)}: jitter must be at least 0, jitterSeed whole and sdf 0 or 1`);
    const scene = jitterScene(makeScene(name), jitter, jitterSeed);
    if (!sdf) return specFromScene(scene);
    const solver = referenceFromScene(scene, 1 / 60, 1), adapter = new SdfCollisionAdapter(solver);
    const fields = new Map<string, AnalyticField>();
    solver.bodies.forEach((body, i) => {
      const { shape, size } = scene.bodies[i];
      const analytic: AnalyticSpec = shape === 'sphere' ? { kind: 'sphere', radius: size[0] / 2 } : { kind: 'box', halfExtents: size.map((v) => v / 2) as [number, number, number] };
      const key = JSON.stringify(analytic);
      if (!fields.has(key)) fields.set(key, new AnalyticField(analytic));
      adapter.attach(body, fields.get(key)!);
    });
    return specFromSolver3D(solver, scene.name, scene.seed, undefined, { adapter });
  },
}));

export const sceneDefs: readonly SceneDef[] = [...playground3D, ...playground2D, ...bench, ...comparison];

const byId = new Map(sceneDefs.map((d) => [d.id, d]));

export function sceneDef(id: string): SceneDef {
  const def = byId.get(id);
  if (!def) throw new Error(`unknown scene ${id}`);
  return def;
}
