// A common face over the 3D solvers (CPU reference, WebGPU in ./gpu) so the app and tests can
// drive either, and the scene registry: the demo's scenes plus the GPU-only showcase scenes.
// Both sims load a scene from its spec and looks (sceneData3D), and are picked, dragged and shot
// through the shared helper (../interaction/interaction3d.ts), which they serve as Interactive3D.

import { type CameraView, gpuScenes3D, hangingRope, type Scene3D, type SceneOptions } from './bench-scenes.ts';
import { starryNight } from './painting.ts';
import { monaLisaTower } from './tower.ts';
import { CUSTOM_3D } from './custom.ts';
import { referenceCommands3D } from '../interaction/commands3d.ts';
import { SNAPSHOT_LAYOUT, type Commands3D, type Interactive3D, type Pickable3D } from '../interaction/interaction3d.ts';
import { specFromSolver3D, spawnInto3D, toReference3D } from '../scene/reference3d.ts';
import type { SceneSpec3D } from '../scene/spec.ts';
import { applyLooks, looksFromSolver, type SceneLooks3D } from './looks.ts';
import { Joint, Spring } from './ref/forces.ts';
import { Manifold } from './ref/manifold.ts';
import { addScaled3, lengthSq, transform, vec3 } from './ref/math.ts';
import { scenes } from './ref/scenes.ts';
import { Solver, type SolverParams } from './ref/solver.ts';
import { isSphere } from './shapes.ts';
import { addLabel, clothsOf, cutsOf, labelsOf, type RopeStyle, ropesOf, setVisual, type Visual, visualOf } from './visuals.ts';

export interface SimStats3D {
  joints: number;
  contacts: number;
  kineticEnergy: number;
  maxJointError: number;
  /** How far the most bent joint has bent (rad): the turn from the rest a plastic joint started with to the one it holds now. */
  maxBend: number;
}

/** A rope through a chain of bodies (for drawing). */
export interface RopeView3D extends RopeStyle {
  links: number[];
  color: number;
}

/** A caption over body `bodies[0]`, or the midpoint of two (for drawing). */
export interface LabelView3D {
  bodies: number[];
  text: string;
}

/** A spring between bodies `a` and `b`, anchored at body-local points (for drawing). */
export interface SpringView3D {
  a: number;
  b: number;
  rA: ArrayLike<number>;
  rB: ArrayLike<number>;
}

/** Paint of shot cannonballs. */
export const CANNONBALL: Visual = { color: 0x3a3d42 };

/**
 * What the playground drives and draws. Picking, dragging and shooting go through
 * Interaction3D over the sim (it is the helper's Interactive3D).
 */
export interface Sim3D extends Interactive3D {
  readonly label: string;
  readonly params: SolverParams;
  readonly bodyCount: number;
  step(): void;
  position(i: number): ArrayLike<number>;
  /** Orientation quaternion (x, y, z, w). */
  orientation(i: number): ArrayLike<number>;
  size(i: number): ArrayLike<number>;
  isDynamic(i: number): boolean;
  /** Drawn as a sphere (the CPU reference collides a sphere as its bounding cube: ./shapes.ts). */
  isSphere(i: number): boolean;
  /** Level (unrotated) as built: a static slab that is can be the floor (a ramp can't). */
  isLevel(i: number): boolean;
  /** How the scene asked for body `i` to be drawn (./visuals.ts). */
  visual(i: number): Visual | undefined;
  /** Draw body `i` as `visual` from now on (a cannonball just shot). */
  setVisual(i: number, visual: Visual): void;
  springs(): SpringView3D[];
  /** Cloth sheets: grids of body indices. */
  cloths(): number[][][];
  ropes(): RopeView3D[];
  labels(): LabelView3D[];
  stats(): SimStats3D;
  /** Cut loose the joints the scene offers for it (visuals.ts addCut): a weight taken off its beam. */
  cut(): void;
  /** World-space segments (6 numbers each) for joints/springs, and contact points (3 each). */
  debugGeometry(lines: number[], points: number[]): void;
}

/** A scene with no bodies: for a sim made straight from a solver (tests), which spawns nothing. */
const NO_SPEC: SceneSpec3D = { version: 1, dimension: '3d', name: '', seed: null, up: 'z', gravity: 0, hulls: [], bodies: [], constraints: [] };

export class RefSim3D implements Sim3D {
  readonly label = 'Reference (CPU)';
  readonly solver: Solver;
  /** The scene it was loaded from: its spawns, and the hulls bodies added later may name. */
  readonly spec: SceneSpec3D;
  readonly commands: Commands3D;
  readonly poseLayout = SNAPSHOT_LAYOUT;
  private steps = 0;
  private state = new Float64Array(0);

  constructor(solver: Solver, spec: SceneSpec3D = NO_SPEC) {
    this.solver = solver;
    this.spec = spec;
    this.commands = referenceCommands3D(spec, solver);
  }

  get params(): SolverParams {
    return this.solver;
  }
  get bodyCount(): number {
    return this.solver.bodies.length;
  }
  step(): void {
    spawnInto3D(this.spec, this.steps++, this.solver);
    this.solver.step();
  }
  /** The current poses, 13 numbers per body (only position and rotation are filled). */
  poses(): Float64Array {
    const bodies = this.solver.bodies;
    if (this.state.length !== bodies.length * 13) this.state = new Float64Array(bodies.length * 13);
    for (let i = 0; i < bodies.length; i++) {
      this.state.set(bodies[i].positionLin, i * 13);
      this.state.set(bodies[i].positionAng, i * 13 + 3);
    }
    return this.state;
  }
  pickables(): readonly Pickable3D[] {
    return this.solver.bodies;
  }
  position(i: number): ArrayLike<number> {
    return this.solver.bodies[i].positionLin;
  }
  orientation(i: number): ArrayLike<number> {
    return this.solver.bodies[i].positionAng;
  }
  size(i: number): ArrayLike<number> {
    return this.solver.bodies[i].size;
  }
  isDynamic(i: number): boolean {
    return this.solver.bodies[i].mass > 0;
  }
  isSphere(i: number): boolean {
    return isSphere(this.solver.bodies[i]);
  }
  isLevel(i: number): boolean {
    return Math.abs(this.solver.bodies[i].positionAng[3]) > 0.9999;
  }
  visual(i: number): Visual | undefined {
    return visualOf(this.solver.bodies[i]);
  }
  setVisual(i: number, visual: Visual): void {
    setVisual(this.solver.bodies[i], visual);
  }
  springs(): SpringView3D[] {
    const index = new Map(this.solver.bodies.map((b, i) => [b, i]));
    return this.solver.forces.filter((f): f is Spring => f instanceof Spring).map((f) => ({ a: index.get(f.bodyA!)!, b: index.get(f.bodyB)!, rA: f.rA, rB: f.rB }));
  }
  cloths(): number[][][] {
    const index = new Map(this.solver.bodies.map((b, i) => [b, i]));
    return clothsOf(this.solver).map((grid) => grid.map((row) => row.map((b) => index.get(b)!)));
  }
  ropes(): RopeView3D[] {
    const index = new Map(this.solver.bodies.map((b, i) => [b, i]));
    return ropesOf(this.solver).map((r) => ({ ...r, links: r.links.map((b) => index.get(b)!) }));
  }
  labels(): LabelView3D[] {
    const index = new Map(this.solver.bodies.map((b, i) => [b, i]));
    return labelsOf(this.solver).map((l) => ({ bodies: l.bodies.map((b) => index.get(b)!), text: l.text }));
  }

  stats(): SimStats3D {
    let joints = 0;
    let contacts = 0;
    let maxJointError = 0;
    let maxBend = 0;
    const c = vec3();
    for (const f of this.solver.forces) {
      if (f instanceof Joint) {
        joints++;
        // Hard joints only (a drag's pull is soft)
        if (f.stiffnessLin === Infinity) maxJointError = Math.max(maxJointError, Math.sqrt(lengthSq(f.evaluateLin(c))));
        maxBend = Math.max(maxBend, f.bend);
      } else if (f instanceof Manifold) contacts += f.numContacts;
    }
    let kineticEnergy = 0;
    for (const b of this.solver.bodies) {
      if (b.mass <= 0) continue;
      const w = b.velocityAng;
      kineticEnergy += 0.5 * b.mass * lengthSq(b.velocityLin) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]);
    }
    return { joints, contacts, kineticEnergy, maxJointError, maxBend };
  }

  cut(): void {
    for (const joint of cutsOf(this.solver)) joint.destroy();
  }

  debugGeometry(lines: number[], points: number[]): void {
    const a = vec3();
    const b = vec3();
    for (const f of this.solver.forces) {
      if (f instanceof Joint || f instanceof Spring) {
        // Body centre to anchor on each side, so coincident joint anchors stay visible
        const bodyA = f.bodyA;
        if (bodyA) {
          transform(a, bodyA.positionLin, bodyA.positionAng, f.rA);
          lines.push(...bodyA.positionLin, ...a);
        } else a.set(f.rA);
        transform(b, f.bodyB.positionLin, f.bodyB.positionAng, f.rB);
        lines.push(...f.bodyB.positionLin, ...b);
        if (f instanceof Spring || !bodyA) lines.push(...a, ...b);
      } else if (f instanceof Manifold) {
        const bodyA = f.bodyA!;
        for (const c of f.contacts) {
          transform(a, bodyA.positionLin, bodyA.positionAng, c.rA);
          points.push(a[0], a[1], a[2]);
        }
      }
    }
  }
}

const dynamic = (solver: Solver) => solver.bodies.filter((b) => b.mass > 0);
/** Two significant digits at most: 0.275 → 0.28, 5 → 5. */
const short = (x: number) => Number(x.toPrecision(2)).toString();
/** Captions for what the demo's scenes vary: friction, mass, stiffness. */
const LOOKS: Record<string, (solver: Solver) => void> = {
  'Dynamic Friction': (solver) => dynamic(solver).forEach((b) => addLabel(solver, [b], `μ ${short(b.friction)}`)),
  'Static Friction': (solver) => dynamic(solver).forEach((b) => addLabel(solver, [b], `μ ${short(b.friction)}`)),
  'Stack Ratio': (solver) => dynamic(solver).forEach((b) => addLabel(solver, [b], `${b.mass.toLocaleString('en')} kg`)),
  'Spring Ratio': (solver) => {
    for (const f of solver.forces) if (f instanceof Spring) addLabel(solver, [f.bodyA!, f.bodyB], `k ${f.stiffness.toLocaleString('en')}`);
  },
};
/** Closer framings than the demo's one camera for its small scenes. */
const CAMERAS: Record<string, CameraView> = {
  Rope: { distance: 48, target: [0.5, 0, 0] },
  'Heavy Rope': { distance: 58, target: [0.5, 0, -3] },
  Spring: { distance: 18, target: [0, 0, 10] },
  Pyramid: { distance: 30, target: [0, 0, 5], elevation: 0.25 },
  Stack: { distance: 26, target: [0, 0, 7], elevation: 0.3 },
  'Stack Ratio': { distance: 34, target: [0, 0, 7], elevation: 0.3 },
  'Static Friction': { distance: 36, target: [-9, 0, 7], azimuth: 20, elevation: 0.35 },
  Bridge: { distance: 40, target: [0, 0, 8] },
  Breakable: { distance: 18, target: [0, 0, 4] },
  'Soft Body': { distance: 20, target: [0, 0, 6] },
  Ground: { distance: 14, target: [0, 0, 1.5] },
  'Dynamic Friction': { distance: 34, target: [8, -20, 0], azimuth: -150, elevation: 0.55 },
  'Spring Ratio': { distance: 30, target: [0, 0, 7] },
};

export const allScenes3D: Scene3D[] = [
  ...scenes.map((s): Scene3D => {
    // The rope, adjustable, built by the viewer (at its defaults, the demo's with one more link)
    if (s.name === 'Rope') {
      return { ...s, build: (solver, o) => hangingRope(solver, o?.length, o?.links, o?.weight), options: { length: 20, links: 20, weight: 0 }, camera: CAMERAS[s.name] };
    }
    // The demo's heavy rope: 18 links of 1 m and a 5 m block 500 times a link's mass
    if (s.name === 'Heavy Rope') return { ...s, build: (solver) => hangingRope(solver, 18, 18, 500, 5), camera: CAMERAS[s.name] };
    const look = LOOKS[s.name];
    return { ...s, build: look ? (solver: Solver) => (s.build(solver), look(solver)) : s.build, camera: CAMERAS[s.name] };
  }),
  ...gpuScenes3D,
  starryNight,
  monaLisaTower,
  {
    // Any showcase scene at a chosen size (./custom.ts; the viewer's panel sets the options)
    name: 'Custom',
    build: (solver, o) => CUSTOM_3D[o?.kind ?? 0].build(solver, o?.bodies ?? 20_000),
    options: { kind: 0, bodies: 20_000 },
    camera: (o) => CUSTOM_3D[o.kind].camera(o.bodies),
    params: (o) => CUSTOM_3D[o.kind].params ?? {},
    gpuOnly: true,
  },
];

export const sceneByName3D = (name: string): Scene3D => {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`unknown scene ${name}`);
  return scene;
};

/** A scene as data: what is simulated, and how the playground draws it (keyed by body index). */
export interface SceneData3D {
  spec: SceneSpec3D;
  looks: SceneLooks3D;
}

/** Scene `name` at `options` over its defaults, built once: its spec and its looks. */
export function sceneData3D(name: string, options?: SceneOptions): SceneData3D {
  const scene = sceneByName3D(name), all = { ...scene.options, ...options };
  const solver = new Solver();
  scene.build(solver, all);
  return { spec: specFromSolver3D(solver, scene.name, null, scene.emitter?.(all)), looks: looksFromSolver(solver) };
}

/** A reference solver loaded with `data`'s scene and tagged with its looks. */
export function loadReference3D(data: SceneData3D): Solver {
  const solver = toReference3D(data.spec);
  applyLooks(data.looks, solver);
  return solver;
}

/** The CPU reference sim of scene `scene` (from `data`, if already made by sceneData3D at `options`). */
export function createSim3D(scene: string, params: Partial<SolverParams> = {}, options?: SceneOptions, data: SceneData3D = sceneData3D(scene, options)): RefSim3D {
  const def = sceneByName3D(scene);
  if (def.gpuOnly) throw new Error(`${scene} needs the WebGPU solver`);
  const solver = loadReference3D(data);
  Object.assign(solver, params);
  return new RefSim3D(solver, data.spec);
}

/** Point `distance` along a ray. */
export const along = (origin: ArrayLike<number>, dir: ArrayLike<number>, distance: number): Float64Array =>
  addScaled3(vec3(), origin, dir, distance);
