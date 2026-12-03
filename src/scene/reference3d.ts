// The scene spec and the 3D CPU reference: snapshot a built reference Solver into a spec, and
// build a reference Solver from a spec. The snapshot is what lets every existing scene builder
// (code that fills a Solver) produce a spec unchanged.

import { Particle, Rigid } from '../avbd3d/ref/body.ts';
import { DistanceConstraint, IgnoreCollision, Joint, Spring } from '../avbd3d/ref/forces.ts';
import { Manifold } from '../avbd3d/ref/manifold.ts';
import { transform, vec3 } from '../avbd3d/ref/math.ts';
import { Solver } from '../avbd3d/ref/solver.ts';
import { SdfCollisionAdapter } from '../avbd3d/ref/sdf/adapter.ts';
import { collisionParams, type CollisionParams } from '../avbd3d/ref/sdf/manifold.ts';
import { AnalyticField, type AnalyticSpec, type Field } from '../avbd3d/ref/sdf/shapes.ts';
import { hull, hullOf, isSail, isSphere, sail, sphere, type HullShape } from '../avbd3d/shapes.ts';
import { initialBodyCount, SCENE_SPEC_VERSION, sceneSpecVersion, type BlockRef, type BodySpec3D, type ElementSpec, type FieldSpec, type ConstraintSpec3D, type HullSpec, type ParticleSpec, type Quat4, type SceneSpec3D, type SpawnSpec, type Vec3 } from './spec.ts';

const v3 = (a: ArrayLike<number>): Vec3 => [a[0], a[1], a[2]];
const q4 = (a: ArrayLike<number>): Quat4 => [a[0], a[1], a[2], a[3]];
/** Unbounded values are null in a spec. */
const bounded = (x: number): number | null => (Number.isFinite(x) ? x : null);
const unbounded = (x: number | null): number => x ?? Infinity;
/** An emitter that has not finished by this step is treated as broken. */
const MAX_SPAWN_STEPS = 1_000_000;

/** Snapshots bodies, collecting the hulls they share into `hulls` (each stored once). */
function bodySnapshot(hulls: HullSpec[]): (b: Rigid) => BodySpec3D {
  const hullIndex = new Map<HullShape, number>();
  return (b) => {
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
  };
}

/** Bodies a scene adds as it runs (src/avbd3d/bench-scenes.ts Emitter3D): a function of the step alone. */
interface Emitter {
  bodies: number;
  spawn(step: number, solver: Solver): void;
}

/** What a snapshot needs to record an SDF scene: the adapter, and for each mesh field what names it. */
export interface SdfSource {
  adapter: SdfCollisionAdapter;
  /** A baked mesh field is not embedded in a spec: the asset it came from and its bake settings. */
  meshes?: Map<Field, { asset: string; bake: { resolution: number; normalize: boolean } }>;
}

function fieldSpec(field: Field, meshes: SdfSource['meshes']): FieldSpec {
  const extra = {
    ...(field.centerOfMass.some((x) => x !== 0) ? { centerOfMass: v3(field.centerOfMass) } : {}),
    ...(field.seeds.length ? { seeds: field.seeds.map(v3) } : {}),
  };
  if (field instanceof AnalyticField) return { type: 'analytic', shape: structuredClone(field.spec) as unknown as Extract<FieldSpec, { type: 'analytic' }>['shape'], ...extra };
  const mesh = meshes?.get(field);
  if (!mesh) throw new Error('specFromSolver3D: a mesh field needs its asset id and bake settings (SdfSource.meshes)');
  return { type: 'mesh', asset: mesh.asset, bake: { ...mesh.bake }, ...extra };
}

/**
 * The scene a reference Solver holds, as built and before any step: bodies and constraints in
 * creation order. Solver settings other than gravity are not part of a scene. Contacts are
 * skipped (the solver rebuilds them every step), and warm-start state is not captured, so
 * snapshot a scene before stepping it. With `emitter`, the bodies it adds as the scene runs are
 * recorded as the spec's spawns.
 *
 * Particles, distance elements and joints on a particle (attachments) make a version 2 spec.
 * The loader creates particles after every body and elements after every constraint, so a
 * solver built in another order is refused rather than recorded as a scene that steps differently.
 */
export function specFromSolver3D(solver: Solver, name: string, seed: number | null = null, emitter?: Emitter, sdf?: SdfSource): SceneSpec3D {
  if (solver.collisionDetection && !sdf) throw new Error('specFromSolver3D: the solver has a custom collision backend; pass its SDF adapter');
  if (sdf && sdf.adapter.solver !== solver) throw new Error('specFromSolver3D: the SDF adapter belongs to another solver');
  let rigidCount = solver.bodies.findIndex((b) => b.particle);
  if (rigidCount < 0) rigidCount = solver.bodies.length;
  else if (sdf || emitter) throw new Error(`specFromSolver3D: particles with ${sdf ? 'an SDF adapter' : 'spawns'} are not supported yet`);
  if (solver.bodies.slice(rigidCount).some((b) => !b.particle)) throw new Error('specFromSolver3D: a body created after a particle (the loader creates particles after every body)');
  const index = new Map<Rigid, number>(solver.bodies.map((b, i) => [b, i < rigidCount ? i : i - rigidCount]));
  const hulls: HullSpec[] = [];
  const bodies = solver.bodies.slice(0, rigidCount).map(bodySnapshot(hulls));
  const particles = solver.bodies.slice(rigidCount).map((p): ParticleSpec => ({
    position: v3(p.positionLin), velocity: v3(p.velocityLin), mass: p.mass, radius: p.radius, friction: p.friction,
  }));
  const at = (b: Rigid | null): number | null => (b ? index.get(b)! : null);
  const block = (b: Rigid | null): BlockRef | null => (!b ? null : b.particle ? { particle: index.get(b)! } : { body: index.get(b)! });
  const anchors = (rA: ArrayLike<number>, rB: ArrayLike<number>): { anchors?: [Vec3, Vec3] } =>
    ([...Array.from(rA), ...Array.from(rB)].some((x) => x !== 0) ? { anchors: [v3(rA), v3(rB)] } : {});
  const constraints: ConstraintSpec3D[] = [];
  const elements: ElementSpec[] = [];
  for (const f of solver.forces) {
    if (f instanceof Manifold) continue;
    if (f instanceof DistanceConstraint) {
      if ((f.bodyA?.particle && f.rA.some((x) => x !== 0)) || (f.bodyB.particle && f.rB.some((x) => x !== 0))) {
        throw new Error('specFromSolver3D: a distance anchor off a particle is a fixed world offset (a particle does not rotate); the spec needs it 0');
      }
      elements.push({ type: 'distance', blocks: [block(f.bodyA), block(f.bodyB)!], ...anchors(f.rA, f.rB), stiffness: bounded(f.stiffness), rest: f.rest });
      continue;
    }
    if (f.bodyA?.particle || f.bodyB.particle) {
      if (!(f instanceof Joint)) throw new Error(`specFromSolver3D: ${f.constructor.name} on a particle is not supported (use a distance element)`);
      if (f.stiffnessAng !== 0 || f.fracture !== Infinity || f.rest || f.restStart || f.yield !== Infinity || f.breakBend !== Infinity) {
        throw new Error('specFromSolver3D: a joint on a particle is an attachment: a ball joint with no angle lock, fracture or plasticity');
      }
      if ((f.bodyA?.particle && f.rA.some((x) => x !== 0)) || (f.bodyB.particle && f.rB.some((x) => x !== 0))) {
        throw new Error('specFromSolver3D: a joint anchor off a particle holds a fixed world offset (a particle does not rotate); use a distance element');
      }
      elements.push({ type: 'attachment', blocks: [block(f.bodyA), block(f.bodyB)!], ...anchors(f.rA, f.rB), stiffness: bounded(f.stiffnessLin) });
      continue;
    }
    if (elements.length) throw new Error('specFromSolver3D: a constraint created after an element (the loader creates elements after every constraint)');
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
  const spec: SceneSpec3D = { version: SCENE_SPEC_VERSION, dimension: '3d', name, seed, up: 'z', gravity: solver.gravity, hulls, bodies, constraints };
  if (particles.length) spec.particles = particles;
  if (elements.length) spec.elements = elements;
  spec.version = sceneSpecVersion(spec);
  if (sdf) {
    if (emitter) throw new Error('specFromSolver3D: spawns in an SDF scene are not supported');
    const fields: FieldSpec[] = [], fieldIndex = new Map<Field, number>();
    solver.bodies.forEach((b, i) => {
      const field = sdf.adapter.fieldOf(b);
      if (!field) return;
      if (!fieldIndex.has(field)) {
        fieldIndex.set(field, fields.length);
        fields.push(fieldSpec(field, sdf.meshes));
      }
      bodies[i].field = fieldIndex.get(field)!;
    });
    const defaults = collisionParams() as unknown as Record<string, number | boolean | undefined>;
    const params = Object.fromEntries(Object.entries(sdf.adapter.params).filter(([k, v]) => v !== undefined && v !== defaults[k])) as Record<string, number | boolean>;
    spec.sdf = { fields, params };
  }
  if (emitter) {
    // Run the emitter over the steps until it has added all its bodies. The hull collector is
    // new here, so emitted hulls are stored again rather than shared with the starting ones.
    const snapshot = bodySnapshot(hulls), scratch = new Solver(), spawns: SpawnSpec[] = [];
    let emitted = 0;
    for (let step = 0; emitted < emitter.bodies; step++) {
      if (step > MAX_SPAWN_STEPS) throw new Error(`specFromSolver3D: the emitter added ${emitted} of ${emitter.bodies} bodies in ${MAX_SPAWN_STEPS} steps`);
      emitter.spawn(step, scratch);
      if (scratch.forces.length) throw new Error('specFromSolver3D: an emitter that adds constraints is not supported');
      if (!scratch.bodies.length) continue;
      spawns.push({ step, first: bodies.length, count: scratch.bodies.length });
      bodies.push(...scratch.bodies.map(snapshot));
      emitted += scratch.bodies.length;
      scratch.clear();
    }
    if (spawns.length) spec.spawns = spawns;
  }
  return spec;
}

const shapesOf = new WeakMap<SceneSpec3D, HullShape[]>();

/** The spec's hulls as the solver's shapes, one object per hull so bodies sharing a hull share it. */
function hullShapes(spec: SceneSpec3D): HullShape[] {
  let shapes = shapesOf.get(spec);
  if (shapes) return shapes;
  shapes = spec.hulls.map((h): HullShape => ({
    vertices: Float32Array.from(h.vertices),
    faces: h.faces.map((f) => ({ normal: [...f.normal], d: f.d, verts: [...f.verts] })),
    edges: h.edges.map((e) => [...e]),
    volume: h.volume, moments: [...h.moments], size: [...h.size], radius: h.radius, center: [...h.center], rotation: [...h.rotation],
  }));
  shapesOf.set(spec, shapes);
  return shapes;
}

function addBody(solver: Solver, b: BodySpec3D, hulls: HullShape[]): void {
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

/** Add one body to `solver` as `spec` would (a hull's `hull` indexes the spec's hulls): bodies added while running. */
export function addBodyInto3D(spec: SceneSpec3D, body: BodySpec3D, solver: Solver): Rigid {
  if (body.shape === 'hull' && !spec.hulls[body.hull!]) throw new Error(`addBodyInto3D: no hull ${body.hull}`);
  addBody(solver, body, hullShapes(spec));
  return solver.bodies[solver.bodies.length - 1];
}

/**
 * Add to `solver` the bodies `spec` spawns before step `step` (0 for the first), in order.
 * Returns how many were added. Call it once per step, before stepping.
 */
export function spawnInto3D(spec: SceneSpec3D, step: number, solver: Solver): number {
  let added = 0;
  const hulls = hullShapes(spec);
  for (const w of spec.spawns ?? []) {
    if (w.step !== step) continue;
    for (let i = w.first; i < w.first + w.count; i++) addBody(solver, spec.bodies[i], hulls);
    added += w.count;
  }
  return added;
}

/**
 * Build `spec`'s starting state into a reference Solver (a new one, or `solver`, which keeps its
 * settings other than gravity; spawnInto3D adds the bodies it spawns). Bodies and constraints are created in the spec's order with its stated mass
 * properties, so the result steps exactly as the solver the spec was taken from. Particles follow
 * the bodies, and elements the constraints: a distance element is a DistanceConstraint, an
 * attachment a ball Joint with no angle lock, and a target a world point at its pose.
 */
export function toReference3D(spec: SceneSpec3D, solver = new Solver()): Solver {
  if (spec.sdf) throw new Error('toReference3D: the scene uses the SDF collision backend; use toSdfReference3D');
  return build(spec, solver);
}

/**
 * Build an SDF scene: the solver, and the SDF adapter attached to it with every body's field.
 * `mesh` supplies the baked field for a mesh field spec (by its asset id and bake settings);
 * analytic fields are built here.
 */
export function toSdfReference3D(spec: SceneSpec3D, mesh?: (field: Extract<FieldSpec, { type: 'mesh' }>) => Field, solver = new Solver()): { solver: Solver; adapter: SdfCollisionAdapter } {
  if (!spec.sdf) throw new Error('toSdfReference3D: the scene does not use the SDF collision backend');
  build(spec, solver);
  const adapter = new SdfCollisionAdapter(solver, spec.sdf.params as Partial<CollisionParams>);
  const fields = spec.sdf.fields.map((f): Field => {
    let field: Field;
    if (f.type === 'analytic') field = new AnalyticField(f.shape as unknown as AnalyticSpec);
    else if (mesh) field = mesh(f);
    else throw new Error(`toSdfReference3D: no loader for mesh field ${f.asset}`);
    if (f.centerOfMass) field.centerOfMass = [...f.centerOfMass];
    if (f.seeds) field.seeds = f.seeds.map((p) => [...p]);
    return field;
  });
  spec.bodies.forEach((b, i) => { if (b.field !== undefined) adapter.attach(solver.bodies[i], fields[b.field]); });
  return { solver, adapter };
}

function build(spec: SceneSpec3D, solver: Solver): Solver {
  solver.gravity = spec.gravity;
  const hulls = hullShapes(spec);
  for (let i = 0, n = initialBodyCount(spec); i < n; i++) addBody(solver, spec.bodies[i], hulls);
  const particles = (spec.particles ?? []).map((p) => new Particle(solver, p.mass, p.radius, p.position, p.velocity, p.friction));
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
  const block = (r: BlockRef): Rigid => ('body' in r ? solver.bodies[r.body] : particles[r.particle]);
  for (const e of spec.elements ?? []) {
    const [rA, rB] = e.anchors ?? [ZERO, ZERO];
    const a = e.blocks[0] && block(e.blocks[0]), b = block(e.blocks[1]);
    const t = e.target === undefined ? null : spec.targets![e.target];
    const pointA = t ? transform(vec3(), t.position, t.rotation, rA) : rA;
    if (e.type === 'distance') new DistanceConstraint(solver, a, b, pointA, rB, unbounded(e.stiffness), e.rest ?? -1);
    else new Joint(solver, a, b, pointA, rB, unbounded(e.stiffness), 0);
  }
  return solver;
}

const ZERO: Vec3 = [0, 0, 0];
