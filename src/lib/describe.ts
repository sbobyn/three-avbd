// World.describe (STE-3346 slice 2, 2026-12-04; docs/API.md "Describing a World"): a World back to the
// scene spec World.load takes (docs/SCENE_SPEC.md). What a spec cannot hold is refused, never left out:
// every such thing found is listed in one World.DescribeError, so the whole gap shows at once.
//
// Orders, so that describe → World.load → describe gives the same document: bodies by slot (slots
// 0 .. n − 1 with no gap: the spec's indices are the loaded World's slots), constraints and elements in
// the order they were made (Joint, DistanceConstraints and Attachment `made`; World.load makes them in
// spec order), particle sets by region offset, targets by record. A distance constraint or attachment
// over several particles is one element each. Positions and velocities are as of the last readback (or
// as last set), a body's rotation scaled to unit length as the World stores one. A joint that broke or was
// removed holds nothing and is left out.
//
// Version 4 (STE-3733, 2026-12-04): a body's collision groups, gravity scale, damping and allowSleep false,
// a joint's torque thresholds and swing-twist limits, hinge position motors, and gravity off z (a vector;
// the number when it is [0, 0, g]) are written, each only when it is not the default, so a World without them describes at the version it did. Axes and rests are
// written as the World stores them after a load (`unit`, `unitAxis`: settled under the World's
// normalization), so a load does not move them by a bit; a swing-twist joint's swing axis as it was given.
// Static meshes and heightfields added with an `asset` id are written by asset and hash (`geometrySpec`);
// without one they are a gap.
//
// Also version 4 (STE-3733's last slice, 2026-12-04): sensors; distance constraints' strain limits and damping
// (their rest lengths are the elements' own, as for every distance element, never re-measured at load); bending
// elements with their weights (a handle's for all its elements, left out when the described positions give every
// one of them to the bit, so a handle is one run World.load makes in one call); aero
// elements, and with them the wind. World joints are written as the version 1 world joint (`a` null, a hard ball
// joint that never breaks), after the other constraints in slot order (the World places them after the other
// joints a step makes), with `worldAnchorPolicy` for 'inertial-hard'. Bending and aero elements follow the
// distance elements and attachments, each kind in the order placed (a step places each kind together).

import { Target, type RodElements, type TetElements, type AeroElements, type Attachment, type BendingElements, type DistanceConstraints, type ParticleSet, type PlacedEnd } from './particles.ts';
import type { Body, Joint, Vec3, WorldJoint } from './world.ts';
import { QuadraticBending } from '../avbd3d/ref/bending.ts';
import type { HullShape } from '../avbd3d/hull.ts';
import { compoundFrame, type CompoundGiven } from './compound.ts';
import { sceneSpecVersion, validateSceneSpec, type BlockRef, type BodySpec3D, type CompoundPartSpec, type ConstraintSpec3D, type ElementSpec, type HullSpec, type ParticleSetSpec, type ParticleSpec, type SceneSpec3D, type SwingTwistSpec, type TargetSpec, type WindSpec } from '../scene/spec.ts';
import { worldUnsupported } from '../scene/world3d.ts';

/** World.describe's options: the spec's header. */
export interface DescribeOptions {
  /** Default 'world'. */
  name?: string;
  /** Default null. */
  seed?: number | null;
}

/** One thing a scene spec cannot hold: where (`bodies[3]`, `joints (made 7)`, `world`) and why. */
export interface DescribeGap {
  at: string;
  why: string;
}

/** What World.describe throws: every gap found, grouped by why in the message. */
export class WorldDescribeError extends Error {
  readonly gaps: readonly DescribeGap[];
  constructor(gaps: readonly DescribeGap[]) {
    const byWhy = new Map<string, string[]>();
    for (const g of gaps) byWhy.set(g.why, [...(byWhy.get(g.why) ?? []), g.at]);
    const lines = [...byWhy].map(([why, at]) => `  - ${at.slice(0, 5).join(', ')}${at.length > 5 ? ` and ${at.length - 5} more` : ''}: ${why}`);
    super(`World.describe: a scene spec cannot hold ${gaps.length} thing${gaps.length === 1 ? '' : 's'} in this World (nothing is left out silently):\n${lines.join('\n')}`);
    this.name = 'WorldDescribeError';
    this.gaps = gaps;
  }
}

/** @internal The World's parts, as World.describeParts hands them over. */
export interface DescribeParts {
  slots: readonly (Body | null)[];
  massOf(body: Body): { mass: number; moments: Vec3 };
  joints: readonly Joint[];
  /** Placed ones by slot, then queued ones in the order added. */
  worldJoints: readonly WorldJoint[];
  sets: readonly ParticleSet[];
  distances: readonly DistanceConstraints[];
  bends: readonly BendingElements[];
  aeros: readonly AeroElements[];
  tets: readonly TetElements[];
  /** Rod elements (STE-3657): not described yet, reported as a gap. Optional for callers made before them. */
  rods?: readonly RodElements[];
  wind: { velocity: Vec3; gust: number; pressure: number; up: Vec3 };
  /** Self-colliding sets (setSelfCollision). */
  selfColliding: readonly ParticleSet[];
  /** Sets in vertex–triangle self-contact (setSelfContact): a spec cannot hold them yet (STE-3691 S3). Absent: none. */
  selfContacting?: number;
  /** excludeWhileHeld's lists, each with its set and constraint. */
  exclusions: readonly { set: ParticleSet; d: DistanceConstraints; list: Uint32Array }[];
  attachments: readonly Attachment[];
  targets: readonly Target[];
  forces: readonly Body[];
  impulses: readonly Body[];
  moves: readonly Body[];
  sdf: boolean;
  pools: number;
  gravity: Vec3;
  particleContactDistance: number;
  /** v turned by the unit quaternion q, as addStaticMesh and addHeightfield place their frames. */
  rotate(q: ArrayLike<number>, v: ArrayLike<number>): Vec3;
}

const finite = (v: number): number | null => (Number.isFinite(v) ? v : null);
const vec = (v: ArrayLike<number>): Vec3 => [v[0], v[1], v[2]];
const quat = (q: ArrayLike<number>): [number, number, number, number] => [q[0], q[1], q[2], q[3]];
/**
 * `v` settled under `step`, a normalization the World applies when it takes a value (dividing by a length):
 * applied until the values repeat, and the least of the cycle they repeat in (by their numbers in order). A
 * length that rounds can leave a value moving between two (A to B and back), so a load of A holds B; settling
 * B gives A again, so describe → load → describe gives the same document.
 */
function settle<T extends number[]>(v: T, step: (x: T) => T): T {
  const seen: T[] = [v];
  const same = (x: T, y: T) => x.every((c, i) => Object.is(c, y[i]));
  for (let k = 0; k < 32; k++) {
    const next = step(seen[seen.length - 1]);
    const at = seen.findIndex((x) => same(x, next));
    if (at >= 0) {
      const less = (x: T, y: T) => { const i = x.findIndex((c, j) => !Object.is(c, y[j])); return i >= 0 && x[i] < y[i]; };
      return seen.slice(at).reduce((m, x) => (less(x, m) ? x : m));
    }
    seen.push(next);
  }
  return seen[seen.length - 1];
}

/** A rotation as the World stores one (body-commands.ts `copyBodyPatch` for a body, `unitRotation` for a rest: divided by its length), settled. */
const unit = (q: ArrayLike<number>): [number, number, number, number] =>
  settle(quat(q), (r) => { const n = Math.hypot(...r); return r.map((v) => v / n) as [number, number, number, number]; });

/** A unit axis as addJoint stores one (`unitVector`: divided by its length), settled. */
const unitAxis = (v: ArrayLike<number>): Vec3 => settle(vec(v), (r) => { const n = Math.hypot(...r); return r.map((x) => x / n) as Vec3; });

/**
 * A gravity vector as the World holds one (World.gravity: set as a direction and a size, read back as their
 * product), settled: loading it gives it back.
 */
const settledGravity = (g: Vec3): Vec3 => settle(vec(g), (x) => {
  const size = Math.hypot(...x);
  const up = [-x[0] / size, -x[1] / size, -x[2] / size];
  return [up[0] * -size, up[1] * -size, up[2] * -size] as Vec3;
});

/**
 * A wind velocity as the World holds one (World.wind: set as a speed and an angle across, and z, read back as
 * their products), settled: loading it gives it back.
 */
const settledWind = (v: Vec3): Vec3 => settle(vec(v), (x) => {
  const speed = Math.hypot(x[0], x[1]), angle = Math.atan2(x[1], x[0]);
  return [speed * Math.cos(angle), speed * Math.sin(angle), x[2]] as Vec3;
});

const bits = new Float64Array(1), word = new BigInt64Array(bits.buffer);
/** The double after x (towards +∞). */
function nextUp(x: number): number {
  if (x === 0) return Number.MIN_VALUE;
  bits[0] = x;
  word[0] += x > 0 ? 1n : -1n;
  return bits[0];
}
/**
 * An x whose sum with c rounds to `sum` exactly, else null: sum − c, else the nearest of the doubles within 8 steps
 * of it either way, a step the larger of an ulp of sum − c and half an ulp of sum (where c is much larger than x,
 * the x that work lie many of their own ulps away). Determined by sum and c alone.
 */
function preimage(sum: number, c: number): number | null {
  const x = sum - c;
  if (x + c === sum) return x;
  const ulp = (v: number) => nextUp(Math.abs(v)) - Math.abs(v);
  const step = Math.max(ulp(x), ulp(sum) / 2);
  for (let k = 1; k <= 8; k++) {
    for (const y of [x + k * step, x - k * step]) if (y + c === sum) return y;
  }
  return null;
}

/**
 * A static mesh or heightfield added with an asset id (version 4): its asset and hash, its cook options or grid,
 * and the pose of its own frame (what addStaticMesh / addHeightfield take: the body's box centre less the
 * frame's centre offset, turned), chosen so a load places the body where it is. A kinematic mesh is written
 * at its pose as of the last readback; its velocity is not authored content and is written 0.
 */
function geometrySpec(b: Body, parts: DescribeParts): BodySpec3D {
  const rotation = unit(b.rotation);
  // The rotation the loader's addStaticMesh / addHeightfield will hold (copyBodyPatch: divided by its length)
  const n = Math.hypot(...rotation);
  const held = rotation.map((v) => v / n);
  const center = parts.rotate(held, b.mesh ? b.mesh.center : b.heightfield!.center);
  // The frame position the loader turns into the body's, p + center (as addStaticMesh computes it), per axis: one
  // whose sum is the body's position exactly, so the loaded body is where this one is to the bit; where there is
  // none (the load's rotation, so its centre offset, can differ by an ulp from the one this body was placed with),
  // one for the position the load gives, which the load gives again, so the document repeats
  const position = vec(b.position).map((x, k) => {
    const c = center[k];
    return (preimage(x, c) ?? preimage((x - c) + c, c) ?? x - c) + 0;
  }) as Vec3;
  const size = vec(b.size);
  const { id, hash } = b.asset!;
  const spec: BodySpec3D = {
    shape: b.shape as 'mesh' | 'heightfield', size, position, rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0],
    mass: 0, inertia: [0, 0, 0], friction: b.friction, radius: Math.hypot(...size) / 2,
    ...(b.group >>> 0 !== 1 ? { group: b.group >>> 0 } : {}), ...(b.collidesWith >>> 0 !== 0xffffffff ? { collidesWith: b.collidesWith >>> 0 } : {}),
    ...(!b.allowSleep ? { allowSleep: false as const } : {}),
  };
  if (b.mesh) {
    const o = b.mesh.options;
    spec.mesh = { asset: id, hash, ...(o.doubleSided ? { doubleSided: true as const } : {}), ...(o.edgeAngle !== undefined ? { edgeAngle: o.edgeAngle } : {}), ...(o.weld !== undefined ? { weld: o.weld } : {}) };
  } else {
    const hf = b.heightfield!.heightfield;
    spec.heightfield = { asset: id, hash, rows: hf.rows, columns: hf.columns, size: [hf.size[0], hf.size[1]], precision: hf.precision };
  }
  return spec;
}

/**
 * A compound's parts-frame pose (what addCompound takes). While the body is where it was added, the pose it was
 * given, so a load composes and places it as the original was, to the bit. Once it has moved, the body's turn less
 * the principal frame's and, per axis, a frame position whose sum with the centre-of-mass offset is the body's
 * position (as for a mesh's frame); a load of that is where it was added, so the next describe repeats it.
 */
function compoundPose(b: Body, given: CompoundGiven): { position: Vec3; rotation: [number, number, number, number] } {
  const same = (x: readonly number[], y: readonly number[]) => x.every((v, k) => Object.is(v, y[k]));
  if (given.at && same(b.position, given.at.position) && same(b.rotation, given.at.rotation)) {
    return { position: given.position ? vec(given.position) : [0, 0, 0], rotation: given.rotation ? quat(given.rotation) : [0, 0, 0, 1] };
  }
  const { rotation, offset } = compoundFrame({ centerOfMass: given.centerOfMass, rotation: given.principal }, b.rotation);
  const position = vec(b.position).map((x, k) => (preimage(x, offset[k]) ?? preimage((x - offset[k]) + offset[k], offset[k]) ?? x - offset[k]) + 0) as Vec3;
  return { position, rotation: quat(rotation) };
}

/** @internal The spec of a World's parts, or WorldDescribeError listing every gap. */
export function describeWorld(parts: DescribeParts, options: DescribeOptions): SceneSpec3D {
  const gaps: DescribeGap[] = [];
  const gap = (at: string, why: string) => gaps.push({ at, why });

  // World-wide
  // Gravity: the number along z when it is [0, 0, g] (versions 1 to 3 keep their documents), else the vector (version 4)
  const [gx, gy, gz] = parts.gravity;
  // (+ 0: a zero read back as −0, as zero gravity is, is written as 0, which JSON keeps)
  const gravity = gx === 0 && gy === 0 ? gz + 0 : settledGravity(parts.gravity).map((g) => g + 0) as Vec3;
  if (parts.sdf) gap('world', 'SDF collisions (a spec names fields by asset; the World loader does not build them)');
  if (parts.pools) gap('world', 'body pools (reserved slots)');
  if (parts.selfContacting) gap('world', 'vertex–triangle self-contact (setSelfContact; a spec holds it from STE-3691 S3)');

  // Bodies: slots 0 .. n − 1, every one live and enabled
  const last = parts.slots.reduce((at, b, i) => (b?.alive ? i : at), -1);
  const bodies: BodySpec3D[] = [];
  const hulls: HullSpec[] = [];
  const hullIndex = new Map<HullShape, number>();
  const partHullIndex = new Map<HullShape, number>();
  /**
   * A hull's index in `hulls`, written once per shape. A hull body's pose is the hull's principal frame, as the
   * loader places it, so its entry has no offset; a compound's hull part keeps the hull's centre and rotation
   * (they place its principal frame in the part's points' frame), in an entry of its own unless they are none.
   */
  const hullOf = (shape: HullShape, part: boolean): number => {
    const offset = part && !(shape.center.every((x) => x === 0) && shape.rotation[0] === 0 && shape.rotation[1] === 0 && shape.rotation[2] === 0 && shape.rotation[3] === 1);
    const index = offset ? partHullIndex : hullIndex;
    let k = index.get(shape);
    if (k === undefined) {
      index.set(shape, (k = hulls.length));
      hulls.push({
        vertices: Array.from(shape.vertices), faces: shape.faces.map((f) => ({ normal: vec(f.normal), d: f.d, verts: [...f.verts] })),
        edges: shape.edges.map((e) => [e[0], e[1], e[2], e[3]]), volume: shape.volume, moments: vec(shape.moments), size: vec(shape.size),
        ...(shape.rollingCylinder ? { rollingCylinder: true as const } : {}),
        radius: shape.radius, center: offset ? vec(shape.center) : [0, 0, 0], rotation: offset ? quat(shape.rotation) : [0, 0, 0, 1],
      });
    }
    return k;
  };
  for (let i = 0; i <= last; i++) {
    const b = parts.slots[i];
    const at = `bodies[${i}]`;
    if (!b?.alive) {
      gap(at, 'is an empty slot (a body was removed): a spec numbers bodies from 0 with no gap');
      continue;
    }
    if (!b.enabled) gap(at, 'is disabled (setEnabled(false))');
    if ((b.shape === 'mesh' || b.shape === 'heightfield') && !b.asset) gap(at, `is a ${b.shape === 'mesh' ? 'static mesh' : 'heightfield'} added without an asset id (the \`asset\` option: a spec names geometry by asset and hash)`);
    if (b.shape === 'mesh' || b.shape === 'heightfield') {
      if (b.asset) bodies.push(geometrySpec(b, parts));
      continue;
    }
    if (b.shape !== 'box' && b.shape !== 'sphere' && b.shape !== 'capsule' && b.shape !== 'hull' && b.shape !== 'compound') continue;
    const { mass, moments } = parts.massOf(b);
    const size = vec(b.size);
    const spec: BodySpec3D = {
      shape: b.shape, size, position: vec(b.position), rotation: unit(b.rotation), velocity: vec(b.velocity), angularVelocity: vec(b.angularVelocity),
      mass, inertia: moments, friction: b.friction,
      radius: b.shape === 'sphere' ? size[0] / 2 : b.shape === 'capsule' ? size[1] / 2 : b.shape === 'hull' ? b.hull!.radius : Math.hypot(...size) / 2,
      // Version 4, each only when it is not the default
      // Masks as the solver's u32 words hold them (the World takes -3 for ~2 as well as 0xfffffffd)
      ...(b.group >>> 0 !== 1 ? { group: b.group >>> 0 } : {}), ...(b.collidesWith >>> 0 !== 0xffffffff ? { collidesWith: b.collidesWith >>> 0 } : {}),
      ...(b.gravityScale !== 1 ? { gravityScale: b.gravityScale } : {}),
      ...(b.damping.linear !== 0 || b.damping.angular !== 0 ? { damping: { linear: b.damping.linear, angular: b.damping.angular } } : {}),
      ...(!b.allowSleep ? { allowSleep: false as const } : {}),
      ...(b.sensor ? { sensor: true as const } : {}),
    };
    if (b.shape === 'hull') spec.hull = hullOf(b.hull!, false);
    if (b.shape === 'compound') {
      const given = b.compound!.given;
      if (!given) {
        gap(at, 'is a compound whose parts were not recorded (made other than by addCompound)');
        continue;
      }
      Object.assign(spec, compoundPose(b, given));
      spec.compound = {
        parts: given.parts.map((p): CompoundPartSpec => ({
          shape: p.shape, position: vec(p.position), rotation: quat(p.rotation),
          ...(p.size ? { size: vec(p.size) } : {}), ...(p.radius !== undefined ? { radius: p.radius } : {}),
          ...(p.halfLength !== undefined ? { halfLength: p.halfLength } : {}), ...(p.hull ? { hull: hullOf(p.hull, true) } : {}),
          density: p.density, friction: p.friction,
        })),
      };
    }
    bodies.push(spec);
  }
  for (const b of parts.forces) gap(`bodies[${b.index}]`, 'has a standing force (applyForce)');
  for (const b of parts.impulses) gap(`bodies[${b.index}]`, 'has an impulse not yet applied (applyImpulse; step first)');
  for (const b of parts.moves) gap(`bodies[${b.index}]`, 'is moving to a pose (moveTo)');

  // Particles: sets by region offset; a pin attachment's particle keeps its mass (the pin is the element)
  const sets = [...parts.sets].sort((a, b) => a.offset - b.offset);
  const base = new Map<ParticleSet, number>();
  const particles: ParticleSpec[] = [];
  for (const set of sets) {
    base.set(set, particles.length);
    const p = set.positions, v = set.velocities;
    for (let k = 0; k < set.count; k++) {
      particles.push({ position: [p[3 * k], p[3 * k + 1], p[3 * k + 2]], velocity: [v[3 * k], v[3 * k + 1], v[3 * k + 2]], mass: set.pinned[k] ? 0 : set.masses[k], radius: set.radius, friction: set.friction });
    }
  }
  const particleSets: ParticleSetSpec[] = sets.map((s) => ({ first: base.get(s)!, count: s.count, ...(parts.selfColliding.includes(s) ? { selfCollision: true as const } : {}), ...(s.damping > 0 ? { damping: s.damping } : {}) }));
  // Without particleSets the loader makes a set of each run sharing a radius and friction: state them only when that differs
  const runs: { first: number; count: number }[] = [];
  particles.forEach((p, i) => {
    const r = runs[runs.length - 1];
    if (r && particles[r.first].radius === p.radius && particles[r.first].friction === p.friction) r.count++;
    else runs.push({ first: i, count: 1 });
  });
  const sameRuns = runs.length === particleSets.length && runs.every((r, i) => r.first === particleSets[i].first && r.count === particleSets[i].count);

  // Targets by record; group runs; drives
  const targets = [...parts.targets].filter((t) => t.alive).sort((a, b) => a.index - b.index);
  const targetIndex = new Map(targets.map((t, i) => [t, i]));
  const targetSpecs: TargetSpec[] = targets.map((t, i) => ({ name: `target ${i}`, position: vec(t.position), rotation: quat(t.rotation) }));
  const groupRuns = new Map<object, { first: number; count: number }>();
  targets.forEach((t, i) => {
    if (!t.group) return;
    const run = groupRuns.get(t.group);
    if (run) run.count++;
    else groupRuns.set(t.group, { first: i, count: 1 });
  });
  const drives = targets.flatMap((t, i) => [...t.drives].map(([body, offset]) => ({ target: i, body: body.index, offset: { position: vec(offset.position), rotation: quat(offset.rotation) } })));

  // Constraints: joints in the order made, broken and removed ones left out
  const constraintsMade: { made: number; spec: ConstraintSpec3D }[] = [];
  for (const j of [...parts.joints].sort((a, b) => a.made - b.made)) {
    if (!j.holding) continue;
    const at = `joints (made ${j.made}, bodies[${j.a.index}]–bodies[${j.b.index}])`;
    const ends = { a: j.a.index, b: j.b.index, anchorA: vec(j.anchorA), anchorB: vec(j.anchorB) };
    if (j.type === 'spring') {
      constraintsMade.push({ made: j.made, spec: { type: 'spring', ...ends, stiffness: j.stiffness, rest: j.rest } });
      continue;
    }
    if (j.type === 'slider') {
      gap(at, 'is a slider (a scene spec has no slider joint yet)');
      continue;
    }
    const torque = Number.isFinite(j.breakTorque) ? { fractureTorque: j.breakTorque } : {};
    if (j.type === 'hinge') {
      const m = j.motor;
      // A loaded hinge starts within a half turn of its angle-0 pose: a position motor's target counts from there
      if (m?.type === 'position' && Math.abs(j.angle) > Math.PI) gap(at, `has turned ${j.angle} rad, past a half turn, with a position motor (a loaded hinge starts within ±π, and its target would be a whole turn off)`);
      const [lo, hi] = j.limits!;
      constraintsMade.push({
        made: j.made,
        spec: {
          type: 'hinge', ...ends, axisA: unitAxis(j.axisA!), rest: unit(j.restRotation!),
          ...(Number.isFinite(lo) || Number.isFinite(hi) ? { limits: [finite(lo), finite(hi)] as [number | null, number | null] } : {}),
          ...(m?.type === 'velocity' ? { motor: { type: 'velocity' as const, speed: m.speed, maxTorque: m.maxTorque } } : {}),
          ...(m?.type === 'position' ? {
            motor: {
              type: 'position' as const, targetAngle: m.targetAngle, maxTorque: m.maxTorque,
              ...(m.stiffness !== undefined ? { stiffness: m.stiffness } : {}), ...(m.damping !== undefined ? { damping: m.damping } : {}),
            },
          } : {}),
          fracture: finite(j.breakForce), fractureLinear: j.breakOnPull, ...torque,
        },
      });
      continue;
    }
    if (j.type === 'fixed' && (Number.isFinite(j.yieldForce) || Number.isFinite(j.yieldTorque)) && j.bend > 0) gap(at, 'has yielded (a plastic joint bent from its rest: the World cannot start one bent)');
    const s = j.a.size, t = j.b.size;
    let swingTwist: SwingTwistSpec | undefined;
    if (j.swingTwist) {
      const st = j.swingTwist, axisA = unitAxis(st.axisA);
      swingTwist = {
        // The swing axis addJoint was given, not the frame's y read back (Joint.swingAxisGiven): none, and the load makes the solver's
        axisA, ...(j.swingAxisGiven ? { swingAxisA: unitAxis(j.swingAxisGiven) } : {}),
        ...(st.swing ? { swing: [st.swing[0], st.swing[1]] as [number, number] } : {}),
        ...(st.twist ? { twist: [finite(st.twist[0]), finite(st.twist[1])] as [number | null, number | null] } : {}),
      };
    }
    constraintsMade.push({
      made: j.made,
      spec: {
        type: 'joint', ...ends, stiffnessLin: null, stiffnessAng: j.type === 'ball' ? 0 : null, fracture: finite(j.breakForce), fractureLinear: j.breakOnPull,
        torqueArm: (s[0] + t[0]) ** 2 + (s[1] + t[1]) ** 2 + (s[2] + t[2]) ** 2,
        rest: (j.type === 'fixed' || swingTwist) && j.restRotation ? unit(j.restRotation) : null, restStart: null,
        yield: j.type === 'fixed' ? finite(j.yieldForce) : null, breakBend: j.type === 'fixed' ? finite(j.breakBend) : null,
        ...torque, ...(j.type === 'fixed' && Number.isFinite(j.yieldTorque) ? { yieldTorque: j.yieldTorque } : {}), ...(swingTwist ? { swingTwist } : {}),
      },
    });
  }

  // World joints: the version 1 world joint (a null), after the others (a step places them after its other joints)
  const worldJoints: ConstraintSpec3D[] = parts.worldJoints.map((j) => {
    const s = j.body.size;
    return {
      type: 'joint', a: null, b: j.body.index, anchorA: vec(j.anchorWorld), anchorB: vec(j.anchorBody), stiffnessLin: null, stiffnessAng: 0,
      fracture: null, fractureLinear: false, torqueArm: s[0] ** 2 + s[1] ** 2 + s[2] ** 2, rest: null, restStart: null, yield: null, breakBend: null,
      ...(j.policy === 'inertial-hard' ? { worldAnchorPolicy: 'inertial-hard' as const } : {}),
    };
  });

  // Elements: distance constraints and attachments in the order made, one per particle pair or particle
  const block = (e: PlacedEnd): BlockRef | null => ('point' in e ? null : 'body' in e ? { body: e.body.index } : { particle: base.get(e.set)! + e.index });
  const anchor = (e: PlacedEnd): Vec3 => ('point' in e ? vec(e.point) : 'body' in e ? vec(e.anchor) : [0, 0, 0]);
  const elementsMade: { made: number; specs: ElementSpec[]; d?: DistanceConstraints }[] = [];
  for (const d of [...parts.distances].sort((a, b) => a.made - b.made)) {
    if (!d.holding) continue;
    const at = `distance constraints (made ${d.made})`;
    if (!d.enabled) gap(at, 'are disabled (setEnabled(false))');
    const specs = d.ends.map(([x, y], k): ElementSpec => {
      // The spec's second end is a block: a world point goes first
      const [p, q] = 'point' in y ? [y, x] : [x, y];
      if ('point' in q) gap(at, 'join two world points');
      else if (!('set' in p) && !('set' in q)) gap(at, 'have no particle end (the World loader needs one)');
      return {
        type: 'distance', blocks: [block(p), block(q) ?? { body: 0 }], anchors: [anchor(p), anchor(q)], stiffness: d.stiffness === 'hard' ? null : d.stiffness, rest: d.rest[k],
        ...(d.strainLimit > 0 ? { strainLimit: d.strainLimit } : {}), ...(d.damping > 0 ? { damping: d.damping } : {}),
      };
    });
    elementsMade.push({ made: d.made, specs, d });
  }
  for (const a of [...parts.attachments].sort((x, y) => x.made - y.made)) {
    if (!a.holding) continue;
    const stiffness = a.stiffness === 'hard' ? null : a.stiffness;
    const specs = a.indices.map((i, k): ElementSpec => {
      const particle = { particle: base.get(a.set)! + i };
      if (a.skin) {
        const influences = a.skin.influences[k];
        return {
          type: 'attachment', blocks: [null, particle], stiffness,
          skin: { targets: influences.map((f) => targetIndex.get(a.skin!.targets[f.target])!), weights: influences.map((f) => f.weight), anchors: influences.map((f) => vec(f.local)) },
        };
      }
      if (a.to instanceof Target) return { type: 'attachment', blocks: [null, particle], target: targetIndex.get(a.to)!, anchors: [vec(a.locals[k]), [0, 0, 0]], stiffness };
      if (a.to) return { type: 'attachment', blocks: [{ body: a.to.index }, particle], anchors: [vec(a.locals[k]), [0, 0, 0]], stiffness };
      return { type: 'attachment', blocks: [null, particle], anchors: [vec(a.locals[k]), [0, 0, 0]], stiffness };
    });
    elementsMade.push({ made: a.made, specs });
  }
  const elements = elementsMade.sort((a, b) => a.made - b.made).flatMap((e) => e.specs);
  // Pairs kept apart while a distance element holds (version 4, STE-3737): record k of d is element first(d) + k
  const firstElement = new Map<DistanceConstraints, number>();
  elementsMade.reduce((at, e) => {
    if (e.d) firstElement.set(e.d, at);
    return at + e.specs.length;
  }, 0);
  for (const { set, d, list } of parts.exclusions) {
    const at = firstElement.get(d), first = base.get(set);
    if (at === undefined || first === undefined) continue; // A constraint no longer holding keeps nothing apart
    const s = particleSets[sets.indexOf(set)];
    const triples = (s.excludeWhileHeld ??= []);
    for (let i = 0; i < list.length; i += 3) triples.push([at + list[i], first + list[i + 1], first + list[i + 2]]);
  }
  // Bending elements, in the order placed (version 4): a handle's weights for all its elements, unless the described
  // positions give every one of them to the bit (so a handle loads as one run, one addBending call: World.load)
  for (const b of parts.bends) {
    if (!b.holding) continue;
    if (!b.enabled) gap(`bending elements (${b.count} on particles[${base.get(b.set)}..])`, 'are disabled (setEnabled(false))');
    const first = base.get(b.set)!, positions = b.set.positions;
    const at = (i: number) => positions.subarray(3 * i, 3 * i + 3);
    const same = (e: number): boolean => {
      const q = b.quads.subarray(4 * e, 4 * e + 4);
      try {
        const w = QuadraticBending.weights(at(q[0]), at(q[1]), at(q[2]), at(q[3]));
        return Object.is(Math.fround(w.c), b.c[e]) && [0, 1, 2, 3].every((l) => Object.is(Math.fround(w.K[l]), b.K[4 * e + l]));
      } catch {
        return false; // A degenerate shape now: the weights are written
      }
    };
    let written = false;
    for (let e = 0; e < b.count && !written; e++) written = !same(e);
    for (let e = 0; e < b.count; e++) {
      const K = Array.from(b.K.subarray(4 * e, 4 * e + 4)) as [number, number, number, number];
      elements.push({
        type: 'bending', particles: Array.from(b.quads.subarray(4 * e, 4 * e + 4), (i) => first + i) as [number, number, number, number], stiffness: b.stiffness,
        ...(b.damping > 0 ? { damping: b.damping } : {}), ...(written ? { weights: { K, c: b.c[e] } } : {}),
      });
    }
  }
  // Aero elements, in the order placed (version 4), and the wind they feel
  for (const a of parts.aeros) {
    if (!a.holding) continue;
    if (!a.enabled) gap(`aero elements (${a.count} on particles[${base.get(a.set)}..])`, 'are disabled (setEnabled(false))');
    const first = base.get(a.set)!;
    for (let t = 0; t < a.count; t++) {
      elements.push({ type: 'aero', particles: Array.from(a.triangles.subarray(3 * t, 3 * t + 3), (i) => first + i) as [number, number, number], ...(a.drag !== 1 ? { drag: a.drag } : {}) });
    }
  }
  // Tet elements (STE-3658 slice 2) have no scene spec element yet
  for (const t of parts.tets) if (t.holding) gap(`tet elements (${t.count} on particles[${base.get(t.set)}..])`, 'have no scene spec element yet');
  for (const r of parts.rods ?? []) if (r.holding) gap(`rod elements (${r.count} on particles[${base.get(r.set)}..])`, 'have no scene spec element yet');
  const aero = elements.some((e) => e.type === 'aero');
  let wind: WindSpec | undefined;
  if (aero) {
    const w = parts.wind;
    // Up only where it acts (zero gravity: STE-3736) and is not the default
    const up = gx === 0 && gy === 0 && gz === 0 ? unitAxis(w.up) : null;
    wind = { velocity: settledWind(w.velocity).map((v) => v + 0) as Vec3, gust: w.gust, pressure: w.pressure, ...(up && !(up[0] === 0 && up[1] === 1 && up[2] === 0) ? { up } : {}) };
  }

  if (gaps.length) throw new WorldDescribeError(gaps);

  const spec: SceneSpec3D = {
    version: 1, dimension: '3d', name: options.name ?? 'world', seed: options.seed ?? null, up: 'z', gravity,
    hulls, bodies, constraints: [...constraintsMade.map((c) => c.spec), ...worldJoints],
    ...(particles.length ? { particles } : {}),
    // The sets are stated when they differ from the runs, or when one carries self-collision (version 4)
    ...(particles.length && (!sameRuns || particleSets.some((s) => s.selfCollision || s.excludeWhileHeld || s.damping)) ? { particleSets } : {}),
    ...(elements.length ? { elements } : {}),
    ...(targetSpecs.length ? { targets: targetSpecs } : {}),
    ...(groupRuns.size ? { targetGroups: [...groupRuns.values()] } : {}),
    ...(drives.length ? { drives } : {}),
    ...(particles.length && parts.particleContactDistance > 0 ? { particleContactDistance: parts.particleContactDistance } : {}),
    ...(wind ? { wind } : {}),
  };
  spec.version = sceneSpecVersion(spec);
  validateSceneSpec(spec);
  // Everything above is what the World loader builds; a refusal here is a describe bug, not the World's
  const unsupported = worldUnsupported(spec);
  if (unsupported) throw new Error(`World.describe: internal: the description's ${unsupported.at} ${unsupported.why}`);
  return spec;
}
