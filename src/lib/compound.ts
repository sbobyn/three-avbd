// Compound bodies, CPU side (docs/WORLD_COLLIDERS_DESIGN.md §3 and §10 WC-9, STE-3341): validation of a
// compound's parts, mass, centre of mass, inertia tensor and principal frame composed from them, and the
// packed child records the geometry buffer will hold. Pure functions over plain data: no World, no GPU, no
// geometry-buffer host code. World.addCompound validates with these and refuses until the narrowphase
// (WC-10) exists.
//
// Frames. Parts are given in the compound's own frame (the one a caller places with position and
// rotation, as addHull places a points' frame). The body that results sits at the centre of mass and
// is turned to the tensor's principal axes, as a hull body is; every child is re-expressed in that
// principal frame, which is what the packed records hold. The solver applies principal moments about
// the WORLD axes (docs/API.md "Capsules"), so a compound's body rotation must be the principal frame
// for its moments to mean what they say; see composeCompound's `rotation` and `placeCompound`.

import { capsuleMassProperties } from '../avbd3d/ref/capsule.ts';
import { convexHull, cylinderBounds, MAX_HULL_VERTICES, type HullShape } from '../avbd3d/hull.ts';
import { HULL_MAX_EDGES, HULL_MAX_FACES } from '../avbd3d/gpu/compound-keys.ts';
import { SHAPE_BOX, SHAPE_CAPSULE, SHAPE_HULL, SHAPE_SPHERE } from '../avbd3d/gpu/layout.ts';
import { principalInertia } from './inertia.ts';
import type { Quat, Vec3 } from './world.ts';

/** Most children a compound holds (design §3: 16; a child index is 4 bits of a contact key). */
export const MAX_COMPOUND_CHILDREN = 16;
/** First word of a compound record in the geometry buffer (design §4.2: MESH 1, HEIGHTFIELD 2, COMPOUND 3). */
export const COMPOUND_KIND = 3;
/** Header size in vec4s: kind, child count, flags, reserved. */
export const COMPOUND_HEADER_VEC4S = 1;
/** A child's size in vec4s: position + shape code; rotation; size + friction (48 B, design §3). */
export const COMPOUND_CHILD_VEC4S = 3;
/** A hull child's header offset must keep SHAPE_HULL + offset exact in an f32, and below the geometry codes' reach (design §4.2). */
export const COMPOUND_HULL_OFFSET_LIMIT = 2 ** 24 - 16 - SHAPE_HULL;

const f32 = Math.fround;
const f32Finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(f32(v));
const f32Positive = (v: unknown): v is number => f32Finite(v) && f32(v) > 0;

interface PartBase {
  /** Where the part's own frame sits in the compound's frame (m). Default the origin. */
  position?: Vec3;
  /** The turn of the part's frame (x, y, z, w). Default none. */
  rotation?: Quat;
  /** kg/m³ for this part; default the compound's density (default 1). Overlaps count twice (see composeCompound). */
  density?: number;
  /** Friction of this part; default the compound's. Packed per child (design §3, decision 8). */
  friction?: number;
}
/** Full widths along the box's own axes (m), as addBox. */
export interface BoxPart extends PartBase { shape: 'box'; size: Vec3 }
export interface SpherePart extends PartBase { shape: 'sphere'; radius: number }
/** The points within `radius` of a segment along the part's local y axis, from -halfLength to +halfLength, as addCapsule. */
export interface CapsulePart extends PartBase { shape: 'capsule'; radius: number; halfLength: number }
/** A convex hull of `points` (x, y, z each) or a prebuilt `hull` (convexHull); `position` and `rotation` place the points' own frame, as addHull. */
export interface HullPart extends PartBase { shape: 'hull'; points?: ArrayLike<number>; hull?: HullShape }
export type CompoundPart = BoxPart | SpherePart | CapsulePart | HullPart;

export type ChildShape = 'box' | 'sphere' | 'capsule' | 'hull';

/** A part after checking: plain numbers, its shape's size and mass, and the pose of its principal frame in the compound's frame. */
interface CheckedPart {
  shape: ChildShape;
  /** Full widths of the child as a body of its shape records them (box; sphere diameter; capsule box; hull principal-frame box). */
  size: Vec3;
  /** Pose of the child's centre of mass and principal axes in the compound's input frame. */
  position: Vec3;
  rotation: Quat;
  mass: number;
  volume: number;
  /** Principal moments about the child's own centre of mass (already times density). */
  moments: Vec3;
  friction: number;
  hull: HullShape | null;
  /** Points of the child in its own principal frame, and a radius to inflate each by: rolling cylinders use their exact bound instead. */
  points: Vec3[];
  inflate: number;
}

/** What `composeCompound` returns for a part, in the compound's principal frame. */
export interface ComposedChild {
  /** Index in the `parts` given: the `subshape` of events and queries. */
  index: number;
  shape: ChildShape;
  /** Centre of the child (its own centre of mass) and its turn, in the principal frame. */
  position: Vec3;
  rotation: Quat;
  /** Full widths as a body of this shape records them; capsule radius is size[0] / 2, halfLength size[1] / 2 - radius. */
  size: Vec3;
  friction: number;
  mass: number;
  /** The hull a hull child points at (its record is in the hull part of the geometry buffer), else null. */
  hull: HullShape | null;
}

export interface ComposedCompound {
  /** Total mass: the sum of the parts' masses, so overlapping parts count twice (documented rule). */
  mass: number;
  volume: number;
  /** Centre of mass in the compound's input frame. */
  centerOfMass: Vec3;
  /** Inertia tensor about the centre of mass in the input frame, row-major (9 numbers). */
  inertia: number[];
  /** Principal moments about the principal axes, and the turn taking principal-frame coordinates to input-frame ones (right-handed, w ≥ 0). */
  moments: Vec3;
  rotation: Quat;
  /** The body record's size: the smallest box centred on the centre of mass, along the principal axes, holding every child (full widths). */
  size: Vec3;
  /** Bounding radius about the centre of mass: the farthest point of any child. */
  radius: number;
  children: ComposedChild[];
}

// --- Small vector and quaternion helpers (f64) ------------------------------------------------------

const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qconj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
function qnorm(q: Quat): Quat {
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}
function qrot(q: Quat, v: ArrayLike<number>): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
/** Row-major 3×3 of a unit quaternion. */
function qmatrix(q: Quat): number[] {
  const [x, y, z, w] = q;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}
/** Quaternion (x, y, z, w ≥ 0) of a row-major rotation matrix. */
function matrixQuat(m: number[]): Quat {
  const tr = m[0] + m[4] + m[8];
  let q: Quat;
  if (tr > 0) {
    const s = 2 * Math.sqrt(tr + 1);
    q = [(m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s, 0.25 * s];
  } else if (m[0] > m[4] && m[0] > m[8]) {
    const s = 2 * Math.sqrt(1 + m[0] - m[4] - m[8]);
    q = [0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s, (m[7] - m[5]) / s];
  } else if (m[4] > m[8]) {
    const s = 2 * Math.sqrt(1 + m[4] - m[0] - m[8]);
    q = [(m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s, (m[2] - m[6]) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m[8] - m[0] - m[4]);
    q = [(m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s, (m[3] - m[1]) / s];
  }
  q = qnorm(q);
  return q[3] < 0 ? [-q[0], -q[1], -q[2], -q[3]] : q;
}

// --- Validation -------------------------------------------------------------------------------------

function vec(value: unknown, n: number, what: string, positive: boolean): number[] {
  const ok = value != null && typeof (value as ArrayLike<number>).length === 'number' && (value as ArrayLike<number>).length === n;
  if (!ok) throw new TypeError(`${what} must have ${n} numbers`);
  const out = Array.from(value as ArrayLike<number>);
  if (!out.every(positive ? f32Positive : f32Finite)) throw new RangeError(`${what} must be ${positive ? 'finite and positive' : 'finite'} (as f32)`);
  return out;
}

/** The turn to a unit quaternion; throws unless four finite numbers, not all zero. */
function unitQuat(value: unknown, what: string): Quat {
  const q = vec(value, 4, what, false);
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(l > 0) || !Number.isFinite(l)) throw new RangeError(`${what} must not be all zero`);
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

function checkHull(part: HullPart, at: string): HullShape {
  const hull = part.hull ?? (part.points ? convexHull(part.points) : null);
  if (!hull) throw new Error(`${at}: no hull (pass \`hull\`, or \`points\` that are not flat or all in one place)`);
  const vertices = hull.vertices.length / 3;
  // A convex hull of MAX_HULL_VERTICES vertices has at most HULL_MAX_FACES faces and HULL_MAX_EDGES edges, which a part's
  // contact keys hold exactly (../avbd3d/gpu/compound-keys.ts repackHullFeature)
  if (!Number.isInteger(vertices) || vertices > MAX_HULL_VERTICES || hull.faces.length > HULL_MAX_FACES || hull.edges.length > HULL_MAX_EDGES) {
    throw new RangeError(`${at}: hull has ${vertices} vertices, ${hull.faces.length} faces, ${hull.edges.length} edges (at most ${MAX_HULL_VERTICES} vertices, ${HULL_MAX_FACES} faces and ${HULL_MAX_EDGES} edges)`);
  }
  if (!(f32Positive(hull.volume) && hull.moments.every(f32Positive) && hull.size.every(f32Positive) && f32Positive(hull.radius))) throw new RangeError(`${at}: hull volume, moments, size and radius must be finite and positive`);
  if (!Array.from(hull.vertices).every(Number.isFinite) || !hull.center.every(Number.isFinite) || !hull.rotation.every(Number.isFinite)) throw new RangeError(`${at}: hull vertices, center and rotation must be finite`);
  return hull;
}

/**
 * Check every part (at most 16, each naming itself and the field in a failure: `parts[3].size`),
 * with the compound's default density and friction. A part's mass is its density times its volume;
 * densities must be positive (a fixed compound too: its centre of mass needs weights).
 */
function checkParts(parts: unknown, what: string, density: number, friction: number): CheckedPart[] {
  if (!Array.isArray(parts) || parts.length === 0) throw new RangeError(`${what}: parts must be an array of 1 to ${MAX_COMPOUND_CHILDREN} parts`);
  if (parts.length > MAX_COMPOUND_CHILDREN) throw new RangeError(`${what}: ${parts.length} parts; at most ${MAX_COMPOUND_CHILDREN} (split the compound, or merge boxes)`);
  return parts.map((raw: CompoundPart & { shape?: unknown }, i): CheckedPart => {
    const at = `${what}: parts[${i}]`;
    if (raw == null || typeof raw !== 'object') throw new TypeError(`${at} must be an object`);
    const shape = raw.shape as string;
    if (shape === 'compound') throw new Error(`${at}.shape: nested compounds are not supported (list the inner parts directly)`);
    if (shape !== 'box' && shape !== 'sphere' && shape !== 'capsule' && shape !== 'hull') throw new TypeError(`${at}.shape must be 'box', 'sphere', 'capsule' or 'hull', not ${String(shape)}`);
    const p = raw.position === undefined ? [0, 0, 0] : vec(raw.position, 3, `${at}.position`, false);
    const q = raw.rotation === undefined ? [0, 0, 0, 1] as Quat : unitQuat(raw.rotation, `${at}.rotation`);
    const d = raw.density ?? density;
    if (!f32Positive(d)) throw new RangeError(`${at}.density must be finite and positive (as f32), not ${String(d)}`);
    const mu = raw.friction ?? friction;
    if (!f32Finite(mu) || mu < 0) throw new RangeError(`${at}.friction must be finite and at least 0 (as f32), not ${String(mu)}`);
    const base = { shape: shape as ChildShape, friction: mu, hull: null as HullShape | null };
    if (shape === 'box') {
      const size = vec((raw as BoxPart).size, 3, `${at}.size`, true) as Vec3;
      const volume = size[0] * size[1] * size[2];
      const mass = d * volume;
      const k = mass / 12;
      const h = [size[0] / 2, size[1] / 2, size[2] / 2];
      const points: Vec3[] = [];
      for (const x of [-h[0], h[0]]) for (const y of [-h[1], h[1]]) for (const z of [-h[2], h[2]]) points.push([x, y, z]);
      return { ...base, size, position: p as Vec3, rotation: q, mass, volume, moments: [k * (size[1] ** 2 + size[2] ** 2), k * (size[0] ** 2 + size[2] ** 2), k * (size[0] ** 2 + size[1] ** 2)], points, inflate: 0 };
    }
    if (shape === 'sphere') {
      const r = (raw as SpherePart).radius;
      if (!f32Positive(r) || !f32Positive(2 * r)) throw new RangeError(`${at}.radius must be finite and positive (as f32), not ${String(r)}`);
      const volume = (4 / 3) * Math.PI * r ** 3;
      const mass = d * volume;
      const I = 0.4 * mass * r * r;
      return { ...base, size: [2 * r, 2 * r, 2 * r], position: p as Vec3, rotation: q, mass, volume, moments: [I, I, I], points: [[0, 0, 0]], inflate: r };
    }
    if (shape === 'capsule') {
      const { radius: r, halfLength: h } = raw as CapsulePart;
      if (!f32Positive(r) || !f32Positive(2 * r)) throw new RangeError(`${at}.radius must be finite and positive (as f32), not ${String(r)}`);
      if (!f32Finite(h) || h < 0 || !f32Finite(2 * h + 2 * r)) throw new RangeError(`${at}.halfLength must be finite and at least 0 (as f32), not ${String(h)}`);
      const { mass, moments } = capsuleMassProperties(r, h, d);
      const volume = mass / d;
      return { ...base, size: [2 * r, 2 * (h + r), 2 * r], position: p as Vec3, rotation: q, mass, volume, moments, points: [[0, -h, 0], [0, h, 0]], inflate: r };
    }
    const hull = checkHull(raw as HullPart, at);
    // The points' frame placed as asked; the child sits at the hull's centre of mass on its principal axes (as addHull)
    const c = qrot(q, hull.center);
    const points: Vec3[] = [];
    if (!hull.rollingCylinder) {
      for (let k = 0; k < hull.vertices.length; k += 3) points.push([hull.vertices[k], hull.vertices[k + 1], hull.vertices[k + 2]]);
    }
    return {
      ...base, hull, size: [hull.size[0], hull.size[1], hull.size[2]],
      position: [p[0] + c[0], p[1] + c[1], p[2] + c[2]], rotation: qnorm(qmul(q, hull.rotation as Quat)),
      mass: hull.volume * d, volume: hull.volume, moments: [hull.moments[0] * d, hull.moments[1] * d, hull.moments[2] * d], points, inflate: 0,
    };
  });
}

// --- Principal frame --------------------------------------------------------------------------------

/**
 * Diagonalise a row-major symmetric inertia tensor into moments and a principal frame that is the same
 * for the same input on every run and does not wander on repeated moments:
 * - products of inertia below 1e-12 of the largest diagonal entry are zeroed first (round-off in a
 *   symmetric compound's sum must not turn a repeated eigenvalue into a 45° rotation; the tensor is
 *   changed by less than that, relative);
 * - the rotation comes from the Jacobi rotations of `principalInertia`, so an already diagonal tensor
 *   gives the identity and axes keep the order of the tensor's own;
 * - each axis is signed so that its largest component is positive (ties: its own axis first), then
 *   the third axis is the cross product of the first two (right-handed), and w ≥ 0.
 * `rotation` takes principal-frame coordinates to the tensor's frame.
 */
export function principalFrame(tensor: ArrayLike<number>): { moments: Vec3; rotation: Quat } {
  if (tensor.length !== 9) throw new Error('Inertia tensor must contain nine finite values');
  const a = Array.from(tensor);
  let diag = 0;
  for (let i = 0; i < 3; i++) diag = Math.max(diag, Math.abs(a[4 * i]));
  for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) {
    if (Math.abs(a[3 * i + j]) <= 1e-12 * diag && Math.abs(a[3 * j + i]) <= 1e-12 * diag) a[3 * i + j] = a[3 * j + i] = 0;
  }
  const { moments, rotation } = principalInertia(a);
  const m = qmatrix(rotation); // columns are the axes
  const axis = (k: number): Vec3 => {
    let v: Vec3 = [m[k], m[3 + k], m[6 + k]];
    let dominant = k;
    for (const i of [0, 1, 2]) if (Math.abs(v[i]) > Math.abs(v[dominant]) * (1 + 1e-9)) dominant = i;
    if (v[dominant] < 0) v = [-v[0], -v[1], -v[2]];
    return v;
  };
  const x = axis(0);
  const y = axis(1);
  const z: Vec3 = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  return { moments, rotation: matrixQuat([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]) };
}

// --- Composition ------------------------------------------------------------------------------------

/**
 * Mass, centre of mass, inertia tensor, principal frame and bounds of a compound of `parts`, with
 * their children re-expressed in the principal frame. Rules:
 * - each part's mass is density × volume of its shape and its moments come from the existing
 *   per-shape code (box, sphere, `capsuleMassProperties`, the hull's own volume and moments);
 * - **overlapping parts count twice**: masses and tensors simply add, as the design records it for
 *   an engine that never merges children. A compound whose parts overlap is heavier than the union
 *   of its shapes by the overlap's mass; author parts that do not overlap where that matters;
 * - everything is composed in f64; the packed records and the body's f32 are the only roundings.
 * `defaults` are the compound's density (default 1) and friction (default 0.5), used by parts that
 * do not give their own. Throws, naming the part and field, before anything else happens.
 */
export function composeCompound(parts: readonly CompoundPart[], defaults: { density?: number; friction?: number } = {}, what = 'addCompound'): ComposedCompound {
  const density = defaults.density ?? 1;
  const friction = defaults.friction ?? 0.5;
  if (!f32Positive(density)) throw new RangeError(`${what}: density must be finite and positive (as f32), not ${String(density)}; a compound's mass properties need positive densities (fixed ones too)`);
  if (!f32Finite(friction) || friction < 0) throw new RangeError(`${what}: friction must be finite and at least 0 (as f32), not ${String(friction)}`);
  const checked = checkParts(parts, what, density, friction);

  let mass = 0;
  let volume = 0;
  const com: Vec3 = [0, 0, 0];
  for (const c of checked) {
    mass += c.mass;
    volume += c.volume;
    for (let k = 0; k < 3; k++) com[k] += c.mass * c.position[k];
  }
  if (!(mass > 0) || !Number.isFinite(mass)) throw new RangeError(`${what}: the parts' total mass ${mass} is not finite and positive`);
  for (let k = 0; k < 3; k++) com[k] /= mass;

  // Tensor about the centre of mass: each child's own, turned into the compound's frame, plus m (|d|² I − d dᵀ)
  const tensor = new Array<number>(9).fill(0);
  for (const c of checked) {
    const R = qmatrix(c.rotation);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += R[3 * i + k] * c.moments[k] * R[3 * j + k];
      tensor[3 * i + j] += s;
    }
    const d = [c.position[0] - com[0], c.position[1] - com[1], c.position[2] - com[2]];
    const d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) tensor[3 * i + j] += c.mass * ((i === j ? d2 : 0) - d[i] * d[j]);
  }
  for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) tensor[3 * i + j] = tensor[3 * j + i] = (tensor[3 * i + j] + tensor[3 * j + i]) / 2;
  let frame: { moments: Vec3; rotation: Quat };
  try {
    frame = principalFrame(tensor);
  } catch (error) {
    throw new RangeError(`${what}: the composed inertia tensor has no usable principal moments: ${(error as Error).message}`, { cause: error });
  }

  const inverse = qconj(frame.rotation);
  const half: Vec3 = [0, 0, 0];
  let radius = 0;
  const children: ComposedChild[] = checked.map((c, index) => {
    const position = qrot(inverse, [c.position[0] - com[0], c.position[1] - com[1], c.position[2] - com[2]]);
    const rotation = qnorm(qmul(inverse, c.rotation));
    // Bounds: the child's points turned into the principal frame, inflated by its radius
    const R = qmatrix(rotation);
    if (c.hull?.rollingCylinder) {
      const bound = cylinderBounds(c.size, [R[1], R[4], R[7]], position);
      for (let i = 0; i < 3; i++) half[i] = Math.max(half[i], Math.abs(position[i]) + bound.half[i]);
      radius = Math.max(radius, bound.radius);
    }
    for (const pt of c.points) {
      const w = [0, 1, 2].map((i) => position[i] + R[3 * i] * pt[0] + R[3 * i + 1] * pt[1] + R[3 * i + 2] * pt[2]);
      for (let i = 0; i < 3; i++) half[i] = Math.max(half[i], Math.abs(w[i]) + c.inflate);
      radius = Math.max(radius, Math.hypot(w[0], w[1], w[2]) + c.inflate);
    }
    return { index, shape: c.shape, position, rotation, size: c.size, friction: c.friction, mass: c.mass, hull: c.hull };
  });
  return {
    mass,
    volume,
    centerOfMass: com,
    inertia: tensor,
    moments: frame.moments,
    rotation: frame.rotation,
    size: [2 * half[0], 2 * half[1], 2 * half[2]],
    radius,
    children,
  };
}

/**
 * The world pose of the compound's body when its input frame is placed at `position` with `rotation`
 * (as `addHull` places a hull's points): at the centre of mass, turned to the principal axes. This is
 * the pose the solver must be given, because it applies moments about the world axes: a compound's body
 * rotation IS its principal frame, and its children (packed relative to that frame) turn with it.
 */
export function placeCompound(compound: Pick<ComposedCompound, 'centerOfMass' | 'rotation'>, position: ArrayLike<number> = [0, 0, 0], rotation: ArrayLike<number> = [0, 0, 0, 1]): { position: Vec3; rotation: Quat } {
  const q = qnorm([rotation[0], rotation[1], rotation[2], rotation[3]]);
  const c = qrot(q, compound.centerOfMass);
  return { position: [position[0] + c[0], position[1] + c[1], position[2] + c[2]], rotation: qnorm(qmul(q, compound.rotation)) };
}

/**
 * The turn of a compound's parts frame for a body turned by `rotation` (placeCompound's inverse: the body's turn
 * less the principal frame's), and the offset placeCompound adds to that frame's position for it (the centre of
 * mass turned, computed as placeCompound computes it). For `world.describe()` (STE-3733).
 */
export function compoundFrame(compound: Pick<ComposedCompound, 'centerOfMass' | 'rotation'>, rotation: ArrayLike<number>): { rotation: Quat; offset: Vec3 } {
  const q = qnorm(qmul([rotation[0], rotation[1], rotation[2], rotation[3]], qconj(compound.rotation)));
  return { rotation: q, offset: qrot(qnorm(q), compound.centerOfMass) };
}

/** A part as a compound was given it, with its density and friction resolved: what `world.describe()` writes (STE-3733). */
export interface GivenPart {
  shape: ChildShape;
  position: Vec3;
  rotation: Quat;
  /** A box's full widths. */
  size?: Vec3;
  /** A sphere's or capsule's radius, and a capsule's half length. */
  radius?: number;
  halfLength?: number;
  /** A hull part's hull (the one built from its points, when it was given points). */
  hull?: HullShape;
  density: number;
  friction: number;
}

/** What a compound body keeps of how it was added, for `world.describe()` (STE-3733). */
export interface CompoundGiven {
  parts: readonly GivenPart[];
  /** The parts frame's pose as given (undefined: the default). */
  position: Vec3 | undefined;
  rotation: Quat | undefined;
  /** The composition's centre of mass and principal turn (placeCompound's). */
  centerOfMass: Vec3;
  principal: Quat;
  /** The body's pose as it was added (set after it is): while the body is there, describe writes the pose as given. */
  at: { position: Vec3; rotation: Quat } | null;
}

/** The parts and pose a compound was given, resolved and copied (`composed` from these parts, for the hulls built from points). */
export function compoundGiven(parts: readonly CompoundPart[], composed: ComposedCompound, defaults: { density?: number; friction?: number }, position: ArrayLike<number> | undefined, rotation: ArrayLike<number> | undefined): CompoundGiven {
  const copy = <T extends number[]>(v: ArrayLike<number>): T => Array.from(v) as T;
  return {
    parts: parts.map((p, i): GivenPart => ({
      shape: p.shape,
      position: p.position ? copy<Vec3>(p.position) : [0, 0, 0],
      rotation: p.rotation ? copy<Quat>(p.rotation) : [0, 0, 0, 1],
      ...(p.shape === 'box' ? { size: copy<Vec3>(p.size) } : {}),
      ...(p.shape === 'sphere' || p.shape === 'capsule' ? { radius: p.radius } : {}),
      ...(p.shape === 'capsule' ? { halfLength: p.halfLength } : {}),
      ...(p.shape === 'hull' ? { hull: composed.children[i].hull! } : {}),
      density: p.density ?? defaults.density ?? 1,
      friction: p.friction ?? defaults.friction ?? 0.5,
    })),
    position: position ? copy<Vec3>(position) : undefined,
    rotation: rotation ? copy<Quat>(rotation) : undefined,
    centerOfMass: copy<Vec3>(composed.centerOfMass),
    principal: copy<Quat>(composed.rotation),
    at: null,
  };
}

// --- Packed child records ---------------------------------------------------------------------------

/** What `unpackCompoundRecord` reads of a child: everything is as f32 stored. */
export interface PackedChild {
  shape: ChildShape;
  position: Vec3;
  rotation: Quat;
  size: Vec3;
  friction: number;
  /** A hull child's header offset (vec4s) in the geometry buffer; null for other shapes. */
  hullOffset: number | null;
}

export interface UnpackedCompound {
  kind: number;
  flags: number;
  children: PackedChild[];
}

/**
 * The compound record for the geometry buffer: one header vec4 (kind COMPOUND, child count, flags 0,
 * reserved 0) then 3 vec4 a child (48 B): position xyz + shape code (SHAPE_BOX, SHAPE_SPHERE,
 * SHAPE_CAPSULE or SHAPE_HULL + offset, as angVel.w of a body); rotation xyzw; size xyz (full widths as
 * the body record's) + friction. Floats are stored as f32 bits. `hullOffset` gives the header offset (in
 * vec4s) of a hull child's own record, which the geometry buffer's allocator decides; pass it when any
 * child is a hull.
 */
export function packCompoundRecord(compound: Pick<ComposedCompound, 'children'>, hullOffset?: (child: ComposedChild) => number): Uint32Array {
  const children = compound.children;
  if (children.length < 1 || children.length > MAX_COMPOUND_CHILDREN) throw new RangeError(`compound record: ${children.length} children; 1 to ${MAX_COMPOUND_CHILDREN} fit`);
  const words = new Uint32Array(4 * (COMPOUND_HEADER_VEC4S + COMPOUND_CHILD_VEC4S * children.length));
  const view = new Float32Array(words.buffer);
  words[0] = COMPOUND_KIND;
  words[1] = children.length;
  children.forEach((child, i) => {
    const at = `compound record: parts[${child.index}]`;
    let code: number;
    if (child.shape === 'box') code = SHAPE_BOX;
    else if (child.shape === 'sphere') code = SHAPE_SPHERE;
    else if (child.shape === 'capsule') code = SHAPE_CAPSULE;
    else {
      if (!hullOffset) throw new Error(`${at}.shape: a hull child needs its geometry-buffer offset (pass hullOffset)`);
      const offset = hullOffset(child);
      if (!Number.isInteger(offset) || offset < 0 || offset >= COMPOUND_HULL_OFFSET_LIMIT) throw new RangeError(`${at}.shape: hull offset ${offset} must be an integer in [0, ${COMPOUND_HULL_OFFSET_LIMIT}) to stay exact in an f32 shape code`);
      code = SHAPE_HULL + offset;
    }
    const numbers = [...child.position, code, ...child.rotation, ...child.size, child.friction];
    if (!numbers.every((v) => Number.isFinite(f32(v)))) throw new RangeError(`${at}: position, rotation, size and friction must be finite as f32`);
    if (!child.size.every((v) => f32(v) > 0)) throw new RangeError(`${at}.size must be positive as f32`);
    if (!(child.friction >= 0)) throw new RangeError(`${at}.friction must be at least 0`);
    view.set(numbers, 4 * (COMPOUND_HEADER_VEC4S + COMPOUND_CHILD_VEC4S * i));
  });
  return words;
}

/** Read a record `packCompoundRecord` wrote, at `vec4Offset` vec4s into `words`; throws naming the child and field on a malformed one. */
export function unpackCompoundRecord(words: ArrayLike<number>, vec4Offset = 0): UnpackedCompound {
  const base = 4 * vec4Offset;
  if (!Number.isInteger(vec4Offset) || vec4Offset < 0 || base + 4 > words.length) throw new RangeError(`compound record: offset ${vec4Offset} is outside the buffer`);
  const kind = words[base];
  if (kind !== COMPOUND_KIND) throw new Error(`compound record: kind ${kind} is not a compound (${COMPOUND_KIND})`);
  const count = words[base + 1];
  if (!Number.isInteger(count) || count < 1 || count > MAX_COMPOUND_CHILDREN) throw new RangeError(`compound record: child count ${count} must be 1 to ${MAX_COMPOUND_CHILDREN}`);
  const end = base + 4 * (COMPOUND_HEADER_VEC4S + COMPOUND_CHILD_VEC4S * count);
  if (end > words.length) throw new RangeError(`compound record: ${count} children need ${end - base} words, ${words.length - base} remain`);
  const bits = new Uint32Array(end - base);
  for (let i = 0; i < bits.length; i++) bits[i] = words[base + i];
  const f = new Float32Array(bits.buffer);
  const children: PackedChild[] = [];
  for (let i = 0; i < count; i++) {
    const o = 4 * (COMPOUND_HEADER_VEC4S + COMPOUND_CHILD_VEC4S * i);
    const at = `compound record: child ${i}`;
    const code = f[o + 3];
    let shape: ChildShape;
    let hullOffset: number | null = null;
    if (code === SHAPE_BOX) shape = 'box';
    else if (code === SHAPE_SPHERE) shape = 'sphere';
    else if (code === SHAPE_CAPSULE) shape = 'capsule';
    else if (Number.isInteger(code) && code >= SHAPE_HULL && code < SHAPE_HULL + COMPOUND_HULL_OFFSET_LIMIT) { shape = 'hull'; hullOffset = code - SHAPE_HULL; }
    else throw new Error(`${at}.shape: code ${code} is not a box, sphere, capsule or hull`);
    const position: Vec3 = [f[o], f[o + 1], f[o + 2]];
    const rotation: Quat = [f[o + 4], f[o + 5], f[o + 6], f[o + 7]];
    const size: Vec3 = [f[o + 8], f[o + 9], f[o + 10]];
    const friction = f[o + 11];
    if (![...position, ...rotation, ...size, friction].every(Number.isFinite)) throw new RangeError(`${at}: position, rotation, size and friction must be finite`);
    if (!size.every((v) => v > 0)) throw new RangeError(`${at}.size must be positive`);
    if (!(friction >= 0)) throw new RangeError(`${at}.friction must be at least 0`);
    children.push({ shape, position, rotation, size, friction, hullOffset });
  }
  return { kind, flags: words[base + 2], children };
}
