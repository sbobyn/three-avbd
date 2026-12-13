// Portable head-local rest guides. Only instantiate the typed, world-space
// buffers when a character spawns. No renderer or device required.
import { Quaternion, Vector3 } from 'three';
import type { StrandPose } from '../lib/strands.ts';

export interface HairOptions {
  /** Samples per guide including the root and tip, 2–64. */
  verts?: number;
  /** kg/m per simulated guide. */
  linearDensity?: number;
  /** N */
  stretchShear?: number;
  /** N m² */
  bendTwist?: number;
}
export interface HairAsset extends Required<HairOptions> {
  format: 'three-avbd.hair/1';
  /** Metres, flat xyz in root-to-tip order, guide-major. */
  positions: number[];
}

const MAX_POINTS = 1 << 20;
function check(ok: boolean, why: string): asserts ok {
  if (!ok) throw new RangeError('Hair: invalid ' + why);
}
function material(o: Required<HairOptions>) {
  check(Number.isInteger(o.verts) && o.verts >= 2 && o.verts <= 64, 'verts');
  for (const x of [o.linearDensity, o.stretchShear, o.bendTwist])
    check(Number.isFinite(x) && x >= 1e-15 && x <= 1e6, 'material');
}
function coordinate(x: number) {
  check(Number.isFinite(x) && Math.abs(x) <= 1e6, 'coordinate');
  return x;
}
function distance(p: ArrayLike<number>, k: number) {
  const d = Math.hypot(p[k]-p[k-3], p[k+1]-p[k-2], p[k+2]-p[k-1]);
  check(d >= 1e-6, 'segment (duplicate or shorter than 1 µm)');
  return d;
}

/** Resample each open polyline at equal arc intervals. First point is the scalp anchor. */
export function cookHairGuides(curves: readonly ArrayLike<number>[], {
  verts = 16, linearDensity = 5e-5, stretchShear = 38, bendTwist = 3.5e-8,
}: HairOptions = {}): HairAsset {
  const asset: HairAsset = { format: 'three-avbd.hair/1', verts, linearDensity, stretchShear, bendTwist, positions: [] };
  material(asset);
  check(Array.isArray(curves) && curves.length > 0 && curves.length * verts <= MAX_POINTS, 'guide count');
  let remaining = MAX_POINTS;
  for (const curve of curves) {
    check(Array.isArray(curve) || curve instanceof Float32Array || curve instanceof Float64Array, 'curve');
    const n = curve.length / 3;
    check(Number.isInteger(n) && n >= 2 && n <= remaining, 'curve size');
    remaining -= n;
    for (let i = 0; i < curve.length; i++) coordinate(curve[i]);
    const arc = new Float64Array(n);
    for (let i = 1; i < n; i++) arc[i] = arc[i-1] + distance(curve, i*3);
    let end = 1;
    for (let i = 0; i < verts; i++) {
      const s = arc[n-1] * (i / (verts-1));
      while (end < n-1 && arc[end] < s) end++;
      const t = (s - arc[end-1]) / (arc[end] - arc[end-1]);
      for (let j = 0; j < 3; j++) {
        const k = end*3+j;
        asset.positions.push(Math.fround((1-t)*curve[k-3] + t*curve[k]));
      }
    }
  }
  hairStrands(asset); // Reject collapsed f32 segments and unrepresentable masses offline.
  return asset;
}

/** Validate a parsed sidecar and create independent World.addStrands inputs. */
export function hairStrands(input: unknown, frame: StrandPose = { position: [0,0,0], rotation: [0,0,0,1] }) {
  const asset = input as HairAsset;
  check(asset?.format === 'three-avbd.hair/1', 'format');
  material(asset);
  const { positions: p, verts, stretchShear, bendTwist } = asset;
  check(Array.isArray(p) && p.length > 0 && p.length <= MAX_POINTS*3 && p.length % (verts*3) === 0, 'positions');
  check(frame?.position?.length === 3 && frame.rotation?.length === 4, 'pose');
  const origin = new Vector3().fromArray(frame.position);
  for (const x of frame.position) coordinate(x);
  const q = new Quaternion().fromArray(frame.rotation);
  check(frame.rotation.every(Number.isFinite) && q.length() > 0 && Number.isFinite(q.length()), 'rotation');
  q.normalize();
  const pose: StrandPose = { position: origin.toArray(), rotation: q.toArray() };
  const positions = new Float32Array(p.length), masses = new Float32Array(p.length/3);
  const point = new Vector3();
  for (let i = 0; i < masses.length; i++) {
    const k = i*3;
    point.set(coordinate(p[k]), coordinate(p[k+1]), coordinate(p[k+2])).applyQuaternion(q).add(origin);
    positions[k] = coordinate(point.x);
    positions[k+1] = coordinate(point.y);
    positions[k+2] = coordinate(point.z);
    if (i % verts) {
      // Assign each segment's mass to its free end. Pose never changes material mass.
      masses[i] = distance(p, k) * asset.linearDensity;
      check(masses[i] >= 1e-15 && masses[i] <= 1e6, 'mass');
      distance(positions, k);
    }
  }
  return { positions, masses, verts, pose, stretchShear, bendTwist };
}
