// Example-only position IK. The target is in the URDF root frame, in metres.
import { Matrix3, Vector3 } from 'three';
import type { readUrdfChain } from './urdf-chain.ts';

type Chain = Pick<ReturnType<typeof readUrdfChain>, 'joints' | 'inputs' | 'forward'>;
type Revolute = Extract<Chain['joints'][number], { type: 'revolute' }>;

type Drive = { name: string; lower: number; upper: number };
type Motion = { drive: Drive; slope: number; sign: number; angle: (q: number) => number };

export interface UrdfIkOptions {
  /** Complete feasible independent joint state. Defaults to the feasible angles nearest zero. */
  initial?: ReadonlyMap<string, number>;
  /** Maximum root-frame position error in metres. Defaults to 0.00001. */
  tolerance?: number;
}

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error('URDF IK: ' + message);
}

const clamp = (drive: Drive, q: number) => Math.max(drive.lower, Math.min(drive.upper, q));

// Mimic chains are monotone in their independent source. Find the first
// feasible endpoint with the same floating-point operations used by forward().
function feasibleEndpoint(outside: number, inside: number, accepts: (q: number) => boolean) {
  for (;;) {
    const middle = outside / 2 + inside / 2;
    if (middle === outside || middle === inside) return inside;
    if (accepts(middle)) inside = middle;
    else outside = middle;
  }
}

function jointMotions(joints: Chain['joints']) {
  const motions = new Map<string, Motion>();
  for (const joint of joints) {
    if (joint.type !== 'revolute') continue;
    const mimic = joint.mimic;
    if (!mimic) {
      const { name, lower, upper } = joint;
      motions.set(name, { drive: { name, lower, upper }, slope: 1, sign: 1, angle: q => q });
      continue;
    }
    const source = motions.get(mimic.joint);
    check(source, 'missing upstream mimic source for ' + joint.name);
    const { drive } = source;
    const sign = source.sign * Math.sign(mimic.multiplier);
    const slope = sign === 0 ? 0 : source.slope * mimic.multiplier;
    const angle = (q: number) => source.angle(q) * mimic.multiplier + mimic.offset;
    const aboveLower = (q: number) => angle(q) >= joint.lower;
    const belowUpper = (q: number) => angle(q) <= joint.upper;
    const acceptsLower = sign < 0 ? belowUpper : aboveLower;
    const acceptsUpper = sign < 0 ? aboveLower : belowUpper;
    check(acceptsLower(drive.upper) && acceptsUpper(drive.lower), 'infeasible limits for ' + joint.name);
    if (!acceptsLower(drive.lower)) drive.lower = feasibleEndpoint(drive.lower, drive.upper, acceptsLower);
    check(acceptsUpper(drive.lower), 'infeasible limits for ' + joint.name);
    if (!acceptsUpper(drive.upper)) drive.upper = feasibleEndpoint(drive.upper, drive.lower, acceptsUpper);
    motions.set(joint.name, { drive, slope, sign, angle });
  }
  return motions;
}

// Damped least squares in task space. Removing columns whose solution would
// move out of a saturated limit lets the other joints continue toward the goal.
function jointStep(columns: Vector3[], drives: Drive[], positions: ReadonlyMap<string, number>, error: Vector3) {
  const free = columns.map(column => column.lengthSq() > 0);
  const scale = Math.max(...columns.map(column => column.lengthSq()));
  if (!(scale > 0)) return [];
  const damping = scale * 1e-6;
  for (;;) {
    let xx = damping, yy = damping, zz = damping, xy = 0, xz = 0, yz = 0;
    columns.forEach(({ x, y, z }, i) => {
      if (!free[i]) return;
      xx += x*x; yy += y*y; zz += z*z;
      xy += x*y; xz += x*z; yz += y*z;
    });
    const correction = error.clone().applyMatrix3(new Matrix3().set(xx,xy,xz, xy,yy,yz, xz,yz,zz).invert());
    const step = columns.map((column, i) => free[i] ? column.dot(correction) : 0);
    let blocked = false;
    drives.forEach(({ name, lower, upper }, i) => {
      const q = positions.get(name)!;
      if (free[i] && ((q <= lower && step[i] < 0) || (q >= upper && step[i] > 0))) {
        free[i] = false;
        blocked = true;
      }
    });
    if (!blocked) return step;
  }
}

/**
 * Solve for a tip-local point. By default the seed closest to zero is tried
 * first, followed by deterministic restarts for singular seeds/local minima.
 * An unreachable result carries the closest candidate found by this bounded
 * search and its measured position error. It is not a global reachability proof.
 */
export function solveUrdfIk(chain: Chain, tip: string, toolOffset: Vector3, target: Vector3,
  { initial, tolerance = 1e-5 }: UrdfIkOptions = {}) {
  check([...toolOffset.toArray(), ...target.toArray()].every(Number.isFinite), 'expected finite points');
  check(Number.isFinite(tolerance) && tolerance > 0, 'expected positive finite tolerance');

  const motions = jointMotions(chain.joints);
  const seed = new Map(initial ?? chain.inputs.map(name => [name, clamp(motions.get(name)!.drive, 0)]));
  function evaluate(positions: Map<string, number>) {
    const frames = chain.forward(positions);
    const frame = frames.get(tip);
    check(frame, 'unknown tip ' + tip);
    const position = toolOffset.clone().applyMatrix4(frame);
    const error = target.clone().sub(position);
    check(error.toArray().every(Number.isFinite), 'position overflow');
    return { positions, frames, position, error, distance: Math.hypot(error.x, error.y, error.z) };
  }
  const initialState = evaluate(seed);
  let best = initialState;

  const byChild = new Map(chain.joints.map(joint => [joint.child, joint]));
  const path: Revolute[] = [];
  for (let joint = byChild.get(tip); joint; joint = byChild.get(joint.parent)) {
    if (joint.type === 'revolute') path.push(joint);
  }
  const drives = [...new Set(path.map(joint => motions.get(joint.name)!)
    .filter(({ drive, sign }) => sign !== 0 && drive.lower < drive.upper)
    .map(({ drive }) => drive))];
  const driveIndex = new Map(drives.map((drive, i) => [drive, i]));

  // A fixed seed keeps repeated requests reproducible, including the branch or
  // folded solution selected when more than one configuration fits.
  let randomState = 1;
  for (let start = 0; drives.length && best.distance > tolerance && start < 9; start++) {
    let state = initialState;
    if (start > 0) {
      const positions = new Map(seed);
      for (const drive of drives) {
        const { name, lower, upper } = drive;
        randomState = (Math.imul(1664525, randomState) + 1013904223) >>> 0;
        const t = randomState / 0x100000000;
        positions.set(name, clamp(drive, lower * (1 - t) + upper * t));
      }
      state = evaluate(positions);
    }
    for (let iteration = 0; iteration < 80; iteration++) {
      if (state.distance < best.distance) best = state;
      if (state.distance <= tolerance) break;
      const columns = drives.map(() => new Vector3());
      for (const joint of path) {
        const { drive, slope } = motions.get(joint.name)!;
        const index = driveIndex.get(drive);
        if (index === undefined || slope === 0) continue;
        const frame = state.frames.get(joint.child)!;
        const arm = state.position.clone().sub(new Vector3().setFromMatrixPosition(frame));
        columns[index].addScaledVector(new Vector3(...joint.axis).transformDirection(frame).cross(arm), slope);
      }
      const step = jointStep(columns, drives, state.positions, state.error);
      const largest = Math.max(0, ...step.map(Math.abs));
      if (!Number.isFinite(largest) || largest === 0) break;
      const scale = Math.min(1, 0.35 / largest);
      let next;
      for (let fraction = 1; fraction >= 1 / 256; fraction /= 2) {
        const positions = new Map(state.positions);
        drives.forEach((drive, i) => positions.set(drive.name, clamp(drive, positions.get(drive.name)! + fraction * (scale * step[i]))));
        const candidate = evaluate(positions);
        if (candidate.distance < state.distance) {
          next = candidate;
          break;
        }
      }
      if (!next) break;
      state = next;
    }
    if (state.distance < best.distance) best = state;
  }
  const { positions, position, distance } = best;
  return { status: distance <= tolerance ? 'reached' as const : 'unreachable' as const, positions, position, distance };
}
