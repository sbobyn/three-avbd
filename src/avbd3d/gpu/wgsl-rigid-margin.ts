// STE-4519. A resting overlap belongs to a pair. The broadphase, sweep
// lengths and first contact tests still use the original shapes and motion.
import { B_ANGVEL, B_SIZE, SHAPE_CAPSULE, SHAPE_HULL, SHAPE_BOX, SHAPE_SPHERE } from './layout.ts';

export function checkRigidMarginFraction(value: unknown, where: string): number | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'number' || !(value <= 1 && Math.fround(value) >= 2 ** -126)) {
    throw new RangeError(`${where}: rigidMarginFraction must be a positive normal f32 at most 1`);
  }
  return Math.fround(value);
}

// The event shader reads the very same body records as an array of vec4s.
// Geometry bodies have no single part thickness. Particles have their own caps.
export function rigidMarginHelper(fraction: number, events = false): string {
  const size = events ? `bodies[i * STRIDE + ${B_SIZE / 4}u].xyz` : 'bodies[i].size.xyz';
  const tag = events ? `bodies[i * STRIDE + ${B_ANGVEL / 4}u].w` : 'bodies[i].angVel.w';
  return /* wgsl */ `
fn rigidThickness(i: u32) -> f32 {
  let tag = ${tag};
  if (!(tag == ${SHAPE_BOX}.0 || tag == ${SHAPE_SPHERE}.0 || tag == ${SHAPE_CAPSULE}.0 || tag >= ${SHAPE_HULL}.0)) { return 0.0; }
  let size = ${size};
  return min(size.x, min(size.y, size.z));
}
fn rigidMargin(a: u32, b: u32, margin: f32) -> f32 {
  let width = min(rigidThickness(a), rigidThickness(b));
  return select(margin, min(margin, ${fraction === 1 ? '1.0' : fraction} * width), width > 0.0);
}
`;
}

/** The two native writers are copyContacts and narrowphase. Rotation CCD
 * can supply a third normal. Apply after the particle and sweep variants. */
export function rigidContactsWGSL(code: string, fraction?: number, contactPenaltyMass = 32): string {
  if (fraction === undefined) return code;
  const normal = /gap\.x \+ (params\.contactMargin|particlePairMargin\(a, b\))/g;
  const expected = code.includes('if (turnBits != 0u)') ? 3 : 2;
  if (code.match(normal)?.length !== expected) throw new Error('rigidContactsWGSL: unexpected contact margin sites');
  const capped = code.replace(normal, 'gap.x + rigidMargin(a, b, $1)') + rigidMarginHelper(fraction);

  // A fixed support can carry much more than m * margin / dt². In that
  // case the ordinary starting penalty lets a change of load (e.g. a
  // draped sheet) lift a resting body clear, losing the row for a step.
  // Seed just the normal stiffness from its decayed load, at most a
  // 32-fold increase over the inertial scale. Honour a tighter dual cap.
  const factor = Math.fround(Math.min(32, contactPenaltyMass));
  if (factor <= 1) return capped;
  let result = capped;
  for (const prefix of ['k.', '']) {
    const pen = prefix + 'pen';
    const site = `    ${pen} = clamp(${pen} * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));`;
    const parts = result.split(site);
    if (parts.length !== 2) throw new Error(`rigidContactsWGSL: expected one ${pen} warm start`);
    result = parts.join(site + `\n    ${pen}.x = max(${pen}.x, supportPenalty(a, b, gap.x, ${prefix}lam.x));`);
  }
  return result + /* wgsl */ `
fn supportPenalty(a: u32, b: u32, gap: f32, force: f32) -> f32 {
  if (force >= 0.0 || gap > 0.0 || (params.flags & FLAG_MASS_PENALTY) == 0u) { return 0.0; }
  let ma = bodies[a].size.w;
  let mb = bodies[b].size.w;
  if ((ma > 0.0) == (mb > 0.0)) { return 0.0; }
  let h = rigidMargin(a, b, params.contactMargin);
  if (h <= 0.0 || h >= params.contactMargin) { return 0.0; }
  let limit = clamp(${Number.isInteger(factor) ? factor + '.0' : factor} * max(ma, mb) / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
  // Test before dividing by a possibly tiny length.
  if (-force / limit >= h) { return limit; }
  return -force / h;
}
`;
}

/** CCD variants may be layered onto a previously specialized solve module.
 * Only the rotational residual and the padded-row tests use the offset here. */
export function rigidSolveWGSL(code: string, fraction?: number): string {
  if (fraction === undefined) return code;
  const updated = code.replace(/([+>]) params\.contactMargin/g, '$1 rigidMargin(A.index, B.index, params.contactMargin)');
  if (updated === code || code.includes('fn rigidMargin(')) return updated;
  return updated + rigidMarginHelper(fraction);
}
