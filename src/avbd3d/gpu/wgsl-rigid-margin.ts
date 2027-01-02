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
    result = parts.join(site + `\n    ${pen}.x = supportPenalty(a, b, basis[0], ${prefix}rA, ${prefix}rB, gap.x, ${prefix}lam.x, ${pen}.x);`);
  }
  return result + /* wgsl */ `
// One corner can keep closing as the centre moves away. A sphere's
// spin has no normal component at its point of support.
fn supportVelocity(i: u32, arm: vec3f) -> vec3f {
  let v = bodies[i].vel.xyz;
  if (bodies[i].angVel.w == SHAPE_SPHERE) { return v; }
  return v + cross(bodies[i].angVel.xyz, qrotate(bodies[i].rot, arm));
}
fn supportPenalty(a: u32, b: u32, n: vec3f, rA: vec3f, rB: vec3f, gap: f32, force: f32, prior: f32) -> f32 {
  if (gap > 0.0 || (params.flags & FLAG_MASS_PENALTY) == 0u) { return prior; }
  let ma = bodies[a].size.w;
  let mb = bodies[b].size.w;
  if ((ma > 0.0) == (mb > 0.0)) { return prior; }
  let h = rigidMargin(a, b, params.contactMargin);
  if (h <= 0.0 || h >= params.contactMargin) { return prior; }
  // A separating velocity that clears both the current penetration and
  // the margin retires the old stiffness. Keep the usual mass floor below.
  let away = dot(n, supportVelocity(a, rA) - supportVelocity(b, rB)) * params.dt;
  if (away > max(h, -gap)) { return PENALTY_MIN; }
  if (force >= 0.0) { return prior; }
  let limit = clamp(${Number.isInteger(factor) ? factor + '.0' : factor} * max(ma, mb) / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
  // Test before dividing by a possibly tiny length.
  if (-force / limit >= h) { return max(prior, limit); }
  return max(prior, -force / h);
}
`;
}

/** CCD variants may be layered onto a previously specialized solve module.
 * Specialize its new margin reads without adding the primal branch twice. */
export function rigidSolveWGSL(code: string, fraction?: number): string {
  if (fraction === undefined) return code;
  const updated = code.replace(/([+>]) params\.contactMargin/g, '$1 rigidMargin(A.index, B.index, params.contactMargin)');
  if (code.includes('fn rigidMargin(')) return updated;
  // A forceless contact can still bias the Newton step through its
  // stiffness, particularly for a box with four points. Drop the rows only
  // when both the current iterate and free translation clear the support.
  // Position precision reuses vel/angVel for the predicted displacement
  // and the initial low bits. The support's own motion is already in dLin.
  const travel = code.includes('fn loMoved(')
    ? 'bodies[i].vel.xyz - bodies[i].angVel.xyz'
    : 'bodies[i].inertialPos.xyz - bodies[i].initialPos.xyz';
  // Angular impact offsets are scaled even when the surfaces start closed.
  const ordinary = code.includes('fn turnImpact(') ? ' && !turnImpact(k.key)' : '';
  const site = '    let l0 = basis[0] * sg;';
  const parts = updated.split(site);
  if (parts.length !== 2) throw new Error('rigidSolveWGSL: expected one rigid primal contact normal');
  return parts.join(site + /* wgsl */ `
    if (ev.F.x == 0.0 && ev.C.x > 0.0 && (params.flags & FLAG_MASS_PENALTY) != 0u${ordinary}) {
      let h = rigidMargin(A.index, B.index, params.contactMargin);
      if (h < params.contactMargin && k.c0x <= h && ev.C.x + pc.alpha * k.c0x > h &&
          bodies[select(A.index, B.index, isA)].size.w <= 0.0) {
        let travel = ${travel};
        let support = select(A.dLin, B.dLin, isA);
        if (dot(l0, travel - support) + k.c0x > h) { continue; }
      }
    }`) + rigidMarginHelper(fraction);
}
