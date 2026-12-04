// Separate particle and rigid iteration counts (STE-3653, opt-in: GpuSolver3D.particleIterations, World
// `particleIterations`). The solve's iterations stay one loop (./solve-stage.ts encode); an iteration past one
// kind's count runs the other kind's primal passes only, and then one of these duals instead of `dual`: the update
// of the rows that iteration's primal moved a body of (a row with a dynamic particle, or with a dynamic rigid body),
// so a row with no body moved is left as the last full iteration left it (its multiplier and penalty would
// otherwise keep growing on an unchanged C). Appended to the solve module's text only when the counts differ: a
// solver whose counts are equal compiles none of this, and its modules and dispatches are what they were.

import { SHAPE_PARTICLE } from './layout.ts';

/** The two duals of a split iteration: `dualParticleRows` (a particle-only iteration) and `dualRigidRows` (rigid-only). */
export const SPLIT_DUAL_WGSL = /* wgsl */ `
/** Split iterations: whether body i (-1: the world) is dynamic and a particle (particles) or a rigid body (!particles). */
fn splitMoved(i: i32, particles: bool) -> bool {
  if (i < 0) { return false; }
  let u = u32(i);
  if (!bodyEnabled(u) || bodies[u].size.w <= 0.0) { return false; }
  return (bodies[u].angVel.w == ${SHAPE_PARTICLE}.0) == particles;
}

/** Split iterations: the dual of row id (joints first, then contact pairs, as \`dual\`) when a body of its kind moved. */
fn splitDual(id: u32, particles: bool) {
  if (id < params.jointCount) {
    if (splitMoved(info[id].y, particles) || splitMoved(info[id].z, particles)) { dualJoint(id); }
    return;
  }
  let m = id - params.jointCount;
  if (m >= manifoldCount()) { return; }
  let ids = manifolds[m].ids;
  if (splitMoved(i32(ids.x), particles) || splitMoved(i32(ids.y), particles)) { dualManifold(m); }
}

@compute @workgroup_size(64)
fn dualParticleRows(@builtin(global_invocation_id) gid: vec3u) {
  splitDual(gid.x, true);
}

@compute @workgroup_size(64)
fn dualRigidRows(@builtin(global_invocation_id) gid: vec3u) {
  splitDual(gid.x, false);
}
`;
