// The particle block's primal pass (docs/DEFORMABLES_DESIGN.md §2.4): per colour, after the rigid
// primal, each particle of the colour's particle part solves its 3x3 Newton system. A sibling
// module on the solve layout, so its code never raises the rigid primal's register count, and a
// rigid-only solver never compiles it. The gather mirrors accumulate in ./wgsl-solve.ts with the
// linear rows only (a particle's angular rows are ignored, as in the reference's Particle), and
// the solve is the first three pivots of finishBody, with the same relative pivot floor. Distance
// elements (T_DISTANCE) and contacts with rigid bodies (D1-5: a particle collides as a sphere,
// DEFORMABLES_DESIGN §5) are always compiled here: this module exists only in particle solvers.
// The `sensors` variant skips contacts the sensor preparation marked, as the sensor-proof rigid
// primal does, for solvers with the proof or native sensors.

import { PARTICLE_BUCKET_WGSL } from '../../core/wgsl-topology.ts';
import { BODY_LIFECYCLE_WGSL, contactBasis, PRELUDE_3D, PRIMAL_LANES_WGSL } from './layout.ts';
import { CONTACT_EVAL_WGSL, DISTANCE_WGSL, JOINT_ERRORS_WGSL } from './wgsl-solve.ts';

export const makeParticleSolveWGSL = (sensors: boolean): string => /* wgsl */ `
${PRELUDE_3D}
${PRIMAL_LANES_WGSL}
${BODY_LIFECYCLE_WGSL}

struct PassConstants {
  color: u32,
  alpha: f32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> joints: array<Joint>;
@group(0) @binding(3) var<storage, read> info: array<vec4i>;
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(8) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(5) var<storage, read> adj: array<u32>;
@group(0) @binding(6) var<storage, read> color: array<u32>;
@group(0) @binding(7) var<storage, read> counters: array<u32>;
@group(1) @binding(0) var<uniform> pc: PassConstants;

${PARTICLE_BUCKET_WGSL}
${JOINT_ERRORS_WGSL}
${DISTANCE_WGSL}
${CONTACT_EVAL_WGSL}
/** A particle's Newton system lin·dx = r (3x3). */
struct PAcc {
  lin: mat3x3f,
  r: vec3f,
}

fn addLinRow(acc: ptr<function, PAcc>, l: vec3f, k: f32, f: f32) {
  (*acc).lin += mat3x3f(l * l.x, l * l.y, l * l.z) * k;
  (*acc).r += l * f;
}

/** Joint, spring or distance element j's rows on particle i: the linear parts of addJoint's (wgsl-solve.ts). */
fn addParticleJoint(acc: ptr<function, PAcc>, j: u32, alpha: f32, i: u32) {
  let t = info[j].x;
  let a = info[j].y;
  let b = info[j].z;
  let k = joints[j];
  let sg = select(-1.0, 1.0, i32(i) == a);
  if (t == T_DISTANCE) {
    // DistanceConstraint.updatePrimal's linear block: ±n, and the geometric stiffness's linear
    // diagonal (its lever arm is the anchor, 0 on a particle)
    let pen = k.penLin.x;
    if (pen <= 0.0) { return; }
    let d = jointLinC(k, a, b);
    let len = length(d);
    if (len <= 1.0e-6) { return; }
    let f = pen * distanceC(k, len, alpha) + k.lamLin.x;
    let n = d / len;
    addLinRow(acc, n * sg, pen, f);
    let r = qrotate(bodies[i].rot, select(k.rB.xyz, k.rA.xyz, i32(i) == a));
    let rg = r * sg;
    let inv = 1.0 / len;
    let g = sqrt(vec3f(
      distanceGeometric(n, r, rg, inv, vec3f(1.0, 0.0, 0.0), n.x).x,
      distanceGeometric(n, r, rg, inv, vec3f(0.0, 1.0, 0.0), n.y).x,
      distanceGeometric(n, r, rg, inv, vec3f(0.0, 0.0, 1.0), n.z).x)) * abs(f);
    (*acc).lin += mat3x3f(vec3f(g.x, 0.0, 0.0), vec3f(0.0, g.y, 0.0), vec3f(0.0, 0.0, g.z));
    return;
  }
  if (t == T_SPRING) {
    let d = (qrotate(bodies[a].rot, k.rA.xyz) + bodies[a].pos.xyz) - (qrotate(bodies[b].rot, k.rB.xyz) + bodies[b].pos.xyz);
    let len = length(d);
    if (len <= 1.0e-6) { return; }
    let stiffness = k.penLin.w;
    addLinRow(acc, d / len * sg, stiffness, stiffness * (len - k.rA.w));
    return;
  }
  // Ball-socket rows (Jacobian sg·I); the angle lock's rows have no linear part, and the lumped
  // geometric stiffness is angular only
  if (dot(k.penLin.xyz, k.penLin.xyz) > 0.0) {
    let F = k.penLin.xyz * jointLinRows(k, a, b, alpha) + k.lamLin.xyz;
    addLinRow(acc, vec3f(sg, 0.0, 0.0), k.penLin.x, F.x);
    addLinRow(acc, vec3f(0.0, sg, 0.0), k.penLin.y, F.y);
    addLinRow(acc, vec3f(0.0, 0.0, sg), k.penLin.z, F.z);
  }
}

/**
 * Contact pair m's rows on particle i: the linear parts of accumulate's (wgsl-solve.ts), normal and
 * friction, with the partner's lever arm and turn in C. A particle pair has one point (a sphere's).
 */
fn addParticleContacts(acc: ptr<function, PAcc>, m: u32, i: u32) {
${sensors ? `  if (m >= min(counters[C_MANIFOLDS], params.manifoldCapacity)) { return; }
` : ''}  let mf = manifolds[m];
  let count = pairCount(mf);
${sensors ? `  if (count == 0u || mf.ids.z >= params.contactCapacity || count > params.contactCapacity - mf.ids.z) { return; }
  if ((contacts[mf.ids.z].key & 0x04000000u) != 0u) { return; }
` : ''}  let A = pairBody(mf.ids.x);
  let B = pairBody(mf.ids.y);
  let basis = ${contactBasis('mf.geo.xyz')};
  let sg = select(-1.0, 1.0, i == mf.ids.x);
  for (var c = mf.ids.z; c < mf.ids.z + count; c++) {
    let k = contacts[c];
    let ev = evalContact(k, basis, mf.geo.w, A, B, pc.alpha);
    addLinRow(acc, basis[0] * sg, k.pen.x, ev.F.x);
    addLinRow(acc, basis[1] * sg, k.pen.y, ev.F.y);
    addLinRow(acc, basis[2] * sg, k.pen.z, ev.F.z);
  }
}

/** Particle i's system from adjacency entries lane, lane + lanes, ... (lane 0 adds the inertia). */
fn accumulateParticle(i: u32, lane: u32, lanes: u32) -> PAcc {
  let m = bodies[i].size.w / (params.dt * params.dt);
  var acc: PAcc;
  if (lane == 0u) {
    acc.lin = mat3x3f(vec3f(m, 0.0, 0.0), vec3f(0.0, m, 0.0), vec3f(0.0, 0.0, m));
    acc.r = m * (bodies[i].pos.xyz - bodies[i].inertialPos.xyz);
  }
  // Joints, springs and distance elements, then contact pairs with rigid bodies (D1-5)
  for (var e = adj[i] + lane; e < adj[i + 1u]; e += lanes) {
    let id = adj[params.adjListOffset + e];
    if (id < params.jointCount) { addParticleJoint(&acc, id, pc.alpha, i); }
    else { addParticleContacts(&acc, id - params.jointCount, i); }
  }
  return acc;
}

/** Solve particle i's 3x3 system (LDLᵀ, finishBody's first three pivots and floor) and move it (Eq. 4). */
fn finishParticle(i: u32, acc: PAcc) {
  let A11 = acc.lin[0][0];
  let A21 = acc.lin[0][1]; let A22 = acc.lin[1][1];
  let A31 = acc.lin[0][2]; let A32 = acc.lin[1][2]; let A33 = acc.lin[2][2];
  let D1 = A11;
  let L21 = A21 / D1;
  let L31 = A31 / D1;
  let D2 = max(A22 - L21 * L21 * D1, A22 * PIVOT_FLOOR);
  let L32 = (A32 - L21 * L31 * D1) / D2;
  let D3 = max(A33 - (L31 * L31 * D1 + L32 * L32 * D2), A33 * PIVOT_FLOOR);
  let y1 = acc.r.x;
  let y2 = acc.r.y - L21 * y1;
  let y3 = acc.r.z - L31 * y1 - L32 * y2;
  let v3 = y3 / D3;
  let v2 = y2 / D2 - L32 * v3;
  let v1 = y1 / D1 - L21 * v2 - L31 * v3;
  let pos = bodies[i].pos;
  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);
}

var<workgroup> partials: array<PAcc, 32>;

/** One workgroup chunk of colour c's particle part, as primalColor (wgsl-solve.ts) does for the rigid part. */
fn particleColor(c: u32, local: u32, group: u32, serial: u32) {
  let bucket = particleBucket(c);
  let count = bucket.y;
  let lanes = lanesFor(count);
  let slot = local / lanes;
  let lane = local % lanes;
  let k = group * (64u / lanes) + slot;
  var live = k < count;
  var i = 0u;
  var acc: PAcc;
  if (live) {
    i = color[params.colorBodiesOffset + bucket.x + k];
    live = bodyEnabled(i);
    if (live) { acc = accumulateParticle(i, lane, lanes); }
  }
  for (var s = 4u; s > 0u; s >>= 1u) {
    let merging = s < lanes;
    if (merging && lane >= s && lane < 2u * s) { partials[slot * s + lane - s] = acc; }
    workgroupBarrier();
    if (merging && lane < s) {
      let other = partials[slot * s + lane];
      acc.lin += other.lin;
      acc.r += other.r;
    }
    workgroupBarrier();
  }
  if (serial != 0u) { storageBarrier(); }
  if (live && lane == 0u) { finishParticle(i, acc); }
}

fn clashingColor(c: u32) -> bool {
  return (counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) != 0u;
}

/**
 * Colour pc.color's particle part (arguments at IA_PCOLOR + 3c). A clashing colour (one whose
 * colouring left neighbours in it) runs in one workgroup, chunk after chunk, as primalChunks does.
 */
var<workgroup> serialColor: u32;
var<workgroup> serialThreads: u32;
@compute @workgroup_size(64)
fn primalParticles(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  if (lid.x == 0u) {
    serialColor = select(0u, 1u, clashingColor(pc.color));
    let count = particleBucket(pc.color).y;
    serialThreads = count * lanesFor(count);
  }
  let serial = workgroupUniformLoad(&serialColor);
  if (serial == 0u) {
    particleColor(pc.color, lid.x, wid.x, 0u);
    return;
  }
  let threads = workgroupUniformLoad(&serialThreads);
  for (var chunk = 0u; chunk < groupsFor(threads); chunk++) {
    particleColor(pc.color, lid.x, chunk, 1u);
    storageBarrier();
  }
}
`;

/** The particle primal of a solver without sensors. */
export const particleSolveWGSL = makeParticleSolveWGSL(false);

/**
 * @internal Opt-in direct primal (GpuSolverOptions.directPrimal, STE-3690 D1), appended to the
 * particle module only when the option is on: `primalParticlesDirect` is primalParticles over any
 * number of launched workgroups, as primalDirect (./wgsl-solve.ts) is for the rigid part.
 */
export const DIRECT_PRIMAL_PARTICLES_WGSL = /* wgsl */ `
@compute @workgroup_size(64)
fn primalParticlesDirect(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  if (lid.x == 0u) {
    serialColor = select(0u, 1u, clashingColor(pc.color));
    let count = particleBucket(pc.color).y;
    serialThreads = count * lanesFor(count);
  }
  let serial = workgroupUniformLoad(&serialColor);
  let threads = workgroupUniformLoad(&serialThreads);
  if (serial != 0u) {
    if (wid.x == 0u) {
      for (var chunk = 0u; chunk < groupsFor(threads); chunk++) {
        particleColor(pc.color, lid.x, chunk, 1u);
        storageBarrier();
      }
    }
    return;
  }
  for (var chunk = wid.x; chunk < groupsFor(threads); chunk += launched.x) {
    particleColor(pc.color, lid.x, chunk, 0u);
  }
}
`;

/**
 * @internal Opt-in block primal (GpuSolverOptions.blockPrimal, STE-3288; ./block-plan.ts), appended to the particle
 * module only when the option is on. One workgroup solves one block, a run of consecutive particle slots: it sweeps
 * the block's particles colour by colour, pc.pad0 colours, behind a storage barrier per colour, so particles that
 * share a constraint never move at once; the host launches together only blocks that share none. A block's particles
 * of one colour are a run of that colour's bucket (buckets keep slot order): its start in the bucket and its length
 * are the block's pair for the colour, at stateB + pc.color + 2 × pc.pad0 × the workgroup's id while the colouring is
 * frozen (the colouring kernels, stateB's only other users, do not run then). One thread a particle (no lanes): its
 * sums are in adjacency order.
 */
export const BLOCK_PRIMAL_PARTICLES_WGSL = /* wgsl */ `
@compute @workgroup_size(64)
fn primalParticlesBlocks(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let block = params.stateBOffset + pc.color + 2u * pc.pad0 * wid.x;
  for (var c = 0u; c < pc.pad0; c++) {
    let run = params.colorBodiesOffset + particleBucket(c).x + color[block + 2u * c];
    let count = color[block + 2u * c + 1u];
    for (var k = lid.x; k < count; k += 64u) {
      let i = color[run + k];
      if (bodyEnabled(i)) { finishParticle(i, accumulateParticle(i, 0u, 1u)); }
    }
    storageBarrier();
  }
}
`;
