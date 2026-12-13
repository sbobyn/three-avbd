// The per-strand Stable Cosserat Rods kernel (STE-3657, docs/RODS_DESIGN.md §8.12): shared by World.addStrands
// and the standalone evaluation. The AVBD constraint passes are separate.
//
// One workgroup per strand. Thread t owns vertex t and segment t (between vertices t and t + 1); the strand's positions
// and orientations sit in workgroup memory for the whole dispatch, which runs K substeps of N iterations with no global
// synchronisation. The algorithm is Hsu, Wang, Wu and Yuksel 2025 (Stable Cosserat Rods, SIGGRAPH; CC BY 4.0; read from
// the public PDF, their GPL-3.0 code was not read), Algorithm 2 with the approximate λ (their Eq. 22):
// - predict y = x + h v + h² g (after the particle damping, as the World applies it: v ← v·exp(−c h)), and start the
//   iterations from x_t + h v + h² ã: ã = g ('inertial', the default here) or VBD's adaptive ã (Chen et al. 2024, which
//   Algorithm 2 cites and AVBD's warmStartBodies uses): g times the last substep's acceleration along g over |g|, clamped
//   to [0, 1], so a vertex at rest starts from x_t + h v;
// - N times: a position pass (their Eq. 6 by vertex block descent: the inertia (m/h²) I plus the stretch-shear forces and
//   Hessians of the two segments at the vertex, their Eqs. 28, 29, solved exactly per vertex since the Hessian is a
//   multiple of I), then the orientation pass (their Eqs. 15-18, 22: q ← normalize(v b e₃ + λ b), λ = |v| + |b|);
// - v = (x − x_t)/h.
// Both passes are Gauss–Seidel over a chain's two colours (even vertices, then odd; even segments, then odd), so no thread
// reads a value another writes in the same half-pass. The root vertex is kinematic: it follows the head pose, which is
// interpolated across the frame's substeps (position linearly, rotation by nlerp), and the first segment's bend-twist
// joint is to the head's rotation (as the library's rod element joins a chain to its `parent`).
//
// Collisions (not in the paper's hair example, which used an Eulerian grid): spheres and capsules as analytic SDFs. After a
// vertex's unconstrained step its local problem is ½ a |x − x*|² with a = m/h² + Σ k/l² (a multiple of I), so its exact
// solution under one linearised contact is the projection of x* out of the collider (radius + contact radius). Friction is
// position-based Coulomb against the collider surface's own motion over the substep: the tangential displacement is removed
// up to μ times the depth corrected. Optional features: none (no subgroups); timestamps are taken by the host.

/** Workgroup sizes the kernel is built for: a strand of up to 32 or up to 64 vertices. */
export const STRAND_WORKGROUPS = [32, 64] as const;
/** The largest number of colliders (spheres and capsules). */
export const MAX_STRAND_COLLIDERS = 4;
/** Floats in the uniform block (see `Params` below). */
export const STRAND_PARAMS_FLOATS = 4 * (8 + 2 * MAX_STRAND_COLLIDERS);

/** The kernel's WGSL for strands of at most `wg` vertices (one of STRAND_WORKGROUPS). */
export function strandWGSL(wg: number, refineContacts = false): string {
  if (!(STRAND_WORKGROUPS as readonly number[]).includes(wg)) throw new RangeError(`strandWGSL: workgroup ${wg} is not one of ${STRAND_WORKGROUPS.join(', ')}`);
  return /* wgsl */ `
const WG = ${wg}u;
const NC = ${MAX_STRAND_COLLIDERS}u;

struct Params {
  // strands, vertices a strand, substeps, iterations
  counts: vec4u,
  // h (substep, s), exp(−damping h), contact radius (m), friction μ
  step: vec4f,
  // gravity (m/s²), w: 0
  gravity: vec4f,
  // the head pose at the frame's start and end (position, rotation xyzw)
  headPos0: vec4f,
  headRot0: vec4f,
  headPos1: vec4f,
  headRot1: vec4f,
  // collider count, workgroups along x, initial guess (0 inertial, 1 adaptive), 0
  misc: vec4u,
  // colliders: a (xyz), radius (w, m); b (xyz), w 1 when given in the head frame (relative to the head position), 0 world
  colA: array<vec4f, NC>,
  colB: array<vec4f, NC>,
}

@group(0) @binding(0) var<uniform> params: Params;
// xyz position, w mass (0: the kinematic root)
@group(0) @binding(1) var<storage, read_write> pos: array<vec4f>;
// xyz velocity, w the last substep's starting velocity along g (the adaptive guess's history)
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;
// segment i's orientation (xyzw) at slot i of its strand (the last slot unused)
@group(0) @binding(3) var<storage, read_write> quat: array<vec4f>;
// segment i's rest Darboux quaternion with the segment before it (segment 0: with the head)
@group(0) @binding(4) var<storage, read> restQ: array<vec4f>;
// segment i: rest length l, k_ss = k̃_ss l, k_bt of the joint before it (4 k̃_bt / l of the earlier segment; segment 0: the
// head joint's), 0
@group(0) @binding(5) var<storage, read> seg: array<vec4f>;
// a strand's root in the head frame, relative to the head position
@group(0) @binding(6) var<storage, read> roots: array<vec4f>;

var<workgroup> sx: array<vec4f, WG>;
var<workgroup> sq: array<vec4f, WG>;

fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
fn qconj(q: vec4f) -> vec4f { return vec4f(-q.xyz, q.w); }
fn qrotate(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
fn pole(d: vec4f, rest: vec4f) -> f32 { return select(-1.0, 1.0, dot(d, rest) >= 0.0); }

/** The head pose a fraction u through the frame. */
fn headPos(u: f32) -> vec3f { return mix(params.headPos0.xyz, params.headPos1.xyz, u); }
fn headRot(u: f32) -> vec4f {
  let a = params.headRot0;
  let b = select(-params.headRot1, params.headRot1, dot(a, params.headRot1) >= 0.0);
  return normalize(mix(a, b, u));
}

/** Push x out of every collider at the head pose (p1, r1), with friction against the surface's motion since (p0, r0). */
fn collide(xIn: vec3f, xStart: vec3f, p0: vec3f, r0: vec4f, p1: vec3f, r1: vec4f${refineContacts ? ', normalOnly: bool' : ''}) -> vec3f {
  var x = xIn;
  for (var c = 0u; c < params.misc.x; c++) {
    let A = params.colA[c];
    let B = params.colB[c];
    let attached = B.w > 0.5;
    let a = select(A.xyz, p1 + qrotate(r1, A.xyz), attached);
    let b = select(B.xyz, p1 + qrotate(r1, B.xyz), attached);
    let ab = b - a;
    let len2 = dot(ab, ab);
    let s = select(0.0, clamp(dot(x - a, ab) / len2, 0.0, 1.0), len2 > 0.0);
    let p = a + s * ab;
    let r = A.w + params.step.z;
    let d = x - p;
    let dist = length(d);
    if (dist >= r) { continue; }
    let n = select(vec3f(0.0, 1.0, 0.0), d / dist, dist > 1e-12);
    let depth = r - dist;
    x += depth * n;${refineContacts ? '\n    if (normalOnly) { continue; }' : ''}
    // The surface point under x, and where it was at the substep's start
    var was = x;
    if (attached) { was = p0 + qrotate(r0, qrotate(qconj(r1), x - p1)); }
    let rel = (x - xStart) - (x - was);
    let tang = rel - dot(rel, n) * n;
    let tl = length(tang);
    let cone = params.step.w * depth;
    if (tl <= cone) { x -= tang; } else { x -= tang * (cone / tl); }
  }
  return x;
}

@compute @workgroup_size(WG)
fn solveStrands(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) t: u32) {
  let strand = wid.y * params.misc.y + wid.x;
  if (strand >= params.counts.x) { return; }
  let n = params.counts.y;
  let K = params.counts.z;
  let N = params.counts.w;
  let h = params.step.x;
  let base = strand * n;
  let vert = t < n;
  let hasSeg = t + 1u < n;
  let hasNext = t + 2u < n;

  var x = vec3f(0.0);
  var v = vec3f(0.0);
  var vPrev = 0.0;
  var m = 0.0;
  if (vert) {
    let p = pos[base + t];
    x = p.xyz;
    m = p.w;
    let vv = vel[base + t];
    v = vv.xyz;
    vPrev = vv.w;
  }
  // This segment (t), the one before it (t − 1) and the one after (t + 1)
  var q = vec4f(0.0, 0.0, 0.0, 1.0);
  var restPrev = vec4f(0.0, 0.0, 0.0, 1.0);
  var restNext = vec4f(0.0, 0.0, 0.0, 1.0);
  var l = 1.0;
  var kss = 0.0;
  var kPrev = 0.0;
  var kNext = 0.0;
  if (hasSeg) {
    q = quat[base + t];
    restPrev = restQ[base + t];
    let s = seg[base + t];
    l = s.x;
    kss = s.y;
    kPrev = s.z;
  }
  if (hasNext) {
    restNext = restQ[base + t + 1u];
    kNext = seg[base + t + 1u].z;
  }
  var lBefore = 1.0;
  var kssBefore = 0.0;
  if (vert && t > 0u) {
    let s = seg[base + t - 1u];
    lBefore = s.x;
    kssBefore = s.y;
  }
  let root = roots[strand].xyz;
  sx[t] = vec4f(x, 0.0);
  sq[t] = q;
  workgroupBarrier();

  let e3 = vec4f(0.0, 0.0, 1.0, 0.0);
  let a = m / (h * h);
  let g = params.gravity.xyz;
  let gl = length(g);
  for (var k = 0u; k < K; k++) {
    let u0 = f32(k) / f32(K);
    let u1 = f32(k + 1u) / f32(K);
    let p0 = headPos(u0);
    let r0 = headRot(u0);
    let p1 = headPos(u1);
    let r1 = headRot(u1);
    let xStart = x;
    var y = x;
    if (m > 0.0) {
      v *= params.step.y;
      y = x + h * v + (h * h) * g;
      var w = 1.0;
      if (params.misc.z == 1u && gl > 0.0) {
        let vd = dot(v, g) / gl;
        w = clamp((vd - vPrev) / (h * gl), 0.0, 1.0);
        vPrev = vd;
      }
      x = x + h * v + (h * h * w) * g;
    } else if (t == 0u) {
      x = p1 + qrotate(r1, root);
      y = x;
    }
    if (vert) { sx[t] = vec4f(x, 0.0); }
    workgroupBarrier();
    for (var it = 0u; it < N; it++) {
      // Positions: even vertices, then odd (their Eq. 6 by VBD; Eqs. 28, 29)
      for (var colour = 0u; colour < 2u; colour++) {
        if (vert && m > 0.0 && (t & 1u) == colour) {
          var f = -a * (x - y);
          var H = a;
          // Segment t − 1 (vertex t is its far end): ∂E/∂x_t = +(k/l) C
          let c0 = (x - sx[t - 1u].xyz) / lBefore - qrotate(sq[t - 1u], e3.xyz);
          f -= (kssBefore / lBefore) * c0;
          H += kssBefore / (lBefore * lBefore);
          if (hasSeg) {
            // Segment t (vertex t is its near end): ∂E/∂x_t = −(k/l) C
            let c1 = (sx[t + 1u].xyz - x) / l - qrotate(q, e3.xyz);
            f += (kss / l) * c1;
            H += kss / (l * l);
          }
          x = collide(x + f / H, xStart, p0, r0, p1, r1${refineContacts ? ', false' : ''});${refineContacts ? `
          // A later projection can violate an earlier contact. Revisit normals only, once per substep.
          if (it + 1u == N && params.misc.x > 1u) {
            for (var passIndex = 0u; passIndex < 3u; passIndex++) {
              x = collide(x, xStart, p0, r0, p1, r1, true);
            }
          }` : ''}
          sx[t] = vec4f(x, 0.0);
        }
        workgroupBarrier();
      }
      // Orientations: even segments, then odd (their Eqs. 15-18, 22)
      for (var parity = 0u; parity < 2u; parity++) {
        if (hasSeg && (t & 1u) == parity) {
          var bq = vec4f(0.0);
          var before = r1;
          if (t > 0u) { before = sq[t - 1u]; }
          if (kPrev > 0.0) {
            bq += (kPrev * pole(qmul(qconj(before), q), restPrev)) * qmul(before, restPrev);
          }
          if (hasNext && kNext > 0.0) {
            let qn = sq[t + 1u];
            bq += (kNext * pole(qmul(qconj(q), qn), restNext)) * qmul(qn, qconj(restNext));
          }
          let nb = length(bq);
          if (nb > 0.0) {
            let vq = vec4f((-2.0 * kss / l) * (sx[t + 1u].xyz - x), 0.0);
            let lambda = length(vq.xyz) + nb;
            let r = qmul(qmul(vq, bq), e3) + lambda * bq;
            let nr = length(r);
            if (nr > 1e-30 * lambda) {
              q = r / nr;
              sq[t] = q;
            }
          }
        }
        workgroupBarrier();
      }
    }
    if (m > 0.0) { v = (x - xStart) / h; }
  }
  if (vert) {
    pos[base + t] = vec4f(x, m);
    vel[base + t] = vec4f(v, vPrev);
  }
  if (hasSeg) { quat[base + t] = q; }
}
`;
}
