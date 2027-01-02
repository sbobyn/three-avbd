// STE-4516. For a resting, unbranched column the normal force and the two
// moments of each support patch are known before the first primal update.
// Only the top leaf can reach a patch from above. Every intermediate body
// must have exactly the incoming and one outgoing edge. Two paths can meet
// at a fixed base but can never write the same row. Validate the entire path
// before touching any point, even when a branch is several levels below.
import { SHAPE_BOX } from './layout.ts';
import { STANDARD_SENSOR_BIT } from './sensor-preparation.ts';

// A just-stopped box may have moved less than the usual reuse tolerance.
// Even that can move the support edge across the centre of pressure. Reclip
// once at the new pose, still matching the previous points for friction.
export function gravityRefsWGSL(code: string) {
  const parts = code.split('  if (moved) {');
  if (parts.length !== 2) throw new Error('gravityRefsWGSL: expected one reference update');
  return parts.join(`  // Leave half the contact coincidence tolerance for each body.
  // Keep qsub behind the zero-quaternion check in moved.
  let radius = bodies[i].moment.w;
  if (moved || (restingSupportBox(i) &&
      length(pos - last.pos.xyz) + radius * length(qsub(rot, last.rot)) > 0.5e-6 * radius)) {`) + RESTING_BOX;
}

const RESTING_BOX = /* wgsl */ `
fn restingSupportBox(i: u32) -> bool {
  if (bodies[i].angVel.w != ${SHAPE_BOX}.0) { return false; }
  if (bodies[i].size.w == 0.0) {
    return all(bodies[i].vel.xyz == vec3f(0.0)) && all(bodies[i].angVel.xyz == vec3f(0.0));
  }
  let speed = length(bodies[i].vel.xyz) + length(bodies[i].angVel.xyz) * bodies[i].moment.w;
  return speed <= min(REST_SPEED, 1e-6 * bodies[i].moment.w / params.dt);
}
`;

/** A loose column starts at its inertial prediction as soon as the support is gone.
 * Only the integration module sees writable adjacency. The topology fill counters
 * are dead after sorting, cleared before the next step and never used by primal. */
export function gravityWarmStartWGSL(code: string) {
  const edit = (from: string, to: string) => {
    const parts = code.split(from);
    if (parts.length !== 2) throw new Error(`gravityWarmStartWGSL: expected one ${from}`);
    code = parts.join(to);
  };
  edit('var<storage, read> adj: array<u32>;', 'var<storage, read_write> adj: array<u32>;');
  edit('  let atRest = ', `  let released = adj[params.adjFillOffset + i] == RELEASED;
  if (released) { w = 1.0; }
  let atRest = !released && `);
  return code + RESTING_BOX + GRAVITY_WARM_START;
}

const GRAVITY_WARM_START = /* wgsl */ `
const PROBE = 0u;
const REJECT = 3u;
const SUPPORTED = 1u;
const RELEASED = 0xffffffffu;

fn insideSupportBox(i: u32, centre: vec3f) -> bool {
  return all(abs(centre) <= 0.5 * bodies[i].size.xyz + vec3f(1e-6 * bodies[i].moment.w));
}

// Near a corner the unconstrained solution can pull on the opposite point.
// The four shares have one free parameter. At the first feasible value one
// of the negative shares reaches zero. Balance on the other three points
// using signed triangle areas around the requested centre of pressure.
fn cornerShares(x: vec4f, y: vec4f, free: vec4f, scale: f32, tolerance: f32) -> vec4f {
  for (var j = 0u; j < 4u; j++) {
    if (free[j] >= 0.0) { continue; }
    let a = (j + 1u) & 3u;
    let b = (j + 2u) & 3u;
    let c = (j + 3u) & 3u;
    var w = vec4f(0.0);
    w[a] = x[b] * y[c] - y[b] * x[c];
    w[b] = x[c] * y[a] - y[c] * x[a];
    w[c] = x[a] * y[b] - y[a] * x[b];
    let area = w[a] + w[b] + w[c];
    if (abs(area) <= 1e-6 * scale) { continue; }
    w /= area;
    if (all(w >= vec4f(0.0))) { return w; }
    // Rotation noise can place a balanced centre just beyond an edge.
    // Drop tension only if the compressive result still balances within
    // the contact's existing length tolerance. Always preserve total force.
    let positive = max(w, vec4f(0.0));
    let candidate = positive / dot(positive, vec4f(1.0));
    if (length(vec2f(dot(x, candidate), dot(y, candidate))) <= tolerance) { return candidate; }
  }
  return vec4f(-1.0);
}

// Minimum-norm pressures at four anchors. Solve sum(w)=1 and both moment
// equations, rejecting a singular patch or a load outside its support.
fn pressureShares(mf: Manifold, i: u32, up: vec3f, offset: vec3f) -> vec4f {
  let axes = orthonormal(up);
  let tolerance = 1e-6 * bodies[i].moment.w;
  var u: vec4f;
  var v: vec4f;
  for (var j = 0u; j < 4u; j++) {
    let c = mf.ids.z + j;
    // Collision projects the current separation of both anchors onto all
    // three axes, even for reused patches. A support can slide out from
    // under a box without changing the normal gap at all.
    let gap = vec3f(contacts[c].c0x - params.contactMargin, contacts[c].c0y, contacts[c].c0z);
    if ((contacts[c].key & ${STANDARD_SENSOR_BIT}u) != 0u || length(gap) > tolerance) { return vec4f(-1.0); }
    let arm = qrotate(bodies[i].rot, select(contacts[c].rB, contacts[c].rA, mf.ids.x == i)) - offset;
    u[j] = dot(arm, axes[1]);
    v[j] = dot(arm, axes[2]);
  }
  let mean = vec2f(dot(u, vec4f(0.25)), dot(v, vec4f(0.25)));
  let x = u - vec4f(mean.x);
  let y = v - vec4f(mean.y);
  let xx = dot(x, x);
  let yy = dot(y, y);
  let xy = dot(x, y);
  let det = xx * yy - xy * xy;
  if (!(det > 1e-6 * (xx + yy) * (xx + yy))) { return vec4f(-1.0); }
  var shares = vec4f(0.25) - (x * (yy * mean.x - xy * mean.y) + y * (xx * mean.y - xy * mean.x)) / det;
  if (any(shares < vec4f(0.0))) {
    shares = cornerShares(u, v, shares, xx + yy, tolerance);
    if (any(shares < vec4f(0.0))) { return shares; }
  }
  // A friction anchor can be projected onto its partner beyond a support
  // edge. The resultant must still land on both faces. Test the pressure
  // centre in each local frame: clipping a large floor against a small box
  // can put a single corner a few ulps of the floor width past the box.
  var centreA = vec3f(0.0);
  var centreB = vec3f(0.0);
  for (var j = 0u; j < 4u; j++) {
    let c = mf.ids.z + j;
    centreA += shares[j] * contacts[c].rA;
    centreB += shares[j] * contacts[c].rB;
  }
  if (!insideSupportBox(mf.ids.x, centreA) || !insideSupportBox(mf.ids.y, centreB)) { return vec4f(-1.0); }
  return shares;
}

fn supportPath(leaf: u32, up: vec3f, mode: u32) -> u32 {
  var i = leaf;
  var incoming = 0xffffffffu;
  var weight = 0.0;
  var offset = vec3f(0.0);
  for (var level = 0u; level < 64u; level++) {
    let own = bodies[i].size.w * (abs(params.gravity) * bodyAux[i].x);
    if (!(own > 0.0) || !restingSupportBox(i)) { return REJECT; }
    let first = adj[i];
    let degree = adj[i + 1u] - first;
    // A second free end rather than a base. The connected bodies fall together.
    if (level > 0u && degree == 1u && adj[params.adjListOffset + first] == incoming) {
      if (mode == RELEASED) { adj[params.adjFillOffset + i] = RELEASED; }
      return RELEASED;
    }
    if (degree != select(2u, 1u, level == 0u)) { return REJECT; }
    var id = adj[params.adjListOffset + first];
    if (level > 0u) {
      let other = adj[params.adjListOffset + first + 1u];
      if (id != incoming && other != incoming) { return REJECT; }
      id = select(id, other, id == incoming);
    }
    if (id < params.jointCount || id - params.jointCount >= arrayLength(&manifolds)) { return REJECT; }
    let mf = manifolds[id - params.jointCount];
    let isA = mf.ids.x == i;
    let below = select(mf.ids.x, mf.ids.y, isA);
    let normal = select(-mf.geo.xyz, mf.geo.xyz, isA);
    if (pairCount(mf) != 4u || mf.ids.z + 4u > params.contactCapacity ||
        length(normal - up) > 1e-5 || !bodyEnabled(below) || bodies[below].angVel.w != ${SHAPE_BOX}.0) { return REJECT; }
    // Running centre of pressure relative to i, without subtracting two
    // weighted world positions near a large origin.
    offset *= weight / (weight + own);
    weight += own;
    let shares = pressureShares(mf, i, up, offset);
    if (any(shares < vec4f(0.0))) { return REJECT; }
    if (mode == RELEASED) {
      adj[params.adjFillOffset + i] = RELEASED;
      let minMass = min(bodies[i].size.w, bodies[below].size.w);
      let floor = clamp(minMass / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
      for (var j = 0u; j < 4u; j++) {
        let c = mf.ids.z + j;
        contacts[c].lam.x = 0.0;
        contacts[c].pen.x = select(PENALTY_MIN, floor, (params.flags & FLAG_MASS_PENALTY) != 0u);
      }
    } else if (mode == SUPPORTED) {
      // The usual m / dt² floor, here with the supported load expressed
      // as a mass. Applying a large pressure with the light body's floor
      // alone lets round-off in the rotating arms buckle the column.
      let floor = min(weight / (abs(params.gravity) * (params.dt * params.dt)), PENALTY_MAX);
      for (var j = 0u; j < 4u; j++) {
        let c = mf.ids.z + j;
        contacts[c].lam.x = -weight * shares[j];
        if ((params.flags & FLAG_MASS_PENALTY) != 0u) {
          contacts[c].pen.x = max(contacts[c].pen.x, floor);
        }
        // The margin permits overlap. At equilibrium it need not be spent.
        contacts[c].c0x = min(contacts[c].c0x, 0.0);
      }
    }
    if (bodies[below].size.w == 0.0) {
      return select(REJECT, SUPPORTED, restingSupportBox(below));
    }
    offset += bodies[i].pos.xyz - bodies[below].pos.xyz;
    incoming = id;
    i = below;
  }
  return REJECT;
}

@compute @workgroup_size(64)
fn gravityWarmStart(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || params.gravity == 0.0 || !bodyEnabled(i) || bodies[i].size.w <= 0.0) { return; }
  let up = -sign(params.gravity) * params.up.xyz;
  let mode = supportPath(i, up, PROBE);
  if (mode != REJECT) { _ = supportPath(i, up, mode); }
}
`;
