// STE-4516. For a resting, unbranched column the normal force and the two
// moments of each support patch are known before the first primal update.
// STE-4517 uses the same pass to initialize the reactions of ball joints.
// Only the top leaf can reach a patch from above. Every intermediate body
// must have exactly the incoming and one outgoing edge. Two paths can meet
// at a fixed base but can never write the same row. Validate the entire path
// before touching any point, even when a branch is several levels below.
import { rigidMarginHelper } from './wgsl-rigid-margin.ts';
import { SHAPE_BOX, SHAPE_PARTICLE } from './layout.ts';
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
  return atRestForGravity(i);
}

fn atRestForGravity(i: u32) -> bool {
  if (bodies[i].size.w == 0.0) {
    return all(bodies[i].vel.xyz == vec3f(0.0)) && all(bodies[i].angVel.xyz == vec3f(0.0));
  }
  let speed = length(bodies[i].vel.xyz) + length(bodies[i].angVel.xyz) * bodies[i].moment.w;
  return speed <= min(REST_SPEED, 1e-6 * bodies[i].moment.w / params.dt);
}
`;

/** A moving joint may still carry tension from a formerly suspended load.
 * Carry the last supported mass in c0Lin.w, with a negative sign.
 * The positive, one-step holdYield flag belongs to fixed joints only. */
export function gravityJointHistoryWGSL(code: string) {
  const error = '\n  joints[j].c0Lin = vec4f(jointLinC(k, a, b), ';
  const parts = code.split(error + '0.0);');
  if (parts.length !== 2) throw new Error('gravityJointHistoryWGSL: expected one joint error update');
  return parts.join(error + 'min(k.c0Lin.w, 0.0));');
}

/** A loose column starts at its inertial prediction as soon as the support is gone.
 * Only the integration module sees writable adjacency. The topology fill counters
 * are dead after sorting, cleared before the next step and never used by primal. */
export function gravityWarmStartWGSL(code: string, fraction?: number) {
  const edit = (from: string, to: string) => {
    const parts = code.split(from);
    if (parts.length !== 2) throw new Error(`gravityWarmStartWGSL: expected one ${from}`);
    code = parts.join(to);
  };
  edit('var<storage, read> adj: array<u32>;', 'var<storage, read_write> adj: array<u32>;');
  // Change only the initial guess, after the inertial target has been
  // computed with this body's own acceleration (also in the hi/lo variant).
  edit('  let g = params.gravity * aux.x;', '  var g = params.gravity * aux.x;');
  edit('  let atRest = ', `  let mark = adj[params.adjFillOffset + i];
  let released = (mark & FALLING) != 0u;
  if (released) {
    w = 1.0;
    if (mark != RELEASED) { g = params.gravity * bitcast<f32>(mark & ~FALLING); }
  }
  let atRest = !released && `);
  if (fraction === undefined) return code + RESTING_BOX + GRAVITY_WARM_START;
  const support = GRAVITY_WARM_START.replaceAll(' - params.contactMargin', ' - rigidMargin(mf.ids.x, mf.ids.y, params.contactMargin)');
  return code + RESTING_BOX + support + (code.includes('fn rigidMargin(') ? '' : rigidMarginHelper(fraction));
}

const GRAVITY_WARM_START = /* wgsl */ `
const PROBE = 0u;
const REJECT = 3u;
const SUPPORTED = 1u;
// A CSR fill count fits below the high bit. With it set, the other bits
// hold the nonnegative gravity scale of a free chain. A loose contact
// column (RELEASED) continues to use each box's own acceleration.
const FALLING = 0x80000000u;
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

const NO_ROW = 0xffffffffu;
const FREE_END = 0xfffffffeu;

// A leaf has a single constraint. At every subsequent body it must be
// possible to walk on exactly one more edge, or the path has ended.
fn pathRow(i: u32, incoming: u32) -> u32 {
  let first = adj[i];
  let degree = adj[i + 1u] - first;
  if (degree == 1u) {
    let id = adj[params.adjListOffset + first];
    if (incoming == NO_ROW) { return id; }
    return select(NO_ROW, FREE_END, id == incoming);
  }
  if (degree != 2u || incoming == NO_ROW) { return NO_ROW; }
  let a = adj[params.adjListOffset + first];
  let b = adj[params.adjListOffset + first + 1u];
  if (a != incoming && b != incoming) { return NO_ROW; }
  return select(a, b, a == incoming);
}

fn supportPath(leaf: u32, up: vec3f, mode: u32) -> u32 {
  var i = leaf;
  var incoming = NO_ROW;
  var weight = 0.0;
  var offset = vec3f(0.0);
  for (var level = 0u; level < 64u; level++) {
    let own = bodies[i].size.w * (abs(params.gravity) * bodyAux[i].x);
    if (!(own > 0.0) || !restingSupportBox(i)) { return REJECT; }
    let id = pathRow(i, incoming);
    if (id == FREE_END) {
      if (mode == RELEASED) { adj[params.adjFillOffset + i] = RELEASED; }
      return RELEASED;
    }
    if (id == NO_ROW || id < params.jointCount || id - params.jointCount >= arrayLength(&manifolds)) { return REJECT; }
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

// STE-4517. Resolve ownership using only the topology, poses and velocities.
// A path ending at a fixed body or the world has just one dynamic leaf.
// A loose path has two: choose one by index *before* reading any joint that
// its peer might write. A moving path can shed a previously seeded load,
// but cannot start a new one. A branch or another joint type rules it out.
struct Suspension { falling: u32, scales: vec2f, resting: bool }
const INVALID_CHAIN = Suspension(NO_ROW, vec2f(0.0), false);
fn suspension(leaf: u32, up: vec3f) -> Suspension {
  var i = leaf;
  var incoming = NO_ROW;
  var falling = 0u;
  var total = 0.0;
  var scales = vec2f(0.0);
  var resting = true;
  for (var level = 0u; level < 64u; level++) {
    resting = resting && atRestForGravity(i);
    if (bodyAux[i].x < 0.0 || bodies[i].angVel.w == ${SHAPE_PARTICLE}.0 ||
        bodies[i].angVel.w == SHAPE_SAIL) { return INVALID_CHAIN; }
    // Average separately on either side of a restored contact. Both
    // pieces may be free. The incremental mean keeps equal scales exact.
    let own = bodies[i].size.w;
    if (own > BIG - total) { return INVALID_CHAIN; }
    total += own;
    let side = select(0u, 1u, falling > 0u);
    scales[side] += (bodyAux[i].x - scales[side]) * (own / total);
    let id = pathRow(i, incoming);
    if (id == NO_ROW) { return INVALID_CHAIN; }
    if (id == FREE_END) {
      // Gravity gives a contact a unique traversal direction. With no
      // gravity, use the same index rule as a joint-only free path.
      let owner = leaf < i || (falling > 0u && params.gravity != 0.0);
      return Suspension(select(NO_ROW, level + 1u, owner), scales, resting);
    }
    var parent: i32;
    if (id < params.jointCount) {
      let ends = info[id];
      if (ends.x != T_JOINT || ends.w != 0) { return INVALID_CHAIN; }
      parent = select(ends.y, ends.z, ends.y == i32(i));
      if (parent < 0) { return Suspension(falling, scales, resting); }
    } else {
      // A cut can restore collision between touching links immediately.
      // A reaction from above cannot carry the lower piece. Leave the
      // contact to the ordinary solve, with the lower piece in free fall.
      if (falling != 0u || id - params.jointCount >= arrayLength(&manifolds)) { return INVALID_CHAIN; }
      let mf = manifolds[id - params.jointCount];
      let isA = mf.ids.x == i;
      let normal = select(-mf.geo.xyz, mf.geo.xyz, isA);
      // Only the lower end can traverse the contact, even in motion.
      // A tilted contact can drop an old load but cannot seed a new one.
      if (params.gravity != 0.0) {
        if (dot(normal, up) >= 0.0) { return INVALID_CHAIN; }
        resting = resting && length(normal + up) <= 1e-5;
      }
      total = 0.0;
      parent = i32(select(mf.ids.x, mf.ids.y, isA));
      falling = level + 1u;
    }
    if (!bodyEnabled(u32(parent))) { return INVALID_CHAIN; }
    // A cut at the payload can leave its only incident edge a contact.
    // Require a joint immediately above it. Pure contact paths belong to
    // supportPath, which may be writing the points from the other end.
    if (level == 0u && falling == 1u &&
        (bodies[parent].size.w == 0.0 || pathRow(u32(parent), id) >= params.jointCount)) { return INVALID_CHAIN; }
    if (bodies[parent].size.w == 0.0) {
      return Suspension(falling, scales, resting && atRestForGravity(u32(parent)));
    }
    incoming = id;
    i = u32(parent);
  }
  return INVALID_CHAIN;
}

// Accumulate loads from the free end. Each ball socket can exert a force
// but no torque: the line through the joint along gravity must contain
// the supported centre of mass. Validate every row before writing any.
fn hangingPath(leaf: u32, up: vec3f, path: Suspension, apply: bool) -> bool {
  var i = leaf;
  var incoming = NO_ROW;
  var mass = 0.0;
  var moment = vec3f(0.0);
  var loadSum = 0.0;
  var freeScale = path.scales.x;
  for (var level = 0u; level < 64u; level++) {
    let id = pathRow(i, incoming);
    let free = level < path.falling;
    let tolerance = 1e-6 * bodies[i].moment.w;
    // At the last centre of a free piece no reaction can balance a torque.
    if (path.resting && id >= params.jointCount && length(cross(moment, up)) > loadSum * tolerance) { return false; }
    if (free && apply && path.resting) { adj[params.adjFillOffset + i] = FALLING | bitcast<u32>(freeScale); }
    if (id == FREE_END) { return true; }
    var parent: i32;
    if (id < params.jointCount) {
      let ends = info[id];
      let isA = ends.y == i32(i);
      parent = select(ends.y, ends.z, isA);
      let k = joints[id];
      if (k.penLin.w < HARD || k.penAng.w != 0.0 || abs(k.lamLin.w) < BIG ||
          k.rA.w != 0.0 || (path.resting && length(k.c0Lin.xyz) > tolerance)) { return false; }
      // In free fall the joint carries only the difference from the
      // common acceleration. Signed first moments also cover zero net load.
      let scale = bodyAux[i].x - select(0.0, freeScale, free);
      // Each acceleration can fit in f32 even when the combined force cannot.
      if (abs(scale) > 1.0 && bodies[i].size.w > BIG / abs(scale)) { return false; }
      let own = bodies[i].size.w * scale;
      if (abs(own) > BIG - loadSum) { return false; }
      mass += own;
      if (abs(params.gravity) > 1.0 && abs(mass) > BIG / abs(params.gravity)) { return false; }
      loadSum += abs(own);
      let arm = qrotate(bodies[i].rot, select(k.rB.xyz, k.rA.xyz, isA));
      if (path.resting && length(cross(mass * arm - moment, up)) > loadSum * tolerance) { return false; }
      let left = select(mass, 0.0, free || params.gravity == 0.0);
      let lighter = left < -k.c0Lin.w;
      if (apply && (path.resting || lighter)) {
        let dt2 = params.dt * params.dt;
        var pen = k.penLin.xyz;
        if (lighter) {
          // Retire the old penalty too. Otherwise even a later impulse
          // sees the stiffness of a payload that is no longer there.
          let cap = clamp(max(left, select(0.0, bodies[i].size.w, free)) / dt2, PENALTY_MIN, PENALTY_MAX);
          pen = min(pen, vec3f(cap));
        }
        if (path.resting) {
          // jointLinC is anchor A minus anchor B, so lambda acts on B.
          let weight = mass * abs(params.gravity);
          joints[id].lamLin = vec4f(up * select(weight, -weight, isA), k.lamLin.w);
          pen = max(pen, abs(up) * min(abs(mass) / dt2, PENALTY_MAX));
        } else {
          // In motion keep the direction of the last force and shed
          // only the lost share of a load we previously seeded.
          joints[id].lamLin = vec4f(k.lamLin.xyz * (left / -k.c0Lin.w), k.lamLin.w);
        }
        joints[id].penLin = vec4f(pen, k.penLin.w);
        joints[id].c0Lin.w = -left;
      }
      if (parent < 0) { return true; }
      moment += mass * (bodies[i].pos.xyz - bodies[parent].pos.xyz);
    } else {
      let mf = manifolds[id - params.jointCount];
      let count = pairCount(mf);
      if (count == 0u || mf.ids.z + count > params.contactCapacity) { return false; }
      for (var j = 0u; j < count; j++) {
        let point = contacts[mf.ids.z + j];
        if ((point.key & ${STANDARD_SENSOR_BIT}u) != 0u) { return false; }
        if (path.resting && (point.lam.x != 0.0 ||
            abs(point.c0x - params.contactMargin) > 1e-6 * bodies[i].moment.w)) { return false; }
      }
      parent = i32(select(mf.ids.x, mf.ids.y, mf.ids.x == i));
      freeScale = path.scales.y;
      mass = 0.0;
      moment = vec3f(0.0);
      loadSum = 0.0;
    }
    if (bodies[parent].size.w == 0.0) { return true; }
    incoming = id;
    i = u32(parent);
  }
  return false;
}

@compute @workgroup_size(64)
fn gravityWarmStart(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i) || bodies[i].size.w <= 0.0) { return; }
  if (adj[i + 1u] - adj[i] != 1u) { return; }
  let up = -sign(params.gravity) * params.up.xyz;
  if (params.gravity != 0.0 && adj[params.adjListOffset + adj[i]] >= params.jointCount) {
    let mode = supportPath(i, up, PROBE);
    if (mode != REJECT) {
      _ = supportPath(i, up, mode);
      return;
    }
  }
  if (params.jointCount == 0u) { return; }
  let path = suspension(i, up);
  if (path.falling != NO_ROW && hangingPath(i, up, path, false)) {
    _ = hangingPath(i, up, path, true);
  }
}
`;
