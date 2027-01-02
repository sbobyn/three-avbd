// STE-3329. The reference's end-of-step impact solve, on an independent layout.
// Every round first chooses one approaching pair per dynamic body, then only
// mutual choices write. A fixed floor may be shared by any number of pairs.
import { CCD_IMPACT_BIT } from './wgsl-ccd.ts';
import { ROTATION_IMPACT_MASK } from './wgsl-ccd-rotation.ts';
import { rigidMarginHelper } from './wgsl-rigid-margin.ts';
import { IMPACT_ROUNDS, IMPACT_SPEED, type RestitutionCombine } from '../ref/restitution.ts';
import { STANDARD_SENSOR_BIT } from './sensor-preparation.ts';
import { BODY_LIFECYCLE_WGSL, PRELUDE_3D, SHAPE_BOX } from './layout.ts';
import { S_SLEEPING, sleepArrays } from './sleeping.ts';
import type { SolveStorage } from './solve-stage.ts';
import { unitsWGSL, type WorldUnits } from './units.ts';

/**
 * `bodyFrame`: the moments are about each body's own axes (GpuSolverOptions.bodyFrameInertia), not the world's.
 * `sleepCapacity`: the bodies the solver's sleep state holds (GpuSolverOptions.sleep); 0 without sleep.
 */
export function restitutionWGSL(rule: RestitutionCombine, bodyFrame = false, sleepCapacity = 0, fraction?: number): string {
  const combine = { average: '0.5 * (a + b)', min: 'min(a, b)', max: 'max(a, b)', multiply: 'a * b' }[rule];
  return /* wgsl */ `${PRELUDE_3D}${fraction === undefined ? '' : rigidMarginHelper(fraction)}
// asleep: it stands as if fixed in this step and wakes in the next if an awake body touches it (sleeping.ts)
struct Motion { v: vec3f, choice: u32, w: vec3f, asleep: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(4) var<storage, read> adj: array<u32>;
@group(0) @binding(5) var<storage, read> aux: array<vec4f>;
@group(0) @binding(6) var<storage, read> coefficients: array<f32>;
@group(0) @binding(7) var<storage, read_write> motion: array<Motion>;
${sleepCapacity ? '@group(0) @binding(8) var<storage, read> sleep: array<u32>;' : ''}
${BODY_LIFECYCLE_WGSL}

fn restitution(a: f32, b: f32) -> f32 { return ${combine}; }

@compute @workgroup_size(64)
fn incomingMotion(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  motion[i] = Motion(bodies[i].vel.xyz, params.manifoldCapacity, bodies[i].angVel.xyz, ${sleepCapacity ? `sleep[${sleepArrays(sleepCapacity).state}u + i] & ${S_SLEEPING}u` : '0u'});
}

// An isolated sweep can reach the physical surface in the last fraction
// of a step without using up the resting margin. No compressive row yet.
// Check the solved shape distance so a speculative near miss cannot bounce.
fn headOn(a: u32, b: u32, n: vec3f) -> bool {
  let v = motion[a].v - motion[b].v;
  let lateral = cross(v, n);
  return dot(lateral, lateral) <= 1e-10 * dot(v, v);
}
fn lateSphereHit(m: Manifold, key: u32) -> bool {
  if ((key & ${STANDARD_SENSOR_BIT}u) != 0u || pairCount(m) != 1u) { return false; }
  let a = m.ids.x;
  let b = m.ids.y;
  let i = select(b, a, bodies[a].angVel.w == SHAPE_SPHERE && bodies[a].size.w > 0.0);
  let j = select(a, b, i == a);
  if (bodies[i].angVel.w != SHAPE_SPHERE || bodies[i].size.w <= 0.0 ||
      adj[i+1u] - adj[i] != 1u || !headOn(a, b, m.geo.xyz)) { return false; }
  let d = bodies[i].pos.xyz - bodies[j].pos.xyz;
  let r = bodies[i].size.x * 0.5;
  if (bodies[j].angVel.w == SHAPE_SPHERE) {
    if (bodies[j].size.w > 0.0 && adj[j+1u] - adj[j] != 1u) { return false; }
    let sum = r + bodies[j].size.x * 0.5;
    return dot(d, d) < sum * sum;
  }
  if (bodies[j].angVel.w != ${SHAPE_BOX}.0 || bodies[j].size.w > 0.0 || any(motion[j].w != vec3f(0.0))) { return false; }
  let local = qrotate(qconj(bodies[j].rot), d);
  let outside = max(abs(local) - bodies[j].size.xyz * 0.5, vec3f(0.0));
  return dot(outside, outside) < r * r;
}

struct Patch { ra: vec3f, rb: vec3f, gap: f32, count: f32, swept: bool }
fn loadedPatch(m: Manifold) -> Patch {
  var p: Patch;
  let margin = ${fraction === undefined ? 'params.contactMargin' : 'rigidMargin(m.ids.x, m.ids.y, params.contactMargin)'};
  let end = min(m.ids.z + pairCount(m), params.contactCapacity);
  for (var c = m.ids.z; c < end; c++) {
    let k = contacts[c];
    if (k.lam.x < 0.0 || (params.fineGrid.w > 0.0 && k.c0x * (1.0 - params.alpha) > margin && lateSphereHit(m, k.key))) {
      // Translational CCD scales only open rows. A rotational impact
      // scales every row, including an overlap at the start of the step.
      let turn = params.fineGrid.w > 0.0 && (k.key & ${ROTATION_IMPACT_MASK}u) == ${ROTATION_IMPACT_MASK}u;
      let unscaled = k.c0x * (1.0 - params.alpha);
      let swept = turn || (params.fineGrid.w > 0.0 && unscaled > margin);
      p.swept = p.swept || swept || (params.fineGrid.w > 0.0 && (k.key & ${CCD_IMPACT_BIT}u) != 0u);
      var gap = select(k.c0x, unscaled, swept) - margin;
      // As in turnArm / turnRoll, a sphere's material anchor is for
      // friction. Its normal impulse has zero torque and its support
      // projects one radius onto the normal even as that anchor rolls.
      if (turn && bodies[m.ids.x].angVel.w == SHAPE_SPHERE) {
        gap += dot(-m.geo.xyz, qrotate(bodies[m.ids.x].initialRot, k.rA)) - k.c0y;
      } else { p.ra += k.rA; }
      if (turn && bodies[m.ids.y].angVel.w == SHAPE_SPHERE) {
        gap += dot(m.geo.xyz, qrotate(bodies[m.ids.y].initialRot, k.rB)) - k.c0z;
      } else { p.rb += k.rB; }
      p.gap += gap;
      p.count += 1.0;
    }
  }
  let scale = 1.0 / max(p.count, 1.0);
  return Patch(p.ra * scale, p.rb * scale, p.gap * scale, p.count, p.swept);
}

fn arm(i: u32, n: vec3f, r: vec3f) -> vec3f {
  return cross(qrotate(bodies[i].initialRot, r), n);
}
fn speed(i: u32, n: vec3f, j: vec3f) -> f32 {
  return dot(motion[i].v, n) + dot(motion[i].w, j);
}
fn approach(m: Manifold, p: Patch) -> f32 {
  let n = m.geo.xyz;
  return speed(m.ids.y, n, arm(m.ids.y, n, p.rb)) - speed(m.ids.x, n, arm(m.ids.x, n, p.ra));
}

@compute @workgroup_size(64)
fn chooseImpact(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  var best = params.manifoldCapacity;
  if (bodyEnabled(i) && bodies[i].size.w > 0.0 && bodies[i].angVel.w != -1.0) {
    for (var k = adj[i]; k < adj[i + 1u]; k++) {
      let id = adj[params.adjListOffset + k];
      if (id < params.jointCount) { continue; }
      let index = id - params.jointCount;
      if (index >= best) { continue; }
      let m = manifolds[index];
      let a = m.ids.x;
      let b = m.ids.y;
      if (!bodyEnabled(a) || !bodyEnabled(b) || bodies[a].angVel.w == -1.0 || bodies[b].angVel.w == -1.0) { continue; }
      if (restitution(coefficients[a], coefficients[b]) <= 0.0) { continue; }
      let p = loadedPatch(m);
      if (p.count > 0.0 && approach(m, p) > ${IMPACT_SPEED}.0) { best = index; }
    }
  }
  motion[i].choice = best;
}

struct End { j: vec3f, spin: vec3f, inv: f32, weight: f32, g: f32 }
fn endpoint(i: u32, n: vec3f, r: vec3f) -> End {
  var x: End;
  if (bodies[i].size.w > 0.0) {
    x.j = arm(i, n, r);
    x.spin = x.j / bodies[i].moment.xyz;${bodyFrame ? `
    let I = bodies[i].moment.xyz;
    let q = bodies[i].initialRot;
    if (I.x != I.y || I.y != I.z) { x.spin = qrotate(q, qrotate(qconj(q), x.j) / I); }` : ''}
    x.inv = 1.0 / bodies[i].size.w;
    x.weight = x.inv + dot(x.j, x.spin);
    x.g = dot(params.up.xyz, n) * params.gravity * aux[i].x;
  }
  return x;
}

/// Twice the kinetic energy of the part of a motion that the contact normal does not see.
fn aside(i: u32, x: End, n: vec3f, v: vec3f, w: vec3f) -> f32 {
  let I = bodies[i].moment.xyz;
  let l = ${bodyFrame ? 'select(w, qrotate(qconj(bodies[i].initialRot), w), I.x != I.y || I.y != I.z)' : 'w'};
  let s = dot(v, n) + dot(w, x.j);
  return max(0.0, dot(v, v) / x.inv + dot(l * l, I) - s * s / x.weight);
}

fn pushImpact(m: Manifold, i: u32, x: End, n: vec3f, impulse: f32, central: bool, travel: f32) {
  if (x.inv == 0.0) { return; }
  // An isolated, central, normal impact cannot start a turn or a slide.
  // Even tiny f32 torque residuals from the four corners grow on repeated hits.
  let other = select(m.ids.x, m.ids.y, m.ids.x == i);
  if (central && adj[i+1u] - adj[i] == 1u && all(motion[i].w == vec3f(0.0)) &&
      all(motion[other].v == vec3f(0.0)) && all(motion[other].w == vec3f(0.0)) &&
      all(cross(motion[i].v, n) == vec3f(0.0)) && all(cross(params.up.xyz, n) == vec3f(0.0))) {
    motion[i].v += n * (x.inv * impulse);
    bodies[i].vel = vec4f(motion[i].v + n * (x.g * params.dt), bodies[i].vel.w);
    bodies[i].pos = vec4f(bodies[i].initialPos.xyz + n * travel, bodies[i].pos.w);
    bodies[i].rot = bodies[i].initialRot;
    bodies[i].angVel = vec4f(0.0, 0.0, 0.0, bodies[i].angVel.w);
    return;
  }
  motion[i].v += n * (x.inv * impulse);
  motion[i].w += x.spin * impulse;
  var v = bodies[i].vel;
  var w = bodies[i].angVel;
  if (adj[i+1u] - adj[i] == 1u && bodies[other].size.w <= 0.0 && motion[other].asleep == 0u && all(motion[other].v == vec3f(0.0)) && all(motion[other].w == vec3f(0.0))) {
    // Against one support that does not move, friction and the turn of the lever arm during the step may take energy
    // from the solver's response along the contact but never add to it
    let before = aside(i, x, n, motion[i].v + params.up.xyz * (params.gravity * aux[i].x * params.dt), motion[i].w);
    let after = aside(i, x, n, v.xyz, w.xyz);
    if (after > before) {
      let kept = sqrt(before / after);
      v = vec4f(v.xyz * kept, v.w);
      w = vec4f(w.xyz * kept, w.w);
    }
  }
  let delta = (speed(i, n, x.j) + x.g * params.dt - dot(v.xyz, n) - dot(w.xyz, x.j)) / x.weight;
  bodies[i].vel = vec4f(v.xyz + n * (x.inv * delta), v.w);
  bodies[i].angVel = vec4f(w.xyz + x.spin * delta, w.w);
  if (central) {
    let pos = bodies[i].pos;
    // The ballistic arc is relative to the plane. A kinematic support
    // has already moved from its initial pose during the primal solve.
    let planeMove = bodies[other].pos.xyz - bodies[other].initialPos.xyz;
    let shift = travel + dot(n, bodies[i].initialPos.xyz - pos.xyz + planeMove);
    bodies[i].pos = vec4f(pos.xyz + n * shift, pos.w);
  }
}

// For two free spheres neither body is the other's reference plane.
// Preserve each body's incoming drift and add only the normal displacement
// from the impulse over the time left after first touch.
fn sphereFlight(i: u32, x: End, n: vec3f, impulseTravel: f32) {
  let pos = bodies[i].pos;
  let drift = (dot(motion[i].v, n) + 0.5 * x.g * params.dt) * params.dt;
  let shift = drift + x.inv * impulseTravel + dot(n, bodies[i].initialPos.xyz - pos.xyz);
  bodies[i].pos = vec4f(pos.xyz + n * shift, pos.w);
}

@compute @workgroup_size(64)
fn applyImpact(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || motion[i].choice >= params.manifoldCapacity) { return; }
  let m = manifolds[motion[i].choice];
  let a = m.ids.x;
  let b = m.ids.y;
  // A owns the pair unless fixed. The other endpoint must agree unless fixed.
  if (bodies[a].size.w > 0.0 && i != a) { return; }
  if (bodies[b].size.w > 0.0 && motion[b].choice != motion[i].choice) { return; }
  let p = loadedPatch(m);
  let n = m.geo.xyz;
  let A = endpoint(a, n, p.ra);
  let B = endpoint(b, -n, p.rb);
  // The hit waits for a sleeping body: this step the other keeps the speed it came with, and the next, with both awake,
  // gives the impulse
  let waits = motion[a].asleep + motion[b].asleep != 0u;
  let central = !waits && A.weight == A.inv && B.weight == B.inv && (A.inv == 0.0 || B.inv == 0.0);
  let g = A.g + B.g;
  let u = approach(m, p);
  let dt = params.dt;
  var t = 0.0;
  // Restrict the flight reconstruction to an isolated, head-on swept
  // pair. A joint or any other neighbour needs the coupled solve's pose.
  let freePair = p.swept && !waits && A.inv > 0.0 && B.inv > 0.0 &&
    bodies[a].angVel.w == SHAPE_SPHERE && bodies[b].angVel.w == SHAPE_SPHERE &&
    adj[a+1u] - adj[a] == 1u && adj[b+1u] - adj[b] == 1u &&
    headOn(a, b, n);
  if (central || freePair) { t = clamp(2.0 * p.gap / (u + sqrt(max(0.0, u*u - 2.0*g*p.gap))), -dt, dt); }
  let e = restitution(coefficients[a], coefficients[b]);
  let impulse = select((1.0 + e) * (u - g*t) / (A.weight + B.weight), 0.0, waits);
  let travel = -p.gap + e * (u - g*t) * (dt-t) + 0.5 * g * (dt-t) * (dt-t);
  if (freePair) {
    sphereFlight(a, A, n, impulse * (dt-t));
    sphereFlight(b, B, -n, impulse * (dt-t));
  }
  pushImpact(m, a, A, n, impulse, central, travel);
  pushImpact(m, b, B, -n, impulse, central, travel);
  let end = min(m.ids.z + pairCount(m), params.contactCapacity);
  for (var c = m.ids.z; c < end; c++) {
    contacts[c].lam = vec3f(0.0);
    contacts[c].pen = vec3f(0.0);
    contacts[c].key &= ~STICK_BIT;
  }
}

@compute @workgroup_size(64)
fn ballisticDrift(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i) || coefficients[i] <= 0.0 || bodies[i].size.w <= 0.0 || adj[i] != adj[i+1u]) { return; }
  let pos = bodies[i].pos;
  bodies[i].pos = vec4f(pos.xyz - params.up.xyz * (0.5 * params.gravity * aux[i].x * params.dt * params.dt), pos.w);
}
`;
}

export class RestitutionStage {
  private readonly device: GPUDevice;
  private readonly layout: GPUBindGroupLayout;
  private readonly pipes: GPUComputePipeline[];
  private readonly buffers: GPUBuffer[];
  private groups: GPUBindGroup[] = [];
  private readonly live = new Set<number>();
  private readonly sleep: GPUBuffer | null;

  /** `sleep`: the sleep state (SleepStage3D.sleepBuffer) of a solver made with it. */
  constructor(device: GPUDevice, capacity: number, rule: RestitutionCombine, bodyFrame = false, sleep: GPUBuffer | null = null, units: WorldUnits | null = null, fraction?: number) {
    this.device = device;
    this.sleep = sleep;
    const module = device.createShaderModule({ code: unitsWGSL(restitutionWGSL(rule, bodyFrame, sleep ? capacity : 0, fraction), units) });
    this.layout = device.createBindGroupLayout({ entries: Array.from({ length: sleep ? 9 : 8 }, (_, binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE,
      buffer: { type: binding === 0 ? 'uniform' : [1, 2, 7].includes(binding) ? 'storage' : 'read-only-storage' },
    })) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipes = ['incomingMotion', 'chooseImpact', 'applyImpact', 'ballisticDrift'].map(entryPoint =>
      device.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } }));
    this.buffers = [4, 32].map(stride => device.createBuffer({ size: capacity * stride, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  }

  get active(): boolean { return this.live.size > 0; }

  write(first: number, coefficients: Float32Array<ArrayBuffer>): void {
    coefficients.forEach((e, i) => e > 0 ? this.live.add(first + i) : this.live.delete(first + i));
    this.device.queue.writeBuffer(this.buffers[0], first * 4, coefficients);
  }

  bind(s: SolveStorage, contacts: GPUBuffer[], manifolds: GPUBuffer[]): void {
    this.groups = contacts.map((points, i) => this.device.createBindGroup({
      layout: this.layout,
      entries: [s.paramsBuffer, s.bodyBuffer, points, manifolds[i], s.adjBuffer!, s.auxBuffer, ...this.buffers, ...(this.sleep ? [this.sleep] : [])]
        .map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
  }

  encode(pass: GPUComputePassEncoder, parity: number, count: number, before: boolean): void {
    pass.setBindGroup(0, this.groups[parity]);
    const dispatch = (k: number) => {
      pass.setPipeline(this.pipes[k]);
      pass.dispatchWorkgroups(Math.ceil(count / 64));
    };
    if (before) dispatch(0);
    else {
      for (let i = 0; i < IMPACT_ROUNDS; i++) { dispatch(1); dispatch(2); }
      dispatch(3);
    }
  }

  destroy(): void { for (const buffer of this.buffers) buffer.destroy(); }
}
