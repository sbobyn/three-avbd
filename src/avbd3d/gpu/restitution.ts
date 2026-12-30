// STE-3329. The reference's end-of-step impact solve, on an independent layout.
// Every round first chooses one approaching pair per dynamic body, then only
// mutual choices write. A fixed floor may be shared by any number of pairs.
import { IMPACT_ROUNDS, IMPACT_SPEED, type RestitutionCombine } from '../ref/restitution.ts';
import { BODY_LIFECYCLE_WGSL, PRELUDE_3D } from './layout.ts';
import type { SolveStorage } from './solve-stage.ts';

export function restitutionWGSL(rule: RestitutionCombine): string {
  const combine = { average: '0.5 * (a + b)', min: 'min(a, b)', max: 'max(a, b)', multiply: 'a * b' }[rule];
  return /* wgsl */ `${PRELUDE_3D}
struct Motion { v: vec3f, w: vec3f }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(3) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(4) var<storage, read> adj: array<u32>;
@group(0) @binding(5) var<storage, read> aux: array<vec4f>;
@group(0) @binding(6) var<storage, read> coefficients: array<f32>;
@group(0) @binding(7) var<storage, read_write> motion: array<Motion>;
@group(0) @binding(8) var<storage, read_write> choice: array<u32>;
${BODY_LIFECYCLE_WGSL}

fn restitution(a: f32, b: f32) -> f32 { return ${combine}; }

@compute @workgroup_size(64)
fn incomingMotion(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount) { return; }
  motion[i] = Motion(bodies[i].vel.xyz, bodies[i].angVel.xyz);
}

struct Patch { ra: vec3f, rb: vec3f, gap: f32, count: f32 }
fn loadedPatch(m: Manifold) -> Patch {
  var p: Patch;
  let end = min(m.ids.z + pairCount(m), params.contactCapacity);
  for (var c = m.ids.z; c < end; c++) {
    let k = contacts[c];
    if (k.lam.x < 0.0) {
      p.ra += k.rA;
      p.rb += k.rB;
      p.gap += k.c0x - params.contactMargin;
      p.count += 1.0;
    }
  }
  let scale = 1.0 / max(p.count, 1.0);
  return Patch(p.ra * scale, p.rb * scale, p.gap * scale, p.count);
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
  choice[i] = best;
}

struct End { j: vec3f, spin: vec3f, inv: f32, weight: f32, g: f32 }
fn endpoint(i: u32, n: vec3f, r: vec3f) -> End {
  var x: End;
  if (bodies[i].size.w > 0.0) {
    x.j = arm(i, n, r);
    x.spin = x.j / bodies[i].moment.xyz;
    x.inv = 1.0 / bodies[i].size.w;
    x.weight = x.inv + dot(x.j, x.spin);
    x.g = dot(params.up.xyz, n) * params.gravity * aux[i].x;
  }
  return x;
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
  let v = bodies[i].vel;
  let w = bodies[i].angVel;
  let delta = (speed(i, n, x.j) + x.g * params.dt - dot(v.xyz, n) - dot(w.xyz, x.j)) / x.weight;
  bodies[i].vel = vec4f(v.xyz + n * (x.inv * delta), v.w);
  bodies[i].angVel = vec4f(w.xyz + x.spin * delta, w.w);
  if (central) {
    let pos = bodies[i].pos;
    let shift = travel + dot(n, bodies[i].initialPos.xyz - pos.xyz);
    bodies[i].pos = vec4f(pos.xyz + n * shift, pos.w);
  }
}

@compute @workgroup_size(64)
fn applyImpact(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || choice[i] >= params.manifoldCapacity) { return; }
  let m = manifolds[choice[i]];
  let a = m.ids.x;
  let b = m.ids.y;
  // A owns the pair unless fixed. The other endpoint must agree unless fixed.
  if (bodies[a].size.w > 0.0 && i != a) { return; }
  if (bodies[b].size.w > 0.0 && choice[b] != choice[i]) { return; }
  let p = loadedPatch(m);
  let n = m.geo.xyz;
  let A = endpoint(a, n, p.ra);
  let B = endpoint(b, -n, p.rb);
  let central = A.weight == A.inv && B.weight == B.inv && (A.inv == 0.0 || B.inv == 0.0);
  let g = A.g + B.g;
  let u = approach(m, p);
  let dt = params.dt;
  var t = 0.0;
  if (central) { t = clamp(2.0 * p.gap / (u + sqrt(max(0.0, u*u - 2.0*g*p.gap))), -dt, dt); }
  let e = restitution(coefficients[a], coefficients[b]);
  let impulse = (1.0 + e) * (u - g*t) / (A.weight + B.weight);
  let travel = -p.gap + e * (u - g*t) * (dt-t) + 0.5 * g * (dt-t) * (dt-t);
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

  constructor(device: GPUDevice, capacity: number, rule: RestitutionCombine) {
    this.device = device;
    const module = device.createShaderModule({ code: restitutionWGSL(rule) });
    this.layout = device.createBindGroupLayout({ entries: Array.from({ length: 9 }, (_, binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE,
      buffer: { type: binding === 0 ? 'uniform' : [1, 2, 7, 8].includes(binding) ? 'storage' : 'read-only-storage' },
    })) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipes = ['incomingMotion', 'chooseImpact', 'applyImpact', 'ballisticDrift'].map(entryPoint =>
      device.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } }));
    this.buffers = [4, 32, 4].map(stride => device.createBuffer({ size: capacity * stride, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  }

  get active(): boolean { return this.live.size > 0; }

  write(first: number, coefficients: Float32Array<ArrayBuffer>): void {
    coefficients.forEach((e, i) => e > 0 ? this.live.add(first + i) : this.live.delete(first + i));
    this.device.queue.writeBuffer(this.buffers[0], first * 4, coefficients);
  }

  bind(s: SolveStorage, contacts: GPUBuffer[], manifolds: GPUBuffer[]): void {
    this.groups = contacts.map((points, i) => this.device.createBindGroup({
      layout: this.layout,
      entries: [s.paramsBuffer, s.bodyBuffer, points, manifolds[i], s.adjBuffer!, s.auxBuffer, ...this.buffers]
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
