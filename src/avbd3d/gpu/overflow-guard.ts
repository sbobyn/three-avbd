// Contact-storage overflow guard (STE-3695): what a step does when its collision found more pairs,
// touching pairs or contact points than storage holds. Adaptive storage grows only from a counters
// readback, which lands between frames, so steps submitted before it lands would otherwise be
// solved with records missing (bodies sink into and fall through one another, silently).
//
//   'count': every overflowing step is counted in the counters buffer (C_OVERFLOW_STEPS), nothing
//            else changes (fixed storage: dropped and counted, never repaired).
//   'hold':  also holds the step: the bodies' and joints' records as the solve found them are
//            saved after collision and written back after the solve, so the step leaves them
//            where it found them (counted in C_HELD_STEPS). Steps go on holding until a readback
//            grows the storage; then the simulation resumes from where it stopped.
//
// Its own module and bind group (counters, bodies, joints, and the two saved copies: five storage
// bindings), dispatched between the existing stages: no built-in module's text changes. A step
// that does not overflow costs one single-thread dispatch and, holding, two early-exit passes over
// the bodies and two over the joints.

import { C_OVERFLOW, COUNTER_WORDS } from '../../core/gpu-layout.ts';
import { BODY_FLOATS, C_HELD_STEPS, C_OVERFLOW_STEPS, C_STEP_HELD, JOINT_FLOATS } from './layout.ts';

export type OverflowGuardMode = 'count' | 'hold';

const WG = 64;

function guardWGSL(hold: boolean): string {
  const counters = `@group(0) @binding(0) var<storage, read_write> counters: array<atomic<u32>, ${COUNTER_WORDS}>;`;
  const latch = `
// One thread after collision: count an overflowing step (and whether it is held)
@compute @workgroup_size(1)
fn latch() {
  let overflow = atomicLoad(&counters[${C_OVERFLOW}u]);
  atomicStore(&counters[${C_STEP_HELD}u], 0u);
  if (overflow == 0u) { return; }
  atomicAdd(&counters[${C_OVERFLOW_STEPS}u], 1u);
}
`;
  if (!hold) return counters + latch;
  return `${counters}
@group(0) @binding(1) var<storage, read_write> bodies: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> joints: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> heldBodies: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> heldJoints: array<vec4u>;
const BODY_VEC4S = ${BODY_FLOATS / 4}u;
const JOINT_VEC4S = ${JOINT_FLOATS / 4}u;
${latch}
@compute @workgroup_size(1)
fn latchHold() {
  let overflow = atomicLoad(&counters[${C_OVERFLOW}u]);
  atomicStore(&counters[${C_STEP_HELD}u], select(0u, 1u, overflow != 0u));
  if (overflow == 0u) { return; }
  atomicAdd(&counters[${C_OVERFLOW_STEPS}u], 1u);
  atomicAdd(&counters[${C_HELD_STEPS}u], 1u);
}

fn holding() -> bool { return atomicLoad(&counters[${C_STEP_HELD}u]) != 0u; }

@compute @workgroup_size(${WG})
fn saveBodies(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= min(arrayLength(&bodies), arrayLength(&heldBodies)) / BODY_VEC4S) { return; }
  for (var k = 0u; k < BODY_VEC4S; k++) { heldBodies[gid.x * BODY_VEC4S + k] = bodies[gid.x * BODY_VEC4S + k]; }
}

@compute @workgroup_size(${WG})
fn saveJoints(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= min(arrayLength(&joints), arrayLength(&heldJoints)) / JOINT_VEC4S) { return; }
  for (var k = 0u; k < JOINT_VEC4S; k++) { heldJoints[gid.x * JOINT_VEC4S + k] = joints[gid.x * JOINT_VEC4S + k]; }
}

@compute @workgroup_size(${WG})
fn restoreBodies(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= min(arrayLength(&bodies), arrayLength(&heldBodies)) / BODY_VEC4S) { return; }
  for (var k = 0u; k < BODY_VEC4S; k++) { bodies[gid.x * BODY_VEC4S + k] = heldBodies[gid.x * BODY_VEC4S + k]; }
}

@compute @workgroup_size(${WG})
fn restoreJoints(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= min(arrayLength(&joints), arrayLength(&heldJoints)) / JOINT_VEC4S) { return; }
  for (var k = 0u; k < JOINT_VEC4S; k++) { joints[gid.x * JOINT_VEC4S + k] = heldJoints[gid.x * JOINT_VEC4S + k]; }
}
`;
}

/** The guard's pipelines, bind group and (holding) saved copies; GpuSolver3D owns one per mode. */
export class OverflowGuard3D {
  readonly mode: OverflowGuardMode;
  private readonly device: GPUDevice;
  private readonly layout: GPUBindGroupLayout;
  private readonly pipes: Record<string, GPUComputePipeline> = {};
  private group: GPUBindGroup | null = null;
  private heldBodies: GPUBuffer | null = null;
  private heldJoints: GPUBuffer | null = null;
  private bound: readonly GPUBuffer[] = [];

  constructor(device: GPUDevice, mode: OverflowGuardMode) {
    this.device = device;
    this.mode = mode;
    const hold = mode === 'hold';
    this.layout = device.createBindGroupLayout({
      label: `overflow guard (${mode})`,
      entries: Array.from({ length: hold ? 5 : 1 }, (_, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' as const } })),
    });
    const module = device.createShaderModule({ label: `overflow guard (${mode})`, code: guardWGSL(hold) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const entries = hold ? ['latch', 'latchHold', 'saveBodies', 'saveJoints', 'restoreBodies', 'restoreJoints'] : ['latch'];
    for (const entryPoint of entries) this.pipes[entryPoint] = device.createComputePipeline({ label: `overflow guard ${entryPoint}`, layout, compute: { module, entryPoint } });
  }

  /** Bytes of the saved copies (holding: one body record a body slot, one joint record a joint slot). */
  get bytes(): number {
    return (this.heldBodies?.size ?? 0) + (this.heldJoints?.size ?? 0);
  }

  /** (Re)bind after the joint buffer was replaced; holding, the saved copies follow the buffers' sizes. */
  bind(counters: GPUBuffer, bodies: GPUBuffer, joints: GPUBuffer): void {
    const buffers = this.mode === 'hold' ? [counters, bodies, joints] : [counters];
    if (this.group && buffers.every((b, i) => b === this.bound[i])) return;
    if (this.mode === 'hold') {
      const copy = (old: GPUBuffer | null, size: number, label: string) => {
        if (old && old.size >= size) return old;
        old?.destroy();
        return this.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE });
      };
      this.heldBodies = copy(this.heldBodies, bodies.size, 'overflow guard: held bodies');
      this.heldJoints = copy(this.heldJoints, joints.size, 'overflow guard: held joints');
      buffers.push(this.heldBodies, this.heldJoints);
    }
    this.bound = buffers.slice(0, this.mode === 'hold' ? 3 : 1);
    this.group = this.device.createBindGroup({
      label: `overflow guard (${this.mode})`,
      layout: this.layout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  /**
   * After collision: count the step if it overflowed and, when `hold`, save the bodies' (slots below
   * `bodySlots`) and joints' (below `jointSlots`) records if it did.
   */
  encodeLatch(pass: GPUComputePassEncoder, hold: boolean, bodySlots: number, jointSlots: number): void {
    pass.setBindGroup(0, this.group!);
    if (!hold || this.mode !== 'hold') {
      pass.setPipeline(this.pipes.latch);
      pass.dispatchWorkgroups(1);
      return;
    }
    pass.setPipeline(this.pipes.latchHold);
    pass.dispatchWorkgroups(1);
    this.run(pass, 'saveBodies', bodySlots);
    this.run(pass, 'saveJoints', jointSlots);
  }

  /** After the solve, holding: write the saved records back if the step overflowed. */
  encodeRestore(pass: GPUComputePassEncoder, bodySlots: number, jointSlots: number): void {
    pass.setBindGroup(0, this.group!);
    this.run(pass, 'restoreBodies', bodySlots);
    this.run(pass, 'restoreJoints', jointSlots);
  }

  private run(pass: GPUComputePassEncoder, name: string, slots: number): void {
    const x = Math.ceil(slots / WG);
    if (x <= 0) return;
    pass.setPipeline(this.pipes[name]);
    pass.dispatchWorkgroups(x);
  }

  destroy(): void {
    this.heldBodies?.destroy();
    this.heldJoints?.destroy();
    this.heldBodies = this.heldJoints = null;
    this.group = null;
  }
}
