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
//   'rewind': (opt-in, 2026-12-04, STE-3729) holds as 'hold' does, and also gives back what a held
//            step leaves for the next one: each body's colour (saved after collision, before the
//            colouring that starts from it) and the contact half it wrote, which the next step reads
//            as last step's (last step's half is copied over it, and the contact and manifold counts
//            set back to its). Which records fit an overflowing step depends on thread timing, so
//            under 'hold' a run with a held step is not repeatable; under 'rewind' a held step
//            leaves the state as it found it, and the run is (docs/FINDINGS.md 2026-12-04 "Two
//            chaotic tests made deterministic"). Not with sleep (its parked contacts are not
//            rewound). On a readback that follows a held step the host adapts no colours, and
//            sizes storage only from counts no thread timing chose (GpuSolver3D.readCounters).
//
// Its own module and bind group (counters, bodies, joints, and the two saved copies: five storage
// bindings), dispatched between the existing stages: no built-in module's text changes. A step
// that does not overflow costs one single-thread dispatch and, holding, two early-exit passes over
// the bodies and two over the joints; rewinding, two more over the bodies (colours) and two
// indirect dispatches of no workgroups (the contact halves).

import { C_CLASHES, C_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PREV_CONTACTS, COUNTER_WORDS } from '../../core/gpu-layout.ts';
import { BODY_FLOATS, C_HELD_STEPS, C_MANIFOLDS, C_OVERFLOW_STEPS, C_PREV_MANIFOLDS, C_STEP_HELD, CONTACT_WORDS, JOINT_FLOATS, MANIFOLD_WORDS } from './layout.ts';

export type OverflowGuardMode = 'count' | 'hold' | 'rewind';

const WG = 64;

function guardWGSL(hold: boolean, rewind = false): string {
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
@group(0) @binding(4) var<storage, read_write> heldJoints: array<vec4u>;${rewind ? `
@group(0) @binding(5) var<storage, read_write> colors: array<u32>;
@group(0) @binding(6) var<storage, read_write> heldColors: array<u32>;
// Indirect workgroups of the contact rewind: manifolds, then contacts (none unless held)
@group(0) @binding(7) var<storage, read_write> rewindArgs: array<u32, 6>;` : ''}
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
${rewind ? `
// latchHold, and the contact rewind's workgroups: last step's records (C_PREV_*), held steps only
@compute @workgroup_size(1)
fn latchRewind() {
  let overflow = atomicLoad(&counters[${C_OVERFLOW}u]);
  atomicStore(&counters[${C_STEP_HELD}u], select(0u, 1u, overflow != 0u));
  let m = select(0u, atomicLoad(&counters[${C_PREV_MANIFOLDS}u]), overflow != 0u);
  let c = select(0u, atomicLoad(&counters[${C_PREV_CONTACTS}u]), overflow != 0u);
  rewindArgs[0] = (m + ${WG - 1}u) / ${WG}u; rewindArgs[1] = 1u; rewindArgs[2] = 1u;
  rewindArgs[3] = (c + ${WG - 1}u) / ${WG}u; rewindArgs[4] = 1u; rewindArgs[5] = 1u;
  if (overflow == 0u) { return; }
  atomicAdd(&counters[${C_OVERFLOW_STEPS}u], 1u);
  atomicAdd(&counters[${C_HELD_STEPS}u], 1u);
}
` : ''}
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

${rewind ? `@compute @workgroup_size(${WG})
fn saveColors(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= arrayLength(&heldColors)) { return; }
  heldColors[gid.x] = colors[gid.x];
}

@compute @workgroup_size(${WG})
fn restoreColors(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= arrayLength(&heldColors)) { return; }
  colors[gid.x] = heldColors[gid.x];
}

` : ''}@compute @workgroup_size(${WG})
fn restoreJoints(@builtin(global_invocation_id) gid: vec3u) {
  if (!holding() || gid.x >= min(arrayLength(&joints), arrayLength(&heldJoints)) / JOINT_VEC4S) { return; }
  for (var k = 0u; k < JOINT_VEC4S; k++) { joints[gid.x * JOINT_VEC4S + k] = heldJoints[gid.x * JOINT_VEC4S + k]; }
}
`;
}

/**
 * The contact rewind (one bind group per contact parity): last step's manifolds and contacts copied
 * over the halves a held step wrote, then the counts set back, so the next step reads last step's
 * as its own previous ones. Dispatched indirectly (latchRewind's workgroups: none unless held).
 */
function rewindContactsWGSL(): string {
  return `@group(0) @binding(0) var<storage, read_write> counters: array<atomic<u32>, ${COUNTER_WORDS}>;
@group(0) @binding(1) var<storage, read_write> contacts: array<u32>;
@group(0) @binding(2) var<storage, read> prevContacts: array<u32>;
@group(0) @binding(3) var<storage, read_write> manifolds: array<u32>;
@group(0) @binding(4) var<storage, read> prevManifolds: array<u32>;

@compute @workgroup_size(${WG})
fn rewindManifolds(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= atomicLoad(&counters[${C_PREV_MANIFOLDS}u])) { return; }
  for (var k = 0u; k < ${MANIFOLD_WORDS}u; k++) { manifolds[gid.x * ${MANIFOLD_WORDS}u + k] = prevManifolds[gid.x * ${MANIFOLD_WORDS}u + k]; }
}

@compute @workgroup_size(${WG})
fn rewindContacts(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= atomicLoad(&counters[${C_PREV_CONTACTS}u])) { return; }
  for (var k = 0u; k < ${CONTACT_WORDS}u; k++) { contacts[gid.x * ${CONTACT_WORDS}u + k] = prevContacts[gid.x * ${CONTACT_WORDS}u + k]; }
}

// After the copies: the next step takes these counts as last step's (beginFrame). What this step
// found goes to C_CLASHES and C_NUM_COLORS, which beginFrame resets before anything reads them: the
// host's readback takes it from there as storage demand (GpuSolver3D.readCounters)
@compute @workgroup_size(1)
fn rewindCounts() {
  if (atomicLoad(&counters[${C_STEP_HELD}u]) == 0u) { return; }
  atomicStore(&counters[${C_CLASHES}u], atomicLoad(&counters[${C_MANIFOLDS}u]));
  atomicStore(&counters[${C_NUM_COLORS}u], atomicLoad(&counters[${C_CONTACTS}u]));
  atomicStore(&counters[${C_MANIFOLDS}u], atomicLoad(&counters[${C_PREV_MANIFOLDS}u]));
  atomicStore(&counters[${C_CONTACTS}u], atomicLoad(&counters[${C_PREV_CONTACTS}u]));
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
  // Rewinding: the saved colours, the contact rewind's indirect workgroups, its layout and a group per parity
  private heldColors: GPUBuffer | null = null;
  private rewindArgs: GPUBuffer | null = null;
  private readonly rewindLayout: GPUBindGroupLayout | null = null;
  private rewindGroups: GPUBindGroup[] = [];

  constructor(device: GPUDevice, mode: OverflowGuardMode) {
    this.device = device;
    this.mode = mode;
    const rewind = mode === 'rewind';
    const hold = mode === 'hold' || rewind;
    this.layout = device.createBindGroupLayout({
      label: `overflow guard (${mode})`,
      entries: Array.from({ length: rewind ? 8 : hold ? 5 : 1 }, (_, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' as const } })),
    });
    const module = device.createShaderModule({ label: `overflow guard (${mode})`, code: guardWGSL(hold, rewind) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const entries = hold ? ['latch', 'latchHold', 'saveBodies', 'saveJoints', 'restoreBodies', 'restoreJoints'] : ['latch'];
    if (rewind) entries.push('latchRewind', 'saveColors', 'restoreColors');
    for (const entryPoint of entries) this.pipes[entryPoint] = device.createComputePipeline({ label: `overflow guard ${entryPoint}`, layout, compute: { module, entryPoint } });
    if (rewind) {
      this.rewindLayout = device.createBindGroupLayout({
        label: 'overflow guard: contact rewind',
        entries: [0, 1, 2, 3, 4].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: binding === 2 || binding === 4 ? 'read-only-storage' as const : 'storage' as const } })),
      });
      const rewindModule = device.createShaderModule({ label: 'overflow guard: contact rewind', code: rewindContactsWGSL() });
      const rewindPipeline = device.createPipelineLayout({ bindGroupLayouts: [this.rewindLayout] });
      for (const entryPoint of ['rewindManifolds', 'rewindContacts', 'rewindCounts']) {
        this.pipes[entryPoint] = device.createComputePipeline({ label: `overflow guard ${entryPoint}`, layout: rewindPipeline, compute: { module: rewindModule, entryPoint } });
      }
      this.rewindArgs = device.createBuffer({ label: 'overflow guard: rewind workgroups', size: 6 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
    }
  }

  /** Whether a held step also gives back colours and contacts ('rewind'). */
  get rewinds(): boolean {
    return this.mode === 'rewind';
  }

  /** Bytes of the saved copies (holding: one body record a body slot, one joint record a joint slot). */
  get bytes(): number {
    return (this.heldBodies?.size ?? 0) + (this.heldJoints?.size ?? 0) + (this.heldColors?.size ?? 0) + (this.rewindArgs?.size ?? 0);
  }

  /**
   * (Re)bind after the joint buffer was replaced; holding, the saved copies follow the buffers' sizes.
   * Rewinding also takes the colour buffer (its first `bodySlots` words, the body capacity: each slot's colour state) and
   * each parity's contact and manifold halves.
   */
  bind(counters: GPUBuffer, bodies: GPUBuffer, joints: GPUBuffer, rewind?: { colors: GPUBuffer; bodySlots: number; contacts: readonly GPUBuffer[]; manifolds: readonly GPUBuffer[] }): void {
    if (this.rewinds && !rewind) throw new Error("OverflowGuard3D: 'rewind' binds the colours and contact halves too");
    const hold = this.mode !== 'count';
    const buffers = hold ? [counters, bodies, joints] : [counters];
    const watched = this.rewinds ? [...buffers, rewind!.colors, ...rewind!.contacts, ...rewind!.manifolds] : buffers;
    const colorBytes = this.rewinds ? Math.max(rewind!.bodySlots, 1) * 4 : 0;
    if (this.group && watched.every((b, i) => b === this.bound[i]) && (this.heldColors?.size ?? 0) === colorBytes) return;
    if (hold) {
      const copy = (old: GPUBuffer | null, size: number, label: string) => {
        if (old && old.size >= size) return old;
        old?.destroy();
        return this.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE });
      };
      this.heldBodies = copy(this.heldBodies, bodies.size, 'overflow guard: held bodies');
      this.heldJoints = copy(this.heldJoints, joints.size, 'overflow guard: held joints');
      buffers.push(this.heldBodies, this.heldJoints);
    }
    if (this.rewinds) {
      const { colors, contacts: [c0, c1], manifolds: [m0, m1] } = rewind!;
      if ((this.heldColors?.size ?? 0) !== colorBytes) {
        this.heldColors?.destroy();
        this.heldColors = this.device.createBuffer({ label: 'overflow guard: held colours', size: colorBytes, usage: GPUBufferUsage.STORAGE });
      }
      buffers.push(colors, this.heldColors!, this.rewindArgs!);
      // Parity p writes contacts[p] and reads contacts[1 - p] as last step's
      this.rewindGroups = [[c0, c1, m0, m1], [c1, c0, m1, m0]].map(([c, pc, m, pm], parity) => this.device.createBindGroup({
        label: `overflow guard: contact rewind ${parity}`,
        layout: this.rewindLayout!,
        entries: [counters, c, pc, m, pm].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }));
    }
    this.bound = watched;
    this.group = this.device.createBindGroup({
      label: `overflow guard (${this.mode})`,
      layout: this.layout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  /**
   * After collision: count the step if it overflowed and, when `hold`, save the bodies' (slots below
   * `bodySlots`) and joints' (below `jointSlots`) records if it did; rewinding, their colours too.
   */
  encodeLatch(pass: GPUComputePassEncoder, hold: boolean, bodySlots: number, jointSlots: number): void {
    pass.setBindGroup(0, this.group!);
    if (!hold || this.mode === 'count') {
      pass.setPipeline(this.pipes.latch);
      pass.dispatchWorkgroups(1);
      return;
    }
    pass.setPipeline(this.pipes[this.rewinds ? 'latchRewind' : 'latchHold']);
    pass.dispatchWorkgroups(1);
    this.run(pass, 'saveBodies', bodySlots);
    this.run(pass, 'saveJoints', jointSlots);
    if (this.rewinds) this.run(pass, 'saveColors', bodySlots);
  }

  /**
   * After the solve, holding: write the saved records back if the step overflowed; rewinding, the
   * colours too, and last step's contact half over the one this step (`parity`) wrote.
   */
  encodeRestore(pass: GPUComputePassEncoder, bodySlots: number, jointSlots: number, parity = 0): void {
    pass.setBindGroup(0, this.group!);
    this.run(pass, 'restoreBodies', bodySlots);
    this.run(pass, 'restoreJoints', jointSlots);
    if (!this.rewinds) return;
    this.run(pass, 'restoreColors', bodySlots);
    pass.setBindGroup(0, this.rewindGroups[parity]);
    pass.setPipeline(this.pipes.rewindManifolds);
    pass.dispatchWorkgroupsIndirect(this.rewindArgs!, 0);
    pass.setPipeline(this.pipes.rewindContacts);
    pass.dispatchWorkgroupsIndirect(this.rewindArgs!, 12);
    pass.setPipeline(this.pipes.rewindCounts);
    pass.dispatchWorkgroups(1);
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
    this.heldColors?.destroy();
    this.rewindArgs?.destroy();
    this.heldBodies = this.heldJoints = this.heldColors = this.rewindArgs = null;
    this.group = null;
    this.rewindGroups = [];
  }
}
