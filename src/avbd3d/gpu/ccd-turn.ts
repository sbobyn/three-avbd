// The CCD turn check's pass (STE-3746, ./wgsl-ccd.ts makeCcdTurnWGSL): one dispatch over the block slots after the
// solve, while CCD is on. GpuSolver3D makes this stage the first time CCD's variants are compiled; its layout and bind
// groups are its own (the solve layout is full at eight storage buffers), so a solver that never turns CCD on makes,
// compiles and encodes exactly what it did before.

import { WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import type { SolverStorage3D } from './solver-storage.ts';
import { rotationGuardWGSL } from './wgsl-ccd-rotation.ts';
import { makeCcdTurnWGSL } from './wgsl-ccd.ts';
import { unitsWGSL, type WorldUnits } from './units.ts';

export class CcdTurnStage3D {
  private readonly layout: GPUBindGroupLayout;
  private readonly pipeline: GPUComputePipeline;
  /** One group per contact parity (this step's contacts and manifolds are the parity's). */
  private groups: [GPUBindGroup, GPUBindGroup] | null = null;
  private readonly device: GPUDevice;
  private readonly storage: SolverStorage3D;
  private readonly hulls: boolean;

  /** `compounds`: GpuSolverOptions.ccdTurnCompounds (the compound records are in the hull buffer, bound as for hulls). */
  constructor(device: GPUDevice, storage: SolverStorage3D, hulls: boolean, compounds = false, units: WorldUnits | null = null, rotation = false, fraction?: number, sensors = false) {
    this.device = device;
    this.storage = storage;
    this.hulls = hulls || compounds;
    const R: GPUBufferBindingType = 'read-only-storage';
    const types: GPUBufferBindingType[] = ['uniform', 'storage', R, R, R, R, ...(this.hulls ? [R] : [])];
    this.layout = device.createBindGroupLayout({
      label: 'ccd turn 3d',
      entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const code = makeCcdTurnWGSL(hulls, compounds, fraction, sensors);
    const module = device.createShaderModule({ label: 'ccd turn 3d', code: unitsWGSL(rotation ? rotationGuardWGSL(code) : code, units) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipeline = device.createComputePipeline({ label: 'ccdTurnCheck', layout, compute: { module, entryPoint: 'ccdTurnCheck' } });
  }

  /** The bind groups over the storage's current buffers, one per parity (made again when any is replaced). */
  bind(): void {
    const s = this.storage;
    this.groups = [0, 1].map((i) =>
      this.device.createBindGroup({
        layout: this.layout,
        entries: [s.paramsBuffer, s.bodyBuffer, s.contactBuffers[i], s.manifoldBuffers[i], s.adjBuffer!, s.counterBuffer, ...(this.hulls ? [s.hullBuffer] : [])].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    ) as [GPUBindGroup, GPUBindGroup];
  }

  /** The check over `blockSlots` slots, after the solve of the step whose contacts are parity `parity`'s. */
  encode(pass: GPUComputePassEncoder, parity: number, blockSlots: number): void {
    const slots = Math.ceil(blockSlots / WORKGROUP_SIZE);
    if (slots === 0) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.groups![parity]);
    pass.dispatchWorkgroups(slots);
  }
}
