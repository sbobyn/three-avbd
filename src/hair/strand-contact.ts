// Optional guide/guide contact for the independent workgroup-per-strand solver.
// Use as solver.step(pose, pass => contacts.encode(pass)). No device feature,
// CPU pose readback or queue submission is needed for the force pass.
import { CONTACT_COUNTERS, CONTACT_THREADS, LINKS_PER_SEGMENT, MAX_BUCKET, strandContactWGSL, contactShader } from './strand-contact-wgsl.ts';

import { HISTORY_STEPS, HISTORY_COUNTERS } from './strand-contact-history.ts';

export interface StrandContactOptions {
  /** Rest positions in metres (packed XYZ), matching the guide order of the borrowed buffers. */
  positions: Float32Array;
  /** Number of vertices per guide, including the pinned root. */
  verts: number;
  /** Interval between calls in seconds, usually frameDt. See setDt. */
  dt: number;
  /** Lock radius in metres (default 2.5 mm). A zero radius excludes a guide completely. */
  radius?: number | Float32Array;
  /** Fraction of the required relative velocity change, 0–1 (default 0.55). */
  strength?: number;
  /** Coulomb friction coefficient, 0–1 (default 0.18). */
  friction?: number;
  /** Cap on the change of each vertex's velocity per call, m/s (default 0.25). */
  maxSpeed?: number;
  /** Distance beyond the radii at which to test approach, metres. Default min(2 * dt * maxSpeed, max radius). */
  shell?: number;
  /** Maximum expanded segment references in a hash bucket, 1–512 (default 512). */
  maxBucket?: number;
}

export interface StrandContactCounters {
  /** Segment pairs receiving a response, including speculative contacts. */
  contacts: number;
  /** Approaching pairs still outside their combined radii. */
  speculative: number;
  /** Hash buckets losing at least one reference. */
  overflowBuckets: number;
  /** References lost. A pair sharing multiple cells can lose multiple references. */
  dropped: number;
  /** Segments skipped because their live bounds no longer fit the 3 × 3 × 3 stencil. */
  overlongSegments: number;
  /** Free nodes receiving impulses (including impulses that cancel in aggregate). */
  correctedVertices: number;
}

export interface StrandContacts {
  /** Append the four dispatches to the caller's pass. Skip this call to disable. */
  encode(pass: GPUComputePassEncoder): void;
  /** Change the interval between submitted steps. Like step(), submit the old pass before changing it. */
  setDt(dt: number): void;
  /** Diagnostic only. Read after submitting the pass. Counts are for the last encoded step, not cumulative. */
  readCounters(): Promise<StrandContactCounters>;
  /** Release this pass's resources. The solver still owns its particles. */
  destroy(): void;
}

export interface StrandHistoryCounters {
  /** Current interior overlaps also observed in reach on the previous step. */
  tracked: number;
  /** Of those, raw normals pointing more than 134 degrees apart. */
  reversals: number;
  /** Overlaps steered back toward a recent contact side. */
  retained: number;
  /** Other overlaps using a blended orientation. */
  smoothed: number;
}

export interface PersistentStrandContacts extends StrandContacts {
  /** Call after submitting a discontinuous change or before resuming a skipped pass. */
  resetHistory(): void;
  readHistoryCounters(): Promise<StrandHistoryCounters>;
}

function check(value: number, name: string, min: number, max: number): number {
  if (typeof value !== 'number' || !(value >= min && value <= max)) {
    throw new RangeError(`Strand contacts: ${name} must be in [${min}, ${max}]`);
  }
  return value;
}

const COUNTER_BYTES = CONTACT_COUNTERS * 4;

/**
 * A discrete, bounded, one-sweep contact approximation between different
 * guides. Rebuilds the hash every step. The speculative shell uses current
 * closest-point velocities, not continuous collision detection. Opposing
 * impulses are averaged per free vertex in crowded regions. This reduces
 * kicks but does not enforce exact momentum conservation in a pile.
 *
 * pos and vel must be distinct StrandSolver vec4 arrays on this device. The
 * pass writes only vel.xyz. Use a validation error scope as for StrandSolver.
 * The live groom should stay in character-scale coordinates, near the origin.
 */
export function createStrandContacts(
  device: GPUDevice,
  particles: { pos: GPUBuffer; vel: GPUBuffer },
  options: StrandContactOptions,
): StrandContacts {
  return prepareStrandContacts(device, options)(particles);
}

/** Validate and copy settings before StrandSolver may allocate or write to a borrowed position buffer. */
export function prepareStrandContacts(device: GPUDevice, options: StrandContactOptions) {
  return prepare(device, options, false);
}

/**
 * Experimental contact orientation memory. Three previous input poses
 * cost 48 bytes per point and one additional storage binding. It affects
 * only segment interiors that remain in reach, not end runs or remote
 * crossings. A dropped link or overlong segment invalidates that step.
 */
export function createPersistentStrandContacts(
  device: GPUDevice,
  particles: { pos: GPUBuffer; vel: GPUBuffer },
  options: StrandContactOptions,
): PersistentStrandContacts {
  return prepare(device, options, true)(particles);
}

function prepare(device: GPUDevice, options: StrandContactOptions, history: true): (particles: { pos: GPUBuffer; vel: GPUBuffer }) => PersistentStrandContacts;
function prepare(device: GPUDevice, options: StrandContactOptions, history: false): (particles: { pos: GPUBuffer; vel: GPUBuffer }) => StrandContacts;
function prepare(device: GPUDevice, options: StrandContactOptions, history: boolean) {
  const { positions, verts, maxBucket = 512, radius: rad = 0.0025, shell: fixedShell, maxSpeed = 0.25, strength = 0.55, friction = 0.18 } = options;
  if (!Number.isInteger(verts) || verts < 2 || verts > 64) throw new RangeError('Strand contacts: 2 to 64 vertices per guide');
  if (!(positions instanceof Float32Array) || !positions.length || positions.length % (verts * 3)) {
    throw new RangeError('Strand contacts: expected packed XYZ guide positions');
  }
  const points = positions.length / 3;
  const guides = points / verts;
  const buckets = 2 ** Math.ceil(Math.log2(Math.max(64, 2 * points)));
  const groups = (n: number) => Math.ceil(n / CONTACT_THREADS);
  const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  // Keep counters in u32 even if every occupied bucket is at capacity.
  check(maxBucket, 'maxBucket', 1, MAX_BUCKET);
  if (!Number.isInteger(maxBucket)) throw new RangeError('Strand contacts: maxBucket must be an integer');
  if (device.limits.maxStorageBuffersPerShaderStage < (history ? 8 : 7) ||
      points * LINKS_PER_SEGMENT * 4 > limit || buckets * 8 > limit ||
      groups(buckets) > device.limits.maxComputeWorkgroupsPerDimension ||
      points * LINKS_PER_SEGMENT * (maxBucket - 1) / 2 > 0xffffffff) {
    throw new RangeError('Strand contacts: groom exceeds the device or counter budget');
  }
  if (typeof rad !== 'number' && (!(rad instanceof Float32Array) || rad.length !== guides)) {
    throw new RangeError('Strand contacts: one radius per guide');
  }
  const radii = new Float32Array(guides);
  let maxRadius = 0;
  for (let s = 0; s < guides; s++) {
    radii[s] = check(typeof rad === 'number' ? rad : rad[s], 'radius', 0, 1);
    maxRadius = Math.max(maxRadius, radii[s]);
  }
  const dt = check(options.dt, 'dt', 1e-6, 1);
  const speed = check(maxSpeed, 'maxSpeed', 1e-6, 100);
  if (fixedShell !== undefined) check(fixedShell, 'shell', 0, 1);
  check(strength, 'strength', 0, 1);
  check(friction, 'friction', 0, 1);
  let longest = 0;
  for (let i = 0; i < points; i++) {
    const k = 3 * i;
    if (!(Math.max(Math.abs(positions[k]), Math.abs(positions[k + 1]), Math.abs(positions[k + 2])) <= 1e6)) {
      throw new RangeError('Strand contacts: expected finite rest positions within ±1e6 m');
    }
    if (i % verts && radii[Math.floor(i / verts)] > 0) {
      const length = Math.hypot(positions[k] - positions[k - 3], positions[k + 1] - positions[k - 2], positions[k + 2] - positions[k - 1]);
      longest = Math.max(longest, length);
    }
  }
  return (particles: { pos: GPUBuffer; vel: GPUBuffer }): StrandContacts | PersistentStrandContacts => {
    if (particles.pos === particles.vel) throw new RangeError('Strand contacts: position and velocity buffers must be distinct');
    for (const buffer of [particles.pos, particles.vel]) {
      if (!(buffer.usage & GPUBufferUsage.STORAGE) || buffer.size < 16 * points) {
        throw new RangeError('Strand contacts: both borrowed buffers must hold a storage vec4 per vertex');
      }
    }
    const params = new Float32Array(12);
    new Uint32Array(params.buffer).set([points, verts, buckets - 1, maxBucket]);
    function setStep(seconds: number) {
      const shell = fixedShell ?? Math.min(2 * seconds * speed, maxRadius);
      // A rest segment extended by 10% still fits in two cell lengths on
      // every axis. Overlong live segments are counted, never truncated.
      const cell = Math.max(0.001, (longest * 1.1 + 2 * maxRadius + shell) * 0.5);
      params.set([1 / cell, shell, 1 / seconds, speed, strength, friction], 4);
    }
    let interval = dt;
    setStep(dt);
    const owned: GPUBuffer[] = [];
    let destroyed = false;
    function destroy() {
      if (destroyed) return;
      destroyed = true;
      for (const buffer of owned) buffer.destroy();
    }
    function buffer(label: string, size: number, usage: GPUBufferUsageFlags, initial?: Float32Array) {
      const result = device.createBuffer({ label: 'strand contacts ' + label, size, usage, mappedAtCreation: !!initial });
      owned.push(result);
      if (initial) {
        new Float32Array(result.getMappedRange()).set(initial);
        result.unmap();
      }
      return result;
    }
    try {
      const module = device.createShaderModule({ label: 'strand contacts', code: history ? contactShader(true) : strandContactWGSL });
      const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'storage', 'read-only-storage', 'storage', 'storage', 'storage', 'storage'];
      if (history) types.push('storage');
      const bindings = device.createBindGroupLayout({ entries: types.map((type, binding) =>
        ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [bindings] });
      const stages = ['clear', 'insert', 'contacts', 'applyContacts'].map(entryPoint =>
        device.createComputePipeline({ label: 'strand contacts ' + entryPoint, layout, compute: { module, entryPoint } }));
      const storage = GPUBufferUsage.STORAGE;
      const counts = buffer('counts', COUNTER_BYTES + (history ? HISTORY_COUNTERS * 4 : 0), storage | GPUBufferUsage.COPY_SRC);
      const uniform = buffer('params', params.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, params);
      const buffers = [
        uniform, particles.pos, particles.vel,
        buffer('radii', radii.byteLength, storage, radii), buffer('buckets', buckets * 8, storage),
        buffer('links', points * LINKS_PER_SEGMENT * 4, storage), buffer('delta', points * 16, storage), counts,
      ];
      const trail = history ? buffer('trail', points * HISTORY_STEPS * 16, storage | GPUBufferUsage.COPY_DST) : undefined;
      if (trail) buffers.push(trail);
      const group = device.createBindGroup({ layout: bindings, entries: buffers.map((b, binding) => ({
        binding, resource: { buffer: b, size: binding === 1 || binding === 2 ? 16 * points : b.size },
      })) });
      const grid = groups(buckets), work = groups(points);
      async function read(offset: number, size: number) {
        if (destroyed) throw new Error('Strand contacts: destroyed');
        const copy = device.createBuffer({ label: 'strand contacts read', size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        try {
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(counts, offset, copy, 0, size);
          device.queue.submit([encoder.finish()]);
          await copy.mapAsync(GPUMapMode.READ);
          const result = new Uint32Array(copy.getMappedRange()).slice();
          copy.unmap();
          return result;
        } finally {
          copy.destroy();
        }
      }
      const contacts: StrandContacts = {
        encode(pass) {
          if (destroyed) throw new Error('Strand contacts: destroyed');
          pass.setBindGroup(0, group);
          for (let i = 0; i < stages.length; i++) {
            pass.setPipeline(stages[i]);
            // Only the pair search visits the links of a segment in parallel.
            pass.dispatchWorkgroups(i === 0 ? grid : work, i === 2 ? LINKS_PER_SEGMENT : 1);
          }
        },
        setDt(seconds) {
          if (destroyed) throw new Error('Strand contacts: destroyed');
          if (interval === seconds) return;
          setStep(check(seconds, 'dt', 1e-6, 1));
          device.queue.writeBuffer(uniform, 0, params);
          interval = seconds;
        },
        async readCounters() {
          const [contacts, speculative, overflowBuckets, dropped, overlongSegments, correctedVertices] = await read(0, COUNTER_BYTES);
          return { contacts, speculative, overflowBuckets, dropped, overlongSegments, correctedVertices };
        },
        destroy,
      };
      if (!trail) return contacts;
      return {
        ...contacts,
        resetHistory() {
          if (destroyed) throw new Error('Strand contacts: destroyed');
          const encoder = device.createCommandEncoder();
          encoder.clearBuffer(trail);
          device.queue.submit([encoder.finish()]);
        },
        async readHistoryCounters() {
          const [tracked, reversals, retained, smoothed] = await read(COUNTER_BYTES, HISTORY_COUNTERS * 4);
          return { tracked, reversals, retained, smoothed };
        },
      };
    } catch (error) {
      destroy();
      throw error;
    }
  };
}
