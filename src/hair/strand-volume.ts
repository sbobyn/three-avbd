// Optional moving guide field for StrandSolver. Use before segment contact
// in the solver's before-step callback, on the same command encoder.
import { strandVolumeWGSL, VOLUME_COUNTERS, VOLUME_LANES, VOLUME_THREADS } from './strand-volume-wgsl.ts';

type Wind = readonly [number, number, number];

export interface StrandVolumeOptions {
  /** Authored positions in metres, packed XYZ in solver order. */
  positions: Float32Array;
  /** Including each guide's kinematic root. */
  verts: number;
  /** Time between calls to encode, seconds. */
  dt: number;
  /** Compact support distance in metres (default 16 mm). */
  support?: number;
  /** Compression pressure acceleration scale in m/s². Default zero. */
  pressure?: number;
  /** Neighbour velocity exchange rate in 1/s. Default zero. */
  exchange?: number;
  /** Drag rate relative to moving air in 1/s. Default zero. */
  drag?: number;
  /** World-space wind in m/s. Only affects guides when drag is set. */
  wind?: Wind;
  /** Amplitude of a divergence-free gust in m/s. Default zero. */
  curl?: number;
  /** Limit on the change of a velocity per solve in m/s (default 0.12). */
  maxSpeed?: number;
}

export interface StrandVolumeCounters {
  /** Number of saturated buckets that lost samples this frame. */
  overflowBuckets: number;
  /** Free samples omitted from the current density map. */
  dropped: number;
  /** Omitted reference samples. Recreate with smaller support if nonzero. */
  restDropped: number;
  /** Free samples above the 3% + 0.01 neighbour dead band. */
  compressed: number;
  /** Peak normalized compression in [0,1]. */
  peakCompression: number;
  /** Free samples receiving a velocity change. */
  changed: number;
}

export interface StrandVolume {
  encode(pass: GPUComputePassEncoder): void;
  /** Submit the previous step before changing the interval or wind. */
  setDt(seconds: number): void;
  /** Time in seconds advances the gust. Omit it to keep the current phase. */
  setWind(wind: Wind, timeSeconds?: number): void;
  /** Optional diagnostic read of the last submitted frame. */
  readCounters(): Promise<StrandVolumeCounters>;
  destroy(): void;
}

function number(v: number, name: string, min: number, max: number) {
  if (typeof v !== 'number' || !(v >= min && v <= max)) throw new RangeError(`Strand volume: ${name} outside [${min}, ${max}]`);
  return v;
}

const COUNTER_BYTES = VOLUME_COUNTERS * 4;

/**
 * Point-sampled approximation across guides of similar sample spacing.
 * Density is compared with the authored neighbourhood of each free point,
 * independent of the current pose. Compressed clumps push outward; an open
 * clump is never pulled together. The velocity filter damps lateral slip
 * between nearby guides more strongly than slip along the fibres.
 *
 * Construction submits a single reference-grid pass when pressure is set.
 * Saturation disables both internal forces for that frame, leaving air drag.
 * Borrowed solver vec4 records are never destroyed. Only velocity.xyz changes.
 */
export function createStrandVolume(
  device: GPUDevice,
  particles: { pos: GPUBuffer; vel: GPUBuffer },
  options: StrandVolumeOptions,
): StrandVolume {
  const {
    positions, verts, dt, pressure = 0, exchange = 0, drag = 0,
    support = .016, maxSpeed = .12, curl = 0, wind = [0, 0, 0],
  } = options;
  if (!Number.isInteger(verts) || verts < 2 || verts > 64 ||
      !(positions instanceof Float32Array) || !positions.length || positions.length % (3 * verts)) {
    throw new RangeError('Strand volume: expected packed XYZ with 2–64 vertices per guide');
  }
  const n = positions.length / 3;
  const field = pressure > 0 || exchange > 0;
  const buckets = field ? 2 ** Math.ceil(Math.log2(Math.max(64, 2*n))) : 1;
  const sampleBytes = field ? n * 48 : 48;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  const dispatch = (count: number) => Math.ceil(count / VOLUME_THREADS);
  if (device.limits.maxStorageBuffersPerShaderStage < 5 || Math.max(sampleBytes, n*16, buckets*8) > limit ||
      dispatch(Math.max(n, buckets)) > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new RangeError('Strand volume: groom exceeds device limits');
  }
  if (particles.pos === particles.vel || [particles.pos, particles.vel].some(b => !(b.usage & GPUBufferUsage.STORAGE) || b.size < 16*n)) {
    throw new RangeError('Strand volume: expected distinct vec4 storage buffers');
  }
  for (const x of positions) number(x, 'position', -1e6, 1e6);
  number(support, 'support', .001, 1);
  number(maxSpeed, 'maxSpeed', 1e-6, 100);
  number(curl, 'curl', 0, 100);
  number(pressure, 'pressure', 0, 1000);
  number(exchange, 'exchange', 0, 1000);
  number(drag, 'drag', 0, 1000);
  const p = new Float32Array(16);
  new Uint32Array(p.buffer).set([n, verts, buckets-1]);
  p[3] = 1 / support;
  p[7] = maxSpeed;
  p[11] = curl;
  function interval(seconds: number) {
    number(seconds, 'dt', 1e-6, 1);
    p[4] = pressure * seconds;
    // At most half the relative speed per participant. Two identical
    // points can approach their common velocity but never exchange it.
    p[5] = -.5 * Math.expm1(-2 * exchange * seconds);
    p[6] = -Math.expm1(-drag * seconds);
  }
  function airflow(v: Wind, t?: number) {
    if (!Array.isArray(v) || v.length !== 3) throw new RangeError('Strand volume: expected a wind vector');
    for (let k = 0; k < 3; k++) number(v[k], 'wind', -100, 100);
    if (t !== undefined) p[12] = number(t, 'time', -1e9, 1e9) % (2 * Math.PI);
    p.set(v, 8);
  }
  interval(dt);
  airflow(wind);

  const owned: GPUBuffer[] = [];
  let destroyed = false;
  function alive() { if (destroyed) throw new Error('Strand volume: destroyed'); }
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    for (const b of owned) b.destroy();
  }
  const storage = GPUBufferUsage.STORAGE;
  function buffer(label: string, size: number, usage = storage, initial?: Float32Array) {
    const b = device.createBuffer({ label: 'strand volume ' + label, size, usage, mappedAtCreation: !!initial });
    owned.push(b);
    if (initial) {
      new Float32Array(b.getMappedRange()).set(initial);
      b.unmap();
    }
    return b;
  }

  try {
    const counters = buffer('counters', COUNTER_BYTES, storage | GPUBufferUsage.COPY_SRC);
    const uniform = buffer('settings', p.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, p);
    const grid = buffer('buckets', buckets * 8);
    const samples = buffer('samples', sampleBytes);
    const module = device.createShaderModule({ label: 'strand volume', code: strandVolumeWGSL });
    const types = ['uniform', 'read-only-storage', 'storage', 'storage', 'storage', 'storage'] as const;
    const bindings = device.createBindGroupLayout({ entries: types.map((type, binding) =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindings] });
    function group(pos: GPUBuffer) {
      const buffers = [uniform, pos, particles.vel, grid, samples, counters];
      return device.createBindGroup({ layout: bindings, entries: buffers.map((b, binding) => ({
        binding, resource: { buffer: b, size: binding === 1 || binding === 2 ? n*16 : b.size },
      })) });
    }
    const current = group(particles.pos);
    function stage(entryPoint: string, rows = 1) {
      const pipeline = device.createComputePipeline({ layout, label: 'strand volume ' + entryPoint, compute: { module, entryPoint } });
      const groups = dispatch(entryPoint === 'clear' ? buckets : n);
      return (pass: GPUComputePassEncoder) => {
        pass.setPipeline(pipeline);
        pass.dispatchWorkgroups(groups, rows);
      };
    }
    const clear = stage('clear'), insert = field ? stage('insert') : undefined;
    const measure = field ? stage('measure', VOLUME_LANES) : undefined;
    const apply = field ? stage('applyVolume', VOLUME_LANES) : stage('dragOnly');
    if (pressure > 0) {
      const data = new Float32Array(n*4);
      for (let i = 0; i < n; i++) data.set([positions[3*i], positions[3*i+1], positions[3*i+2], 1], 4*i);
      const rest = buffer('reference', data.byteLength, storage, data);
      const encoder = device.createCommandEncoder({ label: 'strand volume reference' });
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, group(rest));
      clear(pass);
      insert!(pass);
      stage('reference', VOLUME_LANES)(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      owned.pop();
      rest.destroy();
    }
    return {
      encode(pass) {
        alive();
        if (!field && !drag) return;
        pass.setBindGroup(0, current);
        clear(pass);
        insert?.(pass);
        measure?.(pass);
        apply(pass);
      },
      setDt(seconds) {
        alive();
        interval(seconds);
        device.queue.writeBuffer(uniform, 0, p);
      },
      setWind(wind, timeSeconds) {
        alive();
        airflow(wind, timeSeconds);
        device.queue.writeBuffer(uniform, 0, p);
      },
      async readCounters() {
        alive();
        const copy = device.createBuffer({ label: 'strand volume read', size: COUNTER_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        try {
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(counters, 0, copy, 0, COUNTER_BYTES);
          device.queue.submit([encoder.finish()]);
          await copy.mapAsync(GPUMapMode.READ);
          const raw = copy.getMappedRange();
          const [overflowBuckets, dropped, restDropped, compressed, , changed] = new Uint32Array(raw);
          const peakCompression = new Float32Array(raw)[4];
          copy.unmap();
          return { overflowBuckets, dropped, restDropped, compressed, peakCompression, changed };
        } finally { copy.destroy(); }
      },
      destroy,
    };
  } catch (error) {
    destroy();
    throw error;
  }
}
