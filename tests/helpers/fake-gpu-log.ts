// A recording fake GPU device for host-side tests (the pattern of tests/islands.test.ts and
// tests/world-particles.test.ts): no GPU, no shader compilation. Every buffer, write (with its
// bytes), module, layout, pipeline, bind group (its layout label and buffers), clear and dispatch
// is logged in order, so a test can fingerprint everything a solver or World makes and encodes.

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

export const FAKE_LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

export interface FakeDevice {
  device: GPUDevice;
  log: string[];
  layouts: { label: string; entries: GPUBindGroupLayoutEntry[] }[];
}

/** A device whose every call is logged; `storage` is maxStorageBuffersPerShaderStage. */
export function fakeDevice(storage = 8): FakeDevice {
  const log: string[] = [];
  const layouts: FakeDevice['layouts'] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? ((data as Any).BYTES_PER_ELEMENT ?? 1) : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number, group: Any) => log.push(`group ${i} ${group?.label ?? ''}`),
    dispatchWorkgroups: (x: number) => log.push(`d ${x}`),
    dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
    writeTimestamp() {},
    end() {},
  };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...FAKE_LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff?: number, size?: number) {
        log.push(`w ${b.label} @${off} ${[...bytes(data, dOff, size)].join(',')}`);
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => {
      log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`);
      const l = { label: d.label ?? '', entries: [...d.entries] };
      layouts.push(l);
      return l;
    },
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), { code: d.code }),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({ label: 'auto' }) };
    },
    createBindGroup: (d: Any) => {
      const label = d.layout?.label ?? '';
      log.push(`bind ${label} ${d.entries.map((e: Any) => e.resource?.buffer?.label ?? '?').join(',')}`);
      return { label };
    },
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({
      clearBuffer: (b: Any, o?: number, s?: number) => log.push(`clear ${b.label} ${o} ${s}`),
      copyBufferToBuffer: (a: Any, ao: number, b: Any, bo: number, n: number) => log.push(`copy ${a.label} @${ao} ${b.label} @${bo} ${n}`),
      resolveQuerySet() {},
      finish: () => ({}),
      beginComputePass: (d: Any) => (log.push(`begin ${d?.label}`), pass),
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, layouts };
}
