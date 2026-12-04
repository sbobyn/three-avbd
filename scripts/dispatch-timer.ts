// Opt-in diagnostic for scripts (STE-3332 S6, docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.9): the GPU time of
// every dispatch of one solver step. Like src/avbd3d/dispatch-count.ts it wraps the device's
// createCommandEncoder for the steps it is armed for; each dispatch is moved into a compute pass of its
// own with timestamp writes at the pass's start and end (the pipeline and bind groups set again), so no
// solver module, shader or buffer changes. Splitting adds a pass boundary per dispatch, so the sum is
// an upper bound on the step's GPU time; what it shows is where the time goes, kernel by kernel.
// Needs the 'timestamp-query' feature (tests-gpu/device.ts requests it when the adapter has it).

export interface TimedDispatch {
  pipeline: string;
  indirect: boolean;
  /** GPU milliseconds from the dispatch's pass start to its end. */
  ms: number;
}

const MAX_DISPATCHES = 1024;

export function dispatchTimer(device: GPUDevice): { arm(): void; collect(): Promise<TimedDispatch[]>; restore(): void } {
  if (!device.features.has('timestamp-query')) throw new Error('dispatchTimer: the device has no timestamp-query');
  const original = device.createCommandEncoder;
  const querySet = device.createQuerySet({ type: 'timestamp', count: 2 * MAX_DISPATCHES });
  const resolve = device.createBuffer({ size: 16 * MAX_DISPATCHES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: 16 * MAX_DISPATCHES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let armed = false;
  let records: { pipeline: string; indirect: boolean }[] = [];
  device.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
    const encoder = original.call(device, descriptor);
    if (!armed) return encoder;
    return new Proxy(encoder, {
      get(target, key) {
        if (key === 'beginComputePass') {
          return (passDescriptor?: GPUComputePassDescriptor) => {
            let real = target.beginComputePass({ label: passDescriptor?.label });
            let pipe: GPUComputePipeline | null = null;
            const groups = new Map<number, unknown[]>();
            const split = (indirect: boolean): GPUComputePassEncoder => {
              const q = 2 * records.length;
              if (q >= 2 * MAX_DISPATCHES) throw new Error('dispatchTimer: too many dispatches');
              real.end();
              real = target.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: q, endOfPassWriteIndex: q + 1 } });
              if (pipe) real.setPipeline(pipe);
              for (const [index, args] of groups) (real.setBindGroup as (...a: unknown[]) => void)(index, ...args);
              records.push({ pipeline: pipe?.label ?? '', indirect });
              return real;
            };
            const proxy: GPUComputePassEncoder = new Proxy(real, {
              get(_, k) {
                if (k === 'setPipeline') return (p: GPUComputePipeline) => { pipe = p; real.setPipeline(p); };
                if (k === 'setBindGroup') return (index: number, ...args: unknown[]) => { groups.set(index, args); (real.setBindGroup as (...a: unknown[]) => void)(index, ...args); };
                if (k === 'dispatchWorkgroups') return (x: number, y = 1, z = 1) => split(false).dispatchWorkgroups(x, y, z);
                if (k === 'dispatchWorkgroupsIndirect') return (b: GPUBuffer, o: number) => split(true).dispatchWorkgroupsIndirect(b, o);
                if (k === 'end') return () => real.end();
                const value = Reflect.get(real, k);
                return typeof value === 'function' ? value.bind(real) : value;
              },
            });
            return proxy;
          };
        }
        if (key === 'finish') {
          return (d?: GPUCommandBufferDescriptor) => {
            if (records.length) {
              target.resolveQuerySet(querySet, 0, 2 * records.length, resolve, 0);
              target.copyBufferToBuffer(resolve, 0, read, 0, 16 * records.length);
            }
            return target.finish(d);
          };
        }
        const value = Reflect.get(target, key);
        return typeof value === 'function' ? value.bind(target) : value;
      },
    });
  };
  return {
    arm() {
      armed = true;
      records = [];
    },
    async collect() {
      armed = false;
      if (!records.length) return [];
      await read.mapAsync(GPUMapMode.READ, 0, 16 * records.length);
      const t = new BigUint64Array(read.getMappedRange(0, 16 * records.length).slice(0));
      read.unmap();
      return records.map((r, i) => ({ ...r, ms: Number(t[2 * i + 1] - t[2 * i]) / 1e6 }));
    },
    restore() {
      device.createCommandEncoder = original;
      querySet.destroy();
      resolve.destroy();
      read.destroy();
    },
  };
}
