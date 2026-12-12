// Opt-in diagnostic: count what one solver step encodes (command encoders, compute passes,
// dispatches by stage, indirect dispatches and how many of those launch no workgroup), for
// docs/SLEEPING_AND_DISPATCH_DESIGN.md (STE-3332, STE-3690). It wraps the device's
// createCommandEncoder for the steps it is armed for, the way measureCase wraps createBuffer, so
// no solver module, shader text or buffer changes; a solver never sees it unless a caller arms
// it. Used by `pnpm bench3d:gpu --dispatches` and scripts/dispatch-isolation.ts.

/** Which part of the step a pipeline (by its label, the entry point) belongs to. */
export type DispatchStage =
  | 'collision'
  | 'adjacency'
  | 'coloring'
  | 'prePasses'
  | 'primal'
  | 'dual'
  | 'post'
  | 'islands'
  | 'sleep'
  | 'other';

export const DISPATCH_STAGES: readonly DispatchStage[] = ['collision', 'adjacency', 'coloring', 'prePasses', 'primal', 'dual', 'post', 'islands', 'sleep', 'other'];

const STAGE_OF: Record<string, DispatchStage> = {
  beginFrame: 'collision', updateRefs: 'collision', argsPrev: 'collision', hashInsert: 'collision', reuseManifolds: 'collision',
  gridCount: 'collision', gridScatter: 'collision', findPairs: 'collision', findFixedLarge: 'collision', argsPairs: 'collision',
  narrowphase: 'collision', argsContacts: 'collision', prepareSensors: 'collision',
  degreeJoints: 'adjacency', degreeContacts: 'adjacency', fillJoints: 'adjacency', fillContacts: 'adjacency', sortAdjacency: 'adjacency',
  colorCompact: 'coloring', colorMark: 'coloring', colorRoundAB: 'coloring', colorRoundBA: 'coloring', colorCount: 'coloring',
  colorStarts: 'coloring', colorScatter: 'coloring', argsColors: 'coloring',
  warmStartJoints: 'prePasses', prepareWorldAnchors: 'prePasses', warmStartBodies: 'prePasses', applyTargets: 'prePasses', moveTargetAnchors: 'prePasses',
  primal: 'primal', primalParticles: 'primal', primalSparse: 'primal', primalDirect: 'primal', primalParticlesDirect: 'primal', primalParticlesBlocks: 'primal',
  dual: 'dual', dualDirect: 'dual',
  updateVelocities: 'post',
  // GpuSolverOptions.islands only (./gpu/islands.ts)
  islandInit: 'islands', islandHook: 'islands', islandFlatten: 'islands',
  // GpuSolverOptions.sleep only (./gpu/sleeping.ts)
  sleepBegin: 'sleep', wakeRequests: 'sleep', probeMovers: 'sleep', wakeApply: 'sleep', wakeArgs: 'sleep', unparkContacts: 'sleep',
  unparkJoints: 'sleep', sleepFlip: 'sleep', sleepInit: 'sleep', sleepEdges: 'sleep', sleepFlatten: 'sleep', sleepTally: 'sleep',
  sleepDecide: 'sleep', parkArgs: 'sleep', parkContacts: 'sleep', parkJoints: 'sleep',
  unparkContactsDirect: 'sleep', unparkJointsDirect: 'sleep', sleepEdgesDirect: 'sleep', parkContactsDirect: 'sleep', parkJointsDirect: 'sleep',
};

/** The prefix scan's kernels belong to whichever stage dispatched the kernel before them. */
const SCAN = new Set(['scanBlocks', 'addBlocks']);

export interface DispatchRecord {
  /** The pipeline's label (the solver labels every pipeline by its entry point). */
  pipeline: string;
  stage: DispatchStage;
  indirect: boolean;
  /** Workgroups launched: from the call when direct, from the argument buffer after the step when indirect. */
  workgroups: number;
  /** The compute pass it was encoded in (0-based within the step). */
  pass: number;
}

export interface DispatchCount {
  /** Command encoders finished (each is one submit in this codebase). */
  encoders: number;
  computePasses: number;
  /** clearBuffer and copyBufferToBuffer commands outside passes. */
  clears: number;
  copies: number;
  setPipeline: number;
  setBindGroup: number;
  dispatches: number;
  indirect: number;
  /** Dispatches (direct or indirect) that launched no workgroup. */
  empty: number;
  /** Per stage: dispatches, and how many were empty. */
  byStage: Record<DispatchStage, { dispatches: number; empty: number; workgroups: number }>;
  /** Dispatches per pipeline label, in first-seen order. */
  byPipeline: Record<string, number>;
  records: DispatchRecord[];
}

interface Pending {
  record: DispatchRecord;
  buffer: GPUBuffer;
  offset: number;
}

/**
 * A counter over `device`. `arm()` makes every command encoder created after it counted, until
 * `collect()`, which reads the indirect arguments back (call it right after the counted work, before
 * anything rewrites them; the solver writes each argument slot once per step, before it is used)
 * and stops counting. `restore()` puts the device's createCommandEncoder back.
 */
export function dispatchCounter(device: GPUDevice): { arm(): void; collect(): Promise<DispatchCount>; restore(): void } {
  const original = device.createCommandEncoder;
  let armed = false;
  let count = fresh();
  let pending: Pending[] = [];
  let stage: DispatchStage = 'other';
  let pipeline = '';

  device.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
    const encoder = original.call(device, descriptor);
    if (!armed) return encoder;
    return new Proxy(encoder, {
      get(target, key) {
        if (key === 'beginComputePass') {
          return (passDescriptor?: GPUComputePassDescriptor) => {
            const pass = target.beginComputePass(passDescriptor);
            const index = count.computePasses++;
            return new Proxy(pass, {
              get(p, k) {
                if (k === 'setPipeline') {
                  return (pipe: GPUComputePipeline) => {
                    count.setPipeline++;
                    pipeline = pipe.label;
                    if (!SCAN.has(pipeline)) stage = STAGE_OF[pipeline] ?? 'other';
                    p.setPipeline(pipe);
                  };
                }
                if (k === 'setBindGroup') {
                  return (...args: Parameters<GPUComputePassEncoder['setBindGroup']>) => {
                    count.setBindGroup++;
                    (p.setBindGroup as (...a: unknown[]) => void)(...args);
                  };
                }
                if (k === 'dispatchWorkgroups') {
                  return (x: number, y = 1, z = 1) => {
                    count.records.push({ pipeline, stage, indirect: false, workgroups: x * y * z, pass: index });
                    p.dispatchWorkgroups(x, y, z);
                  };
                }
                if (k === 'dispatchWorkgroupsIndirect') {
                  return (buffer: GPUBuffer, offset: number) => {
                    const record: DispatchRecord = { pipeline, stage, indirect: true, workgroups: 0, pass: index };
                    count.records.push(record);
                    pending.push({ record, buffer, offset });
                    p.dispatchWorkgroupsIndirect(buffer, offset);
                  };
                }
                const value = Reflect.get(p, k);
                return typeof value === 'function' ? value.bind(p) : value;
              },
            });
          };
        }
        if (key === 'clearBuffer') {
          return (...args: Parameters<GPUCommandEncoder['clearBuffer']>) => {
            count.clears++;
            target.clearBuffer(...args);
          };
        }
        if (key === 'copyBufferToBuffer') {
          return (...args: unknown[]) => {
            count.copies++;
            (target.copyBufferToBuffer as (...a: unknown[]) => void)(...args);
          };
        }
        if (key === 'finish') {
          return (d?: GPUCommandBufferDescriptor) => {
            count.encoders++;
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
      count = fresh();
      pending = [];
      stage = 'other';
      armed = true;
    },
    async collect() {
      armed = false;
      // One readback per argument buffer the counted work dispatched from
      const buffers = [...new Set(pending.map((p) => p.buffer))];
      for (const buffer of buffers) {
        const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = original.call(device);
        encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(staging.getMappedRange().slice(0));
        staging.unmap();
        staging.destroy();
        for (const p of pending) {
          if (p.buffer !== buffer) continue;
          const w = p.offset / 4;
          p.record.workgroups = words[w] * words[w + 1] * words[w + 2];
        }
      }
      const c = count;
      for (const r of c.records) {
        c.dispatches++;
        if (r.indirect) c.indirect++;
        const s = c.byStage[r.stage];
        s.dispatches++;
        s.workgroups += r.workgroups;
        if (r.workgroups === 0) {
          c.empty++;
          s.empty++;
        }
        c.byPipeline[r.pipeline] = (c.byPipeline[r.pipeline] ?? 0) + 1;
      }
      return c;
    },
    restore() {
      armed = false;
      device.createCommandEncoder = original;
    },
  };
}

function fresh(): DispatchCount {
  return {
    encoders: 0, computePasses: 0, clears: 0, copies: 0, setPipeline: 0, setBindGroup: 0,
    dispatches: 0, indirect: 0, empty: 0,
    byStage: Object.fromEntries(DISPATCH_STAGES.map((s) => [s, { dispatches: 0, empty: 0, workgroups: 0 }])) as DispatchCount['byStage'],
    byPipeline: {},
    records: [],
  };
}

/** A one-line summary: total (indirect, empty) and dispatches per stage. */
export function dispatchSummary(c: DispatchCount): string {
  const stages = DISPATCH_STAGES.filter((s) => c.byStage[s].dispatches > 0).map((s) => `${s} ${c.byStage[s].dispatches}${c.byStage[s].empty ? ` (${c.byStage[s].empty} empty)` : ''}`);
  return `${c.dispatches} dispatches (${c.indirect} indirect, ${c.empty} empty) in ${c.computePasses} pass(es), ${c.encoders} encoder(s), ${c.clears} clears: ${stages.join(', ')}`;
}
