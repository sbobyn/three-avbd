// A real WebGPU device for the GPU tests, through Dawn (the `webgpu` devDependency): the same
// WGSL the browsers run, on this machine's GPU, with no browser. Without an adapter (CI, no
// GPU) `skip` holds the reason and gpuTest registers the test as skipped, never passed.
// Uncaptured device errors (WGSL compile or validation errors) fail the test.
import assert from 'node:assert/strict';
import { copyFileSync, existsSync, renameSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);
const errors: string[] = [];
const windows = process.platform === 'win32';
/**
 * Dawn's own options, separated by spaces in DAWN_OPTIONS. Vulkan by default on Windows (STE-4419): Dawn's D3D12 has only
 * FXC there, Microsoft's older shader compiler, which runs out of memory on the hull narrowphase. Browsers have DXC.
 */
const options = (process.env.DAWN_OPTIONS ?? (windows ? 'backend=vulkan' : '')).split(' ').filter(Boolean);
if (windows && options.includes('backend=vulkan')) {
  // Dawn 0.6.1 finds the Vulkan loader beside its own binary, or asks for it by a bare name, which Windows refuses (error 87)
  const beside = fileURLToPath(new URL(`dist/win32-${process.arch}/vulkan-1.dll`, import.meta.resolve('webgpu')));
  if (!existsSync(beside)) try {
    // Whole or not at all: test files start side by side
    copyFileSync(`${process.env.SystemRoot}\\System32\\vulkan-1.dll`, `${beside}.${process.pid}`);
    renameSync(`${beside}.${process.pid}`, beside);
  } catch { /* no loader, or another test file was first: requestAdapter tells */ }
}
/** Dawn, asked for the fast GPU by default: on a laptop with two, its Vulkan takes the integrated one otherwise. */
function openGpu(): GPU {
  const gpu = create(options), request = gpu.requestAdapter.bind(gpu);
  gpu.requestAdapter = (o) => request({ powerPreference: 'high-performance', ...o });
  return gpu;
}

export const { device, skip } = await (async (): Promise<{ device: GPUDevice | null; skip: string | false }> => {
  if (process.env.GPU_TESTS_SKIP) return { device: null, skip: 'GPU_TESTS_SKIP is set' };
  try {
    const gpu = openGpu();
    const adapter = await gpu.requestAdapter();
    if (!adapter) return { device: null, skip: 'no WebGPU adapter available' };
    if (windows) console.log(`GPU: ${adapter.info.device} (${adapter.info.description})`); // laptops there often have two
    const requiredFeatures = (['timestamp-query'] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
    // The solver's big scenes need more than the 128 MB default per storage binding; hull
    // contacts a ninth storage buffer per stage (GpuSolver3D.hulls)
    const requiredLimits = {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
    };
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    // The binding's async runner can outlive these wrappers; keep them reachable
    (globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
    device.onuncapturederror = (e) => errors.push(e.error.message);
    return { device, skip: false };
  } catch (e) {
    return { device: null, skip: `WebGPU unavailable: ${e instanceof Error ? e.message : String(e)}` };
  }
})();

// A separate Dawn instance, for tests that destroy their own device. The binding's async runner
// holds a raw pointer to the instance its GPU wrapper owns: once the wrapper is collected, a
// pending map or lost callback polls freed memory (SIGSEGV in InstanceBase::ProcessEvents).
// Every instance stays reachable for the life of the process.
const instances: GPU[] = [];
(globalThis as { __dawnInstances?: unknown }).__dawnInstances = instances;
export function createGpu(): GPU {
  const gpu = openGpu();
  instances.push(gpu);
  return gpu;
}

// Held steps (STE-3746, docs/FINDINGS.md 2026-12-04 "Step loops that never let a readback land"): after each test,
// one line with every World it stepped: held steps, as of that World's last landed counters readback, of its steps.
// A print only, never a failure (some tests hold steps on purpose). World.destroy is synchronous, so the count is the
// last landed readback's (contactStorage): a loop that never yields shows a readback step behind its step count.
interface HeldRecord { held: number | null; read: number; steps: number }
type WorldLike = { stepCount: number; contactStorage: { heldSteps: number | null; step: number }; destroy(): void };
let stepped: Map<WorldLike, HeldRecord | null> | null = null;
let watching: Promise<void> | null = null;
const record = (w: WorldLike): HeldRecord => ({ held: w.contactStorage.heldSteps, read: w.contactStorage.step, steps: w.stepCount });
function watchWorlds(): Promise<void> {
  watching ??= import('../src/lib/world.ts').then(({ World }) => {
    const proto = World.prototype as unknown as WorldLike & { step(o?: unknown): void };
    const step = proto.step, destroy = proto.destroy;
    proto.step = function (this: WorldLike, options?: unknown) {
      if (stepped && !stepped.has(this)) stepped.set(this, null);
      return step.call(this, options);
    };
    proto.destroy = function (this: WorldLike) {
      try {
        if (stepped?.get(this) === null) stepped.set(this, record(this));
      } catch { /* a print only */ }
      return destroy.call(this);
    };
  }).catch(() => {});
  return watching;
}
function reportHeld(): void {
  try {
    if (!stepped || stepped.size === 0) return;
    const parts = [...stepped].map(([w, r]) => { try { return r ?? record(w); } catch { return null; } })
      .filter((r): r is HeldRecord => r !== null && r.steps > 0)
      .map((r) => r.held === null ? `fixed storage, ${r.steps} steps` : `${r.held} of ${r.steps}${r.read < r.steps ? ` (read at ${r.read})` : ''}`);
    if (parts.length) console.log(`held steps: ${parts.join('; ')}`);
  } catch { /* a print only */ }
}

export function gpuTest(name: string, fn: (device: GPUDevice) => Promise<void>): void {
  test(name, { skip }, async () => {
    errors.length = 0;
    await watchWorlds();
    stepped = new Map();
    try {
      await fn(device!);
    } finally {
      reportHeld();
      stepped = null;
    }
    await device!.queue.onSubmittedWorkDone();
    assert.deepEqual(errors, [], 'uncaptured GPU errors');
  });
}
