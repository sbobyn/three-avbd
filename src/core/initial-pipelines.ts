/** A single World.create owns these requests until its stages have been constructed.
 * Only explicit layouts qualify: bind groups can then be made before the pipelines exist.
 * No device state is patched, and a rejected batch publishes no pipelines. */
export class InitialPipelines {
  private readonly requests: { descriptor: GPUComputePipelineDescriptor; install: (pipeline: GPUComputePipeline) => void }[] = [];
  readonly ready: (() => void)[] = [];

  add(descriptor: GPUComputePipelineDescriptor, install: (pipeline: GPUComputePipeline) => void): void {
    this.requests.push({ descriptor, install });
  }

  async compile(device: GPUDevice): Promise<void> {
    // A wrapper can throw synchronously. Make that a rejection too, so every request has a handler.
    const pipelines = await Promise.all(this.requests.map(async ({ descriptor }) => device.createComputePipelineAsync(descriptor)));
    this.requests.forEach(({ install }, i) => install(pipelines[i]));
    for (const finish of this.ready) finish();
  }
}

/** Shared by the synchronous solvers and the initial asynchronous World build. */
export function makePipelines<K extends string>(device: GPUDevice, target: Record<K, GPUComputePipeline>,
  layout: GPUPipelineLayout, module: GPUShaderModule, entries: readonly K[], initial?: InitialPipelines, prefix = ''): void {
  for (const entryPoint of entries) {
    const descriptor = { label: prefix + entryPoint, layout, compute: { module, entryPoint } };
    if (initial) initial.add(descriptor, pipeline => { target[entryPoint] = pipeline; });
    else target[entryPoint] = device.createComputePipeline(descriptor);
  }
}
