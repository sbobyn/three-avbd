import { copyFileSync, existsSync, renameSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/** Select the fast GPU by default. On a laptop Vulkan can otherwise choose the integrated one.
 * Pass in the binding so CLIs can validate their arguments before loading Dawn. */
export function openDawn(create: typeof import('webgpu').create, options: string[]): GPU {
  if (process.platform === 'win32' && options.includes('backend=vulkan')) {
    // Dawn 0.6.1 finds the Vulkan loader beside its own binary, or asks for it by a bare name, which Windows refuses (error 87)
    const beside = fileURLToPath(new URL(`dist/win32-${process.arch}/vulkan-1.dll`, import.meta.resolve('webgpu')));
    if (!existsSync(beside)) try {
      // Whole or not at all: test files start side by side
      copyFileSync(`${process.env.SystemRoot}\\System32\\vulkan-1.dll`, `${beside}.${process.pid}`);
      renameSync(`${beside}.${process.pid}`, beside);
    } catch { /* no loader, or another test file was first: requestAdapter tells */ }
  }
  const gpu = create(options), request = gpu.requestAdapter.bind(gpu);
  gpu.requestAdapter = (o) => request({ powerPreference: 'high-performance', ...o });
  return gpu;
}
