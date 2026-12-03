// Run trial definitions (src/harness/trial.ts) in Node and write one JSON record per trial.
//   pnpm trials <set> [--out trials] [--machine name]      a named list from src/harness/trials.ts
//   pnpm trials --defs file.json [--out trials] [--machine name]   a JSON array of trial definitions
// Records are never overwritten, and the default `trials/` is untracked: copy one into docs/data/
// by hand to keep it, as with the other reports. A GPU backend needs a real hardware adapter
// (fallback, software and unidentified adapters are refused); a CPU-only list opens no device.
// Exit codes: 0 all completed · 1 a trial failed (records still written) · 2 usage · 3 GPU unavailable.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { assessAdapter } from '../src/comparison/interlocking-trial.ts';
import { backend } from '../src/harness/backend.ts';
import { runTrials, type TrialDef, type TrialEnvironment, type TrialHost } from '../src/harness/trial.ts';
import { trialSets } from '../src/harness/trials.ts';
import { writeTrialRecords } from '../src/harness/trial-write.ts';
import { gitProvenance } from './git-provenance.ts';

// Dawn's native event runner can keep Node alive after resources are released.
function exit(code: number): never { process.exit(code); }
function refuse(message: string, code = 2): never { console.error(message); return exit(code); }

const args = process.argv.slice(2);
const option = (name: string): string | undefined => {
  const i = args.indexOf(name);
  if (i < 0) return;
  if (!args[i + 1] || args[i + 1].startsWith('--')) refuse(`Missing value for ${name}`);
  return args.splice(i, 2)[1];
};
const outDir = option('--out') ?? 'trials', machine = option('--machine'), defsFile = option('--defs');
if (args.some((a) => a.startsWith('--')) || args.length > (defsFile ? 0 : 1)) refuse('Usage: trials <set> | --defs file.json  [--out dir] [--machine name]');
let defs: TrialDef[];
if (defsFile) {
  const parsed: unknown = JSON.parse(readFileSync(defsFile, 'utf8'));
  if (!Array.isArray(parsed)) refuse('--defs must be a JSON array of trial definitions');
  defs = parsed as TrialDef[];
} else {
  const name = args[0];
  if (!name || !Object.hasOwn(trialSets, name)) refuse(`Name a set: ${Object.keys(trialSets).join(', ')}`);
  defs = trialSets[name];
}
let needsDevice: boolean;
try { needsDevice = defs.some((d) => backend(d.backend).needsDevice); } catch (e) { refuse((e as Error).message); }

const git = gitProvenance(fileURLToPath(new URL('..', import.meta.url)));
const environment: TrialEnvironment = {
  date: new Date().toISOString(),
  // Unknown provenance (a source archive) is null, never a guessed revision; the fields are the comparison reports'
  revision: git.head, dirty: git.dirty, gitProvenance: git.source === 'git' ? 'git' : `unknown: ${git.reason}`,
  adapter: null,
  runner: `headless: Node ${process.version}${needsDevice ? ', Dawn (webgpu package)' : ', no GPU device'}; no browser, no rendering${machine ? `; machine ${machine}` : ''}`,
};

// Instance, adapter and device stay reachable for the whole run: a collected Dawn instance leaves
// pending native callbacks polling freed memory (see tests-gpu/device.ts).
const keep: unknown[] = [];
(globalThis as { __trialsDawn?: unknown }).__trialsDawn = keep;
const gpuErrors: string[] = [];
let device: GPUDevice | undefined;
try {
  if (needsDevice) {
    const { create, globals } = await import('webgpu').catch(() => refuse('The webgpu (Dawn) package could not be loaded: nothing ran', 3));
    Object.assign(globalThis, globals);
    const gpu = create([]);
    keep.push(gpu);
    const adapter = await gpu.requestAdapter();
    if (!adapter) refuse('No WebGPU adapter available: nothing ran', 3);
    keep.push(adapter);
    const assessment = assessAdapter((adapter as { info?: unknown }).info, (adapter as { isFallbackAdapter?: unknown }).isFallbackAdapter);
    if (!assessment.ok) refuse(`${assessment.reason}: nothing ran`, 3);
    const { vendor, architecture, device: name, description } = assessment.record!;
    environment.adapter = [vendor, architecture, name, description].filter(Boolean).join(' · ');
    device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize, maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage } });
    keep.push(device);
    device.addEventListener('uncapturederror', (e) => gpuErrors.push(e.error.message));
    void device.lost.then((info) => { if (info.reason !== 'destroyed') gpuErrors.push(`Device lost: ${info.message}`); });
  }
  const host: TrialHost = { environment, ...(device ? { device } : {}) };
  const records = await runTrials(defs, host, console.log);
  // A trial that finished while the device reported errors did not really complete
  if (gpuErrors.length) for (const r of records) {
    r.status = 'failed';
    r.error = `GPU error: ${gpuErrors[0]}`;
  }
  for (const name of writeTrialRecords(outDir, records)) console.log(`wrote ${outDir}/${name}`);
  for (const r of records) console.log(`${r.trial.id}: ${r.status}${r.error ? ` (${r.error})` : ''}`);
  process.exitCode = records.some((r) => r.status !== 'completed') ? 1 : 0;
} catch (e) {
  console.error((e as Error).message);
  process.exitCode = 1;
} finally {
  device?.destroy();
}
exit(process.exitCode ?? 0);
