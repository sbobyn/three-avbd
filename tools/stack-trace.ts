// G7 box loads and a direct-support control. Optional per-step traces, outside the checkout.
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gitProvenance } from '../scripts/git-provenance.ts';
import { sceneHash } from '../src/comparison/scenes.ts';
import { acquireOwnedGpu, checkOutputTarget } from './qualification.ts';
import { AVBD_CONFIGS } from './qualification-core.ts';
import { RATIOS } from './stability-core.ts';
import { stackScene, traceStack } from './stack-load.ts';

async function main() {
  const args = process.argv.slice(2);
  const paths = args.filter(a => !a.startsWith('--'));
  const [out] = paths;
  if (paths.length > 1 || (out && !out.endsWith('.json')) || (args.includes('--support') && args.includes('--compare')) ||
    args.some(a => a !== out && a !== '--support' && a !== '--direct' && a !== '--compare')) {
    throw new Error('Usage: tools/stack-trace.ts [--support | --compare] [--direct] [output.json]');
  }
  if (out) checkOutputTarget(out);
  const directOnly = args.includes('--direct');
  const modes = args.includes('--compare') ? [false, true] : [args.includes('--support')];
  const source = gitProvenance(fileURLToPath(new URL('..', import.meta.url)));
  const keep: unknown[] = [];
  (globalThis as { __dawn?: unknown }).__dawn = keep;
  const gpu = await acquireOwnedGpu(keep, process.platform === 'darwin' ? 'metal' : 'vulkan');
  console.log(source, gpu.adapter);
  const trials = [];
  try {
    const cases = directOnly ? [] : RATIOS.map(ratio => ({ ratio: Number(ratio), direct: false }));
    cases.push({ ratio: 1000, direct: true });
    for (const gravityWarmStart of modes) for (const { ratio, direct } of cases) for (const { margin } of Object.values(AVBD_CONFIGS)) {
      const scene = stackScene(ratio, direct);
      const frames: object[] = [];
      const result = await traceStack(gpu.device, scene, margin, { gravityWarmStart }, ({ state, ...row }) => {
        if (out) frames.push({ ...row, state: Array.from(state) });
      });
      gpu.guard();
      const { firstDepth, firstUnloaded, firstMissing, firstSlip, verdict } = result;
      const row = { gravityWarmStart, direct, ratio, margin, hash: sceneHash(scene) };
      console.log(JSON.stringify({ ...row, verdict, firstDepth, firstUnloaded, firstMissing, firstSlip,
        ...result.metrics, firstN: result.initial.at(-1), lastN: result.final.at(-1), maxN: result.peak.at(-1) }));
      if (out) trials.push({ ...row, ...result, frames });
    }
  } finally {
    const errors = await gpu.close();
    gpu.guard();
    if (errors.length) throw new Error(errors.join(', '));
  }
  if (out) writeFileSync(out, JSON.stringify({ source, adapter: gpu.adapter, trials }) + '\n', { flag: 'wx' });
}
try { await main(); process.exit(0); }
catch (e) { console.error(e); process.exit(1); }
