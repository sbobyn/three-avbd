// Capture G7 hanging-chain loads. Optional per-step records stay outside the checkout.
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gitProvenance } from '../scripts/git-provenance.ts';
import { sceneHash } from '../src/comparison/scenes.ts';
import { acquireOwnedGpu, checkOutputTarget } from './qualification.ts';
import { loadScene, RATIOS } from './stability-core.ts';
import { traceChain } from './chain-load.ts';

async function main() {
  const args = process.argv.slice(2);
  const [out] = args.filter(a => !a.startsWith('--'));
  if ((out && !out.endsWith('.json')) || args.some(a => a !== out && a !== '--support')) {
    throw new Error('Usage: tools/chain-trace.ts [--support] [output.json]');
  }
  if (out) checkOutputTarget(out);
  const gravityWarmStart = args.includes('--support');
  const source = gitProvenance(fileURLToPath(new URL('..', import.meta.url)));
  const keep: unknown[] = [];
  (globalThis as { __dawn?: unknown }).__dawn = keep;
  const gpu = await acquireOwnedGpu(keep, process.platform === 'darwin' ? 'metal' : 'vulkan');
  console.log(source, gpu.adapter);
  const trials = [];
  try {
    for (const ratio of RATIOS) {
      const frames: object[] = [];
      const result = await traceChain(gpu.device, ratio, { gravityWarmStart }, ({ state, ...row }) => {
        if (out) frames.push({ ...row, state: Array.from(state) });
      });
      gpu.guard();
      const { worst, tipStep, firstGap, firstTip, lastGap, verdict, metrics, initial, final } = result;
      const row = { ratio, gravityWarmStart, hash: sceneHash(loadScene('chain-heavy', ratio)) };
      console.log(JSON.stringify({ ...row, verdict, ...metrics, worst, tipStep, firstGap, firstTip, lastGap,
        firstN: initial[0], lastN: final[0] }));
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
