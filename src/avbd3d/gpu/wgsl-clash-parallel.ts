// STE-3768. The parallel fallback retains the ordinary dispatch size. For a small
// clashing rigid or mesh-contact particle bucket, workgroup zero alone runs
// the barrier-ordered chunks. Bound the serial work to 32 chunks (eight
// lanes per body at most). Ordinary particle modules keep full parallelism.
export const ORDERED_BUCKET_LIMIT = 256;

const CLASHING =
  'fn clashingColor(c: u32) -> bool {\n' +
  '  return (counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) != 0u;\n' +
  '}\n';

const NEVER_SERIAL =
  'fn clashingColor(c: u32) -> bool {\n' +
  "  // clashFallback 'parallel' (./wgsl-clash-parallel.ts): a clashing colour runs as any other, never serially\n" +
  '  return false;\n' +
  '}\n';

const bounded = (count: string) => `fn clashingColor(c: u32) -> bool {
  if ((counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) == 0u) { return false; }
  let count = ${count};
  return count <= ${ORDERED_BUCKET_LIMIT}u;
}
`;
const BOUNDED = bounded('color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c]');
const MESH_BUCKET = bounded('particleBucket(c).y');
const MESH_CHUNKS = '  let threads = workgroupUniformLoad(&serialThreads);\n  for (var chunk = 0u;';
const CHUNKS = 'if (serial != 0u) { primalChunks(pc.color, lid.x); }';
const OWNER = 'if (serial != 0u) { if (wid.x == 0u) { primalChunks(pc.color, lid.x); } }';

function replaceOnce(code: string, anchor: string, replacement: string, name: string): string {
  const parts = code.split(anchor);
  if (parts.length !== 2) throw new Error(`clashParallelWGSL: the module holds ${name} ${parts.length - 1} times, not once; update ./wgsl-clash-parallel.ts`);
  return parts.join(replacement);
}

export function clashParallelWGSL(code: string, on: boolean, mesh = false): string {
  if (!on) return code;
  const particles = code.includes('fn primalParticles(');
  // STE-4435. A four-particle contact can connect two chunks of one
  // unfinished colour. Only the indirect entry lacks the owner check.
  if (particles && mesh) {
    const ordered = replaceOnce(code, CLASHING, MESH_BUCKET, 'clashingColor');
    return replaceOnce(ordered, MESH_CHUNKS, '  if (wid.x != 0u) { return; }\n' + MESH_CHUNKS, 'indirect particle owner');
  }
  const variant = replaceOnce(code, CLASHING, particles ? NEVER_SERIAL : BOUNDED, 'clashingColor');
  // primalDirect already checks wid.x and primalSparse has only one workgroup.
  return particles ? variant : replaceOnce(variant, CHUNKS, OWNER, 'indirect primal owner');
}

export const CLASH_PARALLEL_REWRITE = Object.freeze({ from: CLASHING, to: NEVER_SERIAL, bounded: BOUNDED, chunks: CHUNKS, owner: OWNER });
