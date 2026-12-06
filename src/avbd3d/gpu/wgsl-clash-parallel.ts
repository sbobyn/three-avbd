// Opt-in clashFallback 'parallel' (STE-3768, 2026-12-05; docs/API.md "Clashing-colour fallback"; docs/FINDINGS.md
// 2026-12-05 "`clashFallback: 'parallel'`"): a colour holding a pending body (one the Jones-Plassmann colouring left
// clashing) is launched and solved like any other colour, as before STE-2858 (82fb1d3): its bucket's parallel
// workgroups, no serial chunk loop, no storage barriers between chunks. Made by rewriting clashingColor in the solve
// and particle modules' text so no colour is ever serial; primal, primalSparse, primalParticles and the direct
// variants appended to the rewritten text all ask it. The solver writes the matching dispatch arguments
// (./solver.ts createPipelines). A solver without it compiles the modules it did, byte for byte. The rewrite names
// the exact text it replaces and fails loudly if a later edit moved it.
//
// What it gives up: two connected bodies of one colour in different workgroups read and write each other's poses
// unordered within that colour's pass (a Jacobi-style update with a data race), so the clashing bodies' results are
// not repeatable from run to run. STE-2858's serial order exists to remove exactly that.

const CLASHING =
  'fn clashingColor(c: u32) -> bool {\n' +
  '  return (counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) != 0u;\n' +
  '}\n';

const NEVER_SERIAL =
  'fn clashingColor(c: u32) -> bool {\n' +
  "  // clashFallback 'parallel' (./wgsl-clash-parallel.ts): a clashing colour runs as any other, never serially\n" +
  '  return false;\n' +
  '}\n';

/** The solve or particle module `code` (any module holding clashingColor) with no serial colours when `on`; `code` itself otherwise. */
export function clashParallelWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const parts = code.split(CLASHING);
  if (parts.length !== 2) throw new Error(`clashParallelWGSL: the module holds clashingColor ${parts.length - 1} times, not once; update ./wgsl-clash-parallel.ts`);
  return parts.join(NEVER_SERIAL);
}

/** The text the option replaces and what replaces it (for tests). */
export const CLASH_PARALLEL_REWRITE = Object.freeze({ from: CLASHING, to: NEVER_SERIAL });
