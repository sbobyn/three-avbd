// Opt-in clashing-colour fallback by chunks (GpuSolverOptions.clashFallback 'chunks', STE-3768,
// 2026-12-05; docs/API.md "Clash fallback"): variants of the built-in topology, solve and particle
// modules, made by rewriting named text in them, as ./wgsl-exact-spin.ts does. A solver without the
// option compiles the modules it did, byte for byte. Each rewrite names the exact text it replaces and
// fails loudly if a later edit moved it.
//
// Today a colour whose colouring left a pending body (no free colour under the cap, or left by the
// rounds) runs in one workgroup, its chunks one after another (wgsl-solve.ts primalChunks): correct,
// but the whole colour loses its parallelism for a handful of bodies. The colouring's invariant is that
// a body that is not pending has no neighbour of its own bucket colour that is not pending either
// (colorMark marks the lower-priority end of every same-colour edge; a round settles a pending body only
// in a colour its settled neighbours leave free), so every same-colour edge has a pending end. Call a
// body dirty when it is pending or has a pending neighbour in its bucket colour, and a chunk dirty when
// it holds a dirty body. A body in a clean chunk then has no neighbour in its colour at all: its solve
// reads only poses of other colours, which no workgroup of this dispatch writes. A dirty body's
// same-colour neighbours are dirty too, so the dirty chunks read and write among themselves only.
//
// The variant launches a clashing colour's part with one workgroup more than its chunks (args):
// workgroup 0 runs the dirty chunks in order, a storageBarrier after each, exactly as the present
// fallback runs them; workgroup w ≥ 1 runs chunk w − 1 in parallel when it is clean, and nothing when it
// is dirty. The result is the present fallback's to the bit (the clean chunks' order never mattered),
// with no extra dispatch. colorScatter marks the dirty chunks in a bitmap after the colour histogram
// (one bit per bucket slot, set at a chunk's first slot): a pending body marks its own chunk and those of
// its neighbours in its bucket colour (their slots are known once the histogram is scanned), and every
// other body does nothing more than read its own state, so a step with nothing pending costs only the
// clearing. colorCount clears it in the same step, so it never outlives the colouring that made it.

import { COLOR_WG } from '../../core/gpu-layout.ts';
import { PRIMAL_LANES_WGSL } from './layout.ts';

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`clashChunksWGSL: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-clash-chunks.ts`);
  return parts.join(to);
}

/** The bitmap's first word in the colour buffer: right after the histogram's total. */
const BITMAP = 'params.colorHistOffset + MAX_COLORS * params.colorGroups + 1u';

/** Words of the dirty-chunk bitmap for `colorGroups` histogram workgroups of COLOR_WG bodies: one bit per slot. */
export const clashChunkWords = (colorGroups: number): number => (colorGroups * COLOR_WG) / 32;

// --- Topology ------------------------------------------------------------------------------

const COUNT_HEAD = '  if (lid.x < MAX_COLORS) { atomicStore(&hist[lid.x], 0u); }\n  let b = gid.x;\n';

const SCATTER_TAIL = ', 1u << (col & 31u)); }\n}\n';

function topologyHelpers(loop: string, particles: boolean): string {
  const hist = particles ? 'histIndex(col, g)' : 'col * params.colorGroups + g';
  const part = particles
    ? `  let p = particleGroup();
  if (group >= p) {
    let h = params.colorHistOffset + MAX_COLORS * p;
    return vec2u(atomicLoad(&color[h + col * (params.colorGroups - p)]), atomicLoad(&color[h + (col + 1u) * (params.colorGroups - p)]));
  }
`
    : '';
  return `
// --- Clash fallback by chunks (./wgsl-clash-chunks.ts) -------------------------------------
${PRIMAL_LANES_WGSL}
/** A colour state's bucket colour (an uncoloured body is solved in the cap's last colour). */
fn clashBucket(s: u32) -> u32 {
  let c = s & 0xffu;
  return select(c, params.colorCap - 1u, c == NO_COLOR);
}

/** The bucket part (first slot, end slot) holding colour col's bodies of histogram workgroup \`group\`. */
fn clashPart(col: u32, group: u32) -> vec2u {
${part}  return vec2u(atomicLoad(&color[params.colorStartOffset + col]), atomicLoad(&color[params.colorStartOffset + col + 1u]));
}

/** Mark dirty the primal chunk holding \`slot\` of colour col's part for histogram workgroup \`group\`. */
fn markChunkAt(col: u32, slot: u32, group: u32) {
  let part = clashPart(col, group);
  let per = 64u / lanesFor(part.y - part.x);
  let first = part.x + (slot - part.x) / per * per;
  atomicOr(&color[${BITMAP} + (first >> 5u)], 1u << (first & 31u));
}

/** A pending body b (bucket colour col, at \`slot\`) marks its own chunk and its neighbours' in col; any other body, nothing. */
fn markClashChunk(b: u32, col: u32, slot: u32, group: u32) {
  if ((state(0u, b) & PENDING) == 0u) { return; }
  markChunkAt(col, slot, group);
  ${loop}; e++) {
    let j = neighbour(b, e);
    if (j < 0 || clashBucket(state(0u, u32(j))) != col) { continue; }
    // j's slot as colorScatter gives it: its workgroup's offset for col plus its rank there
    let g = u32(j) / COLOR_WG;
    markChunkAt(col, atomicLoad(&color[params.colorHistOffset + ${hist}]) + state(params.stateBOffset, u32(j)), g);
  }
}
`;
}

/**
 * The built-in topology module `code` (after the bending, aero and tet rewrites, which it reads the
 * neighbour loop from) with the dirty-chunk bitmap when `on`; `code` itself otherwise. `particles`: the
 * solver's histogram is the particle layout (wgsl-topology.ts PARTICLE_HISTOGRAM_WGSL).
 */
export function clashChunksTopologyWGSL(code: string, on: boolean, particles: boolean): string {
  if (!on) return code;
  // The neighbour loop as this module writes it (the bending variant walks 3 entries a constraint)
  const loop = /for \(var e = (?:3u \* )?atomicLoad\(&adj\[b\]\); e < (?:3u \* )?atomicLoad\(&adj\[b \+ 1u\]\)/.exec(code);
  if (!loop) throw new Error('clashChunksWGSL: the topology module holds no neighbour loop; update ./wgsl-clash-chunks.ts');
  let s = rewrite(
    code,
    COUNT_HEAD,
    COUNT_HEAD + `  // The dirty-chunk bitmap (./wgsl-clash-chunks.ts): cleared before colorScatter marks it
  if (gid.x < params.colorGroups * (COLOR_WG / 32u)) { atomicStore(&color[${BITMAP} + gid.x], 0u); }
`,
    "colorCount's head",
  );
  s = rewrite(s, SCATTER_TAIL, `, 1u << (col & 31u)); }\n  markClashChunk(b, col, slot, wid.x);\n}\n`, "colorScatter's clashing-colour mark");
  return s + topologyHelpers(loop[0], particles);
}

// --- Rigid primal --------------------------------------------------------------------------

const PRIMAL_CALL = '  if (serial != 0u) { primalChunks(pc.color, lid.x); }\n  else { primalColor(pc.color, lid.x, wid.x, 0u); }';

/** Workgroup lists shared by both primal variants (one module each). */
const DIRTY_LIST = `
// --- Clash fallback by chunks (./wgsl-clash-chunks.ts) -------------------------------------
var<workgroup> clashFlags: array<u32, 64>;
var<workgroup> clashList: array<u32, 64>;
var<workgroup> clashCount: u32;

/** Whether chunk \`chunk\` of the part starting at slot \`start\` with \`count\` bodies holds a dirty body. */
fn dirtyChunk(start: u32, count: u32, chunk: u32) -> bool {
  let first = start + chunk * (64u / lanesFor(count));
  return (color[${BITMAP} + (first >> 5u)] & (1u << (first & 31u))) != 0u;
}
`;

/**
 * Colour c's part (first slot \`start\`, \`count\` bodies, \`chunks\` chunks), clashing: workgroup 0 runs
 * the dirty chunks in order with a storageBarrier after each (the present fallback's order); workgroup
 * w ≥ 1 runs chunk w - 1 when it is clean.
 */
const dirtyChunks = (name: string, solve: string, bucket: string) => `
fn ${name}(c: u32, local: u32, group: u32) {
  let part = ${bucket};
  let chunks = groupsFor(part.y * lanesFor(part.y));
  if (group > 0u) {
    if (local == 0u) { clashCount = select(0u, 1u, group - 1u < chunks && !dirtyChunk(part.x, part.y, group - 1u)); }
    if (workgroupUniformLoad(&clashCount) != 0u) { ${solve}(c, local, group - 1u, 0u); }
    return;
  }
  // serialThreads holds the part's chunk count here (the caller's lane 0 set it)
  let uniformChunks = workgroupUniformLoad(&serialThreads);
  for (var base = 0u; base < uniformChunks; base += 64u) {
    clashFlags[local] = select(0u, 1u, base + local < chunks && dirtyChunk(part.x, part.y, base + local));
    workgroupBarrier();
    if (local == 0u) {
      var n = 0u;
      for (var k = 0u; k < 64u; k++) {
        if (clashFlags[k] != 0u) { clashList[n] = base + k; n++; }
      }
      clashCount = n;
    }
    let n = workgroupUniformLoad(&clashCount);
    for (var k = 0u; k < n; k++) {
      ${solve}(c, local, clashList[k], 1u);
      // Every pose write in this chunk is visible before the next dirty chunk reads neighbours.
      storageBarrier();
    }
  }
}
`;

/**
 * The built-in solve module `code` (any variant) with the rigid primal's clashing colours run by
 * chunks when `on`; `code` itself otherwise.
 */
export function clashChunksSolveWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const s = rewrite(
    code,
    PRIMAL_CALL,
    '  if (serial != 0u) {\n' +
      '    if (lid.x == 0u) {\n' +
      '      let count = color[params.colorStartOffset + pc.color + 1u] - color[params.colorStartOffset + pc.color];\n' +
      '      serialThreads = groupsFor(count * lanesFor(count));\n' +
      '    }\n' +
      '    primalDirtyChunks(pc.color, lid.x, wid.x);\n' +
      '  }\n' +
      '  else { primalColor(pc.color, lid.x, wid.x, 0u); }',
    "primal's clashing-colour call",
  );
  return s + DIRTY_LIST + dirtyChunks('primalDirtyChunks', 'primalColor', 'vec2u(color[params.colorStartOffset + c], color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c])');
}

// --- Particle primal -----------------------------------------------------------------------

const PARTICLE_SERIAL =
  '  let threads = workgroupUniformLoad(&serialThreads);\n' +
  '  for (var chunk = 0u; chunk < groupsFor(threads); chunk++) {\n' +
  '    particleColor(pc.color, lid.x, chunk, 1u);\n' +
  '    storageBarrier();\n' +
  '  }\n' +
  '}\n';

/**
 * The particle primal module `code` (./wgsl-particles.ts, any variant, without the direct primal) with
 * its clashing colours run by chunks when `on`; `code` itself otherwise.
 */
export function clashChunksParticlesWGSL(code: string, on: boolean): string {
  if (!on) return code;
  // primalParticles left serialThreads at the part's threads; the chunk loop wants its chunks
  const s = rewrite(
    code,
    PARTICLE_SERIAL,
    '  if (lid.x == 0u) { serialThreads = groupsFor(serialThreads); }\n  particleDirtyChunks(pc.color, lid.x, wid.x);\n}\n',
    "primalParticles' clashing-colour loop",
  );
  return s + DIRTY_LIST + dirtyChunks('particleDirtyChunks', 'particleColor', 'particleBucket(c)');
}

// --- Arguments -----------------------------------------------------------------------------

/** The args kernel's rigid colour launch: a clashing colour gets one workgroup more than its chunks with the option. */
export const clashChunksRigidArgs = (on: boolean): string => (on ? 'select(n, n + 64u, clashing)' : 'select(n, 64u, clashing)');

/** The args kernel's particle colour launch, likewise. */
export const clashChunksParticleArgs = (on: boolean): string =>
  on ? 'select(colorThreads(pn), colorThreads(pn) + 64u, clashing && pn > 0u)' : 'select(colorThreads(pn), 64u, clashing && pn > 0u)';
