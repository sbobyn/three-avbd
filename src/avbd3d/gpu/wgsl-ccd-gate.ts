// CCD only on steps that need it (STE-3760, opt-in: GpuSolverOptions.ccdSkipQuiet; docs/API.md "CCD: quiet steps run
// the plain kernels"). With CCD's variants compiled (./wgsl-ccd.ts), a step where no body moves fast enough for CCD
// to pad anything runs the kernels a solver without CCD runs: the plain broadphase walk (findPairs, findFixedLarge),
// the plain narrowphase and the plain geometryContacts. A step where some body does runs CCD's, as without the option.
//
// The decision is the GPU's, made each step with no readback: gridCount (one thread a body, in every detecting step)
// marks the step when a dynamic body's speed plus its farthest point's turn, |v| + |ω|·r, is over the CCD speed (with
// a 0.1% margin for round-off; over half of it with ccdDynamic, whose pads take a pair's relative motion), or when a
// fixed body moves or turns at all (CCD pads against a fixed body's surface motion, at any speed of it). The mark is a
// countdown in counter word C_CCD_GATE: set to 2 by a mark, lowered by 1 by beginFrame in each detecting step (a
// manifold-reuse step leaves it), so the step after a marked one runs CCD's kernels too. That step clears the impact
// bit (CCD_IMPACT_BIT) and its zero warm start from the contacts a marked step made, so a plain step never meets one.
//
// Both pipelines of a gated kernel are dispatched; each returns at its first line unless the step is its own (a
// uniform branch on one counter word). A plain twin is the module the stage compiles with CCD off, plus that line,
// so on an unmarked step the collision is the plain module's, bit for bit. Not gated: beginFrame, gridCount (they
// carry the mark), gridScatter, the contacts module's hash insert and manifold reuse, emitStaged, and the turn check
// after the solve (./ccd-turn.ts), which acts only on a body whose own turn this step passed the CCD speed. Particles
// are never counted: particleCcd's pads are its own and run in both pipelines.
//
// Off (the default), nothing here is compiled and the counter block is the size it was.

import { COUNTER_WORDS } from '../../core/gpu-layout.ts';
import { SHAPE_PARTICLE } from './layout.ts';

/** The counter word holding the gate's countdown (past particleCcd's two words, which may be absent). */
export const C_CCD_GATE = COUNTER_WORDS + 2;
/** The counter block's words with the gate. */
export const CCD_GATE_COUNTER_WORDS = COUNTER_WORDS + 3;
/** The kernels that run as a CCD pipeline and a plain twin. */
export const CCD_GATED_ENTRIES = ['findPairs', 'findFixedLarge', 'narrowphase', 'geometryContacts'] as const;

/** Replace `from` in `code` by `to`, exactly once (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string): string {
  const count = code.split(from).length - 1;
  if (count !== 1) throw new Error(`ccdSkipQuiet: the module holds ${what} ${count} times, not once; update ./wgsl-ccd-gate.ts`);
  return code.split(from).join(to);
}

const GATE_WGSL = /* wgsl */ `
// ccdSkipQuiet (STE-3760, ./wgsl-ccd-gate.ts): whether this step runs CCD's kernels
const C_CCD_GATE = ${C_CCD_GATE}u;
fn ccdGateOn() -> bool {
  return atomicLoad(&counters[C_CCD_GATE]) != 0u;
}
`;

/** The entry point's first line, as every built-in module declares it. */
const entry = (name: string) => `fn ${name}(@builtin(global_invocation_id) gid: vec3u) {\n`;

/** The gated entries `code` declares, each returning at once unless the step is CCD's (`ccd`) or plain (`!ccd`). */
function gateEntries(code: string, ccd: boolean): string {
  let s = code;
  let any = false;
  for (const name of CCD_GATED_ENTRIES) {
    if (!s.includes(entry(name))) continue;
    any = true;
    s = rewrite(s, entry(name), entry(name) + `  if (${ccd ? '!' : ''}ccdGateOn()) { return; } // ccdSkipQuiet: ${ccd ? 'a CCD step only' : 'a plain step only'}\n`, `${name}'s entry`);
  }
  return any ? s + GATE_WGSL : code;
}

/** Whether `code` is one of CCD's variants (./wgsl-ccd.ts: the broadphase, contacts or geometry module). */
export const isCcdModule = (code: string): boolean => code.includes('fn ccdMover(');

/**
 * A CCD module `code` with the gate: its gated entries run on marked steps only; the broadphase's beginFrame counts
 * the mark down and gridCount marks the step. `dynamic`: GpuSolverOptions.ccdDynamic (pads at relative motion).
 */
export function ccdGateWGSL(code: string, dynamic: boolean): string {
  let s = gateEntries(code, true);
  if (!s.includes('fn gridCount(')) return s;
  s = rewrite(
    s,
    'fn beginFrame() {\n',
    'fn beginFrame() {\n  // ccdSkipQuiet: a detecting step counts the mark down (a manifold-reuse step runs no broadphase and leaves it)\n' +
      '  if ((params.flags & FLAG_REUSE_MANIFOLDS) == 0u) { let g = atomicLoad(&counters[C_CCD_GATE]); atomicStore(&counters[C_CCD_GATE], select(0u, g - 1u, g > 0u)); }\n',
    'beginFrame',
  );
  s = rewrite(
    s,
    entry('gridCount'),
    entry('gridCount') + '  // ccdSkipQuiet: every enabled body (the large ones too) may mark the step as CCD\'s\n  if (gid.x < params.bodyCount && bodyEnabled(gid.x)) { ccdGateMark(gid.x); }\n',
    'gridCount',
  );
  return s + /* wgsl */ `
/**
 * ccdSkipQuiet: mark this step and the next as CCD's when body i could be padded: dynamic (not a particle) with its
 * speed and farthest point's turn over the CCD speed (less 0.1%${dynamic ? '; half of it with ccdDynamic' : ''}), or fixed and moving or turning.
 */
fn ccdGateMark(i: u32) {
  let t = params.fineGrid.w;
  if (!(t > 0.0) || bodies[i].angVel.w == ${SHAPE_PARTICLE}.0) { return; }
  let v = length(bodies[i].vel.xyz);
  let w = length(bodies[i].angVel.xyz);
  let fast = select(v > 0.0 || w > 0.0, v + w * bodies[i].moment.w > t * ${dynamic ? '0.4995' : '0.999'}, bodies[i].size.w > 0.0);
  if (fast && atomicLoad(&counters[C_CCD_GATE]) < 2u) { atomicMax(&counters[C_CCD_GATE], 2u); }
}
`;
}

/** A plain module `code` (the stage's text with CCD off) whose gated entries run on unmarked steps only. */
export function ccdPlainTwinWGSL(code: string): string {
  return gateEntries(code, false);
}
