// Opt-in deep-contact recovery (STE-3739, 2026-12-04; docs/FINDINGS.md 2026-12-04 "A deep contact recovers 1% a
// step"): the GPU form of the 3D reference's Solver.deepAlpha, deepDepth and depenetrationSpeed (../ref/solver.ts,
// ../ref/manifold.ts, STE-3702), made by rewriting the normal row of evalContact (./wgsl-solve.ts CONTACT_EVAL_WGSL)
// in the solve and particle modules' text. A solver without it compiles the modules it did, byte for byte. The
// rewrite names the exact text it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved it.
//
// Why: a contact's normal row asks each step for (1 - alpha) of its step-start depth past the collision margin (the
// Taylor term C0 (1 - alpha), Eq. 18). At the default alpha 0.99 a part found 0.2 m deep comes back out at 1% of what
// is left a step, 2 mm at first: 100 steps (1.7 s at 60 Hz) to shed two thirds of it. Measured to the factor (0.9900 a
// step) on a heightfield, a static mesh and a fixed box, for a box, a capsule and compounds, at 10 and 30 iterations.
//
// - `alpha` (the reference's deepAlpha): the depth past `depth` is corrected at (1 - alpha) a step instead; the first
//   `depth` keeps the step's alpha, so resting contacts (within `depth` of the margin) are solved as before;
// - `speed` (depenetrationSpeed, m/s): the correction asked of a normal row in a step is at most speed·dt, so the faster
//   correction cannot throw a body out at more than that.
// Every contact solved through evalContact takes it: bodies, compound parts, meshes, heightfields and SDFs against
// them, and particles against bodies (their own primal). A speculative contact (a gap, C0 > 0) is never changed.

/** Opt-in deep-contact recovery (GpuSolverOptions.deepContacts, WorldOptions.deepContacts). */
export interface DeepContacts {
  /** The stabilization α of the depth past `depth`, in [0, 1] (the reference's deepAlpha). Absent: the step's α. */
  alpha?: number;
  /** m past the collision margin up to which the step's α applies, >= 0 (deepDepth). Default 0.01, the reference's. */
  depth?: number;
  /** m/s > 0: a normal row asks for at most speed·dt of correction a step (depenetrationSpeed). Absent: no cap. */
  speed?: number;
}

/** The reference's default deepDepth (m). */
export const DEEP_DEPTH = 0.01;

/** Throws unless `d` is a DeepContacts this solver takes (naming `what`); a frozen copy, or null when it changes nothing. `length`: the World's (./units.ts), for the default depth. */
export function checkDeepContacts(d: DeepContacts | undefined | null, what: string, length = 1): Readonly<Required<Pick<DeepContacts, 'depth'>> & DeepContacts> | null {
  if (d === undefined || d === null) return null;
  if (typeof d !== 'object') throw new Error(`${what}: deepContacts must be an object`);
  const finite = (x: unknown) => typeof x === 'number' && Number.isFinite(Math.fround(x));
  if (d.alpha !== undefined && !(finite(d.alpha) && d.alpha >= 0 && d.alpha <= 1)) throw new Error(`${what}: deepContacts.alpha must be a number in [0, 1], not ${String(d.alpha)}`);
  if (d.depth !== undefined && !(finite(d.depth) && d.depth >= 0)) throw new Error(`${what}: deepContacts.depth must be a finite number >= 0, not ${String(d.depth)}`);
  if (d.speed !== undefined && !(finite(d.speed) && d.speed > 0)) throw new Error(`${what}: deepContacts.speed must be a finite number > 0, not ${String(d.speed)}`);
  if (d.alpha === undefined && d.speed === undefined) return null;
  return Object.freeze({ depth: d.depth ?? DEEP_DEPTH * length, ...(d.alpha !== undefined ? { alpha: d.alpha } : {}), ...(d.speed !== undefined ? { speed: d.speed } : {}) });
}

/** An f32 literal of x (finite). */
const f32 = (x: number): string => {
  const s = String(Math.fround(x));
  return /[.e]/.test(s) ? s : `${s}.0`;
};

const EVAL = 'fn evalContact(k: Contact, basis: mat3x3f, friction: f32, A: PairBody, B: PairBody, alpha: f32) -> ContactEval {\n';
const NORMAL = '  let keep = 1.0 - alpha;\n  e.C = vec3f(\n    k.c0x * keep + dot(n, A.dLin)';

/**
 * The solve or particle module `code` (any module holding evalContact) with deep-contact recovery `d`; `code` itself
 * when `d` is null.
 */
export function deepContactsWGSL(code: string, d: ReturnType<typeof checkDeepContacts>): string {
  if (!d) return code;
  const at = code.split(EVAL);
  const rows = code.split(NORMAL);
  if (at.length !== 2 || rows.length !== 2) throw new Error(`deepContactsWGSL: the module holds evalContact ${at.length - 1} times and its normal row ${rows.length - 1} times, not once; update ./wgsl-deep-contacts.ts`);
  const header = [`const DEEP_DEPTH: f32 = ${f32(d.depth)};`];
  // The row keeps the default's c0 * keep + dot(...), and c0 is k.c0x itself, unchanged, where the option does not act
  // (a min and a max, no branch), so such a contact rounds as the default's does: a branch or select over the row moved
  // every contact's round-off, the compiler no longer fusing the default's product into the sum (STE-3739, FINDINGS
  // 2026-12-04 "`deepContacts` as a default"). The step's α is at most 0.999 with deepContacts (GpuSolver3D.step), so
  // keep >= 0.001
  const lines = ['  let keep = 1.0 - alpha;', '  // Deep contacts (./wgsl-deep-contacts.ts): the step-start depth past DEEP_DEPTH at DEEP_ALPHA, the correction at most DEPENETRATION_SPEED dt', '  var c0 = k.c0x;'];
  if (d.alpha !== undefined) {
    header.push(`const DEEP_ALPHA: f32 = ${f32(d.alpha)};`);
    // c0 * keep = -DEEP_DEPTH * keep + (k.c0x + DEEP_DEPTH) * (1 - DEEP_ALPHA) past DEEP_DEPTH
    lines.push('  c0 = c0 + min(c0 + DEEP_DEPTH, 0.0) * ((1.0 - DEEP_ALPHA) / keep - 1.0);');
  }
  if (d.speed !== undefined) {
    header.push(`const DEPENETRATION_SPEED: f32 = ${f32(d.speed)};`);
    lines.push('  c0 = max(c0, -DEPENETRATION_SPEED * params.dt / keep);');
  }
  lines.push('  e.C = vec3f(', '    c0 * keep + dot(n, A.dLin)');
  return rows.join(lines.join('\n')).split(EVAL).join(`${header.join('\n')}\n\n${EVAL}`);
}
