// Open speculative rows add no stiffness (STE-3760, opt-in: GpuSolverOptions.ccdInertOpenRows; docs/API.md "CCD:
// open rows without stiffness"; docs/FINDINGS.md 2026-12-08 "`ccd`'s heavy-on-light rebound"). A rewrite of the
// built-in solve module: a solver without the option compiles the module it did, byte for byte.
//
// Why: the primal adds each contact row's penalty to the body's 6×6 system whatever the row's force (as the reference,
// ../ref/manifold.ts updatePrimal, and upstream avbd-demo do: there a row without force is a contact that has just
// come apart). Under CCD a row can be open for the whole step: a speculative contact whose gap the body never closes.
// Such a row stiffens the body along its normal with no force; a heavy body falling fast onto a light one resting on
// the ground gets one against the ground (its sweep reaches through the light body) and leaves the step bouncing
// (5.38 m/s at 30 m/s and a density ratio of 10, against 1.70 without CCD). With the option, a row that CCD padded
// and that was open at the step's start, and whose normal force is 0 in this iteration, adds none of its three
// penalties to the system. A row that closes during the solve pushes and stiffens as before. "Padded and open": CCD
// stores such a row's C0 normal as (gap + margin) / (1 − α) (./wgsl-ccd.ts; over 1 m at α 0.99), so C0·(1 − α) is
// over the margin; an ordinary row apart at the step's start stores gap + margin and is left as it was (Jointed Drop
// holds about 180,000 of those in its first 100 steps, sampled every 10th, against 199 padded ones:
// scripts/ccd-heavy-on-light.ts `openrows`). Only while CCD is on this step (Params.fineGrid.w, the CCD threshold,
// over 0); rigid bodies' rows only (particles' primal is untouched).

/** The three contact rows of the rigid primal (./wgsl-solve.ts), as they read in every built-in solve module. */
const ROWS = '    addRow(&acc, l0, cross(r, l0), k.pen.x, ev.F.x);\n    addRow(&acc, l1, cross(r, l1), k.pen.y, ev.F.y);\n    addRow(&acc, l2, cross(r, l2), k.pen.z, ev.F.z);\n';

const INERT_ROWS =
  '    // ccdInertOpenRows (STE-3760, ./wgsl-ccd-inert.ts): a padded row open at the step\'s start adds no stiffness while it has no force\n' +
  '    let rowPen = select(k.pen, vec3f(0.0), params.fineGrid.w > 0.0 && k.c0x * (1.0 - params.alpha) > params.contactMargin && ev.F.x == 0.0);\n' +
  ROWS.replaceAll('k.pen.', 'rowPen.');

/** The built-in solve module `code` (through any other variant) with padded open, forceless rows left out of the Hessian when `on`; `code` itself otherwise. */
export function ccdInertOpenRowsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const count = code.split(ROWS).length - 1;
  if (count !== 1) throw new Error(`ccdInertOpenRows: the solve module holds the contact rows ${count} times, not once; update ./wgsl-ccd-inert.ts`);
  return code.replace(ROWS, INERT_ROWS);
}
