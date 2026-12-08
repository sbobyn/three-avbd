// Continuous collision between two dynamic bodies (STE-3760, opt-in: GpuSolverOptions.ccdDynamic). ./wgsl-ccd.ts
// gives a fast dynamic body a speculative contact with each FIXED body its sweep could reach; two dynamic bodies
// met only once they overlapped, by up to their closing speed × dt (docs/FINDINGS.md 2026-12-06 "Deep landings
// between moving bodies"). With the option, the same pads, grown shapes and open-gap rows apply to a pair of dynamic
// bodies of a built-in shape (box, sail, sphere, capsule, hull; not particles, not compounds), at their RELATIVE
// motion: CCD's own functions already take the other body's velocity and spin (ccdSurface, STE-3734, written for a
// moving fixed body), so only who is padded changes.
//
// These are rewrites of the CCD variants (ccdBroadphaseWGSL, ccdContactsWGSL): a solver without the option compiles
// the CCD text it did, byte for byte, and one without CCD compiles none of either.
//
//   broadphase  ccdPad no longer returns 0 for a dynamic partner of a built-in shape. A same-level dynamic pair is
//               emitted by its higher index, whose cell walk reaches only as far as its own sweep: when the lower
//               index's swept walk finds a partner further off than the partner walks (a fast body arriving on a
//               resting one of a higher index), the lower index emits the pair (ccdDynamicOwns).
//   contacts    ccdPad pads a dynamic pair from its higher index only (the narrowphase's a), so one shape grows, as
//               for a fixed pair. The pad adds 2·|g|·dt² (ccdDynamicSlack): ccdSweepTo gives the mover gravity's
//               share and the partner none, which is short by up to that when the partner is the one falling.
//
// Not covered: a cross-level pair whose coarse body is the mover (the fine body owns it and walks 27 coarse cells);
// two bodies each moving so that neither's own swept walk reaches the other's cell (their walks follow their own
// sweeps, not the relative one); hull against hull (neither can grow); compounds and meshes (the geometry path);
// particles (see particleCcd); the turn check (fixed bodies only).

import { SHAPE_CAPSULE } from './layout.ts';

/** Replace `from` in `code` by `to`, exactly once (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, module: string): string {
  const count = code.split(from).length - 1;
  if (count !== 1) throw new Error(`ccdDynamic: the ${module} module holds ${what} ${count} times, not once; update ./wgsl-ccd-dynamic.ts`);
  return code.split(from).join(to);
}

/** Shared by both modules: which pairs, and the gravity slack. */
const PAIR_WGSL = /* wgsl */ `
/** ccdDynamic (STE-3760, ./wgsl-ccd-dynamic.ts): i and j are both dynamic bodies of a built-in shape (not particles, not compounds). */
fn ccdDynamicPair(i: u32, j: u32) -> bool {
  let si = bodies[i].angVel.w;
  let sj = bodies[j].angVel.w;
  return bodies[i].size.w > 0.0 && bodies[j].size.w > 0.0 && (si > -0.5 || si == ${SHAPE_CAPSULE}.0) && (sj > -0.5 || sj == ${SHAPE_CAPSULE}.0);
}

/** A dynamic pair's pad adds 2·|g|·dt²: ccdSweepTo gives i gravity's share and j none, short by up to this when j is the one falling. */
fn ccdDynamicSlack(j: u32) -> f32 {
  return select(0.0, 2.0 * abs(params.gravity) * params.dt * params.dt, bodies[j].size.w > 0.0);
}
`;

const OWNS_WGSL = /* wgsl */ `
/**
 * ccdDynamic: whether i takes the same-level dynamic pair (i, j), j > i, found \`offset\` cells from i's. The pair is
 * j's, but j walks only as far as its own sweep: when that does not reach i's cell, i emits it.
 */
fn ccdDynamicOwns(i: u32, j: u32, level: u32, offset: vec3i) -> bool {
  if (all(abs(offset) <= vec3i(1))) { return false; }
  let reach = ccdReach(j, level);
  return any(-offset < reach[0]) || any(-offset > reach[1]);
}

`;

const FIND_PAIRS = '@compute @workgroup_size(64)\nfn findPairs(';

/** The CCD broadphase `code` (ccdBroadphaseWGSL) with dynamic pairs padded, as asked. */
export function ccdDynamicBroadphaseWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const m = 'broadphase';
  let s = rewrite(code, FIND_PAIRS, PAIR_WGSL + OWNS_WGSL + FIND_PAIRS, 'findPairs', m);
  s = rewrite(
    s,
    '  if (bodies[j].size.w > 0.0 || !ccdMoverTo(i, j)) { return 0.0; }\n  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j);\n',
    '  // ccdDynamic (STE-3760): a dynamic partner of a built-in shape is padded too\n' +
      '  if ((bodies[j].size.w > 0.0 && !ccdDynamicPair(i, j)) || !ccdMoverTo(i, j)) { return 0.0; }\n  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j) + ccdDynamicSlack(j);\n',
    'ccdPad',
    m,
  );
  s = rewrite(
    s,
    '              if (levelOf(j) != level || (j == i || (ownLevel == level && j > i && bodies[j].size.w > 0.0))) { continue; }\n',
    '              // ccdDynamic (STE-3760): a higher partner whose own walk does not reach this body leaves the pair to it\n' +
      '              if (levelOf(j) != level || (j == i || (ownLevel == level && j > i && bodies[j].size.w > 0.0 && !ccdDynamicOwns(i, j, level, vec3i(ox, oy, oz))))) { continue; }\n',
    'the pair\'s owner',
    m,
  );
  return s;
}

const REUSE = '@compute @workgroup_size(64)\nfn reuseManifolds(';

/** A CCD contacts module `code` (ccdContactsWGSL, any variant) with dynamic pairs padded, as asked. */
export function ccdDynamicContactsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const m = 'contacts';
  let s = rewrite(code, REUSE, PAIR_WGSL + REUSE, 'reuseManifolds', m);
  s = rewrite(
    s,
    '  if (bodies[j].size.w > 0.0 || bodies[j].angVel.w == -1.0 || !ccdMoverTo(i, j) || (isHull(i) && isHull(j)) || !ccdSweepHits(i, j)) { return 0.0; }\n  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j);\n',
    '  // ccdDynamic (STE-3760): a dynamic pair of built-in shapes is padded from its higher index (the narrowphase\'s a)\n' +
      '  if ((bodies[j].size.w > 0.0 && (i < j || !ccdDynamicPair(i, j))) || bodies[j].angVel.w == -1.0 || !ccdMoverTo(i, j) || (isHull(i) && isHull(j)) || !ccdSweepHits(i, j)) { return 0.0; }\n' +
      '  return length(ccdSweepTo(i, j)) + ccdTurnTo(i, j) + ccdDynamicSlack(j);\n',
    'ccdPad',
    m,
  );
  s = rewrite(s, '  e += vec3f(ccdTurnTo(i, j));\n', '  e += vec3f(ccdTurnTo(i, j) + ccdDynamicSlack(j));\n', 'the sweep test\'s turn', m);
  return s;
}
