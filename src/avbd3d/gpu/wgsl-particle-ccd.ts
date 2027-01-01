// Speculative contacts for moving particle pairs (STE-3728, docs/API.md "Particle CCD"): the opt-in
// GpuSolverOptions.particleCcd. It extends the speculative particle path of D2-5 (./wgsl-collision.ts
// speculativeParticle, a dynamic particle against a fixed body within Params.up.w) to a dynamic particle against
// any body (another particle, of its own set or another, or a rigid body, dynamic or fixed) that is moving
// towards it fast enough this step to pass through a contact found only at the step's start. A solver without
// the option compiles none of this: the variants are rewrites of the speculative particle broadphase and
// contacts modules (as ./wgsl-ccd.ts rewrites its), so every default module is the text it was, byte for byte.
//
// Which pairs: one with a dynamic particle whose relative travel this step, s = |v_a − v_b + g·dt (against a
// fixed body)|·dt from last velocities, plus a rigid partner's turn |ω|·R·dt, is more than half the particle's
// radius (of two particles, the smaller). A slower pair gets no pad, so resting and slow pairs are as without.
//
//   broadphase  testPair pairs them within s of touching (bounding spheres, boxes and face axes grown by s, the
//               larger of s and the D2-5 pad: they compose), and keeps such a pair, found only through the pad,
//               only if it is closing (the centres approach at last velocities). A probe keeps the PCCD_CAP of
//               them soonest to impact (gap over closing speed along the line of centres; ties to the lower
//               index), in a private list emitted after its walks, so which pairs it keeps does not depend on the
//               grid fill order (STE-3752). The rest are counted (C_PCCD_CAPPED). Touching
//               pairs are never capped. A probe whose sweep (v·dt + g·dt²) ends two or more grid cells away along its
//               largest axis also walks a 3 × 3 tube of cells along it past the 27 (past the CCD reach when
//               ./wgsl-ccd.ts is on), up to PCCD_TUBE layers; a longer sweep is cut short and counted
//               (C_PCCD_REACH). A dynamic pair in a tube cell is tested by the higher index, unless the other
//               body's walk (its 27, CCD reach and tube) does not reach back, when the finder tests it.
//   contacts    narrowphase grows the particle (of two, the first; D2-5's particle when both apply) by the
//               larger pad and moves its points back to its own surface (the speculative particle path); a
//               contact whose surfaces are apart stores c0x = (gap + margin) / (1 − α), so the row pushes only if
//               the step would close the gap. copyContacts applies the same rule. A particle is a sphere, so such
//               contacts keep no static-friction anchors already (anySphere).
//
// Exclusions are those of every pair: collision groups (filters), the self-collision ranges for two particles
// (both in a self-colliding range: ./wgsl-self-collision.ts), and the no-collide list (element endpoints,
// excludeWhileHeld pairs, ignored pairs). The counts are two more words in the counter buffer (18, not 16, with
// the option), cumulative from creation (GpuSolver3D.readCounters: particleCcdReachCapped, particleCcdCapped).
// Not covered: particles against meshes and heightfields (geometryContacts keeps its D2-5 pad only).
//
// Scope 'particles' (STE-3728, opt-in `particleCcd: 'particles'`): pccdPad gives a pad only to a pair of two
// particles (both self-colliding: the broadphase pairs no other two), so a particle and a rigid body are paired and
// contacted exactly as with D2-5 alone. One line more in pccdPad; everything else (tube, cap, counts) as for `true`,
// whose text is unchanged.

import { COUNTER_WORDS } from '../../core/gpu-layout.ts';

/** Counter word: probes whose sweep was cut short at PCCD_TUBE layers (cumulative). */
export const C_PCCD_REACH = COUNTER_WORDS;
/** Counter word: padded, still-apart pairs a probe dropped past PCCD_CAP (cumulative). */
export const C_PCCD_CAPPED = COUNTER_WORDS + 1;
/** The counter buffer's words with particleCcd. */
export const PCCD_COUNTER_WORDS = COUNTER_WORDS + 2;
/** Tube layers a probe walks past the 27 cells (or the CCD reach), at the most. */
export const PCCD_TUBE = 4;
/** Padded pairs still apart a probe keeps a step, at the most. */
export const PCCD_CAP = 8;

/** Replace `from` (a string, or a pattern) in `code` by `to`, exactly `times` times (`what` names the site). */
function rewrite(code: string, from: string | RegExp, to: string, what: string, module: string, times = 1): string {
  const count = typeof from === 'string' ? code.split(from).length - 1 : (code.match(new RegExp(from.source, 'g')) ?? []).length;
  if (count !== times) throw new Error(`particleCcd: the ${module} module holds ${what} ${count} times, not ${times}; update ./wgsl-particle-ccd.ts`);
  return typeof from === 'string' ? code.split(from).join(to) : code.replace(new RegExp(from.source, 'g'), to);
}

/** Which pairs particleCcd pads: every pair with a dynamic particle ('all', the option's `true`), or two particles. */
export type ParticleCcdScope = 'all' | 'particles';

/** Shared by both modules: the pair's relative velocity and pad. */
const makePadWGSL = (scope: ParticleCcdScope): string => /* wgsl */ `
/** particleCcd (./wgsl-particle-ccd.ts): body i's velocity relative to j's, gravity's dt added against a fixed body. */
fn pccdRel(i: u32, j: u32) -> vec3f {
  let g = params.up.xyz * (params.gravity * params.dt);
  var v = bodies[i].vel.xyz - bodies[j].vel.xyz;
  if (bodies[j].size.w <= 0.0) { v += g; }
  if (bodies[i].size.w <= 0.0) { v -= g; }
  return v;
}

/**
 * particleCcd: the pad of pair (i, j), either way round: with a dynamic particle, its relative travel this step
 * (plus a rigid partner's turn) when that is more than half the particle's radius (of two, the smaller), else 0.
 */
fn pccdPad(i: u32, j: u32) -> f32 {
  let pi = bodies[i].angVel.w == SHAPE_PARTICLE;
  let pj = bodies[j].angVel.w == SHAPE_PARTICLE;
  let di = bodies[i].size.w > 0.0;
  let dj = bodies[j].size.w > 0.0;
  if (!((pi && di) || (pj && dj))) { return 0.0; }
${scope === 'particles' ? "  // Scope 'particles': two particles only (a rigid partner keeps D2-5's pad alone)\n  if (!(pi && pj)) { return 0.0; }\n" : ''}  var s = length(pccdRel(i, j)) * params.dt;
  if (!pi && di) { s += length(bodies[i].angVel.xyz) * bodies[i].moment.w * params.dt; }
  if (!pj && dj) { s += length(bodies[j].angVel.xyz) * bodies[j].moment.w * params.dt; }
  let r = select(select(bodies[j].moment.w, bodies[i].moment.w, pi), min(bodies[i].moment.w, bodies[j].moment.w), pi && pj);
  return select(0.0, s, s > 0.5 * r);
}
`;

/** The broadphase's tube walk (the walked box before it: `walked`, the 27 or the CCD reach). */
const makeTubeWGSL = (ccd: boolean): string => /* wgsl */ `
/** particleCcd: padded, still-apart pairs this probe keeps (the thread's), at most ${PCCD_CAP}. */
var<private> pccdKept: u32;
/** particleCcd: the kept pairs' partners and keys (estimated impact time mapped to [0, 1]), soonest first; ties to the lower index. */
var<private> pccdBodies: array<u32, ${PCCD_CAP}>;
var<private> pccdKeys: array<f32, ${PCCD_CAP}>;

/**
 * particleCcd (STE-3752): offer partner j with its impact key to this probe's list. With the list full, the
 * last ranked of the ${PCCD_CAP + 1} is dropped and counted.
 */
fn pccdOffer(j: u32, key: f32) {
  var n = pccdKept;
  if (n >= ${PCCD_CAP}u) {
    atomicAdd(&counters[${C_PCCD_CAPPED}u], 1u);
    let last = n - 1u;
    if (key > pccdKeys[last] || (key == pccdKeys[last] && j > pccdBodies[last])) { return; }
    n = last;
  }
  var k = i32(n);
  while (k > 0 && (pccdKeys[k - 1] > key || (pccdKeys[k - 1] == key && pccdBodies[k - 1] > j))) {
    pccdKeys[k] = pccdKeys[k - 1];
    pccdBodies[k] = pccdBodies[k - 1];
    k -= 1;
  }
  pccdKeys[k] = key;
  pccdBodies[k] = j;
  pccdKept = n + 1u;
}

/** particleCcd (STE-3752): emit probe i's kept pairs, after all its walks. */
fn pccdFlush(i: u32) {
  for (var k = 0u; k < pccdKept; k++) {
    let j = pccdBodies[k];
    pccdEmit(max(i, j), min(i, j));
  }
  pccdKept = 0u;
}
/** particleCcd: whether this probe's sweep was cut short (counted once). */
var<private> pccdCut: bool;

/** The box of cell offsets body i walks at \`level\` before its tube: the 27, or its CCD reach. */
fn pccdWalked(i: u32, level: u32) -> array<vec3i, 2> {
  ${ccd ? 'return ccdReach(i, level);' : 'return array<vec3i, 2>(vec3i(-1), vec3i(1));'}
}

/** Body i's tube at \`level\`: x its sweep's largest axis, y the direction along it (±1), z the layers past 1 (0: none), w the layers wanted. */
fn pccdTube(i: u32, level: u32) -> vec4i {
  let size = select(params.fineGrid.x, params.cellSize, level == 1u);
  let w = bodies[i].vel.xyz * params.dt + params.up.xyz * (params.gravity * params.dt * params.dt);
  let aw = abs(w);
  var a = 0;
  if (aw.y > aw[a]) { a = 1; }
  if (aw.z > aw[a]) { a = 2; }
  let p = bodies[i].pos.xyz;
  let far = i32(floor((p[a] + w[a]) / size)) - i32(floor(p[a] / size));
  let want = abs(far) - 1;
  return vec4i(a, select(-1, 1, w[a] > 0.0), clamp(want, 0, ${PCCD_TUBE}), max(want, 0));
}

/** The centre, on the axes across x, of body i's tube layer at offset t along its axis (as cells). */
fn pccdLayer(i: u32, level: u32, T: vec4i, t: i32) -> vec3i {
  let size = select(params.fineGrid.x, params.cellSize, level == 1u);
  let w = bodies[i].vel.xyz * params.dt + params.up.xyz * (params.gravity * params.dt * params.dt);
  let p = bodies[i].pos.xyz;
  let a = T.x;
  // Where the sweep is halfway through that layer
  let x = (floor(p[a] / size) + f32(t) + 0.5) * size;
  let tau = clamp((x - p[a]) / w[a], 0.0, 1.0);
  return vec3i(floor((p + w * tau) / size));
}

/** Whether body i's walk at \`level\` (its 27 or CCD reach, then its tube) holds cell offset o from its cell. */
fn pccdReaches(i: u32, level: u32, o: vec3i) -> bool {
  let box = pccdWalked(i, level);
  if (all(o >= box[0]) && all(o <= box[1])) { return true; }
  let T = pccdTube(i, level);
  let a = T.x;
  let t = o[a] * T.y;
  if (t < 2 || t > T.z + 1) { return false; }
  let c = cellAt(i, level);
  let m = pccdLayer(i, level, T, o[a]) - c;
  for (var k = 0; k < 3; k++) {
    if (k != a && abs(o[k] - m[k]) > 1) { return false; }
  }
  return true;
}

/**
 * particleCcd: the cells body i's sweep crosses past \`box\` (the cells walked already) at \`level\`, a 3 × 3 tube
 * along its largest axis up to ${PCCD_TUBE} layers past the first; a longer sweep is cut short and counted. A
 * dynamic body at this level in a tube cell is tested from the higher index, or from here when its own walk does
 * not reach back to i's cell.
 */
fn pccdTubeWalk(P: Probe, c: vec3i, level: u32, ownLevel: u32, box: array<vec3i, 2>) {
  let i = P.index;
  let T = pccdTube(i, level);
  if (T.w > T.z && !pccdCut) {
    pccdCut = true;
    atomicAdd(&counters[${C_PCCD_REACH}u], 1u);
  }
  let a = T.x;
  let b1 = (a + 1) % 3;
  let b2 = (a + 2) % 3;
  for (var t = 2; t <= T.z + 1; t++) {
    let m = pccdLayer(i, level, T, t * T.y);
    for (var u = -1; u <= 1; u++) {
      for (var v = -1; v <= 1; v++) {
        var cell = m;
        cell[a] = c[a] + t * T.y;
        cell[b1] += u;
        cell[b2] += v;
        let o = cell - c;
        if (all(o >= box[0]) && all(o <= box[1])) { continue; }
        let h = cellHash(cell, level);
        let end = atomicLoad(&grid[h + 1u]);
        for (var k = atomicLoad(&grid[h]); k < end; k++) {
          let j = atomicLoad(&grid[params.gridSortedOffset + k]);
          if (levelOf(j) != level || j == i) { continue; }
          let q = params.gridCellOffset + 3u * j;
          let cj = vec3i(bitcast<i32>(atomicLoad(&grid[q])), bitcast<i32>(atomicLoad(&grid[q + 1u])), bitcast<i32>(atomicLoad(&grid[q + 2u])));
          if (any(cj != cell)) { continue; }
          // A dynamic body whose own walk reaches back here: the higher index tests the pair
          if (ownLevel == level && bodies[j].size.w > 0.0 && j > i && pccdReaches(j, level, -o)) { continue; }
          testPair(P, j);
        }
      }
    }
  }
}
`;

/**
 * The particle broadphase `code` (makeBroadphaseWGSL with `particles` and `speculative`, any geometry variant,
 * after the self-collision and CCD rewrites if any) with particleCcd's pads, closing test, cap and tube walk, for
 * `scope`'s pairs.
 */
export function particleCcdBroadphaseWGSL(code: string, scope: ParticleCcdScope = 'all'): string {
  const m = 'broadphase';
  const ccd = code.includes('fn ccdReach(');
  let s = rewrite(code, 'fn testPair(P: Probe, j: u32) {', makePadWGSL(scope) + 'fn testPair(P: Probe, j: u32) {', 'testPair', m);
  s = rewrite(
    s,
    '  let pad = speculativePad(P.index, P.dynamic, j);\n',
    '  // particleCcd (./wgsl-particle-ccd.ts): a moving particle pair is paired within its relative travel; the larger pad wins\n' +
      '  let pccdSpec = speculativePad(P.index, P.dynamic, j);\n  let pccd = pccdPad(P.index, j);\n  let pad = max(pccdSpec, pccd);\n',
    'the speculative pad',
    m,
  );
  // Split testPair just after exclusions. Its original routing and append now serve both immediate
  // matches and the delayed winners without duplicating any geometry or overflow handling.
  s = rewrite(
    s,
    '  if (ignored(a, b)) { return; }',
    `  if (ignored(a, b)) { return; }
  let pccdNear = P.radius + radius(j) + pccdSpec;
  if (pccd > pccdSpec && dot(d, d) > pccdNear * pccdNear) {
    // Rank by gap / closing speed along the centre line. Map t to t / (t + dt)
    // to avoid dividing by a near-zero speed or choosing a units-dependent epsilon.
    let closing = -dot(d, pccdRel(P.index, j)) * params.dt;
    if (closing <= 0.0) { return; }
    let dist = length(d);
    let gap = dist * max(0.0, dist - (P.radius + radius(j)));
    pccdOffer(j, gap / (gap + closing));
    return;
  }
  pccdEmit(a, b);
}

fn pccdEmit(a: u32, b: u32) {`,
    'the no-collide test',
    m,
  );
  // Both probing kernels (findPairs, and findFixedLarge's fixed probes) end with their large-body loop
  s = rewrite(s, '    testPair(P, l);\n  }\n}\n', '    testPair(P, l);\n  }\n  pccdFlush(i);\n}\n', 'the probing kernels\' ends', m, 2);
  s = rewrite(s, '@compute @workgroup_size(64)\nfn findPairs(', makeTubeWGSL(ccd) + '\n@compute @workgroup_size(64)\nfn findPairs(', 'findPairs', m);
  const walk = '      pccdTubeWalk(P, c, level, ownLevel, pccdWalked(i, level));\n';
  s = ccd
    ? rewrite(s, '      let reach = ccdReach(i, level);\n', '      let reach = ccdReach(i, level);\n      // particleCcd: the cells a sweep crosses past these\n' + walk, 'the CCD reach', m)
    : rewrite(s, '      let c = cellAt(i, level);\n', '      let c = cellAt(i, level);\n      // particleCcd: the cells a sweep crosses past the 27\n' + walk, 'the probe\'s cell', m);
  return s;
}

/**
 * A particle contacts module `code` (makeParticleContactsTemplate or the capsule variant, with `speculative`, any
 * hull, sensor and witness variant, after the CCD rewrite if any) with particleCcd's pads in narrowphase and
 * copyContacts, for `scope`'s pairs.
 */
export function particleCcdContactsWGSL(code: string, scope: ParticleCcdScope = 'all'): string {
  const m = 'contacts';
  let s = rewrite(code, '@compute @workgroup_size(64)\nfn reuseManifolds(', makePadWGSL(scope) + '\n@compute @workgroup_size(64)\nfn reuseManifolds(', 'reuseManifolds', m);
  s = rewrite(
    s,
    '  let speculative = speculativeParticle(a, b) || speculativeParticle(b, a);',
    '  let speculative = speculativeParticle(a, b) || speculativeParticle(b, a) || pccdPad(a, b) > 0.0;',
    'copyContacts\' speculative test',
    m,
  );
  s = rewrite(
    s,
    '  let specA = speculativeParticle(a, b);\n  let specB = speculativeParticle(b, a);\n  let pad = select(0.0, params.up.w, specA || specB);\n',
    '  // particleCcd (./wgsl-particle-ccd.ts): a moving particle pair too; one particle grows (D2-5\'s, else the\n' +
      '  // first that is a dynamic particle), by the larger pad\n' +
      '  let pccdA = speculativeParticle(a, b);\n  let pccdB = speculativeParticle(b, a);\n  let pccd = pccdPad(a, b);\n' +
      '  let specA = pccdA || (pccd > 0.0 && !pccdB && bodies[a].angVel.w == SHAPE_PARTICLE && bodies[a].size.w > 0.0);\n' +
      '  let specB = pccdB || (pccd > 0.0 && !specA);\n' +
      '  let pad = max(select(0.0, params.up.w, pccdA || pccdB), pccd);\n',
    'the speculative particle',
    m,
  );
  return s;
}
