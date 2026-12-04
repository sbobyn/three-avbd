// Particle self-collision C1 (STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3): the broadphase variant that
// pairs two particles when both are in a self-colliding range, made by rewriting the particle
// broadphase's skip (./wgsl-collision.ts makeBroadphaseWGSL, `particles`), as ./wgsl-bending.ts and
// ./wgsl-strain-limit.ts rewrite their modules. A solver with no self-colliding range compiles the
// broadphase it did, byte for byte. The narrowphase already collides two particles as spheres
// (sphereSphere: a particle is a sphere of its radius there), and the solve, topology and colouring
// take a particle–particle manifold as any other: no other module changes.
//
// The ranges are particle slot runs (as body indices, [first, end)), sorted and disjoint, in the
// statics buffer after the no-collide list: at largeCount + 3 × noCollideCount, their count, then
// two words a range (GpuSolver3D.uploadStatics). Element-connected pairs stay apart through the
// no-collide list (every distance and bending record's two info endpoints, and with self-collision the
// two vertices opposite each interior edge, while that edge's record holds: GpuSolver3D.excludeParticlePairs).

/** Replace `from` in `code` by `to`, exactly once (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`self-collision: the broadphase holds ${what} ${parts.length - 1} times, not once; update ./wgsl-self-collision.ts`);
  return parts.join(to);
}

const SELF_RANGES_WGSL = /* wgsl */ `
/**
 * Whether body i is in a self-colliding particle range: the ranges follow the no-collide list in
 * statics (their count, then [first, end) a range, sorted by first and disjoint).
 */
fn selfColliding(i: u32) -> bool {
  let base = params.largeCount + 3u * params.noCollideCount;
  let n = statics[base];
  var lo = 0u;
  var hi = n;
  // The first range whose end is past i
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    if (statics[base + 2u + 2u * mid] <= i) { lo = mid + 1u; } else { hi = mid; }
  }
  return lo < n && statics[base + 1u + 2u * lo] <= i;
}

`;

/**
 * The particle broadphase `code` (makeBroadphaseWGSL with `particles`, any of its speculative and
 * geometry variants) with particle–particle pairs where both particles are self-colliding.
 */
export function selfCollisionBroadphaseWGSL(code: string): string {
  const skip = '  // Particles collide with rigid bodies only (particle-particle contact waits for D8)\n  if (bodies[j].angVel.w == SHAPE_PARTICLE && bodies[P.index].angVel.w == SHAPE_PARTICLE) { return; }';
  let s = rewrite(
    code,
    skip,
    '  // Two particles collide when both are in self-colliding ranges (C1, ./wgsl-self-collision.ts)\n' +
      '  if (bodies[j].angVel.w == SHAPE_PARTICLE && bodies[P.index].angVel.w == SHAPE_PARTICLE && !(selfColliding(j) && selfColliding(P.index))) { return; }',
    'the particle–particle skip',
  );
  const before = 'fn testPair(P: Probe, j: u32) {';
  s = rewrite(s, before, SELF_RANGES_WGSL + before, 'testPair');
  return s;
}
