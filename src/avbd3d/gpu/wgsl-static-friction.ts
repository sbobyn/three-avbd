// STE-4407. A fresh contact needs the ordinary ramp. Once it has held a load, starting both
// tangents at a fraction of m/dt² lets them oppose the first push without waiting for slip.
// Decide once at warm start from the previous step, never from an intermediate solve iteration.
import { STICK_FORCE_FRACTION } from '../ref/body.ts';
import { floorContactPenalty } from './layout.ts';

const FLOOR = /* wgsl */ `
fn staticContactPenalty(pen: vec3f, normalFloor: f32, stick: u32, lam: vec3f, friction: f32) -> vec3f {
  let held = stick != 0u && lam.x < 0.0 && length(lam.yz) < ${STICK_FORCE_FRACTION} * friction * -lam.x;
  let tangent = select(0.0, 0.25 * normalFloor, held);
  return max(pen, vec3f(normalFloor, tangent, tangent));
}
`;

/** Replace the existing normal floor after warm start (including CCD's impact reset). With massPenalty
 * off the normal floor is PENALTY_MIN, so the already clamped tangents are unchanged. */
export function staticFrictionFloorWGSL(code: string, staged: boolean): string {
  function replace(pen: string, floor: string, args: string): void {
    const parts = code.split(floorContactPenalty(pen, floor));
    if (parts.length !== 2) throw new Error(`staticFrictionFloorWGSL: found ${parts.length - 1} floors for ${pen}, expected one`);
    code = parts.join(`${pen} = staticContactPenalty(${pen}, ${floor}, ${args});`);
  }
  // emitStaged funnels both fresh and reused child pairs through the same warm start.
  if (!staged) replace('k.pen', 'contactPenaltyMin(a, b)', 'k.key & STICK_BIT, k.lam, prev.geo.w');
  const friction = staged ? 'geo.w' : 'sqrt(bodies[a].pos.w * bodies[b].pos.w)';
  replace('pen', 'penaltyMin', `stick, lam, ${friction}`);
  return code + FLOOR;
}
