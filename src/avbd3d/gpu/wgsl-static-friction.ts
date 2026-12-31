// STE-4407. A fresh contact needs the ordinary ramp. Once it has held a load, starting both
// tangents at a fraction of m/dt² lets them oppose the first push without waiting for slip.
// Decide once at warm start from the previous step, never from an intermediate solve iteration.
import { STICK_FORCE_FRACTION } from '../ref/body.ts';
import { floorContactPenalty } from './layout.ts';

const FLOOR = /* wgsl */ `
// One speed bound per pair. A transient stick on a tumbling body must not stiffen its contacts.
// Subtract the common translation so a load can grip a moving platform.
fn staticPenaltyMin(a: u32, b: u32) -> vec2f {
  let normal = contactPenaltyMin(a, b);
  let speed = length(bodies[a].vel.xyz - bodies[b].vel.xyz)
      + length(bodies[a].angVel.xyz) * bodies[a].moment.w
      + length(bodies[b].angVel.xyz) * bodies[b].moment.w;
  return vec2f(normal, select(0.0, 0.25 * normal, speed < REST_SPEED));
}

fn staticContactPenalty(pen: vec3f, floors: vec2f, stick: u32, lam: vec3f, friction: f32) -> vec3f {
  let held = stick != 0u && lam.x < 0.0 && length(lam.yz) < ${STICK_FORCE_FRACTION} * friction * -lam.x;
  let tangent = select(0.0, floors.y, held);
  return max(pen, vec3f(floors.x, tangent, tangent));
}
`;

/** Replace the existing normal floor after warm start (including CCD's impact reset). With massPenalty
 * off the normal floor is PENALTY_MIN, so the already clamped tangents are unchanged. */
export function staticFrictionFloorWGSL(code: string, staged: boolean): string {
  function replace(from: string, to: string): void {
    const parts = code.split(from);
    if (parts.length !== 2) throw new Error(`staticFrictionFloorWGSL: expected one occurrence of ${JSON.stringify(from)}, found ${parts.length - 1}`);
    code = parts.join(to);
  }
  const floors = '  let floors = staticPenaltyMin(a, b);';
  if (!staged) {
    const copyLoop = '  for (var i = 0u; i < count; i++) {\n    var k = prevContacts[prev.ids.z + i];';
    replace(copyLoop, floors + '\n' + copyLoop);
    replace(floorContactPenalty('k.pen', 'contactPenaltyMin(a, b)'),
      'k.pen = staticContactPenalty(k.pen, floors, k.key & STICK_BIT, k.lam, prev.geo.w);');
  }
  // emitStaged funnels both fresh and reused child pairs through the same warm start.
  replace('  let penaltyMin = contactPenaltyMin(a, b);', floors);
  const friction = staged ? 'geo.w' : 'sqrt(bodies[a].pos.w * bodies[b].pos.w)';
  replace(floorContactPenalty('pen', 'penaltyMin'), `pen = staticContactPenalty(pen, floors, stick, lam, ${friction});`);
  return code + FLOOR;
}
