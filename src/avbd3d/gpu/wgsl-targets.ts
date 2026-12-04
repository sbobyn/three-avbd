// The kinematic-targets pre-passes (docs/DEFORMABLES_DESIGN.md §4, D1-6): two entry points on one
// layout of their own (params, bodies, joints, targets, links: four storage buffers). Per link each
// takes the target's pose at the end of this step, between the frame's previous and current pose by
// the fraction in Params.pad1, and writes it where the host paths would: a world anchor's rA (as
// setWorldAnchor), or a fixed body's velocity that moves it onto the pose over the step (as
// World.moveTo's BodyMover with one step left), which warmStartBodies then applies. A pinned
// particle (LINK_PARTICLE, 2026-12-03, D2-2) is moved as a driven body is, without rotation: mass
// 0 makes it kinematic there, so it lands on the target's pose applied to its point.
//
// - applyTargets runs first, before warmStartJoints: the bodies and pins, and the anchors of teleported
//   targets, so a jump lands in C(x-) and the Eq. 18 stabilization recovers it gradually.
// - moveTargetAnchors runs just after warmStartJoints has taken C(x-): the anchors of targets that
//   moved by an ordinary write, so the motion is a prescribed change the step closes, not error.
// Nothing here is bound in the iterations, and nothing is read back.

import { BODY_LIFECYCLE_WGSL, LINK_ATTACHMENT, LINK_BODY, LINK_PARTICLE, PRELUDE_3D, TARGET_TELEPORT, TARGET_VALID } from './layout.ts';

export const targetsWGSL = /* wgsl */ `
${PRELUDE_3D}
${BODY_LIFECYCLE_WGSL}
struct Target {
  prevPos: vec4f,  // xyz, w: flags (TARGET_VALID | TARGET_TELEPORT)
  prevRot: vec4f,
  pos: vec4f,      // xyz, w: scalar (D7 activation; unused)
  rot: vec4f,
}
struct TargetLink {
  ids: vec4i,      // kind (0 free), target, item slot, 0
  local: vec4f,    // xyz: the anchor, body position or pinned particle's position in the target's frame
  localRot: vec4f, // the body's rotation in the target's frame
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> joints: array<Joint>;
@group(0) @binding(3) var<storage, read> targets: array<Target>;
@group(0) @binding(4) var<storage, read> links: array<TargetLink>;

/** The rotation a fraction t of the short way from a to b (normalised lerp when they are close). */
fn slerp(a: vec4f, b: vec4f, t: f32) -> vec4f {
  let c = dot(a, b);
  let s = select(1.0, -1.0, c < 0.0);
  let d = abs(c);
  if (d > 0.9995) { return normalize(mix(a, b * s, t)); }
  let angle = acos(d);
  return (a * sin((1.0 - t) * angle) + b * (s * sin(t * angle))) / sin(angle);
}

/** Drive link l to its target's pose at the end of this step, if this pass (late: moveTargetAnchors) handles it. */
fn drive(l: u32, late: bool) {
  if (l >= arrayLength(&links)) { return; }
  let link = links[l];
  if (link.ids.x != ${LINK_ATTACHMENT} && link.ids.x != ${LINK_BODY} && link.ids.x != ${LINK_PARTICLE}) { return; }
  let tg = targets[u32(link.ids.y)];
  let flags = u32(tg.prevPos.w);
  if ((flags & ${TARGET_VALID}u) == 0u) { return; }
  let teleport = (flags & ${TARGET_TELEPORT}u) != 0u;
  // Ordinary anchor motion after warmStartJoints; bodies and teleported anchors before it
  if (late != (link.ids.x == ${LINK_ATTACHMENT} && !teleport)) { return; }
  // The target at the end of this step: the frame's pose when teleported (no interpolation)
  let t = select(clamp(params.pad1, 0.0, 1.0), 1.0, teleport);
  let rot = select(slerp(tg.prevRot, tg.rot, t), tg.rot, teleport);
  let pos = mix(tg.prevPos.xyz, tg.pos.xyz, t);
  let p = pos + qrotate(rot, link.local.xyz);
  let item = u32(link.ids.z);
  if (link.ids.x == ${LINK_ATTACHMENT}) {
    // A world anchor, where setWorldAnchor writes (rA.w is a distance element's rest length)
    joints[item].rA = vec4f(p, joints[item].rA.w);
    return;
  }
  // A fixed body or pinned particle only: one given a mass or disabled since it was linked is left alone
  if (!bodyEnabled(item) || bodies[item].size.w > 0.0) { return; }
  let b = bodies[item];
  if (link.ids.x == ${LINK_PARTICLE}) {
    // No rotation (a particle's stays identity): its position, as a body's below
    if (teleport) {
      bodies[item].pos = vec4f(p, b.pos.w);
      bodies[item].vel = vec4f(vec3f(0.0), b.vel.w);
    } else {
      bodies[item].vel = vec4f((p - b.pos.xyz) / params.dt, b.vel.w);
    }
    return;
  }
  let q = qmul(rot, link.localRot);
  if (teleport) {
    bodies[item].pos = vec4f(p, b.pos.w);
    bodies[item].rot = q;
    bodies[item].vel = vec4f(vec3f(0.0), b.vel.w);
    bodies[item].angVel = vec4f(vec3f(0.0), b.angVel.w);
    return;
  }
  // body-mover.ts with one step left: warmStartBodies moves it by these over the step
  let dt = params.dt;
  bodies[item].vel = vec4f((p - b.pos.xyz) / dt, b.vel.w);
  var omega = vec3f(0.0);
  var d = normalize(qmul(q, qconj(b.rot)));
  if (d.w < 0.0) { d = -d; }
  let sine = length(d.xyz);
  if (sine > 1e-7) {
    let halfAngle = atan2(sine, max(d.w, 0.0));
    omega = d.xyz / sine * (2.0 * tan(min(halfAngle, 1.5706963)) / dt);
  }
  bodies[item].angVel = vec4f(omega, b.angVel.w);
}

/** Before warmStartJoints: driven bodies and pins, and the anchors of teleported targets. */
@compute @workgroup_size(64)
fn applyTargets(@builtin(global_invocation_id) gid: vec3u) {
  drive(gid.x, false);
}

/** After warmStartJoints: the anchors of targets that moved by an ordinary write. */
@compute @workgroup_size(64)
fn moveTargetAnchors(@builtin(global_invocation_id) gid: vec3u) {
  drive(gid.x, true);
}
`;
