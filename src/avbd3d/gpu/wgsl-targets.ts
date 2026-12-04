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
//
// Skinned links (2026-12-03, D2-3, docs/SKELETON_COUPLING_DESIGN.md §5.2): a pin or a world anchor
// on the linear blend of up to four targets, each interpolated before blending. They are a
// variant of the module (makeTargetsWGSL(true)), compiled only once a skinned link exists:
// targetsWGSL, the module every other solver with targets compiles, is the D2-2 text with one
// change (2026-12-03, STE-3655): the plain path's interpolated rotation is normalised, as the
// skinned path's is.

import { BODY_LIFECYCLE_WGSL, LINK_ATTACHMENT, LINK_BODY, LINK_PARTICLE, LINK_SKINNED_ANCHOR, LINK_SKINNED_PIN, PRELUDE_3D, TARGET_TELEPORT, TARGET_VALID } from './layout.ts';

/** The skinned links' functions (the variant only): a head record and its influence records (layout.ts LINK_SKINNED_PIN). */
const SKIN_WGSL = /* wgsl */ `/**
 * A skinned link's point at the end of this step: Σ wᵢ Tᵢ(localᵢ) over its targets, each at its
 * interpolated pose (its frame's pose when teleported), divided by Σ wᵢ (1 within f32: the host
 * normalises). w: 1 if any target teleported, 0 if none, -1 if one has not been written (skipped).
 */
fn skinPoint(link: TargetLink) -> vec4f {
  let n = u32(link.ids.w);
  let first = u32(link.ids.y);
  if (n == 0u || first + (n + 1u) / 2u > arrayLength(&links)) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  var p = vec3f(0.0);
  var sum = 0.0;
  var teleport = false;
  for (var k = 0u; k < n; k++) {
    // Two influences a record: a in ids.y and local, b in ids.z and localRot
    let r = links[first + k / 2u];
    let b = (k & 1u) == 1u;
    let lw = select(r.local, r.localRot, b);
    let tg = targets[u32(select(r.ids.y, r.ids.z, b))];
    let flags = u32(tg.prevPos.w);
    if ((flags & ${TARGET_VALID}u) == 0u) { return vec4f(0.0, 0.0, 0.0, -1.0); }
    let jump = (flags & ${TARGET_TELEPORT}u) != 0u;
    teleport = teleport || jump;
    let t = select(clamp(params.pad1, 0.0, 1.0), 1.0, jump);
    // Normalised: slerp's sin(t·angle) / sin(angle) is not exactly 1 at t = 1 on every GPU, and qrotate scales by |q|²
    let rot = select(normalize(slerp(tg.prevRot, tg.rot, t)), tg.rot, jump);
    let pos = mix(tg.prevPos.xyz, tg.pos.xyz, t);
    p += lw.w * (pos + qrotate(rot, lw.xyz));
    sum += lw.w;
  }
  return vec4f(p / sum, select(0.0, 1.0, teleport));
}

/**
 * A skinned link, as drive does its single-target kind: a skinned anchor's rA after
 * warmStartJoints (before it when any of its targets teleported), a skinned pin's velocity onto
 * the point over the step (set there at rest when any teleported).
 */
fn skin(link: TargetLink, late: bool) {
  let anchor = link.ids.x == ${LINK_SKINNED_ANCHOR};
  if (late && !anchor) { return; }
  let s = skinPoint(link);
  if (s.w < 0.0) { return; }
  let teleport = s.w > 0.0;
  if (late != (anchor && !teleport)) { return; }
  let p = s.xyz;
  let item = u32(link.ids.z);
  if (anchor) {
    joints[item].rA = vec4f(p, joints[item].rA.w);
    return;
  }
  // A pinned particle only: one given a mass or disabled since it was linked is left alone
  if (!bodyEnabled(item) || bodies[item].size.w > 0.0) { return; }
  let b = bodies[item];
  if (teleport) {
    bodies[item].pos = vec4f(p, b.pos.w);
    bodies[item].vel = vec4f(vec3f(0.0), b.vel.w);
  } else {
    bodies[item].vel = vec4f((p - b.pos.xyz) / params.dt, b.vel.w);
  }
}

`;

/**
 * The targets module: with `skinned`, the variant that also drives skinned links; without, the
 * D2-2 text (targetsWGSL), byte for byte.
 */
export function makeTargetsWGSL(skinned: boolean): string {
  return /* wgsl */ `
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

${skinned ? SKIN_WGSL : ''}/** Drive link l to its target's pose at the end of this step, if this pass (late: moveTargetAnchors) handles it. */
fn drive(l: u32, late: bool) {
  if (l >= arrayLength(&links)) { return; }
  let link = links[l];
${skinned ? `  if (link.ids.x == ${LINK_SKINNED_PIN} || link.ids.x == ${LINK_SKINNED_ANCHOR}) {\n    skin(link, late);\n    return;\n  }\n` : ''}  if (link.ids.x != ${LINK_ATTACHMENT} && link.ids.x != ${LINK_BODY} && link.ids.x != ${LINK_PARTICLE}) { return; }
  let tg = targets[u32(link.ids.y)];
  let flags = u32(tg.prevPos.w);
  if ((flags & ${TARGET_VALID}u) == 0u) { return; }
  let teleport = (flags & ${TARGET_TELEPORT}u) != 0u;
  // Ordinary anchor motion after warmStartJoints; bodies and teleported anchors before it
  if (late != (link.ids.x == ${LINK_ATTACHMENT} && !teleport)) { return; }
  // The target at the end of this step: the frame's pose when teleported (no interpolation)
  let t = select(clamp(params.pad1, 0.0, 1.0), 1.0, teleport);
  // Normalised: slerp is not exactly unit length on every GPU, and qrotate scales by |q|²
  let rot = select(normalize(slerp(tg.prevRot, tg.rot, t)), tg.rot, teleport);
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
}

/** The targets module every solver with targets compiles until a skinned link exists (the D2-2 text). */
export const targetsWGSL = makeTargetsWGSL(false);
