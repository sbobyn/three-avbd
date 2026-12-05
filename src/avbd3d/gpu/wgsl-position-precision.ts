// Opt-in position precision (2026-12-04, docs/FINDINGS.md "f32 position precision away from the origin"): a
// variant of the built-in solve and particle modules, made by rewriting the lines below in their text (as
// ./wgsl-body-inertia.ts does). A solver without the option compiles the modules it did, byte for byte. Each
// rewrite names the exact line it replaces and fails loudly if a later edit moved it.
//
// The loss it removes: a body's position is one f32 per axis, resolving ulp(x) (1.2e-7 m at 1 m, 7.6e-6 m at
// 100 m), and the primal moves it by `pos − dx` each iteration. A dx under half an ulp is rounded away, so a
// slowly converging system (a stiff strip near rest moves micrometres a step over 100 iterations) stalls short of
// equilibrium far from the origin while the same system at the origin converges. The variant keeps each dynamic
// body's position as hi + lo: `pos` holds hi (what everything else reads, as before) and lo the part below its
// ulp, so no update is lost. The inertia residual x − x̃ and the velocity (x − x⁻)/h are formed from hi − x⁻
// (exact for nearby values) plus the small parts, not from rounded absolute positions; and the constraints are
// evaluated at hi + lo: a joint's separation as (x_a − x_b) + lever arms + (lo_a − lo_b) rather than as the
// difference of two absolute anchors (each rounded to ulp(x): 61 µm at 1 km), a contact's displacement since x⁻
// with lo's change, and bending's edge vectors with lo's differences. With hi alone in the constraints and hi + lo
// in the inertia, a resting stack far out jittered more than by default (measured).
//
// Storage: no new buffer or binding (the primal entry points are at eight storage buffers). Every `.w` of the
// body record is taken, so the variant uses fields the default leaves idle during the iterations:
// - inertialPos.xyz: lo (the default's inertial target x̃; its .w, the collision step stamp, is kept). With
//   'compensated' it also carries lo between steps; startLo drops a value no transfer could have left (a pose
//   write puts x into it), so writes need no change;
// - vel.xyz during the step: x̃ − x⁻ (the default reads vel only in warmStartBodies and updateVelocities), and
//   vel.w the starting velocity along up that updateVelocities wrote there before;
// - angVel.xyz during the step: lo at the step's start, so the velocity is (x − x_start)/h exactly.
// updateVelocities restores vel and angVel as the default does. Only dynamic bodies (size.w > 0) take it; fixed,
// kinematic and sleeping bodies keep the default arithmetic with lo = 0.
//
// lo moves into hi by a transfer that needs no exact cancellation, since Dawn's Metal backend reassociates float
// arithmetic (a two-sum's error term folds to 0 there, measured): q = round(lo / u)·u with u = ulp(hi), a power
// of two read from hi's exponent bits, then hi += q, lo −= q. Both are exact unless hi crosses a binade. For the
// same reason every hi difference passes through opaque3 (a select on a uniform) before lo is added to it:
// without it the compiler regrouped (hi_a − hi_b) + (lo_a − lo_b) and lo was rounded away again (the cantilever
// at 1 km settled 4.9% off its droop at the origin, against 0.01% with it, measured).
//
// Modes: 'compensated' carries lo from step to step (the remedy); 'displacement' keeps lo within a step only and
// rounds it into hi at the end (accumulating Δx over the iterations and adding it once, for comparison).

export type PositionPrecision = 'compensated' | 'displacement';

/** Replace every occurrence of `from` in `code` by `to`, requiring exactly `count` (`what` names the site; -1: 0 or 1). */
function rewrite(code: string, from: string, to: string, what: string, count = 1): string {
  const parts = code.split(from);
  if (count < 0 ? parts.length > 2 : parts.length !== count + 1) throw new Error(`positionPrecisionWGSL: the module no longer holds ${what} (${parts.length - 1} found, ${count} expected); update ./wgsl-position-precision.ts`);
  return parts.join(to);
}

/** The helpers (module scope). */
const HELPERS_WGSL = /* wgsl */ `// Position precision (wgsl-position-precision.ts)
/** ulp of each component of h (2^-63 near 0): a power of two, from the exponent bits. */
fn ulp3(h: vec3f) -> vec3f {
  return max(bitcast<vec3f>(bitcast<vec3u>(h) & vec3u(0x7f800000u)), vec3f(1.0842022e-19)) * 1.1920929e-7;
}
/** Move whole ulps of lo into hi: hi + lo unchanged (exact unless hi crosses a binade), |lo| <= ulp(hi) / 2. */
fn transferLo(hi: ptr<function, vec3f>, lo: ptr<function, vec3f>) {
  let u = ulp3(*hi);
  let q = round(*lo / u) * u;
  *hi = *hi + q;
  *lo = *lo - q;
}
/** v, opaque to the compiler (params.dt is never negative): keeps a hi difference from being reassociated with lo. */
fn opaque3(v: vec3f) -> vec3f { return select(v, vec3f(0.0), params.dt < 0.0); }
/** Body i's lo (0 for a world anchor, a fixed, kinematic or sleeping body, or a value a pose write left). */
fn loOf(i: i32) -> vec3f {
  if (i < 0 || bodies[i].size.w <= 0.0 || !bodyEnabled(u32(i))) { return vec3f(0.0); }
  let lo = bodies[i].inertialPos.xyz;
  return select(lo, vec3f(0.0), any(abs(lo) > 2.0 * ulp3(bodies[i].pos.xyz)));
}
/** Body i's lo − lo at the step's start (in a step; 0 where loOf is). */
fn loMoved(i: u32) -> vec3f {
  if (bodies[i].size.w <= 0.0 || !bodyEnabled(i)) { return vec3f(0.0); }
  return bodies[i].inertialPos.xyz - bodies[i].angVel.xyz;
}
`;

/** Constraint evaluation at hi + lo: joints' anchor separation, contacts' displacement, bending's edge vectors. */
function evalAtHiLo(code: string): string {
  let s = rewrite(
    code,
    '  return anchorA(k, a) - (qrotate(bodies[b].rot, k.rB.xyz) + bodies[b].pos.xyz);\n',
    // The positions' difference first (exact for nearby bodies), then the lever arms: two absolute anchors
    // each round to ulp(x), which at 1 km is 61 µm of error in a hard row
    '  let pb = bodies[b].pos.xyz;\n' +
      '  let d = select(opaque3(bodies[max(a, 0)].pos.xyz - pb) + qrotate(bodies[max(a, 0)].rot, k.rA.xyz), opaque3(k.rA.xyz - pb), a < 0);\n' +
      '  return (d - qrotate(bodies[b].rot, k.rB.xyz)) + (loOf(a) - loOf(b));\n',
    'jointLinC',
  );
  s = rewrite(
    s,
    '  return PairBody(i, rot, bodies[i].pos.xyz - bodies[i].initialPos.xyz, qsub(rot, bodies[i].initialRot));\n',
    '  return PairBody(i, rot, opaque3(bodies[i].pos.xyz - bodies[i].initialPos.xyz) + loMoved(i), qsub(rot, bodies[i].initialRot));\n',
    'pairBody',
  );
  s = rewrite(
    s,
    '  let x0 = bodies[e.x].pos.xyz;\n  return k.rA.y * (bodies[e.y].pos.xyz - x0) + k.rA.z * (bodies[e.z].pos.xyz - x0) + k.rA.w * (bodies[e.w].pos.xyz - x0);\n',
    '  let x0 = bodies[e.x].pos.xyz;\n  let l0 = loOf(i32(e.x));\n' +
      '  return k.rA.y * (opaque3(bodies[e.y].pos.xyz - x0) + (loOf(i32(e.y)) - l0)) + k.rA.z * (opaque3(bodies[e.z].pos.xyz - x0) + (loOf(i32(e.z)) - l0)) + k.rA.w * (opaque3(bodies[e.w].pos.xyz - x0) + (loOf(i32(e.w)) - l0));\n',
    'bendS',
    -1,
  );
  // A tet's edges' change since rest likewise, the rest edge taken from the exact hi difference (./wgsl-tet.ts,
  // STE-3658; absent from a module without tets)
  s = rewrite(
    s,
    '  let x0 = bodies[e.x].pos.xyz;\n  return mat3x3f(bodies[e.y].pos.xyz - x0 - k.lamLin.xyz, bodies[e.z].pos.xyz - x0 - k.lamAng.xyz, bodies[e.w].pos.xyz - x0 - k.c0Lin.xyz);\n',
    '  let x0 = bodies[e.x].pos.xyz;\n  let l0 = loOf(i32(e.x));\n' +
      '  return mat3x3f(opaque3(bodies[e.y].pos.xyz - x0 - k.lamLin.xyz) + (loOf(i32(e.y)) - l0), opaque3(bodies[e.z].pos.xyz - x0 - k.lamAng.xyz) + (loOf(i32(e.z)) - l0), opaque3(bodies[e.w].pos.xyz - x0 - k.c0Lin.xyz) + (loOf(i32(e.w)) - l0));\n',
    'tetDisplacements',
    -1,
  );
  return s;
}

/** The built-in solve module `code` with the position-precision variant `mode`; `code` itself when null. */
export function positionPrecisionWGSL(code: string, mode: PositionPrecision | null): string {
  if (!mode) return code;
  let s = evalAtHiLo(code);
  // warmStartBodies: the inertial target as a displacement from x⁻; stored below with lo
  s = rewrite(s, '  var inertialPos = pos.xyz + vel.xyz * dt;\n', '  var inertialPos = vel.xyz * dt;\n', "warmStartBodies' inertial target");
  s = rewrite(s, '  bodies[i].inertialPos = vec4f(inertialPos, bodies[i].inertialPos.w);\n', '', "warmStartBodies' inertial store");
  // After the default warm start (which wrote hi rounded): the guess as hi + lo, and the in-step fields
  const start = mode === 'compensated'
    ? 'select(lo0, vec3f(0.0), any(abs(lo0) > 2.0 * ulp3(pos.xyz)))'
    : 'vec3f(0.0)';
  s = rewrite(
    s,
    '    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt, pos.w);\n    bodies[i].rot = qadd(rot, angVel * dt);\n  }\n}\n',
    '    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt, pos.w);\n    bodies[i].rot = qadd(rot, angVel * dt);\n  }\n' +
      '  // Position precision: x = pos + lo (lo in inertialPos.xyz), x̃ − x⁻ in vel.xyz, lo at the start in angVel.xyz\n' +
      '  if (dynamic) {\n' +
      '    let lo0 = bodies[i].inertialPos.xyz;\n' +
      `    let loStart = ${start};\n` +
      '    var hi = pos.xyz;\n' +
      '    var lo = loStart;\n' +
      '    if (!atRest) { lo += vel.xyz * dt + params.up.xyz * (g * (w * dt * dt)); }\n' +
      '    transferLo(&hi, &lo);\n' +
      '    bodies[i].pos = vec4f(hi, pos.w);\n' +
      '    bodies[i].inertialPos = vec4f(lo, bodies[i].inertialPos.w);\n' +
      '    bodies[i].vel = vec4f(loStart + inertialPos, dot(vel.xyz, params.up.xyz));\n' +
      '    bodies[i].angVel = vec4f(loStart, bodies[i].angVel.w);\n' +
      '  } else {\n' +
      '    bodies[i].inertialPos = vec4f(vec3f(0.0), bodies[i].inertialPos.w);\n' +
      '  }\n}\n',
    "warmStartBodies' kinematic move (its end)",
  );
  // accumulate: x − x̃ = (hi − x⁻) + lo − (x̃ − x⁻)
  s = rewrite(
    s,
    '    acc.rLin = m * (pos.xyz - bodies[i].inertialPos.xyz);\n',
    '    acc.rLin = m * (opaque3(pos.xyz - bodies[i].initialPos.xyz) + (bodies[i].inertialPos.xyz - bodies[i].vel.xyz));\n',
    "accumulate's inertial residual",
  );
  // finishBody: x −= dx into lo, then whole ulps into hi
  s = rewrite(
    s,
    '  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);\n',
    '  var hi = pos.xyz;\n  var lo = bodies[i].inertialPos.xyz - vec3f(v1, v2, v3);\n  transferLo(&hi, &lo);\n' +
      '  bodies[i].pos = vec4f(hi, pos.w);\n  bodies[i].inertialPos = vec4f(lo, bodies[i].inertialPos.w);\n',
    "finishBody's update",
  );
  // updateVelocities: v = ((hi − x⁻) + lo − lo_start) / h; vel.w was set at the warm start
  const end = mode === 'compensated'
    ? ''
    : '    bodies[i].pos = vec4f(bodies[i].pos.xyz + bodies[i].inertialPos.xyz, bodies[i].pos.w);\n    bodies[i].inertialPos = vec4f(vec3f(0.0), bodies[i].inertialPos.w);\n';
  s = rewrite(
    s,
    '    bodies[i].vel = vec4f((bodies[i].pos.xyz - bodies[i].initialPos.xyz) / params.dt, prevUp);\n',
    '    bodies[i].vel = vec4f((opaque3(bodies[i].pos.xyz - bodies[i].initialPos.xyz) + (bodies[i].inertialPos.xyz - bodies[i].angVel.xyz)) / params.dt, bodies[i].vel.w);\n' + end,
    "updateVelocities' velocity",
  );
  return `${HELPERS_WGSL}\n${s}`;
}

/** The particle module `code` (./wgsl-particles.ts, with its strain-limit and bending rows) with the variant `mode`. */
export function positionPrecisionParticlesWGSL(code: string, mode: PositionPrecision | null): string {
  if (!mode) return code;
  let s = rewrite(
    evalAtHiLo(code),
    '    acc.r = m * (bodies[i].pos.xyz - bodies[i].inertialPos.xyz);\n',
    '    acc.r = m * (opaque3(bodies[i].pos.xyz - bodies[i].initialPos.xyz) + (bodies[i].inertialPos.xyz - bodies[i].vel.xyz));\n',
    "accumulateParticle's inertial residual",
  );
  s = rewrite(
    s,
    '  let pos = bodies[i].pos;\n  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);\n',
    '  let pos = bodies[i].pos;\n  var hi = pos.xyz;\n  var lo = bodies[i].inertialPos.xyz - vec3f(v1, v2, v3);\n  transferLo(&hi, &lo);\n' +
      '  bodies[i].pos = vec4f(hi, pos.w);\n  bodies[i].inertialPos = vec4f(lo, bodies[i].inertialPos.w);\n',
    "finishParticle's update",
  );
  // Rayleigh damping (./wgsl-damping.ts, when compiled in): the step's displacement with lo's change, not hi's alone
  // (at 4 km hi moves in steps of 2.4e-4 m, so a damped sheet there dissipated nothing like one at the origin)
  s = rewrite(
    s,
    '  return bodies[x].pos.xyz - bodies[x].initialPos.xyz;\n',
    '  return opaque3(bodies[x].pos.xyz - bodies[x].initialPos.xyz) + loMoved(u32(x));\n',
    "dampStep's displacement",
    -1,
  );
  // Tet damping (./wgsl-tet.ts, when compiled in; STE-3658 roadmap item 2) likewise
  s = rewrite(
    s,
    '  return bodies[t].pos.xyz - bodies[t].initialPos.xyz;\n',
    '  return opaque3(bodies[t].pos.xyz - bodies[t].initialPos.xyz) + loMoved(t);\n',
    "tetStep's displacement",
    -1,
  );
  return `${HELPERS_WGSL}\n${s}`;
}
