// Opt-in joint tuning (STE-3697, docs/FINDINGS.md "Joint error: the α bias, the load and the
// limits"): a variant of the built-in solve module, made by rewriting the lines below in its text.
// A solver without tuning compiles the module it did, byte for byte; the reference (../ref) has none
// of these options but `alignHinges` (Solver.alignHinges). Each rewrite names the exact line it replaces and fails loudly if a later edit of
// ./wgsl-solve.ts moved it, so a remedy is never dropped silently.
//
// - `alpha`: the stabilization (Eq. 18) and the warm start's λ decay (Eq. 19, λ ← αγλ) of joint
//   and hinge rows (T_JOINT, T_HINGE, with the hinge's limit and motor; T_SWING_TWIST, whose warm
//   start and dual hold the same lines), in place of the step's α,
//   which contacts, springs and distance elements keep. At α = 0.99 a hard row under a steady load
//   rests at C* ≈ λ(1 − αγ) / (n k (1 − α)) (n iterations, k its penalty): the λ lost to the decay
//   each step is rebuilt only from the (1 − α) part of the error the row sees.
// - `loadPenalty` (s): a hard joint or hinge row's penalty is floored at the warm start by
//   s·|λ| / (|g| dt²): the mass the row carries (|λ|/|g|, under the world's gravity) over dt², as
//   massPenalty floors a row at its end bodies' own m/dt². Not in the dual update: there it feeds
//   back on λ within the step, and a 20-link chain no longer settled.
// - `limitFloor` (s; 2026-12-04, STE-3702): a hinge limit row's penalty is floored at the warm start by s·m/dt², m
//   the lighter dynamic end's mass: a contact row's mass floor, scaled. The default floor (hingeFloor, the lighter
//   end's moment about the axis over (dt L)²) is far softer, and a limit carrying more than its ends gives on impact
//   (a ragdoll landing on a forearm hyperextends the elbow 66°: docs/FINDINGS.md 2026-12-04 "A hinge limit gives
//   under its ragdoll's weight"). Hinge limits only: the motor, swing-twist limits and the dual keep theirs.
// - `alignHinges` (2026-12-04, STE-3745): a hinge's two off-axis rows, L (nA·u, nA·v) with u, v across B's axis nB, are 0
//   when the axes are opposite as well as when they are aligned, so a hinge whose swing passes 90° (a landing that
//   bends it off its axis) is pulled on to the flipped state and held there, where its angle is ill-conditioned and
//   its limit launches it (docs/FINDINGS.md 2026-12-04 "The elbow that jumps past its limit is a flipped hinge").
//   With it, while nA·nB < 0 the rows are dir·L·√(1 − nA·nB) instead (dir the unit direction of (nA·u, nA·v), equal to
//   the default rows at 90°, √2·L flipped) with Jacobians dir·∇m, m = L·√(1 − nA·nB): the gradient of 1 − nA·nB,
//   which pushes the axes back together; exactly flipped (|nA × nB| < 1e-4) it pushes about u. Two rows that are
//   continuous and 0 only when aligned cannot exist; these are continuous except at the exact flip. The primal and the
//   dual take them, with the step-start error c0, whenever the hinge is past 90° now or at the step start; otherwise
//   the default lines run as they are, in their own branch, so a hinge within 90° steps bit for bit as without the
//   option (200 capsule ragdolls: the default's numbers exactly). Same as ../ref Solver.alignHinges. Hinges only.
// - `holdYield` (2026-12-04, STE-3753): a plastic fixed joint (a T_JOINT with a yield, layout.ts J_YIELD) that has
//   yielded in a step does not unload in the step's later iterations. In the default dual, once the bodies sit a
//   little behind the rest a yield moved, λ_ang falls below the yield, and that weaker λ is the next step's warm
//   start, whose first iterate turns against too little torque: with a large torque arm a beam under a sustained
//   overload gains energy and spins (docs/FINDINGS.md 2026-12-04 "A plastic joint gains energy when its torque arm
//   is large", "Hold yield"). With it, a dual update that would take such a joint's force below the yield moves the
//   rest to the bodies instead and keeps λ_ang at the yield, in the direction of λ_ang before the update. Whether
//   it has yielded this step is c0Lin.w (layout.ts J_YIELDED_THIS_STEP): warmStartJoints writes it 0 every step and
//   the dual writes 1 when the joint yields. Negative values on free ball joints belong to gravityWarmStart and
//   those joints have no angular yield. A fixed joint that never yields, or yields
//   in every iteration, takes the default lines. Same as ../ref Solver.holdYield. Fixed joints only.
// - `hardening` (h, 1/rad; 2026-12-05, STE-3664): a plastic fixed joint's yield is yield·(1 + h·bend), the bend the
//   turn from restStart to rest (layout.ts J_REST_START, J_REST), so the yield has doubled at a bend of 1/h. The dual
//   tests the force against the yield at the bend before the update; a joint that yields (or is held, with
//   holdYield) moves its rest and then carries the yield at the bend it holds. A joint without a yield (c0Ang.w at
//   BIG) is untouched. Same as ../ref Solver.hardening. Fixed joints only; 0 compiles nothing.

/** Opt-in joint tuning of the built-in solve module (GpuSolverOptions.joints, WorldOptions.joints). */
export interface JointTuning {
  /** Stabilization α of joint and hinge rows, in [0, 1] (default: the step's α, 0.99). */
  alpha?: number;
  /** Load penalty floor scale s >= 0 (default 0: none). */
  loadPenalty?: number;
  /** Hinge limit floor scale s >= 0: s times the lighter end's mass over dt² (default 0: none). */
  limitFloor?: number;
  /** Hinge off-axis rows that are 0 only when the axes are aligned (default false). */
  alignHinges?: boolean;
  /** A plastic fixed joint that has yielded in a step does not unload in it (default false). */
  holdYield?: boolean;
  /** h >= 0 (1/rad): a plastic fixed joint's yield is yield·(1 + h·bend); it has doubled at a bend of 1/h (default 0: none). */
  hardening?: number;
}

/** Throws unless `t` is a JointTuning this solver takes (naming `what`); returns a frozen copy, or null when it changes nothing. */
export function checkJointTuning(t: JointTuning | undefined | null, what: string): Readonly<JointTuning> | null {
  if (t === undefined || t === null) return null;
  if (typeof t !== 'object') throw new Error(`${what}: joints must be an object`);
  const out: JointTuning = {};
  if (t.alpha !== undefined) {
    if (typeof t.alpha !== 'number' || !(t.alpha >= 0 && t.alpha <= 1)) throw new Error(`${what}: joints.alpha must be a number in [0, 1], not ${String(t.alpha)}`);
    out.alpha = t.alpha;
  }
  if (t.loadPenalty !== undefined) {
    if (typeof t.loadPenalty !== 'number' || !(t.loadPenalty >= 0) || !Number.isFinite(Math.fround(t.loadPenalty))) {
      throw new Error(`${what}: joints.loadPenalty must be a finite number >= 0, not ${String(t.loadPenalty)}`);
    }
    if (t.loadPenalty > 0) out.loadPenalty = t.loadPenalty;
  }
  if (t.limitFloor !== undefined) {
    if (typeof t.limitFloor !== 'number' || !(t.limitFloor >= 0) || !Number.isFinite(Math.fround(t.limitFloor))) {
      throw new Error(`${what}: joints.limitFloor must be a finite number >= 0, not ${String(t.limitFloor)}`);
    }
    if (t.limitFloor > 0) out.limitFloor = t.limitFloor;
  }
  if (t.alignHinges !== undefined) {
    if (typeof t.alignHinges !== 'boolean') throw new Error(`${what}: joints.alignHinges must be a boolean, not ${String(t.alignHinges)}`);
    if (t.alignHinges) out.alignHinges = true;
  }
  if (t.holdYield !== undefined) {
    if (typeof t.holdYield !== 'boolean') throw new Error(`${what}: joints.holdYield must be a boolean, not ${String(t.holdYield)}`);
    if (t.holdYield) out.holdYield = true;
  }
  if (t.hardening !== undefined) {
    if (typeof t.hardening !== 'number' || !(t.hardening >= 0) || !Number.isFinite(Math.fround(t.hardening))) {
      throw new Error(`${what}: joints.hardening must be a finite number >= 0 (1/rad), not ${String(t.hardening)}`);
    }
    if (t.hardening > 0) out.hardening = t.hardening;
  }
  return out.alpha === undefined && out.loadPenalty === undefined && out.limitFloor === undefined && out.alignHinges === undefined && out.holdYield === undefined &&
      out.hardening === undefined
    ? null
    : Object.freeze(out);
}

/** An f32 literal of x (finite). */
const f32 = (x: number): string => {
  const s = String(Math.fround(x));
  return /[.e]/.test(s) ? s : `${s}.0`;
};

/** Replace every occurrence of `from` in `code` by `to`, requiring at least one (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length < 2) throw new Error(`tuneJointsWGSL: the solve module no longer holds ${what}; update ./wgsl-joint-tuning.ts`);
  return parts.join(to);
}

/**
 * The built-in solve module `code` (./wgsl-solve.ts solveBodyAuxWGSL, solveWGSLFor, or a
 * native-sensor variant) with the joint rows tuned by `t`; `code` itself when `t` is null.
 */
export function tuneJointsWGSL(code: string, t: Readonly<JointTuning> | null): string {
  if (!t) return code;
  let s = code;
  const hinge = s.includes('fn warmStartHinge(');
  const header: string[] = [];
  if (t.alpha !== undefined) {
    header.push(`const JOINT_ALPHA: f32 = ${f32(t.alpha)};`);
    // Warm start (Eq. 19): warmStartJoints, and warmStartHinge in a hinge module
    s = rewrite(s, 'let decay = params.alpha * params.gamma;', 'let decay = JOINT_ALPHA * params.gamma;', "the joints' warm-start decay");
    // Dual (dualJoint, dualHinge)
    s = rewrite(s, '  let alpha = pc.alpha;\n  var penLin', '  let alpha = JOINT_ALPHA;\n  var penLin', "the joints' dual α");
    // Primal: addJoint's rows (and the hinge's, through addHingeRows); a distance element keeps the step's α
    s = rewrite(s, 'fn addJoint(acc: ptr<function, Acc>, j: u32, alpha: f32, i: u32) {\n  let t = info[j].x;\n', 'fn addJoint(acc: ptr<function, Acc>, j: u32, stepAlpha: f32, i: u32) {\n  let t = info[j].x;\n  let alpha = JOINT_ALPHA;\n', "addJoint's α");
    if (s.includes('addDistance(acc, j, alpha, i);')) s = rewrite(s, 'addDistance(acc, j, alpha, i);', 'addDistance(acc, j, stepAlpha, i);', "addJoint's distance branch");
  }
  if (t.loadPenalty !== undefined) {
    header.push(`const JOINT_LOAD_PENALTY: f32 = ${f32(t.loadPenalty)};`);
    header.push(`/** A hard row's load floor: JOINT_LOAD_PENALTY |lambda| / (|g| dt^2), 0 without gravity. */
fn jointLoadFloor(lambda: vec3f) -> f32 {
  let g = abs(params.gravity);
  if (g < 1e-3) { return 0.0; }
  return min(JOINT_LOAD_PENALTY * length(lambda) / (g * params.dt * params.dt), PENALTY_MAX);
}`);
    // warmStartJoints (T_JOINT): the floor PENALTY_MIN becomes the larger of it and the load's
    s = rewrite(s, 'joints[j].penLin = vec4f(min(clamp(k.penLin.xyz * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX)), vec3f(k.penLin.w)), k.penLin.w);',
      'joints[j].penLin = vec4f(min(clamp(k.penLin.xyz * params.gamma, vec3f(max(PENALTY_MIN, jointLoadFloor(k.lamLin.xyz * decay))), vec3f(PENALTY_MAX)), vec3f(k.penLin.w)), k.penLin.w);', "warmStartJoints' linear penalty");
    s = rewrite(s, 'joints[j].penAng = vec4f(min(clamp(k.penAng.xyz * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX)), vec3f(k.penAng.w)), k.penAng.w);',
      'joints[j].penAng = vec4f(min(clamp(k.penAng.xyz * params.gamma, vec3f(max(PENALTY_MIN, jointLoadFloor(k.lamAng.xyz * decay))), vec3f(PENALTY_MAX)), vec3f(k.penAng.w)), k.penAng.w);', "warmStartJoints' angular penalty");
    if (hinge) {
      // warmStartHinge: the ball-socket and off-axis rows (the limit and the motor keep theirs)
      s = rewrite(s, 'clamp(k.penLin.xyz * params.gamma, vec3f(linFloor), vec3f(PENALTY_MAX))', 'clamp(k.penLin.xyz * params.gamma, vec3f(max(linFloor, jointLoadFloor(k.lamLin.xyz * decay))), vec3f(PENALTY_MAX))', "warmStartHinge's linear penalty");
      s = rewrite(s, 'clamp(k.penAng.xy * params.gamma, vec2f(offFloor), vec2f(PENALTY_MAX))', 'clamp(k.penAng.xy * params.gamma, vec2f(max(offFloor, jointLoadFloor(vec3f(k.lamAng.xy * decay, 0.0)))), vec2f(PENALTY_MAX))', "warmStartHinge's off-axis penalty");
    }
  }
  if (t.limitFloor !== undefined && hinge) {
    header.push(`const JOINT_LIMIT_FLOOR: f32 = ${f32(t.limitFloor)};`);
    header.push(`/** A hinge limit row's least penalty: JOINT_LIMIT_FLOOR times the lighter dynamic end's mass over dt^2. */
fn hingeLimitMassFloor(a: i32, b: i32) -> f32 {
  var m = BIG;
  if (bodies[b].size.w > 0.0) { m = bodies[b].size.w; }
  if (a >= 0 && bodies[a].size.w > 0.0) { m = min(m, bodies[a].size.w); }
  if (m >= BIG) { return PENALTY_MIN; }
  return clamp(JOINT_LIMIT_FLOOR * m / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
}`);
    // warmStartHinge: the limit row's penalty (penAng.z), cold and warm; the motor keeps hingeFloor
    s = rewrite(s, 'joints[j].penAng = vec4f(vec2f(min(offFloor, k.penAng.w)), floor, k.penAng.w);',
      'joints[j].penAng = vec4f(vec2f(min(offFloor, k.penAng.w)), max(floor, hingeLimitMassFloor(a, b)), k.penAng.w);', "warmStartHinge's cold limit penalty");
    s = rewrite(s, 'max(max(k.penAng.z * params.gamma, PENALTY_MIN), floor)', 'max(max(k.penAng.z * params.gamma, PENALTY_MIN), max(floor, hingeLimitMassFloor(a, b)))', "warmStartHinge's limit penalty");
  }
  if (t.alignHinges && hinge) {
    header.push('const JOINT_ALIGN_HINGES: bool = true;');
    // The default lines stay as they are, in their own branch, so a hinge within 90° steps bit for bit as without the
    // option (a merged value between them would let the compiler round them differently)
    header.push(`/** alignHinges: whether a hinge's axes (A's, B's) point more than 90° apart at the poses qa, qb. */
fn hingeFlipped(k: Joint, qa: vec4f, qb: vec4f) -> bool {
  return dot(qrotate(qa, k.restStart.xyz), qrotate(qb, hingeAxisB(k))) < 0.0;
}

/** alignHinges: the unit direction of (n.u, n.v), (1, 0) exactly flipped (|n x nb| < 1e-4). */
fn hingeAlignedDir(n: vec3f, nb: vec3f, u: vec3f, v: vec3f) -> vec2f {
  let p = vec2f(dot(n, u), dot(n, v));
  return select(p / max(length(p), 1e-30), vec2f(1.0, 0.0), length(cross(n, nb)) < 1e-4);
}

/** alignHinges: hingeOff's off-axis error, past 90° dir L sqrt(1 - nA.nB) (0 only when aligned). */
fn hingeOffAligned(k: Joint, qa: vec4f, qb: vec4f) -> vec2f {
  let n = qrotate(qa, k.restStart.xyz);
  let basis = orthonormal(hingeAxisB(k));
  let u = qrotate(qb, basis[1]);
  let v = qrotate(qb, basis[2]);
  let nb = qrotate(qb, basis[0]);
  let c = dot(n, nb);
  if (c < 0.0) { return hingeAlignedDir(n, nb, u, v) * (sqrt(1.0 - c) * k.lamAng.w); }
  return vec2f(dot(n, u) * k.lamAng.w, dot(n, v) * k.lamAng.w);
}

/** alignHinges: dualHinge's stabilized off-axis error; past 90° the step-start error is taken by its size. */
fn hingeAlignedError(k: Joint, qa: vec4f, qb: vec4f, qa0: vec4f, qb0: vec4f, alpha: f32, hard: bool) -> vec2f {
  let Cnow = hingeOffAligned(k, qa, qb);
  let c0 = select(vec2f(0.0), hingeOffAligned(k, qa0, qb0) * alpha, hard);
  return select(Cnow - c0, Cnow * ((length(Cnow) - length(c0)) / max(length(Cnow), 1e-30)), hingeFlipped(k, qa, qb));
}

/** alignHinges: addHingeRows' off-axis rows when the hinge is past 90° now or at the step start (c0: the aligned step-start error). */
fn addAlignedHingeRows(acc: ptr<function, Acc>, k: Joint, n: vec3f, nb: vec3f, u: vec3f, v: vec3f, c0: vec2f, sg: f32, L: f32) {
  let cAlign = dot(n, nb);
  var Coff = vec2f(dot(n, u) * L, dot(n, v) * L);
  var ju = cross(n, u) * (sg * L);
  var jv = cross(n, v) * (sg * L);
  if (cAlign < 0.0) {
    // dir times the gradient of m = L sqrt(1 - nA.nB); exactly flipped, about u
    let dir = hingeAlignedDir(n, nb, u, v);
    let m = sqrt(1.0 - cAlign);
    Coff = dir * (m * L);
    let x = cross(n, nb);
    let g = select(x, u, length(x) < 1e-4) * (-sg * L / (2.0 * m));
    ju = g * dir.x;
    jv = g * dir.y;
  }
  // Past 90° the step-start error is taken by its size: its direction turns fast near the flip
  let C = select(Coff - c0, Coff * ((length(Coff) - length(c0)) / max(length(Coff), 1e-30)), cAlign < 0.0);
  let F = k.penAng.xy * C + k.lamAng.xy;
  addRow(acc, vec3f(0.0), ju, k.penAng.x, F.x);
  addRow(acc, vec3f(0.0), jv, k.penAng.y, F.y);
}`);
    // dualHinge's off-axis error
    const dual = '    let C = hingeOff(k, rotA(a), bodies[b].rot) - select(vec2f(0.0), hingeOff(k, rotA0(a), bodies[b].initialRot) * alpha, hard);\n';
    s = rewrite(s, dual, `    var C: vec2f;
    if (hingeFlipped(k, rotA(a), bodies[b].rot) || hingeFlipped(k, rotA0(a), bodies[b].initialRot)) {
      C = hingeAlignedError(k, rotA(a), bodies[b].rot, rotA0(a), bodies[b].initialRot, alpha, hard);
    } else {
  ${dual.replace('    let C = ', '    C = ')}    }
`, "dualHinge's off-axis error");
    // addHingeRows' off-axis rows
    const rows = `    let C = vec2f(dot(n, u) * L, dot(n, v) * L) - c0;
    let F = k.penAng.xy * C + k.lamAng.xy;
    addRow(acc, vec3f(0.0), cross(n, u) * (sg * L), k.penAng.x, F.x);
    addRow(acc, vec3f(0.0), cross(n, v) * (sg * L), k.penAng.y, F.y);
`;
    s = rewrite(s, rows, `    if (hingeFlipped(k, rotA(a), qb) || hingeFlipped(k, rotA0(a), bodies[b].initialRot)) {
      let c0a = select(vec2f(0.0), hingeOffAligned(k, rotA0(a), bodies[b].initialRot) * alpha, k.penAng.w >= HARD);
      addAlignedHingeRows(acc, k, n, qrotate(qb, basis[0]), u, v, c0a, sg, L);
    } else {
${rows}    }
`, "addHingeRows' off-axis rows");
  }
  if (t.holdYield) {
    header.push('const JOINT_HOLD_YIELD: bool = true;');
    // The fixed joint's dual: its yield (T_JOINT only: the other types' duals return before it)
    s = rewrite(s,
      '        if (force > yieldForce && !(limit < BIG && force > limit)) {\n' +
      '          lamAng = vec4f(lamAng.xyz * (yieldForce / force), lamAng.w);\n' +
      '          yielded = true;\n' +
      '        }\n',
      '        if (force > yieldForce && !(limit < BIG && force > limit)) {\n' +
      '          lamAng = vec4f(lamAng.xyz * (yieldForce / force), lamAng.w);\n' +
      '          yielded = true;\n' +
      '        } else if (k.c0Lin.w != 0.0 && !(limit < BIG && force > limit) && dot(k.lamAng.xyz, k.lamAng.xyz) > 0.0) {\n' +
      '          // holdYield: having yielded this step (c0Lin.w), it does not unload behind the rest it moved: the rest\n' +
      '          // follows the bodies and the force stays at the yield, in the direction it had before this update\n' +
      '          lamAng = vec4f(k.lamAng.xyz * (yieldForce / length(k.lamAng.xyz)), lamAng.w);\n' +
      '          yielded = true;\n' +
      '        }\n',
      "the fixed joint's yield");
    s = rewrite(s,
      '  if (yielded) {\n' +
      '    joints[j].rest = rest;\n' +
      '    joints[j].c0Ang = vec4f(0.0, 0.0, 0.0, k.c0Ang.w);\n' +
      '  }\n',
      '  if (yielded) {\n' +
      '    joints[j].rest = rest;\n' +
      '    joints[j].c0Ang = vec4f(0.0, 0.0, 0.0, k.c0Ang.w);\n' +
      '    joints[j].c0Lin = vec4f(k.c0Lin.xyz, 1.0); // holdYield: it has yielded this step\n' +
      '  }\n',
      "the fixed joint's yielded rest");
  }
  if (t.hardening !== undefined) {
    header.push(`const JOINT_HARDENING: f32 = ${f32(t.hardening)};`);
    header.push(`/** hardening: the turn (rad) from the rest a joint started with, r0, to the one it holds, r (as dualJoint's breakBend test). */
fn jointBend(r0: vec4f, r: vec4f) -> f32 {
  let d = qmul(qconj(r0), r);
  return 2.0 * atan2(length(d.xyz), abs(d.w));
}`);
    // The fixed joint's dual: the yield at the bend held before the update (none: c0Ang.w at BIG, as it was)
    s = rewrite(s, '      let yieldForce = k.c0Ang.w;\n',
      '      let yieldForce = select(k.c0Ang.w, k.c0Ang.w * (1.0 + JOINT_HARDENING * jointBend(k.restStart, k.rest)), k.c0Ang.w < BIG);\n',
      "the fixed joint's yield force");
    // After a yield moves the rest: the force carried is the yield at the bend the joint now holds
    s = rewrite(s, '    rest = normalize(qmul(qconj(rotA(a)), bodies[b].rot));\n',
      '    rest = normalize(qmul(qconj(rotA(a)), bodies[b].rot));\n' +
      '    // hardening: it carries the yield at the bend it now holds\n' +
      '    lamAng = vec4f(lamAng.xyz * (k.c0Ang.w * (1.0 + JOINT_HARDENING * jointBend(k.restStart, rest)) / max(length(lamAng.xyz), 1e-30)), lamAng.w);\n',
      "the fixed joint's yielded rest");
  }
  // limitFloor or alignHinges alone on a module without hinges changes nothing
  if (!header.length) return code;
  return `// Joint tuning (wgsl-joint-tuning.ts)\n${header.join('\n')}\n${s}`;
}
