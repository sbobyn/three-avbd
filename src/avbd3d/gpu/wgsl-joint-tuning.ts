// Opt-in joint tuning (STE-3697, docs/FINDINGS.md "Joint error: the α bias, the load and the
// limits"): a variant of the built-in solve module, made by rewriting the lines below in its text.
// A solver without tuning compiles the module it did, byte for byte; the reference (../ref) has no
// such option. Each rewrite names the exact line it replaces and fails loudly if a later edit of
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

/** Opt-in joint tuning of the built-in solve module (GpuSolverOptions.joints, WorldOptions.joints). */
export interface JointTuning {
  /** Stabilization α of joint and hinge rows, in [0, 1] (default: the step's α, 0.99). */
  alpha?: number;
  /** Load penalty floor scale s >= 0 (default 0: none). */
  loadPenalty?: number;
  /** Hinge limit floor scale s >= 0: s times the lighter end's mass over dt² (default 0: none). */
  limitFloor?: number;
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
  return out.alpha === undefined && out.loadPenalty === undefined && out.limitFloor === undefined ? null : Object.freeze(out);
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
  // limitFloor alone on a module without hinges changes nothing
  if (!header.length) return code;
  return `// Joint tuning (wgsl-joint-tuning.ts)\n${header.join('\n')}\n${s}`;
}
