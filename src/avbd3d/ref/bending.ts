// Quadratic bending on four particles (STE-3653, D3-4, docs/CLOTH_DESIGN.md §1.3), not in the demo:
// opt-in, made only by a scene that asks for it, so the oracle's forces and every default result are
// untouched. The GPU variant (../gpu/wgsl-bending.ts, record T_BEND in ../gpu/layout.ts) is validated
// against this one.

import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import { clamp, cross, dot, length, min, sub3, vec3 } from './math.ts';
import type { Solver } from './solver.ts';

const e0 = vec3();
const e1 = vec3();
const e2 = vec3();
const e3 = vec3();
const e4 = vec3();
const n = vec3();
const s = vec3();

/** cot of the angle between a and b: a·b / |a × b|. */
const cot = (a: ArrayLike<number>, b: ArrayLike<number>): number => dot(a, b) / length(cross(n, a, b));

/**
 * The quadratic bending element of an interior edge (a hinge) between triangles (x0, x1, x2) and
 * (x1, x0, x3): x0–x1 is the shared edge, x2 and x3 the vertices opposite it. Energy
 * E = ½ k c |s|², s = Σ K_l x_l, with the cotangent weights
 * K = (c03 + c04, c01 + c02, −c01 − c03, −c02 − c04) of the shape it is made in (c0j the cotangent at
 * x0 between the edge and x0→xj, c1j at x1 between the reversed edge and x1→xj) and
 * c = 3 / (A0 + A1), the two triangles' areas (Bergou, Wardetzky, Harmon, Zorin and Grinspun 2006,
 * "A quadratic bending model for inextensible surfaces"; constants as there, not verified against
 * their code). s is 0 for any flat placement of the four points, so the rest shape is flat whatever
 * shape it is made in (a curved rest is not built; docs/CLOTH_DESIGN.md D3-4 note). Its Hessian is
 * constant, k c K_i² I on particle i, and positive semidefinite.
 *
 * In AVBD terms the element is a three-row soft constraint C = √c·s: its penalty ramps to the
 * stiffness k (N·m) with no λ (Eq. 16), warm-started as any penalty (Eq. 19), like a finite
 * DistanceConstraint; particle i stamps k c K_i² I and k c K_i s. Stiffness 0 disables it. In the VBD
 * comparison mode it is a spring of min(k, vbdStiffness) from the first step.
 *
 * Opt-in Rayleigh damping (`damping` β in seconds > 0; STE-3653, D3-6): the force −β k c K_i Σ K_l v_l
 * on particle i, v the displacement over the step / dt: particle i stamps (β/dt) k c K_i² I and
 * (β/dt) k c K_i Σ K_l Δx_l (Δx = x − x⁻). Not in the VBD comparison mode. Default 0: none.
 */
export class QuadraticBending extends Force {
  /** The third and fourth particles (bodyA and bodyB are the first two: the shared edge). */
  readonly bodyC: Rigid;
  readonly bodyD: Rigid;
  /** Cotangent weights of x0..x3. */
  readonly K: Float64Array;
  /** 3 / (A0 + A1), 1/m². */
  readonly c: number;
  stiffness: number;
  penalty = 0;
  /** Rayleigh damping β (s; 0: none): the bending rate's force is β times the material stiffness. */
  damping = 0;

  constructor(solver: Solver, x0: Rigid, x1: Rigid, x2: Rigid, x3: Rigid, stiffness: number) {
    const bodies = [x0, x1, x2, x3];
    if (!bodies.every((b) => b.particle)) throw new Error('QuadraticBending: its four bodies are particles');
    if (new Set(bodies).size !== 4) throw new Error('QuadraticBending: four different particles');
    if (!(stiffness >= 0 && Number.isFinite(stiffness))) throw new RangeError(`QuadraticBending: stiffness is finite and at least 0 (N·m), not ${stiffness}`);
    const weights = QuadraticBending.weights(x0.positionLin, x1.positionLin, x2.positionLin, x3.positionLin);
    super(solver, x0, x1);
    this.bodyC = x2;
    this.bodyD = x3;
    x2.forces.push(this);
    x3.forces.push(this);
    this.K = weights.K;
    this.c = weights.c;
    this.stiffness = stiffness;
  }

  /**
   * K and c of a hinge placed at p0..p3; throws if a triangle is degenerate (an angle's cotangent
   * would be unbounded: the GPU record never holds one).
   */
  static weights(p0: ArrayLike<number>, p1: ArrayLike<number>, p2: ArrayLike<number>, p3: ArrayLike<number>): { K: Float64Array; c: number } {
    sub3(e0, p1, p0);
    sub3(e1, p2, p0);
    sub3(e2, p3, p0);
    sub3(e3, p2, p1);
    sub3(e4, p3, p1);
    const a0 = length(cross(n, e0, e1)) / 2;
    const a1 = length(cross(n, e0, e2)) / 2;
    const scale = Math.max(dot(e0, e0), dot(e1, e1), dot(e2, e2), dot(e3, e3), dot(e4, e4));
    // The same scale-free floor addCloth drops degenerate triangles below (its TRIANGLE_FLOOR)
    if (!(a0 > 0.5e-9 * scale && a1 > 0.5e-9 * scale)) throw new Error('QuadraticBending: a degenerate triangle (area below 1e-9 of the longest edge squared)');
    const minus = vec3(-e0[0], -e0[1], -e0[2]);
    const c01 = cot(e0, e1);
    const c02 = cot(e0, e2);
    const c03 = cot(minus, e3);
    const c04 = cot(minus, e4);
    return { K: Float64Array.of(c03 + c04, c01 + c02, -c01 - c03, -c02 - c04), c: 3 / (a0 + a1) };
  }

  /** The four particles, in K's order. */
  get bodies(): [Rigid, Rigid, Rigid, Rigid] {
    return [this.bodyA!, this.bodyB, this.bodyC, this.bodyD];
  }

  override unlinkFromBodies(): void {
    super.unlinkFromBodies();
    for (const body of [this.bodyC, this.bodyD]) {
      const i = body.forces.indexOf(this);
      if (i >= 0) body.forces.splice(i, 1);
    }
  }

  /** s = Σ K_l x_l at the current positions (scratch). */
  private curvature(): Float64Array {
    const b = this.bodies;
    s[0] = s[1] = s[2] = 0;
    for (let l = 0; l < 4; l++) {
      const p = b[l].positionLin;
      const k = this.K[l];
      s[0] += k * p[0];
      s[1] += k * p[1];
      s[2] += k * p[2];
    }
    return s;
  }

  /** E = ½ k c |s|² at the current positions, with the material stiffness k. */
  energy(): number {
    const v = this.curvature();
    return 0.5 * this.stiffness * this.c * dot(v, v);
  }

  initialize(): boolean {
    const { solver } = this;
    if (solver.vbd) {
      this.penalty = min(this.stiffness, solver.vbdStiffness);
      return true;
    }
    // Warm-start the penalty (Eq. 19), clamped to the material stiffness, as a finite distance element's
    this.penalty = min(clamp(this.penalty * solver.gamma, PENALTY_MIN, PENALTY_MAX), this.stiffness);
    return true;
  }

  updatePrimal(body: Rigid, _alpha: number, sys: BodySystem): void {
    if (this.penalty <= 0) return;
    const i = this.bodies.indexOf(body);
    const v = this.curvature();
    // ∂C/∂x_i = √c K_i I: the row's Hessian block k c K_i² I and gradient k c K_i s
    const w = this.penalty * this.c * this.K[i];
    const h = w * this.K[i];
    sys.lhsLin[0] += h;
    sys.lhsLin[4] += h;
    sys.lhsLin[8] += h;
    sys.rhsLin[0] += w * v[0];
    sys.rhsLin[1] += w * v[1];
    sys.rhsLin[2] += w * v[2];
    if (this.damping > 0 && !this.solver.vbd) {
      // Rayleigh damping: (β/dt) k on the same rows, from Σ K_l Δx_l over the step
      const kd = (this.damping * this.stiffness * this.c * this.K[i]) / this.solver.dt;
      const hd = kd * this.K[i];
      sys.lhsLin[0] += hd;
      sys.lhsLin[4] += hd;
      sys.lhsLin[8] += hd;
      const b = this.bodies;
      for (let c = 0; c < 3; c++) {
        let rate = 0;
        for (let l = 0; l < 4; l++) rate += this.K[l] * (b[l].positionLin[c] - b[l].initialLin[c]);
        sys.rhsLin[c] += kd * rate;
      }
    }
  }

  updateDual(): void {
    const { solver } = this;
    if (solver.vbd || this.penalty <= 0) return;
    // Ramp the penalty (Eq. 12) by β|C|, |C| = √c |s|, up to the material stiffness (Eq. 16)
    const v = this.curvature();
    this.penalty = min(this.penalty + solver.betaLin * Math.sqrt(this.c) * length(v), min(this.stiffness, PENALTY_MAX));
  }
}
