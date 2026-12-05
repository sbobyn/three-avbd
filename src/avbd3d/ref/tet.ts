// Tetrahedral soft bodies (STE-3658, D5 slice 1, docs/SOFT_BODY_DESIGN.md §1, §5): a Stable Neo-Hookean
// tetrahedron on four particles, a lattice mesher for boxes, and a particle-against-plane contact for
// tests, none in the demo. Opt-in: made only by a scene that asks for one, so the oracle's forces and
// every default result are untouched. The GPU element (T_TET) will be validated against this one.

import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import { clamp, cross, dot, min, type V3, vec3 } from './math.ts';
import type { Solver } from './solver.ts';

/** Lamé parameters of linear elasticity from Young's modulus E (Pa) and Poisson's ratio ν. */
export function lame(youngs: number, poisson: number): { mu: number; lambda: number } {
  if (!(youngs > 0 && Number.isFinite(youngs))) throw new RangeError(`lame: Young's modulus is finite and above 0 (Pa), not ${youngs}`);
  if (!(poisson >= 0 && poisson < 0.5)) throw new RangeError(`lame: Poisson's ratio is in [0, 0.5), not ${poisson}`);
  return { mu: youngs / (2 * (1 + poisson)), lambda: (youngs * poisson) / ((1 + poisson) * (1 - 2 * poisson)) };
}

/**
 * The energy's μ and λ for Lamé parameters (μ_L, λ_L): μ = μ_L and λ = λ_L + μ_L, so that its stress
 * linearises to Hooke's law (Smith, de Goes and Kim 2018, §3.4, "the reparameterization of Eqn. 13").
 */
export function snhParameters(youngs: number, poisson: number): { mu: number; lambda: number } {
  const l = lame(youngs, poisson);
  return { mu: l.mu, lambda: l.lambda + l.mu };
}

const d1 = vec3();
const d2 = vec3();
const d3 = vec3();
const c0 = vec3();
const c1 = vec3();
const c2 = vec3();
const g = vec3();
const d = vec3();
const q0 = vec3();
const q1 = vec3();
const q2 = vec3();
const y = vec3();
const fg = vec3();
const strain = new Float64Array(9);

/**
 * One linear tetrahedron on particles x0..x3, with the Stable Neo-Hookean energy without its origin
 * barrier (Smith, de Goes and Kim 2018, "Stable Neo-Hookean Flesh Simulation", Eqn. 11; the VBD paper
 * uses the same: "Neo-Hookean [Smith et al. 2018] materials (without the logarithmic term)"):
 *
 *   E = V₀ [ μ/2 (|F|² − 3) + λ/2 (J − α)² ],  F = D_s D_m⁻¹,  J = det F,  α = 1 + μ/λ,
 *
 * with D_s's columns x_l − x_0 (l = 1..3), D_m the same at rest and V₀ the rest volume. Rest is
 * stress-free (α makes P(I) = 0) and the energy is finite through inversion. Use `snhParameters` to
 * get μ and λ from Young's modulus and Poisson's ratio.
 *
 * Particle i's block, with g_i row i of D_m⁻¹ (g_0 = −g_1 − g_2 − g_3), so that moving x_i changes F
 * by δx g_iᵀ:
 *   gradient  ∂E/∂x_i = V₀ P(F) g_i,  P = μF + λ(J − α) cof(F)
 *   Hessian   ∂²E/∂x_i² = V₀ (μ|g_i|² I + λ d_i d_iᵀ),  d_i = cof(F) g_i = ∂J/∂x_i
 * The Hessian block is exact, not an approximation: J is affine in any one vertex (det(F + u vᵀ) is
 * affine in u), so λ(J − α)∂²J/∂x_i² is 0, and |F|² is quadratic in x_i. It is positive semi-definite
 * for μ, λ ≥ 0 whatever F is, inverted or flat (docs/SOFT_BODY_DESIGN.md §1.3).
 *
 * In AVBD terms it is an energy element: no λ, no penalty, no ramp, no dual update (§1.4). The VBD
 * comparison mode leaves it as it is (it is a VBD element).
 *
 * Opt-in damping (`damping` β in seconds > 0; STE-3658, 2026-12-05, docs/SOFT_BODY_DESIGN.md "Roadmap after
 * slice 3", item 2): strain-rate (Kelvin–Voigt) damping, the gradient of the dissipation
 *   Φ = (β V₀ / dt) [ μ |ΔE|² + λ_L/2 (tr ΔE)² ],  ΔE = ½(FᵀF − F⁻ᵀF⁻),  λ_L = λ − μ (≥ 0 for ν ≥ 0),
 * with F⁻ the deformation at the step's start (x⁻). Corner i's force is ∂Φ/∂x_i = (β V₀/dt) F S′ g_i,
 * S′ = 2μ ΔE + λ_L tr(ΔE) I: zero for any rigid motion of the step (translation, and rotation of any angle,
 * stretched or not, since FᵀF is unchanged), with no net force or torque (S′ symmetric). About rest it is
 * Rayleigh damping, β times the stiffness (S′/dt is the linearised stress of the strain rate). Its exact
 * block is (β V₀/dt) [μ |g_i|² F Fᵀ + λ (F g_i)(F g_i)ᵀ + (g_iᵀ S′ g_i) I] = P + wγ I (w = β V₀/dt, γ = g_iᵀ S′ g_i).
 * The stamp clamps the last term: P + max(wγ, −λ_min(P)) I, the exact block wherever that is positive
 * semi-definite and the nearest positive semi-definite shift of it elsewhere (λ_min exact, by Jacobi). Before
 * 2026-12-05 (the stamp comparison, docs/FINDINGS.md) the stamp took |g_iᵀ S′ g_i|, as DistanceConstraint's
 * damping joins its geometric stiffness by magnitude. Not in the VBD comparison mode (as distance and bending damping). Default 0: none, and every
 * result is what it was without the field. Rayleigh damping on the Hessian's Gauss–Newton blocks was
 * withdrawn: it damps a rigidly spinning cube (docs/FINDINGS.md 2026-12-05).
 */
export class TetElement extends Force {
  readonly bodyC: Rigid;
  readonly bodyD: Rigid;
  /** D_m⁻¹, row-major. */
  readonly restInverse: Float64Array;
  /** Rest volume V₀ (m³), above 0. */
  readonly restVolume: number;
  /** The rest edges X_l − X_0 (l = 1..3), three after another: D_m's columns (the GPU record keeps them). */
  readonly restEdges: Float64Array;
  /** μ and λ of the energy (Pa); see `snhParameters`. */
  mu: number;
  lambda: number;
  /**
   * Strain-rate damping β (s; 0: none): see the class comment. Finite and at least 0; anything else throws a
   * RangeError and leaves β as it was (2026-12-05: before, a negative or NaN β was silently off).
   */
  get damping(): number {
    return this.beta;
  }
  set damping(beta: number) {
    if (!(beta >= 0 && Number.isFinite(beta))) throw new RangeError(`TetElement: damping β is finite and at least 0 (s), not ${beta}`);
    this.beta = beta;
  }
  private beta = 0;

  constructor(solver: Solver, x0: Rigid, x1: Rigid, x2: Rigid, x3: Rigid, material: { mu: number; lambda: number }) {
    const bodies = [x0, x1, x2, x3];
    if (!bodies.every((b) => b.particle)) throw new Error('TetElement: its four bodies are particles');
    if (new Set(bodies).size !== 4) throw new Error('TetElement: four different particles');
    if (!(material.mu > 0 && Number.isFinite(material.mu) && material.lambda > 0 && Number.isFinite(material.lambda))) {
      throw new RangeError(`TetElement: μ and λ are finite and above 0, not ${material.mu} and ${material.lambda}`);
    }
    const rest = TetElement.rest(x0.positionLin, x1.positionLin, x2.positionLin, x3.positionLin);
    super(solver, x0, x1);
    this.bodyC = x2;
    this.bodyD = x3;
    x2.forces.push(this);
    x3.forces.push(this);
    this.restInverse = rest.inverse;
    this.restVolume = rest.volume;
    this.restEdges = rest.edges;
    this.mu = material.mu;
    this.lambda = material.lambda;
  }

  /**
   * D_m⁻¹, V₀ and the rest edges p_l − p0 (in f64) of a tet placed at p0..p3. Throws unless it is positively oriented
   * ((p1 − p0) · ((p2 − p0) × (p3 − p0)) > 0) and not degenerate (V₀ above 1e-9 of the longest edge
   * cubed over 6).
   */
  static rest(p0: ArrayLike<number>, p1: ArrayLike<number>, p2: ArrayLike<number>, p3: ArrayLike<number>): { inverse: Float64Array; volume: number; edges: Float64Array } {
    const a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    const b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    const c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
    const det = a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1]) + c[0] * (a[1] * b[2] - a[2] * b[1]);
    const longest = Math.max(dot(a, a), dot(b, b), dot(c, c), ...[[b, a], [c, a], [c, b]].map(([u, v]) => (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2 + (u[2] - v[2]) ** 2));
    if (!(det > 1e-9 * longest ** 1.5)) throw new Error(`TetElement: the rest shape is inverted or degenerate (6 V₀ = ${det})`);
    // D_m has columns a, b, c; its inverse's rows are (b × c, c × a, a × b) / det
    const inverse = new Float64Array(9);
    const rows = [cross(vec3(), b, c), cross(vec3(), c, a), cross(vec3(), a, b)];
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) inverse[r * 3 + k] = rows[r][k] / det;
    return { inverse, volume: det / 6, edges: Float64Array.of(...a, ...b, ...c) };
  }

  /** The four particles, in D_m's order. */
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

  /** α = 1 + μ/λ: the volume the (J − α)² term is centred on, so that rest is stress-free. */
  get restAlpha(): number {
    return 1 + this.mu / this.lambda;
  }

  /**
   * F's columns into c0..c2 (scratch), from edge vectors (x_l − x_0), never from absolute positions.
   * F = Σ_l (x_l − x_0) (row l of D_m⁻¹)ᵀ, so column k of F is Σ_l (x_l − x_0) B[l][k].
   */
  private deformation(): void {
    const [x0, x1, x2, x3] = this.bodies;
    const p0 = x0.positionLin;
    for (let r = 0; r < 3; r++) {
      d1[r] = x1.positionLin[r] - p0[r];
      d2[r] = x2.positionLin[r] - p0[r];
      d3[r] = x3.positionLin[r] - p0[r];
    }
    const B = this.restInverse;
    for (let r = 0; r < 3; r++) {
      c0[r] = d1[r] * B[0] + d2[r] * B[3] + d3[r] * B[6];
      c1[r] = d1[r] * B[1] + d2[r] * B[4] + d3[r] * B[7];
      c2[r] = d1[r] * B[2] + d2[r] * B[5] + d3[r] * B[8];
    }
  }

  /** J = det F at the current positions. */
  volumeRatio(): number {
    this.deformation();
    return dot(c0, cross(d, c1, c2));
  }

  /** E at the current positions (J). */
  energy(): number {
    this.deformation();
    const ic = dot(c0, c0) + dot(c1, c1) + dot(c2, c2);
    const j = dot(c0, cross(d, c1, c2));
    const s = j - this.restAlpha;
    return this.restVolume * (0.5 * this.mu * (ic - 3) + 0.5 * this.lambda * s * s);
  }

  /**
   * Particle `corner`'s gradient (into `grad`) and 3×3 Hessian block (into `hess`, row-major) at the
   * current positions: the stamp updatePrimal adds.
   */
  block(corner: number, grad: V3, hess: Float64Array): void {
    this.deformation();
    const B = this.restInverse;
    if (corner === 0) for (let k = 0; k < 3; k++) g[k] = -(B[k] + B[3 + k] + B[6 + k]);
    else for (let k = 0; k < 3; k++) g[k] = B[(corner - 1) * 3 + k];
    // cof(F)'s columns are (c1 × c2, c2 × c0, c0 × c1); d = cof(F) g, J = c0 · (c1 × c2)
    const k0 = cross(vec3(), c1, c2);
    const k1 = cross(vec3(), c2, c0);
    const k2 = cross(vec3(), c0, c1);
    const j = dot(c0, k0);
    for (let r = 0; r < 3; r++) d[r] = k0[r] * g[0] + k1[r] * g[1] + k2[r] * g[2];
    const V = this.restVolume;
    const s = this.lambda * (j - this.restAlpha);
    // P g = μ F g + λ(J − α) d, F g = Σ_k c_k g_k
    for (let r = 0; r < 3; r++) grad[r] = V * (this.mu * (c0[r] * g[0] + c1[r] * g[1] + c2[r] * g[2]) + s * d[r]);
    const diag = V * this.mu * dot(g, g);
    const w = V * this.lambda;
    // w (d_r d_c), so the block is symmetric to the bit
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) hess[r * 3 + c] = w * (d[r] * d[c]) + (r === c ? diag : 0);
    }
  }

  /** ΔE = ½(FᵀF − F⁻ᵀF⁻) into `strain` (row-major, symmetric), F's columns left in c0..c2 (scratch). */
  private strainChange(strain: Float64Array): void {
    const [x0, x1, x2, x3] = this.bodies;
    const p0 = x0.initialLin;
    const B = this.restInverse;
    // F⁻'s columns from the step-start edges
    for (let r = 0; r < 3; r++) {
      d1[r] = x1.initialLin[r] - p0[r];
      d2[r] = x2.initialLin[r] - p0[r];
      d3[r] = x3.initialLin[r] - p0[r];
    }
    for (let r = 0; r < 3; r++) {
      q0[r] = d1[r] * B[0] + d2[r] * B[3] + d3[r] * B[6];
      q1[r] = d1[r] * B[1] + d2[r] * B[4] + d3[r] * B[7];
      q2[r] = d1[r] * B[2] + d2[r] * B[5] + d3[r] * B[8];
    }
    this.deformation();
    const now = [c0, c1, c2];
    const before = [q0, q1, q2];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) strain[3 * a + b] = 0.5 * (dot(now[a], now[b]) - dot(before[a], before[b]));
  }

  /** Φ at the current positions (J): the dissipation whose gradient is the damping force. 0 without damping. */
  dissipation(): number {
    if (!(this.damping > 0)) return 0;
    this.strainChange(strain);
    let sq = 0;
    for (let k = 0; k < 9; k++) sq += strain[k] * strain[k];
    const tr = strain[0] + strain[4] + strain[8];
    return ((this.damping * this.restVolume) / this.solver.dt) * (this.mu * sq + 0.5 * (this.lambda - this.mu) * tr * tr);
  }

  /**
   * Particle `corner`'s damping force ∂Φ/∂x_i (into `grad`) and block (into `hess`, row-major): the stamp, with
   * max(wγ, −λ_min(P)) in the last term (see the class comment), or with `exact` the signed wγ (the derivative of
   * the force).
   */
  dampingBlock(corner: number, grad: V3, hess: Float64Array, exact = false): void {
    this.strainChange(strain);
    const B = this.restInverse;
    if (corner === 0) for (let k = 0; k < 3; k++) g[k] = -(B[k] + B[3 + k] + B[6 + k]);
    else for (let k = 0; k < 3; k++) g[k] = B[(corner - 1) * 3 + k];
    const w = (this.damping * this.restVolume) / this.solver.dt;
    const lambdaL = this.lambda - this.mu;
    const tr = strain[0] + strain[4] + strain[8];
    // y = S′ g, S′ = 2μ ΔE + λ_L tr(ΔE) I; the force is w F y, F y = Σ_k c_k y_k
    for (let a = 0; a < 3; a++) y[a] = 2 * this.mu * (strain[3 * a] * g[0] + strain[3 * a + 1] * g[1] + strain[3 * a + 2] * g[2]) + lambdaL * tr * g[a];
    for (let r = 0; r < 3; r++) grad[r] = w * (c0[r] * y[0] + c1[r] * y[1] + c2[r] * y[2]);
    // F g, F Fᵀ and gᵀ S′ g
    for (let r = 0; r < 3; r++) fg[r] = c0[r] * g[0] + c1[r] * g[1] + c2[r] * g[2];
    const gg = this.mu * dot(g, g);
    // P = w(μ|g|² F Fᵀ + λ (F g)(F g)ᵀ), positive semi-definite
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const ffT = c0[r] * c0[c] + c1[r] * c1[c] + c2[r] * c2[c];
        hess[r * 3 + c] = w * (gg * ffT + this.lambda * (fg[r] * fg[c]));
      }
    }
    // wγ I, or (the stamp) clamped to −λ_min(P) where it would leave the block indefinite; wγ ≥ 0 never does
    const wg = w * dot(g, y);
    const iso = exact || wg >= 0 ? wg : Math.max(wg, -smallestEigenvalue(hess));
    hess[0] += iso;
    hess[4] += iso;
    hess[8] += iso;
  }

  initialize(): boolean {
    return true;
  }

  updatePrimal(body: Rigid, _alpha: number, sys: BodySystem): void {
    const corner = this.bodies.indexOf(body);
    this.block(corner, grad, hess);
    for (let i = 0; i < 9; i++) sys.lhsLin[i] += hess[i];
    for (let i = 0; i < 3; i++) sys.rhsLin[i] += grad[i];
    if (this.damping > 0 && !this.solver.vbd) {
      this.dampingBlock(corner, grad, hess);
      for (let i = 0; i < 9; i++) sys.lhsLin[i] += hess[i];
      for (let i = 0; i < 3; i++) sys.rhsLin[i] += grad[i];
    }
  }

  updateDual(): void {}
}

const grad = vec3();
const hess = new Float64Array(9);

const jacobi = new Float64Array(9);

/**
 * The smallest eigenvalue of a symmetric 3×3 (row-major): cyclic Jacobi rotations until the off-diagonal is 0 to
 * round-off, accurate to about ε times the largest eigenvalue whatever the spread (a closed form through acos
 * loses digits when eigenvalues coincide).
 */
function smallestEigenvalue(m: Float64Array): number {
  const a = jacobi;
  a.set(m);
  for (let sweep = 0; sweep < 32; sweep++) {
    const off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
    if (off <= 1e-36 * (a[0] * a[0] + a[4] * a[4] + a[8] * a[8]) || off === 0) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      const apq = a[3 * p + q];
      if (apq === 0) continue;
      // The rotation in the (p, q) plane that zeroes a_pq
      const theta = (a[3 * q + q] - a[3 * p + p]) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[3 * k + p], akq = a[3 * k + q];
        a[3 * k + p] = c * akp - s * akq;
        a[3 * k + q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[3 * p + k], aqk = a[3 * q + k];
        a[3 * p + k] = c * apk - s * aqk;
        a[3 * q + k] = s * apk + c * aqk;
      }
    }
  }
  return Math.min(a[0], a[4], a[8]);
}

/**
 * A box of n_x × n_y × n_z cells (each `cell` metres), 5 tets a cell, the split alternating with the
 * cell's parity so that neighbouring cells' faces share their diagonal (a conforming mesh). Particles
 * are numbered x fastest, then y, then z; each tet is positively oriented. `positions` is relative to
 * the box's minimum corner.
 */
export function latticeTets(nx: number, ny: number, nz: number, cell: number): { positions: Float64Array; tets: Uint32Array } {
  for (const n of [nx, ny, nz]) if (!(Number.isInteger(n) && n >= 1)) throw new RangeError(`latticeTets: cell counts are integers of at least 1, not ${n}`);
  if (!(cell > 0 && Number.isFinite(cell))) throw new RangeError(`latticeTets: cell is finite and above 0, not ${cell}`);
  const id = (i: number, j: number, k: number) => i + (nx + 1) * (j + (ny + 1) * k);
  const positions = new Float64Array(3 * (nx + 1) * (ny + 1) * (nz + 1));
  for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) positions.set([i * cell, j * cell, k * cell], 3 * id(i, j, k));
  // Corners v0..v7 of a cell: bit 0 x, bit 1 y, bit 2 z. Split A keeps the tet on v1, v2, v4, v7 in the
  // middle and cuts off v0, v3, v5, v6; split B (the mirror) keeps v0, v3, v5, v6 and cuts off the rest
  const A = [[1, 2, 4, 7], [0, 1, 2, 4], [3, 1, 2, 7], [5, 1, 4, 7], [6, 2, 4, 7]];
  const B = [[0, 3, 5, 6], [1, 0, 3, 5], [2, 0, 3, 6], [4, 0, 5, 6], [7, 3, 5, 6]];
  const tets: number[] = [];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = [0, 1, 2, 3, 4, 5, 6, 7].map((b) => id(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)));
    for (const t of (i + j + k) % 2 === 0 ? A : B) {
      const q = t.map((c) => v[c]);
      const p = q.map((n) => positions.subarray(3 * n, 3 * n + 3));
      const e = [1, 2, 3].map((l) => [p[l][0] - p[0][0], p[l][1] - p[0][1], p[l][2] - p[0][2]]);
      const det = dot(e[0], cross(vec3(), e[1], e[2]));
      tets.push(...(det > 0 ? q : [q[0], q[2], q[1], q[3]]));
    }
  }
  return { positions, tets: Uint32Array.from(tets) };
}

/**
 * A particle kept on the positive side of a fixed plane n·x ≥ offset + its radius (n unit): one hard
 * contact normal row, clamped to push only, with the contact manifold's λ, penalty ramp and warm start
 * (./manifold.ts's normal row; no friction). For tests of particle bodies: the reference has no
 * particle collision of its own. Not in the demo.
 */
export class ParticlePlane extends Force {
  readonly normal: V3;
  readonly offset: number;
  /**
   * C at x⁻, for stabilisation. Without the manifold's COLLISION_MARGIN (which is there against a
   * contact flickering in and out of collision detection; this row is always active), so the particle
   * rests on the plane rather than 1 cm into it.
   */
  C0 = 0;
  penalty = 0;
  lambda = 0;

  constructor(solver: Solver, particle: Rigid, normal: ArrayLike<number>, offset: number) {
    if (!particle.particle) throw new Error('ParticlePlane: its body is a particle');
    super(solver, null, particle);
    const l = Math.hypot(normal[0], normal[1], normal[2]);
    if (!(l > 0)) throw new RangeError('ParticlePlane: the normal is not zero');
    this.normal = vec3(normal[0] / l, normal[1] / l, normal[2] / l);
    this.offset = offset;
  }

  private gap(): number {
    return dot(this.normal, this.bodyB.positionLin) - this.offset - this.bodyB.radius;
  }

  initialize(): boolean {
    const { solver } = this;
    this.C0 = this.gap();
    if (solver.vbd) {
      this.lambda = 0;
      this.penalty = solver.vbdStiffness;
      return true;
    }
    this.lambda = this.lambda * solver.alpha * solver.gamma;
    this.penalty = clamp(this.penalty * solver.gamma, PENALTY_MIN, PENALTY_MAX);
    return true;
  }

  /**
   * The row's C and its force, clamped to push only. C is linear in x, so C(x⁻) + n·(x − x⁻) is exact; only
   * a penetration is stabilised (Sec. 4's C0(1 − α)). A positive gap is kept whole: scaled by 1 − α, as the
   * manifold's rows are (made only within COLLISION_MARGIN), a particle above the plane could close only 1%
   * of its gap a step, and the first version of this row left a dropped cube resting 1.3 mm above it.
   */
  private evaluate(alpha: number): { c: number; f: number } {
    const b = this.bodyB;
    let move = 0;
    for (let i = 0; i < 3; i++) move += this.normal[i] * (b.positionLin[i] - b.initialLin[i]);
    const c = (this.C0 > 0 ? this.C0 : this.C0 * (1 - alpha)) + move;
    // The row pushes along −∇C's sign convention of the manifold: f ≤ 0 holds the particle out
    return { c, f: min(this.penalty * c + this.lambda, 0) };
  }

  updatePrimal(_body: Rigid, alpha: number, sys: BodySystem): void {
    const { f } = this.evaluate(alpha);
    const n = this.normal;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) sys.lhsLin[r * 3 + c] += this.penalty * n[r] * n[c];
    for (let r = 0; r < 3; r++) sys.rhsLin[r] += n[r] * f;
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    const { c, f } = this.evaluate(alpha);
    if (solver.vbd) return;
    this.lambda = f;
    if (f < 0) this.penalty = min(this.penalty + solver.betaLin * Math.abs(c), PENALTY_MAX);
  }
}
