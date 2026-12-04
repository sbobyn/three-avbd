// Aerodynamic triangles (STE-3653, D3-5, docs/CLOTH_DESIGN.md §5.5), not in the demo: opt-in, made
// only by a scene that asks for it, so the oracle's forces and every default result are untouched.
// The GPU variant (../gpu/wgsl-aero.ts, record T_AERO in ../gpu/layout.ts) is validated against this
// one.

import { Force, type BodySystem, type Rigid } from './body.ts';
import { cross, dot, length, sub3, vec3 } from './math.ts';
import type { Solver } from './solver.ts';

/** The air an Aero element feels: shared by the elements of a scene, changed in place. */
export interface AeroWind {
  /** Wind velocity (m/s). */
  velocity: [number, number, number];
  /** ½ρC_d of the air (kg/m³): 0.72 is air on a flat plate (the GPU's `windPressure`). */
  pressure: number;
  /** Gust strength, a fraction of the wind's speed (the GPU's `windGust`); 0: steady. */
  gust: number;
  /** Up (unit): gusts lift along it and their phases follow height along it. */
  up: [number, number, number];
  /** Seconds, for the gusts' phases (the GPU uses its step count × dt). */
  time: number;
}

/** Skin friction along the surface, a fraction of the pressure coefficient (the sail's). */
export const AERO_SKIN = 0.06;

const e1 = vec3();
const e2 = vec3();
const nn = vec3();

/**
 * The wind at `x`: `wind.velocity` with gusts of `wind.gust` of its speed, travelling downwind (a
 * few sines along it, across it and along up), as the sail's windAccel (../gpu/wgsl-solve.ts) with
 * its frame taken from `up` instead of z. Writes `out`.
 */
export function aeroWindAt(out: Float64Array | number[], x: ArrayLike<number>, wind: AeroWind): void {
  const w = wind.velocity;
  const speed = Math.hypot(w[0], w[1], w[2]);
  out[0] = w[0];
  out[1] = w[1];
  out[2] = w[2];
  const g = wind.gust;
  if (!(g !== 0 && speed > 1e-6)) return;
  const up = wind.up;
  const d = [w[0] / speed, w[1] / speed, w[2] / speed];
  // Across: up × d, or any perpendicular when the wind blows along up
  let side = [up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0]];
  let sl = Math.hypot(side[0], side[1], side[2]);
  if (sl < 1e-6) {
    side = Math.abs(d[0]) < 0.9 ? [0, -d[2], d[1]] : [-d[2], 0, d[0]];
    sl = Math.hypot(side[0], side[1], side[2]);
  }
  side = side.map((v) => v / sl);
  const t = wind.time;
  const a = x[0] * d[0] + x[1] * d[1] + x[2] * d[2];
  const c = x[0] * side[0] + x[1] * side[1] + x[2] * side[2];
  const h = x[0] * up[0] + x[1] * up[1] + x[2] * up[2];
  const along = 0.5 * Math.sin(1.1 * t - 0.35 * a + 0.2 * c) + 0.3 * Math.sin(2.9 * t - 0.8 * a + 0.6 * h) + 0.2 * Math.sin(6.1 * t - 1.7 * a + 1.3 * h + 0.9 * c);
  const across = 0.6 * Math.sin(1.7 * t - 0.6 * a + 0.4 * h) + 0.4 * Math.sin(4.3 * t - 1.3 * a - 0.7 * h);
  const lift = Math.sin(2.3 * t - 0.9 * a + 1.1 * c);
  for (let k = 0; k < 3; k++) out[k] = w[k] * (1 + g * along) + (side[k] * 0.25 * across + up[k] * 0.1 * lift) * (g * speed);
}

/** What one triangle feels: its force and the Jacobian of the force with respect to the relative wind. */
export interface AeroEval {
  /** Total force on the triangle (N): a third goes to each vertex. */
  F: Float64Array;
  /** ∂F/∂u (3 × 3, row-major, N·s/m), u the wind relative to the triangle; positive semidefinite. */
  dFdu: Float64Array;
  /** Area (m²) and unit normal ((x1 − x0) × (x2 − x0) normalised). */
  area: number;
  normal: Float64Array;
}

/**
 * The aerodynamic force on triangle (p0, p1, p2) in relative wind `u` (the wind less the triangle's
 * velocity): pressure drag k (n·u)|n·u| along the normal plus skin friction 0.06 k |u_t| u_t along
 * the surface, k = `pressure` × `drag` × area (½ρC_d A). Null for a degenerate triangle.
 */
export function aeroForce(p0: ArrayLike<number>, p1: ArrayLike<number>, p2: ArrayLike<number>, u: ArrayLike<number>, pressure: number, drag: number): AeroEval | null {
  sub3(e1, p1, p0);
  sub3(e2, p2, p0);
  cross(nn, e1, e2);
  const len = length(nn);
  if (!(len > 1e-12)) return null;
  const n = Float64Array.of(nn[0] / len, nn[1] / len, nn[2] / len);
  const area = 0.5 * len;
  const k = pressure * drag * area;
  const un = dot(u, n);
  const ut = [u[0] - n[0] * un, u[1] - n[1] * un, u[2] - n[2] * un];
  const lt = Math.hypot(ut[0], ut[1], ut[2]);
  const F = new Float64Array(3);
  const dFdu = new Float64Array(9);
  const s = AERO_SKIN * k;
  for (let r = 0; r < 3; r++) {
    F[r] = n[r] * (k * un * Math.abs(un)) + ut[r] * (s * lt);
    for (let c = 0; c < 3; c++) {
      // Normal: 2k|n·u| n nᵀ; skin: 0.06k (|u_t| P + u_t u_tᵀ / |u_t|), P = I − n nᵀ
      const P = (r === c ? 1 : 0) - n[r] * n[c];
      dFdu[3 * r + c] = 2 * k * Math.abs(un) * n[r] * n[c] + s * (lt * P + (lt > 1e-12 ? (ut[r] * ut[c]) / lt : 0));
    }
  }
  return { F, dFdu, area, normal: n };
}

/**
 * The aerodynamic element of one triangle (x0, x1, x2) of a cloth: aeroForce at the triangle's
 * centroid, u the wind there (aeroWindAt) less the triangle's mean velocity over the step,
 * v = Σ (x_i − x_i⁻) / (3 dt), a third of the force on each vertex. The force depends on the
 * positions through that velocity, so each vertex stamps the implicit damping block
 * H = ∂F/∂u / (9 dt) (−∂F_i/∂x_i through v; the normal's and area's dependence on the positions is
 * left out): strong wind on light cloth stays stable (docs/CLOTH_DESIGN.md §5.5). No λ, no penalty:
 * an external force. `drag` scales the wind's pressure coefficient; 0 disables it.
 */
export class Aero extends Force {
  /** The third particle (bodyA and bodyB are the first two). */
  readonly bodyC: Rigid;
  drag: number;
  readonly wind: AeroWind;

  constructor(solver: Solver, x0: Rigid, x1: Rigid, x2: Rigid, wind: AeroWind, drag = 1) {
    const bodies = [x0, x1, x2];
    if (!bodies.every((b) => b.particle)) throw new Error('Aero: its three bodies are particles');
    if (new Set(bodies).size !== 3) throw new Error('Aero: three different particles');
    if (!(drag >= 0 && Number.isFinite(drag))) throw new RangeError(`Aero: drag is finite and at least 0, not ${drag}`);
    super(solver, x0, x1);
    this.bodyC = x2;
    x2.forces.push(this);
    this.wind = wind;
    this.drag = drag;
  }

  /** The three particles. */
  get bodies(): [Rigid, Rigid, Rigid] {
    return [this.bodyA!, this.bodyB, this.bodyC];
  }

  override unlinkFromBodies(): void {
    super.unlinkFromBodies();
    const i = this.bodyC.forces.indexOf(this);
    if (i >= 0) this.bodyC.forces.splice(i, 1);
  }

  /** The element at the current positions: its force and ∂F/∂u (null when off or degenerate). */
  evaluate(): AeroEval | null {
    if (this.drag <= 0) return null;
    const [a, b, c] = this.bodies;
    const { dt } = this.solver;
    const centroid = [0, 1, 2].map((k) => (a.positionLin[k] + b.positionLin[k] + c.positionLin[k]) / 3);
    const u = [0, 0, 0];
    aeroWindAt(u, centroid, this.wind);
    for (const body of this.bodies) for (let k = 0; k < 3; k++) u[k] -= (body.positionLin[k] - body.initialLin[k]) / (3 * dt);
    return aeroForce(a.positionLin, b.positionLin, c.positionLin, u, this.wind.pressure, this.drag);
  }

  initialize(): boolean {
    return true;
  }

  updatePrimal(_body: Rigid, _alpha: number, sys: BodySystem): void {
    const e = this.evaluate();
    if (!e) return;
    const h = 1 / (9 * this.solver.dt);
    for (let k = 0; k < 9; k++) sys.lhsLin[k] += e.dFdu[k] * h;
    sys.rhsLin[0] -= e.F[0] / 3;
    sys.rhsLin[1] -= e.F[1] / 3;
    sys.rhsLin[2] -= e.F[2] / 3;
  }

  updateDual(): void {}
}
