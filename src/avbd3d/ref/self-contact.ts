// Vertex–triangle (STE-3691 S1) and edge–edge (S2) self-contact on particles (docs/SELF_CONTACT_DESIGN.md §3.3), not in the demo:
// opt-in through Solver.selfContact, so the oracle's forces and every default result are untouched. The GPU
// variant (../gpu/wgsl-mesh-contact.ts) is validated against this one.
//
// Each step, at its start (after the rigid broadphase, before the forces initialise), every mesh vertex is tested
// against every mesh triangle it is not a corner of (brute force: this reference is for test-sized scenes). A pair
// is a contact when its gap (distance less the pair's thickness τ) is at most the pad, the most the pair can close
// in the step at last step's velocities; a pair found only through the pad (its gap above 0) is kept only while it
// is closing. A contact is three hard rows, as a Manifold's (normal and two friction rows, λ ≥ 0, the cone, the
// penalty ramp and warm start), on four particles weighted (1, −b₀, −b₁, −b₂), b the barycentric coordinates of
// the closest point on the triangle. Its normal and weights are fixed for the step:
// - the closest point in the face's interior: the triangle's normal on the pair's side σ;
// - clamped to an edge or corner: from the closest point to the vertex (skipped when they meet).
// σ is found when the pair first appears (which side of the triangle's plane the vertex is on) and kept while the
// pair stays a contact, so a vertex that went through is pushed back. C⁻ = gap + margin (margin = fraction × τ);
// an open contact (gap > 0) stores it over 1 − α, so its row pushes only if the step would close the gap. No anchors
// are kept: the friction rows measure the step's own slip.
//
// Edge–edge (S2, `edges`, on by default): every pair of mesh edges (each triangle's, once) that share no particle,
// with both closest points inside their segments (a closest point at an endpoint is a vertex against an edge, which
// the VT row of that edge's triangle holds: D3), is a contact under the same rules, on (a₀, b₀, a₁, b₁) weighted
// (1 − s, −(1 − t), s, −t), s and t the closest points' parameters. Its normal is σ (eₐ × e_b)/|eₐ × e_b|, σ found
// when the pair first appears (the side of p_b that pₐ is on) and kept while it stays a contact.

import { Force, PENALTY_MAX, PENALTY_MIN, type BodySystem, type Rigid } from './body.ts';
import { combineFriction } from './friction-combine.ts';
import { clamp, cross, dot, length, min, mat3, orthonormal, vec3, type M3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

/** Below this distance (m) the closest point and the vertex meet: no normal from them. */
export const MESH_CONTACT_DEGENERATE = 1e-7;
/** A vertex within this distance (m) of the triangle's plane takes its side from where both were a step ago. */
export const MESH_CONTACT_SIDE_EPS = 1e-7;
/** The margin's default share of the thickness. */
export const MESH_CONTACT_MARGIN_FRACTION = 0.1;

const ab = vec3();
const ac = vec3();
const ap = vec3();
const bp = vec3();
const cp = vec3();

/**
 * The closest point on triangle (a, b, c) to p (Ericson, "Real-Time Collision Detection" §5.1.5): its barycentric
 * weights of a, b and c into `out`, from differences to a. Returns true when it lies in the face's interior region
 * (not clamped to an edge or corner).
 */
export function closestOnTriangle(out: Float64Array, p: ArrayLike<number>, a: ArrayLike<number>, b: ArrayLike<number>, c: ArrayLike<number>): boolean {
  for (let k = 0; k < 3; k++) {
    ab[k] = b[k] - a[k];
    ac[k] = c[k] - a[k];
    ap[k] = p[k] - a[k];
  }
  const d1 = dot(ab, ap);
  const d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return weights(out, 1, 0, 0);
  for (let k = 0; k < 3; k++) bp[k] = ap[k] - ab[k];
  const d3 = dot(ab, bp);
  const d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return weights(out, 0, 1, 0);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return weights(out, 1 - v, v, 0);
  }
  for (let k = 0; k < 3; k++) cp[k] = ap[k] - ac[k];
  const d5 = dot(ab, cp);
  const d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return weights(out, 0, 0, 1);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return weights(out, 1 - w, 0, w);
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return weights(out, 0, 1 - w, w);
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  out[0] = 1 - v - w;
  out[1] = v;
  out[2] = w;
  return true;
}

function weights(out: Float64Array, u: number, v: number, w: number): false {
  out[0] = u;
  out[1] = v;
  out[2] = w;
  return false;
}

/**
 * The closest points of segments (p1, q1) and (p2, q2) (Ericson, "Real-Time Collision Detection" §5.1.9): their
 * parameters s on the first and t on the second, into `out`. Parallel segments take s = 0, as Ericson's does.
 */
export function closestOnSegments(out: Float64Array, p1: ArrayLike<number>, q1: ArrayLike<number>, p2: ArrayLike<number>, q2: ArrayLike<number>): void {
  for (let k = 0; k < 3; k++) {
    ab[k] = q1[k] - p1[k];
    ac[k] = q2[k] - p2[k];
    ap[k] = p1[k] - p2[k];
  }
  const a = dot(ab, ab);
  const e = dot(ac, ac);
  const f = dot(ac, ap);
  let sv = 0;
  let tv = 0;
  if (a <= SEGMENT_EPS && e <= SEGMENT_EPS) {
    sv = 0;
    tv = 0;
  } else if (a <= SEGMENT_EPS) {
    sv = 0;
    tv = clamp(f / e, 0, 1);
  } else {
    const c = dot(ab, ap);
    if (e <= SEGMENT_EPS) {
      tv = 0;
      sv = clamp(-c / a, 0, 1);
    } else {
      const b = dot(ab, ac);
      const denom = a * e - b * b;
      sv = denom !== 0 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      tv = (b * sv + f) / e;
      if (tv < 0) {
        tv = 0;
        sv = clamp(-c / a, 0, 1);
      } else if (tv > 1) {
        tv = 1;
        sv = clamp((b - c) / a, 0, 1);
      }
    }
  }
  out[0] = sv;
  out[1] = tv;
}

/** Segments' squared lengths at or under this (m²) are points (closestOnSegments). */
export const SEGMENT_EPS = 1e-12;

/** One mesh of the opt-in self-contact: its particles' triangles and its thickness. */
export interface SelfContactMesh {
  /** Corners, three a triangle: particles of the solver. */
  triangles: Rigid[];
  /** Thickness τ (m): two meshes meet at the mean of theirs. */
  thickness: number;
}

/**
 * The opt-in self-contact of a reference solver (Solver.selfContact): every vertex of every mesh against every
 * triangle of every mesh it is not a corner of, and (`edges`) every edge against every edge it shares no particle with. `marginFraction` sets the margin as a share of the
 * pair's thickness; `massFloor` floors a normal row's warm-started penalty at the lightest dynamic corner's m/dt²
 * (the GPU's massPenalty); off by default, as GPU parity tests run with massPenalty off.
 */
export class SelfContact {
  readonly meshes: SelfContactMesh[];
  marginFraction = MESH_CONTACT_MARGIN_FRACTION;
  massFloor = false;
  /** Edge–edge contacts (S2); false keeps vertex–triangle contacts only (S1). */
  edges = true;
  /** Contacts by pair (vertex, mesh, triangle; or the two edges' numbers), carried from step to step while they stay contacts. */
  private live = new Map<string, MeshPairContact>();
  /** Every mesh's edges (each triangle's, once, the earlier body first), with their mesh, sorted as the GPU's: the edges' numbers are their order here. */
  private readonly edgeList: { a: Rigid; b: Rigid; mesh: number }[] = [];
  /** Each mesh particle's number, for the pairs' keys. */
  private readonly ids = new Map<Rigid, number>();

  constructor(meshes: SelfContactMesh[]) {
    for (const [k, m] of meshes.entries()) {
      if (m.triangles.length % 3 !== 0 || !m.triangles.every((b) => b.particle)) throw new Error(`SelfContact: mesh ${k}: triangles are particle triples`);
      if (!(m.thickness > 0 && Number.isFinite(m.thickness))) throw new RangeError(`SelfContact: mesh ${k}: thickness is finite and above 0, not ${m.thickness}`);
    }
    this.meshes = meshes;
    for (const m of meshes) for (const b of m.triangles) if (!this.ids.has(b)) this.ids.set(b, this.ids.size);
    // Edges ordered as the GPU orders them (by body slot, which follows the solver's body order): lower particle first
    const rank = (b: Rigid) => b.solver.bodies.indexOf(b);
    const seen = new Set<string>();
    meshes.forEach((m, mesh) => {
      for (let t = 0; t < m.triangles.length; t += 3) {
        for (const [i, j] of [[0, 1], [1, 2], [2, 0]]) {
          let a = m.triangles[t + i], b = m.triangles[t + j];
          if (rank(a) > rank(b)) [a, b] = [b, a];
          const key = `${rank(a)}:${rank(b)}`;
          if (!seen.has(key)) (seen.add(key), this.edgeList.push({ a, b, mesh }));
        }
      }
    });
    this.edgeList.sort((x, y) => rank(x.a) - rank(y.a) || rank(x.b) - rank(y.b));
  }

  /** Every contact now live (tests): vertex–triangle and edge–edge. */
  get contacts(): MeshPairContact[] {
    return [...this.live.values()];
  }

  /** Find this step's contacts (Solver.step, after the broadphase). */
  detect(solver: Solver): void {
    const next = new Map<string, MeshPairContact>();
    const vertices: { v: Rigid; mesh: number }[] = [];
    const seen = new Set<Rigid>();
    this.meshes.forEach((m, mesh) => {
      for (const b of m.triangles) if (!seen.has(b)) (seen.add(b), vertices.push({ v: b, mesh }));
    });
    const bw = new Float64Array(3);
    const n = vec3();
    const e1 = vec3();
    const e2 = vec3();
    const d = vec3();
    const dt = solver.dt;
    for (const [mesh, m] of this.meshes.entries()) {
      const tris = m.triangles;
      for (let t = 0; t < tris.length / 3; t++) {
        const t0 = tris[3 * t], t1 = tris[3 * t + 1], t2 = tris[3 * t + 2];
        for (let k = 0; k < 3; k++) {
          e1[k] = t1.positionLin[k] - t0.positionLin[k];
          e2[k] = t2.positionLin[k] - t0.positionLin[k];
        }
        const nt = cross(vec3(), e1, e2);
        const area2 = length(nt);
        if (!(area2 > 0)) continue;
        for (let k = 0; k < 3; k++) nt[k] /= area2;
        for (const { v, mesh: vm } of vertices) {
          if (v === t0 || v === t1 || v === t2) continue;
          const tau = 0.5 * (m.thickness + this.meshes[vm].thickness);
          const face = closestOnTriangle(bw, v.positionLin, t0.positionLin, t1.positionLin, t2.positionLin);
          for (let k = 0; k < 3; k++) d[k] = v.positionLin[k] - (bw[0] * t0.positionLin[k] + bw[1] * t1.positionLin[k] + bw[2] * t2.positionLin[k]);
          const dist = length(d);
          // The pad: the most the pair closes in the step at last step's velocities
          let pad = 0;
          for (const c of [t0, t1, t2]) {
            const r = Math.hypot(v.velocityLin[0] - c.velocityLin[0], v.velocityLin[1] - c.velocityLin[1], v.velocityLin[2] - c.velocityLin[2]) * dt;
            if (r > pad) pad = r;
          }
          if (!(dist - tau <= pad)) continue;
          const key = `${this.ids.get(v)}:${mesh}:${t}`;
          const prev = this.live.get(key) as VertexTriangleContact | undefined;
          // The side: kept from last step, else which side of the plane the vertex is on (a step ago if on it)
          let side = prev?.side ?? 0;
          if (!side) {
            let s = dot(nt, d);
            if (Math.abs(s) < MESH_CONTACT_SIDE_EPS) {
              for (let k = 0; k < 3; k++) {
                const back = (b: Rigid) => b.positionLin[k] - b.velocityLin[k] * dt;
                d[k] = back(v) - (bw[0] * back(t0) + bw[1] * back(t1) + bw[2] * back(t2));
              }
              s = dot(nt, d);
              for (let k = 0; k < 3; k++) d[k] = v.positionLin[k] - (bw[0] * t0.positionLin[k] + bw[1] * t1.positionLin[k] + bw[2] * t2.positionLin[k]);
            }
            side = s >= 0 ? 1 : -1;
          }
          if (face) for (let k = 0; k < 3; k++) n[k] = side * nt[k];
          else if (dist > MESH_CONTACT_DEGENERATE) for (let k = 0; k < 3; k++) n[k] = d[k] / dist;
          else continue;
          const gap = dot(n, d) - tau;
          // Found only through the pad: kept while closing
          if (gap > 0) {
            let closing = 0;
            for (let k = 0; k < 3; k++) closing += n[k] * (v.velocityLin[k] - (bw[0] * t0.velocityLin[k] + bw[1] * t1.velocityLin[k] + bw[2] * t2.velocityLin[k]));
            if (!(closing < 0)) continue;
          }
          const contact = prev ?? new VertexTriangleContact(solver, v, t0, t1, t2);
          contact.found(this, n, bw, side, gap, tau, !!prev);
          next.set(key, contact);
        }
      }
    }
    if (this.edges) this.detectEdges(solver, next);
    for (const [key, c] of this.live) if (!next.has(key)) c.destroy();
    this.live = next;
  }

  /** This step's edge–edge contacts into `next` (detect). */
  private detectEdges(solver: Solver, next: Map<string, MeshPairContact>): void {
    const st = new Float64Array(2);
    const pa = vec3();
    const pb = vec3();
    const d = vec3();
    const ea = vec3();
    const eb = vec3();
    const n = vec3();
    const dt = solver.dt;
    const E = this.edgeList;
    for (let e = 0; e < E.length; e++) {
      const { a: a0, b: a1, mesh: ma } = E[e];
      for (let f = e + 1; f < E.length; f++) {
        const { a: b0, b: b1, mesh: mb } = E[f];
        if (a0 === b0 || a0 === b1 || a1 === b0 || a1 === b1) continue;
        closestOnSegments(st, a0.positionLin, a1.positionLin, b0.positionLin, b1.positionLin);
        const [sv, tv] = st;
        // A closest point at an endpoint is a vertex against an edge: a VT row holds it (D3)
        if (!(sv > 0 && sv < 1 && tv > 0 && tv < 1)) continue;
        for (let k = 0; k < 3; k++) {
          pa[k] = a0.positionLin[k] + sv * (a1.positionLin[k] - a0.positionLin[k]);
          pb[k] = b0.positionLin[k] + tv * (b1.positionLin[k] - b0.positionLin[k]);
          d[k] = pa[k] - pb[k];
          ea[k] = a1.positionLin[k] - a0.positionLin[k];
          eb[k] = b1.positionLin[k] - b0.positionLin[k];
        }
        const tau = 0.5 * (this.meshes[ma].thickness + this.meshes[mb].thickness);
        const dist = length(d);
        let pad = 0;
        for (const x of [a0, a1]) {
          for (const y of [b0, b1]) {
            const r = Math.hypot(x.velocityLin[0] - y.velocityLin[0], x.velocityLin[1] - y.velocityLin[1], x.velocityLin[2] - y.velocityLin[2]) * dt;
            if (r > pad) pad = r;
          }
        }
        if (!(dist - tau <= pad)) continue;
        const c = cross(vec3(), ea, eb);
        const lc = length(c);
        if (!(lc > MESH_CONTACT_DEGENERATE * MESH_CONTACT_DEGENERATE)) continue;
        for (let k = 0; k < 3; k++) c[k] /= lc;
        const key = `E:${e}:${f}`;
        const prev = this.live.get(key) as EdgeEdgeContact | undefined;
        // The side: kept from last step, else which side of the second edge the first's closest point is on (a step ago if on it)
        let side = prev?.side ?? 0;
        if (!side) {
          let sd = dot(c, d);
          if (Math.abs(sd) < MESH_CONTACT_SIDE_EPS) {
            sd = 0;
            for (let k = 0; k < 3; k++) {
              const back = (b: Rigid) => b.positionLin[k] - b.velocityLin[k] * dt;
              sd += c[k] * ((1 - sv) * back(a0) + sv * back(a1) - ((1 - tv) * back(b0) + tv * back(b1)));
            }
          }
          side = sd >= 0 ? 1 : -1;
        }
        for (let k = 0; k < 3; k++) n[k] = side * c[k];
        const gap = dot(n, d) - tau;
        // Found only through the pad: kept while closing
        if (gap > 0) {
          let closing = 0;
          for (let k = 0; k < 3; k++) closing += n[k] * ((1 - sv) * a0.velocityLin[k] + sv * a1.velocityLin[k] - ((1 - tv) * b0.velocityLin[k] + tv * b1.velocityLin[k]));
          if (!(closing < 0)) continue;
        }
        const contact = prev ?? new EdgeEdgeContact(solver, a0, b0, a1, b1);
        contact.foundEdges(this, n, sv, tv, side, gap, tau, !!prev);
        next.set(key, contact);
      }
    }
  }

  /** The edges' numbers' order (the GPU's edge index): the index of edge (a, b) or (b, a), or -1. */
  edgeIndex(a: Rigid, b: Rigid): number {
    return this.edgeList.findIndex((e) => (e.a === a && e.b === b) || (e.a === b && e.b === a));
  }
}

/**
 * A self-contact's three rows on four particles (SelfContact): A = bodyA, B = bodyB, C and D, each weighted in the
 * rows (`weight`), with the rows' basis, the side, C⁻, the penalties and λ of a Manifold contact's three rows.
 */
export abstract class MeshPairContact extends Force {
  readonly bodyC: Rigid;
  readonly bodyD: Rigid;
  /** Rows: normal (from B's side to A's), then the two tangents. */
  readonly basis: M3 = mat3();
  side = 1;
  friction = 0;
  readonly C0 = vec3();
  readonly penalty = vec3();
  readonly lambda = vec3();
  /** Whether detect found it this step (initialize drops it otherwise). */
  private fresh = false;

  constructor(solver: Solver, a: Rigid, b: Rigid, c: Rigid, d: Rigid) {
    super(solver, a, b);
    this.bodyC = c;
    this.bodyD = d;
    c.forces.push(this);
    d.forces.push(this);
  }

  /** The four particles: A, B, C, D. */
  get bodies(): [Rigid, Rigid, Rigid, Rigid] {
    return [this.bodyA!, this.bodyB, this.bodyC, this.bodyD];
  }

  /** Weight of particle `body` in the rows. */
  abstract weight(body: Rigid): number;
  /** Component k of the rows' weighted displacement since the step's start, Σ wᵢ (xᵢ − xᵢ⁻). */
  protected abstract displacement(k: number): number;

  override unlinkFromBodies(): void {
    super.unlinkFromBodies();
    for (const body of [this.bodyC, this.bodyD]) {
      const i = body.forces.indexOf(this);
      if (i >= 0) body.forces.splice(i, 1);
    }
  }

  /** This step's normal, side, C⁻ and friction (SelfContact.detect), with the warm start (Eq. 19) when it was a contact last step. */
  protected rows(owner: SelfContact, n: V3, side: number, gap: number, tau: number, kept: boolean): void {
    const { solver } = this;
    orthonormal(this.basis, n);
    this.side = side;
    this.friction = combineFriction(solver.frictionCombine, this.bodyA!.friction, this.bodyB.friction);
    const margin = owner.marginFraction * tau;
    this.C0[0] = gap > 0 ? (gap + margin) / (1 - (solver.vbd ? 0 : solver.alpha)) : gap + margin;
    this.C0[1] = 0;
    this.C0[2] = 0;
    if (solver.vbd) {
      this.lambda.fill(0);
      this.penalty.fill(solver.vbdStiffness);
    } else if (kept) {
      for (let i = 0; i < 3; i++) {
        this.lambda[i] = this.lambda[i] * solver.alpha * solver.gamma;
        this.penalty[i] = clamp(this.penalty[i] * solver.gamma, PENALTY_MIN, PENALTY_MAX);
      }
    } else {
      this.lambda.fill(0);
      this.penalty.fill(PENALTY_MIN);
    }
    if (owner.massFloor && !solver.vbd) {
      let light = Infinity;
      for (const body of this.bodies) if (body.mass > 0 && body.mass < light) light = body.mass;
      if (light < Infinity) this.penalty[0] = Math.max(this.penalty[0], clamp(light / (solver.dt * solver.dt), PENALTY_MIN, PENALTY_MAX));
    }
    this.fresh = true;
  }

  initialize(): boolean {
    const kept = this.fresh;
    this.fresh = false;
    return kept;
  }

  /** C (the three rows) and the cone-clamped force F, at the current positions. */
  private evaluate(alpha: number, C: V3, F: V3): { frictionScale: number; bounds: number } {
    const B = this.basis;
    for (let r = 0; r < 3; r++) {
      let c = this.C0[r] * (1 - alpha);
      for (let k = 0; k < 3; k++) c += B[3 * r + k] * this.displacement(k);
      C[r] = c;
      F[r] = this.penalty[r] * c + this.lambda[r];
    }
    F[0] = min(F[0], 0);
    const bounds = Math.abs(F[0]) * this.friction;
    const frictionScale = Math.sqrt(F[1] * F[1] + F[2] * F[2]);
    if (frictionScale > bounds && frictionScale > 0) {
      F[1] *= bounds / frictionScale;
      F[2] *= bounds / frictionScale;
    }
    return { frictionScale, bounds };
  }

  updatePrimal(body: Rigid, alpha: number, sys: BodySystem): void {
    const C = vec3();
    const F = vec3();
    this.evaluate(alpha, C, F);
    const w = this.weight(body);
    const B = this.basis;
    // J = w·B: Jᵀ K J = w² Bᵀ K B into the linear block, Jᵀ F = w Bᵀ F into the right-hand side
    for (let r = 0; r < 3; r++) {
      const k = this.penalty[r] * w * w;
      for (let i = 0; i < 3; i++) {
        sys.rhsLin[i] += w * B[3 * r + i] * F[r];
        for (let j = 0; j < 3; j++) sys.lhsLin[3 * i + j] += k * B[3 * r + i] * B[3 * r + j];
      }
    }
  }

  updateDual(alpha: number): void {
    const { solver } = this;
    if (solver.vbd) return;
    const C = vec3();
    const F = vec3();
    const { frictionScale, bounds } = this.evaluate(alpha, C, F);
    this.lambda.set(F);
    if (F[0] < 0) this.penalty[0] = min(this.penalty[0] + solver.betaLin * Math.abs(C[0]), PENALTY_MAX);
    if (frictionScale <= bounds) {
      this.penalty[1] = min(this.penalty[1] + solver.betaLin * Math.abs(C[1]), PENALTY_MAX);
      this.penalty[2] = min(this.penalty[2] + solver.betaLin * Math.abs(C[2]), PENALTY_MAX);
    }
  }
}

/** One vertex–triangle contact (SelfContact): particles v (bodyA), t₀ (bodyB), t₁ and t₂ (C, D), weighted (1, −b₀, −b₁, −b₂). */
export class VertexTriangleContact extends MeshPairContact {
  /** Barycentric weights of t₀, t₁, t₂. */
  readonly b = vec3();

  /** Weight of particle `body` in the rows: 1 for the vertex, −bᵢ for corner i. */
  weight(body: Rigid): number {
    if (body === this.bodyA) return 1;
    if (body === this.bodyB) return -this.b[0];
    if (body === this.bodyC) return -this.b[1];
    return -this.b[2];
  }

  protected displacement(k: number): number {
    const [v, t0, t1, t2] = this.bodies;
    return v.positionLin[k] - v.initialLin[k] - (this.b[0] * (t0.positionLin[k] - t0.initialLin[k]) + this.b[1] * (t1.positionLin[k] - t1.initialLin[k]) + this.b[2] * (t2.positionLin[k] - t2.initialLin[k]));
  }

  /** This step's geometry (SelfContact.detect), with the warm start (Eq. 19) when it was a contact last step. */
  found(owner: SelfContact, n: V3, b: Float64Array, side: number, gap: number, tau: number, kept: boolean): void {
    this.b.set(b);
    this.rows(owner, n, side, gap, tau, kept);
  }
}

/** One edge–edge contact (SelfContact): edges (a₀, a₁) and (b₀, b₁) as bodies A = a₀, B = b₀, C = a₁, D = b₁, weighted (1 − s, −(1 − t), s, −t). */
export class EdgeEdgeContact extends MeshPairContact {
  /** The closest points' parameters on the first edge (s) and the second (t). */
  s = 0;
  t = 0;

  weight(body: Rigid): number {
    if (body === this.bodyA) return 1 - this.s;
    if (body === this.bodyC) return this.s;
    if (body === this.bodyB) return -(1 - this.t);
    return -this.t;
  }

  protected displacement(k: number): number {
    const [a0, b0, a1, b1] = this.bodies;
    const da = (1 - this.s) * (a0.positionLin[k] - a0.initialLin[k]) + this.s * (a1.positionLin[k] - a1.initialLin[k]);
    const db = (1 - this.t) * (b0.positionLin[k] - b0.initialLin[k]) + this.t * (b1.positionLin[k] - b1.initialLin[k]);
    return da - db;
  }

  /** This step's geometry (SelfContact.detectEdges), with the warm start (Eq. 19) when it was a contact last step. */
  foundEdges(owner: SelfContact, n: V3, s: number, t: number, side: number, gap: number, tau: number, kept: boolean): void {
    this.s = s;
    this.t = t;
    this.rows(owner, n, side, gap, tau, kept);
  }
}
