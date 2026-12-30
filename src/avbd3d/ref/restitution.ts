// STE-3329. A velocity solve after AVBD, independent of the position rows.
import { COLLISION_MARGIN, type Rigid } from './body.ts';
import { combineFriction, type FrictionCombine } from './friction-combine.ts';
import { Manifold } from './manifold.ts';
import { addScaled3, clamp, cross, dot, rotate, scale3, vec3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

export type RestitutionCombine = Exclude<FrictionCombine, 'geometric'>;
export function checkRestitutionCombine(value: unknown, what: string): RestitutionCombine {
  if (value === 'average' || value === 'min' || value === 'max' || value === 'multiply') return value;
  throw new TypeError(`${what}: restitutionCombine must be 'average', 'min', 'multiply' or 'max'`);
}

export const IMPACT_SPEED = 1; // m/s
export const IMPACT_ROUNDS = 8;

interface Motion { v: V3; w: V3 }

function endpoint(b: Rigid, motion: Motion, n: V3, r: V3) {
  const j = cross(vec3(), rotate(vec3(), b.initialAng, r), n);
  const inv = b.mass > 0 ? 1 / b.mass : 0;
  const spin = inv ? vec3(j[0] / b.moment[0], j[1] / b.moment[1], j[2] / b.moment[2]) : vec3();
  const weight = inv + dot(j, spin);
  const speed = (v: V3, w: V3) => dot(v, n) + dot(w, j);
  return {
    weight, inv,
    speed: () => speed(motion.v, motion.w),
    push(impulse: number, g: number, dt: number, travel: number | null) {
      if (!inv) return;
      addScaled3(motion.v, motion.v, n, inv * impulse);
      addScaled3(motion.w, motion.w, spin, impulse);
      // Replace just the normal component in the mass metric. Keep the solver's tangential response.
      const delta = (speed(motion.v, motion.w) + g * dt - speed(b.velocityLin, b.velocityAng)) / weight;
      addScaled3(b.velocityLin, b.velocityLin, n, inv * delta);
      addScaled3(b.velocityAng, b.velocityAng, spin, delta);
      if (travel !== null) addScaled3(b.positionLin, b.positionLin, n, travel + dot(n, b.initialLin) - dot(n, b.positionLin));
    },
  };
}

export function resolveImpacts(s: Solver, incoming: V3[]): void {
  const { dt, gravity } = s;
  const motion = new Map<Rigid, Motion>();
  s.bodies.forEach((b, i) => {
    motion.set(b, { v: b.prevVelocityLin.slice(), w: incoming[i] });
    // Semi-implicit drift loses g² dt²/2 per unit mass every free step.
    if (b.restitution > 0 && b.mass && !b.sleeping && !b.particle && !b.forces.length) {
      b.positionLin[2] -= 0.5 * gravity * dt * dt;
    }
  });

  const pairs = s.forces.flatMap(m => {
    if (!(m instanceof Manifold)) return [];
    const a = m.bodyA!, b = m.bodyB;
    const e = combineFriction(s.restitutionCombine, a.restitution, b.restitution);
    if (!e || a.sleeping || b.sleeping || a.particle || b.particle) return [];
    // One impulse at the centre of the loaded patch, even for a four-corner landing.
    const loaded = m.contacts.filter(c => c.lambda[0] < 0);
    if (!loaded.length) return [];
    const n = m.basis.subarray(0, 3);
    const ra = vec3(), rb = vec3();
    let gap = 0;
    for (const c of loaded) {
      addScaled3(ra, ra, c.rA, 1 / loaded.length);
      addScaled3(rb, rb, c.rB, 1 / loaded.length);
      gap += (c.C0[0] - COLLISION_MARGIN) / loaded.length;
    }
    const A = endpoint(a, motion.get(a)!, n, ra);
    const B = endpoint(b, motion.get(b)!, scale3(vec3(), n, -1), rb);
    return [{ m, a, b, A, B, n, e, gap, used: false }];
  });

  // Each round selects disjoint dynamic pairs. A resting neighbour can receive the
  // previous round's impulse, without making the order depend on the AVBD residual.
  for (let round = 0; round < IMPACT_ROUNDS; round++) {
    const chosen = new Set<Rigid>();
    let any = false;
    for (const pair of pairs) {
      const { m, a, b, A, B, n, e, gap } = pair;
      if (pair.used || chosen.has(a) || chosen.has(b)) continue;
      const u = -(A.speed() + B.speed());
      if (u <= IMPACT_SPEED || !(A.weight + B.weight)) continue;
      if (A.inv) chosen.add(a);
      if (B.inv) chosen.add(b);
      pair.used = any = true;
      const ga = A.inv ? gravity * n[2] : 0, gb = B.inv ? -gravity * n[2] : 0;
      // Detection is discrete: the crossing can be in the previous step.
      // For a central strike on a fixed plane replay the remaining ballistic arc.
      const central = A.weight === A.inv && B.weight === B.inv && (!A.inv || !B.inv);
      const g = ga + gb;
      const t = central ? clamp(2 * gap / (u + Math.sqrt(Math.max(0, u * u - 2 * g * gap))), -dt, dt) : 0;
      const impulse = (1 + e) * (u - g * t) / (A.weight + B.weight);
      const travel = central ? -gap + e * (u - g * t) * (dt - t) + 0.5 * g * (dt - t) ** 2 : null;
      A.push(impulse, ga, dt, travel);
      B.push(impulse, gb, dt, travel);
      for (const c of m.contacts) {
        c.lambda.fill(0);
        c.penalty.fill(0);
        c.stick = false;
      }
    }
    if (!any) break;
  }
}
