// STE-3329. A velocity solve after AVBD, independent of the position rows.
import { COLLISION_MARGIN, type Rigid } from './body.ts';
import { combineFriction, type FrictionCombine } from './friction-combine.ts';
import { Manifold } from './manifold.ts';
import { addScaled3, clamp, cross, dot, rotate, rotateInv, scale3, vec3, type V3 } from './math.ts';
import type { Solver } from './solver.ts';

export type RestitutionCombine = Exclude<FrictionCombine, 'geometric'>;
export function checkRestitutionCombine(value: unknown, what: string): RestitutionCombine {
  if (value === 'average' || value === 'min' || value === 'max' || value === 'multiply') return value;
  throw new TypeError(`${what}: restitutionCombine must be 'average', 'min', 'multiply' or 'max'`);
}

export const IMPACT_SPEED = 1; // m/s
export const IMPACT_ROUNDS = 8;

interface Motion { v: V3; w: V3 }

function endpoint(b: Rigid, motion: Motion, n: V3, r: V3, bodyFrame: boolean) {
  const j = cross(vec3(), rotate(vec3(), b.initialAng, r), n);
  const inv = b.mass > 0 && !b.sleeping ? 1 / b.mass : 0;
  // With Solver.bodyFrameInertia the moments are about the body's own axes, as in the primal's inertial rows
  const own = bodyFrame && !(b.moment[0] === b.moment[1] && b.moment[1] === b.moment[2]);
  const k = own ? rotateInv(vec3(), b.initialAng, j) : j;
  const spin = inv ? vec3(k[0] / b.moment[0], k[1] / b.moment[1], k[2] / b.moment[2]) : vec3();
  if (own) rotate(spin, b.initialAng, spin.slice());
  const weight = inv + dot(j, spin);
  const speed = (v: V3, w: V3) => dot(v, n) + dot(w, j);
  /** Twice the kinetic energy of a motion's part that the contact normal does not see. */
  const aside = (v: V3, w: V3) => {
    const l = own ? rotateInv(vec3(), b.initialAng, w) : w;
    return b.mass * dot(v, v) + b.moment[0] * l[0] ** 2 + b.moment[1] * l[1] ** 2 + b.moment[2] * l[2] ** 2 - speed(v, w) ** 2 / weight;
  };
  return {
    weight, inv,
    speed: () => speed(motion.v, motion.w),
    push(impulse: number, g: number, dt: number, travel: number | null, alone: V3 | null) {
      if (!inv) return;
      addScaled3(motion.v, motion.v, n, inv * impulse);
      addScaled3(motion.w, motion.w, spin, impulse);
      // Replace just the normal component in the mass metric. Keep the solver's tangential response.
      let kept = 1;
      if (alone) {
        // Against one support that does not move, friction and the turn of the lever arm during the step may take
        // energy from that response but never add to it
        const before = aside(addScaled3(vec3(), motion.v, alone, dt), motion.w), after = aside(b.velocityLin, b.velocityAng);
        if (after > before) kept = Math.sqrt(Math.max(0, before) / after);
      }
      const solved = speed(b.velocityLin, b.velocityAng);
      scale3(b.velocityLin, b.velocityLin, kept);
      scale3(b.velocityAng, b.velocityAng, kept);
      const delta = (speed(motion.v, motion.w) + g * dt - kept * solved) / weight;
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
    motion.set(b, b.sleeping ? { v: vec3(), w: vec3() } : { v: b.prevVelocityLin.slice(), w: incoming[i] });
    // Semi-implicit drift loses g² dt²/2 per unit mass every free step.
    if (b.restitution > 0 && b.mass && !b.sleeping && !b.particle && !b.forces.length) {
      b.positionLin[2] -= 0.5 * gravity * dt * dt;
    }
  });

  const pairs = s.forces.flatMap(m => {
    if (!(m instanceof Manifold)) return [];
    const a = m.bodyA!, b = m.bodyB;
    const e = combineFriction(s.restitutionCombine, a.restitution, b.restitution);
    const moves = (o: Rigid) => o.mass > 0 && !o.sleeping;
    if (!e || a.particle || b.particle || !(moves(a) || moves(b))) return [];
    // A sleeping body stands as if fixed in the step that touches it and wakes in the next. The hit waits for it: this
    // step the other body keeps the speed it came with, and the next one gives the impulse, with both masses.
    const waits = a.sleeping || b.sleeping;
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
    const A = endpoint(a, motion.get(a)!, n, ra, s.bodyFrameInertia);
    const B = endpoint(b, motion.get(b)!, scale3(vec3(), n, -1), rb, s.bodyFrameInertia);
    return [{ m, a, b, A, B, n, e, gap, waits, used: false }];
  });

  // Each round selects disjoint dynamic pairs. A resting neighbour can receive the
  // previous round's impulse, without making the order depend on the AVBD residual.
  for (let round = 0; round < IMPACT_ROUNDS; round++) {
    const chosen = new Set<Rigid>();
    let any = false;
    for (const pair of pairs) {
      const { m, a, b, A, B, n, e, gap, waits } = pair;
      if (pair.used || chosen.has(a) || chosen.has(b)) continue;
      const u = -(A.speed() + B.speed());
      if (u <= IMPACT_SPEED || !(A.weight + B.weight)) continue;
      if (A.inv) chosen.add(a);
      if (B.inv) chosen.add(b);
      pair.used = any = true;
      const ga = A.inv ? gravity * n[2] : 0, gb = B.inv ? -gravity * n[2] : 0;
      // Detection is discrete: the crossing can be in the previous step.
      // For a central strike on a fixed plane replay the remaining ballistic arc.
      const central = !waits && A.weight === A.inv && B.weight === B.inv && (!A.inv || !B.inv);
      const g = ga + gb;
      const t = central ? clamp(2 * gap / (u + Math.sqrt(Math.max(0, u * u - 2 * g * gap))), -dt, dt) : 0;
      const impulse = waits ? 0 : (1 + e) * (u - g * t) / (A.weight + B.weight);
      const travel = central ? -gap + e * (u - g * t) * (dt - t) + 0.5 * g * (dt - t) ** 2 : null;
      const still = (o: Rigid) => !o.mass && !dot(o.velocityLin, o.velocityLin) && !dot(o.velocityAng, o.velocityAng);
      const alone = (o: Rigid, other: Rigid) => (still(other) && o.forces.length === 1 ? vec3(0, 0, gravity) : null);
      A.push(impulse, ga, dt, travel, alone(a, b));
      B.push(impulse, gb, dt, travel, alone(b, a));
      for (const c of m.contacts) {
        c.lambda.fill(0);
        c.penalty.fill(0);
        c.stick = false;
      }
    }
    if (!any) break;
  }
}
