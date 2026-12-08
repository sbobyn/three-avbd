// The flag-pole example's scene, apart from its drawing so the GPU tests run the same scene
// through World (tests-gpu/flag-pole.gpu.test.ts): a mass-spring flag of particles (structural,
// shear and bend distance constraints) hard-attached at two points to the top segment of a pole of
// rigid segments, after the AVBD paper's Fig. 5 (smaller, and with no wind: D1 has no wind force).
// The pole stands on a base held by a kinematic target, which can sway; its segments are joined by
// ball joints with springs across each, so the pole bends and twists and springs back. Thrown
// balls hit the flag or the pole: what moves one moves the other through the attachments.

import type { Body, ParticleSet, Target, Vec3, World } from '../src/lib/index.ts';

/** The flag: nx × ny particles `spacing` apart in the xy plane, `mass` kg (1 kg/m²) and `radius` m each. */
export const FLAG = { nx: 40, ny: 25, spacing: 0.05, mass: 0.0025, radius: 0.025 } as const;
/** Element stiffness (N/m): structural and shear, and bend (two particles apart). */
export const CLOTH = { stiffness: 2e4, bend: 2e3 } as const;
/**
 * The pole: a fixed base segment on the ground, `segments` segments of `length` m above it, and a
 * top segment a little longer than the flag's hoist. `width` m square, `density` kg/m³. Across each
 * joint, eight springs of `stiffness` N/m between points `lever` m off the axis and `reach` m from
 * the joint on each side. Tried first (M4 Max, 2026-12-03): seven segments of 0.35 m with only the
 * four straight springs leaned 9° under the flag and crept back over tens of seconds, and twisted
 * freely; at 2e4 N/m that pole folded over. This one bends at most 0.35° a joint as the flag falls,
 * 0.1° after 10 s.
 */
export const POLE = { width: 0.08, length: 0.6, segments: 3, density: 400, lever: 0.15, reach: 0.1, stiffness: 2e5 } as const;
/** The base's sway when on: amplitude (m) along z and frequency (Hz). */
export const SWAY = { amplitude: 0.15, rate: 0.5 } as const;
/** Thrown balls: radius (m), density (kg/m³), speed (m/s); the oldest goes beyond `keep`. */
export const BALL = { radius: 0.15, density: 150, speed: 9, keep: 6 } as const;
/**
 * The World options the scene needs: four steps per 60 Hz frame (dt 1/240), 10 iterations.
 * dt 1/240 (STE-3771, 2026-12-08; it was 1/120, two steps a frame): at 1/120 the flag's own solve is short of
 * convergence and its swing can grow with no ball thrown; 1/240 settled it in 8 of 8 runs, parallel or serial, where
 * more iterations and softer bend rows did not (docs/FINDINGS.md 2026-12-08 "The flag pole's growing swing").
 * `clashFallback: 'serial'` (STE-3768, 2026-12-06) is what this scene ran before 'parallel' became the default; it was
 * kept for that swing ('parallel' set it off more often: FINDINGS 2026-12-06 "Is `clashFallback: 'parallel'` safe as
 * the default?"). Still kept at 1/240: under 'parallel' two Worlds built alike do not reach the same state before a
 * throw, which the scene's test compares (scripts/flag-pole-dt.ts `parallel`, 2026-12-08).
 */
export const WORLD = { maxBodies: 16, maxParticles: FLAG.nx * FLAG.ny, maxTargets: 1, dt: 1 / 240, iterations: 10, clashFallback: 'serial' } as const;

/** The top segment's length (m). */
export const TOP_SEGMENT = FLAG.ny * FLAG.spacing + 0.1;
/** Each segment's length (m), base first. */
export const SEGMENTS: readonly number[] = [...Array<number>(POLE.segments + 1).fill(POLE.length), TOP_SEGMENT];

export interface FlagPole {
  flag: ParticleSet;
  /** Base first (fixed, driven by `target`), then the dynamic segments, the top one last. */
  pole: Body[];
  target: Target;
  /** The flag's attached particles and where each is held in the top segment's frame. */
  attachments: { index: number; local: Vec3 }[];
  /** Balls thrown so far and still in the world, oldest first. */
  balls: Body[];
  /** Where the base is at `time` (s), given the sway as last set (times must not go back). */
  baseAt(time: number): Vec3;
  /** Turn the sway on or off at `time` (s); off, the base stops where it is. */
  setSway(on: boolean, time: number): void;
  readonly swaying: boolean;
  /** Set the target for the frame ending at `time`: call before world.update. */
  frame(time: number): void;
  /** Throw a ball from `from` to arrive at `to` (straight-line time at BALL.speed, gravity allowed for). */
  throwBall(from: Vec3, to: Vec3): Body | null;
}

/** Particle (i, j)'s index (i out from the pole along x, j down from the top along y). */
export const at = (i: number, j: number): number => j * FLAG.nx + i;

export function buildFlagPole(world: World): FlagPole {
  const { nx, ny, spacing, mass, radius } = FLAG;
  const { width, length, density, lever, reach, stiffness } = POLE;
  world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true, friction: 0.6 });

  // The pole: a fixed base, then dynamic segments ball-jointed end to end, the top one longest
  const pole: Body[] = [];
  let y = 0;
  for (const [s, h] of SEGMENTS.entries()) {
    const segment = world.addBox({ size: [width, h, width], position: [0, y + h / 2, 0], density, fixed: s === 0 })!;
    const below = pole[pole.length - 1];
    if (below) {
      const hb = SEGMENTS[s - 1];
      world.addJoint(below, segment, { type: 'ball', anchorA: [0, hb / 2, 0], anchorB: [0, -h / 2, 0] });
      // Springs across the joint, `lever` off the axis (the public API has no angular joint
      // stiffness): four straight up, so a bend stretches one side and shortens the other, and
      // four turned 45° round the axis, so a twist stretches or shortens them all
      for (let q = 0; q < 4; q++) {
        const a = (q * Math.PI) / 2;
        for (const turn of [0, Math.PI / 4]) {
          const anchorA: Vec3 = [lever * Math.cos(a), hb / 2 - reach, lever * Math.sin(a)];
          const anchorB: Vec3 = [lever * Math.cos(a + turn), -h / 2 + reach, lever * Math.sin(a + turn)];
          world.addSpring(below, segment, { anchorA, anchorB, stiffness });
        }
      }
    }
    pole.push(segment);
    y += h;
  }
  const top = pole[pole.length - 1];

  // The flag, flat in the xy plane out from the pole's side, its top row just under the pole's top
  const x0 = width / 2 + spacing;
  const y0 = y - 0.05;
  const positions: number[] = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) positions.push(x0 + i * spacing, y0 - j * spacing, 0);
  const flag = world.addParticles({ positions, mass, radius, friction: 0.4 })!;
  const pairs = (di: number, dj: number) => {
    const out: [number, number][] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const [k, l] = [i + di, j + dj];
      if (k >= 0 && k < nx && l < ny) out.push([at(i, j), at(k, l)]);
    }
    return out;
  };
  world.addDistanceConstraints(flag, [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], { stiffness: CLOTH.stiffness });
  world.addDistanceConstraints(flag, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: CLOTH.bend });

  // Two hard attachments to the top segment, at the hoist's top and bottom (the paper's two points)
  const attachments = [at(0, 0), at(0, ny - 1)].map((index) => {
    const local: Vec3 = [x0, y0 - (index / nx) * spacing - (y - TOP_SEGMENT / 2), 0];
    world.attach(flag, index, top, { local });
    return { index, local };
  });

  // The base, held by a target that sways along z when on
  const target = world.addTarget({ position: [0, length / 2, 0] })!;
  target.drive(pole[0]);
  let phase = 0; // the sway's phase (s of swaying) at `since`
  let since = 0;
  let swaying = false;
  const swayed = (time: number) => phase + (swaying ? time - since : 0);
  const baseAt = (time: number): Vec3 => [0, length / 2, SWAY.amplitude * Math.sin(2 * Math.PI * SWAY.rate * swayed(time))];

  const balls: Body[] = [];
  const g = world.gravity;
  return {
    flag, pole, target, attachments, balls, baseAt,
    get swaying() { return swaying; },
    setSway(on, time) {
      if (on === swaying) return;
      phase = swayed(time);
      since = time;
      swaying = on;
    },
    frame: (time) => target.set({ position: baseAt(time) }),
    throwBall(from, to) {
      const d: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
      const t = Math.max(Math.hypot(...d) / BALL.speed, 1e-3);
      // Aimed so that it arrives at `to` after t under gravity
      const velocity: Vec3 = [0, 1, 2].map((a) => d[a] / t - (g[a] * t) / 2) as Vec3;
      const ball = world.addSphere({ radius: BALL.radius, density: BALL.density, position: from, velocity, friction: 0.4 });
      if (!ball) return null;
      balls.push(ball);
      while (balls.length > BALL.keep) balls.shift()!.remove();
      return ball;
    },
  };
}
