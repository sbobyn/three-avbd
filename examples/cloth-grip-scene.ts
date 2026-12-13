// A vertical swatch starts between two open pads. Only contact transmits motion.
import { PlaneGeometry } from 'three';
import type { Vec3, World } from 'three-avbd';

export const gripOptions = {
  maxBodies: 8, maxParticles: 128, dt: 1 / 120,
  startAtRest: 'rigid', particleGuess: 'inertial', particleMarginFraction: .05,
} as const;
export const padSize: Vec3 = [.16, .065, .04];
export const gripSteps = { lifted: 84, release: 150, end: 240 } as const;
export type GripMode = 'grip' | 'open' | 'frictionless';

function ramp(x: number) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
}

export function padPose(mode: GripMode, step: number, side: -1 | 1): Vec3 {
  const t = step * gripOptions.dt;
  const close = mode === 'open' ? 0 : .006 * ramp(t / .025);
  const halfGap = .014 - close + .045 * ramp((step - gripSteps.release) / 12);
  return [0, .6 + .18 * ramp((t - .1) / .6), side * (halfGap + padSize[2] / 2)];
}

export function buildGrip(world: World, mode: GripMode) {
  if (world.dt !== gripOptions.dt) throw new Error('The grip trajectory requires a 120 Hz world');
  const friction = mode === 'frictionless' ? 0 : .8;
  const sides = [-1, 1] as const;
  const pads = sides.map(side => {
    const pad = world.addBox({ fixed: true, position: padPose(mode, 0, side), size: padSize, friction });
    if (!pad) throw new Error('No room for gripper pads');
    return pad;
  });
  const geometry = new PlaneGeometry(.12, .24, 6, 12).translate(0, .5, 0);
  try {
    const cloth = world.addCloth(geometry, { density: .3, stretch: 12000, bending: .0001, thickness: .01, friction });
    if (!cloth) throw new Error('No room for swatch');
    let step = 0;
    return {
      geometry, cloth, pads,
      get step() { return step; },
      advance() {
        if (step >= gripSteps.end) return;
        step++;
        pads.forEach((pad, i) => pad.moveTo(padPose(mode, step, sides[i])));
        world.step();
      },
      // Mean vertex height after world.read(), not a mass-weighted centre.
      height() {
        const p = cloth.set.positions;
        let sum = 0;
        for (let i = 1; i < p.length; i += 3) sum += p[i];
        return sum / (p.length / 3);
      },
    };
  } catch (error) {
    geometry.dispose();
    throw error;
  }
}

// Stop at each measurement even if one display frame spans several physics steps.
// The caller waits for the returned read before advancing or disposing the run.
export function gripPlayback(world: World, run: Pick<ReturnType<typeof buildGrip>, 'advance' | 'height' | 'step'>,
  steps: { lifted: number; release: number; end: number } = gripSteps) {
  let owed = 0, pending = false;
  const samples = new Map<number, number>();
  return {
    samples: samples as ReadonlyMap<number, number>,
    tick(dt: number) {
      if (pending || dt <= 0 || run.step >= steps.end) return;
      owed += dt;
      while (owed >= world.dt) {
        run.advance();
        owed -= world.dt;
        const step = run.step;
        if (step !== steps.lifted && step !== steps.release && step !== steps.end) continue;
        pending = true;
        return world.read().then(frame => {
          if (frame.step !== step) throw new Error('Unexpected grip sample step');
          const height = run.height();
          if (!Number.isFinite(height)) throw new Error('Invalid cloth height');
          samples.set(step, height);
        }).finally(() => { pending = false; });
      }
    },
  };
}
