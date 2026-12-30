// World units (STE-4434, docs/API.md "World units"): the solver's fixed numbers that carry a unit (the least and largest
// penalty, their ramp, the contact margin, rest and impact speeds, the narrowphase's tolerances) were chosen for bodies
// about a metre across with a mass of about 1. This scales them to a scene's own typical length, mass and time, so that a
// scene and its model at any scale behave alike.
//
// The shaders' numbers are listed in ./wgsl-units.ts; the host's are scaled where they are used (`World.units`,
// `GpuSolver3D.units`).

import { PENALTY_MAX } from '../ref/body.ts';
import { markUnitsWGSL, scaleMarksWGSL } from './wgsl-units.ts';

/** The typical length (m), mass (kg) and time (s) of a World's scene (WorldOptions.units), all resolved. */
export interface WorldUnits { readonly length: number; readonly mass: number; readonly time: number }

/** What a quantity of dimension length^l mass^m time^t is multiplied by. */
export const unitScale = (u: WorldUnits, l: number, m: number, t: number): number => u.length ** l * u.mass ** m * u.time ** t;

/**
 * WorldOptions.units checked and completed, or null when absent. `mass` defaults to length³ (the default density);
 * `time` to √(length · 9.81 / |gravity|), the time a body takes to fall about one length against a metre's: √length on
 * Earth, and 1 for a scene merely written in other units of length (gravity then scales with it) or without gravity.
 */
export function checkUnits(units: { length?: number; mass?: number; time?: number } | undefined, gravity: number, what: string): WorldUnits | null {
  if (units === undefined) return null;
  if (typeof units !== 'object' || units === null) throw new Error(`${what}: units must be an object { length?, mass?, time? }`);
  for (const key of ['length', 'mass', 'time'] as const) {
    const v = units[key];
    if (v !== undefined && !(typeof v === 'number' && Number.isFinite(v) && v > 0)) throw new RangeError(`${what}: units.${key} must be a finite number above 0, not ${String(v)}`);
  }
  const length = units.length ?? 1;
  const mass = units.mass ?? length ** 3;
  const g = Math.abs(gravity);
  const time = units.time ?? (g > 0 ? Math.sqrt((length * 9.81) / g) : 1);
  const u = Object.freeze({ length, mass, time });
  // The scaled limits must stay ordinary f32 numbers, below the solver's "hard" stiffness (1e30)
  const stiffness = unitScale(u, 0, 1, -2);
  const area = unitScale(u, 4, 0, 0);
  if (!(stiffness * PENALTY_MAX < 1e30 && stiffness > 1e-30 && area < 1e30 && area > 1e-24)) throw new RangeError(`${what}: units { length: ${length}, mass: ${mass}, time: ${time} } are outside what 32-bit floats hold`);
  return u;
}

/** A module's text as it is made in a World of `units`: its numbers that have a unit scaled to them. Without units, the text itself. */
export function unitsWGSL(code: string, units: WorldUnits | null | undefined): string {
  return units ? scaleMarksWGSL(markUnitsWGSL(code), (l, m, t) => unitScale(units, l, m, t)) : code;
}
