// An offset 1 kg box lands on a fixed, axis-aligned tactile pad. Use a fresh
// World with tactilePadOptions, call world.step(), and await sample() before
// stepping again. The expected settled load under the example gravity is 9.81 N.
import type { Body, Vec3, World, WorldOptions } from 'three-avbd';
import type { GpuContact } from 'three-avbd/advanced';

export const tactilePadOptions = {
  maxBodies: 2, dt: 1 / 120, iterations: 30, gravity: [0, -9.81, 0],
} satisfies WorldOptions;
export const tactilePadSize = [.16, .025, .12] as const;
const columns = 8, rows = 6;
const [width, thickness, depth] = tactilePadSize;
export const tactilePadGrid = { columns, rows, cellAreaM2: (width / columns) * (depth / rows) } as const;

export interface TactilePadReadout {
  /** Cell averages in pascals, row-major from local -Z and -X. */
  pressurePa: Float64Array;
  /** Total compressive normal load on the +Y face in newtons. */
  normalLoadN: number;
  /** Load-weighted [x, z] in pad-local metres, or null for zero load. */
  centerOfPressureM: [x: number, z: number] | null;
}

/**
 * Bin the solver's normal contact forces for this pair onto the pad's +Y face.
 * Each loaded point contributes to one cell. The cell area gives a spatial
 * average of the sampled load, independent of the physical contact patch area.
 * Tangential friction loads are omitted. Null means unusable contact data.
 */
export function projectTactilePad(contacts: readonly GpuContact[], padSlot: number, loadSlot: number): TactilePadReadout | null {
  const pressurePa = new Float64Array(rows * columns);
  const halfWidth = width / 2, halfDepth = depth / 2;
  const edgeToleranceM = 1e-6; // Rounding at box edges after f32 clipping.
  let normalLoadN = 0, weightedX = 0, weightedZ = 0;
  for (const contact of contacts) {
    const padIsA = contact.a === padSlot && contact.b === loadSlot;
    if (!padIsA && !(contact.b === padSlot && contact.a === loadSlot)) continue;
    const [x, y, z] = padIsA ? contact.rA : contact.rB;
    // The stored normal points from B to A. Its loaded direction on the pad
    // points into the +Y face when this signed Y component is positive.
    const inwardY = padIsA ? -contact.normal[1] : contact.normal[1];
    const normalN = -contact.lam[0]; // The solver stores a nonpositive normal force in N.
    if (![x, y, z, inwardY, normalN].every(Number.isFinite) || normalN < 0) return null;
    if (inwardY <= 0 || normalN === 0 || Math.abs(y - thickness / 2) > edgeToleranceM ||
        Math.abs(x) > halfWidth + edgeToleranceM || Math.abs(z) > halfDepth + edgeToleranceM) continue;

    const padX = Math.max(-halfWidth, Math.min(halfWidth, x));
    const padZ = Math.max(-halfDepth, Math.min(halfDepth, z));
    const column = Math.min(columns - 1, Math.floor((padX + halfWidth) * columns / width));
    const row = Math.min(rows - 1, Math.floor((padZ + halfDepth) * rows / depth));
    const loadN = normalN * inwardY;
    pressurePa[row * columns + column] += loadN;
    normalLoadN += loadN;
    weightedX += loadN * padX;
    weightedZ += loadN * padZ;
  }
  for (let i = 0; i < pressurePa.length; i++) pressurePa[i] /= tactilePadGrid.cellAreaM2;
  return { pressurePa, normalLoadN, centerOfPressureM: normalLoadN > 0 ? [weightedX / normalLoadN, weightedZ / normalLoadN] : null };
}

type TactileWorld = Pick<World, 'stepCount' | 'ccd' | 'sdfCollisionsEnabled'> & {
  solver: Pick<World['solver'], 'readCounters' | 'readContactList' | 'sleeping'>;
};
type TactileBody = Pick<Body, 'index' | 'enabled'>;
type MissingSample = 'before-step' | 'inactive-pair' | 'unsupported-world' | 'step-changed' | 'overflow' | 'incomplete-contacts';
export type TactilePadSample = { step: number } & (
  { readout: TactilePadReadout; reason?: never } | { readout: null; reason: MissingSample }
);

/** Read a completed step. A complete empty contact list gives a zero-load frame. */
export async function readTactilePad(world: TactileWorld, pad: TactileBody, load: TactileBody): Promise<TactilePadSample> {
  const step = world.stepCount;
  const missing = (reason: MissingSample): TactilePadSample => ({ step, readout: null, reason });
  if (!step) return missing('before-step');
  if (!pad.enabled || !load.enabled) return missing('inactive-pair');
  // Sleeping can drop support rows, and CCD can load speculative contacts.
  if (world.solver.sleeping || world.ccd || world.sdfCollisionsEnabled) return missing('unsupported-world');
  const counters = await world.solver.readCounters();
  if (world.stepCount !== step) return missing('step-changed');
  if (counters.overflow || counters.stepHeld) return missing('overflow');
  const contacts = await world.solver.readContactList();
  if (world.stepCount !== step) return missing('step-changed');
  if (!pad.enabled || !load.enabled) return missing('inactive-pair');
  if (contacts.length !== counters.contacts) return missing('incomplete-contacts');
  const readout = projectTactilePad(contacts, pad.index, load.index);
  return readout ? { step, readout } : missing('incomplete-contacts');
}

export function buildTactilePad(world: World) {
  const pad = world.addBox({ fixed: true, size: [...tactilePadSize] });
  if (!pad) throw new Error('No room for the tactile pad');
  const size: Vec3 = [.06, .05, .04];
  const load = world.addBox({ size, density: 1 / (size[0] * size[1] * size[2]), position: [.025, .105, -.018] });
  if (!load) throw new Error('No room for the tactile pad load');
  return { pad, load, sample: () => readTactilePad(world, pad, load) };
}
