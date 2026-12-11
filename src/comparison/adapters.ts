// The comparison's view of an engine. The engines themselves are the harness backends
// (../harness/backend.ts), built from the case's scene spec; this file maps the comparison's
// settings onto them and keeps the interface the comparison pages, runner and tests use.
import RAPIER from '@dimforge/rapier3d-compat';
import type { Ray } from '../avbd3d/gpu/raycast.ts';
import { avbdGpu3D, rapier3D } from '../harness/backend.ts';
import { specFromScene, type Scene } from './scenes.ts';

export type Engine = 'rapier' | 'avbd';
export interface Settings {
  dt: number;
  avbdIterations: number;
  rapierIterations: number;
  rapierPgsIterations: number;
  rapierSleeping: boolean;
  rapierCcd: boolean;
  rapierCcdSubsteps: number;
  /** AVBD's contact margin (m); 0.01 is its default. */
  avbdMargin: number;
  avbdStartAtRest: boolean;
  /** Opt-in (STE-3288; avbd-gpu-3d's settings of the same names): direct primal dispatches, island sleeping, CCD. */
  avbdDirectPrimal?: boolean;
  avbdSleep?: boolean;
  avbdCcd?: boolean;
}
export interface Adapter {
  settings: object;
  gpuIndices?: number[];
  watchContacts?(): void;
  readContactEvents?(): Promise<number>;
  raycasts?(rays: Ray[]): Promise<(number | null)[]>;
  /** Before the measured steps: a counters readback where an AVBD option sizes its work from one (directPrimal). */
  prepare?(): Promise<void>;
  step(): void;
  complete(): Promise<void>;
  inspect(): Promise<object>;
  snapshot(): Promise<Float64Array>;
  destroy(): void;
}
let initialization: Promise<void> | undefined;
export async function initializeRapier(): Promise<string> {
  await (initialization ??= RAPIER.init());
  return RAPIER.version();
}

export async function createAdapter(engine: Engine, scene: Scene, config: Settings, device: GPUDevice, bodyBuffer?: GPUBuffer): Promise<Adapter> {
  const spec = specFromScene(scene);
  if (engine === 'rapier') {
    const b = await rapier3D.create(spec, { dt: config.dt, iterations: config.rapierIterations, pgsIterations: config.rapierPgsIterations,
      sleeping: config.rapierSleeping, ccd: config.rapierCcd, ccdSubsteps: config.rapierCcdSubsteps });
    const c = b.capabilities;
    return { settings: b.settings, watchContacts: () => c.contactEvents!.watch(), readContactEvents: () => c.contactEvents!.read(),
      raycasts: (rays) => c.raycast!(rays), step: () => b.step(), complete: () => b.complete(), inspect: () => c.counters!(),
      snapshot: () => b.snapshot(), destroy: () => b.dispose() };
  }
  const b = await avbdGpu3D.create(spec, { dt: config.dt, iterations: config.avbdIterations, margin: config.avbdMargin, startAtRest: config.avbdStartAtRest,
    ...(config.avbdDirectPrimal ? { directPrimal: true } : {}), ...(config.avbdSleep ? { sleep: true } : {}), ...(config.avbdCcd ? { ccd: true } : {}) }, { device, bodyBuffer });
  const c = b.capabilities;
  return {
    settings: { ...b.settings, sleeping: config.avbdSleep === true }, gpuIndices: c.bodySlots,
    ...(c.prime ? { prepare: c.prime } : {}),
    watchContacts: () => c.contactEvents!.watch(), readContactEvents: () => c.contactEvents!.read(), raycasts: (rays) => c.raycast!(rays),
    step: () => b.step(), complete: () => b.complete(),
    inspect: async () => {
      const counters = await c.counters!();
      if (counters.overflow || counters.clashes) throw new Error(`Invalid GPU step: overflow=${counters.overflow}, clashes=${counters.clashes}`);
      return counters;
    },
    snapshot: () => b.snapshot(), destroy: () => b.dispose(),
  };
}
