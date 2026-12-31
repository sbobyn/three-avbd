// The contacts modules' text before capsules met hulls (STE-4440, 2026-12-30), for the pins made before it.
import { CAPSULE_WGSL } from '../../src/avbd3d/gpu/wgsl-capsule.ts';
import { CAPSULE_AND_HULL_WGSL } from '../../src/avbd3d/gpu/wgsl-capsule-hull.ts';

/** `code` with the capsule code it had without the pair; a module without both capsules and hulls is returned as it is. */
export const beforeCapsuleHull = (code: string): string => code.split(CAPSULE_AND_HULL_WGSL).join(CAPSULE_WGSL);
