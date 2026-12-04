// The flag field's scene (STE-3653 D3-5), apart from its drawing so the GPU tests run the same scene
// through World (tests-gpu/flag-field.gpu.test.ts): a field of flags on poles in gusty wind. Every flag
// is a triangulated sheet hoisted along its whole hoist edge; all of them are one cloth
// (World.addCloth on one geometry of many separate sheets) with aerodynamic triangles (`aero`), a 2%
// strain limit and quadratic bending, pushed by the World's wind (World.wind). The poles are drawn
// only: the flags are pinned to them, and nothing else collides. Public API only (three-avbd, not
// three-avbd/advanced).

import * as THREE from 'three/webgpu';
import type { Cloth, Vec3, World } from '../src/lib/index.ts';

/** One flag: nx × ny particles over width × height (m), the hoist (i = 0) against its pole. */
export const FLAG = { nx: 16, ny: 11, width: 0.9, height: 0.6 } as const;
export const FLAG_PARTICLES = FLAG.nx * FLAG.ny;
export const FLAG_TRIANGLES = 2 * (FLAG.nx - 1) * (FLAG.ny - 1);
/** Light cloth (kg/m²), its stretch (N/m), quadratic bending (N·m) and strain limit: the aero flag of tests-gpu/aero.gpu.test.ts. */
export const CLOTH = { density: 0.15, stretch: 2e4, bending: 1e-4, strainLimit: 0.02 } as const;
/** Poles: height and radius (m); the hoist's top is `below` m under the pole's top. */
export const POLE = { height: 2.4, radius: 0.03, below: 0.05 } as const;
/** Poles stand this far apart (m) along the wind (x) and across it (z). */
export const FIELD = { along: 2, across: 1.5 } as const;
/**
 * The wind: speed (m/s; the slider's start and its largest), gusts (a fraction of the speed), and
 * its heading (rad from +x towards +z), a little off the flags' plane so the sheets do not start
 * edge-on to it.
 */
export const WIND = { speed: 9, max: 20, gust: 0.4, heading: 0.15 } as const;
/** The wind's velocity at `speed` m/s (world axes, y up). */
export const windVelocity = (speed: number): Vec3 => [speed * Math.cos(WIND.heading), 0, speed * Math.sin(WIND.heading)];

/** The count control's range, presets and where the page starts (a count chosen for older GPUs, never the maximum). */
export const COUNTS = { min: 1, max: 1024, start: 16 } as const;
export const PRESETS: readonly number[] = [1, 4, 16, 64, 256, 1024];
/** Two steps per 60 Hz frame, ten iterations (the strain limit holds there: tests-gpu/flag-field.gpu.test.ts). */
export const WORLD = { dt: 1 / 120, iterations: 10 } as const;

export interface FieldLayout {
  count: number;
  /** Poles along the wind (x) and rows across it (z). */
  columns: number;
  rows: number;
  /** Half the field's extent (m) along x and z, poles to poles. */
  half: [number, number];
}

/** A near-square grid of poles for `count` flags, centred on the origin. */
export function fieldLayout(count: number): FieldLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('fieldLayout: count is a positive integer');
  const columns = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / columns);
  return { count, columns, rows, half: [((columns - 1) * FIELD.along) / 2, ((rows - 1) * FIELD.across) / 2] };
}

/** Where pole k stands (its foot, on y = 0): column by column along x, row by row across z. */
export function poleAt(layout: FieldLayout, k: number): Vec3 {
  const c = k % layout.columns;
  const r = Math.floor(k / layout.columns);
  return [c * FIELD.along - layout.half[0], 0, r * FIELD.across - layout.half[1]];
}

/** The World options for `count` flags (no rigid body is used; one slot is the least a World holds). */
export const worldOptions = (count: number) => ({ maxBodies: 1, maxParticles: count * FLAG_PARTICLES, ...WORLD }) as const;

/** Flag colours, one per flag in turn. */
export const COLORS: readonly number[] = [0xc8553d, 0x3d6fc8, 0xe0b44a, 0x6aa86b, 0x9b6bb5, 0xf2f2f2, 0x4aa8a0, 0xd9774a];

/** Render vertex (i, j) of flag f: i out from the hoist along x, j down from the top. */
export const vertexAt = (f: number, i: number, j: number): number => f * FLAG_PARTICLES + j * FLAG.nx + i;

/**
 * Every flag as one geometry of separate sheets, in the x–y plane beside its pole (flying along +x),
 * with a uv per flag and a colour attribute (`color`) a flag. The hoist column of each is its pins.
 */
export function fieldGeometry(layout: FieldLayout): { geometry: THREE.BufferGeometry; pins: Uint32Array } {
  const { nx, ny, width, height } = FLAG;
  const n = layout.count * FLAG_PARTICLES;
  const positions = new Float32Array(3 * n);
  const uvs = new Float32Array(2 * n);
  const colors = new Float32Array(3 * n);
  const index = new Uint32Array(3 * layout.count * FLAG_TRIANGLES);
  const pins = new Uint32Array(layout.count * ny);
  const color = new THREE.Color();
  let t = 0;
  for (let f = 0; f < layout.count; f++) {
    const [px, , pz] = poleAt(layout, f);
    const top = POLE.height - POLE.below;
    color.setHex(COLORS[f % COLORS.length]);
    for (let j = 0; j < ny; j++) {
      pins[f * ny + j] = vertexAt(f, 0, j);
      for (let i = 0; i < nx; i++) {
        const v = vertexAt(f, i, j);
        positions.set([px + POLE.radius + (i * width) / (nx - 1), top - (j * height) / (ny - 1), pz], 3 * v);
        uvs.set([i / (nx - 1), 1 - j / (ny - 1)], 2 * v);
        color.toArray(colors, 3 * v);
        if (i < nx - 1 && j < ny - 1) {
          const [a, b, c, d] = [v, v + 1, v + nx, v + nx + 1];
          index.set([a, c, b, b, c, d], t);
          t += 6;
        }
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return { geometry, pins };
}

export interface FlagField {
  layout: FieldLayout;
  /** Every flag, as one cloth (render vertex vertexAt(f, i, j) is that flag's particle). */
  cloth: Cloth;
  geometry: THREE.BufferGeometry;
  /** Each pole's foot. */
  poles: Vec3[];
  counts: { flags: number; particles: number; triangles: number };
  /** Set the wind's speed (m/s) from the next step, its heading and gusts as WIND. */
  setWind(speed: number): void;
}

/** Build `count` flags in `world` (made with worldOptions(count)) and set its wind to `speed` m/s. */
export function buildFlagField(world: World, count: number, speed: number = WIND.speed): FlagField {
  const layout = fieldLayout(count);
  const { geometry, pins } = fieldGeometry(layout);
  const cloth = world.addCloth(geometry, { ...CLOTH, pins, aero: true });
  if (!cloth) throw new Error(`buildFlagField: the World has no room for ${count} flags`);
  const setWind = (s: number) => {
    if (!(s >= 0 && s <= WIND.max)) throw new RangeError(`buildFlagField: wind speed is 0 to ${WIND.max} m/s, not ${s}`);
    world.wind = { velocity: windVelocity(s), gust: WIND.gust };
  };
  setWind(speed);
  return {
    layout, cloth, geometry,
    poles: Array.from({ length: count }, (_, k) => poleAt(layout, k)),
    counts: { flags: count, particles: cloth.set.count, triangles: cloth.aero!.count },
    setWind,
  };
}

/** The count slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max. */
export const SLIDER_STEPS = 100;
/** The count at a slider position, to two significant figures (1, 2, ... 16, 17, ... 1,000, then 1,024 at the end). */
export function countAt(position: number): number {
  const p = Math.min(Math.max(position, 0), SLIDER_STEPS);
  if (p === SLIDER_STEPS) return COUNTS.max;
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (p / SLIDER_STEPS);
  const scale = 10 ** Math.max(0, Math.floor(Math.log10(exact)) - 1);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));
