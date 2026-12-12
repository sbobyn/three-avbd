// The jelly pour page's controls as data (STE-3658, 2026-12-06): each slider's label, unit, range, default and whether
// it changes the running World or only the next pour; the debug views; and how both are read from and written to the
// page's URL. No DOM and no Three.js here, so it is checked on the CPU (tests/jelly-pour-params.test.ts). Every
// default is the scene's own (jelly-pour-scene.ts), and a control left at its default gives the scene no option at
// all, so the page at its defaults builds exactly the scene the GPU tests run.

import { JELLY, WORLD, TRAY, TRAY_POISSON, type JellyOptions } from './jelly-pour-scene.ts';

export interface ParamSpec {
  /** The URL parameter, and the control's id. */
  readonly key: string;
  readonly label: string;
  /** The unit shown beside the value ('' for a pure number). */
  readonly unit: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  /** In the control's unit. */
  readonly default: number;
  /** 'live': changes the running World (or the drawing) at once. 'pour': takes effect at the next Pour again. */
  readonly apply: 'live' | 'pour';
  /** Decimals shown. */
  readonly digits: number;
  /** What the library calls it. */
  readonly api: string;
}

/** A cube's cell (m): the particle radius control is a fraction of it. */
export const CELL = JELLY.side / JELLY.cells;
/** ParticleOptions.friction's default (src/lib/particles.ts), which the scene leaves in place. */
export const DEFAULT_FRICTION = 0.5;

/**
 * The controls. E, ν, β and the friction are live: the page sets them on every cube already poured
 * (TetElements.setMaterial, ParticleSet.friction) and the next waves are made with them. Density, the particle radius
 * and the World's contact margin are fixed at creation, so they apply at the next pour; the World's iteration count
 * has a setter and is live. Ranges are what the sliders offer, not what has been measured: only the defaults are tested.
 */
export const PARAMS = [
  { key: 'youngs', label: "Young's modulus E", unit: 'kPa', min: 10, max: 1000, step: 10, default: JELLY.youngs / 1000, apply: 'live', digits: 0, api: 'TetElements.setMaterial youngs' },
  { key: 'poisson', label: "Poisson's ratio ν", unit: '', min: 0, max: 0.49, step: 0.01, default: JELLY.poisson, apply: 'live', digits: 2, api: 'TetElements.setMaterial poisson' },
  { key: 'density', label: 'Density ρ', unit: 'kg/m³', min: 200, max: 3000, step: 50, default: JELLY.density, apply: 'pour', digits: 0, api: 'ParticleOptions.masses' },
  { key: 'damping', label: 'Damping β', unit: 'ms', min: 0, max: 50, step: 0.5, default: 0, apply: 'live', digits: 1, api: 'TetElements.setMaterial damping' },
  { key: 'friction', label: 'Friction μ', unit: '', min: 0, max: 1.5, step: 0.05, default: DEFAULT_FRICTION, apply: 'live', digits: 2, api: 'ParticleSet.friction' },
  { key: 'radius', label: 'Particle radius', unit: 'cell', min: 0.4, max: 0.6, step: 0.01, default: 0.5, apply: 'pour', digits: 2, api: 'ParticleOptions.radius' },
  { key: 'margin', label: 'Contact margin', unit: 'radius', min: 0.02, max: 0.5, step: 0.01, default: WORLD.particlePairMarginFraction, apply: 'pour', digits: 2, api: 'WorldOptions.particlePairMarginFraction' },
  { key: 'iterations', label: 'Solver iterations', unit: '', min: 1, max: 40, step: 1, default: WORLD.iterations, apply: 'live', digits: 0, api: 'World.iterations' },
  { key: 'opacity', label: 'Opacity', unit: '', min: 0.4, max: 1, step: 0.01, default: 0.82, apply: 'live', digits: 2, api: 'drawing only' },
  { key: 'strain', label: 'Volume colour range ±', unit: '%', min: 1, max: 50, step: 1, default: 10, apply: 'live', digits: 0, api: 'drawing only' },
] as const satisfies readonly ParamSpec[];

export type ParamKey = (typeof PARAMS)[number]['key'];
export type ParamValues = Record<ParamKey, number>;

export const DEFAULTS: Readonly<ParamValues> = Object.freeze(Object.fromEntries(PARAMS.map((p) => [p.key, p.default])) as ParamValues);

const TRAY_DEFAULTS = Object.freeze({ ...DEFAULTS, poisson: TRAY_POISSON });

export function batchDefaults(count: number): Readonly<ParamValues> {
  return count === TRAY ? TRAY_DEFAULTS : DEFAULTS;
}

/** `raw` as that control's value: a finite number held to the control's range (not snapped to its step), else its default. */
export function paramValue(spec: ParamSpec, raw: unknown): number {
  if (raw === null || raw === undefined || raw === '') return spec.default;
  const n = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(n)) return spec.default;
  const held = Math.min(spec.max, Math.max(spec.min, n));
  return spec.step === 1 ? Math.round(held) : held;
}

/** Every control's value from a URL's query: a missing or unreadable one is its default. */
export function parseParams(search: URLSearchParams, count = 0): ParamValues {
  const defaults = batchDefaults(count);
  return Object.fromEntries(PARAMS.map((p) => [p.key, paramValue({ ...p, default: defaults[p.key] }, search.get(p.key))])) as ParamValues;
}

/** The value as the page shows it and the URL carries it. */
export function formatParam(spec: ParamSpec, value: number): string {
  return value.toFixed(spec.digits);
}

/** Write `values` into a URL's query: a control at its default is left out (and removed if it was there). */
export function writeParams(search: URLSearchParams, values: Readonly<ParamValues>, count = 0): void {
  const defaults = batchDefaults(count);
  for (const p of PARAMS) {
    if (values[p.key] === defaults[p.key]) search.delete(p.key);
    else search.set(p.key, String(Number(formatParam(p, values[p.key]))));
  }
}

/** The controls that differ between two settings and take a new pour to apply. */
export function pendingParams(built: Readonly<ParamValues>, now: Readonly<ParamValues>): ParamSpec[] {
  return PARAMS.filter((p) => p.apply === 'pour' && built[p.key] !== now[p.key]);
}

/**
 * What the scene is given for `values`: JellyPour's options and worldOptions' overrides, each holding only what is
 * off its default, so the defaults give two empty objects (the scene the GPU tests run).
 */
export function sceneOptions(values: Readonly<ParamValues>, count = 0): { jelly: JellyOptions; world: { iterations?: number; particlePairMarginFraction?: number } } {
  const jelly: JellyOptions = {};
  if (values.youngs !== DEFAULTS.youngs) jelly.youngs = values.youngs * 1000;
  if (values.poisson !== batchDefaults(count).poisson) jelly.poisson = values.poisson;
  if (values.density !== DEFAULTS.density) jelly.density = values.density;
  if (values.damping > 0) jelly.damping = values.damping / 1000;
  if (values.friction !== DEFAULTS.friction) jelly.friction = values.friction;
  if (values.radius !== DEFAULTS.radius) jelly.radius = values.radius * CELL;
  const world: { iterations?: number; particlePairMarginFraction?: number } = {};
  if (values.iterations !== DEFAULTS.iterations) world.iterations = values.iterations;
  if (values.margin !== DEFAULTS.margin) world.particlePairMarginFraction = values.margin;
  return { jelly, world };
}

/**
 * Whether two cubes' particles rest further apart than a lattice face's centre-to-corner distance (docs/API.md "Tet
 * contact"): they rest (2 − margin) radii apart, and at cell/√2 or under a particle can be pressed through the other
 * cube's face. `radius` in cells, `margin` in radii.
 */
export function facesHold(radius: number, margin: number): boolean {
  return (2 - margin) * radius > Math.SQRT1_2;
}

/** What the page can draw: the jelly surface, the particles, every tet's edges, or the surface coloured by volume change. */
export const VIEWS = ['surface', 'particles', 'tets', 'strain'] as const;
export type View = (typeof VIEWS)[number];
export const VIEW_LABELS: Readonly<Record<View, string>> = { surface: 'Jelly', particles: 'Particles', tets: 'Tet edges', strain: 'Volume change' };

/** `?debug=`: one of the debug views (`particles` as before), anything else the jelly surface. */
export function parseView(search: URLSearchParams): View {
  const v = search.get('debug');
  return v !== 'surface' && (VIEWS as readonly string[]).includes(v ?? '') ? (v as View) : 'surface';
}

export function writeView(search: URLSearchParams, view: View): void {
  if (view === 'surface') search.delete('debug');
  else search.set('debug', view);
}

/** The lattice's edges: every pair of particles some tet joins, once, lower index first, in the order met. */
export function tetEdges(tets: ArrayLike<number>): Uint32Array {
  if (tets.length % 4) throw new RangeError(`tetEdges: four particle indices a tet, not ${tets.length}`);
  const seen = new Set<string>();
  const edges: number[] = [];
  for (let t = 0; t < tets.length; t += 4) {
    for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) {
      const [lo, hi] = tets[t + a] < tets[t + b] ? [tets[t + a], tets[t + b]] : [tets[t + b], tets[t + a]];
      const key = `${lo},${hi}`;
      if (seen.has(key)) continue;
      seen.add(key);
      edges.push(lo, hi);
    }
  }
  return Uint32Array.from(edges);
}

/**
 * For each particle, one tet it is a corner of (the first in the list), as the three other corners in an order that
 * makes det[b − a, c − a, d − a] positive at rest (a the particle), and 1 over that determinant: a shader then has
 * that tet's volume ratio J as the same determinant of the current positions times `inverse`. A particle in no tet
 * names itself three times with inverse 0 (J reads 0: nothing to show).
 */
export function vertexTets(positions: ArrayLike<number>, tets: ArrayLike<number>): { others: Uint32Array; inverse: Float64Array } {
  const n = positions.length / 3;
  const others = new Uint32Array(3 * n);
  const inverse = new Float64Array(n);
  for (let i = 0; i < n; i++) others.fill(i, 3 * i, 3 * i + 3);
  const at = (i: number, k: number) => positions[3 * i + k];
  for (let t = 0; t < tets.length; t += 4) {
    for (let c = 0; c < 4; c++) {
      const a = tets[t + c];
      if (inverse[a] !== 0) continue;
      const o = [0, 1, 2, 3].filter((k) => k !== c).map((k) => tets[t + k]);
      const e = o.map((p) => [at(p, 0) - at(a, 0), at(p, 1) - at(a, 1), at(p, 2) - at(a, 2)]);
      const det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
      if (det === 0) continue;
      if (det < 0) [o[1], o[2]] = [o[2], o[1]];
      others.set(o, 3 * a);
      inverse[a] = 1 / Math.abs(det);
    }
  }
  return { others, inverse };
}

/** Six jelly colours (sRGB hex), one a cube in turn. */
export const FLAVOURS = [0x7ed957, 0xff5a6e, 0xffa53c, 0xa56bff, 0xffd84a, 0x4fc3f7] as const;
