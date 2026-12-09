// Quality metrics for the side-by-side NeDO-Web-Sim benchmark (STE-3774; scripts/nedo-bench.ts): one CPU
// implementation, fed the positions and velocities read back from either library, so both sides are judged by the
// same code. The metrics are the report's protocol (docs/FINDINGS.md 2026-12-08 NeDO-Web-Sim entries):
//
//   ball   no NaN, inverted tets (det ≤ 0), volume over rest, the centre's fall at 0.15 s over damped free fall,
//          touchdown against the analytic time, the deepest vertex surface under the plane, the most squashed
//          height, the first rebound, and the state at 2 s (centre, lowest surface, kinetic energy, fastest vertex).
//   cloth  no NaN, largest edge strain ever, the pinned corners' drift, the lowest vertex surface, edges piercing
//          triangles (examples/nedo-twist-scene.ts countCrossings) at 1 s and 2 s, and the state at 2 s (mean and
//          largest strain, centre of mass height, fastest vertex).
//
// "Surface" is the vertex less its contact radius: theirs is a 2 mm barrier on each vertex, ours a particle sphere, so
// the surface, not the vertex, is compared against the plane (the report's contact-offset rule). Masses for the
// centre of mass and energy are the meshes' own (area/3·ρ, volume/4·ρ), the same on both sides.
import { ballState, dampedDrop, MESH, RADIUS, TOUCHDOWN } from '../examples/nedo-web-sim-ball-scene.ts';
import { GRID, THEIRS as CLOTH } from '../examples/nedo-web-sim-cloth-scene.ts';
import { clothMasses } from '../examples/nedo-web-sim-meshes.ts';
import { countCrossings } from '../examples/nedo-twist-scene.ts';

const round = (v: number, digits = 4) => Number(v.toFixed(digits));

/** The ball's metrics, fed every step from rest (step 0) to the end of the timeline. */
export class BallTrack {
  private start: ReturnType<typeof ballState> | null = null;
  private restHeight = 0;
  private finite = true;
  private inverted = 0;
  private volume = [Infinity, -Infinity];
  private fall = Number.NaN;
  private touch = Number.NaN;
  private deepest = Infinity;
  private squash = Infinity;
  private bottomed = false;
  private comPeak = -Infinity;
  private lowPeak = -Infinity;
  private previousVy = 0;
  private previousCom = 0;
  private end: ReturnType<typeof ballState> | null = null;

  private readonly dt: number;

  constructor(dt: number) { this.dt = dt; }

  /** The state after `step` steps (0: at rest). */
  add(step: number, positions: ArrayLike<number>, velocities: ArrayLike<number>): void {
    const s = ballState(positions, velocities);
    if (!this.start) {
      this.start = s; this.restHeight = s.high - s.low; this.previousCom = s.com[1];
      return;
    }
    const t = step * this.dt;
    this.finite &&= s.finite;
    this.inverted = Math.max(this.inverted, s.inverted);
    this.volume = [Math.min(this.volume[0], s.volume), Math.max(this.volume[1], s.volume)];
    if (step === Math.round(0.15 / this.dt)) this.fall = (this.start.com[1] - s.com[1]) / dampedDrop(t);
    if (Number.isNaN(this.touch) && s.low <= RADIUS) this.touch = t;
    this.deepest = Math.min(this.deepest, s.low - RADIUS);
    if (!Number.isNaN(this.touch)) this.squash = Math.min(this.squash, (s.high - s.low) / this.restHeight);
    // The first rebound: once the centre has started back up, the peak before it starts down again
    const vy = s.com[1] - this.previousCom;
    if (!Number.isNaN(this.touch) && vy > 0) this.bottomed = true;
    if (this.bottomed && this.previousVy > 0 && vy <= 0 && this.comPeak === -Infinity) { this.comPeak = this.previousCom; this.lowPeak = s.low; }
    this.previousVy = vy; this.previousCom = s.com[1];
    this.end = s;
  }

  result() {
    const end = this.end!;
    return {
      finite: this.finite, 'inverted tets (most at once)': this.inverted, 'volume least / most': this.volume.map((v) => round(v)),
      'centre fall at 0.15 s over damped free fall': round(this.fall), 'touchdown s': round(this.touch), 'touchdown analytic s': round(TOUCHDOWN),
      'touchdown − analytic, steps': round((this.touch - TOUCHDOWN) / this.dt, 1),
      'deepest vertex surface under the plane mm': round(-1e3 * Math.min(0, this.deepest), 2), 'most squashed height / rest': round(this.squash, 3),
      'first rebound: centre peak m / lowest point then m': [round(this.comPeak), round(this.lowPeak)],
      'at 2 s: centre y m': round(end.com[1]), 'at 2 s: lowest vertex surface m': round(end.low - RADIUS, 5), 'at 2 s: kinetic J': round(end.kinetic, 6),
      'at 2 s: fastest m/s': round(end.speed), 'at 2 s: volume': round(end.volume),
    };
  }
}

/** The grid's edges, each once (every triangle side). */
export const CLOTH_EDGES: Uint32Array = (() => {
  const seen = new Set<number>();
  const out: number[] = [];
  const n = GRID.vertexCount;
  for (let t = 0; t < GRID.triangles.length; t += 3) {
    for (let c = 0; c < 3; c++) {
      const a = GRID.triangles[t + c], b = GRID.triangles[t + (c + 1) % 3];
      const key = Math.min(a, b) * n + Math.max(a, b);
      if (!seen.has(key)) { seen.add(key); out.push(Math.min(a, b), Math.max(a, b)); }
    }
  }
  return Uint32Array.from(out);
})();
const CLOTH_MASSES = clothMasses(GRID, CLOTH.density);
const CLOTH_MASS = CLOTH_MASSES.reduce((a, b) => a + b, 0);

/** The 10K cloth's state on read-back positions and velocities; `radius` is the side's vertex contact radius (m). */
export function clothMetrics(p: ArrayLike<number>, v: ArrayLike<number>, radius: number) {
  const rest = GRID.positions;
  let finite = true, low = Infinity, comY = 0, speed = 0;
  for (let i = 0; i < GRID.vertexCount; i++) {
    if (!Number.isFinite(p[3 * i] + p[3 * i + 1] + p[3 * i + 2])) finite = false;
    low = Math.min(low, p[3 * i + 1] - radius);
    comY += CLOTH_MASSES[i] * p[3 * i + 1];
    speed = Math.max(speed, Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]));
  }
  let maxStrain = 0, sum = 0;
  for (let e = 0; e < CLOTH_EDGES.length; e += 2) {
    const a = 3 * CLOTH_EDGES[e], b = 3 * CLOTH_EDGES[e + 1];
    const now = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    const was = Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2]);
    const s = now / was - 1;
    maxStrain = Math.max(maxStrain, s); sum += s;
  }
  let pinDrift = 0;
  for (const i of CLOTH.pins) pinDrift = Math.max(pinDrift, Math.hypot(p[3 * i] - rest[3 * i], p[3 * i + 1] - rest[3 * i + 1], p[3 * i + 2] - rest[3 * i + 2]));
  return { finite, maxStrain, meanStrain: sum / (CLOTH_EDGES.length / 2), pinDrift, low, comY: comY / CLOTH_MASS, speed };
}

/** The cloth's metrics, fed every few steps from the first read after rest to the end of the timeline (2 s). */
export class ClothTrack {
  private finite = true;
  private maxStrain = 0;
  private pinDrift = 0;
  private low = Infinity;
  private crossings: Record<string, number> = {};
  private end: ReturnType<typeof clothMetrics> | null = null;

  private readonly dt: number;
  private readonly radius: number;
  private readonly crossingSteps: readonly number[];

  constructor(dt: number, radius: number, crossingSteps: readonly number[]) { this.dt = dt; this.radius = radius; this.crossingSteps = crossingSteps; }

  add(step: number, positions: ArrayLike<number>, velocities: ArrayLike<number>): void {
    const s = clothMetrics(positions, velocities, this.radius);
    this.finite &&= s.finite; this.maxStrain = Math.max(this.maxStrain, s.maxStrain); this.pinDrift = Math.max(this.pinDrift, s.pinDrift); this.low = Math.min(this.low, s.low);
    if (this.crossingSteps.includes(step)) this.crossings[`${(step * this.dt).toFixed(0)} s`] = countCrossings(positions, CLOTH_EDGES, GRID.triangles);
    this.end = s;
  }

  result() {
    const end = this.end!;
    return {
      finite: this.finite, 'largest edge strain ever': round(this.maxStrain), 'pinned corners drift mm (most)': round(1e3 * this.pinDrift, 3),
      'lowest vertex surface m (under 0: into the plane)': round(this.low, 5), 'edges piercing triangles': this.crossings,
      'at 2 s: mean edge strain': round(end.meanStrain, 5), 'at 2 s: largest edge strain': round(end.maxStrain), 'at 2 s: centre of mass y m': round(end.comY),
      'at 2 s: fastest m/s': round(end.speed, 3),
    };
  }
}

/** The ball mesh's sizes, for the result header. */
export const BALL_SIZES = { vertices: MESH.vertexCount, tets: MESH.tetCount };
