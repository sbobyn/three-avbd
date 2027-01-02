// STE-3334. Device-free observations and verdicts. Criteria are frozen in docs/STABILITY.md.
import { axes, pairDepth } from '../src/comparison/contact-quality.ts';
import { FINAL_WINDOW, SETTLED_MAX_SPEED } from '../src/comparison/final-window.ts';
import { FLOOR_TARGET, STATE_SIZE } from '../src/comparison/quality.ts';
import type { Result } from '../src/comparison/run.ts';
import { makeScene, type Scene } from '../src/comparison/scenes.ts';
import { JOINT_ANCHOR_MAX } from './qualification-core.ts';

export const STEPS = 600;
export const RATIOS = [1, 10, 100, 1000] as const;
export const RATES = [60, 120, 240] as const;
export const SHAPES = ['sphere', 'box', 'capsule'] as const;
export const SPEEDS = [50, 100, 200] as const;
export const PHASES = [0.1, 0.5, 0.9] as const;
export const FLIGHT_STEPS = 12;
export const SECONDS = 8;
export const ARM = 2, SIDE = 0.2, ANGLE = 5 * Math.PI / 180, G = 9.81;
export const PIVOT = [0, 4, 0] as const;
export const ARM_X = ARM * Math.sin(ANGLE), ARM_Y = ARM * Math.cos(ANGLE);
export const PERIOD = 2 * Math.PI * Math.sqrt((ARM ** 2 + SIDE ** 2 / 6) / (G * ARM))
  * (1 + ANGLE ** 2 / 16 + 11 * ANGLE ** 4 / 3072);
export const APEX = 2 * 0.7 ** 2;

export const LIMITS = {
  outsideFloor: 0, floorFraction: FLOOR_TARGET, pairFraction: FLOOR_TARGET, finalSpeed: SETTLED_MAX_SPEED,
  driftFraction: FLOOR_TARGET, sideways: 0.05, top: 0.15, jointGap: 0.01, tip: 0.2,
  crossed: 0, missed: 0, depth: 0.012, shortfall: 0.002, outward: 0.5,
  restError: 0.002, missingApex: 0, apexError: 0.05, missingCrossings: 0, periodError: 0.01, anchorError: 0.01, amplitudeLoss: 0.5,
  restSpread: 0.001, apexSpread: 0.02, periodSpread: 0.005,
} as const;

type Metric = keyof typeof LIMITS;
type Metrics = Partial<Record<Metric, number | null>>;

/** Only the keys required by the row are present. Null means the observer could not decide. */
export function judge<T extends Metrics>(metrics: T) {
  const failed: Metric[] = [], unknown: Metric[] = [];
  const keys = Object.keys(metrics) as Metric[];
  if (!keys.length) throw new Error('A stability row needs at least one measurement');
  for (const key of keys) {
    if (!Object.hasOwn(LIMITS, key)) throw new Error('Unknown stability metric ' + key);
    const x = metrics[key];
    if (x == null) unknown.push(key);
    else if (!Number.isFinite(x) || (key === 'outward' ? x >= LIMITS[key] : x > LIMITS[key])) failed.push(key);
  }
  const verdict = failed.length ? 'fail' : unknown.length ? 'unknown' : 'pass';
  return { verdict, failed, unknown, metrics };
}

export type LoadScene = 'stack-heavy' | 'chain-heavy' | 'rest-grid-100' | 'sphere-pile-hcp-100';

/** The chain links weigh 0.04 kg each. Set a ratio, not a mass in kg. */
export function loadScene(name: LoadScene, ratio: number): Scene {
  const s = makeScene(name);
  if (!name.endsWith('-heavy') || ratio === 1000) return s; // preserve the authored endpoints exactly
  const last = s.bodies.at(-1)!;
  const mass = s.bodies.at(-2)!.mass * ratio;
  const load = { ...last, mass, inertia: last.inertia.map(i => i * (mass / last.mass)) };
  return { ...s, bodies: [...s.bodies.slice(0, -1), load] };
}

type Samples = Result['qualitySamples'];
export function depthWitness(scene: Scene, samples: Samples, margin: number) {
  let peak: Samples[number] | undefined;
  for (const sample of samples) {
    if ((sample.contacts?.maxRelativeDepth ?? 0) > (peak?.contacts?.maxRelativeDepth ?? 0)) peak = sample;
  }
  const pair = peak?.contacts?.worstRelativePair;
  if (!peak?.contacts || !pair) return null;
  const bodies = pair.map(i => scene.bodies[i]);
  const scale = Math.min(...bodies[0].size, ...bodies[1].size);
  const depth = peak.contacts.maxRelativeDepth * scale;
  return { step: peak.step, pair, shapes: bodies.map(b => b.shape), scale, depth, fraction: depth / scale,
    margin, excess: depth - margin, absolutePairAtStep: peak.contacts.worstPair };
}

export type Witness = NonNullable<ReturnType<typeof depthWitness>>;

/** Re-evaluate A's limiting pair on B's same step. B's own limiting pair may be different. */
export function matchedDepth(scene: Scene, state: Float64Array, a: Witness) {
  const pose = (i: number) => {
    const o = i * STATE_SIZE;
    return { body: scene.bodies[i], p: Array.from(state.slice(o, o + 3)), q: Array.from(state.slice(o + 3, o + 7)) };
  };
  const depth = pairDepth(pose(a.pair[0]), pose(a.pair[1]));
  return { step: a.step, pair: a.pair, depthA: a.depth, depthB: depth, reduction: a.depth - depth };
}

export function loadWindow(scene: Scene, samples: Samples, margin: number) {
  if (samples.length < FINAL_WINDOW) throw new Error('Incomplete speed window');
  const chain = scene.name === 'chain-heavy';
  const common = {
    outsideFloor: Math.max(...samples.map(s => s.quality.outsideFloorBodies)),
    floorFraction: Math.max(...samples.map(s => s.quality.maxRelativeFloorPenetration)),
    finalSpeed: Math.max(...samples.slice(-FINAL_WINDOW).map(s => s.quality.maxSpeed)),
  };
  const metrics = chain ? common : { ...common, pairFraction: samples.every(s => s.contacts)
    ? Math.max(...samples.map(s => s.contacts!.maxRelativeDepth)) : null };
  return { ...judge(metrics), witness: chain ? null : depthWitness(scene, samples, margin) };
}

export class LoadTrace {
  sideways = 0;
  top = 0;
  tip = 0;
  add(scene: Scene, state: Float64Array) {
    const last = scene.bodies.length - 1;
    const delta = (i: number, k: number) => state[i * STATE_SIZE + k] - scene.bodies[i].position[k];
    if (scene.name === 'stack-heavy') {
      for (let i = 1; i <= last; i++) this.sideways = Math.max(this.sideways, Math.hypot(delta(i, 0), delta(i, 1)));
      this.top = Math.max(this.top, Math.abs(delta(last, 2)));
    } else if (scene.name === 'chain-heavy') {
      this.tip = Math.max(this.tip, Math.hypot(delta(last, 0), delta(last, 1), delta(last, 2)));
    }
  }
  summary(scene: Scene, r: Result, margin: number) {
    if (r.status !== 'completed' || !r.replayMatches || r.qualitySamples.length !== STEPS) {
      throw new Error(r.error ?? 'Incomplete or divergent load replay');
    }
    const samples = r.qualitySamples;
    const full = loadWindow(scene, samples, margin);
    let other: Metrics = {};
    if (scene.name === 'stack-heavy') other = { sideways: this.sideways, top: this.top };
    if (scene.name === 'chain-heavy') other = { jointGap: r.physical?.maxJointError ?? null, tip: this.tip };
    if (scene.name === 'rest-grid-100') other = { driftFraction: r.measuredMaxRelativeDrift ?? null };
    return {
      ...judge({ ...full.metrics, ...other }), witness: full.witness,
      ...(scene.name === 'chain-heavy' ? { s1JointGuard: r.physical ? r.physical.maxJointError <= JOINT_ANCHOR_MAX : null } : {}),
      ...(scene.name === 'sphere-pile-hcp-100' ? { first120: loadWindow(scene, samples.slice(0, 120), margin) } : {}),
    };
  }
}

export interface Pose { position: readonly number[]; rotation: readonly number[]; velocity: readonly number[] }
export type Shape = typeof SHAPES[number];

export class WallTrace {
  crossed = false;
  impactGap: number | null = null;
  minGap = Infinity;
  outward = 0;
  add(body: Pose, shape: Shape, speed: number) {
    const basis = axes(body.rotation);
    const extent = shape === 'box' ? 0.05 * basis.reduce((sum, axis) => sum + Math.abs(axis[0]), 0)
      : shape === 'capsule' ? 0.05 + 0.1 * Math.abs(basis[1][0]) : 0.05;
    const gap = body.position[0] - extent - 0.01;
    this.crossed ||= body.position[0] < 0;
    this.minGap = Math.min(this.minGap, gap);
    if (this.impactGap === null && body.velocity[0] > -speed / 2) this.impactGap = gap;
    this.outward = Math.max(this.outward, body.velocity[0]);
  }
  summary() {
    return judge({ crossed: Number(this.crossed), missed: Number(this.impactGap === null),
      depth: Math.max(0, -this.minGap), shortfall: this.impactGap === null ? null : this.impactGap + 0.01,
      outward: this.outward });
  }
}

export class RateTrace {
  readonly crossings: number[] = [];
  private n = 0;
  private prevX = ARM_X;
  private prevV = 0;
  private apex: number | null = null;
  private peaked = false;
  private restSum = 0;
  private restError = 0;
  private finalSpeed = 0;
  private amplitude = 0;
  private anchorError = 0;

  add(hz: number, rest: Pose, ball: Pose, bob: Pose) {
    const x = bob.position[0];
    if (this.prevX > 0 && x <= 0) this.crossings.push((this.n + this.prevX / (this.prevX - x)) / hz);
    this.prevX = x;
    const basis = axes(bob.rotation);
    const delta = PIVOT.map((v, i) => bob.position[i] - ARM_X * basis[0][i] + ARM_Y * basis[1][i] - v);
    this.anchorError = Math.max(this.anchorError, Math.hypot(...delta));
    const v = ball.velocity[1];
    if (!this.peaked) {
      const h = ball.position[1] - 0.5;
      if (this.apex === null && this.prevV < 0 && v > 0) this.apex = h;
      if (this.apex !== null) {
        this.apex = Math.max(this.apex, h);
        if (v < 0) this.peaked = true;
      }
    }
    // Contact can hold the ball at zero for a step between the approach and restitution.
    if (v !== 0) this.prevV = v;
    if (this.n >= (SECONDS - 3) * hz) this.amplitude = Math.max(this.amplitude, Math.abs(x));
    if (this.n >= (SECONDS - 1) * hz) {
      this.restSum += rest.position[1];
      this.restError = Math.max(this.restError, Math.abs(rest.position[1] - 0.49));
      this.finalSpeed = Math.max(this.finalSpeed, Math.hypot(...rest.velocity));
    }
    this.n++;
  }

  summary(hz: number) {
    if (this.n !== SECONDS * hz) throw new Error('Incomplete step-size trial');
    const period = this.crossings.length >= 3 ? (this.crossings[2] - this.crossings[0]) / 2 : null;
    const apex = this.peaked ? this.apex : null;
    return { hz, meanHeight: this.restSum / hz, apex, period, crossings: this.crossings.slice(0, 3),
      ...judge({ restError: this.restError, finalSpeed: this.finalSpeed, anchorError: this.anchorError,
        missingApex: Number(apex === null), missingCrossings: Math.max(0, 3 - this.crossings.length),
        amplitudeLoss: 1 - this.amplitude / ARM_X, apexError: apex === null ? null : Math.abs(apex / APEX - 1),
        periodError: period === null ? null : Math.abs(period / PERIOD - 1) }) };
  }
}

type RateReading = Pick<ReturnType<RateTrace['summary']>, 'hz' | 'apex' | 'period' | 'meanHeight'>;
export function spreads(rows: RateReading[]) {
  const complete = rows.length === RATES.length && RATES.every(hz => rows.some(row => row.hz === hz));
  const range = (values: (number | null)[], ref: number) =>
    complete && values.every((x): x is number => x !== null) ? (Math.max(...values) - Math.min(...values)) / ref : null;
  return judge({ restSpread: range(rows.map(r => r.meanHeight), 1), apexSpread: range(rows.map(r => r.apex), APEX),
    periodSpread: range(rows.map(r => r.period), PERIOD) });
}
