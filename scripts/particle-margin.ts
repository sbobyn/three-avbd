// The particle contact margin (STE-3723, WorldOptions.particleMarginFraction): what it changes besides the
// tablecloth's props (scripts/one-prop.ts `fraction`, `fmech` and `fscene`). Each part runs with the option off
// and at each fraction:
//
//   rest:   a 32 × 32 sheet (1 cm particles, 2 cm apart, 2e4 N/m) dropped 2 cm onto a fixed box and draped
//           over a fixed sphere, 3 s at dt 1/120: in the last second, the fastest and RMS particle speed (jitter),
//           how deep the particles rest (the overlap past touching), the deepest, and centres through the surface.
//   sweep:  the speculative test's box (tests-gpu/speculative-particles.gpu.test.ts) swept through a hanging sheet
//           at 6 and 12 m/s, dt 1/60, with s = v·dt: particles crossed and the deepest past touching.
//   crowds: the garment crowd test's run (16 figures, 2 s read every step) and the cape crowd test's (16 walking,
//           4 s; and 4 figures walking and running for 2 s with the page's s), with their bounds' measures.
//
// Bounds stated before running: with the option on, particles at rest move no faster than without (fastest and
// RMS within 10% or 1 mm/s), none passes through a surface, no speculative sweep crosses more than without, and the
// crowds keep their tests' bounds (depth measured from the option's own resting contact, which is closer).
//
// Run: node --experimental-transform-types --no-warnings scripts/particle-margin.ts [rest,sweep,crowds] [--fractions 0.1,0.05,0.02] [--json <file>]
import { writeFileSync } from 'node:fs';
import { Quaternion, Vector3 } from 'three/webgpu';
import { buildCrowd, CAPE, CAPE_PARTICLES, type CapeCrowd, gaitAt, GAITS, PROPS, worldOptions as capeWorld } from '../examples/cape-crowd-scene.ts';
import { buildGarmentCrowd, GARMENT, worldOptions as garmentWorld } from '../examples/garment-crowd-scene.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { check as garmentCheck, pinLocals, worstStart as garmentStart } from '../tests-gpu/garment-crowd-check.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const fractionsAt = args.indexOf('--fractions');
const FRACTIONS = (fractionsAt >= 0 ? args.splice(fractionsAt, 2)[1] : '0.1,0.05,0.02').split(',').map(Number);
const parts = (args[0] ?? 'rest,sweep,crowds').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
const MARGIN = 0.01;
const mm = (m: number) => `${(1000 * m).toFixed(2)} mm`;
const option = (f: number | undefined) => (f === undefined ? {} : { particleMarginFraction: f });
/** The margin a particle of radius r rests at against a rigid body. */
const marginOf = (f: number | undefined, r: number) => (f === undefined ? MARGIN : Math.min(MARGIN, f * r));
const out: Record<string, unknown[]> = { rest: [], sweep: [], crowds: [] };

// --- rest ----------------------------------------------------------------------------------------------------
const N = 32;
const R = 0.01;
const SPACING = 0.02;
async function rest(fraction: number | undefined, surface: 'box' | 'sphere') {
  const dt = 1 / 120;
  const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: N * N, dt, ...option(fraction) });
  try {
    const SPHERE = 0.2;
    if (surface === 'box') world.addBox({ size: [2, 0.2, 2], position: [0, -0.1, 0], fixed: true, friction: 0.4 });
    else {
      world.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true, friction: 0.4 });
      world.addSphere({ radius: SPHERE, position: [0, 0.4, 0], fixed: true, friction: 0.4 });
    }
    const y0 = surface === 'box' ? R + 0.02 : 0.4 + SPHERE + R + 0.02;
    const positions: number[] = [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) positions.push((i - (N - 1) / 2) * SPACING, y0, (j - (N - 1) / 2) * SPACING);
    const set = world.addParticles({ positions, mass: SPACING * SPACING * 0.2, radius: R, friction: 0.4 })!;
    const pairs: number[] = [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1]]) {
      const [k, l] = [i + di, j + dj];
      if (k >= 0 && k < N && l < N) pairs.push(j * N + i, l * N + k);
    }
    world.addDistanceConstraints(set, pairs, { stiffness: 2e4 });
    // Surface distance of a particle centre: above the box's top, or from the sphere (and the floor under it)
    const gap = (p: ArrayLike<number>, i: number) => {
      const [x, y, z] = [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
      return surface === 'box' ? y : Math.min(Math.hypot(x, y - 0.4, z) - SPHERE, y);
    };
    let fastest = 0;
    let sq = 0;
    let n = 0;
    let deepest = -Infinity;
    let restSum = 0;
    let restN = 0;
    let through = 0;
    let bad = 0;
    const steps = Math.round(3 / dt);
    for (let k = 1; k <= steps; k++) {
      world.step();
      if (k <= steps - Math.round(1 / dt)) continue;
      await world.read();
      const p = set.positions;
      const v = set.velocities;
      for (let i = 0; i < N * N; i++) {
        const s = Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
        if (!Number.isFinite(s + p[3 * i] + p[3 * i + 1] + p[3 * i + 2])) bad++;
        fastest = Math.max(fastest, s);
        sq += s * s;
        n++;
        const g = gap(p, i);
        // Touching particles (within 2 mm of touching): how far past touching they rest
        if (g < R + 0.002) {
          deepest = Math.max(deepest, R - g);
          restSum += R - g;
          restN++;
        }
        if (g < 0) through++;
      }
    }
    if (world.error) throw world.error;
    return { fraction: fraction ?? null, surface, fastest, rms: Math.sqrt(sq / n), restingOverlap: restSum / Math.max(1, restN), touching: restN / Math.round(1 / dt), deepest, through, bad, margin: marginOf(fraction, R) };
  } finally {
    world.destroy();
  }
}
if (parts.includes('rest')) {
  for (const surface of ['box', 'sphere'] as const) {
    for (const fraction of [undefined, ...FRACTIONS]) {
      const r = await rest(fraction, surface);
      out.rest.push(r);
      console.log(`rest on ${surface}, fraction ${fraction ?? 'off'} (margin ${mm(r.margin)}): last second fastest ${(1000 * r.fastest).toFixed(2)} mm/s, RMS ${(1000 * r.rms).toFixed(3)} mm/s; touching particles rest ${mm(r.restingOverlap)} past touching (${r.touching.toFixed(0)} a step), deepest ${mm(r.deepest)}; centres through ${r.through}; non-finite ${r.bad}`);
    }
  }
}

// --- sweep ---------------------------------------------------------------------------------------------------
const SN = 21;
const RC = 0.04;
const BOX_HALF_X = 0.35;
const Y0 = 1.0;
async function sweep(fraction: number | undefined, v: number, dt: number, phase: number) {
  const s = v * dt;
  const world = await World.create({ device: gpu, maxBodies: 8, maxParticles: SN * SN, maxTargets: 2, dt, particleContactDistance: s, ...option(fraction) });
  try {
    const positions: number[] = [];
    for (let j = 0; j < SN; j++) for (let i = 0; i < SN; i++) positions.push(-0.2 + i * SPACING, 1.2 - j * SPACING, 0);
    const set = world.addParticles({ positions, mass: SPACING * SPACING, radius: R, friction: 0.4 })!;
    const pairs = (di: number, dj: number) => {
      const o: [number, number][] = [];
      for (let j = 0; j < SN; j++) for (let i = 0; i < SN; i++) {
        const [k, l] = [i + di, j + dj];
        if (k >= 0 && k < SN && l < SN) o.push([j * SN + i, l * SN + k]);
      }
      return o;
    };
    world.addDistanceConstraints(set, [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], { stiffness: 2e4 });
    world.addDistanceConstraints(set, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: 2e3 });
    const hook = world.addTarget({ position: [0, 0, 0] })!;
    world.attach(set, Array.from({ length: SN }, (_, i) => i), hook, { stiffness: 'pin' });
    const z0 = -0.25 - phase * v * dt;
    const proxy = world.addBox({ size: [2 * BOX_HALF_X, 2 * RC, 2 * RC], position: [0, Y0, z0], fixed: true })!;
    for (let k = 0; k < Math.round(0.5 / dt); k++) world.update(dt);
    const gapOf = (p: ArrayLike<number>, i: number, z: number) => {
      const q = [Math.abs(p[3 * i]) - BOX_HALF_X, Math.abs(p[3 * i + 1] - Y0) - RC, Math.abs(p[3 * i + 2] - z) - RC];
      return { gap: Math.hypot(Math.max(q[0], 0), Math.max(q[1], 0), Math.max(q[2], 0)) + Math.min(Math.max(...q), 0), middle: Math.abs(p[3 * i]) < BOX_HALF_X && Math.abs(p[3 * i + 1] - Y0) < RC / 2 };
    };
    const n = Math.ceil((0.1 - z0) / (v * dt));
    const crossed = new Set<number>();
    let depth = -Infinity;
    let before: Float32Array | null = null;
    let zBefore = z0;
    for (let k = 1; k <= n + 10; k++) {
      const z = z0 + v * dt * Math.min(k, n);
      proxy.moveTo([0, Y0, z]);
      world.update(dt);
      await world.read();
      const p = set.positions;
      for (let i = SN; i < SN * SN; i++) {
        const now = gapOf(p, i, z);
        if (k <= n) depth = Math.max(depth, R - now.gap);
        if (before && now.middle && gapOf(before, i, zBefore).middle && before[3 * i + 2] > zBefore && p[3 * i + 2] < z) crossed.add(i);
      }
      before = p;
      zBefore = z;
    }
    if (world.error) throw world.error;
    return { crossed: crossed.size, depth };
  } finally {
    world.destroy();
  }
}
if (parts.includes('sweep')) {
  for (const v of [6, 12]) {
    for (const fraction of [undefined, ...FRACTIONS]) {
      let crossed = 0;
      let depth = -Infinity;
      for (const phase of [0, 0.25, 0.5, 0.75]) {
        const r = await sweep(fraction, v, 1 / 60, phase);
        crossed = Math.max(crossed, r.crossed);
        depth = Math.max(depth, r.depth);
      }
      out.sweep.push({ fraction: fraction ?? null, v, crossed, depth, margin: marginOf(fraction, R) });
      console.log(`sweep box at ${v} m/s, dt 1/60, s ${(v / 60).toFixed(3)} m, fraction ${fraction ?? 'off'}: worst of 4 phases ${crossed} crossed, deepest past touching ${mm(depth)} (margin ${mm(marginOf(fraction, R))})`);
    }
  }
}

// --- crowds --------------------------------------------------------------------------------------------------
interface Shape { a: number[]; b: number[]; r: number }
function shapeOf(body: Body): Shape {
  const p = body.position;
  const r = body.size[0] / 2;
  if (body.shape === 'sphere') return { a: [...p], b: [...p], r };
  const h = body.size[1] / 2 - r;
  const axis = new Vector3(0, h, 0).applyQuaternion(new Quaternion(...body.rotation));
  return { a: [p[0] - axis.x, p[1] - axis.y, p[2] - axis.z], b: [p[0] + axis.x, p[1] + axis.y, p[2] + axis.z], r };
}
function segmentDistance(q: ArrayLike<number>, s: Shape): number {
  const d = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
  const l2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((q[0] - s.a[0]) * d[0] + (q[1] - s.a[1]) * d[1] + (q[2] - s.a[2]) * d[2]) / l2)) : 0;
  return Math.hypot(q[0] - s.a[0] - t * d[0], q[1] - s.a[1] - t * d[1], q[2] - s.a[2] - t * d[2]);
}
/** The cape crowd test's measures (tests-gpu/cape-crowd.gpu.test.ts check): depth past the default resting contact (r − 1 cm), inside, stretch. */
function capeCheck(crowd: CapeCrowd, worst: { depth: number; inside: number; stretch: number; lowestCape: number; lowestProp: number; bad: number }) {
  const restAt = CAPE.radius - MARGIN;
  const shapes = crowd.figures.flatMap((f) => f.binding.proxies.map(shapeOf));
  const { nx, ny, spacing } = CAPE;
  for (const f of crowd.figures) {
    const p = f.cape.positions;
    for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i])) worst.bad++;
    for (let i = 0; i < CAPE_PARTICLES; i++) {
      const q = p.subarray(3 * i, 3 * i + 3);
      worst.lowestCape = Math.min(worst.lowestCape, q[1] - restAt);
      if (i < nx) continue;
      for (const s of shapes) {
        if (Math.abs(q[0] - s.a[0]) > 1.2 || Math.abs(q[2] - s.a[2]) > 1.2) continue;
        const d = segmentDistance(q, s);
        worst.depth = Math.max(worst.depth, s.r + restAt - d);
        if (d < s.r) worst.inside++;
      }
    }
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) for (const [k, l] of [[i + 1, j], [i, j + 1]]) {
      if (k >= nx || l >= ny) continue;
      const a = 3 * (j * nx + i);
      const b = 3 * (l * nx + k);
      worst.stretch = Math.max(worst.stretch, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / spacing - 1);
    }
  }
  for (const body of crowd.props) worst.lowestProp = Math.min(worst.lowestProp, body.position[1]);
}
async function cape(fraction: number | undefined, count: number, pace: number, frames: number, every: number) {
  const gait = pace === 0 ? GAITS.walk : gaitAt(pace);
  const world = await World.create({ device: gpu, ...capeWorld(count, gait), ...option(fraction) });
  try {
    const crowd = buildCrowd(world, count, gait);
    const start = crowd.props.map((b) => [...b.position]);
    const worst = { depth: -Infinity, inside: 0, stretch: 0, lowestCape: Infinity, lowestProp: Infinity, bad: 0 };
    for (let frame = 1; frame <= frames; frame++) {
      crowd.frame(frame / 60);
      world.update(1 / 60);
      if (frame % every) continue;
      await world.read();
      capeCheck(crowd, worst);
    }
    if (world.error) throw world.error;
    const moved = crowd.props.map((b, k) => Math.hypot(b.position[0] - start[k][0], b.position[2] - start[k][2])).sort((a, b) => a - b);
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    // Past the option's own resting contact: its rest is (MARGIN − margin) farther out
    const shift = MARGIN - marginOf(fraction, CAPE.radius);
    return { ...worst, depthOwnRest: worst.depth + shift, pushedMedian: moved[moved.length >> 1], overflowSteps, heldSteps };
  } finally {
    world.destroy();
  }
}
async function garment(fraction: number | undefined) {
  const count = 16;
  const world = await World.create({ device: gpu, ...garmentWorld(count), ...option(fraction) });
  try {
    const crowd = buildGarmentCrowd(world, count);
    const pins = pinLocals(crowd);
    const worst = { first: garmentStart(), after: garmentStart() };
    for (let s = 1; s <= 240; s++) {
      crowd.frame(s / 120);
      world.update(1 / 120);
      await world.read();
      garmentCheck(crowd, pins, s <= 120 ? worst.first : worst.after);
    }
    if (world.error) throw world.error;
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    const shift = MARGIN - marginOf(fraction, GARMENT.thickness);
    return { first: { ...worst.first, depthOwnRest: worst.first.depth + shift }, after: { ...worst.after, depthOwnRest: worst.after.depth + shift }, overflowSteps, heldSteps };
  } finally {
    world.destroy();
  }
}
if (parts.includes('crowds')) {
  for (const fraction of [undefined, ...FRACTIONS]) {
    const g = await garment(fraction);
    out.crowds.push({ scene: 'garment 16, 2 s', fraction: fraction ?? null, ...g });
    const line = (w: typeof g.first) => `strain capes ${(100 * w.capeStrain).toFixed(2)}%, skirts ${(100 * w.skirtStrain).toFixed(2)}%, pins ${w.pin.toExponential(1)} m, deepest ${mm(w.depth)} past the default rest (${mm(w.depthOwnRest)} past its own), inside ${w.inside}, lowest ${w.lowest.toFixed(3)} m, non-finite ${w.bad}`;
    console.log(`garment crowd 16, fraction ${fraction ?? 'off'}: first second ${line(g.first)}; after ${line(g.after)}; overflow ${g.overflowSteps}/${g.heldSteps} (bounds: capes 2.7%/2.5%, skirts 2.0%/2.6%, pins 1e-6, inside 0, deepest < 5 mm, lowest > −0.02)`);
    const c = await cape(fraction, 16, 0, 240, 5);
    out.crowds.push({ scene: 'cape 16 walking, 4 s', fraction: fraction ?? null, ...c });
    console.log(`cape crowd 16 walking 4 s, fraction ${fraction ?? 'off'}: deepest ${mm(c.depth)} past the default rest (${mm(c.depthOwnRest)} past its own), inside ${c.inside}, stretch ${(100 * c.stretch).toFixed(1)}%, lowest cape ${c.lowestCape.toFixed(3)} m, lowest prop ${c.lowestProp.toFixed(3)} m (bound > ${(Math.min(PROPS.ball, PROPS.crate / 2) - MARGIN - 0.02).toFixed(3)}), props pushed ${c.pushedMedian.toFixed(2)} m median, non-finite ${c.bad}, overflow ${c.overflowSteps}/${c.heldSteps} (bounds: < 5 mm, 0, < 10%, > −0.02, > 0.5 m)`);
    for (const pace of [0, 1]) {
      const r = await cape(fraction, 4, pace, 120, 2);
      out.crowds.push({ scene: `cape 4 at pace ${pace}, 2 s, with s`, fraction: fraction ?? null, ...r });
      console.log(`cape crowd 4 at pace ${pace} (${pace ? 'run' : 'walk'}) 2 s with s, fraction ${fraction ?? 'off'}: deepest ${mm(r.depth)} past the default rest (${mm(r.depthOwnRest)} past its own), inside ${r.inside}, stretch ${(100 * r.stretch).toFixed(1)}% (bounds: < ${pace ? 10 : 5} mm, 0)`);
    }
  }
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/particle-margin.ts', started: new Date().toISOString(), adapter, parts, fractions: FRACTIONS, ...out }, null, 1));
