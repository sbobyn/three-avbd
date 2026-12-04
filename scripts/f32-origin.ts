// f32 position precision away from the origin (2026-12-04): each case run with every position offset by
// (d, d, d) for d ∈ {0, 1, 10, 100, 1000} m, its measures compared with the same case at d = 0. M4 Max only;
// nothing here is a claim for an M1 or a GTX 1080. Bounds are not gates here: the script reports where a
// measure departs from its 0 m value by more than 1% and by more than 10% (docs/FINDINGS.md).
//
//   cantilever  the cloth worker's strip (scripts/cloth-bending.ts): 2 particles wide at 5 cm, 0.1 kg/m², hard edges,
//               the first two columns pinned, L 0.3 m, bending k 1 N·m, GPU defaults, 100 iterations, 30 s; tip droop
//               against the exact linear droop of the same elements (dense f64 solve).
//   sheet       a 1 m cloth (21 × 21 at 5 cm) hanging from its top row, distance elements only (2e4 N/m), 0.1 kg/m²,
//               10 iterations, 10 s: sag (bottom row's mean drop below its rest) and mean edge stretch.
//   chain       12 boxes (0.1 × 0.3 × 0.1 m) joined end to end by ball joints (hard rows), the first to a world anchor,
//               released 10° from hanging (a horizontal release is chaotic), 4 s: the end's offset at 2 s and 4 s and the
//               largest anchor gap (stretch).
//               (The end's offset is its distance from the 0 m run's end at the same time, per metre of chain.)
//   stack       10 unit boxes stacked on a fixed floor, 10 s: the top box's horizontal drift and drop, and over the last
//               second (jitter) the boxes' mean and peak speed and peak-to-peak position wander (mean and worst box).
//   slide       a box on a 10° slope with friction 0.15 (it slides at 0.25 m/s²), 3 s: distance slid.
//   pendulum    a 0.2 m box 2 m below a world anchor (ball joint), released at 5°, 20 s: period and amplitude decay.
//   roll        a 0.5 m sphere rolling at 0.1 m/s on a fixed floor, 5 s: distance rolled.
//   sleep       64 boxes dropped in a 4 × 4 × 4 lattice onto a floor with sleep on: the step at which all are asleep,
//               then the most bodies awake at once over 10 s more (does the pile wake on its own).
//
// `--variant <name>` passes `positionPrecision: <name>` to the solver (cantilever) and World (the rest); with
// 'compensated' the cantilever's droop is read as pos + lo. `--f32-rest` builds the cantilever from positions
// rounded to f32 (a hypothesis ruled out, docs/FINDINGS.md). The other cases read World positions (f32: 61 µm
// resolution at 1,000 m).
// Run: node --experimental-transform-types --no-warnings scripts/f32-origin.ts [cases] [--variant v] [--f32-rest] [--offsets 0,1,10,100,1000] [--json file]
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import { B_INERTIAL_POS, B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import type { Body, Quat, Vec3 } from '../src/lib/index.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const flag = (name: string) => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const jsonPath = flag('--json');
const variant = flag('--variant');
const f32Rest = args.includes('--f32-rest') && args.splice(args.indexOf('--f32-rest'), 1).length > 0;
const offsets = (flag('--offsets') ?? '0,1,10,100,1000').split(',').map(Number);
const cases = (args[0] ?? 'cantilever,sheet,chain,stack,slide,pendulum,roll,sleep').split(',');
const extra = (variant ? { positionPrecision: variant } : {}) as Record<string, unknown>;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}; variant ${variant ?? 'default'}`);

type Measures = Record<string, number>;
const out: Record<string, unknown> = { script: 'scripts/f32-origin.ts', started: new Date().toISOString(), adapter, variant: variant ?? 'default', offsets };
const add = (a: Vec3, d: number): Vec3 => [a[0] + d, a[1] + d, a[2] + d];
const world = (options: Partial<WorldOptions> = {}) => World.create({ device: gpu, maxBodies: 128, ...options, ...extra } as WorldOptions);
const axisAngle = (a: Vec3, t: number): Quat => {
  const l = Math.hypot(...a), s = Math.sin(t / 2) / l;
  return [a[0] * s, a[1] * s, a[2] * s, Math.cos(t / 2)];
};

// ---------------------------------------------------------------- cantilever (scripts/cloth-bending.ts)

const RHO = 0.1;
const S = 0.05;
function triangulate(ref: Solver, grid: Particle[][], k: number): void {
  const tris: [Particle, Particle, Particle][] = [];
  for (let i = 0; i + 1 < grid.length; i++) for (let j = 0; j + 1 < grid[i].length; j++) {
    tris.push([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1]], [grid[i][j], grid[i + 1][j + 1], grid[i][j + 1]]);
  }
  const ids = new Map(ref.bodies.map((b, i) => [b, i]));
  const edges = new Map<string, { a: Particle; b: Particle; opposite: Particle[] }>();
  for (const t of tris) for (let e = 0; e < 3; e++) {
    const [a, b, o] = [t[e], t[(e + 1) % 3], t[(e + 2) % 3]];
    const key = [ids.get(a)!, ids.get(b)!].sort((x, y) => x - y).join(',');
    const edge = edges.get(key) ?? { a, b, opposite: [] };
    edge.opposite.push(o);
    edges.set(key, edge);
  }
  const dist = (a: Particle, b: Particle) => Math.hypot(a.positionLin[0] - b.positionLin[0], a.positionLin[1] - b.positionLin[1], a.positionLin[2] - b.positionLin[2]);
  for (const { a, b } of edges.values()) if (a.mass > 0 || b.mass > 0) new DistanceConstraint(ref, a, b, [0, 0, 0], [0, 0, 0], Infinity, dist(a, b));
  for (const { a, b, opposite } of edges.values()) if (opposite.length === 2) new QuadraticBending(ref, a, b, opposite[0], opposite[1], k);
}
/** H w = m g over the free particles (exact linear droop of the same elements; f64 dense Cholesky). */
function linearDroop(count: number, mass: ArrayLike<number>, g: number, elements: { ids: ArrayLike<number>; K: ArrayLike<number>; c: number; k: number }[]): Float64Array {
  const dof = new Int32Array(count).fill(-1);
  let n = 0;
  for (let i = 0; i < count; i++) if (mass[i] > 0) dof[i] = n++;
  const H = new Float64Array(n * n);
  for (const e of elements) for (let a = 0; a < 4; a++) {
    const r = dof[e.ids[a]];
    if (r >= 0) for (let b = 0; b < 4; b++) { const q = dof[e.ids[b]]; if (q >= 0) H[r * n + q] += e.k * e.c * e.K[a] * e.K[b]; }
  }
  const f = new Float64Array(n);
  for (let i = 0; i < count; i++) if (dof[i] >= 0) f[dof[i]] = mass[i] * g;
  for (let j = 0; j < n; j++) {
    let d = H[j * n + j];
    for (let k = 0; k < j; k++) d -= H[j * n + k] ** 2;
    const l = Math.sqrt(d);
    H[j * n + j] = l;
    for (let i = j + 1; i < n; i++) { let v = H[i * n + j]; for (let k = 0; k < j; k++) v -= H[i * n + k] * H[j * n + k]; H[i * n + j] = v / l; }
  }
  for (let i = 0; i < n; i++) { let v = f[i]; for (let k = 0; k < i; k++) v -= H[i * n + k] * f[k]; f[i] = v / H[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { let v = f[i]; for (let k = i + 1; k < n; k++) v -= H[k * n + i] * f[k]; f[i] = v / H[i * n + i]; }
  const w = new Float64Array(count);
  for (let i = 0; i < count; i++) if (dof[i] >= 0) w[i] = f[dof[i]];
  return w;
}
async function cantilever(d: number, seconds = 30, L = 0.3, k = 1): Promise<Measures> {
  const ref = new Solver();
  ref.iterations = 100;
  const n = Math.round(L / S) + 2;
  const grid: Particle[][] = [];
  // `--f32-rest`: the strip built from positions rounded to f32 (as the GPU holds them), so its rest lengths and
  // bending weights describe the geometry the GPU starts from
  const place = (v: Vec3): Vec3 => (f32Rest ? (v.map(Math.fround) as Vec3) : v);
  for (let i = 0; i < n; i++) grid.push([0, 1].map((j) => new Particle(ref, i < 2 ? 0 : (RHO * S * S) / 2, S / 2, place(add([i * S, j * S, 0], d)))));
  triangulate(ref, grid, k);
  const bends = ref.forces.filter((f): f is QuadraticBending => f instanceof QuadraticBending);
  const w = linearDroop(ref.bodies.length, ref.bodies.map((b) => b.mass), Math.abs(ref.gravity), bends.map((e) => ({ ids: e.bodies.map((b) => ref.bodies.indexOf(b)), K: e.K, c: e.c, k })));
  const tips = grid[n - 1].map((t) => ref.bodies.indexOf(t));
  const exact = (w[tips[0]] + w[tips[1]]) / 2;
  const g = new GpuSolver3D(gpu, ref, { spatialSort: false, ...extra } as ConstructorParameters<typeof GpuSolver3D>[2]);
  const at: number[] = [];
  for (let s = 1; s <= 60 * seconds; s++) {
    g.step();
    if (s % 600 === 0) {
      const p = await g.readParticles();
      // With positionPrecision 'compensated' the part below pos's ulp is in inertialPos (lo) between steps
      const z = (i: number) => { const o = (g.gpuIndex(i) - g.particleBase) * BODY_FLOATS; return p[o + B_POS + 2] + (g.positionPrecision === 'compensated' ? p[o + B_INERTIAL_POS + 2] : 0); };
      // Droop below the clamp, in f64 from the f32 positions
      at.push(d - (z(tips[0]) + z(tips[1])) / 2);
    }
  }
  g.destroy();
  const droop = at[at.length - 1];
  return { droopMm: 1e3 * droop, exactMm: 1e3 * exact, vsExact: droop / exact - 1, lastTenSeconds: droop / at[at.length - 2] - 1, droop10sMm: 1e3 * at[0] };
}

// ---------------------------------------------------------------- sheet (distance elements only)

async function sheet(d: number): Promise<Measures> {
  const w = await world({ maxBodies: 8, maxParticles: 512 });
  const n = 21;
  // Vertical, in the xy plane, from y = d down to y = d − 1
  const matrix = new THREE.Matrix4().makeTranslation(d, d - 0.5, d);
  const pins = Array.from({ length: n }, (_, j) => j); // PlaneGeometry's first row is its top (y = +0.5)
  const cloth = w.addCloth(new THREE.PlaneGeometry(1, 1, n - 1, n - 1), { matrix, stretch: 2e4, density: RHO, pins })!;
  const rest = cloth.set.positions;
  for (let s = 0; s < 600; s++) w.step();
  await w.read();
  const p = cloth.set.positions;
  const { edges } = cloth.topology;
  let sag = 0, stretch = 0;
  for (let j = 0; j < n; j++) { const i = (n - 1) * n + j; sag += rest[3 * i + 1] - p[3 * i + 1]; }
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e], b = edges[e + 1];
    const len = (q: Float32Array) => Math.hypot(q[3 * a] - q[3 * b], q[3 * a + 1] - q[3 * b + 1], q[3 * a + 2] - q[3 * b + 2]);
    stretch += len(p) / len(rest) - 1;
  }
  w.destroy();
  return { sagMm: (1e3 * sag) / n, stretch: stretch / (edges.length / 2) };
}

// ---------------------------------------------------------------- rigid cases

const chainEnds: Record<number, Vec3> = {};
async function chain(d: number): Promise<Measures> {
  const w = await world();
  const N = 12, h = 0.3;
  const links: Body[] = [];
  // Links along (sin 10°, −cos 10°, 0): local x turned −80° about z
  const t = (-80 * Math.PI) / 180, u: Vec3 = [Math.cos(t), Math.sin(t), 0], q: Quat = [0, 0, Math.sin(t / 2), Math.cos(t / 2)];
  for (let i = 0; i < N; i++) links.push(w.addBox({ size: [h, 0.1, 0.1], position: add([(i + 0.5) * h * u[0], (i + 0.5) * h * u[1], 0], d), rotation: q })!);
  w.addWorldJoint(links[0], { anchorWorld: add([0, 0, 0], d), anchorBody: [-h / 2, 0, 0] });
  for (let i = 1; i < N; i++) w.addJoint(links[i - 1], links[i], { type: 'ball', anchorA: [h / 2, 0, 0], anchorB: [-h / 2, 0, 0] });
  const end = (): Vec3 => { const b = links[N - 1], q = b.rotation, x = b.position; const v = rotate(q, [h / 2, 0, 0]); return [x[0] + v[0] - d, x[1] + v[1] - d, x[2] + v[2] - d]; };
  let gap = 0;
  const res: Measures = {};
  for (let s = 1; s <= 240; s++) {
    w.step();
    if (s % 20 === 0) {
      await w.read();
      for (let i = 1; i < N; i++) {
        const a = links[i - 1], b = links[i];
        const pa = rotate(a.rotation, [h / 2, 0, 0]), pb = rotate(b.rotation, [-h / 2, 0, 0]);
        gap = Math.max(gap, Math.hypot(a.position[0] + pa[0] - b.position[0] - pb[0], a.position[1] + pa[1] - b.position[1] - pb[1], a.position[2] + pa[2] - b.position[2] - pb[2]));
      }
      // The end's distance from where it was at 0 m, per metre of chain (0 at 0 m)
      if (s === 120 || s === 240) {
        const e = end();
        if (d === 0) chainEnds[s] = e;
        const o = chainEnds[s];
        res[`endOff${s / 60}s`] = o ? Math.hypot(e[0] - o[0], e[1] - o[1], e[2] - o[2]) / (N * h) : NaN;
      }
    }
  }
  w.destroy();
  return { ...res, gapMm: 1e3 * gap };
}
function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
const floor = (w: World, d: number, friction = 0.5) => w.addBox({ size: [40, 1, 40], position: add([0, -0.5, 0], d), fixed: true, friction })!;

async function stack(d: number): Promise<Measures> {
  const w = await world();
  floor(w, d);
  const boxes: Body[] = [];
  for (let i = 0; i < 10; i++) boxes.push(w.addBox({ size: [1, 1, 1], position: add([0, 0.5 + i, 0], d), friction: 0.5 })!);
  const top = boxes[9];
  const start = [...top.position];
  // Jitter over the last second, read every step: the boxes' mean and peak speed, and each box's peak-to-peak
  // wander (the extent of the box of positions it visited; Body.position is the full position when compensated)
  let speed = 0, peak = 0;
  const lo = boxes.map(() => [Infinity, Infinity, Infinity]), hi = boxes.map(() => [-Infinity, -Infinity, -Infinity]);
  for (let s = 0; s < 600; s++) {
    w.step();
    if (s >= 540) {
      await w.read();
      boxes.forEach((b, k) => {
        const v = Math.hypot(...b.velocity);
        speed += v / (60 * boxes.length);
        peak = Math.max(peak, v);
        const x = b.position;
        for (let a = 0; a < 3; a++) { lo[k][a] = Math.min(lo[k][a], x[a]); hi[k][a] = Math.max(hi[k][a], x[a]); }
      });
    }
  }
  const wander = boxes.map((_, k) => Math.hypot(hi[k][0] - lo[k][0], hi[k][1] - lo[k][1], hi[k][2] - lo[k][2]));
  const p = top.position;
  w.destroy();
  return {
    driftMm: 1e3 * Math.hypot(p[0] - start[0], p[2] - start[2]), dropMm: 1e3 * (start[1] - p[1]), meanSpeedMmS: 1e3 * speed,
    peakSpeedMmS: 1e3 * peak, meanWanderUm: (1e6 * wander.reduce((a, b) => a + b, 0)) / wander.length, peakWanderUm: 1e6 * Math.max(...wander),
  };
}

async function slide(d: number): Promise<Measures> {
  const w = await world();
  const a = (10 * Math.PI) / 180;
  const q = axisAngle([0, 0, 1], a);
  // A 20 m slab turned 10° about z; the box rests on its top face, turned with it, near the top
  w.addBox({ size: [20, 1, 4], position: add([0, 0, 0], d), rotation: q, fixed: true, friction: 0.15 });
  const up = rotate(q, [0, 1, 0]), along = rotate(q, [1, 0, 0]);
  const p0: Vec3 = add([up[0] * 0.75 + along[0] * 6, up[1] * 0.75 + along[1] * 6, 0], d);
  const box = w.addBox({ size: [0.5, 0.5, 0.5], position: p0, rotation: q, friction: 0.15 })!;
  for (let s = 0; s < 180; s++) w.step();
  await w.read();
  const p = box.position;
  w.destroy();
  // Down the slope is −along
  return { slidM: -((p[0] - p0[0]) * along[0] + (p[1] - p0[1]) * along[1] + (p[2] - p0[2]) * along[2]) };
}

async function pendulum(d: number): Promise<Measures> {
  const w = await world();
  const len = 2, a = (5 * Math.PI) / 180;
  const box = w.addBox({ size: [0.2, 0.2, 0.2], position: add([len * Math.sin(a), -len * Math.cos(a), 0], d) })!;
  w.addWorldJoint(box, { anchorWorld: add([0, 0, 0], d), anchorBody: [-len * Math.sin(a), len * Math.cos(a), 0] });
  const xs: number[] = [];
  for (let s = 0; s < 1200; s++) { w.step(); await w.read(); xs.push(box.position[0] - d); }
  w.destroy();
  // Downward zero crossings (interpolated) → period; amplitude: largest |x| in the first and last periods
  const cross: number[] = [];
  for (let s = 1; s < xs.length; s++) if (xs[s - 1] > 0 && xs[s] <= 0) cross.push(s - 1 + xs[s - 1] / (xs[s - 1] - xs[s]));
  const period = cross.length > 1 ? (cross[cross.length - 1] - cross[0]) / (cross.length - 1) / 60 : NaN;
  const first = Math.max(...xs.slice(0, 180).map(Math.abs)), last = Math.max(...xs.slice(-180).map(Math.abs));
  return { periodS: period, amplitudeKept: last / first };
}

async function roll(d: number): Promise<Measures> {
  const w = await world();
  floor(w, d);
  const r = 0.5, v = 0.1;
  const ball = w.addSphere({ radius: r, position: add([0, r, 0], d), velocity: [v, 0, 0], angularVelocity: [0, 0, -v / r], friction: 0.5 })!;
  for (let s = 0; s < 300; s++) w.step();
  await w.read();
  const p = ball.position;
  w.destroy();
  return { rolledMm: 1e3 * (p[0] - d), speedMmS: 1e3 * Math.hypot(...ball.velocity) };
}

async function sleep(d: number): Promise<Measures> {
  const w = await world({ sleep: true });
  floor(w, d);
  for (let i = 0; i < 64; i++) w.addBox({ size: [0.5, 0.5, 0.5], position: add([(i % 4) * 0.7 - 1, 0.4 + Math.floor(i / 16) * 0.7, (Math.floor(i / 4) % 4) * 0.7 - 1], d), friction: 0.5 });
  let asleep = NaN;
  for (let s = 1; s <= 1800; s++) {
    w.step();
    if (s % 10 === 0) {
      const stats = await w.readSleep();
      if (stats && stats.awake === 0 && stats.sleeping >= 64) { asleep = s; break; }
    }
  }
  // Then 10 s more: whether any body wakes on its own
  let woke = 0;
  if (asleep === asleep) {
    for (let s = 1; s <= 600; s++) {
      w.step();
      if (s % 10 === 0) woke = Math.max(woke, (await w.readSleep())?.awake ?? 0);
    }
  }
  w.destroy();
  return { stepsToSleep: asleep, awakeAfter: woke };
}

const run: Record<string, (d: number) => Promise<Measures>> = { cantilever, sheet, chain, stack, slide, pendulum, roll, sleep };
const results: Record<string, Record<number, Measures>> = {};
for (const name of cases) {
  results[name] = {};
  for (const d of offsets) {
    const t = performance.now();
    const m = await run[name](d);
    results[name][d] = m;
    const base = results[name][0];
    const rel = base && d !== 0 ? Object.entries(m).map(([k, v]) => {
      const b = base[k];
      const dev = Math.abs(b) > 1e-12 ? (v - b) / Math.abs(b) : v - b;
      return `${k} ${fmt(v)} (${dev >= 0 ? '+' : ''}${(100 * dev).toFixed(2)}%)`;
    }).join(', ') : Object.entries(m).map(([k, v]) => `${k} ${fmt(v)}`).join(', ');
    console.log(`${name} at ${d} m: ${rel} [${((performance.now() - t) / 1000).toFixed(1)} s]`);
  }
}
function fmt(v: number): string {
  return Math.abs(v) >= 100 || v === 0 || !Number.isFinite(v) ? String(Math.round(v * 100) / 100) : v.toPrecision(4);
}
out.results = results;
if (jsonPath) writeFileSync(jsonPath, `${JSON.stringify(out, null, 1)}\n`);
process.exit(0);
