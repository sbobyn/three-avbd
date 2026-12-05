// Deep-contact recovery (STE-3739, 2026-12-04; docs/FINDINGS.md "A deep contact recovers 1% a step" and "deepContacts
// as a default"), headless on Dawn, M4 Max numbers only. Four modes:
//
//   isolation  one body at rest with its lowest point D under a flat floor (y = 0): a heightfield, the same triangles
//              as a static mesh, or a fixed box; a 0.4 m box, a chair's leg (capsule r 0.04, half length 0.19), a chair
//              level, a chair turned so one leg is lowest, a table (examples/compounds-scene.ts). The excess depth past
//              the 1 cm contact margin at steps 0-60, its factor a step, the first step's correction, the fastest rise.
//              Variants: 10 and 30 iterations, D 50-400 mm, gravity off, alpha 0.95 and 0.9 (solver.params.alpha),
//              dt 1/120, and `deepContacts` (DEEP below).
//   pour       the compounds page's pour (tests-gpu/compounds-page.gpu.test.ts's scene and criteria: a part point 0.2 m
//              under the ground at a read every 60 steps is lost) of `count` compounds for `steps`, with and without
//              DEEP, with and without `ccd: true` (`--only-deep`: without DEEP not run).
//   roundoff   whether a setting that never acts (`{ speed: 1000 }`, `{ alpha: 0.9, depth: 10 }`, both) steps exactly as
//              the default: every body record bit for bit after a box 4 cm into a heightfield for 60 steps (the GPU
//              test's control), the released chair pile for 360 frames (tests-gpu/sdf-released.gpu.test.ts), and the
//              pour of `count` (default 1,000) for 180 steps.
//   cost       the pour of `count` compounds, with and without DEEP in turns: 60 steps untimed, then `steps` timed with
//              a wait every 10, ms a step; each run waits until no other GPU job is running and is taken again if one
//              started during it.
//
//   node --experimental-transform-types --no-warnings scripts/deep-contacts.ts isolation [filter]
//   node --experimental-transform-types --no-warnings scripts/deep-contacts.ts pour [count] [steps]
//   node --experimental-transform-types --no-warnings scripts/deep-contacts.ts cost [count] [steps] [rounds]
//   node --experimental-transform-types --no-warnings scripts/deep-contacts.ts roundoff [count]
// `--deep '{"alpha":0.9,"depth":0.1,"speed":0.5}'` (after the other arguments) replaces DEEP in isolation, pour and cost.

import { execSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { instantiateReleased, loadReleasedScene, type ReadAsset } from '../src/sdf-released/scenes.ts';
import { measuredFrame } from '../src/sdf-released/metrics.ts';
import { buildCompounds, groundHeights, KINDS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type DeepContacts, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const option = (k: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : undefined; };
const DEEP: DeepContacts = option('--deep') ? JSON.parse(option('--deep')!) : { alpha: 0.9, depth: 0.05, speed: 1 };
const MARGIN = 0.01;

type Floor = 'hf' | 'mesh' | 'box';
type Shape = 'box' | 'leg' | 'chair' | 'chairTilt' | 'table';
interface Case { name: string; floor: Floor; shape: Shape; D: number; alpha?: number; iterations?: number; gravity?: number; dt?: number; deep?: DeepContacts }

/** World points to test against the ground: box corners, capsule-end and compound part bottoms. */
function points(body: Body, shape: Shape): number[][] {
  const out: number[][] = [];
  const at = (p: Vec3, r = 0) => {
    const q = transform(vec3(), body.position, body.rotation, p);
    out.push([q[0], q[1] - r, q[2]]);
  };
  if (shape === 'box') for (let k = 0; k < 8; k++) at([k & 1 ? 0.2 : -0.2, k & 2 ? 0.2 : -0.2, k & 4 ? 0.2 : -0.2]);
  else if (shape === 'leg') for (const s of [-1, 1]) at([0, s * 0.19, 0], 0.04);
  else {
    for (const c of body.compound!.shape.children) {
      const [x, y, z] = c.size;
      const part = (p: Vec3) => [...transform(vec3(), c.position, c.rotation, p)] as Vec3;
      if (c.shape === 'box') for (let k = 0; k < 8; k++) at(part([(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]));
      else for (const s of [-1, 1]) at(part([0, s * Math.max(y / 2 - x / 2, 0), 0]), x / 2);
    }
  }
  return out;
}
const lowest = (b: Body, s: Shape) => Math.min(...points(b, s).map((p) => p[1]));

async function isolation(c: Case, steps = 60) {
  const make = async (lift: number) => {
    const world = await World.create({ device: gpu, maxBodies: 4, dt: c.dt ?? 1 / 60, iterations: c.iterations ?? 10, gravity: [0, -(c.gravity ?? 9.81), 0], ...(c.deep ? { deepContacts: c.deep } : {}) });
    if (c.floor === 'hf') world.addHeightfield({ heights: new Float32Array(17 * 17), rows: 17, columns: 17, size: [8, 8], friction: 0.6 });
    else if (c.floor === 'box') world.addBox({ size: [8, 1, 8], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
    else {
      const positions: number[] = [], indices: number[] = [];
      for (let i = 0; i <= 16; i++) for (let j = 0; j <= 16; j++) positions.push((j / 16 - 0.5) * 8, 0, (i / 16 - 0.5) * 8);
      for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {
        const a = i * 17 + j;
        indices.push(a, a + 17, a + 1, a + 1, a + 17, a + 18);
      }
      world.addStaticMesh({ positions, indices }, { friction: 0.6 });
    }
    const o = { position: [0, 1 + lift, 0] as Vec3, density: 500, friction: 0.6 };
    // A turn about the diagonal that puts one leg 0.19 m under the opposite one
    const s = Math.sin(Math.asin(0.19 / (0.36 * Math.SQRT2)) / 2), tilt: Quat = [s / Math.SQRT2, 0, -s / Math.SQRT2, Math.sqrt(1 - s * s)];
    const body =
      c.shape === 'box' ? world.addBox({ size: [0.4, 0.4, 0.4], ...o })!
      : c.shape === 'leg' ? world.addCapsule({ radius: 0.04, halfLength: 0.19, ...o })!
      : world.addCompound({ parts: [...KINDS[c.shape === 'table' ? 'table' : 'chair']], ...o, ...(c.shape === 'chairTilt' ? { rotation: tilt } : {}) })!;
    if (c.alpha !== undefined) world.solver.params.alpha = c.alpha;
    return { world, body };
  };
  const probe = await make(0);
  const lift = -c.D - lowest(probe.body, c.shape);
  probe.world.destroy();
  const { world, body } = await make(lift);
  const e = [-lowest(body, c.shape) - MARGIN];
  let rise = 0;
  for (let k = 0; k < steps; k++) {
    world.step();
    await world.read();
    e.push(-lowest(body, c.shape) - MARGIN);
    rise = Math.max(rise, body.velocity[1]);
  }
  world.destroy();
  const f = (a: number, b: number) => (e[b] / e[a]) ** (1 / (b - a));
  const at = [0, 1, 10, 30, 60].map((k) => `${(1000 * e[k]).toFixed(1)}`).join(' / ');
  console.log(`| ${c.name} | ${at} | ${f(0, 10).toFixed(4)} | ${(1000 * (e[0] - e[1])).toFixed(2)} | ${rise.toFixed(3)} |`);
}

function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1] + hf.center[1];
}

/** The page's pour: lost (by the page test's criteria, read every 60 steps), the deepest kept part point, ms a step. */
async function pour(count: number, steps: number, deep: boolean, ccd: boolean, timed = false) {
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...(deep ? { deepContacts: DEEP } : {}), ...(ccd ? { ccd: true as const } : {}) });
  try {
    const scene = buildCompounds(world, count, groundHeights());
    scene.fill();
    const hf = scene.terrain.heightfield!.heightfield;
    const lost = new Set<number>();
    let deepest = 0, ms = 0, t0 = 0;
    for (let k = 1; k <= steps; k++) {
      if (timed && k === 61) {
        await gpu.queue.onSubmittedWorkDone();
        t0 = performance.now();
      }
      world.step();
      if (k % 10 === 0) await gpu.queue.onSubmittedWorkDone();
      if (!timed && k % 60 === 0) {
        await world.read();
        deepest = 0;
        for (const b of scene.pile) {
          for (const p of points(b, 'chair')) {
            const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
            if (g === null || p[1] < g - 0.2) { lost.add(b.index); break; }
            if (!lost.has(b.index)) deepest = Math.max(deepest, g - p[1]);
          }
        }
      }
    }
    if (timed) {
      await gpu.queue.onSubmittedWorkDone();
      ms = (performance.now() - t0) / (steps - 60);
    }
    return { lost: [...lost], deepest, ms };
  } finally {
    world.destroy();
  }
}

function otherGpuJobs(): number {
  const lines = execSync('ps -axo pid=,comm=,args=', { encoding: 'utf8' }).split('\n');
  return lines.filter((l) => {
    const [pid, comm] = l.trim().split(/\s+/);
    return Number(pid) !== process.pid && /(^|\/)node$/.test(comm ?? '') && /tests-gpu\/|bench3d|bench2d|_bench\.ts|scripts\/[a-z0-9-]+\.ts/.test(l);
  }).length;
}

/** Floats of two body records that differ (bit for bit), and the largest difference. */
function compare(a: Float32Array, b: Float32Array) {
  let differ = 0, worst = 0;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) { differ++; worst = Math.max(worst, Math.abs(a[i] - b[i])); }
  return `${differ} of ${a.length} floats differ${differ ? ` (largest ${worst.toExponential(2)})` : ''}`;
}

/** The body records after each scene of the roundoff mode, with `deep` (or the default). */
async function roundoffScenes(deep: DeepContacts | undefined, count: number) {
  const options = deep ? { deepContacts: deep } : {};
  const out: { name: string; bodies: Float32Array; note: string }[] = [];
  {
    const world = await World.create({ device: gpu, maxBodies: 4, ...options });
    world.addHeightfield({ heights: new Float32Array(17 * 17), rows: 17, columns: 17, size: [8, 8] });
    world.addBox({ size: [0.4, 0.4, 0.4], position: [0, 0.2 - 0.04, 0], density: 500 });
    for (let k = 0; k < 60; k++) world.step();
    out.push({ name: 'box 4 cm into a heightfield, 60 steps', bodies: await world.solver.readBodies(), note: '' });
    world.destroy();
  }
  {
    const read: ReadAsset = async (path) => {
      const b = await readFile(new URL(`../tests/fixtures/${path}`, import.meta.url));
      return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
    };
    const scene = await loadReleasedScene(6, read);
    const { world, bodies } = await instantiateReleased(scene, { device: gpu, ...options });
    let last;
    for (let frame = 1; frame <= 360; frame++) last = await measuredFrame(scene, world, bodies, frame, frame % 30 === 0);
    out.push({ name: 'released chair pile, 360 frames', bodies: await world.solver.readBodies(), note: `kinetic energy ${last!.kineticEnergy.toExponential(4)} J` });
    world.destroy();
    scene.dispose();
  }
  {
    const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...options });
    buildCompounds(world, count, groundHeights()).fill();
    for (let k = 0; k < 180; k++) world.step();
    out.push({ name: `pour of ${count}, 180 steps`, bodies: await world.solver.readBodies(), note: '' });
    world.destroy();
  }
  return out;
}

const mode = process.argv[2] ?? 'isolation';
if (mode === 'isolation') {
  const cases: Case[] = [];
  const floors: Floor[] = ['hf', 'mesh', 'box'];
  for (const shape of ['box', 'leg', 'chair', 'chairTilt', 'table'] as Shape[]) for (const floor of floors) cases.push({ name: `${shape} ${floor} 200 mm`, floor, shape, D: 0.2 });
  for (const D of [0.05, 0.1, 0.4]) cases.push({ name: `box hf ${D * 1000} mm`, floor: 'hf', shape: 'box', D });
  cases.push({ name: 'box hf 200 mm, 30 iterations', floor: 'hf', shape: 'box', D: 0.2, iterations: 30 });
  cases.push({ name: 'chair hf 200 mm, 30 iterations', floor: 'hf', shape: 'chair', D: 0.2, iterations: 30 });
  cases.push({ name: 'box hf 200 mm, gravity off', floor: 'hf', shape: 'box', D: 0.2, gravity: 0 });
  cases.push({ name: 'box hf 200 mm, dt 1/120', floor: 'hf', shape: 'box', D: 0.2, dt: 1 / 120 });
  for (const alpha of [0.95, 0.9]) cases.push({ name: `box hf 200 mm, alpha ${alpha}`, floor: 'hf', shape: 'box', D: 0.2, alpha });
  for (const shape of ['box', 'leg', 'chair', 'chairTilt', 'table'] as Shape[]) for (const floor of floors) cases.push({ name: `deepContacts: ${shape} ${floor} 200 mm`, floor, shape, D: 0.2, deep: DEEP });
  for (const D of [0.04, 0.4]) cases.push({ name: `deepContacts: box hf ${D * 1000} mm`, floor: 'hf', shape: 'box', D, deep: DEEP });
  const filter = process.argv[3] ? new RegExp(process.argv[3]) : null;
  console.log(`one body at rest, D under a flat floor; deepContacts ${JSON.stringify(DEEP)}; M4 Max`);
  console.log('| case | excess past the margin at steps 0 / 1 / 10 / 30 / 60 (mm) | factor a step (0-10) | first step (mm) | fastest rise (m/s) |\n|---|---|---|---|---|');
  for (const c of cases) if (!filter || filter.test(c.name)) await isolation(c);
} else if (mode === 'pour') {
  const count = Number(process.argv[3] ?? 10000), steps = Number(process.argv[4] ?? 180);
  console.log(`the compounds page's pour of ${count} for ${steps} steps, read every 60; deepContacts ${JSON.stringify(DEEP)}; M4 Max`);
  for (const ccd of [false, true]) for (const deep of process.argv.includes('--only-deep') ? [true] : [false, true]) {
    const r = await pour(count, steps, deep, ccd);
    console.log(`${deep ? 'deepContacts' : 'default     '} ccd ${ccd ? 'on ' : 'off'}: lost ${r.lost.length} [${r.lost.join(' ')}], deepest kept part point ${(1000 * r.deepest).toFixed(0)} mm`);
  }
} else if (mode === 'roundoff') {
  const count = Number(process.argv[3] ?? 1000);
  const base = await roundoffScenes(undefined, count);
  console.log(`settings that never act against the default, body records bit for bit; M4 Max\n${base.map((s) => `default: ${s.name}${s.note ? `, ${s.note}` : ''}`).join('\n')}`);
  for (const d of [{ speed: 1000 }, { alpha: 0.9, depth: 10 }, { alpha: 0.9, depth: 10, speed: 1000 }] as DeepContacts[]) {
    const r = await roundoffScenes(d, count);
    r.forEach((s, i) => console.log(`${JSON.stringify(d)}: ${s.name}: ${compare(base[i].bodies, s.bodies)}${s.note ? `, ${s.note}` : ''}`));
  }
} else {
  const count = Number(process.argv[3] ?? 2000), steps = Number(process.argv[4] ?? 360), rounds = Number(process.argv[5] ?? 5);
  console.log(`the compounds page's pour of ${count}, 60 + ${steps - 60} timed steps, ${rounds} rounds in turns; M4 Max`);
  const ms: Record<'on' | 'off', number[]> = { on: [], off: [] };
  for (let r = 0; r < rounds; r++) {
    for (const deep of r % 2 === 0 ? [true, false] : [false, true]) {
      let x: { ms: number };
      for (;;) {
        while (otherGpuJobs() > 0) await new Promise((res) => setTimeout(res, 15000));
        x = await pour(count, steps, deep, false, true);
        if (otherGpuJobs() === 0) break;
        console.log(`round ${r + 1} ${deep ? 'on ' : 'off'} taken again: another GPU job started during it`);
      }
      ms[deep ? 'on' : 'off'].push(x.ms);
      console.log(`round ${r + 1} deepContacts ${deep ? 'on ' : 'off'}: ${x.ms.toFixed(3)} ms/step`);
    }
  }
  const median = (a: number[]) => [...a].sort((p, q) => p - q)[Math.floor(a.length / 2)];
  console.log(`median ${median(ms.on).toFixed(3)} against ${median(ms.off).toFixed(3)} ms/step (${(100 * (median(ms.on) / median(ms.off) - 1)).toFixed(1)}%)`);
}
process.exit(0);
