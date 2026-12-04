// Kinematic meshes at demo scale (STE-3343 WC-11; FINDINGS 2026-12-04 "Kinematic meshes"): 1,000 or 10,000
// 0.5 m boxes, in columns of four, on a mesh platform (a flat grid of 1 m cells, one-sided, up) that is
//
//   still       left where it is (the baseline),
//   platform    moved along x and back by moveTo from rest, x(t) = 2 (1 - cos 2πt/8) (4 m out; peak 1.6 m/s, 1.2 m/s²),
//   turntable   spun about y by set({ angularVelocity }), ramped to 0.2 rad/s over 6 s (at the 42 m platform's corner,
//               1 m/s² while ramping, 1.2 m/s² inward at full speed),
//
// and the same with a fixed box platform (top at the same height) in place of the mesh. Each runs 120 steps to settle,
// then 600 (10 s) moving, timed in 20 batches of 30 steps with the queue drained (median ms per step and the spread).
// After each batch (untimed) the boxes are read and each one newly under the platform's top by more than 0.5 m is
// counted once: through, if it is then inside the footprint by 1.5 m or more (a box falling past the edge drops 1.2 m
// in a batch and moves under 0.8 m against the platform), else off.
//
// Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/kinematic-mesh-scale.ts [counts] [motions]
//
// `counts`: a comma list (default 1000,10000); `motions`: a comma list of still, platform, turntable (default all).

import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const counts = (process.argv[2] ?? '1000,10000').split(',').map(Number);
const motions = (process.argv[3] ?? 'still,platform,turntable').split(',');
const DT = 1 / 60;
const BOX = 0.5, GAP = 0.75, LAYERS = 4, TOP = 1;
const SETTLE = 120, MOVING = 600, PER = 30;

const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const conj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
}

async function run(count: number, kind: 'mesh' | 'box', motion: string) {
  const n = Math.ceil(Math.sqrt(count / LAYERS));
  const half = Math.ceil((n * GAP) / 2) + 2;
  const world = await World.create({ device: gpu, maxBodies: count + 2 });
  try {
    const p = kind === 'mesh'
      ? world.addStaticMesh(gridMesh(2 * half, 2 * half, 1), { position: [0, TOP, 0] })!
      : world.addBox({ size: [2 * half, 0.5, 2 * half], position: [0, TOP - 0.25, 0], fixed: true })!;
    const boxes: Body[] = [];
    for (let k = 0; k < count; k++) {
      const l = k % LAYERS, c = Math.floor(k / LAYERS), i = c % n, j = Math.floor(c / n);
      boxes.push(world.addBox({ size: [BOX, BOX, BOX], position: [(i - (n - 1) / 2) * GAP, TOP + BOX / 2 + 0.005 + l * (BOX + 0.01), (j - (n - 1) / 2) * GAP] })!);
    }
    for (let s = 0; s < SETTLE; s++) world.step();
    const start = p.position;
    let step = 0;
    const advance = () => {
      step++;
      const t = step * DT;
      if (motion === 'platform') p.moveTo([start[0] + 2 * (1 - Math.cos((2 * Math.PI * t) / 8)), start[1], start[2]]);
      if (motion === 'turntable' && step <= 361) p.set({ angularVelocity: [0, 0.2 * Math.min(step / 360, 1), 0] });
      world.step();
    };
    const samples: number[] = [];
    const lost = new Set<Body>();
    let through = 0, off = 0;
    const surface = kind === 'mesh' ? 0 : 0.25;
    for (let b = 0; b < MOVING / PER; b++) {
      await gpu.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let s = 0; s < PER; s++) advance();
      await gpu.queue.onSubmittedWorkDone();
      samples.push((performance.now() - t0) / PER);
      // In the platform's frame: newly under its top, inside its footprint (through) or near or past its edge (off)
      await world.read();
      const q = conj(p.rotation), c = p.position;
      for (const box of boxes) {
        if (lost.has(box)) continue;
        const local = rotate(q, [box.position[0] - c[0], box.position[1] - c[1], box.position[2] - c[2]]);
        if (local[1] >= surface - 0.5) continue;
        lost.add(box);
        if (Math.abs(local[0]) <= half - 1.5 && Math.abs(local[2]) <= half - 1.5) through++;
        else off++;
      }
    }
    const counters = await world.solver.readCounters();
    return { samples, through, off, contacts: counters.contacts, manifolds: counters.manifolds, half };
  } finally {
    world.destroy();
  }
}

console.log(`${SETTLE} steps settling, then ${MOVING} moving in batches of ${PER}; boxes ${BOX} m in columns of ${LAYERS}\n`);
console.log('| boxes | platform | motion | ms/step median | spread (min-max) | through | off | manifolds | contacts |');
console.log('|---|---|---|---|---|---|---|---|---|');
for (const count of counts) {
  for (const motion of motions) {
    for (const kind of ['mesh', 'box'] as const) {
      const r = await run(count, kind, motion);
      console.log(`| ${count} | ${kind} ${2 * r.half} m | ${motion} | ${median(r.samples).toFixed(3)} | ${Math.min(...r.samples).toFixed(3)}-${Math.max(...r.samples).toFixed(3)} | ${r.through} | ${r.off} | ${r.manifolds} | ${r.contacts} |`);
    }
  }
}
