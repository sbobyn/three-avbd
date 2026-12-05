// Native hull bodies beside compounds (STE-3343 WC-10, 2026-12-04): the step time of a mixed pile against the same
// pile with its hulls as one-part compounds, measured headless on Dawn before World stopped refusing native hulls
// with compounds.
//
//   native   half the bodies native hulls (three rocks), half compounds (rock pairs, mallets, rock-and-ball: the
//            pile of tests-gpu/compound-hulls.gpu.test.ts); hull-hull pairs of native hulls take the contacts
//            module's hull narrowphase, every pair with a compound the geometry path's compound variant
//   parts    the same pile, each native hull a one-part compound of its hull (the same pose, mass and friction)
//   parts+1  `parts` with one native hull resting outside the bin: the contacts module is the hull one (compiled with
//            the first native hull), but no native hull meets the pile
//
// Each round runs both, interleaved, in a bin: `seconds` of settling, then `seconds` timed, a read every 10 steps (as
// an app reads), ms a step over the timed part; then bodies above 2 cm/s, the lowest centre, those out of the bin.
// Wall time on a shared GPU: run alone. M4 Max numbers only.
//
//   node --experimental-transform-types --no-warnings scripts/compound-native-hulls.ts [count] [seconds] [rounds] [modes]
//   default: 1000 10 3 native,parts

import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import { type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const count = Number(process.argv[2] ?? 1000);
const seconds = Number(process.argv[3] ?? 10);
const rounds = Number(process.argv[4] ?? 3);

/** A rock: the hull of `n` points on a squashed ellipsoid (seeded), in its principal frame (as the test's). */
function rock(seed: number, n: number, scale: Vec3): HullShape {
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const points: number[] = [];
  for (let k = 0; k < n; k++) {
    const u = 2 * rand() - 1;
    const t = 2 * Math.PI * rand();
    const r = Math.sqrt(1 - u * u);
    points.push(scale[0] * r * Math.cos(t), scale[1] * u, scale[2] * r * Math.sin(t));
  }
  return { ...convexHull(points)!, center: [0, 0, 0], rotation: [0, 0, 0, 1] };
}

const rocks = [rock(3, 12, [0.2, 0.14, 0.17]), rock(5, 14, [0.17, 0.17, 0.14]), rock(11, 10, [0.15, 0.2, 0.15])];
const KINDS: CompoundPart[][] = [
  [{ shape: 'hull', hull: rocks[0] }, { shape: 'hull', hull: rocks[1], position: [0.25, 0.05, 0] }],
  [{ shape: 'box', size: [0.06, 0.06, 0.5] }, { shape: 'hull', hull: rocks[2], position: [0, 0, 0.3] }],
  [{ shape: 'hull', hull: rocks[1] }, { shape: 'sphere', radius: 0.12, position: [0, 0.2, 0] }],
];

type Mode = 'native' | 'parts' | 'parts+1';
const modes = (process.argv[5] ?? 'native,parts').split(',') as Mode[];

async function run(mode: Mode): Promise<string> {
  const world = await World.create({ device: gpu, maxBodies: count + 16 });
  try {
    const side = Math.max(5, Math.ceil(Math.sqrt(count / 6)) * 0.45);
    world.addBox({ size: [2 * side + 2, 1, 2 * side + 2], position: [0, -0.5, 0], fixed: true });
    for (const [x, z, sx, sz] of [[side + 0.5, 0, 1, 2 * side], [-side - 0.5, 0, 1, 2 * side], [0, side + 0.5, 2 * side, 1], [0, -side - 0.5, 2 * side, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
    if (mode === 'parts+1') world.addHull({ shape: rocks[0], position: [side + 3, 0.3, 0] });
    let seed = 41;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const across = Math.floor((2 * side) / 0.9);
    const bodies: Body[] = [];
    for (let k = 0; k < count; k++) {
      const layer = Math.floor(k / (across * across));
      const i = k % across, j = Math.floor(k / across) % across;
      const position: Vec3 = [i * 0.9 - side + 0.45 + (rand() - 0.5) * 0.1, 0.5 + layer * 0.9, j * 0.9 - side + 0.45 + (rand() - 0.5) * 0.1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as Quat;
      const o = { position, rotation, density: 500, friction: 0.5 };
      if (k % 2 === 0) {
        const hull = rocks[(k / 2) % 3];
        bodies.push(mode === 'native' ? world.addHull({ shape: hull, ...o })! : world.addCompound({ parts: [{ shape: 'hull', hull }], ...o })!);
      } else bodies.push(world.addCompound({ parts: KINDS[((k - 1) / 2) % 3], ...o })!);
    }
    if (!bodies.every(Boolean)) throw new Error('the world is full');
    const blocks = Math.round((seconds * 60) / 10);
    for (let r = 0; r < blocks; r++) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
    }
    const t0 = performance.now();
    for (let r = 0; r < blocks; r++) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
    }
    const ms = (performance.now() - t0) / (blocks * 10);
    let fastest = 0, lowest = Infinity, outside = 0, moving = 0;
    for (const b of bodies) {
      const v = Math.hypot(...b.velocity);
      if (!b.position.every(Number.isFinite)) outside++;
      fastest = Math.max(fastest, v);
      if (v > 0.02) moving++;
      lowest = Math.min(lowest, b.position[1]);
      if (Math.abs(b.position[0]) > side || Math.abs(b.position[2]) > side) outside++;
    }
    const counters = await world.solver.readCounters();
    return `${mode.padEnd(7)} ${ms.toFixed(2)} ms/step; ${moving} above 2 cm/s (fastest ${fastest.toExponential(2)} m/s), lowest centre y ${lowest.toFixed(4)}, ${outside} out; ${counters.manifolds} manifolds, ${counters.contacts} contacts, overflow ${counters.overflow}`;
  } finally {
    world.destroy();
  }
}

console.log(`${count} bodies (half native hulls or one-part compounds, half compounds), ${seconds} s settling then ${seconds} s timed, M4 Max`);
for (let r = 0; r < rounds; r++) {
  for (const mode of r % 2 === 0 ? modes : [...modes].reverse()) console.log(`round ${r + 1} ${await run(mode)}`);
}
process.exit(0);
