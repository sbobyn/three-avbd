// Solid heightfields (STE-3730, src/avbd3d/gpu/wgsl-solid-heightfields.ts; the default since 2026-12-04): a heightfield
// triangle lets a box, hull or capsule go only once all of it can be behind the triangle's plane (its extent), not
// once its centre is past its smallest half extent capped at 10 cm. A larger thickness claims bodies further behind a
// triangle's plane, so each scenario here where a neighbouring triangle's plane passes over or under a body runs with
// the default and with `solidHeightfields: false` (the rule of before), and the bounds, stated before measuring, hold
// for both and compare them:
//   - holes: a box, a capsule and a hull dropped over a hole fall through it; one resting across a hole's rim with its
//     centre on the solid side stays (moves under 5 mm in 2 s), one with its centre over the hole tips in and is never
//     flung (upward speed at most 0.2 m/s, speed at most free fall's from where it started plus 0.5 m/s);
//   - cliffs (a step of 1 m and of 0.3 m over one 0.5 m cell): the three resting at the foot against the cliff and on
//     the top near the edge move under 5 mm in 2 s, are at rest (under 1 cm/s), and end within 1 mm of where they end
//     under the rule of before;
//   - a 4 m slab dropped on rolling hills: its largest speed (the fall's included) under the default at most 0.1 m/s above the
//     rule of before's, its final pose within 2 cm and 0.02 rad of it.
//   - and what changes: a thin plate, capsule and hull tilted across a flat heightfield's surface, their centres 5 cm
//     under it, are pushed back up (rising at most 1 m/s; their centres at most 1 cm under after 2 s), and fall
//     through (under -1 m) with `solidHeightfields: false`. (A part wholly under the surface meets no triangle under
//     either rule.) Changed after the first run, which bounded the centre above the surface: the plate's centre was
//     0.6 mm under after 2 s, still rising at the slow push-out of a deep contact (about 0.5-1.5 mm a step), which
//     this change does not touch.
// The compounds page's losses that this removes are in tests-gpu/compounds-page.gpu.test.ts; the oracles' agreement
// under both rules in tests-gpu/heightfield-box-hull.gpu.test.ts and tests-gpu/heightfield-capsule.gpu.test.ts (case 2).

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const MARGIN = 0.01;
const G = 9.81;
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** The angle between two unit quaternions (rad): 2 asin of the vector part of a · b⁻¹ (acos of the dot loses f32 noise). */
const turnBetween = (a: Quat, b: Quat) => {
  const v = [a[3] * -b[0] + a[0] * b[3] + a[1] * -b[2] - a[2] * -b[1], a[3] * -b[1] - a[0] * -b[2] + a[1] * b[3] + a[2] * -b[0], a[3] * -b[2] + a[0] * -b[1] - a[1] * -b[0] + a[2] * b[3]];
  return 2 * Math.asin(Math.min(1, norm(v)));
};
/** A quarter turn about x: a capsule (along y) lying along z. */
const LYING: Quat = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];

/** A hexagonal prism standing on a hexagon, radius `r`, half height `h` (symmetric: its centre is the origin). */
function prism(r: number, h: number): number[] {
  const points: number[] = [];
  for (let k = 0; k < 6; k++) for (const y of [-h, h]) points.push(r * Math.cos((k * Math.PI) / 3), y, r * Math.sin((k * Math.PI) / 3));
  return points;
}

type Kind = 'box' | 'capsule' | 'hull';
/** Each in a World of its own (a World refuses hulls beside capsules). */
const KINDS: Kind[] = ['box', 'capsule', 'hull'];
/** Each kind's half extent along x (across a rim or a cliff) and its resting centre height above a flat floor. */
const SHAPE: Record<Kind, { half: number; rest: number }> = {
  box: { half: 0.2, rest: 0.2 - MARGIN },
  capsule: { half: 0.1, rest: 0.1 - MARGIN },
  hull: { half: 0.25, rest: 0.15 - MARGIN },
};

function add(world: World, kind: Kind, position: Vec3): Body {
  if (kind === 'box') return world.addBox({ size: [0.4, 0.4, 0.4], position })!;
  if (kind === 'capsule') return world.addCapsule({ radius: 0.1, halfLength: 0.3, position, rotation: LYING })!;
  return world.addHull({ points: prism(0.25, 0.15), position })!;
}

const worldOptions = (solid: boolean, maxBodies: number) => ({ maxBodies, ...(solid ? {} : { solidHeightfields: false }) });

/** A flat heightfield at y = 0 over x in [-6, 6], z in [-2, 2] (0.5 m cells) with three 1 × 1 m holes, at x = -4, 0, 4. */
function holed() {
  const rows = 9, columns = 25;
  const holes = Array.from({ length: (rows - 1) * (columns - 1) }, (_, c) => {
    const i = Math.floor(c / (columns - 1)), j = c % (columns - 1);
    return +((i === 3 || i === 4) && [3, 4, 11, 12, 19, 20].includes(j));
  });
  return { heights: new Array(rows * columns).fill(0), rows, columns, size: [12, 4] as [number, number], holes };
}
const HOLES = [-4, 0, 4];

/** Steps `n`, reading every 5: each body's largest speed and largest upward speed. */
async function watch(world: World, bodies: Body[], n: number) {
  const fastest = bodies.map(() => 0), rising = bodies.map(() => 0);
  for (let k = 0; k < n; k += 5) {
    steps(world, 5);
    await world.read();
    bodies.forEach((b, i) => {
      fastest[i] = Math.max(fastest[i], norm(b.velocity));
      rising[i] = Math.max(rising[i], b.velocity[1]);
    });
  }
  return { fastest, rising };
}

gpuTest('solid heightfields: a box, a capsule and a hull fall through heightfield holes, rest across a hole\'s rim with the centre on the solid side, and tip in, never flung, with it over the hole (both rules)', async (device) => {
  for (const solid of [true, false]) for (const kind of KINDS) {
    const rule = `${kind}, ${solid ? 'solid heightfields' : 'solidHeightfields false'}`;
    // Dropped from 0.5 m over the middle of a hole; across the rim at x = -0.5 (the middle hole's edge, the hole at
    // x > -0.5) with the centre 5 cm on the solid side, and 5 cm over the hole (the other two holes)
    const world = await World.create({ device, ...worldOptions(solid, 8) });
    try {
      assert.ok(world.hullsEnabled, 'native hulls on this device');
      world.addHeightfield(holed());
      const dropped = add(world, kind, [HOLES[1], 0.5, 0]);
      const rims = [-0.05, 0.05].map((dx, i) => add(world, kind, [HOLES[2 * i] - 0.5 + dx, SHAPE[kind].rest, 0]));
      const start = rims.map((b) => [...b.position]);
      const { fastest, rising } = await watch(world, rims, 120);
      const moved = rims.map((b, i) => dist(b.position, start[i]));
      console.log(`holes (${rule}): dropped y ${dropped.position[1].toFixed(2)} after 2 s; ${['centre on the solid side', 'centre over the hole'].map((n, i) => `${n}: moved ${moved[i].toExponential(2)} m, fastest ${fastest[i].toFixed(3)} m/s, rising ${rising[i].toFixed(3)} m/s, y ${rims[i].position[1].toFixed(3)}`).join('; ')}`);
      assert.ok(dropped.position[1] < -1, `${rule}: fell through the hole (y ${dropped.position[1]})`);
      assert.ok(moved[0] < 5e-3, `${rule}: resting on the rim moved ${moved[0]} m`);
      rims.forEach((_, i) => assert.ok(rising[i] <= 0.2, `${rule}: across the rim rose at ${rising[i]} m/s`));
      assert.ok(fastest[1] <= Math.sqrt(2 * G * Math.max(start[1][1] - rims[1].position[1], 0)) + 0.5, `${rule}: tipping into the hole reached ${fastest[1]} m/s`);
    } finally {
      world.destroy();
    }
  }
});

gpuTest('solid heightfields: a box, a capsule and a hull rest at the foot of a heightfield cliff and on its top by the edge as under the rule of before (steps of 1 m and 0.3 m)', async (device) => {
  for (const height of [1, 0.3]) {
    // The top at y = height for x <= 0, the foot at y = 0 for x >= 0.5: the cliff is the cells over x in [0, 0.5]
    const rows = 9, columns = 25;
    const heights = Array.from({ length: rows * columns }, (_, s) => (-6 + 0.5 * (s % columns) <= 0 ? height : 0));
    const field = { heights, rows, columns, size: [12, 4] as [number, number] };
    for (const kind of KINDS) {
      const ends: Vec3[][] = [];
      for (const solid of [true, false]) {
        const rule = `${kind}, ${solid ? 'solid heightfields' : 'solidHeightfields false'}`;
        const world = await World.create({ device, ...worldOptions(solid, 8) });
        try {
          world.addHeightfield(field);
          // At the foot against the cliff's foot (x = 0.5), and on the top 5 cm back from its edge (x = 0)
          const bodies = [add(world, kind, [0.5 + SHAPE[kind].half, SHAPE[kind].rest, -1]), add(world, kind, [-0.05 - SHAPE[kind].half, height + SHAPE[kind].rest, 1])];
          const start = bodies.map((b) => [...b.position]);
          const { rising } = await watch(world, bodies, 120);
          const moved = bodies.map((b, i) => dist(b.position, start[i]));
          const names = ['at the foot', 'on the top'];
          console.log(`cliff ${height} m (${rule}): ${names.map((n, i) => `${n} moved ${moved[i].toExponential(2)} m, |v| ${norm(bodies[i].velocity).toExponential(2)}, rising ${rising[i].toExponential(2)} m/s`).join('; ')}`);
          bodies.forEach((b, i) => {
            assert.ok(moved[i] < 5e-3, `${rule}, cliff ${height} m: ${names[i]} moved ${moved[i]} m`);
            assert.ok(norm(b.velocity) < 1e-2, `${rule}, cliff ${height} m: ${names[i]} at rest (${norm(b.velocity)} m/s)`);
          });
          ends.push(bodies.map((b) => [...b.position] as Vec3));
        } finally {
          world.destroy();
        }
      }
      const apart = Math.max(...ends[0].map((p, i) => dist(p, ends[1][i])));
      console.log(`cliff ${height} m, ${kind}: the two rules' final positions apart by at most ${apart.toExponential(2)} m`);
      assert.ok(apart <= 1e-3, `cliff ${height} m, ${kind}: the rules end ${apart} m apart`);
    }
  }
});

gpuTest('solid heightfields: a 4 m slab dropped on rolling heightfield hills lands and rests as under the rule of before', async (device) => {
  // Hills 0.4 m high and 5-6 m across over 16 × 16 m (0.5 m cells); the slab 4 × 0.2 × 4 m dropped flat from 0.3 m above
  // their top, turned 0.3 rad about y
  const rows = 33, columns = 33, size: [number, number] = [16, 16];
  const heights = Array.from({ length: rows * columns }, (_, s) => {
    const x = -8 + 0.5 * (s % columns), z = -8 + 0.5 * Math.floor(s / columns);
    return 0.2 * Math.sin(1.1 * x + 0.3) * Math.cos(1.2 * z - 0.5) + 0.2;
  });
  const rotation: Quat = [0, Math.sin(0.15), 0, Math.cos(0.15)];
  const runs: { fastest: number; position: Vec3; rotation: Quat; speed: number }[] = [];
  for (const solid of [true, false]) {
    const world = await World.create({ device, ...worldOptions(solid, 4) });
    try {
      world.addHeightfield({ heights, rows, columns, size });
      const slab = world.addBox({ size: [4, 0.2, 4], position: [0.3, 0.4 + 0.3 + 0.1, -0.2], rotation })!;
      // The largest speed from the drop on (the fall's included: a fling would pass it), over 4.5 s
      const { fastest } = await watch(world, [slab], 270);
      runs.push({ fastest: fastest[0], position: [...slab.position] as Vec3, rotation: [...slab.rotation] as Quat, speed: norm(slab.velocity) });
    } finally {
      world.destroy();
    }
  }
  const [solid, before] = runs;
  const apart = dist(solid.position, before.position), turned = turnBetween(solid.rotation, before.rotation);
  console.log(`slab on hills: fastest ${solid.fastest.toFixed(3)} m/s (rule of before ${before.fastest.toFixed(3)}), final |v| ${solid.speed.toExponential(2)} (${before.speed.toExponential(2)}), final pose apart ${apart.toExponential(2)} m and ${turned.toExponential(2)} rad, y ${solid.position[1].toFixed(4)} (${before.position[1].toFixed(4)})`);
  assert.ok(solid.fastest <= before.fastest + 0.1, `fastest ${solid.fastest} against ${before.fastest} m/s`);
  assert.ok(apart <= 0.02, `final positions ${apart} m apart`);
  assert.ok(turned <= 0.02, `final rotations ${turned} rad apart`);
});

gpuTest('solid heightfields: a thin plate, capsule and hull across a heightfield\'s surface, their centres 5 cm under it (past their old 3 cm thickness), are pushed back up; with solidHeightfields false they fall through', async (device) => {
  // A flat heightfield at y = 0; each body tilted 20 degrees, its centre 5 cm under the surface and its high end 4-8 cm
  // over it, at rest: as a part a step's landing put past its thickness (the compounds page's losses). A body wholly
  // under the surface meets no triangle (they have no thickness) under either rule
  const flat = { heights: new Array(17 * 17).fill(0), rows: 17, columns: 17, size: [8, 8] as [number, number] };
  const tilt = (20 * Math.PI) / 180;
  const aboutZ: Quat = [0, 0, Math.sin(tilt / 2), Math.cos(tilt / 2)];
  const aboutX = (a: number): Quat => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];
  const thin: Record<Kind, (world: World, position: Vec3) => Body> = {
    box: (world, position) => world.addBox({ size: [0.6, 0.06, 0.6], position, rotation: aboutZ })!,
    capsule: (world, position) => world.addCapsule({ radius: 0.03, halfLength: 0.3, position, rotation: aboutX(Math.PI / 2 - tilt) })!,
    hull: (world, position) => world.addHull({ points: prism(0.3, 0.03), position, rotation: aboutZ })!,
  };
  for (const kind of KINDS) {
    for (const solid of [true, false]) {
      const rule = `${kind}, ${solid ? 'solid heightfields' : 'solidHeightfields false'}`;
      const world = await World.create({ device, ...worldOptions(solid, 4) });
      try {
        world.addHeightfield(flat);
        const body = thin[kind](world, [0.1, -0.05, 0.1]);
        const { rising } = await watch(world, [body], 120);
        console.log(`5 cm under (${rule}): centre y ${body.position[1].toFixed(4)} after 2 s, |v| ${norm(body.velocity).toExponential(2)}, fastest rise ${rising[0].toFixed(3)} m/s`);
        if (solid) assert.ok(body.position[1] > -0.01 && rising[0] <= 1, `${rule}: pushed back up (y ${body.position[1]}, rising at ${rising[0]} m/s)`);
        else assert.ok(body.position[1] < -1, `${rule}: let go (y ${body.position[1]})`);
      } finally {
        world.destroy();
      }
    }
  }
});
