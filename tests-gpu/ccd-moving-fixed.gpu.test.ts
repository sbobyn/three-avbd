// Continuous collision against moving fixed bodies (STE-3734, src/avbd3d/gpu/wgsl-ccd.ts): with `ccd` on, a fast
// fixed body (moved by set({ velocity, angularVelocity }), moveTo or Target.drive) pads the pairs it meets by the
// relative sweep, its surface's velocity at the other body taken from the other's own, and a fast fixed body in the
// grid widens findPairs' walk by the cells it crosses. Bounds were stated before this file's first run (after scratch
// runs of the same scenes while the change was written), at dt 1/60 and the World's default 10 iterations:
//
// - Walls (STE-3734's scene): a 0.5 m box resting on a ground box, and 3 m from it a 4 m × 4 m wall standing on the
//   ground (its lower edge at the ground's top): a static mesh (gridMesh turned to face the box, one-sided), a 2 cm
//   fixed box, a 1 m fixed box and a 2 cm fixed hull. Each is set({ velocity: [v, 0, 0] }) at 40 and 100 m/s and
//   stepped until it has moved 6 m. With `ccd: true` the box's hindmost corner is never more than 2 cm behind the
//   wall's front, and at the end the box's centre is at least 20 cm ahead of it, the box turned under 5° and its
//   centre within 2 cm of its resting height. Without `ccd` each wall passes the box (its centre behind the wall's
//   front at the end).
// - The same walls with their lower edge 2 cm over the ground, at 40 m/s: the same bounds with `ccd: true`.
// - Head-on: the box sliding at 40 m/s into the wall moving at 40 m/s (closing at 80 m/s, a sweep of 1.33 m a step
//   that neither body's own speed gives): with `ccd: true` the hindmost corner is never more than 2 cm behind the
//   wall's front, and at the end the centre is at least 20 cm ahead of it and the box turned under 30°.
// - A fast fixed body in the grid: a 0.2 m fixed cube at 40 m/s (0.67 m a step, about two of its cells) into a
//   resting 0.2 m box, from 40 starting distances 0.2 to 1.2 m (2.5 cm apart): with `ccd: true` the box's hindmost
//   corner is never more than 2 cm behind the cube's front. (Scratch runs with gridCount's marks taken out, the
//   walk 27 cells: 26 of the 40 passed.)
// - Spin: a fixed 4 m × 0.5 m × 5 cm arm spun about its centre at 10 rad/s (no gravity; 0.17 rad a step, 13 m/s at
//   the box) towards a 0.3 m box 1.34 m from its axis: with `ccd: true` the box's centre stays on its side of the
//   arm's line (ahead of it) at every step while within 1.8 m of the axis; without `ccd` it falls behind the line.
//   The box at rest and the arm not translating, only the arm's spin makes the pair a sweeping one.
// - With `ccd` off nothing is compiled (tests/ccd-variant.test.ts); with it on and no fixed body moving, every pad is
//   the same number as before (the relative terms subtract and add zero), which the CCD suites check by passing
//   unchanged.
//
// Measured on the scratch runs and known limits, not asserted here (docs/FINDINGS.md 2026-12-04, STE-3734): a wall
// whose lower edge is 2 cm or more over the ground trips the box at 60-100 m/s (static friction holds its base while
// the wall pushes above it: 20-25° at 60-70 m/s), and at 100 m/s with the edge 10 cm up the box is pressed into the
// ground and passes under the wall; with ground friction 0 it does not. A spun fixed body pushes deep into what it
// meets before moving it (with or without CCD: 12 cm at 5 rad/s here).

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const S = Math.SQRT1_2;
/** A turn of -90° about z: a grid facing +y faces +x. */
const FACING_X: Quat = [0, 0, -S, S];
const BOX = 0.5;
const THIN = 0.02;

const rotate = (q: ArrayLike<number>, v: Vec3): Vec3 => {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};

/** The least x of a cube's corners (edge `size`). */
function hindmost(b: Body, size: number): number {
  let m = Infinity;
  for (let k = 0; k < 8; k++) m = Math.min(m, b.position[0] + rotate(b.rotation, [(k & 1 ? 0.5 : -0.5) * size, (k & 2 ? 0.5 : -0.5) * size, (k & 4 ? 0.5 : -0.5) * size])[0]);
  return m;
}

/** The body's turn from upright (degrees). */
const tilt = (b: Body) => (2 * Math.acos(Math.min(1, Math.abs(b.rotation[3]))) * 180) / Math.PI;

/** A slab of hull points, `t` thick along x and 4 m across y and z. */
function slab(t: number): number[] {
  const p: number[] = [];
  for (let k = 0; k < 8; k++) p.push(k & 1 ? t / 2 : -t / 2, k & 2 ? 2 : -2, k & 4 ? 2 : -2);
  return p;
}

type Wall = 'mesh' | 'thin box' | 'thick box' | 'hull';
const WALLS: Wall[] = ['mesh', 'thin box', 'thick box', 'hull'];

interface Push {
  /** The least of (hindmost corner − the wall's front) over the steps (m). */
  worst: number;
  /** The box's centre less the wall's front at the end (m), its largest turn (°) and its centre's height. */
  ahead: number;
  turned: number;
  height: number;
}

/** STE-3734's scene: the wall 3 m back, its lower edge `lift` over the ground, moved at `speed` until it has gone 6 m. */
async function pushWall(device: GPUDevice, wall: Wall, speed: number, ccd: boolean, lift = 0, head = 0): Promise<Push> {
  // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
  const world = await World.create({ device, maxBodies: 8, ...(ccd ? { ccd: true } : { ccd: false }) });
  try {
    world.addBox({ size: [40, 1, 10], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const box = world.addBox({ size: [BOX, BOX, BOX], position: [0, BOX / 2, 0], friction: 0.5 })!;
    for (let k = 0; k < 30; k++) world.step();
    const x = -3, y = 2 + lift;
    let w: Body, front: () => number;
    if (wall === 'mesh') {
      w = world.addStaticMesh(gridMesh(4, 4, 1), { position: [x, y, 0], rotation: FACING_X })!;
      front = () => w.position[0];
    } else if (wall === 'hull') {
      w = world.addHull({ points: slab(THIN), position: [x - THIN / 2, y, 0], fixed: true })!;
      front = () => w.position[0] + THIN / 2;
    } else {
      const t = wall === 'thin box' ? THIN : 1;
      w = world.addBox({ size: [t, 4, 4], position: [x - t / 2, y, 0], fixed: true })!;
      front = () => w.position[0] + t / 2;
    }
    assert.ok(w, wall);
    w.set({ velocity: [speed, 0, 0] });
    if (head) box.set({ velocity: [-head, 0, 0] });
    const start = w.position[0];
    let worst = Infinity, turned = 0;
    while (w.position[0] - start < 6 - 1e-6) {
      world.step();
      await world.read();
      worst = Math.min(worst, hindmost(box, BOX) - front());
      turned = Math.max(turned, tilt(box));
    }
    return { worst, ahead: box.position[0] - front(), turned, height: box.position[1] };
  } finally {
    world.destroy();
  }
}

const show = (p: Push) => `worst ${(p.worst * 1000).toFixed(1)} mm, ahead ${p.ahead.toFixed(3)} m, turned ${p.turned.toFixed(1)}°, height ${p.height.toFixed(3)} m`;

gpuTest('ccd: a fast moving wall (mesh, thin box, thick box, hull) pushes a resting box at 40 and 100 m/s; without ccd it passes', async (device) => {
  for (const wall of WALLS) {
    for (const speed of [40, 100]) {
      const on = await pushWall(device, wall, speed, true);
      const off = await pushWall(device, wall, speed, false);
      console.log(`${wall} at ${speed} m/s: ccd ${show(on)}; without, ahead ${off.ahead.toFixed(3)} m`);
      const what = `${wall} at ${speed} m/s`;
      assert.ok(on.worst >= -0.02, `${what}: the box's corner ${on.worst} m behind the wall`);
      assert.ok(on.ahead >= 0.2, `${what}: the box's centre ${on.ahead} m ahead of the wall at the end`);
      assert.ok(on.turned < 5, `${what}: turned ${on.turned}°`);
      assert.ok(Math.abs(on.height - BOX / 2) < 0.02, `${what}: height ${on.height}`);
      assert.ok(off.ahead < 0, `${what} without ccd: the box's centre ${off.ahead} m ahead of the wall (not passed)`);
    }
  }
});

gpuTest('ccd: the walls with their lower edge 2 cm over the ground push the box at 40 m/s', async (device) => {
  for (const wall of WALLS) {
    const on = await pushWall(device, wall, 40, true, 0.02);
    console.log(`${wall} 2 cm up at 40 m/s: ${show(on)}`);
    assert.ok(on.worst >= -0.02, `${wall}: the box's corner ${on.worst} m behind the wall`);
    assert.ok(on.ahead >= 0.2, `${wall}: the box's centre ${on.ahead} m ahead of the wall at the end`);
    assert.ok(on.turned < 5, `${wall}: turned ${on.turned}°`);
    assert.ok(Math.abs(on.height - BOX / 2) < 0.02, `${wall}: height ${on.height}`);
  }
});

gpuTest('ccd: head-on, a box at 40 m/s into a wall at 40 m/s is pushed back (the pad is the relative sweep)', async (device) => {
  for (const wall of WALLS) {
    const on = await pushWall(device, wall, 40, true, 0, 40);
    console.log(`${wall} head-on, 40 + 40 m/s: ${show(on)}`);
    assert.ok(on.worst >= -0.02, `${wall}: the box's corner ${on.worst} m behind the wall`);
    assert.ok(on.ahead >= 0.2, `${wall}: the box's centre ${on.ahead} m ahead of the wall at the end`);
    assert.ok(on.turned < 30, `${wall}: turned ${on.turned}°`);
  }
});

gpuTest('ccd: a small fast fixed cube in the grid pushes a resting box from every starting distance', async (device) => {
  const size = 0.2, speed = 40;
  let worst = Infinity, at = 0;
  for (let k = 0; k < 40; k++) {
    const d = 0.2 + 0.025 * k;
    const world = await World.create({ device, maxBodies: 8, ccd: true });
    try {
      world.addBox({ size: [40, 1, 10], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
      const box = world.addBox({ size: [size, size, size], position: [0, size / 2, 0], friction: 0.5 })!;
      for (let n = 0; n < 20; n++) world.step();
      const cube = world.addBox({ size: [size, size, size], position: [-d, size / 2, 0], fixed: true })!;
      cube.set({ velocity: [speed, 0, 0] });
      for (let n = 0; n < 6; n++) {
        world.step();
        await world.read();
        const gap = hindmost(box, size) - (cube.position[0] + size / 2);
        if (gap < worst) [worst, at] = [gap, d];
      }
    } finally {
      world.destroy();
    }
  }
  console.log(`0.2 m cube at ${speed} m/s, 40 starts: worst ${(worst * 1000).toFixed(1)} mm (from ${at.toFixed(3)} m)`);
  assert.ok(worst >= -0.02, `the box's corner ${worst} m behind the cube (start ${at} m)`);
});

gpuTest('ccd: a spun fixed arm (10 rad/s) does not pass a resting box; without ccd it does', async (device) => {
  const omega = -10;
  const run = async (ccd: boolean) => {
    // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
    const world = await World.create({ device, maxBodies: 8, gravity: [0, 0, 0], ...(ccd ? { ccd: true } : { ccd: false }) });
    try {
      const arm = world.addBox({ size: [4, 0.5, 0.05], position: [0, 0, 0], fixed: true })!;
      const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [1.2, 0, 0.6] })!;
      world.step();
      await world.read();
      arm.set({ angularVelocity: [0, omega, 0] });
      // Turned by θ about y, the arm's +x half points along (cos θ, 0, -sin θ): angles are atan2(-z, x), and with ω < 0
      // the box (at +z) is ahead of the arm while its angle is below the arm's
      let least = Infinity, angle = 0;
      for (let n = 0; n < 60; n++) {
        world.step();
        await world.read();
        angle += omega / 60;
        const [x, , z] = box.position;
        if (Math.hypot(x, z) >= 1.8) continue;
        let d = Math.atan2(-z, x) - angle;
        d = (((d % (2 * Math.PI)) + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
        least = Math.min(least, -d);
      }
      return least;
    } finally {
      world.destroy();
    }
  };
  const on = await run(true), off = await run(false);
  console.log(`arm at ${-omega} rad/s: least angle ahead ${on.toFixed(3)} rad with ccd, ${off.toFixed(3)} without`);
  assert.ok(on > 0, `with ccd the box fell ${-on} rad behind the arm`);
  assert.ok(off < 0, `without ccd the box stayed ahead of the arm (${off} rad)`);
});
