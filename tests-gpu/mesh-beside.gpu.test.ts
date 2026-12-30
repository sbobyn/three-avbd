// A box or hull beside a closed mesh, its centre behind a face it never went through (STE-4416, 2026-12-30;
// polyBeside in src/avbd3d/gpu/wgsl-geometry-poly.ts). A mesh wall stands on a floor, so its underside is level with the
// floor's top and behind the centre of anything beside it. Headless on Dawn, M4 Max only.
//
// Bounds, stated before the fix was measured:
//   1. 72 cubes dropped down the wall's side (box and hull; touching it, 3 mm and 10 mm inside it; 12 heights): from ten
//      steps after landing none is over 12 mm into the floor (the overlap at rest is 10 mm) or faster than 0.5 m/s.
//      Before it, 8 sank 20 to 30 mm and 7 popped out at up to 2.4 m/s.
//   2. What the rule must leave alone: a cube whose centre starts 2 cm behind a one-sided sheet, over its middle or 3 cm
//      inside its rim, is still pushed out through the front.

import assert from 'node:assert/strict';
import { type Body, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh, roomMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const R = 0.05;
const CUBE: number[] = [];
for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);
const KINDS = ['box', 'hull'] as const;

function addCube(world: World, kind: (typeof KINDS)[number], position: Vec3): Body {
  return kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], position })! : world.addHull({ points: CUBE, position })!;
}

/** The height of the cube's lowest corner. */
function lowest(b: Body): number {
  const [x, y, z, w] = b.rotation;
  const up = [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)];
  return b.position[1] - R * (Math.abs(up[0]) + Math.abs(up[1]) + Math.abs(up[2]));
}

gpuTest('a cube dropped down the side of a mesh wall lands on the floor, clear of the underside of the wall', async (device) => {
  const wall = roomMesh([0.02, 4, 4], 2);
  const indices = wall.indices.slice();
  // The room's triangles face in; the wall's face out
  for (let i = 0; i < indices.length; i += 3) [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
  let worst = 0, fastest = 0;
  for (const kind of KINDS) for (const inside of [0, 0.003, 0.01]) {
    const world = await World.create({ device, maxBodies: 20, ccd: { minSpeed: 2 } });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      world.addStaticMesh({ positions: wall.positions, indices }, { position: [0, 2, 0] });
      // Twelve heights along the wall, clear of each other and of the seam between its cells at z = 0
      const cubes = Array.from({ length: 12 }, (_, k) => addCube(world, kind, [0.01 + R - inside, 0.6 + 0.1 * k, (k - 5.5) * 0.25]));
      const landed = cubes.map(() => -1);
      for (let s = 0; s < 240; s++) {
        world.step();
        await world.read();
        cubes.forEach((b, k) => {
          const y = lowest(b);
          if (landed[k] < 0 && y < 0.002) landed[k] = s;
          if (landed[k] < 0 || s <= landed[k] + 10) return;
          const speed = Math.hypot(...b.velocity);
          worst = Math.max(worst, -y);
          fastest = Math.max(fastest, speed);
          assert.ok(y > -0.012, `${kind}, ${1000 * inside} mm inside, from ${(0.6 + 0.1 * k).toFixed(1)} m: ${(1000 * y).toFixed(1)} mm at step ${s}`);
          assert.ok(speed < 0.5, `${kind}, ${1000 * inside} mm inside, from ${(0.6 + 0.1 * k).toFixed(1)} m: ${speed.toFixed(2)} m/s at step ${s}`);
        });
      }
      assert.ok(landed.every((s) => s > 0), 'every cube landed');
      if (world.error) throw world.error;
    } finally {
      world.destroy();
    }
  }
  console.log(`72 cubes down a mesh wall: at most ${(1000 * worst).toFixed(1)} mm into the floor and ${fastest.toFixed(2)} m/s once landed`);
});

gpuTest('a cube whose centre is behind a sheet comes out through its front, over the middle and by the rim', async (device) => {
  for (const kind of KINDS) for (const x of [0.3, 0.97]) {
    const world = await World.create({ device, maxBodies: 4 });
    try {
      world.addStaticMesh(gridMesh(2, 2, 1), {});
      const b = addCube(world, kind, [x, -0.02, 0.2]);
      for (let s = 0; s < 120; s++) { world.step(); await world.read(); }
      if (world.error) throw world.error;
      console.log(`${kind} at x ${x}: ends at y ${b.position[1].toFixed(4)}`);
      assert.ok(b.position[1] > 0 && b.position[1] < 0.06, `${kind} at x ${x}: y ${b.position[1]}`);
    } finally {
      world.destroy();
    }
  }
});
